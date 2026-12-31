#pragma once

#include "frontend/types.h"
#include "runtime/sampler.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace instinct::frontend {
inline constexpr std::uint64_t kPromptHashOffset = 14695981039346656037ull;
inline constexpr std::uint64_t kPromptHashPrime = 1099511628211ull;

inline std::uint64_t hash_prompt(std::uint64_t hash, const std::int32_t* tokens,
                                 int count) {
    for (int i = 0; i < count; ++i) {
        hash ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(tokens[i]));
        hash *= kPromptHashPrime;
    }
    return hash;
}

// The single place that maps request-level sampling parameters onto the
// runtime sampler, so adding a knob does not touch four positional lists.
inline runtime::SamplerConfig sampler_config(const SamplingParams& sampling) {
    runtime::SamplerConfig config;
    config.temperature = sampling.temperature;
    config.top_k = sampling.top_k;
    config.top_p = sampling.top_p;
    config.seed = sampling.seed;
    config.penalty_last_n = sampling.penalty_last_n;
    config.penalty_repeat = sampling.penalty_repeat;
    config.penalty_freq = sampling.penalty_freq;
    config.penalty_present = sampling.penalty_present;
    config.min_p = sampling.min_p;
    config.logit_bias = sampling.logit_bias;
    config.typical_p = sampling.typical_p;
    return config;
}

// One token-ID generation sequence. Prompt chunks are appended with prefill(),
// then each step() samples one token and advances the model until EOS, a
// request stop token, or max_new_tokens. A batched driver may split that into
// sample_next() for the group, one ModelT::decode_batch(), and
// accept_decoded()/reject_decoded() per session. The model must outlive the
// Session. The session is not thread-safe and must not be copied.
//
// Construction throws std::invalid_argument for invalid max_new_tokens,
// vocab_size, EOS, or sampling parameters. prefill()/step()/sample_next()
// return false with a sticky error() after a model failure; caller misuse
// (wrong order, finished session) is rejected without marking the session
// failed.
//
// ModelT must provide:
//   config().vocab_size
//   new_state()
//   forward(tokens, seq, State*, logits, error)  // logits may be null
//   decode(token, State*, logits, error)
template <typename ModelT>
class Session {
public:
    using State = decltype(std::declval<const ModelT&>().new_state());

    Session(const ModelT& model, int max_new_tokens, std::int32_t eos_token,
            const SamplingParams& sampling,
            const std::vector<std::int32_t>& stop_tokens = {})
        : model_(model),
          sampler_(sampler_config(sampling)),
          max_new_tokens_(max_new_tokens),
          eos_token_(eos_token),
          stop_tokens_(stop_tokens),
          vocab_(static_cast<int>(model.config().vocab_size)),
          state_(model.new_state()),
          logits_(static_cast<std::size_t>(vocab_)),
          prompt_hash_(kPromptHashOffset) {
        if (max_new_tokens_ <= 0) {
            throw std::invalid_argument("max_new_tokens must be positive");
        }
        if (vocab_ <= 0) throw std::invalid_argument("vocab_size must be positive");
        if (eos_token_ < -1 || eos_token_ >= vocab_) {
            throw std::invalid_argument("eos_token is out of range");
        }
        if (!token_ids_in_range(stop_tokens_, vocab_)) {
            throw std::invalid_argument("stop token is out of range");
        }
        if (!logit_bias_in_range(sampling.logit_bias, vocab_)) {
            throw std::invalid_argument("logit bias token is out of range");
        }
        tokens_.reserve(static_cast<std::size_t>(max_new_tokens_));
        logprobs_.reserve(static_cast<std::size_t>(max_new_tokens_));
    }

    // Appends a prompt chunk. Only end_of_prompt=true computes the logits
    // consumed by step(); intermediate chunks pass false. At least one token
    // must be in the prompt.
    bool prefill(const std::int32_t* tokens, int seq, bool end_of_prompt,
                 std::string* error = nullptr) {
        if (tokens == nullptr || seq <= 0) return reject(error, "invalid prompt chunk");
        if (finished_) return reject(error, "session is finished");
        if (prompt_complete_) return reject(error, "prompt is already complete");
        try {
            if (!model_.forward(tokens, seq, &state_,
                                end_of_prompt ? logits_.data() : nullptr, error)) {
                return fail_model(error, "prefill failed");
            }
        } catch (const std::exception& exception) {
            return fail(error, exception.what());
        }
        return commit_prefill(tokens, seq, end_of_prompt, error);
    }

    // Where the model writes the logits of the chunk that ends the prompt.
    float* prompt_logits() { return logits_.data(); }

    // Records a chunk the model has been fed, by prefill() or by a caller that
    // carried it through a forward of its own.
    bool commit_prefill(const std::int32_t* tokens, int seq, bool end_of_prompt,
                        std::string* error = nullptr) {
        try {
            // Prompt tokens occupy the repetition-penalty window just like
            // generated ones; llama.cpp's server does the same.
            sampler_.accept_prompt(tokens, seq);
            prompt_hash_ = hash_prompt(prompt_hash_, tokens, seq);
        } catch (const std::exception& exception) {
            return fail(error, exception.what());
        }
        prompt_complete_ = end_of_prompt;
        position_ += seq;
        return true;
    }

    // Reuses another session's completed prompt: clones its model state and
    // logits, replays the prompt into this session's penalty window, and marks
    // the prompt complete. This session must not have started, and `prompt`
    // must be the prompt the source was prefilled with. Used by group sampling
    // to prefill once and decode every sample from the same state. Requires
    // ModelT::clone_state (Model and DeviceModel provide it).
    bool adopt_prefilled(const Session& source, const std::int32_t* prompt,
                         int prompt_len, std::string* error = nullptr) {
        if (position_ != 0 || prompt_complete_ || !tokens_.empty()) {
            return reject(error, "session has already started");
        }
        if (!source.matches_prompt(prompt, prompt_len)) {
            return reject(error, "prompt does not match source");
        }
        if (!source.clone_prefilled(&state_, &logits_, error)) {
            return fail_model(error, "clone_state failed");
        }
        try {
            sampler_.accept_prompt(prompt, prompt_len);
        } catch (const std::exception& exception) {
            return fail(error, exception.what());
        }
        position_ = source.position_;
        prompt_hash_ = source.prompt_hash_;
        prompt_complete_ = true;
        return true;
    }

    // Turns this fresh session into a cache source for a finished sequence: the
    // prompt plus every token the source decoded, or a prompt prefix a prefill
    // has reached (a checkpoint, taken between chunks). `tokens` is that whole
    // sequence and must be exactly what the source fed to its model
    // (`source.position()` tokens). Clones the state so a longer request can
    // adopt it as a prefix. The logits are NOT trustworthy as the next-token
    // distribution: a greedy batched decode installs the sampled token from the
    // device and leaves the host logits stale. Serve exact repeats by forwarding
    // at least one token. This session must not have started.
    bool adopt_decoded(const Session& source, const std::int32_t* tokens, int count,
                       std::string* error = nullptr) {
        if (position_ != 0 || prompt_complete_ || !tokens_.empty()) {
            return reject(error, "session has already started");
        }
        if (source.failed_ || source.pending_decode_ ||
            tokens == nullptr || count <= 0 || source.position_ != count) {
            return reject(error, "source does not cover exactly these tokens");
        }
        return adopt_state(source, tokens, count, error);
    }

    // Rebuilds the bookkeeping of a cache source whose model state is not on the
    // device (restored from disk): the prompt, its position, and the saved
    // logits. The state stays the empty one from construction; the caller
    // reload()s it from a host image before the session is used as a source.
    bool adopt_parked(const std::int32_t* tokens, int count, const std::vector<float>& logits,
                      std::string* error = nullptr) {
        if (position_ != 0 || prompt_complete_ || !tokens_.empty()) {
            return reject(error, "session has already started");
        }
        if (tokens == nullptr || count <= 0 || logits.size() != logits_.size()) {
            return reject(error, "saved prompt or logits do not fit this model");
        }
        try {
            sampler_.accept_prompt(tokens, count);
        } catch (const std::exception& exception) {
            return fail(error, exception.what());
        }
        logits_ = logits;
        position_ = count;
        prompt_hash_ = hash_prompt(kPromptHashOffset, tokens, count);
        prompt_complete_ = true;
        return true;
    }

    // Like adopt_decoded, but the source's state was built from tokens that
    // differ from `tokens` in places: this session takes the state and records
    // `tokens` as its own. Approximate by construction; the caller decides how
    // different the two may be.
    bool adopt_approximate(const Session& source, const std::int32_t* tokens, int count,
                           std::string* error = nullptr) {
        if (position_ != 0 || prompt_complete_ || !tokens_.empty()) {
            return reject(error, "session has already started");
        }
        if (source.failed_ || source.pending_decode_ ||
            tokens == nullptr || count <= 0 || source.position_ != count) {
            return reject(error, "source does not cover this many tokens");
        }
        return adopt_state(source, tokens, count, error);
    }

    // Adopts a completed prompt as a prefix, leaving the session open for the
    // caller to prefill the remaining tokens. The source must be the full
    // prompt prefix; adopt_prefilled performs the fingerprint and state checks.
    bool adopt_prefix(const Session& source, const std::int32_t* prompt,
                      int prefix_len, std::string* error = nullptr) {
        if (!adopt_prefilled(source, prompt, prefix_len, error)) return false;
        prompt_complete_ = false;
        return true;
    }

    // Parks a completed, ungenerated prompt's model state in host memory and
    // drops the device state, so an idle cache entry stops holding VRAM. The
    // session's logits and sampler window stay; only the model state moves.
    // `image` is whatever ModelT::offload_state fills (ModelT::HostImage). On
    // failure the session is unchanged. A parked session must be reload()ed
    // before it is used as a source. With `async` only the device-to-host copies
    // are enqueued: the image is valid after the next legacy stream sync, and
    // the device buffers are freed stream-ordered after those copies.
    template <typename Image>
    bool offload(Image* image, std::string* error = nullptr, bool async = false) {
        if (!snapshot(image, error, async)) return false;
        release_state();
        return true;
    }

    // The image offload() would produce, leaving the device state in place.
    template <typename Image>
    bool snapshot(Image* image, std::string* error = nullptr, bool async = false) {
        if (!prompt_complete_ || !tokens_.empty() || pending_decode_ || finished_) {
            return reject(error, "only a prefilled, ungenerated session can be offloaded");
        }
        try {
            const bool copied = async ? model_.offload_state_async(state_, image)
                                      : model_.offload_state(state_, image);
            if (!copied) return reject(error, "offload_state failed");
        } catch (const std::exception& exception) {
            if (error != nullptr) *error = exception.what();
            return false;
        }
        return true;
    }

    // Drops the device state of a session whose image the caller holds.
    void release_state() { state_ = model_.new_state(); }

    bool cache_source() {
        return cache_source_if(model_, &state_, 0);
    }

    // Rebuilds the device state from an image produced by offload(). The
    // session must hold the empty state offload() left behind.
    template <typename Image>
    bool reload(const Image& image, std::string* error = nullptr) {
        try {
            if (!model_.reload_state(image, &state_)) {
                state_ = model_.new_state();
                return reject(error, "reload_state failed");
            }
            if (!cache_source()) {
                state_ = model_.new_state();
                return reject(error, "cache_state failed");
            }
        } catch (const std::exception& exception) {
            if (error != nullptr) *error = exception.what();
            return false;
        }
        return true;
    }

    // True when this session's sampler is a plain greedy argmax, so a batched
    // driver can source the token from the device instead of host logits.
    bool greedy_sampling() const { return sampler_.greedy(); }

    // Samples the next token. On success result describes it and whether it
    // terminated generation. The session must have received its final prompt
    // chunk. A batched driver may instead call sample_next() for every session,
    // run one ModelT::decode_batch(), and install each row with
    // accept_decoded().
    bool step(StepResult* result, std::string* error = nullptr) {
        StepResult sampled;
        if (!sample_next(&sampled, error)) return false;
        if (!sampled.done && !decode_pending(error)) return false;
        *result = sampled;
        return true;
    }

    // Decodes the token sample_next() returned into this session's own logits.
    // This is the one-sequence fast path; a batched driver uses
    // ModelT::decode_batch and accept_decoded() instead.
    bool decode_pending(std::string* error = nullptr) {
        if (!pending_decode_) return reject(error, "no sampled token to decode");
        try {
            if (!model_.decode(tokens_.back(), &state_, logits_.data(), error)) {
                return fail_model(error, "decode failed");
            }
            commit_decoded();
        } catch (const std::exception& exception) {
            return fail(error, exception.what());
        }
        return true;
    }

    // Samples the next token without advancing the model. A terminal token
    // (`result->done`) is never decoded; otherwise the caller must decode it
    // with decode_pending() (one sequence) or ModelT::decode_batch() plus
    // accept_decoded() (a group). A batched driver samples every session first
    // and then decodes the group once.
    bool sample_next(StepResult* result, std::string* error = nullptr) {
        if (result == nullptr) return reject(error, "null step result");
        if (finished_) return reject(error, "session is finished");
        if (pending_decode_) {
            return reject(error, "previous token has not been decoded");
        }
        if (!prompt_complete_) return reject(error, "prompt is not complete");

        StepResult sampled;
        try {
            runtime::SampleResult sample;
            if (prefetched_token_) {
                sample.token = *prefetched_token_;
                sample.logprob = 0.0f;
                prefetched_token_.reset();
            } else {
                sample = sampler_.sample(logits_.data(), vocab_);
            }
            sampled.token = sample.token;
            sampled.logprob = sample.logprob;
            sampled.hit_eos = eos_token_ >= 0 && sample.token == eos_token_;
            const bool hit_stop = is_stop_token(stop_tokens_, sample.token);
            tokens_.push_back(sample.token);
            logprobs_.push_back(sample.logprob);
            sampled.done =
                sampled.hit_eos || hit_stop ||
                tokens_.size() >= static_cast<std::size_t>(max_new_tokens_);
            if (sampled.done) {
                finished_ = true;
                terminal_ = sampled.hit_eos
                                ? FinishReason::Eos
                                : (hit_stop ? FinishReason::Stop
                                            : FinishReason::MaxTokens);
            } else {
                pending_decode_ = true;
            }
        } catch (const std::exception& exception) {
            return fail(error, exception.what());
        }
        *result = sampled;
        return true;
    }

    // Installs the device-computed greedy token for the row the group decode
    // just produced; the next sample_next() returns it without host logits.
    // A negative token is the device argmax's non-finite-row marker.
    bool accept_sampled(std::int32_t token, std::string* error = nullptr) {
        if (!pending_decode_) {
            return reject(error, "no sampled token to decode");
        }
        if (!sampler_.greedy()) {
            return reject(error, "accept_sampled requires a greedy sampler");
        }
        if (token < 0) return reject(error, "non-finite logits in greedy decode");
        prefetched_token_ = token;
        commit_decoded();
        return true;
    }

    // Installs the logits row produced for the token sample_next() returned and
    // advances the session's position. `logits_row` is a caller-owned
    // [vocab_] row; the batch scratch may be reused after this call.
    bool accept_decoded(const float* logits_row, std::string* error = nullptr) {
        if (logits_row == nullptr) return reject(error, "null logits row");
        if (!pending_decode_) {
            return reject(error, "no sampled token to decode");
        }
        std::copy(logits_row, logits_row + vocab_, logits_.begin());
        commit_decoded();
        prefetched_token_.reset();
        return true;
    }

    // Marks this session failed after a caller-run batch decode failed. The
    // pending token is cleared; the session is sticky-failed like a model
    // failure, so the driver can report the same failure as the serial path.
    bool reject_decoded(const std::string& message,
                        std::string* error = nullptr) {
        if (!pending_decode_) return reject(error, "no sampled token to reject");
        pending_decode_ = false;
        (void)fail(error, message);
        return true;
    }

    // The model state a batched driver passes to ModelT::decode_batch. Returns
    // nullptr unless a sampled token is waiting for its decode, so the
    // sample/state/decode window is the only way to reach it.
    State* state() { return pending_decode_ ? &state_ : nullptr; }
    // The same for a driver that carries this session's next prompt chunk.
    State* prefill_state() { return prompt_complete_ || finished_ ? nullptr : &state_; }

    bool finished() const { return finished_; }
    bool failed() const { return failed_; }
    const std::string& error() const { return error_; }
    // FinishReason::None until the sequence terminates.
    FinishReason finish_reason() const { return terminal_; }
    int generated() const { return static_cast<int>(tokens_.size()); }
    // Tokens fed to the model. The final sampled token is not decoded when
    // generation ends on EOS, a stop token, or max_new_tokens.
    int position() const { return position_; }
    const std::vector<std::int32_t>& tokens() const { return tokens_; }
    const std::vector<float>& logprobs() const { return logprobs_; }
    // Logits of the last forward()/decode(): the final prompt chunk's last-token
    // logits until step()/accept_decoded() installs the next row, then the
    // newest token's.
    const std::vector<float>& logits() const { return logits_; }
    // Read-only physical ownership metadata for capacity admission. Models
    // without block-backed state provide no sharing evidence.
    std::vector<int> allocation_blocks() const {
        return allocation_blocks_if(model_, state_, 0);
    }
    // True when `tokens` is exactly the completed prompt this session was
    // prefilled with and no token has been generated.
    bool matches_prompt(const std::int32_t* tokens, int count) const {
        return prompt_complete_ && tokens_.empty() && tokens != nullptr &&
               count > 0 && position_ == count &&
               hash_prompt(kPromptHashOffset, tokens, count) == prompt_hash_;
    }
    // Clones this prefilled source's state and logits into the caller's
    // buffers (the destination may start empty). The caller must have
    // validated the prompt with matches_prompt(). Returns false on a model
    // failure or when the clone throws.
    bool clone_prefilled(State* destination, std::vector<float>* logits,
                         std::string* error = nullptr) const {
        try {
            if (!model_.clone_state(state_, destination)) {
                return reject(error, "clone_state failed");
            }
        } catch (const std::exception& exception) {
            if (error != nullptr) *error = exception.what();
            return false;
        }
        if (logits != nullptr) *logits = logits_;
        return true;
    }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) = default;
    Session& operator=(Session&&) = delete;

private:
    template <typename M, typename S>
    static auto allocation_blocks_if(const M& model, const S& state, int)
        -> decltype(model.allocation_blocks(state)) { return model.allocation_blocks(state); }
    template <typename M, typename S>
    static std::vector<int> allocation_blocks_if(const M&, const S&, long) { return {}; }
    template <typename M, typename S>
    static auto cache_source_if(const M& model, S* state, int)
        -> decltype(model.cache_state(state), bool()) { return model.cache_state(state); }
    template <typename M, typename S>
    static bool cache_source_if(const M&, S*, long) { return true; }
    // Takes `source`'s model state as that of `count` tokens of `tokens`.
    bool adopt_state(const Session& source, const std::int32_t* tokens, int count,
                     std::string* error) {
        if (!source.clone_prefilled(&state_, &logits_, error)) {
            return fail_model(error, "clone_state failed");
        }
        try {
            sampler_.accept_prompt(tokens, count);
        } catch (const std::exception& exception) {
            return fail(error, exception.what());
        }
        position_ = count;
        prompt_hash_ = hash_prompt(kPromptHashOffset, tokens, count);
        prompt_complete_ = true;
        return true;
    }

    static bool reject(std::string* error, const char* message) {
        if (error != nullptr) *error = message;
        return false;
    }

    bool fail(std::string* error, const std::string& message) {
        failed_ = true;
        finished_ = true;
        error_ = message;
        if (error != nullptr) *error = message;
        return false;
    }

    bool fail_model(std::string* error, const char* fallback) {
        return fail(error, error != nullptr && !error->empty() ? *error
                                                               : fallback);
    }

    void commit_decoded() {
        ++position_;
        pending_decode_ = false;
    }

    const ModelT& model_;
    runtime::Sampler sampler_;
    int max_new_tokens_;
    std::int32_t eos_token_;
    std::vector<std::int32_t> stop_tokens_;
    int vocab_;
    State state_;
    std::vector<float> logits_;
    // Greedy group decode's device argmax for the next sample; empty when the
    // next token must come from the host sampler.
    std::optional<std::int32_t> prefetched_token_;
    std::vector<std::int32_t> tokens_;
    std::vector<float> logprobs_;
    std::uint64_t prompt_hash_;
    std::string error_;
    int position_ = 0;
    bool prompt_complete_ = false;
    bool pending_decode_ = false;
    bool finished_ = false;
    bool failed_ = false;
    FinishReason terminal_ = FinishReason::None;
};
}  // namespace instinct::frontend
