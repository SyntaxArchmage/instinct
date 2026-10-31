#include "scheduler/sequence.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace instinct::scheduler {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

std::optional<Sequence> fail(const char** error, const char* message) {
    if (error != nullptr) *error = message;
    return std::nullopt;
}
}  // namespace

Sequence::Sequence(int id, BlockManager* manager, int prompt_length,
                   int max_new_tokens, int context_length, int reserved_tokens)
    : id_(id),
      manager_(manager),
      prompt_length_(prompt_length),
      max_new_tokens_(max_new_tokens),
      context_length_(context_length),
      reserved_tokens_(reserved_tokens),
      table_(manager) {
    require(prompt_length > 0, "scheduler: prompt_length must be positive");
    require(max_new_tokens >= 0, "scheduler: max_new_tokens must be >= 0");
    require(context_length >= prompt_length,
            "scheduler: context_length cannot be shorter than the prompt");
    // The pool must already have room: admit() checks before constructing, so
    // a failure here is a programming error, not a shortage.
    if (reserved_tokens_ > 0) {
        require(table_.append(reserved_tokens_),
                "scheduler: reserved_tokens does not fit the pool");
    }
}

std::optional<int> Sequence::next_prefill_chunk(int chunk_tokens) {
    require(chunk_tokens > 0, "scheduler: chunk size must be positive");
    if (finished() || prompt_fed_ >= prompt_length_) return std::nullopt;
    const int remaining = prompt_length_ - prompt_fed_;
    const int chunk = std::min(remaining, chunk_tokens);
    prompt_fed_ += chunk;
    return chunk;
}

bool Sequence::advance_decode(int tokens) {
    require(tokens > 0, "scheduler: decode step must advance at least one token");
    if (finished()) return false;
    if (generated_ + tokens > max_new_tokens_) return false;
    if (prompt_length_ + generated_ + tokens > context_length_) return false;
    generated_ += tokens;
    return true;
}

bool Sequence::share_prefix(const Sequence& other) {
    require(other.manager_ == manager_, "scheduler: prefix from another pool");
    require(prompt_fed_ == 0 && generated_ == 0,
            "scheduler: a prefix must precede any fed token");
    require(other.prompt_fed_ == other.prompt_length_,
            "scheduler: only a fully prefed prompt can be forked");
    // The admission already reserved this sequence's whole context; trading it
    // for the shared prefix is what makes the fork cheaper than a re-prefill.
    table_.clear();
    if (!table_.share_prefix(other.table_)) return false;
    if (!table_.append(reserved_tokens_ - table_.length())) return false;
    // The forked sequence has the prompt's tokens already; its later chunks
    // continue from there rather than re-feeding them.
    prompt_fed_ = other.prompt_fed_;
    generated_ = 0;
    return true;
}

void Sequence::finish(SequenceOutcome outcome) {
    require(outcome != SequenceOutcome::Running,
            "scheduler: a finished sequence needs an outcome");
    if (finished()) return;
    outcome_ = outcome;
    table_.clear();  // a finished sequence holds no KV
}

std::optional<Sequence> admit(BlockManager* manager, int id,
                              int prompt_length, int max_new_tokens,
                              int context_length, int active_sequences,
                              const AdmissionLimits& limits,
                              const char** error) {
    if (manager == nullptr || id < 0 || prompt_length <= 0 ||
        max_new_tokens < 0 || limits.max_sequences <= 0 ||
        limits.min_decode_headroom <= 0) {
        return fail(error, "invalid admission arguments");
    }
    if (active_sequences >= limits.max_sequences) {
        return fail(error, "sequence limit reached");
    }
    if (context_length < prompt_length) {
        return fail(error, "prompt exceeds context_length");
    }
    // Reserve everything the sequence can ever use: a sequence that runs out
    // of blocks mid-decode has no checkpoint to retreat to.
    const int headroom = std::min(max_new_tokens, limits.min_decode_headroom);
    const int wanted = std::min(prompt_length + headroom, context_length);

    // Reserve only what the pool can actually hold; the constructor asserts
    // its own reservation, so the shortage is decided here, before it runs.
    const int block_tokens = manager->block_tokens();
    const int need = (wanted + block_tokens - 1) / block_tokens;
    if (manager->free_blocks() < need) {
        return fail(error, "kv pool exhausted");
    }
    return Sequence(id, manager, prompt_length, max_new_tokens, context_length,
                    wanted);
}
}  // namespace instinct::scheduler