// Minimal token-ID HTTP/SSE server. This is an internal transport until the
// tokenizer and OpenAI-compatible schema land.

#include "build_info.h"
#include "frontend/generate.h"
#include "frontend/http.h"
#include "frontend/interleave.h"
#include "frontend/score.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/chat_template.h"
#include "qwen3.8-27b/kv_geometry.h"
#include "qwen3.8-27b/model.h"
#include "scheduler/kv_blocks.h"
#include "scheduler/scheduler.h"
#include "runtime/kv_cache_config.h"
#include "scheduler/prompt_trie.h"
#ifdef INSTINCT_HAVE_CUDA
#include "qwen3.8-27b/cuda/model.h"
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <list>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace {
// A single executor thread drives the model (CUDA shares the legacy default
// stream; the CPU pool tolerates concurrent callers, but the executor is
// serial). Concurrency comes from interleaving prompt chunks, not from
// threads. `--max-queued` bounds how many wait behind the running sequences;
// the next request gets 503.
constexpr int kDefaultMaxQueued = 16;
// One executor thread serves the queue; the number of sequences it drives at
// once is `--max-concurrency` (one by default: the same one-at-a-time shape the
// gate and the readout baseline were measured against). A second thread would
// need its own model stream, so the thread count stays a source constant while
// the sequence cap is an operator setting.
constexpr int kDefaultMaxConcurrency = 1;
constexpr long kMaxConcurrencyOption = 64;
// The scheduler's block size. A block is the unit admission reserves, and the
// pool it comes from is bookkeeping today (BlockManager owns no KV memory):
// what a sequence holds is a claim about memory, not the memory itself. 128
// keeps a block's bookkeeping within one prefill chunk.
constexpr int kKvBlockTokens = 128;
constexpr int kListenBacklog = 16;
// One thread and one request buffer per connection, so the connection cap is
// the server's memory ceiling. Deployment capacity, not a request-validation
// bound: --max-connections sets it, and /model advertises the result. Past a
// few thousand threads the host's limits bind before the model's memory does.
constexpr long kDefaultMaxConnections = 128;
constexpr long kMaxConnectionsOption = 4096;
// A queue deeper than the connection cap can never fill (each connection holds
// one task at a time), so the cap is also the queue's only meaningful bound.
constexpr long kMaxQueuedOption = kMaxConnectionsOption;
// Idle timeout: how long a connection may hold its thread and one of the
// connection slots without sending a request, before the slot is reclaimed.
// 0 disables reclamation (the connection waits for the client or the socket's
// own read timeout), so a deployment that cares about the slot count must not
// use it.
constexpr int kDefaultIdleTimeoutMs = 1000;
constexpr int kMaxIdleTimeoutMs = 3600000;
// The socket read timeout, and the idle fallback when reclamation is off. A
// silent connection still ends here, so a disabled idle timeout cannot park a
// thread forever.
constexpr int kReadTimeoutSeconds = 10;

// SIGINT/SIGTERM wake the accept loop through a self-pipe (write is
// async-signal-safe).
int g_stop_pipe = -1;
volatile std::sig_atomic_t g_stop_requested = 0;

void on_stop_signal(int) {
    if (g_stop_requested != 0) _exit(0);  // second signal forces exit
    g_stop_requested = 1;
    if (g_stop_pipe >= 0) {
        const char byte = 1;
        (void)!write(g_stop_pipe, &byte, 1);
    }
}

// The body limit follows the model (request_body_limit): one token list that
// fills its context has to fit, so this is not a fixed transport constant.
// Compact the connection buffer once its consumed prefix crosses this size.
constexpr std::size_t kCompactBytes = 64 * 1024;

void usage() {
    std::fprintf(
        stderr,
        "usage: instinct-server --model <gguf> [options]\n"
        "  --backend cpu|cuda   default cpu\n"
        "  --host ADDR          default 127.0.0.1\n"
        "  --port PORT          default 8080\n"
        "  --prefill-chunk N    prompt chunk size (default 128)\n"
        "  --idle-timeout-ms N  reclaim an idle connection after N ms "
        "(default 1000; 0 disables)\n"
        "  --max-connections N  concurrent connections before 503 "
        "(default 128)\n"
        "  --max-concurrency N  sequences the executor interleaves (default 1;\n"
        "                       also the scheduler's admission cap)\n"
        "  --background-prefill-chunk N  background prompt chunk size (default 128)\n"
        "  --serve-mode M       foreground (default) or background: the serving path\n"
        "  --max-queued N       requests that may wait behind them (default "
        "16; the\n"
        "                       next one gets 503)\n"
        "  --prefill-cache-tokens N  total cached prompt tokens (default 32768; 0 disables)\n"
        "  --prefill-cache-entries N cached prompt entries (default 8; 0 disables)\n"
        "  --kv-cache-config FILE  kv-cache-config.v1 JSON (default: built-in). Accepted:\n"
        "                       shared_prefix_snapshot, kv_tier host_offload (cuda only,\n"
        "                       needs the prefill cache on), prefill_chunk (overrides\n"
        "                       --prefill-chunk); pending_dedup, semantic_pin,\n"
        "                       persist and paged_radix are rejected until implemented\n"
        "  --build-info         print the source commit this binary was built from and exit\n"
        "endpoints:\n"
        "  GET /health\n"
        "  GET /stats\n"
        "  GET /metrics\n"
        "  GET /model\n"
        "  GET|POST /generate?tokens=1,2&max_new_tokens=8[&stream=1][&speculative=1]\n"
        "  GET|POST /score?tokens=1,2&continuation=3,4\n");
}

const char* reason_phrase(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 417: return "Expectation Failed";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

// The status line on its own, for responses that carry no body (1xx).
std::string status_line(int status) {
    std::string line = "HTTP/1.1 ";
    line += std::to_string(status);
    line += ' ';
    line += reason_phrase(status);
    return line;
}

bool send_all(int fd, std::string_view data) {
    while (!data.empty()) {
        const ssize_t written = send(fd, data.data(), data.size(), MSG_NOSIGNAL);
        if (written < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (written == 0) return false;
        data.remove_prefix(static_cast<std::size_t>(written));
    }
    return true;
}

std::string make_response(int status, const char* content_type, std::string_view body,
                          bool keep_alive = false) {
    std::string response = status_line(status);
    response.reserve(160 + body.size());
    response += "\r\nContent-Type: ";
    response += content_type;
    response += "\r\nContent-Length: ";
    response += std::to_string(body.size());
    response += keep_alive ? "\r\nConnection: keep-alive\r\n\r\n"
                           : "\r\nConnection: close\r\n\r\n";
    response.append(body);
    return response;
}

std::string make_error(int status, std::string_view message, bool keep_alive = false) {
    std::string body(message);
    body += '\n';
    return make_response(status, "text/plain", body, keep_alive);
}

bool send_response(int fd, int status, const char* content_type, std::string_view body,
                   bool keep_alive = false) {
    return send_all(fd, make_response(status, content_type, body, keep_alive));
}

void send_error(int fd, int status, std::string_view message, bool keep_alive = false) {
    (void)send_all(fd, make_error(status, message, keep_alive));
}

// How long a close may spend reading out a peer that is still mid-send.
// Smaller than the keep-alive idle timeout, which already parks a thread per
// connection for far longer, so this window adds no new capacity bound.
constexpr int kCloseDrainMs = 100;

// Half-close, read out what the peer had already sent, then close.
//
// `close()` on a socket with unread bytes queued makes the kernel send RST
// instead of FIN, and a client that gets RST loses the response it was about to
// read -- a refusal then reaches it as a transport error instead of a 413. That
// is exactly the state a refused request leaves behind: the peer sent its whole
// head before it started reading. Every close of an owned connection goes
// through here, so no response path has to remember it. The shutdown tells the
// peer to stop, and the peer's FIN ends the drain at once; only a peer that is
// still sending has to be waited on, so the wait is bounded.
void close_gracefully(int fd) {
    (void)shutdown(fd, SHUT_WR);
    pollfd pending{fd, POLLIN, 0};
    if (poll(&pending, 1, 0) <= 0) {  // nothing queued: no RST to avoid
        (void)close(fd);
        return;
    }
    const auto deadline = std::chrono::steady_clock::now()
                          + std::chrono::milliseconds(kCloseDrainMs);
    char sink[4096];
    while (true) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) break;
        pollfd ready{fd, POLLIN, 0};
        if (poll(&ready, 1, static_cast<int>(left)) <= 0) break;
        if (recv(fd, sink, sizeof sink, 0) <= 0) break;
    }
    (void)close(fd);
}

// Counters exposed by GET /stats and GET /metrics. requests/queue_* count tasks; generation and
// score outcomes are tracked separately because they have different units.
struct ServerStats {
    std::atomic<std::uint64_t> requests{0};
    std::atomic<std::uint64_t> queue_rejected{0};
    std::atomic<std::uint64_t> queue_abandoned{0};
    std::atomic<std::uint64_t> queue_ns{0};
    std::atomic<std::uint64_t> generations{0};
    std::atomic<std::uint64_t> speculative_generations{0};
    std::atomic<std::uint64_t> speculative_drafts{0};
    std::atomic<std::uint64_t> speculative_accepted{0};
    std::atomic<std::uint64_t> prefill_cache_hits{0};
    std::atomic<std::uint64_t> prefill_cache_prefix_hits{0};
    std::atomic<std::uint64_t> prefill_cache_reused_tokens{0};
    std::atomic<std::uint64_t> prefill_cache_misses{0};
    std::atomic<std::uint64_t> prefill_cache_entries{0};
    std::atomic<std::uint64_t> prefill_cache_tokens{0};
    std::atomic<std::uint64_t> prefill_cache_evictions{0};
    std::atomic<std::uint64_t> prefill_cache_capacity_tokens{0};
    std::atomic<std::uint64_t> prefill_cache_capacity_entries{0};
    std::atomic<std::uint64_t> scores{0};
    std::atomic<std::uint64_t> completed{0};
    std::atomic<std::uint64_t> cancelled{0};
    std::atomic<std::uint64_t> failed{0};
    std::atomic<std::uint64_t> score_completed{0};
    std::atomic<std::uint64_t> score_failed{0};
    std::atomic<std::uint64_t> score_cancelled{0};
    std::atomic<std::uint64_t> prompt_tokens{0};
    std::atomic<std::uint64_t> generated_tokens{0};
    std::atomic<std::uint64_t> scored_tokens{0};
    std::atomic<std::uint64_t> generation_ns{0};
    std::atomic<std::uint64_t> score_ns{0};
    std::atomic<std::uint64_t> connections_rejected{0};
    std::atomic<std::uint64_t> requests_reused{0};
};

using TaskClock = std::chrono::steady_clock;
// The executor drives several sequences through one scheduler; these are its
// vocabulary, not every includer's.
using instinct::frontend::InterleavedEvent;
using instinct::frontend::InterleavedResult;
using instinct::frontend::InterleavedSessions;

instinct::frontend::StatsSnapshot make_stats(
    const ServerStats& stats, std::size_t queue_depth, int active) {
    instinct::frontend::StatsSnapshot snapshot;
    snapshot.requests = stats.requests.load();
    snapshot.queue_rejected = stats.queue_rejected.load();
    snapshot.queue_abandoned = stats.queue_abandoned.load();
    snapshot.queue_ns = stats.queue_ns.load();
    snapshot.generations = stats.generations.load();
    snapshot.speculative_generations = stats.speculative_generations.load();
    snapshot.speculative_drafts = stats.speculative_drafts.load();
    snapshot.speculative_accepted = stats.speculative_accepted.load();
    snapshot.prefill_cache_hits = stats.prefill_cache_hits.load();
    snapshot.prefill_cache_prefix_hits = stats.prefill_cache_prefix_hits.load();
    snapshot.prefill_cache_reused_tokens = stats.prefill_cache_reused_tokens.load();
    snapshot.prefill_cache_misses = stats.prefill_cache_misses.load();
    snapshot.prefill_cache_entries = stats.prefill_cache_entries.load();
    snapshot.prefill_cache_tokens = stats.prefill_cache_tokens.load();
    snapshot.prefill_cache_evictions = stats.prefill_cache_evictions.load();
    snapshot.prefill_cache_capacity_tokens =
        stats.prefill_cache_capacity_tokens.load();
    snapshot.prefill_cache_capacity_entries =
        stats.prefill_cache_capacity_entries.load();
    snapshot.scores = stats.scores.load();
    snapshot.completed = stats.completed.load();
    snapshot.cancelled = stats.cancelled.load();
    snapshot.failed = stats.failed.load();
    snapshot.score_completed = stats.score_completed.load();
    snapshot.score_failed = stats.score_failed.load();
    snapshot.score_cancelled = stats.score_cancelled.load();
    snapshot.prompt_tokens = stats.prompt_tokens.load();
    snapshot.generated_tokens = stats.generated_tokens.load();
    snapshot.scored_tokens = stats.scored_tokens.load();
    snapshot.generation_ns = stats.generation_ns.load();
    snapshot.score_ns = stats.score_ns.load();
    snapshot.queue_depth = queue_depth;
    snapshot.connections_rejected = stats.connections_rejected.load();
    snapshot.requests_reused = stats.requests_reused.load();
    snapshot.active = active;
    return snapshot;
}

// Per-response output queue and writer. Generation only appends (bounded)
// chunks; a slow client blocks its own writer instead of the executor. The
// writer drains on the handler thread and does not own the fd; the handler
// keeps its ClientConnection alive until run() returns, and that object closes
// the fd (keep-alive reuses it across responses).
constexpr std::size_t kMaxConnectionBuffer = 1 << 20;

class ResponseWriter {
public:
    static std::shared_ptr<ResponseWriter> create(int fd) {
        return std::shared_ptr<ResponseWriter>(new ResponseWriter(fd));
    }

    // False means dead or over the 1 MiB buffer (the caller should stop
    // generating). A single message larger than the buffer is rejected too.
    bool send(std::string data) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (dead_ || finished_) return false;
            if (buffered_ + data.size() > kMaxConnectionBuffer) return false;
            buffered_ += data.size();
            pending_.push_back(std::move(data));
        }
        ready_.notify_one();
        return true;
    }

    void finish() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            finished_ = true;
        }
        ready_.notify_one();
    }

    // True when the peer closed or the socket failed. POLLRDHUP reports a
    // normal FIN even when unread pipelined bytes are still buffered, which a
    // plain POLLHUP check would miss. A half-close counts as gone: clients must
    // keep their read side open until the response ends.
    bool peer_gone() const {
#ifdef POLLRDHUP
        constexpr short kGoneEvents = POLLERR | POLLHUP | POLLNVAL | POLLRDHUP;
#else
        constexpr short kGoneEvents = POLLERR | POLLHUP | POLLNVAL;
#endif
        pollfd check{fd_, kGoneEvents, 0};
        return poll(&check, 1, 0) > 0 && (check.revents & kGoneEvents) != 0;
    }

    // Runs the writer on the connection's handler thread until the response is
    // finished and drained. The caller owns the fd.
    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            ready_.wait(lock, [this] { return !pending_.empty() || finished_; });
            if (pending_.empty() && finished_) break;
            std::string chunk = std::move(pending_.front());
            pending_.pop_front();
            buffered_ -= chunk.size();
            lock.unlock();
            const bool ok = send_all(fd_, chunk);
            lock.lock();
            if (!ok) {
                dead_ = true;
                break;
            }
        }
        lock.unlock();
    }

private:
    explicit ResponseWriter(int fd) : fd_(fd) {}

    int fd_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::string> pending_;
    std::size_t buffered_ = 0;
    bool finished_ = false;
    bool dead_ = false;
};

// Sends a JSON body, or answers 413 and counts the task failed when the body
// cannot be buffered. The writer buffer is the response's one chance: a body
// over it can never reach the client, so the work must not be counted
// completed. Every response path that produces a JSON body goes through here,
// so the rule is applied once.
template <typename Counters>
bool send_json_body(const std::shared_ptr<ResponseWriter>& writer,
                    std::string body, bool keep_alive, Counters* counters) {
    if (writer->send(make_response(200, "application/json", body, keep_alive))) {
        return true;
    }
    counters->reject();
    (void)writer->send(
        make_error(413, "response exceeds the connection buffer", keep_alive));
    return false;
}

template <typename ModelT>
bool validate_request(const instinct::frontend::GenerateRequest& request,
                      const ModelT& model, std::string* error) {
    const instinct::models::qwen38::Config& config = model.config();
    const auto vocab = static_cast<std::int64_t>(config.vocab_size);
    if (request.eos_token >= vocab) {
        *error = "eos_token is out of range";
        return false;
    }
    // The field and context contract is the frontend's; calling it here keeps
    // the early 400 and the driver's own refusal from drifting apart.
    if (!instinct::frontend::validate_request(model, request, error)) {
        return false;
    }
    if (!instinct::frontend::token_ids_in_range(request.prompt, request.prompt_len,
                                                vocab)) {
        *error = "prompt token is out of range";
        return false;
    }
    if (!instinct::frontend::token_ids_in_range(request.stop_tokens, vocab)) {
        *error = "stop token is out of range";
        return false;
    }
    if (!instinct::frontend::logit_bias_in_range(request.sampling.logit_bias, vocab)) {
        *error = "logit bias token is out of range";
        return false;
    }
    // The draft head is a property of the checkpoint, so this belongs with the
    // other request-vocabulary checks: a client asking for speculative on a
    // model without MTP gets the 400 (and the exact reason) instead of a 500
    // from the driver's first decode step. The predicate and the wording are
    // the frontend's, so this mirror cannot drift from the driver's refusal.
    if (request.speculative && !model.has_draft_head()) {
        *error = std::string(instinct::frontend::kNoDraftHeadError);
        return false;
    }
    return true;
}

// One queued task. ClientConnection owns the fd; ResponseWriter only
// serializes output for the handler thread. The payload variant makes the task
// kind implicit, so a task cannot carry an empty query of the wrong type.
using TaskPayload =
    std::variant<instinct::frontend::GenerateQuery, instinct::frontend::ScoreQuery>;

struct QueuedTask {
    std::shared_ptr<ResponseWriter> writer;
    TaskPayload payload;
    bool keep_alive = false;
    // Absolute deadline from admission; nullopt means no timeout.
    std::optional<TaskClock::time_point> deadline;
    TaskClock::time_point enqueued_at;
};

template <typename Query>
QueuedTask make_task(Query query, int fd) {
    QueuedTask task;
    task.writer = ResponseWriter::create(fd);
    task.enqueued_at = TaskClock::now();
    task.deadline =
        query.timeout_ms > 0
            ? std::optional<TaskClock::time_point>(
                  task.enqueued_at + std::chrono::milliseconds(query.timeout_ms))
            : std::nullopt;
    task.payload = std::move(query);
    return task;
}

inline instinct::frontend::GenerateRequest make_request(
    const instinct::frontend::GenerateQuery& query, int prefill_chunk) {
    instinct::frontend::GenerateRequest request{
        query.tokens.data(), static_cast<int>(query.tokens.size()),
        query.max_new_tokens, query.eos_token, query.sampling, prefill_chunk};
    request.stop_tokens = query.stop_tokens;
    request.speculative = query.speculative;
    return request;
}

// Prompt-only request for cache acquisition. Sources are never decoded, so
// max_new_tokens, EOS and sampling do not affect them.
inline instinct::frontend::GenerateRequest make_prefill_request(
    const std::vector<std::int32_t>& tokens, int prefill_chunk) {
    return {tokens.data(), static_cast<int>(tokens.size()), 1, -1,
            instinct::frontend::kGreedySampling, prefill_chunk};
}

// A prompt cancelled before it produced anything. A speculative result still
// owes its flat draft counters -- the response contract says every speculative
// result carries them, even at zero -- so the two shapes differ. Prompt work
// is not part of the shape: the caller adds what the acquisition forwarded.
inline instinct::frontend::GenerateResult cancelled_prompt(bool speculative) {
    return speculative ? instinct::frontend::cancelled_speculative_result()
                       : instinct::frontend::cancelled_result();
}

// The SSE response head. A stream has no length, so the closing connection is
// its only frame boundary; the driver's token sink appends events after it.
constexpr const char* kSseHead =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
    "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";

// LRU prompt cache for generation. A cached full prompt can be reused exactly
// or as a prefix of a longer request; the source sessions are never decoded,
// so entries stay reusable. The token budget bounds KV residency; at most
// max_entries_ sources (and their fixed GDN state) are retained.
// Prefix hits materialize the extended prompt and write it back, so a growing
// prompt chain reuses the previous full prompt instead of the oldest ancestor.
constexpr std::size_t kDefaultPromptCacheTokens = 32768;
constexpr std::size_t kDefaultPromptCacheEntries = 8;
constexpr std::size_t kMaxPromptCacheEntriesOption = 1024;
// A shared prefix shorter than this is not worth its own cache entry.
constexpr int kMinSharedPrefixTokens = 64;

template <typename ModelT>
class PrefillCache {
public:
    PrefillCache(std::size_t token_budget, std::size_t entry_limit)
        : budget_(token_budget), max_entries_(entry_limit) {}

    // A zero token budget or entry limit disables the cache.
    bool enabled() const { return budget_ != 0 && max_entries_ != 0; }
    // True when a prompt of this length may be stored; callers check this
    // before acquiring so a miss never prefills a source that store() rejects.
    bool eligible(std::size_t prompt_len) const {
        return enabled() && prompt_len > 0 && prompt_len <= budget_;
    }
    // Entries and tokens held on the device. Parked entries are counted apart.
    std::size_t entries() const { return resident_; }
    std::size_t tokens() const { return tokens_; }
    std::size_t evictions() const { return evictions_; }

    // Host tier: an entry the device budget would evict is parked in pinned host
    // memory instead, up to `tokens` prompt tokens, and rebuilt on a hit. Zero
    // disables the tier. Reloading is far cheaper than prefilling again.
    void set_host_budget(std::size_t tokens) { host_budget_ = tokens; }
    std::size_t host_entries() const { return entries_.size() - resident_; }
    std::size_t host_tokens() const { return host_tokens_; }
    std::size_t demotions() const { return demotions_; }
    std::size_t promotions() const { return promotions_; }
    std::uint64_t demote_ns() const { return demote_ns_; }
    std::uint64_t promote_ns() const { return promote_ns_; }

    void set_shared_prefix_snapshot(bool on) { shared_prefix_snapshot_ = on; }
    bool shared_prefix_snapshot() const { return shared_prefix_snapshot_; }
    // Leading tokens of `prompt` that follow a stored prompt's path, whether or
    // not a stored prompt ends there.
    int shared_prefix_len(const std::int32_t* prompt, int prompt_len) const {
        if (prompt_len <= 0) return 0;
        return static_cast<int>(
            trie_.match_depth(prompt, static_cast<std::size_t>(prompt_len)));
    }

    // The longest stored prompt that prefixes `prompt`. A parked entry is
    // rebuilt on the device first; when that fails the entry is dropped and the
    // lookup is a miss.
    const instinct::frontend::Session<ModelT>* find(
        const std::int32_t* prompt, int prompt_len, bool allow_prefix) {
        if (prompt_len <= 0) return nullptr;
        const auto length = static_cast<std::size_t>(prompt_len);
        auto found = index_.find(trie_.longest_prefix(prompt, length, allow_prefix));
        // An entry whose logits are stale cannot answer a request of exactly its
        // length: fall back to a shorter one, so at least one token is forwarded
        // and the logits come out right.
        if (found != index_.end() && !found->second->exact_ok &&
            found->second->prompt.size() == length) {
            found = (allow_prefix && length > 1)
                        ? index_.find(trie_.longest_prefix(prompt, length - 1, true))
                        : index_.end();
        }
        if (found == index_.end()) return nullptr;
        const Iter hit = found->second;
        entries_.splice(entries_.end(), entries_, hit);
        if (hit->image && !promote(hit)) return nullptr;
        return &hit->session;
    }

    // Makes room on the device for a new entry: LRU resident entries are parked
    // in host memory when the tier allows it, and evicted otherwise. Only
    // `store()` calls it: a request cancelled before it prefilled anything has
    // no entry to make room for, and evicting for it would let a flood of short
    // deadlines flush the hot prompt set without ever adding anything.
    void make_room(std::size_t prompt_len) {
        shed_device(prompt_len, nullptr);
    }

    // `exact_ok` is false for a source whose saved logits are not the next-token
    // distribution of exactly this prompt (a finished generation); such an
    // entry only serves strictly longer requests.
    const instinct::frontend::Session<ModelT>* store(
        instinct::frontend::Session<ModelT> session,
        const std::int32_t* prompt, int prompt_len, bool exact_ok = true) {
        if (!enabled() || prompt_len <= 0 ||
            static_cast<std::size_t>(prompt_len) > budget_) {
            return nullptr;
        }
        // One entry per exact prompt: the trie keeps only the newest id, so an
        // older one would be unreachable yet still hold budget.
        if (const std::uint64_t old = trie_.longest_prefix(
                prompt, static_cast<std::size_t>(prompt_len), false)) {
            if (const auto found = index_.find(old); found != index_.end()) {
                drop(found->second);
            }
        }
        make_room(static_cast<std::size_t>(prompt_len));
        const std::uint64_t id = next_id_++;
        trie_.insert(prompt, static_cast<std::size_t>(prompt_len), id);
        entries_.push_back(Entry{std::move(session),
                                 std::vector<std::int32_t>(prompt,
                                                           prompt + prompt_len),
                                 id, std::nullopt, exact_ok});
        index_[id] = std::prev(entries_.end());
        tokens_ += static_cast<std::size_t>(prompt_len);
        ++resident_;
        return &entries_.back().session;
    }

private:
    struct Entry {
        instinct::frontend::Session<ModelT> session;
        std::vector<std::int32_t> prompt;
        std::uint64_t id;
        // Set while the entry's model state lives in host memory.
        std::optional<typename ModelT::HostImage> image;
        bool exact_ok = true;
    };
    using Iter = typename std::list<Entry>::iterator;

    static std::uint64_t since(std::chrono::steady_clock::time_point start) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count());
    }

    Iter first_resident() {
        return std::find_if(entries_.begin(), entries_.end(),
                            [](const Entry& e) { return !e.image; });
    }
    Iter first_parked(const Entry* keep) {
        return std::find_if(entries_.begin(), entries_.end(),
                            [&](const Entry& e) { return e.image && &e != keep; });
    }

    // Removes an entry from the list, the trie, and the counters.
    void drop(Iter it) {
        const std::size_t length = it->prompt.size();
        trie_.erase(it->prompt.data(), length, it->id);
        index_.erase(it->id);
        if (it->image) {
            host_tokens_ -= length;
        } else {
            tokens_ -= length;
            --resident_;
        }
        entries_.erase(it);
    }

    // Parks a resident entry in host memory, evicting the oldest parked entries
    // to fit (never `keep`, which may be null). False when the tier is off, the entry cannot fit,
    // or the copy fails; the caller then evicts it.
    bool demote(Iter it, const Entry* keep) {
        const std::size_t length = it->prompt.size();
        if (host_budget_ == 0 || length > host_budget_) return false;
        // Copy first: a failed copy must not have already evicted parked
        // entries to make room for something that never arrived.
        typename ModelT::HostImage image;
        const auto start = std::chrono::steady_clock::now();
        std::string error;
        if (!it->session.offload(&image, &error)) return false;
        demote_ns_ += since(start);
        while (host_tokens_ + length > host_budget_) {
            const Iter parked = first_parked(keep);
            if (parked == entries_.end()) return false;
            drop(parked);
            ++evictions_;
        }
        it->image = std::move(image);
        tokens_ -= length;
        --resident_;
        host_tokens_ += length;
        ++demotions_;
        return true;
    }

    // Frees device room for `prompt_len` more tokens and one more entry.
    void shed_device(std::size_t prompt_len, const Entry* keep) {
        while (resident_ > 0 &&
               (tokens_ + prompt_len > budget_ || resident_ >= max_entries_)) {
            const Iter victim = first_resident();
            if (!demote(victim, keep)) {
                drop(victim);
                ++evictions_;
            }
        }
    }

    // Rebuilds a parked entry on the device. The entry is already the most
    // recently used, so shedding for it never picks it.
    bool promote(Iter it) {
        const std::size_t length = it->prompt.size();
        shed_device(length, &*it);
        if (tokens_ + length > budget_ || resident_ >= max_entries_) {
            drop(it);
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        std::string error;
        if (!it->session.reload(*it->image, &error)) {
            drop(it);
            return false;
        }
        promote_ns_ += since(start);
        it->image.reset();
        host_tokens_ -= length;
        tokens_ += length;
        ++resident_;
        ++promotions_;
        return true;
    }

    std::list<Entry> entries_;
    std::unordered_map<std::uint64_t, Iter> index_;
    instinct::scheduler::PromptTrie trie_;
    std::uint64_t next_id_ = 1;
    bool shared_prefix_snapshot_ = false;
    std::size_t budget_;
    std::size_t max_entries_;
    std::size_t host_budget_ = 0;
    std::size_t resident_ = 0;
    std::size_t tokens_ = 0;
    std::size_t host_tokens_ = 0;
    std::size_t evictions_ = 0;
    std::size_t demotions_ = 0;
    std::size_t promotions_ = 0;
    std::uint64_t demote_ns_ = 0;
    std::uint64_t promote_ns_ = 0;
};

// Prompt work reported by a cache acquisition. The serial driver prefills
// eagerly, before any result exists, so what it forwarded has to come back with
// the source: `reused_tokens` is the prefix it cloned instead, and `fed_tokens`
// the tokens its own model calls fed (0 for an exact hit, fewer than the prompt
// when a cancellation stopped it partway).
struct AcquiredPrompt {
    std::uint32_t reused_tokens = 0;
    std::uint32_t fed_tokens = 0;
};

// The cache side of an acquisition: whether the prompt was eligible at all and,
// when it hit, the source and the prefix it covers. Both executors look up the
// same way and report the same counters; they differ only in how a missing or
// partial source gets materialized (the serial driver prefills it eagerly, the
// interleaving driver fills it the instant its prompt completes).
template <typename ModelT>
struct CachedSource {
    const instinct::frontend::Session<ModelT>* session = nullptr;
    int prefix_len = 0;  // tokens the source covers; 0 for a miss
    bool eligible = false;
};

template <typename ModelT>
CachedSource<ModelT> lookup_prompt(PrefillCache<ModelT>* cache, ServerStats* stats,
                                   const std::int32_t* prompt, int prompt_len) {
    CachedSource<ModelT> found;
    if (!cache->eligible(static_cast<std::size_t>(prompt_len))) return found;
    found.eligible = true;
    found.session = cache->find(prompt, prompt_len, true);
    if (found.session != nullptr) {
        found.prefix_len = found.session->position();
        ++stats->prefill_cache_hits;
        stats->prefill_cache_reused_tokens.fetch_add(
            static_cast<std::uint64_t>(found.prefix_len),
            std::memory_order_relaxed);
        if (found.prefix_len < prompt_len) ++stats->prefill_cache_prefix_hits;
    } else {
        ++stats->prefill_cache_misses;
    }
    publish_cache_gauges(*cache, stats);
    return found;
}

// The gauges mirror the cache's own state, so every path that can change it
// (a hit, a store, an eviction) republishes them from one place.
template <typename ModelT>
void publish_cache_gauges(const PrefillCache<ModelT>& cache, ServerStats* stats) {
    stats->prefill_cache_entries.store(cache.entries(), std::memory_order_relaxed);
    stats->prefill_cache_tokens.store(cache.tokens(), std::memory_order_relaxed);
    stats->prefill_cache_evictions.store(cache.evictions(),
                                         std::memory_order_relaxed);
}

// Shared-prefix snapshot. When the request shares a prefix with a stored
// prompt and no stored entry ends at that boundary, prefill the prefix once and
// keep it as its own entry, so the next session with the same system prompt or
// tools starts from it. The prefix is a strict prefix of the request; only a
// recurrent state saved at exactly that length can serve it, because the GDN
// state cannot be rolled back. Best effort: a failure here leaves the request
// to the normal path. The prefill is not cancellable and blocks the executor for
// its duration. Call before lookup_prompt so the lookup finds the new entry.
template <typename ModelT>
void ensure_shared_prefix_snapshot(
    const ModelT& model, const instinct::frontend::GenerateRequest& request,
    PrefillCache<ModelT>* cache, ServerStats* stats) {
    if (!cache->shared_prefix_snapshot() ||
        !cache->eligible(static_cast<std::size_t>(request.prompt_len))) {
        return;
    }
    const int shared =
        cache->shared_prefix_len(request.prompt, request.prompt_len);
    if (shared < kMinSharedPrefixTokens || shared >= request.prompt_len) return;
    const auto* base = cache->find(request.prompt, shared, true);
    if (base != nullptr && base->position() == shared) return;

    instinct::frontend::GenerateRequest boundary = request;
    boundary.prompt_len = shared;
    boundary.cancel = {};
    instinct::frontend::PrefillOutcome outcome =
        instinct::frontend::PrefillOutcome::Failed;
    std::string error;
    auto snapshot =
        base != nullptr
            ? instinct::frontend::prefill_from_prefix(model, boundary, *base,
                                                      &outcome, &error)
            : instinct::frontend::prefill_source(model, boundary, &outcome,
                                                 &error);
    if (!snapshot) return;
    cache->store(std::move(*snapshot), request.prompt, shared);
    publish_cache_gauges(*cache, stats);
}

// Returns a prefilled source for cache-eligible requests, storing it on a
// miss. On a hit the returned source may be shorter than the request; callers
// use its position as the reused prefix length. `outcome` distinguishes
// Failed/Cancelled/Complete; the pointer is non-null only for Complete.
template <typename ModelT>
const instinct::frontend::Session<ModelT>* acquire_prefilled_source(
    const ModelT& model, const instinct::frontend::GenerateRequest& request,
    PrefillCache<ModelT>* cache, ServerStats* stats,
    instinct::frontend::PrefillOutcome* outcome, AcquiredPrompt& acquired,
    std::string* error) {
    const auto publish = [&] { publish_cache_gauges(*cache, stats); };
    ensure_shared_prefix_snapshot(model, request, cache, stats);
    const CachedSource<ModelT> found =
        lookup_prompt(cache, stats, request.prompt, request.prompt_len);
    const instinct::frontend::Session<ModelT>* hit = found.session;
    const int hit_len = found.prefix_len;
    if (hit != nullptr) {
        if (hit_len < request.prompt_len) {
            auto full = instinct::frontend::prefill_from_prefix(
                model, request, *hit, outcome, error, &acquired.fed_tokens);
            publish();
            if (*outcome != instinct::frontend::PrefillOutcome::Complete) {
                return nullptr;
            }
            const auto* stored = cache->store(std::move(*full), request.prompt,
                                              request.prompt_len);
            publish();
            if (stored == nullptr) {
                *outcome = instinct::frontend::PrefillOutcome::Failed;
                if (error != nullptr) *error = "extended prompt does not fit cache";
                return nullptr;
            }
            *outcome = instinct::frontend::PrefillOutcome::Complete;
            acquired.reused_tokens = static_cast<std::uint32_t>(found.prefix_len);
            return stored;
        }
        *outcome = instinct::frontend::PrefillOutcome::Complete;
        acquired.reused_tokens = static_cast<std::uint32_t>(found.prefix_len);
        return hit;
    }
    auto source = instinct::frontend::prefill_source(model, request, outcome,
                                                     error, &acquired.fed_tokens);
    publish();
    if (*outcome != instinct::frontend::PrefillOutcome::Complete) return nullptr;
    const auto* stored = cache->store(std::move(*source), request.prompt,
                                      request.prompt_len);
    publish();
    if (stored == nullptr) {
        *outcome = instinct::frontend::PrefillOutcome::Failed;
        if (error != nullptr) *error = "prompt does not fit cache";
        return nullptr;
    }
    return stored;
}

// The executor's share of `TaskQueue`'s active gauge. `pop` takes the count
// under the queue lock and hands back one of these; whichever scope owns it --
// a task guard or the abandoned-path branch -- releases it via the destructor,
// so a `pop` has exactly one matching release site.
class ActiveCount {
public:
    explicit ActiveCount(std::atomic<int>* active) : active_(active) {}
    ~ActiveCount() {
        if (active_ != nullptr) {
            active_->fetch_sub(1, std::memory_order_relaxed);
        }
    }
    ActiveCount(const ActiveCount&) = delete;
    ActiveCount& operator=(const ActiveCount&) = delete;
    ActiveCount(ActiveCount&& other) noexcept : active_(other.active_) {
        other.active_ = nullptr;
    }
    ActiveCount& operator=(ActiveCount&&) = delete;

private:
    std::atomic<int>* active_;
};

// Bounded FIFO between connection threads and the single generation executor.
class TaskQueue {
public:
    explicit TaskQueue(std::size_t capacity) : capacity_(capacity) {}

    // Admits and counts the task under the same lock that pop accounts the
    // handoff, so `requests` and the queue depth can never disagree: a task
    // that is in `requests` is either queued, active, or in an outcome bucket.
    // Fails when the queue is full or closed (shutdown drains what is queued
    // and rejects anything submitted later).
    bool push(QueuedTask task, ServerStats* stats) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stats->requests.fetch_add(1, std::memory_order_relaxed);
            if (closed_ || tasks_.size() >= capacity_) {
                stats->queue_rejected.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            tasks_.push_back(std::move(task));
        }
        ready_.notify_one();
        return true;
    }

    // Blocks until a task is ready or the queue is closed; nullopt means the
    // queue is closed and drained. The handoff also accounts the task: it
    // leaves the queue and enters `active` in the same critical section, so a
    // snapshot can never see it in neither bucket. The count is returned with
    // the task as `ActiveCount`, whose destructor is the one release site on
    // every path (including an abandoned task, where no guard is built).
    std::optional<std::pair<QueuedTask, ActiveCount>> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return closed_ || !tasks_.empty(); });
        return take_locked();
    }

    // The same handoff without waiting. The executor uses it when it has a free
    // slot: it must never block there, because the sequences it already owns
    // need driving whether or not another request has arrived. nullopt means
    // nothing is queued right now (not that the queue is closed -- `pop`
    // reports that).
    std::optional<std::pair<QueuedTask, ActiveCount>> try_pop() {
        const std::lock_guard<std::mutex> lock(mutex_);
        return take_locked();
    }

    // Queue depth and active count read in one critical section. `pop()` takes
    // its count under this same lock, so a snapshot cannot see a task both
    // queued and active (or in neither). A task ending briefly counts in both
    // buckets -- the guards write their outcome before releasing `active`, so
    // that `active == 0` implies every outcome is visible -- and that surplus
    // is the only deviation left.
    std::pair<std::size_t, int> depth_and_active() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return {tasks_.size(), active_.load(std::memory_order_relaxed)};
    }

    void close() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

private:
    // One task leaves the queue and enters `active` in the same critical
    // section, so a snapshot can never see it in neither bucket. The count
    // travels with the task as `ActiveCount`, whose destructor is the one
    // release site on every path (including an abandoned task, where no guard
    // is built).
    std::optional<std::pair<QueuedTask, ActiveCount>> take_locked() {
        if (tasks_.empty()) return std::nullopt;
        QueuedTask task = std::move(tasks_.front());
        tasks_.pop_front();
        active_.fetch_add(1, std::memory_order_relaxed);
        return std::make_pair(std::move(task), ActiveCount(&active_));
    }

    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<QueuedTask> tasks_;
    std::size_t capacity_;
    std::atomic<int> active_{0};
    bool closed_ = false;
};

// Shared scope accounting for executor tasks: active gauge, prompt tokens and
// executor-side elapsed time. Derived guards add the kind-specific counters.
class TaskTimer {
public:
    // `active` was taken by TaskQueue::pop; holding the ActiveCount here makes
    // the derived guard's destructor (which writes the outcome) the release
    // point, so `active == 0` implies every outcome counter is visible.
    TaskTimer(ServerStats* stats, ActiveCount active,
              std::atomic<std::uint64_t> ServerStats::* ns)
        : stats_(stats), active_(std::move(active)), ns_(ns),
          start_(TaskClock::now()) {}

    ~TaskTimer() {
        stats_->prompt_tokens.fetch_add(prompt_, std::memory_order_relaxed);
        (stats_->*ns_).fetch_add(instinct::frontend::elapsed_ns(start_),
                                 std::memory_order_relaxed);
    }

protected:
    void set_prompt(std::size_t prompt) { prompt_ = prompt; }

private:
    ServerStats* stats_;
    ActiveCount active_;  // released last: after this body and the derived guard
    std::atomic<std::uint64_t> ServerStats::* ns_;
    TaskClock::time_point start_;
    std::size_t prompt_ = 0;
};

// Updates /stats exactly once per executed generation, including error and
// cancellation paths.
class GenerationStats : private TaskTimer {
public:
    GenerationStats(ServerStats* stats, ActiveCount active,
                    std::size_t prompt_tokens, bool speculative)
        : TaskTimer(stats, std::move(active), &ServerStats::generation_ns),
          stats_(stats) {
        set_prompt(prompt_tokens);
        stats_->generations.fetch_add(1, std::memory_order_relaxed);
        if (speculative) {
            stats_->speculative_generations.fetch_add(1, std::memory_order_relaxed);
        }
    }

    ~GenerationStats() {
        stats_->generated_tokens.fetch_add(generated_, std::memory_order_relaxed);
        stats_->speculative_drafts.fetch_add(drafts_, std::memory_order_relaxed);
        stats_->speculative_accepted.fetch_add(accepted_,
                                               std::memory_order_relaxed);
        switch (outcome_) {
            case Outcome::Completed:
                stats_->completed.fetch_add(1, std::memory_order_relaxed);
                break;
            case Outcome::Cancelled:
                stats_->cancelled.fetch_add(1, std::memory_order_relaxed);
                break;
            case Outcome::Failed:
                stats_->failed.fetch_add(1, std::memory_order_relaxed);
                break;
        }
    }

    // Records one result and returns whether it was cancelled. Generated
    // tokens accumulate across group samples; a cancelled sample is sticky.
    // The counters themselves are published once, from the destructor, so
    // reject() can still withdraw them.
    bool finish(const instinct::frontend::GenerateResult& result) {
        generated_ += result.tokens.size();
        if (result.speculative) {
            drafts_ += result.speculative->drafts;
            accepted_ += result.speculative->accepted;
        }
        const bool cancelled =
            result.finish_reason == instinct::frontend::FinishReason::Cancelled;
        if (cancelled) {
            outcome_ = Outcome::Cancelled;
        } else if (outcome_ != Outcome::Cancelled) {
            outcome_ = Outcome::Completed;
        }
        return cancelled;
    }

    // The work finished but its response can never be delivered (a body over
    // the writer buffer, say). Counting it completed would claim a response the
    // client never got, and dropping it entirely would remove it from the
    // reconciliation identity -- so it is counted failed, with the token and
    // draft counters withdrawn too: they describe work the client never saw.
    void reject() {
        generated_ = 0;
        drafts_ = 0;
        accepted_ = 0;
        outcome_ = Outcome::Failed;
    }

    void finish_samples(const std::vector<instinct::frontend::GenerateResult>& results) {
        for (const auto& result : results) (void)finish(result);
    }

private:
    enum class Outcome { Completed, Cancelled, Failed };

    ServerStats* stats_;
    std::size_t generated_ = 0;
    std::uint64_t drafts_ = 0;
    std::uint64_t accepted_ = 0;
    Outcome outcome_ = Outcome::Failed;
};

// Score tasks can be cancelled between chunks/candidates; outcomes are
// three-state like GenerationStats.
class ScoringStats : private TaskTimer {
public:
    ScoringStats(ServerStats* stats, ActiveCount active,
                 std::size_t prompt_tokens)
        : TaskTimer(stats, std::move(active), &ServerStats::score_ns),
          stats_(stats) {
        set_prompt(prompt_tokens);
        stats_->scores.fetch_add(1, std::memory_order_relaxed);
    }

    ~ScoringStats() {
        stats_->scored_tokens.fetch_add(scored_, std::memory_order_relaxed);
        switch (outcome_) {
            case Outcome::Completed:
                stats_->score_completed.fetch_add(1, std::memory_order_relaxed);
                break;
            case Outcome::Cancelled:
                stats_->score_cancelled.fetch_add(1, std::memory_order_relaxed);
                break;
            case Outcome::Failed:
                stats_->score_failed.fetch_add(1, std::memory_order_relaxed);
                break;
        }
    }

    void finish_samples(
        const std::vector<instinct::frontend::ScoreResult>& results) {
        std::size_t scored = 0;
        bool cancelled = false;
        for (const auto& result : results) {
            scored += result.logprobs.size();
            cancelled = cancelled || result.cancelled;
        }
        scored_ = scored;
        outcome_ = cancelled ? Outcome::Cancelled : Outcome::Completed;
    }

    // The scored work finished but its response can never be delivered.
    void reject() { outcome_ = Outcome::Failed; }

private:
    enum class Outcome { Completed, Cancelled, Failed };

    ServerStats* stats_;
    std::size_t scored_ = 0;
    Outcome outcome_ = Outcome::Failed;
};

// Shutdown's local SHUT_RD also looks like a peer FIN; while stopping, let the
// drain finish instead of cancelling every in-flight task.
bool peer_abandoned(const std::shared_ptr<ResponseWriter>& writer,
                    const std::atomic<bool>* server_stopping) {
    return !server_stopping->load(std::memory_order_relaxed) &&
           writer->peer_gone();
}

bool task_cancelled(const std::shared_ptr<ResponseWriter>& writer,
                    const std::atomic<bool>* server_stopping,
                    const std::optional<TaskClock::time_point>& deadline) {
    if (peer_abandoned(writer, server_stopping)) return true;
    return deadline.has_value() && TaskClock::now() >= *deadline;
}

std::function<bool()> make_cancel(std::shared_ptr<ResponseWriter> writer,
                                  const std::atomic<bool>* server_stopping,
                                  std::optional<TaskClock::time_point> deadline) {
    return [writer = std::move(writer), server_stopping, deadline] {
        return task_cancelled(writer, server_stopping, deadline);
    };
}

// Aggregates per-result timing into one request-level timings object. The
// cache acquisition time is server-side prompt preparation not visible to the
// driver; a group's shared prefill is already attributed to the first result,
// so summing the results gives the request's prompt time.
//
// `prompt_fed` is how many prompt tokens the request's own model calls
// forwarded -- 0 for an exact cache hit, the whole prompt minus the adopted
// prefix for a miss or a prefix hit, and fewer than the prompt when a
// cancellation stopped it partway. Every result carries its own share and the
// serial driver reports what it forwarded before any result existed, so the
// request's number is their sum: one rule, and a cancellation that happened
// after the prompt was fed still reports the prompt it was. The one rule
// applied here is that a prompt is either forwarded whole or reported as not
// forwarded at all, so prompt_n + cache_n is never a partial prompt a client
// cannot account for.
template <typename Timings>
inline Timings make_prompt_timings(std::size_t prompt_len, std::uint32_t cache_n,
                                   std::uint64_t queue_ns,
                                   std::uint64_t acquire_ns,
                                   std::uint32_t prompt_fed) {
    Timings timings;
    timings.queue_ns = queue_ns;
    const bool whole = prompt_fed == prompt_len - cache_n;
    timings.cache_n = whole ? cache_n : 0;
    timings.prompt_n = whole ? prompt_fed : 0;
    timings.prompt_ns = acquire_ns;
    return timings;
}

// Sums one request's prompt work off its results: every sample of a group
// except the first forwarded nothing, and only the one that ran the prefill
// fed the prompt.
using instinct::frontend::total_prompt_fed;

// Adds one result's share to the request totals. Shared by the vector and the
// single-result overloads, so a timing field cannot be added to one and missed
// in the other.
inline void add_generate_timings(instinct::frontend::RequestTimings* timings,
                                 const instinct::frontend::GenerateResult& result) {
    timings->prompt_ns += result.prefill_ns;
    timings->predicted_n += static_cast<std::uint32_t>(result.tokens.size());
    timings->predicted_ns += result.decode_ns;
    timings->decode_steps += result.decode_steps;
}

// One request, every sample's result: the counts and times are the request's,
// summed. `acquired_fed` is prompt work the serial driver did before the
// results existed (its cache acquisition prefills eagerly), and is passed
// explicitly at every call site: a default would silently under-report exactly
// the work that AcquiredPrompt exists to carry.
inline instinct::frontend::RequestTimings make_timings(
    std::size_t prompt_len, std::uint32_t cache_n, std::uint64_t queue_ns,
    std::uint64_t acquire_ns,
    const std::vector<instinct::frontend::GenerateResult>& results,
    std::uint32_t acquired_fed) {
    auto timings = make_prompt_timings<instinct::frontend::RequestTimings>(
        prompt_len, cache_n, queue_ns, acquire_ns,
        total_prompt_fed(results) + acquired_fed);
    for (const auto& result : results) add_generate_timings(&timings, result);
    return timings;
}

// One result's timings: a single-sample request, which cannot have cloned it.
inline instinct::frontend::RequestTimings make_timings(
    std::size_t prompt_len, std::uint32_t cache_n, std::uint64_t queue_ns,
    std::uint64_t acquire_ns,
    const instinct::frontend::GenerateResult& result,
    std::uint32_t acquired_fed) {
    auto timings = make_prompt_timings<instinct::frontend::RequestTimings>(
        prompt_len, cache_n, queue_ns, acquire_ns,
        result.prompt_fed + acquired_fed);
    add_generate_timings(&timings, result);
    return timings;
}

inline instinct::frontend::ScoreTimings make_timings(
    std::size_t prompt_len, std::uint32_t cache_n, std::uint64_t queue_ns,
    std::uint64_t acquire_ns,
    const std::vector<instinct::frontend::ScoreResult>& results,
    std::uint32_t acquired_fed) {
    auto timings = make_prompt_timings<instinct::frontend::ScoreTimings>(
        prompt_len, cache_n, queue_ns, acquire_ns,
        total_prompt_fed(results) + acquired_fed);
    for (const auto& result : results) {
        timings.prompt_ns += result.prefill_ns;
        timings.scored_n += static_cast<std::uint32_t>(result.logprobs.size());
        timings.forwarded_n += result.forwarded_tokens;
        timings.scored_ns += result.score_ns;
    }
    return timings;
}

template <typename ModelT>
void run_score(const ModelT& model, const instinct::frontend::ScoreQuery& query,
               const std::shared_ptr<ResponseWriter>& writer, bool keep_alive,
               int prefill_chunk, ServerStats* stats, ActiveCount active,
               const std::atomic<bool>* server_stopping,
               std::optional<TaskClock::time_point> deadline,
               PrefillCache<ModelT>* cache, std::uint64_t queue_ns) {
    ScoringStats counters(stats, std::move(active), query.tokens.size());
    std::vector<instinct::frontend::ScoreContinuation> continuations;
    continuations.reserve(query.continuations.size());
    for (const auto& tokens : query.continuations) {
        continuations.push_back({tokens.data(), static_cast<int>(tokens.size())});
    }
    instinct::frontend::ScoreBatchRequest request{
        query.tokens.data(), static_cast<int>(query.tokens.size()),
        continuations.data(), static_cast<int>(continuations.size()),
        prefill_chunk};
    request.cancel = make_cancel(writer, server_stopping, deadline);
    std::string error;
    try {
        const instinct::frontend::Session<ModelT>* source = nullptr;
        AcquiredPrompt acquired;
        std::uint64_t acquire_ns = 0;
        if (cache->eligible(query.tokens.size())) {
            auto acquire = make_prefill_request(query.tokens, prefill_chunk);
            acquire.cancel = request.cancel;
            instinct::frontend::PrefillOutcome outcome =
                instinct::frontend::PrefillOutcome::Failed;
            const auto acquire_started = TaskClock::now();
            source = acquire_prefilled_source(model, acquire, cache, stats,
                                              &outcome, acquired, &error);
            acquire_ns = instinct::frontend::elapsed_ns(acquire_started);
            if (outcome == instinct::frontend::PrefillOutcome::Failed) {
                (void)writer->send(make_error(500, error, keep_alive));
                return;
            }
            // Cancelled leaves source null; scoring's own cancel check returns
            // the cancelled result (the disconnect/deadline predicate is sticky).
        }
        const auto results = instinct::frontend::score_continuations(
            model, request, &error, source);
        if (!results) {
            (void)writer->send(make_error(500, error, keep_alive));
            return;
        }
        // The request's prompt work is what the acquisition fed plus what the
        // results report; make_prompt_timings applies the whole-or-nothing rule,
        // so a prompt cancelled partway still reports 0/0 while its time shows.
        const auto timings = make_timings(
            query.tokens.size(), acquired.reused_tokens, queue_ns, acquire_ns,
            *results, acquired.fed_tokens);
        counters.finish_samples(*results);
        if (peer_abandoned(writer, server_stopping)) return;
        const std::string body =
            results->size() > 1
                ? instinct::frontend::json_score_results(*results, timings)
                : instinct::frontend::json_score_result(results->front(), timings);
        (void)send_json_body(writer, body, keep_alive, &counters);
    } catch (const std::exception& exception) {
        (void)writer->send(make_error(500, exception.what(), keep_alive));
    }
}

template <typename ModelT>
void run_generation(const ModelT& model, const instinct::frontend::GenerateQuery& query,
                    const std::shared_ptr<ResponseWriter>& writer, bool keep_alive,
                    int prefill_chunk, ServerStats* stats, ActiveCount active,
                    const std::atomic<bool>* server_stopping,
                    std::optional<TaskClock::time_point> deadline,
                    PrefillCache<ModelT>* cache, std::uint64_t queue_ns) {
    GenerationStats counters(stats, std::move(active), query.tokens.size(),
                             query.speculative);
    // The serial driver is reached only by requests the interleaving driver
    // refuses (MTP drafting), which are single-sample by construction -- n > 1
    // is the driver's. Answering one sample of a group here would silently drop
    // the rest, so the invariant is stated where it is relied on.
    if (query.samples != 1) {
        counters.reject();
        (void)writer->send(make_error(
            400, "serial generation is single-sample; n > 1 is the driver's",
            keep_alive));
        return;
    }
    using instinct::frontend::StepResult;
    instinct::frontend::GenerateRequest request =
        make_request(query, prefill_chunk);
    request.cancel = make_cancel(writer, server_stopping, deadline);
    const bool cache_eligible = cache->eligible(query.tokens.size());
    std::string error;
    bool stream_started = false;
    try {
        if (!query.stream) {
            std::optional<instinct::frontend::GenerateResult> result;
            instinct::frontend::RequestTimings timings;
            if (cache_eligible) {
                instinct::frontend::PrefillOutcome outcome;
                AcquiredPrompt acquired;
                const auto acquire_started = TaskClock::now();
                const auto* source = acquire_prefilled_source(
                    model, request, cache, stats, &outcome, acquired, &error);
                const std::uint64_t acquire_ns =
                    instinct::frontend::elapsed_ns(acquire_started);
                if (outcome == instinct::frontend::PrefillOutcome::Failed) {
                    (void)writer->send(make_error(500, error, keep_alive));
                    return;
                }
                if (outcome == instinct::frontend::PrefillOutcome::Cancelled) {
                    result = cancelled_prompt(query.speculative);
                    timings = make_timings(query.tokens.size(), 0, queue_ns,
                                           acquire_ns, *result,
                                           acquired.fed_tokens);
                } else {
                    result = instinct::frontend::generate_from_prefilled(
                        model, request, *source, &error);
                    if (result) {
                        timings = make_timings(query.tokens.size(),
                                               acquired.reused_tokens, queue_ns,
                                               acquire_ns, *result,
                                               acquired.fed_tokens);
                    }
                }
            } else {
                result = instinct::frontend::generate(model, request, &error);
                if (result) {
                    // No cache path: the driver forwarded the whole prompt
                    // itself, and its result carries that count.
                    timings = make_timings(query.tokens.size(), 0, queue_ns, 0,
                                           *result, 0);
                }
            }
            if (!result) {
                (void)writer->send(make_error(500, error, keep_alive));
                return;
            }
            (void)counters.finish(*result);
            if (peer_abandoned(writer, server_stopping)) return;
            const std::string body = instinct::frontend::json_generate_result(
                *result, timings);
            (void)send_json_body(writer, body, keep_alive, &counters);
            return;
        }

        if (!writer->send(kSseHead)) {
            return;
        }
        stream_started = true;
        std::string event;
        event.reserve(64);
        const auto on_token = [&](const StepResult& step) {
            instinct::frontend::append_sse_token_event(event, step);
            return writer->send(std::move(event));
        };
        std::optional<instinct::frontend::GenerateResult> result;
        instinct::frontend::RequestTimings timings;
        if (!cache_eligible) {
            result = instinct::frontend::generate_stream(model, request, on_token,
                                                         &error);
            if (result) {
                timings = make_timings(query.tokens.size(), 0, queue_ns, 0,
                                       *result, 0);
            }
        } else {
            instinct::frontend::PrefillOutcome outcome;
            AcquiredPrompt acquired;
            const auto acquire_started = TaskClock::now();
            const auto* source = acquire_prefilled_source(
                model, request, cache, stats, &outcome, acquired, &error);
            const std::uint64_t acquire_ns =
                instinct::frontend::elapsed_ns(acquire_started);
            if (outcome == instinct::frontend::PrefillOutcome::Complete) {
                result = instinct::frontend::generate_from_prefilled_stream(
                    model, request, *source, on_token, &error);
            } else if (outcome ==
                       instinct::frontend::PrefillOutcome::Cancelled) {
                result = cancelled_prompt(query.speculative);
            }
            if (result) {
                timings = make_timings(query.tokens.size(),
                                       acquired.reused_tokens, queue_ns,
                                       acquire_ns, *result,
                                       acquired.fed_tokens);
            }
        }
        if (!result) {
            std::fprintf(stderr, "stream failed: %s\n", error.c_str());
            (void)writer->send(
                instinct::frontend::sse_error_event("generation failed"));
            return;
        }
        (void)counters.finish(*result);
        (void)writer->send(
            instinct::frontend::sse_finish_event(*result, timings));
    } catch (const std::exception& exception) {
        (void)writer->send(
            stream_started
                ? instinct::frontend::sse_error_event("internal error")
                : make_error(500, exception.what()));
    }
}

// A generation the interleaving driver owns from admission to response. The
// writer and its stats guard live here, not in the executor frame, because the
// sequence finishes on a later run_once() call: the task that was popped cannot
// be answered at the moment it is admitted.
template <typename ModelT>
struct DrivenGeneration {
    std::shared_ptr<ResponseWriter> writer;
    instinct::frontend::GenerateRequest request;
    std::vector<std::int32_t> prompt;  // request.prompt points into this
    std::optional<TaskClock::time_point> deadline;
    std::unique_ptr<GenerationStats> counters;
    std::string event;  // one SSE frame, handed to the writer per token
    std::uint64_t queue_ns = 0;
    std::uint64_t acquire_ns = 0;  // cache lookup, clone and admission
    std::uint32_t cache_n = 0;     // prompt tokens adopted instead of fed
    bool keep_alive = false;
    bool stream = false;
    // Store this prompt once the driver reports it complete. An exact hit is
    // already in the cache; re-storing it would duplicate the entry and evict a
    // still-hot neighbour.
    bool cache_store = false;
    int samples = 1;
};

// A task the driver cannot own, held until the model is free. At most one, and
// the executor stops taking work from the queue behind it, so FIFO order
// survives.
struct DeferredTask {
    QueuedTask task;
    ActiveCount active;
    std::uint64_t queue_ns = 0;
};

// What the executor is configured with. A struct rather than five positional
// parameters: `prefill_chunk` and `max_concurrency` are adjacent integers, and
// swapping them would bind silently.
struct ExecutorOptions {
    int prefill_chunk = instinct::frontend::kDefaultPrefillChunk;
    int max_concurrency = kDefaultMaxConcurrency;
    std::size_t cache_max_tokens = 0;
    std::size_t cache_max_entries = 0;
    instinct::scheduler::ServeMode serve_mode =
        instinct::scheduler::ServeMode::Foreground;
    int background_prefill_chunk = 128;
    bool shared_prefix_snapshot = false;
    std::size_t host_cache_tokens = 0;
    bool cache_generated_tokens = false;
};

template <typename ModelT>
void run_executor(const ModelT& model, TaskQueue* queue,
                  const ExecutorOptions& options, ServerStats* stats,
                  const std::atomic<bool>* server_stopping) {
    const int prefill_chunk = options.prefill_chunk;
    const int max_concurrency = options.max_concurrency;
    PrefillCache<ModelT> cache(options.cache_max_tokens,
                               options.cache_max_entries);
    cache.set_shared_prefix_snapshot(options.shared_prefix_snapshot);
    cache.set_host_budget(options.host_cache_tokens);
    if (options.host_cache_tokens != 0) {
        // Keep released pinned blocks for reuse, bounded by what the host tier
        // can hold: its KV rows, one GDN state per parked entry (64 at most
        // assumed), and a little slack. Pinning a fresh block costs far more
        // than the copy it serves.
        std::string geometry_error;
        if (const auto geometry = instinct::models::qwen38::kv_geometry(
                model.config(), &geometry_error)) {
            ModelT::set_host_image_pool_limit(
                options.host_cache_tokens * geometry->bytes_per_token +
                64 * geometry->gdn_state_bytes + (std::size_t{256} << 20));
        }
    }
    // The pool is admission's claim about how many sequences may hold KV at
    // once, not KV memory itself (BlockManager owns none). One full context per
    // concurrent sequence is the widest claim a request can make, so the pool
    // never refuses a request the cap allows; the device ceiling is the model's
    // (design 11 leaves block-backed KV residency OPEN).
    const int context = static_cast<int>(model.config().context_length);
    const int per_sequence =
        instinct::scheduler::blocks_for(kKvBlockTokens, context);
    instinct::scheduler::BlockManager manager(kKvBlockTokens,
                                              per_sequence * max_concurrency);
    instinct::scheduler::AdmissionLimits limits;
    limits.max_sequences = max_concurrency;
    // Claim the whole sequence, not just the prompt: the pool is the executor's
    // statement about how much KV a request may use while it runs, and a
    // sequence decodes until its budget or the context ends it. The pool is
    // sized for exactly that, so this claim never refuses an admitted request.
    limits.min_decode_headroom = context;
    instinct::scheduler::Scheduler scheduler(&manager, prefill_chunk, limits,
                                             options.serve_mode,
                                             options.background_prefill_chunk);

    std::unordered_map<int, DrivenGeneration<ModelT>> live;

    // The driver's three channels back into the request: a token on its way to
    // a streamed response, the instant the prompt completes (the only state a
    // prompt cache may clone), and the cancel check that bounds a disconnect to
    // one chunk.
    const auto on_token = [&](int id,
                              const instinct::frontend::StepResult& step) {
        const auto entry = live.find(id);
        if (entry == live.end() || !entry->second.stream) return true;
        instinct::frontend::append_sse_token_event(entry->second.event, step);
        return entry->second.writer->send(std::move(entry->second.event));
    };
    const auto cancel = [&](int id) {
        const auto entry = live.find(id);
        if (entry == live.end()) return false;
        return task_cancelled(entry->second.writer, server_stopping,
                              entry->second.deadline);
    };
    const auto on_prompt = [&](int id,
                               const instinct::frontend::Session<ModelT>& session) {
        const auto entry = live.find(id);
        if (entry == live.end() || !entry->second.cache_store) return;
        auto& driven = entry->second;
        const int prompt_len = static_cast<int>(driven.prompt.size());
        // A source is a completed prompt with nothing generated -- exactly what
        // the driver's session is at this instant.
        std::string error;
        auto source = instinct::frontend::make_session(
            model, driven.request, driven.request.sampling, &error);
        if (!source) return;
        if (!source->adopt_prefilled(session, driven.prompt.data(), prompt_len,
                                     &error)) {
            return;
        }
        (void)cache.store(std::move(*source), driven.prompt.data(), prompt_len);
        publish_cache_gauges(cache, stats);
    };
    // Cache the finished sequence (prompt plus what it generated) for the next
    // turn. The last sampled token is never decoded, so the state covers
    // position() tokens: the prompt and every generated token but the last.
    const auto on_sample = [&](int id,
                               const instinct::frontend::Session<ModelT>& session,
                               instinct::frontend::FinishReason reason) {
        if (!options.cache_generated_tokens) return;
        if (reason != instinct::frontend::FinishReason::Eos &&
            reason != instinct::frontend::FinishReason::Stop &&
            reason != instinct::frontend::FinishReason::MaxTokens) {
            return;
        }
        const auto entry = live.find(id);
        if (entry == live.end() || entry->second.samples != 1) return;
        const auto& driven = entry->second;
        const int total = session.position();
        const int prompt_len = static_cast<int>(driven.prompt.size());
        const auto& generated = session.tokens();
        if (total <= prompt_len ||
            static_cast<std::size_t>(total - prompt_len) > generated.size() ||
            !cache.eligible(static_cast<std::size_t>(total))) {
            return;
        }
        std::vector<std::int32_t> sequence(driven.prompt);
        sequence.insert(sequence.end(), generated.begin(),
                        generated.begin() + (total - prompt_len));
        std::string error;
        auto source = instinct::frontend::make_session(
            model, driven.request, driven.request.sampling, &error);
        if (!source || !source->adopt_decoded(session, sequence.data(), total, &error)) {
            return;
        }
        (void)cache.store(std::move(*source), sequence.data(), total, false);
        publish_cache_gauges(cache, stats);
    };
    InterleavedSessions<ModelT> driver(model, &scheduler, on_token, cancel,
                                       on_prompt, max_concurrency, on_sample);

    // Everything a popped task owes before it runs: the abandoned check, the
    // queue-latency readout (a wait that expired while queued is not latency of
    // a served request), and, for the driver, nothing else. nullopt means the
    // task is gone -- answered here -- and must not be run.
    const auto account = [&](QueuedTask& task) -> std::optional<std::uint64_t> {
        if (peer_abandoned(task.writer, server_stopping)) {
            ++stats->queue_abandoned;
            task.writer->finish();
            return std::nullopt;
        }
        const std::uint64_t queue_ns =
            instinct::frontend::elapsed_ns(task.enqueued_at);
        const bool deadline_expired =
            task.deadline.has_value() && TaskClock::now() >= *task.deadline;
        if (!deadline_expired) {
            stats->queue_ns.fetch_add(queue_ns, std::memory_order_relaxed);
        }
        return queue_ns;
    };

    // Admission runs here, on the executor thread, so a refusal can be a
    // synchronous answer. It happens before the task is live: a request that is
    // not admitted still has its writer.
    const auto admit_generation = [&](QueuedTask& task,
                                      instinct::frontend::GenerateQuery& query,
                                      ActiveCount active, std::uint64_t queue_ns) {
        DrivenGeneration<ModelT> entry;
        entry.writer = task.writer;
        entry.keep_alive = task.keep_alive;
        entry.stream = query.stream;
        entry.deadline = task.deadline;
        entry.queue_ns = queue_ns;
        // The request is built before the prompt moves: make_request points at the
        // query's tokens, and the line after re-points it at the buffer the
        // entry now owns. The query is dead past this point, so the move is the
        // only copy the prompt gets here (the driver takes its own from the
        // request it is handed).
        entry.request = make_request(query, prefill_chunk);
        entry.prompt = std::move(query.tokens);
        entry.request.prompt = entry.prompt.data();
        entry.request.prompt_len = static_cast<int>(entry.prompt.size());
        // The driver consults its own CancelCheck before each chunk; the
        // request-level callable belongs to the serial drivers.
        entry.request.cancel = {};
        entry.counters = std::make_unique<GenerationStats>(
            stats, std::move(active), entry.prompt.size(), false);

        const int prompt_len = static_cast<int>(entry.prompt.size());
        const auto started = TaskClock::now();
        ensure_shared_prefix_snapshot(model, entry.request, &cache, stats);
        const CachedSource<ModelT> found =
            lookup_prompt(&cache, stats, entry.prompt.data(), prompt_len);
        entry.cache_n = static_cast<std::uint32_t>(found.prefix_len);
        // An exact hit is already cached; re-storing it would duplicate the
        // entry and evict a still-hot neighbour. A miss or a prefix hit has to
        // be stored once the driver's prompt completes.
        entry.cache_store = found.eligible && found.prefix_len < prompt_len;
        entry.samples = query.samples;

        std::string error;
        // A group is one request with one prompt: the driver runs its samples
        // one at a time on a single sequence, cloning the completed prompt
        // between them (what generate_samples does on the serial path).
        const auto admitted = driver.submit(
            entry.request, &error,
            {found.session, query.samples});
        entry.acquire_ns = instinct::frontend::elapsed_ns(started);
        if (!admitted) {
            // The queue took it but the pool would not: the task still has to
            // land in an outcome bucket, and its client has to hear why.
            entry.counters->reject();
            (void)entry.writer->send(
                make_error(503, error.empty() ? "server busy" : error,
                           entry.keep_alive));
            entry.writer->finish();
            return;
        }
        // The stream head goes out only once the sequence is admitted: a stream
        // that starts has something behind it, and a refused one can still be a
        // status line instead of an empty 200.
        if (entry.stream && !entry.writer->send(kSseHead)) {
            entry.counters->reject();
            driver.cancel(*admitted);
            entry.writer->finish();
            return;
        }
        live.emplace(*admitted, std::move(entry));
    };

    const auto finish_generation = [&](InterleavedResult& done) {
        const auto found = live.find(done.request_id);
        if (found == live.end()) return;
        DrivenGeneration<ModelT> entry = std::move(found->second);
        live.erase(found);
        const auto& writer = entry.writer;
        // A stream that already started has no status line left to send, so
        // the failure goes in-band; a JSON response still gets its 500.
        if (done.failed) {
            // A truncated result is not a result: the client gets the model's
            // reason.
            (void)writer->send(
                entry.stream
                    ? instinct::frontend::sse_error_event("generation failed")
                    : make_error(500, done.error, entry.keep_alive));
            writer->finish();
            return;
        }
        // The request reports what its own model calls forwarded, so one that
        // interleaved with others reports the same numbers as a serial one.
        // An admitted request's prefix was cloned by the driver, so nothing was
        // prefilled outside its own results.
        const auto timings = make_timings(entry.prompt.size(), entry.cache_n,
                                          entry.queue_ns, entry.acquire_ns,
                                          done.results, 0);
        (void)entry.counters->finish_samples(done.results);
        if (entry.stream) {
            (void)writer->send(instinct::frontend::sse_finish_event(
                done.results.front(), timings));
            writer->finish();
            return;
        }
        if (peer_abandoned(writer, server_stopping)) {
            writer->finish();
            return;
        }
        const std::string body =
            done.results.size() > 1
                ? instinct::frontend::json_generate_results(done.results, timings)
                : instinct::frontend::json_generate_result(done.results.front(),
                                                           timings);
        (void)send_json_body(writer, body, entry.keep_alive,
                             entry.counters.get());
        writer->finish();
    };

    // Requests the driver cannot own keep their serial driver, run only when no
    // sequence is live (a second owner of the model would corrupt both).
    const auto run_serially = [&](QueuedTask& task, ActiveCount active,
                                  std::uint64_t queue_ns) {
        if (auto* query =
                std::get_if<instinct::frontend::GenerateQuery>(&task.payload)) {
            run_generation(model, *query, task.writer, task.keep_alive,
                           prefill_chunk, stats, std::move(active),
                           server_stopping, task.deadline, &cache, queue_ns);
        } else {
            run_score(model, std::get<instinct::frontend::ScoreQuery>(task.payload),
                      task.writer, task.keep_alive, prefill_chunk, stats,
                      std::move(active), server_stopping, task.deadline, &cache,
                      queue_ns);
        }
        task.writer->finish();
    };

    std::optional<DeferredTask> deferred;
    // Answers every live sequence with 500 and releases it. Used for the
    // driver's own contract violation (an exception), which is the one case
    // where the sequences cannot be trusted to finish on their own.
    const auto abort_live = [&](const char* reason) {
        std::fprintf(stderr, "executor: %s\n", reason);
        for (auto& [id, entry] : live) {
            entry.counters->reject();
            (void)entry.writer->send(make_error(500, reason, entry.keep_alive));
            entry.writer->finish();
            driver.cancel(id);
        }
        live.clear();
    };

    // One handoff's fate, decided in one place so the two loops below cannot
    // disagree about who owns what: admit it to the driver, hold it until the
    // model is free (a request the driver cannot own), or run it now.
    const auto dispatch = [&](QueuedTask& task, ActiveCount active,
                              std::uint64_t queue_ns, bool may_defer) {
        // The requests the driver can own. Everything else (a score batch,
        // MTP drafting) keeps its serial driver and runs when the model is
        // free: one owner of the model at a time.
        auto* query = std::get_if<instinct::frontend::GenerateQuery>(&task.payload);
        if (query != nullptr && !query->speculative) {
            admit_generation(task, *query, std::move(active), queue_ns);
        } else if (may_defer) {
            deferred.emplace(
                DeferredTask{std::move(task), std::move(active), queue_ns});
        } else {
            run_serially(task, std::move(active), queue_ns);
        }
    };

    std::vector<InterleavedResult> done;
    while (true) {
        if (!live.empty()) {
            // Live sequences are driven whether or not anything new arrives, so
            // a free slot is filled without ever blocking on the queue.
            while (!deferred && driver.active() < max_concurrency) {
                auto handoff = queue->try_pop();
                if (!handoff) break;
                const auto queue_ns = account(handoff->first);
                if (!queue_ns) continue;  // abandoned: answered, never run
                dispatch(handoff->first, std::move(handoff->second),
                         *queue_ns, true);
            }
            done.clear();
            try {
                // max_batch == 1 keeps the serial step() path; a larger cap
                // hands out a scheduler group and runs one decode_batch.
                const auto event = driver.run(&done);
                // Unreachable: an admitted sequence always has work, so the
                // driver always hands one out.
                if (event == InterleavedEvent::Idle) {
                    abort_live("driver went idle with work live");
                }
            } catch (const std::exception& exception) {
                abort_live(exception.what());
            }
            for (InterleavedResult& finished : done) finish_generation(finished);
            continue;
        }
        // Nothing is live: the model is free, so the next task may be one the
        // driver cannot own, and it runs to completion exactly as before.
        if (deferred) {
            DeferredTask held = std::move(*deferred);
            deferred.reset();
            run_serially(held.task, std::move(held.active), held.queue_ns);
            continue;
        }
        auto handoff = queue->pop();
        if (!handoff) break;  // closed and drained
        const auto queue_ns = account(handoff->first);
        if (!queue_ns) continue;
        dispatch(handoff->first, std::move(handoff->second), *queue_ns, false);
    }
    if (options.host_cache_tokens != 0) {
        std::fprintf(stderr,
                     "instinct-server: host tier: demotions=%zu (%.1f ms) "
                     "promotions=%zu (%.1f ms) parked=%zu entries / %zu tokens\n",
                     cache.demotions(), static_cast<double>(cache.demote_ns()) / 1e6,
                     cache.promotions(), static_cast<double>(cache.promote_ns()) / 1e6,
                     cache.host_entries(), cache.host_tokens());
    }
}

// Owns one accepted fd for the lifetime of its handler thread. The registry
// owns it; the handler borrows it and calls remove() last, so the destructor
// closes the fd exactly once, after shutdown has stopped using it.
class ClientConnection {
public:
    explicit ClientConnection(int fd) : fd_(fd) {}
    ~ClientConnection() { close_gracefully(fd_); }
    ClientConnection(const ClientConnection&) = delete;
    ClientConnection& operator=(const ClientConnection&) = delete;

    int fd() const { return fd_; }

    // False once shutdown started: the handler should stop reading.
    bool begin_read() const {
        return !stopping_.load(std::memory_order_acquire);
    }

    // Shuts down the read side: a blocked recv wakes with EOF, while in-flight
    // responses can still write.
    void stop_reads() {
        stopping_.store(true, std::memory_order_release);
        (void)shutdown(fd_, SHUT_RD);
    }

private:
    int fd_;
    std::atomic<bool> stopping_{false};
};

// Owns every live connection, so shutdown can wake idle keep-alive handlers
// instead of waiting for the socket read timeout. The handler thread borrows
// its ClientConnection and calls remove() last; remove() destroys the
// connection (closing the fd) outside the registry lock, so stop_reads() never
// sees a closed descriptor and wait_idle() returns only after every fd closed.
class ConnectionRegistry {
public:
    // Registers `fd` and returns a borrowed pointer valid until remove().
    // Returns null when `capacity` connections are already live, leaving the
    // fd open so the caller can answer and close it. The bound is enforced
    // here, by the structure that owns the connections, so no accept path can
    // grow past it.
    explicit ConnectionRegistry(std::size_t capacity) : capacity_(capacity) {}

    ClientConnection* add(int fd) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (live_.size() >= capacity_) return nullptr;
        auto connection = std::make_unique<ClientConnection>(fd);
        ClientConnection* raw = connection.get();
        live_.emplace(raw, std::move(connection));
        return raw;
    }

    void remove(ClientConnection* connection) {
        std::unique_ptr<ClientConnection> owned;
        bool last = false;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            const auto entry = live_.find(connection);
            if (entry == live_.end()) return;
            owned = std::move(entry->second);
            live_.erase(entry);
            last = live_.empty();
        }
        owned.reset();  // closes the fd before reporting idle
        if (last) idle_.notify_all();
    }

    // One-shot: wakes every reader; later begin_read() calls observe the
    // per-connection latch and return without recv.
    void stop_reads() {
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& entry : live_) entry.second->stop_reads();
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [this] { return live_.empty(); });
    }

private:
    std::mutex mutex_;
    std::condition_variable idle_;
    const std::size_t capacity_;
    std::unordered_map<ClientConnection*, std::unique_ptr<ClientConnection>> live_;
};

template <typename ModelT>
void handle_client(ClientConnection& client, const ModelT& model,
                   std::int32_t eos_token, int prefill_chunk,
                   std::string_view model_info, std::size_t max_body_bytes,
                   int idle_timeout_ms, TaskQueue* queue, ServerStats* stats) {
    const int fd = client.fd();
    timeval timeout{};
    timeout.tv_sec = kReadTimeoutSeconds;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
    timeout.tv_sec = 30;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
    const int nodelay = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof nodelay);

    std::string buffer;
    std::size_t offset = 0;  // bytes of `buffer` already consumed
    char chunk[4096];
    bool served = false;
    while (true) {
        if (!client.begin_read()) return;
        // Before the first request this bounds how long a client may hold a
        // slot without sending anything; between requests (keep-alive) it
        // bounds the wait for the next one. Both are idle waits, so both use
        // the advertised timeout, and a pipelined request already in the
        // buffer skips it entirely. 0 disables reclamation: no poll deadline,
        // so the socket's own read timeout is the only bound.
        if (offset == buffer.size() && idle_timeout_ms > 0) {
            pollfd idle{fd, POLLIN, 0};
            const int ready = poll(&idle, 1, idle_timeout_ms);
            if (ready < 0) {
                if (errno == EINTR) continue;
                return;
            }
            if (ready == 0) return;  // idle timeout: reclaim the slot
        }
        std::string error;
        instinct::frontend::HttpRequest request;
        const auto pending = [&] {
            return std::string_view(buffer).substr(offset);
        };
        auto status = instinct::frontend::parse_http_request(
            pending(), instinct::frontend::kMaxHeaderBytes, max_body_bytes,
            &request, &error);
        // A client that sent `Expect: 100-continue` waits for the interim
        // response before uploading; answering it is what keeps a large body
        // from stalling for a full second. The parser reports the expectation
        // as soon as the headers frame, so it is sent once per request.
        bool continue_sent = false;
        while (status == instinct::frontend::HttpParseStatus::Incomplete) {
            if (request.expect_continue && !continue_sent) {
                // An interim response is its status line plus an empty
                // header block and no body.
                (void)send_all(fd, status_line(100) + "\r\n\r\n");
                continue_sent = true;
            }
            // A framed request only needs the bytes still missing, so the
            // body is read by counting instead of re-parsing the head on
            // every chunk.
            if (request.bytes_needed != 0) {
                buffer.reserve(offset + request.consumed);
            }
            const std::size_t want =
                request.bytes_needed == 0
                    ? sizeof chunk
                    : std::min(request.bytes_needed, sizeof chunk);
            const ssize_t received = recv(fd, chunk, want, 0);
            if (received < 0 && errno == EINTR) continue;
            if (received <= 0) return;  // timeout/EOF
            buffer.append(chunk, static_cast<std::size_t>(received));
            // A head still being read must be re-parsed; a framed one only
            // once its last byte arrives.
            if (request.bytes_needed == 0 ||
                instinct::frontend::request_frame_complete(request, pending())) {
                status = instinct::frontend::parse_http_request(
                    pending(), instinct::frontend::kMaxHeaderBytes,
                    max_body_bytes, &request, &error);
            }
        }
        if (status == instinct::frontend::HttpParseStatus::ExpectationFailed) {
            send_error(fd, 417, error);
            return;
        }
        if (status == instinct::frontend::HttpParseStatus::TooLarge) {
            send_error(fd, 413, error);
            return;
        }
        if (status != instinct::frontend::HttpParseStatus::Complete) {
            send_error(fd, 400, error);
            return;
        }
        const bool keep_alive = request.keep_alive;
        // The token-ID protocol lives in the query; a POST body supplies it
        // when the target carries no query of its own.
        const std::string_view query =
            instinct::frontend::generate_query_text(request);

        const auto admit = [&](QueuedTask task, bool response_keep_alive) {
            task.keep_alive = response_keep_alive;
            auto writer = task.writer;
            // A task admitted after the first request on this fd is a reuse;
            // counting it here keeps `requests_reused <= requests` true by
            // construction (a rejected admission is still a reuse of the slot).
            if (served) ++stats->requests_reused;
            if (!queue->push(std::move(task), stats)) {
                (void)writer->send(
                    make_error(503, "server busy", response_keep_alive));
                writer->finish();
            }
            writer->run();
            return response_keep_alive;
        };

        // Both readouts come from one snapshot taken under the queue lock.
        const auto stats_snapshot = [&] {
            const auto [depth, act] = queue->depth_and_active();
            return make_stats(*stats, depth, act);
        };

        switch (instinct::frontend::route_request(request.path, request.method)) {
            case instinct::frontend::Route::Health:
                (void)send_response(fd, 200, "text/plain", "ok\n", keep_alive);
                break;
            case instinct::frontend::Route::Stats: {
                const std::string body =
                    instinct::frontend::json_stats(stats_snapshot());
                (void)send_response(fd, 200, "application/json", body, keep_alive);
                break;
            }
            case instinct::frontend::Route::Metrics: {
                const std::string body =
                    instinct::frontend::prometheus_metrics(stats_snapshot());
                (void)send_response(fd, 200,
                                    "text/plain; version=0.0.4; charset=utf-8",
                                    body, keep_alive);
                break;
            }
            case instinct::frontend::Route::Model:
                (void)send_response(fd, 200, "application/json", model_info,
                                    keep_alive);
                break;
            case instinct::frontend::Route::Score: {
                auto parsed = instinct::frontend::parse_score_query(query, &error);
                if (!parsed) {
                    send_error(fd, 400, error, keep_alive);
                    break;
                }
                std::vector<instinct::frontend::ScoreContinuation> continuations;
                continuations.reserve(parsed->continuations.size());
                for (const auto& tokens : parsed->continuations) {
                    continuations.push_back(
                        {tokens.data(), static_cast<int>(tokens.size())});
                }
                const instinct::frontend::ScoreBatchRequest score_request{
                    parsed->tokens.data(),
                    static_cast<int>(parsed->tokens.size()), continuations.data(),
                    static_cast<int>(continuations.size()), prefill_chunk};
                if (!instinct::frontend::validate_score_batch_request(
                        score_request, model.config().vocab_size,
                        model.config().context_length, &error)) {
                    send_error(fd, 400, error, keep_alive);
                    break;
                }
                if (!admit(make_task(std::move(*parsed), fd), keep_alive)) return;
                break;
            }
            case instinct::frontend::Route::NotFound:
                send_error(fd, 404, "unknown path", keep_alive);
                break;
            case instinct::frontend::Route::MethodNotAllowed:
                send_error(fd, 405,
                           instinct::frontend::path_accepts_post(request.path)
                               ? "use GET or POST"
                               : "use GET",
                           keep_alive);
                break;
            case instinct::frontend::Route::Generate: {
                auto parsed =
                    instinct::frontend::parse_generate_query(query, eos_token, &error);
                if (!parsed) {
                    send_error(fd, 400, error, keep_alive);
                    break;
                }
                if (!validate_request(make_request(*parsed, prefill_chunk),
                                      model, &error)) {
                    send_error(fd, 400, error, keep_alive);
                    break;
                }
                const bool response_keep_alive = keep_alive && !parsed->stream;
                if (!admit(make_task(std::move(*parsed), fd), response_keep_alive)) {
                    return;
                }
                break;
            }
        }
        offset += request.consumed;
        served = true;
        if (!keep_alive) return;
        if (offset == buffer.size()) {
            buffer.clear();
            offset = 0;
        } else if (offset >= kCompactBytes) {
            buffer.erase(0, offset);
            offset = 0;
        }
    }
}

// Everything the listener and its /model document need. One struct instead of
// a positional parameter list: the server already has a dozen settings and two
// adjacent integers in the wrong order would bind silently.
struct ServeOptions {
    int prefill_chunk = instinct::frontend::kDefaultPrefillChunk;
    std::size_t cache_max_tokens = 0;
    std::size_t cache_max_entries = 0;
    std::string_view backend = "cpu";
    const char* host = "127.0.0.1";
    long port = 8080;
    int idle_timeout_ms = kDefaultIdleTimeoutMs;
    int max_connections = static_cast<int>(kDefaultMaxConnections);
    int max_concurrency = kDefaultMaxConcurrency;
    int max_queued = kDefaultMaxQueued;
    instinct::scheduler::ServeMode serve_mode =
        instinct::scheduler::ServeMode::Foreground;
    int background_prefill_chunk = 128;
    bool shared_prefix_snapshot = false;
    std::size_t host_cache_tokens = 0;
    bool cache_generated_tokens = false;
};

template <typename ModelT>
int serve(const ModelT& model, const instinct::loader::GgufModel& gguf,
          std::int32_t eos_token, const ServeOptions& options) {
    const int prefill_chunk = options.prefill_chunk;
    const std::size_t cache_max_tokens = options.cache_max_tokens;
    const std::size_t cache_max_entries = options.cache_max_entries;
    const std::string_view backend = options.backend;
    const char* host = options.host;
    const long port = options.port;
    const int idle_timeout_ms = options.idle_timeout_ms;
    const int max_connections = options.max_connections;
    const int max_concurrency = options.max_concurrency;
    const int max_queued = options.max_queued;
    in_addr address{};
    if (inet_pton(AF_INET, host, &address) != 1) {
        std::fprintf(stderr, "error: invalid IPv4 host: %s\n", host);
        return 1;
    }
    const int listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) {
        std::perror("socket");
        return 1;
    }
    const int reuse = 1;
    (void)setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof reuse);
    sockaddr_in endpoint{};
    endpoint.sin_family = AF_INET;
    endpoint.sin_addr = address;
    endpoint.sin_port = htons(static_cast<std::uint16_t>(port));
    if (bind(listener, reinterpret_cast<sockaddr*>(&endpoint), sizeof endpoint) != 0) {
        std::perror("bind");
        close(listener);
        return 1;
    }
    if (listen(listener, kListenBacklog) != 0) {
        std::perror("listen");
        close(listener);
        return 1;
    }
    std::fprintf(stderr, "instinct-server listening on http://%s:%ld\n", host, port);
    // One connection holds at most one task at a time (its handler blocks on
    // the response), so the queue can never be deeper than the sockets that
    // could fill it. A larger setting is not an error -- the bound is simply
    // unreachable -- but it is worth saying once at startup rather than
    // letting an operator size a queue nothing can fill.
    if (max_queued + max_concurrency >= max_connections) {
        std::fprintf(stderr,
                     "warning: --max-queued %d + --max-concurrency %d >= "
                     "--max-connections %d; the queue cannot reach its depth "
                     "with one task per connection\n",
                     max_queued, max_concurrency, max_connections);
    }

    // SIGINT/SIGTERM wake the accept loop through the self-pipe; queued
    // generations drain and active connections finish before returning.
    int stop_pipe[2] = {-1, -1};
    if (pipe(stop_pipe) != 0) {
        std::perror("pipe");
        close(listener);
        return 1;
    }
    (void)fcntl(stop_pipe[1], F_SETFL, O_NONBLOCK);
    g_stop_pipe = stop_pipe[1];
    std::signal(SIGINT, on_stop_signal);
    std::signal(SIGTERM, on_stop_signal);

    // One connection thread parses the request; generation is queued to a
    // single FIFO executor, so parsing and /health never wait on the model.
    TaskQueue queue{static_cast<std::size_t>(max_queued)};
    ServerStats stats;
    // Static, so it is serialized once instead of per request.
    instinct::frontend::ModelInfo info;
    info.context_length = model.config().context_length;
    info.vocab_size = model.config().vocab_size;
    info.eos_token = eos_token;
    info.prefill_chunk = prefill_chunk;
    info.max_connections = max_connections;
    info.max_concurrency = max_concurrency;
    info.max_queued = max_queued;
    info.idle_timeout_ms = idle_timeout_ms;
    info.mtp = model.has_draft_head();
    info.backend = backend;
    instinct::models::qwen38::ChatTokens chat_tokens;
    const int chat_found =
        instinct::models::qwen38::resolve_chat_tokens(gguf, &chat_tokens);
    // A vocab with one literal and not the other cannot format a whole turn.
    // /model still reports the sentinel pair (the resolver never publishes
    // half of it), and the operator hears about it once at startup rather
    // than discovering it in a 400 from a client that trusted both ids.
    if (chat_found == 1) {
        std::fprintf(stderr,
                     "warning: the model vocab has only one of %.*s / %.*s; "
                     "/model reports no chat tokens\n",
                     static_cast<int>(instinct::models::qwen38::kImStartLiteral.size()),
                     instinct::models::qwen38::kImStartLiteral.data(),
                     static_cast<int>(instinct::models::qwen38::kImEndLiteral.size()),
                     instinct::models::qwen38::kImEndLiteral.data());
    }
    info.im_start_token = chat_tokens.im_start;
    info.im_end_token = chat_tokens.im_end;
    // The running binary names the commit it was built from, so an operator
    // can tell which code answers a request without access to the host.
    info.build_commit = build_commit();
    info.build_dirty = build_dirty();
    // The transport enforces the same limit /model reports, so a client can
    // size a prompt without guessing the server's formula.
    const std::size_t max_body_bytes = instinct::frontend::request_body_limit(
        info.vocab_size, info.context_length);
    const std::string model_info = instinct::frontend::json_model_info(info);
    stats.prefill_cache_capacity_tokens.store(cache_max_tokens);
    stats.prefill_cache_capacity_entries.store(cache_max_entries);
    std::atomic<bool> server_stopping{false};
    const ExecutorOptions executor_options{prefill_chunk, max_concurrency,
                                           cache_max_tokens, cache_max_entries,
                                           options.serve_mode,
                                           options.background_prefill_chunk,
                                           options.shared_prefix_snapshot,
                                           options.host_cache_tokens,
                                           options.cache_generated_tokens};
    // One thread: the model is one stream, so a second executor would contend
    // for it rather than add capacity. The queue needs no throttle for that.
    std::thread executor([&queue, &model, executor_options, &stats,
                          &server_stopping] {
        run_executor(model, &queue, executor_options, &stats,
                     &server_stopping);
    });
    ConnectionRegistry connections(static_cast<std::size_t>(max_connections));
    while (true) {
        pollfd fds[2] = {{listener, POLLIN, 0}, {stop_pipe[0], POLLIN, 0}};
        const int ready = poll(fds, 2, -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            std::perror("poll");
            break;
        }
        if ((fds[1].revents & POLLIN) != 0) break;
        if ((fds[0].revents & POLLIN) == 0) continue;
        const int client = accept(listener, nullptr, nullptr);
        if (client < 0) {
            if (errno == EINTR) continue;
            std::perror("accept");
            break;
        }
        // One thread and one request buffer per connection, so the cap is the
        // server's memory ceiling; answer and close instead of growing it.
        // The timer keeps a rejected client that never reads from stalling
        // the accept loop.
        ClientConnection* connection = connections.add(client);
        if (connection == nullptr) {
            ++stats.connections_rejected;
            timeval timeout{};
            timeout.tv_sec = 1;
            (void)setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout,
                             sizeof timeout);
            send_error(client, 503, "too many connections");
            close_gracefully(client);
            continue;
        }
        try {
            std::thread([connection, &model, eos_token, prefill_chunk, &model_info,
                         max_body_bytes, idle_timeout_ms, &queue, &connections,
                         &stats] {
                try {
                    handle_client(*connection, model, eos_token, prefill_chunk,
                                  model_info, max_body_bytes, idle_timeout_ms,
                                  &queue, &stats);
                } catch (const std::exception& exception) {
                    std::fprintf(stderr, "request failed: %s\n", exception.what());
                    send_error(connection->fd(), 500, "internal error");
                }
                connections.remove(connection);
            }).detach();
        } catch (const std::exception& exception) {
            std::fprintf(stderr, "cannot spawn worker: %s\n", exception.what());
            send_error(connection->fd(), 503, "server busy");
            connections.remove(connection);
        }
    }
    close(listener);
    g_stop_pipe = -1;
    close(stop_pipe[0]);
    close(stop_pipe[1]);
    // The read-side shutdown below looks like a peer FIN to poll(), so mark
    // the server stopping first: queued and running generations keep draining.
    server_stopping.store(true, std::memory_order_relaxed);
    queue.close();
    // Wakes idle readers now; in-flight generations still drain and their
    // responses can still be written.
    connections.stop_reads();
    // Handlers blocked in ResponseWriter::run() are released by the executor's
    // finish(), so the executor must be joined before waiting for them.
    executor.join();
    connections.wait_idle();
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* backend = "cpu";
    const char* host = "127.0.0.1";
    long port = 8080;
    long prefill_chunk = instinct::frontend::kDefaultPrefillChunk;
    long cache_tokens = static_cast<long>(kDefaultPromptCacheTokens);
    long cache_entries = static_cast<long>(kDefaultPromptCacheEntries);
    long idle_timeout_ms = kDefaultIdleTimeoutMs;
    long max_connections = kDefaultMaxConnections;
    long max_concurrency = kDefaultMaxConcurrency;
    long max_queued = kDefaultMaxQueued;
    instinct::scheduler::ServeMode serve_mode =
        instinct::scheduler::ServeMode::Foreground;
    long background_prefill_chunk = 128;
    instinct::runtime::KvCacheConfig kv_cache_config;

    for (int i = 1; i < argc; ++i) {
        const char* option = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        auto parse_long_flag = [](const char* text, long min, long max, long* out) {
            return text != nullptr &&
                   instinct::frontend::parse_integer(text, min, max, out);
        };
        if (std::strcmp(option, "--model") == 0) {
            model_path = value();
            if (model_path == nullptr) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--backend") == 0) {
            backend = value();
            if (backend == nullptr ||
                (std::strcmp(backend, "cpu") != 0 &&
                 std::strcmp(backend, "cuda") != 0)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--host") == 0) {
            host = value();
            if (host == nullptr) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--port") == 0) {
            if (!parse_long_flag(value(), 1, 65535, &port)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--idle-timeout-ms") == 0) {
            if (!parse_long_flag(value(), 0, kMaxIdleTimeoutMs,
                                 &idle_timeout_ms)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--max-connections") == 0) {
            if (!parse_long_flag(value(), 1, kMaxConnectionsOption,
                                 &max_connections)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--max-concurrency") == 0) {
            if (!parse_long_flag(value(), 1, kMaxConcurrencyOption,
                                 &max_concurrency)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--background-prefill-chunk") == 0) {
            if (!parse_long_flag(value(), 1, 4096, &background_prefill_chunk)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--serve-mode") == 0) {
            const char* text = value();
            if (text == nullptr ||
                !instinct::scheduler::parse_serve_mode(text, &serve_mode)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--max-queued") == 0) {
            if (!parse_long_flag(value(), 1, kMaxQueuedOption, &max_queued)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--prefill-chunk") == 0) {
            if (!parse_long_flag(value(), 1, 1 << 20, &prefill_chunk)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--kv-cache-config") == 0) {
            const char* path = value();
            if (path == nullptr) {
                usage();
                return 2;
            }
            std::string config_error;
            if (!instinct::runtime::load_kv_cache_config(path, &kv_cache_config,
                                                         &config_error)) {
                std::fprintf(stderr, "instinct-server: %s\n", config_error.c_str());
                return 2;
            }
            // Only the contiguous_snapshot backend and the features it covers
            // exist so far. Reject the rest rather than silently ignore a switch
            // an ablation depends on.
            if (kv_cache_config.backend != instinct::runtime::KvBackend::ContiguousSnapshot ||
                kv_cache_config.pending_dedup ||
                kv_cache_config.semantic_pin || kv_cache_config.persist) {
                std::fprintf(stderr,
                             "instinct-server: --kv-cache-config enables a backend or "
                             "mechanism that is not implemented yet\n");
                return 2;
            }
        } else if (std::strcmp(option, "--prefill-cache-tokens") == 0) {
            if (!parse_long_flag(value(), 0, 1 << 20, &cache_tokens)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--prefill-cache-entries") == 0) {
            if (!parse_long_flag(value(), 0,
                                 static_cast<long>(kMaxPromptCacheEntriesOption),
                                 &cache_entries)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--help") == 0 || std::strcmp(option, "-h") == 0) {
            usage();
            return 0;
        } else if (std::strcmp(option, "--build-info") == 0) {
            // Answered before the model requirement so the readout harness can
            // attest a binary without loading weights.
            print_build_info();
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown option: %s\n", option);
            usage();
            return 2;
        }
    }
    if (model_path == nullptr) {
        usage();
        return 2;
    }

    // The config file is part of the recorded configuration, so its chunk wins
    // over the flag when both are given.
    if (kv_cache_config.prefill_chunk != 0) {
        prefill_chunk = static_cast<long>(kv_cache_config.prefill_chunk);
    }
    if (kv_cache_config.kv_tier == instinct::runtime::KvTier::HostOffload &&
        std::strcmp(backend, "cuda") != 0) {
        std::fprintf(stderr,
                     "instinct-server: kv_tier host_offload needs --backend cuda "
                     "(the cpu model's state is already in host memory)\n");
        return 2;
    }

    if (kv_cache_config.kv_tier == instinct::runtime::KvTier::HostOffload &&
        (cache_tokens == 0 || cache_entries == 0)) {
        std::fprintf(stderr,
                     "instinct-server: kv_tier host_offload needs the prefill cache "
                     "on (--prefill-cache-tokens and --prefill-cache-entries > 0)\n");
        return 2;
    }

    const ServeOptions options{
        static_cast<int>(prefill_chunk),
        static_cast<std::size_t>(cache_tokens),
        static_cast<std::size_t>(cache_entries),
        backend,
        host,
        port,
        static_cast<int>(idle_timeout_ms),
        static_cast<int>(max_connections),
        static_cast<int>(max_concurrency),
        static_cast<int>(max_queued),
        serve_mode,
        static_cast<int>(background_prefill_chunk),
        kv_cache_config.shared_prefix_snapshot,
        kv_cache_config.kv_tier == instinct::runtime::KvTier::HostOffload
            ? static_cast<std::size_t>(kv_cache_config.host_cache_tokens)
            : 0,
        kv_cache_config.cache_generated_tokens};
    try {
        const std::filesystem::path path(model_path);
        instinct::loader::GgufError gguf_error;
        const auto gguf = instinct::loader::parse_gguf(path, &gguf_error);
        if (!gguf) {
            std::fprintf(stderr, "gguf: %s\n", gguf_error.message.c_str());
            return 1;
        }
        instinct::loader::MappedFile file(path);
        const std::int32_t eos_token = instinct::loader::eos_token_id(*gguf);
        if (std::strcmp(backend, "cuda") == 0) {
#ifdef INSTINCT_HAVE_CUDA
            std::string error;
            auto model = instinct::models::qwen38::cuda::DeviceModel::load(*gguf, file,
                                                                           &error);
            if (!model) {
                std::fprintf(stderr, "model: %s\n", error.c_str());
                return 1;
            }
            return serve(*model, *gguf, eos_token, options);
#else
            std::fprintf(stderr, "error: built without CUDA support\n");
            return 2;
#endif
        }

        std::string error;
        auto model = instinct::models::qwen38::Model::load(*gguf, file, &error);
        if (!model) {
            std::fprintf(stderr, "model: %s\n", error.c_str());
            return 1;
        }
        return serve(*model, *gguf, eos_token, options);
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "error: %s\n", exception.what());
        return 1;
    }
}
