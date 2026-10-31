// Minimal token-ID HTTP/SSE server. This is an internal transport until the
// tokenizer and OpenAI-compatible schema land.

#include "build_info.h"
#include "frontend/generate.h"
#include "frontend/http.h"
#include "frontend/score.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/chat_template.h"
#include "qwen3.8-27b/model.h"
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
#include <string>
#include <variant>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace {
// A single executor runs generations in FIFO order (CUDA shares the legacy
// default stream; the CPU policy is one generation at a time even though the
// pool tolerates concurrent callers). At most this many may be queued; the
// next request gets 503.
constexpr int kMaxQueuedGenerations = 16;
// One executor thread serves the queue, so exactly one task runs and the rest
// wait. The static_assert at the executor's construction keeps the advertised
// value honest; a second thread must raise both.
constexpr int kExecutorThreads = 1;
constexpr int kListenBacklog = 16;
// One thread and one request buffer per connection, so the connection cap is
// the server's memory ceiling. Deployment capacity, not a request-validation
// bound: --max-connections sets it, and /model advertises the result. Past a
// few thousand threads the host's limits bind before the model's memory does.
constexpr long kDefaultMaxConnections = 128;
constexpr long kMaxConnectionsOption = 4096;
// Idle timeout: how long a connection may hold its thread and one of the
// connection slots without sending a request, before the slot is reclaimed.
// 0 disables reclamation (the connection waits for the client or the read
// timeout), so a deployment that cares about the slot count must not use it.
constexpr int kDefaultIdleTimeoutMs = 1000;
constexpr int kMaxIdleTimeoutMs = 3600000;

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

constexpr std::size_t kMaxHeaderBytes = 64 * 1024;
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
        "  --prefill-cache-tokens N  total cached prompt tokens (default 32768; 0 disables)\n"
        "  --prefill-cache-entries N cached prompt entries (default 8; 0 disables)\n"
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

bool validate_request(const instinct::frontend::GenerateRequest& request,
                      const instinct::models::qwen38::Config& config,
                      std::string* error) {
    const auto vocab = static_cast<std::int64_t>(config.vocab_size);
    const auto context = static_cast<std::int64_t>(config.context_length);
    if (request.eos_token >= vocab) {
        *error = "eos_token is out of range";
        return false;
    }
    if (static_cast<std::int64_t>(request.prompt_len) + request.max_new_tokens > context) {
        *error = "prompt + max_new_tokens exceeds context_length";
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

// LRU prompt cache for generation. A cached full prompt can be reused exactly
// or as a prefix of a longer request; the source sessions are never decoded,
// so entries stay reusable. The token budget bounds KV residency; at most
// max_entries_ sources (and their fixed GDN state) are retained.
// Prefix hits materialize the extended prompt and write it back, so a growing
// prompt chain reuses the previous full prompt instead of the oldest ancestor.
constexpr std::size_t kDefaultPromptCacheTokens = 32768;
constexpr std::size_t kDefaultPromptCacheEntries = 8;
constexpr std::size_t kMaxPromptCacheEntriesOption = 1024;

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
    std::size_t entries() const { return entries_.size(); }
    std::size_t tokens() const { return tokens_; }
    std::size_t evictions() const { return evictions_; }

    const instinct::frontend::Session<ModelT>* find(
        const std::int32_t* prompt, int prompt_len, bool allow_prefix) {
        auto best = entries_.end();
        std::size_t best_len = 0;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const std::size_t length = it->prompt.size();
            if (length == 0 || length > static_cast<std::size_t>(prompt_len) ||
                (!allow_prefix && length != static_cast<std::size_t>(prompt_len)) ||
                length <= best_len) {
                continue;
            }
            if (it->prompt.front() != prompt[0] ||
                it->prompt.back() != prompt[length - 1]) {
                continue;
            }
            if (!std::equal(it->prompt.begin(), it->prompt.end(), prompt)) continue;
            best = it;
            best_len = length;
        }
        if (best == entries_.end()) return nullptr;
        entries_.splice(entries_.end(), entries_, best);
        return &entries_.back().session;
    }

    // Evicts LRU entries so the new state and the retained states do not
    // overlap beyond the configured entry count. Only `store()` calls it: a
    // request cancelled before it prefilled anything has no entry to make room
    // for, and evicting for it would let a flood of short deadlines flush the
    // hot prompt set without ever adding anything.
    void make_room(std::size_t prompt_len) {
        std::size_t evicted = 0;
        while (!entries_.empty() &&
               (tokens_ + prompt_len > budget_ ||
                entries_.size() >= max_entries_)) {
            tokens_ -= entries_.front().prompt.size();
            entries_.pop_front();
            ++evicted;
        }
        evictions_ += evicted;
    }

    const instinct::frontend::Session<ModelT>* store(
        instinct::frontend::Session<ModelT> session,
        const std::int32_t* prompt, int prompt_len) {
        if (!enabled() || prompt_len <= 0 ||
            static_cast<std::size_t>(prompt_len) > budget_) {
            return nullptr;
        }
        make_room(static_cast<std::size_t>(prompt_len));
        entries_.push_back(Entry{std::move(session),
                                 std::vector<std::int32_t>(prompt,
                                                           prompt + prompt_len)});
        tokens_ += static_cast<std::size_t>(prompt_len);
        return &entries_.back().session;
    }

private:
    struct Entry {
        instinct::frontend::Session<ModelT> session;
        std::vector<std::int32_t> prompt;
    };

    std::list<Entry> entries_;
    std::size_t budget_;
    std::size_t max_entries_;
    std::size_t tokens_ = 0;
    std::size_t evictions_ = 0;
};

// Prompt reuse reported by a cache acquisition. The evaluated prompt count is
// request.prompt_len - reused_tokens.
struct AcquiredPrompt {
    std::uint32_t reused_tokens = 0;
};

// Returns a prefilled source for cache-eligible requests, storing it on a
// miss. On a hit the returned source may be shorter than the request; callers
// use its position as the reused prefix length. `outcome` distinguishes
// Failed/Cancelled/Complete; the pointer is non-null only for Complete.
template <typename ModelT>
const instinct::frontend::Session<ModelT>* acquire_prefilled_source(
    const ModelT& model, const instinct::frontend::GenerateRequest& request,
    PrefillCache<ModelT>* cache, ServerStats* stats, bool allow_prefix,
    instinct::frontend::PrefillOutcome* outcome, AcquiredPrompt* acquired,
    std::string* error) {
    const auto publish = [&] {
        stats->prefill_cache_entries.store(cache->entries(),
                                           std::memory_order_relaxed);
        stats->prefill_cache_tokens.store(cache->tokens(),
                                          std::memory_order_relaxed);
        stats->prefill_cache_evictions.store(cache->evictions(),
                                             std::memory_order_relaxed);
    };
    if (const auto* source = cache->find(request.prompt, request.prompt_len,
                                         allow_prefix)) {
        ++stats->prefill_cache_hits;
        const int prefix_len = source->position();
        stats->prefill_cache_reused_tokens.fetch_add(prefix_len,
                                                     std::memory_order_relaxed);
        if (prefix_len < request.prompt_len) {
            ++stats->prefill_cache_prefix_hits;
            auto full = instinct::frontend::prefill_from_prefix(
                model, request, *source, outcome, error);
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
            if (acquired != nullptr) {
                acquired->reused_tokens = static_cast<std::uint32_t>(prefix_len);
            }
            return stored;
        }
        *outcome = instinct::frontend::PrefillOutcome::Complete;
        if (acquired != nullptr) {
            acquired->reused_tokens = static_cast<std::uint32_t>(prefix_len);
        }
        publish();
        return source;
    }
    ++stats->prefill_cache_misses;
    auto source = instinct::frontend::prefill_source(model, request, outcome, error);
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
    if (acquired != nullptr) {
        acquired->reused_tokens = 0;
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
        if (tasks_.empty()) return std::nullopt;
        QueuedTask task = std::move(tasks_.front());
        tasks_.pop_front();
        active_.fetch_add(1, std::memory_order_relaxed);
        return std::make_pair(std::move(task), ActiveCount(&active_));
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
// driver; for n>1 the shared internal prefill is already attributed to the
// first result by generate_samples().
template <typename Timings>
inline Timings make_prompt_timings(std::size_t prompt_len, std::uint32_t cache_n,
                                   std::uint64_t queue_ns,
                                   std::uint64_t acquire_ns,
                                   bool forwarded = true) {
    Timings timings;
    timings.cache_n = cache_n;
    timings.queue_ns = queue_ns;
    // A cancelled prompt was never forwarded, and cache_n stays 0 because no
    // cached prefix was adopted either: both counts describe work that did not
    // happen, so they report 0 rather than the request's full length.
    timings.prompt_n = forwarded
                           ? static_cast<std::uint32_t>(prompt_len) - cache_n
                           : 0;
    timings.prompt_ns = acquire_ns;
    return timings;
}

inline instinct::frontend::RequestTimings make_timings(
    std::size_t prompt_len, std::uint32_t cache_n, std::uint64_t queue_ns,
    std::uint64_t acquire_ns,
    const instinct::frontend::GenerateResult& result) {
    auto timings = make_prompt_timings<instinct::frontend::RequestTimings>(
        prompt_len, cache_n, queue_ns, acquire_ns);
    timings.prompt_ns += result.prefill_ns;
    timings.predicted_n = static_cast<std::uint32_t>(result.tokens.size());
    timings.predicted_ns = result.decode_ns;
    timings.decode_steps = result.decode_steps;
    return timings;
}

inline instinct::frontend::RequestTimings make_timings(
    std::size_t prompt_len, std::uint32_t cache_n, std::uint64_t queue_ns,
    std::uint64_t acquire_ns,
    const std::vector<instinct::frontend::GenerateResult>& results) {
    auto timings = make_prompt_timings<instinct::frontend::RequestTimings>(
        prompt_len, cache_n, queue_ns, acquire_ns);
    for (const auto& result : results) {
        timings.prompt_ns += result.prefill_ns;
        timings.predicted_n += static_cast<std::uint32_t>(result.tokens.size());
        timings.predicted_ns += result.decode_ns;
        timings.decode_steps += result.decode_steps;
    }
    return timings;
}

inline instinct::frontend::ScoreTimings make_timings(
    std::size_t prompt_len, std::uint32_t cache_n, std::uint64_t queue_ns,
    std::uint64_t acquire_ns,
    const std::vector<instinct::frontend::ScoreResult>& results) {
    auto timings = make_prompt_timings<instinct::frontend::ScoreTimings>(
        prompt_len, cache_n, queue_ns, acquire_ns);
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
            source = acquire_prefilled_source(model, acquire, cache, stats, true,
                                              &outcome, &acquired, &error);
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
        // Same rule as /generate: a prompt cancelled before it was scored
        // forwarded nothing, so its timings must not claim the whole prompt.
        const bool forwarded = !results->empty() && !results->front().cancelled;
        const auto timings =
            forwarded
                ? make_timings(query.tokens.size(), acquired.reused_tokens,
                               queue_ns, acquire_ns, *results)
                : make_prompt_timings<instinct::frontend::ScoreTimings>(
                      query.tokens.size(), 0, queue_ns, acquire_ns, false);
        counters.finish_samples(*results);
        if (peer_abandoned(writer, server_stopping)) return;
        const std::string body =
            results->size() > 1
                ? instinct::frontend::json_score_results(*results, timings)
                : instinct::frontend::json_score_result(results->front(), timings);
        // Same rule as /generate: a body the writer cannot buffer never reaches
        // the client, so the task is counted failed rather than completed.
        if (!writer->send(make_response(200, "application/json", body,
                                        keep_alive))) {
            counters.reject();
            (void)writer->send(make_error(
                413, "response exceeds the connection buffer", keep_alive));
        }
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
    using instinct::frontend::StepResult;
    instinct::frontend::GenerateRequest request =
        make_request(query, prefill_chunk);
    request.cancel = make_cancel(writer, server_stopping, deadline);
    const bool cache_eligible = cache->eligible(query.tokens.size());
    std::string error;
    bool stream_started = false;
    try {
        if (!query.stream) {
            std::optional<std::vector<instinct::frontend::GenerateResult>> results;
            instinct::frontend::RequestTimings timings;
            if (cache_eligible) {
                instinct::frontend::PrefillOutcome outcome;
                AcquiredPrompt acquired;
                const auto acquire_started = TaskClock::now();
                const auto* source = acquire_prefilled_source(
                    model, request, cache, stats, true, &outcome, &acquired,
                    &error);
                const std::uint64_t acquire_ns =
                    instinct::frontend::elapsed_ns(acquire_started);
                if (outcome == instinct::frontend::PrefillOutcome::Failed) {
                    (void)writer->send(make_error(500, error, keep_alive));
                    return;
                }
                const bool cancelled_before_prefill =
                    outcome == instinct::frontend::PrefillOutcome::Cancelled;
                if (cancelled_before_prefill) {
                    results = std::vector<instinct::frontend::GenerateResult>(
                        static_cast<std::size_t>(query.samples),
                        instinct::frontend::cancelled_result());
                } else {
                    results = instinct::frontend::generate_samples(
                        model, request, query.samples, &error, source);
                }
                if (results) {
                    timings = cancelled_before_prefill
                                  ? make_prompt_timings<
                                        instinct::frontend::RequestTimings>(
                                        query.tokens.size(), 0, queue_ns,
                                        acquire_ns, false)
                                  : make_timings(query.tokens.size(),
                                                 acquired.reused_tokens, queue_ns,
                                                 acquire_ns, *results);
                }
            } else {
                results = instinct::frontend::generate_samples(
                    model, request, query.samples, &error);
                if (results) {
                    timings = make_timings(query.tokens.size(), 0, queue_ns, 0, *results);
                }
            }
            if (!results) {
                (void)writer->send(make_error(500, error, keep_alive));
                return;
            }
            counters.finish_samples(*results);
            if (peer_abandoned(writer, server_stopping)) return;
            const std::string body =
                results->size() > 1
                    ? instinct::frontend::json_generate_results(*results, timings)
                    : instinct::frontend::json_generate_result(results->front(),
                                                               timings);
            // The writer buffer is the response's one chance: a body over it can
            // never be sent, so the work is counted failed instead of completed
            // and the client gets a status it can act on.
            if (!writer->send(make_response(200, "application/json", body,
                                            keep_alive))) {
                counters.reject();
                (void)writer->send(make_error(
                    413, "response exceeds the connection buffer", keep_alive));
            }
            return;
        }

        if (!writer->send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Cache-Control: no-cache\r\nConnection: close\r\n\r\n")) {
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
                timings = make_timings(query.tokens.size(), 0, queue_ns, 0, *result);
            }
        } else {
            instinct::frontend::PrefillOutcome outcome;
            AcquiredPrompt acquired;
            const auto acquire_started = TaskClock::now();
            const auto* source = acquire_prefilled_source(
                model, request, cache, stats, true, &outcome, &acquired, &error);
            const std::uint64_t acquire_ns =
                instinct::frontend::elapsed_ns(acquire_started);
            if (outcome == instinct::frontend::PrefillOutcome::Complete) {
                result = instinct::frontend::generate_from_prefilled_stream(
                    model, request, *source, on_token, &error);
            } else if (outcome ==
                       instinct::frontend::PrefillOutcome::Cancelled) {
                result = instinct::frontend::cancelled_result();
            }
            if (result) {
                timings = make_timings(query.tokens.size(),
                                       acquired.reused_tokens, queue_ns,
                                       acquire_ns, *result);
            }
        }
        if (!result) {
            std::fprintf(stderr, "stream failed: %s\n", error.c_str());
            (void)writer->send("data: {\"error\":\"generation failed\"}\n\n");
            return;
        }
        (void)counters.finish(*result);
        (void)writer->send(
            instinct::frontend::sse_finish_event(*result, timings));
    } catch (const std::exception& exception) {
        (void)writer->send(
            stream_started ? "data: {\"error\":\"internal error\"}\n\n"
                           : make_error(500, exception.what()));
    }
}

template <typename ModelT>
void run_executor(const ModelT& model, TaskQueue* queue, int prefill_chunk,
                  ServerStats* stats,
                  const std::atomic<bool>* server_stopping,
                  std::size_t cache_max_tokens, std::size_t cache_max_entries) {
    PrefillCache<ModelT> cache(cache_max_tokens, cache_max_entries);
    while (auto handoff = queue->pop()) {
        auto& [task, active] = *handoff;
        // Queue wait ends when the executor picks the task up; abandoned tasks
        // are counted separately and do not add to queue_ns.
        const std::uint64_t queue_ns =
            instinct::frontend::elapsed_ns(task.enqueued_at);
        // A client that disconnected while queued would waste a full task. No
        // guard is built here; `active` releases the count at the end of this
        // iteration, and the outcome is written before it.
        if (peer_abandoned(task.writer, server_stopping)) {
            ++stats->queue_abandoned;
            task.writer->finish();
            continue;
        }
        // A deadline that already expired while the task waited means no model
        // work will be done for it. Its wait is not queue latency of a served
        // request -- counting it would inflate the mean by exactly the requests
        // nobody waited for -- so the request still runs (and is counted
        // cancelled by its driver), but its wait is left out.
        const bool deadline_expired =
            task.deadline.has_value() && TaskClock::now() >= *task.deadline;
        if (!deadline_expired) {
            stats->queue_ns.fetch_add(queue_ns, std::memory_order_relaxed);
        }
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
    }
}

// Owns one accepted fd for the lifetime of its handler thread. The registry
// owns it; the handler borrows it and calls remove() last, so the destructor
// closes the fd exactly once, after shutdown has stopped using it.
class ClientConnection {
public:
    explicit ClientConnection(int fd) : fd_(fd) {}
    ~ClientConnection() { (void)close(fd_); }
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
    timeout.tv_sec = 10;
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
        // buffer skips it entirely.
        if (buffer.size() - offset == 0) {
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
            pending(), kMaxHeaderBytes, max_body_bytes, &request, &error);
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
                    pending(), kMaxHeaderBytes, max_body_bytes, &request, &error);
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
                                      model.config(), &error)) {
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
    TaskQueue queue{kMaxQueuedGenerations};
    ServerStats stats;
    // Static, so it is serialized once instead of per request.
    instinct::frontend::ModelInfo info;
    info.context_length = model.config().context_length;
    info.vocab_size = model.config().vocab_size;
    info.eos_token = eos_token;
    info.prefill_chunk = prefill_chunk;
    info.max_connections = max_connections;
    info.max_concurrency = kExecutorThreads;
    info.max_queued = kMaxQueuedGenerations;
    info.idle_timeout_ms = idle_timeout_ms;
    info.backend = backend;
    instinct::models::qwen38::ChatTokens chat_tokens;
    (void)instinct::models::qwen38::resolve_chat_tokens(gguf, &chat_tokens);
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
    static_assert(kExecutorThreads == 1,
                  "extra executor threads need a concurrency-throttled queue");
    std::thread executor([&queue, &model, prefill_chunk, cache_max_tokens,
                          cache_max_entries, &stats, &server_stopping] {
        run_executor(model, &queue, prefill_chunk, &stats, &server_stopping,
                     cache_max_tokens, cache_max_entries);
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
            close(client);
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
        } else if (std::strcmp(option, "--prefill-chunk") == 0) {
            if (!parse_long_flag(value(), 1, 1 << 20, &prefill_chunk)) {
                usage();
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

    const ServeOptions options{
        static_cast<int>(prefill_chunk),
        static_cast<std::size_t>(cache_tokens),
        static_cast<std::size_t>(cache_entries),
        backend,
        host,
        port,
        static_cast<int>(idle_timeout_ms),
        static_cast<int>(max_connections)};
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
