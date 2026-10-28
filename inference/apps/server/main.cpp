// Minimal token-ID HTTP/SSE server. This is an internal transport until the
// tokenizer and OpenAI-compatible schema land.

#include "frontend/generate.h"
#include "frontend/http.h"
#include "loader/file.h"
#include "loader/gguf.h"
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
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace {
// A single executor runs generations in FIFO order (CUDA shares the legacy
// default stream; the CPU policy is one generation at a time even though the
// pool tolerates concurrent callers). At most this many may be queued; the
// next request gets 503.
constexpr int kMaxQueuedGenerations = 16;
constexpr int kListenBacklog = 16;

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
constexpr std::size_t kMaxBodyBytes = 1 << 20;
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
        "endpoints:\n"
        "  GET /health\n"
        "  GET /stats\n"
        "  GET|POST /generate?tokens=1,2&max_new_tokens=8[&stream=1]\n");
}

const char* reason_phrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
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
    std::string response;
    response.reserve(160 + body.size());
    response += "HTTP/1.1 ";
    response += std::to_string(status);
    response += ' ';
    response += reason_phrase(status);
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

// Counters exposed by GET /stats. Generations that fail are counted separately
// from cancellations, which are client-driven.
struct ServerStats {
    std::atomic<std::uint64_t> requests{0};
    std::atomic<std::uint64_t> queue_rejected{0};
    std::atomic<std::uint64_t> queue_abandoned{0};
    std::atomic<std::uint64_t> generations{0};
    std::atomic<std::uint64_t> completed{0};
    std::atomic<std::uint64_t> cancelled{0};
    std::atomic<std::uint64_t> failed{0};
    std::atomic<std::uint64_t> prompt_tokens{0};
    std::atomic<std::uint64_t> generated_tokens{0};
    std::atomic<std::uint64_t> generation_ns{0};
    std::atomic<int> active{0};
};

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

// One queued generation. ClientConnection owns the fd; ResponseWriter only
// serializes output for the handler thread.
struct GenerationTask {
    std::shared_ptr<ResponseWriter> writer;
    instinct::frontend::GenerateQuery query;
    bool keep_alive = false;
};

inline instinct::frontend::GenerateRequest make_request(
    const instinct::frontend::GenerateQuery& query, int prefill_chunk) {
    instinct::frontend::GenerateRequest request{
        query.tokens.data(), static_cast<int>(query.tokens.size()),
        query.max_new_tokens, query.eos_token, query.sampling, prefill_chunk};
    request.stop_tokens = query.stop_tokens;
    return request;
}

// Bounded FIFO between connection threads and the single generation executor.
class GenerationQueue {
public:
    explicit GenerationQueue(std::size_t capacity) : capacity_(capacity) {}

    // Fails when the queue is full or closed (shutdown drains what is queued
    // and rejects anything submitted later).
    bool push(GenerationTask task) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (closed_ || tasks_.size() >= capacity_) return false;
            tasks_.push_back(std::move(task));
        }
        ready_.notify_one();
        return true;
    }

    // Blocks until a task is ready or the queue is closed; nullopt means the
    // queue is closed and drained.
    std::optional<GenerationTask> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return closed_ || !tasks_.empty(); });
        if (tasks_.empty()) return std::nullopt;
        GenerationTask task = std::move(tasks_.front());
        tasks_.pop_front();
        return task;
    }

    std::size_t depth() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return tasks_.size();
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
    std::deque<GenerationTask> tasks_;
    std::size_t capacity_;
    bool closed_ = false;
};

// Updates /stats exactly once per executed generation, including error and
// cancellation paths.
class GenerationStats {
public:
    GenerationStats(ServerStats* stats, std::size_t prompt_tokens)
        : stats_(stats),
          prompt_tokens_(prompt_tokens),
          start_(std::chrono::steady_clock::now()) {
        stats_->active.fetch_add(1, std::memory_order_relaxed);
        stats_->generations.fetch_add(1, std::memory_order_relaxed);
    }

    ~GenerationStats() {
        stats_->active.fetch_sub(1, std::memory_order_relaxed);
        stats_->prompt_tokens.fetch_add(prompt_tokens_);
        stats_->generated_tokens.fetch_add(generated_);
        stats_->generation_ns.fetch_add(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start_)
                .count()));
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
    bool finish(const instinct::frontend::GenerateResult& result) {
        generated_ += result.tokens.size();
        const bool cancelled =
            result.finish_reason == instinct::frontend::FinishReason::Cancelled;
        if (cancelled) {
            outcome_ = Outcome::Cancelled;
        } else if (outcome_ != Outcome::Cancelled) {
            outcome_ = Outcome::Completed;
        }
        return cancelled;
    }

    bool finish_samples(const std::vector<instinct::frontend::GenerateResult>& results) {
        bool cancelled = false;
        for (const auto& result : results) cancelled = finish(result) || cancelled;
        return cancelled;
    }

private:
    enum class Outcome { Completed, Cancelled, Failed };

    ServerStats* stats_;
    std::size_t prompt_tokens_;
    std::chrono::steady_clock::time_point start_;
    std::size_t generated_ = 0;
    Outcome outcome_ = Outcome::Failed;
};

template <typename ModelT>
void run_generation(const ModelT& model, const GenerationTask& task,
                    int prefill_chunk, ServerStats* stats,
                    const std::atomic<bool>* server_stopping) {
    GenerationStats counters(stats, task.query.tokens.size());
    using instinct::frontend::StepResult;
    const auto& writer = task.writer;
    instinct::frontend::GenerateRequest request =
        make_request(task.query, prefill_chunk);
    // Server shutdown shuts down the read side to wake idle keep-alive readers,
    // which also looks like a peer FIN; while stopping, let the drain finish
    // instead of treating every connection as disconnected.
    request.cancel = [&writer, server_stopping] {
        return !server_stopping->load(std::memory_order_relaxed) &&
               writer->peer_gone();
    };
    std::string error;
    bool stream_started = false;
    try {
        if (!task.query.stream) {
            // n == 1 is a one-element group, so both paths share generation,
            // stats and error handling; only the response envelope differs.
            const auto results = instinct::frontend::generate_samples(
                model, request, task.query.samples, &error);
            if (!results) {
                (void)writer->send(make_error(500, error, task.keep_alive));
                return;
            }
            if (counters.finish_samples(*results)) return;
            const std::string body =
                results->size() > 1
                    ? instinct::frontend::json_generate_results(*results)
                    : instinct::frontend::json_generate_result(results->front());
            (void)writer->send(make_response(200, "application/json", body,
                                             task.keep_alive));
            return;
        }

        if (!writer->send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Cache-Control: no-cache\r\nConnection: close\r\n\r\n")) {
            return;
        }
        stream_started = true;
        std::string event;
        event.reserve(64);
        const auto result = instinct::frontend::generate_stream(
            model, request,
            [&](const StepResult& step) {
                instinct::frontend::append_sse_token_event(event, step);
                return writer->send(std::move(event));
            },
            &error);
        if (!result) {
            std::fprintf(stderr, "stream failed: %s\n", error.c_str());
            (void)writer->send("data: {\"error\":\"generation failed\"}\n\n");
            return;
        }
        (void)counters.finish(*result);
        (void)writer->send(
            instinct::frontend::sse_finish_event(result->finish_reason));
    } catch (const std::exception& exception) {
        (void)writer->send(
            stream_started ? "data: {\"error\":\"internal error\"}\n\n"
                           : make_error(500, exception.what()));
    }
}

template <typename ModelT>
void run_executor(const ModelT& model, GenerationQueue* queue, int prefill_chunk,
                  ServerStats* stats,
                  const std::atomic<bool>* server_stopping) {
    while (auto task = queue->pop()) {
        // A client that disconnected while queued would waste a full
        // generation; peer_gone also catches a normal FIN.
        if (!server_stopping->load(std::memory_order_relaxed) &&
            task->writer->peer_gone()) {
            ++stats->queue_abandoned;
            task->writer->finish();
            continue;
        }
        run_generation(model, *task, prefill_chunk, stats, server_stopping);
        task->writer->finish();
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
    // Takes ownership and returns a borrowed pointer valid until remove().
    ClientConnection* add(std::unique_ptr<ClientConnection> connection) {
        ClientConnection* raw = connection.get();
        const std::lock_guard<std::mutex> lock(mutex_);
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
    std::unordered_map<ClientConnection*, std::unique_ptr<ClientConnection>> live_;
};

template <typename ModelT>
void handle_client(ClientConnection& client, const ModelT& model,
                   std::int32_t eos_token, int prefill_chunk,
                   GenerationQueue* queue, ServerStats* stats) {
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
    while (true) {
        if (!client.begin_read()) return;
        std::string error;
        instinct::frontend::HttpRequest request;
        const auto pending = [&] {
            return std::string_view(buffer).substr(offset);
        };
        auto status = instinct::frontend::parse_http_request(
            pending(), kMaxHeaderBytes, kMaxBodyBytes, &request, &error);
        while (status == instinct::frontend::HttpParseStatus::Incomplete) {
            const ssize_t received = recv(fd, chunk, sizeof chunk, 0);
            if (received < 0 && errno == EINTR) continue;
            if (received <= 0) return;  // timeout/EOF
            buffer.append(chunk, static_cast<std::size_t>(received));
            status = instinct::frontend::parse_http_request(
                pending(), kMaxHeaderBytes, kMaxBodyBytes, &request, &error);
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

        switch (instinct::frontend::route_request(request.path, request.method)) {
            case instinct::frontend::Route::Health:
                (void)send_response(fd, 200, "text/plain", "ok\n", keep_alive);
                break;
            case instinct::frontend::Route::Stats: {
                instinct::frontend::StatsSnapshot snapshot;
                snapshot.requests = stats->requests.load();
                snapshot.queue_rejected = stats->queue_rejected.load();
                snapshot.queue_abandoned = stats->queue_abandoned.load();
                snapshot.generations = stats->generations.load();
                snapshot.completed = stats->completed.load();
                snapshot.cancelled = stats->cancelled.load();
                snapshot.failed = stats->failed.load();
                snapshot.prompt_tokens = stats->prompt_tokens.load();
                snapshot.generated_tokens = stats->generated_tokens.load();
                snapshot.generation_ns = stats->generation_ns.load();
                snapshot.queue_depth = queue->depth();
                snapshot.active = stats->active.load();
                const std::string body = instinct::frontend::json_stats(snapshot);
                (void)send_response(fd, 200, "application/json", body, keep_alive);
                break;
            }
            case instinct::frontend::Route::NotFound:
                send_error(fd, 404, "unknown path", keep_alive);
                break;
            case instinct::frontend::Route::MethodNotAllowed:
                send_error(fd, 405,
                           request.path == "/generate" ? "use GET or POST"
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
                ++stats->requests;
                const bool response_keep_alive = keep_alive && !parsed->stream;
                auto writer = ResponseWriter::create(fd);
                GenerationTask task;
                task.writer = writer;
                task.query = std::move(*parsed);
                task.keep_alive = response_keep_alive;
                if (!queue->push(std::move(task))) {
                    ++stats->queue_rejected;
                    (void)writer->send(
                        make_error(503, "server busy", response_keep_alive));
                    writer->finish();
                }
                writer->run();
                if (!response_keep_alive) return;
                break;
            }
        }
        offset += request.consumed;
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

template <typename ModelT>
int serve(const ModelT& model, std::int32_t eos_token, int prefill_chunk, const char* host,
          long port) {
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
    GenerationQueue queue{kMaxQueuedGenerations};
    ServerStats stats;
    std::atomic<bool> server_stopping{false};
    std::thread executor([&queue, &model, prefill_chunk, &stats, &server_stopping] {
        run_executor(model, &queue, prefill_chunk, &stats, &server_stopping);
    });
    ConnectionRegistry connections;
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
        ClientConnection* connection = connections.add(
            std::make_unique<ClientConnection>(client));
        try {
            std::thread([connection, &model, eos_token, prefill_chunk, &queue,
                         &connections, &stats] {
                try {
                    handle_client(*connection, model, eos_token, prefill_chunk, &queue,
                                  &stats);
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
        } else if (std::strcmp(option, "--prefill-chunk") == 0) {
            if (!parse_long_flag(value(), 1, 1 << 20, &prefill_chunk)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--help") == 0 || std::strcmp(option, "-h") == 0) {
            usage();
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
            return serve(*model, eos_token, static_cast<int>(prefill_chunk), host,
                         port);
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
        return serve(*model, eos_token, static_cast<int>(prefill_chunk), host, port);
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "error: %s\n", exception.what());
        return 1;
    }
}
