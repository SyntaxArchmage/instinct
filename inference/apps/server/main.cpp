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

#include <algorithm>
#include <atomic>
#include <cctype>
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
#include <unordered_set>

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

constexpr std::size_t kMaxRequest = 64 * 1024;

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

bool contains_case_insensitive(std::string_view haystack, std::string_view needle) {
    if (needle.empty() || haystack.size() < needle.size()) return false;
    return std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
                       [](char a, char b) {
                           return std::tolower(static_cast<unsigned char>(a)) ==
                                  std::tolower(static_cast<unsigned char>(b));
                       }) != haystack.end();
}

// HTTP/1.1 keeps the connection alive unless the request asks to close it.
bool wants_keep_alive(const std::string& request) {
    return request.find("HTTP/1.0") == std::string::npos &&
           !contains_case_insensitive(request, "connection: close");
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

// Per-response output queue and writer. Generation only appends (bounded)
// chunks; a slow client blocks its own writer instead of the executor. The
// writer drains on the handler thread and does not own the fd; the handler
// closes it when the connection ends (keep-alive reuses the fd).
constexpr std::size_t kMaxConnectionBuffer = 1 << 20;

class Connection {
public:
    static std::shared_ptr<Connection> create(int fd) {
        return std::shared_ptr<Connection>(new Connection(fd));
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

    // True when the peer has fully closed (POLLERR/POLLHUP/POLLNVAL).
    bool peer_gone() const {
        pollfd check{fd_, 0, 0};
        return poll(&check, 1, 0) > 0 &&
               (check.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0;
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
    explicit Connection(int fd) : fd_(fd) {}

    int fd_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::string> pending_;
    std::size_t buffered_ = 0;
    bool finished_ = false;
    bool dead_ = false;
};

int read_request(int fd, std::string* request) {
    char buffer[4096];
    std::size_t search = 0;
    while (request->size() < kMaxRequest) {
        const ssize_t received = recv(fd, buffer, sizeof buffer, 0);
        if (received == 0) return 400;
        if (received < 0) {
            if (errno == EINTR) continue;
            return 400;
        }
        request->append(buffer, static_cast<std::size_t>(received));
        const std::size_t header_end = request->find("\r\n\r\n", search);
        if (header_end != std::string::npos) return 0;
        search = request->size() >= 3 ? request->size() - 3 : 0;
    }
    return 413;
}

bool parse_request_line(std::string_view request, std::string_view* method,
                        std::string_view* path, std::string_view* query) {
    const std::size_t line_end = request.find("\r\n");
    const std::string_view line = request.substr(0, line_end);
    const std::size_t first = line.find(' ');
    const std::size_t second = line.rfind(' ');
    if (first == std::string_view::npos || second == std::string_view::npos ||
        first == second) {
        return false;
    }
    *method = line.substr(0, first);
    const std::string_view target = line.substr(first + 1, second - first - 1);
    const std::size_t question = target.find('?');
    *path = target.substr(0, question);
    *query = question == std::string_view::npos ? std::string_view{}
                                                : target.substr(question + 1);
    return true;
}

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
    for (int i = 0; i < request.prompt_len; ++i) {
        if (request.prompt[i] < 0 || request.prompt[i] >= vocab) {
            *error = "prompt token is out of range";
            return false;
        }
    }
    return true;
}

// One queued generation. The handler owns the fd; Connection only serializes
// output for the writer.
struct GenerationTask {
    std::shared_ptr<Connection> connection;
    instinct::frontend::GenerateQuery query;
    bool keep_alive = false;
};

inline instinct::frontend::GenerateRequest make_request(
    const instinct::frontend::GenerateQuery& query, int prefill_chunk) {
    return {query.tokens.data(), static_cast<int>(query.tokens.size()),
            query.max_new_tokens, query.eos_token, query.sampling, prefill_chunk};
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

    void close() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<GenerationTask> tasks_;
    std::size_t capacity_;
    bool closed_ = false;
};

template <typename ModelT>
void run_generation(const ModelT& model, const GenerationTask& task,
                    int prefill_chunk) {
    using instinct::frontend::StepResult;
    const auto& connection = task.connection;
    const instinct::frontend::GenerateRequest request =
        make_request(task.query, prefill_chunk);
    std::string error;
    bool stream_started = false;
    try {
        if (!task.query.stream) {
            const auto result = instinct::frontend::generate(model, request, &error);
            if (!result) {
                (void)connection->send(make_error(500, error, task.keep_alive));
                return;
            }
            (void)connection->send(make_response(
                200, "application/json",
                instinct::frontend::json_generate_result(*result),
                task.keep_alive));
            return;
        }

        if (!connection->send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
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
                return connection->send(std::move(event));
            },
            &error);
        if (!result) {
            std::fprintf(stderr, "stream failed: %s\n", error.c_str());
            (void)connection->send("data: {\"error\":\"generation failed\"}\n\n");
            return;
        }
        (void)connection->send(
            instinct::frontend::sse_finish_event(result->finish_reason));
    } catch (const std::exception& exception) {
        (void)connection->send(
            stream_started ? "data: {\"error\":\"internal error\"}\n\n"
                           : make_error(500, exception.what()));
    }
}

template <typename ModelT>
void run_executor(const ModelT& model, GenerationQueue* queue, int prefill_chunk) {
    while (auto task = queue->pop()) {
        // A client that disconnected while queued would waste a full
        // generation; POLLHUP/POLLERR means both directions are gone.
        if (task->connection->peer_gone()) {
            task->connection->finish();
            continue;
        }
        run_generation(model, *task, prefill_chunk);
        task->connection->finish();
    }
}

// Tracks live connection handler threads and their fds, so shutdown can wake
// idle keep-alive connections instead of waiting for the socket read timeout.
// stop_reads() is one-shot; the fd is owned and closed by the handler, which
// leaves the tracker first.
class ConnectionTracker {
public:
    void enter(int fd) {
        const std::lock_guard<std::mutex> lock(mutex_);
        fds_.insert(fd);
        ++count_;
    }

    void leave(int fd) {
        bool last = false;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            fds_.erase(fd);
            last = --count_ == 0;
        }
        if (last) idle_.notify_all();
    }

    // False once shutdown started: the handler should stop reading.
    bool begin_read() const {
        return !stopping_.load(std::memory_order_acquire);
    }

    // Shuts down the read side of every live connection: a blocked recv wakes
    // with EOF, while in-flight responses can still write.
    void stop_reads() {
        stopping_.store(true, std::memory_order_release);
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const int fd : fds_) (void)shutdown(fd, SHUT_RD);
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [this] { return count_ == 0; });
    }

private:
    std::mutex mutex_;
    std::condition_variable idle_;
    std::unordered_set<int> fds_;
    std::atomic<bool> stopping_{false};
    int count_ = 0;
};

template <typename ModelT>
void handle_client(int fd, const ModelT& model, std::int32_t eos_token,
                   int prefill_chunk, GenerationQueue* queue,
                   ConnectionTracker* tracker) {
    timeval timeout{};
    timeout.tv_sec = 10;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
    timeout.tv_sec = 30;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
    const int nodelay = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof nodelay);

    std::string request;
    while (true) {
        if (!tracker->begin_read()) return;
        request.clear();
        const int read_status = read_request(fd, &request);
        if (read_status != 0) return;  // timeout/EOF
        std::string_view method;
        std::string_view path;
        std::string_view query;
        if (!parse_request_line(request, &method, &path, &query)) {
            send_error(fd, 400, "malformed request line");
            return;
        }
        const bool keep_alive = wants_keep_alive(request);

        switch (instinct::frontend::route_request(path, method)) {
            case instinct::frontend::Route::Health:
                (void)send_response(fd, 200, "text/plain", "ok\n", keep_alive);
                break;
            case instinct::frontend::Route::NotFound:
                send_error(fd, 404, "unknown path", keep_alive);
                break;
            case instinct::frontend::Route::MethodNotAllowed:
                send_error(fd, 405,
                           path == "/health" ? "use GET" : "use GET or POST",
                           keep_alive);
                break;
            case instinct::frontend::Route::Generate: {
                std::string error;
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
                auto connection = Connection::create(fd);
                GenerationTask task;
                task.connection = connection;
                task.query = std::move(*parsed);
                task.keep_alive = response_keep_alive;
                if (!queue->push(std::move(task))) {
                    (void)connection->send(
                        make_error(503, "server busy", response_keep_alive));
                    connection->finish();
                }
                connection->run();
                if (!response_keep_alive) return;
                break;
            }
        }
        if (!keep_alive) return;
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
    std::thread executor([&queue, &model, prefill_chunk] {
        run_executor(model, &queue, prefill_chunk);
    });
    ConnectionTracker connections;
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
        connections.enter(client);
        try {
            std::thread([client, &model, eos_token, prefill_chunk, &queue, &connections] {
                try {
                    handle_client(client, model, eos_token, prefill_chunk, &queue,
                                  &connections);
                } catch (const std::exception& exception) {
                    std::fprintf(stderr, "request failed: %s\n", exception.what());
                    send_error(client, 500, "internal error");
                }
                close(client);
                connections.leave(client);
            }).detach();
        } catch (const std::exception& exception) {
            std::fprintf(stderr, "cannot spawn worker: %s\n", exception.what());
            send_error(client, 503, "server busy");
            close(client);
            connections.leave(client);
        }
    }
    close(listener);
    g_stop_pipe = -1;
    close(stop_pipe[0]);
    close(stop_pipe[1]);
    queue.close();
    // Wakes idle readers now; in-flight generations still drain and their
    // responses can still be written.
    connections.stop_reads();
    // Handlers blocked in Connection::run() are released by the executor's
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
