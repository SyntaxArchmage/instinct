#pragma once

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace instinct::kernel {
// Fixed CPU worker pool for row-parallel operators. One instance per process;
// parallel_for() blocks until all partitions finish. Calls are not reentrant:
// a nested call falls back to running on the calling thread. A concurrent
// second caller is also serialized through this fallback.
class ThreadPool {
public:
    using RangeFn = void (*)(const void* context, int begin, int end);

    static ThreadPool& instance();

    // Partitions [0, count) into contiguous ranges and runs fn(context, begin,
    // end) on the calling thread and the workers. Stops after all ranges finish.
    void parallel_for(int count, const void* context, RangeFn fn);

    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

private:
    ThreadPool();
    void worker(int id);
    void run_range(int id, int count, const void* context, RangeFn fn);

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    const void* task_context_ = nullptr;
    RangeFn task_fn_ = nullptr;
    int count_ = 0;
    int generation_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
};
}  // namespace instinct::kernel
