#include "thread_pool.h"

#include <algorithm>
#include <system_error>

namespace instinct::kernel {
ThreadPool& ThreadPool::instance() {
    static ThreadPool pool;
    return pool;
}

ThreadPool::ThreadPool() {
    const unsigned total = std::min(std::thread::hardware_concurrency(), 128u);
    if (total <= 1) return;
    try {
        workers_.reserve(total - 1);
        for (unsigned i = 0; i + 1 < total; ++i) {
            workers_.emplace_back(&ThreadPool::worker, this, static_cast<int>(i + 1));
        }
    } catch (const std::system_error&) {
        // Keep the workers that started; ranges are derived from workers_.size().
    }
}

ThreadPool::~ThreadPool() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    for (std::thread& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
}

void ThreadPool::parallel_for(int count, const void* context, RangeFn fn) {
    if (count <= 0 || fn == nullptr) return;
    if (workers_.empty() || count < 2) {
        fn(context, 0, count);
        return;
    }

    bool nested = false;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (task_fn_ != nullptr) {
            nested = true;
        } else {
            task_context_ = context;
            task_fn_ = fn;
            count_ = count;
            remaining_ = static_cast<int>(workers_.size());
            ++generation_;
        }
    }
    if (nested) {
        fn(context, 0, count);
        return;
    }

    wake_.notify_all();
    run_range(0, count, context, fn);
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return remaining_ == 0; });
        task_context_ = nullptr;
        task_fn_ = nullptr;
    }
}

void ThreadPool::worker(int id) {
    int seen = 0;
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        wake_.wait(lock, [this, seen] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        const void* context = task_context_;
        RangeFn fn = task_fn_;
        const int count = count_;
        lock.unlock();

        run_range(id, count, context, fn);

        lock.lock();
        if (--remaining_ == 0) done_.notify_one();
    }
}

void ThreadPool::run_range(int id, int count, const void* context, RangeFn fn) {
    const int total = static_cast<int>(workers_.size()) + 1;
    const int base = count / total;
    const int remainder = count % total;
    const int begin = id * base + std::min(id, remainder);
    const int end = begin + base + (id < remainder ? 1 : 0);
    if (begin < end) fn(context, begin, end);
}
}  // namespace instinct::kernel
