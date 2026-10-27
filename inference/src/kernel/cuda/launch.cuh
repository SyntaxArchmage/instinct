#pragma once

#include "status.h"

#include <cuda_runtime.h>

namespace instinct::kernel::cuda {
namespace detail {
// One flag per host thread: block composition defers the stream sync so a
// whole op chain pays one host stall instead of one per kernel.
inline thread_local bool defer_sync = false;

// Default-stream completion: launch error plus a full stream drain.
inline bool stream_ok() {
    return cudaGetLastError() == cudaSuccess &&
           cudaStreamSynchronize(nullptr) == cudaSuccess;
}
}  // namespace detail

// Completion check shared by the bring-up shims. Under DeferSync it checks the
// launch only; the outermost guard synchronizes at the end of the chain.
inline bool launch_ok() {
    if (detail::defer_sync) return cudaGetLastError() == cudaSuccess;
    return detail::stream_ok();
}

inline Status finish_launch() { return to_status(launch_ok()); }

// RAII guard for a block-level op chain. Nested guards are allowed; only the
// outermost one synchronizes. Call finish() exactly once on the final status;
// the destructor only restores the previous deferral state.
class DeferSync {
public:
    DeferSync() : previous_(detail::defer_sync) { detail::defer_sync = true; }
    ~DeferSync() { detail::defer_sync = previous_; }
    DeferSync(const DeferSync&) = delete;
    DeferSync& operator=(const DeferSync&) = delete;

    Status finish(Status status) const {
        if (previous_) return status;
        const bool ok = detail::stream_ok();
        if (status != Status::Ok) return status;
        return to_status(ok);
    }

private:
    bool previous_;
};
}  // namespace instinct::kernel::cuda
