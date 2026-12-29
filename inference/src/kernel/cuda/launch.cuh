#pragma once

#include "status.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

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

// Programmatic dependent launch for the kernel chain. A chained launch
// carries the stream serialization attribute, so its kernel starts while its
// predecessor drains. chain_wait is the correctness barrier: it blocks until
// every prerequisite grid has completed and flushed, so it must come before the
// kernel's first global access. chain_trigger only sets when the next chained
// kernel may start, so its placement affects overlap, not results. Both are
// no-ops for a launch without the attribute. PDL is sm_90+: on lower targets
// the PTX griddepcontrol instruction does not compile, so both degrade to
// no-ops and the host chain stays serial.
#if defined(__CUDACC__)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void chain_wait() { cudaGridDependencySynchronize(); }
__device__ __forceinline__ void chain_trigger() {
    cudaTriggerProgrammaticLaunchCompletion();
}
#else
__device__ __forceinline__ void chain_wait() {}
__device__ __forceinline__ void chain_trigger() {}
#endif
#endif

// Launches `kernel` on `stream` with `shared_bytes` of dynamic shared memory;
// `chained` sets the programmatic stream serialization attribute. An unchained
// call is a plain launch.
template <typename... ExpArgs, typename... Args>
void launch_chain(bool chained, cudaStream_t stream, dim3 block,
                  std::size_t shared_bytes, void (*kernel)(ExpArgs...),
                  dim3 grid, Args&&... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = shared_bytes;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = chained ? 1u : 0u;
    cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...);
}

// Launches `kernel` on the default stream; `chained` sets the programmatic
// stream serialization attribute. An unchained call is a plain launch.
template <typename... ExpArgs, typename... Args>
void launch_chain(bool chained, dim3 block, void (*kernel)(ExpArgs...), dim3 grid,
                  Args&&... args) {
    launch_chain(chained, nullptr, block, 0, kernel, grid,
                 std::forward<Args>(args)...);
}

// Default-stream overload carrying a dynamic shared-memory pool.
template <typename... ExpArgs, typename... Args>
void launch_chain(bool chained, dim3 block, std::size_t shared_bytes,
                  void (*kernel)(ExpArgs...), dim3 grid, Args&&... args) {
    launch_chain(chained, nullptr, block, shared_bytes, kernel, grid,
                 std::forward<Args>(args)...);
}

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
