#pragma once

#include <cstdlib>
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
// no-ops for a launch without the attribute.
//
// Programmatic launch needs compute capability 9.0. Below it both calls compile
// to nothing and launches carry no attribute, so each kernel runs after its
// predecessor, as an unchained launch does.
#if defined(__CUDACC__)
__device__ __forceinline__ void chain_wait() {
#if __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void chain_trigger() {
#if __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
#endif

namespace detail {
// Whether the device takes the programmatic launch attribute. Asked once: the
// engine runs on a single device.
inline bool programmatic_launch() {
    static const bool supported = [] {
        // INSTINCT_NO_PDL=1 launches everything plainly, for measuring what PDL is worth.
        if (const char* off = std::getenv("INSTINCT_NO_PDL"); off != nullptr && off[0] == '1') {
            return false;
        }
        int device = 0, major = 0;
        return cudaGetDevice(&device) == cudaSuccess &&
               cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                      device) == cudaSuccess &&
               major >= 9;
    }();
    return supported;
}
}  // namespace detail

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
    config.numAttrs = (chained && detail::programmatic_launch()) ? 1u : 0u;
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
