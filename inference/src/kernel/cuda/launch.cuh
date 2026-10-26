#pragma once

#include "status.h"

#include <cuda_runtime.h>

namespace instinct::kernel::cuda {
// Completion check shared by the synchronous bring-up shims.
inline bool launch_ok() {
    return cudaGetLastError() == cudaSuccess &&
           cudaStreamSynchronize(nullptr) == cudaSuccess;
}

inline Status finish_launch() { return to_status(launch_ok()); }
}  // namespace instinct::kernel::cuda
