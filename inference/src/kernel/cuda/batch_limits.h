#pragma once

namespace instinct::kernel::cuda {
// Upper bound for group kernels that pass per-sequence pointer arrays as
// kernel parameters. Matches the harness's concurrency cap; a larger batch
// fails closed rather than overflowing a kernel argument.
inline constexpr int kBatchKernelMax = 16;
}  // namespace instinct::kernel::cuda
