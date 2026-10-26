#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// In-place L2 normalization of `groups` head vectors per row. values is device
// [rows, stride]; head h of row r starts at values[r*stride + h*dim].
// `stride` must be at least groups*dim. Synchronous.
Status l2_normalize_heads(float* values, int rows, int groups, int dim, int stride,
                          float eps);
}  // namespace instinct::kernel::cuda
