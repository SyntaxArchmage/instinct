#pragma once

#include "status.h"

#include <cstdint>

namespace instinct::kernel::cuda {
// Greedy argmax over `rows` rows of device [rows, vocab] logits: ids[row] gets
// the index of the first maximum, matching the host sampler's tie-break. A row
// with any non-finite logit writes -1 instead (the caller fails that row, as
// the host sampler would). Synchronous; no caller scratch.
Status argmax_rows(const float* logits, int rows, int vocab, std::int32_t* ids);
}  // namespace instinct::kernel::cuda
