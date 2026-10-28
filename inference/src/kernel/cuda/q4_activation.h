#pragma once

#include <cstdint>

namespace instinct::kernel::cuda {
// A Q4_0 activation quantized by rms_norm_q4. Passing the handle to a linear_*
// call whose weight is Q4_0 reuses that quantization; other weight types ignore
// it. A newer quantization invalidates the handle (generation).
struct Q4Activation {
    int seq = 0;
    int in_dim = 0;
    std::uint64_t generation = 0;
};
}  // namespace instinct::kernel::cuda
