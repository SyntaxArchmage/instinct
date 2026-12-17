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
    // True when the producer also filled the block min-term plane (the exact
    // int8 block sum next to the block scale). Only rms_norm_silu_mul_q8 sets
    // it; a values-only producer leaves it false so a Q5_K tile can never read
    // a min-term plane that belongs to an older fill.
    bool with_terms = false;
    // True when the fill lives in the secondary q8 workspace (the fused
    // multi-token gate/up epilogue writes the down input there while the
    // primary workspace still feeds the gate/up tile). Consumers select the
    // secondary values and scales when this flag is set.
    bool secondary = false;
};
}  // namespace instinct::kernel::cuda
