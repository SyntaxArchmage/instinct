#pragma once

#include "kernel/cuda/status.h"

#include <cstddef>
#include <cstdint>

namespace instinct::kernel::croqtile {
// Instruction-table encoding (the contract is megakernel/README.md; the op fragments in
// megakernel/ops/*.inc read the same numbers). The model plan builder writes these.
enum MkOp : std::int64_t { kMkEmbed = 0, kMkNorm = 1, kMkQuant = 2, kMkLinear = 3, kMkConv = 4,
                           kMkGdn = 5, kMkRope = 6, kMkCache = 7, kMkAttn = 8, kMkArgmax = 9 };
enum MkEpilogue : std::int64_t { kMkEpiNone = 0, kMkEpiResidual = 1, kMkEpiSiluMul = 2,
                                 kMkEpiSigmoid = 3, kMkEpiSoftplus = 4 };
enum MkNormKind : std::int64_t { kMkNormRms = 0, kMkNormL2 = 1, kMkNormRmsSilu = 2 };
// Weight type codes of the LINEAR op.
enum MkWeightType : int { kMkF32 = 0, kMkQ4_0 = 1, kMkQ4_1 = 2, kMkQ5_K = 3, kMkQ6_K = 4 };

// Whole-model decode megakernel written in CroqTile (see megakernel/README.md).
// The caller owns every arena; all pointers are device pointers and must stay
// live until the launch completes. The instruction table and the per-sequence
// table use arena-relative offsets, never pointers, so the kernel needs only
// these few buffers regardless of layer count.
struct MegakernelArenas {
    const void* weights;          // all weights, 256-byte aligned entries
    std::size_t weight_bytes;
    float* act;                   // activation arena
    std::size_t act_elems;
    std::int8_t* q8;              // int8 activation plane
    std::size_t q8_elems;
    float* state;                 // KV cache and GDN state gathered for this step
    std::size_t state_elems;
    std::int32_t* tokens;         // input tokens, then argmax ids
    std::size_t token_elems;
    const std::int64_t* program;  // [instructions, 32]
    int instructions;
    const std::int64_t* seqs;     // [seq_rows, 8]
    int seq_rows;
};

// Cooperative blocks the compiled kernel launches with, and how many fit
// co-resident on the current device (0 if the query fails).
int megakernel_croqtile_blocks();
int megakernel_croqtile_resident_blocks();
// Launches the persistent kernel on the default stream and synchronizes.
cuda::Status launch_megakernel_croqtile(const MegakernelArenas& arenas);
}  // namespace instinct::kernel::croqtile
