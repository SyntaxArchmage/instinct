#pragma once

#include "linear.h"
#include "status.h"

#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
// Experimental decode task ISA. Model code owns task composition and buffers;
// this executor knows only tensor dimensions, quant layouts and state pointers.
enum class MegaOp { Embedding, Norm, Quantize, Linear, Conv, Gdn, Rope, Cache,
                    Attention, Argmax };
enum class MegaNorm { Rms, L2, RmsSilu };
enum class MegaArena { Separate, Reuse };

struct MegaSequence {
    float* k;
    float* v;
    float* window;
    float* recurrent;
    int past;
};
struct MegaEmbedding {
    const void* weight;
    const std::int32_t* tokens;
    float* out;
    int type, batch, width;
};
struct MegaNormArgs {
    const float* x;
    const float* weight;
    const float* gate;
    float* out;
    int rows, width, x_stride, out_stride;
    float eps;
    MegaNorm kind;
    int groups, x_batch_stride, out_batch_stride;
};
// Quantizes one activation fill to the int8 block planes the dp4a tiles read:
// `out` holds 32 values per block in the lane-major word order of
// q8_workspace.cuh, and `scales` holds one f32 scale per block, indexed by the
// block's position in the fill (token row major). The rounding rule is the
// existing per-32-value-block one; nothing here changes the activation math.
struct MegaQuantize {
    const float* x;
    std::int8_t* out;
    int elements;
    float* scales;
};
struct MegaLinear {
    const void* weight;
    const float* x;
    float* out;
    int type, batch, in_dim, out_dim;
    EpilogueArgs epilogue;
    // Non-null when `x` is the int8 activation plane instead of f32 values: it
    // points at one scale per 32-value block of the fill. Q4_0/Q4_1 take the
    // dp4a tile over that plane; Q5_K keeps its scalar tile and reconstructs
    // scale * value per element.
    const float* x_scales;
};
struct MegaConv {
    const float* x;
    const float* weight;
    const MegaSequence* states;
    float* out;
    int batch, channels, taps;
};
struct MegaGdn {
    const float* qkv;
    const float* alpha;
    const float* beta;
    const MegaSequence* states;
    float* out;
    int batch, heads, key_heads, key_dim, value_dim;
};
struct MegaRope {
    float* x;
    const float* cos;
    const float* sin;
    const MegaSequence* states;
    int batch, heads, width, rot;
};
struct MegaCache {
    const float* k;
    const float* v;
    const MegaSequence* states;
    int batch, width;
};
struct MegaAttention {
    const float* q;
    const float* qg;
    const MegaSequence* states;
    float* out;
    int batch, heads, kv_heads, width;
};
struct MegaArgmax {
    const float* x;
    std::int32_t* ids;
    int batch, width;
};
struct MegaInstruction {
    MegaOp op;
    int tasks;
    union {
        MegaEmbedding embedding;
        MegaNormArgs norm;
        MegaQuantize quantize;
        MegaLinear linear;
        MegaConv conv;
        MegaGdn gdn;
        MegaRope rope;
        MegaCache cache;
        MegaAttention attention;
        MegaArgmax argmax;
    };
};

struct MegaLaunchInfo {
    int instructions = 0;
    int launches = 0;
    int blocks = 0;
    int threads = 0;
    int registers = 0;
    int resident_blocks_per_sm = 0;
    // Dynamic arena only. Compiler-generated static shared storage is extra
    // (reported separately by cuobjdump/Nsight); occupancy accounts for both.
    std::size_t shared_bytes = 0;
};

// Four output rows per linear task. The weight load is shared across the batch
// tile; larger batches use more tasks, not more SMEM. Batch rows per task: the
// scalar tiles (f32/K-quants/Q8_0) keep 1, 2 or 4; the q4 dp4a tile widens to 8
// from five rows up, where its accumulators still fit under the register bound
// the rest of the executor sets. constexpr so the device tile selection and the
// host task count read the same policy.
constexpr int mega_linear_token_tile(int batch) {
    return batch <= 2 ? (batch < 1 ? 1 : batch) : 4;
}
constexpr int mega_linear_dp4a_token_tile(int batch) {
    return batch <= 2 ? (batch < 1 ? 1 : batch) : (batch <= 4 ? 4 : 8);
}
int mega_linear_tasks(int batch, int out_dim);
int mega_linear_dp4a_tasks(int batch, int out_dim);
// Tasks of one Quantize instruction: one task is one CTA-wide group of 32-value
// blocks. Both the plan builder and the executor use this count.
int mega_quantize_tasks(int elements);
bool mega_supports_type(int type);
// All device task arguments must remain live until completion. Every task is
// CTA-local; grid.sync orders dependent instructions and bounds scratch life.
// A cooperative launch is sized from actual occupancy, so no waiting CTA can
// prevent another participating CTA from being resident.
Status launch_megakernel(const MegaInstruction* device_program, int count,
                        MegaArena arena, MegaLaunchInfo* info = nullptr);
}  // namespace instinct::kernel::cuda
