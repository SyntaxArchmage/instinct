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
struct MegaQuantize {
    const float* x;
    float* out;
    int elements;
};
struct MegaLinear {
    const void* weight;
    const float* x;
    float* out;
    int type, batch, in_dim, out_dim;
    EpilogueArgs epilogue;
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

// Four output rows and up to four batch rows per linear task. The weight load
// is shared across the batch tile; larger batches use more tasks, not more SMEM.
int mega_linear_tasks(int batch, int out_dim);
bool mega_supports_type(int type);
// All device task arguments must remain live until completion. Every task is
// CTA-local; grid.sync orders dependent instructions and bounds scratch life.
// A cooperative launch is sized from actual occupancy, so no waiting CTA can
// prevent another participating CTA from being resident.
Status launch_megakernel(const MegaInstruction* device_program, int count,
                        MegaArena arena, MegaLaunchInfo* info = nullptr);
}  // namespace instinct::kernel::cuda
