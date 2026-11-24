// Standalone causal probe, not a model or serving benchmark.
// All variants execute the same two sequential CTA-local stages. Only the
// shared-memory allocation/lifetime expression changes.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int kThreads = 256;
constexpr int kElements = 6144;  // 24 KiB per stage, 48 KiB without reuse.
constexpr int kLayers = 32;

void check(cudaError_t status, const char* expr, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s: %s\n", line, expr,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA(expr) check((expr), #expr, __LINE__)

__device__ __forceinline__ float stage(volatile float* workspace, int seed) {
    for (int i = threadIdx.x; i < kElements; i += kThreads)
        workspace[i] = static_cast<float>((i + seed) % 127) * 0.125f;
    __syncthreads();
    float result = 0.0f;
    for (int i = threadIdx.x; i < kElements; i += kThreads)
        result += workspace[(i + 33) % kElements];
    // All readers must finish before another stage overwrites the arena.
    __syncthreads();
    return result;
}

__global__ void lexical_scopes(float* out) {
    float sum = 0.0f;
    for (int layer = 0; layer < kLayers; ++layer) {
        const int seed = (blockIdx.x * 17 + layer) & 1023;
        {
            __shared__ float a[kElements];
            sum += stage(a, seed);
        }
        {
            __shared__ float b[kElements];
            sum += stage(b, seed + 1);
        }
    }
    out[blockIdx.x * kThreads + threadIdx.x] = sum;
}

__global__ void explicit_union(float* out) {
    __shared__ union { float a[kElements]; float b[kElements]; } arena;
    float sum = 0.0f;
    for (int layer = 0; layer < kLayers; ++layer) {
        const int seed = (blockIdx.x * 17 + layer) & 1023;
        sum += stage(arena.a, seed);
        sum += stage(arena.b, seed + 1);
    }
    out[blockIdx.x * kThreads + threadIdx.x] = sum;
}

template<bool Reuse>
__global__ void dynamic_arena(float* out) {
    extern __shared__ float arena[];
    float sum = 0.0f;
    for (int layer = 0; layer < kLayers; ++layer) {
        const int seed = (blockIdx.x * 17 + layer) & 1023;
        sum += stage(arena, seed);
        sum += stage(arena + (Reuse ? 0 : kElements), seed + 1);
    }
    out[blockIdx.x * kThreads + threadIdx.x] = sum;
}

struct Variant {
    const char* name;
    const void* kernel;
    std::size_t dynamic_bytes;
};

float reference(int block, int thread) {
    float sum = 0.0f;
    for (int layer = 0; layer < kLayers; ++layer) {
        const int seed = (block * 17 + layer) & 1023;
        for (int phase = 0; phase < 2; ++phase) {
            float part = 0.0f;
            for (int i = thread; i < kElements; i += kThreads)
                part += static_cast<float>(((i + 33) % kElements + seed + phase) % 127)
                        * 0.125f;
            sum += part;
        }
    }
    return sum;
}
}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    std::fprintf(stderr, "GPU=%s SMs=%d SM_shared=%zu block_optin=%zu\n",
                 prop.name, prop.multiProcessorCount, prop.sharedMemPerMultiprocessor,
                 prop.sharedMemPerBlockOptin);
    constexpr std::size_t bytes = kElements * sizeof(float);
    const Variant variants[] = {
        {"lexical_scopes", reinterpret_cast<const void*>(lexical_scopes), 0},
        {"explicit_union", reinterpret_cast<const void*>(explicit_union), 0},
        {"dynamic_disjoint", reinterpret_cast<const void*>(dynamic_arena<false>), 2 * bytes},
        {"dynamic_reuse", reinterpret_cast<const void*>(dynamic_arena<true>), bytes},
        // Identical machine code to dynamic_reuse; unused launch reservation
        // isolates the scheduler's resource accounting from compiler changes.
        {"dynamic_reuse_overreserved", reinterpret_cast<const void*>(dynamic_arena<true>), 2 * bytes},
    };
    constexpr int max_units = 64;
    const int max_blocks = prop.multiProcessorCount * max_units;
    float* output = nullptr;
    CUDA(cudaMalloc(&output, static_cast<std::size_t>(max_blocks) * kThreads * sizeof(float)));
    std::vector<float> host(static_cast<std::size_t>(max_blocks) * kThreads);
    // The seed repeats every 1024 blocks; compute the independent oracle once.
    std::vector<float> expected(1024 * kThreads);
    for (int b = 0; b < 1024; ++b)
        for (int t = 0; t < kThreads; ++t)
            expected[b * kThreads + t] = reference(b, t);
    cudaEvent_t start, end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    std::puts("variant,work_units_per_sm,blocks,threads,layers,static_shared_bytes,dynamic_shared_bytes,registers,active_blocks_per_sm,theoretical_occupancy,median_ms,min_ms,max_ms,correct");
    for (int units : {1, 2, 4, 8, 16, 32, 64}) {
        const int blocks = prop.multiProcessorCount * units;
        std::vector<std::vector<float>> samples(5);
        // Rotate execution order each round to reduce fixed-order clock bias.
        for (int round = -1; round < 9; ++round) {
            for (int slot = 0; slot < 5; ++slot) {
                const int index = (slot + round + 1) % 5;
                const auto& variant = variants[index];
                void* args[] = {&output};
                CUDA(cudaEventRecord(start));
                for (int rep = 0; rep < 3; ++rep)
                    CUDA(cudaLaunchKernel(variant.kernel, dim3(blocks), dim3(kThreads),
                                          args, variant.dynamic_bytes, nullptr));
                CUDA(cudaEventRecord(end));
                CUDA(cudaEventSynchronize(end));
                float elapsed = 0;
                CUDA(cudaEventElapsedTime(&elapsed, start, end));
                if (round >= 0) samples[index].push_back(elapsed / 3);
                if (round == -1) {
                    CUDA(cudaMemcpy(host.data(), output,
                                    static_cast<std::size_t>(blocks) * kThreads * sizeof(float),
                                    cudaMemcpyDeviceToHost));
                    // Check every output independently, not against another GPU path.
                    for (int b = 0; b < blocks; ++b)
                        for (int t = 0; t < kThreads; ++t)
                            if (host[static_cast<std::size_t>(b) * kThreads + t] !=
                                expected[(b % 1024) * kThreads + t]) {
                                std::fprintf(stderr, "incorrect output: %s block=%d thread=%d\n",
                                             variant.name, b, t);
                                return 2;
                            }
                }
            }
        }
        for (int index = 0; index < 5; ++index) {
            const auto& variant = variants[index];
            cudaFuncAttributes attr{};
            CUDA(cudaFuncGetAttributes(&attr, variant.kernel));
            int active = 0;
            CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active, variant.kernel, kThreads, variant.dynamic_bytes));
            auto& values = samples[index];
            std::sort(values.begin(), values.end());
            std::printf("%s,%d,%d,%d,%d,%zu,%zu,%d,%d,%.6f,%.6f,%.6f,%.6f,true\n",
                        variant.name, units, blocks, kThreads, kLayers,
                        attr.sharedSizeBytes, variant.dynamic_bytes, attr.numRegs, active,
                        static_cast<double>(active * kThreads) / prop.maxThreadsPerMultiProcessor,
                        values[values.size() / 2], values.front(), values.back());
        }
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(output));
    return 0;
}
