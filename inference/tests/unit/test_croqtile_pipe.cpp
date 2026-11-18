// Standalone gate for the pipelined 5120 Q4_0 WGMMA arm. This binary includes
// the serial and pipelined generated kernels directly and links only the CUDA
// runtime plus the device-buffer helpers, so instinct_kernel_cuda's arm object
// is not duplicated here. The risk the arm carries is a launch contract, not
// math: choreo emits one future_ring<6> per 32-thread group, while a
// 128-thread block indexes the ring by warp, so the checked-in artifact must
// initialize four slots and launch with four ring slots of dynamic shared
// memory. The source check below fails if a regeneration drops that repair;
// the parity runs then prove the repaired kernel is bitwise identical to the
// serial 5120 kernel on every registered full-tile shape and on a partial tail.
#include "cuda_fixture.h"

// The generated kernels bring `using namespace choreo;` and must stay last.
#include "kernel/croqtile/generated/q4_0_wgmma_5120.cu"
#include "kernel/croqtile/generated/q4_0_wgmma_5120_pipe.cu"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
using instinct::test::check_cuda;
using instinct::test::DeviceBuffer;

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
// The generated kernel's static shared arrays: two 64x72 qs stages in u8 and
// two 128x64 swizzled f16 activation stages.
constexpr int kPipeStaticShared = 2 * 64 * 72 + 2 * 128 * 64 * 2;
// The future runtime's wait path declares a static shared discard word; on
// sm_90 the compiler places it in its own 1 KiB allocation.
constexpr int kPipeRuntimeShared = 1024;
// One future_ring slot per warp, plus the 127 bytes the aligned ring pointer
// can consume inside the dynamic pool.
constexpr int kPipeSharedBytes =
    kWarps * static_cast<int>(sizeof(choreo::future_ring<6>)) + (kThreads - 1);

std::string read_file(const char* path) {
    std::ifstream input(path, std::ios::binary);
    CHECK(input.good());
    std::ostringstream text;
    text << input.rdbuf();
    return text.str();
}

// The repair is a property of the checked-in generated artifact: a plain
// regeneration re-emits one ring slot, an 8-byte dynamic pool and no occupancy
// bound, which faults on warps 2-3 and puts the 272-block gate row into a
// second wave. Fail here rather than in a sanitizer run so the contract is
// explicit and deterministic.
void check_launch_contract() {
    static_assert(sizeof(choreo::future_ring<6>) == 8,
                  "a ring slot is six (u8, u8) pairs: 6 + head + tail bytes");
    CHECK(kPipeSharedBytes == 32 + (kThreads - 1));

    const std::string source = read_file(INSTINCT_CROQTILE_PIPE_SOURCE);
    CHECK(source.find("// Post-generation repair:") != std::string::npos);
    CHECK(source.find("threadIdx.x <= blockDim.x / 32 - 1") !=
          std::string::npos);
    CHECK(source.find("__q4_0_wgmma_5120_pipe_bdims0.x / 32 * "
                      "(int)sizeof(choreo::future_ring<6>) + (128 - 1)") !=
          std::string::npos);
    CHECK(source.find("__global__ void __launch_bounds__(128, 3) "
                      "__choreo_device_q4_0_wgmma_5120_pipe(") !=
          std::string::npos);
    // The unpatched emission would have exactly these fragments.
    CHECK(source.find("if (threadIdx.x <= 1 &&") == std::string::npos);
    CHECK(source.find("bdims0, 8 + (128 - 1)") == std::string::npos);
    CHECK(source.find("__global__ void __choreo_device_q4_0_wgmma_5120_pipe(") ==
          std::string::npos);
}

void check_attributes() {
    cudaFuncAttributes serial{};
    cudaFuncAttributes pipe{};
    check_cuda(cudaFuncGetAttributes(&serial,
                                     __choreo_device_q4_0_wgmma_5120),
               "cudaFuncGetAttributes(serial)");
    check_cuda(cudaFuncGetAttributes(&pipe,
                                     __choreo_device_q4_0_wgmma_5120_pipe),
               "cudaFuncGetAttributes(pipe)");
    std::printf("serial attrs: static_shared=%zu dynamic_max=%d regs=%d "
                "max_threads=%d\n",
                serial.sharedSizeBytes, serial.maxDynamicSharedSizeBytes,
                serial.numRegs, serial.maxThreadsPerBlock);
    std::printf("pipe attrs: static_shared=%zu dynamic_max=%d regs=%d "
                "max_threads=%d\n",
                pipe.sharedSizeBytes, pipe.maxDynamicSharedSizeBytes,
                pipe.numRegs, pipe.maxThreadsPerBlock);
    CHECK(pipe.sharedSizeBytes == kPipeStaticShared + kPipeRuntimeShared);
    CHECK(pipe.maxThreadsPerBlock >= kThreads);
    // The ring pool is tiny, but the launch must still be inside the kernel's
    // advertised dynamic-shared budget.
    CHECK(pipe.maxDynamicSharedSizeBytes >= kPipeSharedBytes);
    int blocks_per_sm = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &blocks_per_sm, __choreo_device_q4_0_wgmma_5120_pipe,
                   kThreads, kPipeSharedBytes),
               "cudaOccupancyMaxActiveBlocksPerMultiprocessor(pipe)");
    std::printf("pipe occupancy: blocks_per_sm=%d at block=%d "
                "dynamic_shared=%d\n",
                blocks_per_sm, kThreads, kPipeSharedBytes);
    // 272 output blocks must fit in one full wave of 132 SMs; three blocks per
    // SM keeps the widest row from paying a second wave.
    CHECK(blocks_per_sm >= 3);
}

struct Shape {
    const char* name;
    int out_dim;
    int in_dim;
    int seq;
};

std::vector<std::uint8_t> make_weights(int out_dim, int in_dim) {
    const std::size_t blocks =
        static_cast<std::size_t>(out_dim) * in_dim / 32;
    std::vector<std::uint8_t> weights(blocks * 18);
    std::uint32_t state = 12345u;
    for (std::size_t block = 0; block < blocks; ++block) {
        // f16 0.5 scale, then 16 bytes of pseudorandom qs nibbles.
        weights[block * 18 + 0] = 0x00;
        weights[block * 18 + 1] = 0x38;
        for (int i = 0; i < 16; ++i) {
            state = state * 1664525u + 1013904223u;
            weights[block * 18 + 2 + i] =
                static_cast<std::uint8_t>(state >> 24);
        }
    }
    return weights;
}

void time_kernel(const Shape& shape, DeviceBuffer& weights,
                 DeviceBuffer& activations, DeviceBuffer& output, bool pipelined,
                 double* milliseconds) {
    const dim3 grid((shape.out_dim + 63) / 64, (shape.seq + 127) / 128);
    auto launch = [&] {
        if (pipelined) {
            __choreo_device_q4_0_wgmma_5120_pipe<<<grid, kThreads,
                                                  kPipeSharedBytes>>>(
                static_cast<unsigned char*>(weights.data()),
                static_cast<f16*>(weights.data()),
                static_cast<f16*>(activations.data()),
                static_cast<float*>(output.data()), shape.in_dim,
                shape.out_dim, shape.seq);
        } else {
            __choreo_device_q4_0_wgmma_5120<<<grid, kThreads>>>(
                static_cast<unsigned char*>(weights.data()),
                static_cast<f16*>(weights.data()),
                static_cast<f16*>(activations.data()),
                static_cast<float*>(output.data()), shape.in_dim,
                shape.out_dim, shape.seq);
        }
        check_cuda(cudaGetLastError(), "kernel launch");
    };
    for (int warmup = 0; warmup < 3; ++warmup) launch();
    check_cuda(cudaDeviceSynchronize(), "warmup sync");
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate");
    constexpr int kReps = 20;
    check_cuda(cudaEventRecord(start), "cudaEventRecord");
    for (int rep = 0; rep < kReps; ++rep) launch();
    check_cuda(cudaEventRecord(stop), "cudaEventRecord");
    check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
    float elapsed = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed, start, stop),
               "cudaEventElapsedTime");
    check_cuda(cudaEventDestroy(start), "cudaEventDestroy");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy");
    *milliseconds = elapsed / kReps;
}

void run_case(const Shape& shape) {
    CHECK(shape.in_dim == 5120);
    CHECK(shape.out_dim % 64 == 0);
    const std::size_t weight_elements =
        static_cast<std::size_t>(shape.out_dim) * shape.in_dim;
    CHECK(weight_elements % 32 == 0);
    const std::size_t output_bytes = static_cast<std::size_t>(shape.seq) *
                                     shape.out_dim * sizeof(float);

    const auto weights = make_weights(shape.out_dim, shape.in_dim);
    std::vector<__half> activations(static_cast<std::size_t>(shape.seq) *
                                    shape.in_dim);
    for (std::size_t i = 0; i < activations.size(); ++i) {
        activations[i] = __float2half(
            static_cast<float>((static_cast<int>(i) * 7 + 3) % 17) / 8.0f);
    }

    DeviceBuffer device_weights;
    DeviceBuffer device_activations;
    DeviceBuffer device_serial;
    DeviceBuffer device_pipe;
    CHECK(device_weights.allocate(weights.size()));
    CHECK(device_weights.upload(weights.data(), weights.size()));
    CHECK(device_activations.allocate(activations.size() * sizeof(__half)));
    CHECK(device_activations.upload(activations.data(),
                                    activations.size() * sizeof(__half)));
    CHECK(device_serial.allocate(output_bytes));
    CHECK(device_pipe.allocate(output_bytes));

    const dim3 grid((shape.out_dim + 63) / 64, (shape.seq + 127) / 128);
    // Serial reference, then the pipelined arm with the repaired ring pool.
    __choreo_device_q4_0_wgmma_5120<<<grid, kThreads>>>(
        static_cast<unsigned char*>(device_weights.data()),
        static_cast<f16*>(device_weights.data()),
        static_cast<f16*>(device_activations.data()),
        static_cast<float*>(device_serial.data()), shape.in_dim, shape.out_dim,
        shape.seq);
    check_cuda(cudaGetLastError(), "serial launch");
    __choreo_device_q4_0_wgmma_5120_pipe<<<grid, kThreads, kPipeSharedBytes>>>(
        static_cast<unsigned char*>(device_weights.data()),
        static_cast<f16*>(device_weights.data()),
        static_cast<f16*>(device_activations.data()),
        static_cast<float*>(device_pipe.data()), shape.in_dim, shape.out_dim,
        shape.seq);
    check_cuda(cudaGetLastError(), "pipe launch");
    check_cuda(cudaDeviceSynchronize(), "parity sync");

    std::vector<float> serial(output_bytes / sizeof(float));
    std::vector<float> pipe(serial.size());
    CHECK(device_serial.download(serial.data(), output_bytes));
    CHECK(device_pipe.download(pipe.data(), output_bytes));
    std::size_t mismatches = 0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < serial.size(); ++i) {
        if (std::memcmp(&serial[i], &pipe[i], sizeof(float)) != 0) {
            ++mismatches;
            const double diff =
                serial[i] > pipe[i] ? serial[i] - pipe[i] : pipe[i] - serial[i];
            if (diff > max_abs) max_abs = diff;
        }
    }
    std::printf("pipe %-5s out=%d in=%d seq=%d grid=(%u,%u) block=%d "
                "dynamic_shared=%d: bitwise_diff=%zu max_abs=%.6g\n",
                shape.name, shape.out_dim, shape.in_dim, shape.seq, grid.x,
                grid.y, kThreads, kPipeSharedBytes, mismatches, max_abs);
    CHECK(mismatches == 0);

    double serial_ms = 0.0;
    double pipe_ms = 0.0;
    time_kernel(shape, device_weights, device_activations, device_serial, false,
                &serial_ms);
    time_kernel(shape, device_weights, device_activations, device_pipe, true,
                &pipe_ms);
    std::printf("pipe %-5s out=%d in=%d seq=%d: serial=%.3f ms pipe=%.3f ms "
                "speedup=%.2fx\n",
                shape.name, shape.out_dim, shape.in_dim, shape.seq, serial_ms,
                pipe_ms, serial_ms / pipe_ms);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("croqtile pipe skipped (no device)\n");
        return 77;
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
        std::printf("croqtile pipe skipped (cannot query device)\n");
        return 77;
    }
    std::printf("device: %s sm_%d%d\n", properties.name, properties.major,
                properties.minor);
    if (properties.major != 9 || properties.minor != 0) {
        std::printf("croqtile pipe skipped (needs sm_90)\n");
        return 77;
    }
    try {
        check_launch_contract();
        check_attributes();
        const Shape shapes[] = {
            {"wqkv", 10240, 5120, 128},
            {"wq", 12288, 5120, 128},
            {"gate", 17408, 5120, 128},
            {"tail", 17408, 5120, 60},
        };
        for (const Shape& shape : shapes) run_case(shape);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::printf("croqtile pipe tests passed\n");
    return 0;
}
