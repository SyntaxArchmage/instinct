#include "kernel/cuda/rms_norm.h"

#include "kernel/ops.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void check_rms_norm() {
    constexpr int rows = 7;
    constexpr int size = 1000;
    constexpr float kEps = 1e-6f;
    std::vector<float> x(static_cast<std::size_t>(rows) * size);
    std::vector<float> weight(size);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((static_cast<int>(i) * 7 + 3) % 17 - 8) / 8.0f;
    }
    for (int i = 0; i < size; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    const std::size_t bytes = x.size() * sizeof(float);
    std::vector<float> expected(x.size());
    for (int row = 0; row < rows; ++row) {
        instinct::kernel::rms_norm(
            x.data() + static_cast<std::size_t>(row) * size, weight.data(), size, kEps,
            expected.data() + static_cast<std::size_t>(row) * size);
    }

    float* device_x = nullptr;
    float* device_weight = nullptr;
    float* device_out = nullptr;
    check_cuda(cudaMalloc(&device_x, bytes), "cudaMalloc x");
    check_cuda(cudaMalloc(&device_weight, weight.size() * sizeof(float)),
               "cudaMalloc weight");
    check_cuda(cudaMalloc(&device_out, bytes), "cudaMalloc out");
    check_cuda(cudaMemcpy(device_x, x.data(), bytes,
                          cudaMemcpyHostToDevice),
               "copy x");
    check_cuda(cudaMemcpy(device_weight, weight.data(), weight.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "copy weight");
    CHECK(instinct::kernel::cuda::rms_norm(device_x, device_weight, rows, size, kEps,
                                           device_out));
    std::vector<float> actual(x.size());
    check_cuda(cudaMemcpy(actual.data(), device_out, actual.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "copy out");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(actual[i]) - expected[i]);
        CHECK(diff <= 1e-4 + 1e-4 * std::fabs(static_cast<double>(expected[i])));
    }

    CHECK(!instinct::kernel::cuda::rms_norm(nullptr, device_weight, rows, size, kEps,
                                            device_out));
    CHECK(!instinct::kernel::cuda::rms_norm(device_x, device_weight, 0, size, kEps,
                                            device_out));
    check_cuda(cudaFree(device_x), "cudaFree x");
    check_cuda(cudaFree(device_weight), "cudaFree weight");
    check_cuda(cudaFree(device_out), "cudaFree out");
}
}  // namespace

int main() {
    try {
        int devices = 0;
        check_cuda(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
        if (devices == 0) {
            std::cout << "CUDA rms_norm skipped (no device)\n";
            return 0;
        }
        check_rms_norm();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "CUDA rms_norm tests passed\n";
}
