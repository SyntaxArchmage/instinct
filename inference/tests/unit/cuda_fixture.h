#pragma once

#include "runtime/cuda/device_buffer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INSTINCT_TEST_CHECK
#define INSTINCT_TEST_CHECK
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)
#endif

namespace instinct::test {
using DeviceBuffer = instinct::runtime::cuda::DeviceBuffer;

inline void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

inline std::vector<float> pattern(std::size_t size, int mul = 7, int add = 3,
                                  int modulus = 17) {
    std::vector<float> values(size);
    for (std::size_t i = 0; i < size; ++i) {
        values[i] = static_cast<float>((static_cast<int>(i) * mul + add) % modulus - 8) /
                    8.0f;
    }
    return values;
}

inline double max_abs_diff(const std::vector<float>& actual,
                           const std::vector<float>& expected) {
    CHECK(actual.size() == expected.size());
    double max_abs = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        max_abs = std::max(
            max_abs, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    }
    return max_abs;
}

inline void expect_close(const std::vector<float>& actual,
                         const std::vector<float>& expected, const char* name,
                         double atol = 1e-4, double rtol = 1e-4) {
    CHECK(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(actual[i]) - expected[i]);
        if (diff > atol + rtol * std::fabs(static_cast<double>(expected[i]))) {
            throw std::runtime_error(std::string(name) + ": mismatch at " +
                                     std::to_string(i) + ": " +
                                     std::to_string(actual[i]) + " vs " +
                                     std::to_string(expected[i]));
        }
    }
}

inline int run_cuda_test(const char* name, void (*test)()) {
    try {
        int devices = 0;
        check_cuda(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
        if (devices == 0) {
            std::cout << name << " skipped (no device)\n";
            return 77;
        }
        test();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << name << " tests passed\n";
    return 0;
}
}  // namespace instinct::test
