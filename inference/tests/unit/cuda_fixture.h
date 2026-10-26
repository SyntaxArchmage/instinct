#pragma once

#include <cuda_runtime.h>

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

// Test-local owning device buffer; production allocation belongs to runtime.
class CudaBuffer {
public:
    CudaBuffer() = default;
    ~CudaBuffer() { reset(); }
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    bool allocate(std::size_t bytes) {
        if (bytes == 0) return false;
        reset();
        if (cudaMalloc(&data_, bytes) != cudaSuccess) {
            data_ = nullptr;
            return false;
        }
        bytes_ = bytes;
        return true;
    }

    bool upload(const void* source, std::size_t bytes) {
        if (!range_ok(source, bytes)) return false;
        return cudaMemcpy(data_, source, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }

    bool download(void* destination, std::size_t bytes) const {
        if (!range_ok(destination, bytes)) return false;
        return cudaMemcpy(destination, data_, bytes, cudaMemcpyDeviceToHost) ==
               cudaSuccess;
    }

    void* data() { return data_; }
    const void* data() const { return data_; }

private:
    bool range_ok(const void* pointer, std::size_t bytes) const {
        return pointer != nullptr && data_ != nullptr && bytes != 0 && bytes <= bytes_;
    }

    void reset() {
        if (data_ != nullptr) {
            (void)cudaFree(data_);
            data_ = nullptr;
        }
        bytes_ = 0;
    }

    void* data_ = nullptr;
    std::size_t bytes_ = 0;
};

inline int run_cuda_test(const char* name, void (*test)()) {
    try {
        int devices = 0;
        check_cuda(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
        if (devices == 0) {
            std::cout << name << " skipped (no device)\n";
            return 0;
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
