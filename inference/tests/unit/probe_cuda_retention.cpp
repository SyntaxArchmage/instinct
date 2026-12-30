#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void measure(int tokens, int extent_blocks, int reps) {
    constexpr int block_tokens = 128;
    constexpr int slabs = 32;
    constexpr std::size_t bytes_per_token_per_slab = 2048;
    const int blocks = tokens / block_tokens;
    const std::size_t block_slab_bytes = block_tokens * bytes_per_token_per_slab;
    const std::size_t slab_bytes = tokens * bytes_per_token_per_slab;
    const std::size_t bytes = slabs * slab_bytes;
    unsigned char* host = nullptr;
    unsigned char* device = nullptr;
    check(cudaMallocHost(&host, bytes));
    check(cudaMalloc(&device, bytes));
    for (int block = 0; block < blocks; ++block) {
        for (int slab = 0; slab < slabs; ++slab) {
            const std::size_t offset = extent_blocks == 1
                ? (static_cast<std::size_t>(block) * slabs + slab) * block_slab_bytes
                : static_cast<std::size_t>(slab) * slab_bytes + block * block_slab_bytes;
            std::memset(host + offset, (block * slabs + slab) % 251, block_slab_bytes);
        }
    }
    cudaEvent_t start;
    cudaEvent_t stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::vector<double> wall_ms;
    std::vector<double> event_ms;
    for (int rep = -1; rep < reps; ++rep) {
        const auto begin = std::chrono::steady_clock::now();
        check(cudaEventRecord(start));
        if (extent_blocks == 1) {
            for (int block = 0; block < blocks; ++block) {
                for (int slab = 0; slab < slabs; ++slab) {
                    const std::size_t source = (static_cast<std::size_t>(block) * slabs + slab) * block_slab_bytes;
                    const std::size_t destination = static_cast<std::size_t>(slab) * slab_bytes + block * block_slab_bytes;
                    check(cudaMemcpyAsync(device + destination, host + source, block_slab_bytes,
                                          cudaMemcpyHostToDevice));
                }
            }
        } else {
            for (int slab = 0; slab < slabs; ++slab) {
                for (int block = 0; block < blocks; block += extent_blocks) {
                    const std::size_t offset = static_cast<std::size_t>(slab) * slab_bytes + block * block_slab_bytes;
                    const std::size_t count = std::min(extent_blocks, blocks - block) * block_slab_bytes;
                    check(cudaMemcpyAsync(device + offset, host + offset, count, cudaMemcpyHostToDevice));
                }
            }
        }
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        const auto end = std::chrono::steady_clock::now();
        float elapsed = 0.0f;
        check(cudaEventElapsedTime(&elapsed, start, stop));
        if (rep >= 0) {
            wall_ms.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
            event_ms.push_back(elapsed);
        }
    }
    std::vector<unsigned char> downloaded(slab_bytes);
    for (int slab = 0; slab < slabs; ++slab) {
        check(cudaMemcpy(downloaded.data(), device + slab * slab_bytes, slab_bytes, cudaMemcpyDeviceToHost));
        for (int block = 0; block < blocks; ++block) {
            const std::size_t source = extent_blocks == 1
                ? (static_cast<std::size_t>(block) * slabs + slab) * block_slab_bytes
                : static_cast<std::size_t>(slab) * slab_bytes + block * block_slab_bytes;
            if (std::memcmp(downloaded.data() + block * block_slab_bytes, host + source, block_slab_bytes)) {
                throw std::runtime_error("copy verification failed");
            }
        }
    }
    const int copies = slabs * ((blocks + extent_blocks - 1) / extent_blocks);
    std::printf("{\"tokens\":%d,\"extent_blocks\":%d,\"bytes\":%zu,\"copies\":%d,"
                "\"wall_ms_median\":%.6f,\"event_ms_median\":%.6f,\"verified\":true,\"wall_ms\":[",
                tokens, extent_blocks, bytes, copies, median(wall_ms), median(event_ms));
    for (std::size_t index = 0; index < wall_ms.size(); ++index) {
        std::printf("%s%.6f", index ? "," : "", wall_ms[index]);
    }
    std::printf("],\"event_ms\":[");
    for (std::size_t index = 0; index < event_ms.size(); ++index) {
        std::printf("%s%.6f", index ? "," : "", event_ms[index]);
    }
    std::printf("]}\n");
    std::fflush(stdout);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(device));
    check(cudaFreeHost(host));
}
}

int main(int argc, char** argv) {
    try {
        const int reps = argc > 1 ? std::atoi(argv[1]) : 5;
        if (reps < 1 || reps > 100) throw std::runtime_error("reps must be in 1..100");
        for (int tokens : {128, 1024, 4096, 16384, 65536}) {
            for (int extent : {1, 8, 128, 512}) measure(tokens, extent, reps);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
