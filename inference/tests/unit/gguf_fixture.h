#pragma once

#include "kernel/quant.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <unistd.h>

namespace instinct::test {
// Minimal GGUF writer for tests: packed tensor payloads, 32-byte alignment.
using Bytes = std::vector<std::uint8_t>;
inline constexpr std::int32_t kQ4_0 = instinct::kernel::kTypeQ4_0;

struct Metadata {
    Bytes bytes;
    std::uint64_t count = 0;
};

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::int32_t type;
    Bytes data;
};

struct TempFile {
    std::filesystem::path path;
    explicit TempFile(const Bytes& bytes) {
        static int counter = 0;
        path = std::filesystem::temp_directory_path() /
               ("instinct_test_" + std::to_string(::getpid()) + "_" +
                std::to_string(counter++));
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!out.good()) throw std::runtime_error("cannot write temporary GGUF");
    }
    ~TempFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

inline void put(Bytes& out, std::string_view text) {
    out.insert(out.end(), text.begin(), text.end());
}
inline void le(Bytes& out, std::uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}
inline void u32(Bytes& out, std::uint32_t value) { le(out, value, 4); }
inline void u64(Bytes& out, std::uint64_t value) { le(out, value, 8); }
inline void f32(Bytes& out, float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    u32(out, bits);
}
inline void str(Bytes& out, std::string_view text) {
    u64(out, text.size());
    put(out, text);
}

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

inline std::uint64_t elements_of(const std::vector<std::uint64_t>& dims) {
    std::uint64_t elements = 1;
    for (const std::uint64_t dim : dims) elements *= dim;
    return elements;
}

inline std::uint64_t elements_of(std::initializer_list<std::uint64_t> dims) {
    return elements_of(std::vector<std::uint64_t>(dims));
}

inline void tensor_meta(Bytes& out, const TensorSpec& spec, std::uint64_t offset) {
    str(out, spec.name);
    u32(out, static_cast<std::uint32_t>(spec.dims.size()));
    for (const std::uint64_t dim : spec.dims) u64(out, dim);
    u32(out, static_cast<std::uint32_t>(spec.type));
    u64(out, offset);
}

inline Bytes make_file(const std::vector<TensorSpec>& specs,
                       const Metadata& metadata = {}) {
    Bytes out;
    put(out, "GGUF");
    u32(out, 3);
    u64(out, specs.size());
    u64(out, metadata.count);
    out.insert(out.end(), metadata.bytes.begin(), metadata.bytes.end());

    std::uint64_t offset = 0;
    for (const TensorSpec& spec : specs) {
        tensor_meta(out, spec, offset);
        offset = align_up(offset + spec.data.size(), 32);
    }
    while (out.size() % 32 != 0) out.push_back(0);
    for (const TensorSpec& spec : specs) {
        out.insert(out.end(), spec.data.begin(), spec.data.end());
        while (out.size() % 32 != 0) out.push_back(0);
    }
    return out;
}

inline void erase_spec(std::vector<TensorSpec>& specs, const std::string& name) {
    specs.erase(std::remove_if(specs.begin(), specs.end(),
                               [&](const TensorSpec& spec) { return spec.name == name; }),
                specs.end());
}

inline Bytes f32_data(std::size_t elements, int mul, int add) {
    Bytes out;
    out.reserve(elements * sizeof(float));
    for (std::size_t i = 0; i < elements; ++i) {
        const int value = (static_cast<int>(i) * mul + add) % 17 - 8;
        f32(out, static_cast<float>(value) / 8.0f);
    }
    return out;
}

inline Bytes quant_block_data(std::size_t elements, std::int32_t type,
                              std::size_t header_offset,
                              std::initializer_list<std::uint8_t> header,
                              int seed = 0) {
    const std::size_t block = instinct::kernel::quant_block_size(type);
    const std::size_t bytes = instinct::kernel::quant_block_bytes(type);
    if (block == 0 || elements % block != 0 || header_offset + header.size() > bytes) {
        throw std::runtime_error("invalid quant fixture");
    }
    Bytes out;
    out.reserve(elements / block * bytes);
    for (std::size_t offset = 0; offset < elements / block; ++offset) {
        for (std::size_t i = 0; i < bytes; ++i) {
            out.push_back(static_cast<std::uint8_t>(
                (static_cast<int>(offset) * 37 + static_cast<int>(i) * 11 + seed) & 0xFF));
        }
        std::uint8_t* block_data = out.data() + out.size() - bytes + header_offset;
        std::size_t i = 0;
        for (const std::uint8_t byte : header) block_data[i++] = byte;
    }
    return out;
}

inline Bytes q4_0_data(std::size_t elements, int seed = 0) {
    return quant_block_data(elements, kQ4_0, 0, {0x00, 0x38}, seed);  // f16 0.5
}

inline Bytes q4_1_data(std::size_t elements) {
    return quant_block_data(elements, instinct::kernel::kTypeQ4_1, 0,
                            {0x00, 0x38, 0x00, 0x34});  // d 0.5, m 0.25
}

inline Bytes q8_0_data(std::size_t elements, int seed = 0) {
    return quant_block_data(elements, instinct::kernel::kTypeQ8_0, 0,
                            {0x00, 0x38}, seed);  // f16 0.5
}

inline Bytes q5_k_data(std::size_t elements) {
    return quant_block_data(elements, instinct::kernel::kTypeQ5_K, 0,
                            {0x00, 0x38, 0x00, 0x34});  // d 0.5, min 0.25
}

inline Bytes q6_k_data(std::size_t elements) {
    return quant_block_data(
        elements, instinct::kernel::kTypeQ6_K,
        instinct::kernel::quant_block_bytes(instinct::kernel::kTypeQ6_K) - 2,
        {0x00, 0x38});  // f16 0.5 at the end of the block
}

inline void add(std::vector<TensorSpec>& specs, std::string name,
                std::initializer_list<std::uint64_t> dims, std::int32_t type, Bytes data) {
    const std::uint64_t elements = elements_of(dims);
    const std::size_t block = instinct::kernel::quant_block_size(type);
    const std::size_t bytes = instinct::kernel::quant_block_bytes(type);
    if (block == 0 || bytes == 0 || elements % block != 0 ||
        data.size() != static_cast<std::size_t>(elements / block) * bytes) {
        throw std::runtime_error("invalid tensor fixture: " + name);
    }
    specs.push_back({std::move(name), std::vector<std::uint64_t>(dims), type, std::move(data)});
}

// Index of the largest element; the first one wins on ties.
inline std::int32_t argmax(const std::vector<float>& values) {
    return static_cast<std::int32_t>(
        std::max_element(values.begin(), values.end()) - values.begin());
}

inline void add_q4_0(std::vector<TensorSpec>& specs, std::string name,
                     std::initializer_list<std::uint64_t> dims, int seed = 0) {
    add(specs, std::move(name), dims, kQ4_0,
        q4_0_data(static_cast<std::size_t>(elements_of(dims)), seed));
}

inline void add_q8_0(std::vector<TensorSpec>& specs, std::string name,
                     std::initializer_list<std::uint64_t> dims, int seed = 0) {
    add(specs, std::move(name), dims, instinct::kernel::kTypeQ8_0,
        q8_0_data(static_cast<std::size_t>(elements_of(dims)), seed));
}

inline void add_f32(std::vector<TensorSpec>& specs, const std::string& name,
                    std::initializer_list<std::uint64_t> dims, int mul, int seed) {
    add(specs, name, dims, 0,
        f32_data(static_cast<std::size_t>(elements_of(dims)), mul, seed));
}
}  // namespace instinct::test
