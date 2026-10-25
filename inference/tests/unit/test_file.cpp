#include "instinct/loader/file.h"
#include "instinct/loader/gguf.h"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
using namespace instinct::loader;
namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

struct TempFile {
    std::filesystem::path path;
    explicit TempFile(std::size_t size) {
        path = std::filesystem::temp_directory_path() /
               ("instinct_file_test_" + std::to_string(::getpid()));
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        for (std::size_t i = 0; i < size; ++i) out.put(static_cast<char>(i * 3 + 1));
    }
    ~TempFile() { std::error_code ec; std::filesystem::remove(path, ec); }
};

GgufTensor make_tensor(std::int32_t type, std::uint64_t dim0, std::uint64_t offset) {
    return GgufTensor{"", 1, {dim0, 1, 1, 1}, type, offset};
}
}  // namespace

int main() {
    try {
        GgufModel model;
        model.data_offset = 16;

        CHECK(tensor_byte_size(make_tensor(0, 4, 0)) == 16);   // F32
        CHECK(tensor_byte_size(make_tensor(8, 32, 0)) == 34);  // Q8_0
        CHECK(!tensor_byte_size(make_tensor(40, 64, 0)).has_value());  // NVFP4: unknown layout

        TempFile file(64);
        MappedFile mapped(file.path);
        CHECK(mapped.size() == 64);
        CHECK(mapped.data()[0] == 1);
        CHECK(mapped.data()[63] == static_cast<std::uint8_t>((63 * 3 + 1) & 0xFF));

        const auto inside = tensor_data(model, make_tensor(0, 4, 8), mapped);
        CHECK(inside.has_value() && inside->bytes == 16);
        CHECK(inside->data == mapped.data() + 24);

        // Out of range: data_offset + offset + bytes > file size.
        CHECK(!tensor_data(model, make_tensor(0, 4, 40), mapped).has_value());
        // Unknown layout cannot be mapped.
        CHECK(!tensor_data(model, make_tensor(40, 64, 0), mapped).has_value());

        // MappedFile rejects empty files.
        TempFile empty(0);
        bool threw = false;
        try { MappedFile bad(empty.path); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "file tests passed\n";
}
