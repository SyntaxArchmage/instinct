#include "instinct/loader/gguf.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>

namespace {
std::string escape(std::string_view text) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size());
    for (const unsigned char byte : text) {
        if (byte < 0x20 || byte == 0x7f || byte == '\\') {
            out += "\\x";
            out += kHex[byte >> 4];
            out += kHex[byte & 0x0f];
        } else {
            out += static_cast<char>(byte);
        }
    }
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: instinct-gguf-inspect <model.gguf>\n";
        return 2;
    }
    instinct::loader::GgufError error;
    const auto model = instinct::loader::parse_gguf(std::filesystem::path(argv[1]), &error);
    if (!model) {
        std::cerr << "instinct-gguf-inspect: " << escape(error.message) << " (at byte "
                  << error.offset << ")\n";
        return 1;
    }
    const auto* architecture = model->find("general.architecture");
    std::cout << "file size: " << model->file_size << " bytes\n"
              << "gguf version: " << model->version << '\n'
              << "architecture: "
              << (architecture != nullptr && architecture->type == instinct::loader::GgufType::String
                      ? escape(architecture->text) : "<missing>") << '\n'
              << "metadata kv count: " << model->metadata.size() << '\n'
              << "tensor count: " << model->tensors.size() << '\n'
              << "alignment: " << model->alignment << '\n'
              << "data offset: " << model->data_offset << '\n'
              << "data bytes: " << model->file_size - model->data_offset
              << (model->has_data() ? "" : " (metadata-only)") << '\n';
    std::array<std::uint64_t, 43> counts{};
    for (const auto& tensor : model->tensors) ++counts[static_cast<std::size_t>(tensor.type)];
    std::cout << "quantization:";
    bool any = false;
    for (std::size_t type = 0; type < counts.size(); ++type) {
        if (counts[type] == 0) continue;
        any = true;
        std::cout << ' ' << instinct::loader::ggml_type_name(static_cast<std::int32_t>(type))
                  << '=' << counts[type];
    }
    if (!any) std::cout << " none";
    std::cout << '\n';
    const auto* tokens = model->find("tokenizer.ggml.tokens");
    if (tokens != nullptr && tokens->type == instinct::loader::GgufType::Array) {
        std::cout << "tokenizer vocab count: " << tokens->array.size() << '\n';
    }
}
