#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace instinct::loader {
enum class GgufType : std::int32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, Bool = 7,
    String = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12,
};
struct GgufValue {
    GgufType type = GgufType::U8;
    std::variant<std::uint64_t, std::int64_t, double> scalar;
    std::string text;
    std::vector<GgufValue> array;
};
struct GgufTensor {
    std::string name;
    std::uint32_t n_dims = 0;
    std::array<std::uint64_t, 4> ne{1, 1, 1, 1};
    std::int32_t type = -1;
    std::uint64_t offset = 0;
};
struct GgufModel {
    std::uint32_t version = 0;
    std::uint32_t alignment = 32;
    std::uint64_t data_offset = 0;  // aligned to `alignment` when tensors exist
    std::uint64_t file_size = 0;
    std::map<std::string, GgufValue> metadata;
    std::vector<GgufTensor> tensors;
    bool has_data() const { return file_size > data_offset; }
    const GgufValue* find(const std::string& key) const {
        const auto it = metadata.find(key);
        return it == metadata.end() ? nullptr : &it->second;
    }
    // Linear scan; callers resolve tensors once at load time.
    const GgufTensor* find_tensor(std::string_view name) const;
};
struct GgufError { std::string message; std::uint64_t offset = 0; };
// Metadata-only parse: tensor data is never read. Tensor offsets and sizes are
// validated against the file; unknown ggml types are not size-checked.
std::optional<GgufModel> parse_gguf(std::istream& in, std::uint64_t file_size,
                                    GgufError* error = nullptr);
std::optional<GgufModel> parse_gguf(const std::filesystem::path& path,
                                    GgufError* error = nullptr);
const char* ggml_type_name(std::int32_t type);
// Byte size of a tensor for known block layouts. nullopt for unknown types or
// a shape that cannot be sized.
std::optional<std::uint64_t> tensor_byte_size(const GgufTensor& tensor);

// tokenizer.ggml.eos_token_id as int32, or -1 when absent/out of range.
std::int32_t eos_token_id(const GgufModel& model);
}  // namespace instinct::loader
