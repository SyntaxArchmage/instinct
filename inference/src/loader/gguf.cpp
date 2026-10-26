#include "loader/gguf.h"
#include <array>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <istream>
#include <iterator>
#include <limits>
#include <unordered_set>
#include <utility>
namespace instinct::loader {
namespace {
constexpr std::uint64_t kMaxMetadataBytes = 256ull << 20;
// Wire sizes of the scalar metadata types, indexed by GgufType.
constexpr std::uint64_t kMetaSize[] = {1, 1, 2, 2, 4, 4, 4, 1, 8, 12, 8, 8, 8};
struct TypeInfo { std::int32_t id; const char* name; std::uint32_t block; std::uint32_t size; };
// Mirrors ggml's type_traits where the block layout is stable. block == 0 means
// the byte size is unknown here; such types are not size-validated.
constexpr TypeInfo kTypes[] = {
    {0, "f32", 1, 4}, {1, "f16", 1, 2}, {2, "q4_0", 32, 18}, {3, "q4_1", 32, 20},
    {6, "q5_0", 32, 22}, {7, "q5_1", 32, 24}, {8, "q8_0", 32, 34}, {9, "q8_1", 32, 36},
    {10, "q2_K", 256, 84}, {11, "q3_K", 256, 110}, {12, "q4_K", 256, 144},
    {13, "q5_K", 256, 176}, {14, "q6_K", 256, 210}, {15, "q8_K", 256, 292},
    {16, "iq2_xxs", 256, 66}, {17, "iq2_xs", 256, 74}, {18, "iq3_xxs", 256, 98},
    {19, "iq1_s", 256, 50}, {20, "iq4_nl", 32, 18}, {21, "iq3_s", 256, 110},
    {22, "iq2_s", 256, 82}, {23, "iq4_xs", 256, 136}, {24, "i8", 1, 1},
    {25, "i16", 1, 2}, {26, "i32", 1, 4}, {27, "i64", 1, 8}, {28, "f64", 1, 8},
    {29, "iq1_m", 256, 56}, {30, "bf16", 1, 2}, {34, "tq1_0", 256, 54},
    {35, "tq2_0", 256, 66}, {39, "mxfp4", 32, 17}, {40, "nvfp4", 0, 0},
    {41, "q1_0", 0, 0}, {42, "q2_0", 0, 0},
};
constexpr std::size_t kMaxGgmlType = 43;
[[noreturn]] void fail(std::string message, std::uint64_t offset) {
    throw GgufError{std::move(message), offset};
}
bool valid_meta_type(std::int32_t type) {
    return type >= 0 && static_cast<std::size_t>(type) < std::size(kMetaSize);
}
const TypeInfo* type_info(std::int32_t type) {
    static const auto table = [] {
        std::array<const TypeInfo*, kMaxGgmlType> entries{};
        for (const auto& info : kTypes) entries[static_cast<std::size_t>(info.id)] = &info;
        return entries;
    }();
    return type >= 0 && static_cast<std::size_t>(type) < table.size() ? table[type] : nullptr;
}
template <typename T>
T from_le(T value) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    if constexpr (sizeof(T) == 2) return static_cast<T>(__builtin_bswap16(static_cast<std::uint16_t>(value)));
    if constexpr (sizeof(T) == 4) return static_cast<T>(__builtin_bswap32(static_cast<std::uint32_t>(value)));
    if constexpr (sizeof(T) == 8) return static_cast<T>(__builtin_bswap64(static_cast<std::uint64_t>(value)));
#endif
    return value;
}
class Cursor {
public:
    Cursor(std::istream& in, std::uint64_t size) : in_(in), size_(size) {}
    std::uint64_t position() const { return position_; }
    std::uint64_t remaining() const { return size_ - position_; }
    void charge(std::uint64_t bytes, std::uint64_t offset) {
        if (bytes > kMaxMetadataBytes - allocated_) fail("metadata value too large", offset);
        allocated_ += bytes;
    }
    void charge_array(std::uint64_t count, std::uint64_t element_size, std::uint64_t offset) {
        if (count > (kMaxMetadataBytes - allocated_) / element_size) {
            fail("metadata value too large", offset);
        }
        charge(count * element_size, offset);
    }
    std::uint8_t u8() { std::uint8_t value; read(&value, 1); return value; }
    std::uint16_t u16() { return read_int<std::uint16_t>(); }
    std::uint32_t u32() { return read_int<std::uint32_t>(); }
    std::uint64_t u64() { return read_int<std::uint64_t>(); }
    std::int32_t i32() { return bitcast<std::int32_t>(u32()); }
    std::int64_t i64() { return bitcast<std::int64_t>(u64()); }
    float f32() { return bitcast<float>(u32()); }
    double f64() { return bitcast<double>(u64()); }
    std::string str() {
        const std::uint64_t length = u64();
        if (length > remaining()) fail("string exceeds input", position_);
        charge(length, position_);
        std::string value(static_cast<std::size_t>(length), '\0');
        read(value.data(), value.size());
        return value;
    }
private:
    template <typename T>
    T read_int() {
        T value{};
        read(&value, sizeof value);
        return from_le(value);
    }
    template <typename T, typename U>
    T bitcast(U raw) { T value; std::memcpy(&value, &raw, sizeof value); return value; }
    void read(void* destination, std::size_t count) {
        if (count > remaining()) fail("truncated input", position_);
        auto* buffer = static_cast<char*>(destination);
        const auto got = in_.rdbuf()->sgetn(buffer, static_cast<std::streamsize>(count));
        if (got != static_cast<std::streamsize>(count)) fail("truncated or unreadable input", position_);
        position_ += count;
    }
    std::istream& in_;
    std::uint64_t size_;
    std::uint64_t allocated_ = 0;
    std::uint64_t position_ = 0;
};
GgufValue read_value(Cursor& cursor, GgufType type);
GgufValue read_array(Cursor& cursor, GgufType element_type) {
    const std::uint64_t count = cursor.u64();
    const std::uint64_t minimum = kMetaSize[static_cast<std::size_t>(element_type)];
    if (count > cursor.remaining() / minimum) fail("invalid array length", cursor.position());
    cursor.charge_array(count, sizeof(GgufValue), cursor.position());
    GgufValue value;
    value.type = GgufType::Array;
    value.array.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        value.array.push_back(read_value(cursor, element_type));
    }
    return value;
}
GgufValue read_value(Cursor& cursor, GgufType type) {
    if (type == GgufType::Array) {
        const auto element_type = static_cast<GgufType>(cursor.i32());
        // GGUF arrays are flat; the reference loader rejects array-of-array.
        if (!valid_meta_type(static_cast<std::int32_t>(element_type)) ||
            element_type == GgufType::Array) {
            fail("invalid array element type", cursor.position() - 4);
        }
        return read_array(cursor, element_type);
    }
    GgufValue value;
    value.type = type;
    switch (type) {
        case GgufType::U8: value.scalar = std::uint64_t(cursor.u8()); break;
        case GgufType::I8: value.scalar = std::int64_t(std::int8_t(cursor.u8())); break;
        case GgufType::U16: value.scalar = std::uint64_t(cursor.u16()); break;
        case GgufType::I16: value.scalar = std::int64_t(std::int16_t(cursor.u16())); break;
        case GgufType::U32: value.scalar = std::uint64_t(cursor.u32()); break;
        case GgufType::I32: value.scalar = std::int64_t(cursor.i32()); break;
        case GgufType::F32: value.scalar = double(cursor.f32()); break;
        case GgufType::Bool: {
            const std::uint8_t byte = cursor.u8();
            if (byte > 1) fail("invalid boolean metadata value", cursor.position() - 1);
            value.scalar = std::uint64_t(byte);
            break;
        }
        case GgufType::String: value.text = cursor.str(); break;
        case GgufType::U64: value.scalar = cursor.u64(); break;
        case GgufType::I64: value.scalar = cursor.i64(); break;
        case GgufType::F64: value.scalar = cursor.f64(); break;
        case GgufType::Array: break;  // handled above
    }
    return value;
}
std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    const std::uint64_t remainder = value % alignment;
    if (remainder == 0) return value;
    const std::uint64_t padding = alignment - remainder;
    if (value > std::numeric_limits<std::uint64_t>::max() - padding) fail("alignment overflow", value);
    return value + padding;
}
std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::uint64_t offset) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        fail("tensor element count overflows", offset);
    }
    return a * b;
}
std::optional<std::uint64_t> tensor_bytes(const GgufTensor& tensor, const TypeInfo& info,
                                          std::uint64_t offset) {
    if (info.block == 0) return std::nullopt;
    if (tensor.ne[0] % info.block != 0) {
        fail("tensor row size is not a multiple of its block", offset);
    }
    std::uint64_t rows = 1;
    for (std::uint32_t d = 1; d < tensor.n_dims; ++d) {
        rows = checked_mul(rows, tensor.ne[d], offset);
    }
    return checked_mul(checked_mul(tensor.ne[0] / info.block, info.size, offset), rows, offset);
}
}  // namespace
const char* ggml_type_name(std::int32_t type) {
    const TypeInfo* info = type_info(type);
    return info == nullptr ? nullptr : info->name;
}
std::optional<GgufModel> parse_gguf(std::istream& input, std::uint64_t file_size, GgufError* error) {
    try {
        if (file_size < 24) fail("file is smaller than the GGUF header", 0);
        Cursor cursor(input, file_size);
        if (cursor.u32() != 0x46554747u) fail("bad GGUF magic", 0);  // "GGUF" in little-endian
        const std::uint32_t version = cursor.u32();
        if (version != 2 && version != 3) {
            fail("unsupported GGUF version " + std::to_string(version), 4);
        }
        const std::uint64_t tensor_count = cursor.u64();
        const std::uint64_t kv_count = cursor.u64();
        const auto max_count = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
        if (tensor_count > max_count || kv_count > max_count ||
            kv_count > cursor.remaining() / 13 || tensor_count > cursor.remaining() / 24) {
            fail("absurd GGUF record count", 8);
        }
        GgufModel model;
        model.version = version;
        model.file_size = file_size;
        for (std::uint64_t i = 0; i < kv_count; ++i) {
            std::string key = cursor.str();
            if (key.empty() || key.find('\0') != std::string::npos) {
                fail("invalid metadata key", cursor.position());
            }
            auto position = model.metadata.lower_bound(key);
            if (position != model.metadata.end() && position->first == key) {
                fail("duplicate metadata key: " + key, cursor.position());
            }
            const auto type = static_cast<GgufType>(cursor.i32());
            if (!valid_meta_type(static_cast<std::int32_t>(type))) {
                fail("invalid metadata type " + std::to_string(static_cast<std::int32_t>(type)),
                     cursor.position() - 4);
            }
            cursor.charge(sizeof(std::string) + sizeof(GgufValue) + key.size(), cursor.position());
            model.metadata.emplace_hint(position, std::move(key), read_value(cursor, type));
        }
        if (const auto it = model.metadata.find("general.alignment"); it != model.metadata.end()) {
            const auto* alignment = std::get_if<std::uint64_t>(&it->second.scalar);
            if (it->second.type != GgufType::U32 || alignment == nullptr || *alignment == 0 ||
                (*alignment & (*alignment - 1)) != 0) {
                fail("general.alignment must be a nonzero power-of-two uint32", cursor.position());
            }
            model.alignment = static_cast<std::uint32_t>(*alignment);
        }
        cursor.charge_array(tensor_count, sizeof(GgufTensor), cursor.position());
        model.tensors.reserve(static_cast<std::size_t>(tensor_count));
        std::unordered_set<std::string> tensor_names;
        tensor_names.reserve(static_cast<std::size_t>(tensor_count));
        for (std::uint64_t i = 0; i < tensor_count; ++i) {
            GgufTensor tensor;
            tensor.name = cursor.str();
            if (tensor.name.empty() || tensor.name.size() >= 64 ||
                tensor.name.find('\0') != std::string::npos) {
                fail("invalid tensor name", cursor.position());
            }
            cursor.charge(tensor.name.size() + 64, cursor.position());
            if (!tensor_names.insert(tensor.name).second) {
                fail("duplicate tensor name: " + tensor.name, cursor.position());
            }
            tensor.n_dims = cursor.u32();
            if (tensor.n_dims == 0 || tensor.n_dims > tensor.ne.size()) {
                fail("tensor has an invalid number of dimensions", cursor.position() - 4);
            }
            std::uint64_t elements = 1;
            for (std::uint32_t d = 0; d < tensor.n_dims; ++d) {
                tensor.ne[d] = cursor.u64();
                if (tensor.ne[d] > max_count) fail("negative tensor dimension", cursor.position() - 8);
                elements = checked_mul(elements, tensor.ne[d], cursor.position() - 8);
            }
            tensor.type = cursor.i32();
            const TypeInfo* info = type_info(tensor.type);
            if (info == nullptr) {
                fail("invalid ggml tensor type " + std::to_string(tensor.type), cursor.position() - 4);
            }
            tensor.offset = cursor.u64();
            if (tensor.offset % model.alignment != 0) {
                fail("tensor offset is not aligned", cursor.position() - 8);
            }
            model.tensors.push_back(std::move(tensor));
        }
        const std::uint64_t metadata_end = cursor.position();
        model.data_offset = tensor_count == 0 ? metadata_end : align_up(metadata_end, model.alignment);
        if (model.data_offset > file_size) fail("tensor data offset is past end of file", metadata_end);
        const std::uint64_t data_bytes = file_size - model.data_offset;

        // The reference loader requires a packed layout and checks every tensor
        // against the available data. Types with unknown block layouts only get
        // the offset-in-file check.
        std::uint64_t expected = 0;
        bool packed = true;
        for (const auto& tensor : model.tensors) {
            const TypeInfo* info = type_info(tensor.type);
            const auto bytes = tensor_bytes(tensor, *info, metadata_end);
            if (bytes) {
                if (packed && tensor.offset != expected) {
                    fail("tensor '" + tensor.name + "' offset " + std::to_string(tensor.offset) +
                             " does not match expected " + std::to_string(expected),
                         metadata_end);
                }
                if (data_bytes != 0 &&
                    (tensor.offset > data_bytes || *bytes > data_bytes - tensor.offset)) {
                    fail("tensor data is past end of file", metadata_end);
                }
                expected = align_up(expected + *bytes, model.alignment);
            } else {
                packed = false;
                if (data_bytes != 0 && tensor.offset >= data_bytes) {
                    fail("tensor data is past end of file", metadata_end);
                }
            }
        }
        return model;
    } catch (const GgufError& failure) {
        if (error != nullptr) *error = failure;
    } catch (const std::exception& exception) {
        if (error != nullptr) *error = {exception.what(), 0};
    }
    return std::nullopt;
}
const GgufTensor* GgufModel::find_tensor(std::string_view name) const {
    for (const GgufTensor& tensor : tensors) {
        if (tensor.name == name) return &tensor;
    }
    return nullptr;
}

std::int32_t eos_token_id(const GgufModel& model) {
    const GgufValue* value = model.find("tokenizer.ggml.eos_token_id");
    if (value == nullptr || value->type != GgufType::U32) return -1;
    const auto id = std::get<std::uint64_t>(value->scalar);
    if (id > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return -1;
    }
    return static_cast<std::int32_t>(id);
}

std::optional<std::uint64_t> tensor_byte_size(const GgufTensor& tensor) {
    const TypeInfo* info = type_info(tensor.type);
    if (info == nullptr) return std::nullopt;
    try {
        return tensor_bytes(tensor, *info, 0);
    } catch (const GgufError&) {
        return std::nullopt;
    }
}
std::optional<GgufModel> parse_gguf(const std::filesystem::path& path, GgufError* error) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        if (error != nullptr) *error = {"cannot open file", 0};
        return std::nullopt;
    }
    std::error_code ec;
    const std::uint64_t size = std::filesystem::file_size(path, ec);
    if (ec) {
        if (error != nullptr) *error = {"cannot determine file size", 0};
        return std::nullopt;
    }
    return parse_gguf(input, size, error);
}
}  // namespace instinct::loader
