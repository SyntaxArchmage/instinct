#include "loader/gguf.h"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
using namespace instinct::loader;
namespace {
using Bytes = std::vector<std::uint8_t>;
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)
void put(Bytes& out, std::string_view text) { out.insert(out.end(), text.begin(), text.end()); }
void le(Bytes& out, std::uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}
void u16(Bytes& out, std::uint16_t value) { le(out, value, 2); }
void u32(Bytes& out, std::uint32_t value) { le(out, value, 4); }
void u64(Bytes& out, std::uint64_t value) { le(out, value, 8); }
void f32(Bytes& out, float value) { std::uint32_t bits; std::memcpy(&bits, &value, 4); u32(out, bits); }
void f64(Bytes& out, double value) { std::uint64_t bits; std::memcpy(&bits, &value, 8); u64(out, bits); }
void str(Bytes& out, std::string_view text) { u64(out, text.size()); put(out, text); }
void key(Bytes& out, std::string_view name, GgufType type) {
    str(out, name); u32(out, static_cast<std::uint32_t>(type));
}
void header(Bytes& out, std::uint32_t version, std::uint64_t tensors, std::uint64_t kvs) {
    put(out, "GGUF"); u32(out, version); u64(out, tensors); u64(out, kvs);
}
void tensor(Bytes& out, std::string_view name, std::initializer_list<std::uint64_t> dims,
            std::int32_t type, std::uint64_t offset) {
    str(out, name); u32(out, static_cast<std::uint32_t>(dims.size()));
    for (const auto dim : dims) u64(out, dim);
    u32(out, type); u64(out, offset);
}
void pad(Bytes& out, std::size_t alignment, std::size_t payload = 0) {
    while (out.size() % alignment != 0) out.push_back(0);
    out.insert(out.end(), payload, 0);
}
Bytes make_gguf(bool explicit_alignment = false, std::uint32_t version = 3) {
    Bytes out;
    header(out, version, 2, explicit_alignment ? 4 : 3);
    key(out, "general.architecture", GgufType::String);
    str(out, "qwen35");
    key(out, "qwen35.context_length", GgufType::U32);
    u32(out, 262144);
    key(out, "tokenizer.ggml.tokens", GgufType::Array);
    u32(out, static_cast<std::uint32_t>(GgufType::String));
    u64(out, 4);
    for (const std::string_view token : {"a", "b", "c", "d"}) str(out, token);
    if (explicit_alignment) { key(out, "general.alignment", GgufType::U32); u32(out, 64); }
    tensor(out, "token_embd.weight", {8, 4}, 0, 0);
    tensor(out, "blk.0.attn_q.weight", {32, 2}, 8, 128);
    pad(out, explicit_alignment ? 64 : 32, 224);
    return out;
}
Bytes all_types_gguf() {
    Bytes out;
    header(out, 3, 0, 13);
    key(out, "u8", GgufType::U8); out.push_back(7);
    key(out, "i8", GgufType::I8); out.push_back(0xfd);
    key(out, "u16", GgufType::U16); u16(out, 500);
    key(out, "i16", GgufType::I16); u16(out, static_cast<std::uint16_t>(-500));
    key(out, "u32", GgufType::U32); u32(out, 70000);
    key(out, "i32", GgufType::I32); u32(out, static_cast<std::uint32_t>(-70000));
    key(out, "f32", GgufType::F32); f32(out, 1.5f);
    key(out, "bool", GgufType::Bool); out.push_back(1);
    key(out, "string", GgufType::String); str(out, "hi");
    key(out, "u64", GgufType::U64); u64(out, 1ull << 40);
    key(out, "i64", GgufType::I64); u64(out, static_cast<std::uint64_t>(-(1ll << 40)));
    key(out, "f64", GgufType::F64); f64(out, 2.5);
    key(out, "array", GgufType::Array);
    u32(out, static_cast<std::uint32_t>(GgufType::I16)); u64(out, 2); u16(out, 0xffff); u16(out, 2);
    return out;
}
std::optional<GgufModel> parse(const Bytes& bytes, GgufError& error) {
    std::istringstream input(std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
    return parse_gguf(input, bytes.size(), &error);
}
void expect_bad(const Bytes& bytes, std::string_view expected) {
    GgufError error;
    CHECK(!parse(bytes, error));
    if (error.message.find(expected) == std::string::npos) {
        throw std::runtime_error("expected error containing '" + std::string(expected) +
                                 "', got '" + error.message + "'");
    }
}
Bytes tensor_file(std::string_view name, std::initializer_list<std::uint64_t> dims,
                  std::uint64_t offset, std::size_t payload) {
    Bytes out;
    header(out, 3, 1, 0);
    tensor(out, name, dims, 0, offset);
    pad(out, 32, payload);
    return out;
}
}  // namespace
int main() {
    try {
        GgufError error;
        const Bytes bytes = make_gguf();
        const auto model = parse(bytes, error);
        CHECK(model.has_value());
        CHECK(model->version == 3 && model->file_size == 544);
        CHECK(model->metadata.size() == 3 && model->tensors.size() == 2);
        CHECK(model->alignment == 32 && model->data_offset == 320 && model->has_data());
        CHECK(model->file_size - model->data_offset == 224);
        const auto* architecture = model->find("general.architecture");
        CHECK(architecture != nullptr && architecture->text == "qwen35");
        const auto* context = model->find("qwen35.context_length");
        CHECK(context != nullptr && context->type == GgufType::U32 && std::get<std::uint64_t>(context->scalar) == 262144);
        const auto* tokens = model->find("tokenizer.ggml.tokens");
        CHECK(tokens != nullptr && tokens->array.size() == 4 && tokens->array[3].text == "d");
        const auto& first = model->tensors[0];
        CHECK(first.name == "token_embd.weight" && first.n_dims == 2 && first.ne[0] == 8 && first.ne[1] == 4 && first.ne[2] == 1 && first.type == 0 && first.offset == 0);
        const auto& second = model->tensors[1];
        CHECK(second.name == "blk.0.attn_q.weight" && second.ne[0] == 32 && second.ne[1] == 2 && second.type == 8 && second.offset == 128);
        CHECK(std::string(ggml_type_name(8)) == "q8_0");
        CHECK(model->find_tensor("blk.0.attn_q.weight") == &model->tensors[1]);
        CHECK(model->find_tensor("missing") == nullptr);

        // Hand-built models work without a parser.
        GgufModel manual;
        manual.tensors.push_back({"w", 1, {4, 1, 1, 1}, 0, 0});
        CHECK(manual.find_tensor("w") == &manual.tensors[0]);
        CHECK(manual.find_tensor("nope") == nullptr);
        const auto aligned = parse(make_gguf(true), error); CHECK(aligned.has_value() && aligned->alignment == 64 && aligned->data_offset == 384);
        const auto v2 = parse(make_gguf(false, 2), error); CHECK(v2.has_value() && v2->version == 2);

        // Every metadata type decodes with the right signedness and width.
        const auto typed = parse(all_types_gguf(), error);
        CHECK(typed.has_value());
        auto scalar = [&](const char* name) { return typed->find(name)->scalar; };
        CHECK(std::get<std::uint64_t>(scalar("u8")) == 7);
        CHECK(std::get<std::int64_t>(scalar("i8")) == -3);
        CHECK(std::get<std::uint64_t>(scalar("u16")) == 500);
        CHECK(std::get<std::int64_t>(scalar("i16")) == -500);
        CHECK(std::get<std::uint64_t>(scalar("u32")) == 70000);
        CHECK(std::get<std::int64_t>(scalar("i32")) == -70000);
        CHECK(std::get<double>(scalar("f32")) == 1.5);
        CHECK(std::get<std::uint64_t>(scalar("bool")) == 1);
        CHECK(typed->find("string")->text == "hi");
        CHECK(std::get<std::uint64_t>(scalar("u64")) == (1ull << 40));
        CHECK(std::get<std::int64_t>(scalar("i64")) == -(1ll << 40));
        CHECK(std::get<double>(scalar("f64")) == 2.5);
        const auto* array = typed->find("array");
        CHECK(array != nullptr && array->array.size() == 2);
        CHECK(std::get<std::int64_t>(array->array[0].scalar) == -1);
        CHECK(std::get<std::int64_t>(array->array[1].scalar) == 2);

        Bytes bad_magic = make_gguf(); bad_magic[0] = 'X'; expect_bad(bad_magic, "magic");
        Bytes truncated = make_gguf(); truncated.resize(80); expect_bad(truncated, "exceeds input");
        Bytes bad_type = make_gguf(); bad_type[52] = 13; expect_bad(bad_type, "invalid metadata type");
        Bytes bad_version = make_gguf(); bad_version[4] = 1; expect_bad(bad_version, "unsupported GGUF version");
        Bytes absurd_count = make_gguf(); absurd_count[16] = 0xff; expect_bad(absurd_count, "absurd");

        Bytes nested; header(nested, 3, 0, 1);
        key(nested, "nested", GgufType::Array);
        u32(nested, static_cast<std::uint32_t>(GgufType::Array)); u64(nested, 1);
        u32(nested, static_cast<std::uint32_t>(GgufType::String)); u64(nested, 2);
        str(nested, "x"); str(nested, "y");
        expect_bad(nested, "invalid array element type");

        Bytes scalars; header(scalars, 3, 0, 1);
        key(scalars, "bytes", GgufType::Array);
        u32(scalars, static_cast<std::uint32_t>(GgufType::U8)); u64(scalars, 3);
        scalars.push_back(7); scalars.push_back(8); scalars.push_back(9);
        const auto scalar_model = parse(scalars, error);
        CHECK(scalar_model.has_value());
        CHECK(std::get<std::uint64_t>(scalar_model->find("bytes")->array[2].scalar) == 9);

        // A sparse U8 array must not expand into 80 bytes per wire byte.
        Bytes sparse; header(sparse, 3, 0, 1);
        key(sparse, "array", GgufType::Array);
        u32(sparse, static_cast<std::uint32_t>(GgufType::U8)); u64(sparse, 4000000);
        sparse.insert(sparse.end(), 4000000, 0);
        expect_bad(sparse, "metadata value too large");

        // general.alignment is any nonzero power of two; 4 is valid, 3 is not.
        auto alignment_only = [](std::uint32_t value) {
            Bytes out; header(out, 3, 0, 1);
            key(out, "general.alignment", GgufType::U32); u32(out, value);
            return out;
        };
        CHECK(parse(alignment_only(4), error).has_value());
        expect_bad(alignment_only(3), "power-of-two");

        // Tensor names must be unique and NUL-free.
        expect_bad(tensor_file(std::string_view("a\0b", 3), {4}, 0, 16), "invalid tensor name");
        Bytes duplicate; header(duplicate, 3, 2, 0);
        tensor(duplicate, "w", {4}, 0, 0); tensor(duplicate, "w", {4}, 0, 16);
        pad(duplicate, 32, 32);
        expect_bad(duplicate, "duplicate tensor name");

        // Metadata-only files are valid; a partial data blob is not.
        Bytes cut_at_data = make_gguf(); cut_at_data.resize(320);
        const auto metadata_only = parse(cut_at_data, error);
        CHECK(metadata_only.has_value() && !metadata_only->has_data());
        Bytes cut_past_data = make_gguf(); cut_past_data.resize(321); expect_bad(cut_past_data, "past end of file");

        // Tensors must be packed in order and lie inside the data blob.
        expect_bad(tensor_file("w", {4}, 1ull << 40, 32), "does not match expected");
        const auto int64_max = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
        expect_bad(tensor_file("w", {1ull << 62, 4}, 0, 32), "overflows");
        expect_bad(tensor_file("w", {int64_max, 2}, 0, 32), "overflows");
        CHECK(parse(tensor_file("w", {4, 2}, 0, 32), error).has_value());
        expect_bad(tensor_file("w", {4, 2}, 0, 16), "past end of file");

        // A quantized row must contain whole blocks even when the total element
        // count is aligned. Binding relies on this parse-time invariant.
        Bytes misaligned_row;
        header(misaligned_row, 3, 1, 0);
        tensor(misaligned_row, "w", {34, 32}, 2, 0);
        pad(misaligned_row, 32, 576);
        expect_bad(misaligned_row, "row size");
        Bytes gapped; header(gapped, 3, 2, 0);
        tensor(gapped, "a", {4}, 0, 0); tensor(gapped, "b", {4}, 0, 64);
        pad(gapped, 32, 96);
        expect_bad(gapped, "does not match expected");
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "gguf tests passed\n";
}
