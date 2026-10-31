#include "qwen3.8-27b/kv_geometry.h"

#include "qwen38_fixture.h"

#include "loader/gguf.h"
#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/gdn.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using instinct::models::qwen38::blocks_for_budget;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::gdn_state_shape;
using instinct::models::qwen38::KvGeometry;
using instinct::models::qwen38::kv_geometry;
using instinct::test::tiny_config;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

// The tiny fixture is 5 blocks with a full-attention layer every 4th block and
// one MTP block: layers 0..3 are main (3 GDN + 1 full attention), layer 4 is
// the draft head.
void check_tiny_geometry(const KvGeometry& geometry) {
    CHECK(geometry.full_attention_layers == 1);
    CHECK(geometry.gdn_layers == 3);
    // head_count_kv 1 x key_length 32, K and V at f32.
    CHECK(geometry.bytes_per_token == 2 * 1 * 32 * sizeof(float));
    // nextn_predict_layers is 1, so there is one draft layer's cache on top.
    CHECK(geometry.mtp_bytes_per_token == 2 * 1 * 32 * sizeof(float));

    // The GDN total must be the shape gdn_block allocates, so ask the GDN
    // module rather than restating its formula here.
    const auto shape = gdn_state_shape(tiny_config(), nullptr);
    CHECK(shape.has_value());
    const std::size_t per_layer =
        (shape->window_values + shape->recurrent_values) * sizeof(float);
    CHECK(geometry.gdn_state_bytes == 3 * per_layer);
}

// Blocks are whole, so a budget that cannot hold one buys none -- the caller
// must refuse rather than admit a sequence it cannot keep.
void check_block_arithmetic(const KvGeometry& geometry) {
    // A 16-token block is 16 tokens of KV, and the budget buys whole blocks.
    const std::int64_t per_block = static_cast<std::int64_t>(geometry.bytes_per_token) * 16;
    CHECK(blocks_for_budget(geometry, per_block * 8, 16) == 8);
    CHECK(blocks_for_budget(geometry, per_block * 8 + per_block - 1, 16) == 8);
    CHECK(blocks_for_budget(geometry, per_block - 1, 16) == 0);
    CHECK(blocks_for_budget(geometry, 0, 16) == 0);
    CHECK(blocks_for_budget(geometry, -1, 16) == 0);
}

// A config that cannot describe a cache is refused instead of silently sizing
// a zero-byte pool.
void check_refusals() {
    std::string error;
    Config no_layers = tiny_config();
    no_layers.block_count = 1;  // only the MTP layer left
    CHECK(!kv_geometry(no_layers, &error).has_value());
    CHECK(!error.empty());

    Config no_kv = tiny_config();
    no_kv.head_count_kv = 0;
    CHECK(!kv_geometry(no_kv, &error).has_value());

    Config mismatched = tiny_config();
    mismatched.value_length = mismatched.key_length + 1;
    CHECK(!kv_geometry(mismatched, &error).has_value());
    CHECK(error.find("value_length") != std::string::npos);

    Config no_gdn = tiny_config();
    no_gdn.ssm_state_size = 0;
    CHECK(!kv_geometry(no_gdn, &error).has_value());
}

// The real 27B: 64 main layers, a full-attention layer every 4th (16 of them),
// 4 KV heads of 256 f32 each way, which is the 128 KiB/token design 11 records.
void check_real_model() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    if (path == nullptr) {
        std::cout << "real model kv geometry skipped (set INSTINCT_TEST_MODEL)\n";
        return;
    }
    instinct::loader::GgufError gguf_error;
    const auto gguf =
        instinct::loader::parse_gguf(std::filesystem::path(path), &gguf_error);
    CHECK(gguf.has_value());
    std::string error;
    const auto config = instinct::models::qwen38::parse_config(*gguf, &error);
    CHECK(config.has_value());
    const auto geometry = kv_geometry(*config, &error);
    CHECK(geometry.has_value());
    CHECK(geometry->full_attention_layers == 16);
    CHECK(geometry->gdn_layers == 48);
    // The numbers design 11 records for this model; a change to either means
    // the document or the model reader is wrong, and both are worth knowing.
    CHECK(geometry->bytes_per_token == 128 * 1024);
    CHECK(geometry->mtp_bytes_per_token == 8 * 1024);
    CHECK(geometry->gdn_state_bytes / (1024 * 1024) == 151);
}
}  // namespace

int main() {
    try {
        const auto geometry = kv_geometry(tiny_config(), nullptr);
        CHECK(geometry.has_value());
        check_tiny_geometry(*geometry);
        check_block_arithmetic(*geometry);
        check_refusals();
        check_real_model();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "kv geometry tests passed\n";
    return 0;
}