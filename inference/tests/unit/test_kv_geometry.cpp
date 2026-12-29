#include "qwen3.8-27b/kv_geometry.h"

#include "qwen38_fixture.h"

#include "loader/gguf.h"
#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/full_attention.h"
#include "qwen3.8-27b/gdn.h"
#include "qwen3.8-27b/weights.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using instinct::models::qwen38::attention_geometry;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::gdn_state_shape;
using instinct::models::qwen38::kv_budget;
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
    // One full-attention main layer and one MTP layer in this fixture, so both
    // totals equal one layer's row; ask the attention module for it rather than
    // restating the arithmetic here.
    const auto attention = attention_geometry(tiny_config(), nullptr);
    CHECK(attention.has_value());
    CHECK(geometry.bytes_per_token == attention->kv_bytes_per_token);
    CHECK(geometry.mtp_bytes_per_token == attention->kv_bytes_per_token);

    // The GDN total must be the shape gdn_block allocates, so ask the GDN
    // module rather than restating its formula here.
    const auto shape = gdn_state_shape(tiny_config(), nullptr);
    CHECK(shape.has_value());
    const std::size_t gdn_layer =
        (shape->window_values + shape->recurrent_values) * sizeof(float);
    CHECK(geometry.gdn_state_bytes == 3 * gdn_layer);
}

// The budget sets aside the sequence cap's unpaged state first, then buys whole
// blocks with what is left; a budget below that floor is refused, not started.
void check_budget_split(const KvGeometry& geometry) {
    const std::int64_t per_block =
        static_cast<std::int64_t>(geometry.bytes_per_token) * 16;
    const std::int64_t budget = 10 * 1024 * 1024;
    const std::int64_t fixed = static_cast<std::int64_t>(geometry.gdn_state_bytes);

    // 4 sequences: their GDN state comes out first, the rest is the pool.
    const auto split = kv_budget(geometry, budget, 16, 4);
    CHECK(split.has_value());
    CHECK(split->pool_bytes == budget - 4 * fixed);
    CHECK(split->blocks * per_block <= split->pool_bytes);

    // The MTP cache a drafting sequence holds comes out too, so the pool shrinks.
    const auto drafting = kv_budget(geometry, budget, 16, 4, 2);
    CHECK(drafting.has_value());
    CHECK(drafting->pool_bytes ==
          budget - 4 * (fixed + 2 * static_cast<std::int64_t>(geometry.mtp_bytes_per_token)));
    CHECK(drafting->blocks < split->blocks);

    // A budget that cannot cover the sequence cap's fixed state plus one block
    // is refused: the caller must not start a server that cannot admit.
    CHECK(!kv_budget(geometry, 4 * fixed, 16, 4).has_value());
    CHECK(!kv_budget(geometry, 4 * fixed + per_block - 1, 16, 4).has_value());
    CHECK(kv_budget(geometry, 4 * fixed + per_block, 16, 4).has_value());
    CHECK(!kv_budget(geometry, budget, 16, 0).has_value());
    CHECK(!kv_budget(geometry, budget, 0, 4).has_value());
    CHECK(!kv_budget(geometry, -1, 16, 4).has_value());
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

    // The attention row refuses a V of a different width, because the kernel
    // reads K and V with one head width.
    Config mismatched = tiny_config();
    mismatched.value_length = mismatched.key_length + 1;
    CHECK(!attention_geometry(mismatched, &error).has_value());
    CHECK(error.find("value_length") != std::string::npos);
    CHECK(!kv_geometry(mismatched, &error).has_value());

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
    // Both the 27B (64 layers, 48 GDN) and the 9B (32 layers, 24 GDN) share
    // the interval-4 layer split, so the counts must match the config.
    const std::uint32_t main_layers =
        instinct::models::qwen38::main_layer_count(*config);
    CHECK(geometry->full_attention_layers ==
          main_layers / config->full_attention_interval);
    CHECK(geometry->gdn_layers ==
          main_layers - geometry->full_attention_layers);
    if (main_layers == 64) {
        // The numbers design 11 records for the 27B; a change to either means
        // the document or the model reader is wrong, and both are worth knowing.
        CHECK(geometry->bytes_per_token == 128 * 1024);
        CHECK(geometry->mtp_bytes_per_token == 8 * 1024);
        CHECK(geometry->gdn_state_bytes / (1024 * 1024) == 151);
    }

    // Fitting this model on an 80 GiB card: 8 sequences' fixed state comes out
    // first, the rest is the pool. 128K tokens of KV fits for either model.
    const std::int64_t budget = 80ll * 1024 * 1024 * 1024;
    const auto split = kv_budget(*geometry, budget, 16, 8);
    CHECK(split.has_value());
    CHECK(split->blocks * 16 >= 128 * 1024);
}
}  // namespace

int main() {
    try {
        const auto geometry = kv_geometry(tiny_config(), nullptr);
        CHECK(geometry.has_value());
        check_tiny_geometry(*geometry);
        check_budget_split(*geometry);
        check_refusals();
        check_real_model();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "kv geometry tests passed\n";
    return 0;
}