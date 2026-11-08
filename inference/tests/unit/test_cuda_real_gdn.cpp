#include "qwen3.8-27b/cuda/gdn.h"

#include "cuda_fixture.h"
#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/gdn.h"
#include "qwen3.8-27b/weights.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
bool copy_gdn_state(const instinct::models::qwen38::cuda::DeviceGdnState& source,
                    instinct::models::qwen38::cuda::DeviceGdnState* destination) {
    return destination->window.copy_from(source.window) &&
           destination->recurrent.copy_from(source.recurrent);
}

void compare_rows(const char* name, const instinct::test::DeviceBuffer& batch,
                  const instinct::test::DeviceBuffer& row0,
                  const instinct::test::DeviceBuffer& row1, int elements) {
    std::vector<float> got(static_cast<std::size_t>(elements) * 2);
    std::vector<float> want(static_cast<std::size_t>(elements) * 2);
    CHECK(batch.download(got.data(), got.size() * sizeof(float)));
    CHECK(row0.download(want.data(), static_cast<std::size_t>(elements) *
                                         sizeof(float)));
    CHECK(row1.download(want.data() + elements,
                        static_cast<std::size_t>(elements) * sizeof(float)));
    double max_abs = 0.0;
    std::size_t first = got.size();
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (diff > 0.0 && first == got.size()) first = i;
        max_abs = std::max(max_abs, diff);
    }
    std::printf("%s batch-vs-single: %s max_abs=%.9g first=%zu\n", name,
                first == got.size() ? "bitwise" : "DIFF", max_abs, first);
}

// The full-model GDN batch drift was not in the linear shapes (those are
// bitwise). Compare the block composition itself: batch project/core/out on
// two clones vs two per-sequence gdn_block calls, then the projections alone.
double compare_buffers(const char* name, const instinct::test::DeviceBuffer& batch,
                       const instinct::test::DeviceBuffer& reference,
                       std::size_t elements) {
    std::vector<float> got(elements);
    std::vector<float> want(elements);
    CHECK(batch.download(got.data(), got.size() * sizeof(float)));
    CHECK(reference.download(want.data(), want.size() * sizeof(float)));
    double max_abs = 0.0;
    std::size_t first = got.size();
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (diff > 0.0 && first == got.size()) first = i;
        max_abs = std::max(max_abs, diff);
    }
    std::printf("%s batch-vs-single: %s max_abs=%.9g first=%zu\n", name,
                first == got.size() ? "bitwise" : "DIFF", max_abs, first);
    return max_abs;
}

void check_batch_composition(const instinct::models::qwen38::Config& config,
                             const instinct::models::qwen38::cuda::DeviceGdnWeights& weights) {
    const auto shape = instinct::models::qwen38::gdn_state_shape(config);
    CHECK(shape.has_value());
    const int hidden = shape->hidden;
    const int conv = shape->conv_channels;
    const int inner = shape->d_inner;
    const int heads = shape->n_v_heads;
    const int past = 2;
    const std::vector<float> prefill = instinct::test::pattern(
        static_cast<std::size_t>(past) * hidden, 5, 7, 13);
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_out;
    CHECK(device_x.allocate(prefill.size() * sizeof(float)));
    CHECK(device_out.allocate(prefill.size() * sizeof(float)));
    CHECK(device_x.upload(prefill.data(), prefill.size() * sizeof(float)));
    using instinct::models::qwen38::cuda::DeviceGdnState;
    using instinct::models::qwen38::cuda::DeviceGdnWorkspace;
    DeviceGdnState base0;
    DeviceGdnState base1;
    DeviceGdnWorkspace base_ws0;
    DeviceGdnWorkspace base_ws1;
    CHECK(instinct::models::qwen38::cuda::gdn_block(
              config, weights, static_cast<const float*>(device_x.data()), past, 0,
              &base0, &base_ws0, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(instinct::models::qwen38::cuda::gdn_block(
              config, weights, static_cast<const float*>(device_x.data()), past, 0,
              &base1, &base_ws1, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);

    const std::vector<float> x = instinct::test::pattern(
        static_cast<std::size_t>(2) * hidden, 9, 4, 17);
    instinct::test::DeviceBuffer device_xb;
    CHECK(device_xb.allocate(x.size() * sizeof(float)));
    CHECK(device_xb.upload(x.data(), x.size() * sizeof(float)));
    const float* xb = static_cast<const float*>(device_xb.data());
    const float* x0 = xb;
    const float* x1 = xb + hidden;

    // Per-sequence reference.
    DeviceGdnState ref0;
    DeviceGdnState ref1;
    CHECK(copy_gdn_state(base0, &ref0));
    CHECK(copy_gdn_state(base1, &ref1));
    DeviceGdnWorkspace ref_ws0;
    DeviceGdnWorkspace ref_ws1;
    instinct::test::DeviceBuffer device_ref;
    CHECK(device_ref.allocate(x.size() * sizeof(float)));
    float* ref = static_cast<float*>(device_ref.data());
    CHECK(instinct::models::qwen38::cuda::gdn_block(config, weights, x0, 1, past,
                                                    &ref0, &ref_ws0, ref) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(instinct::models::qwen38::cuda::gdn_block(config, weights, x1, 1, past,
                                                    &ref1, &ref_ws1,
                                                    ref + hidden) ==
          instinct::kernel::cuda::Status::Ok);

    // Batched projections, per-sequence core, batched output.
    DeviceGdnWorkspace batch_ws;
    CHECK(instinct::models::qwen38::cuda::gdn_project(config, weights, xb, 2,
                                                      &batch_ws) ==
          instinct::kernel::cuda::Status::Ok);
    DeviceGdnWorkspace p0;
    DeviceGdnWorkspace p1;
    CHECK(instinct::models::qwen38::cuda::gdn_project(config, weights, x0, 1,
                                                      &p0) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(instinct::models::qwen38::cuda::gdn_project(config, weights, x1, 1,
                                                      &p1) ==
          instinct::kernel::cuda::Status::Ok);
    compare_rows("gdn qkv", batch_ws.qkv, p0.qkv, p1.qkv, conv);
    compare_rows("gdn gated", batch_ws.gated, p0.gated, p1.gated, inner);
    compare_rows("gdn beta", batch_ws.beta, p0.beta, p1.beta, heads);
    compare_rows("gdn alpha", batch_ws.alpha, p0.alpha, p1.alpha, heads);

    DeviceGdnState batch0;
    DeviceGdnState batch1;
    CHECK(copy_gdn_state(base0, &batch0));
    CHECK(copy_gdn_state(base1, &batch1));
    DeviceGdnWorkspace core_ws0;
    DeviceGdnWorkspace core_ws1;
    instinct::test::DeviceBuffer device_o;
    CHECK(device_o.allocate(static_cast<std::size_t>(2) * inner * sizeof(float)));
    float* o_batch = static_cast<float*>(device_o.data());
    const float* qkv = static_cast<const float*>(batch_ws.qkv.data());
    const float* gated = static_cast<const float*>(batch_ws.gated.data());
    const float* beta = static_cast<const float*>(batch_ws.beta.data());
    const float* alpha = static_cast<const float*>(batch_ws.alpha.data());
    CHECK(instinct::models::qwen38::cuda::gdn_core(
              config, weights, qkv, gated, beta, alpha, 1, past, &batch0,
              &core_ws0, o_batch) == instinct::kernel::cuda::Status::Ok);
    CHECK(instinct::models::qwen38::cuda::gdn_core(
              config, weights, qkv + conv, gated + inner, beta + heads,
              alpha + heads, 1, past, &batch1, &core_ws1, o_batch + inner) ==
          instinct::kernel::cuda::Status::Ok);
    instinct::test::DeviceBuffer device_batch_out;
    CHECK(device_batch_out.allocate(x.size() * sizeof(float)));
    float* batch_out = static_cast<float*>(device_batch_out.data());
    CHECK(instinct::models::qwen38::cuda::gdn_out(
              config, weights, o_batch, 1, x0, batch_out) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(instinct::models::qwen38::cuda::gdn_out(
              config, weights, o_batch + inner, 1, x1, batch_out + hidden) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(compare_buffers("gdn block out", device_batch_out, device_ref,
                          x.size()) == 0.0);

    // Batched output projection from the same o values: the gate for batching
    // ssm_out/wo in decode_batch.
    instinct::test::DeviceBuffer device_batch_out_all;
    CHECK(device_batch_out_all.allocate(x.size() * sizeof(float)));
    CHECK(instinct::models::qwen38::cuda::gdn_out(
              config, weights, o_batch, 2, xb,
              static_cast<float*>(device_batch_out_all.data())) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(compare_buffers("gdn block out batch", device_batch_out_all, device_ref,
                          x.size()) == 0.0);
}
void check_real_gdn() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    instinct::loader::GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path),
                                                   &gguf_error);
    if (!gguf) throw std::runtime_error("parse_gguf: " + gguf_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};

    std::string error;
    const auto config = instinct::models::qwen38::parse_config(*gguf, &error);
    if (!config) throw std::runtime_error("parse_config: " + error);
    const auto block = instinct::models::qwen38::bind_block(*gguf, file, *config, 0,
                                                            &error);
    if (!block) throw std::runtime_error("bind_block: " + error);
    if (block->full_attention) throw std::runtime_error("layer 0 is not GDN");

    const auto host = block->gdn_view();
    const int hidden = static_cast<int>(config->embedding_length);
    const int seq = 2;
    const std::vector<float> x = instinct::test::pattern(
        static_cast<std::size_t>(seq) * hidden, 5, 7, 13);
    instinct::models::qwen38::GdnState host_state;
    std::vector<float> expected(x.size());
    instinct::models::qwen38::gdn_block(*config, host, x.data(), seq, 0, host_state,
                                        expected.data());

    auto weights = instinct::models::qwen38::cuda::upload_gdn_weights(*config, host,
                                                                     &error);
    if (!weights) throw std::runtime_error("upload_gdn_weights: " + error);
    instinct::models::qwen38::cuda::DeviceGdnState state;
    instinct::models::qwen38::cuda::DeviceGdnWorkspace workspace;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = x.size() * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(instinct::models::qwen38::cuda::gdn_block(
              *config, *weights, static_cast<const float*>(device_x.data()), seq, 0,
              &state, &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(x.size());
    CHECK(device_out.download(actual.data(), bytes));
    std::printf("real CUDA GDN blk.0: seq=%d hidden=%d\n", seq, hidden);
    // Q4_0 tail/decode activations are quantized for dp4a; measured 0.048 absolute
    // and 0.04 relative here (the f32 CPU reference sees raw activations).
    instinct::test::expect_close(actual, expected, "cuda real GDN", 0.1, 0.1);

    const std::vector<float> x2 =
        instinct::test::pattern(static_cast<std::size_t>(hidden), 7, 3, 11);
    std::vector<float> expected2(x2.size());
    instinct::models::qwen38::gdn_block(*config, host, x2.data(), 1, seq, host_state,
                                        expected2.data());
    CHECK(device_x.upload(x2.data(), x2.size() * sizeof(float)));
    CHECK(instinct::models::qwen38::cuda::gdn_block(
              *config, *weights, static_cast<const float*>(device_x.data()), 1, seq,
              &state, &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual2(x2.size());
    CHECK(device_out.download(actual2.data(), x2.size() * sizeof(float)));
    instinct::test::expect_close(actual2, expected2, "cuda real GDN append", 0.1,
                                 0.1);
    check_batch_composition(*config, *weights);
}
}  // namespace

int main() {
    if (std::getenv("INSTINCT_TEST_MODEL") == nullptr) {
        std::printf("real CUDA GDN skipped (set INSTINCT_TEST_MODEL)\n");
        return 77;
    }
    return instinct::test::run_cuda_test("CUDA real GDN", check_real_gdn);
}
