#include "qwen3.8-27b/weights.h"

#include "error.h"

#include "kernel/dequant.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace instinct::models::qwen38 {
namespace {
using Shape = std::initializer_list<std::uint64_t>;
using detail::fail;
using detail::reject;

std::string layer_tensor(std::uint32_t layer, const char* name) {
    return "blk." + std::to_string(layer) + "." + name;
}

std::uint64_t element_count(const loader::GgufTensor& tensor) {
    std::uint64_t elements = 1;
    for (std::uint32_t i = 0; i < tensor.n_dims; ++i) elements *= tensor.ne[i];
    return elements;
}

const loader::GgufTensor* lookup_tensor(const loader::GgufModel& model,
                                        const std::string& name, Shape shape,
                                        std::string* error) {
    const loader::GgufTensor* tensor = model.find_tensor(name);
    if (tensor == nullptr) {
        fail(error, "missing tensor " + name);
        return nullptr;
    }
    if (tensor->n_dims != shape.size()) {
        fail(error, "wrong rank for " + name);
        return nullptr;
    }
    std::size_t i = 0;
    for (const std::uint64_t dim : shape) {
        if (tensor->ne[i] != dim) {
            fail(error, "wrong shape for " + name + ": ne[" + std::to_string(i) +
                            "]=" + std::to_string(tensor->ne[i]) + ", expected " +
                            std::to_string(dim));
            return nullptr;
        }
        ++i;
    }
    const std::size_t block = kernel::dequant_block_size(tensor->type);
    if (block == 0) {
        fail(error, "unsupported quant type for " + name);
        return nullptr;
    }
    if (element_count(*tensor) % block != 0) {
        fail(error, "misaligned quant tensor for " + name);
        return nullptr;
    }
    return tensor;
}

// Typed linear consumes the matrix one row at a time; each row must hold a
// whole number of quant blocks.
bool rows_aligned(const loader::GgufTensor& tensor, std::string* error) {
    const std::size_t block = kernel::dequant_block_size(tensor.type);
    if (block == 0 || tensor.ne[0] % block != 0) {
        return fail(error, "misaligned quant row for " + tensor.name);
    }
    return true;
}

bool materialize_tensor(const loader::GgufModel& model, const loader::MappedFile& file,
                        const loader::GgufTensor* tensor, std::vector<float>* out,
                        std::string* error) {
    if (tensor == nullptr) return fail(error, "unresolved tensor");
    const auto view = loader::tensor_data(model, *tensor, file);
    if (!view) return fail(error, "tensor data out of range: " + tensor->name);
    const std::uint64_t elements = element_count(*tensor);
    out->resize(static_cast<std::size_t>(elements));
    if (!kernel::dequantize(tensor->type, view->data, static_cast<std::size_t>(elements),
                            out->data())) {
        return fail(error, "unsupported quant type for " + tensor->name);
    }
    return true;
}
}  // namespace

bool is_full_attention_layer(const Config& config, std::uint32_t layer) {
    return config.full_attention_interval != 0 &&
           (static_cast<std::uint64_t>(layer) + 1) % config.full_attention_interval == 0;
}

std::uint32_t main_layer_count(const Config& config) {
    return config.nextn_predict_layers <= config.block_count
               ? config.block_count - config.nextn_predict_layers
               : 0;
}

FullAttentionWeights BlockWeights::attention_view() const {
    return {attn_norm.data(), wq.data(), wk.data(), wv.data(), wo.data(), q_norm.data(),
            k_norm.data()};
}

SwiGluWeights BlockWeights::mlp_view() const {
    return {post_attention_norm.data(), gate.data(), up.data(), down.data()};
}

GdnWeights BlockWeights::gdn_view() const {
    return {attn_norm.data(), wqkv.data(), z.data(), conv1d.data(), beta.data(),
            alpha.data(), dt_bias.data(), a.data(), ssm_norm.data(), ssm_out.data()};
}

std::optional<ModelTensors> resolve_model(const loader::GgufModel& model,
                                          const Config& config, std::string* error) {
    if (config.vocab_size == 0) return reject(error, "vocab_size is zero");
    if (config.embedding_length == 0) return reject(error, "embedding_length is zero");

    const std::uint64_t hidden = config.embedding_length;
    const std::uint64_t vocab = config.vocab_size;
    ModelTensors tensors;
    if ((tensors.token_embd = lookup_tensor(model, "token_embd.weight", {hidden, vocab},
                                            error)) == nullptr ||
        (tensors.output_norm = lookup_tensor(model, "output_norm.weight", {hidden}, error)) ==
            nullptr ||
        (tensors.output = lookup_tensor(model, "output.weight", {hidden, vocab}, error)) ==
            nullptr) {
        return std::nullopt;
    }
    if (!rows_aligned(*tensors.token_embd, error) ||
        !rows_aligned(*tensors.output, error)) {
        return std::nullopt;
    }
    return tensors;
}

std::optional<std::vector<float>> materialize_output_norm(
    const loader::GgufModel& model, const loader::MappedFile& file,
    const ModelTensors& tensors, std::string* error) {
    std::vector<float> norm;
    if (!materialize_tensor(model, file, tensors.output_norm, &norm, error)) {
        return std::nullopt;
    }
    return norm;
}

std::optional<BlockTensors> resolve_block(const loader::GgufModel& model,
                                          const Config& config, std::uint32_t layer,
                                          std::string* error) {
    if (config.full_attention_interval == 0) {
        return reject(error, "full_attention_interval is zero");
    }
    if (config.nextn_predict_layers > config.block_count) {
        return reject(error, "nextn_predict_layers exceeds block_count");
    }
    const std::uint32_t main_layers = main_layer_count(config);
    if (layer >= config.block_count) {
        return reject(error, "layer out of range: " + std::to_string(layer));
    }
    if (layer >= main_layers) {
        return reject(error, "MTP layer not supported: " + std::to_string(layer));
    }
    if (config.embedding_length == 0 || config.feed_forward_length == 0 ||
        config.key_length == 0) {
        return reject(error, "zero hidden/ffn/head dimension");
    }

    BlockTensors tensors;
    tensors.full_attention = is_full_attention_layer(config, layer);
    auto bind = [&](const char* name, Shape shape, const loader::GgufTensor** slot) {
        *slot = lookup_tensor(model, layer_tensor(layer, name), shape, error);
        return *slot != nullptr;
    };

    const std::uint64_t hidden = config.embedding_length;
    const std::uint64_t ffn = config.feed_forward_length;
    if (!bind("attn_norm.weight", {hidden}, &tensors.attn_norm) ||
        !bind("post_attention_norm.weight", {hidden}, &tensors.post_attention_norm) ||
        !bind("ffn_gate.weight", {hidden, ffn}, &tensors.ffn_gate) ||
        !bind("ffn_up.weight", {hidden, ffn}, &tensors.ffn_up) ||
        !bind("ffn_down.weight", {ffn, hidden}, &tensors.ffn_down)) {
        return std::nullopt;
    }

    if (tensors.full_attention) {
        if (config.head_count == 0 || config.head_count_kv == 0 ||
            config.head_count % config.head_count_kv != 0) {
            return reject(error, "invalid attention head counts");
        }
        const std::uint64_t head_dim = config.key_length;
        const std::uint64_t q_dim =
            static_cast<std::uint64_t>(config.head_count) * head_dim;
        const std::uint64_t kv_dim =
            static_cast<std::uint64_t>(config.head_count_kv) * head_dim;
        if (!bind("attn_q.weight", {hidden, 2 * q_dim}, &tensors.wq) ||
            !bind("attn_k.weight", {hidden, kv_dim}, &tensors.wk) ||
            !bind("attn_v.weight", {hidden, kv_dim}, &tensors.wv) ||
            !bind("attn_output.weight", {q_dim, hidden}, &tensors.wo) ||
            !bind("attn_q_norm.weight", {head_dim}, &tensors.q_norm) ||
            !bind("attn_k_norm.weight", {head_dim}, &tensors.k_norm)) {
            return std::nullopt;
        }
    } else {
        if (config.ssm_time_step_rank == 0 || config.ssm_group_count == 0 ||
            config.ssm_time_step_rank % config.ssm_group_count != 0 ||
            config.ssm_inner_size == 0 ||
            config.ssm_inner_size % config.ssm_time_step_rank != 0 ||
            config.ssm_conv_kernel == 0 || config.ssm_state_size == 0) {
            return reject(error, "invalid GDN dimensions");
        }
        const std::uint64_t inner = config.ssm_inner_size;
        const std::uint64_t rank = config.ssm_time_step_rank;
        const std::uint64_t conv_kernel = config.ssm_conv_kernel;
        const std::uint64_t conv_channels =
            inner + 2 * static_cast<std::uint64_t>(config.ssm_group_count) *
                        config.ssm_state_size;
        const std::uint64_t head_v_dim = inner / rank;
        if (!bind("attn_qkv.weight", {hidden, conv_channels}, &tensors.wqkv) ||
            !bind("attn_gate.weight", {hidden, inner}, &tensors.z) ||
            !bind("ssm_conv1d.weight", {conv_kernel, conv_channels}, &tensors.conv1d) ||
            !bind("ssm_beta.weight", {hidden, rank}, &tensors.beta) ||
            !bind("ssm_alpha.weight", {hidden, rank}, &tensors.alpha) ||
            !bind("ssm_dt.bias", {rank}, &tensors.dt_bias) ||
            !bind("ssm_a", {rank}, &tensors.a) ||
            !bind("ssm_norm.weight", {head_v_dim}, &tensors.ssm_norm) ||
            !bind("ssm_out.weight", {inner, hidden}, &tensors.ssm_out)) {
            return std::nullopt;
        }
    }
    return tensors;
}

bool materialize_block_into(const loader::GgufModel& model,
                            const loader::MappedFile& file,
                            const BlockTensors& tensors, BlockWeights* out,
                            std::string* error) {
    if (out == nullptr) return fail(error, "null BlockWeights");
    out->full_attention = tensors.full_attention;
    auto load = [&](const loader::GgufTensor* tensor, std::vector<float>* dst) {
        return materialize_tensor(model, file, tensor, dst, error);
    };

    if (!load(tensors.attn_norm, &out->attn_norm) ||
        !load(tensors.post_attention_norm, &out->post_attention_norm) ||
        !load(tensors.ffn_gate, &out->gate) || !load(tensors.ffn_up, &out->up) ||
        !load(tensors.ffn_down, &out->down)) {
        return false;
    }

    if (tensors.full_attention) {
        if (!load(tensors.wq, &out->wq) || !load(tensors.wk, &out->wk) ||
            !load(tensors.wv, &out->wv) || !load(tensors.wo, &out->wo) ||
            !load(tensors.q_norm, &out->q_norm) || !load(tensors.k_norm, &out->k_norm)) {
            return false;
        }
    } else {
        if (!load(tensors.wqkv, &out->wqkv) || !load(tensors.z, &out->z) ||
            !load(tensors.conv1d, &out->conv1d) || !load(tensors.beta, &out->beta) ||
            !load(tensors.alpha, &out->alpha) || !load(tensors.dt_bias, &out->dt_bias) ||
            !load(tensors.a, &out->a) || !load(tensors.ssm_norm, &out->ssm_norm) ||
            !load(tensors.ssm_out, &out->ssm_out)) {
            return false;
        }
    }
    return true;
}

std::optional<BlockWeights> materialize_block(const loader::GgufModel& model,
                                              const loader::MappedFile& file,
                                              const BlockTensors& tensors,
                                              std::string* error) {
    BlockWeights weights;
    if (!materialize_block_into(model, file, tensors, &weights, error)) {
        return std::nullopt;
    }
    return weights;
}

std::optional<BlockWeights> bind_block(const loader::GgufModel& model,
                                       const loader::MappedFile& file,
                                       const Config& config, std::uint32_t layer,
                                       std::string* error) {
    const auto tensors = resolve_block(model, config, layer, error);
    if (!tensors) return std::nullopt;
    return materialize_block(model, file, *tensors, error);
}
}  // namespace instinct::models::qwen38
