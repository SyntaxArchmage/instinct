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
    const std::size_t block = kernel::quant_block_size(tensor->type);
    if (block == 0) {
        fail(error, "unsupported quant type for " + name);
        return nullptr;
    }
    return tensor;
}

std::optional<loader::TensorView> checked_tensor_data(const loader::GgufModel& model,
                                                      const loader::MappedFile& file,
                                                      const loader::GgufTensor* tensor,
                                                      std::string* error) {
    if (tensor == nullptr) {
        fail(error, "unresolved tensor");
        return std::nullopt;
    }
    auto data = loader::tensor_data(model, *tensor, file);
    if (!data) {
        fail(error, "tensor data out of range: " + tensor->name);
        return std::nullopt;
    }
    return data;
}

bool materialize_tensor(const loader::GgufModel& model, const loader::MappedFile& file,
                        const loader::GgufTensor* tensor, std::vector<float>* out,
                        std::string* error) {
    const auto data = checked_tensor_data(model, file, tensor, error);
    if (!data) return false;
    const std::uint64_t elements = element_count(*tensor);
    out->resize(static_cast<std::size_t>(elements));
    if (!kernel::dequantize(tensor->type, data->data, static_cast<std::size_t>(elements),
                            out->data())) {
        return fail(error, "unsupported quant type for " + tensor->name);
    }
    return true;
}

bool bind_layer_tensor(const loader::GgufModel& model, std::uint32_t layer,
                       const char* name, Shape shape, const loader::GgufTensor** slot,
                       std::string* error) {
    *slot = lookup_tensor(model, layer_tensor(layer, name), shape, error);
    return *slot != nullptr;
}

bool bind_matrix_view(const loader::GgufModel& model, const loader::MappedFile& file,
                      const loader::GgufTensor* tensor, MatrixView* view,
                      std::string* error) {
    const auto data = checked_tensor_data(model, file, tensor, error);
    if (!data) return false;
    *view = {data->data, tensor->type};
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
    return {attn_norm.data(), wq, wk, wv, wo, q_norm.data(), k_norm.data()};
}

SwiGluWeights BlockWeights::mlp_view() const {
    return {post_attention_norm.data(), gate, up, down};
}

GdnWeights BlockWeights::gdn_view() const {
    return {attn_norm.data(), wqkv, z, conv1d.data(), beta, alpha, dt_bias.data(),
            a.data(), ssm_norm.data(), ssm_out};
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

namespace {
// Tensors shared by every block kind: the two norms and the SwiGLU matrices.
bool resolve_block_common(const loader::GgufModel& model, const Config& config,
                          std::uint32_t layer, BlockTensors* out, std::string* error) {
    if (config.embedding_length == 0 || config.feed_forward_length == 0 ||
        config.key_length == 0) {
        return fail(error, "zero hidden/ffn/head dimension");
    }
    const std::uint64_t hidden = config.embedding_length;
    const std::uint64_t ffn = config.feed_forward_length;
    return bind_layer_tensor(model, layer, "attn_norm.weight", {hidden},
                             &out->attn_norm, error) &&
           bind_layer_tensor(model, layer, "post_attention_norm.weight", {hidden},
                             &out->post_attention_norm, error) &&
           bind_layer_tensor(model, layer, "ffn_gate.weight", {hidden, ffn},
                             &out->ffn_gate, error) &&
           bind_layer_tensor(model, layer, "ffn_up.weight", {hidden, ffn},
                             &out->ffn_up, error) &&
           bind_layer_tensor(model, layer, "ffn_down.weight", {ffn, hidden},
                             &out->ffn_down, error);
}

// Full-attention tensors, including the common ones. Used by main full-attention
// layers and by the MTP layer, which is always full attention.
bool resolve_attention_block(const loader::GgufModel& model, const Config& config,
                             std::uint32_t layer, BlockTensors* out,
                             std::string* error) {
    if (config.head_count == 0 || config.head_count_kv == 0 ||
        config.head_count % config.head_count_kv != 0) {
        return fail(error, "invalid attention head counts");
    }
    out->full_attention = true;
    if (!resolve_block_common(model, config, layer, out, error)) return false;
    const std::uint64_t hidden = config.embedding_length;
    const std::uint64_t head_dim = config.key_length;
    const std::uint64_t q_dim = static_cast<std::uint64_t>(config.head_count) * head_dim;
    const std::uint64_t kv_dim =
        static_cast<std::uint64_t>(config.head_count_kv) * head_dim;
    return bind_layer_tensor(model, layer, "attn_q.weight", {hidden, 2 * q_dim},
                             &out->wq, error) &&
           bind_layer_tensor(model, layer, "attn_k.weight", {hidden, kv_dim},
                             &out->wk, error) &&
           bind_layer_tensor(model, layer, "attn_v.weight", {hidden, kv_dim},
                             &out->wv, error) &&
           bind_layer_tensor(model, layer, "attn_output.weight", {q_dim, hidden},
                             &out->wo, error) &&
           bind_layer_tensor(model, layer, "attn_q_norm.weight", {head_dim},
                             &out->q_norm, error) &&
           bind_layer_tensor(model, layer, "attn_k_norm.weight", {head_dim},
                             &out->k_norm, error);
}
}  // namespace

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

    BlockTensors tensors;
    if (is_full_attention_layer(config, layer)) {
        if (!resolve_attention_block(model, config, layer, &tensors, error)) {
            return std::nullopt;
        }
        return tensors;
    }

    if (!resolve_block_common(model, config, layer, &tensors, error)) {
        return std::nullopt;
    }
    if (config.ssm_time_step_rank == 0 || config.ssm_group_count == 0 ||
        config.ssm_time_step_rank % config.ssm_group_count != 0 ||
        config.ssm_inner_size == 0 ||
        config.ssm_inner_size % config.ssm_time_step_rank != 0 ||
        config.ssm_conv_kernel == 0 || config.ssm_state_size == 0) {
        return reject(error, "invalid GDN dimensions");
    }
    const std::uint64_t hidden = config.embedding_length;
    const std::uint64_t inner = config.ssm_inner_size;
    const std::uint64_t rank = config.ssm_time_step_rank;
    const std::uint64_t conv_kernel = config.ssm_conv_kernel;
    const std::uint64_t conv_channels =
        inner + 2 * static_cast<std::uint64_t>(config.ssm_group_count) *
                    config.ssm_state_size;
    const std::uint64_t head_v_dim = inner / rank;
    if (!bind_layer_tensor(model, layer, "attn_qkv.weight", {hidden, conv_channels},
                           &tensors.wqkv, error) ||
        !bind_layer_tensor(model, layer, "attn_gate.weight", {hidden, inner},
                           &tensors.z, error) ||
        !bind_layer_tensor(model, layer, "ssm_conv1d.weight",
                           {conv_kernel, conv_channels}, &tensors.conv1d, error) ||
        !bind_layer_tensor(model, layer, "ssm_beta.weight", {hidden, rank},
                           &tensors.beta, error) ||
        !bind_layer_tensor(model, layer, "ssm_alpha.weight", {hidden, rank},
                           &tensors.alpha, error) ||
        !bind_layer_tensor(model, layer, "ssm_dt.bias", {rank}, &tensors.dt_bias,
                           error) ||
        !bind_layer_tensor(model, layer, "ssm_a", {rank}, &tensors.a, error) ||
        !bind_layer_tensor(model, layer, "ssm_norm.weight", {head_v_dim},
                           &tensors.ssm_norm, error) ||
        !bind_layer_tensor(model, layer, "ssm_out.weight", {inner, hidden},
                           &tensors.ssm_out, error)) {
        return std::nullopt;
    }
    return tensors;
}

std::optional<MtpTensors> resolve_mtp(const loader::GgufModel& model,
                                      const Config& config, std::string* error) {
    if (config.nextn_predict_layers != 1) {
        return reject(error, "nextn_predict_layers must be 1");
    }
    const std::uint32_t layer = main_layer_count(config);
    if (layer == 0) return reject(error, "no MTP layer");
    MtpTensors tensors;
    if (!resolve_attention_block(model, config, layer, &tensors.block, error)) {
        return std::nullopt;
    }
    const std::uint64_t hidden = config.embedding_length;
    if (!bind_layer_tensor(model, layer, "nextn.eh_proj.weight",
                           {2 * hidden, hidden}, &tensors.eh_proj, error) ||
        !bind_layer_tensor(model, layer, "nextn.enorm.weight", {hidden},
                           &tensors.enorm, error) ||
        !bind_layer_tensor(model, layer, "nextn.hnorm.weight", {hidden},
                           &tensors.hnorm, error) ||
        !bind_layer_tensor(model, layer, "nextn.shared_head_norm.weight", {hidden},
                           &tensors.shared_head_norm, error)) {
        return std::nullopt;
    }
    return tensors;
}

bool bind_block_into(const loader::GgufModel& model, const loader::MappedFile& file,
                     const BlockTensors& tensors, BlockWeights* out,
                     std::string* error) {
    if (out == nullptr) return fail(error, "null BlockWeights");
    out->full_attention = tensors.full_attention;
    if (!materialize_tensor(model, file, tensors.attn_norm, &out->attn_norm, error) ||
        !materialize_tensor(model, file, tensors.post_attention_norm,
                            &out->post_attention_norm, error) ||
        !bind_matrix_view(model, file, tensors.ffn_gate, &out->gate, error) ||
        !bind_matrix_view(model, file, tensors.ffn_up, &out->up, error) ||
        !bind_matrix_view(model, file, tensors.ffn_down, &out->down, error)) {
        return false;
    }

    if (tensors.full_attention) {
        if (!bind_matrix_view(model, file, tensors.wq, &out->wq, error) ||
            !bind_matrix_view(model, file, tensors.wk, &out->wk, error) ||
            !bind_matrix_view(model, file, tensors.wv, &out->wv, error) ||
            !bind_matrix_view(model, file, tensors.wo, &out->wo, error) ||
            !materialize_tensor(model, file, tensors.q_norm, &out->q_norm, error) ||
            !materialize_tensor(model, file, tensors.k_norm, &out->k_norm, error)) {
            return false;
        }
        out->wqkv = {};
        out->z = {};
        out->beta = {};
        out->alpha = {};
        out->ssm_out = {};
    } else {
        if (!bind_matrix_view(model, file, tensors.wqkv, &out->wqkv, error) ||
            !bind_matrix_view(model, file, tensors.z, &out->z, error) ||
            !materialize_tensor(model, file, tensors.conv1d, &out->conv1d, error) ||
            !bind_matrix_view(model, file, tensors.beta, &out->beta, error) ||
            !bind_matrix_view(model, file, tensors.alpha, &out->alpha, error) ||
            !materialize_tensor(model, file, tensors.dt_bias, &out->dt_bias, error) ||
            !materialize_tensor(model, file, tensors.a, &out->a, error) ||
            !materialize_tensor(model, file, tensors.ssm_norm, &out->ssm_norm, error) ||
            !bind_matrix_view(model, file, tensors.ssm_out, &out->ssm_out, error)) {
            return false;
        }
        out->wq = {};
        out->wk = {};
        out->wv = {};
        out->wo = {};
    }
    return true;
}

std::optional<BlockWeights> bind_block(const loader::GgufModel& model,
                                       const loader::MappedFile& file,
                                       const Config& config, std::uint32_t layer,
                                       std::string* error) {
    const auto tensors = resolve_block(model, config, layer, error);
    if (!tensors) return std::nullopt;
    BlockWeights weights;
    if (!bind_block_into(model, file, *tensors, &weights, error)) {
        return std::nullopt;
    }
    return weights;
}

bool bind_mtp_into(const loader::GgufModel& model, const loader::MappedFile& file,
                   const MtpTensors& tensors, MtpWeights* out, std::string* error) {
    if (out == nullptr) return fail(error, "null MtpWeights");
    if (!bind_block_into(model, file, tensors.block, &out->block, error)) return false;
    if (!bind_matrix_view(model, file, tensors.eh_proj, &out->eh_proj, error)) {
        return false;
    }
    return materialize_tensor(model, file, tensors.enorm, &out->enorm, error) &&
           materialize_tensor(model, file, tensors.hnorm, &out->hnorm, error) &&
           materialize_tensor(model, file, tensors.shared_head_norm,
                              &out->shared_head_norm, error);
}

std::optional<MtpWeights> bind_mtp(const loader::GgufModel& model,
                                   const loader::MappedFile& file,
                                   const Config& config, std::string* error) {
    const auto tensors = resolve_mtp(model, config, error);
    if (!tensors) return std::nullopt;
    MtpWeights weights;
    if (!bind_mtp_into(model, file, *tensors, &weights, error)) {
        return std::nullopt;
    }
    return weights;
}
}  // namespace instinct::models::qwen38
