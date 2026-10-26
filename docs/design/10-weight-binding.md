# 10 — weight binding：GGUF tensor → block 权重

## Context

Qwen3.8-27B 的 GGUF 有 866 个 tensor、65 个 block（64 个主层 + 1 个 MTP 层）：
48 个 GDN block、16 个 full-attention block。矩阵权重是 quantized（Q4_0 / Q4_1 /
Q5_K / Q6_K / Q8_0），norm 与小向量是 F32。

现有 block 函数消费 row-major `[out, in]` 权重：`swiglu_mlp_block` 使用
`MatrixView {data, type}`，FFN 的 gate/up/down 保持 GGUF mapping 上的 quantized view；
`full_attention_block` / `gdn_block` 仍消费 binding 物化的 `const float*`。
`kernel::linear` 的 typed overload 由 FFN 与 lm_head 使用。如果把整个模型 dequantize
成 f32，27B 约 108 GB，H800 80GB 与 consumer 24GB 都放不下。

因此需要一个 binding 层：把 GGUF 的 tensor name 解析成 block 需要的权重，校验 shape/type，
并控制 f32 物化的粒度。

## Decision

### 1. 接口与位置

`inference/models/qwen3.8-27b/weights.{h,cpp}`。binding 依赖 model 的 tensor 命名，属于
model-specific 代码，放在 `models/`；dequantize 本身复用 `kernel::dequantize`，不违反 I11。

```cpp
struct BlockTensors {          // name/shape/type plan; no payload, no allocation
    bool full_attention;
    // 每个 role 一个 const GgufTensor*；仅解析 metadata
};

struct BlockWeights {          // small f32 storage + FFN matrix views
    bool full_attention;
    // FFN gate/up/down are non-owning MatrixViews into the mapping.
    // attention/GDN matrices and norms are owned f32 storage.
    FullAttentionWeights attention_view() const;
    SwiGluWeights mlp_view() const;
    GdnWeights gdn_view() const;
};

std::optional<BlockTensors> resolve_block(const loader::GgufModel& model,
                                          const Config& config, std::uint32_t layer,
                                          std::string* error = nullptr);
bool bind_block_into(const loader::GgufModel& model, const loader::MappedFile& file,
                     const BlockTensors& tensors, BlockWeights* out,
                     std::string* error = nullptr);
std::optional<BlockWeights> bind_block(...);  // resolve + bind into fresh storage
bool is_full_attention_layer(const Config& config, std::uint32_t layer);
```

拆成 plan + bind 的原因：`resolve_block` 不做任何分配，可以低成本遍历全部主层，
校验真实 checkpoint 的 name/shape/type 表；`bind_block_into` 只物化 attention/GDN 的
f32 矩阵与小向量，FFN 三个矩阵直接绑定成 mapping view。未来 attention/GDN 也转
quantized view 时复用同一份 plan，不需要重写校验逻辑。

### 2. 一次只处理一个 block

`bind_block` 只解析 **一个** block 的权重：FFN gate/up/down 绑定为 `MatrixView`，
attention/GDN 矩阵与 norm 物化为 f32。27B 单 kind 的 f32 峰值约 0.5 GB（FFN 的
~1.07 GB f32 不再常驻）；复用的 `BlockWeights` 同时保留 attention 与 GDN 两套，
约 0.9 GB（见 [11](11-prefill-forward.md) §5）。不做 full-model f32 materialization。

`resolve_block` 单独可用：只解析 name/shape/type，不读 payload，因此测试可以遍历全部
64 个主层，而不需要物化 108 GB。

FFN view 的决定与实测见 [14](14-block-quantized-views.md)。

> 2026-10-26：早先「BlockWeights 自包含、不依赖 mmap 生命周期」的 tradeoff 已部分反转：
> FFN 矩阵现在是 non-owning views，`MappedFile` 必须比 `BlockWeights` / `Model` 活得久。

block 函数之后按 layer 流式调用：bind → forward → 下一个 layer；具体组装见
[11](11-prefill-forward.md)。

### 3. 主层与 MTP

`block_count` 包含 MTP 层（`nextn_predict_layers`）。MVP 的 binding 只覆盖主层：

```text
layer < block_count - nextn_predict_layers
```

layer 64（MTP）暂不绑定；MTP 的 `nextn.*` tensor 与普通 block 不同，后续单独处理。

full-attention 判定：`(layer + 1) % full_attention_interval == 0`。真实 27B 为 interval=4，
即 layer 3/7/.../63 是 full attention，其余是 GDN。

### 4. Tensor name 映射

GGUF 的 `ne[0]` 是连续输入维；矩阵按 row-major `[out, in]` 存储并 dequantize。
name 映射固定如下（`blk.N.` 前缀省略）：

| BlockWeights | full attention | GDN |
|---|---|---|
| `attn_norm` | `attn_norm.weight` | `attn_norm.weight` |
| `post_attention_norm` | `post_attention_norm.weight` | `post_attention_norm.weight` |
| `gate` / `up` / `down` | `ffn_gate/up/down.weight` | 同左 |
| `wq` / `wk` / `wv` / `wo` | `attn_q/k/v/output.weight` | — |
| `q_norm` / `k_norm` | `attn_q_norm/k_norm.weight` | — |
| `wqkv` | — | `attn_qkv.weight` |
| `z` | — | `attn_gate.weight` |
| `conv1d` | — | `ssm_conv1d.weight` |
| `beta` / `alpha` | — | `ssm_beta.weight` / `ssm_alpha.weight` |
| `dt_bias` / `a` | — | `ssm_dt.bias` / `ssm_a` |
| `ssm_norm` / `ssm_out` | — | `ssm_norm.weight` / `ssm_out.weight` |

注意 `attn_gate.weight` 是 GDN 的 z projection，不是 attention gate；full attention 的
gate 已经和 Q 拼在 `attn_q.weight` 的 per-head `[q | gate]` 布局里。

### 5. 校验与错误

每个 tensor 必须存在、rank/shape 精确匹配 config 推导出的维度，且类型能被
`kernel::dequantize` 处理。失败返回 `nullopt`，`error` 带 tensor name 与原因：

- missing tensor
- wrong rank / shape
- unsupported quant type
- layer out of range
- MTP layer not supported

不静默跳过、不做 shape broadcast。`loader` 在 parse 期已经拒绝
`ne[0] % quant_block != 0` 的 tensor，因此 binding 不重复做 row alignment 校验；
`kernel::linear` 仍在调用点防御性检查 in_dim 对齐。

### 6. model-level tensors

`token_embd.weight` 与 `output.weight` 保持 mmap 上的 quantized view，不整体 dequantize；
`output_norm.weight` 物化为 f32。forward 只持有 `{data, type}` 的 `MatrixView`，
embedding 逐行读取，lm_head 用 typed `kernel::linear` 逐 block dequantize 并累加。
lm_head 的 quantized view 决定记录见 [13](13-lm-head-quantized.md)。

## Tradeoffs

- 每次 forward 都要把 attention/GDN 矩阵物化成 f32，并对 FFN 逐 block dequantize；
  这是 correctness path，不是最终 performance path。
- 单 kind 的 attention/GDN f32 峰值约 0.5 GB；复用的 `BlockWeights` 同时保留两套，
  约 0.9 GB。若未来做 multi-block prefetch，需要显式 budget。
- FFN 的 `MatrixView` 是 non-owning：`MappedFile` 必须比 `BlockWeights` / `Model` 活得久。
- norm/小向量仍复制进 `BlockWeights`，每 block 多约 100 KB；换取这些小张量不依赖 mmap
  生命周期。
- `std::vector::resize` 会先零填再被 dequantize 覆盖；FFN 已不再复制，剩余 attention/GDN
  仍有这项成本。等 block cache 落地时一起处理。
- binding 在 `models/`，因此每加一个模型都要写自己的 name/shape 表；这是 I5 的预期成本。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| full-model f32 materialization | 27B 约 108 GB，目标硬件放不下 |
| FFN 逐 token 调 typed linear | seq=4 明显退化；改为 batched typed linear（见 14） |
| 一次性把所有 block 矩阵转 view | FFN 先落地并验证；attention/GDN 需要同样的 batched 路径，分步做（见 14） |
| 缓存所有 dequantized block | 108 GB，等于 full-model f32 |
| binding 放进 `loader/` | loader 只懂 GGUF 格式，不懂 model 的 tensor 语义 |
| block 内部硬编码 tensor name | block 应保持 name-agnostic，只消费 f32 指针或 `MatrixView` |

## OPEN

- dequantized block 的 cache 策略（LRU / per-layer prefetch / 不缓存）等性能测量后再定。
- MTP 层的绑定方式：独立 `bind_mtp`，还是给 `bind_block` 加 MTP 分支。
- 真实权重验证是否在 self-hosted GPU job 常规执行（`INSTINCT_TEST_MODEL` 指向缓存模型）？
- attention/GDN view 与 batched linear 的后续项见 [14](14-block-quantized-views.md) OPEN。
