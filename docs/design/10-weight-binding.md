# 10 — weight binding：GGUF tensor → block 权重

## Context

Qwen3.8-27B 的 GGUF 有 866 个 tensor、65 个 block（64 个主层 + 1 个 MTP 层）：
48 个 GDN block、16 个 full-attention block。矩阵权重是 quantized（Q4_0 / Q4_1 /
Q5_K / Q6_K / Q8_0），norm 与小向量是 F32。

现有 block 函数都消费 row-major `[out, in]` 的 `MatrixView {data, type}`；FFN、
attention 与 GDN 的矩阵权重保持 GGUF mapping 上的 quantized view，只有 norm 与小向量
物化为 f32。`kernel::linear` 的 typed overload 由 block 矩阵与 lm_head 使用。如果把
整个模型 dequantize 成 f32，27B 约 108 GB，H800 80GB 与 consumer 24GB 都放不下。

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

struct BlockWeights {          // small f32 storage + block matrix views
    bool full_attention;
    // All block matrices are non-owning MatrixViews into the mapping.
    // Norms and small vectors are owned f32 storage.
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
校验真实 checkpoint 的 name/shape/type 表；`bind_block_into` 只把 block 矩阵绑定成
mapping view，并物化 norm 与小向量。未来新增 block 矩阵时复用同一份 plan，不需要重写
校验逻辑。

### 2. 一次只处理一个 block

`bind_block` 只解析 **一个** block 的权重：所有矩阵绑定为 `MatrixView`，norm 与小向量
物化为 f32。27B 的 `BlockWeights` f32 常驻远小于 1 MB；约 100 GB（FFN ~68 GB +
attention/GDN ~32 GB）的 f32 block 矩阵不再存在。不做 full-model f32 materialization。

`resolve_block` 单独可用：只解析 name/shape/type，不读 payload，因此测试可以遍历全部
64 个主层，而不需要物化 108 GB。

FFN view 的决定见 [14](14-block-quantized-views.md)；attention/GDN view 见
[15](15-attention-gdn-quantized-views.md)。

> 2026-10-26：早先「BlockWeights 自包含、不依赖 mmap 生命周期」的 tradeoff 已反转：
> block 矩阵现在是 non-owning views，`MappedFile` 必须比 `BlockWeights` / `Model`
> 活得久。

block 函数之后按 layer 流式调用：bind → forward → 下一个 layer；具体组装见
[11](11-prefill-forward.md)。

### 3. 主层与 MTP

`block_count` 包含 MTP 层（`nextn_predict_layers`）。该 key 按 llama.cpp 的
qwen35 loader 语义是可选的：缺失即 0（Qwen3.5-9B 的 GGUF 没有 MTP head，也不写
这个 key）。主层 binding：

```text
layer < block_count - nextn_predict_layers
```

layer 64（MTP）由独立的 `resolve_mtp` / `bind_mtp` 覆盖，不复用 `resolve_block`
（后者对 MTP 层返回错误）。MTP 块在架构上**始终是 full attention**，不受
`(layer + 1) % full_attention_interval` 规则约束。`MtpWeights` 复用 `BlockWeights`
装 attention + FFN + norms，另加：

- `eh_proj`：`[2*hidden, hidden]` 的 Q8_0 view（真实 checkpoint 唯一的 q8_0 tensor）；
- `enorm` / `hnorm` / `shared_head_norm`：f32 物化，各 `[hidden]`。

token embedding 与 lm_head 走主模型的共享 fallback；reference 的
`nextn.embed_tokens` / `nextn.shared_head_head` override 未解析（真实 checkpoint
没有这些 tensor）。head 前的 norm 固定用 `nextn.shared_head_norm`。binding 要求
`nextn_predict_layers == 1`（与参考实现当前的单 MTP block 支持一致）；MTP 层不进入
主层列表（host `blocks_` / device `layers_`），主层 forward 不变。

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

- 每次 forward 都要逐 block dequantize 所有矩阵；这是 correctness path，不是最终
  performance path。
- `BlockWeights` 的 f32 常驻远小于 1 MB；主要峰值来自 per-sequence activation buffer 与
  KV/GDN state，而不是权重副本。
- 所有 block matrix 的 `MatrixView` 都是 non-owning：`MappedFile` 必须比
  `BlockWeights` / `Model` 活得久。
- norm/小向量仍复制进 `BlockWeights`，每 block 约 100 KB；换取这些小张量不依赖 mmap
  生命周期。
- `std::vector::resize` 的零填只作用于 norm/小向量，成本可忽略。
- binding 在 `models/`，因此每加一个模型都要写自己的 name/shape 表；这是 I5 的预期成本。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| full-model f32 materialization | 27B 约 108 GB，目标硬件放不下 |
| FFN 逐 token 调 typed linear | seq=4 明显退化；改为 batched typed linear（见 14） |
| 缓存所有 dequantized block | 108 GB，等于 full-model f32 |
| binding 放进 `loader/` | loader 只懂 GGUF 格式，不懂 model 的 tensor 语义 |
| block 内部硬编码 tensor name | block 应保持 name-agnostic，只消费 f32 指针或 `MatrixView` |

## OPEN

- dequantized block 的 cache 策略（LRU / per-layer prefetch / 不缓存）等性能测量后再定。
- 真实权重验证是否在 self-hosted GPU job 常规执行（`INSTINCT_TEST_MODEL` 指向缓存模型）？
- batched linear tile / activation buffer / view lifetime 见
  [15](15-attention-gdn-quantized-views.md) OPEN。
