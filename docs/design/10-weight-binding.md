# 10 — weight binding：GGUF tensor → block 权重

## Context

Qwen3.8-27B 的 GGUF 有 866 个 tensor、65 个 block（64 个主层 + 1 个 MTP 层）：
48 个 GDN block、16 个 full-attention block。矩阵权重是 quantized（Q4_0 / Q4_1 /
Q5_K / Q6_K / Q8_0），norm 与小向量是 F32。

现有 block 函数（`full_attention_block` / `swiglu_mlp_block` / `gdn_block`）消费
`const float*`、row-major `[out, in]` 的权重，block 内矩阵仍走 f32；`kernel::linear`
已有 typed overload（quantized weight view），目前只有 lm_head 使用。
如果把整个模型 dequantize 成 f32，27B 约 108 GB，H800 80GB 与 consumer 24GB 都放不下。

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

struct BlockWeights {          // 一个 block 的 f32 storage
    bool full_attention;
    // common + full-attention + GDN 各自的 f32 storage
    FullAttentionWeights attention_view() const;
    SwiGluWeights mlp_view() const;
    GdnWeights gdn_view() const;
};

std::optional<BlockTensors> resolve_block(const loader::GgufModel& model,
                                          const Config& config, std::uint32_t layer,
                                          std::string* error = nullptr);
std::optional<BlockWeights> materialize_block(const loader::GgufModel& model,
                                              const loader::MappedFile& file,
                                              const BlockTensors& tensors,
                                              std::string* error = nullptr);
std::optional<BlockWeights> bind_block(...);  // resolve + materialize
bool is_full_attention_layer(const Config& config, std::uint32_t layer);
```

拆成 plan + materialize 的原因：`resolve_block` 不做任何分配，可以低成本遍历全部主层，
校验真实 checkpoint 的 name/shape/type 表；`materialize_block` 才是 1.7 GB 的 f32
correctness path。未来 block 矩阵的 quantized linear 落地时复用同一份 plan，不需要重写
校验逻辑。

### 2. 一次只物化一个 block

`bind_block` 只解析并 dequantize **一个** block 的权重，返回拥有 f32 storage 的
`BlockWeights`。27B 单层 f32 峰值约 1.5–1.7 GB（FFN 三个矩阵占大头），H800 80GB 与
consumer 24GB 都能容纳。不做 full-model f32 materialization。

`resolve_block` 单独可用：只解析 name/shape/type，不读 payload，因此测试可以遍历全部
64 个主层，而不需要物化 108 GB。

实测（Q4_0 27B，H800 机器，mmap）：连续绑定 layer 0（GDN）与 layer 3（full attention）
共 2.04 s，峰值 RSS 1.95 GB（含 mmap 页）。

block 函数之后按 layer 流式调用：bind → forward → 释放 → 下一个 layer；具体组装见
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

不静默跳过、不做 shape broadcast。

### 6. model-level tensors

`token_embd.weight` 与 `output.weight` 保持 mmap 上的 quantized view，不整体 dequantize；
`output_norm.weight` 物化为 f32。forward 只持有 `{data, type}` 的 `TensorView`，
embedding 逐行读取，lm_head 用 typed `kernel::linear` 逐 block dequantize 并累加。
`resolve_model` 额外校验这两张矩阵每行 `ne[0]` 能被 quant block 整除。lm_head 的
quantized view 决定记录见 [13](13-lm-head-quantized.md)。

## Tradeoffs

- CPU decode 每个 token 都会重新 dequantize 每个 block：带宽与算力都浪费，速度会很慢。
  这是 correctness path，不是最终 performance path。
- 单 block f32 峰值 ~1.7 GB；若未来做 multi-block prefetch，需要显式 budget。
- F32 norm/小向量也复制进 `BlockWeights`，每 block 多约 100 KB；换取 binding 结果自包含、
  不依赖 mmap 生命周期。不改成 mmap view。
- `std::vector::resize` 会先零填再被 dequantize 覆盖；每 block 约 40–80 ms。当前 retention
  在 ~1 s/bind 中占比可接受，等 block cache 落地时一起处理。
- binding 在 `models/`，因此每加一个模型都要写自己的 name/shape 表；这是 I5 的预期成本。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| full-model f32 materialization | 27B 约 108 GB，目标硬件放不下 |
| 先做 quantized weight view + kernel 内 dequant | block 矩阵范围大于 binding；lm_head 已单独接入（见 13） |
| 缓存所有 dequantized block | 108 GB，等于 full-model f32 |
| binding 放进 `loader/` | loader 只懂 GGUF 格式，不懂 model 的 tensor 语义 |
| block 内部硬编码 tensor name | block 应保持 name-agnostic，只消费权重指针 |

## OPEN

- dequantized block 的 cache 策略（LRU / per-layer prefetch / 不缓存）等性能测量后再定。
- block 内矩阵的 quantized weight view 何时接入；lm_head 已完成（见 13）。
- MTP 层的绑定方式：独立 `bind_mtp`，还是给 `bind_block` 加 MTP 分支。
- 真实权重验证是否在 self-hosted GPU job 常规执行（`INSTINCT_TEST_MODEL` 指向缓存模型）？
