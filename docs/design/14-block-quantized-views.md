# 14 — block 矩阵的 quantized view 与 batched linear

## Context

[10](10-weight-binding.md) 早先决定 `BlockWeights` 拥有一个 block 的 f32 权重，binding 结果
自包含、不依赖 mmap 生命周期；单层 f32 峰值约 1.7 GB，其中 FFN gate/up/down 约 1.07 GB。
每次 forward 都要把 64 层重新 dequantize 成 f32。

[08](08-kernel-module.md) 的 typed `linear` 已经能在不物化 f32 矩阵的情况下逐 block
dequantize。FFN 是 64 层共享的最大一块，因此先把它转成 mapping 上的 `MatrixView`。

> 2026-10-26：本文的「attention/GDN 暂留 f32」已被
> [15](15-attention-gdn-quantized-views.md) 反转；FFN view 与 batched linear 的决定仍有效。

## Decision

### 1. FFN view

`SwiGluWeights.gate/up/down` 改为 `MatrixView {const void* data; int32_t type}`；
`BlockWeights` 只拥有 attention/GDN 矩阵与 norm 的 f32 storage（15 之后 attention/GDN
也改为 view）。FFN 矩阵在 `bind_block_into` 中只做 `tensor_data` 绑定，不 dequantize。
`MappedFile` 必须比 `Model` / `BlockWeights` 活得久。

### 2. batched typed linear

`kernel::linear` 增加 seq 维：x `[seq, in]`、y `[seq, out]`。quantized 形式每个 weight
block dequantize 一次，复用到最多 8 个 sequence rows；四个 partial-sum lane 跨 block
继续累加，因此每个 output 的加法顺序与 single-row 形式相同，bitwise 一致。seq=1 仍走
single-row GEMV。C ABI 同样带 seq（见 08 §2）。

`swiglu_mlp_block` 对 gate/up/down 各调用一次 batched linear，不再在 token 循环内调用。

### 3. 校验与 lifetime

loader 在 parse 期保证 `ne[0] % quant_block == 0`；binding 不再重复 row alignment 校验。
kernel 仍在调用点防御性检查 in_dim 对齐。FFN view 是 non-owning；`bind_block` 的返回值
只在 `MappedFile` 存活期间有效。

## Tradeoffs

- Q4_0 27B：FFN views + batched linear 在 seq=1 与 seq=4 都约快 9%，峰值 RSS 少约
  1.1 GB，logits 与 f32 materialization 路径 bitwise 相同；完整数字见
  [11](11-prefill-forward.md) §5。
- 逐 token typed linear 的中间版本在 seq=4 退化到 70.8 s；batched 是必需项。
- FFN activation buffer 随 seq 增长（gate/up 是 `[seq, ffn]`）；长 prompt 需要分块，
  否则峰值会上升。
- attention/GDN 在本增量中仍物化为 f32：单 kind 约 0.5 GB，复用对象约 0.9 GB；
  已由 [15](15-attention-gdn-quantized-views.md) 反转为 quantized view。
- `MatrixView` 目前在 qwen38 model 目录；多模型时可能需要提升为共享 header。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 保持 f32 materialization | 每次 forward 复制约 68 GB 量级的 f32 block，RSS 多约 1.1 GB |
| 只把 FFN 改成 view、逐 token 调 typed linear | seq=4 实测 70.8 s；dequant 量随 seq 线性增长 |
| 一次性把 attention/GDN 也改成 view | 需要同样的 batched 路径；先验证 FFN，分步降低风险 |
| 缓存所有 dequantized block | 108 GB，等于 full-model f32 |
| 把 `MatrixView` 放进 `kernel/` | kernel ABI 已消费 `{data, type}`，但 model-specific weight structs 仍属于 models；多模型时再评估共享 header |

## OPEN

- none（本文已 superseded；live 问题见 [15](15-attention-gdn-quantized-views.md) 与
  [10](10-weight-binding.md)）。
