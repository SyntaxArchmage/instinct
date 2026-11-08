# 15 — attention/GDN 矩阵的 quantized view

## Context

[14](14-block-quantized-views.md) 先把 FFN gate/up/down 转成 mapping view，
attention/GDN 矩阵暂时保留 f32；每次 forward 仍要物化这两类矩阵（单 kind 约 0.5 GB，
复用对象约 0.9 GB）。batched typed `linear` 已在 14 落地，attention/GDN 的投影可以做
同样的 per-block 复用。

本文取代 14 中「attention/GDN 暂留 f32」的部分；14 的 FFN view 与 batched typed
linear 决定仍然有效。

## Decision

- `FullAttentionWeights.wq/wk/wv/wo`、`GdnWeights.wqkv/z/beta/alpha/ssm_out` 改为
  `MatrixView`；norm、`conv1d`、`dt_bias`、`a`、`ssm_norm` 仍是 f32。
- 两个 block 的投影改成对 `[seq, in]` 一次 batched typed `linear`；per-head Q/K
  norm、RoPE、conv ring、`gdn_step` 仍逐 token。K/V 直接写进 cache 的
  `[past, past+seq)`。
- `bind_block_into` 对所有 block 矩阵只绑定 `tensor_data` view；`BlockWeights` 只剩
  小向量 f32，RssAnon 峰值从约 0.9 GB 降到约 66 MiB。
- 累加顺序与之前逐 token 路径一致，真实 27B logits bitwise 不变。

## Tradeoffs

- Q4_0 27B：seq=1 24.4→23.3 s，seq=4 47.7→45.3 s，peak RSS 15.8/15.6→14.9/14.8 GB；
  完整数字维护在 [11](11-prefill-forward.md) §5。
- 投影 activation buffer 现在按 seq 分配（qg / qkv_proj / gated 等）；长 prompt 需要
  workspace 或分块。这与 14 的 FFN 情况相同。
- 所有 block matrix 都是 non-owning views：`MappedFile` 必须比 `Model` /
  `BlockWeights` 活得久。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 保持 attention/GDN f32 materialization | 每 forward 多约 0.9 GB 复制，RssAnon 高 |
| 逐 token typed linear | seq>1 会重复 dequantize；14 已证明 prefill 退化 |
| 一次性改写成 fused block kernel | 先沿用 batched linear + 现有逐 token 控制流，风险低 |

## OPEN

- 所有 block 投影的 long-prompt activation buffer / workspace 分块（当前 buffer 按
  `seq` 分配）。
- block matrix view lifetime：是否由 Model-owned plan 持有 `bind_block` 结果，避免悬空。
- batched linear 的 tile 大小（当前 8）的统一调优；FFN/attention/GDN 共用同一条路径。
  out_dim 窄时（GDN `ssm_alpha`/`ssm_beta` 48 行）`<8,4>` 只剩 2 个 block，tile
  policy 需要按 block 预算选 Rows；根因与修法见 [08](08-kernel-module.md) §10
  的 F32 narrow-out。
- block cache / prefetch 策略见 [10](10-weight-binding.md) OPEN。
