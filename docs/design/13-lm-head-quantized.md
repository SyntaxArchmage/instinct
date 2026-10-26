# 13 — quantized lm_head

## Context

[11](11-prefill-forward.md) 早先决定把 `output.weight` 在 load 时 materialize 成 f32
`[vocab, hidden]`，以简化最后的 logits 计算。Qwen3.8-27B 的 head 是
`[248320, 5120]`，f32 约 5.1 GB；它常驻 RSS，并且 load 阶段要完整 dequantize 一次。

[08](08-kernel-module.md) 的 typed `linear` 落地后，kernel 可以在不物化 f32 矩阵的前提下
逐 block dequantize 并累加，lm_head 不再需要 f32 副本。

## Decision

`output.weight` 保持 mmap 上的 quantized view；`Model` 只保存 `{data, type}`
（`MatrixView`）。最后一个 token 的 final norm 之后，调用 typed `kernel::linear`：

- 按 quant block dequantize 到栈上 ≤256 floats 的 buffer；
- 立即累加进与 f32 `linear` 相同的四路 partial sum；
- 不分配、不保留 f32 行或矩阵，typed `linear` 没有 caller scratch 参数（CPU backend
  首次触发并行时会初始化一次 thread pool，见 [17](17-parallel-linear.md)）。

`resolve_model` 在 load 期校验 `output.weight` 的类型与 shape；每行 `ne[0]` 的 quant
block 对齐由 loader parse 期保证，因此 forward 不会因为 head 配置失败。tied embedding
（缺 `output.weight`）仍不支持。

## Tradeoffs

- 节省 5.1 GB 常驻 RSS 与 load 时的一次性 dequantize；lm_head-only 阶段的 4-token
  logits dump 从 f32 head 的历史 ~55.4 s 降到 ~52 s，主要来自这部分。FFN 与
  attention/GDN views 之后进一步到 ~45.3 s；CPU 并行后 ~1.7 s，见
  [17](17-parallel-linear.md) 与 [11](11-prefill-forward.md) §5。
- head matmul 本身变慢（串行对照）：Q4_0 `[248320, 5120]` warm 测量 0.95 s/forward，
  而常驻 f32 为 0.43 s/forward；并行后的 head 成本见
  [17](17-parallel-linear.md) 与 [11](11-prefill-forward.md) §5。
- 每次 forward 重新读取约 700 MB quantized head，而不是 5.1 GB f32；用算力换常驻内存。
- 只对最后一个 token 计算 logits，因此 head 成本不随 prompt 长度增长。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| load 时物化 f32 并常驻（11 的原决定） | 5.1 GB 常驻 + load 时 5.1 GB dequant；decode 每次仍要读 5.1 GB |
| 第一次需要 logits 时 lazy materialize | 首次 forward 变慢，峰值仍多 5.1 GB；没有解决常驻 |
| 每个 output row 先 dequantize 到 caller row scratch | caller 多 20 KB workspace，L1 不够用，per-row dispatch 也更多；per-block 累加更快且 API 更小 |
| ggml quantized vec_dot / CUDA dp4a | 量化 activation，不满足 reference 的 exact-f32-activation 语义；可作为后续 performance path |

## OPEN

- 长 generation 时是否值得 lazy f32 head 或 blockwise quantized vec_dot（需 warm 重复测量）。
- tied embedding 的支持方式。
