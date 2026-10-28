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
- 每次 forward 重新读取约 1.04 GB quantized head（Q6_K），而不是 5.1 GB f32；用算力
  换常驻内存。
- 只对最后一个 token 计算 logits，因此 head 成本不随 prompt 长度增长。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| load 时物化 f32 并常驻（11 的原决定） | 5.1 GB 常驻 + load 时 5.1 GB dequant；decode 每次仍要读 5.1 GB |
| 第一次需要 logits 时 lazy materialize | 首次 forward 变慢，峰值仍多 5.1 GB；没有解决常驻 |
| 每个 output row 先 dequantize 到 caller row scratch | caller 多 20 KB workspace，L1 不够用，per-row dispatch 也更多；per-block 累加更快且 API 更小 |
| ggml quantized vec_dot（CPU） | CPU 是 exact-f32 oracle，改变 reduction order 的 SIMD 快路径被 [17](17-parallel-linear.md) 的 bitwise 契约挡住；本轮未测量 |
| Q6_K weight repack 到 212-byte block（exact-f32 lane-8 解包） | 实现并实测：ql/qh span 变为 4-byte 对齐，每个 256-block 每 lane 只读 4 条 32-bit weight load + 2 条 float4 activation；decode 64.85 → 64.8 t/s、128-token prefill 0.344 s 不变，real-model parity 不变。f32 head 不是 load-instruction bound；int8-activation dp4a 的 microbench（padded stride + 32-bit load + decode launch bound）曾到 1.037 → 0.581 ms，但那只适用于量化 activation 的 kernel（其 numerics 已否决），不能外推到 exact-f32。保留 GGUF 210-byte 布局，代码未保留 |
| CUDA int8-activation dp4a（Q6_K，所有 token 数） | 实测过：6-bit weight 减 32 后当 signed int8，per-16-element int8 scale，weight word 因 210-byte stride 只能用两条 16-bit load。decode 64.9 → 65.8 t/s（+1.4%，3 × 32-step 中位），低于 benchmark README 记录的 4.1% run-to-run drift；real-model decode `max_abs` 0.089 → 0.143（仍在旧 0.15 gate 内）、MTP 0.167 → 0.181（超出旧 atol，需要重设 MTP assertion）。greedy top-1 parity 仍通过。成本/收益不划算：main-path dp4a 用同样的 activation 量化换到 prefill +10%、decode +16%，head 只有 +1.4%；且 final projection 直接进 sampler，temperature>0 的分布变化没有 parity gate。保留 exact-f32 activation；代码未保留 |

## OPEN

- tied embedding 的支持方式。
