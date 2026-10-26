# 17 — CPU parallel linear

## Context

[15](15-attention-gdn-quantized-views.md) 之后所有 block 矩阵都是 quantized view，但 CPU
reference 仍然单线程：27B Q4_0 的 seq=1 forward 约 23.3 s，seq=4 约 45.3 s。耗时几乎
全部在 `linear` 的 per-block dequantize + dot；H800 host 有 256 个 logical CPU，空闲。

## Decision

### 1. kernel-internal thread pool

`inference/src/kernel/cpu/thread_pool.{h,cpp}` 提供进程级固定 worker pool：

- 总 runnable 线程数 = `min(hardware_concurrency(), 128)`；main thread 参与一个
  partition，worker 数 = 总数 - 1。
- `parallel_for(count, context, fn)` 把 `[0, count)` 切成连续区间，
  `fn(context, begin, end)`；调用线程与 workers 各执行一段，返回前等待全部完成。
  用函数指针 + context，不引入 per-call heap allocation。
- 嵌套调用退化为调用线程串行，避免 deadlock；同一进程内第二个并发 caller 也走这条
  串行 fallback（当前没有多 Session 调度）。
- 线程创建失败时保留已启动的 workers；0/1 个 total threads 时所有算子串行。
- 使用 C++ `std::thread` + CMake `Threads::Threads`（pthread），不引入第三方库。
- pool 在第一次达到阈值的 `linear` 时 lazy 构造；这是 backend 的一次性分配，不在
  operator 的每次调用里。

### 2. linear row parallelism

`linear` 的 f32、quantized、single-row 与 batched 形式都按 output row 并行；每个 row
仍使用原有的四路 partial sum 与 per-block dequantize 顺序，所以并行与串行结果
**bitwise 相同**。work 按 `out_dim * in_dim * seq` 计算，只有 `>= 2^18` MACs 才启用；
tiny tests 与小矩阵保持串行。attention、RMSNorm、conv1d、GDN step 仍串行。

## Tradeoffs

Q4_0 27B（单进程，绝对数字维护在 [11](11-prefill-forward.md) §5）：seq=1 与 seq=4
都比串行路径快约 20x / 27x，logits bitwise 不变；peak RSS 与 RssAnon 不变。

总线程数实测（seq=4，默认 cap）：

| total threads | wall | sys |
|---|---|---|
| 128（默认） | ~1.7 s | ~6.8 s |

把 cap 临时提高到 256 workers（257 total）时 wall 1.60 s、sys 34 s；因此保留
128 total。128 是 measured heuristic，不保证等于 physical core；继续增加主要是
SMT/futex 开销与内存带宽竞争。消费级 CPU 上 speedup 会明显小于 20x。

- pool 是进程级全局状态。同一进程内并发 forward 会在 pool 上回退为串行（第二个
  caller 执行 `fn(0, count)`）；多个 process 各自建 pool 才会 oversubscribe。
  scheduler 落地时需要 per-process 配置或 admission policy。
- attention/RMSNorm/conv1d/GDN step 仍串行；长 context 下 attention 会重新成为瓶颈。
- fork/join 与 memory bandwidth 让 speedup 非线性；矩阵小于阈值时串行更快。
- pool 在进程内只创建一次；barrier 与 wakeup 的系统开销已计入上表。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| OpenMP parallel for | 依赖 libgomp runtime，且线程数/亲和性控制不如自己的 pool 明确 |
| 每次 `linear` 创建 `std::thread` | 每 forward 数百次创建/join，开销大 |
| 在 model/block 层并行投影 | 需要跨层线程管理；kernel 内 row 并行更通用，lm_head 也受益 |
| 现在上 CUDA backend | 需要权重常驻/allocator/stream 设计，是后续独立 epic；先榨干 CPU reference |
| 改变 dot 的 reduction order 做 SIMD | 会破坏与 f32 reference 的 bitwise 契约；另立快路径需要 tolerance 政策 |

## OPEN

- worker 数/affinity 的运行时配置，以及同一进程内多 Session 的 admission policy。
- attention、RMSNorm、conv1d、`gdn_step` 是否也做 row/head 并行。
- CPU SIMD 快路径与 bitwise reference 的双路径政策。
- CUDA backend 与权重常驻设计归 [08](08-kernel-module.md) OPEN。
