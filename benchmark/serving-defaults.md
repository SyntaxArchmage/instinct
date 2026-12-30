# Serving 默认值：真实 trajectory 回放

开关默认值的实测依据。决策记录在 [docs/design/29](../docs/design/29-serving-build-defaults.md)。

## 口径

- Workload：本人 agent trajectory 回放，16 sessions × 30 requests = 480，`--scale 4`，
  `--window 131072`，共享静态前缀，interleave，closed loop。`lanes` 是并发 session 数，
  也是 server 的 `--max-concurrency`。
- 模型：Qwen3.8-27B Q4_0 GGUF；SGLang 用同一模型的 INT4-kv16 checkpoint。
- 硬件：H800，`vram_cap.py --limit-mib 24564`（只模拟容量）。
- KV：`paged-host`，device 1048576 / host 262144 scaled tokens（上限，实际 pool 受显存限制），
  reserve 3584 MiB，12 cache entries。
- 引擎：`6401091`。Instinct 基线构建 = f16 KV + CroqTile + FA3，`INSTINCT_KV_ADMISSION=OFF`，
  启动时 pre-pin host pool。FA3 开启时 `TINY_PREFILL_SPLIT` 不生效。
- 不做输出数值对比；每次检查 480 请求全部完成、请求形状一致、卡上没有其它进程。
- 脚本和原始数据（不入库）：
  `/home/albert/workspace/instinct-paper-private/diag/sglang-gap-persistent/pinned-pool-validation/`，
  `cell_replay.py`（单次回放）、`cell_queue.py`（队列）、`cell_jobs.jsonl`（每组的开关）、
  `binaries/`（冻结的 server）、`<run>/{settings,metrics,replay}.json`。

## `lanes=1`

| run | mean s | p50 s | p99 s | TTFT p50 s | TPOT p50 ms | goodput 1s/50ms req/s | wall s | 重算 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 基线：`merged-6401091-default-03` | 2.904 | 1.674 | 17.07 | 0.164 | 11.85 | 0.326 | 1395 | 3.91 |
| FA3 关：`l1-nofa3-01` | 3.365 | 2.085 | 18.43 | 0.306 | 12.19 | 0.240 | 1617 | 3.91 |
| 13 个开关全开：`merged-6401091-all-01` | 3.043 | 1.815 | 17.16 | 0.235 | 11.77 | 0.302 | 1462 | 3.91 |
| 只开 admission：`l1-admission-01` | 2.921 | 1.691 | 17.06 | 0.171 | 11.88 | 0.323 | 1404 | 3.91 |
| SGLang 调优：`sglang-budget34-mamba065-quiet-01` | 2.993 | 1.695 | 17.85 | 0.134 | 12.63 | 0.325 | 1438 | 4.90 |

每行单次运行。server sha256 前缀：基线 `76e4dfdf`，FA3 关 `44d1c276`，全开 `bc53efbe`。
`l1-nofa3-01` 的前约 8 分钟与 variant 编译（`nice -n 19`）以及另一张卡上的回放并行；SGLang
是同日早些时候单独跑的。

读法：

- FA3 是必须的：关掉后 mean +16%，TTFT p50 +87%，goodput −26%。
- 全开比基线差（mean +5%，TTFT p50 +43%，goodput −7%），不整体切默认，按组消融。

## `lanes=4`

| run | mean s | p50 s | p99 s | TTFT p50 s | TPOT p50 ms | goodput 1s/50ms req/s | wall s | 重算 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 基线：`l4-base-01` | 失败 | | | | | | | |
| 只开 admission：`l4-admission-01` | 5.905 | 3.866 | 33.81 | 0.451 | 18.51 | 0.344 | 895 | 7.39 |
| 13 个开关全开：`l4-all-02` | 6.235 | 4.109 | 31.31 | 0.471 | 19.89 | 0.312 | 942 | 7.28 |
| admission + dedup 三项：`l4-dedup-01` | 5.665 | 3.727 | 29.64 | 0.474 | 18.58 | 0.351 | 855 | 6.36 |
| admission + residency 组 + shared/prefix：`l4-shared-02` | 6.163 | 3.984 | 33.53 | 0.412 | 19.30 | 0.323 | 918 | 8.13 |
| SGLang（串行最优配置）：`l4-sglang-01` | 11.926 | 9.842 | 53.51 | 7.381 | 12.64 | 0.000 | 1437 | 4.92 |

`l4-base-01` 的请求返回 `prefill failed`：paged pool 71168 tokens，没有 KV admission（这一轮
后来还遇到外来进程，但请求失败在前）。admission 下 `capacity_waits=127`，480 请求全部完成，
wall 895 s 对串行基线 1395 s（−36%），单请求延迟和 TPOT 变大。串行下开 admission
`capacity_waits=0`，mean +0.6%、TTFT p50 0.171 对 0.164 s，单次运行看不出退化。默认值的决定见
[docs/design/29](../docs/design/29-serving-build-defaults.md)。
复测 `l4-admission-r2-01`：wall 880 s，mean 5.806 s。

全开相对只开 admission：wall +5%，goodput −9%，mean +6%，p99 −7%，单次运行。这个回放取本人
trajectory 时排除了 subagent 记录，`dedup_waits` 只有 3 次，不足以评价 dedup 类开关。

`l4-sglang-01` 沿用串行下调出的配置（`--mamba-full-memory-ratio 0.65`，harness 传
`--max-running-requests 2`）。实际 `max_running_requests=1`（原因见下节），4 路请求排队串行。开发者决定按此配置对比，不为 SGLang 做并发调优；
引用该行时要写明这一点。

## 为什么同样 24 GiB 下能并发 4

SGLang 取自 `l4-sglang-01` 启动日志，Instinct 取自 `l4-admission-01` 与 `kv_geometry.cpp`。
两边 KV 都是 16-bit、recurrent state 都是 f32。

| 显存项（约，GiB） | SGLang | Instinct |
|---|---:|---:|
| 权重 | 17.65 | 15.0（GGUF 文件大小） |
| 每个在跑请求的 recurrent state | 5 slot × 0.16 = 0.8 | 1 份 × 0.15 |
| 4 路请求的 state | 需 3.2 / 实分 1.3（8 slot） | 0.6 |
| KV pool | 2.2（36718 tokens） | 4.3（71168 tokens） |

- SGLang 每请求 5 个 slot = 基础 3 + overlap schedule 的 tracking 2
  （`kv_cache_configurator.py::_calculate_mamba_ratio`）。4 路要 20 slot，比现在多约 1.9 GiB，
  KV 只剩约 0.3 GiB，装不下一条 32K 请求。
- 我们的 executor 串行执行，每个在跑请求一份 state；缓存条目的 state（最多 12 份）在
  3.5 GiB reserve 里。
- KV 从一个共享 block pool 认领，每请求预留 `min(context, prompt + max_new_tokens)` 加一个
  COW block（[cache-retention M10](cache-retention.md)），放不下时排队。
- 权重差距来自 Q4_0 GGUF 与 INT4 checkpoint 的格式不同，不是调度机制。
- 边界条件：SGLang 若用 `--mamba-ssm-dtype bfloat16`，state 约减半，日志提示这样可提高并发；
  未测。
