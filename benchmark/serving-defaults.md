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
- 引擎：`6401091`。Instinct 基线构建 = f16 KV + CroqTile + FA3，启动时 pre-pin host pool。
  FA3 开启时 `TINY_PREFILL_SPLIT` 不生效。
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
| SGLang 调优：`sglang-budget34-mamba065-quiet-01` | 2.993 | 1.695 | 17.85 | 0.134 | 12.63 | 0.325 | 1438 | 4.90 |

每行单次运行。server sha256 前缀：基线 `76e4dfdf`，FA3 关 `44d1c276`，全开 `bc53efbe`。
`l1-nofa3-01` 的前约 8 分钟与 variant 编译（`nice -n 19`）以及另一张卡上的回放并行；SGLang
是同日早些时候单独跑的。

读法：

- FA3 是必须的：关掉后 mean +16%，TTFT p50 +87%，goodput −26%。
- 全开比基线差（mean +5%，TTFT p50 +43%，goodput −7%），不整体切默认，按组消融。

## `lanes=4`

| run | 结果 |
|---|---|
| 基线：`l4-base-01` | **失败**：请求返回 `prefill failed`。paged pool 71168 tokens，没有 KV admission |

默认配置在 24 GiB 上跑不完这个并发 workload。（这一轮后来还遇到外来进程，但请求失败在前。）
