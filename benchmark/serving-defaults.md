# Serving 默认值：真实 trajectory 回放

开关默认值的实测依据。决策记录在 [docs/design/29](../docs/design/29-serving-build-defaults.md)。

## 口径

- Workload：本人 agent trajectory 回放，16 sessions × 30 requests = 480，`--scale 4`，
  `--window 131072`，共享静态前缀，interleave，closed loop。`lanes` 是并发 session 数，
  也是 Instinct server 的 `--max-concurrency`，不保证其它引擎同时执行这么多请求。
- 模型：Qwen3.8-27B Q4_0 GGUF；SGLang 和 vLLM 用同一份 RedHatAI INT4-kv16 checkpoint。
- 硬件：H800，`vram_cap.py --limit-mib 24564`（只模拟容量）。
- KV：`paged-host`，device 1048576 / host 262144 scaled tokens（上限，实际 pool 受显存限制），
  reserve 3584 MiB，12 cache entries。
- 最初基线：`6401091`。Instinct 基线构建 = f16 KV + CroqTile + FA3，`INSTINCT_KV_ADMISSION=OFF`，
  启动时 pre-pin host pool。FA3 开启时 `TINY_PREFILL_SPLIT` 不生效。
- `mx-*`、`pr-*`、`cmp-*` 用 `a3b7768` 工作区的不同冻结版本，admission 开；以各次的
  `server_sha256` 区分，不以文件名 `current` 判断默认值。wall 为首请求发出到末请求完成，
  不含 server startup；goodput 要求 TTFT ≤ 1 s 且 TPOT ≤ 50 ms。
- 不做输出数值对比；每次检查 480 请求全部完成、请求形状一致、卡上没有其它进程。
- 脚本和原始数据（不入库）：
  `/home/albert/workspace/instinct-paper-private/diag/sglang-gap-persistent/pinned-pool-validation/`，
  `cell_replay.py`（单次回放）、`cell_queue.py`（队列）、`cell_jobs.jsonl`（每组的开关）、
  `binaries/`（冻结的 server）、`<run>/{settings,metrics,replay}.json`。本机复算汇总见
  `benchmark/results/serving-defaults-20261230.json`（gitignored，23 组；同名 `.py` 可复算），包含每组指标、配置、
  source / binary / replay hash、GPU 监视样本数和 Instinct counters。历史 vLLM 行没有本轮监视记录。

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

## 合批 prefill/decode（`lanes=4`，admission 开）

设计见 [docs/design/31](../docs/design/31-mixed-prefill-decode.md)。同一 binary `598da821`，只改
配置；每组单次。

| run | 配置 | wall s | mean s | TTFT p50 s | TPOT p90 ms | 停顿 p99 s |
|---|---|---:|---:|---:|---:|---:|
| `mx-base-01` | 默认 `prefill_chunk=128` | 886 | 5.851 | 0.447 | 32.7 | 1.49 |
| `mx-chunk-01` | `prefill_chunk=124` | 924 | 6.214 | 0.521 | 37.7 | 1.93 |
| `mx-mixed-01` | 124 + `mixed_prefill` | 896 | 5.989 | 0.490 | 33.7 | 1.64 |

`mx-base` 不传 override，实际使用 `kDefaultPrefillChunk=128`，并非整条 prompt 一次执行。
固定为 124 时，3594 个 mixed step 使 wall 减少 3.1%；但比默认 128 多用 1.1%（同配置复测
波动约 2%），TTFT p50 和 stall p99 也更高。保留 128、`mixed_prefill=false`。

## Predictive residency（`lanes=1`，请求前插入 0.5 s 间隙）

设计见 [docs/design/30](../docs/design/30-predictive-residency.md)。间隙不计入延迟；每组单次。

| run | 配置 | TTFT p50 ms | p90 ms | p99 s | mean s | 降级累计 s | 零拷贝降级 | 重算 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pr-off-01` | 关 | 166 | 694 | 1.79 | 2.880 | 25.6 | 0 | 3.91 |
| `pr-preclean-01` | 32K 窗口，不挤停放条目 | 144 | 653 | 1.82 | 2.854 | 12.4 | 369 | 3.91 |
| `pr-preclean-wide-01` | 131072 窗口，不挤停放条目 | 141 | 676 | 2.16 | 2.867 | 12.2 | 378 | 3.91 |
| `pr-preclean-prefetch-01` | 32K + `idle_prefetch` | 137 | 672 | 1.83 | 2.849 | 13.9 | 522 | 3.91 |
| `pr-preclean2-01` | 32K 窗口，按降级规则提前腾空间 | 124 | 641 | 2.36 | 2.848 | 3.7 | 1140/1433 | 4.11 |

前四行是 `98f1649d`，最后一行是 `5c603de9`。`pr-preclean2` 把 22.34 s 的备份移到空闲期，
不是省掉了这些拷贝。相对关，TTFT p50 降 25%，mean 只降 1.1%，TTFT p99 升 32%，重算增加
0.20 个百分点。`host_offload` 默认 `preclean_tokens=32768`，关注 tail 可设 0。
`idle_prefetch` 预取 145 次命中 0 次，保持关。回放按固定顺序轮转，不代表真实到达顺序。

### 不插入间隙（`lanes=1`）

| run | 配置 | wall s | mean s | TTFT p50 / p90 / p99 ms | goodput req/s | 重算 % |
|---|---|---:|---:|---:|---:|---:|
| `l1-admission-01` | 旧版，关 | 1404 | 2.921 | 171 / 707 / 2181 | 0.323 | 3.91 |
| `pr-nogap-01` | `5c603de9`，32K，提前腾空间 | 1395 | 2.903 | 158 / 710 / 2195 | 0.326 | 4.11 |

closed loop 也有请求间的短暂空闲：572 次备份耗时 10.28 s，571/1434 次降级省去现场拷贝，
降级累计 14.46 s。两行不是同一 binary 的配对实验，wall 仅差 0.6%，不据此认定吞吐提升。

## 三引擎对照（2026-12-30 至 31）

同一组 480 个 `(trace, req, len, out)`，共 7,512,176 prompt tokens、103,980 output tokens。
按原始 records 重算，wall 不含启动。每行单次，吞吐倍数 = 对方 wall / Instinct wall。
这是限显存、固定到达方式下的系统对照，不是同一量化格式、同一并发上限的 kernel 对照。

### 保留快路径

下表是已有 serving 配置，不是各框架的出厂默认参数。SGLang 只开 decode graph，vLLM 开
`FULL_AND_PIECEWISE`。Instinct 使用 admission，保留 PDL；这两行早于 pre-clean 默认值变更。

| lanes | run | wall s | output tok/s | mean s | latency p99 s | TTFT p50 s | TPOT p50 ms | goodput req/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Instinct `l1-admission-01` | 1403.66 | 74.08 | 2.921 | 17.06 | 0.171 | 11.88 | 0.323 |
| 1 | SGLang `sglang-budget34-mamba065-quiet-01` | 1438.20 | 72.30 | 2.993 | 17.85 | 0.134 | 12.63 | 0.325 |
| 1 | vLLM `vllm-int4-rep1` | 1759.66 | 59.09 | 3.663 | 22.35 | 0.159 | 16.06 | 0.272 |
| 4 | Instinct `mx-base-01` | 885.53 | 117.42 | 5.851 | 33.77 | 0.447 | 18.44 | 0.347 |
| 4 | SGLang `l4-sglang-01` | 1436.86 | 72.37 | 11.926 | 53.51 | 7.381 | 12.64 | 0.000 |
| 4 | vLLM `cmp-vllm-default-l4-01` | 993.68 | 104.64 | 7.508 | 28.75 | 3.035 | 17.11 | 0.053 |

对 SGLang / vLLM，Instinct 串行吞吐为 1.02× / 1.25×，并发 4 为 1.62× / 1.12×。
串行对 SGLang 的差距很小，TTFT p50、goodput 反而略差；并发 4 时 vLLM 的 latency p99
和 TPOT p50 更低。串行 vLLM 复用 2026-12-29 的 `qwen38-pressure-vllm/24g/vllm-int4-rep1.json`，
版本、权重清单、cap 和请求形状匹配，并非新跑的配对样本。

### `plain` 消融

| lanes | run | wall s | output tok/s | mean s | latency p99 s | TTFT p50 s | TPOT p50 ms | goodput req/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `cmp-ours-nopdl-l1-01` | 1493.92 | 69.60 | 3.109 | 18.18 | 0.170 | 12.72 | 0.303 |
| 1 | `cmp-sglang-plain-l1-01` | 4880.14 | 21.31 | 10.164 | 63.15 | 0.150 | 45.63 | 0.096 |
| 1 | `cmp-vllm-plain-l1-01` | 4147.26 | 25.07 | 8.637 | 54.28 | 0.158 | 38.22 | 0.114 |
| 4 | `cmp-ours-nopdl-l4-01` | 912.79 | 113.91 | 5.998 | 34.47 | 0.431 | 19.22 | 0.339 |
| 4 | `cmp-sglang-plain-l4-01` | 5059.42 | 20.55 | 41.904 | 201.62 | 24.551 | 45.55 | 0.000 |
| 4 | `cmp-vllm-plain-l4-02` | 2176.81 | 47.77 | 16.634 | 84.16 | 5.755 | 38.65 | 0.014 |

对 SGLang / vLLM，Instinct 串行吞吐为 **3.27× / 2.78×**，并发 4 为 **5.54× / 2.38×**。
只适用于下述消融；不能把倍数当成默认配置收益，也不能把组合差异单独归因于 PDL。

- Instinct `b3bd33c7`（`binaries/current`）设置 `INSTINCT_NO_PDL=1`，关闭 `launch.cuh` 的
  programmatic launch；未启用 CUDA graph、mixed 或 pre-clean。两组 pool 分别为 613 / 556 blocks。
- SGLang 1.0.1 沿用 `--mamba-full-memory-ratio 0.65`，`--max-running-requests 2` 实际为 1；
  prefill 和 decode graph backend 均为 `disabled`，batch 日志无 `cuda graph: True`。
  两次 host budget 检查均通过（34,046,541,824 bytes，低于 32 GiB）。
- vLLM 0.36.0 保留 `--max-num-seqs 2`、native KV offload 32 GiB。`--enforce-eager` 日志确认
  `CUDAGraphMode.NONE`，还关闭了 `torch.compile` 和 JIT warmup。`cmp-vllm-plain-l4-01` 因
  shim 遮蔽 `os.memfd_create` 兼容层而启动失败，修复后只采纳 `-02`。
- 此 checkpoint 是 dense，未走 MegaMoE。SGLang 日志中 `enable_w4a4_mxfp4_megamoe` 和
  `enable_nvidia_megakernel` 均为 false；vLLM 走常规 Qwen GDN / attention 路径。
  `plain_replay.py` 设置 `TRTLLM_ENABLE_PDL=0`、`SGLANG_DEEPGEMM_PDL=0`、`VLLM_LORA_DISABLE_PDL=1`，
  并由 `nopdl_shim` 覆盖两个框架的 `is_arch_support_pdl`。两种 lanes 的日志都确认 shim 已加载
  （SGLang 3 个进程、vLLM 2 个）。这是框架层证据，不是对所有第三方 CUDA kernel 的逐 launch 审计。

### Instinct 同 binary 的 PDL 对照

固定 `b3bd33c7`、`lanes=4`、pre-pin 和 KV 配置，仅改变 `INSTINCT_NO_PDL`。两次都是
556 blocks、127 次 capacity wait、1428 次降级、438 次提升，重算 7.39%。

| run | PDL | GPU | wall s | output tok/s | mean s | latency p99 s | TTFT p50 s | TPOT p50 ms | goodput req/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmp-ours-nopdl-l4-01` | 关 | 1 | 912.79 | 113.91 | 5.998 | 34.47 | 0.431 | 19.22 | 0.339 |
| `cmp-ours-pdl-l4-02` | 开 | 0 | 895.92 | 116.06 | 5.912 | 34.47 | 0.476 | 18.54 | 0.339 |

开启后 wall 降 1.85%，TPOT p50 降 3.5%，TTFT p50 升 45 ms，goodput 几乎不变。两张同型号卡
各跑一次，wall 差值接近前述复测波动，保留 PDL，不据此认定有稳定的 1.85% 提升。开启组相对
保留快路径的 SGLang / vLLM 为 1.60× / 1.11×。`benchmark/results/cmp-ours-pdl-l4-02/` 为
本机补测原始数据；`-01` 因 GPU 被占用未启动，不计样本。串行没有同 binary 的 PDL-on 配对。

## Marlin Q4_0 / group 32 单算子对照（2026-12-31）

H800 GPU 1，cap 24564 MiB，空闲 124 s 后启动，未见其它 compute PID。复用
`marlin-q4-32/native_probe --run`（SHA256 前缀 `f5bbb505`），比较该 probe 编入的 CroqTile 和
vLLM 源码 `9294dd27` 的 Marlin，不代表上述 serving 使用的 vLLM binary。`M=128, K=5120`，
固定随机输入（seed 883），两边预备好 FP16 activation。每项 warmup 5 次，CUDA event 计时
30 次取均值；3 轮交替先后顺序，表中为三个均值的中位数，单位 µs。

| N | CroqTile | Marlin 已 pack + 输出转 f32 | 单独 pack | Marlin 每次 pack + GEMM + 转 f32 |
|---:|---:|---:|---:|---:|
| 6144 | 35.59 | 46.29 | 45.43 | 93.63 |
| 10240 | 50.73 | 72.65 | 75.53 | 150.23 |
| 17408 | 89.09 | 114.54 | 137.04 | 252.86 |

每次 pack 的整段单独计时，不是分项相加。即使不计 pack，Marlin 也多用 29–43% 时间；
计入每次 pack 后为 CroqTile 的 2.63–2.96 倍。不切换 dispatch。只检查 Marlin 输出 finite，
不代表数值一致或端到端差异。本机原始记录：`benchmark/results/marlin-q4-32-20261230/`
下的 `comparison.json`、`gpu.jsonl` 和 `run.log`。
