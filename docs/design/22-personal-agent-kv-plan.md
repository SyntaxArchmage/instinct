# Personal agent KV cache：现状 gap 与开发计划

Status: analysis

## Context

目标：推理引擎面向 personal agent 的负载特点设计 KV cache 管理，包括跨会话前缀共享、跨模型的近似 KV 复用、会话跨关机/重启的存活。立论主线是 personal agent 的 serving workload 特点，各机制都要能追溯到一个 workload 事实。

指标与假设由实测确定，文献数字只用来提出假设，不用来否定方向。

## 当前状态固化（2026-12-22，main `5a97179` + paged_radix serving 接入）

本节是当前进度、已验收结论和后续集成约束的单一入口；下方 M0/M1 等记录保留按时间演进的
原始测量，若与本节冲突以本节为准。

- **代码基线**：`worktree-pokemon` 的 31 个 commit 已合入 main
  （`a4e570a..361ee5d`）；合并后的小时轮次完成了 `paged_radix` 底层 13 个 commit
  （`361ee5d..4bf52f5`，含 host radix 元数据、CUDA paged 算子与模型侧状态/迁移/动态
  block table/split-KV）；`5a97179` 固化此前状态。本轮将 `backend: paged_radix` 接入
  server（CUDA only），当前默认 backend 仍是 `contiguous_snapshot`（B）；所有新机制继续由
  `kv-cache-config.v1` 开关控制，默认保持原行为。
- **已落地、已验收的机制（有基线数据，不要在未改动对应代码时重复测量；证据分别保存在
  `var/perf/kv-regression/summary.json` 与 `var/perf/kv-paged-*`）**：

| 机制 | 代表性场景 / 证据 | 已测得效果 |
|---|---|---|
| 基础 `PrefillCache` | `session_replay.py` 512-token 共享前缀，cache off / on | 均值约 1.43–1.45 s → 0.45 s（约 -68%） |
| `shared_prefix_snapshot` | `session_replay.py` 2048 prefix，4 session × 4 轮 | 1.164/1.179 s → 0.705/0.707 s（-39–40%）；后两个 session 首轮 3.97 s → 0.25 s；2026-12-23 默认开启，2000-token 非对齐前缀 steady prompt_ms 670.1 → 41.5 ms（-94%） |
| `kv_tier: host_offload` | `session_replay.py` 6×4，2048 prefix，device 预算 4096 token | 4.386 s → 1.465 s（-67%）；冷启动 pin 约 160–235 ms/条，稳态降级 2–3 ms、搬回 6–16 ms |
| `async_offload` / `idle_prefetch` | 2026-12-23，host tier，两个独立 opt-in | 组合配置通过 server parity；预取命中时省去按需搬回，但 4×4 replay 无明确收益，均默认关闭（见 M1） |
| `cache_generated_tokens` | prompt 1024 + 48 generated，下一轮重复 | prompt 132 ms 对 reference 2021 ms；等长重复 101 ms 对 1923 ms，tokens 一致 |
| `pending_dedup` + 按需 checkpoint | 2048 共享前缀后分叉的两个请求 | 总 forward token 4224 → 2176（-48%）；等待者 `cache_n=2048` |
| `persist` + `persist_path` | 2 条目 561 MiB，停机/重启 | save 742 ms，restore 406 ms；恢复后命中 8 ms 对 reference 1777 ms；损坏文件忽略 |
| `prefix_checkpoint_tokens=256` | 512 prefix replay cache-on | 0.271 s → 0.096 s（约 -65%）；`cache_n=512`，tokens 一致 |
| `schedule_policy: lpm` / `semantic_pin` | `lpm_order.py` / `mechanism_checks.py` | LPM 命中优先顺序正确；pin on `cache_n=1024` 对 pin off 0 |
| AgentX trace 模拟 | `trace_sim.py`，69,162 请求，device 7,000 + host 16,384 blocks | 4 并发重算 19.2% → 4.0%（上界 3.7%），预估 677 → 141 小时（-79%） |

- **paged_radix 当前状态**：host 侧 `PagedRadixCache`/`BlockManager` refcount/reclaim/adopt
  seam、CUDA paged attention/writer/gather/copy/split-KV、`DevicePagedKvPool`、
  `full_attention_block_paged`、paged `DeviceModel` serial/grouped decode、MTP/speculative/
  snapshot、clone/offload/reload、动态 `update_paged_kv_table` 均已实现并通过单测/GPU 对拍。
  本轮新增 `PagedDeviceModel` serving wrapper（`inference/models/qwen3.8-27b/cuda/paged_model.h`）：
  在共享 `DevicePagedKvPool` 上为每个 `PagedState` 延迟分配/增长 block table、回收
  free list，并保持 `Session`/`PrefillCache`/`InterleavedSessions`/MTP/speculative/
  snapshot/offload/reload/persist 接口不变；`server --kv-cache-config` 的
  `backend: paged_radix` 现在在 `--backend cuda` 下接受并生效。paged attention 的 span
  layout、chunk/combine 顺序已与 contiguous 对齐（Wide prefill layout、prefill split、
  decode split-KV），真实 27B 模型上短/深 prefill 与 serial/grouped decode 同 contiguous
  bitwise 一致；`server_parity.py --kv-cache-config`（cache/prefix/score/interleaving/
  mixed）通过，真实 27B 模型完整 ctest 通过。
  paged prefill 的 unsplit/split kernel 已加入 2-row tile + GQA `HeadsPerWarp`
  配对（27B chunk128 split -9.7%、chunk512 unsplit -3.7%，同 contiguous bitwise）、
  interior/predicate-free key walk（p2048/chunk128 -0.5%、p4096/chunk512 -0.8%）与
  two-key ping-pong register double buffer（p2048/chunk128 -3.0%、p4096/chunk512
  -1.0%）；
  paged split decode 也加入 GQA head grouping（4096 depth decode -2.3%）并并行化
  split combine（2048 depth decode -4.3%）；grouped paged split/combine batch 把
  多序列 deep decode 改为每层一次 split+combine（4 并发 decode wall -2.05%、
  predicted_ms 峰值 -11.7%）；prefill split 的 gate/f16 tile 与 split decode 的
  gate/q8 epilogue 均已融合进 combine（条件与 contiguous batch 一致，结果逐位一致；
  serial 采样 decode 也已接线，prompt512 decode128 -0.17%）；
  shallow ungrouped split+combine 已融合为 per-(seq,head) 单 kernel（prompt512
  decode64 `predicted_ms` -1.0%）；split decode 已加 per-warp cp.async K/V staging
  （prompt512/200/1024 decode64 `predicted_ms` -7.2%/-6.1%/-1.9%），gated q8 epilogue
  已覆盖 deep splits（prompt1024/4096 -0.2%/-0.3%）；多轮 prefix hit 后的短 suffix
  prefill（row-at-a-time kernel）也走 cp.async staging 并每步成对归约两个 key，
  4096 depth + 32-token suffix 的 hit `prompt_ms` 77.9 → 35.7 ms，快于默认
  contiguous 的 52.3 ms；
  block table 按 context capacity 预留。
  `PagedDeviceModel::clone_state` 现已对 full blocks 做零拷贝共享：block 生命周期与
  refcount 交给 `scheduler::BlockManager`，clone 只 retain source 的完整 blocks，并在
  source 非 block 对齐时为 destination 分配一个 fresh tail block、只复制 partial tail
  行；group sampling / `PrefillCache` / checkpoint 的 clone 都走该路径（见 docs/26）。
  CUDA `DeviceModel` 的 mixed-representation clone 和 mixed paged/contiguous decode batch 见 docs/26。
  两个 CUDA backend 均已启用 GDN recurrent state sharing，clone 共享精确边界，分支
  首次写入时由 scan 直接读取共享 matrix。4×4 replay 中位耗时降低 1.39%（contiguous）
  和 1.72%（paged），见 docs/26。
  **限制**：`PagedRadixCache` 的 token-hash `probe/take/insert` 仍未接入 serving（当前
  KV 共享只覆盖已有 clone source 的整块前缀，partial tail 仍复制）；pool 仍按配置
  预分配；MTP draft KV 仍是 per-sequence contiguous。
- **当前范围**：见 docs/27。grouped multi-row prefill writer 无 caller，已跳过，见 docs/26 OPEN。
- **`approx_reuse`**（2026-12-23）：同模型单 token 差异的整份 state 替换仅做离线实验，不进入 serving，见 M3。
- **后续集成约定（配置 / Redis 等外部组件）**：新组件必须继续以
  `kv-cache-config.v1` 开关默认关闭接入，不得改变默认 `contiguous_snapshot` 路径；先跑
  对应 feature-on parity（`server_parity.py`、`offload_parity.py`、`persist_parity.py`、
  `generated_cache_parity.py`、`mechanism_checks.py`、`lpm_order.py`、
  `prefix_checkpoint_parity.py` 等）和最少的 3 次交替 A/B（batch c8、session replay、
  engine smoke，对当前 baseline `5a97179`），确认正确性且无 regression 后再逐步启用；
  只有相关代码路径改动时才需要重测本表既有基线，并在 `docs/design/25` 状态表与本节同步
  结果和未完成项。

## 1. 现状 gap（基于代码读取，commit `5aaae9e`）

| 能力 | 现状 | 证据 | Gap |
|---|---|---|---|
| 整会话前缀复用 | server 层 `PrefillCache`：按 prompt 精确或前缀匹配，命中后 `adopt_prefilled` 整块 `clone_state` | `apps/server/main.cpp` `PrefillCache`；`frontend/session.h` `adopt_prefix` / `clone_prefilled` | 已有可用的 baseline，但是整份复制，无 block 粒度共享 |
| block 级前缀索引 | `BlockPrefixCache`：满块 FNV-1a 链哈希 + LRU + refcount | `scheduler/prefix_cache.{h,cpp}`；仅被单测引用，未接入任何 serving 路径 | 代码已有，未接线；与 device KV buffer 的绑定未确认 |
| 块分配 | `BlockManager`：refcount 池；`BlockTable::share_prefix` 用于 fork 活序列 | `scheduler/kv_blocks.h`；`scheduler.cpp` 中的 fork | 设备内存绑定未验证（需确认 block id 是否映射到真实 KV buffer） |
| KV 持久化（跨关机） | 未在读取的文件中发现 | 未 grep 全仓 | 待确认，预计是空白 |
| 近似复用 / 跨模型映射 | 未发现 | 未 grep 全仓 | 待确认，预计是空白 |
| personal agent 负载 trace | benchmark 有合成 workload 和 background trace | `benchmark/harness/server_bench.py` | 缺会话树重放与 idle 间隔建模 |
| 模型层 KV 精度 | dense f32 KV | `models/qwen3.8-27b/kv_geometry.h` | 量化 KV 尚无 slot 抽象（待读 kv_geometry 实现确认） |

可直接复用的部分：`BlockTable` 的 COW 共享与 `truncate`、`BlockPrefixCache` 的 LRU 结构、`Session` 的 `clone_prefilled` / `matches_prompt` 指纹校验、`KvGeometry` / `KvBudget` 的字节计算。

## 2. 指标（先定义，再实现）

- 工作负载：会话的 idle 间隔分布、会话总时长、同一用户的多任务并发、跨会话共享前缀的比例。
- 核心指标：
  - reconstruction rate（需要重算 prefill 的调用占比）
  - 会话恢复 TTFT（idle 后再次发起请求）
  - 单位会话的 HBM 占用时长
  - 关机/重启后恢复所需时间与恢复后的输出一致性
- 质量指标：近似复用与 KV 量化引入的质量下降（实验前固定的 gate 见 M3/M4）。

## 3. 开发计划（按依赖排序）

**M0：trace 与指标基线**
- 定义 personal agent 会话的 fixture 格式（会话树、输入输出长度、idle 间隔、共享前缀关系）。
- 在现有 server 上跑 baseline（`PrefillCache` 开 / 关），得到上述指标的初始值。

**M0 执行记录（cron 轮次）**
- 第一轮（未 commit）：本 worktree 缺模型与构建产物，GPU 被其他进程占用（pid 3328578）。
- 第二轮：模型用主 checkout 的绝对路径（`var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf`），在本 worktree 内 `cmake -DINSTINCT_WITH_CUDA=ON` 构建 `instinct-cli`。`bench.py` 拒绝旧二进制（built from `96a824b6d97d`），重建后跑 `smoke` tier。
- engine 基线（commit `054e7f6`，smoke tier，单次 run，未做 accept）：
  - ctx-128：prefill ~532 tok/s，decode ~89.7 tok/s，peak device ~17.3 GB
  - ctx-1024：prefill ~511 tok/s，decode ~85.7 tok/s，peak device ~17.5 GB
  - run 产物：`benchmark/results/readout/20261217T135935Z-054e7f672b71-2caec1/`（gitignored）
- M0 尚未完成：fixture 格式、指标初值都还没有。
- 第三轮（server 路径，commit `b477272` 基线，未改代码）：`server_bench.py --pattern alternate --prompt-tokens 1024 --requests 6 --compare-cache`，共 4 次独立 run（rep1、probe、rep2、rep3），产物 `benchmark/results/m0-server-rep{1,2,3}-b477272.json`（gitignored）。
  - cache=0（关）uncached：1.807 / 1.823 / 1.830 / 1.841 s，均值 ~1.825 s；prefill 567 / 562 / 560 / 558 tok/s
  - cache=32768（开）miss：1.809 / 1.819 / 1.866 / 1.840 s，均值 ~1.834 s；prefill 567 / 564 / 550 / 558 tok/s
  - cache=32768（开）hit：0.001 s（4 次一致）；hit_rate 0.667（4 次一致），evictions 0
  - 解读（待复核）：hit 路径几乎不耗时；miss 与关闭时的耗时在误差内一致，即 cache 开启本身没有引入可见开销。`max_new_tokens=1`，decode 数字不作为指标。
  - 注意：第二轮曾有两次 `server_bench.py` 返回 rc=5，原因未确认；随后同参数重跑 3 次均 rc=0，判定为瞬时失败。需要时再查 rc=5 的来源。
  - 仍然只有 6 个请求、单一 pattern，没有 idle 间隔与会话树。
- 第四轮：新增 `benchmark/harness/session_replay.py`（fixture schema `personal-agent-fixture.v1`）。4 个 session × 4 轮，append-only，共享 512-token 前缀，每轮 +128 token，轮间 idle 2 s × 0.25 缩放。round-robin 交错发送。每个 variant 各起一次 server，cache 0 与 32768 对照。
  - cache=0：mean 1.431 / 1.444 / 1.454 s（3 次）；turn 1 约 1.09 s，turn 4 约 1.77 s（prompt 随轮次增长，全量 prefill）。
  - cache=32768：mean 0.452 / 0.457 / 0.454 s（3 次）；每个 session 第一轮约 1.1 s，之后各轮约 0.23 s（只 prefill 新增的 128 token）。
  - 降幅约 68%（均值 1.44 → 0.45 s）。这是 engine 侧 `PrefillCache` 的已有能力，不是本次改动带来的。
  - 解读（待复核）：收益主要来自会话内前缀复用；跨 session 共享前缀、idle 驻留时间、关机恢复都还没有测。
- 下一步：加入会话树（父任务 fork / join），并测不同 idle 间隔下的 TTFT；跨 session 共享前缀单独做一组。

**实测语料（AgentX，`benchmark/data/agentx/traces.jsonl`，2026-12-19）**
- 393 traces，56,798 main requests，1,697 subagent groups，42,029 subagent inner requests。
- 单请求输入 token：p50 254,080，p90 651,008，p99 897,664，max 989,824（已按 990k cap 过滤）。输出 p50 615，p90 3,502。
- 每 trace 的 main turns：p50 65，p90 331。
- 相邻请求的 idle gap（上一请求结束到下一请求开始）：p50 4.9 s，p90 131.5 s，p99 3,258 s；>60 s 占 14.9%，>300 s 占 4.5%，>900 s 占 2.4%。
- 单 trace 时间跨度：p50 10,121 s，p90 169,764 s。
- 单 trace 内前缀复用（相邻请求的 hash_id 公共前缀占比）：均值 0.944，p50 0.994。
- 跨 trace 的 block 共享：**无法从这份语料测出**。`hash_id_scope` 是 `local`，block id 只在单个 trace 内编号，不同 trace 的相同编号没有关系。此前记录的「约 0.90 的 block 跨 trace 共享」是拿不同 trace 的本地编号互相比出来的，**结论无效，已撤回**。同一 trace 内的结论不受影响：子 agent 的 id 与父 agent 不共享前缀，但同一 trace 的多个子 agent 之间共享前缀（起始 id 相同）。
- 注意：调研文档里“中位输入 142,016”与这里的 p50 254,080 口径不同（前者来自二手统计），以本次实测为准。

- **已实现：`cache_generated_tokens`**（对等 SGLang：把完成的序列插回 cache）。请求结束时，driver 的 `SampleSink` 把「prompt + 已 decode 的生成 token」克隆成一个 cache 条目（`Session::adopt_decoded`），下一轮重复了这些 token 的请求直接命中。最后一个采样的 token 不会被 decode，所以条目覆盖 `position()` 个 token。
  - 对拍（`benchmark/harness/generated_cache_parity.py`，prompt 1024 + 48 个生成 token，greedy，对比 cache 关闭的参考 server）：R2（prompt + 生成 + 64 个新 token）token 一致，`cache_n` = 1071（prompt 1024 + 47 个生成 token），prompt 耗时 132 ms 对参考 2021 ms。
  - 对拍发现的 bug：greedy 批量 decode 走 `accept_sampled`，只装入 device argmax 出的 token，**host 的 `logits_` 不更新**，结束时是过期的。R3（请求恰好等于缓存的序列）一开始 token 不一致。修法与 SGLang 一致：这类条目 `exact_ok=false`，只服务更长的请求，恰好等长时退回更短的条目、至少 forward 一个 token（R3 现在 `cache_n` = 1024，一致，101 ms 对 1923 ms）。
  - 回归：默认配置、512 前缀 replay，cache 开 0.451 s，cache 关 1.438 s，与之前一致。
  - 限制：只覆盖 interleaving driver 路径（MTP 的串行路径未接）；n > 1 的请求不缓存；克隆整份 state，没有零拷贝（待 `paged_radix`）。

- **已实现并验证：`persist`、`schedule_policy: lpm`、`pending_dedup`、`semantic_pin`**（2026-12-19，GPU 0）。
  - `persist` + `persist_path`：关机时把所有条目（prompt、logits、状态镜像）写到文件（先写临时文件再 rename），启动时恢复进 host tier，按 LRU 顺序、最近使用的优先、不超过 host 预算；文件带模型指纹，不匹配或损坏则整体忽略，不部分加载。需要 `kv_tier: host_offload` 与 cuda backend。
  - `schedule_policy: lpm`：队列里有多个等待请求时，先取 prompt 命中缓存最多的，同等取最早的；队首等待超过 10 s 则强制先取，避免饿死。
  - `pending_dedup`：一个新请求与某个仍在 prefill 的请求共享 ≥ 64 token 且明显长于当前缓存命中时，等它，而不是并行重复 prefill；释放出来的请求仍受 driver 并发上限约束。**第一版只等 prefill 结束，GPU 检查失败**：两个请求共享 2048 token、尾巴不同，开关开着仍各自 forward 了 2112 token（`dedup_waits=1`，但等完 `cache_n` 仍是 0）。原因：条目粒度的缓存只在已存 prompt 是请求的**完整前缀**时命中，第一个请求存下的 2112 token 条目不是第二个的前缀，GDN 状态又不能回退到 2048。修法是**按需 checkpoint**：等待者登记时已知分叉点 L，就让仍在 prefill 的那个请求在位置 L 停下（调度器 `stop_prefill_at` 把下一个 chunk 截到 L），driver 回调、服务器在 L 存一个条目（`exact_ok=false`）并立即放行等待者；若那个 prefill 已经越过 L 就不等。修后一对请求共 forward 2176 token（关闭时 4224），第二个请求 `cache_n` = 2048。
  - `semantic_pin`：请求参数 `pin=<秒>`，让该请求留下的缓存条目在这段时间内被淘汰/降级时优先跳过，没有别的可选时才退回 LRU（并计数）。开关关闭时参数照常解析、忽略。
  - GPU 端到端（`benchmark/harness/`）：`persist_parity.py` 通过（2 个条目 561 MiB，关机保存 742 ms、启动恢复 406 ms，恢复后精确命中 prompt 耗时 8 ms 对参考 1777 ms，token 与参考一致，损坏文件被忽略）；`lpm_order.py` 通过（fcfs 下冷请求先完成，lpm 下命中缓存的先完成）；`mechanism_checks.py` 通过（pin 关闭时跟进请求 `cache_n` 0、开启时 1024；dedup 如上）。回归：`offload_parity`、`generated_cache_parity` 通过，默认 replay 0.454 s、快照 replay 0.710 s，与之前一致。GPU 0 上降级/搬回平均 58 ms / 16 ms，GPU 1 上之前是 47 ms / 6 ms，两张卡的 PCIe/NUMA 拓扑可能不同，未深究。
  - 单元测试（CPU，fake model，`inference/tests/unit/test_prefill_cache.cpp`）覆盖：持久化的往返、换模型、截断文件、host 预算、缺文件；`prefix_match_len` 无副作用；pin 的保护、过期、全部被钉住时让步、对 parked 条目同样生效。变异检查确认测试能抓到把 pin 或降级顺序改坏的缺陷。GPU 端到端脚本：`persist_parity.py`、`lpm_order.py`、`mechanism_checks.py`（pin 与 dedup）。

**trace 驱动模拟（`benchmark/harness/trace_sim.py`，AgentX 语料，2026-12-19）**
- 方法：每个请求的 KV block id（64 token/块）过一个 LRU block cache，命中为开头连续存在的块；device 7,000 块（约 56 GiB，扣掉权重后），host tier 16,384 块（约 128 GiB），deepest-first 触碰（等价于先淘汰叶子）；子 agent 的请求一并计入；只取输入 ≤ 262,144 token 的请求（模型窗口），共 69,162 个；并发任务数按 lane 建模，idle gap 截到 300 s。**block 级命中是上界**：GDN recurrent state 只在存过 entry 的位置可用。`hash_id_scope` 是 local，跨 trace 共享不在数据里，只能当假设测灵敏度。
- 结果（占总输入 token 的比例；预估时间 = 重算 token / 560 tok/s + 搬回字节 / 46 GB/s）：

| 并发任务 | 配置 | device 命中 | host 命中 | 仍需重算 | p90 重算 token | 预估小时 |
|---|---|---|---|---|---|---|
| 2 | 仅 device | 93.2% | – | 6.8% | 11,072 | 241 |
| 2 | device + host | 93.2% | 3.0% | 3.8% | 6,848 | 135 |
| 2 | 无限容量（上界） | 96.3% | – | 3.7% | 6,784 | 132 |
| 4 | 仅 device | 80.8% | – | 19.2% | 73,920 | 677 |
| 4 | device + host | 80.8% | 15.2% | 4.0% | 6,976 | 141 |
| 4 | 无限容量（上界） | 96.3% | – | 3.7% | 6,784 | 132 |

- 假设每个 trace 以相同的 256 块（约 16k token）前缀开头：2 任务下仅 device 重算 6.8% → 5.6%，device + host 3.8% → 3.2%。收益有限（不超过 0.6 个百分点的 token），且依赖这个未经验证的假设。
- 结论：
  - 单个任务内的 append-only 复用已经占大头；真正的损失来自**多任务并发时 device 装不下**。4 任务下仅 device 重算 19.2%，p90 一次要重算 7.4 万 token（约 130 s）。
  - host tier 几乎吃掉全部可恢复的部分（4.0% 对上界 3.7%，预估时间 677 → 141 小时，降 79%），代价是 132 TiB 的搬回流量（约 3 小时的 PCIe 时间，约占总时间 2%）。这是排第一的机制，与 engine 上的实测方向一致。
  - 剩下的 3.7% 是首次出现的前缀（冷 miss，含每个子 agent 的全新上下文），任何缓存都救不了；它受 prefill 速度（约 560 tok/s）支配。进一步降低要靠更快的 prefill，或近似复用。
  - `persist`（落盘）对这份 trace 没有可测的收益：语料里没有重启事件，它只在关机/重启场景才有价值，需要单独的场景来证明。

**gap 初步判断（代码核对 + 实测）**
- KV 体积：`full_attention.cpp` 中 `kv_bytes_per_token = 2 * kv_dim * sizeof(float) * full_attention_layers`，即 f32 dense。按文档记录的 128 KiB/token 推算，单 session 的 KV 工作集：p50 约 31 GiB，p90 约 80 GiB，p99 约 110 GiB，max 约 121 GiB。
- 结论：单张 H800（80 GB）装不下 p90 以上的单个长会话，即使 p50 也已经占去一大半显存。**KV 量化（或 f32 → 低比特）和 offload 不是可选项，而是前提**。若按 1/8 估计（int4 量级），p90 约 10 GiB。这一估计还没有实测，需要 M4 的 go/no-go 验证。
- idle gap 的分布说明：绝大多数 gap 很短（p50 5 s），长 gap 是尾部（>300 s 占 4.5%）。驻留时长的收益集中在尾部；需要确认 PrefillCache 的 TTL 与这个尾部的关系。
- 持久化：代码中只在 `score.h` 发现 persist/snapshot 字样，未见 KV 落盘或恢复的实现，M2 仍是空白。
- 当前 gap 排序（按对 workload 的影响）：① KV 体积与量化（engine 内存模型）；② 会话内前缀复用已有但只覆盖单 session；③ 跨 session 的部分前缀复用缺失（只有完整 prompt 是前缀时才命中）；④ idle 驻留与 TTL 策略未按尾部分布设计；⑤ 持久化空白。
- KV 字节数实测验证（2026-12-19）：`instinct-cli` 固定在 GPU 1（`CUDA_VISIBLE_DEVICES=1`），每 0.5 s 用 `nvidia-smi` 采样显存峰值。1,024 token 为 16,671 MiB，16,384 token 为 18,635 MiB，差值 1,964 MiB / 15,360 token ≈ **131 KiB/token**，与 `kv_bytes_per_token = 2 * kv_dim * sizeof(float) * full_attention_layers` 推算的 128 KiB/token 一致。差出的约 3 KiB/token 可能来自 activation / workspace，未单独拆分。采样间隔 0.5 s，峰值可能略低估。
- 结论：f32 dense KV 的工作集估算成立，量化和 offload 仍是前提。
- 注意：第一次采样误读到 GPU 0，固定 GPU 1 后才得到上述数字；之后的测量都要固定设备。
- **修正（2026-12-19）**：上面「p90 单 session 约 80 GiB，装不下，量化与 offload 是前提」说重了。该模型 `qwen35.context_length` = 262,144，单 session 的 f32 KV 上限约 32 GiB（16 个 full-attention 层、4 个 KV head、head dim 256，131,072 B/token），80 GB 卡（权重约 16 GB）装得下。AgentX 的 p90 650k token 来自 1M 上下文模型，这个模型本来就吃不下。真正的约束是**常驻 session 数**：扣掉权重和 activation 后只够 1–2 个满上下文 session，而 personal agent 有多个任务并发、还要跨 idle 保留。
- 重新 prefill 与搬回的代价对比（本机 H800 PCIe，GPU 1）：
  - prefill 吞吐约 560 tok/s（见上），约 1.8 ms/token；250k token 的 session 重新 prefill 约 450 s。
  - 主机内存搬回（实测，1 GiB 缓冲，5 次均值）：pinned H2D 57.6 GB/s，D2H 56.7 GB/s；pageable H2D 18.7 GB/s，D2H 21.9 GB/s。131,072 B/token 按 pinned 约 2.3 µs/token，约 780× 便宜；按 pageable 约 7 µs/token，约 260× 便宜。250k token（约 31 GiB）pinned 约 0.6 s，pageable 约 1.8 s。
  - 主机内存 503 GB（空闲约 387 GB）；磁盘仅剩 84 GB（96% 已用），落盘持久化的容量受限。
- 结论（待实测验证）：在这个 engine 的 prefill 速度下，**把 idle 的缓存条目降级到主机内存（offload），比量化更优先**：它不碰 attention kernel，直接解决常驻 session 数的问题，且比重新 prefill 便宜两到三个数量级。量化仍有价值（常驻 session 数再翻倍），排在 offload 之后。

**M1：接线 `BlockPrefixCache` 到 serving 路径**
- 与 `PrefillCache` 做 A/B，比较 reconstruction rate 与 TTFT。
- 确认 block id 到 device buffer 的绑定，缺什么补什么。
- 不引入 owner：单用户场景下能复用就复用（见 24）。
- **已实现并默认开启：`shared_prefix_snapshot`**（2026-12-23 切换默认，commit 见 git log）。请求与已存 prompt 共享长度 L 的前缀（L ≥ 64 且 < 请求长度）、且没有 entry 恰好结束在 L 时，先单独预填前缀并存成一个 entry，后续共享该前缀的 session 直接命中。原因：GDN recurrent state 不能回退，只有恰好在 L 处保存的 state 才能服务该前缀。
  - 路径：默认请求走 interleaving driver（`admit_generation`），不是 `acquire_prefilled_source`（后者只服务 MTP）。helper `ensure_shared_prefix_snapshot` 在两条路径的 lookup 之前调用。
  - 测量（`session_replay.py`，4 session × 4 轮，共享前缀 2048 token，idle 0.25 缩放，cache 开）：默认配置均值 1.164 / 1.179 s；`shared_prefix_snapshot: true` 均值 0.705 / 0.707 s（降 39–40%）。第 2、3 个 session 的首轮从约 3.97 s 降到 0.25 s；第 1 个共享 session 首轮 4.01 s（默认 3.96 s），多出约 0.05 s 的快照开销。
  - 回归：默认配置、512 token 前缀，cache 开均值 0.457 s（之前 0.445–0.457 s），cache 关 1.458 s（之前 1.416–1.454 s），无回退。
  - 默认开启的验证（2026-12-23，默认 contiguous_snapshot 路径）：2000 token（非 128/256 对齐）共享前缀 + 96 token 不同后缀，5 个顺序请求，steady-state（req3–5 中位）prompt_ms 670.1 → 41.5 ms（-94%）；`session_replay.py`（cache 开，3 次交替）总时长 4.222 → 2.420 s（-43%）；batch c8 burst（3 次交替）3.130 → 3.132 req/s，无回退；默认配置与 snapshot 配置的 `server_parity.py` 均 0 fail，`generated_cache_parity.py` PASS，full ctest 58/58。关闭方法：kv-cache-config 写 `"shared_prefix_snapshot": false`。边界检查改用 `prefix_match_len`，避免 `exact_ok` fallback 跳过 generated-token entry。
  - 限制：快照预填同步执行，期间阻塞 executor 且不可取消；`/stats` 的 hit 与 reused_tokens 把快照命中也算进去，不区分。
- **已实现：`kv_tier: host_offload`**。device 预算要淘汰的 `PrefillCache` 条目改为降级到主机 pinned 内存（KV 已用部分、GDN state、last hidden），命中时重建回显存；`host_cache_tokens` 为 host tier 的 token 预算。`DeviceModel::offload_state` / `reload_state`、`Session::offload` / `reload`、`PinnedBuffer`（含空闲块池）。CPU backend 不支持，server 直接拒绝。
  - 正确性：`benchmark/harness/offload_parity.py`。device 预算约一个 prompt，7 个请求加 4 轮循环（共 19 个请求）强制降级与搬回，贪心生成 32 token 与 cache 关闭的参考 server 逐 token 比较，全部一致；并从 server log 确认确实发生了降级与搬回（18 次降级、15 次搬回）。命中请求的 prompt 耗时约 13 ms，参考为约 1850 ms。
  - 搬回：平均 6.2–6.3 ms（约 290 MB，约 46 GB/s）。降级稳态约 2–3 ms，但冷启动（池为空，要新 pin）约 160–235 ms 每条目，因为 `cudaMallocHost` 只有 1.9 GB/s（实测 290 MiB 159 ms）。
  - 目标场景（`session_replay.py`，6 session × 4 轮，共享前缀 2048 token，device 预算 4096 token，idle 0.25 缩放）：默认 4.386 s（每轮被淘汰后全量重算，不比 cache 关的 4.281 s 好）；`host_offload`（`host_cache_tokens` 65536）1.465 s，降 67%。第 1 轮 4.28–4.34 s（含冷启动 pin 成本，默认为 4.04 s），第 2 轮起每轮约 0.53 s。服务器退出时的 log 汇总：41 次降级共 6.6 s（均值 161 ms，几乎全是冷启动）、18 次搬回共 167 ms、parked 23 条目 / 54,272 token。
  - 试过的无效改动：给新 pinned 块留 25% 增长余量并放宽复用容忍度，冷启动成本反而增加约 25%（降级总计 8.7 s），已撤回。原因：这个负载里净新增 parked 条目（41 次降级 − 18 次搬回 = 23）都必须新 pin，没有可复用的块。
  - 回归：tier 关闭时的默认路径（512 前缀）cache 开均值 0.457 s，cache 关 1.445 s，与之前一致。
  - 限制：同步降级与搬回都在请求路径上；`/stats` 未暴露 host tier 计数（`test_http.cpp` 与 Prometheus 对照脚本钉死了现有格式，改动牵连面大），目前只在 server 退出时往 stderr 打一行汇总；device 预算与 host 预算都按 token 计，不是字节。
  - 异步降级（`async_offload`，opt-in，2026-12-23）：降级只 enqueue D2H，设备 state 直接丢弃（pool 设备上 `cudaFreeAsync` stream-ordered）；`save()` 与 drop 已降级 entry 时同步。需要 `kv_tier: host_offload`，否则 server 拒绝启动。A/B（`session_replay.py`，host tier，device 4096 token，4 session × 4 轮，3 次交替，cache-on 总时长）：同步中位 13.06 s（范围 12.97–13.19），async 中位 12.75 s（范围 12.63–13.47）。两组范围重叠，无可测提升，也无可测回退；default 保持 `false`。这个 workload 上降级不在关键路径上，收益需要降级更频繁的场景来测。

**Idle prefetch 验证（2026-12-23，策略见 25）**

- 27B Q4_0，GPU 1，`9475453` + `8a62037` 提交前的工作区（后续 review 合并了容量判断并对满缓存跳过 timer）。`server_parity.py --prompt-tokens 512` 在 `host_offload` + `async_offload` 及再开 `idle_prefetch` 时均通过。单靠该场景不能证明发生过搬运。
- `offload_parity.py --async-offload --idle-prefetch`（另跑 `--paged`）对比 contiguous cache-off：两个 backend 各 23 个请求的 32 个 greedy tokens 全部一致，各有 21 次 demotion、16 次 promotion，含 1 次预取、1 次有效命中。最后四个请求长度 384 → 1024 → 512 → 384，device 预算 1200；最后一次请求前 idle 100 ms，`/stats` 看到 896 个 resident tokens，命中 `cache_n=384`。
- 空闲 GPU 上只切 `idle_prefetch`，顺序 off/on、on/off、off/on，保持 `async_offload=true`。上述 contiguous 定向用例的最后一次 `prompt_ms` 分别为 off 5.5/5.9/5.5、on 0.7/0.7/1.1；这里测的是命中后移出请求路径的 reload 时间，不含 idle 等待，不是全局 TTFT。
- 同序 `session_replay.py --sessions 4 --turns 4 --prefix-tokens 512 --cache-tokens 1536 --idle-scale 0.25`，`host_cache_tokens=65536`。16 次请求 wall 之和（不含 sleep）中位 5.195 → 5.202 s。每次完整 replay 7 次预取、0 次命中，demotion 28 → 35；round-robin 会话下 MRU 不是下一个请求。保留 opt-in，不改 default。原始 readout 在本地 `benchmark/results/idle-prefetch/`。

**M2：KV 持久化（覆盖关机场景）**
- 状态：`persist` + `persist_path` 已实现并通过 `persist_parity.py`（见上方当前状态固化表）。

**M3：近似复用的 go/no-go 实验（同模型单 token 差异已测）**
- 同模型跨会话共享前缀的近似复用：验证误差对输出质量的影响。
- 跨模型映射作为后续项，先测同 family 的线性映射。

**M4：按实测结果决定是否做分辨率阶梯（fp16 / int4，待做）**
- `pending_dedup` / `semantic_pin` 已独立实现。量化先测 fp16，再单独评估 int4，不从一种精度的结果外推另一种。

## Decision

**M3/M4 实验 gate（2026-12-23 预先设定，不是实验结果）**
- 对照为同模型、同 `prefill_chunk` 和同切分的 f32 exact 路径。冻结独立于校准集的自然语言、代码和工具调用 fixture，至少 1,000 个请求、100,000 个 teacher-forced continuation tokens；按任务类型和上下文长度分桶。合成 token 只测性能，不作为质量证据。
- 质量硬门槛：各任务类型的平均 NLL 增量 ≤ 0.01 nats/token，teacher-forced top-1 一致率 ≥ 99%，可执行任务通过率下降 ≤ 1 个百分点，不能新增无效工具调用或非有限值。gate 不替代无损路径的 exact parity。
- 通过质量门槛后，在空闲 GPU 上做 3 次交替 A/B，计入映射、搬运和恢复开销。M3 要求恢复 TTFT p50 的三轮中位数至少降低 10%；M4 要求同 HBM 预算下可常驻同长度 session 数至少增加 25%。两者均要求 TTFT p95 和每 token decode 时间的三轮中位数回退不超过 3%。
- 证据不足或任一门槛未过，均不进入 serving。通过后也只做 opt-in。M4 未实测。

### M3：同模型单 token 差异（2026-12-23）

**结论：不接入 serving。** 等长 prefix 只差一个 token 不能证明 KV + GDN 可替换。即使限制为看似无关的 session ID，也不能按 exact hit 处理。这里仅评估整份 donor state 替换，不是对所有近似算法的结论。未改 config、未测 TTFT。

- H800 PCIe，Qwen3.8-27B Q4_0，`556f867` + 离线 probe，CUDA contiguous，f32 state。两侧均 `prefill_chunk=128`，先处理 128 或 512 tokens。exact 保留 target state；另一侧通过 `DeviceModel::clone_state` 从 donor 分支。再处理相同的 32-token tail。首个 continuation token 用 tail 最后一个位置的 logits，此后按 `/score` 的 16 行切分做 teacher forcing。ΔNLL 为 (reuse − exact) / tokens，top-1 比较两侧 argmax，不是与 ground truth 的一致率。
- 固定 `556f867` 的设计文档与代码文本，按 GGUF vocab tokenize，无校准。pilot 各取 8 个文件，每个文件两档长度，续写 128 tokens。只把 `Session: 4` 换成 `Session: 5`，文档 top-1 一致率 98.49%（31/2048 不同），代码 99.27%（15/2048 不同）。另做 4 个相同 prefix 的 control，ΔNLL 和 top-1 差异均为零。在 5 组样本上对照 cache-off `/score`，两侧 10 个 NLL 总和的最大绝对误差 < 1e-7。
- **工具反例**：相同 `read_file` 请求分别改变 session ID 或 `limit`。前者 378/378 个 teacher-forced top-1 一致；后者 361/378（95.50%），ΔNLL +0.2766 nats/token。另用 cache-off `/generate` 分别输入 target / donor + tail，greedy、禁用 EOS，预算为参考 JSON 长度 + 12，解析首个 JSON。16/16 个 target 的路径和 `limit` 正确；16/16 个 donor 的路径正确、`limit` 却为旧值（请求 1–8，旧值 2–9）。这是手写反例，未执行工具，不是线上错误率或真实工具任务的验收集。
- AgentX 只有局部 hash 和长度，不能作为续写数据。缺少独立的真实工具任务和可执行通过率证据，不能宣称完成全量 M3 gate，不进入性能 A/B。

**独立集**：冻结相同的 session ID 替换策略，每个源文件跳过开头 672 tokens，按 git 路径顺序从 `docs/design/` 和 `inference/` 取不重叠窗口，交替两档长度。共 1,024 个不同 prompt、131,072 个真实续写 tokens，不含 pilot 和 control。逐任务汇总：文档 ΔNLL +0.00027、top-1 **98.36%**，未达到 99%；代码 −0.00071、99.14%。平均 NLL 接近零并不代表逐位置决策不变。

| 任务 | prefix + tail | 请求 | ΔNLL (nats/token) | top-1 不同 / 总数 | 一致率 |
|---|---|---:|---:|---:|---:|
| 文档 | 128 + 32 | 128 | +0.00081 | 301 / 16,384 | 98.16% |
| 文档 | 512 + 32 | 128 | −0.00026 | 235 / 16,384 | 98.57% |
| 代码 | 128 + 32 | 384 | −0.00090 | 481 / 49,152 | 99.02% |
| 代码 | 512 + 32 | 384 | −0.00052 | 362 / 49,152 | 99.26% |

独立集另补测 4 个 exact control，ΔNLL 和 top-1 差异均为零。最终脚本把 control 放入同一次运行，已核对其余 1,024 组输入逐字节不变。含 control 的输入 SHA-256 前 16 位：pilot `a55372550a37846d`，独立集 `d7f8dd884b164189`。

复现：从仓库根目录用 `cmake --build build-cuda-release --target approx-reuse-probe -j 32` 单独构建（需 CUDA 和 `BUILD_TESTING`），再运行 `CUDA_VISIBLE_DEVICES=1 python3 benchmark/harness/approx_reuse.py --model <gguf>`，加 `--holdout` 跑独立集。默认 `var/llama-build/bin/llama-server` 仅负责本机 `/tokenize`，评分用 instinct。每行输入为 target prefix、donor prefix、tail、continuation 四组 token CSV；输出为两个 NLL 总和与逐位置交错的两个 top-1 ID。原始输入、输出和分桶结果在本地 `benchmark/results/approx-reuse/`。

## OPEN

- 持久化的落盘粒度：整会话、整块，还是只存 GDN state 加 KV 的压缩版本？
- M3 的跨模型映射用哪一类校准数据，在线开销由谁承担？
- M0 的 A/B 对照：已决定以 instinct 当前实现（server 路径的 `PrefillCache`）为对照，不是 CLI 的 raw prefill/decode。`bench.py smoke` 的数字只作 engine 参考。fixture 和 harness 按 server 路径设计，具体方案待 propose 后确认。
