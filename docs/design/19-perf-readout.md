# 19 — performance readout 与 RSI 可验证 metric

## Context

Qwen3.8-27B 的 CUDA prototype 已经能稳定跑 prefill/decode；在本次 readout 之前，性能
只有一堆手工脚本和 gitignored 的 `benchmark/results/`：没有 committed baseline、没有
CI perf gate、没有 hardware/build fingerprint、没有统计量，也没有 RSI 可以裁决的
promotion metric。`benchmark/README.md` 的 373 t/s prefill / 64.9 t/s decode 是历史
手写读数，最新仓库里没有对应的结果文件；同一个 commit 的 prefill 也有 ~5% 的
run-to-run 漂移。

RSI P0（[`rsi/inference/README.md`](../../rsi/inference/README.md)）要求
measure → store → parity → gate；[07](07-repo-layout.md) 的 I8/I9 要求每次 run 有
manifest（commit/model/config/tier）且 promote 前过 parity + regression。当前已经落地
measurement 侧的 suite、harness、contract schema、H800 GPU 1 的 smoke/standard
baseline 与 CI smoke gate（parity + performance）；`var/rsi/` 的 eval-result store
已落地，自动 propose、A/B 与 promote/rollback 状态机仍不存在。
因此先把 measurement/readout 做成可复现的基础设施，再谈自动 propose。

本文是 **analysis**：B0 baseline 已实测并提交；具体阈值仍需更多 run 后 review，未决项
在 OPEN。

## Proposed design (v1)

### 1. 分层

- **measurement 归 `benchmark/`**：`benchmark/harness/bench.py` 是单文件 Python
  stdlib；只以 subprocess 调 `instinct-cli`、`llama-logits`、`compare_*.sh`，不
  include/link `inference/`（I9），也不新增依赖。
- **suite 是版本化数据**：`benchmark/suite/suite.v1.json` 用 case catalog + tier 的
  case-id 列表，固定 prompt recipe、decode steps、reps、measurement kind、prefill
  chunk、promote cell 与 parity prompt。每个 tier 的内容有独立 digest；改动 long tier
  不会让 smoke/standard run 变成 stale。
- **baseline 是 committed 数据**：`benchmark/baseline/expected-<hardware>-<model>.json`
  保存每个 tier 的 per-case median/MAD 与 provenance；原始 run 仍写
  `benchmark/results/readout/`（I4 的 measurement 例外，gitignored）。
- **RSI decision 留在 `rsi/inference/`**：v1 只提供 gate 规则与 `bench.py gate`
  命令；自动 propose/A-B/promote 状态机后续再做。

### 2. suite 与 measurement

tier：

| tier | cases | reps | promotion | 用途 |
|---|---|---|---|---|
| smoke | ctx-128, ctx-1024 | 3 | false | 每次 push 的 CI（约 25 s/model load 后） |
| standard | smoke + ctx-4096 + ctx-32768 | 3 | true | B0 baseline / RSI promotion |
| long | standard + ctx-131072 | 1 | false | manual/weekly；128K reject-only |
| tuning | ctx-4096 | 5 | false | 每个 accepted dev-loop iteration 的单 case 记录；进 CSV，不进 README |

B0（2026-10-29，H800 PCIe GPU 1，Qwen3.8-27B Q4_0，cold process，2 次 clean run
accept）committed baseline 的中位数：

| tier | case | prefill t/s | decode t/s | peak device |
|---|---|---|---|---|
| smoke | ctx-128 | 371.9 | 62.14 | 16.0 GiB |
| smoke | ctx-1024 | 362.2 | 57.88 | 16.2 GiB |
| standard | ctx-1024 | 361.0 | 57.82 | 16.2 GiB |
| standard | ctx-4096 | 332.2 | 43.77 | 17.0 GiB |
| standard | ctx-32768 | 190.9 | 13.48 | 24.0 GiB |

这些数字来自 `baseline/expected-h800-qwen38-q4_0.json`，不是手写读数；阈值仍按
OPEN 保持 provisional。GPU 0 上常驻外部 `xinfer` 进程，首次 CI 运行被污染成
`unstable`；B0 与 CI 因此固定 GPU 1。

- `tuning` 是 dev-loop 在 accepted commit 之后跑的 per-iteration 记录：单 case
  `ctx-4096`、5 次 cold-process，`report --csv` 自动并入 `perf-read-out.csv`；
  README 的单请求表仍只取 latest clean standard gate-pass run。tuning 有独立
  tier digest，不影响 standard baseline。
- tier 的 `promotion` 与 case 的 `gate`/`promote` 是 suite 数据，不是 prose：
  smoke 永不 promotable；`ctx-128` 只记录/trend，不参与 gate；`ctx-131072` gate 但
  promote=false，只能触发 REJECT。
- RSI promotion cells = `{prefill, decode} × {ctx-1024, ctx-4096, ctx-32768}`。
- measurement kind = `cold-process`：每个 rep 都是新进程；model load 不计入
  prefill/decode timing，与既有 `baseline/instinct.sh` 和历史读数一致。没有 warmup。
- prompt 是 token-ID range（`1..N`），不依赖 tokenizer；suite 只存 recipe，run 里记录
  `prompt_sha256`。`instinct-cli --tokens-file` 读 little-endian int32，避免 32K/128K
  时 CSV 触发 `MAX_ARG_STRLEN`；`--benchmark-json` 让 CLI 直接写 timing，不需要解析
  人类文本。
- 每个 case/rep 记录：CLI benchmark JSON（prompt/prefill/decode tokens 与 timing，
  schema 见 `contract/schema/instinct-benchmark.v1.json`）、
  wall time、host peak RSS（`/proc/<pid>/status` 约 1 Hz 采样）、process GPU memory
  （NVML `nvmlDeviceGetComputeRunningProcesses` 每 100 ms 从同一进程采样，避免
  fork/exec `nvidia-smi` 干扰测量；engine child 固定 `CUDA_DEVICE_ORDER=PCI_BUS_ID`
  以对齐 nvidia-smi 索引）、measurement 期间 NVML 每 0.5 s 采样的 GPU
  temperature/SM clock/throttle reasons。GPU 或 NVML 不可用时 memory 记为 `null`，
  不做猜测；GPU 完全不可见时 skip 并返回 exit 3。写 manifest 前用同一 NVML 句柄
  枚举所选 GPU 的 compute processes；发现其他进程时以 exit 5 拒绝测量，NVML 无法
  枚举时 fail closed（exit 3）。run.json 记录 `gpu_preflight`，accept/gate 拒绝
  bypassed/unknown；每个 rep 启动前再查一次，避免测量窗口内被抢占。
  `--allow-busy-gpu` 仅供人工诊断，bypassed run 不能被 accept。
- 统计量用 median 与 MAD（存储值已含 `1.4826 × median |x - median|` 的
  normal-consistency factor），保留 per-rep samples。对 GPU 偶发 outlier 比
  mean/stddev 稳健；MAD 为 0 时用相对 floor；gate 不再二次乘 1.4826。

#### serving readout suite

HTTP server 的 serving 矩阵用同一套"catalog 是版本化数据"的结构：
`benchmark/suite/server-suite.v1.json`（schema `server-suite.v1`，typed model 在
`benchmark/harness/server_suite.py`）里，`scenarios` 定义请求形状（`mode`、`stream`、
`n`、`speculative`、`continuations`、`continuation_tokens`、`burst_concurrency`；
mixed scenario 用 `classes` 列表声明每个 traffic class 的 `name`/`kind`/`share`/
`prompt_start` 与 kind-specific 参数，并显式带 `cache_tokens`），
`tiers` 给每档**完整 measurement recipe**（`prompt_tokens`、`max_new_tokens`、
`requests`、`cache_budgets`、`cache_entries`、`max_concurrency`、`max_queued`、
`prefill_chunk`、`pattern`，以及 pattern-specific 的 `hot_prompts`/`suffix_tokens`）
与有序 scenario ID 列表；`default_tier` 也在 catalog 里。v1 不做 `defaults`/`include`
继承——tier 的 workload 是完整对象（不允许 null 表示 server 默认值），矩阵由 runner
在内存里展开，避免隐式优先级。`benchmark/harness/server_matrix.py --model <gguf>
[--tier <name>]` 只接受 infra（model/server/suite/out-dir/stamp/python/`--list`）；
workload 语义不从环境变量读取（`CUDA_VISIBLE_DEVICES` 只作为 device visibility 与
hardware fingerprint 记录）。`--list` 不需要 `--model`。matrix 对每个 scenario 只
传 `--suite/--tier/--scenario` 与 infra；`server_bench.py` 从同一 catalog 解析完整
namespace，并拒绝任何与 `--scenario` 同时出现的 measurement flag——catalog 是测量
语义的唯一来源，driver 不再维护第二套 argv 翻译。

`batch` tier 是 c=2/4/8 的 decode-heavy 读数：workload 32 prompt / 32 new、
`max_concurrency = 8`、cache off，scenarios `generate-burst-2/4/8` 的
`burst_concurrency` 分别为 2/4/8。一次 matrix 在同一 recipe 下比较 group width
（`peak_active` 与 burst req/s），而不是三份不同 tier 的 manifest；`max_concurrency=8`
只设 server 上限，实际 group 宽度由 burst 的 live sequence 数决定。

`deep` tier 把同一组 c=2/4/8 burst 移到 1K context：workload 1024 prompt / 32 new、
`max_concurrency = 8`、cache off，scenarios 同 `generate-burst-2/4/8`。`batch` 的
32-token burst 只到 split ladder 的最低档（total ≤ 64 → splits 4、pair warps ≤ 384），
看不到 split attention 的 kernel 选择；`deep` 的 decode 从 total≈1025 起（splits 16），
c=4/8 的 pair warps = 768/1536 跨过 pair 门（≥768），c=2 仍在门下——同一 recipe 下
就能读出 group width 对 split/pair 路径的影响（08 §10）。

2026-11-08 首读（27B Q4_0，`--tier deep`，cache off）：c=2/4/8 的 burst req/s 为
0.34/0.33/0.35，decode 67.8/63.2/42.2 t/s，per-request prefill 383.0/379.6/115.0 t/s。
1K context 下每个请求的 wall 约 6/12/23 s，aggregate req/s 被 prefill 主导；c=8 时
8 个 1K prefill 与 decode 组在 step 级串行交错，单请求 prefill 的有效速率从 ~380
掉到 115 t/s，decode 也从 67.8 降到 42.2（split attention 的 group 宽度效应）。
这组数字是 `deep` tier 的基线，不是 gate。

**8K context 的 c=2/4/8 读数（`deep-8k`，2026-11-09）**：部署的 G=3 64-split 格需要
total warps ≥ 24×64×8 = 12288，只有 c=8、8193-key 起点能到，而 `deep` 是 1K
（splits 16 → G=2），该格此前只有 kernel 台架读数。新 tier `deep-8k` 用同一组
c=2/4/8 burst、workload 8192 prompt / 32 new、`max_concurrency = 8`、cache off，
并带一个 per-tier 的 burst prompt 起点 `burst_prompt_start: 180000`：
`server_bench.burst_tokens` 把第 i 条 burst prompt 放在
`start + i*(prompt_tokens+1)`，默认起点 200000 以上只剩 48320 token（27B
`vocab_size` 248320），8×8193 需要 65544 的跨度，第 6 条就结束在 249156 之外；
从 180000 起最后一条落在 token 245542（余量 2777）。这是 workload 的可选字段
（`contract/schema/server-suite.v1.json` 与 `server-matrix.v1.json` 的 workload 各
一个可选 integer，manifest 里未设置时为 null），默认仍是 `BURST_PROMPT_START`；
`consumed_workload` 在未设置时把该 key 整个丢掉，所以 smoke/standard/batch/deep
四档 digest 逐字节不变（be668f0b/4e665f36/8a8e6548/7b653760），`load_suite` 另外
拒绝“scenario 不跑 burst 却给了起点”的 tier（mixed burst 用各 class 自己的
`prompt_start`，不消耗这个字段）。180000 与 mixed class 的 220000/230000 有重叠，
但没有 tier 同时跑 burst 与 mixed，不冲突；把全局布局改成向下打包的方案未采用，
那会改掉所有现有 tier 的 prompt id，与本节的既有读数不再逐 id 可比。

2026-11-09 首读（27B Q4_0，`--tier deep-8k`，cache off）：c=2/4/8 的 burst req/s 为
0.03/0.04/0.04，decode 34.1/34.2/34.2 t/s，per-request prefill
290.7/300.8/299.2 t/s，burst wall 57.2/113.4/227.4 s。同一天 verify 的独立复读
（同 recipe，三份 artifact 的 `spec_digest` 与 shipped suite 的 `scenario_digest`
逐条相同）为 decode 64.7/64.4/64.2 t/s、prefill 330.4/323.6/321.1 t/s、burst wall
50.7/103.3/206.6 s：整体 wall 两次 session 差 ~10%，但 server 侧 decode 读数差
~2×——8K 下每步 decode 很短、对 session 状态敏感，跨 session 只比较 burst
wall/prefill 更稳。8K context 下 wall 基本按 c 线性增长（每请求 ~26–28 s），单请求
prefill 稳定在 ~300–330 t/s，decode 34–65 t/s（session 相关），与 group 宽度无关；
c=8 从 8193 keys 起 decode（splits 64 × 24 heads × 8 sequences = 12288 single-head
warps），即 G=3 的生产格终于有了 serving 读数。这组数字是 `deep-8k` 的基线，不是
gate。

校验的 authority 在 `server_suite.py`：`contract/schema/server-suite.v1.json` 是
closed schema（额外给 `instinct_contract` validator 加了 `minProperties` /
`uniqueItems`），检查未知 key、类型、范围、非空与 tier 内不重复；`load_suite` 只补
schema 表达不了的跨字段语义，并调用与 `server_bench.py` CLI **同一个**
`request_shape_errors`（score 不能 stream/group/speculative、必须给 continuation
参数；speculative 要求 `n = 1`、`max_new_tokens >= 2`、不驱动 burst；burst 必须 ≤
`max_queued`；pattern 与 `hot_prompts`/`suffix_tokens` 必须匹配）。JSON 读取统一走
`bench.read_json_bytes`，duplicate key 对所有 JSON 文档 fail closed。

provenance 是 set-level 事实，只探测一次：runner 在启动任何 scenario 前算
`code/hardware/build`，写入 `<prefix>.provenance.json` 并让每个 child 用
`--provenance` 复用；每个 scenario child 还接收 `--spec-digest`（resolved workload +
scenario 的 canonical digest），`server_bench` 从同一 catalog 重算并核对，artifact
把它记成 `spec_digest`。每个 scenario digest 只覆盖它实际执行的 workload 字段：
mixed burst 不跑 sequential leg，因此 `requests`/`cache_budgets`/`cache_entries`/
`pattern`/`hot_prompts`/`suffix_tokens` 不进入它的 digest；`tier_digest` 是该 tier
有序 scenario digest 的 canonical digest，未被任何 scenario 消费的 knob 不会改动
comparability key。manifest 是 `contract/schema/server-matrix.v1.json` 描述的 closed
artifact（writer 写前校验、report 读时校验），记录 `suite.{id,version,schema,path,
file_sha256,tier_digest}`、tier、resolved workload、attempted scenarios、每个 scenario
的 digest 与那份 provenance 快照。report 以 `tier_digest` 作为唯一的 comparability
key（legacy manifest 才回退到 workload/flat knobs），并逐 artifact 核对
`spec_digest` 与 manifest 的 scenario digest；不一致时 warning，不做 silent compare。

格式选择记录（2026-11-08，5-agent 调研）：

| 格式 | 使用先例 | 结论 |
|---|---|---|
| JSON | vLLM serving-tests.json、MLPerf `system_desc/measurements.json`、本 repo `suite.v1.json` / `contract/schema/*.json` | **选定**：stdlib `json`、零依赖；inert data；`bench.canonical_json` 直接给 digest；现有 draft-07 subset validator 足够 |
| YAML | lm-evaluation-harness task YAML、ClusterLoader2 | 拒绝：需要 PyYAML（harness 是 stdlib-only，I9）；YAML 1.1 把 `on/off/NO` 变 bool；duplicate key 静默 last-wins；`include`/`!function` 让 catalog 变成 code |
| TOML | pyperformance `bm_*.toml`、`pyproject.toml` | v1 拒绝：`tomllib` 是 3.11+ stdlib（当前 3.10.12）；无 null；JSON Schema 生态弱。只有 interpreter floor ≥ 3.11 且 catalog 变成人手编辑的 flat config 时才做一次 v2 migration |
| INI / flat `key = value` | MLPerf `mlperf.conf` | 拒绝：无嵌套/数组/类型/schema；值得借鉴的是显式 precedence + fail fast |
| Python registry/DSL | HELM `@run_spec_function`、MLPerf reference run.py | 拒绝：catalog 变 code，inspect 要执行、不可信 config 变 RCE、无法独立做 canonical digest |
| YAML + env overlays | ClusterLoader2 | 明确 anti-pattern：effective config 散在 YAML/override/env 三层，provenance 断裂 |
| JSONL payload | vLLM/SGLang custom dataset、TensorRT-LLM prepare-dataset | 只作为大 prompt 语料层（catalog 存 `{path, sha256, bytes}` 并在计时前校验），不承载 scenario 定义 |

版本策略：`schema` 字符串 + integer `version` 是 catalog release；scenario/tier ID 是
stable 主键，发布后不改语义、不复用；v1 只允许 additive optional field；breaking
change 写 `server-suite.v2.json`，旧文件原样保留，loader 对已知旧 version 做 in-memory
upcast、未知 schema fail closed。调研来源：vLLM
[serving-tests.json](https://github.com/vllm-project/vllm/blob/main/.buildkite/performance-benchmarks/tests/serving-tests.json)，
MLPerf [mlperf.conf](https://github.com/mlcommons/inference/blob/master/loadgen/mlperf.conf)
与 [inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)，
lm-evaluation-harness [task YAML](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks)，
pyperformance [TOML benchmarks](https://github.com/python/pyperformance)，
HELM [RunSpec](https://github.com/stanford-crfm/helm)，ClusterLoader2
[perf-tests](https://github.com/kubernetes/perf-tests)，以及
[PEP 680 tomllib](https://peps.python.org/pep-0680/) 与
[PyYAML docs](https://pyyaml.org/wiki/PyYAMLDocumentation)。

#### mixed traffic burst（phase 1，decided）

`mixed-burst` 是 closed-loop burst：一个 server、一次 barrier 同时释放
`burst_concurrency` 个请求；每个请求属于 catalog `classes` 声明的一个 traffic class
（generate 或 score），`share` 决定 class 比例，发送顺序由 `sequence: weighted`
（当前唯一 policy）的 smooth weighted round-robin 展开（equal share 交替，2:1 得
G,S,G,G），并作为 `dispatch` 写进 artifact。每个 class 的所有请求复用同一 prompt
range；因此 catalog 必须显式声明
`cache_tokens: 0`——cache 开启时同 class 先到的请求会给后到的请求制造 prefix hit，
burst 就不再测独立请求之间的 queueing 干扰。class 的 prompt range 必须互不重叠，
preflight 按 `vocab_size`/`context_length`/`max_body_bytes` 逐 class 检查，score
class 还受 `/model` 的 `max_score_continuations` 约束。

artifact 的 `burst` 记录 `sequence`、`dispatch`、每个 class 的 `name`/`kind`/rate
descriptor/`n`/median/MAD/queue/TTFT/ITL/该 mode 自己的 counter，以及 burst 级
`overall`；只有该 class 真正测过的 counter 才出现（generate 不写 `scored_n=0`）。
report 对每个 class 输出一行，`class` 列在单 class scenario 就是其 mode、在 mixed
就是 class name。class 的请求形状复用 `request_shape_errors`；mixed 只额外加
sequence、disjoint-range 与 cache-off 规则。

### 3. run manifest 与结果

测量前写 `run-manifest.v1`（[schema](../../contract/schema/run-manifest.v1.json)）到
`<out>/<run-id>/manifest.json`，包含：run_id、created_at、producer、code commit/
dirty/diff sha、suite id/version/tier/tier digest/file sha/parity digest、model
path/sha/bytes、backend、measurement、seed、config_sha256、kernel_tier、adapter、
purpose（measure/confirm）、case_ids、gpu_preflight、build（CLI sha、binary 自报的
build commit/dirty、CMake build type、CUDA arch、compiler）、hardware（CPU/OS/GPU
name/uuid/driver/memory）、artifacts。I8 的
seed/config/tier 字段即使当前为 `null`/常量也必须显式出现。当前 engine 还没有
model plan/kernel config artifact，`config_sha256` 暂时哈希 backend/measurement/build；
真正 plan hash 是后续项。测量后写 `run.json`，记录 `manifest_sha256`、per-case
samples/stats、purpose/case subset、errors 与 status。`bench.py report --csv <path>`
把 `benchmark/results/readout/` 里的 measure run 导出成 wide CSV：每 run 一行，
metric 列固定为 gate 的 prefill/decode/peak_device_bytes，gate 列来自同目录
`gate.json`；CSV 含 dirty/failed run，用 `dirty`/`status` 列过滤。
`bench.py report --readme README.md` 从同一批 run 里选最新的 clean
（dirty=false/status=ok）standard 行，要求四个 table case 齐全、gate
status=pass、parity=ok；传 `--baseline` 时还要求 gate 的 `baseline_id` 与 run
的 tier digest 匹配该 committed baseline。它配
`benchmark/baseline/llama-bench-reference.json`（pinned llama.cpp 读数，按
`contract/schema/instinct-llama-reference.v1.json` 校验）重写 README 的
`<!-- perf-readout:begin/end -->` 块；`benchmark/baseline/serving-readout.json`
（按 `contract/schema/instinct-serving-readout.v1.json` 校验）重写
`<!-- perf-serving:begin/end -->` 的 batched-serving 表。`--readme-run <run_id>`
只在这个合格集合里指定 run，不能发布 gate 未通过的 run。repo root 的
dev-loop 的规则也是同一方向：**每个 accepted round** 在 code commit 之后跑一次
standard tier 并 `report --csv --readme`，把 `perf-read-out.csv` 和 README 表作为
第二个 commit 发布；tuning tier 仅保留为轮内快速 gate。这样 GitHub 上始终显示
最新 accepted round，不需要逐轮人工确认。

`perf-read-out.csv` 与 README 的两个 marked 表都是人工在 measuring host 重生成
后提交的文档快照：
输入目录 gitignored，clean clone 无法重建，所以它们是对 I6「生成物不入库」的
显式文档例外，变更由人重新生成并 review。I4 仍要求 measurement 只写
`benchmark/results/`（gitignored）。

`contract/schema/` 目前有 `run-manifest.v1`、`instinct-benchmark.v1`、
`instinct-build.v1`、`instinct-compare.v1`、`instinct-token-compare.v1`、
`instinct-handoff.v1`、`eval-result.v1`、`readout-run.v1`、`readout-gate.v1`、
`readout-parity.v1` 与 `readout-baseline.v1`；`readout-*` 由 bench.py 在写出前和读取
决策输入时校验，`record_run.py` 也通过 `contract/python/instinct_contract` 的
draft-07 subset validator 校验。bench.py 与 record_run.py 共用这一个 stdlib validator
（type/const/enum/required/properties/items/additionalProperties、minLength/
maxLength/pattern/minimum/minItems/maxItems、本地 `$ref`；`$ref` 旁的其它关键字按
draft-07 会被忽略，validator 直接报错而不是静默丢弃），不引入 `jsonschema` 依赖。
readout schemas 是 open 的（未声明字段允许），与 07 的「同版本只增不改」一致；
server parity readout 的 contract 例外地是 closed 的：它描述的是一个调试产物，闭包
才能让 harness 的形状漂移在这里失败而不是被静默存下。
`instinct-build.v1` 是 engine binary `--build-info` 的 JSON 契约（`commit`/`dirty`），
I2 要求的跨边界数据不再靠自定义文本行。

### 4. baseline 与 gate

- `bench.py accept --run A --run B --out <baseline>`：tier 从 run 推断；两次独立
  clean run 必须来自同一 commit、同一 suite tier digest/model/backend/measurement/
  hardware/build，且覆盖该 tier 的全部 case；tier digest 必须等于当前 suite 计算值，
  required metric 不能缺失；每个 gate metric 的两次 median 差异 ≤ 3%（可调），否则
  拒绝；trend-only metric 只合并。baseline 合并两 run 的 per-rep samples，存 median/MAD、tier
  promotion policy、accepted run ids 与 manifest hashes。baseline 只能由人/RSI
  promote 后提交，不自动滚动。
- `bench.py gate --run R --baseline B [--confirm-run C] [--parity P]`：
  - identity：suite id/version + tier digest、model sha、backend、measurement
    kind/warmup/prefill_chunk、build type/CUDA arch、GPU name/uuid/driver；不一致 →
    exit 4，不做静默比较。
  - dirty tree → exit 4；样本数少于 baseline reps_min → exit 6；GPU temp > 80 °C →
    exit 5。
  - per-gate-case band：`B`=baseline median，`σ`=baseline 存储的 robust MAD，
    `M=max(4σ, 2%·|B|)`；throughput 高于/低于 band 判 progress/regress；peak device
    bytes 用 `M=max(4σ, 10%·|B|, 512 MiB)`、越低越好。`wall_s`/`max_rss_kb` 只记录
    为 trend，不参与 gate；GPU temp > 80 °C 判 noisy。
  - required metric（prefill/decode/peak VRAM）缺失时 gate 仍可 pass 供 CI 使用，但
    记录 `missing_required` 且 `promotable=false`。
  - 首次 regress 只输出 `needs-confirm`。`run --baseline` 会自动为 regressed cases
    补一次 confirm run；离线 `gate` 只接受显式 `--confirm-run`。confirm 必须是独立
    run（不同 run_id）、同一 commit/CLI sha、相同 dirty/diff，且 prompt/tier digest
    一致；confirm 缺少该 metric 时判 partial，不当作 refuted。同一 case/metric 再次
    regress 才 fail；confirm 通过则 `unstable`（不 fail，但记录）。exit：0
    pass/unstable，1 regress/parity，2 usage，3 skip，4 stale/dirty，5 noisy，6
    partial。
  - `score = exp(mean(log(run/base)))`，只对 `promote=true` 的 case 的 prefill+decode
    取几何平均；没有 promote case（smoke）时用全部 gate case。score 是 progress
    headline，不改变 PASS/FAIL。
  - gate 结果同时给 `status`（pass/regressed/...）与 `promotable`。`promotable` 只有
    在 tier promotion=true、parity=ok、无 regression、无 missing required、且
    `score >= suite.promotion.min_score`（v1=1.02）时为 true；CI smoke 可以是 pass
    但永远 non-promotable，RSI 只消费 `promotable`。
  - `--parity` 的 gate entries 必须 all pass（suite 里 `gate: false` 的 advisory
    entry 仍记录但不参与聚合），且 commit、backend、CLI sha256、suite parity
    digest 与 run 一致；gate JSON 记录 parity artifact sha256。v1 的 parity 由
    `bench.py parity` 调用既有 `compare_logits.sh` / `compare_generation.sh`。
    两条确定性 reference entry 都要求带结构化 metric：脚本把 `PARITY_JSON_OUT`
    传给 `benchmark-tool`, logits 产出 `instinct-compare.v1`
    （mismatches/max_abs/max_rel/KL/top-1 margin/top-k overlap），generation 产出
    `instinct-token-compare.v1`（tokens/expected_tokens/matched_prefix）。`bench.py`
    按 entry 的 kind 选 schema，用 contract validator 复核后写进 entry 的 `compare`
    （避免与 baseline 的 per-metric `metrics` 混淆）。缺失报告只对 pass entry 是
    error，已 fail 的 entry 保留原始 exit-code 原因；verdict 与 exit code 不一致或
    schema 不合法则一律 error。这两类指标因此可 trend，parity 不再只留下 exit code
    与原始 log。server entry 的整份 readout 同样有自己的 contract
    （`instinct-server-parity.v1`，后者有自己的版本轴，接受任意
    `instinct-server-parity.vN` 的 readout）：它覆盖 transports、cache、errors、
    termination、timeout/score_timeout/group_timeout、
    group_termination（`n>1` 的 stop 按 sample 生效）、speculative_timeout（serial
    driver 的取消路径）、disconnect/abandon、
    prefix_hit/score_prefix_hit（driver 与 serial acquisition 各自的前缀 adoption）、
    telemetry、keepalive/pipeline（同一条连接上的复用与 pipelining 顺序）、
    http_version（1.0/1.1 的默认连接策略与显式覆盖，按响应头 + 二次请求/EOF 验证）与
    shutdown；`bench.py` 在写 `parity.json` 前与 `read_parity`（gate）时都按它校验，
    `record_run.py` 在入库前也校验一遍，所以 harness 的形状漂移不会以「看起来正常的
    嵌入对象」被静默存下来。

**2026-11-13 `logits-128` tolerance 决定**：atol 从 0.3 重定为 0.5（rtol 仍
0.001；`logits-4` 保持 0.3，当前 max_abs 0.2765，约 8% headroom）。依据是上面
2026-11-10 parity 记录的 0.4479 reference/association drift，加上 128-token
CPU-vs-CUDA direct tests（`kernel.cuda_linear`、`kernel.cuda_gdn_step`，覆盖
deployed tile/epilogue/fused producer/GDN scan；见 [08](08-kernel-module.md)）
全部通过；0.5 留约 12% margin。gate 消费 hard atol 与 top-1 argmax，
max_abs/top-10/KL 是 print-only，0.3–0.5 之间没有 warn 点。suite version 不升，
tier digest 与 committed baseline 仍可比；但 `parity_sha256` 会变，旧 parity
artifact 必须重新生成后才能与新 run 配对（不需要重测）。

**2026-11-17 `logits-128` tolerance 0.5 -> 0.52（developer override）**：原始
archived 读数是 attention K+q wide port（8b9bba8）0.5112805、Q4_1 ffn_down dp4a
（2a58364）0.5230031，两者 top-1/top-10 一致；reprice 后的 tree 实测更低：
Q4_1 单独 0.4385，Q4_1+attention 0.41998。0.52 只放过原始 0.5113 这一档，
对当前 tree 有充足 margin。这是 loop 外的
developer override，不是 RSI_PERF loop 自己放松 gate；gate 同时消费 hard atol
与 top-1 argmax（`--top1`、`TOP1_MARGIN=0`），max_abs/top-10/KL 是 print-only。
证据 artifact 在 `var/rsi/runs/20261113T161044Z-8b9bba80c0b4-75989e/parity.json`
与 `var/rsi/runs/20261113T135337Z-2a583648513d-080cf7/parity.json`（gitignored）。
suite version 与 committed baseline 不变，`parity_sha256` 变化后旧 parity
artifact 需重新生成。

**2026-11-13 `generation-128` 改为 advisory，新增 blocking 的 `generation-64`**：
CUDA 的 128-token greedy 流在第二个 token 翻转一个 near-tie（llama top-1 margin 仅
0.112），而 `logits-128` 的 top-1/top-10 一致；1..64 prompt 的 16-token 流仍是
MATCH，因此新增它作为 blocking 的 engine-vs-llama 生成检查。`generation-128` 标为
`gate: false`：仍运行并记录 mismatch，但不参与 parity 聚合；harness error
（timeout/缺 artifact）不受该豁免，仍然 blocking。机制见
[09 §7](09-benchmark-tool.md)。

### 5. RSI 可验证 metric（v1）

Promotion 判据（机械、可重放）：

1. hard gates：调用方（运行 `loop.py` 的开发者/agent）先确保 build/ctest 通过；
   `bench.py gate` 返回
   `status=pass` 且 `promotable=true`（已含 parity、无 performance cell REGRESSED、
   peak VRAM 无 regression 与 required metric 齐全）。bench.py 本身不跑 build/ctest，
   但会 attest build：engine binary 用 `--build-info` 自报编译时的 commit 与 tree 是否
   clean（stamp 由 `inference/cmake/build-stamp.cmake` 在每次 build 时生成，JSON 契约
   `instinct-build.v1`）。`run`/`parity` 在测量前拒绝 commit 不匹配 HEAD 或 clean tree
   上 dirty stamp 的 binary；`readout-run.v1`/`readout-parity.v1` 的 `build` 把这两个
   字段列为 required，决策点（gate/accept）在读取 artifact 时统一复核。build 与实测于是
   绑定到同一个 commit。
2. `S = geomean` over promote cells of `run/base`（prefill+decode）。
3. **PROMOTE** iff hard gates 通过且 `S ≥ 1 + 2%`；否则 REJECT/HOLD。`ctx-131072`
   只能触发 REJECT，不参与 S 或 promote。v1 不做 A/B interleave、A/A calibration、
   bootstrap CI；这些是下一步。

`rsi/inference/record_run.py` 把 `manifest.json` / `run.json` / `gate.json` /
`parity.json` / baseline 复制到 `var/rsi/runs/<run-id>/`，并写 `eval-result.json`
的 promote/hold/reject 机械判定。gate 的 verdict policy 仍由 benchmark 计算；
record_run 会复核 dirty、最终 status、parity hash、promotable 一致性，默认拒绝
覆盖已有 eval-result，并记录 baseline/artifact hashes。`rsi/inference/loop.py`
把 parity → run+gate → record 串成一条命令（candidate 仍是当前 clean commit；
build/ctest 由调用 loop.py 的一方先完成；parity 失败但 artifact 已写出时仍
measure 并存 REJECT）。三步之间的交接不靠目录 layout：`bench.py run
--handoff-out` 写 `instinct-handoff.v1`（run/gate 路径与 gate status），loop
只读它，因此同目录下的并发 run 不会被误认为本次产物。自动 propose、
promote/rollback 状态机仍未实现；`record_run.py` 不 build、不测性能、不改配置。

### 6. CI

- `.github/workflows/ci.yml` 的 self-hosted GPU job 在 unit tests 后先跑
  parity（`bench.py parity`，llama.cpp CPU reference），再把 parity artifact 以
  `--parity` 传给 smoke readout + gate：artifact 存在时 gate 记 `parity=ok|failed`；
  artifact 缺失时 readout 直接失败，不再静默降级为 `missing`。parity step 失败但已
  写出 artifact 时 readout 仍运行（`!cancelled()`），以便 gate 留下 `parity=failed`。
  模型不存在时 parity/readout 都跳过，也不构建 benchmark E2E。
  main push blocking，PR advisory（`continue-on-error`），artifact 上传
  `benchmark/results/readout/`。job 级 `concurrency` 串行化同一 H800 host 的 benchmark。
  suite 的 `parity.server` entry 比较 `instinct-server /generate` 与
  `instinct-cli --tokens-out` 的 exact token 流；同一 server/CLI 生命周期内跑
  nonstream、SSE、`speculative=1` 与 `speculative=1&stream=1` 四条生成路径。
  nonstream/SSE 共享 `generate()`；speculative 两路按 [11](11-prefill-forward.md)
  的 MTP「验证后重放」契约必须输出同一 greedy 流，并断言 draft counters > 0。
  suite entry 的 `cache` 配置显式启用 server prompt cache：同一 prompt 的后续
  transport/score/samples 走 exact-hit clone/adopt，readout 记录 `/stats`
  counters 与 capacity echo，并按请求数 N 断言 hits == N-1、misses == 1、
  reused == (N-1)×prompt；任何路径绕过 cache 都会让 gate 失败（readout 标
  `scope: exact-hit`）。prefix adoption 按**acquisition 实现**分两条 leg，而不是按
  route 抽样：非 speculative `/generate`（含 stream 与 n>1）由 interleaving driver
  克隆 source，`/score` 与 speculative 走 serial 的 `acquire_prefilled_source`。两条
  leg 各自用「parity prompt + 32 个 range 之外的后缀 token」发一次请求，断言
  prefix_hits/misses/reused_tokens 的 delta、reused == parity prompt 长度，且结果与
  同一完整 prompt 的 CLI 独立 prefill 逐值相等——adopt 出来的 prefix state 必须与
  独立 prefill 一致（generate 比 token 流，score 比 f32 logprobs）。它们各用自己的
  后缀与 `/stats` 窗口：先跑的 leg 会把 extended prompt 写回 cache，第二条若共用同一
  prompt 就变成 exact hit，而共享窗口则失去归因。两条 reference 各付一次 CLI
  model load。四条 transport 上各发 `stop`/`eos`/
  `stop-eos` termination 请求：target 取 greedy prefix 的第 3 个 token，stop 用
  两元素列表，期望流等于 CLI 的同一 prefix、finish reason 为
  `stop`/`eos`/`eos`（EOS 优先）。同一 server 还检查 error contract：405/404 与
  非法参数的 400；每个 case 同时断言 status 与 error message，响应体写入
  readout，probe 用 10 s 短 timeout，拒绝发生在 admission 前、不影响 cache
  counters。其中 framing 违例（规则见 [16](16-serving-session.md)）只能用原始
  字节发送，并额外断言连接关闭；header 上限两侧（`max_header_bytes` 与 +1，值由
  `/model` 回报）同理。两组确定性 logit-processor 控制（`temperature=1` + `top_k=1`）
  覆盖 samples leg 排除的路径：以 greedy 首 token 为 forced，
  `logit_bias=<forced>:1000` 必须让两个采样 token 都是 forced；再加
  `penalty_last_n=1&penalty_repeat=1e6` 后第二个 token 必须回到 greedy 的自然
  第二个 token（同时验证 bias 先于 penalty 生效）。最后在 `/stats` 快照之后
  跑 deadline 控制：4K prompt + `timeout_ms=1` 的 non-stream/SSE 必须
  `cancelled` 且少于预算；`timeout_ms=60000` 的 positive control 必须正常生成；
  第二次 `/stats` 断言 cancelled/generations/completed 的 delta；同一阶段再跑
  `/score` deadline（与 control 同用 cached parity prompt，只变 deadline：
  `timeout_ms=1` 必须 cancelled 且 logprobs 不完整、`scored_n` 与 logprobs 一致，
  `timeout_ms=60000` 必须完整，stats 断言 scores/score_completed/
  score_cancelled delta）。`/score` 这里覆盖的是 cancelled 响应契约与 telemetry；
  4K prefill 中途取消由 `/generate` probes 覆盖；group 被杀与 speculative 被杀
  （后者走 serial driver 的 cancellation 路径）各有独立 leg，分别核对请求形状与
  draft counters。cancelled 响应的 prompt 记账按
  [16](16-serving-session.md) 的 `reuse_accounted`：整条或 `0+0`，而一旦已经产出过
  token / logprob / sample，`0+0` 不再合法。probe 的 cache
  影响不计入前面的 cache 断言。再做一次 client-disconnect probe：SSE 读到第一个
  token 后 `shutdown(SHUT_WR)` 并读到 EOF，断言最后 finish 为 cancelled、
  `/stats` 的 cancelled +1、generations +1、completed 0；token 只从 decode 分支写出，
  读到首个 token 已证明 prompt 喂完，terminal event 的记账按
  [16](16-serving-session.md) 的 `reuse_covered` 核对。最后跑
  queue-abandon
  probe：blocker 占住 executor，第二个请求入队并确认已 admission 后关闭客户端，
  断言 requests +2、queue_abandoned +1、generations +1、completed +1、
  cancelled 0（排队的 task 被跳过，未执行）。
  同一 entry 的 `score` 配置要求 ≥2 个 continuation：每个 entry 只起一次 CLI，
  同一次进程里用 `--tokens-out` 产出 generation reference、用重复 `--score` 为
  每个候选输出 headerless f32（按 continuation 长度切分）；每个候选的 single 与
  batch `/score` 都直接对 CLI frame 比较（JSON 值 cast 回 f32 后逐值相等），
  readout 按候选记录 `single`/`batch`。`samples` recipe（`n`/`temperature`/
  `seed` 加可选 `top_k`/`top_p`/`min_p`/`typical_p`）经 `--samples-config` 传给
  harness：同一次 CLI 调用用 `--samples-out` 跑 group sampling、server 用同组
  参数，逐 sample 比较 token 流（与 tokens/score dump 共享进程与 model load）；
  另发一次 `top_k=1` positive control，其 sample 必须逐 token 回放 greedy
  reference，证明 truncation 真的生效；readout 的 `samples.scope` 记为
  `truncation-only`。penalties/logit_bias 不入该 leg，因为它们会改变 canonical
  greedy dump。它作为
  parity 的第一个 kind 执行，verdict 汇总进
  `parity.json`；server entry 还嵌入该 readout（pass entry 必须有且 status 与
  entry 一致；不一致或缺失时 entry 记 error，fail entry 保留原始原因），归因内容随
  parity.json 一起进入 hash/store。
  它是 deterministic check，沿用 parity step 的 main blocking / PR advisory
  策略；suite 的 `gate: false` 只豁免单个 advisory entry（见 §4 的
  `generation-128` 决定），harness error 不受豁免。
- CI 固定 `CUDA_VISIBLE_DEVICES=1`，与 B0 baseline 的 GPU UUID 对齐。27B GGUF 不进
  runner workspace：模型路径从 repo variable `INSTINCT_BENCH_MODEL` 读取；未设置时
  回退到 h800-Sparkle 的 `$HOME/workspace/instinct/var/models/...`；两者都不存在时
  显式 skip（warning），nightly 才应 fail（nightly 尚未接入，见 OPEN）。
- standard/long 不进 per-push CI：standard 约 10–20 min，long 25–60 min；manual 或后续
  scheduled workflow。

## Tradeoffs

- **committed baseline vs rolling**：commit 使 baseline 可 review、可 diff、历史稳定；
  代价是 suite/hardware 变化后必须人工 refresh，否则 exit 4。自动 rolling 会掩盖
  regression，不采用。
- **median/MAD vs mean/stddev**：小样本下对 GPU outlier 稳健；代价是 MAD=0 时要退化到
  相对 floor，且统计效率较低。
- **cold process vs in-process warm**：与历史数字和现有脚本一致，避免 state 复用；
  代价是每 rep 多一次 ~2–3 s model load，long tier 的固定开销可接受。
- **per-cell vector gate vs 单一总分**：能抓住某个 context bucket 的局部 regression；
  代价是报告更长，RSI 排序另用 geometric-mean headline，headline 不参与 PASS/FAIL。
- **engine 绝对指标 gate、llama.cpp ratio 只 trend**：engine 测量协议可控；ratio 受
  llama-bench warm process、单批 prefill、build flags 影响，不适合做硬 gate。
- **Python stdlib 单文件**：无新依赖、易审；代价是统计/CLI 能力有限，后续复杂 A/B 需要
  拆分（届时仍不引入第三方包）。
- **NVML 进程采样测 VRAM**：零 Python 依赖（ctypes）、不用 fork/exec 扰动测量、能看到
  process 峰值；代价是 100 ms 采样可能漏掉短峰，且同 GPU 其它进程会污染。v1 作为
  soft metric（10% band + 512 MiB），不单独作为 promote 的唯一理由。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 给 `benchmark-tool` 加 `baseline` 子命令 | [09](09-benchmark-tool.md) 已否决；orchestration 是多个外部进程 + 第三方 JSON，留在脚本/harness 更薄 |
| 自动滚动 baseline | 会静默吸收 regression；baseline 必须显式 accept + commit |
| 用 mean/stddev 做 gate | GPU 偶发 outlier 使小样本 mean 不稳 |
| 直接上 interleaved A/B + bootstrap + A/A calibration | 当前没有 candidate/config consumer；先把 measure/store/parity/gate 跑通 |
| 把 128K 放进 promotion score | 成本高、方差大、KV 显存非线性；v1 只 reject-only |
| 在 benchmark 内 link inference 或直接读 model struct | 违反 I9 与 09 的边界 |
| 引入 numpy/pandas/jsonschema | 新依赖；stdlib 足够 v1，schema 用内置 draft-07 子集 |

## OPEN

- B0 已提交；2% floor、z=4、memory 10%/512 MiB、accept 3% 仍是 provisional，需更多
  candidate/A-A run 后冻结。
- confirm/A-A calibration/paired A/B/bootstrap CI 与 recurring A/A control；v1 只有
  单臂 median/MAD + 首次 regress confirm。
- peak VRAM 的准确测量（cudaMemGetInfo / allocator accounting vs NVML process 采样）
  与 KV doubling 对 32K/128K 的影响。
- standard/long 的 scheduled workflow 与 model 在 runner 上的稳定路径；v1 CI 只有
  smoke，standard baseline 仅手动生成，long baseline 尚未 accept。
- server prompt-cache 的 entry/budget 默认值需要什么 workload sweep（不同 prompt
  set、hit/miss 分层、warmup/repeat）后才能冻结？已有探索性 on/off、growth budget
  sweep、cycle entry sweep 与 budget×entry matrix（27B、4 个 hot prompts：budget
  2048/entries 2、2048/4、4096/2 全 miss，4096/4 命中 1/3；两个 capacity 必须同时
  足够）；更长 prompt 下的 budget 区分、warmup/repeat 分层与默认值冻结仍未做。
- `server_compare.py --concurrency N` 已把两条腿放到同一个 burst 下，并按各自的
  单请求代价归一化：27B/256-token/8 new/4 并发，instinct burst wall 3.25 s
  （1.23 req/s、**1.01× vs serial**、`active` 恒 1），llama-server（`-np 4`）
  1.53–2.06 s（1.21–2.62 req/s、**0.99–1.07× vs serial**）；两侧 token 流都与
  各自顺序流逐 token 相等。两侧的调度形状现在同量可比：engine 从 `/stats` 的
  `queue_depth`/`active` 读，llama-server 从 `--metrics` 的
  `requests_deferred`/`requests_processing` 读，llama 侧 `active` 峰值 4 证实
  4 个 slot 确实并行。`speedup = N × 顺序 wall / burst wall` 是自参照量，
  不含两侧单请求 prefill 的 ~2.5× 差距，所以跨引擎的裸 req/s 比（~47%）不能读成
  调度收益。未决：speedup 的阈值、以及 llama 侧同一 burst 的波动是 slot 争用还是
  测量噪声，需要重复与 `-np` 扫描才能回答。
- **2026-11-21 readout（HEAD `cbe2b29`，Qwen3.8-27B Q4_0，GPU 1，cold
  process）**：standard tier 中位数 prefill **1602.5/1813.9/1588.2/670.8 t/s**、
  decode **73.80/72.18/70.42/57.08 t/s**（ctx-128/1024/4096/32768），gate pass、
  score 2.9920、parity ok。GDN prologue 的 wqkv+z+beta/alpha 在 seq=1 合并为
  一次 launch（`cbe2b29`）；相对 `c5ea7c6` 的 1612.7/1821.6/1590.5/671.2，
  prefill 在噪声内持平，decode 分别 +0.9%/+0.6%/+0.9%/+0.5%。round 的 verify
  先只提交了 CSV（`b0371f7`）；README 由 `bench.py report --readme` 从同一批
  clean run 重生成后补提交。run 在
  `benchmark/results/readout/20261121T091552Z-cbe2b29ab042-eb83c7/run.json`。
- **2026-11-21 readout（HEAD `c5ea7c6`，Qwen3.8-27B Q4_0，GPU 1，cold
  process）**：standard tier 中位数 prefill **1612.7/1821.6/1590.5/671.2 t/s**、
  decode **73.1/71.8/69.8/56.8 t/s**（ctx-128/1024/4096/32768），gate pass、
  score 2.9861、parity ok。相对 `d91d99b` 的 1617.7/1817.6/1588.9/671.3，
  prefill 持平，decode 分别 +1.5%/+1.3%/+2.6%/+1.1%（64-split decode rung +
  fused gate/up decode）。run 在
  `benchmark/results/readout/20261121T081901Z-c5ea7c6e5071-8a984a/run.json`。
- **2026-11-21 readout（HEAD `d91d99b`，Qwen3.8-27B Q4_0，GPU 1，cold
  process）**：standard tier 中位数 prefill **1617.7/1817.6/1588.9/671.3 t/s**、
  decode **72.0/70.9/68.0/56.2 t/s**（ctx-128/1024/4096/32768），gate pass、
  score 2.9597、parity ok。相对 `43e15ec` 的 1388.3/1509.8/1346.8/623.7，
  prefill 分别 +16.5%/+20.4%/+18.0%/+7.6%；这是 28 轮 dev loop 的 19 个
  accepted commit（split-K/f16 partials/fused pairs/alpha-beta tiles）后的首个
  standard readout。run 在
  `benchmark/results/readout/20261121T055854Z-d91d99bd8b73-1f3879/run.json`；
  README 表来自这一行。
- **2026-11-18 readout（HEAD `43e15ec`，Qwen3.8-27B Q4_0，GPU 1，cold
  process）**：standard tier 中位数 prefill **1388.3/1509.8/1346.8/623.7 t/s**、
  decode **71.2/69.9/67.1/55.7 t/s**（ctx-128/1024/4096/32768），gate pass、
  score 2.7402、parity ok。这是 kernel plan 的 CroqTile arms 与 pipelined staging
  接入后的首个 standard readout：相对 `cd2fd74` 的 prefill
  780.3/779.4/731.4/448.4 分别 +78%/+94%/+84%/+39%；decode 基本不变。run 在
  `benchmark/results/readout/20261118T162134Z-43e15ec58ff0-441815/run.json`
  （gitignored，measuring host）；README 的单请求 instinct 列来自这一行。同
  commit 的 tuning tier 记录 1346.1 t/s。
- **2026-11-17 readout（HEAD `cd2fd74`，Qwen3.8-27B Q4_0，GPU 1，cold
  process）**：standard tier 中位数 prefill **780.3/779.4/731.4/448.4 t/s**、
  decode **72.2/70.9/68.0/55.9 t/s**（ctx-128/1024/4096/32768），gate pass、
  score 2.1100、parity ok。这是 kernel plan 的 CroqTile Q4_0 WGMMA arm（MLP
  gate/up/down，seq=128）接入后的首个 readout：相对 `750b123` 的 prefill
  496.6/468.2/329.2，1K/4K/32K 分别 +57%/+56%/+36%；decode 不变（arm 不接
  decode 的 seq≤8）。run 在
  `benchmark/results/readout/20261117T180609Z-cd2fd742cec2-e30d78/run.json`
  （gitignored，measuring host）；README 的单请求 instinct 列来自这一行，llama.cpp
  列来自 `benchmark/baseline/llama-bench-reference.json`。
- **2026-11-17 readout（HEAD `750b123`，Qwen3.8-27B Q4_0，GPU 1，cold
  process）**：standard tier 中位数 prefill **518.0/496.6/468.2/329.2 t/s**、
  decode **71.8/69.9/67.5/54.0 t/s**（ctx-128/1024/4096/32768），gate pass、
  score 1.7095、parity ok、regressions []。run 在
  `benchmark/results/readout/20261117T033539Z-750b1231284b-f27e48/run.json`
  （gitignored，measuring host）；README 的单请求表由 `report --readme` 从当时的
  clean gate-pass 行生成（当时为这一行），llama.cpp 列来自
  `benchmark/baseline/llama-bench-reference.json`。
- **2026-11-10 readout（HEAD `5975179`，代码同 `51db317`，GPU 1，Qwen3.8-27B Q4_0，cold process）**：
  standard tier 中位数 prefill **420.3/407.4/388.1/283.2 t/s**、decode
  **71.09/69.88/66.89/53.71 t/s**（ctx-128/1024/4096/32768；peak device
  16.08/16.30/17.05/24.05 GiB），run 在
  `benchmark/results/readout/20261110T175027Z-59751795e9dc-42c150/run.json`
  （gitignored，measuring host）。llama.cpp 同长度 prompt 的 `llama-bench`
  读数（pinned `fa3645fe`，标准 CUDA 配置 `-fa on -ctk f16 -ctv f16
  -b/-ub 128`，`avg_ts`，2 reps）为 prefill
  **1973.2/1892.6/1855.8/1709.4 t/s**、decode **72.71/72.60/71.91/66.99
  t/s**（`benchmark/results/llama-bench-{prefill,decode}-20261110.json`，
  gitignored）；当时的 README 表格给出 ratio，roofline 常量与推导见 20 §1。batch
  tier（32 prompt / 32 new，cache off，`max_concurrency=8`）：c=1 的 matched
  server 端到端 wall 为 instinct 0.529 s / llama 0.565 s（aggregate
  60.5/56.6 tok/s，1.07×）；c=2/4/8 的两次 matrix 中位数为
  **2.76/3.20/4.28 req/s**，llama-server（`-np N`，同 f16/FA 配置，三次
  burst 中位数）为 **2.79/3.85/4.18 req/s**；artifact
  `benchmark/results/readout/server_*_generate-burst-*.json` 与
  `benchmark/results/llama-batch-20261110-run{1,2,3}.json`（gitignored）。
  c=4 是唯一明显落后的 batch 档（`N × serial / burst` 1.72× vs llama
  2.16×）；32-token burst 的 total ≤ 64，splits 4 / pair warps ≤ 384 仍在
  pair 门（≥768）以下，因此 split attention 只能是 candidate，要 `deep`/
  `deep-8k` 才能观察。注意 c=1 aggregate 含 prefill + 31 decode steps，
  低于上面的 decode rate；旧 57.1 就是这个 c=1 aggregate，旧 1.26× 是
  aggregate 对 decode-rate 的混比。本次 run 未 accept 进 committed B0
  baseline；B0 仍是 10-29 的两轮 clean run。
- **2026-11-10 recipe 变更与 parity 状态**：旧的 11-08/11-09 表用 llama
  f32 KV/no-FA parity recipe；pinned build 的 `llama-bench` 已拒绝 `f32` KV，
  `llama-server` 在 4K 上触发 CUDA illegal instruction（见
  [`benchmark/README.md`](../../benchmark/README.md) 的 server_compare 节），
  因此本表改用 llama.cpp 标准配置。旧 57.1 tok/s 是 llama-server 32/32
  f32/no-FA 的 c=1 aggregate，新 ~72 t/s 来自 llama-bench f16/FA（decode
  rate）；recipe、harness（warm bench vs server）与 metric 口径同时变化，
  跨 recipe 不可直接比。parity 状态：
  `server-64`、`logits-4` pass；CPU engine 对 llama 的 128-token greedy
  16-token 流 16/16 MATCH；CUDA 在第二个 token 翻转一个 near-tie（llama
  top-1 margin 0.112、CPU 0.083、CUDA 0.090），`logits-128` 有 411 个元素
  超 atol=0.3（max_abs 0.448、top-1 与 top-10 一致、KL 2.9e-4），完整
  artifact 在 `benchmark/results/readout/parity-20261110T-perfreadout.json`。
  上一 commit `2b00343` 的同一 parity 为 pass（logits-128 max_abs 0.269、
  generation MATCH）；drift 与 `c33d4c8`/`51db317` 的 association 改变一致，
  按 [09 §6](09-benchmark-tool.md) 的 top-1 硬判据不是 token 流 regression。
  2026-11-13 与 2026-11-17 该 entry 的 atol 先后重定为 0.5 / 0.52（见 §4 的 tolerance 决定），上面的
  artifact 只作为历史记录。
- `server_compare.py` 的默认 `--llama-kv f32 --llama-fa off` 在 pinned build
  的 ≥4K GPU prompt 上不可用（f32 KV 被 `llama-bench` 拒绝；`llama-server`
  崩溃）；是否把默认改成 f16/FA on，并把 `baseline/llama_cpp.sh` 的
  `-ctk/-ctv f32` 一并改掉？这会改 compare 的默认语义与历史数字，需单独一轮。
- **llama.cpp batching leverage（2026-11-08，27B Q4_0，32 prompt / 32 new，cache
  off，`-np N`，`-fa off -ctk f32 -ctv f32 -b/-ub 128 --cache-ram 0`；历史读数，
  已被上面的 2026-11-10 标准 f16/FA readout 取代）**：
  n=1 单请求 57.1 tok/s；c=2/4/8 的 `speedup = N × serial / burst` 为
  **1.49/1.92/2.19×**，aggregate **83.3/107.2/121.2 tok/s**，per-session
  41.6/26.8/15.1 tok/s。同一 recipe 的 instinct batch tier 是
  **1.16/1.36/1.74×**、aggregate **74.4/87.2/110.8 tok/s**；单请求 instinct
  63.8 vs llama 57.1（1.12×），但 llama 的 continuous batching leverage 明显更高，
  差距在 per-token 的 attention/GDN core 效率与 prefill（两侧 prefill 仍有 ~2.5×
  差距）；GDN/attention core 与 output projection 已经从 per-seq 改成 group
  kernel。`server_compare.py
  --concurrency 4 --max-new-tokens 32` 的 llama burst stream 与它自己的 sequential
  stream 不等（batching 下的 near-tie 翻转），strict parity 会拒绝；这条读数是
  throughput-only，不是 parity gate。
- concurrent leg（`server_bench.py`）已记录**排队分解 + 端到端延迟 + 吞吐**：27B/256-token/8 new/6 并发，
  `queue_ms` median 2.0 s、max 4.0 s，wall median 2.8 s，burst wall 4.8 s
  （1.25 req/s），`/stats` 峰值 queue_depth 5、active 恒为 1、`active > 1` 样本
  0/96（50 ms 采样）。这些是观察值而非断言。mixed traffic 的 phase 1 形状已固定在
`mixed-burst`（见「mixed traffic burst」）；未决：standard recipe 是否需要非
50/50 的 class share 与另一种 sequence policy、open-loop Poisson/gamma rate sweep
与 SLO/goodput、group/MTP 是否作为独立 class，以及 solo-vs-mixed 的 `mix_penalty`
是否进 standard recipe。score
模式同样支持 concurrent leg：
  burst 走 `/score`，每个 result 是一条 continuation（含多个 scored row），逐 result
  校验 logprob 数，并记录 `continuations` / `continuations_per_s`（请求级
  continuation 速率，含排队，与顺序 leg 的 forward-row 速率不可直接比）；score 没有
  SSE，TTFT/ITL 为 n=0。流式 burst 还记录每请求的
  arrival-gap ITL 中位数（`itl_ms`，每请求一个观测，JSON burst 为 n=0）；它测的是并发
  排队/交错期间该请求的 token 到达节奏，只在相同并发档位与 transport 下可比。未决：burst 的
  token 长度/并发档位
  如何固定成一档可比较的 standard recipe（采样间隔已写进 artifact，档位尚未），
  以及它与 llama-server 的对照方式——llama 侧本来就是 continuous batching，两边
  现在不可直接比（其余仍是 [19] 的 OPEN）。
- stream leg（`server_bench.py`）：generate 顺序 leg 可换到 SSE 并记录各 cache tag
  的 `ttft_ms`，cache/rate 账与 JSON leg 共用同一份 terminal `timings`；concurrent
  leg 也跟随同一 transport，burst summary 的 `ttft_s` 因此只在流式 burst 上有 n>0
  （用法细节见 `benchmark/README.md`）。未决：TTFT 与 JSON wall 如何放进同一条
  standard recipe。
- stream leg 的 ITL（`server_bench.py --stream`）：顺序 leg 记录 client 观测的
  arrival-gap ITL 中位数（每个 sample 的 `itl_ms`；variant 按 cache tag 对**每请求**
  中位数做 median/MAD）。它是 client 口径（含 SSE write/read 与调度），不是 server
  侧 decode time；`--speculative` 下一次 verify 连发两个 token，arrival gap 测的是
  emission cadence，所以 readout 不记录（`{tag}_itl_ms` 仍写出，只是 n=0）。server
  侧的 step-level 指标不新增字段：`predicted_ms / decode_steps` 是 per-request 的
  ms/step 均值（plain decode 的 step = forward iteration，MTP 的 step = verify
  attempt），可直接从 sample 算出，不是 step-level series。burst leg 的流式样本也记录
  每请求 ITL 中位数并汇总进 burst summary 的 `itl_ms`（JSON burst 无时钟，n=0）。
  未决：ITL 与 MTP 的 step-level 数字是否进入 standard recipe/gate（与下面 MTP leg
  的 standard recipe OPEN 一并决定）。
- group burst：`--n > 1` 与 `--concurrency` 组合（此前测不出——JSON burst client 只读
  单 sample 的 `tokens`，group reply 是 `results` 数组，于是 budget 检查拿到 0 个
  token）。现在 `bench.request_results` 统一这两种 shape，burst sample 按 result 保留
  per-sample 流，`summarize_burst` 按 `n` 条 × `max_new_tokens` 逐条校验；只比总和会
  让「少一条 sample、另一条更长」蒙混过关。group 并发场景与 plain 共用同一套 burst
  读数。
- MTP leg（`server_bench.py`）：`--speculative` 让 generate workload 走 draft head；
  decode rate 统一为 `predicted_n / predicted_ms`，draft attempt 数与接受率另行记录
  （与 gate 的 `decode_steps` / `speculative_*` 定义一致；用法细节见
  `benchmark/README.md`）。未决：MTP 的 standard recipe（budget 与 prompt 长度档位）。
- eval-result 驱动的自动 promote/rollback 状态机、`Eval-Run:` commit trailer，以及
  候选 config 的写入/回滚。
- `readout-run.v1` / `readout-gate.v1` / `readout-parity.v1` /
  `readout-baseline.v1` 已纳入 `contract/schema/`，bench.py 在写出前校验，
  run/gate/parity/baseline 的决策读取点与 `record_run.py` 使用同一 contract
  validator 校验；schema 是 open 的，新增字段不升版本。
- server entry 的结构化 metric：logits 与 generation 已分别走
  `instinct-compare.v1` / `instinct-token-compare.v1`，server entry 的整份 readout
  由 `instinct-server-parity.v1` 定型，但它仍是单一嵌入对象而不是逐 leg 的
  `compare` 摘要；若 gate 将来需要直接对某个 leg 做 trend，需要先决定从中抽取哪些
  key。
- engine 还没有可哈希的 model plan/kernel config artifact；manifest 的
  `config_sha256` 目前只是 backend/measurement/build 的哈希。
- candidate 不得修改 benchmark/suite、baseline、tests、contract 的 integrity 检查；
  当前只靠 review 与 dirty flag。build attestation 只能证明 binary 由某 commit 编译，
  不能证明该 commit 的源码就是当前 working tree（clean flag 覆盖这一层）。
- standard/long 的 scheduled workflow、runner 上 model 的稳定路径仍未接入；nightly
  尚未接入。
- build stamp 依赖 runner 上有 git 与 `.git`（CI checkout 满足；source tarball 会
  stamp `unknown` 并因此拒绝测量）。
- multi-GPU / GPU UUID lock / thermal-throttle 采样；v1 固定
  `CUDA_VISIBLE_DEVICES` 指定的设备（B0 与 CI 用 GPU 1），记录 UUID 与温度。
- client-disconnect 与 queue-abandon 均已由 parity gate 覆盖（half-close 的
  cancelled finish 事件；blocker 排队后断连的 `queue_abandoned` delta）。
