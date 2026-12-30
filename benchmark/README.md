# benchmark/

外部基线与竞品测量。**不是**单元测试。所有依赖 llama.cpp 的数值对比也在这里，
`inference/` 不依赖任何外部引擎。

| 目录 | 内容 |
|---|---|
| `include/benchmark/` + `src/` | `instinct_benchmark`：`compare.h`（bitwise/tolerance）、`reference.h`（ggml reference ops） |
| `tool/` | `benchmark-tool` CLI + `llama-logits`（reference dump backend） |
| `tests/` | reference 自身的标量校验（`benchmark.reference`） |
| `compare_logits.sh` | 端到端 last-token logits parity workflow |
| `compare_generation.sh` | 端到端 greedy generation（token 流）parity workflow |
| `parity_common.sh` | 两个 parity workflow 的共享 preamble |
| `compare_throughput.sh` | matched-protocol engine vs llama.cpp throughput 对比 |
| `suite/suite.v1.json` | versioned readout suite（smoke/standard/long、parity prompt） |
| `suite/server-suite.v1.json` | serving scenario catalog（scenarios + named tiers，workload 数据化） |
| `harness/bench.py` | 单文件 stdlib readout：run / accept / gate / report / parity |
| `harness/server_bench.py` | exploratory HTTP server readout（generate/score、stream/TTFT、MTP、cache sweep、timing/rate） |
| `harness/server_suite.py` | serving catalog 的 typed model/loader 与共享 request-shape 规则 |
| `harness/server_matrix.py` | 按 `server-suite.v1.json` 的 tier 跑一组 serving-mode 场景（json/stream/group/speculative/score，可选并发） |
| `harness/server_matrix_report.py` | 把 matrix artifacts 按 set/scenario/cache 汇总成一张跨模型对比表 |
| `harness/server_compare.py` | exploratory server parity/throughput vs `llama-server`（token-ID、greedy） |
| `harness/server_baseline.py` | OpenAI-compatible baseline（vLLM/SGLang）burst throughput + memory readout |
| `harness/server_pareto_report.py` | 把 matrix/compare/baseline readout 归一化成 memory-vs-throughput Pareto 表 |
| `harness/server_parity.py` | CI gate：server `/generate`（JSON/SSE/speculative±SSE）与 `/score` 对 CLI raw dump 的 parity |
| `harness/kv_cache_bench.py` | paged KV exact-hit clone / suffix hit / cold prefill / cold decode A/B，写 `benchmark/readout/kv-cache.csv` 并重写 `README.md` 的 `kv-cache-readout` 表 |
| `harness/cache_retention*.py` | E3 ancestor-closed policy replay、原始时间线 fixture 与 idle GPU 搬运/prefill 校准；实验口径与结果见 [cache-retention.md](cache-retention.md) |
| `harness/cache_retention_24g.py` | 24G cap 下单个固定 pressure point，main 与 host extent 的真实 engine A/B，检查输出一致性和 host promotions |
| `harness/cache_retention_warm_suffix.py` | E1：24G cap、32K prefix + 1K fresh suffix，resident 与四 task pressure 的新增计算/取回时延校准 |
| `baseline/` | 竞品与 engine 基线：`llama_cpp.sh`、`instinct.sh`（manual smoke）与 committed readout baseline |
| `results/` | 输出，gitignored |

## llama.cpp 依赖

`llama.cpp` 是本 module 的固定依赖，由脚本获取并编译，不入库。commit 固定在
`llama_cpp.ref`：

```bash
benchmark/setup_llama_cpp.sh            # 按 llama_cpp.ref 拉取并构建，CUDA=1
benchmark/setup_llama_cpp.sh <git-ref>  # 临时覆盖 ref
BUILD=0 benchmark/setup_llama_cpp.sh    # 只拉源码；默认 build 编译 ggml，E2E 时再编译 llama
SERVER=1 benchmark/setup_llama_cpp.sh   # 额外构建 llama-server（server_compare.py 需要）
```

commit 记录在 setup 输出与每次结果的 `.meta.json` 中。

## Performance readout

`benchmark/harness/bench.py` 是 v1 的 performance readout（analysis 见
[`docs/design/19-perf-readout.md`](../docs/design/19-perf-readout.md)）。它只以
subprocess 调 CLI 与 parity 脚本，不 link `inference/`；measurement 写
`benchmark/results/readout/`，baseline 由人显式 accept 后提交。

```bash
# 一次 smoke（约 25 s，model load 后两个 context bucket × 3 reps）
python3 benchmark/harness/bench.py run \
  --tier smoke \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --cli build-cuda-release/inference/instinct-cli --backend cuda

# 对照 committed baseline 并裁决；回归时自动补一次 confirm run（只多跑失败 case）
python3 benchmark/harness/bench.py run ... \
  --baseline benchmark/baseline/expected-h800-qwen38-q4_0.json

# 两次 clean run 接受为某个 tier 的 baseline（tier 从 run 推断；人工 review 后提交）
python3 benchmark/harness/bench.py accept \
  --run <run1.json> --run <run2.json> \
  --baseline-id h800-gpu1-qwen38-q4_0 \
  --out benchmark/baseline/expected-h800-qwen38-q4_0.json

# 历史趋势；--csv 另存 wide CSV（每 run 一行），--readme 用最新 clean
# gate-pass standard 行 + committed llama reference 重写 README 的 marked 表
python3 benchmark/harness/bench.py report \
  --baseline benchmark/baseline/expected-h800-qwen38-q4_0.json \
  --csv perf-read-out.csv \
  --readme README.md
# 选择规则：最新 clean（dirty=false/status=ok）standard run + gate pass +
# parity ok；带 --baseline 时还要求 baseline_id/tier digest 匹配。
# --readme-run <run_id> 只在该集合里指定 run；--llama-reference / --serving-reference
# 换参考 JSON（默认 benchmark/baseline/{llama-bench-reference,serving-readout}.json）

# parity（需要 build-bench E2E + engine build；RSI promotion 必跑）
python3 benchmark/harness/bench.py parity --model <gguf> \
  --engine-build build-cuda-release --bench-build build-bench \
  --out benchmark/results/readout/parity.json
```

- suite cells：smoke = ctx-128/1024；standard = smoke + ctx-4096/32768；long 再加
  ctx-131072。tier 的 `promotion` 与 case 的 `gate`/`promote` 存在 suite JSON 中：
  smoke 永不 promotable，ctx-128 只 trend，128K 只 reject-only。
- measurement 是 cold process（每个 rep 新进程，model load 不计时）；每个 case 保留
  per-rep samples，gate 用 median 与 MAD 的 per-bucket band（z=4、1% floor；VRAM
  10%/512 MiB）。process VRAM 用 NVML 采样，避免 `nvidia-smi` fork/exec 扰动。
- measurement 前用 NVML 枚举所选 GPU 的 compute processes；有其它进程时 exit 5，
  NVML 无法枚举时 exit 3，每个 rep 前再查一次。`gpu_preflight` 写入 run.json，
  bypassed/unknown run 不能被 accept。`--allow-busy-gpu` 只用于人工诊断。
- `run --baseline` 拒绝 dirty tree、suite/model/backend/build/GPU fingerprint 不匹配的
  run；首次回归自动补一次 confirm run，两次都回归才失败。离线 `gate` 只接受显式
  `--confirm-run`。
- engine binary 自报 build commit：`inference/cmake/build-stamp.cmake` 在每次 build 时
  把 `git rev-parse HEAD` 与 tree 是否 clean 写进 generated header，
  `instinct-cli/instinct-server --build-info` 按
  [`contract/schema/instinct-build.v1.json`](../contract/schema/instinct-build.v1.json)
  打印 `commit`/`dirty`，`bench.py` 只读这一份 versioned contract。`run`/`parity` 在
  测前就拒绝「binary 的 commit 不是当前 HEAD」或「clean tree 上出现 dirty binary」；
  gate/accept/confirm 在读取 `run.json`/`parity.json` 的边界统一复核。因此忘记
  rebuild 的旧 build tree 不会被当成 HEAD 的读数入库。
- CLI `--tokens-file` 读 binary little-endian int32；`--benchmark-json` 按
  [`contract/schema/instinct-benchmark.v1.json`](../contract/schema/instinct-benchmark.v1.json)
  直接写 CLI timing，避免解析文本与长 prompt 的 `MAX_ARG_STRLEN`。
- run manifest 由
  [`contract/schema/run-manifest.v1.json`](../contract/schema/run-manifest.v1.json)
  校验；accept 只接受覆盖整个 tier 的 measure run。`run.json` / `gate.json` /
  `parity.json` / `baseline.json` 由 `contract/schema/readout-{run,gate,parity,
  baseline}.v1.json` 在写出与决策读取时校验，`record_run.py` 通过同一 contract
  validator 复核。
- logits 与 generation parity entry 都带结构化 metric：两个脚本把
  `PARITY_JSON_OUT` 转发给 `benchmark-tool`，分别产出
  [`instinct-compare.v1`](../contract/schema/instinct-compare.v1.json)
  （mismatches / max_abs / max_rel / KL / top-1 margin / top-k overlap）与
  [`instinct-token-compare.v1`](../contract/schema/instinct-token-compare.v1.json)
  （tokens / expected_tokens / matched_prefix）。`bench.py parity` 按 kind 选
  schema 校验后写进 entry 的 `compare`；pass entry 缺报告、schema 不合法或 verdict
  与 exit code 不一致都让 entry 变 error，而不是静默退回「只看 exit code」
  （已 fail 的 entry 保留原始原因）。
- `bench.py run --handoff-out FILE` 写 `instinct-handoff.v1`
  （[schema](../contract/schema/instinct-handoff.v1.json)）：run/gate 路径、
  run_id 与 gate status——只记调用方推不出来的东西。`rsi/inference/loop.py` 用它
  定位本次 run 的产物，不再 glob 结果树，因此同一 results root 上的其它 run 不会
  被误认。
- harness 自身有 stdlib unit tests：`python3 benchmark/harness/test_bench.py`（也由
  顶层 `ctest` 的 `benchmark.harness` 运行，不依赖 benchmark/llama.cpp build）。
- 同一份 harness 的**端到端**模式也已进顶层 `ctest`：`benchmark.server-parity-e2e`
  跑 `server_parity.py --engine-build <build-dir> --backend cuda --prompt-tokens 16
  --max-new-tokens 8`（ephemeral port、短 greedy 预算；实测 43–47 s 含模型加载），
  `INSTINCT_TEST_MODEL` 未设置时 harness 自己打印跳过原因并 exit 77（suite 的
  skip code），无模型 CI 保持绿。它跑的是**被测 build 树**里的 server/CLI，因此不会
  读到另一份陈旧 binary（这正是 `--engine-build` 默认值 `build-cuda-release` 的陷阱）。
- B0 baseline 已由两次 clean run accept：`smoke` 与 `standard` 两个 tier 都在
  `baseline/expected-h800-qwen38-q4_0.json`（H800 GPU 1，2026-10-29；GPU 0 常驻外部
  `xinfer`）。
- CI 的 GPU job 在 unit tests 后先跑 parity（`bench.py parity`，对照 llama.cpp
  的 logits 与 greedy token 流），再把 parity 结果传给 smoke readout + gate；main
  blocking，PR advisory，artifact 上传 `benchmark/results/readout/`。模型路径见 19 §6。
- 当前 baseline（中位）：smoke 128/1K prefill 371.9/362.2 t/s、decode
  62.14/57.88 t/s；standard 1K/4K/32K prefill 361.0/332.2/190.9 t/s、decode
  57.82/43.77/13.48 t/s。

### Server prompt-cache workload readout

`benchmark/harness/server_bench.py` 是探索性 server readout（不是 gate）：启动
`instinct-server` 后先读它的 `/model`，`--continuations` 以读回的
`max_score_continuations` 为界（harness 不再持有副本；该上限与 cache 配置无关，所以
第一个 variant 的 server 就是权威来源，不为探测再付一次 model load），再用
repeat/alternate/cycle/growth prompt 负载发 HTTP POST
`/generate`（`--mode score` 时改发 `/score`，token list 放 body，避开 64 KiB header
限制；`--stream` 时 generate 顺序 leg 改走 SSE，见下），逐请求读取 `/stats` delta，并按 gate 同一条规则
（`bench.reuse_covered`）校验 response 的 `prompt_n + cache_n` 与这条请求自己造成的
reuse——`0 + 0` 不再合法，否则该 sample 会被打上 tag 并用 0 拉低 prefill 中位数。每个
variant 同时记录 server 进程树的 `peak_device_bytes`（NVML 每 100 ms 按 PID 聚合，含
descendant 进程）与 `max_rss_kb`（`/proc` VmHWM/VmRSS，约 100 ms 采样）；采样从
server `/model` 就绪后开始、请求结束后再取一次快照。样本
分成 exact hit / prefix hit / miss / uncached / ineligible（ineligible 表示 prompt
超过 effective cache budget，服务器不尝试缓存）。cache 分辨率：budget axis 来自
`--cache-budgets`，否则 `--cache-tokens`（默认 32768），两者不能同时给出；entry
axis 来自 `--cache-entries`，否则 server 默认值（8）。两个 axis 同时给出时跑
budget × entry **matrix**，单值 axis 就是固定一档。`--compare-cache` 保证最终至少
有一档 cache disabled，等价档（任一 cap 为 0）只起一次 server。`cycle` pattern 用
`--hot-prompts` 个不同 prompt 循环，校验每个请求的 hit/miss tag
（`min(entries, budget / prompt_len)` 决定能否同时放下所有 hot prompts；evictions
只记录）。结果写 `benchmark/results/readout/`，不参与 committed baseline；多热
workload 的 budget 区分仍是初步的。readout 顶层的 `server_model` 是第一个 variant 的
server 在测量时回报的 `/model` 原文（context/vocab、caps、mtp、chat、build），readout
因此自描述它所测量的 serving shape：跨模型、跨 serving mode 的读数可以回查 workload
是否落在当时声明的范围内。跑 workload 前按 `/model` 的 request bounds 预检：generate
校验最长 prompt + `max_new_tokens`（`n` 逐 sample 独立，不乘）与 `n <= max_samples`，
score 校验 prompt + continuation - 1（最后一个 token 不消费）与 batch body 的
`max_body_bytes`；超出即 usage error，不会先发出请求再逐条收到 400/413。`/model` 缺
这些字段（含 `context_length`、`max_score_continuations`）按 regression 退出，因为
它们是 server 的契约。各 variant 的 `/model` 必须一致（cache spec 是唯一的
per-variant argv 差异，且 `/model` 不含 cache 字段），显式传入的 `backend`/
`prefill_chunk`/`max_concurrency`/`max_queued` 必须与回报一致，否则以 regression 退出。

`--stream` 把 generate 的两条 leg（顺序与并发）都换到 SSE（`bench.instinct_stream`）：
terminal event 带同一份 `timings`，所以 cache tag 与 rate 计算和 JSON leg 完全共用；
每个 sample 额外记录 `ttft_s`，variant 汇总增加各 tag 的 `ttft_ms`（median/MAD），readout
顶层 `stream` 字段随之为 true。SSE client 还记录每个 token 的到达时刻
（`token_times`），顺序 leg 的每个 sample 记录请求内 arrival-gap ITL 中位数（`itl_ms`），
variant 按 cache tag 对**每请求**的中位数做 median/MAD（`{tag}_itl_ms`，n = 有该测量的
请求数），与其它 per-tag 统计同口径。ITL 是 client 观测值（含 SSE write/read 与调度），
不等于 server 侧 decode time；`--speculative` 一次 verify 连发两个 token，arrival gap
测到的是 emission cadence，因此不记录（step-level 看 sample 里的
`predicted_ms/decode_steps`）。burst leg 的流式样本也记录每请求 ITL 中位数并汇总进
burst summary 的 `itl_ms`（JSON burst 无时钟，n=0）；burst 不保留逐 token 时钟本身。两条 leg 都发 `eos=-1`，所以每条 generate response 必须
恰好跑满 `max_new_tokens × n`（timings 的 `predicted_n`），stream 的 finish 还必须是
`max_tokens`，否则该 sample 描述的是另一个 workload。burst 的 TTFT 见下面的
concurrent leg 段。
限制：服务端不支持 `stream` + `n>1`，所以 `--stream` 只允许 `--n 1`；`--mode score`
没有 stream。

`--speculative` 让 generate workload 走 MTP（`speculative=1`，要求 greedy
`--n 1` 且 `--max-new-tokens >= 2`——单 token 预算不会进入 draft loop）。server 是否带
draft head 由 `/model` 的 `mtp` 决定：缺失或不是 boolean 以 regression 退出，显式
false 以 usage error 退出（与 gate 同一读法）。每个 sample 记录
`speculative_drafts` / `speculative_accepted`，variant 汇总两者之和与
`speculative_accept_rate`（accepted/drafts），并校验 `decode_steps == drafts`。decode
rate 统一用 `predicted_n / predicted_ms`（token 速率，跨 mode 可比；MTP 的 attempt
数单独记录）。不能与 `--concurrency` 同用（burst readout 不记录 draft 工作，而 MTP 走
serial driver，并发只会测到排队）；可与 `--stream` 同用（speculative-stream）。

`--concurrency N`（generate 或 score）在顺序 leg 之后加一条 **concurrent leg**：N 个请求
在同一个 barrier 后同时发出，另起一条连接每 50 ms 采样一次 `/stats`。它同时记录
三件事：每个请求的 **wall**（端到端延迟）与 **queue_ms**（admission→executor start
的排队分解）、整个 burst 从 barrier 释放到最后一个完成的 **wall / req/s**，以及
`/stats` 观察到的峰值 `queue_depth`、`active`、`active > 1` 的样本数。`--mode score`
时 burst 走 `/score`（JSON），每个 result 是一条 continuation（含
`--continuation-tokens` 个 scored row），逐 result 校验其 logprob 数，并记录
`continuations` / `continuations_per_s`（请求级 continuation 速率，包含排队；与顺序
leg 的 scored-fwd forward-row 速率口径不同）；score 没有 SSE，因此 burst
无 TTFT/ITL（n=0）。`--stream` 时
burst 走 SSE，因此多记一项 burst **TTFT**（`ttft_s`，`median/MAD/n`；JSON burst 无
到达时钟，记 `n=0` 而不是编一个数——但它是 client 侧到达时钟，多个 SSE 线程共享 GIL，
与顺序 leg 的 `{tag}_ttft_ms` 只宜同 transport 内比较）。同一 transport 下每个 burst
sample 还记录请求内 arrival-gap ITL 中位数，burst summary 汇总为 `itl_ms`（每请求
一个观测，`median/MAD/n`；JSON burst `n=0`）。它测的是 N 个请求排队/交错期间该请求的
token 到达节奏，不是 server 侧 decode time；与 TTFT 一样，只在相同 `--concurrency`
与 transport 下可比。每条 burst reply 的 token 数
必须等于该请求的预算，否则该 burst 描述的是另一个 workload。预算按 **result** 校验：
plain 请求 1 条 `max_new_tokens`，`n > 1` 的 group 必须回 `n` 条、每条 `max_new_tokens`
（`bench.request_results` 同时认单 result 与 `results` 两种 shape；只比总和会让"少一条
sample、另一条更长"混过去）。当前单 FIFO
executor 的预期读数是：一个请求立刻开始，其余 `queue_ms` 按整段 generation 递增，
`queue_depth = N−1` 而 `active` 恒为 1、`active > 1` 样本为 0。这些是**观察值，不是
断言**——`queue_ms` 只是分解项，batching 可以压低它而端到端延迟与吞吐各自变动，
所以三者都记录，别把 queue_ms 当唯一指标。burst 用独立的 token 区间
（`BURST_PROMPT_START`），保证不会命中顺序 leg 的 prefix cache；`--concurrency` 上限
16，因为更宽的 burst 会被 503 拒掉，读出来的就不是排队。区间起点可用
`--burst-prompt-start` 覆盖（suite 里是 tier workload 的可选 `burst_prompt_start`），
给 prompt 深到默认区间装不下的 tier 用：N 条 prompt 需要
`N*(prompt_tokens+1)` token 的跨度，跨过 `vocab_size` 的 preflight 会 fail closed。

```bash
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 1024 --requests 4 --pattern alternate --compare-cache

# 增长型 prompt：每次追加 1024 token，验证 prefix writeback
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 1024 --suffix-tokens 1024 --requests 4 \
  --pattern growth --compare-cache

# 同一 workload 扫 cache budget（0/4K/8K/32K）
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 1024 --suffix-tokens 1024 --requests 4 \
  --pattern growth --cache-budgets 0,4096,8192,32768

# 4 个 hot prompt 循环，扫 entry 上限（1/2/4/8）
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 1024 --requests 6 --pattern cycle --hot-prompts 4 \
  --cache-entries 1,2,4,8

# budget × entry matrix（2048/4096 × 2/4）
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 1024 --requests 6 --pattern cycle --hot-prompts 4 \
  --cache-budgets 2048,4096 --cache-entries 2,4

# server 侧 timing/rate（decode rate 需要 max_new_tokens >= 2）
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 1024 --requests 4 --max-new-tokens 8 \
  --pattern alternate --compare-cache

# stream leg：TTFT + decode rate（n=1）
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 1024 --requests 4 --max-new-tokens 8 \
  --pattern alternate --compare-cache --stream

# MTP leg：draft attempts / accepted / accept rate（greedy n=1）
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 1024 --requests 4 --max-new-tokens 8 \
  --pattern alternate --compare-cache --speculative

# 并发 leg：6 个请求同时发出，读排队（不是吞吐）
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 256 --requests 3 --max-new-tokens 8 --concurrency 6

# streamed burst：并发请求同样走 SSE，readout 多记 burst TTFT
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 256 --requests 3 --max-new-tokens 8 --concurrency 6 \
  --stream

# verifier 侧：/score（2 个 16-token continuation）
python3 benchmark/harness/server_bench.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --mode score --prompt-tokens 1024 --requests 4 --pattern alternate \
  --compare-cache --continuations 2 --continuation-tokens 16
```

2026-10-29 H800 GPU 1 的 27B smoke（1024-token base、4 个 alternate 请求）：
cache=0 uncached median 2.85 s；cache=32768 时 hit median 0.012 s、miss median
2.87 s、hit rate 0.5。增长型（1024→2048→3072→4096，suffix 1024）：
cache=0 uncached median 7.46 s；cache=32768 prefix hit median 3.19 s，miss 2.89 s，
hit rate 0.75，且每个 prefix hit 的 `reused_tokens` 必须等于上一轮 prompt 长度
（harness 会校验 writeback）。growth 的 hit/miss 样本长度不同，median 只用于观察
on/off 趋势；逐请求时间在 JSON `samples` 里。hit 与 miss 分开统计，不把两者混成一个
median；该 readout 不作为 regression 判据，也不足以单独决定 entry/budget 默认值。
2026-10-29 的 growth budget sweep（1024 base、suffix 1024、4 请求）：0 → uncached
median 7.36 s；4096/8192/32768 均为 prefix hit 3.18 s、miss 2.88 s、hit rate 0.75。
该链只要求 cache 能放下上一轮 prompt，因此三档 budget 无差异；更长 prompt / 多热
入口的 sweep 才能区分 8K 与 32K。
2026-10-29 的 cycle entry sweep（1024-token × 4 个 hot prompt、6 请求、budget
32768）：entry 1/2 → 全 miss、hit rate 0、evictions 5/4；entry 4/8 → 4 miss + 2 hit、
hit rate 0.333、evictions 0。entry 上限低于 hot prompt 数时 LRU 在命中前就逐出，
符合预期；harness 会按 hot prompt 数与 capacity 校验每个请求的 hit/miss tag。
2026-10-30 的 cycle budget × entry matrix（4 hot prompts、6 请求）：
budget 2048/entries 2、2048/4、4096/2 均全 miss（hit rate 0、evictions 4）；
4096/4 为 4 miss + 2 hit（hit rate 0.333、evictions 0）。2048 的 budget 放不下
4 个 1024-token prompt，entry 加到 4 无帮助；4096 下 entry=2 仍不够。这四个点与
`min(entries, budget / prompt_len)` 一致；两个 capacity 必须同时足够。
2026-10-29 的 server timing readout（1024 prompt、8 new tokens、4 个 alternate 请求、
`--compare-cache`）：cache=0 时 uncached prefill **363.5 t/s**、decode **57.0 t/s**；
cache=32768 时 miss prefill **360.3 t/s**（含 cache fill 与 clone，是 lower bound）、
decode 57.0 t/s，hit decode 57.1 t/s。rate 来自 `/generate` 返回的 request-level
`timings`（`prompt_n` / `cache_n` / `prompt_ms` / `predicted_n` / `predicted_ms` /
`decode_steps`）：prefill t/s 用 `prompt_n / prompt_ms`，只统计 uncached/ineligible
（纯 prefill）与 miss（fill 主导的 lower bound）；hit 只 clone、prefix 的 reused
tokens 未 forward 且时间混有 clone/store，分母不匹配因此不报。decode t/s 用
`decode_steps / predicted_ms`，step 数由 server 直接给出（正常结束的最后一个采样
token 不再 forward，cancelled/speculative 由 driver 计数）。这些值与 CLI baseline
的 1K prefill 361–362 t/s、decode 57.9 t/s 对齐；`n>1` 的 `timings` 是 request-level
总和（predicted_n/predicted_ms/decode_steps 跨 sample 累加），uncached n>1 的
prompt_ms 还含一次 group clone。
2026-10-30 的 score readout（1024 prompt、2×16-token continuations、4 个 alternate
请求）：cache=0 uncached prefill **363.3 t/s**、scored-fwd **124.9 t/s**；
cache=32768 miss prefill **360.2 t/s**、scored-fwd 124.4 t/s，hit scored-fwd
125.0 t/s。scored-fwd 用 `forwarded_n / scored_ms`（`forwarded_n` 由 server 返回，
是实际送进 `forward_all_logits` 的 row 数；`scored_n` 含每个候选第一个直接由
prompt logits 打分的 token；`scored_ms` 不含 logsumexp），因此它是 forward-row
rate，不是 token throughput，也不可与 generate 的 decode t/s 直接比较。

2026-11-05 的 serving matrix（27B Q4_0、CUDA、H800 PCIe / `CUDA_VISIBLE_DEVICES=1`、
repo commit `0f7181bc`、server build `e5cda879`；workload 为 1024 prompt / 8 new /
4 requests、cache 0+32768、每场景 `CONCURRENCY=4`、`MAX_CONCURRENCY=2`——即后来固化的
`server-suite.v1.json` standard tier；exploratory 快照，非 baseline）：
- generate JSON/SSE：decode **64.4–64.7 t/s**（各 cache tag），uncached prefill
  **359.8 / 356.0 t/s**，SSE ITL 顺序 **17.1 ms** / burst **34.2 ms**；TTFT miss
  **2.9 s** / hit **28 ms**；burst **0.33 req/s**，queue median **3.0–3.2 s**，
  peak active **2**。
- group（`n=2`）：decode **60.1–60.5 t/s**；burst **0.31 req/s**，queue median **3.4 s**。
- speculative（greedy MTP）：decode **23.6 t/s**（对照 plain 64.4 t/s；结论见
  [11](../docs/design/11-prefill-forward.md)）。
- score（2×16-token continuations）：scored-fwd **124.0–124.8 t/s**；burst **0.31 req/s**、
  **0.6 continuations/s**，queue median **4.8 s**，peak active **1**。
- cache：alternate 请求下 hit rate **0.5**；hit 只省 prefill（TTFT 见上），decode 不变。

`benchmark/suite/server-suite.v1.json` 是 serving readout 的版本化 scenario catalog：
`scenarios` 定义每个场景的请求形状（mode、stream、`n`、speculative、continuations、
burst concurrency），`tiers` 给每档**完整 measurement recipe**（prompt/new-token/
requests/cache budgets/cache entries/max concurrency/max queued/prefill chunk/
pattern，以及 cycle/growth 的参数）与要跑的场景列表；`default_tier` 也在 catalog
里。`benchmark/harness/server_matrix.py --model <gguf> [--tier <name>] [--list]` 按
catalog 执行；CLI 只传 infra（model/server/suite/out-dir/stamp/python），workload
语义全部来自 suite 数据，`--list` 不需要 `--model`。speculative 排在每个 tier 的最前，
模型没有 draft head 时只付一次 load。每个场景写一个 `instinct-server-readout.v3`
artifact，并各自带完整的 cache 档位（重复测量 prefill/cache 段，换取 per-mode 的
cache 对照）；artifact 在 `--spec-digest` 下记录它实际执行的 resolved recipe
digest。set-level provenance（code/hardware/build）只探测一次，写入
`<prefix>.provenance.json` 并由每个 child 复用。`<prefix>.meta.json` 是
`contract/schema/server-matrix.v1.json` 描述的 closed manifest：记录 suite
id/version/schema/file_sha256、`tier_digest`（该 tier 有序 scenario digest 的
canonical digest）、tier、workload、attempted scenarios 与每个 scenario 的 digest、
provenance 与 `running`/`complete`/`failed`（含信号中断），partial 矩阵不会被误读成
完整数据。suite 形状由 `contract/schema/server-suite.v1.json` 校验（含
`minProperties`/`uniqueItems`），mode 语义由 `server_suite.request_shape_errors` 与
`server_bench` CLI 共用同一实现；JSON 读取统一拒绝 duplicate key。每个 scenario
digest 只覆盖它实际执行的 workload 字段（mixed burst 不含 sequential leg 的
`requests`/cache sweep/pattern），所以未被消费的 knob 不会改动 digest。matrix 只向
child 传 `--suite/--tier/--scenario` 与 infra（model/server/out/provenance/
`--spec-digest`）；`server_bench` 自己从同一 catalog 解析 recipe，并对传入的
`spec_digest` 做 cross-check——catalog 是测量语义的唯一来源，driver 不再翻译第二套
argv。格式选择记录在 [19](../docs/design/19-perf-readout.md)。它不是 baseline（没有
committed 期望值）。

`benchmark/harness/server_matrix_report.py <prefix.meta.json> ...` 把一组（可跨
模型/commit 的）矩阵 artifact 汇总成一张表：每行是
一个 (set, tier, scenario, class, cache variant)，`set` 带模型名，`tier`、`digest` 与
`commit` 列分别记录档位、`tier_digest` 前 8 位和短 sha（dirty 以 `+` 标记）；rate
列读 artifact 自带的 metric descriptor（`rate_key`/`rate_label`/`unit`），区分
`decode:`（tokens/s）与 `scored-fwd:`（forward rows/s），per-tag 中位数保留为
`tag=value`；burst 列只出现在该 scenario 的第一个 variant 行（burst 是 cold
workload，与该 variant 的 cache 配置无关），给出 req/s、queue、ITL 与
`continuations_per_s`。非 complete 的 set、complete 但缺 artifact 的 set、跨 set 的
`tier_digest` 不一致，以及 artifact 的 `spec_digest` 与 manifest 记录不一致都会打
warning。`mixed-burst` scenario 是 phase 1 的 mixed readout：closed-loop burst 的
每个 request 属于 catalog 声明的 traffic class（`name`/`kind`/`share`/
`prompt_start`），`sequence: weighted` 的 smooth weighted round-robin 把 class
展开成 `dispatch` 并写进 artifact，artifact 按 class 报 n/median/MAD/queue 与该
class 自己的 counter，report 的 `class` 列对单 class scenario 就是其 mode、对
mixed 就是 class name；weights、open-loop arrival 与 SLO/goodput 仍未做。

`--tier batch` 是固定的 c=2/4/8 decode 读数：32 prompt / 32 new、cache off、
server `max_concurrency=8`，scenarios `generate-burst-2/4/8` 的
`burst_concurrency` 分别为 2/4/8；report 的 burst 列直接比较 group width 下的
req/s 与 `peak_active`。它测的是 batching 的**执行**收益，不替代 standard 的
cache/pattern 读数。

`--tier batch-sweep` 把候选批次档位扩到 c=2/4/8/16/32/64（32 prompt / 32 new、
cache off，server `max_concurrency=64`、`max_queued=64`），覆盖比 c=8 更大的
batching 场景。`--probe-max-batch` 先探测当前 device+model 在候选档位里最大可支持的
batch：用 tier 的最大候选宽度启动一个 server，对候选 `burst_concurrency` 做二分
probe，每个请求都必须完成 `max_new_tokens`；支持的最大档位以下的 scenario 才运行，
探测结果写进 manifest 的 `batch_probe`（`max_batch` 与 `tested` 逐档证据）。该 flag
只接受 plain generate burst 的 tier。`--max-batch N` 在已知上限时直接过滤 scenario、
不启动 probe server；两者互斥，实际过滤上限都会写进 manifest 的 `batch_limit`。
`--readme PATH` 在整个 tier 跑完后，用 burst 读数重写该 README 中
`serving-batch` begin/end 标记块里的表格，表头记录 tier、stamp、commit 与
`batch_limit`。

<!-- serving-batch:begin -->
Auto-generated by `server_matrix.py --readme` · tier `batch-sweep` · stamp `52b87ac` · commit `52b87aca40a2` · batch limit `16` · single run per cell, no repeat statistics.

| c | burst req/s | burst wall median (s) | queue median (ms) | peak active | per-stream decode t/s | uncached prefill t/s | peak VRAM (GiB) | max RSS (MiB) |
|---|---|---|---|---|---|---|---|---|
| 2 | 4.87 | 0.41 | 10.2 | 2 | 97.7 | 1513.1 | 15.93 | 15526 |
| 4 | 7.78 | 0.51 | 0.3 | 4 | 97.4 | 1517.5 | 16.30 | 15525 |
| 8 | 10.71 | 0.75 | 22.0 | 8 | 97.4 | 1496.4 | 16.99 | 15530 |
| 16 | 11.41 | 1.40 | 2.4 | 16 | 97.4 | 1511.3 | 18.43 | 15539 |
<!-- serving-batch:end -->

### Server parity/throughput vs llama-server

`benchmark/harness/server_compare.py` 是探索性 readout（不是 gate；阈值仍未定，
见 19 的 OPEN），但 readout 形状是 contract：写出前按
[`contract/schema/instinct-server-compare.v1.json`](../contract/schema/instinct-server-compare.v1.json)
校验，`schema` 字段接受任意 `instinct-server-compare.vN`，与其它 readout 的版本轴
一致。依次启动
`instinct-server` 与 `llama-server`，向两侧发送同一组 raw token ID 的 greedy 请求，
比较生成 token 流、wall time 与各自的 prefill/decode 读数。协议不经过 tokenizer：
instinct 走 `POST /generate`（`eos=-1` 关闭 EOS），llama.cpp 走 `POST /completion`
（`prompt=[ids]`、`return_tokens=true`、`samplers=["temperature"]`、`temperature=0`、
`ignore_eos=true`），两侧都关闭 prompt cache。llama.cpp 用 CLI reference 的数值口径
（`-fa off -ctk f32 -ctv f32`），`-b/-ub` 默认跟随 `--prefill-chunk`，可用
`--llama-batch` 单独覆盖；默认 `-np 1`（与 engine 单序列对齐，避免默认多 slot 把
KV cache 成倍放大），`--concurrency N` 时改为 `-np N` 并把 `-c` 乘以 N——llama.cpp
按 slot 均分 context，不乘就会让每个 slot 只剩 1/N 的预算。`--llama-kv f16 --llama-fa on` 切到生产配置：pinned
llama.cpp 的 CUDA f32-KV 路径在 ≥4K prompt 上会 CUDA illegal instruction，长
context 必须用 f16/FA；此时 matched_prefix 只作 sanity check。GPU 由
`CUDA_VISIBLE_DEVICES` 选择，测量前检查可见 GPU
无其它 compute process，readout 记录 hardware fingerprint、instinct build 与
`llama-server --version`。decode t/s 两侧都用 `decode_steps / predicted_ms`
（最后一个采样 token 不 forward）。`--prompt-tokens` 接受逗号分隔的多个长度
（如 `64,1024,4096`），每个长度独立成 case；每个 case 在 reps 前先发 `--warmup`
个丢弃请求（默认 1，`max_new_tokens=1`），消除该 shape 的首请求偏置；同一 leg 的
多个 case 共用一个 server 进程（记录在顶层 `legs`）。`--stream` 让两侧改走 SSE，
并额外记录 TTFT；
生成 token 仍按 ID 比较。`--ngl > 0` 时先检查 `llama-server --list-devices`，看不到
CUDA device 直接失败，避免静默退回 CPU 让读数不可比。`--require-match` 在
`matched_prefix < max_new_tokens` 时返回 exit 1，供脚本化手工对比使用；无论 flag
是否开启，readout 都记录 `match` 指标（`max_new_tokens` / `full_match_prompts` /
`deterministic`）——一份对照读数如果连"两侧在哪些 prompt 上一致"都没有记，就等于
没对照。这里是 measurement 而不是 verdict：是否该拿 token 相等做门槛仍属 19 的
OPEN，CI 不用 cross-llama token 相等做 blocking gate（ref-margin 口径见 09 §7）。
两侧都关闭 prompt cache，所以每条 sample 也必须把 prompt 交代清楚：
`prompt_n + cache_n == prompt_tokens` 且 `cache_n == 0`（`bench.reuse_covered`，与
parity gate 同一条规则；每个 case 跑完立即校验，不会让另一条 leg 白跑）。sample 因此
记录 `cache_n`。

```bash
SERVER=1 benchmark/setup_llama_cpp.sh
CUDA_VISIBLE_DEVICES=1 python3 benchmark/harness/server_compare.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --prompt-tokens 64,1024 --max-new-tokens 16 [--stream] [--concurrency 4]
```

compare 的 concurrent leg 只走 JSON client（`--stream` 只切换顺序 reps，且两者不能
同用）；它的 `burst_leg.ttft_s` 因此恒为 `n=0`。

`--concurrency N` 在顺序 reps 之后给**两侧**各加一条 concurrent leg：第一个 case 的
N 个 greedy 请求在一条 barrier 后同时发出，记录每请求 wall（median/max）、整个
burst 的 wall 与 req/s，以及服务端自己报的调度形状。两侧的 gauge 来源不同但语义
相同：engine 读 `/stats` 的 JSON `queue_depth` / `active`；llama-server 读
Prometheus `/metrics` 的 `requests_deferred` / `requests_processing`（该端点默认关闭，
harness 用 `--metrics` 打开）。`gauge_source` 记录实际读的是哪一个；两侧都没有时记
`null` 而不是 0——0 会假装测过一个形状。同时给 llama-server 加 `--cache-ram 0`：
所有请求本来就写 `cache_prompt: false`，RAM prompt cache 在这里只会为每个请求付一次
KV save+restore，正好落在 burst 比较的 wall 里。burst 的 token 流默认必须与该 leg 顺序请求的流逐 token 相等——
并发不能让 decode 结果变；`--allow-burst-drift` 用于 throughput-only 的 baseline
对照（batching 的 near-tie 可能翻转 greedy token），此时 `burst_leg.streams_match`
记录是否相等而不失败。`--instinct-max-concurrency N` / `--instinct-max-queued N` 把
显式的 server cap 传给 instinct-server（默认仍为 1）；两侧的 `legs.<name>.memory`
记录整条 leg 的 `peak_device_bytes` / `max_rss_kb` / `samples`。
`server_baseline.py` 用同一 burst 口径跑 OpenAI-compatible 的 vLLM / SGLang（显式关闭
`--no-enable-prefix-caching` / `--disable-radix-cache`，避免重复 prompt 命中 cache），
并记录同样的 memory 字段，readout 按 `instinct-server-baseline.v1` schema 校验；
`server_pareto_report.py` 把 matrix、compare 与 baseline readout 归一到
`protocol × prompt/new × model/hardware` 分组，标记 memory-vs-throughput 的 Pareto 前沿。
另记 `serial_wall_s = N × 该 leg 顺序 wall` 与
`speedup = serial_wall_s / burst_wall_s`：**每条 leg 对自己的单请求代价归一化**，
所以它回答的是"并发在这台 server 上买到多少"，而不是把两侧单请求 prefill 的差距
（~2.5×）混进比值。单 FIFO executor 的预期 speedup 就是 1.00（并发买不到任何东西），
continuous batching 的则取决于 slot 数与负载。阈值仍属 19 的 OPEN。

2026-10-30 H800 GPU 1 的 smoke（warmup=1，1024 prompt）：8 new、reps=1 时
matched_prefix **8/8**，instinct wall 2.95 s、prefill 363.9 t/s、decode 56.9 t/s；
llama wall 0.80 s、prefill 1485.3 t/s、decode 63.3 t/s。16 new、reps=2 时
matched_prefix **8/16**，instinct wall 3.09 s、prefill 362.5 t/s、decode 57.9 t/s；
llama wall 0.92 s、prefill 1485.9 t/s、decode 66.4 t/s。`64,1024` sweep 的 64-token
case（8 new）：matched **8/8**，instinct prefill 356.8 t/s、llama 451.6 t/s。
`--stream` 的 1K/8-new leg：matched **8/8**，instinct TTFT 2.86 s、wall 2.97 s，
llama TTFT 0.69 s、wall 0.81 s；16-new、reps=2 时 matched **8/16**，instinct
TTFT 2.88 s、llama TTFT 0.70 s。两侧 stream 在各自 reps 内 deterministic；
16-token 的分叉符合 [09 §7](../docs/design/09-benchmark-tool.md) 的 ref-margin
口径，因此 matched_prefix 只作 stream sanity check，不作 gate。`-b/-ub` 未对齐时
（llama 默认 2048）1K prompt 在第二个 token 就分叉，batch 配置必须与 prefill chunk
一起记录。

2026-10-31 H800 GPU 1 的 4 并发 smoke（256 prompt、8 new、reps=1、warmup=1）：
顺序 leg 两侧 matched **8/8**；burst 两侧都与各自顺序流逐 token 相等。
instinct 4 请求 wall median 2.03 s / max 3.25 s、burst wall 3.25 s（1.23 req/s、
**1.01× vs serial**），三次重复同值；`/stats` 峰值 queue_depth 3、active 恒 1。
llama（`-np 4`）burst wall 在 1.53–3.29 s 之间波动（1.21–2.62 req/s，
**0.99–1.07× vs serial**），`/metrics` 显示 `active` 峰值 4、22/25 或 51/56 个样本
`active > 1`——slot 确实在并行执行，但 4 个 slot 抢同一张卡的 prefill+decode，
聚合吞吐没有随之增长。所以两侧的结论一致且现在**同量可比**：并发本身不提高这台
机器上的吞吐。速率差异仍不能读成调度差距——它同时含 ~2.5× 的单请求 prefill 差距。

2026-10-30 的长 context smoke（`--llama-kv f16 --llama-fa on`、8 new、reps=1、
warmup=0）：4K prompt 时 instinct wall 12.51 s、prefill 331.9 t/s、decode 43.1 t/s，
llama wall 2.44 s、prefill 1760.3 t/s、decode 65.8 t/s，matched_prefix **1/8**；
32K prompt 时 instinct wall 171.5 s、prefill 191.6 t/s、decode 13.3 t/s，llama
wall 19.31 s、prefill 1708.3 t/s、decode 61.5 t/s，matched_prefix **7/8**。
f16 KV/FA 与 engine f32 KV 的数值差导致 token 流可提前分叉，因此长 context 读数
只作趋势观察（默认 f32/FA-off 口径在 ≥4K prompt 崩溃，原因见上）。

### Server/CLI conformance gate (tokens, score, cache, termination, errors)

`benchmark/harness/server_parity.py` 是 server plumbing gate：用同一 raw token-ID
prompt、`eos=-1` 与 greedy budget（suite `parity.server` 的 64 prompt / 8 new /
chunk 128）分别驱动 `instinct-server /generate` 和 `instinct-cli --tokens-out`。
同一 server 生命周期内依次发 nonstream、SSE、`speculative=1` 与
`speculative=1&stream=1` 四条请求；四条 token 流都对同一条 CLI greedy stream 逐
token 比较。nonstream/SSE 共享 `generate()`；speculative 两路走 MTP driver，按
[11](../docs/design/11-prefill-forward.md) 的「验证后重放」契约必须输出同一 greedy
流，并断言 `speculative_drafts > 0`，避免 server 忽略 `speculative=1` 时 false
pass。suite entry 的 `cache`（`tokens` / `entries`）显式启用 server prompt cache：
同一 prompt 的后续 transport、score 与 samples 请求都走 exact-hit clone/adopt
路径。readout 记录 `/stats` 的 cache counters 与 capacity echo，并按请求数 N 断言
`prefill_cache_hits == N-1`、`misses == 1`、`reused == (N-1) × prompt` 且
`entries == 1`；任一路径绕过 cache、echo 与配置不一致或 cache 关闭都会让 gate
失败（readout 标 `scope: exact-hit`）。prefix hit 是独立 leg：用「parity prompt +
32 个 range 外后缀」再发一次 generation，断言 `prefix_hits` / `misses` /
`reused_tokens` delta、reused 等于 parity prompt 长度，且 token 流与同一完整 prompt
的 CLI greedy dump 相等。同一 response 的 prompt 记账也必须对得上（`cache_n` = reused prefix、`prompt_n` = 32-token
后缀，两者覆盖整条 prompt，且 `cache_n` 等于 `/stats` 报的 reused delta）；只比 token
的话，一个把整条 prompt 记成 forwarded 的 driver 仍会通过，而 benchmark 会用
`prompt_n / prompt_ms` 给没跑过的 prefill 定价。`/score` 的 prefix hit 是另一条独立
leg（不同后缀、自己的 `/stats` 窗口）——两条 leg 的分界是 **acquisition 实现**：
`/generate` 走 interleaving driver 的 clone，`/score` 与 speculative 走 serial 的
`prefill_from_prefix` + write-back。同一套 cache 断言之外，它的 logprobs 必须等于
CLI 对同一完整 prompt 的独立 prefill 结果——从 adopt 出来的 prefix 打分必须产生
独立 prefill 相同的 logits，否则所有走 cache 打分的 continuation 都会按错误的分布定价；
request-level `scored_n`/`forwarded_n` 也照常核对。termination 与 logit_processor 两条 leg
回放的也是 cache 里的 parity prompt，同样断言 `prompt_n + cache_n == prompt`。
termination 的 speculative 腿解析的是同一种 response，所以同一条 drafts 规则在那里也生效。
termination 的 12 条探针回放的也是 cache 过的 parity prompt，所以逐条断言完整 reuse
（`prompt_n = 0`、`cache_n = prompt`），再叠加窗口对账：`cache_n` 之和须等于窗口 `/stats`
delta（`window_reused_tokens` / `window_reuse_covered`）。日志 processor 探针各自一个窗口，
按单条比对。
四条 transport 与 termination probes 跑完后，gate 再对一次账：这段窗口里只有这些
speculative 请求会动 `/stats` 的 draft counters，因此
`speculative_generations` / `speculative_drafts` / `speculative_accepted` 的 delta
必须等于各 response 报出的请求数 / drafts 之和 / accepted 之和——per-response 检查
证明 response 自证一致，这一步证明 process 侧记的是同一份工作。
随后在四条 transport（JSON/SSE/MTP）上各发 `stop` /
`eos` / `stop-eos` 三条 termination 请求：target 取 greedy prefix 的第 3 个
token（不足则取最后一个），`stop` 用 `sentinel,target` 两元素列表（sentinel
不在 prefix 中），期望流等于 CLI 的同一 prefix，`finish_reason` 为
`stop` / `eos` / `eos`（同一 token 同时命中时 EOS 优先），并要求 response 里的
`decode_steps` 等于 `tokens - 1`：提前停止的流没有跑满预算，报满预算就是在描述
engine 从未执行的 decode。speculative 两条腿的 `decode_steps` 口径是 draft attempt，
不是 decode token，所以改为断言它等于同一 response 的 `speculative_drafts`——半张
矩阵不该因为单位不同就完全不查。同一 server 还跑
error contract：`POST /health|/model|/stats|/metrics` → 405、未知路径 → 404，
以及 `n>16`、`n>1`+`stream`、非 greedy `speculative`、越界 `logit_bias`/`stop`/
`eos`、context 超限、`/score` continuation 超限等非法请求 → 400。body 上限跟随模型
（`/model` 的 `max_body_bytes`）：cap+1 只凭 `Content-Length` 就 413，cap 大小的
body 必须进入 token 解析（→ 400 `invalid tokens`），另外单独发一个十进制 CSV 超过
旧 1 MiB 固定上限的 prompt（cap 内、context 内、`timeout_ms=1`）断言 200 +
`finish_reason=cancelled`——即「依 `/model` 能把 context 允许的最长 prompt 一次发完」
在 gate 上成立。请求 framing 也是 error contract 的一部分：重复 `Content-Length`、
`Transfer-Encoding: chunked`、折行 header 三种原始请求各自断言 400 + 对应错误文本，
并读到 EOF 证明连接已关闭；header 上限（`/model` 的 `max_header_bytes`）两侧各发一次
原始请求——恰好在该上限必须被应答，多 1 byte 必须 413 `request header too large`；
再来一次恰好 cap、但没有 terminator 的 head，必须同样 413（否则 server 会等到
socket timeout）。被拒绝的流必须能被 client 读到响应再收到 EOF（缘由见
[16](../docs/design/16-serving-session.md) 的 framing 契约）。
`/model` 的 `build` block（`commit` / `dirty`）断言与 harness 对该 binary 文件本身
测得的 `server_build` 一致——外部 client 无法看到 server 的 binary，这是唯一能从 HTTP 侧确认
「这个 commit 在服务」的信号。chat leg 断言 `/model.chat` 的 `im_start_token` / `im_end_token` 落在
`[0, vocab_size)` 内且互不相等（-1 表示该模型无 chat 面，必须成对）——放不进 vocab
的 id 会让 client 渲染出的每个 chat 请求都过不了校验，而 server 侧从 vocab 只解析出一个
分隔符时不发布半个 pair（`resolve_chat_tokens` 报 `-1` 对并在启动时 warning），
所以这条 leg 钉的是"要么成对可用、要么明确没有"。
live-snapshot leg 起一条 generation，在它运行期间经**同一条连接**反复读 `/stats`，
直到响应可读或到 2 s 上限。deficit（task 不在任何 bucket）零容忍；surplus
（outcome 已写、`active` 未减，task 短暂被计两次）只记录、不判失败——它是
「`active == 0` 蕴含所有 outcome 已可见」必须付的代价。腿还要求 `in_flight > 0`，
否则只是把静止对账多做几遍；机制见 `docs/design/16-serving-session.md`。
stream-frame leg 完整读一个流式 `/generate` 的响应帧，断言
`Content-Type: text/event-stream`、**没有** `Content-Length`、`Connection: close`、
连接在 finish 事件之后关闭，且终态是 `completed`（`max_tokens`——probe 不带
deadline，帧完整但流被取消同样是失败）——SSE 只能靠连接关闭定帧，而其它 leg 都经
urllib 读，看不到这些 header。token 流本身由 transports leg 钉住，这里只断言帧本身；
被框住的那条流仍要交代 prompt（`prompt_n + cache_n == prompt`，且 `cache_n` 等于它
自己窗口的 reuse delta），与其它完成腿同一条 `reuse_covered`。
rejection leg 是 executor 形状唯一的 HTTP 侧校验：先起 `max_concurrency` 条长
generation 占住**每一个** executor slot（每条 192-token——它们必须活过整个填队过程，
否则采样到的 active 会掉到 cap 以下），再按 `/model.max_queued` 填满队列（每个只
4-token——它们只需在 `queue_depth` 里可见，直到拒绝发生才轮到 executor 跑），然后
多发一个。它一次钉住五项：`/stats.queue_depth` 恰好等于 `max_queued`、填队期间
`active` 的**峰值**等于 `max_concurrency`（填队中某条跑完时，瞬时值会低于 cap，
所以取峰值而不是取 `queue_depth` 达标那一刻的读数）、多出来的那个拿到
`503 server busy`、`requests_delta` 与 `queue_rejected_delta` 分别等于
`max_queued + max_concurrency + 1` 与 1、且已入队的 `max_queued` 个与那
`max_concurrency` 条正在运行的 generation 全部完成（拒绝不得顺手取消已入队或正在
跑的 task）。填满后先轮询到
`queue_depth == max_queued` 再发多余请求，否则"被拒的"可能是某个填充请求。
`queue_rejected` 是对账等式的一个操作数：没有这条 leg，被拒绝的请求既不在
`completed` 里，也从未被真正触发过，而 `max_concurrency`（`--max-concurrency`，
默认 1）/ `max_queued`（`--max-queued`，默认 16）就只是两个改了也不会有人知道的数。
gate 自己这两个开关都透传：`--max-concurrency N` 同时决定主生命周期的形状，
`--max-queued N` 决定填队深度。
interleaving leg 是「同时跑两条 sequence」的 HTTP 侧校验，需要**另一次 server
生命周期**：默认 `max_concurrency=1` 故意的没有并发，所以 gate 用同一个 binary 另起
一个 `--max-concurrency 2`，先发一条 256-token 的 non-stream 请求并等它被
`step()` 选中，再在旁边发一条 8-token 的 SSE 请求。它同时钉住三件事：短请求的首
token 在长请求的响应可读之前到达（串行 executor 永远按到达顺序回包，做不到这一
点）、这期间 `/stats.active` 达到声明的 cap（`queue_depth` 分不出"排队"和"在跑"）、
两条流都等于各自 prompt 的 CLI greedy dump（切分 prompt 改变谁先跑，不改变算出来的
token）。短请求的**总**延迟仍可能长于首 token——round-robin 公平的是 turn 不是
工作量，这条 leg 只断言这个策略真正承诺的东西。
mixed-traffic leg 与 interleaving leg 共用同一次 `--max-concurrency 2` 生命周期，
但问的是另一个问题：executor 现在有两个 owner——能交错的 sequence（`n` 任意），与
必须独占 model 的串行 task（`/score`、MTP）。它先起一条 96-token 的 SSE 长流，再把
8 个请求（4 条普通 generation、2 条 `n=2` group、2 条 `/score`）排队到它后面，然后在队列排空
之前反复读 `/stats`。断言三件事：`requests` 与 outcome bucket 的差值在**每一次**
采样都为 0（deficit 零容忍，跨 owner 交接也一样——这正是 live-snapshot leg 在单一
owner 内验证的同一条等式）、8 个请求全部 200 且各自按自己的 kind 收尾、每种 kind
落进自己的 bucket（`generations +7`、`scores +2`，`completed` 只数 generation）。
kind 掉进别的 bucket 是这条 leg 独有的失败模式，对账等式本身看不出来。
idle-reclaim leg 发一个 `/health` 后**不再发请求**，要求连接在 `/model` 报告的
`idle_timeout_ms`（默认 1000，外加 1.5 s slack）内以 EOF 关闭、且不再吐任何响应字节
——keep-alive 槽位持有线程、请求缓冲区和 `max_connections` 的一个名额，必须按配置
回收，而不是拖到请求路径的 10 s 读超时。

它的反面 `pending_request` leg 用 `--idle-timeout-ms 0`（关闭回收）的另一个 lifetime 起：
连接后静默超过 `/model` 报告的 `idle_timeout_ms` 再发 `/health`，必须拿到 `200`。
把 0 读成「立即回收」（`poll` 超时 0 的语义）的 server 会在这里失败，而不是在每个
正常 client 上静默断连；等待时间由 `/model` 推导，所以默认值改了它也不会失去判别力。

keep-alive leg 在同一条连接上按 `/generate → /score → /generate` 交叉发送，
要求每个响应都带 `Content-Length`（否则下一个请求无法定位）、状态全 200、响应体
非空——这既覆盖 HTTP/1.1 默认 keep-alive 的定帧，也覆盖「排队的 task 结束后 fd 被
复用」。复用不是靠「没报错」推断的：leg 前后各读一次 `/stats`，按标准 `stats_record`
区块要求 `requests_reused_delta` 恰好为 2。顺序是刻意的：**每条 route 后面都必须再跟一个请求**，否则它的 fd 交接根本
没有被检验；`/score` 若排在最后就什么也证明不了。

`http_version` leg 用五种组合钉住版本策略：`HTTP/1.0` 默认、`1.0` + `Connection:
keep-alive`、`HTTP/1.1` 默认、`1.1` + `Connection: close`，以及一条 1.0 默认的
**`/generate`**。每种组合除了读响应头里的 `Connection`，还要验证线上后果——声称复用
就必须再答一个请求（并读到 200），声称关闭就必须在首个响应后读到 EOF。错误的一侧不会
体现在状态码上：client 要么丢掉一条可复用连接，要么等一个永远不会来的关闭。前四种用
`GET /health`（inline 作答，不经过队列）；最后一种必须走 `/generate`，因为
`parse.keep_alive → QueuedTask::keep_alive → writer` 这段 carrier 只有排队路由会经过，
少了它，把 `response_keep_alive` 恒置 true 的实现仍能通过全部 probe。

pipelining leg 把 `POST /generate` + `GET /health` + `POST /generate` 三个请求写在
**一次** `send` 里，再按 `Content-Length` 依次切出三个响应。判别力来自「三个帧都到达」
本身：一个丢弃已读字节、或在回答前等待下一次 write 的实现根本送不出第二、三个响应。
中间那个响应体是 `ok\n` 只是一致性检查，不是顺序证明——这个 server 在自己的 handler
线程上作答，结构上就无法重排。两条 generation 都回放已 cache 的 parity prompt，各自
必须报 `0 + prompt`（`reuse_covered`）并逐 token 等于 CLI 参考流（与其它 leg 同一个
oracle；只比较这两个响应彼此会放过「同一个错流答两次」）；窗口的 `/stats` 断言
`requests +2`、`requests_reused +1`、`generations +2`、`completed +2`、
`prefill_cache_hits +2`、`prefill_cache_misses +0`，且 reuse delta 恰好等于两次 prompt。
interim-response leg 先只发 headers（`Expect: 100-continue`），断言
server 在 body 之前回 `100`，再补发 body 并断言 `200` + `finish_reason=max_tokens`；
未知 `Expect` 值断言 `417`。另有一个连接上限 leg：按 `/model` 的 `max_connections` 开满空闲
连接，再多开一条，断言它拿到 `503 too many connections` 后立即 EOF（不再接受新
线程），并读 leg 前后的 `/stats` 断言 `connections_rejected` 至少 +1。恰好 +1 断言不了：先前
那条 `/stats` 连接可能仍占着名额（handler thread 在响应后才异步注销），被拒的可能是某条
fill socket；两种情况 accept loop 都记了这次拒绝。计数在写出 `503` 之前自增，探针返回后
读一次即可。随后释放全部
连接，让后面的 telemetry / shutdown leg 从干净状态开始。上限本身可用
server 的 `--max-connections` 调整，`/model` 回报调整后的值；gate 只在 operator 给了
`--max-connections` 时才传同一档，并回读 `/model` 校验：`backend` / `prefill_chunk` /
`max_concurrency` 恒比对、`max_connections` 与 `max_queued` 只在 operator 显式给出时
比对（没给就是 server 自己的默认值，gate 不该假装钉住了它），不符即 regression 退出，
结果写进 `config_echo` 区块。`max_connections` 低于
`max_queued + max_concurrency + 1` 时 rejection leg 无法同时持有每个 slot 的 head、整条
队列与被拒请求，gate 在读完
`/model` 后就以 usage error 退出，不会先跑完其余 leg 才失败。每个 case 同时
断言 status 与 server 的 error message（避免更宽的 400 掩盖目标校验），响应体
写入 readout；probe 用 10 s 短 timeout，若被错误受理也不会挂住整个 gate。边界 probe
的规模取自 `/model` 而不是 harness 里的常量：`n = max_samples + 1`、continuation 条数
= `max_score_continuations + 1`、以及 `/generate` 与 `/score` 各一条
`timeout_ms = max_timeout_ms + 1`；三个字段缺失或非正整数会让 gate 在读完 `/model`
后以 regression 退出，从而钉住"server 承诺的上限就是它真正执行的上限"。这些
拒绝都发生在 admission 之前，不改变 cache counters。`/model` 的 `mtp` 也是同一个
口径：它是 speculative 两条 transport 的前提，缺失或不是 boolean 会以 regression
退出；显式 `false` 说明模型本身没有 draft head，以 usage error 退出（要支持这类
模型得换一套 transport 集合）。`mtp` 为 true 时那两条腿仍必须报
`speculative_drafts > 0`，否则"忽略 speculative=1"会被 token 相等掩盖。另有两组
确定性 logit-processor 控制（`temperature=1` + `top_k=1`，穿过 truncation/softmax/
draw）：以 greedy 首 token 为 forced，`logit_bias=<forced>:1000` 必须让两个
采样 token 都是 forced；同一请求再加 `penalty_last_n=1&penalty_repeat=1e6`
后第二个 token 必须回到 greedy 的自然第二个 token（自然的第二 token 来自
CLI 锚定的 greedy 流，同时验证 bias 先于 penalty 生效；两条探针各自一个 `/stats` 窗口，
`cache_n` 须等于该窗口的 reuse delta）。这覆盖了 samples leg
排除的 processor 路径。最后在 `/stats` 快照之后跑 deadline 控制：4K prompt +
`timeout_ms=1` 的 non-stream/SSE 请求必须 `finish_reason=cancelled` 且少于预算
（27B 上 deadline 先于 decode 触发，通常是 0 token）；parity prompt 配
`timeout_ms=60000` 的 positive control 必须正常生成 8 token；随后再读一次
`/stats`，断言 `cancelled +2`、`generations +3`、`completed +1`。同一阶段还跑
`/score` deadline（与 control 同用 cached parity prompt，唯一变量是 deadline）：
`timeout_ms=1` 必须 `cancelled:true`、logprobs 不完整（通常为 0）且
`timings.scored_n` 与 logprobs 数量一致；`timeout_ms=60000` 必须返回 2 个
logprobs；`/stats` delta 断言 `scores +2`、`score_completed +1`、
`score_cancelled +1`。所有可能被取消的 deadline 腿（`/generate`、`/score`、
group、speculative）的 prompt 记账按“可能被取消”的规则
（`bench.reuse_accounted`）单列：prompt 要么整条、要么 `0 + 0`（prefill 中途被取消，
半份计数两边都解释不通），整条时 `cache_n` 还须等于这条请求自己窗口的 reuse delta；
一旦 response 已经产出过 token / logprob / sample，prompt 必然已完成（本请求
prefill 完，或整条从 cache adopt），`0 + 0` 不再合法（evaluator 把是否已产出输出
作为 `emitted` 传入）。
4K probe 只被 cache 部分覆盖，可能刚好在死前命中前缀，所以每个 probe 与每个 control
各占一个 `/stats` 窗口——共享窗口会把 probe 的 reuse 记到 control 头上。两条 positive
control 回放 cache 过的 parity prompt 并正常完成，按与其他腿相同的
`reuse_covered` 断言。4K prefill 中途取消由上面的
`/generate` probes 覆盖，这里
验证的是 `/score` 的 cancelled 响应契约与 telemetry。probe 的 cache
影响不进入前面逐请求的 cache 计数。另做一次 client-disconnect probe：SSE 读到
第一个 token 后 `shutdown(SHUT_WR)` 并继续读到 EOF，断言最后的 finish 为
`cancelled`、`/stats` 的 `cancelled +1`、`generations +1`、`completed 0`；token 只从
decode 分支写出，所以读到首个 token 已证明 prompt 喂完——terminal event 的记账按更强
的 `reuse_covered` 核对：prompt 必须整条记账，且报出的 hit 等于该 probe 自己窗口的
reuse delta（`0 + 0` 在这里不合法）。

group-timeout leg 用同一段 4K deadline prompt 发一个 `n=2` 的 group，断言被 deadline
杀死的 group 仍保住请求形状（两条 result，没跑到的那条补成空 `cancelled`）、request-level
求和只覆盖实际跑过的 sample、`/stats` 只记一个 `cancelled`。规则本身见
`docs/design/16-serving-session.md` 的 `n>1` timings 段。

group-termination leg 钉住另一件事：**stop 按 sample 生效**。reference streams 取自
samples leg（它的 group 流已被 CLI pin 住；`--samples-config` 缺席时 leg 自己用同一
recipe 跑一次，readout 的 `reference` 字段写明是 `samples` 还是 `self`）。从 reference
里挑一个**只有一条 sample 会发出**的 token 作为 stop，再发一次同一个 group（同 recipe，
stop 是 post-sampling）逐条样本比对——命中者必须在该 token 处（含）结束、
`finish_reason: stop`；未命中的必须跑满预算、`max_tokens`。单 emitter 的 target 就是
判别条件：能通过它，per-sample stop 与 group-wide stop 就被分开了。`predicted_n` /
`decode_steps` 按实际流求和，不是 `n × budget`。

speculative-timeout leg 用同一段 4K deadline prompt 发 non-stream 与 SSE 各一个
`speculative=1` 请求（两个 serializer 是不同代码），每个各占一个 `/stats` 窗口。
speculative 请求走 serial driver（interleaving driver 不接受 MTP drafting），是唯一
进入其 cancellation 路径的 deadline probe。每条 response 断言
`finish_reason=cancelled`、token 少于预算、两个 flat draft counter 都存在且都为 0
（deadline 在 4K prompt 的 prefill 内触发，没有任何 draft attempt）、`decode_steps`
与 `speculative_drafts` 一致、prompt 记账按 `reuse_accounted`；窗口 `/stats` 断言
`generations +2`、`cancelled +2`、`completed 0`、`speculative_generations +2`，而
`speculative_drafts` / `speculative_accepted` delta 为 0——被取消的 speculative 请求
仍必须给出它承诺过的 counters。规则见 `docs/design/16-serving-session.md`。

最后跑 queue-abandon probe：先发一个 64-token 的 blocker 占住 executor，等
`generations` 前进后把第二个请求入队，等 `requests` 前进（已 admission）再关闭
客户端；断言 `requests +2`、`queue_abandoned +1`、`generations +1`、
`completed +1`、`cancelled 0`，即排队的 task 被 executor 跳过而没有执行。
suite entry 配置
`score` 时要求 ≥2 个 continuation：每个
parity entry 只起
一次 CLI（一次 27B model load），同时用 `--tokens-out` 产出 generation reference、
用重复 `--score` 对每个候选跑 single-path 打分；`--score-out` 按候选顺序写
headerless f32，harness 按各 continuation 的 token 数切分。每个候选的 single
`/score` 与 batch `/score` 结果都直接对该 CLI frame cast 回 f32 后逐值比较，
readout 的 `score.candidates[i]` 分别记录 `single`/`batch` 归因，并在同一 request 的
`counters` 里核对 server 自己报的账：`prompt_n + cache_n` 覆盖 prompt 一次、
`scored_n` 等于该 request 返回的全部 logprob 数、`forwarded_n` 等于
`scored_n - continuation_count`（每个候选第一个 token 由 prompt logits 直接打分、
不进 `forward_all_logits`）；batch request 的同一份账记在 `score.batch_counters`。
只比 logprob 的话，一个账算错的 driver 仍然会通过，而 readout 会按它报的
`forwarded_n` 给 benchmark 一个 engine 从未付出的 cost。两者来自同一个
`--engine-build`，不受 cross-implementation reference margin 影响。suite entry
配置 `samples` 时（`n` / `temperature` / `seed`，可选 `top_k` / `top_p` /
`min_p` / `typical_p`），`bench.py` 把整份 recipe 以 `--samples-config` JSON 传给
harness；同一次 CLI 调用再加 `--samples N --temperature T --seed S` 与对应
truncation flags 和 `--samples-out`，在同一个进程里跑 group sampling（`--eos -1`
固定每 sample 长度，`--tokens-out` 的 canonical dump 仍强制 greedy），server 用
同一组参数请求 `/generate`，逐个 sample 比较 token 流，并校验 request-level
`timings`（`prompt_n + cache_n` 只覆盖 prompt 一次、`predicted_n` 是各 sample 之和——
只看 token 相等的话，一个每 sample 重复 prefill 的 driver 仍会通过）；CLI model load
不增加。
另发一次 `top_k=1` 的 positive control：任何正 temperature 下它的 sample 必须逐
token 回放 greedy reference，证明 truncation 没有被两侧一起丢掉。readout 的
`samples.scope` 记为 `truncation-only`。penalties/logit_bias 不进该 leg：它们会
改变 canonical greedy dump，破坏 transport reference。最后一个 leg 在全部 probe
结束后读一次「静止」的 `/stats` 与 `/metrics`（`queue_depth == 0 && active == 0`，
复用 prefix leg 刚取的快照、失配才短轮询，因为 executor task 的 outcome counter 在
`active--` 之前写入）：断言
[16](../docs/design/16-serving-session.md) 的对账等式 `requests == queue_rejected +
queue_abandoned + completed + cancelled + failed + score_completed + score_failed +
score_cancelled + queue_depth + active`，并逐项把 `/metrics` 的 sample 与 `/stats`
对齐——每个字段必须在文档化名字下出现（四个 generation outcome 与 `active`
不是 `instinct_<key>_total`，ns 字段以 seconds 导出）、类型为 counter/gauge、
值与 `/stats` 一致（seconds 容差 1e-6），exposition 必须是一个 HELP/TYPE 加一个
sample。content type 钉在 `text/plain; version=0.0.4; charset=utf-8`，多余或缺失的
sample 都判失败，因此改名/漏字段会在这条 gate 上暴露。同一次 server 生命周期的最后
一步是 shutdown：先发 3 个 `/generate`（FIFO head 128 new tokens，其余 4 个），等
`queue_depth` 出现排队后再 SIGTERM，断言新连接被拒、3 条连接各收到完整 `200` 与
`max_tokens` finish、进程 exit 0——即 [16](../docs/design/16-serving-session.md) 的
「停止接受、drain 已入队任务」契约，而不是把在途请求取消掉。未在信号前形成排队会让
该 leg 失败（测不到 drain）。这 3 个请求发生在 at-rest `/stats` 快照之后，server 随即
退出，因此不再有事后对账。它由 `bench.py parity` 作为
`server` entry 执行，
verdict 并入 `parity.json`（写出前与读取 `--parity` 时都按
`contract/schema/readout-parity.v1.json` 校验），因此现有 `--parity` → gate →
`record_run.py` 链路会消费它；CI 沿用 parity step 的 PR advisory / main blocking
策略。readout 写 `status=pass|fail`、`transports`（四路各自 matched_prefix、
token 流、speculative counters（只有被要求 speculative 的腿必须报 drafts/accepted，
`drafts > 0` 且 `accepted <= drafts`；普通腿报出它们就是跑错了 driver），prompt 记账 `prompt_n + cache_n == prompt`
且 `cache_n` 等于该请求自己造成的 reuse（首条 miss 为 0、exact hit 为 `N`，见
`reuse_covered`）；transports 与 samples 两条 leg 都读这两个字段，串行 driver 一度
全报 0 就是这样漏掉的），以及四路各自的 `decode_steps_covered`：这些
探针跑满预算，所以 `decode_steps` 由 token 流决定（termination leg 查的是提前停止的
另一半，同一条规则）、`score.candidates` 与 `score.batch_counters`（logprob 归因与
request-level 计数核对，含每条请求自己的 prompt reuse）、`samples.candidates`
（group sampling 每个 sample 的 actual/expected 与 matched_prefix，另记完整
`config` recipe）与 `samples.timings` / `samples.top_k_control.timings`
（request-level 记账：prompt 只算一次且 `cache_n` 等于这条请求自己造成的 reuse、
predicted 与 `decode_steps` 是各 sample 之和——每条 sample 的最后一枚 token 是采样
不是 decode）、`telemetry`（对账结果与 `/metrics` 校验的 errors）、
`shutdown`（信号时排队数、每条连接的 status/finish 与退出码）及 CLI 流，
单独运行时 mismatch
返回 `EXIT_REGRESSION`（1）。整份 readout 由
[`contract/schema/instinct-server-parity.v1.json`](../contract/schema/instinct-server-parity.v1.json)
定型：该 contract 有自己的版本轴，`schema` 字段接受任意
`instinct-server-parity.vN`（每次 harness 加 field 只改 contract，不回退已写出的
readout）。`parity.json` 的 server entry 额外嵌入该 readout（harness 写嵌入对象时与
`bench.py parity` 写出 `parity.json` 前各校验一次；`bench.read_parity` 在 gate 读取
时再校验；pass entry 必须有且其 `status` 与 entry 一致，否则 entry 记 error；
fail entry 保留原始原因），失败归因随 parity.json 一起 hash/copy。cross-llama 的
token 相等仍只作探索性读数，见上一节。

```bash
python3 benchmark/harness/server_parity.py \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --engine-build build-cuda-release --backend cuda
```

以上 readout 读数替代了下面手写的历史数字；历史数字保留作为优化线索，不再作为
regression 基线。

## 运行

```bash
scripts/model-weights/download-gguf.sh
benchmark/baseline/llama_cpp.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf
```

Engine prefill/decode smoke（同一 prompt/decode 步数，结果写 `results/`）：

```bash
INSTINCT_BUILD_DIR=build-cuda BACKEND=cuda PROMPT=128 DECODE=16 CHUNK=128 REPS=3 \
  benchmark/baseline/instinct.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf
```

Matched-protocol 对比（同一 PROMPT/DECODE/DEPTH/REPS；engine 用 `CHUNK=PROMPT`
对齐 llama.cpp 的单批 prefill；协议细节见
[`docs/design/09-benchmark-tool.md`](../docs/design/09-benchmark-tool.md)）：

```bash
PROMPT=128 DECODE=16 REPS=3 \
  benchmark/compare_throughput.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf
```

`compare_throughput.sh` 依次跑 `llama_cpp.sh` 和 `instinct.sh`，解析两边结果写
`results/compare_*.json` 并打印 t/s 与 ratio。

历史 H800 cold smoke（Qwen3.8-27B Q4_0，engine REPS=3，llama REPS=1；这些是手写记录，
新读数用 `bench.py` 生成；8-token linear
weight reuse、Q4_0/Q4_1/F32 lane mapping、1024-thread rms_norm、GDN column-block
split、decode split-KV attention、`linear` epilogue（residual / silu_mul / sigmoid / softplus_affine）、model-level 单 sync、
rope table 缓存、
`conv1d_silu` / merged Q/K L2）：
- llama.cpp：`llama-bench -ngl 999 -fa on -ctk f16 -ctv f16 -p 128 -n 0 -r 1`
  为 prefill 1924.8 t/s；`-p 0 -n 16 -d 128 -r 1` 为 decode 72.2 t/s（depth 128）。
- instinct CUDA backend：prefill 373 t/s（128/0.343 s，CHUNK=128）、decode 当前 64.9 t/s（32-step 协议见下）
  （decode 该次测量是在未提交的工作树上得到的，meta 记为 `dirty: true`）。

当前 CUDA 路径仍是 bring-up（无 flash attention、8-token linear weight reuse），
且 engine 是 cold 进程测量（REPS=3）；prefill 的 engine 是 1 个 128-token forward，
llama.cpp 是单批 128，decode 两边均为 depth 128。decode 的演进：24.6 → 37.0 来自
4-unit lane mapping 与 model-level 单 sync，37.2 → 39.6 来自宽 block rms_norm 与
gdn_scan 的 column/key 切分，39.6 → 44.3 来自
decode split-KV attention，44.3 → 46.4 来自 Q5_K 的 Tokens=1 lane mapping，
46.4 → 47.3 来自 linear_residual epilogue，47.3 → 48.2 来自 silu_mul 折进
linear/rms_norm 写回，48.2 → 48.6 来自 GDN beta/alpha 折进 linear epilogue，
prefill 110.3 → 116.8 t/s 来自 8-token prefill tile；116.8 → 237.0 t/s 来自 prefill
tile 的 4-row warp tiling（同一份 activation 复用给 4 个 output row）；237.0 → 323 t/s
来自 Q4_0 prefill 全 tile 的 int8 dp4a（量化 activation；engine 内部 cpu↔cuda 的对比
从 1e-4 改为 tolerance）；323 → 340 t/s 来自 prefill chunk 默认 64 → 128（128-token
prompt 的 forward 边界从 2 次降到 1 次，0.396 → 0.375 s）；340 → 344 t/s 来自
gdn_scan 去掉每 token 的双 `__syncthreads`（0.3756 → 0.3716 s）；344 → 373 t/s 来自
Q5_K prefill full tile 的 int8 dp4a（0.3716 → 0.3432 s；activation 量化口径变化，
real-model prefill `max_abs` 0.113 → 0.159，tolerance 0.3，见 design 09 §6）。decode 始终 seq=1、
只走 Rows=1，chunk 改动不影响它；gdn_scan 在 decode 是 tokens=1，实测不变
（~64.9 t/s）；
48.6 → 50.6 为 run-to-run 漂移，50.6 → 52.9 来自 decode shape 的 lane loop 4x
unroll，52.9 → 61.3 来自 Q4_0 decode 的 Rows=1 dp4a（activation 量化）与 quantize
kernel 的 64-thread block，61.3 → 63.0 来自共享 normed 的 projection 组复用一次
量化，63.0 → 64.9 来自 `rms_norm_q4` 把量化 fuse 进 norm kernel（8 lanes/block、
float4；均 3 × 32-step runs，中位）。unroll 2/8、6 blocks/SM 与 Rows=4 decode dp4a 均低于当时
baseline（见 design 08）。rope table cache 只省掉每个 chunk 一次的 host 生成与 H2D（decode 每
token `past` 都变，不命中），对 decode 无贡献。这组数字用于跟踪优化，不作公平性能结论；同参数对比用
`compare_throughput.sh`。

`var/` 是默认 `INSTINCT_HOME`；改到其它磁盘时用 `$INSTINCT_HOME/models/...`。

输出三份：`<prefix>.meta.json`（commit、dirty、llama-bench 版本、model sha256、reps、NGL/FA/KV）、
`<prefix>.prefill.json`、`<prefix>.decode.json`。`instinct.sh` 输出
`<prefix>.meta.json` + `<prefix>.json`（prefill/decode 样本与均值）。

## 公平性

- 同 quant、同 context 分档、同 reps；KV 默认 `f16/f16`，可用 `KV=` 覆盖。
- 每次记录 llama.cpp commit 与 model sha256；重复跑可用 `MODEL_SHA256=` 跳过重算。
- decode 用 `-p 0`，prefill 不计。

## 新增 baseline

实现 `baseline/<name>.sh`：接受 model 参数，产出 meta + 分阶段输出，只写 `results/`。

## 数值对比（与 llama.cpp）

benchmark 的 public tool 是 `benchmark-tool`（`instinct_benchmark` 库 + CLI），
`llama-logits` 是端到端 comparison 的 reference dump backend。设计见
[`docs/design/09-benchmark-tool.md`](../docs/design/09-benchmark-tool.md)。
`inference/tests` 只有 kernel 的算子级测试通过 `instinct_benchmark_test` 引用
`benchmark/compare.h` 与 `benchmark/reference.h`；model/block 测试使用独立 golden 值。
reference 自身的正确性由 `benchmark/tests` 校验。生产 target 不依赖 benchmark。

| 层 | 比较方式 | 说明 |
|---|---|---|
| dequant | **bitwise**（memcmp） | 与 `ggml` 的 `dequantize_row_*` 逐字节一致 |
| 单算子 | ULP / 相对误差 | 与 llama.cpp CPU reference 对齐 |
| block 输出 | 绝对/相对容差 | fp32 下 max abs diff |
| 最终 logits | 容差 + top-1 一致 + KL/top-10 读数 | `compare_logits.sh`；分层口径见 09 §6 |
| token 流 | `matched_prefix` | `compare_generation.sh`；见 09 §7 |

**不承诺跨实现 bitwise**：summation order、FMA、SIMD 与 exp/cos 实现不同，独立实现的浮点结果
天然不同。整模型 bitwise 只在共享同一份 kernel 代码时成立，这与 kernel module「导入多元实现」
的目标冲突。

## 端到端 logits parity

默认 benchmark build 只编译 ggml；op parity 不需要 llama。端到端 logits parity 需要
`INSTINCT_WITH_BENCHMARK_E2E=ON`（会编译 llama CPU）：

```bash
cmake -B build-bench -S . -G Ninja \
  -DINSTINCT_WITH_BENCHMARK=ON -DINSTINCT_WITH_BENCHMARK_E2E=ON
cmake --build build-bench
benchmark/compare_logits.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf 1,2,3,4
# CUDA engine: add CUDA to the same tree and select it at runtime
cmake -B build-bench -S . -G Ninja \
  -DINSTINCT_WITH_BENCHMARK=ON -DINSTINCT_WITH_BENCHMARK_E2E=ON \
  -DINSTINCT_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-bench
BACKEND=cuda benchmark/compare_logits.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf 1,2,3,4
```

脚本用同一个 build tree 的 engine（`inference/instinct-cli --logits-out`）和 llama.cpp
（CPU、硬件默认线程数、F32 KV、flash attention 关闭）并行 dump 最后一个 token 的
logits，然后由 `benchmark-tool compare --top1 --topk 10` 裁决 tolerance 与
argmax，并打印 KL 与 top-10 overlap。
`BACKEND=cpu|cuda` 选择 engine model（默认 cpu），reference 始终是 llama.cpp CPU。
`KEEP=1` 会把 dump 留在 `benchmark/results/logits/`；`PREFILL_CHUNK` 控制 engine 的
分块 prefill。长 prompt 的容差口径与基线见
[`docs/design/09-benchmark-tool.md`](../docs/design/09-benchmark-tool.md) §6，不在此重复。

## 端到端 generation parity

logits 只覆盖一个位置；generation 覆盖连续 decode 的 KV/GDN state：

```bash
BACKEND=cuda INFERENCE_BUILD_DIR=build-cuda \
  benchmark/compare_generation.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  "$(seq -s, 1 128)" 16
```

`PENALTY_LAST_N/REPEAT/FREQ/PRESENT` 让两条 leg 用同一组 repetition penalty。
engine 用 `--max-new-tokens N --tokens-out FILE` 走 `generate()` 的 greedy 路径，
reference 用 `llama-logits --gen-tokens N --gen-out FILE`（到 EOS 提前停止），
`benchmark-tool tokens` 打印 `matched_prefix`。口径与读数见
[`09`](../docs/design/09-benchmark-tool.md) §7。

