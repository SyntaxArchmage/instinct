# Serving benchmark：Qwen3.8-27B

采集入口共用 `serving_replay.py`，离线绘图单独运行。单点和 Matrix 为每个引擎保留 `1 / 2 / 4 / 8 / 16` 五档结果，失败也占一行。
不按 `wall` 排名，不选 best batch，不做跨 batch 聚合。End-to-End 柱状图如何筛选由绘图阶段决定。
`instinct` 是 Pokemon 的 engine ID。以下命令均从 `instinct/` 根目录执行。

## 入口和范围

| 入口 | 固定项 | 扫描维度 | 默认行数 |
|---|---|---|---:|
| `serving_benchmark.py` | Qwen3.8-27B、Owner、24G | 3 engines × 5 lanes | 15 |
| `serving_matrix.py` | `new-e2e` / Table 4，Qwen3.8-27B，24/48/80G | 3 tiers × 3 workloads × 4 engines × 5 lanes | 180 |
| `serving_pressure.py` | `new-pressure`，仅 Pokemon、Owner | (6 fixed + 4 sized) × host on/off，独立运行 | 20 |

Matrix 是**同模型跨场景**，不是同场景跨模型。`fast` 和 `full` 默认都只测 24/48/80G；`full` 指完整 replay，不是六档预算。
Matrix 不会触发 `new-pressure`。后续新图也应单独建入口、独立保存数据，按 label 而不是易变的图号区分。
`server_matrix.py` 是现有的 server suite runner，按 `server-suite.v1.json` 跑场景，不是这里的 trajectory Matrix。
同场景跨模型的历史来源见 `new-models`；上述入口都不会切换到其他模型。

### 只审核，不启用 GPU

```bash
python3 -B benchmark/harness/serving_benchmark.py --dry-run
python3 -B benchmark/harness/serving_matrix.py --dry-run
python3 -B benchmark/harness/serving_matrix.py --tiers 32 40 64 --dry-run
python3 -B benchmark/harness/serving_matrix.py --fast --dry-run
python3 -B benchmark/harness/serving_matrix.py --fast 300 --concurrency 1 2 4 8 16 --dry-run
python3 -B benchmark/harness/serving_pressure.py --dry-run
mkdir -p benchmark/results/examples
python3 -B benchmark/harness/serving_benchmark.py --example-csv > benchmark/results/examples/single-synthetic.csv
python3 -B benchmark/harness/serving_matrix.py --example-csv > benchmark/results/examples/matrix-synthetic.csv
python3 -B -m unittest discover -s benchmark/harness -p test_serving_replay.py
```

`--example-csv` 只向 stdout 写与正式 `summary.csv` 同一 schema 的假数据，不加载模型、trajectory 或外部 framework。
每行 `data_kind=synthetic`，含人为安排的 OOM、timeout 和空值，**不能用于性能结论或论文图**。
本机旧版六档计划的审核快照在 `benchmark/results/serving-review-20261231/`（gitignored，不代表当前默认范围）：
`single-conditions.csv`、`matrix-conditions.csv`、`matrix-ext-conditions.csv` 是计划，不是结果；
`{owner,agentx,freeinference}-requests.csv` 是转换后的逐请求清单；`{single,matrix}-synthetic.csv` 是格式样例。

### 确认配置后才运行

```bash
python3 -B benchmark/harness/serving_matrix.py --fast --gpus 0 1 --tag fast-r1
python3 -B benchmark/harness/serving_benchmark.py --gpus 0 --fast 60 --concurrency 4 --tag owner-24g-c4
python3 -B benchmark/harness/serving_benchmark.py --fast --tag fast-owner-r1
python3 -B benchmark/harness/serving_benchmark.py --tag owner-r1
python3 -B benchmark/harness/serving_matrix.py --tag full-r1
```

各入口有独立的结果目录；Matrix 包含 Owner 24G，不自动复用单点结果。
如需六档数据，显式传 `--tiers 24 32 40 48 64 80`（360 组），或另用新 tag 补 `--tiers 32 40 64`。

- 默认 `--gpus 0 1`。单点默认 `--engines instinct sglang vllm`，Matrix 另包含 `llama`，都支持 `--lanes 1 2 4 8 16`（别名 `--concurrency`）；
  Matrix 另支持 `--tiers`、`--workloads owner agentx freeinference`。每组默认一次，重复测量换 `--tag`。
- 不传 `--fast` 或 `--smoke` 时为 `full`。`--fast` 等同 `--fast 60`，可传正整数秒；改变时长须换 tag。
  `--smoke` 只跑每个 session 的第一轮。两种短测互斥，不能当作完整回放。
- 单卡单实例，不做 tensor parallel。两卡各自领取独立任务；繁忙卡等待，空闲卡继续领任务。
  首次领取任务后，调度器跨点持有该卡的 `flock` 到队列结束。锁只协调遵循同一协议的脚本，不能阻止外部 CUDA 进程。
  采样发现外来 compute PID 判失败。`full` 和 `smoke` 每组上限 4 小时，`fast` 上限为窗口加 120 s（含启动和清理），不因一组失败取消余下任务。
- 以相同命令和 tag 续跑，`complete`、`failed` 都保留；中断目录归档后再排队。输入或配置改变须换 tag。
  想重测失败点，用新 tag 加 workload、tier、engine、lanes 过滤。全部处理后，只要存在失败，队列返回非零。

### 独立的 host pressure 对照

`serving_pressure.py` 不属于 Table 4 队列。`--profile fixed` 用 16 sessions、scale 8、lanes 2 扫六档；
`--profile sized` 按 40/48/64/80G 分别用 12/16/20/24 sessions，scale 4、lanes 2/2/4/4。
每个形状只改变 `host_cache=on/off` 及依赖该 tier 的 preclean。`expected_shape` 和 `working_set_tokens` 取自历史完整轨迹；
横轴为所有 session 的最后一次 prompt 长度之和除以 host-on 的 `gpu_pool_tokens`，纵轴为 off/on 的 mean latency 比。
使用当前 F16 KV build，不假定与历史 f32 数据相同。结果在 `benchmark/results/serving-qwen38-27b-pressure/<mode>/<tag>/`。

### Fast：时间窗口，不是缩小 fixture

- Matrix 按计划先跑 24G Owner 20 组，再继续其他 workload 和 tier；
  不必另起单点。每组都校验完整的 480 条输入形状，保留原来 16 个 session 的请求顺序、长度、共享关系和引擎配置。
- 从第一个 workload 请求发出前开始计时，不含模型加载、health check 或 baseline precision probe。
  到指定窗口末尾不再发送请求，截断在途流。若全部请求提前完成则以实际完成时间为准。
  排队等待 GPU、整队列的 manifest 校验不计入单组预算。启动过慢、超时或真实请求异常保留 `failed` 行。
- `duration_s` 是目标窗口，`wall_s` 是计量分母，`wall_s_with_startup` 包括 server 启停。
  `requests_started` 是已发出请求数，`requests` 是窗口内完整返回数，`requests_censored` 是到点仍在途数。
  `replay.json` 保留 `observation.start/end`、完整输入 `input_shape_sha256` 和完成请求；CSV 的
  `shape_sha256` 对应实际完成子集，各引擎可能不同。`complete` 在 fast 下指测量窗口有效，不代表完成 480 条。
- TTFT、TPOT、latency、重算比例只统计完整返回的请求。吞吐和 Goodput 也只数完整请求，分母是**整个窗口**，
  不是末个完成请求的结束时间。未完成请求已经返回的部分 token 不计入吞吐。能耗和 peak memory 按窗口采样。
  零完成时吞吐、Goodput 为 0，无法计算的延迟和能耗/token 留空，必须结合完成数和截断数解读。
- Fast 适合初筛，不是稳态证明：各 workload 会从开头重放，早期 cold cache 和长请求截断均可能影响结果，
  尤其是高并发的 P99、重算率和 peak。不同 mode 不拼成同一条曲线，正式结果需用 `full` 复核。

对照 [上一轮 plain 回放](../serving-defaults.md) 的 Owner 24G、lanes 1：在同一份历史 `replay.json` 中，
按 `start + latency <= min(start) + 60` 截取完整请求，再和全程 480 条比较。下表是历史记录重算，
不是当前队列的结果或可套用的校正系数。三个 workload 的计划请求数相同，token 总量见下文。

| 历史 run | 首分钟完成 | TTFT P50 秒：首分钟 → 全程 | 重算率：首分钟 → 全程 |
|---|---:|---:|---:|
| `cmp-ours-nopdl-l1-01` | 29 | 0.640 → 0.170 | 39.0% → 3.9% |
| `cmp-sglang-plain-l1-01` | 10 | 0.908 → 0.150 | 75.4% → 4.9% |
| `cmp-vllm-plain-l1-01` | 11 | 0.507 → 0.158 | 68.3% → 7.1% |

## 执行条件

运行需要 Linux `/proc`、`nvidia-smi`、CUDA、两张 H800 PCIe（也可显式只选一卡）和本机的以下输入。
脚本只读相邻仓库的输入，**不调用论文的 campaign、作图或写回命令**。

| 输入 | 位置（相对 `instinct/`） |
|---|---|
| Pokemon Release server、CMake cache | `var/defaults/croq/inference/instinct-server`、`var/defaults/croq/CMakeCache.txt` |
| Pokemon 权重 | `var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf` |
| SGLang / vLLM 权重和环境 | `../instinct-paper-private/models/RedHatAI/Qwen3.8-27B-INT4-kv16/`、`../instinct-paper-private/envs/{sglang,vllm}/` |
| llama.cpp | `var/llama-build/bin/llama-server`，与 Pokemon 共用 GGUF |
| Replay、限容、指标 | `../instinct-paper/scripts/{replay,vram_cap,metrics}.py`、本目录 `agentx_replay.py` 和 `bench.py` |
| PDL shim、SGLang host pool 校验 | `../instinct-paper-private/diag/sglang-gap-persistent/pinned-pool-validation/{nopdl_shim,verify_sglang_host_budget.py}` 及 `../instinct-paper/scripts/shims/` |
| Owner、FreeInference、AgentX | `../instinct-paper-private/traj.jsonl`、`../instinct-paper-private/freeinference.jsonl`、`benchmark/data/agentx/traces.jsonl` |

### VRAM tiers

采用论文 `scripts/matrix.py:51` 中六个 tier 的前三项，**不**把标称 GB 直接乘 1024。
`vram_cap.py` 在物理卡上占住超额 VRAM，模拟容量而非算力、带宽或消费卡本身。实际剩余值见 `run.log`。
Matrix 四方 host cache 预算都是 32 GiB，不是整个 server 的 host RAM 上限。

| Tier | VRAM limit MiB | Pokemon reserve MiB | Cache entries | vLLM utilization（81559 MiB 卡） |
|---:|---:|---:|---:|---:|
| 24 | 24564 | 3584 | 12 | 0.2850000 |
| 32 | 32607 | 7168 | 32 | 0.3783177 |
| 40 | 40960 | 9216 | 48 | 0.4752320 |
| 48 | 49140 | 12288 | 64 | 0.5701392 |
| 64 | 65536 | 16384 | 96 | 0.7603713 |
| 80 | 80000 | 20480 | 128 | 0.9281876 |

### Workload 和请求顺序

正式回放：16 sessions × 30 requests = 480，`seed=1`、`scale=4`、`share`、`interleave`、closed loop、
零人工 gap、greedy、按轨迹生成指定长度。每组重启 server。Owner 使用非 subagent 的合格 streams 抽样；
FreeInference 读取已准备好的 fixture；AgentX 可包含 subagent 请求。固定的是请求形状和 prefix 关系，不是原文。
用合成 token 构造 prompt，把各自引擎的输出写回同一 stream 的后续 prompt，不做输出数值对拍。

| 论文记号 | workload ID | 原始 window | 输入 tokens 合计 | 输出 tokens 合计 | 最大输入 + 输出 |
|---|---|---:|---:|---:|---:|
| A | `owner` | 131072 | 7512176 | 103980 | 32414 |
| B | `agentx` | 122880 | 7932704 | 98744 | 31183 |
| C | `freeinference` | 131072 | 5648160 | 56433 | 29188 |

AgentX 用 131072 时有请求总长 33443，超过 baseline 的 32768 context；当前收窄采样 window 而不是截断某一家的请求。
正式数据核对排序后的 `(trace, req, len, out)` 的 SHA256，见 `serving_replay.py` 的 `SHAPES`。
Owner 首两轮原长 `25062/390`、`25918/228`，回放为 `6256/98`、`6464/57`；输入按 64-token block 缩到 16，输出按比例取整且至少 1。

`lanes` 是同时工作的 client 线程数，每个最多一个在途请求，**不是**模型份数或每步实际 batch。
同一实例共享一个 GPU pool 和 host cache。Session `index` 分给 `index % lanes`，各 lane 内按 turn 轮转。
例如 4 路时 lane 0 依次访问 sessions 0、4、8、12 的第 0 轮，再访问它们的第 1 轮。
16 路时每 lane 恰好一个 session，因此不再上探 32。`server_cap=lanes`，仅约束上限，调度仍由引擎决定。
`effective_cap` 是配置或日志解析出的上限，不是实测 batch 宽度；SGLang 可能因 state slots 将请求上限 8 降至 1。

### Engine 设置

- Pokemon、SGLang、vLLM 关闭 PDL 和 CUDA Graph。Pokemon 用 `INSTINCT_NO_PDL=1`，此 server 路径不启用 Graph。
  两家 framework 使用 `nopdl_shim`、`TRTLLM_ENABLE_PDL=0`、`SGLANG_DEEPGEMM_PDL=0`、`VLLM_LORA_DISABLE_PDL=1`。
  校验 framework 日志，不等于对每个第三方 kernel 做逐 launch 审计。KV 为 16 bit、recurrent state 为 FP32。
  Q4_0 GGUF 和 RedHatAI INT4 不是同一权重格式；这是系统比较，不是同一 kernel 的对拍。
- **Pokemon**：沿用 [历史消融](../serving-defaults.md) 支持的整体快路径，而不是打开所有实验开关。
  Release + CUDA、CroqTile、FA3、F16 KV、KV admission、Tiny Prefill Split（FA3 下不生效）；
  `paged_radix`、shared prefix、generated token caching、pending dedup、`host_offload`、`INSTINCT_PREPIN_HOST_CACHE=1`。
  `prefill_chunk=128`、`preclean_tokens=32768`，关闭 idle prefetch 和 mixed prefill。Device/host token 上限
  1048576/262144，实际 GPU pool 受预算和并发影响。这不是所有 workload 上的全局最优证明。
- **SGLang**：`--max-running-requests` 跟随 lanes；`--mem-fraction-static 0.91`、`--mamba-full-memory-ratio 0.65`、
  `--chunked-prefill-size 2048`，prefill/decode graph backend 均 `disabled`。HiCache 的 34 是十进制 GB；
  用日志中三个 `mlock` 地址区间核对实际分配不超过 32 GiB，不能直接用 34 当 GiB。
- **vLLM**：`--max-num-seqs` 跟随 lanes，prefix caching、native KV offload 32 GiB、`--max-num-batched-tokens 2048`。
  `--enforce-eager` 同时影响 `torch.compile`，不能把差异仅归因于 Graph。Utilization 相对物理总量：
  `0.285 × limit_mib / 24564 × 81559 / physical_mib`，是从 24G 延展的设置，不代表逐档已调优。
- **llama.cpp**：`--kv-unified`、`-np` 跟随 lanes、`--cache-ram 32768`、`-cms 512 --no-cache-idle-slots`，沿用本机 build 的 Graph 设置。
  24/32/40/48/64/80G 分别使用 98304/225280/360448/491520/753664/917504 个 device tokens，80G 沿用论文 sized load 的预留。

## CSV 与原始记录

正式根目录在 `benchmark/results/serving-owner-24g/full/<tag>/` 或
`benchmark/results/serving-qwen38-27b-matrix/full/<tag>/`。短测把 `full` 换成 `fast` 或 `smoke`。
`manifest.json` 记录计划、KV、环境及输入 hash；`summary.csv` 每个 job 一行，按计划顺序原子更新。
每个 job 目录保存 `settings.json`、`run.log`、`server.json`、`replay.server.log`、`memory.jsonl`；
回放完成有 `replay.json`（请求、samples、版本、commit 和命令等），校验通过再写 `metrics.json`。
早期失败可能只留下部分文件，保留可用日志，不构造缺失值。

| CSV 字段组 | 含义 |
|---|---|
| `data_kind`, `mode`, `model`, `workload`, `tier`, `engine`, `lanes`, `server_cap`, `effective_cap` | 区分输入和条件。完整实测要求 `measured`、`mode=full`、`status=complete`、`requests=sessions × turns` |
| `status`, `error`, `exit_code`, `job`, `gpu` | `queued` → `running` → `complete` / `failed` / `interrupted`。失败不删行，缺测留空，不填 0；校验失败时进程仍可能返回 0 |
| `ttft_p*_s`, `tpot_p*_ms`, `latency_p*_s` | 客户端流式测量 P50/P90/P99。TTFT、latency 用秒，TPOT 用毫秒；另有 mean、sum、stall P99 |
| `wall_s`, `wall_s_with_startup` | 首请求发出至末请求完成；另列包含启动和退出的回放耗时 |
| `requests_per_s`, `prompt_tok_per_s`, `output_tok_per_s` | 全程请求、输入、输出吞吐；分母为 `wall_s` |
| `goodput_*_req_s`, `slo_*_pct` | TTFT/TPOT 同时达标的请求数除以 `wall_s` 及其比例；三组阈值 `1s/50ms`、`2s/100ms`、`5s/100ms`，论文当前用最后一组 |
| `recomputed_pct`, `computed_prompt_tokens`, `power_w`, `energy_j_per_output_tok` | prompt 重算比例与数量、平均 GPU 功耗、每个输出 token 的能耗；无法观测时留空 |
| `gpu_pool_tokens`, `capacity_waits`, `pinned_pool_bytes`, `sampled_running_max` | GPU pool 容量，以及引擎特有的 admission waits、SGLang pinned pool、vLLM 日志采样到的运行请求峰值 |

**Peak Memory 分开读**：主指标是 `peak_gpu_mib` 和 `peak_host_pss_mib`。前者求同一采样中 server 进程树的
GPU memory 之和，排除限容进程；后者从 `/proc/<pid>/smaps_rollup` 按比例分摊共享页，不含 client。
`peak_host_rss_mib` 可能重复计算共享页。`peak_combined_mib` 是同一轮采样的 GPU + host PSS 再取最大值，
不是两个独立峰值相加。例如两轮分别为 `(22,20)` 和 `(18,32)`，独立峰为 22、32，合计峰是 50，不是 54。
无前缀为 serving 窗口；`lifetime_` 包含启动阶段。每次采样后等待 0.5 s（fast 为 1.5 s），实际间隔还含读取开销，
时间和 `read_s` 见 `memory.jsonl`。这些是进程级采样峰值，可能漏掉瞬时峰值，不是 KV 有效载荷或存储节省的直接证明。

## 从 Matrix 离线绘图：固定 concurrency 4

两条命令分别对应 `fig:conc` 和 `fig:new-e2e`。只读 Matrix，使用已有 Matplotlib 和采集时的
`metrics.py`、`verify_sglang_host_budget.py`；不启动 server，不占用 GPU，不调用论文生成器。
要拷贝整组结果目录，不能只拷贝 `summary.csv`。单点默认不测 llama.cpp，不能直接替代四方 Matrix。

```bash
run=benchmark/results/serving-qwen38-27b-matrix/fast/20261231-table4-60s
out=benchmark/results/figures/20261231-c4
python3 -B benchmark/harness/serving_concurrency.py "$run" --output "$out"
python3 -B benchmark/harness/serving_e2e.py "$run" --output "$out"
```

- `serving_plot.py` 按 `lanes=server_cap=4` 取实测，核对启动参数，从原始 replay、memory 和 server log
  重算指标并与 `metrics.json` 比对。加 `--require-effective-four` 时，只要完成点的 `effective_cap` 不是 4 就拒绝绘图。
  这仍然不是逐步测得的 batch。上述 24G Owner 中 SGLang 请求 `--max-running-requests 4`，日志报告 1。
- `conc-c4.{png,pdf,csv}`：Owner 24G 四方指标；`timeline.csv` 是 SGLang 和 Pokemon 的逐请求记录。
  时间线按 `trace % 4` 还原 client lane，最多显示前 90 s。`full` 右侧取整个 replay；`fast` 只计窗口内完成的请求，
  不补画被截尾的请求。60 s 版本不是论文要求的 90 s 时间线加全程指标。
- `new-e2e-c4.{png,pdf,csv}`：每组按同一 workload、tier 的 llama.cpp 归一化。CSV 保留完成点的原值；
  四方不全标 `Incomplete`，分母为零或指标缺失标 `N/A`。队列推进后重跑即可，不推算、不跨 concurrency 选优。

## 论文图到采集脚本的核对表

2026-12-31 10:27（UTC+8）只读核对 `../instinct-paper/` 的 `paper/main.tex`、`main.aux`、`eval_proposed.tex`、
`eval_current_figs.tex` 及数据生成脚本。以下 `scripts/` 和 `data/` 均相对论文仓库。图号会变，以 label 为准。
当前 `proposedtrue`：Fig. 14–21 是主评测，22–25 是追加的旧图。图表生成器不是采集器；
`scripts/proposed_eval_figs.py` 中含投影规则，`data/figures/proposed_projection.csv` 的 479 行是**数值条目，不是 479 个 job**。
此表仅做映射，不会自动更新论文数据或图。旧测量、推算值和示例数据均不能冒充新的实测值。

**逐图入口核对**：此版 Fig. 14 和 17 有独立离线分析脚本，复用同一个 Matrix。Fig. 18、19、21 没有覆盖整张图的
独立采集入口，只有分项实验和共享 `proposed_eval_figs.py` 中的函数。Fig. 20 的 `device_test.py` 是独立的单设备
采集入口，跨设备汇总仍共用生成器。附加的 Fig. 22–25 都走共享 `eval_data.py`，没有一图一脚本。

| Figure / label | 现有数据 → 生成链 | 需要的采集或复核 |
|---|---|---|
| 1 `growth` | `scripts/context_growth.py` → `context_growth.csv` | 从 Owner 原始记录重算，非 GPU replay |
| 2–4 `kv`, `paging`, `radix` | `paper/main.tex` TikZ | 结构示意，无实测曲线 |
| 5 `workload` | `freeinference_stats.py`、`single_vs_multi.py`、`freeinference_openings.py` → `fig1_life_agent.csv`、`fig1_life_multi.csv`、`fig1_open.csv` | 复核 FreeInference 与 Mooncake 统计；`token_lifetime.py` 的 chat 曲线不是当前 multi 曲线 |
| 6–13 `pain`, `tree`, `def`, `story`, `pipe`, `compare`, `extent`, `fork` | `paper/main.tex` TikZ | 算法、示意尺寸和时间线，不用模拟 benchmark 值替换 |
| 14 `new-e2e`、Table 4 | `serving_matrix.py` → `serving_e2e.py`；原图表 `proposed_f1.tex` | A/B/C × 24/48/80G × Pokemon、SGLang、vLLM、llama.cpp × 五档 concurrency，绘图只取 4 |
| 15 `new-pressure` | `serving_pressure.py`；旧链 `eval_data.py:sweet_spot` → `eval_gain*.csv` → `proposed_f3.tex` | 只在单独请求时采集 host on/off，fixed/sized 分开 |
| 16 `new-scaling` | `eval_data.py:scaling_figure` → `eval_scale_{memory,lanes,context,sessions}.csv` → `proposed_f4.tex` | 除 VRAM、lanes 外还有 48G 的 8/16/32K context 和 8/16/32 tasks；需单变量扫描，不用 16 lanes 代替 16 tasks |
| 17 `conc` | `serving_matrix.py` → `serving_concurrency.py`；原图 `proposed_conc.tex` | 24G A，四路 client，严格版本需额外检查四方 effective cap 和 full replay |
| 18 `new-designs` | `eval_steps.csv`、`fa3-24g/*.counters.txt`、`eval_scale_siblings.csv` → `proposed_f5.tex` | 分别补 none/whole/block、write-through/dual/preclean（旧 gap 0.5 s）、`fanout.py` 2/4/8 siblings、100K shared-prefix kernel 1/2/4/8；后者当前是估算 |
| 19 `new-waterfall` | `data/matrix/share/24g`、`data/replay-cap/24g` → `proposed_eval_figs.py:waterfall` → `proposed_f6.tex` | 逐步加入 host blocks、kernels、F16 KV，另测 llama.cpp；不要用最终快路径代替各步 |
| 20 `devices` | `device_bundle.py` / `device_test.py` → `data/device/` → `proposed_devices.tex` | portable build，H800 cap 12G/24G 和真实 4090/5090 分开；后两项旧图为推算 |
| 21 `new-models` | `device_test.py`、`matrix.py:additional_jobs`、`fa3-24g/` → `proposed_f7.tex` | 固定场景跨模型需独立计划。旧图混用 Qwen3.8-27B 24G、Qwen3.5-9B 12G、Mistral 24B 24/48G，Llama 3.1 8B 12G 为推算；未发现覆盖全部模型的统一固定场景入口 |
| 22 `e2e` | `eval_data.py:end_to_end_figure` → `eval_serving_*.csv`、`eval_metrics.tex` | 对应 `new-e2e` 旧版，需同协议的 llama.cpp 数据 |
| 23 `scaling` | `eval_gain*.csv`、`eval_scale_*.csv` | 对应 `new-pressure` 和 `new-scaling`，另有 no-host 对照 |
| 24 `shares` | `matrix.py` 的 `share` 和 replay-cap → `eval_data.py:share_cube` → `eval_shares.tex` | 3 个开关全部 8 种组合做 Shapley；不是 Fig. 19 的顺序差值 |
| 25 `mech` | `engine_bench.sh` → `fanout.py`、`single_stream.py`；另读 `eval_steps.csv` | 复核 host 粒度、8K 共享前缀 fanout、单请求 prefill/decode。siblings 的 llama.cpp 列对应 `fanout-split-nohostcache.json`，off/on 对应 `fanout.json` 的 paged ± dedup |

**已对齐显存预算，不等于已复现旧图的 load。** 新 Matrix 固定 16 sessions、scale 4，只扫场景和并发。
旧 `data/figures/eval_settings.tex` 的 Owner `sized load` 如下；旧图中的 A/B/C 也有依赖投影的点，
例如 C 曾按 Mistral 的 C/A 比例推算。换成新数据时必须选择一致口径，并单独补齐 baseline、控制组和跨模型/设备实测。

| 旧 Owner 条件 | 24G | 32G | 40G | 48G | 64G | 80G |
|---|---:|---:|---:|---:|---:|---:|
| sessions | 16 | 16 | 12 | 16 | 20 | 24 |
| lanes | 2 | 2 | 2 | 2 | 4 | 4 |
| scale | 8 | 8 | 4 | 4 | 4 | 4 |
