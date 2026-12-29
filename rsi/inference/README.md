# rsi/inference/

**P0，实际实现。** 自动改进 instinct 的 inference 性能。

## Loop

```
baseline measure
  → propose candidate
  → build / configure
  → measure (same suite, same hardware)
  → parity check (vs reference logits)
  → decide (keep / revert)
  → store (var/rsi/runs/<run-id>/)
```

## 允许改动的范围

| 层 | 可变 | 不可变 |
|---|---|---|
| kernel | kernel 选择、tile/worker/warp 参数、bucket 大小 | 数学语义、数值精度要求 |
| quant | 走哪条 dequant 路径、group size | contract 中的格式定义 |
| scheduler | batching 上限、prefix cache 策略参数 | 对外 API 语义 |
| 执行模型 | Tier A / Tier B 的启用与路由 | 回退规则（Tier A 必须始终可用） |
| 配置 | 任何 `inference/models/<id>/plan` 字段 | model 权重本身 |

## 度量

- decode tok/s：1K / 4K / 32K / 128K context 分档
- prefill tok/s
- peak VRAM
- numeric parity：与 reference implementation 的 logits 容差
- 回归：整套 suite 不得有失败项

## 判定

候选只有在「**更快 且 无回归 且 parity 通过**」时才 promote；否则记录并回滚。
promote 的产物是一个新的 kernel plan / config，不是手改代码。

## 与 croqtile-tuner 的关系

思路同源：profile → idea → implement → measure → decide → store。
但 `rsi/inference/` 的输入输出必须落在 instinct 自己的 `kernel plan` 与 `run-manifest` 上，
不能直接把 tuner 的目录结构搬进来。

## 状态

v1 measurement foundation 已实现（[analysis 19](../../docs/design/19-perf-readout.md)）：

- `benchmark/harness/bench.py` 提供 versioned suite、run manifest、per-bucket
  median/MAD gate、confirm rerun、trend report 与 parity workflow；H800 GPU 1 的
  smoke/standard B0 baseline 与 CI smoke gate 已落地。
- promotion metric 与 hard gates 的机械定义见
  [19 §5](../../docs/design/19-perf-readout.md)；RSI 只消费 `benchmark.harness.bench`
  产出的 `gate.json` 中的 `promotable`（tier promotion=true、parity ok、无
  regression、required metric 齐全、`S >= 1 + 2%`）。build/ctest 由 RSI loop 负责，
  bench.py 不跑 build。128K 只 reject-only。
- `record_run.py` 把 run/gate/parity/baseline 复制到 `var/rsi/runs/<run-id>/`，写
  `contract/schema/eval-result.v1.json`（promote/hold/reject）；gate 的最终 verdict
  由 benchmark 计算，store 只做机械复核与归档。已有 eval-result 默认拒绝覆盖
  （`--force` 才替换）；gate parity=ok 时必须提供并校验 parity artifact hash。
  promotion 仍由人执行，
  自动 propose、interleaved A/B、A/A calibration、bootstrap CI 与 rollback 状态机
  尚未实现，见 19 OPEN。

使用：

```bash
# 单命令跑一轮：parity → run+gate → record（要求 clean tree；candidate = 当前 commit）
python3 rsi/inference/loop.py --model <gguf> --engine-build build-cuda-release \
  --bench-build build-bench --tier smoke \
  --baseline benchmark/baseline/expected-h800-qwen38-q4_0.json \
  --suite benchmark/suite/suite.v1.json
```

`--suite` 与 `--baseline` 都必填：suite 定 cases/parity，baseline 钉住
hardware/model/build identity，换机器或 checkpoint 要用自己的一对。

`loop.py` 只编排下面三个既有工具，不 build、不改配置；build/ctest 是调用者的
前置条件。dirty tree 在 parity 之前直接退出；parity 失败但已写出 artifact 时仍会
measure，让 gate 记 `parity=failed`、record 存 REJECT。artifact 落在
`benchmark/results/readout/`（`run` 目录保持可直接被 trend report 扫描），
gate 失败时仍会 record，并用 run 的 exit code 退出。`--skip-parity` 与
`--parity <path>` 用于调试或复用已有 artifact。

run 的目录名由 harness 自己决定，所以 driver 不再 glob 结果树：它传
`--handoff-out`，`bench.py run` 写一份 `instinct-handoff.v1`
（`contract/schema/instinct-handoff.v1.json`：run/gate 路径、run_id 与
gate status），driver 只读这一份指针；manifest 路径与 gate 细节仍从 artifact
本身读取，不重复记录。因此同一个 results root 上并行跑的其它 run 不会被误认成
本次的产物，缺 gate 时也能区分「测量没跑完」与「没写出 handoff」。

等价的手工步骤：

```bash
python3 benchmark/harness/bench.py run --tier standard --model <gguf> \
  --cli build-cuda-release/inference/instinct-cli --backend cuda \
  --parity benchmark/results/readout/parity.json \
  --baseline benchmark/baseline/expected-h800-qwen38-q4_0.json \
  --handoff-out /tmp/handoff.json   # 拿 run/gate 路径
python3 benchmark/harness/bench.py parity --model <gguf> \
  --engine-build build-cuda-release --bench-build build-bench \
  --out benchmark/results/readout/parity.json
python3 rsi/inference/record_run.py --run <run.json> --gate <gate.json> \
  --parity benchmark/results/readout/parity.json \
  --baseline benchmark/baseline/expected-h800-qwen38-q4_0.json
```
