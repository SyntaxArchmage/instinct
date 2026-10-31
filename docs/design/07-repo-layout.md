# 07 — repo layout 与抗 RSI 演进的结构约束

## Context

`inference` / `finetune` / `contract` 的边界已在 [01](01-inference-finetune-boundary.md) 与
[05](05-modules-and-host-language.md) 定下，但目录与所有权没有细化。
真正的风险不是「现在怎么放」，而是 **RSI loop 长出来之后会不会把结构撑破**：
adapter 版本爆炸、trajectory 数据膨胀、model/kernel 组合爆炸、训练侧需求渗进 inference。

## Decision

### 目录树

```
instinct/
├── AGENTS.md  README.md  LICENSE
├── CMakeLists.txt  CMakePresets.json
├── .claude/skills/human-dev/      # 增量开发 skill：候选 → 选择 → 最小改动
│
├── contract/                      # 唯一的跨边界契约；顶层，不属于 inference
│   ├── schema/                    # versioned JSON Schema
│   │   ├── rollout-record.v1.json
│   │   ├── adapter.v1.json
│   │   ├── run-manifest.v1.json
│   │   ├── eval-result.v1.json
│   │   ├── instinct-benchmark.v1.json
│   │   ├── instinct-build.v1.json
│   │   ├── instinct-compare.v1.json
│   │   ├── instinct-token-compare.v1.json
│   │   ├── instinct-handoff.v1.json
│   │   ├── instinct-server-parity.v1.json
│   │   ├── readout-run.v1.json
│   │   ├── readout-gate.v1.json
│   │   ├── readout-parity.v1.json
│   │   └── readout-baseline.v1.json
│   ├── cpp/include/instinct/contract/   # 生成的 C++ 绑定
│   └── python/instinct_contract/        # 共享 draft-07 subset validator；后续放生成绑定
│
├── inference/                     # C++/CUDA，单一 binary
│   ├── include/{kernel,loader,runtime,scheduler,frontend}/
│   │                              # kernel/: abi.h + kernel.h (types, Backend, inline API)
│   ├── src/{kernel,loader,runtime,scheduler,frontend}/
│   │   └── kernel/{cpu,cuda,vendor,croqtile}/
│   │                              # cpu: operators + thread pool; see 08-kernel-module.md
│   ├── models/<model-id>/              # 每模型：config + block 组合 + kernel plan
│   │                              # 不放 operator；只组合 kernel/ 提供的算子
│   ├── apps/{cli,server,gguf-inspect}/ # inspect: dev tool
│   └── tests/{unit,numeric,parity,e2e}/
│
├── finetune/                      # Python，独立 process
│   ├── pyproject.toml
│   ├── src/instinct_finetune/{loop,verifier,backends,rollout}/
│   └── tests/
│
├── rsi/                           # recursive self-improvement
│   ├── README.md                  # 阶段、约束、状态
│   ├── inference/                 # P0，实现：自动改进 inference 性能
│   ├── trajectory/                # P1：Langfuse 上的 trajectory 定义/存储/导出
│   ├── llm-finetune/              # P1，placeholder：自动数据 → fine-tune → agent 评估
│   └── harness/                   # P2，placeholder：RSI 驱动的 harness 实验
│
├── harness/                       # agent harness 适配器（生产）
│   ├── README.md                  # 插件接口
│   ├── pi/                        # MVP 默认且唯一
│   └── dsh/  claude/  opencode/   # placeholder
│
├── tools/                         # 离线 Python
│   ├── quantize/  convert/  adapter_merge/
│
├── scripts/                       # shell 入口（非构建、非库）
│   └── model-weights/             # 下载权重到 $INSTINCT_HOME/models/<org>/<repo>/
│
├── benchmark/                     # 外部基线与竞品测量；依赖 llama.cpp
│   ├── README.md
│   ├── llama_cpp.ref              # 固定的 llama.cpp reference commit
│   ├── setup_llama_cpp.sh         # 克隆并构建 third_party/llama.cpp
│   ├── include/benchmark/  src/   # instinct_benchmark（compare + reference）
│   ├── tool/                      # benchmark-tool
│   ├── tests/                     # reference 自身的标量校验
│   ├── suite/                     # versioned readout suite
│   ├── harness/                   # stdlib-only readout harness（subprocess，不 link inference）
│   ├── baseline/                  # manual smoke 脚本 + committed readout baseline
│   └── results/                   # gitignored
│
├── third_party/                   # cutlass / croqtile 后续以 submodule 引入
│                                  # llama.cpp 由 benchmark/setup_llama_cpp.sh 克隆，不入库
└── var/                           # gitignored 运行态；INSTINCT_HOME 可覆盖
    ├── models/  adapters/  runs/  cache/  rsi/
```

### 顶层包与 RSI 归属

顶层包：`inference/`、`finetune/`、`rsi/`、`harness/`、`tools/`、`contract/`、`benchmark/`。

`rsi/` 独立于 `finetune/`，因为 RSI 要同时驱动两侧。阶段、状态与各子目录职责由
[`rsi/README.md`](../../rsi/README.md) 拥有。

`harness/` 与 `rsi/harness/` 分开：前者是生产适配器，后者是实验场，验证有效后才毕业。
目录状态由 [`harness/README.md`](../../harness/README.md) 拥有。

### 所有权

| 目录 | 拥有者 | 允许依赖 |
|---|---|---|
| `contract/` | 无（spec） | 不依赖任何实现 |
| `inference/` | inference | `contract/` |
| `finetune/` | finetune | `contract/` |
| `rsi/` | rsi | `contract/`、frontend API、`finetune/` 的 CLI（P1 起）、`harness/` 的 CLI |
| `harness/` | harness | `contract/`、HTTP（OpenAI / Anthropic 兼容） |
| `benchmark/` | rsi | `contract/`（只读 schema 与 validator）、外部二进制（llama.cpp 等）、`ggml`；不 include/link `inference`；readout harness 只以 subprocess 调 engine binary，Python stdlib-only |
| `scripts/` | inference | 只写 `$INSTINCT_HOME`，不链接任何模块 |
| `tools/` | inference | `contract/` |
| `var/` | 运行期 | — |

唯一的反向测试边：`INSTINCT_WITH_BENCHMARK=ON` 时 `inference/tests` 的 kernel 测试单向
link `instinct_benchmark_test`。生产 target（kernel/models/apps）永不 link benchmark；
benchmark 永不 include `inference/`。`benchmark/compare_logits.sh` 与
`compare_generation.sh` 只以 external process 调用 engine binary，不构成 link/include
依赖边。

### 十一条不变量

| # | 不变量 | 违反后果 |
|---|---|---|
| I1 | `inference/` 永不 include / import `finetune/` | 训练概念渗入 engine |
| I2 | 所有跨边界数据只经 `contract/` 的 versioned schema | 格式漂移，静默不兼容 |
| I3 | `inference/` 源码中禁止出现 `training`、`gradient`、`optimizer`、`dataset` 等词（CI grep） | 边界靠人自觉，必然失守 |
| I4 | 运行态只写 `var/`（或 `~/.local/share/instinct`）；measurement 输出例外：`benchmark/results/`（gitignored）。绝不写 repo 其它位置 | run 不可复现、git 脏 |
| I5 | model-specific 代码只在 `inference/models/<id>/`；engine 不含 model 名 | 每加一个模型就改 engine |
| I6 | 生成物（kernel、绑定、bucket 变体）不入库；由 manifest 重建 | 仓库膨胀、生成物与源不一致 |
| I7 | adapter 文件是唯一的权重交接；无共享内存、无链接 | 回退路径消失，无法并行演进 |
| I8 | 每次 run 产出 `run-manifest`：code commit、model/adapter version、seed、config hash、kernel tier | 无法判断结果来自哪一版 |
| I9 | `rsi/` 不链接 `inference`，只经 frontend API 与 `contract/`；promote 前必须过 parity + regression | RSI 绕过验收，静默降质 |
| I10 | 生产 harness 只在顶层 `harness/`；`rsi/harness/` 的产物必须先毕业 | 实验代码混入生产路径 |
| I11 | **operator 只在 `inference/src/kernel/`**；`inference/models/` 只做 block 组合，不含算子实现 | 模型目录重新变成算子仓库 |

### RSI 演进会施加的压力，以及结构上的处置

| 压力 | 表现 | 结构处置 |
|---|---|---|
| **adapter 版本爆炸** | 每轮产生新 adapter，旧的不敢删 | `var/adapters/<model>/<adapter-id>/`，id = 内容 hash；`run-manifest` 引用 id |
| **trajectory 数据膨胀** | 数据无限增长 | **Langfuse 自托管**（外部服务）承担存储/检索/保留策略；repo 只保留映射与导出代码 |
| **model × arch × bucket 组合爆炸** | megakernel 变体数量失控 | Tier B 只对 hot model；变体由 `kernel plan` 生成，manifest 固化 |
| **训练侧想改 engine 行为** | 想加 per-request 训练钩子 | 只能走 `frontend` API；不满足则说明需求错位 |
| **评估口径漂移** | 新旧 run 不可比 | `eval-result.v1` + `run-manifest` 强制记录 |
| **单卡 rollout/training 争用** | 两个 process 抢显存 | `var/` 下的 lock + 显存预算协商；各自 load-compute-unload |
| **新 verifier / 新训练后端** | 改 loop 就碰 finetune 代码 | `backends/` 与 `verifier/` 定插件接口，loop 只依赖接口 |
| **多模型并行实验** | 手工改配置 | `models/<id>/` + 配置文件驱动，禁止运行时改代码 |

### 命名与版本

- schema 文件名带 `.vN`，**只增不改**；破坏性变更发 `vN+1`，两版可共存一段时间。
- adapter id、model id 用内容 hash，不用自增序号。
- kernel plan 引用 kernel 符号名，不引用文件路径（路径可变，符号名是契约）。

## Tradeoffs

- 顶层 `contract/` 多一层目录，换两侧不互相 import。
- I3 的 grep 是粗粒度检查，可能误伤注释；接受，因为边界的价值高于偶发误报。
- 生成物不入库 → 首次构建变慢，需要可复现的生成脚本与版本固定。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| contract 放进 `inference/` | finetune 就会依赖 inference 的目录结构，I1 失效 |
| 一个 `src/` 平铺所有 module | 无法用构建系统强制依赖方向 |
| megakernel 变体入库 | 组合爆炸，仓库不可维护 |
| 把 RSI loop 塞进 `finetune/loop/` | loop 会持有 inference 语义；RSI 需要独立演化 |
| `rsi/harness/` 直接放生产适配器 | 实验代码会污染生产路径（I10） |
| 一次实现 pi / dsh / claude | MVP 范围失控；先用 pi 验证闭环 |

## OPEN

- none（`var/` 用 repo 内目录 + env override；`rsi/inference` 在 MVP 人工给候选。
  见 [05](05-modules-and-host-language.md) 的 MVP implementation choices）
