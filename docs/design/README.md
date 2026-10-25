# instinct — design notes

`instinct` 的 design 记录索引。文件格式与写作规则见 [`AGENTS.md`](../../AGENTS.md)；
本页只负责索引与汇总 open questions。

## Index

| File | Topic | Status |
|---|---|---|
| [01-inference-finetune-boundary.md](01-inference-finetune-boundary.md) | `inference` module 纯做推理，`finetune` module 为独立 process；不用 long-lived branch | decided |
| [02-inference-vs-finetune-split.md](02-inference-vs-finetune-split.md) | 为什么 GitHub 上 inference 与 fine-tuning framework 大多分离 | analysis |
| [03-rsi-minimal-features.md](03-rsi-minimal-features.md) | 动态 infer → collect → RL/SFT 闭环所需最小 feature set | analysis |
| [04-inference-engine-landscape.md](04-inference-engine-landscape.md) | 开源 inference engine 竞品调研：consumer / serving / RL / RLM 四层，quant 路线与空位 | analysis |
| [05-modules-and-host-language.md](05-modules-and-host-language.md) | module 划分、host language、kernel 四路径、Tier A/B、**MVP milestone 与 hot model Qwen3.8-27B** | decided |
| [06-finetune-landscape.md](06-finetune-landscape.md) | consumer GPU fine-tune 竞品；**peak VRAM 优先**；当前 Unsloth，终态 self-built fixed trainer | decided |
| [07-repo-layout.md](07-repo-layout.md) | repo 目录结构（含 `rsi/trajectory`、`harness/`、`benchmark/`）、所有权、十一条不变量、RSI 演进压力 | decided |
| [08-kernel-module.md](08-kernel-module.md) | kernel module：单一 C ABI + 函数表 backend、目录、算子集、导入前沿实现的统一方式 | decided |
| [09-benchmark-tool.md](09-benchmark-tool.md) | benchmark 作为 tool：`instinct_benchmark` 库 + `benchmark-tool`，tests 直接引用其接口做算子级精度对比 | decided |

## Open questions

- 第一个 CUDA operator 选哪个（`linear` / `rms_norm` / `attention`）？
- C ABI 版本化：符号前缀 `ik_v1_*`，还是单独的版本查询符号？
- benchmark reference 第一版只做 `dequantize`（bitwise），还是同时做 `rms_norm` / `linear`？
- `benchmark-tool` 是否需要 `baseline` 子命令，还是性能基线完全留给 shell 脚本？