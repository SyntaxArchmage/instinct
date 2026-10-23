# rsi/

RSI（recursive self-improvement）相关源码的统一入口。**目标不是训练更强的通用模型，
而是让 instinct 自己改进自己。**

早期版本只改进 **inference performance**；模型演化留到后续阶段。

## 阶段

| 阶段 | 目录 | 状态 | 做什么 |
|---|---|---|---|
| P0 | `rsi/inference/` | **实现** | 自动搜索更快的 inference 配置与 kernel 方案 |
| P1 | `rsi/trajectory/` | placeholder | 用 **Langfuse** 定义与存储 trajectory 数据，导出训练集 |
| P1 | `rsi/llm-finetune/` | placeholder | 自动收集数据 → fine-tune → 在 agent 任务上评估 → 演化模型 |
| P2 | `rsi/harness/` | placeholder | RSI 驱动的 harness 实验 |

生产用的 harness 适配器在顶层 [`harness/`](../harness/)，不在 `rsi/harness/`。

## 硬约束

- 边界、manifest 与运行态约束见 [07](../docs/design/07-repo-layout.md) 的 I2 / I8 / I9；
  RSI run 写 `var/rsi/runs/<run-id>/`，不进 git。
- 任何被 RSI 产生的方案，promote 前必须过 numeric parity 与 regression suite（I9）。
- P0 之前不写任何 P1/P2 代码；placeholder 目录只保留 README，用于固定位置与意图。
