# rsi/llm-finetune/

**P1，placeholder —— 尚未实现，不要在此目录写代码。**

## 意图

让 RSI 演化 **模型**，而不只是配置：

```
trigger
  → 自动收集 rollout（inference 侧）
  → 自动整理 / 过滤 / 去重（verifier）
  → 自动 fine-tune（SFT / GRPO，走 finetune 后端）
  → 自动评估：在「由 instinct serving 的 agent 任务」上测量
  → promote adapter 或回滚
```

关键点：评估不是离线 benchmark，而是**在真实 serving 的 agent 任务上**测量 ——
这要求 `harness/` 与 `contract/` 已经稳定。

## 依赖

| 依赖 | 为什么 |
|---|---|
| `finetune/` | 训练与 verifier 能力 |
| `contract/` | rollout record、adapter、eval result 的 schema |
| `harness/` | agent 任务的执行与测量 |
| `rsi/inference/` | 先能稳定跑通并度量，才有资格演化模型 |

## 为什么现在是 placeholder

模型演化会把「当前 benchmark」「数据来源」「评估口径」全部卷进来，
在 inference 侧尚未稳定、harness 只有 pi 的情况下开始做，只会得到不可比的结论。
先固定位置与意图，等 P0 端到端可用再启动。

## 启动条件（写在这里，防止过早开始）

- [ ] `rsi/inference/` 能自动完成 baseline → candidate → promote 全流程
- [ ] `harness/pi` 能稳定跑 agent 任务并产出可比较的指标
- [ ] `contract/` 的 rollout / adapter / eval-result schema 已冻结到 v1
- [ ] `finetune/` 能在目标显存档位上跑通一次 SFT 与一次 GRPO
