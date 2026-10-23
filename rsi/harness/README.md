# rsi/harness/

**P2，placeholder —— 尚未实现，不要在此目录写代码。**

## 意图

RSI 驱动的 harness 实验：例如自动演化 tool-use 策略、session 组织方式、prompt 结构，
并把「harness 行为」也纳入可测量的改进循环。

## 与顶层 `harness/` 的区别

| | 顶层 `harness/` | `rsi/harness/` |
|---|---|---|
| 性质 | 生产适配器 | 实验性、由 RSI 生成或搜索 |
| 稳定性 | 必须稳定 | 允许失败与回滚 |
| MVP | 只有 `pi` | 不启动 |

任何在 `rsi/harness/` 中被验证有效的做法，才允许毕业进顶层 `harness/`。
