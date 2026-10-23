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

MVP 尚未实现。首次实现时先做 **measure + store + parity** 三件事，
自动 propose 可以后置（先人工指定候选）。
