# Serving build defaults（decided）

## Context

论文实验和 serving 用的最快构建要手动打开三个 CMake 开关：`INSTINCT_KV_F16`（f16 paged KV
池）、`INSTINCT_WITH_FA3`（paged attention 走 vendored FlashAttention-3）、
`INSTINCT_WITH_CROQTILE`（CroqTile 生成的 linear arm）。三者原先默认都是 OFF，按默认值构建拿
不到这条快路径。

## Decision

2026-12-30：开发者要求默认值直接指向实测更快的实现。

| 开关 | 默认值 |
|---|---|
| `INSTINCT_WITH_FA3` | CUDA、SM90、能找到 CUTLASS headers（`CUTLASS_ROOT`，留空则取 `CROQTILE_ROOT/extern/cutlass`）时 ON |
| `INSTINCT_KV_F16` | 与 FA3 的条件相同 |
| `INSTINCT_WITH_CROQTILE` | 同上，且 `CROQTILE_ROOT` 指向 CroqTile checkout 时 ON |
| `INSTINCT_KV_ADMISSION` | CUDA 时 ON |

admission（机制与限制见 [cache-retention M10](../../benchmark/cache-retention.md)）不开时，24 GiB、
并发 4 的回放请求失败；串行单次回放看不出退化。

没有外部 headers 的构建（CPU、CI）前三个开关默认值不变：f32 池，不编 FA3 和 CroqTile。f16 不单独跟随
CUDA：[08](08-kernel-module.md) (h) 记录过手写 attention 上 f16 在部分长度更慢。

[21](21-kernel-dispatch.md) §6、[08](08-kernel-module.md) (h) 和
[28](28-capped-device-memory.md) 原先写默认 OFF，现指向本篇。

其它机制开关的默认值选型仍按 [27](27-kv-cache-feature-inventory.md) 的 ready 判据；本轮开发者
要求只看性能，不做数值对比。回放数据见
[benchmark/serving-defaults.md](../../benchmark/serving-defaults.md)。

## Tradeoffs

- 默认值只在 build 目录首次 configure 时判断；之后补 `CROQTILE_ROOT` 或关 f16，需要显式改
  对应开关。
- FA3 实例化明显增加编译时间。
- admission 下放不下的请求排队：并发时单请求延迟和 TPOT 高于串行，一个等待容量的请求会挡住
  它后面的队列。
- f16 与 f32 的输出差异未测；f16 池对逐层 host image 的限制见 [28](28-capped-device-memory.md)。

## Rejected alternatives

- 无条件默认 ON：没有 CUTLASS / CroqTile 的机器上 configure 直接失败。
- 把 CroqTile 和 CUTLASS vendor 进仓库：见 [21](21-kernel-dispatch.md) OPEN，本次不处理。

## OPEN

none
