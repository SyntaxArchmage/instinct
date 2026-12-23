# 27 — KV cache feature 盘点与 ready 判据

Status: analysis

## Context

「ready」的定义（开发者确认）：所有规划的 todo feature 实现；每个 feature 都通过 regression 验证；每个 feature 的 default 取性能最优的 setting。

本文只列 feature 的现状和 ready 判据。每个 feature 的设计、验证结论仍写在各自的 owning topic（22、25、26），这里不重复。

## Inventory

| Feature | 来源 | 现状 | 无损 |
|---|---|---|---|
| `idle_prefetch` | 25 待做 | 未实现，无 config key | 是 |
| `async_offload` | 25 待做 | 未实现；`PrefillCache::demote` 同步执行 | 是 |
| lossless perf 候选 | 26 OPEN | 未实施（6 项，见 26 OPEN） | 是 |
| mixed paged/contiguous batch | 22、25 尚未实现 | 未实现 | 是 |
| mixed-representation clone | 22、25 尚未实现 | 未实现 | 是 |
| GDN recurrent state 跨 session 复用 | 22、25、26 OPEN | 设计未做 | 是 |
| 外部缓存接口（Redis 等） | 25 待接线 | 接口、格式、预算未定义 | 是 |
| `kv_tier` 量化阶梯（fp16 / int4） | 22 M4、25 待做 | 未实现 | 否（有损） |
| `approx_reuse` | 22 M3、25 待做 | 未实现；M3 go/no-go 未做 | 否（有损） |

不在本表实施范围（owner 文档已记录）：grouped multi-row prefill writer（26 OPEN，已跳过：无 caller）。

## Ready 判据

每个 feature 必须全部满足：

1. unit test 通过；
2. 无损项：GPU exact parity，tokens 与 contiguous 参考一致；有损项：质量 gate（阈值见下方 OPEN）；
3. 影响 default 或做性能声明：按 22 的 regression 规则做 3 次交替 A/B，GPU 空闲；
4. default 选型结论写入 owning topic（Decision 或 validation）；
5. 英文 commit，无 AI attribution；每个 feature 至少一个 commit。

## OPEN

- `prefix_index: radix` 是否保留显式 switch。26 的结论是「明确不做、不加 switch」；开发者的规则是「无提升则保留显式开关、不改 default」。两者冲突，需要确认以哪条为准。
- 有损项的质量 gate 阈值，以及 M3 go/no-go 的判定标准：在 22 OPEN 中定义，实验前写定。
- 外部缓存的接口、数据格式与预算：见 25 OPEN。
