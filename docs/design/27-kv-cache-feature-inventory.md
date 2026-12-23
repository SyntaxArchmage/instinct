# 27 — KV cache feature 盘点与 ready 判据

Status: analysis

## Context

「ready」的定义（开发者确认）：所有规划的 todo feature 实现；每个 feature 都通过 regression 验证；每个 feature 的 default 取性能最优的 setting。

本文只列 feature 的现状和 ready 判据。每个 feature 的设计、验证结论仍写在各自的 owning topic（22、25、26），这里不重复。

## Inventory

| Feature | 来源 | 现状 | 无损 |
|---|---|---|---|
| `idle_prefetch` | 25 | 已实现，opt-in，default off；策略见 25，验证见 22 | 是 |
| `async_offload` | 25 | 已实现，opt-in，default off；A/B 结论见 22 | 是 |
| lossless perf 候选 | 26 | 原 6 项已评估，4 项实测不保留；KV pool 直写已启用，prompt-end 预热改为复用 prefill workspace。另已启用单请求 paired-key dispatch | 是 |
| mixed paged/contiguous batch | 22、25、26 | CUDA `DeviceModel` 已支持 mixed decode，按 KV layout 分组执行 attention，paged 行须共享同一 pool | 是 |
| mixed-representation clone | 22、25、26 | CUDA `DeviceModel::clone_state` 已支持双向 GPU 复制，真实模型 MTP 和 decode logits 逐位一致 | 是 |
| GDN recurrent state 跨 session 复用 | 22、25、26 | 两个 CUDA backend 的 clone 已自动启用 COW，首次 scan 直接读取共享 matrix | 是 |
| 外部缓存接口（Redis 等） | 25 | v1 接口、格式与预算已定义，adapter 未实现 | 是 |
| `kv_tier` 量化阶梯（fp16 / int4） | 22 M4、25 待做 | 未实现 | 否（有损） |
| `approx_reuse` | 22 M3、25 | 同模型单 token 差异的整份 state 替换已离线评估；可能沿用旧工具参数，不接入 serving | 否（有损） |

2026-12-23 范围收敛：GDN sharing 完成后，仅保留 `approx_reuse` 的离线 M3 评估。外部缓存、动态 pool 和 KV 量化不计入当前 ready 判据。

不在本表实施范围（理由见 26）：grouped multi-row prefill writer 无 caller，接受跳过；不加 `prefix_index: radix`。显式 switch 用于保留已实现但无明确收益的路径，不为没有独立 serving 实现的索引增加空开关。`backend: paged_radix` 保留，若将来 GDN 支持任意边界恢复，再重新评估索引。

## Ready 判据

每个 feature 必须全部满足：

1. unit test 通过；
2. 无损项：GPU exact parity，tokens 与 contiguous 参考一致；有损项：质量 gate（阈值见 22 M3/M4）；
3. 影响 default 或做性能声明：按 22 的 regression 规则做 3 次交替 A/B，GPU 空闲；
4. default 选型结论写入 owning topic（Decision 或 validation）；
5. 英文 commit，无 AI attribution；每个 feature 至少一个 commit。

## OPEN

none
