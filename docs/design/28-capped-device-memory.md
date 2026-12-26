# Capped device memory（analysis）

目标：在消费级显存容量（24–48 GB）上运行单用户 agent 负载。

## 现状

- `contiguous_snapshot` 每个条目各持一份 KV，增长时新旧 buffer 并存；4 个 32K 请求并发时实测 device 峰值 68.8 GiB（H800，Qwen3.8-27B Q4_0，f32 KV），在消费卡上放不下。
- `paged_radix` 的 block pool 预分配，clone 共享 full blocks。decode 与 contiguous 基本持平，cold prefill 慢约 7–12%（单次 probe）。

## 改动

1. `paged_reserve_mib`（默认 8192）：pool 之外保留给 activation 与缓存条目 GDN state 的显存。原为写死的 8 GiB，在 24 GB 卡上建不起 pool。
2. Pool 驱动的淘汰：block 不够时 `PagedDeviceModel` 回调 `PrefillCache::evict_one`，按 LRU 释放（有 host tier 则 park），保留最近使用的条目。共享 block 只占一份，因此不再用 token 数近似容量。
3. `approx_reuse_mismatches`（默认 0）：缓存里某个 prompt 与请求开头最多相差这么多 token 时，直接用它的 state。**不忠实**：22 的离线评估里文档 top-1 一致率 98.36%，16/16 个 tool call 反例沿用了对方的旧参数。需要配合 `prefix_checkpoint_tokens`，因为 GDN state 不能回退，只能从已保存的边界开始。这一开关推翻了 22 中“不接入 serving”的结论；仅用于实验。
4. Host tier 按 block 存 KV（paged backend）。依据：agent 的历史只追加，写满的 block 不再改写。
   - host block 定长、引用计数，pinned 内存按整块复用。此前按每层整段分配，上下文只增不减，复用池里的旧块总是偏小，每次下放都要重新 pin。
   - 写过 host 且未改写的 block，再次下放不拷贝；拉回时仍在 device 上的 block 直接引用。append 前作废对应副本，因此 rewind 后改写是安全的。
   - 预算按实际 pinned 字节（`--host-cache-tokens` × 每 token KV 字节，含 GDN state），超出时先丢只被 device block 引用的副本，再丢停放的条目。
   - 持久化文件格式升为 `INSTKV02`；block 格式的 image 只能恢复进 pool。

## OPEN

- 淘汰只看 LRU：条目的 block 全部与别人共享时，淘汰它腾不出 pool 空间。
- host tier 开启时，decode 中途缺 block 会触发同步 demote。
- 缓存条目的 GDN state（151 MiB/条，在 device 上时）在 pool 之外，只靠条目数上限约束。
- KV 默认是 f32；同样显存下可放的 token 数是 f16 的一半。CMake 选项
  `INSTINCT_KV_F16`（默认关）把 paged 池存成 f16，计算仍是 f32：逐层 host image
  和 RoPE 直写只支持 f32 池，host tier 按 block 搬运不受影响。速度与输出差异未测。
