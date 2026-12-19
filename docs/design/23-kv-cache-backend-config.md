# 23 — KV cache backend 与机制开关：可配置、可消融

Status: superseded by [24](24-kv-cache-backend-config-v2.md)（去掉 `owner_key`，其余决定沿用）

## Context

personal agent 场景的 KV cache 管理有两类候选实现，它们的优劣取决于实测，不取决于推断：

- **A：分页 KV pool + radix tree**（SGLang `RadixCache` 同类）。树节点引用一个共享物理池中的 block，共享零拷贝，靠引用计数保护，只淘汰无人引用的叶子。需要改 attention kernel 的寻址和 KV 写入路径。
- **B：每 session 连续 KV + 树存快照**。树按 token 序列组织，每个节点持有一份 KV 副本，复用时复制到新 session。改动小，但复制成本随上下文长度增长。

实测背景（见 `22-personal-agent-kv-plan.md`）：单 session 的 f32 KV 约 131 KiB/token，p90 输入 651k token，单 session 约 80 GiB。这使 B 的复制成本在我们的场景里可能不可接受，但这必须用实测确认，不能先假设。

因此两者都要实现，并通过配置选择，使每个配置都能在同一份 fixture 上复测，论文中的 switch on/off 消融才有可比性。

## Decision

1. **统一接口**：scheduler 与 serving 之间抽出一个 KV cache backend 接口。A 和 B 各实现一份，上层代码不分叉。
2. **配置文件**：JSON 格式（与 `benchmark/suite/*.json` 一致）。运行时由配置选择 backend，以及各机制的开关。
3. **机制开关独立**：下列每一项都可以单独开关，用于消融：
   - `backend`：`contiguous_snapshot`（B）或 `paged_radix`（A）
   - `owner_key`：cache key 是否包含 owner
   - `pending_dedup`：同前缀的并发写入是否去重等待
   - `semantic_pin`：父任务等待 join 时是否 pin 住其 KV
   - `kv_tier`：KV 精度阶梯（`f32` / 量化）
   - `persist`：KV 与 GDN state 落盘与恢复
4. **实现顺序**：先 B，后 A。B 改动小，能先拿到 M1 的数字。
5. **结果绑定配置**：每次测量记录配置全文（或其 hash）以及 commit，保证数字可复现。
6. **第一步不改行为**：把现有 `PrefillCache` 包装成 `contiguous_snapshot` 的初始实现，配置默认值与现状一致，性能不应回退。

## Tradeoffs

- 两套 backend 的维护成本高于一套。接受这个代价，因为 A/B 的取舍要靠实测决定。
- 配置开关增加了组合数。消融按"单开关 on/off"逐个做，组合只在需要时测。
- A 的 kernel 改动大，在它完成之前，A 的结果只能是估计。

## Rejected alternatives

- **只实现 B，A 留到以后**：会把 A/B 的比较变成"B 对现状"的比较，无法回答"共享零拷贝是否值得"。
- **用编译期宏切换**：无法在同一 binary 里对比配置，也不便于记录配置全文。
- **在代码里硬编码默认值，不用配置文件**：无法在不改代码的前提下复测不同配置。

## OPEN

- 配置的 schema 版本化方式，以及未知字段是报错还是忽略？
- `pending_dedup` 与 `semantic_pin` 依赖 owner 与树结构，在 B 下是否有意义，还是只在 A 下启用？
- 结果存储：每个配置的结果文件命名规则，以及是否纳入 `benchmark/results/` 的 gitignore 之外的版本化记录？
