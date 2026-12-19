# 24 — KV cache backend 与机制开关（取代 23：去掉 owner 抽象）

## Context

23 决定用 JSON 配置同时实现 A（分页 radix）和 B（连续快照）两个 backend，并带一组可消融的机制开关，其中包含 `owner_key`。

之后确认了场景边界：本工作针对的是**单一 personal agent**。不同任务（写代码、调研、聊天）干的事不同，但用户是同一个。KV 只取决于模型和 token 序列，同一序列在同一模型上算出的 KV 完全一致，复用不影响正确性。owner 只在存在信任边界（多用户互相不能看到对方前缀）时才有意义，这里没有这个边界。按任务拆 owner 只会减少本可复用的命中。

因此 `owner_key` 开关没有意义：开启只会降低命中，关闭是唯一合理的行为。

## Decision

1. 沿用 23 的全部决定（统一 backend 接口、JSON 配置、A 与 B 都实现且 B 先行、结果绑定配置、第一步不改行为），**只去掉 `owner_key`**。
2. 机制开关为：`backend`、`shared_prefix_snapshot`、`pending_dedup`、`semantic_pin`、`kv_tier`（`f32` 或 `host_offload`，后者配 `host_cache_tokens`）、`persist`。`shared_prefix_snapshot`（跨 session 的共享前缀快照）在实现 B 时加入，属于 workload 驱动的新机制，不改变既有决定。
3. **能复用就尽量复用**：任何 session 的前缀都可以被任何后续请求复用，不引入 owner 边界。跨任务共享的 system prompt、tool 定义、长期记忆是 workload 的核心复用来源，fixture 与消融围绕它设计。
4. 多用户隔离不在当前范围。以后若需要，作为独立 topic 引入，不回填到本 topic。
5. 22 的 OPEN 项「owner 边界」由本 topic 关闭。

## Tradeoffs

- 放弃隔离换来最大化复用。服务若暴露给多个互不信任的主体，跨前缀的 TTFT 差异会泄露信息，因此本设计只适用于单用户、本机的 personal agent。
- 去掉 owner 后 cache key 只由 token 序列决定，实现和测试都更简单。

## Rejected alternatives

- **保留 `owner_key` 作为默认关闭的开关**：单用户下开关没有可测的差别，消融无意义，还增加配置面。
- **按任务类型拆 owner**：任务类型不是信任边界，只会拆散可共享的前缀。

## OPEN

- `host_offload` 首次填充 host tier 时，每个新 parked 条目要新 pin 一块内存（`cudaMallocHost` 约 1.9 GB/s，450 MB 约 235 ms），同步发生在请求路径上。稳态靠 `PinnedBuffer` 的空闲块池复用（约 2–3 ms）。要消除冷启动成本，可选：启动时预 pin、后台线程异步降级、冷启动期先用 pageable 内存。哪一个？
- `pending_dedup` 与 `semantic_pin` 在 B（连续快照）下是否有意义，还是只在 A 下启用？
- 配置 schema 的版本化方式；结果文件的命名与存放。
- `shared_prefix_snapshot` 当前同步预填共享前缀，期间阻塞 executor 且不可取消；是否改成 driver 内的后台序列？
- 部分前缀复用的 GDN state 怎么处理：recurrent state 无法回退到任意位置，只能在预先保存的 checkpoint 处复用（见 22 的 M1）。
