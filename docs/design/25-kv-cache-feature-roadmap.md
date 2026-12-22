# 25 — KV cache 机制路线：先对等 SGLang，再叠加 personal agent 特化

## Context

开发顺序由开发者定：先让缓存机制至少与 SGLang 对等，再与 SGLang 对比，再在其上做 personal agent 负载特点的针对性优化。不因为某个机制在当前 workload 的数字上看不出收益就不实现。所有机制以 `kv-cache-config.v1` 的开关控制，默认关闭，便于消融与衔接后续工作。24 的 backend 与开关决定沿用。

## Decision

每个机制一个配置 key；未实现的 key 由 `--kv-cache-config` 直接拒绝，不静默忽略。

**A 组：与 SGLang 对等**

| 机制 | SGLang 对应 | 配置 key | 状态 |
|---|---|---|---|
| prefix 索引（token trie，最长前缀匹配） | RadixCache `match_prefix` | 默认 | 已做（`PromptTrie`） |
| host tier | HiCache L2 | `kv_tier: host_offload` | 已做 |
| 请求结束后缓存生成的 token | 把完成的序列插回 radix tree | `cache_generated_tokens` | 已做 |
| 前缀内的 recurrent state checkpoint（hybrid 模型上的 node split 等价物） | hybrid / Mamba 的 checkpoint 与 tombstone | `prefix_checkpoint_tokens`（0 关闭） | 已做（interleaved driver 周期 checkpoint，默认 0；非 SGLang 对等项，见 OPEN） |
| cache-aware 调度 | `--schedule-policy lpm`，最长前缀匹配优先 | `schedule_policy: fcfs \| lpm` | 已做 |
| 按需 checkpoint（dedup 的前提） | 无直接对应 | `pending_dedup` 内部使用 | 已做 |
| prefill chunk 大小 | `--chunked-prefill-size` | `prefill_chunk`（0 沿用 `--prefill-chunk`） | 已做，作为可研究的开关 |
| 存储层 | HiCache L3 | `persist` + `persist_path` | 已做 |
| 分页 KV pool、零拷贝共享、`lock_ref` | token pool + radix | `backend: paged_radix`（24 的 A） | 进行中：host 侧 `PagedRadixCache` 元数据与 pin-aware/adopt/reclaim seam、paged attention/writer/grouped decode、`DevicePagedKvPool` 与单层 `full_attention_block_paged` 原型、paged `DeviceModel` 串行/grouped decode、MTP/speculative/snapshot、clone/offload/reload、动态 block table 更新（均未接入 server，docs/26），serving 接线与 GQA/fused split 优化待做 |

**B 组：personal agent 特化**

| 机制 | 配置 key | 状态 |
|---|---|---|
| 跨 session 共享前缀快照 | `shared_prefix_snapshot` | 已做 |
| 并发同前缀写入去重 | `pending_dedup` | 已做 |
| 父任务等待 join 时 pin | `semantic_pin`（请求参数 `pin=<秒>`） | 已做 |
| KV 精度阶梯 | `kv_tier` 增加量化取值 | 待做 |
| 近似复用（跨模型 / 跨 session） | `approx_reuse` | 待做 |
| 按 idle 预测预取、异步降级 | `idle_prefetch`、`async_offload` | 待做 |

实现顺序：`cache_generated_tokens` → `prefix_checkpoint_tokens` → `schedule_policy` → `persist` → `pending_dedup` → `semantic_pin` → `paged_radix` → 量化 → 近似复用 → 预取与异步。每个机制完成时：配置开关、单元或对拍测试、默认路径回归、在 replay 或 trace 模拟里的开/关对比。

与 SGLang 的对比在 A 组完成后单独做，不在本 topic 内决定方法。

## Tradeoffs

- 机制多于当前数字所需，维护成本和配置组合数都增加。接受，因为消融需要每个机制可单独开关。
- A 组里 `paged_radix` 与现有的「每条目一份 `Session` 克隆」是两套内存模型，最后做，前面的机制都按当前模型实现并保持接口可迁移。

## Rejected alternatives

- **按当前数字砍机制**：开发者明确否决（见 memory `parity-first-then-workload-opt`）。
- **先做特化再补对等**：没有对等基线，消融与对比都不可信。

## OPEN

- `prefill_chunk` 对 personal agent 是否有更合适的取值，留待后面研究，目前只做成开关并记录在配置里。两个待验证的假设：(1) 冷启动的大 prefill 与命中后的短后缀适合不同的 chunk，可按场景自适应；(2) 让缓存条目边界与 chunk 网格对齐，命中后的计算可能与不开缓存时逐位一致。背景：engine 的 prefill 数值依赖 chunk 切分（同一 prompt、不开缓存，chunk 128 与 96 使同一对候选 token 的 logprob 偏移约 0.3 nats，排序翻转），缓存命中会改变后缀的切分。该测量用的是接近随机 token 的合成上下文，自然文本下的幅度未测。
- SGLang 对比的 workload 与方法（同一模型、同一语料、哪些指标）。
- `prefix_checkpoint_tokens`（周期性 checkpoint）不在与 SGLang 对等的范围内：SGLang 对 hybrid 模型只在有状态的节点复用，周期性 checkpoint 是 vLLM 的做法。路线表里先前把它列为对等项是归类错误；当前只有按需 checkpoint（`pending_dedup` 与共享前缀快照）。
- `prefix_checkpoint_tokens` 的默认粒度与每个 checkpoint 的 GDN state 开销（约 159 MB）如何计入预算；当前只在 interleaved driver 生效，周期 checkpoint 与普通条目共享 token/entry 预算（大 prompt 的完整条目可能挤掉较早 checkpoint），非 `prefill_chunk` 对齐的 interval 会改变 chunk split（数值偏差见上）。
- 实现验证（2026-12-21，commit `77621fe`，默认 off）：`prefix_checkpoint_parity.py` 通过（tokens 一致，cache_n=512，cached prompt 34 ms 对 reference 178 ms）；512 前缀 `session_replay.py`（idle 0.25）cache-on mean 默认 0.271 s，`prefix_checkpoint_tokens=256` 为 0.096 s（约 -65%）；默认路径 3 次交替 A/B 无 regression（batch c8 -0.4%，session replay +0.3%，engine smoke 在噪声内）。
