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
| 分页 KV pool、零拷贝共享、`lock_ref` | token pool + radix | `backend: paged_radix`（24 的 A） | CUDA only，默认仍 B。`PagedDeviceModel` clone 共享 full blocks，复制 partial tail 和 GDN state；前缀匹配仍走 `PromptTrie`（见 26） |

**B 组：personal agent 特化**

| 机制 | 配置 key | 状态 |
|---|---|---|
| 跨 session 共享前缀快照 | `shared_prefix_snapshot` | 已做，默认开启（2026-12-23） |
| 并发同前缀写入去重 | `pending_dedup` | 已做 |
| 父任务等待 join 时 pin | `semantic_pin`（请求参数 `pin=<秒>`） | 已做 |
| KV 精度阶梯 | `kv_tier` 增加量化取值 | 待做 |
| 近似复用（跨模型 / 跨 session） | `approx_reuse` | 待做 |
| 按 idle 预测预取 | `idle_prefetch` | 已做，opt-in，default off，需要 `kv_tier: host_offload`（验证见 22） |
| 异步降级 | `async_offload` | 已做，opt-in，default off（A/B 无明确提升，见 22） |

实现顺序：`cache_generated_tokens` → `prefix_checkpoint_tokens` → `schedule_policy` → `persist` → `pending_dedup` → `semantic_pin` → `paged_radix` → 量化 → 近似复用 → 预取与异步。每个机制完成时：配置开关、单元或对拍测试、默认路径回归、在 replay 或 trace 模拟里的开/关对比。

与 SGLang 的对比在 A 组完成后单独做，不在本 topic 内决定方法。

### Idle prefetch

executor 没有 live / deferred 工作且有 parked entry 时，在原队列上等 50 ms。请求到达或 shutdown 立即唤醒；只有 timeout 才释放 queue lock 后尝试一次同步 reload，然后回到阻塞式 `pop()`。50 ms 是过滤连续请求的启发值，不是实测最优值。每段 idle 至多搬一条，避免轮询和抢占后续请求；搬运中到达的请求仍可能等一次 H2D。

从 MRU 向 LRU 选第一条同时满足剩余 token 和 entry 预算的 host image，包括 `persist` 恢复的条目。预取不改 LRU、不触发 demotion 或 eviction，失败保留 host image 供正常 lookup 重试。成功时更新 `/stats` 的 resident gauges；退出时单列 prefetch 次数和首次被 `find()` 命中的次数，后者不含未用就被再次降级的条目。host tier 的 promotions 总数包含 prefetch。

### 外部缓存 v1（设计，尚未接线）

- 先做单用户、同模型的 exact entry `get(key)` / `put(key, image, ttl)` adapter；后端可替换，先用进程内 fake 做 parity，再接 Redis。默认关闭，未实现前不接受占位 config key。外部 I/O 不持有 queue lock，超时、损坏和预算不足都按 miss 或跳过写入处理，不阻断本地推理。
- key 包含格式版本、模型内容指纹、state layout、`prefill_chunk` 和完整 prompt 的 digest。value 用带版本和长度的单条 snapshot：prompt token IDs、`exact_ok`、logits 与完整 host image（KV + GDN 等）；按 manifest 校验总长、各段长度、校验和与完整 token 序列后才能接入 host tier。不能只用文件大小和模型几何判断权重相同。
- 外部预算按序列化 bytes 计，显式设置总上限与 TTL，任一缺失则不启用。单条不得超过总预算，分片上限 8 MiB，最后发布 manifest；不完整的分片不可见且随 TTL 回收。本地只允许一个 in-flight entry，计入 host 预算，不能绕过 device admission。无新增依赖。

## Tradeoffs

- 机制多于当前数字所需，维护成本和配置组合数都增加。接受，因为消融需要每个机制可单独开关。
- A 组里 `paged_radix` 与现有的「每条目一份 `Session` 克隆」是两套内存模型，最后做，前面的机制都按当前模型实现并保持接口可迁移。

## Rejected alternatives

- **按当前数字砍机制**：开发者明确否决（见 memory `parity-first-then-workload-opt`）。
- **先做特化再补对等**：没有对等基线，消融与对比都不可信。

## 当前验收基线（2026-12-22，main `5a97179` + paged_radix serving 接入）

本节固化“哪些已经验证过、哪些还没做”，避免后续集成重复测试已经锁定的基线；详细测量
记录与场景见 docs/22，paged_radix 的分阶段细节见 docs/26。

- **默认路径**：仍然是 B（`contiguous_snapshot` + `PrefillCache`）。`kv-cache-config.v1`
  的所有机制默认关闭（`prefill_chunk` 未配置时沿用 `--prefill-chunk`）；`backend:
  paged_radix` 现已在 `--backend cuda` 下透过 `PagedDeviceModel` wrapper 接受并生效（需
  config 显式选择）。合并后每个切片的 3 次交替 A/B（batch c8 cache-off、
  `session_replay.py` cache-off/on、engine smoke）均无 regression；`var/perf/kv-regression/
  summary.json` 保存了 base 与 s1–s8 分段数据。
- **已验收的 B 组机制及效果**：
  - 基础 `PrefillCache`：512-token replay 约 1.43–1.45 s → 0.45 s（-68%）。
  - `shared_prefix_snapshot`：2048-prefix 4×4 replay 约 1.17 s → 0.71 s（-39–40%）；2026-12-23 默认开启后，2000-token 非对齐共享前缀 steady prompt_ms -94%，session replay（cache 开）-43%，batch c8 无回退。
  - `cache_generated_tokens`：prompt+48 generated 的下一轮 cache 命中 132 ms 对 2021 ms；
    等长重复 101 ms 对 1923 ms，tokens 一致。
  - `kv_tier: host_offload`：6×4 replay（2048 prefix，device 4096 token）4.386 s →
    1.465 s（-67%）；冷启动 pin 160–235 ms/条、稳态 2–3 ms / 搬回 6–16 ms。
  - `persist`：2 条目 561 MiB，save 742 ms / restore 406 ms，命中 8 ms 对 1777 ms。
  - `pending_dedup` + 按需 checkpoint：分叉请求总 forward token 4224 → 2176（-48%）。
  - `semantic_pin` / `schedule_policy: lpm`：`mechanism_checks.py` / `lpm_order.py` 通过。
  - `prefix_checkpoint_tokens=256`：512-prefix replay 0.271 s → 0.096 s（约 -65%）。
  - AgentX `trace_sim.py`：4 并发 device+host 重算 19.2% → 4.0%，预估 677 → 141 小时。
- **已验收的 paged_radix 底层组件、server 接入与 clone 零拷贝 block 共享**：
  - host 侧 `PagedRadixCache`、pin-aware eviction / `reclaim`、`BlockTable::adopt_prefix` /
    `take_into`（尚未接入 serving `Session`/`PrefillCache` 的 token-hash probe/take/insert）；
  - CUDA `attention_paged` / `attention_paged_batch` / `attention_paged_split` /
    `attention_paged_prefill_split` / writer / gather / paged copy，span layout 与
    combine fold 同 contiguous bitwise 对齐；prefill unsplit/split 已加 Rows=2 +
    GQA HeadsPerWarp 配对（27B 下 chunk128 split -9.7%、chunk512 unsplit -3.7%）；
    paged prefill 已加 interior/predicate-free key walk（2048/chunk128 -0.5%、
    4096/chunk512 -0.8%）与 contiguous 同款 two-key ping-pong register double buffer
    （2048/chunk128 -3.0%、4096/chunk512 -1.0%）；paged split combine 已改为每 head 多 warp 并行 fold
    （2048-prompt hit 后 decode64 `predicted_ms` -4.3%）；paged split decode 已加 GQA
    head grouping（4096-prompt hit 后 decode64 -2.3%，2048 depth 经 occupancy gate
    保持中立）；split decode 的 gate/q8 epilogue 已融合进 combine（条件与 contiguous
    batch 一致；serial 采样 decode 也已接线，prompt512 decode128 `predicted_ms`
    -0.17%），shallow ungrouped split+combine 已融合为单 kernel（prompt512 decode64
    `predicted_ms` -1.0%），split decode 的 paged KV key walk 已加 per-warp cp.async
    double-buffer staging（prompt512 decode64 -7.2%、prompt200 -6.1%、prompt1024
    -1.9%），deep split gated q8 epilogue 已支持任意 split 数（prompt1024/4096
    decode64 `predicted_ms` -0.2%/-0.3%）；row-at-a-time kernel（short suffix
    prefill at depth）也走 cp.async staging 并每步成对归约两个 key，prefix hit 后
    32-token suffix 的 `prompt_ms` 在 4096 depth 77.9 → 35.7 ms，8-token suffix 在
    1024 depth 30.0 → 20.2 ms，快于默认 contiguous；paged block table 按 context capacity 预分配，decode 跨 block
    增长不再 realloc/D2D copy；
  - `DevicePagedKvPool`、`full_attention_block_paged`、paged `DeviceModel` serial/grouped
    decode（grouped deep decode 已用 grouped paged split/combine batch，结果同 contiguous
    bitwise；4 并发 deep decode wall -2.05%、predicted_ms 峰值 -11.7%）、
    MTP/speculative/snapshot/clone/offload/reload、`update_paged_kv_table`；
  - `PagedDeviceModel` wrapper 与 server `--kv-cache-config` 接线：`backend:
    paged_radix` 需 `--backend cuda`，在 `Session`/`PrefillCache`/`InterleavedSessions`
    不变的前提下使用共享 paged pool/paged attention；`server_parity.py` paged 配置（含
    512-token prompt 全块共享）通过，session replay paged 配置（含 host_offload/
    checkpoint 组合）与 paged persist parity 通过，真实 27B 模型 bitwise parity 回归
    测试通过；各切片与本轮 3 次交替 A/B 默认路径无 regression。
  - clone 零拷贝：`PagedDeviceModel` block 生命周期改用 `scheduler::BlockManager`；
    `clone_state` 对 full blocks retain 共享、只在非对齐 tail 分配 fresh block 并复制
    partial tail。真实 27B 上的 4096-token aligned exact cache hit（3 次交替 A/B vs
    `9b0b05b`）：`prompt_ms` 中位 1.395 → 0.762 ms（-45.4%），wall 2.336 → 1.817 ms
    （-22.2%），tokens 一致。
  - CUDA `DeviceModel` 已支持 mixed-representation clone 和 mixed paged/contiguous decode batch，见 26。
  - 限制：`PagedRadixCache` 的 token-hash probe/take/insert 尚未接入 serving；partial
    tail 仍复制，GDN recurrent state 仍按 state 复制；pool 仍预分配所以峰值 VRAM 未降；
    paged prefill 已补齐 row/head 配对并接近 contiguous，但长 prefix 追加后缀的 hit 时间
    仍主要花在 prefill 计算而非 clone。
- **尚未实现/待接线（不要在未改动代码时重复测旧基线）**：外部缓存 adapter、GDN recurrent state 跨 session
  复用设计；paged fused grouped split kernel、GQA head grouping、fused split+gate；`kv_tier` 量化
  （fp16/int4）、`approx_reuse` / M3 go/no-go。`prefix_index: radix` 和 grouped multi-row prefill writer 见 26 的跳过理由。
- **下一步集成约定（config / Redis 等外部组件）**：继续用 `kv-cache-config.v1` 开关、
  默认关闭，先接入配置与外部组件适配层并保持默认 behavior 与 B 路径不变；每次启用前先
  跑对应 feature-on parity 脚本（`server_parity.py`、`offload_parity.py`、
  `persist_parity.py`、`generated_cache_parity.py`、`mechanism_checks.py`、`lpm_order.py`、
  `prefix_checkpoint_parity.py`）以及相对 `5a97179`（或包含该基线的当前 HEAD）的 3 次
  交替 A/B；只有无 regression 且有明确收益时才逐步打开开关并更新 docs/22、docs/25、
  docs/26 的状态与测量记录。

## OPEN

- `prefill_chunk` 对 personal agent 是否有更合适的取值，留待后面研究，目前只做成开关并记录在配置里。两个待验证的假设：(1) 冷启动的大 prefill 与命中后的短后缀适合不同的 chunk，可按场景自适应；(2) 让缓存条目边界与 chunk 网格对齐，命中后的计算可能与不开缓存时逐位一致。背景：engine 的 prefill 数值依赖 chunk 切分（同一 prompt、不开缓存，chunk 128 与 96 使同一对候选 token 的 logprob 偏移约 0.3 nats，排序翻转），缓存命中会改变后缀的切分。该测量用的是接近随机 token 的合成上下文，自然文本下的幅度未测。
- SGLang 对比的 workload 与方法（同一模型、同一语料、哪些指标）。
- `prefix_checkpoint_tokens`（周期性 checkpoint）不在与 SGLang 对等的范围内：SGLang 对 hybrid 模型只在有状态的节点复用，周期性 checkpoint 是 vLLM 的做法。路线表里先前把它列为对等项是归类错误；当前只有按需 checkpoint（`pending_dedup` 与共享前缀快照）。
- `prefix_checkpoint_tokens` 的默认粒度与每个 checkpoint 的 GDN state 开销（约 159 MB）如何计入预算；当前只在 interleaved driver 生效，周期 checkpoint 与普通条目共享 token/entry 预算（大 prompt 的完整条目可能挤掉较早 checkpoint），非 `prefill_chunk` 对齐的 interval 会改变 chunk split（数值偏差见上）。
