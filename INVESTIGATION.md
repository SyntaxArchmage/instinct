    "kims-k3"
nal agent KV cache：研究方向、实现基础与现状差距

Status: analysis

## Context

本文档汇总一轮完整调研，目标是确定 personal agent 场景下 KV cache 管理的研究方向、实现基础、评测方案，以及相对 `instinct` 当前状态的差距。结论来源分三类：VLDB 2026 (PVLDB Volume 19) 的相关论文、2026 年公开的 agent serving 生产 trace 与工程测量、以及 `instinct` / `llama.cpp` / vLLM / SGLang 的源码核对。

核心判断：**personal vs non-personal 这个标签本身不足以构成论文主轴**。2026 年 agent workload characterization 已经拥挤。能构成 Regular Research (Systems flavor) 贡献的是标签背后的结构差异——KV 有 owner、跨空闲期长期驻留、compaction 造成版本断点、同一 owner 下多任务并发——以及由此派生的一组机制。

所有外部数字按原文口径标注来源；未经同行评审的工程博客或厂商测量标【待核】。

## 1. VLDB 2026 的 KV cache 工作与共同前提

| 论文                           | 机制                                                                                                                  | 结果                                                                          | 隐含前提                         |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ---------------------------- |
| CoKV (PVLDB 19(9):2154–2167) | Sliced Shapley 估计 attention head 的协作贡献，离线预计算每 head 重要性，用于 eviction / 量化的 retention budget；逻辑层机制，正交于 paged attention | Qwen3-32B / Llama3-8B / Mistral-7B，LongBench / NIAH / RULER / GSM8K / MATH  | head 重要性是模型属性，与用户和任务无关       |
| OrbitFlow (19(5):1046–1059)  | 每个 (request, layer) 决定 KV 驻留 GPU 还是 host；轻量 ILP solver 加运行时反馈，overload 时 defer 大内存请求                                | SLO 达成 TPOT +62%、TBT +66%，P95 −38%，吞吐 3.3×                                  | 优化单元是一个 decode batch；会话结束即结束 |
| RetroInfer (19(5):1016–1031) | 稀疏 KV 的向量存储引擎：wave index、三段式 attention 近似、GPU-CPU wave buffer                                                       | 120K context 4.4×，1M token 12.2× over sparse baselines，保持 full-attention 精度 | 单请求内加速，不管理跨请求状态              |
| PolarKV (19(12):4480–4493)   | 云原生分布式 KV 池；shard-paired co-located hierarchy，内存作带宽层、存储作容量层，tiering 限制在 VM 本地                                       | 阿里云商用服务，接 vLLM / SGLang，TTFT 最多 −80%                                        | 幂等缓存池，无 owner 概念，跨部署不共享      |

共同前提：单实例、请求级、KV 无归属。四篇都没有管理跨会话的用户状态。这是本方向的空位。

VLDB 2026 的 track 结构（来自 `vldb.org/pvldb/volumes/19/contributions`）：Research track 下四类论文——Regular Research（含 Foundations and Algorithms / Systems / Information System Architectures 三种 flavor）、EA\&B、SDS、Vision。本方向定位 Regular Research 的 Systems flavor；单纯的 workload 对比应压进 motivation，不单独成文。

## 2. Workload：personal agent 打破了什么

### 2.1 生产 trace 的关键数字

| 来源                                                                                        | 口径                                                                          | 关键数字                                                                                                                                                                                                                                                                                                                                                          |
| ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 微软 M365 KV residency (arXiv 2610.22863)                                                   | 四条生产 trace、1.21 亿次 model call；trace-driven replay，非部署系统                     | Deep Research：89% 调用由应用发起；中位上下文 9,764 → 41,045 (call 11) → 68,118 (call 30)；80% context token 来自 prefix cache；P99 会话 81.6 GiB（以 Llama-2-70B GQA fp16 估算，超过单张 H100）；hold-all-live 需 501.8 TB HBM，而推理只占驻留时间的 5.6%；1 小时 idle cap 降到 140.8 TB，重建率仅 4.07% → 4.53%                                                                                                  |
| 同上，固定预算对比                                                                                 | 最忙小时 176,007 calls / 9,486 sessions，47.0 TB 峰值，给 10% = 4.7 TB pooled budget | 重建率：LRU 62.9%、全知 FNU 31.1%、把 LRU 受害者降成 int4 的 MRR 13.6%。MRR 比全知策略好 2.3×，说明保留一个小副本比预测更值钱。论文 LIMITS 明确：replay 未计 promotion 延迟、dequant 与传输成本                                                                                                                                                                                                                     |
| 同上，placement                                                                              | 同部署 vs 跨部署                                                                  | Research reuse 88.9% → 29.0%；KV 按 (session, deployment) 索引时，无限内存下的重建下限从 5.4% 升到 20.2%                                                                                                                                                                                                                                                                         |
| AgentX (SemiAnalysis InferenceX，1.0 于 2026-08-24 发布，Apache-2.0)                           | 393 段 opt-in Claude Code 会话，64-token 分块哈希抹掉原文，AIPerf 重放成会话 DAG；不测模型质量       | 中位输入 142,016 token、中位输出 444 token；44% 会话含 subagent；完整语料 1M context，另有 256K 变体。AMD ROCm 博客【厂商口径，待核】给出 42,029 subagent requests / 1,697 groups                                                                                                                                                                                                                  |
| Systima subagent tax (工程博客 2026-07-22，经 Meridian 本地代理，作者自承 cache attribution 可能被网关扭曲【待核】) | Claude Code fan-out 的 token 与 cache 归因，SHA-256 哈希链 105 条无断裂                 | fan-out 消耗 2.6–5.9× token 且测量任务中从未更快；cache race：Haiku 子 agent 在 sibling 后 6 秒启动，写完整 52,022-token prefix 且 cache read 为 0；Fable 子 agent 在两个 sibling 已读相同 47,552-token prefix 后 12 秒启动却 miss，写 40,829 token；Opus lane 中途 sibling 仍 in-flight 时重写 56,906 token。原文：“found no unexpected re-write without concurrency”。Claude Code 2.1.198 起 Explore agent 默认继承父模型 |
| GitHub Copilot 生产刻画 (arXiv 2608.00101)                                                    | 生产规模 agentic coding                                                         | 每次调用中位 68K prompt，其中 63K 命中缓存；中位命中率约 98% 但双峰分布（约 10% 调用低于 20%）；单次调用内轨迹：call #1 约 45% → call #2 约 86% → call #3 起 92–94%；turn boundary 是主要退化点                                                                                                                                                                                                                  |
| AgentSysBench (arXiv 2608.15127)                                                          | 10 个 agent 应用、6 万余次 model call、11 万余次 tool call                             | 会话中位活跃计算时间仅 20%；空闲期 re-prefill 占 cache 相关 token 的 55.9%、总成本 31.5%；控制面元数据最高占 context 84.3%；append-only 应用（Claude Code）命中率可达 99%，动态重构上下文的应用（DeepResearch）低至 1%；单个长会话 KV 可达 11 GB                                                                                                                                                                                |
| FreeInference (arXiv 2612.11778)                                                          | 3.7 个月生产流量，209B input token，12K sessions，13 个 harness                       | 15 分钟 KV 保留时间捕获大部分实际复用，更长保留边际收益骤降；会话呈 LLM-tool loop burst 加长 user idle                                                                                                                                                                                                                                                                                        |
| Agentic Workload Characteristics (arXiv 2605.26297)                                       | 五个 agentic benchmark 的 end-to-end tracing                                   | 理论命中率 87.9–99.3%，实测 84.6–99.5%；无颠簸时 decode 占 LLM 时间 91.0–98.6%，prefill 仅 1.4–9.0%；Qwen3.6-27B / Terminal-Bench 2.0 并发 15 → 命中 98.85%、30.08 tok/s，并发 25 → 命中 19.21%、10.30 tok/s，prefill 0.51 s → 3.46 s                                                                                                                                                        |
| Compaction 生产统计 (arXiv 2608.15127 同族)                                                     | 35,037 sessions，3,170 次 compaction                                          | 99% 事件把上下文减少超过 70%；平均 156 s，p95 161 s，p99 775 s；5 分钟 TTL 下 59.4% 会话至少经历一次 eviction；1–10 分钟 idle 与 TTL 频繁重叠                                                                                                                                                                                                                                                    |

证据等级：M365 / Copilot / AgentSysBench / FreeInference / Agentic Workload Characteristics 均为 arXiv 预印本；AgentX 是开源 benchmark 框架；Systima 是独立工程博客。不能把博客实测与同行评审论文并列为同级证据。

### 2.2 personal 与 non-personal 的结构差异

non-personal（无状态或短会话 agent）：KV 生命周期等于请求生命周期；复用来自跨用户共享的 system prompt 与 tool definitions；没有 idle gap 驻留问题；round-robin 路由即可；无隐私约束。

personal（有明确 owner、跨会话长期存活）：KV 是 user-owned 的持久对象；复用分两层——会话内 append-only 轨迹、以及同一 owner 跨会话的偏好与长期记忆；idle gap 远长于推理时间，驻留成本主导；稳定 owner 使 affinity 有意义（M365 的 88.9% → 29.0%）；不同 owner 之间不能共享；compaction 产生版本断点；同一 owner 下多任务并发形成会话树而非会话链。

### 2.3 会话树模型

四任务并发时，抽象必须是树：owner spine（system prompt、tool definitions、long-term memory）被所有分支共享，每个任务持有独立的 append-only KV 分支，父任务 fork 子任务后等待 join。

```mermaid
graph TD
    S[Owner spine: shared system prompt, tools, memory] --> R[Research branch]
    S --> C[Coding branch]
    S --> H[Chat branch]
    S --> A[Analysis branch]
    R --> J[Join: parent waits for slowest child]
    C --> J
```

由此产生四个现有引擎没有对应实现的机制需求：

- **Pending marker**：第一次写入还没完成时，兄弟请求不能读取同一前缀，也没有 in-flight 去重。Systima 的抓包正是这个信号。冷缓存下并发 fan-out 会各自重复写完整 prefix。
- **Semantic pin**：父任务等待子任务时自己完全 idle，标准 LRU 会把它当冷会话淘汰；最后一个子任务返回时父任务要重新 prefill 整条历史。AgentX 记录到这类等待可达 118 s。pinned 集合必须由 join 依赖决定，而不是访问时间。
- **Resolution slot**：空闲期的 KV 应降级而非淘汰。M365 的 MRR 在 10% 预算下把重建率从 62.9% 压到 13.6%。
- **Cross-model mapper**：子 agent pin 到便宜模型时，缓存不跨模型；同 family 的 KV 有线性结构，可以映射而非重建。

## 3. 设计抽象：owner-scoped KV state on a session tree

| 维度 | 单链假设（不可用）                     | 会话树版本                                                 |
| -- | ----------------------------- | ----------------------------------------------------- |
| 标识 | owner / session / prefix hash | owner / task / branch / prefix hash，branch 是树节点而非线性版本 |
| 共享 | 同一会话跨轮复用                      | 满块 COW 共享 spine，尾块按 branch 独占；新增 in-flight 去重         |
| 淘汰 | idle 时间驱动降级                   | 父任务等待中的 branch 必须 pinned，idle 不代表可降                   |
| 预算 | per-session cap               | per-tree 预算，多个分支竞争同一 owner 的 KV 份额                    |
| 表示 | 单一 fp16 KV                    | fp16 → int4 → skeleton 分辨率阶梯，降级不删节点                   |

四个贡献点的交叉处才是新意。单独看：MRR 降级属于 M365 预印本，affinity routing 属于 llm-d / Dynamo，radix 引用计数属于 SGLang，跨模型映射属于 NVIDIA / MoT。把它们收进一棵由 owner 和树依赖语义驱动的 radix tree，才构成一个新抽象。

```mermaid
graph TD
    T[Radix tree base: token span to slot indices] --> P[Pending marker: prefix being written, later callers wait]
    T --> N[Semantic pin: idle but join-dependent, never evict]
    T --> R[Resolution slots: fp16 / int4 / skeleton per node]
    T --> M[Cross-model mapper: share one spine across model branches]
```

## 4. 实现基础：完整 radix tree 是硬前提

不是偏好，是硬前提。同 owner 的不同 session 无法靠 llama.cpp 的 LCP 线性扫描或 vLLM 的块哈希独立索引高效复用，因为两者都不建模“会话树分叉后共享前缀”的结构。

三个引擎的现状（源码核对，2026-12-17）：

- **llama.cpp**（`e2dd959`）：底层 `llama_kv_cache` 是一整块 `[n_embd_k_gqa, kv_size, n_stream]` tensor 加平行的 `llama_kv_cells` 元数据数组（`pos` / `ext` / `shift` / `bitset<LLAMA_MAX_SEQ>`）。`find_slot()` 从 head 线性扫描空 cell，没有 token 内容寻址。`src/` 里没有 radix tree，也没有 token 级内容寻址前缀缓存。server 层 prompt cache 是整序列 state 的序列化与 LCP 线性扫描加 LRU。有两个值得借的机制：`seq_add` 配合 K-shift 能做位置平移并重编码 RoPE，使复用非前缀的中间文本成为可能；`type_k` / `type_v` 原生支持量化 KV tensor。但索引骨架不能用它。
- **vLLM V1**：hash 块寻址，`get_computed_blocks` / `find_longest_cache_hit`，prefix caching 默认开启。块对齐，粗粒度 LRU。
- **SGLang**：`RadixCache` 提供起点——`match_prefix` 在部分命中时分裂节点，`inc_lock_ref` / `dec_lock_ref` 沿 parent 链保护整条路径，`evict` 只淘汰 `lock_ref == 0` 的叶子。2026 年的 **Unified Radix Cache** 是更合适的直接参照：一棵树支持 FULL / SWA / MAMBA 混合，每个节点给每个 component 留一个 slot，复用边界由所有 component 投票选出最深可接受点，被独立淘汰的 component 留下 tombstone。这正好容纳 K-shift 和 GDN recurrent state——`instinct` 的 Qwen3.8 是 16 层 full attention + 48 层 GDN，属于同类混合结构。

三个扩展落在树上的方式：pending 给 TreeNode 加写入中状态和等待队列，`match_prefix` 撞上 pending 节点时后来者挂载等待；semantic pin 是 owner 维度的新引用计数，与 `lock_ref` 并存但语义不同——`lock_ref` 保护活跃请求，pin 保护逻辑上尚未结束的会话；resolution slot 复用 component slot 与 tombstone 的结构，一个节点可同时持有 fp16 和 int4 副本。

## 5. Cross-model KV transfer：必须覆盖的 SOTA

不做这一档，cross-model session 复用就没有机制依据，只能写进 future work。障碍是真实的：权重不同导致 K/V 数值不同，层数 / KV head 数 / head dim 不同导致 shape 不匹配，tokenizer 不同导致 token 序列不同，RoPE 让 K 带位置耦合。但同 family 之间的线性结构让轻量映射成立。

| 档位               | 工作                                                                                                                              | 机制                                                                                                        | 关键结果                                                                                                                                                                                  |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 同 family 不同尺寸    | Cross-model KV transfer (NVIDIA, arXiv 2608.03893)                                                                              | 要求 KV head 数与 per-head dim 相同；闭式岭回归 per-head 映射，先从 K 剥离 RoPE，选 top-k 源层，500 条 FineWeb-Edu × 1024 token 校准 | Qwen3 14B→32B 单层解释 K 56% / V 32% 方差，多层升到 79% / 65%；6 对模型里 4 对保留 73–98% 准确率，2 对显著退化；MLP 最多恢复 +37 pp HellaSwag；prefill 2.7–25×（14B→32B 32K：277.6 ms vs 6975.3 ms，只比 prefill，未含传输，未测端到端） |
| 同架构不同 checkpoint | DroidSpeak (NSDI'26)                                                                                                            | 识别 KV 足够兼容的层直接复用，差异大的层选择性重算；E cache 转移与重算解耦做流水线                                                           | 延迟降 3.1×，吞吐 4×，质量损失可忽略                                                                                                                                                                |
| 同架构，GQA 结构先验     | CacheBridge (arXiv 2609.00891)                                                                                                  | GQA 分组对齐的一对一头映射，不再用全部 64 条可能连接                                                                            | Ministral 3 8B→14B 目标保留率从 Full-Head Mapping 的 59.43% 升到 97.57%；Qwen3 基本不变                                                                                                             |
| 异构架构             | Mixture-of-Translators (arXiv 2607.28979)                                                                                       | 多 translator + token 级路由 + 目标侧 context correction loss                                                    | Qwen2.5 / GPT-2 / OPT 之间；10-agent StrategyQA，Llama-3.2 3B 与 Qwen-3 4B 交替：准确率 0.70、成功 12.95 轮、每 1000 生成 token 0.235 GiB KV                                                             |
| 训练侧解决            | ICaRus (arXiv 2603.13281)                                                                                                       | 冻结 logical encoder，只 fine-tune logical decoder，所有专用模型共享同一 encoder，KV 完全相同可直接共享                            | vLLM 集成 P95 降 11.1×、吞吐 3.8×；需要重训                                                                                                                                                      |
| 其他               | Cache-to-Cache (Fu et al., ICLR 2026)、Latent Space Communication (Dery et al.)、Universal Context-Reuse Layer (arXiv 2608.30963) | 共享 latent space 加模型专属 adapter                                                                             | 作为 related work 覆盖                                                                                                                                                                    |

## 6. 评测：trace、baseline、指标


### 6.1 数据集方案

选 AgentX。理由：它是唯一同时具备会话树拓扑、subagent fan-out、prefix sharing 关系、轮间延迟，并且以 Apache-2.0 开源、可日期固定的 replay 框架。场景定义在 AIPerf（`github.com/ai-dynamo/aiperf`），语料是 Weka 格式，格式为 `semianalysis_cc_traces_weka_062126` 这类日期固定名称；harness 是 `agentx-harness==1.0.14`。

集成方式：不把整个 harness 塞进 repo。把 replay 用的 DAG 结构固化成仓库内的小型 fixture——会话树拓扑、每请求的输入输出长度、prefix-sharing 关系、轮间延迟；大 corpus 放下载脚本加 checksum。理由与 AgentX 自己的 scenario lock 一致：日期固定语料加固定随机种子才能保证跨 commit 可比。

必须保留的 scenario lock：streaming（测 TTFT / ITL）、`ignore_eos:true`、recorded per-turn delay 保留（只把全局 idle 上限截到 10 s）、`first_turn_prefix` cache busting（防止人工跨 session 命中）、单次有效运行至少 900 s、warmup 预热深层前缀、随机种子记录进 artifact。多副本时启用 conversation-aware routing；AIPerf 支持 `X-SMG-Routing-Key`、Dynamo session header 和通用 `X-Session-ID`，只有 Dynamo 选项发送 parent session ID 以保留 fork 谱系。

补充 trace：M365 的 AgenticTraceSim、FreeInference 的 12K 会话轨迹。这些是预印本或公开数据，正式同行评审状态【待核】。

### 6.2 Baseline 三层

**第一层：引擎基线**，只证明集成无损。vLLM V1（prefix caching 开 / 关两档）、SGLang（RadixCache 默认 + LPM 调度）、llama.cpp（server prompt cache 开 / 关）。PrefixBench-H100 (arXiv 2609.19657) 给了参照：8192-token 共享前缀下 vLLM p50 TTFT 从 345.1 ms 降到 53.0 ms，并发 32 时命中率两家都约 83–85% 但 vLLM p50 TTFT 759 ms vs TensorRT-LLM 319 ms，差异来自调度而非缓存。纯前缀复用成熟引擎已经做得很好，第一层要打平或小幅领先，不是主战场。

**第二层：策略基线**，这是机制真正的对照面。

- **CacheScout** (arXiv 2608.14624)：唯一正面做了 agent 锚点复用概率工作。识别 agent 锚点（system instruction、tool definitions、skill、examples），用一阶转移计数器学习 agent 间接续关系，据此预测驱逐并预热。四种工作负载下仅预测性驱逐就比原生 vLLM LRU 提高 18–22 个百分点命中率。这是 semantic pin 的直接对手，必须正面对比。差异点：它是 agent 类型级转移统计，不建模会话树的 join 依赖，没有 pending 去重和多分辨率降级。
- **DroidSpeak** (NSDI'26)：transfer 类里放这个。知名度够（NSDI），能力边界清楚——只覆盖同架构 fine-tuned 变体，敏感层 KV 仍要重算，不做跨 family、不解决并发竞争。owner spine 加跨模型映射正好在它的边界外。
- **LRU / FIFO / S3-FIFO / ARC** 与 **Belady / FNU 离线最优**：两份独立研究（arXiv 2608 prefix-cache-recency-optimal、2609.28870）测了 14 种算法，结论是复杂策略相对 LRU 收益很小——CodeAct 30% 容量下 LRU 73.0% vs opt 73.2%，只有 0.2 个百分点空间。这个数字对“更聪明的驱逐策略”不利，要在立论上正面处理。
- **KVFlow / PBKV** (arXiv 2605.06472)：HoVer + Qwen3-32B 上 LRU 189.66 s / 27.09% → PBKV 102.60 s / 69.10%；静态 FinanceBench 上 LRU 130.34 s、KVFlow 101.57 s、PBKV 80.53 s。注意 PBKV 只在静态工作流上与 KVFlow 比较，动态工作流上没有匹配结果。
- **Continuum** (arXiv 2511.02230)：vLLM 扩展，tool-call handler 加 TTL-aware scheduler，维护 `pinned_requests` 字典；对 vLLM / LMCache / Autellix / InferCept 报 2–8× JCT 下降。它的 `pinned_requests` 和本设计的 semantic pin 同名同目的，必须区分：Continuum 用估计 TTL，本设计用树结构中的 join 依赖。
- **Autellix** (NSDI'26, arXiv 2502.13965)：程序级调度，同等程序级延迟下吞吐 4–15×；基线为 vLLM、vLLM-opt、MLFQ。
- **Helium** (arXiv 2603.16104)：TRT (Templated Radix Tree) 把全局静态 prefix 结构和算子依赖放进同一结构，编译期优化；对 KVFlow 1.34×，对 vLLM 顺序执行 39.5×。消融：plan pruning 23.35%、cache-aware scheduling 17.66%、prompt caching 13.56%、proactive KV caching 3.55%；TRT 在 16 分支下 552 KiB vs SGLang RadixCache 14.8 MiB。
- **KVCOMM** (ICML'25)、**PEEK** (arXiv 2607.02525)、**LPC**、**KVLearn** (arXiv 2610.28637)：分别覆盖跨 agent 层间复用、队列感知驱逐、学习式继续概率、解耦式保留决策。PEEK 的对照是 SGLang 原生 LPM+LRU → cLPM+GM+DL+PE：命中 38.3% → 88.8%，TTFT 233.2 s → 29.7 s，但消融显示主导作用是接纳顺序而非驱逐本身。

**第三层：oracle 上界**。无限内存、无跨部署限制、全知未来访问（Belady / FNU）。用来量化机制距离理论上界还有多远。

### 6.3 指标

避开已被做透的 TTFT 中位数。主指标：reconstruction rate（需要重新 prefill 的调用占比）、HBM-hours（容量乘驻留时间，不是峰值容量）、prefix cache hit rate、JCT p95、单位会话成本。Continuum 用 JCT 2–8×、Mooncake 用 P95 15.6×，说明尾部延迟和低命中时的行为才是这个场景有说服力的指标。

### 6.4 必须先做的 go/no-go 实验

把一段真实 personal agent 会话的 KV 降到 int4、命中后再 promote 回 fp16，测 promote 的计算加搬运成本与精度损失，判断是否低于重新 prefill。M365 的 MRR replay 没有计入 promotion 开销，这是论文自己列在 LIMITS 里的。若 promote 比重新 prefill 更贵，整个分辨率阶梯不成立，应退回 eviction 加亲和路由。这个实验在 H800 上用现有 kernel 就能做，不需要完整系统。

修订后的立论点：LRU 离 Belady 只有 0.2–0.5 个百分点，任何“更聪明的驱逐策略”都会被那两篇生产 trace 研究挡住。本方向的立论点必须放在 LRU 优化不了的维度——并发竞争导致的重复写、join 依赖导致的错误淘汰、跨模型表示不可共享。

另一个会被问到的问题：Helium 的消融显示 KV cache 优化只贡献 3.55%，工作流结构优化贡献 23.35%。回应是工作流优化需要编译期已知全部 workflow（Helium / KVCOMM 都受此限制），personal agent 的多任务并发是运行时到达、无法提前编排。

## 7. `instinct` 现状差距

源码盘点（2026-12-17，commit `2582342`，工作树干净）：模型层是 dense f32 KV（128 KiB/token，16 full-attention layers）加 48 层 GDN 固定 state（约 159 MB）与 MTP draft cache；serving 层真正生效的是 `PrefillCache`——整条 `Session` 的 LRU，按 prompt 精确或前缀匹配，命中后经 `clone_state` 整块复制 KV + GDN state。`BlockManager` / `BlockTable` / `BlockPrefixCache` / `Scheduler` / `KvBudget` 是簿记层，不持有设备内存；`BlockManager` 的块数按“每序列整段 context × 并发上限”取，不来自 device 预算；`BlockPrefixCache` 用 FNV-1a token 链哈希索引满块加 LRU，只索引 KV，未接 executor。设计文档 11 把这些列在 OPEN。

| 需要 | 现状 | 差距 |
|---|---|---|
| radix tree 索引 | `BlockPrefixCache` 是满块哈希加 LRU | **重写**：哈希不支持节点分裂和 parent 引用计数 |
| owner 维度 | `Session` 有 `prompt_hash_`，无 owner key | 小改 |
| 设备内存绑定 | `BlockManager` 纯簿记，`kv_budget` 未驱动它 | 中改，需打通 device buffer |
| pending 去重 | 无 | **新写**：TreeNode 状态加 waiter 队列 |
| semantic pin | 无 | **新写**：owner / join 依赖图 |
| 多分辨率 slot | KV 是 f32 dense，有量化 kernel 经验但无 slot 抽象 | 中改 |
| 跨模型 mapper | 无 | **新写**：需引入映射器训练 / 校准管线 |
| agent trace 评测 | benchmark 只有合成 workload 和 background trace，无会话树重放 | **新写** |

可复用的部分：`BlockTable::share_prefix` 已经是 COW 满块共享加尾块独占，`truncate` 可做分支回退，引用计数表达 pinned；设计文档 11 的 `KvGeometry` / `KvBudget` 给出 per-token 字节和预算拆分，可以喂给 radix tree 的节点容量。scheduler 目录只有 5 个文件约 700 行，没有历史包袱，新模块可以直接按设计写。

实施顺序建议：先定 `TreeNode` 的 pending / pin 字段与 component slot 接口，因为评测接口依赖它；其次做仓库内 trace fixture 和 evaluator；再打通设备内存绑定；最后做分辨率阶梯和跨模型 mapper。go/no-go 实验可以并行最先启动，因为它决定后两步是否值得投入。

## OPEN

- `TreeNode` 上 pending 与 semantic pin 的字段设计，以及它们与 SGLang `lock_ref` 的并存语义？
- component slot 接口如何同时容纳 fp16 / int4 副本、GDN checkpoint 与跨模型 mapper 输出？
- agent trace fixture 的最小 schema：会话树拓扑、输入输出长度、prefix-sharing 关系、轮间延迟，哪些必须固化进 repo、哪些放下载脚本？
- 跨模型 mapper 的校准数据与 per-head ridge 的在线开销由谁承担，训练侧还是 serving 侧？
- go/no-go 实验的精度阈值：int4 promote 后允许的最大质量损失与最大延迟各是多少？
- personal agent 的 owner 边界如何定义——用户账号、设备、还是 agent 实例？跨设备共享是否引入新的隐私约束？
- 第一层引擎基线中，llama.cpp 的 K-shift 是否作为独立 baseline 单列，还是并入“non-radix 下界”？


