# Personal agent KV cache：现状 gap 与开发计划

Status: analysis

## Context

目标：推理引擎面向 personal agent 的负载特点设计 KV cache 管理，包括跨会话前缀共享、跨模型的近似 KV 复用、会话跨关机/重启的存活。立论主线是 personal agent 的 serving workload 特点，各机制都要能追溯到一个 workload 事实。

指标与假设由实测确定，文献数字只用来提出假设，不用来否定方向。

## 1. 现状 gap（基于代码读取，commit `5aaae9e`）

| 能力 | 现状 | 证据 | Gap |
|---|---|---|---|
| 整会话前缀复用 | server 层 `PrefillCache`：按 prompt 精确或前缀匹配，命中后 `adopt_prefilled` 整块 `clone_state` | `apps/server/main.cpp` `PrefillCache`；`frontend/session.h` `adopt_prefix` / `clone_prefilled` | 已有可用的 baseline，但是整份复制，无 block 粒度共享，无 owner 维度 |
| block 级前缀索引 | `BlockPrefixCache`：满块 FNV-1a 链哈希 + LRU + refcount | `scheduler/prefix_cache.{h,cpp}`；仅被单测引用，未接入任何 serving 路径 | 代码已有，未接线；与 device KV buffer 的绑定未确认 |
| 块分配 | `BlockManager`：refcount 池；`BlockTable::share_prefix` 用于 fork 活序列 | `scheduler/kv_blocks.h`；`scheduler.cpp` 中的 fork | 设备内存绑定未验证（需确认 block id 是否映射到真实 KV buffer） |
| owner / 会话身份 | `Session` 只有 `prompt_hash_`，无 owner、task、branch 概念 | `frontend/session.h` | 需新增 |
| KV 持久化（跨关机） | 未在读取的文件中发现 | 未 grep 全仓 | 待确认，预计是空白 |
| 近似复用 / 跨模型映射 | 未发现 | 未 grep 全仓 | 待确认，预计是空白 |
| personal agent 负载 trace | benchmark 有合成 workload 和 background trace | `benchmark/harness/server_bench.py` | 缺会话树重放与 idle 间隔建模 |
| 模型层 KV 精度 | dense f32 KV | `models/qwen3.8-27b/kv_geometry.h` | 量化 KV 尚无 slot 抽象（待读 kv_geometry 实现确认） |

可直接复用的部分：`BlockTable` 的 COW 共享与 `truncate`、`BlockPrefixCache` 的 LRU 结构、`Session` 的 `clone_prefilled` / `matches_prompt` 指纹校验、`KvGeometry` / `KvBudget` 的字节计算。

## 2. 指标（先定义，再实现）

- 工作负载：会话的 idle 间隔分布、会话总时长、同 owner 的多会话并发、跨会话共享前缀的比例。
- 核心指标：
  - reconstruction rate（需要重算 prefill 的调用占比）
  - 会话恢复 TTFT（idle 后再次发起请求）
  - 单位会话的 HBM 占用时长
  - 关机/重启后恢复所需时间与恢复后的输出一致性
- 质量指标：近似复用引入的输出质量下降（阈值待定，见 OPEN）。

## 3. 开发计划（按依赖排序）

**M0：trace 与指标基线**
- 定义 personal agent 会话的 fixture 格式（会话树、输入输出长度、idle 间隔、共享前缀关系）。
- 在现有 server 上跑 baseline（`PrefillCache` 开 / 关），得到上述指标的初始值。

**M1：接线 `BlockPrefixCache` 到 serving 路径**
- 与 `PrefillCache` 做 A/B，比较 reconstruction rate 与 TTFT。
- 确认 block id 到 device buffer 的绑定，缺什么补什么。
- 加入 owner key（最小改动：`Session` 带 owner 标识，cache key 包含 owner）。

**M2：KV 持久化（覆盖关机场景）**
- 会话 KV 与 GDN state 落盘，重启后恢复。
- 测恢复时间，与重新 prefill 对比，确定落盘的阈值（哪些会话值得落盘）。

**M3：近似复用的 go/no-go 实验**
- 同模型跨会话共享前缀的近似复用：验证误差对输出质量的影响。
- 跨模型映射作为后续项，先测同 family 的线性映射。

**M4：按实测结果决定是否做分辨率阶梯（fp16 / int4）和会话树的 pending / pin**
- 只有 M0–M3 的数字显示这些机制有收益时才进入实现。

## OPEN

- owner 边界：用户账号、设备，还是 agent 实例？
- 近似复用的质量阈值与延迟阈值各是多少？
- 持久化的落盘粒度：整会话、整块，还是只存 GDN state 加 KV 的压缩版本？
- M3 的跨模型映射用哪一类校准数据，在线开销由谁承担？
