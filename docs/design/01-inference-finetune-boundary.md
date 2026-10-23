# 01 — inference / finetune boundary

## Context

`instinct` 由两个实现 package 组成：`inference` 与 `finetune`
（完整顶层 package 列表见 [07](07-repo-layout.md)）。
`inference` 面向 consumer-level GPU 做 fast inference engine；`finetune` 承接
in-flight fine-tuning（RSI 式：infer → collect → train → redeploy）。
问题是：如何让 `inference` 严格单一职责，同时保留 `finetune` 这条路径。

## Decision

**命名**：两个实现 package，`inference/` 与 `finetune/`。不叫 core / extension ——
「inference」直接说明职责，避免 core 变成什么都往里塞的兜底词。

**`inference` 只做一件事**：INT4 / weight-only quantized inference。不出现 autograd、optimizer、
gradient 等任何 fine-tune 概念。不用 long-lived git branch，改用 **module 边界 + versioned contract**。

### inference 对外只暴露三个出口

| 出口 | 形式 | 为什么必须在 inference |
|---|---|---|
| **rollout** | prompt in → tokens + per-token logprob + sampling params + seed + model/adapter version | training 需要 `log π_old`，且要可复现 |
| **adapter load/unload** | 版本化 adapter 文件格式 + load/unload 接口 | finetune 的产物要能被 inference 消费；adapter 可 hot-swap |
| **versioned contract** | adapter format / rollout record schema 带 version | 跨 process 唯一真实契约，靠 contract test 保障 |

### inference 不暴露

KV cache 内部结构、scheduler 内部状态、quantized weight 布局、任何 fine-tune 概念。

### 组织形式

不用 long-lived branch。`finetune/` 作为**独立 process** 存在于 repo 中，
默认不安装、不启动；`inference` 不引用它。main 的简单性由**架构**保证，而不是靠把代码扣在 branch 上。

### finetune 形态

独立 Python process（torch + peft/trl 一类），通过 **adapter 文件 + rollout JSONL** 与 inference 通信，
不链接 inference、不共享内存对象。

### 反向依赖

finetune 需要「不带 adapter 的 base 输出」作为 KL reference。这必须由 inference 提供，
**不是** finetune 自己再加载一份 bf16 base。因此 inference 的请求接口必须能表达 `adapter = none`，
这是 boundary 的一部分。

## Tradeoffs

| 代价 | 说明 |
|---|---|
| 两份 model stack | inference 是 C++/CUDA + INT4；finetune 是 Python + torch + bf16。forward 无法共用 |
| 两份 loader | safetensors 读两次，各自转各自格式 |
| 版本漂移 | adapter format 与 record schema 必须带 version；inference CI 要跑 contract test（读一份 finetune 产出的 fixture） |
| hot-swap 延迟 | 换 adapter 约几十 ms 可接受；换 base 需数秒，所以 base 常驻、只换 adapter |
| 单卡时间分片 | rollout 与 training 不能同时占卡，用两个 process + 文件/IPC 同步，各自 load-compute-unload |

这些不是 bug，是该架构的固有成本；相比把 PyTorch 塞进 inference，代价低得多。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| long-lived branch | main early stage 改动快，rebase 成本高；branch CI 不跑 main 测试，contract 漂移无人发现；cherry-pick 会牵出成串核心改动 |
| C++ 里再写一份 bf16 forward + 手写 backward | 工程量巨大，违背 `inference` 保持简单 |
| C++ 里链 PyTorch/autograd | 正是把 PyTorch 塞进 inference binary，deployment 优势全失 |
| main 里做 feature flag 形式的 fine-tune | `inference` 会逐渐吸收 training 概念，边界失效 |
| 沿用 core / extension 命名 | `core` 会变成兜底词，新东西都能往里塞；`extension` 不说明它做什么 |

业界同构做法：vLLM + TRL、llama.cpp + Unsloth —— 都是「inference engine + 独立 training 侧」。

## OPEN

- none（MVP 已确定包含 per-token **logprob**，见 [05](05-modules-and-host-language.md) 的 MVP milestone）