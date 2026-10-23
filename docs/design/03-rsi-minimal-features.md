# 03 — RSI 式闭环所需最小 feature set

## Context

目标闭环：dynamically infer → collect data → 用 RL / SFT 更新 model → 重新部署，循环。
问题是 consumer-level GPU 上最小可行的一组 feature。

## 架构前提：中心对象是 adapter，不是 model

| 角色 | 存什么 | 显存 | 用途 |
|---|---|---|---|
| base weights | INT4/INT8，frozen | 1–4 GB | inference、rollout、KL reference |
| policy adapter | bf16 LoRA | 几十–几百 MB | 唯一 trainable |
| gradient + optimizer state | bf16/fp32 | ~2–4× adapter | training |

这一步决定全部可行性：

- inference 与 training **共享 model definition 与 weight format，不共享 kernel**；
- `reference model` 免费 —— base 不带 adapter 的输出就是 reference logits，不用再加载一份；
- 权重同步 = 换 adapter，无需 reload 整个 model，loop 才转得起来。

## 必需 feature

### A. Rollout generator

- 每 token 输出 **logprob**（无此则 RL 不成立，`log π_old` 缺失；RSI 的置信度过滤也依赖它）
- 同一 prompt 采样 n 次（group sampling，GRPO / best-of-n 的前提）
- seed / temperature / top-p 可控且可复现
- agent 场景还需要 loop 内的 sandboxed tool execution

### B. Verifier（真正的瓶颈）

- sandbox 执行（bubblewrap / nsjail / docker），限制 CPU、内存、时间、网络
- hidden test case、pass@k 或 partial credit、flaky test 处理
- 没有 verifiable reward，所谓 RSI 只是 SFT 自蒸馏，几轮即 collapse

### C. Trajectory store —— 用 Langfuse，不自研

实现位置：`rsi/trajectory/`。**Langfuse 是唯一 store**，我们只写映射与导出。

- 一条 rollout 记：prompt、tokens、per-token logprob、sampling params、reward、
  model/adapter version、seed
- 必须记 model version，否则 on-policy 数据变成静默 off-policy
- dedup、长度过滤、reward 过滤在导出前完成
- train / eval split 纪律 + contamination check

### D. Adapter training

- SFT：cross-entropy，prompt token mask，sequence packing
- 偏好：DPO / KTO（offline，无需 rollout server，最容易先做对）
- online RL：GRPO 优先（无 value model），PPO 后置
- gradient checkpointing + gradient accumulation —— 8–12 GB 上凑 effective batch 的唯一手段

### E. Promotion gate + rollback

- 同一套 verifier 跑 held-out 集
- 通过才 promote adapter，否则保留旧版本
- 非锦上添花：RSI 的反弹靠它

## Consumer GPU 上的落地约束

单卡 time-slicing 与 adapter / base swap 成本见 [01](01-inference-finetune-boundary.md) 的 Tradeoffs。
RSI 额外需要：

- **quantization cache**：bf16 master → INT4 的转换工具与缓存，避免每轮重算。
- **crash-safe resume**：loop 跑数小时必挂。

## RSI 专属 guard（不做则数轮内崩溃）

- 固定 held-out eval 集，每轮回归
- KL anchor 或周期性从 base reset
- 多样性指标（entropy、distinct-n）监控 model collapse
- reward hacking 检测：格式检查、异常长度、答案分布
- 数据上限 / 拒绝采样阈值

## VRAM 账（粗略）

| model | INT4 base | rollout（含 KV cache） | QLoRA train |
|---|---|---|---|
| 1.5B | ~1 GB | ~2 GB | ~3–4 GB |
| 3B | ~2 GB | ~3 GB | ~5–6 GB |
| 7B | ~4 GB | ~5 GB | ~8–10 GB |

3B 是 8 GB laptop 的合理起点；1.5B 舒适；7B 需 12–16 GB。

## 可 defer

PPO / value model、reward model、full fine-tuning、多卡、speculative decoding、
prefix caching、跨阶段 continuous batching。

## RSI 闭环最小集（P0，不是项目 MVP）

见 [05](05-modules-and-host-language.md) 的 MVP milestone。这里指「RSI 闭环本身能转起来」的最小集合，
不代表项目 v1 要一次交付全部内容。

INT4 base 常驻 + LoRA + 带 per-token logprob 的 rollout + verifier gate + trajectory log
+ adapter hot-swap + eval/rollback。SFT 先跑通，再上 GRPO。

## OPEN

- none（reward 采用 **verifiable 优先**，见 [05](05-modules-and-host-language.md) 的 MVP implementation choices）