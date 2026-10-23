# 06 — finetune 竞品（consumer GPU 级）

## Context

`instinct` 的 `finetune` module 跑在单张 consumer GPU（8–24 GB）上，服务于
RL/SFT 闭环（[03](03-rsi-minimal-features.md)）。需要知道：现成方案里谁是 consumer 级最优，
以及 instinct 应当自研还是复用。

数据截至 2026-10-23（GitHub API，部分因 rate limit 未取到 star）。

## Decision

**`finetune` 的第一目标是 peak VRAM 容量，不是训练速度（step time）。** 这是模块的设计 taste：

- **不在 MVP 范围内**（见 [05](05-modules-and-host-language.md) 的 MVP milestone）：MVP 只留
  contract schema 与 `finetune/` placeholder，不做实现。

- 评估任何方案时先问「它能不能在目标显存上跑起来」，而不是「它快多少」。
  **MVP 的目标显存是 H800 80 GB**；consumer 8–24 GB 是 post-MVP 目标，不作为 MVP 验收条件。
- 显存换来的收益是 **batch size / 可训练模型规模 / 能否与 inference 同机共存**，这些决定闭环可行，
  而 step time 只影响循环快慢。
- 因此：优先 **4-bit 基座（QLoRA）、activation checkpointing、sequence packing、fused
  cross-entropy、仅 adapter 的 optimizer state、必要时 CPU offload**；不做 backward megakernel，
  也不以吞吐为选型依据。
- 该取舍与 `inference` 相反：`inference` 的第一目标是每 token 读取字节数（见
  [04](04-inference-engine-landscape.md)），`finetune` 的第一目标是峰值显存。
- **实现顺序：当前用 Unsloth 过渡；终态是自研一个 fixed trainer，只支持我们的受支持模型。**
  Unsloth 用来尽快跑通闭环并锁定接口；自研不是 MVP，但它就是终态目标，不是可选项。
  自研的范围刻意收窄：只覆盖受支持模型、只做 LoRA/SFT/GRPO，不做通用 trainer。
- **P1 bring-up 用 bf16 LoRA**（H800 80 GB），避免 Qwen3.8 的量化差异；**QLoRA 留到
  consumer 验证阶段**，作为 fixed trainer 的目标场景。
- **过渡期只支持 Unsloth 覆盖的模型**；Unsloth 不支持的模型暂时排除，不引入 TRL/PEFT
  作为第二后端（保持 surface 最小）。需要该模型时，优先推进 fixed trainer。
- **consumer 24 GB 上训练 27B 是 post-MVP 目标**，不是承诺；若 fixed trainer 也无法在
  24 GB 上达到可接受质量，回退到同族更小模型。

## 竞品分层

### A. Consumer 单卡训练框架

| 项目 | ★ | License | 定位 | consumer 适配 |
|---|---|---|---|---|
| **unslothai/unsloth** | 78.5k | Apache-2.0 | 单卡 SFT / QLoRA / GRPO / DPO / FP8 | **最优** |
| **hiyouga/LLaMA-Factory** | 未取到 | Apache-2.0 | 配置驱动 + WebUI，方法覆盖最广 | 好 |
| **axolotl-ai-cloud/axolotl** | 12.6k | Apache-2.0 | YAML 配置，多卡与 MoE 训练更强 | 中（偏多卡） |
| **ml-explore/mlx-lm** | 未取到 | MIT | Apple Silicon 上的 LoRA / full FT | 仅 Mac |

### B. 库（不是完整框架）

| 项目 | ★ | License | 角色 |
|---|---|---|---|
| **huggingface/peft** | 21.8k | Apache-2.0 | LoRA/QLoRA 实现，几乎所有框架的底座 |
| **huggingface/trl** | 19.6k | Apache-2.0 | SFT / DPO / PPO / GRPO 的参考实现 |
| **torchtune** | — | BSD | **2025 年起不再维护**（README 明示） |

### C. 多卡 / 集群 RL

OpenRLHF、slime、SkyRL、verl 均为多卡/集群方案，不是 consumer 方案；清单见
[04](04-inference-engine-landscape.md) §C，此处不重复。

## 结论：consumer 单卡最优是 Unsloth

依据（其 README 自报，且是这一档的事实基准）：

| 维度 | Unsloth |
|---|---|
| 速度 / 显存 | **2× faster，70–80% less VRAM**（Llama 3.1 8B、gpt-oss 20B、GRPO） |
| 方法覆盖 | LoRA、QLoRA、full FT、pretraining、GRPO、GPO、DPO、FP8 |
| 硬件 | NVIDIA / AMD / Intel / CPU / Vulkan，Windows / Linux / WSL / macOS |
| 导出 | GGUF、NVFP4、FP8、merged 16-bit |
| 工程 | 自研 Triton kernel、手写 autograd 反向、4-bit 基座直接训练 |
| License | Apache-2.0（可商用） |

**为什么它赢**：consumer GPU 的瓶颈是 VRAM 与 bandwidth，不是 FLOPs。Unsloth 的核心不是
「更好的 trainer API」，而是**手写反向 kernel + 不 materialize 16-bit 基座**，
把 4-bit 权重直接用于 backward 的输入。这正是通用框架（Axolotl/LLaMA-Factory）做不到的地方 ——
它们依赖 PEFT + PyTorch autograd。

## 对 instinct 的含义

决策见 Decision。补充两点：

- adapter 格式必须与 Unsloth/PEFT 产出的 safetensors LoRA 兼容，否则 contract 无意义。
- 与 `inference` 同机时 time-slice：训练前释放 inference 的 KV / workspace。

## Tradeoffs

- **吞吐被放在第二位**：为省显存会接受更小的 micro-batch、更多 recompute、更慢的 step；
  闭环的总时长因此变长，但闭环能成立。
- 依赖 Unsloth（Apache-2.0，但其底层仍绑 PyTorch + Triton），版本升级会带来 break。
- **Unsloth 是过渡，不是终态**：后端适配层必须能在不改编排层的情况下替换为 self-built trainer。
- Unsloth 的强项是 NVIDIA 单卡；AMD/Intel/Mac 路径可用但非最优。
- 薄封装意味着「显存上限由上游决定」，这正是要自研 fixed trainer 的原因。
- 若未来要做 full fine-tune（非 LoRA），显存需求会很陡，且与「VRAM 优先」直接冲突 → 不支持。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| **立即**自研 trainer（MVP 阶段） | 工程量远超收益；先用 Unsloth 跑通闭环、锁定 adapter 与 dataset 契约 |
| 自研**通用** trainer | 与 Unsloth/Axolotl 正面竞争，无胜算；自研只做 fixed trainer |
| 直接依赖 torchtune | 2025 已停止维护 |
| 依赖 Axolotl 做单卡 | 其优势在多卡/MoE，单卡性能不及 Unsloth，配置也更重 |
| 只支持 Apple MLX-LM | 与 NVIDIA consumer GPU 主场景冲突 |

## OPEN

- none