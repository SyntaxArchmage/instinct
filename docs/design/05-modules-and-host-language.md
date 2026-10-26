# 05 — module 划分与 host language

## Context

收敛两个问题：(1) 一共几个 module；(2) 每个 module 用什么 host language。
判据不是目录大小，而是三条硬边界：**是否独立 process / 是否换语言 / 是否可单独测试**。

命名沿用 [01](01-inference-finetune-boundary.md)：实现包叫 `inference/` 与 `finetune/`，
不再叫 core / extension。完整顶层 package 列表见 [07](07-repo-layout.md)。

## Decision

**8 个实现单元** = `inference/` 5 个 + `contract` + `tools` + `finetune`。
另有 `rsi/`、`harness/`、`benchmark/` 三个顶层 package，属于编排与测量层，不计入这 8 个。

### `inference/`（同一 process、同一 binary）

| # | Module | Owns | 不 own | Host lang |
|---|---|---|---|---|
| **M1** | `loader` | safetensors/GGUF 读取、weight layout、quantize-on-load、adapter 解析 | 运行时分配 | **C++** |
| **M2** | `kernel` | dequant-GEMM、attention、RMSNorm/RoPE、GPU sampling | 调度、内存策略 | **CUDA C++**；四条产出路径见下 |
| **M3** | `runtime` | graph 执行、allocator、workspace、CUDA graph、launch | batching 策略 | **C++**（CUDA driver API） |
| **M4** | `scheduler` | paged KV block manager、prefix cache、continuous batching、sequence 状态机 | kernel 内部 | **C++**（纯 CPU 逻辑） |
| **M5** | `frontend` | tokenizer、chat template、sampling policy、HTTP/SSE、CLI | model 数学 | **C++** |
| **M6** | `contract`（顶层 `contract/`） | rollout record schema、adapter format、version、serializer | 其它一切 | **JSON Schema**，两侧各自生成绑定；归两侧共享，不是 `inference` 私有 |

### Side modules

| # | Module | 形态 | Host lang |
|---|---|---|---|
| **T1** | `tools` | 离线：quantize、convert、adapter merge、quant cache | **Python**（v1）；转换变慢再换 C++ |
| **F1** | `finetune` | 独立 process：SFT/GRPO、verifier、trajectory store、RL loop。**优化目标是 peak VRAM，不是 step time**（[06](06-finetune-landscape.md)） | **Python**（torch 生态，见 [03](03-rsi-minimal-features.md)） |

### `kernel` 的四条产出路径（全部保留）

| 路径 | 定位 | 什么时候用 |
|---|---|---|
| **上游 fused kernels（vendor）** | **稳定默认路径**。从成熟项目取用并适配：CUTLASS/CuTe、FlashAttention、llama.cpp/ggml、exllamav2、Triton | v1 的主力；先保证正确与稳定 |
| **croqtile `.co`** | 一等公民。croqtile 是本项目作者的项目，instinct 同时是它的真实 workload | 结构性 kernel：GEMM、attention、norm/rope 的融合 |
| **CUTLASS / CuTe 手写** | 高性能参考与兜底 | croqtile 尚未覆盖、或需要极致 per-arch 调优时 |
| **手写 CUDA** | 逃生通道 | 特殊 fusibility、debug、对照实现 |

约束：四者产出同一个 **C ABI**（`instinct_kernel_*`），runtime 不感知来源。
vendor 时必须记录 license 与来源（Apache-2.0 项目可收 MIT / BSD-3；GPL/AGPL 一律不收）。

### Runtime 执行模型：两条路径，稳定优先

**Tier A（默认，稳定）**：**CUDA graph + 普通 fused kernels**。
- 每个 op / 每组融合 op 一个 kernel，由 vendor + croqtile 提供；
- 用 CUDA graph 消除 launch 开销（decode 场景约 20–35%）；
- 不追求整模型融合，换来可调试、可回退、可覆盖所有受支持模型。

**Tier B（可选，性能）**：**whole-decode megakernel**，仅对 hot model 生成。
- 依据 [04](04-inference-engine-landscape.md) 的 `rec` 案例（M4 Pro 上 1.5–2.6×）；
- 由 croqtile / 模板**生成**，`runtime` 按 model + arch + batch/token bucket 实例化；
- 适用前提：模型数量少、架构稳定、固定 shape；
- 代价：不可调试、需按 bucket 各生成一份、与动态 batching 冲突。

**回退规则**：
- 模型未列入 hot model → Tier A；
- Tier B 未覆盖该 arch / 该 batch bucket / 该 seq 长度 → Tier A；
- Tier B 数值校验失败或运行期异常 → 该 model 永久降级到 Tier A，并记录。
**Tier A 永远是可用路径，Tier B 只是加速器。**

## MVP milestone（v1）

**v1 是一个 milestone（约 100 commits），不是单个 commit。**
目标：**super minimalist，但所有组件都能跑，并能串起来服务 RSI。**

### 一多原则

每个组件终态都要支持多种设置；**MVP 每种只实现一个**，但接口按 N 个设计。

| 组件 | MVP 只做 | 终态 |
|---|---|---|
| `inference` | **hot model = Qwen3.8-27B**、GGUF Q4_0 混合精度（见 quant 行）、Tier A only、CLI + 内部 token-ID HTTP/SSE server、per-token logprob；OpenAI-compatible schema 待 tokenizer | 多模型、多 quant、Tier B |
| `benchmark` | llama.cpp baseline 可复现 | exllamav3 / vLLM |
| `rsi/inference` | 人工给候选 → measure → parity → store → promote | 自动搜索 |
| `harness` | **仅 pi** | dsh / claude / opencode / … |
| `finetune` | 不做，只留 contract schema 与 placeholder | SFT / GRPO |

### 验收

`harness/pi` + `inference` + `benchmark` + `rsi/inference` 能连续跑通，
并产出一个 promote 后的配置，且 numeric parity 无回归。

### 不在 MVP

Tier B megakernel、finetune 实现、pi 之外的 harness、第二个模型、RLM 专项优化、vision。

### MVP hot model：Qwen3.8-27B

**方案 A（2026-10 决策）**：`Qwen/Qwen3.8-27B`，当前最强 compact dense 27B。

| 判据 | 结论 |
|---|---|
| 模型 | 27.8B dense，Apache-2.0，2026-08 发布；前代 3.5-27B → 3.6-27B |
| 架构 | 64 层，hidden 5120，FFN 17408；**48 GDN + 16 full attention**（3:1），MTP 训练 |
| context | 262,144 原生，YaRN → ~1M |
| 验证硬件 | **H800 PCIe 80 GB ×2（sm_90，实测 HBM ~1.9 TB/s）**。MVP 不做 24 GB 约束；consumer 显存目标是 post-MVP |
| 显存 | BF16 ~55 GB（单卡可放）；Q4 ~17–18 GB；H800 上余量极大，fine-tune 也可同机进行 |
| modality | 有 vision encoder，MVP **text-only**，不加载 |
| 生态 | `unsloth/Qwen3.8-27B-GGUF` 可在 llama.cpp 跑，作为 baseline |

架构要点（决定 MVP 的 kernel 清单）：

- **GDN**：48 层 linear attention，conv1d + gated delta rule + fp32 SSM state。
- **full attention**：16 层，Gated Attention + partial RoPE + per-head QK RMSNorm。
- **vocab**：Qwen3.5/3.8 家族为 248,320（**以 config.json 为准**）；lm_head 占比高，
  **head 量化是硬需求**。
- GDN 让 KV cache 只存在于 16 层 → 长上下文显存友好；这也是 27B Q4 未来能在 consumer 24 GB 上跑长 context 的基础（post-MVP）。

风险（写进 MVP 计划，不隐藏）：

- GDN 是本项目第一次实现 recurrent 结构；croqtile 已有 `gdn_recurrence.co` 可作起点，
  llama.cpp 有 `gated_delta_net` 可作对照。
- **H800 是 sm_90，不是 consumer arch（sm_86/89/120）**：正确性与功能验证成立，
  但 per-arch 调优、FP4 路径、cache/occupancy 行为都无法在 H800 上验证，**性能数字不可外推**。
- 27B 的 decode 更偏 **memory-bandwidth roofline**，launch 开销占比低于 0.8B 档；
  dispatch 优化的收益需要用 0.8B 小模型单独压测（post-MVP）。
- thinking 模式容易循环，`harness/pi` 需要显式 max tokens / stop 规则。

### MVP implementation choices

| 项 | 决定 | 理由 |
|---|---|---|
| quant | 覆盖 hot model 实际用到的类型：`F32` 直通 + **`Q4_0` / `Q4_1` / `Q5_K` / `Q6_K` / `Q8_0`**；其余 post-MVP | 实测 27B Q4_0 GGUF 含 456 个 F32、352 Q4_0、48 Q5_K、8 Q4_1、1 Q8_0、1 Q6_K，混合精度是常态而非例外 |
| GDN | **port llama.cpp `gated_delta_net` 语义**做正确性实现；croqtile 版本作为后续 Tier B | vendor 稳定优先 |
| tokenizer | **HF `tokenizers` C ABI（Apache-2.0）** | 248k vocab 自研 BPE 不划算 |
| frontend MVP | model-agnostic generation template + Session/streaming + token-id CLI + internal token-ID HTTP/SSE server；request 校验与 `SamplingParams → SamplerConfig` 映射在 frontend，CLI/server 只绑定 qwen38 `Model` | 先跑通 serving 与 llama.cpp parity，不阻塞在 tokenizer；OpenAI schema 后补 |
| chat template | `inference/models/qwen3.8-27b/` 内**预编译该模型模板**；不做通用 Jinja 引擎 | MVP 只服务一个模型 |
| adapter load | **MVP 不做**，只保留 `contract/adapter.v1` schema | finetune 不在 MVP |
| fine-tune bring-up（P1，不在 MVP） | **Qwen3.8-27B + bf16 LoRA，在 H800 80 GB 上**；QLoRA 留到 consumer 阶段；不降到 0.8B | bf16 避免 Qwen3.8 的量化差异；H800 显存足够 |
| reward | **verifiable 优先**（unit test / compiler / 数学答案）；judge / reward model post-MVP | 可验证信号才能驱动 RSI |
| `rsi/inference` propose | **MVP 人工给候选**；自动搜索 post-MVP | 先建立 measure/store/parity |
| `var/` | repo 内 `var/` + `.gitignore`，支持 env override | 简单、可复现 |
| RLM | **post-MVP**，不作为 v1 目标 | MVP 范围控制 |

## 依赖方向（单向、无环）

```
frontend ──► scheduler ──► runtime ──► kernel
   │              │             ▲
   │              └─────────────┘   (KV block 地址由 runtime allocator 提供)
   └──► contract ◄── loader ──► runtime

CLI/app ──► frontend ──► runtime
   └─────► models ──► loader/kernel

tools    ──读/写──► contract
finetune ──读/写──► contract   (只经文件，不链接)
```

frontend 的 generation loop 是对 `ModelT` 的 duck-typed template，不 include 具体 model；
`qwen3.8-27b` 的绑定只发生在 CLI/app 层。request 校验、EOS 停止、`SamplingParams` 到
`SamplerConfig` 的映射都在 frontend。CLI 走 `generate`/`generate_stream`；server
（`apps/server`）为每 request 持有一个 `Session`（chunked prefill + step），内部仍是
token-ID HTTP/SSE。HTTP/SSE wire format 在 `frontend/http.h`，socket loop 与 model
binding 在 `apps/server`；OpenAI-compatible schema 见
[16](16-serving-session.md) OPEN。

两条不可违反的规则：

- **kernel 不依赖 scheduler**：kernel 不知道 batch 从哪来，只接受 shape + 指针。
- **finetune 不链接 inference**：只走 contract 的文件契约（[01](01-inference-finetune-boundary.md)）。

## 语言理由

kernel 必然是 CUDA；其余 C++ 模块与 kernel 同语言、避免 FFI；contract 是 schema-first，
两侧各自生成绑定。替选方案与翻盘条件见下。

## 语言翻盘条件

若 **croqtile 不是 `inference` 的硬依赖**，则 runtime / scheduler / frontend / contract 换 Rust 同样快且更安全
（loader / kernel 不变，contract 改用 serde）。当前选 C++ 的实质理由只有两条：
kernel 必然是 C++/CUDA，croqtile runtime 是 C++ header。

## Tradeoffs

- **两条执行路径 = 两套数值行为**。Tier A（vendor kernels + CUDA graph）与 Tier B（megakernel）
  必须做数值对齐测试，否则「降级」会变成静默的质量变化。
- Tier B 的生成与维护成本只对 hot model 划算；模型版本一换，bucket 与 kernel 都要重生成。
- vendor 上游 kernel 引入 license 与版本管理负担（只收 MIT / BSD-3 / Apache-2.0）。
- 6 个 module 对 v1 略多：runtime 与 scheduler 早期可以同进程紧耦合开发，但**接口边界必须显式**。
  它们的接缝正是那条陷阱 —— CUDA graph 要固定地址，paged KV 要动态分配。
- 全 C++ 意味构建慢、模板编译重，且 scheduler 的 UB 要自己扛。
- contract 用 JSON Schema 增加一层生成步骤，换来两侧不漂移。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 合并 runtime + scheduler | CUDA graph 固定地址 vs paged KV 动态分配的决定会被藏进实现，改起来最贵 |
| 把 finetune 并入 inference 的 feature flag | 违反 01 的边界 |
| 全 Rust | 速度等同，但 kernel 已是 CUDA C++、croqtile runtime 是 C++ header，需 C ABI shim |
| 6 个 module 再细分（如 layer / sampler 独立） | 无可单独测试的边界，只是增加目录 |
| 只有 megakernel、没有 Tier A | 任一模型/arch/bucket 未覆盖就不可用；不可调试；违反「稳定优先」 |

## OPEN

- tokenizer 依赖 HF `tokenizers` C ABI（Apache-2.0）+ `tokenizer.json`，待 developer 批准；
  在此之前 frontend 只提供 token-id CLI，chat template 仍未接入。
