# 04 — 开源 inference engine 竞品调研

## Context

`instinct` 要定位在 consumer-level GPU 上的 small OSS LLM inference engine，需要知道：
现有方案的 quant 路线、engine 结构、性能上限，以及**有没有留下空位**。
数据截至 2026-10-23（GitHub API）。

## 竞品分层

### A. Consumer / local 路线（instinct 的直接对手）

| 项目 | ★ | 语言 | quant | 关键事实 |
|---|---|---|---|---|
| **ggml-org/llama.cpp** | 132k | C/C++ | GGUF 1.5–8 bit（Q4_K_M 等） | 无依赖、CPU+GPU hybrid、Metal/Vulkan/SYCL 全后端；事实标准 |
| **ollama/ollama** | 184k | Go | 复用 llama.cpp | llama.cpp 的包装层，laptop 用户默认入口 |
| **ikawrakow/ik_llama.cpp** | 3.3k | C/C++ | IQK 系（IQ2/IQ3/IQ4 NL 等） | CPU/AVX-512 性能强，cuBLAS 路径更激进；**上游只同步到 2024-08** |
| **turboderp-org/exllamav3** | 1.7k | Python + CUDA ext | **EXL3**（基于 QTIP）+ 2–8 bit KV cache quant | 消费级 GPU 上数值/速度最强；绑定 PyTorch ≥2.6、CUDA ≥12.4 |
| **EricLBuehler/mistral.rs** | 7.8k | Rust | GGUF、UQFF/ISQ | paged attention、OpenAI + Anthropic API；Q8 上 prefill 超 llama.cpp 约 2× |
| **mlc-ai/mlc-llm** | 23k | C++ + TVM | 自研编译路线 | 覆盖面最广（WebGPU/WASM/Android/iOS）；NVIDIA 消费卡上性能通常落后 llama.cpp |
| **LostRuins/koboldcpp** | 12k | C++ | 复用 llama.cpp | AGPL-3.0；单文件分发 |
| **Mozilla-Ocho/llamafile** | ~16k | C | 复用 llama.cpp | 单文件可执行 |
| **ml-explore/mlx** | 29k | C++/Python | 自研 | 仅 Apple silicon |
| **microsoft/BitNet** | 41k | C++ | 1-bit (bitnet.cpp) | 只针对 1-bit 模型 |
| **janhq/jan** | 45k | TS | 复用 llama.cpp | GUI |
| **lmstudio-ai/lms** | 5.4k | — | GGUF | GUI，闭源客户端 |

### B. Serving 路线（非正规对手，但定义 feature 边界）

| 项目 | ★ | 关键事实 |
|---|---|---|
| **vllm-project/vllm** | 95k | PagedAttention、continuous batching + chunked prefill + prefix caching、CUDA graph、FP8/NVFP4/INT4/GPTQ/AWQ/GGUF、multi-LoRA |
| **sgl-project/sglang** | 38k | README 明写「optimized for agentic workloads, large-scale serving, and **RL rollouts**」；RTX 30/40/50 系列在支持列表内 |
| **NVIDIA/TensorRT-LLM** | 15k | 按 GPU 编译 engine，Blackwell 上最强；对 laptop 不友好 |
| **InternLM/lmdeploy** | 8.1k | TurboMind engine |
| **hf/text-generation-inference** | 11k | 2026-03 后不再更新 |

### C. RL / rollout 路线（instinct finetune 的参考）

| 项目 | ★ | 事实 |
|---|---|---|
| **unslothai/unsloth** | 78k | consumer GPU 上训练；GGUF/MLX |
| **huggingface/trl** | 20k | RLHF 标准库 |
| **OpenRLHF/OpenRLHF** | 10k | agentic RL |
| **THUDM/slime** | 8.7k | RL scaling，SGLang 做 rollout |
| **NovaSky-AI/SkyRL** | 2.4k | 模块化全栈 RL |
| **volcengine/verl** | — | HybridFlow，rollout 与 training 解耦的范式 |
| **theroyallab/tabbyAPI** | 1.5k | exllamav3 的官方 server，AGPL-3.0 |

### D. Recursive 路线（RLM，同属竞品但形态不同）

| 项目 | ★ | 语言 | 事实 |
|---|---|---|---|
| **alexzhang13/rlm** | 5.7k | Python | MIT OASYS 官方实现，NeurIPS 2026 (arXiv 2512.24601)；含 `training/`（prime-rl） |
| **avbiswas/fast-rlm** | 480 | TS + Pyodide | 唯一非 Python，但内嵌 Python 语义 |
| rlm-* 生态 | 数十–数百 | Python / TS | 均为 API 之上的 orchestration |

RLM 是 task-agnostic 的 **inference 范式**：把 prompt 变成 REPL 里的变量，让 LM 写代码去
examine / decompose / 递归调用自身。它本身不跑 kernel —— 依赖 vLLM/SGLang/llama.cpp 或几家 API。

**为何这条线几乎全是 Python**（按决定性排序）：

1. **Python 是语义基质，不是实现选择**：模型写出的代码就是 Python，换语言只是省/加一层边界。
   `fast-rlm` 用 TS 后仍需 Pyodide 即为例证。
2. **瓶颈是 model latency**：一次 sub-call 数百 ms–数秒，host 的 µs 级开销不可见，没有性能动机。
3. **它是 orchestration layer**：性能在 kernel，与 [01](01-inference-finetune-boundary.md) 的 boundary 一致。
4. **沙箱生态 Python-first**：local/ipython/docker/modal/prime/daytona/e2b。
5. **训练侧同 repo**：prime-rl → PyTorch。换 C++ 只会多一层序列化。
6. **`fast-rlm` 证明 host 语言由部署形态决定，不由速度决定**

## 关键判断

### 1. 没有谁同时占住三件事

| 要求 | llama.cpp | exllamav3 | vLLM/SGLang | mistral.rs |
|---|---|---|---|---|
| 无 PyTorch 的 native runtime | ✅ | ❌ | ❌ | ✅ |
| tensor-core-native 现代 quant | 部分（Q4_K_M 有 dequant 开销） | ✅ EXL3 | ✅ 但不面向 laptop | 部分 |
| per-token logprob | ✅ | ✅ | ✅ | ✅ |
| adapter hot-swap | LoRA ✅ | 有限 | multi-LoRA ✅ | LoRA ✅ |
| consumer GPU 为第一目标 | ✅ | ✅ | ❌ | ✅ |

→ **空位是**：native（无 PyTorch）+ EXL3 级 quant 数值 + 面向 laptop 的 engine 结构。

### 2. llama.cpp 是性能基线，不是可超越的稻草人

它的 CUDA kernel 多年打磨，Q4_K_M 在 RTX 4060 一档是绝大多数用户的体感基准。
新引擎必须在同 quant bit-width 下比较，而且必须证明 dequant overhead 真的降下来了。

### 3. EXL3 是数值上最有价值的参考

基于 QTIP 的 trellis quantization，配合 tensor core 直接吃 quantized weight。
代价是绑 PyTorch。instinct 若采用同类思路，需要在 C++/CUDA 里重实现 dequant-GEMM，
这是整个项目最重的一块，也是唯一能真正拉开差距的一块。

### 4. mistral.rs 证明 Rust 可行，但 MoE 上仍打不过 vLLM

其 README 自报 BF16 MoE prefill：B200 上 3467 vs vLLM 28532 tok/s。
说明 host 语言不构成瓶颈，**但 kernel 与 scheduler 的成熟度构成**。

### 5. RL rollout 已经是 serving engine 的显式目标

SGLang 直接把 "RL rollouts" 写进定位，slime 用 SGLang 做 rollout。
这验证了 [01](01-inference-finetune-boundary.md) 的 boundary：
rollout 属于 inference engine，training 属于独立 process。

### 6. RLM 不需要 C++，但给 engine 提了硬要求

RLM 的 Python 是语义需要，不是性能妥协 —— 所以「用 C++ 重写 RLM」是伪需求，
正确关系是 **instinct 作为 RLM 的后端**。RLM 的调用形态恰好压在 instinct 的强项上：

| RLM 调用形态 | 对 engine 的要求 |
|---|---|
| 一次 completion fan-out 出大量短请求（`llm_query_batched` / `rlm_query_batched`） | continuous batching 必须好 |
| 父 context 被反复切片喂子调用 | **prefix caching 是硬需求** |
| 短输入短输出（数十 token） | launch 开销占比最高 → CUDA graph 优势区 |
| 训练需要 `log π_old` | per-token logprob |
| 训练出的 policy 回灌 | adapter hot-swap |

这与 [03](03-rsi-minimal-features.md) 的需求高度重合。

### 7. 案例：`rec` 为什么能在 M4 Pro 上赢 llama.cpp 1.4–2.6×

**事实**（`recursive-oss/rec`，Apache-2.0，Python + MLX，CLI 为 Go）：

- 只服务自家模型 **Flint**：40B total / **2.5B active** MoE，49 层，hidden 2048，
  256 experts top-6，`sliding_window=513`，vocab 150144。
- 权重 4-bit（含 lm_head 4-bit），KV 为 **K 8-bit / V 4-bit, group 64**。
- 实测（M4 Pro 48 GB，4-bit，prefill 不计，1024 output）：rec `131.2 → 22.6` tok/s，
  llama.cpp `88.0 → 8.6` tok/s。**1K 处 1.5×，252K 处 2.6×**。
- 引擎实现：`metal megakernel` —— **整个 decode forward pass 融合进一个 Metal kernel**，
  权重常驻；`expert_teams` / `kv_teams` / `rank_routing` / `mixed_bits` 按 36（M4）/76（M5 Max）
  个 worker 手工排布；argmax 也做进同一个 kernel。
- 限制：仅 M4 Pro / M5 Pro / M5 Max、≥48 GB、**single-session**（`is_batchable = False`）。
- llama.cpp 侧：`LLM_ARCH_FLINT` 已在 `llama-arch.cpp` 中，能跑；Metal 后端是 per-op kernel
  （`mul_mv` / `mul_mm` / `fa_*`）+ fusion pass（`ggml-metal-fusion.cpp`），**没有整模型 megakernel**。

**为什么赢（按贡献排序）**

| # | 原因 | 说明 |
|---|---|---|
| 1 | **whole-forward megakernel** | 每 token 一次 dispatch，而不是数百次；无中间 buffer 往返；权重常驻 |
| 2 | **模型-引擎-量化协同设计** | Flint 的 2.5B active、SWA 513、Q3/Q4/Q8 混精，都是照着这个 engine 定的 |
| 3 | **KV 量化 + 滑窗** | 长上下文时 decode 受 KV 流量支配；K8/V4 + group 64 + SWA 513 直接把字节数压下来 → 2.6× |
| 4 | **single-session 去掉通用性开销** | 无 batching、无多租户、固定 4×65536 KV block |
| 5 | **per-chip 手调** | 36 / 76 workers、prefill chunk 2048 / 4096，只支持三款芯片 |

**这是不是「kernel 更好」？**

不是 GEMM 更快，而是**执行模型不同**：llama.cpp 是通用 graph executor，每个 op 一个 kernel；
rec 是**整模型单 kernel + 常驻权重**。在 M4 这种带宽有限、dispatch 开销占比高的 mobile GPU 上，
两者的差距会被放大。

**llama.cpp 在 M4 上是否 under-optimized？**

部分成立，但要分清两种含义：

- **作为通用引擎并不差**：Metal 后端成熟，有 fusion pass，Q4_K_M 在多数模型上是合理基线。
- **作为「为某一个模型极致优化」的引擎，确实留了大量空间**：没有整前向融合、没有 resident weights、
  没有 per-model tile/worker 调参、quant 格式是通用的而非协同设计的。

差距的准确说法是：**通用性的代价**，不是 bug。rec 用「只支持 1 个模型 + 3 款芯片 + 单会话」换来了 1.4–2.6×。

**对 instinct 的含义**

| 结论 | 理由 |
|---|---|
| 「tied to several small OSS LLM」策略被验证 | 模型特化确实能换来 1.4× 以上 |
| 但不能手写 megakernel | rec 只支持 1 个模型；instinct 要支持「several」，必须**生成**而不是手写 → croqtile 的用武之地 |
| megakernel 是方向 | runtime 的终点不是 CUDA graph，而是 whole-decode single kernel |
| 量化必须与 kernel 协同设计 | Flint 的 lm_head 4-bit、KV 混合精度都是引擎需求驱动的 |
| 不要复制 rec 的约束 | single-session / 48 GB / 3 款芯片，对 instinct 太窄 |

**基准口径提醒**：prefill 不计、单会话、4-bit 但两边 quant recipe 不同（rec 是 QAT 蒸馏过的混精，
llama.cpp 大概率是通用 GGUF）。这个对比能说明方向，不能直接当性能目标。

## 对 instinct 的取舍

| 项目 | 建议 |
|---|---|
| v1 性能基线 | **与 MVP 同 quant**（`Q8_0` / `Q4_0`）对标 llama.cpp；EXL3 级作为 post-MVP 目标 |
| quant 格式 | 不由本文决定，见 [05](05-modules-and-host-language.md) 的 MVP implementation choices |
| engine 结构 | 抄 vLLM/nano-vllm 的 scheduler + block manager 语义，不抄它的 Python |
| kernel 来源 | **vendor 上游为稳定默认**；croqtile 为一等产出路径；手写 CUDA 为逃生通道（见 05） |
| finetune | 当前 Unsloth，终态 self-built fixed trainer；rollout 与 training 解耦（见 06） |
| RLM 定位 | **post-MVP**；不做 RLM，做它的后端 |

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| fork llama.cpp 做 inference | 与「extreme performance + 自有 kernel」目标冲突，且 ggml 图执行层会限制 kernel 自由度 |
| 直接包 exllamav3 | 绑死 PyTorch，违背 native runtime 定位 |
| 走 MLC 的编译路线 | TVM 集成成本极高，且 NVIDIA 消费卡上性能不占优 |
| 只做 Ollama 插件 | 无性能上限，也无 research 价值 |

## OPEN

- none（MVP 用 GGUF `Q8_0` + `Q4_0`；K-quant 与 EXL3 类格式明确 post-MVP，
  见 [05](05-modules-and-host-language.md) 的 MVP implementation choices）