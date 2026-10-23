# 02 — 为什么 inference 与 fine-tuning framework 大多分离

## 结论

分离不是历史偶然，而是六个约束同时指向同一结果。真正站得住的边界是：

> **frozen quantized base + 小 trainable adapter** 算一个产品；
> **full-weight training** 算另一个产品。

## 1. Memory budget 差一个数量级

同一个 7B model：

- **inference**：INT4 weights ≈ 3.5 GB + KV cache，8–12 GB laptop GPU 可跑
- **fine-tuning**：bf16 weights (14 GB) + gradients (14 GB) + Adam moments (28 GB)
  + fp32 master (28 GB)，起步 80+ GB

hardware tier、memory manager、offload 策略、quantization 方案，从第一条约束就不同。

## 2. 核心 kernel 几乎不重叠

- **decode**：M=1，memory-bandwidth bound → split-K、weight-only quantized GEMV
- **prefill**：compute-bound → tensor core、大 tile
- **training**：compute-bound GEMM + 只在 backward 存在的整套 kernel
  （dY/dX/dW、softmax backward、RMSNorm backward、fused cross-entropy、activation recomputation）

`flash attention` forward 共享，backward 是 training-only。inference 侧 attention 还要再分叉：
`paged KV cache` + block manager 是 serving 概念；training 里整条 sequence 是一块连续
activation tensor，没有对应物。

## 3. Weight-only quantization 是 inference 专属技巧

INT4 weights 不可微，backprop 穿不过去。`QLoRA` 成立的恰恰是**不穿**：base 冻结且 quantized，
gradient 只流向 bf16 LoRA adapter。一旦 training 进场，数值核心就是 bf16/fp32，
quantized 路径退化成 load-time 的一次 dereference。

## 4. 依赖生态互斥

| | inference engine | training framework |
|---|---|---|
| 定位 | deployment product | research artifact |
| 依赖 | 小 binary、无 Python、无 PyTorch | PyTorch autograd、FSDP/DeepSpeed/ZeRO、HF datasets/tokenizers、W&B |
| 稳定度 | 确定、可发布 | 每周追新 architecture，经常 break |
| 例子 | llama.cpp、mistral.rs、TensorRT-LLM、exllama | Axolotl、Unsloth、LLaMA-Factory、torchtune、TRL |

把 PyTorch 生态塞进可发布的 inference binary 是负担；从 training framework 里剥掉它，
又毁掉 researcher 需要的东西。

## 5. Graph model 不同

inference 可 ahead-of-time capture —— 融合、CUDA graph、激进近似。
training 需要 live autodiff graph 与动态 control flow。前者是 compiler 问题，后者是 eager runtime 问题。

## 6. 用户与经济学不同

serving 按 token 收费，每 1% throughput 都是钱，值得极端 per-arch kernel 特化。
training capex 重、摊销长，PyTorch overhead 可忍受。用户也不同：research 的人 vs 跑 deployment 的人。

## 真正共享的部分

forward pass、tokenizer、chat template、model loader、adapter 格式。
所以才有合并工具：`llama.cpp`（inference + LoRA training）、Unsloth（consumer GPU training）、
vLLM（服务 LoRA adapter）。

## 对 instinct 的含义

见 [01-inference-finetune-boundary.md](01-inference-finetune-boundary.md)：共享部分沉淀在 inference 的三个出口，
不共享部分（autograd、optimizer、verifier、RL loop）留在 finetune process。
## OPEN

- none（分离原因本身无未决项；对 instinct 的含义见 [01](01-inference-finetune-boundary.md)）
