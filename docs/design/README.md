# instinct — design notes

`instinct` 的 design 记录索引。文件格式与写作规则见 [`AGENTS.md`](../../AGENTS.md)；
本页只负责索引与汇总 open questions。

## Index

| File | Topic | Status |
|---|---|---|
| [01-inference-finetune-boundary.md](01-inference-finetune-boundary.md) | `inference` module 纯做推理，`finetune` module 为独立 process；不用 long-lived branch | decided |
| [02-inference-vs-finetune-split.md](02-inference-vs-finetune-split.md) | 为什么 GitHub 上 inference 与 fine-tuning framework 大多分离 | analysis |
| [03-rsi-minimal-features.md](03-rsi-minimal-features.md) | 动态 infer → collect → RL/SFT 闭环所需最小 feature set | analysis |
| [04-inference-engine-landscape.md](04-inference-engine-landscape.md) | 开源 inference engine 竞品调研：consumer / serving / RL / RLM 四层，quant 路线与空位 | analysis |
| [05-modules-and-host-language.md](05-modules-and-host-language.md) | module 划分、host language、kernel 四路径、Tier A/B、**MVP milestone 与 hot model Qwen3.8-27B** | decided |
| [06-finetune-landscape.md](06-finetune-landscape.md) | consumer GPU fine-tune 竞品；**peak VRAM 优先**；当前 Unsloth，终态 self-built fixed trainer | decided |
| [07-repo-layout.md](07-repo-layout.md) | repo 目录结构（含 `rsi/trajectory`、`harness/`、`benchmark/`）、所有权、十一条不变量、RSI 演进压力 | decided |
| [08-kernel-module.md](08-kernel-module.md) | kernel module：单一 C ABI + 函数表 backend、目录、算子集、导入前沿实现的统一方式 | decided |
| [09-benchmark-tool.md](09-benchmark-tool.md) | benchmark 作为 tool：`instinct_benchmark` 库 + `benchmark-tool`（`compare`/`tokens`），logits 与 greedy generation parity，tests 直接引用其接口做算子级精度对比 | decided |
| [10-weight-binding.md](10-weight-binding.md) | GGUF tensor name → block 权重：block 矩阵 quantized view，norm/小向量 f32；主层 + MTP（nextn）binding | decided |
| [11-prefill-forward.md](11-prefill-forward.md) | forward：embedding → 64 blocks → final norm → lm_head；prefill + dense KV cache / GDN state 的 decode | decided |
| [12-sampler.md](12-sampler.md) | sampler：greedy / temperature / top-k / top-p，单序列 CPU reference；inverse CDF | decided |
| [13-lm-head-quantized.md](13-lm-head-quantized.md) | quantized lm_head：mmap view + per-block dequantize，替代 f32 常驻 | decided |
| [14-block-quantized-views.md](14-block-quantized-views.md) | FFN 矩阵 quantized view + batched typed linear（attention/GDN 部分由 15 反转） | superseded |
| [15-attention-gdn-quantized-views.md](15-attention-gdn-quantized-views.md) | attention/GDN 矩阵 quantized view；block 矩阵全部转为 mapping view | decided |
| [16-serving-session.md](16-serving-session.md) | frontend Session + streaming + 内部 token-ID HTTP/SSE server；OpenAI schema 待 tokenizer | decided |
| [17-parallel-linear.md](17-parallel-linear.md) | kernel 内部 thread pool；linear 按 output row 并行，bitwise 不变 | decided |
| [18-continuation-scoring.md](18-continuation-scoring.md) | continuation scoring：teacher-forced raw logprob；token-ID CLI + HTTP `/score` | decided |
| [19-perf-readout.md](19-perf-readout.md) | performance readout：versioned suite、committed baseline、gate 与 RSI 可验证 metric | analysis |
| [20-serving-ceiling.md](20-serving-ceiling.md) | 个人单卡 compact model serving 天花板：batching/prefill/KV 优先，whole-model megakernel 仅作 Tier B last mile | decided |
| [21-kernel-dispatch.md](21-kernel-dispatch.md) | kernel plan：按 (op, dtype, shape) 选择 CroqTile/手写 CUDA 实现；实测表 + perf 校验 | decided |
| [23-model-megakernel-dispatch.md](23-model-megakernel-dispatch.md) | Qwen27B opt-in whole-model persistent decode、shared arena reuse、B1–64 正确性、B1/4/16/32/64 稳态与 Q4 int8 dp4a RSI 进展 | analysis |
| [24-megakernel-baseline-preparation.md](24-megakernel-baseline-preparation.md) | 外部 baselines 一次性准备与 source ownership；performance-only KEEP 由 25 替代 | superseded |
| [25-megakernel-rsi-objectives.md](25-megakernel-rsi-objectives.md) | 自主优化、FP32 policy、performance/capability KEEP、大 size coverage 与可用 baseline 启动边界 | decided |
| [26-croqtile-whole-model-megakernel.md](26-croqtile-whole-model-megakernel.md) | CroqTile 写的 whole-model decode megakernel：指令表 + arena 偏移、一次 cooperative launch、对 conventional 的 B1–64 与 4096 context 正确性 | analysis |

## Open questions

- CUDA backend 的 allocator/stream、weight streaming 与 `DeferSync` stream ownership（见 08）？
- CUDA kernel 模块的 q8 workspace ownership/生命周期，以及随 CUDA graph capture 的迁移（见 08）？
- CUDA attention 的 prefill K/V 复用、decode 侧 GQA 剩余 K/V 重复的继续摊薄
  （G>3）与 pair-path 的 split ladder 重调，以及 GDN token-serial
  prefill cross-forward cache（见 08）？
- attention/gdn_step 的 C ABI 形状（见 08）？
- strided CUDA shim 与 contiguous C ABI 的映射（见 08）？
- C ABI 版本化：符号前缀 `ik_v1_*`，还是单独的版本查询符号？
- weight binding 的 dequantized block cache 策略（见 10）？
- batched typed linear 的 tile 大小与长 prompt 的 activation buffer 分块（见 15）？
- `bind_block` 返回的 block matrix view 是否应由 Model-owned plan 持有，避免悬空（见 15）？
- 真实权重验证是否进 self-hosted GPU CI（见 10）？
- paged KV / block manager、eviction、batched decode 与 prefix cache（见 11）？
- binding/residency 策略是否上移到 runtime driver（见 11）？
- tied embedding 的支持方式（见 11）？
- logits / generation parity 的多 quant 覆盖与按 prompt 的容差表，以及
  `llama-logits --gpu-layers`（见 09）？
- reference 的 build-flag（-O2/-O3）sensitivity 如何钉住（见 09）？
- sampler 的 RNG state 迁移、跨平台 determinism 与 batched sampling（见 12）？
- OpenAI-compatible schema 何时接入（见 16）？
- server auth/TLS（见 16）？
- CPU thread pool 的线程数/affinity、多 Session admission，以及 attention/norm 并行与 SIMD 双路径（见 17）？
- multi-session scheduler / CUDA admission / streaming backpressure（见 16）？
- prompt 恰好填满 context 时「最后一次采样不占 KV」的语义（见 11）？
- tokenizer / chat template 如何包裹 Session（见 16），以及 HF `tokenizers` C ABI +
  `tokenizer.json` 依赖何时批准（见 05）？
- continuation scoring 的并行 batched scoring（见 18）？
- 非 stream generation 的 timeout partial 响应是否加 per-sample `cancelled` 字段（见 18）？
- performance readout 的阈值冻结、confirm/A-A calibration、VRAM 测量、server
  prompt-cache workload sweep 与 scheduled standard/long（见 19）？
- `server_compare.py` / `baseline/llama_cpp.sh` 的 llama KV/FA 默认值（见 19）？
- RSI 的 eval-result 驱动自动 promote/rollback 状态机与候选 config 回滚（见 19）？
- 个人单卡 serving 的产品主战场（1B–8B 还是 27B dense）、reference GPU（4090 24 GB
  还是 5090 32 GB）、KV 精度/SLO 与 Tier B 的 ROI gate（见 20）？
- kernel plan 的 CroqTile 依赖头 vendored vs 外部 checkout、激活 dequant 位置、
  arm workspace 归属、表生成方式，以及 generated `.cu` 对 I6 的例外校验（见 21）？
- Model-level Mega kernel 的 optimized linear 保留、register specialization、tile-level
  scheduling、plan caching 与长 context/quality/SLO 验证（见 23）？
- CroqTile whole-model Mega kernel 的性能（dp4a/WGMMA linear、state 常驻 arena、smem lifetime 复用）、运行时 block 数选择与更长 context/更大 batch 验证（见 26）？
