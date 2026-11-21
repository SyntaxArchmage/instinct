# 20 — 个人单卡 compact model 的 serving 性能天花板

## Context

产品目标：个人电脑、单 GPU、compact model（约 1B–30B）、一个用户但可能有多个并发
session（chat / coding / agent）。问题是：要摸到这类 serving 的性能天花板，是否应该
把主要工程投入到 **whole-model megakernel**（把整个 decode 模型 fuse 成一个
persistent kernel）？

2026-11-08 用 5 个独立 lens（megakernel 现状、serving systems、roofline、硬件可移植性、
反证）+ 一份 synthesis + 一轮 adversarial review 做了调研。本文件记录结论与决策；
具体数字均标注口径，未标来源的为估算。

## Decision

**不是。whole-model megakernel 不作为主线，也不作为第一优先。**

对「个人电脑、单卡、compact model、多 session serving」这个产品形态，性能天花板由三层
决定，按杠杆从大到小：

1. **bytes/token**：weight quantization、KV precision。decode 每 token 的硬上限是
   `BW_eff / (W + B·KV)`；megakernel 不改变分子，也不抬高 roofline。
2. **多 session 共享一次 weight read**：true batched forward + continuous batching +
   paged KV。B 条 sequence 共享一次权重读取，aggregate 近似随 B 增长到 compute/KV-bound。
3. **BW utilization**：kernel 内部效率（quantized GEMM 的 tiling/occupancy/指令数）、
   CUDA graph/PDL/layer fusion、以及最后的 region/whole-model megakernel。

megakernel 只作用于第 3 层，而且只在 batch 小、模型小、launch/tail 占比较大时显著。
把它当主线，会先锁死 batch=1 的 shape，再回头补 batching 就要重写架构。

**正确顺序**：Tier A 先做成真正的 serving core（batched forward + continuous batching +
paged KV + prefill 独立路径 + CUDA graph/fused kernels），Tier B 的 region megakernel
只作为 hot model、低 batch 的 last-mile 加速器，并永久保留 Tier A fallback。

## Evidence

### 1. Roofline 先钉死上限

- Decode 每 token 必须流过全部 active weights：`tokens/s ≤ BW_eff / bytes_per_token`。
  27B Q4_0 约 16.0 GiB；H800 PCIe 实测 HBM 约 1.9 TB/s，理论约 **111 tok/s**。
- instinct 当前实测（[19](19-perf-readout.md) 的 27B Q4_0 表）：ctx-128 decode 62.14
  tok/s（**55.8% roofline**）、ctx-32768 decode 13.48 tok/s（约 14%）；ctx-128 prefill
  371.9 tok/s、ctx-32768 prefill 190.9–191.6 tok/s。
- 27B 的 megakernel 账必须拆成三行，不能把 56→78% 都算成 MK 的收益：
  - 当前 62.14 = 55.8% of 111；78% = **86 t/s（+39%）**；
  - 若 Tier A 先把 kernel 做到 70% = **77 t/s**，MK 再推到 78% 只剩 **+11.6%**；
  - 若 MK 只回收 launch/tail gap（decode window 约 9%），则约 **1.05–1.10×**。
- Consumer：RTX 5090 HBM 约 1.79 TB/s、RTX 4090 约 1.01 TB/s。27B Q4 在 4090 的
  100% roofline 约 **58.7 tok/s**，60–70% BW 是 **35–41 tok/s**；5090 的 100% 约
  **104 tok/s**。30B Q4 的 94–105/53–59 tok/s 是 100% roofline，不是可承诺的实测。
  llama.cpp 在消费卡上已能到 55–82% roofline（1B/4B 档更高）。
- 结论：**megakernel 只能把 achieved BW 推向 roofline，不能突破 roofline。**
  在 27B dense 上，它只能回收 utilization gap；如果 Tier A 已经把 BW 做到 70%，
  MK 的 last-mile 空间约 1.1×，不是小模型 demo 的 2–3×。

### 2. 多 session 的一阶杠杆是 batching，不是 fusion

- Public sweep：A10G 4B FP16 从 B1 49 tok/s 到 B16 549 tok/s（11.2×），median ITL 仅
  从 20.0 ms 升到 24.3 ms；公开 8B 档约 198→1020 tok/s（约 5.2×）；27B Q4 在 24 GB
  上 4K prompt 的 4 session 约 3.5×、8 session 约 4–5×，16 session 只在 short ctx
  可行（modeled，非实测）。对个人 2–4 session，现实预期先按 **2–4× aggregate**，
  8–16 session 按 5–8×；不要按 11× 承诺。
- instinct 目前 `max_concurrency` 默认 1，scheduler 是 serial chunk scheduler，一次
  forward 只服务一条 sequence。Oct 31 的 cap=1 compare run 实测 `active` 恒为 1、
  burst 约 1.01× vs serial；Nov 5 的 matrix（max_concurrency=2）peak active=2，但
  仍是 **interleaved**（同一线程交错 step），不是一次 forward 的多 sequence
  batching。**这是当前 serving 的第一缺口，不是 kernel boundary。**
  （[16](16-serving-session.md) 的 OPEN 已明确：batching 归 [11](11-prefill-forward.md)/M4。）
- 注意：batching 不是只改 scheduler。当前 `linear_q4_dp4a` 是 GEMV 形状
  （ncu：24.4% occupancy、52.6% memory throughput、67.7% SM throughput）；B8–16
  需要 batch-aware GEMM/tensor-core/MMQ 与 batch-aware KV，否则 batching 收益会停在
  kernel 形状上。这一项与 Phase 1 同时做。

### 3. megakernel 的收益随模型变大、batch 变大快速衰减

- Hazy Llama-1B on H100（baseline 是 CUDA-graph + torch.compile 的 vLLM）：
  78% BW、<1 ms/forward，约 2.5× vLLM / >1.5× SGLang。
- Cohere 30B MoE（3.3B active，baseline vLLM）：B1 292 vs 185 tok/s（1.58×）；
  B8 只剩 1.32×（真实 routing）/1.14×（uniform）；端到端 1.25–1.41×。
  它本身支持 continuous batching + paged KV，BS 1–8，prefill 仍是 PyTorch 且会暂停
  decode——所以「MK 与 batching 不兼容」不成立，真正的限制是 shape specialization
  / occupancy / batch bucket。
- Hazy 70B / 8×H100 TP megakernel 对 SGLang 仅 +22%；Photon 2.6 Qwen3.5-27B FP8
  on B200 对 vLLM c=1/2/4/8 为 1.19/1.23/1.16/1.11×（双方都用 DFlash，不能把 absolute
  411 tok/s 当纯 MK 收益）；MPK Qwen3-8B on A100 14.5→12.5 ms/token（1.16×，
  baseline 是 vLLM）。
- 「0–4 个 megakernel/region」的组合常优于单个 monolith；CUDA graph + PDL 已能吃掉
  大部分 launch 收益：81-kernel PDL chain 达到 matched persistent megakernel 的
  97.4%（983.1 vs 1,009.7 µs）。PDL 需要 sm_90+；4090 是 sm_89，只能用 CUDA graph。
- 结论：MK 的强证据区间是 **1B–8B、batch 1–4、baseline 未接近 roofline**；
  8B 级别的同 baseline 实测约 1.16×，1B/0.8B 的 1.55–2.5× 分别对 llama.cpp BF16 /
  vLLM，不能直接外推到 4B/8B 的 graph-enabled baseline。27B dense + batch≥8
  约 1.1×；MoE 30B 的 B8 仍有 1.14–1.32×，不能把 dense 的衰减套到 MoE 上。

### 4. 当前 instinct 的瓶颈在 kernel 内部和 prefill，不在 launch boundary

- `var/perf/decode.sqlite`（4K prompt + 2 decode steps）：约 1,003 kernels/token，
  decode window 369.8 ms，GPU busy 90.98%，gap 33.34 ms（9.0%），mean gap 2.08 µs、
  p50 1.34 µs；kernel 分布 `linear_q4` 66.5%、`attention` 10.9%、`gdn_scan` 7.5%；
  ncu 对 `linear_q4_dp4a` 报 24.4% occupancy、52.6% memory throughput、67.7% SM
  throughput。**瓶颈在 kernel 内部，不在 kernel boundary；whole-model fusion 只能
  回收那 9% 的 gap 加上 activation/tail 的小项。**
- Prefill 是 compute-bound 大 GEMM，megakernel 无收益。repo matched 的 instinct vs
  llama.cpp Q4：1K 1485 t/s（4.0×）、4K 1760（5.3×）、32K 1708（8.9×）；instinct
  32K 约 191.6 t/s。32K 匹配 llama 约 19.2 s，不是 34 s；1,909 t/s 是外部/warm 数，
  不在 repo matched run。
- Prefill 占 wall 的比例取决于 decode budget：suite 的 16-step case 约 99.7%，
  ~500-token 生成约 82%，4K 生成约 98.6%。不要把 82% 当默认。
- MTP 当前在 Nov 5 matrix 是 23.6 vs plain 64.4 tok/s（0.37×）；旧的 f32 lane 读数
  是 31.8 vs 48.9。MTP K=1 的 break-even acceptance 随 plain decode 变快而更高
  （>84%），即使修好 verify/replay，MTP K=1 也到不了 1.5–2.5×；那个区间属于
  EAGLE-3/DFlash（DFlash 3090 27B 2.55–3.43×，带 3.46 GB draft + DDTree）。

### 5. 硬件与工程成本把 whole-model MK 锁在 NVIDIA CUDA

- Consumer 带宽跨度约 7×：RTX 5090 ~1.79 TB/s、4090 ~1.01 TB/s、RX 7900 XTX ~960
  GB/s、M3 Ultra ~819 GB/s、M4 Max ~546 GB/s、Strix Halo ~256 GB/s。
- Apple：public Metal 无 grid barrier。MacPaw 的通用 MoE megakernel 原型在 M4 Pro 上
  174 vs 96 µs（1.8× slower），但作者明确说这是 exploratory diagnostic，不能证明
  Metal MK 不可行；27B whole-model 受 register/threadgroup/forward-progress 约束。
  Lithos 的 >200 tok/s 是 layer-wise MK + ICB replay **加上 DSpark speculative
  decoding**，不是纯 MK；M5 Max plain decode 的带宽 ceiling 约 38 t/s。Apple 是
  capacity tier，不是 whole-model MK 的战场。
- AMD/ROCm 对新架构有滞后，Strix Halo 256 GB/s 已接近带宽 ceiling；定位为更晚的
  value tier。
- 工程成本：手写 whole-model MK 约 1,200 行/0.6B 模型；换模型/量化/架构要数天到数周；
  TensorRT-LLM 式 compile tax 约 10–60 min/model。模型 churn 周级、hybrid attention
  / MoE / KDA 仍在演化。只有 codegen + parity gate + 永久 fallback 才可持续。
- 27B on H800（sm_90）的数字不能直接外推到 consumer sm_89/sm_120。CUDA graph 可用，
  PDL 只有 sm_90+；4090 只能用 graph + layer fusion。

## 决策与路线

### 目标

先用 Tier A 把 **多 session serving** 做真，再把单 stream decode 推到 roofline，
最后才评估 Tier B。每个阶段都以 readout 的 p50/p99 TTFT、ITL、aggregate tok/s、
KV capacity 和 roofline utilization 作为 exit criteria。

### Phase 0 — 测量与 gate

- 在目标 consumer 卡上跑 27B Q4 与 8B Q4 的 c=1/2/4/8/16 sweep；同时报 TTFT
  p50/p99、ITL p50/p99、aggregate tok/s、KV precision 与 ctx length。
- Baseline 用 llama.cpp Q4（当前 instinct decode 已是它的 0.61–0.86×，prefill 才
  0.19×），不要拿 naively-configured vLLM 当唯一 baseline。
- 用 nsys/ncu 复测 batch-1 decode BW utilization 与 per-token gap，
  算 `gap / weight-memory-time` 比值；这是 Tier B ROI 的第一个 gate。
- 低风险早期收益：decode 的 CUDA graph capture（固定 position/workspace 地址）。

### Phase 1 — serving core（最高优先）

- Backend 增加 group forward：一次 forward 服务一个 batch 的多条 sequence。
- Scheduler 的 `step()` 批量化；接上 paged KV allocator 与 chunked prefill。
- 同时把 decode GEMM 从 GEMV 形状升级到 batch-aware/tensor-core/MMQ；MLP 的 batch
  linear 已证明能共享 weight read（见下），所以先 batch attention/GDN 的 row-wise
  投影与 core，再评估 tensor-core MLP。
- 保持 `max_concurrency = 1` 的串行路径作为 fallback；batching 只作为默认路径。
- Exit criteria：B4 aggregate ≥3×、B8 ≥6×；per-session p99 ITL 不超过 B1 的 2×；
  每条 sequence 与串行 greedy 流逐 token parity。

**2026-11-08 实测（27B Q4_0，`--tier batch`，prompt 32 / new 32，cache off）**：
`run_batch` 接通后 c=2/4/8 的 `peak_active = 2/4/8`、`active>1` 占比高，burst
1.91/1.98/2.17 req/s（约 61/63/70 tok/s），sequential decode 63.7 t/s。aggregate
几乎不随 C 增长，per-step 时间随 C 近似线性增长。单 sequence 的 group 走
`Session::decode_pending` 的 serial fast path，不再为 `decode_batch(1)` 付 row copy。

**kernel-level 读数是本轮的关键反证**（`test_cuda_linear` 的 `check_batch_scaling`，
Qwen3.8-27B 的 gate 形状 `[17408, 5120]` Q4_0）：

| batch | ms/call | ms/row | rows/s |
|---|---|---|---|
| 1 | 0.040 | 0.040 | 24,988 |
| 2 | 0.047 | 0.023 | 42,598 |
| 4 | 0.071 | 0.018 | 56,049 |
| 8 | 0.086 | 0.011 | 93,287 |

MLP 的 row-wise linear **已经在共享 weight read**（8× row 只花 2.15× time，per-row
3.6× better），所以 full-model 的 flat aggregate 不是 MLP linear 的 compute-bound；
大头是 **per-sequence 的 attention/GDN**：`decode_batch` 目前对每条 sequence 单独跑
`full_attention_block`/`gdn_block`，它们的 q/k/v/o 投影、conv/scan 和 attention core
仍是 seq=1，随 C 线性放大。下一步是 batch attention/GDN 的 row-wise 投影，再 batch
core（flash-decoding 的 per-sequence KV、GDN scan）；tensor-core MLP 不是当前 blocker，
降级为后续单 kernel roofline 的一部分。

**GDN 批量投影的 parity 反证（2026-11-08）**：把 `gdn_block` 拆成
`gdn_project`/`gdn_core`/`gdn_out` 后，尝试在 group 内用 `seq = batch` 批量四个
projection 与 `ssm_out`：batch 与 single decode 的 logits `max_abs ≈ 0.089`，
**greedy argmax 翻转**；只 batch `ssm_out` 也复现。当前 batch decode 回到 per-seq
`gdn_block`，真实 27B 的 batch vs single 恢复 bitwise；下一步必须先把 batch linear
对这些形状做成**逐行 bitwise**（或明确 top-k parity contract），再 batch GDN，最后
attention。`gdn_project`/`gdn_core`/`gdn_out` 的拆分保留，作为该路径的 seam。

**但隔离后的 linear 形状是 bitwise 的**（`test_cuda_linear` 的
`report_gdn_batch_bitwise`，27B GDN 维度、batch=8 vs 8 次 seq=1）：
`wqkv 10240×5120`、`z 6144×5120`、`beta/alpha 48×5120`、`ssm_out 5120×6144`
全部 `max_abs=0`。**block-level 隔离**（`test_cuda_real_gdn` 的
`check_batch_composition`）进一步定位：batch 的四个 projection 与 per-seq `gdn_block`
逐行 bitwise；batch 的 `ssm_out`（`linear_residual`）对实际 o 值有 **4.8e-7** 的单
ulp 级差异，足以让 greedy argmax 翻转。把 `ssm_out` 改回 per-seq 后，batch 的
projection + per-seq core/out 在 block 和 full model 上都恢复 **bitwise**。

**当前已启用**：`decode_batch` 对 48 个 GDN 层的四个 projection 做 group 批量
（`gdn_project(seq=B)`）；GDN core 的 **conv1d + gdn_scan 一次 group kernel**
（per-seq window/recurrent pointer 数组），L2/RMS 按 group 行批量；`ssm_out` 也按
group 一次 `linear_residual`。MLP 批量。16 个 full-attention 层的 q/k/v projection
也批量，q/k norm 与 RoPE 按 group 行一次完成（absolute-position 常量表 + per-seq
positions），
attention 走 **multi-sequence 单 kernel**（grid `z=batch`，per-seq KV cache 与
`kv_len`），total ≥ 64 的 split-KV sequence 走一次 **group split/combine launch**
（per-seq splits/partials；split kernel 的 warp 网格按 Σ heads·splits 展平，
split 档位不齐时没有空转 warp；combine 的 work unit 是 (sequence, head)，保持
`grid.z=batch`），sigmoid gate 与 `wo` 都按 group 行。真实 27B batch vs
single **四场景 bitwise**（短上下文；70+5 混合；70+255 的 4 vs 8 splits；8-wide
mixed depth，最后一个 step 同时覆盖 full tile、split 分派与 Q5_K dp4a tile）。
`--tier batch` c=2/4/8 从 1.91/1.98/2.17 提升到 **2.31/2.72/3.47 req/s**（GDN
projections +16.6%，GDN core L2/RMS +5.9%，batched conv/scan +4.5%，attention
q/k/v +0.4%，attention core +3.2%/+6.7%/+7.5%，output projections
+0.9%/+0.0%/+3.2%）。tail 改为每个 remainder 宽度 1..7 一个 compile-time tile
（每个 weight row 只读一次；masked 8-token 版本在 Q5_K 上循环内 33 条 local op，
已删除）。对照 llama.cpp 同一 recipe 的 leverage 1.49/1.92/2.19×，当前 instinct
是 **1.16/1.36/1.74×**。

**output projection 的 ulp 根因（2026-11-08，已被同日晚些时候的统一 dp4a 取代）**：
`ssm_out` 在 27B Q4_0 GGUF 里是 **Q5_K**（48 层，其余 projection 是 Q4_0）。Q5_K
当时有 1-token lane、2/4-token warp_value、8-token dp4a 三种算法，batched
`ssm_out` 与 per-seq 有 4.8e-7 级差异并会翻转 greedy。先按 row-exact lane 修复；
随后测量发现 dp4a Q5_K 在 B=8 快 2.5×（0.135 → 0.054 ms），于是 **Q5_K 统一到
dp4a**（decode 与 prefill 同一 kernel，per-token 精确、batch-vs-single bitwise），
lane decode path 与 `kRowExactMaxTokens` 一起删除。Q4_0 的 `wo` 本来就在 1/2/4/8
形状间 bitwise。kernel 单测对 Q5_K ssm_out 形状 gate 了 seq=2/4/8 的 bitwise，27B
real-model 的 8-wide case 覆盖端到端。

已知代价（下一轮）：3/5/6/7 的 compile-time tile 绝对收益仍未被 readout recipe
覆盖（recipe 只有 2/4/8）。

KV row append 现在是一层一次 scatter launch（`attention_kv_append`，per-seq cache
指针与 position 用 by-value record 传参），替代每层 2×B 次小 `cudaMemcpyAsync`；
它是 Phase 2 KV pool 之前的临时 seam：f16/q8 KV 或 block table 到来时推广成带
dtype/stride 的 generic `scatter_rows`，不要把 KV 形状写进 C ABI；
readout 在 recipe 内持平（launch 数收益被 memcpy 的异步 enqueue 掩盖）。
rope 表改为 **model-load 时常量生成**：`[context_length, rot/2]` 的 f32 cos/sin
（27B：262144×32，67 MB）一次 upload，kernel 按 absolute position 索引（serial
传 base offset，batch 用 by-value `RopeBatchPositions` record）。per-step 的 host
trig、rope table H2D 与 workspace table cache 全部删除；表与 layer/session 无关，
不再是会话状态。readout c=2/4/8 **2.31/2.72/3.35–3.47 req/s**。下一轮：prefill 的
tensor-core/MMQ 原型（Phase 2 的 hypothesis）；dp4a full tile 的 latency
tiling（Rows/unroll/WMMA 已试且无收益）。Q6_K lm_head 按 [13] 视为 dead end。

**nsys profile（2026-11-08，`--tier batch` 的 burst-8 server run）**：kernel 总时间
的最大项是 **Q4_0 dp4a full tile `<Tokens=8, Rows=4>`（约 37%，11,696 次，avg
105 µs）**；其次是 sequential leg 的 seq=1 dp4a（约 16%，avg 24 µs）；之后是 Q5_K
lane `<8,1>`（ssm_out decode，约 5%，avg 138 µs）、F32 linears（约 4%）、
`gdn_scan`（seq + batch 合计约 6%）、Q5_K dp4a prefill（约 2%）、Q6_K lm_head（约
2%，avg 1.0–2.7 ms）。结论：**batched step 已经由 linear kernels 主导**，而
`test_cuda_linear` 的 gate shape 在 B=8 时是 0.086 ms vs B=1 0.040 ms（2.15×）——
weight read 仍是每 group 一遍（~8.4 ms 理论），kernel 已经不在 weight-bound，而是
tiling/latency（约 30% HBM）。尝试过 **int8 WMMA**（m16n16k16，per-unit exact int dot + fmaf）：parity
契约成立，但 Q4_0 的 per-32-block scale 让 staging/同步主导，gate shape 在 B=8
慢 4×（0.350 vs 0.087 ms），已回退；详见 [08](08-kernel-module.md)。随后把
**Q5_K 统一到 dp4a**（decode 与 prefill 同一 kernel）：ssm_out 在 B=8 从 lane
0.135 ms 降到 0.054 ms（2.5×），K-lane 的 spill 与 `kRowExactMaxTokens`/
`accumulate_k_lane` 一起删除。下一个剩余项是 Q6_K lm_head（0.87 TB/s，46%
HBM）与 dp4a full tile 的 latency tiling。

**同一 trace 按 forward 宽度复读（2026-11-08 15:07；trace 存于
`var/perf/batch-tier-20261108.nsys-rep`）**：114,426 kernels、3.199 s kernel
time；runtime span 5.77 s 还含模型 upload（cudaMemcpy API 1.79 s），扣除这两项
后的 0.78 s 是 launch gap + API/同步的上界，不可归因，burst-only 窗口留给
Phase 3。110 个 forward = 64 个 B=1（sequential leg 62 + burst ramp 2）+ 24 个
B=8 + 12 个 B=2..7（burst 请求错开到达/离开的 ramp-up/drain）+ 10 个
prefill（seq=32）。逐项：

- **batch-8 的单个 step 约 37–38 ms GPU 时间**：Q4_0 dp4a `<8,4>`
  22.1 ms（59%）、F32 linear 3.9 ms（10%）、Q6_K lm_head 2.7 ms（7%）、
  `gdn_scan_batch` 2.7 ms（7%）、Q5_K dp4a 2.5 ms（7%）、`attention_batch`
  1.5 ms（4%）、Q4_1 `ffn_down` 1.1 ms（3%），其余 conv1d_batch/rope/norm/
  quant ≈1.4 ms（4%）。Q4_0/Q5_K/Q4_1 dp4a + lm_head ≈29 ms/step 仍是 weight
  读取；按每 step 读一遍 16 GiB 模型算约 30% HBM，剩余是 tiling/latency（见上）。
  attention 的 KV prefetch（[08](08-kernel-module.md) §10）按台架的 ~2.5× 估计把这
  1.5 ms 约减半（trace 未复读）。上面的 step 分解里 `gdn_scan_batch`（2.7 ms）经
  [08](08-kernel-module.md) §10 的 cell+k 缓存与 warp-per-chunk 映射按台架 3.5×
  外推为 ~0.8 ms/step（serial 同结构，prefill 同样受益）。两处改动后的
  batch-tier readout **2.46–2.49/2.85–2.89/3.56–3.76 req/s、decode 67.5–68.2 t/s、
  prefill 338–342 t/s**（多次 run 的范围，c=8 的 run-to-run 波动约 ±4%；对照
  attention prefetch 后的 2.40/2.80/3.60、65.4–66.4 t/s、323 t/s。单次 readout 未
  保存 run artifact，paired A/B 仍欠）。
- **prefill 占 trace kernel time 约 28%**：10 个 32-token prefill 共约 0.90 s
  （Q4_0 `<8,4>` 的 gridY=4 部分 696 ms、Q5_K 79 ms、Q4_1 34 ms、F32 38 ms、
  lm_head 10 ms）。8-token tile 每次重读 weight（[08](08-kernel-module.md) §11
  阅读注意 b），而 16-token tile 已按 §10 的死路 (g) 否决；Phase 2 的收益来源是
  chunked prefill 调度，不是 token tile，也不是 decode 的问题。
- **F32 linear 占 trace kernel time 6.5%**（上一段只数了 `<8,4>` 的 130.8 ms
  ≈4%；加上 `T=1` 51.4 ms 与 tail 25.7 ms 共 207.9 ms = 6.5%），全部是 GDN 的
  `ssm_alpha` / `ssm_beta`（96 launches/step）；B=8 的 96 个 call 合计
  3.9 ms/step（step 内 10%）。tile policy 已按
  [08](08-kernel-module.md) §10 落地；改后的 batch-tier readout 为
  2.31/2.73/3.50 req/s，与 2.31/2.72/3.35–3.47 同一噪声带（增益在 step 内部，
  被 weight 读取淹没；旧 trace 是 nsys 下的读数，也不与该 readout 直接比）。
- 其余：`rms_norm_q8` 62 ms（1.9%）、serial `attention_kernel` 72 ms（2.2%，
  B=1 路径）、`kv_append` 0.8 ms（576 次，scatter 已不是成本项）、embedding
  0.2 ms。

### Phase 2 — prefill 与 KV

**prefill linear 的 tile 上限（2026-11-08）**：Q4_0 gate shape `17408×5120` 在
T=8..128 的 per-call 时间与有效带宽见 `test_cuda_linear` 的 `check_batch_scaling`
输出；kernel 按 8-token tile 重读 weight，限制在 tile 效率而非 weight 复用
（microbenchmark 的 weight 落在 L2 内，不能读成 HBM 利用率）。tile 上限与
MMQ decision gate 见 [08](08-kernel-module.md) §11。

- Prefill 走 tensor-core/MMQ 路径（sm_89/sm_120 上 FP8/FP4 优先于 dp4a），
  与 decode 分离；chunked prefill 消除 head-of-line blocking。int8 `mma.sync`
  形态在本 target 上已按 [08](08-kernel-module.md) §11 deferred；sm_89/sm_120
  的 tensor-core 路线要在各自硬件上重跑同一 gate。
- **这是一个 hypothesis，不是已证实的目标**：repo 已实测否决 shared-memory block
  GEMM、Q5_K row reuse 等路径；tensor-core/MMQ + activation quant 需要先做
  prototype，再承诺绝对 t/s。
- Prefix cache 接进默认调度（含 prefix extension 与 GDN state）。
- KV 精度：f16 缓存已实测否决（[08](08-kernel-module.md) §10 的死路 (h)；容量收益
  要等 half2 per-key 路径之后再评估），q8 同理需先证明 bandwidth-bound。长上下文的
  split 档位已按台架重定（4/8/16/32/64，阈值见 08 §10）。
- Exit criteria：prefill 达到 repo matched 的 llama.cpp Q4 同级（先以 1K/4K/32K 的
  4.0×/5.3×/8.9× 缺口收敛为目标）；32K decode ≥2×（当前 13.48）；24 GB 上至少
  4 个 8K session 或 2 个 32K session（以 block allocator/arena 实测为准）。

### Phase 3 — decode kernel roofline + Tier A 收尾

**burst 窗口的 launch-gap 审计（2026-11-08，`var/perf/batch-tier-20261108.nsys-rep`
的 c=8 段）**：24 个 B=8 step、0.99 s wall；kernel+memcpy 的 union busy 913 ms
（92.2%），idle 76.8 ms（7.8%）。idle 由两部分组成：(a) 25,234 个 kernel 间隙合计
40.9 ms（median 1.4 µs、p90 2.05 µs，约 1.7 ms/step）；(b) 23 个 >1 ms 的空档，
median 1.56 ms，恰好每 step 一个——step 边界的 sync/logits download/sampling，
合计 35.9 ms。结论：**CUDA graph 这类 launch/fusion 最多回收 ~4% 的 decode wall**
（(a) 部分），已在 Phase 3 的 <10–15% exit bar 之内；剩下的 (b) 是 host 侧 step
记账，单独处理。CUPTI 开销会略微放大 kernel 间隙；审计用的是 attention prefetch /
GDN cache 之前的 trace，kernel 数不变、间隙可能略高估。下一步的 host 侧目标是
这个 step gap：host greedy scan 实测 **204 µs/row**（`test_sampler`，248320 vocab），
B=8 一步的 sampling 约 1.6 ms，再加 7.9 MB 的 logits D2H——**device-side argmax 已
落地**（[08](08-kernel-module.md) §10 的 `argmax_rows`；batch decode 与
single-pending 的 greedy tail 只回传 token ids，非 greedy 仍回传 logits；库级
`Session::step()`/`run_once` 仍走 host logits，是 follow-up）。`argmax_rows` 每行拆
16 个 block（kernel 台架见 08 §10）。readout 从上一组
2.46–2.49/2.85–2.89/3.56–3.76 到 **2.49–2.54/2.92–2.96/3.85–3.88 req/s**、
decode **67.5–68.7 t/s**（多次 run 的范围；c=8 的 +2.4%…+8.2% 与每 step 去掉 ~1.4 ms
的 host scan 与 7.9 MB D2H 一致，decode 与 c=8 增量都在自报的 ±4% 带内；paired A/B
仍欠）。

- `linear_q4_dp4a` 的 occupancy/指令路径、attention/GDN kernel、CUDA graph + PDL +
  per-layer/epilogue fusion 一起推进。
- Exit criteria：27B 短 ctx decode ≥70% roofline（约 75–80 tok/s），剩余
  launch/tail 成本 <10–15%；若仍 >20–30%，才进入 Phase 5。

### Phase 4 — spec decode（gate 后）

- 先修 MTP 的 verify/replay 到 acceptance ≥84% 的 break-even 以上；再评估
  DFlash/EAGLE 轻量 draft 在 24–32 GB 的可行性。
- Exit criteria：B1 ≥1.5× 且端到端不亏，B8–16 仍 ≥1.1×；达不到就永久关闭。

### Phase 5 — 可选 Tier B：region megakernel

- 只对 top 1–3 hot model、decode-only、0–4 个 region、batch buckets 1/2/4/8，
  支持 paged KV/prefix cache，prefill 保持独立路径。
- 优先 1–4B（ROI 最高），27B 最后；先复现第三方 81-kernel PDL 的 97.4% 对照。
- **产品形态决定它是不是主线**：如果 sweet spot 是 1B–8B、2–4 session、batch≤4，
  region MK 可以升为 decode 主线，而不是永远 Tier B；如果主打 27B dense + 4–8
  session，它只是 +10–20% 的 last mile。
- 必须带 parity suite、逐 bucket 数值校验、永久 Tier A fallback；未覆盖
  arch/batch/seq bucket 时自动降级。
- 五个 precondition 同时成立才做：(a) Tier A + batched forward/paged KV 已上线且
  27B decode 达约 70–78% roofline；(b) per-token gap+straggler 与 weight memory time
  同量级（≤2–3×）；(c) 1–3 个 hot model 架构稳定 6–12 个月；(d) target batch ≤4
  （最多 8）；(e) codegen + parity + fallback 的维护预算。

### Phase 6 — 平台

- NVIDIA 走 CUDA；Apple 只做 conventional MLX/Metal（layer-wise fusion + ICB replay，
  不做 whole-model）；AMD/ROCm 更晚，只做 HIP/Vulkan fallback 与 Strix Halo 容量 tier。
- MoE/active-parameter 路径是 30B 级 quality-per-token 的后续结构性杠杆，排在
  dense serving core 稳定之后。

## Tradeoffs

- **Q5_K decode 的 int8 activation 量化**：`ssm_out`（48 层）的 decode 从 f32
  lane 改为 dp4a（activation per-32-block int8）。收益是 B=8 快 2.5×、decode 与
  prefill 单一数值路径；代价是 decode logits 与旧 f32 路径有量化误差（CPU
  tolerance 仍过，batch-vs-single 仍 bitwise）。这是既有「int8 dp4a 主路径、
  tolerance parity」决策的延伸，不是新的精度契约。

- **先 batching 后 fusion**：batching 的 aggregate 收益（2–8×）远大于 27B 上
  megakernel 的 1.1–1.2×；代价是 scheduler/KV 的工程量，但它是所有 batch-aware
  decode kernel 的前置条件。
- **Tier A 永远可用**：CUDA graph + fused kernels + 全模型 fallback 可调试、可覆盖
  全部模型；代价是错过 hot model 的最后 10–30%。Tier B 只在 gate 后作为加速器。
- **NVIDIA 先打**：RTX 4090/5090 desktop 是 CUDA、带宽和容量的最优点；Apple 是
  capacity tier，AMD 更晚。代价是暂时放弃一部分个人电脑市场。
- **codegen 而非手写 monolith**：只有 per-model 生成 + fallback 才能覆盖模型矩阵；
  代价是编译/验证基础设施。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| whole-model megakernel 作为 27B dense + 多 session 的主线 | 27B dense + 多 session 只剩约 1.1×；锁 batch=1 的 shape；模型 churn 维护成本高。若产品 sweet spot 是 1B–8B + 2–4 session，MK 可以升为 decode 主线，见 Phase 5 |
| 手写 per-model megakernel | 约 1,200 行/0.6B 模型，换模型/量化/arch 数天到数周，不可持续 |
| 先做 MK 再补 batching | 会把 batch=1 的 shape 锁进架构；Cohere 的 decode MK 也是建在 continuous batching/paged KV 之上 |
| CUDA-only 作为唯一产品路径 | Apple/AMD 是个人电脑的重要容量 tier；whole-model MK 在 Metal 上无 grid barrier，通用原型反而更慢 |
| 用 naively-configured vLLM 当唯一 baseline | 会高估 MK 收益、低估 instinct 的 prefill 4–9× 缺口；baseline 必须逐条标 llama.cpp/vLLM |
| 单卡上做 PD 物理分离 | 单卡没有独立 prefill/decode 资源；用 chunked prefill + priority 代替 |
| 把 MTP K=1 修复当成 1.5–2.5× 的 spec decode 杠杆 | MTP K=1 的 break-even acceptance >84%，修复后最多约 1.1–1.2×；1.5–2.5× 属于 EAGLE/DFlash 的量级 |

## Deferred alternatives

下面这些不是否决项，而是在 Phase 1–3 之后再评估的结构性杠杆；当前不排进主线：

- **CPU offload / weight streaming / MoE expert offload**：个人机 64–128 GB RAM +
  PCIe 4.0 x16 可承载超过 VRAM 的 30B–70B dense 或 30B-A3B 冷 expert；这是容量杠杆，
  不是速度 ceiling。llama.cpp mmap 是先例。
- **2×GPU TP/PP**：个人工作站真实 tier；consumer 无 NVLink，但 2-way TP/PP 仍可扩
  容量/吞吐；2-GPU PD（一卡 prefill、一卡 decode）也属于这一档。
- **单卡 SM partitioning / dual-stream prefill-decode overlap**：单卡不能物理 PD，
  但可以预留 SM 给 decode、其余跑 prefill，或双 stream 重叠，比只做 chunked prefill
  更保护 ITL。
- **KV eviction/compression beyond quantization**：H2O/SnapKV/StreamingLLM、sparse
  attention、KV offload；24–32 GB 长上下文的容量墙可能先于 compute 到来。
- **Distillation / 更小模型 + RAG**：4B/8B + 更好的 data/RAG 可能比 27B at 13 t/s
  更好的产品；最大的 ceiling 可能是模型选择而不是 engine。
- **Model architecture choice**：hybrid GDN/full attention 比例、MoE active params；
  这是 product lever，不是 engine optimization。
- **Batch-aware decode GEMM/tensor-core path**：已并入 Phase 1，但它是 batching 能否
  兑现的前提，不是可选项。

## OPEN

- 产品主战场是哪一档：1B–8B / 1–4 session（MK ROI 上升，甚至可做 decode 主线），
  还是 27B dense / 4–8 session（MK 只是 +10–20% 的 last mile）？这个产品定义会翻转
  Tier B 的优先级。
- 目标硬件 reference：RTX 5090 32 GB、4090 24 GB，还是 Apple Silicon 容量 tier？
  当前默认按 4090/5090 desktop 设计，24 GB 的 KV 容量墙需要单独定义 SLO。
- KV 精度：f16 已按现 kernel 否决（08 §10 死路 (h)），q8 以及 half2 per-key 改造后
  的 f16 重测待定；产品 SLO 是「24 GB 上 4 个 8K session」还是「2 个 32K session」？
  不同选择把容量与长上下文优先级拉开 2–4×。
- hot model 架构稳定期能否有 6–12 个月？是否只对 1–4B 的稳定 dense 模型做 Tier B？
- CUDA graph 的固定地址与 paged KV 动态分配、variable batch 如何共存；graph 的
  bucket 策略与数量上限。
- Tier B 用哪条 codegen 路线（croqtile、MPK-style compiler、Triton/CuTe DSL），
  以及每模型/每 quant 的 parity suite 成本。
- Apple Silicon / AMD 在 v1 是否只做 conventional fallback、不做性能承诺。
- MTP/DFlash 在真实 coding/agent workload 的 acceptance rate，以及 24–32 GB 能否
  同时放下 target、draft 与 KV。
- batch path 的 per-request `decode_ns` 当前是 group wall time 的上界；readout 的
  aggregate 必须用 burst/executor wall，不能 sum per-request `predicted_ms`。
  group stats 从 executor 边界出口后，再冻结 batch readout 的计时口径。
- decode split ladder（2026-11-21）：64-split rung 从 4096 keys 起（原 8192），
  部署的 4K decode（4097-4112 keys）从 32 换到 64；tuning decode 68.057 →
  69.058 t/s（+1.47%），prefill 不变（1591.47）。单请求 4K 格据此刷新，b8 的
  ~3% 代价记录在 08 §10。

