# H800 prefill bottleneck report（Phase 1）

状态：draft，2026-11-17。对应计划 [`2026-11-17-h800-prefill.md`](2026-11-17-h800-prefill.md) 的第一阶段。
本文只记录测量与推导，不改 kernel；原始产物在 `var/perf/plan-*`（gitignored）。

## 环境与方法

- 硬件：H800 PCIe 80 GB，GPU 1；软件：CUDA 13.0，CMake 3.22.1，HEAD `761c4dd`（engine 代码同
  `750b123`）。
- 模型：Qwen3.8-27B Q4_0（16 GiB GGUF）。
- 固定：`--backend cuda`、`--prefill-chunk 128`、prompt cache off、cold process。
- 当前 standard tier readout（run `20261117T071339Z-761c4ddf8a34-d159dc`）：

| ctx | prefill (t/s) | decode (t/s) | peak VRAM |
|---:|---:|---:|---:|
| 128 | 524.0 | 72.10 | 16.07 GiB |
| 1K | 501.6 | 70.26 | 16.30 GiB |
| 4K | 471.9 | 67.72 | 17.05 GiB |
| 32K | 332.6 | 54.52 | 24.05 GiB |

- 该 run 的 `code.dirty=true` 仅因 `docs/plans/` 未跟踪；engine 源码在 `750b123`，build stamp 为
  `761c4dd dirty=false`。后续 A/B 前需要先把计划文件入库或移出 tree。

### profile 命令

Prefill-only（`--logits-out`，完整 prompt、无 decode）：

```bash
TMPDIR=$PWD/var/perf CUDA_VISIBLE_DEVICES=1 nsys profile -f true \
  -o var/perf/plan-prefill-<N> -t cuda \
  build-cuda-release/inference/instinct-cli --backend cuda \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --tokens-file var/perf/prompt-<N>.bin --logits-out var/perf/plan-logits-<N>.bin
nsys stats --force-export=true --report cuda_gpu_kern_sum --report cuda_api_sum \
  var/perf/plan-prefill-<N>.nsys-rep
```

Prefill+decode（`--benchmark 16`，用于 decode 分段）：

```bash
TMPDIR=$PWD/var/perf CUDA_VISIBLE_DEVICES=1 nsys profile -f true \
  -o var/perf/plan-bench-<N> -t cuda \
  build-cuda-release/inference/instinct-cli --backend cuda \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --tokens-file var/perf/prompt-<N>.bin --benchmark 16 \
  --benchmark-json var/perf/plan-bench-<N>.json
```

## Prefill 的 kernel 占比

`cuda_gpu_kern_sum`，按 kernel family 合并（% 为占 prefill GPU kernel 总时间）：

| kernel | 1K | 4K | 32K |
|---|---:|---:|---:|
| `linear_q4_dp4a_kernel<Q4_0Block,8,4>` | **78.8%** | **75.0%** | **52.0%** |
| `linear_q5k_dp4a_kernel<8>` | 10.7% | 10.2% | 7.0% |
| `attention_kernel<8,2>` | 1.9% | 6.7% | **35.3%** |
| `linear_q4_dp4a_kernel<Q4_1Block,8,4>` | 3.8% | 3.6% | 2.5% |
| `gdn_scan_kernel` | 2.3% | 2.2% | 1.5% |
| `linear_q4_dp4a_pair_kernel<8,4>` | 0.7% | 0.6% | 0.4% |
| `linear_row_split_pair_kernel<F32Tile>` | 0.6% | 0.5% | 0.4% |
| norms/quantize/conv1d/rope/embedding | ~1.2% | ~1.2% | ~0.9% |
| **kernel 总时间** | 2.065 s | 8.723 s | 97.07 s |
| **prefill wall（benchmark）** | 2.041 s | 8.680 s | 98.52 s |

结论：

- 1K/4K 的基础差距在 **Q4_0 linear**：占 75–79%；Q5_K + Q4_1 再占 14% 左右。
- 32K 多出来的成本是 **attention**：从 1.9%/6.7% 升到 35.3%；Q4_0 linear 的占比降到 52%。
- GDN scan、conv1d、norms 在三个 context 都 <4%，不是 prefill 的主要瓶颈。
- kernel 总时间与 wall 的差在 0.02–1.5 s（1K/4K 为 profiler 噪声；32K 的 wall 包含 chunk
  之间的 host sync），说明 prefill 基本是 GPU-bound，不是 launch-bound。

## ncu：Q4_0 linear 的形态

`ncu --set detailed -k regex:linear_q4_dp4a_kernel --launch-count 8`（1K prompt，
`--benchmark 1`；artifact `var/perf/ncu-q4-linear.ncu-rep`）。主要 shape：

| grid (blocks×256) | duration | SM throughput | DRAM | L1/TEX | regs | occupancy |
|---|---:|---:|---:|---:|---:|---:|
| 544×16（17408×5120） | 1.15 ms | 73.3% | 34.1% | 54.5% | 128 | 24.1% |
| 320×16 | 669 us | 74.1% | 5.5% | 55.2% | 128 | 24.2% |
| 192×16 | 406 us | 73.2% | 2.4% | 54.5% | 128 | 24.2% |
| 160×16（Q4_1） | 1.54 ms | 56.5% | 20.2% | 29.5% | 128 | 24.5% |

- `Issue Slots Busy` 73–74%，最高 pipeline 是 ALU（54%）；register limit 为 2 blocks/SM，
  theoretical occupancy 25%，achieved 24%。
- 除 17408×5120 的 34% DRAM 外，多数 shape 的 DRAM 只有 2–5%，说明 kernel 是
  **instruction/issue-bound**，不是 HBM-bound；这与 `08 §10/§11` 的既有结论一致。
- 现有 dp4a tile 已经是 128 regs / 2 blocks/SM 的上限；继续加复用/展开的 register 预算已经用尽。

## ncu：32K attention 的形态

`ncu --set detailed -k regex:attention_kernel --launch-skip 4000 --launch-count 2`
（32K prompt；artifact `var/perf/ncu-attention-32k-large.ncu-rep`）：

- grid `(384,1,1)x(128,1,1)`（每个 128-token chunk 一次 launch），96 regs/thread；
  Duration ~24 ms（ncu replay 放大；nsys 平均 8.4 ms，只看相对指标）。
- SM throughput 46.1%，Memory 42.8%，DRAM **0.6%**，L1/TEX 44.6%，achieved occupancy 20.9%，
  Waves Per SM **0.67**。
- 关键：每 chunk 的 attention 只有 384 blocks，0.67 waves，H800 的 132 SM 填不满；
  prefill attention 是 **grid/occupancy-limited**，不是 DRAM-bound。这与 32K 上 35.3% 的
  占比、以及 llama.cpp f16 FA 只有 11.9% 的对比一致：现有 attention 的并行度不足。

## Amdahl 估算

按当前 prefill kernel 占比，若 Q4_0 linear 的完整调用（含 staging、epilogue）达到 N×：

| N× | 1K prefill | 4K prefill | 32K prefill |
|---:|---:|---:|---:|
| 1.5× | 1.357×（+35.7%） | 1.333×（+33.3%） | 1.209×（+20.9%） |
| 2.0× | 1.650×（+65.0%） | 1.600×（+60.0%） | 1.351×（+35.1%） |

即计划里的 1.5× microbenchmark 门槛如果兑现，1K/4K 的 prefill 就有 ~1/3 的整模型收益；
32K 的 attention 份额更大，Q4_0 的收益会被摊薄。

## Decode 与 host gap

`--benchmark 16` 的 JSON（prefill_s / decode_s）与 prefill-only kernel sum 对比：

| ctx | prefill wall | 16-step decode wall | decode t/s | prefill-only kernels | bench kernels |
|---:|---:|---:|---:|---:|---:|
| 1K | 2.081 s | 0.2314 s | 69.14 | 2.065 s | 2.253 s |
| 4K | 8.750 s | 0.2387 s | 67.04 | 8.723 s | 8.881 s |
| 32K | 97.621 s | 0.2954 s | 54.16 | 97.066 s | 97.430 s |

- Decode 只占 prefill+decode 总时间的 ~10%/3%/<1%（1K/4K/32K）；decode rate 已是 llama.cpp
  的 96%/94%/81%（1K/4K/32K），不是本轮目标。
- `--benchmark` 的 prefill 与 prefill-only 的 kernel 总时间差在 0.16–0.36 s（16 步 decode；
  32K 的差值含 profiler 噪声），与 decode wall 的 0.23–0.30 s 同量级；剩余为每步
  logits/argmax、sampling 与 launch gap。
- `cudaLaunchKernel` 总时间 1K 38 ms / 4K 116 ms，远小于 kernel 时间；prefill 不是
  launch-bound。

## llama.cpp 对照

- pinned `fa3645fe`，standard CUDA 配置（f16 KV、FA on、`-b/-ub 128`）；同长度 prompt 的
  prefill 读数为 1973.2/1892.6/1855.8/1709.4 t/s（doc 19）。
- 源码路径（`third_party/llama.cpp/ggml/src/ggml-cuda/`）：quantized matmul 走
  `ggml_cuda_should_use_mmq` → `ggml_cuda_mul_mat_q`（`mmq.cu` / `mmq-config-ampere`，
  int8 `mma.sync` + shared-memory staging）；attention 走 `ggml_cuda_flash_attn_ext`
  （`fattn-mma-f16`，f16 `mma.sync`）。
- 本机重建 pinned source（`llama_cpp.ref` = `fa3645fe`）的 prefill 读数：1K 1897.7、
  4K 1777.8、32K 1676.7 t/s（doc 19 记录 1892.6 / 1855.8 / 1709.4；build/run 差异在 ~4% 内）。
- nsys kernel 占比（1K / 4K / 32K）：`mul_mat_q<Q4_0>` 59.3% / 58.8% / 52.7% +
  `mul_mat_q_stream_k_fixup` 8.2% / 8.2% / 7.4%；`mul_mat_q<type13>` 6.4% / 6.3% /
  5.7%；`gated_delta_net_cuda` 6.3% / 6.2% / 5.6%；`quantize_mmq_q8_1` 2.1% / 2.1% /
  1.9%；`flash_attn_ext_f16` 0.9% / 1.8% / **11.9%**（32K 的 prefill 读数 1676.7 t/s）。
- 关键含义：llama.cpp 的 prefill 在 pinned 源码里不是 wgmma；它用成熟的 int8 MMQ +
  f16 FA 拿到约 4×。引擎当前是 CUDA-core dp4a，instruction-bound；两边都是 linear 主导，
  但 llama.cpp 的 Q4_0 走 tensor-core MMQ。
- 32K 的差异更明显：引擎 attention 占 35.3%，llama.cpp 的 f16 FA 只占 11.9%；引擎的
  attention 既不是 tensor-core 路径，也没有 llama.cpp 的 f16 FA 布局。
- Phase 2 的 wgmma 是潜在多倍路径，但“追上 llama.cpp”未必需要 wgmma；MMQ 式
  `mma.sync` 的 staging 做对也可能是更便宜的路线——这需要在 Phase 2 原型里和 wgmma
  一起对比。

## 对 Phase 2 的含义

- Q4_0 linear 是 1K/4K 的首要目标；计划中的 wgmma 原型对应 `08 §11` 里“唯一能上数倍”的
  sm_90a 路径，但当前 build 是 `CMAKE_CUDA_ARCHITECTURES=90`；wgmma 需要 90a，Phase 2 必须
  先解决独立编译 target，且保留 dp4a fallback。
- 1.5× 的 microbenchmark 门槛在 Amdahl 上是有意义的：1K/4K 的整模型 prefill 收益约 1/3。
- **llama.cpp 的反例证据**：pinned 源码的 Q4_0 prefill 走 int8 MMQ（`mma.sync`）+ f16 FA，
  不是 wgmma，却把 Q4_0 matmul 部分做到 1K 0.198s（引擎 1.628s，约 8.2× kernel 差）。
  `08 §11` 的旧 `mma.sync` 原型失败在 staging/scale round-trip，而不是 `mma.sync` 本身；
  Phase 2 应把“按 MMQ 思路重做 `mma.sync`”与 wgmma 一起列为候选，再决定是否只投 wgmma。
- 32K 的额外差距应按计划在后续 attention 候选里处理，不塞进 Q4_0 linear 原型；引擎
  attention 35.3% vs llama f16 FA 11.9%，且当前每 chunk 只有 384 blocks / 0.67 waves，
  是 grid/occupancy-limited。后续 attention 候选应先解决每 chunk 的 query-row/grid 利用率，
  再考虑 f16 FA 式布局。
- 当前 baseline run 的 `dirty=true` 只来自未跟踪的 `docs/plans/`；Phase 2 的 A/B 前需要
  提交计划文件或移出 tree，确保 build stamp 与 gate 的 clean 条件成立。
