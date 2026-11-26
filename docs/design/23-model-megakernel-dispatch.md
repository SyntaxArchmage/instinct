# 23 — Qwen27B model-level Mega kernel 实验分支

状态：analysis。基线 `a9390b1`，branch `research/model-megakernel`。
本轮把完整 decode 接入模型 dispatch；这是 [20](20-serving-ceiling.md) 之外的 opt-in
实验路径，不修改其 production 优先级决定。前一轮 lifetime 调研保存在独立的
`research/megakernel-lifetimes` worktree，本文件记录本轮实际模型实现。

## 实际完成的能力

检查基线时，Instinct 已有 op/region fusion 和部分 activation buffer reuse，但没有
whole-model persistent decode。模型层在 host 上逐层调用 kernels，kernel plan 选择
单个 op 的实现。

现在新增了一个原生实现：**同一份 GGUF 权重、同一套 KV/GDN state，一个 cooperative
kernel launch 执行完整的主模型 decode forward**。没有引入 Hazy/Cohere/zoo dependency，
也没有把 CUDA graph、parent kernel 启动 child kernels 或外部 benchmark 当成该能力。

这条分支覆盖 embedding → 全部 64 个主 layers（48 GDN、16 attention，各自含 MLP）→
final norm → lm_head；greedy batch 接口还把 argmax 放入同一次 launch。logits 路径有
1,171 条 instructions，argmax 路径多一条。真实权重已验证 B1/2/4/8/16/32/64。

“一个 kernel”指一个 decode forward，不是整个 request 的 prefill 与所有生成 tokens
都在一个无限循环中。prefill 保留原路径；每个新 token 的 plan/state pointers 由 host 更新。
Weights、KV/recurrent state 和 op 间 activations 仍在 global memory，并没有全部驻留 shared。

## 代码边界与 dispatch

| 位置 | 职责 |
|---|---|
| `inference/src/kernel/cuda/megakernel.{h,cu}` | model-agnostic task ISA、CTA-local operators、cooperative executor |
| `inference/models/qwen3.8-27b/cuda/megakernel.cu` | 绑定已有 weights/state/workspaces，生成 64-layer decode plan |
| `cuda/model.{h,cu}`、`cuda/batch/batch.{h,cu}` | 单序列与 batch decode dispatch、caller-owned scratch |
| `inference/tests/unit/test_cuda_megakernel.cpp` | 独立 CPU primitive oracle、真实模型 logits/state/batch/argmax 检查 |
| `benchmark/harness/model_megakernel.py` | subprocess 调测试 binary，记录 provenance、初始时延与 HTTP smoke |

`DeviceModel::load` 读取 `INSTINCT_CUDA_DECODE_DISPATCH`：

| 值 | 行为 |
|---|---|
| 未设置 / `conventional` | 原 decode 路径 |
| `megakernel` | persistent executor，各 operator family 使用分开的 shared scratch 区间 |
| `megakernel-reuse` | 同一个 executor、同一 plan、同一数学计算，非重叠 phases 复用 arena |

测试也可通过 `set_decode_dispatch()` 在同一个 model/weight allocation 上选择分支。
`decode()`、`decode_batch()`、`decode_batch_argmax()` 均有实际接线，CLI/server 继承环境变量
即可使用。未知值会报错；候选不支持的 geometry 会明确拒绝，不静默回退并伪装成单次 launch。

实现沿用 Instinct 的 quant unit decoders、activation/epilogue helpers、GGUF packed weights、
state allocator 与模型 composition。**没有直接复用全部优化后的 CUDA kernel bodies**：
初稿的 linear 使用通用 warp dot，并在最多四个 batch rows 间共享 weight load。
Q4_0/Q4_1/Q5_K 仍先按当前规则做 per-32 activation q8 rounding，再以 f32 表示舍入后的值；
dot/reduction 的运算顺序与原 dp4a 路径不同，所以相对 conventional 使用既有 tolerance，
不声称 bitwise。Separate/reuse 两者数学与 ISA 相同，必须 bitwise。

## Persistent executor 与 resource reuse

每个 CTA 是一个 worker，同一条 instruction 的 tiles 通过静态 stride 分给 resident CTAs。
所有 tiles 完成后使用 `cooperative_groups::grid_group::sync()`，再执行下一条 instruction。
launch 的 CTA 数取 CUDA occupancy API 给出的 resident capacity × SM 数，避免等待者
占满 GPU、阻止尚未 resident 的 barrier 参与者前进。

这是保守的完整模型初稿：不同 instructions 暂不 overlap，每个 instruction 都有 grid barrier。
CTA 可以执行前后不同 op 的 tile，前一个 tile 的 scratch 在所有访问完成后复用；中间结果
仍写 global memory，下一个 op 可以采用另一种 tile ownership。这没有实现 producer/consumer
activation 的全程片上保留。

当前 shared scratch 有三个非重叠使用的区域：

- Norm/argmax scratch：512 bytes。
- GDN 两轮 cross-warp reduction：1,024 bytes。
- Attention 的 K/V tile、softmax scores 和 scalars：16,512 bytes；K tile 与 V tile
  内部也按完成 barrier 复用。

因此 independent arena 为 `18,048 bytes`，reuse arena 为 `16,512 bytes`，降低约 8.5%。
它们是**dynamic arena bytes**，不是任意工具中所有 shared accounting 字段的总和。
本机 Nsight trace 报 static shared 0、dynamic shared 16,512；occupancy API 按实际 kernel
资源计算 residency。

Reuse 的安全边界是同步完成，不是 C++ scope 结束。每个 task 后有 CTA barrier，每个
instruction 后有 grid barrier。初稿只有同步访问；C3 的 Q4 staging 新增 `cp.async`，
必须先执行 `wait_group<0>` 与 warp barrier，排空全部 outstanding copies，才能进入
下一 task 或复用 Norm/GDN/Attention 的 bytes。CTA/grid barrier 本身不能替代 async drain。

## 正确性与集成验证

硬件：单 H800 PCIe 80 GB、114 SMs、GPU 0，CUDA 13.0。权重：
`Qwen3.8-27B-Q4_0.gguf`，SHA256
`ede16c7b36e578ca87a8c70e011e4b4633a32c831c0ce76d0f474582384e671d`。

已完成：

- 独立 CPU oracle：RMS norm + 非方阵 linear，B3、37 个输出 rows，覆盖 batch/output tails。
- 真实模型：三个 raw-token prompt histories，长度 9/10/11；B1/2/4/8/16/32/64，连续
  三个 teacher-forced decode steps，检查所有 logits 与 state cursor。相对 conventional
  参考采用原模型测试的 `atol=0.3, rtol=0.2`；最大 absolute 差约 0.10038，所有测试 rows
  的 top-1 相同。
- 每个 batch/step，separate/reuse 的全部 logits 逐位一致；随后再验证融合 argmax 与
  candidate logits 的 host argmax 相同。
- `memcheck`、`synccheck`、`racecheck` 对真实模型的 persistent kernel 检查通过；
  B1、一个 teacher-forced step及后续 argmax 对照，零 errors / hazards。
- HTTP `/generate`：conventional、megakernel、megakernel-reuse 三种 dispatch，
  concurrency 1/4，每条请求生成 8 tokens；本次 prompt 的输出全部一致。
- 独立 Nsight trace：CLI，prompt128、4 decode forwards，观察到恰好 4 次
  `persistent_decode`；第一次 persistent launch 之后没有其他 GPU kernels。这验证了
  单次 launch 的覆盖，而不只依赖代码中的 counter。

这些不是完整 quality evaluation：prompt 数少、生成短，未覆盖真实 agent workload、
深 KV、所有量化组合或 speculative decode。支持 B64 也不等于 B64 满足 serving SLO。

## 初始性能：具备完整能力，尚未产生加速

同一个 build、同一份 weights，固定 GPU batch 的 decode API wall time；包含 plan 构造、
uploads、同步和 logits download。每档连续测三步，下面取去掉首次 buffer allocation
之后两步的中位数。它是 bring-up diagnostic，不是稳定性能 gate 或纯 GPU kernel 时间。

| Batch | Conventional ms | Mega kernel ms | Mega kernel + reuse ms |
|---:|---:|---:|---:|
| 1 | 12.432 | 99.127 | 99.168 |
| 2 | 16.240 | 116.035 | 116.069 |
| 4 | 25.089 | 198.336 | 197.714 |
| 8 | 25.078 | 366.529 | 366.332 |
| 16 | 44.988 | 689.722 | 688.811 |
| 32 | 未测，原 group kernels 的 cap 为16 | 1359.553 | 1361.221 |
| 64 | 同上 | 2677.728 | 2680.444 |

**当前初稿显著慢于原路径，不能作为 production 加速器。** 原来的高效 dp4a/GEMM tile
没有被完整保留，且每条 instruction 的全 grid barrier 带来开销。需进一步 profile 才能
量化各项损失，不能把差距全部归因于某一个因素。

资源读数为 160 registers/thread、128 threads/CTA、3 resident CTA/SM，两种 arena 策略
相同，launch grid 都是 342 CTAs。Shared footprint 下降没有跨过 residency 阈值；当前
register reservation 已经足以把 CTA 数限制在 3。因此没有测到明显 reuse 加速。

**B32/B64 的能力来自新增 executor 的任务划分与动态 state 表，不是已证明由 shared reuse
解锁。** 两个 candidate 都能运行相同 batch。这里已经具备进一步修改/消融的真实模型分支，
但还没有证明“reuse 可以显著扩大高效 batch 区间”。

原始 artifacts 在 `benchmark/results/model-megakernel/`，可入库摘要与复现入口见
[benchmark/model-megakernel](../../benchmark/model-megakernel/README.md)。

## 性能归因与外部实现差异

在初始结果之后，对未修改的 test binary 补做 Nsight Compute，并从同一 executor 生成
一个仅增加 phase timestamps 的诊断副本。生产源码与原 build 未修改。副本在 CTA 0 的
thread 0 用 `%globaltimer` 记录每次 grid barrier 之后的时间，仍为 160 registers/thread、
342 CTAs；B1/2/4/8/16 的三步 logits/argmax 检查通过。每档取 reuse 分支去掉首步后的
两步中位数，结果如下：

| Batch | Device phase intervals 合计 ms | Linear phases ms | Linear 占比 | Norm phases ms |
|---:|---:|---:|---:|---:|
| 1 | 98.959 | 91.498 | 92.46% | 5.506 |
| 2 | 113.579 | 106.085 | 93.40% | 5.225 |
| 4 | 198.855 | 191.141 | 96.12% | 5.050 |
| 8 | 368.177 | 359.657 | 97.69% | 5.008 |
| 16 | 693.686 | 683.037 | 98.46% | 4.759 |

这是 **phase elapsed time，包含本阶段工作、load imbalance 与结尾同步等待**，不是独立
operator microbenchmark，也没有把 barrier 本身的成本隔离出来。1,171 条 instructions
包括 497 linear、257 norm、256 quantize；B1 的 Q4_0 linear phases 合计 79.236 ms。
GPU 内部耗时已接近原 wall time，所以不能把约 8 倍的 B1 退化主要归因于 host plan upload。

对原始 binary 的 B1 separate kernel，Nsight Compute 的两次 targeted run 分别提供
resource/memory 与 scheduler/stall counters；使用 `--clock-control none --cache-control none`：

| Metric | 观测 |
|---|---:|
| Kernel duration | 99.23 / 99.02 ms |
| DRAM throughput | 155.56 GB/s，约 peak 的 7.6% |
| Achieved occupancy | 18.75%，12 active warps/SM |
| Residency limit | registers 允许 3 CTA/SM，shared 允许 7 CTA/SM |
| Scheduler 无 eligible warp 的 cycles | 74.71% |
| L1TEX long-scoreboard 等待 | 平均 instruction issue interval 的约 57.1% |
| Local memory spilling requests | 0 |

不同 metrics 来自 profiler replay，GPU frequency 未锁定；这些用于判断瓶颈，不是另一组
serving benchmark。57.1% 不是整个 kernel wall time 的可直接消除比例，profiler 的 speedup
建议也不是实测加速。`Driver Shared Memory Per Block` 为 1,024 bytes，独立于用户的
dynamic arena；static shared 为 0。

### 原因排序

1. **Linear 的实现退化是首要优化对象。** 当前 `linear()` 按 element 解量化为 f32，
   再做普通 dot；Q4 activations 虽然保留 q8 rounding，却存回 f32，未使用现有 packed-int8
   `dp4a_tile`。原实现有 packed loads、多个 quant blocks 的并行处理、row/token tiling
   与部分 gate/up fusion。这些效率并不会因为单次 launch 自动保留。
2. **Register reservation 与 memory-latency hiding 不匹配。** 全部 phases 共用
   160-register budget，只剩 12 warps/SM；原 B1 Q4 kernels 的资源读数约 38–46 registers。
   counters 显示大量周期无 ready warp，HBM 也远未饱和。当前没有测到 spill traffic，不能
   把 register pressure 简化为“发生大量 spills”。高 budget 的具体来源仍需函数级消融。
3. **Batch tiling 停留在最多四个 rows。** B16 分四组、B64 分十六组读取/解码相同矩阵，
   cache 可能承接部分读取，因此这是逻辑 weight passes，不等于逐次完整 HBM traffic。
   batch 增大主要增加同类 tasks，没有切换到高效 GEMM；与 B4 之后接近线性的耗时一致。
4. **调度仍存在 1,171 个全 grid boundaries。** B1 的普通 hidden norm 只有一个 CTA
   做事，其余等待；各 instruction 之间没有 overlap，activations 仍经 global memory。
   这是实际缺陷，但本次 timestamps 未隔离 barrier intrinsic cost，不能声称它独自造成
   8–15 倍退化。
5. **Shared reuse 没有碰到以上主要限制。** 两种分支都已在 layers 之间反复使用 scratch；
   此消融只把三类 operator scratch 从 sum 改为 max，不是把 64 份 layer storage 合成一份。
   更关键的是通用 linear 本身不使用 shared scratch；18,048→16,512 bytes 没有改变
   160-register reservation。它不构成对“全面 resource reuse”的充分检验。

### 与已下载外部源码的对照

| 实现 | 计算与调度 | Resource reuse 与当前初稿的差异 |
|---|---|---|
| [Hazy Megakernels](https://github.com/HazyResearch/Megakernels) | 专用 matvec pipeline、DAG schedule、controller/loader/storer/consumer 分工 | 13×16 KiB page pool、instruction completion 后 release/remap；不是只依赖 C++ scope。源码另有 batch tile 128 的 throughput scheduler，未在本机验证其能力 |
| [Cohere](https://github.com/cohere-ai/cohere-megakernel) | BF16 WGMMA、TMA pipeline、per-SM task lists 与 dependency counters；生产 schedule 不在每个 op 后做全 grid barrier | 已复用 `extern __shared__` arena；不同 warpgroup 经独立 role functions 和 `setmaxnreg` 使用 64/216-register budgets。North Mini Code 的 parallel attention/MoE 也提供额外 overlap，不能直接套到 Qwen hybrid model |
| [Qwen27B megakernel-zoo Track A](https://github.com/dangxingyu/megakernel-zoo/tree/main/engines/qwen3.8-27b_b200/offline-a/engine) | BF16 fragment-order weights、`mma.sync.m16n8k16`、split-K/连续 weight streaming、batch columns 共享；仍每 op 全 grid barrier | 1024-thread CTA、64-register budget、同一 shared workspace 复用并权衡 L1 carveout。说明有全 grid barrier 本身不等于一定慢；内层计算与布局同样关键。该 release 登记 B≤8，不能把 NCM=32 当作已验证 B32 |
| [Mirage MPK](https://github.com/mirage-project/mirage) | 将 model graph 编为 tasks，由 worker/local scheduler 执行；API 显式配置 worker 与 scheduler 数量 | 更接近 compiler/runtime 管理 task graph；已有 model-level 方案，不是尚未突破 NVCC 才能实现。此次未新增 runtime benchmark |

外部现成路径并不等价于当前 GGUF Q4_0 + q8 activation rounding：Cohere 是另一模型，zoo
的 loader 使用 HF safetensors/BF16 布局。这里只比较实现机制，**没有新增同模型、同精度的
外部性能排名**。Cohere 所称 complete decode 也把 embedding/initial norm 留在该 kernel
之外，比较 launch coverage 时需按源码边界解释。

NVCC/ptxas 已做 register live-range allocation；仍然存在整次 launch 的 resource
reservation 与 heterogeneous phases 的预算冲突。现有 CUDA 已能表达 arena/page reuse
和 warp specialization，外部实现也在使用。因而现有证据指向“保留高效 tiles 并联合设计
resource/scheduling”，不足以把问题归因于 NVCC 不会建模 lifetime。

机器可读摘要见 [diagnostic-readout.json](../../benchmark/model-megakernel/diagnostic-readout.json)。
原始 CSV、NCU reports 位于 `benchmark/results/model-megakernel/`；生成的诊断副本、编译
与链接 manifest 位于 `var/research/model-megakernel/diagnostic/`。它们不会随 git 自动提交。

## RSI handoff

Baselines 的一次性准备、统一 case 与循环边界由
[24](24-megakernel-baseline-preparation.md) 拥有；runner 和 readouts 见
[baselines README](../../baselines/megakernel-sotas/README.md)。

Steady-state 入口已实现：`benchmark/harness/megakernel_performance.py`。它以固定 case
运行 10 warmups、50 measured steps、3 paired repetitions，全 logits/state checks 在 timer 外。
初始 passing cells 与 long-replay 数值失败都保留在 performance-readout，不放宽 tolerance。

Piano research branch 的 [instinct-megakernel-rsi.yml](https://github.com/SyntaxArchmage/piano/blob/research/instinct-megakernel-rsi/recipes/workflows/instinct-megakernel-rsi.yml) 只含
preflight → plan → implement → verify → summary。下载、toolchain、external adapters 和
measurement bring-up 不进入 loop。CroqTile 的已有 lifetime/HB reuse 是可复用能力。

Campaign `qwen27b-fp32-gpu0-10h` 已于 2026-11-25 17:28:13 UTC 启动，使用 physical GPU0；
Piano 位于独立 research worktree。Workers 不 commit/push；用户已授权 supervisor 在
finalized round boundary review 后提交并 push research branch。Production dispatch 保持 opt-in。
有界 launcher 与 owned preimages 保留研究候选及失败证据，不伪造 GPU1 standard gate。

## 第一轮：恢复 quantized linear 的效率

`C1-dp4a-quantized-linear` 已由独立 verify 判定 performance KEEP。改动在原生 Instinct
executor：Q4_0/Q4_1 使用 packed-int8 dp4a、1/2/4/8 batch tiles，Quantize 复用已有 model-owned
workspace 存 lane-major int8 plane 和 per-32-value FP32 scales，沿用 quant helpers；CTA fill
body 目前仍独立实现，并未抽取 production quantizer 的整个 device body。Q5_K 恢复原 q8-rounded
FP32 input，仍用 scalar tile；其余格式保留 FP32 input。Op 输入输出、KV 和 accumulation
继续使用 FP32；Q4 projections 内部读 int8 plane，保存的是原有 q8 rounding 后的整数，
dot 的运算顺序改变，相对 oracle 使用 tolerance，非 bitwise。GGUF bytes 不变，未引入
外部 library 或切换 FP16/BF16。

每个 cell 为 10 warmups、50 measured steps、3 independent repetitions；记录 decode_batch
API wall time。下表 candidate 来自独立 verify，incumbent 来自改动前冻结的同 case 测量。

| Batch/context | Incumbent ms | Candidate ms | Candidate reuse ms | Same-run conventional ms |
|---|---:|---:|---:|---:|
| 1/128 | 105.599 | 70.822 | 70.752 | 12.592 |
| 4/128 | 204.838 | 156.203 | 156.225 | 25.229 |
| 16/128 | 701.163 | 466.955 | 466.611 | 44.802 |
| 1/4096 | 272.161 | 236.326 | 236.104 | 12.944 |
| 32/128 | 1371.906 | 859.059 | 858.876 | unsupported，conventional cap16 |
| 64/128 | 2706.502 | 1665.970 | 1662.404 | 同上 |

B1 primary gate 改善约 1.49×，六个 covered cells 均改善。B32/B64 在 incumbent 已完成稳态
验证，因此不是本轮新增 capability。Incumbent combined B32/B64 command 遭到 10-minute
timeout；保留完整通过的 B32 三次测量，B64 单独重测，不使用中断的 B64 样本。

真实模型 B1/2/4/8/16/32/64 三步 full-logits、top1、state cursors、argmax 检查通过，
separate/reuse bitwise，implement 与独立 verify 的 memcheck 均零 errors。相对 conventional
仍采用逐元素 `atol0.3 + rtol0.2*abs(reference)`，没有放宽 tolerance。Context128 的 incumbent
最大 absolute error 为 0.19234553，candidate 为 0.37578535；context4096 则为 0.20928097 和
0.20405912。已接受的 worker derivative narrative 把 incumbent error 错写成 conventional
self-oracle 的 0.0；raw evidence 保留，此处及 readout 修正该字段。

本轮 C1 统一 tile8 的中间版本使用 190 registers/thread、2 CTA/SM；限制 scalar 为 tile1/2/4 后降到
168 registers/thread、3 CTA/SM，Q4 dp4a 仍可用 tile8。独立 NCU 观察 achieved occupancy
18.75%、DRAM 7.81%、零 local spill requests。该 profile 没有隔离全部 phases，不能单凭
它断言 compute 已不再是 limiter。Locked-clock 的 96.9ms 不用于性能排名。

Shared arenas 仍为 separate18,048/reuse16,512 bytes，两种模式仍是3 CTA/SM。这一轮验证
quantized linear 优化，不证明 shared reuse 能显著扩大高效 batch。Candidate 在 B1 仍比
conventional 慢约5.62×，B1/context4096 慢约18.26×，没有超越全部 references。

可入库结果与 raw artifact hashes 见 [rsi-readout.json](../../benchmark/model-megakernel/rsi-readout.json)。

## 第二轮：unroll hint 未产生可靠加速

`C2-dp4a-weight-stream-pipeline` 仅修改 Q4 dp4a 的 unit loop unroll hint（narrow tile
unroll 4、wide tile unroll 2），独立同机测量判为 DISCARD。B1/context128 为 candidate70.495ms、
恢复后 C1 incumbent70.415ms；六个 covered cells 的 candidate/incumbent 差异均在±0.64%内
（separate 和 reuse 两种模式），
没有超过3% noise band，更未达到冻结的1.25× primary gate。数学/tolerance 未改变。

完整 correctness B1/2/4/8/16/32/64、six-cell steady replay、memcheck 与 conventional
regression 通过，owned source 已恢复，重建后的 incumbent 也完成同一组独立测量。
此结果只针对本模型/compiler 下测试过的 unroll variants，不能推广为所有 prefetch 或
software-pipeline 无效。

本轮发现 identical-source relink 的 ELF hash 可因 NVCC 嵌入的 temporary object name
变化而不同；实际两次比较仅4 bytes 不同，SASS dump 相同。仍记录每次完整 binary hash，
不能只凭相同 CUDA SASS 忽略 host code、build flags 或其他 source 变化。

Implementation 的 foreground B64 command 遭600s timeout/exit143，未完成 cell 不进入 gate；
保留原始记录后改 owned detached driver，以新 stamp 完整重跑通过。Verify 的 candidate
和恢复后的 incumbent B64 都完成后台测量。长命令规则由 Piano 的
[`recipes/instinct-megakernel-rsi/CONTEXT.md`](https://github.com/SyntaxArchmage/piano/blob/research/instinct-megakernel-rsi/recipes/instinct-megakernel-rsi/CONTEXT.md) 拥有。

可入库负结果与 artifact hashes 见
[rsi-round-002-readout.json](../../benchmark/model-megakernel/rsi-round-002-readout.json)。

## Q4 weight staging 与显式 lifetime drain

第三轮 `C3-dp4a-staged-weight-stream` 在现有 Instinct executor 中实现 4-stage per-warp
`cp.async.cg` ring。它复制原 packed Q4_0/Q4_1 bytes，继续使用既有 dp4a/F32 consumer，
没有引入外部 library。Ring 复用 Attention scratch；Reuse 模式下同一区域还 alias
Norm/GDN。Dynamic arena 仍为 separate18,048/reuse16,512 bytes，仍为168 registers、
3 CTA/SM；并未扩大 arena 或改变默认 dispatch。

每次消费前 `wait_group<3>` + warp barrier，重填前再次 warp barrier；进入尾部时一次
`wait_group<0>` 排空所有 outstanding copies，再消费剩余 chunks。因此 async lifetime
在 task 结束前完成，后续 CTA/grid barrier 才能安全交接。必须同时满足 whole-chunk
geometry 与16-byte row alignment，否则完整执行 direct fallback。

Supervisor 实际复现了初稿漏算尾部：Q4_0、in_dim1056/units33 返回 -0.207031，CPU oracle
为 -0.023438。补上 `units % kStagedUnits == 0` guard 后，implement 与独立 verify 的208-case
Q4 CPU oracle 均通过，max_abs0。独立 kernel regression target 另覆盖82 cases，检查
partial token/output tiles、alignment fallback、ring wraparound、同 instruction 的多 task
复用，以及 Linear/Norm 连续交接的 finite outputs 与独立 CPU Norm oracle。

独立 verification session 先测 candidate，再重建 C1 并测 incumbent；每个 mode 固定
10 warmups、50 timed steps、3 repetitions，timer 为 decode_batch API wall：

| Batch/context | C1 ms | C3 ms | Speedup | Instinct conventional ms |
|---|---:|---:|---:|---:|
| 1/128 | 70.476 | 43.875 | 1.606× | 12.608 |
| 4/128 | 156.232 | 107.435 | 1.454× | 25.160 |
| 16/128 | 466.425 | 343.506 | 1.358× | 44.812 |
| 1/4096 | 236.139 | 209.733 | 1.126× | 12.908 |
| 32/128 | 858.696 | 643.526 | 1.334× | unsupported，cap16 |
| 64/128 | 1669.679 | 1259.305 | 1.326× | 同上 |

B1 冻结门槛1.60×通过，六个 cells 均无回归。Primary点估计距离门槛约0.39%，
不将其表述为稳定保证至少1.60×；后续稳定性复跑不替代独立verify判据。恢复 candidate 后的 supplementary bracket
B1 为43.918ms，漂移0.10%；它单列，不替换最初六个 cells。2400条 timed records 的
max_abs/top1 columns 与 C1 一致；这不单独证明两个 binary 的全部 logits bitwise。
真实模型 B1..64 的 full logits/state/argmax 检查、conventional regression 和 scoped
persistent_decode sanitizers 通过；Separate/Reuse full logits bitwise 是另一项独立检查。
B32/B64 已由 C1 支持，因此 C3 没有新增 size capability，也仍慢于 conventional。

收益来自在复用 storage 中实现的 async weight staging，没有 dedicated-linear-arena 消融，
不能归因于 lifetime reuse 单独带来的收益。Frozen plan bandwidth probe 的尾部等待与
final drain 不完整，其1.95TB/s不能当作已验证的 safe-copy throughput；实际模型 A/B 才是
判据。当前证据也不足以把瓶颈归因于 NVCC 无法建模 lifetime。

Unfiltered racecheck 曾在 conventional CroqTile generated kernel 上报告 hazards，并因
host RSS 超160GiB而被终止；这些 findings 尚未解决，也未证明无害。最终 scoped checks
只认证 persistent_decode。独立 verify 的首次 foreground sanitizer 在9m50s/exit143中断，
随后 detached rerun 完成0hazards；`--launch-timeout` 是 connection timeout，不能当作
整个 command 的 runtime bound。Piano 后续规则要求 owned bounded driver 和独立 attempt logs。

可入库结果与原始 artifact hashes 见
[rsi-round-003-readout.json](../../benchmark/model-megakernel/rsi-round-003-readout.json)。
监控窗口实际超过10h，60次定时检查；继续监督到最终GPU稳定性复跑完成共10h9m37s。
三轮结果为KEEP/DISCARD/KEEP，accepted-case六cell稳定性复跑均通过。详细记录见
[monitor-10h-readout.json](../../benchmark/model-megakernel/monitor-10h-readout.json)。

## OPEN

- 保留现有 optimized quantized linear/tile 的 arithmetic 与效率：将可复用 device bodies
  纳入 task executor，避免通用 f32 dot 成为模型性能对照中的混杂因素。
- Register lifetime/role specialization：降低全模型当前 168-register reservation，验证是否
  能恢复 linear phases 的 residency，并测 spills；不能把 shared arena 的成功当作答案。
- 基于依赖的 tile-level scheduling：减少全 grid barriers，定义 producer/consumer
  ownership 与 async completion 后，再测试前后 op 的片上 activation reuse。
- Plan/address caching：当前每步都构建并上传 program；应在权重/shape稳定且 KV 地址不变
  时更新必要字段，再分别测 GPU-only 与端到端开销。
- 更长 context、更多自然 prompt、task quality、non-greedy/speculative 路径和 serving
  SLO 尚未验证；B32/B64/context128 已完成稳态验证，不能外推为高效 serving。
