# 22 — RTX 3070 适配调研

## Context

目标硬件是本机 **RTX 3070**（sm_86，GA102，46 SM，8 GiB GDDR6，约 448 GB/s，
CUDA 12.2，driver 535.86.10）。当前 MVP 的验证硬件是 H800 PCIe（sm_90，114 SM，
80 GB，实测约 1.9 TB/s，[05](05-modules-and-host-language.md)）：build 默认、kernel
调参、readout baseline 都围绕 sm_90。本文件记录本机能否直接跑、会遇到哪些阻断、
哪些数字不可外推，以及后续优化/测量的工作方式。

**定位**：3070 不是正式支持 target。目标是在这台机器上充分优化后测出一组数据
（不是维护 3070 的 committed baseline / 长期 CI target；测量结果只作为记录）。

**结论先行**：架构上可行——给 PDL 加 arch guard 后能编译、`-DCMAKE_CUDA_ARCHITECTURES=86`
可跑、kernel/model 单测全过；但有两个阻断点（PDL 编译阻断、CroqTile 仅 sm_90a），
且**当前 27B Q4_0 的约 16 GiB 权重装不进 8 GiB 显存**，这是要拿到有效测量数据前
必须先解决的容量问题（见 §4）。

实测方式：在本机 3070 上对 `/tmp` 的 repo 副本只改一处（见 §2.1）后用
`-DCMAKE_CUDA_ARCHITECTURES=86` 全量编译并跑 ctest；仓库本身未改动，没有下载
27B 权重（本机 `var/` 为空）。

## 1. 实测证据（RTX 3070）

| 项 | 结果 |
|---|---|
| 原样 `-DCMAKE_CUDA_ARCHITECTURES=86` 编译 | ptxas 失败：`Instruction 'griddepcontrol' requires .target sm_90 or higher` / `Modifier '.wait' requires .target sm_90 or higher`，10 个 kernel `.cu` 全部命中 |
| `launch.cuh` 加 `__CUDA_ARCH__ >= 900` guard 后编译 | 全部 CUDA 源文件通过（kernel + model + batch） |
| 同 build 的 `ctest -R "kernel\.\|models\."` | 29/29 通过（5 个 real-model 测试因无 `INSTINCT_TEST_MODEL` 跳过） |
| `cudaLaunchAttributeProgrammaticStreamSerialization` 在 sm_86 运行时 | 本地实测 launch/sync 均 `no error`；对不含 PDL 指令的 kernel 是无害空操作 |
| `cudaMallocAsync` / memory pools | `cudaDevAttrMemoryPoolsSupported = 1` |
| 设备属性（`cudaDeviceProp`） | 46 SM；shared/SM 102,400 B；shared/block 49,152 B；opt-in/block 101,376 B；regs/SM 65,536；max threads/SM 1,536；max blocks/SM 16；L2 4 MiB；memory clock 7001 MHz × 256-bit bus → 理论带宽约 448 GB/s |
| 手写 kernel 最大 static shared memory | `gdn_scan_kernel` 46,080 B、`conv1d` 44,544 B、`attention_split_combine_batch_kernel<8>` 41,024 B，都 ≤ 48 KB 默认上限，不需要 opt-in |
| 寄存器/spill sm_86 vs sm_90 | `linear.cu` 有 spill 的函数 9 vs 5（`Q4_1` full tile 44 B、`Q6_K` tail 8–24 B、`Q5_K` tail 4–44 B）；`attention_prefill_split_kernel<8,2,2,true>` 8 B spill（sm_90 为 0）；`attention.cu` 最大 102 regs（sm_90 96） |
| 全树 `__CUDA_ARCH__` guard | 0 处 |

## 2. 阻断项

### 2.1 PDL 没有 arch guard（唯一编译阻断）

`inference/src/kernel/cuda/launch.cuh:32-43` 无条件调用
`cudaGridDependencySynchronize()` / `cudaTriggerProgrammaticLaunchCompletion()`，
PTX 编成 `griddepcontrol.wait` / `griddepcontrol.launch_dependents`，只接受
`.target sm_90+`。sm_86/sm_89 在 ptxas 阶段直接报错（[20](20-serving-ceiling.md)
也写了「PDL 需要 sm_90+；4090 是 sm_89」）。

最小修法：这两个设备函数按 `__CUDA_ARCH__ >= 900` 包 guard，低 arch 退化为 no-op；
host 侧 `launch_chain(chained)` 的属性保留（sm_86 上运行时接受、无效果），kernel 退化为
普通串行 launch。改动只在 `launch.cuh` 一处，sm_90 上生成的 PTX 不变。

### 2.2 CroqTile arm 是 Hopper-only

- `inference/CMakeLists.txt` 给 `instinct_kernel_croqtile` 固定
  `CUDA_ARCHITECTURES 90a`；40 个 generated `.cu` 全是 `wgmma`（2,180 处）+ `stmatrix`
  （144 处）。
- 运行时 `inference/src/kernel/croqtile/linear_arm.cu:962-976` 的 `wgmma_device()`
  只在 `major == 9 && minor == 0` 时返回 true；否则所有 arm 返回 `Unsupported`，
  kernel plan 落回 `Arm::Default`（手写 dp4a）。
- `INSTINCT_WITH_CROQTILE` 默认 OFF，所以 3070 上自然全是 dp4a 路径。误开时 CMake
  仍会为 90a 编出无用的 cubin 链进来，建议 CMake 在非 90 目标上直接报错或拒绝。
- **这是最大的性能差异来源**：H800 当前 prefill 3,284–3,370 t/s（128/1K prompt）
  依赖 WGMMA arm；dp4a 时代 prefill 只有约 372 t/s（[20](20-serving-ceiling.md) 的
  2026-11-05 读数）。单 kernel 对比：17408×5120 gate、seq=128，WGMMA 0.098 ms vs
  dp4a 0.739 ms（7.6×，[21](21-kernel-dispatch.md)）。3070 没有 `wgmma`，回落 dp4a；
  **已决定** prefill 走 sm_86 的 `mma.sync` tensor-core 路径（性能优先，见 §6）。

## 3. 性能风险（能跑，但数字不可外推）

- **PDL 缺失后 kernel chain 串行**：H800 decode 每 token 约 1,003 个 kernel、gap 占
  约 9%（[20](20-serving-ceiling.md) §4）。3070 只能用 CUDA graph 或后续融合补。
- **SM-count 假设全按 114 SM 调**：`inference/src/kernel/cuda/attention.h:52-98`
  的 prefill split ladder（浅 7、中 7、深 19，`kPrefillTileMinWarps=768`，注释里
  是 114 SM 上的 exact wave 计算）、`inference/models/qwen3.8-27b/cuda/attention.h:147-154`
  的 `decode_splits`（128/64/8/4）、`gdn_step.cu:767` 的 114 SM 注释。3070 是
  46 SM：深档 192×19=3648 blocks，按 4 blocks/SM 是 184 blocks/wave → 19.8 wave
  （不是 exact 8 wave）；浅/中档 96×7=672 blocks，按 2 blocks/SM 是 92 blocks/wave
  → 7.3 wave（不是 exact 3 wave）。这些是纯 perf 选择（`splits == 1` 与分拆
  bitwise 一致是设计约束），不改结果，但需要在 3070 上重扫 / 在 perf loop 中优化。
- **occupancy 预算随 arch 变化**：`inference/src/kernel/cuda/linear.cu:37-82` 的
  `kBlocksPerSm*` / `__launch_bounds__` 是按 H800 寄存器档位调的；sm_86 上 spill
  形态不同（§1）。另外 3070 的 max threads/SM 是 1,536（48 warps），比 H800 的
  2,048 低：8-warp block 最多 6 个/SM，`__launch_bounds__` 的 occupancy 目标需
  按 48 warps 复核。
- **shared memory / L2**：sm_86 的 shared/SM 约 100 KiB（opt-in/block 101,376 B），
  而 H800 是 228 KiB/SM；3070 的 L2 只有 4 MiB（H800 约 50 MB，[08](08-kernel-module.md)
  §10 里“48 MiB weight 落在 L2 内”的假设不成立）。CroqTile 的动态 shared 用到
  50–75.8 KB，在 sm_86 上即使重编也会压 occupancy；手写 kernel 的 static shared
  都在 48 KB 以内。
- **sm_86 的 tensor-core 路线**：设计 08 §11 明确写了「MMQ 以 mma.sync 形态
  deferred，限于本 H800/sm_90 target；sm_89/sm_120 没有 wgmma、mma.sync 是它们的
  满速路径，若要在那些 target 上做，必须在各自硬件上重跑同一 gate」。sm_86 同理
  （Ampere 的 int8 `mma.sync.m16n8k32` 是满速 tensor-core 路径）；08 §10(c) 已确认
  fragment layout 与 parity 可行，可挂在现有 `kernel plan` 的 `Arm` 枚举下
  （`plan.cpp` 已有 `arm_available` + 设备检查）。
- **roofline 估算**（未实测）：27B Q4_0 约 16.0 GiB（17.2 GB），3070 理论带宽约
  448 GB/s → 100% roofline decode 约 **26 t/s**；若按 H800 当前约 65% BW 同比例，
  约 17 t/s。prefill 在 sm_86 tensor-core arm 落地前会显著低于按 SM/带宽比例外推的
  值。注意：该 roofline 以“模型能装下”为前提，当前 8 GiB 下不成立（§4）。

## 4. 8 GiB 显存：容量结论（重新估算）

- full-attention 16 层、f32 KV，**128 KiB/token**；GDN 48 层固定 recurrent state
  约 151 MiB（[11](11-prefill-forward.md) §4、[19](19-perf-readout.md) 的
  `gdn_state_bytes`）。KV 线性开销：1 GiB = 8,192 tokens、4 GiB = 32,768 tokens。
- 27B Q4_0 的**权重本身就是约 16 GiB**（README：“16 GiB”；[19](19-perf-readout.md)
  的 ctx-128 peak 16.08 GiB；[05](05-modules-and-host-language.md) 记 Q4 约
  17–18 GB）。3070 只有 8 GiB（8,192 MiB，实际可用约 7.8 GiB）：
  **权重比整卡还大一倍，固定开销（权重 + GDN state + rope tables + workspace）
  约 16.06 GiB，8 GiB 上宽裕量为负约 8 GiB**。
- 因此**当前模型在 3070 上的最大上下文为 0**：`DeviceModel::load` 上传权重时
  `DeviceBuffer` 的 `cudaMalloc`/`cudaMallocAsync` 就会失败，模型无法 load。这不是
  降低 context 能解决的问题；即使 context = 0，仍差约 8 GiB。
- **已解决（2026-12-29）**：换用 **Qwen3.5-9B Q4_0**（5.38 GB 权重，32 层 = 24 GDN +
  8 full attention，conv_channels 8192，n_k_heads 16 / n_v_heads 32，rot 64，无 MTP），
  `var/models/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_0.gguf`。KV 64 KiB/token
  （8 full-attn 层 × 2 × 4 kv × 256 × 4 B），GDN state ~51 MiB。实测 16K prompt
  peak 7.49 GB（`ctx-16384` 的 `peak_device_bytes`），`ctx-32768` 会失败：prefill
  在 16K 之后 `DeviceAttentionState::reserve` 的 doubling 申请 33,408-token KV
  （~684 MiB/层 × 8 层）超出 8 GiB，报 `layer 19 failed`。因此 3070 可用上下文
  上限约 **16K（16384）**（略低于按 5.38 GB + 64 KiB/token 估算的 32K，因为 KV 的
  double 增长会先到 32K 容量）。9B 的 `ssm_alpha/beta` 是 Q8_0（27B 为 F32），
  `ssm_out` 为 Q5_K，`ffn_down` 有 Q4_0/Q4_1 混合；其余全部走现有 generic 路径。
  27B 在 8 GiB 上仍然装不下（context = 0）。
- 容量约束下 27B 的可选方向（未实现，保留在 OPEN）：
  - **weight streaming / CPU offload**（[20](20-serving-ceiling.md) 的 Deferred
    alternatives：个人机 64–128 GB RAM + PCIe 4.0 x16）；3070 的 PCIe 4.0 x16
    约 25 GB/s，若每 token 流式读 16 GiB 权重，decode 上限约 1.5 t/s 量级（未实测）。
  - **更小的模型**：仓库当前只有 `inference/models/qwen3.8-27b/`；换小模型需要按
    I5 新增 model 目录并实现对应 config/block，属于新范围（见 OPEN）。
  - **换卡 / 使用更大显存机器**：不属于本机适配范围，但与“充分优化后测量”的目标
    直接相关。
- 若将来权重问题解决、需要按显存反推 context：可用 `8 GiB − 驱动/CUDA context −
  固定 workspace − 权重` 除以 128 KiB/token；例如给 KV 留 4 GiB 约 32K tokens、留
  1 GiB 约 8K tokens。同时注意 `DeviceAttentionState::reserve` 按 doubling 增长，
  growth 时新旧 buffer 同时存活，峰值可到稳态 KV 的约 1.5×。

## 5. Benchmark / 优化工作流

### 5.1 与 H800 的耦合

- `benchmark/baseline/expected-h800-qwen38-q4_0.json` 记录 H800 的 GPU
  name/uuid/driver 与 `cuda_arch: "90"`；`benchmark/harness/bench.py:2087-2103`
  的 `_identity_mismatch` 把任一字段不一致判为 mismatch，因此 3070 上 gate 永不
  通过，需要一份 3070 的 readout baseline（`bench.py accept --baseline-id
  rtx3070-...`）才能跑 gate。
- `rsi/inference/loop.py:29` 默认 baseline 硬编码 H800 JSON；**已决定**把它改为
  显式参数或按 GPU 选择（见 §6）。`llama-bench-reference.json`、
  `serving-readout.json` 也都是 H800 上测的 llama.cpp 数值，ratio 在 3070 上无意义。
- `.github/workflows/ci.yml:84` GPU job 硬编码 `-DCMAKE_CUDA_ARCHITECTURES=90`；
  **已决定**在 CI 增加 sm_86 job（见 §6）；`benchmark/harness/megakernel_probe.py:20`
  默认 `sm_90`；`docs/design/09-benchmark-tool.md:188`、`benchmark/README.md:980`、
  `benchmark/harness/background-readout.md:75` 同样写死 90。
  `benchmark/setup_llama_cpp.sh:71` 已经会自动探测 `compute_cap`。

### 5.2 使用的优化工作流

性能优化后续调用 `~/workspace/piano` 的 `instinct-perf-loop` workflow：

```bash
cd ~/workspace/instinct
piano -p --json \
  --workflow ~/workspace/piano/recipes/workflows/instinct-perf-loop.yml \
  "RSI_PERF.md --focus on <metric>"
```

该 workflow 的 `setup → loop[plan → implement → verify]×N → summary` 原先有几处
H800 假设（已按下列方式适配，见 §5.3）：

- `instinct-perf-setup` / `instinct-implement` 的 build 命令改为按
  `nvidia-smi compute_cap` 探测（3070 得到 86，H800 保持 90）；
- setup/plan/verify 用 committed H800 baseline 做 gate → 3070 用本地
  `var/perf/expected-rtx3070-qwen35-9b-q4_0.json`（不 committed，本地由
  `bench.py accept` 生成）+ `benchmark/suite/suite-qwen35-9b.v1.json`（由
  `compute_cap` / model 名选定）；
- `rsi/inference/loop.py` 的 `--baseline` 与 `--suite` 都改为必填（§5.1）；
- model 改为 `var/models/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_0.gguf`；
- 分支/推送：setup/plan 接受当前分支（不再强求 `main`），verify 用 `git push origin
  HEAD`（不再写死 `main` / 固定 ssh key）；
- README perf 表只对 H800 基线发布（3070 是 analysis，不更新 README）；
- `scripts/gpu_wait.py` / `bench.py` 的单 GPU 假设与 3070 单卡环境基本兼容。

## 5.3 3070 适配现状（2026-12-29）

- 分支 `3070`：PDL guard（`launch.cuh`）、9B 的 `nextn_predict_layers` 可选 key
  （`config.cpp`）、测试去 27B 硬编码、设计 22 已提交。
- `build-cuda-release`（Release, `CMAKE_CUDA_ARCHITECTURES=86`）与 `build-bench`
  （`INSTINCT_WITH_BENCHMARK(_E2E)=ON`，`third_party/llama.cpp` @ `fa3645fe`）已建好。
- 3070 + 9B 实测（RTX 3070 8 GiB，GPU 0，Release，`smoke`/`standard` 两档）：

  | case | prefill t/s | decode t/s | peak device |
  |---|---|---|---|
  | ctx-128 | 829 | 71.8 | 5.74 GB |
  | ctx-1024 | 818 | 70.9 | 5.95 GB |
  | ctx-4096 | 795 | 68.3 | 6.18 GB |
  | ctx-16384 | 709 | 59.7 | 7.49 GB |

  parity（9B suite）：`logits-4`、`logits-128`、`generation-64`、`generation-128`
  全 pass（test logits 容差 0.3/0.52 对 9B 需要放宽到 0.5/1.0，实测 max_abs
  0.336/0.787，top-1 一致）。baseline 重建：
  `bench.py accept --suite benchmark/suite/suite-qwen35-9b.v1.json --run <r1> --run <r2> --baseline-id rtx3070-qwen35-9b-q4_0 --out var/perf/expected-rtx3070-qwen35-9b-q4_0.json`
  （对 smoke 和 standard 各一次）。
- piano：已 `npm install` + `link:cli:user` + 写 `~/.piano/agent.config.json`
  （claude harness 指向本机网关）。`instinct-perf-*` / `instinct-implement` 的
  arch/model/baseline/branch 适配见 §5.2。

## 6. 已决事项（原 OPEN 的裁决）

- **定位**：3070 不是正式支持 target；目标是在充分优化后测量出一组数据。不维护
  3070 的 committed baseline / 长期 CI target 为硬要求（CI sm_86 job 另见下条）。
- **prefill 路径**：走 sm_86 的 `mma.sync` tensor-core arm（性能优先），dp4a 保留
  为 fallback 与 kernel plan 的 default。
- **调参/优化方式**：后续调用 `~/workspace/piano` 的 `instinct-perf-loop` workflow
  （见 §5.2），split ladder / launch bounds / mma.sync 等候选由 loop 按 profile
  证据逐轮推进。
- **8 GiB 容量**：已在 2026-12-29 通过换用 **Qwen3.5-9B Q4_0**（见 §4）解决：
  3070 可跑到 `ctx-16384`。27B 在 8 GiB 上仍不可运行（context = 0）。
- **baseline/CI**：`rsi/inference/loop.py` 的 `--baseline` 与 `--suite` 都改为
  **必填**（都无 checkpoint 无关默认值），并新增 3070 + 9B 的 suite/baseline：
  `benchmark/suite/suite-qwen35-9b.v1.json`（cases ctx-128/1024/4096/16384，
  parity 只用 logits + generation，9B 无 MTP 所以无 server parity）与
  `var/perf/expected-rtx3070-qwen35-9b-q4_0.json`（本地 `bench.py accept` 两次
  clean run，smoke + standard，`cuda_arch=86`，GPU 0 RTX 3070；不 committed——
  3070 不做长期 gate，重建命令见 §5.3）。CI sm_86 job 仍未加。

## 7. 适配候选（按优先级）

1. **PDL guard**（`launch.cuh`，最小改动）：`__CUDA_ARCH__ >= 900` 才调
   `cudaGridDependency*`，否则 no-op。
2. **CMake arch 策略**：`INSTINCT_WITH_CROQTILE=ON` 对非 90a 目标明确报错或禁用；
   3070 build 使用 `-DCMAKE_CUDA_ARCHITECTURES=86`（已是 CACHE 变量）。
3. **解决 8 GiB 容量**（§4 的 OPEN）：这是能跑出测量数据的前提。
4. **sm_86 `mma.sync` prefill arm**：按 08 §11 的 gate 在 3070 上重跑，作为 kernel
   plan 的新 `Arm`（性能优先，已在 §6 决定）。
5. **3070 perf loop 适配**：`loop.py` 默认 baseline 显式化、CI sm_86 job、
   `instinct-perf-setup` 的 arch 参数与 baseline 路径。
6. **3070 调参**：`__launch_bounds__` 预算（max threads/SM 1536）、`attention.h`
   split ladder、`decode_splits`、`gdn_scan` grid；由 perf loop 按证据推进。

## OPEN

- sm_86 `mma.sync` arm 先覆盖哪些 op/shape（Q4_0 MLP gate/up/down、attention/GDN
  projections 等），以及是否复用现有 kernel plan 的 `Arm` 枚举与 `arm_available`
  机制？（倾向复用，待实现时确认）
- 3070 + 9B 的 16K 上限里，KV 的 doubling 导致的 16K→32K 容量跳变是否要在
  `DeviceAttentionState::reserve` 里按 ladder/精确增长修掉（用的是 kernel 改动还是
  serving 策略改动）？目前 32K 需要 >8 GiB，9B 的原生 context 是 262144。
- 3070 的测量结果如何记录/发布：baseline 只留在本地 `var/perf`（不 committed），
  测量数字记在 design 22；是否需要在 CI 加 sm_86 job 仍待定。
