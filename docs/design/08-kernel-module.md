# 08 — kernel module 设计

> 2026-11-18: §3 的「启动时选一次、无 per-call 查找」策略由
> [21](21-kernel-dispatch.md) 的 kernel plan 取代；边界、ABI、目录与算子集仍有效。

## Context

`kernel` 是 operator 的唯一归属（[07](07-repo-layout.md) I11）。最终目标是**把业内最前沿的
实现迁移进来并统一**：llama.cpp / exllamav2 / CUTLASS / vLLM 的 kernel、croqtile 生成的
kernel、以及我们自己的手写 kernel，全部以同一种形式接入。

因此这里的设计目的不是「发明一套漂亮抽象」，而是**让导入尽可能便宜**。任何为未来预留的
间接层，都要用「导入成本是否下降」来检验；不下降就不加。

## Decision

### 1. 边界

`kernel` 只认识 pointer、shape、dtype、stream。不认识 `GgufModel`、`Config`、层号、head 语义、
KV 策略。`models/` 只做 block 组合，不含算子实现（I11）。

### 2. 一个 ABI，一个函数表

接口只有两层，且都是**直接函数调用**：

**A. 外部 kernel ABI（C）**

```c
// include/kernel/abi.h
typedef struct { void* handle; } ik_stream;
typedef enum { IK_OK = 0, IK_UNSUPPORTED = 1, IK_ERROR = 2 } ik_status;

ik_status ik_linear(const void* w, int32_t w_type, const void* x, long seq,
                    long out_dim, long in_dim, void* y, ik_stream stream);
ik_status ik_rms_norm(const float* x, const float* weight, float* out,
                      long size, float eps, ik_stream stream);
// 每个 op 一个导出符号，签名固定；版本号在符号名前缀里
```

所有实现 —— vendor、croqtile 生成、手写 CUDA、CPU reference —— 都导出**同一组符号**。
导入一个上游 kernel 的工作量 = 写一个适配函数，把上游签名映射到这组符号。

**B. 进程内 backend 表（C++）**

```cpp
struct Backend {
    const char* name;
    ik_status (*linear)(...);
    ik_status (*rms_norm)(...);
    // 与 ABI 一一对应，可来自不同实现
};
const Backend& cpu_backend();
const Backend& active_backend();   // 启动时选定一次
```

host 调用是 inline wrapper：

```cpp
inline void linear(...) { active_backend().linear(...); }
```

**没有** plugin registry、没有字符串查表、没有 per-call map、没有虚函数继承树。

### 3. 选择与回退

- 启动时 `select_backend()` 选一次：CUDA backend 可用则用它，否则 CPU reference。
- 某个 backend 某个 op 为 `nullptr`：该 op 回退 CPU，并递增一个计数器/写日志。
- 内部 CUDA shim 返回 `Status{Ok, Unsupported, Error}`：`Unsupported`（类型未实现）
  允许 per-op CPU fallback；`Error`（参数/launch/sync 失败）向上报，不静默回退。
- 不做 per-call 动态搜索，不做运行时 kernel 自动调优；kernel plan（后续）只覆盖
  「指定符号」，不改变调用形式。

### 4. 目录

```
inference/include/kernel/
  abi.h        # C ABI，外部 kernel 的唯一入口
  kernel.h     # types + Backend + inline host API
  quant.h      # GGML type ID + block geometry contract（header-only）
  dequant.h    # CPU dequant API
inference/src/kernel/
  dispatch.cpp # cpu_backend / cuda_backend / select_backend
  cpu/         # reference：ops.cpp, dequant.cpp, thread_pool.cpp
  cuda/        # 手写 CUDA（后续）
  vendor/      # 上游 kernel 适配（后续）
  croqtile/    # .co 产物 + launcher（后续）
```

**取消** `inference/kernels/`。`kernel` 与 `kernels` 的区分无法维护。

### 5. Operator 集（v1）

`dequantize`、`embedding_lookup`、`linear`（f32 或 quantized weight view）、`rms_norm`、
`sigmoid`、`silu`、`softplus`、`softplus_affine`、`mul`、`residual_add`、
`l2_normalize_heads`、`rope`（inv_freq / tables / apply）、`attention`（causal GQA）、
`conv1d`（causal depthwise ring）、`gdn_step`（delta rule 的单个 v-head step）、
`gdn_scan`（batched sequential scan）。

ABI 只有 §2 的一个 `linear` 签名，`w_type = kTypeF32` 表示 f32 权重。x 是
`[seq, in_dim]`、y 是 `[seq, out_dim]`；seq=1 就是 single-row。C++ host API 保留 f32
便捷 overload 与 single-row overload。quantized 形式逐 quant block（≤256 elements）
dequantize 到栈上 buffer：single-row 时立即累加；batched 时每个 block 只 dequantize
一次，复用到 ≤8 个 sequence rows，per-output 累加顺序与 single-row 相同（bitwise
一致）。不物化 f32 行或矩阵，也不需要 caller scratch。CPU reference 的语义是**精确
f32 activations**，CUDA backend 走 int8 dp4a（见 §5 的 CUDA linear 条目）：activation
按 32-element block 量化成 int8、权重 nibble 直接喂 `__dp4a`。两者只做 tolerance
parity，不承诺 bitwise；CUDA 的 dp4a 路径与 llama.cpp 的量化 activation 路径同类，
CPU 仍是 f32 oracle。CPU backend 的 `linear` 在超过 work threshold 时按
output row 使用 kernel-internal thread pool（[17](17-parallel-linear.md)），每个 row 的
dequantize 与 reduction 顺序不变，bitwise 与串行一致。

规则：**只加入被 block 或 model-level assembly 实际使用、且有 parity 测试的算子**；
fused op 在测量证明需要后再加。

### 6. 数据契约

- 指针 + `long` 维度，MVP 仅 contiguous。
- 权重 `[out, in]` row-major；量化类型用 `int32` enum（与 GGUF 一致）。
- type ID、block geometry 与 row geometry 在 header-only `kernel/quant.h`，CPU dequant、
  CUDA kernel 与 runtime device material 共用。
- `ik_stream` 是 opaque handle；CPU 后端忽略。
- 算子内部**不分配内存**（CPU backend 初始化 thread pool 的一次性分配除外）；
  `attention` / `gdn_step` 的 workspace 由调用方提供，`linear` 的 per-block buffer 在
  栈上。**唯一例外**是 CUDA kernel 模块的 int8 dp4a q8 workspace（`q8_workspace.cuh`，
  Q4_0 与 Q5_K prefill full tile、fused `rms_norm_q4` 共用）：thread-local、按需增长（见 §5），因为 C ABI
  还没有 workspace 参数；runtime scratch allocator 落地后应迁到 session/context。后续可能由 runtime 统一传 workspace。CUDA attention
  的 online softmax 不需要 CPU 的 kv_len scratch，但 decode split-KV 需要 partials
  scratch；C ABI 是否保留 workspace 参数待定（见 OPEN）。
- 错误：C ABI 返回 `ik_status`；C++ host API 在 `IK_OK` 之外抛异常。

### 7. 数值与测试

- CPU reference 是 oracle；device 后端必须跑 parity。
- 每个 op 的 tolerance 记录在测试里（绝对/相对），不搞全局统一阈值。
- host：ASan/UBSan；device：compute-sanitizer。

### 8. 导入前沿实现的方式

| 来源 | 接入形式 |
|---|---|
| llama.cpp / ggml kernel | 复制源码 + 适配到 `ik_*` 签名；保留 license header |
| exllamav2 / vLLM kernel | 同上；注意 GPL/AGPL 不收 |
| CUTLASS / CuTe | 作为 `cuda/` 内的实现，导出 `ik_*` |
| croqtile 生成 | 生成物导出 `ik_*`，通过 launcher 装载 |
| 手写 CUDA | 直接在 `cuda/` |

**统一发生在 ABI，不发生在抽象层。** 每个实现只需要证明自己过 parity，不需要遵循我们的类层次。

### 9. 构建

| target | 内容 | 条件 |
|---|---|---|
| `instinct_kernel` | host API + dispatch + cpu reference | always |
| `instinct_kernel_cuda` | CUDA sources；arch 由 `CMAKE_CUDA_ARCHITECTURES` 指定（bring-up 默认 90） | `INSTINCT_WITH_CUDA=ON` |
| `instinct_runtime_cuda` | runtime-owned CUDA device material（bring-up） | `INSTINCT_WITH_CUDA=ON` |
| `instinct_models_cuda` | Qwen device block composition + device model assembly | `INSTINCT_WITH_CUDA=ON` |
| `instinct_kernel_generated` | croqtile 产物 + launcher | 显式开启 |

CUDA 路径要求 CMake >= 3.18（`FindCUDAToolkit` / `CMAKE_CUDA_ARCHITECTURES`）；
CPU-only 仍保持 3.16。CI：CPU job 构建并跑 host tests；GPU job 打开
`INSTINCT_WITH_CUDA=ON` 并显式传 arch 90，构建 CUDA 并跑 parity。

### 10. CUDA bring-up

第一个 CUDA operator 选 `rms_norm`：它不需要 weight residency 或 allocator，可以先验证
nvcc、device 指针、launch/sync 与 CPU parity。

- `src/kernel/cuda/rms_norm.h` 是 internal bring-up shim，不进入 public include；
  等 §2 的 ABI/Backend 落地后改接 `ik_rms_norm`。pointer 都是 device pointer，
  x/out 分别以 in_stride/out_stride 为 row stride；out 可 alias x（要求
  out_stride <= in_stride）；同步返回。
- `src/kernel/cuda/rms_norm.cu`：一个 block 一行，线程数按 row size 取 warp 对齐值，
  最多 1024（宽 row 用 32 warps，避免单 block 只有 256 线程时的延迟瓶颈；H800
  nsys 一次性 profile，hidden 5120、rows=1 的中位 kernel time 12.9 → 4.7 µs），
  block reduction 在 `reduction.cuh`；size <= blockDim 时元素留在 register。
  `rms_norm_silu_mul` 在同一次写回乘 `silu(gate)`，用于 GDN 的 ssm_norm 后置门控。
  `rms_norm` 是 contiguous wrapper（stride=size）。full-attention 中只有 Q 需要
  strided：`in_stride=2*head_dim`、`out_stride=head_dim`（joint `[q | gate]` 布局）；
  K 在 dense KV cache 上 contiguous，直接用 `rms_norm`。
- 构建与 CI 见 §9；`test_cuda_rms_norm` 与 CPU `kernel::rms_norm` 对比
  （atol/rtol 1e-4），覆盖 strided input / compact output 与 invalid arguments；无
  device 时跳过。
- `linear(weight, w_type, x, seq, out_dim, in_dim, y)`：weight 是 device-resident
  `[out_dim, in_dim]`（quantized 或 F32），x/y 是 device pointer；当前 `w_type` 实现
  F32、Q4_0、Q4_1、Q5_K、Q6_K 与 Q8_0，其他类型返回 `Status::Unsupported`。所有类型都走
  warp-per-output-element：每 warp 一个 output row，一个 warp 同时算最多 8 个连续
  token（`kTokensPerWarp`），weight unit 只读一次，full tile 无 per-token guard；
  chunk 余量按 4 → 2 → 1 拆分（4-token tile、2-token tile、至多一个单 token launch）。
  full tile 的 grid = `(ceil(out_dim / kWarpRowsPerBlock), tokens / kTokensPerWarp)`，
  一个 CUDA block 8 warps。32-element unit（F32/Q4_0/Q4_1）用 lane mapping：8 个 unit
  共享一个 warp、每 unit 4 lane，quant unit 的 lane 读两个 2-byte 对齐的 qs word
  （8 个元素），F32 的 lane 读 tile 内的两条 float4；activation 都用两条 float4
  （低位半区 + 高位半区）。Q5_K 在 2026-11-08 统一走 int8 dp4a：decode 与
  prefill 用同一个 kernel，K lane mapping 与 `kLaneMaxTokens` 已删除（见下面的
  update block 与 §10 的 batched-decode 复测）。Q6_K 保持 lane-per-element。
  `warp_value` 仍供 embedding（Q4_0/Q4_1/Q5_K/Q6_K/Q8_0 的 quant unit）、
  Q6_K prefill 与 Q8_0 linear 使用；32-element unit 的
  `lane_values` 覆盖 F32/Q4_0/Q4_1 的所有 Tokens（Q5_K 的 lane helpers 已随 K
  lane path 删除）。Q8_0 的唯一
  真实用户是 MTP 的 `nextn.eh_proj`（decode 形状），因此 `kLaneMaxTokens=0`，全部
  走 lane-per-element。
  prefill tile 为 8 token：32-element lane path 在 `(256, 4)` launch bounds 下用满
  64 registers（T=8 全部 0 spill），weight traffic 比 T=4 减半；其他 tail 宽度
  （T=1..7）仍用 `(256, 5)`/48 regs，K-lane 的 T≥3 用 `(256,4)`/64 regs。H800 128-token prefill 110.3 → 116.8 t/s，
  T=16 在 `(256,2)` 下实测更慢。dp4a 阶段在 27B Q4_0 上复测了三个 T=16 变体
  （128-token prompt、chunk 64）：T=16/Rows=4/2 blocks 0.418 s、T=16/Rows=2/
  2 blocks 0.399 s、T=16/Rows=4/1 block 0.444 s，均慢于 T=8 的 0.362 s；
  decode 不受影响（约 61.7 t/s）。寄存器与 occupancy 的反噬大于 weight traffic
  减半的收益，保持 T=8。
  prefill tile 再叠 **4 output rows per warp**（`Rows=4`）：同一份 activation float4
  供 4 个 output row 复用，x 的 load:FMA 比从 1:8 降到 1:32；`(256, 2)` launch
  bounds、128 regs、0 spill。27B prefill 主导矩阵（Q4_0 17408x5120、Q4_1
  17408x5120）单 kernel 实测 2.7–2.8x，整模型 prefill 116.8 → 237.0 t/s，logits 与
  改前 **bitwise 相同**（每个 output row 的累加顺序不变）。行越界时 clamp 到最后一
  行并由 epilogue 丢弃，避免把 row 值放进 runtime-indexed array 造成 stack spill。
  decode（Tokens=1）仍 Rows=1 五 blocks/SM：该形状是 weight-bandwidth bound，
  收 row 复用没有收益且会降 occupancy（实测 Rows=2 单 kernel 1.06x，但 registers
  45→55 把占用从 5 blocks/SM 压到 4，整模型 decode 49.2 → 49.1 t/s，净收益为零，
  未采纳）。Q5_K 的 decode 与 prefill 都走 int8 dp4a（2026-11-08 统一，§5）；
  Q6_K 保持 lane-per-element（旧 lane path 的行复用实测无收益，见下 (f)）。
  decode 的 lane
  loop 只在 `Rows == 1 && Tokens == 1` 且非 K-contiguous 时加
  `#pragma unroll(... ? 4 : 1)`：一个 warp 只服务一行时每次迭代只有一条 144 B 的
  weight load，unroll 提高 outstanding load 数以覆盖 HBM latency；整模型 decode
  50.6 → 52.9 t/s（3 × 32-step runs，中位）。unroll 2/8 分别 50.8/49.8，6 blocks/SM
  + unroll 4 为 52.5（同样 3 次中位），均低于 52.9，未采纳。guard 是必要的：ptxas
  显示不 guard 时 Rows=4 prefill tile（Q4_1）从 128 regs/0 spill 变成 88 B spill，
  K-quant decode lane path 增加 20 B spill；guard 后两者恢复 baseline，prefill 复测
  0.376 s（340 t/s）不变。unroll 不改变每个 output row 的累加顺序。
  **2026-11-08 tail 宽度 / Q5_K 统一 dp4a（更新上面 4 → 2 → 1、Q5_K lane 与
  `kLaneMaxTokens` 的描述）**：chunk 余量改为每个宽度 1..7 一个 **compile-time
  tile**（`launch_segment<Unit, remainder>`），每个 weight row 只读一次、无
  runtime token guard，`tile_grid` 保持整除。中间试过 runtime-masked 8-token
  tile：它在 `<Q5_K,8,1,true>` 上产生 33 条循环内 local op（spill），且 2/4 宽度
  也走 masked 时 c=2 burst 从 2.29 掉到 1.29 req/s，已删除。Q5_K 随后**统一到
  int8 dp4a**：decode 与 prefill 用同一个 kernel（per-token 精确、batch-vs-single
  bitwise），f32 K-lane decode path、`kLaneMaxTokens=8`/`kRowExactMaxTokens` 与
  `accumulate_k_lane`/`lane_group_*` 全部删除。ssm_out 5120×6144 Q5_K 在 B=8 由
  lane 0.135 ms 降到 dp4a 0.054 ms（2.5×，400 GB/s），B=1 持平（0.027 ms）；
  K-lane 的 spill 问题随之消失。
  **2026-11-08 int8 WMMA 尝试（negative result）**：为 batched decode linear 加入
  warp-level `mma.m16n16k16` Q4_0 路径（16 rows × 16 tokens，每 32-element unit 两次
  MMA，per-unit exact int dot 后按 unit 顺序 fmaf；per-row bitwise 契约成立，linear
  gate 在 seq 2..8 全部 bitwise）。性能上失败：gate shape `17408x5120` 在 B=8 为
  0.350 ms vs dp4a 0.087 ms（B=1/2/4/8 = 0.218/0.230/0.256/0.350 vs
  0.041/0.048/0.073/0.087）；第一版 byte-wise staging 更差（0.85 ms），改用 packed
  int 装载后仍慢 4×。根因：Q4_0 的 per-32-block scale 要求每 32 K 做一次 float
  rescale + shared round-trip，wmma 的 K-tile 优势无法摊销，staging/同步主导。
  结论：per-block scale 的格式与 dp4a 的 lane 结构匹配，MMA 只在**全局/按 channel
  scale**（或离线重量化）时才有意义；不要按 per-unit shared round-trip 的旧形态
  重试 WMMA，per-block scale 下的正确形态与验收 gate 见 Decision §11。
  **Q4_0 的所有 activation 行走 int8 dp4a**（已决定的量化 activation 路径）：
  chunk 的 activation 先按 32-element block 量化成 int8（每 block 一个 float
  scale，`quantize_q8_kernel`），权重 nibble 用 `__vsub4` 一次减 8 变成 signed
  int8，内层每个 output row 每个 token 两条 `__dp4a`，结果乘
  `weight_scale * act_scale` 累加。量化 kernel 一个 thread 处理一个 32-block，
  load/store 都向量化（8 个 float4 / 2 个 int4）。q8 缓冲是 thread-local workspace
  （按需 `cudaMalloc`，容量翻倍增长），与 `DeferSync` 的单 stream/单 forward 契约
  一致；这是 §6「算子内部不分配内存」的唯一例外。每次 call 先按 token 行量化整个
  chunk（full tile 与 tail 共用同一份 q8 layout），full tile 用 Rows=4 dp4a（窄
  out_dim 按下面的 tile policy 退到 Rows=1），tail 与
  decode（seq=1）用 Rows=1、5 blocks/SM——Rows=1 保住了 decode 的 occupancy；quantize
  kernel 用 64-thread block，让 decode 的 ~160 个 block 摊到多个 SM。整模型 decode
  52.9 → 61.3 t/s（3 × 32-step runs，中位；per-call quantize launch 的开销已计入）。量化按 32-element block 独立，因此同一 token 的结果与它和多少 token 共享
  launch 无关。共享同一 activation 的 projection 组再做一次复用：`linear*` 的尾参数
  `prepared` 让 q/k/v、gate/up、wqkv/z/beta/alpha 只复用一份 q8（`Q4Activation` 带
  generation；任何一次 workspace 填充都会覆盖数据，只有 `rms_norm_q4` 推进
  generation，因此 handle 只在同一 activation 内有效）。这份 q8 由 `rms_norm_q4` 在写出 f32
  normed 的同一次 kernel 里直接产出：每 32-block 由 8 个 lane 负责、每 lane 4 个连续
  元素，float4 load/store、3-step fmax shuffle 求 block max，量化规则与独立
  `quantize_q8_kernel` 共用 `q8_workspace.cuh` 的 helper；f32 输出与 `rms_norm` 逐 bit
  相同，省掉原先每 block 一次的 prepare launch（128/token）。decode 61.3 → 63.0
  （prepare 复用）→ 64.9 t/s（fuse + 8-lane 映射），prefill 0.376 s 不变
  （3 × 32-step runs，中位）。27B 128-token prefill 237.0 → 323 t/s（Q4_0 主导矩阵单 kernel 1.6x）。
  数值上 activation 量化误差 ≤ block_max/254 每元素，与 llama.cpp 的量化 activation
  路径同类，实测与 pinned reference 的 logits 差（0.23–1.76）与 f32 路径（0.23–2.09）
  同量级、多数长度更小。tail 与 decode 都量化后，CPU-vs-CUDA 的单层测试带上量化误差
  （attention 实测 0.024、GDN 0.048，容差分别放到 0.05/0.1）；speculative 的 2-token
  verify 与两次单 token decode 仍会因周边 f32 rounding 跨过 q8 block scale 而分叉，
  final logits 实测 0.17，greedy token 相等仍是 parity contract。
  **Q5_K prefill 的 full tile 也走 int8 dp4a**：每个 lane 负责一个 32-element
  sub-block 的 8 个元素，5-bit weight（`ql` + `qh` bit）解包成 int8，dot 用两条
  `__dp4a`；per-sub-block 的 scale/min 把结果拆成 `alpha*dot - beta*lane_sum`，其中
  `lane_sum` 由本 lane 的 8 个 quantized activation 用 `__dp4a(..., 0x01010101, ...)`
  求出，最后由写回时的 warp reduction 合并（每个 32-element sub-block 用本组 `beta`
  乘其和；不能用整个 256-block 的 min 数据）。共享的 `q8_scale` 改为
  `max_abs / 127.0f`，与 CPU reference 的除法公式逐位一致（此前乘 reciprocal，
  可能差 1 ulp），Q4_0/fused rms_norm 的边界元素可能随之变化。27B 128-token
  prefill 0.3716 → 0.3432 s（344 → 373 t/s，3 次中位；48 个 Q5_K `ssm_out` 单
  kernel 由 1.18 ms 降到 ~0.9 ms）。Q5_K tail 与 decode 仍是 f32 lane path；activation
  量化误差把 real-model prefill 的 CPU↔CUDA `max_abs` 从 0.113 提到 0.159（tolerance
  0.3），tail 与 decode 的对比不变。该分支复用 q8 workspace，因此 prepared Q4_0
  handle 只能覆盖同一 activation 内的 consumer。**2026-11-08 复测**：该 §10 的
  “Q5_K dp4a 扩到 decode 无收益”只对单 stream（Tokens=1）成立；batched decode
  （B=8）下 dp4a 比 lane 快 2.5×（ssm_out 0.135 → 0.054 ms），Q5_K 因此统一到
  dp4a。窄 tile（Tokens≤4）随后加 `#pragma unroll 4`：ssm_out 在 B=2/3/4 再快
  17%/12%/11%（0.035/0.040/0.043 → 0.029/0.035/0.038 ms）；full tile 保持
  rolled，unroll 4 会让 B=8 慢 13%。dp4a kernel 也试过 Rows=2（microbench
  预期 loop body −13%/row、64 regs、0 spill），实际 128-token prefill 0.3497 s，
  慢于 Rows=1 的 0.3444 s；full tile 固定 Rows=1。把 Q5_K dp4a 扩到 decode
  （Tokens=1）也实测无收益（3 × 32-step runs，中位：64.85 → 64.4 t/s，−0.7% 在
  run-to-run drift 内），prefill 0.344 s 不变；2/4-token tail 没有单独计时。原因：
  dp4a 仍要逐 weight 解包 5-bit，只替换 dot/FMA，另加 per-call activation 量化与
  per-lane sum；Q4_0 decode 的 dp4a 收益来自替换 f32 dequant+FMA lane path，而
  Q5_K 在 Tokens=1 已有 K lane path（uint2 load、每 lane 8 个连续元素）。
  **Q4_1 接入 shared q4 dp4a tile（2026-11-17）**：Q4_1 的 block 公式
  `w = d*q + m` 分解成 `d*Σ(q·a) + m*Σa`，所以它能复用 Q4_0 的 Rows=4 tile：
  trait 里保持 nibble unsigned，并在每个 (unit, token) 用一对 dp4a 求 lane 的
  activation sum（在 Rows 上 amortize），min 项每 row/token 一个 FFMA。128-token
  parity max_abs 0.4385（top-1/top-10 一致）；4K cell 的 Q4_1 ffn_down 8 层由
  1652 → 1217 us/call。min-terms plane 复用（Q5_K 的 pattern）尚未做，预估只有
  ~3% tile 指令，留作后续。
  **Q4_0 full tile 的 unit loop 两深即可（2026-11-10）**：此前 Q4_0 `<Tokens=8,
  Rows=4>` 的 unit loop 一直是 rolled，记录里的 unroll 实测都在别处（decode 路径
  是 unroll 4 优于 2/8，Q5_K 是窄 tile 吃 unroll 4、full tile unroll 4 掉 13%），
  Q4_0 full tile 的深度本身没有量过。这轮把每行的 clamped weight 偏移提出 loop
  （它不随 unit index 变）再把 unit body 收成 `accumulate_unit()`，只给 Rows=4
  加 `#pragma unroll 2`、decode tile（Rows=1）保持无注解：`linear q4 batch=128`
  **1.059 → 0.956 ms/call（-9.7%，4 次中位，range 0.954-0.956）**、batch=64
  0.545 → 0.493、batch=32 0.287 → 0.261、batch=8 0.088 → 0.081、decode 行 0.040
  不动；`<8,4>` 112 → **128 regs / 0 spill**（2 blocks/SM 的预算正好用满，让多一个
  unit 在飞），`<1,1>` 仍 40 regs，全部 Q4_0 batch-vs-single / pair-arm /
  tail 行 bitwise，27B 全量 50/50。也就是说 full tile 缺的是"多一个 unit 的
  memory-level parallelism"，再深（4）就过寄存器预算。
  **已测的死路**（避免重复投入）：(a) 把 8-token activation tile 预载进 shared
  memory、让 block 内 8 warp 共享，实测 0.88–0.94x——x 虽然重复读，但 L2 能吸收，
  瓶颈不在这里；(b) Q5_K 的 K lane path 提到 Tokens=8（2 blocks/SM、128 regs）
  实测 0.82x 且 40 B spill，prefill 的 K-quant 继续走 lane-per-element；
  (c) int8 tensor-core（`mma.sync.m16n8k32.row.col.s32.s8.s8.s32`）Q4_0 prefill：
  fragment layout 已用 probe 实测确认（A: row=group，k=tid*4 与 16+tid*4；B:
  col=group，k=tid*4 与 16+tid*4；Q4_0 低 nibble 是 k 0..15、高 nibble 是 k 16..31），
  synthetic parity 全过。8-token tile 下 prefill 0.498 s；改成 **16-token tile**
  （吃满 m16、每 warp 128 输出、16→8→4→2→1 dispatch）后 0.420 s，仍慢于 8-token
  dp4a 的 0.397 s；同样 16-token 的 dp4a tile 因寄存器压力更差（0.433 s）。
  结论：sm_90 上 `mma.sync` 不是满速 tensor-core 路径（需要 `wgmma`），加上每 32-block
  scale 的 float 累加，短期不划算；除非做 `wgmma` 级重写，否则不再尝试 tensor-core
  prefill；(d) Q4_0 decode 的 dp4a 用 `Rows=4`（预填 tile 的形状）：同 session
  unroll 4 baseline 52.9 t/s 下，2 blocks/SM 为 50.1、5 blocks/SM 为 40.1（spill），
  约 0.95x / 0.76x——1-token tile 的 row 复用抵不过 occupancy 损失（可用形状见上）；
  (e) Q4_0 权重重排以去掉 qs 的 unaligned 双 16-bit load：20-byte block（qs16 +
  f32 scale，权重 +11%）decode 63.9 t/s；split planes（[qs][f16 scales]，字节数不变，
  unit 数为偶数时 qs 4-byte 对齐，dp4a 用单条 32-bit load）decode 64.4 t/s、
  128-token prefill 0.602 s（同 session baseline 64.9 t/s、0.376 s；decode 为
  3 × 32-step runs 中位）。两者在单测中与 GGUF layout 的输出逐 bit 相同
  （split-plane 的 real-model logits 也与改动前完全一致）。结论：每 lane-unit 的
  6 条 load 减到 5 条（weight 部分 3→2）没有可测收益，qs 的 unaligned 拆分不是
  decode 的可见瓶颈；split-plane 的 prefill 回归未用 ptxas 进一步归因。保留
  GGUF 18-byte layout。
  (f) Q5_K prefill full tile 的行复用：Q5_K 在这里是 48 个 GDN `ssm_out`
  （[5120,6144]，每个约 21 MiB），128-token prefill 的 nsys profile 中该 kernel 占
  14.8%。Rows=2（每 token 值只 load 一次供 2 行，2 blocks/SM；Rows=1 baseline 为
  4 blocks/SM）单矩阵 1.18 → 1.22 ms，整模型 prefill 0.373–0.377 s（Rows=1 为
  0.376 s，同一噪声带）；Rows=4 与 Rows=2 的 3 blocks/SM 变体更慢。原因是
  lane-per-element 每行都要解包自己的 weight，行复用只省 L1 中的 x load，而这个
  kernel 受 weight 解包指令限制（16 个 8-token tile 各读一遍矩阵）。Q6_K 在本模型
  只用于 seq=1 的 lm_head，不走 8-token full tile。下一层只能是 int8 MMQ 式的
  weight 转换；Q5_K 的 full tile 已按此落地（§5）；Q6_K/lm_head 的 int8 activation
  已实测否决（见 [13](13-lm-head-quantized.md)）。不再尝试 tile 行复用。
  结论：当前 tile 的数据复用已经用尽，instruction 数（每 weight 的 nibble 解包 +
  int→float + scale/bias FMA，约 3 条/元素）才是瓶颈，继续加复用没有收益。
  (g) 16-token dp4a full tile（2026-11-08 复测）：gate shape 的 `<16,4>` 在
  T=16/32/64/128 为 0.178/0.300/0.573/1.106 ms（`<16,1>` 0.259/0.508/1.007/
  1.985），均慢于 8-token 同 T 的 §11 gate-shape 表；weight 读减半没有兑现
  （指令/occupancy 代价吃掉了它，与 (c) 的 0.433 s、§10 的 27B T=16 复测
  0.418/0.399/0.444 vs 0.362 s 的结论一致）。microbench 的 5–7% 差值在单次
  10-rep harness 的波动内，T=16 的 +17% 与整模型原型才是明确信号；token width
  不再单独尝试，prefill 的下一步不在 token tile。
  (h) KV cache f16（2026-11-08）：把 `DeviceAttentionState` 改存 half 后，在当时的
  split 配置下（32/256 non-split、4096/32768 splits=16）台架从
  11.8/71.4/287.8/2168.7 µs 变成 17.4/119.6/278.7/2931 µs——短上下文因每元素多一条
  half→float 转换而变慢，4K 略快 3%，32K 反而慢 35%；没有在 split 32/64 档位重测。
  结论：现 attention 是 instruction/latency-bound（f32 也只跑到 ~1 TB/s），KV 字节
  减半不能自动换来时间；要拿 f16 的容量收益，先做 half2 加载/FMA 的 per-key 路径，
  再和 q8 一起按同一台架重测。现有 `INSTINCT_KV_F16` 只改 paged 池的存储
  （half2 加载，容量翻倍），默认值见
  [29](29-serving-build-defaults.md)，尚未按本条台架重测。
  decode 的 profile（128-token prompt，nsys，每 token，unroll 与 decode dp4a 之前）：Q4_0 linear 12.5 ms、Q5_K
  1.2、Q6_K lm_head 1.1、attention 1.1、rms_norm 0.9、F32 linear 0.8、GDN 0.6、Q4_1
  0.34、conv1d 0.14，合计约 18.6 ms kernel + 约 1.7 ms launch 间隙 ≈ 20.3 ms/token
  （49 t/s），约 970 launches/token。
  Q4_0 主导矩阵已到约 1.1 TB/s（HBM 的 1/3），剩余提升空间在 launch 数（fusion 后约 832/token）与每 weight 的指令数，
  不在 tile。
  Q4_1 的 quant block 只有一个 32-element group；F32 的 dequant geometry 是
  1 element/block，改用 CUDA-local 的 32-element tile（`F32Tile`）。通用机制的约束是
  unit trait 的 `warp_value` / `lane_values` 覆盖对应元素（Q5_K 走 dp4a，无 lane
  trait），row stride 为
  `in_dim/kSize*kBytes`。seq 超过 `kMaxGridY * kTokensPerWarp` 时内部拆分；in_dim 不是类型 unit（32 或
  256）的倍数时返回 `Error`（不是 `Unsupported`，不会回退 CPU）。同步返回，
  `test_cuda_linear` 与 CPU typed `linear` 对比（exact lane atol/rtol 1e-4；
  quantized-activation 的 128-token prefill case 用 0.02 band），覆盖 unit 数不是
  8 的倍数、不足一轮 lane mapping 的 tail、以及 128-token 的 Rows=4 full tile 与
  residual/silu_mul epilogue。`linear` 的写回支持运行时
  `Epilogue`：`None` / `Residual`（加 `[seq, out_dim]` residual，y 可 alias）/
  `SiluMul`（乘 `silu(gate)`，y 可 alias gate）/ `Sigmoid` / `SoftplusAffine`
  （`softplus(total + bias[o]) * scale[o]`，bias/scale 为 `[out_dim]`）。epilogue 在
  lane-0 写回处执行一次；模板版在 3 个 epilogue 时已是 30 个实例、5 个会到 50，
  运行时 switch 让实例从 30 降到 5 type × 2 Tokens = 10 个，branch 对 warp 一致且
  在 accumulation loop 外，smoke 无回归。辅助载体最多是
  一个 `[seq, out_dim]` 数据 + 两个 `[out_dim]` 向量；新增 epilogue 若超出它要先改
  参数，而不是逐个加 ad-hoc 指针。
  **F32 narrow-out（2026-11-08，tile policy 已落地）**：27B 里唯一的 F32 2D 权重是
  GDN 的 `ssm_alpha` / `ssm_beta`（`[5120, 48]`，每层各约 1 MiB；48 层 → 96
  launches/step；profile share 见 [20](20-serving-ceiling.md) 的 forward-width
  复读）。`<Tokens=8, Rows=4>` 的 `tile_grid` 是
  `ceil(out_dim / (8 warps × Rows))`，out_dim=48 时 grid=(2,1,1)。
  **tile policy（`full_tile_rows`）**：full tile 的行块数
  `ceil(out_dim / 32)` 低于 `kMinFullTileBlocks = 16` 时改用 `Rows=1`；每行的
  归约顺序不变，batch-vs-single 仍逐位。policy 对 lane path 的所有 unit 生效
  （Q4_0/Q4_1 同样），27B 里只有 F32 alpha/beta（2 个行块）触发；Q4_0 的
  `[1024, 5120]`（32 个行块）是保持 `Rows=4` 的 guard 点（实测 32 vs 37 µs），
  out_dim ≥ 512 不会触发。实测（`test_cuda_linear`，`[48, 5120]` F32）：
  B=8 39 → 25 µs/call，seq=32/64/128 40 → 26 µs/call；宽形状不变（见 §11 的
  gate-shape 表）。token 数不参与判定；校准范围是这张 27B 表和 H800，若
  prefill chunk 远大于 128 需要重测（`Rows=1` 的 block 数会超过一轮 wave）。
  **行块归约（2026-11-09）**：`kRowSplitLanePath`（当前只有 F32Tile）且
  out_dim ≤ `kNarrowRowMaxOutDim`（64）的 narrow-out 改走
  `linear_row_split_kernel`——每个输出行一个 block（grid = out_dim × token
  tiles），8 个 warp 把 5120 的 reduction 拆开（lane group stride 64），
  每个 warp 用 `warp_sum` 把 8 个 unit group 折成 1 份 partial，shared
  256 B，warp 0 每 token 加 8 份后写 epilogue（`store_epilogue` 与
  warp tile 共用）。原 tile 在 out_dim=48 只有 6 个 block、每行一个 warp
  串行归约，是 latency-bound；新 kernel 是 48 个 block × 8 warps = 384 warps
  in flight（旧 tile 48 warps；48 blocks 约占 114 SM 的 42%，收益来自并发
  warp 与短链，不是占满 SM）。实测 `[48, 5120]` F32：**25 → 11–12 µs/call
  （2.1×，83–87 GB/s 仅按 weight bytes 计）**，seq=32/64/128 同步下降；
  归约顺序变化只在 f32 tolerance 内（CPU reference 测试通过），
  batch-vs-single 仍逐位（同一 kernel/顺序）。部署 readout（batch tier，
  c=2/4/8）对比本节 pair 段的基线（2.44–2.57/2.97–2.98/3.90–3.91 req/s、
  decode 69.8–70.0、prefill 342.5–344.5 t/s，两次 run 范围）：后测 3 次 run
  的范围为 **c=2/4/8 = 2.62–2.63/2.98–3.06/4.02–4.04 req/s、decode
  70.8–71.0 t/s、prefill 344.6–348.3 t/s**；c=2、c=8 与 decode/prefill
  三次同向，c=4 两次 3.06、一次 2.98（落在基线 range 内）。
  剩余修法：(1) model 层把 beta+alpha 合成一个 96-row 输出；beta 是
  `Sigmoid`、alpha 是 `SoftplusAffine`，合成会超出上面「epilogue 最多一个
  `[seq, out_dim]` + 两个 `[out_dim]` 向量」的辅助载体约定，需要 segmented
  epilogue 或分两次写回——`store_epilogue` 已是单点扩展处。注意合并本身只省
  一次 launch，**不会减少 x-load**：要兑现“一次 x pass”必须让 row-split
  kernel 带上 `Rows>1`（同一 lane 的一次 x load 服务多行），所以合并要把
  `kNarrowRowMaxOutDim` 抬到 ≥96 并加 Rows 参数。(2) 到 bandwidth 下限还要压
  x-load 指令流：Tokens=8 的 loop body 20 条 128-bit load 里 16 条是 x
  （x:weight ≈ 8:1，一次 call 读 x ≈ 48×160 KB），weight bytes 下限
  94 MB/step ÷ 2 TB/s ≈ 47 µs/step；行块归约后 96 calls ≈ 1.1–1.2 ms/step，
  差距在 x-load 而非权重带宽。
  **alpha/beta 融合的落点（2026-11-09，待写实现）**：GDN core body 里这一对是
  `beta = linear_sigmoid(weights.beta, F32, normed, seq, 48, 5120, beta, q4)` 与
  `alpha = linear_softplus_affine(weights.alpha, F32, normed, seq, 48, 5120,
  dt_bias, a, alpha, q4)`——同一个 x、同一 shape、同一个 prepared Q4Activation，
  只有 weight 指针与 epilogue 不同。两者都走
  `dispatch_linear(weight, w_type, x, seq, out_dim, in_dim, {Epilogue, gate, bias,
  scale}, y, prepared)`，所以融合入口做成**成对 dispatch**：grid 带一个两路的矩阵
  选择器（例如 `blockIdx.y`），每个 block 按它选 weight/epilogue/输出，**每 block 的
  算术一字不动 ⇒ 每路输出都与今天逐位相同**（因此不走上面“96-row 合并”那条需要
  segmented epilogue 的路线）。实测（idle GPU 1，clean 三次）：`f32 alpha/beta
  batch=8` = 0.011 ms/call（87–88 GB/s），一对 ≈ 0.022 ms/layer（96 calls/step ≈
  1.06 ms，约 37 ms step 的 2.9%），目标是把成对行压到 ≤0.0176 ms；一次 2.438 ms
  的样本是在外部 CI runner 占 16.7 GB/100% 时取的，按污染丢弃。台架钩子已存在
  （`check_alpha_beta_scaling` 在 48×5120 F32 上按 batch {8,32,64,128} 计单次
  `linear_sigmoid`）；`gdn beta/alpha`（Q4 与 F32、seq 2..8）的 batch-vs-single
  行目前是 bitwise max_abs=0，融合必须保持。剩余就是一个写入循环：`linear.cu` 的
  成对 dispatch、`linear.h` 声明、`gdn.cu` core body 的两处替换（batch core 共用
  同一 body）、`test_cuda_linear` 的成对行，然后跑 parity + 48/49。
  **实现轮把落点读到指令级（2026-11-09，仍未写）**：窄 F32 路径是
  `linear_row_split_kernel<Unit, Tokens>`，以 `dim3(out_dim, tokens / Tokens)` 启动，
  epilogue 以**按值传递的 `EpilogueArgs`** 携带，`store_epilogue` 本来就按
  `Epilogue::kind` 在运行时分支；所以成对版本是一个 sibling kernel，grid 为
  `dim3(out_dim, 2, tokens / Tokens)`，`blockIdx.y` 选 (weight, epilogue, output)，
  block body 抽成一个 device 函数由单/成对 kernel 共用——每 block 算术不变，两路输出
  都 bitwise。目标仍是把成对行压到 ≤0.0176 ms（当前 0.022；单 call 0.011-0.012 ms /
  85-88 GB/s）。**下一轮需要一整轮不被打断的写入循环**：linear.cu 的 body 抽取 + 成对
  kernel、linear.h 的 shim、gdn.cu core body 的两处替换、test_cuda_linear 的成对行，
  然后 parity + 48/49——上面四次 focus 收益都来自"整轮只做一次写入+验证"的轮次。
- `rope(v, tokens, heads, head_dim, rot, cos_table, sin_table)`：in-place NeoX-style，
  pair i 与 i+rot/2，tail 不变；cos/sin 是 device `[tokens, rot/2]` per-call 表；
  rot=0 为 no-op。等价于 `rope_positioned(..., first_position=0)`。
  **2026-11-08 起的生产路径**是 absolute-position 变体：
  `rope_positioned(..., first_position)` 用 `first_position+t` 索引常量表，
  `rope_positioned_rows(..., RopeBatchPositions)` 用 per-token position（by-value
  kernel record）。常量表由 model load 时按 `context_length` 生成一次
  （`[context, rot/2]` f32，与 host `rope_tables` 同一函数 → 与旧 per-call 表逐位
  一致；27B 67 MB，单线程 build 实测 ~0.1 s；可并行化到 ~10 ms），per-step 的 host
trig/H2D 全部删除。同步返回。
  `test_cuda_rope` 与 CPU `apply_rope` 对比（atol/rtol 1e-6），并测多 block /
  partial block 与 invalid arguments。
- `attention(...)`：causal GQA，warp-per-(query, head)，online softmax；shape/position
  contract 见 `attention.h`。prefill（`q_len>1`）与浅层 decode（`total<64`）用它；
  `total>=64` 的 decode 走 `attention_split`。dense device KV cache 见 §10 的
  full-attention block。
  `head_dim` 非 32 的倍数或超过 256 返回 `Unsupported`（可回退 CPU）。不需要 caller
  scratch；CPU reference 的 kv_len scratch 在本 shim 中不使用。`test_cuda_attention`
  覆盖 prefill+past、decode、全部 head_dim 档位与 invalid/unsupported，与 CPU
  `attention` 对比（atol/rtol 1e-4）。
  **prefill span 布局（2026-11-17）**：prefill 的 q/K/V span 统一用 wide 布局
  （每个 128-element half 上每 lane 4 个连续 float，16-byte load/store），decode
  保持 lane-strided；`load_span<Values, Wide>` 是唯一实现，tiled 与 rowwise
  prefill 共享同一布局选择。wide 改变 lane 持有的 element，per-key dot 的跨 lane
  归约被重新分组；同树 parity（Q4_1 port 已在树上）max_abs 0.41998、top-1/top-10
  一致，tiled-vs-rowwise 在 head_dim 256 下仍 bitwise。
  **KV prefetch（2026-11-08）**：原先每个 key 的 K/V load 都在 `warp_sum` 归约链之后，
  一个 warp 的串行链约 0.95 µs/key；group decode 的台架用 27B shape（24 heads /
  4 kv_heads / head_dim 256 / batch 8，24 blocks，`DeferSync` 下只计 kernel）。
  台架里 8 个 sequence 共享同一份 K/V（32K 时 unique 268 MB，serving 是 2.15 GB），
  所以本节 group 台架的绝对 µs 都是 serving 的下界，相对档位也只在差距大于噪声时
  可外推（32K 的 ≤1% 见 OPEN）。
  把下一个 key 的 K/V 在**当前 key 的 dot reduction 之前**载入寄存器
  （online-softmax 的更新顺序不变，parity 不受影响），非 split 路径的链降到
  ~0.4 µs/key：kv_len=32 **30.4 → 12.5 µs**、kv_len=256 **223.1 → 71.4 µs**
  （后者只是同一 kernel 的深度伸缩，serving 在 total≥64 走 split）。部署的 split
  路径同样受益：depth 128 / splits=4 的 split+combine **35.5 → 17.1 µs**、depth
  512 / splits=8 **65.0 → 34.7 µs**；split<8> 的 register 48 → 72、occupancy
  5 → 3 blocks/SM，但链缩短的收益更大。2-deep 预取更慢（18.1 / 86.8 µs），不采用；
  每 key 的 `current = next` 仍编译成 16 个 FSEL（95 条指令里约 17%），ping-pong
  展开可去掉但延迟受限下没有 wall-clock 收益。**no-prefetch 变体（靠 occupancy
  隐藏 load 延迟）在 split 路径上每个档位都慢于表中选用档**（2026-11-08：256/8
  37.4、1024/16 70.3、4096/32 457、32768/64 2547 µs），prefetch 保留。
  更深的选项（2 q-heads per warp、block 级 shared KV staging + cp.async、自适应
  split）见 OPEN。
- `attention_split(..., splits, partials, out)`：decode（`q_len=1`）的 split-KV。
  每个 head 的 key range 切成 `splits` 段，一个 warp 算一段的 online-softmax partial
  （values 连续块 + 末尾 `(max, sum)` stats，总大小 `heads*splits*(head_dim+2)`），
  combine kernel 用
  全局 max 重标定后写出。partials 由 caller（attention block workspace）提供。
  27B、depth 128 下每层从 227.6 µs 降到 61.4 µs split + 3.3 µs combine（H800 nsys
  一次性 profile）。split 档位按 `total` 取 4/8/16/32/64（`total>=64` 启用），
  2026-11-08 的 27B group 台架（8 seq，`DeferSync`，split+combine 合计）重定：

  | total | 选用 | µs | 对照档 | µs |
  |---|---|---|---|---|
  | 256 | 8 | 22.2 | 16 | 26.9 |
  | 512 | 8 | 34.5 | 16 | 39.9 |
  | 1024 | 16 | 66.2 | 32 | 69.2 |
  | 2048 | 32 | 118.1 | 16 | 120.3 |
  | 4096 | 32 | 250.1 | 64 | 258.9 |
  | 8192 | 64 | 445.9 | 32 | 457.3 |
  | 16384 | 64 | 858.2 | 32 | 870.4 |
  | 32768 | 64 | 1691.0 | 32 | 1702.6 |

  阈值：≥8192 用 64、≥2048 用 32、≥1024 用 16、≥256 用 8、否则 4（原 “≥1024 用 16”
  只在 1024–2047 仍最优）。表中的“对照档”取同一 total 下未选用档中最快的一档；4096 的
  16 档为 287.9 µs（换 32 后 −13%，是 ≥2048 阈值的主证据；2048 本身 32 只比 16 快 2%），
  64 档为 258.9 µs（比 32 慢 3.5%，是 64 档在 4K 的成本）。64 的收益集中在 8–16K（约
  2%），32K 只有 ≤1%（在 run-to-run 噪声内）；64 档的 partials 是 32 的两倍（24 heads ×
  64 splits × 258 × 4 B ≈ 1.58 MB/seq），serial/batch core 一次按 64-split stride 预留
  （serial 1.58 MB；batch 按当前 deep 序列数，8 deep ≈ 12.7 MB、`kBatchKernelMax=16`
  上限 ≈ 25.4 MB）。这是刻意的 allocation 设计：ladder 随上下文加深时不再在 decode 步内
  做 cudaMalloc + D2D copy；admission 新 deep 序列时仍可能 grow 一次（按 deep 数而非
  batch capacity 预留，用较小的常驻换掉 admission 的一次性 alloc）。台架共享 K/V 的
  下界说明见 harness 定义处。`test_cuda_attention` 的 split cases
  覆盖多 splits（含 32）、空 split、head_dim 全档位与 invalid/unsupported；block test
  覆盖 `total>=64` 的真实 dispatch；真实 27B 的 `decode_batch` 用 2050-token prompt
  覆盖 32-split 档（batch-vs-single bitwise）。
- **decode split attention 的 two q-heads per warp（2026-11-08）**：27B 的 GQA 是
  24 q-heads / 4 kv-heads，同一 kv_head 的 6 个 q-head 各自加载同一份 K/V（6× 重复）。
  新 kernel 让同一 kv_head 的**两个相邻 q-head 共用一个 warp**：每个 key 的 K/V load
  同时喂两个 dot product，K/V 读取量按 head 减半；两个 head 仍各跑自己的 online
  softmax，且与单 head kernel 共享同一个 `softmax_update`，per-head 的加法顺序不变，
  所以 **pair 与 single 的结果 bitwise 一致**。`test_cuda_attention` 的
  `check_split_group_parity` 用同一份 q/k/v 让 group 调用（G=2/G=3 各自的 crossing）
  与同 splits 的单序列调用比较，输出 memcmp 相等；这使 batch 与 serial 即使选中
  不同 kernel 也保持 bitwise。
  **pair 路径的 reduction 调度（2026-11-08）**：每个 key 的所有 head 先各自算
  dot 并做 `warp_sum`，再统一跑 `softmax_update`。最初的实现把每个 head 的
  dot→reduce→update 串行放完，SASS 里两个 head 的 5 级 shuffle 链前后相随；拆成
  “先 reduce 全部 head、再 update”后 nvcc 把两条独立链 pipeline 起来，同一份
  bitwise 语义下 1024/16 b8 46.2 → 41.8、2048/16 78.3 → 70.2 µs，register 96
  （single 72），occupancy 2 vs 3 blocks/SM，无 spill。
  **G=3（2026-11-08 启用）**：同一模板实例化 `HeadsPerWarp = 3`（8 warps per
  split，K/V 读取降到每 kv_head 2×，register 128、无 spill、2 blocks/SM 不变）。
  门是两层（`attention_split_heads_per_warp`）：每个 deep sequence 的 triple
  warps = (heads/3)×splits 必须 ≥512（27B 即 64-split 档），且 group 总计 ≥4096
  triple warps——测量表明 32-split 档（每 sequence 256 triple warps）慢 ~10%，所以
  “总 warps 够、单序列不够”的格（如 batch 16 × 32 splits）仍走 G=2。依据：
  shared-KV 台架在 batch 8 的 64-split 档比 G=2 快 12~20%（2048/64 117.4 → 103.5、
  4096/64 217.7 → 187.1、8192/64 365.1 → 303.9、16384/64 651.2 → 534.3、32768/64
  1234.0 → 992.8 µs；2048/64 与 4096/64 只是诊断格，部署 ladder 在 total<8192 用
  32 splits，不会触发 G=3）；32-split 档慢 ~10%，batch 1/2 的 64-split 档慢 ~3%。
  unique-KV 台架确认收益真实且 shared-KV 会高估：G=1 → G=2 → G=3 为 492.5 → 432.3
  → 400.2（8K）、924.6 → 790.3 → 733.1（16K）、1806.0 → 1499.4 → 1393.3（32K）µs。
  `check_split_group_parity` 覆盖三个 crossing：4-sequence group（G=2）、16-sequence
  × 32 splits（边界，G=2）与 × 64 splits（G=3），都与同 splits 的单序列结果
  bitwise 相等；真实 27B 的 batch-vs-single 测试保持通过。
  **unit-minor co-location 与 staging 的实测（2026-11-09，4dec633）**：flat group
  grid 改为 unit-minor（`head_base = (local % units) * G`、`split = local / units`），
  同一 kv_head 的两个 G=3 warp 成为同一 8-warp block 的相邻 warp，重复的 K/V 读取
  共享同一 L1；warp 数、split 划分（bitwise 结果）与 128-register 足迹不变。
  unique-KV 32K/64/b8 1393.3 → 1355.6 µs（-2.7%），16K 733.4 → 716.5、8K 400.5 →
  392.1 µs，shared-KV 行中性到略快，无行回退。同轮实测并否决了 shared-memory
  K/V staging tile：把 K/V chunk 搬进 shared 需要 per-key barrier、24 q-heads 的
  LSU 工作翻倍，pinned 行 +76%；去掉 tile、只留 dedup 的探针只有 ~3%，说明这一行
  是 warp-latency bound 而非 K/V-bandwidth bound，别再按“省 K/V 带宽”加 tile。
  **deep split 路径的 per-warp cp.async K/V pipeline（2026-11-09）**：G=3 的
  register 预算是 128（54 head-state + 32 K/V prefetch + 寻址），128×256 恰好把
  kernel 钉在 2 blocks/SM = 16 warps/SM，而这一行是延迟受限、收益随 warps/SM 走
  （G=6 把 warps/SM 降到 8 就丢了 13.5%，尽管 K/V 流量减半）。现在每个 warp 把自己的
  K/V 流搬进**私有**的 double-buffered shared tile，用 16-byte cp.async 逐 key 填充
  （每 key 一个 group、`__pipeline_wait_prior(1)` + `__syncwarp()`；没有跨 warp 共享、
  没有 `__syncthreads`，与上面被否决的 dedup tile 是两回事），per-head 运算顺序与
  `attend_range` 完全一致，所以仍 bitwise。register 128 → **96**、无 spill，block 形状
  从 8 warp 改成 4 warp，于是 5 CTAs/SM = **20 warps/SM**（ncu 对
  `attention_split_batch_kernel<8, 3>` 的实测：96 registers/thread、register 限
  5 blocks 而 shared 限 7 blocks、grid 2048×128）。实测（idle GPU 1，同 session A/B，
  各两次）：unique-KV
  32K/64/b8 **1355.0/1354.8 → 1199.7/1199.0 µs（-11.5%）**、16K 716.6 → 626.7/629.2
  （-12.5%）、8K 391.9 → 347.5/345.7（-11.4%），shared-KV 32K 993 → 758 µs；无回退行。
  同一份 pipeline 也服务 G=1/G=2 的 split 档（batch/prefill kernel 仍用寄存器预取，
  shallow 行不受影响）。代价是 k/v 必须 16-byte 对齐（split kernel 用 16-byte
  cp.async，`attention_split_batch` 对未对齐指针 fail closed 回 `Unsupported`；
  device 分配的 KV cache 天然满足）。serving readout 分辨不出这个 kernel 收益：
  `deep` 的 decode 59.7 t/s、`deep-8k` 的 34.2 t/s 与之前同一噪声带（1K/8K 的 decode
  step 由 projection 主导），所以证据是本节的 kernel 台架 A/B。
  **combine kernel 的 per-split 流水（2026-11-09）**：`attention_combine_batch_kernel`
  一个 warp 管一个 (sequence, head)，对每个 head 跑两遍**完全串行**的 64 步循环——先
  扫 max（依赖 stat load），再做 weighted sum（依赖 partial load），两步之间没有任何
  prefetch。现在两遍都提前一个 split 发下一轮的 load（`__restrict__` + stat 走
  `__ldg`），每 split 的依赖链从“load + 归约”缩到只剩归约；累加顺序未动，所以结果
  仍与串行路径 bitwise（部署格 real-weight 门、group-vs-single、CPU 容差全绿）。
  实测（idle GPU 1，warm，三次）：部署 `deep-8k` 的 8192/64/b8 unique
  **344.1-344.5 → 336.5-337.2 µs（-2.2%）**，16384 626.7-628.3 → 620.2-621.3
  （-1.1%）、32768/64/b8 1193.2-1195.8 → 1184.7-1185.8（-0.7%）——三条都改善约
  **同一个绝对量（6-9 µs）**，符合 combine 是 depth-independent 成本的判断。ncu 对
  该 launch 的 `gpu__time_duration` 从 12.7-13.1 降到 10.9-11.5 µs；端到端收益比
  kernel 时长差更大，因为相邻 rep 的 split/combine 会彼此搭接。这是这条 split
  路径上第一笔不靠牺牲任何东西换来的收益。
  **combine 的 SM 摊开不换时间（2026-11-09 实测并否决）**：把 combine launch 从
  24 个 256-thread block（每序列一个 8-warp block，24 个 SM）改成 grid
  `(heads, 1, batch)` = 192 个 32-thread block（一个 warp 一个 SM），ncu 确认
  `launch__grid_size 192`、`launch__block_size 32`，门也全绿。但 kernel 自己的
  `gpu__time_duration` 一模一样（11.49/10.94 vs 11.49/10.85 µs），8K/16K/32K
  每一行也都不动（8K 336.9/337.5/336.9 vs 337.0/336.3/336.4）。计划的模型
  “24 个 SM 各拉 ~0.5 MB、~25 GB/s” 被证伪：12.3 MB / 11 µs = 1.1 TB/s，远离
  3.35 TB/s 的 roof，5.5× 的 SM 数一分钱没换。两种几何都落在同一个 stall-dominated
  时间上（1.5 vs 8 warps/SM），说明 combine 卡在它自己的 64 步依赖链上（每 split
  一次 exp2f + 8 个累加 FMA，都排在 partials load 之后），摊开 warp 不能修它。
  可走的两条路（都保持累加序 ⇒ bitwise 不变）：把每条 head 拆给两个 warp（串行
  深度减半、warp 数 384），或比“提前一 split”更深的预取（combine 没有寄存器压力
  可花）。
  **成对入口的 guard 契约（2026-11-09）**：`linear_sigmoid_softplus_pair` 只在
  权重是 F32、out_dim 落在窄 lane 路径、seq 在范围内、bias/scale 齐备、且 prepared
  handle 携带**当前** workspace generation 时才融合。三个退出路径此前没有任何断言，
  而**stale generation 是真实风险**（q8 generation 每次 re-prefill 都变，guard 写错就会
  让融合 launch 读到已经不匹配的 activation）。`test_cuda_linear` 新增
  `check_alpha_beta_pair_guard`：**(a)** 连做两次 `rms_norm_q4` 顶掉 generation 后，
  用保存下来的旧 handle 调成对入口必须**与单次调用同样被拒**（`Status::Error`）；
  **(b)** 非 F32 类型与 **(c)** 非窄 out_dim（128）必须**回退到两次 dispatch**，
  且 sigmoid 与 softplus 两路都与分别调用 **memcmp 逐位相同**。三条全部通过打印
  `pair guard exit non-F32 type / non-narrow out = bitwise`、`stale handle = rejected as
  the singles do`；四档正向 tile 的 `sigmoid=bitwise softplus=bitwise` 与时间行
  （pair batch4 0.006、batch8 0.008、single 0.012/0.015）均保持不变，suite 48/49。
  **成对 launch 铺到所有 batch 宽度（2026-11-09）**：原来的 fast path 要求
  `seq % kTokensPerWarp == 0`（8），所以只有 c=8 与 prefill 融合，c=2/c=4 与串行 decode
  仍走两次 dispatch。现在 `linear_sigmoid_softplus_pair` 取**能整除 seq 的最大 tile**
  （8 → 4 → 2 → 1，正是单矩阵路径已经为此实例化的尾宽），成对 kernel 对四档 tile 各实例化
  一次，每个 block 仍调用同一个 `row_split_block` ⇒ 每档都逐位。实测（idle GPU 1）：
  **pair batch=4 = 0.006 ms/call（171.8 GB/s，改前是两次 dispatch 的 0.022 → -73%）**、
  batch=1/2 = 0.004/0.004（改前 ~0.022 → -82%）、batch=8 = 0.008 不变、32/64/128 =
  0.015/0.023/0.039 不变；单次行也不变（0.011/0.014/0.019/0.029）。
  memcmp 契约现在跑**四档 tile 全部**，每次打印 `sigmoid=bitwise softplus=bitwise` ✓；
  `gdn beta/alpha` 的 batch-vs-single 行仍 `max_abs=0` ✓；suite 48/49 ✓。
  （batch tier 的 readout 在 implement session 读数比记录基线低约 1.6×，与本次改动无关
  ——CI runner 整轮在抢宿主 CPU/总线；verify 在 idle 窗口复读 c=2/4/8 =
  2.69/3.13/4.08 req/s、decode 73.2-73.4、prefill 347.3-348.0，在带内或更好；按 plan 的
  约定仍以 kernel 行为门。）
  **成对契约铺到 prefill 宽度（seq 128，多 tile grid，2026-11-09）**：此前 memcmp 契约
  一个宽度只覆盖四档 decode tile（8/4/2/1），而**所有 >8 的宽度——包括 server 的
  默认 prefill chunk（`--prefill-chunk` default 128）——走的是同一个融合 kernel 的
  多 tile grid**（`grid.z = seq / width` = 每臂 16 个 token tile，guard 最多到
  `kMaxSeqChunk` = 524,280）：这条 launch 形状此前只被模型层的 1e-3 容差与 generation
  parity 间接约束，多 tile 的 grid 分配若有一处 off-by-one，会悄悄污染 chunk 里
  一部分位置的 alpha/beta 而**仍然通过全部现有门**。`check_alpha_beta_pair` 的契约循环
  因此加上 seq 128 一档（tile ladder 取 width 8 ⇒ 16 tiles × 2 臂），buffer、pattern 与
  memcmp 长度全部由 kBatch 缩放，逐位比较的断言不变。实测：五档全打印
  `sigmoid=bitwise softplus=bitwise` ✓；时间行三次复读不动（pair batch1/2/4/8 =
  0.004/0.004/0.006/0.008，single = 0.011/0.014/0.020/0.028，128 档 0.039）✓；三条
  guard 退出不变 ✓；suite 48/49（仅 baseline `kernel.cuda_real_matrix`）✓。kernel 无
  改动，本次是纯契约补齐——multi-tile 路径本来就是对的。
  **alpha/beta pair 的 rows-4 prefill tile（2026-11-19）**：pair 的 row-split block
  原本按 `tiles > 1` 固定 `Rows=2`，在部署的 128-token 宽度（width 8 ⇒ 16 tiles）
  是每臂 24 个 row block，每个 block 各读一份 160 kB 的 x slice ⇒ 48 层合计约
  123 MB 的 L2 重读。`row_split_block` 的 `<Rows, Tokens>` 本来就是模板
  （`accumulate_rows` 的一次 x load 服务 Rows 行，`Rows*Tokens ≤ 32` 是 one-warp
  combine 的界），所以 `linear_sigmoid_softplus_pair` 在 `tiles ≥ 4` 时实例化
  `Rows=4`（12 个 row block；8-token tile 正好 32 个 combine 值），2–3 tiles 保留
  `Rows=2`、单 tile 保留 `Rows=1`（decode 宽度不掉 row block）。每个 block 仍调用
  同一个 `row_split_block`，所以两路输出对两次单调用仍逐位。实测（idle GPU 1，
  `test_cuda_linear`）：**pair batch=128 = 0.029 → 0.021 ms/call（-27.6%，47 GB/s
  按 weight bytes），batch=64 0.018 → 0.012、batch=32 0.012 → 0.008；batch
  8/4/2/1 保持 0.008/0.006/0.005/0.004 不变**。契约循环扩到
  {128, 32, 16, 9, 8, 4, 2, 1}：128 覆盖 16-tile 的 rows-4 grid、32 是 rows-4 gate
  的边界、16 是 rows-2 中间档、9 是单 token tile 的 rows-4 grid，八档全部
  `sigmoid=bitwise softplus=bitwise`，三条 guard 退出不变。pinned ctx-4096 median
  1576.47 → 1589.71 / 1589.58 t/s（+0.84% / +0.83%，两次运行）。
  **rows-8 prefill tile 与两 warp combine（2026-11-19）**：rows-4 tile 之后，pair 的
  两个读流按 C(1/Rows + 1/Tokens) 分摊（rows-4/tokens-8 是 0.375C：x 重读 ~61 MB、
  每 tile 的 weight 重读 ~31 MB）。这一轮把 `row_split_block` 的结果 combine 从
  「一个 warp 32 个结果」扩到「两个 warp 64 个结果」（`result = warp*32 + lane`，
  每个结果仍按同一个 8-warp 顺序求和），于是 `tiles ≥ 8` 时实例化 `Rows=8`
  （6 个 row block）：x 重读 61 → 31 MB、weight 保持 ~31 MB，总读流量 92 → 61 MB
  （-33%），两路输出对两次单调用仍逐位。实测（idle GPU 1）：**batch=128 =
  0.021 → 0.019 ms/call（-8.6%，51 GB/s 按 weight bytes）**，batch=64 0.012 →
  0.011；batch 8/4/2/1 不变（0.008/0.006/0.005/0.004）。**未达到本轮 10% 的 row
  bar**：64 个 sum 加 64 个 weight 值的活状态把寄存器推到 228（1 block/SM、8 warps，
  ncu `sm__warps_active` 11.9%、issue 34%），按字节的效率从 rows-4 的 ~4.4 TB/s
  掉到 ~2.9 TB/s，抵消了约 2/3 的流量收益。同轮测过的备选都更慢、已弃用：
  `Rows=6`（0.022，weight 流翻倍）、`__launch_bounds__(256, 2)` 强制 128 寄存器
  （0.022-0.023，spill 216 B）、unit loop `unroll 2`（255 寄存器 + spill，持平）。
  契约循环扩到 {128, 64, 56, 32, 16, 9, 8, 4, 2, 1}（128 = 16-tile rows-8 grid、
  64 = rows-8 gate 边界、56 = 其下最宽的 rows-4 档、32 = rows-4 边界、16 = rows-2、
  9 = 单 token rows-8 grid），十档全部 `sigmoid=bitwise softplus=bitwise`，三条
  guard 退出不变。pinned ctx-4096 median 1584.74 → 1587.84 / 1589.05 t/s
  （+0.20% / +0.27%，两次运行；第二次 run 有两个 rep 掉到 1374-1378 的外部瞬态，
  按 median）。
  **attention 的 wk/wv 成对 launch（2026-11-09）**：`attention_project` 的三个投影里，
  wk 与 wv 同 shape（GGUF 实读：17 个 attention block 的 `attn_k`/`attn_v` 都是
  Q4_0 [5120, 1024]，即 out_dim=1024、in_dim=5120）、同 prepared `normed`、都无
  epilogue，所以是 alpha/beta 那套论证在 dp4a 路径上的复制。新入口
  `linear_pair(w0, w1, type0, type1, x, seq, out_dim, in_dim, y0, y1, prepared)`
  把 Q4_0 dp4a 的 block body 抽成 `dp4a_tile<Tokens, Rows>`（`__forceinline__`，
  单矩阵 kernel 与成对新 kernel 共用），成对 kernel 用 `blockIdx.z` 选
  (weight, output) 臂、`blockIdx.y` 仍是 token tile，每个 block 的算术与单矩阵
  kernel 逐指令相同 ⇒ 两路输出逐位。token tile 仍取能整除 seq 的最大档
  （8/4/2/1，8 档保留 prefill 的 4-row tile 选择；奇数余数走单 token tile，
  每元素的累加序不变，所以逐位）；非 Q4_0、两臂类型不同、或 seq 超过一个 chunk
  时回退两次 `dispatch_linear`（包括 stale prepared handle 的拒绝行为）。
  `attention_project` 因此每次调用只发一个 wk/wv launch（序列与 batch 路径同一处），
  每个 attention 层 3 次 projection launch → 2 次，16 层一步省 16 次 launch。
  实测（idle GPU 1，`test_cuda_linear`）：**`q4 narrow pair batch=8` =
  0.028–0.029 ms/call（~103 GB/s）**，而两次单调用是 2×0.033–0.035 = 0.066–0.070
  ⇒ **-56%（门是 -25%）**，比单次调用还快。机制：batch 8 的 8-token 满 tile 只有
  32 个 row block（8 warps/block ⇒ 4 warps/SM），单调用在 ~88 GB/s 上是欠占用而非
  带宽受限；`grid.z=2` 把 block 数翻倍、每 block 的算术不变，第二臂几乎免费。
  单次 `q4 narrow` 行 0.034–0.035 vs 记录基线 0.033：把 `linear_q4_dp4a_kernel<8,4>`
  的 SASS 与 HEAD 逐指令比对**完全一致**（`<8,1>` 同指令数、同 48 寄存器，只有
  寄存器改名与分支偏移），加上当时 `nvidia-smi` 报 SM 345/1755 MHz 的空闲时钟态，
  可判定是时钟态而非代码回归。
  契约：`check_q4_pair` 在 6 个宽度（128 = prefill chunk、8/4/2/1、7 = 单 token
  ladder）× {prepared, 现场 quantize} 共 12 例上 `arm0=bitwise arm1=bitwise` 全绿；
  suite 48/49（仅 baseline `kernel.cuda_real_matrix`），`models.cuda_real_attention`
  的部署格真实权重守卫与 `models.cuda_real_model` 的 greedy/generation/batch-vs-single
  parity 全绿。readout（**注意：harness 默认跑 `build-cuda-release`，本次发现该
  binary 是 8 天前（11-01，commit 8895107）留下的，前两次 batch 读数 1.67 req/s、
  decode 64.7 全部来自旧 binary，不是本树读数；`ninja -C build-cuda-release` 之后
  同一 tier 重读为**）：batch c=2/4/8 = 2.71/3.16/4.13 req/s、decode 73.7、
  prefill 348.4–348.9（基线 2.688/3.129/4.084、73.2–73.4、347.3–348.0）；
  deep = 0.34/0.35/0.35、decode 73.4–73.9、prefill 385–391（基线 0.34/0.33/0.35）；
  deep-8k = 0.04/0.04/0.04、decode 68.4–69.1、prefill 346–354、wall
  47.4/95.3/191.6 s（基线 wall 50.7/103.3/206.6）——三档全部在带内或更好。
  **Q4 成对入口的 guard 契约（2026-11-09）**：`linear_pair` 只在两臂都是 Q4_0、seq
  不超过一个 chunk、且 prepared handle 携带**当前** workspace generation 时融合；
  三条退出路径此前没有任何断言（正向前一节的 14 例只覆盖融合路径）。新增
  `check_q4_pair_guard`：**(a) stale generation**——连做两次 `rms_norm_q4` 顶掉
  generation 后用保存的旧 handle 调成对入口，必须**与单次调用同样被拒**
  （`Status::Error`），并且**拒绝之后 live handle 仍可用**（用 fresh handle 再调，
  两路都与单次调用逐位相同）；**(b) 两臂类型不同**（Q4_0 + Q5_K，两者都是 dp4a，
  是“宽松 guard 会误融合”的最强形态）与 **(c) 两臂都不是 Q4_0**（F32/F32）都必须
  回退到两次 `dispatch_linear`，两路输出都与分别调用 **memcmp 逐位相同**；
  (b)(c) 各在 prepared handle 与现场 quantize 两种入口下各跑一遍。实测打印
  `stale handle = rejected as the singles do`、`mixed types / non-Q4_0 type =
  arm0=bitwise arm1=bitwise`（4 例）✓。
  一处与 plan 措辞的差异要记清：plan 预期 stale handle “回退到会重新量化的 dispatch
  从而与 fresh pair 逐位”，但实现（与 alpha/beta 那轮 a5e36fb 的契约）是**拒绝**——
  成对入口把 handle 原样交给回退 dispatch，dispatch 校验 generation 后返回
  `Status::Error`，单次入口行为完全相同；这样调用方的 bug 不会被静默掩盖，而
  “stale activation 绝不进入融合 launch”这一真实要求已由拒绝满足。kernel/模型代码
  本轮**无改动**（退出路径本来就是对的），14 例正向契约与全部时间行不动
  （pair batch8 0.027–0.028、single 0.032、f32 pair 0.004/0.004/0.006/0.008），
  suite 48/49（仅 baseline `kernel.cuda_real_matrix`）✓。
  **prepared-handle 活性判据单一化（2026-11-09）**：同一份四字段条件（`generation != 0`、
  `generation == q8_workspace.generation`、`seq`、`in_dim`）此前在三个入口各写一遍——
  两个成对 shim（`linear_pair`、`linear_sigmoid_softplus_pair`）的正向形式，以及
  `dispatch_linear` 的反向形式。现在它只存在于 `linear.cu` 匿名命名空间的一个函数
  `prepared_is_live(prepared, seq, in_dim)`：null handle 视为 live、零 generation 视为
  dead、其余三项必须匹配；两个 shim 把它折进融合条件（`reusable` /
  `prepared_is_live(...)`），`dispatch_linear` 则以 `!prepared_is_live(...)` 拒绝。
  语义逐位等价——null → live/不报错；generation 0 → dead/`Status::Error`；generation
  不匹配、seq 或 in_dim 不符 → dead/`Status::Error`，与改造前三处真值表一一对应。
  现在才做的原因：两个成对的**正向与退出**契约是最近三轮才凑齐的（a5e36fb 的 F32
  三退出、a7e3c94 的 Q4 正例、上一轮的 Q4 guard 退出），在那之前 dedupe 没有防漂移
  的护栏，`/simplify` 也因此推迟过这项合并。纯 host 侧条件、kernel 与 GPU 代码零改动：
  18 条 `arm0=bitwise arm1=bitwise`（14 正例 + 4 个类型退出）、Q4 与 alpha/beta 的全部
  退出行、以及全部时间行都不动（q4 narrow 0.033、q4 pair 0.028、f32 单次
  0.011/0.014/0.020/0.028、f32 pair 0.004/0.004/0.006/0.008），
  suite 48/49（仅 baseline `kernel.cuda_real_matrix`）✓。
  **成对 token-width ladder 单一化（2026-11-09）**：同一个“能整除 seq 的最大 tile”
  阶梯（8 → 4 → 2 → 1）和它的四臂 compile-time switch 此前在两个成对 shim 里各写一遍
  （`linear_pair`、`linear_sigmoid_softplus_pair`）。它**决定哪个 kernel arm 运行**，
  所以两个 shim 对同一个 seq 必须选出同一个宽度，否则各自的 pair-vs-singles 逐位契约
  就会失败。现在阶梯是 `linear.cu` 里的一对内部函数：`pair_width(seq)`（纯选择：
  `seq % 8 == 0 → 8`，否则 `% 4 → 4`，否则 `% 2 → 2`，否则 1）与
  `dispatch_pair_width(width, launch)`（把宽度展开到 `std::integral_constant` 臂，
  统一调用传入的 launch lambda）；两个 shim 只保留**自己的 kernel launch 与回退**。
  现在才做的原因与上一段相同：两个成对的宽度矩阵此时才把阶梯能选的每个宽度都覆盖
  （Q4 对的七档 128/8/4/2/9/7/1 与 alpha/beta 对的四档 + prefill 128），于是 dedupe
  的每一步选择都有契约兜底。纯 host 侧选择、kernel 与 GPU 代码零改动：18 条
  `arm0=bitwise arm1=bitwise`、7 条 `sigmoid=bitwise softplus=bitwise`、两个 stale
  handle 都仍 `rejected as the singles do`，全部时间行不动（q4 narrow 0.033、
  q4 pair 0.028、f32 单次 0.011/0.014/0.020/0.028、f32 pair
  0.004/0.004/0.006/0.008），suite 48/49（仅 baseline `kernel.cuda_real_matrix`）✓。
  **MLP gate/up 的融合入口（2026-11-19）**：gate 与 up 是 MLP 里唯一的
  “一个矩阵接 SiluMul、数据来自另一个矩阵”的行对，两侧都已命中 CroqTile 的
  17408×5120 b3 split2 route（iter-6），但模型仍发两次 `kc::linear` +
  `kc::linear_silu_mul`：每次各 stage 一遍同一份 128×5120 prepared activation
  （~2.2 µs），且 up 的 combine 要把 gate 输出（8.9 MB）当 epilogue data 重读
  （~5.7 µs）。新入口
  `kc::linear_gate_up(gate_w, up_w, gate_type, up_type, x, seq, out_dim, in_dim,
  gate_y, up_y, prepared)` 只在**两侧 key 都命中 plan arm**（`None` 与
  `SiluMul`）且 prepared handle live 时走 arm 的融合路径：`croqtile::linear_gate_up`
  校验 Q4_0 / 17408×5120 / seq128 / sm_90（否则 `Unsupported`），stage 一次
  activation、把两条 `q4_0_wgmma_5120_split2_b3` 发到 arm 自己的两个
  `[2, 17408, 128]` partials 缓冲（新增 17.8 MB thread-local grow-only），再跑
  `combine_gate_up_float4_kernel`：两个 partial 集在同一个 pass 里按固定 split
  序求和、经同一套 padded 32×33 tile 转置，gate 直接 float4 store，up 在寄存器里
  用同一个 `silu_value(gate)` 相乘 —— 与两次单行 combine 的算术逐位相同。
  回退到两次 `dispatch_linear`（含 stale handle 的拒绝语义）覆盖任一 key 未命中、
  非 Q4_0 类型对、partial chunk 与其它形状。融合调用按两行记两次 arm invocation，
  所以 `models.cuda_real_model` 的 prefill plan-routing 计数与两次调用时一致。
  证据（`test_cuda_linear` 的 `check_mlp_gate_up_pair`）：128/17408/5120 的
  prepared 与现场 quantize 两例 `gate=bitwise up=bitwise`；seq 60 partial chunk
  与 Q5_K/Q5_K 类型对两例回退 `bitwise`；stale handle `rejected as the singles
  do`；时间行 fused 0.377-0.379 vs two_calls 0.384-0.386 ms（相对干净基线
  0.396 ms 为 -4.5%，高于 2% 门）。模型调用点 `swiglu_mlp_block` 已切到该入口，
  `models.cuda_swiglu_mlp`、real-27B suite 与 `server-parity-e2e` 全绿，
  test_kernel_plan 的每个 row sentinel 不变（0.00143623 / 0.00105 /
  0.00243759 / 0.00178909 / 0.00180054 / 9.27246 / pair 0.00143623）；
  pinned ctx-4096 median 1511.28 → 1520.92 / 1519.86 t/s（+0.64% / +0.57%）。
  **组合路径（调度器 + group cores）的端到端 guard（2026-11-09）**：focus 的门
  “greedy parity + c=2/4/8 readout” 的两个半边各自有覆盖——`models.cuda_real_model`
  证明 `decode_batch` 与串行 `decode` 逐位、`frontend.interleave` 证明交错 driver 的
  token 流等于串行——但**两者的接缝**（调度器为 `decode_batch` 构造 per-session state
  指针、`pasts` 与 scratch）没有任何断言：模型级用例自己建数组，driver 级用例跑 CPU
  fallback。新增 `check_interleaved_streams`：真实 27B 上 c=2/4/8 各跑一个
  `InterleavedSessions<RecordingDeviceModel>` group（单 chunk 的 4-token prompt、
  12 个 greedy token），每 session 的流与同一 prompt 的串行 `generate()` 逐 token
  相等，且记录到的最大 `decode_batch_argmax` 宽度恰为 c。**随后把“最宽”断言换成
  逐步断言**：recorder 现在记录每一次 model call（prompt chunk 或 decode step 及其
  batch），用例断言在“最后一个 prompt chunk 之后的每个 round”直到“第一个 session
  完成被上报”为止，每一步的宽度都**恰为 c**——只在一次 step 上凑出整组、之后收窄的
  driver 会在这里失败，而只记最大值的断言放它过去。实测的宽度序列把三段都打出来了
  （idle GPU 1）：c=2 `1 2 2 2 2 2 2 2 2 2 2 1`（plateau 10 步）、c=4
  `1 2 3 4 4 4 4 4 4 4 4 3 2 1`（8 步）、c=8 `1 2 3 4 5 6 7 8 8 8 8 7 6 5 4 3 2 1`
  （4 步）——左边是“每轮一个 prefill chunk”造成的 ramp，右边是 session 按开始顺序
  逐个结束造成的 drain，**所有 session 都活着期间没有任何一步收窄**，所以没有
  driver fault。一个细节让“完成后的收窄”成为合法：finished 结果比 session 的最后
  一次 decode 晚**一个 round** 才被上报，因此窗口的右端取“上报完成的那个 round 之前”，
  该 round 的 decode 本身已经只剩未完成的 session。kernel/模型
  代码无改动，无 timing 行或 readout 重跑；suite 49/50（仅 baseline
  `kernel.cuda_real_matrix`，其余含上一轮加入的 server conformance entry）✓。
  **两个 core 的 per-step 组调用计数（2026-11-09）**：宽度 trace 只覆盖 attention
  半边，GDN 半边此前**不可观测**——`decode_batch_impl` 每层调一次 `gdn_core_batch`，
  没有任何记录，所以“逐序列调用 per-sequence block”（focus 本要消除的结构）会产出
  相同的 logits、相同的宽度序列、相同的流，从而通过全部既有门。`DeviceBatchState`
  现在带两个计数器（`gdn_group_calls`、`attention_group_calls`）：每个 decode step
  开始时清零、每层 core 调用成功后 +1；组合用例对**每一个** batch step（ramp/drain
  也算）断言它们等于模型的层拆分（由 `main_layer_count` + `is_full_attention_layer`
  推出，27B 为 **48 GDN + 16 attention**；逐序列回退若走 per-sequence block 读 0、
  若每个序列各调一次 group 函数读 batch×层数，两者都不等于层数）。实测
  c=2/4/8 的每个 step 都是 48/16 ✓。计数器是纯观测：host 侧每层一次自增，无 kernel
  启动变化，故时间行与 readout 均未重跑。观察：一次整套 suite 里 server conformance
  entry 曾在设备 1 被外部 ~17 GB 模型进程占用的窗口内失败；同一 entry 单独跑与第二次
  整套运行在 idle 设备上都通过（~45 s），按污染记录，未改其断言。
  **B=1 的两条部署路径（2026-11-09）**：同一组计数器也把“单序列”的两条路径变可观测。
  shipped 默认 driver（`max_batch = 1`，即 `max_concurrency 1`）对单序列走
  `Session::decode_pending` 的**串行** `decode`：**0 GDN / 0 attention group calls**，
  batch scratch 一次都不 tick；而 batch driver（`max_batch > 1`）遇到单个 pending 的
  greedy session 时走 `decode_batch_argmax(1)`（设备端 argmax 尾巴，省掉 1 MB logits
  的 D2H 与 host 扫描），于是**每步仍是 48/16、batch = 1**。两条路径的 token 流都与
  串行 `generate()` 逐 token 相同，所以只有计数器能发现“把默认路径改回 decode_batch”
  这类回归。新用例 `check_single_sequence_paths` 断言两端（串行侧 0 个 group 步、5 个
  串行步；batch driver 侧 5 个 group 步 × batch 1 × 48/16、0 串行步，两侧流都等于串行
  参照），`check_batch_decode` 的每个宽度（含 batch 1）也断言 48/16 且 logits 仍
  bitwise。纯观测、无 kernel/模型改动，suite 49/50（仅 baseline
  `kernel.cuda_real_matrix`）✓。
  **默认 driver 的 greedy 单序列改走设备 argmax（2026-11-09）**：上一段记录的
  `max_batch = 1`（shipped 默认，即 `max_concurrency 1`）此前对 greedy 也走
  `Session::step` → 串行 `decode`，于是每 token 一次 ~1 MB logits 的 D2H 加一次 host
  argmax——这是 focus 部署配置里最后一段 host 路径。`run_once` 现在对 greedy session
  走 `decode_batch_argmax(1)`：host 的 `sample_next` 只在首个 decode 步消费 prefill
  的末行 logits，之后 `accept_sampled` 把设备 id 预取给下一步，每一步都是 ids-only；
  非 greedy（采样）仍走 `Session::decode_pending`（host sampler 需要 logits），
  prefill 的末行 logits 也照旧写出、供首个采样步使用。实测（idle GPU 1）：
  greedy 在 `max_batch` 1 与 2 上都是 **5 个 argmax 步 × batch 1 × 48/16、0 个
  host-logits group 步、0 个串行步**，流与串行 `generate()` 逐 token 相同；
  sampled 仍 5 个串行步、0 个 group 步。server conformance gate（HTTP 层的
  server-vs-CLI greedy 流加 cache/stop/group/logit-processor/错误契约/interleaving
  等 leg）在 idle 设备上 45.05 s 通过；suite 49/50（仅 baseline
  `kernel.cuda_real_matrix`）。一次整套 suite 中该 gate 因自身保护
  “GPU is busy: gpu 1 pid …” 而失败（外部进程占用设备 1），与本次改动无关，
  idle 重跑即通过。
  **温度 0 的 guard 边界（2026-11-09）**：设备尾的正确性完全压在 `Sampler::greedy()`
  一个谓词上——温度 0 **且** `penalty_last_n == 0` **且** `logit_bias` 为空。温度 0
  但带 repetition penalty 或 logit bias 的请求**不是** greedy：它必须走 host 路径，
  否则设备 argmax 会静默产出 sampler 不会选的 token，而所有流比较仍然自洽。
  `check_single_sequence_paths` 现在钉住这两条边界：**温度 0 + penalty**
  （`penalty_last_n = 8`、`penalty_repeat = 2.0`）与**温度 0 + logit bias**
  （对 plain greedy 的首 token 加 −1e4）都必须 **0 个 group 步、5 个串行步**，且流与
  串行 `generate()` 相同；同时各自与 plain greedy 的流**不同**（penalty 确实让采样
  结果偏离、bias 翻转首 token），所以“sampler 忽略该词项”这种失败也会被抓到。两条
  边界都因 temperature 0 而确定，因此可以拿串行 driver 当参照。无 kernel/模型改动，
  suite 49/50（仅 baseline `kernel.cuda_real_matrix`）✓。
  **server 端到端 conformance 进 ctest（2026-11-09）**：`benchmark/harness/server_parity.py`
  此前只以 unit-test 形式挂在 `benchmark.server-parity`（不加载模型、不起 server），
  端到端模式是手工跑的，所以 focus 的 greedy parity 在**部署的 HTTP 层**没有门。
  新增 ctest entry `benchmark.server-parity-e2e`：用**被测 build 树**
  （`${CMAKE_BINARY_DIR}`）的 server/CLI 跑完整一致性门——server-vs-CLI greedy 流
  （JSON 与 SSE）、prompt-cache 记账、stop/EOS、group sampling、logit processor、
  HTTP 错误契约，以及 interleaving、rejection、telemetry、shutdown 等 leg；ephemeral
  port、`--backend cuda`、`--prompt-tokens 16 --max-new-tokens 8`。实测 **43–47 s**
  （三次运行，含模型加载与数个 server lifetime/CLI 调用），全部 leg pass。`INSTINCT_TEST_MODEL`
  未设置时 harness 自身打印跳过原因并 exit 77（`SKIP_RETURN_CODE 77`），无模型 CI
  保持绿；原 unit 入口不变（0.37 s）。suite 现在 50 项：**49 pass + 唯一 baseline
  `kernel.cuda_real_matrix` 失败**。kernel/模型代码零改动，无 timing 行或 readout
  重跑。
  **wqkv/z 两臂 pair：已定价、未实现（2026-11-09）**：GDN core 的另外两个投影
  （wqkv 10240×5120、z 6144×5120，都是宽 Q4_0 dp4a、plain epilogue）是 focus 里最后
  一对可合的 linear。两个阻塞事实本轮确认：(1) **bench 里根本没有这两臂的计时行**——
  `test_cuda_linear` 的 `gdn wqkv` / `gdn z` 只是 batch-vs-single 的 parity 行（bitwise
  max_abs=0），所以 plan 的 ~0.083 ms/layer 只是从 dp4a gate 行（0.088 ms / 17408 行）
  按 out_dim 折算的估计，≤0.080 的门在补出行之前无法评估；(2) **两臂的 out_dim 不同**
  （10240 vs 6144），alpha/beta 那套“同 out_dim 共 grid”的机制不能照搬：单 launch 需要
  按较大臂铺 grid、跳过小臂多余 block（或平坦 block 索引切分），再加 per-block 的
  (weight, out_dim, output) 选择器；两臂都是 plain epilogue，所以 epilogue 处理简单，
  每 block 算术仍是 dp4a tile ⇒ 两路输出逐位。正确顺序（plan 自己也写）：先补 wqkv/z 的
  单臂与成对计时行、钉住真实 pre-change 值，再写两臂 launch，最后跑 parity + suite。
  **本 issue 到此收线**：focus 的核心 batching 目标已达成（split/combine/prefill
  attention、GDN scan chunked、alpha/beta 融合，readout 在带内或更好），而 wqkv/z 的
  预期收益在扣掉 launch 与 shared 读节省后只有 step 的 ~0.2-0.4%；把它作为记录在案的
  follow-up（上面的两个事实 + 顺序），不再默认 resume。
  **alpha/beta 成对 launch 落地（2026-11-09）**：GDN core body 里 beta 的
  `linear_sigmoid` 与 alpha 的 `linear_softplus_affine` 读同一份 `normed`、同 shape
  (48×5120)、同 prepared `Q4Activation`，只差权重与 epilogue。新增
  `linear_sigmoid_softplus_pair`：窄 F32 路径的 block body 抽成 `row_split_block`
  device 函数后，单矩阵与成对 kernel 共用；成对 kernel 用
  `dim3(out_dim, 2, tokens / Tokens)`，`blockIdx.y` 选 (weight, epilogue, output)——
  **每个 block 的算术与单矩阵 kernel 完全一致 ⇒ 两路输出逐位相同**（`store_epilogue`
  本来就按运行时 `EpilogueArgs` 分支，所以连 epilogue 都不用复制）。窄路径外的形状或
  不足一个 token tile 的 seq 回退到两次 dispatch，结果同样逐位。实测（idle GPU 1）：
  **`f32 alpha+beta pair batch=8 = 0.008 ms/call`（116.3 GB/s）**，而同一 build 的单次
  `f32 alpha/beta` 仍是 0.012 ms（batch 32/64/128 = 0.016/0.019/0.029，与改动前一致）
  —— 一对从 2×0.012 = 0.024 降到 **0.008（-67%）**，一个 decode step 的
  alpha+beta 从 96 次 launch 降到 48 次、约 1.06 ms → ~0.4 ms。门全绿：
  `kernel.cuda_linear`（含其 bitwise 行）、`models.cuda_gdn_block`、
  `models.cuda_real_gdn`、`models.cuda_real_model`（generation parity + batch-vs-single）
  与 48/49 suite。
  **combine 的 4-warp 分块（2026-11-09）**：上一段证明 combine 是**链受限**而非带宽/
  占用率受限（64 步依赖链，每个 split 一次 `exp2f` + 8 个累加 FMA 压在 partials load
  之后），且加 SM 无用。现在改成**一个 128-thread block 管一个 (sequence, head)**、
  `kCombineWarps = 4` 个 warp 各拥有连续的 1/4 split 区间：max 通过 shared 合并
  （max 精确、与顺序无关），每个 warp 在自己 1/4 内按原有 per-split 顺序累加（仍带
  一 split 的取数提前量），最后四个 (sum, acc) 按 warp 序折叠并由 warp 0 写出。所有
  bitwise 契约两侧跑的是同一个 kernel，所以折叠在一个固定函数下（CPU 容差的 split
  检查覆盖重新分组）。实测（idle GPU 1，3 轮 interleaved A/B，每次跑前确认无
  compute apps）：combine 自身 `gpu__time_duration` **11.49/10.85 → 7.23/7.10 µs**；
  端到端 unique-KV 8K/64/b8（部署 deep-8k 格）**336.8 → 313.9 µs（-6.8%）**、
  16K 621.1 → 596.0（-4.0%）、32K 1187.4 → 1166.7（-2.1%），三条都省下约
  **24 µs 的同一绝对量**——即这笔 depth-independent 成本被削掉了约三分之一（端到端
  收益大于 combine 自身时长差，说明旧几何下它在 split 尾部之后的排空也不便宜）。
  **combine 再切一刀：8 warp/head（2026-11-09）**：结构本就对 `kCombineWarps` 通用，
  把它从 4 提到 8（每 warp 8 splits，block 256 threads、merge state 8 slots/8 KB），
  每 warp 的链再减半。实测（idle GPU 1，3 轮 interleaved A/B，每次跑前确认无
  compute apps）：combine 自身 `gpu__time_duration` **7.23/7.10 → 7.04/6.82 µs**，
  unique-KV 8K/64/b8 **313.8 → 311.1 µs（-0.86%，3/3 轮排序一致）**、16K 597.0 →
  594.1（-0.5%）、32K 1160.1 → 1157.9（-0.2%）。收益只有 4-warp 那一轮的十分之一量级，
  说明**链这条杠杆已经用尽**：剩下 ~6.9 µs 基本是 12.3 MB partials 往返的流量加折叠，
  离 ~4-5 µs 的地板不远；再加 warp 只会摊薄流量而不再缩短等待。结论：combine 到此
  为止，除非改 partials 的字节数（例如把 partials 存成 f16 或合并 stats）。
  **把 chunk 系数跨列组共享的设计（2026-11-09，下一步的唯一开口）**：`k_s·k_t` 与
  `k_s·q_t` 与列无关，但一个 head 的四个 32-列组 block 各算一遍（四份重复归约、各自
  付一对 barrier 才能发布）。做法：**把一个 head 的两个列组塞进同一个 256-thread
  block**（8 warps = 2 × 4），于是
  - 列相关的 4 个 partial（`S₀ᵀk_t`、`S₀ᵀq_t`）各由自己的列组按 64 列写成
    `column_sums[2][4][kChunks][32]`；
  - 列无关的 4 个系数 partial（C=2 时是 `k_0·k_1` 与三个 `k_s·q_t`）**只由 group 0 的
    lane 计算**、写进独立的 `shared` 槽；
  - **关键点：不需要额外 barrier** —— 现有的一次 `__syncthreads` 之后，每个 lane 自己
    从 shared 里对 4 个 warp 的系数 partial 做一次 `sum4`（3 次加法）即可，所以两个
    group 共用同一对 barrier，而 group 1 完全省掉那 4 个系数 per-cell FMA；
  - 每 cell 每 token 的算术从 4 → 3 个 FMA（group 0 仍 4、group 1 只 2），shared 从
    4 KB（128-thread block）增至 6 KB（256-thread block），占用率不变（128 regs ×
    256 threads = 32,768 → 2 CTAs = 16 warps，与今天 4 CTAs × 4 warps 相同）。
  映射：`group = threadIdx.x >> 7`、`warp_in_group = (threadIdx.x >> 5) & 3`、
  `lane = threadIdx.x & 31`；grid.x 由 `heads × 4` 改为 `heads × 2`，`kBlockThreads`
  128 → 256。这是 C=4 被否决后记录里唯一剩下的轴（C=2 已把 barrier 收益拿完）。
  **该设计的落点与一个有利事实（2026-11-09 实现轮补充）**：代码落点是三处——
  `gdn_scan_kernel` 的 thread 映射（现在 `column = blockIdx.x * kColumns + lane`、
  `warp = threadIdx.x >> 5`，改为 `group = threadIdx.x >> 7`、
  `warp = (threadIdx.x >> 5) & 3`、`column = (blockIdx.x * 2 + group) * kColumns + lane`）、
  `gdn_scan` 的 `grid.x`（`blocks_per_head` → `(blocks_per_head + 1) / 2`，`kBlockThreads`
  128 → 256）与 `scan_head`/`scan_pairs` 的 shared 布局（列和加 group 维、系数单独一槽）。
  **关键有利事实：这次改动按构造是 bitwise 保持的**——系数由同样的 partial 与同样的
  `sum4` 加法顺序算出，共享只是"少算几遍"而不是"换个算法"，列和本来就按列各算各的；
  所以 group 1 用 group 0 发布的系数与它自己算出来的值**逐位相同**，不需要像 C=2/C=4
  那样重定容差、也不会动 generation parity。这让它的门序列比前几轮便宜：验证等价于
  "test_cuda_gdn_step 的五形状数字与 `4c5a329` 完全相同 + 27B 行包络不变 + suite 48/49"。
  **实现前必须处理的两个细节（2026-11-09，读代码后补充）**：一是 **barrier 必须
  block-uniform**——`valid` 是 `column < value_dim`，两组合并后若一个 block 的 64 列里
  只有前 32 列有效（value_dim 不是 64 的倍数），那么 group 0 的 lane 会进 `scan_pairs`
  （带 `__syncthreads`）、group 1 的 lane 会进 serial 循环（也带 `__syncthreads`），同一
  block 里两组 barrier 分叉 ⇒ **死锁**。所以 pair/chunk 路径必须用**块级**条件门控
  （例如 `(blockIdx.x + 1) * kScanGroups * kColumns <= value_dim` 才走），27B 的
  value_dim = 128 = 2×64 不受影响 ✓。二是 `scan_head` 的 serial 循环里那对
  `partials[kChunks][kColumns]` / `sums[kChunks][kColumns]` 也要加 group 维——否则同一
  block 里两组的 warp 会用相同的 `(chunk, lane)` 互相覆写 ✓。
  这两条加上一轮的三处落点，再加那套便宜门（五形状数字不变、27B 行不变、48/49）就是这条线的完整实现清单；C=2 切片已满足 focus 的 scan 批处理，所以本轮把它作为记录在案的 follow-up 收线（lock 清除，不再默认 resume）。
  **C=2 chunked scan 落地（2026-11-09）**：`scan_pairs` 在守卫
  `kResident && cached && tokens > 1`（恰为 27B 形状的 resident 路径）下把两个 token
  当作一个 chunk：每个 lane 一次算出 8 个 partial（`S₀ᵀk_0`、`S₀ᵀk_1`、`k_0·k_1`、
  `S₀ᵀq_0`、`S₀ᵀq_1`、`k_0·q_0`、`k_0·q_1`、`k_1·q_1`），**共用一次 `__syncthreads`**
  后再 8 次 `sum4`，然后闭式代换 `g_0 = b_0`、`g_1 = b_1 − β_1·a·g_0`（C=2 没有矩阵求解）、
  写两个 out、并按 `S_2 = P_2(S₀ + k_0g_0ᵀ + k_1g_1ᵀ)` 推进 resident cells——**每两个
  token 一对 barrier**，对照 serial 的每 token 两个。奇数尾 token 走原 serial 单步；
  非 resident、非 cached 与全部小形状**仍走原 serial 循环且逐字节不变**（`test_cuda_gdn_step`
  的包络表五形状数字与 `091698f` 完全一致）。实测（idle GPU 1，三次运行）：**128 tokens
  156.5-156.8 → 131.9-132.0 µs（-15.8%）**、**32 tokens 41.1-41.3 → 35.5-35.6（-13.8%）**、
  one-token 行 15.8 / 4.7 不动（走 batch 路径）。27B 形状的包络从 serial 的
  state 6.45e-02 / out 7.94e-03 移到 5.66e-02 / 9.28e-03（同量级，符合"改变结合顺序"的
  预期）。**绑定的 greedy 门通过**：`models.cuda_real_model`（device-vs-CPU 贪心生成 +
  batch-vs-single 逐位 decode）与 `models.cuda_real_gdn` 全绿，全量 27B suite 48/49
  （唯一失败仍是既有 Q5_K `ssm_out`）。C=4/C=8 的扩展仍按记录中的顺序（先小形状包络、
  再 greedy 门）。
  **C=4 扩展的一次空转（2026-11-09，未落地）**：下一轮把 C=2 泛化成 templated
  `scan_chunk<Chunk>`（C=4 时 `kChunkPartials = 2·Chunk + Chunk² = 24` 个 shared
  partial、12 KB/block，`chunk_kk`/`chunk_kq` 三角索引，一次 barrier 服务全部 24 次
  归约，展开的 4×4 前代、out 折叠与 `S_C = P_C(S₀ + Σ k_t g_tᵀ)`，tail 4 → 2 → 1）
  的草稿已写出，但没有干净套用：上一轮 verify 的 `/simplify` 删掉了 `scan_pairs` 的
  未用参数 `state_begin`，草稿的锚点因此失配，本轮没有预算重新对位并跑完门序，于是
  什么都没落。教训不是“别做那次 cleanup”（参数确实该删），而是**草稿必须对着提交后的
  签名**：下一轮先重读 `a07915f` 的 `scan_pairs`，按现在的签名重新锚定，再实例化
  Chunk=4 并跑同一套门（四个非守卫形状逐字节、27B 包络重报、`check_chunked_reference`
  2e-5、`models.cuda_real_model` 的 greedy parity、suite 48/49）。算术本身已在树内
  验证（`check_chunked_reference` 的 C=4 参考），C=2 也证明了机制。
  **C=4 实测输给 C=2，加宽 chunk 这条线关闭（2026-11-09）**：重新对位后把 C=2 泛化成
  templated `scan_chunk<Chunk>`（`kChunkPartials = 2·Chunk + Chunk²` 个 shared
  partial、三角 `chunk_kk`/`chunk_kq` 索引、一次 barrier 服务全部归约、展开的前代、
  out 折叠与 `S_C = P_C(S₀ + Σ_t k_t g_tᵀ)`、tail 4 → 2 → 1）；**Chunk=2 检查点与
  已接受的 `scan_pairs` 逐位一致**（同样的 residual 与 correction 结合序），128
  tokens 129.9-133.1 µs、测试全绿 ✓。然后 C=4 的实测是明确的负结果：**143.0/143.3
  µs（+7.5%）**、32 tokens 38.2/38.4（+7.0%），one-token 行不动。机制：一个 chunk
  需要 `2C + C²` 个 block 归约系数（C=2 是 8、C=4 是 24），每 cell 每 token 的算术从
  **4 → 6 个 FMA**，而 **barrier 预算在两者都是“每 chunk 一对”**——C=2 已经把可拿的
  barrier 收益拿完了，再加 token 只是纯系数成本。所以 C=4/C=8 方向在本 kernel 上
  关闭：chunk 宽度不能再加，除非先把系数本身降下来。**唯一没试过的轴**：现在是每个
  列组各自重算同一批 `k_s·q_t` 系数（一个 head 内 4 个 block 各算一遍）——把这些跨
  列组共享（按 head 级缓存到 shared，或让一个 block 拥有整个 value_dim）才是降低
  系数成本的方向，不是继续加宽 chunk。
  **C=4 的系数无关写法落地（2026-11-10）**：上一段关闭的是"照搬 C=2 的
  `2C + C²` 个系数"的 C=4；这次先降系数再加宽——把 q_t 折进逐 cell 的运行值
  `c_i = S₀,i + Σ_{s≤t} k_s,i g_s`，于是 `out_t = (P_t/√K)·Σ_i q_t,i c_i` 由同一次
  per-cell pass 顺带算出，block 归约从 C=4 的 24 个降到 **10 个**（4 个 `S₀ᵀk_t` +
  6 个 `k_s·k_t`），尾部只剩 4 个 per-chunk out 求和。`scan_quads` 每 4 token 两对
  barrier（C=2 是每 2 token 两对），2/3-token 尾回落到 `scan_pairs` 与它的串行尾，
  `tokens==1` 路径不动，batch 内核与其逐位契约不碰。实测（idle GPU 1，3 次运行）：
  **128 tokens 132.1 → 122.8-123.0 µs（-7.0%）**、32 tokens 35.5 → 33.5（-5.6%）、
  one-token 行不动（4.7 / 15.7-15.9）；全量 27B suite 50/50（`models.cuda_real_gdn`
  与 `models.cuda_real_model` 的 greedy parity、batch-vs-single 全绿）。结论：加宽
  chunk 不是被"必须付 `2C + C²` 个系数"封死的，先降系数、再加宽是可行的一步；
  C=8 在这个写法下未测。

  **chunked WY 形式的代数（2026-11-09，以可执行参考先行验证）**：四轮都卡在"代数没写下来"，
  这轮把它写成可执行代码并验证：单 head、C 个 token，令 P_t 为累计 decay（P_0 = 1）、
  v̂_t = v_t/P_t，则归一化状态 Ŝ_t = S_t/P_t 服从**去 decay 的** delta rule
  Ŝ_t = Ŝ_{t-1} + k_t g_tᵀ、g_t = β_t(v̂_t − Ŝ_{t-1}ᵀk_t)，于是整块只需解一个 C×C
  单位下三角系统 (I+L)g = b，L[t][s] = β_t(k_s·k_t)、b_t = β_t(v̂_t − S₀ᵀk_t)，然后
  out_t = (P_t/√K)(S₀ᵀq_t + Σ_{s≤t}(k_s·q_t)g_s)、S_C = P_C(S₀ + Σ_t k_t g_tᵀ)。
  **L 与输出系数矩阵与列无关**，所以 kernel 里每个 (head, chunk) 只需算一次、所有
  32 列共用——这正是切片可以按列组并行化的原因。
  `test_cuda_gdn_step` 新增 `check_chunked_reference`：在最小形状（key_dim 4 / value_dim 8 /
  C=4）上把上面五步写成 host 代码，与逐 token CPU `gdn_step` 参考比对，**2e-5 容差下通过**
  （`CUDA gdn_step tests passed`）。所以下一步的 CUDA 切片是机械移植，不再是"抱着希望"：
  剩下的是把 L 的 28 个内积用 warp reduce 算出来、每列做 8×8 前代、以及把状态推进写回
  寄存器 cell。
  **odd-token 尾的覆盖（2026-11-09）**：C=2 chunked 路径 `while (t + 1 < tokens)`
  之后把最后一个奇数 token 交给一段"手抄"的 serial 步骤，而此前**没有任何 test 或 bench
  到达它**（`check_scan_envelope` 固定 8 token = 四个 pair；台架行是 1/32/128，全偶数）。
  `test_cuda_gdn_step` 现在跑 **token 矩阵**：四个小形状 × {2,3,5,7,8}（按既有 1e-5 断言）
  与 27B 形状 × {8,3}（只报告）。结果：**44 条包络全部通过，尾步没有故障**——27B 的
  tokens=3（1 pair + 1 tail）state 1.221e-04 / 2.545e-02、out 1.907e-05 / 1.444e-02，
  比 tokens=8 的 5.664e-02 / 1.242e-01 **更小**（积累步数更少），小形状的偶数行与改动前
  逐位相同（partial block tokens 8 state 1.192e-07）。所以按 plan 的约定**不改 kernel**，
  只把覆盖补上；尾步从"手抄且无人测"变成"矩阵里每条形状都有的断言/报告项"。
  **serial GDN scan 的 CPU-vs-GPU 误差包络（2026-11-09，blocked 轮的第一步）**：chunked
  WY form 按构造改变浮点结合顺序，所以在动 kernel 之前先把**当前 serial scan** 的包络量出来
  （`test_cuda_gdn_step` 新增 `check_scan_envelope`：五类形状各跑 8 token，逐 token 与 CPU
  `gdn_step` 参考对照，打印 state/out 的 max_abs 与 max_rel）：

  | 形状 | state max_abs / max_rel | out max_abs / max_rel |
  |---|---|---|
  | partial block | 1.19e-07 / 1.90e-06 | 5.96e-08 / 2.66e-06 |
  | grouped key heads | 1.12e-07 / 9.19e-06 | 8.94e-08 / 1.10e-05 |
  | value_dim cap | 1.19e-07 / 7.03e-05 | 1.19e-07 / 2.85e-03 |
  | partial column group | 2.98e-07 / 3.64e-04 | 1.79e-07 / 2.00e-04 |
  | **27B shape** | **6.45e-02 / 1.22e-01** | **7.94e-03 / 9.46e-03** |

  小形状都在 1e-6 量级，而**部署形状（48 heads / key_dim 128 / value_dim 128）的包络本身
  就已经到 6.4e-2 绝对 / 12% 相对（state）与 7.9e-3 / 0.95%（out）**——也就是说 27B 上
  chunked 形式没有“紧容差”可守，能当门的就是 greedy parity。这张表是下一步 C=8 WY
  transform 的收敛目标（记录，不为它放宽测试），也是本轮唯一落地的东西。
  **prefill 改成 4-warp block（2026-11-09）**：prefill 两个 launcher（tiled 与 rowwise）
  都从 256-thread 改成 **128-thread**（`kPrefillWarpsPerBlock = 4`）：96 registers 下
  128×96 = 12,288 让 **5 CTAs = 20 warps/SM**（256-thread 是 2 CTAs = 16）。但实测
  （idle GPU 1，两轮 interleaved A/B）**只拿到 1.15%**：pinned 128/8192 4237.6/4236.5 →
  **4188.0/4189.5 µs**，128/32768 16902 → 16717（-1.1%）、128/1024 538.9 → 518.2
  （-3.9%）、32/512 143.1 → 139.0（-2.4%）、新增的 q_len=1/8192（串行 decode 形状，
  共用同一个 launcher）4435.3 → 4375.2/4376.4（-1.3%）。也就是说 16 → 20 warps 只换来
  1%：prefill 这一行**不是 resident warps 受限**——它是 1536× 的 L1/L2 重复读、已被
  cache 与每 warp 的串行链决定，plan 的“25% 占用率提升”模型不成立。全部行都略降、
  没有一行回退，所以按“严格 Pareto 改善”保留。
  **prefill 的 2-row query tile（2026-11-09）**：`attention_kernel` 原本一个 warp 管
  一个 (query row, head)，每行都把整段 K/V 重读一遍。新 kernel 让一个 warp 管
  `kPrefillRows` 行连续的 query（同一 head）：每个 key 的 K/V 只 load 一次，喂给因果
  边界仍允许的每一行，每行仍按 key 顺序跑自己的 dot→`softmax_update`，所以 tiled 输出
  与逐行 kernel **bitwise 相等**（`test_cuda_attention` 用 memcmp 对新旧两条路径断言）。
  4 行 tile 实测否决：REG 137 → 14 warps/SM，prefill 行全退（128/8192 9756.8 vs
  8380.8-8519.6、128/1024 +56%、32/512 +247%）；**2 行 tile**（REG 96）在深行大赢
  （**128/8192 4240.6 vs 8380.8-8519.6 = -49%**、128/32768 16914.0 vs 32200-32400 =
  -47%、128/1024 538.5 vs 630 = -15%）但浅行 32/512 因 warp 数腰斩而 +66%，所以按
  与 decode 门同样的“只在不饿死设备时才加深”规则加门：tiled warps ≥ 768 才用 tile，
  否则走保留的 `attention_rowwise_kernel`（REG 70）——32/512 回到 142.6（基线
  142.7-143.0，中性）。serving 侧：implement session 的 `deep-8k` per-request prefill
  原读 299-300 t/s，但 verify 在提交树上复读为 **354.4/344.4/339.7 t/s、decode
  68.5/67.5/67.0 t/s、burst wall 47.8/97.1/195.3 s**（上一 session 51.3/103.3/
  206.2 s）——这块 kernel 收益首次在 serving readout 上可见（prefill +6~9%、wall
  -5~8%），与 decode 侧“台架赢、readout 不见”不同。
  **prefill tile 的寄存器预算也已到顶（2026-11-09 实测并否决）**：按 split 路径的
  经验，把 tiled prefill 的 current/next K/V 从寄存器搬进 per-warp 私有 cp.async
  tile（每 key 一个 group、`wait_prior(1)`、双槽）后：只省 **4 个寄存器**（96 → 92，
  仍是 2 CTAs / 16 warps），shared 却加 33 KB，pinned 行 **4548.3 µs（+7.3%）**、
  32K +7.3%、1K +6%；计划的 fallback `__launch_bounds__(256, 3)` 强压到 80 regs
  但带 **32 B/thread 的 spill**，pinned 行 **7351.9 µs（+73%）**。机制为何不迁移：
  split 路径每个 key 的循环体很长（6 次 dot/shuffle + 3 次 softmax 更新），四个
  prefetch 数组被迫同时存活，所以 staging 能拿回 32 个 float；prefill tile 的每 key
  体只有两行的活，编译器本来就能把 `current = next` 的拷贝重命名掉——计划想回收的
  32 个 float 从来不是 32 个活寄存器，可回收的 4 个不值 staging 的代价。**prefill
  tile 在 96 寄存器 / 2 CTAs 就是它的最优**；剩下的方向只有更宽的行（寄存器已否决）
  或跨 warp 共享 K/V tile（split 路径已测死），都不是预算问题。
  **split kernel 的 block 宽度（2026-11-09）**：私有的 per-warp K/V tile 让每个
  warp 的 register 足迹固定为 96，于是 block 宽度决定这 2048/96 = 21.3 warp 的
  register 尾巴能吃到多少。4 warp/block × 5 CTAs = 20 warps/SM；改成 3 warp 后，
  register 分配粒度把上限压在 **6 CTAs = 18 warps/SM**（不是算术前者的 7 CTAs /
  21 warps），shared 也从 17,408 降到 13,312 B/block。**实测（idle GPU 1，6 轮
  interleaved A/B，每轮换 binary、跑前确认无 compute apps）**：unique-KV
  32K/64/b8 4-warp 1203.0/1203.2/1203.5/1205.2/1207.5（中位 1203.4）→ 3-warp
  1193.4/1194.0/1194.3/1194.4/1195.5/1196.1（中位 1194.2），**-0.76%、6/6 轮排序
  一致**；8K 347.8 → 344.2 µs（-1.0%，5/5）、16K 629.9 → 628.4（-0.24%）。所以这是
  一个稳定但很小的收益，**不是**计划所设想的 occupancy 提升（warps/SM 实际下降
  2），更像是同一 4 KB/warp tile 下每 SM 的 pipe 竞争变小——按实测记录，不按理论
  归因。代价是 8 units 的序列只剩 3/4 的 kv_head pair 同块（co-location 原本值
  ~2.7%），所以这里是扣掉该损失后的净收益。同一轮还否决了 **24 warps 的
  `__launch_bounds__(128, 6)`**：它把 4-warp kernel 压到 80 registers 但带
  **64 B/thread 的 spill**，pinned 行 1315.1/1319.2 µs（+9.3%），spill 的代价远大于
  多出的 4 warps。
  **block 宽度这条杠杆用尽（2026-11-09 实测）**：把 `kSplitWarpsPerBlock` 从 3 提到
  6（192-thread block）后，几何完全按算术落地（REG:96、shared 25,600 B、register 限
  3 CTAs = 18 warps/SM、每 block 3 个完整 kv_head pair），但 pinned 8192/64/b8 unique
  只动 −0.4%（311.0 → 309.8，落在 0.6% 的 session spread 内，没到 1% 的门）；计划
  指定的 fallback（2 warp/block，10 CTAs = 20 warps）反而 314.3/315.4（+1.2%）。
  把四轮数据并排：2/3/4/6 warp = 314.8/311.0/313.8/309.8 µs，总共只差 1.3%，且与
  warp 数、block 数都不单调——block 形状不再是杠杆，这一行已经坐在 memory roof 上
  （与本节早先的判断一致），所以 3-warp 保持。剩下的 depth-independent ~30 µs 不是
  几何问题：combine 已在 ~7 µs 的地板附近，要回答“这些 kernel 优化值多少端到端”
  只能做一次 8K/64/b8 调用的时间线拆解（ncu/nsys 的 per-step 账：split、combine、
  launch 间隙与模型侧其它 kernel），而不是再猜一个 launch 形状；serving readout 仍然
  分辨不出这些 kernel 收益（projection 主导）。
  **lane-contiguous 值所有权被 2-way bank conflict 抵消（2026-11-09 实测并否决）**：
  把 split 路径的值维度改成 lane 连续（lane L 持有 dims [Values*L, Values*(L+1))）
  后，q、warp 私有 K/V tile、per-head partial 写、combine 的读与 out 写都变成
  128-bit（tile 每 key 16 → 4 LSU op，partials/out 8 → 2）；几何不变（REG:96 /
  SHARED:13,312 / LOCAL:0），所有 bitwise 门仍绿。但 8-float 的 lane run 是 32 B
  stride，每个 128-bit shared 读让 lane 0/4 落在同一组 4 个 bank：ncu 同一次
  launch 的 bank conflicts 5,218 → 2,105,227、shared-load wavefronts 2.10M →
  4.20M，正好抵消 tile 的指令收益。实测（3 轮 interleaved 配对）：pinned
  32K/64/b8 unique 1194.0 → 1193.3（0.06%，在 spread 内，门未过）；8K 344.4 →
  333.1（-3.3%）、16K 627.5 → 619.3（-1.3%，各 3/3）；深层 shared-KV 行回归
  32K/64 747.0 → 768.7（+2.9%）、32K/32 1319.1 → 1391.9（+5.5%）、16K/32 +1.9%、
  8K/32 +1.3%。所以 128-bit 收益只在 L2 驻留、指令受限的浅行成立，compute-bound
  深行被 wavefront 翻倍吃掉。**下一步（未做）**：只给 staged tile 的 lane run 做
  12-float（48 B）padding——8-lane 组内 32 个 bank 恰好铺满、无冲突，且仍 16-B
  对齐（cp.async 拷贝条数不变）；把 tile 布局与 q/partials/out 解耦，而不是强迫
  所有访问共用 8-float stride。
  **12-float padded tile 消除了冲突但输在 staging 延迟（2026-11-09 实测并否决）**：
  按上一段的 follow-up，只给 staged tile 的 lane run 做 12-float（48 B）padding，
  q/partials/out 保持 8-float lane-contiguous：`12*L mod 32`（L=0..7）为
  0/12/24/4/16/28/8/20，8-lane 组铺满 32 个 bank；tile 仍 16-B 对齐，每 lane 仍是
  两个 16 B cp.async 拷贝。冲突确实消失：ncu 的 bank conflicts 7,135（strided 基线
  5,218；被否决的 lane-contiguous 是 2,105,227）、shared-load wavefronts 2,104,287
  （基线 2,102,370）；几何 REG:96 / STACK:0 / SHARED:19,456 B/block（18,432 tile +
  1,024）/ 6 CTAs，所有 bitwise 门绿。但每条 split 行都退步 1.5–1.7×：
  32K/64/b8 unique 1194 → 2041.6/2038.6/2044.1、16K 629 → 1016.8/1017.1/1018.4、
  8K 344 → 527.0/527.2/525.8（128/4 17.4 → 33.2、2048/64 92.5 → 148.3），非 split
  行不变。计数器排除了“多干活”：指令 25.56M → 23.21M、shared wavefronts 与
  achieved warps 持平，所以损失是**延迟**——每个 warp 的 cp.async 目标被打散到
  48 B 跨度的槽位，每 key 的拷贝完成变慢，而 `wait_prior(1)` 正是等它；padding 还
  把 tile 的 shared 足迹翻倍（13,312 → 19,456 B/block）没有换回任何东西。这证伪了
  计划的前提“每 lane 仍发同样两个 16 B 拷贝，所以 staging 免费”：条数不变，但落点
  不再跨 lane 合并。结论：staged tile 的 lane run 必须保持连续落点；128-bit 化只能
  用在全局侧（q/partials/out），或接受共享读的冲突；shared tile 的宽访问这条线
  到此为止。
  **ring 深度不是杠杆（2026-11-09 实测）**：把上面的 double-buffer 泛化成 N 槽 ring
  （prologue 预填 N-1 个 key、`__pipeline_wait_prior(N-2)`、用 ring cursor 替掉 buffer
  swap）后逐档实测（idle GPU 1，同 session，pinned 行 32768/64/b8 unique）：已提交的
  2 槽 1203.8/1203.9；3 槽 1261.4（110 regs → 4 CTAs/16 warps）；4 槽 1214.0（counter
  cursor，109 regs）与 1229.5（modulo cursor，108 regs）；5 槽 1222.3（41,984 B/block
  → 3 CTAs/12 warps）。每档都更慢，两个结构性原因：ring cursor 多占 ~13 registers
  （96 → 108-110），96×128 的 5 CTAs（65,536/12,288）在 108-110 下掉到 4 CTAs；每加
  一槽又把私有 tile 翻倍（4 槽 33,792 B/block，ncu 的 shared 上限只有 4 个 block，
  5 个需要 168,960 B）。决定性的对照是把 3 槽用 `__launch_bounds__(128, 5)` 压回
  96 regs（8 B spill）恢复 5 CTAs/20 warps，仍是 1216.5（慢 1%）：这一行不是 1-key
  lookahead 卡住的，加深度不换时间。别再试更深的 ring；~2× issue bound 的根因要
  用 ncu 的 stall/issue 采样定位（把 q 搬进 tile 换第 6 个 CTA 的尝试见下一段，
  同样被否决）。
  **q 搬进 tile 不能换第 6 个 CTA（2026-11-09 实测）**：把每 warp 的 q 从寄存器
  搬进私有 tile（lane-private packed 切片，每个 (unit, split) 填一次，per-key 用
  LDS.128 读；累加顺序不变所以仍 bitwise）后：ptxas 没有把腾出的寄存器还回来
  （REG 仍是 96，ncu 的 register 限仍是 5 CTAs/20 warps），而 q slab 自己占 3 KB/warp
  ——shared 从 17,408 涨到 29,696 B/block，ncu 的 shared 限从 7 掉到 5，绑定约束换了
  位置。per-key q 读是真的：同一次 launch 的 shared-load wavefronts 2.10M → 8.46M
  （4.0×），指令 +2.4%。实测 pinned 行 1257.9（+4.5%）、16K 645.1（+2.6%）、8K 351.2
  （+1.3%），全为退步。结构原因与 block 形状无关：每 lane 24 个 float 正好是
  96 B/thread，即它在 shared 里也正好 3 KB/warp；6 个 4-warp CTA 需要 ≤27.3 KB/block，
  而 2 槽 tile + q slab 已是 29.7 KB。靠省寄存器换占用率到此为止（q 是唯一
  loop-invariant 的 state）；96 regs 下把 block 改成 3-warp 是 65,536/(96×96) =
  7 CTAs = 21 warps/SM（+5%）的一行改动，作为保底候选，而 ~2× issue bound 的根因
  仍需 ncu stall/issue 采样。
  **部署格的 real-weight parity（2026-11-09）**：上面那些 crossing 都是 pattern 数据，
  真实权重此前最深只到一层 seq=2 prefill 加 1 个 append/decode。
  `models.cuda_real_attention` 现在补上部署格本身：8 条 sequence、8191 行
  pattern-filled KV、一个 decode step 走 layer seam（`attention_project` +
  `attention_core_batch` + `attention_out`），与 8 次串行 `full_attention_block`
  逐位比较（memcmp 语义，不是 tolerance）。同一深度下单序列只到 G=2（24×64
  single-head warps → 768 pair warps），8 条序列才到 G=3（24×64×8 = 12288），
  所以这条 case 同时断言 `attention_split_heads_per_warp(...)` 的 3 与 2——G=3
  路径真的被跑到了。守卫有效性用一次 mutation 验过：只对 `HeadsPerWarp == 3` 的
  partial 加 1e-4 相对扰动，新 case 立刻报 not bitwise，旧的 prefill/append 两条
  不受影响。整条 case 约 1.1 GB KV 加 0.3 s，随普通 suite 跑。
  **分派门**（`attention_split_heads_per_warp`，`kAttentionPairMinWarps = 768`）：
  pair 把 warp 数减半，只有 group 缩小后仍有 ≥768 pair warps（96 个 8-warp block）
  时才用 pair。依据（pair vs single 同批测得）：768 pair warps 已中性到更快
  （8192/64 b1 110.2 vs 110.2、16384/64 b1 184.9 vs 187.0、32768/64 b1 335.8 vs
  336.4、2048/32 b2 40.7 vs 44.5、1024/16 b4 35.4 vs 37.3、256/8 b8 21.7 vs 22.2、
  512/8 b8 33.0 vs 34.6 µs）；576 及以下开始变慢（1024/16 b3 35.6 vs 34.5、
  2048/32 b1 40.9 vs 35.4、1024/16 b1 34.8 vs 29.3、128/4 b8 19.7 vs 17.5 µs），
  即 384–576 pair warps 明显亏。batch 8 台架（single → pair）：2048/16 122.9 →
  70.2、2048/32 122.9 → 79.9、4096/32 251.3 → 175.8、4096/16 290.7 → 150.7、
  8192/16 570.1 → 281.0、8192/64 451.2 → 365.1、16384/64 849.3 → 651.2、32768/32
  1673.8 → 1105.1、32768/64 1614.0 → 1234.0 µs。serving 形状：batch 2 / 32K 611.3 →
  340.1（−44%）、16K 330.8 → 188.9（−43%）、8K 181.6 → 112.1（−38%）；batch 1 在
  ≥8192 刚好到门（24×64 single warps = 768 pair），实测中性（32K 335.8 vs 336.4），
  1K/2K 仍在门以下（192–384 pair warps），保持 single。
  **ladder 与门的边界表（2026-11-09）**：这两项是 workflow 里**收益最大的两次改动**
  （都是 policy retune 而非 kernel）：1024–2047 档 16 → 32 splits（deep tier 的整个 decode
  区间 −20%）与 G=3 门重测到 128/1024。但此前只 pinned 三个**档内**点（1025/2048/8193）
  与四个门的 crossing，**没有任何档边界或门阈值 ±1**。现在：
  `models.cuda_real_attention` 用表钉住 `decode_splits` 的每个档边界与其邻居——
  63/64→4、255→4、**256→8**、1023→8、**1024→32**、2047/2048→32、8191→32、
  **8192→64**、8193→64（2048 与 64 都是**档内**点，明确不是 rung）；
  `kernel.cuda_attention` 的 `check_split_policy_table` 钉住 24/4 形状的三层门：
  pair 门槛 1536 single-head warps（=768 pair，1535→G=1、1536/1537→G=2）、triple 的
  聚合门槛 3072（=1024 triple，3071→G=2、3072/3073→G=3）、triple 的每 sequence 门槛
  16 splits（15→G=2、16/17→G=3），外加部署格 {16,3072}/{32,6144}/{64,12288}→G=3 与
  {64,1536}→G=2。全套 suite 48/49、两处 attention 测试均通过，且**没有 kernel 改动**。
  **G=3 的门按 cp.async kernel 重测（2026-11-09）**：原来的 512（每 sequence）/
  4096（group）是在 **cp.async 之前的 kernel** 上测的，那时浅档是 warp-starved，
  结果把**部署 deep tier 的 c=8 格**（1K decode 起 16 splits → 24·16·8 = 3072
  single-head warps）挡在 G=2，让它把每个 kv_head 的 K/V 读三遍。当前 kernel 的浅档
  是**带宽受限**而不是缺 warp（1024/16/b8 移 201 MB / 41.6 µs ≈ 4.8 TB/s，超过 HBM
  roof 的部分由 L2 喂重复读），所以把门降到 **128 / 1024** 后逐格实测：
  **1024/16/b8（部署格）41.7/42.4 → 37.2/37.2 µs（-11.3%，heads_per_warp 2 → 3）**；
  16-split b8 其余档 2048 75.3 → 66.1、4096 142.2 → 125.3、8192 274.7 → 241.6
  （-11~-12%）；**32-split b8 档 -40~-49%**（1024 49.8 → 29.8、2048 91.7 → 49.8、
  4096 176.5 → 90.7、8192 333.5 → 173.3、16384 646.6 → 340.5、32768 1290.4 → 669.6）；
  **64-split b2 档 -13~-15%**（8192 80.7 → 68.7、16384 148.7 → 127.9、32768 284.1 →
  247.3）——旧 kernel 上“64-split b2 在 G=3 下慢 3%”的结论同样失效。没有任何格回退：
  低于新门的格（1024/16 b1/b2/b4、64-split b1）保持原样（25.4/33.0/23.8 等），
  64-split b8 的 unique 行（310.1/594.7/1157.8）在噪声内。`check_split_group_parity`
  的期望档位同步更新为 32-split b4/b16 → G=3，parity 仍 bitwise。
  **ladder 未随 pair 重调**：pair 路径下更少的 split 更快（4096：16 档 150.7 < 32
  档 175.8 < 64 档 217.7；8192：16 档 281.0 < 32 档 311.0 < 64 档 365.1 µs），但
  splits 只能依赖 kv_len 才能保住 batch-vs-single bitwise，而 ladder 是按 single
  路径定的，pair-path 的重调见 OPEN。readout：batch tier c=2/4/8 为
  **2.44–2.57/2.97–2.98/3.90–3.91 req/s（两次 run 的范围）、decode 69.8–70.0 t/s、
  prefill 342.5–344.5 t/s**，与 G=2 时代的 2.49–2.54/2.92–2.96/3.85–3.88 同一噪声
  带（decode 略高）。`batch` tier 是 32-token burst（total ≤64 → splits 4）、1K 的
  `deep` tier 在 c=2/4/8 停在 splits 16 → G=2，两个都够不到 G=3；G=3 的生产格
  （≥8192 keys、batch 8）改由 `deep-8k` 读出（c=8 从 8193 keys 起 decode =
  64 splits × 24 heads × 8 sequences，首读 decode 34.1/34.2/34.2 t/s、prefill
  290.7/300.8/299.2 t/s，见 [19](19-perf-readout.md) 的 8K 读数段），但 decode 的
  group 宽度收益本身仍只有 kernel 台架证据：同一 recipe 下 readout 分辨不出 kernel
  选择（见 [19](19-perf-readout.md) 的 8K 读数段与本节的分派门）。
- `gdn_step(state, q, k, v, gate, beta, heads, key_heads, key_dim, value_dim, out)`：
  batched delta-rule step；value head h 使用 key head `h % key_heads`（匹配 CPU GDN 的
  grouped q/k）；state 是 device `[heads, key_dim, value_dim]` 并原地更新，q/k 是
  `[key_heads, key_dim]`，v/out 是 `[heads, value_dim]`，gate/beta 是 `[heads]`。
  CPU reference 是 per-head；CUDA 把列切成 32 一组、每列再切 4 段 key_dim。
  `gdn_scan` 用同一 kernel 扫完整 chunk（q/k/v/out 支持 stride），但 prefill 仍是
  token-serial。旧实现每个 token 用 shared 广播 per-head 的 decay/update，前后各一次
  `__syncthreads`；现在每个线程自行计算 `expf(gate)`（per-head 均匀），去掉这两次
  barrier：27B 128-token prefill 0.3756 → 0.3716 s（3 次运行中位，340 → 344 t/s），
  nsys 中该 kernel 的 prefill 单层最大 0.673 → 0.605 ms（48 层约 32.3 → 29.0 ms）；
  decode 重测 ~64.9 t/s（3 × 32-step）。microbench（同 shape 48 层）0.669 → 0.599
  ms/layer；per-warp `__shfl_sync` 广播 +0.4%、token loop unroll 2 +1.2%、shared
  prefetch 按 barrier 成本推断仍更慢（未单独测）。把 `expf` 前移到
  `softplus_affine` epilogue 可再省约 3% kernel time（≈0.26% prefill），低于噪声，
  不在本 diff 做。kChunks=8（prefill 0.380 s）与 kColumns=16（0.375–0.377 s）也
  更慢。当时是每列 4 lane 切 key_dim、两次归约用 4-lane shuffle；27B 下 192
  blocks × 128 threads。8-way key split 在 decode kernel-time 实测持平、在 prefill
  更慢；这条 mapping 已被下一条的 warp-per-chunk 取代。`test_cuda_gdn_step` 覆盖
  partial block、partial column group、grouped key heads、value_dim cap 与 27B 形状
  （48 value / 16 key heads，128×128），同时对比 state 与 out（atol/rtol 1e-5）；
  128-token 的 deployed-regime envelope（normalized k、positive beta、长记忆）
  还会打印 max_abs/max_rel 并检查有限性。
  **scan 的 cell+k 缓存、warp-per-chunk 映射与 kernel parameter（2026-11-08）**：
  delta-rule 两遍都读 state，把每 lane 的 `key_dim/kChunks` 个 cell（27B：32）和
  对应的 k 值保留在 register 数组里，第二遍不再读 state 或 k。cached 路径只在
  chunk 恰好满时启用、无 per-cell guard；其他 key_dim 走两遍 loop。两个 kernel
  改成 **warp = key chunk、lane = column**：state 访存从每指令 4 条 128B line
  变成 1 条，k/q 变成广播；跨 warp 的两处归约走 shared（每 token 2 次 barrier；
  去掉中间那次后，下一次 partials 写由 sums 后的 barrier 排序），加法树与旧的
  4-lane shuffle 相同（`(p0+p2)+(p1+p3)`，集中在一个 `sum4`），所以与旧结果逐位
  一致；两个 kernel 的 token 体也合成一个 `scan_head` 共用。serial 实例额外把
  cells 常驻 register（一次 prefill chunk 独占自己的 state 切片，循环结束才写回，
  32/128-token 的 state round-trip 从每 token 一次降到每 launch 一次；batch 实例
  只扫 1 个 token，保持逐 token 写回）。cell+k 缓存由两个 kernel 共用；
  `StatePointers` 按值传参落 local memory 的问题只在 batch kernel，
  `__grid_constant__` 也只作用于它。27B、`DeferSync` 台架（shape 为
  (tokens, batch)）：**(1,8) 56.5 → 15.9–16.1 µs；(1,1) B=1 decode 6.0 → 4.9 µs；
  (32,1)/(128,1) prefill chunk 154.3/594.0 → 41.4/157 µs**（serial 约 3.7×）。
  batch kernel 168 regs / 1024 B smem、serial 128 regs，0 stack、0 spill；
  batch-vs-single 仍逐位；batch kernel 用 `__launch_bounds__(kBlockThreads, 3)`
  钉住 3 CTAs/SM 档。
  `kChunks=8` 与 block 级 shared state tile 在旧 mapping 下测过且更慢；现 mapping
  固定 `kChunks == 4`（归约是 4-way 树），这两项不再适用。serving readout 见
  [20](20-serving-ceiling.md)。
  **chunked WY prefill scan：已 scoping、未落地（2026-11-09）**：`gdn_scan` 仍是
  token-serial（每 token 两次 `__syncthreads`），是 focus 的核心里最后一处 token
  串行；本次复测 27B (128,1) 156.6-157.2 µs、(32,1) 41.1-41.2、(1,8) 15.7-15.9、
  (1,1) 4.6-4.7 µs（plan baseline 155.6/40.8/15.6/4.5-4.8）。chunked WY delta-rule
  按构造改变浮点结合顺序，而验收门要求：先在 `test_cuda_gdn_step` 的五类形状
  （partial block、partial column group、grouped key heads、value_dim cap、27B）上
  量出当前 serial scan 的 CPU-vs-GPU 误差包络，再用 C=8 的 WY 变换对着这个包络
  收敛，最后跑 27B 的 greedy parity（任一 token 漂移即 measured negative 回退）。
  第一轮只完成 scoping、第二轮落地了容差审计（`091698f`：五类形状的 state/out
  max_abs/max_rel 表，27B 状态包络已是 6.45e-2/1.22e-1）、第四轮把代数变成了可执行
  的 2e-5 reference（`16900e5`，`check_chunked_reference`）；第三、第五、第六轮仍未
  写出 kernel，同一个 task 已消耗六轮。第五轮把移植的规格读成了数字：resident scan
  的一个
  block 是 `kChunks = 4` warps × `kColumns = 32` lanes（128 threads），拥有一个
  (head, 完整 32 列组)；每 lane 持 32 个 resident cell 与该 warp 的 k 值，现有
  `kChunks × kColumns` 的 shared partials + `sum4` 正是 chunk 形式需要的一次 block
  归约。所以一个 **C=8** chunk 每 block 的成本是：8 KB shared（8 key 的 k+q）、28 次
  warp 归约（`k_s·k_t`）、8 次 block 归约（`S0ᵀk_t`，走现有 sum4）、36 次输出系数
  （`k_s·q_t`）、每 lane 一次 8×8 前代，最后 out 写回与 resident 折叠
  `S_C = P_C(S0 + Σ_t k_t g_t^T)`——约 70 次归约/chunk，对 serial 的 16 次。所以下一
  轮**先落刻意最小的 C=4 版本**（reference 自己的 chunk 尺寸：6 个 `k·k` + 10 个
  `k·q` 系数走现有 partials/sum4，每 lane 一次 4×4 前代），C=8 作为后续扩展；guard
  只放 **resident + whole-column-group + tokens > 1**（该条件恰是 27B 形状，会选中
  每一个部署 prefill chunk），其余形状、non-resident 路径与 batch 孪生保持 serial
  fallback，generation gate 单独一轮跑。第六轮仍未写出 C=4，但把**最小的 C=2 目标
  写成了算术**：P_1 = d_0、P_2 = d_0 d_1、v̂_t = v_t/P_t，两个 token 的整块是
  a = k_0·k_1、b_t = β_t(v̂_t − S0ᵀk_t)、g_0 = b_0、g_1 = b_1 − β_1 a g_0、
  out_t = (P_t/√K)(S0ᵀq_t + (k_0·q_t)g_0 + [t=1](k_1·q_1)g_1)、
  S_2 = P_2(S0 + k_0 g_0ᵀ + k_1 g_1ᵀ)——每两个 token **8 次 block 归约 + 1 对
  barrier**（走 resident 路径已有的 partials/sum4），对 serial 的每两 token 4 次
  归约 + 4 个 barrier。所以下一轮必须**二选一**、而不是第七次原样 resume：**(1)**
  专门一轮只写 C=2（算术已在上面完整给出），generation parity 作门；**(2)** 由
  developer 授权把这个 task 从 focus 移出、作为独立未来任务归档——focus 文本明确
  包含 GDN scan，所以 (2) 只能由 developer 决定，不能由 loop 自行降级（focus 的
  其余部分已收敛：decode split 1355 → 310 µs、prefill −49%、两个 readout 在带内）。
  六轮的结论是：缺的不是知识，而是一整轮不被切碎的预算。一个未验证的、改结合顺序的
  扫描比不落地更糟，这一点六轮都成立。
- `sigmoid`/`silu`/`softplus`/`mul`/`residual_add`：device 向量 op，一 thread 一元素
  （block 链已改用 linear/rms_norm 的 epilogue；这些 shim 保留为通用 op 并由 test
  覆盖）；
  `out` 可以与任一输入 alias（同 index read-then-write）。`test_cuda_elementwise` 覆盖
  1000 元素（多 block + partial block）、softplus 的 x>20 分支、in-place 与 `out==a` /
  `out==b` alias、invalid arguments，与 CPU reference 对比（atol/rtol 1e-6）。这些 op
  可组合出 GDN gate 与 SwiGLU 的逐元素部分。
- `silu_mul(value, gate, size, out)`：`out[i] = value[i] * silu(gate[i])`；out 可
  alias 任一输入。早期版本用它在 GDN/SwiGLU 里合并 silu + mul；现在 block 链已改用
  `linear_silu_mul` / `rms_norm_silu_mul` 写回融合，shim 保留为通用 op 并由 test 覆盖
  （alias 与 invalid arguments，atol/rtol 1e-6）。
- `softplus_affine(x, bias, scale, rows, cols, out)`：
  `out[r,c] = softplus(x[r,c] + bias[c]) * scale[c]`；out 可 alias x。早期用于 GDN
  alpha；现在由 `linear_softplus_affine` 写回融合，shim 保留为通用 op。测试覆盖
  broadcast、alias 与 invalid arguments（atol/rtol 1e-6）。
- `sigmoid_mul_strided(value, gate, rows, size, gate_stride, out)`：
  `out[r,i] = value[r,i] * sigmoid(gate[r*gate_stride + i])`；value/out 连续，out 可
  alias value。用于 attention output gate：`gate = qg + head_dim`、
  `gate_stride = 2*head_dim`（per-head `[q | gate]`）。这是 attention block 使用的
  bring-up fused op；若后续测量不划算，可退回 strided unary + `mul`。测试覆盖 padded
  gate stride、alias 与 invalid arguments（atol/rtol 1e-6）。
- `l2_normalize_heads(values, rows, groups, dim, stride, eps)`：in-place，每 row 的
  `groups` 个 head 各自 L2 norm；head h 起始于 `values[r*stride + h*dim]`。one block
  per (row, head)；`dim <= blockDim` 时把值留在 register，否则走 strided 两趟。
  `test_cuda_l2_normalize` 覆盖 padded stride、partial warp、`dim > 256` 的 strided
  路径与 invalid arguments，与 CPU 对比（atol/rtol 1e-6）。
- `conv1d(input, window, kernel, tokens, channels, kernel_size, past, out)`：batched
  causal depthwise；input/out 是 `[tokens, channels]`，window 是
  `[kernel_size, channels]` 并原地更新，kernel 是 `[channels, kernel_size]`。input row t
  写入 window row `(past + t) % kernel_size` 后再卷积；每个 thread 独占一个 channel
  顺序扫 token，ring 写读无需 barrier。`conv1d_silu` 是同一 kernel 的 fused epilogue
  变体（`out = silu(conv1d(...))`），GDN 使用它省一次 launch。`test_cuda_conv1d` 覆盖
  ring wrap、跨 ring 复用、partial block、silu 变体与 invalid arguments，同时对比 out
  与更新后的 window（atol/rtol 1e-6）。
- `embedding_lookup(table, type, tokens, count, hidden, out)`：batch row gather；
  tokens 是 device `[count]`，out 是 `[count, hidden]`。token range 由 caller 保证
  （`Model::run` 在 forward 前校验），shim 不做 device-side 检查。除 F32 外，一个 warp
  解一个 quant unit；F32 走专用 row-copy kernel，不要求 hidden 对齐。未知 type 返回
  `Unsupported`，hidden 不整除 unit 返回 `Error`。Q8_0 只由 synthetic parity 覆盖
  （真实 `token_embd` 是 Q4_0）。`test_cuda_embedding` 覆盖六种类型、重复 token、
  invalid/unsupported。
- `argmax_rows(logits, rows, vocab, ids)`：device `[rows, vocab]` → 每行第一个最大值
  （与 host sampler 的 tie-break 相同；`-0.0` 先归一成 `+0.0`，否则 ordered-float 会
  把两个相等的零按大小分开）。每行按 `vocab/(4*threads)` 切成至多 64 个 block 并行
  扫，partial 按 packed key（ordered-float | ~index）用 `max` 归约，再一个 block
  收尾 unpack——一个 block 独占一行的版本台架 220 µs，拆开后
  **13 µs**（8×248320；rows=1 13 µs）。某行任一 logit 非有限时该行写 **-1**
  （caller 只让该行失败，与 host sampler 的逐 row 语义一致）；rows ≤ 256。
  batch decode 与 single-pending 的 greedy tail 都用它把 argmax 留在 device，只回传
  ids；非 greedy 的 batch 仍回传完整 logits。`test_cuda_argmax` 覆盖并列（取第一
  个）、signed zero、负最大值、多行、Inf/NaN→-1 与 invalid args；`test_cuda_real_model`
  对 6 个 batch 场景（single-sequence 即 batch(1)）逐行比对 device id、host argmax 与
  bitwise logits，`test_interleave` 走 CPU fallback。
- `models/qwen3.8-27b/cuda/swiglu_mlp`：device SwiGLU MLP block。`DeviceMlpWeights`
  上传 gate/up/down 三个 `DeviceMatrix` 与 post-attention norm；`DeviceMlpWorkspace`
  在首次 forward 时按 seq lazy reserve（grow-only，更小 seq 复用大 buffer）。组合
  rms_norm → gate linear → up `linear_silu_mul`（写回时乘 `silu(gate)`）→ down
  `linear_residual`（out 可 alias x）。synthetic（Q4_0/Q4_0/Q4_1）与真实 27B `blk.0`（seq=2）parity
  均为 atol/rtol 1e-4；真实 block test 是 manual/local（`INSTINCT_TEST_MODEL` 未设置
  时 skip 77）。
- `models/qwen3.8-27b/cuda/attention`：device full-attention block。
  `DeviceAttentionWeights` 上传 wq/wk/wv/wo 与 attn/q/k norm；`DeviceAttentionState`
  持有 dense `[capacity, kv_dim]` K/V cache，扩容时用 D2D copy 保留 `past` 行；
  `DeviceAttentionWorkspace` 预留 normed/qg/q/attn、cos/sin buffers 与
  decode split-KV 的 partials；
  cos/sin tables 以 `(position, seq, rot, freq_base)` 为 key 缓存在 workspace，16 个
  full-attention layer 共享，每个 chunk 只生成/upload 一次（跨 forward 的预生成仍
  OPEN）。`position` 是 RoPE 起点，默认等于 `past`；MTP draft 传主序列位置而 KV
  cursor 用自己的 `mtp_length`。
  组合 rms_norm → Q|gate projection → K/V 写入 cache → Q strided norm / K contiguous
  norm → RoPE → causal GQA → sigmoid gate → wo `linear_residual`。decode（`seq==1` 且
  `total>=64`）走 split-KV（档位见 `attention_split` 条），partials 在 workspace；
  prefill 仍用 warp-per-(query, head)。synthetic
  seq=3 → append 2 → decode 1（out alias x）与真实 27B full-attention layer=3
  （seq=2）parity 均为 atol/rtol 1e-4；真实 test 是 manual/local（`INSTINCT_TEST_MODEL`
  未设置时 skip 77）。
- `models/qwen3.8-27b/cuda/gdn`：device GDN block。`DeviceGdnWeights` 上传 5 个矩阵 +
  attn_norm/conv1d/dt_bias/a/ssm_norm；`DeviceGdnState` 持有 conv ring window 与
  recurrent state，首次分配时 zero-fill、之后保留；`DeviceGdnWorkspace` 预留
  normed/qkv/convolved/gated/beta/alpha/o。组合 rms_norm → QKV/Z linears → beta
  `linear_sigmoid` / alpha `linear_softplus_affine` → `conv1d_silu` → 合并的 Q/K
  L2 norm（一次 launch）→ `gdn_scan`（一次 launch 扫完整 chunk）→
  `rms_norm_silu_mul`（ssm_norm 写回时乘 `silu(gated)`）→ ssm_out
  `linear_residual`；每层 launch 数从 17 降到 10。
  synthetic prefill/append/decode（out alias x）与真实 27B GDN layer 0（seq=2 + append）
  parity 均为 atol/rtol 1e-4；真实 test 是 manual/local（skip 77）。
- `models/qwen3.8-27b/cuda/model`：full device model assembly。`DeviceModel::load` 把
  embedding、64 个主层的 block 权重、output norm、lm_head 与 MTP block/`eh_proj`/
  norms 全部常驻 device（Q4_0 27B 约 15 GB）；`DeviceModelState` 每层持有
  attention/GDN state，并持有 per-session 的 MLP/attention/GDN workspace、
  hidden/token/logits staging（`forward` 为 const，无 mutable scratch）。block 写
  hidden_b，MLP 写 hidden_a。`forward` 接收 host tokens/logits，内部 H2D/D2H
  staging，host 侧校验 token range；logits 路径把 output norm 后的 h_nextn 留在
  hidden_b 并记录 position stamp，`mtp_decode` 用它做一步 draft（自己的 attention
  state 与 draft KV cache），失败时不推进 `mtp_length`、不标记主 state 失效。
  `save_state`/`restore_state` 用 D2D copy 保存/恢复 GDN window/recurrent；
  h_nextn 只在 `last_hidden_position == length - 1` 时复制 `hidden` 个 float，
  restore 同时回滚 position stamp；length/mtp_length counter 直接回退。
  `forward_all_logits` 用一次多行 norm（暂存 `normed_all`）+ batched head 产出
  [seq, vocab]，h_nextn 从 normed 末行 D2D copy 到 hidden_b；`speculative_step`
  在此之上做 greedy draft/verify（policy 与 host 共用 `greedy_speculative_step`）。
  当前
  save/restore 各发约 97 次 blocking D2D copy（实测 ~0.57 ms），批量/异步方案见
  [11](11-prefill-forward.md) OPEN。失败后 state 标记
  invalid，必须新建 state。支持 chunked prefill 与 decode，`state->length` 是 position
  cursor。真实 27B prefill seq=4 + decode 1 token 与 CPU `Model` 对比，max_abs ≈2e-5
  （测试 tolerance 1e-3）；manual/local（skip 77）。DeviceModel 满足 frontend
  `Session` 的 ModelT 接口，CLI/server 通过 `--backend cpu|cuda` 选择。
- `launch.cuh` 的 `DeferSync` 是 thread-local 的同步域：op shim 默认同步，
  在 guard 内只检查 launch error；最外层 guard 在末尾做一次 stream sync，嵌套 guard
  由外层收尾。block 各自持有 guard（独立调用时块内一次 sync），
  `DeviceModel::forward` 再用外层 guard 把整个 forward 收敛为一次 sync。
- test 的 device allocation 使用 runtime-owned `runtime/cuda/device_buffer`（move-only，
  default stream）；kernel 只收 raw device pointer。allocator/stream 策略仍是 OPEN。
- `runtime/cuda/device_matrix`：owning device matrix descriptor，绑定 `{type, out_dim,
  in_dim}` 与 `DeviceBuffer`；`supports` 只校验 row layout，`upload` 成功后分配新 device
  buffer 并替换内容与 metadata，失败时保留旧内容。kernel 的 shape 约束（如 warp unit
  对齐）仍由 kernel 自己返回。模型级 residency policy（哪些 tensor 常驻、upload 时机）
  仍是 OPEN。
- `test_cuda_real_matrix`（manual/local；`INSTINCT_TEST_MODEL` 未设置时 CTest skip 77）
  覆盖真实 27B 的 Q4_0/Q4_1/Q5_K/Q6_K/F32 矩阵各一：`output.weight`（Q6_K，约
  995 MiB）、`blk.0.ssm_out.weight`（Q5_K，约 21 MiB）、`blk.0.ffn_down.weight`
  （Q4_1，约 50 MiB）、`blk.0.ffn_gate.weight`（Q4_0，约 48 MiB）与
  `blk.0.ssm_alpha.weight`（F32，约 1 MiB）；weight 走 runtime `DeviceMatrix`，与 CPU
  typed `linear` 做 parity。另从 `token_embd.weight` 取 3 个真实 row（Q4_0）组成紧凑
  device table 做 embedding parity，避免整表 682 MiB upload。
  **ladder 按当前 kernel 重测（2026-11-09）**：与 G=3 门同一类陈旧——这张表也是在旧
  kernel 上定的。逐格实测后只动一档：**1024–2047 从 16 改成 32**（部署 `deep` tier 的
  整个 decode 区间）：batch 8 的 1024 行 **37.5 → 30.0 µs（-20%）**，batch 1/2/4 同格
  23.7 → 17.1、25.4 → 21.0、32.8 → 23.6（**-17~-28%**），全档都赢。**8192+ 保持 64**：
  32 splits 在 batch 8 的 unique-KV 行确实更快（8192 310.7 → 301.9、16384 594.5 →
  584.0、32768 1158.0 → 1146.5，-1~-3%），但 batch 1/2/4 下 32 splits 会**掉一档
  共享**（8192 b2：69.5 → 109.0；32768 b1：211.9 → 334.8；b2 249.7 → 410.8，**+35~+64%**），
  超过“任何格回退不得超过 3%”的约束，所以那一档不动。ladder 仍是 **纯 kv_len 函数**
  （≥8192 → 64、≥1024 → 32、≥256 → 8、否则 4），因此 serial/group 两条路径仍选同一
  划分、batch-vs-single 保持 bitwise。实现上把 `decode_splits` 与 `kMaxDecodeSplits`
  移进 `qwen3.8-27b/cuda/attention.h`（单一来源，模型两个 core 与模型级测试共用），
  并在 `models.cuda_real_attention` 里钉住 1025 → 32、8193 → 64。

有序 next steps：

1. 剩余的 device residency policy：`DeviceModel` 已一次 load 全主层权重；allocator/
   stream 与 weight streaming/upload 时机仍 OPEN（binding policy 见
   [11](11-prefill-forward.md) OPEN）。
2. device model 已接入 frontend Session、CLI 与 server（`--backend cpu|cuda`，显式选择
   且不做 fallback）；剩余 multi-session/scheduler 与 fallback policy 归
   [16](16-serving-session.md)/[11](11-prefill-forward.md)。性能分两条：decode 已做
   Q4_0/Q5_K 的 lane mapping 与 model-level 单 sync；当前约 832 launch/token（norm+q8 fusion 后）。pairwise
   epilogue 融合（residual / silu_mul / sigmoid / softplus_affine）已基本用尽，下一步
   先 profile 确认 launch-bound，再评估 CUDA graph capture（需解决 position/workspace
   的 graph 参数更新，见 OPEN）。prefill 已做 8-token weight reuse 与 4-row warp
   tiling，单 warp 内 x 复用与 weight 复用都用满；shared-memory block GEMM 已实测
   无效（见上），继续提升需要减少每 weight 的指令数，即 int8 dp4a 或 tensor-core
   ——两者都会量化 activation。**已决定**：CUDA 主路径改为 int8 dp4a（与其
   llama.cpp 参考同为量化 activation 路径），CPU 继续是 exact-f32 oracle，parity
   口径从 bitwise-ish 1e-4 改为 tolerance，落地细节见 OPEN。profile 显示 Q4_0、Q5_K
   `ssm_out` 与 Q6_K lm_head 的 decode 都已到约 0.9–1 TB/s（约 HBM 的 50%），剩余
   偏低的是 Q4_1 / F32 小矩阵；prefill 由 linear issue 主导，GDN scan/attention 只在
   长 context 显著。Q4_0 的 d/qs plane repack 已实测无收益（见上 (e)），保留 GGUF
   layout；Q5_K prefill 的 lane 化在当前 prefill tile 下仍 spill（K lane 提到
   Tokens=8 已实测 0.82x），行复用也已实测无收益（见上 (f)），不再考虑。prefill 已加 guard-free 8-token weight
   reuse；chunk 余量按 4 → 2 → 1 拆分（4-token half tile、2-token tile、至多一个
   1-token launch）。2-token tile 让 speculative verify 的 2-token forward 只读一遍
   weight（实测 33 ms vs 1-token decode 21 ms）。
   attention decode/GDN prefill 形状另见 OPEN。smoke baseline 见 benchmark README。
3. Q8_0 的 CUDA `linear` 已支持（lane-per-element），synthetic parity 通过；MTP
   binding 与 device draft 已落地（见 [10](10-weight-binding.md) §3、
   [11](11-prefill-forward.md) §4），真实 `nextn.eh_proj` 由 `test_cuda_real_model`
   的 MTP parity 覆盖（CPU↔CUDA max_abs 0.054）。主层 `linear` 类型覆盖完整。
4. 多 session/scheduler 与 device state 的 admission 策略（frontend topic）。

### 11. MMQ / tensor-core linear（decision gate，2026-11-08）

`test_cuda_linear` 的 `check_batch_scaling` 对 gate shape（Q4_0 `17408×5120`）扫
T=1..128（commit 3b0f168 的基线）：

| T | ms/call | 有效带宽（每 call 读一遍 weight） | ms/token |
|---|---|---|---|
| 1 | 0.039 | 1271 GB/s | 0.039 |
| 8 | 0.086 | 584 GB/s | 0.011 |
| 16 | 0.152 | 331 GB/s | 0.009 |
| 32 | 0.284 | 176 GB/s | 0.009 |
| 64 | 0.536 | 94 GB/s | 0.008 |
| 128 | 1.047 | 48 GB/s | 0.008 |

阅读注意：(a) 这块 weight 约 48 MiB，落在 H800 的 ~50 MB L2 内，因此上表的 GB/s
**不是 HBM 读数**，可能 L2-fed/instruction-bound；生产里每个 layer 的 weight 远大于
L2。相对 gate 仍在同一 harness 上比较，但不能把「30% HBM」或「3.3× 到 HBM」当结论；
按同一 weight traffic 的口径，T=128 的上限约 **2.5×**（T=8 的 3.3× 只是单点外推）。
(b) prefill 的 per-call 时间随 tile 数线性增长：kernel 按 8-token tile 重读 weight；
16-token dp4a tile 已复测否决（见 §10 的死路 (g)）。

这条路径此前有两次 negative result：上面 WMMA 的 per-unit shared round-trip（慢
4×），以及更早的 16-token `mma.sync` prefill tile（0.420 s vs dp4a 0.397 s）。本
gate 只在设计形态不同时才重开：per-32-block scale 必须在 **register** 里对每个 unit
的 int32 dot 做一次 fmaf（不做 shared round-trip）；A/B 用 K-chunk（≥128）共享
staging 减少 barrier；tile 至少 M=16 rows × N=8 tokens，B 由 block 内多 warp 共享。
验收：

- (a) 在同一个 `check_batch_scaling` harness 上，T=8 与 T=128 都 ≥ **1.5×** 基线
  （基线 = 上表）；decode B=1/2/4/8 不得回退（≥1.0×）。
- (b) 接进 `linear` 的 Q4_0 路径后，`check_gdn_batch_bitwise` 的 seq=2..8 逐位一致、
  27B batch-vs-single 逐位一致；CPU 参考仍走 tolerance。
- (c) 用编译期开关选择 MMA/dp4a，保留 dp4a fallback；不做运行时 autotune。
- 任一条不过就把 MMQ 记为 rejected，不再投入。

**评估（2026-11-08，gate 未执行）**：§10 (c) 已用同一 `mma.sync.m16n8k32`
形态给出上限；本 gate 的三项改动只回收那版原型的 staging 开销，不改变
sm_90 上 mma.sync 不是满速 tensor-core 路径的事实，1.5× 不可达。结论：
**MMQ 以 mma.sync 形态 deferred**，限于本 H800/sm_90 target；sm_89/sm_120
没有 wgmma、mma.sync 是它们的满速路径，若要在那些 target 上做，必须在各自
硬件上重跑同一 gate。sm_90a 的 wgmma 是唯一能上数倍的路，Hopper-only，
属 [20](20-serving-ceiling.md) Phase 5 的 Tier B/平台决策，不在当前 target 内。

## 明确不做（结构简化）

- 不做 plugin registry / 动态发现
- 不做 per-op 字符串查找
- 不做多设备同时调度
- 不做运行时 autotune
- 不做 kernel plan DSL；plan 只是「符号名 → 实现」的静态表，后续再加
- 不做 C++ 继承式 backend 接口

## Tradeoffs

- 单一 `active_backend` 是全局状态：测试需要显式切换，进程内不能同时用两个 backend。
- `nullptr` 回退是 per-call 分支，成本可忽略；代价是回退不够显式（用计数器/日志弥补）。
- C ABI 一旦发布要稳定；代价是签名演进需要版本化。
- 算子内部不分配内存意味着 `attention` / `gdn_step` 的 scratch 由调用方管理；
  `linear` 不需要 caller 提供的 workspace，但 CUDA kernel 模块持有一个 thread-local
  q8 缓冲，供 `linear` 与 `rms_norm_q4` 共用（§6 的例外）。CUDA attention 的 online softmax 不需要 scratch，decode split-KV
  的 partials 由 block workspace 提供；warp-per-(query, head) 不复用 K/V：prefill 的
  K/V 读取量随 q tile 放大。
- device block composition 的 sync 代价：`DeviceModel::forward` 用外层 `DeferSync`
  把整个 forward 收敛为一次 stream sync；仍有一次 token H2D 与 logits D2H
  （rope 常量表只在 model load upload 一次）。stream policy 仍 OPEN。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 抽象基类 + 虚函数 | 导入上游实现要写子类，成本高于函数表 |
| 字符串 registry（按名字找 kernel） | 每次导入要注册、要查表；符号名在 ABI 已经是契约 |
| kernel plan DSL / 自动调优框架 | 还没有足够多实现需要选择，属于提前设计 |
| 每个后端一套独立 host API | 调用方要感知后端，边界失效 |
| 把 CPU reference 放到 `models/` 或 tests | 违反 I11，且 parity oracle 应属于 kernel |
| decode split-KV 用 intra-block shared-memory combine | 每个 head 的 split warp 必须同 block，split 数受 blockDim 限制；cross-block 保留独立 combine kernel，split 数可随 context 增长，代价是每层一次 ~3 µs 的 combine launch |
| 把 `attention_split` 并入 `attention(..., splits, partials)` | decode-only 约束会退化成注释；C ABI 形状未定，保留两个 shim 让约束留在签名里 |
| GDN state 布局改成 `[head][i2][column][chunk]` | warp-per-chunk mapping 用同样的 warp 内 128B 连续性达到（台架 batch 16.0 µs vs 布局变体的 18.7 µs）；改布局要动 `gdn_step.h` contract 与 CPU reference/state 比对 |
| split attention 去掉 KV prefetch（靠 occupancy 隐藏 load 延迟） | 每个档位都慢于 prefetch（§10：256/8 37.4 vs 22.2、1024/16 70.3 vs 66.2、4096/32 457 vs 250、32768/64 2547 vs 1691 µs） |

## OPEN

- CUDA backend 的 allocator 与 stream 设计（归 runtime）；DeviceModel 目前一次 load
  全部主层权重，更大模型/多 session 的 weight streaming 与 upload 时机仍未定。
  `DeferSync` 的 stream ownership 也是 OPEN：当前 thread-local + legacy default
  stream，multi-session/stream policy 落地时要显式传 stream/context。
- greedy decode tail 的剩余 host 路径：库级 `Session::step()`/`run_once`
  （max_batch=1）仍回传 logits 并在 host sampling；prefill 的最后一个 logits row
  也仍走 host（每请求一次）。driver 的 `run_batch` 已全部接 device argmax。
  `argmax_rows` 的 partials 是 kernel 内的 thread-local workspace（同 q8 workspace），
  未纳入 runtime allocator / CUDA graph 的固定地址迁移。
- CUDA `linear` 的 tail 已按 4 → 2 → 1 拆分：2-token tail 走一个 tile（一次 weight
  pass），3-token = 2+1。speculative 仍未转正，吞吐与归因见
  [11](11-prefill-forward.md) §4；CPU linear tile 见
  [15](15-attention-gdn-quantized-views.md) OPEN。
- CUDA dp4a 的覆盖面：Q4_0、Q4_1 与 Q5_K 的 prefill/decode 全部走 dp4a
  （Q5_K 于 2026-11-08 统一，Q4_1 于 2026-11-17 通过 shared q4 tile + min term
  接入，128-token parity max_abs 0.4385；见 §10 复测）。
  Q6_K/lm_head 的 int8 activation 与 padded weight repack 都已实测并否决（见
  [13](13-lm-head-quantized.md)）。
- q8 workspace 的所有权/生命周期：目前是 kernel 模块内的 thread-local scratch
  （`q8_workspace.cuh`），rms_norm 的 fusion 与 per-call 路径共用；随 runtime allocator
  迁移（CUDA graph capture 需要固定地址）未定。
- CUDA attention 的 prefill K/V 复用：warp-per-(query, head) 在 `q_len>1` 时重复读
  K/V；长 prompt 的 flash-attention style tiling 仍 OPEN。decode 的 per-key 延迟已用
  KV prefetch 与 split 档位压低（§10）；自适应 split 未做，2 q-heads per warp 已落地
  （§10，门控在 ≥768 pair warps），block 级 shared KV staging + cp.async 已实测
  否决（共享内存版 pinned 行 +76%，见 §10 的 unit-minor 段；co-residency 已由
  unit-minor 映射落地）。27B
  的 GQA 是 24 q-heads / 4 kv-heads：G=3 之后同一 kv_head 的 K/V 仍被 2 个 warp 各读
  一份（2×）。**G=6 已实测并否决（2026-11-09）**：整个 kv_head（6 q-heads）一个
  warp 在 head_dim 256 下需要 134 个 live float/thread（48 acc + 48 q + 32 K/V
  prefetch + 6 scores），超过 2 blocks/SM 的 128-register 预算，nvcc 出 178 regs、
  occupancy 由 16 降到 8 warps/SM；unique-KV 32K/64/b8 为 1582.8 µs（同 session
  G=3 对照 1394.3 µs，慢 13.5%），shared-KV 行慢 40–57%，没有 gate 格获胜（tier 与
  parity crossing 都实现后回退，无代码落地）。1× K/V 不能再靠加大 G 或 shared-memory
  staging：co-residency 已由 unit-minor 映射落地（§10），去重本身只值 ~3%，这一行是
  warp-latency bound；若要继续追，需要不增加 barrier/LSU 重复的形态（warp 间寄存器
  reuse 或 copy 与计算重叠），是否值得未定。split ladder 也需要按
  pair/triple 路径重调（更少的 split 更快，见 §10），而重调与 “splits 只依赖 kv_len”
  的 batch-vs-single bitwise 约束冲突，两者如何取舍 OPEN。更深的接缝是 (splits, G)
  这个 tuple 目前由两层各自贪心：model 按深度定 splits、kernel 按 group 形状定 G，
  而 G 不影响结果、splits 才影响 bitwise，所以把两者收进同一个 decode-plan 函数
  （kernel 侧接收 rung hint，或 model 侧传 G hint）是下一步的可行方向。32K 档 64 对 32 的 ≤1% 差异是在共享 K/V 台架上测的，
  serving 的 8× unique KV 下是否仍成立未测（差异本身在噪声内，ladder 不依赖它）。
  split partials 的 grow 仍走 `reserve` 的 D2D copy（scratch 内容已死）；若 admission
  resize 在 serving 可测，可改成不保内容的 allocate。KV f16 已实测否决（§10 的死路
  (h)）：容量收益要等 half2 per-key 路径落地后再评估，q8 同理需先证明
  bandwidth-bound。
- GDN prefill 形状：`gdn_scan` 与 batched `conv1d` 都按 token 串行。`gdn_scan` 的
  local 变体（更宽 key split、列数、per-warp 广播）已实测出局；cell cache 之后
  `gdn_scan` 在 128-token prefill 的 share 按台架折算约 5–6%（cache 前 8.5%；
  不是 trace 复读，与 20 的 trace share 分母不同）。token
  维度的 chunked/WY delta rule 或 parallel scan 是下一个改动，但排在 linear/MMQ
  之后，且会改变浮点结合顺序、需重跑 `test_cuda_gdn_step` 的 atol/rtol。
  conv1d 的 token 并行是独立且更简单的改动。elementwise `softplus_affine` shim 仅
  保留为通用 op（GDN 已用 linear epilogue）。
- strided shim（`rms_norm_strided` / `sigmoid_mul_strided` / `gdn_scan`）与已决定的
  contiguous `ik_*` ABI 的映射：ABI 落地时加 view/stride，还是 block 侧 compact。
- attention/gdn_step/gdn_scan 的 C ABI 形状：CPU attention 需要 kv_len scratch、
  gdn_step 是 per-head + scratch；CUDA attention 的 prefill 用 online softmax 无
  scratch，decode split-KV 需要 partials scratch；GDN 用带 strides 的 batched scan
  且无 scratch。
- fused op（`linear_residual` / `linear_silu_mul` / `linear_sigmoid` /
  `linear_softplus_affine` / `rms_norm_silu_mul` / `rms_norm_q4`）如何进入 §2 的 C ABI：
  独立 `ik_*` 符号，还是给 `ik_linear` / `ik_rms_norm` 加 epilogue 参数？`rms_norm_q4`
  有第二个输出（q8 workspace handle），无法用 epilogue 参数表达，是必须单独符号的
  case。当前只在 internal shim。
- decode 已约 832 launch/token（norm+q8 fusion 后），pairwise 融合的边际收益约 2 µs/launch；若 profile 确认
  launch-bound，CUDA graph capture 或 persistent kernel 是下一层，需要先解决
  position/workspace 变化对 graph 的参数更新（见 [11](11-prefill-forward.md)）。
- C ABI 的版本化方式：符号前缀 `ik_v1_*`，还是单独的版本查询符号？

**decode split ladder 的 64 rung 下探到 4096 keys（2026-11-21）**：`decode_splits`
原本 8192+ 才用 64 splits、1024-8191 用 32；深行实测显示单/双序列强烈偏好 64（8192
keys 的 b1 行 211.9 vs 334.8 µs，+58%；b2 249.7 vs 410.8，+64%），只有 b8 偏好 32
约 3%（310.7 vs 300.7）。published readout 与 tuning 的 decode 都是单请求、4K decode
跑在 4097-4112 keys（原 32 rung）上，所以把 64 rung 的起点移到 4096：ladder 仍是纯
kv_len 函数（serial/group 同一 partition，batch-vs-single 逐位，real_attention 的
8-sequence group 解码逐位通过），pins 改为 4095→32 / 4096→64 / 8193→64。实测
tuning ctx-4096 **decode median 68.057 → 69.058 t/s（+1.47%，reps 69.14/69.12/69.03/
68.96/69.06）**，prefill median 1590.54 → 1591.47（控制项在带内）；b8 的 ~3% 代价
按记录接受。

**prefill key-split rung 的分级步：28672 → 30720 keys（2026-11-25）**：
`kAttentionPrefillSplitMaxKeys` 从 28672 提到 30720，32K prompt 的 16 个深 chunk
（kv_len 28672..30592）改走已有的 4-way key split，最深的 17 个 chunk（30720..32768，
~4 s）继续留在 unsplit tiled kernel 作为 32K decode 前的 cool tail，split 窗口在
~38 s 结束。只有 bound 与它所在的 route predicate 改动，split kernel、row-indexed
partials、fixed-order combine 与 grow-only scratch 都与 bound 无关。机制行
（`test_cuda_attention`，idle GPU 1，两棵树一致）：**128/30720 直接 split 12079.8 /
12102.7 vs 同形状 unsplit 14998.5 / 15014.9 µs/call = 0.805x / 0.806x（门 ≤0.90x）**，
128/28672 现走 split（11267.9 / 11289.5 µs）；one-split 输出与 tiled kernel 逐位相同，
4-way 的 max_abs 1.74e-5 仍在深桶记录的 5e-5 包络内；route pins 为
28672/30719→split、30720/32768→unsplit。deployed standard tier（build-cuda-croqtile）：
ctx-32768 prefill median **782.59 t/s vs 779.36 baseline（+0.41%）**，但本轮三 rep 跑在
66/72/75 °C 而 baseline 在 63/70/73 °C；同 session 的 clean-vs-changed 4 对
interleaved A/B 全部为正（+3.00/+1.68/+0.30/+0.61%，中位 +1.14%），按温度对齐后
changed 在 clean 曲线上方约 1%，所以该 0.09% 的绝对值缺口归因于 session 温度而非
机制。decode 四格均在 baseline 的 99.5% 以上（63.66/75.20/78.16/79.84 t/s），peak
device bytes 不变；1K/4K/128 prefill 与 decode 的代码路径在 [28672, 30720) 之外的
输入上与该常量无关，其读数差异为 session 噪声。

**prefill key-split rung 的分级步：30720 → 32000 keys（2026-11-26）**：
`kAttentionPrefillSplitMaxKeys` 从 30720 提到 32000，32K prompt 的 10 个深 chunk
（kv_len 30720..31872）改走已有的 4-way key split，最深的 7 个 chunk（32000..32768，
~1.8 s）继续留在 unsplit tiled kernel 作为 32K decode 前的 cool window，split 窗口在
~39 s 结束。上一轮全尾路线（bound 32769，iter-71）实测 32K decode -1.65%，本轮按该记录
预注册的形状分段推进：只把 17 个 tail chunk 中的 10 个加热，留下 7 个 chunk 的 cool
window。只有 bound 与它所在的 route predicate 改动，split kernel、row-indexed
partials、fixed-order combine 与 grow-only scratch 都与 bound 无关。机制行
（`test_cuda_attention`，idle GPU 1，两棵树一致）：**128/32000 直接 split 11593.5 /
11592.7 vs 同形状 unsplit 14971.2 / 14973.1 µs/call = 0.774x（门 ≤0.90x）**，
128/31872 现走 split（11542.8 / 11542.9 µs），128/30720 现走 split（11125.5 /
11130.1 µs）；one-split 输出与 tiled kernel 逐位相同，4-way 的 max_abs 1.84e-5 仍在
深桶记录的 5e-5 包络内；route pins 为 30719/30720/31872→split、32000/32768→unsplit。
deployed standard tier（build-cuda-croqtile，verify session，idle GPU 1 首格 40 °C）：
ctx-32768 prefill median **830.37 t/s vs plan baseline 824.66（+0.69%，reps 849.13/
830.37/818.48）**，32K decode 63.29 vs 63.17；decode 四格与 128/4096 prefill 均在
baseline 的 99.5% 以上（78.87/77.33/74.59/63.29 与 2232.40/2035.18），peak device
bytes 不变。1K prefill 2334.24 比 99.5% 下限低 0.02%（0.56 t/s），其路由与
[30720, 32000) 无关。同 session 的 clean-vs-changed 4 对 interleaved A/B（clean CLI
由 668cf42 的 detached worktree 构建）：ctx-32768 prefill 对差 -1.20/+1.60/+0.40/
+0.87%，中位 **+0.63%**；同 pair 的 32K decode 中位 -0.12%（门 ≥-0.5%），1K prefill
中位 -0.01%（无回归）。exchange rate：10 个 routed chunk 换 +0.63% prefill 与
-0.12% decode，远优于 iter-71 全尾路线的 +1.35%/-1.65%。replicate session 读
828.30（+0.44%），32K decode 仍 ≥99.5%；1K/4K 的短格随 session 温度在 ±0.6% 内漂移，
为 session 噪声而非常量作用域内的回归。
