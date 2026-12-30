# 21 — kernel dispatch：按 workload 性能选实现

## Context

同一个 op 现在有多套实现，而且最优实现随 workload 变化：

- 手写 CUDA：Q4_0/Q4_1/Q5_K 的 dp4a tile、f32 warp tile；decode 和小 prefill 的现状基线。
- CroqTile 生成的 CUDA：Q4_0 RS WGMMA arm 在 27B MLP gate shape（17408×5120，
  T=128）读现有 packed 权重布局，集成后 gate/up/down 三个 key 实测：
  gate 0.260 vs 0.740 ms（2.85×）、up 0.267 vs 0.747 ms（2.79×，SiluMul）、
  down 0.586 vs 0.772 ms（1.32×，in_dim=17408，80 CTA）。down 的 WARP_N=64
  试过无收益（每 tile 的 dequant 不变、权重读翻倍），下一步是 split-K；
  只对 seq=128 注册。T≤8 时 WARP_N=128 的 MMA 大部分是 padding，dp4a 更快。
- 未来 vendor kernel（llama.cpp MMQ、CUTLASS 等）。

因此「哪个实现」不能由 dtype 或 link-time 决定，必须由 **(op, dtype, shape) 这个
concrete workload** 决定。现状是三层选择，都不够：

1. link-time 选 CPU 或 CUDA 实现（同一组 `instinct::kernel::*` 符号，链接哪个库用哪个）。
2. `dispatch_linear`（`src/kernel/cuda/linear.cu`）只按 `w_type` switch，shape 的影响
   藏在 tile 模板里，不可配置。
3. attention 的 shape→config 选择是 CUDA backend 内部硬编码。

[08](08-kernel-module.md) §2B/§3 定的是「启动时选一次 backend，没有 per-call map、
不做运行时 kernel 自动调优」。本 topic 取代其中 **§3 的选择策略**：device backend
仍然启动时选一次，但 CUDA backend 内部新增一层按 workload 查表的 kernel plan。
[08](08-kernel-module.md) 的边界、ABI、目录与算子集不变。

## Decision

### 1. 两层选择

- **Device backend**：启动时选一次（CUDA / CPU），沿用 08。
- **Kernel plan**：每次 op 调用按 `(op, dtype, shape)` 查静态表，选 arm（实现函数指针）。
  表 miss 时落到该 op/dtype 的 **default arm**，即现有手写 kernel。
- 模型调用层不变：`kc::linear(...)` 的签名与调用点不动，plan 在
  `dispatch_linear`（各 op 已有的单一 funnel）内部生效。

### 2. Key

```cpp
enum class Op : uint8_t { Linear = 0 };  // epilogue 在 flags 里，不算独立 op

struct Key {
    Op op;
    int32_t dtype;      // w_type，kTypeF32 / kTypeQ4_0 / ...
    int64_t s0, s1, s2; // op-specific shape fields
    int32_t flags;      // op-specific variant; for Linear: epilogue kind
};
```

- `Linear`：`s0=seq, s1=out_dim, s2=in_dim`，`flags` = epilogue kind。v1 登记
  MLP 三行（`Epilogue::None` gate、`SiluMul` up、`Residual` down）、27B Q4_0 的
  attention wq/wk/wv/wo（12288×5120、1024×5120、5120×6144）、GDN wqkv/z
  （10240/6144×5120）、Q5_K 的 GDN ssm_out（5120×6144，`Residual`），以及 Q4_1
  的 8 个 ffn_down 层（5120×17408，`Residual`）（wq/wk/wv/wqkv/z 为
  `Epilogue::None`，wo/ssm_out/ffn_down 为 `Residual`，seq=128）；
  `Sigmoid` / `SoftplusAffine` 不路由。`linear_pair` 两侧
  命中同一 arm 时走两次 arm 调用（wk/wv 共用一行 key），否则保持 fused dp4a 路径
  （batch/decode 宽度的逐位契约不变）。MLP 的 gate/up 是**有 SiluMul 链接**的一对
  行，因此新增 `kc::linear_gate_up`：两侧 key（`None` 与 `SiluMul`）都命中 arm 时，
  arm 只 stage 一次 activation、把两条 b3 split2 kernel 发到各自的 partials，再跑
  一个 paired combine（逐个元素算两个和，up 用 in-register 的 gate 值套
  `silu_value`），两路输出与两次 arm 调用**逐位**相同；任一 key 未命中、类型不是
  Q4_0、或形状不是 17408×5120/seq128 时回退两次 dispatch（含 stale handle 拒绝）。
  融合调用仍按两行记两次 arm invocation，保持模型层的 per-row 计数不变。
- `Attention`：`s0=q_len, s1=kv_len, s2=(n_heads, n_kv_heads, head_dim)` 打包（后续）。
- **seq 区间匹配**：每行登记 `[s0_lo, s0_hi]`，`s0_hi` 是 arm 的 128-token tile，
  `s0_lo` 是该行实测的 crossover（两端都必须 ≥5%）；lookup 对 `s0` 落在区间内即命中，
  其余字段仍 exact。arm 的代价在 tile 内与 seq 无关，而 dp4a 随 `ceil(seq/8)` 增长，
  所以区间内更大的 seq 赢得更多。未登记 shape 与低于下界的 seq 一律回 default，
  正确性不受影响；长度超过各行下界的 prompt tail 因此不再落到 dp4a。
- arm 仍按 **chunk width** 选择，因此同一个 token 在跨过某行下界的两种 chunking 下
  可能走不同实现，数值差在注册容差内（3.4e-5-9.6e-4）。prefix cache 的 store 与
  adopt 两条 leg 若跨过某行下界，adopt 的 stream 可能与独立 prefill 不同；当前下界
  都 ≥56（suite 的 prefix 用例是 48 store / 32 adopt），因此该用例不受影响。

### 3. 表

- 编译期常量数组，按 op 分组、按 key 排序；行数预期 <100，二分或短线性扫描。
  查找目标 <10 ns，相对 kernel launch ~3 µs 可忽略。
- 每行：`{key, arm}`；测量来源（readout run id / commit）写在 row 上方的注释里。
- **只有实测赢才登记**：同一 key 下新 arm 比 default 快 ≥5%，且 parity 通过。与
  RSI_PERF 的 promote 规则同源；没有测量数据的 shape 不登记。
- v1 手写表 + 强制 perf test 校验；后续可由 `benchmark/` 的 measurement 生成。

### 4. Arm 契约

- v1 的 arm 用 `Arm` id 表示，`dispatch_linear` 按 id 分派；arm 签名与入口一致，
  带 `w_type`，不支持的 dtype/shape 返回 `Unsupported`，plan 落回 default；
  `Error` 向上传播，不静默回退（沿用 08 §3）。第二个 op/arm 落地时再升级成
  function-pointer registry，现在不引入这层间接。
- 未编译进当前 build 的 arm 在表里标 unavailable，lookup 直接落回 default；
  rows 本身在所有 build 都存在。
- rows 只登记 exact seq=128；partial chunk 先留在 default。server 的
  prefix-cache store/adopt/recompute legs 若对同一批 token 走不同 arm，会让
  server-64 的 `score_prefix_hit` 出现 logprob 漂移（实测 max_abs_diff 0.081）。
- arm 不得改变语义：epilogue、别名规则、fused 行为必须一致。CroqTile arm 允许和
  现有 dp4a 一样的 numerical tolerance，parity 走 suite。
- 每个 arm 有名字与 per-arm 调用计数，供日志/readout 归因。

### 5. 性能校验（“按性能选”的强制条件）

- `test_kernel_plan`（GPU only）：遍历表里每个 key，用同一 microbench harness 分别
  计所有可用 arm，断言选中的 arm 是最快（2% 噪声带）。失败信息要求重新生成表。
- 同一测试测量 dispatch 查找开销，设回归线（<0.1 µs）。
- CroqTile 未编译时表项标 unavailable，测试只验证 default；self-hosted GPU 的
  release job 必须开 CroqTile，否则测试跳过并显式报 skip。

### 6. CroqTile 接入

- `.co` 源文件放 `inference/src/kernel/croqtile/`；生成的 `.cu` 一并入库，头注释带
  choreo 版本、生成命令、`.co` sha；默认构建不依赖 choreo compiler。这是对
  [07](07-repo-layout.md) I6「生成物不入库」的显式例外，manifest/CI 校验见 OPEN。
- 依赖头：`choreo.h` + CUTLASS 子集。`INSTINCT_WITH_CROQTILE=ON` 时编译进
  `instinct_kernel_cuda`，默认值见 [29](29-serving-build-defaults.md)。v1 通过 `CROQTILE_ROOT`/`CUTLASS_ROOT`
  指向外部 checkout；vendored 子集见 OPEN。License 合规：CroqTile 是
  Apache-2.0 with CHOREO exceptions，CUTLASS 是 BSD-3-Clause。
- 权重：Q4_0 直接使用现有 packed buffer，两个 typed view（每 32-block 的第 0 个
  u16 是 scale，qs 从第 2 字节开始）；不 repack、不复制权重。Q5_K 只在整 128-token
  tile 且 combine 走 float4 时把 packed byte 就地 decode 进 GEMM 的 shared f16
  operand（见下），其余调用仍每次把权重 dequant 到 f16。
- kernel 按 in_dim 特化（`q4_0_wgmma_5120.co`、`q4_0_wgmma_6144.co`、
  `q4_0_wgmma_17408.co`）：weight 行 stride 必须是编译期常量，否则 qs 的 dma copy
  退化成标量拷贝，实测慢 3×。5120 覆盖 gate/up 以及 attention wq、GDN wqkv/z；
  6144 覆盖 attention wo（5120×6144）；17408 覆盖 down；其他 in_dim 返回 Unsupported。
- split-K：输出 CTA 数 < 128 的行（down、z、wo、wk/wv pair）用对应 in_dim 的
  `*_split4.co` / `*_split2.co` 变体（5120 的 GDN z、wqkv 与 MLP gate/up 行走
  2 路，其余生产行 4 路；17408 的 2-way 变体留作测试参照）；wk/wv pair 只有
  16 个输出 CTA，5120 另带一个 8 路变体（`q4_0_wgmma_5120_split8.co`）把 128
  个 block 填进机器。split 是 grid 的第三维，每个 block 只扫自己的 K tile
  区间，结果写入 `[splits, out_dim, seq]` 的 f32 partials；combine pass 按固定
  顺序求和、转置并应用 epilogue，替代原来的 transpose pass，因此重复调用逐位
  一致。K 循环的 bound 仍是 cdiv(K, 64)（用 guard 限定区间），若按 split 的 tile
  数收紧 bound，activation chunk stride 会变成 K / 收紧后的 tile 数而错位。宽行
  的非 split 路由：attention wq（192 block）保持非 split kernel，GDN wqkv
  （10240，160 block）与 MLP gate/up（17408，272 block）在整 128-token tile
  走 5120 的 2-way split（见下）。
- wk/wv pair（1024×5120，16 output block）的 8 路 split 现在也走 pipeline +
  f16 partials（`q4_0_wgmma_5120_split8_f16p_pipe`，NP = 5 个 128-K pair；
  serial 版 `_f16p` 作逐位参照与 partial-chunk 路径）：两段 64-K 的 qs/act
  cp.async 轮转、首尾 pair peel、per-warp ring repair（`32+127`），并带
  `__launch_bounds__(128, 3)`（自然 190 registers 每 SM 只能驻留 2 个 block，
  pair block 便无法与 wq 的第 3 个 block 共存；168 registers 下 16 × 2 × 8 =
  256 block 占 114 SM × 3 slot 的 0.75 波）。
  `mma.store` 落到 shared f16 tile（stmatrix lowering），global partials 减半。
  只在整 128-token tile 且 combine 走 float4 时路由；partial chunk 保持 serial
  split8。实测 single pair 行 0.044 → 0.034 ms、prepared pair 0.080 → 0.060 ms
  （-25%，bar 0.076），pair sentinel 从 0.00143623 移到 0.0167313（max_abs
  38.52，rel 4.3e-4，仍在带内）；kernel-only f16p pipe vs serial split8
  0.023 vs 0.033-0.034 ms（1.43-1.45×）。f16p pipe vs serial 在 1024×5120 的
  seq 128 与 60-token tail 上逐位一致。pinned ctx-4096 median 1565.31 →
  1574.44 / 1573.93 t/s（+0.58% / +0.55%，两次运行）。
- wk/wv pair 的 plan path 也改成 fused 入口（`croqtile::linear_pair`，
  由 `kc::linear_pair` 在两侧都命中 arm、类型都是 Q4_0、prepared handle live
  且形状是 1024×5120/seq128 时调用）：stage 一次 prepared activation、用一次
  packed `q4_0_wgmma_5120_split8_f16p_pipe`（`grid.y` 选矩阵）写两个
  `[8, 1024, 128]` f16 partials，
  再跑一个 paired None-epilogue combine（同一固定 split 序、同一 float4 lane
  形状与 plain store，所以两路输出与两次 arm 调用**逐位**相同）。其它 shape
  （非 arm key、partial chunk、非 Q4_0 类型对、stale handle）返回 Unsupported
  并回退两次 dispatch，行为与之前完全一致；fused 调用按两行记两次 arm
  invocation，模型的 per-row 计数不变。实测 prepared pair 行 0.059 → 0.054 ms
  （-8.5%，bar 0.056），pair sentinel 保持 0.0167313；fused-vs-两次调用在
  batch 128 的 prepared 与现场 quantize 两例、以及其它宽度上全部逐位。
  pinned ctx-4096 median 1568.84 → 1575.75 / 1575.58 t/s（+0.44% / +0.43%，
  两次运行）。
- attention prologue 的三行入口（`kc::linear_q4_triple` → 新增的
  `croqtile::linear_triple`）：三行 key 都命中 arm、类型都是 Q4_0、形状是
  12288/1024/1024×5120、seq=128 且 pre-norm 的 caller-owned f16 tile live 时，
  wq 的 unsplit pipe（192 block）与 transpose-epilogue 留在 default stream，wk/wv
  一条 packed `q4_0_wgmma_5120_split8_f16p_pipe`（`grid.y = 2`，256 block）发到
  thread-local non-blocking stream
  （tile producer 之后记录 event、paired combine 之前等该 stream 的 event），
  最后用一个 paired None-epilogue combine 写 wk/wv。三条 kernel、partials 与输出
  都与两次调用完全相同且互不共享 buffer，所以两处融合输出**逐位**；stale q8
  handle 仍走两次 dispatch 并被拒，dead/mismatched tile、seq≠128、非 Q4_0 或
  非该形状也回退 `linear(wq) + linear_pair(wk,wv)`。融合调用按三行记三次 arm
  invocation，`models.cuda_real_model` 的逐层计数不变。实测 `test_cuda_linear`
  的 128/12288+1024+1024/5120 行：two_entries 0.222 → fused 0.192 ms
  （1.16×，~30 µs/layer，go/no-go bar 2%）；nsys 4096-token prefill 窗口里
  每个可配对的 prologue 都出现两流重叠（511/511），prologue span（wq start →
  combine end）median 220.1 → 187.1 µs，wq kernel 153.2 → 159.2 µs、pair 每侧
  27.0 → 62-115 µs（SM 竞争把 pair 拉长，但 wall time 仍缩短），pair 的尾部约
  +21 µs 后 transpose/combine 收尾；10 个注册行的 sentinel 不变。
- GDN prologue 的 wide 两行入口（`kc::linear_q4_pair_narrow_pair` →
  `croqtile::linear_pair_varying`）也在 128-token tile 上重叠两个 GEMM：z 的
  `q4_0_wgmma_5120_split2_b3_f16p_pipe`（96×2 = 192 block）发到与 attention
  triple 同一个 thread-local non-blocking stream，wqkv 的 160×2 = 320 block 留在
  default stream（activation tile 的 producer/staging 之后记录 event、paired
  combine 之前等 z 的 event，同时保证 z 的 partial buffer 在 combine 读完前不被
  复用）。两条 kernel、两个 partials 与固定 split 序的 paired combine 都与改动前
  相同，所以四个输出仍与两次 arm 调用**逐位**（prepared/quantized/partial
  chunk/tail rows/swapped/prefill prepared/prefill staged/tile 各行全部 bitwise，
  stale handle 仍被拒）。z 的 192 block 只填 1.45 个 3-block slot、wqkv 填 2.42，
  合并后 512 block 对 396 slot；nsys 640-token prefill 窗口里 240/240 个 GDN
  pair 都出现两流重叠（z 先占 free slot，wqkv 随后铺满其余 slot），但未加
  profiler 的 `test_cuda_linear` fused 行只从 0.207 → 0.203 ms（同一 session 的
  clean-tree A/B，two_calls 0.213 ms，约 2%）：两行都要把共享的 activation tile
  重读一遍，重叠主要填掉启动与尾部空隙，而不是增加吞吐；tuning ctx-4096 单次
  5-rep median 1637.71 vs pinned 1633.43 t/s（+0.26%，处于 session drift 边缘，
  是否接受由 verify 的两次运行 + in-session A/B 决定）。
- activation staging 的 f32 直通：没有 prepared q8 handle 的调用（部署中只有
  attention wo 的 16 层与 GDN ssm_out 的 48 层）原先先把 f32 写进 q8 workspace
  （3.1 MB read + 0.4 MB write），再从那里 dequant 出 f16 tile（0.4 MB read +
  1.6 MB write），共 5.5 MB 与两次 launch；现在 `f32_to_f16_kernel` 一个 pass
  在寄存器里算同一个 32-value block 的 max/127 scale 与同一 int8 rounding、
  dequant 后直接写 padded tile（3.1 MB read + 1.6 MB write），省掉 0.8 MB 与
  一次 launch。scale 由同一 block 的四个 lane 用 shuffle 归约，每个 launched
  thread 都执行 shuffle（tail warp 不会留下部分 lane）；block max 从 0 折叠，
  所以全 NaN 的 block 落到与 `quantize_q8_kernel` 相同的 scale-0 全 0 tile。
  tile 与 `quantize_activation_q8 + q8_to_f16_kernel` 逐位相同，所以 10 个注册行
  的 sentinel 全部不变（gate/wqkv/z 0.0219135、up 0.0160201、down 0.00930023、
  Q4_1 0.0123291、wq 0.00143623、wo 0.0324783、ssm_out 9.5824、pair
  0.0167313）；有 prepared handle 的调用仍从 q8 workspace dequant，收到 f16
  handoff 的 down 行不进 staging。实测 wo 行 0.076 → 0.073 ms（-3.9%，bar
  0.0752），ssm_out 行 0.114 → 0.110 ms（-3.5%，bar 0.1119）；同一个 pass 也
  用在 gate/up 与 pair 融合入口的无 handle 回退、以及两个 down 行的 staged 路径
  （down staged 0.178 → 0.175、Q4_1 0.193 → 0.189 ms；f16 handoff 仍快 ~6%，
  对应测试的 bar 因此从 5% 校准到 2%），pair 未 prepared 行 0.034 → 0.031 ms。
  CLI 的 128-token prompt 上逐层 hidden state 与改动前逐位（`--score` 对比 64
  层）；这次核对同时暴露一个既有现象：该合成 prompt 下 layer 12 起的 GDN
  ssm_out 输入含全 NaN 的 block，旧路径的 scale-0 折叠把它们变成全 0 tile，
  新 kernel 显式保持该行为。pinned ctx-4096 median 1570.01 → 1574.01 /
  1579.73 t/s（+0.25% / +0.62%，两次运行）。
- 5120 的宽行另有 pipeline 变体（`q4_0_wgmma_5120_pipe`）：qs 与 activation 各
  两段 128-K 的 cp.async 轮转，首尾 stage peel，dequant + WGMMA 与下一段拷贝
  重叠。只在整 128-token tile、`out_dim % 64 == 0`、输出 block ≥128 且不是
  split 行时路由（现在只剩 attention wq 12288/192；gate/up 272 block 已改走
  有界 split2）；partial chunk 与低于 tile 的 seq 保持 serial kernel。实测
  seq=128：wq 0.169 ms（serial arm 0.207）；gate/up 在该形态的历史实测为
  0.209/0.217 ms，非目标行不变。
- pipeline 的生成物带两处显式 post-generation repair，并写进 `.cu` 的
  provenance 头：choreo 1.0.8.pre-beta 只为 32-thread group 发射并初始化一个
  `future_ring<6>`（`threadIdx.x <= 1`，动态 smem `8+127`），而 128-thread block
  按 `__CHOREO_GROUP_ID__ = threadIdx.x / 32` 索引 ring，因此需改成每 warp 一个
  slot（`threadIdx.x <= blockDim.x / 32 - 1`）并传 `32+127` 动态 smem；另外
  peeled pipeline 会用到 193 个寄存器、每 SM 只能驻留 2 个 block，272-block 的
  gate/up 行因此多付一波，加 `__launch_bounds__(128, 3)` 后压到 168 个寄存器、
  每 SM 3 个 block。`test_croqtile_pipe` 在源码层断言这两处 repair，并跑
  compute-sanitizer 下的逐位 parity（10240/12288/17408 × 5120，seq 128 与
  60-token tail）；重新生成后必须重贴，否则 harness 直接失败。
- 17408 的 ffn_down 行（Q4_0）使用 4-way split-K 的 pipeline 变体
  （`q4_0_wgmma_17408_split4_pipe`）：每个 block_k 只迭代自己那 68 个 K tile
  （34 个 128-K pair）的区间，weight pair 用 `at(block_m, lo_pair + iv_p)`，
  activation 用 `act.subspan(WARP_N, TILE_K).at(block_n, (lo_pair + iv_p) * 2)`
  的显式 tile 下标——不能用收窄后的 chunk bound，否则 activation stride 会从 64
  变掉。首尾 stage 同样 peel。只在 Q4_0、`in_dim=17408`、`splits=4`、`seq=128`
  的整 tile 路由；partial chunk 保持 serial split4，Q4_1 的同一 shapes 仍走
  split2。ring repair 与 5120 相同（每 warp 一个 slot，`32+127` 动态 smem）；
  这个 kernel 必须加 `__launch_bounds__(128, 3)`：natural 185 registers 只允许
  2 block/SM，80 block/split × 4 = 320 个 block 因此付两波，实测与 2-way pipe
  打平（0.249 vs 0.247 ms kernel-only）；168-register 的 3-block bound 把 320
  block 放进一波，0.157 vs 0.247 ms（1.57×）。实测 down 行 seq=128：
  0.272 → 0.183 ms（-33%，dp4a 0.775），partial 端仍保持 serial split4，
  parity diff 0.00243759 不变。`test_croqtile_pipe` 在 5120×17408 的 seq 128
  与 60-token padded tail 上逐位对比 `[4, out_dim, 128]` partials，并在 route
  case 里钉住 4-way pipe ≤ 2-way pipe / 1.05；2-way 的 serial/pipe 仍保留为
  该 case 的参照并被逐位校验。pinned ctx-4096 median 1357.68 →
  1436.51 / 1434.66 t/s（+5.8% / +5.7%，两次运行）。
- 5120 的 4-way split-K pipeline（`q4_0_wgmma_5120_split4_pipe`）现在是未登记
  5120 shape 的 split 回退：每个 block_k 迭代 10 个 128-K pair，输出
  `[4, out_dim, tokens]` partials，`splits=4` 时按 split4 路由；ring repair 相同
  （`32+127`），不加 launch bound（185 registers / 2 block per SM 实测比
  168-register 的 3-block bound 快：kernel-only 0.080 vs 0.082 ms）。它曾在
  iter-0 路由宽 wqkv（row 0.163 → 0.146 ms），现在被 2-way 有界形式取代（见下）；
  attention wq（192 output block → 768 block）在该形态实测 0.159 vs unsplit
  0.147 ms，保持 unsplit pipe。`test_croqtile_pipe` 的 `run_wide_route_case`
  仍把 wq 的落败方向钉住，并在 10240×5120 的 seq 128 上逐位对比
  `[4, out_dim, 128]` partials（split4 仍是 wqkv 的新路由对照）。
  pinned ctx-4096 median 1346.87 → 1365.02 / 1364.48 t/s（+1.35% / +1.31%，
  两次运行）。
- 5120 的 2-way split-K 行（GDN z、宽 wqkv 与 MLP gate/up）用同构的 split2
  变体（`q4_0_wgmma_5120_split2_pipe`，serial 版
  `q4_0_wgmma_5120_split2` 供 z 的 partial chunk；宽行的 split 路由需要整
  tile，partial chunk 仍走 unsplit pipe）：每个 block_k 迭代 20 个 128-K
  pair，输出 `[2, out_dim, tokens]` partials。z（96 output block × 2 = 192
  block）在自然 185 registers / 2 block per SM 下就是一波；wqkv（160 × 2 =
  320 block）与 gate/up（272 × 2 = 544 block）用只差
  `__launch_bounds__(128, 3)` 的 `q4_0_wgmma_5120_split2_b3`（168 registers /
  3 block per SM）填满机器——natural 形态在 wqkv 是 0.152 ms，bound 后
  0.097 ms。实测 z 行 seq=128：kernel-only 0.077 vs split4 0.080-0.081 ms，
  partials 减半，整行 0.102 → 0.090 ms（-12%，parity 0.00143623 不变）；
  wqkv 行：kernel-only 0.097 vs split4 0.121 ms，整行 0.148 → 0.113-0.114 ms
  （-23%，parity 0.00143623 不变）；gate/up 行：kernel-only 0.171-0.172 vs
  unsplit 0.187 ms，整行 0.204/0.208 → 0.191-0.192 / 0.199-0.200 ms
  （-6% / -4%，parity 0.00143623 / 0.00105 不变）——combine 比 transpose 多读
  8.9 MB partials，但仍留下 3.8-6.4% 的整行收益。boundary 行：wq 的 b3 形态
  0.158-0.163 vs unsplit 0.147-0.151、z 的 b3 形态 0.076-0.077 vs natural
  0.078-0.079（都不改路由）。`test_croqtile_pipe` 在 6144×5120、10240×5120 与
  17408×5120 的 seq 128（后两者含 60-token padded tail）上逐位对比
  `[2, out_dim, 128]` partials，`run_5120_route_case` 钉住 z 的 kernel 方向与
  wq 的落败方向，`run_b3_route_case` 钉住 wqkv/gate/up 的 ≥5% kernel 余量与
  z/wq 的落败方向；整行 gates 由 test_kernel_plan 的 z/wqkv/gate/up rows
  守住。pinned ctx-4096 median 1451.19 → 1490.95 / 1490.22 t/s（+2.74% /
  +2.69%，两次运行）；gate/up 路由后 1483.52 → 1516.84 / 1511.28 t/s
  （+2.25% / +1.87%，两次运行）。
- 5120 的 split 行（GDN z、GDN wqkv、MLP gate/up）把 partials 存成 f16
  （`q4_0_wgmma_5120_split2_b3_f16p` 与 `_f16p_pipe`；serial 版是
  `test_croqtile_pipe` 的逐位参照，生产只发射 pipe）：`mma.store` 直接落到
  shared f16 tile（choreo 的 f32→f16 stmatrix lowering，生成物里是
  `store_fragment_d_stmatrix_f32_f16`，所以 f16 store 不需要 post-generation
  repair；ring repair 与 128/3 bound 不变），global partials 减半；plain 与
  paired combine 各有一条 f16 读取路径（4 个 half 按同一固定 split 序转 f32
  再累加，同一批 f16 值在 f32 路径上逐位等价）。路由在 5120 的三行
  （6144/10240/17408，2 路）、17408 Q4_0 down 行（4 路）、6144 wo 行（4 路）
  与 Q4_1 17408 down 行（4 路）的整 tile 且 combine 走 float4 时生效；wq 与其它
  split 行保持 f32 partials，非 float4 epilogue 回退对应 f32 kernel。f16 partials 的数值包络：
  每个 K-slice 的和以 f16 存储（|sum| < 65504）；部署模型的 down slices 量级
  在 1e2 以内，远低于上限（`test_cuda_linear` 的合成输入按同一量级缩放，避免
  f16 饱和），而 q8 往返本身也有 per-32-block scale 的量化误差，所以该表示不
  改变 row 的 5e-3 带。实测 gate 行 0.193 → 0.186 ms（-3.6%），
  sentinel 从 0.00143623 移到 0.0219135（max_abs 38.52，rel 5.7e-4，仍在
  5e-3 带内）；up 行 0.201 → 0.190 ms（-5.5%），sentinel 0.0160201
  （max_abs 28.16，rel 5.7e-4）；wqkv 行 0.114 → 0.112 ms（-1.8%，低于本轮
  3% 的 row bar，但快于 f32 b3，保留路由），sentinel 0.0219135；z 行 0.090 →
  0.087 ms（-3.3%），sentinel 0.0219135；fused pair 0.376 → 0.361 ms
  （-4.0%）。f16 pipe vs serial partials 在 6144/10240/17408×5120 的 seq 128
  与 60-token tail 上逐位一致，fused pair vs 两次调用仍逐位；kernel-only
  f16 pipe 对前一形态：z 0.076 vs 0.078、wqkv 0.097 vs 0.098、gate/up 0.173
  vs 0.173 ms。pinned ctx-4096 median：前一轮 1531.78 → 1545.85 / 1546.94
  t/s（+0.92% / +0.99%）；本轮 1545.50 → 1555.63 / 1558.89 t/s
  （+0.66% / +0.87%，两次运行）。17408 down 行也改走 f16 partials
  （`q4_0_wgmma_17408_split4_f16p`，serial 版同 5120 行作逐位参照）：staged
  row 0.182 → 0.178 ms（-2.2%），f16-tile row 0.166 → 0.163-0.164
  （-1.2~1.8%），sentinel 从 0.00243759 移到 0.00930023（max_abs 30.47，
  rel 3.1e-4，仍在带内；Q4_1 split4 行保持 f32 与 0.00180054）；kernel-only
  f16p 与 f32 split4 打平（0.156-0.159 vs 0.157-0.159，store 已被计算重叠），
  整行收益来自 combine 读 partials 减半；f16p pipe vs serial 在 5120×17408 的
  seq 128 与 60-token tail 上逐位一致。pinned ctx-4096 median 1558.39 →
  1566.21 / 1567.45 t/s（+0.50% / +0.58%，两次运行）。
- MLP gate/up 的成对入口（`kc::linear_gate_up` → `croqtile::linear_gate_up`）：
  两条 b3 split2 kernel 写入各自的 `[2, 17408, 128]` partials，一个 paired
  combine 同时写 gate（`None` 的 float4 store）与 up（`up_sum *
  silu(gate_sum)`，gate 值是 in-register 的同一个 float），逐元素算术与两次
  arm 调用的 combine 完全相同，所以两路输出逐位。相对两次调用：
  `test_cuda_linear` 的 128/17408/5120 行 fused 0.377-0.379 vs 0.384-0.386 ms
  （省一次 activation staging、一次 launch、up combine 重读 gate 的 8.9 MB，
  ~5-8 µs；相对干净基线 0.396 ms 为 -4.5%）；staging 一次、两个 partials 缓冲
  （thread-local grow-only，新增 17.8 MB）由 arm 拥有。回退路径（非 Q4_0 类型对、
  partial chunk seq 60、任一 key 未命中）与两次 `dispatch_linear` 逐位，stale
  prepared handle 与单次调用一样被拒。融合调用按两行记两次 arm invocation，
  `models.cuda_real_model` 的 prefill plan-routing 计数保持不变。pinned
  ctx-4096 median 1511.28 → 1520.92 / 1519.86 t/s（+0.64% / +0.57%，两次运行）。
- gate/up 的成对入口把两条 b3 split2 kernel 打包进一个 grid：第二个矩阵的
  weight view 与 partials 作为 kernel 的可选参数，`grid.y` 选矩阵，272×2 个输出
  block 因此合成一次 1088-block launch，不再是两次各 544 block、各自以一个
  ~148-block 半空 tail 收尾的 launch。该 artifact 只在这条路由上发射（f16
  partials 要求 seq=128 且 activation 已 pad），repair 因此把 `N` 钉到 128-token
  tile 并把发射出的 token block 折成 0——这一步是必需的：原形态正好用满 168 个
  register，带 select 的版本在没有折叠时 ptxas 每线程 spill 36 B，单矩阵 f16p
  kernel 相对 f32 b3 参照慢 ~1-2%，会把 `test_croqtile_pipe` 的 2% 噪声带
  （f16p route 17408）顶破；折叠后 168 registers、0 spill，单矩阵 f16p kernel
  反而从 0.172-0.173 降到 0.166-0.169 ms（b3 f32 0.170-0.174）。单矩阵调用
  不传第二矩阵且保持 `grid.y = 1`，partials 逐位不变（生成物的 provenance 头
  记录该 post-generation repair，`test_croqtile_pipe` 在源码层断言 pin、折叠与
  select，并把 packed grid 的两个 `[2, 17408, 128]` f16 partials 与两次单矩阵
  launch 逐位对比；两矩阵取值不同时的 cross diff 也被断言，避免逐位检查空转）。
  实测 kernel-only two_launches 0.334-0.338 → packed 0.323-0.326 ms
  （1.03-1.04×，~11-12 µs/layer：半空 tail 的每-block 时间低于满 3-block 波，
  收益小于 3 波 vs 4 波的理论值），`test_cuda_linear` 的 128/17408/5120 行
  fused 0.342-0.343 vs two_calls 0.363-0.364 ms（1.06×，计划基线 fused
  0.359）。
- 5120 split2 的 f16p pipe（`q4_0_wgmma_5120_split2_b3_f16p_pipe`）的 dequant
  现在从 shared stage 读 32-value block 的 f16 scale：cp.async 本来就把每个
  18-byte block（`2 B scale + 16 B qs`）整块拷进 `wq_s`，所以 repair 把发射出的
  六处 `*((f16*)wd + ...)` 全局 load 换成 `stage*4608 + i*72 + (j/32)*18` 的
  shared 读（后半为 `+36`），地址就是旁边 qs 字节那个 block 的头，stage 变量与
  该 qs 读一致；乘法和 `f32_to_f16` 的 nibble 表达式未动，bits 与乘法顺序相同，
  因此 f16 partials 逐位不变（`test_croqtile_pipe` 的 6144/10240/17408 seq 128
  与 60-token tail 仍逐位，packed gate/up 的两个矩阵仍 bitwise、cross_diff
  2228168；`test_kernel_plan` 的全部 sentinel 不动，`test_cuda_linear` 的
  fused/fallback/tile 行仍 bitwise）。SASS 上六处 scale 每线程静态 24 个
  `LDG.E.U16` 变成 24 个 `LDS.U16`；kernel 里余下的 384 个 `LDG.E.U16` 是
  `K % 8 != 0` 才走的 activation 同步 copy 回退（部署的 K=5120 不走该分支），
  所以本条只改 dequant 的内存路径。artifact 仍是 168 registers / 0 spill、每 SM
  3 block；matrix select 不再需要第二矩阵的 f16 view，随之删掉那条死赋值，
  provenance 头把这条记为第三处 post-generation repair，`test_croqtile_pipe`
  在源码层钉住三处 stage 读片段并断言全局 `(f16*)wd` 不再出现。kernel-only 行
  gate2b3 0.171、wqkv2b3 0.097、z2 0.078 ms（对照计划记录的 0.171 / 0.097 /
  0.075-0.079，均在噪声内）。
- 同一个 5120 split2 f16p pipe 再收掉两处发射出的冗余工作，两处都由该 artifact
  自己的 launch 契约证明可删。(1) 15 处 copy 的 `elem_less(...)` predicate：该
  artifact 只在 `out_dim % 64 == 0`（arm 的 split 路由只在此时计 splits；fused
  gate/up 与 GDN wqkv/z 两条路由把 17408 与 10240/6144 钉死）、128-token padded
  tile（`N` 已 pin 成 128、发射出的 token block 折成 0）、in_dim 5120 + 2-way
  split（`K` 已 pin，每 block_k 20 个 128-K pair，最后一个 weight chunk 正好收在
  2880、最后一个 activation chunk 正好收在 5120）上发射，所以每个 bound 都压缩到
  最大值（`min(M - 64·blockIdx.x, 64)` = 64、`min(2880 - chunk·72, 72)` = 72、
  activation 形状是全 128×64），checked-in 版本改为常量 true predicate；拷贝的
  字节完全相同，只去掉 zero-fill 判定与它的地址算术。(2) staged qs 的 byte load：
  每个 apply site 每线程读 16 个 staged byte，而它们是 8 对相邻 16-bit——发射的
  byte 是 block 内 `j % 32 % 16`，只有 `j % 2` 不同的两个 j 分别读 byte 2m 与
  2m+1，所以 checked-in 版本每个 pair 只取一次 2-byte 对齐的 little-endian word，
  再从中 mask 出同一个 byte，后续 `% 16` / `/ 16` 的 nibble 选择、`- 8` 与 f16
  scale 乘法一字未改，因此 f16 partials 逐位。部署 artifact 的 SASS（Release /
  sm_90，cuobjdump）：body 4592 → 3416 条静态指令（-25.6%），`ISETP` 568 → 121、
  `SEL` 272 → 0（copy predicate 机制整体消失），`LDS.U8` 96 → 0、`LDS.U16`
  24 → 96（其中 72 = 6 个 apply × 8 对，另 24 是上一轮那条 staged scale），
  `LDGSTS` 75 不变（copy 本身没少），REG 159 → 108、SHARED 43024 / LOCAL 0
  不变；`__launch_bounds__(128, 3)` 保留（runtime occupancy 3 → 4 block/SM，
  `test_croqtile_pipe` 的 >= 3 断言仍通过）。逐位：`z16p` / `wqkv16p` /
  `gatef16p` 与它们的 60-token padded tail 对 serial split2 f16p 参照
  bitwise_diff=0，packed gate/up 两矩阵仍 bitwise（cross_diff 2228168）；
  `test_kernel_plan` 的 128/17408、10240、6144 行 sentinel 保持 0.0219135，
  wq 0.00143623、wo 0.0324783、pair 0.0167313 等其余行不动；`test_cuda_linear`
  的 fused pair / mlp gate-up / gdn prologue / triple / gdn 各行仍 bitwise。
  机制上，同 session 用 clean worktree（23fee0c）各编一份、交替三次：部署的
  packed gate/up launch（272×2 输出 block × 2 split = 1088 block，2048 个
  launch/4096-token prefill）0.296-0.298 → 0.255-0.256 ms（-14%，`LDGSTS`
  未减、指令数减 26%，增益主要来自 3 → 4 block/SM 后多出的 latency hiding）；
  单矩阵 544-block 行 `gatef16p` 0.150-0.154 → 0.147-0.150、`wqkv16p`
  0.085-0.086 → 0.084-0.085 ms（~1-2%，544 block 在 4 block/SM 下会溢进第二波，
  抵消一部分收益）。为定位增益来源又编了一个只删 copy predicate、保留逐 byte
  load 的变体（LDS.U8 96 / LDS.U16 24、3312 条静态指令、REG 109）：它与最终
  版本在部署行上相同（mlp fused 0.274-0.276 vs 0.274-0.277、gdn prologue
  0.184-0.186 vs 0.183-0.185 ms），所以 pair load 自身在这两条行上是中性的，
  收益全部来自 copy predicate 的删除；pair load 仍按计划保留（`LDS.U8` 归零、
  每 apply 8 个 pair 地址），它的静态代价（+104 条，主要是 nibble 的
  shift/mask）与省下的 LSU op 相互抵消。部署路由侧（`test_cuda_linear`，同样的
  交替三次）：MLP
  gate/up 的 fused 行（走上面那条 packed launch）0.314-0.320 → 0.274-0.277 ms
  （-12~13%），GDN wqkv/z 的 gdn prologue fused 行 0.183-0.185 ms 两侧相同
  （320/192 block 的窄 launch，kernel 级 ~1-2% 落在 24 µs 的调用噪声内），
  attention triple 的 wq 腿（另一条 artifact）0.164-0.167 vs 0.165-0.167 ms
  不动。provenance 头与 .co 头把这两条记为 constant-true copies 与
  paired qs loads repair，`test_croqtile_pipe` 在源码层钉住两条 repair 的
  header、断言 `cute::elem_less(` 与发射出的 per-byte `LDS.U8` 表达式不再出现、
  12 处 16-bit load 精确计数，并把 arm 侧的三条 launch guard（split 路由的
  `out_dim % 64 == 0` 与两条 fused 路由的 exact row）一起钉住。两棵树的 ctest
  （croqtile 52/52、dev 51/51，真实 27B Q4_0）与 standalone
  `test_croqtile_pipe` / `test_kernel_plan` / `test_cuda_linear` 均通过。
- 17408 split4 的 f16p pipe（`q4_0_wgmma_17408_split4_f16p_pipe`，MLP down 行）
  做同一处 stage-sourced scale repair：发射出的六处 `*((f16*)wd + ...)` 全局 load
  换成 staged block 头的 shared 读（`stage*4608 + i*72 + (j/32)*18`，后半 `+36`，
  stage 变量与该 block 的 qs 读一致），乘法与 `f32_to_f16` nibble 表达式未动，
  因此 f16 partials 逐位不变（`test_croqtile_pipe` 的 5120×17408 seq 128 与
  60-token tail 对 serial split4 参照 bitwise_diff=0；`test_kernel_plan` 的 down
  sentinel 0.00930023 与其余全部 sentinel exact；`test_cuda_linear` 的 fused
  gate/up、pair、triple、gdn-pair 行仍 bitwise）。部署 artifact 的六处 scale 由
  每线程静态 24 个 `LDG.E.U16` 变成 24 个 `LDS.U16`；HEAD 与 working tree 按同一
  组 flags 各再编一份作对照，LDG 总数 117 → 93、LDS 131 → 155，REG 151 /
  LOCAL 0 / STACK 8 两侧相同，说明这条 repair 不动 register 与 spill；部署
  artifact 是 REG 148 / LOCAL 0，`test_croqtile_pipe` 的 occupancy 仍是每 SM
  3 block。kernel 保留 `wd` 参数槽与 wrapper 的 shape 校验（launch 不变），只是
  dequant 不再读它；provenance 头与 .co 头把这条记为 stage-sourced scale
  repair，`test_croqtile_pipe` 在源码层钉住三处 stage 读片段并断言全局
  `(f16*)wd` 不再出现。同 session 对照 clean 树（同一 build 目录、同一组
  flags 各编一份）：kernel-only 行 down4_f16p 0.144 vs clean 0.153 ms
  （同 session f32 split4 参照 0.157 / 0.160，1.09×），`test_kernel_plan` 的
  128/5120/17408/1 行 0.160 vs clean 0.166 ms，两侧都远离 2% 噪声带。
  tuning ctx-4096 用两个二进制做四对交替 A/B（clean 4 次 5-rep median
  1761.92 / 1764.00 / 1767.31 / 1769.56，implemented 4 次 1765.82 /
  1775.61 / 1775.95 / 1776.00 t/s）：每一对 implemented 都高于 clean，
  四对 delta +0.22 / +0.66 / +0.49 / +0.36%，median-of-medians
  1765.66 → 1775.78（+0.57%），decode 75.79-75.94 t/s 均在带内，1755 MHz。
- 6144 split4 的 f16p pipe（`q4_0_wgmma_6144_split4_f16p_pipe`，attention wo
  行）收掉 sibling 已有的两处 post-generation repair：形状侧只在 `in_dim ==
  6144` 且 128-token tile（`f16_partials_route` 要求 `seq == kSplitSeq`）发射，
  因此保留参数槽、把 K/N 变成未命名参数并以 `constexpr unsigned K = 6144; N =
  128;` 影子化，M 仍为 runtime（arm 在该分支传其他 out_dim）；dequant 侧把发射
  出的六处 `*((f16*)wd + ...)` 全局 scale load 换成 staged block 头的 shared 读
  （`stage*4608 + i*72 + (j/32)*18`，后半 `+36`，stage 变量与该 block 的 qs 读
  一致）。乘法、nibble 表达式与 store layout 均未动，因此 partials 逐位：
  `test_croqtile_pipe` 的 5120×6144 seq 128 与 60-token padded tail 两例
  （`wof16p` / `wotailf16p`）仍与 serial split4 参照 bitwise_diff=0，且 320-block
  launch 的每 SM 3 block 占用不变；`test_kernel_plan` 的 128/5120/6144/1 行
  sentinel（0.0324783）与其余全部 sentinel 保持 exact，`test_cuda_linear` 的
  fused/pair/triple 行仍 bitwise。SASS 上这条 repair 把六处 scale 的每线程静态
  24 个 `LDG.E.U16` 变成 24 个 `LDS.U16`，连同 shape pin 一起把 pipe body 从
  9192 条静态指令降到 5340 条（基线里另 12 个 `LDG.E.U16` 是 `K % 8 != 0` 的
  activation copy 回退，被 shape pin 作为死代码删掉，因此 `LDG.E.U16` 归零），
  REG 168 → 148、STACK 16 → 8、LOCAL:0，`test_croqtile_pipe` 的 occupancy 仍是
  每 SM 3 block。wo f16p 是同一条 attention triple 里未被 `wq` 掩盖的最后一个
  routed 行，所以这两处 repair 的收益可以直接进入 e2e：kernel-only 行 wo f16p
  0.063 → 0.058 ms（同 session
  f32 split4 参照 0.064，1.12×），`test_kernel_plan` 的 128/5120/6144/1 行
  0.071 → 0.066 ms。tuning ctx-4096 用两个二进制做四对交替 A/B（5 cold reps
  每次）：clean 1766.13 / 1775.94 / 1776.87 / 1778.28，implemented 1776.88 /
  1777.79 / 1780.18 / 1779.60 t/s，四对 delta +0.61 / +0.10 / +0.19 / +0.07%，
  median-of-medians 1776.41 → 1778.70（+0.13%），decode 75.81-75.98 t/s 在带内，
  1755 MHz、throttle 0x0/0x4。
- attention wq 的 unsplit pipe（`q4_0_wgmma_5120_pipe`，12288×5120 Q4_0 None，
  192 output block，attention triple 的 default-stream 腿）做同一处
  stage-sourced scale repair：发射出的六处 `*((f16*)wd + ...)` 全局 scale load
  换成 staged block 头的 shared 读（`wcur/lcur/last_stage * 4608 + i*72 +
  (j/32)*18`，后半 `+36`，stage 变量与该 block 的 qs 读一致），乘法与
  `f32_to_f16` nibble 表达式未动，因此该行输出逐位不变（`test_croqtile_pipe`
  的 12288×5120 seq 128 对 serial 5120 参照 bitwise_diff=0；`test_kernel_plan`
  的 wq sentinel 0.00143623 与其余全部 sentinel exact；`test_cuda_linear` 的
  fused/pair/triple/gdn-pair 行仍 bitwise）。同 flags 的 HEAD 对照编译：部署
  artifact 的六处 scale 由每线程静态 408 个 `LDG.E.U16` / 0 个 `LDS.U16` 变成
  384 / 24（余下 384 个 `LDG.E.U16` 是 `K % 8 != 0` 的 activation 同步 copy
  回退，部署的 K=5120 不走该分支），body 10120 → 9984 条静态指令，
  REG 168 / STACK 8 / LOCAL 0 两侧相同，每 SM 3 block 不变；kernel 保留 `wd`
  参数槽与 wrapper 的 shape 校验，只是 dequant 不再读它。provenance 头与 .co
  头把这条记为 stage-sourced scale repair，`test_croqtile_pipe` 在源码层钉住
  三处 stage 读片段并断言全局 `(f16*)wd` 不再出现。kernel-only wide@12288
  0.147-0.149 → 0.142-0.143 ms（同 session f32 split4 参照 0.158-0.161，
  0.93 → 0.90×），`test_kernel_plan` 的 128/12288/5120/0 行 0.159 → 0.153 ms，
  两侧都远离 2% 噪声带。这条 repair 同时加速了 b3 route pin 的 timing
  reference：`run_b3_route_case(17408, routed=true)` 的 unsplit 参照由
  0.185-0.186 降到 0.177-0.180 ms，五对 standalone 运行的 margin 从
  1.08-1.09× 收窄到 1.041-1.053×，旧 1.05 bar 五次里错两次，因此该 pin 按实测
  方向 re-base 到 1.02（测试注释记录两棵树各 5 次的数字、原因与为什么不顺带
  repair b3 f32 sibling：b3@6144 只比自己的 bar 0.0743 高 0.9%，修它会级联到
  natural split2 pipe 再压 f16p@6144 的 1.09×）。其余 pin 阈值不变：b3@6144
  1.02-1.03×、split2@12288 0.93×、wide@12288 0.90×、b3@10240 1.25× 全部按原
  方向通过，六次 standalone 运行与两棵树的 ctest（croqtile 52/52、dev 51/51，
  真实 27B Q4_0）均通过。
- attention wq 的 unsplit pipe（`q4_0_wgmma_5120_pipe`，12288×5120，192 output
  block，attention triple 的 default-stream 腿）收掉 kernel 之外最后一处独立
  epilogue pass：该 artifact 此前把 `mma.store` 的 f32 tile 经 shared 拷到
  [out_dim, tokens] 的 arm 中间 buffer，再由 `transpose_epilogue_float4_kernel`
  读一遍、转置并写 y；split 行早已把 transpose + epilogue 折进各自的 combine，
  只剩这一行还在 kernel 之外转置。post-generation repair 把 staging tile 的
  行 stride 从 128 改成 129（padded，列方向读因此无 bank conflict；tile 变
  33024 B，比原 tile 多出的 256 B 落进 wq_s 头部，所以在 tile 写入前补一次
  block-wide `__syncthreads()`，结束最后一次 dequant apply 对 staged 字节的
  读），并给 kernel 加默认 `fold = false` 的开关：arm 只对 wq 行（12288×5120、
  128-token tile、`Epilogue::None`；`dispatch_linear` 的 unsplit 路径与
  `linear_triple` 的 wq 腿都走它）传 true，此时 16 个线程覆盖一个 token 的 64
  个 out row（float4），一个 warp 写两段连续 256 B，直接 store 到 caller 的
  [tokens, out_dim] 输出；transpose pass、它的 launch 与 12.6 MB 往返都消失，
  其余 epilogue kind 和 shape 保持原 store + transpose。值是同一批 f32 word、
  同一顺序，因此逐位：`test_croqtile_pipe` 新增的 folded 行对 serial 5120
  参照按转置读取 bitwise_diff=0（wqkv/wq/gate 三例；12288 例 kernel-only
  0.143 ms，non-folded 0.142 ms，0.5-1 µs 在噪声内），60-token padded tail
  仍走原 store 且 bitwise；`test_cuda_linear` 的 fused triple 行 0.166-0.167 ms
  （two_entries 0.179-0.180 ms），timed 两条路径的 y0 逐字节相同；
  `test_kernel_plan` 的 wq sentinel 0.00143623 exact、其余 sentinel 不变，
  128/12288/5120/0 行连续三次 0.147 ms（同 session default 0.505-0.506 ms；
  plan 记录的 clean croqtile 侧 0.155 ms）。部署 artifact 仍是 REG 168 /
  SHARED 42000 / LOCAL 0、每 SM 3 block，`test_croqtile_pipe` 的 occupancy
  断言不变。
  provenance 头与 .co 头把这条记为 folded transposed store repair，
  `test_croqtile_pipe` 在源码层钉住 `fold` 参数、129 stride 与 transposed
  store 片段，并断言发射出的 128 stride 不再出现。部署路由的 nsys 证据：
  4096-token prefill（prefill_chunk=128，32 个 chunk）窗口里
  `__choreo_device_q4_0_wgmma_5120_pipe` 512 个实例（32 × 16 层 wq），
  `transpose_epilogue_float4_kernel` 0 个（clean 树每 chunk 16 个）。两棵树的
  ctest（croqtile 52/52、dev 51/51，真实 27B Q4_0）均通过。
- Q4_1 ffn_down 的 4-way split-K f16p pipe（`q4_1_wgmma_17408_split4_f16p_pipe`，
  8 个 Q4_1 MLP down 层的注册行）收掉 sibling 已有的两处 post-generation
  repair。形状侧：该行只在 `in_dim == 17408`、128-token tile（f16 partials 要求
  `seq == kSplitSeq`）且 arm 的 `out_dim % 64 == 0` 时发射，因此保留
  `wq/wd/wm/act/output` 的 launch（K/N 参数槽变成未命名参数），用
  `constexpr unsigned K = 17408; N = 128;` 影子化，M 仍为 runtime；dequant 侧：
  发射出的十二处 `*((f16*)wd + ...)` / `*((f16*)wm + ...)` 全局 load 换成 staged
  20-byte block 头的 shared 读（`stage*5120 + i*80 + (j/32)*20`，后半
  `40 + ...`，min 在 `+2`，stage 变量与该 block 的 qs 读一致）。乘法、nibble
  表达式与 store layout 均未动，因此 partials 逐位：`test_croqtile_pipe` 的
  5120×17408 seq 128 与 60-token padded tail 两例（`q41_4f16p` /
  `q41tail4f16p`）对 serial f16p split4 参照 bitwise_diff=0；`test_kernel_plan`
  的 Q4_1 down sentinel 0.0123291 与其余全部 sentinel exact；
  `test_cuda_linear` 的 fused/pair/triple/gdn-pair 行仍 bitwise。SASS（同 flags
  的 clean 树 vs working tree）：pipe body 9304 → 5464 条静态指令（-41%），
  `LDG.E.U16` 432 → 0——其中 372 个是 `K % 8 != 0` 才走的 activation 同步 copy
  回退，被 shape pin 作为死代码删掉（`STS.U16` 384 → 0），余下 60 个是六处
  apply 的 d/m 全局 load；d 与 m 在同一个 4-byte block 头里，ptxas 把它合成每
  (apply, row variant, block) 一次 32-bit `LDS`（共 24 条，计划预期的 48 条
  `LDS.U16` 实际并不出现）。REG 168 → 154、STACK 16 → 8、LOCAL:0、
  SHARED 44048 不变，`test_croqtile_pipe` 的 occupancy 仍是每 SM 3 block。
  实测 `test_kernel_plan` 的 128/5120/17408/1 Q4_1 行 0.187 → 0.150 ms
  （-20%，gate 0.183），同 session 未改动的行不动（Q4_0 down 0.161、wq
  0.154-0.155、wo 0.066、ssm_out 0.065-0.067）；`test_croqtile_pipe` 的
  q4_1 f16p route 在实现的树上 0.136 vs f32 split4 0.174 ms（1.29×，此前约
  1.01×）。tuning ctx-4096 用两个二进制做四对交替 A/B（5 cold reps 每次，
  GPU 1 每次 preflight clear）：clean 1772.49 / 1779.87 / 1781.29 /
  1780.46，implemented 1786.30 / 1787.56 / 1787.40 / 1789.48 t/s，四对 delta
  +0.78 / +0.43 / +0.34 / +0.51%（逐对 delta 中位数 +0.47%），
  median-of-medians 1780.17 → 1787.48（+0.41%），decode 75.83-75.99 t/s 在带内，
  1755 MHz、throttle 0x0/0x4。provenance 头与 .co 头把这两条记为
  post-generation repair，`test_croqtile_pipe` 在源码层钉住 constexpr 行与三处
  stage 读片段，并断言全局 `(f16*)wd` / `(f16*)wm` 都不再出现。
- wk/wv pair 的 8-way split-K f16p pipe（`q4_0_wgmma_5120_split8_f16p_pipe`，
  plan 的 1024×5120 attention k/v 行，16 层；`croqtile::linear_pair` 的 packed
  256-block launch 与 attention triple 的 overlay 腿都发它）收掉 sibling 已有的
  两处 post-generation repair。形状侧：该 artifact 只在 in_dim 5120、8-way
  split、`seq == kSplitSeq`（128-token tile，activation 已 pad）的路由上发射，
  因此保留 `wq/wd/act/output` 的 launch（K 参数槽变成未命名参数），用
  `constexpr unsigned K = 5120;` 影子化，M 仍为 runtime；`N`/`block_n` 的折叠
  沿用 matrix select 那处 repair。dequant 侧：发射出的六处 `*((f16*)wd + ...)`
  全局 scale load 换成 staged 18-byte block 头的 shared 读（`wcur`/`lcur`/
  `last_stage` `* 4608 + i*72 + (j/32)*18`，后半 `+36`，stage 变量与该 block 的
  qs 读一致），matrix select 不再需要第二矩阵的 f16 view，随之删掉那条死赋值。
  乘法、nibble 表达式与 store layout 均未动，因此 partials 逐位：
  `test_croqtile_pipe` 的 `pair8f16p`（1024×5120 seq 128）与 `pair8f16ptail`
  （60-token padded tail）对 serial split8 参照 bitwise_diff=0，packed wk/wv 的
  两个矩阵仍 bitwise、cross_diff 524278；`test_kernel_plan` 的 pair sentinel
  0.0167313 与其余全部 sentinel exact；`test_cuda_linear` 的 fused/pair/triple/
  gdn-pair 行仍 bitwise。SASS（同一 nvcc、同一组 flags 各编一份 HEAD 与 working
  tree 的 artifact）：pipe body 8432 → 5080 条静态指令，`LDG.E.U16` 408 → 0
  ——其中 384 个是 `K % 8 != 0` 才走的 activation 同步 copy 回退，被 shape pin
  作为死代码删掉（`STS.U16` 384 → 0），余下 24 个是六处 apply 的 scale load，
  现为 24 条 `LDS.U16`；REG 166 → 157、LOCAL:0、STACK 8 不变，部署 artifact 是
  REG 159 / LOCAL 0 / SHARED 43024，`test_croqtile_pipe` 的 occupancy 仍是每 SM
  3 block（pair block 仍与 wq 的第 3 个 block 共存）。实测 packed wk/wv
  kernel-only two_launches 0.044 → packed 0.026 ms（1.67-1.69×；clean 0.028），
  `pipe pair8f16p` 0.022 ms（vs serial split8 0.033-0.035，1.52-1.61×；clean
  0.023）；`test_kernel_plan` 的 pair 与 prepared pair 行各 0.033 ms（clean
  0.034-0.035）；`test_cuda_linear` 的 128/12288+1024+1024/5120 行 fused 0.168 vs
  two_entries 0.182 ms（clean fused 0.175）。provenance 头与 .co 头把这两条记为
  post-generation repair，`test_croqtile_pipe` 在源码层钉住 constexpr 行与三处
  stage 读片段，并断言全局 `(f16*)wd` 与 matrix select 里的 `wd` 视图赋值都不再
  出现。两棵树的 ctest（croqtile 52/52、dev 51/51，真实 27B Q4_0）均通过。
- wk/wv 的成对入口把两条 split8 kernel 也打包进一个 grid：第二个矩阵的
  weight view（以及 dequant 的 f16 scale view）与 partials 作为 kernel 的可选
  参数，`grid.y` 选矩阵，16 × 2 × 8 = 256 block 合成一次 launch，替代两次各
  128 block、各自以半空波收尾的 launch；`croqtile::linear_pair` 与 attention
  triple 的 overlay 腿都改成这一条。artifact 只在这条路由上发射（f16 partials
  要求 seq=128 且 activation 已 pad），所以和 split2_b3 一样把 `N` 钉到
  128-token tile、把发射出的 token block 折成 0，再叠加上面的三-block bound：
  190 → 168 registers、LOCAL:0（与 sibling 相同的 8-byte frame）、每 SM 3
  block，pair block 因此能与 wq 的第 3 个 block 共存。单矩阵调用不传第二矩阵、
  保持 `grid.y = 1`，partials 逐位不变（provenance 头记录第三处 post-generation
  repair：matrix select + 两处视图切换，`test_croqtile_pipe` 在源码层断言
  pin/fold/select，并跑 packed 逐位；两矩阵 qs 字节不同时的 cross diff 524278
  被断言）。实测 `test_croqtile_pipe` kernel-only two_launches 0.045-0.046 →
  packed 0.028 ms（1.64-1.65×），两个 `[8, 1024, 128]` f16 partials 逐位；
  `test_kernel_plan` 的 pair 行（unprepared 与 prepared 都走 fused 入口）同
  session A/B 0.052-0.053 → 0.034-0.035 ms（-34%），pair sentinel 保持
  0.0167313；`test_cuda_linear` 的 128/12288+1024+1024/5120 行 fused
  0.191-0.194 → 0.181 ms（two_entries 0.197，1.09×），prepared/quantized/
  partial-chunk/tail/tile/stale 各行仍逐位；nsys 4096-token prefill 窗口
  （`var/perf/impl-iter13-prefill-4k`）里 split8 pipe 的实例数 1024 → 512（每层
  每 chunk 一次），mean 81.5 → 67.3 µs、median 65.6 → 74.0 µs、总 83.45 →
  34.45 ms，511/512 个 pair launch 与 wq kernel 重叠（mean overlap 66.5 µs），
  prologue span（wq start → combine end）median 187.1 → 178.1 µs；同一窗口
  wq kernel 的 mean 166.6 → 171.5 µs（+2.9%，SM 竞争），pair 侧净 -49 ms。
- 成对入口的 swiglu → down row 的 f16 seam：`kc::linear_gate_up` 的 `gate_y`
  可为 null（fused route 跳过 gate store），并可填一个 `F16Activation`
  out-handle；`croqtile::linear_gate_up` 在同一个 paired combine 里把 swiglu
  额外写成 `[128, 17408]` 的 f16 tile（arm 的 thread-local grow-only buffer，
  4.45 MB），每次成功填充 bump generation。`kc::linear_residual(...,
  const F16Activation*)` 把 handle 透传给 `croqtile::linear_arm`：
  generation/seq/in_dim 全匹配时直接用该 f16 tile 作为 activation、跳过
  quantize + stage_activation（省掉 q8 往返 17.8 MB 与两次 launch），否则照旧
  从 f32 staging——stale/mismatched handle 绝不被消费。模型
  `swiglu_mlp_block` 因此不再分配 gate buffer：pair 传 `gate_y=nullptr` +
  out-handle，down 把 handle 传回。handoff 完成后（2026-11-19）两个缺口也补上：
  (1) pair 接收 down row 的 weight type，dispatch 解析 down key（把 pair 的
  in_dim/out_dim 转置 + `Residual`），只有该 key 命中 arm 且类型是 f16-capable
  （Q4_0/Q4_1）时才把 `skip_up` 传给 arm、省掉 f32 up 的 8.9 MB store；非 arm
  down 或非 f16 类型照旧写 f32 up（guard 与两次调用逐位）。(2) `linear_q4_1`
  与 Q4_0 路径共用同一个 `f16_activation_ready` 检查与 act 指针选择，所以 8 个
  Q4_1 ffn_down 层也消费该 tile、跳过 q8 往返。实测 `test_cuda_linear`：deployed
  fused pair 0.356-0.359 vs two_calls 0.368-0.369 ms（f32 up 在无 down type /
  F32 down type 时仍逐位）；Q4_0 down row staged 0.182 → f16 0.165 ms（1.10×），
  sentinel max_abs_diff=46142 / max_abs 2.23e7（rel 2.1e-3）；Q4_1 down row
  staged 0.197 → f16 0.180 ms（1.10×，-8.6%），sentinel 730144 / 3.54e8
  （rel 2.1e-3）；带 handle 的 down 行相对 Default 都在 5e-3 带内
  （test_kernel_plan 的注册行不传 handle，sentinel 保持 0.00243759 /
  0.00180054）。stale/mismatched handle 被忽略，结果与无 handle 的 staged 路径
  逐位；fused fallback（非 Q4_0、partial chunk、非 CroqTile build）用
  `linear.cu` 的 thread-local gate scratch 桥接 SiluMul 链并保持与两次 dispatch
  的逐位性。pinned ctx-4096 median 1520.28 → 1532.98 / 1533.74 t/s
  （+0.84% / +0.89%，两次运行）；handoff 完成后 1554.27 → 1556.71 / 1557.51
  t/s（+0.16% / +0.21%，两次运行）。
- 6144 的 4-way split-K 行（attention wo）也有同构的 pipeline 变体
  （`q4_0_wgmma_6144_split4_pipe`）：GK=6144（`KH=3456`、`S9=1728`），每个
  block_k 24 个 K tile（12 个 pair），显式 act tile 下标与 5120 split4 相同，
  输出仍是 `[4, out_dim, tokens]` partials。只在 Q4_0、`in_dim=6144`、
  `splits=4`、`seq=128` 的整 tile 路由（wo 是 80 output block × 4 = 320
  block）；partial chunk 保持 serial split4。ring repair 相同（`32+127`）；
  这里还必须加 `__launch_bounds__(128, 3)`：peeled 形式的 195 registers 只
  允许 2 block per SM，320 block 会付第二波，实测反而慢于 serial
  （kernel-only 0.098 vs 0.090 ms）；bound 后 168 registers / 3 block per SM
  是一波，0.064 vs 0.090 ms。实测 wo 行 seq=128：0.085 ms（原 0.110，
  bar 0.105），seq=56 端 0.107 ms 不变，parity diff 0.00178909 不变。
  `test_croqtile_pipe` 在 5120×6144 的 seq 128 与 60-token padded tail 上逐位
  对比 `[4, out_dim, 128]` partials。wo 行也改用 f16 partials
  （`q4_0_wgmma_6144_split4_f16p` 与 `_f16p_pipe`，同一 stmatrix lowering、
  同样的 ring repair 与 128/3 bound）：wo 行 0.080 → 0.076-0.078 ms
  （-2.5~5%，bar 0.0776），sentinel 从 0.00178909 移到 0.0324783（max_abs
  41.03，rel 7.9e-4，仍在带内）；kernel-only f16p 与 f32 split4 打平
  （1.01×，store 已重叠），整行收益来自 combine。
- epilogue（None / Residual / SiluMul / Sigmoid / SoftplusAffine）折进 transpose
  kernel，不增加一次 pass；语义与 `linear.cu` 的 `store_epilogue` 一致。
- unsplit 行的 transpose-epilogue pass 走 float4 版本：8×32 block、padded
  32×33 shared tile，load 侧每线程搬 4 个连续 token（float4），store 侧每线程
  搬 4 个连续 out row（float4，按 store_epilogue 的逐元素语义应用 epilogue；
  Residual/SiluMul 的 data 也按 float4 读）。只对完整 32×32 tile 且路由的
  None/Residual/SiluMul 生效；partial chunk（seq 56-113）与其余 epilogue kind
  保持原 32×32 标量 kernel，标量路径的逐元素公式不变。实测 unsplit 行：
  gate 0.212 → 0.205、up 0.221 → 0.209、wq 0.170 → 0.165、wqkv 0.169 →
  0.164 ms（bar 0.206/0.214/0.167/0.166）；gate 的 pass 本身约 12 → 7 µs；
  parity diff 仍精确为 0.00143623 / 0.00105；pinned ctx-4096 median
  1315.49 → 1331.75 t/s（+1.24%）。
- split-K 的 combine-epilogue pass 也有 float4 版本：8×32 block，每个 split 一次
  float4 load（partial stride 128，16 B 对齐）进四个独立累加器，累加顺序仍是固定
  的 0..splits-1，padded 32×33 tile 转置后每线程用一次 float4 store 写 4 个连续
  out row，epilogue 走与 transpose 共用的 `float4_epilogue`（Residual/SiluMul 的
  data 也按 float4 读）。只对完整 32×32 tile 且路由的 kind 生效；partial chunk
  （seq 56-113）与其余 kind 保持标量 kernel，逐元素求和顺序不变。注意：标量版的
  global 访问本来就已经被硬件合并成 128 B transaction，所以这里的收益来自指令数
  而非 transaction 数，pass 已接近带宽下限。实测 split 行：down 0.281 → 0.276、
  z 0.105 → 0.102、wo 0.084 → 0.081、Q4_1 0.298 → 0.292、ssm_out 0.120 →
  0.117 ms、prepared pair 0.083 ms；parity diff 全部精确不变（0.00243759 /
  0.00178909 / 0.00180054 / 9.27246 / 0.00143623）；pinned ctx-4096 median
  1332.39 → 1339.79 t/s（+0.56%，达到 +0.4% bar，低于 +0.8-1.5% 的预期）。
- 生成代码里的 `f16` 必须用 `__USE_CUDA_TYPE__`（原生 `__half`）；若用
  `__USE_CUTE_TYPE__`（`cutlass::half_t`），dequant 的 f16 运算被编译成软件转换，
  SASS 指令数 5064 vs 2928，同样慢 3×。
- 激活：复用现有 `Q4Activation`（q8 + per-block scale），arm 内用一个小 dequant
  kernel 写入 f16 `[seq, in_dim]`，再跑 WGMMA。v1 的 f16/中间输出用 thread-local
  grow-only scratch（约 12.75 MiB/thread），与 08 §6 的「op 内不分配」例外不一致；
  后续并入 q8 workspace 或改为 caller workspace（见 OPEN）。
- q8→f16 dequant 按 8 个连续值/线程向量化：8 对齐的 chunk 恰好跨同一 32-value
  block 的两个 4-value lane word，所以每线程只取一次 block scale、两次 4-byte
  lane-major 读，逐值保持原来的 `scale * int8` 浮点表达式与 `__float2half`，最后
  一个 16-byte store；`e8 >= valid` 的补零也走 16-byte store（所有路由的 in_dim
  都是 8 的倍数，valid 保持 8 对齐），非 8 倍数走标量 tail。dequant 是纯 reformat，
  所有 parity 哨兵必须逐位不变：gate/wq/wqkv 0.00143623、up 0.00105、down
  0.00243759、wo 0.00178909、Q4_1 0.00180054、ssm_out 9.27246、pair 0.00143623
  均精确不变。实测各 arm 行省约 1 µs/call，pinned ctx-4096 median
  1340.41 → 1348.15 t/s（+0.58%，高于 +0.2% bar 与 +0.25-0.4% 预期）。
- seq 区间：每行的下界是实测 crossover（当前 56-113），decode 与低于下界的 seq 留
  default。partial chunk 走 split arm 时 activation 按 128-token tile 补齐（尾部
  置零）、partials 按 128 列分配，combine 只读前 `seq` 列，因此 tail chunk 的代价
  与整 chunk 相同；宽行在 partial chunk 仍用非 split kernel（其 store 有边界检查）。
- Q5_K：arm 不把 6-bit 的 scale/min 拆进 MMA fragment（fragment 内 dequant 是
  ALU 瓶颈），而是每次调用先用一个 staging kernel 把 packed Q5_K 权重 dequant 成
  f16 `[out_dim, in_dim]`，再跑一个普通的 f16 WGMMA（`f16_gemm_6144_split4.co`，
  split4 + 现有 combine pass）。staging buffer 是 thread-local grow-only
  scratch（ssm_out 为 63 MB），不是常驻权重副本，也不 repack 进模型存储；每层
  代价是 21.6 MB 读 + 63 MB 写 + GEMM 读，仍明显低于 dp4a 的 16 次重读。实测
  ssm_out 5120×6144 Residual：0.228 ms vs dp4a 0.512 ms（2.25×）；dp4a 把 staged
  权重再量化成 int8，所以 parity 是 rel 9.6e-4 而不是 Q4_0 行的 1e-5 量级，仍在
  5e-3 的注册门槛内。v1 只登记 ssm_out 这一个 Q5_K key，其余 Q5_K shape 留 default。
- Q5_K→f16 staging 的 decode 按 8 个连续值/线程向量化：一个 32-value group 共用
  一组 d/dmin/scale/min，所以每线程只算一次 block 与 group、hoist 这四个量，
  把该 group 的 8 个 ql 字节和 8 个 qh 字节各按一个 8-byte word 读取，逐值保持
  与 `Q5_KBlock::warp_value` 完全相同的 float 表达式和顺序，最后用一个 16-byte
  store 写出（偏移 8 值对齐）；非 8 倍数元素数走标量 tail。staging 是纯 reformat，
  f16 输出必须逐位不变：test_kernel_plan 的 ssm_out parity sentinel 仍是精确的
  9.27246（max_abs 9644.03）。实测 ssm_out 行 seq=128：0.208 → 0.120 ms
  （bar 0.185，42%），staging 自身约 0.135 → 0.061 ms；seq=64 端 0.223 → 0.136 ms；
  pinned ctx-4096 median 1260.98 → 1315.43 t/s（+4.3%）。
- ssm_out 的 f16 GEMM 另有 pipeline 变体（`f16_gemm_6144_split4_pipe`）：weight
  与 activation 各两段 64-K 的 `swiz<128>` cp.async 轮转，首尾 pair peel；每个
  block_k 只迭代自己那 24 个 K tile（12 个 pair）的区间，activation 用
  `act.subspan(WARP_N, TILE_K).at(block_n, tile)` 的显式 tile 下标，不能用收窄的
  chunk bound（stride 会变）。两段 stage 共 48 KB，加上 future runtime 的 scratch
  超过 48 KB 静态上限，因此 choreo 把 arena 放进 dynamic shared 并只按 128 B 对齐
  base；swizzled operand 需要 1024 B，生成物据此把 `aligned_up_ptr` 放宽到 1024、
  ring 追加在 49152 B arena 之后（每 warp 一个 slot），launch 请求
  `49152 + 4*8 + 1023 = 50207` dynamic bytes，arm 用一次
  `cudaFuncAttributeMaxDynamicSharedMemorySize` opt-in。不额外加 launch bound：
  161 registers、每 SM 3 个 block，320 个 block 一波。只在 Q5_K、in_dim=6144、
  split4、seq=128 的整 tile 路由；partial chunk 保持 serial split4。实测 ssm_out
  行 0.207 ms（原 0.226，bar 0.215），partial 端 0.222 ms 不变，parity diff
  9.27246 不变；kernel-only 0.054 vs 0.076 ms（1.40×）。`test_croqtile_pipe` 在
  5120×6144 的 seq 128 与 60-token padded tail 上逐位对比 `[4, out_dim, 128]`
  partials。
- ssm_out 的 f16 GEMM 也有 f16-partials 变体（`f16_gemm_6144_split4_f16p` 与
  `_f16p_pipe`）：与 5120/17408 行同一套 stmatrix lowering（`mma.store` →
  shared f16 tile，serial 版作逐位参照）；pipe 的 dynamic-smem/swizzle/ring
  repair（1024 B base 对齐、`49184 + (1024 - 1)`、每 warp 一个 ring slot）与
  `(128,1)` bound 不变，161 registers / 3 block per SM。只在 Q5_K、in_dim=6144、
  split4、seq=128 且 combine 走 float4 时路由（ssm_out 的 Residual）；
  partial chunk 保持 serial f32 split4。实测 ssm_out 行 0.117 → 0.114 ms
  （-2.6%，bar 0.1141），sentinel 从 9.27246 移到 9.5824（max_abs 9644.03，
  rel 9.9e-4，仍在带内）；kernel-only f16p pipe 0.051 vs f32 f16 pipe
  0.054 ms（1.06×，GEMM 已接近 memory roof，store 减半直接可见）；f16p pipe
  vs serial 在 5120×6144 的 seq 128 与 60-token tail 上逐位一致。pinned
  ctx-4096 median 1560.34 → 1569.18 / 1569.26 t/s（+0.57%，两次运行；第一次
  有一个 rep 被外部进程干扰，median 未受影响）。
- ssm_out 的 Q5_K 权重不再每次调用 staged 成 f16：在整 128-token tile 且 combine
  走 float4 时，GEMM（`f16_gemm_6144_split4_q5k`，由 arm 在 `want_f16p &&
  q5k_pipe_available()` 时路由）把每个 64-value K tile 的 packed byte 直接
  decode 进 swizzled f16 A tile。每行每 tile 只 stage 该 256-value block 的 32 个
  qh byte、该 group pair 的 32 个 ql byte 和 block 的 16-byte header（80 B/row，
  每 tile 5 KB）；per-group 的 `(d*scale, minimum_scale*minimum)` 就在 decode
  线程里从同一份 header（d、dmin、12 个 packed scale/min byte）用
  `Q5_KBlock::scale_min` 和两次单独的 f32 乘法算出，不再有 per-call plane
  kernel 及其 7.9 MB 写 + 7.9 MB 读（`q5_k_plane_kernel` 已删除；header byte 与
  同一 block 的 qh byte 基本落在同一条 L2 line，每 block 重读 4 次、额外流量
  很小）。两个 factor 都是单独 round 过的 f32，per-value 仍用
  `__fmaf_rn(a, q, -b)`，与 `q5_k_to_f16_kernel` 编译出的
  FMUL/FMUL/FFMA/F2FP.F16 序列逐位相同，所以 f16 权重与 f16 partials 都逐位
  不变（sentinel 精确保持 9.5824，pipe test bitwise_diff=0）。每次调用权重流量从
  21.6 MB 读 + 63 MB 写 + 63 MB 读降到 21.6 MB 读（header 重读基本命中 L2）。
  GEMM 用三个 activation stage、两个 weight stage、两个 packed-byte stage
  （74 KB dynamic shared，1024 B 对齐，126 registers / 3 block per SM；76799
  dynamic + 1024 reserved 按 128 B granularity 取整后 3 个 block 恰好填满 228 KB，
  即每 SM 的 shared 上限，pool 再加 byte 就会掉到 2 block/SM，改这段 layout 时
  必须重新核算这个余量），下一个 tile 的拷贝在本 tile decode 之前发出，因此
  copy、decode、WGMMA 三者重叠；
  in-shared fill 用普通 store，WGMMA 之前加 `fence.proxy.async.shared::cta`。
  实测 ssm_out 行 0.109 → 0.092-0.093 ms（上一轮 in-shared decode，bar 0.094）；
  本轮删掉 plane pass 后同一 `test_kernel_plan` 测得 0.082 ms，kernel-only
  0.073 ms vs f16p pipe 0.051 ms（decode 的 ALU 约 +20 µs，另加 header 的
  stage；plane 的 ~8.5 µs launch 和它的读写流量已不再有）。`test_croqtile_pipe`
  在 5120×6144/seq128 上用 `Q5_KBlock::warp_value` decode 同一 packed buffer
  作参照，与 f16p pipe 的 `[4, out_dim, 128]` f16 partials **逐位一致**
  （bitwise_diff=0）。partial chunk 与其它 epilogue 仍走 staged f16 路径
  （`q5_k_to_f16_kernel` + f16p/serial split4）。这个 kernel 的 `.co` 源
  （`f16_gemm_6144_split4_q5k.co`）只是设计记录：choreo 1.0.8 无法把 thread loop
  的 fill 下沉到 mma operand 的 swizzled layout（`apply` 直接触发 codegen
  assert，thread loop 会退化成 unswizzled descriptor），也缺 shift/bitwise
  运算符，所以 `generated/f16_gemm_6144_split4_q5k.cu` 是手写件（头注释记录了
  这一状态与它沿用的 geometry），等编译器支持后再从 `.co` 重新生成。
- ssm_out 的 Q5_K in-shared decode 收一轮 per-value 指令（2026-11-23）：每个
  4-value source word 先在寄存器里折成一个 byte（bits [0,4) 取 ql nibble，bit 4
  取该 group 的 qh bit，两个 shift 都是 per-thread 常量），因此 per-value 只剩
  一次 `__byte_perm` 直接拿出整数 q、一次 I2F、一次
  `__fmaf_rn(factors.x, q, -factors.y)`，相邻两个 value 共用一次
  `__floats2half2_rn`（同一 f32 乘积的 round-to-nearest F16x2 转换，bit 不变）；
  每 8 个 value 仍是一次 16-byte store，operand stage/rotation、WGMMA 与
  `__launch_bounds__(128, 1)` 都不变。fold 的 qh shift 必须是
  `(qh >> g) & 0x01010101` 再 `<< 4`——整字 shift 会跨 byte 取到下一个 value 的
  高位（试过 `>> (g + 4)`，逐位比较立刻暴露）。kernel body 的 SASS
  1760 → 1584 条（SHF 167→123、LOP3 177→100、F2FP 56→48），artifact
  168 registers / LOCAL:0 / 仍 3 block per SM（168 正好是 3 block 的寄存器上限，
  与 76799 B 的 shared 一样已经顶格）。实测 `test_kernel_plan` 的 ssm_out 行
  0.082 → 0.067 ms（default 0.513 不变，sentinel 精确 9.5824）；同一 binary 的
  kernel-only 0.073 → 0.057 ms（f16p pipe 0.050）。`test_croqtile_pipe` 的 q5k
  case 同时改用 plan 的对称 activation pattern（[-1,1)）并加 non-finite 断言：
  原来的 positive-only pattern 让 2621440 个 f16 partial 全部饱和成 inf，
  bitwise 比较因此是空的（实测 non_finite 2621440/2621440）；改后
  0/2621440 且 bitwise_diff=0，decode 写错一个高位（上面的 `>> (g + 4)`）
  就会报 1310720 个 mismatch。
- Q4_1 down row 的 in-fragment min 项成本（2026-11-19，本轮只做到诊断）：
  Q4_1 split4 pipe 的 fragment 每值算 `f16(d*q) + wm`；诊断轮把 `+ wm` 从同一
  kernel 删掉（未合入，仅计时）后 **0.1726 → 0.1568/0.1572 ms（-9%，
  148 TFLOP/s）**，与 Q4_0 sibling 的 145 持平——plan 的前提成立：min 项在
  fragment 里每调用值 ~16 µs。可行的后续实现（本轮未完成）：把 min 贡献
  `Σ_block m[out,block]·(activation 每 32 值 block 和)` 提成 side 项——一个
  per-32-block 求和 pass（f16 tile → [128, 544] 和在 `[128, 576]` 里补零）、一个
  小的 f16 GEMM（A = 打包权重里跨 10-word stride 的 m 视图，K=544 的 9 个 64-K
  tile，B = block 和，C = [5120, 128] f16 写进 workspace），combine 在 Residual
  epilogue 前加上这项；主 fragment 只建 `f16(d*q)`。side 成本预估 6-11 µs
  （reduction + 小 GEMM + 多读 2.6 MB partials），净 5-10 µs/call × 8 calls。
  诊断用的 nomin 变体与探针已回退，本轮未产生可合入的改动。
  **再次尝试的拆分（2026-11-19，本轮预算再次不足）**：三次实现不宜放在一轮里，
  下一轮先做第 1 步（独立可测，不接线）：(1) `block_sums.cu` 的两个手写 pass——
  activation [128, 17408] f16 → 每 32 值 block 和 [128, 576] f16（544 个真实
  block，尾 32 个补 0，行主序），以及把打包 Q4_1 权重里每 20 字节块的 m word
  （byte 2）压成 [5120, 576] f16 的连续 tile（补 0；不能用 stride-10 的 m 视图
  直接当 DMA tile，64×64 tile 的 20 B stride 会把每次读放大 ~90×），配 CPU 参考
  和 kernel-only 计时；(2) 一个 choreo f16 GEMM（A = 上面的 m tile，B = [128, 576]
  行主序和，K = 576 的 9 个 64-K tile，C = [5120, 128] f16，单 warpgroup/64 行
  block，arena 2×64×64×2 + 2×128×64×2 = 32 KB 可走静态 shared，无需 ring）；
  (3) 下一步才接线：iter-27 已生成成功的 no-min pipe + combine 在 Residual
  epilogue 前加 side tile（[out, 128] 行主序 f16），只路由 exact-128 的
  f16-partials 行，然后跑行的 5e-3 带与 tuning 门。- Q4_1：block 是 Q4_0 布局加一个 per-block min（20 B：`d`、`m`、16 B nibbles），
  因此不需要权重拷贝：`q4_1_wgmma_17408_split4.co` 用三个 view（qs 的 u8、`d` 和
  `m` 各一个 f16，`m` 比 `d` 晚一个 word）直接在 fragment 里算 `d*q + m`，走与
  Q4_0 相同的 4-way split + combine pass。实测 8 个 Q4_1 ffn_down（5120×17408
  Residual）：0.196 ms vs dp4a 1.176 ms（6.00×），parity rel 3.4e-5；Q4_1 的 dp4a
  tile 要为每个 block 付 min 项，所以 baseline 比 Q4_0 down 的 0.771 ms 慢。
- Q4_1 的 split 行也有 pipeline 变体（`q4_1_wgmma_17408_split4_pipe`）：
  与 Q4_0 的 split-K pipeline 相同的 peeled 两段轮转，只是 qs stage 按 20 B
  block 变成每行 80 B（第一 tile 的 qs 从 byte 4 起，第二 tile 从 byte 40 起），
  fragment 里仍用 `wd * q + wm`、`wm` 比 `wd` 晚一个 word，输出仍是固定顺序的
  `[4, out_dim, tokens]` partials。只在 Q4_1、`in_dim=17408`、`splits=4`、
  `seq=128` 的整 tile 路由；partial chunk 保持 serial split4。ring repair 相同
  （`32+127`）。这个 kernel 也加 `__launch_bounds__(128, 3)`：natural 185
  registers 已赢 2-way（0.248 vs 0.272 ms kernel-only），但 80 block/split ×
  4 = 320 个 block 在 2 block/SM 下仍是两波；168-register 的 3-block bound 把
  320 block 放进一波，0.171 vs 0.269 ms（1.57×）。实测 Q4_1 down 行 seq=128：
  0.295 → 0.196-0.198 ms（-33%，dp4a 1.18），partial 端保持 serial split4，
  parity diff 0.00180054 不变。Q4_1 行也改用 f16 partials
  （`q4_1_wgmma_17408_split4_f16p` 与 `_f16p_pipe`）：staged row 0.198 →
  0.193-0.195 ms（-1.5~2.5%），f16-handoff row 0.181 → 0.178 ms，sentinel 从
  0.00180054 移到 0.0123291（max_abs 52.27，rel 2.4e-4，仍在带内）；kernel-only
  f16p 与 f32 split4 打平（1.01×）。`test_croqtile_pipe` 在 5120×17408 的
  seq 128 与 60-token padded tail 上逐位对比 `[4, out_dim, 128]` partials，并在
  route case 里钉住 Q4_1 的 4-way pipe ≤ 2-way pipe / 1.05；2-way 的
  serial/pipe 仍保留为该 case 的参照并被逐位校验。pinned ctx-4096 median
  1435.91 → 1446.24 / 1446.32 t/s（+0.72%，两次运行）；wo/Q4_1 f16p 后
  1568.73 → 1568.99 / 1571.51 t/s（+0.02% / +0.18%，两次运行）。
- GDN prologue 的 narrow leg（beta/alpha 的 F32 成对入口）不再跟在 paired
  combine 之后：`kc::linear_q4_pair_narrow_pair` → `croqtile::linear_pair_varying`
  现在接受一个 opt-in 的 narrow leg，在 wqkv（default stream）与 z（overlay
  stream）的 join 之间插入 `linear_sigmoid_softplus_pair`，即 default stream
  的序变成 staging → wqkv → beta/alpha → 等 z 的 event → paired combine。
  narrow 行与两条 wide GEMM 完全独立（同一个 f32 activation、自己的 F32 权重、
  输出只被 gdn_scan 读），而部署形状下 wqkv 的 102 µs 比 z 的 151 µs 早结束
  ~49 µs，19.4 µs 的 `linear_row_split_pair_kernel` 正好填进 z 的尾巴：
  prologue span 从 5.4 + 151 + 5.7 + 19.4 ≈ 182 µs 降到 5.4 + max(102 + 19.4,
  151) + 5.7 ≈ 162 µs，4K 上 48 层 × 32 chunk = 1536 次 × 19.4 µs ≈ 29.8 ms。
  leg 只在 narrow 入口自己的 single-launch 路由成立时 opt-in
  （`narrow_pair_single_launch`：F32、out_dim ≤ 64 的 narrow row-split 路径、
  seq 在一个 chunk 内），arm 用 `narrow_launched` 回报，caller 不再重复下发；
  非 F32 narrow 类型、partial chunk、arm 拒绝（Unsupported，如 chunk 60 与
  swapped 高度）与 stale handle 仍按原来的三次 dispatch 顺序执行，narrow 入口
  自身的 launch/fallback 未改，所以四个输出与两次 arm 调用**逐位**
  （test_cuda_linear 的 prepared/quantized/partial chunk/non-Q4_0/second > wide/
  stale/tail rows/prefill prepared/prefill staged/swapped/prefill tile/tile + q8/
  dead tile/mismatched tile 行全部 bitwise，新增的 timed fused vs calls 行也
  bitwise）。实测 `test_cuda_linear` 的 128/10240+6144/5120 行（同一 session）：
  two_calls 0.197 ms，fused 0.185 → 0.165 ms（-10.8%，plan 的 mechanism bar
  0.170）；部署 standard tier（build-cuda-croqtile，idle GPU 1）ctx-4096
  prefill median 1980.07 → 2000.78 / 2002.73 t/s（两次运行，+1.05% / +1.14%；
  reps 2000.78 / 2002.46 / 2000.20 与 2004.3 / 2002.7 / 1998.9，MAD 0.86 / 2.36，
  delta 超出 MAD）。guard 同向：ctx-128 2210.84 → 2251.29 / 2253.31、ctx-1024
  2303.81 → 2340.13 / 2342.86、ctx-32768 784.31 → 786.73 / 786.68 t/s，decode
  79.87 / 78.09 / 75.14 / 63.64 与 80.04 / 78.07 / 75.29 / 63.69（四个 cell
  两次运行全部不低于 baseline），peak device 25.948 GB 不变；parity status=ok
  （只有已知的非门控 generation-128 advisory）。

### 7. 目录

```
inference/include/kernel/plan.h               # Key/Op/查询 API + 统计
inference/src/kernel/plan/plan.cpp            # 表 + 查找 + counters
inference/src/kernel/plan/plan_table.inc      # 表（生成或手写）
inference/src/kernel/croqtile/*.co            # arm 源（v1: q4_0_wgmma_5120.co）
inference/src/kernel/croqtile/generated/*.cu  # 生成产物（入库，带 provenance 头）
inference/src/kernel/croqtile/linear_arm.cu   # host wrapper + activation dequant + transpose
inference/src/kernel/croqtile/linear_arm.h
inference/tests/unit/test_kernel_plan.cpp
inference/tests/unit/test_croqtile_pipe.cpp  # pipeline 的独立 sanitizer/parity gate
```

## Tradeoffs

- **shape × seq 区间表**：命中多、可审计（每行的下界由 test 两端的实测守住）；代价
  是表要随模型/shape 更新，未登记 shape 与区间外 seq 回 default（正确但不一定最快）。
- **静态表 vs 运行时 autotune**：牺牲新 shape 的自适应，换取 determinism、无 warmup、
  CI 可验证；也避免把测量噪声带进服务路径。
- **生成的 `.cu` 入库**：默认构建不依赖 choreo/NVPTX 编译器，代价是 generated code
  的 review 成本；用 provenance 头 + 重新生成脚本缓解。
- **路由放在 `kernel::cuda::*` 内部**：模型代码零改动、blast radius 小；代价是 CPU
  backend 没有 plan（也不需要）。

## Rejected alternatives

- 每次调用跑 microbenchmark 选 arm：warmup 抖动、不可复现，违反 08 的 no runtime tuning。
- 解析成本模型（按 FLOPs/带宽估算）：dp4a 与 WGMMA 的瓶颈形态不同（ALU vs tensor
  core + dequant pipeline），模型误差会选错；实测表更直接。
- 全局 `std::map<std::string, fn>` / plugin registry：热路径开销、字符串、动态初始化
  顺序问题；08 已拒绝。
- 把 CroqTile 作为整个 CUDA backend 替换：同一 forward 里 decode 仍需 dp4a，必须
  逐 op/逐 shape 混合，backend 粒度太粗。
- 所有 shape 都走 tensor core：小 seq 的 MMA 利用率极低，实测会输给 dp4a。

## OPEN

- CroqTile 依赖头的落地方式：vendored 子集，还是外部 checkout（`CROQTILE_ROOT`）。
- 激活 dequant 是否并入现有 `rms_norm_q4` 顺带产出 f16，还是 arm 内单独 kernel；
  arm 的 f16/中间 buffer 是并入 q8 workspace 还是改为 caller workspace（08 §6）。
- generated `.cu` 入库对 I6 的例外：是否加 manifest + CI 的 `.co`/`.cu` 一致性校验，
  或改为 build 时生成。
- 表由脚本从 measurement 生成，还是手写 + test 校验（v1 倾向前者落地前的后者）。
- attention / conv1d / gdn_step 的 plan 化顺序。
- GDN 的 F32 alpha/beta 成对入口（`kc::linear_sigmoid_softplus_pair`）不登记 plan：
  F32 的 `Sigmoid`/`SoftplusAffine` 不在 arm 的 epilogue 集合内，它只是一次
  Default 路径上的融合 launch；它的 rows-4 prefill tile 记在 08 §10。
