# 26 — CroqTile whole-model Mega kernel

状态：analysis。branch `research/model-megakernel`，基于 [23](23-model-megakernel-dispatch.md) 的原生
实现。目标是同一个 Qwen3.8-27B decode forward 用 CroqTile 写成一个 persistent kernel，
**correct** 优先，性能留给后续。代码在 `inference/src/kernel/croqtile/megakernel/`，
dispatch 值 `INSTINCT_CUDA_DECODE_DISPATCH=megakernel-croqtile`。

## Context

native `kernel/cuda/megakernel.cu` 把 decode 展开成指令序列，每个 CTA 取指令、按 task 分发，
指令之间 `grid.sync`。CroqTile 自带 smem lifetime 建模，写 op 比手写 CUDA 简单，所以这条路
把整个 executor 用 `.co` 重写，并和 native 共用同一个模型 plan 结构。

## Decision

- **一个 `.co` 解释指令表**：`parallel bx by MK_BLOCKS : block<cooperative>`，block 内
  `foreach pc` 读指令行，`if (op == K)` 分发，指令之间是 block 作用域的
  `sync.barrier : block`（生成 `this_grid().sync()`）。一次 cooperative launch 跑完整个 decode，
  `MK_BLOCKS = 456`（114 SM x 4 resident，128 寄存器，无 local memory），launcher 在 launch 前检查
  驻留容量。
- **操作数是 arena 偏移而不是指针**：权重一个 u8/f16/f32 三视图 arena（`s64` 偏移，超过 4 GB），
  激活 arena（f32）、int8 激活 plane、state arena（KV 与 GDN）、token/ids。choreo 的参数是带类型的
  span，几千个分散的 device buffer 无法逐个传入，arena 加偏移表是纯 choreo 能表达的方案。
- **host 侧**：权重第一次 decode 时 D2D 拷进私有 arena 并缓存；每步把各层 KV/GDN state
  gather 进 state arena，kernel 跑完把新 K/V 行和 GDN state scatter 回去。plan builder 逐条对照
  native `Plan`（同样 1171 条指令，同一个 quantize 复用规则）。
- **op 拆成片段**：choreo 不展开 `#include` 和函数式宏，`mk.co.in` + `ops/*.inc` 用 `cpp -P` 拼成扁平
  `.co`，每个 op 一个片段、一个 standalone 测试（CPU reference），多人可以并行写。
- **生成物入库**：`generated/megakernel_croqtile.cu` 带 provenance 头（拼接后 `.co` 的 sha256、重新生成的命令、
  post-generation repair 说明），拼接出的 `megakernel/megakernel_croqtile.co` 一并入库作为它的 choreo 输入。
  这沿用 [21](21-kernel-dispatch.md) 里其他 CroqTile arm kernel 的例外（I6），重新生成用
  `MK_INSTALL=1 megakernel/build_co.sh`，结果必须逐位可复现。
- **没有 CroqTile 的构建**：`INSTINCT_WITH_CROQTILE=OFF` 时模型侧是桩，`INSTINCT_CUDA_DECODE_DISPATCH=
  megakernel-croqtile` 在 model load 阶段直接报错，测试目标只在启用 CroqTile 时注册。
- **数值语义对齐 native**：Q4_0/Q4_1/Q5_K 用 int8 激活 plane（每 32 值 `max/127`、round-half-even），
  Q6_K 和 F32 用 f32 激活，norm/rope/conv/GDN/attention/epilogue/argmax 逐条对照 native。
  int8 plane 用自然顺序而不是 native 的 lane-major 重排。

## CroqTile 约束与绕过

- cooperative 模式下 choreo 生成的 host wrapper 对 span 参数取右值地址，无法编译。`build_co.sh`
  删掉 wrapper，从 `__global__` 签名生成 `MkArgs` 加 `megakernel_launch`（repo 对 generated
  `.cu` 的惯例：保留 kernel，自己 launch）。这是一处 post-generation repair，写在 `.cu` 头部。
- thread 区域里的 `sync.barrier : block` 才是 `__syncthreads()`，`sync.barrier : thread` 只是
  `__syncwarp()`，`sync.barrier : device` 在 cute 后端未实现。
- `>>`/`<<` 右操作数必须是字面量；`prog`/`seqs` 必须用二维下标；运行时循环用 `while`。
- 生成的 `.cu` 不能带 `--use_fast_math`：quantize 的 round-half-even 会被近似倒数和 FMA 收缩
  破坏（`test_quantize` 能检出）。repo 的 CMake 没有该 flag。

## 验证（GPU 0，Qwen3.8-27B-Q4_0，对 conventional 的同历史 B3 参考）

- 13 个 op 测试（embed、linear x5 类型、norm、quantize、argmax、conv、rope、cache、gdn、attention）
  在合并后的 kernel 上通过，`MK_BLOCKS` 取 1/4/7 均通过，误差 <= 1e-4。
- whole-model（`test_cuda_megakernel_croqtile`）：全词表 logits 满足 `|d| <= 0.3 + 0.2|ref|`，top-1
  全部一致；batch 1/2/3/4/8/16/32/64 x 3 步，最大误差 0.083–0.096；4096 token 历史 batch 1/2/3/4/8
  最大误差 0.125；device argmax 的 ids 等于 logits 的 argmax；每步 `launches == 1`。

## 数值噪声底（int8 激活量化链路固有）

- 前三层（embedding 加三个 GDN 层）croqtile 和 CUDA 版 megakernel 的 hidden 只差 1e-7 量级相对误差；
  第一次放大出现在第一个 attention 层（post_attn 8e-6），之后逐层放大。
- 三组两两距离在同一份起始 state 的第 0 步就都是 RMS 约 0.012–0.014，80 步中位数约 0.020：
  CUDA 版对 conventional 0.0205，croqtile 对 conventional 0.0204，croqtile 对 CUDA 版 0.0204。
- 决定性对照：**同一份** croqtile kernel，只把编译选项改成 `--fmad=false`（只改变末位舍入），与自己
  的距离仍是 RMS 中位数 0.0194、最坏容差比值 1.24（40 步里 1 步越界）。结论：Q4_0/Q4_1/Q5_K 的 int8
  激活量化会把末位舍入差异在逐层取整处放大，任何两个末位舍入不同的实现都落在这个噪声底上。
- 因此固定容差 `|d| <= 0.3 + 0.2|ref|` 对任意两个实现几乎没有余量：CUDA 版对 conventional 80 步最坏比值
  0.927，croqtile 1.097（80 步 1 步越界）。逐 step 严格断言会偶发失败，这不是 op 错误；性能测试因此
  只强制 top-1 一致并记录最坏比值，`real_model_test` 的 3 步严格检查保持不变。

## Baseline 性能对照（同一进程交替测量，decode_batch API wall，warmup 10 + 50 步 x 3 次，GPU 0）

| cell | conventional ms | CUDA 版 megakernel ms | croqtile megakernel ms | croqtile / CUDA 版 | croqtile / conventional |
|---|---|---|---|---|---|
| B1 ctx128 | 12.6 | 36.2 | 85.6 | 2.36x | 6.79x |
| B4 ctx128 | 25.2 | 57.7 | 278.5 | 4.83x | 11.05x |
| B16 ctx128 | 44.7 | 145.1 | 1037.5 | 7.15x | 23.21x |
| B1 ctx4096 | 12.9 | 199.4 | 159.4 | 0.80x | 12.34x |

"CUDA 版 megakernel" 是 round 5/7/10/11/15 累积 KEEP 的 `kernel/cuda/megakernel.cu`（源码 sha256
`1d5a90c27edc…`，与 RSI state 记录的 round 15 incumbent 一致；该版本相对 conventional 的差距
B1 ctx128 2.88x、B4 2.29x、B16 3.25x、B1 ctx4096 15.44x）。

croqtile 版是标量 baseline：没有 dp4a/WGMMA，linear 在 batch 内不复用权重（时间随 batch 近似线性增长），
每步还要 gather/scatter KV 与 GDN state。长上下文（ctx4096）下它的 attention 已经比 CUDA 版的 tile
实现快。这些数字来自 `test_cuda_megakernel_croqtile`（`INSTINCT_MEGAKERNEL_PERF=1`），协议照抄冻结的
`megakernel_performance.py`，但不是它本身，不能当作 RSI 的正式 readout。

## Tradeoffs

- 每步 gather/scatter state 和 D2D 权重 arena（额外 ~16 GB）是 baseline 的代价；state 直接常驻 arena
  和权重只放一份是后续的事。
- 标量 baseline：没有 dp4a/WGMMA、没有 batch 内权重复用，B1 约 82 ms/step、随 batch 线性增长，
  **不是性能结果**，conventional B1 约 12.6 ms。
- 456 个 block 要求 GPU 上没有其他 kernel 占用 SM，否则 cooperative launch 失败（launcher 返回
  Unsupported）。

## Rejected alternatives

- 在 `.co` 里用 `call` 调手写 C++ device 函数：不再是 CroqTile 实现，也享受不到 lifetime 复用。
- 用内联 `__asm__` 从指针表间接取址：能绕过 arena，但脆且不可移植，arena 方案在纯 choreo 里就够。
- 手改 generated `.cu`：每次重新生成都会丢，改成 `build_co.sh` 自动修复。

## OPEN

- 性能（上表是起点）：把标量 linear 换成 dp4a/WGMMA 版本、state 常驻 arena、让 smem lifetime 复用真正生效，
  与 native megakernel 和 conventional 的差距如何；
- 是否把 `MK_BLOCKS` 改成运行时按驻留容量选择（目前编译期固定 456）；
- 长上下文超过 4096、batch 超过 8 的验证，以及显存预算（权重 arena 与 state arena）。
