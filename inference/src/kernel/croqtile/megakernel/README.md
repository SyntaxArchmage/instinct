# CroqTile whole-model megakernel

一个 `.co` 写成的 persistent kernel：整个 Qwen3.8-27B decode forward 在一次 cooperative
launch 里跑完，等价于原生 `kernel/cuda/megakernel.cu`，但全部用 CroqTile 表达。
目标是 **correct**（对 conventional 路径的 logits 满足 `|d| <= 0.3 + 0.2|ref|` 且 top-1 一致），
性能是之后的事。smem 复用交给 CroqTile 的 lifetime 建模。

## 文件布局

| 文件 | 作用 |
|---|---|
| `mk.co.in` | kernel 骨架：`parallel bx by MK_BLOCKS : block<cooperative>`，`foreach pc` 解释指令表，指令间 grid sync |
| `ops/*.inc` | 每个 op 一个片段，被 `mk.co.in` 用 `#include` 拼进 thread 区域。choreo 自己不展开 `#include`，所以用 `cpp -P` 先拼 |
| `build_co.sh` | `mk.co.in` -> `megakernel_croqtile.co` -> `choreo` -> `megakernel_croqtile.cu` |
| `tests/` | 单 op standalone 测试：host 构造 arena + 指令表，调生成的 kernel，和 CPU reference 比 |

## 语言约束（已验证）

- 块内线程并行：`parallel t by 128 : thread { ... }`，一个 block 128 线程。
- grid 级同步：写在 block 作用域（thread 区域之外）的 `sync.barrier : block;`，生成 `this_grid().sync()`。
- block 内同步：写在 thread 区域里的 `sync.barrier : block;`，生成 `__syncthreads()`（编译器会告警 "may have no effect"，忽略）。`sync.barrier : thread` 只是 `__syncwarp()`，**不要用它做跨 warp 同步**。
- `sync.barrier : device` 在 cute 后端没实现，不要用。
- 64 位偏移：`s64` 变量和 `.at(s64)` 都可用（权重 arena 超过 4GB）。
- 运行时循环：`mutable s64 i = ...; while (i < n) { ...; i = i + step; }`。`foreach` 的上界必须是编译期/shape 表达式。
- 累加器：`f32 acc{0.0f}; acc += ...;`（直接 `acc = 0.0f` 会被当成新声明）。
- 内建：`__exp __log __rsqrt __sqrt __fabs __max __min __round __to<T>(x) __sigmoid __softplus __fmaf`。数值要和 native 对齐时手写（`1/(1+__exp(-x))`），不用 `__softplus`。
- `prog` 和 `seqs` 是二维 span，必须写 `prog.at(pc, n)`、`seqs.at(row, col)`；一维下标会报 "accessing an spanned data (rank: 2) with 1 indices"。
- `>>`、`<<` 的右操作数必须是整数字面量；变量移位用 `/`、`*`。
- choreo 在 cooperative 模式下生成的 host wrapper 对 span 参数取了右值地址，无法编译：`build_co.sh` 把 wrapper 删掉，改为生成 `MkArgs` 加 `megakernel_launch`（带具名字段）。
- 生成的 `.cu` 不能带 `--use_fast_math` 编译：quantize 的 round-half-even 技巧会被近似倒数和 FMA 收缩破坏（`test_quantize` 能检出）。repo 的 CMake 没有这个 flag，保持即可。
- 不要在 `.co` 里写撇号（cpp 会当成字符常量）。注释用 `//`，cpp 会把它们去掉。
- 不展开宏和 `#include`：`mk.co.in` 只能依赖 `cpp -P` 的纯文本拼接，`MK_BLOCKS` 由 `-D` 注入。

## kernel 参数（顺序固定）

```
megakernel(global s64 [NI, 32] prog,      // 指令表，每行 32 个 s64
           global s64 [NS, 8]  seqs,      // 每 (layer, batch) 一行：k_off v_off window_off rec_off past
           global u8  [WB] wb, global f16 [WH] wh, global f32 [WF] wf,   // 同一块权重 arena 的三种视图
           global f32 [AN] act,           // activation arena (f32)
           global s8  [QN] q8,            // int8 activation plane
           global f32 [SN] st,            // state arena (KV cache, GDN window/recurrent)
           global s32 [TN] tok)           // tokens / argmax ids
```

偏移单位：`w*` 是 `wb` 的**字节**偏移（f16 视图下标 = 字节/2，f32 视图下标 = 字节/4，所以 f16/f32 数据必须 2/4 字节对齐）；
`a*`、`s*` 是 f32 元素下标；`q*` 是 int8 下标；`t*` 是 s32 下标。

## 指令表（`prog` 一行）

`p0 = op`。其余字段按 op 定义，未用字段填 0。

| op | 名字 | 字段 |
|---|---|---|
| 0 | EMBED | p1 w_off(token_embd, Q4_0) p2 tok_off p3 out a_off p4 batch p5 width |
| 1 | NORM | p1 x a_off p2 weight w_off(-1 无) p3 gate a_off p4 out a_off p5 rows p6 width p7 x_stride p8 out_stride p9 eps*1e12 p10 kind(0 Rms 1 L2 2 RmsSilu) p11 groups p12 x_batch_stride p13 out_batch_stride |
| 2 | QUANT | p1 x a_off p2 out q_off p3 scales a_off p4 elements |
| 3 | LINEAR | p1 weight w_off p2 x off（f32: a_off，int8: q_off）p3 out a_off p4 type(0 F32 1 Q4_0 2 Q4_1 3 Q5_K 4 Q6_K) p5 batch p6 in_dim p7 out_dim p8 epilogue(0 None 1 Residual 2 SiluMul 3 Sigmoid 4 SoftplusAffine) p9 epi data a_off p10 bias w_off p11 scale w_off p12 x_scales a_off p13 quantized(0/1) |
| 4 | CONV | p1 x a_off p2 weight w_off p3 out a_off p4 seq_row0 p5 batch p6 channels p7 taps |
| 5 | GDN | p1 qkv a_off p2 alpha a_off p3 beta a_off p4 out a_off p5 seq_row0 p6 batch p7 heads p8 key_heads p9 key_dim p10 value_dim |
| 6 | ROPE | p1 x a_off(原地) p2 cos w_off p3 sin w_off p4 seq_row0 p5 batch p6 heads p7 width p8 rot |
| 7 | CACHE | p1 k a_off p2 v a_off p3 seq_row0 p4 batch p5 width |
| 8 | ATTN | p1 q a_off p2 qg a_off p3 out a_off p4 seq_row0 p5 batch p6 heads p7 kv_heads p8 width |
| 9 | ARGMAX | p1 x a_off p2 ids tok_off p3 batch p4 width |

`seqs` 行 `seq_row0 + b` 描述 batch 行 `b`：`[k_off, v_off, window_off, rec_off, past]`，偏移是 `st` 的 f32 下标。
KV 布局 `[(past+1)][kv_heads][width]`；GDN window 是 `[taps][channels]`，recurrent 是 `[heads][key_dim][value_dim]`。

## 量化块布局（引擎 packed layout）

- Q4_0（18B，32 值）：`d f16 @0`，`qs[16] @2`。元素 `i`：字节 `qs[i & 15]`，`i<16` 取低 nibble，否则取高 nibble；`w = d * (q - 8)`。
- Q4_1（20B，32 值）：`d f16 @0`，`m f16 @2`，`qs[16] @4`；`w = d * q + m`。
- Q5_K（176B，256 值，8 组 x 32）：`d f16 @0`，`dmin f16 @2`，`scales[12] @4`，`qh[32] @16`，`qs[128] @48`。
  元素 `(group g, lane l)`：`ql = qs[(g>>1)*32 + l]`，奇数组取高 nibble；`high = (qh[l] >> g) & 1`；`q = low | high<<4`；
  `(sc, mn) = scale_min(g)`；`w = d*sc*q - dmin*mn`。`scale_min`：`g<4` 时 `sc = scales[g]&63, mn = scales[4+g]&63`；
  否则 `i=g-4`：`sc = (scales[8+i]&15) | ((scales[i]>>6)<<4)`，`mn = (scales[8+i]>>4) | ((scales[4+i]>>6)<<4)`。
- Q6_K（210B，256 值）：`ql[128] @0`，`qh[64] @128`，`scales[16] s8 @192`，`d f16 @208`。
  元素 `(g, l)`：`rem=g&3, chunk=g>>2`；`low_byte = chunk ? ql[64 + (rem&1)*32 + l] : ql[(rem&1)*32 + l]`；
  `qh_byte = qh[chunk*32 + l]`；`nib = (rem>>1) ? low_byte>>4 : low_byte&15`；`q = (nib | (((qh_byte >> 2*rem)&3)<<4)) - 32`；
  `w = d * scales[g*2 + (l>>4)] * q`。
- F32：直接 f32。

## 激活量化（Q4_0/Q4_1/Q5_K 的 linear 输入）

每 32 值一块：`max_abs = max|x|`，`scale = max_abs/127`，`inv = scale>0 ? 1/scale : 0`，
`q = round_half_even(x*inv)`（int8，自然顺序，不做 lane-major 重排）。scale 写到 `scales a_off[block]`。
Q4_0 linear：`sum_block( (Σ_i (nib_i - 8) * q_i) * (d * scale) )`（整数点积再乘 scale）。
Q4_1：`d*scale*Σ nib*q + m*scale*Σ q`。Q5_K：逐元素 `w * (scale * q)`。Q6_K 和 F32：f32 激活，不量化。

## Epilogue（linear 输出，`index = token*out_dim + row`）

`None: v`；`Residual: v + data[index]`；`SiluMul: v * silu(data[index])`；`Sigmoid: sigmoid(v)`；
`SoftplusAffine: softplus(v + bias[row]) * scale[row]`（`softplus(x) = x>20 ? x : log(1+exp(x))`）。
`silu(x) = x * sigmoid(x)`，`sigmoid(x) = 1/(1+exp(-x))`。

## 工作约定

- 每个 op 只改自己的 `ops/<name>.inc` 和 `tests/test_<name>.cu`，不改 `mk.co.in` 和别人的片段。
- 每个 op 必须带 standalone 测试，对 CPU reference 比数值，`tests/run_test.sh <name>` 通过才算完成。
- 数值要和 `kernel/cuda/megakernel.cu` 的 op 语义一致；求和顺序不同可以，容差见顶部。

## 构建与验证

- 单 op：`tests/run_test.sh <name>...`，默认 `MK_BLOCKS=4`，也要用 `MK_BLOCKS=1`、`7` 各跑一遍。
- 安装：`MK_INSTALL=1 build_co.sh`（默认 456 个 block = 114 SM x 4 resident，128 寄存器）把生成的 kernel 装进 `../generated/megakernel_croqtile.cu`。`megakernel_launch` 之前检查 `megakernel_resident_blocks() >= kMkBlocks`，不满足返回 Unsupported。
- 整模型：`INSTINCT_CUDA_DECODE_DISPATCH=megakernel-croqtile`；对 conventional 的 logits 对比见 `inference/tests/unit/test_cuda_megakernel_croqtile.cpp`（`INSTINCT_TEST_MODEL` 指向 GGUF）。
- host 侧每步把各层 KV/GDN state gather 进 state arena、跑完再 scatter 回去（baseline 的代价，之后可以让 state 直接常驻 arena）。
