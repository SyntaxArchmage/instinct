# 09 — benchmark module：作为 tool 提供正确性校验

## Context

之前的写法把 benchmark 当成「只跑性能的脚本集」，并把数值对比说成「以后放在 compare/」。
这是错的。benchmark 的职责本来就包含**正确性校验**：它持有外部 reference（llama.cpp/ggml），
因此它应该是可被引用的模块，而不只是 shell。

约束：

- 正确性对比发生在 benchmark，不在 `inference/`。
- `benchmark/` 的 public tool 是 `benchmark-tool`（库 + CLI）；`llama-logits` 是
  opt-in 的 reference dump backend。
- `inference/tests` 做**算子级**精度对比时，直接引用 benchmark 的接口。
- 生产 target（`kernel` / `models` / `apps`）**不依赖** benchmark。

## Decision

### 1. 形态：库 + tool（benchmark-tool + llama-logits）

```
benchmark/
  CMakeLists.txt
  llama_cpp.ref                  # 固定的 llama.cpp commit
  setup_llama_cpp.sh             # 克隆 / 构建；BUILD=0 只拉源码
  compare_logits.sh              # 端到端 logits parity workflow
  compare_throughput.sh          # matched-protocol engine vs llama.cpp throughput
  include/benchmark/
    compare.h        # bitwise / tolerance 比较，返回 Diff
    reference.h      # ggml-backed reference ops
  src/
    compare.cpp
    reference_ggml.cpp
  tool/
    main.cpp         # benchmark-tool
    llama_logits.cpp # llama-logits（reference dump backend）
  tests/
    test_reference.cpp   # reference 自身的标量校验
  baseline/          # llama_cpp.sh、instinct.sh（性能 baseline，不含 workflow）
  results/           # gitignored
```

- `instinct_benchmark`：静态库，链接 ggml 的 CPU 构建；reference op 只用 ggml。
- 默认 build 只 add_subdirectory `third_party/llama.cpp/ggml`；`INSTINCT_WITH_BENCHMARK_E2E=ON`
  时才 add_subdirectory 根目录并链接 `llama`，供 `llama-logits` 使用。
- `instinct_benchmark_test`：INTERFACE target，携带 include path 与
  `INSTINCT_HAVE_BENCHMARK`；测试只 link 它，不各自复制编译定义。
- `benchmark-tool`：public tool，当前只有 `compare` 子命令；性能基线与 matched
  comparison 留给脚本，不新增 `baseline` 子命令。
- `llama-logits`：reference dump backend，不是第二个 public tool；`compare_logits.sh`
  用它和 engine 的 `--logits-out` 产出 raw f32，再交给 `benchmark-tool compare`。
- `baseline/*.sh` 保留：性能基线仍是脚本，`llama_cpp.sh` 调用 `llama-bench`，
  `instinct.sh` 用 `instinct-cli --benchmark` 记录 engine prefill/decode smoke
  （backend/prompt/chunk/decode/reps 写入 meta）。`compare_throughput.sh` 是
  cross-engine workflow（与 `compare_logits.sh` 同级），用统一
  PROMPT/DECODE/DEPTH/REPS 依次跑两边（engine 用 `CHUNK=PROMPT` 对齐 llama.cpp
  的单批 prefill），解析结果写 `compare_*.json` 并打印 t/s 对比。
- 两层脚本通过 `STAMP`/`MODEL_SHA256` env 对齐输出路径与 hash，compare 不再解析
  子脚本的人类可读日志。

### 2. 接口（覆盖 Qwen3.8-27B 全部算子）

llama.cpp 是完整 reference，必须覆盖模型用到的每一个算子，而不是只做 dequant。

```cpp
// reference.h — 每个函数返回 false 表示参数非法、或 ggml 拒绝该 type/shape；不 abort
bool dequantize(int ggml_type, const void* src, std::size_t elements, float* dst);
bool embedding_lookup(const void* table, int type, int token, int hidden, float* out);
bool rms_norm(const float* x, const float* weight, int n, float eps, float* out);
bool l2_normalize_heads(const float* x, int heads, int dim, float eps, float* out);
bool linear(const void* w, int w_type, const float* x, int out_dim, int in_dim, float* y);
bool sigmoid(const float* x, int n, float* out);
bool silu(const float* x, int n, float* out);
bool softplus(const float* x, int n, float* out);
bool residual_add(const float* a, const float* b, int n, float* out);
bool rope(const float* v, int rot, float freq_base, int position, float* out);
bool attention(const float* q, const float* k, const float* v, int seq,
               int heads, int kv_heads, int head_dim, float* out);
bool conv1d(const float* input, const float* kernel, int channels, int kernel_size,
            int seq, float* out);
bool gdn(const float* q, const float* k, const float* v, const float* gate,
         const float* beta, int seq, int k_heads, int v_heads, int state_dim,
         float* out, float* state);
```

`benchmark-tool` 的 `compare` 子命令消费这些 reference 的输出与 `inference` 的 dump。

### 3. 算子覆盖与对比方式

| Qwen3.8-27B 算子 | ggml reference | 对比 |
|---|---|---|
| dequantize（F32/Q4_0/Q4_1/Q5_K/Q6_K/Q8_0） | `dequantize_row_*` | **bitwise** |
| embedding lookup | `ggml_get_rows` | **bitwise**（整行复制） |
| rms_norm（hidden / per-head） | `ggml_rms_norm` | ULP / 相对误差 |
| l2_normalize_heads | `ggml_rms_norm` + `ggml_scale` | 相对误差 |
| linear（f32 weights） | `ggml_mul_mat` | 相对误差 |
| linear（quantized weights） / lm_head | `ggml_dequantize_row_*` + F32 `ggml_mul_mat` | 相对误差 |
| sigmoid / silu / softplus | `ggml_sigmoid` / `ggml_silu` / `ggml_softplus` | ULP |
| residual add | `ggml_add` | **bitwise** |
| rope（partial NeoX / MRoPE） | `ggml_rope_multi`（sections 全零） | 相对误差 |
| causal GQA attention | `ggml_mul_mat` + `ggml_soft_max` 显式组合 | 相对误差 |
| conv1d | `ggml_ssm_conv` | 相对误差 |
| gated delta net | `ggml_gated_delta_net` | 相对误差 |
| gated RMSNorm（norm × silu） | `ggml_rms_norm` + `ggml_silu` + `ggml_mul` | 相对误差 |
| 整模型 last-token logits | llama.cpp `llama_decode` | 容差 + top-1（`compare_logits.sh`） |

attention 不用 `ggml_flash_attn_ext`：reference 要固定 scale、causal mask 与 GQA repeat 的
确切语义，显式组合 `mul_mat` → `scale` → `diag_mask_inf` → `soft_max` → `mul_mat` 才与
inference 的数学定义一一对应。`ggml_rope_multi` 的 MRoPE sections 全零时退化为 partial
NeoX，覆盖 Qwen3.8-27B 的 `rot=64`。

quantized linear 的 reference 必须先用 `dequantize_row_*` 展开成 F32，再做 F32
`mul_mat`。ggml 对 quantized 权重的 `mul_mat` 会同时量化 activation（vec_dot），
不是 inference 的 exact-f32-activation 语义；它只能作为 tolerance 参考，不能作为
bitwise oracle。

采样（sampler）不算算子：它依赖 RNG 与采样链，由端到端 compare 按 top-1/分布验证。

### 4. 测试如何引用

`inference/tests/unit/*` 在 `INSTINCT_WITH_BENCHMARK=ON` 时 link
`instinct_benchmark_test`：

```cpp
#include "benchmark/compare.h"
#include "benchmark/reference.h"

std::vector<float> expected(elements);
CHECK(benchmark::dequantize(type, src, elements, expected.data()));
const auto diff = benchmark::compare_exact(actual, expected.data(), elements * sizeof(float));
CHECK(diff.exact);
```

- 只有 kernel 的算子级测试（`test_dequant`、`test_kernel_ops`）引用 benchmark。
- model/block 级测试不引用 benchmark；它们用独立计算的 numpy golden 值验证 block 组合，
  端到端对比由 benchmark-tool 完成。这样避免把 reference 的 block 拼装逻辑复制进
  `inference/tests`，也避免 model 测试反向定义 reference 语义。
- benchmark reference 自身的正确性（embedding / attention / conv1d / gdn / compare 语义）
  由 `benchmark/tests/test_reference.cpp` 与标量实现对比，不依赖 `inference/`。
- 测试没有 benchmark 时（选项关闭）跳过对应 case，不伪造期望值。

### 5. 构建

- `INSTINCT_WITH_BENCHMARK`（默认 OFF）。开启时要求 `third_party/llama.cpp` 存在。
- 默认 benchmark build 只加 `ggml`（CPU），reference 库与 operator parity tests 只需它。
- `INSTINCT_WITH_BENCHMARK_E2E`（默认 OFF，需同时开 benchmark）额外 add_subdirectory
  llama.cpp 根目录并构建 `llama-logits`；它不是 standalone build，tools/tests/examples/
  server 默认 OFF，只强制 `GGML_CUDA=OFF`。
- llama.cpp ref 固定在 `benchmark/llama_cpp.ref`，`setup_llama_cpp.sh` 默认读取它；
  `BUILD=0` 只 fetch 源码，供 CI 的 CPU job 使用。
- GPU 性能基线仍由 `baseline/llama_cpp.sh` 驱动已构建的 `llama-bench`。
- CI：CPU job 先 `CUDA=0 BUILD=0 benchmark/setup_llama_cpp.sh`，再以
  `-DINSTINCT_WITH_BENCHMARK=ON` 构建（只 ggml）并跑测试；E2E 需要模型权重，手动/本地开。
  GPU job 负责 CUDA baseline。

### 6. 端到端 last-token logits parity

构建（单 build tree 同时含 engine 与 reference）：

```bash
cmake -B build-bench -S . -G Ninja \
  -DINSTINCT_WITH_BENCHMARK=ON -DINSTINCT_WITH_BENCHMARK_E2E=ON
cmake --build build-bench
benchmark/compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]

# CUDA engine: same tree, add CUDA at configure time
cmake -B build-bench -S . -G Ninja \
  -DINSTINCT_WITH_BENCHMARK=ON -DINSTINCT_WITH_BENCHMARK_E2E=ON \
  -DINSTINCT_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-bench
BACKEND=cuda benchmark/compare_logits.sh <model.gguf> <token,ids> [atol] [rtol]
```

`compare_logits.sh` 默认 `BENCH_BUILD_DIR=build-bench`，engine 也用同一个 build tree
的 `inference/instinct-cli`；`INFERENCE_BUILD_DIR` 可覆盖为独立 CUDA engine build。
`BACKEND=cpu|cuda` 选择 engine model（默认 cpu），reference 始终是 llama.cpp CPU。
流程：

1. engine：`instinct-cli --backend <cpu|cuda> --model ... --tokens ... --prefill-chunk 64
   --logits-out ours.<backend>.f32`。`--logits-out` 走与 generation 相同的 Session 分块
   prefill（`PREFILL_CHUNK`，默认 64），只有最后一个 chunk 计算 logits，因此 parity
   覆盖 KV/GDN state 的延续。
2. reference：`llama-logits --model ... --tokens ... --out llama.f32`。
   llama.cpp 用 CPU（`n_gpu_layers=0`）、硬件默认线程数（row-split，线程数不改变
   logits）、F32 KV、flash attention 关闭，与 CPU f32 reference 的语义对齐。
3. engine 与 llama 两条 leg 并行；`benchmark-tool compare ... --top1` 打印 top-1
   （含 margin）并裁决：tolerance 超限或 `--top1` 下 argmax 不一致都返回非零。
   脚本输出 model/tokens/backend/llama commit/容差；`KEEP=1` 把两份 dump 留在
   `benchmark/results/logits/<model>_<token-count>_<hash>/`，内含与 backend 无关的
   `llama.f32` 和 `ours.<backend>.f32`；长 token list 不会超过文件名长度限制。换
   backend 或调容差时直接对 kept files 重跑 compare（脚本不隐式复用 dump，避免把旧
   reference 与新的 model/commit/chunk 静默配对）：

```bash
build-bench/benchmark/benchmark-tool compare \
  benchmark/results/logits/<dir>/ours.cuda.f32 \
  benchmark/results/logits/<dir>/llama.f32 --atol 0.3 --rtol 1e-3 --top1
```

基线（smoke-level：单 prompt、单 quant、单次测量；Qwen3.8-27B Q4_0，tokens `1,2,3,4`）：
max_rel=740.96（接近 0 的 expected，用 atol 兜底），默认 atol=0.25 / rtol=1e-3 下
0 mismatches；CPU 与 CUDA 的完整读数见下表 1..4 行。

长 prompt 覆盖（chunked prefill、KV/GDN state 与长位置 RoPE；同 quant、同 reference）：

| tokens | top1 (engine / llama cpu / llama gpu) | max_abs engine cpu↔cuda | max_abs llama cpu↔gpu | max_abs engine↔llama cpu | max_abs engine↔llama gpu |
|---|---|---|---|---|---|
| 1..4 | 5 (1.118) / 5 (1.104) / 5 (1.027) | 0.00002 | 0.430 | 0.227 | 0.308 |
| 1..64 | 1 (3.286) / 1 (3.138) / 1 (3.216) | 0.00003 | 0.421 | 0.264 | 0.347 |
| 1..79 | 59656 (0.221) / **62290 (0.007)** / 59656 (0.427) | 0.00005 | 0.910 | 0.521 | 0.832 |
| 1..80 | 5259 (0.328) / 5259 (1.433) / **56077 (0.233)** | 0.00008 | 1.670 | 2.515 | 1.540 |
| 1..100 | 158752 (0.722) / 158752 (0.733) / 158752 (0.101) | 0.00003 | 1.264 | 0.835 | 1.514 |
| 1..128 | 222 (4.762) / 222 (4.587) / 222 (5.120) | 0.00002 | 0.604 | 0.255 | 0.518 |

括号内是 top-1 margin。`llama gpu` 来自同一个 pinned commit 的 CUDA 构建（temporary
`n_gpu_layers=99` 的 dump，未进 repo），只用于界定 reference 自身的 backend spread。

同一批 dump 的分布级指标（top-1 之外的判别力）：

| tokens | KL engine↔llama cpu | KL engine↔llama gpu | KL llama gpu↔cpu | KL engine cpu↔cuda |
|---|---|---|---|---|
| 1..4 | 5.4e-04 | 1.5e-03 | 2.1e-03 | 8.2e-12 |
| 1..64 | 7.1e-04 | 6.2e-04 | 7.1e-04 | 6.7e-12 |
| 1..79 | 6.4e-03 | 9.4e-03 | 2.5e-02 | 6.6e-13 |
| 1..80 | 2.4e-01 | 4.6e-02 | 3.0e-01 | 4.4e-10 |
| 1..100 | 2.1e-02 | 1.0e-01 | 6.1e-02 | 1.8e-11 |
| 1..128 | 5.4e-04 | 1.7e-03 | 3.5e-03 | 2.5e-12 |

跨实现 KL 与 llama.cpp 自身 backend 间的 KL 同量级（80 token 时 reference 内部
3.0e-01 甚至更大）；engine 自身 cpu↔cuda 的 KL 在 1e-12..1e-10。

```bash
BACKEND=cuda INFERENCE_BUILD_DIR=build-cuda \
  benchmark/compare_logits.sh <model.gguf> "$(seq -s, 1 128)" 0.3 1e-3
```

读数（engine 内部一致、reference 内部不一致）：

- engine 自己的 CPU 与 CUDA 在所有长度上都在上表第一列的量级（差异比任何跨实现差异
  小 3–4 个数量级）；chunked prefill 与单批 forward 在 CPU 上 byte-identical，在
  CUDA 上只在 chunk=1 时差 4.8e-6（单 token tile 的 reduction 顺序）。所以长 prompt
  的差异不是 engine 的 KV/GDN state 延续或分块逻辑。
- **llama.cpp 自己的 CPU 与 CUDA 实现之间就相差 0.42–1.67**，且比 engine↔llama 的差
  还大或在同一量级。`max_abs` 因此是 LLM 采样路径的 prompt-dependent 量，不是某个
  tolerance 可以参考的稳定上界。
- 4..128 中 top-1 只有两处不一致（79/80 token），两次都是 margin 很小的那一方在
  reference 的两个 backend 之间自己翻转。

因此验收口径按层次写：

1. engine 内部（cpu vs cuda）：`max_abs ≤ 1e-4`，超限即视为 bug。当前没有自动检查，
   靠对同一 prompt 跑两个 backend 后比 dump。
2. engine↔llama：`benchmark-tool` 目前只有 `--top1`（argmax + margin）与 atol，没有
   KL / top-10 模式，脚本的 exit code 仍是「任一 element 超 atol 或 argmax 不同即
   失败」的机械判据。判读规则是人的读数口径：**只有 expected margin 明显大于上表的
   backend spread 时**，top-1 一致才有判别力；margin 小于 spread 的 prompt 只记录
   margin，MISMATCH 不视为回归。把这条规则变成 tool 的 flag 见 OPEN。
3. atol 只用于固定 prompt 的回归——每个 prompt 用自己的表内基线；**没有全局 atol
   适用于任意 prompt**，默认 0.25 只对应 4-token baseline。

上表的 llama gpu spread 是临时 binary 得到的，pinned commit 或 GPU 变化后需要重测；
把 `llama-logits --gpu-layers` 做成一等选项（E2E build 目前强制 `GGML_CUDA=OFF`）、
把 KL / top-10 指标加进 `benchmark-tool`、以及把第 2 层的 margin 规则做成 tool flag，
都留在 OPEN。

差异来源：llama.cpp 用自己的量化 activation path（Q4_0 vec_dot，activation 也被量化）
与它自己的 GDN/attention 实现；CPU engine 是 dequantized f32 + 朴素 dot，CUDA engine
是 fused quant dot + warp reduction；llama.cpp 的 CPU 与 CUDA backend 又是两套实现。
summation order/FMA/activation 精度都不同，因此不承诺单一容差（bitwise 的边界见 §7）。

`benchmark-tool` 是 public tool；`llama-logits` 是 opt-in 内部 backend。
`compare_logits.sh` 只以 external process 调用 engine binary，不 link/include `inference/`。

### 7. 数值政策

| 层 | 方式 |
|---|---|
| dequant | bitwise |
| 单算子 | `compare_floats`，容差写在测试里 |
| 整模型 logits | `compare_logits.sh`：atol/rtol + top-1；分层验收与基线见 §6 |

**不承诺跨实现 bitwise**：summation order、FMA、SIMD、exp/cos 都不同；bitwise 只在共享同一份
kernel 代码时成立。

### 8. 边界

- benchmark 可以依赖 llama.cpp/ggml；`inference/` 不可以。
- benchmark 不进入生产 binary；生产 target 不 link benchmark。
- benchmark 不包含 model block 逻辑；它只提供 reference 与比较。

## Tradeoffs

- 默认 benchmark build 只加 ggml；`INSTINCT_WITH_BENCHMARK_E2E=ON` 额外编译 llama，
  带来显著的构建时间与磁盘占用。
- benchmark 的 reference 是 CPU；GPU kernel 的 parity 仍要在 GPU job 里跑。
- 测试依赖外部 checkout，需要 setup 脚本先跑；CI 与本地都要接受这个前置。
- `compare_throughput.sh` 做到 parameter-matched，不是 measurement-matched：
  llama-bench 复用已加载模型并丢弃 warmup，engine 每个 rep 都是 cold process；
  engine 用 `CHUNK=PROMPT` 测的是单批 prefill 上限，不是 operational default
  （64-token chunk）。因此数字用于同参数跟踪，不宣称绝对公平。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| benchmark 只做性能、不做正确性 | 与需求冲突；reference 本来就在 benchmark |
| 把 reference 放进 `inference/` | 生产 core 会依赖 llama.cpp，边界失效 |
| 用 hardcoded numpy 期望值代替 reference | 无法覆盖全部 quant 类型与算子，且更新成本高 |
| 给 `benchmark-tool` 加 `baseline` 子命令 | orchestration 是两个外部进程 + 第三方 JSON；留在 shell 更薄，tool 只负责 f32 compare |
| 通过 llama.cpp CLI 解析文本做算子级对比 | 拿不到中间 tensor，无法算子级比较 |
| 每个测试自己写 reference | 重复实现，容易与真实 ggml 行为偏离 |

## OPEN

- logits parity 的多 quant 覆盖；按 prompt 的容差表；把 `llama-logits --gpu-layers`
  做成一等选项，并在 `benchmark-tool` 加 KL / top-10 指标与 margin-gated top-1
  （见 §6）。
