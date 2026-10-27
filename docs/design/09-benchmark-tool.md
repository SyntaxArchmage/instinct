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

1. engine：`instinct-cli --backend <cpu|cuda> --model ... --tokens ... --logits-out
   ours.f32`。
2. reference：`llama-logits --model ... --tokens ... --out llama.f32`。
   llama.cpp 用 CPU（`n_gpu_layers=0`）、硬件默认线程数（row-split，线程数不改变
   logits）、F32 KV、flash attention 关闭，与 CPU f32 reference 的语义对齐。
3. engine 与 llama 两条 leg 并行；`benchmark-tool compare ... --top1` 打印 top-1
   （含 margin）并裁决：tolerance 超限或 `--top1` 下 argmax 不一致都返回非零。
   脚本输出 model/tokens/backend/llama commit/容差；`KEEP=1` 把两份 dump 留在
   `benchmark/results/logits/<model>_<backend>_<tokens>/`，便于调容差时只重跑 compare。

基线（smoke-level：单 prompt、单 quant、单次测量；Qwen3.8-27B Q4_0，tokens `1,2,3,4`）：

```text
top1: actual=5 (margin ...) expected=5 (margin ...) match
max_abs=0.226829  max_rel=740.96（接近 0 的 expected，用 atol 兜底）
默认 atol=0.25 / rtol=1e-3：0 mismatches
```

CUDA backend（`BACKEND=cuda`，同 prompt）：

```text
top1: actual=5 (11.2912798, margin 1.11787319)
      expected=5 (11.2921333, margin 1.1037426) match
max_abs=0.226833  max_rel=740.91
默认 atol=0.25 / rtol=1e-3：0 mismatches
```

这组数字只说明该 prompt 上的 parity smoke 通过；prompt 长度、多 quant、top-1 margin
分布与容差收紧见 OPEN。差异来自 llama.cpp 的 quantized activation path 与 Q4_0 vec_dot；
CPU engine 是 dequantized f32 + 朴素 dot，CUDA engine 是 fused quant dot + warp
reduction；两者 summation order/FMA 均不同，不承诺 bitwise。

`benchmark-tool` 是 public tool；`llama-logits` 是 opt-in 内部 backend。
`compare_logits.sh` 只以 external process 调用 engine binary，不 link/include `inference/`。

### 7. 数值政策

| 层 | 方式 |
|---|---|
| dequant | bitwise |
| 单算子 | `compare_floats`，容差写在测试里 |
| 整模型 logits | `compare_logits.sh`：atol/rtol + top-1 一致；基线见 §6 |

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

- logits parity 的 prompt 长度 / 多 quant 覆盖与容差收紧。
