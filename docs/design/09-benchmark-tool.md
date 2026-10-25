# 09 — benchmark module：作为 tool 提供正确性校验

## Context

之前的写法把 benchmark 当成「只跑性能的脚本集」，并把数值对比说成「以后放在 compare/」。
这是错的。benchmark 的职责本来就包含**正确性校验**：它持有外部 reference（llama.cpp/ggml），
因此它应该是可被引用的模块，而不只是 shell。

约束：

- 正确性对比发生在 benchmark，不在 `inference/`。
- `benchmark/` 封装成一个 tool（库 + 一个可执行文件）。
- `inference/tests` 做**算子级**精度对比时，直接引用 benchmark 的接口。
- 生产 target（`kernel` / `models` / `apps`）**不依赖** benchmark。

## Decision

### 1. 形态：库 + 一个 tool

```
benchmark/
  CMakeLists.txt
  llama_cpp.ref                  # 固定的 llama.cpp commit
  setup_llama_cpp.sh             # 克隆 / 构建；BUILD=0 只拉源码
  include/benchmark/
    compare.h        # bitwise / tolerance 比较，返回 Diff
    reference.h      # ggml-backed reference ops
  src/
    compare.cpp
    reference_ggml.cpp
  tool/
    main.cpp         # benchmark-tool
  tests/
    test_reference.cpp   # reference 自身的标量校验
  baseline/          # llama_cpp.sh（性能 baseline）
  results/           # gitignored
```

- `instinct_benchmark`：静态库，链接 ggml 的 CPU 构建。只 add_subdirectory
  `third_party/llama.cpp/ggml`，不编译 llama 的 model/runtime；llama.cpp 的 CMake 配置
  全在本 module 内，根 `CMakeLists.txt` 只负责打开 `INSTINCT_WITH_BENCHMARK`。
- `instinct_benchmark_test`：INTERFACE target，携带 include path 与
  `INSTINCT_HAVE_BENCHMARK`；测试只 link 它，不各自复制编译定义。
- `benchmark-tool`：CLI，当前只有 `compare` 子命令；是否需要 `baseline` 见 OPEN。
- `baseline/*.sh` 保留：性能基线仍是脚本，调用 `benchmark-tool` 或 `llama-bench`。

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
| linear / lm_head | `ggml_mul_mat` | 相对误差 |
| sigmoid / silu / softplus | `ggml_sigmoid` / `ggml_silu` / `ggml_softplus` | ULP |
| residual add | `ggml_add` | **bitwise** |
| rope（partial NeoX / MRoPE） | `ggml_rope_multi`（sections 全零） | 相对误差 |
| causal GQA attention | `ggml_mul_mat` + `ggml_soft_max` 显式组合 | 相对误差 |
| conv1d | `ggml_ssm_conv` | 相对误差 |
| gated delta net | `ggml_gated_delta_net` | 相对误差 |
| gated RMSNorm（norm × silu） | `ggml_rms_norm` + `ggml_silu` + `ggml_mul` | 相对误差 |

attention 不用 `ggml_flash_attn_ext`：reference 要固定 scale、causal mask 与 GQA repeat 的
确切语义，显式组合 `mul_mat` → `scale` → `diag_mask_inf` → `soft_max` → `mul_mat` 才与
inference 的数学定义一一对应。`ggml_rope_multi` 的 MRoPE sections 全零时退化为 partial
NeoX，覆盖 Qwen3.8-27B 的 `rot=64`。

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
- llama.cpp 的 `add_subdirectory(ggml)` 与 `GGML_CUDA` 选项都在 `benchmark/CMakeLists.txt`；
  根 CMake 不感知 ggml，也不编译 llama 的 model/runtime。
- `benchmark/tool` 与 `benchmark/tests` 依赖 `instinct_benchmark`；`instinct_benchmark`
  依赖 `ggml`（CPU）。
- llama.cpp ref 固定在 `benchmark/llama_cpp.ref`，`setup_llama_cpp.sh` 默认读取它；
  `BUILD=0` 只 fetch 源码，供 CI 的 CPU job 使用。
- GPU 性能基线仍由 `baseline/llama_cpp.sh` 驱动已构建的 `llama-bench`。
- CI：CPU job 先 `CUDA=0 BUILD=0 benchmark/setup_llama_cpp.sh`，再以
  `-DINSTINCT_WITH_BENCHMARK=ON` 构建（ggml 随主工程编译）并跑测试；
  GPU job 负责 CUDA baseline。

### 6. 数值政策

| 层 | 方式 |
|---|---|
| dequant | bitwise |
| 单算子 | `compare_floats`，容差写在测试里 |
| block / logits | benchmark-tool 端到端比较，容差 + top-1 |

**不承诺跨实现 bitwise**：summation order、FMA、SIMD、exp/cos 都不同；bitwise 只在共享同一份
kernel 代码时成立。

### 7. 边界

- benchmark 可以依赖 llama.cpp/ggml；`inference/` 不可以。
- benchmark 不进入生产 binary；生产 target 不 link benchmark。
- benchmark 不包含 model block 逻辑；它只提供 reference 与比较。

## Tradeoffs

- 开启 benchmark 会显著增加构建时间（ggml + llama）。
- benchmark 的 reference 是 CPU；GPU kernel 的 parity 仍要在 GPU job 里跑。
- 测试依赖外部 checkout，需要 setup 脚本先跑；CI 与本地都要接受这个前置。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| benchmark 只做性能、不做正确性 | 与需求冲突；reference 本来就在 benchmark |
| 把 reference 放进 `inference/` | 生产 core 会依赖 llama.cpp，边界失效 |
| 用 hardcoded numpy 期望值代替 reference | 无法覆盖全部 quant 类型与算子，且更新成本高 |
| 通过 llama.cpp CLI 解析文本做算子级对比 | 拿不到中间 tensor，无法算子级比较 |
| 每个测试自己写 reference | 重复实现，容易与真实 ggml 行为偏离 |

## OPEN

- `benchmark-tool` 的子命令是否需要 `baseline`，还是性能基线完全留给 shell 脚本？
