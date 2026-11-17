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
  compare_generation.sh          # 端到端 greedy generation（token 流）parity workflow
  parity_common.sh               # 两个 parity workflow 的共享 preamble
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
  suite/
    suite.v1.json      # versioned readout suite（case catalog + tiers + parity）
  harness/
    bench.py           # stdlib-only readout（run/accept/gate/report/parity）
    test_bench.py
  baseline/          # llama_cpp.sh、instinct.sh（manual smoke）+ committed readout baseline
  results/           # gitignored
```

- `instinct_benchmark`：静态库，链接 ggml 的 CPU 构建；reference op 只用 ggml。
- 默认 build 只 add_subdirectory `third_party/llama.cpp/ggml`；`INSTINCT_WITH_BENCHMARK_E2E=ON`
  时才 add_subdirectory 根目录并链接 `llama`，供 `llama-logits` 使用。
- `instinct_benchmark_test`：INTERFACE target，携带 include path 与
  `INSTINCT_HAVE_BENCHMARK`；测试只 link 它，不各自复制编译定义。
- `benchmark-tool`：public tool，子命令 `compare`（f32）与 `tokens`（i32 token 流）；
  性能基线与 matched comparison 留给脚本，不新增 `baseline` 子命令。
- `llama-logits`：reference dump backend，不是第二个 public tool；`compare_logits.sh`
  用它和 engine 的 `--logits-out` 产出 raw f32 交给 `benchmark-tool compare`，
  `compare_generation.sh` 用它和 `--tokens-out` 产出 token 流交给
  `benchmark-tool tokens`。
- `baseline/*.sh` 保留为 manual smoke；versioned readout（suite / committed baseline /
  gate）由 [19](19-perf-readout.md) 定义，`harness/bench.py` 以 stdlib + subprocess 实现。
  `llama_cpp.sh` 调用 `llama-bench`，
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
| 整模型 last-token logits | llama.cpp `llama_decode` | 容差 + top-1 + KL/top-k 读数（`compare_logits.sh`，§6） |
| 整模型 greedy token 流 | llama.cpp `llama_sampler_init_greedy` + `llama_decode` | `matched_prefix`（`compare_generation.sh`，§7） |

attention 不用 `ggml_flash_attn_ext`：reference 要固定 scale、causal mask 与 GQA repeat 的
确切语义，显式组合 `mul_mat` → `scale` → `diag_mask_inf` → `soft_max` → `mul_mat` 才与
inference 的数学定义一一对应。`ggml_rope_multi` 的 MRoPE sections 全零时退化为 partial
NeoX，覆盖 Qwen3.8-27B 的 `rot=64`。

quantized linear 的 reference 必须先用 `dequantize_row_*` 展开成 F32，再做 F32
`mul_mat`。ggml 对 quantized 权重的 `mul_mat` 会同时量化 activation（vec_dot），
不是 inference 的 exact-f32-activation 语义；它只能作为 tolerance 参考，不能作为
bitwise oracle。

采样（sampler）不算算子：它依赖 RNG 与采样链，由端到端 compare 按 top-1/分布验证；
greedy 的 token 流由 §7 的 generation parity 覆盖。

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
- E2E 子树强制 `CMAKE_BUILD_TYPE=Release` 与 `GGML_NATIVE=ON`：reference 的 logits
  随 CPU 代码路径变化（同源 -O2/-O3 在 79/80 token 上给出不同 argmax），所以 parity
  数字必须在固定构建下测量；`llama-logits` 打印 `llama_build:` 记录它自己的构建类型。
- `INSTINCT_WITH_BENCHMARK_E2E`（默认 OFF，需同时开 benchmark）额外 add_subdirectory
  llama.cpp 根目录并构建 `llama-logits`；它不是 standalone build，tools/tests/examples/
  server 默认 OFF，只强制 `GGML_CUDA=OFF`。
- llama.cpp ref 固定在 `benchmark/llama_cpp.ref`，`setup_llama_cpp.sh` 默认读取它；
  `BUILD=0` 只 fetch 源码，供 CI 的 CPU/GPU job 使用。
- GPU 性能基线仍由 `baseline/llama_cpp.sh` 驱动已构建的 `llama-bench`。
- CI：CPU job 先 `CUDA=0 BUILD=0 benchmark/setup_llama_cpp.sh`，再以
  `-DINSTINCT_WITH_BENCHMARK=ON` 构建（只 ggml）并跑测试；GPU job 用同一 pin 的
  llama.cpp source 以 `INSTINCT_WITH_BENCHMARK_E2E=ON` 构建 `llama-logits`，在
  smoke readout 前跑 `bench.py parity` 并把结果传给 gate。模型不存在时 GPU job
  跳过 parity/readout，也不构建 benchmark E2E。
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

1. engine：`instinct-cli --backend <cpu|cuda> --model ... --tokens ... --prefill-chunk 128
   --logits-out ours.<backend>.f32`。`--logits-out` 走与 generation 相同的 Session 分块
   prefill（`PREFILL_CHUNK`，默认 128），只有最后一个 chunk 计算 logits，因此 parity
   覆盖 KV/GDN state 的延续。
2. reference：`llama-logits --model ... --tokens ... --out llama.f32`。
   llama.cpp 用 CPU（`n_gpu_layers=0`）、硬件默认线程数（row-split，线程数不改变
   logits）、F32 KV、flash attention 关闭，与 CPU f32 reference 的语义对齐。
3. engine 与 llama 两条 leg 并行；`benchmark-tool compare ... --top1 --topk 10`
   打印 top-1（含 margin）、KL(P_expected || P_actual) 与 top-10 token set 的 overlap，
   并裁决：tolerance 超限或 `--top1` 下 argmax 不一致都返回非零；`--top1-margin V`
   在 ref/expected margin < V 时容忍 argmax mismatch（默认 0 = 不容忍）。
   `--json-out FILE` 把同一裁决写成 `instinct-compare.v1`
   （[schema](../../contract/schema/instinct-compare.v1.json)：mismatches /
   first_bad / max_abs / max_rel / top-1 / margin / KL / top-k overlap，非有限值记
   `null`），供 readout harness 读取而不解析人读文本。`benchmark-tool tokens`
   同样接受 `--json-out`，写出 `instinct-token-compare.v1`
   （[schema](../../contract/schema/instinct-token-compare.v1.json)：tokens /
   expected_tokens / matched_prefix / ok），让 generation parity 也带上它的
   等价性 metric。两个脚本都用 `PARITY_JSON_OUT` 转发这个路径。
   脚本输出 model/tokens/backend/llama commit/容差；`KEEP=1` 把两份 dump 留在
   `benchmark/results/logits/<model>_<token-count>_<hash>/`，内含与 backend 无关的
   `llama.f32` 和 `ours.<backend>.f32`；长 token list 不会超过文件名长度限制。换
   backend 或调容差时直接对 kept files 重跑 compare（脚本不隐式复用 dump，避免把旧
   reference 与新的 model/commit/chunk 静默配对）：

```bash
build-bench/benchmark/benchmark-tool compare \
  benchmark/results/logits/<dir>/ours.cuda.f32 \
  benchmark/results/logits/<dir>/llama.f32 --atol <atol> --rtol 1e-3 --top1 \
  --topk 10 --top1-margin 0.5
```

`<atol>` 取 suite 对应 entry 的值（`logits-4` = 0.3，`logits-128` = 0.52）。

基线（smoke-level：单 prompt、单 quant、单次测量；Qwen3.8-27B Q4_0，tokens `1,2,3,4`）：
默认 atol=0.25 / rtol=1e-3 下 0 mismatches，max_rel=3228（接近 0 的 expected，用 atol
兜底）；完整读数见下表 1..4 行。

reference 的构建被钉在 `benchmark/CMakeLists.txt`（E2E 子树强制 `CMAKE_BUILD_TYPE=Release`
与 `GGML_NATIVE=ON`），`llama-logits` 打印它自己的 `llama_build:`。下表就是这个
pinned Release reference 的读数；engine 侧是 **dp4a 之前**的 f32 CUDA，`eng cpu↔cuda`
列与下面的 8e-5 读数只对 f32 CUDA 成立，dp4a 之后的内部读数见验收口径第 1 条：

| tokens | top1 (engine / ref) | margin (engine / ref) | eng cpu↔cuda max_abs | eng↔ref max_abs | KL eng cpu↔cuda | KL eng↔ref |
|---|---|---|---|---|---|---|
| 1..4 | 5 / 5 | 1.118 / 1.197 | 0.00002 | 0.234 | 8.2e-12 | 7.4e-04 |
| 1..64 | 1 / 1 | 3.286 / 3.144 | 0.00003 | 0.228 | 6.7e-12 | 1.0e-03 |
| 1..79 | 59656 / 59656 | 0.221 / 0.032 | 0.00005 | 0.481 | 6.6e-13 | 4.3e-03 |
| 1..80 | 5259 / 5259 | 0.328 / 0.794 | 0.00008 | 2.089 | 4.4e-10 | 9.1e-02 |
| 1..100 | 158752 / 158752 | 0.722 / 0.711 | 0.00003 | 0.936 | 1.8e-11 | 2.2e-02 |
| 1..128 | 222 / 222 | 4.762 / 4.593 | 0.00002 | 0.308 | 2.5e-12 | 6.0e-04 |

```bash
BACKEND=cuda INFERENCE_BUILD_DIR=build-cuda \
  benchmark/compare_logits.sh <model.gguf> "$(seq -s, 1 128)" 0.52 1e-3
```

读数：

- 在 f32 CUDA（dp4a 之前）上，engine CPU 与 CUDA 在所有长度上 max_abs ≤ 8e-5、
  KL ≤ 1e-9，chunked prefill 与单批 forward 在 CPU 上 byte-identical、在 CUDA 上
  只在 chunk=1 时差 4.8e-6（单 token tile 的 reduction 顺序），所以当时长 prompt 的
  差异不是 KV/GDN state 延续或分块逻辑。dp4a 之后这条内部判据不再成立（见下面第 1
  条）：内部差异由 activation 量化主导，要单独验证 chunking/state 需回到 CPU 或
  f32 CUDA。
- engine↔ref 的 max_abs 在 0.23–2.09 之间随 prompt 变化，但 top-1 与 margin 在全部
  长度上都一致；KL 在 7e-4–9e-2。这是几套不同实现（llama.cpp 的量化 activation
  vec_dot、engine CPU 的 dequantized dot、engine CUDA 的 dp4a/f32 混合路径，以及
  不同的 GDN/attention 与 build）之间的正常量级。
- 同一批 prompt 上，**llama.cpp 自身**也有 0.17–1.67 的 spread：CPU -O2 vs -O3、
  同一 Release 的 CPU vs CUDA、以及两个独立 build tree。跨实现的 0.23–2.09 落在这个
  区间内，因此它不是 engine 单方面的偏差。

因此验收口径按层次写：

1. engine 内部（cpu vs cuda）：CPU 是 exact-f32 oracle，CUDA 的 Q4_0 所有 activation
   行（prefill full tile、tail 与 decode）与 Q5_K 的 prefill full tile 都走 int8 dp4a
   （见 [08](08-kernel-module.md) §10），所以内部一致性从 `≤ 1e-4` 改为 tolerance。
   9-token real-model 实测 prefill `max_abs` 0.159、decode 0.089、MTP 0.167；单层测试
   在 0.0016–0.048，容差按形状放大到 0.02–0.1。4/64/128-token 的旧读数
   （1.9e-5 / 0.146 / 0.135）产生于 tail/decode 仍走 f32 且 Q5_K 未量化的版本，需要
   重测。
   **top-1 一致仍是硬判据**，`max_abs` 只作为量级监控。op-level 的
   `test_cuda_linear` 对 exact lane 用 1e-4；对 quantized-activation 类型
   （Q4_0/Q5_K）的 128-token prefill case 用 0.02 band（与这里的 tolerance
   口径一致），它比较的是 dp4a 整数路径本身。
2. engine↔ref：`benchmark-tool compare` 除 atol 与 `--top1`（argmax + margin）外，
   总是报告 KL(P_expected || P_actual)，`--topk N` 再报告 top-N token set overlap；
   exit code 仍是 tolerance 与 argmax 的机械判据。top-1 一致只有在 ref margin 明显大于
   ref 自身 spread 时才有判别力，因此 `--top1-margin V` 在 ref/expected margin < V 时把
   argmax mismatch 降级为可容忍读数（默认 0 保持旧行为）；margin 很小的 prompt 仍以
   margin 与 KL 记录为主，MISMATCH 不视为回归。KL/overlap 只打印、不单独触发失败，
   避免给它们设一个没有依据的全局阈值。
3. atol 只用于固定 prompt 的回归——每个 prompt 用自己的表内基线；**没有全局 atol
   适用于任意 prompt**，默认 0.25 只对应 4-token baseline（该行 max_abs=0.234）。

ref 的 spread 依赖编译选项：pinned commit、编译器、`CMAKE_BUILD_TYPE` 或
`GGML_NATIVE` 变化后需要重测。E2E build 目前强制 `GGML_CUDA=OFF`，GPU reference 要
单独构建；`llama-logits --gpu-layers` 做成一等选项仍留在 OPEN。

差异来源：llama.cpp 用自己的量化 activation path（Q4_0 vec_dot，activation 也被量化）、
它自己的 GDN/attention 实现，且 CPU 代码路径随 -O2/-O3 变化；engine CUDA 的 Q4_0
prefill 现在同样量化 activation（dp4a，见 [08](08-kernel-module.md) §5），CPU engine
则是 dequantized f32 + 朴素 dot，CUDA 还是 fused quant dot + warp reduction。因此
不承诺单一容差（bitwise 的边界见 §9）。

### 7. 端到端 greedy generation parity

tokenizer 未落地前，logits parity 只能看一个位置；generation parity 看整条序列，能
暴露 KV/GDN state 在连续 decode 中的漂移。

```bash
BACKEND=cuda INFERENCE_BUILD_DIR=build-cuda \
  benchmark/compare_generation.sh <model.gguf> <token,ids> <n_tokens>
# 等价的两条 leg：
#   instinct-cli --tokens ... --max-new-tokens N --tokens-out ours.i32
#   llama-logits --tokens ... --gen-tokens N --gen-out llama.i32
#   benchmark-tool tokens ours.i32 llama.i32
```

- engine 侧走 `generate()`（与 serving 同一条 chunked prefill + step 路径，temperature
  固定为 0，penalties 照传），EOS 用模型自带的 `tokenizer.ggml.eos_token_id`；reference
  侧用 llama.cpp 自己的 sampler chain（`llama_sampler_init_penalties` → greedy），到
  EOS 提前停止。
- 设置 `PENALTY_LAST_N/REPEAT/FREQ/PRESENT` 时两条 leg 用同一组值；此时比较的是
  penalty 实现 + 模型状态，而不只是 greedy。pinned Release reference 下 4-token
  prompt 的 24-token 流在 `last_n=8 repeat=1.3 freq=0.1 present=0.1` 时整条 MATCH
  （engine CPU 与 CUDA 都是），未加 penalty 时第 4 个 token 就分叉。
- `benchmark-tool tokens` 比较 i32 序列，报告 `matched_prefix` 并只打印分叉前后的
  几个 token；长度不同不算 I/O 错误（一方先 EOS 是合法结果）。

对 pinned Release reference 的读数（4..128 token prompt，16 token greedy，`n/m` =
前缀一致 n 个后分叉）：

| prompt | eng cpu=cuda | eng vs ref |
|---|---|---|
| 1..4 | MATCH | 3/16 |
| 1..64 | MATCH | MATCH |
| 1..79 | MATCH | 12/16 |
| 1..80 | MATCH | MATCH |
| 1..100 | MATCH | MATCH |
| 1..112 | MATCH | MATCH |
| 1..128 | MATCH | MATCH |
| random 64 | MATCH | 3/32 |

（表的 generation 读数是 f32 CUDA 时代；当前 dp4a CUDA 在 1..128 有 near-tie，
见 [19 §4](19-perf-readout.md)。）

- **engine 的 CPU 与 CUDA 在全部 8 个 prompt 上给出完全相同的 token 流**。跨 backend
  的 token 流一致比 logits 的 1e-5 更严格：它要求每一步的 argmax 都不翻转。
- engine↔ref 的分歧只出现在 ref margin 很小的位置：1..4 的第三个 token（engine 12
  token 周期 vs ref 6 token 周期，分叉点 ref margin 仅 0.09）与 1..79（ref margin
  0.032）。其余长度整条 16 token 一致。
- 结论沿用 §6 的分层口径：generation 一致性只在 ref margin 足够大时有判别力；否则
  记录 `matched_prefix`，不当作回归。2026-11-13 起 suite 的 `generation-128`
  entry 标为 `gate: false`（near-tie，llama margin 0.112）：仍运行并记录
  `matched_prefix`，但不参与 parity 聚合。新增 blocking 的 `generation-64`
  （1..64 的 16-token 流 MATCH）保留 engine-vs-llama 的生成检查；`server-64` 与
  两个 logits entry 仍是 gate。advisory 只豁免 comparator 的 fail；timeout/
  artifact 缺失等 harness error 仍然 blocking；re-block 条件是 margin 稳定高于
  near-tie，或换到无 near-tie 的 prompt。

`benchmark-tool` 是 public tool；`llama-logits` 是 opt-in 内部 backend。
`compare_logits.sh` 只以 external process 调用 engine binary，不 link/include `inference/`。

### 9. 数值政策

| 层 | 方式 |
|---|---|
| dequant | bitwise |
| 单算子 | `compare_floats`，容差写在测试里 |
| 整模型 logits | `compare_logits.sh`：atol/rtol + top-1 + KL/top-k 读数；分层验收与基线见 §6 |
| 整模型 token 流 | `compare_generation.sh` + `benchmark-tool tokens`：`matched_prefix`，见 §7 |

**不承诺跨实现 bitwise**：summation order、FMA、SIMD、exp/cos 都不同；bitwise 只在共享同一份
kernel 代码时成立。

### 10. 边界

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

- logits / generation parity 的多 quant 覆盖；按 prompt 的容差表；把
  `llama-logits --gpu-layers` 做成一等选项（见 §6、§7）。
- reference 自身的 build-flag sensitivity：把 `llama_cpp.ref` 的构建参数（至少
  `CMAKE_BUILD_TYPE`）也钉住并记录进 meta，避免 O2/O3 漂移污染未来的容差表（见 §6）。
