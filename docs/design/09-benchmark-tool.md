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
  include/benchmark/
    compare.h        # bitwise / tolerance 比较，返回 Diff
    reference.h      # ggml-backed reference ops
  src/
    compare.cpp
    reference_ggml.cpp
  tool/
    main.cpp         # benchmark-tool
  baseline/          # llama_cpp.sh（性能 baseline）
  results/           # gitignored
```

- `instinct_benchmark`：静态库，链接 ggml/llama 的 CPU 构建。
- `benchmark-tool`：CLI，子命令保持最少（`baseline` / `compare`），逻辑尽量薄。
- `baseline/*.sh` 保留：性能基线仍是脚本，调用 `benchmark-tool` 或 `llama-bench`。

### 2. 接口（最小）

```cpp
// compare.h
struct Diff {
    bool exact;            // bitwise
    std::size_t mismatches;
    double max_abs;
    double max_rel;
    std::size_t first_bad;
};
Diff compare_exact(const void* a, const void* b, std::size_t bytes);
Diff compare_floats(const float* a, const float* b, std::size_t n,
                    double atol, double rtol);

// reference.h
// ggml-backed oracle; returns false when ggml rejects the type/shape.
bool dequantize(int ggml_type, const void* src, std::size_t elements, float* dst);
```

后续按测试需要增加 reference op（`rms_norm`、`linear`、`attention`），**接口形态不变**。

### 3. 测试如何引用

`inference/tests/unit/*` 在 `INSTINCT_WITH_BENCHMARK=ON` 时链接 `instinct_benchmark`：

```cpp
#include "benchmark/compare.h"
#include "benchmark/reference.h"

std::vector<float> expected(elements);
CHECK(benchmark::dequantize(type, src, elements, expected.data()));
const auto diff = benchmark::compare_exact(actual, expected.data(), elements * sizeof(float));
CHECK(diff.exact);
```

- 算子级：dequant 用 bitwise；其余算子用 `compare_floats`。
- model/block 级不在 unit test 里做；由 benchmark-tool 的端到端 compare 完成。
- 测试没有 benchmark 时（选项关闭）跳过对应 case，不伪造期望值。

### 4. 构建

- `INSTINCT_WITH_BENCHMARK`（默认 OFF）。开启时要求 `third_party/llama.cpp` 存在。
- `benchmark/tool` 依赖 `instinct_benchmark`；`instinct_benchmark` 依赖 `ggml`/`llama`（CPU）。
- GPU 性能基线仍由 `baseline/llama_cpp.sh` 驱动已构建的 `llama-bench`。
- CI：CPU job 先跑 `benchmark/setup_llama_cpp.sh`，再以 `-DINSTINCT_WITH_BENCHMARK=ON` 构建并跑测试；
  GPU job 负责 CUDA baseline。

### 5. 数值政策

| 层 | 方式 |
|---|---|
| dequant | bitwise |
| 单算子 | `compare_floats`，容差写在测试里 |
| block / logits | benchmark-tool 端到端比较，容差 + top-1 |

**不承诺跨实现 bitwise**：summation order、FMA、SIMD、exp/cos 都不同；bitwise 只在共享同一份
kernel 代码时成立。

### 6. 边界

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

- 第一版 reference 只做 `dequantize`（bitwise），还是同时做 `rms_norm` / `linear`？
- `benchmark-tool` 的子命令是否需要 `baseline`，还是性能基线完全留给 shell 脚本？
