# benchmark/

外部基线与竞品测量。**不是**单元测试。所有依赖 llama.cpp 的数值对比也在这里，
`inference/` 不依赖任何外部引擎。

| 目录 | 内容 |
|---|---|
| `baseline/` | 竞品脚本：`llama_cpp.sh`（已实现）；exllamav3 / vLLM 后续追加 |
| `compare/` | 数值对比：reference dump、bitwise / tolerance 比较工具（后续） |
| `results/` | 输出，gitignored |

## llama.cpp 依赖

`llama.cpp` 是本 module 的固定依赖，由脚本获取并编译，不入库：

```bash
benchmark/setup_llama_cpp.sh            # 默认 third_party/llama.cpp，CUDA=1
benchmark/setup_llama_cpp.sh <git-ref>  # 固定到 tag / commit
```

commit 记录在 setup 输出与每次结果的 `.meta.json` 中。

## 运行

```bash
scripts/model-weights/download-gguf.sh
benchmark/baseline/llama_cpp.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf
```

`var/` 是默认 `INSTINCT_HOME`；改到其它磁盘时用 `$INSTINCT_HOME/models/...`。

输出三份：`<prefix>.meta.json`（commit、llama-bench 版本、model sha256、reps、NGL/FA/KV）、
`<prefix>.prefill.json`、`<prefix>.decode.json`。

## 公平性

- 同 quant、同 context 分档、同 reps；KV 默认 `f16/f16`，可用 `KV=` 覆盖。
- 每次记录 llama.cpp commit 与 model sha256；重复跑可用 `MODEL_SHA256=` 跳过重算。
- decode 用 `-p 0`，prefill 不计。

## 新增 baseline

实现 `baseline/<name>.sh`：接受 model 参数，产出 meta + 分阶段输出，只写 `results/`。

## 数值对比（与 llama.cpp）

benchmark 本身是一个 tool：`instinct_benchmark` 库 + `benchmark-tool` CLI，设计见
[`docs/design/09-benchmark-tool.md`](../docs/design/09-benchmark-tool.md)。
`inference/tests` 通过 `benchmark/compare.h` 与 `benchmark/reference.h` 做算子级精度对比；
生产 target 不依赖 benchmark。

| 层 | 比较方式 | 说明 |
|---|---|---|
| dequant | **bitwise**（memcmp） | 与 `ggml` 的 `dequantize_row_*` 逐字节一致 |
| 单算子 | ULP / 相对误差 | 与 llama.cpp CPU reference 对齐 |
| block 输出 | 绝对/相对容差 | fp32 下 max abs diff |
| 最终 logits | 容差 + top-1 一致 | argmax 相同 |

**不承诺跨实现 bitwise**：summation order、FMA、SIMD 与 exp/cos 实现不同，独立实现的浮点结果
天然不同。整模型 bitwise 只在共享同一份 kernel 代码时成立，这与 kernel module「导入多元实现」
的目标冲突。

