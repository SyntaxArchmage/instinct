# benchmark/

外部基线与竞品测量。**不是**单元测试。所有依赖 llama.cpp 的数值对比也在这里，
`inference/` 不依赖任何外部引擎。

| 目录 | 内容 |
|---|---|
| `include/benchmark/` + `src/` | `instinct_benchmark`：`compare.h`（bitwise/tolerance）、`reference.h`（ggml reference ops） |
| `tool/` | `benchmark-tool` CLI + `llama-logits`（reference dump backend） |
| `tests/` | reference 自身的标量校验（`benchmark.reference`） |
| `compare_logits.sh` | 端到端 last-token logits parity workflow |
| `compare_generation.sh` | 端到端 greedy generation（token 流）parity workflow |
| `parity_common.sh` | 两个 parity workflow 的共享 preamble |
| `compare_throughput.sh` | matched-protocol engine vs llama.cpp throughput 对比 |
| `baseline/` | 竞品与 engine 基线：`llama_cpp.sh`、`instinct.sh`（prefill/decode smoke） |
| `results/` | 输出，gitignored |

## llama.cpp 依赖

`llama.cpp` 是本 module 的固定依赖，由脚本获取并编译，不入库。commit 固定在
`llama_cpp.ref`：

```bash
benchmark/setup_llama_cpp.sh            # 按 llama_cpp.ref 拉取并构建，CUDA=1
benchmark/setup_llama_cpp.sh <git-ref>  # 临时覆盖 ref
BUILD=0 benchmark/setup_llama_cpp.sh    # 只拉源码；默认 build 编译 ggml，E2E 时再编译 llama
```

commit 记录在 setup 输出与每次结果的 `.meta.json` 中。

## 运行

```bash
scripts/model-weights/download-gguf.sh
benchmark/baseline/llama_cpp.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf
```

Engine prefill/decode smoke（同一 prompt/decode 步数，结果写 `results/`）：

```bash
INSTINCT_BUILD_DIR=build-cuda BACKEND=cuda PROMPT=128 DECODE=16 CHUNK=128 REPS=3 \
  benchmark/baseline/instinct.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf
```

Matched-protocol 对比（同一 PROMPT/DECODE/DEPTH/REPS；engine 用 `CHUNK=PROMPT`
对齐 llama.cpp 的单批 prefill；协议细节见
[`docs/design/09-benchmark-tool.md`](../docs/design/09-benchmark-tool.md)）：

```bash
PROMPT=128 DECODE=16 REPS=3 \
  benchmark/compare_throughput.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf
```

`compare_throughput.sh` 依次跑 `llama_cpp.sh` 和 `instinct.sh`，解析两边结果写
`results/compare_*.json` 并打印 t/s 与 ratio。

H800 cold smoke（Qwen3.8-27B Q4_0，engine REPS=3，llama REPS=1；8-token linear
weight reuse、Q4_0/Q4_1/F32 lane mapping、1024-thread rms_norm、GDN column-block
split、decode split-KV attention、`linear` epilogue（residual / silu_mul / sigmoid / softplus_affine）、model-level 单 sync、
rope table 缓存、
`conv1d_silu` / merged Q/K L2）：
- llama.cpp：`llama-bench -ngl 999 -fa on -ctk f16 -ctv f16 -p 128 -n 0 -r 1`
  为 prefill 1924.8 t/s；`-p 0 -n 16 -d 128 -r 1` 为 decode 72.2 t/s（depth 128）。
- instinct CUDA backend：prefill 373 t/s（128/0.343 s，CHUNK=128）、decode 当前 64.9 t/s（32-step 协议见下）
  （decode 该次测量是在未提交的工作树上得到的，meta 记为 `dirty: true`）。

当前 CUDA 路径仍是 bring-up（无 flash attention、8-token linear weight reuse），
且 engine 是 cold 进程测量（REPS=3）；prefill 的 engine 是 1 个 128-token forward，
llama.cpp 是单批 128，decode 两边均为 depth 128。decode 的演进：24.6 → 37.0 来自
4-unit lane mapping 与 model-level 单 sync，37.2 → 39.6 来自宽 block rms_norm 与
gdn_scan 的 column/key 切分，39.6 → 44.3 来自
decode split-KV attention，44.3 → 46.4 来自 Q5_K 的 Tokens=1 lane mapping，
46.4 → 47.3 来自 linear_residual epilogue，47.3 → 48.2 来自 silu_mul 折进
linear/rms_norm 写回，48.2 → 48.6 来自 GDN beta/alpha 折进 linear epilogue，
prefill 110.3 → 116.8 t/s 来自 8-token prefill tile；116.8 → 237.0 t/s 来自 prefill
tile 的 4-row warp tiling（同一份 activation 复用给 4 个 output row）；237.0 → 323 t/s
来自 Q4_0 prefill 全 tile 的 int8 dp4a（量化 activation；engine 内部 cpu↔cuda 的对比
从 1e-4 改为 tolerance）；323 → 340 t/s 来自 prefill chunk 默认 64 → 128（128-token
prompt 的 forward 边界从 2 次降到 1 次，0.396 → 0.375 s）；340 → 344 t/s 来自
gdn_scan 去掉每 token 的双 `__syncthreads`（0.3756 → 0.3716 s）；344 → 373 t/s 来自
Q5_K prefill full tile 的 int8 dp4a（0.3716 → 0.3432 s；activation 量化口径变化，
real-model prefill `max_abs` 0.113 → 0.159，tolerance 0.3，见 design 09 §6）。decode 始终 seq=1、
只走 Rows=1，chunk 改动不影响它；gdn_scan 在 decode 是 tokens=1，实测不变
（~64.9 t/s）；
48.6 → 50.6 为 run-to-run 漂移，50.6 → 52.9 来自 decode shape 的 lane loop 4x
unroll，52.9 → 61.3 来自 Q4_0 decode 的 Rows=1 dp4a（activation 量化）与 quantize
kernel 的 64-thread block，61.3 → 63.0 来自共享 normed 的 projection 组复用一次
量化，63.0 → 64.9 来自 `rms_norm_q4` 把量化 fuse 进 norm kernel（8 lanes/block、
float4；均 3 × 32-step runs，中位）。unroll 2/8、6 blocks/SM 与 Rows=4 decode dp4a 均低于当时
baseline（见 design 08）。rope table cache 只省掉每个 chunk 一次的 host 生成与 H2D（decode 每
token `past` 都变，不命中），对 decode 无贡献。这组数字用于跟踪优化，不作公平性能结论；同参数对比用
`compare_throughput.sh`。

`var/` 是默认 `INSTINCT_HOME`；改到其它磁盘时用 `$INSTINCT_HOME/models/...`。

输出三份：`<prefix>.meta.json`（commit、dirty、llama-bench 版本、model sha256、reps、NGL/FA/KV）、
`<prefix>.prefill.json`、`<prefix>.decode.json`。`instinct.sh` 输出
`<prefix>.meta.json` + `<prefix>.json`（prefill/decode 样本与均值）。

## 公平性

- 同 quant、同 context 分档、同 reps；KV 默认 `f16/f16`，可用 `KV=` 覆盖。
- 每次记录 llama.cpp commit 与 model sha256；重复跑可用 `MODEL_SHA256=` 跳过重算。
- decode 用 `-p 0`，prefill 不计。

## 新增 baseline

实现 `baseline/<name>.sh`：接受 model 参数，产出 meta + 分阶段输出，只写 `results/`。

## 数值对比（与 llama.cpp）

benchmark 的 public tool 是 `benchmark-tool`（`instinct_benchmark` 库 + CLI），
`llama-logits` 是端到端 comparison 的 reference dump backend。设计见
[`docs/design/09-benchmark-tool.md`](../docs/design/09-benchmark-tool.md)。
`inference/tests` 只有 kernel 的算子级测试通过 `instinct_benchmark_test` 引用
`benchmark/compare.h` 与 `benchmark/reference.h`；model/block 测试使用独立 golden 值。
reference 自身的正确性由 `benchmark/tests` 校验。生产 target 不依赖 benchmark。

| 层 | 比较方式 | 说明 |
|---|---|---|
| dequant | **bitwise**（memcmp） | 与 `ggml` 的 `dequantize_row_*` 逐字节一致 |
| 单算子 | ULP / 相对误差 | 与 llama.cpp CPU reference 对齐 |
| block 输出 | 绝对/相对容差 | fp32 下 max abs diff |
| 最终 logits | 容差 + top-1 一致 + KL/top-10 读数 | `compare_logits.sh`；分层口径见 09 §6 |
| token 流 | `matched_prefix` | `compare_generation.sh`；见 09 §7 |

**不承诺跨实现 bitwise**：summation order、FMA、SIMD 与 exp/cos 实现不同，独立实现的浮点结果
天然不同。整模型 bitwise 只在共享同一份 kernel 代码时成立，这与 kernel module「导入多元实现」
的目标冲突。

## 端到端 logits parity

默认 benchmark build 只编译 ggml；op parity 不需要 llama。端到端 logits parity 需要
`INSTINCT_WITH_BENCHMARK_E2E=ON`（会编译 llama CPU）：

```bash
cmake -B build-bench -S . -G Ninja \
  -DINSTINCT_WITH_BENCHMARK=ON -DINSTINCT_WITH_BENCHMARK_E2E=ON
cmake --build build-bench
benchmark/compare_logits.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf 1,2,3,4
# CUDA engine: add CUDA to the same tree and select it at runtime
cmake -B build-bench -S . -G Ninja \
  -DINSTINCT_WITH_BENCHMARK=ON -DINSTINCT_WITH_BENCHMARK_E2E=ON \
  -DINSTINCT_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-bench
BACKEND=cuda benchmark/compare_logits.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf 1,2,3,4
```

脚本用同一个 build tree 的 engine（`inference/instinct-cli --logits-out`）和 llama.cpp
（CPU、硬件默认线程数、F32 KV、flash attention 关闭）并行 dump 最后一个 token 的
logits，然后由 `benchmark-tool compare --top1 --topk 10` 裁决 tolerance 与
argmax，并打印 KL 与 top-10 overlap。
`BACKEND=cpu|cuda` 选择 engine model（默认 cpu），reference 始终是 llama.cpp CPU。
`KEEP=1` 会把 dump 留在 `benchmark/results/logits/`；`PREFILL_CHUNK` 控制 engine 的
分块 prefill。长 prompt 的容差口径与基线见
[`docs/design/09-benchmark-tool.md`](../docs/design/09-benchmark-tool.md) §6，不在此重复。

## 端到端 generation parity

logits 只覆盖一个位置；generation 覆盖连续 decode 的 KV/GDN state：

```bash
BACKEND=cuda INFERENCE_BUILD_DIR=build-cuda \
  benchmark/compare_generation.sh var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  "$(seq -s, 1 128)" 16
```

`PENALTY_LAST_N/REPEAT/FREQ/PRESENT` 让两条 leg 用同一组 repetition penalty。
engine 用 `--max-new-tokens N --tokens-out FILE` 走 `generate()` 的 greedy 路径，
reference 用 `llama-logits --gen-tokens N --gen-out FILE`（到 EOS 提前停止），
`benchmark-tool tokens` 打印 `matched_prefix`。口径与读数见
[`09`](../docs/design/09-benchmark-tool.md) §7。

