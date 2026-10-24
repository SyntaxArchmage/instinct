# benchmark/

外部基线与竞品测量。**不是**单元测试。

| 目录 | 内容 |
|---|---|
| `baseline/` | 竞品脚本：`llama_cpp.sh`（已实现）；exllamav3 / vLLM 后续追加 |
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
