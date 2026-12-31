# Pokemon: reproduction guide

Pokemon is the KV cache management design evaluated in *Pokemon: Efficient KV Cache
Management for Personal Agents*. It is implemented in this repository, where the engine
ID is `instinct`. This guide covers the dependencies, the input data, and the scripts
that run the serving experiments against SGLang, vLLM and llama.cpp.

All commands run from the repository root.

## 1. Environment

The experiments were run on:

| Component | Version |
|---|---|
| GPU | NVIDIA H800 PCIe 80 GB, one or two (Hopper is required by the FA3 and CroqTile kernels) |
| Driver / CUDA | 590.48.01 / 13.0 |
| OS | Ubuntu 22.04 (the harness reads Linux `/proc` and calls `nvidia-smi`) |
| Build tools | GCC 11.4, CMake 3.22, Ninja 1.10 |
| Python | 3.10 for the harness (standard library only; the two plot scripts need `matplotlib`), 3.11 for the SGLang and vLLM environments |
| Other | `git-lfs`, `zstd`, [`uv`](https://docs.astral.sh/uv/), the Hugging Face CLI (`hf`) |

Each server uses up to 32 GiB of host memory as its KV cache tier. Model files take about
35 GB of disk, and the AgentX trace 1.8 GB.

```bash
git clone https://github.com/SyntaxArchmage/instinct.git
cd instinct
git lfs pull --include "benchmark/data/workload_a/*,benchmark/data/agentx/*"
```

If Git LFS is unavailable for the AgentX trace, `benchmark/data/agentx/fetch.sh`
downloads the same files from the public dataset and checks their SHA-256.

## 2. Dependencies

### 2.1 Pokemon server

The build needs the runtime headers of [CroqTile](https://github.com/LancerLab/croqtile) and
[CUTLASS](https://github.com/NVIDIA/cutlass) 4.2.1. Neither needs to be built.

```bash
git clone https://github.com/LancerLab/croqtile.git ../croqtile
git -C ../croqtile checkout 343660252690a1c5bcd160b299adca9a40bfe6be
git clone --depth 1 --branch v4.2.1 https://github.com/NVIDIA/cutlass.git ../cutlass

cmake -S . -B var/defaults/croq -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DINSTINCT_WITH_CUDA=ON -DINSTINCT_KV_F16=ON \
  -DINSTINCT_WITH_CROQTILE=ON -DCROQTILE_ROOT="$PWD/../croqtile" \
  -DCUTLASS_ROOT="$PWD/../cutlass" -DINSTINCT_WITH_FA3=ON
cmake --build var/defaults/croq --target instinct-server
```

The harness checks these options in `var/defaults/croq/CMakeCache.txt` and refuses to run
a different build.

### 2.2 llama.cpp

The pinned commit is in `benchmark/llama_cpp.ref`.

```bash
BUILD=0 benchmark/setup_llama_cpp.sh       # clone into third_party/llama.cpp
cmake -S third_party/llama.cpp -B var/llama-build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DLLAMA_CURL=OFF
cmake --build var/llama-build --target llama-server -j
```

### 2.3 SGLang and vLLM

```bash
uv venv --python 3.11 var/envs/sglang
uv pip install --python var/envs/sglang/bin/python \
  sglang==1.0.1 torch==2.15.0 transformers==5.19.0

uv venv --python 3.11 var/envs/vllm
uv pip install --python var/envs/vllm/bin/python \
  vllm==0.36.0 torch==2.14.0 transformers==5.27.1
```

## 3. Data

### 3.1 Model weights

Pokemon and llama.cpp load the Q4_0 GGUF; SGLang and vLLM load the INT4 checkpoint.

```bash
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-Q4_0.gguf \
  --local-dir var/models/unsloth/Qwen3.8-27B-GGUF
hf download RedHatAI/Qwen3.8-27B-INT4 --local-dir var/models/RedHatAI/Qwen3.8-27B-INT4
sha256sum var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
          var/models/RedHatAI/Qwen3.8-27B-INT4/model.safetensors
```

Expected SHA-256:

```
ede16c7b36e578ca87a8c70e011e4b4633a32c831c0ce76d0f474582384e671d  Qwen3.8-27B-Q4_0.gguf
fd5c287e3a03f30b0e53fd5fe66ec90ab5fdd94807f7f8df699cca3ae9534910  model.safetensors
```

The INT4 checkpoint asks for an FP8 KV cache. For a comparison at equal KV precision
(16 bit on every system), create a view of the checkpoint without that directive; the
weights are linked, not copied.

```bash
python3 - <<'EOF'
import json, pathlib

source = pathlib.Path('var/models/RedHatAI/Qwen3.8-27B-INT4')
view = source.with_name(source.name + '-kv16')
view.mkdir(exist_ok=True)

def strip(node):
    if isinstance(node, dict):
        return {key: strip(value) for key, value in node.items() if key != 'kv_cache_scheme'}
    return [strip(item) for item in node] if isinstance(node, list) else node

for path in source.iterdir():
    if path.name not in ('config.json', '.verified') and not (view / path.name).exists():
        (view / path.name).symlink_to(path.resolve())
config = json.loads((source / 'config.json').read_text())
(view / 'config.json').write_text(json.dumps(strip(config), indent=2) + '\n')
EOF
```

### 3.2 Workloads

All three workloads are replayed with synthetic token content. Only request lengths,
prefix sharing and order come from the traces.

| Paper | ID | Source | Preparation |
|---|---|---|---|
| A | `owner` | One user's agent request records, without text | In the repository: [`benchmark/data/workload_a/`](benchmark/data/workload_a/README.md) |
| B | `agentx` | [`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) (Apache-2.0), a coding-agent trace | In the repository (Git LFS): `benchmark/data/agentx/` |
| C | `freeinference` | [`harvardMadsys/freeinference_agentic_trace`](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace) (CC BY 4.0) | Extract as below |

Workload C keeps 24 sessions of one user-week from the pinned dataset revision. The
extraction reads all 119 daily shards from one directory (about 17 minutes on our host).

```bash
hf download harvardMadsys/freeinference_agentic_trace --repo-type dataset \
  --revision f65ece8f88f53e3d4e86766b565b8bc3f79344b1 \
  --include "release/*/traces/*.jsonl.zst" --local-dir var/freeinference-trace

# one flat directory: release/<week>/traces/<day>.jsonl.zst -> release_<week>_traces_<day>.jsonl.zst
mkdir -p var/freeinference-shards
(cd var/freeinference-trace && find release -name '*.jsonl.zst') | while read -r path; do
  ln -sf "$PWD/var/freeinference-trace/$path" "var/freeinference-shards/${path//\//_}"
done

python3 benchmark/harness/cache_retention_fixture.py var/freeinference-shards \
  --out var/freeinference.jsonl
sha256sum var/freeinference.jsonl
# c18c6d6b312f6f3c1b82c8abad1ce6e62400e16a72359a11d16e0d10219df30a
```

### 3.3 Where the harness looks

| Input | Path |
|---|---|
| Pokemon server | `var/defaults/croq/inference/instinct-server` |
| llama.cpp server | `var/llama-build/bin/llama-server` |
| GGUF weights | `var/models/unsloth/Qwen3.8-27B-GGUF/` |
| SGLang / vLLM environments | `var/envs/{sglang,vllm}/` |
| INT4 16-bit KV view | `var/models/RedHatAI/Qwen3.8-27B-INT4-kv16/` |
| FreeInference fixture | `var/freeinference.jsonl` |

Set `SERVING_INPUTS=<dir>` to keep the last three under a directory other than `var/`.

## 4. Running the experiments

The replay, the VRAM limit, the metrics and the framework shims live in
`benchmark/harness/serving_lib/`.

### 4.1 Check the setup

```bash
python3 -B -m unittest discover -s benchmark/harness -p test_serving_replay.py
python3 -B benchmark/harness/serving_matrix.py --fast 60 --dry-run     # list the jobs, no GPU
python3 -B benchmark/harness/serving_matrix.py --fast 60 --gpus 0 \
  --tiers 24 --workloads owner --lanes 1 --tag check                    # one cell per engine
```

The last command should end with `4/4 complete`.

### 4.2 Experiments

`--gpus` lists the GPUs to use; each runs one job at a time. `--fast 60` measures a 60 s
serving window per job; without it, the whole trace is replayed.

| Experiment | Command (prefix `python3 -B benchmark/harness/`) |
|---|---|
| End to end: workloads A, B, C at 24 / 48 / 80 GB, one session | `serving_matrix.py --fast 60 --lanes 1 --gpus 0 1 --tag e2e` |
| Goodput across memory budgets | `serving_scaling.py --fast 60 --panels memory --gpus 0 1 --tag memory` |
| Goodput across 1 / 2 / 4 / 8 concurrent sessions, 48 GB | `serving_matrix.py --fast 60 --workloads owner --tiers 48 --lanes 1 2 4 8 --gpus 0 1 --tag lanes` |
| Goodput across context lengths and task counts | `serving_scaling.py --fast 60 --panels context tasks --gpus 0 1 --tag scale` |
| Four concurrent sessions at 24 GB | `serving_matrix.py --fast 60 --workloads owner --tiers 24 --lanes 4 --gpus 0 --tag c4` |
| Host cache on / off under memory pressure | `serving_pressure.py --gpus 0 1 --tag pressure` |
| Ablation: host tier, residency, admission | `serving_ablation.py --gpus 0 1 --tag ablation` |
| Ablation: requests sharing a prefix (fan-out) | `serving_fanout.py --gpu 0 --tag fanout` |

The end-to-end table has one row per job in `summary.csv`; rerun with `--workloads` or
`--tiers` to measure a part of it.

The admission ablation also needs a build with admission off:

```bash
cmake -S . -B var/ablation/no-admission -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DINSTINCT_WITH_CUDA=ON -DINSTINCT_KV_ADMISSION=OFF \
  -DINSTINCT_KV_F16=ON -DINSTINCT_WITH_CROQTILE=ON -DCROQTILE_ROOT="$PWD/../croqtile" \
  -DCUTLASS_ROOT="$PWD/../cutlass" -DINSTINCT_WITH_FA3=ON
cmake --build var/ablation/no-admission --target instinct-server
```

The cross-model results on Mistral Small use a separate port of the engine that is not
part of this branch.

### 4.3 Results and plots

Each run writes `benchmark/results/serving-<suite>/<mode>/<tag>/`:

- `manifest.json`: the planned jobs, settings and input hashes.
- `summary.csv`: one row per job with TTFT, TPOT, latency, goodput, recomputed tokens,
  energy per output token and peak memory. Failed jobs stay as `failed` rows.
- one directory per job with the server log, the per-request record `replay.json` and
  the memory samples.

Two offline plot scripts read a matrix run at four concurrent sessions, such as the `c4`
run above (timeline and metrics), or a full matrix measured with `--lanes 4` (end-to-end
bars):

```bash
run=benchmark/results/serving-qwen38-27b-matrix/fast/c4
python3 -B benchmark/harness/serving_concurrency.py "$run" --output "$run/figures"
python3 -B benchmark/harness/serving_e2e.py "$run" --output "$run/figures"
```

### 4.4 Notes

- Repeating a command with the same `--tag` resumes it. If an input or a setting changed,
  the harness asks for a new tag. To rerun a failed job, move its directory away or use a
  new tag.
- `vram_cap.py` emulates the capacity of a smaller card by holding the rest of the VRAM.
  Compute and bandwidth remain those of the H800.
- A job fails if another process uses its GPU while it runs.
- All systems run without programmatic dependent launch and without CUDA graphs, except
  for the launches inside FlashAttention-3 (`PLAIN` in `serving_replay.py`).
- Absolute numbers depend on the GPU, driver and host; expect run-to-run variation,
  especially in 60 s windows.
