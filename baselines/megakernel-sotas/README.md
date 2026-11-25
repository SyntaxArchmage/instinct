# Mega kernel baselines：一次性准备

此目录提供 Hazy、Cohere、Mirage、megakernel-zoo 四个公开实现，以及 PDL reproduction、
ThunderKittens dependency。它们是本次讨论的 donor set，不是行业穷尽清单。
源码 pins 在 [sources.lock.json](sources.lock.json)，保持 upstream licenses。

准备工作在这里提前完成并提交；Piano 只执行核心性能优化。实际完成度、源码/工具/binary
与 raw evidence identities 见 [preparation-readout.json](preparation-readout.json)。
Instinct 初始稳态分布见 [performance-readout.json](performance-readout.json)。

| Baseline | 当前可运行入口 | 与当前 Qwen Q4 case 的边界 |
|---|---|---|
| Hazy | pinned upstream persistent VM，114-SM H800；synthetic Llama1B 数值检查 | 不含 Qwen GDN/GGUF quant path |
| PDL | original VM reproduction，synthetic Llama1B 数值检查 | fixture/reproduction，非独立 Qwen baseline |
| Cohere | Python3.12/CUDA13 runtime、真实 GPU paged-KV/ABI tests | native North Mini Code/MoE；不是 Qwen program |
| Mirage | 本地 native package、编译的 CUDA graph 与 torch oracle | 该 primitive 证明 codegen/runtime，可比 Qwen program 不存在 |
| zoo | GGUF→BF16 adapter 实际运行完整 Qwen27B B1/4/8，finite/reset-replay | BF16 activation math；尚无独立 full-model oracle，不是 exact-case |
| Instinct | 三种 dispatch 的 matched correctness 与稳态 harness | 四个初始 passing cells；long-replay failure 明确保留 |

**当前 external exact-case count 为 0。** 模型/数学差异在 [PORTING.md](PORTING.md) 固定，
不能将 synthetic、component 或 BF16 timing 放进 Q4 matched 排名。这些边界不是 Piano
的 baseline-port 候选；循环借鉴已下载源码中的一个机制，改进真实 Instinct dispatch。

## 在当前机器准备和重建

从此 Instinct research worktree 根目录运行：

```bash
python3 baselines/megakernel-sotas/baseline.py fetch all
python3 baselines/megakernel-sotas/baseline.py inspect all
python3 baselines/megakernel-sotas/prepare.py toolchains

git -C baselines/megakernel-sotas/sources/cohere submodule update --init --recursive --depth 1
# Mirage runtime 使用 pip 的 pinned z3-solver；需要 cutlass/json source headers。
git -C baselines/megakernel-sotas/sources/mirage submodule update --init --depth 1 deps/cutlass deps/json

python3 baselines/megakernel-sotas/baseline.py build pdl
python3 baselines/megakernel-sotas/baseline.py build hazy
python3 baselines/megakernel-sotas/baseline.py build cohere
python3 baselines/megakernel-sotas/baseline.py build mirage
python3 baselines/megakernel-sotas/baseline.py build zoo --nvcc /usr/local/cuda/bin/nvcc

# GPU 0 空闲时串行执行；ThunderKittens 是 dependency，不是 model runner。
python3 baselines/megakernel-sotas/baseline.py native-smoke hazy --device 0
python3 baselines/megakernel-sotas/baseline.py native-smoke pdl --device 0
python3 baselines/megakernel-sotas/baseline.py native-smoke cohere --device 0
python3 baselines/megakernel-sotas/baseline.py native-smoke mirage --device 0
python3 baselines/megakernel-sotas/baseline.py native-smoke zoo --device 0
```

本机 prerequisites：已有 CUDA12.8/13、Python3.10 PyTorch2.11+cu130/gguf/transformers/einops、
C++ compiler、OpenSSL headers、uv。Toolchain script 建立 var/ 内的 CPython3.12 与 venv，
Cohere 使用独立 cp312 torch extension，复用已安装的 CUDA runtime `.so`；不全局替换环境。
Mirage 使用 isolated Rust1.85 与 upstream locked dependency graph。具体版本由 script/readout 固定。

所有 build adaptations 发生在 var/ 的 owned copies，downloaded sources 保持 pristine。
Hazy/PDL：SM count 与 attention storage padding；zoo：sm_90 retarget、GGUF 表示转换；
Mirage：Hopper-only native build。准备后的 baseline files/pins/math 是优化循环的 immutable inputs。

## Instinct 稳态 baseline

```bash
python3 baselines/megakernel-sotas/baseline.py matched instinct --max-batch 64 --stamp my-correctness
python3 benchmark/harness/megakernel_performance.py \
  --engine-build var/research/model-megakernel/build \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --batches 1,4,16 --contexts 128 --stamp my-steady-state
# 独立测 B1/context4096：--batches 1 --contexts 4096。
```

默认 10 warmups、50 timed steps、3 repetitions。Prefill/state clone/oracle/full-logits checks
在 timer 外；计时含 decode_batch 的 host plan/upload/sync/logits download，不能称 GPU-only。
各 mode 从相同 ragged histories 独立推进，并校验 logits、top1、cursor、single launch、scratch bitwise。

原始六-cell sweep 在 B4/context4096 长 replay 数值失败处停止；前三个 context128 cells 和
B1/context4096 的完整分布保留。B16/context4096 未完成。没有放宽 tolerance、隐藏失败或
为未测 cells 填数字。当前原始 prototype 仍明显慢于 conventional。

`freeze.py` 是一次性记录发布入口，用于本次准备结果；它会拒绝不完整的 native 准备、
changed source/binary、缺样本或未知失败，不属于 Piano loop。Raw reports/logs 在 var/ 或
benchmark/results/，readouts 记录其 hashes；生产 baseline gate 不改。
Readout 单列 measurement/publication runner hashes：初始 sweep 后 Python harness 仅改了
hash helper 和 eligibility thresholds 的读取，C++ fixture/binary/timer 未变。当前 runner 的
独立 adapter smoke 已记录；它不代替原 sweep 的稳态样本，旧 Python runner source 未归档。
发布时传 `--performance <raw-results.json> --adapter-smoke <current-smoke-results.json>`。

## Source 与 workflow 边界

Sources 在 `sources/<id>/`，独立 pinned Git checkouts，由本目录 `.gitignore` 排除。
Sources 位置由用户明确指定，所有权/运行态例外见 [design24](../../docs/design/24-megakernel-baseline-preparation.md)。
zoo checkout 保留全部 engines/eval/runner 源码，历史 runs archives 使用 sparse checkout；
需要时可 `git sparse-checkout disable`。未初始化 submodules 与实际使用的 dependency versions
明确记录，不能从一个 clean parent checkout 推导 native build 已成功。

Piano：`/home/albert/.codex/worktrees/3a80/piano-instinct-megakernel-rsi/recipes/workflows/instinct-megakernel-rsi.yml`，
说明：`recipes/instinct-megakernel-rsi/README.md`。它只含 preflight→plan→implement→verify→summary，
不下载、不安装、不做 baseline adapters 或 measurement bring-up。当前规则由
[design25](../../docs/design/25-megakernel-rsi-objectives.md) 更新：自主选方法，允许 performance
或真实 size-coverage capability KEEP，先保持 FP32 activations/KV 与原 GGUF quantized weights。
新增 size sweep：`megakernel_performance.py --extended-sizes --batches 1,4,16,32,64 --contexts 128`
（同时传 build/model/device/stamp）。B>16 conventional timing 为 unsupported，B3 oracle 仍验证。
启动前执行 `check_preparation.py`；它不启动 CUDA workload、不调用模型 provider、不预留 GPU。
扩展 fixture 的 build/smoke 由 preparation-readout.measurement_extension 记录；旧稳态样本保留。
CroqTile 已有 lifetime/HB-aware shared reuse，循环从 `.co` pipeline 复用它。

`freeze.py` is an initial-only publisher: it refuses to overwrite a preparation record
containing `measurement_extension`. Preserve the historical readout and append explicit
new evidence instead. Startup uses `check_preparation.py --require-prepared-binary`;
normal round checks record rebuilt candidate identity without requiring the initial binary hash.
