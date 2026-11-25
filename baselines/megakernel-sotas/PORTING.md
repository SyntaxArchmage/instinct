# 外部 baselines 的可运行边界与适配入口

本文件中的 `needs-port` 表示当前没有相同 case 的 adapter，不是认为该实现原理上无法支持。
这里记录已准备 native 入口与不能直接匹配的数学/模型边界。Piano 不执行 external adapter
或环境 bring-up；仅移植一个性能机制进 Instinct。另行 model port 才能改变此能力边界。

## Hazy / PDL

Hazy `include/controller/page_allocator.cuh`、`include/config.cuh`、`include/{loader,consumer,storer}.cuh`
负责 page reuse 与 roles；`demos/low-latency-llama/`、`megakernels/demos/latency/scheduler.py`
负责 Llama composition。PDL fork 保留 original persistent VM，`baseline.py build pdl` 和
`native-smoke pdl` 是本机已有条件下能实际运行的 native 路径。

H800 adaptation 在 var/ build copy：persistent VM 的 SM count 132→114，attention partition
storage pad 到 16 的倍数。Ancillary graph helper 内另有 132-SM QKV shape assertions，先按
upstream geometry 编译 helper，再 retarget VM；不能删除其 guard 后声称 PDL chain 已适配。
直接 PDL chain 的 114-SM schedule 仍是独立问题。新 run 不继承历史测量的 correctness 标记。

同 case 适配需要：用当前 GGUF packed weights 构建 64-layer Qwen program；新增 48 层 GDN
conv/recurrent state 与 gated attention；保持 Q4_0/Q4_1/Q5_K activation rounding；接入
同一 teacher-forced histories/logits oracle。不要把 synthetic Llama1B 的速度外推到 Qwen27B。
优先移植 page/role/调度接口的思想，与 Instinct 高效 device tiles 组合。

## Cohere

入口：`src/decode/{megakernel.cuh,schedule.py,runtime.cu,launch.cuh}`、`src/kv/`、`src/serving/`。
该实现为 North Mini Code BF16/MoE，支持其 release 的 B1–8/paged KV。它的 parallel
attention/MoE 能 overlap，不能把该结构依赖直接放进 Qwen 的串行 block。

Native build 使用 CMake≥3.24、Python≥3.12 development headers、CUDA 13+，以及 Git tree
固定的 `ext/ThunderKittens`、`ext/nanobind`（后者含 robin_map）。本机已准备隔离 CPython3.12/CMake3.31/CUDA13 环境，runtime 与 GPU KV/ABI tests 通过。
Native model checkpoint 不是当前 Qwen GGUF。重建入口：

```bash
git -C baselines/megakernel-sotas/sources/cohere submodule update --init --recursive
python3 baselines/megakernel-sotas/prepare.py toolchains
python3 baselines/megakernel-sotas/baseline.py build cohere
python3 baselines/megakernel-sotas/baseline.py native-smoke cohere --device 0
```

先核对 submodule/dependency licenses，不把另一个模型的下载作为统一 Qwen case 的替代。
实际 matched port 需要新增 Qwen GDN task、GGUF weight adapter、quantized linear task，
重建 schedule 与 KV/state binding。值得迁移的是 per-SM dependency counters、TMA pipeline、
role functions/`setmaxnreg`；已有 shared arena reuse 不需重新发明。
Embedding/initial norm 在其 kernel 外；比较时要计入，不能只比较 body latency。

## Mirage

入口：`python/mirage/` 的 persistent-kernel API、`include/mirage/persistent_kernel/` 与
对应 runtime、`demo/`/`examples/` 中的模型 programs（以实际 checkout 的路径为准）。
先读 pinned `README.md`、`INSTALL.md`、`setup.py`，初始化 Git tree 指定的
`deps/{cutlass,json}`；本机用 pinned pip z3-solver 的 headers/library，保留未初始化的
z3 source pin。再在 var/ 下的隔离环境按其 CUDA backend 配置构建。
Native package/build 与 GPU graph oracle 的实际状态以 preparation-readout.json 为准；
setup 已从性能循环移除。Hopper-only build、Rust/Cython/z3 toolchains 由 prepare.py 固定。

Qwen3 demo 不等于 Qwen3.8-27B hybrid。Matched port 必须从当前模型明确表达 48 GDN +
16 attention、所有 projection quant formats 与 q8 rounding，并验证 worker/scheduler 资源
划分适合 114 SMs。不要只改模型名或将错误 shape pad 后跳过数值检查。
可单独迁移 task/event/worker 调度思想；Instinct 不必新增整个 Mirage production dependency。

## megakernel-zoo Qwen27B

入口：`engines/qwen3.8-27b_b200/offline-a/engine/{api.py,mk.cu}`；先用 Track A 对照。
`api.py` 的 HF safetensors loader 把 BF16 weights 重排成 `m16n8k16` fragment order；
`mk.cu` 用 Tensor Core MMA、split-K、连续 weight streaming、shared scratch reuse。
其 release 登记 B≤8/context2048，源内 NCM=32 不是 B32 已验收的证据。

`baseline.py build zoo` retarget sm_90；`native-smoke zoo` 已通过 zoo_gguf.py 实际运行完整
Qwen27B B1/4/8，并验证 finite/reset-replay bitwise。该 adapter 将 GGUF 权重解量化到
BF16，恢复 HF norm centering 与 A_log 表示；activation math 不同，独立 full-model oracle
尚未通过，不能作为 exact-case performance baseline。
保持当前 Q4_0 case 的候选途径：

1. 在该 engine 的 task/weight interface 接入 GGUF Q4_0/Q4_1/Q5_K/Q6_K decoders 与当前
   activation rounding，按 batch 选择高效 quantized tiles；验证 residual/normalization 精度。
2. 把其 fragment layout/streaming/split-K 方法迁移进 Instinct，保持现有 loader 与 state。
   这种结果命名为 Instinct candidate，不能冒充未经修改的 zoo baseline。

把 Q4 weights 解量化到 BF16、沿用 zoo 的 BF16 activations 也可运行机制实验，但必须归入
`same-model-different-math`，单列量化与 memory 增长，不进入 exact-case 排名。

## CroqTile 与 Instinct 的共同原则

CroqTile `lib/mem_reuse.cpp` 已根据 liveness/HB 复用 storage，`--mem-reuse` 默认开启。
已有 `tests/gpu/{codegen/cute/mem_reuse.co,end2end/memreuse.co}`。优先修改 Instinct `.co`
source，经 choreo 重生成，不手改 generated `.cu`；记录 compiler revision 和生成参数。

Our initial bottleneck 是简化 linear + 全模型 register reservation + 不足的 batch tiling。
把 shared bytes 再缩一点不是完整解法。每个借鉴必须给出一个可证伪的机制与 A/B；不是所有
机制都应同时开启。先让 efficient device tiles 与 model-level dispatch 共存，再决定哪些
role、page、dependency、prefetch 组合在这个 case 上确有收益。
