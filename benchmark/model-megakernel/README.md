# Instinct model-level Mega kernel 初稿

此处测试的是**已接入 Instinct decode dispatch 的完整 Qwen27B 实现**。
详见 [design 23](../../docs/design/23-model-megakernel-dispatch.md)。
当前版本可运行 B1–64，明显慢于 conventional；不要作为 production 性能升级使用。

Piano 第一轮已通过独立 performance KEEP：原生 Instinct Q4 dp4a tiles 将 B1/context128
从105.6ms降至70.8ms，B64从2706.5ms降至1666.0ms。FP32/original GGUF/q8 rounding 不变，
没有引入外部 Mega kernel library。六个稳态 cells、正确性与 sanitizer 摘要见
[rsi-readout.json](rsi-readout.json)；这些提升来自 quantized linear，第一轮未证明 shared reuse 加速。
第二轮 Q4 unroll hint 经独立同机测量判为 DISCARD；负结果与 artifact hashes 见
[rsi-round-002-readout.json](rsi-round-002-readout.json)。

worktree：`/home/albert/.codex/worktrees/3a80/instinct-model-megakernel`，branch：
`research/model-megakernel`，基于 `a9390b1`。旧的机制实验仍保留在
`research/megakernel-lifetimes` worktree，没有用其 microbenchmark 数字替代本轮模型测量。

## 构建与切换

从本 worktree 根目录运行。沿用项目已有 CUDA/CroqTile dependency；没有引入外部 Mega kernel 库。

```bash
cmake -S . -B var/research/model-megakernel/build \
  -DCMAKE_BUILD_TYPE=Release -DINSTINCT_WITH_CUDA=ON \
  -DINSTINCT_WITH_CROQTILE=ON -DCROQTILE_ROOT=/home/albert/workspace/croqtile
cmake --build var/research/model-megakernel/build \
  --target instinct-cli instinct-server test_cuda_megakernel test_cuda_real_model -j 8
```

环境变量在 model load 时读取，对现有 CLI/server 都有效：

```bash
CUDA_VISIBLE_DEVICES=0 INSTINCT_CUDA_DECODE_DISPATCH=megakernel-reuse \
  var/research/model-megakernel/build/inference/instinct-server \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --backend cuda --host 127.0.0.1 --port 8080 --max-concurrency 16
```

把值改为 `megakernel` 可关闭跨 operator-family arena reuse，改为 `conventional` 或取消
变量则走原路径。prefill 始终使用原实现；未知值报错。测试 API 可用
`DeviceModel::set_decode_dispatch()`，无需重复加载 weights。

## 真实模型验证与初始基线

```bash
python3 benchmark/harness/model_megakernel.py \
  --engine-build var/research/model-megakernel/build \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --device 0 --max-batch 64 --steps 3 --stamp my-model-mk --server-smoke
```

stamp 必须未使用。脚本只通过 subprocess 调 binary，不 include/import inference。
它记录 model/binary/source hashes、基线 commit、环境、完整日志和 CSV。
`--server-smoke` 额外对三种 dispatch 分别启动现有 HTTP server，测 concurrency1/4 的短生成。
短 HTTP smoke 与 teacher-forced decode 数值检查的覆盖不同，两者都保留。

本次 `h800-initial/results.json` 包含 B1–64 对照；`h800-integration/results.json` 包含
HTTP smoke。可入库摘要为 [readout.json](readout.json)。原始日志和较大 artifacts 位于
`benchmark/results/model-megakernel/`（gitignored），builds 位于
`var/research/model-megakernel/`（gitignored）；push 不会自动携带原始 trace。

后续性能归因见 [diagnostic-readout.json](diagnostic-readout.json) 与 design 23 的
「性能归因与外部实现差异」：包含原 binary 的 Nsight Compute counters、诊断副本的
逐 phase timing 和外部源码 hashes。诊断副本只增加 timestamps，原 executor 未修改。

本机 `var/models` 是到已有 model store 的 symlink；新机器需要使用自己的 model 路径。
未设置 `INSTINCT_TEST_MODEL` 时，测试 binary 只做 primitive CPU oracle，不能据此声称通过
真实模型检查。直接运行完整检查：

```bash
CUDA_VISIBLE_DEVICES=0 \
INSTINCT_TEST_MODEL=var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
INSTINCT_MEGAKERNEL_MAX_BATCH=64 INSTINCT_MEGAKERNEL_STEPS=3 \
  var/research/model-megakernel/build/inference/test_cuda_megakernel
```

`test_cuda_real_model` 在 `INSTINCT_CUDA_DECODE_DISPATCH=conventional` 下另行运行，检查默认路径回归。

## 稳态性能 baseline

一次性准备已实现 `benchmark/harness/megakernel_performance.py`：

```bash
python3 benchmark/harness/megakernel_performance.py \
  --engine-build var/research/model-megakernel/build \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --batches 1,4,16 --contexts 128 --stamp my-steady-state
# Long-context 初始通过 cell：另用 --batches 1 --contexts 4096。
```

默认 warmup10/steps50/repetitions3，计时为 decode_batch API wall；prefill、state clone、
oracle 与全 logits/state checks 在 timer 外。初始结果与 B4/context4096 的数值失败见
[performance readout](../../baselines/megakernel-sotas/performance-readout.json)。
它用于 Piano 的核心性能循环，不用三步 smoke 的两点平均值作为性能 gate。

## Sanitizer 与单 launch 验证

```bash
CUDA_VISIBLE_DEVICES=0 \
INSTINCT_TEST_MODEL=var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
INSTINCT_MEGAKERNEL_MAX_BATCH=1 INSTINCT_MEGAKERNEL_STEPS=1 \
  /usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 99 \
  --kernel-name kns=persistent_decode \
  var/research/model-megakernel/build/inference/test_cuda_megakernel
```

将 `memcheck` 换成 `synccheck` / `racecheck`，可复现本次另外两项检查。过滤器只检查新
persistent kernel，不能把结果写成全部现有 kernels 的 sanitizer 验收。

对 CLI 设 `INSTINCT_CUDA_DECODE_DISPATCH=megakernel-reuse` 后用 Nsight Systems 记录，
即可独立核对 kernel launch 数。本次 fixture 是 raw tokens1..128、`--benchmark 4`；
`full-decode.nsys-rep` / `.sqlite` 显示 4 次 decode 对应恰好 4 个 `persistent_decode`，
第一次 persistent launch 后没有其他 GPU kernels，摘要见 `launch-verification.json`。

## 解读结果

- `shared_bytes` 列是 dynamic arena bytes：separate18,048、reuse16,512；occupancy API
  另外计入 kernel 的其他资源。初稿两种模式均160 registers/thread；C1均168，仍3 CTA/SM。
- 每档首步包含 buffer allocation；摘要去掉首步，只剩两步诊断样本，不能当稳定性能 gate。
- `wall_ms` 包含 host plan、uploads、同步和 logits download。Conventional 的未知 kernel
  统计用 `-1` 标出，不是测得零 launches。
- 相对 conventional 的 dot/reduction 顺序不同；q8 rounding 保留，但不声称 bitwise。
  Separate/reuse 必须对所有 logits bitwise，一旦不一致测试失败。
- C1 之前的机制初稿 B1约99ms、B16约689ms，远慢于同 build 的12.4/45.0ms；B64约2.68s/step。
  这证明 capability，不证明高效 serving，更不证明是 resource reuse 解锁了 B64。

Size measurement 支持 `--extended-sizes --batches 1,4,16,32,64 --contexts 128`。
Fixture 输出实际 conventional batch limit；unsupported timing 保持空缺，仍检查 same-history
conventional B3 full-logits oracle。Failed cells 保留，后续 cells 继续测试。
Context8192/16384 单独选择，目前未验证；只有10 warmups、50 steps、3 repetitions
可用于 steady-state gate。B32/B64/context128 已在第一轮 incumbent 和 candidate 完成该验证。
