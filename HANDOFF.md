# HANDOFF — instinct personal KV cache / paged backend

最后更新：2026-12-23，lossless GDN state sharing 已启用；`approx_reuse` 单 token 差异候选不接入 serving（main）。未 push，由开发者手动 push。

本文件只是状态快照，每次覆盖。设计结论与 todo 的权威来源是 `docs/design/22`、`25`、`26`、`27`，这里只给指针。

## 当前状态

- cron 任务已删除。
- `.claude/worktrees/serving-radix`（分支 `serving-radix`，内容已合入 main）可以删除。
- 旧测量脚本在 `/tmp`（`/tmp/serving_measure/`、`/tmp/ab-async/`、`/tmp/ncu_prefill/`），未入库。本轮用 `benchmark/harness/` 内的脚本；交替顺序、配置和 workload 见 22 M1，原始数据在本地 `benchmark/results/idle-prefetch/`。

## 已完成（提交顺序）

- `1b9a0fa`：paged prefill walk 的 ncu 结论。见 `docs/design/26` OPEN。
- `135365e`、`a60de24`：`shared_prefix_snapshot` 默认开启。验证与数字见 `docs/design/22`。
- `03cbd76`：feature 盘点与 ready 判据。见 `docs/design/27`。
- `3d547a5`：async device-to-host 原语（`DeviceBuffer::download` 的 async、`offload_state_async`）。
- `b1daf2a`：async 降级接入 `PrefillCache` 与 `Session::offload`。
- `0014acd`：`async_offload` config key，默认 false，需要 `kv_tier: host_offload`。A/B 结论见 `docs/design/22`（kv_tier host_offload 段）。
- `8a62037`：补齐 async server parity；新增 `idle_prefetch`（默认 false，需要 `kv_tier: host_offload`），executor 空闲 50 ms 后只用剩余容量预取一个 MRU 条目。全量 CUDA ctest 58/58，两个 backend 的强制 offload parity 通过。3 次交替 A/B：定向命中 `prompt_ms` 中位 5.5 → 0.7 ms，但 3 次 4×4 replay 共 21 次预取、0 命中，默认不开。
- `9a6473b`：单请求 paged split decode 的 8-split fused 和 triple-head split 在 `head_dim == 256` 时自动走 paired-key kernel。验证见 `docs/design/26`，本地测量在 `/tmp/instinct-kv-opt/`。
- `74ac581`：单请求 paged decode 直写 KV pool，greedy 与 serial 均跳过 append，多请求与 multi-token prefill 不变。greedy 512 / 4096 prompt 的 decode64 各快约 0.2%，验证见 `docs/design/26`，本地测量在 `/tmp/instinct-direct-kv/`。
- `3efe8bb`：单请求 paged decode 在 prefill scratch 足够时自动复用，冷 workspace 少申请 3.02 MiB split scratch；不做额外 prompt-end launch。验证见 `docs/design/26`，本地测量在 `/tmp/instinct-warm/`。
- `daf8152`：`DeviceModel::clone_state` 支持 paged ↔ contiguous，按 destination binding 分派 GPU gather / scatter，MTP 与主模型 decode logits 逐位一致。验证见 `docs/design/26`。
- `dab46ca`：CUDA `DeviceModel` 的 mixed decode batch 按 KV layout 分组执行 attention，所有 paged 行共享同一 pool，其他层保持整批执行。验证见 `docs/design/26`。
- `556f867`：CUDA `DeviceModel` 的 clone 共享 GDN window 和 recurrent matrix，首次写入只复制 window、由 scan 读取共享 matrix。4096-token exact hit 生成 1 token 的 wall 中位下降 27%（contiguous）/ 31%（paged），4×4 replay 耗时下降 1.39% / 1.72%。见 `docs/design/26`，本地 serving A/B 在 `/tmp/instinct-gdn-cow/verified/`。
- `approx_reuse`：同模型单 token 差异的整份 KV + GDN 替换已离线评估。1,024 个独立请求中，仅改 session ID 时文档 top-1 一致率 98.36%（门槛 99%），代码 99.14%；另有 16/16 个工具反例沿用 donor 的旧 `limit`。复现、证据范围和 gate 见 `docs/design/22`，本地数据在 `benchmark/results/approx-reuse/`。

## 决策与待做

- 不加未实现的 `prefix_index: radix` switch；保留 `backend: paged_radix`。grouped multi-row prefill writer 无 caller，接受跳过（见 26、27）。
- 26 的 6 项 lossless perf 候选已评估。当前范围的 `approx_reuse` 候选不进入性能 A/B，不加 config key，不把有损替换当成 exact hit。
- 按开发者要求，不做动态 pool、KV 量化阶梯和外部缓存 adapter。

## 已知限制

- `idle_prefetch` 的同步 reload 开始后不可抢占；MRU 不适合所有访问顺序，不要把定向命中收益当作 replay 提升。
- paged 路径的 `offload_state_async` 是同步回退。
- 没有 memory pool 的设备上 `cudaFree` 会同步，async 没有收益。
- async 模式下 `demote_ns` 只计 enqueue 时间，host tier 的 demote ms 偏低。
- `ExecutorOptions` 与 `ServeOptions` 字段重复，留作单独的清理 commit。

## 验证命令（路径均在仓库内）

- 编译：`cmake --build build-cuda-release -j 32`（在仓库根目录执行）。
- GPU 空闲检查：`nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv`，确认没有残留计算进程。
- GPU 定向单测（在 `build-cuda-release` 目录下执行）：
  `cd build-cuda-release && CUDA_VISIBLE_DEVICES=1 INSTINCT_TEST_MODEL=/home/albert/workspace/instinct/var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf ctest -R "runtime.kv_cache_config|frontend.prefill_cache|runtime.cuda_device_buffer|models.cuda_real_model"`
- 全量 ctest（59 项，约 200 s）：同上命令去掉 `-R`。
- parity：
  `python3 benchmark/harness/server_parity.py --engine-build build-cuda-release --model <gguf> --prompt-tokens 512`，可加 `--kv-cache-config <cfg.json>`。
  强制搬运：`python3 benchmark/harness/offload_parity.py --server build-cuda-release/inference/instinct-server --model <gguf> --async-offload --idle-prefetch`，加 `--paged` 复测 paged backend，去掉 `--idle-prefetch` 跑对照。
  另有 `offload_parity.py`、`persist_parity.py`、`mechanism_checks.py`、`lpm_order.py`、`prefix_checkpoint_parity.py`、`generated_cache_parity.py`，参数都是 `--server <instinct-server> --model <gguf>`。

## 工作规则

- 讨论用中文叙述、英文术语；代码、commit、根 README 用英文。规则全文见 `AGENTS.md`。
- 每完成一步就 commit（英文，无 AI attribution）；commit 前跑 `/simplify`。
- 不 push，除非明确要求。
- 不杀别人的 GPU 进程；只杀自己启动并确认归属的进程。
- 有损项只做 opt-in；default 只在指标提升且无回退时切换。
