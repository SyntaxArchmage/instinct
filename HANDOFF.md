# HANDOFF — instinct personal KV cache / paged backend

最后更新：2026-12-23，HEAD `0014acd`（main）。所有提交都在 main 上，**未 push**，由开发者手动 push。

本文件只是状态快照，每次覆盖。设计结论与 todo 的权威来源是 `docs/design/22`、`25`、`26`、`27`，这里只给指针。

## 当前状态

- main 工作区干净。cron 任务已删除。
- `.claude/worktrees/serving-radix`（分支 `serving-radix`，内容已合入 main）可以删除。
- 测量脚本在 `/tmp`（`/tmp/serving_measure/`、`/tmp/ab-async/`、`/tmp/ncu_prefill/`），**没有入库，不可复现**。需要长期使用时应迁入 `benchmark/harness/`。

## 已完成（提交顺序）

- `1b9a0fa`：paged prefill walk 的 ncu 结论。见 `docs/design/26` OPEN。
- `135365e`、`a60de24`：`shared_prefix_snapshot` 默认开启。验证与数字见 `docs/design/22`。
- `03cbd76`：feature 盘点与 ready 判据。见 `docs/design/27`。
- `3d547a5`：async device-to-host 原语（`DeviceBuffer::download` 的 async、`offload_state_async`）。
- `b1daf2a`：async 降级接入 `PrefillCache` 与 `Session::offload`。
- `0014acd`：`async_offload` config key，默认 false，需要 `kv_tier: host_offload`。A/B 结论见 `docs/design/22`（kv_tier host_offload 段）。

## 待做与待决定

- 待做 feature 与顺序：见 `docs/design/27` 的 inventory 表（F1–F11）与「收尾」。
- 待开发者决定：
  - `prefix_index: radix` 是否保留显式 switch（`docs/design/27` OPEN）；
  - 外部缓存（F8）的接口与格式（`docs/design/25` OPEN）；
  - F11 grouped multi-row prefill writer 是否接受为「已跳过」（`docs/design/27` OPEN）；
  - 有损项的质量 gate 阈值与 M3/M4 go/no-go（`docs/design/22` OPEN）；
  - F1 `idle_prefetch` 的 idle 预测与 promote 策略（尚未设计，`docs/design/25` 中标为待做）。

## 已知限制

- `async_offload` 只有单测和真机对拍，没有服务器端到端 parity。开启 `kv_tier: host_offload` + `async_offload` 后要补跑 `server_parity.py`。
- paged 路径的 `offload_state_async` 是同步回退。
- 没有 memory pool 的设备上 `cudaFree` 会同步，async 没有收益。
- async 模式下 `demote_ns` 只计 enqueue 时间，host tier 的 demote ms 偏低。
- `ExecutorOptions` 与 `ServeOptions` 字段重复，留作单独的清理 commit。

## 验证命令（路径均在仓库内）

- 编译：`cmake --build build-cuda-release -j 32`（在仓库根目录执行）。
- GPU 空闲检查：`nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv`，确认没有残留计算进程。
- GPU 定向单测（在 `build-cuda-release` 目录下执行）：
  `cd build-cuda-release && CUDA_VISIBLE_DEVICES=1 INSTINCT_TEST_MODEL=/home/albert/workspace/instinct/var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf ctest -R "runtime.kv_cache_config|frontend.prefill_cache|runtime.cuda_device_buffer|models.cuda_real_model"`
- 全量 ctest（58 项，约 200 s）：同上命令去掉 `-R`。
- parity：
  `python3 benchmark/harness/server_parity.py --engine-build build-cuda-release --prompt-tokens 512`，可加 `--kv-cache-config <cfg.json>`。
  另有 `offload_parity.py`、`persist_parity.py`、`mechanism_checks.py`、`lpm_order.py`、`prefix_checkpoint_parity.py`、`generated_cache_parity.py`，参数都是 `--server <instinct-server> --model <gguf>`。

## 工作规则

- 讨论用中文叙述、英文术语；代码、commit、根 README 用英文。规则全文见 `AGENTS.md`。
- 每完成一步就 commit（英文，无 AI attribution）；commit 前跑 `/simplify`。
- 不 push，除非明确要求。
- 不杀别人的 GPU 进程；只杀自己启动并确认归属的进程。
- 有损项只做 opt-in；default 只在指标提升且无回退时切换。
