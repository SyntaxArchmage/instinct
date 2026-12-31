# HANDOFF — serving / cache retention / operator 对照

更新：2026-12-31。单线开发入口是 `instinct` 的 `main`。这里合并原 `cache-retention-20261229`
和 `fa3` 两条线的进度。合并前的记录见 `git show 758a7ba:HANDOFF.md` 和本机 `local/HANDOFF.md`，
不要按旧快照重复跑 tiny split、重做 merge 或覆盖现有工作区。

## 当前状态

- `b55f769` 已完成 tiny-prefill split 双顺序 A/B。针对 deep two-token prefill 的 mean wave
  makespan 降低 42.96% / 33.96%，不是一般 prefill 收益。原始数据在旧 worktree 的
  `var/cache-retention/tiny-perf/`，保留该 worktree。FA3 路径不使用此 split。
- `6401091` 合并两线，包含 host pool pre-pin、Q6_K decode、GDN scan 和 grouped FA3 修复。
  `710d379`、`a3b7768` 更新构建默认值，实际条件见 [design 29](docs/design/29-serving-build-defaults.md)。
  本机 `var/defaults/croq` 的 f16 KV、CroqTile、FA3、KV admission 均为 ON。pre-pin 另设
  `INSTINCT_PREPIN_HOST_CACHE=1`。旧 CMake cache 不会自动跟随新默认值。
- `a3b7768` 之后的 working diff 包括 predictive residency、mixed prefill/decode、
  `INSTINCT_NO_PDL`。冻结 binary 不等于当前 build，复现看 SHA256 和 runtime config。
- 当前场景只看 H800、24564 MiB cap、Qwen3.8-27B、480 请求的 owner replay。以完成请求、
  相同的请求形状、wall、TTFT、TPOT 和 goodput 判断。不要把延迟测量当作输出质量验证。
  结果及原始数据位置见 [serving-defaults](benchmark/serving-defaults.md)。

## 开关与边界

- 并发 4 不开 admission 曾出现 `prefill failed`；全开也不如仅开 admission。`l4-dedup-01`
  仅触发 3 次等待，不能依据单次 wall 判定 dedup 收益。不要为比较另调 SGLang 并发。
- [Predictive residency](docs/design/30-predictive-residency.md)：`host_offload` 默认
  `preclean_tokens=32768`，0 可关。空闲期提前备份改善 TTFT p50，但增加重算和 tail 风险。
  `idle_prefetch=false`。无人工间隙的结果已单列。
- [Mixed prefill/decode](docs/design/31-mixed-prefill-decode.md)：保留 `prefill_chunk=128`、
  `mixed_prefill=false`。固定为 124 时合批有收益，但未超过默认 128。
- 7 组 `cmp-*` 已完成，另补同 binary 的并发 4 PDL-on 对照。`INSTINCT_NO_PDL=1` 仅用于消融。
  保留框架快路径时，并发 4 的 Instinct 吞吐约为 SGLang 的 1.60–1.62×、vLLM 的 1.11–1.12×；
  SGLang 实际并发上限 1，vLLM 配置上限 2。不要把关 graph 的结果当成默认配置收益。
  本机复算汇总：`benchmark/results/serving-defaults-20261230.json`。

## 跨架构 exploratory work

旧交接中未跑的 Q4_0/group32 Marlin probe 已完成。`M=128, K=5120` 三种 N 上，已 pack 并
计入输出转换仍比 CroqTile 多用 29–43% 时间，不替换。单算子数据见 `benchmark/serving-defaults.md`。

`fa3` 旧记录中的 Qwen3.5-9B/4B 只用于兼容性检查，不算不同架构。Mistral Small 24B 的历史
adapter、Gemma 3、DeepSeek-V4-Flash 和 Mamba2 是后续候选；未完成这些架构的端到端对照。
旧 profile 指向 GEMM、GDN、causal conv 和 Norm/RoPE，但不是当前 binary 的 paired A/B。
后续做 operator 选择时需计入 repack、数据转换、state update 和 launch，不能直接用 GEMM-only
数字决定 serving dispatch。没有把旧 profile、MTP 模拟或取消的 AgentX cell 计入本轮结果。

## 此前已保留的主要结果与剩余范围

历史实验与适用场景见 [cache-retention](benchmark/cache-retention.md)。详细状态、commit 和 raw pointers 在原实验 worktree 的 `var/cache-retention/persistent-state.json`。下列是各机制独立实验，不是可累加的端到端收益。

- M1a full-block proactive backup已保留；完整registered extent/async backup尝试过，持续端到端收益未确证，runtime已撤回。其它host layout仍有空间。
- M3 layer reload overlap已有prototype；TTFT约−8.22%/−4.80%，首次switch问题仍OPEN。
- M5 branch residency已接server，warm wall两轮−7.07%/−4.61%。M4固定quota虽然减少restore/copy，却未改善warm wall；onlinequota/p_b尚未完整实现。
- M7 TOUCH `9e5389f`：同点warm wall约−5.21%/−5.09%，修复cached clone后recency不刷新问题。
- M8 periodic checkpoint `6319a49`：cold/setup约−9.60%/−9.47%，不是稳定warm收益。
- M9 ALIGNED `ea9a8c7`：8193 shared-new fork同点makespan约−29%，保留。M9 full cost/confidence仍OPEN，但不应继续以strict precision拖住performance。
- M10 physical sharing credit已保留；`97221be` Q4_1 contraction fix后，128output同点两order median wave约−33%，mean request约−4%/−6%。scope是capacity scheduling/shared physical prefix，不是算术fix独立提速。
- `64ab371`：M9 source deadline rejection，makespan约−0.92%/−1.07%，source cancellation wall约+24%；`100ce2d`补healthy source control。
- `d9443e2`：ready waiter先cancel再检查slot，20.296→15.182s（−25.20%）；ready disconnect约290.56ms确认cleanup，3个live slots继续工作。
- M12两版shared attention standalone性能退化，已撤回；新的调度/kernel方案仍OPEN。
- M13原full mixed tile未完成；当前tiny-prefill split已经有新的显著性能收益。`af82d3c`以及此前tiny-q41/logits报告是旧精度路线的历史，不再作为新实现的阻止条件。
- E2/E5真实Owner topology输入仍缺，M6外部完成/压缩信号、parked/FIFO fairness、M4 online placement、full M12/M13仍OPEN。没有宣称整个目标完成。

## 固定模型、GPU与工具

- Model：`/home/albert/workspace/instinct/var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf`。
- SHA256：`ede16c7b36e578ca87a8c70e011e4b4633a32c831c0ce76d0f474582384e671d`。
- GPU1 UUID：`GPU-cd668bc6-90b2-3a31-b90c-872725655f2d`。其它卡/外来进程不打扰。
- Cap script：`/home/albert/workspace/instinct-paper/scripts/vram_cap.py --limit-mib 24564`。打印24562是rounding，检查exported `VRAM_CAP_MIB == 24564`。
- Build：`var/defaults/croq`，server 在其 `inference/instinct-server`。
- GPU Guard：`benchmark/harness/cache_retention_gpu.py`；fresh idle/UUID/pids preflight，cap parent PID放allowed_pids。
- `python3`可用，`python`不可用。无新增依赖。中文prose + English technical terms，code/commit用English。

后续从实际 `git status`、binary hash 和 GPU idle / ownership 检查开始。
