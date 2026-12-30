# HANDOFF — cache retention / aggressive performance optimization

最后更新：2026-12-30。此文件位于 **instinct worktree 根目录**，不是 instinct-paper。
当前用户已把 goal 设为 **paused**；本次只写 handoff，不继续启动实验或 commit。

## 最重要的用户要求：后续必须按新要求执行

用户已明确纠正方向：

> 忽略数值问题，你跑偏了，我关注的只有性能优化。。我们已经做了正确性验证了论文里，也有数据。直接给我实现功能，优化性能！

> 重新开goal，之前的goal让你误以为我们还要保证严格精度要求，这不对，激进才是我的要求！！

因此，恢复工作后：**激进实现 M1–M13，以实测性能收益取舍；不要再投入 logits、argmax margin、逐 token/full-logits 精度诊断，不要把这些当作保留优化的门槛。** 仍检查请求完成、实际 cache/workload、显存配置及资源清理，避免拿不同工作量或失败请求冒充提速。历史数值报告保留为历史资料，不再决定当前路线。

用户之前还要求：只用 idle GPU；只找一个有显存压力的24G点，不跑多点；在实验 branch commit，不 push，不动 main。当前 handoff 请求没有授权新的 commit。

## Worktree / branch / 状态

- Worktree 名字：`cache-retention-20261229`。
- 完整路径：`/home/albert/workspace/instinct/.claude/worktrees/cache-retention-20261229`。
- Branch：`experiment/cache-retention-20261229`。
- HEAD：`af82d3c996b4a9ec0c65b8e8f0360f2fcfdc17b5`。
- Main 未动：`7921176262aec0a8600a396381ec6b89c3179df8`。
- 当前未提交的功能实现只有3个文件：`CMakeLists.txt`、`inference/CMakeLists.txt`、`inference/models/qwen3.8-27b/cuda/attention.cu`。本 HANDOFF 也尚未提交。
- 2026-12-23 的旧 HANDOFF 已被本快照替代；旧的 lossless/opt-in 限制不能覆盖用户最新的激进优化指令。

Goal 工具状态：旧 goal 目前 paused，objective 文本仍包含旧 correctness 条件。用户要求新 goal 后，已调用 `create_goal`，但工具拒绝覆盖 unfinished goal，报错 `cannot create a new goal because this thread has an unfinished goal; complete the existing goal first`。工具没有 cancel/replace 接口，不能为了换 goal 冒称旧目标完成。用户随后曾将旧 goal active，又在本次 handoff 前 paused。新执行目标已记入 `var/cache-retention/tiny-perf/objective.md` 与 `persistent-state.json`；后续以最新用户要求为准，不受旧 goal 文本误导。当前不得自行恢复 paused goal。

## 当前已经实现、尚未 commit 的功能

`INSTINCT_TINY_PREFILL_SPLIT`：deep two-token paged prefill attention 使用现有 split/combine kernels，避免48个 query warps 串行遍历整个长 KV。

- 只在原 prefill ladder 返回0、`seq == 2`、`total >= 32768`、`heads24/kv_heads4/key_length256` 时启用。
- splits 使用现有 `decode_splits(total)`，在当前点为128。
- 复用已有 scratch/API，没有新 kernel/dependency。
- 当前 working diff 中 CMake default 为 `${INSTINCT_WITH_CUDA}`：CUDA build 默认 ON，CPU build 默认 OFF；显式 ON 且无 CUDA 会报配置错误。
- `instinct_models_cuda` 得到 PUBLIC compile definition。
- Candidate 已成功构建并冻结，当前 build cache 中该 flag 为 ON。

注意：冻结 candidate 时 option 声明还是 default OFF，但配置显式 ON；之后只把 working diff 的 default 改成 CUDA ON，运行路径没有改变。`tiny-perf/source.patch` 是冻结时版本，仍显示 default OFF；最终提交前应保存最终 diff，并重建 clean stamp。不要因旧报告里的 numerical failure 撤回这项有性能收益的实现。

## 最新性能结果：一轮 reverse 已完成，正向 A/B 还缺

Artifacts：`var/cache-retention/tiny-perf/`。

- `base-server`：clean af82d3c 的 split OFF binary。
- `candidate-server`：相同保留机制 + split ON binary。
- 两侧都有已保留的 Q4_1 fix、SHARED/PREFIX admission、residency 等；只比较 tiny split。
- `run.py` / `measure.py` / `analyze.py` 已改为 **performance-only**：没有 token/full-logits equality gate；仍保存 raw tokens，但不做数值比较。
- 完成情况、cache_n/prompt_n、pool、capacity waits、contamination 与 cleanup 有检查。所谓 `reference` 请求保留原 workload 的 serial control traffic，不再用于精度判断。

固定 workload：GPU1 UUID Guard、cap24564MiB、576 blocks / 73728 tokens、block128、reserve3584MiB、host524288、entries32、max_concurrency3；4×32K shared16K/private16K setup；5个waves只有row0每次append2 fresh，另外2条exact cached；各8output；每wave之后有3次serial control请求。没有capacity/context sweep。24G只是capacity仿真，compute/bandwidth仍为H800。

第一轮正向 `base→candidate` 在任何 setup 前被 Guard 拒绝，`GPU occupied before launch`，无有效 A/B，日志在 `ab-launch.log`。原因只确认到 launch preflight occupancy，不要臆断是哪一个外部进程。shell在该命令失败后继续启动 reverse，reverse 完整成功；这是工具观察到的事实。

完整 reverse：`reverse/ab.json`，顺序 **candidate→base**。

| metric | OFF | ON | change |
|---|---:|---:|---:|
| mean wave makespan | 324.644887ms | 214.408427ms | −33.9560% |
| median wave makespan | 313.530725ms | 197.117850ms | −37.1297% |
| mean request wall | 314.606000ms | 204.779717ms | −34.9092% |
| fresh mean prompt_ms | 141.809400ms | 18.018000ms | −87.2942% |
| completed / failed / cancelled | 34 / 0 / 0 | 34 / 0 / 0 | 相同 |
| active / queue_depth | 0 / 0 | 0 / 0 | 相同 |
| pool_tokens / capacity_waits | 73728 / 0 | 73728 / 0 | 相同 |
| contaminated | false | false | 相同 |

OFF waves：326.515 / 363.545 / 310.639 / 313.531 / 308.995ms。
ON waves：203.802 / 284.719 / 192.576 / 197.118 / 193.827ms。
全部样本保留，没有删掉慢wave。当前仅有一轮reverse证据，不能写成“两种order均通过”。这些数字是本次为写handoff从完整raw读取计算，尚未汇总到 benchmark/cache-retention.md，也未 commit 当前功能。

## 进程状态：已经没有本任务在跑的实验

写handoff时已检查 `ps`：无 `tiny-perf` / `vram_cap.py` / `instinct-server` 本任务进程。
统一exec session `36645` 已再次poll，terminal exit0；reverse log也明确写出 `tiny-prefill performance/completion/capacity gates passed`。
不需要重启或等待旧handle，不杀任何外部GPU进程。没有在本次handoff之后启动GPU任务。

## 恢复后直接做什么

1. 等用户恢复/继续工作；遵守上面的新性能目标，不再开始数值诊断。
2. 先核对 git status、GPU UUID/idle、当前 artifacts。保存正向首次 preflight failure 日志/空结果目录，避免覆盖；然后仅补 **正向 base→candidate** 同点实验：`python3 var/cache-retention/tiny-perf/run.py`。已成功的reverse无需因观察timeout重跑。
3. 正向通过后运行 `python3 var/cache-retention/tiny-perf/analyze.py`，汇总两order性能；根据收益保留实现。补充 owning report `benchmark/cache-retention.md`，写清新用户判据和适用 workload。
4. 按AGENTS要求做 `/simplify`；本环境没有callable slash，以manual fallback review记录事实，不能声称执行了slash。完成必要build/config检查后，在实验branch提交这一个优化，不push、不动main。
5. 继续M1–M13其它功能/性能优化，按真实bottleneck与收益推进。不要把小shape精度问题重新变成阻塞项；full mixed tile等此前因precision撤回的路线，在新要求下应以性能重新判断。

## 此前已保留的主要结果与剩余范围

权威规划：`/home/albert/workspace/instinct-paper/notes/cache-retention-question.md`、`notes/instinct-evidence.md`。实验记录：本worktree `benchmark/cache-retention.md`。详细状态/commit/raw pointers：`var/cache-retention/persistent-state.json`。不要修改paper notes来替代实现。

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
- Build：`var/build-cuda-croqtile-f16`，server在其 `inference/instinct-server`。
- GPU Guard：`benchmark/harness/cache_retention_gpu.py`；fresh idle/UUID/pids preflight，cap parent PID放allowed_pids。
- `python3`可用，`python`不可用。无新增依赖。中文prose + English technical terms，code/commit用English。

该HANDOFF只是暂停快照，不能被当作“自动继续”的授权；后续从实际状态检查开始。
