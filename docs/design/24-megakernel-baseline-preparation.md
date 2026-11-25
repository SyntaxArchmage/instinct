# 24 — Mega kernel baselines 的一次性准备与性能循环边界

状态：superseded（performance-only KEEP 由 [25](25-megakernel-rsi-objectives.md) 替代；
source/artifact ownership 与一次性 setup 边界继续有效）。以下保留原决定与证据。

## Context

Model-level Mega kernel 初稿与其瓶颈由 [23](23-model-megakernel-dispatch.md) 拥有。
Developer 要求公开 baselines 下载到 `baselines/megakernel-sotas/`，并明确要求 setup、
adapters、初始测量先完成并提交；Piano workflow 只运行核心性能优化。

## Decision

- `baselines/megakernel-sotas/` 是 benchmark 拥有的离线研究入口，包含 pinned manifests、
  case、runner、一次性 setup/adapters 和 committed readouts；生产 inference 不依赖它。
- 用户指定的 `sources/` 保存独立 pinned Git checkouts，并 gitignore；这是对 design 07
  的 I4 仅限 downloaded source location 的明确例外。Builds、venvs、logs、weights 与 caches
  仍在 var/，测量 artifacts 在 benchmark/results/。不把生成 binary 或全部 upstream 历史入库。
- Setup 在性能循环外执行，固定 native 可运行边界与数学差异。不能把未支持 Qwen 的原生
  Llama/North Mini Code/primitive graph 换名字后放进 matched 排名。
- Instinct steady-state harness 提前实现并执行。Piano 五阶段仅 preflight、plan、implement、
  verify、summary；preflight 只检查准备，缺失则 blocked，禁止在 loop 内 provisioning/port。
- 循环只接受 performance KEEP；不能将 adapter、下载、安装或 harness bring-up 作为进展。
- 此次提交准备代码；未来 workflow 不自动 commit/push/default-dispatch promotion。

## 固定 case 与已知限制

GGUF SHA256、activation math、f32 KV、fixed tolerance 与 GPU 0 由 case JSON 固定。
三步 smoke 验证短 ragged histories；稳态 harness 测 decode_batch API wall，10 warmup、
50 timed steps、3 repetitions，同 state reset/replay 后 context 增长，完整 logits/state checks
在 timer 外。原始数据与 hashes 由 performance-readout 引用。

初稿已通过的初始 performance cells 为 B1/B4/B16 context128、B1 context4096。
B4/context4096 长 replay 超出既定 tolerance，保留失败证据；B16/context4096 未完成。
这些失败/未测 cells 不进入 ranking；不能放宽门槛。更大 batch 的短 capability 不等于稳态效率。

zoo GGUF adapter 解量化为 BF16，恢复 GGUF/HF norm centering 与 decay 表示差异，保留
原 checkpoint identity。它属于 same-model-different-math；finite/reset-replay 不代替独立
full-model oracle，不与 Instinct q8 activation 路径直接排名。Cohere/Mirage 的 native
component tests 也不等于 Qwen27B whole-model 性能。

## Tradeoffs

- 固定环境和已知可比较 cells 让 loop 专注于核心机制，但不能宣称穷尽行业 SOTA。
- Sources 不入 Git，push 后需按 pinned setup 重建；readouts 保存原始本机 artifact hashes。
- Piano 当前 DSL loop/tournament 会自动 commit，因此用普通 stages 与有界 serial launcher，
  不改 runtime。成功候选保留未提交，失败只恢复 owned preimages。

## Rejected alternatives

- 每轮重新下载安装/port baselines：一次性工程重复，挤占优化迭代。
- 用 synthetic/BF16/compile-only 数字充当统一 Qwen Q4 baseline：case 与验证不同。
- 放宽 tolerance 或把失败 cell 隐藏：无法判断 core optimization 的数值和性能贡献。
- 完整 vendoring upstream histories、builds 与 models：不符合 source/artifact 边界。

## OPEN

- none
