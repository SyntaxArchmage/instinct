# 25 — Mega kernel RSI 的自主优化目标与 size coverage

## Context

[24](24-megakernel-baseline-preparation.md) 的一次性准备已完成。Developer 明确：references
提供灵感，Agent 也可原创；目标是超过 references 的性能与可靠支持的 inference sizes。
本主题替代 24 的 performance-only KEEP 规则，保留其 source/artifact ownership 与 setup 边界。

## Decision

- Candidate 始终在 Instinct inference 的 `research/model-megakernel` worktree。主线 main
  不 merge/覆盖；GPU0 为研究循环，主线调优使用 GPU1。Piano workflow 也在自己的 research branch。
- 当前保持 FP32 activations/KV/accumulation 与 GGUF quantized weights、现有 q8 rounding。
  不自动改 FP16/BF16；若未来 evidence 表明需要，另开 opt-in Mega kernel dispatch 实验。
- Agent 自主选一个可评估的优化，不强制组合 references、registry、roadmap 或两种备选结构。
  借用代码时保留 license/provenance；原创新设计同样有效。
- Performance KEEP 要越过预定 noise band；capability KEEP 要证明此前不能正确运行的
  batch/context 现在通过完整 steady-state replay。两者都必须通过 correctness 与已有 coverage regression。
  更大 size 的能力与 speedup 单列，不以 compile-only、短 smoke 或 setup 当作 KEEP。
- 已准备 `--extended-sizes`：B32/B64、context8192/16384。B>16 conventional timing 明确
  unsupported，仍用同 histories 的 conventional B3 full-logits oracle；失败 cell 保留并继续 sweep。
- 启动不要求全部 references 跑 Qwen end-to-end。zoo 已运行完整 Qwen27B，作为 BF16
  whole-model reference；Instinct conventional 提供严格 targeting-case baseline。其他 reference
  可比较其 native operator/model/size 问题，无法运行者保持 unmeasured/not-ported。
- 24 的 frozen readouts 是历史证据。新增 fixture/harness 的 SHA、build 与启动 smoke
  另记在 preparation-readout.measurement_extension，不替换旧样本或假称完整稳态已通过。
- One-off setup/measurement 入口在循环外准备。循环只做核心 inference 优化、正常 build/profile/test。
  Workers 不 commit/push/default-dispatch promotion；监督者在 finalized round 边界审查、提交并 push research branches。

## Preparation review

提交前 `/simplify` 的 fixes：conventional support 从实际 ABI limit 发出 numeric record；
释放 timer 外 oracle GPU states；注册 CPU CTest；startup checker 验证 smoke、whole-model
reference、GPU 型号与 initial binary（后续 candidate rebuild 不要求旧 hash）；initial-only
publisher 禁止覆盖 extension。Piano 同步 inference/capability policy、GPU0 guard、precision
acceptance 与 incumbent-relative per-cell coverage，并补充边界测试。

保留 exact host logits 比较，以避免 hash 替代数值证据。Extended measurement variant 与旧
frozen case 分开，context8192/16384 仍是未验证 probes，B32/B64 短 smoke 不算 capability。
本阶段不扩展到 model reload/cache 优化，也不把每轮 digest 开销混成 inference 收益。

## Tradeoffs

- 自主选择减少强制流程，但每轮仍需可检查的假设、数值与实测证据。
- 不同 precision、模型或 timer 的结果可用于参考，不能混成严格 matched speedup 排名。
- 大 size 的测量较慢、显存更高，逐个选择 cells；不默认把所有 batch/context 组合一起跑。

## Rejected alternatives

- 必须集成所有 donor：没有证据说明组合一定改善我们的 bottleneck。
- 只接受 speedup：遗漏可靠支持更大 inference sizes 的独立能力价值。
- 等所有 references 端到端可比再启动：可用 baseline 已足以推动核心优化，其余缺口如实保留。
- 因 FP32 footprint 较大而自动降 precision：掩盖问题，也改变本阶段目标。

## OPEN

- none
