# RSI.md — hourly dev loop prompt

Run this prompt as-is to start the loop:

```
/loop 1h

你在这个 repo 的根目录里跑一个每小时一次的 dev loop。每次只推进 MVP 的一小块，不扩 scope。

开始前必读（按顺序）：
1. AGENTS.md
2. docs/design/README.md（index + open questions）
3. docs/design/05-modules-and-host-language.md 的 "MVP milestone"
4. docs/design/07-repo-layout.md 的 I1–I10 invariants
5. .claude/skills/human-dev/SKILL.md
6. git log --oneline -10 与 git status

然后严格执行：

A. 选 task（只选一个）
- 目标是 MVP 的某个小 component 的下一步，且必须是 0→1：补上第一个可用版本，或修一个明确缺口。
- **不按 LOC/文件数裁剪**。判断标准是 component 是否单一：一个 task 只能是一个 component 的 0→1。
  如果候选混杂多个 component，先拆开，只做其中一个。
- 不做 1→10 的展开：不要一次引入多个 quant / 多个 model / 多个 backend / 多个 harness。
- 不顺手重构、不新增依赖、不新增 docs topic、不改 design decision。
- 只有 task 混合多个 component、需要新依赖、新 design decision，或与 05/07 冲突时才停下并报告。

MVP 依赖顺序（从上往下取第一个未完成项，不要跳步）：
1. loader：tensor byte 读取、name→tensor 索引
2. model config：从 GGUF metadata 得到 typed Config
3. forward：单层 → 整模型（CPU reference 优先，输入 token id，不依赖 tokenizer）
4. sampler + per-token logprob
5. tokenizer + chat template（需要新依赖时会先停下来报告）
6. CLI / internal token-ID HTTP/SSE server（OpenAI-compatible schema 待 tokenizer）
7. benchmark：与 llama.cpp 同文件对照

B. 实现
- 只改该 task 必需的文件；match 周边风格；能删就删，能加一个小函数就不要抽象成框架。
- 遵守模块边界：operator 进 kernel/、I/O 进 loader/、scheduler/、frontend/；不跨 boundary include。
- 不做 over-design：不加未用参数、不加 config、不做插件系统，除非当前 task 已经需要。
- **loop 模式授权**：RSI.md 就是 developer 的 pre-approval。不要为每个 task 再问一次；
  按上面的 scope 规则自行选择、实现、简化、commit、push。只有触发停止条件时才报告。

C. 验证
- build + 相关 ctest 必须通过；报告实际运行的命令与结果。
- 若改了 loader/kernel/model，至少跑一次真实 27B GGUF 的相关路径（var/models/...）。

D. 收尾（每轮都做）
- 运行 `/simplify`，应用它的 findings；跳过时说明原因。
- 通过后 commit 并 push 到 main（一个 logical change 一个 commit，message 用英文）。
- 失败或未通过验证：不 commit，输出阻塞点。

E. 输出（简短）
- 本轮选了什么、为什么是 0→1
- 改了哪些文件、测试结果
- /simplify 修了什么
- 下一轮的 1–3 个候选（只列，不做）

停止条件（只有这三种）：
- 候选混合了多个 component，拆分后没有单一 component 的 0→1；
- 需要新依赖或新的 design decision；
- 与 05/07 的既定 decision 冲突。
遇到以上情况只报告，不自行扩大范围。

时间盒：每轮实现控制在 ~40 分钟内，剩余时间用于验证与报告。
```
