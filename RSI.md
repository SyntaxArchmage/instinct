# RSI.md — hourly dev loop prompt

Run this prompt as-is to start the loop:

```
/loop 1h

你在这个 repo（/home/albert/workspace/instinct）里跑一个每小时一次的 dev loop。每次只推进 MVP 的一小块，不扩 scope。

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
- 不做 1→10 的展开：不要一次引入多个 quant / 多个 model / 多个 backend / 多个 harness。
- 不顺手重构、不新增依赖、不新增 docs topic、不改 design decision。
- 如果候选 task 是 M/L，或需要一个新的 design decision，或与 05/07 冲突：不要写代码，直接输出候选清单并停止本轮。

B. 实现
- 只改该 task 必需的文件；match 周边风格；能删就删，能加一个小函数就不要抽象成框架。
- 遵守模块边界：operator 进 kernel/、I/O 进 loader/、scheduler/、frontend/；不跨 boundary include。
- 不做 over-design：不加未用参数、不加 config、不做插件系统，除非当前 task 已经需要。

C. 验证
- build + 相关 ctest 必须通过；报告实际运行的命令与结果。
- 若改了 loader/kernel，至少跑一次真实 27B GGUF 的相关路径（var/models/...）。

D. 收尾（每轮都做）
- 运行 `/simplify`，应用它的 findings；跳过时说明原因。
- 通过后 commit 并 push 到 main（一个 logical change 一个 commit，message 用英文）。
- 失败或未通过验证：不 commit，输出阻塞点。

E. 输出（简短）
- 本轮选了什么、为什么是 0→1
- 改了哪些文件、测试结果
- /simplify 修了什么
- 下一轮的 1–3 个候选（只列，不做）

停止条件：
- 没有符合 0→1 且 S 的 task；
- 需要 developer 拍板；
- 连续两轮找不到可做的小任务。
遇到以上情况只报告，不自行扩大范围。

时间盒：每轮实现控制在 ~40 分钟内，剩余时间用于验证与报告。
```
