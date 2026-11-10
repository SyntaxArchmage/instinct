# RSI.md — 10-minute dev loop prompt

Run this prompt as-is to start the loop:

```
/loop 10m

你在这个 repo 的根目录里跑一个每 10 分钟一次的 dev loop。每次只推进 MVP 的一小块，不扩 scope。

开始前必读（按顺序）：
1. AGENTS.md
2. docs/design/README.md（index + open questions）
3. docs/design/05-modules-and-host-language.md 的 "MVP milestone"
4. docs/design/07-repo-layout.md 的 I1–I11 invariants
5. .claude/skills/human-dev/SKILL.md
6. git log --oneline -10 与 git status

## 当前阶段（2026-11-08 起）：personal single-GPU serving ceiling

MVP 的默认依赖顺序（loader → config → forward → sampler → tokenizer → server →
benchmark）已完成；本 loop 进入
[docs/design/20-serving-ceiling.md](docs/design/20-serving-ceiling.md) 的 serving 阶段。
本阶段按 Phase 1→3 推进，**Phase 1 是当前唯一 target**：

1. **Phase 1 — true batched decode 成为默认 serving 路径**
   - 先拆 `Session::step` 的 sample/decode：一个 batch 的 sequence 先各自 sample，
     再调 `DeviceModel::decode_batch`；batching 的 row-wise MLP + lm_head 已在
     `inference/models/qwen3.8-27b/cuda/batch/` 落地并 bitwise parity。
   - `Scheduler::step_batch` 一次发多个 decode WorkItem；
     `InterleavedSessions::run_batch` 调 batch decode、逐 session sample/advance；
     `max_concurrency = 1` 保留为 fallback。
   - 证据：2/4/8 条 sequence 的 greedy 流与串行逐 token parity；readout 的
     aggregate tok/s、p50/p99 TTFT/ITL；B4 ≥3×、B8 ≥6× 是方向性 exit criteria，
     不要求单轮达成。每轮必须给出该轮自己的可验证证据（test/parity/readout）。
   - **当前 target（2026-11-08 起，developer 选定 A）**：per-sequence 的
     projection/GDN core/attention core/output projection/KV scatter 已全部
     group 化并 bitwise。int8 WMMA 已试过并否决（per-32 Q4_0 scale 下
     staging-bound，慢 4×）；Q5_K 已统一到 dp4a（B=8 的 ssm_out 快 2.5×，
     lane decode path 删除）；split grid 已展平、rope 表已改为 model-load 常量
     （position-indexed）。prefill linear 的 tile 上限与 MMQ decision gate 见
     08 §11（microbenchmark 受 L2 影响，见文中的阅读注意）。MMQ 以 mma.sync 形态
     已 deferred（08 §11，限于本 sm_90 target）；batch-tier 的 nsys 复读与 F32
     alpha/beta 的定位见 20 的 Phase 1；attention KV prefetch 与 GDN batch scan
     的 cell+k cache、warp-per-chunk 映射与 `__grid_constant__` 已落地（08 §10；
     serving readout 见 20 Phase 1）；prefill scan 的 C=2 chunked 切片已落地
     （`a07915f`：128 tokens 156.7 → 132.0 µs、-15.8%，greedy 门通过）；C=4 泛化
     重锚定后实测 +7.5%（系数 2C+C²：4→6 FMA/cell/token，barrier 预算不变），已回退，
     **加宽 chunk 线关闭**；唯一未试轴是跨列组共享 k·q 系数（见 08 §10）；
     decode split attention 的
     G=2/G=3 per warp 已落地（08 §10，门控在 768 pair / 4096 triple warps；
     与 single bitwise，parity 同时覆盖 G=2 与 G=3，部署格 8 seq × 8192 keys
     另有真实权重的 group-vs-serial 逐位守卫，见 08 §10）。
     下一步按
     收益顺序：①（done）GDN alpha/beta 的 narrow-out_dim tile policy（08 §10 的
     `full_tile_rows`；serving readout 见 20 Phase 1）；② prefill 的
     chunked/continuous 调度（token tile 已否决，见 08 §10(g)）；③（done）burst 窗口审计：
     GPU idle 7.8%（kernel 间隙 ~4.1% + 每 step 一次 ~1.56 ms host gap），CUDA graph
     上限 ~4%，已在 exit bar 内；④ KV state 的容量倍增是剩余最大的分配 stall：
     `DeviceAttentionState::reserve` 在 8192→16384 边界对每层整份 K/V 做同步
     cudaMemcpy（~8192 × 1024 × 4 B × 2 × 16 层 ≈ 1.07 GB/seq；batch 同步跨越
     ~8.6 GB），是 split scratch（~6 MB）的 100–200×，优先于纯 kernel 微优化；
     做法按 ladder 预留或 paged KV，未定；⑤ pair-path 的 split ladder 重调，受
     “splits 只依赖 kv_len” 的 bitwise 约束；更深 GQA 摊薄（>2 q-heads/warp）的
     G=6 已实测否决（unique-KV 32K 1582.8 vs 1393.3 µs，register 预算，见 08 §10），
     1× K/V 的 co-residency 已由 unit-minor 映射落地（32K 1393.3 → 1355.6 µs），
     shared-memory staging 实测 +76% 否决；deep split 路径的 K/V prefetch 已改走
     per-warp 私有 cp.async shared tile（register 128 → 96、16 → 20 warps/SM，
     32K/64/b8 unique 1355.0 → 1199.0 µs，-11.5%；ring 深度 3/4/5 槽实测为负，
     等占用率下仍慢 1%；q 搬进 tile 换第 6 个 CTA 也实测为负——register 不还、
     shared 成绑定，+4.5%）；block 宽度改成 3 warp/block 已落地：6 CTAs / 18
     warps/SM，pinned 行 1203.4 → 1194.2 µs（-0.8%，6/6 轮 interleaved A/B 一致），
     24 warps 的 launch-bounds 因 64 B/thread spill +9.3% 否决；G=3 的门按 cp.async
     kernel 重测（128/1024）后部署的 16-split c=8 格终于走上 G=3：1024/16/b8
     41.7 → 37.2 µs（-11.3%），32-split b8 档 -40~49%、64-split b2 档 -13~15%，
     无回退；ladder 与 G=3/pair 门的边界表已 pin（每个档边界与阈值 ±1，含 24/4 部署形状）；
     alpha/beta 成对入口的三个 guard 退出（stale handle 拒绝、非 F32 与非窄
     out_dim 回退且逐位）已有断言；alpha/beta 成对 launch 落地（一次 launch 出两个
     矩阵，`f32 alpha+beta pair batch=8` 0.024 → 0.008 ms，逐位与分别调用相同；成对
     launch 已铺到 1/2/4/8 全档，batch-4 pair 0.022 → 0.006），见 08 §10；成对
     memcmp 契约已铺到 prefill 宽度（seq 128 = server 默认 prefill chunk，多 tile
     grid 16 tiles/臂），此前该 launch 形状只被模型 1e-3 容差间接约束，见 08 §10；
     attention 的 wk/wv 已成对 launch（`linear_pair`，dp4a body 与单矩阵共享 ⇒
     两路逐位；`q4 narrow pair batch=8` 0.066–0.070 → 0.028–0.029 ms，-56%，每
     attention 层 3 次 projection launch → 2 次），12 例 memcmp + 三档 readout 在带内
     或更好，见 08 §10；其 guard 退出也已断言（stale handle 与单次调用同样被拒、
     类型不同/非 Q4_0 回退且逐位），见 08 §10；prepared-handle 活性判据已单点化
     （`prepared_is_live`，两个 pair shim 与 `dispatch_linear` 共用、真值表逐条等价），
     成对 token-width ladder 也已单点化（`pair_width` + `dispatch_pair_width`，两个
     shim 各留自己的 launch 与回退），见 08 §10；调度器 + group cores 的组合 greedy
     parity 已有端到端断言（真实 27B，c=2/4/8 的**每一步** decode 宽度都断言：整组
     形成后、首个 session 结束前每一步恰为 c，每 session 逐 token 等于串行参照；宽度
     序列的 ramp/plateau/drain 三段都打出来，未发现 fault）；两个 core 的 per-step
     组调用计数也已断言（`DeviceBatchState` 的 `gdn_group_calls`/`attention_group_calls`，
     27B 每步 48 GDN + 16 attention，逐序列回退读 0 或 batch×层数、都不等于层数）；
     B=1 的两条部署路径也已断言，并**把默认 driver 的 greedy 单序列改走设备 argmax**
     （ids-only，关闭部署配置里最后一段 host logits 往返；greedy 在 `max_batch` 1/2 上
     都是 5 个 argmax 步 × batch 1 × 48/16、0 个 host-logits 步，流与串行参照相同；
     采样序列仍走串行 decode）；温度 0 的 guard 边界也已钉住（带 repetition penalty
     或 logit bias 的温度 0 请求非 greedy ⇒ 0 个 group 步、走 host 路径，且流与 plain
     greedy 不同、与串行 driver 逐 token 相同），见 08 §10 与 16；server 端到端 conformance
     也进了 ctest（`benchmark.server-parity-e2e`，跑被测 build 树的 server/CLI，短预算
     43–47 s，无模型时 exit 77 跳过），见 08 §10 与 16；wqkv/z 两臂
     pair 已定价（bench 尚无计时行、两臂 out_dim 不同需 per-block arm select，预期收益
     仅 step 的 ~0.2-0.4%）并作为 follow-up 收线，见 08 §10；GDN prefill scan
     的 C=2 chunked WY 切片落地（每两 token 一对 barrier，
     128 tokens 156.6 → 132.0 µs、32 tokens 41.2 → 35.5，greedy 门通过），见 08 §10；
     其 C=4 的系数无关写法也落地（q 折进 per-cell 运行值，block 归约 24 → 10 个，
     每 4 token 两对 barrier；128 tokens 132.1 → 122.9 µs、32 tokens 35.5 → 33.5，
     全量 27B suite 50/50），见 08 §10；
     Q4_0 full tile 的 unit loop 改成两深（行偏移提到 loop 外 + `accumulate_unit()`
     收口，只给 Rows=4 加 `#pragma unroll 2`；`linear q4 batch=128` 1.059 → 0.956 ms、
     -9.7%，112 → 128 regs/0 spill，decode 行不动），见 08 §10；
     prefill 两个 launcher 改 128-thread block（96 regs → 5 CTAs/20 warps，但
     pinned 行只 -1.15%，说明该行不是 occupancy 受限；全部 prefill 行与 q_len=1 串行
     形状都略降、无回退），见 08 §10；prefill 改成 2-row query tile（每 key 的 K/V
     只读一次，逐行顺序不变 ⇒ bitwise，128/8192 -49%、128/32768 -47%、32/512 经 fill 门保持中性；verify 复读
     deep-8k prefill 354/344/340 t/s、wall 47.8/97.1/195.3 s，收益首次在 serving
     可见；该 tile 的寄存器预算也已到顶——cp.async staging 只省 4 regs 且 +7.3%，
     launch-bounds 80 regs + 32 B/thread spill +73%，见 08 §10）；
     split ladder 同批重测后只把 1024-2047 档 16 → 32（部署 deep tier 的整个
     decode 区间，b8 37.5 → 30.0 µs、b1/2/4 -17~-28%），8192+ 保持 64（32 splits 在
     b1/2/4 会掉档共享、+35~64%），ladder 仍是纯 kv_len 函数，见 08 §10；lane-contiguous
     128-bit 化实测被 2-way bank conflict 抵消（pinned 持平、深行 +2.9~5.5%，
     浅行 -1~3%），12-float padding follow-up 虽消除冲突但 staging 延迟使各行
     1.5–1.7× 变慢（32K 1194→2041）；combine kernel 的两遍 per-split 循环改成提前
     一 split 取数（`__restrict__` + `__ldg`，累加序不变），8K/16K/32K unique 各改善
     6-9 µs（8K 344.3 → 336.8 µs，-2.2%）；combine 的 one-warp-per-block 摊开实测
     无效（kernel 时长不变，1.1 TB/s 远离 roof），确认瓶颈是 64 步依赖链；随后按
     这条结论把 combine 改成每 (sequence, head) 一个 4-warp block、每 warp 管 1/4
     split 区间（max 走 shared 合并、(sum, acc) 按 warp 序折叠），combine 自身
     11.5 → 7.2 µs、8K 行 336.8 → 313.9 µs（-6.8%，三条 deep 行各省 ~24 µs）；再把
     `kCombineWarps` 提到 8（链 16 → 8 步）只再省 0.86%（8K 313.8 → 311.1 µs，
     combine 7.0/6.8 µs），链这条杠杆用尽；split block 宽度 2/3/4/6 warp 实测只差
     1.3% 且非单调（309.8-314.8 µs），该杠杆也用尽，下一步做 8K/64/b8 的 ncu/nsys
     时间线拆解，见 08 §10。
     alpha/beta 的合并（sibling kernel：`dim3(out_dim, 2, tokens/Tokens)` +
     `blockIdx.y` 选矩阵，落点与 0.011 ms/call 基线已在 08 §10）待写实现；split-K 见
     08 §10 的剩余修法。Q6_K
     lm_head 按 [13] 已否决两条替代路径，不再投入。单 kernel 微优化在 serving
     readout 分辨不出时要补 A/B：serial 路径（B=1 decode/prefill）用 RSI_PERF
     的 standard tier；batch kernel 用 server `batch` tier + `test_cuda_gdn_step`/
     `test_cuda_attention` 台架（standard tier 对它是 vacuous）；deep decode 的
     split/pair attention 用 server `deep` tier（1K context 的 c=2/4/8）与
     `deep-8k`（8192 prompt，c=8 从 8193 keys 起落在 G=3 的 64-split 生产格）。欠账：上述
     attention prefetch、GDN scan（cell+k cache + warp-per-chunk/resident cells）与
     device-side argmax 的 paired serving A/B（同 session、保存 run 目录；attention/GDN
     的台架 A/B 已在 08 §10，不要重复；argmax 目前只有 `test_cuda_argmax` 与
     real-model parity），不把 readout 的“噪声内”当 gate；每轮只补其中一项的 A/B。
2. **Phase 2** — prefill tensor-core/MMQ + chunked prefill + prefix cache（tensor-core
   见 08 §11：int8 mma.sync 已 deferred）；KV f16 已实测否决、长上下文 split 档位已
   重定（均见 08 §10）；q8 需先证 bandwidth-bound。
3. **Phase 3** — decode kernel roofline + CUDA graph/layer fusion。
4. **Tier B megakernel** 只有 20 的五个 gate 同时成立才进入；不要提前做。
   `DeviceModel::decode_batch` 的 MLP/lm_head batching 不是 megakernel，不要把它
   扩成 whole-model monolith。

本阶段是 serving 架构阶段，允许在本 loop 做性能验证；`RSI_PERF.md` 仍用于纯 kernel
A/B 与 baseline/gate 调优。两边都用 [19](docs/design/19-perf-readout.md) 的 suite，
不另起指标。每轮仍只做一个单一 component 的 0→1，不按 LOC 裁剪。

然后严格执行：

0. **Round lock（防重叠）**：tick 可能在上轮还没收尾时到达；此时不能开始新 task。
   在选 task 前先运行：

       python3 scripts/loop_lock.py check

   - 退出码 0：存在未过期的 round。**不要选新 task**；把脚本打印的 task 当作本轮
     target 继续（先看 `git status` / `git diff` 里未提交的进度）。如果该 task 已经
     commit 且 working tree clean，说明上一轮只是忘了 clear：清掉 lock 并报告完成。
   - 退出码 1：没有 active round，按 A/B 正常选路。
   - 选定 task 后立刻写入 lock（如果本轮是 resume，不要重写）：

         python3 scripts/loop_lock.py start --focus "<focus>" --task "<one-line task>"

   - E 节正常收尾（commit/push 或按停止条件报告）后清除：

         python3 scripts/loop_lock.py clear

   - 只有在本轮被上下文/工具异常打断、没走到 E 时保留 lock；下一 tick 会优先 resume
     同一 task。lock 超过 60 min 会被 `check` 当 stale 清掉，避免永久卡住。

A. 分支选择（先看有没有 --focus）
developer 可以在 prompt 里带一个 focus，替换默认的选路目标。`--focus=X`、`--focus X`、
`--focus on X` 都读作「focus 是 X」，例如：

    --focus on making the serving functions complete

- **没有 `--focus`：默认分支。** 目标是「MVP 依赖顺序」里的下一个 0→1 component。
- **有 `--focus`：focus 分支。** focus 就是本轮唯一 target，它决定 B 节选什么 task、
  F 节验证什么；「MVP 依赖顺序」让位于 focus 的实际顺序，其余范围规则原样适用。
- **focus 的语义是性能时，本 loop 不做**：报告「性能 target 走 `RSI_PERF.md`」并结束本轮。
  判断只看 focus 的语义（某个 kernel / context bucket / metric / 延迟吞吐），不看它写在
  哪个 prompt 里，所以 `RSI.md --focus=<perf 目标>` 不会落进两个文件之间的缝。
  **例外**：当前 serving-ceiling 阶段的 Phase 1–3 是架构 component（batching/paged KV/
  prefill path/kernel roofline），按上面的「当前阶段」执行；纯 kernel A/B 与 baseline
  gate 仍走 `RSI_PERF.md`。
- focus 由 `/loop` 的 recurring prompt 原样携带，**在本 loop 存续期间**持续有效；重新发起
  一个不带 focus 的 `/loop` 就回到默认分支。每轮输出要说明推进了 focus 的哪一部分、还剩什么。
- focus 一句话里混了多个 component（例如同时要 serving 与 benchmark）时，按单一 component
  规则拆开，只做其中一个，并说明下一轮做哪个。

B. 选 task（只选一个）
- 目标是 MVP 的某个小 component 的下一步，且必须是 0→1：补上第一个可用版本，或修一个明确缺口。
- **不按 LOC/文件数裁剪**。判断标准是 component 是否单一：一个 task 只能是一个 component 的 0→1。
  如果候选混杂多个 component，先拆开，只做其中一个。
- 不做 1→10 的展开：不要一次引入多个 quant / 多个 model / 多个 backend / 多个 harness。
- 不顺手重构、不新增依赖、不新增 docs topic、不改 design decision。
- 只有 task 混合多个 component、需要新依赖、新 design decision，或与 05/07 冲突时才停下并报告。

MVP 依赖顺序（仅在**没有** `--focus` 时按此从上往下取第一个未完成项，不要跳步）：
1. loader：tensor byte 读取、name→tensor 索引
2. model config：从 GGUF metadata 得到 typed Config
3. forward：单层 → 整模型（CPU reference 优先，输入 token id，不依赖 tokenizer）
4. sampler + per-token logprob
5. tokenizer + chat template（需要新依赖时会先停下来报告）
6. CLI / internal token-ID HTTP/SSE server（OpenAI-compatible schema 待 tokenizer）
7. benchmark：与 llama.cpp 同文件对照

C. 实现
- 只改该 task 必需的文件；match 周边风格；能删就删，能加一个小函数就不要抽象成框架。
- 遵守模块边界：operator 进 kernel/、I/O 进 loader/、scheduler/、frontend/；不跨 boundary include。
- 不做 over-design：不加未用参数、不加 config、不做插件系统，除非当前 task 已经需要。
- **loop 模式授权**：RSI.md 就是 developer 的 pre-approval。不要为每个 task 再问一次；
  按上面的 scope 规则自行选择、实现、简化、commit、push。只有触发停止条件时才报告。

D. 验证
- build + 相关 ctest 必须通过；报告实际运行的命令与结果。
- 若改了 loader/kernel/model，至少跑一次真实 27B GGUF 的相关路径（var/models/...）。
- 有 `--focus` 时再加一条：focus 自己定义了「这一轮算完成」的证据（某个 test、某条
  parity、某个 readout 数字）。把它跑出来并在输出里引用；没有证据等于没完成。
- 性能类改动不进这个 loop：走 `RSI_PERF.md`（要求 A/B 且 gate cell 无 regression）。
  例外：serving-ceiling 阶段的 readout/parity 验证（见「当前阶段」），不要求 A/B gate；
  纯 kernel 调优仍走 `RSI_PERF.md`。

E. 收尾（每轮都做）
- 运行 `/simplify`，应用它的 findings；跳过时说明原因。
- 通过后 commit 并 push 到 main（一个 logical change 一个 commit，message 用英文）。
  有 `--focus` 时 commit message 加一行 `Focus: <focus>`。
- 失败或未通过验证：不 commit，输出阻塞点。不要 `git reset --hard` 或 `git checkout -- .`
  去「恢复 clean」：working tree 里可能有 developer 未提交的工作，丢弃它不在 loop 授权内。
- 正常收尾后运行 `python3 scripts/loop_lock.py clear`（commit/push 成功，或按停止条件
  报告阻塞点；只有被上下文/工具异常打断、没走到本节时才保留 lock 给下一 tick resume）。

F. 输出（简短）
- 本轮选了什么、为什么是 0→1（focus 分支说明它如何落实 focus）
- 改了哪些文件、测试结果
- /simplify 修了什么
- 下一轮的 1–3 个候选（只列，不做）

停止条件（只有这三种）：
- 候选混合了多个 component，拆分后没有单一 component 的 0→1；
- 需要新依赖或新的 design decision；
- 与 05/07 的既定 decision 冲突。
遇到以上情况只报告，不自行扩大范围。

时间盒：每轮实现尽量控制在 ~8 分钟内，剩余时间用于验证与报告；超过 10m 的 round
顺延到下一次 tick。
```

## Notes

- **focus 是 prompt 的语义，不是新的 decision。** 加 `--focus` 不新增 docs topic、
  不改 05/07、不动 `contract/` 与 suite，也不改任何完成判据——它只替换「本轮选哪个
  task」这一步的输入。没有 focus 时的行为与之前逐字相同。
- **focus 受同样的范围规则约束**：一个 focus 仍然只能拆出一个单一 component 的 0→1；
  它不能把 loop 变成一个可以随意重排 MVP 顺序的万能授权。
- **性能与功能是两个 loop。** 本文件是功能/MVP 分支；性能分支在 `RSI_PERF.md`
  （profile + A/B + `promotable`）。不要在这里做「顺便优化」。serving-ceiling 阶段
  的 Phase 1–3 例外：它们是 serving 架构 component，按上面「当前阶段」执行。
- **环境**：GPU 工作用 GPU 1（`CUDA_VISIBLE_DEVICES=1`），GPU 0 常驻外部 `xinfer`；
  ctest 里 `INSTINCT_TEST_MODEL` 必须是**绝对路径**。