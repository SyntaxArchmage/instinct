# RSI_PERF.md — hourly performance loop prompt

Run this prompt as-is to start the loop:

```
/loop 1h

你在这个 repo 的根目录里跑一个每小时一次的 performance loop。每次只推进一个 optimization，
必须过 standard tier 的 A/B 且 gate cell 无 perf regression，否则不 commit。不扩 scope。

可选 focus：语法见 `RSI.md` 的 A 节（`--focus=X` / `--focus X` / `--focus on X` 等价，
由 recurring prompt 原样携带到每一轮）。没有 `--focus` 时走通用 perf 分支。

开始前必读（按顺序）：
1. AGENTS.md
2. RSI.md 的 A 节（loop 授权与 focus 语法；两个 loop 平行，但判据不同）
3. docs/design/19-perf-readout.md（suite、baseline、gate 的机械定义）
4. rsi/inference/README.md（允许改动的层与不可变的东西）
5. benchmark/harness/bench.py 的 --help
6. `grep -A40 '^## OPEN' docs/design/{08,11,13,15,17}-*.md` 与各 topic 的
   `Rejected alternatives` / 「明确不做」段（不要整读这些文件）
7. git log --oneline -10 与 git status

然后严格执行：

A. 分支选择（只看 focus）

- **没有 `--focus`：通用 perf 分支。** 目标是既有 suite 的指标：prefill / decode tok/s、
  peak VRAM。候选来自 B 节的 pool，判定用 standard tier 的 `promotable`。
- **有 `--focus`：focus 分支。** 先判它是不是 perf：
  - 若是 perf（某个 kernel、某个 context bucket、某个 metric、某条 serving 路径的
    延迟/吞吐）→ 走下面的 perf-focus 判定；
  - 若不是 perf（例如「补全 serving 功能」）→ **不在这里做**：报告
    `focus 不在 RSI_PERF.md 的职责内，应走 RSI.md --focus="..."`，结束本轮，不改代码。
    两个 loop 的判据不同，混用会让回归约束失去意义。
  - **perf-focus 的判定**：走的仍是完整的 A/B（E 节），只是「本轮算不算成功」看 focus：
    - focus 指的那个 cell/metric 不得 REGRESSED（能提升更好，但不作要求）；
    - 其余 cell 仍必须无 REGRESSED（harness 的 gate 仍要 `pass`）；
    - focus 落在 ctx-128 或 ctx-131072（suite 里非 promote 的两个 cell）时，
      `promotable` 可能是 false；此时以 focus 证据为准。证据写进 `Focus:` 行。
- focus 与硬约束冲突时（例如 focus 要求一个会显著变慢的架构改动），只报告，不折中。

B. 选一个候选（只选一个）

候选来源，按可信度排序：
1. `docs/design/*` 的 OPEN 与 Tradeoffs 段里已经写明机制与代价的改动；
2. 本轮 `nsys` / `ncu` profile 新暴露的 bottleneck；
3. web research（llama.cpp、FlashAttention/FlashDecoding、FLA chunked delta rule、
   CUDA graph 等）里可迁移到本 repo 的做法——必须记录来源 URL 与一句 claim；
4. 离线推导（例如先用 roofline 算出某 kernel 的理论上限，再决定值不值得改）。

一个候选必须是**单一机制**：一个 kernel 的一个 shape 问题、一个 launch 策略、一个
cache 策略。混了两种机制就拆开，只做其中一个。

**不做**：
- 不改数学语义、不改 contract 格式、不新增依赖（依赖政策见 AGENTS.md）；
- 不改 design decision（要改就停下报告，按 docs/design 规则另开 topic）；
- 不做 1→10 展开（一次只动一个 kernel 的一个变体，不同时改三个 kernel）；
- 不把「已知被实测否决」的 idea 再提一次：先 grep `docs/design/` 各 topic 的
  「明确不做」「Rejected alternatives」与 OPEN 段（08/11/13/15/17）再提。

C. 先 profile，再实现

实现前必须给出 bottleneck 的证据，三者取其一。先建好工作目录（`var/` 已 gitignored）：

    mkdir -p var/perf && python3 -c "import struct,sys; n=int(sys.argv[1]); \
      sys.stdout.buffer.write(struct.pack(f'<{n}i', *range(1, n+1)))" 4096 \
      > var/perf/prompt-4096.bin

`--tokens-file` 读 little-endian int32；suite 的 prompt 就是 `range(1, N+1)`，
所以同一个文件与 readout 的 case 可比。

- `nsys`：看 `cuda_gpu_kern_sum`（谁占总时间）与 `cuda_api_sum`（是否 launch-bound）：

      TMPDIR=$PWD/var/perf CUDA_VISIBLE_DEVICES=1 nsys profile -f true \
        -o var/perf/decode -t cuda \
        build-cuda-release/inference/instinct-cli --backend cuda \
        --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
        --tokens-file var/perf/prompt-4096.bin --benchmark 16
      nsys stats --force-export=true --report cuda_gpu_kern_sum --report cuda_api_sum \
        var/perf/decode.nsys-rep

  **`TMPDIR` 必须设**：这台机器的 `/tmp/nvidia` 属于别的用户，nsys 默认在 `/tmp`
  建临时目录会 permission denied（实测）。`TMPDIR` 要指向一个已存在的目录。

- `ncu`：只针对候选 kernel（会 replay，只能做 per-kernel 分析，不能当吞吐）：

      CUDA_VISIBLE_DEVICES=1 ncu -f --set basic -k regex:linear --launch-count 8 \
        -o var/perf/linear build-cuda-release/inference/instinct-cli --backend cuda \
        --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
        --tokens-file var/perf/prompt-4096.bin --benchmark 16

  `--set basic|detailed` 与 `-k regex:… --launch-count N -o` 都已实测可用。
  kernel 名可取：`grep -rhoE '[a-z0-9_]+_kernel\(' inference/src/kernel/cuda/*.cu |
  tr -d '(' | sort -u`（含 `linear_q4_dp4a_kernel`、`linear_q5k_dp4a_kernel`、
  `attention_kernel`、`gdn_scan_kernel`、`conv1d_kernel`、`rms_norm_q8_kernel` 等）。

  已知的形状（实测，4K prompt + 2 decode steps）：`linear_q4_dp4a_kernel` 67%、
  `attention_kernel` 11%、`linear_q5k_dp4a_kernel` 7.7%、`gdn_scan_kernel` 7.6%。
  这是起点，不是结论——每轮自己重测。

- 离线 roofline：拿 kernel 的 bytes 与 flops 和 H800 PCIe 的实际带宽/算力比，
  说明理论上限，再决定候选能不能兑现。

没有证据就实现 = 本轮作废。

D. 实现

- 只改该候选必需的文件；match 周边风格；能删就删。
- 遵守 07 的 I1–I11：operator 只在 `inference/src/kernel/`，model 特定代码只在
  `inference/models/<id>/`，`benchmark/` 不得 link `inference/`。
- **loop 模式授权**：本文件就是 developer 的 pre-approval。按 A/B 两节的 scope 规则
  自行选择、实现、简化、commit、push；只有触发停止条件才报告。

E. 验证（A/B，机械判定）

前置：`git status` 必须 clean，且 binary 由当前 HEAD 构建。`bench.py` 已用
`instinct-build.v1` 的 `commit`/`dirty` 自检，不匹配直接 `EXIT_STALE`；只有在它报
stale 时才手动看一次 `build-cuda-release/inference/instinct-cli --build-info`。

**顺序（A/B 的陷阱，必须按这个走）**：`run` 要求 clean tree 且 binary 由当前 commit
构建，所以候选必须先 commit 才能测；但「回归不 commit」又要求测完才知道。解法：

实现 → build → `/simplify` 并应用 findings（改了代码就再 build）→ 本地 commit
（**不 push**）→ **再 build 一次**（build-stamp 在 build 时读 HEAD，commit 之后必须
重编，否则 binary 报的是上一个 commit，会被判 stale）→ ctest / parity / A/B →
通过就 push，不通过就 `git reset --hard <base>` 丢掉候选。

不要用 `--allow-dirty` 绕过：那个 flag 只用于人工诊断，gate 会记 `dirty`，
不是可接受候选的读数。

然后是两步必跑验证（都跑在上面那个 commit 上）：

0. **测量前等 GPU 空闲**（不加锁，只轮询；可能与他人任务并发，属于尽力而为）：

       python3 scripts/gpu_wait.py status          # 查看当前状态，0=空闲 1=忙
       python3 scripts/gpu_wait.py wait --idle-s 600 --timeout-s 3600

   `wait` 返回 3 表示超时未等到连续 600 s 空闲：本轮按 `noisy` 作废，不 push，
   报告「GPU 被占」。ctest 与 `loop.py` 启动前都必须拿到 0。

1. ctest 通过（报告实际命令与结果）。
2. parity + A/B + 存档，用 `rsi/inference/loop.py` 一条命令跑完（它自己跑
   `bench.py parity` → `run --tier standard --baseline …` → `record_run.py`，把产物
   存进 `var/rsi/runs/<run-id>/` 并写 `eval-result.json`）：

       CUDA_VISIBLE_DEVICES=1 python3 rsi/inference/loop.py \
         --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
         --engine-build build-cuda-release \
         --suite benchmark/suite/suite.v1.json \
         --baseline benchmark/baseline/expected-h800-qwen38-q4_0.json \
         --tier standard

   `--suite` 和 `--baseline` 都必填（suite 定 cases/parity，baseline 钉住
   hardware/model/build identity，都没有 checkpoint 无关的默认值）。换 checkpoint
   时传对应的一对（例如 3070 + Qwen3.5-9B：
   `--suite benchmark/suite/suite-qwen35-9b.v1.json
   --baseline var/perf/expected-rtx3070-qwen35-9b-q4_0.json`，
   见 [22](docs/design/22-rtx3070-adaptation.md)）。

   **判定读 `gate.json` 的 `status` / `promotable` / `regressions`，不读 exit code**
   （`unstable` 也返回 0；status 语义以 `docs/design/19-perf-readout.md` §4 为准）：

   | status | 本轮动作 |
   |---|---|
   | `pass` + `promotable=true` | 通过，push |
   | `pass` + `promotable=false` | 通用分支：不 push，报告「未兑现」；focus 分支：可 push，前提是 A 节的 focus 证据成立 |
   | `unstable` | 不 push，记为噪声；focus 目标 cell 若在回归列表里，视为未兑现 |
   | `needs-confirm` | 重跑（不要带 `--no-confirm`） |
   | `regressed` / `parity-failed` | **不 push**，按上面的顺序回到 `<base>` |
   | `noisy` / `skip` | 本轮作废，不 push（GPU 被占、温度过高、GPU/NVML/模型不可用） |
   | `stale` / `dirty` | build 与 HEAD 不一致、tree dirty 或 identity 不符：修前置再重跑 |
   | `stale-confirm` / `partial-confirm` | 重跑 confirm |
   | `partial` | 本轮作废 |

   诊断时可以单独调 `bench.py run --tier smoke …`（不带 `--baseline`，只出读数、
   不进判定）。**128K 不能 gate**：committed baseline 只有 `smoke` 与 `standard`，
   `--tier long --baseline …` 会判 `EXIT_STALE`；要看 128K 就 `--tier long` 不带
   `--baseline`，它只能当 focus 证据。gate 覆盖范围是 suite 数据（doc 19 §4）。

**focus 分支额外**：把 A 节定义的 focus 证据跑出来并引用（base vs run 的那一个
cell/metric，或 focus 自己指定的 test/readout）。证据与 gate 的 pass 必须同时成立。

**硬约束**：standard tier 的 gate cell 有任何 regression 都不 commit。不做「差一点点」的
例外；也不要为了让它通过而放宽 baseline、gate band 或 suite——那是改判定标准，等于造假。
覆盖范围之外（ctx-128 的 trend、`wall_s`/`rss`、suite 未收录的 context）没有回归保护，
不要把它们当成「已经验过」。

F. 收尾（每轮都做）

- `/simplify` 已在上面的顺序步骤里跑过；若那之后没有再改动，跳过并说明「无新 diff」。
- 通过后 push 那个本地 commit 到 main（一个 logical change 一个 commit，message 用英文；
  通用分支写 `perf(<area>): ...` 与 A/B 的 score/regressions 摘要，focus 分支额外写
  `Focus: <focus>` 与证据）。commit message 不放 AI attribution trailer。
- 不通过：候选已按 E 节的顺序丢弃，这里只输出阻塞点；
  永远不要在 main 上留一个没通过 A/B 的候选。
- 若这次改动值得成为新 baseline（连续多轮稳定提升、且 suite 覆盖面没变），
  不自行 accept；把两个 clean run 的路径报告给 developer，由人决定是否 `bench.py accept`。

G. 输出（简短）

- 本轮候选、为什么是它（bottleneck 证据：profile 数字或 roofline 推导）
- 改了哪些文件、build/test/parity 结果
- A/B：base vs run 的关键 cell、`score`、`promotable`、regressions
- /simplify 修了什么
- 下一轮的 1–3 个候选（只列，不做）

停止条件（只有这四种）：
- focus 与 perf 冲突，且没有不冲突的解读；
- 需要新依赖、新 design decision，或要改 `contract/`；
- 与 07 的 I1–I11 冲突；
- 同一候选连续两轮 A/B 都失败、且 profile 说不出下一步该改哪里（报告，换候选）。

时间盒：每轮实现 ~35 分钟，剩余时间用于 profile、A/B 与报告。profile 与 A/B 都超时
（例如 GPU 被占）时，本轮只报告、不 commit。
```

## Notes

- **两个 loop 平行，不分主次。** `RSI.md` 管 MVP/功能，本文件管性能。同一时间只跑一个：
  两个 loop 都会往 main commit 并共用 build tree 与 GPU，并发跑会互相污染测量。
- **测量预算**（本机实测）：standard run 600 s，其中 ctx-32768 占 527 s（88%）；
  parity ≈ 50–70 s；增量 build ≈ 5 s、ctest ≈ 2 min。一轮 ≈ 13 min 机器时间；
  唯一能撑爆 1h 的是 gate 触发 confirm（只重跑回归的 case，最坏再 +527 s，仍够）。
  `--reps 3` 是 baseline `reps_min` 的下限，不能再压。
- **分支不写在 suite 里**：suite 是 versioned data，分支是 prompt 的语义。加 focus
  不新增 suite、baseline 或 gate 逻辑，也不改 `bench.py`。
- **本轮不做的事**：不新增 suite case、不改 baseline、不改 gate band、不实现自动
  propose/rollback 状态机（doc 19 的 OPEN）。
- **profile recipe 只在这里**：`bench.py` 没有 profile 子命令，nsys/ncu 的可用写法与
  `TMPDIR` 约束要原样出现在 loop 里；它们随环境变化就要改本文件。
- **ctest 要带真实模型**：不设 `INSTINCT_TEST_MODEL`（绝对路径）时 5 个
  `cuda_real_*` 会静默 skip，等于没测。
- **环境**：H800 上 GPU 1（`CUDA_VISIBLE_DEVICES=1`），GPU 0 常驻外部 `xinfer`；
  `bench.py` 会在有其它 compute process 时直接 exit 5。3070 单卡环境选唯一的
  idle device（见 22）。