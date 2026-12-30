# Cache retention：2026-12-29 E3 实验

本实验验证 `instinct-paper/notes/cache-retention-question.md` 与
`instinct-evidence.md` 的 E3。基于 `7921176`，分支
`experiment/cache-retention-20261229`。这是独立的实验实现，不是 engine promotion。

## 实现与口径

`harness/cache_retention.py` 实现 ancestor-closed cache，每次 admission 保护当前
请求的整条路径，容量必须足够容纳一个请求。只淘汰 leaf；未访问的未来分叉不参与
branch 判定。每个完整请求访问记到整条路径。

对照有 leaf LRU、LFU、SLRU、opening priority、session recency、整枝退出、
枝尾免费。LFU/SLRU/priority 采用与 SGLang `evict_policy.py` 类似的 score；
本实验不是 SGLang 的完整实现，也不比较 framework 的端到端性能。
session recency 只是信号 proxy，没有 session close 事件。

整枝退出选择最冷 leaf，沿已观察到的独占 chain 退出，到 fork 停；最后一条 chain
只退出满足 deficit 的长度。枝尾免费先选距离已观察 branch 尾端不超过固定额度的
leaf，再按 LRU 退出。扫 1K、8K、32K、128K tokens 的额度，尚未实现在线 `p_b`
和 `T_new / t_h` 估计。

同时记录两种互斥设置：无 host tier 时的重算量；有无限 host backing、已完成
write-through backup 时的取回量。后者不包含 eviction 时的 D2H 代价。
不把两种设置的成本相加。没有计入 decode、并发 live request 的 pinning、GDN
checkpoint、SSD 或有限 host 容量。

Belady 对照逐 block 展开请求，允许保留不含祖先的集合。因此它是重算 token 数的
relaxation lower bound，不是可实现的 radix policy，也不是时间指标的上界。

## 第一组：paper fixture 的时间重排

24 sessions × 30 requests，64-token block，独立前缀节点共 1,561,088 tokens。
原始数据的 16-token block hash 每四个取一次，保留 64-token 边界的 chain identity。
该 fixture 只保留每个 session 相对自身首请求的时间，所以 `aligned-start` 不是原始
跨 session 时间线。`round-robin` 和每次切换连续处理 5 请求的 `task-bursts` 也都是
人为顺序。synthetic 场景另标记，不代表 Owner 实测。

210 个配置完成；表内变化指无限 host 下取回 token 数相对 LRU 的变化，负数更好。

| 顺序 | GPU token 容量 | LRU 取回 tokens | 整枝退出变化 | 8K 枝尾免费变化 | LFU 变化 |
|---|---:|---:|---:|---:|---:|
| aligned-start | 524,288 | 656,448 | +2.03% | +338.79% | +492.00% |
| round-robin | 524,288 | 18,693,888 | +0.07% | −13.44% | −47.80% |
| round-robin | 1,048,576 | 4,506,176 | +2.65% | −66.22% | −67.78% |
| task-switch（synthetic） | 98,304 | 802,816 | 0.00% | −47.73% | +0.13% |

这组结果支持的结论：整枝退出与 leaf LRU 接近；固定免费额度具有明显的顺序和容量
敏感性；频次策略也没有跨顺序的稳定优势。不能从挑出来的 round-robin 优势推断
真实 PA 下有效。

原始结果：worktree 内 `var/cache-retention/cpu.json`。包含全部配置、逐请求的
token 数统计、relaxed Belady、fixture SHA-256、code commit 与 source SHA-256。
不包含用户身份、对话或原始 block hash。

## 第二组：原始时间线

从 pinned release 的 119 个分片重新抽样。固定 seed 1、35 个 eligible user-weeks，
恢复与 paper fixture **完全相同**的 24 sessions / 720 requests / block paths，唯一
变化是全部 session 使用同一个时间原点。`chronological` 按原始 request start time 排序。
这仍是经过长度过滤、每 session 前 30 请求的一个 user-week，不代表完整 PA 分布。

| KV 容量 tokens | LRU 取回 tokens | 整枝退出 | 8K 枝尾免费 | LFU |
|---|---:|---:|---:|---:|
| 131,072 | 32,832 | 32,832 | 47,616（+45.03%） | 42,944（+30.80%） |
| 262,144 | 2,880 | 2,880 | 21,440 | 37,952 |
| 524,288 | 0 | 0 | 18,560 | 21,312 |
| 1,048,576 | 0 | 0 | 0 | 4,416 |

该样本不支持以固定免费额度替代 LRU；整枝退出与 leaf LRU 一致。整棵树超过
容量不等于时间局部的工作集超过容量。第一组重排制造的取回压力不能当作原始时间线
的实测。这里只报告 token 数，不把它们称为真实 engine 的 task completion time。

原始结果为 `var/cache-retention/chronological.json`，fixture metadata 为
`var/cache-retention/chronological-fixture.meta.json`。第一组全部 210 个配置另重复
一次，逐请求计数和 Belady bounds 完全一致；重复结果为 `cpu-confirm.json`。

## GPU 校准

`inference/tests/unit/probe_cuda_retention.cpp` 测量 128–65,536 token 的 pinned
H2D，32 个 slab、64 KiB/token，block 为 128 token。对照原有 block-major 主存布局的
逐 block/逐 slab 拷贝与 layer-major 主存布局的 extent 8/128/512。
布局与 extent 的收益合并测量，不能单独归因于其中一个。记录 wall time、CUDA event
time、每次原始样本和 copy 数；逐 byte 验证各 layout 恢复相同的逻辑数据。

在连续 idle 120 s 的 GPU 0（H800 PCIe）上完成 20 个配置，每个配置 3 次测量、
1 次 warmup，全部通过 byte verification。

| 取回 tokens | 原布局 copies / wall ms | extent=512 copies / wall ms | 搬运加速 |
|---|---:|---:|---:|
| 4,096 | 1,024 / 7.151 | 32 / 5.033 | 1.42× |
| 16,384 | 4,096 / 27.290 | 32 / 18.760 | 1.45× |
| 65,536 | 16,384 / 108.095 | 32 / 74.545 | 1.45× |

大 extent 的 `t_h` 约 1.141 µs/token，取 16K 与 64K 两档单位 wall time 的 median。
这个数包括本机 host/PCIe 条件，不是跨机器常数。原始样本及二进制 SHA-256 在
`var/cache-retention/gpu/transfer-calibration.json`。

`harness/cache_retention_gpu.py` 只在指定 GPU 没有 compute process、连续 idle 120 s
后启动；`auto` 选择第一张满足条件的卡。按 GPU UUID 隔离其它卡的进程；测量中出现
外来进程则终止本实验的 process 并拒绝结果。不停止其它任务。

可选用当前 engine 的 f16 paged server、关闭 prompt cache，测量 cold prefill 深度
曲线。由累计曲线差估计 suffix prefill 只是 cost model，未直接测量 warm suffix。
`max(0, T_restore − T_new)` 只是理想 overlap 的 exposed wait，未实现层间流水，
没有 layer fill/drain 和 PCIe contention；任何 predicted 字段都不是任务完成时间实测。

已测 Qwen3.8-27B Q4_0、f16 paged KV、现有 CroqTile kernels、chunk=128，
各档 3 次，cold prefill median 为：1K 0.316 s、4K 1.546 s、16K 10.419 s、
32K 32.891 s。前 3 档与无 CroqTile 构建的首 token 对照为 9/9 一致，属于
screening，不是 model quality parity gate。完整短曲线与 model/binary/source SHA-256
在 `var/cache-retention/gpu-short-calibration.json`。

原始时间线已经给出保留策略的负结果，不再为这一结论重复大 context cold prefill。
没有对 32K 以上外推，因此不生成全 trace 的时间预测，不报告已验证的 `x*` 或流水收益。

## 24G 单点真实 engine A/B

main 的 `kv_cache_bench.py::suffix_cache_args` 为全部 suffix entries 预留容量，
明确避免 eviction；`test_prefill_cache.cpp` 用 fake model 检查 demote/promote，
`test_cuda_real_model.cpp` 包含 paged host reload 与共享 block 的 correctness case。
这些 case 本身没有给出显存压力下的端到端性能对照。

本次只选一个固定点：Qwen3.8-27B Q4_0、f16 paged KV、CroqTile、chunk=128、
concurrency=1；四个互不共享前缀的 32,768-token task 轮流访问，各输出 8 个 greedy
tokens。先完成四次 cold setup，再测 32 次 task 切换。host budget 为 524,288
tokens，paged reserve 为 3,584 MiB。要求 pool 小于 131,072-token 工作集、至少
32 次 promotion、每次完整 cache hit 且输出与 cold setup/base 完全相同。

在 idle H800 PCIe GPU 0 上用 paper 的 `vram_cap.py --limit-mib 24564` 限制容量，
启动时实际剩余 24,562 MiB。这模拟 24G capacity，compute 与带宽仍来自 H800，
结果不能直接当作 RTX 3090/4090 的性能。

baseline 为接入 host extent 之前保存的 main-equivalent server，候选仅开启
`INSTINCT_HOST_EXTENTS=ON`，默认 OFF。候选按连续 physical blocks 建立最多 32-block
的 layer-major pinned extent，按连续 host/device ranges 合并 D2H/H2D；保留各 logical
block 的 identity、共享关系和原有持久化格式。LRU 与 admission policy 保持原实现。
共享 extent 的释放粒度变粗，可能提高其它负载的 host memory 使用量。

这是同一点的一次 A/B pair；32 次 steady requests 是同一个 server 内的样本，
不是 32 次独立实验。cold setup、steady requests、promotion 累计时间分别报告。
原始样本、server logs、memory、config 与 binary SHA-256 在
`var/cache-retention/perf-24g/`，最终对照为 `ab.json`。

两边 pool 均为 613 blocks / 78,464 tokens，均发生 34 次 demotion、32 次
promotion，32 次 measured requests 全部 `cache_n=32768`、`prompt_n=0`，
每个 8-token 输出与本 task 的 cold setup 相同，base/candidate 输出逐 token 相同。
GPU UUID guard 没有检测到其它 compute process；实验结束已释放 server 与 cap。

| 指标 | main baseline | host extent | 耗时减少 |
|---|---:|---:|---:|
| warm TTFT median | 80.219 ms | 63.637 ms | 20.67%（1.261×） |
| warm 8-token 请求 wall median | 157.480 ms | 141.103 ms | 10.40%（1.116×） |
| 全部 32 次 warm 请求 wall 总和 | 8.357 s | 7.473 s | 10.58%（1.118×） |
| promotion 累计时间 | 5.276 s | 4.458 s | 15.50% |
| demotion 累计时间 | 6.265 s | 5.456 s | 12.92% |
| 四次 cold setup 请求 wall 总和 | 134.889 s | 134.495 s | 0.29% |
| 完整运行（load + setup + warm） | 146.284 s | 144.993 s | 0.88% |

首轮四次 warm 请求分别为 3.697 s / 3.289 s，包含首次 host backup/pinned allocation
开销；随后 28 次请求总和为 4.661 s / 4.184 s（减少 10.23%）。所以收益并非只来自
首轮。promotion/demotion 时间来自 server 的累计统计，与请求 wall 不是可直接相加
的独立阶段，也不等于纯 H2D/D2H 时间。

peak RSS 为 24,932,580 KiB / 24,929,260 KiB，本点未观察到 host memory 增长。
NVML sampler 的 `peak_device_bytes` 为 null，不能据此声称测到了 peak VRAM；
capacity pressure 由 cap 和实际 pool/working-set 大小验证。

结论：这个固定 task-switch pressure point 支持 layer-major host extent 搬运的
有效性，warm 请求约快 1.12×；cold prefill 主导的完整任务改善很小。它不验证
新 retention policy 或层间流水，不代表真实 trace 或其它 GPU 上的普遍收益。

validation：`model.cuda_host_extents` 通过 byte verification、range rejection、
extent/legacy 持久化 bytes 一致性和 legacy reload；CPU replay 的 9 个 tests 通过。
main 原有的 `frontend.prefill_cache` demote/promote 与 persistence tests 也通过。

### Commit 前 `/simplify` 检查

原始 review 在 `var/cache-retention/simplify-review.txt`。处理结果：

- #2、#3 已修复：GPU launch 直接使用被监控卡的 UUID，并固定 `PCI_BUS_ID`；
  replay 深度在 GPU launch 前检查，完整 calibration 在生成时间预测前写出。
  增加 UUID launch test 后，CPU tests 共 10 个通过。
- #1 不触发当前 repo 的 ODR 问题：包含 `paged_model.h` 的两个 TU 分别属于
  server 和 `test_cuda_real_model`，均链接 `instinct_models_cuda`，继承 PUBLIC 宏。
  保留 target 范围，避免把 model 实验宏扩散至无关 targets。
- #4、#5 保留：OFF 是逐 block baseline；offload 按 physical ID 连续分组，reload
  同时检查 extent identity、host slot 和 device ID 连续性，分组条件不同。
- #6–#9 保留小型实验脚本的局部实现：probe 初始化与校验各自明确 offset；两个
  harness 的配置与结果结构不同；small source files 的 hash、固定 source/scenario
  清单没有引入额外框架。此次不扩大为通用 benchmark refactor。
- #10 的 Belady 重复判断不成立：当前每个 scenario/capacity 只计算一次；各 policy
  replay 重建 Tree 的 CPU 开销可接受。#11 的一秒监控为尽快拒绝 GPU contamination，
  保持测量口径。#12 的绝对路径记录此次机器的真实复现条件，保留。
- #13 的 OFF 判断不成立：已运行的 build 为 ON，且单点 A/B 覆盖 ON 的实际
  offload/reload。partial/shared reload 的完整 real-model suite 本次未跑。
  #14 保留现有 CMake option 风格：无 CUDA 时不构建该 backend，选项无运行效果。

## E1：真实 warm suffix（2026-12-30）

在连续 idle 120 s 后使用 GPU 1（H800 PCIe），24G cap 下实际空闲 24,562 MiB，
pool 为 613 blocks / 78,464 tokens。固定 32K prefix + 1K fresh suffix、8-token
greedy 输出、chunk=128、concurrency=1，使用现有 host extents。
先测同一个 resident prefix 的两次 exact hit 与八次不同 fresh suffix，再冷填充
另外三个 task，轮流访问四个 task 八次。cache/host budget 都为 1,048,576 tokens、
64 entries，以避免 entry 容量误淘汰前缀；真实 GPU pool pressure 保持不变。

| 指标 median | resident | 四 task pressure |
|---|---:|---:|
| prompt_ms | 3,748.670 ms | 3,956.126 ms |
| TTFT | 3,767.661 ms | 3,975.994 ms |
| 8-token 请求 wall | 3,844.820 ms | 4,053.459 ms |

resident exact clone 的 prompt_ms median 为 2.456 ms，扣除后估计 `T_new=3,746.214 ms`。
整个运行发生 8 次 promotion、24 次 demotion；resident 阶段最大 KV 工作集不超过
41,024 tokens，小于 pool，四次 cold setup 均无 cache hit，因此将 promotion 归于
pressure 阶段。当前 server 只打印最终累计计数，未逐请求测量 promotion。
promotion 累计
3,955.3 ms、demotion 累计 7,609.7 ms。pressure 前两次 prompt_ms 为 5,222.139 /
4,834.534 ms；未逐请求拆分其额外代价，原因尚未确定。
全部请求 cache_n/prompt_n 与预期一致。
GPU guard 未发现外来 process，server 与 cap 已释放。脚本最初超出 CLI cache budget
上限，尚未加载模型即退出；失败日志保留于 `launch-failed/`，不计入结果。

这不是 M3 的性能证明。resident/pressure 使用不同 fresh suffix，约 208 ms 的
median TTFT 差包含 clone、offload、allocation、reload 等影响，不是纯 H2D。
pressure prompt_ms mean 约 4,234 ms，比 resident median 高约 485 ms；mean 与 median
的差来自前两次慢请求。累计 promote_ms / 8 约 494 ms，同样不能当作纯 H2D。
`T_new` 是完整 1K suffix 的估计；旧 KV 必须在第一个 128-token chunk 访问对应层
之前就绪，不能用完整 `T_new` 直接宣称 `x*` 已验证。
下一步 prototype 要用逐层 event 验证依赖与 overlap，检查 allocation 是否串行化。
为了让隐藏的搬运占比可观察，可固定使用一个 128-token suffix 的 pressure point，
保持相同 24G cap 与 32K prefix，不展开容量/context sweep。

原始数据、逐请求 timings、输出和日志：`var/cache-retention/warm-suffix-24g/`。
运行脚本为 `harness/cache_retention_warm_suffix.py`，通过原有 `vram_cap.py` 包裹。
Owner `traj.jsonl` 只有时间/长度/cached counts，不能据此完成 E2/E5 的 prefix topology
或 shared-length 验证。现有 FreeInference sample 有 24,392 nodes、33 forks、24 sessions，
最大深度 116,544 tokens；这是 proxy sample，不是 Owner 的结构证据。

## M3：layer reload 单点实验

新增默认 OFF 的 `INSTINCT_LAYER_RELOAD`，要求 `INSTINCT_HOST_EXTENTS=ON`。
reload job 持有 pinned host blocks 与额外 physical block references，首次 forward
才在 nonblocking stream 排入按层 H2D；default stream 在对应层前等 event。
aligned clone 共享 job；partial clone、batch decode、save/restore 和 offload 使用
同步 fallback。resident mirror index 上未完成的 job 必须先 finish，才能交给另一个
state 使用。model 必须在所有 states/images/jobs 之前创建、之后销毁；持有 live
states 时不得 move model，这是已有 `PagedState::owner` 的生命周期要求。

固定 24G cap、GPU 1、CroqTile/f16、pool 78,464 tokens，4 个 32K task、
concurrency 1，每次加 128 fresh tokens、生成 8 tokens，32 次轮流切换。
工作集从 131,072 增长到 135,168 tokens。baseline/candidate 都开 host extents，
只切换 layer reload flag。第二轮反转执行顺序，复用第一轮保存的两个 binaries。

| 指标 | 第一轮 baseline → candidate | 反向第二轮 baseline → candidate |
|---|---|---|
| TTFT median | 713.413 → 654.798 ms（−8.22%） | 658.829 → 627.202 ms（−4.80%） |
| 请求 wall median | 790.546 → 732.154 ms（−7.39%） | 735.972 → 704.573 ms（−4.27%） |
| 全部 32 次 warm wall | 27.784 → 26.310 s（−5.31%） | 26.910 → 27.033 s（+0.46%） |
| 前 4 次 warm wall | 4.945 → 5.715 s | 5.045 → 6.120 s |
| 后 28 次 warm wall | 22.839 → 20.595 s（−9.83%） | 21.865 → 20.913 s（−4.35%） |
| 含 load/cold setup elapsed | 166.388 → 164.141 s（−1.35%） | 165.661 → 164.716 s（−0.57%） |

两轮两边均 64 demotions、32 promotions，所有 setup/warm greedy tokens 完全一致，
cache_n/prompt_n assertions 通过，GPU guard 未发现外来 process。
NVML peak_device_bytes 未取得，不据此声称 peak VRAM 改善。
candidate 将 H2D 延迟到 forward，累计 promote_ms 的边界已变，不能当纯搬运速度。
TTFT median 与后续请求均有正向证据，但首次切换退化导致全 warm workload
未稳定改善；暂保留为默认 OFF 的实验机制，不能当 main promotion 结论。

数据在 `var/cache-retention/layer-reload-24g/ab.json` 与
`confirm-reverse/ab.json`，profile 只用于验证同一 32K+128 机制的 overlap，
不新增性能容量点。可用 `INSTINCT_TEST_RELOAD_PROFILE=1` 启动真实模型 CUDA test，
`cudaProfilerStart/Stop` 仅圈定 reload 后第一次 suffix forward，cold setup 不计入。
SQLite timeline 中 256 次 large H2D 共 2,147,483,648 bytes，在独立 stream 上
active 37.857 ms、span 38.222 ms，其中与 kernel intervals union 重叠 36.987 ms
（97.70%）。这是实际 copy/compute overlap 的证据，不是端到端收益估算。
profile 下 kernel active 459.736 ms，不能与无 instrumentation 的 request timings
混用。profile reserve 最初误设 8GiB，pool 仅 2,944 tokens，cold prefill 失败；
修为 1GiB 后 pool 40,960 tokens，logits 逐值相同，失败记录单独保留。

`/simplify` 已审查 async ownership、default-OFF 路径与 workload 可比性。
修复 pending resident block 复用与 include guard；保留 batch/persistence 同步 fallback。
审查称单请求 forward/decode 经过 prepare_batch，经调用链检查为误判：两者直接
prepare_state → DeviceModel，只有 batch API 经过 prepare_batch。
job 的 model pointer 沿用既有 owner 生命周期，不允许 move live model。
保留两套 copy 循环与 opt-in profile test，便于此实验直接比较同步与层间路径；
未新增通用 transfer abstraction。ON 的 byte/real-model tests 和 10 个 CPU tests
通过；OFF server 编译通过，OFF layer reload test 按设计 skip。

## M1a：full-block 提前备份

新增默认 OFF 的 `INSTINCT_PROACTIVE_BACKUP`，要求 host extents ON。
串行 forward/decode 后将新写满的 blocks 同步备份到 32-slot layer-major extent；
partial blocks 保持原 offload fallback。append cursor 由 clone 与 HostImage 共享，
贯穿 offload/reload；每个 slot 只追加一次，不覆写旧 fork 的 host views。
这是 bounded extent 原型，尚非每枝一个完整连续段；batch/speculative 路径仍用
原 offload，async backup 尚未实现。实验使用 host tier，单线程 model owner 约束
沿用既有 BlockManager。

两版失败实现均已舍弃，保留 source snapshots、binaries 与原始数据：

| 版本 | TTFT median 变化 | 32 次 warm wall 变化 | 原因 / 下一步 |
|---|---|---|---|
| 每 state 独立 cursor | +40.83% | +5.37% | clone 每次只写 1 slot 却申请 32 slots |
| clone 共享 cursor | +34.02% | +16.36% | offload/reload 丢失 cursor，pressure 下仍重新分配 |

第三版把 cursor 放进 HostImage，保持相同 24G、GPU 1、pool 78,464 tokens、
4×32K task、32 次 128-token suffix、8-token output。baseline/candidate 都开
host extents 和 layer reload，只有 proactive backup flag 不同。

| 指标 | baseline | candidate | 变化 |
|---|---|---|---|
| TTFT median | 651.507 ms | 621.010 ms | −4.68% |
| 请求 wall median | 728.767 ms | 698.266 ms | −4.19% |
| 32 次 warm wall | 25.857 s | 23.948 s | −7.39% |
| 前 4 次 warm wall | 5.199 s | 3.503 s | −32.63% |
| 后 28 次 warm wall | 20.658 s | 20.445 s | −1.03% |
| 含 load/cold setup elapsed | 163.648 s | 164.075 s | +0.26% |
| max RSS | 31,152,196 KiB | 31,952,816 KiB | +0.764 GiB |

两边均 64 demotions、32 promotions，pool 相同，全部 greedy tokens 一致，
cache_n/prompt_n assertions 通过，guard 无外来 process。
candidate 四次 cold setup 为 34.176 / 34.284 / 34.296 / 34.223 s。
demote_ms 从 9,983.5 降到 4,288.8，promote_ms 从 7,440.9 降到 4,195.9；
提前 backup 不在这些累计区间内，不能把该降幅当纯 D2H/H2D 加速。
收益主要来自首次切换，完整 elapsed 仍略增加；仅一组有效 matched A/B，
TTFT median 的稳定性未独立确认。保留默认 OFF 原型，继续验证 async backup 与
完整每枝 layout，不作为 main promotion 或吞吐提升结论。

最终原始结果：`var/cache-retention/proactive-backup-24g/host-cursor/ab.json`。
前两版在父目录和 `shared-cursor/`，不计入有效候选。
append cursor 与 buffer 合为一个共享对象，extent 大小使用单个常量，失败处理集中
在 backup helper。`/simplify` 最终审查未发现 correctness 问题；保留两处串行入口的
短 compile guards 与 clone 的两个独立 flag guards，直接隔离默认 OFF 的 feature。
保留同步 backup 与
原 offload copy 循环，便于逐机制对照；每步扫描现有 mirrors，尚未优化游标扫描。
PinnedBuffer allocation 失败打印日志后回落原 offload；CUDA copy/sync 错误会标记
state failed，避免重试已经推进的 state。失败 copy 消耗的 slot 不复用，避免
未完成写入覆盖新 view，不是无限增长的泄漏。host budget 使用真实 live_bytes，
仍包含 extent 的未用 slots；active cursor 的当前 extent 不能单靠 trim mirrors
释放，这一开销已计入 RSS。ON 的 byte/real-model tests（含两个 fork 及
offload/reload 后追加）通过，默认 OFF server 编译通过。

## M1b：async full-block backup 的未确认收益

在 M1a 上尝试独立 nonblocking D2H stream，使用 producer event 和 completion event，
HostKvBlock 持有 completion，completion 保留 pinned buffers。offload/reload、
serialization、rewind 与最后一个 device reference 释放前等待 backup；completion
失败则 quarantine block、阻止 model 继续分配。byte test（延迟 stream、buffer
生命周期与逐 byte 对比）和真实模型 fork/offload/reload tests 都通过。

相同 GPU 1、24G cap、pool 78,464 tokens、4×32K、32 次 128-token suffix，
baseline/candidate 均开 M1a 与 M3，只有 async flag 不同：

| 指标 | sync baseline | async candidate | 变化 |
|---|---|---|---|
| TTFT median | 637.580 ms | 614.396 ms | −3.64% |
| 32 次 warm wall | 23.653 s | 23.618 s | −0.15% |
| 含 load/cold setup elapsed | 163.553 s | 164.027 s | +0.29% |
| max RSS | 31,952,800 KiB | 31,955,188 KiB | 基本相同 |

两边均 64 demotions / 32 promotions，greedy tokens 完全一致，cache assertions
通过，guard 未见外来 process。promote_ms 为 4,696.4 → 4,742.4 ms（+0.98%），
不是纯 H2D 指标。`run.log` 最后打印的是 baseline/candidate speedup ratios（约 1.0），
实际 milliseconds 与 elapsed seconds 在 `ab.json`，不要将 ratio 当时间。
仅一组 matched A/B。warm 差只有 35 ms，小于此前
运行波动；median 的改善不足以确认 async 提升，完整 elapsed 也没有改善。
因此舍弃该 runtime 改动，保持 M1a 的同步路径，不把 median 单项当作保留依据。

同一 32K prefix 的最后 16 个 cold chunks 的 timeline：backup stream 512 次 D2H，
共 128MiB，GPU active 4.240 ms，其中与 kernels 重叠 1.301 ms（30.69%）；
百分比按未舍入的 active 4.240137 ms 与 overlap 1.301091 ms 计算。
kernel active 3,497.490 ms。default stream 的 logits D2H 已从上述 backup 统计排除。
这是实际 overlap 的证据，也说明 128-token chunk 下 copy 很小；capture 不含首次
pinned allocation，不能据此推断全部运行的 allocation 行为。未扩大容量/context sweep。

源码、可重放 patch、binaries、原始结果与 timeline 在
`var/cache-retention/async-backup-24g/`，manifest 记录 SHA256。`/simplify` 已修复
producer 依赖、失败时禁止复用，以及 buffer lifetime；剩余 wrapper/guard 抽取未
应用，因为 runtime 候选已舍弃。保留 opt-in `INSTINCT_TEST_BACKUP_PROFILE=1`，
与 `INSTINCT_TEST_RELOAD_PROFILE=1` 同用，仅抓最后 16 个 cold chunks；该模式
是 timeline probe，不作为 output parity test。正常 test 仍验证真实模型一致性。
测量基于 `a1914de` 的 dirty worktree；归档的源码 SHA 与 `ab.json` 的 provenance
逐文件相符。提交的 profile hook 仅多了显式提示与 include，未用于此次性能测量。
外层 `INSTINCT_TEST_RELOAD_PROFILE` gate 控制整个 profile 分支；单独设置
BACKUP_PROFILE 不会进入该分支。保留两个变量以兼容已有 reload capture 入口。

完整 M1 继续验证可增长、按层连续的 host memory：需要先证明相邻 registered
ranges 能被一次 CUDA copy 跨越，再验证真实 host budget 与 branch/fork 生命周期。
preflight 使用 4 个 64KiB virtual slabs，每 slab 前 32KiB 分成两个相邻 16KiB
registrations。逐区 registration 成功，但一次 H2D 跨越两区返回 `invalid argument`。
改用 mapped host pointer 的 CUDA kernel 后，H2D/D2H 逐 byte roundtrip 一致。
这只证明当前 H800/driver 下 kernel 可以跨相邻 registered ranges，尚未测带宽、
compute 竞争或 24G server 性能；不能声称完整 M1 或 M11 已验证。
代码、失败日志与成功结果在 `var/cache-retention/registered-extent/`。

## 复现

在该 worktree 根目录：

```bash
cmake -S . -B var/build-cuda-f16 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DINSTINCT_WITH_CUDA=ON -DINSTINCT_KV_F16=ON -DINSTINCT_WITH_FA3=OFF -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build var/build-cuda-f16 --target probe_cuda_retention instinct-server -j 8
python3 benchmark/harness/test_cache_retention.py
python3 benchmark/harness/cache_retention.py \
  --fixture /home/albert/workspace/instinct-paper-private/freeinference.jsonl \
  --out var/cache-retention/cpu.json
python3 benchmark/harness/cache_retention_fixture.py /tmp/pa-freeinf-pn68v1 \
  --out var/cache-retention/chronological-fixture.jsonl
python3 benchmark/harness/cache_retention.py \
  --fixture var/cache-retention/chronological-fixture.jsonl --orders chronological \
  --out var/cache-retention/chronological.json
cmake -S . -B var/build-cuda-croqtile-f16 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DINSTINCT_WITH_CUDA=ON -DINSTINCT_KV_F16=ON -DINSTINCT_WITH_CROQTILE=ON -DINSTINCT_WITH_FA3=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCROQTILE_ROOT=/home/albert/workspace/croqtile \
  -DCUTLASS_ROOT=/home/albert/workspace/instinct-paper-private/fa3-src/cutlass-57e3cfb
cmake --build var/build-cuda-croqtile-f16 --target probe_cuda_retention instinct-server -j 8
python3 benchmark/harness/cache_retention_gpu.py --gpu auto \
  --build var/build-cuda-croqtile-f16 \
  --model /home/albert/workspace/instinct/var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --out var/cache-retention/reproduced-gpu --reps 3 --max-prefill-tokens 32768
```

24G 单点对照在相同 CroqTile/f16 构建中先用 `INSTINCT_HOST_EXTENTS=OFF` 构建并保存
baseline binary，再用 `ON` 构建 candidate；两者都基于 main `7921176`。
等待 GPU 0 idle 后运行：

```bash
CUDA_VISIBLE_DEVICES=0 python3 -I /home/albert/workspace/instinct-paper/scripts/vram_cap.py \
  --limit-mib 24564 -- python3 benchmark/harness/cache_retention_24g.py --gpu 0 \
  --base var/cache-retention/perf-24g/base-server \
  --candidate var/build-cuda-croqtile-f16/inference/instinct-server \
  --model /home/albert/workspace/instinct/var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --out var/cache-retention/perf-24g
```

## 完整 M1：registered branch extent，结果未确证

在 retained M1a/M3 上实现并测量了完整 branch extent prototype：每枝预留按层排布的
连续 virtual address，按 32 full blocks 增量 `cudaHostRegister`，实际 pinned bytes
纳入 host budget；normal fork 按上一 full block 的 identity 分离 append cursor。
完整 block 的提前 D2H 仍用 DMA，整段 H2D 使用 mapped host copy kernel。
clone、HostImage、legacy 磁盘格式及 partial block 的原有路径保持兼容。
这不是“已经提升”的 runtime：实验完成后移除 candidate，恢复 retained M1a。

先做 registration preflight：相邻两个 16 KiB 区域分别 register 后，一次跨区的
32 KiB H2D `cudaMemcpy` 返回 `invalid argument`；mapped kernel 跨区逐 byte roundtrip
通过。因而不能用一条 DMA 直接取回这种按需 pin 的连续 virtual range。

同一 32K history 的 2 GiB calibration 使用 32 slabs，每 slab 在 512 MiB virtual stride
中实际 pin 64 MiB，分为八个 8 MiB registration。总 reserve 16 GiB，实际 pin 2 GiB，
256 次 registration 的 CPU 时间为 1148.64 ms。九次交错 samples 全 word verification
通过。DMA 每次 256 copies，mapped kernel 每次 32 launches，均为 32 CTAs ×256 threads。

| 方向 | DMA wall median | mapped kernel wall median | kernel 耗时变化 |
|---|---:|---:|---:|
| H2D | 37.7827 ms | 40.0741 ms | +6.06% |
| D2H | 39.2587 ms | 41.3199 ms | +5.25% |

D2H kernel 只用于 calibration；真实 candidate 的 D2H 使用 DMA。
mapped kernel 的作用是支持跨 registration 的连续取回，不是提高裸带宽。
calibration source、binary、原始样本和 manifest 在 `var/cache-retention/registered-extent/`。

真实 server 只复用既有 24G pressure point：四个独立 32K tasks、每轮 128 fresh tokens、
8 output tokens、32 warm requests、chunk=128、concurrency=1。GPU 1 UUID 为
`GPU-cd668bc6-90b2-3a31-b90c-872725655f2d`，cap 为
24,564 MiB；比较使用同一 GPU UUID。正向与 reverse 两轮均满足两边 pool=78,464 tokens、32 promotions、
64 demotions、全部 `cache_n`/`prompt_n` 正确，全部 generated tokens 逐 token 相同。
UUID guard 未发现 foreign process；运行结束释放 cap/server。

只做了两轮 pair，方向相同但幅度不同，不能排除噪声。下表负号表示耗时减少，正号表示增加。

| 指标 | base → candidate，第一轮 | 耗时变化 | base → candidate，reverse | 耗时变化 |
|---|---:|---:|---:|---:|
| TTFT median | 659.645 →614.920 ms | −6.78% | 642.643 →625.528 ms | −2.66% |
| 全部 32 warm wall | 24.503 →23.771 s | −2.99% | 23.469 →23.402 s | −0.28% |
| 首轮四次 wall | 3.592 →3.370 s | −6.19% | 3.154 →3.055 s | −3.15% |
| 后 28 次 wall | 20.911 →20.401 s | −2.44% | 20.314 →20.348 s | +0.16% |
| 四次 cold setup wall | 140.119 →135.945 s | −2.98% | 137.109 →136.210 s | −0.66% |
| 完整 elapsed | 167.774 →162.851 s | −2.93% | 163.713 →162.760 s | −0.58% |
| promotion 累计 | 5.208 →5.003 s | −3.93% | 4.266 →4.831 s | +13.26% |
| demotion 累计 | 5.425 →5.157 s | −4.94% | 4.375 →4.933 s | +12.75% |

peak RSS 第一轮为 31,953,888 /31,956,764 KiB，reverse 为 31,953,284 /31,950,704 KiB，
基本相同。NVML peak device bytes 仍为 null，capacity pressure 由 cap、pool 和 working
set 核实。完整 elapsed 的减少数值上集中在 cold setup；reverse warm 只减少 66 ms，后 28 次
略退化，不能据此确证持续收益。两轮 pair 不是大量独立重复，32 requests 也不是 32 次实验。

这个 workload 的工作集超过 pool，完整 32K history 的 KV 名义大小为 2 GiB；未逐次统计
server promotion 的实际字节数。原有 M3 capture 已显示 97.70% H2D active time 与
compute overlap，原始证据为 `var/cache-retention/layer-reload-24g/profile/analysis.json`
与 `reload.sqlite`。calibration 中 copy 数下降仍可能被较慢的
mapped access 和 SM competition 抵消；不把后者当成已经由 profile 证明的因果。
现有测试覆盖跨 registration byte reload、live byte 回收、real-model 短 fork、clone、
HostImage 和 logits parity；32K server A/B 覆盖 generated-token parity。没有做 full
long-context logits gate 或容量/context sweep。

candidate source/可重放 patch/binaries/raw reports、`/simplify` 的审查与处置均保存于
`var/cache-retention/branch-extents-24g/`。恢复 M1a 后两项 correctness 测试再次通过。

## M4/M5：同点 workload 与 deadline 预检

按既有 78,464-token pool 筛选原始 chronology 中所有 prompt 都能放入 pool 的完整
sessions，不截断 prompt、不重排时间线。剩余 15 sessions /450 requests、unique tree
590,336 tokens。LRU 与 branch 都仅取回 3,264 tokens，LFU 为 23,104，SLRU 为 5,120，
opening priority 为 4,544，session recency 为 3,264。长度筛选改变了分布；这是 workload
适用性预检，不是新的 GPU capacity point，也不能证明真实 personal-agent 的策略提升。

旧 M3 单次 capture 中，第一层 KV ready 为 2.403 ms，qk_norm start 为 2.517 ms；
后续层 ready-to-qk_norm slack 为 26.677–394.763 ms。这些时间已经经过 stream waits，
不能反推出没有 H2D 时的 deadline，更不能把整个 460.923 ms compute 用作第一层预算。
这些数字来自上述 M3 `reload.sqlite`，逐层结果保存于 `var/cache-retention/m4-layer-slack.json`。

聚合结果及后续切片在 `var/cache-retention/m4-m5-eligibility.json`、`m4-layer-slack.json`
和 `m4-m5-next.md`。

## M4：warm resident 的 layer deadline calibration

新增 opt-in `INSTINCT_TEST_RESIDENT_PROFILE=1`，与 `INSTINCT_TEST_RELOAD_PROFILE=1`
一起使用时只圈定 resident forward。普通 CUDA test 的路径不变；所有 opt-in profile
模式的 pool cap 调整为既有 78,464 tokens，便于后续 resident/reload 使用同一 pool。
历史 M3 capture 的 40,960-token pool 和原始结果保留，不与新结果混称同一配置。

GPU 1 在 idle 检查后用同一 24,564 MiB cap，实际 pool=613 blocks /78,464 tokens。
cold 32K setup 不进入 capture。先 save snapshot，在同一 state 上 forward 相同 128-token
suffix，再 restore snapshot，保留已分配的 buffers；同步后只捕获下一次 resident forward。
随后仍执行原有 offload/reload，并逐值检查完整 logits 相同，真实模型 test 通过。

首次未预热的 capture 被拒绝用于在线 deadline：`cudaMallocAsync` 累计 142.272 ms，
GPU timeline 有 63.374 /38.573 ms 两处空隙，`cudaMallocHost` 为 136.574 ms；第一层
KV 首次读取被推迟到 65.147 ms。它包含 first-use allocation，不能当稳态预算。

预热 capture 无 large H2D，kernel span 为 460.823 ms。第一层 qk_norm start 为
1.725 ms，attention 首次 KV read start 为 1.736 ms；第二层 KV read 为 30.697 ms。
结合前述 DMA calibration 的 37.7827 ms /2 GiB /16 KV layers，按 serialized layer
completion 与每层首次 KV read deadline 取最紧约束，得到 deadline-only 尾部额度
24,089 tokens（128-token block 对齐后 24,064）。第一层是约束来源，其余层的估计
额度均覆盖整条 32K history。

这个数字是一次 trace 的模型估计，不是已验证的在线 `x*` 或实际免费搬运量。忽略了
transfer start/queueing、SM/PCIe competition、fill/drain 和 host overhead；也未验证
变化的 fresh-token 数。整次 compute 不能全用于第一层，逐层 deadline 才是下一步
placement 的 calibration 输入。只做同点机制校准，没有增加 GPU capacity/context sweep。

原始 capture、SQLite、manifest、分析脚本和 `/simplify` 处置在
`var/cache-retention/m4-deadline/`；首次 allocation trace 在 `resident-first-use/`，
预热 trace 在 `resident/`。可用以下开关复现 capture，GPU idle/cap/UUID guard 仍需满足：

```bash
INSTINCT_TEST_RELOAD_PROFILE=1 INSTINCT_TEST_RESIDENT_PROFILE=1 \
INSTINCT_TEST_MODEL=<model.gguf> nsys profile --capture-range=cudaProfilerApi \
  --capture-range-end=stop --trace=cuda <test_cuda_layer_reload>
```

## M5：cached KV ownership 与 branch residency boundary

新增 default OFF 的 `INSTINCT_KV_RESIDENCY`（依赖 M1a proactive backup 与 M3 layer reload）。
immutable cached source 的 KV ownership 转交 residency tree，GPU 上仍保留 exact GDN/hidden
anchor；actual live request 持有不可回收的 refs。tree 按 branch LRU 从 leaf 沿未分叉 chain
回收，保留 ancestor-closed resident prefix。clone 只恢复 missing KV，partial block 独立复制；
exact token trie 的 GDN anchor lookup 不变。cached source 不保留 non-owning paged binding。
anchor 删除、mirror rewrite 与 host budget cleanup 同步清理 metadata/cache refs。

真实 Qwen3.8-27B correctness 覆盖 shared fork、枝尾 reclaim、partial source、完整 logits
exact parity、HostImage serialization、cached source 直接 decode、host budget 拒绝/驱逐，
最终 cached=0/free=8。CPU tree/boundary 两项及 frontend/scheduler/harness 七项通过。
两次 `/simplify` 及处置保存在 `var/cache-retention/residency-24g/`。首次未正确阻断 foreign
GPU workload 的测试结果废弃；有效测试与性能运行均使用 conditional idle preflight/UUID Guard。

同一 24,564 MiB cap（实际 free 24,562）、pool=613 blocks/78,464 tokens，4×32K、32次
各追加128fresh、8output tokens。第一轮 baseline→candidate：warm wall 23.959s→22.265s
（−7.07%），TTFT median 655.969ms→613.732ms（−6.44%），full elapsed
164.661s→162.513s（−1.30%）；first4 −7.54%、rest28 −7.00%，RSS peak
31,953,296KiB→30,175,688KiB。generated tokens 两边相同。

candidate 的 resident hits=0、restored=8304blocks、evicted=8748、sources=36，host anchor
promotions=0/demotions=24，baseline promotions=32/demotions=64。uniform four-task chronology
仍使下次要用的枝全部退出，不能将收益归因为 partial-prefix hit。GDN anchor 常驻与 KV
ownership 解耦减少了整条 Session 的 host promotion，但不是取消了 KV H2D。
退出时 PrefillCache 已销毁，cached/nodes=0 是 cleanup 后统计，不能当运行 watermark。

原始 source tar、patch、binaries、manifest、raw JSON/logs 在
`var/cache-retention/residency-24g/`。首轮两个 raw measurement 与 token parity 已完成，汇总
因 candidate promotion time=0 除零失败；harness 已修复为不可计算的 ratio 返回 null，
从原始数据重新汇总，没有重跑 GPU。

reverse candidate→baseline：warm wall 23.548s→22.463s（−4.61%），first4 −13.16%、
rest28 −3.25%；full elapsed 163.953s→162.851s（−0.67%）。TTFT median
618.974ms→619.455ms（+0.08%），median wall −0.015%，RSS peak
31,955,448KiB→30,169,448KiB。generated tokens 一致，residency counters 与首轮完全相同。
因此保留 default OFF prototype：两轮 warm 总时间及 rest28 收益为正，不能宣称 TTFT
median 稳定提升，也不能宣称 partial-prefix hit 收益。下一项独立 M4 尾部 quota 对照 M5。
reverse 运行过程中 M4 source 的准备不影响 immutable M5 binary；reverse provenance
采用 M4 编辑前保存的 M5 snapshot，binary/source manifest 为对应实现的依据。

## M4：calibration-driven 枝尾 quota prototype

M5 之上新增 default OFF `INSTINCT_KV_TAIL_QUOTA`，只用于既有 32K+128fresh、24G point。
每条枝按完整逻辑长度计算尾部 quota=24,064 tokens/188blocks；先回收 quota 内的 tails，
不足再按 branch LRU 退出。已退到 host 的尾部计入已使用额度，不能每次从当前 resident tip
再退一段。live refs 与 ancestor closure 不变；短于 quota 的枝允许全部先回收。
这只是 warm resident deadline calibration 驱动的原型，不是在线估计或已测免费量。

新增 CPU tests 覆盖跨枝 quota 次序、pinned refs、短枝、分两次 reclaim 的额度消耗。
真实模型 1block quota 测试检查另一两枝保留 prefix、live request 完整 logits parity、
cached=0/free=8 cleanup，全部通过。`/simplify` 检查与处置在
`var/cache-retention/m4-prototype/`。

同一 24G cap/pool、4×32K/32×128fresh 对照 M5：GPU resident hits 0→2288、restored
8304→6016 blocks（−27.55%）、evicted 8748→6460，sources=36。CPU 同点机制模型
与这些 hit/restore 计数相符；补上 decode 临时 block 后估算 restore runs 395→252，
H2D copies 12640→8064。CPU copy 估算假设 host extent 顺序和32block边界，**不是实测
copy 数**，暂不支持“fragmentation 导致 copy 增加”的解释。

首轮 baseline→candidate：warm wall 22.718s→23.009s（+1.28%）、first4 +1.77%、
rest28 +1.21%；TTFT median 612.022ms→613.165ms（+0.19%）、full elapsed
162.778s→163.365s（+0.36%）。generated tokens 一致，RSS 相近。prompt time 合计
15.902s→16.050s，host anchor demotion 3797.2ms→3920.1ms，二者约占 warm 增量的
大部分。M5 对照的 host promotions 均为0，M4 没有改变 exact GDN anchor 路径。

负结果说明减少 KV transfer bytes 尚未转化为端到端收益。既有 M3 capture 显示 H2D
与 compute overlap 97.70%，首层 deadline 约1.7ms，而128fresh compute约460.8ms；
因此不能从27.55%的 restore 减量推断同等 latency 收益。该 capture 的 pool 与完整 M4
A/B 不同，不能作为本次逐层 wait 的实测替代。下一步先做同点 reverse，必要时直接测
partial restore 的 per-layer readiness/copy counts；仍不扩大 capacity/context grid。

source、patch、binaries、manifest、CPU/real-model tests、raw A/B 在
`var/cache-retention/m4-prototype/`。

reverse candidate→baseline：warm wall 22.262s→22.341s（+0.35%），first4 −0.67%、
rest28 +0.50%；TTFT median 624.686ms→612.243ms（−1.99%），full elapsed
162.408s→162.615s（+0.13%）。generated tokens 与 residency counters 均一致。
两个方向的 warm wall 均未改善，因此固定 quota runtime 已移除，source/patch/binaries
完整保留；不能把该负结果当作在线 estimator 或整个 M4 设计的否定。
独立 default OFF `INSTINCT_RELOAD_TIMING` diagnostic option 记录实际 copy count、
first/last layer completion，用相同24G点验证上述解释；diagnostic binary 不混入原始 A/B。

独立诊断完成，32records/side 全部 ok；record blocks 合计精确匹配8304/6016，pool
及 generated token parity 通过。**实际** copy 数20576→14176（−31.10%），H2D bytes
69,659,000,832→50,465,865,728（−27.55%）；first layer ready median
2.490896ms→1.809024ms（−27.37%），last layer ready median
39.371617ms→28.486655ms（−27.65%）。实际copy数高于CPU proxy，但candidate确实
减少了copy，不能用“copy增加”解释负结果。rest28 copies19392→13184。

第一层 duration 的改善约0.682ms；128fresh compute仍约460.8ms，且M3已有较高overlap。
这是“transfer改善却未见稳定wall收益”的量级解释，但还未直接测compute-stream wait。
这些timing从copy-stream origin event开始，不含更早的host/launch delay，不能直接与
resident首kernel-origin deadline相减，也不能据此宣称免费额度或在线quota。
profiling event可能扰动latency，因此诊断pair的wall/TTFT不用于promotion判据。

实际诊断source、binaries、manifest、logs、analysis与`/simplify`处置在
`var/cache-retention/m4-diagnostic/`（本机产物，gitignored）；分析脚本已提交在
`benchmark/harness/cache_retention_reload.py`，使用`--out var/cache-retention/m4-diagnostic`
可从这些原始产物重建。
`INSTINCT_RELOAD_TIMING` requires CUDA+layer reload；defaultOFF时constexpr消除origin
event、elapsed查询与打印。真实27B instrumented correctness通过，恢复defaultOFF build
及frontend/scheduler/harness9项通过。只保留诊断hook和负结果报告，M4固定quota runtime
已移除；下一项需实际wait/start-offset后再实现在线estimator。

## M4：实际 dependency wait calibration

`INSTINCT_RELOAD_TIMING` 下新增 full-attention prewait/postwait events 与 copy-origin
offset。prewait 在该层 lazy start() 调用之前录制；较早的 GDN layer 也可能已触发 start，
因此只测 full-attention dependency waits，不包含更早的 CPU enqueue/fill cost。
defaultOFF 的 wait_layer 与 member layout 保持原行为，无新增同步。

仅一次 M5 同24G calibration：4×32K、32×128fresh、pool78464，generated tokens
与保存的非wait-profile M5 reference完全一致。32records 每条覆盖16layers，finite/
nonnegative/causality与sum restored gates通过。first wait median0.007152ms，
total wait median0.038192ms/请求；32请求total wait1.265056ms，对应prompt time
15930.973ms。first copy offset median−3.303648ms，说明copy origin早于第一层prewait。
copy-stream first-ready约2.5ms与实际dependency wait不是同一量：transfer已在GDN/
host enqueue阶段启动，在第一full-attention依赖点前大部分已就绪。

因此当前128fresh workload的KV placement优化实际GPUwait空间很小；这支持把固定
quota作为负结果保存。仍缺更早hostenqueue/fill measurement、uninstrumented layer
deadlines与完整在线估计，不能将0.038ms称作所有transfer overhead，也不能据此给出
免费quota。profiling events自身可能造成us级开销，不用于latency promotion。

analysis一开始直接比较in-memory int setup keys与JSON str keys，误报token mismatch；
完整raw32requests已保存。修复后的analysis从raw验证exact parity和所有gates通过，
没有重新跑GPU。源码、binary、manifest与raw结果在`var/cache-retention/m4-wait/`。
脚本`benchmark/harness/cache_retention_wait.py`支持`--analyze-only`与`--reference`从raw重建；真实模型
instrumented correctness通过。下一步检查hostfill/GDNanchor成本，再推进M7/lifecycle/
scheduling，M4在线估计仍保持OPEN。

## GDN anchor backup：同步 pageable host image

M5 保留 GPU exact GDN anchor，但 entry cap=12 时仍需把旧 anchor 下放到 host。
原路径为每层 window/recurrent 分配 `PinnedBuffer`；仍被旧 anchor 持有的 allocations
不能进入 free pool，fresh pinning 成本可能超过同步 D2H copy 本身。
新增 default OFF `INSTINCT_PAGEABLE_ANCHORS`（requires CUDA），仅同步 GDN
window/recurrent backup 改用 pageable memory。KV extents、hidden 与 async backup
继续使用 pinned memory；reader 与 serialization 格式保持原行为。
runtime 提供 generic pageable allocation，model caller 选择策略，host budget 仍计入
所有 live host allocations。pageable buffers 不进入 pinned pool。

真实 27B 小测试通过 direct pageable reload→decode 的完整 logits exact parity、
async pinned reload parity、persisted image、host budget rejection/eviction 和 residency
cleanup；device buffer 测试覆盖 pageable D2H、move、切回 pinned 与 live byte accounting。
独立 timing 小测试中 GDN bytes=158,859,264：async pinned allocation202.426ms，
sync pageable allocation0.498ms、copy83.693ms。async copy0.450ms 仅为 enqueue 时间，
不能和 sync DMA completion 时间比较；此小测试不作为 server 性能结论。

同一个24G capacity cap（24564MiB，H800 的 compute/bandwidth 保持原硬件）、
pool78464tokens、4×32K tasks、32×128fresh、8output、concurrency1，baseline 为
`2160283` 的 M5。两侧 `INSTINCT_RELOAD_TIMING=OFF`，只改变 pageable anchor flag。
以 `benchmark/harness/cache_retention_24g.py --suffix-tokens 128` 做正反顺序 A/B：

| metric | baseline→candidate | reverse order |
|---|---|---|
| 32warm wall | 22.469→21.208s（−5.61%） | 22.718→21.197s（−6.70%） |
| rest28 wall | 19.651→18.297s（−6.89%） | 19.835→18.349s（−7.49%） |
| first4 wall | +3.31% | −1.25% |
| TTFT median | 628.694→580.961ms（−7.59%） | 626.430→585.344ms（−6.56%） |
| full elapsed | 162.807→161.792s（−0.62%） | 163.068→161.325s（−1.07%） |
| GDN anchor demotion | 3409.3→2153.9ms（−36.82%） | 2979.5→2236.3ms（−24.94%） |
| max RSS | 28.776→27.824GiB | 28.774→27.820GiB |

两轮 generated tokens 全部一致；四侧 restored8304、evicted8748、sources36、
resident hits0、host demotions24/promotions0 完全一致，排除 KV placement 计数改变。
首轮 warm 减少1.261s、demotion 减少1.255s，支持 anchor backup 是主要收益来源。
reverse prompt time 也减少0.753s，因此不能将两轮全部收益归因 pinning。
RSS 节省包含 GDN allocations 不再按 pinned pool quantum 向上取整，不能当作 KV
capacity 增大或 partial-prefix hit 收益。first4 未稳定改善，不宣称首次切换加速。

保留 default OFF prototype，不扩 capacity/context sweep。GPU preflight 与 Guard 按
UUID 监测，未发现 foreign process；其它 GPU 的工作保持运行。`/simplify` 无 correctness
finding，重复 reload test 已合并；diagnostic 的两个计时 call sites、compile-time 实验
flag 与 pageable 不进 pool 是有意保留的单机制边界。
source、patch、binaries、manifest、correctness logs、raw 正反 A/B 与 analysis 在
`var/cache-retention/pageable-anchors/`。下一项优先 M10：用真实 paged KV capacity
约束 admission，并在暂时放不下时排队；M4 在线 quota 与其它规划仍保持 OPEN。

## M10：真实 paged KV capacity admission 与等待

新增 default OFF `INSTINCT_KV_ADMISSION`，只改变 interleaved server 的 paged 请求路径。
（2026-12-30 起 CUDA 构建默认 ON，见 [docs/design/29](../docs/design/29-serving-build-defaults.md)。）
原 scheduler BlockManager 仍是 `context × max_concurrency` 的 bookkeeping pool；
新增 executor gate 按 model 的真实 block geometry 与 pool capacity 检查 live claims。
每个请求保守预留 `min(context, prompt + max_new_tokens)` 的完整 KV，再加1个 COW
headroom block。group samples 逐个运行，因此仍是一份 request claim；尚未测 n>1。
inactive cache 可由 M5 residency reclaim 与现有 cache callback 释放，不计入 live claims；
本轮仅验证 M5+host tier 的配置，不宣称其它 cache modes 已有同等保证。

暂时不足时保留一个 capacity waiter，停止从 TaskQueue pop 后续请求，继续驱动 live
请求；释放容量后先恢复 waiter，再处理其它 ready tasks。原有 ActiveCount 继续持有
该请求，queue_ns 在恢复时更新一次。deadline/peer abandonment 不创建 model state；
单请求超过 pool 时直接503，避免无限等待。非paged model 为 no-op，OFF 时不编译
新增 ledger/waiter/cancellation 逻辑。不是 scheduler 与 device BlockManager 的合并。

一个24G capacity point：24564MiB cap、H800 compute/bandwidth、相同 model/config，
4×32K cold tasks，三条32K+128请求先串行得到 golden，再同时 exact-repeat，8output，
max_concurrency=3。concurrency state reserve 使 pool 从原 con1 的78464变为
**73728tokens/576blocks**；两侧均为这个pool，未做 capacity/context sweep。
三份完整独立请求需要777blocks（含 COW），两份518blocks可容纳。
baseline 为 `08e705c`，pageable GDN backup ON、KV admission OFF；candidate 只打开
KV admission，timing instrumentation 两侧均 OFF。

| 同点结果 | baseline | candidate |
|---|---|---|
| 三请求 HTTP status | 200 / 503 / 200 | 200 / 200 / 200 |
| wave wall（raw） | 656.261ms | 284.032ms |
| 三请求 queue_ms | 0.021 / failed / 3.547 | 1.003 / 146.980 / 0.028 |
| capacity waits | 未实现 | 3（wave/deadline/disconnect） |

baseline 失败原因为 `clone_state failed`；两侧成功请求均与串行 golden 完全一致，
两侧 serial reference 也相同。candidate 第三条等待约147ms后成功，避免失败的 clone
路径占用 executor。**baseline 只完成两条请求，不能将 raw wave wall 的比例称作公平的
all-request latency speedup。**本轮证实 capacity failure 消除；公平 throughput、shared
prefix 与更多实际 workload 仍需验证，不将 synthetic burst 作为 Owner workload。

同一 candidate server 上 correctness probes：两条128output live 请求占住容量时，
第三条150ms deadline 返回 cancelled，wall158.500ms、tokens空、queue_ms/prompt_n/
decode_steps均0；两条 live 请求完整结束。断连 probe 确认第三条已进入 active waiter
再关闭连接，queue_abandoned+1、completed+2、active回0。单请求长于pool128tokens，
1.808ms返回503 `request exceeds paged KV capacity`，未进入 prefill。
最终 requests17=completed14+failed1（oversized）+cancelled1+queue_abandoned1，
queue_depth/active均0。GPU Guard 无 foreign contamination；main 未改。

两次早期 harness 失败不计证据：首次把 form body 当JSON，未发送模型请求；第二次
未按 `text/plain` 保存503 error response，baseline raw不完整。修正 body/status
处理、按实际pool构造oversized gate、逐阶段保存raw后，以上完整pair所有gates通过。
source/patch/binaries/manifests/完整pair与早期失败logs保留在
`var/cache-retention/m10-queue/`；脚本为 `benchmark/harness/cache_retention_queue.py`。
CPU scheduler/frontend9项、retention harness10项通过。`/simplify` 的 cache occupancy/
serial samples疑问已核对并记录，geometry helpers已合并，gate缺陷已修复。

保留 default OFF prototype。完整请求预留会对 shared-prefix 请求过度计费；live refs
与 inactive cache 的更精确 capacity bridge、n>1、pending_dedup/FIFO组合与公平性能
对照仍为 OPEN，不把此次验证视作完整 M10 或所有 serving modes 的结束。

## M7：exact cached clone 刷新 block recency

M5 只在 cache store/observe 更新 residency timestamp。exact cache hit 不重新
store，反复 clone 的热枝因此可能一直保留旧 timestamp。新增 default OFF
`INSTINCT_KV_TOUCH`，在 cached source clone 成功后刷新整条已知 full-block path。
模型先核对 HostImage 与 weak HostKvBlock identity，tree 再验证 parent chain；
invalid path 不更新 timestamp。不改 live refs、physical ownership，也不将刚恢复的
slot 发布给 residency tree，避免改变 async readiness 规则。

这是标准 recency 语义修复，不能作为新 retention policy 超过正确 LRU 的证据。
持续新增 token 的 PA branch 本来就会 store/observe，收益未必相同；完整 M7 的
`p_b` 估计与主干固定仍为 OPEN。

一个24G capacity point，H800 compute/bandwidth、pool78464tokens、4×32K tasks、
8output、concurrency1。32warm requests 中偶数16次 exact-repeat task3（0fresh），
奇数16次在 task0–2 轮转（128fresh）。这是 synthetic hotspot/churn workload；
logical working set133120tokens、max prompt33536，不增加 capacity/context sweep。
baseline/candidate 使用同一份 source，仅 TOUCH OFF/ON；M10 admission、pageable
GDN backup两侧 ON，reload timing两侧 OFF。原 clean `8708c45` binary仅保存，未作为
隔离 A/B baseline。source/patch/binaries/manifests/raw/analysis保留在
`var/cache-retention/m7-touch/`。

| metric | baseline→candidate | reverse order |
|---|---|---|
| 32warm wall | 12.754→12.089s（−5.21%） | 12.427→11.794s（−5.09%） |
| hot16 wall | 2.047→1.779s（−13.09%） | 2.034→1.516s（−25.46%） |
| churn16 wall | 10.707→10.310s（−3.71%） | 10.393→10.278s（−1.11%） |
| rest28 wall | −6.38% | −4.63% |
| first4 wall | +2.96% | −7.95% |
| mixed TTFT median | 276.617→315.326ms（+13.99%） | 272.903→253.893ms（−6.97%） |
| mixed wall median | +10.96% | −5.37% |
| full elapsed | −1.13% | −0.23% |

两轮 generated tokens 与每请求 cache_n/prompt_n 均一致；resident hits610→4096、
restored7617→4131（−45.77%）、evicted4559/sources20不变，demotions8/promotions0。
cached0/nodes0是在 server shutdown 清空 cache 后打印的最终 gauge，不能当作请求
期间的 residency occupancy。首轮 demote_ms875.6→652.5，reverse652.0→653.4；
不能将全部 wall 收益归因 anchor backup。两类请求总 wall 都改善，但 mixed median
对两个分布中间值敏感，TTFT/median与 first4 未稳定改善。保留 default OFF prototype。

验证 logs 均在上述 artifact 目录：`cpu-tests.log`（scheduler/frontend9项）、
`harness-tests.log`（`python3 -m unittest discover -s benchmark/harness -p
'test_cache_retention.py'`，10项）、`cpu-final.log`（`ctest --test-dir
var/build-cuda-croqtile-f16 -R 'scheduler.(residency_tree|boundary)|frontend.(prefill_cache|interleave)'
--output-on-failure`，4项）。`gpu-identity-final.log` 为 UUID Guard 直接运行
`test_cuda_residency`，real27B shared fork、reclaim、partial block、full logits exact
parity、serialization、host budget 与 cleanup通过。
`simplify-precommit.txt` 与 `simplify-final-documented.txt` 保存 `/simplify` 输出，
disposition见 `simplify-disposition.md`；最后 review 的缺少结果/日志问题已补充。
不同 observe/touch 前提保持显式，先校验再更新保证 invalid path 不产生部分
recency mutation，vector/hash开销包含在实测中。

## M8：首次 prefill 提前保存 shared-prefix anchor

main 已有 `prefix_checkpoint_tokens` 与 `prefix_checkpoint_parity.py`；本轮复用
现有功能，只扩展24G pressure harness和实际 block sharing correctness检查，
没有新增 runtime policy。两侧为同一个 `9e5389f` server binary，checkpoint0/16384，
`shared_prefix_snapshot`默认 ON，M7/M10/pageable ON、reload timing OFF。

同一24G capacity cap、pool78464tokens、concurrency1、4×32K tasks、32×128fresh、
8output；四条 task 共享16K tokens、各有16K private tail。这是 synthetic shared-trunk
workload。初始 logical unique81920tokens（131072−3×16384）、最终86016tokens；这些是 token identity
计数，不是实测 physical KV occupancy。未做 capacity/context sweep。

baseline 第二条 request 才同步 prefill common16K，形成新的 boundary snapshot。
candidate 第一条 prefill 经过16K时保存 exact-length GDN anchor，第一枝继续，后续
siblings从这个 anchor clone。两侧第二到第四条 setup 都报告 cache_n16384、
prompt_n16384；baseline同步补建 snapshot在这些 prompt计数之外，必须比较完整
setup wall与 full elapsed。不能仅根据 cache_n 宣称省掉重算。

real27B小型 correctness test直接检查：checkpoint clone与第一枝相同 block ID，
第一枝继续增长并cache后共享同一 HostKvBlock，后续fork也共享该ID/HostKvBlock；
continued branch的full logits与独立完整prefill一致。UUID Guard直接运行，通过。
frontend checkpoint与scheduler相关4项、retention harness10项通过；logs分别为
`var/cache-retention/m8-checkpoint/gpu-identity.log`、`cpu-tests.log`、
`harness-tests.log`。A/B逐侧检查setup/warm cache_n/prompt_n、8output、generated
tokens与request shape一致、restore/eviction pressure、36请求全部完成。

| metric | baseline→candidate | reverse order |
|---|---|---|
| cold setup wall | 115.318→104.251s（−9.60%） | 115.261→104.344s（−9.47%） |
| second task wall | 34.299→23.396s（−31.79%） | 34.254→23.319s（−31.92%） |
| full elapsed | 139.382→128.541s（−7.78%） | 139.548→128.537s（−7.89%） |
| 32warm wall | 20.936→21.177s（+1.15%） | 21.173→21.065s（−0.51%） |
| rest28 wall | +0.24% | +0.32% |
| first4 wall | +6.90% | −5.59% |
| median TTFT | −0.08% | −0.41% |

四侧全部generated tokens一致。两轮hits4172→7296、restored4516→1392（−69.18%）、
evicted4704→1452、sources37一致。restore下降支持 early anchor减少重复 physical
prefix存储/恢复；不能仅根据 token identity宣称分配量。full elapsed收益集中在第二条
setup request，不能当作warm throughput收益。首轮warm prompt_ms增加289ms，
demote_ms减少52ms；reverse rest28仍略慢。因此新增128tokens的计算覆盖transfer
可能限制端到端收益，不宣称稳定warm加速，也不将剩余差异全归因H2D。
保留实验支持与correctness检查，现有periodic checkpoint默认0保持不变。

source/patch、同一测量binary、SHA manifest、raw与analysis均保存于
`var/cache-retention/m8-checkpoint/`；`server-build.json`确认server由clean `9e5389f`
构建，dirty measurement provenance记录的是harness/test/docs，不能当作server
runtime diff。`CMakeCache.txt`与manifest记录flags、model path/SHA；`run.py`和
`launch.log`记录直接Guard运行及UUID成功结果，保存的`identity-test`是实际测试binary。
`/simplify` 输出和disposition也在该目录。测量结束后只处理keyword arguments、
命名lambda改def、复用working_set sum这三处可读性nits；保存的source.patch/archive
是原测量版本，输入/config/测量逻辑不变。
完整 M8 的未知分叉边界如何预测、anchor成本与entry budget仍为 OPEN，不能据此
将每16K periodic checkpoint作为所有PA workload的默认规则。

## M9：pending dedup 的实际24G pressure验证

main已有 `mechanism_checks.py` 的小型dedup correctness case。本轮复用既有
`pending_dedup`，没有新增 online cost estimator；将同点实验提取为
`benchmark/harness/cache_retention_dedup.py`。两侧是同一个clean `6319a49`
server binary，仅pending_dedup OFF/ON，M7/M10/pageable ON、timing OFF。

一个24G cap、pool73728tokens/576blocks、max_concurrency3，实际pair concurrency2。
先建立四条shared16K+private16K的32K tasks，两侧early16K checkpoint ON；再exact
repeat第一条，确认restore/eviction压力。新pair从已有16K anchor开始，共享新增8K，
再各带private8K，均32K prompt、8output。第二条在第一条active后送入，记录实际
stagger16–18ms；随后exact repeat pair确认cache完整。每侧9请求全部成功。
没有capacity/context sweep；两条完整claim能放下，capacity_waits必须0。

| metric | OFF→ON | reverse order |
|---|---|---|
| pair wall | 46.696→36.711s（−21.38%） | 46.704→36.602s（−21.63%） |
| pair fresh prefill tokens | 32768→24576（−25%） | 相同 |
| first request cache_n | 16384→16384 | 相同 |
| second request cache_n | 16384→24576 | 相同 |
| second request prompt_ms | 23276.791→13294.806ms | 23285.090→13171.726ms |
| dedup_waits | 0→1 | 相同 |
| capacity_waits | 0→0 | 相同 |
| restored blocks | 65→65 | 相同 |
| evicted blocks | 322→258 | 相同 |

两侧pair generated tokens完全一致，并与之后exact repeats一致。ON按需保存24K
GDN anchor，第二条从它分叉，减少8192重复prefill tokens。resident hits1343→1407、
sources7→8，新增source为checkpoint；不能把eviction下降单独当作retention policy
收益。pair wall包含按需checkpoint的clone/backup和整个interleaved执行。
现有queue_ms只记录初始pop等待，未包含完整dedup等待；ON第二条报告250.891/
289.232ms，不能据此推断只等待约0.25s，也不能用它校准online cost。

两轮各只有一个pair，reverse支持此synthetic workload的收益方向与量级，不代表
Owner的并发分布或所有共享长度。既有单stream driver重复prefill会占用同一模型，
等待省计算在此成立；短shared suffix、checkpoint成本、其它并发和mixed batching下
是否值得等仍为OPEN。pending_dedup默认false不变，不宣称完整M9已实现。

raw/partial、model/server config、same-binary SHA、clean build info、probe source
hashes、GPU UUID/PID snapshot与review在 `var/cache-retention/m9-dedup/`。
foreign replay在另一个UUID；Guard仅在本GPU污染时终止自己的server。
原测量脚本`measure.py/run.py`保留；提交的harness将paths/order参数化，测量逻辑
不变、gates增强。相关frontend/scheduler checks、retention harness checks与CLI检查
通过，`/simplify`结果/disposition保留在同目录。测量结束后补强setup prompt_n、pressure repeat
prompt_n、final active/queue_depth与same-binary gates；原两轮raw均满足这些检查。
新的CLI wrapper仅做help/compile与原raw fixtures的正反参数路由/JSON输出检查，
未用它重新跑GPU；GPU证据来自保存的原始measure.py/run.py。外部cap script实测
导出`VRAM_CAP_MIB=24564`，不由harness自行伪造这个环境变量。

复现时先用 `cache_retention_gpu.wait_idle` 等待5s idle window，再snapshot确认UUID
未变且util/pids为空，将返回值设置为 `RETENTION_GPU_UUID/RETENTION_GPU_INDEX`；
harness在cap内运行，Guard允许cap parent PID。此workspace的复现命令：

```bash
CUDA_VISIBLE_DEVICES="$RETENTION_GPU_UUID" python3 -I /home/albert/workspace/instinct-paper/scripts/vram_cap.py \
  --limit-mib 24564 -- python3 benchmark/harness/cache_retention_dedup.py \
  --server var/cache-retention/m9-dedup/server \
  --model /home/albert/workspace/instinct/var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --gpu "$RETENTION_GPU_INDEX" --out var/cache-retention/m9-dedup/reproduction
```

reverse使用独立out目录并追加 `--candidate-first`。cap只模拟capacity，保持H800
compute/bandwidth；原测量的自动idle preflight、UUID绑定和exec cap在保存的run.py中。


## M10：exact cached admission 按物理共享扣减预留

新增 default OFF `INSTINCT_KV_ADMISSION_SHARED`，依赖既有 M5 residency 和 M10
admission。每次 admission 从当前 live session 的 physical block IDs 重建 claims；
重复持有的已分配 immutable full blocks 只计一次。exact、unparked、logits-valid
cache source 可获得与 live blocks 相交的 credit；parked、fresh suffix、missing
metadata 均保持保守预留。不按 token 相等推断物理共享，不改变 residency、refcount、
clone 或 reload readiness。未来未分配 KV 和 COW headroom 继续完整预留。

同一个24G capacity point：H800、cap24564MiB、pool73728tokens、4×32K setup、
shared16K+private16K、128fresh suffix、三条同时请求、每条8output。两侧旧 admission、
residency、touch、pageable anchors ON，early16K checkpoint ON，仅新 shared credit
OFF/ON。普通 wave 主指标后另做 seeded temperature0.01 的 n2 group control。
这是 synthetic shared-prefix workload，cap 模拟容量，保留 H800 compute/bandwidth。
四条cache task的unique full-block工作集为82304tokens，超过73728tokens池；三条
live prompt的unique KV为65920tokens，含未来decode/COW预留为66688tokens，能放下。
旧logical预留为99456tokens，因此会不必要地将第三条排队。

| 首轮/反向 metric | OFF→ON | reverse order |
|---|---|---|
| ordinary8-token wave wall | 233.120→155.714ms（−33.20%） | 227.339→252.131ms（+10.90%） |
| n2 group control wall | 698.367→417.100ms（−40.27%） | 572.054→417.412ms（−27.03%） |
| capacity waits（含两种wave） | 2→0 | 2→0 |
| restored blocks | 198→198 | 198→198 |
| resident hits / sources | 3267/8→3267/8 | 相同 |
| evicted blocks | 267→268 | 相同 |

每侧16条全部成功，普通与group tokens均匹配各自serial reference，也跨binary
一致。消除排队并未减少 restore。ordinary短wave单次收益不稳定：反向candidate首条
clone的prompt_ms95.288ms，另外两条queue_ms95.195/98.430ms；decode predicted_ms
约131ms，与首轮132ms接近。不能只引用首轮−33.20%。n2两轮方向一致，但只是固定
sample lifecycle control，不能宣称独立采样分布或普遍throughput收益。

另尝试同一显存/输入点、128output、5wave。在baseline第3wave触发serial/concurrent
生成tokens不一致，前两wave一致；candidate尚未测到。该次不计性能证据，尚未定位
是否为batch数值差异或state问题。旧harness在失败gate前未保存第3wave，错误和前两
wave保留；后续已改为先存raw再检查，保留严格parity，不放宽gate。

随后在同一显存/输入点恢复8output，各侧重复10次ordinary wave，再做一次n2
control；全部样本保留，未过滤首轮或outlier。每侧43条全部完成，failed/active/queue_depth
均0，普通/serial/group与cross-binary tokens一致。只增加重复次数，不增加capacity或
context点。反向candidate有一次234ms的clone相关outlier，保留在mean与分布中。

| 10-wave metric | OFF→ON | reverse order |
|---|---|---|
| ordinary median | 224.258→150.985ms（-32.67%） | 223.854→150.122ms（-32.94%） |
| ordinary mean | 227.157→152.967ms（-32.66%） | 237.601→160.070ms（-32.63%） |
| group control | 560.154→415.275ms（-25.86%） | 564.406→416.315ms（-26.24%） |
| capacity waits（10ordinary+group） | 11→0 | 11→0 |

保留default OFF prototype；收益仅针对这个exact/unparked/shared物理工作集。parked
source、fresh suffix、其它cache模式、pending_dedup组合、FIFO公平性及更长decode的
correctness仍待验证。两轮raw、冻结binaries/source、重复harness hash、analysis与reviews
均在`var/cache-retention/m10-shared/`。最终harness补强了cross-binary group gate和
失败raw保存；首轮重复运行用冻结旧wrapper，补强后对原raw检查均通过，反向运行使用
最终wrapper。重复样本不是独立Owner请求分布，不作置信区间或通用性能宣称。

C++ correctness：CPU claims/residency/boundary/frontend5项和既有harness10项通过；
Guard real27B覆盖共享checkpoint、physical metadata、evicted tail不计credit、完整
logits exact parity。`/simplify`两轮review及harness review/disposition保留在
`var/cache-retention/m10-shared/`；初始C++source/binaries/manifests/source.patch均冻结，
build-info为dirty `1e8f8da`，按same-source compile flag隔离，不宣称clean standard gate。



## M12：共享前缀 attention 的两版负结果

先在与 M10 相同的 `batch=3`、32896 context、shared16K、block128、f16、
heads24/kv_heads4/head_dim256、split128 上做 standalone operator preflight。
shape 从同一27B GGUF metadata读取；只分配一层KV，包含query/partials/combine，
不含weights、host reload、GDN、scheduler或HTTP，因此不是24G server性能证据。
每次10warmup后50calls，各序列输出与既有serial split attention逐float exact一致。

baseline wall0.329750ms/call；独立nsys显示split315.133µs（97.4%）、combine8.341µs。
原路径已按GQA3heads复用KV，原型保留它，并按每个split覆盖的实际physical block IDs
判断三条是否共享；跨入private block的split继续用原kernel。partials与combine/gate/q8
布局不变，其它shape保持旧路径。

| standalone prototype | wall ms/call | 相对baseline |
|---|---:|---:|
| 原路径 | 0.329750 | — |
| 一个warp持有3条×3heads query | 0.544479 | +65.12% |
| CTA共享8-key tile，3warp各算1条×3heads | 0.460965 | +39.79% |

首版218registers/thread、无spill；ncu replay测得theoretical active6warps/SM、
achieved occupancy6.90%、DRAM throughput8.67%，说明不是纯粹HBM吞吐受限。
ncu的重放计时不计入性能表。独立nsys首版private241.423µs、shared256.514µs；
这些kernel duration含programmatic dependency等待，不能无条件相加作wall。

第二版80registers/thread、无spill，独立nsys shared183.308µs、private247.726µs、
combine7.591µs；比首版快，但仍退化。为了核对共享比例是否合适，只将同一32896
context的shared长度调整至32768（private128），不做capacity/context sweep：
正序0.329032→0.459230ms（+39.57%），反序0.328321→0.460238ms（+40.18%），
两轮50calls和serial exact parity通过。这仍是operator workload诊断，不是新的24G
server点，也不代表Owner的共享长度分布。

两版runtime与CMake flag均撤回，不做端到端promotion或宣称M12已完成。源码/patch、
静态链接probe、compile logs、nsys/ncu与manifest保留在
`var/cache-retention/m12-shared/`。这否定的是两个具体派活/共享tile原型；host任务表、
更合理的split/CTA粒度及其它共享kernel仍为OPEN，E5的Owner topology仍缺有效输入。



## M9：在 checkpoint 之前取消 dedup waiter

发现`pending_dedup`的waiting列表只在source到达checkpoint/end后被释放；等待期间
不检查deadline/disconnect。新增default OFF `INSTINCT_DEDUP_CANCEL`，依赖CUDA与既有
KV admission，并且只在paged pool有效时生效。executor每轮轮询waiting；取消后移出
held task、撤回其initial queue charge，复用既有admission的cancelled/abandoned响应。
不驱动取消请求的model state，不取消source或它已请求的checkpoint。完整dedup queue_ms
和online值得等的判断仍未实现。

同一24G点、H800、pool73728tokens、4×32K setup（shared16K+private16K）、128chunk、
early16K anchor；两侧pending_dedup、M5、M10/shared、touch/pageable ON，仅新flag
OFF/ON。两条新32K请求共享16K cached+8K in-flight prefix、各8K private tail、8output；
第二条带1s deadline。source继续运行，之后对source与waiter做serial repeat。不是新的
capacity/context点，也不是普通吞吐promotion。

| metric | OFF→ON |
|---|---|
| cancelled response wall | 10071.731→1044.136ms（−89.63%） |
| source wall | 23379.393→23485.171ms（+0.45%） |
| completed / cancelled / failed | 8/1/0→8/1/0 |
| dedup waits / capacity waits | 1/0→1/0 |
| deadline响应时active | 1→1 |

两侧取消请求无tokens、queue_ms0；source成功生成8tokens且与exact serial repeat一致，
source/source repeat/waiter repeat均cross-binary一致。waiter之后从24K checkpoint
计算8K tail成功；final active/queue_depth0。候选在deadline后约44ms响应，响应时source
仍live。source wall仅单次+0.45%，不能宣称普通吞吐改善或已通过standard regression gate。
这是一个有效配对，不做分布/置信区间或所有负载的deadline上界宣称；取消粒度仍受
source clone与单个model chunk约束。disconnect与大量waiters的扫描开销尚未测。

build、CPU5项、既有harness10项及原始measurement/manifest/logs保留在
`var/cache-retention/m9-cancel/`。原始GPU测量使用冻结measure.py；提交的
`benchmark/harness/cache_retention_cancel.py`仅把paths/order参数化，并做help、compile
和原raw的正反CLI路由/JSON检查（mock cap，无GPU），不把wrapper检查当作第二个GPU
配对。C++取消loop的manual simplification review与harness增量review保留；当前工具
无callable slash-command接口，人工fallback未冒称调用了`/simplify`。



## M10：fresh-prefix physical sharing 的 admission

新增 default OFF `INSTINCT_KV_ADMISSION_PREFIX`，依赖 `INSTINCT_KV_ADMISSION_SHARED`。
在 admission 前只读取 `find()` 将实际采用的最长 stored prefix 的 physical block IDs；
对 approximate mode、parked source、exact stale logits，以及将由更深 shared snapshot
替换的 source 保持保守。较短 prefix 的 stale logits 不影响 fresh tokens 的计算。
只 credit source 的完整 blocks，partial tail/COW 和未来分配仍完整预留；不 promote、
刷新 LRU、clone 或改 refcounts。PREFIX OFF 保留既有 exact metadata 路径。

沿用一个24G pressure点：H800 GPU1、cap24564MiB、pool576blocks/73728tokens、
block128、reserve3584MiB；四条32K task共享16K、各private16K。三条并发请求，
每条8output，连续五次各append128fresh。prompt长度32896..33408来自自然append，
不做capacity/context sweep。两侧residency、touch、pageable和SHARED admission ON，
仅PREFIX OFF/ON；pending_dedup OFF。cache entries两侧均32，容纳append历史，
此前exact实验为12；不是entry-count sweep。serial reference在每个measured wave
之后运行，避免提前把fresh prompt变成exact cache hit。

| 五-wave metric | OFF→ON | reverse order |
|---|---|---|
| mean makespan | 1738.321→1655.821ms（−4.75%） | 1756.011→1679.282ms（−4.37%） |
| median makespan | 1653.505→1579.147ms（−4.50%） | 1660.659→1583.528ms（−4.64%） |
| mean request wall | 1331.765→1647.683ms（+23.72%） | 1350.025→1669.789ms（+23.69%） |
| median request wall | 1130.689→1574.063ms（+39.21%） | 1205.467→1574.616ms（+30.62%） |
| mean predicted_ms | 104.694→136.776ms（+30.64%） | 121.189→157.184ms（+29.70%） |
| capacity waits | 5→0 | 5→0 |

所有wave含首轮与outlier均保留。正序wall OFF为2039.564/1648.574/1644.117/
1653.505/1705.844ms，ON为1966.302/1585.929/1569.270/1579.147/1578.456ms；
反序OFF为2046.868/1639.023/1776.072/1660.659/1657.436ms，ON为1972.618/
1565.173/1566.917/1708.174/1583.528ms。较早完成的请求原本可先decode；candidate
接纳三条后仍逐条prefill，再共同decode，导致这些请求延迟增加。mean prompt_ms
约−0.91%/−0.38%，没有prefill compute加速证据。响应timings的queue_ms不包含
executor内等待其它prefill的时间，不能由queue下降推断TTFT改善；未测streamed TTFT。

每轮每侧34completed、0failed/cancelled/active/queue_depth。每条measured请求的
cache_n=32768+iteration×128、prompt_n=128；post-wave reference全prompt cache hit、
prompt_n0、tokens逐条一致，cross-binary tokens也一致。保留为default OFF的吞吐
prototype：相同工作量的makespan方向稳定，但平均请求延迟明显退化，不能作为
通用latency优化或standard suite promotion。parked source、其它cache modes、FIFO
公平性和更长decode correctness仍OPEN；沿用此前128output parity failure的限制。

CPU claims/residency/boundary/frontend共5项通过。原始measurement、两轮raw、
source.patch、冻结binary与manifests、全部样本analysis在`var/cache-retention/m10-prefix/`。
测量binary来自dirty eee5a2c的同一source，仅PREFIX flag不同；不声称clean standard gate。
commit前已人工检查working diff的简化与安全前提，记录在simplify-review.md；当前工具
没有callable `/simplify`接口，此为manual fallback，未冒称执行slash command。



## M13：mixed-forward 的 projection preflight

当前 `run_batch` 先逐条 `feed_prefill`，再调用一次 `decode_batch`；后者每state
只追加一个token。M13需将rowwise projection/MLP合并，同时为attention的causal
position和GDN conv/recurrent保留sequence边界。把同一prefill state重复放入
现有decode_batch会改变递推语义，不采用。

先检查一个代表性的GDN wqkv projection：Q4_0、10240×5120，126条prefill rows
和两条decode rows，总预算128。比较分开的126+2两次production `linear` dispatch
与合并128的一次dispatch，工作量相同。fixture构造weights/activation，不是实际
hidden state；只包含一层的一个projection，不含KV、attention、GDN recurrence、
其它weights或HTTP。仍使用同一idle H800 GPU1和24564MiBcap，不增加server
capacity/context点。每order每路径10warmup+50calls。

| projection-only metric | 正序 | 反序 |
|---|---|---|
| production dispatch OFF→merged | 0.099757→0.059064ms（−40.79%） | 0.099120→0.059037ms（−40.44%） |
| uniform WGMMA OFF→merged | 0.124989→0.058335ms（−53.33%） | 0.130636→0.058305ms（−55.37%） |

production对照126rows用WGMMA、2rows用dp4a，合并全部用WGMMA；prefill rows
逐值exact一致，decode两行的20480个values全部不同，最大absolute difference
0.0113029。两侧统一强制WGMMA后所有128rows逐值exact一致，且合并收益仍在，
说明row fusion本身没有引入差异，原差异来自dispatch选择。uniform仅为诊断，
没有修改production plan或放宽correctness gate。invocation counters确认production
对照每rep各一次default/arm，合并一次arm；uniform对照两次arm，合并一次arm。

这是继续实现mixed-forward的operator证据，不能推算server整体收益或称M13完成。
完整prototype必须验证source/clone、paged full-chunk/COW、GDN continuation、失败
state处理与serial logits/tokens，尤其是decoderows切换arm对最终tokens的影响。
原16token dp4a tile负结果不等同这一机制。源码、冻结首版probe/runner、两轮每版
raw、cap/UUID manifests和analysis在`var/cache-retention/m13-mixed/`；没有M13
runtime改动。当前profile范围排除模型加载与其它层，不能断言完整forward的bottleneck。



### M13 runtime：两版 prototype 均未通过 promotion

实现了default OFF `INSTINCT_MIXED_FORWARD`：将各sequence的token rows按offset
拼接，合并projection/MLP；paged attention的causal position、KV append和GDN
conv/recurrent仍各自执行。验证unique state、context、token ranges和完整chunk的
paged coverage，保留COW、layer reload与失败state语义，最后只取各sequence末行
logits。driver每步选一条prefill和若干decode，用128−decode_count截prefill，并复用
既有checkpoint/prompt completion hooks。没有改CUDA kernel或依赖。

先做同一27B、24G cap、pool73728的backend probe：三条32K sources共享16K、各
private16K；相同工作量126fresh+两个decode rows，三次交错order。对照492.584/
488.920/488.727ms，mixed472.593/471.263/469.757ms。各sequence的initial argmax及
之后7次decode tokens均一致，state lengths正确；logits最大absolute difference
0.0970383，不是exact logits或普遍数值正确性证明。首个max_sequences8配置只得到
61568-token pool，在pool检查处停止，未执行workload；改成与server一致的3后才
运行，失败raw保留，未把它计为第二个capacity点。

server沿用一个24G pressure点：cap24564MiB、576blocks/73728tokens、reserve3584MiB、
block128、4×32K shared16K/private16K setup、max_concurrency3、entries32。SHARED/
PREFIX admission、residency、touch/pageable两侧ON，pending_dedup OFF，仅M13 OFF/ON。
五次wave仅第一条append128fresh，另外两条exact cached decode，各8output；
post-wave serial reference之后才跑。自然append不是capacity/context sweep。

| 五-wave diagnostic metric | 初版OFF→ON | fixed tile + tiny-tail split OFF→ON |
|---|---|---|
| mean makespan | 687.118→796.108ms（+15.86%） | 688.278→690.109ms（+0.27%） |
| median makespan | 655.628→768.440ms（+17.21%） | 656.063→660.464ms（+0.67%） |
| mean request wall | +14.68% | −0.83% |
| completed / failed | 34/0→34/0 | 34/0→34/0 |
| capacity waits / mixed calls | 0/0→0/10 | 0/0→0/10 |
| cross-binary token gate | failed | failed |

两版都在第2wave的fresh row出现差异，前4个tokens相同；初版后续从271分支变为846
分支，修正版变为198分支。其它4个fresh waves及所有exact rows一致，各自post-wave
reference也一致。reference重用candidate自己的cache，不能替代cross-binary gate。
两次全部raw在gate前保存；表仅作负结果诊断，不能视为有效性能promotion。
不做reverse或standard suite promotion，runtime、flags和新增unit case均已撤回。

为检查是否只有短suffix限制收益，另做同一显存/32K sources点的1024fresh单wave，
两个exact decoders仍各8output。初版触发7次mixed call，各侧10completed/0failed、
capacity waits0、cross-binary和serial tokens通过；wall4160.110→4246.969ms（+2.09%）。
两个exact请求约4051/4055→3973/3982ms，但fresh请求4147→4233ms，仍无makespan收益。
这是synthetic workload诊断，不是context/capacity sweep，也不足以证明所有long suffix。

诊断发现初版126+2切块的最后2个prefill query在32K context下走unsplit attention，
仅48query warps；尾步4rows的projection又回落到另一arm。standalone同一32896
history、q_len2、heads24/kv_heads4/dim256、f16、block128，只分配一层KV、无weights：
50calls、10warmup、两个order，unsplit7.924/7.924ms，19splits1.607/1.590ms；使用现有
深decode粒度128splits后7.899/7.898→0.297601/0.297616ms。两版split与unsplit最大
float差异约2.74e−9/3.07e−9，1e−4 operator tolerance通过。不是24G server promotion。

修正版固定所有projection/MLP为128rows，padding不进入任何state、KV、GDN或sampler，
unused attention/GDN outputs置零；只在M13 ON的27B深q_len2 core使用128splits。
这两项合并改动收敛了性能退化，但仍failed tokens，不能分别归因或保留。初版restore
705→65blocks，修正版705→705；少restore并没有使初版更快。shutdown cached0为清理后
的gauge，不是运行时occupancy。mixed decode timing包含共同prefill工作，不能由其
predicted_ms直接计算独立decode tok/s或宣称TTFT改善。

CPU原有5checks及新增M13 ON driver case通过，后者覆盖126+1+1 budget、checkpoint127、
完整prompt_fed/末行接受、prompt hook、serial tokens与scheduler释放；长130token case
使用稳定的all-attention tiny fixture，原tiny GDN weights会在serial reference阶段
overflow。GDN continuation由上述real27B probe覆盖。不能用CPU case代替GPU gate。

源码、两版patch/binaries、backend probe、初始错误配置、全部HTTP raw、tiny19/128
operator证据、manifests和runtime-analysis.json在`var/cache-retention/m13-mixed/`。
measure binaries由dirty2a7267f同一runtime source按flag隔离；最终working diff做manual
simplification review，当前工具无callable `/simplify`接口，未冒称执行该slash command。
M13完整设计仍OPEN；tiny-prefill dispatch可作为独立arm覆盖前提继续验证，mixed的
数值一致性和更广泛sequence组合尚未解决。


### M13 前提：独立 tiny-prefill split 有诊断收益，tokens gate failed

为隔离上轮 tiny-query bottleneck，只在27B paged full attention组合处实现
`INSTINCT_TINY_PREFILL_SPLIT`（default OFF、requires CUDA）。当原prefill ladder返回0、
q_len=2、total>=32768、heads24/kv_heads4/dim256时，使用既有deep decode的128splits，
复用prefill split/combine和scratch API。未改变projection arm、GDN、chunk、padding、
state、driver、cache或admission policy，也没有新CUDA kernel。其它shape保持原ladder。

两侧由dirty `46b7f84`同一source构建并冻结，CMake BOOL检查确认只有该flag OFF/ON不同。
SHARED/PREFIX admission、residency、touch/pageable等retained flags一致。使用idle
GPU1 UUID Guard与24564MiB cap，576blocks/73728tokens、reserve3584MiB、block128、
max_concurrency3、entries32；4×32K shared16K/private16K建立cache，5个waves仅第一条
每次append2fresh，另外两条exact cached decode，各8output。此为针对机制的synthetic
workload，容量和历史长度沿用同一个pressure点，没有capacity/context sweep。
每wave完成后才跑serial references，raw在cross-binary gate前全部保存。

| 首轮 diagnostic metric | OFF | ON | change |
|---|---:|---:|---:|
| mean makespan | 332.657ms | 214.353ms | −35.56% |
| median makespan | 312.515ms | 192.757ms | −38.32% |
| mean request wall | 322.711ms | 206.071ms | −36.14% |
| fresh mean request wall | 322.369ms | 205.191ms | −36.35% |
| exact mean request wall | 322.882ms | 206.511ms | −36.04% |
| fresh mean prompt_ms | 140.902ms | 44.764ms | −68.23% |
| completed / failed | 34 / 0 | 34 / 0 | — |
| capacity waits | 0 | 0 | — |

OFF wave walls为318.530/307.251/417.962/307.031/312.515ms，ON为194.414/316.805/
183.363/192.757/184.423ms。所有各自post-wave serial tokens一致；前4fresh waves和
全部exact rows cross-binary一致，但第5wave fresh输出从第4token分歧：
OFF `[197,197,1,197,197,1,197,197]`，ON `[197,197,1,28,197,197,1,28]`。
**correctness gate failed，表只作诊断，不能称为有效性能promotion。** 不做reverse，
runtime和CMake改动已全部撤回，只提交报告。CPU5checks（cache-retention、kv_claims、
boundary、frontend prefill_cache/interleave）通过，不能替代GPU gate。

这次隔离说明tiny-query bottleneck可影响server耗时，但独立attention split仍会产生
最终tokens差异；上轮M13数值问题不能只归因于projection arm或mixed driver。已有
standalone operator约7.90→0.298ms、maxabs3.07e−9的tolerance通过，也不能保证完整
model的greedy tokens一致。下一步如继续该方向，需定位实际logits误差及argmax margin，
或找到保留原数值行为的实现；不能降低cross-binary gate来接受当前candidate。
完整M13依然OPEN，此实验只检查其中small-shape dispatch前提。

冻结source.patch、binary/CMakeCache/build-info、UUID/cap、全部HTTP raw、failed-pair、
诊断analysis与manual review存于`var/cache-retention/tiny-prefill/`。peak_device_bytes
sampler为null，不能由其声称实测peak VRAM；cap和pool由harness/server gate确认。
当前没有callable `/simplify`接口，commit前使用manual fallback review，未冒称执行slash。


### M9 测量基础：把 dedup prefix wait 计入 queue_ms

在现有default OFF `INSTINCT_DEDUP_CANCEL`路径内补齐ready waiter计量。原server仅在
TaskQueue第一次pop时计入queue_ns，WaitingTask/ready携带该值，release后未刷新；
因此响应queue_ms与累计stats虽然相互一致，都漏掉prefix wait和ready slot wait。
新逻辑在ready task实际获得slot后，用elapsed(enqueued_at)替换此前计入的值；
取消/disconnect时替换为0。重复进入ready或capacity waiter仍替换同一个累计interval，
不叠加完整interval。初次pop时已过deadline的task返回实际计入的0，防止后续扣减
未计入的时间。只有server main 15行改动，没有新增flag、checkpoint选择、kernel、
model state或online estimator；既有switch默认OFF和CUDA/KV admission约束保持不变。

一个24G pressure点，idle GPU1 UUID Guard、cap24564MiB、576blocks/73728tokens、
reserve3584MiB、block128、max_concurrency3、entries32；先建立4×32K shared16K/
private16K cache，再送入3条32K forks（shared16K cached+8K in-flight、private8K，
各8output），两个waiters从24K checkpoint恢复。serial references之后才跑。
再使用相同32K geometry的一条natural new fork，在checkpoint前分别发送1s deadline
和socket disconnect waiter；source继续完成。没有capacity/context sweep。
两侧retained flags相同，仅candidate包含该source patch；baseline clean `d382e1d`，
candidate dirty `d382e1d`，两侧binary/build-info和source patch冻结。

| measurement | baseline | fixed |
|---|---:|---:|
| waiter 1 queue_ms | 244.834ms | 10068.080ms |
| waiter 2 queue_ms | 246.243ms | 10066.223ms |
| stats queue delta | 491.101333ms | 20134.323293ms |
| sum response queue_ms | 491.102ms | 20134.323ms |
| group wall（diagnostic） | 49775.373ms | 49861.492ms |
| deadline response wall | 1044.503ms | 1048.237ms |
| cancel/disconnect时active | 1 / 1 | 1 / 1 |
| completed / cancelled / failed / abandoned | 12 / 1 / 0 / 1 | 12 / 1 / 0 / 1 |
| dedup waits / capacity waits | 4 / 0 | 4 / 0 |

所有3forks与cancel source的cross-binary tokens及各自post-wave serial reference一致。
每侧final active/queue_depth0。取消阶段stats增量仅source queue：0.027439/0.016599ms，
与source响应0.027/0.017ms在rounding范围内一致；取消和disconnect均没有残余累计值，
未观察到counter underflow。CPU5checks通过。group wall单轮+0.17%、cancel source
wall−0.24%，不作为性能改善或regression结论，也不是standard tier promotion。
这项保留的是测量correctness，不能称完整M9已完成。

实测覆盖checkpoint释放、两个waiters、checkpoint前deadline/disconnect；尚未单独覆盖
ready因slot不足滞留、反复re-defer、source abort、admission后取消，也不宣称全局queue
accounting已修复。account与dispatch之间瞬间过deadline的直接请求仍可能保留initial
charge，属于后续一般计量问题。online值得等判断还需completed prefill call的真实
rate、scheduler阻塞与checkpoint/clone成本，不能把tokens长度冒充在线时间估计。

完整harness、source.patch、冻结binary/build-info、GPU/cap、raw/analysis和manual review
位于`var/cache-retention/m9-timing/`。commit前没有callable `/simplify`接口，使用manual
fallback review，未冒称执行slash；未改变现有M13/tiny-prefill negative结论。


### M9 cost preflight：短 nonaligned fork 的调用成本与数值限制

在dirty `5ccd32d`上实现临时default OFF `INSTINCT_DEDUP_PROFILE`，只作用于server TU，
requires CUDA/DEDUP_CANCEL。成功prefill call记录id、from、rows、last、elapsed_ns；
直接复用原Slot.prefill_ns的计时区间，失败call不计入。另记录checkpoint的create/
adopt/store/total与store成功标记，acquire沿用原计时。没有改变checkpoint选择、
cache policy、kernel、model state或实现online estimator。synchronous host offload，
这些是实际CPU+GPU+state/restore call成本，不能称为纯GPU compute或operator profile。
每个captured interval排除之后的stderr输出，输出仍影响整轮wall。

沿用一个24G pressure点：idle GPU1 UUID Guard、cap24564MiB、576blocks/73728tokens、
reserve3584MiB、block128、max_concurrency3、entries32，4×32K shared16K/private16K
cache setup；只测一组3×32K forks，shared-new65/private16319，各8output。baseline
pending_dedup OFF、candidate ON，其它flags一致，两侧是同一个冻结profiling binary。
serial references在group之后运行。没有capacity/context sweep。

初版harness把两条后来的请求都假设为waiter，实际首条source已跑完128rows、经过65
分叉点，第二条独立prefill，第三条等待第二条，只有一个dedup waiter。这是运行时的
source progress与arrival顺序，不是capacity失败。完整attempt1保留；两侧wall
70962.600→70969.220ms（约+0.009%），仅省65/49152=0.13%的fresh tokens；第二条
cross-binary tokens不同，未完成candidate serial references，不能视为有效A/B。
修正harness按实际cache reuse和dedup counter核对1..2个waiters，tokens gate不变；
仅重跑candidate，复用已完整通过side gates的baseline，重新idle preflight。
重跑发生在确认初版terminal assertion failure之后，没有重复baseline GPU workload。

| corrected-run diagnostic | OFF | ON |
|---|---:|---:|
| group wall | 70962.600ms | 70195.814ms |
| successful model-call sum | 70776.258ms | 69885.583ms |
| group acquire sum | 4.285ms | 127.730ms |
| group checkpoint total | 0ms | 6.514ms |
| full128 calls | 384 | 381 |
| 65-row calls | 0 | 1（98.797ms） |
| 63-row calls | 0 | 3（total410.031ms） |
| dedup waits / capacity waits | 0 / 0 | 2 / 0 |
| completed / failed | 10 / 0 | 10 / 0 |

重跑两条waiters均从16449-token checkpoint开始，各省65tokens，整个group只省
130/49152=0.26%的fresh work。source acquire从约1.4ms到125.7ms，arrival相对首个
prefill的位置也随之变化；不能根据server active数假定source尚未经过分叉点。
profiled wall−1.08%不能当成这个微小reuse的收益：baseline有一个128-row call
962.681ms，相同depth bucket的median165.790ms，另外还有313.701/311.631ms
calls；candidate相应bucket最大292.219ms。没有证据把该outlier归因于具体kernel或外部干扰；UUID Guard没有foreign
GPU process。不得过滤该call或用这轮数据拟合一个确定的收益阈值。

20个请求的成功call rows总和均等于prompt_n；call_ns+acquire_ns重建prompt_ms，
最大误差小于0.0005ms。两个并发HTTP waiters可能改变入executor的顺序，分析按每条
响应的cache_n/重建prompt_ms验证唯一映射，没有依赖线程提交顺序。baseline稳态128
calls在16–20K、20–24K、24–28K、28–32K depth的median分别141.416/165.790/190.523/
214.428ms；candidate为141.259/166.386/190.765/215.631ms。排除每条request首call和
last call后才统计这些bucket，仍保留min/max与outliers；不是context sweep。
65/63calls包含首/尾state与head工作，不能从它们断言某个GEMM或attention arm的成本。

16K setup checkpoint total约4.86/4.92ms；candidate16449 checkpoint create0.495ms、
adopt0.236ms、store5.782ms、total6.514ms。whole-call+acquire+checkpoint之外的wall
约182.057/175.988ms，包含decode、其它callbacks与HTTP工作，未进一步归因。
响应predicted_ms按sequence携带批量decode时间；把它们相加会重复计入同一batch，
因此未将其总和再从wall扣除，也不能用该总和计算真实decode throughput。

corrected-run各自serial references全部一致，但cross-binary rows0、1均失败，row2
一致。row0 OFF `[220,8301,510,1152,29,198,27,1152]`，ON
`[220,248046,198,248045,198,248045,198,248046]`；row1前两个tokens相同，之后分歧。
说明未改变kernel也不能保证nonaligned checkpoint切块后的tokens一致，不能把M13
数值问题仅归因于mixed projection。**correctness failed，不做reverse或promotion。**
所有临时profiling runtime/CMake/header改动已撤回，只提交报告；M9 timing修正保留。
CPU5checks通过，不能替代上述GPU gate。

下一步先验证checkpoint相对source和waiter原prefill chunk boundaries的兼容性，再
引入online cost。较早且兼容的anchor可能比精确分叉点更合适；不能用长度阈值或
profile离线拟合冒充已实现的worth-wait estimator。main已有dedup小case与已测aligned
8K shared-new收益不能证明nonaligned输入；本次短shared结果也不能否决长shared收益。
完整M9仍OPEN。原始/修正harness、所有attempt1/corrected raw、source patch、同binary
SHA/build-info、cap/UUID、完整events/analysis与manual review存于
`var/cache-retention/m9-cost/`。无callable `/simplify`接口，commit前为manual fallback。


### M9：选择较早的兼容 checkpoint（保留 default OFF prototype）

新增server-only default OFF `INSTINCT_DEDUP_ALIGNED`，依赖CUDA及既有DEDUP_CANCEL。
只在paged pool有效、foreground prefill_chunk128、periodic checkpoint为128倍数、
approximate reuse关闭时改变选择。读取live source的实际cached origin；只有source
和waiter cached origins modulo128相同，才把真实shared prefix向前移到共同chunk
boundary。无完整可复用chunk、相位不同、source已到/经过该boundary均保留独立prefill；
其它mode保持原规则。原>cached+64、best overlap、driver progress和request_checkpoint
检查继续生效。source为整个前缀的情形，rounded endpoint仍是prompt end时走原INT_MAX
完成等待，否则用更早的finite checkpoint。没有current-cursor snapshot、online cost
estimator、kernel、model math或driver改动。

前两轮short65实验表明，实际arrival会改变哪个source等哪个waiter，nonaligned切块
也会failed tokens；这次以兼容chunk grid作为新的明确机制验证。baseline为clean
`ee399e4`、pending_dedup OFF/ALIGNED OFF；candidate为dirty同HEAD、pending_dedup ON/
ALIGNED ON，其它retained flags相同。A/B测的是aligned dedup相对默认不等待路径，
**不能把整个收益归因于alignment的边际加速**，也未测原unaligned8193路径的性能。

同一个24G pressure点：idle GPU1 UUID Guard、cap24564MiB、576blocks/73728tokens、
reserve3584MiB、block128、max_concurrency3、entries32，4×32K shared16K/private16K
cache setup。三条新32K forks共享16K cached+8193fresh，各带8191private，均8output；
两个waiters在第一条active后到来。真实fork为24577，candidate选择24576 checkpoint，
保留source/waiter原128-row chunking。每个waiter重算1个shared token及8191private，
合计8192；source仍prefill16384。serial references在group之后才跑。
只做这一个capacity/context点及其reverse order，没有sweep或删掉outliers。

| metric | baseline→candidate | reverse order |
|---|---|---|
| group wall | 70074.734→49920.913ms（−28.76%） | 70022.984→49744.295ms（−28.96%） |
| mean request wall | 70054.757→49903.729ms（−28.76%） | −28.97% |
| sum reported prompt_ms | 69913.039→49757.203ms（−28.83%） | −28.97% |
| group fresh tokens | 49152→32768（−33.33%） | 相同 |
| waiter cache_n / prompt_n | 16384/16384→24576/8192 | 相同 |
| dedup waits / capacity waits | 0/0→2/0 | 相同 |
| completed / failed / cancelled | 10/0/0→10/0/0 | 相同 |

source与两个waiters的tokens各自匹配post-group exact serial reference，也跨binary
完全一致，两轮均通过。final active/queue_depth0；queue stats增量与三条响应queue_ms
之和在0.002ms内一致。首轮candidate两waiters queue约10.055/10.057s，source和waiters
的wall都约49.9s，不能由queue大小误读成独立decode throughput。没有把按sequence重复
归属的predicted_ms相加。8output和一个synthetic topology不能证明长期batch数值或
Owner并发分布；此前M10 128output的第三wave失败仍保留为OPEN。

CPU5checks通过。相位不匹配、其它modes、source已经过boundary的fallback未单独做GPU
性能验证；代码保留原路径或不等待，不宣称这些输入获得同样收益。源代码的modulo选择
不能替代GPU token gate，本轮仅证明上述32K/8output的兼容性与收益。这个prototype
保留为实验branch default OFF；pending_dedup本身仍默认false，不做standard tier或
全局性能promotion。完整online值得等判断、source abort/ready slot滞留与M13数值仍OPEN。

冻结binaries/build-info/CMakeCache/source patch、两种order完整raw、UUID/cap、analysis
和manual review在`var/cache-retention/m9-aligned/`。commit前没有callable `/simplify`
接口，使用manual fallback review并处理findings，未冒称执行slash。


### M10：128-output failure 的 GPU state 与 numerical diagnostic

复现使用 `m10-shared/base-server` 的历史 frozen binary（SHA256
`7402ad0fc0d00ecf24c2a99658be4e8c70a82a0a5dbf1eec38e6633632275d15`），
其 SHARED credit OFF、ADMISSION/RESIDENCY/TOUCH/PAGEABLE ON；不是当前 HEAD 的 baseline。
同一 idle GPU1 UUID Guard、cap24564MiB、576 blocks/73728 tokens、reserve3584MiB、
block128、max concurrency3、entries12、host524288 tokens。沿用四条32K prompts 的
shared16K/private16K setup，前三条 append128，各128 output、五个 concurrent waves。
未增加 capacity/context 点。每个 phase 都先保存 raw 再做检查，失败数据不再丢失。

前四个 waves 的 tokens 均匹配 serial reference；第五个 wave 的 row0 在 token index36
首次不同：serial8314、concurrent13821。随后三条 post-serial 请求仍匹配原 reference。
25 completed、0 failed/cancelled、final active/queue_depth0，全部 wave cache_n32896、
prompt_n0。前四个 waves 的 row0 queue约2.1s，先完成的是 rows1/2；第五个 wave 中
rows0/2先执行、row1等待。失败和 batch composition 相关，不能仅按 wave次数归因。
旧实验第三wave失败仍有效，本轮不是声称同一个 arrival order。

独立 model diagnostic 使用同一 real GGUF、128-row prefill、同一 pool/cap 与共享拓扑，
给三行 batch 和各 serial state 输入完全相同的128个 teacher tokens，保存每步 full
logits。source GPU GDN window/recurrent 每个 wave 前后逐字节相同；每个 wave 检查的
515个仍驻留 source KV blocks 也逐字节相同。该检查读取实际 GPU buffers，不是只检查
HostImage；已被 evict 的 blocks 不属于比较范围。这证明该 direct clone/decode 路径
未改变被检查的 immutable source，不能外推所有 server 调度路径。

| diagnostic | 结果 |
|---|---|
| initial logits argmax / serial teacher | 三行均一致；全部 serial decode teacher tokens 一致 |
| row0 first full-logit difference | token index31，max_abs0.293736；此前30 steps 完全一致 |
| row0 first argmax difference | index36，8314→13821，与 server failure相同 |
| index36 margin | serial top2 0.0095768；batch reversed margin 0.0065937 |
| 五次 fixed3-row batch | 上述首个差异位置与数值均重复 |
| row1 | 127 steps full logits 全部逐字节一致 |
| row2 | index23首次 float difference；没有 argmax difference |

在 index31/past32926 临时 capture 每层 post-attention 与 MLP output。row0 的首个
差异在 layer4 MLP output：输入 post-attention完全相同，输出5个float不同，max_abs
7.45058e-9。后续放大到 logits。再取这组真实 activation 与该 GGUF layer4 MLP weights
做独立 operator diagnostic：hidden5120/ffn17408、gate/up Q4_0、down Q4_1。
normalized floats、SwiGLU floats、down-input q8 bytes/scales 三行均与 serial 完全相同；
关闭 optional secondary q8 handoff 后仍有相同5个 residual output 差异。
Q4_1 plain projection（无 residual）row0 有13个float不同、max_abs3.72529e-9，rows1/2
完全相同。因此首个已定位机制是 Q4_1 down projection 的 single/batch arithmetic
compatibility；不是只由 residual epilogue 或 secondary q8 fill 引起。尚未证明具体是
哪条 compiler contraction 或 reduction 指令，不能直接归因 GDN/attention/COW。

本轮没有性能 A/B、没有放宽 token gate、没有保留 guessed runtime fix。临时 layer
instrumentation 已移除，clean retained server 重新 build，CPU五项 checks通过。
完整 historical raw、实际GPU assertions、teacher-forced full logits、layer traces、
MLP/q8/projection raw、source patches/binaries/manifests在
`var/cache-retention/m10-long-diagnostic/`。下一步用该真实 failing activation 比较 Q4_1
single/batch 的逐项 arithmetic，再验证候选 full-model128output与同点公平性能。

commit前没有 callable `/simplify`，做 manual fallback review；未声称执行 slash。



### M10：修复 Q4_1 contraction 后的128-output验证

generic Q4_1 dp4a tile 现在显式使用 rounded `dot * weight_scale`，再以 min term
`lane_sum * weight_min` 做 FMA，最后保留原 activation scale/accumulator FMA。
仅改变 Q4_1 generic tile 的 contraction 次序，使它匹配观察到的 single-row 路径。
未改变 Q4_0/Q5_K、GDN/attention、model state、scheduler、cache policy 或 dependencies。
先试的另一种 dot-term FMA spelling 没有消除5个MLP/13个projection差异，未保留。

真实 failing layer4 activation/weights 上，修复后三行 MLP 与 plain projection 均与原
serial 逐字节相同；原 serial 输出不变。同一24G/pool73728、同一共享拓扑的五次3-row
128-output teacher-forced diagnostic，全部127 steps/row 的 full logits 均与 serial
逐字节相同，所有 candidate serial full logits 也与旧 serial 逐字节相同。2292次byte
比较全部通过（包含 signed-zero bits）；source GPU GDN 与515个仍驻留KV blocks 的
immutability检查继续通过。此前 row0 index31/36、row2 index23的数值分歧均消失。

新增 regression data：在既有 Q4_1 single/batch test 中以固定seed变化 half scale/min
mantissas、nibbles，并使用 positive inputs，覆盖原 power-of-two fixture 未覆盖的
rounding/cancellation boundary。旧 kernel object 与新 test 重链接后，在width2
bitwise gate失败；修复后完整 CUDA linear tests通过，新case widths2–8全部通过。
前两个 synthetic versions 在旧kernel上也通过，未冒称检出；最终case才有上述负控制。
测试比较 public single/batch behavior，没有重写 kernel 的 arithmetic 作为 expected。

随后只验证同一个 server capacity/context 点，并做 reverse order，没有 sweep。
A/B两侧都使用该 arithmetic fix，baseline SHARED/PREFIX OFF，candidate ON，其它
flags相同；都是 frozen dirty `d2934a2` binaries，pending_dedup false。修复本身不是
独立性能A/B，下面的收益归因于既有 M10 physical-sharing credit 的 OFF/ON。
GPU1 UUID Guard、cap24564MiB、576blocks/73728tokens、reserve3584MiB、block128、
entries12、maxconcurrency3、host524288；4×32K shared16K/private16K setup，前三条
append128、128output、五个 concurrent waves，另有既有 n2/8output group control。

| metric | baseline→candidate | reverse order |
|---|---|---|
| median wave makespan | 3828.937→2558.811ms（−33.17%） | 3845.304→2540.748ms（−33.93%） |
| mean wave makespan | 3829.532→2583.071ms（−32.55%） | 3848.598→2542.512ms（−33.94%） |
| mean request wall | 2677.426→2572.474ms（−3.92%） | 2693.629→2533.148ms（−5.96%） |
| capacity waits | 6→0 | 6→0 |
| completed / failed | 28/0→28/0 | 相同 |

两侧全部128output与serial references一致、跨binary一致，n2groupcontrol一致，
cache_n32896/prompt_n0及final active/queue_depth0。首轮全部28responses queue_ms之和
与counter差异小于0.001ms。保留全部samples，包括首轮candidate2677ms波动；未删除
outlier。mean request收益明显小于makespan收益，不把两者混用，不累加各sequence的
reported decode时间推导batch wall。capacity仅仿真24G，compute/bandwidth仍为H800。

保留 kernel correctness fix 及 regression test；M10 credit仍为default OFF prototype，
不做standard tier/global promotion。这里只证明这一synthetic topology和128output，
未证明所有batch组合、parked模式、FIFO fairness、Owner真实拓扑或更长decode。
M9 worth-wait/source-abort/slot滞留、M13 mixed numerical compatibility 仍OPEN。

CPU5checks、完整CUDAlinear、full-model teacherforce、两种serverorder全部通过。
临时diagnostic instrumentation均移除。commit前无callable `/simplify`，使用manual
fallback review并修正一处test调用换行，未冒称执行slash。
原始numerical artifacts在`var/cache-retention/m10-long-diagnostic/`，完整性能raw、
frozen binaries/build stamps/CMakeCache/sourcepatch及review在
`var/cache-retention/m10-q41-long/`。




## M9 source deadline/re-defer 与成功 prefill cost profile（2026-12-30）

使用 clean `97221be`，GPU1 UUID Guard，cap24564MiB、576blocks/73728tokens、
block128、reserve3584MiB、host524288、entries32、maxconcurrency3；4×32K setup
共享16K/private16K，随后3条32K fork共享8193 fresh/private8191。只测同一capacity/context
点；entries32让source checkpoints不因entry数量被提前淘汰，属于synthetic mechanism
workload。capacity仿真24G，compute/bandwidth仍为H800。

source设置1s deadline、三条请求均请求128output。source在1054.565ms cancelled，0tokens；
两个waiters完整128tokens逐条匹配post-serial references，cache origins24576/16384，
fresh8192/16384。dedup_waits3证明两个waiters先等source，source取消后其中一个又等
恢复的waiter；capacity_waits0。phase queue counter与responses之和误差−0.000525ms，
final8completed/1cancelled/0failed，active/queue_depth0，无contamination。
source cancelled response的cache_n/prompt_n都是0，不能据此推断它实际没有forward。
39.436s group wall不是性能对比；此case只覆盖source deadline与re-defer，没有覆盖
executor exception、ready-slot滞留或immediate expiry。无需runtime fix。
raw/script/log在`var/cache-retention/m9-abort/`。

随后在相同point独立采集candidate-only diagnostic，8output，SHARED/PREFIX/ALIGNED/
CANCEL ON、pending_dedup true；它与128output correctness及此前unprofiled A/B分开。
临时记录每次成功prefill、acquire、checkpoint和blocker decision；source和binary被冻结，
profile完成后临时代码全部恢复、clean server重建成功。一次log-string escaping导致build
失败，修正后才运行GPU，失败build log保留。

10次acquire对应4setup+3group+3post-serial，全部成功。以cache_n及prefill_ns+acquire_ns
唯一匹配并发response；每条fresh rows之和等于prompt_n，所有call从cache_n连续到32768，
包含最后一次成功prefill，prompt_ms reconstruction最大误差0.000447ms。全部tokens、
queue/accounting gates通过，10completed/0failed，dedup_waits2、capacity_waits0。

| group successful 128-row calls | value |
|---|---|
| count / total | 256 / 49826.856ms |
| 16–20K steady median | 141.438ms（30calls） |
| 20–24K steady median | 165.849ms（32calls） |
| 24–28K steady median | 190.284ms（96calls） |
| 28–32K steady median | 214.303ms（93calls） |
| group acquire total | 4.449ms |
| requested24K checkpoint make/clone/store/total | 0.492/0.491/3.624/4.606ms |

两次decision都在source origin16384/progress16512，选择compatible checkpoint24576：
已观测fresh128，首call400.948ms；仅用decision之前的observation外推8064remaining，
预测25.260s，实际随后successful model calls9.782s。首chunk污染使预测高估约2.58倍，
不能把全程median或未来calls拿来冒称online预测。checkpoint仅4.606ms，不是本case
约10s等待的主因。group wall50000.570ms；各sequence reported decode_ms之和393.683ms
不是batch wall，不从中推导总延迟或把profiled wall当作unprofiled性能。

实际pressure：working tree超过pool，evicted323/sources9/hits1664；本profile restored0、
host demotions/promotions0，不能宣称测到restore bottleneck。结果支持针对有限source
 deadline的保守reject实验；不证明完整worth-wait模型或真实Owner workload。
原始profile/frozen binary/build stamps/patch、逐call匹配与decision分析在
`var/cache-retention/m9-rate/`。



## M9 measured source deadline rejection prototype（2026-12-30）

新增default OFF `INSTINCT_DEDUP_DEADLINE`，requires ALIGNED（继承CUDA/CANCEL/
KV_ADMISSION）。仅foreground paged128、exact reuse、compatible finite checkpoint、
single-sample source有deadline且已经成功prefill≥128fresh tokens时使用。read-only driver
observation取当前sample的position/fresh_tokens/prefill_ns，排除adopted prefix、acquire、
checkpoint及失败call；sample rollover归零，结束/cancel后无observation。

估算remaining_tokens×observed_ns/fresh_tokens，以4倍乐观加速余量容忍首chunk污染；
即便如此仍超过source剩余deadline，就跳过该source，让请求正常admit或选择其它source。
四倍来自前述profile发现的首chunk高估，不是统计confidence bound；没有跨request历史、
context曲线拟合或完整scheduler cost model。不改变source cancel策略，不强制取消source。

与clean97221be baseline做同一24G/73728pool、相同4×32K setup/3forks/128output/source1s
 deadline、entries32/max3、pendingON的A/B及reverse order。两侧其余flags/kernel相同。
每侧每轮8completed/1cancelled/0failed，两个waiters完整128tokens与post-serial、跨binary
逐条一致，cache origins16K/24K，waiters fresh总量24576不变。全部queue accounting误差
≤0.000483ms，active/queue_depth0，capacity_waits0，无contamination。

| metric | baseline→candidate | reverse order |
|---|---|---|
| group makespan | 39471.103→39106.305ms（−0.92%） | 39587.783→39165.873ms（−1.07%） |
| mean waiter wall | 39443.469→39078.864ms（−0.92%） | 39561.242→39138.736ms（−1.07%） |
| mean all-request wall | 26648.686→26492.003ms（−0.59%） | 26727.859→26531.084ms（−0.74%） |
| source wall | 1059.119→1318.282ms（+24.47%） | 1061.092→1315.779ms（+24.00%） |
| source charged prompt | 1054.430→658.074ms（−37.59%） | 1058.073→657.073ms（−37.90%） |
| dedup_waits / deadline rejects | 3/0→1/1 | 相同 |

收益约365/422ms，与source少做约396/401ms model work相符；waiter prompt总时间变化
+0.06%/−0.05%，不是靠更少waiter tokens或更快kernel。第一个waiter更早独立prefill，
第二个直接等新source；candidate source自己在下一次scheduler轮询才cancel，wall反而
增加约255ms。明确保留这个代价，不把cancelled response prompt_n0当作实际0work。
此prototype只保留这个synthetic cancellation workload的两轮正向makespan/waiter结果；
收益小，无统计置信区间，且source deadline overshoot更大，不做standard tier/global
promotion。完整worth-wait与deadline/fairness policy仍OPEN。

首轮harness错误要求rejects恰好2，实际1，因为第二个waiter已找到新source，旧source
不再成为best候选；runtime及其它gates没有失败。保留`run-v1.py`和失败launch.log，
修正diagnostic期望为1..2后reverse通过；独立`analyze.py`从raw与server log重新核对
两轮全部correctness/queue/work量/cross-binary gates，未覆写首轮raw冒称原脚本通过。

12项frontend/scheduler checks通过；observation tests覆盖cached prefix排除、成功chunk
累积、completed/cancelled/unknown不可查询及group sample rollover。commit前无callable
`/simplify`，执行manual fallback review：修正test的unchecked optional，确认单机制、
flag dependency、finite/single-sample范围、timing不含future samples和失败call，无新依赖。
完整scripts/raw/log/frozen binaries/build stamps/CMakeCache/sourcepatch/analysis/review在
`var/cache-retention/m9-deadline/`。capacity仿真24G，compute/bandwidth仍为H800。

随后补healthy finite-deadline control：同一capacity/context/共享拓扑/128output，只把source
 deadline改为90s；A/B两侧都ALIGNED ON，只有DEADLINE flag不同。两侧均10completed、
0cancelled/failed，三条请求完整128tokens与各自post-serial及跨binary逐条一致，cache
 origins16K/24K/24K，dedup_waits2、deadline_rejects0、capacity_waits0；queue accounting
误差≤0.000333ms，active/queue_depth0，无contamination。group makespan52124.600→
52165.248ms（+0.08%），单pair仅作nonrejection/correctness control，不声称healthy
 performance改善、统计等价或全局无回归。raw/script/log及独立cross-binary核对在同目录
`healthy/`、`healthy.py`、`healthy-analysis.json`。这一组使用此前相同frozen binaries，
不把已clean stamp重建的server冒称重新测过。docs-only follow-up commit前再次执行
manual `/simplify` fallback review，确认数字对应完整raw且没有扩大实验范围。




## M9 ready waiter 在 slot 占满时及时 cancellation（2026-12-30）

发现`drain_ready`先检查driver slot/capacity_waiter，再检查deadline/disconnect。已经
checkpoint release的waiter从waiting转为ready，slots持续占满时不再被waiting的poll
覆盖，导致expired/abandoned请求继续持有ActiveCount并推迟响应。

最小修复：在ready的slot检查前复用`task_cancelled`；cancelled时撤销此前记入的
queue_ns，直接以queue_ns0 dispatch到既有cancellation response路径，不需要driver
slot或KV reservation。仅`INSTINCT_DEDUP_CANCEL`且paged pool生效；该flag仍default
OFF。不改变KV admission、model math、checkpoint/chunk grid或source cancel policy。

同一GPU1 UUID Guard、cap24564MiB/576blocks/73728tokens、reserve3584MiB、block128、
host524288、entries32、maxconcurrency3，4×32K shared16K/private16K setup不变。
构造source32K/128output/90sdeadline，waiter32K/128output/15sdeadline，共享8193fresh
与8191private；再启动两条exact cached32K occupiers，2048output预算、20sdeadline，
实际各生成104tokens后cancel。长output预算只用于占满3个driver slots，不声称完整
2048output correctness或新增capacity/context sweep。

为证明ready状态，A/B两侧独立冻结临时trace binaries，记录release、首次full-slot stall
及首次expired时的age/active。trace不改变model工作，原始patch/build stamp保留；两侧
每phase仅少量log，测的是cancellation response，不把它当作unprofiled kernel speed。
临时trace从working source全部移除，最终runtime diff仅9行，clean server重建成功。

| metric | baseline→candidate |
|---|---|
| checkpoint release age | 11024.441→11015.558ms，position24576 |
| first ready stall active | 3→3 |
| expired age / active | 15185.159/3→15179.672/3 |
| waiter cancelled response wall | 20296.228→15181.910ms（−25.20%，提前5114.318ms） |
| deadline overshoot | 5296.228→181.910ms（−96.57%） |
| active at waiter response | 1→3 |
| source wall | 26589.572→26713.214ms（+0.46%） |
| group wall | 26595.243→26718.751ms（+0.46%） |

baseline在deadline过后仍被slot check跳过，直到occupiers取消、driver slot释放才回应；
candidate在3个live请求仍占slot时响应。source/group wall没有改善，单pair不声称全局
throughput提升、其它requests统计等价或bounded deadline保证；181.910ms residual
overshoot包含不可抢占prefill chunk。此处保留的是ready cancellation correctness fix
及该specific response latency收益。

两侧source完整128tokens与post-serial及跨binary一致；两个occupiers各104tokens全部
与各自serial references及跨binary一致。waiter cancelled无tokens、queue_ms0。phase
1completed/3cancelled/0failed，含references final8completed/3cancelled/0failed、
active/queue_depth0；queue accounting误差0.000338/−0.001139ms，capacity_waits0，
dedup_waits1，无contamination。因occupiers刻意deadline取消，不能把这一组当成全部
请求完成的吞吐对比。没有验证capacity_waiter持有时的ready blockage或driver exception。

12项frontend/scheduler checks通过。commit前manual `/simplify` fallback review确认
先cancel后slot的必要性、旧queue计数只撤销一次、既有dispatch在KV checks之前处理
cancellation；不抽取只为9行变化而增加的helper，避免改变其它waiting路径。无callable
slash工具，未冒称执行`/simplify`。raw/scripts、冻结binary/patch/build stamps/CMakeCache、
独立cross-binary分析在`var/cache-retention/m9-ready/`。capacity仿真24G，compute/
bandwidth仍为H800。

随后candidate-only ready disconnect control：相同setup/capacity/context/source及两条
occupiers，waiter无deadline，以raw HTTP socket提交。只在trace已证明checkpoint
release/full3slots后关闭连接；group age11093.326ms时断开，
290.557ms后观测queue_abandoned+1、active仍为3。source完整128tokens、
occupiers实际各104/104tokens均与serial references一致；final8completed/2cancelled/0failed、
queue_abandoned+1、active/queue_depth0，phase queue accounting误差
0.000367ms，capacity_waits0、dedup_waits1，无contamination。
这是ready disconnect cleanup evidence，不是baseline A/B latency或完整2048output证据。
script/raw/log与独立核对在同目录`disconnect.py`、`disconnect/`、`disconnect-analysis.json`。
commit前manual fallback review再确认cleanup和scope，临时trace已全部移除。




## M13 tiny-query 在 Q4_1 contraction fix 后仍失败（2026-12-30）

新的`97221be` Q4_1 fix消除了single/batch rounding差异，影响2-row prefill路径，因此
有理由重新诊断此前tiny-prefill的第5wave失败。此次只做numerical diagnostic，没有
重跑performance A/B或恢复已被拒绝的runtime作为默认实现。

两侧都基于`d9443e2` fixed arithmetic，只有原default OFF TINY_PREFILL_SPLIT arm
OFF/ON不同。idle GPU1 UUID Guard、cap24564MiB、block128、576blocks/73728tokens、
reserve3584MiB、residency enabled、4×32K shared16K/private16K setup，5次仅第一条
append2，其它两条exact source；与原tiny-prefill使用同一capacity/context点。

直接PagedDeviceModel probe在每wave保存fresh2之后及exact sources的initial logits，
再从三条cached prompt states clone，以historical OFF的每wave各8tokens做identical
teacher inputs，保存7次3-row batch和逐条serial的full logits。生成状态不写回prompt
sources，每wave检查4条cached GPU GDN sources保持byte immutable。该probe隔离model
numerics，没有模拟完整server admission、HTTP或混合prefill/decode的实际执行顺序，
不能用来报告server latency；historical teacher输入不自动当作新版本的expected tokens。

实测baseline对全部120个historical teacher tokens的argmax均一致，因此本case中旧
teacher仍对应fixed arithmetic的完整greedy轨迹。两侧各105次batch/serial full-logits
比较均逐字节一致、argmax无差异，包含signed-zero bits；Q4_1 contraction分歧已消除。
两条exact control rows在120次cross-flag比较中的80次全部full-logits逐字节一致。

split arm仍失败：第5wave（index4）、fresh row0、step3，在相同前三个teacher inputs
之后OFF选197，ON选28，精确复现旧runtime从第4token分歧的部位。OFF197对28的margin
为0.01773834，ON28对197的margin为0.02644205；该step full-logits maxabs0.06521106，
248316个float bytes不同。只有这一处teacher-input argmax mismatch，但它已经足以
否定greedy token gate，不能因其余119处一致而接受candidate。

分歧从第1wave fresh initial logits就存在：248320个float全部byte不同，maxabs
0.05418611，argmax同为26、OFF top2 margin0.00925899。这说明误差在tiny prefill
之后已经进入model，不是等到batch decode才首次出现。完整model logits误差不能与
旧synthetic standalone operator的maxabs3.07e−9混用；后者不能界定实际model误差。

两侧每wave cached GPU GDN immutability通过；residency counter都为restored1378、
evicted261、sources10，working tree超过pool。没有检测每个KV block的immutability，
也没有测host transfer、queue、最终HTTP tokens或performance，不能扩大证据范围。

仅从此次单变量实验可确定split attention arm引入分歧；尚不能把它归因于FTZ、dot
contraction或combine哪一项。代码核对：tiny2 OFF在paired_warps<512时走one-warp row
cp.async路径；ON使用two-row/head-group prefill split、FTZ partial softmax与combine。
它同时改变row grouping、partition及accumulation，下一步需capture实际q/K/V与各层
attention output，逐项对照；不得通过降低token gate或只挑前4waves接受原型。

candidate原型3files/CMake option全部撤回，CMake cache中移除TINY_PREFILL_SPLIT，
clean retained server重建成功。保留失败diagnostic source/probes/build commands/flags、
固定teacher输入、全部full logits、逐case分析、GPU UUID/cap和manual review于
`var/cache-retention/tiny-q41/`。commit前无callable `/simplify`，执行manual fallback
review，确认没有把serial一致冒称cross-flag一致，也没有新增performance收益。
M13完整mixed tile与数值兼容仍OPEN。capacity仿真24G，compute/bandwidth仍为H800。


## M11/M13 前提：tiny-prefill split 按性能判据保留（2026-12-30）

判据改变：开发者明确要求以实测性能取舍，token/full-logits 一致不再是保留优化的门槛。
前面几节的数值结论保留为历史记录；本节没有做任何数值比较，也不声称 numerical pass。
harness 仍检查请求完成、`cache_n`/`prompt_n`、pool、capacity waits、外来进程与清理。

`INSTINCT_TINY_PREFILL_SPLIT`（CUDA build 默认 ON）：paged full attention 的 prefill ladder
返回 0 且 `seq == 2`、`total >= 32768`、heads24/kv_heads4/dim256 时，改走既有 split/combine
kernel，splits 取 `decode_splits(total)`（本点 128）。没有新 kernel 或依赖。

同一个 24G pressure 点（idle H800 GPU1、cap 24564 MiB、576 blocks / 73728 tokens、
max_concurrency 3、4×32K shared16K/private16K setup；5 个 waves 中第一条每次 append 2 fresh，
另外两条 exact cached，各 8 output）。OFF/ON 两个 binary 由同一 `af82d3c` source 按 flag 隔离。

| metric | base→candidate OFF→ON | change | candidate→base OFF→ON | change |
|---|---:|---:|---:|---:|
| mean wave makespan | 330.31→188.40 ms | −42.96% | 324.64→214.41 ms | −33.96% |
| median wave makespan | 326.92→186.93 ms | −42.82% | 313.53→197.12 ms | −37.13% |
| mean request wall | 320.69→179.32 ms | −44.08% | 314.61→204.78 ms | −34.91% |
| completed / failed（每侧） | 34/0 | — | 34/0 | — |

fresh 请求的 `prompt_ms` 均值约 143→20 ms（正向）与 142→18 ms（reverse）。每个 order 一轮；
workload 是针对本机制的 synthetic pattern，只覆盖 q_len=2 的深 context，不代表一般 prefill。
第一次正向尝试在 launch preflight 因 GPU occupied 被拒绝，未产生样本，日志保留在
`var/cache-retention/tiny-perf/ab-preflight-failed/`。raw、binaries、脚本与 `analysis.json` 在
`var/cache-retention/tiny-perf/`。

## OPEN

- M1a 已保留 full-block 提前备份；完整 registered branch extent 与 async backup 都已实现并测过，持续收益未确证，runtime 已移除。其它布局是否能在更合适的负载中有收益？
- M3 已有 layer reload prototype，首次切换退化尚需定位；仍缺真实分布与在线 deadline，不能确定 `x*`。
- M5 已接入 server residency tree，两轮 warm 总时间改善；M4 固定 quota 两轮未获得 warm wall 收益，在线 quota 与 M7 概率仍待验证。
- M4 需测实际 per-layer readiness、compute-stream wait 和 transfer start offset，再接入在线估计；M5 已保留 exact GDN anchor lookup。同一 24G 点如需改变 fresh 比例/请求顺序，应标为 synthetic mechanism workload。
- M9 已补ready waiter完整queue_ms；同点两个waiters、deadline/disconnect通过。earlier compatible checkpoint在8193 shared-new的32K workload两种order makespan约−29%、tokens通过，default OFF保留。short65 nonaligned失败仍保留；source deadline/re-defer在128output通过；measured deadline reject同点makespan约−1%，source wall约+24%，default OFF prototype。ready full-slot expiry/disconnect已验证并修复；其它grid/modes、capacity_waiter blockage/driver exception、full online worth-wait仍待验证。
- M12 两版shared attention operator原型均退化，runtime已撤回；任务表与CTA/split粒度还有没有更合适的实现？E5 Owner真实shared长度仍缺输入。
- M13 两版 mixed-forward runtime 在同一 24G 点 makespan 变慢或持平（+15.86% / +0.27% / +2.09%），已撤回；
  tiny-query split 已按性能判据单独保留（默认 ON）。tiny split 稳定之后 mixed tile 能否有收益仍 OPEN。
- 更完整、多 user-week、未过滤的大 context 与真实并发下是否有收益？
- 实测 warm suffix 的 `T_new` 后，哪些容量的免费额度有意义？
- 层间流水、其它 pressure workloads 与实际 retention policy 的端到端验证仍待完成。
- M10 已保留单个24G capacity queue和exact/unparked物理共享credit；fair shared workload重复两轮median约−33%，n2 control通过。fresh-prefix已验证makespan约−4%但mean request约+24%；Q4_1 contraction修复后同点128output两种order makespan约−33%、mean request约−4%/−6%，full-logits/tokens通过；parked、其它cache modes、pending_dedup/FIFO和其它topology/更长decode仍待完成。
