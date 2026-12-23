# 26 — paged radix backend（backend A）范围与验证方案

Status: analysis

## Context

`docs/design/24` 决定同时实现 A（`backend: paged_radix`，分页 KV pool + radix 共享）和 B
（`backend: contiguous_snapshot`，现有 `PrefillCache`）；主线先实现了 B，A 的底层组件已落地，
2026-12-22 又通过 `PagedDeviceModel` wrapper 把 A 接入 server（CUDA only，默认仍 B；
零拷贝 radix block 共享的 serving 接线仍见 OPEN）。`docs/design/25` 把 A 列为 SGLang RadixCache 对等的唯一大缺口，需要一个分阶段落地
方案：它要同时改 host 侧 block/radix 元数据、device 侧 KV block pool 和 attention kernel
的寻址。

## 范围

1. **Host 侧 radix 元数据（第一步，已落地）**：`PagedRadixCache`
   （`inference/include/scheduler/radix_block_cache.h`）在 `BlockManager` 上维护 full-block
   前缀树；节点保留 cache 自己的 block 引用，`take()` 额外 retain 给调用方，淘汰只从
   leaf-LRU 开始（`std::set` 维护 leaf 顺序），因此共享 prefix 不会被更长 suffix 的淘汰
   带走。只缓存 full block，partial tail 仍归写它的 sequence；hash chain 与
   `BlockPrefixCache` 共用（`block_hash.h`，累计 FNV-1a 并混入 block depth，2^-64 碰撞面，
   全零/重复 block 不会重叠 key）。
   Host 侧接线 seam 同步补齐：`BlockManager::refcount()` 支持 pin-aware 判定，
   `PagedRadixCache` 淘汰优先选无 live 引用的 leaf，`reclaim(n)` 供 admission 按需
   归还 pool blocks，`BlockTable::adopt_prefix()` 与 `PagedRadixCache::take_into()`
   把 `take()` 的引用直接装进 table（校验重复/越界/free block，失败不破坏 table 和
   调用方引用）。
2. **Device 侧 paged KV pool**：按 `kv_geometry`（f32 KV bytes/token、GDN state bytes）和
   `BlockManager` block 数分配 block 化 K/V pool；每 sequence 持有 block table
   （logical block -> physical block id），attention kernel 用 block table 间接寻址 K/V。
   先覆盖 full-attention 层；GDN recurrent state 不能按 token 回退，只在已保存的
   prefix 边界共享，写入时分离（与 B 的 checkpoint 语义共用）。
   `kernel/cuda/paged_attention.{h,cu}` 已落地 paged 间接寻址算子组：每层一个
   `[num_blocks, block_tokens, kv_heads, head_dim]` K/V slab，各层共用同一 logical
   block_table/physical block id；device `block_table` 按 key 顺序给出 physical id。
   - `attention_paged()`：single-sequence prefill/decode；
   - `attention_paged_batch()`：grouped decode（每 sequence 独立 block_table/kv_len，
     共享同一层 pool）；
   - `attention_kv_append_paged()` / `attention_kv_append_paged_batch()`：把新 K/V 行按
     absolute position + block_table 写入 paged pool（single chunk 与 grouped decode）。
   内部以 sequence descriptor 统一 single/grouped kernel，沿用共享 `attention_math.cuh`
   的数值与 copy 约定并启用 PDL chain。
   - `DevicePagedKvPool`（`models/qwen3.8-27b/cuda/paged_kv.h`）：按 `kv_geometry`
   校验与 `AttentionGeometry::kv_dim` 为每个 full-attention 层分配独立 K/V slab
   `[blocks, block_tokens, kv_dim]`，GDN 层无 slab；blocks 来自调用方 `KvBudget`。
   - `full_attention_block_paged`：单层 full-attention block 的 paged 路径，复用
   `attention_project`/共享的 qk norm+RoPE 与 gate epilogue。单 token 直写 pool，
   multi-token prefill 保留 staging + paged writer（实测见下文单请求直写验证）。
   - `DevicePagedState` / `DeviceModel::bind_paged_kv`：`DeviceModelState` 可按 model
   校验绑定共享 pool 与 device block table；`DeviceModel::forward`/`decode` 的串行路径
   在 full-attention 层走 paged block，GDN 层保留 per-sequence recurrent state；chunked
   prefill 与 decode 已在真实 27B 模型上与 CPU reference 对拍。
   - paged grouped decode：`attention_core_batch_paged()` 复用 batch qk norm+RoPE 与
   decode q8 gate handoff，写 K/V 到共享 pool 后走 `attention_paged_batch`；
   `DeviceModel::decode_batch` 和 `decode_batch_argmax` 支持 mixed paged/contiguous
   batch。含 paged 行时要求 `batch <= kBatchKernelMax` 且所有 paged 行共享同一 pool。
   - paged MTP/speculative/snapshot：MTP draft KV 仍为 per-sequence contiguous（不计入
   paged pool/table），`mtp_decode` 与 greedy `speculative_step` 支持 paged 主 state；
   `forward_all_logits`、`save_state`/`restore_state` 支持 paged 主 state，snapshot
   记录 paged pool provenance 并校验同一 state/pool 与 block table 覆盖；
   speculative 前预检 `length + 2` 覆盖。
   - paged split-KV decode：`attention_paged_split()`（split + combine kernel，复用共享
   `paged_attention_range` 与 contiguous split 的 `ceil(kv_len / splits)` 分块，
   partials layout 与 `attention_split_scratch` 等大）已接入
   `full_attention_block_paged` 的 `seq == 1 && total >= kDecodeSplitMinKeys` 路径，
   单请求优先复用已能容纳最宽 rung 的 `prefill_partials`，否则仍按最宽 rung 预留
   `split_partials`。grouped paged decode 按深度走 `attention_paged_batch` 或
   `attention_paged_split_batch`，后者支持 GQA head grouping 与 fused shallow split。
   - paged 状态迁移：`attention_kv_gather_paged()` 提供 paged→contiguous 行 gather；
   `attention_paged_kv_copy()` 提供带 `start_position` 的直接 paged→paged copy；
   `clone_state` 支持 paged 与 contiguous 的四种组合，paged clone 对同 pool 相同
   block_tokens 的 identity prefix 跳过复制，剩余 suffix 在无 physical block 冲突时走
   直接 copy kernel，冲突时回退 suffix gather+append staging；`offload_state`/
   `reload_state` 支持 paged 主 state，按 host block table 做逐 logical block 的 pinned
   D2H/H2D 直拷（无 dense device staging），`DeviceHostImage` 保持 representation-
   agnostic，可跨 contiguous/paged destination reload；同时修正 MTP draft cache 在
   clone/offload/reload 中按 `mtp_length` 处理。`update_paged_kv_table` 支持动态更新
   tail table（prefix mapping 不变；相同表 early return、shrink 不写设备、append 复用
   buffer 并增量上传 suffix）。serial paged split-KV 已实现，grouped paged split-KV 与
   GQA grouping 尚未实现。
3. **Serving 接入**：当前阶段已接入 `PagedDeviceModel` wrapper
   （`models/qwen3.8-27b/cuda/paged_model.h`）：server 在 `backend: paged_radix` 下用共享
   `DevicePagedKvPool` 与 paged attention 驱动既有 `Session`/`PrefillCache`/
   `InterleavedSessions`，每个 `PagedState` 延迟申请/增长 block table，析构归还 free
   list。以下为完整目标、尚未实现：`Session`/`InterleavedSessions`/server 走
   `PagedRadixCache` 的 `probe/take/insert` 零拷贝共享，live sequence 的 block table 引用由
   `BlockManager` refcount 保护；默认仍走 B，paged radix 由 `kv-cache-config.v1` 开关选择。

## 分阶段验证方案

- **阶段 1（host 元数据与 pool seam）**：CPU 单测覆盖 `take` 返回 block 列表与引用计数、
  leaf-first 淘汰保留共享 prefix、pin-aware 淘汰、全部 pinned 时 cap 回退、`reclaim`
  只释放 unpinned leaf、take 刷新 LRU、probe 不触碰 LRU、重复 insert 只 retain 一次、
  chain 超 cap、部分命中后停止、全零/重复 block 的独立 key、`adopt_prefix` / `take_into`
  （替换旧 table、miss 清空、重复/越界/free block 拒绝且失败保持原状）、销毁释放全部
  引用和参数校验；默认路径不改，跑完整 ctest 与 3 次交替性能 A/B。
- **阶段 2（device pool + kernel）**：先用单层/小模型 GPU 对拍 block 间接寻址与连续
  backend 的 logits/token parity（含 prefill、decode、grouped decode、split-KV）；再加入
  `backend: paged_radix` 的 server parity（`server_parity.py`）与 AgentX/session replay
  的命中率/TTFT 对比。当前已完成 kernel 级第一切片：`kernel.cuda_paged_attention` 对拍
  paged 输出与连续 CUDA attention（prefill、decode、partial block、27B head shape、
  MQA/MHA/GQA、两个 sequence 共享同一 physical prefix block 且 tail 位于不同 physical
  block），已覆盖独立 grouped decode kernel、paged writer（single chunk / grouped
  decode，vector + scalar copy 路径）以及 writer→shared pool→attention 的共享 prefix
  集成对拍；模型侧单层 `full_attention_block_paged` 与 contiguous block 对拍（tiny
  config，prefill/append/decode/长上下文/MTP explicit position/alias，含 pool/layer 校验与
  错误输入）；真实 27B 模型上 paged `DeviceModel` 串行 chunked prefill + decode logits
  与 CPU reference 对拍（tolerance 与 contiguous 模型相同），并验证 paged grouped decode/MTP/speculative/snapshot/clone/offload/reload 与 serial
  split-KV decode；paged 与 contiguous 在真实 27B 模型上 bitwise 一致；`server_parity.py`
  以 `backend: paged_radix` 配置全量通过。未覆盖 GQA grouping、fused split+gate、
  grouped multi-row prefill 与零拷贝 radix sharing serving 接线。
- **阶段 3（端到端回归）**：默认 B 路径的 batch c8、session replay、engine smoke 无
  regression；paged radix 开启后与 B 对比 memory、命中率、TTFT 和 Pareto 数据。

## 当前阶段

`PagedRadixCache` host 侧元数据、pin-aware 淘汰 / `reclaim` 与 `BlockTable` adopt seam
已落地（`scheduler.radix_block_cache`、`scheduler.kv_blocks`），并提取了与
`BlockPrefixCache` 共用的 block key/遍历 helper（同时修复了全零 block hash 重叠问题）；
paged 间接寻址算子组已完成 unsplit prefill（Wide 布局）、prefill split、serial/grouped
decode split、writer/gather/copy；span layout 与 split/combine 顺序与 contiguous 对齐，
真实 27B 模型上短/深 prefill 与 serial/grouped decode 同 contiguous bitwise 一致。
模型侧已有 `DevicePagedKvPool`、`full_attention_block_paged`、paged
`DeviceModelState` 的 serial/grouped decode、MTP/speculative/snapshot、clone/offload/
reload 与动态 block table 更新。本轮新增 `PagedDeviceModel` wrapper 把
`backend: paged_radix` 接入 server（CUDA only，默认仍 B），`server_parity.py` paged
配置通过，session replay paged 配置（含 `host_offload`/checkpoint 组合）通过。
`PagedDeviceModel` 的 block 生命周期已改为复用 `scheduler::BlockManager`，clone_state
对 full blocks 零拷贝 retain 共享，仅在非 block 对齐时分配 fresh tail block 并复制
partial tail；`PagedRadixCache` 的 token-hash probe/take/insert 不接管 serving。
单请求 paged decode 已启用 paired-key dispatch、KV 直写和 prefill workspace 复用；
两个 CUDA backend 的 clone 均自动共享 GDN state，默认 backend 不变。

## 验证结果（2026-12-22）

- 单测：`scheduler.radix_block_cache` 覆盖 take/引用计数、leaf-LRU 保留共享 prefix、
  take 刷新 LRU、probe 不触碰 LRU、重复 insert 只 retain 一次、chain 超 cap、部分命中
  后停止、全零/重复 block 独立 key、销毁释放全部引用和参数错误；`scheduler.prefix_cache`
  增加同样覆盖全零/重复 block 的回归测试。`build-cuda-release` 全量 build 通过，真实
  27B 模型 GPU 0 上完整 ctest 56/56 通过。
- 性能 regression：与改动前 `607c0b8` 做 3 次交替 A/B（`var/perf/kv-radix/`）。
  batch c8（cache off）requests/s -0.45%、decode -0.15%、prefill -1.24%；
  session replay cache-off +0.13%、cache-on +0.39%（命中数均为 12）；
  engine smoke ctx-128 prefill -0.63% / decode +0.22%，ctx-1024 prefill +0.12% /
  decode -0.00%，VRAM/RSS 无变化。全部在噪声内，且默认路径未接线，无 regression。
## 验证结果（2026-12-22，paged attention kernel）

- `attention_paged()` 与共享 `attention_math.cuh`（`kLog2E`/`exp2_ftz`/`softmax_update`/
  shape 检查，contiguous 与 paged 共用）落地；paged kernel 按 `head_dim/32` 模板化
  `Values=1..8`，按 logical block 外层遍历减少除法与 block_table 重复读取，4 warps/block，
  与 contiguous 使用相同的 base-2 pre-scaled q + online softmax 数值约定。
- GPU 单测 `kernel.cuda_paged_attention` 通过：paged 输出与连续 CUDA attention 在
  `1e-4` tolerance 内一致，覆盖 prefill/decode、partial block、27B head shape、
  MQA/MHA/GQA、两个 sequence 共享 physical prefix block 的多 table 复用，以及非法参数。
- `cmake --build build-cuda-release` 全量通过；真实 27B 模型 GPU 0 上完整 ctest（串行
  精确命令）57/57 通过。
- 性能 regression：与 `e520ddf` 做 3 次交替 A/B（`var/perf/kv-paged/`）。
  batch c8（cache off）requests/s -0.28%、decode -0.17%、prefill -1.32%；
  session replay cache-off +0.27%、cache-on +0.29%（命中数均为 12）；engine smoke
  ctx-128 prefill +0.23% / decode +0.26%，ctx-1024 prefill +0.29% / decode +0.05%，
  VRAM/RSS 无变化。全部在噪声内，默认路径未接线，无 regression。

## 验证结果（2026-12-22，pool/adopt seam）

- 单测：`scheduler.kv_blocks` 新增 refcount、`adopt_prefix` 移动/替换/非法输入；
  `scheduler.radix_block_cache` 新增 pin-aware 淘汰、全 pinned 回退、`reclaim` 只释放
  unpinned leaf、`take_into` 命中/miss/跨 pool 保护。`build-cuda-release` 全量 build
  通过，真实 27B 模型 GPU 0 上完整 ctest 56/56 通过。
- 性能 regression：与 `44eb411` 做 3 次交替 A/B（`var/perf/kv-pool/`）。
  batch c8（cache off）requests/s -0.55%、decode -0.23%、prefill -0.70%；session replay
  cache-off +0.16%、cache-on +0.08%（命中数均为 12）；engine smoke ctx-128 prefill
  +0.39% / decode +0.05%，ctx-1024 prefill -0.34% / decode +0.11%，VRAM/RSS 无变化。
  全部在噪声内，默认路径未接线，无 regression。

## 验证结果（2026-12-22，paged writer + grouped decode）

- 新增 `attention_paged_batch()`、`attention_kv_append_paged()` 与
  `attention_kv_append_paged_batch()`；single prefill 与 grouped decode 共用 descriptor
  化 `attention_paged_kernel`，single chunk 与 grouped decode writer 共用 descriptor 化
  `kv_append_paged_kernel`；沿用共享 `copy_column`/`supports_values` 辅助并启用 PDL
  chain（`chain_wait`/`chain_trigger`）。
- GPU 单测 `kernel.cuda_paged_attention` 通过：writer 覆盖整块/跨 block/mid-block
  chunk、grouped decode batch、vector 与 scalar copy 路径；共享 prefix 测试改为先用
  writer 写入同一 physical prefix block 与分叉 tail，再与 host expected 精确比较，并
  运行 single 与 grouped decode（含 mixed kv_len）对拍 contiguous attention，tolerance
  `1e-4`。
- `cmake --build build-cuda-release` 全量通过；真实 27B 模型 GPU 0 上完整 ctest（精确
  串行命令）57/57 通过。
- 性能 regression：与 `7067aab` 做 3 次交替 A/B（`var/perf/kv-paged-writer/`）。
  batch c8（cache off）requests/s -0.67%、decode -0.25%、prefill -0.33%；
  session replay cache-off +0.27%、cache-on +0.16%（命中数均为 12）；engine smoke
  ctx-128 prefill -0.20% / decode +0.14%，ctx-1024 prefill -1.27% / decode +0.04%，
  VRAM/RSS 无变化。全部在噪声内，默认路径未接线，无 regression。

## 验证结果（2026-12-22，DevicePagedKvPool + full_attention_block_paged）

- 新增 `DevicePagedKvPool`（按 `kv_geometry` 校验、每 full-attention 层独立 K/V slab、
  `KvBudget` block 数入口）与 `full_attention_block_paged`（依赖 pool + layer，共享
  qk norm+RoPE 与 gate epilogue，支持 q8 decode / f16 prefill activation handoff）；
  paged staging 使用独立的 `DevicePagedAttentionWorkspace`，默认 `DeviceAttentionWorkspace`
  布局保持不变。
- GPU 单测 `models.cuda_attention_block` 通过：同一组 tiny config case（prefill、append、
  decode alias、长上下文 prefill/deep decode、MTP explicit position）在 contiguous 与
  paged block 间 `1e-4` tolerance 对拍；同时验证 pool 层映射/字节数、GDN 层无 slab、
  pool/layer/空指针/参数错误。
- 首轮 A/B 中把默认 `attention_core`/`attention_core_batch` 一并重构为共享 helper 后，
  smoke decode 出现约 0.3–0.6% 的一致回退；已恢复默认 core 原实现并分离 paged
  workspace 后重跑。最终 `cmake --build build-cuda-release` 全量通过，真实 27B 模型
  GPU 0 上精确串行完整 ctest 57/57 通过。
- 性能 regression（最终，与 `0d99df5` 做 3 次交替 A/B，`var/perf/kv-paged-model/ab2/`）：
  batch c8（cache off）requests/s -0.24%、decode -0.27%、prefill -0.81%；session replay
  cache-off +0.18%、cache-on +0.19%（命中数均为 12）；engine smoke ctx-128 prefill
  +0.33% / decode -0.20%，ctx-1024 prefill -0.48% / decode +0.08%，VRAM/RSS 无变化。
  全部在噪声内，默认路径代码恢复为改动前实现，无 regression。

## 验证结果（2026-12-22，paged DeviceModel 串行路径）

- 新增 `DevicePagedState` 与 `DeviceModel::bind_paged_kv()`：按 model 校验 pool layers/
  kv_dim，校验 block id 范围与去重，拒绝非 fresh state；`DeviceModel::forward`/`decode`
  的串行路径在 full-attention 层走 paged block、GDN 层保留 per-sequence state；`run()`
  统一 layer runner（模板区分 paged/contiguous），并校验 block table 覆盖 `length + seq`。
  batch decode、MTP、speculative、snapshot/clone/offload、`forward_all_logits` 显式拒绝
  paged state。
- GPU 测试：`models.cuda_attention_block` 通过；`models.cuda_real_model` 在真实 27B 模型
  上验证 paged 串行 chunked prefill（4+5 tokens，跨 block 边界）+ decode logits 与 CPU
  reference 在相同 tolerance 内一致（prefill max_abs 0.164 / max_rel 0.138，decode
  max_abs 0.106 / max_rel 0.074），并验证各 unsupported API 拒绝路径。
- `cmake --build build-cuda-release` 全量通过；真实 27B 模型 GPU 0 上精确串行完整
  ctest 57/57 通过。
- 性能 regression：与 `f83d043` 做 3 次交替 A/B（`var/perf/kv-paged-state/`）。
  batch c8（cache off）requests/s -0.77%、decode -0.06%、prefill -1.13%；session replay
  cache-off +0.15%、cache-on +0.40%（命中数均为 12）；engine smoke ctx-128 prefill
  -0.11% / decode +0.16%，ctx-1024 prefill -0.93% / decode +0.04%，VRAM/RSS 无变化。
  全部在噪声内，默认路径行为未改，无 regression。

## 验证结果（2026-12-22，paged grouped decode）

- 新增 `attention_core_batch_paged()` 与 `DeviceModel::decode_batch` 的 paged 路径：
  `DevicePagedState::covers()` 统一 serial/batch 的 pool/table 覆盖校验；homogeneous paged
  states 共享同一 pool 与 block table 数组，`batch <= kBatchKernelMax`；mixed paged/
  contiguous 与跨 pool batch 显式拒绝。batch paged core 复用共享 qk norm+RoPE 与
  decode q8 gate handoff，并走 `attention_kv_append_paged_batch` +
  `attention_paged_batch`。
- GPU 测试：`models.cuda_real_model` 在真实 27B 模型上验证两个 paged sequence 共享一个
  physical prefix block、各自 tail 在不同 physical block 的 grouped decode：row A 与 CPU
  reference 在 contiguous decode tolerance 内一致，row B 与 paged serial decode 在 `1e-4`
  tolerance 内一致；同时覆盖 mixed batch 拒绝、block table 覆盖不足拒绝、
  forward_all_logits 拒绝与 pool/layer 校验。
- 首轮 A/B 中把默认 `attention_core_batch` 的 qk norm+RoPE dispatch 抽成共享 helper
  后，smoke decode 出现约 0.5% / 0.2% 的一致回退；已恢复默认 batch core 原实现，仅
  paged 路径使用 helper。最终 `cmake --build build-cuda-release` 全量通过，真实 27B
  模型 GPU 0 上精确串行完整 ctest 57/57 通过。
- 性能 regression（最终，与 `3524b7f` 做 3 次交替 A/B，`var/perf/kv-paged-batch/ab/`）：
  batch c8（cache off）requests/s -0.35%、decode +0.05%、prefill -0.06%；
  session replay cache-off +0.17%、cache-on +0.34%（命中数均为 12）；engine smoke
  ctx-128 prefill +0.27% / decode +0.05%，ctx-1024 prefill -0.43% / decode -0.06%，
  VRAM/RSS 无变化。全部在噪声内，默认路径代码保持原实现，无 regression。

## 验证结果（2026-12-22，paged MTP / speculative / snapshot）

- 开放 paged state 的 MTP draft、greedy speculative decode、`forward_all_logits` 与
  `save_state`/`restore_state`；`DeviceSnapshot` 记录 paged pool provenance，restore 校验
  同一 state/pool 与 block table 覆盖，`speculative_step` 预检 `length + 2` 覆盖；
  `DeviceModelState` 注释明确 MTP draft KV 仍为 per-sequence contiguous。
- GPU 测试 `models.cuda_real_model` 通过：真实 27B 模型上 paged MTP decode、paged
  snapshot replay（decode/restore/decode 逐位一致）、paged speculative greedy stream
  与 plain paged decode 一致（accepted 2/4，final logits 在 contiguous tolerance 内），
  以及 cross-kind/cross-pool snapshot 拒绝、clone/offload 拒绝。
- `cmake --build build-cuda-release` 全量通过；真实 27B 模型 GPU 0 精确串行完整
  ctest 57/57 通过。
- 性能 regression：与 `533648d` 做 3 次交替 A/B（`var/perf/kv-paged-spec/`）。
  batch c8（cache off）requests/s -0.44%、decode -0.21%、prefill -1.28%；session
  replay cache-off +0.27%、cache-on +0.27%（命中数均为 12）；engine smoke ctx-128
  prefill -0.21% / decode +0.16%，ctx-1024 prefill -0.34% / decode -0.09%，VRAM/RSS
  无变化。均在噪声内，默认路径未改行为，无 regression。

## 验证结果（2026-12-22，paged clone / offload / reload）

- 新增 `attention_kv_gather_paged()` 与 paged state 迁移支持：
  `clone_state` 支持 both-paged（gather+append，`DeferSync` 单次同步）或 both-contiguous；
  `offload_state`/`reload_state` 支持 paged 主 state，按 `DevicePagedState` 的 host block
  mirror 做逐 logical block 的 pinned D2H/H2D 直拷（无 dense device staging），
  `DeviceHostImage` 保持 representation-agnostic；修正 MTP draft cache 在
  clone/offload/reload 中按 `mtp_length` 处理。
- GPU 测试：`kernel.cuda_paged_attention` 增加 writer→pool→gather 往返与 mid-block
  gather；`models.cuda_real_model` 在真实 27B 模型上验证 paged clone（独立 pool/table
  decode logits 逐位一致）、paged offload/reload（含 MTP state，decode 与 MTP logits
  逐位一致）、contiguous image → paged destination cross-format reload 与 CPU reference
  一致。
- `cmake --build build-cuda-release` 全量通过；真实 27B 模型 GPU 0 精确串行完整
  ctest 57/57 通过。
- 性能 regression：与 `02c05d8` 做 3 次交替 A/B（`var/perf/kv-paged-offload/`）。
  batch c8（cache off）requests/s -0.47%、decode -0.24%、prefill -1.14%；session
  replay cache-off +0.17%、cache-on +0.31%（命中数均为 12）；engine smoke ctx-128
  prefill -0.10% / decode +0.25%，ctx-1024 prefill -0.15% / decode -0.31%，VRAM/RSS
  无变化。均在噪声内，默认路径无 regression。

## 验证结果（2026-12-22，paged copy / dynamic block table）

- 新增 `attention_paged_kv_copy()`（支持 `start_position` 与不同 block_tokens 的源/目的
  table）；paged clone 在同 pool 相同 block_tokens 下跳过 identity prefix，suffix 无
  physical block 冲突时直接 copy，冲突时回退 suffix staging；新增
  `DeviceModel::update_paged_kv_table()`：保留 prefix mapping，相同表 early return，
  shrink 不写设备，append 复用 block_table buffer 并增量上传 suffix，拒绝 rewrite/
  duplicate/out-of-range/short table。
- GPU 测试：`kernel.cuda_paged_attention` 增加不同 block_tokens 的 paged→paged copy
  精确对拍；`models.cuda_real_model` 在真实 27B 模型上验证跨 prefill chunk 动态增长
  table 的 logits 与 full-table reference 一致，以及非法 table update 拒绝且 state
  保持不变。
- `cmake --build build-cuda-release` 全量通过；真实 27B 模型 GPU 0 精确串行完整
  ctest 57/57 通过。
- 性能 regression：与 `94d5223` 做 3 次交替 A/B（`var/perf/kv-paged-copy/`）。
  batch c8（cache off）requests/s -0.49%、decode -0.29%、prefill -1.20%；session
  replay cache-off +0.23%、cache-on +0.07%（命中数均为 12）；engine smoke ctx-128
  prefill +0.27% / decode +0.06%，ctx-1024 prefill -0.18% / decode -0.11%，VRAM/RSS
  无变化。均在噪声内，默认路径无 regression。

## 验证结果（2026-12-22，paged split-KV decode）

- 新增 `attention_paged_split()`：split/combine kernel 复用 `paged_attention_range`
  共享 key-walk/online-softmax 逻辑、与 contiguous split 相同的
  `ceil(kv_len / splits)` 分块顺序及 `attention_split_scratch` 等大 partials；
  `full_attention_block_paged` 在 `seq == 1 && total >= kDecodeSplitMinKeys` 走
  split 路径，复用 `DeviceAttentionWorkspace::split_partials` 并按最宽 rung 预留。
- GPU 测试：`kernel.cuda_paged_attention` 增加 `attention_paged_split` 多深度/splits
  （含 splits > kv_len 空 chunk、27B head shape）与 contiguous attention 对拍；
  `models.cuda_attention_block` 的 paged deep decode（total >= 32）走 split 路径并
  与 host reference 在 `1e-4` 内一致。
- 首轮 A/B 中同时给 model `forward` 加了 paged split scratch 的 prompt-end 预热分支，
  smoke decode 出现约 0.5% 的一致回退；为保持默认路径完全不变，已恢复 model
  `forward` 原实现（paged deep decode 首次按最宽 rung 预留 scratch）。最终
  `cmake --build build-cuda-release` 全量通过，真实 27B 模型 GPU 0 精确串行完整
  ctest 57/57 通过。
- 性能 regression（最终，与 `0b61534` 做 3 次交替 A/B，`var/perf/kv-paged-split/ab/`）：
  batch c8（cache off）requests/s -0.63%、decode -0.05%、prefill +1.15%；session
  replay cache-off +0.34%、cache-on +0.29%（命中数均为 12）；engine smoke ctx-128
  prefill -0.21% / decode -0.09%，ctx-1024 prefill -0.65% / decode +0.11%，
  VRAM/RSS 无变化。全部在噪声内，默认路径无 regression。

## 验证结果（2026-12-22，server paged backend 接入）

- 新增 `PagedDeviceModel` wrapper（`inference/models/qwen3.8-27b/cuda/paged_model.h`）：
  包装 `DeviceModel` + 共享 `DevicePagedKvPool`，为每个 `PagedState` 延迟绑定/增长
  paged block table、析构释放回 free list，并从 `cudaMemGetInfo`（扣除 8 GiB reserve）
  与 `kv_geometry`/`kv_budget` 推导 pool blocks（按 context × max_sequences + cache
  blocks + slack 封顶）。`server --kv-cache-config` 的 `backend: paged_radix` 现在在
  `--backend cuda` 下构造 wrapper 并复用既有 `serve`/`Session`/`PrefillCache`/
  `InterleavedSessions`；非 CUDA 仍拒绝。
- 数值 parity：`attention_paged` 对 `q_len > 1` 使用与 contiguous 相同的 Wide span
  layout；新增 `attention_paged_prefill_split()` 复现 contiguous prefill split 的
  8-tile group chunk 边界、Wide layout、Ftz softmax 与 combine fold；
  `attention_paged_split()` 对齐 contiguous split 的 partial layout 与
  `CombineWarps`（splits ≤ 8 用 8，否则 32）quarter fold；`attention_core_batch_paged`
  对 deep sequence 逐条调用 paged split/combine，并 mirror contiguous 的 gate/q8
  条件。真实 27B 模型新增 `check_paged_contiguous_parity`：short serial（8 tokens）、
  depth 97 的 4-split decode（serial/batch）、256-token chunked prefill split 与
  depth 257 的 8-split serial/batch decode、`decode_batch_argmax` 均与 contiguous
  bitwise（logits/ids 逐位相等）。
- `kernel.cuda_paged_attention` 新增 paged split decode 与 paged prefill split 与
  contiguous 对应算子的 exact 对拍（含 splits 32/64、Wide/narrow head_dim）；
  `server_parity.py --kv-cache-config` 以 `backend: paged_radix` 配置全量 pass
  （cache/prefix/score/interleaving/mixed/large_prompt/stream/telemetry 等）。
- harness：`server_parity.py`、`server_bench.py`、`session_replay.py` 均支持
  `--kv-cache-config`；`session_replay` 对 `host_offload`/`prefix_checkpoint_tokens`
  等 cache-only 开关只在 cache-on variant 传 config（paged backend 本身两个 variant
  都传）。paged-only `session_replay.py`：cache off mean 1.420 s、cache on 0.270 s
  （hits 12）；paged + `shared_prefix_snapshot` + `cache_generated_tokens` +
  `schedule_policy: lpm` + `pending_dedup` + `semantic_pin` +
  `prefix_checkpoint_tokens=256` + `kv_tier: host_offload` 组合（cache 1024）：
  cache on 0.318 s，15 hits，host tier demotions=33 / promotions=15。paged persist
  parity：保存 2 条目（2048 tokens）756 ms、恢复 433 ms；重启后 A/B/A+ tokens 全部
  与 reference 一致，`cache_n=1024`（A+ prefix 命中 1024，prompt_ms 36.1）。
- 真实 27B 模型 GPU 0 全量 ctest：57/57 通过（serial，201.97 s；含新增 exact
  split/prefill split 与 wrapper/parity 测试）。
- 性能 regression：与 `5a97179` 做 3 次交替 A/B（`var/perf/kv-paged-enable/ab/`）：
  batch c8（cache off）requests/s -0.45%、decode -0.14%、prefill +0.01%；session
  replay cache-off +0.24%、cache-on +0.38%（hits 12）；engine smoke ctx-128 prefill
  -0.24% / decode -0.12%，ctx-1024 prefill -0.53% / decode +0.10%，VRAM/RSS 无变化。
  全部在噪声内，默认路径无 regression。
- 结论：`backend: paged_radix` 已可在 CUDA server 上经 config 启用并在所有测试路径与
  contiguous bitwise 一致；默认仍是 B。当前 `PrefillCache` clone 仍整份复制 paged
  KV，未接入 `PagedRadixCache` 零拷贝 block 共享，因此尚无相对 B 的 serving 性能收益，
  GDN recurrent state 跨 session 复用仍是 OPEN。

## 验证结果（2026-12-22，paged clone 零拷贝 full-block 共享）

- `PagedDeviceModel` 的 block id/refcount 改用 `scheduler::BlockManager`（pool_ 仍持有
  device KV slabs；server scheduler 的 admission bookkeeping 暂时仍是独立 manager，
  待 `PagedRadixCache` serving 接线时合并）。`clone_state` 共享 source 的 full blocks：
  对每个完整 block `retain`，source 长度非 block 对齐时只分配 1 个 fresh tail block；
  `DeviceModel::clone_state` 依据 destination table 的 identity prefix 跳过整块 KV copy，
  只复制 partial tail 行；后续 append 分配新 block；析构/重置 release 引用。offload/
  reload 仍把 representation-agnostic image 写入 fresh blocks。
- `models.cuda_real_model` wrapper 测试（block_tokens=4，pool 8 blocks）：len=9 的
  clone 共享前 2 个 full blocks、只新增 1 个 tail block（free_blocks 5→4），tail
  copy 后 decode logits 与 source 逐位一致；len=8 对齐 clone 共享全部 blocks 且不分配
  新 block，source 先析构后 clone append 才分配新 block，结果与独立 prefill 逐位一致；
  offload/reload 与 pool exhaustion 引用回收最终回到全部 free。
- 回归：真实 27B 模型 GPU 0 全量 ctest 57/57 通过（serial，201.78 s）；
  `server_parity.py --kv-cache-config` 以默认 64-token 与 `--prompt-tokens 512`
  （覆盖 shared full blocks 的 prefix/score/interleaving/mixed 路径）均 pass；paged +
  `host_offload`/`prefix_checkpoint_tokens` 等组合 session replay 通过（host tier
  demotions=33/promotions=15），paged persist parity 通过。
- 性能收益（exact cache hit，4096-token aligned prompt，base `9b0b05b` vs 当前，
  GPU 0 上 3 次交替，读 response `timings.prompt_ms`）：`prompt_ms` 中位
  1.395 ms → 0.762 ms（-45.4%），end-to-end wall 中位 2.336 ms → 1.817 ms
  （-22.2%），两次请求 tokens 一致。该微基准隔离了 clone + 1-token decode；
  带 512-token 后缀 prefill 的 8192-prefix replay 中，hit turn 时间仍由 paged prefill
  attention 主导，clone 节省被摊薄；pool 预分配导致峰值 VRAM 未变。

## 验证结果（2026-12-22，paged prefill paired-row / GQA head grouping）

- `attention_paged_prefill_kernel`（unsplit prefill，`q_len > 1`）：每 warp 负责最多
  2 个连续 query row 和 `HeadsPerWarp` 个相邻 q-head（`heads / kv_heads` 为偶数时
  `HeadsPerWarp=2`，否则 1）；每个 key 只从 paged pool 加载一次 K/V，供
  `2 * HeadsPerWarp` 个 state 复用；每个 state 的 key 顺序、dot、`warp_sum_pair` 与
  `softmax_update` 和 contiguous 路径一致。paired warps ≥ 512 时走该 kernel，小 shape
  仍走原有 unpaired row/head kernel；`attention_paged_prefill_split_kernel` 使用相同的
  row/head 配对、partial layout 和不变的分块/combine。所有 head 的 pair reduction 先于
  softmax update 发射以保留 ILP；split kernel 与 contiguous 一样使用 8 warp/block，
  `__launch_bounds__(256, 2)`。
- 正确性：`kernel.cuda_paged_attention` 新增 paired unsplit 27B shape 与 prefill split
  exact 对拍（含 Values4/2/8）；真实 27B 模型完整 ctest 57/57 通过（serial，
  204.93 s）；paged `server_parity.py` 512-token prompt 全量 pass。
- 性能（相对 `9aab431`，paged config cache off，GPU 0 上 3 次交替 A/B，tokens 一致）：
  - prompt=2048, prefill_chunk=128（prefill split 路径）：`prompt_ms` 中位
    720.726 ms → 650.480 ms（-9.7%）；
  - prompt=4096, prefill_chunk=512（unsplit paired 路径）：`prompt_ms` 中位
    7844.831 ms → 7551.431 ms（-3.7%）；同条件 contiguous 参考约 7521 ms，paged 已接近
    contiguous；默认 contiguous 路径代码未改。

## 验证结果（2026-12-22，paged split-KV combine 并行化）

- `attention_paged_combine_kernel` 从每 head 一个 warp 串行 fold 改为每 head 一个
  block、`CombineWarps`（splits ≤ 8 用 8 warps，splits > 8 用 32 warps）并行计算
  quarter 的 max/sum/values，再按与 contiguous `combine_split_head_shared` 相同的
  quarter 顺序折叠；shared partials layout、block 数（`heads`）与数值路径不变。
- 正确性：`kernel.cuda_paged_attention` 新增 27B shape（Values=8, splits=64）exact
  split/combine 对拍；真实 27B 模型 ctest 57/57 通过（serial）；paged
  `server_parity.py --prompt-tokens 512` 全量 pass。
- 性能（与 `2e2cdfe`，paged config，cache hit 2048-token prompt 后 decode 64 tokens，
  GPU 0 上 3 次交替 A/B，tokens 一致）：`predicted_ms` 中位 753.87 ms → 721.63 ms
  （-4.28%）；默认 contiguous 路径代码未改。

## 验证结果（2026-12-22，paged split decode GQA head grouping）

- `attention_paged_split` 新增 `paged_attention_split_range<Values, HeadsPerWarp>` /
  `attention_paged_split_kernel<Values, HeadsPerWarp>`：一个 warp 处理一
  `HeadsPerWarp` 个相邻 q-head（共用同一 kv_head）与一个 split，K/V 每 key 只 load
  一次；per-head dot、`warp_sum`、`softmax_update` 顺序与 contiguous
  `attend_split_heads` 一致，partial layout 与 combine 不变。组大小复用
  `attention_split_heads_per_warp`，但增加 occupancy gate
  `grouped_warps >= 1024`（2048-token depth 的 pair 768 warps 实测无收益略慢，故
  回退 hpw=1；4096-token depth 的 triple 1024 warps 保留）；每 block 3 warps（与
  contiguous split 一致，1024-warp triple grid 在 114 SM 上均匀分 3 block/SM）；
  `HeadsPerWarp >= 2` 用 `paged_warp_sum_pair` 归约前两组 head，结果与逐 head
  `warp_sum` 逐位一致。
- 正确性：`kernel.cuda_paged_attention` 新增/复用 27B shape 的 split exact 对拍
  （splits=64 pair、splits=128 triple、splits=128 ratio-4 pair）；真实 27B 模型 ctest
  57/57 通过（serial，202.58 s）；paged `server_parity.py --prompt-tokens 512`
  全量 pass。
- 性能（与 `7825904`，paged config，cache hit 后 decode 64 tokens，GPU 0 上 3 次交替
  A/B，tokens 一致）：2048-token depth `predicted_ms` +0.21%（噪声内、走 hpw=1）；
  4096-token depth 中位 737.59 ms → 720.75 ms（-2.28%）。默认 contiguous 路径代码
  未改。

## 验证结果（2026-12-22，paged block-table capacity 预留）

- `DeviceModel::bind_paged_kv` 自动按 `min(context blocks, pool blocks)` 预留 device
  block table 与 host mirror `blocks` 容量（只上传当前 blocks 前缀）；
  `update_paged_kv_table` 后续 append 在容量内 `reserve` 为 no-op、host mirror
  原地 append / shrink 不 realloc，不再 cudaMalloc + D2D copy 旧 table。
  `PagedDeviceModel::create` 的 block 几何计算复用 `scheduler::blocks_for`。
- 测试：`models.cuda_real_model` 新增 case：`bind_paged_kv({2})` 自动按 pool/context
  容量预分配后，两次 `update_paged_kv_table` append 到 `{2,0} -> {2,0,3}`，device
  table 指针保持不变；真实 27B 模型完整 ctest 57/57 通过（serial，200.78 s）；paged
  `server_parity.py --prompt-tokens 512` 通过。默认 contiguous 路径未改。h2d 拷贝
  保留同步以保持 host staging 生命周期简单（每次 block 边界 suffix 很小）。
- 另：paged prefill key walk next-key double-buffer prefetch 尝试因寄存器压力回退
  （2048/chunk128 +2.2%、4096/chunk512 +1.0%），未提交，记录在 OPEN。

## 验证结果（2026-12-22，paged prefill split + gate/f16 epilogue 融合）

- `attention_paged_prefill_split` 增加可选 `gate`/`gate_stride`/`tile` 参数，
  `attention_paged_prefill_combine_kernel<Values, Wide, Gated>` 在 fused 模式下从
  folded registers 直接乘 sigmoid gate、写 out 并生成 q8→f16 tile，算术与 contiguous
  `attention_prefill_combine_kernel<Values,true>` 逐位一致。`full_attention_block_paged`
  在 `seq == kPrefillTile && prefill_splits > 0` 且 f16 支持时走 fused path，跳过
  `attention_gate_epilogue` 单独 kernel，并设置 `attn_tile` handle。
- 测试：`kernel.cuda_paged_attention` 新增 gated prefill split exact 对拍（out 与 f16
  tile 均逐位相等；Values=4/2/8、含 27B shape）与非法 gate/tile 参数拒绝；
  真实 27B 模型完整 ctest 57/57 通过（serial，201.20 s）；paged
  `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `47f06ea`，paged config，prefill 2048 / chunk128，GPU 0 上 3 次交替 A/B，
  tokens 一致）：`prompt_ms` 中位 654.15 ms → 652.03 ms（-0.3%，噪声内）。保留它主要
  是为了与 contiguous fused pipeline 对齐并消掉每层一次 gate launch；默认 contiguous
  路径未改。

## 验证结果（2026-12-22，grouped paged split-KV decode batch）

- 新增 `attention_paged_split_batch`：split kernel 用 flat grid 覆盖
  `sequence × (heads/HeadsPerWarp) × splits`，combine kernel grid 为 `(heads, batch)`，
  共享 `paged_combine_head` fold helper；head grouping 复用单序列 policy 与
  `grouped_warps >= 1024` occupancy gate，combine warps 按 batch 的 `max_splits`
  选择（≤8 用 8，否则 32，与 contiguous batch 一致）。
  `attention_core_batch_paged` 的 deep sequences 由逐 sequence 调用
  `attention_paged_split` 改为每个 full-attention layer 一次 split + 一次 combine
  launch（B=4 时 8 launches → 2 launches）。
- 正确性：`kernel.cuda_paged_attention` 新增 grouped split batch exact 对拍：
  两个不同 kv_len/splits 序列（hpw=1）与两个同 shape 深序列（hpw=2）逐序列与
  contiguous `attention_split` 逐位一致，覆盖非法参数拒绝；`models.cuda_real_model`
  的 batch decode exact parity 走新 API；真实 27B 模型完整 ctest 57/57 通过
  （serial，203.86 s）；paged `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `50980b8`，paged config cache off，4 并发 prompt=2048 / max_new=32，
  GPU 0 上 3 次交替 A/B，tokens 一致）：总 wall 中位 3.145 s → 3.080 s（-2.05%）；
  单请求 `predicted_ms` 峰值中位 504.3 ms → 445.3 ms（-11.7%）。默认 contiguous
  路径未改。

## 验证结果（2026-12-22，paged split decode gate/q8 epilogue 融合）

- `attention_paged_split_batch` 增加可选 `gates`/`gate_stride`/`generation`：
  combine kernel 模板增加 `Gated` 分支，从 folded registers 乘 sigmoid gate、写 out，
  并按 contiguous `combine_split_head_shared<Gated=true>` 同样布局写 lane-major
  q8 workspace values/scales（共享 `q8_workspace.cuh` 的 `q8_store_block`），成功后
  `advance_q8_generation()` 返回 handle；gated 路径与 contiguous 一样限制 split <= 8
  （超限返回 Unsupported）。`attention_core_batch_paged` 在
  `grouped == 0 && deep > 0 && max_splits <= 8` 且 q8 gate 支持时走 fused path
  （Unsupported 时回退 ungated split + 单独 gate，与 contiguous batch 一致），跳过单独
  `sigmoid_mul_strided_q8` launch 并设置 `attn_activation` handle。
- 正确性：`models.cuda_real_model` 的 batch decode exact parity（depth 97/4-split，
  走 fused gate/q8 path）逐位通过；`kernel.cuda_paged_attention` 新增 gated batch
  exact parity（output/q8 values/scales 同 ungated split + `sigmoid_mul_strided_q8`
  逐位相等，含未分组/分组 shape）、非法 gate 参数与 gated split > 8 Unsupported 检查；
  真实 27B 模型完整 ctest 57/57 通过（serial，201.21 s）；paged
  `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `033a32b`，paged config，512-token prompt hit 后 decode 64 tokens，
  GPU 0 上 3 次交替 A/B，tokens 一致）：`predicted_ms` 中位 757.29 ms → 754.56 ms
  （-0.36%，噪声内；主要收益是每层少一次 gate launch，计算仍占主导）。默认
  contiguous 路径未改。

## 验证结果（2026-12-23，paged prefill interior/predicate-free key walk）

- `paged_prefill_range` 保留单次 logical-block walk，在每个 block 内把 full two-row
  tile 的 interior slots（`key <= base_keys`，两行都 causal-valid）交给
  `paged_prefill_key<..., Interior=true>`；该 key body 编译期去掉 `r < rows` 与
  `key <= base_keys + r` predicate，仍按原顺序执行同一 dot、`paged_warp_sum_pair` 和
  `softmax_update`。causal tail 与 partial one-row tile 走 guarded body；两个 slot 段
  互不相交且按 key 升序覆盖原范围，因此结果 bitwise 不变。
- 简化：4 个 review agents 后把两段独立 block walk 合并为单次 block walk（避免 tail
  block 重复读 `block_table` 与除法），用 `if constexpr (!Interior)` 共享 key body
  源码，去掉重复 empty-range guard，并复用已有 27B paired case 的 exact 断言；跳过
  把 key step 抽到共享 header（会改默认 contiguous kernel，保留本轮 A/B 稳定）与
  tail row-1 专用 body（unsplit tail 每 tile 仅 1 个 key，收益不足以增加代码/寄存器）。
- 正确性：`kernel.cuda_paged_attention` 新增 paired prefill 27B shape（96/96）与
  odd partial-tile（97/120，含 full two-row interior + 单行 tail tile）bitwise exact
  对拍；既有 prefill split exact（含 odd q_len）与 `models.cuda_real_model` 的
  contiguous bitwise parity 通过；真实 27B 模型完整 ctest 57/57 通过（serial，
  203.69 s）；paged `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `9ee7bda`，paged config，GPU 0 上 3 次交替 A/B，tokens 一致）：
  - prompt=2048, prefill_chunk=128（prefill split 路径）：`prompt_ms` 中位
    657.714 → 654.653 ms（-0.5%）；
  - prompt=4096, prefill_chunk=512（unsplit paired 路径）：`prompt_ms` 中位
    7609.042 → 7549.986 ms（-0.8%）。
  两 workload 均无 regression；默认 contiguous 路径未改。

## 验证结果（2026-12-23，fused shallow paged split-KV split+combine）

- `attention_paged_split_batch` 在 `max_splits <= kMaxWarps (8)` 且
  `heads_per_warp == 1` 时走新 kernel `attention_paged_split_combine_batch_kernel`：
  每 `(sequence, head)` 一个 `kMaxBlockThreads` block，warp s 用自己的 paged KV chunk
  计算 split s（同 `paged_attention_split_range` 的 online-softmax 顺序），把 partial
  values/stats 留在寄存器；经 overall-max barrier 后按 split weight 缩放并直接写入
  quarter 共享数组，再调用与 two-kernel 共用的 `paged_combine_final`（可选 gated
  q8 epilogue）。这样跳过 global partials 写读、shared partials staging 和第二次
  launch，key/paged addressing、split boundaries、weight 和 quarter fold 顺序不变，
  结果与 two-kernel / contiguous split 逐位一致。deeper splits 或 grouped batch
  保留 split+combine 两 kernel；dispatch 收进单一 `launch_paged_split_decode`。
- 简化：4 个 review agents 后，把 partials 改成 register-resident（减少一次 barrier
  与一块 shared buffer）、抽出 `paged_combine_final` 和 `PagedQ8HeadPointers` /
  `PagedCombineTarget` 共享地址布局、统一三张 launcher 表为一张 `PagedSplitDecode`
  表、复用 `kMaxBlockThreads`/`kMaxWarps` 常量、合并重复测试并加 partials sentinel
  检查证明 shallow 路径确实未写 scratch。跳过项：dynamic warp/quarter 数量（需保持
  8-quarter fold 顺序与 blockDim >= head_dim 的 epilogue 映射，收益小且易破坏
  bitwise）；split helper 内除法上提 host（每 warp 仅两次整数除法，非热点）；
  与 contiguous fused kernel 共享 skeleton（会把 paged addressing 带入默认
  `attention.cu`，保持默认路径不动）；允许 `partials == nullptr` 的 API 放宽（模型
  仍传 scratch，header 已注明 fused 路径不读取/写入）。
- 正确性：`kernel.cuda_paged_attention` 的 shallow serial exact case 现在断言
  `partials` sentinel 未被修改（证明 fused 路径被选中）且输出同 contiguous split
  逐位相等；既有 batch small/gated exact 对拍、deep two-kernel exact 与
  `models.cuda_real_model` 的 depth97/4-split batch + 真实 27B bitwise parity 均
  通过；完整 ctest 57/57 通过（serial，203.73 s）；paged
  `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `43d40c1`，paged config，GPU 0 上 3 次交替 A/B，tokens 一致；cold
  prefill 512/200 + 64 decode tokens）：
  - prompt=512：`predicted_ms` 中位 756.351 → 748.581 ms（-1.0%），wall
    901.995 → 894.043 ms（-0.9%），prompt_ms 中位 +0.03%（噪声）；
  - prompt=200：`predicted_ms` 中位 732.960 → 726.655 ms（-0.9%），wall
    810.776 → 804.842 ms（-0.7%），prompt_ms 中位 -0.12%（噪声）。
  两次 decode `predicted_ms` 均下降且所有 candidate reps 低于所有 base reps；
  默认 contiguous 路径未改。

## 验证结果（2026-12-23，cp.async K/V staging for paged split decode）

- `paged_attention_split_range` 改为每个 warp 用私有 double-buffer shared tile
  配合 `cp.async` 预取下一 key：`PagedKeyCursor` 按 logical block 解析一次物理
  block 地址、块内按 KV span 递增，`paged_stage_key_async` 每 lane 16-byte copy，
  `__pipeline_wait_prior(1)` + `__syncwarp()` 与 contiguous decode split 的协议一致；
  算术、key 顺序、block/slot 边界不变，结果同 contiguous/原 scalar 路径逐位一致。
  two-kernel split batch 与 shallow fused split kernel 共用该 staging（fused kernel
  的 stage 大小按 host 传入的 `max_splits` 动态分配，第一道 barrier 后 quarter
  buffers 复用 stage 内存）。`attention_paged_split(_batch)` 要求 k_pool/v_pool
  16-byte aligned（device allocation 满足；否则 Unsupported，与 contiguous split 一致）。
- 简化：4 个 review agents 后，统一 `kPagedSplitStageTile`/`kPagedSplitStageFloats`
  常量、readback 复用 `paged_load_span`、cursor 以 head-offset 后的池指针为基址并
  复用 `block_base` 计算、去掉重复 empty-range guard 与 stage 数组指针写法、把
  quarter buffers alias 到 stage 降低 fused static shared、把 alignment check 放到
  per-sequence 校验之后并更新 header 注释，补 single-sequence alignment 单测。
  跳过项：把 `stage_key_async`/`attend_range_async`/`attend_key_update` 抽到共享
  header 与 contiguous 共用（会改默认 `attention.cu`，保持默认路径不动）；为
  `Values>=7` 保留 scalar fallback（deep split 实测仍净赢 -1.9%，保留单一 staging
  路径）；range 长度 1 的 direct-load 特判（生产 split ladder 下 chunk >=4，仅测试
  边缘命中）；`cp.async.ca` inline PTX（未测，16-byte intrinsic 与 contiguous 一致）。
- 正确性：`kernel.cuda_paged_attention` 的 shallow fused sentinel exact、batch
  gated/ungated exact、deep two-kernel exact 与新增 single/batch misaligned pool
  Unsupported 检查全部通过；`models.cuda_real_model` 的真实 27B bitwise parity
  通过；完整 ctest 57/57 通过（serial，201.43 s）；paged
  `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `1b4f88a`，paged config，GPU 0 上 3 次交替 A/B，tokens 一致；cold
  prefill + 64 decode tokens）：
  - prompt=512（splits 8，shallow fused path）：`predicted_ms` 中位 747.497 →
    693.469 ms（-7.2%），wall 892.534 → 839.964 ms（-5.9%），prompt_ms +0.35%
    （噪声）；
  - prompt=200（splits 4，shallow fused path）：`predicted_ms` 中位 727.093 →
    682.610 ms（-6.1%），wall 806.336 → 761.832 ms（-5.5%），prompt_ms -0.64%；
  - prompt=1024（splits 64，two-kernel path）：`predicted_ms` 中位 702.560 →
    689.151 ms（-1.9%），wall 1009.152 → 997.765 ms（-1.1%），prompt_ms +0.61%
    （噪声）。
  三组 decode `predicted_ms` 的所有 candidate reps 均低于所有 base reps；默认
  contiguous 路径未改。

## 验证结果（2026-12-23，paged split decode deep-split gated q8 融合）

- `attention_paged_split_batch` 的 gated q8 epilogue 去掉 split <= 8 限制：
  `launch_paged_split_decode` 在 shallow ungrouped 仍走 fused kernel；其余
  `max_splits <= kMaxWarps` 走 8-warp combine，> 8 走 `kPagedDeepCombineWarps=32`
  的 32-warp combine（`paged_combine_head<..., 32, Gated=true>`，quarter fold 顺序
  与 contiguous split combine 一致），输出/q8 workspace 同 ungated split +
  `sigmoid_mul_strided_q8` 逐位一致。`attention_core_batch_paged` 的 gated 判定
  不再限制 max_splits，并清掉只写不读的 `max_splits` 计账与已不可达的
  Unsupported fallback（gated/ungated 的 Unsupported 来源相同）。默认 contiguous
  路径未改；contiguous batch twin 仍保留 <= 8 cap，输出与 paged gated 路径 bitwise
  相同。
- 简化：4 个 review agents 后抽 `launch_paged_combine_tier` 统一 gated/ungated 的
  8/32-warp dispatch 并命名 `kPagedDeepCombineWarps`；删除 paged model 的死
  `max_splits` 与死 fallback、把 `fused_gate_q8` 改名 `gated_q8`；精简 header
  contract；real-model deep parity 复用既有 `deep_pool`（17 blocks，使用其空闲 9
  个 id）与 `scratch`，unit deep gated 用 splits=37（触发 deep tier 且少 27 个空
  split warps）。跳过项：把 contiguous batch `attention_split_q8_batch` 的 <= 8
  cap 一并放开（会改默认 contiguous 路径，需额外 default-path A/B，留作后续）；
  model 测试无法通过 logits 观察 dispatch（gated/ungated 按契约 bitwise，dispatch
  覆盖由 kernel unit + 性能 A/B 提供）；抽取 real-model 测试的 chunked prefill
  helper（局部 scaffold 较短，保持测试直观）。
- 正确性：`kernel.cuda_paged_attention` 新增 deep gated batch exact 对拍
  （splits=37，触发 32-warp combine；输出、q8 values/scales 同 ungated split +
  `sigmoid_mul_strided_q8` 逐位相等）；real-model 新增 depth 1025 / 64-split batch
  decode 与 contiguous bitwise parity；既有 shallow fused/deep exact 与真实 27B
  parity 通过；完整 ctest 57/57 通过（serial，203.00 s）；paged
  `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `566f5da`，paged config，GPU 0 上 3 次交替 A/B，tokens 一致；cold
  prefill + 64 decode tokens）：
  - prompt=1024（splits 64）：`predicted_ms` 中位 687.920 → 686.539 ms（-0.2%），
    wall 992.372 → 991.522 ms（-0.1%），prompt_ms +0.34%（噪声）；
  - prompt=4096（splits 128）：`predicted_ms` 中位 711.159 → 709.317 ms（-0.3%），
    wall 2180.738 → 2173.831 ms（-0.3%），prompt_ms -0.31%（噪声）。
  两组 decode 的所有 candidate reps 均低于所有 base reps；收益来自每 layer 少一次
  gate/量化 launch，幅度有限但稳定。默认 contiguous 路径未改。

## 验证结果（2026-12-23，paged row-at-a-time walk 的 cp.async staging）

- `attention_paged_kernel`（one warp per (sequence, row, head)）是 decode depth < 32
  与“short prefill chunk at depth”的路径：q_len < 63 时 prefill split 不触发，paired
  tile 的 warp 数也不够，于是走 row-at-a-time。最常见的场景是 personal agent 多轮
  对话 prefix hit 后的短 suffix prefill（TTFT），以及 prompt 最后不足 chunk 的尾块、
  speculative verify、`/score` continuation。原实现每个 key 直接从 pool 读 K/V，没有
  任何 prefetch，在 4096 depth 上是纯 latency-bound 的串行 key walk。
- 改动：row walk 改走新 helper `paged_stream_keys<Values, Wide, Stages>`（复用
  `PagedKeyCursor` 与 `paged_stage_key_async`，每 lane 16-byte
  `__pipeline_memcpy_async`，`wait_prior(Stages-1)` + 两次 `__syncwarp` 协议，读回时按
  Wide/lane-strided 布局，step lambda 在下一次 refill 发出之后计算）。row walk 用 3 级
  stage（sweep：2 级 39.5 ms，3/4/6 级均为 38.8-38.9 ms；3 级在 head_dim 256 下每
  block 6 KB，仍能驻留 SM 上限的 32 个 one-warp block，row kernel 最多 64 registers）。
  key 顺序、dot、`warp_sum`、`softmax_update` 不变，结果逐位不变。
  `attention_paged` 的 row 分支与 `attention_paged_batch` 要求 16-byte aligned pool
  （device allocation 满足；否则 Unsupported，与 contiguous split staging 和 paged
  split 一致；paired prefill 分支不受影响）。
- 两处由测量决定的结构：split walk 保留自己的 inline cp.async 循环，不走共享
  helper（让 split 走 helper 会把 `<Values=8, HeadsPerWarp=3>` split kernel 从 96 涨到
  106 registers，驻留从 7 降到 6 blocks/SM，正是 4096+ depth decode 用的实例）；
  `paged_attention_range` 与 `paged_attention_head` 不合并（合并或把 walk inline 后
  同一 workload 测得 40.4-40.9 ms，比现结构的 39.0 ms 慢约 4.5%，属 ptxas 调度差异）。
- 简化（4 个 review agents）：新增 `paged_pools_aligned` 统一三处对齐判断，对齐检查
  下移到真正 staged 的分支，去掉 row walk 的死 `Ftz` 模板参数与默认模板参数，
  `run_paged_case`/`check_case` 一律按 bitwise 断言（去掉 opt-in 的 `exact`），
  stage 常量改名 `kPagedStageTile`/`kPagedStageFloats<Values, Stages>`，header 对齐
  说明去掉实现细节。跳过项：与 contiguous `attend_range_async`/`attend_key_update`
  合并（会改默认 `attention.cu`）；misaligned pool 改返回 Error（沿用 contiguous
  split 的 Unsupported 先例）；给 `attention_paged_prefill_split` 补 Wide float4 对齐
  检查（既有缺口，生产 pool 恒对齐）；Wide 布局省掉 `__syncwarp`（每 lane 只读自己
  拷贝的 span，但 refill 前的 WAR 依赖 cp.async 的内存模型语义，收益小，保持与
  contiguous 相同的两次 sync）；连续两个 key 的 dot 用 `paged_warp_sum_pair` 成对
  归约（保持 bitwise，可缩短串行 shuffle 链，列为后续候选）；提前一块预取
  `block_table`（每 block_tokens 个 key 一次，收益很小）；测试的 scrambled table
  helper。
- 正确性：`kernel.cuda_paged_attention` 的全部 `attention_paged` /
  `attention_paged_batch` 用例（decode 1~10 keys、prefill chunk、MHA、block size 2、
  paired 27B、odd partial tile、shared-prefix A/B、grouped decode、新增 30-token
  suffix at depth 300 的 27B shape）现在全部按 bitwise 断言通过；新增 misaligned
  pool Unsupported 检查；split kernels 的 register 用量与 `471cb9c` 完全一致；
  `models.cuda_real_model` 真实 27B bitwise parity 通过；完整 ctest 58/58 通过
  （serial，202.58 s）；paged `server_parity.py` 默认 64 与 `--prompt-tokens 512`
  均通过。
- 性能（与 `471cb9c`，paged config，prefix cache 开启，先发 P-token prompt，再发
  3 个不同 suffix 的 P+S 请求，取 hit 请求 `prompt_ms` 中位；GPU 0 上 3 次交替 A/B，
  tokens 一致）：
  - P=4096, S=32：77.305 → 39.037 ms（**-49.5%**）；
  - P=1024, S=8：29.990 → 21.553 ms（**-28.1%**）；
  - 回归检查：cold 512 + 64 decode 的 `predicted_ms` 694.656 → 693.925 ms（-0.1%）。
  同一 candidate 上 P=4096/S=32 的默认 contiguous backend 为 52.3 ms：short suffix
  hit 现在 paged 快于默认路径（zero-copy clone + staged row walk）。默认 contiguous
  路径未改。

## 验证结果（2026-12-23，row walk 两个 key 成对归约）

- 上一节的 one-key row walk helper `paged_stream_keys`（3 级 stage）改为
  `paged_stream_key_pairs`：每步从 4 级 stage 取相邻两个 key（`wait_prior(Stages-2)`
  完成最老的两个 group，两次 refill 各 commit 一个 group），奇数长度的最后一个 key
  用 `wait_prior(Stages-1)` 单独取出；两种情况走同一个 step 回调（`std::true_type`
  / `std::false_type` tag，tail 的第二个 span 只是别名、不参与计算）。row walk 把两个
  key 的 dot 放进一次 `paged_warp_sum_pair`：前 16 lane 归约第一个 key、后 16 lane
  归约第二个，各自保持 `warp_sum` 的 xor 树（第一级 `a[L] + a[L+16]` 与 `warp_sum`
  只差加数顺序，浮点加法可交换，结果逐位相同；tail 用零 partner，第一个值不受影响），
  随后仍按 key 顺序各做一次 `softmax_update`，因此与一 key 一步的 walk 逐位一致，
  同时两条 dot/shuffle 依赖链可以重叠（每对 6 条 SHFL，原来 10 条）。
- stage 与成对的贡献拆分（4096 prefix + 32 suffix hit 的 `prompt_ms`，单 server
  5 次中位）：不成对 3 级 38.9 ms / 4 级 38.8 ms；成对 3 级 38.4 ms / 4 级 35.5 ms /
  6 级 35.7 ms。单独加深 stage 或单独成对几乎无收益，成对后要有下一对完整在途
  （4 级）才见效，取 4 级（head_dim 256 下每 block 8 KB）。上一节的 3 级 / 6 KB /
  64 registers / 32 blocks 由本节取代。
- 资源：`<Values=8, Wide>` row kernel 86 registers、0 spill，occupancy API 实测每 SM
  20 个 one-warp block（原 64 registers 为 32）；`<8, lane-strided>` 70 registers，
  受 shared memory 限制约 25。row 路径的 launch 规模：prefill chunk q_len < 86 行 ×
  24 heads 每 SM 约 18 个 warp，grouped shallow decode 最多 `kBatchKernelMax` × heads，
  均低于上限；split kernels register 不变（`<8, 3>` 仍为 96）。
- 简化与跳过：4 个 review agents 后，pair/tail 合并为一个 step 回调、slot 变量改名、
  dot 循环合并、注释改写（stage 依据、实测 occupancy、`paged_warp_sum_pair` 可用于
  任意两个独立 warp sum）。跳过：把 `paged_warp_sum_pair` 与 contiguous
  `warp_sum_pair` 合并进 `reduction.cuh`（会改默认 `attention.cu`）；tail 单独保留
  `warp_sum`（多 1 条 SHFL，可忽略，换取单一回调）；把 q 的读取挪到 prologue 之后
  （短区间可省一次 L2 往返，涉及 helper 结构且之前 range/head 结构变动曾造成 ~4.5%
  波动，留作后续）；`__launch_bounds__(32, 24)` 限寄存器（当前 shape 不受
  occupancy 限制）；GQA 组内 shallow decode 共享 K/V（已在 OPEN 中按 depth < 32 跳过）。
- 正确性：全部 `attention_paged` / `attention_paged_batch` bitwise 单测（含奇数/偶数
  key 数、30-token suffix at depth 300、grouped decode）通过；`models.cuda_real_model`
  真实 27B bitwise parity 通过；完整 ctest 58/58 通过（serial，202.28 s）；paged
  `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `e370a81`，paged config，GPU 0 上 3 次交替 A/B，tokens 一致）：
  - `paged_suffix_hit-p4096-suffix32-chunk128` `prompt_ms`：39.148 → 35.724 ms
    （**-8.7%**）；
  - 1024 prefix + 8 suffix hit：21.085 → 20.187 ms（-4.3%）；
  - 回归检查：cold 512 + 64 decode 的 `predicted_ms` 694.088 → 694.505 ms（+0.1%，
    噪声；decode 走 split walk，未改）。

## 验证结果（2026-12-23，paged prefill tile walk 的 two-key ping-pong）

- 起因：`nsys` 剖析 2048-token cold prefill（chunk 128）显示 paged prefill split
  kernel 101.0 ms（GPU 总时间 713 ms 的 14.2%，最大的非 GEMM 项），contiguous
  同形 kernel 67.8 ms；unsplit 1.22 ms 对 0.75 ms。端到端 paged 646 ms 对 contiguous
  624 ms 的差距主要来自这里。
- 改动：`paged_prefill_range`（unsplit 与 split 两个 paged prefill kernel 共用）改为
  contiguous prefill split kernel 的 phased walk 形状：下一个 key 的 K/V 在当前 key
  计算前读入另一组寄存器，每次迭代处理两个 key 使两组 buffer 交替（不做
  next→current 拷贝）；interior 段（key <= base_keys，full two-row tile）走无
  predicate body；各段止于 end - 1 以免预取越界，最后一个 key 走 guarded body；
  lane-folded K/V 指针每 key 前进一行，跨 block 时从 block table 重定位（每
  block_tokens=128 个 key 一次）。key 顺序、dot、归约、`softmax_update` 不变，结果
  逐位不变（walk 形状只是性能选择；contiguous unsplit kernel 仍是 copy 式 walk，
  结果同样逐位一致）。新增 `paged_load_span_ptr`（指针形式的 span load）。
- 寄存器（ptxas，`<8,2,Wide>`）：split kernel 128 registers、28 B spill store / 32 B
  load，unsplit kernel 128 registers、96 B / 76 B（HEAD 为 128/124 且无 spill）；SASS
  显示 spill 都在 preheader、phase 过渡与最后一个 key 处，不在 interior pair loop 内。对照的 cursor
  形式（均为 split kernel 数字）：`PagedKeyCursor` 80 B spill；offset 形式 76 B spill；
  per-block segment walk（不跨 block 预取）28 B spill 但 kernel 86.0 ms；均不如现方案
  （81.7 ms）。
- Kernel 级收益（`nsys`，单次 prefill）：
  - 2048/chunk128 split kernel：101.0 → 81.7 ms（-19%，contiguous 67.8 ms）；
  - 4096/chunk512 unsplit kernel：446.3 → 321.5 ms（-28%）。
- 端到端（与 `097fb99`，paged config，GPU 0 上 3 次交替 A/B，tokens 一致，两轮）：
  - `paged_prefill-p2048-chunk128` `prompt_ms`：第一轮 646.0 → 626.9 ms（-3.0%），
    第二轮 648.7 → 639.9 ms（-1.4%；base 647.9-655.0，candidate 628.1-640.5，所有
    candidate rep 低于所有 base rep）；
  - `paged_prefill-p4096-chunk512` `prompt_ms`：第一轮 7518.7 → 7441.7 ms（-1.0%），
    第二轮 7468.8 → 7430.1 ms（-0.5%，rep 区间重叠，属噪声量级；kernel 级 -125 ms
    约占总时间 1.7%）。
- 正确性：`kernel.cuda_paged_attention` 全部 prefill/prefill split exact 用例（含
  paired 27B、odd partial tile、gated prefill split、多 block 表）bitwise 通过；
  `models.cuda_real_model` 真实 27B bitwise parity 通过；完整 ctest 58/58 通过（serial，
  202.11 s）；paged `server_parity.py --prompt-tokens 512` 通过。默认 contiguous 路径
  未改。剩余差距（split 81.7 对 67.8 ms）不在 spill（不在热循环内），静态 SASS 只能
  解释一部分：跨 block 重定位被 if-convert 成每 pair 约 9 条 predicated 指令（约 2%），
  跨 block 后第一次预取要等 block table 读回（每 128 个 key 一次）；后续可试“按 block
  内剩余 key 数跑无边界检查的 pair loop、边界 pair 单独处理”与提前一个 block 读 block
  table；ncu 评估上限约 0.7%，已跳过（见 OPEN）。per-warp cp.async staging 不适合
  prefill tile walk（block 内 8 个 warp 读同一批 K/V，私有 stage 会 8 倍重复拷贝且
  `.cg` 绕过 L1），已考虑并跳过。
- `/simplify`：采纳了 `paged_load_span_ptr` 的 Wide `static_assert`、PagedKeyCursor
  不移动、注释改写（walk 形状 vs bitwise 依据、end - 1 的原因）。跳过：四个 phase
  块折叠成 tag lambda（与 contiguous DeepWalk 同构、128-register cap 下 codegen 敏感）；
  `paged_load_span` 改为转调 `paged_load_span_ptr`（会改动其他寄存器紧张 kernel 的
  地址计算）；与 contiguous `load_span_ptr` / DeepWalk 共享（会改默认 `attention.cu`）。

## 验证结果（2026-12-23，serial paged split decode 的 gate/q8 epilogue 融合）

- 起因：采样（temperature > 0）的单请求 decode 走 `Session::step` →
  `PagedDeviceModel::decode` 的 serial 路径（greedy 走 `decode_batch_argmax`，不经这里）。
  `full_attention_block_paged` 的 split decode 仍是 ungated `attention_paged_split` 后再
  单独 launch `sigmoid_mul_strided_q8`；contiguous serial `attention_core` 早已经
  `attention_split_q8` 融合（`fused_decode_q8`），paged batch 路径也已融合。
- 改动：`attention_paged_split` 增加可选 `gate`/`gate_stride`/`generation`（与 batch
  API 同契约：gate 与 generation 必须成对给出，否则 Error），直接转发
  `attention_paged_split_batch` 的 gated path（shallow fused kernel 或 split + combine，
  任意 split 数）。`full_attention_block_paged` 在 split decode 且
  `sigmoid_mul_strided_q8_supported` 时传入 gate，成功后设置 `attn_activation` handle
  并跳过 `attention_gate_epilogue`。combine fold 与 `q8_store_block` 不变，结果与
  ungated split + `sigmoid_mul_strided_q8` 逐位相同。
- 正确性：`kernel.cuda_paged_attention` 新增 single-sequence gated split exact parity
  （shallow fused 31 keys / 8 splits；27B shape 129 keys / 64 splits：out、q8 values、
  scales 与 contiguous `attention_split` + `sigmoid_mul_strided_q8` 逐位相等）与
  gate/generation 不成对时返回 Error 的检查；`models.cuda_real_model` 新增 depth 1026
  serial decode（64-split，deep combine）bitwise parity，原有 depth 97/257 serial
  decode 也走 fused path 并逐位通过；完整 ctest 58/58 通过；paged
  `server_parity.py --prompt-tokens 512` 通过。
- 性能（与 `644a991` 对比，paged config，cold 512-token prompt，temperature 0.8 /
  seed 7 / n=1 / EOS 关闭，GPU 0 上交替 A/B，tokens 一致）：
  - decode64，3 次：`predicted_ms` 中位 771.44 → 771.23 ms（-0.03%，3/3 配对
    candidate 更快）；
  - decode128，5 次：1560.65 → 1557.93 ms（-0.17%，5/5 配对 candidate 更快，配对
    平均 -3.1 ms / -0.20%）；
  - `nsys`（decode64 单次）：1008 次 `sigmoid_mul_strided_q8_kernel`（16 层 × 63 步）
    launch 消失（-2.25 ms），fused split+combine kernel 平均 28.54 → 29.10 µs
    （+0.57 ms），GPU 净省约 1.7 ms / 64 token（约 -26 µs/token，约 0.2%），与端到端
    一致。默认 contiguous 路径未改。
- `/simplify`：采纳——`attention_gate_epilogue` 接收 `folded`/`folded_generation`，
  统一 stamp handle，paged tail 收成一次调用（fused prefill tile 也走它；`folded` 却
  未命中 handle 分支时返回 Error，避免重复 gate）；删除未使用的 `decode_batch` 参数、
  hoist `rows`；测试改用 `SplitCheck` enum 取代 `exact_split`/`gated` 两个 bool（消除
  gated 下无效的 exact 组合），hoist `per_sequence_values`，给 serial token 命名。上面的
  A/B 在 simplify 之前测量；simplify 只改 host 侧分派，launch 序列不变，最终代码重跑了
  完整 ctest 58/58 与 paged `server_parity.py --prompt-tokens 512`。跳过——改为独立的
  `attention_paged_split_q8` 入口（reviewer 意见冲突：paged header 的 batch/prefill
  split 都用可选参数，contiguous `attention_split_q8` 才是例外）；`attention_core` 改用
  同一 helper（默认路径）；`download_q8_workspace` 移入共享 fixture 并替换其他测试的
  q8 拷贝、为 gate upload 加 helper（超出本 diff，且全文件都是显式 allocate/upload）。

## 验证结果（2026-12-23，单请求 paged split decode dispatch）

- `launch_paged_split_decode` 只对 `batch_count == 1 && head_dim == 256` 的两种 shape
  自动选 paired-key walk：8 splits 的 fused kernel 用 3 stages，`heads_per_warp == 3`
  的 split kernel 用 4 stages。前者 8 个 warp 正好用满 48 KiB dynamic shared memory，
  经 barrier 后再把同一块内存给 combine maxima。每个 head 的归约树和 softmax 顺序不变。
  其余 shape 保留 double buffer。`cuobjdump` 比较指令编码：原有 136 个 kernel 均未变，
  只新增 3 个特化（fused gated / ungated 和 triple split）。不改 backend 默认值。
- H800 PCIe，Qwen3.8-27B Q4_0，基线 `86bad1c`。CUDA event 测 gated decode，7 组中位，
  单请求 544 / 4097 / 16385 keys 分别 28.22 → 23.51、29.23 → 27.01、89.80 → 85.50 µs。
  若对所有 batch 启用，4 请求 4097 keys 约 64 → 70 µs，故分派；分派后 64.12 → 63.51 µs。
  4 splits 与单 head 的 deep split 不切换，前者 128-token prompt 的 server A/B 未见收益，
  后者 1025–3840 keys 的 kernel 无收益。
- `kv_cache_bench.py bench --workload decode`，chunk 128、生成 64 tokens，3 次交替
  A/B 的 `predicted_ms` 中位：prompt 512 为 691.096 → 689.185 ms，4096 为
  709.729 → 708.724 ms，tokens 一致。端到端收益约 0.3% / 0.1%，不是 kernel 的降幅。
  `/simplify` 后收拢 host dispatch，139 个 kernel 的指令编码与测量版相同。
- `kernel.cuda_paged_attention`、`models.cuda_real_attention`、`models.cuda_real_model`
  通过。新增 517 / 4097 keys 的奇数尾块与 gated q8 exact 检查。paged `server_parity.py`
  在 512 tokens 和 `--tokens "5000,$(seq -s, 2 4096)"` 均通过。直接给 `--prompt-tokens 4096`
  会与 harness 的 deadline prompt 相同，基线和候选都因 cache hit 产生 1 个 draft 而失败；
  换首 token 保留 4K 深度，避免复用。`2..4097` 也不适用，greedy 的第 2、3 个 token
  相同，termination probe 会在第 2 个 token 停止。
- 原 prefill split 的 ncu 采样中 short scoreboard 占 36%，kernel 占 prefill 12.6%，
  隐藏 shuffle 延迟的粗上限约 4.5%。本轮未保留：交错更多独立归约（128 × 2048 从 537 → 622 µs）、
  row walk 后移 q load（973 → 984 µs）、split `cp.async.ca`（回退）、提前读 gate
  （512-token prompt 的 64-token decode 692.427 → 692.422 ms）。4-warp prefill CTA
  在 2048 / 4096 prompt 的 `prompt_ms` 分别 -0.7% / +0.8%，不切换。

## 验证结果（2026-12-23，单请求 paged decode 直写 KV pool）

- `DevicePagedState::decode_offset` 从 host block table 解析当前 KV cursor 的物理位置，
  每步只解析一次，返回值按 float 元素计，0 也是有效 offset。serial `seq == 1` 和
  greedy `decode_batch_argmax(1)` / `decode_batch(1)` 都让 `attention_project` 直接写
  pool 中该层的 K/V 行，K 的 norm + RoPE 原地执行。每步省掉 16 次 append launch，
  不改读侧 kernel。多请求、multi-token prefill 和 contiguous backend 保留原路径。
- H800 PCIe GPU 1、Qwen3.8-27B Q4_0、paged、chunk 128、cold prompt，基线 `9a6473b`。
  `kv_cache_bench.py bench --workload decode --max-new-tokens 64`，3 次交替 A/B，
  `/simplify` 后串行与 batch 共用 `AttentionKvTarget`，复测 greedy `predicted_ms` 中位：
  512 tokens 691.512 → 690.248 ms，4096 tokens 710.335 → 709.014 ms，5/6 配对更快。
  合并 helper 前分别为 691.121 → 689.665 ms、709.480 → 707.773 ms，6/6 配对更快。
  合并前的 sampling（512 tokens、temperature 0.8、
  seed 7、EOS 关闭、生成 128 tokens）5 次交替，1553.475 → 1552.508 ms，只有 2/5
  配对更快，不主张稳定提速。所有 A/B tokens 相同。
- 未保留 multi-token 直写：曾在写区间物理连续时跳过 staging，碎片化时回退。3 次交替
  A/B 的 `prompt_ms` 中位，2048 tokens 636.792 → 636.658 ms，4096 tokens
  1404.742 → 1407.109 ms；未见稳定收益，不引入跨 block 的分派和扫描。
- `kernel.cuda_paged_attention`、`models.cuda_attention_block`、`models.cuda_real_attention`
  和 `models.cuda_real_model` 通过，覆盖非零 physical block、跨页首行、offset 0、
  单请求不分配 batch K/V staging 和 contiguous logits bitwise parity。paged
  `server_parity.py --prompt-tokens 512` 及 `offload_parity.py --paged --async-offload
  --idle-prefetch` 通过。

## 验证结果（2026-12-23，单请求 paged decode 复用 prefill workspace）

- `DeviceModel::load` 默认请求 `CUDA_MODULE_LOADING=EAGER`。不为 fused kernel 额外
  launch，也不在 prompt-end 给每个 session 预留 split scratch：greedy server 走
  `decode_batch_argmax(1)`，原本使用 driver 的 `DeviceBatchState`，不会用到 serial
  `forward` 预留的 buffer。此前直接预留的 smoke 回退见上文。
- 单请求 paged batch 在进入 layer loop 前选择 workspace，serial 与 batch 均以
  `can_reuse_prefill_for_decode` 检查容量。prefill 与 decode 串行使用同一 stream，
  partials 不跨调用存活。够用就复用 session 的 `prefill_partials`，单请求 batch
  也复用该 session 的 attention、GDN 和 MLP workspace（不是跨 session 共享 recurrent
  state）。不为 decode 扩容 `prefill_partials`，容量不足时按原路径分配。GDN、MLP 的
  `reserve` 保持 grow-only；成功跑过 split prefill 的 session 已能容纳至少一行。
  多请求与 contiguous backend 保持原路径。
- 27B 每个命中的冷 workspace 少申请 `24 × 128 × (256 + 2) × 4 = 3,170,304` B
  （3.02 MiB）的 split scratch，greedy 还跳过 batch attention / GDN / MLP 各 5 / 8 / 3
  个 buffer 分配。已分配的 batch scratch 不释放；这不是每次请求都能累加的显存节省。
- 未保留另一版：允许单请求 shallow fused kernel 传空 partials。512 prompt 的 greedy
  生成 2 tokens，`predicted_ms` 中位 12.098 → 12.351，生成 64 tokens 689.060 →
  688.980。没有稳定提速，且对 deep split 无效，保留原 kernel API 与校验。
- 只复用 attention 的版本，512 / 4096 prompt 的首次 greedy decode 在 6 组配对里都略慢，
  `predicted_ms` 中位分别 +0.096 / +0.020 ms。因 GDN 与 MLP 也有空闲的同形 workspace，
  改为一起复用，避免在首次 decode 时申请另一组 buffer。
- 最终版与 `74ac581` 在 H800 PCIe GPU 1、Qwen3.8-27B Q4_0、chunk 128、cache off
  下做 3 次交替 A/B，每次重启 server，greedy tokens 均相同。512 / 4096 prompt 生成
  2 tokens（首 token 来自 prefill，只有一步 decode），`predicted_ms` 中位分别为
  12.286 → 12.094 / 12.151 → 12.118，`prompt_ms + predicted_ms` 中位分别为
  158.330 → 154.628 / 1414.467 → 1417.232。生成 64 tokens 的 `predicted_ms` 中位
  691.688 → 691.745 / 710.249 → 709.698。按减少重复分配保留，不主张稳定的延迟收益。
- 7 项 CUDA 定向测试、paged `server_parity.py --prompt-tokens 512` 和
  `offload_parity.py --paged --async-offload --idle-prefetch` 通过。`models.cuda_real_model`
  覆盖无 prefill scratch 的回退、单请求 argmax、deep split 复用及 contiguous logits
  bitwise parity。`/simplify` 后复测该项通过，server `.text` 与 `.nv_fatbin` 和测量版
  逐字节一致。保留单处 dispatch：`paged_offset` 仅在 paged 且 `batch == 1` 时赋值，
  同时约束直写和 workspace 复用；将 27B 每步一次的 geometry 计算提前供两处共用。

## 验证结果（2026-12-23，mixed-representation clone）

- `DeviceModel::clone_state` 按 source 和 destination 各自的 binding 分派。destination
  由 caller 预先创建；需要 paged 时先绑定 pool 和可覆盖 source 的 block table。
  paged → contiguous 直接 gather 到目标 K/V，contiguous → paged 直接 append 到目标
  pool，只复制 `[0, length)`。不经 host image，不分配中转 KV，空序列不发 kernel。
- 两轮遍历分别用于准备和复制：先验证 dense source 所有 attention 层的维度、容量和
  buffer 大小，或为 dense destination 预留空间，再在同一个 `DeferSync` 下提交所有
  gather 或 append。和同格式 clone 一样，失败时 caller 丢弃 destination，不承诺回滚
  已分配的 buffer。GDN、MTP draft KV、last hidden 与 counters 沿用原复制逻辑。
  `PagedDeviceModel` 的同 pool full-block 共享、snapshot restore 限制和默认 backend 不变。
- H800 PCIe GPU 1、27B Q4_0：`models.cuda_real_model` 在非连续 block table、11 行
  KV（含 partial tail）上做 paged → contiguous → paged round trip，先比较 MTP 再比较
  主模型 decode，与原 state 的 logits 逐位相同。另覆盖空序列、缺失 dense KV、短 table
  被拒后扩容重试、paged destination 不重复分配 dense KV。
- 5 项定向 ctest 通过。`server_parity.py --prompt-tokens 512` 在两个 backend 上均通过，
  验证原有同格式 serving 路径；跨格式复制由上面的 CUDA 模型测试直接覆盖。

## 验证结果（2026-12-23，mixed paged/contiguous decode batch）

- mixed batch 在 host 侧按 KV layout 稳定分组：contiguous 在前，paged 在后，保留原输入行号。
  每个 full-attention 层按 KV layout 调用两个 group core，分别写入同一 workspace 的
  两段。Q/K/V 和输出投影、GDN、MLP、lm_head 仍按整批执行，不拆成两次模型调用。
- 单个 group 生成的 q8 activation 只覆盖部分行，因此 mixed 路径禁用 gate → `wo`
  的 q8 handoff，由 `wo` 对整批重新量化。同格式 batch 保留原路径，包括单请求
  paged KV 直写。输出只做一次 D2H；logits 在 host 原地恢复行序，argmax ids 按原行号写回。
- `models.cuda_real_model` 用 27B Q4_0 对拍四条不同长度的序列，连续执行 logits、
  argmax、logits，覆盖交错和已分组的输入；各行 logits 和 ids 与 serial decode 完全一致，
  state 长度和 group 调用次数符合预期。不同 pool 或 block table 覆盖不足在执行前拒绝，
  state 长度和 `failed` 标志不变。
- H800 PCIe GPU 1 上 8 项定向 ctest 通过。`server_parity.py --prompt-tokens 512` 在两个
  backend 上均通过。server 仍按配置使用单一 backend，mixed batch 由模型测试直接覆盖。

## 验证结果（2026-12-23，GDN recurrent state sharing）

- CUDA `DeviceModel::clone_state` 按层共享 conv window 和 recurrent matrix，覆盖
  contiguous、paged 和跨格式 clone。仅共享来自同一 state 的精确边界，不按 token
  回退，也不凭部分 KV 命中推断 GDN state。27B 的 48 层合计 151.5 MiB（matrix
  144 MiB、window 7.5 MiB），只读 clone 不分配这部分 device buffer。独立推进后的
  分支仍各需完整 state，`kv_budget` 继续按每个活跃 sequence 的最坏情况预留，
  不将暂时共享折算成额外并发；不同位置 checkpoint 的预算策略仍见 25 OPEN。
- 唯一 owner 继续原地更新。共享时只复制 window，首个 `gdn_scan` / `gdn_scan_batch`
  从共享 matrix 读、写入私有 matrix，后续 token 读取自己的结果。每个分支持有旧
  state 到 scan 提交后才释放，防止同一 batch 的最后一个 sibling 提前原地写入。
  device 释放沿用默认 stream 的 `cudaFreeAsync` 或同步回退。speculative snapshot
  仍独立保存；restore 和 host reload 覆盖私有 buffer，不写入共享副本。
- `kernel.cuda_gdn_step` 对比原地和独立输入的多 token scan，验证输出、最终 state
  完全一致且输入不变。`models.cuda_real_model` 检查每层实际 buffer 地址、源先释放、
  MTP、restore、同批两个分支写入不同 token 的 logits 与独立 serial decode 一致。
- CUDA ctest 58/58。两个 backend 的 `server_parity.py --prompt-tokens 512`、
  `offload_parity.py --async-offload --idle-prefetch` 以及默认 backend 的
  `prefix_checkpoint_parity.py` 均通过。
- H800 PCIe GPU 1、27B Q4_0、`prefill_chunk=128`，对 `dab46ca` 做 3 轮交替 A/B，
  下表为中位数。4096-token exact hit 每轮每种长度 7 次，suffix hit 每轮用 5 个不同的
  96-token 后缀；均校验 `cache_n` 和生成 tokens。单 token 直接由缓存 logits 采样，
  两 token 才包括首次写入。replay 为 4 session × 4 轮，512 共享前缀、每轮追加 128、
  idle 关闭。c8 burst 为 8 条独立 512+32 请求，cache off。

| metric | contiguous_snapshot | paged_radix |
|---|---:|---:|
| exact hit 1 token `prompt_ms` | 0.478 → 0.203 | 0.601 → 0.126 |
| exact hit 1 token wall ms | 1.483 → 1.084 | 1.637 → 1.131 |
| exact hit 2 tokens wall ms | 13.014 → 12.694 | 12.449 → 12.298 |
| exact hit 16 tokens wall ms | 171.449 → 170.569 | 170.762 → 170.713 |
| suffix hit wall ms | 52.945 → 52.309 | 52.993 → 51.784 |
| session replay s | 0.9733 → 0.9597 | 0.9810 → 0.9641 |
| c8 req/s | 4.510 → 4.508 | 4.484 → 4.481 |
| cold 512+64 `predicted_ms` | 703.455 → 703.596 | 700.122 → 699.552 |

只把完整复制推迟到首次写入的初版，paged exact hit 2 tokens 的 `predicted_ms`
增加约 0.35 ms；改为 scan 直接读取后，增量为 0.145 ms（11.081 → 11.226），
端到端 wall 降低 1.21%。engine smoke 另跑 3 轮交替 A/B（每轮 3 reps）：ctx-128 的
prefill / decode 耗时变化 +0.15% / -0.13%，ctx-1024 为 -0.26% / +0.24%，峰值显存不变。
保留并自动启用直接读取版本。收益主要在 clone 和短请求，c8 与长 decode 变化接近噪声。

## OPEN

- block size（与 `kKvBlockTokens`/chunk 对齐）与 partial block 是否共享；leaf 顺序已用
  `std::set` 按 recency 维护，cap 仍独立于 pool sizes，cache 持有引用会计入 admission；
  stage 3 admission 何时调用 `reclaim()` / 预留多少 pool headroom 仍需按预算决定。
- paged 算子组当前保留为独立于现有 `attention` 算子的原型（内部 single prefill 与
  grouped decode 已用 descriptor 统一；writer 的 single chunk 与 grouped decode 也已
  统一）；模型层 `full_attention_block_paged` 仍复制连续 block 的 pipeline 而非把 KV
  addressing 抽成 `attention_core` 的统一 seam，后续接线需要决定合并 funnel 还是保留
  并行路径。
- paged attention 性能 follow-up（lossless common opt 剩余的已识别方向）：
  - paged prefill unsplit/split 已有 Rows=2 + GQA HeadsPerWarp 配对与
    interior/predicate-free 快路径（full two-row tile 的 key <= base_keys 段走无
    row/causal predicate 的 key body，causal tail 仍走 guarded body，单次 block walk），
    split-KV decode 已有 GQA grouping 与 occupancy gate、split combine 并行化，以及
    per-warp shared tile 的 cp.async K/V staging（decode split 与 fused shallow
    split 双缓冲，prompt512 decode64 `predicted_ms` -7.2%；row-at-a-time kernel
    三级，short suffix hit -28%~-50%，见上文 2026-12-23 validation）；paired prefill
    tile walk 已改为 contiguous 同款 two-key ping-pong register double buffer（见上文
    2026-12-23 validation，prefill split kernel 101 → 81.7 ms，仍比 contiguous 的
    67.8 ms 慢；spill 不在热循环内，剩余差距主要来自跨 block 重定位的 predicated
    指令与 block table 依赖）；per-warp cp.async staging
    不适合 prefill tile walk（block 内 8 个 warp 读同一批 K/V，私有 stage 会 8 倍
    重复拷贝并绕过 L1），已考虑并跳过；row walk 已改为每步两个 key 成对归约；
  - shallow grouped paged decode（`attention_paged_batch` / `attention_paged_kernel`
    `q_len=1`）的 shared-KV q-head grouping：已考虑并跳过。该路径只在 decode depth
    < `kDecodeSplitMinKeys`（32 keys）时使用，每个 warp 最多走 31 个 key，grouping
    只会把 per-sequence warp 数从 24 减到 12，K/V 流量本就很小；contiguous batch
    也不分组，收益可忽略；
  - paged split decode 的 shallow ungrouped（max_splits <= 8 && HeadsPerWarp == 1）
    已融合为 per-(seq,head) 单 kernel（register-resident partial + `paged_combine_final`
    + 可选 gate/q8，结果同 two-kernel/contiguous bitwise）；更深 splits 或 grouped
    batch 仍是 split+combine 两 kernel，但 gated q8 epilogue 已支持任意 split 数
    （> 8 用 32-warp combine；contiguous batch twin 仍保留 <= 8 cap，默认路径未动，
    数值逐位相同）；prefill split 的 gate/f16 与 split decode 的 gate/q8 epilogue
    均已融合（batch 与 serial `full_attention_block_paged` 都已接线，serial 见上文
    2026-12-23 validation）；`attention_core_batch_paged` 的 deep decode 已改为 grouped
    split/combine 各一次 launch（结果同 contiguous bitwise）；
  - next-key double-buffer prefetch 第一次在 paged prefill paired kernel 尝试时
    （每 key 拷贝 next→current）实测 2048/chunk128 +2.2%、4096/chunk512 +1.0% 回退；
    改为 contiguous 的 two-key ping-pong 后转为收益（见上文 2026-12-23 validation）；
    interior/predicate-free 快路径已完成。
  - 2026-12-23 盘点的 6 项 lossless 候选已评估，prompt-end 预热以复用 prefill
    workspace 替代，见上文验证。
  - 明确不做（2026-12-23 盘点）：用 `PagedRadixCache` 接管 serving 的前缀 hit 路径（不加 switch，default 不变）。理由：radix 命中只在 128 对齐的边界；同一个 2000-token 共享前缀上，它的上界是 `prefix_checkpoint_tokens=128` 的 1920 对齐点（steady prompt_ms 87.1 ms），而 `shared_prefix_snapshot` 在精确边界 2000 命中（41.5 ms），radix 被支配。GDN 状态不能回退，hit 边界仍需要 GDN 快照；KV 共享已由 checkpoint/snapshot 的 clone 路径覆盖（代码结构推断，未单独测量）。
  - 明确不做（已考虑并跳过）：prefill walk 的 block 边界 pair loop（warp stall 采样中 branch resolving
    5.5%，kernel 占 prefill 12.6%（81.7 / 646 ms），同口径上限约 0.7% 端到端，ncu 评估后不
    实施）；grouped multi-row prefill writer（interleave driver 逐条执行 prefill
    chunk，multi-prefill group 也一次一个 chunk，没有 caller）；`PagedDeviceModel`
    block table 的异步增量上传（capacity 已预留，增长时只同步上传新增 block id，每
    128 token 一次 4 B H2D，可忽略）；contiguous batch q8 的 <= 8 split cap 与和
    contiguous `attention.cu` 共享 walk helper（都会改默认路径）；
    `attention_core_batch_paged` 在 batch 含 shallow row（context < 32 keys）时整批
    回退 ungated + f32 `sigmoid_mul_strided`（gated q8 需要每个 row 都填 q8；只在含
    极短 context 的 batch 出现，收益可忽略）。
- `DevicePagedKvPool` 与 paged serial `DeviceModel::forward`/`decode`、homogeneous paged
  grouped decode、paged MTP/speculative/snapshot、clone/offload/reload 与
  `update_paged_kv_table` 已接线；`PagedDeviceModel` wrapper 已接入 server，且
  clone_state 通过 `scheduler::BlockManager` 共享 full blocks（partial tail 新分配并复制）。
  `PagedRadixCache` 的 probe/take/insert 不接管 serving（理由见上）；server admission BlockManager 与 wrapper
  manager 的合并、scheduler `BlockTable`/reclaim 对接仍未实现。`update_paged_kv_table` 保持 prefix
  mapping 不变并增删 tail；后续 serving 需要与 scheduler `BlockTable`/reclaim 对接及
  可能的异步增量上传、pool 生命周期约束。MTP draft KV 仍是 per-sequence contiguous，
  后续如需完全 paged MTP 需要扩展 pool/table/budget。共享 full blocks 逻辑上不可变；
  若未来对共享 state 调用 restore_state 回退到共享 prefix 内部后再 forward 写回，
  需要先拆分/COW，当前 serving 路径不使用这种回退写模式。
- “统一 backend 接口”落在 scheduler/serving 的哪一侧，避免 `PrefillCache` 与 paged
  backend 分叉。
