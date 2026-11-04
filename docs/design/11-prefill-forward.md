# 11 — forward：prefill + decode

## Context

[10](10-weight-binding.md) 已经能一次绑定一个 block 的权重（所有 block 矩阵都是
quantized view，norm/小向量为 f32）。现在需要端到端路径：把 token IDs 变成 logits，
并支持 decode；验证 embedding、64 个 block 的组装、final RMSNorm、lm_head，以及
full-attention KV cache 与 GDN recurrent state 的跨 token 延续。

MVP 仍然是 CPU reference：没有 paged KV、没有 continuous batching、没有 sampler /
tokenizer。decode 已可用，但每次 forward 仍要绑定 64 个 block 并逐 block dequantize。

## Decision

### 1. 接口

`inference/models/qwen3.8-27b/model.{h,cpp}`：

```cpp
struct LayerState {
    FullAttentionState attention;  // full-attention layers
    GdnState gdn;                  // GDN layers
};
struct ModelState {
    std::vector<LayerState> layers;
    int length = 0;                // tokens already processed

    // MTP draft head：自己的 KV cache 只装 draft token，所以 mtp_length 可以与
    // length 不同；last_hidden 是最后一个 token 的 h_nextn（output norm 之后），
    // 只由产出 logits 的 forward/decode 刷新。
    LayerState mtp;
    int mtp_length = 0;
    std::vector<float> last_hidden;
    int last_hidden_position = -1;
};

// 一个完整 block：attention 或 GDN，然后 SwiGLU MLP。position 是 x[0] 的绝对
// RoPE position（负数表示用 past）；MTP 用它把 RoPE position 与 KV slot 分开。
void run_layer(const Config& config, const BlockWeights& weights, const float* x, int seq,
               int past, LayerState& state, float* scratch, float* out,
               int position = -1);

class Model {
public:
    static std::optional<Model> load(const loader::GgufModel& model,
                                     const loader::MappedFile& file,
                                     std::string* error = nullptr);
    ModelState new_state() const;

    // logits 有 vocab_size 个 float，只写最后一个 token 的 logits；logits 可以为
    // nullptr（中间 chunk 跳过 final norm + lm_head）。
    // stateless：从 position 0 跑完整 prompt，逐层释放 state。
    bool forward(const std::int32_t* tokens, int seq, float* logits,
                 std::string* error = nullptr) const;
    // stateful：把 seq 个 token 追加到 state；位置从 state->length 继续。
    bool forward(const std::int32_t* tokens, int seq, ModelState* state, float* logits,
                 std::string* error = nullptr) const;
    bool decode(std::int32_t token, ModelState* state, float* logits,
                std::string* error = nullptr) const;
    // 一步 MTP draft：用最后一个 token 的 h_nextn 与下一个 token 产出再下一个
    // token 的分布；draft 不改变主 state。
    bool mtp_decode(std::int32_t token, ModelState* state, float* logits,
                    std::string* error = nullptr) const;
    const Config& config() const;
};
```

`Model` 持有 `GgufModel` / `MappedFile` 的指针，二者必须比 `Model` 活得久。
copy 删除，move 保留；`ModelState` 属于一条 sequence，
`length` 是唯一的位置来源。

### 2. load：model-level tensors 与 block plans

`resolve_model` 校验并解析：

| tensor | shape（GGUF order） | 处理 |
|---|---|---|
| `token_embd.weight` | `[hidden, vocab]` | 留在 mmap；load 时缓存 `{data, type}` view |
| `output_norm.weight` | `[hidden]` | 物化为 f32 |
| `output.weight` | `[hidden, vocab]` | 保留 quantized view；lm_head 用 typed `linear` 逐 block dequantize |

embedding table 与 lm_head 都不整体 dequantize。lm_head 的 5.1 GB f32 常驻已取消：
`Model::run` 用 typed `linear` 逐 block dequantize 并累加，不保留 f32 行或矩阵。
tied embedding（缺 `output.weight`）暂不支持。

> 2026-10-26：本文件早先的「load 时物化 f32 lm_head」决定已反转为 quantized view，
> 记录见 [13](13-lm-head-quantized.md)。

load 还会：

- 用 `resolve_block` 对全部主层做 metadata-only 校验，并缓存 64 份 `BlockTensors` plan；
  所有 tensor 的 name/shape/type 在 load 期校验完，embedding 与 lm_head 的 mmap bounds
  也在 load 期校验，block payload（含所有 matrix view）的 bounds 在逐层 bind 时校验。
- 缓存 embedding 与 lm_head 的 mmap `MatrixView`，forward 只按 row/block 读取。
- `nextn_predict_layers > 0` 时用 `bind_mtp` 绑定 MTP 层（见 [10](10-weight-binding.md)
  §3）；MTP 权重只物化三个 `[hidden]` norm，其余保持 view。

### 3. forward：流式组装

1. 每个 token 调用 `kernel::embedding_lookup` 写入 `[seq, hidden]`；越界 token 与
   `state->length + seq > context_length` 直接报错。
2. 对 `layer = 0 .. blocks-1`：
   - `bind_block_into` 绑定该层所有矩阵的 `MatrixView`，并把 norm/小向量
     dequantize 进一个**复用的** `BlockWeights`；
   - `run_layer` 先做 attention 或 GDN 写 `scratch`，再做 SwiGLU MLP 写回 `current`；
   - 进入下一层。
3. `state->length += seq`；取最后一个 token 的 hidden，`rms_norm` + `output_norm`。
4. `linear`（lm_head 的 quantized weight，per-block dequantize + f32 dot），写
   `vocab_size` 个 logits。

`current` / `scratch` 两个 `[seq, hidden]` buffer 交替使用；MLP 读 `scratch` 写
`current`。主层的位置唯一来源是 `state->length`：token t 的 RoPE position =
`past + t`，block 不维护独立的 positions 数组。MTP draft 是唯一例外：KV slot 用
`state->mtp_length`，RoPE 用 `state->length`，两者通过 `run_layer` 的 `position`
参数分开。stateless `forward` 也走 stateful 路径，但在每层
返回后立即 swap 掉该层的 KV/GDN state，因此一次 prefill 只保留当前层的 cache；只有
stateful 调用跨 token 保留全部 cache。

### 4. decode / KV cache

**Full attention（16 层）**：

`FullAttentionState` 持有 dense KV cache `[tokens, kv_heads, head_dim]`，k/v 分开，
外加一块 `tokens` floats 的 attention scratch。`full_attention_block` 接收 `past`，
把当前 chunk 的 K/V 写到 cache 的 `[past, past+seq)`，然后用
`kernel::attention(q_len=seq, kv_len=past+seq)` 做 causal GQA；causal offset 天然等于
`past`。单层每 token 的 cache 是 `2 × 4 × 256 × 4 B = 8 KiB`，16 层共
**128 KiB/token**；262144 context nominal 为 **32 GiB = 34.36 GB**。`std::vector`
capacity 可能上浮到 2×，worst-case 约 64 GiB。

**GDN（48 层）**：

`GdnState` 持有 conv ring `[conv_kernel, conv_channels]` 与 delta-rule recurrent
state `[n_v_heads, key_dim, value_dim]`。`gdn_block` 接收 `past`，环下标为
`(past + t) % conv_kernel`，recurrent state 原地更新。GDN 与 context 长度无关：
48 层合计约 151 MB state + 8 MB window ≈ 159 MB。

**State 规则**：

- `ModelState.length` 是唯一的位置来源；block 不存 length。
- block 必须接收一个 state 引用，没有 `nullptr`/局部 cache 的第二条路径。
- `new_state()` 返回空 cache/state；第一次 forward 分配并清零。
- stateless `forward` 逐层释放 state；stateful `forward` / `decode` 保留全部层。
- decode 与 prefill 的数学路径相同：`(1 token + cache)`、token-by-token、以及
  chunked `2 + 1` / `2 + 2` 都必须与整段 prefill 的最后一个 token 一致；测试对
  synthetic model 断言 exact equality。
- 中间 chunk 传 `logits == nullptr`，跳过 final norm + lm_head；只有最后一个 chunk
  才跑 quantized lm_head（head 是 mmap 上的 quantized view，见 13）。
- `ModelState` 只应由 `Model::new_state()` 创建；字段是 public 以便测试与未来 runtime，
  调用方不应手工修改 `length` 或 layer 数。
- `Model::save_state` / `restore_state` 是 speculative rollback 的原语：attention 与
  MTP 的 KV 按绝对位置写，restore 只回退 `length` / `mtp_length`（多出的行由下一次
  forward 覆盖）；GDN 的 recurrent state 与 conv ring 原地更新，save 时整体复制；
  `last_hidden` / position stamp 一并恢复（`mtp_decode` 依赖它）。snapshot 只能
  restore 回保存它的同一个 `ModelState`；restore 只能回退，不能前进；层数不一致时
  拒绝。调用方复用同一个 `ModelSnapshot` 缓冲（27B 约 159 MB GDN state），避免每次
  save 重新分配。CUDA `DeviceModel` 提供同名原语：GDN window/recurrent 用 D2D copy，
  attention/MTP KV 回退 counter；h_nextn 只在 position stamp 有效时从 `hidden_b`
  复制 `hidden` 个 float，restore 回滚 stamp。真实 27B 上 CPU 与 CUDA 的
  save→decode→restore→重放同一 token 的 logits 都 bitwise 相同。
- forward 失败后 state 内容不保证可继续使用；调用方应丢弃。

**MTP draft head（layer 64）**：

`Model::mtp_decode(token, state, logits)` 走一步 draft：输入是主模型最后一个 token 的
`h_nextn`（**output norm 之后**的 hidden，与 reference 的 `t_h_nextn` 对齐）和
`token`（尚未喂给主模型的下一个 token），输出再下一个 token 的分布：

```text
concat(rms_norm(embed(token), enorm), rms_norm(h_nextn, hnorm)) -> eh_proj
  -> full-attention block（MTP 自己的 KV cache） -> SwiGLU
  -> shared_head_norm -> 主模型 lm_head
```

RoPE 位置用 `state->length`（token 将要占据的主序列位置），KV slot 用
`state->mtp_length`（draft-only cache）；两者通过 `run_layer` /
`full_attention_block` 的 `position` 参数分开。draft 不改变主 state；accept/rollback
由调用方负责。真实 27B 上单步 draft 的 8 步 greedy 命中为 5/8（prompt `0,1`，只作
smoke 检查）。CUDA `DeviceModel::mtp_decode` 走同一条路径（device 权重、state 与
draft KV cache）；真实 27B 上 CPU↔CUDA 的 MTP logits max_abs 0.054，与 decode 的
state 继承误差同量级。MTP cache 的 rollback 由 restore 回退 `mtp_length` 实现。

**Greedy speculative step**：`Model::speculative_step` 用当前 logits 取 `next`，MTP 从
`h_nextn` 与 `next` 草拟一个 token，然后一次 `forward_all_logits` 处理
`[next, draft]`（两行 logits）。draft 与主模型在下一位置的 argmax 一致则接受；否则
restore snapshot 并重放 `[next, main]`。两条路径都前进 2 个 token，主 state 与普通
两次 decode 完全一致。CPU `Model` 与 CUDA `DeviceModel` 都有这个 step（device 用
`forward_all_logits` 的 [2, vocab] logits）；synthetic（CPU）与真实 27B 上都断言
greedy 序列逐 token 相同；结束 logits 在 CPU 上逐 bit 相同，CUDA 上 max_abs ~4e-6
（2-token verify tile 的 rounding 与两次单 token launch 不同）；真实 27B 的 8-token
smoke 在两个后端都接受 2/4 个 draft（样本很小，只作布线检查）。

CLI `--speculative` 走 `generate_speculative`（greedy-only，拒绝 sampler/penalties），
`--benchmark --speculative` 直接计时 spec step。真实 27B CUDA、128-token prompt、
16 decode tokens 实测：**plain 48.9 t/s vs speculative 31.8 t/s**（decode_s 0.327 vs
0.503，接受 2/8 drafts；这组数字是 plain decode 走 f32 lane path 时的，当前 plain
decode 已因 Q4_0 dp4a 提升到 61.3 t/s，speculative 未重测）。加入 2-token linear tile 后，2-token verify 从 ~42 ms 降到
**33 ms**（1-token decode 为 21 ms），但一个 spec step 仍约 63 ms：save 0.57 ms +
draft ~2 ms + verify 33 ms + rejection（75%）时 restore + replay 33 ms。即使按 62%
接受率（另一个 prompt 的 CPU 观测）算，重放成本也让它只有 ~24 ms/token，仍慢于
plain 的 20.4 ms/token。即使 100% 接受，step = 0.57 + 2 + 33 ≈ 35.6 ms / 2 tokens
= 17.8 ms/token，也只有 ~1.15x（break-even 接受率 ≈84%）。结论：MTP speculative
目前**不划算**，瓶颈是 rejection replay、接受率与 K=1 verify 的固定成本，而不是
weight 重读；`--speculative` 保持 experimental，K>1/per-token rollback 暂不投入。这里的
"greedy" 是 **raw argmax**：不走 sampler、不含 repetition penalties，也不处理 EOS
（driver 的职责）；K=1，K>1 需要 MTP 自己的 hidden 链式输入，见 OPEN。测试还比较
speculative 结束后的 logits 与 plain decode：CPU 逐 bit 相同；CUDA 的 parity
contract 是 **greedy token 相等**，final logits 用 0.3/0.2 tolerance。Q4_0 activation
量化把 2-token verify 与两次单 token decode 的 rounding 差异放大到实测 ~0.17：
quantize 按 32-element block 独立，所以 linear 结果与 launch 形状无关，但周边
attention/GDN state 的 f32 rounding 会让某些元素跨过 q8 block scale。长 context 下
plain decode（seq=1、total≥64）走 split-KV attention 而 2-token verify 不走，是另一个
divergence 来源。


### 5. 实测

真实 Qwen3.8-27B Q4_0：

```text
单次 forward，seq=1（CLI prompt 1 token，first-token）：1.2 s，peak RSS 14.8 GB
单次 forward，seq=4（4-token logits dump）：1.7 s，peak RSS 14.65 GB
匿名内存峰值约 66 MiB（BlockWeights 小向量 + state + activation buffers）
其余约为 mmap file-backed pages，可回收
```

所有 block 矩阵（FFN、attention、GDN）都保持 quantized view；每个矩阵对 `[seq, in]`
一次调用 batched typed linear，每个 weight block 只 dequantize 一次并复用到 ≤8 个
sequence rows，因此 logits 与 f32 materialization 路径 bitwise 相同。相比最初的
f32 block 版本（seq=1 27.0 s / seq=4 52.4 s），quantized view 把串行路径降到
23.3 s / 45.3 s，RSS 少约 1.9 GB；[17](17-parallel-linear.md) 的 CPU row-parallel
linear（128 total threads）再把两档压到 1.2 s / 1.7 s（约 20x / 27x），logits bitwise
不变。逐 token 调 typed linear 的中间版本在 seq=4 退化到 70.8 s，已被 batched 路径
取代（见 [14](14-block-quantized-views.md)）。

lm_head 单独 warm 重复测量（Q4_0 `[248320, 5120]`，单核 EPYC 9534，串行路径）：
quantized per-block dequantize 0.95 s/forward；同一权重常驻 f32 时 0.43 s/forward。
并行后该测量只保留作 head 路径的历史对照；端到端数字以本节为准。

每次 forward 仍要逐 block dequantize 所有矩阵；CPU 并行让 reference 可服务，但最终
吞吐仍要靠 CUDA backend。复用的 `BlockWeights` 只保留小向量，不再有 per-layer f32
权重副本。

End-to-end last-token parity 由
[`benchmark/compare_logits.sh`](../../benchmark/compare_logits.sh) 驱动；基线数字、top-1
margin 与默认容差在 [09](09-benchmark-tool.md) §6 维护。

## Tradeoffs

- Full-attention KV cache 随 context 线性增长：128 KiB/token，262144 context nominal
  32 GiB（34.36 GB），vector capacity worst-case ~64 GiB。这是 dense、per-layer 的
  cache，没有 paged block manager 或 eviction。
- GDN state 固定约 159 MB；这是 GDN 相对 full attention 的长上下文优势。
- decode 每次 forward 仍要逐 block dequantize 所有矩阵并完成 block compute（first-token
  seq=1 约 1.2 s，CPU pool）；长 context decode 的 attention 仍串行，见 17。
  CUDA backend 才是下一步吞吐路径。
- CPU thread pool 是进程级全局状态；多个 Session/进程同时推进会 oversubscribe（见 17）。
- stateless prefill 逐层释放 cache，峰值只保留当前层；stateful decode 保留全部层。
- 所有 block matrix 的 `MatrixView` 都是 non-owning：`MappedFile` 必须比 `Model`
  活得久（见 14、15）。
- 中间 chunk 传 `logits == nullptr` 可跳过 lm_head；lm_head 保持 quantized，每 forward
  逐 block dequantize，无额外常驻（见 13）。
- 没有 batching、paged KV、prefix cache；`ModelState` 只服务一条 sequence。
- block 函数在配置/权重不变量被破坏时抛异常（binding 已排除这些情况）；
  `Model::forward` 的 bool + `error` 契约只覆盖运行时输入与序列错误。
- lm_head 不再长期占 5.1 GB；代价是每个需要 logits 的 forward 都要重新 dequantize head
  （串行对照 0.95 s vs 常驻 f32 0.43 s；并行后的端到端见 §5）。
- 只返回最后一个 token 的 logits，不返回整段 `[seq, vocab]`。
- binding/residency 策略仍写在 `Model::forward` 里；后续 runtime 可能需要上移。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 一次 bind 全部 block | 108 GB，放不下 |
| 每层新建 `BlockWeights` | 复用避免 norm/小向量 realloc 与重复 bind；成本虽小但无收益 |
| decode 时重算全部 K/V | 每 token O(context) 重复工作，cache 的目的就没了 |
| 现在做 paged KV / scheduler | 需要 block table、allocator、prefix cache，单独组件 |
| 把 KV cache 放进 `BlockWeights` | weights 跨 sequence 共享，state 必须 per-sequence |
| load 时物化整个 f32 lm_head 并常驻 | 5.1 GB 常驻 + load 时 5.1 GB dequant；改用 quantized view + 每 block dequantize（见 13） |
| 普通 prefill 返回所有 token 的 logits | `seq × vocab` 内存爆炸；MVP 只需要 last token。spec verify 例外：`forward_all_logits` 只用于 2 行（未来 K+1 行）verification |

## OPEN

- MTP speculative decode：K=1 的 greedy step 已实现（draft + 2-row verify +
  accept/replay），CLI `--speculative` 为 experimental。实测吞吐为负（31.8 vs
  48.9 t/s，接受 2/8）：2-token verify 已是单次 weight pass（33 ms），但 rejection
  replay（33 ms × 75%）与 MTP 接受率让它不划算；即便 100% 接受也只有 ~1.15x
  （break-even ≈84%）。K>1 需要 MTP hidden 链式输入；
  采样分布下的 rejection sampling、per-token rollback 与 verify 批量 >2 均未做，
  且在当前接受率下不值得投入。EOS 已处理，sampler/penalties 被显式拒绝。GDN 的 recurrent state 不可逆，所以 rejected verify 后
  只能 restore 再 replay accepted prefix（j 次 forward）；这是整块 GDN copy 这一粒度
  选择的必然代价，需在实测里和「K 个 draft 一次 verify」的收益一起评估。device 侧
  draft 目前把整块 logits D2H 回 host 采样；接入 CUDA spec loop 时应改为 device
  argmax/top-k，只回采样结果。CUDA snapshot 目前每 save/restore 发约 97 次 blocking
  D2D copy（实测 0.57 ms vs 单次 159 MB copy 0.185 ms）；spec loop 落地前应把
  GDN window/recurrent 合并成 per-state arena 或改成 side-stream async copy。
- `Model::clone_state`（CUDA `DeviceModel::clone_state`）把完整 KV、GDN、MTP state
  与 last hidden 复制进 `new_state()` 的空 state。它与 snapshot 不同：目标可以为空、
  复制 KV，供 group sampling 的 shared-prefill 使用。27B 上 512-token prompt 的
  clone 约 64 MiB KV + 159 MB GDN ≈ 223 MB D2D copy，仍然远低于重新 prefill；每次
  clone 会重新分配 per-state buffer 并发约 130 次 blocking copy，arena / async
  reuse 与 snapshot 一起留在 OPEN。prefix cache 可以直接复用该原语。
- **prompt 恰好填满 context 时，「从 prompt 末尾 logits 采的那个 token 不占 KV」这条
  规则有没有表达出来**？`has_work`/`advance_decode` 现在按「`prompt + generated` 必须
  严格小于 context」判定，于是 `prompt == context` 的序列没有任何 decode 余量：交错
  driver 在最后一个 prefill step 就以 `MaxTokens` 收尾、不带 token，而串行 driver 会
  `Session::step` 采样一次（该 token 不 decode）；若这个采样不是终止 token，
  `Session::step` 随后 `Model::decode` 会被 `Model::run` 以 `sequence exceeds
  context_length` 拒绝，请求直接失败。也就是说这条边界的语义在两条 driver 上不一致，
  而且串行侧对 `max_new_tokens > 1` 是硬失败。server 的 `validate_request` 用
  `prompt_len + max_new_tokens > context` 先把这种请求拒成 400，所以线上看不到差异，
  但 frontend 的两个入口不一致。正确的一侧应是「采样这一步不要求 KV、只有继续
  decode 的 token 才要求」，即把上界改成 `prompt + generated + tokens - 1`；这属
  scheduler 语义改动，M4 一并处理。现在 frontend 的共享校验（`generate.h` 的
  `validate_request(model, request)`）也执行同一条
  `prompt_len + max_new_tokens > context` 检查，两个入口因此一致；这条 OPEN 剩下的是
  scheduler 自身的上界语义。
- paged KV / block table 的**簿记层**已有 0→1（`inference/src/scheduler/kv_blocks.*`：
  定长 block 池、引用计数、`share_prefix` 序列分叉与 `truncate` 回退，带单测与
  scheduler 模块边界检查）；它不持有 KV 内存、不接模型。
- **scheduler loop** 同样已有 0→1（`inference/src/scheduler/scheduler.*`）：
  `submit(const AdmissionRequest&)`（admission 原子性；`AdmissionRequest` 是具名字段，
  避免 prompt_length / max_new_tokens 两个相邻 int 换位后静默）、`step`（round-robin
  选序列，长 prompt 按 `prefill_chunk` 切片后让位）、`advance(const WorkItem&, tokens)`
  （校验 token 数与 kind/phase 一致；返回 nullopt 表示还有活，返回 `SequenceOutcome`
  表示这一步就是最后一步，序列已从集合移除、block 已回池，caller 只剩关 session 与
  响应的责任）、`finish`、`fork`（已 prefill 的序列分叉）。`AdmissionRequest::prompt_fed`
  表示 caller 已把这部分 prompt 的 KV 放进自己的 state（server 的整条 `Session`
  prompt cache 命中）；序列从这段之后的 chunk 开始，整段命中则直接 decode，
  `prompt_fed == prompt_length` 且没有 decode 余量时 `admit` 拒绝而不是留一个永远
  没有工作的序列。**它不接 block 池**：hit 的 KV 是 caller 的 `Session` 持有的，
  scheduler 仍按整段 prompt 预留 block。交付给 executor 的是 `WorkItem`
  （`Prefill` 带 `prompt_offset`+`tokens`，或 `Decode`），scheduler 自己不调模型；
  「这一段是否喂完 prompt」由 caller 用自己提交的 `prompt_length` 与
  `prompt_offset + tokens` 比较得出，不需要额外标志位。
  has_work（prompt 未喂完，或 budget 与 context 都还有余量）只有一处定义，
  `work_for` 与结束判定共用，所以不存在占了 slot 却永远不可调度的序列。
  `advance` 报告 outcome 的那一步顺手移除序列并把 block 回池，caller 只剩关 session
  与回包；这是刻意的——留一个 finished-but-in-set 的序列对 `step()` 与所有上界都不可见，
  它会永久占住一个 slot。`find(id)` 因此就是「这条序列还在不在」的唯一真值，caller
  不需要自己记一遍是否已释放。
  `advance` 返回 outcome 的那一步顺手把序列移除并把 block 回池，caller 只剩关
  session 与回包的责任——这是刻意的：留一个 finished-but-in-set 的序列对 `step()`
  与所有上界都不可见，它会永久占住一个 slot。`.find(id)` 因此也是「这条序列还在不在」
  的唯一真值来源，caller 不需要自己记一遍是否已释放。
  它是 **serial chunk scheduler**，不是 batched：一次只有一个 sequence 的 forward。
  这是 M4 当前边界（backend 还不能服务一个 group），但 `step()` 的批量形态是将来
  continuous batching 的接缝。round-robin 公平的是 turn 不是工作量，prefill chunk
  与 decode step 代价差很远；priority/budget 参数留给 batching 那次改动。
  线程模型：全部调用必须在 executor 线程；server 接线时 admission 已经从 connection
  线程挪进来了（`run_executor` 在 executor 上 submit，池满才能同步回 503），见
  [16](16-serving-session.md)。不要给 Scheduler 加锁。`admission/backpressure` 只到
  "池装不下就拒绝"，没有抢占。
- **block-level prefix cache** 的簿记层也有 0→1（`inference/src/scheduler/prefix_cache.*`）：
  按 token 的 64-bit FNV-1a 链索引**满 block**（partial tail 永远不进缓存，它属于还在写
  的序列），`probe` 只报长度（不取引用、不动 LRU，供 executor 决定这次 prompt 能
  跳过多少 token），`take` 取引用并返回 block id gather list，未命中在第一个缺口处截断。
  key 是「到该 block 末尾为止的全部 token」的
  链式哈希，碰撞即意味着把别的 prompt 的 KV 交出去；2^-64 与 llama.cpp 的 block cache
  同一量级，先接受。cache 自己持有一份 reference，LRU 按 block 数淘汰；淘汰只放掉
  cache 的引用，被 sequence 用着的 block 仍由 sequence 的 table 保住，
  `~BlockPrefixCache` 释放全部引用。它与 `BlockTable::share_prefix` 是两种东西：后者
  分叉*活*序列并复制 tail，这里共享*死去*、cache 所有、可按 refcount 淘汰的 block。
- **KV 几何与预算的 model 侧 0→1**（`inference/models/qwen3.8-27b/kv_geometry.*`）：
  `KvGeometry` 给出 per-token KV 字节（按层与合计）、MTP 每 token 字节、GDN 固定
  state 字节；`KvBudget` / `kv_budget` 把**一个**字节预算拆成两块：`max_sequences`
  条序列的固定 state（GDN + 可选的 MTP draft cache，不可分页）先扣掉，剩下的才是
  可分页的 block pool。两者相加恒等于预算；装不下"固定 state + 1 个 block"时
  `kv_budget` 返回 nullopt，调用方应拒绝启动而不是先跑起来再在 admission 上失败。
  27B 实测 `bytes_per_token == 128 KiB`（16 层 × 4 kv heads × 256 × 2 × 4 B，
  即每层 8 KiB）、`gdn_state_bytes == 151 MiB`、262144 context 恰为 32 GiB。
  scheduler 不能 include models/，所以由 model 侧给出纯结构体 + 自由函数。
  同一次 lift 也把 attention 与 GDN 的**层形状**收到各自模块里：
  `attention_geometry()`（`full_attention.h`）与 `gdn_state_shape()`（`gdn.h`）分别是
  K/V 行宽与 conv/recurrent 尺寸的唯一来源，CPU block、CUDA block 与预算都读它，
  不再各自推导。
  尚未接线：`BlockManager` 的 block 数还没由 `kv_budget` 驱动，
  `DeviceModelState` 的 per-block 地址与 block 的**空间布局**（block-major 跨 16 层
  连续，还是每层一个 arena）仍未定——后一项是 `DeviceAttentionState` 的 doubling
  buffer 能否被 pool 取代的前提。
- block-level prefix cache 尚未接线到 executor，接线前有四件事要先定：
  1. **KV-only**：48 层 GDN 的 recurrent/conv state 是 per-sequence 且不能按 token
     分页，命中只省下 16 层 attention 的 prefill，matched token 仍要 replay 过 GDN。
     是否把 GDN 前缀状态做成 cache 的附属物，还是接受 replay，未定。
  2. **预算口径**：`max_blocks` 与 block pool 是两套口径。`KvBudget` 已经让 pool 与
     序列固定 state 相加等于 device 预算，但 cache 的 `max_blocks` 还没受它约束；
     另外被淘汰但被 live sequence 持有的 block 仍占池且不再可索引，admission 看不到
     这部分可回收量。按池压力触发淘汰，还是改 weak-ref/mark-sweep，未定。
  3. **insert 的时机与位置**：`insert` retain 的是 owner table 里的 id，所以必须在
     `Sequence::finish` 之前调用，而且必须在 scheduler 侧（executor 手上只有
     `WorkItem`，既没有 `Sequence*` 也没有 block id），对每个 sequence 都覆盖，
     不只是 step() 自己结束的那些。
  4. **adopt 原语**：现在没有任何东西能把 `take` 返回的 block id 装进 `Sequence` 的
     `BlockTable`——`share_prefix` 只接受活的 table，`append(int)` 只分配新 block。
     接线前需要一个接收 id 列表、并说明 `prompt_fed_`/offset 如何回填、未命中 tail
     怎么处理的原语。
- 其余仍未做：把 block id 接到 `DeviceModelState`（每 block 字节数由模型给）、
  序列增长 seam（现在 admission 一次性预留整条 sequence，per-step 分配才能给
  抢占点）。`Scheduler` 已接进 server 的 executor 循环（[16](16-serving-session.md)），
  但 pool 仍只是簿记：它的 block 数按"每序列整段 context × cap"取，不来自 device 预算。
- server 侧的 LRU **prompt** cache（[16](16-serving-session.md)：整条 `Session` 的
  clone，总 token budget + entry 上限（默认 8））与此 block cache 并存：前者连 GDN
  state 一起复用，后者只索引 KV 且可跨 prompt 共享 block。两者最终留一个还是分工，
  等接线时定；group sampling 的 shared-prefill 已由 `clone_state` 落地。
- binding/residency 策略是否从 `Model::forward` 上移到 runtime driver；CUDA device
  residency 机制见 [08](08-kernel-module.md) OPEN。
- tied embedding 的支持方式。
- block views / batched linear 见 [15](15-attention-gdn-quantized-views.md) OPEN；
  CPU 并行与 attention 并行见 [17](17-parallel-linear.md) OPEN；block cache 见
  [10](10-weight-binding.md) OPEN。
