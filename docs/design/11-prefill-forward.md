# 11 — forward：prefill + decode

## Context

[10](10-weight-binding.md) 已经能一次绑定一个 block 的权重（FFN views + attention/GDN
f32）。现在需要端到端路径：把 token IDs 变成 logits，并支持 decode；验证 embedding、
64 个 block 的组装、final RMSNorm、lm_head，以及 full-attention KV cache 与 GDN
recurrent state 的跨 token 延续。

MVP 仍然是 CPU reference：没有 paged KV、没有 continuous batching、没有 sampler /
tokenizer。decode 已可用，但每次 forward 仍要绑定 64 个 block 并物化 attention/GDN 矩阵。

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
};

// 一个完整 block：attention 或 GDN，然后 SwiGLU MLP。
void run_layer(const Config& config, const BlockWeights& weights, const float* x, int seq,
               int past, LayerState& state, float* scratch, float* out);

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
  也在 load 期校验，block payload（含 FFN view）的 bounds 在逐层 bind/materialize 时校验。
- 缓存 embedding 与 lm_head 的 mmap `MatrixView`，forward 只按 row/block 读取。

### 3. forward：流式组装

1. 每个 token 调用 `kernel::embedding_lookup` 写入 `[seq, hidden]`；越界 token 与
   `state->length + seq > context_length` 直接报错。
2. 对 `layer = 0 .. blocks-1`：
   - `bind_block_into` 绑定该层 FFN 的三个 `MatrixView`，并把 attention/GDN 矩阵
     与小向量 dequantize 进一个**复用的** `BlockWeights`；
   - `run_layer` 先做 attention 或 GDN 写 `scratch`，再做 SwiGLU MLP 写回 `current`；
   - 进入下一层。
3. `state->length += seq`；取最后一个 token 的 hidden，`rms_norm` + `output_norm`。
4. `linear`（lm_head 的 quantized weight，per-block dequantize + f32 dot），写
   `vocab_size` 个 logits。

`current` / `scratch` 两个 `[seq, hidden]` buffer 交替使用；MLP 读 `scratch` 写
`current`。位置唯一来源是 `state->length`：token t 的 RoPE position = `past + t`，
block 不再接受单独的 positions 数组。stateless `forward` 也走 stateful 路径，但在每层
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
- forward 失败后 state 内容不保证可继续使用；调用方应丢弃。

### 5. 实测

真实 Qwen3.8-27B Q4_0：

```text
单次 forward，seq=1（CLI prompt 1 token）：24.5 s，peak RSS 15.8 GB
单次 forward，seq=4（4-token logits dump）：47.7 s，peak RSS 15.6 GB
匿名内存峰值约 0.9 GB（attention/GDN f32 block + state + buffers）
其余约为 mmap file-backed pages，可回收
```

FFN 三个矩阵保持 quantized view；`swiglu_mlp_block` 对 `[seq, in]` 一次调用 batched
typed linear，每个 weight block 只 dequantize 一次并复用到 ≤8 个 sequence rows，因此
logits 与 f32 materialization 路径 bitwise 相同。相比上一版（seq=1 27.0 s / seq=4
52.4 s），decode 快约 9%，4-token prefill 快约 9%，RSS 少约 1.1 GB。逐 token 调 typed
linear 的中间版本在 seq=4 退化到 70.8 s，已被 batched 路径取代（见
[14](14-block-quantized-views.md)）。

lm_head 单独 warm 重复测量（Q4_0 `[248320, 5120]`，单核 EPYC 9534）：quantized
per-block dequantize 0.95 s/forward；同一权重常驻 f32 时 0.43 s/forward。4-token dump
从 f32 head 的历史 ~55.4 s 降到 ~47.7 s，收益来自省掉 load 时 5.1 GB dequant 与常驻
内存，以及 FFN views；单次 forward 仍由 64 层 block 的 dequant/materialization 与
compute 主导。

每次 forward 仍要物化 attention/GDN 矩阵并做 FFN 的 per-block dequant；这是
correctness path，不是可服务的性能路径。复用的 `BlockWeights` 保留 attention/GDN
两套 f32 buffer（峰值约 0.9 GB），换来后续层不再 realloc / 重新 fault。

End-to-end last-token parity 由
[`benchmark/compare_logits.sh`](../../benchmark/compare_logits.sh) 驱动；基线数字、top-1
margin 与默认容差在 [09](09-benchmark-tool.md) §6 维护。

## Tradeoffs

- Full-attention KV cache 随 context 线性增长：128 KiB/token，262144 context nominal
  32 GiB（34.36 GB），vector capacity worst-case ~64 GiB。这是 dense、per-layer 的
  cache，没有 paged block manager 或 eviction。
- GDN state 固定约 159 MB；这是 GDN 相对 full attention 的长上下文优势。
- decode 每次 forward 仍要物化 attention/GDN 矩阵并完成 block compute（seq=1 约
  24.5 s）；block cache 或 attention/GDN 的 quantized view 才是性能路径。
- stateless prefill 逐层释放 cache，峰值只保留当前层；stateful decode 保留全部层。
- FFN 的 `MatrixView` 是 non-owning：`MappedFile` 必须比 `Model` 活得久（见 14）。
- 中间 chunk 传 `logits == nullptr` 可跳过 lm_head；lm_head 保持 quantized，每 forward
  逐 block dequantize，无额外常驻（见 13）。
- 没有 batching、paged KV、prefix cache；`ModelState` 只服务一条 sequence。
- block 函数在配置/权重不变量被破坏时抛异常（binding 已排除这些情况）；
  `Model::forward` 的 bool + `error` 契约只覆盖运行时输入与序列错误。
- lm_head 不再长期占 5.1 GB；代价是每个需要 logits 的 forward 都要重新 dequantize head
  （实测 head matmul 0.95 s vs 常驻 f32 0.43 s；端到端收益来自 load 与 RSS，见 §5）。
- 只返回最后一个 token 的 logits，不返回整段 `[seq, vocab]`。
- binding/residency 策略仍写在 `Model::forward` 里；后续 runtime 可能需要上移。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 一次 bind 全部 block | 108 GB，放不下 |
| 每层新建 `BlockWeights` | 每层约 0.5 GB realloc + page fault；复用 buffer 明显更快 |
| decode 时重算全部 K/V | 每 token O(context) 重复工作，cache 的目的就没了 |
| 现在做 paged KV / scheduler | 需要 block table、allocator、prefix cache，单独组件 |
| 把 KV cache 放进 `BlockWeights` | weights 跨 sequence 共享，state 必须 per-sequence |
| load 时物化整个 f32 lm_head 并常驻 | 5.1 GB 常驻 + load 时 5.1 GB dequant；改用 quantized view + 每 block dequantize（见 13） |
| 返回所有 token 的 logits | `seq × vocab` 内存爆炸；MVP 只需要 last token |

## OPEN

- paged KV / block manager、prefix cache、eviction。
- batched decode 与 continuous batching。
- binding/residency 策略是否从 `Model::forward` 上移到 runtime driver。
- tied embedding 的支持方式。
- block views / batched linear 见 [14](14-block-quantized-views.md) OPEN；block cache
  见 [10](10-weight-binding.md) OPEN。
