# 11 — prefill forward：token embedding → blocks → lm_head

## Context

[10](10-weight-binding.md) 已经能一次绑定一个 block 的 f32 权重。现在需要第一条端到端路径：
把 token IDs 变成 logits，验证 embedding、64 个 block 的组装、final RMSNorm 与 lm_head
能接起来。

MVP 只做 **prefill**：一次调用处理整段 prompt，从 position 0 开始，没有 KV cache，
没有 decode step，也没有 sampler / tokenizer。这些是后续组件。

## Decision

### 1. 接口

`inference/models/qwen3.8-27b/model.{h,cpp}`：

```cpp
// 一个完整 block：attention 或 GDN，然后 SwiGLU MLP。
void run_layer(const Config& config, const BlockWeights& weights, const float* x,
               const int* positions, int seq, float* scratch, float* out);

class Model {
public:
    static std::optional<Model> load(const loader::GgufModel& model,
                                     const loader::MappedFile& file,
                                     std::string* error = nullptr);
    // logits 有 vocab_size 个 float，只写最后一个 token 的 logits。
    bool forward(const std::int32_t* tokens, int seq, float* logits,
                 std::string* error = nullptr) const;
    const Config& config() const;
};
```

`Model` 持有 `GgufModel` / `MappedFile` 的指针，二者必须比 `Model` 活得久。
copy 删除，move 保留，避免误拷贝 5 GB 的 lm_head。

### 2. load：model-level tensors 与 block plans

`resolve_model` 校验并解析：

| tensor | shape（GGUF order） | 处理 |
|---|---|---|
| `token_embd.weight` | `[hidden, vocab]` | 留在 mmap；load 时缓存 row view |
| `output_norm.weight` | `[hidden]` | 物化为 f32 |
| `output.weight` | `[hidden, vocab]` | 物化为 f32 `[vocab, hidden]` lm_head |

lm_head f32 约 5.1 GB（27B vocab 248320 × hidden 5120）。这是唯一长期持有的
model-level f32 allocation；embedding table 不整体 dequantize。
tied embedding（缺 `output.weight`）暂不支持。

load 还会：

- 用 `resolve_block` 对全部主层做 metadata-only 校验，并缓存 64 份 `BlockTensors` plan；
  缺 tensor / shape 错误在分配 5 GB head 之前就失败。
- 缓存 embedding 的 mmap view，forward 不再重复 `tensor_data` / `resolve_block`。

### 3. forward：流式组装

1. 每个 token 调用 `kernel::embedding_lookup` 写入 `[seq, hidden]`；越界 token 与
   `seq > context_length` 直接报错。
2. 对 `layer = 0 .. blocks-1`：
   - `materialize_block_into` 把该层 dequantize 进一个**复用的** `BlockWeights`
     （同 shape 的 `resize` 不再零填，也不再每层 mmap/munmap 1.5 GB）；
   - `run_layer` 先做 attention 或 GDN 写 `scratch`，再做 SwiGLU MLP 写回 `current`；
   - 进入下一层。
3. 取最后一个 token 的 hidden，`rms_norm` + `output_norm`。
4. `linear` + lm_head，写 `vocab_size` 个 logits。

`current` / `scratch` 两个 `[seq, hidden]` buffer 交替使用；MLP 读 `scratch` 写
`current`，所以在同一层内就完成了“半层 → 完整层”的两步，不需要按层奇偶切换 buffer。
positions 固定为 `0..seq-1`；full attention 在 chunk 内做 causal self-attention。

### 4. 实测

真实 Qwen3.8-27B Q4_0，单 token prefill（完整层：attention/GDN + SwiGLU FFN）：

```text
64 层 + final norm + lm_head: 36.7 s
peak RSS: 21.7 GB
匿名内存约 7.6 GB（5.1 GB f32 lm_head + ~2 GB 复用 block + buffers）
其余约为 mmap file-backed pages，可回收
```

复用的 `BlockWeights` 保留了 GDN/full-attention 两套专属 buffer（峰值约 +0.4 GB），
换来后续层不再 realloc / 重新 fault。相比每层新建 block 的实现，minor page faults
从 ~25M 降到 ~4.2M。

这确认了 correctness path 能跑通，也确认它不是性能路径。

## Tradeoffs

- 每次 forward 要对 64 层做 materialize + compute，单 token 约 36.7 s；这是 CPU f32
  reference path，不是最终性能。
- lm_head 长期占 5.1 GB，但避免每 token 重新 dequantize 整个 head。
- 没有 KV cache：每次调用都从 position 0 重算；decode 还不能用。
- 只返回最后一个 token 的 logits，不返回整段 `[seq, vocab]`（后者是 seq × 1.27B floats）。
- mmap page cache 会推高 RSS；它是可回收的 file-backed memory，不是匿名泄漏。
- binding/residency 策略仍写在 `Model::forward` 里；后续 runtime 可能需要上移。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 一次 bind 全部 block | 108 GB，放不下 |
| 每层新建 `BlockWeights` | 每层 1.5 GB realloc + page fault；实测多 ~30 s |
| 每 token dequantize embedding table / lm_head | 5 GB 级重复工作 |
| 返回所有 token 的 logits | `seq × vocab` 内存爆炸；MVP 只需要 last token |
| 现在做 KV cache / decode | 需要 cache layout、paged KV、position 管理，单独组件 |
| 把 sampler 塞进 forward | sampler 依赖 RNG 与采样链，不属于 model forward |

## OPEN

- KV cache 与 decode step 的 layout / paged 方案。
- binding/residency 策略是否从 `Model::forward` 上移到 runtime driver。
- tied embedding 的支持方式。
- 真实 logits 与 llama.cpp 的 end-to-end parity（top-1 / 分布）何时接入 benchmark-tool。
