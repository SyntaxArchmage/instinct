# 18 — continuation scoring：teacher-forced logprob

## Context

RSI 的 verifier / DPO / KL 计算需要给**固定 continuation**打分，而不是采样。现有
[11](11-prefill-forward.md) 的 forward/decode 与 [16](16-serving-session.md) 的
per-token logprob 只覆盖“采样出来的 token”；没有一个 API 返回“给定 token 在 raw
model distribution 下的 log probability”。tokenizer 未接入，先用 token IDs。

## Decision

### 1. 接口

`inference/include/frontend/score.h`：

```cpp
struct ScoreRequest {
    const std::int32_t* prompt = nullptr;
    int prompt_len = 0;
    const std::int32_t* continuation = nullptr;
    int continuation_len = 0;
    int prefill_chunk = kDefaultPrefillChunk;
};

struct ScoreResult {
    std::vector<float> logprobs;   // one per continuation token
    float total_logprob() const;   // double accumulation, float result
};

template <typename ModelT>
std::optional<ScoreResult> score_continuation(
    const ModelT& model, const ScoreRequest& request, std::string* error);
```

### 2. 语义

- prompt 走与 generation 相同的 chunked prefill；最后一个 chunk 产出 next-token logits。
- 第一个 continuation token 用 prompt 最后一个 chunk 的 last-token logits 打分。
- 其余 token 用 `forward_all_logits()` 按 `kScoreChunk=16` 分块 teacher-forcing：
  喂入 continuation[0..len-2]，每一行 logits 给下一个 token 打分；最后一个 token 不再
  喂入。每块 scratch 为 `16 × vocab × 4B`（27B 约 16 MB）。
- 打分分布固定为 raw model distribution：temperature 1、无 top-k / top-p / min-p、
  无 penalties / logit bias。采样参数不参与 teacher forcing。
- `detail::log_softmax_token()` 用 float 做 max-subtraction、float `exp`、double 累加
  logsumexp，结果转 float；`total_logprob()` 同样在 double 中累加。logprob 非 finite
  时整体失败。
- 校验 prompt/continuation 指针、长度、prefill_chunk > 0，以及所有 token ID 在
  `[0, vocab)`；错误通过 `error` 返回（与其他 model-facing API 一致，frontend 不抛
  业务异常）。

### 3. CLI

`--score ID,ID`：在 `--tokens` 的 prompt 后给 continuation 打分，输出每个 token 的
logprob 与 total。`--score` 与 generation/sampling options 互斥（stream、samples、
logits/tokens dump、benchmark、speculative、seed、EOS、stop、非 greedy 采样参数），
避免静默忽略。`--prefill-chunk` 仍生效。

### 4. HTTP

`GET|POST /score?tokens=<prompt>&continuation=<ids>` 进入与 `/generate` 相同的 FIFO
与单 executor（因此天然串行、共享 CUDA legacy default stream）。wire 规则、response
schema 与统计口径见 [16](16-serving-session.md)；本 topic 只定义打分语义：raw model
distribution、不接受 sampling 参数。token 越界或
`prompt_len + continuation_len - 1 > context_length` 返回 400，模型失败返回 500；
score task 没有 SSE 与 cancel。

### 5. 测试

`inference/tests/unit/test_score.cpp`：

- 对 tiny Qwen3.8 fixture，逐 token 与独立的 stateless `forward(prefix)` + 手写
  log-softmax 对齐；total 等于逐 token 和。
- chunked prefill（chunk=1 / 8）不改变分数。
- 单 token continuation 不触发 `forward_all_logits`；20-token continuation 跨
  `kScoreChunk` 边界仍与逐前缀 reference 对齐。
- 空指针、零长度、chunk=0、prompt/continuation 越界。
- HTTP query/route/JSON 与 `/stats` 字段（`frontend.http`）。

## Tradeoffs

- 每个 continuation token 一次 O(vocab) logsumexp（248k 个 float `exp`），CPU 上约
  1 ms；模型侧已按 16-token chunk 复用 weight pass。
- 没有 cancel/deadline；长 continuation 会阻塞调用线程。
- `forward_all_logits` 的 logit rows 与逐 token decode 的数值路径不同（prefill vs
  decode kernels），因此 scoring 的 logprob 与 generation 记录的 logprob 有 kernel-path
  差异：27B Q4_0 CUDA 上 20-token 实测 max ≈0.04、total ≈0.06；测试以 stateless prefill
  reference 为准（1e-3）。需要与 rollout 完全同路径时，可退回逐 token decode（慢
  4–5×）。
- chunk 越大 weight 复用越好，但 scratch 线性增长；16 是 27B 上 ~16 MB 的折中。
- 只支持 raw distribution；需要 temperature-scaled / truncated scoring 的调用方要自己
  在 logits 上重做（当前不暴露 logits）。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 用 sampler + logit_bias 强制 continuation token | 会改变分布且无法恢复 raw logprob |
| 用 temperature 1 的 `Sampler` 计算 logprob | sampler 还要处理截断/penalties，scoring 不应依赖采样参数 |
| 一次导出整个 continuation 的所有位置 | `seq × vocab` 内存爆炸（27B 的 512 步约 508 MB）；改为 16-token chunk |
| 把 score 塞进 `/generate` | 语义不同（无采样、无 EOS/stop），会污染 generation 的 schema 与统计 |

## OPEN

- score 的 cancel/deadline：当前 task 一旦开始就跑到 completion，client 断连只影响
  响应写入；`ScoringStats` 也无法区分 cancelled。
- 多 continuation / prompt-prefix 复用与 batched scoring；chunk 大小的统一调优。
- 是否需要 temperature-scaled 或截断后的 scoring（当前只做 raw）。
