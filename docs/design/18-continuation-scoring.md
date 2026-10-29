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

// ScoreResult lives in frontend/types.h next to GenerateResult.

struct ScoreContinuation {
    const std::int32_t* tokens = nullptr;
    int length = 0;
};

struct ScoreBatchRequest {
    const std::int32_t* prompt = nullptr;
    int prompt_len = 0;
    const ScoreContinuation* continuations = nullptr;
    int continuation_count = 0;   // 1..kMaxScoreContinuations (16)
    int prefill_chunk = kDefaultPrefillChunk;
};

template <typename ModelT>
std::optional<ScoreResult> score_continuation(
    const ModelT& model, const ScoreRequest& request,
    std::string* error = nullptr,
    const Session<ModelT>* prefilled_source = nullptr);

template <typename ModelT>
std::optional<std::vector<ScoreResult>> score_continuations(
    const ModelT& model, const ScoreBatchRequest& request,
    std::string* error = nullptr,
    const Session<ModelT>* prefilled_source = nullptr);
```

### 2. 语义

- prompt 走与 generation 相同的 chunked prefill；最后一个 chunk 产出 next-token logits。
- `prefilled_source` 非空时从已 prefilled 的 prompt source clone state 与
  last-token logits（source 是严格前缀时只 prefill 剩余 suffix），不再重复 prefill
  prompt；server 的 LRU prompt cache 因此同时服务 `/generate` 与 `/score`。
- 第一个 continuation token 用 prompt 最后一个 chunk 的 last-token logits 打分。
- 其余 token 用 `forward_all_logits()` 按 `kScoreChunk=16` 分块 teacher-forcing：
  喂入 continuation[0..len-2]，每一行 logits 给下一个 token 打分；最后一个 token 不再
  喂入。每块 scratch 为 `16 × vocab × 4B`（27B 约 16 MB）。
- 打分分布固定为 raw model distribution：temperature 1、无 top-k / top-p / min-p、
  无 penalties / logit bias。采样参数不参与 teacher forcing。
- `ScoreRequest::cancel` / `ScoreBatchRequest::cancel` 在 prefill chunk、候选之间与
  scoring chunk 之间检查；取消时返回 `ScoreResult::cancelled=true` 的部分 logprobs。
  批量结果与输入候选一一对应：已取消的候选带 cancelled=true（可能有部分
  logprobs），尚未开始的候选为空且 cancelled=true。server 用 client 断连 + request
  deadline（见 [16](16-serving-session.md) 的 `timeout_ms`）驱动。
- `detail::log_softmax_token()` 用 float 做 max-subtraction、float `exp`、double 累加
  logsumexp，结果转 float；`total_logprob()` 同样在 double 中累加。logprob 非 finite
  时整体失败。
- 校验 prompt/continuation 指针、长度、prefill_chunk > 0，以及所有 token ID 在
  `[0, vocab)`；错误通过 `error` 返回（与其他 model-facing API 一致，frontend 不抛
  业务异常）。

### 3. CLI

`--score ID,ID`（可重复）：在 `--tokens` 的 prompt 后给 continuation 打分，输出
每个 token 的 logprob 与 total；每个 `--score` 是一个独立候选，走 single-path
`score_continuation`。`--score-out FILE` 按候选顺序写 headerless little-endian f32，
长度由 consumer 按 continuation token 数切分（与 `--tokens-out`/`--logits-out`
的 raw-dump 契约一致）。`--score` 可与 `--tokens-out` 组合：generation 先走 canonical tokens-out 路径
（其 greedy/stop/penalties 规则不变）并写 dump，然后继续逐候选 scoring，共用
一次 model load。无 `--tokens-out` 时 score-only 仍拒绝 generation 参数
（`max_new_tokens`/EOS/speculative/seed/stop）。`--score` 本身拒绝 stream、
`samples>1`、logits/benchmark 输出与非 greedy 采样。`--prefill-chunk` 仍生效。

### 4. 批量打分

`score_continuations(model, ScoreBatchRequest)`：prompt 只 prefill 一次（或从
`prefilled_source` clone 一次），所有候选
共享同一份 prompt-row log-softmax 归一化；随后 `save_state` 一次，每个候选前
`restore_state`（只回卷 counter 并恢复 GDN，prompt 的 KV 行保持有效，之后的 KV 行由
下一次 forward 覆盖）。当所有候选都只有 1 个 token 时，scoring 只读 prompt logits，
因此跳过 save/restore 以及 source 的 state clone。这比逐候选 `clone_state` 少复制
prompt KV。`rows` scratch 与
prompt 归一化在候选间复用。结果与输入一一对应、顺序一致（取消时未开始的候选为空
cancelled）；候选数上限 `kMaxScoreContinuations=16`。单候选路径委托 `score_continuation`，不付 snapshot /
clone。所有候选先整体校验（prompt 只扫一次），HTTP 与 frontend 共用
`validate_score_batch_request()`。

### 5. HTTP

`GET|POST /score?tokens=<prompt>&continuation=<ids>[&continuation=...][&timeout_ms=0]`
进入与
`/generate` 相同的 FIFO 与单 executor（因此天然串行、共享 CUDA legacy default
stream）。重复 `continuation=` 触发批量路径（上限 16）。响应带 request-level
`timings`；字段、wire schema 与统计口径由 [16](16-serving-session.md) 拥有。
打分特有的口径：`n` 个候选共享一次 prompt 准备；`scored_n` 含每个候选第一个
“直接用 prompt logits 打分、不 forward”的 token，`forwarded_n` 是实际送进
`forward_all_logits` 的 row 数，`scored_ms` 只累计 `forward_all_logits`
（logsumexp 在计时外），所以 `forwarded_n / scored_ms` 是 forward-row rate，不是
可与 `/generate` 的 `predicted_n / predicted_ms` 直接比较的 token throughput。本 topic 只定义
打分语义：raw model distribution、不接受 sampling 参数。校验规则见 §2/§4，HTTP 只负责把错误映射成 400；模型失败返回 500；
score task 没有 SSE；cancel 语义见 §2。

### 6. 测试

`inference/tests/unit/test_score.cpp`：

- 对 tiny Qwen3.8 fixture，逐 token 与独立的 stateless `forward(prefix)` + 手写
  log-softmax 对齐；total 等于逐 token 和。
- chunked prefill（chunk=1 / 8）不改变分数。
- 单 token continuation 不触发 `forward_all_logits`；20-token continuation 跨
  `kScoreChunk` 边界仍与逐前缀 reference 对齐。
- 空指针、零长度、chunk=0、prompt/continuation 越界。
- 批量打分：多候选结果与逐候选 `score_continuation` 一致；空列表、某个候选越界、
  超过候选上限；HTTP 重复 `continuation` key、单对象/`results` envelope 与 `/stats`
  字段。
- prefilled source：exact source 与普通打分逐位一致；batch 共享同一 source；strict
  prefix 只 prefill suffix 且结果一致；非 prefix source 被拒绝；source 本身不被修改。
- timing：成功打分的 `prefill_ns` / `score_ns` > 0；batch 的共享 prompt prefill 只
  计入第一个候选（其余候选为 0），且每个候选的 `score_ns` > 0。

## Tradeoffs

- 每个 continuation token 一次 O(vocab) logsumexp（248k 个 float `exp`），CPU 上约
  1 ms；模型侧已按 16-token chunk 复用 weight pass。
- 取消只在 chunk/候选边界检查，最长 16 个 token 的 scoring 会继续跑完；deadline
  从 admission 起算，queue wait 计入。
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

- partial-result 返回策略：deadline 命中时 JSON 返回部分结果并带 `cancelled`，但
  非 stream generation 目前只在 finish_reason 上体现，没有 per-sample 的
  `cancelled` 字段。
- 多候选在单个 request 内串行 clone + 打分；真正并行的 batched scoring 仍是 OPEN。
- chunk 大小的统一调优。
- 是否需要 temperature-scaled 或截断后的 scoring（当前只做 raw）。
