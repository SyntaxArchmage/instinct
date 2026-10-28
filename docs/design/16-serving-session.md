# 16 — serving session 与 streaming

## Context

[05](05-modules-and-host-language.md) 的 frontend 已有 model-agnostic one-shot
`generate`。serving 需要三件它没有的能力：prompt 分块 prefill、逐 token 输出、以及
调用方主动停止。tokenizer 尚未批准，因此这里只做 token-ID 级，文本层后续包裹。

## Decision

### 1. Session

`frontend/session.h` 提供单 sequence 的 `Session<ModelT>`：

```cpp
// Throws std::invalid_argument for invalid config or sampling parameters.
Session(const ModelT& model, int max_new_tokens, int32_t eos_token,
        const SamplingParams& sampling);

// prompt 可分块；只有 end_of_prompt=true 的 chunk 计算 logits。
bool prefill(const int32_t* tokens, int seq, bool end_of_prompt,
             std::string* error = nullptr);
// 采样一个 token；必要时 decode 它。
bool step(StepResult* result, std::string* error = nullptr);

bool finished() const;                // normal end or failure
bool failed() const;                  // sticky model/sampler failure
const std::string& error() const;
bool hit_eos() const;
int generated() const;
int position() const;                 // tokens fed to the model
const std::vector<int32_t>& tokens() const;
const std::vector<float>& logprobs() const;
```

`StepResult {token, logprob, hit_eos, done}`。Session 持有 Sampler、ModelState、logits
与 generated tokens；model 必须 outlive Session。一个 Session 只服务一条 sequence，
不线程安全；move 保留，copy 删除。

错误边界：构造函数的配置错误抛 `std::invalid_argument`；`prefill`/`step` 用
bool + `error`，模型/sampler 失败置 `failed()` 与 sticky `error()`，调用顺序错误只
拒绝、不标记 failed。失败后 Session 进入 terminal 状态，state/history 不保证可继续，
调用方应丢弃；step 失败时 `tokens()` 可能已包含最后一个未成功 decode 的 token。

### 2. generate / generate_stream

`generate` 与新增的 `generate_stream` 共用同一个 Session 循环：

```cpp
template <typename ModelT, typename OnToken>
std::optional<GenerateResult> generate_stream(
    const ModelT& model, const GenerateRequest& request, OnToken&& on_token,
    std::string* error = nullptr);
```

`on_token` 接收 `const StepResult&`，返回 `false` 表示停止；停止前已采样的 token 仍计入
结果。callback 抛出的异常向调用方传播。`GenerateResult.finish_reason` 是
`FinishReason {None, Eos, MaxTokens, Cancelled}`；`generate` 是 callback 恒 true 的
one-shot 包装，供 CLI/tests 使用。`generate_speculative_stream` / `generate_speculative`
是 greedy-only 的 MTP draft driver，保持同样的 EOS/streaming/cancel 语义；它要求
model 暴露 `Snapshot` 与 `speculative_step`（`Model`、`DeviceModel` 都有）。server
可直接持有每 request 一个 Session 以使用 chunked prefill 与 step 级控制。

### 3. CLI

`instinct-cli --stream` 使用 `generate_stream`，每个 token 立即打印
`stream: <token> <logprob> [done]` 并 flush stdout；最终打印完整 tokens/logprobs 与
finish reason。`--backend cpu|cuda` 同样适用于 `--logits-out`。
`--benchmark N` 在 prefill 后计时 N 个 decode step，输出 `prefill_s` 与
`decode_tokens_per_s`，供性能 baseline 使用。`--speculative` 切到 greedy MTP
draft；此时 `--benchmark N` 计时 N 个生成 token（两 token/step，奇数 N 补一个
plain decode），并额外打印 `speculative: drafts=/accepted=` 用于归因。

### 4. HTTP/SSE server

`inference/apps/server/` 提供 `instinct-server --model <gguf> [--backend cpu|cuda]
[--host 127.0.0.1] [--port 8080] [--prefill-chunk 128]`。wire format 在 `frontend/http.h`，socket loop 与
model binding 在 `apps/server`。这是 **token-ID 内部协议**，不是 OpenAI-compatible
schema：

```text
GET  /health
GET|POST /generate?tokens=1,2,3[&max_new_tokens=1][&temperature=0][&top_k=0]
                  [&top_p=1][&seed=0][&penalty_last_n=0][&penalty_repeat=1]
                  [&penalty_freq=0][&penalty_present=0]
                  [&eos=<GGUF EOS>][&stream=0]
```

- query 值是明文数字/逗号列表，不做 percent-decoding；POST body 被忽略，参数必须在
  query string 里。request header 上限 64 KiB。
- 非 stream 返回 `application/json`，finish reason 只可能是 `eos` 或 `max_tokens`：
  `{"tokens":[...],"logprobs":[...],"finish_reason":"..."}`。
- `stream=1` 返回 `text/event-stream`；每个 token 一个
  `data: {"token":...,"logprob":...,"done":...}`，最后
  `data: {"finish_reason":"eos|max_tokens|cancelled"}`。写客户端失败时 callback 返回
  false，generation 记为 `cancelled`；generation 中途错误发
  `data: {"error":"generation failed"}`。
- `generate`/`generate_stream` 按 `GenerateRequest::prefill_chunk` 分块 prefill（server
  的 `--prefill-chunk`，默认 128）；每个连接一个 worker thread、每 request 一个 Session。
  请求解析与 `/health` 不经过 generation 队列；generation 进入容量 16 的 FIFO（执行中的
  1 个不计），由单个 executor thread 按顺序执行（CUDA 共享 legacy default stream；CPU
  的策略也是一次只跑一个 generation）。队列满或无法创建连接线程时返回 503（线程耗尽
  是进程级故障）；正常负载下 `/health` 不经过队列。默认只监听 localhost，无 auth/TLS、
  无 keep-alive。
- generation 任务把连接 fd 的所有权转移给 executor，响应后由 executor `close`（响应头
  固定 `Connection: close`）；keep-alive 需要把 fd 包成 Connection 对象（见 OPEN）。
- 手工验证：两个并发 `/generate` 都 200；20 个并发 `/generate` 在 executor 已取走首个
  任务时得到 17×200（1 执行 + 16 排队）+ 3×503，否则 16 排队 + 4×503；生成期间
  `/health` 200。
- penalties 的语义与默认值见 [12](12-sampler.md)；server 只做参数透传，`penalty_last_n=0`
  时整条路径 disabled。
- `--backend cpu|cuda`（默认 cpu）显式选择 `qwen38::Model` 或
  `qwen38::cuda::DeviceModel`，不做 fallback；两者都满足 `Session` 的 ModelT 接口
  （host tokens/logits）。CUDA build 下 CLI/server 链接 `instinct_models_cuda`；
  CPU-only build 传 `--backend cuda` 返回错误。

## Tradeoffs

- 单 sequence、无 batching/scheduler；每个 HTTP request 持有一个 Session。
- server 每个连接一个 worker thread，但 generation 由单个 executor 按 FIFO 串行；一个
  长 prompt 或慢 SSE 客户端（`SO_SNDTIMEO` 30 s）会阻塞队列里后面的 request，不能直接
  暴露到公网。连接建立后不发请求不占 generation（`SO_RCVTIMEO` 10 s 回收）。
- query-only 的 token-ID 协议是内部 transport；OpenAI-compatible schema 需要 tokenizer
  与 JSON request body，后续替换。
- Session 是 frontend 的 single-sequence facade；M4 scheduler 负责多 sequence 调度与
  block manager，`ModelState` ownership 何时迁移到 runtime allocator 见 OPEN。
- callback 是同步的；慢客户端会拖住 generation，后续需要 backpressure/异步队列。
- 取消只在 token 边界生效；当前 token 的 prefill/decode 不可中断。
- `position()` 由 Session 自己维护：prefill 加 seq，成功 decode 加 1；max_new_tokens
  或 EOS 结束时最后采样的 token 没有 decode，因此比 prompt+generated 少 1。
- 只支持 token-ID；tokenizer/chat template 接入前，外部客户端不能直接给文本。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 只保留 one-shot `generate` | 无法 streaming、chunked prompt 或取消 |
| 在 Session/streaming 之前先做 HTTP server | 没有可复用的 per-request 状态机与取消语义 |
| Session 内加锁/线程安全 | state 属于一条 sequence；并发应由每请求一个 Session + scheduler 负责 |
| server 层 mutex 串行 generation | 无法把 admission 与执行分离，慢客户端会在持锁期间写 SSE；改用 bounded FIFO + 单 executor |
| callback 返回 void | 调用方无法主动停止，serving 无法取消 |

## OPEN

- OpenAI-compatible schema（JSON request body、文本 prompt）何时接入；依赖 tokenizer。
- auth/TLS：独立于 tokenizer，何时需要由部署方式决定。
- tokenizer / chat template 如何包裹 Session（token-ID 边界不变）。
- server 的 keep-alive、per-request Session/DeviceModelState 生命周期与复用、CUDA
  显存 admission、真正的并发 model 执行（batching/scheduler）与 backpressure/取消延迟。
  generation 已是有界 FIFO（16）+ 单 executor；连接线程仍不设上限（受 accept backlog /
  socket timeout 约束）。按代价排序的下一层：queued 断连取消 + shutdown/drain →
  Connection 对象（fd + 输出队列 + writer，慢客户端不再阻塞队首）→ keep-alive →
  batching（归 [11](11-prefill-forward.md)/M4）。
- M4 scheduler 落地后，`ModelState` 的 ownership 是否从 Session 迁移到 runtime allocator。
- continuous batching 归 [11](11-prefill-forward.md) OPEN，不在本 topic 重复。
