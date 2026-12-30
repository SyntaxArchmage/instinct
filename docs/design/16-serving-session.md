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
        const SamplingParams& sampling,
        const std::vector<int32_t>& stop_tokens = {});

// prompt 可分块；只有 end_of_prompt=true 的 chunk 计算 logits。
bool prefill(const int32_t* tokens, int seq, bool end_of_prompt,
             std::string* error = nullptr);
// 采样一个 token；必要时 decode 它。
bool step(StepResult* result, std::string* error = nullptr);

bool finished() const;                // normal end or failure
bool failed() const;                  // sticky model/sampler failure
const std::string& error() const;
FinishReason finish_reason() const;    // None until the sequence ends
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
结果。callback 抛出的异常向调用方传播。`generate` 是 callback 恒 true 的 one-shot
包装，CLI/tests 与 server 的非 stream 路径都用它，并通过 `GenerateRequest::cancel`
获得 prefill/decode 取消。`GenerateRequest::cancel` 是可选的请求级
predicate，在每个 prefill chunk 之前与每个 decode step 之前检查；返回 true 时停止并
报告 `FinishReason::Cancelled`（prefill 阶段取消时 tokens 为空）。`GenerateResult.finish_reason` 是
`FinishReason {None, Eos, Stop, MaxTokens, Cancelled}`。stop token 是 post-sampling
终止条件：采样到列表中的 token 时停止、把它计入结果，报告 `FinishReason::Stop`；同一
token 也是 EOS 时按 EOS 处理。`generate_speculative_stream` / `generate_speculative`
是 greedy-only 的 MTP draft driver，保持同样的 EOS/stop/streaming/cancel 语义与
`StepResult.done`；它要求
model 暴露 `Snapshot` 与 `speculative_step`（`Model`、`DeviceModel` 都有）。
`GenerateRequest::speculative` 在 `generate`/`generate_stream` 与
`generate_from_prefilled_stream` 的共享入口选择该 driver；后者从 source clone
state/logits（source 是严格前缀时只 prefill 剩余 suffix）再进入 MTP loop。
`generate_samples(n>1)` 明确拒绝。`generate_samples` 接受可选 prefilled
source，供 group sampling 与 cache 共享 source；`prefill_source` 创建并 prefill 一个
可复用 source；非 speculative 时 `generate_from_prefilled_stream` /
`generate_from_prefilled` 在 source 长度等于 prompt 时用 `Session::adopt_prefilled`，
source 是请求前缀时用 `Session::adopt_prefix` 并 prefill 剩余 suffix。server 可直接
持有每 request 一个 Session 以使用 chunked prefill 与 step 级控制。

### 3. CLI

`instinct-cli --stream` 使用 `generate_stream`，每个 token 立即打印
`stream: <token> <logprob> [done]` 并 flush stdout；最终打印完整 tokens/logprobs 与
finish reason。`--backend cpu|cuda` 同样适用于 `--logits-out`。`--stop-ids ID,ID`
为生成加入额外的 stop token。
`--benchmark N` 在 prefill 后计时 N 个 decode step，输出 `prefill_s` 与
`decode_tokens_per_s`，供性能 baseline 使用。`--speculative` 切到 greedy MTP
draft；此时 `--benchmark N` 计时 N 个生成 token（两 token/step，奇数 N 补一个
plain decode），并额外打印 `speculative: drafts=/accepted=` 用于归因。两条
`--benchmark` 路径都在 prefill 前用 frontend 的共享契约校验
`prompt + N <= context_length`，超出即 usage error；测量形状固定为 greedy、无 EOS
（baseline 可重复性的一部分），`--max-new-tokens` 描述的是同一个生成预算，静默
忽略会让用户以为它生效，所以在 benchmark 模式下被拒绝而不是忽略。

### 4. HTTP/SSE server

`inference/apps/server/` 提供 `instinct-server --model <gguf> [--backend cpu|cuda]
[--host 127.0.0.1] [--port 8080] [--prefill-chunk 128]
[--prefill-cache-tokens 32768] [--prefill-cache-entries 8]
[--idle-timeout-ms 1000] [--max-connections 128] [--max-concurrency 1]
[--max-queued 16]`。wire format 在
`frontend/http.h`，socket loop 与
model binding 在 `apps/server`。这是 **token-ID 内部协议**，不是 OpenAI-compatible
schema：

```text
GET  /health
GET  /stats
GET  /metrics
GET  /model
GET|POST /score?tokens=1,2,3&continuation=4,5[&continuation=6,7...][&timeout_ms=0]
GET|POST /generate?tokens=1,2,3[&max_new_tokens=1][&temperature=0][&top_k=0]
                  [&top_p=1][&min_p=0][&typical_p=1][&logit_bias=T:V,T:V]
                  [&seed=0]
                  [&penalty_last_n=0][&penalty_repeat=1][&penalty_freq=0]
                  [&penalty_present=0][&n=1]
                  [&eos=<GGUF EOS>][&stop=id,id][&timeout_ms=0][&stream=0]
                  [&speculative=0]
```

- query 值是明文数字/逗号列表，不做 percent-decoding；POST body 只在 target 的 query
  为空时（包括 `/generate?`）作为 query string 使用（`Content-Length` 界定），target
  带非空 query 时 query 优先、body 仍被消费。该规则由 `generate_query_text` 与 framing
  一起放在 `frontend/http.h`：request line + header 以 CRLF 分行、header 不折行、
  `Content-Length` 至多一个；chunked `Transfer-Encoding` 不支持（400）。header 上限
  64 KiB；body 上限**跟随模型**：`request_body_limit(vocab_size, context_length)` =
  一个能填满 context 的十进制 token 列表（`context_length × (位数+1)`）+ 1 MiB slack，
  因此 client 依 `/model` 能把 context 允许的最长 prompt 一次发完（固定的 1 MiB 会把
  248k vocab / 262k context 的模型卡在约 150k prompt token）。该上限约束的是**单个**
  token 列表：`kMaxScoreContinuations` 条 continuation 各接近 context 的 batch
  `/score` 会超过它（旧 1 MiB 同样会拒绝），需要拆批发送；把上限做成 operator 可调
  的策略见 16 的 OPEN。超限返回 413；framing
  错误返回 400 并关闭连接，不做重同步。该值由 `/model` 的 `max_body_bytes` 回报，
  server parity gate 在 cap+1 上断言 413、在 cap 上断言已进入 token 解析，
  并断言超过旧 1 MiB 的 prompt 仍被接受。gate 对三类 framing 违例（重复
  `Content-Length`、chunked `Transfer-Encoding`、折行 header）各用原始字节发一次，
  断言 400、对应的错误文本，以及读到 EOF 证明连接已关闭。header 上限是固定
  transport 常量 `frontend::kMaxHeaderBytes`（64 KiB，含结尾 `\r\n\r\n`），和
  `max_body_bytes` 一样由 `/model` 的 `max_header_bytes` 回报（直接 emit 该常量，
  不经过 `ModelInfo`，所以 advertise 的值不可能与 parser 执行的值分叉），gate 用
  **读回的值**在它两侧各发一次原始请求：head 恰好在该上限必须被读取并应答，
  多 1 byte 必须 413 `request header too large`；另外再发一次**恰好 cap 且没有
  terminator** 的 head，必须在同一个短 deadline 内被 413 拒绝。未收到 terminator
  时，buffer 已达 cap 即拒绝——此时任何后续字节都无法使 head 在 cap 内完结，继续等
  只会拖到 socket timeout；带完整 terminator 的 over-cap head 是否命中这条分支取决于
  TCP 分段，所以只有这条无 terminator 的 probe 能钉住它。带着未读数据 `close()` 会让 kernel 发 RST，client 会在读到响应之前就收到
  transport error，所以**每个** owned connection 都由 `close_gracefully` 关闭：先
  `shutdown(SHUT_WR)` 再在 100 ms 内读掉残留字节；队列本就为空时 `poll(0, 0)` 直接
  返回，正常路径没有等待。
- `max_new_tokens` 的预算上限和 body 上限一样跟随模型：parser 只做 `int` 类型校验
  （超出 `INT_MAX` 即 400 `invalid max_new_tokens`），`prompt + max_new_tokens` 超过
  `context_length` 由 frontend 的共享请求校验拒绝（`generate.h` 的
  `validate_request(model, request)`；score 的 `validate_score_batch_request` 也把
  context 作为契约参数，所以 CLI 的 generate 路径与 server 得到同一个答案）；只生成
  prompt 的 cache 填充走 `validate_prefill_request`（`prompt <= context`，score
  允许 prompt 填满 context）。server 在 admit 前保留同一检查以返回早 400。parser
  不持有固定预算常量——它会把 context 更大的模型上的合法预算误拒。
- HTTP/1.1 默认 keep-alive（`HTTP/1.0` 需显式请求）。同一连接上的每个响应都必须
  带 `Content-Length`，否则 client 无法定位下一个请求；非 stream 的 `/generate`
  结束后 fd 会被同一条连接的下一个请求复用（task 的 writer 在 executor 线程
  drain，连接线程随即回到读循环）——`/generate` 与 `/score` 都是排队 task，两条路径
  都必须如此。版本的默认策略和显式覆盖由 gate 的 `http_version` leg 用五种组合钉住
  （1.0 默认 close、1.0 + `keep-alive`、1.1 默认复用、1.1 + `close`，以及一条
  **排队路由**的 1.0 默认 close）：不只读响应头里的 `Connection`，还要验证后果——
  声称复用就必须再答一个请求，声称关闭就必须在首个响应后读到 EOF。错误的一侧要么让
  client 丢掉可复用连接，要么让它等一个永远不来的关闭，两者都不会体现在状态码上。
  前四种发在 `/health` 上（handler 线程 inline 作答，只考 transport）；最后一种必须
  发 `/generate`，因为 `parse.keep_alive → QueuedTask::keep_alive → writer` 这段
  carrier 只有排队路由会经过——少了它，把 `response_keep_alive` 恒置 true 的实现
  仍能通过全部 probe。stream 响应固定 `Connection: close`，
  每响应用一条连接：SSE 没有
  `Content-Length`，唯一的定帧方式就是连接关闭，因此 gate 断言流响应的
  `Content-Type: text/event-stream`、无 `Content-Length`、`Connection: close`，
  且连接在最后一条 finish 事件之后结束、终态为 `completed`（token 流本身由
  transports leg 钉住）。被框住的那条流是正常完成的 generation，所以它的 terminal
  event 也按完成腿的 `reuse_covered` 核对 prompt 记账。
- parser 在 headers 定帧时就把整帧长度（`HttpRequest::consumed`）与还缺多少字节
  （`bytes_needed`）交给 caller：读 body 时 server 按 `bytes_needed` 定长 `recv`，
  只在 header 未定帧或最后一字节到达时重新 parse，不再每 4 KiB 重解析整个 head
  （接近 body 上限的 prompt 会省掉数百次 head 解析与一次整帧拷贝）。
- 请求 body 只由显式 `Content-Length` 定帧。带 `Expect: 100-continue` 且 body 尚未到达时，
  parser 报告 `Continue`，server 先发 `HTTP/1.1 100 Continue` 再继续读——这是 RFC 7231
  下 curl 等 client 发送 >1 KB body 的默认路径，不发 interim 会让它们干等一秒。
  interim 每请求只发一次（parser 在 body 到达前重复报告 `Continue`）；其他 `Expect` 值
  不支持，返回 `417` 并关闭连接，不读 body。超限的 Content-Length 仍然在发 interim
  之前就被 `413` 拒绝，所以 oversized prompt 不需要先上传。
- `GET /stats` 返回 `200` + `application/json` 的进程级 telemetry（不随 tokenizer /
  OpenAI-compatible schema 迁移消失）。counter 均从进程启动累计：`requests`（通过校验、
  尝试 admission 的 `/generate` + `/score` task 数；400 与线程耗尽的 503 不计）、
  `queue_rejected`（FIFO 满或关闭窗口导致的 503，按 task 计）、`queue_abandoned`
  （排队期间断连、被 executor 跳过的 task）、`queue_ns`（executor 执行的 task 从
  admission 到 executor start 的累计等待；被 abandoned 的 task 不计）、`generations` / `scores`（executor 开始
  执行的 task 数，含尚未结束的）、`speculative_generations`（其中 speculative=1 的
  子集，task 级）、`speculative_drafts` / `speculative_accepted`（已返回 result 中的
  MTP draft 尝试/接受数；当前 K=1，每个 attempt 是一个 draft token，accepted 表示该
  token 与主模型 argmax 一致，accept rate = accepted/drafts；失败/取消的 task 不贡献
  （响应无法投递也同样撤回），所以它们不是 `generations` 的子集）、`prefill_cache_hits` /
  `prefill_cache_prefix_hits`（其中 cached prompt 是请求前缀的子集）、
  `prefill_cache_reused_tokens`（命中的 cached prompt token 数，exact/prefix 都计）、
  `prefill_cache_misses`（`/generate` 与 `/score` 的 prompt cache 尝试，定义见下文；
  hit 时请求的 `prompt_tokens`
  仍按输入计，但只 forward 未命中的 suffix）、`prefill_cache_evictions`（累计 LRU
  逐出）、`completed` /
  `cancelled` / `failed`
  （generation 结果；cancelled 含 client 断连与 deadline）、`score_completed` / `score_failed` / `score_cancelled`（score 结果；cancelled 含
  client 断连与 deadline）、
  `prompt_tokens`（请求的
  prompt token，prefill 取消时仍计全量；score 也计）、`generated_tokens`（实际采样出
  的 token；`n>1` 时是各 sample 之和）、`scored_tokens`（实际打分的 continuation
  token，多候选时求和）、`generation_ns` / `score_ns`（executor-side 累计，不含 queue wait 与
  writer drain；不能当作单次延迟或 TTFT）。gauge：`queue_depth`（FIFO 中尚未 pop 的
  task）、`active`（executor 正在执行的 generation + score task 数量）、
  `prefill_cache_entries` / `prefill_cache_tokens`（当前常驻 cache；两者独立采样，
  可能看到 mid-update）。`prefill_cache_capacity_tokens` /
  `prefill_cache_capacity_entries` 是启动配置回显，不是 counter。
  `requests_reused` 是在**同一条连接上**第二个及之后经过 admission 的请求数
  （keep-alive 复用；队列满被拒的也算重用，因为它同样占用了那条连接）：它在
  admission 处与 `requests` 同时自增，因此 `requests_reused <= requests` 由构造保证，
  不进入对账等式；gate 在静止快照上仍断言它。
  `connections_rejected` 是达到连接上限时被 503 拒绝的 accept 数（不属于
  `requests`：`requests` 只计通过校验、尝试 admission 的 task；上限本身由
  `/model` 的 `max_connections` 回报，不在 `/stats` 重复）。对账等式
  `requests = queue_rejected + queue_abandoned + completed + cancelled + failed +
  score_completed + score_failed + score_cancelled + queue_depth + active` 不仅在静止
  状态下成立，在**运行中**也成立，因为三个转换都落在 `TaskQueue` 的同一把锁里：
  admission（`requests += 1`，被拒时同时 `queue_rejected += 1`）与 `push` 在同一
  临界区；`pop` 把 task 从 `queue_depth` 移到 `active` 也在同一临界区；
  `depth_and_active` 用同一把锁同时读两个值。
  因此 `/stats` 不会看到 task 不在任何 bucket（**deficit**）。唯一的瞬态是
  **surplus**：guard 的派生析构先写 outcome counter、`ActiveCount` 成员才减
  `active`——这个顺序是"`active == 0` 蕴含所有 outcome 已可见"的前提——所以一个
  正在结束的 task 会短暂被计两次（guard 路径和被 abandon 的路径一样）。gate 在
  一条 generation 运行期间经一条连接反复采样 `/stats`，直到响应可读或 2 s 上限：
  deficit 零容忍，surplus 只记录在 `max_surplus` 里；并要求至少一个 `active > 0`
  的样本，否则这条 leg 只是重复静止对账。server parity gate 在全部 probe 后仍读
  一次静止快照并断言等式（见 `benchmark/README.md` 的 server gate 一节）。
  `speculative_generations` 是 `generations` 的子集归因，drafts/accepted 是
  draft-step 级的独立 counter，均不进入等式。
- `GET /metrics` 返回 `200` + `text/plain; version=0.0.4; charset=utf-8` 的
  Prometheus text exposition，与 `/stats` 使用同一个 `StatsSnapshot`：counter 带
  `_total` 后缀，gauge 为 `instinct_queue_depth` / `instinct_active_requests` /
  `instinct_prefill_cache_*`；`instinct_queue_seconds_total` /
  `instinct_generation_seconds_total` / `instinct_score_seconds_total` 由 ns 转
  seconds。每个指标带 `# HELP` / `# TYPE`；
  `POST /metrics` 返回 405。metric name 是稳定的监控契约：新增字段只加新 metric，
  不改已有名字；改名需要按 Prometheus 迁移约定保留旧名。
- `GET /model` 返回启动时序列化一次的静态 `application/json`，只含 token-ID client
  构造请求所必需的字段（配置类字段是启动参数的回声，client 可以据此核对）：
  `context_length`（prompt + max_new_tokens 的上限）、`vocab_size`（token ID 上界）、
  `eos_token`（未传 `eos` 时的默认值，-1 表示不设 EOS）、`prefill_chunk`（server 实际
  使用的分块，决定取消/超时粒度）、`backend`（`cpu` / `cuda`）、`max_body_bytes`（请求
  body 上限，见下文 framing 契约；长 prompt 是否能一次发完取决于它）、
  `max_header_bytes`（head 上限，含 terminator；固定 transport 常量，缘由见上文
  framing 契约）；三个 per-request
  校验上限：`max_samples`（`n` 的上界，超出即 400 `invalid n`）、
  `max_score_continuations`（batch `/score` 的 candidate 上界）与
  `max_timeout_ms`（`timeout_ms` 的上界，超出即 400）；以及
  transport 容量 `max_connections`（连接上限，超出即 503，不是请求校验）；
  executor 形状 `max_concurrency`（同时在跑 sequence 的条数，`--max-concurrency`，
  默认 1）与 `max_queued`（排在后面的 task 上限，`--max-queued`，默认 16，超出即
  503）：这两个数原本只存在于源码，client 无法据此判断并发请求会被执行还是排队。
  三个容量是三层而不是一个：transport `max_connections`（socket 数，含 keep-alive、
  `/health`、`/stats` 与慢客户端）、active set `max_concurrency`（此刻占用 model 的
  sequence）、waiting set `max_queued`（等 executor 空位的 task，满了同步回 503）。
  `max_queued` 是 **policy** 而不是容量：它是「早 shed 还是多吸收」的旋钮，硬上限由
  connection cap 给出——每连接 handler 在 `writer->run()` 处阻塞到响应写完，任一时刻
  每个连接至多一个 in-flight task，所以 `queued + active ≤ max_connections`；
  `--max-queued + --max-concurrency` 不小于 `--max-connections` 时 server 在启动时
  warning 一次（深度不可达，但不是错误）。两者是静态声明，运行期读数
  只有 `/stats` 的 `queue_depth` / `active` 给得出；server parity gate 用一条把队列填满
  再拒绝的 leg 同时检查声明与读数（见 `benchmark/README.md` 的 server gate 一节）；
  三个 per-request 上限是 server 的承诺，不是 client 可以自行假定的常数：server parity
  gate 从 `/model` 读回它们（缺失或非正整数即失败），并用**这些值**构造边界 probe——
  `n = max_samples + 1`、`continuation` 条数 = `max_score_continuations + 1`、
  `timeout_ms = max_timeout_ms + 1`（`/generate` 与 `/score` 各一条），每条都要求
  400 与错误串。同样从 `/model` 推导的还有 timeout leg 的「不会过期」正控制：
  `min(60000, max_timeout_ms)`，否则一个合法地把 deadline 上限压低的 server 会让
  `/generate` 与 `/score` 的控制各吃一个 400，而失败原因看起来与 cap 无关。
  `server_bench` 也不再持有副本：第一个 variant 的 server 起来后先读它的 `/model`，
  用读回的 `max_score_continuations` 校验 `--continuations`（该上限与 cache 配置无关，
  所以这个 server 就是权威来源，不必再起一个），两个 harness 都以 server 的承诺为
  界（CLI 侧 `MAX_CONNECTIONS_LIMIT` / `SERVER_MAX_QUEUED_LIMIT` 是另一回事：它们是
  本 harness 自己能接受的启动参数范围，不是 server 的承诺）。擅自改 cap 的 engine
  会让 gate 失败，而不是让 harness 去测一个过期的数字。
- 记账谓词是一个家族，都放在 `bench.py`，由「response 是否可能合法 cancelled」选择：
  - `prompt_covered(prompt_n, cache_n, prompt_tokens)`：prompt 恰好被记一次（整条）。
    用于确定完成的 response。
  - `reuse_covered(...)`：在 `prompt_covered` 之上要求 `cache_n` 等于这条请求自己造成
    的 reuse（`reused`；`None` 表示该腿只看得到总和）。
  - `prompt_accounted(..., emitted=False)`：response 可能被取消时用——要么整条
    （prompt 完成后取消，或整条从 cache adopt），要么 `0 + 0`（prompt 还没喂完就
    取消），没有半份。`emitted` 表示 response 在取消前已经产出过输出（token、
    logprob、sample）：输出只可能在 prompt 完成之后产生，所以此时 `0 + 0` 不合法，
    只剩整条分支。
  - `reuse_accounted(..., emitted=False)`：`prompt_accounted` 加上 reuse 那一半——
    `0 + 0` 没有 cache share 可比，整条时 `cache_n` 仍须等于该腿窗口的 reused
    delta。会合法取消、又能在自己的窗口里观察到 reuse 的腿用这条（gate 的各条
    deadline probe 与 group leg）；`emitted` 原样传给 `prompt_accounted`。

  gate 与 `server_bench` 都用它们，后者不再接受 `0 + 0`，也不再只在总和大于 0 时才
  比对 `cache_n` 与 `/stats` 的 reused delta——否则一个什么都没记的 response 会被打上
  cache tag，并用 0 拉低该 tag 的 prefill 中位数。`server_bench` 从不发
  `timeout_ms`，所以它这里看到的完成请求不会是合法取消的 0 + 0。
- `mtp` 回报该 checkpoint 是否带 MTP draft head（它取自已加载的 MTP 权重，
  而不是 config 字段）：`speculative=1` 能否工作取决于它，client 不该靠"先发一个
  400"来发现；没有 draft head 时 `speculative=1` 在解析期返回 400
  `model has no MTP draft head`。gate 的 speculative 两条 transport 以它为前提，
  `mtp` 缺失或不是 boolean 时按 server 违约以 regression 退出，显式 `false` 时按
  "你指的这个模型不能跑该 gate"以 usage error 退出。
  `chat`（`im_start_token` / `im_end_token`）。两个 id 由 chat template 模块自己
  解析（`resolve_chat_tokens`，按模板 emit 的同一组 literal 在 GGUF vocab 里做精确
  文本匹配），所以模板改动与 `/model` 不可能不一致。这对 id 是**全有或全无**的：
  `resolve_chat_tokens` 只在两个 literal 都找到时才写回真 id，否则留下 `-1` 对并用返回值
  报告找到了几个。vocab 里一个都没有时是"该模型无 chat 面"；只有一个时 server 在启动时
  warning 一次并同样报 `-1` 对——client 拿不到半个 pair，因此也不可能发出一个渲染得出来、
  却终止不了的 chat 请求。gate 的 `chat` leg 仍然把半个 pair 判为失败——它防的是
  不符合本 contract 的 server，而不是本 server 的某条分支。tokenizer
  仍阻塞，这两个 id 是 token-ID client 渲染同一 chat 格式的唯一稳定来源。以及
  `build`（`commit` / `dirty`，运行中 binary 的 build stamp，无 stamp 时 `commit`
  为 null）。`build` 是 server 身份的 0→1：外部 client 没有该请求的 binary，只能靠它
  判断是哪个 commit 在服务；server parity gate 断言两个字段与被测 binary 本身的
  `server_build` 一致（同一进程，不是端口上的另一个进程）。
  tokenizer 与 chat template 尚未接入，因此没有文本相关字段；
  层数、head、rope 等架构细节对 client 不可行动，不暴露。字段只增不改；
  `POST /model` 返回 405。`/model` 不与 llama.cpp 的 `/props` 重名：后者是
  runtime/slot 配置，不是静态模型信息。
- 非 stream 返回 `application/json`，finish reason 是 `eos` / `stop` / `max_tokens`
  （采样到 `stop` 列表中的 token 时停止并把它计入结果；同一 token 也是 EOS 时按
  `eos`）：
  `{"tokens":[...],"logprobs":[...],"finish_reason":"...",`
  `"timings":{"queue_ms":Q,"cache_n":M,"prompt_n":N,"prompt_ms":F,`
  `"predicted_n":P,"predicted_ms":G,"decode_steps":K}}`；`n>1` 返回
  `{"results":[...],"timings":{...}}`，`timings` 是整个 request 的总和。
  `speculative=1` 的 result 额外带 flat 的
  `"speculative_drafts":N,"speculative_accepted":M`（即使 N=0；
  `speculative_*` key 与 `/stats` 同名，口径为 returned result）。
  `timings` 字段：
  - `queue_ms` 是 admission→executor start 的排队时间（FIFO 等待），不计入
    `prompt_ms` / `predicted_ms`；单 executor 下它直接反映 head-of-line blocking。
    调度器接管后它的粒度是"入队 → 第一次被 `step()` 选中"：进入 `live` 就算开始，
    之后与其他 sequence 交错的时间不再计入。`/stats` 的 `queue_ns` 均值分母是
    `generations + scores`（rejected/abandoned 不计）；被 abandoned 的 task、以及在
    排队期间就已过 deadline 的 task 的等待不进入
    `queue_ns`——它们不会得到任何模型工作，计入只会抬高被服务请求的均值，拥塞时均值
    因此可能低估 tail。
  - `cache_n` 是从 cache 复用、未 forward 的 prompt token 数；`prompt_n` 是本 request
    实际 forward 的 prompt token 数（miss 的填充、prefix 的 suffix；exact hit 为 0）。
    正常完成时 `prompt_n + cache_n == prompt_tokens`；**prompt 阶段**被取消时两者都为 0
    （已 forward 的那部分不报，时间仍计入 `prompt_ms`）。prompt 已喂完、在 decode 阶段被
    取消的请求照实报整条——取消发生在 prefill 之后，不改变已经做过的工作。两个数都由
    `GenerateResult::prompt_fed` / `ScoreResult::prompt_fed` 逐 result 汇总而来，串行
    driver 在 result 出现前 prefill 的那份（cache source）由 `AcquiredPrompt::fed_tokens`
    补上，因此两个 driver 走同一条求和规则。
  - `prompt_ms` 是 prompt 准备时间（cache miss 的 source 填充与写回、cache hit 的
    clone/prefix-suffix prefill，或 chunked prefill），`predicted_ms` 是各 sample
    decode step 时间之和；两者都不含 callback、SSE 写与 queue wait。
  - `predicted_n` 是各 sample 生成 token 数之和；`decode_steps` 是 decode 期间的
    model forward iteration 数（正常结束的最后一个采样 token 不计；speculative 一次
    verify 记 1 step，即使内部跑了 MTP + 2-token verify）。非 speculative 的流提前停止
    时恒有 `decode_steps = predicted_n - 1`；gate 的 termination leg 断言的正是这一条，
    报满预算的 response 会被判失败。speculative 的 `decode_steps` 是 draft attempt
    数，gate 改为断言它等于同一 response 的 `speculative_drafts`，而不是跳过。
    四条 transport 的 `transports` leg 跑满预算（`eos=-1`），所以同一条规则在那里
    也可判：`decode_steps` 由 token 流决定，`decode_steps_covered` 记的就是它。
    termination leg 只覆盖提前停止的一半；没有这一条，满预算那一半可以报任意数字。
    samples leg 的两组探针同样跑满预算，因此断言 `decode_steps` 等于各 sample
    `len(tokens) - 1` 之和——弱化为 `0 <= decode_steps <= predicted_n` 会漏掉
    少报。
  - `speculative_drafts` / `speculative_accepted` 只由 MTP driver 写出：被要求
    `speculative=1` 的 response 必须同时报两者，且 `0 <= accepted <= drafts`
    （accepted 来自产生它的 attempts，不可能更多）。首个 attempt 之前就结束的
    response——deadline 在 prefill 内触发，`cancelled_speculative_result` 报
    `0/0`——是唯一允许 `drafts == 0` 的情况；其余 speculative response 必须
    `drafts > 0`，否则就是一个「零 attempt 的 MTP run」，描述了 driver 没做过的
    工作。普通 response 报出这两个字段，说明 server 跑了不该跑的 driver。
    transports、termination 与 speculative_timeout 三条 leg 共用
    `draft_counters_covered`（`attempts_expected=False` 选零 attempt 分支）。
  - 进程侧对账：transport、termination 与 speculative_timeout probes 的窗口里只有
    speculative 请求会动 `/stats` 的 draft counters，所以 `speculative_generations` /
    `speculative_drafts` / `speculative_accepted` 的 delta 必须等于这些 response
    报出的请求数 / drafts 之和 / accepted 之和。per-response 规则证明单个 response
    自证一致，这一步证明过程计数记的是同一份工作——任一侧漏记或被计成别的请求都会
    在这里暴露。
  - exact hit 时本实现直接 clone prompt logits，因此 `cache_n = prompt_tokens`、
    `prompt_n = 0`；llama.cpp 会重算最后一个 token（`cache_n = N-1`、`prompt_n = 1`），
    数值会差 1。
  - transports leg 的首条请求 fill cache（`cache_n = 0`），其余四条 exact hit
    （`cache_n = prompt_tokens`）；每条 response 的 `cache_n` 都比对这条请求自己造成的
    reuse（前后两次 `/stats` 的 `prefill_cache_reused_tokens` 差），所以只报总和成立
    不够——把 hit 记成整条 forwarded 会被判失败。
  - `samples` 与 `/score` 两条 leg 的探针同样重发 cache 过的 parity prompt，所以它们
    也断言 `cache_n` 等于该请求自己造成的 reuse（其它规则依旧成立），读法同 transports。
  - 同一对计数在 prefix hit 上也可判：`cache_n` 就是 cache 报的 reused prefix 长度、
    `prompt_n` 是其后缀，gate 的 prefix leg 断言两者覆盖整条 prompt 且 `cache_n`
    等于 `/stats` 里读到的 `prefill_cache_reused_tokens` delta（不是 harness 自己
    算的期望值）。termination 与 logit_processor 两条 leg 回放的也是同一条 cache 过的
    parity prompt：前者的 12 条探针共用一个窗口，于是按窗口聚合断言——每条 response
    必须逐条报出这条 cache 过的 prompt 的完整 reuse（`prompt_n = 0`、
    `cache_n = prompt_tokens`，即 `reuse_covered` 用 prompt 长度做期望值），再叠加一个窗口
    对账：`cache_n` 之和等于窗口 `/stats` delta（字段 `window_reused_tokens` /
    `window_reuse_covered`）。两层缺一不可——窗口对账单独会接受「12 条互相一致、但都与
    cache 不符」的谎话，逐条规则单独则无法证明 cache 记账确实是这些请求动的。后者
    （logit_processor）每个探针单独一个窗口，按单条比对。只比 token 流的话，一个把整条 prompt 记成
    forwarded 的 driver 仍会通过。
  - 会合法落成 cancelled 的 response 用另一条更宽松、但同样封闭的规则
    `bench.reuse_accounted`：prompt 要么整条记账（`prompt_n + cache_n ==
    prompt_tokens`），要么 `0 + 0`——后者就是 prompt 尚未喂完就被取消的形状（已
    forward 的部分不报，只报时间）。半份计数在任何一侧都解释不通：它既不是「没做完」
    也不是「做完了」。一旦 response 已经产出过输出（token / logprob / sample），
    prompt 必然已经完成（本请求 prefill 完，或整条从 cache adopt），`0 + 0` 不再
    合法——gate 把是否已产出输出作为 `emitted` 传入 `reuse_accounted`。整条那一半还要加 reuse 的核对：`cache_n` 必须等于该 response
    自己窗口里 `prefill_cache_reused_tokens` 的 delta，否则一个把整条 prompt 记成
    forwarded 的 driver 会漏过——这正是 cancelled 请求可能停住的第二种位置（prompt
    已从 cache adopt、deadline 在打分阶段触发）。
    所有可能被取消的 deadline 腿都按这条规则各自计一个窗口：`/generate` 的 4K
    prompt 只被 cache 部分覆盖、可能在 prefill 中途取消；`/score` 的 cancelled
    可能停在 prompt 阶段（`0 + 0`）或停在打分阶段（整条 prompt 已 adopt）；group
    与 speculative 也各自一个窗口（speculative 的 JSON 与 SSE 各一个，因为两个
    serializer 是不同代码）。两条 positive control 正常完成，所以它们仍走更强的
    `reuse_covered`，各自一个窗口。
    `/generate` 的 client-disconnect 腿更直接：probe 在 `shutdown(SHUT_WR)` 之前
    已经读到第一个 token（probe 自己解析并记为 `saw_token`），所以它不需要
    `emitted` 参数，直接按 `reuse_covered` 核对。
  - `n>1` 的 `timings` 是 request-level 总和，不是第一个 sample 的值：`prompt_n +
    cache_n` 覆盖 prompt **一次**（不是每 sample 一次），`predicted_n` 是各 sample
    生成数之和。gate 的 samples leg 因此同时断言 token 流与这两个求和——只看 token
    相等的话，一个给每个 sample 重复 prefill 的 driver 仍会通过。取消时未跑到的
    sample 补成空的 `cancelled` 结果，所以 `results` 在**非失败结束**时仍恒为 n 条；
    这些空结果贡献 0 个 token、0 个 step、0 ns，因此 `predicted_n` / `decode_steps` 就是
    「实际跑过的那些」的和，而 `results` 的长度描述请求形状（每条 sample 带自己的
    `finish_reason`）。失败路径不补：请求回 500，results 只含已跑到的 sample。
    gate 的 group_timeout leg 钉住这条取消路径：4K deadline prompt 上的 `n=2`
    必须返回两条 result、两处 `cancelled`（其中一个从未开始），求和覆盖实际跑过的
    token/step，`/stats` 只记一个 `cancelled`。
  - sample 是各自独立的 sequence，**termination 也按 sample 生效**：`stop` 命中哪条
    sample 就只结束哪条，其余样本继续跑到预算。`generate_samples` 因此不能把 stop
    当成 group 级的 cancel。gate 的 group_termination leg 钉住这条：reference streams
    取自 samples leg（已被 CLI pin 住；没有 `--samples-config` 时 leg 自己用同一 recipe
    跑一次，readout 的 `reference` 字段写明来源），从里面挑一个**只有一条 sample 会
    发出的 token** 作为 stop，再按样本逐条比对——命中者必须在该 token 处（含）结束且
    `finish_reason: stop`，未命中的必须跑满预算且为 `max_tokens`。单 emitter 的 target
    就是判别条件：能过它，per-sample 与 group-wide stop 就被区分开了。`predicted_n` /
    `decode_steps` 仍按实际流求和，不是 `n × budget`。
- `timeout_ms` 是 request-level deadline（0 关闭，上限 24 h），从 admission 起算
  （包含 queue wait），所有 task 走同一个 cancel predicate。deadline 只在 executor
  调度到该 task 时检查并返回，排队中的请求不会到点即回包（没有独立 timer）。generation 超时时：非
  stream 返回 200 + 已生成的部分 tokens、`finish_reason:"cancelled"`；stream 发
  `finish_reason:"cancelled"` 后结束。client 仍在线时写部分响应，已断连则丢弃。
  score 超时同样返回部分 `{"results":...}`，每个 result 带 `cancelled` 标记。
- `/score?tokens=<prompt>&continuation=<ids>` 是 continuation scoring（见
  [18](18-continuation-scoring.md)）：与 `/generate` 共用 query/body 规则、FIFO、
  executor 与 LRU prompt cache。cache-eligible 的 score prompt 在 exact/prefix hit
  时 clone source 的 state/logits，不重复 prefill；miss 时 prefill 一个 source 并写回。
  重复 `continuation=` key 表示同一 prompt 下的多个候选（上限 16）：
  prompt 只 prefill 一次，候选之间用 `save_state`/`restore_state` 回卷状态。单候选返回
  `{"logprobs":[...],"total_logprob":...,"cancelled":false,`
  `"timings":{"queue_ms":Q,"cache_n":M,"prompt_n":N,"prompt_ms":F,`
  `"scored_n":S,"forwarded_n":K,"scored_ms":G}}`，多候选返回
  `{"results":[<result>,...],"timings":{...}}`；被 deadline/断连截断的 result 为
  `"cancelled":true`。`queue_ms` / `cache_n` / `prompt_n` / `prompt_ms` 与
  `/generate` 同义，
  `scored_n` 是打分的 continuation token 数（含每个候选第一个由 prompt logits
  直接打分、不 forward 的 token），`forwarded_n` 是实际送进
  `forward_all_logits` 的 continuation row 数（`scored_n -
  continuation_count`，cancelled 时只计已完成的 chunk），`scored_ms` 是
  `forward_all_logits` 的累计时间（不含 logsumexp、JSON 与 queue wait），因此
  `forwarded_n / scored_ms` 是 forward-row rate，不是可与 `/generate` 的
  `predicted_n / predicted_ms` 直接比较的 token throughput；多候选时 `timings` 是
  request 总和，共享的 prompt 时间只计一次。prompt 阶段被取消时沿用 `/generate` 的口径：
  counts 皆为 0，而 `prompt_ms` 仍记录已花时间。打分使用 raw model distribution，不接受 sampling
  参数；每个候选分别按 token 范围与 `prompt_len + continuation_len - 1` 校验，越界返回
  400。score task 没有 SSE；client 断连或 `timeout_ms` 通过 `ScoreRequest::cancel` 在
  prefill chunk、候选之间与 scoring chunk 之间取消，返回 `cancelled=true` 的部分结果。
  gate 的 score leg 除了逐值比较 logprobs，还核对这份 request-level 账：完成的
  request 必须满足 `prompt_n + cache_n == prompt_tokens`、
  `scored_n == 返回的 logprob 总数`、`forwarded_n == scored_n - continuation_count`。
  取消的 request 由 `server_scores` 在比较之前就判失败，所以 0 + 0 的取消口径不会被
  这条规则误伤。只比 logprob 的话，一个把两候选共享的 prompt 记成两份、或把
  `forwarded_n` 报成 `scored_n` 的 driver 仍会通过，而 benchmark 会按这个数定价。
  client 断连时不写响应；deadline 命中且 client 在线时返回部分 `results`，计入
  `score_cancelled`。
- `speculative=1` 走 §2 的 greedy MTP draft 路径；非 greedy、`n>1` 在解析期返回 400；
  没有 draft head 的 checkpoint 也在解析期返回 400 `model has no MTP draft head`
  （`config.nextn_predict_layers == 0`，与其它请求级校验同一层，不是等到第一次
  decode 才 500）；
  speculative 同样使用 prompt cache：exact/prefix hit 通过 clone source state 与
  logits 跳过 prefill。logprobs 按现有 MTP 接口固定为 0；stream 可与其他 SSE 参数组合。
- prompt ≤ `--prefill-cache-tokens`（默认 32768，0 关闭；这是
  **总** KV token budget）的请求使用 LRU prompt cache，最多
  `--prefill-cache-entries`（默认 8，0 关闭）个 source：第一次请求 prefill 一个
  source Session 并
  缓存，后续相同 token 序列通过 `Session::adopt_prefilled`（校验 prompt position 与
  token fingerprint）克隆 KV/GDN state 后 decode；source 本身从不 decode，因此可反复
  复用。还支持 **前缀扩展**：若 cached prompt 是请求 prompt 的前缀，选最长 match，
  通过 `Session::adopt_prefix` clone prefix state，只 prefill 剩余 suffix，并把
  扩展后的 full-prompt source 写回 cache（额外一次 clone，换来增长链每轮只 prefill
  增量）。`n=1` 覆盖 stream/non-stream，`n>1` 的 non-stream group sampling 也可用
  materialized full-prompt source。
  hit 会把 entry 移到 MRU；miss 在 prefill 前按 LRU 腾出 KV 预算与 entry 上限。
  prompt 超过 budget 时跳过 cache；总 KV 不超过 budget，另有最多 entry 上限份固定
  GDN state。任一 flag 为 0 都关闭 cache。命中/未命中、prefix 子集、
  resident/eviction/budget telemetry 见 `/stats`。未命中的
  n=1 请求会多一次 clone 开销；unique prompt / 超过 entry 上限个热 prompt 的
  workload 会
  thrash。没有 TTL；不做任意 token prefix 的 block cache，见
  [11](11-prefill-forward.md) OPEN。cache state 与 hit 时 clone 出的 decode state
  会同时驻留，峰值约为缓存 state 的两倍。stream 的 cache lookup/prefill/clone 发生在 200 + SSE header 之后，
  因此 miss 的 prefill/clone 失败是 in-band
  `data: {"error":"generation failed"}`；non-stream 则返回 500。
- `n=1..16` 是 group sampling（best-of-n / GRPO rollout）：sample i 使用 `seed + i`，
  因此固定 seed 可复现整组。`n>1` 要求 temperature > 0（temperature 0 会重复同一
  argmax，返回 400）且必须非 stream（SSE 只表达单序列，`stream=1&n>1` 返回 400）。
  `n>1` 返回 `{"results":[<result>,...]}`，`n=1` 保持单对象 schema（不改既有客户端）。
  prompt 只 prefill 一次；后续 sample 通过 `Session::adopt_prefilled` 调用
  `clone_state` 复制 prompt 的 KV/GDN state 与 logits，再各自 decode。512-token
  prompt 的 clone 约 64 MiB KV + 159 MB GDN，仍远低于重新 prefill。
- `stream=1` 返回 `text/event-stream`；每个 token 一个
  `data: {"token":...,"logprob":...,"done":...}`，最后
  `data: {"finish_reason":"eos|stop|max_tokens|cancelled","timings":{...}}`；
  其中 `timings` 与 non-stream 相同；speculative 时额外带与上文相同的
  `speculative_drafts` / `speculative_accepted`。写客户端失败时 callback 返回
  false，generation 记为 `cancelled`；generation 中途错误发
  `data: {"error":"generation failed"}`。
- HTTP/1.1 连接默认 keep-alive：well-formed 请求的响应（SSE 除外）都复用同一 TCP
  连接（响应头 `Connection: keep-alive`，除非请求带 `Connection: close`）；HTTP/1.0
  默认 close，只有显式 `Connection: keep-alive` 才复用；SSE 始终 `Connection: close`。
  支持 pipelining：未消费的 buffer 字节直接解析为下一个 request，同一连接上的请求串行
  处理（不跨连接重排）。gate 的 `pipeline` leg 把两个 `/generate` 夹一个 `/health`
  写在一次 `send` 里，按 `Content-Length` 切帧：判别力是「三个帧都到达」——丢弃已读
  字节或在回答前等待下一次 write 的实现送不出后两个；中间那个 `ok\n` 框只是一致性
  检查（这个 server 在自己的 handler 线程上依次作答，结构上无法重排）。空闲
  keep-alive 连接占用 handler
  thread，直到 `idle_timeout_ms` 到期、shutdown，或（关闭回收时）`SO_RCVTIMEO`
  （`kReadTimeoutSeconds`，10 s）。
- `generate`/`generate_stream` 按 `GenerateRequest::prefill_chunk` 分块 prefill（server
  的 `--prefill-chunk`，默认 128）；每个连接一个 worker thread、每 request 一个 Session。
  请求解析与 `/health` 不经过任务队列；generation 与 score task 进入容量 16 的 FIFO
  （执行中的 1 个不计），由单个 executor thread 按顺序执行（CUDA 共享 legacy default
  stream；CPU 的策略也是一次只跑一个 task）。队列满或无法创建连接线程时返回 503
  （线程耗尽是进程级故障）；正常负载下 `/health` 不经过队列。默认只监听 localhost，
  无 auth/TLS。
- 静态响应（health/stats/400/404/405/parse-time 503）由 handler thread 通过 `send_response`
  直接写；generation 的 JSON/SSE 由 per-response `ResponseWriter`（1 MiB 有界输出队列，
  writer 跑在 handler thread 上）发送。慢客户端只阻塞自己的 writer，不阻塞 FIFO 队首；
  缓冲或单条消息超过 1 MiB 时 `send` 返回 false：非流式响应此时回 `413` 并记 `failed`
  （连同它的 token/draft 计数一并撤回——客户端从未收到那段输出），流式响应本就在逐帧
  发送，超限停止后续帧并记 cancelled。`send` 的 false 同时覆盖「对端已死」，那种情况
  客户端已不在，只留 EOF。响应头按 keep-alive 选择 `Connection: keep-alive|close`，SSE 固定
  close。每个 accepted fd 由一个 `ClientConnection` 独占，`ConnectionRegistry` 持有其
  unique_ptr；handler thread 只借用，结束时 `remove()`（析构并 close 在锁外进行），
  `wait_idle()` 返回即所有 fd 已关闭。`SO_SNDTIMEO` 30 s 是单次 send 的上限。
  排队期间已断开（FIN/错误）的连接在 executor 取任务时用 `poll` 跳过；运行中的
  generation 通过 `GenerateRequest::cancel`（绑定 `peer_gone()`）在每个 prefill
  chunk 与 decode step 前取消，非 stream 返回 Cancelled 时不写响应。
- accept loop 有**连接上限**（`--max-connections`，默认 128，定义在 server 的
  listener 常量旁——它是 transport 容量，不是请求校验）：每个 live connection 一个 handler thread 加
  一个请求缓冲区，无上限的 accept 就是进程的内存上限。注册与计数在同一次
  `ConnectionRegistry` 锁内完成，超限的那条 fd 不注册、直接返回
  `503 too many connections` 并关闭（写超时有 1 s 上限，避免不读响应的 client 卡住
  accept loop），计入 `connections_rejected`；`/model` 的 `max_connections` 回报该值。
  gate 的连接上限 leg 断言多开的那一条拿到 `503` 并立即 EOF，且前后两次 `/stats` 之间
  `connections_rejected` 至少 +1（见 `benchmark/README.md` 的 server gate 一节）。为什么
  不是恰好 +1：handler thread 在写完响应后才异步注销自己，所以填满配额时，先前那条读完
  `/stats` 的连接可能仍占着名额，被拒的可能是某一条 fill socket 而不是超出配额的那一条；
  两种情况下 accept loop 都记下了这次拒绝，而这正是单独一个 `503` 无法证明的事实。
  两次读数必须在填满配额之前与之后取：配额占满时，连 `/stats` 自己都会被拒。计数在
  accept loop 写出 `503` 之前就已自增，所以探针返回后读一次就够，不需要轮询。
  keep-alive 空闲连接同样占用一个名额（它们仍持有一个线程）。`--idle-timeout-ms`
  （默认 1000，0 表示关闭回收）控制"没有请求时最多占着名额多久"：`idle_timeout_ms > 0`
  时每次等请求前先 `poll(fd, POLLIN, idle_timeout_ms)`——首个请求同样适用（只连不发
  也会占名额），缓冲里已有 pipelined 请求时跳过，超时即关闭并回收；为 0 时不 poll，
  等待退回 socket 的 `SO_RCVTIMEO`（`kReadTimeoutSeconds`，10 s）。`poll` 的超时 0
  语义是"立即返回"，所以关闭回收的唯一正确写法就是不 poll：否则一个还没发字节的
  client 会被直接断连。
  `/model` 的 `idle_timeout_ms` 回报该值；gate 的 `idle_reclaim` leg 断言默认配置下
  "只连不发"与"请求后静默"两种连接都在 `idle_timeout_ms` + 1.5 s 内 EOF 且不再输出，
  `pending_request` leg 断言关闭回收时静默超过该值再发的 client 仍收到 `200`。
  这个超时只是**缓解**：one-thread-per-connection 的结构性解法（单一 poll/epoll 读循环）
  见 OPEN。
- SIGINT/SIGTERM 通过 self-pipe 唤醒 accept loop：停止接受新连接；已 accept 的请求在
  queue 关闭前入队则会被 drain，关闭后入队返回 503。shutdown 期间把
  `server_stopping` 置位：`stop_reads()` 的本地 `SHUT_RD` 也会让 `poll` 报
  `POLLRDHUP`，因此停止期间不把连接当作 client 断连，执行中/排队的请求继续 drain。
  随后
  `ConnectionRegistry::stop_reads()` 对每个 live connection 的 read 端调用
  `shutdown(fd, SHUT_RD)`：只关读端，in-flight 响应仍可写，空闲 keep-alive 连接不再等
  `SO_RCVTIMEO`（`kReadTimeoutSeconds`）的 10 s；之后进入 read 的 handler 直接退出。executor 排空已入队任务后
  join（handler 阻塞在 `ResponseWriter::run` 时由 executor 的 `finish()` 放行，因此必须先
  join executor），最后等待所有 handler 结束，以 0 退出。没有总体 deadline：最坏要跑完
  1 个执行中 + 16 个排队 generation，慢速但持续的客户端可延长 writer drain
  （`SO_SNDTIMEO` 只是单次 send 的上限）。server parity gate 覆盖这条契约的前三件事：
  信号前 FIFO 里确有排队任务、信号后新连接被拒、每个在途连接收到完整 200 与
  `max_tokens` finish、进程以 0 退出（见 `benchmark/README.md` 的 server gate 一节）；
  「关闭后入队返回 503」与 `stop_reads`/`POLLRDHUP` 的细节仍只有手工验证。第二个
  SIGINT/SIGTERM 立即 `_exit(0)`，编排层也可在此之后 SIGKILL。信号在 listen 之后安装，
  模型加载期间收到信号走默认处置。
- 手工验证：`curl` 对 `/health` 与 `/generate` 各发两次时 “Re-using existing
  connection”；请求带 `Connection: close` 时响应后关闭；SSE 响应为 `Connection: close`；
  两个并发 `/generate` 都 200；空闲 keep-alive 连接下 SIGTERM 后客户端立即收到 EOF
  （不再等 10 s），server 约 0.6 s 内 exit 0（主要是进程/model teardown）；20 个并发
  `/generate` 在 executor 已取走首个任务时得到 17×200（1 执行 + 16 排队）+ 3×503，
  否则 16 排队 + 4×503；生成期间 `/health` 200；`stream=1` 的 SSE 正常收尾；1 个执行
  中 + 2 个排队时 SIGTERM，三条请求都收到完整 200、server 随后 exit 0；512-token 的
  非 stream 请求在客户端 close 后，下一个请求 0.040 s 内完成；SSE 读两条事件后 close，
  下一个请求 0.043 s 内完成；`/stats` 初始全零，单次生成后 requests/generations/
  completed/prompt_tokens/generated_tokens 正确，长生成中 `active=1` 且
  `generations=1`、排队时 `queue_depth=1`，断连取消后 `cancelled=1` 且
  generated_tokens 只计已生成部分，排队中断连的任务计入 `queue_abandoned`，
  `POST /stats` 返回 405；`GET /model` 的 `context_length` / `vocab_size` /
  `eos_token` 与 GGUF 配置及 `/generate` 默认 EOS 一致，`POST /model` 返回 405；2048-token prompt 在第一个 prefill chunk 期间 close，
  下一个请求约 0.10 s 内完成（prefill chunk 边界取消）；50 个独立请求
  连接全部关闭后 server 的 fd 数回到 baseline（41→41）；拆成两次 write 的 request
  正常拼帧（单次 write 内的 pipelining 由 gate 的 `pipeline` leg 覆盖）；
  HTTP/1.0 响应 `Connection: close`
  后 EOF；`HTTP/2.0` 返回 400、`Content-Length: 1048577` 返回 413，均随后关闭连接；
  两次相同 1024-token prompt 的 stream/non-stream 请求，第二次 `prefill_cache_hits+1`
  且输出一致；两次相同 prompt 的 `n=2` 请求，第二次同样 hit 且 results 一致；先请求
  1024-token prompt，再请求以其为前缀的 2048-token prompt，第二次
  `prefill_cache_prefix_hits+1`，只 prefill 后 1024 token。
- temperature / top-k / top-p / min-p / typical_p、logit_bias 与 penalties 的语义和
  默认值见 [12](12-sampler.md)；server 只做参数透传，`min_p=0`、`typical_p=1`、
  logit_bias 为空、`penalty_last_n=0` 时对应路径 disabled。`logit_bias` 的 token ID 在入队前按 vocab
  校验，越界返回 400。
- `--backend cpu|cuda`（默认 cpu）显式选择 `qwen38::Model` 或
  `qwen38::cuda::DeviceModel`，不做 fallback；两者都满足 `Session` 的 ModelT 接口
  （host tokens/logits）。CUDA build 下 CLI/server 链接 `instinct_models_cuda`；
  CPU-only build 传 `--backend cuda` 返回错误。

## Tradeoffs

- 单 sequence、无 batching/scheduler；每个 HTTP request 持有一个 Session。
- server 每个连接一个 worker thread（解析后同时充当该响应的 writer），generation 由
  单个 executor 按 FIFO 串行；一个长 prompt 会阻塞队列里后面的 request（慢客户端的
  输出只阻塞它自己的 writer，超过 1 MiB 会取消该 generation）。当前无 auth/TLS，不能
  直接暴露到公网。连接建立后不发请求不占 generation，超出 `idle_timeout_ms` 即回收
  （0 = 关闭回收时退回 `SO_RCVTIMEO` 的 `kReadTimeoutSeconds`）。
- query-only 的 token-ID 协议是内部 transport；OpenAI-compatible schema 需要 tokenizer
  与 JSON request body，后续替换。
- Session 是 frontend 的 single-sequence facade；M4 scheduler 负责多 sequence 调度与
  block manager，`ModelState` ownership 何时迁移到 runtime allocator 见 OPEN。
- callback 是同步的；输出先进入 per-connection 队列，慢客户端只会拖住自己的 writer。
  超过 1 MiB 时不做无限缓冲：非流式回 `413`/`failed`，流式停止后续帧并记 cancelled。
- 取消粒度为 prefill chunk 与 decode step：客户端 FIN（`poll` 的 `POLLRDHUP`）通过
  `GenerateRequest::cancel` 在每个 chunk/step 前被检查，长 prompt 最多再跑完当前
  128-token chunk。半关闭（`shutdown(SHUT_WR)`）按断连处理，客户端需保留读端直到
  响应结束。
- `position()` 由 Session 自己维护：prefill 加 seq，成功 decode 加 1；EOS、stop token
  或 max_new_tokens 结束时最后采样的 token 没有 decode，因此比 prompt+generated 少 1。
- 只支持 token-ID；tokenizer/chat template 接入前，外部客户端不能直接给文本。
- head 上限固定 64 KiB，不随模型推导（body 上限才随模型）。代价是一个把长 token
  列表放进 GET query 而非 POST body 的客户端会先撞 head 上限；收益是解析器有一块
  确定的缓冲预算，不随 context 增长，且该值与 `/model` 回报的是同一个常量。
- LRU prompt cache（总 token budget 默认 32768，entry 上限默认 8）覆盖 n=1
  stream/non-stream、speculative、`/score` 与 n>1 non-stream，均含前缀扩展：prefix hit 只
  prefill suffix 并把 extended prompt 写回（额外一次 clone），n>1 每个 sample 仍各自
  clone，unique-prompt group 会占用/替换 entry，因此预期的重复/增长 prompt workload
  才划算。代价是 KV budget + 最多 entry 上限份固定 GDN state 常驻、miss/prefix 的 clone，以及
  热 prompt 超过 entry 上限时 thrash；`/score` 的 prefix hit 在写回 extended source 后还要
  再 clone 一次 full source 给 scorer（共两次），miss 时 source 与 scoring state 也
  各一份。gate 的 `prefix_hit` leg 只覆盖 `/generate`；`/score` 的 prefix adoption 由
  `score_prefix_hit` 单独断言：自己的后缀与窗口，logprobs 必须等于 CLI 对同一完整
  prompt 的独立 prefill。没有 TTL，也没有通用 block-level prefix cache。

### executor 从「一次一个 task 跑到底」改成调度器驱动

上一节的 FIFO executor 一次只跑一个 task：长 prompt 会挡住所有短请求，而
`frontend/interleave.h` 的 `InterleavedSessions`（0→1 已在 [11](11-prefill-forward.md) 落地）
已经把 prompt 切片、round-robin 与 per-sequence 计时做好了。接线的形状：

- executor 持有 `scheduler::Scheduler` 与 `InterleavedSessions<ModelT>`，**只有一个线程**
  驱动它们（两者都不是线程安全的）。connection 线程只入队，不再调用模型。
- 一个 task 的生命周期在 executor 上分裂成三段：`admit`（把 `GenerateQuery` 变成
  sequence，命中 prompt cache 时把 `prefix_source` 传给 `submit`）→ `drain`（反复
  `run_once`）→ `finish`（写响应、放 writer）。**admission 必须在 executor 线程发生**，
  否则连接线程无法在池满时同步回 503。
- `max_concurrency` = `AdmissionLimits::max_sequences`，是 operator 的配置而不是源码常量；
  `/model` 如实上报，server gate 的 rejection leg 按该值填满队列，另有 interleaving
  leg 用第二次生命周期（`--max-concurrency 2`）断言「短请求的首 token 在长请求还在
  decode 时到达、`active` 达到 cap、两条流都等于各自的 CLI greedy dump」——这条
  leg 在 `max_concurrency = 1` 上必失败，所以它钉的是并发本身，不是它的声明。
  mixed-traffic leg 用同一个生命周期把两种 owner 同时跑起来：一条长 SSE 流 + 排队的
  `n>1`、`/score` 与普通 generation。它断言对账等式在**每一次**采样都成立（跨 owner
  交接也不能丢 task）、每种 kind 落进自己的 bucket——这条是对账等式看不出的失败模式，
  也是「executor 有两个 owner」这件事唯一可观察的接口。
- 「谁现在能跑」由 scheduler 决定，不由 TaskQueue 的 FIFO 顺序决定。TaskQueue 退化为
  一个 admission 队列：满了就 503，装在里面的 task 等 executor 有空位。

**已落地的形状**（`inference/apps/server/main.cpp` 的 `run_executor`）：

- 每个 task 有一个 `DrivenGeneration`（writer、`GenerationStats` guard、prompt 副本、
  deadline、stream 状态）。它由 `live` 表持有，而不是 executor 的栈帧——sequence 在之后
  某次 `run_once` 才结束，入队的那个时刻无法回包。
- block 池由 `BlockManager(kKvBlockTokens, 每序列整段 context × max_concurrency)` 构造，
  `min_decode_headroom = context_length`：admission 一次性认领**整条 sequence**（prompt +
  最多 context 的 decode），因为池表达的是"一个请求运行期间可以占多少 KV"，而不是它已经
  算了多少。池因此永远装得下 cap 允许的请求，`kv pool exhausted` 在 server 上不可达；
  它只在 device KV 真正按 block 分配（[11](11-prefill-forward.md) OPEN）之后才会成为
  一个真约束。
- stream 头的 200 只在 **admitted 之后**发：被拒的请求还能是一条状态行，而不是一个空
  200。模型调用失败时 stream 已经在客户端手里，错误只能带内发
  （`data: {"error":...}`），非 stream 仍回 500。
- 能交给 driver 的请求是 `!speculative`，**包括 `n>1`**。`n>1` 是同一个 request、同一条
  prompt：driver 先跑 sample 0 的 sequence，prompt 喂完的那一刻把它 clone 成 group 的
  source，之后每个 sample 用 `seed + i` 从这份 source 起跑（与 `generate_samples` 同一
  套语义，逐 token 相等由 `frontend.interleave` 断言）。因此 group **任何时刻只占 1 个
  sequence slot**，不是 n 个：单 stream 上 n 个 sample 的工作量本来就一样，而一次占 n 个
  slot 只会饿死在它旁边到达的请求。**succession 在同一个调用里完成**：`end_sample` 结束
  前一个 sample 的 sequence（slot 立即空出来），紧接着 `start_sample` 为下一个 sample
  申请 admission，所以 cap 永远拦不住它；唯一可能的拒绝是 pool 装不下 cap 声明的那一份，
  那时请求以 5xx 失败，而不是等一块没人会释放的 KV。
  **admission 先于 clone**：被拒时不必做一次 27B 全量 `clone_state`（数百 MB）再丢掉。
- 上面是 scheduler 的 bookkeeping pool。paged backend 的实际 KV 容量另由
  `INSTINCT_KV_ADMISSION` 把关（默认值见 [29](29-serving-build-defaults.md)）：放不下时请求
  排队，单请求超过整个 pool 才回 503。
- `/score` 与 MTP 仍走串行路径（各自一个 model owner），靠 `DeferredTask` 排队：executor
  一旦持有它就不再从队列取，FIFO 顺序因此保持不变。串行请求只在 `live` 为空时开跑——
  两个 model owner 同时存在会互相破坏。server gate 的 mixed-traffic leg 覆盖这条路径：
  它让两种 owner 同时持有 task 并逐次采样对账等式。
- prompt cache 的写入点从串行 driver 的 prefill 改成 driver 的 `PromptSink`：prompt 刚
  喂完、还没采样第一个 token 的那个瞬间，用 `adopt_prefilled` 克隆一份进 LRU。exact hit
  不重写（否则同一条 prompt 会占两个 entry 并挤掉仍热的邻居）。**代价**：串行路径是
  "prefill 出一条新 session 再 move 进 cache"，零额外拷贝；driver 里那条 session 归
  driver 所有，进 cache 只能 clone。27B 上约 64 MiB KV + 159 MB GDN 的 D2D copy（[11](11-prefill-forward.md)
  的 clone 数字），发生在 executor 线程的一次 `run_once` 中间，会顺带推迟其他 live
  sequence 的下一步。这是交错执行换取"不重复 prefill"的必然开销；block-level prefix
  cache 接线后（[11](11-prefill-forward.md) OPEN）才有机会省掉它。
- `GenerateResult::prompt_fed` / `ScoreResult::prompt_fed` 是这条 request 自己的 model
  调用真正 forward 的 prompt token 数，由产生它的那个 driver 就地填写：`Session` 驱动的
  路径读 `Session::position()`，raw-state 路径由 prefill 循环累加（`prefill_forward_cancellable`
  的 `fed` 出口），driver 把 slot 的计数搬进 result。于是**两个 driver 用同一份逻辑**，
  server 只做求和：`prompt_n` 是各 result 的 `prompt_fed` 之和，adopted 的 prefix 进
  `cache_n`；串行路径在 result 出现之前就 prefill 了 cache source，那份数由
  `AcquiredPrompt::fed_tokens` 带回来再加进去。prompt 未喂完就被取消时报 0
  （`prompt_n + cache_n` 只有"整条"或"零"两种取值），prompt 喂完了才在 decode 阶段被取消
  的请求照实报整条。group 中途取消时按 `generate_samples` 的契约补齐结果（形状见 HTTP 段
  的 `timings` 说明），补的那些贡献 0。
- driver 抛异常是唯一的"sequence 无法自己结束"的情况：`abort_live` 给所有活着的请求回
  500 并释放它们，而不是让 executor 带着一张孤儿表继续跑。

**为什么不是加线程**：模型在单 stream 上跑，多线程只会争同一块设备；交错的价值来自
切分，不来自并行。这也是 [11](11-prefill-forward.md) 说的 serial chunk scheduler。

**代价**：单个 task 的 `queue_ms` 语义变成「入队 → 第一次被 `step()` 选中」，而
`prompt_ms` / `predicted_ms` 不再等于整段 wall time（它们现在只算自己那条 sequence 的
模型时间，见 interleave 的 per-sequence 计时）。读数的可比性由 readout suite 的
`decode_steps` / token 数保证，不由 wall time 保证。`max_concurrency = 1`（默认）时
`live` 至多一条，行为与之前的 FIFO executor 逐条等价，gate 与 baseline 因此不变。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 只保留 one-shot `generate` | 无法 streaming、chunked prompt 或取消 |
| 在 Session/streaming 之前先做 HTTP server | 没有可复用的 per-request 状态机与取消语义 |
| Session 内加锁/线程安全 | state 属于一条 sequence；并发应由每请求一个 Session + scheduler 负责 |
| server 层 mutex 串行 generation | 无法把 admission 与执行分离，慢客户端会在持锁期间写 SSE；改用 bounded admission 队列 + 单 executor |
| callback 返回 void | 调用方无法主动停止，serving 无法取消 |
| 在 sampler 内屏蔽 stop token | stop 是 post-sampling 终止条件；mask 会改变采样分布，终止语义应统一在 Session/driver 层 |
| server 直接持有 Session 跑循环以取得取消控制 | 需要复制 driver 循环并绕过 `GenerateRequest::cancel`；取消改由 request 级 predicate 表达 |
| speculative 归因只放 `/stats` | 进程级累计 counter 在并发下无法归因到单个 request；响应内 flat counter 才能按请求算 accept rate，且复用 `/stats` 的 key |
| 不做 prompt cache（每次重新 prefill） | 重复 prompt 的 prefill 是主要固定成本；LRU exact cache 是最小的 0→1 |
| 直接上通用 block-level prefix cache | 需要 block table、任意 token prefix 指纹与更复杂的 eviction；先做 prompt LRU + n=1 prefix extension，block-level 的簿记层已在 [11](11-prefill-forward.md) 落地 0→1，接线到 executor 与 GDN state 的处理仍 OPEN |
| 第一版 cache 覆盖 stream 的 `n>1` | SSE 只支持单序列；`stream=1&n>1` 在解析期 400 |
| 给 executor 加线程以「并发」 | 模型在单 stream 上跑，多线程只争同一块设备；交错的价值来自 prompt 切片，引擎侧已有 `InterleavedSessions` |

**组合路径的端到端断言（2026-11-09）**：`Scheduler::step_batch` →
`InterleavedSessions::run_batch` → `ModelT::decode_batch` 这条 seam 此前只被分段覆盖：
`frontend.interleave` 用 CPU fallback（其 group 用例靠 `RecordingModel` 记录 batch
宽度）；`models.cuda_real_model` 的 batch 用例**自己构造** per-session state 数组；
server parity harness 的 ctest 只跑它自己的单测、默认 `max-concurrency 1`。也就是
「调度器构造 state 指针、pasts 与 scratch」这一步没有任何端到端断言——那里的顺序或
记账错误能通过全部既有门。现在 `test_cuda_real_model` 的 `check_interleaved_streams`
在真实 27B 上跑 c=2/4/8：每个 session 一段 4-token prompt（恰一个 chunk）与 12 个
greedy token，串行参照是同一个 frontend 对同一 prompt 的 `generate()`；断言每个
session 的 token 流**逐 token 相等**，并且包装后的 `decode_batch_argmax` 记录到的
**最大 group 宽度恰为 c**（否则「一次只跑一个 session」也能通过这条 parity）。
实测：c=2/4/8 的 group 宽度就是 2/4/8，全部 session 匹配串行流，block 池整份归还，
**未发现 fault**。一个必要条件：调度器每轮只喂一个 prefill chunk，所以 decode 预算
必须长于最后一个 prefill 轮次，否则 group 永远到不了宽度 c（首版 8–10 token prompt +
6 token 预算在 c=4 上只到宽度 3，正是这条断言把它暴露出来）。**“最宽”之后又换成
逐步断言（2026-11-09）**：recorder 记录每一次 model call，用例要求“最后一个 prompt
chunk 之后的每个 round、直到第一个 session 完成被上报”期间每一步的宽度恰为 c——
只在一次 step 上凑满整组、之后收窄的 driver 会失败。实测宽度序列（c=2
`1 2 2 2 2 2 2 2 2 2 2 1`；c=4 `1 2 3 4 4 4 4 4 4 4 4 3 2 1`；c=8
`1 2 3 4 5 6 7 8 8 8 8 7 6 5 4 3 2 1`）把 ramp/plateau/drain 三段都显式打出来：左侧
ramp 与右侧 drain 的收窄分别来自“每轮一个 prefill chunk”和 session 按开始顺序结束，
**所有 session 都活着时没有任何一步收窄**。完成后的收窄之所以合法，是因为 finished
结果比 session 最后一次 decode 晚一个 round 上报，所以窗口右端取在“上报完成的 round”
之前，那一 round 的 decode 已只剩未完成的 session。**两个 core 的组调用计数
（2026-11-09）**：宽度 trace 只覆盖 attention 半边，GDN 半边此前不可观测——
`decode_batch_impl` 每层调一次 `gdn_core_batch` 而没有记录，于是“逐序列调用
per-sequence block”这一被 focus 消除的结构会产出相同的 logits/宽度/流而通过全部门。
`DeviceBatchState` 现在带 `gdn_group_calls`/`attention_group_calls`：每个 step 清零、
每层 core 成功后 +1，组合用例对每一个 batch step 断言其等于模型的层拆分
（27B：48 GDN + 16 attention）；纯观测、无 kernel 变化。**B=1 的两条路径**
  （2026-11-09，同日更新）：同一组计数器把“单序列”变可观测，随后**greedy 单序列在
  默认 driver（`max_batch = 1`，即 `max_concurrency 1`）上也改走
  `decode_batch_argmax(1)`**——ids-only，host 不再下载/扫描 logits 行（这是部署配置里
  最后一段 host 路径）；`accept_sampled` 把设备 id 预取给下一步，host 的
  `sample_next` 只在首个 decode 步用 prefill 的末行 logits。采样（非 greedy）序列仍走
  `Session::decode_pending` 的串行 `decode`（host sampler 需要 logits）。实测 greedy
  在 `max_batch` 1/2 上都是 5 个 argmax 步 × batch 1 × 48/16、0 个 host-logits 步、
  0 个串行步，流与 `generate()` 逐 token 相同；sampled 仍 0 个 group 步。
  **边界**（同日）：设备尾依赖 `Sampler::greedy()`（温度 0、无 penalty、无 logit
  bias）——温度 0 但带 repetition penalty 或 logit bias 的请求必须走 host 路径，否则
  设备 argmax 会静默产出 sampler 不会选的 token；测试对两种边界都断言 0 group 步 /
  5 串行步、与串行 driver 逐 token 相同，且与 plain greedy 的流不同（证明词项真的
  生效）。同一 seam 的**部署 HTTP
层**现在也有门：顶层 ctest 的 `benchmark.server-parity-e2e` 用被测 build 树的
server/CLI 跑 `server_parity.py` 的完整一致性门（server-vs-CLI greedy 流 JSON/SSE、
prompt-cache 记账、stop/EOS、group sampling、logit processor、HTTP 错误契约，以及
interleaving/rejection/telemetry/shutdown leg），短预算（16 prompt / 8 new token、
ephemeral port）下实测 43–47 s；`INSTINCT_TEST_MODEL` 未设置时 harness 自己 exit 77，
无模型 CI 保持绿。此前它只是 `benchmark.server-parity` 这个只跑 harness 单测的入口。

## OPEN

- OpenAI-compatible schema（JSON request body、文本 prompt）何时接入；依赖 tokenizer。
- auth/TLS：独立于 tokenizer，何时需要由部署方式决定。
- tokenizer / chat template 如何包裹 Session（token-ID 边界不变）。
- per-request Session/DeviceModelState 生命周期与复用、CUDA 显存 admission 与
  backpressure。**串行**的 concurrent model 执行已落地（见上文的调度器驱动 executor）：
  `max_concurrency` 条 sequence 在同一线程上交错。executor 侧的 **batching seam** 也已
  落地：`Scheduler::step_batch` 的 mixed group + `InterleavedSessions::run_batch` +
  `ModelT::decode_batch`（27B c=2/4/8 readout `peak_active = C`）；真正让 batch 兑现的
  batch-aware GEMM/prefill 与 group timing 仍归 [11](11-prefill-forward.md)/
  [20](20-serving-ceiling.md)。
- M4 scheduler 落地后，`ModelState` 的 ownership 是否从 Session 迁移到 runtime allocator。
- group sampling（`n>1`）已在 driver 内推进：一次只跑一个 sample，group 只占 1 个
  sequence slot，也不再挡住已交错的 sequence（见上文的 executor 段）。剩下的 OPEN 是
  **按 sample 的 admission 计费**：一个 `n=16` 的请求在最坏情况下占住 1 个 slot 的时间是
  16 条 generation 之和，旁边排队的请求只能等。基于剩余工作量的 admission/调度（让
  group 与普通请求按 token 预算公平分享 slot）归 M4 scheduler。
- continuous batching 的 kernel/prefill 侧归 [11](11-prefill-forward.md) OPEN；
  executor seam 已落地（见上条），不在本 topic 重复。
- body 上限目前完全由 model shape 推出（`request_body_limit`），没有 operator 可调的
  上限：262k context 的模型会强制每连接约 2.9 MB 的 accept 窗口，且 keep-alive 连接
  的缓冲区容量在 `clear()` 后保留。是否需要独立于模型的可配置上限（以及容量回落策略）
  取决于部署侧的连接数预算。
- 连接数上限默认 128，可按部署规模用 `--max-connections` 调整（`/model` 回报实际
  值，gate 在 operator 给了同一档时用它验证 503）；空闲回收已有
  `--idle-timeout-ms`（默认 1 s）。剩下的 OPEN 是它是否还应随内存预算自动推导，
  而非由 operator 给定。
- 空闲连接仍然各自持有一个线程；`idle_timeout_ms` 只是限制它最多占多久。结构性
  解法是把读侧放进单一 poll/epoll 循环、按 fd 记 deadline，请求完整后才交给 handler
  ——那会重写 read 路径与 shutdown drain，属 M4 调度范畴。
- 连接缓冲区容量在 `clear()` 后保留：一个接近上限的请求会让该连接在 keep-alive
  期间持续持有约 2.9 MB，是否在超阈值时 `shrink_to_fit` 取决于上两条的结论。
