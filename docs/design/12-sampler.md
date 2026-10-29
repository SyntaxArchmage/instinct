# 12 — sampler：logits → token

## Context

[11](11-prefill-forward.md) 已经产出 last-token logits。生成还需要把 logits 变成 token；
这一步与 model 权重无关，可以独立实现和测试。decode + KV cache 已在 11 实现，sampler
先按单序列、CPU reference 做。

## Decision

### 1. 位置与接口

`inference/include/runtime/sampler.h`、`inference/src/runtime/sampler.cpp`，独立 target
`instinct_runtime`。不依赖 kernel / models。

```cpp
struct SamplerConfig {
    float temperature = 1.0f;  // 0 = greedy; finite and >= 0
    int top_k = 0;             // 0 disables
    float top_p = 1.0f;        // (0, 1]; 1 disables
    std::uint64_t seed = 0;    // consumed by the constructor

    // Repetition penalties over the last penalty_last_n accepted tokens.
    int penalty_last_n = 0;      // 0 disables all three
    float penalty_repeat = 1.0f; // > 0; divides positive logits, multiplies others
    float penalty_freq = 0.0f;   // subtract count * freq
    float penalty_present = 0.0f; // subtract once for any repeat

    // Keep tokens with prob >= min_p * max prob; 0 disables. Appended last so
    // positional initializers keep their meaning.
    float min_p = 0.0f;

    // Per-token logit additions, applied before penalties. Token IDs are
    // checked against the vocab at sample time; duplicates add together.
    std::vector<std::pair<std::int32_t, float>> logit_bias;

    // Typical sampling over the already-truncated set; 1 disables.
    float typical_p = 1.0f;
};

struct SampleResult {
    std::int32_t token = 0;
    float logprob = 0.0f;      // greedy returns 0, penalties return 0 too
};

class Sampler {
public:
    explicit Sampler(SamplerConfig config);
    void accept(std::int32_t token);  // prompt tokens before the first sample()
    SampleResult sample(const float* logits, int vocab);
};
```

一个 `Sampler` 对应一条序列；内部持有 `std::mt19937_64` 与候选 scratch，不是 thread-safe。
copy 被删除，RNG state 只能 move，避免静默复制随机流。

模块切分：frontend 负责把 request 参数映射成 `SamplerConfig`；runtime 负责
temperature / top-k / top-p / min-p、inverse CDF 与 RNG；未来 GPU sampling backend
走同一语义。

### 2. 算法

1. 校验所有 logits 为 finite；非 finite 抛 `std::invalid_argument`。
2. `temperature == 0`：greedy argmax；相等时取更小的 token index。
3. 否则用 `logit - max_logit` 做数值稳定，再乘 `1/temperature` 做 softmax。
4. `top_k`：对候选做 `partial_sort`，保留前 k；logit 相等时 index 小的优先。
5. `top_p`：按概率降序（有 top-k 时只在 top-k 内）累加，保留最小前缀使累计 >= p；
   至少保留一个 token。
6. `min_p`：保留 `weight >= min_p * max_weight` 的 token。weight 已经过
   `logit - max_logit` 归一化，因此 `max_weight == 1`，阈值就是 `min_p`。
   min_p 单独启用时不做排序：它与候选顺序无关，直接单遍扫描、按 log-space 阈值
   `(logit - max_logit) / T >= log(min_p)` 保留并累加权重，再对保留集合做 inverse CDF。
   min_p 与 top-k / top-p 同时启用时取交集：先在 top-k 内排序、再按 top-p 累计，
   任一条件先到就停止；min_p 只可能进一步收紧前缀。`min_p == 0` 时整条路径是 no-op。
7. `typical_p < 1` 时在**已截断集合**上做 typical sampling：先按 `p_i = w_i / total`
   计算熵 `H = -Σ p_i log p_i`，再按 `| -log p_i - H |` 升序累加 `p_i`，直到累计 >=
   `typical_p`（至少保留一个 token）。最终集合是典型性前缀，采样与 logprob 在它上面
   renormalize。`typical_p == 1` 关闭；temperature 0 直接 argmax，不走该路径。
   注意顺序：本实现是 top-k → top-p → min-p → typical，而 llama.cpp 默认 chain 是
   typical 在 top-p/min-p 之前、temperature 最后；本 sampler 从开始就是
   temperature-before-truncation，不承诺 sampler-chain 级 parity。
8. 用 inverse CDF 从保留集合采样：`uniform(0,1) * total`，落在哪个累计区间就取哪个 token。
9. 返回 `{token, logprob}`；`logprob = log(weight / total)`，其中 `total` 是截断并
   renormalize 后的保留集合质量和。greedy 的 `logprob = 0`（确定性策略）。

没有 top-k / top-p / min-p 且 `typical_p == 1` 时不排序，直接按 token 顺序做
softmax + inverse CDF；有 top-k 时只 `partial_sort` 前 k。

top-p 生效时（无论是否同时有 min-p）用自适应排序：没有 top-k 时先 `partial_sort`
前 256 个候选，前缀走完仍未触发截断就翻倍重排（256 → 512 → … → vocab）。nucleus
通常是几十到几千个 token，而全量排序 248k 候选约 21 ms，自适应路径在真实 27B logits
上实测 1.2–5.0 ms（取决于分布熵）。`partial_sort` 的前 k 个元素在 k 变大时不变，所以
翻倍不会重算已走完的前缀；`keep`（有 top-k 时就是 k）同时是翻倍上界，min_p 不会在
top-k 之外扩大保留集。min_p-only 走上面的单遍阈值路径，不付排序成本（typical 开启时
例外，它需要按典型性重排）。typical 自己复用同一套 256 起步的翻倍 `partial_sort`，
比较键换成 `| -log p - H |`，上界是已截断集合大小。

**Logit bias** 与 penalties 一样对 logits 的私有副本执行（调用方数组不被修改），
且先于 penalties 应用，与 llama.cpp 把 `logit_bias` 放在 sampler chain 最前面的顺序
一致。每条是 `(token, bias)`，直接加到该 token 的 logit 上；超出本次 `vocab` 的条目
被忽略，重复 token 的条目累加。`Session` 拒绝 token >= vocab 的请求。bias 必须
finite，所以不支持 `-inf` 封禁；
需要屏蔽时用足够大的负值（parser 限幅 ±1e6）。greedy（temperature 0）也先应用 bias，
因此可以直接改变 argmax。

**Repetition penalties** 在 1 之前、对 logits 的私有副本执行（调用方数组不被修改）；
语义与 llama.cpp 的 `llama_sampler_init_penalties` 一致：

- 窗口是最近 `penalty_last_n` 个 `accept()` 过的 token（环形队列 + 计数表）；
- 重复 token 的 logit `> 0` 时除以 `penalty_repeat`，`<= 0` 时乘以它——直接除会让
  负 logit 变得更可能，所以用乘（llama.cpp 注释里的同一个修正）；
- 再减去 `count * penalty_freq + penalty_present`；
- `sample()` 采样成功后自己 `accept()` 结果，所以 greedy 循环会自我抑制；prompt 的
  token 由 `Session::prefill` 依序 `accept()`，与 llama.cpp server 的
  `common_sampler_accept(..., is_generated=false)` 相同。
- `penalty_last_n == 0` 时整条路径是 no-op，不分配副本。

### 3. 误差与边界

- constructor 校验 temperature / top_k / top_p / min_p / typical_p /
  penalty_last_n / penalty_repeat / penalty_freq / penalty_present，以及 logit bias 的
  token >= 0 与 finite bias；越界抛 `std::invalid_argument`。
- `accept` 校验 token >= 0；`penalty_last_n == 0` 时直接返回。
- `sample` 校验空指针、`vocab <= 0`、NaN / inf logits。
- `vocab == 1`、全相等 logits、`top_k >= vocab`、`top_p` 很小或接近 1 都定义良好。
- softmax 下溢为 0 可接受；最大 token 的 weight 恒为 1，`total >= 1`。
- 错误通道：sampler 是 runtime 对象，非法参数/非 finite logits 抛 `std::invalid_argument`；
  frontend 在进入 sampler 前做 request-level 校验并映射成 HTTP 错误。loader/model 的
  data-facing API 仍用 `optional`/`bool` + `error`。

### 4. 测试

`inference/tests/unit/test_sampler.cpp` 覆盖：

- greedy argmax 与 tie；temperature 0 与 top_k=1 一致。
- top_k 截断；top_p 的 0.45 / 0.55 / 0.81 三档，包含 `cumulative == p` 的边界。
- min_p：0.5 / 0.65 / 1.0 三档、与 top-p / top-k 的交集、平分最大概率的 tie、
  min_p-only 的单遍阈值路径、深截断、top-p + min_p 共用翻倍路径时的截断、
  logprob 在 min_p 子集上 renormalize。
- logit bias：greedy 下改变 argmax、负 bias 压低领先 token、bias 先于 penalty 的顺序、
  温度采样下的分布偏移、超 vocab 条目被忽略、非法 token/NaN bias。
- typical：0.2 / 0.5 两档的保留集合与 renormalize 后的 logprob、top-p/min-p 之后的
  交集、单 token（零熵）、`typical_p=1` 关闭、非法取值。
- temperature 对分布的影响（1.0 vs 0.5，固定 seed 的采样频率）。
- logprob：均匀分布、2-token 分布、top-p renormalize 后的取值；greedy 为 0。
- 相同 seed 可复现，不同 seed 不同。
- adaptive nucleus：flat 分布需要超过 256 的 nucleus（走翻倍路径）、nucleus 外的 token
  永不出现、nucleus 内每个 token 都可能出现、logprob 按 nucleus 而非全 vocab
  renormalize、`top_k` 先于 `top_p` 收紧。
- 非法 config、空 logits、非有限 logits。
- penalties：repeat 的正/负 logit 规则、环形窗口淘汰、presence 只计一次、`sample()`
  自记录导致的 greedy 抑制、调用方 buffer 不被修改、config 校验。
- 真实 vocab 规模 248320 的 smoke。

## Tradeoffs

- adaptive nucleus 每翻倍一次都要重排新增的候选（每次 `partial_sort` 为 O(vocab)），
  且每次访问都重算 `exp`；低熵分布（nucleus 上千）实测 ~5 ms/token。相对模型 forward
  仍可忽略。
- 没有 top-k / top-p 时仍会复制候选（约 1.2 ms/token @248k）；可后续改为直接按 logits
  采样。greedy 不走候选路径（0.17 ms/token）。
- 没有 beam search；MVP 只做单序列采样。
- penalties 的窗口是 token 计数，不是 text 边界；chat template 落地后可能需要按
  消息重置。
- penalties 或 logit bias 激活时每次 sample 复制一份 vocab 大小的 logits
  （248k ≈ 1 MB/token）；两者都关闭的 plain 路径不复制。
- typical 开启时多一遍 retained 集合的 entropy 计算与一次自适应 `partial_sort`
  （比较键为典型性分数）；默认关闭。`Candidate` 携带 weight，draw/entropy 不再重算
  `exp`。
- `std::mt19937_64` + `uniform_real_distribution` 在固定平台/标准库下可复现；跨标准库
  的 bitwise determinism 不承诺。
- seed 在构造时消费，RNG state 属于 sequence；batching / preemption 时需要显式迁移。
  group sampling 的第 i 个 sample 由 frontend 使用 `seed + i`，同一 seed 复现整组；
  prompt 只 prefill 一次，sample 间用 `clone_state` 复制 KV/GDN state；temperature 0
  的 group 请求被拒绝（结果必然相同）。
- Sampler 持有可变 scratch，`sample` 非 const，不能多线程共享。

## Rejected alternatives

| 方案 | 否决原因 |
|---|---|
| 现在做 beam search | MVP 单序列；beam 需要 batch 与 length penalty |
| 用 `std::discrete_distribution` | 权重归一化与实现细节不透明；inverse CDF 更易测试 |
| Gumbel-max 采样 | 与 top-k/top-p 的组合不如显式排序 + CDF 直观 |
| 把 sampler 放进 models/ | sampler 与模型无关，属于 runtime |
| 现在上 GPU sampling | logits 还在 CPU；先把 reference path 跑通 |

## OPEN

- batching / preemption 时 RNG state 如何随 sequence 保存与恢复；跨平台 determinism。
- 多序列 batched sampling 与 KV cache 的接口。
