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
};

struct SampleResult {
    std::int32_t token = 0;
    float logprob = 0.0f;      // greedy returns 0
};

class Sampler {
public:
    explicit Sampler(SamplerConfig config);
    SampleResult sample(const float* logits, int vocab);
};
```

一个 `Sampler` 对应一条序列；内部持有 `std::mt19937_64` 与候选 scratch，不是 thread-safe。
copy 被删除，RNG state 只能 move，避免静默复制随机流。

模块切分：frontend 负责把 request 参数映射成 `SamplerConfig`；runtime 负责
temperature / top-k / top-p、inverse CDF 与 RNG；未来 GPU sampling backend 走同一语义。

### 2. 算法

1. 校验所有 logits 为 finite；非 finite 抛 `std::invalid_argument`。
2. `temperature == 0`：greedy argmax；相等时取更小的 token index。
3. 否则用 `logit - max_logit` 做数值稳定，再乘 `1/temperature` 做 softmax。
4. `top_k`：对候选做 `partial_sort`，保留前 k；logit 相等时 index 小的优先。
5. `top_p`：按概率降序（有 top-k 时只在 top-k 内）累加，保留最小前缀使累计 >= p；
   至少保留一个 token。
6. 用 inverse CDF 从保留集合采样：`uniform(0,1) * total`，落在哪个累计区间就取哪个 token。
7. 返回 `{token, logprob}`；`logprob = log(weight / total)`，其中 `total` 是截断并
   renormalize 后的保留集合质量和。greedy 的 `logprob = 0`（确定性策略）。

没有 top-k / top-p 时不排序，直接按 token 顺序做 softmax + inverse CDF；有 top-k 时只
`partial_sort` 前 k。

### 3. 误差与边界

- constructor 校验 temperature / top_k / top_p；越界抛 `std::invalid_argument`。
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
- temperature 对分布的影响（1.0 vs 0.5，固定 seed 的采样频率）。
- logprob：均匀分布、2-token 分布、top-p renormalize 后的取值；greedy 为 0。
- 相同 seed 可复现，不同 seed 不同。
- 非法 config、空 logits、非有限 logits。
- 真实 vocab 规模 248320 的 smoke。

## Tradeoffs

- `top_p` 且没有 `top_k` 时需要对全部候选排序；248k vocab 实测约 20 ms/token。
  当前 reference path 不是瓶颈，但这是 sampler 的主要性能债。
- 没有 top-k / top-p 时仍会复制候选（约 0.09 ms/token）；可后续改为直接按 logits 采样。
- 没有 repetition / frequency / presence penalty，生成可能循环。
- 没有 min-p、logit bias、beam search；MVP 只做单序列采样。
- `std::mt19937_64` + `uniform_real_distribution` 在固定平台/标准库下可复现；跨标准库
  的 bitwise determinism 不承诺。
- seed 在构造时消费，RNG state 属于 sequence；batching / preemption 时需要显式迁移。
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

- repetition / frequency / presence penalty 的参数与位置。
- min-p、logit bias、typical sampling 是否加入。
- top-p-only 的 full sort 优化（prefix doubling / heap / packed key）。
- batching / preemption 时 RNG state 如何随 sequence 保存与恢复；跨平台 determinism。
- 多序列 batched sampling 与 KV cache 的接口。
