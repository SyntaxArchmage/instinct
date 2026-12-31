# Mixed prefill/decode step（analysis）

## Context

论文 §4.5：请求少且条数每步在变时，decode 行填不满线性层的 tile；把等待中的 prompt chunk 放进
同一次 forward，权重只读一次。

实测（H800，8K 上下文，单次 forward 的耗时）：1 行 11.8 ms，4 行 13.4 ms，128 行 38.3 ms，
132 行 50.4 ms。超过 128 行多读一遍权重，所以 chunk 取 124。

## 实现

- `kv-cache-config.v1` 的 `mixed_prefill`（默认关），配合 `prefill_chunk`。
- 调度器原有策略下，只有一个 prefill chunk 时它和 decode 在同一组；这种组走一次
  `forward_mixed`。
- chunk 行在前、decode 行在后。attention 和 recurrent core 按部分分别跑；MLP 和 lm_head 对
  全部行跑一次。需要 logits 的行（chunk 末行和各 decode 行）是连续的。
- 只支持 paged state。没有新 kernel。
- attention 和 GDN 的投影层仍分两次读权重。

## 验证

4 个并发请求（含 3K token prompt），合批开/关生成的 token 完全一致，合批 12 步。
480 请求、`lanes=4` 的回放触发 3594 个 mixed step。固定 chunk 为 124 时 wall 从 924 降至
896 s，但默认 chunk 128、合批关只需 886 s。保留默认值，端到端结果见
[benchmark/serving-defaults.md](../../benchmark/serving-defaults.md)。

## OPEN

- 两个以上序列同时 prefill 时不合批。
- attention / GDN 投影层合批。
- `prefill_chunk` 是固定值，没有按当前 decode 行数取 `128 - d`。
- 不用 persistent kernel：launch 间隙的收益有限（旧 profile 约占 decode 步 8%），常驻 kernel
  难以保留按 shape 生成的版本。CUDA graph 是更便宜的候选，需先重新 profile。
