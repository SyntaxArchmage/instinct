# instinct

A lightning-fast inference engine for small OSS LLMs on consumer GPUs, with an optional
fine-tuning loop and a recursive self-improvement (RSI) harness.

Status: MVP milestone in progress. Design decisions live in [`docs/design/`](docs/design/).

## Performance

One Qwen3.8-27B Q4_0 model (16 GiB) on a single H800 PCIe 80 GB, measured from
`51db317`, greedy, prompt cache off. All ratios are instinct / llama.cpp. Full
recipe, artifacts, and caveats:
[`docs/design/19-perf-readout.md`](docs/design/19-perf-readout.md).

### Single request

instinct numbers are the readout suite's standard tier (cold-process medians).
llama.cpp numbers are `llama-bench` averages on the pinned `fa3645fe` build
with its standard CUDA configuration (`-fa on -ctk f16 -ctv f16 -b/-ub 128`);
llama.cpp uses a synthetic prompt of the same length, instinct token IDs
`1..N`.

| Prompt | Prefill llama.cpp | Prefill instinct | Ratio | Decode llama.cpp | Decode instinct | Ratio |
|---|---|---|---|---|---|---|
| 128 | 1973.2 t/s | 422.8 t/s | 0.21× | 72.7 t/s | 70.1 t/s | 0.96× |
| 1K | 1892.6 t/s | 411.3 t/s | 0.22× | 72.6 t/s | 68.7 t/s | 0.95× |
| 4K | 1855.8 t/s | 391.4 t/s | 0.21× | 71.9 t/s | 66.1 t/s | 0.92× |
| 32K | 1709.4 t/s | 280.6 t/s | 0.16× | 67.0 t/s | 53.0 t/s | 0.79× |

Decode is weight-bandwidth bound: ~111 t/s at 16 GiB and ~1.9 TB/s
([20](docs/design/20-serving-ceiling.md)); instinct reaches 63% at 128 tokens
and 48% at 32K. Prefill remains the serving-ceiling bottleneck.

### Batched serving

32 prompt tokens / 32 new tokens per request, N requests released at once,
prompt cache off. instinct uses the `batch` tier (group forward,
`max_concurrency=8`, medians of two matrix runs); llama.cpp uses
`llama-server -np N` with the same f16-KV/FA-on setup (medians of three
bursts).

| Concurrency | llama.cpp | instinct | Ratio |
|---|---|---|---|
| c=2 | 89.3 tok/s | 88.3 tok/s | 0.99× |
| c=4 | 123.2 tok/s | 102.2 tok/s | 0.83× |
| c=8 | 133.7 tok/s | 137.0 tok/s | 1.02× |

Batched aggregate is at parity except at c=4, where instinct leaves the only
clear gap ([19](docs/design/19-perf-readout.md)).

### Notes

llama.cpp runs f16 KV while instinct runs f32 KV, so the long-context decode
gap includes KV bandwidth. The 2026-11-08 table used llama.cpp's f32-KV/no-FA
parity recipe on llama-server; the pinned build can no longer run that recipe
at 4K, so this readout uses llama.cpp's standard CUDA configuration. Throughput
only: CUDA currently flips a near-tie at 128 tokens and `logits-128` is red;
parity details and the recipe change are in
[19](docs/design/19-perf-readout.md) and
[`benchmark/README.md`](benchmark/README.md).
