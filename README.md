# instinct

A lightning-fast inference engine for small OSS LLMs on consumer GPUs, with an optional
fine-tuning loop and a recursive self-improvement (RSI) harness.

Status: MVP milestone in progress. Design decisions live in [`docs/design/`](docs/design/).

## Performance

One Qwen3.8-27B Q4_0 model (16 GiB) on a single H800 PCIe 80 GB, greedy, prompt cache
off. The llama.cpp column is the matched run recorded in
[`docs/design/19-perf-readout.md`](docs/design/19-perf-readout.md) (2026-11-08,
`-fa off -ctk f32 -ctv f32 -b/-ub 128 --cache-ram 0`); the instinct column was
re-measured on the current tree (2026-11-09) with the same recipe.

| Workload | llama.cpp | instinct | instinct / llama.cpp |
|---|---|---|---|
| Single-request decode | 57.1 t/s | **72.0 t/s** | **1.26×** |
| Batched c=2 (32 prompt / 32 new) | 83.3 tok/s (2.60 req/s) | **85.1 tok/s** (2.66 req/s) | **1.02×** |
| Batched c=4 | 107.2 tok/s (3.35 req/s) | **99.2 tok/s** (3.10 req/s) | **0.93×** |
| Batched c=8 | 121.2 tok/s (3.79 req/s) | **127.0 tok/s** (3.97 req/s) | **1.05×** |
| Prefill 1K | 1485 t/s | ~371 t/s | ~0.25× |
| Prefill 4K | 1760 t/s | ~332 t/s | ~0.19× |
| Prefill 32K | 1708 t/s | ~192 t/s | ~0.11× |

The batched rows are aggregate output tokens per second over one burst of N
requests (`aggregate = req/s × 32`); per-request wall time at c=2/4/8 is
0.75/1.29/2.02 s. The prefill rows are the matched run in
[`docs/design/20-serving-ceiling.md`](docs/design/20-serving-ceiling.md) §4
(instinct 32K ≈ 191.6 t/s; the 1K/4K instinct values follow from the recorded
4.0×/5.3×/8.9× ratios). Batched decode is now at parity with llama.cpp
(0.93–1.05×); single-request decode is 1.26× llama.cpp; prefill is still
4–9× behind and is the current serving-ceiling bottleneck.
