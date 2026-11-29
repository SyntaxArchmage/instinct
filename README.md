# instinct

A lightning-fast inference engine for small OSS LLMs on consumer GPUs, with an optional
fine-tuning loop and a recursive self-improvement (RSI) harness.

Status: MVP milestone in progress. Design decisions live in [`docs/design/`](docs/design/).

## Performance

One Qwen3.8-27B Q4_0 model (16 GiB) on a single H800 PCIe 80 GB, greedy, prompt
cache off. All ratios are instinct / llama.cpp. Full recipe, artifacts, and
caveats:
[`docs/design/19-perf-readout.md`](docs/design/19-perf-readout.md).

Every recorded standard/smoke run is also exported as one row of
[`perf-read-out.csv`](perf-read-out.csv) (filter `dirty=false`, `status=ok`,
`gate_status=pass`, and `parity=ok` for the clean gate-pass measurement):

```bash
python3 benchmark/harness/bench.py report \
  --baseline benchmark/baseline/expected-h800-qwen38-q4_0.json \
  --csv perf-read-out.csv \
  --readme README.md
```

This regenerates the CSV and the marked single-request and batched-serving
tables below on the measuring host, from the gitignored
`benchmark/results/readout` plus the committed llama.cpp and serving references.
The single-request table uses the latest clean standard run with
`gate_status=pass` and `parity=ok`; with `--baseline` it also requires the
gate's `baseline_id` and the run's tier digest to match that baseline.

### Single request

instinct numbers are the readout suite's standard tier (cold-process medians).
llama.cpp numbers are `llama-bench` averages with its standard CUDA
configuration (`-fa on -ctk f16 -ctv f16 -b/-ub 128`); llama.cpp uses a
synthetic prompt of the same length, instinct token IDs `1..N`.

<!-- perf-readout:begin -->
Single-request instinct numbers are from `e3e1095` (2026-11-29,
standard tier, cold-process medians); the llama.cpp reference is the
pinned `fa3645fe` build (2026-11-10).

| Prompt | Prefill llama.cpp | Prefill instinct | Ratio | Decode llama.cpp | Decode instinct | Ratio |
|---|---|---|---|---|---|---|
| 128 | 1973.2 t/s | 2213.4 t/s | 1.12× | 72.7 t/s | 84.3 t/s | 1.16× |
| 1K | 1892.6 t/s | 2364.8 t/s | 1.25× | 72.6 t/s | 82.5 t/s | 1.14× |
| 4K | 1855.8 t/s | 2146.7 t/s | 1.16× | 71.9 t/s | 81.2 t/s | 1.13× |
| 32K | 1709.4 t/s | 1081.0 t/s | 0.63× | 67.0 t/s | 68.6 t/s | 1.02× |
<!-- perf-readout:end -->

Decode is weight-bandwidth bound: ~111 t/s at 16 GiB and ~1.9 TB/s
([20](docs/design/20-serving-ceiling.md)); instinct reaches ~65% at 128 tokens
and ~49% at 32K. Prefill remains the serving-ceiling bottleneck.

### Batched serving

32 prompt tokens / 32 new tokens per request, N requests released at once,
prompt cache off. instinct uses the `batch` tier (group forward,
`max_concurrency=8`, medians of two matrix runs; c=1 from the matched server
run); llama.cpp uses `llama-server -np N` with the same f16-KV/FA-on setup
(medians of three bursts; c=1 from the matched server run). Aggregate =
N × 32 / end-to-end request wall, so it includes prefill and is lower than the
decode-rate columns above.

<!-- perf-serving:begin -->
Batched-serving numbers are from the `5975179` readout (2026-11-10, not re-run since).

| Concurrency | llama.cpp | instinct | Ratio | per-request wall (llama / instinct) |
|---|---|---|---|---|
| c=1 | 56.6 tok/s (1.77 req/s) | 60.5 tok/s (1.89 req/s) | 1.07× | 0.565 / 0.529 s |
| c=2 | 89.3 tok/s (2.79 req/s) | 88.3 tok/s (2.76 req/s) | 0.99× | 0.708 / 0.724 s |
| c=4 | 123.2 tok/s (3.85 req/s) | 102.2 tok/s (3.20 req/s) | 0.83× | 1.037 / 1.238 s |
| c=8 | 133.7 tok/s (4.18 req/s) | 137.0 tok/s (4.28 req/s) | 1.02× | 1.893 / 1.811 s |
<!-- perf-serving:end -->

c=1/c=2/c=8 are at or slightly above parity; c=4 is the only clear gap
([19](docs/design/19-perf-readout.md)). At c=1 the same 32/32 request measures
prefill 382.6/257.6 t/s and decode 70.4/70.2 t/s. The old table's
"single-request decode 57.1" was this c=1 aggregate, not a decode rate;
comparing it with instinct's decode rate is one reason the old 1.26× was not
like-for-like.

### Notes

llama.cpp runs f16 KV while instinct runs f32 KV, so the long-context decode
gap includes KV bandwidth. The 2026-11-08 table used llama.cpp's f32-KV/no-FA
parity recipe on llama-server; the pinned build can no longer run that recipe
at 4K, so this readout uses llama.cpp's standard CUDA configuration. Throughput
only: at 128 tokens CUDA's generation flips one greedy near-tie against
llama.cpp (`generation-128` is advisory; `generation-64` stays blocking), while
the logits drift is int8 activation quantization/association order;
`logits-128` uses atol=0.52 (the logits' top-1/top-10 still agree). Parity
details and the recipe change are in
[19](docs/design/19-perf-readout.md) and
[`benchmark/README.md`](benchmark/README.md).
