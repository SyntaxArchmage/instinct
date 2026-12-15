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
Single-request instinct numbers are from `7fbe640` (2026-12-15,
standard tier, cold-process medians); the llama.cpp reference is the
pinned `fa3645fe` build (2026-11-10).

| Prompt | Prefill llama.cpp | Prefill instinct | Ratio | Decode llama.cpp | Decode instinct | Ratio |
|---|---|---|---|---|---|---|
| 128 | 1973.2 t/s | 3269.7 t/s | 1.66× | 72.7 t/s | 88.2 t/s | 1.21× |
| 1K | 1892.6 t/s | 3268.9 t/s | 1.73× | 72.6 t/s | 85.9 t/s | 1.18× |
| 4K | 1855.8 t/s | 2872.2 t/s | 1.55× | 71.9 t/s | 85.5 t/s | 1.19× |
| 32K | 1709.4 t/s | 1353.3 t/s | 0.79× | 67.0 t/s | 72.0 t/s | 1.07× |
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

### Background serving

`--serve-mode background` is the throughput-first serving path for unattended
work; the default is `foreground`. Both run on the same fixed background
trace, one server per mode, so the only difference is the serving path. The
focus metrics are total output tokens per second and makespan (batch wall
time); completion p50 and p99 are the fairness signals. Scenarios and the
metric definitions are in
[`benchmark/harness/background-readout.md`](benchmark/harness/background-readout.md).

<!-- background-readout:begin -->
| scenario | default tokens/s | background tokens/s | delta | range overlap | default makespan | background makespan | default p99 | background p99 |
|---|---|---|---|---|---|---|---|---|
| bg-n16-burst | 78.89 | 78.34 | -0.7% | n/a (1 run) | 51.44 s | 51.80 s | 51.44 s | 51.80 s |
| bg-n256-burst | 91.85 | 95.20 | +3.6% | n/a (1 run) | 680.32 s | 656.40 s | 674.68 s | 650.76 s |
| bg-n64-burst | 99.38 | 101.04 | +1.7% | n/a (1 run) | 158.82 s | 156.22 s | 158.82 s | 156.22 s |
| bg-n64-poisson | 78.23 | 80.92 | +3.4% | n/a (1 run) | 167.26 s | 161.70 s | 167.26 s | 161.70 s |
<!-- background-readout:end -->

Regenerate the CSV and this table from a readout directory:

```bash
python3 benchmark/harness/readout_report.py report \
  --root var/readout/bg-matrix-s1 \
  --csv benchmark/readout/background.csv \
  --readme README.md
```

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
