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
Single-request instinct numbers are from `aaacc21` (2026-12-16,
standard tier, cold-process medians); the llama.cpp reference is the
pinned `fa3645fe` build (2026-11-10).

| Prompt | Prefill llama.cpp | Prefill instinct | Ratio | Decode llama.cpp | Decode instinct | Ratio |
|---|---|---|---|---|---|---|
| 128 | 1973.2 t/s | 3284.5 t/s | 1.66× | 72.7 t/s | 88.5 t/s | 1.22× |
| 1K | 1892.6 t/s | 3370.7 t/s | 1.78× | 72.6 t/s | 87.1 t/s | 1.20× |
| 4K | 1855.8 t/s | 2973.3 t/s | 1.60× | 71.9 t/s | 86.2 t/s | 1.20× |
| 32K | 1709.4 t/s | 1407.0 t/s | 0.82× | 67.0 t/s | 72.3 t/s | 1.08× |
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

### Personal KV cache

The paged-radix backend (`backend: paged_radix`, CUDA only; default remains
`contiguous_snapshot`) stores full-attention KV in a shared block pool. Block ids
and refcounts are owned by `scheduler::BlockManager`; `clone_state` for
`PrefillCache` hits, group samples and checkpoints retains the source's full
blocks zero-copy and allocates a fresh tail block only when the source ends
mid-block (copying just the partial tail rows). Appends allocate fresh blocks,
so shared full blocks stay immutable; offload/reload writes a fresh image.
Paged attention is bitwise with the contiguous path, and the existing
`Session`/`InterleavedSessions` stack is unchanged.

With the CUDA prompt cache enabled, `--kv-cache-config` accepts a JSON file
such as `{"schema":"kv-cache-config.v1","kv_tier":"host_offload","idle_prefetch":true}`.
After 50 ms without work, the executor reloads at most one recent host entry
that fits without eviction. A request arriving during the copy can still wait
for it. Both `idle_prefetch` and `async_offload` require `host_offload` and
default to `false`; they can be enabled independently.

The table below includes the exact-hit clone benchmark (a second identical
request after a 4096-token aligned prompt, isolating clone + one decode token
from prefill), a suffix-hit benchmark (a cached 4096-token prompt extended by a
fresh 32-token suffix, the multi-turn hit: clone plus the suffix prefill at
depth), cold paged prefill benchmarks with two-row/GQA-paired paged prefill
kernels, and a cold paged decode benchmark (prefill a 512-token prompt, then
time 64 decode tokens with the server's `predicted_ms`). On workloads that
also prefill a suffix, hit latency is still dominated by prefill compute rather
than clone; GDN recurrent state and partial tails are still copied, the pool is
preallocated, and `PagedRadixCache` token-hash `probe/take/insert` is still not
wired into serving.

<!-- kv-cache-readout:begin -->
Paged KV benchmark on Qwen3.8-27B Q4_0 (H800 GPU 0; medians of alternating A/B reps; scenario notes in benchmark/readout/kv-cache.csv):

| scenario | metric | before | after | delta | reps |
|---|---|---|---|---|---|
| paged_radix_clone-exact-hit-4096 | prompt_ms | 1.395 ms (9b0b05b) | 0.762 ms (138bc5b) | -45.4% | 3 |
| paged_radix_clone-exact-hit-4096 | wall_ms | 2.336 ms (9b0b05b) | 1.817 ms (138bc5b) | -22.2% | 3 |
| paged_prefill-p2048-chunk128 | prompt_ms | 720.726 ms (9aab431) | 650.480 ms (514c726) | -9.7% | 3 |
| paged_prefill-p4096-chunk512 | prompt_ms | 7844.831 ms (9aab431) | 7551.431 ms (514c726) | -3.7% | 3 |
| paged_decode-p512-chunk128-new64 | predicted_ms | 746.334 ms (1b4f88a) | 690.800 ms (99be191) | -7.4% | 3 |
| paged_suffix_hit-p4096-suffix32-chunk128 | prompt_ms | 78.175 ms (471cb9c) | 35.684 ms (3706863) | -54.4% | 3 |
<!-- kv-cache-readout:end -->

Regenerate the CSV and table from two server builds, or rebuild the README
block from the committed CSV:

```bash
python3 benchmark/harness/kv_cache_bench.py bench \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --base-server /tmp/base/build-cuda-release/inference/instinct-server \
  --candidate-server build-cuda-release/inference/instinct-server \
  --workload exact-hit --prompt-tokens 4096 --reps 3 \
  --csv benchmark/readout/kv-cache.csv --readme README.md

python3 benchmark/harness/kv_cache_bench.py bench \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --base-server /tmp/base/build-cuda-release/inference/instinct-server \
  --candidate-server build-cuda-release/inference/instinct-server \
  --workload suffix-hit --prompt-tokens 4096 --suffix-tokens 32 --reps 3 \
  --csv benchmark/readout/kv-cache.csv --readme README.md

python3 benchmark/harness/kv_cache_bench.py bench \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --base-server /tmp/base/build-cuda-release/inference/instinct-server \
  --candidate-server build-cuda-release/inference/instinct-server \
  --workload prefill --prompt-tokens 2048 --prefill-chunk 128 --reps 3 \
  --csv benchmark/readout/kv-cache.csv --readme README.md

python3 benchmark/harness/kv_cache_bench.py bench \
  --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
  --base-server /tmp/base/build-cuda-release/inference/instinct-server \
  --candidate-server build-cuda-release/inference/instinct-server \
  --workload decode --prompt-tokens 512 --max-new-tokens 64 --reps 3 \
  --csv benchmark/readout/kv-cache.csv --readme README.md

python3 benchmark/harness/kv_cache_bench.py report \
  --csv benchmark/readout/kv-cache.csv --readme README.md
```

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
