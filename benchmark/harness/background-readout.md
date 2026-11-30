# Background readout: workload matrix and metrics

This is the setup for comparing `--serve-mode foreground` with
`--serve-mode background` on background-shaped traffic. The harness is
`background_trace.py` (trace, replay, metrics) and `background_readout.sh`
(runs each mode on the same trace, several repetitions, and prints the table).

## Workload matrix

A trace is seeded and immutable once generated, so every mode sees identical
requests. Three request classes, weighted and lognormal in length:

| class | weight | prompt median (tokens) | output median (tokens) |
|---|---|---|---|
| chat | 0.4 | 256 | 128 |
| long-prompt | 0.3 | 2048 | 64 |
| long-output | 0.3 | 128 | 512 |

Prompts are clamped to 4096 tokens and outputs to 1024. Token-id ranges are
spaced so no two requests share a prefix, keeping prompt-cache hits out.

Axes to sweep:

- **count** (concurrent background tasks): 16, 64, 256.
- **arrival**: `burst` (all at t=0, the saturated case) or `poisson` with
  `--rate` requests per second (keeps a queue non-empty without a burst).
- **replay concurrency**: how many requests are in flight at the client.
- **server flags held fixed across modes**: `--max-concurrency`,
  `--max-queued`, and the GPU. Mode-specific flags such as
  `--background-prefill-chunk` are passed after `--` and recorded with the run.

## Metrics

- **tokens_per_s**: total output tokens divided by makespan. The primary
  throughput metric for background serving.
- **makespan_s**: time from the first start to the last completion. This is
  the batch's wall time.
- **completion_p50_s / completion_p99_s**: per-request completion time from the
  replay origin. p99 is the fairness signal: a policy that starves a few
  requests raises it even if throughput improves.
- Recorded but not the objective: time to first token and inter-token interval.

A change is a win only if its tokens_per_s range does not overlap the
baseline's across repetitions. Otherwise it is noise and is not committed.

## Scenarios

`--scenario` selects a preset of the matrix above; explicit flags after it
override the preset. Each preset fixes count, arrival, rate, replay concurrency
and the server's `--max-queued`:

| scenario | count | arrival | rate | replay concurrency | max-queued |
|---|---|---|---|---|---|
| `bg-n16-burst` | 16 | burst | - | 16 | 32 |
| `bg-n64-burst` | 64 | burst | - | 64 | 128 |
| `bg-n256-burst` | 256 | burst | - | 256 | 512 |
| `bg-n64-poisson` | 64 | poisson | 2.0 | 64 | 128 |

`--max-concurrency` (the server's executor width) stays at 8 unless a run says
otherwise, so every scenario is measured against the same executor.

## Running

    benchmark/harness/background_readout.sh \
      --model var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf \
      --server build-serve-mode/inference/instinct-server \
      --gpu 1 --port 18080 --out var/readout/bg-n16-s1-burst \
      --scenario bg-n16-burst --modes "foreground background" --reps 3

The runner writes each run's summary, the trace, and a comparison table to
`<out>/table.txt`. To regenerate the table from existing summaries, run
`background_trace.py compare --dir <out>`.

`build-serve-mode` is a CUDA build configured with `-DINSTINCT_WITH_CUDA=ON
-DCMAKE_CUDA_ARCHITECTURES=90`. Use a separate build directory rather than the
shared `build-cuda-release`.

## Current reference numbers

Count 16, seed 1, burst, three repetitions per mode, GPU 1. These establish the
baseline for future comparisons; they are one trace on one GPU and do not
generalize beyond it.

| configuration | tokens/s (mean) | range | makespan (mean) |
|---|---|---|---|
| foreground | 77.34 | 76.38–77.88 | 52.48 s |
| background, chunk 1024 (committed default) | 79.29 | 79.04–79.56 | 51.18 s |
| background, chunk 4096 (measured, not default) | 79.39 | 79.06–80.01 | 51.12 s |
| background, shortest-prompt first (measured, discarded) | 79.98 | 78.79–81.01 | 50.74 s |

The chunk-1024 background mode beats foreground by about 2.5% with
non-overlapping ranges. The 4096 chunk and shortest-prompt ordering overlap the
1024 baseline and are not wins.
