"""Read and verify measured concurrency-four cells without starting any servers."""

import argparse
import csv
import json
import sys
from pathlib import Path

import serving_replay as serving


ENGINES = {'llama': 'llama.cpp', 'vllm': 'vLLM', 'sglang': 'SGLang', 'instinct': 'Pokemon'}
COLORS = {'llama': '#66788d', 'vllm': '#7861b3', 'sglang': '#ce602b', 'instinct': '#007c78'}
FLAGS = {'llama': '-np', 'vllm': '--max-num-seqs', 'sglang': '--max-running-requests',
         'instinct': '--max-concurrency'}
LANES = 4
GOODPUT = 'goodput_5s/100ms_req_s'


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('run', type=Path, help='Measured Matrix directory containing summary.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-effective-four', action='store_true',
                        help='Reject engines whose reported concurrency cap is not four')
    return parser.parse_args()


def load(args, workloads, tiers):
    sys.path.extend([str(serving.SCRIPTS), str(serving.DIAG)])
    with (args.run / 'summary.csv').open(newline='') as stream:
        rows = {row['job']: row for row in csv.DictReader(stream)}
    cells = {}
    for workload in workloads:
        for tier in tiers:
            for engine in ENGINES:
                name = f'{workload}-{tier}g-{engine}-l{LANES}-c{LANES}'
                if name not in rows:
                    print(f'{name}: missing')
                    continue
                row = rows[name]
                if row['data_kind'] != 'measured' or row['mode'] not in ('fast', 'full'):
                    raise ValueError(f'{name}: only measured fast or full replays are supported')
                if row['status'] != 'complete':
                    print(f"{name}: {row['status']}")
                    continue
                folder = args.run / name
                settings = json.loads((folder / 'settings.json').read_text())
                job = settings['job']
                raw = json.loads((folder / 'replay.json').read_text())
                command = json.loads((folder / 'server.json').read_text())['command']
                if (settings['status'] != 'complete' or serving.label(job) != name
                        or job['model'] != serving.MODEL or job['mode'] != row['mode']
                        or raw['args']['lanes'] != LANES or not raw['args']['interleave']
                        or command[command.index(FLAGS[engine]) + 1] != str(LANES)):
                    raise ValueError(f'{name}: inconsistent replay or server configuration')
                metrics = serving.measure(folder, job)
                if metrics != json.loads((folder / 'metrics.json').read_text()):
                    raise ValueError(f'{name}: recomputed metrics differ from archived metrics')
                if metrics['effective_cap'] != LANES:
                    message = f"{name}: requested {LANES}, effective cap {metrics['effective_cap']}"
                    if args.require_effective_four:
                        raise SystemExit(message)
                    print(message)
                cells[workload, tier, engine] = metrics, raw
    if len({(metrics['mode'], metrics['duration_s']) for metrics, raw in cells.values()}) != 1:
        raise ValueError('Expected completed cells from one replay mode and duration')
    return cells


def export(output, name, figure, metrics):
    output.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        figure.savefig(output / f'{name}.{extension}', dpi=180, facecolor='white')
    fields = ['workload', 'tier', 'engine', 'lanes', 'server_cap', 'effective_cap', 'mode', 'wall_s',
              'requests', 'requests_censored', 'ttft_p50_s', 'tpot_p50_ms', 'latency_mean_s', GOODPUT]
    with (output / f'{name}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(metrics)
    print(f'{output / name}: PNG, PDF, CSV')
