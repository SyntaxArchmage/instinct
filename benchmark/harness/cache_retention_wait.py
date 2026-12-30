#!/usr/bin/env python3
"""Measure compute-stream KV reload waits at the single 24G pressure point."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics

from cache_retention_24g import measure


def analyze(result, reference, text):
    if {str(key): value for key, value in result['golden_tokens'].items()} != reference['golden_tokens']:
        raise RuntimeError('Wait profiling changed generated tokens')
    waits = re.findall(r'KV wait profile: layers=(\d+) first_wait_ms=([\w.+-]+) total_wait_ms=([\w.+-]+) first_copy_offset_ms=([\w.+-]+)', text)
    ready = re.findall(r'KV reload profile: blocks=(\d+) copies=(\d+) first_ready_ms=([\w.+-]+) total_ready_ms=([\w.+-]+) ok=(\d+)', text)
    if len(waits) != 32 or len(ready) != 32 or result['pool_tokens'] != 78464:
        raise RuntimeError('Incomplete records or different pressure point')
    rows = []
    for (layers, first, total, offset), (blocks, copies, first_ready, total_ready, ok) in zip(waits, ready):
        row = {'layers': int(layers), 'first_wait_ms': float(first), 'total_wait_ms': float(total),
               'first_copy_offset_ms': float(offset), 'blocks': int(blocks), 'copies': int(copies),
               'first_ready_ms': float(first_ready), 'total_ready_ms': float(total_ready)}
        if (int(ok) != 1 or row['layers'] != 16 or any(not math.isfinite(v) for v in row.values())
                or row['blocks'] <= 0 or row['copies'] <= 0 or row['copies'] % 32
                or row['first_wait_ms'] < 0 or row['total_wait_ms'] < row['first_wait_ms']
                or row['first_ready_ms'] <= 0 or row['total_ready_ms'] < row['first_ready_ms']
                or row['first_wait_ms'] + 0.1 < max(0, row['first_copy_offset_ms'] + row['first_ready_ms'])):
            raise RuntimeError('Invalid or causally inconsistent event timing')
        rows.append(row)
    if sum(row['blocks'] for row in rows) != result['kv_residency']['restored']:
        raise RuntimeError('Wait records do not match actual restored blocks')
    return {'scope': 'Single same24G M5 diagnostic, not a performance A/B. Events can perturb timing.',
              'binary_sha256': result['binary_sha256'], 'cap_mib': 24564, 'pool_tokens': 78464,
              'rows': rows,
              'median_first_wait_ms': statistics.median(row['first_wait_ms'] for row in rows),
              'median_total_wait_ms': statistics.median(row['total_wait_ms'] for row in rows),
              'median_copy_offset_ms': statistics.median(row['first_copy_offset_ms'] for row in rows),
              'total_wait_ms': sum(row['total_wait_ms'] for row in rows),
              'prompt_ms': sum(row['timings']['prompt_ms'] for row in result['samples']),
              'limitations': ['Prewait precedes start() in full-attention wait_layer, but an earlier GDN layer can start the copy queue.',
                              'Wait measures full-attention dependencies, excluding any earlier CPU enqueue/fill overhead.',
                              'Copy offset uses GPU event timestamps across streams and may be negative.',
                              'This does not establish an online free-tail quota or uninstrumented latency.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--gpu')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()
    if args.analyze_only:
        result = json.loads((args.out / 'base.json').read_text())
    else:
        if not args.server or not args.model or not args.gpu:
            parser.error('--server, --model and --gpu are required for measurement')
        if os.environ.get('VRAM_CAP_MIB') != '24564':
            parser.error('Run under vram_cap.py --limit-mib 24564 after idle preflight')
        args.out.mkdir(parents=True, exist_ok=True)
        result = measure(args.server.resolve(), args.model.resolve(), args.gpu, args.out, 'base', 128)
        (args.out / 'base.json').write_text(json.dumps(result, indent=2) + '\n')
    report = analyze(result, json.loads(args.reference.read_text()),
                     (args.out / 'base.server.log').read_text())
    (args.out / 'analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('rows', 'limitations')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
