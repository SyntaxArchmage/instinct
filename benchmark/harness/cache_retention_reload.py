#!/usr/bin/env python3
"""Analyze KV reload timing records at the fixed 24G pressure point."""

import argparse
import json
from pathlib import Path
import re
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    root = parser.parse_args().out.resolve()
    out = root / 'ab'
    pair = json.loads((out / 'ab.json').read_text())
    if pair['cap_mib'] != 24564:
        raise RuntimeError('Different memory cap')
    if tuple(pair[k] for k in ('prompt_tokens', 'tasks', 'new_tokens_per_request',
                              'output_tokens', 'measured_requests', 'concurrency')) != (32768, 4, 128, 8, 32, 1):
        raise RuntimeError('Different workload')
    manifest = json.loads((root / 'manifest.json').read_text())
    block_bytes = manifest['block_bytes']
    if not isinstance(block_bytes, int) or block_bytes <= 0:
        raise RuntimeError('Missing or invalid block geometry')
    pattern = re.compile(r'KV reload profile: blocks=(\d+) copies=(\d+) first_ready_ms=([\d.-]+) total_ready_ms=([\d.-]+) ok=(\d+)')
    results = []
    for name in ('base', 'candidate'):
        measurement = json.loads((out / f'{name}.json').read_text())
        if measurement['binary_sha256'] != manifest['binary_sha256'][f'{name}-server']:
            raise RuntimeError(f'{name}: different instrumented binary')
        rows = [dict(zip(('blocks', 'copies', 'first_ready_ms', 'total_ready_ms', 'ok'),
                        (int(a), int(b), float(c), float(d), int(e))))
                for a, b, c, d, e in pattern.findall((out / f'{name}.server.log').read_text())]
        if len(rows) != 32 or any(r['ok'] != 1 or r['blocks'] <= 0 or r['copies'] <= 0
                                  or r['copies'] % 32 or r['first_ready_ms'] <= 0
                                  or r['total_ready_ms'] < r['first_ready_ms'] for r in rows):
            raise RuntimeError(f'{name}: incomplete or failed timing records')
        if sum(r['blocks'] for r in rows) != measurement['kv_residency']['restored']:
            raise RuntimeError(f'{name}: profile blocks do not match actual residency counters')
        if measurement['pool_tokens'] != 78464:
            raise RuntimeError(f'{name}: different pressure point')
        results.append({'name': name, 'rows': rows,
                        'blocks': sum(r['blocks'] for r in rows),
                        'copies': sum(r['copies'] for r in rows),
                        'h2d_bytes': sum(r['blocks'] for r in rows) * block_bytes,
                        'median_first_ready_ms': statistics.median(r['first_ready_ms'] for r in rows),
                        'median_total_ready_ms': statistics.median(r['total_ready_ms'] for r in rows)})
    report = {'scope': 'Independent same24G diagnostic. Event timing can perturb latency; not original performance A/B.',
              'manifest': manifest,
              'results': results,
              'change_percent': {k: 100 * (results[1][k] / results[0][k] - 1)
                                 for k in ('blocks', 'copies', 'h2d_bytes',
                                           'median_first_ready_ms', 'median_total_ready_ms')},
              'limitations': ['Timing starts at the copy-stream origin event, excluding earlier host/launch delay.',
                              'Layer-ready durations do not measure compute-stream wait or resident KV read deadline.',
                              'No free-tail amount or online estimator is established by this diagnostic.']}
    (root / 'analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['change_percent'], indent=2))


if __name__ == '__main__':
    main()
