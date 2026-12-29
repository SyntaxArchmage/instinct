"""One fixed 24G point: cancel a dedup waiter while its source keeps running."""

import argparse
import concurrent.futures
import json
import os
import re
import time
from pathlib import Path

import bench
from cache_retention_queue import request, stats, wait_active
from cache_retention_gpu import Guard


def measure(args, name):
    gpu = args.gpu
    out = args.out
    port = bench.free_port()
    config = out / (name + '.config.json')
    log = out / (name + '.server.log')
    config.write_text(json.dumps({'schema': 'kv-cache-config.v1', 'backend': 'paged_radix',
        'kv_tier': 'host_offload', 'host_cache_tokens': 524288,
        'paged_reserve_mib': 3584, 'prefill_chunk': 128,
        'prefix_checkpoint_tokens': 16384, 'pending_dedup': True}))
    server = (args.base if name == 'base' else args.candidate).resolve()
    guard = Guard([str(server), '--model', str(args.model.resolve()), '--backend', 'cuda',
        '--port', str(port), '--kv-cache-config', str(config),
        '--prefill-cache-tokens', '1048576', '--prefill-cache-entries', '12',
        '--max-concurrency', '3'], gpu, log, allowed_pids=(os.getppid(),))
    base = f'http://127.0.0.1:{port}'
    report = {'binary_sha256': bench.sha256_file(server)}
    sampler = None

    def save():
        (out / (name + '.partial.json')).write_text(json.dumps(report, indent=2) + '\n')
    try:
        bench.wait_health(port, 180, guard.process, str(log))
        sampler = bench.memory_sampler(guard.process.pid)
        shared = list(range(1000, 1000 + 16384))
        setup = [shared + list(range(40000 + i * 20000, 40000 + i * 20000 + 16384)) for i in range(4)]
        report['setup'] = []
        for (i, prompt) in enumerate(setup):
            row = request(base, prompt)
            report['setup'].append(row)
            save()
            assert row['status'] == 200 and len(row['payload']['tokens']) == 8
            assert row['payload']['timings']['cache_n'] == (16384 if i else 0)
            assert row['payload']['timings']['prompt_n'] == (16384 if i else 32768)
            print(name, 'setup', i, round(row['wall_ms'], 2), flush=True)
        report['pressure_repeat'] = request(base, setup[0])
        save()
        assert report['pressure_repeat']['payload']['tokens'] == report['setup'][0]['payload']['tokens']
        assert report['pressure_repeat']['payload']['timings']['cache_n'] == 32768
        prompts = [shared + list(range(180000, 188192)) + list(range(200000 + i * 10000, 208192 + i * 10000)) for i in range(2)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(request, base, prompts[0])
            wait_active(base, [first], 1, time.monotonic() + 10)
            report['deadline'] = request(base, prompts[1], timeout_ms=1000)
            save()
            report['at_deadline_response'] = stats(base)
            save()
            print(name, 'deadline', round(report['deadline']['wall_ms'], 2), 'active', report['at_deadline_response']['active'], flush=True)
            report['source'] = first.result()
            save()
        assert report['deadline']['status'] == 200 and report['deadline']['payload']['finish_reason'] == 'cancelled'
        assert not report['deadline']['payload']['tokens'] and report['deadline']['payload']['timings']['queue_ms'] == 0
        assert report['source']['status'] == 200 and len(report['source']['payload']['tokens']) == 8
        assert report['source']['payload']['timings']['cache_n'] == 16384 and report['source']['payload']['timings']['prompt_n'] == 16384
        assert report['at_deadline_response']['cancelled'] == 1 and report['at_deadline_response']['active'] == 1
        if name == 'candidate':
            assert 900 <= report['deadline']['wall_ms'] <= 2500
        else:
            assert report['deadline']['wall_ms'] > 3000
        report['source_repeat'] = request(base, prompts[0])
        report['waiter_repeat'] = request(base, prompts[1])
        save()
        assert report['source_repeat']['payload']['tokens'] == report['source']['payload']['tokens']
        assert report['source_repeat']['payload']['timings']['cache_n'] == 32768 and report['source_repeat']['payload']['timings']['prompt_n'] == 0
        assert report['waiter_repeat']['status'] == 200 and len(report['waiter_repeat']['payload']['tokens']) == 8
        assert report['waiter_repeat']['payload']['timings']['cache_n'] == 24576 and report['waiter_repeat']['payload']['timings']['prompt_n'] == 8192
        report['stats'] = stats(base)
        save()
        assert report['stats']['completed'] == 8 and report['stats']['cancelled'] == 1 and (report['stats']['failed'] == 0)
        assert report['stats']['active'] == report['stats']['queue_depth'] == 0
    finally:
        report['memory'] = sampler.stop() if sampler else {}
        guard.finish(stop=True)
    text = log.read_text()
    (report['pool_blocks'], report['pool_tokens']) = map(int, re.search('paged KV pool: (\\d+) blocks, (\\d+) tokens', text).groups())
    report['capacity_waits'] = int(re.search('capacity_waits=(\\d+)', text)[1])
    report['dedup_waits'] = int(re.search('dedup_waits=(\\d+)', text)[1])
    assert report['pool_tokens'] == 73728 and report['capacity_waits'] == 0 and (report['dedup_waits'] == 1)
    (out / (name + '.json')).write_text(json.dumps(report, indent=2) + '\n')
    return report

def main():
    parser = argparse.ArgumentParser(description='One 24G pressure point: deadline cancellation during in-flight prefix waiting.')
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate-first', action='store_true')
    args = parser.parse_args()
    if os.environ.get('VRAM_CAP_MIB') != '24564':
        parser.error('run under vram_cap.py --limit-mib 24564')
    args.out.mkdir(parents=True, exist_ok=True)
    order = ['candidate', 'base'] if args.candidate_first else ['base', 'candidate']
    report = {'run_order': order, 'cap_mib': 24564, 'deadline_ms': 1000, 'shared_tokens': 24576}
    for name in order:
        report[name] = measure(args, name)
    for key in ('source', 'source_repeat', 'waiter_repeat'):
        assert report['base'][key]['payload']['tokens'] == report['candidate'][key]['payload']['tokens']
    (args.out / 'ab.json').write_text(json.dumps(report, indent=2) + '\n')
    print('deadline and serial/cross-binary token gates passed', flush=True)
if __name__ == '__main__':
    main()
