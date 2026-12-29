#!/usr/bin/env python3
"""One 24G pressure point: three simultaneous requests and KV-capacity waiting."""

import argparse
import concurrent.futures
import json
import os
import re
import socket
import threading
import time
from pathlib import Path

import bench
import cache_retention as replay
from cache_retention_gpu import Guard

CAP_MIB = 24564


def wait_active(base, futures, target, deadline):
    while stats(base)['active'] < target:
        if any(future.done() for future in futures) or time.monotonic() >= deadline:
            raise RuntimeError(f'could not hold {target} active tasks for capacity probe')
        time.sleep(0.01)


def request(base, prompt, output=8, timeout_ms=0, samples=1):
    body = bench.generate_body(bench.token_csv(prompt), output, samples, eos=-1,
                               temperature=0.01 if samples > 1 else 0.0,
                               seed=12345 if samples > 1 else None,
                               timeout_ms=timeout_ms or None).encode()
    start = time.monotonic()
    status, response = bench.http_request(base + '/generate', 600, body)
    payload = json.loads(response) if status == 200 else response.decode()
    return {'status': status, 'payload': payload, 'wall_ms': (time.monotonic() - start) * 1000}


def stats(base):
    return bench.http_json(base + '/stats', 10)[1]


def wave(base, prompts, output=8, samples=1):
    barrier = threading.Barrier(len(prompts))
    def run(prompt):
        barrier.wait(timeout=10)
        return request(base, prompt, output, samples=samples)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        results = list(pool.map(run, prompts))
    return {'wall_ms': (time.monotonic() - start) * 1000, 'requests': results}


def cancellation_checks(base, prompts):
    before = stats(base)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(request, base, prompt, 128) for prompt in prompts[:2]]
        deadline = time.monotonic() + 10
        wait_active(base, futures, 2, deadline)
        expired = request(base, prompts[2], timeout_ms=150)
        completed = [future.result() for future in futures]
    if (expired['status'] != 200 or expired['payload']['finish_reason'] != 'cancelled'
            or expired['payload']['tokens'] or expired['payload']['timings']['queue_ms'] != 0):
        raise RuntimeError('capacity waiter deadline did not cancel without model work')
    if any(row['status'] != 200 or len(row['payload']['tokens']) != 128 for row in completed):
        raise RuntimeError('deadline probe interrupted a live request')
    after = stats(base)
    if (after['cancelled'] != before['cancelled'] + 1
            or after['completed'] != before['completed'] + 2 or after['active'] != 0):
        raise RuntimeError('cancellation accounting or reservation cleanup failed')
    return {'expired': expired, 'live': completed, 'before': before, 'after': after}


def disconnect_checks(base, prompts):
    before = stats(base)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(request, base, prompt, 128) for prompt in prompts[:2]]
        deadline = time.monotonic() + 10
        wait_active(base, futures, 2, deadline)
        body = bench.parity_generate_body(bench.token_csv(prompts[2]), 8)
        port = int(base.rsplit(':', 1)[1])
        with socket.create_connection(('127.0.0.1', port), timeout=10) as sock:
            head = (f'POST /generate HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n'
                    f'Content-Type: application/x-www-form-urlencoded\r\n'
                    f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n').encode()
            sock.sendall(head + body)
            wait_active(base, futures, 3, deadline)
        completed = [future.result() for future in futures]
    after = stats(base)
    if (after['queue_abandoned'] != before['queue_abandoned'] + 1
            or after['completed'] != before['completed'] + 2 or after['active'] != 0
            or any(row['status'] != 200 for row in completed)):
        raise RuntimeError('disconnected capacity waiter leaked or interrupted live work')
    return {'before': before, 'after': after, 'live': completed}


def measure(server, model, gpu, out, name, shared_prefix=0, wave_output=8, wave_reps=1):
    port = bench.free_port()
    config = out / (name + '.config.json')
    config.write_text(json.dumps({'schema': 'kv-cache-config.v1', 'backend': 'paged_radix',
        'kv_tier': 'host_offload', 'host_cache_tokens': 524288,
        'paged_reserve_mib': 3584, 'prefill_chunk': 128,
        'prefix_checkpoint_tokens': shared_prefix}))
    log = out / (name + '.server.log')
    guard = Guard([str(server), '--model', str(model), '--backend', 'cuda', '--port', str(port),
        '--kv-cache-config', str(config), '--prefill-cache-tokens', '1048576',
        '--prefill-cache-entries', '12', '--max-concurrency', '3'], gpu, log,
        allowed_pids=(os.getppid(),))
    base = f'http://127.0.0.1:{port}'
    report = {'binary_sha256': bench.sha256_file(server)}
    sampler = None
    try:
        bench.wait_health(port, 180, guard.process, str(log))
        sampler = bench.memory_sampler(guard.process.pid)
        prompts = [list(range(1000 + index * 40000, 1000 + index * 40000 + 32768))
                   for index in range(4)]
        if shared_prefix:
            for prompt in prompts[1:]:
                prompt[:shared_prefix] = prompts[0][:shared_prefix]
        report['setup'] = []
        for index, prompt in enumerate(prompts):
            row = request(base, prompt)
            reused = shared_prefix if index else 0
            if (row['status'] != 200 or len(row['payload']['tokens']) != 8
                    or row['payload']['timings']['cache_n'] != reused
                    or row['payload']['timings']['prompt_n'] != 32768 - reused):
                raise RuntimeError('cold setup failed')
            report['setup'].append(row)
            bench.write_json(out / (name + '.partial.json'), report)
            print(name, 'setup', index, round(row['wall_ms'], 2), flush=True)
        for index in range(3):
            prompts[index].extend(range(180000 + index * 128, 180128 + index * 128))
        report['reference'] = [request(base, prompt, wave_output) for prompt in prompts[:3]]
        bench.write_json(out / (name + '.partial.json'), report)
        if any(row['status'] != 200 or len(row['payload']['tokens']) != wave_output
               for row in report['reference']):
            raise RuntimeError('serial golden reference failed')
        report['waves'] = []
        for _ in range(wave_reps):
            result = wave(base, prompts[:3], wave_output)
            report['waves'].append(result)
            report['wave'] = report['waves'][0]
            bench.write_json(out / (name + '.partial.json'), report)
            for ref, row in zip(report['reference'], result['requests']):
                if row['status'] == 200 and row['payload']['tokens'] != ref['payload']['tokens']:
                    raise RuntimeError('concurrent generated tokens differ from serial')
                if row['status'] == 200 and (row['payload']['timings']['cache_n'] != 32896
                                             or row['payload']['timings']['prompt_n'] != 0):
                    raise RuntimeError('wave recomputed the exact cached prompt')
                if shared_prefix and row['status'] != 200:
                    raise RuntimeError('shared wave failed')
        print(name, 'wave statuses', [row['status'] for row in report['wave']['requests']], flush=True)
        if shared_prefix:
            report['group_reference'] = [request(base, prompt, samples=2) for prompt in prompts[:3]]
            bench.write_json(out / (name + '.partial.json'), report)
            if any(row['status'] != 200 for row in report['group_reference']):
                raise RuntimeError('shared serial group reference failed')
            report['groups'] = wave(base, prompts[:3], samples=2)
            bench.write_json(out / (name + '.partial.json'), report)
            for reference, row in zip(report['group_reference'], report['groups']['requests']):
                if (row['status'] != 200 or len(row['payload']['results']) != 2
                        or any(len(sample['tokens']) != 8 for sample in row['payload']['results'])
                        or [sample['tokens'] for sample in row['payload']['results']]
                           != [sample['tokens'] for sample in reference['payload']['results']]
                        or row['payload']['timings']['cache_n'] != 32896
                        or row['payload']['timings']['prompt_n'] != 0):
                    raise RuntimeError('shared group samples changed tokens or recomputed the prompt')
            bench.write_json(out / (name + '.partial.json'), report)
        if name == 'candidate' or shared_prefix:
            if any(row['status'] != 200 for row in report['wave']['requests']):
                raise RuntimeError('KV admission did not prevent capacity failures')
        if name == 'candidate' and not shared_prefix:
            report['cancellation'] = cancellation_checks(base, prompts)
            bench.write_json(out / (name + '.partial.json'), report)
            report['disconnect'] = disconnect_checks(base, prompts)
            pool = re.search(r'paged KV pool: (\d+) blocks, (\d+) tokens', log.read_text())
            if not pool:
                raise RuntimeError('missing pool geometry')
            report['oversized'] = request(base, list(range(1000, 1000 + int(pool[2]) + 128)))
            if (report['oversized']['status'] != 503 or report['oversized']['wall_ms'] > 5000
                    or 'request exceeds paged KV capacity' not in str(report['oversized']['payload'])):
                raise RuntimeError('oversized request was queued or executed')
        report['stats'] = stats(base)
        if shared_prefix and (report['stats']['completed'] != 13 + 3 * wave_reps or report['stats']['failed'] != 0
                              or report['stats']['active'] != 0 or report['stats']['queue_depth'] != 0):
            raise RuntimeError('shared wave request accounting did not finish cleanly')
    finally:
        report['memory'] = sampler.stop() if sampler else {}
        guard.finish(stop=True)
    text = log.read_text()
    pool = re.search(r'paged KV pool: (\d+) blocks, (\d+) tokens', text)
    admission = re.search(r'KV admission: pool_blocks=(\d+) capacity_waits=(\d+)', text)
    if not pool or int(pool[2]) >= 3 * 32896:
        raise RuntimeError('workload does not exceed KV capacity')
    report['pool_blocks'], report['pool_tokens'] = map(int, pool.groups())
    report['capacity_waits'] = int(admission[2]) if admission else 0
    residency = re.search(r'KV residency: cached=(\d+) nodes=(\d+) hits=(\d+) restored=(\d+) evicted=(\d+) sources=(\d+)', text)
    if residency:
        report['residency'] = dict(zip(('cached', 'nodes', 'hits', 'restored', 'evicted', 'sources'),
                                     map(int, residency.groups())))
    if shared_prefix:
        if (report['pool_tokens'] != 73728 or not admission
                or not residency or report['residency']['restored'] == 0 or report['residency']['evicted'] == 0
                or (name == 'candidate' and report['capacity_waits'] != 0)
                or (name == 'base' and report['capacity_waits'] < 1)):
            raise RuntimeError('shared admission did not exercise the expected physical-capacity path')
    elif name == 'candidate' and (not admission or int(admission[1]) != report['pool_blocks']
                                or report['capacity_waits'] < 2):
        raise RuntimeError('capacity and deadline waiting were not exercised')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shared-prefix-tokens', type=int, choices=(0, 16384), default=0)
    parser.add_argument('--wave-output-tokens', type=int, choices=(8, 128), default=8)
    parser.add_argument('--wave-reps', type=int, default=1)
    parser.add_argument('--candidate-first', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.wave_reps <= 10:
        parser.error('wave repetitions must be between 1 and 10')
    if not args.shared_prefix_tokens and (args.wave_output_tokens != 8 or args.wave_reps != 1):
        parser.error('extended waves require the fair shared-prefix workload')
    if os.environ.get('VRAM_CAP_MIB') != str(CAP_MIB):
        parser.error('run under vram_cap.py --limit-mib 24564')
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'provenance': replay.source_identity(), 'cap_mib': CAP_MIB,
              'setup_tasks': 4, 'prompt_tokens': 32768, 'suffix_tokens': 128,
              'wave_concurrency': 3, 'wave_output_tokens': args.wave_output_tokens,
              'wave_reps': args.wave_reps,
              'shared_prefix_tokens': args.shared_prefix_tokens,
              'group_samples': 2 if args.shared_prefix_tokens else None,
              'kind': ('fair shared-prefix capacity workload' if args.shared_prefix_tokens else
                       'synthetic capacity mechanism workload; no latency promotion claim')}
    order = [('base', args.base), ('candidate', args.candidate)]
    if args.candidate_first:
        order.reverse()
    report['run_order'] = [name for name, _ in order]
    for name, server in order:
        result = measure(server.resolve(), args.model.resolve(), args.gpu, args.out, name,
                         args.shared_prefix_tokens, args.wave_output_tokens, args.wave_reps)
        report[name] = result
        bench.write_json(args.out / (name + '.json'), result)
    if report['base']['pool_tokens'] != report['candidate']['pool_tokens']:
        raise RuntimeError('KV capacity differs between sides')
    if not args.shared_prefix_tokens and not any(row['status'] == 503 for row in report['base']['wave']['requests']):
        raise RuntimeError('baseline capacity failure not reproduced')
    for base, candidate in zip(report['base']['reference'], report['candidate']['reference']):
        if base['payload']['tokens'] != candidate['payload']['tokens']:
            raise RuntimeError('cross-binary serial parity failed')
    if args.shared_prefix_tokens:
        for base, candidate in zip(report['base']['group_reference'], report['candidate']['group_reference']):
            if ([sample['tokens'] for sample in base['payload']['results']]
                    != [sample['tokens'] for sample in candidate['payload']['results']]):
                raise RuntimeError('cross-binary group parity failed')
    bench.write_json(args.out / 'ab.json', report)
    print('capacity mechanism gates passed', flush=True)


if __name__ == '__main__':
    main()
