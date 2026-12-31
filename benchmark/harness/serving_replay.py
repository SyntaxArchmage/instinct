"""Shared execution and instrumentation for the two serving queues."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack, suppress
from pathlib import Path
from threading import Event

from cache_retention_gpu import file_sha256, snapshot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / 'benchmark/results'
SCRIPTS = HERE / 'serving_lib'   # replay, VRAM limit, metrics and framework shims
# Inputs that are not in git: framework venvs, INT4 weights, the FreeInference fixture.
INPUTS = Path(os.environ.get('SERVING_INPUTS', ROOT / 'var'))
BUILD = ROOT / 'var/defaults/croq'
MODEL = 'Qwen3.8-27B'
GGUF = ROOT / 'var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf'
INT4 = INPUTS / 'models/RedHatAI/Qwen3.8-27B-INT4-kv16'
SERVERS = {'instinct': BUILD / 'inference/instinct-server',
           'sglang': INPUTS / 'envs/sglang/bin/sglang', 'vllm': INPUTS / 'envs/vllm/bin/vllm',
           'llama': ROOT / 'var/llama-build/bin/llama-server'}
LLAMA_TOKENS = {24: 98304, 32: 225280, 40: 360448, 48: 491520, 64: 753664, 80: 917504}
TRACES = {'owner': ROOT / 'benchmark/data/workload_a/traj.jsonl', 'freeinference': INPUTS / 'freeinference.jsonl',
          'agentx': ROOT / 'benchmark/data/agentx/traces.jsonl'}
TIERS = {
    24: (24564, 3584, 12),
    32: (32607, 7168, 32),
    40: (40960, 9216, 48),
    48: (49140, 12288, 64),
    64: (65536, 16384, 96),
    80: (80000, 20480, 128),
}
LANES = (1, 2, 4, 8, 16)
SHAPES = {
    'owner': 'ad9dc5f9fda5b89d52490086a52f56719f11c9c7c6ae2dc1702330330a22b6a6',
    'agentx': '81a7b76e9b77183a0062c3b8ff3fc6edaa6491a99259424a9afcfd4037aebe43',
    'freeinference': '2f02cfb85e7c01f3c6f46250ee862f5270f6f46b21444d5309bbd16c22142c06',
}
KV = dict(backend='paged_radix', pending_dedup=True, cache_generated_tokens=True,
          kv_tier='host_offload', prefill_chunk=128, preclean_tokens=32768,
          idle_prefetch=False, mixed_prefill=False)
PLAIN = dict(INSTINCT_NO_PDL='1', INSTINCT_PREPIN_HOST_CACHE='1', TRTLLM_ENABLE_PDL='0',
             SGLANG_DEEPGEMM_PDL='0', VLLM_LORA_DISABLE_PDL='1', GGML_CUDA_PDL='0')


def positive_seconds(value):
    seconds = int(value)
    if seconds <= 0:
        raise argparse.ArgumentTypeError('Duration must be positive')
    return seconds


def parser(description, *, scan=True):
    options = argparse.ArgumentParser(description=description)
    options.add_argument('--gpus', nargs='+', default=['0', '1'])
    if scan:
        options.add_argument('--engines', nargs='+', choices=SERVERS, default=list(SERVERS))
        options.add_argument('--lanes', '--concurrency', nargs='+', type=int, choices=LANES, default=LANES)
    mode = options.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true', help='separate 16-session, 1-turn sanity check')
    mode.add_argument('--fast', nargs='?', const=60, type=positive_seconds, metavar='SECONDS',
                      help='serving window per cell (default: 60 seconds, plus 120 seconds for startup and cleanup)')
    preview = options.add_mutually_exclusive_group()
    preview.add_argument('--dry-run', action='store_true', help='list jobs without touching GPUs or files')
    preview.add_argument('--example-csv', action='store_true', help='print synthetic CSV to stdout, no GPU or replay')
    options.add_argument('--tag', default='default', help='run identifier for resume or a new repetition')
    return options


def cells(args, workload, tier):
    return [dict(model=MODEL, workload=workload, tier=tier, limit_mib=TIERS[tier][0],
                 engine=engine, lanes=lanes, server_cap=lanes,
                 mode='fast' if args.fast else 'smoke' if args.smoke else 'full',
                 duration_s=args.fast,
                 sessions=16, turns=1 if args.smoke else 30,
                 window=122880 if workload == 'agentx' else 131072)
            for lanes in args.lanes for engine in args.engines]


def profile_job(args, tier, profile, engine, lanes, scale, shape, **overrides):
    """One Owner cell that differs from the end-to-end load, told apart by `profile`."""
    args.lanes, args.engines = [lanes], [engine]
    base, = cells(args, 'owner', tier)
    return {**base, 'profile': profile, 'host_cache': 'on', 'scale': scale, 'expected_shape': shape, **overrides}


def label(job):
    name = '{workload}-{tier}g-{engine}-l{lanes}-c{server_cap}'.format(**job)
    if 'profile' in job:
        name += '-{profile}-host-{host_cache}'.format(**job)
    return name


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def manifest(jobs):
    paths = [Path(__file__), HERE / 'agentx_replay.py', HERE / 'bench.py', SCRIPTS / 'replay.py',
             SCRIPTS / 'vram_cap.py', SCRIPTS / 'metrics.py']
    paths.extend(TRACES[name] for name in sorted({job['workload'] for job in jobs}))
    if jobs[0]['mode'] == 'fast':
        paths.append(HERE / 'serving_fast.py')
    engines = sorted({job['engine'] for job in jobs})
    paths.extend(SERVERS[name] for name in engines)
    paths.extend(sorted({Path(job['binary']) for job in jobs if job.get('binary')}))
    if 'instinct' in engines:
        cache = BUILD / 'CMakeCache.txt'
        flags = dict(re.findall(r'^INSTINCT_(\w+):BOOL=(\w+)', cache.read_text(), re.M))
        required = {'WITH_CUDA', 'KV_ADMISSION', 'KV_F16', 'WITH_CROQTILE', 'WITH_FA3', 'TINY_PREFILL_SPLIT'}
        enabled = {key for key, value in flags.items() if value == 'ON' and not key.startswith('WITH_BENCHMARK')}
        if (enabled != required or 'CMAKE_BUILD_TYPE:STRING=Release' not in cache.read_text()
                or b'INSTINCT_NO_PDL' not in SERVERS['instinct'].read_bytes()):
            raise ValueError(f'Expected the Release admission fast path; check {cache}: {enabled ^ required}')
        paths.append(cache)
    if {'instinct', 'llama'} & set(engines):
        paths.append(GGUF)
    if {'sglang', 'vllm'} & set(engines):
        paths.extend([SCRIPTS / 'nopdl_shim/sitecustomize.py', SCRIPTS / 'shims/sitecustomize.py',
                      INT4 / 'config.json', INT4 / 'model.safetensors'])
    if 'sglang' in engines:
        paths.append(SCRIPTS / 'verify_sglang_host_budget.py')
    return dict(jobs=jobs, env=PLAIN, kv=KV, sha256={str(path): file_sha256(path) for path in paths})


def framework_command(command, engine, cap, limit, total):
    if engine == 'llama':
        return command
    if engine == 'sglang':
        values = {'--max-running-requests': cap, '--cuda-graph-max-bs-decode': cap,
                  '--hicache-size': 34, '--mamba-full-memory-ratio': 0.65}
        command += ['--cuda-graph-backend-decode', 'disabled']
    else:
        fraction = 0.285 * (limit / 24564) * (81559 / total)
        values = {'--max-num-seqs': cap, '--gpu-memory-utilization': round(fraction, 7)}
        command += ['--enforce-eager']
    for flag, value in values.items():
        command[command.index(flag) + 1] = str(value)
    return command


def worker():
    import agentx_replay as harness
    sys.path.insert(0, str(SCRIPTS))
    import replay

    folder = Path(sys.argv[1])
    settings = json.loads((folder / 'settings.json').read_text())
    job = settings['job']
    engine, cap = job['engine'], job['server_cap']
    limit, reserve, entries = TIERS[job['tier']]
    original = replay.server_command
    replay.server_command = lambda args: framework_command(original(args), engine, cap, limit, settings['total_mib'])
    # Per-job overrides for the ablations: KV config keys, and an idle gap before each request.
    replay.INSTINCT_CONFIGS['paged-host'] = {**KV, **job.get('kv', {})}
    if job.get('gap_s'):
        send = replay.stream

        def delayed(*args):
            time.sleep(job['gap_s'])   # before the request is timed
            return send(*args)

        replay.stream = delayed
    if job.get('host_cache') == 'off':
        replay.INSTINCT_CONFIGS['paged'] = {key: value for key, value in KV.items()
                                           if key not in ('kv_tier', 'preclean_tokens')}

    class Launch:
        def __getattr__(self, name):
            return getattr(subprocess, name)

        def Popen(self, command, **kwargs):
            if engine in ('sglang', 'vllm'):
                env = kwargs['env']
                env['PYTHONPATH'] = str(SCRIPTS / 'nopdl_shim') + os.pathsep + env.get('PYTHONPATH', '')
            process = subprocess.Popen(command, **kwargs)
            save(folder / 'server.json', dict(pid=process.pid, command=command, log=kwargs['stdout'].name))
            return process

    replay.subprocess = harness.bench.subprocess = Launch()
    workload = job['workload']
    source = {'owner': '--records', 'agentx': '--agentx', 'freeinference': '--fixture'}[workload]
    sys.argv = [str(SCRIPTS / 'replay.py'), '--code', str(ROOT), '--engine', engine,
                '--model', str(GGUF if engine in ('instinct', 'llama') else INT4),
                '--llama-server' if engine == 'llama' else '--server', str(job.get('binary') or SERVERS[engine]),
                '--workload', 'fixture' if workload == 'freeinference' else workload, source, str(TRACES[workload]),
                '--sessions', str(job['sessions']), '--requests', str(job['turns']), '--lanes', str(job['lanes']),
                '--window', str(job['window']), '--seed', '1', '--scale', str(job.get('scale', 4)), '--share', '--interleave',
                '--port', str(settings['port']), '--out', str(folder / 'replay.json')]
    if engine == 'instinct':
        config = 'paged' if job.get('host_cache') == 'off' else 'paged-host'
        sys.argv += ['--engine-config', config, '--device-tokens', '1048576', '--host-tokens', '262144',
                     '--paged-reserve-mib', str(reserve), '--cache-entries', str(entries)]
    elif engine == 'llama':
        sys.argv += ['--device-tokens', str(LLAMA_TOKENS[job['tier']]), '--llama-slots', str(cap),
                     '--llama-cache-mib', '32768', '--llama-args=-cms 512 --no-cache-idle-slots']
    else:
        sys.argv += ['--framework-host-gib', '32']
    if job['mode'] == 'fast':
        import serving_fast
        serving_fast.install(replay, job, job.get('expected_shape', SHAPES[workload]), settings['port'])
    replay.main()


def process_tree(pid):
    found = set()
    pending = [pid]
    while pending:
        current = pending.pop()
        if current in found:
            continue
        found.add(current)
        for path in Path(f'/proc/{current}/task').glob('*/children'):
            with suppress(FileNotFoundError, ProcessLookupError):
                pending.extend(map(int, path.read_text().split()))
    return found


def gpu_query(gpu, query):
    return subprocess.check_output(['nvidia-smi', '-i', gpu, query, '--format=csv,noheader,nounits'],
                                   text=True, timeout=15).strip()


def sample(gpu, launcher, server):
    rows = gpu_query(gpu, '--query-compute-apps=pid,used_memory')
    usage = dict(tuple(map(int, row.split(','))) for row in rows.splitlines())
    usage.pop(launcher, None)
    owned = process_tree(launcher)
    foreign = [pid for pid in usage.keys() - owned if Path(f'/proc/{pid}').exists()]
    if foreign:
        raise RuntimeError(f'Unrelated GPU processes: {foreign}')
    if server not in owned or not usage:
        return None
    started = time.perf_counter()
    pids = process_tree(server)
    if not usage.keys() <= pids:
        return None
    rss = pss = 0
    for pid in pids:
        try:
            data = Path(f'/proc/{pid}/smaps_rollup').read_text()
        except (FileNotFoundError, ProcessLookupError):
            return None
        rss += int(re.search(r'^Rss:\s+(\d+)', data, re.M)[1])
        pss += int(re.search(r'^Pss:\s+(\d+)', data, re.M)[1])
    return dict(t=started, read_s=time.perf_counter() - started, gpu_mib=sum(usage.values()),
                host_pss_mib=pss / 1024, host_rss_mib=rss / 1024, gpu_processes=usage, pids=sorted(pids))


def peaks(samples, prefix):
    if not samples:
        raise ValueError('Missing memory samples')
    result = {prefix + 'samples': len(samples)}
    for key in ('gpu_mib', 'host_pss_mib', 'host_rss_mib'):
        result[prefix + 'peak_' + key] = max(row[key] for row in samples)
    result[prefix + 'peak_combined_mib'] = max(row['gpu_mib'] + row['host_pss_mib'] for row in samples)
    return result


def engine_metrics(engine, log, cap, host_cache='on', admission=True):
    def number(pattern):
        match = re.search(pattern, log)
        if not match:
            raise ValueError(f'Missing {engine} log evidence: {pattern}')
        return int(match[1].replace(',', ''))

    if engine == 'instinct':
        if ('paged host pool: pre-pinned 32768 MiB' in log) != (host_cache == 'on'):
            raise ValueError('Unexpected host pool configuration')
        copies = re.search(r'host tier: demotions=\d+ \(([\d.]+) ms\) promotions=\d+ \(([\d.]+) ms\)', log)
        return dict(effective_cap=cap, gpu_pool_tokens=number(r'paged KV pool: \d+ blocks, (\d+) tokens'),
                    capacity_waits=number(r'KV admission: pool_blocks=\d+ capacity_waits=(\d+)') if admission else None,
                    copy_wait_s=(float(copies[1]) + float(copies[2])) / 1000 if copies else None)
    if engine == 'llama':
        slots = number(r'initializing, n_slots = (\d+)')
        if slots != cap or "kv_unified = 'true'" not in log:
            raise ValueError('Unexpected llama.cpp slot configuration')
        return dict(effective_cap=slots)
    if engine == 'sglang':
        from verify_sglang_host_budget import allocation_evidence
        if ('nopdl shim: PDL off in sglang.kernels.jit.utils.arch' not in log or 'cuda graph: True' in log
                or any(f"cuda_graph_backend_{stage}': 'disabled'" not in log for stage in ('prefill', 'decode'))):
            raise ValueError('Missing SGLang plain-mode evidence')
        return dict(effective_cap=number(r'max_running_requests=(\d+), context_len='),
                    gpu_pool_tokens=number(r'max_total_num_tokens=(\d+)'),
                    pinned_pool_bytes=allocation_evidence(log)['actual_pinned_buffer_bytes'])
    if 'nopdl shim: PDL off in vllm.platforms.cuda' not in log or 'CUDAGraphMode.NONE' not in log:
        raise ValueError('Missing vLLM plain-mode evidence')
    return dict(effective_cap=number(r"max_num_seqs': (\d+)"),
                gpu_pool_tokens=number(r'GPU KV cache size: ([\d,]+) tokens'),
                sampled_running_max=max(map(int, re.findall(r'Running: (\d+) reqs', log)), default=None))


def measure(folder, job):
    import metrics as protocol
    raw = json.loads((folder / 'replay.json').read_text())
    records = raw['records']
    shape = sorted((row['trace'], row['req'], row['len'], row['out']) for row in records)
    digest = hashlib.sha256(json.dumps(shape).encode()).hexdigest()
    expected = job['sessions'] * job['turns']
    fast = job['mode'] == 'fast'
    if ((not fast and len(shape) != expected) or len({item[:2] for item in shape}) != len(shape)
            or raw['cap_mib'] != TIERS[job['tier']][0] or raw['summary']['engine'] != job['engine']
            or any(not row['latency'] >= row['ttft'] >= 0 or row['out'] <= 0 for row in records)
            or (job['mode'] != 'smoke' and raw.get('input_shape_sha256', digest) !=
                job.get('expected_shape', SHAPES[job['workload']]))):
        raise ValueError('Invalid replay or request shape')
    if fast:
        from serving_fast import window_metrics
        start, end = raw['observation']['start'], raw['observation']['end']
        if (end <= start or end - start > job['duration_s'] + 0.001
                or (len(shape) < expected and end - start < job['duration_s'] - 0.001)
                or not 0 <= raw['summary']['requests_censored'] <= job['lanes']):
            raise ValueError('Invalid fast replay window')
        metrics = window_metrics(raw, protocol)
    else:
        start = min(row['start'] for row in records)
        end = max(row['start'] + row['latency'] for row in records)
        metrics = protocol.run_metrics(raw)
        metrics.pop('peak_memory_gib', None)
    samples = [json.loads(line) for line in (folder / 'memory.jsonl').read_text().splitlines()]
    serving = [row for row in samples if start <= row['t'] <= end]
    log = (folder / 'replay.server.log').read_text(errors='replace')
    return {**job, **raw['summary'], **metrics, 'shape_sha256': digest, 'limit_mib': raw['cap_mib'],
            **peaks(serving, ''), **peaks(samples, 'lifetime_'),
            **engine_metrics(job['engine'], log, job['server_cap'], job.get('host_cache', 'on'),
                             admission=job.get('admission', True))}


def exit_reason(folder, code):
    reason = f'Exit {code}; see {folder.name}/run.log'
    for name in ('run.log', 'replay.server.log'):
        path = folder / name
        if not path.exists():
            continue
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 65536))
            tail = stream.read().decode(errors='replace')
        if re.search(r'OutOfMemoryError|CUDA out of memory|CUDA_ERROR_OUT_OF_MEMORY', tail, re.I):
            return f'OOM; see {folder.name}/{name}'
        if name == 'run.log' and tail.strip():
            reason = f'Exit {code}: {tail.strip().splitlines()[-1][:240]}'
    return reason


def execute(folder, gpu, job, stop):
    timeout = job['duration_s'] + 120 if job['mode'] == 'fast' else 14400
    deadline = time.monotonic() + timeout
    folder.mkdir(parents=True)
    limit = TIERS[job['tier']][0]
    command = [sys.executable, '-I', '-B', str(SCRIPTS / 'vram_cap.py'), '--limit-mib', str(limit), '--',
               sys.executable, '-B', '-c', 'from serving_replay import worker; worker()', str(folder)]
    settings = dict(job=job, gpu=gpu, command=command, status='running', started=time.time())
    env = dict(os.environ, **PLAIN, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONDONTWRITEBYTECODE='1')
    try:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            settings['port'] = sock.getsockname()[1]
        settings['total_mib'] = int(gpu_query(gpu, '--query-gpu=memory.total'))
        save(folder / 'settings.json', settings)
        with (folder / 'run.log').open('w') as log, (folder / 'memory.jsonl').open('w') as stream:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                       cwd=HERE, start_new_session=True)
            server = None
            try:
                while process.poll() is None:
                    if stop.is_set():
                        raise InterruptedError('Queue stopped')
                    if time.monotonic() >= deadline - 3:
                        raise TimeoutError(f'Cell reached {timeout}s budget including cleanup')
                    if not server and (folder / 'server.json').exists():
                        server = json.loads((folder / 'server.json').read_text())['pid']
                    row = sample(gpu, process.pid, server)
                    if row:
                        print(json.dumps(row), file=stream, flush=True)
                    stop.wait(1.5 if job['mode'] == 'fast' else 0.5)
            finally:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=max(0, min(20, deadline - time.monotonic())))
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                settings['exit_code'] = process.returncode
            if process.returncode:
                raise RuntimeError(exit_reason(folder, process.returncode))
        result = measure(folder, job)
        save(folder / 'metrics.json', result)
        settings['status'] = 'complete'
    except Exception as error:
        status = 'interrupted' if isinstance(error, InterruptedError) else 'failed'
        settings.update(status=status, error=f'{type(error).__name__}: {error}')
        if job['engine'] == 'instinct' and not (folder / 'replay.server.log').exists():
            with suppress(OSError):
                source = json.loads((folder / 'server.json').read_text())['log']
                shutil.copyfile(source, folder / 'replay.server.log')
    finally:
        save(folder / 'settings.json', dict(settings, ended=time.time()))
    return read_row(folder)


def read_row(folder):
    settings = json.loads((folder / 'settings.json').read_text())
    row = {**settings['job'], 'data_kind': 'measured', 'job': folder.name,
           **{key: settings.get(key) for key in ('status', 'gpu', 'exit_code', 'error')}}
    if row['status'] == 'complete':
        row.update(json.loads((folder / 'metrics.json').read_text()))
    return row


FIELDS = (
    'data_kind mode model workload tier engine lanes server_cap effective_cap status error '
    'ttft_p50_s tpot_p50_ms goodput_5s/100ms_req_s peak_gpu_mib peak_host_pss_mib '
    'wall_s output_tok_per_s latency_mean_s recomputed_pct limit_mib sessions turns window '
    'duration_s requests_started requests_censored requests prompt_tokens output_tokens computed_prompt_tokens computed_share '
    'ttft_p90_s ttft_p99_s tpot_p90_ms tpot_p99_ms latency_p50_s latency_p90_s latency_p99_s '
    'latency_sum_s stall_p99_s requests_per_s prompt_tok_per_s goodput_1s/50ms_req_s '
    'goodput_2s/100ms_req_s slo_1s/50ms_pct slo_2s/100ms_pct slo_5s/100ms_pct '
    'power_w energy_j_per_output_tok peak_host_rss_mib peak_combined_mib samples '
    'lifetime_peak_gpu_mib lifetime_peak_host_pss_mib lifetime_peak_host_rss_mib '
    'lifetime_peak_combined_mib lifetime_samples wall_s_with_startup gpu_pool_tokens '
    'capacity_waits pinned_pool_bytes sampled_running_max config gpu exit_code job shape_sha256 '
    'profile scale host_cache working_set_tokens expected_shape kv gap_s binary admission copy_wait_s'
).split()


def emit_csv(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)


def example_row(job):
    lanes = job['lanes']
    row = dict(job, data_kind='synthetic', job=label(job), status='complete', exit_code=0)
    if job['tier'] == 24 and lanes == 16 and job['engine'] != 'instinct':
        reason = 'OOM, simulated' if job['engine'] == 'sglang' else 'Timeout, simulated'
        return dict(row, status='failed', error=reason, exit_code=1)
    requests = job['sessions'] * job['turns']
    wall = requests * (1 + 1 / lanes)
    if job['mode'] == 'fast':
        wall = min(wall, job['duration_s'])
        completed = max(1, int(wall / (1 + 1 / lanes)))
        started = min(requests, completed + lanes)
        row.update(requests_started=started, requests_censored=started - completed)
        requests = completed
    output = requests * 100
    gpu_peak = job['limit_mib'] - 2048 + 64 * lanes
    host_peak = 36000 + 32 * lanes
    row.update(effective_cap=lanes, requests=requests, prompt_tokens=requests * 10000,
               output_tokens=output, wall_s=wall, latency_mean_s=wall * lanes / requests,
               ttft_p50_s=round(0.2 * lanes, 2), tpot_p50_ms=12 + lanes,
               output_tok_per_s=round(output / wall, 4), recomputed_pct=10,
               computed_prompt_tokens=requests * 1000, computed_share=0.1,
               requests_per_s=round(requests / wall, 6), prompt_tok_per_s=round(requests * 10000 / wall, 4),
               latency_sum_s=wall * lanes, wall_s_with_startup=wall + 60,
               power_w=250, energy_j_per_output_tok=round(250 * wall / output, 4),
               config=('paged' if job.get('host_cache') == 'off' else 'paged-host') if job['engine'] == 'instinct' else 'default',
               peak_gpu_mib=gpu_peak, peak_host_pss_mib=host_peak, peak_host_rss_mib=host_peak + 900,
               peak_combined_mib=gpu_peak + host_peak - 500, samples=int(wall),
               lifetime_peak_gpu_mib=gpu_peak + 256, lifetime_peak_host_pss_mib=host_peak + 512,
               lifetime_peak_host_rss_mib=host_peak + 1412, lifetime_samples=int(wall) + 60,
               lifetime_peak_combined_mib=gpu_peak + host_peak)
    for slo, share in [('1s/50ms', 0.25), ('2s/100ms', 0.5), ('5s/100ms', 0.75)]:
        row[f'slo_{slo}_pct'] = 100 * share
        row[f'goodput_{slo}_req_s'] = round(requests * share / wall, 6)
    return row


def write_summary(root, rows):
    temp = root / 'summary.tmp'
    with temp.open('w', newline='') as stream:
        emit_csv(stream, rows.values())
    temp.replace(root / 'summary.csv')


def dispatch(root, jobs, gpus):
    rows, pending, running = {}, [], {}
    stop = Event()
    for job in jobs:
        name = label(job)
        folder = root / name
        if folder.exists():
            settings = folder / 'settings.json'
            if settings.exists() and json.loads(settings.read_text())['status'] in ('complete', 'failed'):
                rows[name] = read_row(folder)
                continue
            folder.rename(root / f'{folder.name}-incomplete-{time.time_ns()}')
        rows[name] = dict(job, data_kind='measured', job=name, status='queued')
        pending.append(job)
    write_summary(root, rows)
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        reserved = set()
        try:
            while pending or running:
                free = [gpu for gpu in gpus if gpu not in [item[0] for item in running.values()]]
                if pending and free:
                    devices = snapshot()
                    for gpu in free:
                        if not pending:
                            break
                        if devices[gpu]['pids'] or devices[gpu]['util']:
                            continue
                        if gpu not in reserved:
                            lock = (RESULTS / f'.serving-gpu-{gpu}.lock').open('a')
                            try:
                                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            except BlockingIOError:
                                lock.close()
                                continue
                            stack.enter_context(lock)
                            reserved.add(gpu)
                        job = pending.pop(0)
                        name = label(job)
                        print(f'GPU {gpu}: starting {name}, {len(pending)} queued', flush=True)
                        rows[name].update(status='running', gpu=gpu)
                        running[pool.submit(execute, root / name, gpu, job, stop)] = gpu, name
                        write_summary(root, rows)
                if not running:
                    time.sleep(5)
                    continue
                done, _ = wait(running, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    gpu, name = running.pop(future)
                    rows[name] = future.result()
                    write_summary(root, rows)
                    print(f"GPU {gpu}: {name} {rows[name]['status']} {rows[name].get('error') or ''}", flush=True)
        finally:
            stop.set()
            for future, (_, name) in running.items():
                rows[name] = future.result()
            write_summary(root, rows)
    failures = [name for name, row in rows.items() if row['status'] != 'complete']
    print(f'{len(rows) - len(failures)}/{len(jobs)} complete; failed: {failures}', flush=True)
    return int(bool(failures))


def run(args, suite, jobs):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag):
        raise SystemExit('Invalid run tag')
    if len(set(args.gpus)) != len(args.gpus) or len(set(map(label, jobs))) != len(jobs):
        raise SystemExit('Duplicate device or job')
    if args.example_csv:
        emit_csv(sys.stdout, map(example_row, jobs))
        return 0
    root = RESULTS / ('serving-' + suite) / jobs[0]['mode'] / args.tag
    print(f'{MODEL}: {len(jobs)} jobs on GPUs {args.gpus} -> {root}', flush=True)
    if args.dry_run:
        for job in jobs:
            duration = f"  duration={job['duration_s']}s" if job['duration_s'] else ''
            print(f"{label(job)}  {job['limit_mib']} MiB  {job['sessions']}x{job['turns']}  window={job['window']}{duration}")
        return 0
    sys.dont_write_bytecode = True
    sys.path.append(str(SCRIPTS))
    if not set(args.gpus) <= snapshot().keys():
        raise SystemExit('Unknown GPU index')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / 'manifest.json'
        current = manifest(jobs)
        if path.exists() and json.loads(path.read_text()) != current:
            raise SystemExit('Inputs changed; use a fresh --tag')
        save(path, current)
        return dispatch(root, jobs, args.gpus)
