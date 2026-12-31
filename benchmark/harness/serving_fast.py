"""Wall-clock bounded replay using the regular fixture, server and streaming clients."""

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from types import SimpleNamespace


class WindowClosed(Exception):
    pass


class Window:
    def __init__(self, seconds):
        self.seconds = seconds
        self.start = None
        self.started = 0
        self.lock = threading.Lock()

    def remaining(self):
        return self.start + self.seconds - time.perf_counter()

    def open(self, request, timeout):
        if threading.current_thread() is threading.main_thread():
            return urllib.request.urlopen(request, timeout=timeout)
        return self.timed_request(request, timeout)

    @contextmanager
    def timed_request(self, request, timeout):
        with self.lock:
            if self.start is None:
                self.start = time.perf_counter()
                print(f'Fast window started: {self.seconds}s', flush=True)
            remaining = self.remaining()
            if remaining <= 0:
                raise WindowClosed
            self.started += 1
        try:
            with urllib.request.urlopen(request, timeout=min(remaining, timeout)) as response:
                yield self.lines(response)
        except (TimeoutError, urllib.error.URLError) as error:
            if self.remaining() <= 0 and isinstance(getattr(error, 'reason', error), TimeoutError):
                raise WindowClosed from None
            raise

    def lines(self, response):
        for line in response:
            if self.remaining() <= 0:
                raise WindowClosed
            yield line


def shape_hash(shape):
    return hashlib.sha256(json.dumps(sorted(shape)).encode()).hexdigest()


def install(replay, job, expected_digest, port):
    window = Window(job['duration_s'])
    replay.urllib = SimpleNamespace(request=SimpleNamespace(Request=urllib.request.Request, urlopen=window.open))
    original_provenance = replay.provenance
    provenance = {}

    def capture(args):
        provenance.update(original_provenance(args))
        return provenance

    replay.provenance = capture
    sampler = replay.Sampler(port)
    replay.Sampler = lambda port: sampler
    run = replay.run_instinct if job['engine'] == 'instinct' else replay.run_baseline
    errors = []
    report = threading.excepthook

    def handle_error(info):
        if info.exc_type is not WindowClosed:
            errors.append(str(info.exc_value))
            report(info)

    def timed_run(harness, args, traces):
        shape = {(trace['index'], index): (len(request['ids']) * trace['bs'], request['out_s'])
                 for trace in traces for index, request in enumerate(trace['reqs'])}
        if shape_hash([key + value for key, value in shape.items()]) != expected_digest:
            raise ValueError('Unexpected full input shape in fast mode')
        begin = time.perf_counter()
        threading.excepthook = handle_error
        try:
            records = run(harness, args, traces)
        finally:
            threading.excepthook = report
        if errors:
            raise RuntimeError(f'Fast replay client failed: {errors[0]}')
        if window.start is None or (window.remaining() > 0 and len(records) != len(shape)):
            raise RuntimeError('Fast replay stopped before the deadline')
        end = window.start + window.seconds
        records = [row for row in records if row['start'] + row['latency'] <= end]
        if any(shape[row['trace'], row['req']] != (row['len'], row['out']) for row in records):
            raise ValueError('Unexpected response shape in fast mode')
        if len(records) == len(shape):
            end = max(row['start'] + row['latency'] for row in records)
        prompt = sum(row['len'] for row in records)
        computed = [row['computed'] for row in records]
        processed = sum(computed) if computed and None not in computed else None
        summary = dict(engine=args.engine, config=args.engine_config, requests=len(records),
                       requests_started=window.started, requests_censored=window.started - len(records),
                       prompt_tokens=prompt, output_tokens=sum(row['out'] for row in records),
                       computed_prompt_tokens=processed, computed_share=processed / prompt if processed is not None else None,
                       wall_s_with_startup=time.perf_counter() - begin)
        data = dict(args=vars(args), provenance=provenance, records=records, samples=sampler.samples,
                    summary=summary, cap_mib=int(os.environ['VRAM_CAP_MIB']), input_shape_sha256=expected_digest,
                    observation=dict(start=window.start, end=end))
        args.out.write_text(json.dumps(data, default=str, indent=1, allow_nan=False))
        print(json.dumps(summary), flush=True)
        raise SystemExit(0)

    replay.run_instinct = replay.run_baseline = timed_run


def window_metrics(raw, metrics):
    start, end = raw['observation']['start'], raw['observation']['end']
    wall = end - start
    records = raw['records']
    result = dict(wall_s=wall, requests_per_s=len(records) / wall,
                  prompt_tok_per_s=raw['summary']['prompt_tokens'] / wall,
                  output_tok_per_s=raw['summary']['output_tokens'] / wall)
    for key, unit in [('latency', 's'), ('ttft', 's'), ('tpot', 'ms')]:
        values = [row[key] for row in records if row[key] is not None]
        if values:
            for quantile in (50, 90, 99):
                value = metrics.pct(values, quantile)
                result[f'{key}_p{quantile}_{unit}'] = value * (1000 if unit == 'ms' else 1)
    if records:
        result['latency_sum_s'] = sum(row['latency'] for row in records)
        result['latency_mean_s'] = result['latency_sum_s'] / len(records)
    gaps = [row['max_gap'] for row in records if row['max_gap'] is not None]
    if gaps:
        result['stall_p99_s'] = metrics.pct(gaps, 99)
    if raw['summary']['computed_share'] is not None:
        result['recomputed_pct'] = 100 * raw['summary']['computed_share']
    for name, (first, spacing) in metrics.SLOS.items():
        good = sum(row['ttft'] <= first and (row['tpot'] is None or row['tpot'] <= spacing) for row in records)
        result[f'goodput_{name}_req_s'] = good / wall
        if records:
            result[f'slo_{name}_pct'] = 100 * good / len(records)
    power = [row['power_w'] for row in raw['samples'] if start <= row['t'] <= end]
    if power:
        result['power_w'] = sum(power) / len(power)
        if raw['summary']['output_tokens']:
            result['energy_j_per_output_tok'] = result['power_w'] * wall / raw['summary']['output_tokens']
    return result
