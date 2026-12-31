"""Audit actual logged pinned ranges of SGLang; never infer allocation from rounded GB."""
import re

BUDGET = 32 << 30


def allocation_evidence(log):
    kv = re.findall(r'Allocating kv hierarchical KV host pool: (\d+) tokens, ([\d.]+) GB host memory\.', log)
    mamba = re.findall(r'Allocating ([\d.]+) GB host memory for hierarchical Mamba cache \((\d+) state slots, layout=page_first\)\.', log)
    assert len(kv) == len(mamba) == 1, 'Expected the fixed-cell KV/Mamba pool pair'
    assert not re.search(r'mlock of .* failed|munlock failed', log), 'Incomplete lock evidence'
    locks = re.findall(r'PID(\d+)\] Host buffer mlock: [\d.]+ GiB at \[(0x[\da-f]+), (0x[\da-f]+)\) locked in [\d.]+ s; .*?VmLck (\d+) kB', log)
    # This model has one combined KV buffer, one temporal buffer, and one conv
    # buffer; fail closed if the shape/allocator changes or a server restarts.
    assert len(locks) == 3 and len({x[0] for x in locks}) == 1, 'Unexpected allocation geometry'
    buffers = []
    for kind, (_, start, end, locked_kib) in zip(('kv', 'temporal', 'conv'), locks):
        begin, finish = int(start, 16), int(end, 16)
        assert finish > begin and begin % 4096 == finish % 4096 == 0
        buffers.append({'kind': kind, 'start': start, 'end': end,
                        'bytes': finish - begin, 'VmLck_bytes': int(locked_kib) * 1024})
    ranges = sorted((int(x['start'], 16), int(x['end'], 16)) for x in buffers)
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), 'Overlapping ranges'
    cumulative = 0
    for buf in buffers:
        cumulative += buf['bytes']
        assert cumulative <= buf['VmLck_bytes'] <= cumulative + 3 * 4096, 'Lock accounting differs'
    # Rounded allocation plans are used only to check which buffers were logged.
    assert abs(buffers[0]['bytes'] / 1e9 - float(kv[0][1])) <= .0051
    assert abs(sum(x['bytes'] for x in buffers[1:]) / 1e9 - float(mamba[0][0])) <= .0051
    actual = sum(x['bytes'] for x in buffers)
    assert max(x['VmLck_bytes'] for x in buffers) <= BUDGET and actual <= BUDGET, 'Host budget exceeded'
    return {'budget_bytes': BUDGET, 'actual_pinned_buffer_bytes': actual,
            'remaining_bytes': BUDGET - actual, 'buffers': buffers,
            'kv_tokens': int(kv[0][0]), 'mamba_slots': int(mamba[0][1]),
            'method': 'Successful mlock exact tensor address ranges, cross-checked with cumulative VmLck; includes all three pools and padding'}
