"""One fixed 24G pressure point: two forks sharing an in-flight prefill."""

import argparse
import concurrent.futures
import json
import os
import re
import time
from pathlib import Path

import bench
import cache_retention as replay
from cache_retention_gpu import Guard, file_sha256
from cache_retention_queue import request, stats, wait_active


def measure(args, name, dedup):
    out = args.out
    server = args.server.resolve()
    model = str(args.model.resolve())
    gpu = args.gpu
    port = bench.free_port()
    config = out/(name+'.config.json')
    config.write_text(json.dumps({'schema': 'kv-cache-config.v1', 'backend': 'paged_radix',
        'kv_tier': 'host_offload', 'host_cache_tokens': 524288, 'paged_reserve_mib': 3584,
        'prefill_chunk': 128, 'prefix_checkpoint_tokens': 16384, 'pending_dedup': dedup}))
    log = out/(name+'.server.log')
    guard = Guard([str(server), '--model', model, '--backend', 'cuda', '--port', str(port),
        '--kv-cache-config', str(config), '--prefill-cache-tokens', '1048576',
        '--prefill-cache-entries', '12', '--max-concurrency', '3'], gpu, log,
        allowed_pids=(os.getppid(),))
    base = f'http://127.0.0.1:{port}'
    report = {'name': name, 'pending_dedup': dedup, 'binary_sha256': file_sha256(server)}
    def save():
        (out/(name+'.partial.json')).write_text(json.dumps(report,indent=2)+'\n')
    try:
        bench.wait_health(port,180,guard.process,str(log))
        shared = list(range(1000,1000+16384))
        setup = [shared+list(range(40000+i*20000,40000+i*20000+16384)) for i in range(4)]
        report['setup'] = []
        for i,prompt in enumerate(setup):
            row = request(base,prompt)
            assert row['status']==200 and len(row['payload']['tokens'])==8
            assert row['payload']['timings']['cache_n']==(16384 if i else 0)
            assert row['payload']['timings']['prompt_n']==(16384 if i else 32768)
            report['setup'].append(row)
            save()
            print(name,'setup',i,row['wall_ms'],flush=True)
        report['pressure_repeat'] = request(base,setup[0])
        assert report['pressure_repeat']['status']==200
        assert report['pressure_repeat']['payload']['tokens']==report['setup'][0]['payload']['tokens']
        assert report['pressure_repeat']['payload']['timings']['cache_n']==32768
        assert report['pressure_repeat']['payload']['timings']['prompt_n']==0
        report['before'] = stats(base)
        prompts = [shared+list(range(180000,180000+8192))+list(range(200000+i*10000,200000+i*10000+8192)) for i in range(2)]
        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(request,base,prompts[0])
            wait_active(base,[first],1,time.monotonic()+10)
            report['second_launch_ms'] = (time.monotonic()-started)*1000
            second = pool.submit(request,base,prompts[1])
            report['pair'] = [first.result(),second.result()]
        report['pair_wall_ms'] = (time.monotonic()-started)*1000
        save()
        for i,row in enumerate(report['pair']):
            assert row['status']==200 and len(row['payload']['tokens'])==8
            assert row['payload']['timings']['cache_n']==(24576 if dedup and i else 16384)
            assert row['payload']['timings']['prompt_n']==(8192 if dedup and i else 16384)
        report['repeat'] = [request(base,prompt) for prompt in prompts]
        for row,reference in zip(report['repeat'],report['pair']):
            assert row['status']==200 and row['payload']['tokens']==reference['payload']['tokens']
            assert row['payload']['timings']['cache_n']==32768 and row['payload']['timings']['prompt_n']==0
        report['stats'] = stats(base)
        assert report['stats']['completed']==9 and report['stats']['failed']==0
        assert report['stats']['active']==0 and report['stats']['queue_depth']==0
        save()
    finally:
        guard.finish(stop=True)
    text = log.read_text()
    report['pool_blocks'],report['pool_tokens'] = map(int,re.search(r'paged KV pool: (\d+) blocks, (\d+) tokens',text).groups())
    admission = re.search(r'capacity_waits=(\d+)',text)
    report['capacity_waits'] = int(admission[1])
    assert report['capacity_waits']==0 and report['pool_tokens']==73728
    residency = re.search(r'KV residency: cached=(\d+) nodes=(\d+) hits=(\d+) restored=(\d+) evicted=(\d+) sources=(\d+)',text)
    report['residency'] = dict(zip(('cached','nodes','hits','restored','evicted','sources'),map(int,residency.groups())))
    assert report['residency']['evicted']>0 and report['residency']['restored']>0
    waits = re.search(r'dedup_waits=(\d+)',text)
    report['dedup_waits'] = int(waits[1]) if waits else 0
    assert report['dedup_waits']==int(dedup)
    print(name,'pair',report['pair_wall_ms'],'cache_n',[r['payload']['timings']['cache_n'] for r in report['pair']],flush=True)
    (out/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate-first', action='store_true')
    args = parser.parse_args()
    if os.environ.get('VRAM_CAP_MIB') != '24564':
        parser.error('run under vram_cap.py --limit-mib 24564')
    args.out.mkdir(parents=True, exist_ok=True)
    order = [('base',False),('candidate',True)]
    if args.candidate_first:
        order.reverse()
    results = {name:measure(args,name,dedup) for name,dedup in order}
    base,candidate = results['base'],results['candidate']
    assert base['binary_sha256']==candidate['binary_sha256']
    assert [r['payload']['tokens'] for r in base['pair']]==[r['payload']['tokens'] for r in candidate['pair']]
    report = {'provenance': replay.source_identity(), 'harness_sha256': file_sha256(Path(__file__)), 'cap_mib':24564, 'run_order':[n for n,_ in order],
              'shared_cached_tokens':16384,'shared_new_tokens':8192,'private_tokens':8192,
              'pair_concurrency':2,'max_concurrency':3,'output_tokens':8,'results':results}
    (args.out/'ab.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Pair wall change_pct',(candidate['pair_wall_ms']/base['pair_wall_ms']-1)*100,flush=True)


if __name__ == '__main__':
    main()

