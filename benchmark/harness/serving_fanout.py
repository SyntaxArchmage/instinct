#!/usr/bin/env python3
"""Figure "new-designs" (c): time to finish 2, 4, 8 sibling requests that share an 8K-token prefix.

Runs instinct-paper/scripts/fanout.py with the plotted arms: llama.cpp with split slots and no host
cache, Pokemon without and with waiting ("instinct-paged", "instinct-paged+dedup").
"""

import argparse
import os
import subprocess
import sys

import serving_replay as serving


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--tag', default='default')
    parser.add_argument('--dry-run', action='store_true', help='print the command without running it')
    args = parser.parse_args()
    out = serving.RESULTS / 'serving-qwen38-27b-fanout' / f'{args.tag}.json'
    command = [sys.executable, '-I', str(serving.SCRIPTS / 'fanout.py'), '--code', str(serving.ROOT),
               '--model', str(serving.GGUF), '--server', str(serving.SERVERS['instinct']),
               '--llama-server', str(serving.SERVERS['llama']), '--llama-cache-mib', '0',
               '--engines', 'llama.cpp-split', 'instinct-paged', 'instinct-paged+dedup', '--out', str(out)]
    env = dict(os.environ, **serving.PLAIN, CUDA_VISIBLE_DEVICES=args.gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID')
    if args.dry_run:
        print(' '.join(command))
        return 0
    if out.exists():
        raise SystemExit(f'{out} exists; use a fresh --tag')
    out.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.call(command, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
