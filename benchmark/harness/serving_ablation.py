#!/usr/bin/env python3
"""Figure "new-designs" (a, b, d): Pokemon with one design turned off, on whole replays at 24G.

Panel (c), the fork fan-out, is serving_fanout.py. The "whole entries" bar of (a) comes from an
engine before the block host tier (commit 4e8fe6dd) and cannot be produced by this tree.
"""

import serving_replay as serving
from serving_pressure import FIXED

# Panel (d) without admission control needs its own build; see the README of this directory.
NO_ADMISSION = serving.ROOT / 'var/ablation/no-admission/inference/instinct-server'
SCALE4 = serving.SHAPES['owner']       # 16 tasks, scale 4: the end-to-end load
PANELS = {                             # panel: [(profile, lanes, scale, shape, overrides)]
    'host': [('host-none', 2, 8, FIXED[-1], dict(host_cache='off')),
             ('host-blocks', 2, 8, FIXED[-1], {})],
    'residency': [('dual', 1, 4, SCALE4, dict(gap_s=0.5, kv=dict(preclean_tokens=0))),
                  ('predictive', 1, 4, SCALE4, dict(gap_s=0.5, kv=dict(preclean_tokens=32768)))],
    'admission': [('batch1', 1, 4, SCALE4, {}),
                  ('batch4-no-admission', 4, 4, SCALE4, dict(binary=str(NO_ADMISSION), admission=False)),
                  ('batch4', 4, 4, SCALE4, {})],
}


def main():
    parser = serving.parser(__doc__, scan=False)
    parser.add_argument('--panels', nargs='+', choices=PANELS, default=list(PANELS))
    args = parser.parse_args()
    jobs = [serving.profile_job(args, 24, profile, 'instinct', lanes, scale, shape, **overrides)
            for panel in args.panels for profile, lanes, scale, shape, overrides in PANELS[panel]]
    if not args.dry_run and not args.example_csv and 'admission' in args.panels and not NO_ADMISSION.exists():
        parser.error(f'Build the server without admission control first: {NO_ADMISSION}')
    return serving.run(args, 'qwen38-27b-ablation', jobs)


if __name__ == '__main__':
    raise SystemExit(main())
