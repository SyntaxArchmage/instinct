#!/usr/bin/env python3
"""Figure "new-scaling" (a, c, d): goodput as the memory budget, context length, or task count grows.

Panel (b), the concurrency levels, is the Owner 48G row of serving_matrix.py. The 32K point of (c)
is its Owner 48G, one-lane cell, and the 16-task point of (d) is the 48G cell of (a).
"""

import serving_replay as serving
from serving_pressure import FIXED

PANELS = 'memory', 'context', 'tasks', 'nohost'
ENGINES = 'instinct', 'vllm', 'sglang', 'llama'
BUDGETS = 24, 32, 40, 48, 64, 80
SHAPE_16K = FIXED[-1]                  # 16 tasks, scale 8: the load of panel (a) and of "new-pressure"
SHAPE_8K = '2bff406e25fd3e931f6487af454d4aecac6549cb90c3f02aa1db370720d9d230'
TASKS = {8: 'a8d20bf3df10a9cc07e67f50d42361b30def9ef256cb5d621d8f7e2b5a51b98f',
         32: 'b88fc4498430022d915372d86420c936b4cf59c98275978992c2bf7274530872'}


def jobs(args, panels):
    def job(profile, tier, engine, lanes, sessions, scale, shape, **overrides):
        return serving.profile_job(args, tier, profile, engine, lanes, scale, shape, sessions=sessions, **overrides)

    found = []
    if 'memory' in panels:
        found += [job('mem', tier, engine, 2, 16, 8, SHAPE_16K) for tier in BUDGETS for engine in ENGINES]
    if 'context' in panels:
        found += [job(profile, 48, engine, 1, 16, scale, shape)
                  for profile, scale, shape in (('ctx8k', 16, SHAPE_8K), ('ctx16k', 8, SHAPE_16K))
                  for engine in ENGINES]
    if 'tasks' in panels:
        found += [job(f'tasks{count}', 48, engine, 2, count, 8, shape)
                  for count, shape in TASKS.items() for engine in ENGINES]
    if 'nohost' in panels:              # Pokemon without its host tier, on the load of (a)
        found += [job('mem', tier, 'instinct', 2, 16, 8, SHAPE_16K, host_cache='off') for tier in BUDGETS]
    return found


def main():
    parser = serving.parser(__doc__, scan=False)
    parser.add_argument('--panels', nargs='+', choices=PANELS, default=list(PANELS))
    args = parser.parse_args()
    return serving.run(args, 'qwen38-27b-scaling', jobs(args, args.panels))


if __name__ == '__main__':
    raise SystemExit(main())
