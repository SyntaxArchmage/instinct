#!/usr/bin/env python3
"""End-to-end and Table 4: Qwen3.8-27B, three workloads, four engines, 24/48/80 GB."""

import serving_replay as serving


def main():
    parser = serving.parser(__doc__)
    parser.add_argument('--tiers', nargs='+', type=int, choices=serving.TIERS, default=(24, 48, 80),
                        help='VRAM budgets in GB (default: 24 48 80)')
    parser.add_argument('--workloads', nargs='+', choices=serving.TRACES, default=list(serving.TRACES))
    args = parser.parse_args()
    jobs = [job for tier in args.tiers for workload in args.workloads
            for job in serving.cells(args, workload, tier)]
    return serving.run(args, 'qwen38-27b-matrix', jobs)


if __name__ == '__main__':
    raise SystemExit(main())
