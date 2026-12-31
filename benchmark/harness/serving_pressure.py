#!/usr/bin/env python3
"""Figure 16: paired Pokemon host-tier on/off measurements for fixed and sized Owner loads."""

import serving_replay as serving


FIXED = (16, 8, 2, 170664, 'e585e6c39627497aeb4b4535b4ccb818ab2e767935211ba0e4c5de906b6fd249')
SIZED = {
    40: (12, 4, 2, 248096, 'adb9fae0b7a2882407f29cfd6442dd114a2e657666a3ea5382764675b7efa5f6'),
    48: (16, 4, 2, 341328, serving.SHAPES['owner']),
    64: (20, 4, 4, 408064, '3136259a313e8b446d7b6b0bf988c3c965c99b66b5c8cd47560c3497694d30f8'),
    80: (24, 4, 4, 512928, '80f34e3fb0438c7762d27ce2f523fd6b795ba0af8af7286c843b24ea76094983'),
}


def main():
    parser = serving.parser(__doc__, scan=False)
    parser.add_argument('--tiers', nargs='+', type=int, choices=serving.TIERS, default=list(serving.TIERS))
    parser.add_argument('--profile', choices=['fixed', 'sized'])
    parser.set_defaults(engines=['instinct'])
    args = parser.parse_args()
    jobs = []
    for tier in args.tiers:
        for profile, shape in [('fixed', FIXED), ('sized', SIZED.get(tier))]:
            if not shape or (args.profile and profile != args.profile):
                continue
            sessions, scale, lanes, working_set, digest = shape
            args.lanes = [lanes]
            base, = serving.cells(args, 'owner', tier)
            for host_cache in ('on', 'off'):
                jobs.append(dict(base, profile=profile, host_cache=host_cache, sessions=sessions,
                                 scale=scale, working_set_tokens=working_set, expected_shape=digest))
    if not jobs:
        parser.error('No pressure pairs for the requested profile and tiers')
    return serving.run(args, 'qwen38-27b-pressure', jobs)


if __name__ == '__main__':
    raise SystemExit(main())
