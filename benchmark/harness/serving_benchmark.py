#!/usr/bin/env python3
"""Compare three Qwen3.8-27B engines on the fixed 24G Owner trajectory."""

import serving_replay as serving


def main():
    parser = serving.parser(__doc__)
    parser.set_defaults(engines=['instinct', 'sglang', 'vllm'])
    args = parser.parse_args()
    jobs = serving.cells(args, 'owner', 24)
    return serving.run(args, 'owner-24g', jobs)


if __name__ == '__main__':
    raise SystemExit(main())
