#!/usr/bin/env python3
"""Round lock for the RSI dev loop.

A loop tick that arrives while a round is unfinished must not start a second
target. The lock lives under var/ (gitignored), records the focus and one-line
task, and is cleared when the round reaches its normal end. `check` exits 0
while a fresh lock exists and prints the task to resume; a stale lock (default
60 min) is removed so a crashed round cannot block the loop forever.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "var" / "loop" / "round.json"
DEFAULT_MAX_AGE_S = 3600


def read_lock() -> dict | None:
    try:
        data = json.loads(LOCK.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    started_at = data.get("started_at")
    if not isinstance(started_at, (int, float)):
        return None
    return data


def check(max_age_s: int) -> int:
    data = read_lock()
    if data is None:
        # A corrupt or partial lock is not a reason to block the loop.
        try:
            LOCK.unlink()
        except OSError:
            pass
        return 1
    age_s = time.time() - float(data["started_at"])
    if age_s >= max_age_s:
        try:
            LOCK.unlink()
        except OSError:
            pass
        print(f"loop: stale round lock ({int(age_s)}s, task: "
              f"{data.get('task', '?')}); taking over", file=sys.stderr)
        return 1
    started = time.strftime("%Y-%m-%d %H:%M:%S",
                            time.localtime(float(data["started_at"])))
    print(f"loop: round in progress since {started}; resume task: "
          f"{data.get('task', '?')} (focus: {data.get('focus', '?')})")
    return 0


def start(focus: str, task: str) -> int:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    payload = {"started_at": time.time(), "focus": focus, "task": task}
    temporary = LOCK.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True) + "\n")
    temporary.replace(LOCK)
    return 0


def clear() -> int:
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check_parser = sub.add_parser(
        "check", help="exit 0 when a fresh round lock exists")
    check_parser.add_argument("--max-age-s", type=int,
                              default=DEFAULT_MAX_AGE_S)
    start_parser = sub.add_parser("start")
    start_parser.add_argument("--focus", required=True)
    start_parser.add_argument("--task", required=True)
    sub.add_parser("clear")
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args.max_age_s)
    if args.command == "start":
        return start(args.focus, args.task)
    return clear()


if __name__ == "__main__":
    sys.exit(main())
