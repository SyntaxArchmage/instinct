#!/usr/bin/env python3
"""The scheduler layer must stay model-agnostic (docs/design/05, M4).

`scheduler/` is pure CPU bookkeeping: it may include the standard library and
its own headers, and nothing from inference/. A CMake link dependency would not
catch a header-only include, so this scans the sources instead.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # inference/
SOURCES = [ROOT / "include" / "scheduler", ROOT / "src" / "scheduler"]
# Everything under inference/ except scheduler/ itself.
FORBIDDEN = {"kernel", "loader", "runtime", "models", "frontend", "apps"}
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def main() -> int:
    violations = []
    files = [path for directory in SOURCES if directory.is_dir()
             for path in sorted(directory.rglob("*")) if path.suffix in (".h", ".cpp")]
    if not files:
        print("scheduler boundary: no sources found", file=sys.stderr)
        return 1
    for path in files:
        for target in INCLUDE.findall(path.read_text(encoding="utf-8")):
            head = target.split("/", 1)[0]
            if head in FORBIDDEN:
                violations.append(f"{path}: includes {target}")
    if violations:
        for line in violations:
            print(f"scheduler boundary: {line}", file=sys.stderr)
        return 1
    print(f"scheduler boundary: {len(files)} files clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())