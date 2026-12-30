#!/usr/bin/env python3
# Purpose: Asserts zero errors, warnings, and advice findings from `blood lint --json`.
# Needs: Python 3 (reads `blood lint --json` on stdin).
# Run: make check-lint BLOOD_FLAGS=--frozen
"""Verify `blood lint --json` reports zero errors, warnings, and advice findings."""

from __future__ import annotations

import json
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <lint-exit-code>", file=sys.stderr)
        return 2
    rc = int(argv[1])
    text = sys.stdin.read()
    data = json.loads(text) if text.strip() else {}
    count = data.get("count")
    findings = data.get("findings", [])
    if rc != 0 or count != 0 or findings:
        detail = json.dumps(data, indent=2) if data else text
        raise AssertionError(f"blood lint failed (exit {rc}): {detail}")
    print("Verified 0 lint findings (errors, warnings, and advice).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
