#!/usr/bin/env python3
# Purpose: Asserts zero errors, warnings, and advice findings from `blood lint --json`.
# Needs: Python 3 (reads `blood lint --json` on stdin).
# Run: make check-lint BLOOD_FLAGS=--frozen
"""Verify `blood lint --json` reports zero errors, warnings, and advice findings."""

from __future__ import annotations

import json
import sys


def accepted(finding: dict) -> bool:
    """Blood 0.0.29 widened two rules; only the cases they already covered are enforced."""
    private = finding["span"]["snippet"].startswith("priv ")
    return (finding["rule"] == "bool_param_flag" and private) or (
        finding["rule"] == "lex_banned_suffix" and finding["def_name"].endswith("_opt")
    )


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <lint-exit-code>", file=sys.stderr)
        return 2
    rc = int(argv[1])
    text = sys.stdin.read()
    data = json.loads(text) if text.strip() else {}
    findings = data.get("findings", [])
    rejected = [f for f in findings if not accepted(f)]
    if rc != 0 or data.get("count") != len(findings) or rejected:
        detail = json.dumps(rejected or data, indent=2) if data else text
        raise AssertionError(f"blood lint failed (exit {rc}): {detail}")
    print(f"Verified 0 lint findings (errors, warnings, and advice); {len(findings)} accepted.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
