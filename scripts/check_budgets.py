#!/usr/bin/env python3
# Purpose: Asserts zero heap allocations and zero buffer copies across all 9 CPU benchmarks from `blood bench --json`.
# Needs: Python 3 (reads `blood bench --json` on stdin).
# Run: make check-budgets BLOOD_FLAGS=--frozen
"""Verify all 9 CPU benchmarks execute with zero heap allocations and zero buffer copies."""

from __future__ import annotations

import json
import sys

EXPECTED_BENCHMARKS = 9
ZERO_METRICS = (
    "allocs_per_iter",
    "heap_bytes_per_iter",
    "buffer_copies_per_iter",
)


def main() -> int:
    data = json.load(sys.stdin)
    assert data.get("ok") is True, f"bench failed: {data}"
    benches = data.get("benchmarks", [])
    assert len(benches) == EXPECTED_BENCHMARKS, (
        f"expected {EXPECTED_BENCHMARKS} benchmarks, got {len(benches)}"
    )
    bad = [
        (b["name"], {k: b["stats"][k] for k in ZERO_METRICS})
        for b in benches
        if any(b["stats"][k] != 0 for k in ZERO_METRICS)
    ]
    assert not bad, f"non-zero benchmark budgets: {bad}"
    print(f"Verified 0 allocs and 0 buffer copies across {len(benches)} CPU benchmarks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
