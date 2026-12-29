#!/usr/bin/env python3
"""Verify `ptxas -v` logs report zero stack frames and zero register spills for every kernel."""

from __future__ import annotations

import pathlib
import re
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <arch> <ptxas.log>", file=sys.stderr)
        return 2
    arch = argv[1]
    text = pathlib.Path(argv[2]).read_text(encoding="utf-8")
    entries = re.findall(r"Compiling entry function .*? for .+?\n", text)
    frames = re.findall(
        r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
        text,
    )
    assert entries and len(frames) == len(entries), (
        f"{arch}: expected matching ptxas entry/frame lines ({len(entries)} vs {len(frames)})"
    )
    bad = [(int(s), int(st), int(ld)) for s, st, ld in frames if int(s) or int(st) or int(ld)]
    assert not bad, f"{arch}: non-zero stack/spill metrics: {bad}"
    print(f"Verified {arch}: {len(entries)} kernels, 0 bytes stack frame, 0 bytes spill.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
