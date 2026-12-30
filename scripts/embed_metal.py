#!/usr/bin/env python3
# Purpose: Embeds Apple Metal MSL kernel source as a C byte-array header for `backends/metal/backend.mm`.
# Needs: Python 3.
# Run: python3 scripts/embed_metal.py backends/metal/kernels.metal build/metal_kernels.inc
"""Embed Apple Metal MSL source into a C byte-array header for `backends/metal/backend.mm`."""

from __future__ import annotations

import pathlib
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <kernels.metal> <output.inc>", file=sys.stderr)
        return 2
    src = pathlib.Path(argv[1])
    dst = pathlib.Path(argv[2])
    data = src.read_bytes()
    body = ",".join(str(b) for b in data) + ",0"
    dst.write_text(
        f"static const unsigned char kHemeMetalSourceBytes[] = {{{body}}};\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
