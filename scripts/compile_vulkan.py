#!/usr/bin/env python3
# Purpose: Compiles Vulkan GLSL compute shaders to SPIR-V and generates an embedded C header.
# Needs: Python 3 and `glslc` (shaderc).
# Run: python3 scripts/compile_vulkan.py backends/vulkan/shaders build/vulkan_shaders.inc glslc
"""Compile Vulkan GLSL compute shaders to SPIR-V and emit an embedded C header."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import sys
import tempfile

SHADER_NAMES = (
    "elementwise",
    "structural",
    "reduce",
    "softmax",
    "indexing",
    "gemm",
    "validate",
    "v4_ops",
    "fused",
    "attention",
    "optimizer",
)


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(f"usage: {argv[0]} <shaders-dir> <output.inc> <glslc>", file=sys.stderr)
        return 2
    shader_dir = pathlib.Path(argv[1])
    out_path = pathlib.Path(argv[2])
    glslc = argv[3]

    lines = ["#pragma once\n#include <stddef.h>\n#include <stdint.h>\n"]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for name in SHADER_NAMES:
            spv_path = tmp / f"{name}.spv"
            subprocess.run(
                [
                    glslc,
                    "-O",
                    "--target-env=vulkan1.1",
                    str(shader_dir / f"{name}.comp"),
                    "-o",
                    str(spv_path),
                ],
                check=True,
            )
            data = spv_path.read_bytes()
            if len(data) % 4 != 0:
                raise ValueError(f"{name}.spv length {len(data)} is not a multiple of 4")
            words = struct.unpack(f"<{len(data) // 4}I", data)
            hex_words = ",".join(f"0x{w:08x}u" for w in words)
            lines.append(
                f"static const uint32_t kVkShader_{name}[] = {{{hex_words}}};\n"
                f"static const size_t kVkShader_{name}_size = sizeof(kVkShader_{name});\n"
            )
    out_path.write_text("".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
