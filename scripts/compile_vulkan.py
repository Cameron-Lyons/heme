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

SHADER_SPECS = (
    ("elementwise", "vulkan1.1"),
    ("structural", "vulkan1.1"),
    ("reduce", "vulkan1.1"),
    ("softmax", "vulkan1.1"),
    ("indexing", "vulkan1.1"),
    ("gemm", "vulkan1.1"),
    ("validate", "vulkan1.1"),
    ("v4_ops", "vulkan1.1"),
    ("fused", "vulkan1.1"),
    ("attention", "vulkan1.1"),
    ("optimizer", "vulkan1.1"),
    ("attention_bwd", "vulkan1.1"),
    ("f64_ops", "vulkan1.1"),
    ("storage16", "vulkan1.2"),
    ("gemm_coopmat", "vulkan1.3"),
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
        for name, target_env in SHADER_SPECS:
            spv_path = tmp / f"{name}.spv"
            subprocess.run(
                [
                    glslc,
                    "-O",
                    f"--target-env={target_env}",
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
