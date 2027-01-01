---
title: Scripts
description: What each script in Heme's scripts/ directory verifies or generates, what tools it needs, and how to run it locally.
---

# Scripts

Verification and code-generation helpers live in `scripts/` as small POSIX shell
and Python 3 scripts. Every script declares one `# Purpose:`, `# Needs:`, and
`# Run:` metadata header so the summary table below stays mechanically in sync
with the repository.

When adding or updating a script, update its three headers, run
`sh scripts/generate-script-docs.sh`, and paste the output between the
`generated-table` markers below. Run `sh scripts/check-script-registry.sh` (or
`make check-scripts`) to verify there is no drift. CI enforces this check even
on documentation-only pull requests.

<!-- generated-table:start -->
| Script | What it does | Needs |
|---|---|---|
| `scripts/check-script-registry.sh` | Verifies every script in scripts/ has Purpose/Needs/Run headers matching the generated table in docs/reference/scripts.md. | POSIX shell, awk, and sed. |
| `scripts/check-types.sh` | Verifies Blood's compiler rejects invalid linear drops, mismatched tensor/graph/tape types, missing Native capabilities, and forbidden Fs/Unsafe access. | Blood on PATH or in $HOME/.blood/bin. |
| `scripts/check_budgets.py` | Asserts zero heap allocations and zero buffer copies across all 9 CPU benchmarks from `blood bench --json`. | Python 3 (reads `blood bench --json` on stdin). |
| `scripts/check_cuda_ptxas.py` | Verifies `ptxas -v` compiler logs report 0 stack frame bytes and 0 register spills across all CUDA kernels. | Python 3 and a `ptxas -v` build log (`make check-cuda`). |
| `scripts/check_lint.py` | Asserts zero errors, warnings, and advice findings from `blood lint --json`. | Python 3 (reads `blood lint --json` on stdin). |
| `scripts/check_oracle.py` | Validates Heme numerical operators (matmul, softmax, layernorm, conv2d, AdamW) and binary interchange formats (SafeTensors v1, CRC32 checkpoints, GGUF v3 Q4_0/Q8_0, NumPy .npy/.npz, PyTorch .pt, ONNX opset 18) against an independent Python stdlib oracle. | Python 3 and Blood on PATH or in $HOME/.blood/bin (optional NumPy cross-check). |
| `scripts/compile_vulkan.py` | Compiles Vulkan GLSL compute shaders to SPIR-V and generates an embedded C header. | Python 3 and `glslc` (shaderc). |
| `scripts/embed_metal.py` | Embeds Apple Metal MSL kernel source as a C byte-array header for `backends/metal/backend.mm`. | Python 3. |
| `scripts/generate-script-docs.sh` | Generates the script registry Markdown table in docs/reference/scripts.md from script metadata headers. | POSIX shell and awk. |
| `scripts/hygiene.py` | Verifies toolchain pins, SHA-256 sums, ABI parity, Blood style, docs links, and CI workflow hardening. | Python 3. |
<!-- generated-table:end -->

See [Testing](/project/testing) for how these checks combine with Blood's
sanitizer lanes and GPU backend suites. CI workflows install Blood via
[`.github/actions/setup-blood`](https://github.com/Cameron-Lyons/heme/blob/main/.github/actions/setup-blood/action.yml),
verifying pinned archives and installers against committed SHA-256 sums in
[`.github/actions/setup/blood-toolchain.sha256`](https://github.com/Cameron-Lyons/heme/blob/main/.github/actions/setup/blood-toolchain.sha256)
plus archive path-traversal and symlink checks on Linux (`x86_64`, `arm64`),
macOS (`arm64`), and Windows (`x86_64`).

## `check-script-registry.sh` {#check-script-registry}

```sh
sh scripts/check-script-registry.sh
# or: make check-scripts
```

Compares the table between `<!-- generated-table:start -->` and
`<!-- generated-table:end -->` in this document against live output from
`scripts/generate-script-docs.sh`. Fails on missing headers, duplicate headers,
missing rows, or stale rows.

## `check-types.sh` {#check-types}

```sh
sh scripts/check-types.sh
# or: make check-types
```

Copies the workspace into a temporary `mktemp -d` directory so the git checkout
is never modified, then runs 8 compile-time negative probes against Heme's
public API with `blood check`:

1. Dropping linear `heme.cuda.Session` without consuming it via `Session.close` (`linear_not_consumed`).
2. Dropping linear `heme.cuda.Comm` without consuming it via `Comm.close` (`linear_not_consumed`).
3. Double-closing / use-after-move of linear `heme.cuda.Session` (`use_after_move`).
4. Passing a `heme.Tensor` where a `heme.Node` is expected (`type_mismatch`).
5. Passing a `heme.Node` where a `heme.Var` (`Tape`) is expected (`type_mismatch`).
6. Calling `heme.cuda.Session.open` without holding `heme.cuda.Native` (`service_wiring`).
7. Providing host filesystem access (`std.sys.Host` / `.Fs`) inside pure `caps: []` package `heme` (`service_wiring`).
8. Providing forbidden `std.Unsafe` inside pure `caps: []` package `heme` (`service_wiring`).

## `check_budgets.py` {#check-budgets}

```sh
make check-budgets BLOOD_FLAGS=--frozen
```

Reads `blood bench --json` output on standard input and asserts that all 9 CPU
benchmarks execute with `0` heap allocations, `0` heap bytes, and `0` buffer
copies per iteration.

## `check_cuda_ptxas.py` {#check-cuda-ptxas}

```sh
python3 scripts/check_cuda_ptxas.py sm_80 build/cuda-check/sm_80.log
# invoked automatically per architecture by: make check-cuda
```

Parses `nvcc -Xptxas=-v` compiler logs and asserts that every compiled CUDA
entry function reports `0 bytes stack frame`, `0 bytes spill stores`, and
`0 bytes spill loads`.

## `check_lint.py` {#check-lint}

```sh
make check-lint BLOOD_FLAGS=--frozen
```

Reads `blood lint --json` on standard input together with the linter's exit
status and enforces zero errors, zero warnings, and zero advice findings under
`blood-lint.json` (`"lexicon": true`). That file turns off six API-style rules
added in Blood 0.0.29. The script also accepts private functions with several
`bool` parameters and public names ending in `_opt`, which older releases did not
report.

## `check_oracle.py` {#check-oracle}

```sh
python3 scripts/check_oracle.py
# or: make check-oracle
```

Independent Python 3 standard-library oracle (zero external `pip` dependencies
required; cross-checks against NumPy when installed). In a temporary copy of
the workspace, it generates ground-truth SafeTensors v1 binary inputs (`F32`,
`F16`, `I32`, plus `__metadata__`), executes a Blood probe against `heme`, and
verifies:

- Numerical parity against independent Python references for `matmul`,
  `log_softmax`, `softmax`, `LayerNorm`, NHWC `Conv2d`, and 2 steps of `Adam`
  with decoupled weight decay (AdamW).
- Strict SafeTensors v1 wire framing (header length, JSON schema, contiguous
  non-overlapping data offsets, metadata, and exact `F16`/`I32` round-trip).
- Heme checkpoint CRC32 integrity independently recomputed with `zlib.crc32`.
- GGUF v3 binary header, metadata KV table, alignment, and exact `Q4_0` / `Q8_0`
  block dequantization math in both Python and Blood.
- NumPy `.npy` v1.0 and `.npz` ZIP archive binary round-trips.
- PyTorch `.pt` ZIP + non-executing allowlisted pickle structure (inspected via
  `pickletools.genops`) and raw `F32` storage parity.
- ONNX opset 18+ `ModelProto` Protobuf v3 wire structure (`Conv` plus fused
  `Gemm`/`Relu`/`LogSoftmax`/`Exp` graphs) and `heme.import_onnx` numerical
  round-trip parity.

## `compile_vulkan.py` {#compile-vulkan}

```sh
python3 scripts/compile_vulkan.py backends/vulkan/shaders build/vulkan_shaders.inc glslc
# invoked automatically by: make vulkan
```

Compiles the 15 GLSL compute shaders under `backends/vulkan/shaders/` to SPIR-V with
`glslc -O` and emits `build/vulkan_shaders.inc`. Most target `vulkan1.1`; `storage16`
targets `vulkan1.2` and `gemm_coopmat` targets `vulkan1.3`, so `glslc` must support
`GL_KHR_cooperative_matrix`.

## `embed_metal.py` {#embed-metal}

```sh
python3 scripts/embed_metal.py backends/metal/kernels.metal build/metal_kernels.inc
# invoked automatically by: make metal
```

Converts `backends/metal/kernels.metal` into a null-terminated C byte-array
header embedded into `build/libheme_metal.dylib`.

## `generate-script-docs.sh` {#generate-script-docs}

```sh
sh scripts/generate-script-docs.sh
```

Validates the `# Purpose:`, `# Needs:`, and `# Run:` headers of every `.sh` and
`.py` script in `scripts/` and prints the Markdown table used in this page in
deterministic `LC_ALL=C` order.

## `hygiene.py` {#hygiene}

```sh
python3 scripts/hygiene.py
# or: make check-hygiene
```

Enforces repository-wide consistency invariants without needing Blood installed:

- Exact semver synchronization across `workspace.blood`, `package.lock`,
  `heme/package.blood`, `cuda/package.blood`, `apps/heme/package.blood`,
  `README.md`, `docs/guide.md`, and
  `.github/actions/setup/blood-toolchain.sha256`.
- Exact C ABI v4 parity across `cuda/api.h`, `cuda/abi.blood`, `cuda/bridge.c`,
  and `cuda/package.blood`.
- Blood source formatting and safety rules (LF endings, no trailing whitespace,
  no trailing semicolons, no `unsafe`, no zero-arg `.copy()`, valid tuned-kernel
  3-line headers).
- Relative Markdown link integrity across `README.md` and `docs/*.md`.
- GitHub Actions hardening: every external `uses:` across `.github/**/*.yml`
  pinned to a full 40-character commit SHA, top-level `permissions:` on all
  workflows, `timeout-minutes` on every `ci.yml` job, and full coverage in the
  `ci` gate job.
