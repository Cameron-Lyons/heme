---
title: Testing
description: Heme's verification layers—unit, property, sanitizer, zero-allocation budget, compile-time type rejection, oracle, host C++ kernel, and real-GPU parity checks—and what each proves.
---

# Testing

Heme separates what can be proved deterministically without a GPU from what requires
real native hardware. Every check targets a specific failure mode; no layer pretends to
cover what it cannot observe. See [Scripts](/reference/scripts) for the full script
inventory and prerequisites.

## Verification layers

### 1. Static hygiene, ABI v4 parity, and strict Blood lint

- **`make check-hygiene`** (`scripts/hygiene.py`): verifies the Blood toolchain pin
  matches across `workspace.blood`, `package.lock`, `README.md`, and `docs/guide.md`;
  asserts exact constant, `HemeSpec` struct-field, and FFI symbol parity across
  `cuda/api.h`, `cuda/abi.blood`, `cuda/bridge.c`, and `cuda/package.blood`; enforces
  Blood style (LF line endings, no trailing whitespace, no trailing semicolons, no
  `unsafe`, no zero-arg `.copy()`, valid 3-line tuned-kernel headers); checks relative
  docs links; and ensures every GitHub Action is pinned to a full 40-character SHA.
- **`make check-lint`** (`scripts/check_lint.py`): runs `blood lint --json` with
  `"lexicon": true` (`blood-lint.json`) and requires **zero** errors, warnings, and
  advice findings, apart from the exceptions listed in
  [`check_lint.py`](../reference/scripts.md#check-lint).

### 2. Pure-Blood unit tests & randomized property tests

- **`blood test --release`**: exercises colocated `*_tests.blood` suites across
  `heme/tensor/`, `heme/graph/` (including finite-difference `gradcheck_tests.blood`
  for VJP and JVP), `heme/nn/`, `heme/train/`, `heme/io/`, `cuda/`, `apps/heme/`
  (using `std.sys.MemFs` for deterministic filesystem tests), and `examples/`.
- **`blood test heme/property_tests.blood --release --seeds 1024`** (4,096 seeds in
  the sanitizer suite): tests randomized matrix products, broadcasting, axis
  permutations, and sliding windows against reference invariants.

### 3. Runtime sanitizers, guards, and dual-engine execution

- **`make test-sanitizers`**: runs the Blood test suite across:
  - Blood's VM engine (`BLOOD_TEST_VM=1`, `BLOOD_NO_VERDICT_CACHE=1`),
  - allocator guard pages (`--guard` and `--guard=underflow`),
  - Blood + native C/C++ **ASan**, **UBSan**, and **TSan** (`--asan`, `--ubsan`,
    `--tsan`, in both debug and `--release` modes), and
  - strict `-std=c11 -Wall -Wextra -Werror` compilation of `cuda/bridge.c` under both
    `gcc` and `clang`.

Running both Blood's native backend and VM catches compiler/codegen discrepancies that
only appear in one engine.

### 4. Compile-time type-rejection probes

- **`sh scripts/check-types.sh`**: copies the workspace into an isolated temporary
  directory (`mktemp -d`) and compiles negative probes that **must fail** at compile
  time:
  - dropping linear `heme.cuda.Session` or `heme.cuda.Comm` handles without closing;
  - passing a `heme.Tensor` where a `heme.Node` is expected;
  - passing a `heme.Node` where an eager `Tape` `heme.Var` is expected;
  - calling a `Native`-requiring `heme.cuda` API without `needs` / `provide { heme.cuda.Native }`;
  - violating `caps: []` or introducing forbidden `unsafe`.

### 5. Zero-allocation & zero-copy budgets

- **`make check-budgets`** (`scripts/check_budgets.py`): runs all nine CPU
  micro-benchmarks in `examples/bench.blood` with `--json` and fails if **any** warmed
  benchmark loop performs even a single heap allocation or buffer copy (`0` allocs,
  `0` copies). The XOR training test also enforces `@budget(max_heap_allocs: 0,
  max_buffer_copies: 0)`.

### 6. External numerical & interchange oracle

- **`python3 scripts/check_oracle.py`**: cross-checks Heme's binary interchange
  (SafeTensors v1 framing, headers, byte layouts) and numerical reference values against
  an independent Python 3 implementation so format or math bugs cannot hide behind
  self-consistent Blood round-trips.

### 7. Native ABI v4 reference & C++20 host kernel verification

- **`make test-native`**: compiles the 4-virtual-device C++17 ABI v4 reference backend
  (`build/libheme_reference.so`), runs `gemm-test` (cuBLAS argument/layout invariants)
  and `abi-v4-test` (native dtypes, `HE_CAST`, `HE_QMATMUL`, `HE_CONV3D`,
  `HE_GROUPED_GEMM`, `HE_PAGED_ATTN`, `HE_CUSTOM`, collectives), runs
  `ipc-process-test` (shared-memory permissions, untrusted handles, and cleanup across
  two real processes), and runs `examples/parity.blood` against the reference library.
- **`make test-kernels`**: executes CUDA kernel bodies directly on the host with
  synchronized C++20 threads (`backends/tests/kernels.cpp`) across 32, 64, 128, and
  256 simulated lanes—catching indexing, barrier, reduction, and overflow bugs even
  without an NVIDIA GPU present.

### 8. Multi-architecture CUDA `ptxas` & real-GPU parity

- **`make check-cuda`**: compiles `backends/cuda/backend.cu` for `sm_75`, `sm_80`,
  `sm_89`, `sm_90`, and `sm_120` with `-Werror all-warnings` and runs
  `scripts/check_cuda_ptxas.py` to assert all **156 kernels** compile with **0 bytes
  stack frame** and **0 register spills**.
- **`make test-cuda`**, **`make test-metal`**, **`make test-rocm`**, **`make test-vulkan`**:
  build the target native library and execute `demo.parity.main` (plus `vulkan-v4-test`
  on Vulkan, and `abi-v4-test` and `ipc-process-test` on Metal) on real GPU hardware,
  exiting non-zero if no compatible device is found.

## What CI does not prove

GitHub-hosted runners do not attach NVIDIA, AMD, or multi-node RDMA GPUs:

- `ci.yml` proves CPU correctness, sanitizers, budgets, type rejections, oracle checks,
  ABI v4 reference parity, C++20 host kernel correctness, macOS Metal compilation, and
  Windows Blood toolchain setup.
- It does **not** run live `make test-cuda`, `make test-rocm`, `make test-vulkan`, or
  multi-node NCCL/RCCL cluster jobs on every pull request. Those boundaries are tracked
  explicitly in [Limits](./limits.md).
