---
title: Limits
description: Stability tiers, fixed-shape vs dynamic trade-offs, FFI dlopen trust boundaries, untrusted binary parser boundaries, and Heme's pre-1.0 Blood toolchain pin.
---

# Limits

Heme (`v0.2.0`) is pre-1.0 software pinned to **Blood 0.0.28**. It exposes a broad
surface across tensors, static and eager autodiff, neural networks, interchange codecs,
and native GPU backends—and those areas do **not** all share the same maturity or
real-hardware test mileage. This page documents those boundaries plainly so you can
judge what is solid today and where you need extra caution.

## Stability & verification tiers

| Tier | Subsystems | Verification status | Caveats |
| --- | --- | --- | --- |
| **Tier 1 — Battle-tested** | Core `heme` CPU tensors, SIMD GEMM, `Graph` VJP/JVP/fusion/pooling, `Tape`, core NN layers & 21 losses, optimizers, SafeTensors v1, Heme CRC32 checkpoints, **NVIDIA CUDA (`sm_75`/`sm_80`/`sm_89`)** | Verified every commit in CI (release tests, 1,024–4,096-seed property tests, VM/guard/ASan/UBSan/TSan sanitizers, 0-alloc budgets, C++20 host kernel tests) plus real-GPU parity & 27,900-sample benchmarks on **Tesla T4, L4, and A100** | No NVIDIA GPU runner on GitHub-hosted CI; hardware CUDA runs are executed manually/periodically on real GPUs (`sm_90`/`sm_120` are compile- and zero-spill-verified via `ptxas`, not hardware-benchmarked yet) |
| **Tier 2 — Build & host-conformance verified** | **Apple Metal + MPS** (`backends/metal`), **Vulkan 1.1+ compute** (`backends/vulkan`), **CPU HAL** (`backends/cpu`), **OpenCL 1.2+** (`backends/opencl`), **WebGPU** (`backends/webgpu`), host **ABI v4 reference backend**, `apps/heme` 15-command CLI & OpenAI HTTP/SSE server, `bindings/c/` C11 API & `bindings/python/` (NumPy + DLPack v1.0), Windows MSVC/CMake build | Metal compiles on `macos-arm64` CI with `-Werror`; Vulkan shaders compile via `glslc` and pass `vulkan-v4-test` + `demo.parity.main` when a Vulkan driver is available; CPU HAL, OpenCL, WebGPU, C/Python bindings, and Windows CMake/MSVC builds are verified in CI; ABI v4 contract & distributed logic are exercised against the 4-virtual-device reference backend in CI | Less real-hardware training mileage across diverse Apple Silicon / Intel / AMD / OpenCL / WebGPU drivers than CUDA; performance tuning on newer HALs lags CUDA |
| **Tier 3 — Newer / lightly hardware-verified** | **AMD ROCm** (`backends/rocm`), multi-node **NCCL / RCCL** collectives, distributed sessions (`Zero1`/`Zero2`, `FsdpSession`, `TensorParallelSession`, `RingAttentionSession`, `ExpertParallelMoeSession`, `PipelineSession`), pure-Blood **GGUF v3 / ONNX opset 18 / PyTorch `.pt` / NumPy `.npy`/`.npz` / Parquet / Arrow IPC / TAR / image & audio** codecs, advanced model wrappers (SSM/Diffusion/CLIP/RLHF) | Unit-tested in Blood, cross-checked against the expanded Python stdlib oracle (`scripts/check_oracle.py`), and exercised by the 16-parser & ABI v4 fuzz harnesses (`fuzz/`, `make test-fuzz`) | ROCm and multi-node NCCL/RCCL have **not** been validated on multi-node AMD/NVIDIA production clusters in CI (a `workflow_dispatch` self-hosted `.github/workflows/gpu-hardware.yml` workflow is provided for hardware runners); format codecs cover Heme's supported op/dtype subsets rather than every third-party file in the wild |

If you hit a numerical mismatch, driver quirk, or unsupported third-party model file in
Tier 2 or Tier 3, please file an issue with a minimal reproducer rather than assuming it
has seen the same mileage as Tier 1.

## Fixed-shape `Graph` vs dynamic, symbolic, and eager trade-offs

Heme deliberately offers multiple execution models with distinct trade-offs:

- **Static `Graph` (fastest, zero-alloc replay)**: Every node has a fixed shape with
  strictly positive axis lengths (`dim >= 1`). Native GPU backends further cap tensor
  rank at **16 axes** (`HEME_RANK == 16`) and matrix dimensions at `INT_MAX` for BLAS
  interoperability. Zero-length tensors are only represented at interchange boundaries
  via `MaybeEmptyTensor`, not inside active graph ops.
- **`DynamicGraph` / `DynamicTrainer` / `DynamicSession`**: Avoid fixed-shape
  boilerplate by caching compiled graphs/sessions in an LRU keyed by input shape
  signature. Workloads with unboundedly many distinct shapes will thrash the cache and
  pay repeated lowering/compilation costs.
- **`SymbolicGraph` & `ShapeBucketCache`**: Bound recompilation by rounding dynamic
  axes up to buckets (`PowerOfTwo`, `MultipleOf`, `Custom`), trading extra padded
  compute and memory for predictable cache size.
- **`RaggedTensor` / `NestedTensor`**: Pack variable-length sequences without padding
  waste for supported ops (`ragged_linear`, `varlen_attention`), rather than being a
  drop-in replacement for every dense `Graph` op.
- **Define-by-run `Tape` & `GpuTape`**: Support arbitrary host-side control flow and
  changing shapes per iteration, but allocate/record operations dynamically each step
  instead of achieving static `Graph`'s zero-allocation replay or full whole-graph CUDA
  Graph capture.

## FFI `dlopen` trust boundary (`heme.cuda`)

Heme enforces a strict package-level trust split:

- **`heme` (core CPU package)**: declares `caps: []`, zero FFI, and zero `unsafe`. It
  cannot open files, touch the network, or invoke foreign C code.
- **`heme.cuda` (optional GPU/HAL package)**: declares `caps: []` and zero `std.Unsafe`,
  but uses Blood's `ffi` mechanism to compile [`cuda/bridge.c`](https://github.com/Cameron-Lyons/heme/blob/main/cuda/bridge.c),
  which dynamically loads a caller-supplied shared library at runtime (`dlopen`/`dlsym`
  on Linux/macOS; `LoadLibraryA`/`GetProcAddress` on Windows).

**What this means operationally:**

1. Consumers must explicitly opt in with `Dep { name: "heme.cuda", allow_ffi: true }`
   and wire `provide { heme.cuda.Native }` at an authorized application root.
2. **Blood does not sandbox native code.** Any shared library passed to
   `Session.open_with`, `Session.open_hal`, `HalRegistry`, or `register_custom_op`
   executes arbitrary native machine code with the **full privileges of the host
   process**.
3. Never pass untrusted, user-controlled, or world-writable library paths to
   `heme.cuda`. Build native backends (`libheme_cuda.so`, `libheme_metal.dylib`,
   `libheme_rocm.so`, `libheme_vulkan.so`) from a trusted checkout matching
   `HEME_ABI == 4`.
4. Bugs inside third-party GPU drivers, CUDA/ROCm/Metal/Vulkan runtimes, or custom
   native ops can segfault or corrupt process memory outside Blood's safety guarantees.

## Untrusted binary parser boundaries

Heme includes pure-Blood binary codecs and readers for:

- **Model formats**: SafeTensors v1 (`SafeTensorsFile`, `SafeTensorsHeader`,
  `SafeTensorsIndex`), GGUF v3 (all 22 GGML quantization types + split GGUF),
  ONNX opset 18 (pure-Blood Protobuf decoder/encoder), PyTorch `.pt`/`.pth`
  (allowlisted non-executing pickle VM), NumPy `.npy`/`.npz`, and Heme CRC32
  checkpoints.
- **Data & media formats**: Apache Parquet (including Snappy decompression),
  Apache Arrow IPC streams/files, WebDataset TAR archives, PNG/JPEG/WebP/GIF/
  TIFF/BMP/PPM/PGM images, and WAV/FLAC/MP3 audio.

All 16 parsers expose explicit caller-configurable resource caps
(`IoParserLimits` and `ParserLimits`) and are exercised by the deterministic
mutation and bomb corpus in `fuzz/fuzz_parsers.blood` (alongside the C++
`libFuzzer` harness `fuzz/fuzz_abi_v4.cpp` for the native HAL boundary).
However, **they have not undergone an external third-party security audit or
multi-day continuous OSS-Fuzz campaign**:

- Always pass strict `IoParserLimits` / `ParserLimits` when decoding untrusted
  network inputs to cap header sizes, decompressed output bytes, nesting depth,
  and image pixel dimensions.
- ONNX import supports Heme's mapped opset 18 operator subset; exotic ops, custom
  domains, or control-flow subgraphs from arbitrary external ONNX models may fail with
  an unsupported-operator error rather than executing silently.
- Treat untrusted model checkpoints and datasets defensively by combining Heme's
  `IoParserLimits`/`ParserLimits` with OS-level process/memory sandboxing. See
  [`SECURITY.md`](https://github.com/Cameron-Lyons/heme/blob/main/SECURITY.md)
  for vulnerability reporting scope.

## Pre-1.0 Blood toolchain & compatibility pin

- **Blood 0.0.28 pin**: `workspace.blood` pins `toolchain: "0.0.28"` and `package.lock`
  pins exact dependency refs. Blood `0.0.x` is pre-alpha and breaks syntax, stdlib, or
  compiler behavior between releases. A separate daily canary workflow tests Heme
  against the latest Blood release so upstream breaks surface quickly without making
  pull-request CI flaky.
- **No pre-1.0 API stability promise**: Public types, method signatures, checkpoint
  metadata conventions, and `HEME_ABI` may change across `0.x` releases until `1.0.0`.
  When upgrading, rebuild native GPU backends from the same Heme tag so `HEME_ABI`
  matches.
