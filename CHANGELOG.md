# Changelog

All notable changes to Heme are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Heme adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) (pre-1.0 minor
releases may introduce breaking changes).

## [Unreleased]

### Added

- **Full 15-command `apps/heme` CLI & OpenAI-compatible HTTP/SSE server**:
  - Reusable OS `mmap` / streaming `ByteRangeSource` (`apps/heme/mmap_source.blood`)
    powering `inspect` and `verify` without buffering multi-GB files in RAM,
    with sharded SafeTensors (`model.safetensors.index.json`) and split GGUF
    auto-discovery.
  - Real ONNX graph validation via `heme.import_onnx` in `verify`, ONNX weight
    extraction (`--from onnx`), PyTorch `.pt`/`.pth` and NumPy `.npy`/`.npz`
    inspection/verification/conversion (`--to npz`, `--to pytorch`), GGUF
    `--quant <f32|f16|bf16|q4_0|q8_0>` conversion, and `--shard-size` sharded
    SafeTensors & split GGUF export.
  - New subcommands: `quantize` (`q4_0`, `q8_0`, `nf4`, `w8a8`, `f16`, `bf16`
    to GGUF/SafeTensors), `run` / `generate` (Llama & GPT-2 GGUF/SafeTensors
    with `--quantized`, `--backend PATH`, `--json-schema`, and `--grammar` GBNF
    constrained decoding), `chat` (`ChatTemplate` single-turn & REPL), `serve`
    (OpenAI-compatible HTTP/1.1 + SSE streaming server for
    `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` backed
    by `LlmEngine` + `ContinuousBatchScheduler`), `train` & `eval`
    (CSV/JSONL/Parquet + JSON config + checkpoint save/resume + `--backend`),
    `bench`, `doctor` (toolchain & HAL auto-discovery + device probing),
    `download` (HuggingFace Hub downloader + SHA-256 verified local cache), and
    `demo --backend PATH`.
- **Embeddable C11 & Python bindings (`bindings/c/`, `bindings/python/`)**:
  - C11 shared library (`bindings/c/heme_c.{h,c}` + `test_heme_c.c`) wrapping
    Heme ABI v4.1 backends (`cuda/api.h`) and DLPack v1.0 (`dlpack.h`) with
    sessions, persistent device buffers, async streams/events, eager ops,
    collectives, pinned host memory, DLPack, and IPC handles.
  - Pure-Python `heme` package (`bindings/python/`) over `ctypes` providing
    `Backend`, `Device`, `Session`, `Stream`, `Event`, `Tensor`, NumPy interop
    (`from_numpy`/`to_numpy`), full DLPack v1.0 `PyCapsule` protocol
    (`__dlpack__`, `__dlpack_device__`, `from_dlpack`), eager ops, IPC handles,
    and a `unittest` suite (`make test-python`).
- **Cross-platform CMake, Makefile, and CI/Release upgrades**:
  - `CMakeLists.txt` supporting Windows MSVC/ClangCL (`.dll` exports) and
    Linux/macOS for `heme_reference`, `heme_c`, `heme_cpu`, `heme_opencl`,
    `heme_webgpu`, `heme_vulkan`, `heme_cuda`, `heme_rocm`, and `heme_metal`.
  - New `Makefile` targets (`cpu`, `test-cpu`, `opencl`, `webgpu`,
    `c-bindings`, `test-python`, `test-fuzz`) and updated Vulkan, ROCm
    (`USE_HIPBLASLT=1`), and Metal recipes.
  - Upgraded `.github/workflows/ci.yml` (full Windows build/tests/CMake +
    `backends-bindings` CI lane for Vulkan/CPU/OpenCL/WebGPU/ROCm/C/Python/fuzz),
    `.github/workflows/release.yml` (Windows `heme.exe` + `.dll`s and
    `libheme_{c,cpu,opencl,webgpu}` release artifacts), and new self-hosted
    real-GPU workflow `.github/workflows/gpu-hardware.yml`.
- **Fuzzing harnesses & expanded external Python oracle**:
  - `fuzz/fuzz_parsers.blood` exercising all 16 pure-Blood binary parsers
    (ONNX, GGUF, SafeTensors, PyTorch, NumPy, Parquet, Arrow, TAR, PNG, JPEG,
    WebP, GIF, TIFF, WAV, FLAC, MP3) against hostile, mutated, and bomb inputs
    under `IoParserLimits` and `ParserLimits`, plus `fuzz/fuzz_abi_v4.cpp`
    (`libFuzzer` + standalone deterministic runner against ABI v4.1 backends).
  - Expanded stdlib-only `scripts/check_oracle.py` to independently cross-verify
    GGUF v3 headers & `Q4_0`/`Q8_0` dequantization math, NumPy `.npy`/`.npz`,
    PyTorch `.pt` ZIP + non-executing `pickletools` structure, and extended
    ONNX opset 18+ graphs (`Gemm`/`Relu`/`LogSoftmax`/`Exp` + `import_onnx`).

### Fixed

- Fixed a `u64` integer underflow in `heme/train/data/arrow.blood`
  (`fb_field_pos`) discovered by `fuzz/fuzz_parsers.blood` when a malformed
  Arrow IPC FlatBuffer declares `vlen > buf.len()`.
- Fixed a crash at process exit on the CPU and Vulkan backends when pinned host
  buffers were still live, and made `host_alloc_pinned` return `HE_ALLOC`
  instead of a 64-byte buffer when rounding `byte_len` would overflow.
- Metal IPC handles no longer create a global `IOSurface`, which any process of
  any user could open by guessing a small integer. Exported buffers now live in
  POSIX shared memory that only the same user can open, under a random name
  carried in the handle. Handles are 64 bytes instead of 16 and are not
  interchangeable with those of earlier builds. Unlike an `IOSurface`, exported
  memory stays allocated until reboot if its process crashes or is killed.
- Metal eager operations write the output buffer's own dtype. They used the math
  mode as the dtype, so any output other than `f32` held wrong data. They now also
  reject a spec that does not match its buffers, like the other backends.
- Metal DLPack exports keep their memory alive after the buffer is freed, imports
  release the capsule they consume, and a shape that does not match the buffer is
  rejected. Exporting a buffer while another thread first shares it over IPC no
  longer crashes.
- The Python package finds the library that `make c-bindings` builds on macOS
  without setting `HEME_C_LIB`.
- CUDA computes `F64` and integer matmuls exactly. They went through a path that
  converted the inputs to `F16`, which lost precision and overflowed above 65504.
- A program no longer crashes at exit when device buffers or communicators are
  still open. The Metal, CPU, Vulkan, OpenCL, WebGPU and reference backends used
  registries that had already been destroyed.

### Changed

- Consolidated the native backends' duplicated collectives, stream/event, DLPack,
  and pinned-memory code into `backends/common/`, and removed redundant copies of
  checked-in shaders. Building Vulkan now compiles every shader from source, so
  `glslc` must support `GL_KHR_cooperative_matrix`.
- Shared the repeated code inside `heme/io`, `heme/train`, `heme/nn`, and `cuda/`,
  about 13,000 fewer lines. The public API and results are unchanged.
- Upgraded pinned Blood toolchain and `blas` dependency from `0.0.26` to
  `0.0.28` (updating `.github/actions/setup/blood-toolchain.sha256` across
  Linux x86_64/arm64, macOS arm64, Windows x86_64, and installers, and
  replacing `Vec.filled(n, .None)` on unbounded generic `Option<S>` in
  `heme/graph/tape/optimizers.blood` to satisfy Blood 0.0.27+'s `T: std.Clone`
  bound on `Vec.filled`).

## [0.2.0] - 2026-12-30

### Added

- **Pluggable GPU HAL (C ABI v4, `HEME_ABI == 4`)**:
  - Multi-backend support across **NVIDIA CUDA** (156 zero-spill kernels across
    `sm_75`–`sm_120`, cuBLAS/cuBLASLt FP16/BF16/FP8 Tensor Cores, WMMA/varlen/
    `Dh=256` FlashAttention, PagedAttention, native Conv3d, MoE grouped GEMM,
    4-stream CUDA Graph replay, NCCL collectives), **Apple Metal + MPS** (63
    MSL kernels, simdgroup QMatmul/FlashAttention/Conv/MoE, MPS GEMM routing),
    **AMD ROCm** (HIP Graphs + cached RCCL), **Vulkan 1.1+ compute** (11
    embedded SPIR-V shaders), and a 4-virtual-device host **C++ reference
    backend**.
  - Native 13-dtype device storage (`F32`, `F16`, `Bf16`, `F8E4m3`, `F8E5m2`,
    `I32`, `I64`, `I8`, `U8`, `Bool`, `Q4Nf4`, `Q4_0`, `Q8_0`), custom native
    op hooks (`HE_CUSTOM`), and multi-node distributed execution (`ProcessGroup`,
    `DistributedSession`, ZeRO-1/2/3 `FsdpSession`, Tensor/Sequence, Ring
    Context, Expert, and 1F1B/Interleaved Pipeline Parallelism).
- **Expanded pure-Blood ML stack (`heme`, `caps: []`)**:
  - Define-by-run eager autograd (`Tape`/`Var`/`GpuTape` with JVP, HVP,
    checkpointing, and eager optimizers), `DynamicGraph`, `SymbolicGraph` /
    `ShapeBucketCache`, `RaggedTensor`, and runtime control flow (`cond`,
    `while_loop`, `scan`).
  - Quantized tensors & GEMM (`Nf4QuantizedTensor`, `GroupQuantizedTensor`,
    `W8A8`, `W4A16`, `Q4_0`, `Q8_0`), linear algebra (`svd`, `qr`, `cholesky`,
    `eigh`, `lu`, `solve`, `inv`, `pinv`), complex FFT/STFT, sparse formats
    (`COO`/`CSR`/`CSC`/2:4), `einsum`, probability distributions, and rich
    LLM/vision/diffusion/SSM layers, tokenizers, KV caches, and constrained
    decoding.
  - Optimizers (`Lion`, `Muon`, `Rmsprop`, `Adagrad`, `Lbfgs`), RLHF trainers
    (`DpoTrainer`, `GrpoTrainer`, `PpoTrainer`), out-of-core `ByteRangeSource`
    streaming (`examples/streaming_io.blood`), GGUF v3, ONNX opset 18
    export/import, and pure-Blood Parquet/Arrow IPC/TAR/PNG/WAV data loaders.
- **API ergonomics, CLI & standalone starter**:
  - Human-readable `Error.message` diagnostics on `heme.Error` and
    `heme.cuda.Error`, scoped linear RAII helpers (`Session.with_open`,
    `Session.with_options`, `Comm.with_init`), Windows FFI bridge support in
    `cuda/bridge.c`, the `apps/heme` CLI, and standalone `examples/starter/`.
- **Documentation site & 100% public API doc coverage**:
  - VitePress site with compiler-generated API reference (`blood map --docs`),
    Blood syntax highlighting, local search, Mermaid diagrams, and explicit
    project limits/roadmap/testing guides.
- **CI/CD supply-chain hardening & verification**:
  - Committed Blood toolchain SHA-256 sums
    (`.github/actions/setup/blood-toolchain.sha256`), Windows setup support,
    daily Blood compatibility canary (`blood-compat.yml`), VitePress Docs
    workflow (`docs.yml`), Conventional Commits auto-tagging (`auto-tag.yml`),
    release artifact workflow with `SHA256SUMS.txt` (`release.yml`), and
    Dependabot (`dependabot.yml`).
  - Compile-time negative type/linearity/capability probes
    (`scripts/check-types.sh`), script registry enforcement
    (`scripts/generate-script-docs.sh`, `scripts/check-script-registry.sh`,
    `docs/reference/scripts.md`), and an independent Python 3 stdlib numerical
    and SafeTensors/CRC32/ONNX reference oracle (`scripts/check_oracle.py`).
  - Governance docs (`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
    `CHANGELOG.md`) and VS Code debug configs (`.vscode/launch.json`,
    `.vscode/tasks.json`).

### Changed

- Upgraded pinned Blood toolchain from `0.0.25` to `0.0.26`.
- Vectorized CPU tensor, graph fusion, parallel runtime, autograd tape, neural
  network, and I/O hot paths with AVX2 SIMD and tiled GEMM microkernels while
  maintaining zero heap allocations and zero buffer copies across all 9 CPU
  benchmarks.

## [0.1.1] - 2026-12-28

### Added

- Reproducible benchmark harness (`examples/bench.blood`) covering 9 warmed
  tensor, inference, and training workloads with zero-allocation budget checks.

### Changed

- Tiled dense CPU matrix products in 4-row × 2-SIMD-vector microkernels and
  vectorized contiguous arithmetic, narrow projections, reductions, and padded
  NHWC unfold/fold passes.
- Lazily allocated graph outputs on first use while preserving buffers across
  provider failures, mapped CUDA reshape/detach nodes directly onto existing
  device buffers, coalesced contiguous CUDA strides, and grouped batched cuBLAS
  dispatches.

## [0.1.0] - 2026-12-28

### Added

- Initial pure-Blood tensor (`heme.Tensor`), static computation graph
  (`heme.Graph`), reverse-mode differentiation, neural network layers, Adam/SGD
  training, SafeTensors checkpointing, runnable demos (`xor`, `stripes`,
  `checkpoint`, `cuda`), and optional NVIDIA CUDA backend (`heme.cuda`) for
  Blood 0.0.25.

[Unreleased]: https://github.com/Cameron-Lyons/heme/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Cameron-Lyons/heme/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/Cameron-Lyons/heme/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Cameron-Lyons/heme/releases/tag/v0.1.0
