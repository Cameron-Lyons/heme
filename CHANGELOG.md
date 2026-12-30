# Changelog

All notable changes to Heme are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Heme adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) (pre-1.0 minor
releases may introduce breaking changes).

## [Unreleased]

### Changed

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
