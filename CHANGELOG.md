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
- Exporting a Metal buffer over IPC no longer separates it from a session or DLPack
  capsule that already uses its memory. The first export now returns `HE_UNSUPPORTED`
  in that case, also after the session has closed. Exporting first and using the buffer
  afterwards works.
- On the CPU, importing an IPC handle of another process no longer returns a buffer that
  the importing process exported itself.
- Streams of one session run in order on Metal, Vulkan, ROCm and OpenCL. On the CPU, their
  forward and training steps run one at a time, and events set the order. Two streams
  could overwrite each other's results or scratch memory, and growing that memory,
  reading a slot, or closing the session could free or read memory still in use.
- One thread may wait for a stream, or record and wait for events on it, while another adds
  work to it. That could crash Metal, hang Metal and the CPU, and fail or wait for the
  wrong work on ROCm.
- An error in earlier asynchronous work is returned by the next sync on Metal, Vulkan,
  ROCm, OpenCL and the CPU, also after its stream was destroyed. A training step returns
  its own error even if another thread syncs its stream first. Destroying a CPU event
  that a stream still waits for no longer hangs.
- Metal matmuls of two `BF16` matrices whose rows are a multiple of 8 long no longer abort
  the process, and products of `F8` with `F32` or `BF16` no longer overflow at 65504. A
  product that is transposed next no longer writes past the end of its scratch memory when
  its second matrix is the larger one.
- CUDA matmuls that mix `F32` or `BF16` with another type, and `BF16` matmuls on cards
  without hardware for it, no longer go through `F16`, which overflowed at 65504 and lost
  precision, unless the math mode asks for it. They are slower there. Matmuls that mix
  `F64` with another type no longer go through `F32` on ROCm, and no longer round to the
  math mode on WebGPU and on OpenCL devices without `F64`.
- Fused steps on Metal, CUDA, ROCm and Vulkan no longer ignore the type of intermediate
  results, such as an integer, which changes them. The LayerNorm gradient on Metal and
  Vulkan no longer assumes that the input was centred by its own mean.
- NaN no longer disappears in a matmul followed by `relu` on CUDA and ROCm, in an MSE
  loss over thousands of values on CUDA, in a sum over thousands of values on CUDA cards
  without fast `F64`, and in fused attention and `relu` gradients on Vulkan. On CUDA and
  ROCm that `relu` is now a step of its own. A matmul followed by `gelu` on ROCm uses the
  exact function.
- Eager operations may write to one of their own inputs on every backend, also through a
  second handle to the same memory. Matmuls and transposes read values that they had
  already overwritten.
- An eager operation or session on CUDA and ROCm no longer starts before the upload or
  copy of its input is done, and on CUDA a new buffer is cleared before it can be used.
  The clearing could wipe the result of the operation that followed it.
- A refused call on CUDA and ROCm, such as a buffer that is too large, no longer makes
  the next operation fail with the same error.
- Converting or padding with a negative float gives 0 in every unsigned integer type on
  every backend. The result depended on the types, the device and the compiler. Integers
  still wrap around.
- ROCm converts and moves integers exactly. Most went through `F32`. Its eager operations
  use the input each operand names and reject a spec that does not fit its buffers.
- OpenCL and WebGPU round to `F8` and to the `TF32` math mode like the other backends, and
  read a paged key/value cache of more than one block in the same layout.
- A larger `F8` matmul on CUDA cards with `F8` hardware no longer frees scale buffers that
  a captured graph still uses.
- The Python package finds the library that `make c-bindings` builds on macOS
  without setting `HEME_C_LIB`.
- CUDA computes `F64` and integer matmuls exactly. They went through a path that
  converted the inputs to `F16`, which lost precision and overflowed above 65504.
  A bias that is not a float type is no longer read as `F32`.
- CUDA computes elementwise operations and reductions that mix `F64` with another
  type, and `log_softmax` of `F64`, in `F64`, and compares large integers exactly
  whatever the output type. They went through `F32`. The mean of integers into a
  float type keeps its fraction, and `F64` `pow` of a negative base no longer returns
  NaN when the base or the exponent is infinite. Casts between `I8` and `U8` wrap
  around, like the other integer casts, instead of clamping. `U64` values of 2^63 and
  above no longer turn negative when an operation converts them to a float type.
- CUDA `log_softmax` and cross-entropy of `F16`, `BF16` or long rows return NaN for the
  whole row when one value is NaN. They could return normal-looking numbers.
- Vulkan matmuls with at most 4 rows, 32 or more inner elements and 16 or more
  columns no longer return wrong results on GPUs that run a smaller subgroup size
  than they report, such as recent Intel GPUs. Quantized matmuls and attention no
  longer rely on the reported size either.
- Vulkan computes matmuls, convolutions and biases that mix `F64` or other types
  with `F32`. They read the other type's bits as `F32`.
- Vulkan matmuls fused with a bias or activation no longer overwrite their own
  inputs when the buffer pool is on.
- Vulkan reduces long rows of integers and `F64`, often 50 times faster. Rows of
  several million values lost the device.
- OpenCL computes matmuls, elementwise operations, comparisons and `log_softmax`
  that mix `F64` with another type in `F64`.
- Vulkan, OpenCL and WebGPU slice, concatenate, pad, gather, index, unfold and rank
  (top-k) large integers exactly, cast them to and from `F64` exactly, and
  scatter-add, index-add and fold them exactly. So does Metal. `F64` values keep
  their precision too, except that devices without 64-bit floats, which include
  every Metal and WebGPU device, still add, compare and reduce them as `F32`. All of
  these went through `F32`, which rounds integers above 2^24. Fold, unfold and `F64`
  to `I8`/`U8` casts had the same problem on CUDA, CPU and the reference backend.
  `F64` values too small for a normal `F32` are rounded to a subnormal one, not to 0.
- Metal reduces long rows of integers about 100 times faster. Top-k of integers and
  `F64` takes up to 1.4 times as long, because it now compares them exactly.
- Vulkan, OpenCL and WebGPU compute functions such as `sqrt`, `exp` and `sigmoid` of
  integers into an integer type. They returned the input unchanged. Integer `pow`
  returned 0 on OpenCL and WebGPU, and rounded large results on Metal.
- OpenCL and WebGPU treat an index that is not a whole number as out of range, instead
  of rounding it down. There, `relu` of NaN is NaN, and `argmax` and `argmin` skip a
  NaN that is not the first value, like on CUDA, Metal, Vulkan and the CPU.
- CUDA, Metal, Vulkan, OpenCL and WebGPU treat integers of 2^63 and above as signed if
  the output type is, and fill in false when they pad a `BOOL` tensor with a fraction,
  like the CPU.
- `round` takes halves away from zero on OpenCL, WebGPU, ROCm and for `F64` on
  Vulkan, like the other backends. It rounded them to even.
- The WebGPU backend works with wgpu-native 27 and later, and with Dawn. It was
  written for an older C API, and its shader did not compile with any version. Small
  negative `I64` values also loaded as 0, an operation that wrote to one of its inputs
  ended the process, and freeing a buffer also freed its DLPack imports. It also runs
  operations on more than 16.7 million elements, allows buffers as large as the GPU
  does, and returns an error code if an operation fails or the device is lost.
- The CPU backend no longer hangs when several threads run different operations at
  once, or in batched matmuls of certain sizes, such as 64 batches of 256x8 by 8x16.
- Vulkan devices without 64-bit floats add floats at the right place when an index
  is above 2^24, or is an `F64` that is not a whole number. They rounded the index.
- Fused steps on Vulkan, CUDA and ROCm no longer read values that no operation has
  written. This gave wrong results for `f(x) * f(x)`, and a sum or difference of the
  same value, such as `tanh(x) * tanh(x)` on Vulkan and CUDA, or
  `log_softmax(x) * log_softmax(x)`. On CUDA also for a LayerNorm or RMSNorm scaled by
  its own deviation, `softmax(m + m)`, `(m + bias) + m` after a matmul `m`, and
  `silu(a)` or `gelu(a)` times the `positive` of another value. On Vulkan also for a
  matmul of `f(x)` transposed if `f(x)` has another use.
- Vulkan, ROCm and Metal no longer return wrong results with the buffer pool on when a
  fused step reads an input after the pool gave its memory to another operation. With
  the pool on, the fused attention step is now off on ROCm.
- Attention on Metal, CUDA, ROCm and Vulkan gives the right gradients when the queries
  and keys are large. They could be zero, huge or infinite. A query whose keys are all
  masked now gives NaN in the fused step, like the separate operations. Training no
  longer uses the fused step on Vulkan and Metal, and for `BF16` on CUDA cards without
  hardware for it, because the separate operations are faster there. Only small heads on
  Metal train slower, up to 21% with 32 values per head. Metal also no longer fuses
  attention with 256 values per head, which was slower.
  `F16` training with a mask no longer hangs the GPU on CUDA, and with a causal mask the
  gradients there are no longer wrong now and then, which could also crash.
- Masked attention on Metal, CUDA, ROCm and Vulkan gives NaN, like the separate
  operations, for a NaN or infinite key or value that the mask hides. It went unnoticed
  if the mask hid all 32 keys of its block, because the kernels skip such blocks. They
  now check the numbers first. `F16` attention on CUDA cards no longer skips blocks
  outside of training, which is faster.
- Paged and varlen attention leave out a key whose score is negative infinity on every
  backend, instead of losing other keys or returning NaN.
- OpenCL and WebGPU eager operations use the input each operand names. They took
  the inputs in list order, so `b - a` returned `a - b`.
- OpenCL and WebGPU IPC handles report their full 64 bytes, like the other backends.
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
- Upgraded pinned Blood toolchain and `blas` dependency from `0.0.28` to
  `0.0.30`. On ARM64 Linux and macOS, Blood now needs Clang 18 or Apple Clang 17
  or later.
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
