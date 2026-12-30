# Security Policy

## Reporting a vulnerability

Report suspected vulnerabilities privately through
[GitHub Security Advisories for Cameron-Lyons/heme](https://github.com/Cameron-Lyons/heme/security/advisories/new).
Do **not** open a public issue, discussion, or pull request for an unpatched
security bug.

Please include as much of the following as you can:

- the commit SHA or release tag, Blood version, and host platform/GPU backend;
- the attacker-controlled input (for example, a malformed model file, tensor
  shape, or native library path);
- a minimal reproducer or crashing test case.

## Trust boundaries and scope

### In scope

1. **Untrusted binary and text format parsers in `heme/` (`caps: []`)**:
   - SafeTensors v1 (`heme/io/safetensors/`), GGUF v3 (`heme/io/gguf/`),
     ONNX opset 18 (`heme/io/onnx/`), and Heme CRC32 checkpoints
     (`heme/train/checkpoint.blood`).
   - Data codecs in `heme/train/data/` (Parquet, Apache Arrow IPC, WebDataset
     TAR, PNG, BMP, PPM/PGM, WAV, and CSV streaming readers).
   - Tokenizer and model config loaders (`heme/nn/text/`).
   - Any panic, integer/shape overflow, out-of-bounds read/write, unbounded
     memory allocation, or infinite loop triggered by untrusted/malformed input
     bytes is in scope.
2. **Native HAL FFI bridge (`cuda/bridge.c`, `cuda/abi.blood`, `cuda/session.blood`)**:
   - ABI version/struct-size validation (`HEME_ABI == 4`, `sizeof(HemeSpec)`),
     linear handle lifecycle (`Session`, `Comm`), bounds checking before native
     dispatch, and memory safety in `backends/{common,cuda,metal,rocm,vulkan}/`.
3. **Supply-chain tooling**:
   - Toolchain SHA-256 pinning and archive-extraction hardening in
     `.github/actions/setup-blood/action.yml` and CI/release workflows.

### Native `dlopen` / `LoadLibraryA` trust boundary

`heme` itself declares `caps: []`, zero FFI, and zero `unsafe`. By contrast,
the optional `heme.cuda` package compiles `cuda/bridge.c`, which dynamically
loads a caller-supplied shared library at runtime (`dlopen`/`dlsym` on POSIX,
`LoadLibraryA`/`GetProcAddress` on Windows) and invokes exported C ABI v4
function pointers (and optional custom-op shared libraries via
`Session.register_custom_op`).

- **Loaded native code executes with full host process privileges.** Neither
  Blood nor Heme sandboxes native shared libraries.
- Never pass an untrusted, world-writable, or attacker-controlled filesystem
  path to `Session.open`, `Session.open_with`, `Session.open_hal`,
  `CommId.generate`, `HalRegistry`, or `Session.register_custom_op`.
- Downstream consumers must explicitly opt into FFI via
  `Dep { name: "heme.cuda", allow_ffi: true }` and wire
  `provide { heme.cuda.Native }` only at an authorized program root.

## Out of scope

- **Vulnerabilities in Blood itself** (compiler, runtime, standard library, or
  `blood` packages): report upstream to
  [anomalyco/blood](https://github.com/anomalyco/blood).
- **Vendor GPU drivers, runtimes, or compilers**: NVIDIA CUDA / cuBLAS / NCCL,
  Apple Metal / MPS, AMD ROCm / HIP / rocBLAS / RCCL, Vulkan ICDs / `glslc`,
  or OS dynamic loaders. Report these to their respective vendors.
- **Arbitrary code execution via an intentionally loaded malicious native
  backend library**: loading a native `.so`/`.dylib`/`.dll` grants host-process
  execution by design (see the trust boundary above).
- **Documentation site issues** (`docs/`): open a normal public issue unless
  they impact release/workflow security.

## Pre-1.0 security notice

Heme is pre-1.0 (`0.x`) and targets pinned Blood releases (`0.0.26`). Treat
untrusted model weights, datasets, and native backend paths with defense in
depth (OS sandboxing, memory limits, and checksum verification of release
artifacts via `SHA256SUMS.txt`).
