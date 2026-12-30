---
title: Roadmap
description: What Heme v0.2.0 ships today, open engineering gaps, and the dependency-ordered priorities toward 1.0.
---

# Roadmap

Heme is pre-1.0 (`v0.2.0`, pinned to Blood `0.0.28`). Until `1.0.0`, no backward
compatibility is promised across minor `0.x` releases. This page summarizes what ships
today, where the honest gaps remain, and the order of work that comes next.

## What ships in `v0.2.0`

- **Pure-Blood CPU engine (`heme`, `caps: []`)**:
  - Dense `f32`, zero-copy strided `TensorView` compute, 11-dtype `TypedTensor` (incl.
    OCP FP8 `F8E4M3`/`F8E5M2`), `ComplexTensor` + FFT/STFT, `linalg`, sparse
    COO/CSR/CSC + 2:4 structured sparsity, and NF4/GPTQ/AWQ/W8A8/W4A16 quantization.
  - Multi-dtype static `Graph` IR with VJP, JVP, subgraph control flow (`cond`,
    `while_loop`, `scan`), activation checkpointing (manual & automatic), lifetime
    buffer pooling, full parallel CPU op coverage, SIMD GEMM, and zero-allocation
    warmed replay.
  - Complete define-by-run `Tape` autograd with NN, 21-loss, JVP/HVP, checkpointing,
    and eager optimizer parity.
  - Neural network stack covering vision (Conv 1D–3D, ConvTranspose, pooling,
    DeformConv2d, SparseConv2d), Transformers (MHA/GQA/RoPE/ALiBi, KV & PagedAttention
    serving, LoRA/compressed QLoRA, sparse MoE), RNN/GRU/LSTM, tokenizers + regex/JSON
    Schema constrained decoding, reference models (ResNet, ViT, GPT-2, Llama, Mamba,
    RWKV, DiT/UNet2d, CLIP), RLHF (DPO/GRPO/PPO), out-of-core streaming data loaders &
    codecs, and SafeTensors v1 / GGUF v3 / ONNX opset 18 interchange.
- **Optional pluggable ABI v4 GPU HAL (`heme.cuda` + `backends/`)**:
  - Versioned `HEME_ABI == 4` C contract with cross-platform `cuda/bridge.c`
    (`dlopen` on POSIX, `LoadLibraryA` on Windows), linear RAII helpers
    (`Session.with_open`, `Session.with_options`, `Comm.with_init`), and human-readable
    `Error.message` diagnostics on both `heme.Error` and `heme.cuda.Error`.
  - Native backends for NVIDIA CUDA (156 zero-spill kernels across `sm_75`–`sm_120`),
    Apple Metal + MPS (63 kernels), AMD ROCm (HIP + rocBLAS + HIP Graphs + RCCL),
    Vulkan 1.1+ (11 embedded SPIR-V shaders), and a 4-virtual-device C++17 reference
    backend.
  - High-level `GpuTrainer`, eager `GpuTape`, and distributed abstractions (DP,
    ZeRO-1/2, FSDP, TP/SP, Ring Attention CP, Expert Parallelism, 1F1B Pipeline).
- **Tooling, CLI & documentation**:
  - `apps/heme` CLI (`inspect`, `verify`, `convert`, `demo`, `info`) with deterministic
    `MemFs` tests, plus copy-pasteable standalone starter in `examples/starter/`.
  - Hardened CI with committed SHA-256 Blood toolchain verification, compile-time
    type-rejection probes, external numerical/format oracle, Blood daily compatibility
    canary, and this VitePress site with live `blood map --docs` API generation.

## Open gaps

These gaps are explicitly called out in [Limits](./limits.md) and drive the next
milestones:

1. **Automated real-hardware GPU CI beyond CPU/reference**: CUDA parity and benchmarks
   currently run on real T4/L4/A100 GPUs manually rather than on every PR; Metal,
   Vulkan, and ROCm need systematic real-hardware regression & benchmark suites across
   Apple Silicon, AMD RDNA/CDNA, and Vulkan drivers.
2. **Multi-node collective & distributed cluster validation**: `DistributedSession`,
   ZeRO/FSDP, TP/SP, Ring Attention, Expert Parallelism, and `PipelineSession` are
   verified against the 4-virtual-device reference backend and local single-node paths,
   not yet soak-tested across multi-node NCCL/RCCL clusters.
3. **Parser hardening & resource caps**: Pure-Blood GGUF, ONNX, SafeTensors, Parquet,
   Arrow IPC, TAR, PNG, and WAV decoders need explicit caller-configurable memory/element
   budgets and corpus fuzzing before accepting untrusted external files.
4. **Broadening native GPU fused-op & quantized coverage**: Push native FP8/NF4/Q4_0
   and FlashAttention/MoE kernel parity + tuning evenly across Metal, ROCm, and Vulkan
   (not only CUDA), and reduce host round-trips in `GpuTape` and `DynamicSession`.
5. **Expanded real-world ONNX & HF model compatibility**: Broaden ONNX opset 18 import
   coverage and verify end-to-end weight loading + generation against a wider matrix of
   public HuggingFace SafeTensors and GGUF checkpoints.
6. **Tracking Blood toward 1.0**: Keep Heme tracking Blood `0.0.x` releases cleanly via
   the daily `blood-compat` canary, adopting upstream compiler/stdlib improvements
   (SIMD, allocator controls, package tooling) and freezing Heme's public `1.0.0` API
   once Blood stabilizes.
