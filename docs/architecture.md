# Repository Architecture

This guide explains how Heme is structured across Blood workspace packages,
internal modules, native GPU backends, scripts, and tests, and where to put new
code.

## Workspace packages and trust boundaries

[`workspace.blood`](https://github.com/Cameron-Lyons/heme/blob/main/workspace.blood) defines the Blood workspace packages with strict
capability and FFI boundaries:

| Package | Path | Namespace | Capabilities / FFI | Role |
| --- | --- | --- | --- | --- |
| `heme` | [`heme/`](https://github.com/Cameron-Lyons/heme/blob/main/heme/package.blood) | `heme` | `caps: []`, zero FFI, zero `unsafe` | Core pure-Blood tensor, graph, autodiff, neural network, training, and model I/O library |
| `heme.cuda` | [`cuda/`](https://github.com/Cameron-Lyons/heme/blob/main/cuda/package.blood) | `heme.cuda` | `caps: []`, explicit `ffi` (`bridge.c`) | Optional GPU/HAL runtime (ABI v4), graph lowering, linear `Session`, `GpuTrainer`, eager `GpuTape`, and distributed sessions |
| `demo` | [`examples/`](https://github.com/Cameron-Lyons/heme/blob/main/package.blood) | `demo.*` | `caps: [.Stdio, .Env, .Fs]` | Runnable demos (incl. out-of-core `streaming_io.blood`), CPU micro-benchmarks, and CPU–GPU parity harness |
| `heme.cli` | [`apps/heme/`](https://github.com/Cameron-Lyons/heme/blob/main/apps/heme/package.blood) | `heme.cli` | `caps: [.Stdio, .Fs, .Env]` + `heme.cuda` FFI | Subcommand CLI binary (`inspect`, `verify`, `convert`, `demo`, `info`) for checkpoints, interchange formats, and HAL probing |

Outside the Blood workspace packages sit:

- [`examples/starter/`](https://github.com/Cameron-Lyons/heme/tree/main/examples/starter) — Standalone copy-pasteable Blood project outside `workspace.blood` demonstrating how external projects depend on `github:Cameron-Lyons/heme@v0.2.0`.

- [`backends/`](https://github.com/Cameron-Lyons/heme/tree/main/backends) — All native C/C++/CUDA/Metal/ROCm/Vulkan ABI v4
  libraries (`HEME_ABI == 4`) and host C++ verification tests (`reference.cpp`,
  `abi_v4.cpp`, `vulkan_v4.cpp`, `ipc_process.cpp`, `gemm.cpp`, `kernels.cpp`). Keeping native
  backends out of `cuda/` keeps `blood pkg add ... --path cuda` lean and
  self-contained (it only needs `cuda/api.h`, `cuda/bridge.c`, and the
  `heme.cuda` Blood sources).
- [`scripts/`](https://github.com/Cameron-Lyons/heme/tree/main/scripts) — Build and verification helpers invoked by
  [`Makefile`](https://github.com/Cameron-Lyons/heme/blob/main/Makefile) and [CI](https://github.com/Cameron-Lyons/heme/blob/main/.github/workflows/ci.yml).
- [`docs/`](./index.md) — VitePress documentation site, guides, project docs, and compiler-generated API reference.

## Layered module flow

```text
  examples (`demo`) & CLI (`apps/heme`: inspect, verify, convert, demo, info)
         │
         ├──────────────────────────────────────────────────────┐
         ▼                                                      ▼
  heme (`namespace heme`)                                cuda (`namespace heme.cuda`)
  ├── error.blood                                        ├── api.h + bridge.c (C ABI v4)
  ├── tensor/        Dense, strided views, math,         ├── abi.blood + hal.blood
  │                  linalg, FFT, sparse, 11-dtype,      ├── plan.blood + lower.blood
  │                  NF4/GPTQ/AWQ/W8A8 quant, GEMM       ├── session.blood (typed I/O, custom ops,
  ├── graph/         Multi-dtype IR, ops, special_ops,   │                  control flow, Comm)
  │   │              VJP, JVP, subgraph control_flow,    ├── training/      AMP, EMA, multi-step,
  │   │              symbolic/bucketing, ragged/varlen,  │                  dynamic, GpuTrainer,
  │   │              auto_checkpoint, dynamic, inspect   │                  eager GpuTape/GpuSgd/Adam
  │   ├── runtime/   CPU plan, fusion, pooled train,     └── distributed/   ProcessGroup, DP, ZeRO-1/2,
  │   │              full parallel CPU ops                                  FSDP, TP/SP, Ring CP, EP,
  │   └── tape/      Eager Tape (VJP, JVP, HVP, ckpt,                       1F1B/Interleaved Pipeline
  │                  full NN/21 losses, eager opts)             │
  ├── nn/            Layers, norm, dropout, eager parity        │ dlopen("libheme_*.so" / ".dylib")
  │   ├── losses/    Core, metric/seg, CTC                      ▼
  │   ├── vision/    Conv 1d–3d (native 3d), TransConv,  backends/ (C ABI v4 implementations)
  │   │              Pool, spatial resampling            ├── common/  engine.hpp, math.hpp, pool.hpp
  │   ├── transformer/ Embed/Attn/KV/Paged+Serving/      ├── cuda/    156 kernels, cuBLASLt FP8,
  │   │              Block/LoRA/QLoRA/sparse MoE         │            WMMA FlashAttn, NCCL, fusion/
  │   ├── rnn/       RNN, GRU, LSTM                      ├── metal/   Apple Metal + MPS (63 kernels)
  │   ├── text/      Tokenizers, HF/SP/GGUF loaders,     ├── rocm/    AMD HIP + rocBLAS + HIP Graphs
  │   │              decoding, regex/JSON constrained    │            + cached RCCL
  │   ├── models/    ResNet, ViT, GPT-2/Llama, SSM,      ├── vulkan/  Vulkan 1.1+ (11 SPIR-V shaders,
  │   │              Diffusion, CLIP, modern layers      │            64-bit, fusion, replay cache)
  │   └── distributions/ Stochastic ops & dists + KL     └── tests/   reference, abi_v4, vulkan_v4,
  ├── train/         Schedulers, StateDict, checkpoints               gemm, C++20 kernels
  │   ├── optimizer/ Core, minimize, L-BFGS, EMA, SWA,
  │   │              AMP, RLHF (DPO/GRPO/PPO), codecs
  │   ├── data/      Datasets, seq, ByteRangeSource
  │   │              stream, Parquet, Arrow, decoders,
  │   │              samplers, transforms, async loader
  │   ├── metrics/   Class, NLP/vision, running
  │   └── trainer/   Callbacks, loggers, TensorBoard &
  │                  Chrome trace exporters, Trainer
  └── io/            Format-isolated codecs
      ├── safetensors/ Codec + out-of-core header/index
      ├── gguf/      Types, legacy/K/IQ, file, index
      └── onnx/      Proto, export, import, quant_ops
```

## Submodule conventions

- **One namespace per package**: All Blood files under `heme/` share
  `namespace heme`; all files under `cuda/` share `namespace heme.cuda`.
  Internal folders organize code by domain without changing caller paths.
- **No `*_extra` grab-bags**: Every subsystem groups related functionality by
  concern (e.g., all normalization layers in [`heme/nn/norm.blood`](https://github.com/Cameron-Lyons/heme/blob/main/heme/nn/norm.blood),
  all dropout layers in [`heme/nn/dropout.blood`](https://github.com/Cameron-Lyons/heme/blob/main/heme/nn/dropout.blood), all
  quantization code in [`heme/tensor/quant.blood`](https://github.com/Cameron-Lyons/heme/blob/main/heme/tensor/quant.blood),
  all serving/KV-paging code in [`heme/nn/transformer/serving.blood`](https://github.com/Cameron-Lyons/heme/blob/main/heme/nn/transformer/serving.blood),
  and each interchange format under its own `heme/io/<format>/` folder).
- **Colocated tests**: Unit tests live beside their source modules as
  `*_tests.blood`. Cross-subsystem randomized tests live in
  [`heme/property_tests.blood`](https://github.com/Cameron-Lyons/heme/blob/main/heme/property_tests.blood), and cross-format
  I/O tests live in [`heme/io/interchange_tests.blood`](https://github.com/Cameron-Lyons/heme/blob/main/heme/io/interchange_tests.blood).
- **Single ABI source of truth**: [`cuda/api.h`](https://github.com/Cameron-Lyons/heme/blob/main/cuda/api.h) defines
  `HEME_ABI == 4` and `HemeSpec`. [`scripts/hygiene.py`](https://github.com/Cameron-Lyons/heme/blob/main/scripts/hygiene.py)
  enforces exact constant, struct-field, and FFI-symbol parity across
  `cuda/api.h`, [`cuda/abi.blood`](https://github.com/Cameron-Lyons/heme/blob/main/cuda/abi.blood),
  [`cuda/bridge.c`](https://github.com/Cameron-Lyons/heme/blob/main/cuda/bridge.c), and
  [`cuda/package.blood`](https://github.com/Cameron-Lyons/heme/blob/main/cuda/package.blood).

## Where to add new functionality

| Task | Primary files to update |
| --- | --- |
| Add a dense tensor, view, dtype, or quant op | `heme/tensor/` (`elementwise.blood`, `reduce.blood`, `structural.blood`, `index.blood`, `sort.blood`, `view.blood`, `dtype.blood`, `typed_compute.blood`, or `quant.blood`) + matching `*_tests.blood` |
| Add a differentiable `Graph` op | `heme/graph/graph.blood` (`Op`), `heme/graph/ops.blood` or `heme/graph/special_ops.blood`, `heme/graph/autodiff.blood`, `heme/graph/jvp.blood`, `heme/graph/runtime/` (`plan.blood`, `cpu.blood`, `parallel.blood`), plus `heme/graph/gradcheck_tests.blood` |
| Add subgraph control flow, symbolic/ragged, or eager `Tape` op | `heme/graph/control_flow.blood`, `heme/graph/symbolic.blood`, `heme/graph/ragged.blood`, `heme/graph/auto_checkpoint.blood`, or `heme/graph/tape/` (`tape.blood`, `backward.blood`, `jvp.blood`, `checkpoint.blood`, `nn_ops.blood`, `losses.blood`, `optimizers.blood`) |
| Extend the GPU ABI v4 | `cuda/api.h`, `cuda/abi.blood`, `cuda/bridge.c`, `cuda/package.blood`, `cuda/lower.blood`, `cuda/session.blood`, `backends/common/` (`math.hpp`, `engine.hpp`, `pool.hpp`), `backends/tests/` (`reference.cpp`, `abi_v4.cpp`, `vulkan_v4.cpp`), and each target under `backends/{cuda,metal,rocm,vulkan}/` |
| Add a neural network layer, serving primitive, tokenizer, or model | `heme/nn/` (`norm.blood`, `dropout.blood`, `vision/`, `transformer/`, `rnn/`, `text/`, `models/`, or `losses/`), register in `Layer` (`heme/nn/layers.blood`), and add eager/tape parity in `heme/nn/eager.blood` and `heme/graph/tape/` if applicable |
| Add an optimizer, RLHF trainer, data decoder, exporter, or loop feature | `heme/train/optimizer/` (`core.blood`, `rlhf.blood`, `swa.blood`, `state_codec.blood`), `heme/train/scheduler.blood`, `heme/train/data/` (`stream.blood`, `parquet.blood`, `arrow.blood`, `decoders.blood`, `async_loader.blood`), `heme/train/metrics/`, or `heme/train/trainer/` (`trainer.blood`, `callbacks.blood`, `exporters.blood`) |
| Add GPU training or distributed parallelism | `cuda/training/` (`gpu_trainer.blood`, `gpu_tape.blood`, `amp.blood`, `ema.blood`, `multistep.blood`, `dynamic.blood`) or `cuda/distributed/` (`process_group.blood`, `data_parallel.blood`, `zero1.blood`, `zero2.blood`, `fsdp.blood`, `tensor_parallel.blood`, `context_parallel.blood`, `expert_parallel.blood`, `pipeline.blood`) |
| Extend model interchange or streaming | `heme/io/safetensors/`, `heme/io/gguf/`, or `heme/io/onnx/` (`export.blood`, `export_ops.blood`, `import.blood`, `import_layers.blood`, `import_ops.blood`, `quant_ops.blood`) |
| Add a new native HAL backend | Implement ABI v4 `heme_backend_v1` in `backends/<name>/` reusing `backends/common/engine.hpp`, add a target in `Makefile`, and verify against `backends/tests/abi_v4.cpp` and `examples/parity.blood` |
