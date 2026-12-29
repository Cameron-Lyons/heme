# Repository Architecture

This guide explains how Heme is structured across Blood workspace packages,
internal modules, native GPU backends, scripts, and tests, and where to put new
code.

## Workspace packages and trust boundaries

[`workspace.blood`](../workspace.blood) defines three Blood packages with strict
capability and FFI boundaries:

| Package | Path | Namespace | Capabilities / FFI | Role |
| --- | --- | --- | --- | --- |
| `heme` | [`heme/`](../heme/package.blood) | `heme` | `caps: []`, zero FFI, zero `unsafe` | Core pure-Blood tensor, graph, autodiff, neural network, training, and model I/O library |
| `heme.cuda` | [`cuda/`](../cuda/package.blood) | `heme.cuda` | `caps: []`, explicit `ffi` (`bridge.c`) | Optional GPU/HAL runtime, graph lowering, linear `Session`, GPU training wrappers, and distributed sessions |
| `demo` | [`examples/`](../package.blood) | `demo.*` | `caps: [.Stdio, .Env, .Fs]` | Runnable demos, CPU micro-benchmarks, and CPU–GPU parity harness |

Outside the Blood workspace packages sit:

- [`backends/`](../backends/) — All native C/C++/CUDA/Metal/ROCm/Vulkan ABI v3
  libraries and host C++ verification tests. Keeping native backends out of
  `cuda/` keeps `blood pkg add ... --path cuda` lean and self-contained (it only
  needs `cuda/api.h`, `cuda/bridge.c`, and the `heme.cuda` Blood sources).
- [`scripts/`](../scripts/) — Python build and verification helpers invoked by
  [`Makefile`](../Makefile) and [CI](../.github/workflows/ci.yml).
- [`docs/`](../docs/) — User, GPU/HAL, performance, and architecture guides.

## Layered module flow

```text
  examples (`demo`)
         │
         ├──────────────────────────────────────────┐
         ▼                                          ▼
  heme (`namespace heme`)                    cuda (`namespace heme.cuda`)
  ├── error.blood                            ├── api.h + bridge.c (C ABI v3)
  ├── tensor/        Dense, views, math,     ├── abi.blood + hal.blood
  │                  linalg, FFT, sparse,    ├── plan.blood + lower.blood
  │                  dtype, quant, GEMM      ├── session.blood
  ├── graph/         IR, ops, VJP, JVP,      ├── training/    (AMP, EMA, multi-step, dynamic)
  │   ├── runtime/   CPU plan, fusion, pool  └── distributed/ (DP, ZeRO-1, GPipe)
  │   └── tape/      Eager Tape autograd            │
  ├── nn/            Layers, norm, dropout,         │ dlopen("libheme_*.so" / ".dylib")
  │   ├── losses/    Core, metric/seg, CTC          ▼
  │   ├── vision/    Conv/TransConv/Pool     backends/ (C ABI v3 implementations)
  │   ├── transformer/ Embed/Attn/KV/Block   ├── common/  engine.hpp, math.hpp, pool.hpp
  │   ├── rnn/       RNN, GRU, LSTM          ├── cuda/    CUDA + cuBLAS/Lt + fusion + kernels
  │   ├── text/      Tokenizers, decoding    ├── metal/   Apple Metal + MPS
  │   ├── models/    ResNet, ViT, GPT-2/Llama├── rocm/    AMD HIP + rocBLAS
  │   └── distributions/ Stochastic & dists  ├── vulkan/  Vulkan 1.1 + GLSL/SPIR-V
  ├── train/         Schedulers, StateDict,  └── tests/   Reference backend, GEMM, C++20 kernels
  │   ├── optimizer/ Core, minimize, L-BFGS,
  │   │              EMA, AMP, state codecs
  │   ├── data/      Datasets, seq, stream,
  │   │              samplers, transforms
  │   ├── metrics/   Class, NLP/vision, running
  │   └── trainer/   Callbacks, loggers, loop
  └── io/            Format-isolated codecs
      ├── safetensors/ Codec + lazy/sharded
      ├── gguf/      Types, legacy/K/IQ, file, index
      └── onnx/      Proto, export, import
```

## Submodule conventions

- **One namespace per package**: All Blood files under `heme/` share
  `namespace heme`; all files under `cuda/` share `namespace heme.cuda`.
  Internal folders organize code by domain without changing caller paths.
- **No `*_extra` grab-bags**: Every subsystem groups related functionality by
  concern (e.g., all normalization layers in [`heme/nn/norm.blood`](../heme/nn/norm.blood),
  all dropout layers in [`heme/nn/dropout.blood`](../heme/nn/dropout.blood), all
  quantization code in [`heme/tensor/quant.blood`](../heme/tensor/quant.blood),
  and each interchange format under its own `heme/io/<format>/` folder).
- **Colocated tests**: Unit tests live beside their source modules as
  `*_tests.blood`. Cross-subsystem randomized tests live in
  [`heme/property_tests.blood`](../heme/property_tests.blood), and cross-format
  I/O tests live in [`heme/io/interchange_tests.blood`](../heme/io/interchange_tests.blood).
- **Single ABI source of truth**: [`cuda/api.h`](../cuda/api.h) defines
  `HEME_ABI == 3` and `HemeSpec`. [`scripts/hygiene.py`](../scripts/hygiene.py)
  enforces exact constant, struct-field, and FFI-symbol parity across
  `cuda/api.h`, [`cuda/abi.blood`](../cuda/abi.blood),
  [`cuda/bridge.c`](../cuda/bridge.c), and
  [`cuda/package.blood`](../cuda/package.blood).

## Where to add new functionality

| Task | Primary files to update |
| --- | --- |
| Add a dense tensor op | `heme/tensor/` (`elementwise.blood`, `reduce.blood`, `structural.blood`, `index.blood`, or `sort.blood`) + matching `*_tests.blood` |
| Add a differentiable `Graph` op | `heme/graph/graph.blood` (`Op`), `heme/graph/ops.blood`, `heme/graph/autodiff.blood`, `heme/graph/jvp.blood`, `heme/graph/runtime/` (`plan.blood`, `cpu.blood`), plus `heme/graph/gradcheck_tests.blood` |
| Extend the GPU ABI v3 | `cuda/api.h`, `cuda/abi.blood`, `cuda/lower.blood`, `backends/common/` (`math.hpp`, `engine.hpp`), `backends/tests/reference.cpp`, and each target under `backends/{cuda,metal,rocm,vulkan}/` |
| Add a neural network layer | `heme/nn/` (`norm.blood`, `dropout.blood`, `vision/`, `transformer/`, `rnn/`, or `losses/`), register in `Layer` (`heme/nn/layers.blood`), and add eager parity in `heme/nn/eager.blood` if applicable |
| Add an optimizer or training utility | `heme/train/optimizer/`, `heme/train/scheduler.blood`, `heme/train/data/`, `heme/train/metrics/`, or `heme/train/trainer/` |
| Extend model interchange | `heme/io/safetensors/`, `heme/io/gguf/`, or `heme/io/onnx/` |
| Add a new native HAL backend | Implement `heme_backend_v1` in `backends/<name>/` reusing `backends/common/engine.hpp`, add a target in `Makefile`, and verify against `examples/parity.blood` |
