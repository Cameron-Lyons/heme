---
layout: home
title: Heme
titleTemplate: Tensors, autodiff & neural networks in Blood

hero:
  name: Heme
  text: Tensors, autodiff & neural networks in Blood
  image:
    light: /logo.svg
    dark: /logo-dark.svg
    alt: Heme
  tagline: Pure-Blood CPU tensor and graph engine with zero-allocation replay, define-by-run Tape autograd, and a pluggable ABI v4 GPU HAL for CUDA, Metal, ROCm, and Vulkan.
  actions:
    - theme: brand
      text: Get started
      link: /guide
    - theme: alt
      text: API reference
      link: /api/
    - theme: alt
      text: GPU & HAL
      link: /cuda
    - theme: alt
      text: GitHub
      link: https://github.com/Cameron-Lyons/heme

features:
  - title: Pure-Blood CPU core, zero allocs on replay
    details: "The core heme package declares caps: [] with zero FFI and zero unsafe. SIMD matrix kernels and pre-planned buffers run all nine CPU benchmarks with 0 heap allocations and 0 buffer copies."
    link: /performance
    linkText: CPU benchmarks
  - title: Static Graph IR & eager Tape autograd
    details: "Record fixed-shape computation graphs once for VJP/JVP differentiation, activation checkpointing, and fused replay—or use define-by-run Tape / GpuTape for dynamic models."
    link: /guide
    linkText: Explore the API guide
  - title: Pluggable ABI v4 GPU HAL
    details: "Run the exact same Blood Graph on NVIDIA CUDA (156 zero-spill kernels verified on T4, L4 & A100), Apple Metal + MPS, AMD ROCm, or Vulkan 1.1+ through a single versioned C ABI."
    link: /cuda
    linkText: GPU & HAL execution
  - title: Real-world model interchange & CLI
    details: "Pure-Blood SafeTensors v1 (out-of-core streaming & sharded indexes), GGUF v3 (all 22 GGML formats), ONNX opset 18 export/import, plus the heme CLI for inspecting and verifying weights."
    link: /api/io
    linkText: Browse I/O API
---

> [!WARNING]
> Heme is pre-1.0 (`v0.2.0`) and pinned to **Blood 0.0.30**. APIs may change before `1.0.0`, and hardware verification varies across backends. Read [Limits](project/limits.md) and the [Roadmap](project/roadmap.md) before depending on it in production.

## Try it in 5 minutes

Install **Blood 0.0.30** and Clang 16 or later. On ARM64 Linux and macOS, use Clang 18 or Apple Clang 17 or later. The CPU package needs no Python, GPU, or external BLAS library.

```sh
git clone https://github.com/Cameron-Lyons/heme.git
cd heme
blood pkg fetch
blood test --release
blood run
```

`blood run` executes the [XOR example](https://github.com/Cameron-Lyons/heme/blob/main/examples/xor.blood), training a two-layer classifier from a fixed seed with zero heap allocations inside the warmed loop:

```text
step 0    loss 0.71928614
step 50    loss 0.0045820987
step 100    loss 0.0010848565
step 150    loss 0.0006637146
step 200  loss 0.000454086
predicted [0, 1, 1, 0]
```

To add Heme to your own Blood project, pin the core package from `v0.2.0` (or copy the standalone starter in [`examples/starter/`](https://github.com/Cameron-Lyons/heme/tree/main/examples/starter)):

```sh
blood pkg add github:Cameron-Lyons/heme@v0.2.0 --path heme
```

## Blood (Heme) vs PyTorch

Train the same two-layer XOR classifier with Adam. In Heme, `minimize` records the backward pass, optimizer updates, and atomic finiteness checks into the `Graph` once; every subsequent `train_step()` replays in place with zero heap allocations and no Python interpreter overhead.

::: code-group

```blood [Blood (Heme)]
let g = heme.Graph.new()
let x = g.data(heme.Tensor.new([4, 2], [
    0.0, 0.0,  0.0, 1.0,  1.0, 0.0,  1.0, 1.0,
])?)
let y = g.data(heme.Tensor.one_hot([0, 1, 1, 0], 2)?)
let rng = std.rand.seeded(7)

let hidden = heme.Linear.new(mut g, 2, 8, mut rng)?
let output = heme.Linear.new(mut g, 8, 2, mut rng)?
let model = heme.Sequential { layers: [.Linear(hidden), .Tanh, .Linear(output)] }

let logits = model.forward(mut g, x)?
let loss = g.cross_entropy(logits, y)?
g.minimize(loss, .Adam { lr: 0.05 })?

for _ in 0..200 { let _ = g.train_step()? }
g.forward_to(logits)?
assert g.read(logits)?.argmax()? == [0, 1, 1, 0]
```

```python [Python (PyTorch)]
import torch
import torch.nn as nn

torch.manual_seed(7)
x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = torch.tensor([0, 1, 1, 0])

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.Tanh(),
    nn.Linear(8, 2),
)
opt = torch.optim.Adam(model.parameters(), lr=0.05)

for _ in range(200):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    assert model(x).argmax(dim=-1).tolist() == [0, 1, 1, 0]
```

:::

Prefer define-by-run autograd? Heme also ships eager `Tape` on CPU and `GpuTape` on GPU with full NN, loss, and optimizer parity. See [Differentiation in the API guide](guide.md#differentiation).

## Architecture at a glance

```mermaid
flowchart LR
    subgraph pure["Pure Blood (caps: [], zero FFI, zero unsafe)"]
        T["heme/tensor<br/>Dense f32 · Views · 11 DTypes<br/>Linalg · FFT · Sparse · Quant"]
        G["heme/graph<br/>Static IR · VJP/JVP · Fusion<br/>Pooled/Parallel CPU · Tape"]
        N["heme/nn & train<br/>Vision · Transformers · LLMs<br/>Optimizers · Data · Metrics"]
        IO["heme/io<br/>SafeTensors · GGUF v3 · ONNX 18"]
    end

    subgraph hal["Optional GPU HAL (heme.cuda, allow_ffi: true)"]
        S["cuda/ (ABI v4)<br/>Session · GpuTape · GpuTrainer<br/>DP · ZeRO/FSDP · TP · CP · PP"]
        B["backends/ (libheme_*.so/.dylib)<br/>CUDA (156 kernels) · Metal (63)<br/>ROCm · Vulkan (11 SPIR-V) · Ref"]
    end

    T --> G --> N --> IO
    G -. "lower to HemeSpec" .-> S
    S <-->|"C ABI v4 (HEME_ABI == 4)"| B
```

## Where to go next

- **[API guide](guide.md)** — Tensors, differentiation (`Graph` & `Tape`), layers, losses, training, streaming data, and checkpoints.
- **[GPU & HAL execution](cuda.md)** — CUDA, Apple Metal + MPS, AMD ROCm, Vulkan 1.1+, `GpuTape`, and distributed sessions.
- **[CPU performance](performance.md)** — Pinned-core CPU timings, zero-allocation budget guarantees, and reproduction scripts.
- **[Architecture](architecture.md)** — Workspace packages, trust boundaries, module map, and where to add new functionality.
- **[Limits](project/limits.md)**, **[Testing](project/testing.md)**, **[Roadmap](project/roadmap.md)**, and **[Website](project/website.md)** — Stability tiers, security boundaries, verification layers, and how these docs are generated.
