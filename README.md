# Heme

[![BloodPkg](https://bloodpkg.org/badge/cameron-lyons/heme.svg)](https://bloodpkg.org/pkg/cameron-lyons/heme/)

Heme is an MIT-licensed tensor and neural network library for
[Blood](https://github.com/anomalyco/blood). Use eager tensors (and define-by-run
`Tape` autograd) for interactive calculations, or record a `Graph` once and reuse
it for inference, reverse- and forward-mode differentiation, training, and model
export. The same graph runs on single- or multi-threaded CPU or through Heme's
pluggable GPU HAL — NVIDIA CUDA
([verified on Tesla T4, L4 and A100 GPUs](#cuda-verification-and-benchmarks)),
Apple Metal + MPS, AMD ROCm (HIP + rocBLAS), and Vulkan 1.1 compute.

## Try it

Install Blood **0.0.26** and Clang 16 or later. The CPU implementation is
pure Blood with SIMD matrix kernels. It needs no Python, GPU or external
BLAS library.

```sh
git clone https://github.com/Cameron-Lyons/heme.git
cd heme
blood pkg fetch
blood test
blood run
```

The [XOR example](examples/xor.blood) trains a two-layer classifier from a
fixed seed. A CPU run gives the following output.

```text
step 0    loss 0.71928614
step 50    loss 0.0045820987
step 100    loss 0.0010848565
step 150    loss 0.0006637146
step 200  loss 0.000454086
predicted [0, 1, 1, 0]
```

| Example | Run from this checkout |
| --- | --- |
| [Train XOR with Adam](examples/xor.blood) | `blood run` |
| [Learn stripe orientation from noisy mini-batches](examples/stripes.blood) | `blood run demo.stripes.main` |
| [Save and resume a SafeTensors checkpoint](examples/checkpoint.blood) | `blood run demo.checkpoint.main` |
| [Train XOR on an NVIDIA GPU](examples/cuda.blood) | `make cuda && blood run demo.cuda.main` |

## Add Heme to a project

In a Blood project, add the CPU library from its workspace directory.

```sh
blood pkg add github:Cameron-Lyons/heme@v0.1.1 --path heme
```

This complete program differentiates the sum of squares. Replacing the input
and running the graph again evaluates the same derivative at a new point.

```blood
namespace example

pub fn main() fails { heme.Error } {
    let g = heme.Graph.new()
    let x = g.input(heme.Tensor.new([3], [1.0, -2.0, 3.0])?)
    let squares = g.square(x)?
    let loss = g.sum(squares)?
    let dx = g.backward(loss)?.get(x)?

    g.forward()?
    assert g.read(loss)?.item()? == 14.0
    assert g.read(dx)?.data().eq([2.0, -4.0, 6.0])

    g.assign(x, heme.Tensor.ones([3])?)?
    g.forward()?
    assert g.read(dx)?.data().eq([2.0, 2.0, 2.0])
}
```

## Train a model

```blood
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

Call `minimize` once. Each step evaluates the recorded gradient and optimizer
operations, checks the proposed updates for finite values and returns the
pre-update loss. `forward_to` stops at the requested output so inference can
skip the training operations.

## What is included

| Area | Capabilities |
| --- | --- |
| [Tensors, math & dtypes](docs/guide.md#tensors) | Dense `f32`, zero-copy `TensorView`, `IndexTensor`, `MaybeEmptyTensor`, 9-dtype `TypedTensor` with native typed compute, quantized GEMM (`W8A8`, `W4A16`, `Q4_0`/`Q8_0`, `QuantizedLinear`, QAT `fake_quantize_ste`), `linalg` (`svd`, `qr`, `cholesky`, `eigh`, `lu`, `solve`, `triangular_solve`, `inv`, `pinv`, `det`/`slogdet`, norms, `diag`/`trace`/`outer`/`kron`), `ComplexTensor` (`C64`/`C128`) + FFT/RFFT/STFT/ISTFT, `CooTensor`/`CsrTensor`/`CscTensor`/`Structured24Tensor` sparse matrices, `einsum`/`tensordot`, extended sorting/scan/mask/trig/logic/bitwise ops, and full eager NN parity |
| [Differentiation & distributions](docs/guide.md#differentiation) | Static reverse-mode (`backward`/`vjp`), forward-mode (`jvp`/`jvp_one`), higher derivatives, `detach`, parameter freezing, persistent `.State` buffers (`Graph.buffer`), activation checkpointing (`checkpoint_segment`, auto-wired into training), define-by-run eager autograd (`Tape`/`Var`/`no_grad`/`EagerSgd`/`EagerAdam`), in-graph stochastic ops (`rand_normal`, `bernoulli`, `gumbel`, `gumbel_softmax` STE, `categorical_sample`), and `NormalDist`/`BernoulliDist`/`CategoricalDist`/`UniformDist`/`DirichletDist` + analytical KL divergences |
| [Networks, LLM & vision](docs/guide.md#layers-and-losses) | `Linear`, `Sequential` & full `Layer` enum with auto-naming/inspection (`.named_new`, `.register_names`, `.parameters()`, `.buffers()`), `LayerNorm`/`RMSNorm`/`BatchNorm1d`/`2d`/`3d`/`GroupNorm`/`InstanceNorm`, `Dropout`/`Dropout2d`/`DropPath`, `Conv1d`/`2d`/`3d` & `ConvTranspose1d`/`2d`/`3d`, 1D/2D/3D pools, `AdaptiveAvgPool2d`/`AdaptiveMaxPool2d`, `Upsample2d`, `PixelShuffle`/`PixelUnshuffle`, differentiable `grid_sample`, NCHW helpers, `Embedding`, ALiBi & RoPE (`Linear`/`Ntk`/`Yarn`), `SwiGLU`, `MultiHeadAttention` (`attn_dropout`, `KvCache`, fixed-shape `StaticKvCache`), `TransformerBlock` (`NormPosition.{Pre, Post}`), `TransformerDecoderBlock`, `LoraLinear`/`QloraLinear`/`MoeLayer`, bidirectional/dropout/`batch_first`/masked `RNN`/`GRU`/`LSTM`, `BpeTokenizer`/`WordPieceTokenizer`/`UnigramTokenizer`, decoding (`SamplingConfig`, `beam_search`, `speculative_verify`), reference models (`ResNet`, `VisionTransformer`, `Gpt2Model`, `LlamaModel`), 10 activations, and 21 losses (including CTC, InfoNCE, triplet, focal, dice/IoU, Gaussian/Poisson NLL, weighted CE) |
| [Training, data & metrics](docs/guide.md#training) | `Sgd` (Nesterov), `Adam`/`AdamW` (AMSGrad), `Rmsprop`, `Adagrad`, `Lion`, `Muon`, `Lbfgs`, mutable LR (`lr >= 0.0`), `LrSchedule`/`ExtendedLrSchedule` (`OneCycle`, `CosineWarmRestarts`, `PolynomialDecay`, `Wsd`, `MultiStep`)/`SequentialLrSchedule`/`ReduceOnPlateau` (`PlateauState`), `GradClip`, `ParamGroup`, gradient accumulation, `MultiOptimizerStep`, `Ema`, `AmpTrainer`/`GradScaler` (all with CRC32 state serialization), `Trainer` (`EarlyStopping`, `BestCheckpointTracker`, `JsonlLogBuffer`/`CsvLogBuffer`), `IndexedDataset`/`SequenceDataset`/`ChunkedStreamDataset`, `PrefetchDataLoader` (`LoaderCursor`), `WeightedRandomSampler`/`DistributedSampler`, `DataTransform`/`SequenceTransform`, and classification/regression/NLP/vision metrics + streaming `Running*` accumulators |
| [Runtime & inspection](docs/guide.md#runtime-and-inspection) | `DynamicGraph` & `DynamicTrainer` shape LRU caches, traceable `cond`/`while_loop`/`scan`, lifetime CPU buffer pooling (`plan_memory`, `forward_pooled`), multi-threaded `forward_parallel`/`train_step_parallel`/`DataParallelCpu`, `Graph.summary()`, `Graph.to_dot()`, and `Graph.profile()` |
| [Checkpoints & I/O](docs/guide.md#checkpoints-and-interchange) | CRC32 Heme checkpoints & `weights()` preserving persistent `.State` buffers, scoped `StateDict`, SafeTensors v1 + lazy/sharded `SafeTensorsHeader`/`SafeTensorsIndex`, GGUF v3 (all 22 GGML formats including `Q4_1`/`Q5_0`/`Q5_1`, `Q2_K`–`Q6_K`, `IQ2_XXS`–`IQ4_XS`) + `GgufIndex`, and pure-Blood ONNX opset 18 export/import (CNNs, pooling, norms, Resize, Dropout, RNN/GRU/LSTM, Einsum, Attention + `import_onnx_with_shapes`) |
| [GPU & HAL backends](docs/cuda.md) | ABI v3 (`HEME_ABI == 3`) device-resident `Session` (`memory_stats`, `profile`, `set_hyperparam`, `set_buffer`), CUDA (`PedanticF32`/`Tf32`/`Fp16`/`Bf16` cuBLAS/cuBLASLt, `Dh=128` + backward + GQA FlashAttention, Implicit GEMM Conv2d, RMSNorm/Lion/RMSprop/Adagrad/AMSGrad/GELU-SiLU fusions, pinned transfers), `GpuAmpTrainer`/`GpuEma`/`GpuMultiStep`/`DynamicSession`, `DistributedSession` (`GradAllReduce`, `ModelAverage`, parallel `Tasks`, optional NCCL), `Zero1DistributedSession`, `PipelineSession`, pluggable `HalRegistry`, Apple Metal + MPS, AMD ROCm (HIP + rocBLAS), and Vulkan 1.1 compute |

Graphs have fixed shapes with positive axis lengths (with `DynamicGraph` /
`DynamicTrainer` / `DynamicSession` for variable shapes, `Tape` for eager
autograd, and `MaybeEmptyTensor` for zero-length interchange). The CPU allocates
results on first use and reuses them across steps, or packs live intervals via
`forward_pooled`. Native GPU backends support up to 16 axes and share device
storage across reshapes.

Run `make bench` to time nine CPU workloads on your machine. See the
[architecture map](docs/architecture.md), [API guide](docs/guide.md),
[GPU & HAL guide](docs/cuda.md), and [CPU benchmark methodology](docs/performance.md).

## Repository layout

```text
heme/                        Core pure-Blood library (`heme` package, `caps: []`)
├── error.blood              Unified recoverable error taxonomy
├── property_tests.blood     Randomized cross-subsystem property tests
├── tensor/                  Dense f32 & MaybeEmptyTensor, TensorView, layout, elementwise, reduce, structural, index, sort, window, matmul, SIMD GEMM, einsum, linalg, fft, sparse, dtype, typed_compute, quant
├── graph/                   Static Graph IR, ops, autodiff (VJP), JVP, control_flow, dynamic shapes, inspect
│   ├── runtime/             CPU schedule planner, fusion matcher & fused kernels, CPU executor, buffer pooling/checkpointing, parallel CPU
│   └── tape/                Define-by-run eager autograd (`Tape`/`Var`, backward VJP, `EagerSgd`/`EagerAdam`)
├── nn/                      Init, activations, Linear/Layer/Sequential, norm, dropout, eager parity
│   ├── losses/              Core losses, metric/segmentation/NLL losses, and CTC loss
│   ├── vision/              Conv 1d–3d, ConvTranspose 1d–3d, Pool 1d–3d/adaptive, spatial resampling & NCHW helpers
│   ├── transformer/         Embeddings/RoPE/ALiBi, attention/SDPA, KvCache/StaticKvCache, TransformerBlock/Decoder, LoRA/QLoRA/MoE
│   ├── rnn/                 Shared options and RNN / GRU / LSTM cells & sequence modules
│   ├── text/                BPE, WordPiece, Unigram tokenizers and decoding (sampling, beam, speculative)
│   ├── models/              Reference architectures (ResNet, VisionTransformer, GPT-2, Llama)
│   └── distributions/       Special functions/stochastic ops and differentiable probability distributions + KL
├── train/                   LR schedulers, StateDict, CRC32 checkpoints
│   ├── optimizer/           Core optimizers & minimize/MultiOptimizerStep, L-BFGS, EMA, AMP/GradScaler, CRC32 state codecs
│   ├── data/                Datasets/loaders, sequences/collation, chunked streaming, samplers, transforms/prefetch
│   ├── metrics/             Classification/regression, NLP/vision metrics, and streaming Running* accumulators
│   └── trainer/             Callbacks (EarlyStopping/BestCheckpointTracker), JSONL/CSV loggers, and Trainer loop
└── io/                      Model interchange codecs grouped by format
    ├── safetensors/         SafeTensors v1 codec + lazy SafeTensorsHeader and sharded SafeTensorsIndex
    ├── gguf/                GGUF v3 container, all 22 GGML quant codecs (legacy/K/IQ), and lazy GgufIndex
    └── onnx/                Pure-Blood Protobuf codec and ONNX opset 18 export & import

cuda/                        Optional GPU & pluggable HAL package (`heme.cuda`)
├── api.h                    Canonical versioned C ABI v3 contract (`HEME_ABI == 3`)
├── bridge.c                 Thin C11 dlopen/dlsym ABI v3 loader
├── abi.blood                Blood mirror of `api.h` and `extern service Native`
├── hal.blood                Pluggable HAL device discovery & `HalRegistry`
├── plan.blood               Physical device slot assignment and reshape aliasing
├── lower.blood              Graph-to-HemeSpec schedule lowering
├── session.blood            Linear GPU `Session` lifecycle, telemetry, and host transfers
├── training/                `GpuAmpTrainer`, `GpuEma`, `GpuMultiStep`, and `DynamicSession`
└── distributed/             Shared collectives, `DistributedSession`, `Zero1DistributedSession`, and `PipelineSession`

backends/                    Native ABI v3 implementations & host C++ tests
├── common/                  Shared C++17 schedule engine, math helpers, and lifetime buffer pool (`engine.hpp`, `math.hpp`, `pool.hpp`)
├── cuda/                    NVIDIA CUDA runtime, cuBLAS/cuBLASLt, DAG/Graph cache, optional NCCL, `fusion/`, and `kernels/`
├── metal/                   Apple Metal + MPS backend (`backend.mm`, `kernels.metal`)
├── rocm/                    AMD ROCm HIP + rocBLAS (+ optional RCCL) backend (`backend.hip`)
├── vulkan/                  Vulkan 1.1 compute backend (`backend.cpp`, `vk_abi.h`, `shaders/`)
└── tests/                   Host-side reference backend (`reference.cpp`), cuBLAS layout (`gemm.cpp`), and C++20 `kernels.cpp`

examples/                    Runnable demos, CPU benchmarks, and CPU–GPU parity harness (`demo` package)
scripts/                     Hygiene, ABI parity, shader/MSL build helpers, lint, budget, and CUDA `ptxas` checks
docs/                        Architecture map, API guide, GPU/HAL guide, and CPU benchmark methodology
```

## Verification

Run `make verify` for strict lint checks, release tests, CPU examples, and
host-side native checks. A C++20 compiler and POSIX threads are needed for the
host kernel test.

| Command | Coverage |
| --- | --- |
| `make check-hygiene` | Toolchain pin, C/Blood ABI parity, Blood style, docs links, and CI workflow checks |
| `make check-lint` | Zero Blood lint errors, warnings, and advice findings under [`blood-lint.json`](blood-lint.json) (`"lexicon": true`) |
| `blood test --release` | Tensor math, linalg/FFT/sparse, finite differences, autograd, models, I/O, training, and GPU reference tests |
| `blood test heme/property_tests.blood --release --seeds 1024` | Randomized products, broadcasts, permutations, and sliding windows |
| `make check-budgets` | Zero heap allocations and zero buffer copies across all nine CPU benchmarks |
| `make test-native` | Native ABI v3 reference parity and host checks of cuBLAS arguments |
| `make test-kernels` | CUDA kernel bodies with synchronized C++20 host threads |
| `make test-sanitizers` | Blood VM, guard, ASan, UBSan, TSan, and native C/C++ sanitizer lanes |
| `make check-cuda` | Multi-architecture (`sm_75`–`sm_120`) `-Werror` and zero-spill `ptxas` checks across all 112 CUDA kernels |
| `make test-cuda` | Native comparisons on a real NVIDIA device, with a nonzero exit if unavailable |
| `make test-metal` / `test-rocm` / `test-vulkan` | Build and run CPU–GPU parity on Apple Metal + MPS, AMD ROCm, or Vulkan 1.1 compute |

### CUDA verification and benchmarks

On December 28, 2026, Heme passed all 54 CPU tests, the
[CPU–GPU comparisons](examples/parity.blood), 258 double-precision reduction and
log-softmax shape checks, transpose/broadcast/graph-capture semantics checks and
the [CUDA XOR example](examples/cuda.blood) (`loss 0.7192862 → 0.00045408073`,
`predicted [0, 1, 1, 0]`) on three NVIDIA GPU architectures in Google Colab with
Blood 0.0.25, CUDA 13.0 (`nvcc 13.0.88`) and NVIDIA driver `580.82.07`:

- **NVIDIA Tesla T4** (`sm_75`, 15 GB)
- **NVIDIA L4** (`sm_89`, 23 GB)
- **NVIDIA A100-SXM4-40GB** (`sm_80`, 40 GB)

The CUDA backend also compiles cleanly for Hopper (`sm_90`) and Blackwell
(`sm_120`) with zero register spills across all kernels.

Paired 10-round alternating benchmarks (31 warmed samples per round, 27,900
verified timings total) comparing the optimized CUDA backend (CUDA Graph replay,
zero-spill kernel fusion, warp-shuffle/two-stage/coalesced reductions, tiled 2D
transposes and `float4` vectorized ops) against the initial CUDA implementation:

| Workload | Tesla T4 (µs) | NVIDIA L4 (µs) | NVIDIA A100 (µs) |
| --- | ---: | ---: | ---: |
| `matmul_128` | 16.33 → 10.37 (1.57×) | 18.07 → 11.93 (1.51×) | 19.58 → 13.31 (1.47×) |
| `matmul_1024` | 343.54 → 335.56 (1.02×) | 154.90 → 151.85 (1.02×) | 141.62 → 137.01 (1.03×) |
| `matmul_2048` | 3,640.13 → 3,625.66 (1.00×) | 928.18 → 935.24 (0.99×) | 989.44 → 981.24 (1.01×) |
| `batched_32x128` | 57.52 → 48.77 (1.18×) | 31.68 → 27.88 (1.14×) | 41.96 → 36.47 (1.15×) |
| `shared_32x128` | 49.86 → 41.79 (1.19×) | 32.15 → 24.86 (1.29×) | 30.42 → 23.94 (1.27×) |
| `bias_4096x1024` | 167.25 → 148.31 (1.13×) | 87.07 → 22.07 (3.95×) | 66.25 → 31.01 (2.14×) |
| `transpose_8x512x512` | 121.82 → 78.23 (1.56×) | 58.96 → 14.87 (3.97×) | 36.59 → 14.82 (2.47×) |
| `mean_4096x1024` | 193.39 → 131.63 (1.47×) | 104.63 → 72.93 (1.43×) | 24.18 → 14.76 (1.64×) |
| `softmax_4096x64` | 483.61 → 16.36 (29.6×) | 263.54 → 10.84 (24.3×) | 38.08 → 12.90 (2.95×) |
| `softmax_4096x1024` | 697.75 → 237.65 (2.94×) | 336.80 → 67.76 (4.97×) | 88.37 → 49.74 (1.78×) |
| `layernorm_1024x1024` | 319.80 → 205.79 (1.55×) | 153.79 → 63.37 (2.43×) | 110.20 → 33.93 (3.25×) |
| `conv3x3_backward` | 1,234.52 → 233.69 (5.28×) | 709.20 → 89.65 (7.91×) | 447.81 → 83.19 (5.38×) |
| `attention_4x128x256` | 734.66 → 252.22 (2.91×) | 397.40 → 103.08 (3.86×) | 199.16 → 125.08 (1.59×) |
| `adam_batch32` | 425.17 → 147.73 (2.88×) | 330.11 → 84.89 (3.89×) | 412.94 → 100.48 (4.11×) |
| `adam_batch512` | 665.40 → 330.32 (2.01×) | 431.38 → 166.83 (2.59×) | 558.21 → 174.23 (3.20×) |

At batch 512, Adam training throughput rose to **1.55M examples/s** on Tesla T4,
**3.07M examples/s** on NVIDIA L4, and **2.94M examples/s** on NVIDIA A100.

With the [CUDA toolkit installed](docs/cuda.md#build-and-run-on-linux),
run these commands to repeat the checks on your GPU.

```sh
blood test --release
make -B test-cuda CUDA_ARCH=native
blood run demo.cuda.main
```

[MIT license](LICENSE)
