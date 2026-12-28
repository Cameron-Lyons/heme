# Heme

Heme is an MIT-licensed tensor and neural network library for
[Blood](https://github.com/anomalyco/blood). Use eager tensors for calculations
or record a graph once and reuse it for inference, reverse-mode differentiation
and training. The same graph runs on the CPU or an optional CUDA backend
[verified on an NVIDIA Tesla T4](#cuda-verification-on-google-colab).

## Try it

Install Blood **0.0.25** and Clang 16 or later. The CPU implementation is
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

| Area | Operations |
| --- | --- |
| [Tensors](docs/guide.md#tensors) | Dense row-major `f32`, scalars, broadcasting, reshape, permutations, dot products, batched matrix multiplication, reductions and stable softmax |
| [Differentiation](docs/guide.md#differentiation) | Reverse mode, explicit vector–Jacobian products, higher derivatives, gradient accumulation on shared paths and detachment |
| [Networks](docs/guide.md#layers-and-losses) | Linear layers, NHWC convolutions, average pooling, layer normalization, full and causal multi-head attention, activations and losses |
| [Training](docs/guide.md#training) | Seeded initialization, SGD with momentum, Adam, decoupled weight decay and SafeTensors checkpoints |
| [CUDA](docs/cuda.md) | Device-resident sessions, cuBLAS matrix products and custom kernels for the other graph operations |

Graphs have fixed shapes with positive axis lengths. The CPU allocates
results on first use and reuses them across steps. CUDA supports up to 16
axes and shares device storage across reshapes.

Run `make bench` to time nine CPU workloads on your machine. See the
[benchmark results and methodology](docs/performance.md), [API guide](docs/guide.md)
and [CUDA setup](docs/cuda.md).

## Verification

Run `make verify` for the CPU examples and host-side native checks.
A C++20 compiler and POSIX threads are needed for the host kernel test.

| Command | Coverage |
| --- | --- |
| `blood test --release` | Tensor math, finite differences, model training, checkpoint validation and allocation budgets |
| `blood test heme/property_tests.blood --release --seeds 1024` | Randomized products, broadcasts, permutations and sliding windows |
| `make test-native` | Native interface comparisons and host checks of cuBLAS arguments |
| `make test-kernels` | CUDA kernel bodies with synchronized C++20 host threads |
| `make test-cuda` | Native comparisons on a real NVIDIA device, with a nonzero exit if unavailable |

### CUDA verification on Google Colab

On December 28, 2026, Heme passed the [CPU–GPU comparisons](examples/parity.blood)
on an **NVIDIA Tesla T4** with Blood 0.0.25, CUDA 13.0 (nvcc 13.0.88) and
NVIDIA driver 580.82.07. All 54 CPU tests also passed.

The CPU and GPU agreed within the test tolerances on graph outputs and
gradients, including convolution and causal attention. After restoring a
checkpoint from the GPU, the CPU reproduced the next training loss within
`0.00001`.

In the [CUDA XOR example](examples/cuda.blood), loss fell from `0.7192862`
to `0.00045408873` over 200 Adam steps. The model correctly predicted all
four labels `[0, 1, 1, 0]`.

With the [CUDA toolkit installed](docs/cuda.md#build-and-run-on-linux),
run these commands to repeat the checks on your GPU.

```sh
blood test --release
make -B test-cuda CUDA_ARCH=native
blood run demo.cuda.main
```

[MIT license](LICENSE)
