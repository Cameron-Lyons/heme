# Heme

A tensor and neural network library for [Blood](https://github.com/anomalyco/blood).

Heme stores dense `f32` tensors in row-major order. Scalars use shape `[]`.
Constructors check dimensions, element counts and overflow before allocation.

```blood
let x = heme.Tensor.new([2, 2], [1.0, 2.0, 3.0, 4.0])?
assert x.at([1, 0])? == 3.0
let row = x.reshape([1, 4])?
assert row.shape().eq([1, 4])
```

## Development

Install Blood 0.0.25 and Clang 16 or newer. From a checkout, run
`blood pkg fetch` and `blood test`. The CPU library uses Blood's BLAS package.

[MIT license](LICENSE)

## Tensor operations

Elementwise arithmetic broadcasts trailing dimensions. `matmul` multiplies
the final two dimensions and broadcasts any leading batch axes. Axis reductions
keep singleton dimensions. Global `sum()` and `mean()` return scalar tensors.

```blood
let x = heme.Tensor.new([2, 2], [1.0, 2.0, 3.0, 4.0])?
let w = heme.Tensor.ones([2, 3])?
let b = heme.Tensor.new([3], [0.0, 1.0, 2.0])?
let probabilities = x.matmul(w)?.add(b)?.softmax(1)?
assert probabilities.shape().eq([2, 3])
```

## Automatic differentiation

Record the derivative once and evaluate it again after each `assign`.
The reverse pass is a graph of ordinary tensor operations. Shared paths add
their contributions, and derivative nodes can be differentiated again.

```blood
let g = heme.Graph.new()
let x = g.input(heme.Tensor.scalar(3.0))
let y = g.mul(x, x)?
let dx = g.backward(y)?.get(x)?
g.forward()?
assert g.read(dx)?.item()? == 6.0
g.assign(x, heme.Tensor.scalar(4.0))?
g.forward()?
assert g.read(dx)?.item()? == 8.0
```

For tensor outputs, `g.vjp(output, seed)?` uses an explicit seed of the same shape.
`input` and `parameter` leaves participate in differentiation. Constants and
disconnected values return `NoGradient` on lookup.

## Train a classifier

Run `blood run` for the complete [XOR example](examples/xor.blood).
It uses two linear layers, a tanh activation, log-softmax cross entropy and Adam.
The four correct class predictions are `[0, 1, 1, 0]`.

```blood
let loss = g.cross_entropy(logits, labels)?
g.minimize(loss, .Adam { lr: 0.05 })?
for _ in 0..200 { let _ = g.train_step()? }
g.forward()?
let predictions = g.read(logits)?.argmax()?
```

`minimize` appends derivatives and update expressions once. Each `train_step`
returns the pre-update loss, checks every proposed parameter and optimizer
state for finiteness and commits them together. Use `forward` to inspect
predictions at the new weights.

## CUDA

On Linux, install a CUDA toolkit with cuBLAS and a compatible NVIDIA driver.
Alternatively, `make cuda-toolkit` installs NVIDIA's compiler and libraries in
the user cache using `uv`. It does not install a GPU driver.

```sh
make cuda                         # override CUDA_ARCH=sm_89 for a specific GPU
blood run demo.cuda.main
```

The [CUDA example](examples/cuda.blood) opens the same graph on device 0.
A session uploads leaves once, stores intermediates and optimizer state in
device memory, and uses cuBLAS SGEMM plus custom kernels. Readback is explicit.
The loader accepts a trusted shared library path. Missing libraries and devices
are errors. Tensor rank on CUDA is limited to 16.

`make test-native` compares the Blood implementation with a test-only host
implementation of the native interface. `make test-cuda` runs the same suite
against CUDA and requires a working NVIDIA device. Neither command substitutes
one backend for another.

## Save and continue

`blood run demo.checkpoint.main` saves a SafeTensors file in
`build/xor.safetensors`, resumes a fresh graph, and checks the next Adam
step. Use `graph.checkpoint()?` for full training state or `graph.weights()?`
for parameters alone. `graph.restore(bytes)?` validates shapes, optimizer
settings and a payload checksum before changing any values. Rebuild the same
model in the same parameter order. Use an unconfigured graph to load weights
alone. For CUDA, call `session.download(mut graph)?` before saving.

[The stripe classifier](examples/stripes.blood) trains a small convolutional
network on fresh noisy image batches. Run `blood run demo.stripes.main` to
train and evaluate on a separately seeded batch. No downloads are required.

`make test-kernels` uses a C++20 host block to exercise the actual elementwise,
reduction, log-softmax and finiteness kernel bodies. This checks work partitioning
and synchronization logic on the CPU. Real hardware is still needed to test the
CUDA runtime, driver and cuBLAS.
