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
