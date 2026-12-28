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
