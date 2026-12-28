# Using Heme

## Setup

Use [Blood 0.0.26](https://github.com/anomalyco/blood/releases/tag/v0.0.26)
and Clang 16 or later. The repository pins the compiler because Blood is
pre-alpha. To start a separate program, run the following commands.

```sh
blood new example
cd example
blood toolchain use 0.0.26
blood pkg add github:Cameron-Lyons/heme@v0.1.1 --path heme
```

Replace `main.blood` with the [differentiation example](../README.md#add-heme-to-a-project)
and run `blood run`. Commit the generated `package.lock` for reproducible builds.
Blood resolves public names through the `heme` namespace without imports.

## Tensors

`Tensor` owns a contiguous buffer of row-major `f32` values. It borrows the
input of `new` and copies it, while `from_vec` accepts an owned buffer.
`shape()` and `data()` return read-only slices. `reshape` consumes its receiver
and reuses the buffer. Clone a tensor before reshaping if both shapes are needed.

```blood
let x = heme.Tensor.new([2, 2], [1.0, 2.0, 3.0, 4.0])?
let w = heme.Tensor.ones([2, 3])?
let b = heme.Tensor.new([3], [0.0, 1.0, 2.0])?
let z = x.matmul(w)?.add(b)?
assert z.shape().eq([2, 3])
assert z.at([1, 2])? == 9.0
let probabilities = z.softmax(1)?
assert probabilities.argmax()? == [2, 2]
```

- A scalar has rank zero, shape `[]` and one element. Only scalars have an
  `item()`. A length-one vector remains a vector.
- Shapes and indices use zero-based `u64` axes. Zero-length dimensions are
  unsupported. Invalid dimensions, shapes, permutations, indices and
  overflowing element counts return `heme.Error`.
- Arithmetic aligns trailing axes. A missing axis or an axis of length one
  can expand. For example, `[2, 1, 4]` combined with `[3, 1]` gives `[2, 3, 4]`.
- `matmul` maps `[..., m, k]` and `[..., k, n]` to `[..., m, n]`, broadcasting
  the batch axes. A vector on either side drops its temporary singleton
  axis. Two vectors give a scalar dot product.
- `permute([2, 0, 1])` places the old axis 2 first. `transpose()` exchanges
  the final two axes. Both materialize a contiguous result.
- `sum_axis(i)` and `mean_axis(i)` retain axis `i` with length one. Global
  `sum()` and `mean()` return scalars. Sums accumulate in `f64`.
- `softmax(i)` and `log_softmax(i)` normalize along any axis. Each slice
  needs at least one finite logit. `argmax()` returns flat class indices
  along the last axis, preferring the first maximum.

The eager methods also include `neg`, `square`, `sqrt`, `exp`, `log`, `tanh`,
`sigmoid`, `softplus`, `relu`, `add`, `sub`, `mul` and `div`. Numeric domain
errors such as the square root of a negative input follow floating-point
semantics. Training checks the objective and proposed state for finiteness.

## Differentiation

A `Graph` records a fixed-shape program. Copying a `Node` reuses the same
expression. Keep each node with its originating graph.

| Leaf constructor | Can use `assign` | Receives derivatives | Optimized |
| --- | --- | --- | --- |
| `g.data(t)` | Yes | No | No |
| `g.input(t)` | Yes | Yes | No |
| `g.parameter(t)` | Yes | Yes | When connected to the objective |
| `g.constant(t)` or `g.scalar(v)` | No | No | No |

`g.backward(loss)?` appends the derivative expressions of a scalar objective.
For a tensor output, pass an explicit seed of exactly the same shape.
The following example computes the derivative of the weighted output sum.

```blood
let g = heme.Graph.new()
let x = g.input(heme.Tensor.new([2], [3.0, 4.0])?)
let y = g.square(x)?
let seed = g.constant(heme.Tensor.new([2], [1.0, -0.5])?)
let dx = g.vjp(y, seed)?.get(x)?
g.forward()?
assert g.read(dx)?.data().eq([6.0, -4.0])
```

Build the reverse pass once. Calling `forward()` reevaluates it without
accumulating gradients from earlier runs. Contributions from repeated uses
of a node add together within a run. Broadcast gradients sum back to the
input shape. `g.detach(x)?` follows changes to the value while stopping that
derivative path. An untracked or disconnected leaf has no gradient.
ReLU uses derivative zero at the origin.

A derivative is itself a node, so it can be differentiated again. When the
first derivative is constant there is no recorded dependency left and a new
reverse pass can return `NoGradient`.

`g.read(node)?` borrows the current tensor. Use `.to_owned()` for an independent
copy. Replacing a leaf invalidates computed values. `forward_to(node)?`
evaluates the graph prefix through that node and leaves later results unreadable.
The CPU computes strides when recording the graph and allocates each result
on first evaluation. Later calls reuse those buffers. Memory scales with the
number and sizes of evaluated tensors. See [performance](performance.md)
for provider selection and measurement.

## Layers and losses

| Component | Input and behavior |
| --- | --- |
| `Linear` | Applies a learned matrix and bias to the last axis. Weights have shape `[in, out]`. |
| `LayerNorm` | Normalizes the last axis using population variance and positive epsilon, then applies learned scale and bias. |
| `Sequential` | Applies the listed layers in order. Reusing a layer shares its parameters. |
| `Conv2d` | Cross-correlation on `[batch, height, width, channels]` with kernel shape `[kh, kw, in, out]`. |
| `AvgPool2d` | Averages each window, including implicit padded zeros. `Flatten` preserves the batch axis. |
| `SelfAttention` | Multi-head attention over `[batch, tokens, features]` with learned projections. The head count must divide the feature count. |

`Window { height, width, stride, padding }` applies a shared stride and
symmetric zero padding on both spatial axes. The defaults are 1 and 0.
`unfold` extracts six-dimensional patches. Its adjoint `fold` adds
overlapping contributions. See the [convolutional classifier](../examples/stripes.blood).

`g.attention(query, key, value, mask)?` accepts broadcastable leading axes
and computes scaled dot-product attention. The last two dimensions are
sequence length and feature depth. `.Causal` masks future positions and
requires equal query and key lengths. `.Full` allows different lengths.

```blood
let g = heme.Graph.new()
let rng = std.rand.seeded(9)
let layer = heme.SelfAttention.new(mut g, 8, 2, mut rng)?
let x = g.input(heme.Tensor.ones([2, 6, 8])?)
let y = layer.forward(mut g, x, .Causal)?
assert g.shape(y)?.eq([2, 6, 8])
```

All three losses require identical prediction and target shapes.
`mse` averages squared errors. `bce_with_logits` uses binary targets and
unscaled logits. `cross_entropy` takes unscaled logits and one-hot or soft
probability targets along the final axis. Use `Tensor.one_hot(labels, classes)?`
to expand integer labels. The caller supplies valid target probabilities.

## Training

Choose an optimizer when calling `g.minimize(loss, optimizer)?`. This call
records the reverse pass and state updates. Do it once, outside the training
loop. A separate `backward` call is only needed to inspect specific derivatives.

| Optimizer | Settings |
| --- | --- |
| `.Sgd { lr: 0.05, momentum: 0.9 }` | Positive learning rate required. Momentum defaults to zero. |
| `.Adam {}` | Defaults to `lr = 0.001`, `beta1 = 0.9`, `beta2 = 0.999` and `epsilon = 1e-8`. |

Both support `weight_decay`, defaulting to zero. Decay is applied separately
from momentum or Adam's moments. A nonzero value with Adam gives AdamW.
All connected parameters, including biases, participate.

Each `train_step()?` returns the loss computed before updating the weights.
The updates use the same old values and take effect together. A non-finite
objective or proposed update prevents all changes to parameters and optimizer
history. After a successful step call `g.forward_to(logits)?` to predict
using the new weights. For fresh mini-batches, replace the tensors in
`data` leaves with `g.assign` before the next step.

## Checkpoints

`g.checkpoint()?` returns a SafeTensors file as bytes, including optimizer
state. `g.weights()?` omits the optimizer. Use `std.sys.Fs.write` and
`std.sys.Fs.read` at the program boundary as in the
[checkpoint example](../examples/checkpoint.blood).

- Recreate the model in the same parameter order. Full training restores
  also require the same optimizer settings. Load weights alone before
  configuring an optimizer.
- `g.restore(bytes)?` validates the Heme metadata, shapes, offsets, payload
  CRC32 and finite values before changing the graph. CRC32 detects accidental
  corruption and provides no authentication.
- The file contains named F32 arrays `parameter.0`, `parameter.1`, … and
  `optimizer.0`, `optimizer.1`, … in creation order. Other SafeTensors
  readers can inspect them. The Heme loader expects its own metadata and
  layout. Graph code, input batches and external random streams stay outside
  the checkpoint.
