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
  unsupported on `Tensor` (use `MaybeEmptyTensor` and `elements_allow_empty`
  for external zero-length interchange). Invalid dimensions, shapes,
  permutations, indices and overflowing element counts return `heme.Error`.
- Constructors include `zeros`, `ones`, `full`, `scalar`, `one_hot`, `eye`,
  `arange`, `linspace`, `randn`, `rand`, `uniform`, `tril`, `triu`, and
  `Initializer.sample` (`GlorotUniform`, `GlorotNormal`, `KaimingUniform`,
  `KaimingNormal`, `Normal`, `Uniform`, `Orthogonal`, `Zeros`, `Ones`,
  `Constant`).
- Arithmetic aligns trailing axes. A missing axis or an axis of length one
  can expand. For example, `[2, 1, 4]` combined with `[3, 1]` gives `[2, 3, 4]`.
- `matmul` maps `[..., m, k]` and `[..., k, n]` to `[..., m, n]`, broadcasting
  the batch axes. A vector on either side drops its temporary singleton axis;
  two vectors give a scalar dot product. `matmul_parallel` shards work across
  `std.tasks.Tasks`.
- `permute([2, 0, 1])` places the old axis 2 first. `transpose()` exchanges
  the final two axes. Both materialize a contiguous result.
- Structural transforms include `slice`, `narrow`, `split`, `chunk`,
  `unsqueeze`, `squeeze`, `concat`, `stack`, `repeat`, `tile`,
  `repeat_interleave`, `pad_axis`, and `pad` (`PadMode.Constant(f32)`,
  `Reflect`, `Replicate`).
- Indexing uses `IndexTensor` (`i64` coordinates): `gather`, `scatter_add`,
  `index_select`, `index_add`, `topk`, and `topk_indices`
  (`TopKOrder.Largest`/`Smallest`).
- Reductions accumulate in `f64`: `sum`/`sum_axis`, `mean`/`mean_axis`,
  `max`/`max_axis`, `min`/`min_axis`, `prod`/`prod_axis`, `var`/`var_axis`,
  `var_unbiased`/`var_axis_unbiased`, `std`/`std_axis`,
  `log_sum_exp`/`log_sum_exp_axis`, `softmax`, `log_softmax`, `argmax`/`argmin`
  (flat last-axis `Vec<u64>`), and `argmax_axis`/`argmin_axis` (`IndexTensor`).
- Elementwise ops include unary `neg`, `square`, `sqrt`, `exp`, `log`, `tanh`,
  `sigmoid`, `softplus`, `relu`, `abs`, `sign`, `sin`, `cos`, `erf`, `rsqrt`,
  `floor`, `ceil`, `round`, `silu`, `gelu`, `gelu_tanh`, `leaky_relu`, `elu`,
  `mish`, `hardswish`; binary `add`, `sub`, `mul`, `div`, `pow`, `minimum`,
  `maximum`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`; plus `clamp` and `select`.
- Eager NN parity covers `conv1d`/`conv1d_with`, `conv2d`/`conv2d_with`,
  `conv_transpose2d`/`conv_transpose2d_with`, `avg_pool2d`, `max_pool2d`,
  `global_avg_pool2d`, `adaptive_avg_pool2d`, `upsample2d`, `flatten`,
  `attention`, `layer_norm`, `group_norm`, `rms_norm`, and all loss functions.

### DTypes, quantization, and loss scaling

`TypedTensor` stores dense little-endian host buffers tagged with any of 9
`DType` variants (`F32`, `F16`, `BF16`, `F64`, `I32`, `I64`, `I8`, `U8`,
`Bool`), backed by round-to-nearest-even IEEE-754 conversions
(`f32_to_f16_bits`, `f16_bits_to_f32`, `f32_to_bf16_bits`, `bf16_bits_to_f32`),
`TypedTensor.from_tensor`, `TypedTensor.cast`, and `TypedTensor.to_tensor`.

`QuantizedTensor` provides host quantization and dequantization:
`quantize_i8_symmetric`, `quantize_u8_asymmetric`, `quantize_i4_symmetric`
(packed nibbles), `quantize_per_channel_i8`, and `dequantize`. `GradScaler`
provides dynamic loss scaling (`scale_loss`, `inv_scale`, `unscale_slice`,
`update`, `current_scale`) for mixed-precision training.

## Differentiation

A `Graph` records a fixed-shape program. Copying a `Node` reuses the same
expression. Keep each node with its originating graph.

| Leaf constructor | Can use `assign` | Receives derivatives | Optimized |
| --- | --- | --- | --- |
| `g.data(t)` / `g.index_input(idx)` / `g.hyperparam(v)` | Yes | No | No |
| `g.input(t)` | Yes | Yes | No |
| `g.parameter(t)` / `g.named_parameter(name, t)` | Yes | Yes | When connected and unfrozen |
| `g.state(t)` | Via updates / `advance_rng` | No | Updated atomically by optimizers/buffers |
| `g.constant(t)` / `g.scalar(v)` / `g.index_constant(idx)` | No | No | No |

Use `g.freeze(p)` / `g.unfreeze(p)` / `g.is_frozen(p)` to exclude parameters
from updates, and `g.with_scope(scope, body)` / `g.push_scope` / `g.pop_scope` /
`g.name_node` / `g.parameter_by_name` / `g.named_parameters` to assign unique
hierarchical names. Use `g.train()` / `g.eval()` / `g.is_training()` to switch
`Dropout` and `BatchNorm` behavior via `g.training_flag()`, and `g.advance_rng()`
to advance deterministic `rand_uniform` counters manually.

### Reverse mode (VJP) and forward mode (JVP)

`g.backward(loss)?` appends the derivative expressions of a scalar objective.
For a tensor output, pass an explicit seed of matching shape to `g.vjp(y, seed)?`.
For directional derivatives along input tangents, use `g.jvp(y, [(x, dx)])?`
(`Tangents.get`) or `g.jvp_one(y, x, dx)?`.

```blood
let g = heme.Graph.new()
let x = g.input(heme.Tensor.new([2], [3.0, 4.0])?)
let y = g.square(x)?
let seed = g.constant(heme.Tensor.new([2], [1.0, -0.5])?)
let dx = g.vjp(y, seed)?.get(x)?
let tangent = g.constant(heme.Tensor.new([2], [1.0, 2.0])?)
let dy = g.jvp_one(y, x, tangent)?
g.forward()?
assert g.read(dx)?.data().eq([6.0, -4.0])
assert g.read(dy)?.data().eq([6.0, 16.0])
```

Build the derivative pass once. Calling `forward()` reevaluates it without
accumulating gradients from earlier runs. Contributions from repeated uses of a
node add together within a run. Broadcast gradients sum back to the input shape.
`g.detach(x)?` follows value changes while stopping that derivative path. An
untracked or disconnected leaf has no gradient. ReLU uses derivative zero at
the origin.

Because every VJP and JVP produces graph nodes, they compose freely for higher
derivatives and Hessian-vector products (`jvp` of `backward`).

`g.read(node)?` borrows the current tensor. Use `.to_owned()` for an independent
copy. Replacing a leaf invalidates computed values. `forward_to(node)?`
evaluates the graph prefix through that node and leaves later results unreadable.
See [performance](performance.md) for provider selection and measurement.

## Layers and losses

### Core, normalization, dropout, and activations

| Component | Behavior |
| --- | --- |
| `Linear` | Affine map over the last axis (`[in, out]` weights). `Linear.new` includes bias; `Linear.new_no_bias` omits it. |
| `LayerNorm` / `RMSNorm` | Normalizes the last axis (`LayerNorm` centers and scales with bias; `RMSNorm` scales by inverse RMS without bias). |
| `BatchNorm1d` / `BatchNorm2d` | Channels-last `[N, C]`/`[N, L, C]` or NHWC `[N, H, W, C]` normalization. Uses batch stats and updates running `.State` buffers in `.train()` mode; uses running stats in `.eval()` mode. |
| `GroupNorm` / `InstanceNorm` | Channels-last group or per-channel spatial normalization (`[N, ..., C]`). |
| `Dropout` | Inverted dropout backed by deterministic `rand_uniform` and `training_flag()`. Identity in `.eval()` mode; counter advances on `train_step()` or `advance_rng()`. |
| `Sequential` & `Layer` | Chains `Linear`, `LayerNorm`, `RmsNorm`, `BatchNorm1d`, `BatchNorm2d`, `GroupNorm`, `InstanceNorm`, `Dropout`, `Conv2d`, `AvgPool2d`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Flatten`, and activations (`Relu`, `Sigmoid`, `Tanh`, `Silu`, `Gelu`, `LeakyRelu(f32)`, `Elu(f32)`, `Mish`, `Hardswish`). |
| `Activation` | Unified enum (`Relu`, `Sigmoid`, `Tanh`, `Silu`, `Gelu`, `GeluTanh`, `LeakyRelu(f32)`, `Elu(f32)`, `Mish`, `Hardswish`) with `.forward(mut g, x)` and `.apply_tensor(t)`. |

### Vision and recurrent layers

| Component | Layout and behavior |
| --- | --- |
| `Conv1d` / `Conv2d` / `Conv3d` | Channels-last cross-correlation on NLC `[N, L, C]`, NHWC `[N, H, W, C]`, and NDHWC `[N, D, H, W, C]`. Supports optional bias, grouped/depthwise channels (`new_grouped`, `new_depthwise`, `new_with`), dilation, and asymmetric `Window.asymmetric`. |
| `ConvTranspose2d` | NHWC transposed 2D convolution (`[kh, kw, out / groups, in]` kernels), exact linear adjoint of `Conv2d`. |
| `AvgPool2d` / `MaxPool2d` / `AdaptiveAvgPool2d` | NHWC spatial pooling (`max_pool2d` pads with `-inf`), plus `global_avg_pool2d` and `Flatten`. |
| `Upsample2d` | Differentiable NHWC spatial resizing (`UpsampleMode.Nearest` or `.Bilinear`) via `upsample2d`. |
| `RNNCell` / `RNN` | Elman recurrent cell (`RnnActivation.Tanh`/`Relu`) and multi-layer `[batch, seq, features]` unrolled RNN. |
| `GRUCell` / `GRU` / `LSTMCell` / `LSTM` | Gated recurrent cells and multi-layer sequence modules returning `(outputs, final_hidden)` (or `(outputs, final_hidden, final_cell)` for `LSTM`). |

`Window { height, width, stride, padding }` defaults stride to 1 and padding to
0, and supports optional `stride_w`, `padding_w`, `dilation_h`, and `dilation_w`
(or `Window.asymmetric`). `unfold` extracts six-dimensional patches; its adjoint
`fold` adds overlapping contributions. See the
[convolutional classifier](../examples/stripes.blood).

### Attention and Transformers

| Component | Behavior |
| --- | --- |
| `Embedding` | Token lookup table (`[vocab_size, dim]`) using `index_select` forward and sparse `index_add` backward. |
| Positional encodings | `sinusoidal_positional_encoding`, `LearnedPositionalEmbedding`, and RoPE (`RotaryCache.new` + `apply_rope`). |
| `SelfAttention` / `MultiHeadAttention` | `SelfAttention` provides standard multi-head self-attention with `AttentionMask.{Full, Causal}`. `MultiHeadAttention` (`new`, `new_with`, `new_gqa`) adds cross-attention, grouped-query/multi-query attention (GQA/MQA), optional RoPE (`forward_with_rope`), and incremental `KvCache` decoding (`forward_cached`, `forward_cached_with_rope`). |
| `scaled_dot_product_attention` | Accepts `AttentionMaskSpec.{Full, Causal, CausalOffset(u64), Additive(Node)}` alongside helpers `causal_attention_mask`, `padding_attention_mask`, and `sliding_window_mask`. |
| `SwiGLU` / `Mlp` / `TransformerBlock` | Pre-norm Transformer block configured via `TransformerConfig` (`NormKind.{LayerNorm, RmsNorm}`, `FfnKind.{Mlp, SwiGlu}`, GQA, dropout, bias) supporting `forward`, `forward_with_rope`, `forward_cached`, and `forward_cached_with_rope`. |

```blood
let g = heme.Graph.new()
let rng = std.rand.seeded(9)
let cfg = heme.TransformerConfig {
    dim: 8, num_heads: 2, num_kv_heads: .Some(1), hidden_dim: 16,
    norm: .RmsNorm, ffn: .SwiGlu,
}
let block = heme.TransformerBlock.new(mut g, cfg, mut rng)?
let rope = heme.RotaryCache.new(6, 4, 10000.0)?
let x = g.input(heme.Tensor.ones([2, 6, 8])?)
let y = block.forward_with_rope(mut g, x, .Causal, rope)?
assert g.shape(y)?.eq([2, 6, 8])
```

### Losses

- **Core**: `mse`, `bce_with_logits`, `cross_entropy` (dense one-hot or soft
  target probabilities via `Tensor.one_hot(labels, classes)?`).
- **Sparse classification**: `cross_entropy_indices` and `nll_loss` with
  `CrossEntropyOptions { ignore_index, label_smoothing, reduction }` and
  `LossReduction.{Mean, Sum, None}`.
- **Regression, distribution, and similarity**: `l1_loss`, `smooth_l1_loss`,
  `huber_loss`, `kl_div`, and `cosine_similarity`.

All losses are available on both `Graph` and eager `Tensor`.

## Training

Configure training once outside the loop with `g.minimize(loss, optimizer)?`,
`g.minimize_with(loss, optimizer, TrainConfig { clip, accum_steps })?`, or
`g.minimize_groups(loss, groups, config)?`.

| Optimizer | Settings |
| --- | --- |
| `.Sgd { lr, momentum, weight_decay, nesterov }` | Positive `lr` required; `momentum` and `weight_decay` default to `0.0`, `nesterov` to `false`. |
| `.Adam { lr, beta1, beta2, epsilon, weight_decay, amsgrad }` | Defaults to `lr = 0.001`, `beta1 = 0.9`, `beta2 = 0.999`, `epsilon = 1e-8`, `weight_decay = 0.0`, `amsgrad = false`. Nonzero `weight_decay` gives AdamW. |
| `.Rmsprop { lr, alpha, epsilon, momentum, weight_decay, centered }` | Defaults to `lr = 0.01`, `alpha = 0.99`, `epsilon = 1e-8`, `centered = false`. |
| `.Adagrad { lr, epsilon, weight_decay }` | Defaults to `lr = 0.01`, `epsilon = 1e-10`. |
| `.Lion { lr, beta1, beta2, weight_decay }` | Sign-momentum optimizer; defaults to `lr = 1e-4`, `beta1 = 0.9`, `beta2 = 0.99`. |
| `.Muon { lr, momentum, nesterov, ns_steps, weight_decay }` | Newton-Schulz orthogonalized momentum for 2D+ matrices (`ns_steps = 5`). |

All optimizers apply decoupled weight decay and skip frozen parameters.

- **Parameter groups & clipping**: pass `[ParamGroup]` to `minimize_groups`
  (or use `split_weight_decay_groups(g, base, no_decay)` to exclude 0D/1D
  biases and norm scales from decay). Record gradient clipping with
  `GradClip.Value(limit)` or `GradClip.Norm { max_norm, epsilon }`.
- **Mutable learning rates & schedules**: update learning rates in place with
  zero graph rebuilds via `g.set_lr(lr)?`, `g.set_group_lr(group, lr)?`,
  `g.lr()?`, and `g.group_lr(group)?`. Compute scheduled rates with
  `LrSchedule.{Constant, StepDecay, Exponential, CosineAnnealing, LinearWarmup, WarmupCosine}`
  (`.lr_at(step)?`) or metric-driven `ReduceOnPlateau`.
- **Gradient accumulation**: set `TrainConfig { accum_steps: k }` and call
  `g.train_step()?` (or `g.accumulate_step()?`). Gradients average over `k`
  micro-batches and commit every `k`-th call (`g.accum_step_count()`,
  `g.is_update_step()`).
- **Multi-objective training**: call `g.add_optimizer(loss, params, opt, cfg)?`
  or `g.add_optimizer_groups(...)` to attach independent `MultiOptimizerStep`
  handles (e.g. GAN generator/discriminator or actor-critic) on one shared graph.
- **L-BFGS, EMA, and AMP**: `Lbfgs.new(mut g, loss, LbfgsConfig {})?` runs
  double-precision two-loop quasi-Newton steps with Armijo line search; `Ema`
  (`new`, `update`, `apply_to`, `restore`) tracks shadow parameters for
  evaluation; `AmpTrainer` (`new`, `new_groups`, `step` -> `AmpStepOutcome`)
  integrates `GradScaler` dynamic loss scaling and automatic overflow skipping.
- **Datasets, batching, and metrics**: `TensorDataset.new` + `DataLoader.new`
  (`DataLoader.Options { shuffle, drop_last }`, `reset`, `next_batch`,
  `epoch_batches`) handle mini-batching. Evaluate outputs with `accuracy`,
  `top_k_accuracy`, `perplexity`, `confusion_matrix`, `macro_f1`
  (`ClassMetrics`), and `binary_accuracy`.

Each `train_step()?` returns the pre-update loss and applies parameter,
optimizer, BatchNorm buffer, and RNG counter updates atomically. A non-finite
objective or proposed update leaves all state unchanged.

## Runtime and inspection

- **Dynamic shapes**: `DynamicGraph.new(max_entries, builder)?` or
  `DynamicGraph.empty(max_entries)?` + `run_with` caches compiled static graphs
  by input shape signature with LRU eviction (`cache_hits`, `cache_misses`,
  `cached_shapes`, `clear`).
- **Traceable control flow**: `g.cond`, `g.cond_many`, `g.while_loop` (bounded
  masked unrolling), and `g.scan` record fully differentiable static-graph
  control flow compatible with both CPU and CUDA execution.
- **Memory pooling & activation checkpointing**: `g.plan_memory(outputs)?` and
  `g.memory_stats(outputs)?` compute exact live intervals and peak bytes;
  `g.forward_pooled(outputs)?` executes using only `plan.pool_buffers` reusable
  CPU buffers. Wrap subgraphs with `g.checkpoint_segment(inputs) { ... }` and
  differentiate via `g.backward_checkpointed(loss)?` to rematerialize interior
  activations during reverse AD and cut peak memory.
- **Parallel CPU execution**: `Tensor.matmul_parallel`, `g.forward_parallel()`,
  `g.train_step_parallel()`, `allreduce_sum`, `allreduce_mean`, and
  `DataParallelCpu` parallelize across worker threads using only
  `needs { std.tasks.Tasks }` (pure Blood, zero FFI).
- **Inspection & profiling**: `g.summary()` returns a `GraphSummary` (node
  counts, parameter/activation bytes, estimated FLOPs, op histogram),
  `g.to_dot()` renders a Graphviz DOT diagram, and `g.profile()` /
  `g.profile_to(node)` measure per-step CPU latency (`ProfileReport`,
  `top_slowest`).

## Checkpoints and interchange

### Heme training checkpoints

`g.checkpoint()?` returns a SafeTensors file as bytes, including optimizer
state and configuration metadata (covering multi-group optimizers, clipping,
and accumulation). `g.weights()?` omits the optimizer. Use `std.sys.Fs.write`
and `std.sys.Fs.read` at the program boundary as in the
[checkpoint example](../examples/checkpoint.blood).

- Recreate the model in the same parameter order. Full training restores also
  require the same optimizer configuration. Load weights alone before
  configuring an optimizer.
- `g.restore(bytes)?` validates Heme metadata, shapes, offsets, payload CRC32,
  and finite values before modifying the graph. CRC32 detects accidental
  corruption and provides no authentication.

### StateDict, external SafeTensors, GGUF, and ONNX

- **`StateDict`**: `g.state_dict()` and `g.state_dict_as(dtype)` export named
  parameters (using scoped names or `parameter.<idx>` fallbacks) into a
  deterministic `StateDict`. `g.load_state_dict(state, mode)?` validates shapes
  and finiteness atomically, supporting `LoadMode.Strict` and `.NonStrict` and
  returning a `LoadReport { loaded, missing, unexpected }`.
- **Generic SafeTensors v1**: `SafeTensorsFile.decode` / `.encode` read and
  write standard HuggingFace/PyTorch SafeTensors files across all 9 `DType`s
  and zero-length tensors. `g.export_safetensors(dtype)?` and
  `g.import_safetensors(bytes, mode)?` convert directly to and from graph
  parameters (for example exporting weights in `DType.BF16` or `F16`).
- **GGUF v3**: `GgufFile.decode` / `.encode` support typed GGUF metadata and
  `GgufTensorType.{F32, F16, BF16, F64, I8, I16, I32, I64, Q8_0, Q4_0}` with
  GGML block quantization. `g.export_gguf(tensor_type)?` quantizes tensors
  divisible by 32 (falling back to `F32` for smaller 1D norms/biases) and
  `g.import_gguf(bytes, mode)?` dequantizes and loads weights atomically.
- **ONNX opset 18**: `g.export_onnx(outputs, model_name)?` serializes the
  reachable subgraph into a binary ONNX `ModelProto` using a pure-Blood
  Protobuf encoder (detecting `Gemm` patterns and preserving named
  initializers). `import_onnx(bytes)?` reconstructs an executable
  `ImportedGraph { graph, inputs, outputs }`.
