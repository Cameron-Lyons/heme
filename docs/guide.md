# Using Heme

## Setup

Use [Blood 0.0.30](https://github.com/anomalyco/blood/releases/tag/v0.0.30)
and Clang 16 or later. On ARM64 Linux and macOS, use Clang 18 or Apple Clang 17
or later. The repository pins the compiler because Blood is pre-alpha. To start a
separate program, run the following commands.

```sh
blood new example
cd example
blood toolchain use 0.0.30
blood pkg add github:Cameron-Lyons/heme@v0.2.0 --path heme
```

Replace `main.blood` with the [differentiation example](https://github.com/Cameron-Lyons/heme#add-heme-to-a-project)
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

- **Shapes & zero-copy strided `TensorView` compute**: A scalar has rank zero,
  shape `[]` and one element (`item()`). Zero-length dimensions use
  `MaybeEmptyTensor` and `elements_allow_empty`. `TensorView` (`t.as_view()`,
  `TensorView.from_tensor`, `from_slice`) provides zero-copy strided views
  supporting `slice`, `narrow`, `transpose`/`transpose_axes`, `permute`,
  `broadcast_to`, `unsqueeze`, `squeeze`, `reshape`, `is_contiguous`,
  `contiguous`, plus direct strided compute without materializing contiguous
  copies (`unary`, `binary`, `add`, `sub`, `mul`, `div`, `sum`, `mean`, `max`,
  `min`, `reduce`, `sum_axis`, `mean_axis`, `max_axis`, `min_axis`, and
  `matmul`).
- **Constructors**: `zeros`, `ones`, `full`, `scalar`, `one_hot`, `eye`,
  `arange`, `linspace`, `randn`, `rand`, `uniform`, `tril`, `triu`, and
  `Initializer.sample` (`GlorotUniform`, `GlorotNormal`, `KaimingUniform`,
  `KaimingNormal`, `Normal`, `Uniform`, `Orthogonal`, `Zeros`, `Ones`, `Constant`).
- **Arithmetic & contractions**: Trailing-axis broadcasting across all binary ops.
  `matmul` maps `[..., m, k]` × `[..., k, n]` → `[..., m, n]` (with `matmul_parallel`
  over `std.tasks.Tasks`). Generalized Einstein summation (`einsum(expr, tensors)` /
  `g.einsum(expr, nodes)`) and `tensordot` / `tensordot_dims` work on both eager
  `Tensor` and differentiable `Graph`.
- **Structural, indexing & extended ops**: `slice`, `narrow`, `split`, `chunk`,
  `unsqueeze`, `squeeze`, `concat`, `stack`, `repeat`, `tile`, `repeat_interleave`,
  `pad_axis`, `pad` (`PadMode.{Constant, Reflect, Replicate}`), `flip`, `roll`,
  `meshgrid` (`MeshgridIndexing`), `tril`/`triu`, `masked_fill`, `masked_select`,
  `IndexTensor` indexing (`gather`, `scatter`, `scatter_add`, `index_select`,
  `index_add`, `topk`, `topk_indices`), `sort`/`argsort`, `cumsum`/`cumprod`,
  `searchsorted` (`SearchSide`), `unique`/`unique_with_counts`, `nonzero`/`argwhere`,
  and `bincount`.
- **Reductions & elementwise math**: `f64`-accumulated `sum`, `mean`, `max`, `min`,
  `prod`, `var`/`var_unbiased`, `std`, `log_sum_exp`, `softmax`, `log_softmax`,
  `argmax`/`argmin` (plus `*_axis`). Elementwise ops cover arithmetic, comparisons,
  `clamp`, `select`, activations (`relu`, `silu`, `gelu`, `gelu_tanh`, `leaky_relu`,
  `elu`, `mish`, `hardswish`), transcendental & special functions (`sin`, `cos`, `tan`,
  `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `asinh`, `acosh`, `atanh`, `erf`,
  `rsqrt`, `log1p`, `expm1`, `log2`, `log10`, `exp2`, `lgamma`, `digamma`), `fmod`,
  `remainder`, predicates (`isnan`, `isinf`, `isfinite`), logical ops
  (`logical_and`/`or`/`xor`/`not`), and `IndexTensor` bitwise ops (`bit_and`,
  `bit_or`, `bit_xor`, `bit_not`, `shl`, `shr`).
- **Eager NN parity**: `conv1d`/`2d`/`3d`, `conv_transpose2d`, `avg_pool2d`,
  `max_pool2d`, `global_avg_pool2d`, `adaptive_avg_pool2d`, `adaptive_max_pool2d`,
  `upsample2d`, `pixel_shuffle`/`pixel_unshuffle`, `grid_sample`, NCHW helpers
  (`nhwc_to_nchw`, `nchw_to_nhwc`, `conv2d_nchw`, `max_pool2d_nchw`, `avg_pool2d_nchw`),
  `flatten`, `attention`, `scaled_dot_product_attention` (`EagerAttentionMask`),
  `apply_rope`, `embedding`, `layer_norm`, `group_norm`, `instance_norm`,
  `batch_norm`/`batch_norm_update`, `rms_norm`, and all 21 loss functions.

### Linear algebra, FFT, and sparse matrices

- **Numerical `linalg`**: `Tensor.diag`, `diagonal`, `trace`, `outer`, `kron`,
  `linalg_norm` / `linalg_vector_norm` (`NormOrder.{L1, L2, Fro, Inf, NegInf, P, Nuclear}`),
  `linalg_lu`, `linalg_det`, `linalg_slogdet`, `linalg_triangular_solve`
  (`TriangularSide`), `linalg_solve`, `linalg_inv`, `linalg_cholesky`,
  `linalg_cholesky_solve`, `linalg_qr` (`QrMode`), `linalg_eigh`, `linalg_svd`
  (`SvdMode`), and `linalg_pinv`.
- **Complex & spectral (`ComplexTensor`)**: `ComplexDType.{C64, C128}` complex
  tensors (`from_real_imag`, `from_real`, `from_f64`, `real`/`imag`, `abs`, `angle`,
  `conj`, `add`/`sub`/`mul`/`div`/`matmul`), `fft`/`ifft`, `rfft`/`irfft`,
  `hann_window`/`hamming_window`, and `stft`/`istft`.
- **Sparse matrices**: `CooTensor`, `CsrTensor`, and `CscTensor` (`from_dense`,
  `to_dense`, `coalesce`, format conversions, `transpose`, `add`, `spmv`, `spmm`,
  `density`), plus `Structured24Tensor` (2:4 structured pruning with `to_dense`
  and `matmul_dense`).

### DTypes, native typed compute, and quantization

- **11-dtype `TypedTensor`**: stores dense little-endian buffers across 11
  `DType`s (`F32`, `F16`, `BF16`, `F8E4M3`, `F8E5M2`, `F64`, `I32`, `I64`, `I8`,
  `U8`, `Bool`) with round-to-nearest-even IEEE-754 and OCP FP8 conversions
  (`f32_to_f16_bits`, `f32_to_bf16_bits`, `f32_to_f8e4m3_bits`,
  `f32_to_f8e5m2_bits`, typed constructors `from_i64`/`from_i32`/
  `from_u64_indices`/`from_bool`/`from_f64`, extractors `to_i64_vec`/
  `to_u64_vec`/`to_bool_vec`/`to_f64_vec`, `cast`, `to_tensor`) and native
  multi-dtype compute (`typed_add`, `typed_sub`, `typed_mul`, `typed_div`,
  `typed_matmul`, `typed_sum`, `typed_mean`, `typed_relu`, `typed_softmax`).
- **NF4 & double quantization**: `Nf4QuantizedTensor` (`nf4_codebook`,
  `quantize`, `quantize_double`, `quantize_with`, `Nf4Scales.{Plain, DoubleQuant}`,
  `DoubleQuantScales`, `dequantize`, `matmul_f32`, `matmul_f16`,
  `linear_forward`, `memory_bytes`) packs 4-bit NormalFloat weights with
  optional 8-bit double-quantized block scales.
- **GPTQ & AWQ group quantization**: `GroupQuantizedTensor`
  (`GroupQuantScheme.{Gptq, Awq}`, `awq_compute_channel_scales`,
  `quantize_gptq`, `quantize_gptq_act_order`, `quantize_awq`, `from_packed`,
  `dequantize`, `matmul_f32`/`matmul_f16`, `project_f32`/`project_f16`) and
  `GroupQuantizedLinear` (`from_weights_gptq`, `from_weights_awq`,
  `from_quantized`, `forward`, `forward_f16`) run groupwise 4-bit inference
  with Hessians, act-order permutation, or activation-aware channel scaling.
- **INT8/INT4/GGUF quantized GEMM & QAT**: `QuantizedTensor` provides host
  quantization (`quantize_i8_symmetric`, `quantize_u8_asymmetric`,
  `quantize_i4_symmetric`, `quantize_per_channel_i8`, `from_qlora_storage`,
  `dequantize`), W4A16/W8A16 `matmul_f32`/`matmul_f16`, and W8A8 integer GEMM
  (`quantized_matmul_i8`, `quantized_matmul_i8_requant`). `QuantizedLinear`
  (`QuantLinearMode.{Int8PerTensor, Int8PerChannel, Int4PerTensor}`) wraps
  quantized inference layers; `gguf_q4_0_matmul` and `gguf_q8_0_matmul` run
  direct GGUF block-quantized GEMM; `Graph.fake_quantize_ste` and
  `Graph.fake_quantize_symmetric_ste` support quantization-aware training (QAT).
  `GradScaler` manages dynamic loss scaling for mixed-precision training.

## Differentiation

### Static `Graph` leaves, multi-dtype IR, and specialized ops

A `Graph` records a fixed-shape program. Copying a `Node` reuses the same
expression. Keep each node with its originating graph.

| Leaf constructor | Can use `assign` | Receives derivatives | Persisted / updated |
| --- | --- | --- | --- |
| `g.data(t)` / `g.index_input(idx)` / `g.hyperparam(v)` | Yes | No | Ephemeral inputs & runtime hyperparameters |
| `g.typed_input(tt)` / `g.i64_input` / `g.i32_input` / `g.bool_input` | Via `g.typed_assign` | Floating dtypes | Multi-dtype, integer, and boolean runtime inputs |
| `g.input(t)` | Yes | Yes | Differentiable `f32` inputs |
| `g.parameter(t)` / `g.named_parameter(name, t)` / `g.typed_parameter(tt)` | Yes | Yes | Optimized when connected & unfrozen; in `StateDict`/`weights()` |
| `g.buffer(t)` / `g.named_buffer(name, t)` | Via `g.set_buffer` / `add_buffer_update` | No | Persistent `.State` model buffer (`BatchNorm`, `StaticKvCache`); preserved in `Graph.buffers()`, `StateDict`, `weights()`, `checkpoint()`, ONNX, SafeTensors, GGUF |
| `g.state(t)` | Via updates / `advance_rng` | No | Optimizer moments & RNG counters (`checkpoint()` only) |
| `g.constant(t)` / `g.scalar(v)` / `g.typed_constant(tt)` / `g.index_constant(idx)` / `g.i64_constant` / `g.i32_constant` / `g.bool_constant` | No | No | Fixed constants |
| `g.quantized_weight(q)` / `g.sparse_weight(csr)` / `g.structured24_weight(s24)` | No | No | Compressed/sparse frozen weights for in-graph `quantized_matmul`, `spmm`, `structured24_matmul` |

Use `g.dtype(node)`, `g.cast(x, dtype)`, `g.typed_read(node)`, `g.read_i64(node)`,
and `g.read_bool(node)` for multi-dtype graph execution; `g.freeze(p)` /
`g.unfreeze(p)` / `g.is_frozen(p)` to freeze parameters; `g.with_scope` /
`g.push_scope` / `g.pop_scope` / `g.name_node` / `g.parameter_by_name` /
`g.named_parameters` / `g.named_buffers` for scoped names; `g.train()` /
`g.eval()` / `g.is_training()` to switch `Dropout` and `BatchNorm` mode via
`g.training_flag()`; and `g.advance_rng()` to advance stochastic counters.

- **In-graph quantized, sparse, `linalg`, and `fft` ops**: `g.quantized_matmul`,
  `g.spmm`, and `g.structured24_matmul` differentiate cleanly with respect to
  dense activations without materializing dense weights. Differentiable `linalg`
  (`g.cholesky`, `g.triangular_solve`, `g.solve`, `g.inv`, `g.slogdet`, `g.qr`,
  `g.svd`, `g.eigh`) and spectral ops (`g.fft`, `g.ifft`, `g.rfft`, `g.irfft`,
  `g.fft_pair`, `g.ifft_pair`, `g.rfft_pair`, `g.irfft_pair`) participate in
  both VJP and JVP.

### Reverse mode (VJP), forward mode (JVP), and activation checkpointing

`g.backward(loss)?` appends reverse-mode derivatives for a scalar objective;
`g.vjp(y, seed)?` differentiates tensor outputs. `g.jvp(y, [(x, dx)])?`
(`Tangents.get`) and `g.jvp_one(y, x, dx)?` compute forward-mode directional
derivatives and compose freely with `backward` for higher derivatives and HVPs.
`g.detach(x)?` stops gradients while tracking value changes.

Wrap memory-heavy subgraphs manually with `g.checkpoint_segment(inputs) { mut g, ins => ... }`,
or partition graphs automatically with `g.auto_checkpoint_plan(loss, policy)?` /
`g.apply_auto_checkpoint(loss, policy)?` / `g.backward_auto_checkpointed(loss, policy)?`
using `CheckpointPolicy.{EveryNLayers(n), MemoryBudgetBytes(bytes), HeavyOpsOnly}`
(`AutoCheckpointPlan`). `g.minimize*`, `AmpTrainer`, `MultiOptimizerStep`, and
`Lbfgs` automatically invoke `g.backward_checkpointed(loss)?` whenever
checkpoint segments are present, rematerializing interior activations during
backward to cut peak memory.

### Eager autograd (`Tape`)

For dynamic define-by-run models, `Tape` records operations on `Var` handles
eagerly with full parity across core ops, NN layers, losses, forward/higher-order
AD, checkpointing, and optimizers:

- **VJP, JVP, higher-order AD & checkpointing**: `tape.backward(loss)?` /
  `tape.vjp(y, seed)?` (`TapeGrads`), `tape.jvp` / `tape.jvp_one` (`TapeTangents`),
  differentiable backward `tape.backward_differentiable` / `tape.vjp_differentiable`
  (`TapeDiffGrads`), Hessian-vector products `tape.hvp` / `tape.hvps`,
  `tape.checkpoint` (`checkpoint_count`, `saved_tensor_bytes`), `tape.no_grad { ... }`,
  and `tape.detach(v)?`.
- **Full NN & loss parity**: `conv1d`/`2d`/`3d`, `conv_transpose1d`/`2d`/`3d`,
  1D/2D/3D and adaptive pooling, `upsample2d`, `pixel_shuffle`/`pixel_unshuffle`,
  `grid_sample`, `layer_norm`, `rms_norm`, `batch_norm`, `group_norm`,
  `instance_norm`, `dropout`/`dropout2d`/`drop_path`, stochastic ops
  (`rand_uniform`, `rand_normal`, `bernoulli`, `gumbel`, `gumbel_softmax`,
  `reparameterize_normal`), recurrent cells & sequence forwards (`rnn_cell`,
  `gru_cell`, `lstm_cell`, `rnn_forward`, `gru_forward`, `lstm_forward`,
  `length_mask`), `attention`, `embedding`, and all 21 losses.
- **Complete eager optimizers & utilities**: `EagerSgd`, `EagerAdam`,
  `EagerRmsprop`, `EagerAdagrad`, `EagerLion`, `EagerMuon`, unified
  `EagerOptimizer` (`EagerParamGroup`, `eager_split_weight_decay_groups`),
  `eager_clip_grad_value`/`eager_clip_grad_norm`, `EagerGradScaler`/`EagerAmpStep`,
  and `EagerEma`.

```blood
let w = heme.Tensor.new([2, 1], [0.5, -0.5])?
let opt = heme.EagerAdam.new(heme.EagerAdamConfig { lr: 0.1 })?
let x_data = heme.Tensor.new([2, 2], [1.0, 2.0, -1.0, 0.5])?
let y_data = heme.Tensor.new([2, 1], [1.0, -0.5])?

for _ in 0..20 {
    let tape = heme.Tape.new()
    let vw = tape.var(w.clone())
    let vx = tape.const_var(x_data.clone())
    let vy = tape.const_var(y_data.clone())
    let loss = tape.mse(tape.matmul(vx, vw)?, vy)?
    let grads = tape.backward(loss)?
    let params = [w.clone()]
    opt.step(mut params, [grads.get(vw)?])?
    w = params[0].clone()
}
```

### Stochastic ops and probability distributions

- **In-graph stochastic ops**: `g.rand_uniform`, `g.rand_normal`, `g.bernoulli`,
  `g.gumbel`, `g.gumbel_softmax` (straight-through estimator), and
  `g.categorical_sample` (plus eager `Tensor.bernoulli`, `gumbel`,
  `gumbel_softmax`, `categorical_sample`, `multinomial`, `gamma`, `dirichlet`).
- **Distributions & KL divergences**: `NormalDist`, `BernoulliDist`,
  `CategoricalDist`, `UniformDist`, and `DirichletDist` provide differentiable
  `rsample`/`sample`, `log_prob`, and `entropy` on `Graph`, alongside analytical
  `kl_normal`, `kl_bernoulli`, `kl_categorical`, `kl_dirichlet`, and eager
  `Tensor` helpers (`normal_log_prob`, `normal_kl`, `categorical_kl`, etc.).

## Layers and losses

### Core layers, normalization, dropout, and auto-naming

All major layers (`Linear`, `LayerNorm`, `RMSNorm`, `BatchNorm1d`/`2d`/`3d`,
`GroupNorm`, `InstanceNorm`, `Conv1d`/`2d`/`3d`, `ConvTranspose1d`/`2d`/`3d`,
`DeformConv2d`, `SparseConv2d`, `WeightNorm`/`WeightNormLinear`,
`SpectralNorm`/`SpectralNormLinear`, `Embedding`, `SwiGLU`, `Mlp`,
`SelfAttention`, `MultiHeadAttention`, `TransformerBlock`,
`TransformerDecoderBlock`, `MambaBlock`, `LinearAttention`, `RwkvBlock`,
`DiTBlock`, `TimestepEmbedder`, `RNN`/`GRU`/`LSTM`, `Sequential`, and `Layer`)
support auto-naming and inspection via `.named_new(mut g, prefix, ...)`,
`.register_names(mut g, prefix)`, `.parameters()`, `.buffers()`,
`.named_parameters(g)`, and `.named_buffers(g)`.

| Component | Behavior |
| --- | --- |
| `Linear` | Affine map over the last axis (`[in, out]` weights). `Linear.new` / `new_no_bias` / `named_new`. |
| `WeightNorm` / `SpectralNorm` | Weight reparameterization (`WeightNormLinear`) and power-iteration spectral normalization (`SpectralNormLinear`, `weight_and_sigma`). |
| `LayerNorm` / `RMSNorm` | Normalizes the last axis (`LayerNorm` centers + affine; `RMSNorm` scales by inverse RMS). |
| `BatchNorm1d` / `2d` / `3d` | Channels-last `[N, C]`/`[N, L, C]`, NHWC `[N, H, W, C]`, or NDHWC `[N, D, H, W, C]`. Running stats are persistent `Graph.buffer` leaves updated in `.train()` mode and applied in `.eval()` mode. |
| `GroupNorm` / `InstanceNorm` | Channels-last group or per-channel spatial normalization (`[N, ..., C]`). |
| `Dropout` / `Dropout2d` / `DropPath` | Inverted elementwise dropout, spatial channel dropout (NHWC), and stochastic depth backed by deterministic `rand_uniform` and `training_flag()`. |
| `Sequential` & `Layer` | Full `Layer` enum covering `Linear`, norms (`LayerNorm`, `RmsNorm`, `BatchNorm1d`/`2d`/`3d`, `GroupNorm`, `InstanceNorm`), `Dropout`/`Dropout2d`/`DropPath`, `Conv1d`/`2d`/`3d`, `ConvTranspose1d`/`2d`/`3d`, `Upsample2d`, `PixelShuffle`/`PixelUnshuffle`, 1D/2D/3D and adaptive pools, `Embedding`, `SwiGLU`, `Mlp`, `SelfAttention`, `MultiHeadAttention`, `TransformerBlock`, `RNN`/`GRU`/`LSTM`, `Flatten`, and activations. |
| `Activation` | Unified enum (`Relu`, `Sigmoid`, `Tanh`, `Silu`, `Gelu`, `GeluTanh`, `LeakyRelu`, `Elu`, `Mish`, `Hardswish`) with `.forward(mut g, x)` and `.apply_tensor(t)`. |

### Vision and recurrent layers

| Component | Layout and behavior |
| --- | --- |
| `Conv1d` / `Conv2d` / `Conv3d` | Channels-last NLC, NHWC, and native NDHWC (`unfold3d`/`fold3d`, `Window3d`, `Conv3dOptions`) cross-correlation with optional bias, groups/depthwise (`new_grouped`, `new_depthwise`), dilation, and asymmetric `Window.asymmetric`. |
| `ConvTranspose1d` / `2d` / `3d` | Transposed 1D/2D/3D convolutions with configurable stride, padding, output padding, dilation, and groups. |
| `DeformConv2d` & `SparseConv2d` | Modulated/unmodulated deformable 2D convolution (`Graph.deform_conv2d`, `DeformConv2d.new_modulated`) and coordinate-sparse 2D convolution (`SparseTensor2d`, `SparseConvMode.{Regular, Submanifold}`, `SparseRulebook2d`, `forward_eager`, `forward_graph`). |
| 1D, 2D & 3D pooling | `AvgPool1d`/`MaxPool1d`, `AvgPool2d`/`MaxPool2d`, `AvgPool3d`/`MaxPool3d` (`Pool3dOptions`), `global_avg_pool2d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, and `Flatten`. |
| Spatial resampling & NCHW | `Upsample2d` (`UpsampleMode.{Nearest, Bilinear}`), `PixelShuffle` / `PixelUnshuffle`, differentiable `grid_sample` (`GridSampleMode.{Bilinear, Nearest}`, `GridPadding.{Zeros, Border}`), and NCHW layout helpers (`TensorLayout`, `nhwc_to_nchw`, `nchw_to_nhwc`, `conv2d_nchw`, `max_pool2d_nchw`, `avg_pool2d_nchw`). |
| `RNN` / `GRU` / `LSTM` | Single-step cells (`RNNCell`, `GRUCell`, `LSTMCell`) and multi-layer sequence modules supporting `RnnOptions` / `RecurrentOptions` (`bidirectional`, inter-layer `dropout`, `batch_first`, bias) plus variable-length masking (`forward_with_mask`, `forward_masked`). |

### Attention, Transformers, serving, adapters, tokenizers, and models

| Component | Behavior |
| --- | --- |
| `Embedding` & positional encodings | `Embedding`, `sinusoidal_positional_encoding`, `LearnedPositionalEmbedding`, ALiBi (`alibi_slopes`, `alibi_attention_bias`, `alibi_causal_attention_bias`), 1D RoPE (`RotaryCache.new`, `RotaryCache.new_scaled` with `RopeScaling.{None, Linear, Ntk, Yarn}`, `apply_rope`, `apply_rope_dynamic`), and 2D vision RoPE (`RoPE2d`, `apply_rope_2d`). |
| `MultiHeadAttention` & KV caches | Self/cross/GQA/MQA attention (`AttentionOptions`, `scaled_dot_product_attention_with_dropout`), dynamic `KvCache`, fixed-shape `StaticKvCache` (persistent `.State` buffers + mutable `position` leaf with `commit`/`commit_and_advance`/`commit_all`/`commit_all_and_advance`/`reset`), `SlidingWindowKvCache` (`sliding_window_attention_bias`), and `QuantizedKvCache` (`QuantKvScheme.{Int8Symmetric, Int8Asymmetric, Fp8E4M3}`, `attention_eager`, `memory_bytes`). |
| PagedAttention & serving | `PagedKvCache` (`BlockTable`, `allocate_sequence`, `free_sequence`, `fork_sequence` & `share_prefix_blocks` copy-on-write, `append_tokens`, `paged_attention_eager`, `paged_attention_graph`), LRU `PrefixCache` (`insert`, `peek_prefix`, `match_prefix`, `evict_lru`, `PrefixCacheStats`), and `ContinuousBatchScheduler` (`SchedulerConfig`, `SequenceRequest`, `ScheduleBatch`, `add_request`, `schedule_step`, `commit_prefill`, `commit_decode`, `abort_request`). |
| `TransformerBlock` & `TransformerDecoderBlock` | Configurable via `TransformerConfig` (`NormKind.{LayerNorm, RmsNorm}`, `NormPosition.{Pre, Post}`, `FfnKind.{Mlp, SwiGlu}`, GQA, `dropout`, `attn_dropout`, `bias`). `TransformerDecoderBlock` adds cross-attention over encoder states. |
| Adapters & sparse MoE | `LoraLinear` (`LoraConfig`, `from_linear`, `merge_weight`, `unmerge_weight`, `effective_weight`); `QloraLinear` (`QloraQuantMode.{Int4Symmetric, Int8Symmetric, Int8PerChannel, Nf4Blockwise, Nf4DoubleQuant, Int4Blockwise, Int8Blockwise}`, `QloraStorage`, in-graph compressed `from_tensor_compressed`/`from_quantized_compressed` running `Graph.quantized_matmul` with zero dense base allocation, plus `forward_compressed_eager`); and `MoeLayer` (`MoeConfig`, `MoeExpertKind.{SwiGlu, Mlp}`, top-k routing + load-balancing loss, plus true sparse token-routed `route_tokens_sparse`/`combine_tokens_sparse`/`forward_sparse_eager`, `SparseRoutingPlan`, `SparseMoeStats`). |
| Tokenizers, real-world loaders & constrained decoding | `BpeTokenizer`, `WordPieceTokenizer`, `UnigramTokenizer`; real-world loaders returning `LoadedTokenizer` (`load_hf_tokenizer_json`/`load_hf_tokenizer_json_bytes`, `BpeTokenizer.from_vocab_and_merges_files`, `load_sentencepiece_bytes`/`UnigramTokenizer.from_sentencepiece_bytes`/`BpeTokenizer.from_sentencepiece_bytes`, `load_tokenizer_from_gguf_index`); decoding via `SamplingConfig` (`sample_next_token`), `beam_search`, `speculative_verify`; and FSM constrained decoding (`RegexFsm`, `JsonSchema`, `JsonSchemaConstraint`, `GrammarConstraint`, `sample_next_token_constrained`). |
| Reference LLMs & vision | `ResNet` (`ResNetConfig.resnet18`/`resnet18_tiny`/`resnet50_tiny`, `BasicBlock`/`Bottleneck`), `VisionTransformer` (`ViTConfig`), `Gpt2Model` (`Gpt2Config.from_hf_json`, `load_hf_state_dict`, `new_caches`/`new_static_caches`, `forward_cached`/`forward_static_cached`, `generate`/`generate_static`), and `LlamaModel` (`LlamaConfig.from_hf_json`/`from_gguf_index`, `load_hf_state_dict`/`load_gguf_index`, `new_caches`/`new_static_caches`, `forward_cached`/`forward_static_cached`, `generate`/`generate_static` with `GenerationConfig` supporting stop tokens/sequences & `GrammarConstraint`). |
| Modern models (SSM, Diffusion, CLIP) | State-space & linear attention: `MambaBlock` (`MambaConfig`, `MambaState`, `selective_scan_sequential`/`selective_scan_parallel`, `forward`/`forward_parallel`/`step`), `LinearAttention` (`causal_linear_attention`), `RwkvBlock` (`RwkvConfig`, `RwkvState`, `forward`/`forward_with_state`/`step`). Diffusion & flow matching: `SinusoidalTimestepEmbedding`, `TimestepEmbedder`, `DiTBlock` (`DiTConfig`), `UNet2d` (`UNet2dConfig`, `UNetResBlock`), `BetaSchedule.{Linear, Cosine}`, `DdpmScheduler`, `DdimScheduler`, and `FlowMatchingScheduler` (`step_euler`/`midpoint`, `sample_euler`/`midpoint`). Multimodal: `ClipModel` (`ClipConfig`, `encode_image`, `encode_text`, `clip_contrastive_loss`) and `RoPE2d`. |

### Losses

All 21 losses are available on `Graph`, eager `Tensor`, and eager `Tape`:

- **Core & classification**: `mse`, `bce_with_logits`, `cross_entropy`,
  `cross_entropy_indices` (`CrossEntropyOptions { ignore_index, label_smoothing, reduction }`),
  `cross_entropy_weighted`, `nll_loss`, and `focal_loss`.
- **Segmentation & metric learning**: `dice_loss`, `iou_loss`, `info_nce_loss`,
  `triplet_margin_loss`, `margin_ranking_loss`, `cosine_embedding_loss`, and
  `cosine_similarity`.
- **Regression, probabilistic & sequence**: `l1_loss`, `smooth_l1_loss`,
  `huber_loss`, `kl_div`, `gaussian_nll_loss`, `poisson_nll_loss`
  (`PoissonNllOptions`), and `ctc_loss` (`ctc_loss_with_grad`).

## Training

Configure training once outside the loop with `g.minimize(loss, optimizer)?`,
`g.minimize_with(loss, optimizer, TrainConfig { clip, accum_steps })?`, or
`g.minimize_groups(loss, groups, config)?`.

| Optimizer | Settings |
| --- | --- |
| `.Sgd { lr, momentum, weight_decay, nesterov }` | Positive initial `lr`; decoupled `weight_decay`, optional momentum & Nesterov. |
| `.Adam { lr, beta1, beta2, epsilon, weight_decay, amsgrad }` | Nonzero `weight_decay` gives AdamW; `amsgrad: true` tracks max second moment. |
| `.Rmsprop { lr, alpha, epsilon, momentum, weight_decay, centered }` | Optional centered variance and momentum. |
| `.Adagrad { lr, epsilon, weight_decay }` | Per-parameter accumulated squared gradients. |
| `.Lion { lr, beta1, beta2, weight_decay }` | Sign-momentum optimizer (`beta1 = 0.9`, `beta2 = 0.99`). |
| `.Muon { lr, momentum, nesterov, ns_steps, weight_decay }` | Newton-Schulz orthogonalized momentum for 2D+ matrices (`ns_steps = 5`). |

- **Parameter groups, clipping & accumulation**: `split_weight_decay_groups`
  separates 2D+ weights from 0D/1D biases/norm scales; `GradClip.Value(limit)`
  and `GradClip.Norm { max_norm, epsilon }` clip gradients inside the graph;
  `TrainConfig { accum_steps: k }` averages gradients across `k` micro-batches
  (`g.accum_steps()`, `g.accum_step_count()`, `g.is_update_step()`,
  `g.reset_accumulation()`).
- **Mutable LR & schedulers**: update learning rates in place with zero graph
  rebuilds via `g.set_lr(lr)?` / `g.set_group_lr(group, lr)?` (non-negative
  `lr >= 0.0`, including `0.0` at warmup step 0). Schedules include `LrSchedule`
  (`Constant`, `StepDecay`, `Exponential`, `CosineAnnealing`, `LinearWarmup`,
  `WarmupCosine`), `ExtendedLrSchedule` (`OneCycle`, `CosineWarmRestarts`,
  `PolynomialDecay`, `Wsd`, `MultiStep`), `SequentialLrSchedule` (composing
  `AnyLrSchedule` segments across milestones), and metric-driven
  `ReduceOnPlateau` (`export_state`/`from_state`/`apply_state` -> `PlateauState` JSON).
- **Multi-objective, L-BFGS, EMA, SWA, AMP & CRC32 state serialization**:
  `g.add_optimizer` / `MultiOptimizerStep` supports alternating objectives (e.g.
  GANs/actor-critic); `Lbfgs` runs double-precision two-loop quasi-Newton steps
  with Armijo line search; `Ema` tracks exponential moving average evaluation
  weights; `Swa` (`Swa.new`, `new_with_interval`, `new_for_params`, `update`,
  `maybe_update`, `apply_to`, `restore`, `state_dict`/`load_state_dict`)
  computes Stochastic Weight Averaging; `AmpTrainer` integrates `GradScaler`
  dynamic loss scaling and automatic overflow skipping. `GradScaler`,
  `ReduceOnPlateau`, `Ema`, `Swa`, `Lbfgs`, `AmpTrainer`, and
  `MultiOptimizerStep` all provide CRC32-verified `save_state` / `load_state`
  (`to_bytes` / `from_bytes`) binary serialization.
- **RLHF & preference optimization**: `DpoTrainer` (`DpoConfig`, `DpoMetrics`,
  `Graph.dpo_loss`/`dpo_loss`, optional reference-free & label smoothing),
  `GrpoTrainer` (`GrpoConfig`, `GrpoMetrics`, `grpo_group_advantages`,
  `Graph.grpo_loss`/`grpo_loss`, asymmetric clipping + k3 KL penalty), and
  `PpoTrainer` (`PpoConfig`, `PpoMetrics`, `AdaptiveKlController`,
  `compute_gae`, `normalize_advantages`, `Graph.ppo_clip_loss`/
  `Graph.ppo_value_loss`).
- **Backend-agnostic `Trainer` & telemetry exporters**: `Trainer`
  (`TrainLoopConfig`, `EpochSummary`) composes LR schedules, `ReduceOnPlateau`,
  `EarlyStopping` (`MonitorMode`), `BestCheckpointTracker` (`CheckpointKind`),
  `Ema` (`with_ema`/`with_ema_for_eval`), `Swa` (`with_swa`), `MetricHistory`,
  `JsonlLogBuffer`, `CsvLogBuffer`, `TensorBoardWriter` (TFRecord + masked
  CRC32C `tfevents` binary format: `add_scalar`, `add_scalars`, `add_histogram`,
  `add_text`, `log_record`, `to_bytes`), and `ChromeTraceBuffer`
  (Chrome/Perfetto Trace Event JSON: `record_span_us`/`ns`, `record_counter_us`/
  `ns`, `record_instant_us`, `to_json`/`to_bytes`). Beyond CPU `fit`,
  `fit_indexed`, `fit_sequences`, `fit_amp`, `fit_dynamic`, `fit_prefetch`, and
  `fit_async_prefetch`, `Trainer.fit_custom` / `fit_custom_with_callbacks` /
  `fit_custom_closures` accept a `TrainStepHooks<Context>` (`TrainStepResult`,
  `TrainMode`) so any backend — including GPU and distributed sessions via
  [`GpuTrainer`](cuda.md#session-lifecycle-telemetry-and-gpu-training-wrappers) — reuses the
  exact same training loop.
- **Datasets, out-of-core streaming, decoders & async loaders**:
  - Core datasets & loaders: `TensorDataset`/`DataLoader`, `IndexedDataset`/
    `IndexedDataLoader`, `SequenceDataset`/`SequenceDataLoader` (`PaddedBatch`,
    `PaddedTensorBatch`, `collate_padded_sequences`/`tensors`),
    `WeightedRandomSampler`, `DistributedSampler`, `PrefetchDataLoader`, and
    double-buffered multi-threaded `AsyncPrefetchDataLoader`
    (`AsyncPrefetchDataLoader.Options`, `AsyncPrefetchStream`, `with_session`,
    `for_each_batch`, `epoch_batches`, `shutdown`) — all with JSON-serializable
    `LoaderCursor` resumability (`save_cursor`/`restore_cursor`).
  - Out-of-core streaming: `ByteRangeSource` trait (`SliceByteSource`,
    `FnByteSource`, plus OS mmap `FsByteSource` in
    [`examples/streaming_io.blood`](https://github.com/Cameron-Lyons/heme/blob/main/examples/streaming_io.blood)) powers
    bounded-buffer `StreamingChunkReader` (`StreamFormat.{CsvFloats, BinaryF32,
    BinaryI64Tokens, CsvTokens}`, JSON `StreamCursor` save/restore) alongside
    `ChunkedStreamDataset`.
  - Pure-Blood columnar & media decoders: `ParquetFile`/`ParquetWriter` (with
    out-of-core `parse_from_source` / `read_*_column_from_source` and Snappy),
    `ArrowRecordBatch`/`ArrowIpcWriter` (`read_arrow_ipc_stream`,
    `read_arrow_ipc_file`, `read_arrow_ipc`), `WebDatasetReader`/`TarWriter`/
    `read_webdataset_tar` (`WebDatasetSample`, `next_sample_from_source`),
    image codecs (`decode_png`/`encode_png`, `decode_bmp`/`encode_bmp`,
    `decode_ppm`/`encode_ppm`, `decode_pgm`/`encode_pgm`, `decode_image`), and
    WAV audio (`decode_wav`/`encode_wav`, `WavAudio`).
  - Augmentations: `DataTransform`/`TransformPipeline` (`NormalizeChannels`,
    `RandomHorizontalFlip`, `RandomCropPad`, `RandomCutout`, `apply_parallel`)
    and `SequenceTransform` (`PadOrTruncate`, `RandomTokenMask`).
- **Metrics & streaming accumulators**: classification (`accuracy`,
  `top_k_accuracy`, `perplexity`, `confusion_matrix`, `macro_f1`,
  `binary_accuracy`, `roc_auc`, `pr_auc`, `expected_calibration_error`),
  regression (`metric_mse`, `metric_rmse`, `metric_mae`, `r2_score`), sequence
  (`bleu_score`, `corpus_bleu_score`, `rouge_l` -> `RougeScores`), vision
  (`per_class_iou`, `mean_iou`, `BoundingBox2d`/`Detection2d`/`GroundTruth2d`,
  `box_iou_2d`, `average_precision_2d`, `map_score`), and streaming
  `RunningMean`, `RunningAccuracy`, `RunningConfusionMatrix`.

Each `train_step()?` applies parameter, optimizer, persistent buffer, and RNG
updates atomically. A non-finite objective or proposed update leaves all state
unchanged.

## Runtime and inspection

- **Dynamic shapes, symbolic graphs & ragged tensors**:
  - `DynamicGraph` caches compiled inference graphs by input shape signature
    with LRU eviction; `DynamicTrainer` preserves model parameters and optimizer
    state across variable-shape batches.
  - `SymbolicGraph` (`SymDim.{Static, Sym, Add, Mul, Div}`, `SymbolicShape`,
    `SymNode`, `BoundGraph`, `bind`) and `ShapeBucketCache`
    (`BucketPolicy.{Exact, PowerOfTwo, MultipleOf, Custom}`) compile and pad
    variable dimensions into bounded shape buckets.
  - `RaggedTensor` and `NestedTensor` (`from_tensors`, `unbind`, `cu_seqlens`,
    `to_padded`, elementwise/per-item ops, `ragged_linear`, `varlen_attention`,
    and graph `RaggedNode` / `g.ragged_input` / `g.ragged_linear` /
    `g.varlen_attention`) pack variable-length sequences without waste padding.
- **True runtime subgraph control flow**: `g.cond`, `g.cond_many`, and
  `g.cond_lazy` (true lazy branch evaluation tracked via `cond_eval_counts`),
  `g.while_loop` and `g.while_loop_dynamic` (dynamic early-exit looping with
  `while_last_iters`), and `g.scan` and `g.scan_compact` (O(1)-IR recurrence
  with `scan_body_step_count`) record differentiable subgraph control flow with
  exact VJP and JVP.
- **Memory pooling & checkpointing**: `g.plan_memory(outputs)?`,
  `g.memory_stats(outputs)?`, `g.forward_pooled(outputs)?`,
  `g.plan_train_memory()?`, `g.train_memory_stats()?`, and
  `g.train_step_pooled()?` (`train_step_pooled_with`) reuse live-interval CPU
  buffers across both inference and training; `g.checkpoint_segment` and
  `g.apply_auto_checkpoint` rematerialize activations during backward.
- **Full parallel CPU execution**: `Tensor.matmul_parallel`,
  `g.forward_parallel()`, `g.train_step_parallel()`, `allreduce_sum`,
  `allreduce_mean`, and `DataParallelCpu` parallelize across worker threads via
  `needs { std.tasks.Tasks }` with levelized DAG scheduling and parallel op
  coverage across `Matmul`, elementwise `Unary`/`Binary`, `Broadcast`, `Permute`,
  `Reduce`, `LogSoftmax`, `Unfold`/`Fold`, `Select`, `Gather`/`ScatterAdd`,
  `IndexSelect`/`IndexAdd`, `Slice`, `Concat`, `Pad`, `TopKIndices`, and
  `RandUniform`.
- **Inspection & profiling**: `g.summary()` (`GraphSummary`), `g.to_dot()`, and
  `g.profile()` / `g.profile_to(node)` (`ProfileReport`, `top_slowest`,
  `to_chrome_trace_json`).

## Checkpoints and interchange

### Heme training checkpoints

`g.checkpoint()?` returns a CRC32-verified SafeTensors snapshot containing
parameters, persistent model `.State` buffers (e.g. `BatchNorm1d`/`2d`/`3d`,
`StaticKvCache`), optimizer state, and training metadata. `g.weights()?`
preserves parameters and persistent model buffers while omitting optimizer state.
Use `std.sys.Fs.write` and `std.sys.Fs.read` at the program boundary as in the
[checkpoint example](https://github.com/Cameron-Lyons/heme/blob/main/examples/checkpoint.blood). `g.restore(bytes)?`
validates metadata, shapes, offsets, CRC32, and finiteness atomically.

### StateDict, SafeTensors, GGUF, and ONNX

- **`StateDict`**: `g.state_dict()` and `g.state_dict_as(dtype)` export all
  parameters and persistent model buffers using scoped names (or
  `parameter.<idx>`/`buffer.<idx>` fallbacks). `g.load_state_dict(state, mode)?`
  validates atomically (`LoadMode.{Strict, NonStrict}` -> `LoadReport`).
- **SafeTensors v1 (full, lazy, sharded & out-of-core)**: `SafeTensorsFile.decode`/
  `.encode` and `g.export_safetensors(dtype)` / `g.import_safetensors(bytes, mode)`
  cover all 11 `DType`s (including FP8 `F8E4M3`/`F8E5M2`) and zero-length tensors.
  For large models, `SafeTensorsHeader` (`parse`, `parse_header_only`,
  `parse_from_source`, `read_tensor*`, `read_f32_tensor*`, `read_tensors*`,
  `read_prefix*`) and `SafeTensorsIndex` (`parse`, `encode_json`,
  `load_sharded_state_dict`, `load_sharded_state_dict_subset`,
  `read_tensor_from_sources`, `load_sharded_from_sources`,
  `load_subset_from_sources`, `Graph.import_sharded_safetensors`,
  `Graph.import_sharded_safetensors_from_sources`, `export_sharded_safetensors`)
  read individual tensors or shards out of core through `ByteRangeSource`
  without buffering multi-GB files in memory (see
  [`examples/streaming_io.blood`](https://github.com/Cameron-Lyons/heme/blob/main/examples/streaming_io.blood)).
- **GGUF v3 (all 22 GGML formats & out-of-core index)**: `GgufFile` and
  `g.export_gguf(tensor_type)` / `g.import_gguf(bytes, mode)` support typed GGUF
  metadata and all 22 `GgufTensorType` formats: unquantized (`F32`, `F16`, `BF16`,
  `F64`, `I8`, `I16`, `I32`, `I64`), legacy quants (`Q4_0`, `Q4_1`, `Q5_0`,
  `Q5_1`, `Q8_0`), K-quants (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), and I-quants
  (`IQ2_XXS`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`). `GgufIndex` (`parse`,
  `parse_header_only`, `parse_from_source`, `tensor_desc`, `read_tensor*`,
  `read_f32_tensor*`, `read_prefix*`, `load_into_graph*`) enables out-of-core
  tensor reads from GGUF files via `ByteRangeSource`.
- **ONNX opset 18**: `g.export_onnx(outputs, model_name)?` and
  `g.export_onnx_with_options(outputs, model_name, OnnxExportOptions { dynamic_axes, weight_dtype, preserve_node_dtypes })?`
  serialize reachable subgraphs into binary ONNX `ModelProto` — preserving
  parameters and persistent buffers as initializers, native multi-dtype and FP8
  (`F8E4M3`/`F8E5M2`) tensors + `Cast`, symbolic `dynamic_axes`, `Gemm`,
  `Conv` (1D–3D including `Conv3d`), `ConvTranspose` (1D–3D), pooling, norms,
  `Resize`, inference & training-mode `Dropout`, `RNN`/`GRU`/`LSTM`, `Einsum`,
  `Attention`, and quantized operators (`QuantizeLinear`, `DequantizeLinear`,
  `MatMulInteger`, `QLinearMatMul`, `QLinearConv` via `Graph.quantize_linear`,
  `dequantize_linear`, `matmul_integer`, `qlinear_matmul`, `qlinear_conv` with
  `QLinearConvOptions`). `import_onnx(bytes)?` and
  `import_onnx_with_shapes(bytes, shape_overrides)?` reconstruct an executable
  `ImportedGraph { graph, inputs, outputs }`.
- **PyTorch `.pt`/`.pth` & NumPy `.npy`/`.npz`**: `PyTorchCheckpoint` reads and
  writes PyTorch ZIP archives using a strictly allowlisted non-executing pickle
  VM bounded by `IoParserLimits` (rejecting arbitrary globals such as
  `os.system`), while `NpyArray` and `NpzArchive` read and write standard NumPy
  v1–v3 `.npy` arrays and `.npz` ZIP archives (including out-of-core
  `ByteRangeSource` streaming).

## CLI and foreign-language bindings

Build the standalone CLI binary (`make cli` -> `build/heme`) to inspect,
verify, convert, quantize, serve, train, evaluate, benchmark, diagnose, and
download models directly from your terminal:

```sh
./build/heme doctor
./build/heme inspect model.safetensors.index.json
./build/heme verify model.onnx
./build/heme convert --quant q4_0 --shard-size 67108864 model.safetensors out.gguf
./build/heme quantize --method nf4 model.safetensors model_nf4.safetensors
./build/heme run --prompt "Hello" --max-tokens 64 --json-schema schema.json model.gguf
./build/heme chat --template llama3 --message "Hi" model.gguf
./build/heme serve --host 127.0.0.1 --port 8080 model.gguf
./build/heme train --data train.parquet --optimizer adamw --steps 100 --save run.ckpt
./build/heme eval --data val.jsonl run.ckpt
./build/heme bench --suite all --iters 5
./build/heme download org/repo --file config.json --revision main
```

For embedding Heme's ABI v4.1 native HAL backends from C, C++, Rust, Go, or
Python (with NumPy and DLPack v1.0 zero-copy interop), see `bindings/c/`,
`bindings/python/`, `CMakeLists.txt`, and the [GPU & HAL guide](cuda.md).
