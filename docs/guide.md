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

- **Shapes & views**: A scalar has rank zero, shape `[]` and one element (`item()`).
  Zero-length dimensions use `MaybeEmptyTensor` and `elements_allow_empty`.
  `TensorView` (`t.as_view()`, `TensorView.from_tensor`, `from_slice`) provides
  zero-copy strided views supporting `slice`, `narrow`, `transpose`/`transpose_axes`,
  `permute`, `broadcast_to`, `unsqueeze`, `squeeze`, `reshape`, `is_contiguous`,
  and `contiguous`.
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

- **`TypedTensor`**: stores dense little-endian buffers across 9 `DType`s (`F32`,
  `F16`, `BF16`, `F64`, `I32`, `I64`, `I8`, `U8`, `Bool`) with round-to-nearest-even
  IEEE-754 conversions (`f32_to_f16_bits`, `f32_to_bf16_bits`, `cast`, `to_tensor`)
  and native multi-dtype compute (`typed_add`, `typed_sub`, `typed_mul`, `typed_div`,
  `typed_matmul`, `typed_sum`, `typed_mean`, `typed_relu`, `typed_softmax`).
- **Quantization & quantized GEMM**: `QuantizedTensor` provides host quantization
  (`quantize_i8_symmetric`, `quantize_u8_asymmetric`, `quantize_i4_symmetric`,
  `quantize_per_channel_i8`, `dequantize`), W4A16/W8A16 `matmul_f32`/`matmul_f16`,
  and W8A8 integer GEMM (`quantized_matmul_i8`, `quantized_matmul_i8_requant`).
  `QuantizedLinear` (`QuantLinearMode.{Int8PerTensor, Int8PerChannel, Int4PerTensor}`)
  wraps quantized inference layers; `gguf_q4_0_matmul` and `gguf_q8_0_matmul` run
  direct GGUF block-quantized GEMM; `Graph.fake_quantize_ste` and
  `Graph.fake_quantize_symmetric_ste` support quantization-aware training (QAT).
  `GradScaler` manages dynamic loss scaling for mixed-precision training.

## Differentiation

### Static `Graph` leaves, buffers, and modes

A `Graph` records a fixed-shape program. Copying a `Node` reuses the same
expression. Keep each node with its originating graph.

| Leaf constructor | Can use `assign` | Receives derivatives | Persisted / updated |
| --- | --- | --- | --- |
| `g.data(t)` / `g.index_input(idx)` / `g.hyperparam(v)` | Yes | No | Ephemeral inputs & runtime hyperparameters |
| `g.input(t)` | Yes | Yes | Differentiable inputs |
| `g.parameter(t)` / `g.named_parameter(name, t)` | Yes | Yes | Optimized when connected & unfrozen; in `StateDict`/`weights()` |
| `g.buffer(t)` / `g.named_buffer(name, t)` | Via `g.set_buffer` / `add_buffer_update` | No | Persistent `.State` model buffer (`BatchNorm`, `StaticKvCache`); preserved in `Graph.buffers()`, `StateDict`, `weights()`, `checkpoint()`, ONNX, SafeTensors, GGUF |
| `g.state(t)` | Via updates / `advance_rng` | No | Optimizer moments & RNG counters (`checkpoint()` only) |
| `g.constant(t)` / `g.scalar(v)` / `g.index_constant(idx)` | No | No | Fixed constants |

Use `g.freeze(p)` / `g.unfreeze(p)` / `g.is_frozen(p)` to freeze parameters,
`g.with_scope` / `g.push_scope` / `g.pop_scope` / `g.name_node` /
`g.parameter_by_name` / `g.named_parameters` / `g.named_buffers` for scoped
names, `g.train()` / `g.eval()` / `g.is_training()` to switch `Dropout` and
`BatchNorm` mode via `g.training_flag()`, and `g.advance_rng()` to advance
stochastic counters manually.

### Reverse mode (VJP), forward mode (JVP), and activation checkpointing

`g.backward(loss)?` appends reverse-mode derivatives for a scalar objective;
`g.vjp(y, seed)?` differentiates tensor outputs. `g.jvp(y, [(x, dx)])?`
(`Tangents.get`) and `g.jvp_one(y, x, dx)?` compute forward-mode directional
derivatives and compose freely with `backward` for higher derivatives and HVPs.
`g.detach(x)?` stops gradients while tracking value changes.

Wrap memory-heavy subgraphs with `g.checkpoint_segment(inputs) { mut g, ins => ... }`.
`g.minimize*`, `AmpTrainer`, `MultiOptimizerStep`, and `Lbfgs` automatically
invoke `g.backward_checkpointed(loss)?` whenever checkpoint segments are present,
rematerializing interior activations during backward to cut peak memory.

### Eager autograd (`Tape`)

For dynamic define-by-run models, `Tape` records operations on `Var` handles
eagerly, evaluates reverse-mode derivatives via `tape.backward(loss)?` /
`tape.vjp(y, seed)?` (`TapeGrads`), supports `tape.no_grad { ... }` and
`tape.detach(v)?`, covers tensor ops plus `conv2d`, pooling, `layer_norm`,
`rms_norm`, `attention`, `embedding`, and losses, and pairs with `EagerSgd` and
`EagerAdam`.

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
`Embedding`, `SwiGLU`, `Mlp`, `SelfAttention`, `MultiHeadAttention`,
`TransformerBlock`, `TransformerDecoderBlock`, `RNN`/`GRU`/`LSTM`, `Sequential`,
and `Layer`) support auto-naming and inspection via `.named_new(mut g, prefix, ...)`,
`.register_names(mut g, prefix)`, `.parameters()`, `.buffers()`,
`.named_parameters(g)`, and `.named_buffers(g)`.

| Component | Behavior |
| --- | --- |
| `Linear` | Affine map over the last axis (`[in, out]` weights). `Linear.new` / `new_no_bias` / `named_new`. |
| `LayerNorm` / `RMSNorm` | Normalizes the last axis (`LayerNorm` centers + affine; `RMSNorm` scales by inverse RMS). |
| `BatchNorm1d` / `2d` / `3d` | Channels-last `[N, C]`/`[N, L, C]`, NHWC `[N, H, W, C]`, or NDHWC `[N, D, H, W, C]`. Running stats are persistent `Graph.buffer` leaves updated in `.train()` mode and applied in `.eval()` mode. |
| `GroupNorm` / `InstanceNorm` | Channels-last group or per-channel spatial normalization (`[N, ..., C]`). |
| `Dropout` / `Dropout2d` / `DropPath` | Inverted elementwise dropout, spatial channel dropout (NHWC), and stochastic depth backed by deterministic `rand_uniform` and `training_flag()`. |
| `Sequential` & `Layer` | Full `Layer` enum covering `Linear`, norms (`LayerNorm`, `RmsNorm`, `BatchNorm1d`/`2d`/`3d`, `GroupNorm`, `InstanceNorm`), `Dropout`/`Dropout2d`/`DropPath`, `Conv1d`/`2d`/`3d`, `ConvTranspose1d`/`2d`/`3d`, `Upsample2d`, `PixelShuffle`/`PixelUnshuffle`, 1D/2D/3D and adaptive pools, `Embedding`, `SwiGLU`, `Mlp`, `SelfAttention`, `MultiHeadAttention`, `TransformerBlock`, `RNN`/`GRU`/`LSTM`, `Flatten`, and activations. |
| `Activation` | Unified enum (`Relu`, `Sigmoid`, `Tanh`, `Silu`, `Gelu`, `GeluTanh`, `LeakyRelu`, `Elu`, `Mish`, `Hardswish`) with `.forward(mut g, x)` and `.apply_tensor(t)`. |

### Vision and recurrent layers

| Component | Layout and behavior |
| --- | --- |
| `Conv1d` / `Conv2d` / `Conv3d` | Channels-last NLC, NHWC, and NDHWC cross-correlation with optional bias, groups/depthwise (`new_grouped`, `new_depthwise`), dilation, and asymmetric `Window.asymmetric`. |
| `ConvTranspose1d` / `2d` / `3d` | Transposed 1D/2D/3D convolutions with configurable stride, padding, output padding, dilation, and groups. |
| 1D, 2D & 3D pooling | `AvgPool1d`/`MaxPool1d`, `AvgPool2d`/`MaxPool2d`, `AvgPool3d`/`MaxPool3d` (`Pool3dOptions`), `global_avg_pool2d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, and `Flatten`. |
| Spatial resampling & NCHW | `Upsample2d` (`UpsampleMode.{Nearest, Bilinear}`), `PixelShuffle` / `PixelUnshuffle`, differentiable `grid_sample` (`GridSampleMode.{Bilinear, Nearest}`, `GridPadding.{Zeros, Border}`), and NCHW layout helpers (`TensorLayout`, `nhwc_to_nchw`, `nchw_to_nhwc`, `conv2d_nchw`, `max_pool2d_nchw`, `avg_pool2d_nchw`). |
| `RNN` / `GRU` / `LSTM` | Single-step cells (`RNNCell`, `GRUCell`, `LSTMCell`) and multi-layer sequence modules supporting `RnnOptions` / `RecurrentOptions` (`bidirectional`, inter-layer `dropout`, `batch_first`, bias) plus variable-length masking (`forward_with_mask`, `forward_masked`). |

### Attention, Transformers, adapters, tokenizers, and reference models

| Component | Behavior |
| --- | --- |
| `Embedding` & positional encodings | `Embedding`, `sinusoidal_positional_encoding`, `LearnedPositionalEmbedding`, ALiBi (`alibi_slopes`, `alibi_attention_bias`, `alibi_causal_attention_bias`), and RoPE (`RotaryCache.new`, `RotaryCache.new_scaled` with `RopeScaling.{None, Linear, Ntk, Yarn}`, `apply_rope`, `apply_rope_dynamic`). |
| `MultiHeadAttention` & KV caches | Self/cross/GQA/MQA attention (`AttentionOptions { attn_dropout, ... }`, `scaled_dot_product_attention_with_dropout`), dynamic `KvCache` (`forward_cached*`), and fixed-shape `StaticKvCache` (persistent `.State` buffers + mutable `position` leaf for zero-recompilation decoding via `forward_static_cached*`, `commit`, `commit_and_advance`, atomic multi-layer `commit_all`/`commit_all_and_advance`, and `reset`). |
| `TransformerBlock` & `TransformerDecoderBlock` | Configurable via `TransformerConfig` (`NormKind.{LayerNorm, RmsNorm}`, `NormPosition.{Pre, Post}`, `FfnKind.{Mlp, SwiGlu}`, GQA, `dropout`, `attn_dropout`, `bias`). `TransformerDecoderBlock` adds cross-attention over encoder states. |
| Adapters & MoE | `LoraLinear` (`LoraConfig`, `from_linear`, `merge_weight`, `unmerge_weight`, `effective_weight`), `QloraLinear` (`QloraQuantMode.{Int4Symmetric, Int8Symmetric, Int8PerChannel}`), and `MoeLayer` (`MoeConfig`, `MoeExpertKind.{SwiGlu, Mlp}`, top-k routing + auxiliary load-balancing loss). |
| Tokenizers & decoding | `BpeTokenizer` (`train`, `from_vocab`, `encode_with_options`, `decode_skip_special`), `WordPieceTokenizer`, `UnigramTokenizer` (Viterbi `encode_scored`); decoding via `SamplingConfig` (`temperature`, `top_k`, `top_p`, `min_p`, repetition/presence/frequency penalties, `sample_next_token`), `beam_search` (`BeamSearchConfig`, `BeamHypothesis`), and `speculative_verify`. |
| Reference models | End-to-end `ResNet` (`ResNetConfig.resnet18`/`resnet18_tiny`/`resnet50_tiny`, `BasicBlock`/`Bottleneck`), `VisionTransformer` (`ViTConfig`), `Gpt2Model` (`Gpt2Config`, `new_caches`, `forward_cached`), and `LlamaModel` (`LlamaConfig`, GQA + RoPE + SwiGLU + RMSNorm, `new_caches`, `forward_cached`). |

### Losses

All 21 losses are available on both `Graph` and eager `Tensor`:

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
- **Multi-objective, L-BFGS, EMA, AMP & CRC32 state serialization**:
  `g.add_optimizer` / `MultiOptimizerStep` supports alternating objectives (e.g.
  GANs/actor-critic); `Lbfgs` runs double-precision two-loop quasi-Newton steps
  with Armijo line search; `Ema` tracks shadow evaluation weights (`state_dict`/
  `load_state_dict`); `AmpTrainer` integrates `GradScaler` dynamic loss scaling
  and automatic overflow skipping. `GradScaler`, `ReduceOnPlateau`, `Ema`,
  `Lbfgs`, `AmpTrainer`, and `MultiOptimizerStep` all provide CRC32-verified
  `save_state` / `load_state` (`to_bytes` / `from_bytes`) binary serialization.
- **High-level `Trainer` loop**: `Trainer` (`TrainLoopConfig`, `fit`,
  `fit_with_callbacks`, `fit_indexed`, `fit_indexed_with_callbacks`, `EpochSummary`)
  composes mutually exclusive per-optimizer-step LR schedules
  (`with_lr_schedule`, `with_extended_lr_schedule`, `with_sequential_lr_schedule`)
  or epoch-level `ReduceOnPlateau` (`with_plateau_scheduler`), `EarlyStopping`
  (`MonitorMode`), `BestCheckpointTracker` (`CheckpointKind`), `MetricRecord` /
  `MetricHistory`, `JsonlLogBuffer`, and `CsvLogBuffer`. When `accum_steps > 1`,
  `Trainer` aligns epochs to full accumulation cycles (`g.reset_accumulation()`)
  and advances `global_step` and step schedules on optimizer updates
  (`g.is_update_step()`).
- **Datasets, samplers, transforms & loaders**: `TensorDataset`/`DataLoader`,
  `IndexedDataset`/`IndexedDataLoader`, `SequenceDataset`/`SequenceDataLoader`
  (`PaddedBatch`, `PaddedTensorBatch`, `collate_padded_sequences`/`tensors`),
  `ChunkedStreamDataset` (`StreamFormat.{CsvFloats, BinaryF32, BinaryI64Tokens, CsvTokens}`),
  `WeightedRandomSampler`, `DistributedSampler`, and `PrefetchDataLoader` — all
  with JSON-serializable `LoaderCursor` resumability (`save_cursor`/`restore_cursor`).
  Augment batches with `DataTransform`/`TransformPipeline` (`NormalizeChannels`,
  `RandomHorizontalFlip`, `RandomCropPad`, `RandomCutout`, `apply_parallel`) and
  `SequenceTransform` (`PadOrTruncate`, `RandomTokenMask`).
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

- **Dynamic shapes**: `DynamicGraph` caches compiled inference graphs by input
  shape signature with LRU eviction; `DynamicTrainer` (`new`, `new_with_fn`,
  `train_step_with`, `train_step`, `eval_loss_with`, `predict_with`,
  `state_dict`/`load_state_dict`, `set_lr`, `train`/`eval`) preserves model
  parameters and optimizer state across variable-shape batches.
- **Traceable control flow**: `g.cond`, `g.cond_many`, `g.while_loop`, and
  `g.scan` record fully differentiable static-graph control flow compatible with
  CPU and GPU backends.
- **Memory pooling & checkpointing**: `g.plan_memory(outputs)?`,
  `g.memory_stats(outputs)?`, and `g.forward_pooled(outputs)?` reuse live-interval
  CPU buffers; `g.checkpoint_segment` rematerializes activations during training.
- **Parallel CPU execution**: `Tensor.matmul_parallel`, `g.forward_parallel()`,
  `g.train_step_parallel()`, `allreduce_sum`, `allreduce_mean`, and
  `DataParallelCpu` run across worker threads via `needs { std.tasks.Tasks }`.
- **Inspection & profiling**: `g.summary()` (`GraphSummary`), `g.to_dot()`, and
  `g.profile()` / `g.profile_to(node)` (`ProfileReport`, `top_slowest`).

## Checkpoints and interchange

### Heme training checkpoints

`g.checkpoint()?` returns a CRC32-verified SafeTensors snapshot containing
parameters, persistent model `.State` buffers (e.g. `BatchNorm1d`/`2d`/`3d`,
`StaticKvCache`), optimizer state, and training metadata. `g.weights()?`
preserves parameters and persistent model buffers while omitting optimizer state.
Use `std.sys.Fs.write` and `std.sys.Fs.read` at the program boundary as in the
[checkpoint example](../examples/checkpoint.blood). `g.restore(bytes)?`
validates metadata, shapes, offsets, CRC32, and finiteness atomically.

### StateDict, SafeTensors, GGUF, and ONNX

- **`StateDict`**: `g.state_dict()` and `g.state_dict_as(dtype)` export all
  parameters and persistent model buffers using scoped names (or
  `parameter.<idx>`/`buffer.<idx>` fallbacks). `g.load_state_dict(state, mode)?`
  validates atomically (`LoadMode.{Strict, NonStrict}` -> `LoadReport`).
- **SafeTensors v1 (full, lazy & sharded)**: `SafeTensorsFile.decode`/`.encode`
  and `g.export_safetensors(dtype)` / `g.import_safetensors(bytes, mode)` cover
  all 9 `DType`s and zero-length tensors. For large models, `SafeTensorsHeader`
  (`parse`, `parse_header_only`, `read_tensor`, `read_f32_tensor`, `read_tensors`,
  `read_prefix`) reads individual tensors lazily without decoding the entire file,
  and `SafeTensorsIndex` (`parse`, `encode_json`, `load_sharded_state_dict`,
  `load_sharded_state_dict_subset`, `Graph.import_sharded_safetensors`,
  `export_sharded_safetensors`) handles multi-shard `model.safetensors.index.json`
  layouts.
- **GGUF v3 (all 22 GGML formats & lazy index)**: `GgufFile` and
  `g.export_gguf(tensor_type)` / `g.import_gguf(bytes, mode)` support typed GGUF
  metadata and all 22 `GgufTensorType` formats: unquantized (`F32`, `F16`, `BF16`,
  `F64`, `I8`, `I16`, `I32`, `I64`), legacy quants (`Q4_0`, `Q4_1`, `Q5_0`,
  `Q5_1`, `Q8_0`), K-quants (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), and I-quants
  (`IQ2_XXS`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`). `GgufIndex` (`parse`,
  `parse_header_only`, `tensor_desc`, `read_tensor`, `read_f32_tensor`,
  `read_prefix`, `load_into_graph`) enables lazy tensor reads from GGUF files.
- **ONNX opset 18**: `g.export_onnx(outputs, model_name)?` serializes reachable
  subgraphs into binary ONNX `ModelProto` (preserving parameters and persistent
  buffers as initializers, with `Gemm`, `Conv`, `ConvTranspose`, pooling, norms,
  `Resize`, `Dropout`, `RNN`/`GRU`/`LSTM`, `Einsum`, and `Attention` coverage).
  `import_onnx(bytes)?` and `import_onnx_with_shapes(bytes, shape_overrides)?`
  (resolving symbolic/dynamic input dimensions) reconstruct an executable
  `ImportedGraph { graph, inputs, outputs }`.
