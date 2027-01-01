# GPU & HAL execution

Heme's optional `heme.cuda` package executes a Blood `Graph` (or define-by-run
`GpuTape`) on one or more GPUs through any pluggable native shared library
implementing **C ABI v4** (`HEME_ABI == 4`):

- **NVIDIA CUDA** (`build/libheme_cuda.so`): 156 zero-spill kernels across
  `sm_75`–`sm_120`, native low-precision/FP8/quantized storage, cuBLAS/cuBLASLt
  FP16/BF16/FP8 Tensor Cores, WMMA/varlen/`Dh=256` FlashAttention,
  PagedAttention, native Conv3d, MoE grouped GEMM, 4-stream CUDA Graph replay,
  pinned host staging, custom op hooks, and multi-node overlapped NCCL
  collectives.
- **Apple Metal + MPS** (`build/libheme_metal.dylib`): 63 compiled MSL kernels,
  full ABI v4 dtype/op/fusion parity, `CompiledMetalPlan` replay caching,
  zero-cast native FP16 MPS GEMM, and local/multi-rank unified-memory
  collectives.
- **AMD ROCm** (`build/libheme_rocm.so`): full ABI v4 parity, wavefront-size-agnostic
  fusion (RDNA32 & CDNA64 safe), zero-cast rocBLAS FP16/BF16 GEMM, LRU HIP Graph
  capture/replay, and cached multi-node RCCL collectives.
- **Vulkan 1.1+ compute** (`build/libheme_vulkan.so`): embedded SPIR-V
  compute shaders, full ABI v4 parity, 64-bit lo/hi addressing, register-blocked
  `64×64` GEMM, cooperative matrix / FP16 / FP64 / FlashAttention backward
  extensions, kernel fusion, dead-slot elision, reusable `VkCommandBuffer`
  replay caching, and local/multi-rank collectives across NVIDIA, AMD, Intel,
  and software Vulkan devices.
- **Multi-threaded SIMD CPU HAL** (`build/libheme_cpu.so`): full ABI v4.1
  host-CPU shared library (`make cpu`, optional `USE_CBLAS=1`), enabling
  testing and deployment of HAL sessions, eager ops, DLPack, and C/Python
  bindings without a GPU driver.
- **OpenCL 1.2+ HAL** (`build/libheme_opencl.so`): dynamic OpenCL ICD loader
  (`make opencl`) with embedded OpenCL C kernels covering full ABI v4.1 parity.
- **WebGPU HAL** (`build/libheme_webgpu.so`): WGSL compute backend
  (`make webgpu`, dynamic loader or `USE_WEBGPU_STATIC=1` with `wgpu_native`/Dawn).
- **Host reference backend** (`build/libheme_reference.so`): 4-virtual-device
  C++17 ABI v4 reference implementation for CI conformance and distributed tests.

A `Session` uploads leaves once and replays the schedule for each batch.
Reshaping and detaching alias the source buffer with zero allocation or copy.
The derivative and optimizer operations come from the same Blood `Graph` as CPU.

## Precision modes, native `storage_dtype`, and CUDA kernels

`SessionOptions { math_mode, enable_buffer_pool, storage_dtype }` configures
both Tensor Core compute precision (`MathMode`) and native device buffer
representation (`DType`):

- **`MathMode`**:
  - `MathMode.PedanticF32` (default): strict IEEE-754 FP32 math.
  - `MathMode.Tf32`: TF32 Tensor Cores on Ampere+ (`cc >= 8.0`), falling back to
    FP32 on Turing (`sm_75`).
  - `MathMode.Fp16`: FP16 mixed-precision Tensor Core operands with FP32
    accumulation.
  - `MathMode.Bf16`: BF16 mixed-precision Tensor Core operands with FP32
    accumulation (Ampere+ on CUDA; BF16-rounded operands with FP32 accumulation
    on Metal MPS).
  - `MathMode.Fp8E4m3` / `MathMode.Fp8E5m2`: OCP FP8 E4M3FN / E5M2 Tensor Core
    operands on Ada/Hopper+ (`cc >= 8.9`), with clean fallback on older GPUs.
- **Native `storage_dtype` (`DType`)**: ABI v4 allocates and executes device
  slots directly in any of 13 native formats — `F32`, `F16`, `Bf16`, `F8E4m3`,
  `F8E5m2`, `I32`, `I64`, `I8`, `U8`, `Bool`, and block-quantized `Q4Nf4`,
  `Q4_0`, `Q8_0` — eliminating per-GEMM scratch casts on cuBLASLt, Metal MPS,
  and rocBLAS.

cuBLASLt supports zero-copy transpose flags (`TransA`/`TransB`), batched
`AᵀB + sum` contractions, `matmul + transpose` fusion, native FP16/BF16/FP8
storage, and hardware `BIAS` / `RELU_BIAS` / `GELU_BIAS` epilogues. Contiguous
batches use strided batched GEMM, and shared right-hand weights stack rows into
one product.

### ABI v4 instruction set and CUDA 156 zero-spill kernels

In addition to all unary, binary, comparison, broadcast, permutation, reduction,
log-softmax, window (`unfold`/`fold`), ternary `select`, structural (`slice`,
`concat`, `pad`), indexing (`gather`, `scatter_add`, `index_select`,
`index_add`, `topk_indices`), and deterministic counter-based `rand_uniform`
ops, ABI v4 adds native first-class execution for:

- `HE_CAST` (scalar/FP8/int/bool casts & block dequantization),
- `HE_QMATMUL` (`QuantKind.{W4a16Int4, W4a16Nf4, W8a8, Q4_0, Q8_0}`),
- `HE_CONV3D` (direct 3D NDHWC convolution),
- `HE_GROUPED_GEMM` (sparse token-routed MoE grouped GEMM),
- `HE_PAGED_ATTN` (block-table PagedAttention decode), and
- `HE_CUSTOM` (user-registered native kernels via `register_custom_op`).

Across CUDA (`sm_75`–`sm_120`), all **156 kernels** are verified by `ptxas` at
0 stack bytes and 0 register spills:

- **Multi-stream CUDA Graph replay & pinned staging**: after warming each
  forward prefix or two-phase training step once, Heme captures a 4-stream
  fork-join DAG (including cuBLAS/cuBLASLt calls, finiteness checks, and
  zero-copy mapped host validation writes) and replays it with a single
  `cudaGraphLaunch`. Host-device transfers use pinned staging buffers
  (`cudaHostAlloc`). Forward passes elide dead intermediates while
  materializing sinks, lazily falling back to full evaluation if a caller reads
  an elided internal slot.
- **Opt-in device buffer pooling**: `SessionOptions { enable_buffer_pool: true }`
  runs lifetime live-interval analysis (`backends/common/pool.hpp`) to pack
  non-overlapping intermediates into a single 256-byte-aligned coalescing device
  arena while keeping leaves, update endpoints, objectives, and sinks dedicated.
- **FlashAttention (register-tiled + FP16/BF16 WMMA) & PagedAttention**:
  supports head dimensions `Dh = 32, 64, 128, 256`, MHA/GQA/MQA head-group
  broadcasting without K/V materialization, interleaved `[B, T, H, Dh]` layout,
  causal & sliding-window masks, Philox attention dropout, variable-length
  `cu_seqlens` packed attention (`flash_attn_varlen_fwd_kernel`), FP16/BF16
  Tensor Core WMMA forward (`flash_attn_wmma_fwd_kernel`), tiled `dQ`/`dK`/`dV`
  backward recomputation with zero $O(T^2)$ score allocation, and block-table
  `paged_attn_kernel`.
- **FP8 & quantized GEMM**: native cuBLASLt FP8 (`CUDA_R_8F_E4M3` /
  `CUDA_R_8F_E5M2`) plus zero-spill dequant-on-the-fly kernels for `W4A16`
  (INT4 & NF4 blockwise), `W8A8` integer GEMM, GGML `Q4_0`, and GGML `Q8_0`.
- **Native Conv3d, Implicit GEMM Conv2d & MoE Grouped GEMM**: direct 3D
  convolution (`conv3d_kernel`), zero-im2col NHWC Conv2d (`implicit_gemm_conv2d_kernel`),
  and shared-memory tiled sparse MoE `grouped_gemm_kernel`.
- **Norms, activations, optimizers & reductions**: full LayerNorm and RMSNorm
  forward & parallel 2-kernel backward, fused softmax forward & zero-`exp`
  backward, vectorized row bias + GELU/SiLU epilogues, multi-tensor Adam/AdamW,
  AMSGrad, Lion, RMSprop, Adagrad, SGD/momentum, whole-graph 2-layer MLP+MSE+Adam,
  `float4` loads, double-single (`DS`) accumulators with exact `double` overflow
  fallback, warp-shuffle/two-stage reductions, `32×32` tiled transposes, and
  double-transpose cancellation.

## Backend layout

| Path | Role |
| --- | --- |
| `cuda/api.h` | Versioned C ABI v4 (`HEME_ABI == 4`, `HemeStatus`, `HemeDType`, `HemeMathMode`, `HemeDeviceKind`, `HemePadMode`, `HemeReduceOp`, `HemeQuantKind`, `HemeOp`, `HemeSpec`, `HemeSessionOptions`, `HemeDeviceInfo`, `HemeMemoryStats`, `HemeCustomOpArgs`, `HemeApi`) |
| `cuda/bridge.c` | Cross-platform C11 dynamic-library bridge (`dlopen`/`dlsym` on POSIX, `LoadLibraryA`/`GetProcAddress` on Windows) checking ABI version (`HEME_ABI == 4`) and `HemeSpec` size |
| `cuda/abi.blood` | `Error` (`Error.message`), `DType`, `MathMode`, `CollectiveOp`, `QuantKind`, `SessionOptions`, ABI v4 constants mirroring `api.h`, `Spec`, and `extern service Native` |
| `cuda/hal.blood` | Pluggable HAL discovery (`DeviceKind`, `DeviceInfo`, `device_count`, `device_info`, `probe_devices`, `HalRegistry`) |
| `cuda/plan.blood` | Physical slot assignment, reshape aliasing, prefix tracking, and op/name labels |
| `cuda/lower.blood` | `Step` to `HemeSpec` lowering (multi-dtype, compressed `HE_QMATMUL`, native `HE_CONV3D`, 3D windows, control-flow staging) |
| `cuda/session.blood` | Linear `Session` API (`with_open`/`with_options`, typed I/O, `register_custom_op`, telemetry, `download`), `GpuCondSession`/`GpuWhileSession`/`GpuScanSession`, and `CommId`/`Comm` (`with_init`) |
| `cuda/training/` | `amp.blood` (`GpuAmpTrainer`), `ema.blood` (`GpuEma`), `multistep.blood` (`GpuMultiStep`), `dynamic.blood` (`DynamicSession`), `gpu_trainer.blood` (`GpuTrainer`), and `gpu_tape.blood` (`GpuDevice`, `GpuTensor`, `GpuTape`, `GpuSgd`, `GpuAdam`) |
| `cuda/distributed/` | `collective.blood`, `process_group.blood` (`ProcessGroup`), `data_parallel.blood` (`DistributedSession`), `zero1.blood` (`Zero1DistributedSession`), `zero2.blood` (`Zero2DistributedSession`), `fsdp.blood` (`FsdpSession`), `tensor_parallel.blood` (`ColumnParallelLinear`, `RowParallelLinear`, `SequenceParallelNorm`, `TensorParallelSession`), `context_parallel.blood` (`RingAttentionSession`), `expert_parallel.blood` (`ExpertParallelMoeSession`), and `pipeline.blood` (`PipelineSession`) |
| `backends/common/` | Shared C++17 ABI v4 runtime (`engine.hpp`, `math.hpp`, `pool.hpp`) reused across all native backends |
| `backends/cuda/` | NVIDIA CUDA runtime (`backend.cu`, `gemm.hpp`, `gemm_lt.cuh`, `nccl.cuh`, `launch.cuh`, `dag.cuh`, `graph_cache.hpp`, `fusion/*.cuh`, `kernels/*.cuh` incl. `cast`, `conv`, `quant`, `moe`, `attention`) |
| `backends/metal/` | Apple Metal + MPS ABI v4 backend (`backend.mm`, 63-kernel `kernels.metal`) |
| `backends/rocm/` | AMD ROCm HIP + rocBLAS + cached RCCL ABI v4 backend (`backend.hip`) |
| `backends/vulkan/` | Vulkan 1.1+ compute ABI v4 backend (`backend.cpp`, `vk_abi.h`, 15 `shaders/*.comp`, `common.glsl`, `exact_ops.glsl`) |
| `backends/tests/` | Host-only ABI v4 `reference.cpp`, `abi_v4.cpp`, `vulkan_v4.cpp`, `ipc_process.cpp`, `gemm.cpp`, and synchronized C++20 `kernels.cpp` |

## Build and run on Linux

Use a compatible NVIDIA GPU and driver, a host C++ compiler, and the CUDA
toolkit including `nvcc` and cuBLAS. The default target is `sm_75`.

```sh
make cuda
blood run demo.cuda.main
make test-cuda
```

Select another compiler, architecture, or enable multi-node/bucketed NCCL
collectives:

```sh
make -B cuda NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_89 USE_NCCL=1
```

If you have `uv` and no system toolkit, `make cuda-toolkit` installs NVIDIA's
CUDA 13 compiler, runtime, headers and cuBLAS wheels under
`~/.cache/heme/cuda-tools`. The Makefile finds this installation when `nvcc` is
absent from `PATH`. An NVIDIA driver is still required for GPU execution.

## Other HAL backends: Metal, ROCm, Vulkan, OpenCL, WebGPU, and CPU

All non-CUDA backends implement the same ABI v4 `heme_backend_v1` entry point
with full fusion, replay caching, and collective parity, and open transparently
through `Session.open_hal`, `HalRegistry`, `heme doctor`, or `bindings/{c,python}`:

- **Apple Metal + MPS (macOS)**:
  ```sh
  make metal        # builds build/libheme_metal.dylib (with Metal, MPS, Foundation)
  make test-metal   # runs CPU–GPU parity on Apple GPU
  ```
  Compiles embedded MSL kernels covering all ABI v4 dtypes and ops
  (`HE_CAST`, `HE_QMATMUL`, `HE_CONV3D`, `HE_GROUPED_GEMM`, `HE_PAGED_ATTN`,
  `HE_CUSTOM`, `HE_OP_FLASH_ATTN_VARLEN`), caches compiled dispatch plans per
  `ReplayKey` (`CompiledMetalPlan`), dispatches zero-cast native FP16 MPS GEMM
  (plus FP32, BF16, and FP8), shares buffers between processes through
  owner-only POSIX shared memory, and implements local & multi-rank unified-memory
  collectives. An exported handle works for any process of the same user that holds
  it, until the exporting process frees the buffer or exits. Export a buffer before
  aliasing it into a session: a first export after that, or while a DLPack capsule of
  the buffer is alive, returns `HE_UNSUPPORTED`. macOS keeps the memory of
  exported buffers until the next reboot if that process crashes or is killed.
- **AMD ROCm (HIP + rocBLAS + optional hipBLASLt)**:
  ```sh
  make rocm         # builds build/libheme_rocm.so (USE_RCCL=1 for RCCL, USE_HIPBLASLT=1 for hipBLASLt)
  make test-rocm    # runs CPU–GPU parity on AMD GPU
  ```
  Implements full ABI v4 typed storage and compute kernels, wavefront-size-agnostic
  shared-memory reductions and fusion (safe on both RDNA32 and CDNA64), zero-cast
  rocBLAS / hipBLASLt FP16/BF16/FP8 GEMM, bounded LRU **HIP Graph capture & replay**
  (`HipGraphCache`), and cached multi-node **RCCL** collectives.
- **Vulkan 1.1+ compute (cross-vendor)**:
  ```sh
  make vulkan       # compiles GLSL shaders -> SPIR-V via glslc and builds build/libheme_vulkan.so
  make test-vulkan  # runs vulkan-v4-test (vs reference) and demo.parity.main on any Vulkan 1.1+ GPU
  ```
- **Multi-threaded CPU, OpenCL 1.2+, and WebGPU**:
  ```sh
  make cpu && make test-cpu   # build & test build/libheme_cpu.so (optional USE_CBLAS=1)
  make opencl                 # build build/libheme_opencl.so (dynamic OpenCL ICD loader)
  make webgpu                 # build build/libheme_webgpu.so (or USE_WEBGPU_STATIC=1)
                              # needs wgpu-native 27 or later, or Dawn
  ```

## Cross-platform CMake, C11 bindings, and Python (NumPy & DLPack v1.0)

Build native HAL backends and the embeddable C11 client API on Windows
(MSVC/ClangCL `.dll`), Linux, and macOS using the top-level `CMakeLists.txt`:

```sh
cmake -B build/cmake -S . -DHEME_BUILD_TESTS=ON
cmake --build build/cmake -j
ctest --test-dir build/cmake --output-on-failure
```

Or build and test the C11 & Python bindings directly with Make:

```sh
make c-bindings    # compiles bindings/c/heme_c.c -> build/libheme_c.so & runs test-heme-c
make test-python   # runs bindings/python/tests unittest suite (NumPy, DLPack v1.0, eager ops, IPC)
```

Discover installed toolchains and probe all built HAL libraries automatically:

```sh
make cli && ./build/heme doctor
```

## Use in another Blood project

Add both packages from the same version. The CPU package needs no FFI grant.
The `heme.cuda` package builds `bridge.c` and requires explicit FFI permission.

```sh
blood pkg add github:Cameron-Lyons/heme@v0.2.0 --path heme
blood pkg add github:Cameron-Lyons/heme@v0.2.0 --path cuda --name heme.cuda --allow-ffi
```

Build a trusted native backend shared library (`libheme_cuda.so`,
`libheme_metal.dylib`, `libheme_rocm.so`, or `libheme_vulkan.so`) from a
matching checkout and pass its path to `Session.open_with` or `Session.open_hal`.
Native code executes with the program's privileges.

```blood
namespace example

pub fn main() fails { heme.Error, heme.cuda.Error } {
    provide { heme.cuda.Native } {
        let g = heme.Graph.new()
        let x = g.input(heme.Tensor.new([2], [3.0, 4.0])?)
        let y = g.matmul(x, x)?
        let dx = g.backward(y)?.get(x)?

        let opts = heme.cuda.SessionOptions {
            math_mode: .Tf32,
            enable_buffer_pool: true,
            storage_dtype: .F32,
        }
        let gpu = heme.cuda.Session.open_with(g, "./build/libheme_cuda.so", 0, opts)?
        defer heme.cuda.Session.close(move gpu)
        gpu.forward()?
        assert gpu.read(y)?.item()? == 25.0
        assert gpu.read(dx)?.data().eq([6.0, 8.0])
    }
}
```

## Session lifecycle, telemetry, and GPU training wrappers

1. **Snapshot, typed I/O & updates**: Build the graph and call `backward` or
   `minimize` before opening `Session`. Update inputs with `assign`,
   `assign_indices`, `assign_typed`, or `write_typed`, read typed outputs with
   `read`, `read_typed`, `typed_read`, `read_typed_tensor`, `read_i64`, or
   `read_bool`, update learning rates in place with `set_lr(lr)` /
   `set_group_lr(group, lr)` (`lr >= 0.0`), scalar `.Data` leaves via
   `set_hyperparam(node, value)`, persistent `.State` buffers via
   `set_buffer(node, tensor)`, training mode via `train()` / `eval()`, Tensor
   Core precision via `set_math_mode(mode)`, and native extensions via
   `register_custom_op` (`CustomOpId`).
2. **Execution, GPU control flow & telemetry**: Run `forward()`,
   `forward_to(node)`, or `train_step()`. Subgraph control flow is supported
   directly on GPU via `Session` (`cond_eval_counts`, `while_last_iters`) or
   dedicated `GpuCondSession`, `GpuWhileSession`, and `GpuScanSession`. Inspect
   pool savings via `gpu.memory_stats()?` (`DeviceMemoryStats`) and measure
   per-step GPU latency via `gpu.profile()?` / `gpu.profile_to(node)?`
   (`DeviceProfileReport` with `top_slowest(k)` and `to_string()`).
3. **Download & cleanup**: `gpu.download(mut g)?` copies all parameters,
   persistent model `.State` buffers (e.g. `BatchNorm`), and optimizer state back
   into `g` atomically before checkpointing or CPU inference. Always close linear
   sessions with `defer Session.close(move gpu)`, or use the scoped RAII helpers
   `Session.with_open` / `Session.with_options` (and `Comm.with_init` for
   communicators).

### High-level GPU wrappers (`cuda/training/`)

- **`GpuTrainer`**: wires `heme.Trainer` (LR schedules, `ReduceOnPlateau`,
  `EarlyStopping`, `BestCheckpointTracker`, JSONL/CSV loggers,
  `TensorBoardWriter`, `ChromeTraceBuffer`) directly to any GPU or distributed
  runtime via `fit_session`, `fit_session_with_callbacks`,
  `fit_session_with_ema`, `fit_amp`, `fit_amp_with_callbacks`,
  `fit_distributed`/`fit_distributed_parallel`, `fit_zero1`/`fit_zero1_parallel`,
  `fit_zero2`/`fit_zero2_parallel`, `fit_fsdp`/`fit_fsdp_parallel`, and
  `fit_pipeline`/`fit_pipeline_parallel`.
- **Eager GPU autograd (`GpuDevice`, `GpuTensor`, `GpuTape`, `GpuSgd`, `GpuAdam`)**:
  define-by-run GPU execution without pre-building a static `Graph`. Create a
  `GpuDevice` (`new`, `with_options`, `info`), upload tensors into `GpuTensor`
  (`from_tensor`, `from_typed`, `zeros`, `ones`, `scalar`, `to_tensor`,
  `to_typed`), record ops on `GpuTape` (`var`, `const_var`, `no_grad`, `detach`,
  elementwise, `matmul`, `reshape`/`broadcast_to`/`permute`/`transpose`/`slice`/
  `narrow`/`concat`, reductions, `softmax`/`log_softmax`, `layer_norm`,
  `rms_norm`, `conv2d`, `attention`, `mse`, `cross_entropy`,
  `cross_entropy_indices`), differentiate via `tape.backward(loss)?`
  (`GpuTapeGrads`), and step parameters on device with `GpuSgd` or `GpuAdam`.
- **`GpuAmpTrainer`**: wraps `heme.AmpTrainer` + `heme.GradScaler` on device
  (`open`, `open_groups`, `from_session`, `step` -> `AmpStepOutcome`,
  `applied_steps`, `skipped_steps`, `current_scale`, `download`). Updates the
  loss-scale leaf via `set_hyperparam` without rebuilding CUDA Graphs and catches
  `Error.NonFinite` atomically to back off the scale.
- **`GpuEma`**: maintains exponential moving average shadow weights for a
  `Session` (`new`, `new_for_params`, `update`, `update_with_decay`, `apply_to`,
  `restore`, `shadow_values`).
- **`GpuMultiStep`**: binds a `heme.MultiOptimizerStep` to a `Session` (`new`,
  `step` via `train_subset`, `set_lr`, `set_group_lr`, `download(s, mut g)`)
  for alternating multi-objective training (GANs, actor-critic) on GPU.
- **`DynamicSession`**: LRU-bounded cache of compiled native sessions keyed by
  input shape signatures (`new`, `empty`, `run`, `run_with`, `cache_hits`,
  `cache_misses`, `cached_shapes`, `clear`, `close`) for variable batch sizes
  and sequence lengths on GPU.

## Pluggable HAL and distributed training

### Hardware Abstraction Layer (`HalRegistry`)

Any shared library exporting `heme_backend_v1` with `HemeApi.abi == 4` can be
probed and opened through `cuda/hal.blood` (`DeviceKind.{Cuda, Rocm, Metal, Vulkan, Reference}`):

- `device_count(path)?`, `device_info(path, device)?`, and `probe_devices(path)?`
  query `DeviceInfo { ordinal, kind, name, memory_bytes, compute_major, compute_minor }`.
- `HalRegistry` maps logical labels to trusted shared library paths (`register`,
  `path_for`, `entries`, `probe`, `open`).

### Multi-node `ProcessGroup` and collectives

- **`ProcessGroup`** (`cuda/distributed/process_group.blood`) and low-level
  **`CommId` / `Comm`** (`cuda/session.blood`) expose single-node
  (`ProcessGroup.local`, `local_with_bucket_bytes`) and multi-node
  (`CommId.generate`, `ProcessGroup.bootstrap`, `bootstrap_with_bucket_bytes`)
  collectives across NCCL, RCCL, Metal, Vulkan, and Reference backends:
  `allreduce` (`CollectiveOp.{Sum, Mean, Max, Min}`), `broadcast`, `allgather`,
  `reduce_scatter`, `alltoall`, and P2P `send`/`recv` (plus `*_sessions` and
  `send_local`/`recv_local`) with configurable gradient bucket sizes
  (`bucket_bytes`/`set_bucket_bytes`).

### Data Parallelism, ZeRO-1, ZeRO-2, and ZeRO-3 (`FsdpSession`)

- **Data-parallel `DistributedSession`**:
  - `DistributedSession.open_grad_allreduce` / `open_grad_allreduce_bucketed`
    runs in `DistributedMode.GradAllReduce`: computes per-replica gradients
    (automatically honoring `checkpoint_segment`), AllReduces gradients across
    replicas in buckets via device collectives (NCCL/RCCL/Metal/Vulkan or host
    `f64` fallback), applies exact synchronized optimizer updates, and syncs
    auxiliary `.State` buffers (e.g. `BatchNorm`).
  - `DistributedSession.open` runs in `DistributedMode.ModelAverage`, averaging
    parameters, buffers, and optimizer state after local steps.
  - Supports `train_step_parallel()`, `forward_shards_parallel(output)`
    (`needs { std.tasks.Tasks }`), `assign_shards`, `assign_index_shards`,
    `assign_all`, `set_lr`, `set_group_lr`, `set_hyperparam`, `train`/`eval`,
    `set_math_mode`, `read_replica`, and `download(mut g)`.
- **ZeRO Stage 1 (`Zero1DistributedSession`)**: shards optimizer state
  round-robin across `W` devices (`1/W` optimizer state per rank,
  `owned_param_count(rank)`), reduce-scatters gradients, steps owned parameters
  (`train_step` / `train_step_parallel`), AllGathers updated weights and buffers,
  and rejects non-finite updates atomically.
- **ZeRO Stage 2 (`Zero2DistributedSession`)**: shards both optimizer state and
  gradients across ranks (`owned_param_count`, `owned_grad_bytes`,
  `owned_opt_bytes`, `memory_stats`), executing ReduceScatter gradient sharding
  and sharded optimizer updates (`forward_shards`/`_parallel`,
  `train_step`/`_parallel`, `download`).
- **ZeRO Stage 3 / FSDP (`FsdpSession`)**: shards parameters, gradients, and
  optimizer state across ranks (`open` or multi-unit `open_units` for
  layer-by-layer AllGather/free), exposing `owned_param_bytes`,
  `resident_param_bytes`, `peak_materialized_param_bytes`, `memory_stats`,
  `forward_shards`/`forward_units` + `_parallel`, `train_step`/
  `train_step_units` + `_parallel`, `read_param`/`read_unit_param`, and
  `download`/`download_units`.

### Tensor/Sequence, Ring Attention Context, Expert, and 1F1B Pipeline Parallelism

- **Tensor & Sequence Parallelism (`cuda/distributed/tensor_parallel.blood`)**:
  Megatron-style `ColumnParallelLinear` (column-sharded weights with optional
  output AllGather), `RowParallelLinear` (row-sharded weights with output
  AllReduce), `SequenceParallelNorm` (`LayerNorm`/`RmsNorm` across sequence
  shards), and end-to-end `TensorParallelSession` (`TpMlpConfig`, `TpWeights`,
  `TpGradients`, `open`, `open_with_norm_params`, `forward`, `backward`,
  `train_step`, `set_lr`, `reconstruct_weights`).
- **Context Parallelism — Ring Attention (`cuda/distributed/context_parallel.blood`)**:
  `RingAttentionSession` shards long sequences across devices and passes K/V
  chunks around a P2P ring (`ring_steps`, `chunk_size`, `has_p2p`,
  `p2p_transfers`) with exact online-softmax accumulation (`forward`,
  `forward_sharded`, `forward_parallel`).
- **Expert Parallelism (`cuda/distributed/expert_parallel.blood`)**:
  `ExpertParallelMoeSession` (`open_swiglu`, `open_mlp`, `from_moe_layer`,
  `experts_per_rank`) shards MoE experts across devices and dispatches/combines
  sparse routed tokens via AllToAll (`forward`, `forward_with_stats` ->
  `EpMoeStats`, `forward_parallel`).
- **Pipeline Parallelism (`cuda/distributed/pipeline.blood`)**:
  `PipelineSession` (`open`, `open_with_schedule`, `set_schedule`) places 2+
  stages (`PipelineStageSpec`, `PipelineFinalStageSpec`) across devices with
  three schedules — `PipelineSchedule.GPipe`, `PipelineSchedule.OneFOneB`
  (bounding per-stage in-flight activations to `S - k`), and
  `PipelineSchedule.Interleaved1F1B { virtual_chunks }` — supporting concurrent
  stage overlap (`train_step_parallel`), P2P inter-stage transfers
  (`p2p_transfers`, `overlap_waves`, `peak_in_flight_activations`,
  `stage_peak_activations`), atomic cross-stage finiteness validation,
  `set_lr`, `train`/`eval`, `read_stage_param`, and `download`.

## Diagnostics

| Result | What to check |
| --- | --- |
| `Load` | Check the shared library path and `ldd build/libheme_cuda.so`. The CUDA demo exits with code 2. |
| `IncompatibleBackend` | Rebuild from the same Heme version (`HEME_ABI == 4`) as the Blood packages. |
| `NoDevice` | Check the driver, visible devices and ordinal. The demo and comparison executable exit with code 3. |
| `RankLimit` or `InvalidPlan` | Check tensor rank (`<= 16`), layout, dtype compatibility, and matrix dimensions (`<= INT_MAX`). |
| `Allocation` | Check available GPU memory and batch size, or enable `enable_buffer_pool`. |
| `NonFinite` | The objective or proposed state contained an infinity or NaN. The update was rejected atomically. |
| `Blas` or `Runtime(code)` | Check the toolkit, architecture and driver. Positive runtime codes use NVIDIA's CUDA error numbers. |

## What the tests cover

- `make test-native` loads the C++17 ABI v4 reference library (4 virtual
  devices), runs `abi-v4-test` (native dtypes, `HE_CAST`, `HE_QMATMUL`,
  `HE_CONV3D`, `HE_GROUPED_GEMM`, `HE_PAGED_ATTN`, `HE_CUSTOM`, local and
  multi-rank collectives) and `gemm-test`, and verifies `examples/parity.blood`
  alongside `blood test --release` tests for `GpuTrainer`, `GpuTape`,
  `GpuAmpTrainer`/`GpuEma`/`GpuMultiStep`/`DynamicSession`, `HalRegistry`,
  `ProcessGroup`, `DistributedSession`, `Zero1`/`Zero2DistributedSession`,
  `FsdpSession`, `TensorParallelSession`, `RingAttentionSession`,
  `ExpertParallelMoeSession`, and `PipelineSession`.
- `make test-kernels` runs the CUDA kernel bodies (elementwise, vectorized
  broadcast, indexing/structural/RNG, tiled transpose, casts/FP8/dequant,
  quantized GEMM, Conv3d, MoE grouped GEMM, register-tiled & WMMA/varlen
  FlashAttention fwd/bwd, PagedAttention, Implicit GEMM Conv2d, LayerNorm/RMSNorm,
  fused optimizers, warp/two-stage/strided reductions, log-softmax, finiteness)
  with synchronized C++20 host threads across 32, 64, 128 and 256 lanes.
- `make test-sanitizers` runs Blood VM/guard/ASan/UBSan/TSan and native GCC &
  Clang ASan/UBSan/TSan lanes.
- `make check-cuda` compiles `backends/cuda/backend.cu` for `sm_75`, `sm_80`,
  `sm_89`, `sm_90` and `sm_120` with `-Werror` and verifies `heme_backend_v1`
  exports all **156 kernels** with zero stack frames and zero register spills.
- `make test-cuda`, `make test-metal`, `make test-rocm`, and `make test-vulkan`
  build the target native library and run the [CPU–GPU parity suite](https://github.com/Cameron-Lyons/heme/blob/main/examples/parity.blood) on real hardware
  (with `make test-vulkan` also running `vulkan-v4-test` directly against
  `build/libheme_reference.so`, and both it and `make test-metal` running
  `abi-v4-test`).
