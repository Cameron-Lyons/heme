# GPU & HAL execution

Heme's optional `heme.cuda` package executes a Blood `Graph` on one or more GPUs
through any pluggable native shared library implementing **C ABI v3**
(`HEME_ABI == 3`):

- **NVIDIA CUDA** (`build/libheme_cuda.so`): cuBLAS / cuBLASLt Tensor Cores,
  4-stream CUDA Graph replay, zero-spill kernel fusion, pinned host staging, and
  optional NCCL AllReduce.
- **Apple Metal + MPS** (`build/libheme_metal.dylib`): Apple Silicon / macOS
  Metal compute + MetalPerformanceShaders (FP32, FP16, and BF16-rounded GEMM).
- **AMD ROCm** (`build/libheme_rocm.so`): HIP compute kernels + rocBLAS GEMM +
  optional RCCL AllReduce.
- **Vulkan 1.1 compute** (`build/libheme_vulkan.so`): portable SPIR-V compute
  shaders across NVIDIA, AMD, Intel, and software Vulkan devices.
- **Host reference backend** (`build/libheme_reference.so`): 4-virtual-device
  C++17 reference implementation for CI conformance and distributed tests.

A `Session` uploads leaves once and replays the schedule for each batch.
Reshaping and detaching alias the source buffer with zero allocation or copy.
The derivative and optimizer operations come from the same Blood `Graph` as CPU.

## Precision modes and CUDA kernels

Matrix products use cuBLAS / cuBLASLt (or MPS / rocBLAS / Vulkan GEMM) with
configurable precision via `MathMode`:

- `MathMode.PedanticF32` (default): strict IEEE-754 FP32 math.
- `MathMode.Tf32`: TF32 Tensor Cores on Ampere+ (`cc >= 8.0`), falling back to
  FP32 on Turing (`sm_75`).
- `MathMode.Fp16`: FP16 mixed-precision Tensor Core operands with FP32
  accumulation.
- `MathMode.Bf16`: BF16 mixed-precision Tensor Core operands with FP32
  accumulation (Ampere+ on CUDA; BF16-rounded operands with FP32 accumulation on
  Metal MPS).

cuBLASLt supports zero-copy transpose flags (`TransA`/`TransB`), batched
`AᵀB + sum` contractions, `matmul + transpose` fusion, and hardware `BIAS` /
`RELU_BIAS` epilogues. Contiguous batches use strided batched GEMM, and shared
right-hand weights stack rows into one product.

Custom CUDA kernels cover the full ABI v3 instruction set — unary, binary,
comparison, broadcast, permutation, reductions (`sum`, `mean`, `max`, `min`,
`prod`, `argmax`, `argmin`), log-softmax, normalization, attention, sliding
windows (`unfold`/`fold`), ternary `select`, structural (`slice`, `concat`,
`pad`), indexing (`gather`, `scatter_add`, `index_select`, `index_add`,
`topk_indices`), and deterministic counter-based `rand_uniform`:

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
- **Zero-spill kernel fusion** (112 kernels verified at 0 stack / 0 spills across
  `sm_75`–`sm_120`):
  - **FlashAttention forward & backward**: supports head dimensions up to
    `Dh = 128`, GQA/MQA head-group broadcasting without K/V materialization,
    interleaved `[B, T, H, Dh]` head layout, and tiled `dQ` / `dK` / `dV`
    backward recomputation with zero $O(T^2)$ score allocation.
  - **Implicit GEMM Conv2d**: fuses `Unfold -> Matmul [+ Bias]` directly over
    NHWC inputs without materializing the unfolded patch matrix.
  - **Norms & activations**: full LayerNorm forward & parallel 2-kernel backward,
    full RMSNorm forward & parallel 2-kernel backward, fused softmax forward &
    zero-`exp` backward, and vectorized 2D row bias + GELU / SiLU epilogues.
  - **Fused optimizers**: multi-tensor Adam/AdamW (up to 16 parameters +
    bias-correction powers in one launch), AMSGrad, Lion, RMSprop (standard,
    centered, momentum), Adagrad, SGD/momentum, and whole-graph 2-layer ReLU
    MLP + MSE + Adam/AdamW.
  - **Reductions & layout**: `float4` loads, double-single (`DS`) accumulators
    with exact `double` overflow fallback, warp-shuffle / two-stage reductions,
    `32×32` shared-memory tiled transposes, and double-transpose cancellation.

## Backend layout

| Path | Role |
| --- | --- |
| `cuda/api.h` | Versioned C ABI v3 (`HemeStatus`, `HemeMathMode`, `HemeDeviceKind`, `HemePadMode`, `HemeOp`, `HemeSpec`, `HemeSessionOptions`, `HemeDeviceInfo`, `HemeMemoryStats`, `HemeApi`) |
| `cuda/bridge.c` | C11 `dlopen`/`dlsym` bridge checking ABI version (`HEME_ABI == 3`) and `HemeSpec` size |
| `cuda/abi.blood` | `Error`, `MathMode`, `SessionOptions`, ABI v3 constants mirroring `api.h`, `Spec`, and `extern service Native` |
| `cuda/hal.blood` | Pluggable HAL discovery (`DeviceKind`, `DeviceInfo`, `device_count`, `device_info`, `probe_devices`, `HalRegistry`) |
| `cuda/plan.blood` | Physical slot assignment, reshape aliasing, prefix tracking, and op/name labels |
| `cuda/lower.blood` | `Step` to `HemeSpec` lowering with contiguous axis merging across all ABI v3 ops |
| `cuda/session.blood` | Linear `Session` API (`open`, `open_with`, `open_hal`, `set_math_mode`, `set_lr`, `set_group_lr`, `set_hyperparam`, `set_buffer`, `train`, `eval`, `forward`, `forward_to`, `train_step`, `assign`, `assign_indices`, `read`, `memory_stats`, `profile`, `profile_to`, `download`) |
| `cuda/training/` | High-level GPU wrappers: `amp.blood` (`GpuAmpTrainer`), `ema.blood` (`GpuEma`), `multistep.blood` (`GpuMultiStep`), and `dynamic.blood` (`DynamicSession`) |
| `cuda/distributed/` | Multi-device orchestration: `collective.blood`, `data_parallel.blood` (`DistributedSession`), `zero1.blood` (`Zero1DistributedSession`), and `pipeline.blood` (`PipelineSession`) |
| `backends/common/` | Shared C++17 runtime (`engine.hpp`, `math.hpp`, `pool.hpp`) reused across all native backends |
| `backends/cuda/` | NVIDIA CUDA runtime (`backend.cu`, `gemm.hpp`, `gemm_lt.cuh`, `nccl.cuh`, `launch.cuh`, `dag.cuh`, `graph_cache.hpp`, `fusion/*.cuh`, `kernels/*.cuh`) |
| `backends/metal/` | Apple Metal + MPS backend (`backend.mm`, `kernels.metal`) |
| `backends/rocm/` | AMD ROCm HIP + rocBLAS (+ optional RCCL) backend (`backend.hip`) |
| `backends/vulkan/` | Vulkan 1.1 compute backend (`backend.cpp`, `vk_abi.h`, `shaders/*.comp` + `common.glsl`) |
| `backends/tests/` | Host-only ABI v3 `reference.cpp`, `gemm.cpp`, and synchronized C++20 `kernels.cpp` |

## Build and run on Linux

Use a compatible NVIDIA GPU and driver, a host C++ compiler, and the CUDA
toolkit including `nvcc` and cuBLAS. The default target is `sm_75`.

```sh
make cuda
blood run demo.cuda.main
make test-cuda
```

Select another compiler, architecture, or enable NCCL device-to-device AllReduce:

```sh
make -B cuda NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_89 USE_NCCL=1
```

If you have `uv` and no system toolkit, `make cuda-toolkit` installs NVIDIA's
CUDA 13 compiler, runtime, headers and cuBLAS wheels under
`~/.cache/heme/cuda-tools`. The Makefile finds this installation when `nvcc` is
absent from `PATH`. An NVIDIA driver is still required for GPU execution.

## Other HAL backends: Metal, ROCm, and Vulkan

All non-CUDA backends implement the same ABI v3 `heme_backend_v1` entry point
and open transparently through `Session.open_hal` or `HalRegistry`:

- **Apple Metal + MPS (macOS)**:
  ```sh
  make metal        # builds build/libheme_metal.dylib (verified on macos-arm64 CI)
  make test-metal   # runs CPU–GPU parity on Apple GPU
  ```
  Batches each schedule into a single `MTLCommandBuffer`, supports dead-slot
  elision, fuses LayerNorm, RMSNorm, Softmax, Adam/AdamW, and SGD in Metal
  compute shaders, and dispatches MPS GEMM across FP32, FP16, and BF16-rounded
  FP32 accumulation.
- **AMD ROCm (HIP + rocBLAS)**:
  ```sh
  make rocm         # builds build/libheme_rocm.so (pass USE_RCCL=1 for RCCL)
  make test-rocm    # runs CPU–GPU parity on AMD GPU
  ```
  Shares `backends/common/engine.hpp` and `pool.hpp`, dispatches rocBLAS GEMM with
  `PedanticF32`/`Tf32`/`Fp16`/`Bf16` modes, and optionally hooks RCCL for
  device-to-device AllReduce.
- **Vulkan 1.1 compute (cross-vendor)**:
  ```sh
  make vulkan       # compiles GLSL -> SPIR-V via glslc and builds build/libheme_vulkan.so
  make test-vulkan  # runs CPU–GPU parity on any Vulkan 1.1+ GPU
  ```
  Embeds compiled SPIR-V shaders covering all ABI v3 ops (elementwise,
  structural, reductions, log-softmax, indexing, tiled GEMM, and validation).

## Use in another Blood project

Add both packages from the same version. The CPU package needs no FFI grant.
The `heme.cuda` package builds `bridge.c` and requires explicit FFI permission.

```sh
blood pkg add github:Cameron-Lyons/heme@v0.1.1 --path heme
blood pkg add github:Cameron-Lyons/heme@v0.1.1 --path cuda --name heme.cuda --allow-ffi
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

1. **Snapshot & updates**: Build the graph and call `backward` or `minimize`
   before opening `Session`. Update inputs with `assign` / `assign_indices`,
   learning rates in place with `set_lr(lr)` / `set_group_lr(group, lr)`
   (accepting non-negative `lr >= 0.0`, including `0.0` during linear warmup),
   scalar `.Data` leaves via `set_hyperparam(node, value)`, persistent `.State`
   buffers via `set_buffer(node, tensor)`, training mode via `train()` /
   `eval()`, and Tensor Core precision via `set_math_mode(mode)`.
2. **Execution & telemetry**: Run `forward()`, `forward_to(node)`, or
   `train_step()`. Inspect pool savings via `gpu.memory_stats()?`
   (`DeviceMemoryStats { total_slots, dedicated_bytes, pooled_arena_bytes, peak_bytes, saved_bytes }`)
   and measure per-step GPU latency via `gpu.profile()?` / `gpu.profile_to(node)?`
   (`DeviceProfileReport` with `top_slowest(k)` and `to_string()`).
3. **Download & cleanup**: `gpu.download(mut g)?` copies all parameters,
   persistent model `.State` buffers (e.g. `BatchNorm`), and optimizer state back
   into `g` atomically before checkpointing or CPU inference. Always close linear
   sessions with `defer Session.close(move gpu)`.

### High-level GPU wrappers (`cuda/training/`)

- **`GpuAmpTrainer`**: wraps `heme.AmpTrainer` + `heme.GradScaler` on device
  (`open`, `open_groups`, `from_session`, `step` -> `AmpStepOutcome`,
  `applied_steps`, `skipped_steps`, `current_scale`, `download`). Updates the
  loss-scale leaf via `set_hyperparam` without rebuilding CUDA Graphs and catches
  `Error.NonFinite` atomically to back off the scale.
- **`GpuEma`**: maintains exponential moving average shadow weights for a
  `Session` (`new`, `new_for_params`, `update`, `update_with_decay`, `apply_to`,
  `restore`, `shadow_values`).
- **`GpuMultiStep`**: binds a `heme.MultiOptimizerStep` to a `Session` (`new`,
  `step` via ABI v3 `train_subset`, `set_lr`, `set_group_lr`, `download(s, mut g)`)
  for alternating multi-objective training (GANs, actor-critic) on GPU.
- **`DynamicSession`**: LRU-bounded cache of compiled native sessions keyed by
  input shape signatures (`new`, `empty`, `run`, `run_with`, `cache_hits`,
  `cache_misses`, `cached_shapes`, `clear`, `close`) for variable batch sizes
  and sequence lengths on GPU.

## Pluggable HAL and distributed training

### Hardware Abstraction Layer (`HalRegistry`)

Any shared library exporting `heme_backend_v1` with `HemeApi.abi == 3` can be
probed and opened through `cuda/hal.blood` (`DeviceKind.{Cuda, Rocm, Metal, Vulkan, Reference}`):

- `device_count(path)?`, `device_info(path, device)?`, and `probe_devices(path)?`
  query `DeviceInfo { ordinal, kind, name, memory_bytes, compute_major, compute_minor }`.
- `HalRegistry` maps logical labels to trusted shared library paths (`register`,
  `path_for`, `entries`, `probe`, `open`).

### `DistributedSession`, `Zero1DistributedSession`, and `PipelineSession`

- **Data-parallel `DistributedSession`**:
  - `DistributedSession.open_grad_allreduce(mut g, loss, opt, cfg, path, devices, opts)`
    runs in `DistributedMode.GradAllReduce`: computes per-replica gradients
    (automatically honoring `checkpoint_segment`), AllReduces gradients across
    replicas (via NCCL/RCCL when compiled with `USE_NCCL=1` / `USE_RCCL=1`,
    or host `f64` binary-tree AllReduce fallback), applies exact synchronized
    optimizer updates (exact parity for AdamW, Lion, Muon, etc.), and syncs
    auxiliary model buffers (e.g. `BatchNorm` running stats).
  - `DistributedSession.open(g, path, devices, opts)` runs in
    `DistributedMode.ModelAverage`, averaging parameters, buffers, and optimizer
    state after local steps.
  - Both modes support concurrent replica execution via `train_step_parallel()`
    and `forward_shards_parallel(output)` (`needs { std.tasks.Tasks }`), plus
    `assign_shards`, `assign_index_shards`, `assign_all`, `set_lr`,
    `set_group_lr`, `set_hyperparam`, `train`/`eval`, `set_math_mode`,
    `read_replica`, and `download(mut g)`.
- **ZeRO Stage 1 (`Zero1DistributedSession`)**:
  `Zero1DistributedSession.open(mut g, loss, opt, cfg, path, devices, opts)`
  shards optimizer state round-robin across `W` devices (`1/W` optimizer state
  per rank, queried via `owned_param_count(rank)`), reduce-scatters gradients to
  owning ranks, runs sharded optimizer updates (sequential `train_step()` or
  concurrent `train_step_parallel()`), AllGathers updated weights and auxiliary
  buffers, and rejects non-finite gradients atomically across all ranks.
- **GPipe pipeline parallelism (`PipelineSession`)**:
  `PipelineSession.open(mut inter_graphs, inter_specs, mut final_graph, final_spec, opt, cfg, path, devices, opts)`
  places 2+ sequential model stages across distinct devices (`PipelineStageSpec`,
  `PipelineFinalStageSpec`), executes micro-batch forward fill (`forward`) and
  reverse-stage backward drain with gradient accumulation (`train_step`), checks
  finiteness atomically across all stages, and exposes `set_lr`, `train`/`eval`,
  and `read_stage_param`.

## Diagnostics

| Result | What to check |
| --- | --- |
| `Load` | Check the shared library path and `ldd build/libheme_cuda.so`. The CUDA demo exits with code 2. |
| `IncompatibleBackend` | Rebuild from the same Heme version (`HEME_ABI == 3`) as the Blood packages. |
| `NoDevice` | Check the driver, visible devices and ordinal. The demo and comparison executable exit with code 3. |
| `RankLimit` or `InvalidPlan` | Check tensor rank (`<= 16`), layout and matrix dimensions (`<= INT_MAX`). |
| `Allocation` | Check available GPU memory and batch size, or enable `enable_buffer_pool`. |
| `NonFinite` | The objective or proposed state contained an infinity or NaN. The update was rejected atomically. |
| `Blas` or `Runtime(code)` | Check the toolkit, architecture and driver. Positive runtime codes use NVIDIA's CUDA error numbers. |

## What the tests cover

- `make test-native` loads the C++17 ABI v3 reference library (4 virtual devices)
  and verifies all ops, buffer pooling, telemetry, `GpuAmpTrainer`/`GpuEma`/
  `GpuMultiStep`/`DynamicSession`, HAL discovery, `DistributedSession`
  (`GradAllReduce` + `ModelAverage` + parallel `Tasks`), `Zero1DistributedSession`,
  `PipelineSession`, and cuBLAS host layout checks.
- `make test-kernels` runs the CUDA kernel bodies (elementwise, vectorized
  broadcast, indexing/structural/RNG, tiled transpose, FlashAttention fwd/bwd,
  Implicit GEMM Conv2d, LayerNorm/RMSNorm, fused optimizers, warp/two-stage/
  strided reductions, log-softmax, finiteness) with synchronized C++20 host
  threads across 32, 64, 128 and 256 lanes.
- `make test-sanitizers` runs Blood VM/guard/ASan/UBSan/TSan and native GCC &
  Clang ASan/UBSan/TSan lanes.
- `make check-cuda` compiles `backends/cuda/backend.cu` for `sm_75`, `sm_80`,
  `sm_89`, `sm_90` and `sm_120` with `-Werror` and verifies `heme_backend_v1`
  exports all 112 kernels with zero stack frames and zero register spills.
- `make test-cuda`, `make test-metal`, `make test-rocm`, and `make test-vulkan`
  run the [CPU–GPU parity suite](../examples/parity.blood) on real hardware.
