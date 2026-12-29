# CUDA execution

Heme's optional `heme.cuda` package runs a Blood graph on one or more NVIDIA
GPUs (or any pluggable HAL shared library implementing C ABI v2). A session
uploads the leaves and replays the same operations for each batch. Reshaping
and detaching share the source buffer without a device allocation or copy. They
retain their own shapes and stay read-only.

Matrix products use cuBLAS and cuBLASLt with configurable precision via
`MathMode`:

- `MathMode.PedanticF32` (default): strict FP32 math
  (`CUBLAS_PEDANTIC_MATH` / `CUBLAS_COMPUTE_32F_PEDANTIC`).
- `MathMode.Tf32`: TF32 Tensor Cores (`CUBLAS_COMPUTE_32F_FAST_TF32`) on
  Ampere+ (`cc >= 8.0`), automatically falling back to FP32 on Turing (`sm_75`).
- `MathMode.Fp16`: FP16 mixed-precision Tensor Core operands (`CUDA_R_16F`)
  with FP32 accumulation (`CUBLAS_COMPUTE_32F`).
- `MathMode.Bf16`: BF16 mixed-precision Tensor Core operands (`CUDA_R_16BF`)
  with FP32 accumulation on Ampere+ (`cc >= 8.0`), falling back to FP32 on
  Turing.

cuBLASLt supports zero-copy transpose flags (`TransA`/`TransB`), batched
`AᵀB + sum` contractions, `matmul + transpose` fusion, and hardware `BIAS` /
`RELU_BIAS` epilogues when intermediate outputs are dead. Pairs of contiguous
batches use one strided call. With shared right-hand weights, Heme stacks the
rows into a single matrix product. Mixed broadcasts use individual products.

Custom CUDA kernels cover the complete ABI v2 graph instruction set — extended
unary/binary/comparison ops, broadcasts, permutations, reductions (`sum`,
`mean`, `max`, `min`, `prod`, `argmax`, `argmin`), log-softmax, normalization,
attention, sliding windows (`unfold`/`fold`), ternary `select`, structural ops
(`slice`, `concat`, `pad`), indexing (`gather`, `scatter_add`, `index_select`,
`index_add`, `topk_indices`), and deterministic counter-based `rand_uniform`:

- **Multi-stream CUDA Graph replay**: after warming each forward prefix or
  two-phase training step once, Heme captures a 4-stream fork-join DAG
  (including cuBLAS/cuBLASLt calls, finiteness checks and zero-copy mapped
  host validation writes) and replays it with a single `cudaGraphLaunch`,
  falling back eagerly if capture is unsupported. Forward passes elide dead
  internal intermediates while materializing all graph sinks, lazily
  re-evaluating the full prefix on demand if a caller reads an elided internal
  node.
- **Opt-in device buffer pooling**: passing
  `SessionOptions { enable_buffer_pool: true }` enables lifetime live-interval
  analysis (`cuda/native/pool.hpp`) that packs non-overlapping intermediate
  activations into a single 256-byte-aligned coalescing device arena, while
  keeping leaves, update endpoints, the training objective, and graph sinks
  pinned.
- **Zero-spill kernel fusion**: full 9-op LayerNorm forward and parallel
  2-kernel LayerNorm backward (`d_gamma`/`d_beta` + `d_x`), softmax
  (`scale + mask + log_softmax + exp`) and zero-`exp` softmax backward,
  long-sequence FlashAttention forward (`Tk >= 256`, reading/writing
  interleaved `[B, T, H, Dh]` heads directly), multi-tensor Adam / AdamW (up
  to 16 parameters + bias-correction powers in one launch), whole-graph 2-layer
  ReLU MLP + MSE + Adam/AdamW training, fused MSE forward+backward, ReLU
  backward, SGD updates, `bias + permute_0213`, chained leading-axis reductions,
  2D broadcast + unary chains and dead-intermediate elementwise pairs fuse into
  dedicated register-resident kernels.
- **Reductions and memory layout**: contiguous reductions use `float4` loads,
  4-way ILP FP32 double-single (`DS`) accumulators with exact `double` overflow
  fallback, zero-barrier warp/sub-warp reductions, warp-shuffle block combines
  and two-stage parallel reductions for wide scalar sums/means; strided
  reductions use multi-block vectorized `float4` and coalesced 1D/2D column
  kernels; batched 2D transposes use `32×32` shared-memory tiles; `[0, 2, 1, 3]`
  head permutations and `unfold`/`fold` windows use dedicated zero-division
  vectorized kernels; and double transposes are cancelled before dispatch.

The derivative and optimizer operations come from the same Blood graph as the
CPU path.

## Backend layout

| Path | Role |
| --- | --- |
| `cuda/abi.blood` | `Error`, `MathMode`, `SessionOptions`, ABI v2 constants mirroring `api.h`, `Spec`, and `extern service Native` |
| `cuda/plan.blood` | Physical slot assignment, reshape aliasing and prefix tracking |
| `cuda/lower.blood` | `Step` to `HemeSpec` lowering with contiguous axis merging across all ABI v2 ops |
| `cuda/session.blood` | Linear `Session` API (`open`, `open_with`, `open_hal`, `set_math_mode`, `set_lr`, `set_group_lr`, `train`, `eval`, `forward`, `forward_to`, `train_step`, `assign`, `assign_indices`, `read`, `download`) |
| `cuda/hal.blood` | Pluggable HAL discovery (`DeviceKind`, `DeviceInfo`, `device_count`, `device_info`, `probe_devices`, `HalRegistry`) |
| `cuda/distributed.blood` | Linear multi-device `DistributedSession` with per-replica sharding and tree AllReduce |
| `cuda/bridge.c` | C11 `dlopen`/`dlsym` bridge checking ABI version (`HEME_ABI == 2`) and `HemeSpec` size |
| `cuda/native/api.h` | Versioned C ABI v2 (`HemeStatus`, `HemeMathMode`, `HemeDeviceKind`, `HemePadMode`, `HemeOp`, `HemeSpec`, `HemeSessionOptions`, `HemeDeviceInfo`, `HemeApi`) |
| `cuda/native/math.hpp`, `engine.hpp`, `pool.hpp`, `gemm.hpp`, `gemm_lt.cuh` | Shared host/device math, plan validation, `Program<Runtime>` protocol, device arena planner, cuBLAS and multi-stream Tensor Core cuBLASLt dispatch |
| `cuda/native/kernels/` | Modular CUDA kernels (`common`, `elementwise`, `reduce`, `softmax`, `layernorm`, `attention`, `indexing`, `fused`, `mlp2`, `optimizer`) via `kernels.cuh` |
| `cuda/native/fusion/` | Schedule liveness/elision state, pattern predicates, and domain fusion passes (`layers`, `matmul`, `ops`, `optimizers`, `mlp2`) via `fusion.cuh` |
| `cuda/native/launch.cuh`, `dag.cuh`, `graph_cache.hpp` | Typed kernel launch wrappers, 4-stream fork-join DAG scheduler, and CUDA Graph replay cache |
| `cuda/native/backend.cu` | `Cuda` runtime lifecycle, single-op dispatch, schedule runner, device queries, and `heme_backend_v1` entry export (`abi = 2`) |
| `cuda/tests/` | Host-only `reference.cpp`, `gemm.cpp` and synchronized C++20 `kernels.cpp` |

## Build and run on Linux

Use a compatible NVIDIA GPU and driver, a host C++ compiler, and the CUDA
toolkit including `nvcc` and cuBLAS. The default target is `sm_75`. Select
your GPU's architecture with `CUDA_ARCH` if needed.

```sh
make cuda
blood run demo.cuda.main
make test-cuda
```

To select another installed compiler and architecture, force a rebuild.

```sh
make -B cuda NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_89
```

If you have `uv` and no system toolkit, `make cuda-toolkit` installs NVIDIA's
CUDA 13 compiler, runtime, headers and cuBLAS wheels under
`~/.cache/heme/cuda-tools`. The Makefile finds this installation when
`nvcc` is absent from `PATH`. This route still requires a host C++ compiler
and an NVIDIA driver for execution. The resulting shared library uses that
local toolkit path to find cuBLAS. Rebuild when moving to another machine.

## Use in another Blood project

Add both packages from the same version. The CPU package needs no FFI grant.
The CUDA package builds a small C loader and requires explicit FFI permission.

```sh
blood pkg add github:Cameron-Lyons/heme@v0.1.1 --path heme
blood pkg add github:Cameron-Lyons/heme@v0.1.1 --path cuda --name heme.cuda --allow-ffi
```

Build `build/libheme_cuda.so` from a matching checkout and pass its path
to `Session.open` or `Session.open_with`. Load only a trusted library. Native
code executes with the program's privileges. The path below is relative to the
process working directory.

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

## Ownership and transfers

1. Build the graph and call `backward` or `minimize` before opening the
   session. The session snapshots the schedule, current leaf values, registered
   learning-rate leaves, and training-mode leaf.
2. Change a batch with `gpu.assign(input, tensor)?` or
   `gpu.assign_indices(idx, index_tensor)?`. Update optimizer learning rates or
   `Dropout`/`BatchNorm` mode in place without rebuilding CUDA graphs via
   `gpu.set_lr(lr)?`, `gpu.set_group_lr(group, lr)?`, `gpu.train()?`, and
   `gpu.eval()?`. Switch Tensor Core math modes via `gpu.set_math_mode(mode)?`.
   A later `g.assign` on the host graph has no effect on the device.
3. Call `gpu.forward()?` for all results, `gpu.forward_to(node)?` for
   a prefix, or `gpu.train_step()?` for a complete training iteration.
   Training returns the pre-update loss and checks a device-side flag for
   invalid state before swapping parameter and optimizer buffers.
4. `gpu.read(node)?` transfers one owned tensor to the host. For a checkpoint,
   call `gpu.download(mut g)?` on the original graph to copy all parameters
   and optimizer state back, then call `g.checkpoint()?`. Inputs are separate.
5. Close the linear session with `defer`. It owns its device buffers, stream,
   cuBLAS handle and shared-library handle.

The backend uses `f32` storage, up to 16 axes and positive dimensions.
Matrix rows, columns and contraction lengths must fit a signed 32-bit cuBLAS
argument. Device memory must fit the recorded graph (or the pooled arena when
`enable_buffer_pool` is set), including gradients and optimizer history. Each
session selects the requested device on the calling thread. All session methods
complete their host transfers before returning.

## Pluggable HAL and multi-device training

### Hardware Abstraction Layer (`HalRegistry`)

Any shared library exporting `heme_backend_v1` with `HemeApi.abi == 2` can be
probed and opened through `cuda/hal.blood` (supporting `DeviceKind.Cuda`,
`.Rocm`, `.Metal`, `.Vulkan`, and `.Reference`):

- `device_count(path)?`, `device_info(path, device)?`, and
  `probe_devices(path)?` query `DeviceInfo { ordinal, kind, name, memory_bytes, compute_major, compute_minor }`.
- `HalRegistry` maps logical labels to trusted shared library paths
  (`register`, `path_for`, `entries`, `probe`, `open`), or pass a library path
  directly to `Session.open_hal`.

### Data-parallel `DistributedSession`

`DistributedSession.open(g, path, devices, options)?` opens one replicated
device session per distinct ordinal in `devices` and enforces linear cleanup
via `defer DistributedSession.close(move dist)`:

- Feed distinct mini-batch shards per device with `assign_shards` /
  `assign_index_shards` or broadcast identical tensors with `assign_all`.
- Evaluate all replicas with `forward_shards(output)?` or read one replica via
  `read_replica(replica, node)?`.
- `dist.train_step()?` executes a local training step on every replica,
  synchronizes all parameter and optimizer `.State` leaves across replicas via
  host-coordinated binary-tree `f64` AllReduce (mean), broadcasts the merged
  state back to every replica, and returns the mean scalar loss.
- Synchronize hyperparameters and modes across all replicas with `set_lr`,
  `set_group_lr`, `train`, `eval`, and `set_math_mode`, then pull converged
  state back to the host graph with `dist.download(mut g)?`.

## Diagnostics

| Result | What to check |
| --- | --- |
| `Load` | Check the shared library path and `ldd build/libheme_cuda.so`. The CUDA demo exits with code 2. |
| `IncompatibleBackend` | Rebuild from the same Heme version (`HEME_ABI == 2`) as the Blood packages. |
| `NoDevice` | Check the driver, visible devices and ordinal. The demo and comparison executable exit with code 3. |
| `RankLimit` or `InvalidPlan` | Check tensor rank, layout and matrix dimensions. |
| `Allocation` | Check available GPU memory and batch size, or enable `enable_buffer_pool`. |
| `NonFinite` | The objective or proposed state contained an infinity or NaN. The update was rejected. |
| `Blas` or `Runtime(code)` | Check the toolkit, architecture and driver. Positive runtime codes use NVIDIA's CUDA error numbers. |

## What the tests cover

- `make test-native` loads a C++17 ABI v2 reference library and checks the
  native interface across all ABI v2 ops, shape and stride translation,
  training, rejected updates, buffer pooling, HAL discovery, multi-device
  `DistributedSession` synchronization, transfers and reshape aliases against
  Blood. A column-major host substitute also checks cuBLAS arguments, dispatch
  counts and errors.
- `make test-kernels` runs the elementwise, vectorized flat/broadcast,
  indexing/structural/RNG, tiled transpose, fused optimizer/LayerNorm/attention,
  warp/block reduction, two-stage reduction, strided reduction, register-cached
  log-softmax and finiteness kernel bodies with synchronized C++20 host threads
  across 32, 64, 128 and 256 lanes.
- `make test-sanitizers` compiles and runs the C11 bridge, host reference
  backend, cuBLAS layout test and C++20 kernel tests under GCC and Clang
  ASan, UBSan and TSan alongside Blood's VM, guard and sanitizer lanes.
- `make check-cuda` compiles `cuda/native/backend.cu` for `sm_75`, `sm_80`,
  `sm_89`, `sm_90` and `sm_120` with `-Werror` and verifies `heme_backend_v1`
  is exported with zero stack frames and zero register spills across every
  kernel.
- `make test-cuda` runs the same [comparison program](../examples/parity.blood)
  as the native test with the CUDA library. Only this test covers GPU execution,
  the driver, cuBLAS and CUDA memory transfers. It fails if no device is usable.
