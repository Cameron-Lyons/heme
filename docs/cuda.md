# CUDA execution

Heme's optional `heme.cuda` package runs a Blood graph on one NVIDIA GPU.
A session uploads the leaves and replays the same operations for each batch.
Reshaping and detaching share the source buffer without a device allocation
or copy. They retain their own shapes and stay read-only.

Matrix products use cuBLAS SGEMM. Pairs of contiguous batches use one
strided call. With shared right-hand weights, Heme stacks the rows into
a single matrix product. Mixed broadcasts use individual products.
CUDA kernels handle broadcasting, activations, permutations, reductions,
log-softmax and sliding windows. Heme combines contiguous axes before
launching the kernels. The derivative and optimizer operations come from
the same Blood graph as the CPU path.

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
to `Session.open`. Load only a trusted library. Native code executes with the
program's privileges. The path below is relative to the process working
directory.

```blood
namespace example

pub fn main() fails { heme.Error, heme.cuda.Error } {
    provide { heme.cuda.Native } {
        let g = heme.Graph.new()
        let x = g.input(heme.Tensor.new([2], [3.0, 4.0])?)
        let y = g.matmul(x, x)?
        let dx = g.backward(y)?.get(x)?

        let gpu = heme.cuda.Session.open(g, "./build/libheme_cuda.so", 0)?
        defer heme.cuda.Session.close(move gpu)
        gpu.forward()?
        assert gpu.read(y)?.item()? == 25.0
        assert gpu.read(dx)?.data().eq([6.0, 8.0])
    }
}
```

## Ownership and transfers

1. Build the graph and call `backward` or `minimize` before opening the
   session. The session snapshots the schedule and current leaf values.
2. Change a batch with `gpu.assign(input, tensor)?`. A later `g.assign`
   on the host graph has no effect on the device.
3. Call `gpu.forward()?` for all results, `gpu.forward_to(node)?` for
   a prefix, or `gpu.train_step()?` for a complete training iteration.
   Training returns the pre-update loss and checks a device-side flag for
   invalid state before swapping parameter and optimizer buffers.
4. `gpu.read(node)?` transfers one owned tensor to the host. For a checkpoint,
   call `gpu.download(mut g)?` on the original graph to copy all parameters
   and optimizer state back, then call `g.checkpoint()?`. Inputs are separate.
5. Close the linear session with `defer`. It owns its device buffers, stream,
   cuBLAS handle and shared-library handle.

The backend uses `f32` values, up to 16 axes and positive dimensions.
Matrix rows, columns and contraction lengths must fit a signed 32-bit cuBLAS
argument. Device memory must fit the recorded graph, including gradients and
optimizer history. Each session selects the requested device on the calling
thread. All session methods complete their host transfers before returning.

## Diagnostics

| Result | What to check |
| --- | --- |
| `Load` | Check the shared library path and `ldd build/libheme_cuda.so`. The CUDA demo exits with code 2. |
| `IncompatibleBackend` | Rebuild from the same Heme version as the Blood packages. |
| `NoDevice` | Check the driver, visible devices and ordinal. The demo and comparison executable exit with code 3. |
| `RankLimit` or `InvalidPlan` | Check tensor rank, layout and matrix dimensions. |
| `Allocation` | Check available GPU memory and batch size. |
| `NonFinite` | The objective or proposed state contained an infinity or NaN. The update was rejected. |
| `Blas` or `Runtime(code)` | Check the toolkit, architecture and driver. Positive runtime codes use NVIDIA's CUDA error numbers. |

## What the tests cover

- `make test-native` loads a C++17 test library and checks the native interface,
  shape and stride translation, training, rejected updates, transfers and
  reshape aliases across updates against Blood. A column-major host
  substitute also checks cuBLAS arguments, dispatch counts and errors.
- `make test-kernels` runs the elementwise, reduction, log-softmax and finiteness
  kernel bodies in a synchronized block of 256 C++20 host threads. It covers
  short and long rows and non-contiguous axes.
- `make test-cuda` runs the same [comparison program](../examples/parity.blood)
  as the native test with the CUDA library. Only this test covers GPU execution,
  the driver, cuBLAS and CUDA memory transfers. It fails if no device is usable.
