# CPU performance

Run `make bench` in the checkout. The [benchmarks](../examples/bench.blood)
build each graph and run it once before timing. They measure repeated CPU
execution with the default provider. The training case includes the loss,
reverse pass, Adam update and finite-value checks. Input generation,
compilation and checkpoint I/O are outside the timed loop.

## Local measurements

These are single-core timings in microseconds per iteration on an Intel
Core Ultra 5 325 running Linux x86-64 with Clang 23.1.7. Each entry is the
median of four pinned-core (`taskset -c 0`) run medians using 15 samples
(`blood bench --frozen --samples 15 --warmup-ms 75 --min-ms 10 --json`).

### Current (`main`, Blood 0.0.26)

| Workload | Median (µs) | p95 (µs) | Peak RSS |
| --- | ---: | ---: | ---: |
| Adam step, batch 32, 64 → 64 → 16 with ReLU | 59.71 | 61.55 | 2.8 MiB |
| Causal attention, 4 × 32 tokens, 64 features, 4 heads | 256.37 | 258.91 | 3.3 MiB |
| 3 × 3 convolution and weight gradient, 4 × 24 × 24 × 8, 16 filters | 389.10 | 398.32 | 5.0 MiB |
| Layer normalization, 256 × 256 | 160.95 | 164.09 | 3.8 MiB |
| Matrix product, 128 × 128 × 128 | 60.70 | 61.08 | 2.5 MiB |
| 16 batched products, 32 × 64 × 32 | 29.04 | 29.33 | 2.6 MiB |
| Bias addition, 512 × 256 plus 256 | 13.59 | 13.80 | 3.3 MiB |
| Transpose, 8 × 128 × 128 | 70.55 | 71.68 | 3.3 MiB |
| Unfold then fold, 4 × 24 × 24 × 8, padded 3 × 3 windows | 82.55 | 83.84 | 3.0 MiB |

### Historical comparison (`v0.1.0` vs `v0.1.1`, Blood 0.0.25)

Measured on the same machine with Blood 0.0.25 and Clang 23.1.7, alternating
the order of the two versions between runs with the same benchmark file.
Speedups use unrounded times.

| Workload | v0.1.0 (µs) | v0.1.1 (µs) | Speedup |
| --- | ---: | ---: | ---: |
| Adam step, batch 32, 64 → 64 → 16 with ReLU | 372.62 | 60.06 | 6.2× |
| Causal attention, 4 × 32 tokens, 64 features, 4 heads | 2,992.46 | 267.00 | 11.2× |
| 3 × 3 convolution and weight gradient, 4 × 24 × 24 × 8, 16 filters | 7,598.31 | 399.02 | 19.0× |
| Layer normalization, 256 × 256 | 1,777.16 | 162.76 | 10.9× |
| Matrix product, 128 × 128 × 128 | 1,602.56 | 62.31 | 25.7× |
| 16 batched products, 32 × 64 × 32 | 803.32 | 29.97 | 26.8× |
| Bias addition, 512 × 256 plus 256 | 810.17 | 13.66 | 59.3× |
| Transpose, 8 × 128 × 128 | 622.86 | 72.26 | 8.6× |
| Unfold then fold, 4 × 24 × 24 × 8, padded 3 × 3 windows | 3,168.25 | 84.86 | 37.3× |

The benchmark counters recorded zero heap allocations and zero buffer copies
in all nine warmed loops (enforced in CI by `make check-budgets`). Kernels
still read and write tensor data. Results depend on shapes, processor,
compiler and load. See the [CUDA guide](cuda.md) for testing on NVIDIA
hardware. The measurements above cover the CPU only.

## Reproduce the comparison

From a clone with both tags, run the following on Linux. Choose an available
core for `taskset`. The temporary directories isolate the two versions and
keep the current checkout untouched.

```sh
(
    set -eu
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    for version in v0.1.0 v0.1.1; do
        mkdir "$work/$version"
        git archive "$version" | tar -x -C "$work/$version"
        git show v0.1.1:examples/bench.blood > "$work/$version/examples/bench.blood"
        (cd "$work/$version" && blood pkg fetch)
    done
    for version in v0.1.0 v0.1.1 v0.1.1 v0.1.0 v0.1.0 v0.1.1 v0.1.1 v0.1.0; do
        echo "$version"
        (cd "$work/$version" && taskset -c 0 blood bench --samples 15 --warmup-ms 75 --min-ms 10)
    done
)
```

For a smaller run, use `blood bench -k matmul`. To record allocation counters
and individual samples, add `--save ./results.json`.

## Choosing the CPU path

- Use `Tensor.matmul` and `Graph.forward` for the built-in provider. It works
  in row-major order and accumulates each dot product in the original
  contraction order. Rows with 4–7 columns use four-lane SIMD. Wider rows
  use two eight-lane vectors per row and process up to four rows together.
  Narrower products use Blood's reference BLAS provider.
- To supply a different `blas.Blas` provider, call `Tensor.matmul_with` or
  `Graph.forward_with` inside its `provide` scope. These methods use the
  supplied provider for every product.
- Record the model and optimizer once. Replace inputs with `assign` and
  reuse the graph. For inference, `forward_to(logits)` skips the training
  suffix and avoids allocating its output buffers on a fresh CPU graph.
- Use `Graph.forward_pooled(outputs)` (and `Graph.memory_stats`) to minimize
  peak activation RAM on large graphs, `Graph.forward_parallel()` /
  `Graph.train_step_parallel()` / `Tensor.matmul_parallel` (with
  `std.tasks.Tasks`) to scale across CPU cores, and `Graph.profile()` /
  `Session.profile()` to measure per-step latency.
