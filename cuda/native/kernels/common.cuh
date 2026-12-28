#pragma once

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <math_constants.h>
#endif
#include "../math.hpp"
#include <type_traits>

namespace heme {

constexpr unsigned block_size = 256;
constexpr unsigned warp_size = 32;
constexpr unsigned max_warps = block_size / warp_size;
constexpr unsigned max_reduce_rows = 32;
constexpr unsigned max_reduce_parts = 256;

#ifdef __CUDACC__
constexpr unsigned scratch_size = max_warps;
#else
constexpr unsigned scratch_size = block_size;
#endif

// With enough independent rows, smaller blocks spend less time at barriers.
// Keep the full block for small grids, long reductions and wide-over-tall shapes.
inline unsigned row_threads(uint64_t rows, uint64_t cols) {
    if (rows < 512 || cols > 1024 || cols > rows) return block_size;
    return cols <= 128 ? 32 : 128;
}

inline unsigned grid_size(uint64_t n) {
    return static_cast<unsigned>(n < 65535 ? n : 65535);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool aligned16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

template <typename T, bool maximum>
__device__ inline T combine_pair(T a, T b) {
    if constexpr (maximum) {
        if constexpr (std::is_same_v<T, float>) return fmaxf(a, b);
        else return fmax(a, b);
    }
    return a + b;
}

// One block per logical row. blockDim.x must be a power-of-two multiple of 32
// (32, 64, 128, or 256) and at most block_size. All threads must participate.
template <typename T, bool maximum>
__device__ T combine_block(T value, T *scratch) {
#ifdef __CUDACC__
    for (unsigned n = warp_size / 2; n; n >>= 1)
        value = combine_pair<T, maximum>(value, __shfl_xor_sync(0xffffffffu, value, n));
    if (blockDim.x == warp_size) return value;
    const unsigned lane = threadIdx.x & (warp_size - 1);
    const unsigned warp = threadIdx.x / warp_size;
    const unsigned warps = blockDim.x / warp_size;
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        T v = lane < warps ? scratch[lane] : T(0);
        for (unsigned n = warps / 2; n; n >>= 1)
            v = combine_pair<T, maximum>(v, __shfl_xor_sync(0xffffffffu, v, n));
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
#else
    const unsigned t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (unsigned n = blockDim.x / 2; n; n >>= 1) {
        if (t < n) scratch[t] = combine_pair<T, maximum>(scratch[t], scratch[t + n]);
        __syncthreads();
    }
    const T result = scratch[0];
    __syncthreads();
    return result;
#endif
}

} // namespace heme
