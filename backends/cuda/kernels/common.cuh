// Shared CUDA kernel constants, warp/block reduction primitives, and double-single math.
#pragma once

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#endif
#include "../../common/math.hpp"
#include <type_traits>

#ifdef __CUDACC__
#define HEME_FORCEINLINE __forceinline__
#else
#define HEME_FORCEINLINE inline
#endif

namespace heme {

constexpr unsigned block_size = 256;
constexpr unsigned warp_size = 32;
constexpr unsigned max_warps = block_size / warp_size;
constexpr unsigned max_reduce_rows = 32;
constexpr unsigned max_reduce_parts = 256;

struct HostValidation {
    int failed;
    float loss;
};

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

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool aligned8(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 7) == 0;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool aligned4(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 3) == 0;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
constexpr bool fast_fp64_arch = true;
#else
constexpr bool fast_fp64_arch = false;
#endif

// Fast exponential on device (~2 ULP, well within parity tolerance); exact expf on host.
__device__ inline float fast_expf(float x) {
#ifdef __CUDACC__
    return __expf(x);
#else
    return expf(x);
#endif
}

// Read-only cache loads for vectorized widths.
__device__ inline float4 ldg4(const float4 *p) {
#ifdef __CUDACC__
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ inline uint64_t ldg_u64(const uint64_t *p) {
#ifdef __CUDACC__
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ inline uint32_t ldg_u32(const uint32_t *p) {
#ifdef __CUDACC__
    return __ldg(p);
#else
    return *p;
#endif
}

// Hardware-accelerated 2x / 4x FP16 and BF16 pack/unpack helpers (device + host C++20 portable).
template <bool IsBf16>
__device__ HEME_FORCEINLINE uint32_t pack2_f16_bf16(float a, float b) {
#ifdef __CUDA_ARCH__
    if constexpr (!IsBf16) {
        const __half2 h2 = __floats2half2_rn(a, b);
        uint32_t u = 0;
        memcpy(&u, &h2, sizeof(u));
        return u;
    } else {
#if __CUDA_ARCH__ >= 800
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
        uint32_t u = 0;
        memcpy(&u, &b2, sizeof(u));
        return u;
#else
        return static_cast<uint32_t>(f32_to_bf16_rne(a)) |
               (static_cast<uint32_t>(f32_to_bf16_rne(b)) << 16);
#endif
    }
#else
    if constexpr (!IsBf16) {
        return static_cast<uint32_t>(f32_to_f16_rne(a)) |
               (static_cast<uint32_t>(f32_to_f16_rne(b)) << 16);
    } else {
        return static_cast<uint32_t>(f32_to_bf16_rne(a)) |
               (static_cast<uint32_t>(f32_to_bf16_rne(b)) << 16);
    }
#endif
}

template <bool IsBf16>
__device__ HEME_FORCEINLINE void unpack2_f16_bf16(uint32_t u, float &a, float &b) {
#ifdef __CUDA_ARCH__
    if constexpr (!IsBf16) {
        __half2 h2;
        memcpy(&h2, &u, sizeof(h2));
        const float2 f = __half22float2(h2);
        a = f.x;
        b = f.y;
        return;
    }
#endif
    const uint16_t lo = static_cast<uint16_t>(u & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(u >> 16);
    if constexpr (!IsBf16) {
        a = f16_to_f32(lo);
        b = f16_to_f32(hi);
    } else {
        a = bf16_to_f32(lo);
        b = bf16_to_f32(hi);
    }
}

template <bool IsBf16>
__device__ HEME_FORCEINLINE uint64_t pack4_f16_bf16(float4 v) {
    const uint32_t lo = pack2_f16_bf16<IsBf16>(v.x, v.y);
    const uint32_t hi = pack2_f16_bf16<IsBf16>(v.z, v.w);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

template <bool IsBf16>
__device__ HEME_FORCEINLINE float4 unpack4_f16_bf16(uint64_t u) {
    float4 v{};
    unpack2_f16_bf16<IsBf16>(static_cast<uint32_t>(u), v.x, v.y);
    unpack2_f16_bf16<IsBf16>(static_cast<uint32_t>(u >> 32), v.z, v.w);
    return v;
}

__device__ inline void device_fence() {
#ifdef __CUDACC__
    __threadfence();
#endif
}

// Double-single (48-bit mantissa) accumulator built strictly from FP32 ops.
// Eliminates 1/64-rate FP64 bottlenecks on T4/L4 while retaining near-FP64
// cancellation accuracy; non-finite overflows fall back to exact double.
struct DS {
    float hi;
    float lo;
};

__device__ inline float fadd_rn(float a, float b) {
#ifdef __CUDACC__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

__device__ inline float fsub_rn(float a, float b) {
#ifdef __CUDACC__
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

__device__ inline DS ds_add_f(DS a, float b) {
    const float s = fadd_rn(a.hi, b);
    const float v = fsub_rn(s, a.hi);
    const float e = fadd_rn(fsub_rn(a.hi, fsub_rn(s, v)), fsub_rn(b, v));
    return {s, fadd_rn(a.lo, e)};
}

__device__ inline DS ds_add(DS a, DS b) {
    const float s = fadd_rn(a.hi, b.hi);
    const float v = fsub_rn(s, a.hi);
    const float e = fadd_rn(fsub_rn(a.hi, fsub_rn(s, v)), fsub_rn(b.hi, v));
    const float t = fadd_rn(fadd_rn(a.lo, b.lo), e);
    const float hi = fadd_rn(s, t);
    const float lo = fadd_rn(t, fsub_rn(s, hi));
    return {hi, lo};
}

__device__ inline double ds_to_double(DS a) {
    return static_cast<double>(a.hi) + static_cast<double>(a.lo);
}

template <typename T, bool maximum>
__device__ inline T combine_pair(T a, T b) {
    if constexpr (std::is_same_v<T, DS>) {
        return ds_add(a, b);
    } else if constexpr (maximum) {
        if constexpr (std::is_same_v<T, float>) return fmaxf(a, b);
        else return fmax(a, b);
    } else {
        return a + b;
    }
}

template <typename T>
__device__ inline T zero_value() {
    if constexpr (std::is_same_v<T, DS>) return {0.0f, 0.0f};
    else return T(0);
}

#ifdef __CUDACC__
template <typename T>
__device__ inline T shfl_xor(T v, unsigned mask, unsigned width = warp_size) {
    if constexpr (std::is_same_v<T, DS>) {
        return {__shfl_xor_sync(0xffffffffu, v.hi, mask, width),
                __shfl_xor_sync(0xffffffffu, v.lo, mask, width)};
    } else {
        return __shfl_xor_sync(0xffffffffu, v, mask, width);
    }
}
#endif

// Sub-warp or full-warp reduction (Width = 16 or 32) across threadIdx.x in [0, Width).
// Zero shared memory and zero barriers on device; uses host_scratch on CPU thread tests.
template <typename T, bool maximum, unsigned Width>
__device__ inline T combine_subwarp(T value, T *host_scratch) {
#ifdef __CUDACC__
    (void)host_scratch;
    for (unsigned n = Width / 2; n; n >>= 1)
        value = combine_pair<T, maximum>(value, shfl_xor(value, n, Width));
    return value;
#else
    const unsigned base = threadIdx.y * Width;
    const unsigned lane = threadIdx.x;
    host_scratch[base + lane] = value;
    __syncthreads();
    for (unsigned n = Width / 2; n; n >>= 1) {
        if (lane < n)
            host_scratch[base + lane] =
                combine_pair<T, maximum>(host_scratch[base + lane], host_scratch[base + lane + n]);
        __syncthreads();
    }
    const T result = host_scratch[base];
    __syncthreads();
    return result;
#endif
}

// True if pred holds for any thread of the block. Also a barrier. Flags in shared memory instead
// could be overwritten for the next tile before a slow warp has read them.
__device__ inline bool block_any(bool pred, int *host_scratch) {
#ifdef __CUDACC__
    (void)host_scratch;
    return __syncthreads_or(pred) != 0;
#else
    host_scratch[threadIdx.y * blockDim.x + threadIdx.x] = pred;
    __syncthreads();
    bool any = false;
    for (unsigned i = 0; i < blockDim.x * blockDim.y; ++i) any = any || host_scratch[i];
    __syncthreads();
    return any;
#endif
}

// One block per logical row. blockDim.x must be a power-of-two multiple of 32
// (32, 64, 128, or 256) and at most block_size. All threads must participate.
template <typename T, typename CombineFn>
__device__ HEME_FORCEINLINE T combine_block_op(T value, T identity, T *scratch,
                                               CombineFn combine) {
#ifdef __CUDACC__
    for (unsigned n = warp_size / 2; n; n >>= 1)
        value = combine(value, shfl_xor<T>(value, n));
    if (blockDim.x == warp_size) return value;
    const unsigned lane = threadIdx.x & (warp_size - 1);
    const unsigned warp = threadIdx.x / warp_size;
    const unsigned warps = blockDim.x / warp_size;
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        T v = lane < warps ? scratch[lane] : identity;
        for (unsigned n = warps / 2; n; n >>= 1)
            v = combine(v, shfl_xor<T>(v, n));
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
#else
    (void)identity;
    const unsigned t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (unsigned n = blockDim.x / 2; n; n >>= 1) {
        if (t < n) scratch[t] = combine(scratch[t], scratch[t + n]);
        __syncthreads();
    }
    const T result = scratch[0];
    __syncthreads();
    return result;
#endif
}

template <typename T, bool maximum>
__device__ HEME_FORCEINLINE T combine_block(T value, T *scratch) {
    return combine_block_op(value, zero_value<T>(), scratch,
                            [](T a, T b) { return combine_pair<T, maximum>(a, b); });
}

// The bits of an integer output of type `dst_dt`. A float of 2^63 or more fits only in U64.
__device__ HEME_FORCEINLINE int64_t load_as_int(const void *src, uint32_t src_dt, uint32_t dst_dt, uint64_t i) {
    if (is_unsigned_int_dtype(dst_dt) && is_float_dtype(src_dt)) {
        return static_cast<int64_t>(to_unsigned<uint64_t>(load_scalar_as_f32(src, src_dt, i)));
    }
    return load_scalar_as_i64(src, src_dt, i);
}

// The F64 kernels read and write `double`, or any types if `Typed`.
template <bool Typed>
__device__ HEME_FORCEINLINE double load_f64(const void *p, uint32_t dt, uint64_t i) {
    return Typed ? load_scalar_as_f64(p, dt, i) : static_cast<const double *>(p)[i];
}

template <bool Typed>
__device__ HEME_FORCEINLINE void store_f64(void *p, uint32_t dt, uint64_t i, double v) {
    if (Typed) store_f64_as_scalar(p, dt, i, v);
    else static_cast<double *>(p)[i] = v;
}

} // namespace heme
