// AMD ROCm (HIP + rocBLAS + RCCL) native ABI v4 backend for Heme.
// Implements native typed storage (F32/F16/BF16/F8_E4M3/F8_E5M2/I32/I64/I8/U8/BOOL/Q4_NF4/Q4_0/Q8_0),
// zero-cast rocBLAS FP16/BF16 GEMM, FP8 operand rounding, ABI v4 compute kernels (Cast, QMatmul,
// Conv3d, GroupedGemm, PagedAttn, Custom), wavefront-size-agnostic kernel fusion & dead-slot elision
// (FlashAttention fwd/bwd, Implicit GEMM Conv2d, LayerNorm/RMSNorm fwd/bwd, Softmax fwd/bwd,
// fused optimizers), LRU HIP Graph capture/replay, and cached multi-node RCCL collectives.
// Reuses the validated schedule, buffer pool, and `Program<Runtime>` protocol from
// `../common/engine.hpp` and exports `heme_backend_v1`.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#ifdef HEME_USE_RCCL
#if __has_include(<rccl/rccl.h>)
#include <rccl/rccl.h>
#else
#include <rccl.h>
#endif
#endif

#include "../common/dlpack_util.hpp"
#include "../common/engine.hpp"
#include "../common/patterns.hpp"
#include "v41_kernels.hpp"
#include "v41_hipblaslt.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace heme {
namespace rocm_dev {

constexpr unsigned kBlockSize = 256u;
constexpr unsigned kMaxWaves = kBlockSize / 32u;
constexpr uint64_t kMaxReduceRows = 32u;
constexpr uint64_t kMaxReduceParts = 256u;
constexpr unsigned kMaxAdamBatch = 16u;
constexpr unsigned kMaxSgdBatch = 16u;

inline unsigned grid_size(uint64_t blocks) {
    return static_cast<unsigned>(blocks < 65535ULL ? blocks : 65535ULL);
}

inline int hip_status(hipError_t err) {
    if (err == hipSuccess) return HE_OK;
    (void)hipGetLastError(); // otherwise the next kernel launch reports this error as its own
    if (err == hipErrorMemoryAllocation) return HE_ALLOC;
    if (err == hipErrorInvalidValue) return HE_INVALID;
    return HE_DEVICE;
}

// Also waits for the default stream. A hipMemcpy from the host or between devices may return before it is done, and the
// streams of sessions do not wait for it.
inline int hip_settled(hipError_t err) {
    return hip_status(err == hipSuccess ? hipStreamSynchronize(nullptr) : err);
}

__host__ __device__ inline bool aligned16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__host__ __device__ inline bool aligned8(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

__host__ __device__ inline bool aligned4(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

// --- ROCm-specific device helpers (shared bit/dtype/math/indexing/window come from `../common/math.hpp`) ---

__device__ inline int d_arg_rank(float v, uint64_t idx) {
    if (v != v) return idx == 0 ? 2 : 0;
    return 1;
}

__device__ inline bool d_arg_better(float va, uint64_t ia, float vb, uint64_t ib, bool is_max) {
    const int ra = d_arg_rank(va, ia);
    const int rb = d_arg_rank(vb, ib);
    if (ra != rb) return ra > rb;
    if (ra == 1 && va != vb) return is_max ? (va > vb) : (va < vb);
    return ia < ib;
}

__device__ inline float d_min_nan(float x, float y) {
    if (x != x) return x;
    if (y != y) return y;
    return x < y ? x : y;
}

__device__ inline float d_max_nan(float x, float y) {
    if (x != x) return x;
    if (y != y) return y;
    return x > y ? x : y;
}

// --- Wavefront-shuffle reduction primitives (RDNA wavefront-32 & CDNA wavefront-64 safe) ---

__device__ inline float d_shfl_xor_f32(float v, int mask, int width) {
    return __shfl_xor(v, mask, width);
}

__device__ inline int d_shfl_xor_i32(int v, int mask, int width) {
    return __shfl_xor(v, mask, width);
}

__device__ inline uint64_t d_shfl_xor_u64(uint64_t v, int mask, int width) {
    const int lo = __shfl_xor(static_cast<int>(static_cast<uint32_t>(v)), mask, width);
    const int hi = __shfl_xor(static_cast<int>(static_cast<uint32_t>(v >> 32)), mask, width);
    return (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(lo));
}

__device__ inline int64_t d_shfl_xor_i64(int64_t v, int mask, int width) {
    return static_cast<int64_t>(d_shfl_xor_u64(static_cast<uint64_t>(v), mask, width));
}

__device__ inline double d_shfl_xor_f64(double v, int mask, int width) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    const uint64_t r = d_shfl_xor_u64(bits, mask, width);
    return __longlong_as_double(static_cast<long long>(r));
}

__device__ inline float d_shfl_bcast0_f32(float v, int width) {
    return __shfl(v, 0, width);
}

__device__ inline int d_shfl_bcast0_i32(int v, int width) {
    return __shfl(v, 0, width);
}

__device__ inline uint64_t d_shfl_bcast0_u64(uint64_t v, int width) {
    const int lo = __shfl(static_cast<int>(static_cast<uint32_t>(v)), 0, width);
    const int hi = __shfl(static_cast<int>(static_cast<uint32_t>(v >> 32)), 0, width);
    return (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(lo));
}

__device__ inline double d_shfl_bcast0_f64(double v, int width) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    const uint64_t r = d_shfl_bcast0_u64(bits, width);
    return __longlong_as_double(static_cast<long long>(r));
}

// Zero-barrier, zero-LDS 32-lane sub-warp reductions (width=32 works identically on RDNA32 and CDNA64).
__device__ inline float d_row32_reduce_sum_f32(float val) {
    val += d_shfl_xor_f32(val, 16, 32);
    val += d_shfl_xor_f32(val, 8, 32);
    val += d_shfl_xor_f32(val, 4, 32);
    val += d_shfl_xor_f32(val, 2, 32);
    val += d_shfl_xor_f32(val, 1, 32);
    return val;
}

__device__ inline float d_row32_reduce_max_f32(float val) {
    val = fmaxf(val, d_shfl_xor_f32(val, 16, 32));
    val = fmaxf(val, d_shfl_xor_f32(val, 8, 32));
    val = fmaxf(val, d_shfl_xor_f32(val, 4, 32));
    val = fmaxf(val, d_shfl_xor_f32(val, 2, 32));
    val = fmaxf(val, d_shfl_xor_f32(val, 1, 32));
    return val;
}

__device__ inline double d_row32_reduce_sum_f64(double val) {
    val += d_shfl_xor_f64(val, 16, 32);
    val += d_shfl_xor_f64(val, 8, 32);
    val += d_shfl_xor_f64(val, 4, 32);
    val += d_shfl_xor_f64(val, 2, 32);
    val += d_shfl_xor_f64(val, 1, 32);
    return val;
}

__device__ inline int64_t d_row32_reduce_sum_i64(int64_t val) {
    val += d_shfl_xor_i64(val, 16, 32);
    val += d_shfl_xor_i64(val, 8, 32);
    val += d_shfl_xor_i64(val, 4, 32);
    val += d_shfl_xor_i64(val, 2, 32);
    val += d_shfl_xor_i64(val, 1, 32);
    return val;
}

struct OptFloat {
    float val;
    int valid;
};

__device__ inline OptFloat d_combine_minmax(OptFloat a, OptFloat b, bool is_max) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    if (a.val != a.val) return a;
    if (b.val != b.val) return b;
    return (is_max ? (a.val > b.val) : (a.val < b.val)) ? a : b;
}

__device__ inline OptFloat d_shfl_xor_opt(OptFloat v, int mask, int width) {
    return OptFloat{d_shfl_xor_f32(v.val, mask, width), d_shfl_xor_i32(v.valid, mask, width)};
}

__device__ inline OptFloat d_shfl_bcast0_opt(OptFloat v, int width) {
    return OptFloat{d_shfl_bcast0_f32(v.val, width), d_shfl_bcast0_i32(v.valid, width)};
}

struct ArgPair {
    float val;
    uint64_t idx;
    int valid;
};

__device__ inline ArgPair d_combine_arg(ArgPair a, ArgPair b, bool is_max) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    return d_arg_better(a.val, a.idx, b.val, b.idx, is_max) ? a : b;
}

__device__ inline ArgPair d_shfl_xor_arg(ArgPair v, int mask, int width) {
    return ArgPair{d_shfl_xor_f32(v.val, mask, width),
                   d_shfl_xor_u64(v.idx, mask, width),
                   d_shfl_xor_i32(v.valid, mask, width)};
}

__device__ inline ArgPair d_shfl_bcast0_arg(ArgPair v, int width) {
    return ArgPair{d_shfl_bcast0_f32(v.val, width),
                   d_shfl_bcast0_u64(v.idx, width),
                   d_shfl_bcast0_i32(v.valid, width)};
}

// Block reductions: blockDim.x must be a power-of-two multiple of 64 (64, 128, or 256).
// Uses intra-wave shuffles + tiny [kMaxWaves] LDS (0 barriers when blockDim.x == warpSize).
__device__ inline double d_block_reduce_sum_f64(double val, double (&smem)[kMaxWaves]) {
    const int ws = warpSize;
    const unsigned uws = static_cast<unsigned>(ws);
    for (int off = ws >> 1; off > 0; off >>= 1) {
        val += d_shfl_xor_f64(val, off, ws);
    }
    const unsigned num_waves = blockDim.x / uws;
    if (num_waves <= 1u) return val;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & (uws - 1u);
    const unsigned wave = tid / uws;
    if (lane == 0u) smem[wave] = val;
    __syncthreads();
    double wval = (lane < num_waves) ? smem[lane] : 0.0;
    for (int off = static_cast<int>(num_waves >> 1); off > 0; off >>= 1) {
        wval += d_shfl_xor_f64(wval, off, ws);
    }
    const double res = d_shfl_bcast0_f64(wval, ws);
    __syncthreads();
    return res;
}

__device__ inline void d_block_reduce_sum2_f64(double &v1, double &v2,
                                               double (&smem)[2u * kMaxWaves]) {
    const int ws = warpSize;
    const unsigned uws = static_cast<unsigned>(ws);
    for (int off = ws >> 1; off > 0; off >>= 1) {
        v1 += d_shfl_xor_f64(v1, off, ws);
        v2 += d_shfl_xor_f64(v2, off, ws);
    }
    const unsigned num_waves = blockDim.x / uws;
    if (num_waves <= 1u) return;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & (uws - 1u);
    const unsigned wave = tid / uws;
    if (lane == 0u) {
        smem[wave] = v1;
        smem[kMaxWaves + wave] = v2;
    }
    __syncthreads();
    double w1 = (lane < num_waves) ? smem[lane] : 0.0;
    double w2 = (lane < num_waves) ? smem[kMaxWaves + lane] : 0.0;
    for (int off = static_cast<int>(num_waves >> 1); off > 0; off >>= 1) {
        w1 += d_shfl_xor_f64(w1, off, ws);
        w2 += d_shfl_xor_f64(w2, off, ws);
    }
    v1 = d_shfl_bcast0_f64(w1, ws);
    v2 = d_shfl_bcast0_f64(w2, ws);
    __syncthreads();
}

__device__ inline double d_block_reduce_prod_f64(double val, double (&smem)[kMaxWaves]) {
    const int ws = warpSize;
    const unsigned uws = static_cast<unsigned>(ws);
    for (int off = ws >> 1; off > 0; off >>= 1) {
        val *= d_shfl_xor_f64(val, off, ws);
    }
    const unsigned num_waves = blockDim.x / uws;
    if (num_waves <= 1u) return val;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & (uws - 1u);
    const unsigned wave = tid / uws;
    if (lane == 0u) smem[wave] = val;
    __syncthreads();
    double wval = (lane < num_waves) ? smem[lane] : 1.0;
    for (int off = static_cast<int>(num_waves >> 1); off > 0; off >>= 1) {
        wval *= d_shfl_xor_f64(wval, off, ws);
    }
    const double res = d_shfl_bcast0_f64(wval, ws);
    __syncthreads();
    return res;
}

__device__ inline float d_block_reduce_max_f32(float val, float (&smem)[kMaxWaves]) {
    const int ws = warpSize;
    const unsigned uws = static_cast<unsigned>(ws);
    for (int off = ws >> 1; off > 0; off >>= 1) {
        val = fmaxf(val, d_shfl_xor_f32(val, off, ws));
    }
    const unsigned num_waves = blockDim.x / uws;
    if (num_waves <= 1u) return val;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & (uws - 1u);
    const unsigned wave = tid / uws;
    if (lane == 0u) smem[wave] = val;
    __syncthreads();
    float wval = (lane < num_waves) ? smem[lane] : -INFINITY;
    for (int off = static_cast<int>(num_waves >> 1); off > 0; off >>= 1) {
        wval = fmaxf(wval, d_shfl_xor_f32(wval, off, ws));
    }
    const float res = d_shfl_bcast0_f32(wval, ws);
    __syncthreads();
    return res;
}

__device__ inline OptFloat d_block_reduce_minmax_f32(OptFloat val, bool is_max,
                                                     OptFloat (&smem)[kMaxWaves]) {
    const int ws = warpSize;
    const unsigned uws = static_cast<unsigned>(ws);
    for (int off = ws >> 1; off > 0; off >>= 1) {
        val = d_combine_minmax(val, d_shfl_xor_opt(val, off, ws), is_max);
    }
    const unsigned num_waves = blockDim.x / uws;
    if (num_waves <= 1u) return val;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & (uws - 1u);
    const unsigned wave = tid / uws;
    if (lane == 0u) smem[wave] = val;
    __syncthreads();
    OptFloat wval = (lane < num_waves) ? smem[lane] : OptFloat{0.0f, 0};
    for (int off = static_cast<int>(num_waves >> 1); off > 0; off >>= 1) {
        wval = d_combine_minmax(wval, d_shfl_xor_opt(wval, off, ws), is_max);
    }
    const OptFloat res = d_shfl_bcast0_opt(wval, ws);
    __syncthreads();
    return res;
}

__device__ inline ArgPair d_block_reduce_arg(ArgPair val, bool is_max,
                                             ArgPair (&smem)[kMaxWaves]) {
    const int ws = warpSize;
    const unsigned uws = static_cast<unsigned>(ws);
    for (int off = ws >> 1; off > 0; off >>= 1) {
        val = d_combine_arg(val, d_shfl_xor_arg(val, off, ws), is_max);
    }
    const unsigned num_waves = blockDim.x / uws;
    if (num_waves <= 1u) return val;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & (uws - 1u);
    const unsigned wave = tid / uws;
    if (lane == 0u) smem[wave] = val;
    __syncthreads();
    ArgPair wval = (lane < num_waves) ? smem[lane] : ArgPair{0.0f, 0ULL, 0};
    for (int off = static_cast<int>(num_waves >> 1); off > 0; off >>= 1) {
        wval = d_combine_arg(wval, d_shfl_xor_arg(wval, off, ws), is_max);
    }
    const ArgPair res = d_shfl_bcast0_arg(wval, ws);
    __syncthreads();
    return res;
}

// --- Base HIP Compute Kernels (128-bit float4 vectorized, RDNA32 & CDNA64 safe) ---

__global__ void unary_basic_kernel(uint64_t op, uint64_t count, const float * __restrict__ a,
                                   float * __restrict__ out) {
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(a) && aligned16(out)) {
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 v = pa[i];
            po[i] = float4{apply_unary_basic(op, v.x), apply_unary_basic(op, v.y),
                           apply_unary_basic(op, v.z), apply_unary_basic(op, v.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = apply_unary_basic(op, a[i]);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = apply_unary_basic(op, a[i]);
    }
}

__global__ void unary_ext_simple_kernel(uint64_t op, uint64_t count, const float * __restrict__ a,
                                        float * __restrict__ out) {
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(a) && aligned16(out)) {
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 v = pa[i];
            po[i] = float4{apply_unary_ext_simple(op, v.x), apply_unary_ext_simple(op, v.y),
                           apply_unary_ext_simple(op, v.z), apply_unary_ext_simple(op, v.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = apply_unary_ext_simple(op, a[i]);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = apply_unary_ext_simple(op, a[i]);
    }
}

__global__ void gelu_kernel(uint64_t count, const float * __restrict__ a,
                            float * __restrict__ out) {
    constexpr float inv_sqrt2 = 0.70710678118654752440f;
    auto g1 = [](float x) -> float { return 0.5f * x * (1.0f + erff(x * inv_sqrt2)); };
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(a) && aligned16(out)) {
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 v = pa[i];
            po[i] = float4{g1(v.x), g1(v.y), g1(v.z), g1(v.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = g1(a[i]);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = g1(a[i]);
    }
}

__global__ void unary_kernel(uint64_t op, uint64_t count, const float * __restrict__ a,
                             float * __restrict__ out) {
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(a) && aligned16(out)) {
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 v = pa[i];
            po[i] = float4{apply_unary(op, v.x), apply_unary(op, v.y),
                           apply_unary(op, v.z), apply_unary(op, v.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = apply_unary(op, a[i]);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = apply_unary(op, a[i]);
    }
}

__global__ void binary_flat_basic_kernel(uint64_t op, uint64_t count,
                                         const float * __restrict__ a,
                                         const float * __restrict__ b,
                                         float * __restrict__ out) {
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(a) && aligned16(b) && aligned16(out)) {
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
        const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(b);
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 x = pa[i];
            const float4 y = pb[i];
            po[i] = float4{apply_binary_basic(op, x.x, y.x), apply_binary_basic(op, x.y, y.y),
                           apply_binary_basic(op, x.z, y.z), apply_binary_basic(op, x.w, y.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = apply_binary_basic(op, a[i], b[i]);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = apply_binary_basic(op, a[i], b[i]);
    }
}

__global__ void binary_flat_kernel(uint64_t op, uint64_t count,
                                   const float * __restrict__ a,
                                   const float * __restrict__ b,
                                   float * __restrict__ out) {
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(a) && aligned16(b) && aligned16(out)) {
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
        const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(b);
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 x = pa[i];
            const float4 y = pb[i];
            po[i] = float4{apply_binary(op, x.x, y.x), apply_binary(op, x.y, y.y),
                           apply_binary(op, x.z, y.z), apply_binary(op, x.w, y.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = apply_binary(op, a[i], b[i]);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = apply_binary(op, a[i], b[i]);
    }
}

__global__ void binary_scalar_kernel(uint64_t op, uint64_t count, bool right_scalar,
                                     const float * __restrict__ a,
                                     const float * __restrict__ b,
                                     float * __restrict__ out) {
    const float sc = right_scalar ? b[0] : a[0];
    const float * __restrict__ vec = right_scalar ? a : b;
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool basic = is_basic_binary_op(op);
    auto eval = [&](float x) -> float {
        if (basic) return right_scalar ? apply_binary_basic(op, x, sc) : apply_binary_basic(op, sc, x);
        return right_scalar ? apply_binary(op, x, sc) : apply_binary(op, sc, x);
    };
    if (quads > 0ULL && aligned16(vec) && aligned16(out)) {
        const float4 * __restrict__ pv = reinterpret_cast<const float4 *>(vec);
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 v = pv[i];
            po[i] = float4{eval(v.x), eval(v.y), eval(v.z), eval(v.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = eval(vec[i]);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = eval(vec[i]);
    }
}

__global__ void broadcast2d_vec4_kernel(uint64_t op, uint64_t rows, uint64_t quads, bool col_bcast,
                                        const float * __restrict__ a,
                                        const float * __restrict__ b,
                                        float * __restrict__ out) {
    const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);
    if (!col_bcast) {
        const float4 * __restrict__ pb4 = reinterpret_cast<const float4 *>(b);
        const uint64_t r_stride = uint64_t(gridDim.y) * blockDim.y;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 y = pb4[q];
            for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
                 r += r_stride) {
                const uint64_t idx = r * quads + q;
                const float4 x = pa[idx];
                dst[idx] = float4{apply_binary_basic(op, x.x, y.x), apply_binary_basic(op, x.y, y.y),
                                  apply_binary_basic(op, x.z, y.z), apply_binary_basic(op, x.w, y.w)};
            }
        }
        return;
    }
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float bv = b[r];
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 x = pa[base + q];
            dst[base + q] = float4{apply_binary_basic(op, x.x, bv), apply_binary_basic(op, x.y, bv),
                                   apply_binary_basic(op, x.z, bv), apply_binary_basic(op, x.w, bv)};
        }
    }
}

__global__ void binary_strided_kernel(HemeSpec spec,
                                      const float * __restrict__ a,
                                      const float * __restrict__ b,
                                      float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < spec.count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t la = 0, lb = 0;
        offsets(spec, i, la, lb);
        out[i] = apply_binary(spec.op, a[la], b[lb]);
    }
}

__global__ void fill_scalar_kernel(uint64_t count, const float * __restrict__ a,
                                   float * __restrict__ out) {
    const float v = a[0];
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(out)) {
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        const float4 v4{v, v, v, v};
        for (uint64_t i = tid; i < quads; i += stride) po[i] = v4;
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) out[i] = v;
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) out[i] = v;
}

// 128-bit float4 tiled shared-memory 2D/3D transpose: [batches, dst_cols, dst_rows] -> [batches, dst_rows, dst_cols].
// Requires dst_rows % 4 == 0, dst_cols % 4 == 0, aligned16(x), aligned16(out). Block = (8, 32).
__global__ void transpose_vec4_kernel(uint64_t batches, uint64_t dst_rows, uint64_t dst_cols,
                                      const float * __restrict__ x, float * __restrict__ out) {
    __shared__ float tile[32][33];
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint64_t plane = dst_rows * dst_cols;
    const uint64_t r_in4 = uint64_t(blockIdx.x) * 8ULL + tx;
    const uint64_t c_in = uint64_t(blockIdx.y) * 32ULL + ty;
    const uint64_t r_out = uint64_t(blockIdx.x) * 32ULL + ty;
    const uint64_t c_out4 = uint64_t(blockIdx.y) * 8ULL + tx;
    const uint64_t dst_rows4 = dst_rows >> 2;
    const uint64_t dst_cols4 = dst_cols >> 2;
    const bool in_ok = (c_in < dst_cols) && (r_in4 < dst_rows4);
    const bool out_ok = (r_out < dst_rows) && (c_out4 < dst_cols4);

    for (uint64_t batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        const float *src = x + batch * plane;
        float *dst = out + batch * plane;
        if (in_ok) {
            const float4 v = reinterpret_cast<const float4 *>(src + c_in * dst_rows)[r_in4];
            const uint32_t col = tx << 2;
            tile[ty][col + 0u] = v.x;
            tile[ty][col + 1u] = v.y;
            tile[ty][col + 2u] = v.z;
            tile[ty][col + 3u] = v.w;
        }
        __syncthreads();
        if (out_ok) {
            const uint32_t row = tx << 2;
            const float4 o{tile[row + 0u][ty], tile[row + 1u][ty],
                           tile[row + 2u][ty], tile[row + 3u][ty]};
            reinterpret_cast<float4 *>(dst + r_out * dst_cols)[c_out4] = o;
        }
        if (batch + gridDim.z < batches) __syncthreads();
    }
}

// General tiled shared-memory 2D/3D transpose for arbitrary shapes. Block = (32, 8).
__global__ void transpose_tiled_kernel(uint64_t batches, uint64_t dst_rows, uint64_t dst_cols,
                                       const float * __restrict__ x, float * __restrict__ out) {
    __shared__ float tile[32][33];
    const uint64_t plane = dst_rows * dst_cols;
    const uint64_t r_in = uint64_t(blockIdx.x) * 32ULL + threadIdx.x;
    const uint64_t c_out = uint64_t(blockIdx.y) * 32ULL + threadIdx.x;
    const uint64_t c_base = uint64_t(blockIdx.y) * 32ULL + threadIdx.y;
    const uint64_t r_base = uint64_t(blockIdx.x) * 32ULL + threadIdx.y;
    const bool r_in_ok = r_in < dst_rows;
    const bool c_out_ok = c_out < dst_cols;

    for (uint64_t batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        const float *src = x + batch * plane;
        float *dst = out + batch * plane;
#pragma unroll
        for (unsigned k = 0; k < 32u; k += 8u) {
            const uint64_t c_in = c_base + k;
            if (r_in_ok && c_in < dst_cols) {
                tile[threadIdx.y + k][threadIdx.x] = src[c_in * dst_rows + r_in];
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned k = 0; k < 32u; k += 8u) {
            const uint64_t r_out = r_base + k;
            if (r_out < dst_rows && c_out_ok) {
                dst[r_out * dst_cols + c_out] = tile[threadIdx.x][threadIdx.y + k];
            }
        }
        if (batch + gridDim.z < batches) __syncthreads();
    }
}

template <typename T>
__device__ inline void permute_0213_impl(uint64_t d0, uint64_t d1, uint64_t d2, uint64_t inner,
                                         const T * __restrict__ x, T * __restrict__ out) {
    for (uint64_t i0 = blockIdx.z; i0 < d0; i0 += gridDim.z) {
        for (uint64_t i1 = blockIdx.y; i1 < d1; i1 += gridDim.y) {
            for (uint64_t i2 = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; i2 < d2;
                 i2 += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t src_base = ((i0 * d2 + i2) * d1 + i1) * inner;
                const uint64_t dst_base = ((i0 * d1 + i1) * d2 + i2) * inner;
                for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x) {
                    out[dst_base + c] = x[src_base + c];
                }
            }
        }
    }
}

__global__ void permute_0213_kernel(uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
                                    const float * __restrict__ x, float * __restrict__ out) {
    if ((d3 & 3ULL) == 0ULL && aligned16(x) && aligned16(out)) {
        permute_0213_impl(d0, d1, d2, d3 >> 2,
                          reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        permute_0213_impl(d0, d1, d2, d3, x, out);
    }
}

__global__ void gather_strided_kernel(HemeSpec spec,
                                      const float * __restrict__ a,
                                      float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < spec.count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = a[offset(spec, i, spec.left)];
    }
}

template <typename T>
__device__ inline void unfold_nhwc_impl(uint64_t B, uint64_t H, uint64_t W, uint64_t inner,
                                        uint64_t out_r, uint64_t out_c,
                                        uint64_t kh, uint64_t kw,
                                        uint64_t stride_h, uint64_t stride_w,
                                        uint64_t pad_h, uint64_t pad_w,
                                        uint64_t dil_h, uint64_t dil_w,
                                        const T * __restrict__ x, T * __restrict__ out) {
    const T zero{};
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t oh = blockIdx.y; oh < out_r; oh += gridDim.y) {
            for (uint64_t ow = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ow < out_c;
                 ow += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t patch_base = ((b * out_r + oh) * out_c + ow) * kh * kw * inner;
                uint64_t k_off = 0;
                for (uint64_t dy = 0; dy < kh; ++dy) {
                    const uint64_t y_pad = oh * stride_h + dy * dil_h;
                    const bool y_ok = y_pad >= pad_h && (y_pad - pad_h) < H;
                    const uint64_t row_base = y_ok ? (b * H + (y_pad - pad_h)) * W : 0ULL;
                    for (uint64_t dx = 0; dx < kw; ++dx) {
                        const uint64_t x_pad = ow * stride_w + dx * dil_w;
                        const bool in_bounds = y_ok && x_pad >= pad_w && (x_pad - pad_w) < W;
                        const uint64_t src_base = in_bounds ? (row_base + (x_pad - pad_w)) * inner : 0ULL;
                        for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x) {
                            out[patch_base + k_off + c] = in_bounds ? x[src_base + c] : zero;
                        }
                        k_off += inner;
                    }
                }
            }
        }
    }
}

__global__ void unfold_nhwc_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                                   uint64_t out_r, uint64_t out_c,
                                   uint64_t kh, uint64_t kw,
                                   uint64_t stride_h, uint64_t stride_w,
                                   uint64_t pad_h, uint64_t pad_w,
                                   uint64_t dil_h, uint64_t dil_w,
                                   const float * __restrict__ x, float * __restrict__ out) {
    if ((C & 3ULL) == 0ULL && aligned16(x) && aligned16(out)) {
        unfold_nhwc_impl<float4>(B, H, W, C >> 2, out_r, out_c, kh, kw,
                                 stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                                 reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        unfold_nhwc_impl<float>(B, H, W, C, out_r, out_c, kh, kw,
                                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, out);
    }
}

template <typename T>
__device__ inline void fold_nhwc_impl(uint64_t B, uint64_t H, uint64_t W, uint64_t inner,
                                      uint64_t out_r, uint64_t out_c,
                                      uint64_t kh, uint64_t kw,
                                      uint64_t stride_h, uint64_t stride_w,
                                      uint64_t pad_h, uint64_t pad_w,
                                      uint64_t dil_h, uint64_t dil_w,
                                      const T * __restrict__ x, T * __restrict__ out) {
    const uint64_t patch_stride = kh * kw;
    for (uint64_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint64_t iy = blockIdx.y; iy < H; iy += gridDim.y) {
            const uint64_t yp = iy + pad_h;
            for (uint64_t ix = uint64_t(blockIdx.x) * blockDim.y + threadIdx.y; ix < W;
                 ix += uint64_t(gridDim.x) * blockDim.y) {
                const uint64_t xp = ix + pad_w;
                const uint64_t dst_base = ((b * H + iy) * W + ix) * inner;
                for (uint64_t c = threadIdx.x; c < inner; c += blockDim.x) {
                    T sum{};
                    for (uint64_t dy = kh; dy-- > 0;) {
                        const uint64_t dy_d = dy * dil_h;
                        if (dy_d > yp) continue;
                        const uint64_t ydiff = yp - dy_d;
                        uint64_t r = ydiff;
                        if (stride_h != 1ULL) {
                            if (ydiff % stride_h) continue;
                            r = ydiff / stride_h;
                        }
                        if (r >= out_r) continue;
                        const uint64_t r_base = (b * out_r + r) * out_c;
                        for (uint64_t dx = kw; dx-- > 0;) {
                            const uint64_t dx_d = dx * dil_w;
                            if (dx_d > xp) continue;
                            const uint64_t xdiff = xp - dx_d;
                            uint64_t col = xdiff;
                            if (stride_w != 1ULL) {
                                if (xdiff % stride_w) continue;
                                col = xdiff / stride_w;
                            }
                            if (col >= out_c) continue;
                            const uint64_t p_idx =
                                ((r_base + col) * patch_stride + dy * kw + dx) * inner + c;
                            const T v = x[p_idx];
                            if constexpr (std::is_same_v<T, float4>) {
                                sum.x += v.x;
                                sum.y += v.y;
                                sum.z += v.z;
                                sum.w += v.w;
                            } else {
                                sum += v;
                            }
                        }
                    }
                    out[dst_base + c] = sum;
                }
            }
        }
    }
}

__global__ void fold_nhwc_kernel(uint64_t B, uint64_t H, uint64_t W, uint64_t C,
                                 uint64_t out_r, uint64_t out_c,
                                 uint64_t kh, uint64_t kw,
                                 uint64_t stride_h, uint64_t stride_w,
                                 uint64_t pad_h, uint64_t pad_w,
                                 uint64_t dil_h, uint64_t dil_w,
                                 const float * __restrict__ x, float * __restrict__ out) {
    if ((C & 3ULL) == 0ULL && aligned16(x) && aligned16(out)) {
        fold_nhwc_impl<float4>(B, H, W, C >> 2, out_r, out_c, kh, kw,
                               stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                               reinterpret_cast<const float4 *>(x), reinterpret_cast<float4 *>(out));
    } else {
        fold_nhwc_impl<float>(B, H, W, C, out_r, out_c, kh, kw,
                              stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, out);
    }
}

__global__ void window_kernel(HemeSpec spec, const float * __restrict__ src,
                              float * __restrict__ out) {
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < spec.count;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        out[idx] = window_value(spec, idx, src);
    }
}

__global__ void slice_kernel(uint64_t outer, uint64_t src_axis, uint64_t start,
                             uint64_t len, uint64_t stride, uint64_t inner,
                             const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t count = outer * len * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % len;
        const uint64_t o = t / len;
        out[i] = src[(o * src_axis + start + j * stride) * inner + k];
    }
}

__global__ void concat_kernel(uint64_t outer, uint64_t a_axis, uint64_t b_axis, uint64_t inner,
                              const float * __restrict__ a, const float * __restrict__ b,
                              float * __restrict__ out) {
    const uint64_t out_axis = a_axis + b_axis;
    const uint64_t count = outer * out_axis * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % out_axis;
        const uint64_t o = t / out_axis;
        if (j < a_axis) {
            out[i] = a[(o * a_axis + j) * inner + k];
        } else {
            out[i] = b[(o * b_axis + (j - a_axis)) * inner + k];
        }
    }
}

__global__ void pad_kernel(uint64_t outer, uint64_t src_axis, uint64_t before, uint64_t after,
                           uint64_t mode, uint32_t fill_bits, uint64_t inner,
                           const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t out_axis = src_axis + before + after;
    const uint64_t count = outer * out_axis * inner;
    const float fill = bits_to_float(fill_bits);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % out_axis;
        const uint64_t o = t / out_axis;
        if (j >= before && j < before + src_axis) {
            out[i] = src[(o * src_axis + (j - before)) * inner + k];
        } else if (mode == HE_PAD_CONSTANT) {
            out[i] = fill;
        } else if (mode == HE_PAD_REFLECT) {
            const uint64_t sj = j < before ? (before - j)
                                           : (src_axis - 2 - (j - before - src_axis));
            out[i] = src[(o * src_axis + sj) * inner + k];
        } else {
            const uint64_t sj = j < before ? 0 : (src_axis - 1);
            out[i] = src[(o * src_axis + sj) * inner + k];
        }
    }
}

__global__ void select_kernel(uint64_t count, const float * __restrict__ cond,
                              const float * __restrict__ a, const float * __restrict__ b,
                              float * __restrict__ out) {
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(cond) && aligned16(a) && aligned16(b) && aligned16(out)) {
        const float4 * __restrict__ pc = reinterpret_cast<const float4 *>(cond);
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
        const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(b);
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 c4 = pc[i];
            const float4 a4 = pa[i];
            const float4 b4 = pb[i];
            po[i] = float4{c4.x != 0.0f ? a4.x : b4.x, c4.y != 0.0f ? a4.y : b4.y,
                           c4.z != 0.0f ? a4.z : b4.z, c4.w != 0.0f ? a4.w : b4.w};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = cond[i] != 0.0f ? a[i] : b[i];
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = cond[i] != 0.0f ? a[i] : b[i];
    }
}

__global__ void rand_uniform_kernel(uint64_t count, const float * __restrict__ seed_ptr,
                                    const float * __restrict__ counter_ptr,
                                    float * __restrict__ out) {
    const uint64_t base = rand_uniform_base(*seed_ptr, *counter_ptr);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = rand_uniform_value(base, i);
    }
}

// --- Reductions (wavefront shuffles, float4 vectorization, coalesced 2D column tiling) ---

// Zero-barrier, zero-LDS multi-row contiguous float4 sum/mean reduction (block = (32, 8)).
__global__ void reduce_wave_vec4_kernel(uint64_t rows, uint64_t quads, bool is_mean,
                                        const float * __restrict__ x, float * __restrict__ out) {
    const uint64_t cols = quads << 2;
    const double inv_cols = is_mean ? (1.0 / double(cols)) : 1.0;
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    for (uint64_t base_row = uint64_t(blockIdx.x) * blockDim.y; base_row < rows;
         base_row += uint64_t(gridDim.x) * blockDim.y) {
        const uint64_t row = base_row + threadIdx.y;
        double acc = 0.0;
        if (row < rows) {
            const float4 *src = px + row * quads;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (uint64_t q = threadIdx.x; q < quads; q += 32ULL) {
                const float4 v = src[q];
                s0 += static_cast<double>(v.x);
                s1 += static_cast<double>(v.y);
                s2 += static_cast<double>(v.z);
                s3 += static_cast<double>(v.w);
            }
            acc = (s0 + s1) + (s2 + s3);
        }
        const double total = d_row32_reduce_sum_f64(acc);
        if (row < rows && threadIdx.x == 0u) {
            out[row] = static_cast<float>(total * inv_cols);
        }
    }
}

__global__ void reduce_sum_mean_kernel(HemeSpec spec, const float * __restrict__ x,
                                       float * __restrict__ out) {
    __shared__ double sdata[kMaxWaves];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const unsigned tid = threadIdx.x;
    const bool vec4 = (inner == 1ULL) && ((cols & 3ULL) == 0ULL) && aligned16(x);
    const uint64_t quads = cols >> 2;
    const double inv_cols = (spec.op == HE_MEAN) ? (1.0 / double(cols)) : 1.0;

    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        double acc = 0.0;
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (uint64_t q = tid; q < quads; q += blockDim.x) {
                const float4 v = src[q];
                s0 += static_cast<double>(v.x);
                s1 += static_cast<double>(v.y);
                s2 += static_cast<double>(v.z);
                s3 += static_cast<double>(v.w);
            }
            acc = (s0 + s1) + (s2 + s3);
        } else if (inner == 1ULL) {
            const float *src = x + row * cols;
            for (uint64_t j = tid; j < cols; j += blockDim.x) acc += static_cast<double>(src[j]);
        } else {
            const uint64_t start = row_start(spec, row);
            for (uint64_t j = tid; j < cols; j += blockDim.x) {
                acc += static_cast<double>(x[start + j * inner]);
            }
        }
        const double total = d_block_reduce_sum_f64(acc, sdata);
        if (tid == 0u) out[row] = static_cast<float>(total * inv_cols);
    }
}

__global__ void reduce_part_kernel(const float * __restrict__ x, double * __restrict__ partial,
                                   uint64_t cols, uint64_t parts) {
    __shared__ double sdata[kMaxWaves];
    const uint64_t row = blockIdx.y;
    const uint64_t part = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const bool vec4 = ((cols & 3ULL) == 0ULL) && aligned16(x);
    double acc = 0.0;
    if (vec4) {
        const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
        const uint64_t quads = cols >> 2;
        const uint64_t stride = parts * blockDim.x;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (uint64_t q = part * blockDim.x + tid; q < quads; q += stride) {
            const float4 v = src[q];
            s0 += static_cast<double>(v.x);
            s1 += static_cast<double>(v.y);
            s2 += static_cast<double>(v.z);
            s3 += static_cast<double>(v.w);
        }
        acc = (s0 + s1) + (s2 + s3);
    } else {
        const float *src = x + row * cols;
        const uint64_t stride = parts * blockDim.x;
        for (uint64_t j = part * blockDim.x + tid; j < cols; j += stride) {
            acc += static_cast<double>(src[j]);
        }
    }
    const double total = d_block_reduce_sum_f64(acc, sdata);
    if (tid == 0u) partial[row * parts + part] = total;
}

__global__ void reduce_finish_kernel(const double * __restrict__ partial, float * __restrict__ out,
                                     uint64_t parts, uint64_t cols, bool is_mean) {
    __shared__ double sdata[kMaxWaves];
    const uint64_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const double *src = partial + row * parts;
    double acc = 0.0;
    for (uint64_t j = tid; j < parts; j += blockDim.x) acc += src[j];
    const double total = d_block_reduce_sum_f64(acc, sdata);
    if (tid == 0u) out[row] = static_cast<float>(is_mean ? (total / double(cols)) : total);
}

// Coalesced 2D tiled float4 column reduction for inner > 1 && inner % 4 == 0 (e.g. dBias/dGamma/dBeta).
__global__ void reduce_col_vec4_kernel(uint64_t outer_count, uint64_t cols, uint64_t quads,
                                       bool is_mean, const float * __restrict__ x,
                                       float * __restrict__ out) {
    __shared__ double smem[kBlockSize * 4];
    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
    const unsigned bx_w = blockDim.x;
    const unsigned by_h = blockDim.y;
    const unsigned tid = ty * bx_w + tx;
    const double inv = is_mean ? (1.0 / double(cols)) : 1.0;

    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float4 *plane = reinterpret_cast<const float4 *>(x) + outer * cols * quads;
        float4 *dst = reinterpret_cast<float4 *>(out) + outer * quads;
        for (uint64_t q_base = uint64_t(blockIdx.x) * bx_w; q_base < quads;
             q_base += uint64_t(gridDim.x) * bx_w) {
            const uint64_t q = q_base + tx;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            if (q < quads) {
                for (uint64_t j = ty; j < cols; j += by_h) {
                    const float4 v = plane[j * quads + q];
                    s0 += static_cast<double>(v.x);
                    s1 += static_cast<double>(v.y);
                    s2 += static_cast<double>(v.z);
                    s3 += static_cast<double>(v.w);
                }
            }
            if (by_h > 1u) {
                smem[tid * 4u + 0u] = s0;
                smem[tid * 4u + 1u] = s1;
                smem[tid * 4u + 2u] = s2;
                smem[tid * 4u + 3u] = s3;
                __syncthreads();
                for (unsigned stride = by_h >> 1; stride > 0u; stride >>= 1) {
                    if (ty < stride) {
                        const unsigned other = (ty + stride) * bx_w + tx;
                        smem[tid * 4u + 0u] += smem[other * 4u + 0u];
                        smem[tid * 4u + 1u] += smem[other * 4u + 1u];
                        smem[tid * 4u + 2u] += smem[other * 4u + 2u];
                        smem[tid * 4u + 3u] += smem[other * 4u + 3u];
                    }
                    __syncthreads();
                }
                if (ty == 0u && q < quads) {
                    dst[q] = float4{static_cast<float>(smem[tx * 4u + 0u] * inv),
                                    static_cast<float>(smem[tx * 4u + 1u] * inv),
                                    static_cast<float>(smem[tx * 4u + 2u] * inv),
                                    static_cast<float>(smem[tx * 4u + 3u] * inv)};
                }
                __syncthreads();
            } else if (q < quads) {
                dst[q] = float4{static_cast<float>(s0 * inv), static_cast<float>(s1 * inv),
                                static_cast<float>(s2 * inv), static_cast<float>(s3 * inv)};
            }
        }
    }
}

// Coalesced 2D tiled scalar column reduction for inner >= 8 (non-vec4). Block = (32, 8).
__global__ void reduce_col_scalar_kernel(uint64_t outer_count, uint64_t cols, uint64_t inner,
                                         bool is_mean, const float * __restrict__ x,
                                         float * __restrict__ out) {
    __shared__ double smem[8][32];
    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
    const double inv = is_mean ? (1.0 / double(cols)) : 1.0;

    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float *plane = x + outer * cols * inner;
        float *dst = out + outer * inner;
        for (uint64_t col_base = uint64_t(blockIdx.x) * 32ULL; col_base < inner;
             col_base += uint64_t(gridDim.x) * 32ULL) {
            const uint64_t col = col_base + tx;
            double acc = 0.0;
            if (col < inner) {
                for (uint64_t j = ty; j < cols; j += 8ULL) {
                    acc += static_cast<double>(plane[j * inner + col]);
                }
            }
            smem[ty][tx] = acc;
            __syncthreads();
            if (ty == 0u && col < inner) {
                double total = smem[0][tx];
#pragma unroll
                for (unsigned k = 1u; k < 8u; ++k) total += smem[k][tx];
                dst[col] = static_cast<float>(total * inv);
            }
            __syncthreads();
        }
    }
}

__global__ void log_softmax_kernel(HemeSpec spec, const float * __restrict__ x,
                                   float * __restrict__ out) {
    __shared__ OptFloat smax[kMaxWaves];
    __shared__ double ssum[kMaxWaves];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const uint64_t rows = spec.count / cols;
    const unsigned tid = threadIdx.x;
    const bool vec4 = (inner == 1ULL) && ((cols & 3ULL) == 0ULL) && aligned16(x) && aligned16(out);
    const uint64_t quads = cols >> 2;

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            float4 *dst = reinterpret_cast<float4 *>(out + row * cols);
            OptFloat local_max{0.0f, 0};
            for (uint64_t q = tid; q < quads; q += blockDim.x) {
                const float4 v = src[q];
                const float mv = d_max_nan(d_max_nan(v.x, v.y), d_max_nan(v.z, v.w));
                local_max = d_combine_minmax(local_max, OptFloat{mv, 1}, true);
            }
            const float peak = d_block_reduce_minmax_f32(local_max, true, smax).val;

            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (uint64_t q = tid; q < quads; q += blockDim.x) {
                const float4 v = src[q];
                s0 += static_cast<double>(expf(v.x - peak));
                s1 += static_cast<double>(expf(v.y - peak));
                s2 += static_cast<double>(expf(v.z - peak));
                s3 += static_cast<double>(expf(v.w - peak));
            }
            const double total_exp = d_block_reduce_sum_f64((s0 + s1) + (s2 + s3), ssum);
            const float shift = static_cast<float>(log(total_exp));
            for (uint64_t q = tid; q < quads; q += blockDim.x) {
                const float4 v = src[q];
                dst[q] = float4{(v.x - peak) - shift, (v.y - peak) - shift,
                                (v.z - peak) - shift, (v.w - peak) - shift};
            }
        } else {
            const uint64_t start = (inner == 1ULL) ? (row * cols) : row_start(spec, row);
            OptFloat local_max{0.0f, 0};
            for (uint64_t j = tid; j < cols; j += blockDim.x) {
                local_max = d_combine_minmax(local_max, OptFloat{x[start + j * inner], 1}, true);
            }
            const float peak = d_block_reduce_minmax_f32(local_max, true, smax).val;

            double local_sum = 0.0;
            for (uint64_t j = tid; j < cols; j += blockDim.x) {
                local_sum += static_cast<double>(expf(x[start + j * inner] - peak));
            }
            const double total_exp = d_block_reduce_sum_f64(local_sum, ssum);
            const float shift = static_cast<float>(log(total_exp));
            for (uint64_t j = tid; j < cols; j += blockDim.x) {
                const uint64_t idx = start + j * inner;
                out[idx] = (x[idx] - peak) - shift;
            }
        }
    }
}

__global__ void reduce_minmax_kernel(HemeSpec spec, const float * __restrict__ x,
                                     float * __restrict__ out) {
    __shared__ OptFloat sdata[kMaxWaves];
    const bool is_max = (spec.op == HE_REDUCE_MAX);
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const unsigned tid = threadIdx.x;
    const bool vec4 = (inner == 1ULL) && ((cols & 3ULL) == 0ULL) && aligned16(x);
    const uint64_t quads = cols >> 2;

    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        OptFloat local{0.0f, 0};
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            for (uint64_t q = tid; q < quads; q += blockDim.x) {
                const float4 v = src[q];
                const float m = is_max
                    ? d_max_nan(d_max_nan(v.x, v.y), d_max_nan(v.z, v.w))
                    : d_min_nan(d_min_nan(v.x, v.y), d_min_nan(v.z, v.w));
                local = d_combine_minmax(local, OptFloat{m, 1}, is_max);
            }
        } else {
            const uint64_t start = (inner == 1ULL) ? (row * cols) : row_start(spec, row);
            for (uint64_t j = tid; j < cols; j += blockDim.x) {
                local = d_combine_minmax(local, OptFloat{x[start + j * inner], 1}, is_max);
            }
        }
        const OptFloat res = d_block_reduce_minmax_f32(local, is_max, sdata);
        if (tid == 0u) out[row] = res.val;
    }
}

__global__ void reduce_prod_kernel(HemeSpec spec, const float * __restrict__ x,
                                   float * __restrict__ out) {
    __shared__ double sdata[kMaxWaves];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const unsigned tid = threadIdx.x;
    const bool vec4 = (inner == 1ULL) && ((cols & 3ULL) == 0ULL) && aligned16(x);
    const uint64_t quads = cols >> 2;

    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        double acc = 1.0;
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            for (uint64_t q = tid; q < quads; q += blockDim.x) {
                const float4 v = src[q];
                acc *= (static_cast<double>(v.x) * static_cast<double>(v.y)) *
                       (static_cast<double>(v.z) * static_cast<double>(v.w));
            }
        } else {
            const uint64_t start = (inner == 1ULL) ? (row * cols) : row_start(spec, row);
            for (uint64_t j = tid; j < cols; j += blockDim.x) {
                acc *= static_cast<double>(x[start + j * inner]);
            }
        }
        const double total = d_block_reduce_prod_f64(acc, sdata);
        if (tid == 0u) out[row] = static_cast<float>(total);
    }
}

__global__ void reduce_arg_kernel(HemeSpec spec, const float * __restrict__ x,
                                  float * __restrict__ out) {
    __shared__ ArgPair sdata[kMaxWaves];
    const bool is_max = (spec.op == HE_ARGMAX);
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const unsigned tid = threadIdx.x;
    const bool vec4 = (inner == 1ULL) && ((cols & 3ULL) == 0ULL) && aligned16(x);
    const uint64_t quads = cols >> 2;

    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        ArgPair local{0.0f, 0ULL, 0};
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            for (uint64_t q = tid; q < quads; q += blockDim.x) {
                const float4 v = src[q];
                const uint64_t base = q << 2;
                local = d_combine_arg(local, ArgPair{v.x, base + 0ULL, 1}, is_max);
                local = d_combine_arg(local, ArgPair{v.y, base + 1ULL, 1}, is_max);
                local = d_combine_arg(local, ArgPair{v.z, base + 2ULL, 1}, is_max);
                local = d_combine_arg(local, ArgPair{v.w, base + 3ULL, 1}, is_max);
            }
        } else {
            const uint64_t start = (inner == 1ULL) ? (row * cols) : row_start(spec, row);
            for (uint64_t j = tid; j < cols; j += blockDim.x) {
                local = d_combine_arg(local, ArgPair{x[start + j * inner], j, 1}, is_max);
            }
        }
        const ArgPair res = d_block_reduce_arg(local, is_max, sdata);
        if (tid == 0u) out[row] = static_cast<float>(res.idx);
    }
}

// --- Indexing, Scatter/Gather, and Top-K Kernels ---

__global__ void gather_axis_kernel(uint64_t outer, uint64_t src_axis, uint64_t idx_axis,
                                   uint64_t inner, const float * __restrict__ src,
                                   const float * __restrict__ index, float * __restrict__ out) {
    const uint64_t count = outer * idx_axis * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t o = (i / inner) / idx_axis;
        uint64_t idx = 0;
        if (decode_index(index[i], src_axis, idx)) {
            out[i] = src[(o * src_axis + idx) * inner + k];
        } else {
            out[i] = 0.0f;
        }
    }
}

__global__ void scatter_add_kernel(uint64_t outer, uint64_t dst_axis, uint64_t idx_axis,
                                   uint64_t inner, const float * __restrict__ index,
                                   const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t count = outer * idx_axis * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t o = (i / inner) / idx_axis;
        uint64_t idx = 0;
        if (decode_index(index[i], dst_axis, idx)) {
            atomicAdd(&out[(o * dst_axis + idx) * inner + k], src[i]);
        }
    }
}

__global__ void index_select_kernel(uint64_t outer, uint64_t src_axis, uint64_t idx_n,
                                    uint64_t inner, const float * __restrict__ src,
                                    const float * __restrict__ indices,
                                    float * __restrict__ out) {
    const uint64_t count = outer * idx_n * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % idx_n;
        const uint64_t o = t / idx_n;
        uint64_t idx = 0;
        if (decode_index(indices[j], src_axis, idx)) {
            out[i] = src[(o * src_axis + idx) * inner + k];
        } else {
            out[i] = 0.0f;
        }
    }
}

__global__ void index_add_kernel(uint64_t outer, uint64_t dst_axis, uint64_t idx_n,
                                 uint64_t inner, const float * __restrict__ indices,
                                 const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t count = outer * idx_n * inner;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = i % inner;
        const uint64_t t = i / inner;
        const uint64_t j = t % idx_n;
        const uint64_t o = t / idx_n;
        uint64_t idx = 0;
        if (decode_index(indices[j], dst_axis, idx)) {
            atomicAdd(&out[(o * dst_axis + idx) * inner + k], src[i]);
        }
    }
}

__global__ void topk_indices_kernel(uint64_t outer, uint64_t src_axis, uint64_t k,
                                    uint64_t inner, bool largest,
                                    const float * __restrict__ src, float * __restrict__ out) {
    const uint64_t slices = outer * inner;
    const uint64_t src_stride = src_axis * inner;
    const uint64_t out_stride = k * inner;
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < slices;
         s += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t o = s / inner;
        const uint64_t m = s % inner;
        const uint64_t sbase = o * src_stride + m;
        const uint64_t obase = o * out_stride + m;
        bool has_prev = false;
        float prev_val = 0.0f;
        uint64_t prev_idx = 0;
        for (uint64_t r = 0; r < k; ++r) {
            bool found = false;
            float best_val = 0.0f;
            uint64_t best_idx = 0;
            for (uint64_t j = 0; j < src_axis; ++j) {
                const float v = src[sbase + j * inner];
                if (has_prev && !topk_better(prev_val, prev_idx, v, j, largest)) continue;
                if (!found || topk_better(v, j, best_val, best_idx, largest)) {
                    best_val = v;
                    best_idx = j;
                    found = true;
                }
            }
            out[obase + r * inner] = static_cast<float>(best_idx);
            prev_val = best_val;
            prev_idx = best_idx;
            has_prev = true;
        }
    }
}

// --- ABI v4 Cast, Dequant, Mixed-Precision Rounding & Finiteness Kernels ---

template <uint32_t SrcDt, uint32_t DstDt>
__global__ void cast_fast_kernel(uint64_t count, const void * __restrict__ src,
                                 void * __restrict__ dst) {
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t tail = quads << 2;

    if constexpr (SrcDt == HE_DTYPE_F32 && (DstDt == HE_DTYPE_F16 || DstDt == HE_DTYPE_BF16)) {
        if (quads > 0ULL && aligned16(src) && aligned8(dst)) {
            const float4 * __restrict__ ps = reinterpret_cast<const float4 *>(src);
            uint2 * __restrict__ pd = reinterpret_cast<uint2 *>(dst);
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 v = ps[i];
                uint16_t h0, h1, h2, h3;
                if constexpr (DstDt == HE_DTYPE_F16) {
                    h0 = f32_to_f16_rne(v.x); h1 = f32_to_f16_rne(v.y);
                    h2 = f32_to_f16_rne(v.z); h3 = f32_to_f16_rne(v.w);
                } else {
                    h0 = f32_to_bf16_rne(v.x); h1 = f32_to_bf16_rne(v.y);
                    h2 = f32_to_bf16_rne(v.z); h3 = f32_to_bf16_rne(v.w);
                }
                pd[i] = uint2{static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                              static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16)};
            }
            for (uint64_t i = tail + tid; i < count; i += stride) {
                const float v = static_cast<const float *>(src)[i];
                static_cast<uint16_t *>(dst)[i] =
                    (DstDt == HE_DTYPE_F16) ? f32_to_f16_rne(v) : f32_to_bf16_rne(v);
            }
            return;
        }
    } else if constexpr ((SrcDt == HE_DTYPE_F16 || SrcDt == HE_DTYPE_BF16) && DstDt == HE_DTYPE_F32) {
        if (quads > 0ULL && aligned8(src) && aligned16(dst)) {
            const uint2 * __restrict__ ps = reinterpret_cast<const uint2 *>(src);
            float4 * __restrict__ pd = reinterpret_cast<float4 *>(dst);
            for (uint64_t i = tid; i < quads; i += stride) {
                const uint2 u = ps[i];
                const uint16_t h0 = static_cast<uint16_t>(u.x & 0xFFFFu);
                const uint16_t h1 = static_cast<uint16_t>(u.x >> 16);
                const uint16_t h2 = static_cast<uint16_t>(u.y & 0xFFFFu);
                const uint16_t h3 = static_cast<uint16_t>(u.y >> 16);
                if constexpr (SrcDt == HE_DTYPE_F16) {
                    pd[i] = float4{f16_to_f32(h0), f16_to_f32(h1), f16_to_f32(h2), f16_to_f32(h3)};
                } else {
                    pd[i] = float4{bf16_to_f32(h0), bf16_to_f32(h1), bf16_to_f32(h2), bf16_to_f32(h3)};
                }
            }
            for (uint64_t i = tail + tid; i < count; i += stride) {
                const uint16_t h = static_cast<const uint16_t *>(src)[i];
                static_cast<float *>(dst)[i] =
                    (SrcDt == HE_DTYPE_F16) ? f16_to_f32(h) : bf16_to_f32(h);
            }
            return;
        }
    } else if constexpr (SrcDt == HE_DTYPE_F32 &&
                         (DstDt == HE_DTYPE_F8_E4M3 || DstDt == HE_DTYPE_F8_E5M2)) {
        if (quads > 0ULL && aligned16(src) && aligned4(dst)) {
            const float4 * __restrict__ ps = reinterpret_cast<const float4 *>(src);
            uint32_t * __restrict__ pd = reinterpret_cast<uint32_t *>(dst);
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 v = ps[i];
                uint8_t b0, b1, b2, b3;
                if constexpr (DstDt == HE_DTYPE_F8_E4M3) {
                    b0 = f32_to_f8_e4m3_rne(v.x); b1 = f32_to_f8_e4m3_rne(v.y);
                    b2 = f32_to_f8_e4m3_rne(v.z); b3 = f32_to_f8_e4m3_rne(v.w);
                } else {
                    b0 = f32_to_f8_e5m2_rne(v.x); b1 = f32_to_f8_e5m2_rne(v.y);
                    b2 = f32_to_f8_e5m2_rne(v.z); b3 = f32_to_f8_e5m2_rne(v.w);
                }
                pd[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                        (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
            }
            for (uint64_t i = tail + tid; i < count; i += stride) {
                const float v = static_cast<const float *>(src)[i];
                static_cast<uint8_t *>(dst)[i] =
                    (DstDt == HE_DTYPE_F8_E4M3) ? f32_to_f8_e4m3_rne(v) : f32_to_f8_e5m2_rne(v);
            }
            return;
        }
    } else if constexpr ((SrcDt == HE_DTYPE_F8_E4M3 || SrcDt == HE_DTYPE_F8_E5M2) &&
                         DstDt == HE_DTYPE_F32) {
        if (quads > 0ULL && aligned4(src) && aligned16(dst)) {
            const uint32_t * __restrict__ ps = reinterpret_cast<const uint32_t *>(src);
            float4 * __restrict__ pd = reinterpret_cast<float4 *>(dst);
            for (uint64_t i = tid; i < quads; i += stride) {
                const uint32_t w = ps[i];
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>((w >> 8) & 0xFFu);
                const uint8_t b2 = static_cast<uint8_t>((w >> 16) & 0xFFu);
                const uint8_t b3 = static_cast<uint8_t>((w >> 24) & 0xFFu);
                if constexpr (SrcDt == HE_DTYPE_F8_E4M3) {
                    pd[i] = float4{f8_e4m3_to_f32(b0), f8_e4m3_to_f32(b1),
                                   f8_e4m3_to_f32(b2), f8_e4m3_to_f32(b3)};
                } else {
                    pd[i] = float4{f8_e5m2_to_f32(b0), f8_e5m2_to_f32(b1),
                                   f8_e5m2_to_f32(b2), f8_e5m2_to_f32(b3)};
                }
            }
            for (uint64_t i = tail + tid; i < count; i += stride) {
                const uint8_t b = static_cast<const uint8_t *>(src)[i];
                static_cast<float *>(dst)[i] =
                    (SrcDt == HE_DTYPE_F8_E4M3) ? f8_e4m3_to_f32(b) : f8_e5m2_to_f32(b);
            }
            return;
        }
    } else if constexpr (SrcDt == HE_DTYPE_I32 && DstDt == HE_DTYPE_I64) {
        if (quads > 0ULL && aligned16(src) && aligned16(dst)) {
            const int4 * __restrict__ ps = reinterpret_cast<const int4 *>(src);
            longlong2 * __restrict__ pd = reinterpret_cast<longlong2 *>(dst);
            for (uint64_t i = tid; i < quads; i += stride) {
                const int4 v = ps[i];
                pd[i * 2ULL + 0ULL] = longlong2{static_cast<long long>(v.x), static_cast<long long>(v.y)};
                pd[i * 2ULL + 1ULL] = longlong2{static_cast<long long>(v.z), static_cast<long long>(v.w)};
            }
            for (uint64_t i = tail + tid; i < count; i += stride) {
                static_cast<int64_t *>(dst)[i] =
                    static_cast<int64_t>(static_cast<const int32_t *>(src)[i]);
            }
            return;
        }
    } else if constexpr (SrcDt == HE_DTYPE_I64 && DstDt == HE_DTYPE_I32) {
        if (quads > 0ULL && aligned16(src) && aligned16(dst)) {
            const longlong2 * __restrict__ ps = reinterpret_cast<const longlong2 *>(src);
            int4 * __restrict__ pd = reinterpret_cast<int4 *>(dst);
            for (uint64_t i = tid; i < quads; i += stride) {
                const longlong2 a = ps[i * 2ULL + 0ULL];
                const longlong2 b = ps[i * 2ULL + 1ULL];
                pd[i] = int4{static_cast<int32_t>(a.x), static_cast<int32_t>(a.y),
                             static_cast<int32_t>(b.x), static_cast<int32_t>(b.y)};
            }
            for (uint64_t i = tail + tid; i < count; i += stride) {
                static_cast<int32_t *>(dst)[i] =
                    static_cast<int32_t>(static_cast<const int64_t *>(src)[i]);
            }
            return;
        }
    }

    for (uint64_t i = tid; i < count; i += stride) {
        if constexpr (SrcDt == HE_DTYPE_I32 && DstDt == HE_DTYPE_I64) {
            static_cast<int64_t *>(dst)[i] =
                static_cast<int64_t>(static_cast<const int32_t *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_I64 && DstDt == HE_DTYPE_I32) {
            static_cast<int32_t *>(dst)[i] =
                static_cast<int32_t>(static_cast<const int64_t *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_F32 && DstDt == HE_DTYPE_F16) {
            static_cast<uint16_t *>(dst)[i] = f32_to_f16_rne(static_cast<const float *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_F16 && DstDt == HE_DTYPE_F32) {
            static_cast<float *>(dst)[i] = f16_to_f32(static_cast<const uint16_t *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_F32 && DstDt == HE_DTYPE_BF16) {
            static_cast<uint16_t *>(dst)[i] = f32_to_bf16_rne(static_cast<const float *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_BF16 && DstDt == HE_DTYPE_F32) {
            static_cast<float *>(dst)[i] = bf16_to_f32(static_cast<const uint16_t *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_F32 && DstDt == HE_DTYPE_F8_E4M3) {
            static_cast<uint8_t *>(dst)[i] = f32_to_f8_e4m3_rne(static_cast<const float *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_F8_E4M3 && DstDt == HE_DTYPE_F32) {
            static_cast<float *>(dst)[i] = f8_e4m3_to_f32(static_cast<const uint8_t *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_F32 && DstDt == HE_DTYPE_F8_E5M2) {
            static_cast<uint8_t *>(dst)[i] = f32_to_f8_e5m2_rne(static_cast<const float *>(src)[i]);
        } else if constexpr (SrcDt == HE_DTYPE_F8_E5M2 && DstDt == HE_DTYPE_F32) {
            static_cast<float *>(dst)[i] = f8_e5m2_to_f32(static_cast<const uint8_t *>(src)[i]);
        }
    }
}

template <uint32_t Mode>
__global__ void round_f32_kernel(uint64_t count, const float * __restrict__ src,
                                 float * __restrict__ dst) {
    auto r1 = [](float v) -> float {
        if constexpr (Mode == HE_MATH_TF32) return f32_round_tf32(v);
        else if constexpr (Mode == HE_MATH_FP8_E4M3) return f8_e4m3_to_f32(f32_to_f8_e4m3_rne(v));
        else return f8_e5m2_to_f32(f32_to_f8_e5m2_rne(v));
    };
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(src) && aligned16(dst)) {
        const float4 * __restrict__ ps = reinterpret_cast<const float4 *>(src);
        float4 * __restrict__ pd = reinterpret_cast<float4 *>(dst);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 v = ps[i];
            pd[i] = float4{r1(v.x), r1(v.y), r1(v.z), r1(v.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) dst[i] = r1(src[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) dst[i] = r1(src[i]);
}

__global__ void cast_scalar_kernel(uint32_t src_dtype, uint32_t dst_dtype, uint64_t count,
                                   const void * __restrict__ src, void * __restrict__ dst) {
    const uint32_t via = value_dtype(src_dtype, dst_dtype);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        copy_scalar(via, dst, dst_dtype, i, src, src_dtype, i);
    }
}

__global__ void dequant_block_kernel(uint32_t src_dtype, uint32_t dst_dtype, uint64_t count,
                                     const uint8_t * __restrict__ src, void * __restrict__ dst) {
    __shared__ float sNf4[16];
    if (threadIdx.x < 16u) sNf4[threadIdx.x] = nf4_dequant_nibble(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t blk = i >> 5;
        const uint32_t lane = static_cast<uint32_t>(i & 31ULL);
        float val = 0.0f;
        if (src_dtype == HE_DTYPE_Q4_0) {
            const uint8_t *p = src + blk * 18ULL;
            const float d = f16_to_f32(load_u16_le(p));
            const uint8_t packed = p[2 + (lane & 15u)];
            const int nib = (lane < 16u ? (packed & 0x0Fu) : (packed >> 4)) - 8;
            val = static_cast<float>(nib) * d;
        } else if (src_dtype == HE_DTYPE_Q4_NF4) {
            const uint8_t *p = src + blk * 18ULL;
            const float d = f16_to_f32(load_u16_le(p));
            const uint8_t packed = p[2 + (lane >> 1)];
            const uint32_t nib = (lane & 1u) == 0u ? (packed & 0x0Fu) : (packed >> 4);
            val = sNf4[nib] * d;
        } else if (src_dtype == HE_DTYPE_Q8_0) {
            const uint8_t *p = src + blk * 34ULL;
            const float d = f16_to_f32(load_u16_le(p));
            val = static_cast<float>(static_cast<int8_t>(p[2 + lane])) * d;
        }
        store_f32_as_scalar(dst, dst_dtype, i, val);
    }
}

// --- ABI v4 Quantized GEMM Kernels (M-tiled 4-row weight reuse, float4 A loads, zero-barrier shuffles) ---

template <uint32_t Kind, uint32_t Mt>
__global__ void qmatmul_block_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t a_dtype, uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    void * __restrict__ Out) {
    constexpr uint32_t Rows = 4u;
    constexpr uint64_t kBlockBytes = (Kind == HE_QUANT_Q8_0) ? 34ULL : 18ULL;
    __shared__ float sNf4[Kind == HE_QUANT_W4A16_NF4 ? 16 : 1];
    __shared__ float sA[Mt][128];
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    if constexpr (Kind == HE_QUANT_W4A16_NF4) {
        if (ty == 0u && tx < 16u) sNf4[tx] = nf4_dequant_nibble(static_cast<uint8_t>(tx));
        __syncthreads();
    } else {
        (void)sNf4;
    }

    const uint64_t n_blocks_k = K >> 5;
    const uint64_t row_bytes = n_blocks_k * kBlockBytes;
    const bool a_vec4 = (a_dtype == HE_DTYPE_F32) && aligned16(A);
    const float4 * __restrict__ A4 = a_vec4 ? reinterpret_cast<const float4 *>(A) : nullptr;
    const uint64_t K4 = K >> 2;

    auto dequant_one = [&](const uint8_t *p) -> float {
        const float d = f16_to_f32(load_u16_le(p));
        if constexpr (Kind == HE_QUANT_Q4_0) {
            const uint8_t packed = p[2 + (tx & 15u)];
            const int nib = (tx < 16u ? (packed & 0x0Fu) : (packed >> 4)) - 8;
            return static_cast<float>(nib) * d;
        } else if constexpr (Kind == HE_QUANT_W4A16_NF4) {
            const uint8_t packed = p[2 + (tx >> 1)];
            const uint32_t nib = (tx & 1u) == 0u ? (packed & 0x0Fu) : (packed >> 4);
            return sNf4[nib] * d;
        } else {
            return static_cast<float>(static_cast<int8_t>(p[2 + tx])) * d;
        }
    };

    for (uint64_t m_base = uint64_t(blockIdx.y) * Mt; m_base < M;
         m_base += uint64_t(gridDim.y) * Mt) {
        for (uint64_t n_base = uint64_t(blockIdx.x) * Rows; n_base < N;
             n_base += uint64_t(gridDim.x) * Rows) {
            const uint64_t n = n_base + ty;
            const uint8_t *w_row = (n < N) ? (W + n * row_bytes) : nullptr;
            float acc[Mt];
#pragma unroll
            for (uint32_t mr = 0; mr < Mt; ++mr) acc[mr] = 0.0f;

            uint64_t blk = 0;
            if (a_vec4) {
                for (; blk + 4ULL <= n_blocks_k; blk += 4ULL) {
                    if constexpr (Mt == 4u) {
                        const uint32_t mr = tid >> 5;
                        const uint32_t qd = tid & 31u;
                        float4 v{0.0f, 0.0f, 0.0f, 0.0f};
                        if (m_base + mr < M) v = A4[(m_base + mr) * K4 + (blk << 3) + qd];
                        const uint32_t kloc = qd << 2;
                        sA[mr][kloc + 0u] = v.x;
                        sA[mr][kloc + 1u] = v.y;
                        sA[mr][kloc + 2u] = v.z;
                        sA[mr][kloc + 3u] = v.w;
                    } else {
                        if (tid < 32u) {
                            const float4 v = A4[m_base * K4 + (blk << 3) + tid];
                            const uint32_t kloc = tid << 2;
                            sA[0][kloc + 0u] = v.x;
                            sA[0][kloc + 1u] = v.y;
                            sA[0][kloc + 2u] = v.z;
                            sA[0][kloc + 3u] = v.w;
                        }
                    }
                    __syncthreads();
                    if (w_row) {
#pragma unroll
                        for (uint32_t b4 = 0; b4 < 4u; ++b4) {
                            const float wv = dequant_one(w_row + (blk + b4) * kBlockBytes);
                            const uint32_t kloc = (b4 << 5) + tx;
#pragma unroll
                            for (uint32_t mr = 0; mr < Mt; ++mr) {
                                acc[mr] = fmaf(sA[mr][kloc], wv, acc[mr]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            for (; blk < n_blocks_k; ++blk) {
                if constexpr (Mt == 4u) {
                    const uint64_t m = m_base + ty;
                    sA[ty][tx] = (m < M) ? load_scalar_as_f32(A, a_dtype, m * K + (blk << 5) + tx) : 0.0f;
                } else {
                    if (ty == 0u) sA[0][tx] = load_scalar_as_f32(A, a_dtype, m_base * K + (blk << 5) + tx);
                }
                __syncthreads();
                if (w_row) {
                    const float wv = dequant_one(w_row + blk * kBlockBytes);
#pragma unroll
                    for (uint32_t mr = 0; mr < Mt; ++mr) {
                        acc[mr] = fmaf(sA[mr][tx], wv, acc[mr]);
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (uint32_t mr = 0; mr < Mt; ++mr) {
                const float sum = d_row32_reduce_sum_f32(acc[mr]);
                if (m_base + mr < M && n < N && tx == 0u) {
                    store_f32_as_scalar(Out, out_dtype, (m_base + mr) * N + n, sum);
                }
            }
        }
    }
}

template <uint32_t Mt>
__global__ void qmatmul_w4a16_int4_kernel(
    uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
    uint32_t a_dtype, uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    constexpr uint32_t Rows = 4u;
    __shared__ float sA[Mt][128];
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    const uint64_t row_bytes = K >> 1;
    const uint64_t num_groups = K / group_size;
    const bool a_vec4 = (a_dtype == HE_DTYPE_F32) && ((K & 3ULL) == 0ULL) && aligned16(A);
    const float4 * __restrict__ A4 = a_vec4 ? reinterpret_cast<const float4 *>(A) : nullptr;
    const uint64_t K4 = K >> 2;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Mt; m_base < M;
         m_base += uint64_t(gridDim.y) * Mt) {
        for (uint64_t n_base = uint64_t(blockIdx.x) * Rows; n_base < N;
             n_base += uint64_t(gridDim.x) * Rows) {
            const uint64_t n = n_base + ty;
            const uint8_t *w_row = (n < N) ? (W + n * row_bytes) : nullptr;
            const float *sc_row = (n < N) ? (scales + n * num_groups) : nullptr;
            float acc[Mt];
#pragma unroll
            for (uint32_t mr = 0; mr < Mt; ++mr) acc[mr] = 0.0f;

            uint64_t k_base = 0;
            if (a_vec4) {
                for (; k_base + 128ULL <= K; k_base += 128ULL) {
                    if constexpr (Mt == 4u) {
                        const uint32_t mr = tid >> 5;
                        const uint32_t qd = tid & 31u;
                        float4 v{0.0f, 0.0f, 0.0f, 0.0f};
                        if (m_base + mr < M) v = A4[(m_base + mr) * K4 + (k_base >> 2) + qd];
                        const uint32_t kloc = qd << 2;
                        sA[mr][kloc + 0u] = v.x;
                        sA[mr][kloc + 1u] = v.y;
                        sA[mr][kloc + 2u] = v.z;
                        sA[mr][kloc + 3u] = v.w;
                    } else {
                        if (tid < 32u) {
                            const float4 v = A4[m_base * K4 + (k_base >> 2) + tid];
                            const uint32_t kloc = tid << 2;
                            sA[0][kloc + 0u] = v.x;
                            sA[0][kloc + 1u] = v.y;
                            sA[0][kloc + 2u] = v.z;
                            sA[0][kloc + 3u] = v.w;
                        }
                    }
                    __syncthreads();
                    if (w_row) {
#pragma unroll
                        for (uint32_t b4 = 0; b4 < 4u; ++b4) {
                            const uint32_t kloc = (b4 << 5) + tx;
                            const uint64_t k = k_base + kloc;
                            const uint8_t packed = w_row[k >> 1];
                            const int nib = ((k & 1ULL) == 0ULL ? (packed & 0x0Fu) : (packed >> 4)) - 8;
                            const float wv = static_cast<float>(nib) * sc_row[k / group_size];
#pragma unroll
                            for (uint32_t mr = 0; mr < Mt; ++mr) {
                                acc[mr] = fmaf(sA[mr][kloc], wv, acc[mr]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            for (; k_base < K; k_base += 32ULL) {
                const uint64_t k = k_base + tx;
                if constexpr (Mt == 4u) {
                    const uint64_t m = m_base + ty;
                    sA[ty][tx] = (m < M && k < K) ? load_scalar_as_f32(A, a_dtype, m * K + k) : 0.0f;
                } else {
                    if (ty == 0u) sA[0][tx] = (k < K) ? load_scalar_as_f32(A, a_dtype, m_base * K + k) : 0.0f;
                }
                __syncthreads();
                if (w_row && k < K) {
                    const uint8_t packed = w_row[k >> 1];
                    const int nib = ((k & 1ULL) == 0ULL ? (packed & 0x0Fu) : (packed >> 4)) - 8;
                    const float wv = static_cast<float>(nib) * sc_row[k / group_size];
#pragma unroll
                    for (uint32_t mr = 0; mr < Mt; ++mr) {
                        acc[mr] = fmaf(sA[mr][tx], wv, acc[mr]);
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (uint32_t mr = 0; mr < Mt; ++mr) {
                const float sum = d_row32_reduce_sum_f32(acc[mr]);
                if (m_base + mr < M && n < N && tx == 0u) {
                    store_f32_as_scalar(Out, out_dtype, (m_base + mr) * N + n, sum);
                }
            }
        }
    }
}

template <uint32_t Mt>
__global__ void qmatmul_w8a8_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t out_dtype, bool per_channel,
    const int8_t * __restrict__ A,
    const int8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    constexpr uint32_t Rows = 4u;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const bool vec4 = ((K & 3ULL) == 0ULL) && aligned4(A) && aligned4(W);
    const uint64_t K4 = K >> 2;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Mt; m_base < M;
         m_base += uint64_t(gridDim.y) * Mt) {
        float sa[Mt];
#pragma unroll
        for (uint32_t mr = 0; mr < Mt; ++mr) {
            sa[mr] = (m_base + mr < M) ? (per_channel ? scales[m_base + mr] : scales[0]) : 0.0f;
        }
        for (uint64_t n_base = uint64_t(blockIdx.x) * Rows; n_base < N;
             n_base += uint64_t(gridDim.x) * Rows) {
            const uint64_t n = n_base + ty;
            int64_t acc[Mt];
#pragma unroll
            for (uint32_t mr = 0; mr < Mt; ++mr) acc[mr] = 0;

            if (n < N) {
                if (vec4) {
                    const uint32_t *w4 = reinterpret_cast<const uint32_t *>(W + n * K);
                    for (uint64_t q = tx; q < K4; q += 32ULL) {
                        const uint32_t wv = w4[q];
                        const int32_t w0 = static_cast<int8_t>(wv & 0xFFu);
                        const int32_t w1 = static_cast<int8_t>((wv >> 8) & 0xFFu);
                        const int32_t w2 = static_cast<int8_t>((wv >> 16) & 0xFFu);
                        const int32_t w3 = static_cast<int8_t>((wv >> 24) & 0xFFu);
#pragma unroll
                        for (uint32_t mr = 0; mr < Mt; ++mr) {
                            if (m_base + mr < M) {
                                const uint32_t av =
                                    reinterpret_cast<const uint32_t *>(A + (m_base + mr) * K)[q];
                                const int32_t dp =
                                    static_cast<int32_t>(static_cast<int8_t>(av & 0xFFu)) * w0 +
                                    static_cast<int32_t>(static_cast<int8_t>((av >> 8) & 0xFFu)) * w1 +
                                    static_cast<int32_t>(static_cast<int8_t>((av >> 16) & 0xFFu)) * w2 +
                                    static_cast<int32_t>(static_cast<int8_t>((av >> 24) & 0xFFu)) * w3;
                                acc[mr] += static_cast<int64_t>(dp);
                            }
                        }
                    }
                } else {
                    const int8_t *w_row = W + n * K;
                    for (uint64_t k = tx; k < K; k += 32ULL) {
                        const int64_t wv = static_cast<int64_t>(w_row[k]);
#pragma unroll
                        for (uint32_t mr = 0; mr < Mt; ++mr) {
                            if (m_base + mr < M) {
                                acc[mr] += static_cast<int64_t>(A[(m_base + mr) * K + k]) * wv;
                            }
                        }
                    }
                }
            }
            const float sb = (n < N) ? (per_channel ? scales[M + n] : scales[1]) : 0.0f;
#pragma unroll
            for (uint32_t mr = 0; mr < Mt; ++mr) {
                const int64_t sum = d_row32_reduce_sum_i64(acc[mr]);
                if (m_base + mr < M && n < N && tx == 0u) {
                    store_f32_as_scalar(Out, out_dtype, (m_base + mr) * N + n,
                                        static_cast<float>(sum) * sa[mr] * sb);
                }
            }
        }
    }
}

// --- ABI v4 Conv3d, Grouped GEMM, and PagedAttention Kernels ---

struct Conv3dParams {
    uint32_t N, D, H, W, C_in;
    uint32_t out_D, out_H, out_W, C_out;
    uint32_t kD, kH, kW;
    uint32_t sd, sh, sw;
    uint32_t pd, ph, pw;
    uint32_t dd, dh, dw;
    uint32_t groups;
    uint32_t x_dtype, w_dtype, b_dtype, out_dtype;
};

// 32x64 tiled Conv3d (2x4 register blocking, hoisted voxel coords, float4 weight loads).
__global__ void conv3d_kernel(
    Conv3dParams p,
    const void * __restrict__ x,
    const void * __restrict__ weight,
    const void * __restrict__ bias,
    void * __restrict__ out) {
    constexpr uint32_t Tm = 32u;
    constexpr uint32_t Tn = 64u;
    constexpr uint32_t Tk = 16u;

    __shared__ float sA[Tm][Tk + 1];
    __shared__ float sB[Tk][Tn + 1];
    __shared__ uint32_t sBN[Tm];
    __shared__ uint32_t sOD[Tm];
    __shared__ uint32_t sOH[Tm];
    __shared__ uint32_t sOW[Tm];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const uint32_t c_in_g = p.C_in / p.groups;
    const uint32_t c_out_g = p.C_out / p.groups;
    const uint64_t hw_out = uint64_t(p.out_H) * p.out_W;
    const uint64_t dhw_out = uint64_t(p.out_D) * hw_out;
    const uint64_t M = uint64_t(p.N) * dhw_out;
    const uint32_t kw_c = p.kW * c_in_g;
    const uint32_t khw_c = p.kH * kw_c;
    const uint32_t K = p.kD * khw_c;
    const bool w_vec4 = (p.w_dtype == HE_DTYPE_F32) && ((p.C_out & 3u) == 0u) &&
                        ((c_out_g & 3u) == 0u) && aligned16(weight);

    const uint32_t mr_load = tid >> 4;
    const uint32_t kc_load = tid & 15u;
    const uint32_t kr_b = tid >> 4;
    const uint32_t nc_b = (tid & 15u) << 2;

    for (uint32_t g = blockIdx.z; g < p.groups; g += gridDim.z) {
        const uint32_t ic_base = g * c_in_g;
        const uint32_t oc_base = g * c_out_g;

        for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
             m_base += uint64_t(gridDim.y) * Tm) {
            if (tid < Tm) {
                const uint64_t m_idx = m_base + tid;
                if (m_idx < M) {
                    const uint64_t bn = m_idx / dhw_out;
                    const uint64_t rem_d = m_idx - bn * dhw_out;
                    const uint64_t od = rem_d / hw_out;
                    const uint64_t rem_h = rem_d - od * hw_out;
                    const uint64_t oh = rem_h / p.out_W;
                    const uint64_t ow = rem_h - oh * p.out_W;
                    sBN[tid] = static_cast<uint32_t>(bn);
                    sOD[tid] = static_cast<uint32_t>(od);
                    sOH[tid] = static_cast<uint32_t>(oh);
                    sOW[tid] = static_cast<uint32_t>(ow);
                } else {
                    sBN[tid] = 0u; sOD[tid] = 0u; sOH[tid] = 0u; sOW[tid] = 0u;
                }
            }
            __syncthreads();

            for (uint32_t n_base = blockIdx.x * Tn; n_base < c_out_g; n_base += gridDim.x * Tn) {
                float acc[2][4];
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) acc[i][j] = 0.0f;
                }

                for (uint32_t k_base = 0; k_base < K; k_base += Tk) {
                    const uint32_t k_a = k_base + kc_load;
                    uint32_t kd = 0u, kh = 0u, kw = 0u, ic = 0u;
                    const bool ka_ok = (k_a < K);
                    if (ka_ok) {
                        kd = k_a / khw_c;
                        const uint32_t rem_k = k_a - kd * khw_c;
                        kh = rem_k / kw_c;
                        const uint32_t rem_w = rem_k - kh * kw_c;
                        kw = rem_w / c_in_g;
                        ic = rem_w - kw * c_in_g;
                    }
#pragma unroll
                    for (uint32_t p_idx = 0; p_idx < 2u; ++p_idx) {
                        const uint32_t mr = mr_load + p_idx * 16u;
                        const uint64_t m_idx = m_base + mr;
                        float aval = 0.0f;
                        if (ka_ok && m_idx < M) {
                            const uint64_t id = uint64_t(sOD[mr]) * p.sd + uint64_t(kd) * p.dd;
                            const uint64_t ih = uint64_t(sOH[mr]) * p.sh + uint64_t(kh) * p.dh;
                            const uint64_t iw = uint64_t(sOW[mr]) * p.sw + uint64_t(kw) * p.dw;
                            if (id >= p.pd && ih >= p.ph && iw >= p.pw) {
                                const uint64_t sd_i = id - p.pd;
                                const uint64_t sh_i = ih - p.ph;
                                const uint64_t sw_i = iw - p.pw;
                                if (sd_i < p.D && sh_i < p.H && sw_i < p.W) {
                                    const uint64_t x_off =
                                        (((uint64_t(sBN[mr]) * p.D + sd_i) * p.H + sh_i) * p.W + sw_i) * p.C_in +
                                        ic_base + ic;
                                    aval = load_scalar_as_f32(x, p.x_dtype, x_off);
                                }
                            }
                        }
                        sA[mr][kc_load] = aval;
                    }

                    const uint32_t k_b = k_base + kr_b;
                    const uint32_t oc_local = n_base + nc_b;
                    if (w_vec4 && k_b < K && oc_local + 3u < c_out_g) {
                        const float4 w4 = reinterpret_cast<const float4 *>(
                            static_cast<const float *>(weight) + uint64_t(k_b) * p.C_out + oc_base + oc_local)[0];
                        sB[kr_b][nc_b + 0u] = w4.x;
                        sB[kr_b][nc_b + 1u] = w4.y;
                        sB[kr_b][nc_b + 2u] = w4.z;
                        sB[kr_b][nc_b + 3u] = w4.w;
                    } else {
#pragma unroll
                        for (uint32_t c = 0; c < 4u; ++c) {
                            const uint32_t ocl = oc_local + c;
                            sB[kr_b][nc_b + c] = (k_b < K && ocl < c_out_g)
                                ? load_scalar_as_f32(weight, p.w_dtype, uint64_t(k_b) * p.C_out + oc_base + ocl)
                                : 0.0f;
                        }
                    }
                    __syncthreads();

#pragma unroll
                    for (uint32_t kk = 0; kk < Tk; ++kk) {
                        const float a0 = sA[ty][kk];
                        const float a1 = sA[ty + 16u][kk];
                        const float b0 = sB[kk][tx];
                        const float b1 = sB[kk][tx + 16u];
                        const float b2 = sB[kk][tx + 32u];
                        const float b3 = sB[kk][tx + 48u];
                        acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
                        acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
                        acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
                        acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
                    }
                    __syncthreads();
                }

                float bv[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t ocl = n_base + tx + j * 16u;
                    bv[j] = (bias && ocl < c_out_g) ? load_scalar_as_f32(bias, p.b_dtype, oc_base + ocl) : 0.0f;
                }
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
                    const uint64_t m_idx = m_base + ty + i * 16u;
                    if (m_idx < M) {
                        const uint64_t out_row = m_idx * p.C_out;
#pragma unroll
                        for (uint32_t j = 0; j < 4u; ++j) {
                            const uint32_t ocl = n_base + tx + j * 16u;
                            if (ocl < c_out_g) {
                                store_f32_as_scalar(out, p.out_dtype, out_row + oc_base + ocl, acc[i][j] + bv[j]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// 32x64 tiled Grouped GEMM (2x4 register blocking, float4 X and W loads).
__global__ void grouped_gemm_kernel(
    uint32_t E, uint64_t total_tokens, uint64_t N, uint64_t K,
    bool trans_b,
    uint32_t x_dtype, uint32_t w_dtype, uint32_t off_dtype, uint32_t out_dtype,
    const void * __restrict__ X,
    const void * __restrict__ W,
    const void * __restrict__ offsets,
    void * __restrict__ Out) {
    constexpr uint32_t Tm = 32u;
    constexpr uint32_t Tn = 64u;
    constexpr uint32_t Tk = 16u;

    __shared__ float sA[Tm][Tk + 1];
    __shared__ float sB[Tk][Tn + 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const bool x_vec4 = (x_dtype == HE_DTYPE_F32) && ((K & 3ULL) == 0ULL) && aligned16(X);
    const bool w_vec4_nt = (!trans_b) && (w_dtype == HE_DTYPE_F32) && ((N & 3ULL) == 0ULL) && aligned16(W);
    const bool w_vec4_t = trans_b && (w_dtype == HE_DTYPE_F32) && ((K & 3ULL) == 0ULL) && aligned16(W);

    for (uint32_t e = blockIdx.z; e < E; e += gridDim.z) {
        const int64_t start_i = load_index_i64(offsets, off_dtype, e);
        const int64_t end_i = load_index_i64(offsets, off_dtype, e + 1u);
        if (start_i < 0 || end_i <= start_i) continue;
        const uint64_t t_start = static_cast<uint64_t>(start_i);
        const uint64_t t_end = static_cast<uint64_t>(end_i) < total_tokens
                                   ? static_cast<uint64_t>(end_i)
                                   : total_tokens;
        if (t_start >= t_end) continue;
        const uint64_t expert_m = t_end - t_start;
        const uint64_t w_base = uint64_t(e) * K * N;

        for (uint64_t m_rel = uint64_t(blockIdx.y) * Tm; m_rel < expert_m;
             m_rel += uint64_t(gridDim.y) * Tm) {
            for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                 n_base += uint64_t(gridDim.x) * Tn) {
                float acc[2][4];
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) acc[i][j] = 0.0f;
                }

                for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                    if (x_vec4) {
                        if (tid < 128u) {
                            const uint32_t mr = tid >> 2;
                            const uint32_t kc = (tid & 3u) << 2;
                            const uint64_t m_tok = t_start + m_rel + mr;
                            float4 v{0.0f, 0.0f, 0.0f, 0.0f};
                            if (m_tok < t_end && k_base + kc + 3ULL < K) {
                                v = reinterpret_cast<const float4 *>(
                                    static_cast<const float *>(X) + m_tok * K + k_base + kc)[0];
                            }
                            sA[mr][kc + 0u] = v.x; sA[mr][kc + 1u] = v.y;
                            sA[mr][kc + 2u] = v.z; sA[mr][kc + 3u] = v.w;
                        }
                    } else {
                        const uint32_t mr0 = tid >> 4;
                        const uint32_t kc = tid & 15u;
                        const uint64_t k_a = k_base + kc;
#pragma unroll
                        for (uint32_t p_idx = 0; p_idx < 2u; ++p_idx) {
                            const uint32_t mr = mr0 + p_idx * 16u;
                            const uint64_t m_tok = t_start + m_rel + mr;
                            sA[mr][kc] = (m_tok < t_end && k_a < K)
                                             ? load_scalar_as_f32(X, x_dtype, m_tok * K + k_a)
                                             : 0.0f;
                        }
                    }

                    if (w_vec4_nt) {
                        const uint32_t kr = tid >> 4;
                        const uint32_t nc = (tid & 15u) << 2;
                        const uint64_t k_b = k_base + kr;
                        float4 w4{0.0f, 0.0f, 0.0f, 0.0f};
                        if (k_b < K && n_base + nc + 3ULL < N) {
                            w4 = reinterpret_cast<const float4 *>(
                                static_cast<const float *>(W) + w_base + k_b * N + n_base + nc)[0];
                        }
                        sB[kr][nc + 0u] = w4.x; sB[kr][nc + 1u] = w4.y;
                        sB[kr][nc + 2u] = w4.z; sB[kr][nc + 3u] = w4.w;
                    } else if (w_vec4_t) {
                        const uint32_t nc = tid >> 2;
                        const uint32_t kr = (tid & 3u) << 2;
                        const uint64_t n_idx = n_base + nc;
                        float4 w4{0.0f, 0.0f, 0.0f, 0.0f};
                        if (n_idx < N && k_base + kr + 3ULL < K) {
                            w4 = reinterpret_cast<const float4 *>(
                                static_cast<const float *>(W) + w_base + n_idx * K + k_base + kr)[0];
                        }
                        sB[kr + 0u][nc] = w4.x; sB[kr + 1u][nc] = w4.y;
                        sB[kr + 2u][nc] = w4.z; sB[kr + 3u][nc] = w4.w;
                    } else {
                        const uint32_t kr = tid >> 4;
                        const uint32_t nc = (tid & 15u) << 2;
                        const uint64_t k_b = k_base + kr;
#pragma unroll
                        for (uint32_t c = 0; c < 4u; ++c) {
                            const uint64_t n_idx = n_base + nc + c;
                            float bv = 0.0f;
                            if (k_b < K && n_idx < N) {
                                const uint64_t wi = trans_b ? (w_base + n_idx * K + k_b)
                                                            : (w_base + k_b * N + n_idx);
                                bv = load_scalar_as_f32(W, w_dtype, wi);
                            }
                            sB[kr][nc + c] = bv;
                        }
                    }
                    __syncthreads();

#pragma unroll
                    for (uint32_t kk = 0; kk < Tk; ++kk) {
                        const float a0 = sA[ty][kk];
                        const float a1 = sA[ty + 16u][kk];
                        const float b0 = sB[kk][tx];
                        const float b1 = sB[kk][tx + 16u];
                        const float b2 = sB[kk][tx + 32u];
                        const float b3 = sB[kk][tx + 48u];
                        acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
                        acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
                        acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
                        acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
                    }
                    __syncthreads();
                }

#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
                    const uint64_t m_tok = t_start + m_rel + ty + i * 16u;
                    if (m_tok < t_end) {
#pragma unroll
                        for (uint32_t j = 0; j < 4u; ++j) {
                            const uint64_t n_idx = n_base + tx + j * 16u;
                            if (n_idx < N) {
                                store_f32_as_scalar(Out, out_dtype, m_tok * N + n_idx, acc[i][j]);
                            }
                        }
                    }
                }
            }
        }
    }
}

struct PagedAttnParams {
    uint32_t num_seqs;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t Dh;
    uint32_t num_blocks;
    uint32_t block_size;
    uint32_t max_blocks_per_seq;
    uint32_t sliding_window;
    float scale;
    uint32_t q_dtype;
    uint32_t kv_dtype;
    uint32_t meta_dtype;
    uint32_t out_dtype;
};

// Wavefront-shuffle + float4 PagedAttention decode kernel (block = (32, 8), zero barriers in token loop).
__global__ void paged_attn_kernel(
    PagedAttnParams p,
    const void * __restrict__ Q,
    const void * __restrict__ KV_pool,
    const void * __restrict__ meta,
    void * __restrict__ O) {
    constexpr uint32_t Groups = 8u;
    __shared__ float sQ[256];
    __shared__ float sGroupM[Groups];
    __shared__ float sGroupL[Groups];
    __shared__ float sGroupO[Groups][256];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    const uint32_t group = p.Hq / p.Hkv;
    const uint64_t kv_plane_stride = uint64_t(p.Hkv) * p.block_size * p.Dh;
    const uint64_t kv_block_stride = 2ULL * kv_plane_stride;
    const bool kv_vec4 = (p.kv_dtype == HE_DTYPE_F32) && ((p.Dh & 3u) == 0u) && aligned16(KV_pool);
    const float4 * __restrict__ KV4 = kv_vec4 ? reinterpret_cast<const float4 *>(KV_pool) : nullptr;
    const uint32_t Dh4 = p.Dh >> 2;

    for (uint32_t seq = blockIdx.y; seq < p.num_seqs; seq += gridDim.y) {
        const int64_t ctx_i = load_index_i64(meta, p.meta_dtype, seq);
        const uint32_t max_ctx = p.max_blocks_per_seq * p.block_size;
        const uint32_t ctx_len = (ctx_i > 0)
            ? (static_cast<uint64_t>(ctx_i) < max_ctx ? static_cast<uint32_t>(ctx_i) : max_ctx)
            : 0u;
        const uint32_t start_tok =
            (p.sliding_window > 0u && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0u;

        for (uint32_t h = blockIdx.x; h < p.Hq; h += gridDim.x) {
            const uint32_t h_kv = h / group;
            const uint64_t q_base = (uint64_t(seq) * p.Hq + h) * p.Dh;

            if (tid < p.Dh) {
                sQ[tid] = load_scalar_as_f32(Q, p.q_dtype, q_base + tid) * p.scale;
            }
            __syncthreads();

            float m_w = -INFINITY;
            float l_w = 0.0f;

            if (kv_vec4) {
                float4 acc4[2] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                for (uint32_t t_base = start_tok; t_base < ctx_len; t_base += Groups) {
                    const uint32_t tok = t_base + ty;
                    uint64_t k_base4 = 0, v_base4 = 0;
                    bool valid_blk = false;
                    if (tok < ctx_len) {
                        const uint32_t lblk = tok / p.block_size;
                        const uint32_t boff = tok - lblk * p.block_size;
                        const int64_t pblk_i = load_index_i64(
                            meta, p.meta_dtype,
                            uint64_t(p.num_seqs) + uint64_t(seq) * p.max_blocks_per_seq + lblk);
                        if (pblk_i >= 0 && static_cast<uint64_t>(pblk_i) < p.num_blocks) {
                            valid_blk = true;
                            const uint64_t off_in_plane = (uint64_t(h_kv) * p.block_size + boff) * p.Dh;
                            const uint64_t k_base = uint64_t(pblk_i) * kv_block_stride + off_in_plane;
                            k_base4 = k_base >> 2;
                            v_base4 = (k_base + kv_plane_stride) >> 2;
                        }
                    }

                    float dot = 0.0f;
                    if (valid_blk) {
#pragma unroll
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t qd = tx + c * 32u;
                            if (qd < Dh4) {
                                const uint32_t d = qd << 2;
                                const float4 kv = KV4[k_base4 + qd];
                                dot = fmaf(sQ[d + 0u], kv.x, dot);
                                dot = fmaf(sQ[d + 1u], kv.y, dot);
                                dot = fmaf(sQ[d + 2u], kv.z, dot);
                                dot = fmaf(sQ[d + 3u], kv.w, dot);
                            }
                        }
                    }
                    const float score = d_row32_reduce_sum_f32(dot);
                    if (valid_blk) {
                        const float m_new = fmaxf(m_w, score);
                        const float al = (m_w == -INFINITY || m_new == -INFINITY)
                                             ? 0.0f
                                             : expf(m_w - m_new);
                        const float pv = score == -INFINITY ? 0.0f : expf(score - m_new);
                        l_w = l_w * al + pv;
                        m_w = m_new;
#pragma unroll
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t qd = tx + c * 32u;
                            if (qd < Dh4) {
                                const float4 vv = KV4[v_base4 + qd];
                                acc4[c].x = fmaf(pv, vv.x, acc4[c].x * al);
                                acc4[c].y = fmaf(pv, vv.y, acc4[c].y * al);
                                acc4[c].z = fmaf(pv, vv.z, acc4[c].z * al);
                                acc4[c].w = fmaf(pv, vv.w, acc4[c].w * al);
                            }
                        }
                    }
                }
                if (tx == 0u) {
                    sGroupM[ty] = m_w;
                    sGroupL[ty] = l_w;
                }
#pragma unroll
                for (uint32_t c = 0; c < 2u; ++c) {
                    const uint32_t qd = tx + c * 32u;
                    if (qd < Dh4) {
                        const uint32_t d = qd << 2;
                        sGroupO[ty][d + 0u] = acc4[c].x;
                        sGroupO[ty][d + 1u] = acc4[c].y;
                        sGroupO[ty][d + 2u] = acc4[c].z;
                        sGroupO[ty][d + 3u] = acc4[c].w;
                    }
                }
            } else {
                float acc[8];
#pragma unroll
                for (uint32_t c = 0; c < 8u; ++c) acc[c] = 0.0f;

                for (uint32_t t_base = start_tok; t_base < ctx_len; t_base += Groups) {
                    const uint32_t tok = t_base + ty;
                    uint64_t k_base = 0, v_base = 0;
                    bool valid_blk = false;
                    if (tok < ctx_len) {
                        const uint32_t lblk = tok / p.block_size;
                        const uint32_t boff = tok - lblk * p.block_size;
                        const int64_t pblk_i = load_index_i64(
                            meta, p.meta_dtype,
                            uint64_t(p.num_seqs) + uint64_t(seq) * p.max_blocks_per_seq + lblk);
                        if (pblk_i >= 0 && static_cast<uint64_t>(pblk_i) < p.num_blocks) {
                            valid_blk = true;
                            const uint64_t off_in_plane = (uint64_t(h_kv) * p.block_size + boff) * p.Dh;
                            k_base = uint64_t(pblk_i) * kv_block_stride + off_in_plane;
                            v_base = k_base + kv_plane_stride;
                        }
                    }

                    float dot = 0.0f;
                    if (valid_blk) {
                        for (uint32_t c = 0; c < 8u; ++c) {
                            const uint32_t d = tx + c * 32u;
                            if (d < p.Dh) {
                                const float kv = load_scalar_as_f32(KV_pool, p.kv_dtype, k_base + d);
                                dot = fmaf(sQ[d], kv, dot);
                            }
                        }
                    }
                    const float score = d_row32_reduce_sum_f32(dot);
                    if (valid_blk) {
                        const float m_new = fmaxf(m_w, score);
                        const float al = (m_w == -INFINITY || m_new == -INFINITY)
                                             ? 0.0f
                                             : expf(m_w - m_new);
                        const float pv = score == -INFINITY ? 0.0f : expf(score - m_new);
                        l_w = l_w * al + pv;
                        m_w = m_new;
                        for (uint32_t c = 0; c < 8u; ++c) {
                            const uint32_t d = tx + c * 32u;
                            if (d < p.Dh) {
                                const float vv = load_scalar_as_f32(KV_pool, p.kv_dtype, v_base + d);
                                acc[c] = fmaf(pv, vv, acc[c] * al);
                            }
                        }
                    }
                }
                if (tx == 0u) {
                    sGroupM[ty] = m_w;
                    sGroupL[ty] = l_w;
                }
                for (uint32_t c = 0; c < 8u; ++c) {
                    const uint32_t d = tx + c * 32u;
                    if (d < p.Dh) sGroupO[ty][d] = acc[c];
                }
            }
            __syncthreads();

            if (tid < p.Dh) {
                float m_all = -INFINITY;
#pragma unroll
                for (uint32_t w = 0; w < Groups; ++w) m_all = fmaxf(m_all, sGroupM[w]);
                float l_all = 0.0f;
                float o_all = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < Groups; ++w) { // NaN if every score is -inf
                    const float scale_w = expf(sGroupM[w] - m_all);
                    l_all += sGroupL[w] * scale_w;
                    o_all = fmaf(sGroupO[w][tid], scale_w, o_all);
                }
                const float out_v = ctx_len == 0u ? 0.0f : (o_all / l_all);
                store_f32_as_scalar(O, p.out_dtype, q_base + tid, out_v);
            }
            __syncthreads();
        }
    }
}

// --- Fused HIP Kernels (wavefront-shuffle + 128-bit float4, RDNA32 & CDNA64 safe) ---

// 64x64 Implicit GEMM NHWC Conv2d (4x4 register blocking, hoisted (b,oh,ow), float4 weight loads; ~10 KB LDS).
__global__ void implicit_gemm_conv2d_kernel(
    uint64_t B, uint64_t H, uint64_t W, uint64_t C_in,
    uint64_t out_h, uint64_t out_w, uint64_t C_out,
    uint64_t kh, uint64_t kw,
    uint64_t stride_h, uint64_t stride_w,
    uint64_t pad_h, uint64_t pad_w,
    uint64_t dil_h, uint64_t dil_w,
    const float * __restrict__ x,
    const float * __restrict__ weight,
    const float * __restrict__ bias,
    float * __restrict__ out) {
    constexpr uint32_t Tm = 64u;
    constexpr uint32_t Tn = 64u;
    constexpr uint32_t Tk = 16u;

    __shared__ float sA[Tm][Tk + 1];
    __shared__ float sB[Tk][Tn + 1];
    __shared__ uint64_t sB_idx[Tm];
    __shared__ uint64_t sOH[Tm];
    __shared__ uint64_t sOW[Tm];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const uint64_t M = B * out_h * out_w;
    const uint64_t K = kh * kw * C_in;
    const uint64_t hw_out = out_h * out_w;
    const uint64_t kw_c = kw * C_in;
    const bool w_vec4 = ((C_out & 3ULL) == 0ULL) && aligned16(weight);

    const uint32_t mr_load = tid >> 4;
    const uint32_t kc_load = tid & 15u;
    const uint32_t kr_b = tid >> 4;
    const uint32_t nc_b = (tid & 15u) << 2;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        if (tid < Tm) {
            const uint64_t m_idx = m_base + tid;
            if (m_idx < M) {
                const uint64_t b = m_idx / hw_out;
                const uint64_t rem_m = m_idx - b * hw_out;
                const uint64_t oh = rem_m / out_w;
                const uint64_t ow = rem_m - oh * out_w;
                sB_idx[tid] = b;
                sOH[tid] = oh;
                sOW[tid] = ow;
            } else {
                sB_idx[tid] = 0ULL; sOH[tid] = 0ULL; sOW[tid] = 0ULL;
            }
        }
        __syncthreads();

        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < C_out;
             n_base += uint64_t(gridDim.x) * Tn) {
            float acc[4][4];
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) acc[i][j] = 0.0f;
            }

            for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                const uint64_t k_idx = k_base + kc_load;
                const bool k_ok = (k_idx < K);
                uint64_t ky = 0ULL, kx = 0ULL, ic = 0ULL;
                if (k_ok) {
                    ky = k_idx / kw_c;
                    const uint64_t rem_k = k_idx - ky * kw_c;
                    kx = rem_k / C_in;
                    ic = rem_k - kx * C_in;
                }
                const uint64_t ky_dil = ky * dil_h;
                const uint64_t kx_dil = kx * dil_w;

#pragma unroll
                for (uint32_t p = 0; p < 4u; ++p) {
                    const uint32_t mr = mr_load + p * 16u;
                    const uint64_t m_idx = m_base + mr;
                    float val = 0.0f;
                    if (k_ok && m_idx < M) {
                        const uint64_t iy = sOH[mr] * stride_h + ky_dil;
                        const uint64_t ix = sOW[mr] * stride_w + kx_dil;
                        if (iy >= pad_h && ix >= pad_w) {
                            const uint64_t sy = iy - pad_h;
                            const uint64_t sx = ix - pad_w;
                            if (sy < H && sx < W) {
                                val = x[((sB_idx[mr] * H + sy) * W + sx) * C_in + ic];
                            }
                        }
                    }
                    sA[mr][kc_load] = val;
                }

                const uint64_t k_b = k_base + kr_b;
                const uint64_t n_col = n_base + nc_b;
                if (w_vec4 && k_b < K && n_col + 3ULL < C_out) {
                    const float4 w4 = reinterpret_cast<const float4 *>(weight + k_b * C_out + n_col)[0];
                    sB[kr_b][nc_b + 0u] = w4.x;
                    sB[kr_b][nc_b + 1u] = w4.y;
                    sB[kr_b][nc_b + 2u] = w4.z;
                    sB[kr_b][nc_b + 3u] = w4.w;
                } else {
#pragma unroll
                    for (uint32_t c = 0; c < 4u; ++c) {
                        const uint64_t n_idx = n_col + c;
                        sB[kr_b][nc_b + c] = (k_b < K && n_idx < C_out) ? weight[k_b * C_out + n_idx] : 0.0f;
                    }
                }
                __syncthreads();

#pragma unroll
                for (uint32_t kk = 0; kk < Tk; ++kk) {
                    float a_reg[4];
                    float b_reg[4];
#pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        a_reg[i] = sA[ty + i * 16u][kk];
                        b_reg[i] = sB[kk][tx + i * 16u];
                    }
#pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
#pragma unroll
                        for (uint32_t j = 0; j < 4u; ++j) {
                            acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                        }
                    }
                }
                __syncthreads();
            }

            float bv[4];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint64_t n_idx = n_base + tx + j * 16u;
                bv[j] = (bias && n_idx < C_out) ? bias[n_idx] : 0.0f;
            }
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint64_t m_idx = m_base + ty + i * 16u;
                if (m_idx < M) {
                    float *dst_row = out + m_idx * C_out;
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        const uint64_t n_idx = n_base + tx + j * 16u;
                        if (n_idx < C_out) dst_row[n_idx] = acc[i][j] + bv[j];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Each block sets its word to 1 if its share of Q, K and V holds a number that is not finite, or so large that a score
// could overflow. Only without one does a tile of keys that the mask hides add 0: 0 * NaN and inf - inf are NaN.
__global__ void attn_check_kernel(
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    uint64_t q_count, uint64_t kv_count, const float * __restrict__ scale_ptr, uint32_t * __restrict__ check) {
    const float limit = 1e18f / fmaxf(1.0f, fabsf(*scale_ptr));
    const uint64_t first = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x, step = uint64_t(gridDim.x) * blockDim.x;
    int bad = 0;
    const auto check4 = [&](const float *x, uint64_t count) { // four adjacent numbers at a time
        for (uint64_t i = first; i < count / 4u; i += step) {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (!(fabsf(x[i * 4u + j]) <= limit)) bad = 1;
            }
        }
    };
    check4(Q, q_count);
    check4(K, kv_count);
    check4(V, kv_count);
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0u) check[blockIdx.x] = bad != 0;
}

// Whether a kernel of 128 threads may skip the tiles that the mask hides: attn_check_kernel ran, which needs a mask, and
// found nothing.
__device__ inline bool attn_may_skip(const uint32_t *check) {
    if (!check) return false;
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    return __syncthreads_or(tid < kAttnChecks && check[tid] != 0u) == 0;
}

// Tiled FlashAttention forward (Dh=32/64/128/256, zero-barrier shuffle softmax, float4 Q/K/V/O, <= 16 KB LDS).
// M_L gets each row's maximum score m and 1 / sum(exp(score - m)). The backward kernels compute the same scores again,
// with the same operations in the same order, because a large score may not differ from m in its last bit.
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_fwd_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    const uint32_t * __restrict__ check, float * __restrict__ O, float * __restrict__ M_L,
    int32_t window_size, bool causal) {
    constexpr uint32_t R = (Dh == 256u) ? 1u : ((Dh == 128u) ? 2u : 4u);
    constexpr uint32_t Groups = 4u;
    constexpr uint32_t Br = R * Groups;
    constexpr uint32_t Bc = 32u;
    constexpr uint32_t Dtile = (Dh >= 128u) ? 64u : Dh;
    constexpr uint32_t Dchunks = Dh / Dtile;
    constexpr uint32_t Dh4 = Dh >> 2;
    constexpr uint32_t Dtile4 = Dtile >> 2;
    constexpr uint32_t KStride = Bc + 1u;
    constexpr uint32_t VStride = Dtile + 1u;
    constexpr uint32_t KVFloats =
        (Dtile * KStride) > (Bc * VStride) ? (Dtile * KStride) : (Bc * VStride);

    __shared__ float sQ[Br][Dh + 1];
    __shared__ float sKV[KVFloats];
    __shared__ float sP[Br][KStride];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
    const uint32_t k_offset = (Tk >= Tq) ? (Tk - Tq) : 0u;
    const bool q_vec4 = aligned16(Q);
    const bool k_vec4 = aligned16(K);
    const bool v_vec4 = aligned16(V);
    const bool o_vec4 = aligned16(O);
    const bool may_skip = attn_may_skip(check);

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < Hq; h += gridDim.y) {
            const uint32_t h_kv = h / group;
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;
            const uint64_t q_head_base = Interleaved
                ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                : (uint64_t(b) * Hq + h) * Tq * Dh;
            const uint32_t bh_tq = (b * Hq + h) * Tq;

            for (uint32_t q_base = blockIdx.x * Br; q_base < Tq; q_base += gridDim.x * Br) {
                if (q_vec4) {
                    for (uint32_t idx = tid; idx < Br * Dh4; idx += 128u) {
                        const uint32_t lr = idx / Dh4;
                        const uint32_t qd = idx & (Dh4 - 1u);
                        const uint32_t qr = q_base + lr;
                        float4 v{0.0f, 0.0f, 0.0f, 0.0f};
                        if (qr < Tq) {
                            v = reinterpret_cast<const float4 *>(
                                Q + q_head_base + uint64_t(qr) * q_row_stride)[qd];
                        }
                        const uint32_t d = qd << 2;
                        sQ[lr][d + 0u] = v.x * scale;
                        sQ[lr][d + 1u] = v.y * scale;
                        sQ[lr][d + 2u] = v.z * scale;
                        sQ[lr][d + 3u] = v.w * scale;
                    }
                } else {
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const uint32_t qr = q_base + lr;
                        if (qr < Tq) {
                            const float *pq = Q + q_head_base + uint64_t(qr) * q_row_stride;
                            for (uint32_t d = tx; d < Dh; d += 32u) sQ[lr][d] = pq[d] * scale;
                        } else {
                            for (uint32_t d = tx; d < Dh; d += 32u) sQ[lr][d] = 0.0f;
                        }
                    }
                }
                __syncthreads();

                float acc[R][Dh / 32u];
                float m_i[R], l_i[R];
#pragma unroll
                for (uint32_t r = 0; r < R; ++r) {
                    m_i[r] = -INFINITY;
                    l_i[r] = 0.0f;
#pragma unroll
                    for (uint32_t c = 0; c < Dh / 32u; ++c) acc[r][c] = 0.0f;
                }

                const uint32_t q_max_pos =
                    ((q_base + Br - 1u) < Tq ? (q_base + Br - 1u) : (Tq - 1u)) + k_offset;
                const uint32_t q_min_pos = q_base + k_offset;

                for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                    if (causal && k0 > q_max_pos) break;
                    if (window_size > 0 && k0 + Bc <= q_min_pos &&
                        (q_min_pos - (k0 + Bc - 1u)) >= static_cast<uint32_t>(window_size)) {
                        continue;
                    }
                    if (may_skip) {
                        const uint32_t k_col = k0 + tx;
                        int any_w = 0;
                        if (k_col < Tk) {
#pragma unroll
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t qr = q_base + ty * R + r;
                                if (qr < Tq) {
                                    const uint32_t mr = (bh_tq + qr) % mask_rows;
                                    if (mask[uint64_t(mr) * Tk + k_col] != -INFINITY) any_w = 1;
                                }
                            }
                        }
                        if (__syncthreads_or(any_w) == 0) continue;
                    }

                    float s[R];
#pragma unroll
                    for (uint32_t r = 0; r < R; ++r) s[r] = 0.0f;
                    const uint32_t k_col = k0 + tx;

                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (k_vec4) {
                            for (uint32_t idx = tid; idx < Bc * Dtile4; idx += 128u) {
                                const uint32_t kr = idx / Dtile4;
                                const uint32_t qd = idx & (Dtile4 - 1u);
                                const uint32_t k_idx = k0 + kr;
                                float4 kv{0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    kv = reinterpret_cast<const float4 *>(
                                        K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off)[qd];
                                }
                                const uint32_t d = qd << 2;
                                sKV[(d + 0u) * KStride + kr] = kv.x;
                                sKV[(d + 1u) * KStride + kr] = kv.y;
                                sKV[(d + 2u) * KStride + kr] = kv.z;
                                sKV[(d + 3u) * KStride + kr] = kv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Groups) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[d * KStride + kr] = pk[d];
                                    }
                                } else {
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[d * KStride + kr] = 0.0f;
                                    }
                                }
                            }
                        }
                        __syncthreads();

                        if (k_col < Tk) {
#pragma unroll 4
                            for (uint32_t d = 0; d < Dtile; ++d) {
                                const float kv = sKV[d * KStride + tx];
#pragma unroll
                                for (uint32_t r = 0; r < R; ++r) {
                                    s[r] = fmaf(sQ[ty * R + r][d_off + d], kv, s[r]);
                                }
                            }
                        }
                        __syncthreads();
                    }

                    float alpha[R];
#pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const uint32_t qr = q_base + lr;
                        float sv = -INFINITY;
                        if (qr < Tq && k_col < Tk) {
                            const uint32_t q_pos = qr + k_offset;
                            bool allowed = true;
                            if (causal && k_col > q_pos) allowed = false;
                            if (window_size > 0) {
                                const uint32_t ws = static_cast<uint32_t>(window_size);
                                if (k_col + ws <= q_pos) allowed = false;
                                if (!causal && q_pos + ws <= k_col) allowed = false;
                            }
                            if (allowed) {
                                const float mv =
                                    mask ? mask[uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col] : 0.0f;
                                sv = s[r] + mv;
                            }
                        }
                        const float tmax = d_row32_reduce_max_f32(sv);
                        const float m_new = fmaxf(m_i[r], tmax);
                        const float al = (m_i[r] == -INFINITY || m_new == -INFINITY)
                                             ? 0.0f
                                             : expf(m_i[r] - m_new);
                        const float pv = (sv == -INFINITY) ? 0.0f : expf(sv - m_new);
                        const float lsum = d_row32_reduce_sum_f32(pv);
                        l_i[r] = l_i[r] * al + lsum;
                        m_i[r] = m_new;
                        alpha[r] = al;
                        sP[lr][tx] = pv;
                    }
                    __syncthreads();

#pragma unroll
                    for (uint32_t c = 0; c < Dh / 32u; ++c) {
#pragma unroll
                        for (uint32_t r = 0; r < R; ++r) acc[r][c] *= alpha[r];
                    }

                    const uint32_t k_end = (Tk - k0) < Bc ? (Tk - k0) : Bc;
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (v_vec4) {
                            for (uint32_t idx = tid; idx < Bc * Dtile4; idx += 128u) {
                                const uint32_t kr = idx / Dtile4;
                                const uint32_t qd = idx & (Dtile4 - 1u);
                                const uint32_t k_idx = k0 + kr;
                                float4 vv{0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    vv = reinterpret_cast<const float4 *>(
                                        V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off)[qd];
                                }
                                const uint32_t d = qd << 2;
                                sKV[kr * VStride + d + 0u] = vv.x;
                                sKV[kr * VStride + d + 1u] = vv.y;
                                sKV[kr * VStride + d + 2u] = vv.z;
                                sKV[kr * VStride + d + 3u] = vv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Groups) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pv = V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[kr * VStride + d] = pv[d];
                                    }
                                } else {
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[kr * VStride + d] = 0.0f;
                                    }
                                }
                            }
                        }
                        __syncthreads();

#pragma unroll
                        for (uint32_t c = 0; c < Dtile / 32u; ++c) {
                            const uint32_t d_local = tx + c * 32u;
                            const uint32_t c_reg = dc * (Dtile / 32u) + c;
#pragma unroll 4
                            for (uint32_t k = 0; k < k_end; ++k) {
                                const float vv = sKV[k * VStride + d_local];
#pragma unroll
                                for (uint32_t r = 0; r < R; ++r) {
                                    acc[r][c_reg] = fmaf(sP[ty * R + r][k], vv, acc[r][c_reg]);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

                if (o_vec4) {
#pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const float inv_l = 1.0f / l_i[r];
#pragma unroll
                        for (uint32_t c = 0; c < Dh / 32u; ++c) {
                            sQ[lr][tx + c * 32u] = acc[r][c] * inv_l;
                        }
                        const uint32_t qr = q_base + lr;
                        if (M_L && qr < Tq && tx == 0u) {
                            M_L[2ULL * (bh_tq + qr)] = m_i[r];
                            M_L[2ULL * (bh_tq + qr) + 1ULL] = inv_l;
                        }
                    }
                    __syncthreads();
                    for (uint32_t idx = tid; idx < Br * Dh4; idx += 128u) {
                        const uint32_t lr = idx / Dh4;
                        const uint32_t qd = idx & (Dh4 - 1u);
                        const uint32_t qr = q_base + lr;
                        if (qr < Tq) {
                            const uint32_t d = qd << 2;
                            reinterpret_cast<float4 *>(
                                O + q_head_base + uint64_t(qr) * q_row_stride)[qd] =
                                float4{sQ[lr][d + 0u], sQ[lr][d + 1u], sQ[lr][d + 2u], sQ[lr][d + 3u]};
                        }
                    }
                } else {
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t qr = q_base + ty * R + r;
                        if (qr < Tq) {
                            const float inv_l = 1.0f / l_i[r];
                            float *po = O + q_head_base + uint64_t(qr) * q_row_stride;
                            for (uint32_t c = 0; c < Dh / 32u; ++c) po[tx + c * 32u] = acc[r][c] * inv_l;
                            if (M_L && tx == 0u) {
                                M_L[2ULL * (bh_tq + qr)] = m_i[r];
                                M_L[2ULL * (bh_tq + qr) + 1ULL] = inv_l;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Tiled FlashAttention backward Pass 1 (dQ + D_i; shuffle reductions + float4).
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_bwd_dq_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ O, const float * __restrict__ dO,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    const uint32_t * __restrict__ check, const float * __restrict__ M_L,
    float * __restrict__ dQ, float * __restrict__ D_out) {
    constexpr uint32_t R = (Dh == 256u) ? 1u : ((Dh == 128u) ? 2u : 4u);
    constexpr uint32_t Groups = 4u;
    constexpr uint32_t Br = R * Groups;
    constexpr uint32_t Bc = 32u;
    constexpr uint32_t Dtile = (Dh >= 128u) ? 64u : Dh;
    constexpr uint32_t Dchunks = Dh / Dtile;
    constexpr uint32_t Dh4 = Dh >> 2;
    constexpr uint32_t Dtile4 = Dtile >> 2;
    constexpr uint32_t KStride = Bc + 1u;
    constexpr uint32_t VStride = Dtile + 1u;
    constexpr uint32_t KVFloats =
        (Dtile * KStride) > (Bc * VStride) ? (Dtile * KStride) : (Bc * VStride);

    __shared__ float sQ[Br][Dh + 1];
    __shared__ float sdO[Br][Dh + 1];
    __shared__ float sKV[KVFloats];
    __shared__ float sDS[Br][KStride];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
    const bool qodo_vec4 = aligned16(Q) && aligned16(O) && aligned16(dO);
    const bool k_vec4 = aligned16(K);
    const bool v_vec4 = aligned16(V);
    const bool dq_vec4 = aligned16(dQ);
    const bool may_skip = attn_may_skip(check);

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < Hq; h += gridDim.y) {
            const uint32_t h_kv = h / group;
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;
            const uint64_t q_head_base = Interleaved
                ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                : (uint64_t(b) * Hq + h) * Tq * Dh;
            const uint32_t bh_tq = (b * Hq + h) * Tq;

            for (uint32_t q_base = blockIdx.x * Br; q_base < Tq; q_base += gridDim.x * Br) {
                float D_i[R], m_i[R], inv_l[R];
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t lr = ty * R + r;
                    const uint32_t qr = q_base + lr;
                    float dot = 0.0f;
                    if (qr < Tq) {
                        const uint64_t off = q_head_base + uint64_t(qr) * q_row_stride;
                        if (qodo_vec4) {
                            const float4 *pq4 = reinterpret_cast<const float4 *>(Q + off);
                            const float4 *po4 = reinterpret_cast<const float4 *>(O + off);
                            const float4 *pdo4 = reinterpret_cast<const float4 *>(dO + off);
                            for (uint32_t qd = tx; qd < Dh4; qd += 32u) {
                                const float4 qv = pq4[qd];
                                const float4 ov = po4[qd];
                                const float4 dov = pdo4[qd];
                                const uint32_t d = qd << 2;
                                sQ[lr][d + 0u] = qv.x * scale; sQ[lr][d + 1u] = qv.y * scale;
                                sQ[lr][d + 2u] = qv.z * scale; sQ[lr][d + 3u] = qv.w * scale;
                                sdO[lr][d + 0u] = dov.x; sdO[lr][d + 1u] = dov.y;
                                sdO[lr][d + 2u] = dov.z; sdO[lr][d + 3u] = dov.w;
                                dot = fmaf(dov.x, ov.x, dot); dot = fmaf(dov.y, ov.y, dot);
                                dot = fmaf(dov.z, ov.z, dot); dot = fmaf(dov.w, ov.w, dot);
                            }
                        } else {
                            const float *pq = Q + off;
                            const float *po = O + off;
                            const float *pdo = dO + off;
                            for (uint32_t d = tx; d < Dh; d += 32u) {
                                const float dov = pdo[d];
                                sQ[lr][d] = pq[d] * scale;
                                sdO[lr][d] = dov;
                                dot = fmaf(dov, po[d], dot);
                            }
                        }
                    } else {
                        for (uint32_t d = tx; d < Dh; d += 32u) {
                            sQ[lr][d] = 0.0f;
                            sdO[lr][d] = 0.0f;
                        }
                    }
                    D_i[r] = d_row32_reduce_sum_f32(dot);
                    if (qr < Tq) {
                        if (tx == 0u) D_out[bh_tq + qr] = D_i[r];
                        m_i[r] = M_L[2ULL * (bh_tq + qr)];
                        inv_l[r] = M_L[2ULL * (bh_tq + qr) + 1ULL];
                    }
                }
                __syncthreads();

                float acc_dq[R][Dh / 32u];
#pragma unroll
                for (uint32_t r = 0; r < R; ++r) {
#pragma unroll
                    for (uint32_t c = 0; c < Dh / 32u; ++c) acc_dq[r][c] = 0.0f;
                }

                for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                    if (may_skip) {
                        const uint32_t k_col = k0 + tx;
                        int any_w = 0;
                        if (k_col < Tk) {
#pragma unroll
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t qr = q_base + ty * R + r;
                                if (qr < Tq) {
                                    const uint32_t mr = (bh_tq + qr) % mask_rows;
                                    // A row that is NaN is NaN for every key.
                                    if (mask[uint64_t(mr) * Tk + k_col] != -INFINITY || !isfinite(inv_l[r] * D_i[r])) any_w = 1;
                                }
                            }
                        }
                        if (__syncthreads_or(any_w) == 0) continue;
                    }

                    const uint32_t k_col = k0 + tx;
                    float s[R];
                    float dp[R];
#pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
                        s[r] = 0.0f;
                        dp[r] = 0.0f;
                    }

                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (k_vec4) {
                            for (uint32_t idx = tid; idx < Bc * Dtile4; idx += 128u) {
                                const uint32_t kr = idx / Dtile4;
                                const uint32_t qd = idx & (Dtile4 - 1u);
                                const uint32_t k_idx = k0 + kr;
                                float4 kv{0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    kv = reinterpret_cast<const float4 *>(
                                        K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off)[qd];
                                }
                                const uint32_t d = qd << 2;
                                sKV[(d + 0u) * KStride + kr] = kv.x;
                                sKV[(d + 1u) * KStride + kr] = kv.y;
                                sKV[(d + 2u) * KStride + kr] = kv.z;
                                sKV[(d + 3u) * KStride + kr] = kv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Groups) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pk[d];
                                } else {
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();
                        if (k_col < Tk) {
#pragma unroll 4
                            for (uint32_t d = 0; d < Dtile; ++d) {
                                const float kv = sKV[d * KStride + tx];
#pragma unroll
                                for (uint32_t r = 0; r < R; ++r) {
                                    s[r] = fmaf(sQ[ty * R + r][d_off + d], kv, s[r]);
                                }
                            }
                        }
                        __syncthreads();
                    }

                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (v_vec4) {
                            for (uint32_t idx = tid; idx < Bc * Dtile4; idx += 128u) {
                                const uint32_t kr = idx / Dtile4;
                                const uint32_t qd = idx & (Dtile4 - 1u);
                                const uint32_t k_idx = k0 + kr;
                                float4 vv{0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    vv = reinterpret_cast<const float4 *>(
                                        V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off)[qd];
                                }
                                const uint32_t d = qd << 2;
                                sKV[(d + 0u) * KStride + kr] = vv.x;
                                sKV[(d + 1u) * KStride + kr] = vv.y;
                                sKV[(d + 2u) * KStride + kr] = vv.z;
                                sKV[(d + 3u) * KStride + kr] = vv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Groups) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pv = V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pv[d];
                                } else {
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();
                        if (k_col < Tk) {
#pragma unroll 4
                            for (uint32_t d = 0; d < Dtile; ++d) {
                                const float vv = sKV[d * KStride + tx];
#pragma unroll
                                for (uint32_t r = 0; r < R; ++r) {
                                    dp[r] = fmaf(sdO[ty * R + r][d_off + d], vv, dp[r]);
                                }
                            }
                        }
                        __syncthreads();
                    }

#pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const uint32_t qr = q_base + lr;
                        float dsv = 0.0f;
                        if (qr < Tq && k_col < Tk) {
                            const float mv =
                                mask ? mask[uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col] : 0.0f;
                            const float pv = expf((s[r] + mv) - m_i[r]) * inv_l[r];
                            dsv = pv * (dp[r] - D_i[r]) * scale;
                        }
                        sDS[lr][tx] = dsv;
                    }
                    __syncthreads();

                    const uint32_t k_end = (Tk - k0) < Bc ? (Tk - k0) : Bc;
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (k_vec4) {
                            for (uint32_t idx = tid; idx < Bc * Dtile4; idx += 128u) {
                                const uint32_t kr = idx / Dtile4;
                                const uint32_t qd = idx & (Dtile4 - 1u);
                                const uint32_t k_idx = k0 + kr;
                                float4 kv{0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    kv = reinterpret_cast<const float4 *>(
                                        K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off)[qd];
                                }
                                const uint32_t d = qd << 2;
                                sKV[kr * VStride + d + 0u] = kv.x;
                                sKV[kr * VStride + d + 1u] = kv.y;
                                sKV[kr * VStride + d + 2u] = kv.z;
                                sKV[kr * VStride + d + 3u] = kv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Groups) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[kr * VStride + d] = pk[d];
                                    }
                                } else {
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[kr * VStride + d] = 0.0f;
                                    }
                                }
                            }
                        }
                        __syncthreads();

#pragma unroll
                        for (uint32_t c = 0; c < Dtile / 32u; ++c) {
                            const uint32_t d_local = tx + c * 32u;
                            const uint32_t c_reg = dc * (Dtile / 32u) + c;
#pragma unroll 4
                            for (uint32_t k = 0; k < k_end; ++k) {
                                const float kv = sKV[k * VStride + d_local];
#pragma unroll
                                for (uint32_t r = 0; r < R; ++r) {
                                    acc_dq[r][c_reg] = fmaf(sDS[ty * R + r][k], kv, acc_dq[r][c_reg]);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

                if (dq_vec4) {
#pragma unroll
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
#pragma unroll
                        for (uint32_t c = 0; c < Dh / 32u; ++c) sQ[lr][tx + c * 32u] = acc_dq[r][c];
                    }
                    __syncthreads();
                    for (uint32_t idx = tid; idx < Br * Dh4; idx += 128u) {
                        const uint32_t lr = idx / Dh4;
                        const uint32_t qd = idx & (Dh4 - 1u);
                        const uint32_t qr = q_base + lr;
                        if (qr < Tq) {
                            const uint32_t d = qd << 2;
                            reinterpret_cast<float4 *>(
                                dQ + q_head_base + uint64_t(qr) * q_row_stride)[qd] =
                                float4{sQ[lr][d + 0u], sQ[lr][d + 1u], sQ[lr][d + 2u], sQ[lr][d + 3u]};
                        }
                    }
                } else {
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t qr = q_base + ty * R + r;
                        if (qr < Tq) {
                            float *pdq = dQ + q_head_base + uint64_t(qr) * q_row_stride;
                            for (uint32_t c = 0; c < Dh / 32u; ++c) pdq[tx + c * 32u] = acc_dq[r][c];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Tiled FlashAttention backward Pass 2 (dK & dV with zero atomics, float4 loads/stores, <= 22 KB LDS).
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_bwd_dkv_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ dO, const float * __restrict__ M_L, const float * __restrict__ D,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    float * __restrict__ dK, float * __restrict__ dV) {
    constexpr uint32_t Kc = (Dh == 256u) ? 1u : ((Dh == 128u) ? 2u : 4u);
    constexpr uint32_t Groups = 4u;
    constexpr uint32_t Bc = Kc * Groups;
    constexpr uint32_t Br = 32u;
    constexpr uint32_t Dtile = (Dh >= 128u) ? 64u : Dh;
    constexpr uint32_t Dchunks = Dh / Dtile;
    constexpr uint32_t Dh4 = Dh >> 2;
    constexpr uint32_t Dtile4 = Dtile >> 2;
    constexpr uint32_t QStride = Br + 1u;
    constexpr uint32_t QRowStride = Dtile + 1u;
    constexpr uint32_t QTileFloats =
        (Dtile * QStride) > (Br * QRowStride) ? (Dtile * QStride) : (Br * QRowStride);

    __shared__ float sK[Bc][Dh + 1];
    __shared__ float sV[Bc][Dh + 1];
    __shared__ float sBuf[QTileFloats];
    __shared__ float sP[Bc][QStride];
    __shared__ float sDS[Bc][QStride];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
    const bool kv_vec4 = aligned16(K) && aligned16(V);
    const bool q_vec4 = aligned16(Q);
    const bool do_vec4 = aligned16(dO);
    const bool dkv_vec4 = aligned16(dK) && aligned16(dV);

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h_kv = blockIdx.y; h_kv < Hkv; h_kv += gridDim.y) {
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;

            for (uint32_t k_base = blockIdx.x * Bc; k_base < Tk; k_base += gridDim.x * Bc) {
                if (kv_vec4) {
                    for (uint32_t idx = tid; idx < Bc * Dh4; idx += 128u) {
                        const uint32_t lr = idx / Dh4;
                        const uint32_t qd = idx & (Dh4 - 1u);
                        const uint32_t kr = k_base + lr;
                        float4 kv{0.0f, 0.0f, 0.0f, 0.0f}, vv{0.0f, 0.0f, 0.0f, 0.0f};
                        if (kr < Tk) {
                            const uint64_t off = kv_base + uint64_t(kr) * kv_row_stride;
                            kv = reinterpret_cast<const float4 *>(K + off)[qd];
                            vv = reinterpret_cast<const float4 *>(V + off)[qd];
                        }
                        const uint32_t d = qd << 2;
                        sK[lr][d + 0u] = kv.x; sK[lr][d + 1u] = kv.y;
                        sK[lr][d + 2u] = kv.z; sK[lr][d + 3u] = kv.w;
                        sV[lr][d + 0u] = vv.x; sV[lr][d + 1u] = vv.y;
                        sV[lr][d + 2u] = vv.z; sV[lr][d + 3u] = vv.w;
                    }
                } else {
                    for (uint32_t r = 0; r < Kc; ++r) {
                        const uint32_t lr = ty * Kc + r;
                        const uint32_t kr = k_base + lr;
                        if (kr < Tk) {
                            const float *pk = K + kv_base + uint64_t(kr) * kv_row_stride;
                            const float *pv = V + kv_base + uint64_t(kr) * kv_row_stride;
                            for (uint32_t d = tx; d < Dh; d += 32u) {
                                sK[lr][d] = pk[d];
                                sV[lr][d] = pv[d];
                            }
                        } else {
                            for (uint32_t d = tx; d < Dh; d += 32u) {
                                sK[lr][d] = 0.0f;
                                sV[lr][d] = 0.0f;
                            }
                        }
                    }
                }
                __syncthreads();

                float acc_dk[Kc][Dh / 32u];
                float acc_dv[Kc][Dh / 32u];
#pragma unroll
                for (uint32_t r = 0; r < Kc; ++r) {
#pragma unroll
                    for (uint32_t c = 0; c < Dh / 32u; ++c) {
                        acc_dk[r][c] = 0.0f;
                        acc_dv[r][c] = 0.0f;
                    }
                }

                for (uint32_t g = 0; g < group; ++g) {
                    const uint32_t h = h_kv * group + g;
                    const uint64_t q_head_base = Interleaved
                        ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                        : (uint64_t(b) * Hq + h) * Tq * Dh;
                    const uint32_t bh_tq = (b * Hq + h) * Tq;

                    for (uint32_t q0 = 0; q0 < Tq; q0 += Br) {
                        const uint32_t q_col = q0 + tx;
                        float m_q = 0.0f, inv_l = 0.0f, d_q = 0.0f;
                        if (q_col < Tq) {
                            m_q = M_L[2ULL * (bh_tq + q_col)];
                            inv_l = M_L[2ULL * (bh_tq + q_col) + 1ULL];
                            d_q = D[bh_tq + q_col];
                        }
                        if (mask) {
                            int any_w = 0;
                            if (q_col < Tq) {
                                const uint32_t mr = (bh_tq + q_col) % mask_rows;
#pragma unroll
                                for (uint32_t r = 0; r < Kc; ++r) {
                                    const uint32_t kr = k_base + ty * Kc + r;
                                    if (kr < Tk && (mask[uint64_t(mr) * Tk + kr] != -INFINITY || !isfinite(inv_l * d_q))) {
                                        any_w = 1;
                                    }
                                }
                            }
                            if (__syncthreads_or(any_w) == 0) continue;
                        }

                        float s[Kc];
                        float dp[Kc];
#pragma unroll
                        for (uint32_t r = 0; r < Kc; ++r) {
                            s[r] = 0.0f;
                            dp[r] = 0.0f;
                        }

                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            if (q_vec4) {
                                for (uint32_t idx = tid; idx < Br * Dtile4; idx += 128u) {
                                    const uint32_t qr = idx / Dtile4;
                                    const uint32_t qd = idx & (Dtile4 - 1u);
                                    const uint32_t q_idx = q0 + qr;
                                    float4 qv{0.0f, 0.0f, 0.0f, 0.0f};
                                    if (q_idx < Tq) {
                                        qv = reinterpret_cast<const float4 *>(
                                            Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off)[qd];
                                    }
                                    const uint32_t d = qd << 2;
                                    sBuf[(d + 0u) * QStride + qr] = qv.x * scale;
                                    sBuf[(d + 1u) * QStride + qr] = qv.y * scale;
                                    sBuf[(d + 2u) * QStride + qr] = qv.z * scale;
                                    sBuf[(d + 3u) * QStride + qr] = qv.w * scale;
                                }
                            } else {
                                for (uint32_t qr = ty; qr < Br; qr += Groups) {
                                    const uint32_t q_idx = q0 + qr;
                                    if (q_idx < Tq) {
                                        const float *pq = Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sBuf[d * QStride + qr] = pq[d] * scale;
                                        }
                                    } else {
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sBuf[d * QStride + qr] = 0.0f;
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                            if (q_col < Tq) {
#pragma unroll 4
                                for (uint32_t d = 0; d < Dtile; ++d) {
                                    const float qv = sBuf[d * QStride + tx];
#pragma unroll
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        s[r] = fmaf(sK[ty * Kc + r][d_off + d], qv, s[r]);
                                    }
                                }
                            }
                            __syncthreads();
                        }

                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            if (do_vec4) {
                                for (uint32_t idx = tid; idx < Br * Dtile4; idx += 128u) {
                                    const uint32_t qr = idx / Dtile4;
                                    const uint32_t qd = idx & (Dtile4 - 1u);
                                    const uint32_t q_idx = q0 + qr;
                                    float4 dov{0.0f, 0.0f, 0.0f, 0.0f};
                                    if (q_idx < Tq) {
                                        dov = reinterpret_cast<const float4 *>(
                                            dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off)[qd];
                                    }
                                    const uint32_t d = qd << 2;
                                    sBuf[(d + 0u) * QStride + qr] = dov.x;
                                    sBuf[(d + 1u) * QStride + qr] = dov.y;
                                    sBuf[(d + 2u) * QStride + qr] = dov.z;
                                    sBuf[(d + 3u) * QStride + qr] = dov.w;
                                }
                            } else {
                                for (uint32_t qr = ty; qr < Br; qr += Groups) {
                                    const uint32_t q_idx = q0 + qr;
                                    if (q_idx < Tq) {
                                        const float *pdo = dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sBuf[d * QStride + qr] = pdo[d];
                                        }
                                    } else {
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sBuf[d * QStride + qr] = 0.0f;
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                            if (q_col < Tq) {
#pragma unroll 4
                                for (uint32_t d = 0; d < Dtile; ++d) {
                                    const float dov = sBuf[d * QStride + tx];
#pragma unroll
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        dp[r] = fmaf(sV[ty * Kc + r][d_off + d], dov, dp[r]);
                                    }
                                }
                            }
                            __syncthreads();
                        }

#pragma unroll
                        for (uint32_t r = 0; r < Kc; ++r) {
                            const uint32_t lr = ty * Kc + r;
                            const uint32_t kr = k_base + lr;
                            float pv = 0.0f;
                            float dsv = 0.0f;
                            if (kr < Tk && q_col < Tq) {
                                const float mv =
                                    mask ? mask[uint64_t((bh_tq + q_col) % mask_rows) * Tk + kr] : 0.0f;
                                pv = expf((s[r] + mv) - m_q) * inv_l;
                                dsv = pv * (dp[r] - d_q) * scale;
                            }
                            sP[lr][tx] = pv;
                            sDS[lr][tx] = dsv;
                        }
                        __syncthreads();

                        const uint32_t q_end = (Tq - q0) < Br ? (Tq - q0) : Br;

                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            if (do_vec4) {
                                for (uint32_t idx = tid; idx < Br * Dtile4; idx += 128u) {
                                    const uint32_t qr = idx / Dtile4;
                                    const uint32_t qd = idx & (Dtile4 - 1u);
                                    const uint32_t q_idx = q0 + qr;
                                    float4 dov{0.0f, 0.0f, 0.0f, 0.0f};
                                    if (q_idx < Tq) {
                                        dov = reinterpret_cast<const float4 *>(
                                            dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off)[qd];
                                    }
                                    const uint32_t d = qd << 2;
                                    sBuf[qr * QRowStride + d + 0u] = dov.x;
                                    sBuf[qr * QRowStride + d + 1u] = dov.y;
                                    sBuf[qr * QRowStride + d + 2u] = dov.z;
                                    sBuf[qr * QRowStride + d + 3u] = dov.w;
                                }
                            } else {
                                for (uint32_t qr = ty; qr < Br; qr += Groups) {
                                    const uint32_t q_idx = q0 + qr;
                                    if (q_idx < Tq) {
                                        const float *pdo = dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sBuf[qr * QRowStride + d] = pdo[d];
                                        }
                                    } else {
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sBuf[qr * QRowStride + d] = 0.0f;
                                        }
                                    }
                                }
                            }
                            __syncthreads();
#pragma unroll
                            for (uint32_t c = 0; c < Dtile / 32u; ++c) {
                                const uint32_t d_local = tx + c * 32u;
                                const uint32_t c_reg = dc * (Dtile / 32u) + c;
#pragma unroll 4
                                for (uint32_t q = 0; q < q_end; ++q) {
                                    const float dov = sBuf[q * QRowStride + d_local];
#pragma unroll
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        acc_dv[r][c_reg] = fmaf(sP[ty * Kc + r][q], dov, acc_dv[r][c_reg]);
                                    }
                                }
                            }
                            __syncthreads();
                        }

                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            if (q_vec4) {
                                for (uint32_t idx = tid; idx < Br * Dtile4; idx += 128u) {
                                    const uint32_t qr = idx / Dtile4;
                                    const uint32_t qd = idx & (Dtile4 - 1u);
                                    const uint32_t q_idx = q0 + qr;
                                    float4 qv{0.0f, 0.0f, 0.0f, 0.0f};
                                    if (q_idx < Tq) {
                                        qv = reinterpret_cast<const float4 *>(
                                            Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off)[qd];
                                    }
                                    const uint32_t d = qd << 2;
                                    sBuf[qr * QRowStride + d + 0u] = qv.x;
                                    sBuf[qr * QRowStride + d + 1u] = qv.y;
                                    sBuf[qr * QRowStride + d + 2u] = qv.z;
                                    sBuf[qr * QRowStride + d + 3u] = qv.w;
                                }
                            } else {
                                for (uint32_t qr = ty; qr < Br; qr += Groups) {
                                    const uint32_t q_idx = q0 + qr;
                                    if (q_idx < Tq) {
                                        const float *pq = Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sBuf[qr * QRowStride + d] = pq[d];
                                        }
                                    } else {
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sBuf[qr * QRowStride + d] = 0.0f;
                                        }
                                    }
                                }
                            }
                            __syncthreads();
#pragma unroll
                            for (uint32_t c = 0; c < Dtile / 32u; ++c) {
                                const uint32_t d_local = tx + c * 32u;
                                const uint32_t c_reg = dc * (Dtile / 32u) + c;
#pragma unroll 4
                                for (uint32_t q = 0; q < q_end; ++q) {
                                    const float qv = sBuf[q * QRowStride + d_local];
#pragma unroll
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        acc_dk[r][c_reg] = fmaf(sDS[ty * Kc + r][q], qv, acc_dk[r][c_reg]);
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }
                }

                if (dkv_vec4) {
#pragma unroll
                    for (uint32_t r = 0; r < Kc; ++r) {
                        const uint32_t lr = ty * Kc + r;
#pragma unroll
                        for (uint32_t c = 0; c < Dh / 32u; ++c) {
                            sK[lr][tx + c * 32u] = acc_dk[r][c];
                            sV[lr][tx + c * 32u] = acc_dv[r][c];
                        }
                    }
                    __syncthreads();
                    for (uint32_t idx = tid; idx < Bc * Dh4; idx += 128u) {
                        const uint32_t lr = idx / Dh4;
                        const uint32_t qd = idx & (Dh4 - 1u);
                        const uint32_t kr = k_base + lr;
                        if (kr < Tk) {
                            const uint32_t d = qd << 2;
                            const uint64_t off = kv_base + uint64_t(kr) * kv_row_stride;
                            reinterpret_cast<float4 *>(dK + off)[qd] =
                                float4{sK[lr][d + 0u], sK[lr][d + 1u], sK[lr][d + 2u], sK[lr][d + 3u]};
                            reinterpret_cast<float4 *>(dV + off)[qd] =
                                float4{sV[lr][d + 0u], sV[lr][d + 1u], sV[lr][d + 2u], sV[lr][d + 3u]};
                        }
                    }
                } else {
                    for (uint32_t r = 0; r < Kc; ++r) {
                        const uint32_t kr = k_base + ty * Kc + r;
                        if (kr < Tk) {
                            float *pdk = dK + kv_base + uint64_t(kr) * kv_row_stride;
                            float *pdv = dV + kv_base + uint64_t(kr) * kv_row_stride;
                            for (uint32_t c = 0; c < Dh / 32u; ++c) {
                                pdk[tx + c * 32u] = acc_dk[r][c];
                                pdv[tx + c * 32u] = acc_dv[r][c];
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- Fused LayerNorm, RMSNorm, Softmax, Bias+Act, SwiGLU, ReLU-Bwd & Peephole Kernels ---

__global__ void norm_affine_vec4_kernel(uint64_t rows, uint64_t quads,
                                        const float * __restrict__ x,
                                        const float * __restrict__ std_col,
                                        const float * __restrict__ gamma,
                                        const float * __restrict__ beta,
                                        float * __restrict__ norm_out,
                                        float * __restrict__ scaled_out,
                                        float * __restrict__ out) {
    const float4 *px = reinterpret_cast<const float4 *>(x);
    const float4 *pg = reinterpret_cast<const float4 *>(gamma);
    const float4 *pb = reinterpret_cast<const float4 *>(beta);
    float4 *on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 *os = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 *dst = reinterpret_cast<float4 *>(out);
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float inv_sd = 1.0f / std_col[r];
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 v = px[base + q];
            const float4 n4{v.x * inv_sd, v.y * inv_sd, v.z * inv_sd, v.w * inv_sd};
            if (on) on[base + q] = n4;
            const float4 g4 = pg[q];
            const float4 s4{n4.x * g4.x, n4.y * g4.y, n4.z * g4.z, n4.w * g4.w};
            if (os) os[base + q] = s4;
            const float4 b4 = pb[q];
            dst[base + q] = float4{s4.x + b4.x, s4.y + b4.y, s4.z + b4.z, s4.w + b4.w};
        }
    }
}

template <unsigned Quads, bool HasResidual = false>
__global__ void layernorm_full_vec4_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ residual_b,
    const float * __restrict__ eps_ptr,
    const float * __restrict__ gamma, const float * __restrict__ beta,
    float * __restrict__ sum_out,
    float * __restrict__ mean_out, float * __restrict__ centered_out, float * __restrict__ sq_out,
    float * __restrict__ var_out, float * __restrict__ stab_out, float * __restrict__ dev_out,
    float * __restrict__ norm_out, float * __restrict__ scaled_out, float * __restrict__ out) {
    __shared__ double sdata[kMaxWaves];
    const uint64_t cols = quads << 2;
    const double inv_cols = 1.0 / double(cols);
    const float eps = *eps_ptr;
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    const float4 * __restrict__ prb = HasResidual ? reinterpret_cast<const float4 *>(residual_b) : nullptr;
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gamma);
    const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(beta);
    float4 * __restrict__ osum = (HasResidual && sum_out) ? reinterpret_cast<float4 *>(sum_out) : nullptr;
    float4 * __restrict__ oc = centered_out ? reinterpret_cast<float4 *>(centered_out) : nullptr;
    float4 * __restrict__ osq = sq_out ? reinterpret_cast<float4 *>(sq_out) : nullptr;
    float4 * __restrict__ on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 * __restrict__ osc = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);
    if constexpr (!HasResidual) {
        (void)residual_b;
        (void)sum_out;
        (void)prb;
        (void)osum;
    }

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float4 vals[Quads]{};
        double sum = 0.0;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                float4 v = px[rbase + q];
                if constexpr (HasResidual) {
                    const float4 rb = prb[rbase + q];
                    v = float4{v.x + rb.x, v.y + rb.y, v.z + rb.z, v.w + rb.w};
                    if (osum) osum[rbase + q] = v;
                }
                vals[k] = v;
                sum += double(v.x) + double(v.y) + double(v.z) + double(v.w);
            }
        }
        const float mean = static_cast<float>(d_block_reduce_sum_f64(sum, sdata) * inv_cols);

        double vsum = 0.0;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 c{vals[k].x - mean, vals[k].y - mean,
                               vals[k].z - mean, vals[k].w - mean};
                vals[k] = c;
                if (oc) oc[rbase + q] = c;
                const float4 s2v{c.x * c.x, c.y * c.y, c.z * c.z, c.w * c.w};
                if (osq) osq[rbase + q] = s2v;
                vsum += double(s2v.x) + double(s2v.y) + double(s2v.z) + double(s2v.w);
            }
        }
        const float var = static_cast<float>(d_block_reduce_sum_f64(vsum, sdata) * inv_cols);
        const float stab = var + eps;
        const float dev = sqrtf(stab);
        const float inv_dev = 1.0f / dev;

        if (threadIdx.x == 0u) {
            if (mean_out) mean_out[row] = mean;
            if (var_out) var_out[row] = var;
            if (stab_out) stab_out[row] = stab;
            if (dev_out) dev_out[row] = dev;
        }
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 n4{vals[k].x * inv_dev, vals[k].y * inv_dev,
                                vals[k].z * inv_dev, vals[k].w * inv_dev};
                if (on) on[rbase + q] = n4;
                const float4 g4 = pg[q];
                const float4 sc4{n4.x * g4.x, n4.y * g4.y, n4.z * g4.z, n4.w * g4.w};
                if (osc) osc[rbase + q] = sc4;
                const float4 b4 = pb[q];
                dst[rbase + q] = float4{sc4.x + b4.x, sc4.y + b4.y, sc4.z + b4.z, sc4.w + b4.w};
            }
        }
    }
}

template <unsigned Quads>
__global__ void layernorm_bwd_dx_vec4_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ dy, const float * __restrict__ norm,
    const float * __restrict__ dev, const float * __restrict__ gamma,
    float * __restrict__ dx,
    const float * __restrict__ scale1_ptr, const float * __restrict__ scale2_ptr) {
    __shared__ double sdata[2u * kMaxWaves];
    const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
    const float4 * __restrict__ pn = reinterpret_cast<const float4 *>(norm);
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gamma);
    float4 * __restrict__ pdx = reinterpret_cast<float4 *>(dx);
    const float inv_cols = 1.0f / float(quads << 2);
    const float s1_scale = scale2_ptr ? *scale2_ptr : inv_cols;
    const float s2_scale = scale1_ptr ? *scale1_ptr : inv_cols;

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float4 dn[Quads]{};
        float4 nv[Quads]{};
        double s1 = 0.0, s2 = 0.0;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 g = pg[q];
                const float4 d = pdy[rbase + q];
                const float4 n = pn[rbase + q];
                const float4 dg{d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w};
                dn[k] = dg;
                nv[k] = n;
                s1 += double(dg.x) + double(dg.y) + double(dg.z) + double(dg.w);
                s2 += double(dg.x) * double(n.x) + double(dg.y) * double(n.y) +
                      double(dg.z) * double(n.z) + double(dg.w) * double(n.w);
            }
        }
        d_block_reduce_sum2_f64(s1, s2, sdata);
        const float m1 = static_cast<float>(s1) * s1_scale;
        const float m2 = static_cast<float>(s2) * s2_scale;
        const float inv_d = 1.0f / dev[row];
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                pdx[rbase + q] = float4{
                    (dn[k].x - m1 - nv[k].x * m2) * inv_d,
                    (dn[k].y - m1 - nv[k].y * m2) * inv_d,
                    (dn[k].z - m1 - nv[k].z * m2) * inv_d,
                    (dn[k].w - m1 - nv[k].w * m2) * inv_d
                };
            }
        }
    }
}

__global__ void layernorm_bwd_dgb_kernel(uint64_t rows, uint64_t quads,
                                         const float * __restrict__ dy,
                                         const float * __restrict__ norm,
                                         float * __restrict__ dgamma,
                                         float * __restrict__ dbeta) {
    __shared__ float smem[kBlockSize * 8];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned bx_w = blockDim.x, by_h = blockDim.y;
    const unsigned tid = ty * bx_w + tx;
    const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
    const float4 * __restrict__ pn = reinterpret_cast<const float4 *>(norm);
    float4 * __restrict__ pdg = dgamma ? reinterpret_cast<float4 *>(dgamma) : nullptr;
    float4 * __restrict__ pdb = dbeta ? reinterpret_cast<float4 *>(dbeta) : nullptr;

    for (uint64_t q_base = uint64_t(blockIdx.x) * bx_w; q_base < quads;
         q_base += uint64_t(gridDim.x) * bx_w) {
        const uint64_t q = q_base + tx;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        if (q < quads) {
            for (uint64_t r = ty; r < rows; r += by_h) {
                const float4 d = pdy[r * quads + q];
                const float4 n = pn[r * quads + q];
                b0 += d.x; b1 += d.y; b2 += d.z; b3 += d.w;
                g0 = fmaf(d.x, n.x, g0); g1 = fmaf(d.y, n.y, g1);
                g2 = fmaf(d.z, n.z, g2); g3 = fmaf(d.w, n.w, g3);
            }
        }
        smem[tid * 8 + 0] = b0; smem[tid * 8 + 1] = b1;
        smem[tid * 8 + 2] = b2; smem[tid * 8 + 3] = b3;
        smem[tid * 8 + 4] = g0; smem[tid * 8 + 5] = g1;
        smem[tid * 8 + 6] = g2; smem[tid * 8 + 7] = g3;
        __syncthreads();
        for (unsigned stride = by_h >> 1; stride > 0u; stride >>= 1) {
            if (ty < stride) {
                const unsigned other = (ty + stride) * bx_w + tx;
#pragma unroll
                for (unsigned c = 0; c < 8u; ++c) smem[tid * 8 + c] += smem[other * 8 + c];
            }
            __syncthreads();
        }
        if (ty == 0u && q < quads) {
            if (pdb) {
                pdb[q] = float4{smem[tx * 8 + 0], smem[tx * 8 + 1],
                                smem[tx * 8 + 2], smem[tx * 8 + 3]};
            }
            if (pdg) {
                pdg[q] = float4{smem[tx * 8 + 4], smem[tx * 8 + 5],
                                smem[tx * 8 + 6], smem[tx * 8 + 7]};
            }
        }
        __syncthreads();
    }
}

template <unsigned Quads, bool HasResidual = false>
__global__ void rmsnorm_full_vec4_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ residual_b,
    const float * __restrict__ eps_ptr,
    const float * __restrict__ scale,
    float * __restrict__ sum_out,
    float * __restrict__ sq_out, float * __restrict__ mean_sq_out,
    float * __restrict__ stab_out, float * __restrict__ inv_rms_out,
    float * __restrict__ norm_out, float * __restrict__ out) {
    __shared__ double sdata[kMaxWaves];
    const uint64_t cols = quads << 2;
    const double inv_cols = 1.0 / double(cols);
    const float eps = *eps_ptr;
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    const float4 * __restrict__ prb = HasResidual ? reinterpret_cast<const float4 *>(residual_b) : nullptr;
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(scale);
    float4 * __restrict__ osum = (HasResidual && sum_out) ? reinterpret_cast<float4 *>(sum_out) : nullptr;
    float4 * __restrict__ osq = sq_out ? reinterpret_cast<float4 *>(sq_out) : nullptr;
    float4 * __restrict__ on = norm_out ? reinterpret_cast<float4 *>(norm_out) : nullptr;
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);
    if constexpr (!HasResidual) {
        (void)residual_b;
        (void)sum_out;
        (void)prb;
        (void)osum;
    }

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float4 vals[Quads]{};
        double vsum = 0.0;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                float4 v = px[rbase + q];
                if constexpr (HasResidual) {
                    const float4 rb = prb[rbase + q];
                    v = float4{v.x + rb.x, v.y + rb.y, v.z + rb.z, v.w + rb.w};
                    if (osum) osum[rbase + q] = v;
                }
                vals[k] = v;
                const float4 s2v{v.x * v.x, v.y * v.y, v.z * v.z, v.w * v.w};
                if (osq) osq[rbase + q] = s2v;
                vsum += double(s2v.x) + double(s2v.y) + double(s2v.z) + double(s2v.w);
            }
        }
        const float mean_sq = static_cast<float>(d_block_reduce_sum_f64(vsum, sdata) * inv_cols);
        const float stab = mean_sq + eps;
        const float inv_rms = 1.0f / sqrtf(stab);

        if (threadIdx.x == 0u) {
            if (mean_sq_out) mean_sq_out[row] = mean_sq;
            if (stab_out) stab_out[row] = stab;
            if (inv_rms_out) inv_rms_out[row] = inv_rms;
        }
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 n4{vals[k].x * inv_rms, vals[k].y * inv_rms,
                                vals[k].z * inv_rms, vals[k].w * inv_rms};
                if (on) on[rbase + q] = n4;
                const float4 g4 = pg[q];
                dst[rbase + q] = float4{n4.x * g4.x, n4.y * g4.y, n4.z * g4.z, n4.w * g4.w};
            }
        }
    }
}

template <unsigned Quads>
__global__ void rmsnorm_bwd_dx_vec4_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ dy, const float * __restrict__ norm,
    const float * __restrict__ inv_rms, const float * __restrict__ scale,
    float * __restrict__ dx,
    const float * __restrict__ coeff1_ptr, const float * __restrict__ coeff2_ptr) {
    __shared__ double sdata[kMaxWaves];
    const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
    const float4 * __restrict__ pn = reinterpret_cast<const float4 *>(norm);
    const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(scale);
    float4 * __restrict__ pdx = reinterpret_cast<float4 *>(dx);
    const float scale_m2 = (coeff1_ptr && coeff2_ptr)
        ? (2.0f * (*coeff1_ptr) * (*coeff2_ptr))
        : (-1.0f / float(quads << 2));

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float4 dn[Quads]{};
        float4 nv[Quads]{};
        double s2 = 0.0;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 g = pg[q];
                const float4 d = pdy[rbase + q];
                const float4 n = pn[rbase + q];
                const float4 dg{d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w};
                dn[k] = dg;
                nv[k] = n;
                s2 += double(dg.x) * double(n.x) + double(dg.y) * double(n.y) +
                      double(dg.z) * double(n.z) + double(dg.w) * double(n.w);
            }
        }
        const float m2 = static_cast<float>(d_block_reduce_sum_f64(s2, sdata)) * scale_m2;
        const float r = inv_rms[row];
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                pdx[rbase + q] = float4{
                    (dn[k].x + nv[k].x * m2) * r,
                    (dn[k].y + nv[k].y * m2) * r,
                    (dn[k].z + nv[k].z * m2) * r,
                    (dn[k].w + nv[k].w * m2) * r
                };
            }
        }
    }
}

template <unsigned Quads, bool HasScaleMask>
__global__ void softmax_vec4_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ x, const float * __restrict__ scale_ptr,
    const float * __restrict__ mask, uint64_t mask_rows,
    float * __restrict__ scaled_out, float * __restrict__ masked_out,
    float * __restrict__ log_out, float * __restrict__ exp_out) {
    __shared__ float smax[kMaxWaves];
    __shared__ double ssum[kMaxWaves];
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    float4 * __restrict__ ol = log_out ? reinterpret_cast<float4 *>(log_out) : nullptr;
    float4 * __restrict__ oe = exp_out ? reinterpret_cast<float4 *>(exp_out) : nullptr;
    float sc = 1.0f;
    bool has_scale = false;
    const float4 *pm = nullptr;
    float4 *os = nullptr;
    float4 *om = nullptr;
    if constexpr (HasScaleMask) {
        sc = scale_ptr ? *scale_ptr : 1.0f;
        has_scale = scale_ptr != nullptr;
        pm = mask ? reinterpret_cast<const float4 *>(mask) : nullptr;
        os = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
        om = masked_out ? reinterpret_cast<float4 *>(masked_out) : nullptr;
    } else {
        (void)scale_ptr;
        (void)mask;
        (void)mask_rows;
        (void)scaled_out;
        (void)masked_out;
    }

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        const uint64_t mbase = (HasScaleMask && pm) ? (row % mask_rows) * quads : 0ULL;
        float4 vals[Quads]{};
        float4 exps[Quads]{};
        float local_max = -INFINITY;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                float4 v = px[rbase + q];
                if constexpr (HasScaleMask) {
                    if (has_scale) {
                        v = float4{v.x * sc, v.y * sc, v.z * sc, v.w * sc};
                        if (os) os[rbase + q] = v;
                    }
                    if (pm) {
                        const float4 m = pm[mbase + q];
                        v = float4{v.x + m.x, v.y + m.y, v.z + m.z, v.w + m.w};
                        if (om) om[rbase + q] = v;
                    }
                }
                vals[k] = v;
                local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
        }
        const float peak = d_block_reduce_max_f32(local_max, smax);

        double local_sum = 0.0;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 c{vals[k].x - peak, vals[k].y - peak,
                               vals[k].z - peak, vals[k].w - peak};
                vals[k] = c;
                const float4 e{expf(c.x), expf(c.y), expf(c.z), expf(c.w)};
                exps[k] = e;
                local_sum += double(e.x) + double(e.y) + double(e.z) + double(e.w);
            }
        }
        const double total = d_block_reduce_sum_f64(local_sum, ssum);
        const float shift = ol ? static_cast<float>(log(total)) : 0.0f;
        const float inv_total = oe ? static_cast<float>(1.0 / total) : 0.0f;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                if (ol) {
                    ol[rbase + q] = float4{vals[k].x - shift, vals[k].y - shift,
                                           vals[k].z - shift, vals[k].w - shift};
                }
                if (oe) {
                    oe[rbase + q] = float4{exps[k].x * inv_total, exps[k].y * inv_total,
                                           exps[k].z * inv_total, exps[k].w * inv_total};
                }
            }
        }
    }
}

template <unsigned Items>
__global__ void log_softmax_reg_kernel(HemeSpec spec, const float * __restrict__ x,
                                       float * __restrict__ log_out,
                                       float * __restrict__ exp_out) {
    __shared__ float smax[kMaxWaves];
    __shared__ double ssum[kMaxWaves];
    const uint64_t cols = spec.cols;
    const uint64_t rows = spec.count / cols;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float *src = x + row * cols;
        float *ldst = log_out ? log_out + row * cols : nullptr;
        float *edst = exp_out ? exp_out + row * cols : nullptr;
        float vals[Items]{};
        float exps[Items]{};
        float local_max = -INFINITY;
#pragma unroll
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            const float v = j < cols ? src[j] : -INFINITY;
            vals[k] = v;
            local_max = fmaxf(local_max, v);
        }
        const float peak = d_block_reduce_max_f32(local_max, smax);
        double local = 0.0;
#pragma unroll
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            if (j < cols) {
                const float centered = vals[k] - peak;
                vals[k] = centered;
                const float ev = expf(centered);
                exps[k] = ev;
                local += double(ev);
            }
        }
        const double total = d_block_reduce_sum_f64(local, ssum);
        const float shift = ldst ? static_cast<float>(log(total)) : 0.0f;
        const float inv_total = edst ? static_cast<float>(1.0 / total) : 0.0f;
#pragma unroll
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            if (j < cols) {
                if (ldst) ldst[j] = vals[k] - shift;
                if (edst) edst[j] = exps[k] * inv_total;
            }
        }
    }
}

template <unsigned Quads>
__global__ void softmax_bwd_vec4_kernel(
    uint64_t rows, uint64_t quads,
    const float * __restrict__ dp, const float * __restrict__ probs,
    const float * __restrict__ scale_ptr, float * __restrict__ out) {
    __shared__ double sdata[kMaxWaves];
    const float sc = scale_ptr ? *scale_ptr : 1.0f;
    const float4 *pdp = reinterpret_cast<const float4 *>(dp);
    const float4 *pp = reinterpret_cast<const float4 *>(probs);
    float4 *po = reinterpret_cast<float4 *>(out);

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float4 dlog[Quads]{};
        float4 pv[Quads]{};
        double sum = 0.0;
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 g = pdp[rbase + q];
                const float4 p = pp[rbase + q];
                const float4 gp{g.x * p.x, g.y * p.y, g.z * p.z, g.w * p.w};
                dlog[k] = gp;
                pv[k] = p;
                sum += double(gp.x) + double(gp.y) + double(gp.z) + double(gp.w);
            }
        }
        const float dot = static_cast<float>(d_block_reduce_sum_f64(sum, sdata));
#pragma unroll
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                po[rbase + q] = float4{
                    (dlog[k].x - pv[k].x * dot) * sc,
                    (dlog[k].y - pv[k].y * dot) * sc,
                    (dlog[k].z - pv[k].z * dot) * sc,
                    (dlog[k].w - pv[k].w * dot) * sc
                };
            }
        }
    }
}

// Fused 2D row bias + activation (ReLU / GELU / SiLU / Tanh / Sigmoid), vec4 with hoisted bias.
template <uint64_t ActOp>
__global__ void bias_act_vec4_kernel(uint64_t rows, uint64_t quads,
                                     const float * __restrict__ x,
                                     const float * __restrict__ bias,
                                     float * __restrict__ bias_out,
                                     float * __restrict__ out) {
    auto act1 = [](float v) -> float {
        if constexpr (ActOp == HE_RELU) {
            return v < 0.0f ? 0.0f : v;
        } else if constexpr (ActOp == HE_GELU) {
            constexpr float inv_sqrt2 = 0.70710678118654752440f;
            return 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        } else if constexpr (ActOp == HE_SILU) {
            const float z = expf(-fabsf(v));
            const float s = v >= 0.0f ? (1.0f / (1.0f + z)) : (z / (1.0f + z));
            return v * s;
        } else if constexpr (ActOp == HE_TANH) {
            return tanhf(v);
        } else {
            const float z = expf(-fabsf(v));
            return v >= 0.0f ? (1.0f / (1.0f + z)) : (z / (1.0f + z));
        }
    };
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(bias);
    float4 * __restrict__ ob = bias_out ? reinterpret_cast<float4 *>(bias_out) : nullptr;
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);
    const uint64_t r_stride = uint64_t(gridDim.y) * blockDim.y;
    for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
         q += uint64_t(gridDim.x) * blockDim.x) {
        const float4 b4 = pb[q];
        for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
             r += r_stride) {
            const uint64_t idx = r * quads + q;
            const float4 v = px[idx];
            const float4 m{v.x + b4.x, v.y + b4.y, v.z + b4.z, v.w + b4.w};
            if (ob) ob[idx] = m;
            dst[idx] = float4{act1(m.x), act1(m.y), act1(m.z), act1(m.w)};
        }
    }
}

__global__ void broadcast2d_unary_vec4_kernel(uint64_t bin_op, uint64_t un_op,
                                              uint64_t rows, uint64_t quads, bool col_bcast,
                                              const float * __restrict__ a,
                                              const float * __restrict__ b,
                                              float * __restrict__ mid_out,
                                              float * __restrict__ out) {
    const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
    float4 * __restrict__ mid = mid_out ? reinterpret_cast<float4 *>(mid_out) : nullptr;
    float4 * __restrict__ dst = reinterpret_cast<float4 *>(out);
    if (!col_bcast) {
        const float4 * __restrict__ pb4 = reinterpret_cast<const float4 *>(b);
        const uint64_t r_stride = uint64_t(gridDim.y) * blockDim.y;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 y = pb4[q];
            for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
                 r += r_stride) {
                const uint64_t idx = r * quads + q;
                const float4 x = pa[idx];
                const float4 m{apply_binary_basic(bin_op, x.x, y.x), apply_binary_basic(bin_op, x.y, y.y),
                               apply_binary_basic(bin_op, x.z, y.z), apply_binary_basic(bin_op, x.w, y.w)};
                if (mid) mid[idx] = m;
                dst[idx] = float4{apply_unary_basic(un_op, m.x), apply_unary_basic(un_op, m.y),
                                  apply_unary_basic(un_op, m.z), apply_unary_basic(un_op, m.w)};
            }
        }
        return;
    }
    for (uint64_t r = uint64_t(blockIdx.y) * blockDim.y + threadIdx.y; r < rows;
         r += uint64_t(gridDim.y) * blockDim.y) {
        const float bv = b[r];
        const uint64_t base = r * quads;
        for (uint64_t q = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads;
             q += uint64_t(gridDim.x) * blockDim.x) {
            const float4 x = pa[base + q];
            const float4 m{apply_binary_basic(bin_op, x.x, bv), apply_binary_basic(bin_op, x.y, bv),
                           apply_binary_basic(bin_op, x.z, bv), apply_binary_basic(bin_op, x.w, bv)};
            if (mid) mid[base + q] = m;
            dst[base + q] = float4{apply_unary_basic(un_op, m.x), apply_unary_basic(un_op, m.y),
                                   apply_unary_basic(un_op, m.z), apply_unary_basic(un_op, m.w)};
        }
    }
}

// Fused SwiGLU: out = silu(gate) * up (with optional silu_out writeback), float4 vectorized.
__global__ void swiglu_kernel(uint64_t n,
                              const float * __restrict__ gate,
                              const float * __restrict__ up,
                              float * __restrict__ silu_out,
                              float * __restrict__ out) {
    auto silu1 = [](float g) -> float {
        const float z = expf(-fabsf(g));
        const float s = g >= 0.0f ? (1.0f / (1.0f + z)) : (z / (1.0f + z));
        return g * s;
    };
    const uint64_t quads = n >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(gate) && aligned16(up) && aligned16(out) &&
        (!silu_out || aligned16(silu_out))) {
        const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(gate);
        const float4 * __restrict__ pu = reinterpret_cast<const float4 *>(up);
        float4 * __restrict__ os = silu_out ? reinterpret_cast<float4 *>(silu_out) : nullptr;
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g = pg[i];
            const float4 u = pu[i];
            const float4 sg{silu1(g.x), silu1(g.y), silu1(g.z), silu1(g.w)};
            if (os) os[i] = sg;
            po[i] = float4{sg.x * u.x, sg.y * u.y, sg.z * u.z, sg.w * u.w};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            const float sg = silu1(gate[i]);
            if (silu_out) silu_out[i] = sg;
            out[i] = sg * up[i];
        }
        return;
    }
    for (uint64_t i = tid; i < n; i += stride) {
        const float sg = silu1(gate[i]);
        if (silu_out) silu_out[i] = sg;
        out[i] = sg * up[i];
    }
}

__global__ void relu_bwd_kernel(uint64_t n, const float * __restrict__ dy,
                                const float * __restrict__ act,
                                float * __restrict__ mask_out, float * __restrict__ dx_out) {
    const uint64_t quads = n >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(dy) && aligned16(act) && aligned16(dx_out) &&
        (!mask_out || aligned16(mask_out))) {
        const float4 * __restrict__ pdy = reinterpret_cast<const float4 *>(dy);
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(act);
        float4 * __restrict__ om = mask_out ? reinterpret_cast<float4 *>(mask_out) : nullptr;
        float4 * __restrict__ odx = reinterpret_cast<float4 *>(dx_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g = pdy[i];
            const float4 a = pa[i];
            const float4 m{a.x > 0.0f ? 1.0f : 0.0f, a.y > 0.0f ? 1.0f : 0.0f,
                           a.z > 0.0f ? 1.0f : 0.0f, a.w > 0.0f ? 1.0f : 0.0f};
            if (om) om[i] = m;
            odx[i] = float4{g.x * m.x, g.y * m.y, g.z * m.z, g.w * m.w};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            const float m = act[i] > 0.0f ? 1.0f : 0.0f;
            if (mask_out) mask_out[i] = m;
            dx_out[i] = dy[i] * m;
        }
        return;
    }
    for (uint64_t i = tid; i < n; i += stride) {
        const float m = act[i] > 0.0f ? 1.0f : 0.0f;
        if (mask_out) mask_out[i] = m;
        dx_out[i] = dy[i] * m;
    }
}

// Fused consecutive flat elementwise pair when intermediate is dead (modes 0..5).
__global__ void flat_pair_kernel(uint8_t mode, uint64_t op1, uint64_t op2, uint64_t count,
                                 const float * __restrict__ a, const float * __restrict__ b,
                                 const float * __restrict__ c, float * __restrict__ out) {
    const float sc = (mode == 5u) ? c[0] : 0.0f;
    auto eval = [&](float va, float vb, float vc) -> float {
        if (mode == 0u) return apply_unary_basic(op2, apply_binary_basic(op1, va, vb));
        if (mode == 1u) return apply_binary_basic(op2, apply_unary_basic(op1, va), vb);
        if (mode == 2u) return apply_binary_basic(op2, vb, apply_unary_basic(op1, va));
        if (mode == 3u) return apply_binary_basic(op2, apply_binary_basic(op1, va, vb), vc);
        if (mode == 4u) return apply_binary_basic(op2, vc, apply_binary_basic(op1, va, vb));
        return apply_binary_basic(op2, apply_binary_basic(op1, va, vb), sc);
    };
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool need_c = (mode == 3u || mode == 4u);
    if (quads > 0ULL && aligned16(a) && aligned16(b) && aligned16(out) &&
        (!need_c || aligned16(c))) {
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(a);
        const float4 * __restrict__ pb = reinterpret_cast<const float4 *>(b);
        const float4 * __restrict__ pc = need_c ? reinterpret_cast<const float4 *>(c) : nullptr;
        float4 * __restrict__ po = reinterpret_cast<float4 *>(out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 xa = pa[i];
            const float4 xb = pb[i];
            const float4 xc = pc ? pc[i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
            po[i] = float4{eval(xa.x, xb.x, xc.x), eval(xa.y, xb.y, xc.y),
                           eval(xa.z, xb.z, xc.z), eval(xa.w, xb.w, xc.w)};
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            out[i] = eval(a[i], b[i], need_c ? c[i] : 0.0f);
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        out[i] = eval(a[i], b[i], need_c ? c[i] : 0.0f);
    }
}

// --- Fused Optimizer Kernels (float4 vectorized, multi-tensor Adam/AdamW & SGD, coalesced atomics) ---

struct AdamTensorDesc {
    uint64_t n;
    const float *grad;
    const float *m_in;
    const float *v_in;
    const float *w_in;
    float *m_out;
    float *v_out;
    float *w_out;
    uint32_t block_start;
    uint16_t num_blocks;
    uint16_t flags;
};

struct AdamMultiBatch {
    uint32_t count;
    uint32_t has_powers;
    uint32_t pow_flags;
    uint32_t pad;
    const float *p1;
    const float *b1;
    const float *one;
    float *p1_out;
    float *c1_out;
    const float *p2;
    const float *b2;
    float *p2_out;
    float *c2_out;
    const float *a1;
    const float *a2;
    const float *c1_in;
    const float *c2_in;
    const float *eps;
    const float *lr;
    const float *wd;
    AdamTensorDesc t[kMaxAdamBatch];
};

__global__ void adam_multi_step_kernel(AdamMultiBatch batch, int32_t *invalid) {
    const float b1 = *batch.b1, b2 = *batch.b2;
    float c1 = 1.0f, c2 = 1.0f;
    if (batch.has_powers) {
        const float o = *batch.one;
        const float n1 = (*batch.p1) * b1;
        c1 = o - n1;
        const float n2 = (*batch.p2) * b2;
        c2 = o - n2;
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            *batch.p1_out = n1;
            *batch.c1_out = c1;
            *batch.p2_out = n2;
            *batch.c2_out = c2;
            if (((batch.pow_flags & 1u) && !isfinite(n1)) ||
                ((batch.pow_flags & 2u) && !isfinite(n2))) {
                atomicExch(invalid, 1);
            }
        }
        if (batch.count == 0u) return;
    } else {
        c1 = *batch.c1_in;
        c2 = *batch.c2_in;
    }

    const float a1 = *batch.a1, a2 = *batch.a2;
    const uint32_t bid = blockIdx.x;
    AdamTensorDesc d = batch.t[0];
#pragma unroll
    for (uint32_t k = 1u; k < kMaxAdamBatch; ++k) {
        if (k < batch.count && bid >= batch.t[k].block_start) d = batch.t[k];
    }
    const uint32_t local_block = bid - d.block_start;
    const uint64_t stride = uint64_t(d.num_blocks) * blockDim.x;
    const uint64_t n = d.n;
    const float eps = *batch.eps, lr = *batch.lr;
    const float wd = batch.wd ? *batch.wd : 0.0f;
    const bool has_wd = batch.wd != nullptr;
    const bool check_m = (d.flags & 1u) != 0u;
    const bool check_v = (d.flags & 2u) != 0u;
    const bool check_w = (d.flags & 4u) != 0u;
    const float inv_c1 = 1.0f / c1;
    const float inv_c2 = 1.0f / c2;
    bool any_bad = false;

    auto update_one = [&](float g, float m, float v, float w, float &mn, float &vn, float &wn) {
        const float sq = g * g;
        mn = m * b1 + g * a1;
        vn = v * b2 + sq * a2;
        const float dir = (mn * inv_c1) / (sqrtf(vn * inv_c2) + eps);
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((check_m && !isfinite(mn)) || (check_v && !isfinite(vn)) || (check_w && !isfinite(wn))) {
            any_bad = true;
        }
    };

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0ULL && aligned16(d.grad) && aligned16(d.m_in) && aligned16(d.v_in) &&
                      aligned16(d.w_in) && aligned16(d.m_out) && aligned16(d.v_out) &&
                      aligned16(d.w_out);
    const uint64_t tid = uint64_t(local_block) * blockDim.x + threadIdx.x;
    if (vec4) {
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = reinterpret_cast<const float4 *>(d.grad)[i];
            const float4 m4 = reinterpret_cast<const float4 *>(d.m_in)[i];
            const float4 v4 = reinterpret_cast<const float4 *>(d.v_in)[i];
            const float4 w4 = reinterpret_cast<const float4 *>(d.w_in)[i];
            float4 mn4{}, vn4{}, wn4{};
            update_one(g4.x, m4.x, v4.x, w4.x, mn4.x, vn4.x, wn4.x);
            update_one(g4.y, m4.y, v4.y, w4.y, mn4.y, vn4.y, wn4.y);
            update_one(g4.z, m4.z, v4.z, w4.z, mn4.z, vn4.z, wn4.z);
            update_one(g4.w, m4.w, v4.w, w4.w, mn4.w, vn4.w, wn4.w);
            reinterpret_cast<float4 *>(d.m_out)[i] = mn4;
            reinterpret_cast<float4 *>(d.v_out)[i] = vn4;
            reinterpret_cast<float4 *>(d.w_out)[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn, vn, wn;
            update_one(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn);
            d.m_out[i] = mn;
            d.v_out[i] = vn;
            d.w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float mn, vn, wn;
            update_one(d.grad[i], d.m_in[i], d.v_in[i], d.w_in[i], mn, vn, wn);
            d.m_out[i] = mn;
            d.v_out[i] = vn;
            d.w_out[i] = wn;
        }
    }
    if (any_bad) atomicExch(invalid, 1);
}

struct SgdTensorDesc {
    uint64_t n;
    const float *grad;
    const float *m_in;
    const float *w_in;
    float *m_out;
    float *w_out;
    uint32_t block_start;
    uint16_t num_blocks;
    uint16_t flags;
};

struct SgdMultiBatch {
    uint32_t count;
    uint32_t has_mom;
    const float *beta;
    const float *lr;
    const float *wd;
    SgdTensorDesc t[kMaxSgdBatch];
};

__global__ void sgd_multi_step_kernel(SgdMultiBatch batch, int32_t * __restrict__ invalid) {
    const uint32_t bid = blockIdx.x;
    SgdTensorDesc d = batch.t[0];
#pragma unroll
    for (uint32_t k = 1u; k < kMaxSgdBatch; ++k) {
        if (k < batch.count && bid >= batch.t[k].block_start) d = batch.t[k];
    }
    const uint32_t local_block = bid - d.block_start;
    const uint64_t stride = uint64_t(d.num_blocks) * blockDim.x;
    const uint64_t tid = uint64_t(local_block) * blockDim.x + threadIdx.x;
    const uint64_t n = d.n;
    const float beta = batch.beta ? *batch.beta : 0.0f;
    const float lr = *batch.lr;
    const float wd = batch.wd ? *batch.wd : 0.0f;
    const bool has_mom = batch.has_mom != 0u;
    const bool has_wd = batch.wd != nullptr;
    const bool check_m = (d.flags & 1u) != 0u;
    const bool check_w = (d.flags & 2u) != 0u;
    bool any_bad = false;

    auto update_one = [&](float g, float m, float w, float &mn, float &wn) {
        float dir = g;
        if (has_mom) {
            dir = m * beta + g;
            mn = dir;
            if (check_m && !isfinite(dir)) any_bad = true;
        }
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if (check_w && !isfinite(wn)) any_bad = true;
    };

    const uint64_t quads = n >> 2;
    const bool vec4 = quads > 0ULL && aligned16(d.grad) && aligned16(d.w_in) && aligned16(d.w_out) &&
                      (!has_mom || (aligned16(d.m_in) && aligned16(d.m_out)));
    if (vec4) {
        const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(d.grad);
        const float4 * __restrict__ pm = has_mom ? reinterpret_cast<const float4 *>(d.m_in) : nullptr;
        const float4 * __restrict__ pw = reinterpret_cast<const float4 *>(d.w_in);
        float4 * __restrict__ omo = has_mom ? reinterpret_cast<float4 *>(d.m_out) : nullptr;
        float4 * __restrict__ owo = reinterpret_cast<float4 *>(d.w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = pg[i];
            const float4 m4 = pm ? pm[i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
            const float4 w4 = pw[i];
            float4 mn4{}, wn4{};
            update_one(g4.x, m4.x, w4.x, mn4.x, wn4.x);
            update_one(g4.y, m4.y, w4.y, mn4.y, wn4.y);
            update_one(g4.z, m4.z, w4.z, mn4.z, wn4.z);
            update_one(g4.w, m4.w, w4.w, mn4.w, wn4.w);
            if (omo) omo[i] = mn4;
            owo[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn = 0.0f, wn = 0.0f;
            update_one(d.grad[i], has_mom ? d.m_in[i] : 0.0f, d.w_in[i], mn, wn);
            if (has_mom) d.m_out[i] = mn;
            d.w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float mn = 0.0f, wn = 0.0f;
            update_one(d.grad[i], has_mom ? d.m_in[i] : 0.0f, d.w_in[i], mn, wn);
            if (has_mom) d.m_out[i] = mn;
            d.w_out[i] = wn;
        }
    }
    if (any_bad) atomicExch(invalid, 1);
}

__global__ void sgd_step_kernel(
    uint64_t n, const float * __restrict__ grad, const float * __restrict__ m_in,
    const float * __restrict__ w_in, float * __restrict__ m_out, float * __restrict__ w_out,
    const float * __restrict__ betap, const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    bool check_m, bool check_w, int32_t * __restrict__ invalid) {
    const float beta = betap ? *betap : 0.0f;
    const float lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_mom = m_in != nullptr;
    const bool has_wd = wdp != nullptr;
    bool any_bad = false;

    auto update_one = [&](float g, float m, float w, float &mn, float &wn) {
        float dir = g;
        if (has_mom) {
            dir = m * beta + g;
            mn = dir;
            if (check_m && !isfinite(dir)) any_bad = true;
        }
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if (check_w && !isfinite(wn)) any_bad = true;
    };

    const uint64_t quads = n >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool vec4 = quads > 0ULL && aligned16(grad) && aligned16(w_in) && aligned16(w_out) &&
                      (!has_mom || (aligned16(m_in) && aligned16(m_out)));
    if (vec4) {
        const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(grad);
        const float4 * __restrict__ pm = has_mom ? reinterpret_cast<const float4 *>(m_in) : nullptr;
        const float4 * __restrict__ pw = reinterpret_cast<const float4 *>(w_in);
        float4 * __restrict__ omo = has_mom ? reinterpret_cast<float4 *>(m_out) : nullptr;
        float4 * __restrict__ owo = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = pg[i];
            const float4 m4 = pm ? pm[i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
            const float4 w4 = pw[i];
            float4 mn4{}, wn4{};
            update_one(g4.x, m4.x, w4.x, mn4.x, wn4.x);
            update_one(g4.y, m4.y, w4.y, mn4.y, wn4.y);
            update_one(g4.z, m4.z, w4.z, mn4.z, wn4.z);
            update_one(g4.w, m4.w, w4.w, mn4.w, wn4.w);
            if (omo) omo[i] = mn4;
            owo[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn = 0.0f, wn = 0.0f;
            update_one(grad[i], has_mom ? m_in[i] : 0.0f, w_in[i], mn, wn);
            if (has_mom) m_out[i] = mn;
            w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float mn = 0.0f, wn = 0.0f;
            update_one(grad[i], has_mom ? m_in[i] : 0.0f, w_in[i], mn, wn);
            if (has_mom) m_out[i] = mn;
            w_out[i] = wn;
        }
    }
    if (any_bad) atomicExch(invalid, 1);
}

__global__ void amsgrad_step_kernel(
    uint64_t n,
    const float * __restrict__ grad,
    const float * __restrict__ m_in,
    const float * __restrict__ v_in,
    const float * __restrict__ vmax_in,
    const float * __restrict__ w_in,
    float * __restrict__ m_out,
    float * __restrict__ v_out,
    float * __restrict__ vmax_out,
    float * __restrict__ w_out,
    const float * __restrict__ a1p,
    const float * __restrict__ a2p,
    const float * __restrict__ b1p,
    const float * __restrict__ b2p,
    const float * __restrict__ c1p,
    const float * __restrict__ c2p,
    const float * __restrict__ epsp,
    const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    uint32_t check_flags,
    int32_t * __restrict__ invalid) {
    const float a1 = *a1p, a2 = *a2p, b1 = *b1p, b2 = *b2p;
    const float inv_c1 = 1.0f / (*c1p), inv_c2 = 1.0f / (*c2p);
    const float eps = *epsp, lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_wd = wdp != nullptr;
    const bool chk_m = (check_flags & 1u) != 0u;
    const bool chk_v = (check_flags & 2u) != 0u;
    const bool chk_vm = (check_flags & 4u) != 0u;
    const bool chk_w = (check_flags & 8u) != 0u;
    bool any_bad = false;

    auto update_one = [&](float g, float m, float v, float vp, float w,
                          float &mn, float &vn, float &vmn, float &wn) {
        mn = m * b1 + g * a1;
        vn = v * b2 + (g * g) * a2;
        vmn = d_max_nan(vp, vn);
        const float dir = (mn * inv_c1) / (sqrtf(vmn * inv_c2) + eps);
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((chk_m && !isfinite(mn)) || (chk_v && !isfinite(vn)) ||
            (chk_vm && !isfinite(vmn)) || (chk_w && !isfinite(wn))) {
            any_bad = true;
        }
    };

    const uint64_t quads = n >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool vec4 = quads > 0ULL && aligned16(grad) && aligned16(m_in) && aligned16(v_in) &&
                      aligned16(vmax_in) && aligned16(w_in) && aligned16(m_out) &&
                      aligned16(v_out) && aligned16(vmax_out) && aligned16(w_out);
    if (vec4) {
        const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(grad);
        const float4 * __restrict__ pm = reinterpret_cast<const float4 *>(m_in);
        const float4 * __restrict__ pv = reinterpret_cast<const float4 *>(v_in);
        const float4 * __restrict__ pvm = reinterpret_cast<const float4 *>(vmax_in);
        const float4 * __restrict__ pw = reinterpret_cast<const float4 *>(w_in);
        float4 * __restrict__ om = reinterpret_cast<float4 *>(m_out);
        float4 * __restrict__ ov = reinterpret_cast<float4 *>(v_out);
        float4 * __restrict__ ovm = reinterpret_cast<float4 *>(vmax_out);
        float4 * __restrict__ ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = pg[i], m4 = pm[i], v4 = pv[i], vm4 = pvm[i], w4 = pw[i];
            float4 mn4{}, vn4{}, vmn4{}, wn4{};
            update_one(g4.x, m4.x, v4.x, vm4.x, w4.x, mn4.x, vn4.x, vmn4.x, wn4.x);
            update_one(g4.y, m4.y, v4.y, vm4.y, w4.y, mn4.y, vn4.y, vmn4.y, wn4.y);
            update_one(g4.z, m4.z, v4.z, vm4.z, w4.z, mn4.z, vn4.z, vmn4.z, wn4.z);
            update_one(g4.w, m4.w, v4.w, vm4.w, w4.w, mn4.w, vn4.w, vmn4.w, wn4.w);
            om[i] = mn4; ov[i] = vn4; ovm[i] = vmn4; ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn, vn, vmn, wn;
            update_one(grad[i], m_in[i], v_in[i], vmax_in[i], w_in[i], mn, vn, vmn, wn);
            m_out[i] = mn; v_out[i] = vn; vmax_out[i] = vmn; w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float mn, vn, vmn, wn;
            update_one(grad[i], m_in[i], v_in[i], vmax_in[i], w_in[i], mn, vn, vmn, wn);
            m_out[i] = mn; v_out[i] = vn; vmax_out[i] = vmn; w_out[i] = wn;
        }
    }
    if (any_bad) atomicExch(invalid, 1);
}

__global__ void lion_step_kernel(
    uint64_t n,
    const float * __restrict__ grad,
    const float * __restrict__ m_in,
    const float * __restrict__ w_in,
    float * __restrict__ m_out,
    float * __restrict__ w_out,
    const float * __restrict__ b1p,
    const float * __restrict__ a1p,
    const float * __restrict__ b2p,
    const float * __restrict__ a2p,
    const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    bool check_m,
    bool check_w,
    int32_t * __restrict__ invalid) {
    const float b1 = *b1p, a1 = *a1p, b2 = *b2p, a2 = *a2p;
    const float lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_wd = wdp != nullptr;
    bool any_bad = false;

    auto update_one = [&](float g, float m, float w, float &mn, float &wn) {
        const float interp = m * b1 + g * a1;
        const float dir = interp > 0.0f ? 1.0f : (interp < 0.0f ? -1.0f : (interp == 0.0f ? 0.0f : interp));
        mn = m * b2 + g * a2;
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((check_m && !isfinite(mn)) || (check_w && !isfinite(wn))) any_bad = true;
    };

    const uint64_t quads = n >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool vec4 = quads > 0ULL && aligned16(grad) && aligned16(m_in) && aligned16(w_in) &&
                      aligned16(m_out) && aligned16(w_out);
    if (vec4) {
        const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(grad);
        const float4 * __restrict__ pm = reinterpret_cast<const float4 *>(m_in);
        const float4 * __restrict__ pw = reinterpret_cast<const float4 *>(w_in);
        float4 * __restrict__ om = reinterpret_cast<float4 *>(m_out);
        float4 * __restrict__ ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = pg[i], m4 = pm[i], w4 = pw[i];
            float4 mn4{}, wn4{};
            update_one(g4.x, m4.x, w4.x, mn4.x, wn4.x);
            update_one(g4.y, m4.y, w4.y, mn4.y, wn4.y);
            update_one(g4.z, m4.z, w4.z, mn4.z, wn4.z);
            update_one(g4.w, m4.w, w4.w, mn4.w, wn4.w);
            om[i] = mn4; ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float mn, wn;
            update_one(grad[i], m_in[i], w_in[i], mn, wn);
            m_out[i] = mn; w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float mn, wn;
            update_one(grad[i], m_in[i], w_in[i], mn, wn);
            m_out[i] = mn; w_out[i] = wn;
        }
    }
    if (any_bad) atomicExch(invalid, 1);
}

__global__ void adagrad_step_kernel(
    uint64_t n,
    const float * __restrict__ grad,
    const float * __restrict__ acc_in,
    const float * __restrict__ w_in,
    float * __restrict__ acc_out,
    float * __restrict__ w_out,
    const float * __restrict__ epsp,
    const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    bool check_acc,
    bool check_w,
    int32_t * __restrict__ invalid) {
    const float eps = *epsp, lr = *lrp;
    const float wd = wdp ? *wdp : 0.0f;
    const bool has_wd = wdp != nullptr;
    bool any_bad = false;

    auto update_one = [&](float g, float a, float w, float &an, float &wn) {
        an = a + g * g;
        const float dir = g / (sqrtf(an) + eps);
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((check_acc && !isfinite(an)) || (check_w && !isfinite(wn))) any_bad = true;
    };

    const uint64_t quads = n >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool vec4 = quads > 0ULL && aligned16(grad) && aligned16(acc_in) && aligned16(w_in) &&
                      aligned16(acc_out) && aligned16(w_out);
    if (vec4) {
        const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(grad);
        const float4 * __restrict__ pa = reinterpret_cast<const float4 *>(acc_in);
        const float4 * __restrict__ pw = reinterpret_cast<const float4 *>(w_in);
        float4 * __restrict__ oa = reinterpret_cast<float4 *>(acc_out);
        float4 * __restrict__ ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = pg[i], a4 = pa[i], w4 = pw[i];
            float4 an4{}, wn4{};
            update_one(g4.x, a4.x, w4.x, an4.x, wn4.x);
            update_one(g4.y, a4.y, w4.y, an4.y, wn4.y);
            update_one(g4.z, a4.z, w4.z, an4.z, wn4.z);
            update_one(g4.w, a4.w, w4.w, an4.w, wn4.w);
            oa[i] = an4; ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float an, wn;
            update_one(grad[i], acc_in[i], w_in[i], an, wn);
            acc_out[i] = an; w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float an, wn;
            update_one(grad[i], acc_in[i], w_in[i], an, wn);
            acc_out[i] = an; w_out[i] = wn;
        }
    }
    if (any_bad) atomicExch(invalid, 1);
}

__global__ void rmsprop_step_kernel(
    uint64_t n,
    const float * __restrict__ grad,
    const float * __restrict__ sq_in,
    const float * __restrict__ gavg_in,
    const float * __restrict__ mom_in,
    const float * __restrict__ w_in,
    float * __restrict__ sq_out,
    float * __restrict__ gavg_out,
    float * __restrict__ mom_out,
    float * __restrict__ w_out,
    const float * __restrict__ alphap,
    const float * __restrict__ one_minus_ap,
    const float * __restrict__ floorp,
    const float * __restrict__ epsp,
    const float * __restrict__ momp,
    const float * __restrict__ lrp,
    const float * __restrict__ wdp,
    uint32_t check_flags,
    int32_t * __restrict__ invalid) {
    const float alpha = *alphap, oma = *one_minus_ap, eps = *epsp, lr = *lrp;
    const float vfloor = floorp ? *floorp : 0.0f;
    const float mom = momp ? *momp : 0.0f;
    const float wd = wdp ? *wdp : 0.0f;
    const bool centered = gavg_in != nullptr;
    const bool has_mom = mom_in != nullptr;
    const bool has_wd = wdp != nullptr;
    const bool chk_sq = (check_flags & 1u) != 0u;
    const bool chk_ga = (check_flags & 2u) != 0u;
    const bool chk_m = (check_flags & 4u) != 0u;
    const bool chk_w = (check_flags & 8u) != 0u;
    bool any_bad = false;

    auto update_one = [&](float g, float sq, float ga, float mo, float w,
                          float &sqn, float &gan, float &mon, float &wn) {
        sqn = sq * alpha + (g * g) * oma;
        float var = sqn;
        if (centered) {
            gan = ga * alpha + g * oma;
            if (chk_ga && !isfinite(gan)) any_bad = true;
            var = d_max_nan(sqn - gan * gan, vfloor);
        }
        const float step_dir = g / (sqrtf(var) + eps);
        float dir = step_dir;
        if (has_mom) {
            dir = mo * mom + step_dir;
            mon = dir;
            if (chk_m && !isfinite(dir)) any_bad = true;
        }
        const float delta = has_wd ? (dir + w * wd) : dir;
        wn = w - delta * lr;
        if ((chk_sq && !isfinite(sqn)) || (chk_w && !isfinite(wn))) any_bad = true;
    };

    const uint64_t quads = n >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool vec4 = quads > 0ULL && aligned16(grad) && aligned16(sq_in) && aligned16(w_in) &&
                      aligned16(sq_out) && aligned16(w_out) &&
                      (!centered || (aligned16(gavg_in) && aligned16(gavg_out))) &&
                      (!has_mom || (aligned16(mom_in) && aligned16(mom_out)));
    if (vec4) {
        const float4 * __restrict__ pg = reinterpret_cast<const float4 *>(grad);
        const float4 * __restrict__ psq = reinterpret_cast<const float4 *>(sq_in);
        const float4 * __restrict__ pga = centered ? reinterpret_cast<const float4 *>(gavg_in) : nullptr;
        const float4 * __restrict__ pmo = has_mom ? reinterpret_cast<const float4 *>(mom_in) : nullptr;
        const float4 * __restrict__ pw = reinterpret_cast<const float4 *>(w_in);
        float4 * __restrict__ osq = reinterpret_cast<float4 *>(sq_out);
        float4 * __restrict__ oga = centered ? reinterpret_cast<float4 *>(gavg_out) : nullptr;
        float4 * __restrict__ omo = has_mom ? reinterpret_cast<float4 *>(mom_out) : nullptr;
        float4 * __restrict__ ow = reinterpret_cast<float4 *>(w_out);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 g4 = pg[i], sq4 = psq[i], w4 = pw[i];
            const float4 ga4 = pga ? pga[i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
            const float4 mo4 = pmo ? pmo[i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
            float4 sqn4{}, gan4{}, mon4{}, wn4{};
            update_one(g4.x, sq4.x, ga4.x, mo4.x, w4.x, sqn4.x, gan4.x, mon4.x, wn4.x);
            update_one(g4.y, sq4.y, ga4.y, mo4.y, w4.y, sqn4.y, gan4.y, mon4.y, wn4.y);
            update_one(g4.z, sq4.z, ga4.z, mo4.z, w4.z, sqn4.z, gan4.z, mon4.z, wn4.z);
            update_one(g4.w, sq4.w, ga4.w, mo4.w, w4.w, sqn4.w, gan4.w, mon4.w, wn4.w);
            osq[i] = sqn4;
            if (oga) oga[i] = gan4;
            if (omo) omo[i] = mon4;
            ow[i] = wn4;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < n; i += stride) {
            float sqn = 0.0f, gan = 0.0f, mon = 0.0f, wn = 0.0f;
            update_one(grad[i], sq_in[i], centered ? gavg_in[i] : 0.0f,
                       has_mom ? mom_in[i] : 0.0f, w_in[i], sqn, gan, mon, wn);
            sq_out[i] = sqn;
            if (centered) gavg_out[i] = gan;
            if (has_mom) mom_out[i] = mon;
            w_out[i] = wn;
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float sqn = 0.0f, gan = 0.0f, mon = 0.0f, wn = 0.0f;
            update_one(grad[i], sq_in[i], centered ? gavg_in[i] : 0.0f,
                       has_mom ? mom_in[i] : 0.0f, w_in[i], sqn, gan, mon, wn);
            sq_out[i] = sqn;
            if (centered) gavg_out[i] = gan;
            if (has_mom) mom_out[i] = mon;
            w_out[i] = wn;
        }
    }
    if (any_bad) atomicExch(invalid, 1);
}

// --- Device-side finiteness validation and optional RCCL scaling ---

__global__ void finite_kernel(const float * __restrict__ x, uint64_t count,
                              int32_t * __restrict__ invalid) {
    bool bad = false;
    const uint64_t quads = count >> 2;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (quads > 0ULL && aligned16(x)) {
        const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
        for (uint64_t i = tid; i < quads; i += stride) {
            const float4 v = px[i];
            if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) bad = true;
        }
        const uint64_t tail = quads << 2;
        for (uint64_t i = tail + tid; i < count; i += stride) {
            if (!isfinite(x[i])) bad = true;
        }
    } else {
        for (uint64_t i = tid; i < count; i += stride) {
            if (!isfinite(x[i])) bad = true;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

__global__ void finite_typed_kernel(uint32_t dtype, const void * __restrict__ x,
                                    uint64_t count, int32_t * __restrict__ invalid) {
    bool bad = false;
    if (dtype == HE_DTYPE_F64) {
        const auto *pd = static_cast<const double *>(x);
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            if (!isfinite(pd[i])) bad = true;
        }
    } else {
        for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += uint64_t(gridDim.x) * blockDim.x) {
            if (!isfinite(load_scalar_as_f32(x, dtype, i))) bad = true;
        }
    }
    if (bad) atomicExch(invalid, 1);
}

__global__ void pack_validation_kernel(const int32_t * __restrict__ invalid,
                                       uint32_t obj_dtype,
                                       const void * __restrict__ objective,
                                       HostValidation * __restrict__ dst) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        if (obj_dtype == HE_DTYPE_F64) {
            const double dloss = static_cast<const double *>(objective)[0];
            const float loss = static_cast<float>(dloss);
            dst->failed = (*invalid != 0 || !isfinite(dloss)) ? 1 : 0;
            dst->loss = loss;
        } else {
            const float loss = load_scalar_as_f32(objective, obj_dtype, 0ULL);
            dst->failed = (*invalid != 0 || !isfinite(loss)) ? 1 : 0;
            dst->loss = loss;
        }
    }
}

#ifdef HEME_USE_RCCL
__global__ void scale_typed_inplace_kernel(uint32_t dtype, void * __restrict__ data,
                                           uint64_t count, float inv_world) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (dtype == HE_DTYPE_F32) {
        const uint64_t quads = count >> 2;
        if (quads > 0ULL && aligned16(data)) {
            float4 * __restrict__ pf = reinterpret_cast<float4 *>(data);
            for (uint64_t i = tid; i < quads; i += stride) {
                const float4 v = pf[i];
                pf[i] = float4{v.x * inv_world, v.y * inv_world, v.z * inv_world, v.w * inv_world};
            }
            const uint64_t tail = quads << 2;
            for (uint64_t i = tail + tid; i < count; i += stride) {
                static_cast<float *>(data)[i] *= inv_world;
            }
            return;
        }
        for (uint64_t i = tid; i < count; i += stride) {
            static_cast<float *>(data)[i] *= inv_world;
        }
        return;
    }
    for (uint64_t i = tid; i < count; i += stride) {
        const float v = load_scalar_as_f32(data, dtype, i);
        store_f32_as_scalar(data, dtype, i, v * inv_world);
    }
}
#endif

// --- Host kernel launch helpers ---

inline unsigned tile_tx(uint64_t width) {
    if (width <= 8) return 8u;
    if (width <= 16) return 16u;
    if (width <= 32) return 32u;
    if (width <= 64) return 64u;
    if (width <= 128) return 128u;
    return 256u;
}

inline void make_grid2d(uint64_t rows, uint64_t quads, dim3 &grid, dim3 &block,
                        unsigned rows_per_thread = 1u) {
    const unsigned tx = tile_tx(quads);
    const unsigned ty = kBlockSize / tx;
    block = dim3(tx, ty);
    const uint64_t rdiv = uint64_t(ty) * rows_per_thread;
    grid = dim3(grid_size((quads + tx - 1) / tx), grid_size((rows + rdiv - 1) / rdiv));
}

inline unsigned norm_block_threads(uint64_t cols) {
    if (cols <= 256) return 64u;
    if (cols <= 512) return 128u;
    return 256u;
}

inline unsigned vec4_grid(uint64_t count, bool is_vec4) {
    const uint64_t work = (is_vec4 && count >= 4ULL) ? ((count + 3ULL) >> 2) : count;
    return grid_size((work + kBlockSize - 1ULL) / kBlockSize);
}

inline bool can_softmax_vec4(uint64_t cols, const float *x, const float *mask,
                             const float *os, const float *om,
                             const float *ol, const float *oe) {
    return (cols & 3ULL) == 0ULL && cols >= 4ULL && cols <= 4096ULL && aligned16(x) &&
           (!mask || aligned16(mask)) && (!os || aligned16(os)) && (!om || aligned16(om)) &&
           (!ol || aligned16(ol)) && (!oe || aligned16(oe));
}

inline int launch_reduce_col_vec4(hipStream_t stream, uint64_t outer_count, uint64_t cols,
                                  uint64_t quads, bool is_mean,
                                  const float *x, float *out) {
    unsigned tx = quads >= 4ULL ? 4u : (quads >= 2ULL ? 2u : 1u);
    while (tx < 32u && quads / tx > 32ULL) tx <<= 1;
    unsigned ty = kBlockSize / tx;
    while (ty > 1u && ty > cols) ty >>= 1;
    const dim3 block(tx, ty);
    const dim3 grid(grid_size((quads + tx - 1ULL) / tx), grid_size(outer_count));
    reduce_col_vec4_kernel<<<grid, block, 0, stream>>>(outer_count, cols, quads, is_mean, x, out);
    return hip_status(hipGetLastError());
}

inline int launch_cast(hipStream_t stream, uint32_t src_dtype, uint32_t dst_dtype,
                       uint64_t count, const void *src, void *dst) {
    if (src_dtype == dst_dtype) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(src_dtype, count, bytes)) return HE_INVALID;
        if (bytes == 0) return HE_OK;
        return hip_status(hipMemcpyAsync(dst, src, static_cast<size_t>(bytes),
                                         hipMemcpyDeviceToDevice, stream));
    }
    if (count == 0) return HE_OK;
    const unsigned blocks = grid_size((count + kBlockSize - 1) / kBlockSize);
    if (is_quant_dtype(src_dtype)) {
        dequant_block_kernel<<<blocks, kBlockSize, 0, stream>>>(
            src_dtype, dst_dtype, count, static_cast<const uint8_t *>(src), dst);
    } else if (src_dtype == HE_DTYPE_I32 && dst_dtype == HE_DTYPE_I64) {
        const unsigned b = vec4_grid(count, aligned16(src) && aligned16(dst));
        cast_fast_kernel<HE_DTYPE_I32, HE_DTYPE_I64><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_I64 && dst_dtype == HE_DTYPE_I32) {
        const unsigned b = vec4_grid(count, aligned16(src) && aligned16(dst));
        cast_fast_kernel<HE_DTYPE_I64, HE_DTYPE_I32><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_F32 && dst_dtype == HE_DTYPE_F16) {
        const unsigned b = vec4_grid(count, aligned16(src) && aligned8(dst));
        cast_fast_kernel<HE_DTYPE_F32, HE_DTYPE_F16><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_F16 && dst_dtype == HE_DTYPE_F32) {
        const unsigned b = vec4_grid(count, aligned8(src) && aligned16(dst));
        cast_fast_kernel<HE_DTYPE_F16, HE_DTYPE_F32><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_F32 && dst_dtype == HE_DTYPE_BF16) {
        const unsigned b = vec4_grid(count, aligned16(src) && aligned8(dst));
        cast_fast_kernel<HE_DTYPE_F32, HE_DTYPE_BF16><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_BF16 && dst_dtype == HE_DTYPE_F32) {
        const unsigned b = vec4_grid(count, aligned8(src) && aligned16(dst));
        cast_fast_kernel<HE_DTYPE_BF16, HE_DTYPE_F32><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_F32 && dst_dtype == HE_DTYPE_F8_E4M3) {
        const unsigned b = vec4_grid(count, aligned16(src) && aligned4(dst));
        cast_fast_kernel<HE_DTYPE_F32, HE_DTYPE_F8_E4M3><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_F8_E4M3 && dst_dtype == HE_DTYPE_F32) {
        const unsigned b = vec4_grid(count, aligned4(src) && aligned16(dst));
        cast_fast_kernel<HE_DTYPE_F8_E4M3, HE_DTYPE_F32><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_F32 && dst_dtype == HE_DTYPE_F8_E5M2) {
        const unsigned b = vec4_grid(count, aligned16(src) && aligned4(dst));
        cast_fast_kernel<HE_DTYPE_F32, HE_DTYPE_F8_E5M2><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else if (src_dtype == HE_DTYPE_F8_E5M2 && dst_dtype == HE_DTYPE_F32) {
        const unsigned b = vec4_grid(count, aligned4(src) && aligned16(dst));
        cast_fast_kernel<HE_DTYPE_F8_E5M2, HE_DTYPE_F32><<<b, kBlockSize, 0, stream>>>(count, src, dst);
    } else {
        cast_scalar_kernel<<<blocks, kBlockSize, 0, stream>>>(src_dtype, dst_dtype, count, src, dst);
    }
    return hip_status(hipGetLastError());
}

inline int launch_qmatmul(hipStream_t stream, const HemeSpec &s,
                          uint32_t a_dtype, uint32_t out_dtype, uint64_t c_count,
                          const void *A, const void *B, const void *C, void *Out) {
    const dim3 block(32u, 4u);
    const bool tile4 = (s.rows >= 4ULL);
    const dim3 grid(grid_size((s.cols + 3ULL) / 4ULL),
                    tile4 ? grid_size((s.rows + 3ULL) / 4ULL) : grid_size(s.rows));
    auto dispatch = [&](auto mt_tag) -> int {
        constexpr uint32_t Mt = decltype(mt_tag)::value;
        if (s.flags == HE_QUANT_Q4_0) {
            qmatmul_block_kernel<HE_QUANT_Q4_0, Mt><<<grid, block, 0, stream>>>(
                s.rows, s.cols, s.inner, a_dtype, out_dtype,
                A, static_cast<const uint8_t *>(B), Out);
        } else if (s.flags == HE_QUANT_W4A16_NF4) {
            qmatmul_block_kernel<HE_QUANT_W4A16_NF4, Mt><<<grid, block, 0, stream>>>(
                s.rows, s.cols, s.inner, a_dtype, out_dtype,
                A, static_cast<const uint8_t *>(B), Out);
        } else if (s.flags == HE_QUANT_Q8_0) {
            qmatmul_block_kernel<HE_QUANT_Q8_0, Mt><<<grid, block, 0, stream>>>(
                s.rows, s.cols, s.inner, a_dtype, out_dtype,
                A, static_cast<const uint8_t *>(B), Out);
        } else if (s.flags == HE_QUANT_W4A16_INT4) {
            const uint64_t gs = s.left[0] ? s.left[0] : s.inner;
            qmatmul_w4a16_int4_kernel<Mt><<<grid, block, 0, stream>>>(
                s.rows, s.cols, s.inner, gs, a_dtype, out_dtype,
                A, static_cast<const uint8_t *>(B), static_cast<const float *>(C), Out);
        } else if (s.flags == HE_QUANT_W8A8) {
            const bool per_channel = (c_count == s.rows + s.cols);
            qmatmul_w8a8_kernel<Mt><<<grid, block, 0, stream>>>(
                s.rows, s.cols, s.inner, out_dtype, per_channel,
                static_cast<const int8_t *>(A), static_cast<const int8_t *>(B),
                static_cast<const float *>(C), Out);
        } else {
            return HE_INVALID;
        }
        return hip_status(hipGetLastError());
    };
    return tile4 ? dispatch(std::integral_constant<uint32_t, 4u>{})
                 : dispatch(std::integral_constant<uint32_t, 1u>{});
}

inline int launch_conv3d(hipStream_t stream, const Conv3dParams &p,
                         const void *x, const void *weight, const void *bias, void *out) {
    const uint64_t M = uint64_t(p.N) * p.out_D * p.out_H * p.out_W;
    const uint32_t c_out_g = p.C_out / p.groups;
    const dim3 block(16u, 16u);
    const dim3 grid(grid_size((c_out_g + 63u) / 64u), grid_size((M + 31ULL) / 32ULL),
                    grid_size(p.groups));
    conv3d_kernel<<<grid, block, 0, stream>>>(p, x, weight, bias, out);
    return hip_status(hipGetLastError());
}

inline int launch_grouped_gemm(hipStream_t stream, uint32_t E, uint64_t total_tokens,
                               uint64_t N, uint64_t K, bool trans_b,
                               uint32_t x_dtype, uint32_t w_dtype,
                               uint32_t off_dtype, uint32_t out_dtype,
                               const void *X, const void *W, const void *offsets, void *Out) {
    const dim3 block(16u, 16u);
    const uint64_t m_tiles = (total_tokens + 31ULL) / 32ULL;
    const unsigned gm = static_cast<unsigned>(m_tiles < 256ULL ? (m_tiles ? m_tiles : 1ULL) : 256ULL);
    const dim3 grid(grid_size((N + 63ULL) / 64ULL), gm, grid_size(E));
    grouped_gemm_kernel<<<grid, block, 0, stream>>>(
        E, total_tokens, N, K, trans_b, x_dtype, w_dtype, off_dtype, out_dtype,
        X, W, offsets, Out);
    return hip_status(hipGetLastError());
}

inline int launch_paged_attn(hipStream_t stream, const PagedAttnParams &p,
                             const void *Q, const void *KV_pool, const void *meta, void *O) {
    const dim3 block(32u, 8u);
    const dim3 grid(grid_size(p.Hq), grid_size(p.num_seqs));
    paged_attn_kernel<<<grid, block, 0, stream>>>(p, Q, KV_pool, meta, O);
    return hip_status(hipGetLastError());
}

inline int launch_implicit_gemm_conv2d(
    hipStream_t stream,
    uint64_t B, uint64_t H, uint64_t W, uint64_t C_in,
    uint64_t out_h, uint64_t out_w, uint64_t C_out,
    uint64_t kh, uint64_t kw,
    uint64_t stride_h, uint64_t stride_w,
    uint64_t pad_h, uint64_t pad_w,
    uint64_t dil_h, uint64_t dil_w,
    const float *x, const float *weight, const float *bias, float *out) {
    const uint64_t M = B * out_h * out_w;
    const dim3 block(16u, 16u);
    const dim3 grid(grid_size((C_out + 63ULL) / 64ULL), grid_size((M + 63ULL) / 64ULL));
    implicit_gemm_conv2d_kernel<<<grid, block, 0, stream>>>(
        B, H, W, C_in, out_h, out_w, C_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
        x, weight, bias, out);
    return hip_status(hipGetLastError());
}

inline int launch_flash_attn_fwd_typed(
    hipStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool interleaved, uint32_t q_dtype, uint32_t mask_dtype,
    const void *Q, const void *K, const void *V,
    const float *scale_ptr, const void *mask, uint32_t mask_rows,
    void *O, float *M_L = nullptr, int32_t window_size = 0, bool causal = false) {
    const dim3 block(64u);
    const dim3 grid(grid_size((Tq + 15u) / 16u), grid_size(Hq), grid_size(B));
    auto run = [&](auto dh_tag) {
        constexpr unsigned D = decltype(dh_tag)::value;
        if (interleaved) {
            flash_attn_fwd_mcore_kernel<D, true><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, q_dtype, mask_dtype, Q, K, V, scale_ptr, mask, mask_rows,
                O, M_L, window_size, causal);
        } else {
            flash_attn_fwd_mcore_kernel<D, false><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, q_dtype, mask_dtype, Q, K, V, scale_ptr, mask, mask_rows,
                O, M_L, window_size, causal);
        }
    };
    if (Dh == 32u) run(std::integral_constant<unsigned, 32u>{});
    else if (Dh == 64u) run(std::integral_constant<unsigned, 64u>{});
    else if (Dh == 128u) run(std::integral_constant<unsigned, 128u>{});
    else if (Dh == 256u) run(std::integral_constant<unsigned, 256u>{});
    else return HE_INVALID;
    return hip_status(hipGetLastError());
}

// Checks the operands of an attention step with a mask. Returns the words of the check, or nullptr to skip no keys.
inline const uint32_t *launch_attn_check(
    hipStream_t stream, const float *mask, uint32_t Tk, const float *Q, uint64_t q_count,
    const float *K, const float *V, uint64_t kv_count, const float *scale_ptr, double *scratch) {
    if (!mask || Tk < kAttnSkipMinKeys) return nullptr;
    auto *check = reinterpret_cast<uint32_t *>(scratch);
    attn_check_kernel<<<kAttnChecks, 256, 0, stream>>>(Q, K, V, q_count, kv_count, scale_ptr, check);
    return check;
}

inline int launch_flash_attn_fwd(
    hipStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool interleaved, const float *Q, const float *K, const float *V,
    const float *scale_ptr, const float *mask, uint32_t mask_rows, double *scratch,
    float *O, float *M_L = nullptr, int32_t window_size = 0, bool causal = false) {
    const uint32_t *check = launch_attn_check(stream, mask, Tk, Q, uint64_t(B) * Hq * Tq * Dh,
                                              K, V, uint64_t(B) * Hkv * Tk * Dh, scale_ptr, scratch);
    const dim3 block(32u, 4u);
    const uint32_t br = (Dh == 256u) ? 4u : ((Dh == 128u) ? 8u : 16u);
    const dim3 grid(grid_size((Tq + br - 1u) / br), grid_size(Hq), grid_size(B));
    auto run = [&](auto dh_tag) {
        constexpr unsigned D = decltype(dh_tag)::value;
        if (interleaved) {
            flash_attn_fwd_kernel<D, true><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, check, O, M_L, window_size, causal);
        } else {
            flash_attn_fwd_kernel<D, false><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, check, O, M_L, window_size, causal);
        }
    };
    if (Dh == 32u) run(std::integral_constant<unsigned, 32u>{});
    else if (Dh == 64u) run(std::integral_constant<unsigned, 64u>{});
    else if (Dh == 128u) run(std::integral_constant<unsigned, 128u>{});
    else if (Dh == 256u) run(std::integral_constant<unsigned, 256u>{});
    else return HE_INVALID;
    return hip_status(hipGetLastError());
}

inline int launch_flash_attn_bwd_typed(
    hipStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool interleaved, uint32_t q_dtype, uint32_t mask_dtype,
    const void *Q, const void *K, const void *V, const void *O, const void *dO,
    const float *scale_ptr, const void *mask, uint32_t mask_rows,
    const float *M_L, float *D_scratch,
    void *dQ, void *dK, void *dV) {
    const dim3 block(64u);
    const dim3 grid_dq(grid_size((Tq + 15u) / 16u), grid_size(Hq), grid_size(B));
    const dim3 grid_dkv(grid_size((Tk + 15u) / 16u), grid_size(Hkv), grid_size(B));
    auto run_pair = [&](auto dh_tag) {
        constexpr unsigned D = decltype(dh_tag)::value;
        if (interleaved) {
            flash_attn_bwd_dq_mcore_kernel<D, true><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, q_dtype, mask_dtype, Q, K, V, O, dO,
                scale_ptr, mask, mask_rows, M_L, dQ, D_scratch);
            flash_attn_bwd_dkv_mcore_kernel<D, true><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, q_dtype, mask_dtype, Q, K, V, dO, M_L, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        } else {
            flash_attn_bwd_dq_mcore_kernel<D, false><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, q_dtype, mask_dtype, Q, K, V, O, dO,
                scale_ptr, mask, mask_rows, M_L, dQ, D_scratch);
            flash_attn_bwd_dkv_mcore_kernel<D, false><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, q_dtype, mask_dtype, Q, K, V, dO, M_L, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        }
    };
    if (Dh == 32u) run_pair(std::integral_constant<unsigned, 32u>{});
    else if (Dh == 64u) run_pair(std::integral_constant<unsigned, 64u>{});
    else if (Dh == 128u) run_pair(std::integral_constant<unsigned, 128u>{});
    else if (Dh == 256u) run_pair(std::integral_constant<unsigned, 256u>{});
    else return HE_INVALID;
    return hip_status(hipGetLastError());
}

inline int launch_flash_attn_bwd(
    hipStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool interleaved,
    const float *Q, const float *K, const float *V, const float *O, const float *dO,
    const float *scale_ptr, const float *mask, uint32_t mask_rows, double *scratch,
    const float *M_L, float *D_scratch,
    float *dQ, float *dK, float *dV) {
    // dQ is NaN for a hidden key that is infinite, even if its score is -inf, or whose dO * V is.
    const uint32_t *check = launch_attn_check(stream, mask, Tk, dO, uint64_t(B) * Hq * Tq * Dh,
                                              K, V, uint64_t(B) * Hkv * Tk * Dh, scale_ptr, scratch);
    const dim3 block(32u, 4u);
    const uint32_t br = (Dh == 256u) ? 4u : ((Dh == 128u) ? 8u : 16u);
    const uint32_t bc = br;
    const dim3 grid_dq(grid_size((Tq + br - 1u) / br), grid_size(Hq), grid_size(B));
    const dim3 grid_dkv(grid_size((Tk + bc - 1u) / bc), grid_size(Hkv), grid_size(B));
    auto run_pair = [&](auto dh_tag) {
        constexpr unsigned D = decltype(dh_tag)::value;
        if (interleaved) {
            flash_attn_bwd_dq_kernel<D, true><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                check, M_L, dQ, D_scratch);
            flash_attn_bwd_dkv_kernel<D, true><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, M_L, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        } else {
            flash_attn_bwd_dq_kernel<D, false><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                check, M_L, dQ, D_scratch);
            flash_attn_bwd_dkv_kernel<D, false><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, M_L, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        }
    };
    if (Dh == 32u) run_pair(std::integral_constant<unsigned, 32u>{});
    else if (Dh == 64u) run_pair(std::integral_constant<unsigned, 64u>{});
    else if (Dh == 128u) run_pair(std::integral_constant<unsigned, 128u>{});
    else if (Dh == 256u) run_pair(std::integral_constant<unsigned, 256u>{});
    else return HE_INVALID;
    return hip_status(hipGetLastError());
}

inline int launch_layernorm_full_vec4(
    hipStream_t stream, uint64_t rows, uint64_t cols,
    const float *x, const float *residual_b, const float *eps,
    const float *gamma, const float *beta,
    float *sum_out,
    float *mean_out, float *centered_out, float *sq_out,
    float *var_out, float *stab_out, float *dev_out,
    float *norm_out, float *scaled_out, float *out) {
    const uint64_t quads = cols >> 2;
    const unsigned threads = norm_block_threads(cols);
    const unsigned grid = grid_size(rows);
    const bool has_res = (residual_b != nullptr);
    auto run = [&](auto q_tag) {
        constexpr unsigned Q = decltype(q_tag)::value;
        if (has_res) {
            layernorm_full_vec4_kernel<Q, true><<<grid, threads, 0, stream>>>(
                rows, quads, x, residual_b, eps, gamma, beta, sum_out,
                mean_out, centered_out, sq_out, var_out, stab_out, dev_out,
                norm_out, scaled_out, out);
        } else {
            layernorm_full_vec4_kernel<Q, false><<<grid, threads, 0, stream>>>(
                rows, quads, x, nullptr, eps, gamma, beta, nullptr,
                mean_out, centered_out, sq_out, var_out, stab_out, dev_out,
                norm_out, scaled_out, out);
        }
    };
    if (cols <= 1024ULL) run(std::integral_constant<unsigned, 1u>{});
    else if (cols <= 2048ULL) run(std::integral_constant<unsigned, 2u>{});
    else run(std::integral_constant<unsigned, 4u>{});
    return hip_status(hipGetLastError());
}

inline int launch_layernorm_bwd_dx_vec4(
    hipStream_t stream, uint64_t rows, uint64_t cols, const float *dy,
    const float *norm, const float *dev, const float *gamma, float *dx,
    const float *scale1_ptr = nullptr, const float *scale2_ptr = nullptr) {
    const uint64_t quads = cols >> 2;
    const unsigned threads = norm_block_threads(cols);
    const unsigned grid = grid_size(rows);
    if (cols <= 1024ULL) {
        layernorm_bwd_dx_vec4_kernel<1u><<<grid, threads, 0, stream>>>(
            rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
    } else if (cols <= 2048ULL) {
        layernorm_bwd_dx_vec4_kernel<2u><<<grid, threads, 0, stream>>>(
            rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
    } else {
        layernorm_bwd_dx_vec4_kernel<4u><<<grid, threads, 0, stream>>>(
            rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
    }
    return hip_status(hipGetLastError());
}

inline int launch_layernorm_bwd_dgb_vec4(
    hipStream_t stream, uint64_t rows, uint64_t quads,
    const float *dy, const float *norm, float *dgamma, float *dbeta) {
    unsigned tx = quads >= 4ULL ? 4u : 1u;
    while (tx < 32u && quads / tx > 32ULL) tx <<= 1;
    unsigned ty = kBlockSize / tx;
    while (ty > 1u && ty > rows) ty >>= 1;
    const dim3 block(tx, ty);
    const unsigned grid = grid_size((quads + tx - 1) / tx);
    layernorm_bwd_dgb_kernel<<<grid, block, 0, stream>>>(rows, quads, dy, norm, dgamma, dbeta);
    return hip_status(hipGetLastError());
}

inline int launch_rmsnorm_full_vec4(
    hipStream_t stream, uint64_t rows, uint64_t cols,
    const float *x, const float *residual_b, const float *eps,
    const float *scale,
    float *sum_out,
    float *sq_out, float *mean_sq_out, float *stab_out,
    float *inv_rms_out, float *norm_out, float *out) {
    const uint64_t quads = cols >> 2;
    const unsigned threads = norm_block_threads(cols);
    const unsigned grid = grid_size(rows);
    const bool has_res = (residual_b != nullptr);
    auto run = [&](auto q_tag) {
        constexpr unsigned Q = decltype(q_tag)::value;
        if (has_res) {
            rmsnorm_full_vec4_kernel<Q, true><<<grid, threads, 0, stream>>>(
                rows, quads, x, residual_b, eps, scale, sum_out,
                sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
        } else {
            rmsnorm_full_vec4_kernel<Q, false><<<grid, threads, 0, stream>>>(
                rows, quads, x, nullptr, eps, scale, nullptr,
                sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
        }
    };
    if (cols <= 1024ULL) run(std::integral_constant<unsigned, 1u>{});
    else if (cols <= 2048ULL) run(std::integral_constant<unsigned, 2u>{});
    else run(std::integral_constant<unsigned, 4u>{});
    return hip_status(hipGetLastError());
}

inline int launch_rmsnorm_bwd_dx_vec4(
    hipStream_t stream, uint64_t rows, uint64_t cols, const float *dy,
    const float *norm, const float *inv_rms, const float *scale, float *dx,
    const float *coeff1_ptr = nullptr, const float *coeff2_ptr = nullptr) {
    const uint64_t quads = cols >> 2;
    const unsigned threads = norm_block_threads(cols);
    const unsigned grid = grid_size(rows);
    if (cols <= 1024ULL) {
        rmsnorm_bwd_dx_vec4_kernel<1u><<<grid, threads, 0, stream>>>(
            rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
    } else if (cols <= 2048ULL) {
        rmsnorm_bwd_dx_vec4_kernel<2u><<<grid, threads, 0, stream>>>(
            rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
    } else {
        rmsnorm_bwd_dx_vec4_kernel<4u><<<grid, threads, 0, stream>>>(
            rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
    }
    return hip_status(hipGetLastError());
}

inline int launch_softmax_vec4(
    hipStream_t stream, uint64_t rows, uint64_t cols,
    const float *x, const float *scale_ptr,
    const float *mask, uint64_t mask_rows,
    float *scaled_out, float *masked_out,
    float *log_out, float *exp_out) {
    const uint64_t quads = cols >> 2;
    const unsigned threads = norm_block_threads(cols);
    const unsigned grid = grid_size(rows);
    const bool has_sm = (scale_ptr != nullptr || mask != nullptr);
    auto run = [&](auto q_tag) {
        constexpr unsigned Q = decltype(q_tag)::value;
        if (has_sm) {
            softmax_vec4_kernel<Q, true><<<grid, threads, 0, stream>>>(
                rows, quads, x, scale_ptr, mask, mask_rows,
                scaled_out, masked_out, log_out, exp_out);
        } else {
            softmax_vec4_kernel<Q, false><<<grid, threads, 0, stream>>>(
                rows, quads, x, nullptr, nullptr, 1ULL,
                nullptr, nullptr, log_out, exp_out);
        }
    };
    if (cols <= 1024ULL) run(std::integral_constant<unsigned, 1u>{});
    else if (cols <= 2048ULL) run(std::integral_constant<unsigned, 2u>{});
    else run(std::integral_constant<unsigned, 4u>{});
    return hip_status(hipGetLastError());
}

inline int launch_log_softmax_reg(hipStream_t stream, const HemeSpec &s, uint64_t rows,
                                  unsigned threads, const float *x,
                                  float *log_out, float *exp_out) {
    if (s.cols <= 4ULL * threads) {
        log_softmax_reg_kernel<4u><<<grid_size(rows), threads, 0, stream>>>(s, x, log_out, exp_out);
    } else {
        log_softmax_reg_kernel<8u><<<grid_size(rows), threads, 0, stream>>>(s, x, log_out, exp_out);
    }
    return hip_status(hipGetLastError());
}

inline int launch_softmax_bwd_vec4(hipStream_t stream, uint64_t rows, uint64_t cols,
                                   const float *dp, const float *probs,
                                   const float *scale_ptr, float *out) {
    const uint64_t quads = cols >> 2;
    const unsigned threads = norm_block_threads(cols);
    const unsigned grid = grid_size(rows);
    if (cols <= 1024ULL) {
        softmax_bwd_vec4_kernel<1u><<<grid, threads, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    } else if (cols <= 2048ULL) {
        softmax_bwd_vec4_kernel<2u><<<grid, threads, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    } else {
        softmax_bwd_vec4_kernel<4u><<<grid, threads, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    }
    return hip_status(hipGetLastError());
}

inline int launch_bias_act_vec4(hipStream_t stream, uint64_t act_op,
                                uint64_t rows, uint64_t quads,
                                const float *x, const float *bias,
                                float *bias_out, float *out) {
    dim3 grid, block;
    if (rows == 1ULL) {
        block = dim3(kBlockSize, 1u);
        grid = dim3(grid_size((quads + kBlockSize - 1ULL) / kBlockSize), 1u);
    } else {
        make_grid2d(rows, quads, grid, block, 4u);
    }
    if (act_op == HE_RELU) {
        bias_act_vec4_kernel<HE_RELU><<<grid, block, 0, stream>>>(rows, quads, x, bias, bias_out, out);
    } else if (act_op == HE_GELU) {
        bias_act_vec4_kernel<HE_GELU><<<grid, block, 0, stream>>>(rows, quads, x, bias, bias_out, out);
    } else if (act_op == HE_SILU) {
        bias_act_vec4_kernel<HE_SILU><<<grid, block, 0, stream>>>(rows, quads, x, bias, bias_out, out);
    } else if (act_op == HE_TANH) {
        bias_act_vec4_kernel<HE_TANH><<<grid, block, 0, stream>>>(rows, quads, x, bias, bias_out, out);
    } else if (act_op == HE_SIGMOID) {
        bias_act_vec4_kernel<HE_SIGMOID><<<grid, block, 0, stream>>>(rows, quads, x, bias, bias_out, out);
    } else {
        return HE_INVALID;
    }
    return hip_status(hipGetLastError());
}

} // namespace rocm_dev

namespace rocm_detail {

// --- ROCm-specific vectorized fusion predicates (general predicates come from `../common/patterns.hpp`) ---

inline bool is_row_bcast_vec4(const HemeSpec &s, uint64_t op,
                              const float *a, const float *b, const float *out) {
    return s.op == op && s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
           s.right[0] == 0 && s.right[1] == 1 && (s.dims[1] & 3ULL) == 0ULL &&
           rocm_dev::aligned16(a) && rocm_dev::aligned16(b) && rocm_dev::aligned16(out);
}

inline bool is_col_bcast_vec4(const HemeSpec &s, uint64_t op,
                              const float *a, const float *out) {
    return s.op == op && s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
           s.right[0] == 1 && s.right[1] == 0 && (s.dims[1] & 3ULL) == 0ULL &&
           rocm_dev::aligned16(a) && rocm_dev::aligned16(out);
}

// --- Bounded LRU HIP Graph Capture & Replay Cache ---

class HipGraphCache {
    static constexpr size_t kMaxEntries = 16;

    enum State : uint8_t {
        Empty = 0,
        Warmed = 1,
        Captured = 2,
        Disabled = 3
    };

    struct Entry {
        ReplayKey key{};
        hipGraphExec_t exec = nullptr;
        uint64_t last_used = 0;
        uint8_t state = Empty;
    };

    Entry entries[kMaxEntries]{};
    size_t count = 0;
    uint64_t clock = 0;

    Entry *allocate_slot(ReplayKey key) {
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].key == key) {
                entries[i].last_used = ++clock;
                return &entries[i];
            }
        }
        if (count < kMaxEntries) {
            Entry &e = entries[count++];
            e = Entry{key, nullptr, ++clock, Warmed};
            return &e;
        }
        size_t victim = 0;
        for (size_t i = 1; i < count; ++i) {
            if (entries[i].last_used < entries[victim].last_used) victim = i;
        }
        if (entries[victim].exec) {
            (void)hipGraphExecDestroy(entries[victim].exec);
            entries[victim].exec = nullptr;
        }
        entries[victim] = Entry{key, nullptr, ++clock, Warmed};
        return &entries[victim];
    }

public:
    std::mutex capture_mu; // other threads hold it to use the stream: in a capture their calls would fail or be recorded

    void destroy() {
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].exec) {
                (void)hipGraphExecDestroy(entries[i].exec);
                entries[i].exec = nullptr;
            }
            entries[i].state = Empty;
            entries[i].last_used = 0;
        }
        count = 0;
        clock = 0;
    }

    template <class Fn>
    int replay(hipStream_t stream, ReplayKey key, Fn &&fn) {
        Entry *entry = nullptr;
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].key == key) {
                entry = &entries[i];
                entry->last_used = ++clock;
                break;
            }
        }
        if (!entry) {
            HE_TRY(fn());
            (void)allocate_slot(key);
            return HE_OK;
        }
        if (entry->state == Captured) {
            return rocm_dev::hip_status(hipGraphLaunch(entry->exec, stream));
        }
        if (entry->state == Disabled) {
            return fn();
        }
        std::unique_lock<std::mutex> lk(capture_mu);
        if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            (void)hipGetLastError();
            entry->state = Disabled;
            return fn();
        }
        const int rc = fn();
        hipGraph_t graph = nullptr;
        const hipError_t end_err = hipStreamEndCapture(stream, &graph);
        lk.unlock();
        if (rc != HE_OK || end_err != hipSuccess || !graph) {
            if (graph) (void)hipGraphDestroy(graph);
            (void)hipGetLastError();
            entry->state = Disabled;
            return fn();
        }
        hipGraphExec_t exec = nullptr;
        const hipError_t inst_err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        (void)hipGraphDestroy(graph);
        if (inst_err != hipSuccess || !exec) {
            (void)hipGetLastError();
            entry->state = Disabled;
            return fn();
        }
        entry->exec = exec;
        entry->state = Captured;
        entry->last_used = ++clock;
        return rocm_dev::hip_status(hipGraphLaunch(entry->exec, stream));
    }
};

// --- Schedule Analysis, Dead-Slot Elision & Fusion Matchers ---

struct FlashAttnMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, scale_slot = 0, mask_slot = 0, out_slot = 0;
    uint64_t lse_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    bool interleaved = false;
    bool save_lse = false;
    std::vector<uint64_t> elided;
};

struct FlashAttnBwdMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, o_slot = 0, do_slot = 0;
    uint64_t scale_slot = 0, mask_slot = 0, lse_slot = 0, d_scratch_slot = 0;
    uint64_t dq_slot = 0, dk_slot = 0, dv_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    std::vector<uint64_t> elided;
};

struct SwiGluMatch {
    uint64_t gate_src = 0;
    uint64_t up_src = 0;
    uint64_t silu_slot = 0;
};

struct RocmScheduleState {
    const Slot *slots;
    uint64_t count;
    bool training;
    bool elide_dead;
    bool pool_active;
    uint64_t objective;
    hipStream_t stream;
    int32_t *invalid;
    double *reduce_scratch;
    int error = HE_OK;

    static bool ranges_overlap(const Slot &a, const Slot &b) {
        const auto a_lo = reinterpret_cast<uintptr_t>(a.raw());
        const auto b_lo = reinterpret_cast<uintptr_t>(b.raw());
        const uint64_t a_sz = a.byte_size ? a.byte_size : a.spec.count * sizeof(float);
        const uint64_t b_sz = b.byte_size ? b.byte_size : b.spec.count * sizeof(float);
        if (a_sz == 0 || b_sz == 0) return false;
        return a_lo < b_lo + b_sz && b_lo < a_lo + a_sz;
    }

    bool pool_slots_safe(const std::vector<uint64_t> &reads,
                         const std::vector<uint64_t> &writes) const {
        if (!pool_active) return true;
        for (size_t wi = 0; wi < writes.size(); ++wi) {
            const uint64_t w = writes[wi];
            if (w >= count) continue;
            for (uint64_t r : reads) {
                if (r < count && r != w && ranges_overlap(slots[w], slots[r])) return false;
            }
            for (size_t wj = wi + 1; wj < writes.size(); ++wj) {
                const uint64_t w2 = writes[wj];
                if (w2 < count && w2 != w && ranges_overlap(slots[w], slots[w2])) return false;
            }
        }
        return true;
    }

    std::vector<uint64_t> eff_a;
    std::vector<uint64_t> eff_b;
    std::vector<uint64_t> eff_c;
    std::vector<uint64_t> last_user;
    std::vector<uint32_t> use_count;
    std::vector<uint8_t> f32_op; // the op reads and writes only F32
    std::vector<uint8_t> is_update_src;
    std::vector<uint8_t> checked;
    std::vector<uint8_t> elide_transpose;
    std::vector<uint8_t> elide_op;
    std::vector<uint8_t> elided_slots;
    std::vector<int> flash_match_idx;
    std::vector<FlashAttnMatch> flash_matches;
    std::vector<int> flash_bwd_match_idx;
    std::vector<FlashAttnBwdMatch> flash_bwd_matches;
    std::vector<int> swiglu_match_idx;
    std::vector<SwiGluMatch> swiglu_matches;

    static bool has_a(const HemeSpec &sp) { return has_a_operand(sp); }
    static bool has_b(const HemeSpec &sp) { return has_b_operand(sp); }
    static bool has_c(const HemeSpec &sp) { return has_c_operand(sp); }

    RocmScheduleState(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                      const Update *updates, size_t changes, uint64_t objective,
                      hipStream_t stream, int32_t *invalid, double *reduce_scratch,
                      bool full_fusion = true, bool pool_active_ = false)
        : slots(slots), count(count), training(training), elide_dead(elide_dead),
          pool_active(pool_active_), objective(objective), stream(stream), invalid(invalid),
          reduce_scratch(reduce_scratch) {
        eff_a.resize(count, 0);
        eff_b.resize(count, 0);
        eff_c.resize(count, 0);
        elide_transpose.assign(count, 0);
        elide_op.assign(count, 0);
        elided_slots.assign(count, 0);
        flash_match_idx.assign(count, -1);
        flash_bwd_match_idx.assign(count, -1);
        swiglu_match_idx.assign(count, -1);
        f32_op.assign(count, 0);
        for (uint64_t j = 0; j < count; ++j) {
            eff_a[j] = slots[j].spec.a;
            eff_b[j] = slots[j].spec.b;
            eff_c[j] = slots[j].spec.c;
        }
        is_update_src.assign(count, 0);
        checked.assign(count, 0);
        if (training) {
            for (size_t u = 0; u < changes; ++u) is_update_src[updates[u].source] = 1;
        }
        if (!elide_dead || !full_fusion) return;

        std::vector<uint32_t> raw_uses(count, 0);
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF) continue;
            if (has_a(sp)) ++raw_uses[sp.a];
            if (has_b(sp)) ++raw_uses[sp.b];
            if (has_c(sp)) ++raw_uses[sp.c];
        }
        auto can_elide_slot = [&](uint64_t j) -> bool {
            if (training) return j != objective && !is_update_src[j];
            return raw_uses[j] > 0 && j + 1 < count;
        };
        auto same_dtype = [&](uint64_t x, uint64_t y) { return slots[x].dtype == slots[y].dtype; };

        // The pre-passes read some slots later than the graph does. Not with the pool, which may have
        // given their memory away by then.
        // Pre-pass 1: forward positive(pre_relu), CSE duplicate exp(log_softmax), cancel double transposes.
        if (!pool_active) {
            std::vector<uint64_t> relu_of(count, count);
            std::vector<uint64_t> exp_of(count, count);
            std::vector<uint64_t> alias_of(count, count);
            for (uint64_t j = 0; j < count; ++j) {
                const auto &sp = slots[j].spec;
                if (sp.op == HE_LEAF) continue;
                if (has_a(sp) && alias_of[eff_a[j]] < j) eff_a[j] = alias_of[eff_a[j]];
                if (has_b(sp) && alias_of[eff_b[j]] < j) eff_b[j] = alias_of[eff_b[j]];
                if (has_c(sp) && alias_of[eff_c[j]] < j) eff_c[j] = alias_of[eff_c[j]];
                if (sp.op == HE_RELU && sp.rank == 0 && same_dtype(j, eff_a[j])) {
                    relu_of[eff_a[j]] = j;
                } else if (sp.op == HE_POSITIVE && sp.rank == 0 && relu_of[eff_a[j]] < j) {
                    eff_a[j] = relu_of[eff_a[j]];
                } else if (sp.op == HE_EXP && sp.rank == 0) {
                    if (exp_of[eff_a[j]] < j && same_dtype(j, exp_of[eff_a[j]]) && can_elide_slot(j)) {
                        alias_of[j] = exp_of[eff_a[j]];
                        elide_op[j] = 1;
                        elided_slots[j] = 1;
                    } else {
                        exp_of[eff_a[j]] = j;
                    }
                } else if (can_elide_slot(j)) {
                    uint64_t tb2 = 0, tr2 = 0, tc2 = 0;
                    if (match_transpose_spec(sp, tb2, tr2, tc2)) {
                        const uint64_t src1 = eff_a[j];
                        uint64_t tb1 = 0, tr1 = 0, tc1 = 0;
                        if (match_transpose_spec(slots[src1].spec, tb1, tr1, tc1) &&
                            tb1 == tb2 && tr1 == tc2 && tc1 == tr2 &&
                            same_dtype(j, src1) && same_dtype(j, eff_a[src1])) {
                            alias_of[j] = eff_a[src1];
                            elide_op[j] = 1;
                            elided_slots[j] = 1;
                        }
                    }
                }
            }
        }

        last_user.assign(count, 0);
        use_count.assign(count, 0);
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF || elide_op[j]) continue;
            f32_op[j] = slots[j].dtype == HE_DTYPE_F32;
            if (has_a(sp)) {
                const uint64_t a = eff_a[j];
                if (j > last_user[a]) last_user[a] = j;
                ++use_count[a];
                f32_op[j] &= slots[a].dtype == HE_DTYPE_F32;
            }
            if (has_b(sp)) {
                const uint64_t b = eff_b[j];
                if (j > last_user[b]) last_user[b] = j;
                ++use_count[b];
                f32_op[j] &= slots[b].dtype == HE_DTYPE_F32;
            }
            if (has_c(sp)) {
                const uint64_t c = eff_c[j];
                if (j > last_user[c]) last_user[c] = j;
                ++use_count[c];
                f32_op[j] &= slots[c].dtype == HE_DTYPE_F32;
            }
        }

        if (pool_active) return;

        // Pre-pass 2: elide 2D / batched-2D transposes consumed exclusively by compatible matmuls.
        for (uint64_t t = 0; t < count; ++t) {
            if (!can_elide_slot(t) || use_count[t] == 0 || elide_op[t]) continue;
            uint64_t tb = 0, tr = 0, tc = 0;
            if (!match_transpose_spec(slots[t].spec, tb, tr, tc)) continue;
            if (slots[t].spec.count != tb * tr * tc || !same_dtype(t, eff_a[t])) continue;

            bool ok = true;
            for (uint64_t j = t + 1; j <= last_user[t] && ok; ++j) {
                const auto &sp = slots[j].spec;
                if (sp.op == HE_LEAF || elide_op[j]) continue;
                const bool uses_a = has_a(sp) && (eff_a[j] == t);
                const bool uses_b = has_b(sp) && (eff_b[j] == t);
                const bool uses_c = has_c(sp) && (eff_c[j] == t);
                if (!uses_a && !uses_b && !uses_c) continue;
                if (sp.op != HE_MATMUL) {
                    ok = false;
                    break;
                }
                const uint64_t dst_size = sp.rows * sp.cols;
                const uint64_t mm_batches = sp.count / dst_size;
                const auto layout = mm_batches == 1 ? BatchLayout::Paired
                                                    : batch_layout(sp);
                if (uses_a) {
                    const bool shape_ok = (tr == sp.rows && tc == sp.inner);
                    const bool batch_ok = (tb == 1 && mm_batches == 1) ||
                                          (tb == mm_batches && layout == BatchLayout::Paired);
                    if (!shape_ok || !batch_ok) ok = false;
                }
                if (uses_b) {
                    const bool shape_ok = (tr == sp.inner && tc == sp.cols);
                    const bool batch_ok =
                        (tb == 1 && (mm_batches == 1 || layout == BatchLayout::SharedRight)) ||
                        (tb == mm_batches && layout == BatchLayout::Paired);
                    if (!shape_ok || !batch_ok) ok = false;
                }
            }
            if (ok) {
                elide_transpose[t] = 1;
                elided_slots[t] = 1;
                const uint64_t src = eff_a[t];
                if (last_user[t] > last_user[src]) last_user[src] = last_user[t];
                use_count[src] += use_count[t];
            }
        }

        // Pre-pass 3: detect FlashAttention forward (with GQA & permute_0213 elision) and
        // joint FlashAttention forward+backward training blocks.
        for (uint64_t i = 0; i < count; ++i) {
            if (elide_op[i] || elide_transpose[i]) continue;
            const auto &s_sc = slots[i].spec;
            if (s_sc.op != HE_MATMUL) continue;
            const uint64_t Dh = s_sc.inner;
            if (Dh != 32 && Dh != 64 && Dh != 128 && Dh != 256) continue;
            const uint64_t Tq = s_sc.rows, Tk = s_sc.cols;
            if (Tk < 64) continue;
            const uint64_t batches = s_sc.count / (Tq * Tk);
            if (batches == 0 || (batches > 1 && batch_layout(s_sc) != BatchLayout::Paired))
                continue;
            const uint64_t raw_a = eff_a[i], raw_b = eff_b[i];
            if (elide_transpose[raw_a] || !elide_transpose[raw_b]) continue;
            const uint64_t q_slot = raw_a;
            const uint64_t k_slot = eff_a[raw_b];

            const uint64_t n_sc = next_op(i + 1, false);
            if (n_sc >= count) continue;
            const auto &sp_sc = slots[n_sc].spec;
            if (sp_sc.op != HE_MUL || sp_sc.rank != 1 || sp_sc.left[0] != 1 ||
                sp_sc.right[0] != 0 || eff_a[n_sc] != i || sp_sc.count != s_sc.count) {
                continue;
            }
            const uint64_t scale_slot = eff_b[n_sc];
            if (!is_external(scale_slot, i) || scale_slot == raw_b) continue;

            uint64_t cur = next_op(n_sc + 1, false);
            if (cur >= count) continue;
            bool has_mask = false;
            uint64_t mask_slot = 0, masked_slot = 0, mask_rows = 1;
            uint64_t ls_slot = cur;
            if (slots[cur].spec.op == HE_ADD && eff_a[cur] == n_sc &&
                slots[cur].spec.count == s_sc.count) {
                const auto &sm = slots[cur].spec;
                const uint64_t cur_b = eff_b[cur];
                if (sm.rank == 2 && sm.left[0] == sm.dims[1] && sm.left[1] == 1 &&
                    sm.right[0] == 0 && sm.right[1] == 1 && sm.dims[1] % Tk == 0) {
                    mask_rows = sm.dims[1] / Tk;
                } else if (is_flat_op(sm, HE_ADD, s_sc.count)) {
                    mask_rows = batches * Tq;
                } else {
                    continue;
                }
                if (!is_external(cur_b, i) || cur_b == raw_b) continue;
                has_mask = true;
                mask_slot = cur_b;
                masked_slot = cur;
                ls_slot = next_op(cur + 1, false);
            }
            if (ls_slot >= count) continue;
            const auto &sp_ls = slots[ls_slot].spec;
            if (sp_ls.op != HE_LOG_SOFTMAX || eff_a[ls_slot] != (has_mask ? masked_slot : n_sc) ||
                sp_ls.inner != 1 || sp_ls.cols != Tk || sp_ls.count != s_sc.count) {
                continue;
            }
            const uint64_t exp_slot = next_op(ls_slot + 1, false);
            const uint64_t hd_slot = exp_slot < count ? next_op(exp_slot + 1, false) : count;
            if (hd_slot >= count) continue;
            if (!is_flat_op(slots[exp_slot].spec, HE_EXP, s_sc.count) ||
                eff_a[exp_slot] != ls_slot) {
                continue;
            }
            const auto &sp_hd = slots[hd_slot].spec;
            if (sp_hd.op != HE_MATMUL || eff_a[hd_slot] != exp_slot ||
                elide_transpose[eff_b[hd_slot]] || sp_hd.rows != Tq ||
                sp_hd.inner != Tk || sp_hd.cols != Dh ||
                sp_hd.count != batches * Tq * Dh ||
                (batches > 1 && batch_layout(sp_hd) != BatchLayout::Paired)) {
                continue;
            }
            const uint64_t v_slot = eff_b[hd_slot];
            if (!is_external(v_slot, i) || v_slot == raw_b) continue;

            // The kernels compute in F32 and read and write one dtype. The slots they skip must hold
            // that dtype or F32.
            const uint32_t fa_dt = slots[q_slot].dtype;
            auto skips_ok = [&](uint64_t s) {
                return slots[s].dtype == HE_DTYPE_F32 || slots[s].dtype == fa_dt;
            };
            auto all_fa_dt = [&](std::initializer_list<uint64_t> ids) {
                for (uint64_t s : ids) if (slots[s].dtype != fa_dt) return false;
                return true;
            };
            if ((fa_dt != HE_DTYPE_F32 && fa_dt != HE_DTYPE_F16 && fa_dt != HE_DTYPE_BF16) ||
                !all_fa_dt({k_slot, v_slot, hd_slot}) ||
                slots[scale_slot].dtype != HE_DTYPE_F32 || (has_mask && !skips_ok(mask_slot)) ||
                !skips_ok(i) || !skips_ok(n_sc) || (has_mask && !skips_ok(masked_slot)) ||
                !skips_ok(ls_slot) || !skips_ok(exp_slot)) {
                continue;
            }

            if (!training) {
                uint64_t kv_batches = batches, gqa_group = 1;
                bool elide_gqa = false;
                uint64_t k_src = k_slot, v_src = v_slot;
                uint64_t kb_k = 0, grp_k = 1, kb_v = 0, grp_v = 1;
                if (match_gqa_repeat_spec(slots[k_slot].spec, batches, Tk * Dh, kb_k, grp_k) &&
                    match_gqa_repeat_spec(slots[v_slot].spec, batches, Tk * Dh, kb_v, grp_v) &&
                    kb_k == kb_v && grp_k == grp_v &&
                    use_count[k_slot] == 2u && use_count[v_slot] == 1u &&
                    can_elide_slot(k_slot) && can_elide_slot(v_slot)) {
                    elide_gqa = true;
                    kv_batches = kb_k;
                    gqa_group = grp_k;
                    k_src = eff_a[k_slot];
                    v_src = eff_a[v_slot];
                }

                bool interleaved = false;
                uint64_t out_slot = hd_slot, end_slot = hd_slot;
                uint64_t q_in = q_slot, k_in = k_src, v_in = v_src;
                uint32_t B_dim = 1u, Hq_dim = static_cast<uint32_t>(batches);
                uint32_t Hkv_dim = static_cast<uint32_t>(kv_batches);

                const uint64_t mg_slot = next_op(hd_slot + 1, false);
                if (mg_slot < count) {
                    uint64_t q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m0, m1, m2, m3;
                    const uint32_t expected_k_uses = elide_gqa ? 1u : 2u;
                    if (match_permute_0213_spec(slots[q_slot].spec, q0, q1, q2, q3) &&
                        match_permute_0213_spec(slots[k_src].spec, k0, k1, k2, k3) &&
                        match_permute_0213_spec(slots[v_src].spec, v0, v1, v2, v3) &&
                        match_permute_0213_spec(slots[mg_slot].spec, m0, m1, m2, m3) &&
                        eff_a[mg_slot] == hd_slot &&
                        q0 * q1 == batches && q2 == Tq && q3 == Dh &&
                        k0 == q0 && k1 * gqa_group == q1 && k2 == Tk && k3 == Dh &&
                        v0 == q0 && v1 == k1 && v2 == Tk && v3 == Dh &&
                        m0 == q0 && m1 == Tq && m2 == q1 && m3 == Dh &&
                        use_count[q_slot] == 1u && use_count[k_src] == expected_k_uses &&
                        use_count[v_src] == 1u &&
                        can_elide_slot(q_slot) && can_elide_slot(k_src) &&
                        can_elide_slot(v_src) && dead_after(hd_slot, mg_slot)) {
                        interleaved = true;
                        B_dim = static_cast<uint32_t>(q0);
                        Hq_dim = static_cast<uint32_t>(q1);
                        Hkv_dim = static_cast<uint32_t>(k1);
                        q_in = eff_a[q_slot];
                        k_in = eff_a[k_src];
                        v_in = eff_a[v_src];
                        out_slot = mg_slot;
                        end_slot = mg_slot;
                    }
                }

                if (!dead_after(i, end_slot) || !dead_after(n_sc, end_slot) ||
                    (has_mask && !dead_after(masked_slot, end_slot)) ||
                    !dead_after(ls_slot, end_slot) || !dead_after(exp_slot, end_slot) ||
                    !all_fa_dt({k_src, v_src, q_in, k_in, v_in, out_slot})) {
                    continue;
                }

                FlashAttnMatch fm;
                fm.end_slot = end_slot;
                fm.q_in = q_in; fm.k_in = k_in; fm.v_in = v_in;
                fm.scale_slot = scale_slot; fm.mask_slot = mask_slot; fm.out_slot = out_slot;
                fm.B = B_dim; fm.Hq = Hq_dim; fm.Hkv = Hkv_dim;
                fm.Tq = static_cast<uint32_t>(Tq); fm.Tk = static_cast<uint32_t>(Tk);
                fm.Dh = static_cast<uint32_t>(Dh);
                fm.mask_rows = static_cast<uint32_t>(mask_rows);
                fm.has_mask = has_mask;
                fm.interleaved = interleaved;
                fm.save_lse = false;
                fm.elided = {i, n_sc};
                if (has_mask) fm.elided.push_back(masked_slot);
                fm.elided.push_back(ls_slot);
                fm.elided.push_back(exp_slot);
                if (elide_gqa) {
                    elide_op[k_slot] = 1; elided_slots[k_slot] = 1;
                    elide_op[v_slot] = 1; elided_slots[v_slot] = 1;
                    if (end_slot > last_user[k_src]) last_user[k_src] = end_slot;
                    if (end_slot > last_user[v_src]) last_user[v_src] = end_slot;
                }
                if (interleaved) {
                    fm.elided.push_back(hd_slot);
                    elide_op[q_slot] = 1; elided_slots[q_slot] = 1;
                    elide_op[k_src] = 1; elided_slots[k_src] = 1;
                    elide_op[v_src] = 1; elided_slots[v_src] = 1;
                    if (end_slot > last_user[q_in]) last_user[q_in] = end_slot;
                    if (end_slot > last_user[k_in]) last_user[k_in] = end_slot;
                    if (end_slot > last_user[v_in]) last_user[v_in] = end_slot;
                }
                flash_match_idx[i] = static_cast<int>(flash_matches.size());
                flash_matches.push_back(std::move(fm));
                i = end_slot;
            } else {
                if (!dead_after(i, exp_slot) || !dead_after(n_sc, exp_slot) ||
                    (has_mask && !dead_after(masked_slot, exp_slot)) ||
                    !dead_after(ls_slot, exp_slot) || !can_elide_slot(exp_slot)) {
                    continue;
                }
                for (uint64_t b0 = next_any_op(hd_slot + 1); b0 < count; b0 = next_any_op(b0 + 1)) {
                    if (flash_bwd_match_idx[b0] >= 0) continue;
                    const auto &sp_b0 = slots[b0].spec;
                    if (sp_b0.op != HE_MATMUL || sp_b0.rows != Tq || sp_b0.cols != Tk ||
                        sp_b0.inner != Dh || sp_b0.count != s_sc.count ||
                        (batches != 1 && batch_layout(sp_b0) != BatchLayout::Paired)) {
                        continue;
                    }
                    const uint64_t raw_b0b = eff_b[b0];
                    if (!elide_transpose[raw_b0b] || eff_a[raw_b0b] != v_slot) continue;
                    const uint64_t do_slot = eff_a[b0];
                    if (elide_transpose[do_slot]) continue;

                    uint64_t b[10];
                    b[0] = b0;
                    bool seq_ok = true;
                    for (unsigned k = 1; k < 10; ++k) {
                        b[k] = next_op(b[k - 1] + 1, false);
                        if (b[k] >= count) { seq_ok = false; break; }
                    }
                    if (!seq_ok) continue;

                    const auto &sp_b1 = slots[b[1]].spec;
                    if (sp_b1.op != HE_MATMUL || !elide_transpose[eff_a[b[1]]] ||
                        eff_a[eff_a[b[1]]] != exp_slot || eff_b[b[1]] != do_slot ||
                        sp_b1.rows != Tk || sp_b1.inner != Tq || sp_b1.cols != Dh ||
                        sp_b1.count != batches * Tk * Dh ||
                        (batches != 1 && batch_layout(sp_b1) != BatchLayout::Paired)) {
                        continue;
                    }
                    const auto &sp_b2 = slots[b[2]].spec;
                    if (!is_flat_op(sp_b2, HE_MUL, s_sc.count) ||
                        !((eff_a[b[2]] == b[0] && eff_b[b[2]] == exp_slot) ||
                          (eff_a[b[2]] == exp_slot && eff_b[b[2]] == b[0]))) {
                        continue;
                    }
                    const auto &sp_b3 = slots[b[3]].spec;
                    if (sp_b3.op != HE_SUM || eff_a[b[3]] != b[2] || sp_b3.inner != 1 ||
                        sp_b3.cols != Tk || sp_b3.count != batches * Tq) {
                        continue;
                    }
                    const auto &sp_b4 = slots[b[4]].spec;
                    const bool b4_ok =
                        ((batches * Tq == 1)
                             ? is_right_scalar_op(sp_b4, HE_MUL, s_sc.count)
                             : (sp_b4.op == HE_MUL && sp_b4.rank == 2 &&
                                sp_b4.dims[0] == batches * Tq && sp_b4.dims[1] == Tk &&
                                sp_b4.left[0] == Tk && sp_b4.left[1] == 1 &&
                                sp_b4.right[0] == 1 && sp_b4.right[1] == 0)) &&
                        eff_a[b[4]] == exp_slot && eff_b[b[4]] == b[3];
                    if (!b4_ok) continue;
                    const auto &sp_b5 = slots[b[5]].spec;
                    if (!is_flat_op(sp_b5, HE_SUB, s_sc.count) ||
                        eff_a[b[5]] != b[2] || eff_b[b[5]] != b[4]) {
                        continue;
                    }
                    const auto &sp_b6 = slots[b[6]].spec;
                    if (!is_right_scalar_op(sp_b6, HE_MUL, s_sc.count) ||
                        eff_a[b[6]] != b[5] || eff_b[b[6]] != scale_slot) {
                        continue;
                    }
                    const auto &sp_b7 = slots[b[7]].spec;
                    if (sp_b7.op != HE_MATMUL || eff_a[b[7]] != b[6] ||
                        elide_transpose[eff_b[b[7]]] || eff_b[b[7]] != k_slot ||
                        sp_b7.rows != Tq || sp_b7.inner != Tk || sp_b7.cols != Dh ||
                        sp_b7.count != batches * Tq * Dh ||
                        (batches != 1 && batch_layout(sp_b7) != BatchLayout::Paired)) {
                        continue;
                    }
                    const auto &sp_b8 = slots[b[8]].spec;
                    if (sp_b8.op != HE_MATMUL || !elide_transpose[eff_a[b[8]]] ||
                        eff_a[eff_a[b[8]]] != q_slot || eff_b[b[8]] != b[6] ||
                        sp_b8.rows != Dh || sp_b8.inner != Tq || sp_b8.cols != Tk ||
                        sp_b8.count != batches * Dh * Tk ||
                        (batches != 1 && batch_layout(sp_b8) != BatchLayout::Paired)) {
                        continue;
                    }
                    uint64_t tb9 = 0, tr9 = 0, tc9 = 0;
                    if (!match_transpose_spec(slots[b[9]].spec, tb9, tr9, tc9) ||
                        eff_a[b[9]] != b[8] || tb9 != batches || tr9 != Tk || tc9 != Dh) {
                        continue;
                    }
                    if (use_count[exp_slot] != 5u || !dead_after(exp_slot, b[9])) continue;
                    if (!dead_after(b[0], b[9]) || !dead_after(b[2], b[9]) ||
                        !dead_after(b[3], b[9]) || !dead_after(b[4], b[9]) ||
                        !dead_after(b[5], b[9]) || !dead_after(b[6], b[9]) ||
                        !dead_after(b[8], b[9])) {
                        continue;
                    }
                    // The score gradient b[6] is multiplied as the kernels' dtype.
                    if (!all_fa_dt({do_slot, b[1], b[6], b[7], b[9]}) || !skips_ok(b[0]) ||
                        !skips_ok(b[2]) || !skips_ok(b[3]) || !skips_ok(b[4]) ||
                        !skips_ok(b[5]) || !skips_ok(b[8])) {
                        continue;
                    }

                    FlashAttnMatch fm;
                    fm.end_slot = hd_slot;
                    fm.q_in = q_slot; fm.k_in = k_slot; fm.v_in = v_slot;
                    fm.scale_slot = scale_slot; fm.mask_slot = mask_slot; fm.out_slot = hd_slot;
                    fm.lse_slot = ls_slot;
                    fm.B = 1u; fm.Hq = static_cast<uint32_t>(batches); fm.Hkv = fm.Hq;
                    fm.Tq = static_cast<uint32_t>(Tq); fm.Tk = static_cast<uint32_t>(Tk);
                    fm.Dh = static_cast<uint32_t>(Dh);
                    fm.mask_rows = static_cast<uint32_t>(mask_rows);
                    fm.has_mask = has_mask;
                    fm.interleaved = false;
                    fm.save_lse = true;
                    fm.elided = {i, n_sc};
                    if (has_mask) fm.elided.push_back(masked_slot);
                    fm.elided.push_back(ls_slot);
                    fm.elided.push_back(exp_slot);

                    FlashAttnBwdMatch bm;
                    bm.end_slot = b[9];
                    bm.q_in = q_slot; bm.k_in = k_slot; bm.v_in = v_slot;
                    bm.o_slot = hd_slot; bm.do_slot = do_slot;
                    bm.scale_slot = scale_slot; bm.mask_slot = mask_slot;
                    bm.lse_slot = ls_slot; bm.d_scratch_slot = i;
                    bm.dq_slot = b[7]; bm.dk_slot = b[9]; bm.dv_slot = b[1];
                    bm.B = 1u; bm.Hq = static_cast<uint32_t>(batches); bm.Hkv = bm.Hq;
                    bm.Tq = static_cast<uint32_t>(Tq); bm.Tk = static_cast<uint32_t>(Tk);
                    bm.Dh = static_cast<uint32_t>(Dh);
                    bm.mask_rows = static_cast<uint32_t>(mask_rows);
                    bm.has_mask = has_mask;
                    bm.elided = {b[0], b[2], b[3], b[4], b[5], b[6], b[8]};

                    flash_match_idx[i] = static_cast<int>(flash_matches.size());
                    flash_matches.push_back(std::move(fm));
                    flash_bwd_match_idx[b[0]] = static_cast<int>(flash_bwd_matches.size());
                    flash_bwd_matches.push_back(std::move(bm));
                    i = hd_slot;
                    break;
                }
            }
        }

        // Pre-pass 4: fuse non-adjacent (and dead adjacent) SwiGLU: silu(gate) -> ... -> mul(gate, up).
        // Common in transformer FFN blocks where up_proj sits between silu(gate_proj) and mul.
        for (uint64_t m = 0; m < count; ++m) {
            if (elide_op[m] || elide_transpose[m] || flash_match_idx[m] >= 0 ||
                flash_bwd_match_idx[m] >= 0) {
                continue;
            }
            const auto &sm = slots[m].spec;
            if (!f32_op[m] || !is_flat_op(sm, HE_MUL, sm.count)) continue;
            const uint64_t ma = eff_a[m], mb = eff_b[m];
            if (ma == mb) continue;

            auto try_silu_operand = [&](uint64_t cand, uint64_t other) -> bool {
                if (cand >= m || elide_op[cand] || elide_transpose[cand] || elided_slots[cand] ||
                    flash_match_idx[cand] >= 0 || flash_bwd_match_idx[cand] >= 0 ||
                    elide_transpose[other] || elide_op[other] || elided_slots[other]) {
                    return false;
                }
                const auto &sc = slots[cand].spec;
                if (!f32_op[cand] || !is_flat_op(sc, HE_SILU, sm.count)) return false;
                if (!can_elide_slot(cand) || use_count[cand] != 1u || !dead_after(cand, m)) {
                    return false;
                }
                const uint64_t gate_src = eff_a[cand];
                if (elide_op[gate_src] || elide_transpose[gate_src] || elided_slots[gate_src]) {
                    return false;
                }
                elide_op[cand] = 1;
                elided_slots[cand] = 1;
                if (m > last_user[gate_src]) last_user[gate_src] = m;
                ++use_count[gate_src];
                swiglu_match_idx[m] = static_cast<int>(swiglu_matches.size());
                swiglu_matches.push_back(SwiGluMatch{gate_src, other, cand});
                return true;
            };
            if (!try_silu_operand(ma, mb)) (void)try_silu_operand(mb, ma);
        }
    }

    uint64_t next_any_op(uint64_t pos) const {
        while (pos < count && (slots[pos].spec.op == HE_LEAF || elide_transpose[pos] || elide_op[pos])) {
            ++pos;
        }
        return pos;
    }

    // The next op of a fused step. The head of a matched SwiGLU or attention step is never part of
    // another step, because it reads elided slots. Most fused kernels know only F32.
    uint64_t next_op(uint64_t pos, bool only_f32 = true) const {
        pos = next_any_op(pos);
        return pos < count && (swiglu_match_idx[pos] >= 0 || flash_match_idx[pos] >= 0 ||
                               flash_bwd_match_idx[pos] >= 0 || (only_f32 && !f32_op[pos])) ? count : pos;
    }

    bool is_external(uint64_t slot, uint64_t match_start) const {
        return slot < match_start || slots[slot].spec.op == HE_LEAF;
    }

    bool dead_after(uint64_t slot_id, uint64_t end_slot) const {
        if (!elide_dead) return false;
        if (training) {
            return slot_id != objective && !is_update_src[slot_id] && last_user[slot_id] <= end_slot;
        }
        return use_count[slot_id] > 0 && slot_id + 1 < count && last_user[slot_id] <= end_slot;
    }

    bool elide_if_dead(uint64_t slot_id, uint64_t end_slot) {
        if (!dead_after(slot_id, end_slot)) return false;
        elided_slots[slot_id] = 1;
        return true;
    }

    bool consume_update_check(uint64_t slot_id) {
        if (!training || !is_update_src[slot_id]) return false;
        checked[slot_id] = 1;
        return true;
    }
};

inline uint64_t collect_leading_reduce_chain(const RocmScheduleState &st, uint64_t first,
                                             uint64_t op, bool require_dead,
                                             std::vector<uint64_t> &chain,
                                             uint64_t &total_rows) {
    chain.clear();
    chain.push_back(first);
    total_rows = st.slots[first].spec.cols;
    uint64_t last = first;
    while (true) {
        const uint64_t nxt = st.next_op(last + 1);
        if (nxt >= st.count) break;
        const auto &sn = st.slots[nxt].spec;
        if (sn.op != op || st.eff_a[nxt] != last || sn.count != sn.inner) break;
        if (require_dead && !st.dead_after(last, nxt)) break;
        total_rows *= sn.cols;
        last = nxt;
        chain.push_back(nxt);
    }
    return last;
}

inline bool match_norm_dgamma_chain(const RocmScheduleState &st, uint64_t s_dyn, uint64_t dy_slot,
                                    uint64_t rows, uint64_t cols, uint64_t &norm_slot,
                                    std::vector<uint64_t> &dg_chain, uint64_t &last_dg) {
    if (s_dyn >= st.count || !is_flat_op(st.slots[s_dyn].spec, HE_MUL, rows * cols)) return false;
    if (st.eff_a[s_dyn] == dy_slot) norm_slot = st.eff_b[s_dyn];
    else if (st.eff_b[s_dyn] == dy_slot) norm_slot = st.eff_a[s_dyn];
    else return false;

    const uint64_t dg0 = st.next_op(s_dyn + 1);
    if (dg0 >= st.count || st.slots[dg0].spec.op != HE_SUM || st.eff_a[dg0] != s_dyn ||
        st.slots[dg0].spec.count != st.slots[dg0].spec.inner) {
        return false;
    }
    uint64_t dg_rows = 0;
    last_dg = collect_leading_reduce_chain(st, dg0, HE_SUM, false, dg_chain, dg_rows);
    return dg_rows == rows && st.slots[last_dg].spec.count == cols;
}

// --- Fused Layer Matchers ---

inline bool try_fuse_flash_attn_fwd(RocmScheduleState &st, uint64_t &i) {
    const int idx = st.flash_match_idx[i];
    if (idx < 0) return false;
    const FlashAttnMatch &fm = st.flash_matches[static_cast<size_t>(idx)];
    std::vector<uint64_t> reads = {fm.q_in, fm.k_in, fm.v_in, fm.scale_slot};
    if (fm.has_mask) reads.push_back(fm.mask_slot);
    std::vector<uint64_t> writes = {fm.out_slot};
    if (fm.save_lse) writes.push_back(fm.lse_slot);
    if (!st.pool_slots_safe(reads, writes)) return false;
    for (uint64_t e : fm.elided) st.elided_slots[e] = 1;
    const uint32_t q_dt = st.slots[fm.q_in].dtype;
    if (q_dt == HE_DTYPE_F16 || q_dt == HE_DTYPE_BF16) {
        st.error = rocm_dev::launch_flash_attn_fwd_typed(
            st.stream, fm.B, fm.Hq, fm.Hkv, fm.Tq, fm.Tk, fm.Dh, fm.interleaved,
            q_dt, fm.has_mask ? st.slots[fm.mask_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32),
            st.slots[fm.q_in].raw(), st.slots[fm.k_in].raw(), st.slots[fm.v_in].raw(),
            st.slots[fm.scale_slot].data,
            fm.has_mask ? st.slots[fm.mask_slot].raw() : nullptr, fm.mask_rows,
            st.slots[fm.out_slot].raw(),
            fm.save_lse ? st.slots[fm.lse_slot].data : nullptr);
    } else {
        st.error = rocm_dev::launch_flash_attn_fwd(
            st.stream, fm.B, fm.Hq, fm.Hkv, fm.Tq, fm.Tk, fm.Dh, fm.interleaved,
            st.slots[fm.q_in].data, st.slots[fm.k_in].data, st.slots[fm.v_in].data,
            st.slots[fm.scale_slot].data,
            fm.has_mask ? st.slots[fm.mask_slot].data : nullptr, fm.mask_rows, st.reduce_scratch,
            st.slots[fm.out_slot].data,
            fm.save_lse ? st.slots[fm.lse_slot].data : nullptr);
    }
    i = fm.end_slot + 1;
    return true;
}

inline bool try_fuse_flash_attn_bwd(RocmScheduleState &st, uint64_t &i) {
    const int idx = st.flash_bwd_match_idx[i];
    if (idx < 0) return false;
    const FlashAttnBwdMatch &bm = st.flash_bwd_matches[static_cast<size_t>(idx)];
    for (uint64_t e : bm.elided) st.elided_slots[e] = 1;
    const uint32_t q_dt = st.slots[bm.q_in].dtype;
    const uint32_t m_dt = bm.has_mask ? st.slots[bm.mask_slot].dtype : HE_DTYPE_F32;
    if (q_dt == HE_DTYPE_F16 || q_dt == HE_DTYPE_BF16) {
        st.error = rocm_dev::launch_flash_attn_bwd_typed(
            st.stream, bm.B, bm.Hq, bm.Hkv, bm.Tq, bm.Tk, bm.Dh, false, q_dt, m_dt,
            st.slots[bm.q_in].raw(), st.slots[bm.k_in].raw(), st.slots[bm.v_in].raw(),
            st.slots[bm.o_slot].raw(), st.slots[bm.do_slot].raw(),
            st.slots[bm.scale_slot].data,
            bm.has_mask ? st.slots[bm.mask_slot].raw() : nullptr, bm.mask_rows,
            st.slots[bm.lse_slot].data, st.slots[bm.d_scratch_slot].data,
            st.slots[bm.dq_slot].raw(), st.slots[bm.dk_slot].raw(), st.slots[bm.dv_slot].raw());
    } else {
        st.error = rocm_dev::launch_flash_attn_bwd(
            st.stream, bm.B, bm.Hq, bm.Hkv, bm.Tq, bm.Tk, bm.Dh, false,
            st.slots[bm.q_in].data, st.slots[bm.k_in].data, st.slots[bm.v_in].data,
            st.slots[bm.o_slot].data, st.slots[bm.do_slot].data,
            st.slots[bm.scale_slot].data,
            bm.has_mask ? st.slots[bm.mask_slot].data : nullptr, bm.mask_rows, st.reduce_scratch,
            st.slots[bm.lse_slot].data, st.slots[bm.d_scratch_slot].data,
            st.slots[bm.dq_slot].data, st.slots[bm.dk_slot].data, st.slots[bm.dv_slot].data);
    }
    i = bm.end_slot + 1;
    return true;
}

inline bool try_fuse_swiglu_prematched(RocmScheduleState &st, uint64_t &i) {
    const int idx = st.swiglu_match_idx[i];
    if (idx < 0) return false;
    const SwiGluMatch &sm = st.swiglu_matches[static_cast<size_t>(idx)];
    const uint64_t n = st.slots[i].spec.count;
    const float *pg = st.slots[sm.gate_src].data;
    const float *pu = st.slots[sm.up_src].data;
    float *po = st.slots[i].data;
    const bool vec4 = n >= 4ULL && rocm_dev::aligned16(pg) &&
                      rocm_dev::aligned16(pu) && rocm_dev::aligned16(po);
    rocm_dev::swiglu_kernel<<<rocm_dev::vec4_grid(n, vec4), rocm_dev::kBlockSize, 0, st.stream>>>(
        n, pg, pu, nullptr, po);
    st.error = rocm_dev::hip_status(hipGetLastError());
    ++i;
    return true;
}

inline bool try_fuse_implicit_gemm_conv2d(RocmScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &su = st.slots[i].spec;
    if (su.op != HE_UNFOLD || su.rank != 4) return false;

    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &sm = st.slots[n1].spec;
    const uint64_t B = su.dims[0], H = su.dims[1], W = su.dims[2], C_in = su.dims[3];
    const uint64_t out_h = su.rows, out_w = su.cols;
    const uint64_t kh = su.left[0], kw = su.left[1];
    const uint64_t M = B * out_h * out_w;
    const uint64_t K = kh * kw * C_in;
    if (sm.op != HE_MATMUL || st.eff_a[n1] != i || sm.rank != 0 ||
        st.elide_transpose[st.eff_b[n1]] ||
        sm.rows != M || sm.inner != K || sm.count != M * sm.cols) {
        return false;
    }

    const uint64_t C_out = sm.cols;
    const uint64_t x_slot = st.eff_a[i];
    const uint64_t w_slot = st.eff_b[n1];
    if (!st.is_external(w_slot, i)) return false;

    uint64_t end_slot = n1;
    bool has_bias = false;
    uint64_t bias_slot = 0;
    const uint64_t n2 = st.next_op(n1 + 1);
    if (n2 < st.count && is_row_bcast_2d(st.slots[n2].spec, HE_ADD, M, C_out) &&
        st.eff_a[n2] == n1 && st.is_external(st.eff_b[n2], i) && st.dead_after(n1, n2)) {
        has_bias = true;
        bias_slot = st.eff_b[n2];
        end_slot = n2;
    }
    if (!st.dead_after(i, end_slot)) return false;

    st.elided_slots[i] = 1;
    if (has_bias) st.elided_slots[n1] = 1;

    uint64_t stride_h = 1, pad_h = 0, stride_w = 1, pad_w = 0, dil_h = 1, dil_w = 1;
    window_params(su, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);
    st.error = rocm_dev::launch_implicit_gemm_conv2d(
        st.stream, B, H, W, C_in, out_h, out_w, C_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
        st.slots[x_slot].data, st.slots[w_slot].data,
        has_bias ? st.slots[bias_slot].data : nullptr, st.slots[end_slot].data);
    i = end_slot + 1;
    return true;
}

inline bool try_fuse_residual_layernorm(RocmScheduleState &st, uint64_t &i) {
    const auto &sa = st.slots[i].spec;
    if (!is_flat_op(sa, HE_ADD, sa.count)) return false;
    const uint64_t a_slot = st.eff_a[i], b_slot = st.eff_b[i];
    const float *pa = st.slots[a_slot].data;
    const float *pb = st.slots[b_slot].data;
    if (!rocm_dev::aligned16(pa) || !rocm_dev::aligned16(pb)) return false;

    uint64_t idx[9];
    idx[0] = st.next_op(i + 1);
    if (idx[0] >= st.count) return false;
    const auto &s0 = st.slots[idx[0]].spec;
    if (s0.op != HE_MEAN || st.eff_a[idx[0]] != i || s0.inner != 1 ||
        (s0.cols & 3ULL) != 0ULL || s0.cols < 4ULL || s0.cols > 4096ULL) {
        return false;
    }
    const uint64_t rows = s0.count, cols = s0.cols, total = rows * cols;
    if (sa.count != total) return false;
    for (unsigned k = 1; k < 9; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const auto &s1 = st.slots[idx[1]].spec;
    const auto &s2 = st.slots[idx[2]].spec;
    const auto &s3 = st.slots[idx[3]].spec;
    const auto &s4 = st.slots[idx[4]].spec;
    const auto &s5 = st.slots[idx[5]].spec;
    const auto &s6 = st.slots[idx[6]].spec;
    const auto &s7 = st.slots[idx[7]].spec;
    const auto &s8 = st.slots[idx[8]].spec;

    const bool sub_ok =
        (rows == 1 ? is_right_scalar_op(s1, HE_SUB, total)
                   : is_col_bcast_vec4(s1, HE_SUB, st.slots[i].data, st.slots[idx[1]].data) &&
                         s1.dims[0] == rows && s1.dims[1] == cols) &&
        st.eff_a[idx[1]] == i && st.eff_b[idx[1]] == idx[0];
    const bool div_ok =
        (rows == 1 ? is_right_scalar_op(s6, HE_DIV, total)
                   : is_col_bcast_vec4(s6, HE_DIV, st.slots[idx[1]].data, st.slots[idx[6]].data) &&
                         s6.dims[0] == rows && s6.dims[1] == cols) &&
        st.eff_a[idx[6]] == idx[1] && st.eff_b[idx[6]] == idx[5];
    const bool mul_ok = is_row_bcast_2d(s7, HE_MUL, rows, cols) && st.eff_a[idx[7]] == idx[6] &&
                        st.is_external(st.eff_b[idx[7]], i);
    const bool add_ok = is_row_bcast_2d(s8, HE_ADD, rows, cols) && st.eff_a[idx[8]] == idx[7] &&
                        st.is_external(st.eff_b[idx[8]], i);
    if (!sub_ok || !div_ok || !mul_ok || !add_ok) return false;
    if (!is_flat_op(s2, HE_SQUARE, total) || st.eff_a[idx[2]] != idx[1]) return false;
    if (s3.op != HE_MEAN || st.eff_a[idx[3]] != idx[2] || s3.count != rows ||
        s3.cols != cols || s3.inner != 1) {
        return false;
    }
    if (!is_right_scalar_op(s4, HE_ADD, rows) || st.eff_a[idx[4]] != idx[3] ||
        !st.is_external(st.eff_b[idx[4]], i)) return false;
    if (!is_flat_op(s5, HE_SQRT, rows) || st.eff_a[idx[5]] != idx[4]) return false;

    const float *eps_ptr = st.slots[st.eff_b[idx[4]]].data;
    const float *gamma_ptr = st.slots[st.eff_b[idx[7]]].data;
    const float *beta_ptr = st.slots[st.eff_b[idx[8]]].data;
    float *sum_out = st.dead_after(i, idx[8]) ? nullptr : st.slots[i].data;
    float *mean_out = st.dead_after(idx[0], idx[8]) ? nullptr : st.slots[idx[0]].data;
    float *centered_out = st.dead_after(idx[1], idx[8]) ? nullptr : st.slots[idx[1]].data;
    float *sq_out = st.dead_after(idx[2], idx[8]) ? nullptr : st.slots[idx[2]].data;
    float *var_out = st.dead_after(idx[3], idx[8]) ? nullptr : st.slots[idx[3]].data;
    float *stab_out = st.dead_after(idx[4], idx[8]) ? nullptr : st.slots[idx[4]].data;
    float *dev_out = st.dead_after(idx[5], idx[8]) ? nullptr : st.slots[idx[5]].data;
    float *norm_out = st.dead_after(idx[6], idx[8]) ? nullptr : st.slots[idx[6]].data;
    float *scaled_out = st.dead_after(idx[7], idx[8]) ? nullptr : st.slots[idx[7]].data;
    float *out = st.slots[idx[8]].data;

    if (!rocm_dev::aligned16(gamma_ptr) || !rocm_dev::aligned16(beta_ptr) ||
        !rocm_dev::aligned16(out) ||
        (sum_out && !rocm_dev::aligned16(sum_out)) ||
        (centered_out && !rocm_dev::aligned16(centered_out)) ||
        (sq_out && !rocm_dev::aligned16(sq_out)) ||
        (norm_out && !rocm_dev::aligned16(norm_out)) ||
        (scaled_out && !rocm_dev::aligned16(scaled_out))) {
        return false;
    }
    st.elide_if_dead(i, idx[8]);
    for (unsigned k = 0; k < 8; ++k) st.elide_if_dead(idx[k], idx[8]);

    st.error = rocm_dev::launch_layernorm_full_vec4(
        st.stream, rows, cols, pa, pb, eps_ptr, gamma_ptr, beta_ptr, sum_out,
        mean_out, centered_out, sq_out, var_out, stab_out, dev_out,
        norm_out, scaled_out, out);
    i = idx[8] + 1;
    return true;
}

inline bool try_fuse_residual_rmsnorm(RocmScheduleState &st, uint64_t &i) {
    const auto &sa = st.slots[i].spec;
    if (!is_flat_op(sa, HE_ADD, sa.count)) return false;
    const uint64_t a_slot = st.eff_a[i], b_slot = st.eff_b[i];
    const float *pa = st.slots[a_slot].data;
    const float *pb = st.slots[b_slot].data;
    if (!rocm_dev::aligned16(pa) || !rocm_dev::aligned16(pb)) return false;

    uint64_t idx[6];
    idx[0] = st.next_op(i + 1);
    if (idx[0] >= st.count) return false;
    const auto &s0 = st.slots[idx[0]].spec;
    if (!is_flat_op(s0, HE_SQUARE, sa.count) || st.eff_a[idx[0]] != i) return false;
    for (unsigned k = 1; k < 6; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const auto &s1 = st.slots[idx[1]].spec;
    const auto &s2 = st.slots[idx[2]].spec;
    const auto &s3 = st.slots[idx[3]].spec;
    const auto &s4 = st.slots[idx[4]].spec;
    const auto &s5 = st.slots[idx[5]].spec;

    if (s1.op != HE_MEAN || st.eff_a[idx[1]] != idx[0] || s1.inner != 1 ||
        (s1.cols & 3ULL) != 0ULL || s1.cols < 4ULL || s1.cols > 4096ULL) {
        return false;
    }
    const uint64_t rows = s1.count, cols = s1.cols, total = rows * cols;
    if (sa.count != total) return false;
    if (!is_right_scalar_op(s2, HE_ADD, rows) || st.eff_a[idx[2]] != idx[1] ||
        !st.is_external(st.eff_b[idx[2]], i)) return false;
    if (!is_flat_op(s3, HE_RSQRT, rows) || st.eff_a[idx[3]] != idx[2]) return false;
    const bool mul_x_ok =
        (rows == 1 ? is_right_scalar_op(s4, HE_MUL, total)
                   : is_col_bcast_vec4(s4, HE_MUL, st.slots[i].data, st.slots[idx[4]].data) &&
                         s4.dims[0] == rows && s4.dims[1] == cols) &&
        st.eff_a[idx[4]] == i && st.eff_b[idx[4]] == idx[3];
    if (!mul_x_ok) return false;
    if (!is_row_bcast_2d(s5, HE_MUL, rows, cols) || st.eff_a[idx[5]] != idx[4] ||
        !st.is_external(st.eff_b[idx[5]], i)) return false;

    const float *eps_ptr = st.slots[st.eff_b[idx[2]]].data;
    const float *scale_ptr = st.slots[st.eff_b[idx[5]]].data;
    float *sum_out = st.dead_after(i, idx[5]) ? nullptr : st.slots[i].data;
    float *sq_out = st.dead_after(idx[0], idx[5]) ? nullptr : st.slots[idx[0]].data;
    float *mean_sq_out = st.dead_after(idx[1], idx[5]) ? nullptr : st.slots[idx[1]].data;
    float *stab_out = st.dead_after(idx[2], idx[5]) ? nullptr : st.slots[idx[2]].data;
    float *inv_rms_out = st.dead_after(idx[3], idx[5]) ? nullptr : st.slots[idx[3]].data;
    float *norm_out = st.dead_after(idx[4], idx[5]) ? nullptr : st.slots[idx[4]].data;
    float *out = st.slots[idx[5]].data;

    if (!rocm_dev::aligned16(scale_ptr) || !rocm_dev::aligned16(out) ||
        (sum_out && !rocm_dev::aligned16(sum_out)) ||
        (sq_out && !rocm_dev::aligned16(sq_out)) ||
        (norm_out && !rocm_dev::aligned16(norm_out))) {
        return false;
    }
    st.elide_if_dead(i, idx[5]);
    for (unsigned k = 0; k < 5; ++k) st.elide_if_dead(idx[k], idx[5]);

    st.error = rocm_dev::launch_rmsnorm_full_vec4(
        st.stream, rows, cols, pa, pb, eps_ptr, scale_ptr, sum_out,
        sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
    i = idx[5] + 1;
    return true;
}

inline bool try_fuse_layernorm_full(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_MEAN || s0.inner != 1 || (s0.cols & 3ULL) != 0ULL ||
        s0.cols < 4ULL || s0.cols > 4096ULL) {
        return false;
    }
    const uint64_t rows = s0.count, cols = s0.cols;
    const uint64_t x_slot = st.eff_a[i];
    if (!rocm_dev::aligned16(st.slots[x_slot].data)) return false;

    uint64_t idx[9];
    idx[0] = i;
    for (unsigned k = 1; k < 9; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const auto &s1 = st.slots[idx[1]].spec;
    const auto &s2 = st.slots[idx[2]].spec;
    const auto &s3 = st.slots[idx[3]].spec;
    const auto &s4 = st.slots[idx[4]].spec;
    const auto &s5 = st.slots[idx[5]].spec;
    const auto &s6 = st.slots[idx[6]].spec;
    const auto &s7 = st.slots[idx[7]].spec;
    const auto &s8 = st.slots[idx[8]].spec;

    const uint64_t total = rows * cols;
    const bool sub_ok =
        (rows == 1 ? is_right_scalar_op(s1, HE_SUB, total)
                   : is_col_bcast_vec4(s1, HE_SUB, st.slots[x_slot].data, st.slots[idx[1]].data) &&
                         s1.dims[0] == rows && s1.dims[1] == cols) &&
        st.eff_a[idx[1]] == x_slot && st.eff_b[idx[1]] == idx[0];
    const bool div_ok =
        (rows == 1 ? is_right_scalar_op(s6, HE_DIV, total)
                   : is_col_bcast_vec4(s6, HE_DIV, st.slots[idx[1]].data, st.slots[idx[6]].data) &&
                         s6.dims[0] == rows && s6.dims[1] == cols) &&
        st.eff_a[idx[6]] == idx[1] && st.eff_b[idx[6]] == idx[5];
    const bool mul_ok = is_row_bcast_2d(s7, HE_MUL, rows, cols) && st.eff_a[idx[7]] == idx[6] &&
                        st.is_external(st.eff_b[idx[7]], i);
    const bool add_ok = is_row_bcast_2d(s8, HE_ADD, rows, cols) && st.eff_a[idx[8]] == idx[7] &&
                        st.is_external(st.eff_b[idx[8]], i);
    if (!sub_ok || !div_ok || !mul_ok || !add_ok) return false;
    if (!is_flat_op(s2, HE_SQUARE, total) || st.eff_a[idx[2]] != idx[1]) return false;
    if (s3.op != HE_MEAN || st.eff_a[idx[3]] != idx[2] || s3.count != rows ||
        s3.cols != cols || s3.inner != 1) {
        return false;
    }
    if (!is_right_scalar_op(s4, HE_ADD, rows) || st.eff_a[idx[4]] != idx[3] ||
        !st.is_external(st.eff_b[idx[4]], i)) return false;
    if (!is_flat_op(s5, HE_SQRT, rows) || st.eff_a[idx[5]] != idx[4]) return false;

    const float *x_ptr = st.slots[x_slot].data;
    const float *eps_ptr = st.slots[st.eff_b[idx[4]]].data;
    const float *gamma_ptr = st.slots[st.eff_b[idx[7]]].data;
    const float *beta_ptr = st.slots[st.eff_b[idx[8]]].data;
    float *mean_out = st.dead_after(idx[0], idx[8]) ? nullptr : st.slots[idx[0]].data;
    float *centered_out = st.dead_after(idx[1], idx[8]) ? nullptr : st.slots[idx[1]].data;
    float *sq_out = st.dead_after(idx[2], idx[8]) ? nullptr : st.slots[idx[2]].data;
    float *var_out = st.dead_after(idx[3], idx[8]) ? nullptr : st.slots[idx[3]].data;
    float *stab_out = st.dead_after(idx[4], idx[8]) ? nullptr : st.slots[idx[4]].data;
    float *dev_out = st.dead_after(idx[5], idx[8]) ? nullptr : st.slots[idx[5]].data;
    float *norm_out = st.dead_after(idx[6], idx[8]) ? nullptr : st.slots[idx[6]].data;
    float *scaled_out = st.dead_after(idx[7], idx[8]) ? nullptr : st.slots[idx[7]].data;
    float *out = st.slots[idx[8]].data;

    if (!rocm_dev::aligned16(gamma_ptr) || !rocm_dev::aligned16(beta_ptr) ||
        !rocm_dev::aligned16(out) ||
        (centered_out && !rocm_dev::aligned16(centered_out)) ||
        (sq_out && !rocm_dev::aligned16(sq_out)) ||
        (norm_out && !rocm_dev::aligned16(norm_out)) ||
        (scaled_out && !rocm_dev::aligned16(scaled_out))) {
        return false;
    }
    for (unsigned k = 0; k < 8; ++k) st.elide_if_dead(idx[k], idx[8]);

    st.error = rocm_dev::launch_layernorm_full_vec4(
        st.stream, rows, cols, x_ptr, nullptr, eps_ptr, gamma_ptr, beta_ptr, nullptr,
        mean_out, centered_out, sq_out, var_out, stab_out, dev_out,
        norm_out, scaled_out, out);
    i = idx[8] + 1;
    return true;
}

inline bool try_fuse_layernorm_bwd(RocmScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_SUM || s0.count != s0.inner) return false;

    const uint64_t dy_slot = st.eff_a[i];
    const uint64_t total = st.slots[dy_slot].spec.count;
    std::vector<uint64_t> db_chain;
    uint64_t rows = 0;
    const uint64_t last_db = collect_leading_reduce_chain(st, i, HE_SUM, false, db_chain, rows);
    const uint64_t cols = st.slots[last_db].spec.count;
    if (rows < 2 || cols < 4 || cols > 4096 || (cols & 3ULL) != 0ULL || rows * cols != total) {
        return false;
    }

    const uint64_t s_dn = st.next_op(last_db + 1);
    const uint64_t s_dyn = s_dn < st.count ? st.next_op(s_dn + 1) : st.count;
    if (s_dyn >= st.count) return false;
    const auto &sp_dn = st.slots[s_dn].spec;
    if (!is_row_bcast_2d(sp_dn, HE_MUL, rows, cols) || st.eff_a[s_dn] != dy_slot) return false;
    const uint64_t gamma_slot = st.eff_b[s_dn];
    if (!st.is_external(gamma_slot, i)) return false;

    uint64_t norm_slot = 0, last_dg = 0;
    std::vector<uint64_t> dg_chain;
    if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg) ||
        !st.is_external(norm_slot, i)) {
        return false;
    }

    uint64_t k[17];
    uint64_t cur = st.next_op(last_dg + 1);
    for (unsigned j = 0; j < 17; ++j) {
        if (cur >= st.count) return false;
        k[j] = cur;
        cur = st.next_op(cur + 1);
    }
    const auto &sp0 = st.slots[k[0]].spec;
    const auto &sp1 = st.slots[k[1]].spec;
    const auto &sp2 = st.slots[k[2]].spec;
    const auto &sp3 = st.slots[k[3]].spec;
    const auto &sp4 = st.slots[k[4]].spec;
    const auto &sp5 = st.slots[k[5]].spec;
    const auto &sp6 = st.slots[k[6]].spec;
    const auto &sp7 = st.slots[k[7]].spec;
    const auto &sp8 = st.slots[k[8]].spec;
    const auto &sp9 = st.slots[k[9]].spec;
    const auto &sp10 = st.slots[k[10]].spec;
    const auto &sp11 = st.slots[k[11]].spec;
    const auto &sp12 = st.slots[k[12]].spec;
    const auto &sp13 = st.slots[k[13]].spec;
    const auto &sp14 = st.slots[k[14]].spec;
    const auto &sp15 = st.slots[k[15]].spec;
    const auto &sp16 = st.slots[k[16]].spec;

    if (!is_col_bcast_vec4(sp0, HE_DIV, st.slots[s_dn].data, st.slots[k[0]].data) ||
        sp0.dims[0] != rows || sp0.dims[1] != cols || st.eff_a[k[0]] != s_dn) {
        return false;
    }
    const uint64_t dev_slot = st.eff_b[k[0]];
    if (!st.is_external(dev_slot, i)) return false;
    if (!is_col_bcast_vec4(sp1, HE_DIV, st.slots[norm_slot].data, st.slots[k[1]].data) ||
        sp1.dims[0] != rows || sp1.dims[1] != cols ||
        st.eff_a[k[1]] != norm_slot || st.eff_b[k[1]] != dev_slot) {
        return false;
    }
    if (!is_flat_op(sp2, HE_MUL, total) ||
        !((st.eff_a[k[2]] == s_dn && st.eff_b[k[2]] == k[1]) ||
          (st.eff_a[k[2]] == k[1] && st.eff_b[k[2]] == s_dn))) {
        return false;
    }
    if (!is_flat_op(sp3, HE_NEG, total) || st.eff_a[k[3]] != k[2]) return false;
    if (sp4.op != HE_SUM || st.eff_a[k[4]] != k[3] ||
        sp4.count != rows || sp4.cols != cols || sp4.inner != 1) {
        return false;
    }
    if (!is_flat_op(sp5, HE_ADD, rows) ||
        st.eff_a[k[5]] != dev_slot || st.eff_b[k[5]] != dev_slot) {
        return false;
    }
    if (!is_flat_op(sp6, HE_DIV, rows) ||
        st.eff_a[k[6]] != k[4] || st.eff_b[k[6]] != k[5]) {
        return false;
    }
    if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6]) return false;
    const uint64_t scale1_slot = st.eff_b[k[7]];
    if (scale1_slot >= i && st.slots[scale1_slot].spec.op != HE_LEAF) return false;
    if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
        sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) {
        return false;
    }
    if (!is_flat_op(sp9, HE_ADD, total) || st.eff_a[k[9]] != st.eff_b[k[9]]) return false;
    const uint64_t centered_slot = st.eff_a[k[9]];
    const auto &sp_norm = st.slots[norm_slot].spec;
    if (sp_norm.op != HE_DIV || sp_norm.rank != 2 ||
        sp_norm.dims[0] != rows || sp_norm.dims[1] != cols ||
        sp_norm.left[0] != cols || sp_norm.left[1] != 1 ||
        sp_norm.right[0] != 1 || sp_norm.right[1] != 0 ||
        st.eff_a[norm_slot] != centered_slot || st.eff_b[norm_slot] != dev_slot) {
        return false;
    }
    const auto &sp_cent = st.slots[centered_slot].spec;
    if (sp_cent.op != HE_SUB || sp_cent.rank != 2 ||
        sp_cent.dims[0] != rows || sp_cent.dims[1] != cols ||
        sp_cent.left[0] != cols || sp_cent.left[1] != 1 ||
        sp_cent.right[0] != 1 || sp_cent.right[1] != 0) {
        return false;
    }
    const uint64_t orig_x_slot = st.eff_a[centered_slot];
    const uint64_t orig_mean_slot = st.eff_b[centered_slot];
    const auto &sp_mean = st.slots[orig_mean_slot].spec;
    if (sp_mean.op != HE_MEAN || st.eff_a[orig_mean_slot] != orig_x_slot ||
        sp_mean.count != rows || sp_mean.cols != cols || sp_mean.inner != 1 ||
        !st.f32_op[norm_slot] || !st.f32_op[centered_slot] || !st.f32_op[orig_mean_slot]) {
        return false;
    }
    if (!is_flat_op(sp10, HE_MUL, total) ||
        !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
          (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) {
        return false;
    }
    if (!is_flat_op(sp11, HE_ADD, total) ||
        !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
          (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) {
        return false;
    }
    if (!is_flat_op(sp12, HE_NEG, total) || st.eff_a[k[12]] != k[11]) return false;
    if (sp13.op != HE_SUM || st.eff_a[k[13]] != k[12] ||
        sp13.count != rows || sp13.cols != cols || sp13.inner != 1) {
        return false;
    }
    if (!is_right_scalar_op(sp14, HE_MUL, rows) || st.eff_a[k[14]] != k[13]) return false;
    const uint64_t scale2_slot = st.eff_b[k[14]];
    if (scale2_slot >= i && st.slots[scale2_slot].spec.op != HE_LEAF) return false;
    if (sp15.op != HE_GATHER || sp15.rank != 2 || sp15.dims[0] != rows || sp15.dims[1] != cols ||
        sp15.left[0] != 1 || sp15.left[1] != 0 || st.eff_a[k[15]] != k[14]) {
        return false;
    }
    if (!is_flat_op(sp16, HE_ADD, total) ||
        !((st.eff_a[k[16]] == k[11] && st.eff_b[k[16]] == k[15]) ||
          (st.eff_a[k[16]] == k[15] && st.eff_b[k[16]] == k[11]))) {
        return false;
    }

    const uint64_t end_slot = k[16];
    for (size_t j = 0; j + 1 < db_chain.size(); ++j)
        if (!st.dead_after(db_chain[j], end_slot)) return false;
    for (size_t j = 0; j + 1 < dg_chain.size(); ++j)
        if (!st.dead_after(dg_chain[j], end_slot)) return false;
    if (!st.dead_after(s_dn, end_slot) || !st.dead_after(s_dyn, end_slot)) return false;
    for (unsigned j = 0; j < 16; ++j)
        if (!st.dead_after(k[j], end_slot)) return false;

    const float *pdy = st.slots[dy_slot].data;
    const float *pnorm = st.slots[norm_slot].data;
    const float *pdev = st.slots[dev_slot].data;
    const float *pgam = st.slots[gamma_slot].data;
    const float *ps1 = st.slots[scale1_slot].data;
    const float *ps2 = st.slots[scale2_slot].data;
    float *pdb = st.slots[last_db].data;
    float *pdg = st.slots[last_dg].data;
    float *pdx = st.slots[k[16]].data;
    if (!rocm_dev::aligned16(pdy) || !rocm_dev::aligned16(pnorm) || !rocm_dev::aligned16(pgam) ||
        !rocm_dev::aligned16(pdb) || !rocm_dev::aligned16(pdg) || !rocm_dev::aligned16(pdx)) {
        return false;
    }

    for (size_t j = 0; j + 1 < db_chain.size(); ++j) st.elided_slots[db_chain[j]] = 1;
    for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
    st.elided_slots[s_dn] = 1;
    st.elided_slots[s_dyn] = 1;
    for (unsigned j = 0; j < 16; ++j) st.elided_slots[k[j]] = 1;

    int rc = rocm_dev::launch_layernorm_bwd_dgb_vec4(st.stream, rows, cols >> 2, pdy, pnorm, pdg, pdb);
    if (rc == HE_OK) {
        rc = rocm_dev::launch_layernorm_bwd_dx_vec4(st.stream, rows, cols, pdy, pnorm, pdev, pgam,
                                                    pdx, ps1, ps2);
    }
    st.error = rc;
    i = end_slot + 1;
    return true;
}

inline bool try_fuse_norm_affine(RocmScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    const uint64_t x_slot = st.eff_a[i];
    const uint64_t std_slot = st.eff_b[i];
    if (!is_col_bcast_vec4(s, HE_DIV, st.slots[x_slot].data, st.slots[i].data)) return false;
    const uint64_t n1 = st.next_op(i + 1);
    const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
    if (n2 >= st.count || st.eff_a[n1] != i || st.eff_a[n2] != n1 ||
        st.slots[n1].spec.dims[0] != s.dims[0] || st.slots[n1].spec.dims[1] != s.dims[1] ||
        st.slots[n2].spec.dims[0] != s.dims[0] || st.slots[n2].spec.dims[1] != s.dims[1]) {
        return false;
    }
    const uint64_t g_slot = st.eff_b[n1];
    const uint64_t b_slot = st.eff_b[n2];
    if (!st.is_external(g_slot, i) || !st.is_external(b_slot, i)) return false;
    if (!is_row_bcast_vec4(st.slots[n1].spec, HE_MUL, st.slots[i].data,
                           st.slots[g_slot].data, st.slots[n1].data) ||
        !is_row_bcast_vec4(st.slots[n2].spec, HE_ADD, st.slots[n1].data,
                           st.slots[b_slot].data, st.slots[n2].data)) {
        return false;
    }
    const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
    float *on = st.elide_if_dead(i, n2) ? nullptr : st.slots[i].data;
    float *os = st.elide_if_dead(n1, n2) ? nullptr : st.slots[n1].data;
    dim3 grid, block;
    rocm_dev::make_grid2d(rows, quads, grid, block);
    rocm_dev::norm_affine_vec4_kernel<<<grid, block, 0, st.stream>>>(
        rows, quads, st.slots[x_slot].data, st.slots[std_slot].data,
        st.slots[g_slot].data, st.slots[b_slot].data, on, os, st.slots[n2].data);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = n2 + 1;
    return true;
}

inline bool try_fuse_rmsnorm_full(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (!is_flat_op(s0, HE_SQUARE, s0.count)) return false;
    const uint64_t x_slot = st.eff_a[i];
    if (!rocm_dev::aligned16(st.slots[x_slot].data)) return false;

    uint64_t idx[6];
    idx[0] = i;
    for (unsigned k = 1; k < 6; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const auto &s1 = st.slots[idx[1]].spec;
    const auto &s2 = st.slots[idx[2]].spec;
    const auto &s3 = st.slots[idx[3]].spec;
    const auto &s4 = st.slots[idx[4]].spec;
    const auto &s5 = st.slots[idx[5]].spec;

    if (s1.op != HE_MEAN || st.eff_a[idx[1]] != idx[0] || s1.inner != 1 ||
        (s1.cols & 3ULL) != 0ULL || s1.cols < 4ULL || s1.cols > 4096ULL) {
        return false;
    }
    const uint64_t rows = s1.count, cols = s1.cols, total = rows * cols;
    if (s0.count != total) return false;
    if (!is_right_scalar_op(s2, HE_ADD, rows) || st.eff_a[idx[2]] != idx[1] ||
        !st.is_external(st.eff_b[idx[2]], i)) return false;
    if (!is_flat_op(s3, HE_RSQRT, rows) || st.eff_a[idx[3]] != idx[2]) return false;
    const bool mul_x_ok =
        (rows == 1 ? is_right_scalar_op(s4, HE_MUL, total)
                   : is_col_bcast_vec4(s4, HE_MUL, st.slots[x_slot].data, st.slots[idx[4]].data) &&
                         s4.dims[0] == rows && s4.dims[1] == cols) &&
        st.eff_a[idx[4]] == x_slot && st.eff_b[idx[4]] == idx[3];
    if (!mul_x_ok) return false;
    if (!is_row_bcast_2d(s5, HE_MUL, rows, cols) || st.eff_a[idx[5]] != idx[4] ||
        !st.is_external(st.eff_b[idx[5]], i)) return false;

    const float *x_ptr = st.slots[x_slot].data;
    const float *eps_ptr = st.slots[st.eff_b[idx[2]]].data;
    const float *scale_ptr = st.slots[st.eff_b[idx[5]]].data;
    float *sq_out = st.dead_after(idx[0], idx[5]) ? nullptr : st.slots[idx[0]].data;
    float *mean_sq_out = st.dead_after(idx[1], idx[5]) ? nullptr : st.slots[idx[1]].data;
    float *stab_out = st.dead_after(idx[2], idx[5]) ? nullptr : st.slots[idx[2]].data;
    float *inv_rms_out = st.dead_after(idx[3], idx[5]) ? nullptr : st.slots[idx[3]].data;
    float *norm_out = st.dead_after(idx[4], idx[5]) ? nullptr : st.slots[idx[4]].data;
    float *out = st.slots[idx[5]].data;

    if (!rocm_dev::aligned16(scale_ptr) || !rocm_dev::aligned16(out) ||
        (sq_out && !rocm_dev::aligned16(sq_out)) ||
        (norm_out && !rocm_dev::aligned16(norm_out))) {
        return false;
    }
    for (unsigned k = 0; k < 5; ++k) st.elide_if_dead(idx[k], idx[5]);

    st.error = rocm_dev::launch_rmsnorm_full_vec4(
        st.stream, rows, cols, x_ptr, nullptr, eps_ptr, scale_ptr, nullptr,
        sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
    i = idx[5] + 1;
    return true;
}

inline bool try_fuse_rmsnorm_bwd(RocmScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s_dn = st.slots[i].spec;
    if (s_dn.op != HE_MUL || s_dn.rank != 2 || s_dn.left[0] != s_dn.dims[1] ||
        s_dn.left[1] != 1 || s_dn.right[0] != 0 || s_dn.right[1] != 1) {
        return false;
    }
    const uint64_t rows = s_dn.dims[0], cols = s_dn.dims[1], total = rows * cols;
    if (rows < 2 || cols < 4 || cols > 4096 || (cols & 3ULL) != 0ULL) return false;
    const uint64_t dy_slot = st.eff_a[i];
    const uint64_t scale_slot = st.eff_b[i];

    const uint64_t s_dyn = st.next_op(i + 1);
    uint64_t norm_slot = 0, last_dg = 0;
    std::vector<uint64_t> dg_chain;
    if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg) ||
        !st.is_external(norm_slot, i)) {
        return false;
    }

    uint64_t k[12];
    uint64_t cur = st.next_op(last_dg + 1);
    for (unsigned j = 0; j < 12; ++j) {
        if (cur >= st.count) return false;
        k[j] = cur;
        cur = st.next_op(cur + 1);
    }
    const auto &sp0 = st.slots[k[0]].spec;
    const auto &sp1 = st.slots[k[1]].spec;
    const auto &sp2 = st.slots[k[2]].spec;
    const auto &sp3 = st.slots[k[3]].spec;
    const auto &sp4 = st.slots[k[4]].spec;
    const auto &sp5 = st.slots[k[5]].spec;
    const auto &sp6 = st.slots[k[6]].spec;
    const auto &sp7 = st.slots[k[7]].spec;
    const auto &sp8 = st.slots[k[8]].spec;
    const auto &sp9 = st.slots[k[9]].spec;
    const auto &sp10 = st.slots[k[10]].spec;
    const auto &sp11 = st.slots[k[11]].spec;

    if (!is_col_bcast_vec4(sp0, HE_MUL, st.slots[i].data, st.slots[k[0]].data) ||
        sp0.dims[0] != rows || sp0.dims[1] != cols || st.eff_a[k[0]] != i) {
        return false;
    }
    const uint64_t inv_rms_slot = st.eff_b[k[0]];
    if (!st.is_external(inv_rms_slot, i)) return false;
    if (!is_flat_op(sp1, HE_MUL, total)) return false;
    uint64_t x_slot = 0;
    if (st.eff_a[k[1]] == i) x_slot = st.eff_b[k[1]];
    else if (st.eff_b[k[1]] == i) x_slot = st.eff_a[k[1]];
    else return false;
    if (!st.is_external(x_slot, i)) return false;

    const auto &sp_norm = st.slots[norm_slot].spec;
    if (sp_norm.op != HE_MUL || sp_norm.rank != 2 ||
        sp_norm.dims[0] != rows || sp_norm.dims[1] != cols ||
        sp_norm.left[0] != cols || sp_norm.left[1] != 1 ||
        sp_norm.right[0] != 1 || sp_norm.right[1] != 0 || !st.f32_op[norm_slot] ||
        st.eff_a[norm_slot] != x_slot || st.eff_b[norm_slot] != inv_rms_slot) {
        return false;
    }
    if (sp2.op != HE_SUM || st.eff_a[k[2]] != k[1] ||
        sp2.count != rows || sp2.cols != cols || sp2.inner != 1) {
        return false;
    }
    if (!is_flat_op(sp3, HE_SQUARE, rows) || st.eff_a[k[3]] != inv_rms_slot) return false;
    if (!is_flat_op(sp4, HE_MUL, rows) ||
        !((st.eff_a[k[4]] == k[3] && st.eff_b[k[4]] == inv_rms_slot) ||
          (st.eff_a[k[4]] == inv_rms_slot && st.eff_b[k[4]] == k[3]))) {
        return false;
    }
    if (!is_right_scalar_op(sp5, HE_MUL, rows) || st.eff_a[k[5]] != k[4]) return false;
    const uint64_t coeff1_slot = st.eff_b[k[5]];
    if (coeff1_slot >= i && st.slots[coeff1_slot].spec.op != HE_LEAF) return false;
    if (!is_flat_op(sp6, HE_MUL, rows) ||
        !((st.eff_a[k[6]] == k[2] && st.eff_b[k[6]] == k[5]) ||
          (st.eff_a[k[6]] == k[5] && st.eff_b[k[6]] == k[2]))) {
        return false;
    }
    if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6]) return false;
    const uint64_t coeff2_slot = st.eff_b[k[7]];
    if (coeff2_slot >= i && st.slots[coeff2_slot].spec.op != HE_LEAF) return false;
    if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
        sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) {
        return false;
    }
    if (!is_flat_op(sp9, HE_ADD, total) ||
        st.eff_a[k[9]] != x_slot || st.eff_b[k[9]] != x_slot) {
        return false;
    }
    if (!is_flat_op(sp10, HE_MUL, total) ||
        !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
          (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) {
        return false;
    }
    if (!is_flat_op(sp11, HE_ADD, total) ||
        !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
          (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) {
        return false;
    }

    const uint64_t end_slot = k[11];
    for (size_t j = 0; j + 1 < dg_chain.size(); ++j)
        if (!st.dead_after(dg_chain[j], end_slot)) return false;
    if (!st.dead_after(i, end_slot) || !st.dead_after(s_dyn, end_slot)) return false;
    for (unsigned j = 0; j < 11; ++j)
        if (!st.dead_after(k[j], end_slot)) return false;

    const float *pdy = st.slots[dy_slot].data;
    const float *pnorm = st.slots[norm_slot].data;
    const float *pinv = st.slots[inv_rms_slot].data;
    const float *pgam = st.slots[scale_slot].data;
    const float *pc1 = st.slots[coeff1_slot].data;
    const float *pc2 = st.slots[coeff2_slot].data;
    float *pdg = st.slots[last_dg].data;
    float *pdx = st.slots[k[11]].data;
    if (!rocm_dev::aligned16(pdy) || !rocm_dev::aligned16(pnorm) || !rocm_dev::aligned16(pgam) ||
        !rocm_dev::aligned16(pdg) || !rocm_dev::aligned16(pdx)) {
        return false;
    }

    for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
    st.elided_slots[i] = 1;
    st.elided_slots[s_dyn] = 1;
    for (unsigned j = 0; j < 11; ++j) st.elided_slots[k[j]] = 1;

    int rc = rocm_dev::launch_layernorm_bwd_dgb_vec4(st.stream, rows, cols >> 2, pdy, pnorm, pdg, nullptr);
    if (rc == HE_OK) {
        rc = rocm_dev::launch_rmsnorm_bwd_dx_vec4(st.stream, rows, cols, pdy, pnorm, pinv, pgam,
                                                  pdx, pc1, pc2);
    }
    st.error = rc;
    i = end_slot + 1;
    return true;
}

inline bool try_fuse_scale_mask_softmax(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_MUL || s0.rank != 1 || s0.left[0] != 1 || s0.right[0] != 0) return false;
    const uint64_t x_slot = st.eff_a[i];
    const uint64_t scale_slot = st.eff_b[i];
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;

    const auto &s1 = st.slots[n1].spec;
    bool has_mask = false;
    uint64_t mask_slot = 0, mask_rows = 1;
    uint64_t ls_slot = n1, exp_slot = 0;

    if (s1.op == HE_ADD && st.eff_a[n1] == i && s1.count == s0.count) {
        const uint64_t n2 = st.next_op(n1 + 1);
        const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
        if (n3 >= st.count) return false;
        const auto &s2 = st.slots[n2].spec;
        const auto &s3 = st.slots[n3].spec;
        if (s2.op != HE_LOG_SOFTMAX || st.eff_a[n2] != n1 || s2.inner != 1 ||
            s3.op != HE_EXP || st.eff_a[n3] != n2) {
            return false;
        }
        const uint64_t rows = s2.count / s2.cols;
        const uint64_t n1_b = st.eff_b[n1];
        if (is_row_bcast_vec4(s1, HE_ADD, st.slots[i].data, st.slots[n1_b].data, st.slots[n1].data) &&
            s1.dims[1] % s2.cols == 0) {
            mask_rows = s1.dims[1] / s2.cols;
        } else if (is_flat_op(s1, HE_ADD, s0.count)) {
            mask_rows = rows;
        } else {
            return false;
        }
        has_mask = true;
        mask_slot = n1_b;
        if (!st.is_external(mask_slot, i)) return false;
        ls_slot = n2;
        exp_slot = n3;
    } else if (s1.op == HE_LOG_SOFTMAX && st.eff_a[n1] == i && s1.inner == 1) {
        const uint64_t n2 = st.next_op(n1 + 1);
        if (n2 >= st.count || st.slots[n2].spec.op != HE_EXP || st.eff_a[n2] != n1) {
            return false;
        }
        ls_slot = n1;
        exp_slot = n2;
    } else {
        return false;
    }

    const auto &ls = st.slots[ls_slot].spec;
    const uint64_t cols = ls.cols;
    const uint64_t rows = ls.count / cols;
    const float *x_ptr = st.slots[x_slot].data;
    const float *sc_ptr = st.slots[scale_slot].data;
    const float *mask_ptr = has_mask ? st.slots[mask_slot].data : nullptr;
    float *os = st.dead_after(i, exp_slot) ? nullptr : st.slots[i].data;
    float *om = has_mask ? (st.dead_after(n1, exp_slot) ? nullptr : st.slots[n1].data) : nullptr;
    float *ol = st.dead_after(ls_slot, exp_slot) ? nullptr : st.slots[ls_slot].data;
    float *oe = st.slots[exp_slot].data;
    if (!rocm_dev::can_softmax_vec4(cols, x_ptr, mask_ptr, os, om, ol, oe)) return false;

    st.elide_if_dead(i, exp_slot);
    if (has_mask) st.elide_if_dead(n1, exp_slot);
    st.elide_if_dead(ls_slot, exp_slot);

    st.error = rocm_dev::launch_softmax_vec4(
        st.stream, rows, cols, x_ptr, sc_ptr, mask_ptr, mask_rows, os, om, ol, oe);
    i = exp_slot + 1;
    return true;
}

inline bool try_fuse_softmax(RocmScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (s.op != HE_LOG_SOFTMAX || s.inner != 1) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.slots[n1].spec.op != HE_EXP || st.eff_a[n1] != i) return false;

    const uint64_t x_slot = st.eff_a[i];
    const uint64_t rows = s.count / s.cols;
    const float *x_ptr = st.slots[x_slot].data;
    float *log_dst = st.dead_after(i, n1) ? nullptr : st.slots[i].data;
    float *exp_dst = st.slots[n1].data;

    if (rocm_dev::can_softmax_vec4(s.cols, x_ptr, nullptr, nullptr, nullptr, log_dst, exp_dst)) {
        st.elide_if_dead(i, n1);
        st.error = rocm_dev::launch_softmax_vec4(
            st.stream, rows, s.cols, x_ptr, nullptr, nullptr, 1ULL,
            nullptr, nullptr, log_dst, exp_dst);
        i = n1 + 1;
        return true;
    }

    const unsigned threads = rocm_dev::norm_block_threads(s.cols);
    if (s.cols > 8ULL * threads) return false;
    st.elide_if_dead(i, n1);
    st.error = rocm_dev::launch_log_softmax_reg(st.stream, s, rows, threads, x_ptr, log_dst, exp_dst);
    i = n1 + 1;
    return true;
}

inline bool try_fuse_softmax_bwd(RocmScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_flat_op(s0, HE_MUL, n)) return false;

    const uint64_t n1 = st.next_op(i + 1);
    const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
    const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
    if (n3 >= st.count) return false;

    const auto &s1 = st.slots[n1].spec;
    const auto &s2 = st.slots[n2].spec;
    const auto &s3 = st.slots[n3].spec;
    if (s1.op != HE_SUM || st.eff_a[n1] != i || s1.inner != 1 || (s1.cols & 3ULL) != 0ULL ||
        s1.cols < 4ULL || s1.cols > 4096ULL || s1.count * s1.cols != n) {
        return false;
    }
    const uint64_t rows = s1.count, cols = s1.cols;
    const uint64_t s2a = st.eff_a[n2], s2b = st.eff_b[n2];
    const bool s2_ok =
        (rows == 1 ? is_right_scalar_op(s2, HE_MUL, n)
                   : is_col_bcast_vec4(s2, HE_MUL, st.slots[s2a].data, st.slots[n2].data) &&
                         s2.dims[0] == rows && s2.dims[1] == cols) &&
        s2b == n1;
    if (!s2_ok) return false;

    uint64_t dp_slot = 0, probs_slot = s2a;
    if (st.eff_a[i] == probs_slot) dp_slot = st.eff_b[i];
    else if (st.eff_b[i] == probs_slot) dp_slot = st.eff_a[i];
    else return false;

    if (!is_flat_op(s3, HE_SUB, n) || st.eff_a[n3] != i || st.eff_b[n3] != n2) return false;

    uint64_t end_slot = n3;
    bool has_scale = false;
    uint64_t scale_slot = 0;
    const uint64_t n4 = st.next_op(n3 + 1);
    if (n4 < st.count && is_right_scalar_op(st.slots[n4].spec, HE_MUL, n) &&
        st.eff_a[n4] == n3 && st.is_external(st.eff_b[n4], i) && st.dead_after(n3, n4)) {
        has_scale = true;
        scale_slot = st.eff_b[n4];
        end_slot = n4;
    }
    if (!st.dead_after(i, end_slot) || !st.dead_after(n1, end_slot) || !st.dead_after(n2, end_slot)) {
        return false;
    }

    const float *pdp = st.slots[dp_slot].data;
    const float *pprobs = st.slots[probs_slot].data;
    const float *psc = has_scale ? st.slots[scale_slot].data : nullptr;
    float *out = st.slots[end_slot].data;
    if (!rocm_dev::aligned16(pdp) || !rocm_dev::aligned16(pprobs) || !rocm_dev::aligned16(out)) {
        return false;
    }

    st.elided_slots[i] = 1;
    st.elided_slots[n1] = 1;
    st.elided_slots[n2] = 1;
    if (has_scale) st.elided_slots[n3] = 1;

    st.error = rocm_dev::launch_softmax_bwd_vec4(st.stream, rows, cols, pdp, pprobs, psc, out);
    i = end_slot + 1;
    return true;
}

// Fuse adjacent silu(gate) * up (including live silu_out during training).
inline bool try_fuse_swiglu(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (!is_flat_op(s0, HE_SILU, s0.count)) return false;
    const uint64_t n = s0.count;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    if (!is_flat_op(s1, HE_MUL, n)) return false;
    uint64_t up_slot = 0;
    if (st.eff_a[n1] == i && st.eff_b[n1] != i) up_slot = st.eff_b[n1];
    else if (st.eff_b[n1] == i && st.eff_a[n1] != i) up_slot = st.eff_a[n1];
    else return false;
    if (!st.is_external(up_slot, i)) return false;

    const float *pg = st.slots[st.eff_a[i]].data;
    const float *pu = st.slots[up_slot].data;
    float *silu_out = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *po = st.slots[n1].data;
    const bool vec4 = n >= 4ULL && rocm_dev::aligned16(pg) && rocm_dev::aligned16(pu) &&
                      rocm_dev::aligned16(po) && (!silu_out || rocm_dev::aligned16(silu_out));
    rocm_dev::swiglu_kernel<<<rocm_dev::vec4_grid(n, vec4), rocm_dev::kBlockSize, 0, st.stream>>>(
        n, pg, pu, silu_out, po);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = n1 + 1;
    return true;
}

inline bool try_fuse_bias_act(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    const uint64_t a_slot = st.eff_a[i];
    const uint64_t b_slot = st.eff_b[i];
    uint64_t rows = 0, quads = 0;
    if (is_row_bcast_vec4(s0, HE_ADD, st.slots[a_slot].data, st.slots[b_slot].data, st.slots[i].data)) {
        rows = s0.dims[0];
        quads = s0.dims[1] >> 2;
    } else if (is_flat_op(s0, HE_ADD, s0.count) && s0.count >= 4ULL && (s0.count & 3ULL) == 0ULL &&
               rocm_dev::aligned16(st.slots[a_slot].data) &&
               rocm_dev::aligned16(st.slots[b_slot].data)) {
        rows = 1ULL;
        quads = s0.count >> 2;
    } else {
        return false;
    }
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    if (s1.rank != 0 || s1.count != s0.count || st.eff_a[n1] != i) return false;
    if (s1.op != HE_RELU && s1.op != HE_GELU && s1.op != HE_SILU &&
        s1.op != HE_TANH && s1.op != HE_SIGMOID) {
        return false;
    }
    float *mid = st.dead_after(i, n1) ? nullptr : st.slots[i].data;
    float *out = st.slots[n1].data;
    if (!rocm_dev::aligned16(out) || (mid && !rocm_dev::aligned16(mid))) return false;
    st.elide_if_dead(i, n1);
    st.error = rocm_dev::launch_bias_act_vec4(
        st.stream, s1.op, rows, quads, st.slots[a_slot].data, st.slots[b_slot].data, mid, out);
    i = n1 + 1;
    return true;
}

inline bool try_fuse_broadcast_unary(RocmScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (!is_basic_binary_op(s.op) || s.rank != 2 ||
        s.left[0] != s.dims[1] || s.left[1] != 1 || (s.dims[1] & 3ULL) != 0ULL) {
        return false;
    }
    const uint64_t a_slot = st.eff_a[i];
    const uint64_t b_slot = st.eff_b[i];
    if (!rocm_dev::aligned16(st.slots[a_slot].data)) return false;
    const bool row_bc = s.right[0] == 0 && s.right[1] == 1 &&
                        rocm_dev::aligned16(st.slots[b_slot].data);
    const bool col_bc = s.right[0] == 1 && s.right[1] == 0;
    if (!row_bc && !col_bc) return false;

    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    if (!is_basic_unary_op(s1.op) || s1.rank != 0 || s1.count != s.count || st.eff_a[n1] != i) {
        return false;
    }
    float *mid = st.dead_after(i, n1) ? nullptr : st.slots[i].data;
    float *out = st.slots[n1].data;
    if (!rocm_dev::aligned16(out) || (mid && !rocm_dev::aligned16(mid))) return false;
    st.elide_if_dead(i, n1);

    const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
    dim3 grid, block;
    rocm_dev::make_grid2d(rows, quads, grid, block, col_bc ? 1u : 4u);
    rocm_dev::broadcast2d_unary_vec4_kernel<<<grid, block, 0, st.stream>>>(
        s.op, s1.op, rows, quads, col_bc,
        st.slots[a_slot].data, st.slots[b_slot].data, mid, out);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = n1 + 1;
    return true;
}

inline bool try_fuse_relu_bwd(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_flat_op(s0, HE_POSITIVE, n)) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    if (!is_flat_op(s1, HE_MUL, n)) return false;
    uint64_t dy_slot = 0;
    if (st.eff_a[n1] == i && st.eff_b[n1] != i) dy_slot = st.eff_b[n1];
    else if (st.eff_b[n1] == i && st.eff_a[n1] != i) dy_slot = st.eff_a[n1];
    else return false;
    if (!st.is_external(dy_slot, i)) return false;

    const float *pdy = st.slots[dy_slot].data;
    const float *pact = st.slots[st.eff_a[i]].data;
    float *mask_out = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *pdx = st.slots[n1].data;
    const bool vec4 = n >= 4ULL && rocm_dev::aligned16(pdy) && rocm_dev::aligned16(pact) &&
                      rocm_dev::aligned16(pdx) && (!mask_out || rocm_dev::aligned16(mask_out));
    rocm_dev::relu_bwd_kernel<<<rocm_dev::vec4_grid(n, vec4), rocm_dev::kBlockSize, 0, st.stream>>>(
        n, pdy, pact, mask_out, pdx);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = n1 + 1;
    return true;
}

inline bool try_fuse_chained_reduce(RocmScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s0 = st.slots[i].spec;
    if ((s0.op != HE_SUM && s0.op != HE_MEAN) || s0.count != s0.inner) return false;
    std::vector<uint64_t> chain;
    uint64_t total_cols = 0;
    const uint64_t last = collect_leading_reduce_chain(st, i, s0.op, true, chain, total_cols);
    if (chain.size() < 2) return false;

    const uint64_t x_slot = st.eff_a[i];
    const uint64_t out_inner = st.slots[last].spec.inner;
    if (st.slots[x_slot].spec.count != total_cols * out_inner) return false;
    for (size_t k = 0; k + 1 < chain.size(); ++k) st.elided_slots[chain[k]] = 1;

    const float *px = st.slots[x_slot].data;
    float *pout = st.slots[last].data;
    const bool is_mean = (s0.op == HE_MEAN);
    if (out_inner > 1ULL && (out_inner & 3ULL) == 0ULL &&
        rocm_dev::aligned16(px) && rocm_dev::aligned16(pout)) {
        st.error = rocm_dev::launch_reduce_col_vec4(
            st.stream, 1ULL, total_cols, out_inner >> 2, is_mean, px, pout);
    } else if (out_inner >= 8ULL) {
        const dim3 block(32u, 8u);
        const dim3 grid(rocm_dev::grid_size((out_inner + 31ULL) / 32ULL), 1u);
        rocm_dev::reduce_col_scalar_kernel<<<grid, block, 0, st.stream>>>(
            1ULL, total_cols, out_inner, is_mean, px, pout);
        st.error = rocm_dev::hip_status(hipGetLastError());
    } else if (out_inner == 1ULL && total_cols >= 8192ULL && st.reduce_scratch != nullptr) {
        uint64_t parts = (total_cols + 2047ULL) / 2048ULL;
        if (parts > rocm_dev::kMaxReduceParts) parts = rocm_dev::kMaxReduceParts;
        const dim3 pgrid(static_cast<unsigned>(parts), 1u, 1u);
        rocm_dev::reduce_part_kernel<<<pgrid, rocm_dev::kBlockSize, 0, st.stream>>>(
            px, st.reduce_scratch, total_cols, parts);
        int rc = rocm_dev::hip_status(hipGetLastError());
        if (rc == HE_OK) {
            rocm_dev::reduce_finish_kernel<<<1u, rocm_dev::kBlockSize, 0, st.stream>>>(
                st.reduce_scratch, pout, parts, total_cols, is_mean);
            rc = rocm_dev::hip_status(hipGetLastError());
        }
        st.error = rc;
    } else {
        HemeSpec fused = st.slots[last].spec;
        fused.cols = total_cols;
        fused.inner = out_inner;
        fused.count = out_inner;
        rocm_dev::reduce_sum_mean_kernel<<<rocm_dev::grid_size(out_inner), rocm_dev::kBlockSize, 0, st.stream>>>(
            fused, px, pout);
        st.error = rocm_dev::hip_status(hipGetLastError());
    }
    i = last + 1;
    return true;
}

inline bool try_fuse_flat_pair(RocmScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (n < 16ULL || s0.rank != 0) return false;
    const bool s0_un = is_basic_unary_op(s0.op);
    const bool s0_bin = is_basic_binary_op(s0.op);
    if (!s0_un && !s0_bin) return false;

    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || !st.dead_after(i, n1)) return false;
    const auto &s1 = st.slots[n1].spec;
    if (s1.count != n) return false;

    uint8_t mode = 255u;
    uint64_t a_slot = st.eff_a[i], b_slot = 0, c_slot = 0;
    if (s0_bin && s1.rank == 0 && is_basic_unary_op(s1.op) && st.eff_a[n1] == i) {
        mode = 0u;
        b_slot = st.eff_b[i];
    } else if (s0_un && s1.rank == 0 && is_basic_binary_op(s1.op)) {
        if (st.eff_a[n1] == i && st.eff_b[n1] != i && st.is_external(st.eff_b[n1], i)) {
            mode = 1u;
            b_slot = st.eff_b[n1];
        } else if (st.eff_b[n1] == i && st.eff_a[n1] != i && st.is_external(st.eff_a[n1], i)) {
            mode = 2u;
            b_slot = st.eff_a[n1];
        }
    } else if (s0_bin && s1.rank == 0 && is_basic_binary_op(s1.op)) {
        b_slot = st.eff_b[i];
        if (st.eff_a[n1] == i && st.eff_b[n1] != i && st.is_external(st.eff_b[n1], i)) {
            mode = 3u;
            c_slot = st.eff_b[n1];
        } else if (st.eff_b[n1] == i && st.eff_a[n1] != i && st.is_external(st.eff_a[n1], i)) {
            mode = 4u;
            c_slot = st.eff_a[n1];
        }
    } else if (s0_bin && is_basic_binary_op(s1.op) && is_right_scalar_op(s1, s1.op, n) &&
               st.eff_a[n1] == i && st.is_external(st.eff_b[n1], i)) {
        mode = 5u;
        b_slot = st.eff_b[i];
        c_slot = st.eff_b[n1];
    }
    if (mode == 255u) return false;
    st.elided_slots[i] = 1;

    const float *pa = st.slots[a_slot].data;
    const float *pb = st.slots[b_slot].data;
    const float *pc = mode >= 3u ? st.slots[c_slot].data : nullptr;
    float *pout = st.slots[n1].data;
    const bool need_c = (mode == 3u || mode == 4u);
    const bool vec4 = rocm_dev::aligned16(pa) && rocm_dev::aligned16(pb) &&
                      rocm_dev::aligned16(pout) && (!need_c || rocm_dev::aligned16(pc));
    rocm_dev::flat_pair_kernel<<<rocm_dev::vec4_grid(n, vec4), rocm_dev::kBlockSize, 0, st.stream>>>(
        mode, s0.op, s1.op, n, pa, pb, pc, pout);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = n1 + 1;
    return true;
}

// --- Fused Optimizer Matchers ---

inline bool match_descend_tail(const RocmScheduleState &st, uint64_t match_start,
                               uint64_t start_pos, uint64_t n,
                               uint64_t dir_slot, uint64_t &w_in, uint64_t &w_out,
                               uint64_t &lr_slot, bool &has_wd, uint64_t &wd_slot,
                               uint64_t tail_slots[4], unsigned &tail_len) {
    const uint64_t t0 = start_pos;
    if (t0 >= st.count) return false;
    const uint64_t t1 = st.next_op(t0 + 1);
    if (t1 >= st.count) return false;
    const auto &o0 = st.slots[t0].spec;
    const auto &o1 = st.slots[t1].spec;
    if (is_right_scalar_op(o0, HE_MUL, n) && st.eff_a[t0] == dir_slot &&
        st.is_external(st.eff_b[t0], match_start) &&
        is_flat_op(o1, HE_SUB, n) && st.eff_b[t1] == t0 &&
        st.is_external(st.eff_a[t1], match_start)) {
        w_in = st.eff_a[t1];
        w_out = t1;
        lr_slot = st.eff_b[t0];
        has_wd = false;
        wd_slot = 0;
        tail_slots[0] = t0;
        tail_slots[1] = t1;
        tail_len = 2;
        return true;
    }
    const uint64_t t2 = st.next_op(t1 + 1);
    const uint64_t t3 = t2 < st.count ? st.next_op(t2 + 1) : st.count;
    if (t3 >= st.count) return false;
    const auto &o2 = st.slots[t2].spec;
    const auto &o3 = st.slots[t3].spec;
    if (is_right_scalar_op(o0, HE_MUL, n) &&
        st.is_external(st.eff_a[t0], match_start) && st.is_external(st.eff_b[t0], match_start) &&
        is_flat_op(o1, HE_ADD, n) && st.eff_a[t1] == dir_slot && st.eff_b[t1] == t0 &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[t2] == t1 &&
        st.is_external(st.eff_b[t2], match_start) &&
        is_flat_op(o3, HE_SUB, n) && st.eff_a[t3] == st.eff_a[t0] && st.eff_b[t3] == t2) {
        w_in = st.eff_a[t3];
        w_out = t3;
        wd_slot = st.eff_b[t0];
        lr_slot = st.eff_b[t2];
        has_wd = true;
        tail_slots[0] = t0;
        tail_slots[1] = t1;
        tail_slots[2] = t2;
        tail_slots[3] = t3;
        tail_len = 4;
        return true;
    }
    return false;
}

inline bool match_adam_powers(const RocmScheduleState &st, uint64_t pos, uint64_t p_idx[4]) {
    if (pos >= st.count || !is_flat_op(st.slots[pos].spec, HE_MUL, 1)) return false;
    const uint64_t k1 = st.next_op(pos + 1);
    const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
    const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
    if (k3 >= st.count ||
        !is_flat_op(st.slots[k1].spec, HE_SUB, 1) || st.eff_b[k1] != pos ||
        !st.is_external(st.eff_a[k1], pos) ||
        !is_flat_op(st.slots[k2].spec, HE_MUL, 1) ||
        !st.is_external(st.eff_a[k2], pos) || !st.is_external(st.eff_b[k2], pos) ||
        !is_flat_op(st.slots[k3].spec, HE_SUB, 1) || st.eff_b[k3] != k2 ||
        st.eff_a[k1] != st.eff_a[k3]) {
        return false;
    }
    p_idx[0] = pos;
    p_idx[1] = k1;
    p_idx[2] = k2;
    p_idx[3] = k3;
    return true;
}

struct AdamMatch {
    uint64_t n = 0;
    uint64_t grad = 0, m_in = 0, v_in = 0, w_in = 0;
    uint64_t m_out = 0, v_out = 0, w_out = 0;
    uint64_t a1 = 0, a2 = 0, b1 = 0, b2 = 0, c1 = 0, c2 = 0, eps = 0, lr = 0, wd = 0;
    bool has_wd = false;
    uint64_t end_pos = 0;
};

inline bool match_adam_step_at(const RocmScheduleState &st, uint64_t i, AdamMatch &m) {
    if (!st.training) return false;
    const auto &s = st.slots[i].spec;
    if (!is_flat_op(s, HE_SQUARE, s.count)) return false;
    const uint64_t n = s.count;
    uint64_t idx[16];
    idx[0] = i;
    for (unsigned k = 1; k < 12; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const uint64_t grad = st.eff_a[idx[0]];
    const auto &o1 = st.slots[idx[1]].spec;
    const auto &o2 = st.slots[idx[2]].spec;
    const auto &o3 = st.slots[idx[3]].spec;
    const auto &o4 = st.slots[idx[4]].spec;
    const auto &o5 = st.slots[idx[5]].spec;
    const auto &o6 = st.slots[idx[6]].spec;
    const auto &o7 = st.slots[idx[7]].spec;
    const auto &o8 = st.slots[idx[8]].spec;
    const auto &o9 = st.slots[idx[9]].spec;
    const auto &o10 = st.slots[idx[10]].spec;
    const auto &o11 = st.slots[idx[11]].spec;
    const bool head_ok =
        is_right_scalar_op(o1, HE_MUL, n) && st.eff_a[idx[1]] == grad && st.is_external(st.eff_b[idx[1]], i) &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[idx[2]] == idx[0] && st.is_external(st.eff_b[idx[2]], i) &&
        is_right_scalar_op(o3, HE_MUL, n) && st.is_external(st.eff_a[idx[3]], i) && st.is_external(st.eff_b[idx[3]], i) &&
        is_flat_op(o4, HE_ADD, n) && st.eff_a[idx[4]] == idx[3] && st.eff_b[idx[4]] == idx[1] &&
        is_right_scalar_op(o5, HE_MUL, n) && st.is_external(st.eff_a[idx[5]], i) && st.is_external(st.eff_b[idx[5]], i) &&
        is_flat_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[2] &&
        is_right_scalar_op(o7, HE_DIV, n) && st.eff_a[idx[7]] == idx[4] && st.is_external(st.eff_b[idx[7]], i) &&
        is_right_scalar_op(o8, HE_DIV, n) && st.eff_a[idx[8]] == idx[6] && st.is_external(st.eff_b[idx[8]], i) &&
        is_flat_op(o9, HE_SQRT, n) && st.eff_a[idx[9]] == idx[8] &&
        is_right_scalar_op(o10, HE_ADD, n) && st.eff_a[idx[10]] == idx[9] && st.is_external(st.eff_b[idx[10]], i) &&
        is_flat_op(o11, HE_DIV, n) && st.eff_a[idx[11]] == idx[7] && st.eff_b[idx[11]] == idx[10];
    if (!head_ok) return false;

    uint64_t w_slot = 0, w_out_slot = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, i, st.next_op(idx[11] + 1), n, idx[11],
                            w_slot, w_out_slot, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out_slot;
    const unsigned total_ops = 12 + tail_len;
    for (unsigned k = 0; k < tail_len; ++k) idx[12 + k] = tail[k];
    for (unsigned k = 0; k + 1 < total_ops; ++k) {
        if (k == 4 || k == 6) continue;
        if (!st.dead_after(idx[k], end_pos)) return false;
    }

    m.n = n;
    m.grad = grad;
    m.m_in = st.eff_a[idx[3]];
    m.v_in = st.eff_a[idx[5]];
    m.w_in = w_slot;
    m.m_out = idx[4];
    m.v_out = idx[6];
    m.w_out = w_out_slot;
    m.a1 = st.eff_b[idx[1]];
    m.a2 = st.eff_b[idx[2]];
    m.b1 = st.eff_b[idx[3]];
    m.b2 = st.eff_b[idx[5]];
    m.c1 = st.eff_b[idx[7]];
    m.c2 = st.eff_b[idx[8]];
    m.eps = st.eff_b[idx[10]];
    m.lr = lr_slot;
    m.wd = wd_slot;
    m.has_wd = has_wd;
    m.end_pos = end_pos;
    return true;
}

inline bool try_fuse_adam_multi(RocmScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    uint64_t p_idx[4]{};
    const bool has_powers = match_adam_powers(st, i, p_idx);
    uint64_t cur = has_powers ? st.next_op(p_idx[3] + 1) : i;

    AdamMatch matches[rocm_dev::kMaxAdamBatch];
    uint32_t match_blocks[rocm_dev::kMaxAdamBatch];
    unsigned nmatch = 0;
    uint32_t total_blocks = 0;
    while (cur < st.count && nmatch < rocm_dev::kMaxAdamBatch) {
        AdamMatch m{};
        if (!match_adam_step_at(st, cur, m)) break;
        // All tensor/scalar inputs to parallel Adam matches must be strictly external to `i`
        // (disjoint from `p_idx[0..3]` and all earlier `matches[0..nmatch-1]` outputs) except
        // `c1`/`c2` which match `p_idx[1]`/`p_idx[3]` when `has_powers` is true.
        if (!st.is_external(m.grad, i) || !st.is_external(m.m_in, i) ||
            !st.is_external(m.v_in, i) || !st.is_external(m.w_in, i) ||
            !st.is_external(m.a1, i) || !st.is_external(m.a2, i) ||
            !st.is_external(m.b1, i) || !st.is_external(m.b2, i) ||
            !st.is_external(m.eps, i) || !st.is_external(m.lr, i) ||
            (m.has_wd && !st.is_external(m.wd, i))) {
            break;
        }
        if (has_powers) {
            if (m.b1 != st.eff_b[p_idx[0]] || m.b2 != st.eff_b[p_idx[2]] ||
                m.c1 != p_idx[1] || m.c2 != p_idx[3]) {
                break;
            }
        } else {
            if (!st.is_external(m.c1, i) || !st.is_external(m.c2, i)) {
                break;
            }
        }
        if (nmatch > 0) {
            const auto &f = matches[0];
            if (m.a1 != f.a1 || m.a2 != f.a2 || m.b1 != f.b1 || m.b2 != f.b2 ||
                m.c1 != f.c1 || m.c2 != f.c2 || m.eps != f.eps || m.lr != f.lr ||
                m.has_wd != f.has_wd || (m.has_wd && m.wd != f.wd)) {
                break;
            }
        }
        const uint64_t quads = m.n >> 2;
        const bool vec4 = quads > 0ULL && rocm_dev::aligned16(st.slots[m.grad].data) &&
                          rocm_dev::aligned16(st.slots[m.m_in].data) &&
                          rocm_dev::aligned16(st.slots[m.v_in].data) &&
                          rocm_dev::aligned16(st.slots[m.w_in].data) &&
                          rocm_dev::aligned16(st.slots[m.m_out].data) &&
                          rocm_dev::aligned16(st.slots[m.v_out].data) &&
                          rocm_dev::aligned16(st.slots[m.w_out].data);
        const uint64_t work = vec4 ? quads : m.n;
        const uint32_t blocks = rocm_dev::grid_size((work + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
        if (blocks == 0u || (nmatch > 0 && total_blocks + blocks > 65535u)) break;
        matches[nmatch] = m;
        match_blocks[nmatch++] = blocks;
        total_blocks += blocks;
        cur = st.next_op(m.end_pos + 1);
    }

    if (!has_powers && nmatch == 0) return false;

    rocm_dev::AdamMultiBatch batch{};
    batch.count = nmatch;
    batch.has_powers = has_powers ? 1u : 0u;
    if (has_powers) {
        const bool chk1 = st.consume_update_check(p_idx[0]);
        const bool chk2 = st.consume_update_check(p_idx[2]);
        batch.pow_flags = (chk1 ? 1u : 0u) | (chk2 ? 2u : 0u);
        batch.p1 = st.slots[st.eff_a[p_idx[0]]].data;
        batch.b1 = st.slots[st.eff_b[p_idx[0]]].data;
        batch.one = st.slots[st.eff_a[p_idx[1]]].data;
        batch.p1_out = st.slots[p_idx[0]].data;
        batch.c1_out = st.slots[p_idx[1]].data;
        batch.p2 = st.slots[st.eff_a[p_idx[2]]].data;
        batch.b2 = st.slots[st.eff_b[p_idx[2]]].data;
        batch.p2_out = st.slots[p_idx[2]].data;
        batch.c2_out = st.slots[p_idx[3]].data;
    }

    uint32_t boff = 0;
    if (nmatch > 0) {
        const auto &f = matches[0];
        batch.a1 = st.slots[f.a1].data;
        batch.a2 = st.slots[f.a2].data;
        batch.b1 = st.slots[f.b1].data;
        batch.b2 = st.slots[f.b2].data;
        batch.c1_in = st.slots[f.c1].data;
        batch.c2_in = st.slots[f.c2].data;
        batch.eps = st.slots[f.eps].data;
        batch.lr = st.slots[f.lr].data;
        batch.wd = f.has_wd ? st.slots[f.wd].data : nullptr;
        for (unsigned k = 0; k < nmatch; ++k) {
            const auto &m = matches[k];
            const bool chk_m = st.consume_update_check(m.m_out);
            const bool chk_v = st.consume_update_check(m.v_out);
            const bool chk_w = st.consume_update_check(m.w_out);
            rocm_dev::AdamTensorDesc &td = batch.t[k];
            td.n = m.n;
            td.grad = st.slots[m.grad].data;
            td.m_in = st.slots[m.m_in].data;
            td.v_in = st.slots[m.v_in].data;
            td.w_in = st.slots[m.w_in].data;
            td.m_out = st.slots[m.m_out].data;
            td.v_out = st.slots[m.v_out].data;
            td.w_out = st.slots[m.w_out].data;
            td.block_start = boff;
            td.num_blocks = static_cast<uint16_t>(match_blocks[k]);
            td.flags = static_cast<uint16_t>((chk_m ? 1u : 0u) | (chk_v ? 2u : 0u) | (chk_w ? 4u : 0u));
            boff += match_blocks[k];
        }
    }

    const unsigned grid = nmatch > 0 ? boff : 1u;
    const unsigned threads = nmatch > 0 ? rocm_dev::kBlockSize : 1u;
    rocm_dev::adam_multi_step_kernel<<<grid, threads, 0, st.stream>>>(batch, st.invalid);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = (nmatch > 0 ? matches[nmatch - 1].end_pos : p_idx[3]) + 1;
    return true;
}

inline bool try_fuse_amsgrad_step(RocmScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s = st.slots[i].spec;
    if (!is_flat_op(s, HE_SQUARE, s.count)) return false;
    const uint64_t n = s.count;
    uint64_t idx[13];
    idx[0] = i;
    for (unsigned k = 1; k < 13; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const uint64_t grad = st.eff_a[idx[0]];
    const auto &o1 = st.slots[idx[1]].spec;
    const auto &o2 = st.slots[idx[2]].spec;
    const auto &o3 = st.slots[idx[3]].spec;
    const auto &o4 = st.slots[idx[4]].spec;
    const auto &o5 = st.slots[idx[5]].spec;
    const auto &o6 = st.slots[idx[6]].spec;
    const auto &o7 = st.slots[idx[7]].spec;
    const auto &o8 = st.slots[idx[8]].spec;
    const auto &o9 = st.slots[idx[9]].spec;
    const auto &o10 = st.slots[idx[10]].spec;
    const auto &o11 = st.slots[idx[11]].spec;
    const auto &o12 = st.slots[idx[12]].spec;
    const bool head_ok =
        is_right_scalar_op(o1, HE_MUL, n) && st.eff_a[idx[1]] == grad && st.is_external(st.eff_b[idx[1]], i) &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[idx[2]] == idx[0] && st.is_external(st.eff_b[idx[2]], i) &&
        is_right_scalar_op(o3, HE_MUL, n) && st.is_external(st.eff_a[idx[3]], i) && st.is_external(st.eff_b[idx[3]], i) &&
        is_flat_op(o4, HE_ADD, n) && st.eff_a[idx[4]] == idx[3] && st.eff_b[idx[4]] == idx[1] &&
        is_right_scalar_op(o5, HE_MUL, n) && st.is_external(st.eff_a[idx[5]], i) && st.is_external(st.eff_b[idx[5]], i) &&
        is_flat_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[2] &&
        is_right_scalar_op(o7, HE_DIV, n) && st.eff_a[idx[7]] == idx[4] && st.is_external(st.eff_b[idx[7]], i) &&
        is_flat_op(o8, HE_MAX, n) && st.is_external(st.eff_a[idx[8]], i) && st.eff_b[idx[8]] == idx[6] &&
        is_right_scalar_op(o9, HE_DIV, n) && st.eff_a[idx[9]] == idx[8] && st.is_external(st.eff_b[idx[9]], i) &&
        is_flat_op(o10, HE_SQRT, n) && st.eff_a[idx[10]] == idx[9] &&
        is_right_scalar_op(o11, HE_ADD, n) && st.eff_a[idx[11]] == idx[10] && st.is_external(st.eff_b[idx[11]], i) &&
        is_flat_op(o12, HE_DIV, n) && st.eff_a[idx[12]] == idx[7] && st.eff_b[idx[12]] == idx[11];
    if (!head_ok) return false;

    uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, i, st.next_op(idx[12] + 1), n, idx[12],
                            w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out;
    for (unsigned k = 0; k < 13; ++k) {
        if (k == 4 || k == 6 || k == 8) continue;
        if (!st.dead_after(idx[k], end_pos)) return false;
    }
    for (unsigned k = 0; k + 1 < tail_len; ++k) {
        if (!st.dead_after(tail[k], end_pos)) return false;
    }

    const uint32_t flags =
        (st.consume_update_check(idx[4]) ? 1u : 0u) |
        (st.consume_update_check(idx[6]) ? 2u : 0u) |
        (st.consume_update_check(idx[8]) ? 4u : 0u) |
        (st.consume_update_check(w_out) ? 8u : 0u);

    const float *pg = st.slots[grad].data;
    const float *pm_in = st.slots[st.eff_a[idx[3]]].data;
    const float *pv_in = st.slots[st.eff_a[idx[5]]].data;
    const float *pvm_in = st.slots[st.eff_a[idx[8]]].data;
    const float *pw_in = st.slots[w_in].data;
    float *pm_out = st.slots[idx[4]].data;
    float *pv_out = st.slots[idx[6]].data;
    float *pvm_out = st.slots[idx[8]].data;
    float *pw_out = st.slots[w_out].data;
    const bool vec4 = n >= 4ULL && rocm_dev::aligned16(pg) && rocm_dev::aligned16(pm_in) &&
                      rocm_dev::aligned16(pv_in) && rocm_dev::aligned16(pvm_in) &&
                      rocm_dev::aligned16(pw_in) && rocm_dev::aligned16(pm_out) &&
                      rocm_dev::aligned16(pv_out) && rocm_dev::aligned16(pvm_out) &&
                      rocm_dev::aligned16(pw_out);
    const unsigned blocks = rocm_dev::vec4_grid(n, vec4);
    rocm_dev::amsgrad_step_kernel<<<blocks, rocm_dev::kBlockSize, 0, st.stream>>>(
        n, pg, pm_in, pv_in, pvm_in, pw_in, pm_out, pv_out, pvm_out, pw_out,
        st.slots[st.eff_b[idx[1]]].data, st.slots[st.eff_b[idx[2]]].data,
        st.slots[st.eff_b[idx[3]]].data, st.slots[st.eff_b[idx[5]]].data,
        st.slots[st.eff_b[idx[7]]].data, st.slots[st.eff_b[idx[9]]].data,
        st.slots[st.eff_b[idx[11]]].data, st.slots[lr_slot].data,
        has_wd ? st.slots[wd_slot].data : nullptr, flags, st.invalid);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = end_pos + 1;
    return true;
}

inline bool try_fuse_lion_step(RocmScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_right_scalar_op(s0, HE_MUL, n)) return false;

    uint64_t idx[7];
    idx[0] = i;
    for (unsigned k = 1; k < 7; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const uint64_t m_in = st.eff_a[idx[0]];
    const uint64_t grad = st.eff_a[idx[1]];
    const bool head_ok =
        st.is_external(st.eff_b[idx[0]], i) &&
        is_right_scalar_op(st.slots[idx[1]].spec, HE_MUL, n) &&
        st.is_external(grad, i) && st.is_external(st.eff_b[idx[1]], i) &&
        is_flat_op(st.slots[idx[2]].spec, HE_ADD, n) &&
        st.eff_a[idx[2]] == idx[0] && st.eff_b[idx[2]] == idx[1] &&
        is_flat_op(st.slots[idx[3]].spec, HE_SIGN, n) && st.eff_a[idx[3]] == idx[2] &&
        is_right_scalar_op(st.slots[idx[4]].spec, HE_MUL, n) && st.eff_a[idx[4]] == m_in &&
        st.is_external(st.eff_b[idx[4]], i) &&
        is_right_scalar_op(st.slots[idx[5]].spec, HE_MUL, n) && st.eff_a[idx[5]] == grad &&
        st.is_external(st.eff_b[idx[5]], i) &&
        is_flat_op(st.slots[idx[6]].spec, HE_ADD, n) &&
        st.eff_a[idx[6]] == idx[4] && st.eff_b[idx[6]] == idx[5];
    if (!head_ok) return false;

    uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, i, st.next_op(idx[6] + 1), n, idx[3],
                            w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out;
    for (unsigned k = 0; k < 6; ++k) {
        if (!st.dead_after(idx[k], end_pos)) return false;
    }
    for (unsigned k = 0; k + 1 < tail_len; ++k) {
        if (!st.dead_after(tail[k], end_pos)) return false;
    }

    const bool chk_m = st.consume_update_check(idx[6]);
    const bool chk_w = st.consume_update_check(w_out);
    const float *pg = st.slots[grad].data;
    const float *pm_in = st.slots[m_in].data;
    const float *pw_in = st.slots[w_in].data;
    float *pm_out = st.slots[idx[6]].data;
    float *pw_out = st.slots[w_out].data;
    const bool vec4 = n >= 4ULL && rocm_dev::aligned16(pg) && rocm_dev::aligned16(pm_in) &&
                      rocm_dev::aligned16(pw_in) && rocm_dev::aligned16(pm_out) &&
                      rocm_dev::aligned16(pw_out);
    const unsigned blocks = rocm_dev::vec4_grid(n, vec4);
    rocm_dev::lion_step_kernel<<<blocks, rocm_dev::kBlockSize, 0, st.stream>>>(
        n, pg, pm_in, pw_in, pm_out, pw_out,
        st.slots[st.eff_b[idx[0]]].data, st.slots[st.eff_b[idx[1]]].data,
        st.slots[st.eff_b[idx[4]]].data, st.slots[st.eff_b[idx[5]]].data,
        st.slots[lr_slot].data, has_wd ? st.slots[wd_slot].data : nullptr,
        chk_m, chk_w, st.invalid);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = end_pos + 1;
    return true;
}

inline bool try_fuse_adagrad_step(RocmScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_flat_op(s0, HE_SQUARE, n)) return false;

    uint64_t idx[5];
    idx[0] = i;
    for (unsigned k = 1; k < 5; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const uint64_t grad = st.eff_a[idx[0]];
    const bool head_ok =
        is_flat_op(st.slots[idx[1]].spec, HE_ADD, n) &&
        st.is_external(st.eff_a[idx[1]], i) && st.eff_b[idx[1]] == idx[0] &&
        is_flat_op(st.slots[idx[2]].spec, HE_SQRT, n) && st.eff_a[idx[2]] == idx[1] &&
        is_right_scalar_op(st.slots[idx[3]].spec, HE_ADD, n) && st.eff_a[idx[3]] == idx[2] &&
        st.is_external(st.eff_b[idx[3]], i) &&
        is_flat_op(st.slots[idx[4]].spec, HE_DIV, n) &&
        st.eff_a[idx[4]] == grad && st.eff_b[idx[4]] == idx[3];
    if (!head_ok) return false;

    uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, i, st.next_op(idx[4] + 1), n, idx[4],
                            w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out;
    for (unsigned k = 0; k < 5; ++k) {
        if (k == 1) continue;
        if (!st.dead_after(idx[k], end_pos)) return false;
    }
    for (unsigned k = 0; k + 1 < tail_len; ++k) {
        if (!st.dead_after(tail[k], end_pos)) return false;
    }

    const bool chk_acc = st.consume_update_check(idx[1]);
    const bool chk_w = st.consume_update_check(w_out);
    const float *pg = st.slots[grad].data;
    const float *pacc_in = st.slots[st.eff_a[idx[1]]].data;
    const float *pw_in = st.slots[w_in].data;
    float *pacc_out = st.slots[idx[1]].data;
    float *pw_out = st.slots[w_out].data;
    const bool vec4 = n >= 4ULL && rocm_dev::aligned16(pg) && rocm_dev::aligned16(pacc_in) &&
                      rocm_dev::aligned16(pw_in) && rocm_dev::aligned16(pacc_out) &&
                      rocm_dev::aligned16(pw_out);
    const unsigned blocks = rocm_dev::vec4_grid(n, vec4);
    rocm_dev::adagrad_step_kernel<<<blocks, rocm_dev::kBlockSize, 0, st.stream>>>(
        n, pg, pacc_in, pw_in, pacc_out, pw_out,
        st.slots[st.eff_b[idx[3]]].data, st.slots[lr_slot].data,
        has_wd ? st.slots[wd_slot].data : nullptr, chk_acc, chk_w, st.invalid);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = end_pos + 1;
    return true;
}

inline bool try_fuse_rmsprop_step(RocmScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_flat_op(s0, HE_SQUARE, n)) return false;

    uint64_t head[4];
    head[0] = i;
    for (unsigned k = 1; k < 4; ++k) {
        head[k] = st.next_op(head[k - 1] + 1);
        if (head[k] >= st.count) return false;
    }
    const uint64_t grad = st.eff_a[head[0]];
    if (!is_right_scalar_op(st.slots[head[1]].spec, HE_MUL, n) || st.eff_a[head[1]] != head[0] ||
        !st.is_external(st.eff_b[head[1]], i) ||
        !is_right_scalar_op(st.slots[head[2]].spec, HE_MUL, n) ||
        !st.is_external(st.eff_a[head[2]], i) || !st.is_external(st.eff_b[head[2]], i) ||
        !is_flat_op(st.slots[head[3]].spec, HE_ADD, n) ||
        st.eff_a[head[3]] != head[2] || st.eff_b[head[3]] != head[1]) {
        return false;
    }
    const uint64_t sq_in = st.eff_a[head[2]];
    const uint64_t sq_out = head[3];
    const uint64_t alpha_slot = st.eff_b[head[2]];
    const uint64_t oma_slot = st.eff_b[head[1]];

    std::vector<uint64_t> dead_slots = {head[0], head[1], head[2]};
    uint64_t cur = st.next_op(head[3] + 1);
    if (cur >= st.count) return false;

    bool centered = false;
    uint64_t gavg_in = 0, gavg_out = 0, floor_slot = 0;
    uint64_t var_slot = sq_out;
    if (is_right_scalar_op(st.slots[cur].spec, HE_MUL, n) &&
        st.eff_a[cur] == grad && st.eff_b[cur] == oma_slot) {
        uint64_t c[6];
        c[0] = cur;
        for (unsigned k = 1; k < 6; ++k) {
            c[k] = st.next_op(c[k - 1] + 1);
            if (c[k] >= st.count) return false;
        }
        if (!is_right_scalar_op(st.slots[c[1]].spec, HE_MUL, n) ||
            !st.is_external(st.eff_a[c[1]], i) ||
            st.eff_b[c[1]] != alpha_slot ||
            !is_flat_op(st.slots[c[2]].spec, HE_ADD, n) ||
            st.eff_a[c[2]] != c[1] || st.eff_b[c[2]] != c[0] ||
            !is_flat_op(st.slots[c[3]].spec, HE_SQUARE, n) || st.eff_a[c[3]] != c[2] ||
            !is_flat_op(st.slots[c[4]].spec, HE_SUB, n) ||
            st.eff_a[c[4]] != sq_out || st.eff_b[c[4]] != c[3] ||
            !is_right_scalar_op(st.slots[c[5]].spec, HE_MAX, n) || st.eff_a[c[5]] != c[4] ||
            !st.is_external(st.eff_b[c[5]], i)) {
            return false;
        }
        centered = true;
        gavg_in = st.eff_a[c[1]];
        gavg_out = c[2];
        floor_slot = st.eff_b[c[5]];
        var_slot = c[5];
        dead_slots.push_back(c[0]);
        dead_slots.push_back(c[1]);
        dead_slots.push_back(c[3]);
        dead_slots.push_back(c[4]);
        dead_slots.push_back(c[5]);
        cur = st.next_op(c[5] + 1);
    }

    const uint64_t r_slot = cur;
    const uint64_t d_slot = r_slot < st.count ? st.next_op(r_slot + 1) : st.count;
    const uint64_t sd_slot = d_slot < st.count ? st.next_op(d_slot + 1) : st.count;
    if (sd_slot >= st.count) return false;
    if (!is_flat_op(st.slots[r_slot].spec, HE_SQRT, n) || st.eff_a[r_slot] != var_slot ||
        !is_right_scalar_op(st.slots[d_slot].spec, HE_ADD, n) || st.eff_a[d_slot] != r_slot ||
        !st.is_external(st.eff_b[d_slot], i) ||
        !is_flat_op(st.slots[sd_slot].spec, HE_DIV, n) ||
        st.eff_a[sd_slot] != grad || st.eff_b[sd_slot] != d_slot) {
        return false;
    }
    const uint64_t eps_slot = st.eff_b[d_slot];
    dead_slots.push_back(r_slot);
    dead_slots.push_back(d_slot);
    dead_slots.push_back(sd_slot);

    cur = st.next_op(sd_slot + 1);
    if (cur >= st.count) return false;

    bool has_mom = false;
    uint64_t mom_in = 0, mom_out = 0, mom_slot = 0;
    uint64_t dir_slot = sd_slot;
    const uint64_t m1 = st.next_op(cur + 1);
    if (m1 < st.count &&
        is_right_scalar_op(st.slots[cur].spec, HE_MUL, n) &&
        st.is_external(st.eff_a[cur], i) && st.is_external(st.eff_b[cur], i) &&
        is_flat_op(st.slots[m1].spec, HE_ADD, n) &&
        st.eff_a[m1] == cur && st.eff_b[m1] == sd_slot) {
        has_mom = true;
        mom_in = st.eff_a[cur];
        mom_slot = st.eff_b[cur];
        mom_out = m1;
        dir_slot = m1;
        dead_slots.push_back(cur);
        cur = st.next_op(m1 + 1);
    }

    uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, i, cur, n, dir_slot,
                            w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out;
    for (uint64_t ds : dead_slots) {
        if (!st.dead_after(ds, end_pos)) return false;
    }
    for (unsigned k = 0; k + 1 < tail_len; ++k) {
        if (!st.dead_after(tail[k], end_pos)) return false;
    }

    const uint32_t flags =
        (st.consume_update_check(sq_out) ? 1u : 0u) |
        (centered && st.consume_update_check(gavg_out) ? 2u : 0u) |
        (has_mom && st.consume_update_check(mom_out) ? 4u : 0u) |
        (st.consume_update_check(w_out) ? 8u : 0u);

    const float *pg = st.slots[grad].data;
    const float *psq_in = st.slots[sq_in].data;
    const float *pga_in = centered ? st.slots[gavg_in].data : nullptr;
    const float *pmo_in = has_mom ? st.slots[mom_in].data : nullptr;
    const float *pw_in = st.slots[w_in].data;
    float *psq_out = st.slots[sq_out].data;
    float *pga_out = centered ? st.slots[gavg_out].data : nullptr;
    float *pmo_out = has_mom ? st.slots[mom_out].data : nullptr;
    float *pw_out = st.slots[w_out].data;
    const bool vec4 = n >= 4ULL && rocm_dev::aligned16(pg) && rocm_dev::aligned16(psq_in) &&
                      rocm_dev::aligned16(pw_in) && rocm_dev::aligned16(psq_out) &&
                      rocm_dev::aligned16(pw_out) &&
                      (!centered || (rocm_dev::aligned16(pga_in) && rocm_dev::aligned16(pga_out))) &&
                      (!has_mom || (rocm_dev::aligned16(pmo_in) && rocm_dev::aligned16(pmo_out)));
    const unsigned blocks = rocm_dev::vec4_grid(n, vec4);
    rocm_dev::rmsprop_step_kernel<<<blocks, rocm_dev::kBlockSize, 0, st.stream>>>(
        n, pg, psq_in, pga_in, pmo_in, pw_in, psq_out, pga_out, pmo_out, pw_out,
        st.slots[alpha_slot].data, st.slots[oma_slot].data,
        centered ? st.slots[floor_slot].data : nullptr,
        st.slots[eps_slot].data, has_mom ? st.slots[mom_slot].data : nullptr,
        st.slots[lr_slot].data, has_wd ? st.slots[wd_slot].data : nullptr,
        flags, st.invalid);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = end_pos + 1;
    return true;
}

struct SgdMatch {
    uint64_t n = 0;
    uint64_t grad = 0, m_in = 0, w_in = 0;
    uint64_t m_out = 0, w_out = 0;
    uint64_t beta = 0, lr = 0, wd = 0;
    bool has_mom = false;
    bool has_wd = false;
    uint64_t end_pos = 0;
};

inline bool match_sgd_step_at(const RocmScheduleState &st, uint64_t i, SgdMatch &m) {
    const auto &s0 = st.slots[i].spec;
    if (!st.training || !is_right_scalar_op(s0, HE_MUL, s0.count)) return false;
    const uint64_t n = s0.count;
    const uint64_t k1 = st.next_op(i + 1);
    if (k1 >= st.count) return false;

    // Case 1: SGD + momentum (+ optional weight decay):
    //   k0 = mul(m, beta), k1 = add(k0, grad), then descend_into(w, k1, lr, [wd]).
    if (is_flat_op(st.slots[k1].spec, HE_ADD, n) && st.eff_a[k1] == i &&
        st.is_external(st.eff_b[k1], i)) {
        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (match_descend_tail(st, i, st.next_op(k1 + 1), n, k1,
                               w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
            bool all_dead = st.dead_after(i, w_out);
            for (unsigned t = 0; t + 1 < tail_len && all_dead; ++t) {
                all_dead = st.dead_after(tail[t], w_out);
            }
            if (all_dead) {
                m.n = n;
                m.grad = st.eff_b[k1];
                m.m_in = st.eff_a[i];
                m.w_in = w_in;
                m.m_out = k1;
                m.w_out = w_out;
                m.beta = st.eff_b[i];
                m.lr = lr_slot;
                m.wd = wd_slot;
                m.has_mom = true;
                m.has_wd = has_wd;
                m.end_pos = w_out;
                return true;
            }
        }
    }

    // Case 2: Plain SGD + weight decay:
    //   t0 = mul(w, wd), t1 = add(grad, t0), t2 = mul(t1, lr), t3 = sub(w, t2).
    if (is_flat_op(st.slots[k1].spec, HE_ADD, n) && st.eff_b[k1] == i &&
        st.is_external(st.eff_a[k1], i)) {
        const uint64_t k2 = st.next_op(k1 + 1);
        const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
        if (k3 < st.count &&
            is_right_scalar_op(st.slots[k2].spec, HE_MUL, n) && st.eff_a[k2] == k1 &&
            st.is_external(st.eff_b[k2], i) &&
            is_flat_op(st.slots[k3].spec, HE_SUB, n) &&
            st.eff_a[k3] == st.eff_a[i] && st.eff_b[k3] == k2 &&
            st.dead_after(i, k3) && st.dead_after(k1, k3) && st.dead_after(k2, k3)) {
            m.n = n;
            m.grad = st.eff_a[k1];
            m.m_in = 0;
            m.w_in = st.eff_a[i];
            m.m_out = 0;
            m.w_out = k3;
            m.beta = 0;
            m.lr = st.eff_b[k2];
            m.wd = st.eff_b[i];
            m.has_mom = false;
            m.has_wd = true;
            m.end_pos = k3;
            return true;
        }
    }

    // Case 3: Plain SGD (no momentum, no weight decay):
    //   k0 = mul(grad, lr), k1 = sub(w, k0).
    if (is_flat_op(st.slots[k1].spec, HE_SUB, n) &&
        st.is_external(st.eff_a[k1], i) && st.eff_b[k1] == i && st.dead_after(i, k1)) {
        m.n = n;
        m.grad = st.eff_a[i];
        m.m_in = 0;
        m.w_in = st.eff_a[k1];
        m.m_out = 0;
        m.w_out = k1;
        m.beta = 0;
        m.lr = st.eff_b[i];
        m.wd = 0;
        m.has_mom = false;
        m.has_wd = false;
        m.end_pos = k1;
        return true;
    }

    return false;
}

inline bool try_fuse_sgd_multi(RocmScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    SgdMatch matches[rocm_dev::kMaxSgdBatch];
    uint32_t match_blocks[rocm_dev::kMaxSgdBatch];
    unsigned nmatch = 0;
    uint32_t total_blocks = 0;
    uint64_t cur = i;

    while (cur < st.count && nmatch < rocm_dev::kMaxSgdBatch) {
        SgdMatch m{};
        if (!match_sgd_step_at(st, cur, m)) break;
        if (!st.is_external(m.grad, i) || !st.is_external(m.w_in, i) ||
            !st.is_external(m.lr, i) ||
            (m.has_mom && (!st.is_external(m.m_in, i) || !st.is_external(m.beta, i))) ||
            (m.has_wd && !st.is_external(m.wd, i))) {
            break;
        }
        if (nmatch > 0) {
            const auto &f = matches[0];
            if (m.has_mom != f.has_mom || m.has_wd != f.has_wd || m.lr != f.lr ||
                (m.has_mom && m.beta != f.beta) || (m.has_wd && m.wd != f.wd)) {
                break;
            }
        }
        const bool vec4 = m.n >= 4ULL &&
                          rocm_dev::aligned16(st.slots[m.grad].data) &&
                          rocm_dev::aligned16(st.slots[m.w_in].data) &&
                          rocm_dev::aligned16(st.slots[m.w_out].data) &&
                          (!m.has_mom || (rocm_dev::aligned16(st.slots[m.m_in].data) &&
                                          rocm_dev::aligned16(st.slots[m.m_out].data)));
        const uint32_t blocks = rocm_dev::vec4_grid(m.n, vec4);
        if (blocks == 0u || (nmatch > 0 && total_blocks + blocks > 65535u)) break;
        matches[nmatch] = m;
        match_blocks[nmatch++] = blocks;
        total_blocks += blocks;
        cur = st.next_op(m.end_pos + 1);
    }

    if (nmatch == 0) return false;
    if (nmatch == 1) {
        const auto &m = matches[0];
        const bool chk_m = m.has_mom && st.consume_update_check(m.m_out);
        const bool chk_w = st.consume_update_check(m.w_out);
        rocm_dev::sgd_step_kernel<<<match_blocks[0], rocm_dev::kBlockSize, 0, st.stream>>>(
            m.n, st.slots[m.grad].data, m.has_mom ? st.slots[m.m_in].data : nullptr,
            st.slots[m.w_in].data, m.has_mom ? st.slots[m.m_out].data : nullptr,
            st.slots[m.w_out].data, m.has_mom ? st.slots[m.beta].data : nullptr,
            st.slots[m.lr].data, m.has_wd ? st.slots[m.wd].data : nullptr,
            chk_m, chk_w, st.invalid);
        st.error = rocm_dev::hip_status(hipGetLastError());
        i = m.end_pos + 1;
        return true;
    }

    rocm_dev::SgdMultiBatch batch{};
    const auto &f = matches[0];
    batch.count = nmatch;
    batch.has_mom = f.has_mom ? 1u : 0u;
    batch.beta = f.has_mom ? st.slots[f.beta].data : nullptr;
    batch.lr = st.slots[f.lr].data;
    batch.wd = f.has_wd ? st.slots[f.wd].data : nullptr;
    uint32_t boff = 0;
    for (unsigned k = 0; k < nmatch; ++k) {
        const auto &m = matches[k];
        const bool chk_m = m.has_mom && st.consume_update_check(m.m_out);
        const bool chk_w = st.consume_update_check(m.w_out);
        rocm_dev::SgdTensorDesc &td = batch.t[k];
        td.n = m.n;
        td.grad = st.slots[m.grad].data;
        td.m_in = m.has_mom ? st.slots[m.m_in].data : nullptr;
        td.w_in = st.slots[m.w_in].data;
        td.m_out = m.has_mom ? st.slots[m.m_out].data : nullptr;
        td.w_out = st.slots[m.w_out].data;
        td.block_start = boff;
        td.num_blocks = static_cast<uint16_t>(match_blocks[k]);
        td.flags = static_cast<uint16_t>((chk_m ? 1u : 0u) | (chk_w ? 2u : 0u));
        boff += match_blocks[k];
    }
    rocm_dev::sgd_multi_step_kernel<<<boff, rocm_dev::kBlockSize, 0, st.stream>>>(batch, st.invalid);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = matches[nmatch - 1].end_pos + 1;
    return true;
}

// --- New ABI v4.1 Fused Matchers (`cross_entropy_rows`, `bias_permute_0213`, `mse_fwd_bwd`) ---

inline bool try_fuse_cross_entropy_rows(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_LOG_SOFTMAX || s0.inner != 1 || s0.cols == 0) return false;
    const uint64_t n1 = st.next_op(i + 1);
    const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
    const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
    if (n3 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    const auto &s2 = st.slots[n2].spec;
    const auto &s3 = st.slots[n3].spec;
    const uint64_t rows = s0.count / s0.cols;
    if (!is_flat_op(s1, HE_MUL, s0.count)) return false;
    uint64_t tgt_slot = 0;
    if (st.eff_a[n1] == i && st.eff_b[n1] != i) tgt_slot = st.eff_b[n1];
    else if (st.eff_b[n1] == i && st.eff_a[n1] != i) tgt_slot = st.eff_a[n1];
    else return false;
    if (s2.op != HE_SUM || st.eff_a[n2] != n1 || s2.cols != s0.cols || s2.inner != 1 || s2.count != rows) return false;
    if (!is_flat_op(s3, HE_NEG, rows) || st.eff_a[n3] != n2) return false;
    if (!st.dead_after(n1, n3) || !st.dead_after(n2, n3)) return false;
    const uint64_t x_slot = st.eff_a[i];
    const bool keep_lp = !st.dead_after(i, n3);
    std::vector<uint64_t> writes = {n3};
    if (keep_lp) writes.push_back(i);
    if (!st.pool_slots_safe({x_slot, tgt_slot}, writes)) return false;
    st.elide_if_dead(n1, n3);
    st.elide_if_dead(n2, n3);
    if (!keep_lp) st.elide_if_dead(i, n3);
    rocm_dev::cross_entropy_rows_kernel<<<static_cast<unsigned>(rows), rocm_dev::kBlockSize, 0, st.stream>>>(
        rows, s0.cols, st.slots[x_slot].data, st.slots[tgt_slot].data,
        st.slots[i].data, st.slots[n3].data, keep_lp);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = n3 + 1;
    return true;
}

inline bool try_fuse_bias_permute_0213(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    if (!match_permute_0213_spec(s1, d0, d1, d2, d3) || st.eff_a[n1] != i) return false;
    const uint64_t c_dim = d1 * d3;
    if (c_dim == 0 || !is_row_bcast_2d(s0, HE_ADD, s1.count / c_dim, c_dim)) return false;
    if (!st.dead_after(i, n1)) return false;
    const uint64_t x_slot = st.eff_a[i], b_slot = st.eff_b[i];
    if (!st.pool_slots_safe({x_slot, b_slot}, {n1})) return false;
    st.elide_if_dead(i, n1);
    const unsigned blocks = rocm_dev::grid_size((s1.count + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
    rocm_dev::bias_permute_0213_kernel<<<blocks, rocm_dev::kBlockSize, 0, st.stream>>>(
        d0, d1, d2, d3, st.slots[x_slot].data, st.slots[b_slot].data, st.slots[n1].data);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = n1 + 1;
    return true;
}

inline bool try_fuse_mse_fwd_bwd(RocmScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (!is_flat_op(s0, HE_SUB, s0.count) || s0.count == 0) return false;
    const uint64_t n1 = st.next_op(i + 1);
    const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
    if (n2 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    const auto &s2 = st.slots[n2].spec;
    if (!is_flat_op(s1, HE_SQUARE, s0.count) || st.eff_a[n1] != i) return false;
    if (s2.op != HE_MEAN || st.eff_a[n2] != n1 || s2.cols != s0.count || s2.inner != 1 || s2.count != 1) return false;
    if (!st.dead_after(i, n2) || !st.dead_after(n1, n2)) return false;
    const uint64_t p_slot = st.eff_a[i], t_slot = st.eff_b[i];
    if (!st.pool_slots_safe({p_slot, t_slot}, {n2})) return false;
    st.elide_if_dead(i, n2);
    st.elide_if_dead(n1, n2);
    rocm_dev::mse_fwd_bwd_kernel<<<1u, rocm_dev::kBlockSize, 0, st.stream>>>(
        s0.count, st.slots[p_slot].data, st.slots[t_slot].data,
        st.slots[n2].data, nullptr, false);
    st.error = rocm_dev::hip_status(hipGetLastError());
    i = n2 + 1;
    return true;
}

inline bool try_match_mlp2_train(const RocmScheduleState &st, size_t changes,
                                 rocm_dev::Mlp2TrainParams &out_p) {
    if (!st.training || changes != 14) return false;
    uint64_t ops[19];
    uint64_t cur = st.next_op(0);
    for (unsigned k = 0; k < 19; ++k) {
        if (cur >= st.count) return false;
        ops[k] = cur;
        cur = st.next_op(cur + 1);
    }
    const auto &mm1 = st.slots[ops[0]].spec;
    if (mm1.op != HE_MATMUL || mm1.rank != 0 || mm1.count != mm1.rows * mm1.cols) return false;
    const uint64_t B = mm1.rows, In = mm1.inner, Hid = mm1.cols;
    if (B == 0 || B > 64 || In == 0 || In > 128 || Hid == 0 || Hid > 128) return false;
    const uint64_t x_slot = st.eff_a[ops[0]], W1_slot = st.eff_b[ops[0]];
    if (st.elide_transpose[x_slot] || st.elide_transpose[W1_slot]) return false;
    if (!is_row_bcast_2d(st.slots[ops[1]].spec, HE_ADD, B, Hid) || st.eff_a[ops[1]] != ops[0]) return false;
    const uint64_t b1_slot = st.eff_b[ops[1]];
    if (!is_flat_op(st.slots[ops[2]].spec, HE_RELU, B * Hid) || st.eff_a[ops[2]] != ops[1]) return false;
    const auto &mm2 = st.slots[ops[3]].spec;
    if (mm2.op != HE_MATMUL || mm2.rank != 0 || st.eff_a[ops[3]] != ops[2] ||
        mm2.rows != B || mm2.inner != Hid || mm2.count != mm2.rows * mm2.cols) return false;
    const uint64_t Out = mm2.cols;
    if (Out == 0 || Out > 64) return false;
    const uint64_t W2_slot = st.eff_b[ops[3]];
    if (st.elide_transpose[W2_slot]) return false;
    if (!is_row_bcast_2d(st.slots[ops[4]].spec, HE_ADD, B, Out) || st.eff_a[ops[4]] != ops[3]) return false;
    const uint64_t b2_slot = st.eff_b[ops[4]];
    const uint64_t bo = B * Out;
    if (ops[7] != st.objective || bo < 2) return false;
    if (!is_flat_op(st.slots[ops[5]].spec, HE_SUB, bo) || st.eff_a[ops[5]] != ops[4]) return false;
    const uint64_t tgt_slot = st.eff_b[ops[5]];
    if (!is_flat_op(st.slots[ops[6]].spec, HE_SQUARE, bo) || st.eff_a[ops[6]] != ops[5]) return false;
    const auto &loss = st.slots[ops[7]].spec;
    if (loss.op != HE_MEAN || st.eff_a[ops[7]] != ops[6] || loss.count != 1 || loss.cols != bo || loss.inner != 1) return false;
    if (!is_flat_op(st.slots[ops[8]].spec, HE_MUL, 1)) return false;
    const auto &d_sq = st.slots[ops[9]].spec;
    if (d_sq.op != HE_GATHER || d_sq.rank != 1 || d_sq.left[0] != 0 || st.eff_a[ops[9]] != ops[8] || d_sq.count != bo) return false;
    if (!is_flat_op(st.slots[ops[10]].spec, HE_ADD, bo) || st.eff_a[ops[10]] != ops[5] || st.eff_b[ops[10]] != ops[5]) return false;
    if (!is_flat_op(st.slots[ops[11]].spec, HE_MUL, bo) ||
        !((st.eff_a[ops[11]] == ops[9] && st.eff_b[ops[11]] == ops[10]) ||
          (st.eff_a[ops[11]] == ops[10] && st.eff_b[ops[11]] == ops[9]))) return false;
    const auto &db2 = st.slots[ops[12]].spec;
    if (db2.op != HE_SUM || st.eff_a[ops[12]] != ops[11] || db2.count != Out || db2.cols != B || db2.inner != Out) return false;
    const auto &dh1 = st.slots[ops[13]].spec;
    if (dh1.op != HE_MATMUL || dh1.rank != 0 || st.eff_a[ops[13]] != ops[11] ||
        !st.elide_transpose[st.eff_b[ops[13]]] || st.eff_a[st.eff_b[ops[13]]] != W2_slot ||
        dh1.rows != B || dh1.inner != Out || dh1.cols != Hid) return false;
    const auto &dW2 = st.slots[ops[14]].spec;
    if (dW2.op != HE_MATMUL || dW2.rank != 0 ||
        !st.elide_transpose[st.eff_a[ops[14]]] || st.eff_a[st.eff_a[ops[14]]] != ops[2] ||
        st.eff_b[ops[14]] != ops[11] || dW2.rows != Hid || dW2.inner != B || dW2.cols != Out) return false;
    if (!is_flat_op(st.slots[ops[15]].spec, HE_POSITIVE, B * Hid) || st.eff_a[ops[15]] != ops[2]) return false;
    if (!is_flat_op(st.slots[ops[16]].spec, HE_MUL, B * Hid) ||
        !((st.eff_a[ops[16]] == ops[13] && st.eff_b[ops[16]] == ops[15]) ||
          (st.eff_a[ops[16]] == ops[15] && st.eff_b[ops[16]] == ops[13]))) return false;
    const auto &db1 = st.slots[ops[17]].spec;
    if (db1.op != HE_SUM || st.eff_a[ops[17]] != ops[16] || db1.count != Hid || db1.cols != B || db1.inner != Hid) return false;
    const auto &dW1 = st.slots[ops[18]].spec;
    if (dW1.op != HE_MATMUL || dW1.rank != 0 ||
        !st.elide_transpose[st.eff_a[ops[18]]] || st.eff_a[st.eff_a[ops[18]]] != x_slot ||
        st.eff_b[ops[18]] != ops[16] || dW1.rows != In || dW1.inner != B || dW1.cols != Hid) return false;

    uint64_t p_idx[4]{};
    if (!match_adam_powers(st, cur, p_idx)) return false;
    cur = st.next_op(p_idx[3] + 1);
    AdamMatch ms[4];
    int idx_W1 = -1, idx_b1 = -1, idx_W2 = -1, idx_b2 = -1;
    for (int k = 0; k < 4; ++k) {
        if (cur >= st.count || !match_adam_step_at(st, cur, ms[k])) return false;
        if (ms[k].b1 != st.eff_b[p_idx[0]] || ms[k].b2 != st.eff_b[p_idx[2]] ||
            ms[k].c1 != p_idx[1] || ms[k].c2 != p_idx[3]) return false;
        if (k > 0 && (ms[k].a1 != ms[0].a1 || ms[k].a2 != ms[0].a2 || ms[k].eps != ms[0].eps ||
                      ms[k].lr != ms[0].lr || ms[k].has_wd != ms[0].has_wd ||
                      (ms[k].has_wd && ms[k].wd != ms[0].wd))) return false;
        if (ms[k].w_in == W1_slot && ms[k].grad == ops[18]) idx_W1 = k;
        else if (ms[k].w_in == b1_slot && ms[k].grad == ops[17]) idx_b1 = k;
        else if (ms[k].w_in == W2_slot && ms[k].grad == ops[14]) idx_W2 = k;
        else if (ms[k].w_in == b2_slot && ms[k].grad == ops[12]) idx_b2 = k;
        else return false;
        cur = st.next_op(ms[k].end_pos + 1);
    }
    if (idx_W1 < 0 || idx_b1 < 0 || idx_W2 < 0 || idx_b2 < 0 || cur < st.count) return false;
    const auto &mW1 = ms[idx_W1], &mb1 = ms[idx_b1], &mW2 = ms[idx_W2], &mb2 = ms[idx_b2];
    if (!st.is_update_src[p_idx[0]] || !st.is_update_src[p_idx[2]] ||
        !st.is_update_src[mW1.m_out] || !st.is_update_src[mW1.v_out] || !st.is_update_src[mW1.w_out] ||
        !st.is_update_src[mb1.m_out] || !st.is_update_src[mb1.v_out] || !st.is_update_src[mb1.w_out] ||
        !st.is_update_src[mW2.m_out] || !st.is_update_src[mW2.v_out] || !st.is_update_src[mW2.w_out] ||
        !st.is_update_src[mb2.m_out] || !st.is_update_src[mb2.v_out] || !st.is_update_src[mb2.w_out]) return false;

    const uint64_t need_smem = B * (In + 1) + B * (Hid + 1) + Hid * (Out + 1) + B * (Out + 1);
    if (need_smem > rocm_dev::kMlp2SmemFloats) return false;

    out_p = rocm_dev::Mlp2TrainParams{};
    out_p.B = static_cast<uint32_t>(B); out_p.In = static_cast<uint32_t>(In);
    out_p.Hid = static_cast<uint32_t>(Hid); out_p.Out = static_cast<uint32_t>(Out);
    out_p.x = st.slots[x_slot].data; out_p.target = st.slots[tgt_slot].data;
    out_p.W1 = st.slots[W1_slot].data; out_p.b1 = st.slots[b1_slot].data;
    out_p.W2 = st.slots[W2_slot].data; out_p.b2 = st.slots[b2_slot].data;
    out_p.mW1 = st.slots[mW1.m_in].data; out_p.vW1 = st.slots[mW1.v_in].data;
    out_p.mb1 = st.slots[mb1.m_in].data; out_p.vb1 = st.slots[mb1.v_in].data;
    out_p.mW2 = st.slots[mW2.m_in].data; out_p.vW2 = st.slots[mW2.v_in].data;
    out_p.mb2 = st.slots[mb2.m_in].data; out_p.vb2 = st.slots[mb2.v_in].data;
    out_p.W1_out = st.slots[mW1.w_out].data; out_p.b1_out = st.slots[mb1.w_out].data;
    out_p.W2_out = st.slots[mW2.w_out].data; out_p.b2_out = st.slots[mb2.w_out].data;
    out_p.mW1_out = st.slots[mW1.m_out].data; out_p.vW1_out = st.slots[mW1.v_out].data;
    out_p.mb1_out = st.slots[mb1.m_out].data; out_p.vb1_out = st.slots[mb1.v_out].data;
    out_p.mW2_out = st.slots[mW2.m_out].data; out_p.vW2_out = st.slots[mW2.v_out].data;
    out_p.mb2_out = st.slots[mb2.m_out].data; out_p.vb2_out = st.slots[mb2.v_out].data;
    out_p.p1 = st.slots[st.eff_a[p_idx[0]]].data; out_p.b1c = st.slots[st.eff_b[p_idx[0]]].data;
    out_p.one = st.slots[st.eff_a[p_idx[1]]].data;
    out_p.p2 = st.slots[st.eff_a[p_idx[2]]].data; out_p.b2c = st.slots[st.eff_b[p_idx[2]]].data;
    out_p.p1_out = st.slots[p_idx[0]].data; out_p.c1_out = st.slots[p_idx[1]].data;
    out_p.p2_out = st.slots[p_idx[2]].data; out_p.c2_out = st.slots[p_idx[3]].data;
    out_p.a1 = st.slots[ms[0].a1].data; out_p.a2 = st.slots[ms[0].a2].data;
    out_p.eps = st.slots[ms[0].eps].data; out_p.lr = st.slots[ms[0].lr].data;
    out_p.wd = ms[0].has_wd ? st.slots[ms[0].wd].data : nullptr;
    out_p.seed = st.slots[st.eff_a[ops[8]]].data; out_p.inv_n = st.slots[st.eff_b[ops[8]]].data;
    out_p.loss_out = st.slots[ops[7]].data;
    out_p.check_flags = 0x3FFFu;
    return true;
}

inline bool try_fuse_next(RocmScheduleState &st, uint64_t &i) {
    if (try_fuse_flash_attn_fwd(st, i)) return true;
    if (try_fuse_flash_attn_bwd(st, i)) return true;
    if (!st.f32_op[i]) return false;
    return try_fuse_swiglu_prematched(st, i) ||
           try_fuse_implicit_gemm_conv2d(st, i) ||
           try_fuse_residual_layernorm(st, i) ||
           try_fuse_residual_rmsnorm(st, i) ||
           try_fuse_layernorm_full(st, i) ||
           try_fuse_layernorm_bwd(st, i) ||
           try_fuse_rmsnorm_full(st, i) ||
           try_fuse_rmsnorm_bwd(st, i) ||
           try_fuse_cross_entropy_rows(st, i) ||
           try_fuse_scale_mask_softmax(st, i) ||
           try_fuse_softmax(st, i) ||
           try_fuse_softmax_bwd(st, i) ||
           try_fuse_swiglu(st, i) ||
           try_fuse_bias_permute_0213(st, i) ||
           try_fuse_mse_fwd_bwd(st, i) ||
           try_fuse_adam_multi(st, i) ||
           try_fuse_amsgrad_step(st, i) ||
           try_fuse_rmsprop_step(st, i) ||
           try_fuse_adagrad_step(st, i) ||
           try_fuse_lion_step(st, i) ||
           try_fuse_sgd_multi(st, i) ||
           try_fuse_norm_affine(st, i) ||
           try_fuse_bias_act(st, i) ||
           try_fuse_broadcast_unary(st, i) ||
           try_fuse_relu_bwd(st, i) ||
           try_fuse_chained_reduce(st, i) ||
           try_fuse_flat_pair(st, i);
}

// --- Cached RCCL Communicators & Multi-Node Collectives ---

#ifdef HEME_USE_RCCL

#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21000
#define HEME_RCCL_HAS_AVG 1
#else
#define HEME_RCCL_HAS_AVG 0
#endif

struct RcclRankComm {
    ncclComm_t comm = nullptr;
    int device = -1;
    int world_size = 0;
    int rank = 0;
};

struct RcclCommCache {
    struct Entry {
        std::vector<int> devices;
        std::vector<ncclComm_t> comms;
    };

    std::mutex mu;
    std::vector<Entry> entries;

    ~RcclCommCache() {
        for (auto &e : entries) {
            for (ncclComm_t c : e.comms) {
                if (c) (void)ncclCommDestroy(c);
            }
        }
    }

    int get_or_init(const std::vector<int> &devs, std::vector<ncclComm_t> &out) {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto &e : entries) {
            if (e.devices == devs) {
                out = e.comms;
                return HE_OK;
            }
        }
        Entry entry;
        entry.devices = devs;
        entry.comms.assign(devs.size(), nullptr);
        ncclUniqueId uid{};
        if (ncclGetUniqueId(&uid) != ncclSuccess) return HE_DEVICE;
        const int nranks = static_cast<int>(devs.size());
        ncclResult_t rc = ncclGroupStart();
        if (rc == ncclSuccess) {
            for (int r = 0; r < nranks && rc == ncclSuccess; ++r) {
                if (hipSetDevice(entry.devices[static_cast<size_t>(r)]) != hipSuccess) {
                    rc = ncclSystemError;
                    break;
                }
                rc = ncclCommInitRank(&entry.comms[static_cast<size_t>(r)], nranks, uid, r);
            }
            const ncclResult_t ge = ncclGroupEnd();
            if (rc == ncclSuccess) rc = ge;
        }
        if (rc != ncclSuccess) {
            for (ncclComm_t c : entry.comms) {
                if (c) (void)ncclCommDestroy(c);
            }
            return HE_DEVICE;
        }
        out = entry.comms;
        entries.push_back(std::move(entry));
        return HE_OK;
    }
};

inline RcclCommCache &rccl_cache() {
    static RcclCommCache cache;
    return cache;
}

inline bool rccl_dtype_for(uint32_t dtype, ncclDataType_t &out) {
    switch (dtype) {
    case HE_DTYPE_F32: out = ncclFloat32; return true;
    case HE_DTYPE_F64: out = ncclFloat64; return true;
    case HE_DTYPE_F16: out = ncclFloat16; return true;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21000
    case HE_DTYPE_BF16: out = ncclBfloat16; return true;
#endif
    case HE_DTYPE_I32: out = ncclInt32; return true;
    case HE_DTYPE_U32: out = ncclUint32; return true;
    case HE_DTYPE_I64: out = ncclInt64; return true;
    case HE_DTYPE_U64: out = ncclUint64; return true;
    case HE_DTYPE_I8: out = ncclInt8; return true;
    case HE_DTYPE_U8:
    case HE_DTYPE_BOOL: out = ncclUint8; return true;
    default: return false;
    }
}

inline bool rccl_redop_for(uint32_t op, ncclRedOp_t &out, bool &needs_post_scale) {
    needs_post_scale = false;
    switch (op) {
    case HE_REDUCE_OP_SUM: out = ncclSum; return true;
    case HE_REDUCE_OP_MEAN:
#if HEME_RCCL_HAS_AVG
        out = ncclAvg;
        needs_post_scale = false;
#else
        out = ncclSum;
        needs_post_scale = true;
#endif
        return true;
    case HE_REDUCE_OP_MAX: out = ncclMax; return true;
    case HE_REDUCE_OP_MIN: out = ncclMin; return true;
    default: return false;
    }
}

inline int rccl_scale_post_mean(int device, hipStream_t comm_stream, uint32_t dtype,
                                void *buf, uint64_t count, int world_size) {
    if (count == 0 || world_size <= 1) return HE_OK;
    HE_TRY(rocm_dev::hip_status(hipSetDevice(device)));
    const float inv_world = 1.0f / static_cast<float>(world_size);
    const unsigned blocks =
        rocm_dev::vec4_grid(count, dtype == HE_DTYPE_F32 && rocm_dev::aligned16(buf));
    rocm_dev::scale_typed_inplace_kernel<<<blocks, rocm_dev::kBlockSize, 0, comm_stream>>>(
        dtype, buf, count, inv_world);
    return rocm_dev::hip_status(hipGetLastError());
}

template <class RocmRuntime>
inline int rccl_resolve_local_comms(RocmRuntime **runtimes, size_t world_size,
                                    std::vector<ncclComm_t> &comms) {
    std::vector<int> devs(world_size);
    for (size_t r = 0; r < world_size; ++r) {
        if (!runtimes[r]) return HE_INVALID;
        devs[r] = runtimes[r]->device;
        for (size_t p = 0; p < r; ++p) {
            if (devs[p] == devs[r]) return HE_UNSUPPORTED;
        }
    }
    return rccl_cache().get_or_init(devs, comms);
}

inline int rccl_unique_id(uint8_t *id_out, size_t *len_inout) {
    if (!id_out || !len_inout || *len_inout < sizeof(ncclUniqueId)) return HE_INVALID;
    ncclUniqueId uid{};
    if (ncclGetUniqueId(&uid) != ncclSuccess) return HE_DEVICE;
    std::memcpy(id_out, &uid, sizeof(ncclUniqueId));
    *len_inout = sizeof(ncclUniqueId);
    return HE_OK;
}

template <class RocmRuntime>
inline int rccl_comm_init_rank(RocmRuntime *rt, int32_t world_size, int32_t rank,
                               const uint8_t *unique_id, size_t id_len, void **comm_out) {
    if (!rt || !unique_id || id_len != sizeof(ncclUniqueId) || !comm_out ||
        world_size <= 0 || rank < 0 || rank >= world_size) {
        return HE_INVALID;
    }
    if (hipSetDevice(rt->device) != hipSuccess) return HE_DEVICE;
    ncclUniqueId uid{};
    std::memcpy(&uid, unique_id, sizeof(ncclUniqueId));
    auto *rc = new (std::nothrow) RcclRankComm{};
    if (!rc) return HE_ALLOC;
    if (ncclCommInitRank(&rc->comm, world_size, uid, rank) != ncclSuccess) {
        delete rc;
        return HE_DEVICE;
    }
    rc->device = rt->device;
    rc->world_size = world_size;
    rc->rank = rank;
    *comm_out = rc;
    return HE_OK;
}

inline int rccl_comm_destroy(void *comm) {
    auto *rc = static_cast<RcclRankComm *>(comm);
    if (!rc) return HE_OK;
    int status_out = HE_OK;
    if (rc->device >= 0) (void)hipSetDevice(rc->device);
    if (rc->comm && ncclCommDestroy(rc->comm) != ncclSuccess) status_out = HE_DEVICE;
    delete rc;
    return status_out;
}

template <class RocmRuntime, class GroupFn, class PostFn>
inline int rccl_run_local_group(RocmRuntime **runtimes, size_t world_size,
                                GroupFn &&group_fn, PostFn &&post_fn) {
    std::vector<ncclComm_t> comms;
    HE_TRY(rccl_resolve_local_comms(runtimes, world_size, comms));
    for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->begin_comm());
    if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
    const bool ok = group_fn(comms);
    if (ncclGroupEnd() != ncclSuccess || !ok) return HE_DEVICE;
    HE_TRY(post_fn());
    for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->end_comm());
    return HE_OK;
}

template <class RocmRuntime>
inline int rccl_copy_self(RocmRuntime *rt, const void *src, void *dst, uint64_t bytes) {
    if (src == dst || bytes == 0) return HE_OK;
    HE_TRY(rt->activate());
    HE_TRY(rocm_dev::hip_status(
        hipMemcpyAsync(dst, src, static_cast<size_t>(bytes),
                       hipMemcpyDeviceToDevice, rt->stream)));
    return rt->sync();
}

template <class RocmRuntime>
inline int rccl_allreduce_mean(RocmRuntime **runtimes, float **buffers,
                               size_t world_size, uint64_t count) {
    if (!runtimes || !buffers || world_size == 0) return HE_INVALID;
    for (size_t r = 0; r < world_size; ++r) {
        if (!runtimes[r] || !buffers[r]) return HE_INVALID;
    }
    if (world_size == 1 || count == 0) return HE_OK;
    ncclRedOp_t redop = ncclSum;
    bool needs_scale = false;
    (void)rccl_redop_for(HE_REDUCE_OP_MEAN, redop, needs_scale);

    return rccl_run_local_group(
        runtimes, world_size,
        [&](const std::vector<ncclComm_t> &comms) {
            for (size_t r = 0; r < world_size; ++r) {
                if (hipSetDevice(runtimes[r]->device) != hipSuccess ||
                    ncclAllReduce(buffers[r], buffers[r], static_cast<size_t>(count),
                                  ncclFloat32, redop, comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
                    return false;
                }
            }
            return true;
        },
        [&]() -> int {
            if (!needs_scale) return HE_OK;
            for (size_t r = 0; r < world_size; ++r) {
                HE_TRY(rccl_scale_post_mean(runtimes[r]->device, runtimes[r]->comm_stream,
                                            HE_DTYPE_F32, buffers[r], count,
                                            static_cast<int>(world_size)));
            }
            return HE_OK;
        });
}

template <class RocmRuntime>
inline int rccl_collective_allreduce(void *comm, RocmRuntime **runtimes, void *const *buffers,
                                     const uint64_t *counts, const uint32_t *dtypes,
                                     size_t world_size, size_t slot_count, uint32_t reduce_op) {
    if (!runtimes || !buffers || !counts || !dtypes || world_size == 0 || slot_count == 0) {
        return HE_INVALID;
    }
    ncclRedOp_t redop = ncclSum;
    bool needs_scale = false;
    if (!rccl_redop_for(reduce_op, redop, needs_scale)) return HE_INVALID;

    // Pre-validate ALL slot dtypes, runtimes, buffers, and devices BEFORE ncclGroupStart.
    std::vector<ncclDataType_t> rccl_dts(slot_count);
    for (size_t s = 0; s < slot_count; ++s) {
        if (!rccl_dtype_for(dtypes[s], rccl_dts[s])) return HE_UNSUPPORTED;
    }

    if (comm != nullptr) {
        auto *rc = static_cast<RcclRankComm *>(comm);
        RocmRuntime *rt = runtimes[0];
        if (!rt || rc->device != rt->device) return HE_INVALID;
        for (size_t s = 0; s < slot_count; ++s) {
            if (!buffers[s]) return HE_INVALID;
        }
        HE_TRY(rt->begin_comm());
        if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
        for (size_t s = 0; s < slot_count; ++s) {
            if (ncclAllReduce(buffers[s], buffers[s], static_cast<size_t>(counts[s]),
                              rccl_dts[s], redop, rc->comm, rt->comm_stream) != ncclSuccess) {
                (void)ncclGroupEnd();
                return HE_DEVICE;
            }
        }
        if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
        if (needs_scale) {
            for (size_t s = 0; s < slot_count; ++s) {
                HE_TRY(rccl_scale_post_mean(rt->device, rt->comm_stream, dtypes[s],
                                            buffers[s], counts[s], rc->world_size));
            }
        }
        return rt->end_comm();
    }

    for (size_t r = 0; r < world_size; ++r) {
        if (!runtimes[r]) return HE_INVALID;
        for (size_t s = 0; s < slot_count; ++s) {
            if (!buffers[r * slot_count + s]) return HE_INVALID;
        }
    }
    if (world_size <= 1) return HE_OK;

    return rccl_run_local_group(
        runtimes, world_size,
        [&](const std::vector<ncclComm_t> &comms) {
            for (size_t s = 0; s < slot_count; ++s) {
                for (size_t r = 0; r < world_size; ++r) {
                    if (hipSetDevice(runtimes[r]->device) != hipSuccess ||
                        ncclAllReduce(buffers[r * slot_count + s], buffers[r * slot_count + s],
                                      static_cast<size_t>(counts[s]), rccl_dts[s], redop,
                                      comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
                        return false;
                    }
                }
            }
            return true;
        },
        [&]() -> int {
            if (!needs_scale) return HE_OK;
            for (size_t s = 0; s < slot_count; ++s) {
                for (size_t r = 0; r < world_size; ++r) {
                    HE_TRY(rccl_scale_post_mean(runtimes[r]->device, runtimes[r]->comm_stream,
                                                dtypes[s], buffers[r * slot_count + s],
                                                counts[s], static_cast<int>(world_size)));
                }
            }
            return HE_OK;
        });
}

template <class RocmRuntime>
inline int rccl_collective_broadcast(void *comm, RocmRuntime **runtimes, void **buffers,
                                     size_t world_size, uint64_t count,
                                     uint32_t dtype, int32_t root) {
    if (!runtimes || !buffers || world_size == 0 || root < 0) return HE_INVALID;
    ncclDataType_t dt = ncclFloat32;
    if (!rccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;

    if (comm != nullptr) {
        auto *rc = static_cast<RcclRankComm *>(comm);
        if (root >= rc->world_size) return HE_INVALID;
        RocmRuntime *rt = runtimes[0];
        if (!rt || !buffers[0] || rc->device != rt->device) return HE_INVALID;
        HE_TRY(rt->begin_comm());
        if (ncclBroadcast(buffers[0], buffers[0], static_cast<size_t>(count),
                          dt, root, rc->comm, rt->comm_stream) != ncclSuccess) {
            return HE_DEVICE;
        }
        return rt->end_comm();
    }

    if (static_cast<size_t>(root) >= world_size) return HE_INVALID;
    for (size_t r = 0; r < world_size; ++r) {
        if (!runtimes[r] || !buffers[r]) return HE_INVALID;
    }
    if (world_size <= 1) return HE_OK;

    return rccl_run_local_group(
        runtimes, world_size,
        [&](const std::vector<ncclComm_t> &comms) {
            for (size_t r = 0; r < world_size; ++r) {
                if (hipSetDevice(runtimes[r]->device) != hipSuccess ||
                    ncclBroadcast(buffers[r], buffers[r], static_cast<size_t>(count),
                                  dt, root, comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
                    return false;
                }
            }
            return true;
        },
        []() { return HE_OK; });
}

template <class RocmRuntime>
inline int rccl_collective_allgather(void *comm, RocmRuntime **runtimes, void *const *send_bufs,
                                     void **recv_bufs, size_t world_size,
                                     uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
    if (!runtimes || !send_bufs || !recv_bufs || world_size == 0) return HE_INVALID;
    ncclDataType_t dt = ncclFloat32;
    if (!rccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;

    if (comm != nullptr) {
        auto *rc = static_cast<RcclRankComm *>(comm);
        if (recv_count != send_count * static_cast<uint64_t>(rc->world_size)) return HE_INVALID;
        RocmRuntime *rt = runtimes[0];
        if (!rt || !send_bufs[0] || !recv_bufs[0] || rc->device != rt->device) return HE_INVALID;
        HE_TRY(rt->begin_comm());
        if (ncclAllGather(send_bufs[0], recv_bufs[0], static_cast<size_t>(send_count),
                          dt, rc->comm, rt->comm_stream) != ncclSuccess) {
            return HE_DEVICE;
        }
        return rt->end_comm();
    }

    if (recv_count != send_count * static_cast<uint64_t>(world_size)) return HE_INVALID;
    for (size_t r = 0; r < world_size; ++r) {
        if (!runtimes[r] || !send_bufs[r] || !recv_bufs[r]) return HE_INVALID;
    }
    if (world_size == 1) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, send_count, bytes)) return HE_INVALID;
        return rccl_copy_self(runtimes[0], send_bufs[0], recv_bufs[0], bytes);
    }

    return rccl_run_local_group(
        runtimes, world_size,
        [&](const std::vector<ncclComm_t> &comms) {
            for (size_t r = 0; r < world_size; ++r) {
                if (hipSetDevice(runtimes[r]->device) != hipSuccess ||
                    ncclAllGather(send_bufs[r], recv_bufs[r], static_cast<size_t>(send_count),
                                  dt, comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
                    return false;
                }
            }
            return true;
        },
        []() { return HE_OK; });
}

template <class RocmRuntime>
inline int rccl_collective_reduce_scatter(void *comm, RocmRuntime **runtimes,
                                          void *const *send_bufs, void **recv_bufs,
                                          size_t world_size, uint64_t send_count,
                                          uint64_t recv_count, uint32_t dtype, uint32_t reduce_op) {
    if (!runtimes || !send_bufs || !recv_bufs || world_size == 0) return HE_INVALID;
    ncclDataType_t dt = ncclFloat32;
    ncclRedOp_t redop = ncclSum;
    bool needs_scale = false;
    if (!rccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;
    if (!rccl_redop_for(reduce_op, redop, needs_scale)) return HE_INVALID;

    if (comm != nullptr) {
        auto *rc = static_cast<RcclRankComm *>(comm);
        if (send_count != recv_count * static_cast<uint64_t>(rc->world_size)) return HE_INVALID;
        RocmRuntime *rt = runtimes[0];
        if (!rt || !send_bufs[0] || !recv_bufs[0] || rc->device != rt->device) return HE_INVALID;
        HE_TRY(rt->begin_comm());
        if (ncclReduceScatter(send_bufs[0], recv_bufs[0], static_cast<size_t>(recv_count),
                              dt, redop, rc->comm, rt->comm_stream) != ncclSuccess) {
            return HE_DEVICE;
        }
        if (needs_scale) {
            HE_TRY(rccl_scale_post_mean(rt->device, rt->comm_stream, dtype,
                                        recv_bufs[0], recv_count, rc->world_size));
        }
        return rt->end_comm();
    }

    if (send_count != recv_count * static_cast<uint64_t>(world_size)) return HE_INVALID;
    for (size_t r = 0; r < world_size; ++r) {
        if (!runtimes[r] || !send_bufs[r] || !recv_bufs[r]) return HE_INVALID;
    }
    if (world_size == 1) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, recv_count, bytes)) return HE_INVALID;
        return rccl_copy_self(runtimes[0], send_bufs[0], recv_bufs[0], bytes);
    }

    return rccl_run_local_group(
        runtimes, world_size,
        [&](const std::vector<ncclComm_t> &comms) {
            for (size_t r = 0; r < world_size; ++r) {
                if (hipSetDevice(runtimes[r]->device) != hipSuccess ||
                    ncclReduceScatter(send_bufs[r], recv_bufs[r], static_cast<size_t>(recv_count),
                                      dt, redop, comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
                    return false;
                }
            }
            return true;
        },
        [&]() -> int {
            if (!needs_scale) return HE_OK;
            for (size_t r = 0; r < world_size; ++r) {
                HE_TRY(rccl_scale_post_mean(runtimes[r]->device, runtimes[r]->comm_stream,
                                            dtype, recv_bufs[r], recv_count,
                                            static_cast<int>(world_size)));
            }
            return HE_OK;
        });
}

template <class RocmRuntime>
inline int rccl_collective_alltoall(void *comm, RocmRuntime **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t total_count, uint32_t dtype) {
    if (!runtimes || !send_bufs || !recv_bufs || world_size == 0) return HE_INVALID;
    ncclDataType_t dt = ncclFloat32;
    if (!rccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;

    if (comm != nullptr) {
        auto *rc = static_cast<RcclRankComm *>(comm);
        const uint64_t ws = static_cast<uint64_t>(rc->world_size);
        if ((total_count % ws) != 0) return HE_INVALID;
        const uint64_t chunk_elems = total_count / ws;
        uint64_t chunk_bytes = 0;
        if (!dtype_byte_size(dtype, chunk_elems, chunk_bytes)) return HE_INVALID;
        RocmRuntime *rt = runtimes[0];
        if (!rt || !send_bufs[0] || !recv_bufs[0] || rc->device != rt->device) return HE_INVALID;
        HE_TRY(rt->begin_comm());
        const auto *sbase = static_cast<const uint8_t *>(send_bufs[0]);
        auto *rbase = static_cast<uint8_t *>(recv_bufs[0]);
        if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
        for (int p = 0; p < rc->world_size; ++p) {
            const size_t off = static_cast<size_t>(p) * static_cast<size_t>(chunk_bytes);
            if (ncclSend(sbase + off, static_cast<size_t>(chunk_elems), dt, p,
                         rc->comm, rt->comm_stream) != ncclSuccess ||
                ncclRecv(rbase + off, static_cast<size_t>(chunk_elems), dt, p,
                         rc->comm, rt->comm_stream) != ncclSuccess) {
                (void)ncclGroupEnd();
                return HE_DEVICE;
            }
        }
        if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
        return rt->end_comm();
    }

    if ((total_count % static_cast<uint64_t>(world_size)) != 0) return HE_INVALID;
    const uint64_t chunk_elems = total_count / static_cast<uint64_t>(world_size);
    uint64_t chunk_bytes = 0;
    if (!dtype_byte_size(dtype, chunk_elems, chunk_bytes)) return HE_INVALID;
    for (size_t r = 0; r < world_size; ++r) {
        if (!runtimes[r] || !send_bufs[r] || !recv_bufs[r]) return HE_INVALID;
    }
    if (world_size == 1) {
        return rccl_copy_self(runtimes[0], send_bufs[0], recv_bufs[0], chunk_bytes);
    }

    return rccl_run_local_group(
        runtimes, world_size,
        [&](const std::vector<ncclComm_t> &comms) {
            for (size_t r = 0; r < world_size; ++r) {
                if (hipSetDevice(runtimes[r]->device) != hipSuccess) return false;
                const auto *sbase = static_cast<const uint8_t *>(send_bufs[r]);
                auto *rbase = static_cast<uint8_t *>(recv_bufs[r]);
                for (size_t p = 0; p < world_size; ++p) {
                    const size_t off = p * static_cast<size_t>(chunk_bytes);
                    if (ncclSend(sbase + off, static_cast<size_t>(chunk_elems), dt, static_cast<int>(p),
                                 comms[r], runtimes[r]->comm_stream) != ncclSuccess ||
                        ncclRecv(rbase + off, static_cast<size_t>(chunk_elems), dt, static_cast<int>(p),
                                 comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
                        return false;
                    }
                }
            }
            return true;
        },
        []() { return HE_OK; });
}

template <class RocmRuntime>
inline int rccl_p2p_send(RocmRuntime *rt, void *comm, const void *buf,
                         uint64_t count, uint32_t dtype, int32_t peer_rank) {
    auto *rc = static_cast<RcclRankComm *>(comm);
    ncclDataType_t dt = ncclFloat32;
    if (!rt || !rc || !buf || rc->device != rt->device ||
        peer_rank < 0 || peer_rank >= rc->world_size) {
        return HE_INVALID;
    }
    if (!rccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;
    HE_TRY(rt->begin_comm());
    if (ncclSend(buf, static_cast<size_t>(count), dt, peer_rank,
                 rc->comm, rt->comm_stream) != ncclSuccess) {
        return HE_DEVICE;
    }
    return rt->end_comm();
}

template <class RocmRuntime>
inline int rccl_p2p_recv(RocmRuntime *rt, void *comm, void *buf,
                         uint64_t count, uint32_t dtype, int32_t peer_rank) {
    auto *rc = static_cast<RcclRankComm *>(comm);
    ncclDataType_t dt = ncclFloat32;
    if (!rt || !rc || !buf || rc->device != rt->device ||
        peer_rank < 0 || peer_rank >= rc->world_size) {
        return HE_INVALID;
    }
    if (!rccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;
    HE_TRY(rt->begin_comm());
    if (ncclRecv(buf, static_cast<size_t>(count), dt, peer_rank,
                 rc->comm, rt->comm_stream) != ncclSuccess) {
        return HE_DEVICE;
    }
    return rt->end_comm();
}

#else

inline int rccl_unique_id(uint8_t *, size_t *) { return HE_UNSUPPORTED; }

template <class RocmRuntime>
inline int rccl_comm_init_rank(RocmRuntime *, int32_t, int32_t, const uint8_t *, size_t, void **) {
    return HE_UNSUPPORTED;
}

inline int rccl_comm_destroy(void *) { return HE_UNSUPPORTED; }

template <class RocmRuntime>
inline int rccl_allreduce_mean(RocmRuntime **, float **, size_t, uint64_t) {
    return HE_UNSUPPORTED;
}

template <class RocmRuntime>
inline int rccl_collective_allreduce(void *, RocmRuntime **, void *const *, const uint64_t *,
                                     const uint32_t *, size_t, size_t, uint32_t) {
    return HE_UNSUPPORTED;
}

template <class RocmRuntime>
inline int rccl_collective_broadcast(void *, RocmRuntime **, void **, size_t, uint64_t,
                                     uint32_t, int32_t) {
    return HE_UNSUPPORTED;
}

template <class RocmRuntime>
inline int rccl_collective_allgather(void *, RocmRuntime **, void *const *, void **, size_t,
                                     uint64_t, uint64_t, uint32_t) {
    return HE_UNSUPPORTED;
}

template <class RocmRuntime>
inline int rccl_collective_reduce_scatter(void *, RocmRuntime **, void *const *, void **, size_t,
                                          uint64_t, uint64_t, uint32_t, uint32_t) {
    return HE_UNSUPPORTED;
}

template <class RocmRuntime>
inline int rccl_collective_alltoall(void *, RocmRuntime **, void *const *, void **, size_t,
                                    uint64_t, uint32_t) {
    return HE_UNSUPPORTED;
}

template <class RocmRuntime>
inline int rccl_p2p_send(RocmRuntime *, void *, const void *, uint64_t, uint32_t, int32_t) {
    return HE_UNSUPPORTED;
}

template <class RocmRuntime>
inline int rccl_p2p_recv(RocmRuntime *, void *, void *, uint64_t, uint32_t, int32_t) {
    return HE_UNSUPPORTED;
}

#endif

} // namespace rocm_detail

using namespace rocm_detail;

// --- Persistent Device Buffers & DLPack v1.0 Interop for ROCm ---

struct RocmDeviceBufStorage {
    int device = 0;
    void *ptr = nullptr;
    uint64_t count = 0;
    uint32_t dtype = HE_DTYPE_F32;
    size_t bytes = 0;
    bool owns_mem = true;
    bool is_ipc = false;
    hipIpcMemHandle_t ipc{}; // of an import

    ~RocmDeviceBufStorage() {
        if (!ptr) return;
        (void)hipSetDevice(device);
        if (is_ipc) {
            (void)hipIpcCloseMemHandle(ptr);
        } else if (owns_mem) {
            (void)hipFree(ptr);
        }
        ptr = nullptr;
    }
};

struct RocmDeviceBufHandle {
    std::shared_ptr<RocmDeviceBufStorage> storage;
};

struct RocmDlpackMgr {
    std::shared_ptr<RocmDeviceBufStorage> storage;
    int64_t shape[HEME_RANK]{};
    int64_t strides[HEME_RANK]{};
};

inline void rocm_dlpack_deleter(DLManagedTensor *self) {
    if (!self) return;
    delete static_cast<RocmDlpackMgr *>(self->manager_ctx);
    delete self;
}

// --- ROCm Runtime Engine implementing `Program<Runtime>` ABI v4.1 protocol ---

struct Rocm {
    static constexpr bool supports_typed_objective = true;
    static constexpr size_t kDagStreams = 4;

    struct ForwardMask {
        uint64_t count = 0;
        uint8_t phase = 0;
        std::vector<uint8_t> elided;
    };

    struct CustomOpEntry {
        std::string name;
        HemeCustomOpFn fn = nullptr;
        void *user_data = nullptr;
    };

    int device = -1;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    uint32_t storage_dtype = HE_DTYPE_F32;
    bool pool_active = false;
    bool comm_pending = false;
    std::atomic<int> lost_error{HE_OK}; // of earlier work, and no call has returned it yet; any thread may sync a stream

    hipStream_t stream = nullptr; // `execute_schedule` briefly puts one of `dag_streams` here
    hipStream_t main_stream = nullptr; // the same stream always, for calls from other threads
    hipStream_t comm_stream = nullptr;
    hipStream_t dag_streams[kDagStreams]{};
    hipEvent_t dag_ready_ev = nullptr;
    hipEvent_t dag_done_ev[kDagStreams]{};
    hipEvent_t comm_ready_ev = nullptr;
    hipEvent_t comm_done_ev = nullptr;
    hipEvent_t prof_ev0 = nullptr;
    hipEvent_t prof_ev1 = nullptr;
    rocblas_handle blas = nullptr;
    rocm_dev::HipblasLtHelper blas_lt{};

    int32_t *invalid = nullptr;
    double *reduce_scratch = nullptr;
    rocm_dev::HostValidation *dev_val = nullptr;
    rocm_dev::HostValidation *host_val = nullptr;

    void *cast_a = nullptr;
    void *cast_b = nullptr;
    size_t cast_a_bytes = 0;
    size_t cast_b_bytes = 0;

    float *gemm_out_f32 = nullptr;
    size_t gemm_out_bytes = 0;

    float *f32_tmp_a = nullptr;
    float *f32_tmp_b = nullptr;
    float *f32_tmp_c = nullptr;
    float *f32_tmp_out = nullptr;
    size_t f32_tmp_cap = 0;

    const Slot *scratch_slots_ptr = nullptr;
    uint64_t scratch_checked_count = 0;
    uint64_t first_typed_slot = UINT64_MAX;

    HipGraphCache graph_cache{};
    std::vector<ForwardMask> forward_masks;
    std::vector<CustomOpEntry> custom_ops;

    // --- HAL device discovery ---

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        int n = 0;
        const hipError_t err = hipGetDeviceCount(&n);
        if (err == hipErrorNoDevice || err == hipErrorInsufficientDriver) {
            *out = 0;
            return HE_OK;
        }
        if (err != hipSuccess) return rocm_dev::hip_status(err);
        *out = static_cast<int32_t>(n);
        return HE_OK;
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        int n = 0;
        HE_TRY(rocm_dev::hip_status(hipGetDeviceCount(&n)));
        if (ordinal < 0 || ordinal >= n) return HE_DEVICE;
        hipDeviceProp_t prop{};
        HE_TRY(rocm_dev::hip_status(hipGetDeviceProperties(&prop, ordinal)));
        std::memset(out, 0, sizeof(*out));
        out->ordinal = ordinal;
        out->kind = HE_KIND_ROCM;
        out->memory_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        out->compute_major = static_cast<uint32_t>(prop.major);
        out->compute_minor = static_cast<uint32_t>(prop.minor);
        const char *src_name = prop.name[0] ? prop.name : "AMD ROCm GPU";
        size_t nlen = 0;
        while (nlen + 1 < HEME_DEVICE_NAME_LEN && src_name[nlen] != '\0') ++nlen;
        std::memcpy(out->name, src_name, nlen);
        out->name[nlen] = '\0';
        return HE_OK;
    }

    // --- Lifecycle, comm streams, options, and memory ---

    int activate() { return rocm_dev::hip_status(hipSetDevice(device)); }

    int begin_comm() {
        HE_TRY(activate());
        HE_TRY(rocm_dev::hip_status(hipEventRecord(comm_ready_ev, stream)));
        return rocm_dev::hip_status(hipStreamWaitEvent(comm_stream, comm_ready_ev, 0));
    }

    int end_comm() {
        HE_TRY(activate());
        HE_TRY(rocm_dev::hip_status(hipEventRecord(comm_done_ev, comm_stream)));
        HE_TRY(rocm_dev::hip_status(hipStreamWaitEvent(stream, comm_done_ev, 0)));
        comm_pending = true;
        return HE_OK;
    }

    bool is_capturing() const {
        if (!stream) return false;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        return hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
               cap_st != hipStreamCaptureStatusNone;
    }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt || opt->math_mode > HE_MATH_FP8_E5M2 || opt->enable_buffer_pool > 1 ||
            !is_float_dtype(opt->storage_dtype)) {
            return HE_INVALID;
        }
        if (opt->math_mode != math_mode || opt->storage_dtype != storage_dtype) {
            HE_TRY(sync());
            graph_cache.destroy();
            forward_masks.clear();
            math_mode = opt->math_mode;
            storage_dtype = opt->storage_dtype;
            scratch_checked_count = 0;
            first_typed_slot = UINT64_MAX;
        }
        return HE_OK;
    }

    void set_pool_active(bool active) { pool_active = active; }

    void invalidate_caches() {
        if (stream && !is_capturing()) keep_error(sync());
        graph_cache.destroy();
        forward_masks.clear();
    }

    int init(int32_t ordinal) {
        int devices = 0;
        HE_TRY(rocm_dev::hip_status(hipGetDeviceCount(&devices)));
        if (ordinal < 0 || ordinal >= devices) return HE_DEVICE;
        device = ordinal;
        HE_TRY(activate());
        HE_TRY(rocm_dev::hip_status(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)));
        main_stream = stream;
        HE_TRY(rocm_dev::hip_status(hipStreamCreateWithFlags(&comm_stream, hipStreamNonBlocking)));
        HE_TRY(rocm_dev::hip_status(hipEventCreateWithFlags(&dag_ready_ev, hipEventDisableTiming)));
        for (size_t s = 0; s < kDagStreams; ++s) {
            HE_TRY(rocm_dev::hip_status(hipStreamCreateWithFlags(&dag_streams[s], hipStreamNonBlocking)));
            HE_TRY(rocm_dev::hip_status(hipEventCreateWithFlags(&dag_done_ev[s], hipEventDisableTiming)));
        }
        HE_TRY(rocm_dev::hip_status(hipEventCreateWithFlags(&comm_ready_ev, hipEventDisableTiming)));
        HE_TRY(rocm_dev::hip_status(hipEventCreateWithFlags(&comm_done_ev, hipEventDisableTiming)));
        if (rocblas_create_handle(&blas) != rocblas_status_success ||
            rocblas_set_stream(blas, stream) != rocblas_status_success ||
            rocblas_set_pointer_mode(blas, rocblas_pointer_mode_host) != rocblas_status_success) {
            return HE_BLAS;
        }
        (void)blas_lt.init();
        HE_TRY(rocm_dev::hip_status(
            hipMalloc(reinterpret_cast<void **>(&invalid), sizeof(*invalid))));
        HE_TRY(rocm_dev::hip_status(
            hipMalloc(reinterpret_cast<void **>(&reduce_scratch),
                      static_cast<size_t>(rocm_dev::kMaxReduceRows * rocm_dev::kMaxReduceParts) *
                          sizeof(double))));
        HE_TRY(rocm_dev::hip_status(
            hipMalloc(reinterpret_cast<void **>(&dev_val), sizeof(*dev_val))));
        HE_TRY(rocm_dev::hip_status(
            hipHostMalloc(reinterpret_cast<void **>(&host_val), sizeof(*host_val),
                          hipHostMallocDefault)));
        return HE_OK;
    }

    ~Rocm() {
        if (device >= 0) (void)activate();
        if (comm_stream) (void)hipStreamSynchronize(comm_stream);
        if (stream) (void)hipStreamSynchronize(stream);
        for (size_t s = 0; s < kDagStreams; ++s) {
            if (dag_streams[s]) (void)hipStreamSynchronize(dag_streams[s]);
        }
        graph_cache.destroy();
        blas_lt.destroy();
        if (prof_ev1) (void)hipEventDestroy(prof_ev1);
        if (prof_ev0) (void)hipEventDestroy(prof_ev0);
        if (comm_done_ev) (void)hipEventDestroy(comm_done_ev);
        if (comm_ready_ev) (void)hipEventDestroy(comm_ready_ev);
        for (size_t s = 0; s < kDagStreams; ++s) {
            if (dag_done_ev[s]) (void)hipEventDestroy(dag_done_ev[s]);
            if (dag_streams[s]) (void)hipStreamDestroy(dag_streams[s]);
        }
        if (dag_ready_ev) (void)hipEventDestroy(dag_ready_ev);
        if (f32_tmp_out) (void)hipFree(f32_tmp_out);
        if (f32_tmp_c) (void)hipFree(f32_tmp_c);
        if (f32_tmp_b) (void)hipFree(f32_tmp_b);
        if (f32_tmp_a) (void)hipFree(f32_tmp_a);
        if (gemm_out_f32) (void)hipFree(gemm_out_f32);
        if (cast_b) (void)hipFree(cast_b);
        if (cast_a) (void)hipFree(cast_a);
        if (host_val) (void)hipHostFree(host_val);
        if (dev_val) (void)hipFree(dev_val);
        if (reduce_scratch) (void)hipFree(reduce_scratch);
        if (invalid) (void)hipFree(invalid);
        if (blas) (void)rocblas_destroy_handle(blas);
        if (comm_stream) (void)hipStreamDestroy(comm_stream);
        if (stream) (void)hipStreamDestroy(stream);
    }

    int sync() {
        const int rc = rocm_dev::hip_status(hipStreamSynchronize(main_stream));
        const int earlier = lost_error.exchange(HE_OK);
        return rc != HE_OK ? rc : earlier;
    }

    // `sync` for other threads. It does not hold `capture_mu` while it waits: the stream may itself wait for work that
    // another thread adds only after it gets this lock.
    int sync_from_any_thread() {
        hipEvent_t ev = nullptr;
        HE_TRY(rocm_dev::hip_status(hipEventCreateWithFlags(&ev, hipEventDisableTiming)));
        int rc = HE_OK;
        {
            std::lock_guard<std::mutex> lk(graph_cache.capture_mu);
            rc = rocm_dev::hip_status(hipEventRecord(ev, main_stream));
        }
        if (rc == HE_OK) rc = rocm_dev::hip_status(hipEventSynchronize(ev));
        (void)hipEventDestroy(ev);
        const int earlier = lost_error.exchange(HE_OK);
        return rc != HE_OK ? rc : earlier;
    }

    // For callers that cannot return an error: a later call returns it.
    void keep_error(int rc) {
        if (rc != HE_OK) lost_error = rc;
    }

    int allocate(float **ptr, size_t n) {
        if (!ptr) return HE_INVALID;
        if (n > SIZE_MAX / sizeof(float)) return HE_ALLOC;
        const size_t bytes = n == 0 ? 16 : n * sizeof(float);
        return rocm_dev::hip_status(hipMalloc(reinterpret_cast<void **>(ptr), bytes));
    }

    void release(float *ptr) {
        if (ptr) (void)hipFree(ptr);
    }

    int allocate_bytes(void **ptr, size_t bytes) {
        if (!ptr) return HE_INVALID;
        return rocm_dev::hip_status(hipMalloc(ptr, bytes > 0 ? bytes : 16));
    }

    void release_bytes(void *ptr) {
        if (ptr) (void)hipFree(ptr);
    }

    int write(float *dst, const float *src, size_t n) {
        if (n == 0) return HE_OK;
        HE_TRY(rocm_dev::hip_status(
            hipMemcpyAsync(dst, src, n * sizeof(float), hipMemcpyHostToDevice, stream)));
        return sync();
    }

    int read(const float *src, float *dst, size_t n) {
        if (n == 0) return HE_OK;
        HE_TRY(rocm_dev::hip_status(
            hipMemcpyAsync(dst, src, n * sizeof(float), hipMemcpyDeviceToHost, stream)));
        return sync();
    }

    int write_bytes(void *dst, const uint8_t *src, size_t bytes) {
        if (bytes == 0) return HE_OK;
        HE_TRY(rocm_dev::hip_status(
            hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream)));
        return sync();
    }

    int read_bytes(const void *src, uint8_t *dst, size_t bytes) {
        if (bytes == 0) return HE_OK;
        HE_TRY(rocm_dev::hip_status(
            hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream)));
        return sync();
    }

    int register_custom_op(const char *name, HemeCustomOpFn fn, void *user_data,
                           uint64_t *op_id_out) {
        for (size_t i = 0; i < custom_ops.size(); ++i) {
            if (custom_ops[i].name == name) {
                invalidate_caches();
                custom_ops[i].fn = fn;
                custom_ops[i].user_data = user_data;
                *op_id_out = static_cast<uint64_t>(i + 1);
                return HE_OK;
            }
        }
        custom_ops.push_back(CustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    // --- Capture-safe reusable scratch allocators ---

    template <typename T>
    int grow_dev_buf(T *&ptr, size_t &cap, size_t need) {
        if (need == 0 || cap >= need) return HE_OK;
        if (is_capturing()) return HE_ALLOC;
        if (ptr) {
            invalidate_caches();
            (void)hipFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        HE_TRY(rocm_dev::hip_status(hipMalloc(reinterpret_cast<void **>(&ptr), need)));
        cap = need;
        return HE_OK;
    }

    int ensure_cast_scratch(size_t need_a_bytes, size_t need_b_bytes) {
        HE_TRY(grow_dev_buf(cast_a, cast_a_bytes, need_a_bytes));
        return grow_dev_buf(cast_b, cast_b_bytes, need_b_bytes);
    }

    int ensure_gemm_out_scratch(size_t need_bytes) {
        return grow_dev_buf(gemm_out_f32, gemm_out_bytes, need_bytes);
    }

    int ensure_f32_tmp(size_t needed_floats) {
        if (needed_floats == 0 || f32_tmp_cap >= needed_floats) return HE_OK;
        if (is_capturing()) return HE_ALLOC;
        if (f32_tmp_a || f32_tmp_b || f32_tmp_c || f32_tmp_out) {
            invalidate_caches();
            if (f32_tmp_a) { (void)hipFree(f32_tmp_a); f32_tmp_a = nullptr; }
            if (f32_tmp_b) { (void)hipFree(f32_tmp_b); f32_tmp_b = nullptr; }
            if (f32_tmp_c) { (void)hipFree(f32_tmp_c); f32_tmp_c = nullptr; }
            if (f32_tmp_out) { (void)hipFree(f32_tmp_out); f32_tmp_out = nullptr; }
            f32_tmp_cap = 0;
        }
        const size_t bytes = needed_floats * sizeof(float);
        HE_TRY(rocm_dev::hip_status(hipMalloc(reinterpret_cast<void **>(&f32_tmp_a), bytes)));
        HE_TRY(rocm_dev::hip_status(hipMalloc(reinterpret_cast<void **>(&f32_tmp_b), bytes)));
        HE_TRY(rocm_dev::hip_status(hipMalloc(reinterpret_cast<void **>(&f32_tmp_c), bytes)));
        HE_TRY(rocm_dev::hip_status(hipMalloc(reinterpret_cast<void **>(&f32_tmp_out), bytes)));
        f32_tmp_cap = needed_floats;
        return HE_OK;
    }

    int ensure_scratch_for(const Slot *slots, uint64_t count, bool &has_typed_out) {
        if (slots != scratch_slots_ptr) {
            scratch_slots_ptr = slots;
            scratch_checked_count = 0;
            first_typed_slot = UINT64_MAX;
        }
        size_t need_cast_a = 0, need_cast_b = 0, need_gemm_out = 0, need_tmp = 0;
        uint64_t new_first_typed = first_typed_slot;
        for (uint64_t j = scratch_checked_count; j < count; ++j) {
            if (slots[j].dtype != HE_DTYPE_F32 && j < new_first_typed) new_first_typed = j;
            const auto &s = slots[j].spec;
            if (s.op == HE_MATMUL) {
                const uint32_t a_dt = slots[s.a].dtype;
                const uint32_t b_dt = slots[s.b].dtype;
                const uint32_t o_dt = slots[j].dtype;
                const uint64_t a_el = slots[s.a].spec.count > (s.rows * s.inner)
                                          ? slots[s.a].spec.count
                                          : (s.rows * s.inner);
                const uint64_t b_el = slots[s.b].spec.count > (s.inner * s.cols)
                                          ? slots[s.b].spec.count
                                          : (s.inner * s.cols);
                const bool native_half = (a_dt == HE_DTYPE_F16 && b_dt == HE_DTYPE_F16) ||
                                         (a_dt == HE_DTYPE_BF16 && b_dt == HE_DTYPE_BF16);
                const bool pedantic_f32 =
                    (a_dt == HE_DTYPE_F32 && b_dt == HE_DTYPE_F32 && math_mode == HE_MATH_PEDANTIC_F32);
                if (!native_half && !pedantic_f32) {
                    const size_t ab = static_cast<size_t>(a_el) * sizeof(float);
                    const size_t bb = static_cast<size_t>(b_el) * sizeof(float);
                    if (ab > need_cast_a) need_cast_a = ab;
                    if (bb > need_cast_b) need_cast_b = bb;
                }
                if (o_dt != HE_DTYPE_F32) {
                    const size_t ob = static_cast<size_t>(s.count) * sizeof(float);
                    if (ob > need_gemm_out) need_gemm_out = ob;
                }
            } else if (s.op == HE_LOG_SOFTMAX || s.op == HE_RAND_UNIFORM ||
                       s.op == HE_SCATTER_ADD || s.op == HE_INDEX_ADD) {
                const bool has_a = has_a_operand(s);
                const bool has_b = has_b_operand(s);
                const bool has_c = has_c_operand(s);
                const bool any_typed =
                    slots[j].dtype != HE_DTYPE_F32 ||
                    (has_a && slots[s.a].dtype != HE_DTYPE_F32) ||
                    (has_b && slots[s.b].dtype != HE_DTYPE_F32) ||
                    (has_c && slots[s.c].dtype != HE_DTYPE_F32);
                if (any_typed) {
                    const uint64_t words = s.op == HE_SCATTER_ADD || s.op == HE_INDEX_ADD ? 2 * s.count : s.count;
                    if (words > need_tmp) need_tmp = static_cast<size_t>(words);
                    if (has_a && slots[s.a].spec.count > need_tmp)
                        need_tmp = static_cast<size_t>(slots[s.a].spec.count);
                    if (has_b && slots[s.b].spec.count > need_tmp)
                        need_tmp = static_cast<size_t>(slots[s.b].spec.count);
                    if (has_c && slots[s.c].spec.count > need_tmp)
                        need_tmp = static_cast<size_t>(slots[s.c].spec.count);
                }
            }
        }
        if (need_cast_a > 0 || need_cast_b > 0) {
            HE_TRY(ensure_cast_scratch(need_cast_a, need_cast_b));
        }
        if (need_gemm_out > 0) {
            HE_TRY(ensure_gemm_out_scratch(need_gemm_out));
        }
        if (need_tmp > 0) {
            HE_TRY(ensure_f32_tmp(need_tmp));
        }
        if (count > scratch_checked_count) {
            scratch_checked_count = count;
            first_typed_slot = new_first_typed;
        }
        has_typed_out = (storage_dtype != HE_DTYPE_F32) || (first_typed_slot < count);
        return HE_OK;
    }

    // --- Typed rocBLAS GEMM (zero-cast F16/BF16, TF32, FP8 rounding, mixed dtypes, trans_a/b) ---

    static rocblas_datatype rb_dtype_for(uint32_t dt) {
        if (dt == HE_DTYPE_F16) return rocblas_datatype_f16_r;
        if (dt == HE_DTYPE_BF16) return rocblas_datatype_bf16_r;
        return rocblas_datatype_f32_r;
    }

    int prepare_f32_gemm_operand(uint32_t dt, uint64_t cnt, const void *src,
                                 void *scratch, const float *&out_ptr) {
        if (dt != HE_DTYPE_F32) {
            HE_TRY(rocm_dev::launch_cast(stream, dt, HE_DTYPE_F32, cnt, src, scratch));
            out_ptr = static_cast<const float *>(scratch);
            return HE_OK;
        }
        const auto *fsrc = static_cast<const float *>(src);
        if (math_mode == HE_MATH_PEDANTIC_F32) {
            out_ptr = fsrc;
            return HE_OK;
        }
        auto *fdst = static_cast<float *>(scratch);
        const unsigned blocks = rocm_dev::vec4_grid(
            cnt, rocm_dev::aligned16(fsrc) && rocm_dev::aligned16(fdst));
        if (math_mode == HE_MATH_TF32) {
            rocm_dev::round_f32_kernel<HE_MATH_TF32><<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                cnt, fsrc, fdst);
        } else if (math_mode == HE_MATH_FP8_E4M3) {
            rocm_dev::round_f32_kernel<HE_MATH_FP8_E4M3><<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                cnt, fsrc, fdst);
        } else if (math_mode == HE_MATH_FP8_E5M2) {
            rocm_dev::round_f32_kernel<HE_MATH_FP8_E5M2><<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                cnt, fsrc, fdst);
        } else {
            out_ptr = fsrc;
            return HE_OK;
        }
        HE_TRY(rocm_dev::hip_status(hipGetLastError()));
        out_ptr = fdst;
        return HE_OK;
    }

    int launch_matmul_typed(const HemeSpec &s, uint32_t a_dt, uint32_t b_dt, uint32_t out_dt,
                            const void *a, const void *b, void *out,
                            bool trans_a = false, bool trans_b = false,
                            const void *bias = nullptr) {
        // Integers, and F64 mixed with other types, do not fit in F32.
        const bool all_f64 = a_dt == HE_DTYPE_F64 && b_dt == HE_DTYPE_F64 && out_dt == HE_DTYPE_F64;
        if (!all_f64 && rocm_dev::value_dtype(a_dt, b_dt, out_dt) != HE_DTYPE_F32) {
            if (bias != nullptr) return HE_UNSUPPORTED;
            const unsigned blocks = rocm_dev::grid_size((s.count + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            rocm_dev::typed_matmul_kernel<<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                s, a_dt, b_dt, out_dt, a, b, out, trans_a, trans_b);
            return rocm_dev::hip_status(hipGetLastError());
        }

        const rocblas_int n = static_cast<rocblas_int>(s.cols);
        const rocblas_int k = static_cast<rocblas_int>(s.inner);
        const uint64_t lhs_elems = s.rows * s.inner;
        const uint64_t rhs_elems = s.inner * s.cols;
        const uint64_t dst_elems = s.rows * s.cols;
        const uint64_t batches = s.count / dst_elems;
        const rocblas_operation op_a = trans_a ? rocblas_operation_transpose : rocblas_operation_none;
        const rocblas_operation op_b = trans_b ? rocblas_operation_transpose : rocblas_operation_none;
        const rocblas_int ldb = trans_b ? k : n;
        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Native IEEE-754 double GEMM via rocblas_dgemm / rocblas_dgemm_strided_batched.
        if (all_f64) {
            const double dalpha = 1.0, dbeta = 0.0;
            const rocblas_int rm = static_cast<rocblas_int>(s.rows);
            const rocblas_int lda = trans_a ? rm : k;
            if (batches == 1) {
                return rocblas_dgemm(blas, op_b, op_a, n, rm, k, &dalpha,
                                     static_cast<const double *>(b), ldb,
                                     static_cast<const double *>(a), lda,
                                     &dbeta, static_cast<double *>(out), n) == rocblas_status_success
                           ? HE_OK : HE_BLAS;
            }
            const BatchLayout layout = batch_layout(s);
            if (layout == BatchLayout::Paired && batches <= static_cast<uint64_t>(INT_MAX)) {
                return rocblas_dgemm_strided_batched(
                           blas, op_b, op_a, n, rm, k, &dalpha,
                           static_cast<const double *>(b), ldb, static_cast<rocblas_stride>(rhs_elems),
                           static_cast<const double *>(a), lda, static_cast<rocblas_stride>(lhs_elems),
                           &dbeta, static_cast<double *>(out), n, static_cast<rocblas_stride>(dst_elems),
                           static_cast<rocblas_int>(batches)) == rocblas_status_success
                           ? HE_OK : HE_BLAS;
            }
            const auto *ad = static_cast<const double *>(a);
            const auto *bd = static_cast<const double *>(b);
            auto *od = static_cast<double *>(out);
            for (uint64_t bi = 0; bi < batches; ++bi) {
                if (rocblas_dgemm(blas, op_b, op_a, n, rm, k, &dalpha,
                                  bd + offset(s, bi, s.right) * rhs_elems, ldb,
                                  ad + offset(s, bi, s.left) * lhs_elems, lda,
                                  &dbeta, od + bi * dst_elems, n) != rocblas_status_success) {
                    return HE_BLAS;
                }
            }
            return HE_OK;
        }

        // Configure native TF32 mode when supported by rocBLAS 4+.
        rocm_dev::rocm_configure_tf32(blas, math_mode);

        const bool native_fp8 = (a_dt == HE_DTYPE_F8_E4M3 || a_dt == HE_DTYPE_F8_E5M2) &&
                                (b_dt == HE_DTYPE_F8_E4M3 || b_dt == HE_DTYPE_F8_E5M2);
        const bool native_half = (a_dt == HE_DTYPE_F16 && b_dt == HE_DTYPE_F16) ||
                                 (a_dt == HE_DTYPE_BF16 && b_dt == HE_DTYPE_BF16);
        const bool f32_to_half = (a_dt == HE_DTYPE_F32 && b_dt == HE_DTYPE_F32) &&
                                 (math_mode == HE_MATH_FP16 || math_mode == HE_MATH_BF16);

        // Row-major C[rows, n] = op(A)[rows, k] * op(B)[k, n]
        // becomes col-major C^T[n, rows] = op(B)^T[n, k] * op(A)^T[k, rows].
        auto run_gemm = [&](const void *lhs, const void *rhs, void *dst,
                            uint64_t eff_rows, uint64_t bc_u64, bool batched) -> int {
            // Fast path: native hipBLASLt FP8 / FP16 / BF16 / F32 GEMM with fused BIAS epilogue.
            if ((native_fp8 || bias != nullptr) &&
                blas_lt.try_gemm(stream, a_dt, b_dt, out_dt,
                                 static_cast<int64_t>(eff_rows), static_cast<int64_t>(s.cols),
                                 static_cast<int64_t>(s.inner), trans_a, trans_b,
                                 lhs, rhs, dst, bias,
                                 batched ? static_cast<int64_t>(bc_u64) : 1LL,
                                 batched ? static_cast<int64_t>(lhs_elems) : 0LL,
                                 batched ? static_cast<int64_t>(rhs_elems) : 0LL,
                                 batched ? static_cast<int64_t>(dst_elems) : 0LL)) {
                return HE_OK;
            }
            if (bias != nullptr) return HE_UNSUPPORTED;

            const rocblas_int rm = static_cast<rocblas_int>(eff_rows);
            const rocblas_int lda = trans_a ? rm : k;
            const rocblas_int bc = static_cast<rocblas_int>(bc_u64);
            const rocblas_stride sa = static_cast<rocblas_stride>(lhs_elems);
            const rocblas_stride sb = static_cast<rocblas_stride>(rhs_elems);
            const rocblas_stride sc = static_cast<rocblas_stride>(dst_elems);
            const uint64_t a_cnt = bc_u64 * eff_rows * s.inner;
            const uint64_t b_cnt = bc_u64 * s.inner * s.cols;
            const uint64_t o_cnt = bc_u64 * eff_rows * s.cols;

            auto emit_ex = [&](const void *rhs_p, const void *lhs_p, rocblas_datatype in_rb,
                               void *dst_p, rocblas_datatype out_rb) -> rocblas_status {
                if (batched) {
                    return rocblas_gemm_strided_batched_ex(
                        blas, op_b, op_a, n, rm, k, &alpha,
                        rhs_p, in_rb, ldb, sb, lhs_p, in_rb, lda, sa, &beta,
                        dst_p, out_rb, n, sc, dst_p, out_rb, n, sc,
                        bc, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0u);
                }
                return rocblas_gemm_ex(
                    blas, op_b, op_a, n, rm, k, &alpha,
                    rhs_p, in_rb, ldb, lhs_p, in_rb, lda, &beta,
                    dst_p, out_rb, n, dst_p, out_rb, n,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0u);
            };
            auto emit_sgemm = [&](const float *fb, const float *fa, float *dst_p) -> rocblas_status {
                if (batched) {
                    return rocblas_sgemm_strided_batched(
                        blas, op_b, op_a, n, rm, k, &alpha,
                        fb, ldb, sb, fa, lda, sa, &beta, dst_p, n, sc, bc);
                }
                return rocblas_sgemm(blas, op_b, op_a, n, rm, k, &alpha,
                                     fb, ldb, fa, lda, &beta, dst_p, n);
            };

            if (native_half || f32_to_half) {
                const uint32_t half_dt = native_half
                    ? a_dt
                    : static_cast<uint32_t>((math_mode == HE_MATH_FP16) ? HE_DTYPE_F16 : HE_DTYPE_BF16);
                const rocblas_datatype in_rb = rb_dtype_for(half_dt);
                const void *lhs_h = lhs;
                const void *rhs_h = rhs;
                if (!native_half) {
                    HE_TRY(ensure_cast_scratch(static_cast<size_t>(a_cnt) * sizeof(uint16_t),
                                               static_cast<size_t>(b_cnt) * sizeof(uint16_t)));
                    HE_TRY(rocm_dev::launch_cast(stream, HE_DTYPE_F32, half_dt, a_cnt, lhs, cast_a));
                    HE_TRY(rocm_dev::launch_cast(stream, HE_DTYPE_F32, half_dt, b_cnt, rhs, cast_b));
                    lhs_h = cast_a;
                    rhs_h = cast_b;
                }
                if (out_dt == HE_DTYPE_F32 || out_dt == half_dt) {
                    const rocblas_status st = emit_ex(rhs_h, lhs_h, in_rb, dst, rb_dtype_for(out_dt));
                    if (st == rocblas_status_success) return HE_OK;
                    if (out_dt == HE_DTYPE_F32) return HE_BLAS;
                }
                HE_TRY(ensure_gemm_out_scratch(static_cast<size_t>(o_cnt) * sizeof(float)));
                if (emit_ex(rhs_h, lhs_h, in_rb, gemm_out_f32, rocblas_datatype_f32_r) != rocblas_status_success) {
                    return HE_BLAS;
                }
                return rocm_dev::launch_cast(stream, HE_DTYPE_F32, out_dt, o_cnt, gemm_out_f32, dst);
            }

            const bool need_a = (a_dt != HE_DTYPE_F32) || (math_mode != HE_MATH_PEDANTIC_F32);
            const bool need_b = (b_dt != HE_DTYPE_F32) || (math_mode != HE_MATH_PEDANTIC_F32);
            if (need_a || need_b) {
                HE_TRY(ensure_cast_scratch(need_a ? static_cast<size_t>(a_cnt) * sizeof(float) : 0,
                                           need_b ? static_cast<size_t>(b_cnt) * sizeof(float) : 0));
            }
            const float *fa = nullptr;
            const float *fb = nullptr;
            HE_TRY(prepare_f32_gemm_operand(a_dt, a_cnt, lhs, cast_a, fa));
            HE_TRY(prepare_f32_gemm_operand(b_dt, b_cnt, rhs, cast_b, fb));

            if (out_dt == HE_DTYPE_F32) {
                return emit_sgemm(fb, fa, static_cast<float *>(dst)) == rocblas_status_success
                    ? HE_OK : HE_BLAS;
            }
            HE_TRY(ensure_gemm_out_scratch(static_cast<size_t>(o_cnt) * sizeof(float)));
            if (emit_sgemm(fb, fa, gemm_out_f32) != rocblas_status_success) return HE_BLAS;
            return rocm_dev::launch_cast(stream, HE_DTYPE_F32, out_dt, o_cnt, gemm_out_f32, dst);
        };

        if (batches == 1) return run_gemm(a, b, out, s.rows, 1ULL, false);

        const BatchLayout layout = batch_layout(s);
        if (layout == BatchLayout::SharedRight && !trans_a &&
            batches <= static_cast<uint64_t>(INT_MAX) / s.rows) {
            return run_gemm(a, b, out, batches * s.rows, 1ULL, false);
        }

        if (layout == BatchLayout::Paired && batches <= static_cast<uint64_t>(INT_MAX)) {
            return run_gemm(a, b, out, s.rows, batches, true);
        }

        uint64_t a_mat_b = 0, b_mat_b = 0, o_mat_b = 0;
        dtype_byte_size(a_dt, lhs_elems, a_mat_b);
        dtype_byte_size(b_dt, rhs_elems, b_mat_b);
        dtype_byte_size(out_dt, dst_elems, o_mat_b);
        const auto *a_u8 = static_cast<const uint8_t *>(a);
        const auto *b_u8 = static_cast<const uint8_t *>(b);
        auto *o_u8 = static_cast<uint8_t *>(out);
        for (uint64_t bi = 0; bi < batches; ++bi) {
            const void *lhs = a_u8 + offset(s, bi, s.left) * a_mat_b;
            const void *rhs = b_u8 + offset(s, bi, s.right) * b_mat_b;
            HE_TRY(run_gemm(lhs, rhs, o_u8 + bi * o_mat_b, s.rows, 1ULL, false));
        }
        return HE_OK;
    }

    // --- Single-operation F32 compute dispatch ---

    int compute(const HemeSpec &s, const float *a, const float *b, const float *c, float *out) {
        if (s.op == HE_MATMUL) {
            return launch_matmul_typed(s, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, a, b, out);
        }
        if (s.op == HE_COPY) {
            return rocm_dev::hip_status(
                hipMemcpyAsync(out, a, s.count * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        const unsigned blocks_1d =
            rocm_dev::grid_size((s.count + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);

        if (is_unary_op(s.op)) {
            const unsigned ublocks = rocm_dev::vec4_grid(
                s.count, rocm_dev::aligned16(a) && rocm_dev::aligned16(out));
            if (s.op == HE_GELU) {
                rocm_dev::gelu_kernel<<<ublocks, rocm_dev::kBlockSize, 0, stream>>>(s.count, a, out);
            } else if (is_basic_unary_op(s.op)) {
                rocm_dev::unary_basic_kernel<<<ublocks, rocm_dev::kBlockSize, 0, stream>>>(
                    s.op, s.count, a, out);
            } else if (s.op == HE_ABS || s.op == HE_SIGN || s.op == HE_RSQRT ||
                       s.op == HE_FLOOR || s.op == HE_CEIL || s.op == HE_ROUND || s.op == HE_SILU) {
                rocm_dev::unary_ext_simple_kernel<<<ublocks, rocm_dev::kBlockSize, 0, stream>>>(
                    s.op, s.count, a, out);
            } else {
                rocm_dev::unary_kernel<<<ublocks, rocm_dev::kBlockSize, 0, stream>>>(
                    s.op, s.count, a, out);
            }
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (is_binary_op(s.op)) {
            if (s.rank == 0) {
                const unsigned bblocks = rocm_dev::vec4_grid(
                    s.count, rocm_dev::aligned16(a) && rocm_dev::aligned16(b) && rocm_dev::aligned16(out));
                if (is_basic_binary_op(s.op)) {
                    rocm_dev::binary_flat_basic_kernel<<<bblocks, rocm_dev::kBlockSize, 0, stream>>>(
                        s.op, s.count, a, b, out);
                } else {
                    rocm_dev::binary_flat_kernel<<<bblocks, rocm_dev::kBlockSize, 0, stream>>>(
                        s.op, s.count, a, b, out);
                }
            } else if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0) {
                const unsigned sblocks = rocm_dev::vec4_grid(
                    s.count, rocm_dev::aligned16(a) && rocm_dev::aligned16(out));
                rocm_dev::binary_scalar_kernel<<<sblocks, rocm_dev::kBlockSize, 0, stream>>>(
                    s.op, s.count, true, a, b, out);
            } else if (s.rank == 1 && s.left[0] == 0 && s.right[0] == 1) {
                const unsigned sblocks = rocm_dev::vec4_grid(
                    s.count, rocm_dev::aligned16(b) && rocm_dev::aligned16(out));
                rocm_dev::binary_scalar_kernel<<<sblocks, rocm_dev::kBlockSize, 0, stream>>>(
                    s.op, s.count, false, a, b, out);
            } else if (is_basic_binary_op(s.op) && s.rank == 2 &&
                       s.left[0] == s.dims[1] && s.left[1] == 1 && (s.dims[1] & 3ULL) == 0ULL &&
                       rocm_dev::aligned16(a) && rocm_dev::aligned16(out) &&
                       ((s.right[0] == 0 && s.right[1] == 1 && rocm_dev::aligned16(b)) ||
                        (s.right[0] == 1 && s.right[1] == 0))) {
                const bool col_bc = (s.right[0] == 1 && s.right[1] == 0);
                const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
                dim3 grid, block;
                rocm_dev::make_grid2d(rows, quads, grid, block, col_bc ? 1u : 4u);
                rocm_dev::broadcast2d_vec4_kernel<<<grid, block, 0, stream>>>(
                    s.op, rows, quads, col_bc, a, b, out);
            } else {
                rocm_dev::binary_strided_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                    s, a, b, out);
            }
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_GATHER) {
            uint64_t tb = 0, tr = 0, tc = 0;
            uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if (s.rank == 1 && s.left[0] == 0) {
                const unsigned fblocks = rocm_dev::vec4_grid(s.count, rocm_dev::aligned16(out));
                rocm_dev::fill_scalar_kernel<<<fblocks, rocm_dev::kBlockSize, 0, stream>>>(
                    s.count, a, out);
            } else if (match_transpose_spec(s, tb, tr, tc)) {
                const dim3 grid(rocm_dev::grid_size((tr + 31ULL) / 32ULL),
                                rocm_dev::grid_size((tc + 31ULL) / 32ULL),
                                rocm_dev::grid_size(tb));
                if ((tr & 3ULL) == 0ULL && (tc & 3ULL) == 0ULL &&
                    rocm_dev::aligned16(a) && rocm_dev::aligned16(out)) {
                    rocm_dev::transpose_vec4_kernel<<<grid, dim3(8u, 32u), 0, stream>>>(
                        tb, tr, tc, a, out);
                } else {
                    rocm_dev::transpose_tiled_kernel<<<grid, dim3(32u, 8u), 0, stream>>>(
                        tb, tr, tc, a, out);
                }
            } else if (match_permute_0213_spec(s, p0, p1, p2, p3)) {
                const bool vec4 = (p3 & 3ULL) == 0ULL &&
                                  rocm_dev::aligned16(a) && rocm_dev::aligned16(out);
                const unsigned tx = rocm_dev::tile_tx(vec4 ? (p3 >> 2) : p3);
                const unsigned ty = rocm_dev::kBlockSize / tx;
                const dim3 block(tx, ty);
                const dim3 grid(rocm_dev::grid_size((p2 + ty - 1ULL) / ty),
                                rocm_dev::grid_size(p1),
                                rocm_dev::grid_size(p0));
                rocm_dev::permute_0213_kernel<<<grid, block, 0, stream>>>(p0, p1, p2, p3, a, out);
            } else {
                rocm_dev::gather_strided_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                    s, a, out);
            }
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD) {
            if (s.rank == 4 && s.dims[0] > 0 && s.dims[1] > 0 && s.dims[2] > 0 &&
                s.dims[3] > 0 && s.rows > 0 && s.cols > 0) {
                uint64_t sh = 1, ph = 0, sw = 1, pw = 0, dh = 1, dw = 1;
                window_params(s, sh, ph, sw, pw, dh, dw);
                const uint64_t B = s.dims[0], H = s.dims[1], W = s.dims[2], C = s.dims[3];
                const bool vec4 = (C & 3ULL) == 0ULL &&
                                  rocm_dev::aligned16(a) && rocm_dev::aligned16(out);
                const unsigned tx = rocm_dev::tile_tx(vec4 ? (C >> 2) : C);
                const unsigned ty = rocm_dev::kBlockSize / tx;
                const dim3 block(tx, ty);
                if (s.op == HE_UNFOLD) {
                    const dim3 grid(rocm_dev::grid_size((s.cols + ty - 1ULL) / ty),
                                    rocm_dev::grid_size(s.rows),
                                    rocm_dev::grid_size(B));
                    rocm_dev::unfold_nhwc_kernel<<<grid, block, 0, stream>>>(
                        B, H, W, C, s.rows, s.cols, s.left[0], s.left[1],
                        sh, sw, ph, pw, dh, dw, a, out);
                } else {
                    const dim3 grid(rocm_dev::grid_size((W + ty - 1ULL) / ty),
                                    rocm_dev::grid_size(H),
                                    rocm_dev::grid_size(B));
                    rocm_dev::fold_nhwc_kernel<<<grid, block, 0, stream>>>(
                        B, H, W, C, s.rows, s.cols, s.left[0], s.left[1],
                        sh, sw, ph, pw, dh, dw, a, out);
                }
            } else {
                rocm_dev::window_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(s, a, out);
            }
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_SLICE) {
            rocm_dev::slice_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s.rows, s.left[0], s.left[1], s.cols, s.left[2], s.inner, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_CONCAT) {
            rocm_dev::concat_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s.rows, s.left[0], s.left[1], s.inner, a, b, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_PAD) {
            rocm_dev::pad_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s.rows, s.cols, s.left[0], s.left[1], s.left[2],
                static_cast<uint32_t>(s.flags), s.inner, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_SELECT) {
            const unsigned sel_blocks = rocm_dev::vec4_grid(
                s.count, rocm_dev::aligned16(a) && rocm_dev::aligned16(b) &&
                         rocm_dev::aligned16(c) && rocm_dev::aligned16(out));
            rocm_dev::select_kernel<<<sel_blocks, rocm_dev::kBlockSize, 0, stream>>>(
                s.count, a, b, c, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_RAND_UNIFORM) {
            rocm_dev::rand_uniform_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s.count, a, b, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            if (s.inner == 1 && s.count <= rocm_dev::kMaxReduceRows && s.cols >= 8192) {
                uint64_t parts = (s.cols + 2047) / 2048;
                if (parts > rocm_dev::kMaxReduceParts) parts = rocm_dev::kMaxReduceParts;
                const dim3 pgrid(static_cast<unsigned>(parts), static_cast<unsigned>(s.count), 1u);
                rocm_dev::reduce_part_kernel<<<pgrid, rocm_dev::kBlockSize, 0, stream>>>(
                    a, reduce_scratch, s.cols, parts);
                HE_TRY(rocm_dev::hip_status(hipGetLastError()));
                rocm_dev::reduce_finish_kernel<<<static_cast<unsigned>(s.count), rocm_dev::kBlockSize, 0, stream>>>(
                    reduce_scratch, out, parts, s.cols, s.op == HE_MEAN);
            } else if (s.inner == 1 && s.count >= 16ULL && s.cols <= 1024ULL &&
                       (s.cols & 3ULL) == 0ULL && rocm_dev::aligned16(a)) {
                const dim3 block(32u, 8u);
                const unsigned grid = rocm_dev::grid_size((s.count + 7ULL) / 8ULL);
                rocm_dev::reduce_wave_vec4_kernel<<<grid, block, 0, stream>>>(
                    s.count, s.cols >> 2, s.op == HE_MEAN, a, out);
            } else if (s.inner > 1ULL && (s.inner & 3ULL) == 0ULL &&
                       rocm_dev::aligned16(a) && rocm_dev::aligned16(out)) {
                return rocm_dev::launch_reduce_col_vec4(
                    stream, s.count / s.inner, s.cols, s.inner >> 2, s.op == HE_MEAN, a, out);
            } else if (s.inner >= 8ULL) {
                const dim3 block(32u, 8u);
                const dim3 grid(rocm_dev::grid_size((s.inner + 31ULL) / 32ULL),
                                rocm_dev::grid_size(s.count / s.inner));
                rocm_dev::reduce_col_scalar_kernel<<<grid, block, 0, stream>>>(
                    s.count / s.inner, s.cols, s.inner, s.op == HE_MEAN, a, out);
            } else {
                rocm_dev::reduce_sum_mean_kernel<<<rocm_dev::grid_size(s.count), rocm_dev::kBlockSize, 0, stream>>>(
                    s, a, out);
            }
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            rocm_dev::log_softmax_kernel<<<rocm_dev::grid_size(rows), rocm_dev::kBlockSize, 0, stream>>>(
                s, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_REDUCE_MAX || s.op == HE_REDUCE_MIN) {
            rocm_dev::reduce_minmax_kernel<<<rocm_dev::grid_size(s.count), rocm_dev::kBlockSize, 0, stream>>>(
                s, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_REDUCE_PROD) {
            rocm_dev::reduce_prod_kernel<<<rocm_dev::grid_size(s.count), rocm_dev::kBlockSize, 0, stream>>>(
                s, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_ARGMAX || s.op == HE_ARGMIN) {
            rocm_dev::reduce_arg_kernel<<<rocm_dev::grid_size(s.count), rocm_dev::kBlockSize, 0, stream>>>(
                s, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_GATHER_AXIS) {
            rocm_dev::gather_axis_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s.rows, s.left[0], s.cols, s.inner, a, b, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_SCATTER_ADD) {
            HE_TRY(rocm_dev::hip_status(
                hipMemcpyAsync(out, a, s.count * sizeof(float), hipMemcpyDeviceToDevice, stream)));
            const uint64_t work = s.rows * s.cols * s.inner;
            const unsigned wblocks =
                rocm_dev::grid_size((work + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            rocm_dev::scatter_add_kernel<<<wblocks, rocm_dev::kBlockSize, 0, stream>>>(
                s.rows, s.left[0], s.cols, s.inner, b, c, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_INDEX_SELECT) {
            rocm_dev::index_select_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s.rows, s.left[0], s.cols, s.inner, a, b, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_INDEX_ADD) {
            HE_TRY(rocm_dev::hip_status(
                hipMemcpyAsync(out, a, s.count * sizeof(float), hipMemcpyDeviceToDevice, stream)));
            const uint64_t work = s.rows * s.cols * s.inner;
            const unsigned wblocks =
                rocm_dev::grid_size((work + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            rocm_dev::index_add_kernel<<<wblocks, rocm_dev::kBlockSize, 0, stream>>>(
                s.rows, s.left[0], s.cols, s.inner, b, c, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            const unsigned sblocks =
                rocm_dev::grid_size((slices + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            rocm_dev::topk_indices_kernel<<<sblocks, rocm_dev::kBlockSize, 0, stream>>>(
                s.rows, s.cols, s.left[0], s.inner, s.flags != 0, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        return HE_INVALID;
    }

    // --- ABI v4 typed slot dispatch ---

    int compute_slot(const Slot *slots, uint64_t idx,
                     uint64_t a_slot, uint64_t b_slot, uint64_t c_slot,
                     bool trans_a = false, bool trans_b = false) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;
        if (s.op == HE_CAST) {
            return rocm_dev::launch_cast(stream, slots[a_slot].dtype, dst.dtype, s.count,
                                         slots[a_slot].raw(), dst.raw());
        }
        if (s.op == HE_COPY) {
            if (dst.byte_size == 0) return HE_OK;
            return rocm_dev::hip_status(
                hipMemcpyAsync(dst.raw(), slots[a_slot].raw(),
                               static_cast<size_t>(dst.byte_size),
                               hipMemcpyDeviceToDevice, stream));
        }
        if (s.op == HE_QMATMUL) {
            const bool has_c = has_c_operand(s);
            return rocm_dev::launch_qmatmul(
                stream, s, slots[a_slot].dtype, dst.dtype,
                has_c ? slots[c_slot].spec.count : 0ULL,
                slots[a_slot].raw(), slots[b_slot].raw(),
                has_c ? slots[c_slot].raw() : nullptr, dst.raw());
        }
        if (s.op == HE_CONV3D) {
            const bool has_bias = (s.flags & 1ULL) != 0ULL;
            rocm_dev::Conv3dParams cp{};
            cp.N = static_cast<uint32_t>(s.dims[0]);
            cp.D = static_cast<uint32_t>(s.dims[1]);
            cp.H = static_cast<uint32_t>(s.dims[2]);
            cp.W = static_cast<uint32_t>(s.dims[3]);
            cp.C_in = static_cast<uint32_t>(s.dims[4]);
            cp.out_D = static_cast<uint32_t>(s.dims[5]);
            cp.out_H = static_cast<uint32_t>(s.dims[6]);
            cp.out_W = static_cast<uint32_t>(s.dims[7]);
            cp.C_out = static_cast<uint32_t>(s.dims[8]);
            cp.kD = static_cast<uint32_t>(s.left[0]);
            cp.kH = static_cast<uint32_t>(s.left[1]);
            cp.kW = static_cast<uint32_t>(s.left[2]);
            cp.sd = static_cast<uint32_t>(s.left[3]);
            cp.sh = static_cast<uint32_t>(s.left[4]);
            cp.sw = static_cast<uint32_t>(s.left[5]);
            cp.pd = static_cast<uint32_t>(s.left[6]);
            cp.ph = static_cast<uint32_t>(s.left[7]);
            cp.pw = static_cast<uint32_t>(s.left[8]);
            cp.dd = static_cast<uint32_t>(s.left[9] ? s.left[9] : 1);
            cp.dh = static_cast<uint32_t>(s.left[10] ? s.left[10] : 1);
            cp.dw = static_cast<uint32_t>(s.left[11] ? s.left[11] : 1);
            cp.groups = static_cast<uint32_t>(s.left[12] ? s.left[12] : 1);
            cp.x_dtype = slots[a_slot].dtype;
            cp.w_dtype = slots[b_slot].dtype;
            cp.b_dtype = has_bias ? slots[c_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            cp.out_dtype = dst.dtype;
            return rocm_dev::launch_conv3d(stream, cp, slots[a_slot].raw(), slots[b_slot].raw(),
                                           has_bias ? slots[c_slot].raw() : nullptr, dst.raw());
        }
        if (s.op == HE_GROUPED_GEMM) {
            HE_TRY(rocm_dev::hip_status(
                hipMemsetAsync(dst.raw(), 0, static_cast<size_t>(dst.byte_size), stream)));
            return rocm_dev::launch_grouped_gemm(
                stream, static_cast<uint32_t>(s.dims[0]), s.rows, s.cols, s.inner,
                (s.flags & 1ULL) != 0ULL,
                slots[a_slot].dtype, slots[b_slot].dtype, slots[c_slot].dtype, dst.dtype,
                slots[a_slot].raw(), slots[b_slot].raw(), slots[c_slot].raw(), dst.raw());
        }
        if (s.op == HE_PAGED_ATTN) {
            rocm_dev::PagedAttnParams pp{};
            pp.num_seqs = static_cast<uint32_t>(s.dims[0]);
            pp.Hq = static_cast<uint32_t>(s.dims[1]);
            pp.Hkv = static_cast<uint32_t>(s.dims[2]);
            pp.Dh = static_cast<uint32_t>(s.dims[3]);
            pp.num_blocks = static_cast<uint32_t>(s.dims[4]);
            pp.block_size = static_cast<uint32_t>(s.dims[5]);
            pp.max_blocks_per_seq = static_cast<uint32_t>(s.dims[6]);
            pp.sliding_window = static_cast<uint32_t>(s.dims[7]);
            pp.scale = s.flags ? bits_to_float(static_cast<uint32_t>(s.flags))
                               : (1.0f / std::sqrt(static_cast<float>(pp.Dh)));
            pp.q_dtype = slots[a_slot].dtype;
            pp.kv_dtype = slots[b_slot].dtype;
            pp.meta_dtype = slots[c_slot].dtype;
            pp.out_dtype = dst.dtype;
            return rocm_dev::launch_paged_attn(
                stream, pp, slots[a_slot].raw(), slots[b_slot].raw(),
                slots[c_slot].raw(), dst.raw());
        }
        if (s.op == HE_OP_FLASH_ATTN_VARLEN) {
            rocm_dev::FlashVarlenParams vp{};
            vp.num_seqs = static_cast<uint32_t>(s.dims[0]);
            vp.max_seqlen_q = static_cast<uint32_t>(s.dims[1]);
            vp.Hq = static_cast<uint32_t>(s.dims[2]);
            vp.Hkv = static_cast<uint32_t>(s.dims[3]);
            vp.Dh = static_cast<uint32_t>(s.dims[4]);
            vp.total_q = static_cast<uint32_t>(s.dims[5]);
            vp.total_k = static_cast<uint32_t>(s.dims[6]);
            vp.window_size = static_cast<uint32_t>(s.dims[7]);
            const uint32_t scale_bits = static_cast<uint32_t>(s.flags & 0xffffffffULL);
            vp.causal = static_cast<uint32_t>(((s.flags >> 32) & 1ULL) != 0 ? 1u : 0u);
            vp.scale = scale_bits ? bits_to_float(scale_bits)
                                  : (1.0f / std::sqrt(static_cast<float>(vp.Dh)));
            vp.q_dtype = slots[a_slot].dtype;
            vp.kv_dtype = slots[b_slot].dtype;
            vp.cu_dtype = slots[c_slot].dtype;
            vp.out_dtype = dst.dtype;
            vp.dropout_p = bits_to_float(static_cast<uint32_t>(s.left[0] & 0xffffffffULL));
            vp.dropout_seed = s.left[1];
            const uint64_t rows = uint64_t(vp.total_q) * vp.Hq;
            const unsigned blocks = rocm_dev::grid_size((rows + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            rocm_dev::flash_attn_varlen_kernel<<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                vp, slots[a_slot].raw(), slots[b_slot].raw(), slots[c_slot].raw(), dst.raw());
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_CUSTOM) {
            if (s.flags == 0 || s.flags > custom_ops.size()) return HE_INVALID;
            const auto &entry = custom_ops[static_cast<size_t>(s.flags - 1)];
            const bool has_a = has_a_operand(s);
            const bool has_b = has_b_operand(s);
            const bool has_c = has_c_operand(s);
            HemeCustomOpArgs args{};
            args.spec = &s;
            args.a = has_a ? slots[a_slot].raw() : nullptr;
            args.b = has_b ? slots[b_slot].raw() : nullptr;
            args.c = has_c ? slots[c_slot].raw() : nullptr;
            args.out = dst.raw();
            args.a_dtype = has_a ? slots[a_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            args.b_dtype = has_b ? slots[b_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            args.c_dtype = has_c ? slots[c_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            args.out_dtype = dst.dtype;
            args.a_count = has_a ? slots[a_slot].spec.count : 0ULL;
            args.b_count = has_b ? slots[b_slot].spec.count : 0ULL;
            args.c_count = has_c ? slots[c_slot].spec.count : 0ULL;
            args.stream = static_cast<void *>(stream);
            args.device = device;
            return entry.fn(&args, entry.user_data);
        }
        if (s.op == HE_MATMUL) {
            return launch_matmul_typed(s, slots[a_slot].dtype, slots[b_slot].dtype, dst.dtype,
                                       slots[a_slot].raw(), slots[b_slot].raw(), dst.raw(),
                                       trans_a, trans_b);
        }

        const bool has_a = has_a_operand(s);
        const bool has_b = has_b_operand(s);
        const bool has_c = has_c_operand(s);
        const bool all_f32 =
            dst.dtype == HE_DTYPE_F32 &&
            (!has_a || slots[a_slot].dtype == HE_DTYPE_F32) &&
            (!has_b || slots[b_slot].dtype == HE_DTYPE_F32) &&
            (!has_c || slots[c_slot].dtype == HE_DTYPE_F32);
        if (all_f32) {
            return compute(s, has_a ? slots[a_slot].data : nullptr,
                           has_b ? slots[b_slot].data : nullptr,
                           has_c ? slots[c_slot].data : nullptr, dst.data);
        }

        // Everything but log_softmax and rand_uniform works on the typed slots themselves.
        const unsigned blocks_1d = rocm_dev::grid_size((s.count + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
        const uint32_t a_dt = has_a ? slots[a_slot].dtype : dst.dtype;
        const uint32_t b_dt = has_b ? slots[b_slot].dtype : dst.dtype;
        const uint32_t c_dt = has_c ? slots[c_slot].dtype : dst.dtype;
        const void *a_raw = has_a ? slots[a_slot].raw() : nullptr;
        const void *b_raw = has_b ? slots[b_slot].raw() : nullptr;
        const void *c_raw = has_c ? slots[c_slot].raw() : nullptr;
        if (s.op == HE_COPY || s.op == HE_GATHER || is_unary_op(s.op)) {
            rocm_dev::typed_unary_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s, a_dt, dst.dtype, a_raw, dst.raw());
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (is_binary_op(s.op)) {
            rocm_dev::typed_binary_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s, a_dt, b_dt, dst.dtype, a_raw, b_raw, dst.raw());
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (is_reduce_op(s.op)) {
            rocm_dev::typed_reduce_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s, a_dt, dst.dtype, a_raw, dst.raw());
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_SELECT || s.op == HE_SLICE || s.op == HE_CONCAT || s.op == HE_PAD ||
            s.op == HE_GATHER_AXIS || s.op == HE_INDEX_SELECT || s.op == HE_UNFOLD || s.op == HE_FOLD) {
            const uint32_t via = s.op == HE_SELECT ? rocm_dev::value_dtype(b_dt, c_dt, dst.dtype)
                               : s.op == HE_CONCAT ? rocm_dev::value_dtype(a_dt, b_dt, dst.dtype)
                                                   : rocm_dev::value_dtype(a_dt, dst.dtype);
            rocm_dev::typed_move_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                s, via, a_dt, b_dt, c_dt, dst.dtype, a_raw, b_raw, c_raw, dst.raw());
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_SCATTER_ADD || s.op == HE_INDEX_ADD) {
            // Atomic sums need a wide type, so a narrow result is summed in scratch memory.
            const uint32_t sum_dt = rocm_dev::value_dtype(a_dt, c_dt, dst.dtype);
            void *sum = dst.raw();
            if (dst.dtype != sum_dt) {
                HE_TRY(ensure_f32_tmp(2 * static_cast<size_t>(s.count)));
                sum = f32_tmp_out;
            }
            HE_TRY(rocm_dev::launch_cast(stream, a_dt, sum_dt, s.count, a_raw, sum));
            const uint64_t work = s.rows * s.cols * s.inner;
            const unsigned blocks = rocm_dev::grid_size((work + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            rocm_dev::typed_add_at_kernel<<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                s, b_dt, c_dt, sum_dt, b_raw, c_raw, sum);
            HE_TRY(rocm_dev::hip_status(hipGetLastError()));
            return sum == dst.raw() ? HE_OK : rocm_dev::launch_cast(stream, sum_dt, dst.dtype, s.count, sum, dst.raw());
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            const unsigned blocks = rocm_dev::grid_size((slices + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            rocm_dev::typed_topk_indices_kernel<<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                s, a_dt, dst.dtype, a_raw, dst.raw());
            return rocm_dev::hip_status(hipGetLastError());
        }

        size_t need = static_cast<size_t>(s.count);
        if (has_a && slots[a_slot].spec.count > need) need = static_cast<size_t>(slots[a_slot].spec.count);
        if (has_b && slots[b_slot].spec.count > need) need = static_cast<size_t>(slots[b_slot].spec.count);
        if (has_c && slots[c_slot].spec.count > need) need = static_cast<size_t>(slots[c_slot].spec.count);
        HE_TRY(ensure_f32_tmp(need));

        const float *pa = nullptr;
        const float *pb = nullptr;
        const float *pc = nullptr;
        auto stage_in = [&](bool has, uint64_t sid, float *tmp, const float *&p) -> int {
            if (!has) return HE_OK;
            if (slots[sid].dtype == HE_DTYPE_F32) {
                p = slots[sid].data;
                return HE_OK;
            }
            HE_TRY(rocm_dev::launch_cast(stream, slots[sid].dtype, HE_DTYPE_F32,
                                         slots[sid].spec.count, slots[sid].raw(), tmp));
            p = tmp;
            return HE_OK;
        };
        HE_TRY(stage_in(has_a, a_slot, f32_tmp_a, pa));
        HE_TRY(stage_in(has_b, b_slot, f32_tmp_b, pb));
        HE_TRY(stage_in(has_c, c_slot, f32_tmp_c, pc));
        float *pout = (dst.dtype == HE_DTYPE_F32) ? dst.data : f32_tmp_out;
        HE_TRY(compute(s, pa, pb, pc, pout));
        if (dst.dtype != HE_DTYPE_F32) {
            HE_TRY(rocm_dev::launch_cast(stream, HE_DTYPE_F32, dst.dtype, s.count, pout, dst.raw()));
        }
        return HE_OK;
    }

    // --- Graph replay, fused schedule execution, profiling, and validation ---

    template <class Fn>
    int replay(ReplayKey key, Fn &&fn) {
        return graph_cache.replay(stream, key, std::forward<Fn>(fn));
    }

    void record_forward_mask(uint64_t count, uint8_t phase, const std::vector<uint8_t> &mask) {
        for (auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                fm.elided = mask;
                return;
            }
        }
        forward_masks.push_back(ForwardMask{count, phase, mask});
    }

    bool slot_elided(uint64_t count, uint8_t phase, uint64_t slot_id) const {
        for (const auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                return slot_id < fm.elided.size() && fm.elided[slot_id] != 0;
            }
        }
        return false;
    }

    int check_slot_finite(const Slot &slot) {
        if (slot.spec.count == 0) return HE_OK;
        if (slot.dtype == HE_DTYPE_F32) {
            const unsigned blocks =
                rocm_dev::vec4_grid(slot.spec.count, rocm_dev::aligned16(slot.data));
            rocm_dev::finite_kernel<<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                slot.data, slot.spec.count, invalid);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (!is_float_dtype(slot.dtype)) return HE_OK;
        const unsigned blocks =
            rocm_dev::grid_size((slot.spec.count + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
        rocm_dev::finite_typed_kernel<<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
            slot.dtype, slot.raw(), slot.spec.count, invalid);
        return rocm_dev::hip_status(hipGetLastError());
    }

    // Try hipBLASLt fused GEMM + BIAS epilogue (single kernel!). Its RELU loses NaN and its GELU is
    // the tanh approximation, so those run on their own.
    bool try_fuse_gemm_bias(RocmScheduleState &state, uint64_t &i, int &err) {
        if (!state.elide_dead) return false;
        const Slot *slots = state.slots;
        const auto &sm = slots[i].spec;
        if (sm.op != HE_MATMUL || sm.cols == 0) return false;
        const uint64_t n1 = state.next_op(i + 1, false);
        if (n1 >= state.count ||
            !is_row_bcast_2d(slots[n1].spec, HE_ADD, sm.count / sm.cols, sm.cols) ||
            state.eff_a[n1] != i || state.eff_b[n1] == i || !state.dead_after(i, n1)) {
            return false;
        }
        const uint64_t bias_slot = state.eff_b[n1];
        // The library computes in F32 and reads the bias in the output dtype.
        const uint32_t out_dt = slots[n1].dtype;
        if ((out_dt != HE_DTYPE_F32 && out_dt != HE_DTYPE_F16 && out_dt != HE_DTYPE_BF16) ||
            (slots[i].dtype != HE_DTYPE_F32 && slots[i].dtype != out_dt) ||
            slots[bias_slot].dtype != out_dt) {
            return false;
        }

        uint64_t a_slot = state.eff_a[i], b_slot = state.eff_b[i];
        bool trans_a = false, trans_b = false;
        if (state.elide_transpose[a_slot]) { trans_a = true; a_slot = state.eff_a[a_slot]; }
        if (state.elide_transpose[b_slot]) { trans_b = true; b_slot = state.eff_a[b_slot]; }
        if (!state.pool_slots_safe({a_slot, b_slot, bias_slot}, {n1})) return false;

        const int rc = launch_matmul_typed(
            sm, slots[a_slot].dtype, slots[b_slot].dtype, out_dt,
            slots[a_slot].raw(), slots[b_slot].raw(), slots[n1].raw(),
            trans_a, trans_b, slots[bias_slot].raw());
        if (rc == HE_UNSUPPORTED) return false;
        state.elide_if_dead(i, n1);
        err = rc;
        i = n1 + 1;
        return true;
    }

    int execute_schedule(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                         const Update *updates, size_t changes, uint64_t objective,
                         uint8_t fwd_phase) {
        bool has_typed = false;
        HE_TRY(ensure_scratch_for(slots, count, has_typed));

        // Fix pool_active & has_typed fusion cliff: keep fusion & dead-slot elision active under
        // both buffer pooling (verified via pool_slots_safe) and mixed/typed storage!
        const bool allow_full_fusion = elide_dead;
        const bool eff_elide = elide_dead;
        (void)has_typed;

        RocmScheduleState state(slots, count, training, eff_elide, updates, changes, objective,
                                stream, invalid, reduce_scratch, allow_full_fusion, pool_active);

        if (training) {
            HE_TRY(rocm_dev::hip_status(hipMemsetAsync(invalid, 0, sizeof(*invalid), stream)));
            rocm_dev::Mlp2TrainParams mp{};
            if (allow_full_fusion && !pool_active && try_match_mlp2_train(state, changes, mp)) {
                rocm_dev::mlp2_train_small_kernel<<<1u, rocm_dev::kBlockSize, 0, stream>>>(
                    mp, invalid, dev_val);
                HE_TRY(rocm_dev::hip_status(hipGetLastError()));
                return rocm_dev::hip_status(
                    hipMemcpyAsync(host_val, dev_val, sizeof(rocm_dev::HostValidation),
                                   hipMemcpyDeviceToHost, stream));
            }
        }

        // Pool-safe fusion wrapper: under buffer pooling, ONLY invoke fusions that explicitly
        // verify `pool_slots_safe(...)` BEFORE launching any kernel so overlapping pooled slots
        // can never corrupt live inputs!
        auto try_pooled_fuse = [&](uint64_t &idx) -> bool {
            if (!pool_active) return try_fuse_next(state, idx);
            if (!state.f32_op[idx]) return false;
            return try_fuse_cross_entropy_rows(state, idx) ||
                   try_fuse_bias_permute_0213(state, idx) ||
                   try_fuse_mse_fwd_bwd(state, idx);
        };

        // Multi-stream DAG concurrency for independent non-overlapping elementwise/reduce ops
        // when not pooled and not capturing a single-stream HIP graph.
        const bool use_dag = !pool_active && !is_capturing() && count >= 8;
        bool dag_active = false;
        size_t dag_rr = 0;
        std::vector<uint8_t> dag_written(count, 0);
        auto flush_dag = [&]() -> int {
            if (!dag_active) return HE_OK;
            for (size_t s = 0; s < kDagStreams; ++s) {
                HE_TRY(rocm_dev::hip_status(hipEventRecord(dag_done_ev[s], dag_streams[s])));
                HE_TRY(rocm_dev::hip_status(hipStreamWaitEvent(stream, dag_done_ev[s], 0)));
            }
            dag_active = false;
            std::fill(dag_written.begin(), dag_written.end(), 0);
            return HE_OK;
        };

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF || state.elide_transpose[i] || state.elide_op[i]) {
                ++i;
                continue;
            }
            if (allow_full_fusion) {
                HE_TRY(flush_dag());
                int gerr = HE_OK;
                if (try_fuse_gemm_bias(state, i, gerr)) {
                    HE_TRY(gerr);
                    continue;
                }
                if (try_pooled_fuse(i)) {
                    if (state.error != HE_OK) return state.error;
                    continue;
                }
            }

            const bool has_a = has_a_operand(s);
            const bool has_b = has_b_operand(s);
            const bool has_c = has_c_operand(s);
            uint64_t a_slot = has_a ? state.eff_a[i] : 0ULL;
            uint64_t b_slot = has_b ? state.eff_b[i] : 0ULL;
            uint64_t c_slot = has_c ? state.eff_c[i] : 0ULL;
            bool trans_a = false;
            bool trans_b = false;
            if (s.op == HE_MATMUL) {
                if (state.elide_transpose[a_slot]) {
                    trans_a = true;
                    a_slot = state.eff_a[a_slot];
                }
                if (state.elide_transpose[b_slot]) {
                    trans_b = true;
                    b_slot = state.eff_a[b_slot];
                }
            }
            const bool dag_eligible =
                use_dag && (is_unary_op(s.op) || is_binary_op(s.op)) &&
                slots[i].dtype == HE_DTYPE_F32 &&
                (!has_a || (slots[a_slot].dtype == HE_DTYPE_F32 && !dag_written[a_slot])) &&
                (!has_b || (slots[b_slot].dtype == HE_DTYPE_F32 && !dag_written[b_slot])) &&
                (!has_c || (slots[c_slot].dtype == HE_DTYPE_F32 && !dag_written[c_slot]));
            if (dag_eligible) {
                if (!dag_active) {
                    HE_TRY(rocm_dev::hip_status(hipEventRecord(dag_ready_ev, stream)));
                    for (size_t ds = 0; ds < kDagStreams; ++ds) {
                        HE_TRY(rocm_dev::hip_status(hipStreamWaitEvent(dag_streams[ds], dag_ready_ev, 0)));
                    }
                    dag_active = true;
                }
                hipStream_t saved_st = stream;
                stream = dag_streams[dag_rr++ % kDagStreams];
                const int rc = compute_slot(slots, i, a_slot, b_slot, c_slot, trans_a, trans_b);
                stream = saved_st;
                HE_TRY(rc);
                dag_written[i] = 1;
            } else {
                HE_TRY(flush_dag());
                HE_TRY(compute_slot(slots, i, a_slot, b_slot, c_slot, trans_a, trans_b));
            }
            ++i;
        }
        HE_TRY(flush_dag());

        if (!training && eff_elide) {
            record_forward_mask(count, fwd_phase, state.elided_slots);
        }

        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (!state.checked[src]) {
                    HE_TRY(check_slot_finite(slots[src]));
                }
            }
            rocm_dev::pack_validation_kernel<<<1u, 1u, 0, stream>>>(
                invalid, slots[objective].dtype, slots[objective].raw(), dev_val);
            HE_TRY(rocm_dev::hip_status(hipGetLastError()));
            return rocm_dev::hip_status(
                hipMemcpyAsync(host_val, dev_val, sizeof(rocm_dev::HostValidation),
                               hipMemcpyDeviceToHost, stream));
        }
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t phase) {
        return execute_schedule(slots, count, false, true, nullptr, 0, 0, phase);
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_schedule(slots, count, false, false, nullptr, 0, 0, 0);
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        return execute_schedule(slots, size, true, true, updates, changes, objective, 0);
    }

    int begin_profile(const Slot *slots, uint64_t count) {
        bool has_typed = false;
        HE_TRY(ensure_scratch_for(slots, count, has_typed));
        return sync();
    }

    int profile_step(const Slot *slots, uint64_t idx, const HemeSpec &s,
                     const float *, const float *, const float *, float *,
                     uint64_t *elapsed_ns) {
        if (!prof_ev0) HE_TRY(rocm_dev::hip_status(hipEventCreate(&prof_ev0)));
        if (!prof_ev1) HE_TRY(rocm_dev::hip_status(hipEventCreate(&prof_ev1)));
        HE_TRY(rocm_dev::hip_status(hipEventRecord(prof_ev0, stream)));
        HE_TRY(compute_slot(slots, idx, s.a, s.b, s.c));
        HE_TRY(rocm_dev::hip_status(hipEventRecord(prof_ev1, stream)));
        HE_TRY(rocm_dev::hip_status(hipEventSynchronize(prof_ev1)));
        float ms = 0.0f;
        HE_TRY(rocm_dev::hip_status(hipEventElapsedTime(&ms, prof_ev0, prof_ev1)));
        *elapsed_ns = ms > 0.0f ? static_cast<uint64_t>(ms * 1.0e6f + 0.5f) : 0ULL;
        return HE_OK;
    }

    int finish_validation(float *loss) {
        HE_TRY(sync());
        *loss = host_val->loss;
        return host_val->failed ? HE_NONFINITE : HE_OK;
    }

    // --- RCCL collective & communicator dispatch ---

    static int allreduce_mean(Rocm **runtimes, float **buffers, size_t world_size, uint64_t count) {
        return rccl_allreduce_mean(runtimes, buffers, world_size, count);
    }

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return rccl_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        return rccl_comm_init_rank(this, world_size, rank, unique_id, id_len, comm_out);
    }

    static int comm_destroy(void *comm) { return rccl_comm_destroy(comm); }

    static int collective_allreduce(void *comm, Rocm **runtimes, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        return rccl_collective_allreduce(comm, runtimes, buffers, counts, dtypes,
                                         world_size, slot_count, reduce_op);
    }

    static int collective_broadcast(void *comm, Rocm **runtimes, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        return rccl_collective_broadcast(comm, runtimes, buffers, world_size, count, dtype, root);
    }

    static int collective_allgather(void *comm, Rocm **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        return rccl_collective_allgather(comm, runtimes, send_bufs, recv_bufs,
                                         world_size, send_count, recv_count, dtype);
    }

    static int collective_reduce_scatter(void *comm, Rocm **runtimes, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        return rccl_collective_reduce_scatter(comm, runtimes, send_bufs, recv_bufs,
                                              world_size, send_count, recv_count, dtype, reduce_op);
    }

    static int collective_alltoall(void *comm, Rocm **runtimes, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        return rccl_collective_alltoall(comm, runtimes, send_bufs, recv_bufs,
                                        world_size, total_count, dtype);
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        return rccl_p2p_send(this, comm, buf, count, dtype, peer_rank);
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        return rccl_p2p_recv(this, comm, buf, count, dtype, peer_rank);
    }

    // --- ABI v4.1 Streams, Events, Async Execution & Non-Blocking Collective Sync ---

    // A stream is the session itself, so its work runs on `stream` in order: schedules share the slots and the
    // scratch buffers of the session.
    int stream_create(void **stream_out) {
        if (!stream_out) return HE_INVALID;
        *stream_out = this;
        return HE_OK;
    }

    int stream_destroy(void *s) {
        auto &rt = *static_cast<Rocm *>(s);
        HE_TRY(rt.activate());
        rt.keep_error(rt.sync_from_any_thread()); // the bindings ignore this result
        return HE_OK;
    }

    int stream_sync(void *s) {
        Rocm &rt = s ? *static_cast<Rocm *>(s) : *this;
        HE_TRY(rt.activate());
        return rt.sync_from_any_thread();
    }

    int event_create(void **event_out) {
        if (!event_out) return HE_INVALID;
        HE_TRY(activate());
        hipEvent_t ev = nullptr;
        HE_TRY(rocm_dev::hip_status(hipEventCreateWithFlags(&ev, hipEventDisableTiming)));
        *event_out = static_cast<void *>(ev);
        return HE_OK;
    }

    int event_destroy(void *ev) {
        if (!ev) return HE_OK;
        HE_TRY(activate());
        return rocm_dev::hip_status(hipEventDestroy(static_cast<hipEvent_t>(ev)));
    }

    int event_record(void *ev, void *s) {
        if (!ev) return HE_INVALID;
        HE_TRY(activate());
        Rocm &rt = s ? *static_cast<Rocm *>(s) : *this;
        std::lock_guard<std::mutex> lk(rt.graph_cache.capture_mu);
        return rocm_dev::hip_status(hipEventRecord(static_cast<hipEvent_t>(ev), rt.main_stream));
    }

    int event_wait(void *s, void *ev) {
        if (!ev) return HE_INVALID;
        HE_TRY(activate());
        Rocm &rt = s ? *static_cast<Rocm *>(s) : *this;
        std::lock_guard<std::mutex> lk(rt.graph_cache.capture_mu);
        return rocm_dev::hip_status(hipStreamWaitEvent(rt.main_stream, static_cast<hipEvent_t>(ev), 0));
    }

    // Work on a stream of another session runs on this session's own stream, and the host keeps the order.
    int execute_forward_async(const Slot *slots, uint64_t count, uint8_t phase, void *s) {
        if (!s || s == this) return execute_forward(slots, count, phase);
        HE_TRY(stream_sync(s));
        HE_TRY(activate());
        HE_TRY(execute_forward(slots, count, phase));
        return sync();
    }

    int execute_train_async(const Slot *slots, uint64_t size,
                            const Update *updates, size_t changes, uint64_t objective,
                            void *s, float *loss_out) {
        if (s && s != this) {
            HE_TRY(stream_sync(s));
            HE_TRY(activate());
        }
        HE_TRY(execute_train(slots, size, updates, changes, objective));
        return finish_validation(loss_out);
    }

    int write_bytes_async(void *dst, const uint8_t *src, size_t bytes, void *s) {
        if (bytes == 0) return HE_OK;
        if (s && s != this) {
            HE_TRY(stream_sync(s));
            HE_TRY(activate());
            return write_bytes(dst, src, bytes);
        }
        return rocm_dev::hip_status(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream));
    }

    int read_bytes_async(const void *src, uint8_t *dst, size_t bytes, void *s) {
        if (bytes == 0) return HE_OK;
        if (s && s != this) {
            HE_TRY(stream_sync(s));
            HE_TRY(activate());
            return read_bytes(src, dst, bytes);
        }
        return rocm_dev::hip_status(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream));
    }

    int collective_wait(void *, void *s) {
        HE_TRY(activate());
        if (!comm_pending) return HE_OK;
        Rocm &rt = s ? *static_cast<Rocm *>(s) : *this;
        std::lock_guard<std::mutex> lk(rt.graph_cache.capture_mu);
        return rocm_dev::hip_status(hipStreamWaitEvent(rt.main_stream, comm_done_ev, 0));
    }

    int collective_poll(void *, int32_t *done_out) {
        if (!done_out) return HE_INVALID;
        HE_TRY(activate());
        if (!comm_pending) {
            *done_out = 1;
            return HE_OK;
        }
        const hipError_t st = hipEventQuery(comm_done_ev);
        if (st == hipSuccess) {
            comm_pending = false;
            *done_out = 1;
            return HE_OK;
        }
        if (st == hipErrorNotReady) {
            (void)hipGetLastError(); // not an error for the next kernel launch
            *done_out = 0;
            return HE_OK;
        }
        return rocm_dev::hip_status(st);
    }

    // --- ABI v4.1 Persistent Device Buffers, D2D Slot Copy/Alias & Eager Op ---

    static int buf_alloc(int32_t dev, uint64_t count, uint32_t dtype, void **buf_out) {
        if (!buf_out || !count || !is_valid_dtype(dtype)) return HE_INVALID;
        uint64_t bytes64 = 0;
        if (!dtype_byte_size(dtype, count, bytes64) || bytes64 > SIZE_MAX) return HE_INVALID;
        HE_TRY(rocm_dev::hip_status(hipSetDevice(dev)));
        void *ptr = nullptr;
        HE_TRY(rocm_dev::hip_status(hipMalloc(&ptr, bytes64 > 0 ? static_cast<size_t>(bytes64) : 16u)));
        auto st = std::make_shared<RocmDeviceBufStorage>();
        st->device = dev;
        st->ptr = ptr;
        st->count = count;
        st->dtype = dtype;
        st->bytes = static_cast<size_t>(bytes64);
        st->owns_mem = true;
        auto *h = new (std::nothrow) RocmDeviceBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }

    static void buf_free(void *buf) {
        delete static_cast<RocmDeviceBufHandle *>(buf);
    }

    static int buf_write(void *buf, const uint8_t *data, size_t byte_len) {
        auto *h = static_cast<RocmDeviceBufHandle *>(buf);
        if (!h || !h->storage || (!data && byte_len) || byte_len > h->storage->bytes) return HE_INVALID;
        if (!byte_len) return HE_OK;
        HE_TRY(rocm_dev::hip_status(hipSetDevice(h->storage->device)));
        return rocm_dev::hip_settled(hipMemcpy(h->storage->ptr, data, byte_len, hipMemcpyHostToDevice));
    }

    static int buf_read(void *buf, uint8_t *data, size_t byte_len) {
        auto *h = static_cast<RocmDeviceBufHandle *>(buf);
        if (!h || !h->storage || (!data && byte_len) || byte_len > h->storage->bytes) return HE_INVALID;
        if (!byte_len) return HE_OK;
        HE_TRY(rocm_dev::hip_status(hipSetDevice(h->storage->device)));
        return rocm_dev::hip_status(hipMemcpy(data, h->storage->ptr, byte_len, hipMemcpyDeviceToHost));
    }

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_off,
                            void *src_buf, uint64_t src_off, size_t byte_len) {
        auto *dh = static_cast<RocmDeviceBufHandle *>(dst_buf);
        auto *sh = static_cast<RocmDeviceBufHandle *>(src_buf);
        if (!dh || !dh->storage || !sh || !sh->storage) return HE_INVALID;
        if (dst_off + byte_len > dh->storage->bytes || src_off + byte_len > sh->storage->bytes) return HE_INVALID;
        if (!byte_len) return HE_OK;
        auto *dst_p = static_cast<uint8_t *>(dh->storage->ptr) + dst_off;
        const auto *src_p = static_cast<const uint8_t *>(sh->storage->ptr) + src_off;
        if (dh->storage->device == sh->storage->device) {
            HE_TRY(rocm_dev::hip_status(hipSetDevice(dh->storage->device)));
            return rocm_dev::hip_settled(hipMemcpy(dst_p, src_p, byte_len, hipMemcpyDeviceToDevice));
        }
        return rocm_dev::hip_settled(hipMemcpyPeer(dst_p, dh->storage->device,
                                                   src_p, sh->storage->device, byte_len));
    }

    static void *buf_raw_ptr(void *buf) {
        auto *h = static_cast<RocmDeviceBufHandle *>(buf);
        return (h && h->storage) ? h->storage->ptr : nullptr;
    }

    static bool buf_meta(void *buf, int32_t &dev, uint64_t &count,
                         uint32_t &dtype, uint64_t &bytes) {
        auto *h = static_cast<RocmDeviceBufHandle *>(buf);
        if (!h || !h->storage) return false;
        dev = h->storage->device;
        count = h->storage->count;
        dtype = h->storage->dtype;
        bytes = static_cast<uint64_t>(h->storage->bytes);
        return true;
    }

    static bool bufs_overlap(void *a, void *b) {
        const auto &x = static_cast<RocmDeviceBufHandle *>(a)->storage, &y = static_cast<RocmDeviceBufHandle *>(b)->storage;
        if (!x || !y) return false;
        // HIP may map two imports of one handle at different addresses.
        if (x->is_ipc && y->is_ipc && !std::memcmp(&x->ipc, &y->ipc, sizeof(x->ipc))) return true;
        return memory_overlaps(x->ptr, x->bytes, y->ptr, y->bytes);
    }

    static int copy_slot_d2d(Rocm *dst_rt, void *dst, Rocm *src_rt, const void *src, size_t bytes) {
        if (!dst_rt || !src_rt || (!bytes)) return (!dst_rt || !src_rt) ? HE_INVALID : HE_OK;
        HE_TRY(src_rt->sync());
        if (dst_rt->device == src_rt->device) {
            HE_TRY(dst_rt->activate());
            HE_TRY(rocm_dev::hip_status(
                hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, dst_rt->stream)));
            return dst_rt->sync();
        }
        HE_TRY(dst_rt->sync());
        return rocm_dev::hip_settled(hipMemcpyPeer(dst, dst_rt->device, src, src_rt->device, bytes));
    }

    static int exec_eager_op(int32_t dev, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t math_mode) {
        if (!spec || !out_buf || in_count > 3) return HE_INVALID;
        Slot slots[4]{};
        for (size_t k = 0; k <= in_count; ++k) {
            auto *h = static_cast<RocmDeviceBufHandle *>(k < in_count ? in_bufs[k] : out_buf);
            if (!h || !h->storage || h->storage->device != dev) return HE_INVALID;
            HemeSpec leaf{};
            leaf.op = HE_LEAF;
            leaf.count = h->storage->count;
            leaf.dtype = h->storage->dtype;
            slots[k] = Slot{leaf, static_cast<float *>(h->storage->ptr), h->storage->dtype, h->storage->bytes};
        }
        Slot &out = slots[in_count];
        HemeSpec op = *spec;
        op.dtype = out.dtype;
        if (op.count != out.spec.count || !valid(op, slots, in_count, 0, true, out.dtype)) return HE_INVALID;
        out.spec = op;

        static std::mutex eager_mu;
        static std::vector<std::unique_ptr<Rocm>> eager_rts;
        std::lock_guard<std::mutex> lock(eager_mu);
        if (dev < 0) return HE_DEVICE;
        if (static_cast<size_t>(dev) >= eager_rts.size()) eager_rts.resize(static_cast<size_t>(dev) + 1);
        if (!eager_rts[static_cast<size_t>(dev)]) {
            auto rt = std::make_unique<Rocm>();
            HE_TRY(rt->init(dev));
            eager_rts[static_cast<size_t>(dev)] = std::move(rt);
        }
        Rocm &rt = *eager_rts[static_cast<size_t>(dev)];
        HE_TRY(rt.activate());
        rt.math_mode = math_mode;
        HE_TRY(rt.compute_slot(slots, in_count, op.a, op.b, op.c));
        return rt.sync();
    }

    // --- ABI v4.1 Pinned Host Memory, DLPack kDLROCM & HIP IPC Memory Handles ---

    static int host_alloc_pinned(int32_t dev, size_t byte_len, void **ptr_out) {
        if (!ptr_out || !byte_len) return HE_INVALID;
        HE_TRY(rocm_dev::hip_status(hipSetDevice(dev)));
        return rocm_dev::hip_status(hipHostMalloc(ptr_out, byte_len, hipHostMallocDefault));
    }

    static int host_free_pinned(void *ptr) {
        if (!ptr) return HE_OK;
        return rocm_dev::hip_status(hipHostFree(ptr));
    }

    static int dlpack_export(void *buf, const int64_t *shape, int32_t ndim, void **dl_managed_out) {
        auto *h = static_cast<RocmDeviceBufHandle *>(buf);
        if (!h || !h->storage || !shape || ndim <= 0 || ndim > HEME_RANK || !dl_managed_out) {
            return HE_INVALID;
        }
        DLDataType dldt{};
        if (!heme_dtype_to_dlpack(h->storage->dtype, dldt)) return HE_UNSUPPORTED;
        uint64_t prod = 1;
        for (int32_t d = 0; d < ndim; ++d) {
            if (shape[d] <= 0 || !mul_checked(prod, static_cast<uint64_t>(shape[d]), prod)) return HE_INVALID;
        }
        if (prod != h->storage->count) return HE_INVALID;

        auto *mgr = new (std::nothrow) RocmDlpackMgr{};
        auto *dlm = new (std::nothrow) DLManagedTensor{};
        if (!mgr || !dlm) { delete mgr; delete dlm; return HE_ALLOC; }
        mgr->storage = h->storage;
        int64_t st = 1;
        for (int32_t d = ndim - 1; d >= 0; --d) {
            mgr->shape[d] = shape[d];
            mgr->strides[d] = st;
            st *= shape[d];
        }
        dlm->dl_tensor.data = h->storage->ptr;
        dlm->dl_tensor.device = DLDevice{kDLROCM, h->storage->device};
        dlm->dl_tensor.ndim = ndim;
        dlm->dl_tensor.dtype = dldt;
        dlm->dl_tensor.shape = mgr->shape;
        dlm->dl_tensor.strides = mgr->strides;
        dlm->dl_tensor.byte_offset = 0;
        dlm->manager_ctx = mgr;
        dlm->deleter = rocm_dlpack_deleter;
        *dl_managed_out = dlm;
        return HE_OK;
    }

    static int dlpack_import(int32_t dev, void *dl_managed, void **buf_out,
                             uint64_t *count_out, uint32_t *dtype_out) {
        if (!dl_managed || !buf_out || !count_out || !dtype_out) return HE_INVALID;
        auto *dlm = static_cast<DLManagedTensor *>(dl_managed);
        const DLTensor &t = dlm->dl_tensor;
        if (!t.data || t.ndim <= 0 || t.ndim > HEME_RANK || !t.shape) return HE_INVALID;
        uint32_t dt = HE_DTYPE_F32;
        if (!dlpack_to_heme_dtype(t.dtype, dt)) return HE_UNSUPPORTED;
        uint64_t cnt = 1;
        for (int32_t d = 0; d < t.ndim; ++d) {
            if (t.shape[d] <= 0 || !mul_checked(cnt, static_cast<uint64_t>(t.shape[d]), cnt)) return HE_INVALID;
        }
        uint64_t bytes64 = 0;
        if (!dtype_byte_size(dt, cnt, bytes64) || bytes64 > SIZE_MAX) return HE_INVALID;

        if (t.device.device_type == kDLROCM || t.device.device_type == kDLROCMHost) {
            if (t.device.device_type == kDLROCM && t.device.device_id != dev) return HE_DEVICE;
            void *nb = nullptr;
            HE_TRY(buf_alloc(dev, cnt, dt, &nb));
            auto *nh = static_cast<RocmDeviceBufHandle *>(nb);
            const auto *src = static_cast<const uint8_t *>(t.data) + t.byte_offset;
            const hipMemcpyKind kind = (t.device.device_type == kDLROCM)
                                           ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice;
            HE_TRY(rocm_dev::hip_status(hipSetDevice(dev)));
            const int rc = rocm_dev::hip_settled(
                hipMemcpy(nh->storage->ptr, src, static_cast<size_t>(bytes64), kind));
            if (dlm->deleter) dlm->deleter(dlm);
            if (rc != HE_OK) { buf_free(nb); return rc; }
            *buf_out = nb;
            *count_out = cnt;
            *dtype_out = dt;
            return HE_OK;
        }
        if (t.device.device_type == kDLCPU) {
            void *nb = nullptr;
            HE_TRY(buf_alloc(dev, cnt, dt, &nb));
            const auto *src = static_cast<const uint8_t *>(t.data) + t.byte_offset;
            const int rc = buf_write(nb, src, static_cast<size_t>(bytes64));
            if (dlm->deleter) dlm->deleter(dlm);
            if (rc != HE_OK) { buf_free(nb); return rc; }
            *buf_out = nb;
            *count_out = cnt;
            *dtype_out = dt;
            return HE_OK;
        }
        return HE_UNSUPPORTED;
    }

    static int ipc_export_handle(void *buf, uint8_t *handle_out, size_t *len_inout) {
        auto *h = static_cast<RocmDeviceBufHandle *>(buf);
        if (!h || !h->storage || !len_inout) return HE_INVALID;
        constexpr size_t kHandleSz = sizeof(hipIpcMemHandle_t);
        if (!handle_out || *len_inout < kHandleSz) {
            *len_inout = kHandleSz;
            return handle_out ? HE_INVALID : HE_OK;
        }
        HE_TRY(rocm_dev::hip_status(hipSetDevice(h->storage->device)));
        hipIpcMemHandle_t ipc_h{};
        HE_TRY(rocm_dev::hip_status(hipIpcGetMemHandle(&ipc_h, h->storage->ptr)));
        std::memcpy(handle_out, &ipc_h, kHandleSz);
        *len_inout = kHandleSz;
        return HE_OK;
    }

    static int ipc_import_handle(int32_t dev, const uint8_t *handle, size_t len,
                                 uint64_t count, uint32_t dtype, void **buf_out) {
        constexpr size_t kHandleSz = sizeof(hipIpcMemHandle_t);
        if (!handle || len < kHandleSz || !buf_out || !count || !is_valid_dtype(dtype)) {
            return HE_INVALID;
        }
        uint64_t bytes64 = 0;
        if (!dtype_byte_size(dtype, count, bytes64) || bytes64 > SIZE_MAX) return HE_INVALID;
        HE_TRY(rocm_dev::hip_status(hipSetDevice(dev)));
        hipIpcMemHandle_t ipc_h{};
        std::memcpy(&ipc_h, handle, kHandleSz);
        void *ptr = nullptr;
        HE_TRY(rocm_dev::hip_status(
            hipIpcOpenMemHandle(&ptr, ipc_h, hipIpcMemLazyEnablePeerAccess)));
        auto st = std::make_shared<RocmDeviceBufStorage>();
        st->device = dev;
        st->ptr = ptr;
        st->count = count;
        st->dtype = dtype;
        st->bytes = static_cast<size_t>(bytes64);
        st->owns_mem = false;
        st->is_ipc = true;
        st->ipc = ipc_h;
        auto *h = new (std::nothrow) RocmDeviceBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }
};

} // namespace heme

extern "C" HEME_API_EXPORT const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Rocm>::api();
}
