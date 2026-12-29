// AMD ROCm (HIP + rocBLAS) native ABI v3 backend for Heme.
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

#include "../common/engine.hpp"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace heme {
namespace rocm_dev {

constexpr unsigned kBlockSize = 256u;
constexpr uint64_t kMaxReduceRows = 32u;
constexpr uint64_t kMaxReduceParts = 256u;

struct HostValidation {
    int32_t failed;
    float loss;
};

inline unsigned grid_size(uint64_t blocks) {
    return static_cast<unsigned>(blocks < 65535ULL ? blocks : 65535ULL);
}

inline int hip_status(hipError_t err) {
    if (err == hipSuccess) return HE_OK;
    if (err == hipErrorMemoryAllocation) return HE_ALLOC;
    if (err == hipErrorInvalidValue) return HE_INVALID;
    return HE_DEVICE;
}

// --- Device-side bit/dtype, math, indexing, and window helpers ---
// Defined explicitly with `__device__` because `backends/common/math.hpp` only annotates
// `HE_INLINE` with `__device__` under `__CUDACC__`.

__device__ inline uint32_t d_float_to_bits(float v) {
    return __float_as_uint(v);
}

__device__ inline float d_bits_to_float(uint32_t u) {
    return __uint_as_float(u);
}

__device__ inline uint16_t d_f32_to_bf16_rne(float x) {
    const uint32_t bits = d_float_to_bits(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__device__ inline uint16_t d_f32_to_f16_rne(float x) {
    const uint32_t bits = d_float_to_bits(x);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) {
        const uint16_t payload = static_cast<uint16_t>((abs_bits >> 13) & 0x03ffu);
        return static_cast<uint16_t>(sign | 0x7e00u | payload);
    }
    if (abs_bits >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) return sign;
        const int exp = static_cast<int>(abs_bits >> 23) - 127;
        const uint32_t mant = (abs_bits & 0x007fffffu) | 0x00800000u;
        const unsigned shift = static_cast<unsigned>(-14 - exp + 13);
        const uint32_t half_ulp = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        uint32_t q = mant >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t exp = (abs_bits >> 23) - 127u + 15u;
    const uint32_t mant = abs_bits & 0x007fffffu;
    const uint32_t rounded = mant + 0x00000fffu + ((mant >> 13) & 1u);
    const uint32_t h_exp = exp + (rounded >> 23);
    if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (h_exp << 10) | ((rounded >> 13) & 0x03ffu));
}

__device__ inline float d_f32_round_tf32(float x) {
    const uint32_t bits = d_float_to_bits(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) return x;
    const uint32_t bias = 0x00000fffu + ((bits >> 13) & 1u);
    return d_bits_to_float((bits + bias) & ~0x00001fffu);
}

__device__ inline bool d_decode_index(float v, uint64_t limit, uint64_t &out_idx) {
    if (!(v >= 0.0f) || v > 16777216.0f) return false;
    const uint64_t idx = static_cast<uint64_t>(v);
    if (static_cast<float>(idx) != v || idx >= limit) return false;
    out_idx = idx;
    return true;
}

__device__ inline uint64_t d_rand_uniform_base(float seed, float counter) {
    const uint64_t s = static_cast<uint64_t>(d_float_to_bits(seed));
    const uint64_t c = static_cast<uint64_t>(d_float_to_bits(counter));
    return 0x9e3779b97f4a7c15ULL +
           s * 0xbf58476d1ce4e5b9ULL +
           c * 0x94d049bb133111ebULL;
}

__device__ inline float d_rand_uniform_value(uint64_t base, uint64_t i) {
    uint64_t z = i + base;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<float>(static_cast<uint32_t>(z >> 40)) * 5.9604644775390625e-8f;
}

__device__ inline bool d_topk_better(float va, uint64_t ia, float vb, uint64_t ib, bool largest) {
    const bool a_nan = (va != va);
    const bool b_nan = (vb != vb);
    if (a_nan && b_nan) return ia < ib;
    if (a_nan) return false;
    if (b_nan) return true;
    if (va == vb) return ia < ib;
    return largest ? (va > vb) : (va < vb);
}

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

__device__ inline uint64_t d_offset(const HemeSpec &s, uint64_t i, const uint64_t *stride) {
    if (s.rank == 0) return i;
    uint64_t pos = 0;
    for (uint64_t d = s.rank; d > 1; --d) {
        const uint64_t width = s.dims[d - 1];
        pos += (i % width) * stride[d - 1];
        i /= width;
    }
    return pos + i * stride[0];
}

__device__ inline void d_offsets(const HemeSpec &s, uint64_t i, uint64_t &la, uint64_t &lb) {
    if (s.rank == 0) {
        la = lb = i;
        return;
    }
    uint64_t pa = 0, pb = 0;
    for (uint64_t d = s.rank; d > 1; --d) {
        const uint64_t width = s.dims[d - 1];
        const uint64_t q = i / width;
        const uint64_t r = i - q * width;
        pa += r * s.left[d - 1];
        pb += r * s.right[d - 1];
        i = q;
    }
    la = pa + i * s.left[0];
    lb = pb + i * s.right[0];
}

__device__ inline uint64_t d_row_start(uint64_t row, uint64_t cols, uint64_t inner) {
    return (row / inner) * cols * inner + (row % inner);
}

__device__ inline float d_apply_unary(uint64_t op, float x) {
    switch (op) {
    case HE_COPY:
    case HE_GATHER: return x;
    case HE_NEG: return -x;
    case HE_SQUARE: return x * x;
    case HE_SQRT: return sqrtf(x);
    case HE_EXP: return expf(x);
    case HE_LOG: return logf(x);
    case HE_TANH: return tanhf(x);
    case HE_SIGMOID: {
        const float z = expf(-fabsf(x));
        return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
    }
    case HE_SOFTPLUS: return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
    case HE_RELU: return x < 0.0f ? 0.0f : x;
    case HE_POSITIVE: return x > 0.0f ? 1.0f : 0.0f;
    case HE_ABS: return fabsf(x);
    case HE_SIGN:
        if (x > 0.0f) return 1.0f;
        if (x < 0.0f) return -1.0f;
        return x == 0.0f ? 0.0f : x;
    case HE_SIN: return sinf(x);
    case HE_COS: return cosf(x);
    case HE_ERF: return erff(x);
    case HE_RSQRT: return 1.0f / sqrtf(x);
    case HE_FLOOR: return floorf(x);
    case HE_CEIL: return ceilf(x);
    case HE_ROUND: return roundf(x);
    case HE_SILU: {
        const float z = expf(-fabsf(x));
        const float s = x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
        return x * s;
    }
    case HE_GELU: {
        constexpr float inv_sqrt2 = 0.70710678118654752440f;
        return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
    }
    default: return NAN;
    }
}

__device__ inline float d_apply_binary(uint64_t op, float x, float y) {
    switch (op) {
    case HE_ADD: return x + y;
    case HE_SUB: return x - y;
    case HE_MUL: return x * y;
    case HE_DIV: return x / y;
    case HE_POW: return powf(x, y);
    case HE_MIN: return d_min_nan(x, y);
    case HE_MAX: return d_max_nan(x, y);
    case HE_EQ: return x == y ? 1.0f : 0.0f;
    case HE_NE: return x != y ? 1.0f : 0.0f;
    case HE_LT: return x < y ? 1.0f : 0.0f;
    case HE_LE: return x <= y ? 1.0f : 0.0f;
    case HE_GT: return x > y ? 1.0f : 0.0f;
    case HE_GE: return x >= y ? 1.0f : 0.0f;
    default: return NAN;
    }
}

// --- HIP Compute Kernels (wavefront-size agnostic across RDNA32 and CDNA64) ---

__global__ void unary_kernel(uint64_t op, uint64_t count, const float * __restrict__ a,
                             float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = d_apply_unary(op, a[i]);
    }
}

__global__ void binary_flat_kernel(uint64_t op, uint64_t count,
                                   const float * __restrict__ a,
                                   const float * __restrict__ b,
                                   float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = d_apply_binary(op, a[i], b[i]);
    }
}

__global__ void binary_strided_kernel(HemeSpec spec,
                                      const float * __restrict__ a,
                                      const float * __restrict__ b,
                                      float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < spec.count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t la = 0, lb = 0;
        d_offsets(spec, i, la, lb);
        out[i] = d_apply_binary(spec.op, a[la], b[lb]);
    }
}

__global__ void gather_strided_kernel(HemeSpec spec,
                                      const float * __restrict__ a,
                                      float * __restrict__ out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < spec.count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = a[d_offset(spec, i, spec.left)];
    }
}

__global__ void window_kernel(HemeSpec spec, const float * __restrict__ src,
                              float * __restrict__ out) {
    const uint64_t h = spec.dims[1];
    const uint64_t w = spec.dims[2];
    const uint64_t channels = spec.dims[3];
    const uint64_t kh = spec.left[0];
    const uint64_t kw = spec.left[1];
    const uint64_t stride_h = spec.left[2];
    const uint64_t pad_h = spec.left[3];
    uint64_t stride_w = stride_h;
    uint64_t pad_w = pad_h;
    uint64_t dil_h = 1;
    uint64_t dil_w = 1;
    if (spec.left[6] != 0 || spec.left[7] != 0 || spec.left[4] != 0 || spec.left[5] != 0) {
        stride_w = spec.left[4] ? spec.left[4] : stride_h;
        pad_w = spec.left[5];
        dil_h = spec.left[6] ? spec.left[6] : 1;
        dil_w = spec.left[7] ? spec.left[7] : 1;
    }

    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < spec.count;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t t = idx;
        const uint64_t c = t % channels;
        t /= channels;
        if (spec.op == HE_UNFOLD) {
            const uint64_t dx = t % kw;
            t /= kw;
            const uint64_t dy = t % kh;
            t /= kh;
            const uint64_t col = t % spec.cols;
            t /= spec.cols;
            const uint64_t row = t % spec.rows;
            const uint64_t batch = t / spec.rows;
            const uint64_t x = col * stride_w + dx * dil_w;
            const uint64_t y = row * stride_h + dy * dil_h;
            if (x < pad_w || y < pad_h || (x - pad_w) >= w || (y - pad_h) >= h) {
                out[idx] = 0.0f;
            } else {
                const uint64_t r = batch * h + (y - pad_h);
                out[idx] = src[(r * w + (x - pad_w)) * channels + c];
            }
        } else {
            const uint64_t x = (t % w) + pad_w;
            t /= w;
            const uint64_t y = (t % h) + pad_h;
            const uint64_t batch = t / h;
            float sum = 0.0f;
            for (uint64_t dy = kh; dy-- > 0;) {
                const uint64_t oy = dy * dil_h;
                if (oy > y || (y - oy) % stride_h != 0) continue;
                const uint64_t r = (y - oy) / stride_h;
                if (r >= spec.rows) continue;
                for (uint64_t dx = kw; dx-- > 0;) {
                    const uint64_t ox = dx * dil_w;
                    if (ox > x || (x - ox) % stride_w != 0) continue;
                    const uint64_t col = (x - ox) / stride_w;
                    if (col >= spec.cols) continue;
                    const uint64_t patch = (batch * spec.rows + r) * spec.cols + col;
                    sum += src[((patch * kh + dy) * kw + dx) * channels + c];
                }
            }
            out[idx] = sum;
        }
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
    const float fill = d_bits_to_float(fill_bits);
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
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = cond[i] != 0.0f ? a[i] : b[i];
    }
}

__global__ void rand_uniform_kernel(uint64_t count, const float * __restrict__ seed_ptr,
                                    const float * __restrict__ counter_ptr,
                                    float * __restrict__ out) {
    const uint64_t base = d_rand_uniform_base(*seed_ptr, *counter_ptr);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        out[i] = d_rand_uniform_value(base, i);
    }
}

// --- Reductions (FP64 accumulation for sum/mean/prod, NaN-safe max/min, tie-breaking arg) ---

__global__ void reduce_sum_mean_kernel(HemeSpec spec, const float * __restrict__ x,
                                       float * __restrict__ out) {
    __shared__ double sdata[kBlockSize];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const unsigned tid = threadIdx.x;
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        double acc = 0.0;
        if (inner == 1) {
            const float *src = x + row * cols;
            for (uint64_t j = tid; j < cols; j += kBlockSize) acc += static_cast<double>(src[j]);
        } else {
            const uint64_t start = d_row_start(row, cols, inner);
            for (uint64_t j = tid; j < cols; j += kBlockSize) {
                acc += static_cast<double>(x[start + j * inner]);
            }
        }
        sdata[tid] = acc;
        __syncthreads();
        for (unsigned s = kBlockSize >> 1; s > 0u; s >>= 1) {
            if (tid < s) sdata[tid] += sdata[tid + s];
            __syncthreads();
        }
        if (tid == 0u) {
            out[row] = static_cast<float>(spec.op == HE_MEAN ? (sdata[0] / double(cols)) : sdata[0]);
        }
        __syncthreads();
    }
}

__global__ void reduce_part_kernel(const float * __restrict__ x, double * __restrict__ partial,
                                   uint64_t cols, uint64_t parts) {
    __shared__ double sdata[kBlockSize];
    const uint64_t row = blockIdx.y;
    const uint64_t part = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const float *src = x + row * cols;
    const uint64_t stride = parts * kBlockSize;
    double acc = 0.0;
    for (uint64_t j = part * kBlockSize + tid; j < cols; j += stride) {
        acc += static_cast<double>(src[j]);
    }
    sdata[tid] = acc;
    __syncthreads();
    for (unsigned s = kBlockSize >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0u) partial[row * parts + part] = sdata[0];
}

__global__ void reduce_finish_kernel(const double * __restrict__ partial, float * __restrict__ out,
                                     uint64_t parts, uint64_t cols, bool is_mean) {
    __shared__ double sdata[kBlockSize];
    const uint64_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const double *src = partial + row * parts;
    double acc = 0.0;
    for (uint64_t j = tid; j < parts; j += kBlockSize) acc += src[j];
    sdata[tid] = acc;
    __syncthreads();
    for (unsigned s = kBlockSize >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0u) out[row] = static_cast<float>(is_mean ? (sdata[0] / double(cols)) : sdata[0]);
}

__global__ void log_softmax_kernel(HemeSpec spec, const float * __restrict__ x,
                                   float * __restrict__ out) {
    __shared__ float mdata[kBlockSize];
    __shared__ uint8_t vdata[kBlockSize];
    __shared__ double sdata[kBlockSize];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const uint64_t rows = spec.count / cols;
    const unsigned tid = threadIdx.x;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t start = (inner == 1) ? (row * cols) : d_row_start(row, cols, inner);
        float local_max = -INFINITY;
        bool has_val = false;
        for (uint64_t j = tid; j < cols; j += kBlockSize) {
            const float v = x[start + j * inner];
            local_max = has_val ? d_max_nan(local_max, v) : v;
            has_val = true;
        }
        mdata[tid] = local_max;
        vdata[tid] = has_val ? 1u : 0u;
        __syncthreads();
        for (unsigned s = kBlockSize >> 1; s > 0u; s >>= 1) {
            if (tid < s && vdata[tid + s] != 0u) {
                if (vdata[tid] == 0u) {
                    mdata[tid] = mdata[tid + s];
                    vdata[tid] = 1u;
                } else {
                    mdata[tid] = d_max_nan(mdata[tid], mdata[tid + s]);
                }
            }
            __syncthreads();
        }
        const float peak = mdata[0];

        double local_sum = 0.0;
        for (uint64_t j = tid; j < cols; j += kBlockSize) {
            local_sum += static_cast<double>(expf(x[start + j * inner] - peak));
        }
        sdata[tid] = local_sum;
        __syncthreads();
        for (unsigned s = kBlockSize >> 1; s > 0u; s >>= 1) {
            if (tid < s) sdata[tid] += sdata[tid + s];
            __syncthreads();
        }
        const float shift = static_cast<float>(log(sdata[0]));
        for (uint64_t j = tid; j < cols; j += kBlockSize) {
            const uint64_t idx = start + j * inner;
            out[idx] = (x[idx] - peak) - shift;
        }
        __syncthreads();
    }
}

__global__ void reduce_minmax_kernel(HemeSpec spec, const float * __restrict__ x,
                                     float * __restrict__ out) {
    __shared__ float fdata[kBlockSize];
    __shared__ uint8_t vdata[kBlockSize];
    const bool is_max = (spec.op == HE_REDUCE_MAX);
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const unsigned tid = threadIdx.x;
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        const uint64_t start = (inner == 1) ? (row * cols) : d_row_start(row, cols, inner);
        float best = 0.0f;
        bool has_val = false;
        for (uint64_t j = tid; j < cols; j += kBlockSize) {
            const float v = x[start + j * inner];
            if (!has_val) {
                best = v;
                has_val = true;
            } else {
                best = is_max ? d_max_nan(best, v) : d_min_nan(best, v);
            }
        }
        fdata[tid] = best;
        vdata[tid] = has_val ? 1u : 0u;
        __syncthreads();
        for (unsigned s = kBlockSize >> 1; s > 0u; s >>= 1) {
            if (tid < s && vdata[tid + s] != 0u) {
                if (vdata[tid] == 0u) {
                    fdata[tid] = fdata[tid + s];
                    vdata[tid] = 1u;
                } else {
                    fdata[tid] = is_max ? d_max_nan(fdata[tid], fdata[tid + s])
                                        : d_min_nan(fdata[tid], fdata[tid + s]);
                }
            }
            __syncthreads();
        }
        if (tid == 0u) out[row] = fdata[0];
        __syncthreads();
    }
}

__global__ void reduce_prod_kernel(HemeSpec spec, const float * __restrict__ x,
                                   float * __restrict__ out) {
    __shared__ double ddata[kBlockSize];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const unsigned tid = threadIdx.x;
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        const uint64_t start = (inner == 1) ? (row * cols) : d_row_start(row, cols, inner);
        double acc = 1.0;
        for (uint64_t j = tid; j < cols; j += kBlockSize) {
            acc *= static_cast<double>(x[start + j * inner]);
        }
        ddata[tid] = acc;
        __syncthreads();
        for (unsigned s = kBlockSize >> 1; s > 0u; s >>= 1) {
            if (tid < s) ddata[tid] *= ddata[tid + s];
            __syncthreads();
        }
        if (tid == 0u) out[row] = static_cast<float>(ddata[0]);
        __syncthreads();
    }
}

__global__ void reduce_arg_kernel(HemeSpec spec, const float * __restrict__ x,
                                  float * __restrict__ out) {
    __shared__ float fdata[kBlockSize];
    __shared__ uint64_t idata[kBlockSize];
    __shared__ uint8_t vdata[kBlockSize];
    const bool is_max = (spec.op == HE_ARGMAX);
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const unsigned tid = threadIdx.x;
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        const uint64_t start = (inner == 1) ? (row * cols) : d_row_start(row, cols, inner);
        float best_v = 0.0f;
        uint64_t best_i = 0;
        bool has_val = false;
        for (uint64_t j = tid; j < cols; j += kBlockSize) {
            const float v = x[start + j * inner];
            if (!has_val || d_arg_better(v, j, best_v, best_i, is_max)) {
                best_v = v;
                best_i = j;
                has_val = true;
            }
        }
        fdata[tid] = best_v;
        idata[tid] = best_i;
        vdata[tid] = has_val ? 1u : 0u;
        __syncthreads();
        for (unsigned s = kBlockSize >> 1; s > 0u; s >>= 1) {
            if (tid < s && vdata[tid + s] != 0u) {
                if (vdata[tid] == 0u ||
                    d_arg_better(fdata[tid + s], idata[tid + s], fdata[tid], idata[tid], is_max)) {
                    fdata[tid] = fdata[tid + s];
                    idata[tid] = idata[tid + s];
                    vdata[tid] = 1u;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) out[row] = static_cast<float>(idata[0]);
        __syncthreads();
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
        if (d_decode_index(index[i], src_axis, idx)) {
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
        if (d_decode_index(index[i], dst_axis, idx)) {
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
        if (d_decode_index(indices[j], src_axis, idx)) {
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
        if (d_decode_index(indices[j], dst_axis, idx)) {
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
                if (has_prev && !d_topk_better(prev_val, prev_idx, v, j, largest)) continue;
                if (!found || d_topk_better(v, j, best_val, best_idx, largest)) {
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

// --- Mixed-precision GEMM operand cast kernels ---

__global__ void cast_f32_to_f16_kernel(uint64_t count, const float * __restrict__ src,
                                       uint16_t * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = d_f32_to_f16_rne(src[i]);
    }
}

__global__ void cast_f32_to_bf16_kernel(uint64_t count, const float * __restrict__ src,
                                        uint16_t * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = d_f32_to_bf16_rne(src[i]);
    }
}

__global__ void round_f32_to_tf32_kernel(uint64_t count, const float * __restrict__ src,
                                         float * __restrict__ dst) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = d_f32_round_tf32(src[i]);
    }
}

// --- Device-side finiteness validation and optional RCCL scaling ---

__global__ void finite_kernel(const float * __restrict__ x, uint64_t count,
                              int32_t * __restrict__ invalid) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        if (!isfinite(x[i])) atomicExch(invalid, 1);
    }
}

__global__ void pack_validation_kernel(const int32_t * __restrict__ invalid,
                                       const float * __restrict__ objective,
                                       HostValidation * __restrict__ dst) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const float loss = *objective;
        dst->failed = (*invalid != 0 || !isfinite(loss)) ? 1 : 0;
        dst->loss = loss;
    }
}

#ifdef HEME_USE_RCCL
__global__ void scale_inplace_kernel(float * __restrict__ data, uint64_t count, float inv_world) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        data[i] *= inv_world;
    }
}
#endif

} // namespace rocm_dev

namespace {

enum class RocmBatchLayout { Paired, SharedRight, Irregular };

inline RocmBatchLayout classify_batch_layout(const HemeSpec &s) {
    uint64_t stride = 1;
    bool paired = true, shared = true;
    for (uint64_t i = s.rank; i-- > 0;) {
        if (s.dims[i] == 1) continue;
        if (s.left[i] != stride) return RocmBatchLayout::Irregular;
        paired &= (s.right[i] == stride);
        shared &= (s.right[i] == 0);
        stride *= s.dims[i];
    }
    if (paired) return RocmBatchLayout::Paired;
    return shared ? RocmBatchLayout::SharedRight : RocmBatchLayout::Irregular;
}

} // namespace

struct Rocm {
    int device = -1;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;

    hipStream_t stream = nullptr;
    rocblas_handle blas = nullptr;

    int32_t *invalid = nullptr;
    double *reduce_scratch = nullptr;
    rocm_dev::HostValidation *dev_val = nullptr;
    rocm_dev::HostValidation *host_val = nullptr;

    void *cast_a = nullptr;
    void *cast_b = nullptr;
    size_t cast_a_bytes = 0;
    size_t cast_b_bytes = 0;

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

    // --- Lifecycle and options ---

    int activate() { return rocm_dev::hip_status(hipSetDevice(device)); }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt || opt->enable_buffer_pool > 1) return HE_INVALID;
        if (opt->math_mode > HE_MATH_BF16 || opt->storage_dtype != HE_DTYPE_F32) {
            return HE_UNSUPPORTED;
        }
        if (opt->math_mode != math_mode) {
            HE_TRY(sync());
            math_mode = opt->math_mode;
        }
        return HE_OK;
    }

    int allocate_bytes(void **, size_t) { return HE_UNSUPPORTED; }
    void release_bytes(void *) {}
    int write_bytes(void *, const uint8_t *, size_t) { return HE_UNSUPPORTED; }
    int read_bytes(const void *, uint8_t *, size_t) { return HE_UNSUPPORTED; }
    int register_custom_op(const char *, HemeCustomOpFn, void *, uint64_t *) {
        return HE_UNSUPPORTED;
    }
    static int comm_unique_id(uint8_t *, size_t *) { return HE_UNSUPPORTED; }
    int comm_init_rank(int32_t, int32_t, const uint8_t *, size_t, void **) {
        return HE_UNSUPPORTED;
    }
    static int comm_destroy(void *) { return HE_UNSUPPORTED; }
    static int collective_allreduce(void *, Rocm **, void *const *, const uint64_t *,
                                    const uint32_t *, size_t, size_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_broadcast(void *, Rocm **, void **, size_t, uint64_t,
                                    uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_allgather(void *, Rocm **, void *const *, void **, size_t,
                                    uint64_t, uint64_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_reduce_scatter(void *, Rocm **, void *const *, void **, size_t,
                                         uint64_t, uint64_t, uint32_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    static int collective_alltoall(void *, Rocm **, void *const *, void **, size_t,
                                   uint64_t, uint32_t) {
        return HE_UNSUPPORTED;
    }
    int collective_p2p_send(void *, const void *, uint64_t, uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }
    int collective_p2p_recv(void *, void *, uint64_t, uint32_t, int32_t) {
        return HE_UNSUPPORTED;
    }

    void set_pool_active(bool) {}
    void invalidate_caches() {
        if (stream) (void)hipStreamSynchronize(stream);
    }

    int init(int32_t ordinal) {
        int devices = 0;
        HE_TRY(rocm_dev::hip_status(hipGetDeviceCount(&devices)));
        if (ordinal < 0 || ordinal >= devices) return HE_DEVICE;
        device = ordinal;
        HE_TRY(activate());
        HE_TRY(rocm_dev::hip_status(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)));
        if (rocblas_create_handle(&blas) != rocblas_status_success ||
            rocblas_set_stream(blas, stream) != rocblas_status_success ||
            rocblas_set_pointer_mode(blas, rocblas_pointer_mode_host) != rocblas_status_success) {
            return HE_BLAS;
        }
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
        if (stream) (void)hipStreamSynchronize(stream);
        if (cast_b) (void)hipFree(cast_b);
        if (cast_a) (void)hipFree(cast_a);
        if (host_val) (void)hipHostFree(host_val);
        if (dev_val) (void)hipFree(dev_val);
        if (reduce_scratch) (void)hipFree(reduce_scratch);
        if (invalid) (void)hipFree(invalid);
        if (blas) (void)rocblas_destroy_handle(blas);
        if (stream) (void)hipStreamDestroy(stream);
    }

    int sync() { return rocm_dev::hip_status(hipStreamSynchronize(stream)); }

    int allocate(float **ptr, size_t n) {
        if (!ptr) return HE_INVALID;
        if (n > SIZE_MAX / sizeof(float)) return HE_ALLOC;
        const size_t bytes = n == 0 ? 16 : n * sizeof(float);
        return rocm_dev::hip_status(hipMalloc(reinterpret_cast<void **>(ptr), bytes));
    }

    void release(float *ptr) {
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

    int ensure_cast_scratch(size_t need_a_bytes, size_t need_b_bytes) {
        if (cast_a_bytes < need_a_bytes) {
            if (cast_a) {
                (void)hipFree(cast_a);
                cast_a = nullptr;
                cast_a_bytes = 0;
            }
            HE_TRY(rocm_dev::hip_status(hipMalloc(&cast_a, need_a_bytes)));
            cast_a_bytes = need_a_bytes;
        }
        if (cast_b_bytes < need_b_bytes) {
            if (cast_b) {
                (void)hipFree(cast_b);
                cast_b = nullptr;
                cast_b_bytes = 0;
            }
            HE_TRY(rocm_dev::hip_status(hipMalloc(&cast_b, need_b_bytes)));
            cast_b_bytes = need_b_bytes;
        }
        return HE_OK;
    }

    // --- rocBLAS GEMM (PedanticF32, TF32, FP16, BF16) ---

    int launch_matmul(const HemeSpec &s, const float *a, const float *b, float *out) {
        const rocblas_int m = static_cast<rocblas_int>(s.rows);
        const rocblas_int n = static_cast<rocblas_int>(s.cols);
        const rocblas_int k = static_cast<rocblas_int>(s.inner);
        const uint64_t lhs_elems = s.rows * s.inner;
        const uint64_t rhs_elems = s.inner * s.cols;
        const uint64_t dst_elems = s.rows * s.cols;
        const uint64_t batches = s.count / dst_elems;
        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Row-major C[rows, n] = A[rows, k] * B[k, n]
        // becomes col-major C^T[n, rows] = B^T[n, k] * A^T[k, rows].
        auto run_single = [&](const float *lhs, const float *rhs, float *dst,
                              uint64_t eff_rows) -> int {
            const rocblas_int rm = static_cast<rocblas_int>(eff_rows);
            if (math_mode == HE_MATH_PEDANTIC_F32) {
                const rocblas_status st = rocblas_sgemm(
                    blas, rocblas_operation_none, rocblas_operation_none,
                    n, rm, k, &alpha, rhs, n, lhs, k, &beta, dst, n);
                return st == rocblas_status_success ? HE_OK : HE_BLAS;
            }
            const uint64_t a_cnt = eff_rows * s.inner;
            const uint64_t b_cnt = s.inner * s.cols;
            const unsigned ga = rocm_dev::grid_size((a_cnt + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            const unsigned gb = rocm_dev::grid_size((b_cnt + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            if (math_mode == HE_MATH_TF32) {
                HE_TRY(ensure_cast_scratch(static_cast<size_t>(a_cnt) * sizeof(float),
                                           static_cast<size_t>(b_cnt) * sizeof(float)));
                auto *fa = static_cast<float *>(cast_a);
                auto *fb = static_cast<float *>(cast_b);
                rocm_dev::round_f32_to_tf32_kernel<<<ga, rocm_dev::kBlockSize, 0, stream>>>(a_cnt, lhs, fa);
                rocm_dev::round_f32_to_tf32_kernel<<<gb, rocm_dev::kBlockSize, 0, stream>>>(b_cnt, rhs, fb);
                HE_TRY(rocm_dev::hip_status(hipGetLastError()));
                const rocblas_status st = rocblas_sgemm(
                    blas, rocblas_operation_none, rocblas_operation_none,
                    n, rm, k, &alpha, fb, n, fa, k, &beta, dst, n);
                return st == rocblas_status_success ? HE_OK : HE_BLAS;
            }
            HE_TRY(ensure_cast_scratch(static_cast<size_t>(a_cnt) * sizeof(uint16_t),
                                       static_cast<size_t>(b_cnt) * sizeof(uint16_t)));
            auto *ha = static_cast<uint16_t *>(cast_a);
            auto *hb = static_cast<uint16_t *>(cast_b);
            rocblas_datatype in_dt = rocblas_datatype_f16_r;
            if (math_mode == HE_MATH_FP16) {
                rocm_dev::cast_f32_to_f16_kernel<<<ga, rocm_dev::kBlockSize, 0, stream>>>(a_cnt, lhs, ha);
                rocm_dev::cast_f32_to_f16_kernel<<<gb, rocm_dev::kBlockSize, 0, stream>>>(b_cnt, rhs, hb);
                in_dt = rocblas_datatype_f16_r;
            } else {
                rocm_dev::cast_f32_to_bf16_kernel<<<ga, rocm_dev::kBlockSize, 0, stream>>>(a_cnt, lhs, ha);
                rocm_dev::cast_f32_to_bf16_kernel<<<gb, rocm_dev::kBlockSize, 0, stream>>>(b_cnt, rhs, hb);
                in_dt = rocblas_datatype_bf16_r;
            }
            HE_TRY(rocm_dev::hip_status(hipGetLastError()));
            const rocblas_status st = rocblas_gemm_ex(
                blas, rocblas_operation_none, rocblas_operation_none,
                n, rm, k, &alpha,
                hb, in_dt, n,
                ha, in_dt, k,
                &beta,
                dst, rocblas_datatype_f32_r, n,
                dst, rocblas_datatype_f32_r, n,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0u);
            return st == rocblas_status_success ? HE_OK : HE_BLAS;
        };

        if (batches == 1) return run_single(a, b, out, s.rows);

        const RocmBatchLayout layout = classify_batch_layout(s);
        if (layout == RocmBatchLayout::SharedRight &&
            batches <= static_cast<uint64_t>(INT_MAX) / s.rows) {
            return run_single(a, b, out, batches * s.rows);
        }

        if (layout == RocmBatchLayout::Paired && batches <= static_cast<uint64_t>(INT_MAX)) {
            const rocblas_int bc = static_cast<rocblas_int>(batches);
            const rocblas_stride sa = static_cast<rocblas_stride>(lhs_elems);
            const rocblas_stride sb = static_cast<rocblas_stride>(rhs_elems);
            const rocblas_stride sc = static_cast<rocblas_stride>(dst_elems);
            if (math_mode == HE_MATH_PEDANTIC_F32) {
                const rocblas_status st = rocblas_sgemm_strided_batched(
                    blas, rocblas_operation_none, rocblas_operation_none,
                    n, m, k, &alpha, b, n, sb, a, k, sa, &beta, out, n, sc, bc);
                return st == rocblas_status_success ? HE_OK : HE_BLAS;
            }
            const uint64_t a_cnt = batches * lhs_elems;
            const uint64_t b_cnt = batches * rhs_elems;
            const unsigned ga = rocm_dev::grid_size((a_cnt + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            const unsigned gb = rocm_dev::grid_size((b_cnt + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            if (math_mode == HE_MATH_TF32) {
                HE_TRY(ensure_cast_scratch(static_cast<size_t>(a_cnt) * sizeof(float),
                                           static_cast<size_t>(b_cnt) * sizeof(float)));
                auto *fa = static_cast<float *>(cast_a);
                auto *fb = static_cast<float *>(cast_b);
                rocm_dev::round_f32_to_tf32_kernel<<<ga, rocm_dev::kBlockSize, 0, stream>>>(a_cnt, a, fa);
                rocm_dev::round_f32_to_tf32_kernel<<<gb, rocm_dev::kBlockSize, 0, stream>>>(b_cnt, b, fb);
                HE_TRY(rocm_dev::hip_status(hipGetLastError()));
                const rocblas_status st = rocblas_sgemm_strided_batched(
                    blas, rocblas_operation_none, rocblas_operation_none,
                    n, m, k, &alpha, fb, n, sb, fa, k, sa, &beta, out, n, sc, bc);
                return st == rocblas_status_success ? HE_OK : HE_BLAS;
            }
            HE_TRY(ensure_cast_scratch(static_cast<size_t>(a_cnt) * sizeof(uint16_t),
                                       static_cast<size_t>(b_cnt) * sizeof(uint16_t)));
            auto *ha = static_cast<uint16_t *>(cast_a);
            auto *hb = static_cast<uint16_t *>(cast_b);
            rocblas_datatype in_dt = rocblas_datatype_f16_r;
            if (math_mode == HE_MATH_FP16) {
                rocm_dev::cast_f32_to_f16_kernel<<<ga, rocm_dev::kBlockSize, 0, stream>>>(a_cnt, a, ha);
                rocm_dev::cast_f32_to_f16_kernel<<<gb, rocm_dev::kBlockSize, 0, stream>>>(b_cnt, b, hb);
                in_dt = rocblas_datatype_f16_r;
            } else {
                rocm_dev::cast_f32_to_bf16_kernel<<<ga, rocm_dev::kBlockSize, 0, stream>>>(a_cnt, a, ha);
                rocm_dev::cast_f32_to_bf16_kernel<<<gb, rocm_dev::kBlockSize, 0, stream>>>(b_cnt, b, hb);
                in_dt = rocblas_datatype_bf16_r;
            }
            HE_TRY(rocm_dev::hip_status(hipGetLastError()));
            const rocblas_status st = rocblas_gemm_strided_batched_ex(
                blas, rocblas_operation_none, rocblas_operation_none,
                n, m, k, &alpha,
                hb, in_dt, n, sb,
                ha, in_dt, k, sa,
                &beta,
                out, rocblas_datatype_f32_r, n, sc,
                out, rocblas_datatype_f32_r, n, sc,
                bc, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0u);
            return st == rocblas_status_success ? HE_OK : HE_BLAS;
        }

        for (uint64_t bi = 0; bi < batches; ++bi) {
            const float *lhs = a + offset(s, bi, s.left) * lhs_elems;
            const float *rhs = b + offset(s, bi, s.right) * rhs_elems;
            HE_TRY(run_single(lhs, rhs, out + bi * dst_elems, s.rows));
        }
        return HE_OK;
    }

    // --- Single-operation compute dispatch ---

    int compute(const HemeSpec &s, const float *a, const float *b, const float *c, float *out) {
        if (s.op >= HE_CAST) return HE_UNSUPPORTED;
        if (s.op == HE_MATMUL) return launch_matmul(s, a, b, out);
        if (s.op == HE_COPY) {
            return rocm_dev::hip_status(
                hipMemcpyAsync(out, a, s.count * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        const unsigned blocks_1d =
            rocm_dev::grid_size((s.count + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);

        if (is_unary_op(s.op)) {
            rocm_dev::unary_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(s.op, s.count, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (is_binary_op(s.op)) {
            if (s.rank == 0) {
                rocm_dev::binary_flat_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                    s.op, s.count, a, b, out);
            } else {
                rocm_dev::binary_strided_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
                    s, a, b, out);
            }
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_GATHER) {
            rocm_dev::gather_strided_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(s, a, out);
            return rocm_dev::hip_status(hipGetLastError());
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD) {
            rocm_dev::window_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(s, a, out);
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
            rocm_dev::select_kernel<<<blocks_1d, rocm_dev::kBlockSize, 0, stream>>>(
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

    // --- Schedule execution, profiling, validation, and collectives ---

    template <class Fn>
    int replay(ReplayKey, Fn &&fn) { return fn(); }

    bool slot_elided(uint64_t, uint8_t, uint64_t) const { return false; }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t) {
        return run_eager(*this, slots, count);
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return run_eager(*this, slots, count);
    }

    int begin_profile(const Slot *, uint64_t) { return sync(); }

    int profile_step(const Slot *, uint64_t, const HemeSpec &s,
                     const float *a, const float *b, const float *c, float *out,
                     uint64_t *elapsed_ns) {
        hipEvent_t ev0 = nullptr;
        hipEvent_t ev1 = nullptr;
        HE_TRY(rocm_dev::hip_status(hipEventCreate(&ev0)));
        if (hipEventCreate(&ev1) != hipSuccess) {
            (void)hipEventDestroy(ev0);
            return HE_DEVICE;
        }
        int rc = rocm_dev::hip_status(hipEventRecord(ev0, stream));
        if (rc == HE_OK) rc = compute(s, a, b, c, out);
        if (rc == HE_OK) rc = rocm_dev::hip_status(hipEventRecord(ev1, stream));
        if (rc == HE_OK) rc = rocm_dev::hip_status(hipEventSynchronize(ev1));
        if (rc == HE_OK) {
            float ms = 0.0f;
            rc = rocm_dev::hip_status(hipEventElapsedTime(&ms, ev0, ev1));
            if (rc == HE_OK) {
                *elapsed_ns = ms > 0.0f ? static_cast<uint64_t>(ms * 1.0e6f + 0.5f) : 0ULL;
            }
        }
        (void)hipEventDestroy(ev1);
        (void)hipEventDestroy(ev0);
        return rc;
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        HE_TRY(rocm_dev::hip_status(hipMemsetAsync(invalid, 0, sizeof(*invalid), stream)));
        HE_TRY(run_eager(*this, slots, size));
        for (size_t u = 0; u < changes; ++u) {
            const uint64_t src = updates[u].source;
            const uint64_t n = slots[src].spec.count;
            const unsigned blocks =
                rocm_dev::grid_size((n + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
            rocm_dev::finite_kernel<<<blocks, rocm_dev::kBlockSize, 0, stream>>>(
                slots[src].data, n, invalid);
            HE_TRY(rocm_dev::hip_status(hipGetLastError()));
        }
        rocm_dev::pack_validation_kernel<<<1u, 1u, 0, stream>>>(
            invalid, slots[objective].data, dev_val);
        HE_TRY(rocm_dev::hip_status(hipGetLastError()));
        return rocm_dev::hip_status(
            hipMemcpyAsync(host_val, dev_val, sizeof(rocm_dev::HostValidation),
                           hipMemcpyDeviceToHost, stream));
    }

    int finish_validation(float *loss) {
        HE_TRY(sync());
        *loss = host_val->loss;
        return host_val->failed ? HE_NONFINITE : HE_OK;
    }

    static int allreduce_mean(Rocm **runtimes, float **buffers, size_t world_size, uint64_t count) {
#ifdef HEME_USE_RCCL
        if (!runtimes || !buffers || world_size == 0) return HE_INVALID;
        if (world_size == 1 || count == 0) return HE_OK;
        std::vector<int> devs(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            if (!runtimes[r] || !buffers[r]) return HE_INVALID;
            devs[r] = runtimes[r]->device;
            // RCCL requires distinct devices per communicator rank.
            for (size_t p = 0; p < r; ++p) {
                if (devs[p] == devs[r]) return HE_UNSUPPORTED;
            }
        }
        std::vector<ncclComm_t> comms(world_size, nullptr);
        if (ncclCommInitAll(comms.data(), static_cast<int>(world_size), devs.data()) != ncclSuccess) {
            return HE_DEVICE;
        }
        int rc = HE_OK;
        bool in_group = false;
        if (ncclGroupStart() == ncclSuccess) {
            in_group = true;
        } else {
            rc = HE_DEVICE;
        }
        for (size_t r = 0; r < world_size && rc == HE_OK; ++r) {
            rc = runtimes[r]->activate();
            if (rc == HE_OK &&
                ncclAllReduce(buffers[r], buffers[r], static_cast<size_t>(count), ncclFloat,
                              ncclSum, comms[r], runtimes[r]->stream) != ncclSuccess) {
                rc = HE_DEVICE;
            }
        }
        if (in_group && ncclGroupEnd() != ncclSuccess && rc == HE_OK) {
            rc = HE_DEVICE;
        }

        const float inv_world = 1.0f / static_cast<float>(world_size);
        const unsigned blocks =
            rocm_dev::grid_size((count + rocm_dev::kBlockSize - 1) / rocm_dev::kBlockSize);
        for (size_t r = 0; r < world_size && rc == HE_OK; ++r) {
            rc = runtimes[r]->activate();
            if (rc == HE_OK) {
                rocm_dev::scale_inplace_kernel<<<blocks, rocm_dev::kBlockSize, 0, runtimes[r]->stream>>>(
                    buffers[r], count, inv_world);
                rc = rocm_dev::hip_status(hipGetLastError());
            }
        }
        for (size_t r = 0; r < world_size; ++r) {
            if (runtimes[r]->activate() == HE_OK) {
                const int s = runtimes[r]->sync();
                if (rc == HE_OK) rc = s;
            }
            if (comms[r]) (void)ncclCommDestroy(comms[r]);
        }
        return rc;
#else
        (void)runtimes;
        (void)buffers;
        (void)world_size;
        (void)count;
        return HE_UNSUPPORTED;
#endif
    }
};

} // namespace heme

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Rocm>::api();
}
