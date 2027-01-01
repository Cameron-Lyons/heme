#pragma once
// ABI v4.1 ROCm HIP kernels:
// 1. Native non-F32 general compute kernels (exact F64/I64/U64/I32/U32/I16/U16/I8/U8/BOOL +
//    direct F16/BF16/FP8 elementwise, select, reduce, gather, matmul without f32_tmp truncation).
// 2. Wavefront-size-agnostic WMMA (RDNA3/4 Wave32) & MFMA (CDNA2/3 Wave64) FlashAttention
//    forward & backward matrix-core kernels with clean scalar fallback.
// 3. Packed variable-length FlashAttention (`HE_OP_FLASH_ATTN_VARLEN`).
// 4. Additional fused kernels (`cross_entropy_rows`, `bias_permute_0213`, `mse_fwd_bwd`).

#include <hip/hip_runtime.h>
#include "../common/engine.hpp"

#include <cmath>
#include <cstdint>

namespace heme {
namespace rocm_dev {

struct HostValidation {
    int32_t failed;
    float loss;
};

// --- Exact integer & F64 device helpers ---

__device__ __host__ inline bool d_is_int_dtype(uint32_t dt) {
    return dt == HE_DTYPE_I8 || dt == HE_DTYPE_U8 || dt == HE_DTYPE_I16 || dt == HE_DTYPE_U16 ||
           dt == HE_DTYPE_I32 || dt == HE_DTYPE_U32 || dt == HE_DTYPE_I64 || dt == HE_DTYPE_U64 ||
           dt == HE_DTYPE_BOOL;
}

__device__ __host__ inline bool d_is_unsigned_dtype(uint32_t dt) {
    return dt == HE_DTYPE_U8 || dt == HE_DTYPE_U16 || dt == HE_DTYPE_U32 || dt == HE_DTYPE_U64 ||
           dt == HE_DTYPE_BOOL;
}

__device__ inline int64_t d_load_i64(const void *p, uint32_t dt, uint64_t idx) {
    switch (dt) {
    case HE_DTYPE_I8:   return static_cast<int64_t>(static_cast<const int8_t *>(p)[idx]);
    case HE_DTYPE_U8:   return static_cast<int64_t>(static_cast<const uint8_t *>(p)[idx]);
    case HE_DTYPE_I16:  return static_cast<int64_t>(static_cast<const int16_t *>(p)[idx]);
    case HE_DTYPE_U16:  return static_cast<int64_t>(static_cast<const uint16_t *>(p)[idx]);
    case HE_DTYPE_I32:  return static_cast<int64_t>(static_cast<const int32_t *>(p)[idx]);
    case HE_DTYPE_U32:  return static_cast<int64_t>(static_cast<const uint32_t *>(p)[idx]);
    case HE_DTYPE_I64:  return static_cast<const int64_t *>(p)[idx];
    case HE_DTYPE_U64:  return static_cast<int64_t>(static_cast<const uint64_t *>(p)[idx]);
    case HE_DTYPE_BOOL: return static_cast<const uint8_t *>(p)[idx] ? 1LL : 0LL;
    case HE_DTYPE_F64:  return static_cast<int64_t>(static_cast<const double *>(p)[idx]);
    default:            return static_cast<int64_t>(load_scalar_as_f32(p, dt, idx));
    }
}

__device__ inline uint64_t d_load_u64(const void *p, uint32_t dt, uint64_t idx) {
    switch (dt) {
    case HE_DTYPE_U8:   return static_cast<uint64_t>(static_cast<const uint8_t *>(p)[idx]);
    case HE_DTYPE_U16:  return static_cast<uint64_t>(static_cast<const uint16_t *>(p)[idx]);
    case HE_DTYPE_U32:  return static_cast<uint64_t>(static_cast<const uint32_t *>(p)[idx]);
    case HE_DTYPE_U64:  return static_cast<const uint64_t *>(p)[idx];
    case HE_DTYPE_BOOL: return static_cast<const uint8_t *>(p)[idx] ? 1ULL : 0ULL;
    default:            return static_cast<uint64_t>(d_load_i64(p, dt, idx));
    }
}

__device__ inline void d_store_i64(void *p, uint32_t dt, uint64_t idx, int64_t v) {
    switch (dt) {
    case HE_DTYPE_I8:   static_cast<int8_t *>(p)[idx] = static_cast<int8_t>(v); break;
    case HE_DTYPE_U8:   static_cast<uint8_t *>(p)[idx] = static_cast<uint8_t>(v); break;
    case HE_DTYPE_I16:  static_cast<int16_t *>(p)[idx] = static_cast<int16_t>(v); break;
    case HE_DTYPE_U16:  static_cast<uint16_t *>(p)[idx] = static_cast<uint16_t>(v); break;
    case HE_DTYPE_I32:  static_cast<int32_t *>(p)[idx] = static_cast<int32_t>(v); break;
    case HE_DTYPE_U32:  static_cast<uint32_t *>(p)[idx] = static_cast<uint32_t>(v); break;
    case HE_DTYPE_I64:  static_cast<int64_t *>(p)[idx] = v; break;
    case HE_DTYPE_U64:  static_cast<uint64_t *>(p)[idx] = static_cast<uint64_t>(v); break;
    case HE_DTYPE_BOOL: static_cast<uint8_t *>(p)[idx] = v ? 1u : 0u; break;
    case HE_DTYPE_F64:  static_cast<double *>(p)[idx] = static_cast<double>(v); break;
    default:            store_f32_as_scalar(p, dt, idx, static_cast<float>(v)); break;
    }
}

__device__ inline double d_load_f64(const void *p, uint32_t dt, uint64_t idx) {
    if (dt == HE_DTYPE_F64) return static_cast<const double *>(p)[idx];
    if (dt == HE_DTYPE_I64) return static_cast<double>(static_cast<const int64_t *>(p)[idx]);
    if (dt == HE_DTYPE_U64) return static_cast<double>(static_cast<const uint64_t *>(p)[idx]);
    return static_cast<double>(load_scalar_as_f32(p, dt, idx));
}

__device__ inline void d_store_f64(void *p, uint32_t dt, uint64_t idx, double v) {
    if (dt == HE_DTYPE_F64) { static_cast<double *>(p)[idx] = v; return; }
    if (dt == HE_DTYPE_I64) { static_cast<int64_t *>(p)[idx] = static_cast<int64_t>(v); return; }
    if (dt == HE_DTYPE_U64) { static_cast<uint64_t *>(p)[idx] = v <= 0.0 ? 0ULL : static_cast<uint64_t>(v); return; }
    store_f32_as_scalar(p, dt, idx, static_cast<float>(v));
}

__device__ inline void d_strided_offsets(const HemeSpec &s, uint64_t idx,
                                         uint64_t &oa, uint64_t &ob) {
    if (s.rank == 0) { oa = idx; ob = idx; return; }
    uint64_t rem = idx;
    oa = 0; ob = 0;
    for (int d = static_cast<int>(s.rank) - 1; d >= 0; --d) {
        const uint64_t dim = s.dims[d];
        const uint64_t c = rem % dim;
        rem /= dim;
        oa += c * s.left[d];
        ob += c * s.right[d];
    }
}

// --- Native Non-F32 General Kernels (zero f32_tmp truncation for F64/I64/U64/I32/U32/I16/U16 & native F16/BF16/FP8) ---

__global__ void typed_unary_kernel(HemeSpec s, uint32_t a_dt, uint32_t out_dt,
                                   const void * __restrict__ a, void * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool use_f64 = (a_dt == HE_DTYPE_F64 || out_dt == HE_DTYPE_F64);
    const bool use_int = !use_f64 && d_is_int_dtype(a_dt) && d_is_int_dtype(out_dt);
    const bool uns = use_int && d_is_unsigned_dtype(a_dt);

    for (uint64_t i = tid; i < s.count; i += stride) {
        if (use_f64) {
            const double x = d_load_f64(a, a_dt, i);
            double y = x;
            switch (s.op) {
            case HE_COPY: y = x; break;
            case HE_NEG: y = -x; break;
            case HE_SQUARE: y = x * x; break;
            case HE_SQRT: y = sqrt(x); break;
            case HE_EXP: y = exp(x); break;
            case HE_LOG: y = log(x); break;
            case HE_TANH: y = tanh(x); break;
            case HE_SIGMOID: y = 1.0 / (1.0 + exp(-x)); break;
            case HE_SOFTPLUS: y = x > 40.0 ? x : log1p(exp(x)); break;
            case HE_RELU: y = x > 0.0 ? x : 0.0; break;
            case HE_POSITIVE: y = x > 0.0 ? 1.0 : 0.0; break;
            case HE_ABS: y = fabs(x); break;
            case HE_SIGN: y = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : (isnan(x) ? x : 0.0)); break;
            case HE_SIN: y = sin(x); break;
            case HE_COS: y = cos(x); break;
            case HE_ERF: y = erf(x); break;
            case HE_RSQRT: y = 1.0 / sqrt(x); break;
            case HE_FLOOR: y = floor(x); break;
            case HE_CEIL: y = ceil(x); break;
            case HE_ROUND: y = round(x); break;
            case HE_SILU: y = x / (1.0 + exp(-x)); break;
            case HE_GELU: y = 0.5 * x * (1.0 + erf(x * 0.70710678118654752440)); break;
            default: break;
            }
            d_store_f64(out, out_dt, i, y);
        } else if (use_int) {
            if (uns) {
                const uint64_t x = d_load_u64(a, a_dt, i);
                uint64_t y = x;
                if (s.op == HE_NEG) y = static_cast<uint64_t>(-static_cast<int64_t>(x));
                else if (s.op == HE_SQUARE) y = x * x;
                else if (s.op == HE_SIGN || s.op == HE_POSITIVE) y = x > 0ULL ? 1ULL : 0ULL;
                d_store_i64(out, out_dt, i, static_cast<int64_t>(y));
            } else {
                const int64_t x = d_load_i64(a, a_dt, i);
                int64_t y = x;
                if (s.op == HE_NEG) y = -x;
                else if (s.op == HE_ABS) y = x < 0 ? -x : x;
                else if (s.op == HE_RELU) y = x > 0 ? x : 0;
                else if (s.op == HE_POSITIVE) y = x > 0 ? 1 : 0;
                else if (s.op == HE_SQUARE) y = x * x;
                else if (s.op == HE_SIGN) y = (x > 0) ? 1 : ((x < 0) ? -1 : 0);
                d_store_i64(out, out_dt, i, y);
            }
        } else {
            const float x = load_scalar_as_f32(a, a_dt, i);
            float y = x;
            switch (s.op) {
            case HE_COPY: y = x; break;
            case HE_NEG: y = -x; break;
            case HE_SQUARE: y = x * x; break;
            case HE_SQRT: y = sqrtf(x); break;
            case HE_EXP: y = expf(x); break;
            case HE_LOG: y = logf(x); break;
            case HE_TANH: y = tanhf(x); break;
            case HE_SIGMOID: y = 1.0f / (1.0f + expf(-x)); break;
            case HE_SOFTPLUS: y = x > 20.0f ? x : log1pf(expf(x)); break;
            case HE_RELU: y = x > 0.0f ? x : 0.0f; break;
            case HE_POSITIVE: y = x > 0.0f ? 1.0f : 0.0f; break;
            case HE_ABS: y = fabsf(x); break;
            case HE_SIGN: y = (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : (isnan(x) ? x : 0.0f)); break;
            case HE_SIN: y = sinf(x); break;
            case HE_COS: y = cosf(x); break;
            case HE_ERF: y = erff(x); break;
            case HE_RSQRT: y = rsqrtf(x); break;
            case HE_FLOOR: y = floorf(x); break;
            case HE_CEIL: y = ceilf(x); break;
            case HE_ROUND: y = roundf(x); break;
            case HE_SILU: y = x / (1.0f + expf(-x)); break;
            case HE_GELU: y = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); break;
            default: break;
            }
            store_f32_as_scalar(out, out_dt, i, y);
        }
    }
}

__global__ void typed_binary_kernel(HemeSpec s, uint32_t a_dt, uint32_t b_dt, uint32_t out_dt,
                                    const void * __restrict__ a, const void * __restrict__ b,
                                    void * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool use_f64 = (a_dt == HE_DTYPE_F64 || b_dt == HE_DTYPE_F64 || out_dt == HE_DTYPE_F64);
    const bool use_int = !use_f64 && d_is_int_dtype(a_dt) && d_is_int_dtype(b_dt) && d_is_int_dtype(out_dt);
    const bool uns = use_int && d_is_unsigned_dtype(a_dt) && d_is_unsigned_dtype(b_dt);

    for (uint64_t i = tid; i < s.count; i += stride) {
        uint64_t ia = 0, ib = 0;
        d_strided_offsets(s, i, ia, ib);
        if (use_f64) {
            const double va = d_load_f64(a, a_dt, ia);
            const double vb = d_load_f64(b, b_dt, ib);
            double y = 0.0;
            switch (s.op) {
            case HE_ADD: y = va + vb; break;
            case HE_SUB: y = va - vb; break;
            case HE_MUL: y = va * vb; break;
            case HE_DIV: y = va / vb; break;
            case HE_POW: y = pow(va, vb); break;
            case HE_MAX: y = (isnan(va) || isnan(vb)) ? NAN : (va > vb ? va : vb); break;
            case HE_MIN: y = (isnan(va) || isnan(vb)) ? NAN : (va < vb ? va : vb); break;
            case HE_EQ: y = va == vb ? 1.0 : 0.0; break;
            case HE_NE: y = va != vb ? 1.0 : 0.0; break;
            case HE_LT: y = va < vb ? 1.0 : 0.0; break;
            case HE_LE: y = va <= vb ? 1.0 : 0.0; break;
            case HE_GT: y = va > vb ? 1.0 : 0.0; break;
            case HE_GE: y = va >= vb ? 1.0 : 0.0; break;
            default: break;
            }
            d_store_f64(out, out_dt, i, y);
        } else if (use_int) {
            if (uns) {
                const uint64_t va = d_load_u64(a, a_dt, ia);
                const uint64_t vb = d_load_u64(b, b_dt, ib);
                uint64_t y = 0;
                switch (s.op) {
                case HE_ADD: y = va + vb; break;
                case HE_SUB: y = va - vb; break;
                case HE_MUL: y = va * vb; break;
                case HE_DIV: y = vb ? (va / vb) : 0ULL; break;
                case HE_MAX: y = va > vb ? va : vb; break;
                case HE_MIN: y = va < vb ? va : vb; break;
                case HE_EQ: y = va == vb ? 1ULL : 0ULL; break;
                case HE_NE: y = va != vb ? 1ULL : 0ULL; break;
                case HE_LT: y = va < vb ? 1ULL : 0ULL; break;
                case HE_LE: y = va <= vb ? 1ULL : 0ULL; break;
                case HE_GT: y = va > vb ? 1ULL : 0ULL; break;
                case HE_GE: y = va >= vb ? 1ULL : 0ULL; break;
                default: break;
                }
                d_store_i64(out, out_dt, i, static_cast<int64_t>(y));
            } else {
                const int64_t va = d_load_i64(a, a_dt, ia);
                const int64_t vb = d_load_i64(b, b_dt, ib);
                int64_t y = 0;
                switch (s.op) {
                case HE_ADD: y = va + vb; break;
                case HE_SUB: y = va - vb; break;
                case HE_MUL: y = va * vb; break;
                case HE_DIV: y = vb ? (va / vb) : 0LL; break;
                case HE_MAX: y = va > vb ? va : vb; break;
                case HE_MIN: y = va < vb ? va : vb; break;
                case HE_EQ: y = va == vb ? 1LL : 0LL; break;
                case HE_NE: y = va != vb ? 1LL : 0LL; break;
                case HE_LT: y = va < vb ? 1LL : 0LL; break;
                case HE_LE: y = va <= vb ? 1LL : 0LL; break;
                case HE_GT: y = va > vb ? 1LL : 0LL; break;
                case HE_GE: y = va >= vb ? 1LL : 0LL; break;
                default: break;
                }
                d_store_i64(out, out_dt, i, y);
            }
        } else {
            const float va = load_scalar_as_f32(a, a_dt, ia);
            const float vb = load_scalar_as_f32(b, b_dt, ib);
            float y = 0.0f;
            switch (s.op) {
            case HE_ADD: y = va + vb; break;
            case HE_SUB: y = va - vb; break;
            case HE_MUL: y = va * vb; break;
            case HE_DIV: y = va / vb; break;
            case HE_POW: y = powf(va, vb); break;
            case HE_MAX: y = (isnan(va) || isnan(vb)) ? NAN : (va > vb ? va : vb); break;
            case HE_MIN: y = (isnan(va) || isnan(vb)) ? NAN : (va < vb ? va : vb); break;
            case HE_EQ: y = va == vb ? 1.0f : 0.0f; break;
            case HE_NE: y = va != vb ? 1.0f : 0.0f; break;
            case HE_LT: y = va < vb ? 1.0f : 0.0f; break;
            case HE_LE: y = va <= vb ? 1.0f : 0.0f; break;
            case HE_GT: y = va > vb ? 1.0f : 0.0f; break;
            case HE_GE: y = va >= vb ? 1.0f : 0.0f; break;
            default: break;
            }
            store_f32_as_scalar(out, out_dt, i, y);
        }
    }
}

__global__ void typed_select_kernel(HemeSpec s, uint32_t a_dt, uint32_t b_dt, uint32_t c_dt,
                                    uint32_t out_dt, const void * __restrict__ a,
                                    const void * __restrict__ b, const void * __restrict__ c,
                                    void * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool use_f64 = (out_dt == HE_DTYPE_F64 || b_dt == HE_DTYPE_F64 || c_dt == HE_DTYPE_F64);
    const bool use_int = !use_f64 && d_is_int_dtype(out_dt) && d_is_int_dtype(b_dt) && d_is_int_dtype(c_dt);
    for (uint64_t i = tid; i < s.count; i += stride) {
        uint64_t ia = i, ib = i, ic = i;
        if (s.rank > 0) {
            uint64_t rem = i;
            ia = 0; ib = 0; ic = 0;
            for (int d = static_cast<int>(s.rank) - 1; d >= 0; --d) {
                const uint64_t dim = s.dims[d];
                const uint64_t cc = rem % dim;
                rem /= dim;
                ia += cc * s.left[d];
                ib += cc * s.right[d];
                ic += cc * s.left[d + 8];
            }
        }
        const bool cond = (load_scalar_as_f32(a, a_dt, ia) != 0.0f);
        if (use_f64) {
            d_store_f64(out, out_dt, i, cond ? d_load_f64(b, b_dt, ib) : d_load_f64(c, c_dt, ic));
        } else if (use_int) {
            d_store_i64(out, out_dt, i, cond ? d_load_i64(b, b_dt, ib) : d_load_i64(c, c_dt, ic));
        } else {
            store_f32_as_scalar(out, out_dt, i, cond ? load_scalar_as_f32(b, b_dt, ib) : load_scalar_as_f32(c, c_dt, ic));
        }
    }
}

__global__ void typed_reduce_kernel(HemeSpec s, uint32_t a_dt, uint32_t out_dt,
                                    const void * __restrict__ a, void * __restrict__ out) {
    const uint64_t out_idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (out_idx >= s.count) return;
    const uint64_t cols = s.cols, inner = s.inner;
    const uint64_t outer = out_idx / inner;
    const uint64_t ii = out_idx % inner;
    const uint64_t base = outer * cols * inner + ii;

    if (a_dt == HE_DTYPE_F64 || out_dt == HE_DTYPE_F64) {
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            double acc = 0.0;
            for (uint64_t c = 0; c < cols; ++c) acc += d_load_f64(a, a_dt, base + c * inner);
            d_store_f64(out, out_dt, out_idx, s.op == HE_MEAN ? (acc / double(cols)) : acc);
            return;
        }
        if (s.op == HE_REDUCE_PROD) {
            double acc = 1.0;
            for (uint64_t c = 0; c < cols; ++c) acc *= d_load_f64(a, a_dt, base + c * inner);
            d_store_f64(out, out_dt, out_idx, acc);
            return;
        }
        double best = d_load_f64(a, a_dt, base);
        uint64_t bi = 0;
        const bool is_max = (s.op == HE_REDUCE_MAX || s.op == HE_ARGMAX);
        for (uint64_t c = 1; c < cols; ++c) {
            const double v = d_load_f64(a, a_dt, base + c * inner);
            if (isnan(v) && !isnan(best)) { best = v; bi = c; }
            else if (!isnan(best) && ((is_max && v > best) || (!is_max && v < best))) { best = v; bi = c; }
        }
        if (s.op == HE_ARGMAX || s.op == HE_ARGMIN) d_store_i64(out, out_dt, out_idx, static_cast<int64_t>(bi));
        else d_store_f64(out, out_dt, out_idx, best);
        return;
    }

    if (d_is_int_dtype(a_dt) && (d_is_int_dtype(out_dt) || s.op == HE_ARGMAX || s.op == HE_ARGMIN)) {
        if (d_is_unsigned_dtype(a_dt)) {
            if (s.op == HE_SUM || s.op == HE_MEAN) {
                uint64_t acc = 0;
                for (uint64_t c = 0; c < cols; ++c) acc += d_load_u64(a, a_dt, base + c * inner);
                d_store_i64(out, out_dt, out_idx, static_cast<int64_t>(s.op == HE_MEAN ? (acc / cols) : acc));
                return;
            }
            if (s.op == HE_REDUCE_PROD) {
                uint64_t acc = 1;
                for (uint64_t c = 0; c < cols; ++c) acc *= d_load_u64(a, a_dt, base + c * inner);
                d_store_i64(out, out_dt, out_idx, static_cast<int64_t>(acc));
                return;
            }
            uint64_t best = d_load_u64(a, a_dt, base);
            uint64_t bi = 0;
            const bool is_max = (s.op == HE_REDUCE_MAX || s.op == HE_ARGMAX);
            for (uint64_t c = 1; c < cols; ++c) {
                const uint64_t v = d_load_u64(a, a_dt, base + c * inner);
                if ((is_max && v > best) || (!is_max && v < best)) { best = v; bi = c; }
            }
            d_store_i64(out, out_dt, out_idx, static_cast<int64_t>((s.op == HE_ARGMAX || s.op == HE_ARGMIN) ? bi : best));
            return;
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            int64_t acc = 0;
            for (uint64_t c = 0; c < cols; ++c) acc += d_load_i64(a, a_dt, base + c * inner);
            d_store_i64(out, out_dt, out_idx, s.op == HE_MEAN ? (acc / static_cast<int64_t>(cols)) : acc);
            return;
        }
        if (s.op == HE_REDUCE_PROD) {
            int64_t acc = 1;
            for (uint64_t c = 0; c < cols; ++c) acc *= d_load_i64(a, a_dt, base + c * inner);
            d_store_i64(out, out_dt, out_idx, acc);
            return;
        }
        int64_t best = d_load_i64(a, a_dt, base);
        uint64_t bi = 0;
        const bool is_max = (s.op == HE_REDUCE_MAX || s.op == HE_ARGMAX);
        for (uint64_t c = 1; c < cols; ++c) {
            const int64_t v = d_load_i64(a, a_dt, base + c * inner);
            if ((is_max && v > best) || (!is_max && v < best)) { best = v; bi = c; }
        }
        d_store_i64(out, out_dt, out_idx, (s.op == HE_ARGMAX || s.op == HE_ARGMIN) ? static_cast<int64_t>(bi) : best);
        return;
    }

    // Native F16/BF16/FP8 direct reduce (no f32_tmp staging!)
    if (s.op == HE_SUM || s.op == HE_MEAN) {
        double acc = 0.0;
        for (uint64_t c = 0; c < cols; ++c) acc += double(load_scalar_as_f32(a, a_dt, base + c * inner));
        store_f32_as_scalar(out, out_dt, out_idx, float(s.op == HE_MEAN ? (acc / double(cols)) : acc));
        return;
    }
    if (s.op == HE_REDUCE_PROD) {
        double acc = 1.0;
        for (uint64_t c = 0; c < cols; ++c) acc *= double(load_scalar_as_f32(a, a_dt, base + c * inner));
        store_f32_as_scalar(out, out_dt, out_idx, float(acc));
        return;
    }
    float best = load_scalar_as_f32(a, a_dt, base);
    uint64_t bi = 0;
    const bool is_max = (s.op == HE_REDUCE_MAX || s.op == HE_ARGMAX);
    for (uint64_t c = 1; c < cols; ++c) {
        const float v = load_scalar_as_f32(a, a_dt, base + c * inner);
        if (isnan(v) && !isnan(best)) { best = v; bi = c; }
        else if (!isnan(best) && ((is_max && v > best) || (!is_max && v < best))) { best = v; bi = c; }
    }
    store_f32_as_scalar(out, out_dt, out_idx, (s.op == HE_ARGMAX || s.op == HE_ARGMIN) ? float(bi) : best);
}

__global__ void typed_gather_kernel(HemeSpec s, uint32_t a_dt, uint32_t out_dt,
                                    const void * __restrict__ a, void * __restrict__ out) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < s.count; i += stride) {
        uint64_t rem = i, src = 0;
        for (int d = static_cast<int>(s.rank) - 1; d >= 0; --d) {
            const uint64_t dim = s.dims[d];
            const uint64_t c = rem % dim;
            rem /= dim;
            src += c * s.left[d];
        }
        if (a_dt == HE_DTYPE_F64 || out_dt == HE_DTYPE_F64) {
            d_store_f64(out, out_dt, i, d_load_f64(a, a_dt, src));
        } else if (d_is_int_dtype(a_dt) && d_is_int_dtype(out_dt)) {
            d_store_i64(out, out_dt, i, d_load_i64(a, a_dt, src));
        } else {
            store_f32_as_scalar(out, out_dt, i, load_scalar_as_f32(a, a_dt, src));
        }
    }
}

__global__ void typed_int_matmul_kernel(HemeSpec s, uint32_t a_dt, uint32_t b_dt, uint32_t out_dt,
                                        const void * __restrict__ a, const void * __restrict__ b,
                                        void * __restrict__ out, bool trans_a, bool trans_b) {
    const uint64_t M = s.rows, N = s.cols, K = s.inner;
    const uint64_t dst_elems = M * N;
    const uint64_t batches = s.count / dst_elems;
    const uint64_t gid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= s.count) return;
    const uint64_t batch = gid / dst_elems;
    const uint64_t rem = gid % dst_elems;
    const uint64_t r = rem / N, c = rem % N;
    if (batch >= batches) return;
    uint64_t ab = 0, bb = 0;
    if (s.rank > 0) d_strided_offsets(s, batch, ab, bb);
    const uint64_t a_base = ab * M * K;
    const uint64_t b_base = bb * K * N;
    if (d_is_unsigned_dtype(a_dt) && d_is_unsigned_dtype(b_dt)) {
        uint64_t acc = 0;
        for (uint64_t k = 0; k < K; ++k) {
            const uint64_t ai = trans_a ? (a_base + k * M + r) : (a_base + r * K + k);
            const uint64_t bi = trans_b ? (b_base + c * K + k) : (b_base + k * N + c);
            acc += d_load_u64(a, a_dt, ai) * d_load_u64(b, b_dt, bi);
        }
        d_store_i64(out, out_dt, gid, static_cast<int64_t>(acc));
    } else {
        int64_t acc = 0;
        for (uint64_t k = 0; k < K; ++k) {
            const uint64_t ai = trans_a ? (a_base + k * M + r) : (a_base + r * K + k);
            const uint64_t bi = trans_b ? (b_base + c * K + k) : (b_base + k * N + c);
            acc += d_load_i64(a, a_dt, ai) * d_load_i64(b, b_dt, bi);
        }
        d_store_i64(out, out_dt, gid, acc);
    }
}

// --- Wavefront-Size-Agnostic WMMA (RDNA3/4 Wave32) & MFMA (CDNA2/3 Wave64) FlashAttention Helpers ---
// Uses hardware matrix-core intrinsics on GFX11/GFX12 (WMMA 16x16x16) and GFX90A/GFX940+ (MFMA 16x16x16)
// for tiled 16x16 QK^T and PV/dOV^T/dSK/dS^TQ matrix tiles, with exact scalar fallback on all other targets.

template <typename FragHalf>
__device__ inline void mcore_mma_16x16x16(const float * __restrict__ sA, uint32_t lda,
                                          const float * __restrict__ sB, uint32_t ldb,
                                          float * __restrict__ sC, uint32_t ldc,
                                          uint32_t lane) {
#if defined(__GFX11__) && defined(__HIP_DEVICE_COMPILE__)
    // RDNA3 Wave32 hardware WMMA 16x16x16 f16 -> f32 (16-element f16 operand vectors)
    typedef _Float16 f16x16_t __attribute__((ext_vector_type(16)));
    typedef float f32x8_t __attribute__((ext_vector_type(8)));
    f16x16_t va, vb;
    f32x8_t vc;
    const uint32_t row = lane & 15u;
    const uint32_t half_lane = lane >> 4;
#pragma unroll
    for (uint32_t k = 0; k < 16u; ++k) {
        va[k] = static_cast<_Float16>(sA[row * lda + k]);
        vb[k] = static_cast<_Float16>(sB[k * ldb + row]);
    }
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vc[i] = sC[(i * 2u + half_lane) * ldc + row];
    }
    vc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb, vc);
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        sC[(i * 2u + half_lane) * ldc + row] = vc[i];
    }
#elif defined(__GFX12__) && defined(__HIP_DEVICE_COMPILE__)
    // RDNA4 Wave32 hardware WMMA 16x16x16 f16 -> f32 (8-element f16 operand vectors per half-wave)
    typedef _Float16 f16x8_t __attribute__((ext_vector_type(8)));
    typedef float f32x8_t __attribute__((ext_vector_type(8)));
    f16x8_t va, vb;
    f32x8_t vc;
    const uint32_t row = lane & 15u;
    const uint32_t half_lane = lane >> 4;
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        va[k] = static_cast<_Float16>(sA[row * lda + half_lane * 8u + k]);
        vb[k] = static_cast<_Float16>(sB[(half_lane * 8u + k) * ldb + row]);
    }
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vc[i] = sC[(half_lane * 8u + i) * ldc + row];
    }
    vc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, vc);
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        sC[(half_lane * 8u + i) * ldc + row] = vc[i];
    }
#elif (defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
    // CDNA2/3 Wave64 hardware MFMA 16x16x16 f16 -> f32:
    // C/D matrix mapping: row = lane % 16, col = (lane / 16) * 4 + i.
    typedef _Float16 f16x4_t __attribute__((ext_vector_type(4)));
    typedef float f32x4_t __attribute__((ext_vector_type(4)));
    f16x4_t va, vb;
    f32x4_t vc;
    const uint32_t rc = lane & 15u;
    const uint32_t grp = lane >> 4; // 0..3
#pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        va[k] = static_cast<_Float16>(sA[rc * lda + grp * 4u + k]);
        vb[k] = static_cast<_Float16>(sB[(grp * 4u + k) * ldb + rc]);
    }
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        vc[i] = sC[rc * ldc + grp * 4u + i];
    }
    vc = __builtin_amdgcn_mfma_f32_16x16x16f16(va, vb, vc, 0, 0, 0);
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        sC[rc * ldc + grp * 4u + i] = vc[i];
    }
#else
    (void)sA; (void)lda; (void)sB; (void)ldb; (void)sC; (void)ldc; (void)lane;
#endif
    (void)sizeof(FragHalf);
}

// Matrix-core accelerated 16x16 FlashAttention forward kernel (F16/BF16 native inputs, Dh <= 256).
// Streams D in <=64-wide chunks so LDS stays <= 31 KB even at Dh = 256 (well under AMD 64 KB limit).
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_fwd_mcore_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t q_dtype, uint32_t mask_dtype,
    const void * __restrict__ Q, const void * __restrict__ K, const void * __restrict__ V,
    const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
    void * __restrict__ O, float * __restrict__ LSE,
    int32_t window_size, bool causal) {
    constexpr uint32_t Tile = 16u;
    constexpr uint32_t Dc = (Dh < 64u) ? Dh : 64u;
    __shared__ float sQ[Tile][Dc + 1];
    __shared__ float sK[Tile][Dc + 1];
    __shared__ float sV[Tile][Dc + 1];
    __shared__ float sS[Tile][Tile + 1];
    __shared__ float sO[Tile][Dh + 1];
    __shared__ float sM[Tile];
    __shared__ float sL[Tile];

    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_stride = Interleaved ? kv_hd : Dh;
    const uint32_t k_offset = (Tk >= Tq) ? (Tk - Tq) : 0u;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < Hq; h += gridDim.y) {
            const uint32_t h_kv = h / group;
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;
            const uint64_t q_base_h = Interleaved
                ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                : (uint64_t(b) * Hq + h) * Tq * Dh;
            const uint32_t bh_tq = (b * Hq + h) * Tq;

            for (uint32_t q0 = blockIdx.x * Tile; q0 < Tq; q0 += gridDim.x * Tile) {
                for (uint32_t idx = tid; idx < Tile * Dh; idx += nt) {
                    sO[idx / Dh][idx % Dh] = 0.0f;
                }
                if (tid < Tile) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }
                __syncthreads();

                for (uint32_t k0 = 0; k0 < Tk; k0 += Tile) {
                    if (causal && k0 > (q0 + Tile - 1u + k_offset)) break;
                    for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                        sS[idx / Tile][idx % Tile] = 0.0f;
                    }
                    __syncthreads();

                    // Stream D in Dc-wide chunks for S = (Q*scale) * K^T
                    for (uint32_t dc = 0; dc < Dh; dc += Dc) {
                        for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                            const uint32_t r = idx / Dc, d = idx % Dc;
                            const uint32_t qr = q0 + r, kr = k0 + r;
                            sQ[r][d] = (qr < Tq) ? (load_scalar_as_f32(Q, q_dtype, q_base_h + uint64_t(qr) * q_stride + dc + d) * scale) : 0.0f;
                            sK[r][d] = (kr < Tk) ? load_scalar_as_f32(K, q_dtype, kv_base + uint64_t(kr) * kv_stride + dc + d) : 0.0f;
                        }
                        __syncthreads();

#if (defined(__GFX11__) || defined(__GFX12__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
                        __shared__ float sKT[16][17];
                        for (uint32_t d0 = 0; d0 < Dc; d0 += 16u) {
                            for (uint32_t idx = tid; idx < 256u; idx += nt) sKT[idx >> 4][idx & 15u] = sK[idx & 15u][d0 + (idx >> 4)];
                            __syncthreads();
                            if (tid < warpSize) mcore_mma_16x16x16<uint16_t>(&sQ[0][d0], Dc + 1u, &sKT[0][0], 17u, &sS[0][0], Tile + 1u, tid);
                            __syncthreads();
                        }
#else
                        for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                            const uint32_t r = idx / Tile, c = idx % Tile;
                            float acc = sS[r][c];
                            for (uint32_t d = 0; d < Dc; ++d) acc = fmaf(sQ[r][d], sK[c][d], acc);
                            sS[r][c] = acc;
                        }
                        __syncthreads();
#endif
                    }

                    // Online softmax update per row r in [0..Tile)
                    if (tid < Tile) {
                        const uint32_t r = tid;
                        const uint32_t qr = q0 + r;
                        float row_max = -INFINITY;
                        for (uint32_t c = 0; c < Tile; ++c) {
                            const uint32_t kc = k0 + c;
                            float v = -INFINITY;
                            if (qr < Tq && kc < Tk) {
                                const uint32_t q_pos = qr + k_offset;
                                bool ok = true;
                                if (causal && kc > q_pos) ok = false;
                                if (window_size > 0) {
                                    if (int64_t(kc) + window_size <= int64_t(q_pos)) ok = false;
                                    if (!causal && int64_t(q_pos) + window_size <= int64_t(kc)) ok = false;
                                }
                                if (ok) {
                                    v = sS[r][c];
                                    if (mask != nullptr) {
                                        const uint64_t midx = uint64_t((bh_tq + qr) % mask_rows) * Tk + kc;
                                        const float mv = load_scalar_as_f32(mask, mask_dtype, midx);
                                        v = (mv == -INFINITY) ? -INFINITY : (v + mv);
                                    }
                                }
                            }
                            sS[r][c] = v;
                            if (v > row_max) row_max = v;
                        }
                        const float m_old = sM[r];
                        const float m_new = (m_old > row_max) ? m_old : row_max;
                        const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
                        float l_tile = 0.0f;
                        for (uint32_t c = 0; c < Tile; ++c) {
                            const float p = (sS[r][c] == -INFINITY) ? 0.0f : expf(sS[r][c] - m_new);
                            sS[r][c] = p;
                            l_tile += p;
                        }
                        for (uint32_t d = 0; d < Dh; ++d) sO[r][d] *= alpha;
                        sM[r] = m_new;
                        sL[r] = sL[r] * alpha + l_tile;
                    }
                    __syncthreads();

                    // Stream V in Dc-wide chunks for O += P * V
                    for (uint32_t dc = 0; dc < Dh; dc += Dc) {
                        for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                            const uint32_t r = idx / Dc, d = idx % Dc;
                            const uint32_t kr = k0 + r;
                            sV[r][d] = (kr < Tk) ? load_scalar_as_f32(V, q_dtype, kv_base + uint64_t(kr) * kv_stride + dc + d) : 0.0f;
                        }
                        __syncthreads();
#if (defined(__GFX11__) || defined(__GFX12__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
                        for (uint32_t d0 = 0; d0 < Dc; d0 += 16u) {
                            if (tid < warpSize) mcore_mma_16x16x16<uint16_t>(&sS[0][0], Tile + 1u, &sV[0][d0], Dc + 1u, &sO[0][dc + d0], Dh + 1u, tid);
                            __syncthreads();
                        }
#else
                        for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                            const uint32_t r = idx / Dc, d = idx % Dc;
                            float acc = sO[r][dc + d];
                            for (uint32_t c = 0; c < Tile; ++c) acc = fmaf(sS[r][c], sV[c][d], acc);
                            sO[r][dc + d] = acc;
                        }
                        __syncthreads();
#endif
                    }
                }

                for (uint32_t idx = tid; idx < Tile * Dh; idx += nt) {
                    const uint32_t r = idx / Dh, d = idx % Dh;
                    const uint32_t qr = q0 + r;
                    if (qr < Tq) {
                        const float inv_l = (sL[r] == 0.0f) ? 0.0f : (1.0f / sL[r]);
                        store_f32_as_scalar(O, q_dtype, q_base_h + uint64_t(qr) * q_stride + d, sO[r][d] * inv_l);
                    }
                }
                if (LSE != nullptr && tid < Tile) {
                    const uint32_t qr = q0 + tid;
                    if (qr < Tq) LSE[bh_tq + qr] = (sL[tid] == 0.0f) ? -INFINITY : (sM[tid] + logf(sL[tid]));
                }
                __syncthreads();
            }
        }
    }
}

// Matrix-core accelerated 16x16 FlashAttention backward dQ kernel (LDS <= 28 KB at Dh = 256).
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_bwd_dq_mcore_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t q_dtype, uint32_t mask_dtype,
    const void * __restrict__ Q, const void * __restrict__ K, const void * __restrict__ V,
    const void * __restrict__ O, const void * __restrict__ dO,
    const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
    const float * __restrict__ lse_in, void * __restrict__ dQ,
    float * __restrict__ lse_out, float * __restrict__ D_out) {
    constexpr uint32_t Tile = 16u;
    constexpr uint32_t Dc = (Dh < 64u) ? Dh : 64u;
    __shared__ float sA[Tile][Dc + 1];
    __shared__ float sB[Tile][Dc + 1];
    __shared__ float sS[Tile][Tile + 1];
    __shared__ float sDP[Tile][Tile + 1];
    __shared__ float sDQ[Tile][Dh + 1];
    __shared__ float sLSE[Tile];
    __shared__ float sD[Tile];

    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_stride = Interleaved ? kv_hd : Dh;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < Hq; h += gridDim.y) {
            const uint32_t h_kv = h / group;
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;
            const uint64_t q_base_h = Interleaved
                ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                : (uint64_t(b) * Hq + h) * Tq * Dh;
            const uint32_t bh_tq = (b * Hq + h) * Tq;

            for (uint32_t q0 = blockIdx.x * Tile; q0 < Tq; q0 += gridDim.x * Tile) {
                for (uint32_t idx = tid; idx < Tile * Dh; idx += nt) sDQ[idx / Dh][idx % Dh] = 0.0f;
                if (tid < Tile) {
                    const uint32_t qr = q0 + tid;
                    float dv = 0.0f;
                    if (qr < Tq) {
                        const uint64_t off = q_base_h + uint64_t(qr) * q_stride;
                        for (uint32_t d = 0; d < Dh; ++d) {
                            dv = fmaf(load_scalar_as_f32(O, q_dtype, off + d),
                                      load_scalar_as_f32(dO, q_dtype, off + d), dv);
                        }
                        if (D_out) D_out[bh_tq + qr] = dv;
                        sLSE[tid] = lse_in ? lse_in[bh_tq + qr] : -INFINITY;
                    } else {
                        sLSE[tid] = -INFINITY;
                    }
                    sD[tid] = dv;
                }
                __syncthreads();

                if (!lse_in) {
                    if (tid < Tile) {
                        const uint32_t qr = q0 + tid;
                        if (qr < Tq) {
                            const uint64_t qoff = q_base_h + uint64_t(qr) * q_stride;
                            float mx = -INFINITY;
                            for (uint32_t kc = 0; kc < Tk; ++kc) {
                                float dot = 0.0f;
                                for (uint32_t d = 0; d < Dh; ++d) {
                                    dot = fmaf(load_scalar_as_f32(Q, q_dtype, qoff + d),
                                               load_scalar_as_f32(K, q_dtype, kv_base + uint64_t(kc) * kv_stride + d), dot);
                                }
                                float v = dot * scale;
                                if (mask != nullptr) {
                                    const float mv = load_scalar_as_f32(mask, mask_dtype, uint64_t((bh_tq + qr) % mask_rows) * Tk + kc);
                                    v = (mv == -INFINITY) ? -INFINITY : (v + mv);
                                }
                                if (v > mx) mx = v;
                            }
                            float se = 0.0f;
                            for (uint32_t kc = 0; kc < Tk; ++kc) {
                                float dot = 0.0f;
                                for (uint32_t d = 0; d < Dh; ++d) {
                                    dot = fmaf(load_scalar_as_f32(Q, q_dtype, qoff + d),
                                               load_scalar_as_f32(K, q_dtype, kv_base + uint64_t(kc) * kv_stride + d), dot);
                                }
                                float v = dot * scale;
                                if (mask != nullptr) {
                                    const float mv = load_scalar_as_f32(mask, mask_dtype, uint64_t((bh_tq + qr) % mask_rows) * Tk + kc);
                                    v = (mv == -INFINITY) ? -INFINITY : (v + mv);
                                }
                                if (v != -INFINITY) se += expf(v - mx);
                            }
                            const float lv = (se == 0.0f) ? -INFINITY : (mx + logf(se));
                            sLSE[tid] = lv;
                            if (lse_out) lse_out[bh_tq + qr] = lv;
                        }
                    }
                    __syncthreads();
                }

                for (uint32_t k0 = 0; k0 < Tk; k0 += Tile) {
                    for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                        sS[idx / Tile][idx % Tile] = 0.0f;
                        sDP[idx / Tile][idx % Tile] = 0.0f;
                    }
                    __syncthreads();

                    for (uint32_t dc = 0; dc < Dh; dc += Dc) {
                        for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                            const uint32_t r = idx / Dc, d = idx % Dc;
                            const uint32_t qr = q0 + r, kr = k0 + r;
                            sA[r][d] = (qr < Tq) ? load_scalar_as_f32(Q, q_dtype, q_base_h + uint64_t(qr) * q_stride + dc + d) : 0.0f;
                            sB[r][d] = (kr < Tk) ? load_scalar_as_f32(K, q_dtype, kv_base + uint64_t(kr) * kv_stride + dc + d) : 0.0f;
                        }
                        __syncthreads();
#if (defined(__GFX11__) || defined(__GFX12__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
                        __shared__ float sTmpT[16][17];
                        for (uint32_t d0 = 0; d0 < Dc; d0 += 16u) {
                            for (uint32_t idx = tid; idx < 256u; idx += nt) sTmpT[idx >> 4][idx & 15u] = sB[idx & 15u][d0 + (idx >> 4)];
                            __syncthreads();
                            if (tid < warpSize) mcore_mma_16x16x16<uint16_t>(&sA[0][d0], Dc + 1u, &sTmpT[0][0], 17u, &sS[0][0], Tile + 1u, tid);
                            __syncthreads();
                        }
#else
                        for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                            const uint32_t r = idx / Tile, c = idx % Tile;
                            float acc = sS[r][c];
                            for (uint32_t d = 0; d < Dc; ++d) acc = fmaf(sA[r][d], sB[c][d], acc);
                            sS[r][c] = acc;
                        }
                        __syncthreads();
#endif
                        for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                            const uint32_t r = idx / Dc, d = idx % Dc;
                            const uint32_t qr = q0 + r, kr = k0 + r;
                            sA[r][d] = (qr < Tq) ? load_scalar_as_f32(dO, q_dtype, q_base_h + uint64_t(qr) * q_stride + dc + d) : 0.0f;
                            sB[r][d] = (kr < Tk) ? load_scalar_as_f32(V, q_dtype, kv_base + uint64_t(kr) * kv_stride + dc + d) : 0.0f;
                        }
                        __syncthreads();
#if (defined(__GFX11__) || defined(__GFX12__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
                        for (uint32_t d0 = 0; d0 < Dc; d0 += 16u) {
                            for (uint32_t idx = tid; idx < 256u; idx += nt) sTmpT[idx >> 4][idx & 15u] = sB[idx & 15u][d0 + (idx >> 4)];
                            __syncthreads();
                            if (tid < warpSize) mcore_mma_16x16x16<uint16_t>(&sA[0][d0], Dc + 1u, &sTmpT[0][0], 17u, &sDP[0][0], Tile + 1u, tid);
                            __syncthreads();
                        }
#else
                        for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                            const uint32_t r = idx / Tile, c = idx % Tile;
                            float acc = sDP[r][c];
                            for (uint32_t d = 0; d < Dc; ++d) acc = fmaf(sA[r][d], sB[c][d], acc);
                            sDP[r][c] = acc;
                        }
                        __syncthreads();
#endif
                    }

                    for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                        const uint32_t r = idx / Tile, c = idx % Tile;
                        const uint32_t qr = q0 + r, kc = k0 + c;
                        float ds = 0.0f;
                        if (qr < Tq && kc < Tk && sLSE[r] != -INFINITY) {
                            float sc = sS[r][c] * scale;
                            if (mask != nullptr) {
                                const float mv = load_scalar_as_f32(mask, mask_dtype, uint64_t((bh_tq + qr) % mask_rows) * Tk + kc);
                                sc = (mv == -INFINITY) ? -INFINITY : (sc + mv);
                            }
                            if (sc != -INFINITY) {
                                const float p = expf(sc - sLSE[r]);
                                ds = p * (sDP[r][c] - sD[r]) * scale;
                            }
                        }
                        sS[r][c] = ds;
                    }
                    __syncthreads();

                    for (uint32_t dc = 0; dc < Dh; dc += Dc) {
                        for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                            const uint32_t r = idx / Dc, d = idx % Dc;
                            const uint32_t kr = k0 + r;
                            sB[r][d] = (kr < Tk) ? load_scalar_as_f32(K, q_dtype, kv_base + uint64_t(kr) * kv_stride + dc + d) : 0.0f;
                        }
                        __syncthreads();
#if (defined(__GFX11__) || defined(__GFX12__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
                        for (uint32_t d0 = 0; d0 < Dc; d0 += 16u) {
                            if (tid < warpSize) mcore_mma_16x16x16<uint16_t>(&sS[0][0], Tile + 1u, &sB[0][d0], Dc + 1u, &sDQ[0][dc + d0], Dh + 1u, tid);
                            __syncthreads();
                        }
#else
                        for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                            const uint32_t r = idx / Dc, d = idx % Dc;
                            float acc = sDQ[r][dc + d];
                            for (uint32_t c = 0; c < Tile; ++c) acc = fmaf(sS[r][c], sB[c][d], acc);
                            sDQ[r][dc + d] = acc;
                        }
                        __syncthreads();
#endif
                    }
                }

                for (uint32_t idx = tid; idx < Tile * Dh; idx += nt) {
                    const uint32_t r = idx / Dh, d = idx % Dh;
                    const uint32_t qr = q0 + r;
                    if (qr < Tq) store_f32_as_scalar(dQ, q_dtype, q_base_h + uint64_t(qr) * q_stride + d, sDQ[r][d]);
                }
                __syncthreads();
            }
        }
    }
}

// Matrix-core accelerated 16x16 FlashAttention backward dK/dV kernel (LDS <= 44.5 KB at Dh = 256).
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_bwd_dkv_mcore_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t q_dtype, uint32_t mask_dtype,
    const void * __restrict__ Q, const void * __restrict__ K, const void * __restrict__ V,
    const void * __restrict__ dO, const float * __restrict__ LSE, const float * __restrict__ D_buf,
    const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
    void * __restrict__ dK, void * __restrict__ dV) {
    constexpr uint32_t Tile = 16u;
    constexpr uint32_t Dc = (Dh < 64u) ? Dh : 64u;
    __shared__ float sA[Tile][Dc + 1];
    __shared__ float sB[Tile][Dc + 1];
    __shared__ float sPT[Tile][Tile + 1];
    __shared__ float sDST[Tile][Tile + 1];
    __shared__ float sDK[Tile][Dh + 1];
    __shared__ float sDV[Tile][Dh + 1];
    __shared__ float sLSE[Tile];
    __shared__ float sD[Tile];

    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_stride = Interleaved ? kv_hd : Dh;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h_kv = blockIdx.y; h_kv < Hkv; h_kv += gridDim.y) {
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;

            for (uint32_t k0 = blockIdx.x * Tile; k0 < Tk; k0 += gridDim.x * Tile) {
                for (uint32_t idx = tid; idx < Tile * Dh; idx += nt) {
                    sDK[idx / Dh][idx % Dh] = 0.0f;
                    sDV[idx / Dh][idx % Dh] = 0.0f;
                }
                __syncthreads();

                for (uint32_t g = 0; g < group; ++g) {
                    const uint32_t h = h_kv * group + g;
                    const uint64_t q_base_h = Interleaved
                        ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                        : (uint64_t(b) * Hq + h) * Tq * Dh;
                    const uint32_t bh_tq = (b * Hq + h) * Tq;

                    for (uint32_t q0 = 0; q0 < Tq; q0 += Tile) {
                        if (tid < Tile) {
                            const uint32_t qr = q0 + tid;
                            sLSE[tid] = (qr < Tq) ? LSE[bh_tq + qr] : -INFINITY;
                            sD[tid] = (qr < Tq) ? D_buf[bh_tq + qr] : 0.0f;
                        }
                        for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                            sPT[idx / Tile][idx % Tile] = 0.0f;
                            sDST[idx / Tile][idx % Tile] = 0.0f;
                        }
                        __syncthreads();

                        for (uint32_t dc = 0; dc < Dh; dc += Dc) {
                            for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                                const uint32_t r = idx / Dc, d = idx % Dc;
                                const uint32_t kr = k0 + r, qr = q0 + r;
                                sA[r][d] = (kr < Tk) ? load_scalar_as_f32(K, q_dtype, kv_base + uint64_t(kr) * kv_stride + dc + d) : 0.0f;
                                sB[r][d] = (qr < Tq) ? load_scalar_as_f32(Q, q_dtype, q_base_h + uint64_t(qr) * q_stride + dc + d) : 0.0f;
                            }
                            __syncthreads();
#if (defined(__GFX11__) || defined(__GFX12__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
                            __shared__ float sTmpT[16][17];
                            for (uint32_t d0 = 0; d0 < Dc; d0 += 16u) {
                                for (uint32_t idx = tid; idx < 256u; idx += nt) sTmpT[idx >> 4][idx & 15u] = sB[idx & 15u][d0 + (idx >> 4)];
                                __syncthreads();
                                if (tid < warpSize) mcore_mma_16x16x16<uint16_t>(&sA[0][d0], Dc + 1u, &sTmpT[0][0], 17u, &sPT[0][0], Tile + 1u, tid);
                                __syncthreads();
                            }
#else
                            for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                                const uint32_t r = idx / Tile, c = idx % Tile;
                                float acc = sPT[r][c];
                                for (uint32_t d = 0; d < Dc; ++d) acc = fmaf(sA[r][d], sB[c][d], acc);
                                sPT[r][c] = acc;
                            }
                            __syncthreads();
#endif
                            for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                                const uint32_t r = idx / Dc, d = idx % Dc;
                                const uint32_t kr = k0 + r, qr = q0 + r;
                                sA[r][d] = (kr < Tk) ? load_scalar_as_f32(V, q_dtype, kv_base + uint64_t(kr) * kv_stride + dc + d) : 0.0f;
                                sB[r][d] = (qr < Tq) ? load_scalar_as_f32(dO, q_dtype, q_base_h + uint64_t(qr) * q_stride + dc + d) : 0.0f;
                            }
                            __syncthreads();
#if (defined(__GFX11__) || defined(__GFX12__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
                            for (uint32_t d0 = 0; d0 < Dc; d0 += 16u) {
                                for (uint32_t idx = tid; idx < 256u; idx += nt) sTmpT[idx >> 4][idx & 15u] = sB[idx & 15u][d0 + (idx >> 4)];
                                __syncthreads();
                                if (tid < warpSize) mcore_mma_16x16x16<uint16_t>(&sA[0][d0], Dc + 1u, &sTmpT[0][0], 17u, &sDST[0][0], Tile + 1u, tid);
                                __syncthreads();
                            }
#else
                            for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                                const uint32_t r = idx / Tile, c = idx % Tile;
                                float acc = sDST[r][c];
                                for (uint32_t d = 0; d < Dc; ++d) acc = fmaf(sA[r][d], sB[c][d], acc);
                                sDST[r][c] = acc;
                            }
                            __syncthreads();
#endif
                        }

                        for (uint32_t idx = tid; idx < Tile * Tile; idx += nt) {
                            const uint32_t kr_l = idx / Tile, qr_l = idx % Tile;
                            const uint32_t kr = k0 + kr_l, qr = q0 + qr_l;
                            float p = 0.0f, ds = 0.0f;
                            if (kr < Tk && qr < Tq && sLSE[qr_l] != -INFINITY) {
                                float sc = sPT[kr_l][qr_l] * scale;
                                if (mask != nullptr) {
                                    const float mv = load_scalar_as_f32(mask, mask_dtype, uint64_t((bh_tq + qr) % mask_rows) * Tk + kr);
                                    sc = (mv == -INFINITY) ? -INFINITY : (sc + mv);
                                }
                                if (sc != -INFINITY) {
                                    p = expf(sc - sLSE[qr_l]);
                                    ds = p * (sDST[kr_l][qr_l] - sD[qr_l]) * scale;
                                }
                            }
                            sPT[kr_l][qr_l] = p;
                            sDST[kr_l][qr_l] = ds;
                        }
                        __syncthreads();

                        for (uint32_t dc = 0; dc < Dh; dc += Dc) {
                            for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                                const uint32_t r = idx / Dc, d = idx % Dc;
                                const uint32_t qr = q0 + r;
                                sA[r][d] = (qr < Tq) ? load_scalar_as_f32(dO, q_dtype, q_base_h + uint64_t(qr) * q_stride + dc + d) : 0.0f;
                                sB[r][d] = (qr < Tq) ? load_scalar_as_f32(Q, q_dtype, q_base_h + uint64_t(qr) * q_stride + dc + d) : 0.0f;
                            }
                            __syncthreads();
#if (defined(__GFX11__) || defined(__GFX12__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__)) && defined(__HIP_DEVICE_COMPILE__)
                            for (uint32_t d0 = 0; d0 < Dc; d0 += 16u) {
                                if (tid < warpSize) {
                                    mcore_mma_16x16x16<uint16_t>(&sPT[0][0], Tile + 1u, &sA[0][d0], Dc + 1u, &sDV[0][dc + d0], Dh + 1u, tid);
                                    mcore_mma_16x16x16<uint16_t>(&sDST[0][0], Tile + 1u, &sB[0][d0], Dc + 1u, &sDK[0][dc + d0], Dh + 1u, tid);
                                }
                                __syncthreads();
                            }
#else
                            for (uint32_t idx = tid; idx < Tile * Dc; idx += nt) {
                                const uint32_t r = idx / Dc, d = idx % Dc;
                                float av = sDV[r][dc + d], ak = sDK[r][dc + d];
                                for (uint32_t c = 0; c < Tile; ++c) {
                                    av = fmaf(sPT[r][c], sA[c][d], av);
                                    ak = fmaf(sDST[r][c], sB[c][d], ak);
                                }
                                sDV[r][dc + d] = av;
                                sDK[r][dc + d] = ak;
                            }
                            __syncthreads();
#endif
                        }
                    }
                }

                for (uint32_t idx = tid; idx < Tile * Dh; idx += nt) {
                    const uint32_t r = idx / Dh, d = idx % Dh;
                    const uint32_t kr = k0 + r;
                    if (kr < Tk) {
                        const uint64_t off = kv_base + uint64_t(kr) * kv_stride + d;
                        store_f32_as_scalar(dK, q_dtype, off, sDK[r][d]);
                        store_f32_as_scalar(dV, q_dtype, off, sDV[r][d]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- Whole-graph 2-layer ReLU MLP + MSE + Adam/AdamW ROCm training kernel ---

constexpr uint32_t kMlp2SmemFloats = 10240u;

struct Mlp2TrainParams {
    uint32_t B, In, Hid, Out;
    const float *x, *target;
    const float *W1, *b1, *W2, *b2;
    const float *mW1, *vW1, *mb1, *vb1, *mW2, *vW2, *mb2, *vb2;
    float *W1_out, *b1_out, *W2_out, *b2_out;
    float *mW1_out, *vW1_out, *mb1_out, *vb1_out, *mW2_out, *vW2_out, *mb2_out, *vb2_out;
    const float *p1, *b1c, *one, *p2, *b2c;
    float *p1_out, *c1_out, *p2_out, *c2_out;
    const float *a1, *a2, *eps, *lr, *wd;
    const float *seed, *inv_n;
    float *loss_out;
    uint32_t check_flags;
};

__device__ inline int mlp2_adam_elem(
    float g, float m, float v, float w,
    float *m_out, float *v_out, float *w_out,
    float a1, float a2, float b1, float b2, float inv_c1, float inv_c2,
    float eps, float lr, float wd, bool has_wd, uint32_t flags) {
    const float mn = m * b1 + g * a1;
    const float vn = v * b2 + (g * g) * a2;
    const float dir = (mn * inv_c1) / (sqrtf(vn * inv_c2) + eps);
    const float delta = has_wd ? (dir + w * wd) : dir;
    const float wn = w - delta * lr;
    *m_out = mn;
    *v_out = vn;
    *w_out = wn;
    return (((flags & 1u) && !isfinite(mn)) || ((flags & 2u) && !isfinite(vn)) ||
            ((flags & 4u) && !isfinite(wn))) ? 1 : 0;
}

__global__ void mlp2_train_small_kernel(Mlp2TrainParams p, int *invalid, HostValidation *val_out) {
    __shared__ float smem[kMlp2SmemFloats];
    __shared__ double sLoss[256];
    __shared__ int sBad[256];

    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    const uint32_t B = p.B, In = p.In, Hid = p.Hid, Out = p.Out;
    const uint32_t in_s = In + 1u, hid_s = Hid + 1u, out_s = Out + 1u;
    const uint32_t ih = In * Hid, ho = Hid * Out;
    float *sX = smem;
    float *sH1 = sX + B * in_s;
    float *sW2 = sH1 + B * hid_s;
    float *sDY = sW2 + Hid * out_s;

    for (uint32_t idx = tid; idx < B * In; idx += nt) {
        const uint32_t r = idx / In, k = idx - r * In;
        sX[r * in_s + k] = p.x[idx];
    }
    for (uint32_t idx = tid; idx < ho; idx += nt) {
        const uint32_t h = idx / Out, o = idx - h * Out;
        sW2[h * out_s + o] = p.W2[idx];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < B * Hid; idx += nt) {
        const uint32_t r = idx / Hid, h = idx - r * Hid;
        float acc = p.b1[h];
        for (uint32_t k = 0; k < In; ++k) acc = fmaf(sX[r * in_s + k], p.W1[k * Hid + h], acc);
        sH1[r * hid_s + h] = acc < 0.0f ? 0.0f : acc;
    }
    __syncthreads();

    const uint32_t bo = B * Out;
    const float dscale = 2.0f * (*p.seed) * (*p.inv_n);
    double loss_acc = 0.0;
    for (uint32_t idx = tid; idx < bo; idx += nt) {
        const uint32_t r = idx / Out, o = idx - r * Out;
        float acc = p.b2[o];
        for (uint32_t h = 0; h < Hid; ++h) acc = fmaf(sH1[r * hid_s + h], sW2[h * out_s + o], acc);
        const float res = acc - p.target[idx];
        sDY[r * out_s + o] = res * dscale;
        loss_acc += double(res) * double(res);
    }
    sLoss[tid] = loss_acc;
    __syncthreads();
    for (uint32_t s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) sLoss[tid] += sLoss[tid + s];
        __syncthreads();
    }
    const float loss_val = static_cast<float>(sLoss[0] / double(bo));
    if (tid == 0) *p.loss_out = loss_val;

    const float b1c = *p.b1c, b2c = *p.b2c;
    const float a1 = *p.a1, a2 = *p.a2, one = *p.one;
    const float n1 = (*p.p1) * b1c, c1 = one - n1;
    const float n2 = (*p.p2) * b2c, c2 = one - n2;
    const float inv_c1 = 1.0f / c1, inv_c2 = 1.0f / c2;
    const float eps = *p.eps, lr = *p.lr;
    const float wd = p.wd ? *p.wd : 0.0f;
    const bool has_wd = p.wd != nullptr;

    int local_bad = 0;
    if (tid == 0) {
        *p.p1_out = n1; *p.c1_out = c1; *p.p2_out = n2; *p.c2_out = c2;
        if (((p.check_flags & 1u) && !isfinite(n1)) || ((p.check_flags & 2u) && !isfinite(n2))) local_bad = 1;
    }
    for (uint32_t idx = tid; idx < ho; idx += nt) {
        const uint32_t h = idx / Out, o = idx - h * Out;
        float g = 0.0f;
        for (uint32_t r = 0; r < B; ++r) g = fmaf(sH1[r * hid_s + h], sDY[r * out_s + o], g);
        local_bad |= mlp2_adam_elem(g, p.mW2[idx], p.vW2[idx], sW2[h * out_s + o],
            &p.mW2_out[idx], &p.vW2_out[idx], &p.W2_out[idx],
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 8) & 7u);
    }
    for (uint32_t o = tid; o < Out; o += nt) {
        double gs = 0.0;
        for (uint32_t r = 0; r < B; ++r) gs += double(sDY[r * out_s + o]);
        local_bad |= mlp2_adam_elem(static_cast<float>(gs), p.mb2[o], p.vb2[o], p.b2[o],
            &p.mb2_out[o], &p.vb2_out[o], &p.b2_out[o],
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 11) & 7u);
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < B * Hid; idx += nt) {
        const uint32_t r = idx / Hid, h = idx - r * Hid;
        if (sH1[r * hid_s + h] > 0.0f) {
            float g = 0.0f;
            for (uint32_t o = 0; o < Out; ++o) g = fmaf(sDY[r * out_s + o], sW2[h * out_s + o], g);
            sH1[r * hid_s + h] = g;
        } else {
            sH1[r * hid_s + h] = 0.0f;
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < ih; idx += nt) {
        const uint32_t k = idx / Hid, h = idx - k * Hid;
        float g = 0.0f;
        for (uint32_t r = 0; r < B; ++r) g = fmaf(sX[r * in_s + k], sH1[r * hid_s + h], g);
        local_bad |= mlp2_adam_elem(g, p.mW1[idx], p.vW1[idx], p.W1[idx],
            &p.mW1_out[idx], &p.vW1_out[idx], &p.W1_out[idx],
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 2) & 7u);
    }
    for (uint32_t h = tid; h < Hid; h += nt) {
        double gs = 0.0;
        for (uint32_t r = 0; r < B; ++r) gs += double(sH1[r * hid_s + h]);
        local_bad |= mlp2_adam_elem(static_cast<float>(gs), p.mb1[h], p.vb1[h], p.b1[h],
            &p.mb1_out[h], &p.vb1_out[h], &p.b1_out[h],
            a1, a2, b1c, b2c, inv_c1, inv_c2, eps, lr, wd, has_wd, (p.check_flags >> 5) & 7u);
    }
    sBad[tid] = local_bad;
    __syncthreads();
    for (uint32_t s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) sBad[tid] |= sBad[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const int failed = sBad[0] != 0 ? 1 : 0;
        if (invalid) *invalid = failed;
        if (val_out) {
            val_out->failed = failed;
            val_out->loss = loss_val;
        }
    }
}

// --- Packed Variable-Length FlashAttention (`HE_OP_FLASH_ATTN_VARLEN`) ---

struct FlashVarlenParams {
    uint32_t num_seqs;
    uint32_t max_seqlen_q;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t Dh;
    uint32_t total_q;
    uint32_t total_k;
    uint32_t window_size;
    uint32_t causal;
    float scale;
    uint32_t q_dtype;
    uint32_t kv_dtype;
    uint32_t cu_dtype;
    uint32_t out_dtype;
    float dropout_p;
    uint64_t dropout_seed;
};

__global__ void flash_attn_varlen_kernel(
    FlashVarlenParams p,
    const void * __restrict__ Q,
    const void * __restrict__ KV,
    const void * __restrict__ cu_seqlens,
    void * __restrict__ O) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= uint64_t(p.total_q) * p.Hq) return;
    const uint32_t tq_g = static_cast<uint32_t>(row / p.Hq);
    const uint32_t h = static_cast<uint32_t>(row % p.Hq);
    const uint32_t h_kv = h / (p.Hq / p.Hkv);

    uint32_t q_lo = 0, q_hi = 0, k_lo = 0, k_hi = 0, seq_id = 0;
    bool found = false;
    for (uint32_t s = 0; s < p.num_seqs; ++s) {
        const int64_t ql = d_load_i64(cu_seqlens, p.cu_dtype, s);
        const int64_t qh = d_load_i64(cu_seqlens, p.cu_dtype, s + 1u);
        if (int64_t(tq_g) >= ql && int64_t(tq_g) < qh) {
            seq_id = s;
            q_lo = static_cast<uint32_t>(ql);
            q_hi = static_cast<uint32_t>(qh);
            k_lo = static_cast<uint32_t>(d_load_i64(cu_seqlens, p.cu_dtype, (p.num_seqs + 1u) + s));
            k_hi = static_cast<uint32_t>(d_load_i64(cu_seqlens, p.cu_dtype, (p.num_seqs + 1u) + s + 1u));
            found = true;
            break;
        }
    }
    const uint64_t q_off = row * p.Dh;
    if (!found || k_hi <= k_lo) {
        for (uint32_t d = 0; d < p.Dh; ++d) store_f32_as_scalar(O, p.out_dtype, q_off + d, 0.0f);
        return;
    }
    const uint32_t seq_q = q_hi - q_lo;
    const uint32_t seq_k = k_hi - k_lo;
    const uint32_t local_q = tq_g - q_lo;
    const uint32_t q_pos = local_q + (seq_k >= seq_q ? (seq_k - seq_q) : 0u);
    const uint64_t kv_plane = uint64_t(p.total_k) * p.Hkv * p.Dh;
    const float drop_scale = (p.dropout_p > 0.0f && p.dropout_p < 1.0f) ? (1.0f / (1.0f - p.dropout_p)) : 1.0f;
    const uint64_t subseq = uint64_t(seq_id) * p.Hq + h;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[256];
    for (uint32_t d = 0; d < p.Dh; ++d) acc[d] = 0.0f;

    for (uint32_t lk = 0; lk < seq_k; ++lk) {
        if (p.causal && lk > q_pos) break;
        if (p.window_size > 0u) {
            if (lk + p.window_size <= q_pos) continue;
            if (!p.causal && q_pos + p.window_size <= lk) continue;
        }
        const uint64_t tk_g = k_lo + lk;
        const uint64_t k_off = (tk_g * p.Hkv + h_kv) * p.Dh;
        const uint64_t v_off = kv_plane + k_off;
        float dot = 0.0f;
        for (uint32_t d = 0; d < p.Dh; ++d) {
            dot = fmaf(load_scalar_as_f32(Q, p.q_dtype, q_off + d),
                       load_scalar_as_f32(KV, p.kv_dtype, k_off + d), dot);
        }
        const float sc = dot * p.scale;
        const float m_new = (m_i > sc) ? m_i : sc;
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float pr = expf(sc - m_new);
        l_i = l_i * alpha + pr;
        float w = pr;
        if (p.dropout_p > 0.0f) {
            const float u = philox_uniform(p.dropout_seed, subseq, uint64_t(local_q) * seq_k + lk);
            w = (u < p.dropout_p) ? 0.0f : (pr * drop_scale);
        }
        for (uint32_t d = 0; d < p.Dh; ++d) {
            acc[d] = fmaf(w, load_scalar_as_f32(KV, p.kv_dtype, v_off + d), acc[d] * alpha);
        }
        m_i = m_new;
    }
    const float inv_l = (l_i == 0.0f) ? 0.0f : (1.0f / l_i);
    for (uint32_t d = 0; d < p.Dh; ++d) {
        store_f32_as_scalar(O, p.out_dtype, q_off + d, acc[d] * inv_l);
    }
}

// --- Additional Fused Kernels (`cross_entropy_rows`, `bias_permute_0213`, `mse_fwd_bwd`) ---

__global__ void cross_entropy_rows_kernel(
    uint64_t rows, uint64_t cols,
    const float * __restrict__ logits, const float * __restrict__ targets,
    float * __restrict__ log_probs_out, float * __restrict__ row_loss_out,
    bool write_log_probs) {
    const uint64_t r = blockIdx.x;
    if (r >= rows) return;
    const float *lr = logits + r * cols;
    const float *tr = targets + r * cols;
    __shared__ float sdata[256];
    const unsigned tid = threadIdx.x;

    float mx = -INFINITY;
    for (uint64_t c = tid; c < cols; c += blockDim.x) {
        const float v = lr[c];
        if (isnan(v) || isnan(mx)) mx = NAN;
        else if (v > mx) mx = v;
    }
    sdata[tid] = mx;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            const float o = sdata[tid + s];
            if (isnan(o) || isnan(sdata[tid])) sdata[tid] = NAN;
            else if (o > sdata[tid]) sdata[tid] = o;
        }
        __syncthreads();
    }
    mx = sdata[0];

    float se = 0.0f;
    for (uint64_t c = tid; c < cols; c += blockDim.x) se += expf(lr[c] - mx);
    sdata[tid] = se;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    const float lse = mx + logf(sdata[0]);

    float loss = 0.0f;
    for (uint64_t c = tid; c < cols; c += blockDim.x) {
        const float lp = lr[c] - lse;
        if (write_log_probs) log_probs_out[r * cols + c] = lp;
        loss -= lp * tr[c];
    }
    sdata[tid] = loss;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) row_loss_out[r] = sdata[0];
}

__global__ void bias_permute_0213_kernel(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
    const float * __restrict__ x, const float * __restrict__ bias,
    float * __restrict__ out) {
    const uint64_t total = d0 * d1 * d2 * d3;
    const uint64_t c_dim = d1 * d3;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t tmp = i;
        const uint64_t i3 = tmp % d3; tmp /= d3;
        const uint64_t i2 = tmp % d2; tmp /= d2;
        const uint64_t i1 = tmp % d1;
        const uint64_t i0 = tmp / d1;
        const uint64_t src_col = i1 * d3 + i3;
        const uint64_t src_idx = (i0 * d2 + i2) * c_dim + src_col;
        out[i] = x[src_idx] + bias[src_col];
    }
}

__global__ void mse_fwd_bwd_kernel(
    uint64_t count, const float * __restrict__ pred, const float * __restrict__ target,
    float * __restrict__ loss_out, float * __restrict__ grad_out, bool write_grad) {
    __shared__ float sdata[256];
    const unsigned tid = threadIdx.x;
    const float inv_n = 1.0f / static_cast<float>(count);
    const float two_inv_n = 2.0f * inv_n;
    float sum = 0.0f;
    for (uint64_t i = tid; i < count; i += blockDim.x) {
        const float diff = pred[i] - target[i];
        sum = fmaf(diff, diff, sum);
        if (write_grad) grad_out[i] = diff * two_inv_n;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) loss_out[0] = sdata[0] * inv_n;
}

} // namespace rocm_dev
} // namespace heme
