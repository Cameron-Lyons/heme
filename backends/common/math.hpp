// Shared host/device strided indexing, sliding-window arithmetic, bit/dtype helpers, and scalar math ops.
#pragma once

#include "../../cuda/api.h"
#include <math.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#define HE_INLINE __host__ __device__ inline
#else
#define HE_INLINE inline
#endif

namespace heme {

// --- Op classification helpers ---

HE_INLINE bool is_basic_unary_op(uint64_t op) {
    return op >= HE_NEG && op <= HE_POSITIVE;
}

HE_INLINE bool is_ext_unary_op(uint64_t op) {
    return op >= HE_ABS && op <= HE_GELU;
}

HE_INLINE bool is_unary_op(uint64_t op) {
    return is_basic_unary_op(op) || is_ext_unary_op(op);
}

HE_INLINE bool is_basic_binary_op(uint64_t op) {
    return op >= HE_ADD && op <= HE_DIV;
}

HE_INLINE bool is_ext_binary_op(uint64_t op) {
    return op >= HE_POW && op <= HE_GE;
}

HE_INLINE bool is_binary_op(uint64_t op) {
    return is_basic_binary_op(op) || is_ext_binary_op(op);
}

HE_INLINE bool is_reduce_op(uint64_t op) {
    return op == HE_SUM || op == HE_MEAN || (op >= HE_REDUCE_MAX && op <= HE_ARGMIN);
}

HE_INLINE bool has_b_operand(uint64_t op) {
    return op == HE_MATMUL || is_binary_op(op) ||
           op == HE_SELECT || op == HE_CONCAT || op == HE_RAND_UNIFORM ||
           op == HE_GATHER_AXIS || op == HE_SCATTER_ADD ||
           op == HE_INDEX_SELECT || op == HE_INDEX_ADD;
}

HE_INLINE bool has_c_operand(uint64_t op) {
    return op == HE_SELECT || op == HE_SCATTER_ADD || op == HE_INDEX_ADD;
}

// --- Bit conversion and mixed-precision rounding helpers ---

HE_INLINE uint32_t float_to_bits(float v) {
#ifdef __CUDA_ARCH__
    return static_cast<uint32_t>(__float_as_uint(v));
#else
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
#endif
}

HE_INLINE float bits_to_float(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
#endif
}

// Round-to-nearest-even FP32 -> BF16 (pure integer ops; compiles on sm_75..sm_120 and host).
HE_INLINE uint16_t f32_to_bf16_rne(float x) {
    const uint32_t bits = float_to_bits(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

HE_INLINE float bf16_to_f32(uint16_t h) {
    return bits_to_float(static_cast<uint32_t>(h) << 16);
}

// Round-to-nearest-even FP32 -> FP16 (hardware cvt on CUDA device, IEEE-754 RNE on host).
HE_INLINE uint16_t f32_to_f16_rne(float x) {
#ifdef __CUDA_ARCH__
    return __half_as_ushort(__float2half_rn(x));
#else
    const uint32_t bits = float_to_bits(x);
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
    const uint32_t exp = ((abs_bits >> 23) - 127u + 15u);
    const uint32_t mant = abs_bits & 0x007fffffu;
    const uint32_t rounded = mant + 0x00000fffu + ((mant >> 13) & 1u);
    const uint32_t h_exp = exp + (rounded >> 23);
    if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (h_exp << 10) | ((rounded >> 13) & 0x03ffu));
#endif
}

HE_INLINE float f16_to_f32(uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return bits_to_float(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        return bits_to_float(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) return bits_to_float(sign | 0x7f800000u);
        return bits_to_float(sign | 0x7fc00000u | (mant << 13));
    }
    return bits_to_float(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

// Round FP32 to TF32 precision (10-bit mantissa, 8-bit exponent, RNE) for host reference simulation.
HE_INLINE float f32_round_tf32(float x) {
    const uint32_t bits = float_to_bits(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) return x;
    const uint32_t bias = 0x00000fffu + ((bits >> 13) & 1u);
    return bits_to_float((bits + bias) & ~0x00001fffu);
}

// --- Bounds-checked integer index decoding (f32 exact integer in [0, limit)) ---

HE_INLINE bool decode_index(float v, uint64_t limit, uint64_t &out_idx) {
    if (!(v >= 0.0f) || v > 16777216.0f) return false;
    const uint64_t idx = static_cast<uint64_t>(v);
    if (static_cast<float>(idx) != v || idx >= limit) return false;
    out_idx = idx;
    return true;
}

// --- Deterministic SplitMix64 counter-based uniform RNG (bit-exact with CPU) ---

HE_INLINE uint64_t rand_uniform_base(float seed, float counter) {
    const uint64_t s = static_cast<uint64_t>(float_to_bits(seed));
    const uint64_t c = static_cast<uint64_t>(float_to_bits(counter));
    return 0x9e3779b97f4a7c15ULL +
           s * 0xbf58476d1ce4e5b9ULL +
           c * 0x94d049bb133111ebULL;
}

HE_INLINE float rand_uniform_value(uint64_t base, uint64_t i) {
    uint64_t z = i + base;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<float>(static_cast<uint32_t>(z >> 40)) * 5.9604644775390625e-8f;
}

// --- Deterministic Top-K strict weak ordering (bit-exact with CPU) ---

HE_INLINE bool topk_better(float va, uint64_t ia, float vb, uint64_t ib, bool largest) {
    const bool a_nan = (va != va);
    const bool b_nan = (vb != vb);
    if (a_nan && b_nan) return ia < ib;
    if (a_nan) return false;
    if (b_nan) return true;
    if (va == vb) return ia < ib;
    return largest ? (va > vb) : (va < vb);
}

// --- Strided index arithmetic ---

HE_INLINE uint64_t offset(const HemeSpec &s, uint64_t i, const uint64_t *stride) {
    if (s.rank == 0) return i;
    uint64_t pos = 0;
    for (uint64_t d = s.rank; d > 1; --d) {
        const uint64_t width = s.dims[d - 1];
        pos += (i % width) * stride[d - 1];
        i /= width;
    }
    return pos + i * stride[0];
}

HE_INLINE uint64_t offset32(const HemeSpec &s, uint32_t i, const uint64_t *stride) {
    if (s.rank == 0) return i;
    uint64_t pos = 0;
    for (uint64_t d = s.rank; d > 1; --d) {
        const uint32_t width = static_cast<uint32_t>(s.dims[d - 1]);
        const uint32_t q = i / width;
        const uint32_t r = i - q * width;
        pos += static_cast<uint64_t>(r) * stride[d - 1];
        i = q;
    }
    return pos + static_cast<uint64_t>(i) * stride[0];
}

HE_INLINE void offsets(const HemeSpec &s, uint64_t i, uint64_t &la, uint64_t &lb) {
    if (s.rank == 0) {
        la = lb = i;
        return;
    }
    uint64_t pa = 0, pb = 0;
    if (s.count <= UINT32_MAX) {
        uint32_t idx = static_cast<uint32_t>(i);
        for (uint64_t d = s.rank; d > 1; --d) {
            const uint32_t width = static_cast<uint32_t>(s.dims[d - 1]);
            const uint32_t q = idx / width;
            const uint32_t r = idx - q * width;
            pa += static_cast<uint64_t>(r) * s.left[d - 1];
            pb += static_cast<uint64_t>(r) * s.right[d - 1];
            idx = q;
        }
        la = pa + static_cast<uint64_t>(idx) * s.left[0];
        lb = pb + static_cast<uint64_t>(idx) * s.right[0];
        return;
    }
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

// --- Sliding window operations (supporting symmetric, asymmetric, and dilated windows) ---

HE_INLINE void window_params(const HemeSpec &s, uint64_t &stride_h, uint64_t &pad_h,
                             uint64_t &stride_w, uint64_t &pad_w,
                             uint64_t &dil_h, uint64_t &dil_w) {
    stride_h = s.left[2];
    pad_h = s.left[3];
    if (s.left[6] != 0 || s.left[7] != 0 || s.left[4] != 0 || s.left[5] != 0) {
        stride_w = s.left[4] ? s.left[4] : stride_h;
        pad_w = s.left[5];
        dil_h = s.left[6] ? s.left[6] : 1;
        dil_w = s.left[7] ? s.left[7] : 1;
    } else {
        stride_w = stride_h;
        pad_w = pad_h;
        dil_h = 1;
        dil_w = 1;
    }
}

// NHWC input and [batch, rows, cols, kh, kw, channels] patches.
// Each fold thread owns one pixel, so overlapping windows need no atomics.
template <typename Idx>
HE_INLINE float window_value_impl(const HemeSpec &s, Idx i, const float *src) {
    const Idx h = static_cast<Idx>(s.dims[1]);
    const Idx w = static_cast<Idx>(s.dims[2]);
    const Idx channels = static_cast<Idx>(s.dims[3]);
    const Idx kh = static_cast<Idx>(s.left[0]);
    const Idx kw = static_cast<Idx>(s.left[1]);
    uint64_t stride_h = 1, pad_h = 0, stride_w = 1, pad_w = 0, dil_h = 1, dil_w = 1;
    window_params(s, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);
    const Idx c = i % channels;
    i /= channels;
    if (s.op == HE_UNFOLD) {
        const Idx dx = i % kw;
        i /= kw;
        const Idx dy = i % kh;
        i /= kh;
        const Idx out_cols = static_cast<Idx>(s.cols);
        const Idx out_rows = static_cast<Idx>(s.rows);
        const uint64_t x = static_cast<uint64_t>(i % out_cols) * stride_w + static_cast<uint64_t>(dx) * dil_w;
        i /= out_cols;
        const uint64_t y = static_cast<uint64_t>(i % out_rows) * stride_h + static_cast<uint64_t>(dy) * dil_h;
        if (x < pad_w || y < pad_h || x - pad_w >= s.dims[2] || y - pad_h >= s.dims[1]) return 0;
        const uint64_t row = static_cast<uint64_t>(i / out_rows) * s.dims[1] + (y - pad_h);
        return src[(row * s.dims[2] + (x - pad_w)) * s.dims[3] + c];
    }
    const uint64_t x = static_cast<uint64_t>(i % w) + pad_w;
    i /= w;
    const uint64_t y = static_cast<uint64_t>(i % h) + pad_h;
    const uint64_t batch = static_cast<uint64_t>(i / h);
    float sum = 0;
    for (uint64_t dy = s.left[0]; dy-- > 0;) {
        const uint64_t dy_d = dy * dil_h;
        if (dy_d > y || (y - dy_d) % stride_h) continue;
        const uint64_t r = (y - dy_d) / stride_h;
        if (r >= s.rows) continue;
        for (uint64_t dx = s.left[1]; dx-- > 0;) {
            const uint64_t dx_d = dx * dil_w;
            if (dx_d > x || (x - dx_d) % stride_w) continue;
            const uint64_t col = (x - dx_d) / stride_w;
            if (col >= s.cols) continue;
            const uint64_t patch = (batch * s.rows + r) * s.cols + col;
            sum += src[((patch * s.left[0] + dy) * s.left[1] + dx) * s.dims[3] + c];
        }
    }
    return sum;
}

HE_INLINE float window_value(const HemeSpec &s, uint64_t i, const float *src) {
    if (s.count <= UINT32_MAX && s.dims[1] <= UINT32_MAX && s.dims[2] <= UINT32_MAX &&
        s.dims[3] <= UINT32_MAX && s.left[0] <= UINT32_MAX && s.left[1] <= UINT32_MAX &&
        s.rows <= UINT32_MAX && s.cols <= UINT32_MAX) {
        return window_value_impl<uint32_t>(s, static_cast<uint32_t>(i), src);
    }
    return window_value_impl<uint64_t>(s, i, src);
}

// --- Scalar pointwise operations (basic subset kept lean for zero-spill fused kernels) ---

HE_INLINE float apply_unary_basic(uint64_t op, float x) {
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
        return x >= 0 ? 1 / (1 + z) : z / (1 + z);
    }
    case HE_SOFTPLUS: return fmaxf(x, 0) + log1pf(expf(-fabsf(x)));
    case HE_RELU: return x < 0 ? 0 : x;
    case HE_POSITIVE: return x > 0 ? 1 : 0;
    default: return NAN;
    }
}

HE_INLINE float apply_unary_ext_simple(uint64_t op, float x) {
    switch (op) {
    case HE_ABS: return fabsf(x);
    case HE_SIGN:
        if (x > 0.0f) return 1.0f;
        if (x < 0.0f) return -1.0f;
        return x == 0.0f ? 0.0f : x;
    case HE_RSQRT: return 1.0f / sqrtf(x);
    case HE_FLOOR: return floorf(x);
    case HE_CEIL: return ceilf(x);
    case HE_ROUND: return roundf(x);
    case HE_SILU: {
        const float z = expf(-fabsf(x));
        const float s = x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
        return x * s;
    }
    default: return NAN;
    }
}

HE_INLINE float apply_unary_ext(uint64_t op, float x) {
    switch (op) {
    case HE_SIN: return sinf(x);
    case HE_COS: return cosf(x);
    case HE_ERF: return erff(x);
    case HE_GELU: {
        constexpr float inv_sqrt2 = 0.70710678118654752440f;
        return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
    }
    default: return apply_unary_ext_simple(op, x);
    }
}

HE_INLINE float apply_unary(uint64_t op, float x) {
    return is_ext_unary_op(op) ? apply_unary_ext(op, x) : apply_unary_basic(op, x);
}

HE_INLINE float apply_binary_basic(uint64_t op, float x, float y) {
    switch (op) {
    case HE_ADD: return x + y;
    case HE_SUB: return x - y;
    case HE_MUL: return x * y;
    case HE_DIV: return x / y;
    default: return NAN;
    }
}

HE_INLINE float apply_binary_ext_simple(uint64_t op, float x, float y) {
    switch (op) {
    case HE_MIN:
        if (x != x) return x;
        if (y != y) return y;
        return x < y ? x : y;
    case HE_MAX:
        if (x != x) return x;
        if (y != y) return y;
        return x > y ? x : y;
    case HE_EQ: return x == y ? 1.0f : 0.0f;
    case HE_NE: return x != y ? 1.0f : 0.0f;
    case HE_LT: return x < y ? 1.0f : 0.0f;
    case HE_LE: return x <= y ? 1.0f : 0.0f;
    case HE_GT: return x > y ? 1.0f : 0.0f;
    case HE_GE: return x >= y ? 1.0f : 0.0f;
    default: return NAN;
    }
}

HE_INLINE float apply_binary_ext(uint64_t op, float x, float y) {
    if (op == HE_POW) return powf(x, y);
    return apply_binary_ext_simple(op, x, y);
}

HE_INLINE float apply_binary(uint64_t op, float x, float y) {
    return is_ext_binary_op(op) ? apply_binary_ext(op, x, y) : apply_binary_basic(op, x, y);
}

HE_INLINE float pointwise_basic(const HemeSpec &s, uint64_t i, const float *a, const float *b) {
    if (s.op == HE_UNFOLD || s.op == HE_FOLD) return window_value(s, i, a);
    if (is_basic_binary_op(s.op)) {
        uint64_t la = 0, lb = 0;
        offsets(s, i, la, lb);
        return apply_binary_basic(s.op, a[la], b[lb]);
    }
    const uint64_t la = s.count <= UINT32_MAX
                            ? offset32(s, static_cast<uint32_t>(i), s.left)
                            : offset(s, i, s.left);
    return apply_unary_basic(s.op, a[la]);
}

HE_INLINE float pointwise(const HemeSpec &s, uint64_t i, const float *a, const float *b) {
    if (s.op == HE_UNFOLD || s.op == HE_FOLD) return window_value(s, i, a);
    if (is_binary_op(s.op)) {
        uint64_t la = 0, lb = 0;
        offsets(s, i, la, lb);
        return apply_binary(s.op, a[la], b[lb]);
    }
    const uint64_t la = s.count <= UINT32_MAX
                            ? offset32(s, static_cast<uint32_t>(i), s.left)
                            : offset(s, i, s.left);
    return apply_unary(s.op, a[la]);
}

// --- Reduction row indexing ---

HE_INLINE uint64_t row_start(const HemeSpec &s, uint64_t row) {
    return (row / s.inner) * s.cols * s.inner + row % s.inner;
}

} // namespace heme
#undef HE_INLINE
