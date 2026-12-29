// Shared host/device strided indexing, sliding-window arithmetic, and scalar math ops.
#pragma once

#include "api.h"
#include <math.h>

#ifdef __CUDACC__
#define HE_INLINE __host__ __device__ inline
#else
#define HE_INLINE inline
#endif

namespace heme {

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

// --- Sliding window operations ---

// NHWC input and [batch, rows, cols, kh, kw, channels] patches.
// Each fold thread owns one pixel, so overlapping windows need no atomics.
template <typename Idx>
HE_INLINE float window_value_impl(const HemeSpec &s, Idx i, const float *src) {
    const Idx h = static_cast<Idx>(s.dims[1]);
    const Idx w = static_cast<Idx>(s.dims[2]);
    const Idx channels = static_cast<Idx>(s.dims[3]);
    const Idx kh = static_cast<Idx>(s.left[0]);
    const Idx kw = static_cast<Idx>(s.left[1]);
    const uint64_t stride = s.left[2], pad = s.left[3];
    const Idx c = i % channels;
    i /= channels;
    if (s.op == HE_UNFOLD) {
        const Idx dx = i % kw;
        i /= kw;
        const Idx dy = i % kh;
        i /= kh;
        const Idx out_cols = static_cast<Idx>(s.cols);
        const Idx out_rows = static_cast<Idx>(s.rows);
        const uint64_t x = static_cast<uint64_t>(i % out_cols) * stride + dx;
        i /= out_cols;
        const uint64_t y = static_cast<uint64_t>(i % out_rows) * stride + dy;
        if (x < pad || y < pad || x - pad >= s.dims[2] || y - pad >= s.dims[1]) return 0;
        const uint64_t row = static_cast<uint64_t>(i / out_rows) * s.dims[1] + (y - pad);
        return src[(row * s.dims[2] + (x - pad)) * s.dims[3] + c];
    }
    const uint64_t x = static_cast<uint64_t>(i % w) + pad;
    i /= w;
    const uint64_t y = static_cast<uint64_t>(i % h) + pad;
    const uint64_t batch = static_cast<uint64_t>(i / h);
    float sum = 0;
    for (uint64_t dy = s.left[0]; dy-- > 0;) {
        if (dy > y || (y - dy) % stride) continue;
        const uint64_t r = (y - dy) / stride;
        if (r >= s.rows) continue;
        for (uint64_t dx = s.left[1]; dx-- > 0;) {
            if (dx > x || (x - dx) % stride) continue;
            const uint64_t col = (x - dx) / stride;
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

// --- Scalar pointwise operations ---

HE_INLINE float apply_unary(uint64_t op, float x) {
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

HE_INLINE float apply_binary(uint64_t op, float x, float y) {
    switch (op) {
    case HE_ADD: return x + y;
    case HE_SUB: return x - y;
    case HE_MUL: return x * y;
    case HE_DIV: return x / y;
    default: return NAN;
    }
}

HE_INLINE float pointwise(const HemeSpec &s, uint64_t i, const float *a, const float *b) {
    if (s.op == HE_UNFOLD || s.op == HE_FOLD) return window_value(s, i, a);
    if (s.op >= HE_ADD && s.op <= HE_DIV) {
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
