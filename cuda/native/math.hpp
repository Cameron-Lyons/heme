#pragma once

#include "api.h"
#include <math.h>

#ifdef __CUDACC__
#define HE_INLINE __host__ __device__ inline
#else
#define HE_INLINE inline
#endif

namespace heme {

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

// NHWC input and [batch, rows, cols, kh, kw, channels] patches.
// Each fold thread owns one pixel, so overlapping windows need no atomics.
HE_INLINE float window_value(const HemeSpec &s, uint64_t i, const float *src) {
    const uint64_t h = s.dims[1], w = s.dims[2], channels = s.dims[3];
    const uint64_t kh = s.left[0], kw = s.left[1], stride = s.left[2], pad = s.left[3];
    const uint64_t c = i % channels;
    i /= channels;
    if (s.op == HE_UNFOLD) {
        const uint64_t dx = i % kw;
        i /= kw;
        const uint64_t dy = i % kh;
        i /= kh;
        const uint64_t x = (i % s.cols) * stride + dx;
        i /= s.cols;
        const uint64_t y = (i % s.rows) * stride + dy;
        if (x < pad || y < pad || x - pad >= w || y - pad >= h) return 0;
        const uint64_t row = (i / s.rows) * h + (y - pad);
        return src[(row * w + (x - pad)) * channels + c];
    }
    const uint64_t x = i % w + pad;
    const uint64_t y = (i / w) % h + pad;
    const uint64_t batch = i / (w * h);
    float sum = 0;
    for (uint64_t dy = kh; dy-- > 0;) {
        if (dy > y || (y - dy) % stride) continue;
        const uint64_t r = (y - dy) / stride;
        if (r >= s.rows) continue;
        for (uint64_t dx = kw; dx-- > 0;) {
            if (dx > x || (x - dx) % stride) continue;
            const uint64_t col = (x - dx) / stride;
            if (col >= s.cols) continue;
            const uint64_t patch = (batch * s.rows + r) * s.cols + col;
            sum += src[((patch * kh + dy) * kw + dx) * channels + c];
        }
    }
    return sum;
}

HE_INLINE float pointwise(const HemeSpec &s, uint64_t i, const float *a, const float *b) {
    if (s.op == HE_UNFOLD || s.op == HE_FOLD) return window_value(s, i, a);
    const float x = a[offset(s, i, s.left)];
    switch (s.op) {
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
    case HE_ADD: return x + b[offset(s, i, s.right)];
    case HE_SUB: return x - b[offset(s, i, s.right)];
    case HE_MUL: return x * b[offset(s, i, s.right)];
    case HE_DIV: return x / b[offset(s, i, s.right)];
    default: return NAN;
    }
}

HE_INLINE uint64_t row_start(const HemeSpec &s, uint64_t row) {
    return (row / s.inner) * s.cols * s.inner + row % s.inner;
}

} // namespace heme
#undef HE_INLINE
