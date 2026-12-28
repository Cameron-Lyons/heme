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
    for (uint64_t d = s.rank; d > 0; --d) {
        const uint64_t width = s.dims[d - 1];
        pos += (i % width) * stride[d - 1];
        i /= width;
    }
    return pos;
}

HE_INLINE float pointwise(const HemeSpec &s, uint64_t i, const float *a, const float *b) {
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
