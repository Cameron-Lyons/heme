#pragma once

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <math_constants.h>
#endif
#include "math.hpp"

namespace heme {

constexpr unsigned block_size = 256;
inline unsigned grid_size(uint64_t n) {
    return static_cast<unsigned>(n < 65535 ? n : 65535);
}

__global__ void map_kernel(HemeSpec spec, const float *a, const float *b, float *out) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < spec.count;
         i += gridDim.x * blockDim.x) {
        out[i] = pointwise(spec, i, a, b);
    }
}

// One block per logical row. All threads must take part, even for short
// rows and the last iteration of the grid-stride loop.
template <bool maximum>
__device__ double combine_block(double value, double *scratch) {
    const unsigned t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (unsigned n = block_size / 2; n; n >>= 1) {
        if (t < n) {
            scratch[t] = maximum ? fmax(scratch[t], scratch[t + n])
                                 : scratch[t] + scratch[t + n];
        }
        __syncthreads();
    }
    const double result = scratch[0];
    __syncthreads();
    return result;
}

__global__ void reduce_kernel(HemeSpec spec, const float *x, float *out) {
    __shared__ double scratch[block_size];
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        const uint64_t start = row_start(spec, row);
        double local = 0;
        for (uint64_t j = threadIdx.x; j < spec.cols; j += blockDim.x)
            local += x[start + j * spec.inner];
        const double sum = combine_block<false>(local, scratch);
        if (!threadIdx.x) out[row] = static_cast<float>(spec.op == HE_SUM ? sum : sum / spec.cols);
    }
}

__global__ void log_softmax_kernel(HemeSpec spec, const float *x, float *out) {
    __shared__ double scratch[block_size];
    for (uint64_t row = blockIdx.x; row < spec.count / spec.cols; row += gridDim.x) {
        const uint64_t start = row_start(spec, row);
        float local_max = -CUDART_INF_F;
        for (uint64_t j = threadIdx.x; j < spec.cols; j += blockDim.x)
            local_max = fmaxf(local_max, x[start + j * spec.inner]);
        const float peak = static_cast<float>(combine_block<true>(local_max, scratch));
        double local = 0;
        for (uint64_t j = threadIdx.x; j < spec.cols; j += blockDim.x)
            local += expf(x[start + j * spec.inner] - peak);
        const float shift = static_cast<float>(log(combine_block<false>(local, scratch)));
        for (uint64_t j = threadIdx.x; j < spec.cols; j += blockDim.x) {
            const uint64_t i = start + j * spec.inner;
            out[i] = (x[i] - peak) - shift;
        }
    }
}

__global__ void finite_kernel(const float *x, uint64_t n, int *invalid) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (!isfinite(x[i])) atomicExch(invalid, 1);
}

} // namespace heme
