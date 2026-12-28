#pragma once

#include "common.cuh"

namespace heme {

// --- Sum and mean reductions ---

__global__ void reduce_kernel(HemeSpec spec, const float *x, float *out) {
    __shared__ double scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const bool vec4 = inner == 1 && (cols & 3) == 0 && aligned16(x);
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        double local = 0;
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            const uint64_t quads = cols >> 2;
            for (uint64_t j = threadIdx.x; j < quads; j += blockDim.x) {
                const float4 v = src[j];
                local += static_cast<double>(v.x) + static_cast<double>(v.y) +
                         static_cast<double>(v.z) + static_cast<double>(v.w);
            }
        } else if (inner == 1) {
            const float *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local += src[j];
        } else {
            const uint64_t start = row_start(spec, row);
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local += x[start + j * inner];
        }
        const double sum = combine_block<double, false>(local, scratch);
        if (!threadIdx.x) out[row] = static_cast<float>(spec.op == HE_SUM ? sum : sum / cols);
    }
}

// Two-stage parallel reduction for wide contiguous rows (e.g. scalar loss mean).
__global__ void reduce_part_kernel(const float *x, double *partial, uint64_t cols, uint64_t parts) {
    __shared__ double scratch[scratch_size];
    const uint64_t row = blockIdx.y;
    const uint64_t part = blockIdx.x;
    const bool vec4 = (cols & 3) == 0 && aligned16(x);
    double local = 0;
    if (vec4) {
        const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
        const uint64_t quads = cols >> 2;
        const uint64_t stride = parts * blockDim.x;
        for (uint64_t j = part * blockDim.x + threadIdx.x; j < quads; j += stride) {
            const float4 v = src[j];
            local += static_cast<double>(v.x) + static_cast<double>(v.y) +
                     static_cast<double>(v.z) + static_cast<double>(v.w);
        }
    } else {
        const float *src = x + row * cols;
        const uint64_t stride = parts * blockDim.x;
        for (uint64_t j = part * blockDim.x + threadIdx.x; j < cols; j += stride)
            local += src[j];
    }
    const double sum = combine_block<double, false>(local, scratch);
    if (!threadIdx.x) partial[row * parts + part] = sum;
}

__global__ void reduce_finish_kernel(const double *partial, float *out,
                                     uint64_t parts, uint64_t cols, bool mean) {
    __shared__ double scratch[scratch_size];
    const uint64_t row = blockIdx.x;
    const double *src = partial + row * parts;
    double local = 0;
    for (uint64_t j = threadIdx.x; j < parts; j += blockDim.x) local += src[j];
    const double sum = combine_block<double, false>(local, scratch);
    if (!threadIdx.x) out[row] = static_cast<float>(mean ? sum / cols : sum);
}

// Coalesced strided reductions (inner > 1): adjacent lanes read adjacent output columns.
__global__ void reduce_strided_1d_kernel(HemeSpec spec, const float *x, float *out) {
    const uint64_t cols = spec.cols, inner = spec.inner;
    const uint64_t outer_count = spec.count / inner;
    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float *plane = x + outer * cols * inner;
        float *dst = out + outer * inner;
        for (uint64_t col = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; col < inner;
             col += uint64_t(gridDim.x) * blockDim.x) {
            double sum = 0;
            for (uint64_t j = 0; j < cols; ++j) sum += plane[j * inner + col];
            dst[col] = static_cast<float>(spec.op == HE_SUM ? sum : sum / cols);
        }
    }
}

__global__ void reduce_strided_2d_kernel(HemeSpec spec, const float *x, float *out) {
    __shared__ double smem[8][32];
    const uint64_t cols = spec.cols, inner = spec.inner;
    const uint64_t outer_count = spec.count / inner;
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float *plane = x + outer * cols * inner;
        float *dst = out + outer * inner;
        for (uint64_t col_base = uint64_t(blockIdx.x) * 32; col_base < inner;
             col_base += uint64_t(gridDim.x) * 32) {
            const uint64_t col = col_base + tx;
            double local = 0;
            if (col < inner) {
                for (uint64_t j = ty; j < cols; j += 8) local += plane[j * inner + col];
            }
            smem[ty][tx] = local;
            __syncthreads();
            if (ty == 0 && col < inner) {
                const double sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx] +
                                   smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
                dst[col] = static_cast<float>(spec.op == HE_SUM ? sum : sum / cols);
            }
            __syncthreads();
        }
    }
}

// --- Log-softmax and fused softmax ---

// Single-read, zero-spill register-cached log-softmax (and optional fused exp)
// for contiguous rows with cols <= Items * blockDim.x. Compile-time unrolling
// keeps vals[Items] strictly in registers (0 bytes local stack).
template <unsigned Items>
__global__ void log_softmax_reg_kernel(HemeSpec spec, const float *x,
                                       float *log_out, float *exp_out) {
    __shared__ float scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t rows = spec.count / cols;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float *src = x + row * cols;
        float *ldst = log_out ? log_out + row * cols : nullptr;
        float *edst = exp_out ? exp_out + row * cols : nullptr;
        float vals[Items];
        float local_max = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            const float v = j < cols ? src[j] : -CUDART_INF_F;
            vals[k] = v;
            local_max = fmaxf(local_max, v);
        }
        const float peak = combine_block<float, true>(local_max, scratch);
        float local = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            if (j < cols) {
                const float centered = vals[k] - peak;
                vals[k] = centered;
                local += expf(centered);
            }
        }
        const float shift = logf(combine_block<float, false>(local, scratch));
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            if (j < cols) {
                const float lv = vals[k] - shift;
                if (ldst) ldst[j] = lv;
                if (edst) edst[j] = expf(lv);
            }
        }
    }
}

__global__ void log_softmax_kernel(HemeSpec spec, const float *x, float *out) {
    __shared__ float max_scratch[scratch_size];
    __shared__ double sum_scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const uint64_t rows = spec.count / cols;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (inner == 1) {
            const float *src = x + row * cols;
            float *dst = out + row * cols;
            float local_max = -CUDART_INF_F;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local_max = fmaxf(local_max, src[j]);
            const float peak = combine_block<float, true>(local_max, max_scratch);
            double local = 0;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local += expf(src[j] - peak);
            const float shift = static_cast<float>(log(combine_block<double, false>(local, sum_scratch)));
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                dst[j] = (src[j] - peak) - shift;
        } else {
            const uint64_t start = row_start(spec, row);
            float local_max = -CUDART_INF_F;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local_max = fmaxf(local_max, x[start + j * inner]);
            const float peak = combine_block<float, true>(local_max, max_scratch);
            double local = 0;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local += expf(x[start + j * inner] - peak);
            const float shift = static_cast<float>(log(combine_block<double, false>(local, sum_scratch)));
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                const uint64_t i = start + j * inner;
                out[i] = (x[i] - peak) - shift;
            }
        }
    }
}

} // namespace heme
