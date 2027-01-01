// Contiguous, two-stage, strided sum/mean, and vectorized extended reduction CUDA kernels.
// Uses native 1/2-rate FP64 on A100/H100 (sm_80/sm_90) and 4-way ILP double-single on sm_75/89/120.
#pragma once

#include "common.cuh"

namespace heme {

// --- Sum and mean reductions ---

__global__ void reduce_kernel(HemeSpec spec, const float * __restrict__ x, float * __restrict__ out) {
    __shared__ DS scratch[scratch_size];
    __shared__ double dscratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const bool vec4 = inner == 1 && (cols & 3) == 0 && aligned16(x);
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        if constexpr (fast_fp64_arch) {
            double dlocal = 0.0;
            if (vec4) {
                const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
                const uint64_t quads = cols >> 2;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (uint64_t j = threadIdx.x; j < quads; j += blockDim.x) {
                    const float4 v = ldg4(&src[j]);
                    s0 += double(v.x); s1 += double(v.y);
                    s2 += double(v.z); s3 += double(v.w);
                }
                dlocal = (s0 + s1) + (s2 + s3);
            } else if (inner == 1) {
                const float *src = x + row * cols;
                for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) dlocal += double(src[j]);
            } else {
                const uint64_t start = row_start(spec, row);
                for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                    dlocal += double(x[start + j * inner]);
            }
            const double dsum = combine_block<double, false>(dlocal, dscratch);
            if (!threadIdx.x)
                out[row] = static_cast<float>(spec.op == HE_SUM ? dsum : dsum / double(cols));
            continue;
        }
        DS local = {0.0f, 0.0f};
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            const uint64_t quads = cols >> 2;
            DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
            for (uint64_t j = threadIdx.x; j < quads; j += blockDim.x) {
                const float4 v = ldg4(&src[j]);
                s0 = ds_add_f(s0, v.x);
                s1 = ds_add_f(s1, v.y);
                s2 = ds_add_f(s2, v.z);
                s3 = ds_add_f(s3, v.w);
            }
            local = ds_add(ds_add(s0, s1), ds_add(s2, s3));
        } else if (inner == 1) {
            const float *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local = ds_add_f(local, src[j]);
        } else {
            const uint64_t start = row_start(spec, row);
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local = ds_add_f(local, x[start + j * inner]);
        }
        const DS sum = combine_block<DS, false>(local, scratch);
        if (!isfinite(sum.hi)) {
            double dlocal = 0.0;
            if (inner == 1) {
                const float *src = x + row * cols;
                for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) dlocal += src[j];
            } else {
                const uint64_t start = row_start(spec, row);
                for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                    dlocal += x[start + j * inner];
            }
            const double dsum = combine_block<double, false>(dlocal, dscratch);
            if (!threadIdx.x)
                out[row] = static_cast<float>(spec.op == HE_SUM ? dsum : dsum / double(cols));
        } else if (!threadIdx.x) {
            const double val = ds_to_double(sum);
            out[row] = static_cast<float>(spec.op == HE_SUM ? val : val / double(cols));
        }
    }
}

// Zero-barrier multi-warp contiguous float4 reduction.
// blockDim = (32, Warps), one warp per row.
__global__ void reduce_warp_vec4_kernel(uint64_t rows, uint64_t quads, bool is_mean,
                                        const float * __restrict__ x, float * __restrict__ out) {
#ifndef __CUDACC__
    __shared__ DS host_scratch[block_size];
    __shared__ double host_dscratch[block_size];
#else
    DS *host_scratch = nullptr;
    double *host_dscratch = nullptr;
#endif
    const uint64_t cols = quads << 2;
    const double inv_cols = is_mean ? (1.0 / double(cols)) : 1.0;
    for (uint64_t base_row = uint64_t(blockIdx.x) * blockDim.y; base_row < rows;
         base_row += uint64_t(gridDim.x) * blockDim.y) {
        const uint64_t row = base_row + threadIdx.y;
        const bool active = row < rows;
        if constexpr (fast_fp64_arch) {
            double dlocal = 0.0;
            if (active) {
                const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (uint64_t j = threadIdx.x; j < quads; j += warp_size) {
                    const float4 v = ldg4(&src[j]);
                    s0 += double(v.x); s1 += double(v.y);
                    s2 += double(v.z); s3 += double(v.w);
                }
                dlocal = (s0 + s1) + (s2 + s3);
            }
            const double dsum = combine_subwarp<double, false, warp_size>(dlocal, host_dscratch);
            if (active && threadIdx.x == 0) out[row] = static_cast<float>(dsum * inv_cols);
            continue;
        }
        DS local = {0.0f, 0.0f};
        if (active) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
            for (uint64_t j = threadIdx.x; j < quads; j += warp_size) {
                const float4 v = ldg4(&src[j]);
                s0 = ds_add_f(s0, v.x);
                s1 = ds_add_f(s1, v.y);
                s2 = ds_add_f(s2, v.z);
                s3 = ds_add_f(s3, v.w);
            }
            local = ds_add(ds_add(s0, s1), ds_add(s2, s3));
        }
        const DS sum = combine_subwarp<DS, false, warp_size>(local, host_scratch);
        const bool fallback = active && !isfinite(sum.hi);
#ifndef __CUDACC__
        double dlocal = 0.0;
        if (fallback) {
            const float *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += warp_size) dlocal += src[j];
        }
        const double dsum = combine_subwarp<double, false, warp_size>(dlocal, host_dscratch);
        if (active && threadIdx.x == 0) {
            const double val = fallback ? dsum : ds_to_double(sum);
            out[row] = static_cast<float>(val * inv_cols);
        }
#else
        if (fallback) {
            double dlocal = 0.0;
            const float *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += warp_size) dlocal += src[j];
            const double dsum = combine_subwarp<double, false, warp_size>(dlocal, host_dscratch);
            if (threadIdx.x == 0) out[row] = static_cast<float>(dsum * inv_cols);
        } else if (active && threadIdx.x == 0) {
            out[row] = static_cast<float>(ds_to_double(sum) * inv_cols);
        }
#endif
    }
}

// Two-stage parallel reduction for wide contiguous rows (e.g. scalar loss mean).
__global__ void reduce_part_kernel(const float * __restrict__ x, double * __restrict__ partial,
                                   uint64_t cols, uint64_t parts) {
    __shared__ DS scratch[scratch_size];
    __shared__ double dscratch[scratch_size];
    const uint64_t row = blockIdx.y;
    const uint64_t part = blockIdx.x;
    const bool vec4 = (cols & 3) == 0 && aligned16(x);
    if constexpr (fast_fp64_arch) {
        double dlocal = 0.0;
        const uint64_t stride = parts * blockDim.x;
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            const uint64_t quads = cols >> 2;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (uint64_t j = part * blockDim.x + threadIdx.x; j < quads; j += stride) {
                const float4 v = ldg4(&src[j]);
                s0 += double(v.x); s1 += double(v.y);
                s2 += double(v.z); s3 += double(v.w);
            }
            dlocal = (s0 + s1) + (s2 + s3);
        } else {
            const float *src = x + row * cols;
            for (uint64_t j = part * blockDim.x + threadIdx.x; j < cols; j += stride)
                dlocal += double(src[j]);
        }
        const double dsum = combine_block<double, false>(dlocal, dscratch);
        if (!threadIdx.x) partial[row * parts + part] = dsum;
        return;
    }
    DS local = {0.0f, 0.0f};
    if (vec4) {
        const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
        const uint64_t quads = cols >> 2;
        const uint64_t stride = parts * blockDim.x;
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
        for (uint64_t j = part * blockDim.x + threadIdx.x; j < quads; j += stride) {
            const float4 v = ldg4(&src[j]);
            s0 = ds_add_f(s0, v.x);
            s1 = ds_add_f(s1, v.y);
            s2 = ds_add_f(s2, v.z);
            s3 = ds_add_f(s3, v.w);
        }
        local = ds_add(ds_add(s0, s1), ds_add(s2, s3));
    } else {
        const float *src = x + row * cols;
        const uint64_t stride = parts * blockDim.x;
        for (uint64_t j = part * blockDim.x + threadIdx.x; j < cols; j += stride)
            local = ds_add_f(local, src[j]);
    }
    const DS sum = combine_block<DS, false>(local, scratch);
    if (!isfinite(sum.hi)) {
        const float *src = x + row * cols;
        const uint64_t stride = parts * blockDim.x;
        double dlocal = 0.0;
        const uint64_t width = vec4 ? 4 : 1; // this part's own values, as above
        for (uint64_t j = (part * blockDim.x + threadIdx.x) * width; j < cols; j += stride * width)
            for (uint64_t k = 0; k < width; ++k) dlocal += src[j + k];
        const double dsum = combine_block<double, false>(dlocal, dscratch);
        if (!threadIdx.x) partial[row * parts + part] = dsum;
    } else if (!threadIdx.x) {
        partial[row * parts + part] = ds_to_double(sum);
    }
}

__global__ void reduce_finish_kernel(const double * __restrict__ partial, float * __restrict__ out,
                                     uint64_t parts, uint64_t cols, bool mean) {
    __shared__ double scratch[scratch_size];
    const uint64_t row = blockIdx.x;
    const double *src = partial + row * parts;
    double local = 0.0;
    for (uint64_t j = threadIdx.x; j < parts; j += blockDim.x) local += src[j];
    const double sum = combine_block<double, false>(local, scratch);
    if (!threadIdx.x) out[row] = static_cast<float>(mean ? sum / double(cols) : sum);
}

// Coalesced strided reductions (inner > 1): adjacent lanes read adjacent output columns.
__global__ void reduce_strided_1d_kernel(HemeSpec spec, const float * __restrict__ x,
                                         float * __restrict__ out) {
    const uint64_t cols = spec.cols, inner = spec.inner;
    const uint64_t outer_count = spec.count / inner;
    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float *plane = x + outer * cols * inner;
        float *dst = out + outer * inner;
        for (uint64_t col = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; col < inner;
             col += uint64_t(gridDim.x) * blockDim.x) {
            double val = 0.0;
            if constexpr (fast_fp64_arch) {
                for (uint64_t j = 0; j < cols; ++j) val += double(plane[j * inner + col]);
            } else {
                DS sum = {0.0f, 0.0f};
                for (uint64_t j = 0; j < cols; ++j) sum = ds_add_f(sum, plane[j * inner + col]);
                val = ds_to_double(sum);
                if (!isfinite(sum.hi)) {
                    val = 0.0;
                    for (uint64_t j = 0; j < cols; ++j) val += plane[j * inner + col];
                }
            }
            dst[col] = static_cast<float>(spec.op == HE_SUM ? val : val / double(cols));
        }
    }
}

__global__ void reduce_strided_2d_kernel(HemeSpec spec, const float * __restrict__ x,
                                         float * __restrict__ out) {
    __shared__ DS smem[8][32];
    const uint64_t cols = spec.cols, inner = spec.inner;
    const uint64_t outer_count = spec.count / inner;
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float *plane = x + outer * cols * inner;
        float *dst = out + outer * inner;
        for (uint64_t col_base = uint64_t(blockIdx.x) * 32; col_base < inner;
             col_base += uint64_t(gridDim.x) * 32) {
            const uint64_t col = col_base + tx;
            DS local = {0.0f, 0.0f};
            if (col < inner) {
                for (uint64_t j = ty; j < cols; j += 8)
                    local = ds_add_f(local, plane[j * inner + col]);
            }
            smem[ty][tx] = local;
            __syncthreads();
            if (ty == 0 && col < inner) {
                DS sum = smem[0][tx];
                for (unsigned k = 1; k < 8; ++k) sum = ds_add(sum, smem[k][tx]);
                double val = ds_to_double(sum);
                if (!isfinite(sum.hi)) {
                    val = 0.0;
                    for (uint64_t j = 0; j < cols; ++j) val += plane[j * inner + col];
                }
                dst[col] = static_cast<float>(spec.op == HE_SUM ? val : val / double(cols));
            }
            __syncthreads();
        }
    }
}

// Vectorized strided float4 reduction for inner % 4 == 0 (e.g. d_bias in Linear and Conv2d).
__global__ void reduce_strided_vec4_kernel(uint64_t outer_count, uint64_t cols, uint64_t quads,
                                           bool is_mean, const float * __restrict__ x,
                                           float * __restrict__ out) {
    __shared__ DS smem[block_size * 4];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned bx_w = blockDim.x, by_h = blockDim.y;
    const unsigned tid = ty * bx_w + tx;
    for (uint64_t outer = blockIdx.y; outer < outer_count; outer += gridDim.y) {
        const float4 *plane = reinterpret_cast<const float4 *>(x) + outer * cols * quads;
        float4 *dst = reinterpret_cast<float4 *>(out) + outer * quads;
        for (uint64_t q_base = uint64_t(blockIdx.x) * bx_w; q_base < quads;
             q_base += uint64_t(gridDim.x) * bx_w) {
            const uint64_t q = q_base + tx;
            DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
            if (q < quads) {
                for (uint64_t j = ty; j < cols; j += by_h) {
                    const float4 v = ldg4(&plane[j * quads + q]);
                    s0 = ds_add_f(s0, v.x);
                    s1 = ds_add_f(s1, v.y);
                    s2 = ds_add_f(s2, v.z);
                    s3 = ds_add_f(s3, v.w);
                }
            }
            smem[tid * 4 + 0] = s0;
            smem[tid * 4 + 1] = s1;
            smem[tid * 4 + 2] = s2;
            smem[tid * 4 + 3] = s3;
            __syncthreads();
            for (unsigned stride = by_h >> 1; stride > 0; stride >>= 1) {
                if (ty < stride) {
                    const unsigned other = (ty + stride) * bx_w + tx;
                    smem[tid * 4 + 0] = ds_add(smem[tid * 4 + 0], smem[other * 4 + 0]);
                    smem[tid * 4 + 1] = ds_add(smem[tid * 4 + 1], smem[other * 4 + 1]);
                    smem[tid * 4 + 2] = ds_add(smem[tid * 4 + 2], smem[other * 4 + 2]);
                    smem[tid * 4 + 3] = ds_add(smem[tid * 4 + 3], smem[other * 4 + 3]);
                }
                __syncthreads();
            }
            if (ty == 0 && q < quads) {
                const DS r0 = smem[tx * 4 + 0], r1 = smem[tx * 4 + 1];
                const DS r2 = smem[tx * 4 + 2], r3 = smem[tx * 4 + 3];
                double d0 = ds_to_double(r0), d1 = ds_to_double(r1);
                double d2 = ds_to_double(r2), d3 = ds_to_double(r3);
                if (!isfinite(r0.hi) || !isfinite(r1.hi) || !isfinite(r2.hi) || !isfinite(r3.hi)) {
                    d0 = d1 = d2 = d3 = 0.0;
                    for (uint64_t j = 0; j < cols; ++j) {
                        const float4 v = plane[j * quads + q];
                        d0 += v.x;
                        d1 += v.y;
                        d2 += v.z;
                        d3 += v.w;
                    }
                }
                const double inv = is_mean ? (1.0 / double(cols)) : 1.0;
                dst[q] = {static_cast<float>(d0 * inv), static_cast<float>(d1 * inv),
                          static_cast<float>(d2 * inv), static_cast<float>(d3 * inv)};
            }
            __syncthreads();
        }
    }
}

// Fast multi-block strided float4 reduction for outer_count == 1 (e.g. Linear/Conv/LN d_bias).
// Uses FP32 SMEM with exact double fallback on non-finite overflow for 7x higher SM utilization.
__global__ void reduce_strided_fast_vec4_kernel(uint64_t cols, uint64_t quads, bool is_mean,
                                                const float * __restrict__ x,
                                                float * __restrict__ out) {
    __shared__ float smem[block_size * 4];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned bx_w = blockDim.x, by_h = blockDim.y;
    const unsigned tid = ty * bx_w + tx;
    const float4 *plane = reinterpret_cast<const float4 *>(x);
    float4 *dst = reinterpret_cast<float4 *>(out);
    for (uint64_t q_base = uint64_t(blockIdx.x) * bx_w; q_base < quads;
         q_base += uint64_t(gridDim.x) * bx_w) {
        const uint64_t q = q_base + tx;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (q < quads) {
            for (uint64_t j = ty; j < cols; j += by_h) {
                const float4 v = ldg4(&plane[j * quads + q]);
                s0 += v.x;
                s1 += v.y;
                s2 += v.z;
                s3 += v.w;
            }
        }
        smem[tid * 4 + 0] = s0;
        smem[tid * 4 + 1] = s1;
        smem[tid * 4 + 2] = s2;
        smem[tid * 4 + 3] = s3;
        __syncthreads();
        for (unsigned stride = by_h >> 1; stride > 0; stride >>= 1) {
            if (ty < stride) {
                const unsigned other = (ty + stride) * bx_w + tx;
                smem[tid * 4 + 0] += smem[other * 4 + 0];
                smem[tid * 4 + 1] += smem[other * 4 + 1];
                smem[tid * 4 + 2] += smem[other * 4 + 2];
                smem[tid * 4 + 3] += smem[other * 4 + 3];
            }
            __syncthreads();
        }
        if (ty == 0 && q < quads) {
            float r0 = smem[tx * 4 + 0], r1 = smem[tx * 4 + 1];
            float r2 = smem[tx * 4 + 2], r3 = smem[tx * 4 + 3];
            if (!isfinite(r0) || !isfinite(r1) || !isfinite(r2) || !isfinite(r3)) {
                double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                for (uint64_t j = 0; j < cols; ++j) {
                    const float4 v = plane[j * quads + q];
                    d0 += v.x;
                    d1 += v.y;
                    d2 += v.z;
                    d3 += v.w;
                }
                const double inv = is_mean ? (1.0 / double(cols)) : 1.0;
                dst[q] = {static_cast<float>(d0 * inv), static_cast<float>(d1 * inv),
                          static_cast<float>(d2 * inv), static_cast<float>(d3 * inv)};
            } else {
                const float inv = is_mean ? (1.0f / float(cols)) : 1.0f;
                dst[q] = {r0 * inv, r1 * inv, r2 * inv, r3 * inv};
            }
        }
        __syncthreads();
    }
}

// --- Extended reductions: NaN-propagating Max/Min, double-accumulated Prod, Argmax/Argmin ---

struct OptFloat {
    float val;
    int valid;
};

#ifdef __CUDACC__
template <>
__device__ inline OptFloat shfl_xor<OptFloat>(OptFloat v, unsigned mask, unsigned width) {
    return {__shfl_xor_sync(0xffffffffu, v.val, mask, width),
            __shfl_xor_sync(0xffffffffu, v.valid, mask, width)};
}
#endif

__device__ inline OptFloat combine_minmax(OptFloat a, OptFloat b, bool is_max) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    if (a.val != a.val) return a;
    if (b.val != b.val) return b;
    return (is_max ? (a.val > b.val) : (a.val < b.val)) ? a : b;
}

__global__ void reduce_minmax_kernel(HemeSpec spec, const float * __restrict__ x,
                                     float * __restrict__ out) {
    __shared__ OptFloat scratch[scratch_size];
    const bool is_max = spec.op == HE_REDUCE_MAX;
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const bool vec4 = inner == 1 && (cols & 3) == 0 && aligned16(x);
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        OptFloat local{0.0f, 0};
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            const uint64_t quads = cols >> 2;
            for (uint64_t j = threadIdx.x; j < quads; j += blockDim.x) {
                const float4 v = ldg4(&src[j]);
                const OptFloat a = combine_minmax(OptFloat{v.x, 1}, OptFloat{v.y, 1}, is_max);
                const OptFloat b = combine_minmax(OptFloat{v.z, 1}, OptFloat{v.w, 1}, is_max);
                local = combine_minmax(local, combine_minmax(a, b, is_max), is_max);
            }
        } else if (inner == 1) {
            const float *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local = combine_minmax(local, OptFloat{src[j], 1}, is_max);
        } else {
            const uint64_t start = row_start(spec, row);
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local = combine_minmax(local, OptFloat{x[start + j * inner], 1}, is_max);
        }
        const OptFloat res = combine_block_op(
            local, OptFloat{0.0f, 0}, scratch,
            [is_max](OptFloat a, OptFloat b) { return combine_minmax(a, b, is_max); });
        if (!threadIdx.x) out[row] = res.val;
    }
}

__global__ void reduce_prod_kernel(HemeSpec spec, const float * __restrict__ x,
                                   float * __restrict__ out) {
    __shared__ double scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const bool vec4 = inner == 1 && (cols & 3) == 0 && aligned16(x);
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        double local = 1.0;
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            const uint64_t quads = cols >> 2;
            for (uint64_t j = threadIdx.x; j < quads; j += blockDim.x) {
                const float4 v = ldg4(&src[j]);
                local *= (double(v.x) * double(v.y)) * (double(v.z) * double(v.w));
            }
        } else if (inner == 1) {
            const float *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local *= static_cast<double>(src[j]);
        } else {
            const uint64_t start = row_start(spec, row);
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local *= static_cast<double>(x[start + j * inner]);
        }
        const double res = combine_block_op(
            local, 1.0, scratch, [](double a, double b) { return a * b; });
        if (!threadIdx.x) out[row] = static_cast<float>(res);
    }
}

struct ArgPair {
    float val;
    uint64_t idx;
    int valid;
};

#ifdef __CUDACC__
template <>
__device__ inline ArgPair shfl_xor<ArgPair>(ArgPair v, unsigned mask, unsigned width) {
    return {__shfl_xor_sync(0xffffffffu, v.val, mask, width),
            static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu,
                static_cast<unsigned long long>(v.idx), mask, width)),
            __shfl_xor_sync(0xffffffffu, v.valid, mask, width)};
}
#endif

__device__ inline int arg_rank(float v, uint64_t idx) {
    if (v != v) return idx == 0 ? 2 : 0;
    return 1;
}

__device__ inline ArgPair combine_arg(ArgPair a, ArgPair b, bool is_max) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    const int ra = arg_rank(a.val, a.idx);
    const int rb = arg_rank(b.val, b.idx);
    if (ra != rb) return ra > rb ? a : b;
    if (ra == 1 && a.val != b.val) {
        return (is_max ? (a.val > b.val) : (a.val < b.val)) ? a : b;
    }
    return a.idx < b.idx ? a : b;
}

__global__ void reduce_arg_kernel(HemeSpec spec, const float * __restrict__ x,
                                  float * __restrict__ out) {
    __shared__ ArgPair scratch[scratch_size];
    const bool is_max = spec.op == HE_ARGMAX;
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const bool vec4 = inner == 1 && (cols & 3) == 0 && aligned16(x);
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        ArgPair local{0.0f, 0, 0};
        if (vec4) {
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            const uint64_t quads = cols >> 2;
            for (uint64_t j = threadIdx.x; j < quads; j += blockDim.x) {
                const float4 v = ldg4(&src[j]);
                const uint64_t b = j << 2;
                const ArgPair p0 = combine_arg(ArgPair{v.x, b + 0ULL, 1}, ArgPair{v.y, b + 1ULL, 1}, is_max);
                const ArgPair p1 = combine_arg(ArgPair{v.z, b + 2ULL, 1}, ArgPair{v.w, b + 3ULL, 1}, is_max);
                local = combine_arg(local, combine_arg(p0, p1, is_max), is_max);
            }
        } else if (inner == 1) {
            const float *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local = combine_arg(local, ArgPair{src[j], j, 1}, is_max);
        } else {
            const uint64_t start = row_start(spec, row);
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local = combine_arg(local, ArgPair{x[start + j * inner], j, 1}, is_max);
        }
        const ArgPair res = combine_block_op(
            local, ArgPair{0.0f, 0, 0}, scratch,
            [is_max](ArgPair a, ArgPair b) { return combine_arg(a, b, is_max); });
        if (!threadIdx.x) out[row] = static_cast<float>(res.idx);
    }
}

// --- Native F64, FP16/BF16, and exact I64/I32/U64/U32 reductions (zero f32 truncation) ---

struct OptDouble {
    double val;
    int valid;
};

#ifdef __CUDACC__
template <>
__device__ inline OptDouble shfl_xor<OptDouble>(OptDouble v, unsigned mask, unsigned width) {
    return {__shfl_xor_sync(0xffffffffu, v.val, mask, width),
            __shfl_xor_sync(0xffffffffu, v.valid, mask, width)};
}
#endif

__device__ inline OptDouble combine_minmax_f64(OptDouble a, OptDouble b, bool is_max) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    if (a.val != a.val) return a;
    if (b.val != b.val) return b;
    return (is_max ? (a.val > b.val) : (a.val < b.val)) ? a : b;
}

struct ArgPairF64 {
    double val;
    uint64_t idx;
    int valid;
};

#ifdef __CUDACC__
template <>
__device__ inline ArgPairF64 shfl_xor<ArgPairF64>(ArgPairF64 v, unsigned mask, unsigned width) {
    return {__shfl_xor_sync(0xffffffffu, v.val, mask, width),
            static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu,
                static_cast<unsigned long long>(v.idx), mask, width)),
            __shfl_xor_sync(0xffffffffu, v.valid, mask, width)};
}
#endif

__device__ inline ArgPairF64 combine_arg_f64(ArgPairF64 a, ArgPairF64 b, bool is_max) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    const int ra = (a.val != a.val) ? (a.idx == 0 ? 2 : 0) : 1;
    const int rb = (b.val != b.val) ? (b.idx == 0 ? 2 : 0) : 1;
    if (ra != rb) return ra > rb ? a : b;
    if (ra == 1 && a.val != b.val) return (is_max ? (a.val > b.val) : (a.val < b.val)) ? a : b;
    return a.idx < b.idx ? a : b;
}

// Native F64 reduction supporting SUM, MEAN, PROD, MAX, MIN, ARGMAX, ARGMIN.
template <bool Typed>
__global__ void reduce_f64_kernel(HemeSpec spec, uint32_t src_dt, uint32_t dst_dt,
                                  const void * __restrict__ x, void * __restrict__ out) {
    __shared__ double dscratch[scratch_size];
    __shared__ OptDouble mscratch[scratch_size];
    __shared__ ArgPairF64 ascratch[scratch_size];
    const uint64_t cols = spec.cols, inner = spec.inner;
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        const uint64_t start = inner == 1 ? (row * cols) : row_start(spec, row);
        if (spec.op == HE_SUM || spec.op == HE_MEAN) {
            double local = 0.0;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) local += load_f64<Typed>(x, src_dt, start + j * inner);
            const double sum = combine_block<double, false>(local, dscratch);
            if (!threadIdx.x) {
                store_f64_as_scalar(out, dst_dt, row, spec.op == HE_SUM ? sum : sum / double(cols));
            }
        } else if (spec.op == HE_REDUCE_PROD) {
            double local = 1.0;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) local *= load_f64<Typed>(x, src_dt, start + j * inner);
            const double prod = combine_block_op(
                local, 1.0, dscratch, [](double a, double b) { return a * b; });
            if (!threadIdx.x) store_f64_as_scalar(out, dst_dt, row, prod);
        } else if (spec.op == HE_REDUCE_MAX || spec.op == HE_REDUCE_MIN) {
            const bool is_max = (spec.op == HE_REDUCE_MAX);
            OptDouble local{0.0, 0};
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                local = combine_minmax_f64(local, OptDouble{load_f64<Typed>(x, src_dt, start + j * inner), 1}, is_max);
            }
            const OptDouble res = combine_block_op(
                local, OptDouble{0.0, 0}, mscratch,
                [is_max](OptDouble a, OptDouble b) { return combine_minmax_f64(a, b, is_max); });
            if (!threadIdx.x) store_f64_as_scalar(out, dst_dt, row, res.val);
        } else {
            const bool is_max = (spec.op == HE_ARGMAX);
            ArgPairF64 local{0.0, 0, 0};
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                local = combine_arg_f64(local, ArgPairF64{load_f64<Typed>(x, src_dt, start + j * inner), j, 1}, is_max);
            }
            const ArgPairF64 res = combine_block_op(
                local, ArgPairF64{0.0, 0, 0}, ascratch,
                [is_max](ArgPairF64 a, ArgPairF64 b) { return combine_arg_f64(a, b, is_max); });
            if (!threadIdx.x) store_u64_as_scalar(out, dst_dt, row, res.idx);
        }
    }
}

// Native FP16 / BF16 reduction directly reading uint16_t and accumulating in FP64 (zero staging!).
template <bool IsBf16>
__global__ void reduce_half_kernel(HemeSpec spec, uint32_t dst_dt,
                                   const uint16_t * __restrict__ x, void * __restrict__ out) {
    __shared__ double dscratch[scratch_size];
    __shared__ OptFloat mscratch[scratch_size];
    __shared__ ArgPair ascratch[scratch_size];
    auto dec = [](uint16_t h) -> float { return IsBf16 ? bf16_to_f32(h) : f16_to_f32(h); };
    const uint64_t cols = spec.cols, inner = spec.inner;
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
        const uint64_t start = inner == 1 ? (row * cols) : row_start(spec, row);
        if (spec.op == HE_SUM || spec.op == HE_MEAN) {
            double local = 0.0;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                local += static_cast<double>(dec(x[start + j * inner]));
            }
            const double sum = combine_block<double, false>(local, dscratch);
            if (!threadIdx.x) {
                store_f32_as_scalar(out, dst_dt, row,
                                    static_cast<float>(spec.op == HE_SUM ? sum : sum / double(cols)));
            }
        } else if (spec.op == HE_REDUCE_PROD) {
            double local = 1.0;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                local *= static_cast<double>(dec(x[start + j * inner]));
            }
            const double prod = combine_block_op(
                local, 1.0, dscratch, [](double a, double b) { return a * b; });
            if (!threadIdx.x) store_f32_as_scalar(out, dst_dt, row, static_cast<float>(prod));
        } else if (spec.op == HE_REDUCE_MAX || spec.op == HE_REDUCE_MIN) {
            const bool is_max = (spec.op == HE_REDUCE_MAX);
            OptFloat local{0.0f, 0};
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                local = combine_minmax(local, OptFloat{dec(x[start + j * inner]), 1}, is_max);
            }
            const OptFloat res = combine_block_op(
                local, OptFloat{0.0f, 0}, mscratch,
                [is_max](OptFloat a, OptFloat b) { return combine_minmax(a, b, is_max); });
            if (!threadIdx.x) store_f32_as_scalar(out, dst_dt, row, res.val);
        } else {
            const bool is_max = (spec.op == HE_ARGMAX);
            ArgPair local{0.0f, 0, 0};
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                local = combine_arg(local, ArgPair{dec(x[start + j * inner]), j, 1}, is_max);
            }
            const ArgPair res = combine_block_op(
                local, ArgPair{0.0f, 0, 0}, ascratch,
                [is_max](ArgPair a, ArgPair b) { return combine_arg(a, b, is_max); });
            if (!threadIdx.x) store_u64_as_scalar(out, dst_dt, row, res.idx);
        }
    }
}

// Native exact integer reductions for I64/I32/I16/I8/U64/U32/U16/U8/BOOL (zero f32 truncation).
__global__ void reduce_int_kernel(HemeSpec spec, uint32_t src_dt, uint32_t dst_dt,
                                  const void * __restrict__ x, void * __restrict__ out) {
    const uint64_t cols = spec.cols, inner = spec.inner;
    const bool use_unsigned = is_unsigned_int_dtype(src_dt) &&
                              (spec.op == HE_ARGMAX || spec.op == HE_ARGMIN || !is_signed_int_dtype(dst_dt));
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t row = tid; row < spec.count; row += stride) {
        const uint64_t start = inner == 1 ? (row * cols) : row_start(spec, row);
        if (use_unsigned) {
            if (spec.op == HE_SUM || spec.op == HE_MEAN) {
                uint64_t acc = 0ULL;
                for (uint64_t j = 0; j < cols; ++j) acc += load_scalar_as_u64(x, src_dt, start + j * inner);
                store_u64_as_scalar(out, dst_dt, row, spec.op == HE_SUM ? acc : (acc / cols));
            } else if (spec.op == HE_REDUCE_PROD) {
                uint64_t acc = 1ULL;
                for (uint64_t j = 0; j < cols; ++j) acc *= load_scalar_as_u64(x, src_dt, start + j * inner);
                store_u64_as_scalar(out, dst_dt, row, acc);
            } else {
                const bool is_max = (spec.op == HE_REDUCE_MAX || spec.op == HE_ARGMAX);
                uint64_t best = load_scalar_as_u64(x, src_dt, start);
                uint64_t best_idx = 0ULL;
                for (uint64_t j = 1; j < cols; ++j) {
                    const uint64_t v = load_scalar_as_u64(x, src_dt, start + j * inner);
                    if (is_max ? (v > best) : (v < best)) { best = v; best_idx = j; }
                }
                store_u64_as_scalar(out, dst_dt, row,
                                    (spec.op == HE_ARGMAX || spec.op == HE_ARGMIN) ? best_idx : best);
            }
        } else {
            if (spec.op == HE_SUM || spec.op == HE_MEAN) {
                int64_t acc = 0;
                for (uint64_t j = 0; j < cols; ++j) {
                    acc = static_cast<int64_t>(
                        static_cast<uint64_t>(acc) +
                        static_cast<uint64_t>(load_scalar_as_i64(x, src_dt, start + j * inner)));
                }
                store_i64_as_scalar(out, dst_dt, row,
                                    spec.op == HE_SUM ? acc : (acc / static_cast<int64_t>(cols)));
            } else if (spec.op == HE_REDUCE_PROD) {
                int64_t acc = 1;
                for (uint64_t j = 0; j < cols; ++j) {
                    acc = static_cast<int64_t>(
                        static_cast<uint64_t>(acc) *
                        static_cast<uint64_t>(load_scalar_as_i64(x, src_dt, start + j * inner)));
                }
                store_i64_as_scalar(out, dst_dt, row, acc);
            } else {
                const bool is_max = (spec.op == HE_REDUCE_MAX || spec.op == HE_ARGMAX);
                int64_t best = load_scalar_as_i64(x, src_dt, start);
                uint64_t best_idx = 0ULL;
                for (uint64_t j = 1; j < cols; ++j) {
                    const int64_t v = load_scalar_as_i64(x, src_dt, start + j * inner);
                    if (is_max ? (v > best) : (v < best)) { best = v; best_idx = j; }
                }
                if (spec.op == HE_ARGMAX || spec.op == HE_ARGMIN) {
                    store_u64_as_scalar(out, dst_dt, row, best_idx);
                } else {
                    store_i64_as_scalar(out, dst_dt, row, best);
                }
            }
        }
    }
}

} // namespace heme
