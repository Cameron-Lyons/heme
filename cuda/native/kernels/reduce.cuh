#pragma once

#include "common.cuh"

namespace heme {

// --- Sum and mean reductions (4-way ILP FP32 double-single with exact double overflow fallback) ---

__global__ void reduce_kernel(HemeSpec spec, const float * __restrict__ x, float * __restrict__ out) {
    __shared__ DS scratch[scratch_size];
    __shared__ double dscratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const bool vec4 = inner == 1 && (cols & 3) == 0 && aligned16(x);
    for (uint64_t row = blockIdx.x; row < spec.count; row += gridDim.x) {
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

// Zero-barrier multi-warp contiguous float4 reduction with 4-way ILP DS accumulation.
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
        for (uint64_t j = part * blockDim.x + threadIdx.x; j < cols; j += stride) dlocal += src[j];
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
            DS sum = {0.0f, 0.0f};
            for (uint64_t j = 0; j < cols; ++j) sum = ds_add_f(sum, plane[j * inner + col]);
            double val = ds_to_double(sum);
            if (!isfinite(sum.hi)) {
                val = 0.0;
                for (uint64_t j = 0; j < cols; ++j) val += plane[j * inner + col];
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

// --- Log-softmax and fused softmax ---

template <unsigned Items>
__global__ void log_softmax_reg_kernel(HemeSpec spec, const float * __restrict__ x,
                                       float * __restrict__ log_out, float * __restrict__ exp_out) {
    __shared__ float scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t rows = spec.count / cols;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float *src = x + row * cols;
        float *ldst = log_out ? log_out + row * cols : nullptr;
        float *edst = exp_out ? exp_out + row * cols : nullptr;
        float vals[Items]{};
        float exps[Items]{};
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
                const float ev = fast_expf(centered);
                exps[k] = ev;
                local += ev;
            }
        }
        const float total = combine_block<float, false>(local, scratch);
        const float shift = logf(total);
        const float inv_total = 1.0f / total;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Items; ++k) {
            const uint64_t j = threadIdx.x + uint64_t(k) * blockDim.x;
            if (j < cols) {
                if (ldst) ldst[j] = vals[k] - shift;
                if (edst) edst[j] = exps[k] * inv_total;
            }
        }
    }
}

// Zero-barrier sub-warp/warp vectorized float4 log-softmax / softmax / scale+mask+softmax.
template <unsigned Quads, unsigned Width>
__global__ void softmax_vec4_warp_kernel(uint64_t rows, uint64_t quads,
                                         const float * __restrict__ x,
                                         const float * __restrict__ scale_ptr,
                                         const float * __restrict__ mask, uint64_t mask_rows,
                                         float * __restrict__ scaled_out,
                                         float * __restrict__ masked_out,
                                         float * __restrict__ log_out,
                                         float * __restrict__ exp_out) {
#ifndef __CUDACC__
    __shared__ float host_scratch[block_size];
#else
    float *host_scratch = nullptr;
#endif
    const float sc = scale_ptr ? *scale_ptr : 1.0f;
    const bool has_scale = scale_ptr != nullptr;
    const float4 *px = reinterpret_cast<const float4 *>(x);
    const float4 *pm = mask ? reinterpret_cast<const float4 *>(mask) : nullptr;
    float4 *os = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 *om = masked_out ? reinterpret_cast<float4 *>(masked_out) : nullptr;
    float4 *ol = log_out ? reinterpret_cast<float4 *>(log_out) : nullptr;
    float4 *oe = exp_out ? reinterpret_cast<float4 *>(exp_out) : nullptr;

    for (uint64_t base_row = uint64_t(blockIdx.x) * blockDim.y; base_row < rows;
         base_row += uint64_t(gridDim.x) * blockDim.y) {
        const uint64_t row = base_row + threadIdx.y;
        const bool active = row < rows;
        const uint64_t rbase = row * quads;
        const uint64_t mbase = (pm && active) ? (row % mask_rows) * quads : 0;

        float4 vals[Quads]{};
        float4 exps[Quads]{};
        float local_max = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * Width;
            if (active && q < quads) {
                float4 v = ldg4(&px[rbase + q]);
                if (has_scale) {
                    v = {v.x * sc, v.y * sc, v.z * sc, v.w * sc};
                    if (os) os[rbase + q] = v;
                }
                if (pm) {
                    const float4 m = ldg4(&pm[mbase + q]);
                    v = {v.x + m.x, v.y + m.y, v.z + m.z, v.w + m.w};
                    if (om) om[rbase + q] = v;
                }
                vals[k] = v;
                local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            } else {
                vals[k] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
            }
        }
        const float peak = combine_subwarp<float, true, Width>(local_max, host_scratch);
        float local_sum = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * Width;
            if (active && q < quads) {
                const float4 c = {vals[k].x - peak, vals[k].y - peak,
                                  vals[k].z - peak, vals[k].w - peak};
                vals[k] = c;
                const float4 e = {fast_expf(c.x), fast_expf(c.y),
                                  fast_expf(c.z), fast_expf(c.w)};
                exps[k] = e;
                local_sum += (e.x + e.y) + (e.z + e.w);
            }
        }
        const float total = combine_subwarp<float, false, Width>(local_sum, host_scratch);
        const float shift = ol ? logf(total) : 0.0f;
        const float inv_total = oe ? (1.0f / total) : 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * Width;
            if (active && q < quads) {
                if (ol) {
                    ol[rbase + q] = {vals[k].x - shift, vals[k].y - shift,
                                     vals[k].z - shift, vals[k].w - shift};
                }
                if (oe) {
                    oe[rbase + q] = {exps[k].x * inv_total, exps[k].y * inv_total,
                                     exps[k].z * inv_total, exps[k].w * inv_total};
                }
            }
        }
    }
}

// Lean branch-free block softmax for plain log_softmax / softmax (256 < cols <= 2048).
// Uses __restrict__, single fast_expf, and stcs4 on dual outputs to preserve L2 input residency.
template <unsigned Quads>
__global__ void softmax_plain_vec4_block_kernel(uint64_t rows, uint64_t quads,
                                                const float * __restrict__ x,
                                                float * __restrict__ log_out,
                                                float * __restrict__ exp_out) {
    __shared__ float scratch[scratch_size];
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    float4 * __restrict__ ol = log_out ? reinterpret_cast<float4 *>(log_out) : nullptr;
    float4 * __restrict__ oe = exp_out ? reinterpret_cast<float4 *>(exp_out) : nullptr;

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float4 * __restrict__ rx = px + row * quads;
        float4 vals[Quads]{};
        float4 exps[Quads]{};
        float local_max = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 v = ldg4(&rx[q]);
                vals[k] = v;
                local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
        }
        const float peak = combine_block<float, true>(local_max, scratch);
        float local_sum = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 c = {vals[k].x - peak, vals[k].y - peak,
                                  vals[k].z - peak, vals[k].w - peak};
                vals[k] = c;
                const float4 e = {fast_expf(c.x), fast_expf(c.y),
                                  fast_expf(c.z), fast_expf(c.w)};
                exps[k] = e;
                local_sum += (e.x + e.y) + (e.z + e.w);
            }
        }
        const float total = combine_block<float, false>(local_sum, scratch);
        const float shift = ol ? logf(total) : 0.0f;
        const float inv_total = oe ? (1.0f / total) : 0.0f;
        float4 * __restrict__ rl = ol ? ol + row * quads : nullptr;
        float4 * __restrict__ re = oe ? oe + row * quads : nullptr;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                if (rl) {
                    rl[q] = {vals[k].x - shift, vals[k].y - shift,
                             vals[k].z - shift, vals[k].w - shift};
                }
                if (re) {
                    re[q] = {exps[k].x * inv_total, exps[k].y * inv_total,
                             exps[k].z * inv_total, exps[k].w * inv_total};
                }
            }
        }
    }
}

// Block-wide scale + optional mask + softmax for 256 < cols <= 2048.
template <unsigned Quads>
__global__ void softmax_vec4_block_kernel(uint64_t rows, uint64_t quads,
                                          const float * __restrict__ x,
                                          const float * __restrict__ scale_ptr,
                                          const float * __restrict__ mask, uint64_t mask_rows,
                                          float * __restrict__ scaled_out,
                                          float * __restrict__ masked_out,
                                          float * __restrict__ log_out,
                                          float * __restrict__ exp_out) {
    __shared__ float scratch[scratch_size];
    const float sc = scale_ptr ? *scale_ptr : 1.0f;
    const bool has_scale = scale_ptr != nullptr;
    const float4 *px = reinterpret_cast<const float4 *>(x);
    const float4 *pm = mask ? reinterpret_cast<const float4 *>(mask) : nullptr;
    float4 *os = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
    float4 *om = masked_out ? reinterpret_cast<float4 *>(masked_out) : nullptr;
    float4 *ol = log_out ? reinterpret_cast<float4 *>(log_out) : nullptr;
    float4 *oe = exp_out ? reinterpret_cast<float4 *>(exp_out) : nullptr;

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        const uint64_t mbase = pm ? (row % mask_rows) * quads : 0;
        float4 vals[Quads]{};
        float4 exps[Quads]{};
        float local_max = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                float4 v = ldg4(&px[rbase + q]);
                if (has_scale) {
                    v = {v.x * sc, v.y * sc, v.z * sc, v.w * sc};
                    if (os) os[rbase + q] = v;
                }
                if (pm) {
                    const float4 m = ldg4(&pm[mbase + q]);
                    v = {v.x + m.x, v.y + m.y, v.z + m.z, v.w + m.w};
                    if (om) om[rbase + q] = v;
                }
                vals[k] = v;
                local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            } else {
                vals[k] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
            }
        }
        const float peak = combine_block<float, true>(local_max, scratch);
        float local_sum = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 c = {vals[k].x - peak, vals[k].y - peak,
                                  vals[k].z - peak, vals[k].w - peak};
                vals[k] = c;
                const float4 e = {fast_expf(c.x), fast_expf(c.y),
                                  fast_expf(c.z), fast_expf(c.w)};
                exps[k] = e;
                local_sum += (e.x + e.y) + (e.z + e.w);
            }
        }
        const float total = combine_block<float, false>(local_sum, scratch);
        const float shift = ol ? logf(total) : 0.0f;
        const float inv_total = oe ? (1.0f / total) : 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                if (ol) {
                    ol[rbase + q] = {vals[k].x - shift, vals[k].y - shift,
                                     vals[k].z - shift, vals[k].w - shift};
                }
                if (oe) {
                    oe[rbase + q] = {exps[k].x * inv_total, exps[k].y * inv_total,
                                     exps[k].z * inv_total, exps[k].w * inv_total};
                }
            }
        }
    }
}

// Zero-barrier warp softmax backward (+ optional trailing scalar scale):
// Computes dx = (d_p * p - p * sum(d_p * p)) * scale in one pass with zero expf calls.
template <unsigned Quads, unsigned Width>
__global__ void softmax_bwd_vec4_warp_kernel(uint64_t rows, uint64_t quads,
                                             const float * __restrict__ dp,
                                             const float * __restrict__ probs,
                                             const float * __restrict__ scale_ptr,
                                             float * __restrict__ out) {
#ifndef __CUDACC__
    __shared__ DS host_scratch[block_size];
#else
    DS *host_scratch = nullptr;
#endif
    const float sc = scale_ptr ? *scale_ptr : 1.0f;
    const float4 *pdp = reinterpret_cast<const float4 *>(dp);
    const float4 *pp = reinterpret_cast<const float4 *>(probs);
    float4 *po = reinterpret_cast<float4 *>(out);
    for (uint64_t base_row = uint64_t(blockIdx.x) * blockDim.y; base_row < rows;
         base_row += uint64_t(gridDim.x) * blockDim.y) {
        const uint64_t row = base_row + threadIdx.y;
        const bool active = row < rows;
        const uint64_t rbase = row * quads;
        float4 dlog[Quads]{};
        float4 pv[Quads]{};
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * Width;
            if (active && q < quads) {
                const float4 g = ldg4(&pdp[rbase + q]);
                const float4 p = ldg4(&pp[rbase + q]);
                const float4 gp = {g.x * p.x, g.y * p.y, g.z * p.z, g.w * p.w};
                dlog[k] = gp;
                pv[k] = p;
                s0 = ds_add_f(s0, gp.x);
                s1 = ds_add_f(s1, gp.y);
                s2 = ds_add_f(s2, gp.z);
                s3 = ds_add_f(s3, gp.w);
            }
        }
        const DS dot_ds = combine_subwarp<DS, false, Width>(
            ds_add(ds_add(s0, s1), ds_add(s2, s3)), host_scratch);
        const float dot = static_cast<float>(ds_to_double(dot_ds));
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * Width;
            if (active && q < quads) {
                po[rbase + q] = {
                    (dlog[k].x - pv[k].x * dot) * sc,
                    (dlog[k].y - pv[k].y * dot) * sc,
                    (dlog[k].z - pv[k].z * dot) * sc,
                    (dlog[k].w - pv[k].w * dot) * sc,
                };
            }
        }
    }
}

template <unsigned Quads>
__global__ void softmax_bwd_vec4_block_kernel(uint64_t rows, uint64_t quads,
                                              const float * __restrict__ dp,
                                              const float * __restrict__ probs,
                                              const float * __restrict__ scale_ptr,
                                              float * __restrict__ out) {
    __shared__ DS scratch[scratch_size];
    const float sc = scale_ptr ? *scale_ptr : 1.0f;
    const float4 *pdp = reinterpret_cast<const float4 *>(dp);
    const float4 *pp = reinterpret_cast<const float4 *>(probs);
    float4 *po = reinterpret_cast<float4 *>(out);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        float4 dlog[Quads]{};
        float4 pv[Quads]{};
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                const float4 g = ldg4(&pdp[rbase + q]);
                const float4 p = ldg4(&pp[rbase + q]);
                const float4 gp = {g.x * p.x, g.y * p.y, g.z * p.z, g.w * p.w};
                dlog[k] = gp;
                pv[k] = p;
                s0 = ds_add_f(s0, gp.x);
                s1 = ds_add_f(s1, gp.y);
                s2 = ds_add_f(s2, gp.z);
                s3 = ds_add_f(s3, gp.w);
            }
        }
        const DS dot_ds = combine_block<DS, false>(
            ds_add(ds_add(s0, s1), ds_add(s2, s3)), scratch);
        const float dot = static_cast<float>(ds_to_double(dot_ds));
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                po[rbase + q] = {
                    (dlog[k].x - pv[k].x * dot) * sc,
                    (dlog[k].y - pv[k].y * dot) * sc,
                    (dlog[k].z - pv[k].z * dot) * sc,
                    (dlog[k].w - pv[k].w * dot) * sc,
                };
            }
        }
    }
}

__global__ void log_softmax_kernel(HemeSpec spec, const float * __restrict__ x,
                                   float * __restrict__ out) {
    __shared__ float max_scratch[scratch_size];
    __shared__ DS sum_scratch[scratch_size];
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
            DS local = {0.0f, 0.0f};
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local = ds_add_f(local, fast_expf(src[j] - peak));
            const float shift =
                static_cast<float>(log(ds_to_double(combine_block<DS, false>(local, sum_scratch))));
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                dst[j] = (src[j] - peak) - shift;
        } else {
            const uint64_t start = row_start(spec, row);
            float local_max = -CUDART_INF_F;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local_max = fmaxf(local_max, x[start + j * inner]);
            const float peak = combine_block<float, true>(local_max, max_scratch);
            DS local = {0.0f, 0.0f};
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
                local = ds_add_f(local, fast_expf(x[start + j * inner] - peak));
            const float shift =
                static_cast<float>(log(ds_to_double(combine_block<DS, false>(local, sum_scratch))));
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                const uint64_t i = start + j * inner;
                out[i] = (x[i] - peak) - shift;
            }
        }
    }
}

} // namespace heme
