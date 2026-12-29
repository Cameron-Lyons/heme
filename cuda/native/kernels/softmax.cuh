// Log-softmax, fused scale+mask+softmax, and softmax backward CUDA kernels.
#pragma once

#include "common.cuh"

namespace heme {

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

// Block-wide vec4 log-softmax / softmax / scale+mask+softmax for 256 < cols <= 2048.
// HasScaleMask=false compiles out scale/mask branches for lean register usage on plain softmax.
template <unsigned Quads, bool HasScaleMask>
__global__ void softmax_vec4_block_kernel(uint64_t rows, uint64_t quads,
                                          const float * __restrict__ x,
                                          const float * __restrict__ scale_ptr,
                                          const float * __restrict__ mask, uint64_t mask_rows,
                                          float * __restrict__ scaled_out,
                                          float * __restrict__ masked_out,
                                          float * __restrict__ log_out,
                                          float * __restrict__ exp_out) {
    __shared__ float scratch[scratch_size];
    const float4 * __restrict__ px = reinterpret_cast<const float4 *>(x);
    float4 * __restrict__ ol = log_out ? reinterpret_cast<float4 *>(log_out) : nullptr;
    float4 * __restrict__ oe = exp_out ? reinterpret_cast<float4 *>(exp_out) : nullptr;
    float sc = 1.0f;
    bool has_scale = false;
    const float4 *pm = nullptr;
    float4 *os = nullptr;
    float4 *om = nullptr;
    if constexpr (HasScaleMask) {
        sc = scale_ptr ? *scale_ptr : 1.0f;
        has_scale = scale_ptr != nullptr;
        pm = mask ? reinterpret_cast<const float4 *>(mask) : nullptr;
        os = scaled_out ? reinterpret_cast<float4 *>(scaled_out) : nullptr;
        om = masked_out ? reinterpret_cast<float4 *>(masked_out) : nullptr;
    } else {
        (void)scale_ptr;
        (void)mask;
        (void)mask_rows;
        (void)scaled_out;
        (void)masked_out;
    }

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        const float4 * __restrict__ rx = px + rbase;
        const uint64_t mbase = (HasScaleMask && pm) ? (row % mask_rows) * quads : 0;
        float4 vals[Quads]{};
        float4 exps[Quads]{};
        float local_max = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * blockDim.x;
            if (q < quads) {
                float4 v = ldg4(&rx[q]);
                if constexpr (HasScaleMask) {
                    if (has_scale) {
                        v = {v.x * sc, v.y * sc, v.z * sc, v.w * sc};
                        if (os) os[rbase + q] = v;
                    }
                    if (pm) {
                        const float4 m = ldg4(&pm[mbase + q]);
                        v = {v.x + m.x, v.y + m.y, v.z + m.z, v.w + m.w};
                        if (om) om[rbase + q] = v;
                    }
                }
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
        float4 * __restrict__ rl = ol ? ol + rbase : nullptr;
        float4 * __restrict__ re = oe ? oe + rbase : nullptr;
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
