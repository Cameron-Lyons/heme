// Log-softmax, fused scale+mask+softmax, wide vec4 softmax, native FP16/BF16 softmax,
// fused cross-entropy rows, and softmax backward CUDA kernels.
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

// Log-softmax with an F64 input or output.
__global__ void log_softmax_f64_kernel(HemeSpec spec, uint32_t src_dt, uint32_t dst_dt,
                                       const void * __restrict__ x, void * __restrict__ out) {
    __shared__ double scratch[scratch_size];
    const uint64_t cols = spec.cols, inner = spec.inner, rows = spec.count / cols;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t start = row_start(spec, row);
        double peak = -static_cast<double>(CUDART_INF_F), sum = 0.0;
        for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
            peak = fmax(peak, load_scalar_as_f64(x, src_dt, start + j * inner));
        peak = combine_block<double, true>(peak, scratch);
        for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x)
            sum += exp(load_scalar_as_f64(x, src_dt, start + j * inner) - peak);
        const double shift = peak + log(combine_block<double, false>(sum, scratch));
        for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
            const uint64_t k = start + j * inner;
            store_f64_as_scalar(out, dst_dt, k, load_scalar_as_f64(x, src_dt, k) - shift);
        }
    }
}

// Vectorized float4 log-softmax / softmax / scale+mask+softmax shared by warp and block kernels.
// HasScaleMask=false compiles out scale/mask branches for lean register usage on plain softmax.
template <unsigned Quads, bool IsWarp, unsigned Width, bool HasScaleMask>
__device__ HEME_FORCEINLINE void softmax_vec4_impl(uint64_t rows, uint64_t quads,
                                                   const float * __restrict__ x,
                                                   const float * __restrict__ scale_ptr,
                                                   const float * __restrict__ mask,
                                                   uint64_t mask_rows,
                                                   float * __restrict__ scaled_out,
                                                   float * __restrict__ masked_out,
                                                   float * __restrict__ log_out,
                                                   float * __restrict__ exp_out,
                                                   float *scratch) {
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

    const uint64_t row_init = IsWarp ? uint64_t(blockIdx.x) * blockDim.y : uint64_t(blockIdx.x);
    const uint64_t row_step = IsWarp ? uint64_t(gridDim.x) * blockDim.y : uint64_t(gridDim.x);
    const uint64_t lane_stride = IsWarp ? uint64_t(Width) : uint64_t(blockDim.x);

    for (uint64_t base_row = row_init; base_row < rows; base_row += row_step) {
        const uint64_t row = IsWarp ? (base_row + threadIdx.y) : base_row;
        const bool active = IsWarp ? (row < rows) : true;
        const uint64_t rbase = row * quads;
        const uint64_t mbase = (HasScaleMask && pm && active) ? (row % mask_rows) * quads : 0;

        float4 vals[Quads]{};
        float4 exps[Quads]{};
        float local_max = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
            if (active && q < quads) {
                float4 v = ldg4(&px[rbase + q]);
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
        float peak;
        if constexpr (IsWarp) {
            peak = combine_subwarp<float, true, Width>(local_max, scratch);
        } else {
            peak = combine_block<float, true>(local_max, scratch);
        }
        float local_sum = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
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
        float total;
        if constexpr (IsWarp) {
            total = combine_subwarp<float, false, Width>(local_sum, scratch);
        } else {
            total = combine_block<float, false>(local_sum, scratch);
        }
        const float shift = ol ? logf(total) : 0.0f;
        const float inv_total = oe ? (1.0f / total) : 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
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
    softmax_vec4_impl<Quads, true, Width, true>(
        rows, quads, x, scale_ptr, mask, mask_rows,
        scaled_out, masked_out, log_out, exp_out, host_scratch);
}

// Block-wide vec4 log-softmax / softmax / scale+mask+softmax for 256 < cols <= 2048.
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
    softmax_vec4_impl<Quads, false, 0, HasScaleMask>(
        rows, quads, x, scale_ptr, mask, mask_rows,
        scaled_out, masked_out, log_out, exp_out, scratch);
}

// One step of an online softmax: `sum` is the sum of exp(v - peak) over the values so far, and
// `peak` is their maximum. A NaN makes `sum` NaN, also when it comes first.
__device__ HEME_FORCEINLINE void online_add(float v, float &peak, float &sum) {
    if (v > peak) {
        if (peak != -CUDART_INF_F) sum *= fast_expf(peak - v);
        peak = v;
    }
    if (peak != -CUDART_INF_F || isnan(v)) sum += fast_expf(v - peak);
}

__device__ HEME_FORCEINLINE void online_add(const float4 &v, float &peak, float &sum) {
    const float vm = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    if (vm > peak) {
        if (peak != -CUDART_INF_F) sum *= fast_expf(peak - vm);
        peak = vm;
    }
    if (peak != -CUDART_INF_F || isnan(v.x + v.y + v.z + v.w)) {
        sum += (fast_expf(v.x - peak) + fast_expf(v.y - peak)) +
               (fast_expf(v.z - peak) + fast_expf(v.w - peak));
    }
}

// A thread's `sum`, relative to the peak of the whole row.
__device__ HEME_FORCEINLINE float online_rescale(float sum, float peak, float row_peak) {
    return peak == -CUDART_INF_F ? sum : sum * fast_expf(peak - row_peak);
}

// Wide-row (cols > 2048, e.g. LLM vocab 32K..128K) float4 online 2-pass softmax / log-softmax.
__global__ void softmax_wide_vec4_kernel(uint64_t rows, uint64_t quads,
                                         const float * __restrict__ x,
                                         float * __restrict__ log_out,
                                         float * __restrict__ exp_out) {
    __shared__ float max_scratch[scratch_size];
    __shared__ float sum_scratch[scratch_size];
    const float4 *px = reinterpret_cast<const float4 *>(x);
    float4 *ol = log_out ? reinterpret_cast<float4 *>(log_out) : nullptr;
    float4 *oe = exp_out ? reinterpret_cast<float4 *>(exp_out) : nullptr;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t rbase = row * quads;
        // Pass 1: online max + scaled sum in a single HBM read!
        float m_loc = -CUDART_INF_F;
        float l_loc = 0.0f;
        for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
            const float4 v = ldg4(&px[rbase + q]);
            online_add(v, m_loc, l_loc);
        }
        const float peak = combine_block<float, true>(m_loc, max_scratch);
        const float total = combine_block<float, false>(online_rescale(l_loc, m_loc, peak), sum_scratch);
        const float shift = logf(total);
        const float inv_total = 1.0f / total;
        // Pass 2: write log_out and/or exp_out in one HBM read!
        for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
            const float4 v = ldg4(&px[rbase + q]);
            const float4 c = {v.x - peak, v.y - peak, v.z - peak, v.w - peak};
            if (ol) {
                ol[rbase + q] = {c.x - shift, c.y - shift, c.z - shift, c.w - shift};
            }
            if (oe) {
                oe[rbase + q] = {fast_expf(c.x) * inv_total, fast_expf(c.y) * inv_total,
                                 fast_expf(c.z) * inv_total, fast_expf(c.w) * inv_total};
            }
        }
    }
}

// Native FP16 / BF16 online 2-pass softmax & log_softmax (FP32 accumulation, 64-bit vectorized).
template <bool IsBf16>
__global__ void softmax_half_kernel(uint64_t rows, uint64_t cols,
                                    const uint16_t * __restrict__ x,
                                    uint16_t * __restrict__ log_out,
                                    uint16_t * __restrict__ exp_out) {
    __shared__ float max_scratch[scratch_size];
    __shared__ float sum_scratch[scratch_size];
    const bool vec4 = (cols & 3ULL) == 0ULL && aligned8(x) &&
                      (!log_out || aligned8(log_out)) && (!exp_out || aligned8(exp_out));
    const uint64_t quads = cols >> 2;
    auto dec1 = [](uint16_t h) -> float { return IsBf16 ? bf16_to_f32(h) : f16_to_f32(h); };
    auto enc1 = [](float v) -> uint16_t { return IsBf16 ? f32_to_bf16_rne(v) : f32_to_f16_rne(v); };

    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        float m_loc = -CUDART_INF_F;
        float l_loc = 0.0f;
        if (vec4) {
            const uint64_t *px = reinterpret_cast<const uint64_t *>(x) + row * quads;
            for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
                const float4 v = unpack4_f16_bf16<IsBf16>(ldg_u64(&px[q]));
                online_add(v, m_loc, l_loc);
            }
        } else {
            const uint16_t *src = x + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                online_add(dec1(src[j]), m_loc, l_loc);
            }
        }
        const float peak = combine_block<float, true>(m_loc, max_scratch);
        const float total = combine_block<float, false>(online_rescale(l_loc, m_loc, peak), sum_scratch);
        const float shift = logf(total);
        const float inv_total = 1.0f / total;
        if (vec4) {
            const uint64_t *px = reinterpret_cast<const uint64_t *>(x) + row * quads;
            uint64_t *ol = log_out ? (reinterpret_cast<uint64_t *>(log_out) + row * quads) : nullptr;
            uint64_t *oe = exp_out ? (reinterpret_cast<uint64_t *>(exp_out) + row * quads) : nullptr;
            for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
                const float4 v = unpack4_f16_bf16<IsBf16>(ldg_u64(&px[q]));
                const float4 c = {v.x - peak, v.y - peak, v.z - peak, v.w - peak};
                if (ol) {
                    ol[q] = pack4_f16_bf16<IsBf16>(
                        {c.x - shift, c.y - shift, c.z - shift, c.w - shift});
                }
                if (oe) {
                    oe[q] = pack4_f16_bf16<IsBf16>(
                        {fast_expf(c.x) * inv_total, fast_expf(c.y) * inv_total,
                         fast_expf(c.z) * inv_total, fast_expf(c.w) * inv_total});
                }
            }
        } else {
            const uint16_t *src = x + row * cols;
            uint16_t *ol = log_out ? (log_out + row * cols) : nullptr;
            uint16_t *oe = exp_out ? (exp_out + row * cols) : nullptr;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                const float c = dec1(src[j]) - peak;
                if (ol) ol[j] = enc1(c - shift);
                if (oe) oe[j] = enc1(fast_expf(c) * inv_total);
            }
        }
    }
}

// Fused Cross-Entropy rows: computes row_scores[r] = sum_c(log_softmax(logits)[r, c] * target[r, c])
// in 2 streaming passes (no [rows, cols] weighted buffer materialization!), optionally writing
// log_out if live for backward.
__global__ void cross_entropy_rows_kernel(uint64_t rows, uint64_t cols,
                                          const float * __restrict__ logits,
                                          const float * __restrict__ target,
                                          float * __restrict__ log_out,
                                          float * __restrict__ scores_out) {
    __shared__ float max_scratch[scratch_size];
    __shared__ float sum_scratch[scratch_size];
    __shared__ double dscratch[scratch_size];
    const bool vec4 = (cols & 3ULL) == 0ULL && aligned16(logits) && aligned16(target) &&
                      (!log_out || aligned16(log_out));
    const uint64_t quads = cols >> 2;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        float m_loc = -CUDART_INF_F;
        float l_loc = 0.0f;
        if (vec4) {
            const float4 *px = reinterpret_cast<const float4 *>(logits) + row * quads;
            for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
                const float4 v = ldg4(&px[q]);
                online_add(v, m_loc, l_loc);
            }
        } else {
            const float *px = logits + row * cols;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                online_add(px[j], m_loc, l_loc);
            }
        }
        const float peak = combine_block<float, true>(m_loc, max_scratch);
        const float total = combine_block<float, false>(online_rescale(l_loc, m_loc, peak), sum_scratch);
        const float shift = logf(total);

        double acc = 0.0;
        if (vec4) {
            const float4 *px = reinterpret_cast<const float4 *>(logits) + row * quads;
            const float4 *pt = reinterpret_cast<const float4 *>(target) + row * quads;
            float4 *ol = log_out ? (reinterpret_cast<float4 *>(log_out) + row * quads) : nullptr;
            for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
                const float4 v = ldg4(&px[q]);
                const float4 t = ldg4(&pt[q]);
                const float4 lp = {(v.x - peak) - shift, (v.y - peak) - shift,
                                   (v.z - peak) - shift, (v.w - peak) - shift};
                if (ol) ol[q] = lp;
                acc += (double(lp.x * t.x) + double(lp.y * t.y)) +
                       (double(lp.z * t.z) + double(lp.w * t.w));
            }
        } else {
            const float *px = logits + row * cols;
            const float *pt = target + row * cols;
            float *ol = log_out ? (log_out + row * cols) : nullptr;
            for (uint64_t j = threadIdx.x; j < cols; j += blockDim.x) {
                const float lp = (px[j] - peak) - shift;
                if (ol) ol[j] = lp;
                acc += double(lp * pt[j]);
            }
        }
        const double row_sum = combine_block<double, false>(acc, dscratch);
        if (threadIdx.x == 0) scores_out[row] = static_cast<float>(row_sum);
    }
}

// Softmax backward (+ optional trailing scalar scale) shared by warp and block kernels:
// Computes dx = (d_p * p - p * sum(d_p * p)) * scale in one pass with zero expf calls.
template <unsigned Quads, bool IsWarp, unsigned Width>
__device__ HEME_FORCEINLINE void softmax_bwd_vec4_impl(uint64_t rows, uint64_t quads,
                                                       const float * __restrict__ dp,
                                                       const float * __restrict__ probs,
                                                       const float * __restrict__ scale_ptr,
                                                       float * __restrict__ out,
                                                       DS *scratch) {
    const float sc = scale_ptr ? *scale_ptr : 1.0f;
    const float4 *pdp = reinterpret_cast<const float4 *>(dp);
    const float4 *pp = reinterpret_cast<const float4 *>(probs);
    float4 *po = reinterpret_cast<float4 *>(out);

    const uint64_t row_init = IsWarp ? uint64_t(blockIdx.x) * blockDim.y : uint64_t(blockIdx.x);
    const uint64_t row_step = IsWarp ? uint64_t(gridDim.x) * blockDim.y : uint64_t(gridDim.x);
    const uint64_t lane_stride = IsWarp ? uint64_t(Width) : uint64_t(blockDim.x);

    for (uint64_t base_row = row_init; base_row < rows; base_row += row_step) {
        const uint64_t row = IsWarp ? (base_row + threadIdx.y) : base_row;
        const bool active = IsWarp ? (row < rows) : true;
        const uint64_t rbase = row * quads;
        float4 dlog[Quads]{};
        float4 pv[Quads]{};
        DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f}, s3 = {0.0f, 0.0f};
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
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
        const DS local = ds_add(ds_add(s0, s1), ds_add(s2, s3));
        DS dot_ds;
        if constexpr (IsWarp) {
            dot_ds = combine_subwarp<DS, false, Width>(local, scratch);
        } else {
            dot_ds = combine_block<DS, false>(local, scratch);
        }
        const float dot = static_cast<float>(ds_to_double(dot_ds));
#ifdef __CUDACC__
#pragma unroll
#endif
        for (unsigned k = 0; k < Quads; ++k) {
            const uint64_t q = threadIdx.x + uint64_t(k) * lane_stride;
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
    softmax_bwd_vec4_impl<Quads, true, Width>(rows, quads, dp, probs, scale_ptr, out, host_scratch);
}

template <unsigned Quads>
__global__ void softmax_bwd_vec4_block_kernel(uint64_t rows, uint64_t quads,
                                              const float * __restrict__ dp,
                                              const float * __restrict__ probs,
                                              const float * __restrict__ scale_ptr,
                                              float * __restrict__ out) {
    __shared__ DS scratch[scratch_size];
    softmax_bwd_vec4_impl<Quads, false, 0>(rows, quads, dp, probs, scale_ptr, out, scratch);
}

__global__ void log_softmax_kernel(HemeSpec spec, const float * __restrict__ x,
                                   float * __restrict__ out) {
    __shared__ float max_scratch[scratch_size];
    __shared__ DS sum_scratch[scratch_size];
    __shared__ double dsum_scratch[scratch_size];
    const uint64_t cols = spec.cols;
    const uint64_t inner = spec.inner;
    const uint64_t rows = spec.count / cols;
    const bool vec4 = inner == 1 && (cols & 3ULL) == 0ULL && aligned16(x) && aligned16(out);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (vec4) {
            const uint64_t quads = cols >> 2;
            const float4 *src = reinterpret_cast<const float4 *>(x + row * cols);
            float4 *dst = reinterpret_cast<float4 *>(out + row * cols);
            float local_max = -CUDART_INF_F;
            for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
                const float4 v = ldg4(&src[q]);
                local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
            const float peak = combine_block<float, true>(local_max, max_scratch);
            double sum_d = 0.0;
            if constexpr (fast_fp64_arch) {
                double loc = 0.0;
                for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
                    const float4 v = ldg4(&src[q]);
                    loc += (double(fast_expf(v.x - peak)) + double(fast_expf(v.y - peak))) +
                           (double(fast_expf(v.z - peak)) + double(fast_expf(v.w - peak)));
                }
                sum_d = combine_block<double, false>(loc, dsum_scratch);
            } else {
                DS s0 = {0.0f, 0.0f}, s1 = {0.0f, 0.0f};
                for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
                    const float4 v = ldg4(&src[q]);
                    s0 = ds_add_f(ds_add_f(s0, fast_expf(v.x - peak)), fast_expf(v.y - peak));
                    s1 = ds_add_f(ds_add_f(s1, fast_expf(v.z - peak)), fast_expf(v.w - peak));
                }
                sum_d = ds_to_double(combine_block<DS, false>(ds_add(s0, s1), sum_scratch));
            }
            const float shift = static_cast<float>(log(sum_d));
            for (uint64_t q = threadIdx.x; q < quads; q += blockDim.x) {
                const float4 v = ldg4(&src[q]);
                dst[q] = {(v.x - peak) - shift, (v.y - peak) - shift,
                          (v.z - peak) - shift, (v.w - peak) - shift};
            }
        } else if (inner == 1) {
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
