// Register-tiled & WMMA FlashAttention forward/backward (Dh = 32, 64, 128, 256; MHA & GQA;
// sliding-window causal; Philox dropout; varlen cu_seqlens) and PagedAttention decode kernels.
#pragma once

#include "common.cuh"
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <mma.h>
#endif

namespace heme {

// --- FlashAttention Forward (Dh = 32, 64: full tile; Dh = 128, 256: Dtile=64 sub-tiling) ---

// Register-tiled FlashAttention forward kernel supporting MHA and GQA (`Hq % Hkv == 0`).
// Interleaved=true consumes/produces [B, T, H, Dh] directly; Interleaved=false uses [B, H, T, Dh].
// Uses Dh sub-tiling (Dtile=64, R=2 for Dh==128, R=1 for Dh==256) so shared memory stays <= 16 KB
// and register pressure stays spill-free across sm_75..sm_120.
// Supports optional explicit mask, causal/sliding-window mask, and Philox attention dropout.
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_fwd_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    float * __restrict__ O, float * __restrict__ LSE = nullptr,
    int32_t window_size = 0, bool causal = false,
    float dropout_p = 0.0f, uint64_t dropout_seed = 0) {
    static constexpr uint32_t R = (Dh == 256) ? 1 : ((Dh == 128) ? 2 : 4);
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Br = R * Warps;
    static constexpr uint32_t Bc = 32;
    static constexpr uint32_t Dtile = (Dh >= 128) ? 64 : Dh;
    static constexpr uint32_t Dchunks = Dh / Dtile;
    static constexpr uint32_t KStride = Bc + 1;
    static constexpr uint32_t VStride = Dtile + 1;
    static constexpr uint32_t KVFloats =
        (Dtile * KStride) > (Bc * VStride) ? (Dtile * KStride) : (Bc * VStride);

    __shared__ float sQ[Br][Dh + 1];
    __shared__ float sKV[KVFloats];
    __shared__ float sP[Br][KStride];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
    __shared__ int host_iscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
    int *host_iscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
    const uint32_t k_offset = (Tk >= Tq) ? (Tk - Tq) : 0u;
    const float drop_scale = (dropout_p > 0.0f && dropout_p < 1.0f) ? (1.0f / (1.0f - dropout_p)) : 1.0f;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < Hq; h += gridDim.y) {
            const uint32_t h_kv = h / group;
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;
            const uint64_t q_head_base = Interleaved
                ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                : (uint64_t(b) * Hq + h) * Tq * Dh;
            const uint32_t bh_tq = (b * Hq + h) * Tq;

            for (uint32_t q_base = blockIdx.x * Br; q_base < Tq; q_base += gridDim.x * Br) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t lr = ty * R + r;
                    const uint32_t qr = q_base + lr;
                    if (qr < Tq) {
                        const float *pq = Q + q_head_base + uint64_t(qr) * q_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = tx; d < Dh; d += 32) sQ[lr][d] = pq[d] * scale;
                    }
                }
                __syncthreads();

                float acc[R][Dh / 32];
                float m_i[R], l_i[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    m_i[r] = -CUDART_INF_F;
                    l_i[r] = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) acc[r][c] = 0.0f;
                }

                const uint32_t q_max_pos =
                    ((q_base + Br - 1u) < Tq ? (q_base + Br - 1u) : (Tq - 1u)) + k_offset;
                const uint32_t q_min_pos = q_base + k_offset;

                for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                    if (causal && k0 > q_max_pos) break;
                    if (window_size > 0 && k0 + Bc <= q_min_pos &&
                        (q_min_pos - (k0 + Bc - 1u)) >= static_cast<uint32_t>(window_size)) {
                        continue;
                    }
                    if (mask) {
                        const uint32_t k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t qr = q_base + ty * R + r;
                                if (qr < Tq) {
                                    const uint32_t mr = (bh_tq + qr) % mask_rows;
                                    if (mask[uint64_t(mr) * Tk + k_col] != -CUDART_INF_F) any_w = true;
                                }
                            }
                        }
                        const bool w_active = warp_any(any_w, host_iscratch);
                        if (tx == 0) sP[ty][0] = w_active ? 1.0f : 0.0f;
                        __syncthreads();
                        const bool tile_active =
                            (sP[0][0] + sP[1][0] + sP[2][0] + sP[3][0]) > 0.0f;
                        __syncthreads();
                        if (!tile_active) continue;
                    }

                    // 1) Compute S = Q @ K^T in Dtile sub-tiles reusing sKV.
                    float s[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) s[r] = 0.0f;
                    const uint32_t k_col = k0 + tx;

                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                            const uint32_t k_idx = k0 + kr;
                            if (k_idx < Tk) {
                                const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) {
                                    sKV[d * KStride + kr] = pk[d];
                                }
                            } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) {
                                    sKV[d * KStride + kr] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();

                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t d = 0; d < Dtile; ++d) {
                                const float kv = sKV[d * KStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    s[r] = fmaf(sQ[ty * R + r][d_off + d], kv, s[r]);
                                }
                            }
                        }
                        __syncthreads();
                    }

                    // 2) Online softmax update into sP[Br][Bc].
                    float alpha[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const uint32_t qr = q_base + lr;
                        float sv = -CUDART_INF_F;
                        if (qr < Tq && k_col < Tk) {
                            const uint32_t q_pos = qr + k_offset;
                            bool allowed = true;
                            if (causal && k_col > q_pos) allowed = false;
                            if (window_size > 0) {
                                const uint32_t ws = static_cast<uint32_t>(window_size);
                                if (k_col + ws <= q_pos) allowed = false;
                                if (!causal && q_pos + ws <= k_col) allowed = false;
                            }
                            if (allowed) {
                                const float mv =
                                    mask ? mask[uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col] : 0.0f;
                                sv = (mv != -CUDART_INF_F) ? (s[r] + mv) : -CUDART_INF_F;
                            }
                        }
                        const float tmax = combine_subwarp<float, true, warp_size>(sv, host_fscratch);
                        const float m_new = fmaxf(m_i[r], tmax);
                        const float al = (m_i[r] == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                             ? 0.0f
                                             : fast_expf(m_i[r] - m_new);
                        float pv = (sv == -CUDART_INF_F)
                                       ? 0.0f
                                       : fast_expf(sv - m_new);
                        const float lsum =
                            combine_subwarp<float, false, warp_size>(pv, host_fscratch);
                        if (dropout_p > 0.0f && qr < Tq && k_col < Tk && pv != 0.0f) {
                            const uint64_t subseq = uint64_t(b) * Hq + h;
                            const float u = philox_uniform(dropout_seed, subseq,
                                                           uint64_t(qr) * Tk + k_col);
                            pv = (u < dropout_p) ? 0.0f : (pv * drop_scale);
                        }
                        l_i[r] = l_i[r] * al + lsum;
                        m_i[r] = m_new;
                        alpha[r] = al;
                        sP[lr][tx] = pv;
                    }
                    __syncthreads();

                    // Rescale accumulators before adding current tile's P @ V.
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < R; ++r) acc[r][c] *= alpha[r];
                    }

                    // 3) Compute O += P @ V in Dtile sub-tiles reusing sKV.
                    const uint32_t k_end = (Tk - k0) < Bc ? (Tk - k0) : Bc;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                            const uint32_t k_idx = k0 + kr;
                            if (k_idx < Tk) {
                                const float *pv = V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) {
                                    sKV[kr * VStride + d] = pv[d];
                                }
                            } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) {
                                    sKV[kr * VStride + d] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();

#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dtile / 32; ++c) {
                            const uint32_t d_local = tx + c * 32;
                            const uint32_t c_reg = dc * (Dtile / 32) + c;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t k = 0; k < k_end; ++k) {
                                const float vv = sKV[k * VStride + d_local];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    acc[r][c_reg] = fmaf(sP[ty * R + r][k], vv, acc[r][c_reg]);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t qr = q_base + ty * R + r;
                    if (qr < Tq) {
                        const float inv_l = (l_i[r] == 0.0f) ? 0.0f : (1.0f / l_i[r]);
                        float *po = O + q_head_base + uint64_t(qr) * q_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dh / 32; ++c) po[tx + c * 32] = acc[r][c] * inv_l;
                        if (LSE && tx == 0) {
                            LSE[bh_tq + qr] = (l_i[r] == 0.0f) ? -CUDART_INF_F : (m_i[r] + logf(l_i[r]));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- FlashAttention Backward: Pass 1 (dQ + D_i + optional LSE_i recomputation) ---

// Tiled FlashAttention backward dQ kernel (zero O(T^2) storage, zero atomics, zero spills).
// Computes D_i = sum_d dO[i,d] * O[i,d] (written to D_out if non-null), computes or loads LSE_i
// (recomputing online softmax if lse_in == nullptr and storing to lse_out if non-null), and
// accumulates dQ = dS @ K in registers using Dh sub-tiling (Dtile=64) for Dh==128.
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_bwd_dq_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ O, const float * __restrict__ dO,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    const float * __restrict__ lse_in,
    float * __restrict__ dQ, float * __restrict__ lse_out, float * __restrict__ D_out) {
    static constexpr uint32_t R = (Dh == 256) ? 1 : ((Dh == 128) ? 2 : 4);
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Br = R * Warps;
    static constexpr uint32_t Bc = 32;
    static constexpr uint32_t Dtile = (Dh >= 128) ? 64 : Dh;
    static constexpr uint32_t Dchunks = Dh / Dtile;
    static constexpr uint32_t KStride = Bc + 1;
    static constexpr uint32_t VStride = Dtile + 1;
    static constexpr uint32_t KVFloats =
        (Dtile * KStride) > (Bc * VStride) ? (Dtile * KStride) : (Bc * VStride);

    __shared__ float sQ[Br][Dh + 1];
    __shared__ float sdO[Br][Dh + 1];
    __shared__ float sKV[KVFloats];
    __shared__ float sDS[Br][KStride];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
    __shared__ int host_iscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
    int *host_iscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < Hq; h += gridDim.y) {
            const uint32_t h_kv = h / group;
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;
            const uint64_t q_head_base = Interleaved
                ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                : (uint64_t(b) * Hq + h) * Tq * Dh;
            const uint32_t bh_tq = (b * Hq + h) * Tq;

            for (uint32_t q_base = blockIdx.x * Br; q_base < Tq; q_base += gridDim.x * Br) {
                // Load Q*scale, dO, and compute D_i = dot(dO_i, O_i).
                float D_i[R];
                float lse_i[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t lr = ty * R + r;
                    const uint32_t qr = q_base + lr;
                    float dot = 0.0f;
                    if (qr < Tq) {
                        const float *pq = Q + q_head_base + uint64_t(qr) * q_row_stride;
                        const float *po = O + q_head_base + uint64_t(qr) * q_row_stride;
                        const float *pdo = dO + q_head_base + uint64_t(qr) * q_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = tx; d < Dh; d += 32) {
                            const float dov = pdo[d];
                            sQ[lr][d] = pq[d] * scale;
                            sdO[lr][d] = dov;
                            dot = fmaf(dov, po[d], dot);
                        }
                    }
                    D_i[r] = combine_subwarp<float, false, warp_size>(dot, host_fscratch);
                    if (qr < Tq) {
                        if (D_out && tx == 0) D_out[bh_tq + qr] = D_i[r];
                        lse_i[r] = lse_in ? lse_in[bh_tq + qr] : -CUDART_INF_F;
                    } else {
                        lse_i[r] = -CUDART_INF_F;
                    }
                }
                __syncthreads();

                // Optional on-the-fly LSE recomputation if lse_in was not saved by forward.
                if (!lse_in) {
                    float m_i[R], l_i[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) {
                        m_i[r] = -CUDART_INF_F;
                        l_i[r] = 0.0f;
                    }
                    for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                        const uint32_t k_col = k0 + tx;
                        float s[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < R; ++r) s[r] = 0.0f;
                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) sKV[d * KStride + kr] = pk[d];
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) sKV[d * KStride + kr] = 0.0f;
                                }
                            }
                            __syncthreads();
                            if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                                for (uint32_t d = 0; d < Dtile; ++d) {
                                    const float kv = sKV[d * KStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t r = 0; r < R; ++r) {
                                        s[r] = fmaf(sQ[ty * R + r][d_off + d], kv, s[r]);
                                    }
                                }
                            }
                            __syncthreads();
                        }
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < R; ++r) {
                            const uint32_t qr = q_base + ty * R + r;
                            float sv = -CUDART_INF_F;
                            if (qr < Tq && k_col < Tk) {
                                const float mv =
                                    mask ? mask[uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col] : 0.0f;
                                sv = (mv != -CUDART_INF_F) ? (s[r] + mv) : -CUDART_INF_F;
                            }
                            const float tmax = combine_subwarp<float, true, warp_size>(sv, host_fscratch);
                            const float m_new = fmaxf(m_i[r], tmax);
                            const float al = (m_i[r] == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                                 ? 0.0f
                                                 : fast_expf(m_i[r] - m_new);
                            const float pv = (sv == -CUDART_INF_F)
                                                 ? 0.0f
                                                 : fast_expf(sv - m_new);
                            const float lsum = combine_subwarp<float, false, warp_size>(pv, host_fscratch);
                            l_i[r] = l_i[r] * al + lsum;
                            m_i[r] = m_new;
                        }
                    }
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t qr = q_base + ty * R + r;
                        lse_i[r] = (l_i[r] == 0.0f) ? -CUDART_INF_F : (m_i[r] + logf(l_i[r]));
                        if (lse_out && qr < Tq && tx == 0) lse_out[bh_tq + qr] = lse_i[r];
                    }
                }

                float acc_dq[R][Dh / 32];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) acc_dq[r][c] = 0.0f;
                }

                // Tiled backward sweep over K, V to accumulate dQ = dS @ K.
                for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                    if (mask) {
                        const uint32_t k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t qr = q_base + ty * R + r;
                                if (qr < Tq) {
                                    const uint32_t mr = (bh_tq + qr) % mask_rows;
                                    if (mask[uint64_t(mr) * Tk + k_col] != -CUDART_INF_F) any_w = true;
                                }
                            }
                        }
                        const bool w_active = warp_any(any_w, host_iscratch);
                        if (tx == 0) sDS[ty][0] = w_active ? 1.0f : 0.0f;
                        __syncthreads();
                        const bool tile_active =
                            (sDS[0][0] + sDS[1][0] + sDS[2][0] + sDS[3][0]) > 0.0f;
                        __syncthreads();
                        if (!tile_active) continue;
                    }

                    const uint32_t k_col = k0 + tx;
                    float s[R];
                    float dp[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) {
                        s[r] = 0.0f;
                        dp[r] = 0.0f;
                    }

                    // 1) Recompute S = Q*scale @ K^T.
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                            const uint32_t k_idx = k0 + kr;
                            if (k_idx < Tk) {
                                const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) sKV[d * KStride + kr] = pk[d];
                            } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) sKV[d * KStride + kr] = 0.0f;
                            }
                        }
                        __syncthreads();
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t d = 0; d < Dtile; ++d) {
                                const float kv = sKV[d * KStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    s[r] = fmaf(sQ[ty * R + r][d_off + d], kv, s[r]);
                                }
                            }
                        }
                        __syncthreads();
                    }

                    // 2) Compute dP = dO @ V^T.
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                            const uint32_t k_idx = k0 + kr;
                            if (k_idx < Tk) {
                                const float *pv = V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) sKV[d * KStride + kr] = pv[d];
                            } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) sKV[d * KStride + kr] = 0.0f;
                            }
                        }
                        __syncthreads();
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t d = 0; d < Dtile; ++d) {
                                const float vv = sKV[d * KStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    dp[r] = fmaf(sdO[ty * R + r][d_off + d], vv, dp[r]);
                                }
                            }
                        }
                        __syncthreads();
                    }

                    // 3) Form dS = P * (dP - D) * scale into sDS[Br][Bc].
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const uint32_t qr = q_base + lr;
                        float dsv = 0.0f;
                        if (qr < Tq && k_col < Tk && lse_i[r] != -CUDART_INF_F) {
                            const float mv =
                                mask ? mask[uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col] : 0.0f;
                            if (mv != -CUDART_INF_F) {
                                const float pv = fast_expf((s[r] + mv) - lse_i[r]);
                                dsv = pv * (dp[r] - D_i[r]) * scale;
                            }
                        }
                        sDS[lr][tx] = dsv;
                    }
                    __syncthreads();

                    // 4) Accumulate dQ += dS @ K in Dtile sub-tiles reusing sKV as [Bc][Dtile+1].
                    const uint32_t k_end = (Tk - k0) < Bc ? (Tk - k0) : Bc;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                            const uint32_t k_idx = k0 + kr;
                            if (k_idx < Tk) {
                                const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) {
                                    sKV[kr * VStride + d] = pk[d];
                                }
                            } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32) {
                                    sKV[kr * VStride + d] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();

#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dtile / 32; ++c) {
                            const uint32_t d_local = tx + c * 32;
                            const uint32_t c_reg = dc * (Dtile / 32) + c;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t k = 0; k < k_end; ++k) {
                                const float kv = sKV[k * VStride + d_local];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    acc_dq[r][c_reg] = fmaf(sDS[ty * R + r][k], kv, acc_dq[r][c_reg]);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t qr = q_base + ty * R + r;
                    if (qr < Tq) {
                        float *pdq = dQ + q_head_base + uint64_t(qr) * q_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dh / 32; ++c) pdq[tx + c * 32] = acc_dq[r][c];
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- FlashAttention Backward: Pass 2 (dK & dV with zero atomics for MHA & GQA) ---

// Tiled FlashAttention backward dK/dV kernel (grid = (ceil(Tk/Bc), Hkv, B), block = (32, 4)).
// Loops over all `group = Hq / Hkv` query heads sharing `h_kv`, accumulating dK and dV
// in registers with zero atomics and zero O(T^2) storage.
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_bwd_dkv_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ dO, const float * __restrict__ lse, const float * __restrict__ D,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    float * __restrict__ dK, float * __restrict__ dV) {
    static constexpr uint32_t Kc = (Dh == 256) ? 1 : ((Dh == 128) ? 2 : 4);
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Bc = Kc * Warps;
    static constexpr uint32_t Br = 32;
    static constexpr uint32_t Dtile = (Dh >= 128) ? 64 : Dh;
    static constexpr uint32_t Dchunks = Dh / Dtile;
    static constexpr uint32_t QStride = Br + 1;
    static constexpr uint32_t QRowStride = Dtile + 1;
    static constexpr uint32_t QTileFloats =
        (Dtile * QStride) > (Br * QRowStride) ? (Dtile * QStride) : (Br * QRowStride);

    __shared__ float sK[Bc][Dh + 1];
    __shared__ float sV[Bc][Dh + 1];
    __shared__ float sBuf[QTileFloats];
    __shared__ float sP[Bc][QStride];
    __shared__ float sDS[Bc][QStride];
    __shared__ float sLse[Br];
    __shared__ float sD[Br];
#ifndef __CUDACC__
    __shared__ int host_iscratch[Warps * warp_size];
#else
    int *host_iscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h_kv = blockIdx.y; h_kv < Hkv; h_kv += gridDim.y) {
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;

            for (uint32_t k_base = blockIdx.x * Bc; k_base < Tk; k_base += gridDim.x * Bc) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < Kc; ++r) {
                    const uint32_t lr = ty * Kc + r;
                    const uint32_t kr = k_base + lr;
                    if (kr < Tk) {
                        const float *pk = K + kv_base + uint64_t(kr) * kv_row_stride;
                        const float *pv = V + kv_base + uint64_t(kr) * kv_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = tx; d < Dh; d += 32) {
                            sK[lr][d] = pk[d];
                            sV[lr][d] = pv[d];
                        }
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = tx; d < Dh; d += 32) {
                            sK[lr][d] = 0.0f;
                            sV[lr][d] = 0.0f;
                        }
                    }
                }
                __syncthreads();

                float acc_dk[Kc][Dh / 32];
                float acc_dv[Kc][Dh / 32];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < Kc; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) {
                        acc_dk[r][c] = 0.0f;
                        acc_dv[r][c] = 0.0f;
                    }
                }

                for (uint32_t g = 0; g < group; ++g) {
                    const uint32_t h = h_kv * group + g;
                    const uint64_t q_head_base = Interleaved
                        ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                        : (uint64_t(b) * Hq + h) * Tq * Dh;
                    const uint32_t bh_tq = (b * Hq + h) * Tq;

                    for (uint32_t q0 = 0; q0 < Tq; q0 += Br) {
                        if (mask) {
                            const uint32_t q_col = q0 + tx;
                            bool any_w = false;
                            if (q_col < Tq) {
                                const uint32_t mr = (bh_tq + q_col) % mask_rows;
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < Kc; ++r) {
                                    const uint32_t kr = k_base + ty * Kc + r;
                                    if (kr < Tk && mask[uint64_t(mr) * Tk + kr] != -CUDART_INF_F) {
                                        any_w = true;
                                    }
                                }
                            }
                            const bool w_active = warp_any(any_w, host_iscratch);
                            if (tx == 0) sP[ty][0] = w_active ? 1.0f : 0.0f;
                            __syncthreads();
                            const bool tile_active =
                                (sP[0][0] + sP[1][0] + sP[2][0] + sP[3][0]) > 0.0f;
                            __syncthreads();
                            if (!tile_active) continue;
                        }

                        if (ty == 0) {
                            const uint32_t q_col = q0 + tx;
                            sLse[tx] = q_col < Tq ? lse[bh_tq + q_col] : -CUDART_INF_F;
                            sD[tx] = q_col < Tq ? D[bh_tq + q_col] : 0.0f;
                        }

                        const uint32_t q_col = q0 + tx;
                        float s[Kc];
                        float dp[Kc];
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < Kc; ++r) {
                            s[r] = 0.0f;
                            dp[r] = 0.0f;
                        }

                        // 1) Recompute S = K @ Q^T in Dtile sub-tiles using sBuf.
                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            for (uint32_t qr = ty; qr < Br; qr += Warps) {
                                const uint32_t q_idx = q0 + qr;
                                if (q_idx < Tq) {
                                    const float *pq = Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) {
                                        sBuf[d * QStride + qr] = pq[d];
                                    }
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) {
                                        sBuf[d * QStride + qr] = 0.0f;
                                    }
                                }
                            }
                            __syncthreads();
                            if (q_col < Tq) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                                for (uint32_t d = 0; d < Dtile; ++d) {
                                    const float qv = sBuf[d * QStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        s[r] = fmaf(sK[ty * Kc + r][d_off + d], qv, s[r]);
                                    }
                                }
                            }
                            __syncthreads();
                        }

                        // 2) Compute dP = V @ dO^T in Dtile sub-tiles using sBuf.
                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            for (uint32_t qr = ty; qr < Br; qr += Warps) {
                                const uint32_t q_idx = q0 + qr;
                                if (q_idx < Tq) {
                                    const float *pdo = dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) {
                                        sBuf[d * QStride + qr] = pdo[d];
                                    }
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) {
                                        sBuf[d * QStride + qr] = 0.0f;
                                    }
                                }
                            }
                            __syncthreads();
                            if (q_col < Tq) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                                for (uint32_t d = 0; d < Dtile; ++d) {
                                    const float dov = sBuf[d * QStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        dp[r] = fmaf(sV[ty * Kc + r][d_off + d], dov, dp[r]);
                                    }
                                }
                            }
                            __syncthreads();
                        }

                        // 3) Compute P^T and dS^T into sP[Bc][Br] and sDS[Bc][Br].
                        const float lse_q = sLse[tx];
                        const float d_q = sD[tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < Kc; ++r) {
                            const uint32_t lr = ty * Kc + r;
                            const uint32_t kr = k_base + lr;
                            float pv = 0.0f;
                            float dsv = 0.0f;
                            if (kr < Tk && q_col < Tq && lse_q != -CUDART_INF_F) {
                                const float mv =
                                    mask ? mask[uint64_t((bh_tq + q_col) % mask_rows) * Tk + kr] : 0.0f;
                                if (mv != -CUDART_INF_F) {
                                    pv = fast_expf((s[r] * scale + mv) - lse_q);
                                    dsv = pv * (dp[r] - d_q) * scale;
                                }
                            }
                            sP[lr][tx] = pv;
                            sDS[lr][tx] = dsv;
                        }
                        __syncthreads();

                        const uint32_t q_end = (Tq - q0) < Br ? (Tq - q0) : Br;

                        // 4) Accumulate dV += P^T @ dO in Dtile sub-tiles reusing sBuf as [Br][Dtile+1].
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            for (uint32_t qr = ty; qr < Br; qr += Warps) {
                                const uint32_t q_idx = q0 + qr;
                                if (q_idx < Tq) {
                                    const float *pdo = dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) {
                                        sBuf[qr * QRowStride + d] = pdo[d];
                                    }
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) {
                                        sBuf[qr * QRowStride + d] = 0.0f;
                                    }
                                }
                            }
                            __syncthreads();
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t c = 0; c < Dtile / 32; ++c) {
                                const uint32_t d_local = tx + c * 32;
                                const uint32_t c_reg = dc * (Dtile / 32) + c;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                                for (uint32_t q = 0; q < q_end; ++q) {
                                    const float dov = sBuf[q * QRowStride + d_local];
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        acc_dv[r][c_reg] = fmaf(sP[ty * Kc + r][q], dov, acc_dv[r][c_reg]);
                                    }
                                }
                            }
                            __syncthreads();
                        }

                        // 5) Accumulate dK += dS^T @ Q in Dtile sub-tiles reusing sBuf as [Br][Dtile+1].
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            for (uint32_t qr = ty; qr < Br; qr += Warps) {
                                const uint32_t q_idx = q0 + qr;
                                if (q_idx < Tq) {
                                    const float *pq = Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) {
                                        sBuf[qr * QRowStride + d] = pq[d];
                                    }
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32) {
                                        sBuf[qr * QRowStride + d] = 0.0f;
                                    }
                                }
                            }
                            __syncthreads();
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t c = 0; c < Dtile / 32; ++c) {
                                const uint32_t d_local = tx + c * 32;
                                const uint32_t c_reg = dc * (Dtile / 32) + c;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                                for (uint32_t q = 0; q < q_end; ++q) {
                                    const float qv = sBuf[q * QRowStride + d_local];
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        acc_dk[r][c_reg] = fmaf(sDS[ty * Kc + r][q], qv, acc_dk[r][c_reg]);
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }
                }

#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < Kc; ++r) {
                    const uint32_t kr = k_base + ty * Kc + r;
                    if (kr < Tk) {
                        float *pdk = dK + kv_base + uint64_t(kr) * kv_row_stride;
                        float *pdv = dV + kv_base + uint64_t(kr) * kv_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dh / 32; ++c) {
                            pdk[tx + c * 32] = acc_dk[r][c];
                            pdv[tx + c * 32] = acc_dv[r][c];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- FP16 / BF16 Tensor Core WMMA FlashAttention Forward (Dh = 32, 64, 128, 256) ---

template <bool IsBf16>
__device__ HEME_FORCEINLINE uint16_t encode_half16(float x) {
    if constexpr (IsBf16) return f32_to_bf16_rne(x);
    else return f32_to_f16_rne(x);
}

// Warp-level 16x16x16 Q @ K^T tile using hardware Tensor Core WMMA on sm_75+ (FP16) /
// sm_80+ (BF16), with clean scalar fallback on sm_75 BF16 and C++20 host tests.
template <bool IsBf16>
__device__ inline void wmma_tile_qk_16x16(
    const uint16_t *sQ_tile, const uint16_t *sK_tile, float *sS_tile, bool init_zero) {
    if constexpr (!IsBf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        using namespace nvcuda::wmma;
        fragment<accumulator, 16, 16, 16, float> c_frag;
        if (init_zero) fill_fragment(c_frag, 0.0f);
        else load_matrix_sync(c_frag, sS_tile, 16, mem_row_major);
        fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
        fragment<matrix_b, 16, 16, 16, half, col_major> b_frag;
        load_matrix_sync(a_frag, reinterpret_cast<const half *>(sQ_tile), 32);
        load_matrix_sync(b_frag, reinterpret_cast<const half *>(sK_tile), 32);
        mma_sync(c_frag, a_frag, b_frag, c_frag);
        store_matrix_sync(sS_tile, c_frag, 16, mem_row_major);
#else
        const uint32_t lane = threadIdx.x;
        for (uint32_t idx = lane; idx < 256u; idx += 32u) {
            const uint32_t r = idx >> 4;
            const uint32_t c = idx & 15u;
            float acc = init_zero ? 0.0f : sS_tile[idx];
            for (uint32_t k = 0; k < 16u; ++k) {
                acc = fmaf(f16_to_f32(sQ_tile[r * 32u + k]),
                           f16_to_f32(sK_tile[c * 32u + k]), acc);
            }
            sS_tile[idx] = acc;
        }
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace nvcuda::wmma;
        fragment<accumulator, 16, 16, 16, float> c_frag;
        if (init_zero) fill_fragment(c_frag, 0.0f);
        else load_matrix_sync(c_frag, sS_tile, 16, mem_row_major);
        fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a_frag;
        fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b_frag;
        load_matrix_sync(a_frag, reinterpret_cast<const __nv_bfloat16 *>(sQ_tile), 32);
        load_matrix_sync(b_frag, reinterpret_cast<const __nv_bfloat16 *>(sK_tile), 32);
        mma_sync(c_frag, a_frag, b_frag, c_frag);
        store_matrix_sync(sS_tile, c_frag, 16, mem_row_major);
#else
        const uint32_t lane = threadIdx.x;
        for (uint32_t idx = lane; idx < 256u; idx += 32u) {
            const uint32_t r = idx >> 4;
            const uint32_t c = idx & 15u;
            float acc = init_zero ? 0.0f : sS_tile[idx];
            for (uint32_t k = 0; k < 16u; ++k) {
                acc = fmaf(bf16_to_f32(sQ_tile[r * 32u + k]),
                           bf16_to_f32(sK_tile[c * 32u + k]), acc);
            }
            sS_tile[idx] = acc;
        }
#endif
    }
}

// Warp-level 16x16x16 P @ V accumulation into sO_tile (row stride = Dh).
template <bool IsBf16, unsigned Dh>
__device__ inline void wmma_tile_pv_16x16(
    const uint16_t *sP_tile, const uint16_t *sV_tile, float *sO_tile) {
    if constexpr (!IsBf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        using namespace nvcuda::wmma;
        fragment<accumulator, 16, 16, 16, float> acc_frag;
        load_matrix_sync(acc_frag, sO_tile, Dh, mem_row_major);
        fragment<matrix_a, 16, 16, 16, half, row_major> p_frag;
        fragment<matrix_b, 16, 16, 16, half, row_major> v_frag;
        load_matrix_sync(p_frag, reinterpret_cast<const half *>(sP_tile), 16);
        load_matrix_sync(v_frag, reinterpret_cast<const half *>(sV_tile), 32);
        mma_sync(acc_frag, p_frag, v_frag, acc_frag);
        store_matrix_sync(sO_tile, acc_frag, Dh, mem_row_major);
#else
        const uint32_t lane = threadIdx.x;
        for (uint32_t idx = lane; idx < 256u; idx += 32u) {
            const uint32_t r = idx >> 4;
            const uint32_t c = idx & 15u;
            float acc = sO_tile[r * Dh + c];
            for (uint32_t k = 0; k < 16u; ++k) {
                acc = fmaf(f16_to_f32(sP_tile[r * 16u + k]),
                           f16_to_f32(sV_tile[k * 32u + c]), acc);
            }
            sO_tile[r * Dh + c] = acc;
        }
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace nvcuda::wmma;
        fragment<accumulator, 16, 16, 16, float> acc_frag;
        load_matrix_sync(acc_frag, sO_tile, Dh, mem_row_major);
        fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> p_frag;
        fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major> v_frag;
        load_matrix_sync(p_frag, reinterpret_cast<const __nv_bfloat16 *>(sP_tile), 16);
        load_matrix_sync(v_frag, reinterpret_cast<const __nv_bfloat16 *>(sV_tile), 32);
        mma_sync(acc_frag, p_frag, v_frag, acc_frag);
        store_matrix_sync(sO_tile, acc_frag, Dh, mem_row_major);
#else
        const uint32_t lane = threadIdx.x;
        for (uint32_t idx = lane; idx < 256u; idx += 32u) {
            const uint32_t r = idx >> 4;
            const uint32_t c = idx & 15u;
            float acc = sO_tile[r * Dh + c];
            for (uint32_t k = 0; k < 16u; ++k) {
                acc = fmaf(bf16_to_f32(sP_tile[r * 16u + k]),
                           bf16_to_f32(sV_tile[k * 32u + c]), acc);
            }
            sO_tile[r * Dh + c] = acc;
        }
#endif
    }
}

// Tensor Core WMMA FP16/BF16 FlashAttention forward kernel (Block = (32, 2), Br = 32, Bc = 16).
// Streams Q/K/V in Dtile = 32 chunks and accumulates O in shared memory so register pressure
// remains minimal with 0 bytes stack frame and 0 bytes spill across sm_75..sm_120 (Dh = 32..256).
template <unsigned Dh, bool IsBf16, bool Interleaved>
__global__ void flash_attn_wmma_fwd_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const uint16_t * __restrict__ Q, const uint16_t * __restrict__ K,
    const uint16_t * __restrict__ V,
    const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
    uint16_t * __restrict__ O, float * __restrict__ LSE = nullptr,
    int32_t window_size = 0, bool causal = false,
    float dropout_p = 0.0f, uint64_t dropout_seed = 0,
    uint32_t mask_dtype = HE_DTYPE_F32) {
    static constexpr uint32_t Warps = 2;
    static constexpr uint32_t Br = 16 * Warps;
    static constexpr uint32_t Bc = 16;
    static constexpr uint32_t Dtile = 32;

    __shared__ float sO[Warps][16][Dh];
    __shared__ uint16_t sQ[Warps][16][Dtile];
    __shared__ uint16_t sKV[Bc][Dtile];
    __shared__ float sS[Warps][16][Bc];
    __shared__ uint16_t sP[Warps][16][Bc];
    __shared__ float sM[Warps][16];
    __shared__ float sL[Warps][16];
    __shared__ float sAlpha[Warps][16];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    const float scale = *scale_ptr;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_hd = uint64_t(Hq) * Dh;
    const uint64_t kv_hd = uint64_t(Hkv) * Dh;
    const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
    const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
    const uint32_t k_offset = (Tk >= Tq) ? (Tk - Tq) : 0u;
    const float drop_scale =
        (dropout_p > 0.0f && dropout_p < 1.0f) ? (1.0f / (1.0f - dropout_p)) : 1.0f;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < Hq; h += gridDim.y) {
            const uint32_t h_kv = h / group;
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;
            const uint64_t q_head_base = Interleaved
                ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                : (uint64_t(b) * Hq + h) * Tq * Dh;
            const uint32_t bh_tq = (b * Hq + h) * Tq;

            for (uint32_t q_base = blockIdx.x * Br; q_base < Tq; q_base += gridDim.x * Br) {
                if (tx < 16u) {
                    sM[ty][tx] = -CUDART_INF_F;
                    sL[ty][tx] = 0.0f;
                    sAlpha[ty][tx] = 0.0f;
                }
                for (uint32_t idx = tx; idx < 16u * Dh; idx += 32u) {
                    sO[ty][idx / Dh][idx % Dh] = 0.0f;
                }
                __syncthreads();

                const uint32_t q_max_pos =
                    ((q_base + Br - 1u) < Tq ? (q_base + Br - 1u) : (Tq - 1u)) + k_offset;
                const uint32_t q_min_pos = q_base + k_offset;

                for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                    if (causal && k0 > q_max_pos) break;
                    if (window_size > 0 && k0 + Bc <= q_min_pos &&
                        (q_min_pos - (k0 + Bc - 1u)) >= static_cast<uint32_t>(window_size)) {
                        continue;
                    }

                    for (uint32_t d0 = 0; d0 < Dh; d0 += Dtile) {
                        for (uint32_t r = 0; r < 16u; ++r) {
                            const uint32_t qr = q_base + ty * 16u + r;
                            sQ[ty][r][tx] = (qr < Tq)
                                ? Q[q_head_base + uint64_t(qr) * q_row_stride + d0 + tx]
                                : uint16_t(0);
                        }
                        for (uint32_t idx = tid; idx < Bc * Dtile; idx += 64u) {
                            const uint32_t kr = idx >> 5;
                            const uint32_t dc = idx & 31u;
                            const uint32_t k_idx = k0 + kr;
                            sKV[kr][dc] = (k_idx < Tk)
                                ? K[kv_base + uint64_t(k_idx) * kv_row_stride + d0 + dc]
                                : uint16_t(0);
                        }
                        __syncthreads();

                        wmma_tile_qk_16x16<IsBf16>(&sQ[ty][0][0], &sKV[0][0], &sS[ty][0][0], d0 == 0);
                        __syncthreads();
                        wmma_tile_qk_16x16<IsBf16>(&sQ[ty][0][16], &sKV[0][16], &sS[ty][0][0], false);
                        __syncthreads();
                    }

                    for (uint32_t r = 0; r < 16u; ++r) {
                        const uint32_t qr = q_base + ty * 16u + r;
                        const uint32_t k_col = k0 + tx;
                        float sv = -CUDART_INF_F;
                        if (tx < Bc && qr < Tq && k_col < Tk) {
                            const uint32_t q_pos = qr + k_offset;
                            bool allowed = true;
                            if (causal && k_col > q_pos) allowed = false;
                            if (window_size > 0) {
                                const uint32_t ws = static_cast<uint32_t>(window_size);
                                if (k_col + ws <= q_pos) allowed = false;
                                if (!causal && q_pos + ws <= k_col) allowed = false;
                            }
                            if (allowed) {
                                float mv = 0.0f;
                                if (mask) {
                                    const uint64_t mi = uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col;
                                    if (mask_dtype == HE_DTYPE_F32) {
                                        mv = static_cast<const float *>(mask)[mi];
                                    } else if (mask_dtype == HE_DTYPE_BF16) {
                                        mv = bf16_to_f32(static_cast<const uint16_t *>(mask)[mi]);
                                    } else {
                                        mv = f16_to_f32(static_cast<const uint16_t *>(mask)[mi]);
                                    }
                                }
                                sv = (mv != -CUDART_INF_F) ? (sS[ty][r][tx] * scale + mv)
                                                           : -CUDART_INF_F;
                            }
                        }
                        const float tmax = combine_subwarp<float, true, warp_size>(sv, host_fscratch);
                        const float m_old = sM[ty][r];
                        const float m_new = fmaxf(m_old, tmax);
                        const float al = (m_old == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                             ? 0.0f
                                             : fast_expf(m_old - m_new);
                        float pv = (tx < Bc && sv != -CUDART_INF_F) ? fast_expf(sv - m_new) : 0.0f;
                        const float lsum = combine_subwarp<float, false, warp_size>(pv, host_fscratch);
                        if (tx < Bc) {
                            if (dropout_p > 0.0f && qr < Tq && k_col < Tk && pv != 0.0f) {
                                const uint64_t subseq = uint64_t(b) * Hq + h;
                                const float u = philox_uniform(dropout_seed, subseq,
                                                               uint64_t(qr) * Tk + k_col);
                                pv = (u < dropout_p) ? 0.0f : (pv * drop_scale);
                            }
                            sP[ty][r][tx] = encode_half16<IsBf16>(pv);
                        }
                        if (tx == 0) {
                            sL[ty][r] = sL[ty][r] * al + lsum;
                            sM[ty][r] = m_new;
                            sAlpha[ty][r] = al;
                        }
                    }
                    __syncthreads();

                    for (uint32_t idx = tx; idx < 16u * Dh; idx += 32u) {
                        const uint32_t r = idx / Dh;
                        const uint32_t d = idx - r * Dh;
                        sO[ty][r][d] *= sAlpha[ty][r];
                    }
                    __syncthreads();

                    for (uint32_t d0 = 0; d0 < Dh; d0 += Dtile) {
                        for (uint32_t idx = tid; idx < Bc * Dtile; idx += 64u) {
                            const uint32_t kr = idx >> 5;
                            const uint32_t dc = idx & 31u;
                            const uint32_t k_idx = k0 + kr;
                            sKV[kr][dc] = (k_idx < Tk)
                                ? V[kv_base + uint64_t(k_idx) * kv_row_stride + d0 + dc]
                                : uint16_t(0);
                        }
                        __syncthreads();

                        wmma_tile_pv_16x16<IsBf16, Dh>(&sP[ty][0][0], &sKV[0][0], &sO[ty][0][d0]);
                        __syncthreads();
                        wmma_tile_pv_16x16<IsBf16, Dh>(&sP[ty][0][0], &sKV[0][16], &sO[ty][0][d0 + 16u]);
                        __syncthreads();
                    }
                }

                for (uint32_t r = 0; r < 16u; ++r) {
                    const uint32_t qr = q_base + ty * 16u + r;
                    if (qr < Tq) {
                        const float lv = sL[ty][r];
                        const float inv_l = (lv == 0.0f) ? 0.0f : (1.0f / lv);
                        uint16_t *po = O + q_head_base + uint64_t(qr) * q_row_stride;
                        for (uint32_t d = tx; d < Dh; d += 32u) {
                            po[d] = encode_half16<IsBf16>(sO[ty][r][d] * inv_l);
                        }
                        if (LSE && tx == 0) {
                            LSE[bh_tq + qr] = (lv == 0.0f) ? -CUDART_INF_F : (sM[ty][r] + logf(lv));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- Packed Variable-Length FlashAttention Forward (`cu_seqlens`, Dh = 32, 64, 128, 256) ---

// Packed varlen FlashAttention consuming `[total_q, Hq, Dh]` and `[total_kv, Hkv, Dh]` with
// cumulative sequence offsets `cu_seqlens_q[num_seqs + 1]` and `cu_seqlens_k[num_seqs + 1]`.
// Supports MHA/GQA, causal, sliding-window, and Philox attention dropout with 0 spills.
template <unsigned Dh>
__global__ void flash_attn_varlen_fwd_kernel(
    uint32_t num_seqs, uint32_t Hq, uint32_t Hkv,
    const int32_t * __restrict__ cu_seqlens_q,
    const int32_t * __restrict__ cu_seqlens_k,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    float scale, int32_t window_size, bool causal,
    float dropout_p, uint64_t dropout_seed,
    float * __restrict__ O, float * __restrict__ LSE = nullptr) {
    static constexpr uint32_t R = (Dh == 256) ? 1 : ((Dh == 128) ? 2 : 4);
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Br = R * Warps;
    static constexpr uint32_t Bc = 32;
    static constexpr uint32_t Dtile = (Dh >= 128) ? 64 : Dh;
    static constexpr uint32_t Dchunks = Dh / Dtile;
    static constexpr uint32_t KStride = Bc + 1;
    static constexpr uint32_t VStride = Dtile + 1;
    static constexpr uint32_t KVFloats =
        (Dtile * KStride) > (Bc * VStride) ? (Dtile * KStride) : (Bc * VStride);

    __shared__ float sQ[Br][Dh + 1];
    __shared__ float sKV[KVFloats];
    __shared__ float sP[Br][KStride];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_row_stride = uint64_t(Hq) * Dh;
    const uint64_t kv_row_stride = uint64_t(Hkv) * Dh;
    const float drop_scale =
        (dropout_p > 0.0f && dropout_p < 1.0f) ? (1.0f / (1.0f - dropout_p)) : 1.0f;

    for (uint32_t seq = blockIdx.z; seq < num_seqs; seq += gridDim.z) {
        const uint32_t q_start = static_cast<uint32_t>(cu_seqlens_q[seq]);
        const uint32_t q_end = static_cast<uint32_t>(cu_seqlens_q[seq + 1u]);
        const uint32_t k_start = static_cast<uint32_t>(cu_seqlens_k[seq]);
        const uint32_t k_end_seq = static_cast<uint32_t>(cu_seqlens_k[seq + 1u]);
        const uint32_t Tq = q_end > q_start ? (q_end - q_start) : 0u;
        const uint32_t Tk = k_end_seq > k_start ? (k_end_seq - k_start) : 0u;
        if (Tq == 0u || Tk == 0u) continue;
        const uint32_t k_offset = (Tk >= Tq) ? (Tk - Tq) : 0u;

        for (uint32_t h = blockIdx.y; h < Hq; h += gridDim.y) {
            const uint32_t h_kv = h / group;
            const uint64_t q_head_base = uint64_t(q_start) * q_row_stride + uint64_t(h) * Dh;
            const uint64_t kv_base = uint64_t(k_start) * kv_row_stride + uint64_t(h_kv) * Dh;

            for (uint32_t q_base = blockIdx.x * Br; q_base < Tq; q_base += gridDim.x * Br) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t lr = ty * R + r;
                    const uint32_t qr = q_base + lr;
                    if (qr < Tq) {
                        const float *pq = Q + q_head_base + uint64_t(qr) * q_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = tx; d < Dh; d += 32u) sQ[lr][d] = pq[d] * scale;
                    }
                }
                __syncthreads();

                float acc[R][Dh / 32];
                float m_i[R], l_i[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    m_i[r] = -CUDART_INF_F;
                    l_i[r] = 0.0f;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) acc[r][c] = 0.0f;
                }

                const uint32_t q_max_pos =
                    ((q_base + Br - 1u) < Tq ? (q_base + Br - 1u) : (Tq - 1u)) + k_offset;
                const uint32_t q_min_pos = q_base + k_offset;

                for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                    if (causal && k0 > q_max_pos) break;
                    if (window_size > 0 && k0 + Bc <= q_min_pos &&
                        (q_min_pos - (k0 + Bc - 1u)) >= static_cast<uint32_t>(window_size)) {
                        continue;
                    }

                    float s[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) s[r] = 0.0f;
                    const uint32_t k_col = k0 + tx;

                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                            const uint32_t k_idx = k0 + kr;
                            if (k_idx < Tk) {
                                const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pk[d];
                            } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                            }
                        }
                        __syncthreads();
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t d = 0; d < Dtile; ++d) {
                                const float kv = sKV[d * KStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    s[r] = fmaf(sQ[ty * R + r][d_off + d], kv, s[r]);
                                }
                            }
                        }
                        __syncthreads();
                    }

                    float alpha[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const uint32_t qr = q_base + lr;
                        float sv = -CUDART_INF_F;
                        if (qr < Tq && k_col < Tk) {
                            const uint32_t q_pos = qr + k_offset;
                            bool allowed = true;
                            if (causal && k_col > q_pos) allowed = false;
                            if (window_size > 0) {
                                const uint32_t ws = static_cast<uint32_t>(window_size);
                                if (k_col + ws <= q_pos) allowed = false;
                                if (!causal && q_pos + ws <= k_col) allowed = false;
                            }
                            if (allowed) sv = s[r];
                        }
                        const float tmax = combine_subwarp<float, true, warp_size>(sv, host_fscratch);
                        const float m_new = fmaxf(m_i[r], tmax);
                        const float al = (m_i[r] == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                             ? 0.0f
                                             : fast_expf(m_i[r] - m_new);
                        float pv = (sv == -CUDART_INF_F) ? 0.0f : fast_expf(sv - m_new);
                        const float lsum = combine_subwarp<float, false, warp_size>(pv, host_fscratch);
                        if (dropout_p > 0.0f && qr < Tq && k_col < Tk && pv != 0.0f) {
                            const uint64_t subseq = uint64_t(seq) * Hq + h;
                            const float u = philox_uniform(dropout_seed, subseq,
                                                           uint64_t(qr) * Tk + k_col);
                            pv = (u < dropout_p) ? 0.0f : (pv * drop_scale);
                        }
                        l_i[r] = l_i[r] * al + lsum;
                        m_i[r] = m_new;
                        alpha[r] = al;
                        sP[lr][tx] = pv;
                    }
                    __syncthreads();

#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < R; ++r) acc[r][c] *= alpha[r];
                    }

                    const uint32_t k_tile_end = (Tk - k0) < Bc ? (Tk - k0) : Bc;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                            const uint32_t k_idx = k0 + kr;
                            if (k_idx < Tk) {
                                const float *pv = V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = pv[d];
                            } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = 0.0f;
                            }
                        }
                        __syncthreads();
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dtile / 32; ++c) {
                            const uint32_t d_local = tx + c * 32u;
                            const uint32_t c_reg = dc * (Dtile / 32) + c;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t k = 0; k < k_tile_end; ++k) {
                                const float vv = sKV[k * VStride + d_local];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    acc[r][c_reg] = fmaf(sP[ty * R + r][k], vv, acc[r][c_reg]);
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t qr = q_base + ty * R + r;
                    if (qr < Tq) {
                        const float inv_l = (l_i[r] == 0.0f) ? 0.0f : (1.0f / l_i[r]);
                        float *po = O + q_head_base + uint64_t(qr) * q_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dh / 32; ++c) po[tx + c * 32u] = acc[r][c] * inv_l;
                        if (LSE && tx == 0) {
                            LSE[uint64_t(q_start + qr) * Hq + h] =
                                (l_i[r] == 0.0f) ? -CUDART_INF_F : (m_i[r] + logf(l_i[r]));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- Dedicated PagedAttention Decode Kernel (`HE_PAGED_ATTN`) ---

// Block = (32, 8) = 256 threads (8 warps per `(seq, head)`). Grid = (Hq, num_seqs, 1).
// Supports arbitrary `Dh <= 256`, arbitrary context length in O(1) shared memory (9.3 KB),
// MHA & GQA (`Hq % Hkv == 0`), sliding window, F32/F16/BF16 Q & KV pool, and I32/I64/F32 meta.
struct PagedAttnParams {
    uint32_t num_seqs;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t Dh;
    uint32_t num_blocks;
    uint32_t block_size;
    uint32_t max_blocks_per_seq;
    uint32_t sliding_window;
    float scale;
    uint32_t q_dtype;
    uint32_t kv_dtype;
    uint32_t meta_dtype;
    uint32_t out_dtype;
};

__global__ void paged_attn_kernel(
    PagedAttnParams p,
    const void * __restrict__ Q,
    const void * __restrict__ KV_pool,
    const void * __restrict__ meta,
    void * __restrict__ O) {
    static constexpr uint32_t Warps = 8;
    __shared__ float sQ[256];
    __shared__ float sWarpM[Warps];
    __shared__ float sWarpL[Warps];
    __shared__ float sWarpO[Warps][256];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    const uint32_t group = p.Hq / p.Hkv;
    const uint64_t kv_plane_stride = uint64_t(p.Hkv) * p.block_size * p.Dh;
    const uint64_t kv_block_stride = 2ULL * kv_plane_stride;

    for (uint32_t seq = blockIdx.y; seq < p.num_seqs; seq += gridDim.y) {
        const int64_t ctx_i = load_index_i64(meta, p.meta_dtype, seq);
        const uint32_t max_ctx = p.max_blocks_per_seq * p.block_size;
        const uint32_t ctx_len = (ctx_i > 0)
            ? (static_cast<uint64_t>(ctx_i) < max_ctx ? static_cast<uint32_t>(ctx_i) : max_ctx)
            : 0u;
        const uint32_t start_tok =
            (p.sliding_window > 0u && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0u;

        for (uint32_t h = blockIdx.x; h < p.Hq; h += gridDim.x) {
            const uint32_t h_kv = h / group;
            const uint64_t q_base = (uint64_t(seq) * p.Hq + h) * p.Dh;

            if (tid < p.Dh) {
                sQ[tid] = load_scalar_as_f32(Q, p.q_dtype, q_base + tid) * p.scale;
            }
            __syncthreads();

            float acc[8];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t c = 0; c < 8u; ++c) acc[c] = 0.0f;
            float m_w = -CUDART_INF_F;
            float l_w = 0.0f;

            // Lockstep token stride across all 8 warps so host C++20 subwarp reductions never diverge.
            for (uint32_t t_base = start_tok; t_base < ctx_len; t_base += Warps) {
                const uint32_t tok = t_base + ty;
                const bool valid_tok = (tok < ctx_len);
                uint64_t k_base = 0;
                uint64_t v_base = 0;
                bool valid_blk = false;
                if (valid_tok) {
                    const uint32_t lblk = tok / p.block_size;
                    const uint32_t boff = tok - lblk * p.block_size;
                    const int64_t pblk_i = load_index_i64(
                        meta, p.meta_dtype,
                        uint64_t(p.num_seqs) + uint64_t(seq) * p.max_blocks_per_seq + lblk);
                    if (pblk_i >= 0 && static_cast<uint64_t>(pblk_i) < p.num_blocks) {
                        valid_blk = true;
                        const uint64_t off_in_plane = (uint64_t(h_kv) * p.block_size + boff) * p.Dh;
                        k_base = uint64_t(pblk_i) * kv_block_stride + off_in_plane;
                        v_base = k_base + kv_plane_stride;
                    }
                }

                float dot = 0.0f;
                if (valid_blk) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 8u; ++c) {
                        const uint32_t d = tx + c * 32u;
                        if (d < p.Dh) {
                            const float kv = load_scalar_as_f32(KV_pool, p.kv_dtype, k_base + d);
                            dot = fmaf(sQ[d], kv, dot);
                        }
                    }
                }
                const float score = combine_subwarp<float, false, warp_size>(dot, host_fscratch);
                if (valid_blk) {
                    const float m_new = fmaxf(m_w, score);
                    const float al = (m_w == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                         ? 0.0f
                                         : fast_expf(m_w - m_new);
                    const float pv = fast_expf(score - m_new);
                    l_w = l_w * al + pv;
                    m_w = m_new;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 8u; ++c) {
                        const uint32_t d = tx + c * 32u;
                        if (d < p.Dh) {
                            const float vv = load_scalar_as_f32(KV_pool, p.kv_dtype, v_base + d);
                            acc[c] = fmaf(pv, vv, acc[c] * al);
                        }
                    }
                }
            }

            if (tx == 0) {
                sWarpM[ty] = m_w;
                sWarpL[ty] = l_w;
            }
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t c = 0; c < 8u; ++c) {
                const uint32_t d = tx + c * 32u;
                if (d < p.Dh) sWarpO[ty][d] = acc[c];
            }
            __syncthreads();

            if (tid < p.Dh) {
                float m_all = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t w = 0; w < Warps; ++w) {
                    if (sWarpL[w] > 0.0f) m_all = fmaxf(m_all, sWarpM[w]);
                }
                float l_all = 0.0f;
                float o_all = 0.0f;
                if (m_all != -CUDART_INF_F) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t w = 0; w < Warps; ++w) {
                        if (sWarpL[w] > 0.0f) {
                            const float scale_w = fast_expf(sWarpM[w] - m_all);
                            l_all += sWarpL[w] * scale_w;
                            o_all = fmaf(sWarpO[w][tid], scale_w, o_all);
                        }
                    }
                }
                const float out_v = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
                store_f32_as_scalar(O, p.out_dtype, q_base + tid, out_v);
            }
            __syncthreads();
        }
    }
}

} // namespace heme
