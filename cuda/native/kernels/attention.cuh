// Register-tiled FlashAttention forward and backward CUDA kernels (Dh = 32, 64, 128; MHA & GQA).
#pragma once

#include "common.cuh"

namespace heme {

// --- FlashAttention Forward (Dh = 32, 64: full tile; Dh = 128: Dtile=64 sub-tiling) ---

// Register-tiled FlashAttention forward kernel supporting MHA and GQA (`Hq % Hkv == 0`).
// Interleaved=true consumes/produces [B, T, H, Dh] directly; Interleaved=false uses [B, H, T, Dh].
// Uses Dh sub-tiling (Dtile=64, R=2) when Dh==128 so shared memory stays <= 16 KB and
// register pressure stays spill-free across sm_75..sm_120.
// Optional `LSE` (shape [B, Hq, Tq]) records log-sum-exp `m_i + log(l_i)` for backward recomputation.
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_fwd_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    float * __restrict__ O, float * __restrict__ LSE = nullptr) {
    static constexpr uint32_t R = (Dh == 128) ? 2 : 4;
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Br = R * Warps;
    static constexpr uint32_t Bc = 32;
    static constexpr uint32_t Dtile = (Dh == 128) ? 64 : Dh;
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
                                    if (mask[uint64_t(mr) * Tk + k_col] > -CUDART_INF_F) any_w = true;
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
                            const float mv =
                                mask ? mask[uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col] : 0.0f;
                            sv = (mv > -CUDART_INF_F) ? (s[r] + mv) : -CUDART_INF_F;
                        }
                        const float tmax = combine_subwarp<float, true, warp_size>(sv, host_fscratch);
                        const float m_new = fmaxf(m_i[r], tmax);
                        const float al = (m_i[r] == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                             ? 0.0f
                                             : fast_expf(m_i[r] - m_new);
                        const float pv = (sv == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                             ? 0.0f
                                             : fast_expf(sv - m_new);
                        const float lsum =
                            combine_subwarp<float, false, warp_size>(pv, host_fscratch);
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
                        const float inv_l = 1.0f / l_i[r];
                        float *po = O + q_head_base + uint64_t(qr) * q_row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dh / 32; ++c) po[tx + c * 32] = acc[r][c] * inv_l;
                        if (LSE && tx == 0) {
                            LSE[bh_tq + qr] = (l_i[r] > 0.0f) ? (m_i[r] + logf(l_i[r])) : -CUDART_INF_F;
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
    static constexpr uint32_t R = (Dh == 128) ? 2 : 4;
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Br = R * Warps;
    static constexpr uint32_t Bc = 32;
    static constexpr uint32_t Dtile = (Dh == 128) ? 64 : Dh;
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
                                sv = (mv > -CUDART_INF_F) ? (s[r] + mv) : -CUDART_INF_F;
                            }
                            const float tmax = combine_subwarp<float, true, warp_size>(sv, host_fscratch);
                            const float m_new = fmaxf(m_i[r], tmax);
                            const float al = (m_i[r] == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                                 ? 0.0f
                                                 : fast_expf(m_i[r] - m_new);
                            const float pv = (sv == -CUDART_INF_F || m_new == -CUDART_INF_F)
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
                        lse_i[r] = (l_i[r] > 0.0f) ? (m_i[r] + logf(l_i[r])) : -CUDART_INF_F;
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
                                    if (mask[uint64_t(mr) * Tk + k_col] > -CUDART_INF_F) any_w = true;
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
                        if (qr < Tq && k_col < Tk && lse_i[r] > -CUDART_INF_F) {
                            const float mv =
                                mask ? mask[uint64_t((bh_tq + qr) % mask_rows) * Tk + k_col] : 0.0f;
                            if (mv > -CUDART_INF_F) {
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
    static constexpr uint32_t Kc = (Dh == 128) ? 2 : 4;
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Bc = Kc * Warps;
    static constexpr uint32_t Br = 32;
    static constexpr uint32_t Dtile = (Dh == 128) ? 64 : Dh;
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
                                    if (kr < Tk && mask[uint64_t(mr) * Tk + kr] > -CUDART_INF_F) {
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
                            if (kr < Tk && q_col < Tq && lse_q > -CUDART_INF_F) {
                                const float mv =
                                    mask ? mask[uint64_t((bh_tq + q_col) % mask_rows) * Tk + kr] : 0.0f;
                                if (mv > -CUDART_INF_F) {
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

} // namespace heme
