// Register-tiled FlashAttention forward CUDA kernel.
#pragma once

#include "common.cuh"

namespace heme {

// Register-tiled FlashAttention forward kernel (4 warps x 4 query rows/warp = Br=16, Bc=32).
// Interleaved=true consumes/produces [B, T, H, Dh] directly, eliminating all 4 head permutes;
// Interleaved=false consumes/produces [B, H, T, Dh]. Strict FP32 online softmax.
template <unsigned Dh, bool Interleaved>
__global__ void flash_attn_fwd_kernel(
    uint32_t B, uint32_t H, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ scale_ptr, const float * __restrict__ mask, uint32_t mask_rows,
    float * __restrict__ O) {
    static constexpr uint32_t R = 4;
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Br = R * Warps;
    static constexpr uint32_t Bc = 32;
    static constexpr uint32_t KStride = Bc + 1;
    static constexpr uint32_t VStride = Dh + 1;

    __shared__ float sQ[Br][Dh + 1];
    __shared__ float sK[Dh][KStride];
    __shared__ float sV[Bc][VStride];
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
    const uint64_t hd = uint64_t(H) * Dh;
    const uint64_t row_stride = Interleaved ? hd : Dh;

    for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
        for (uint32_t h = blockIdx.y; h < H; h += gridDim.y) {
            const uint64_t kv_base = Interleaved
                ? uint64_t(b) * Tk * hd + uint64_t(h) * Dh
                : (uint64_t(b) * H + h) * Tk * Dh;
            const uint64_t q_head_base = Interleaved
                ? uint64_t(b) * Tq * hd + uint64_t(h) * Dh
                : (uint64_t(b) * H + h) * Tq * Dh;
            const uint32_t bh_tq = (b * H + h) * Tq;

            for (uint32_t q_base = blockIdx.x * Br; q_base < Tq; q_base += gridDim.x * Br) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t lr = ty * R + r;
                    const uint32_t qr = q_base + lr;
                    if (qr < Tq) {
                        const float *pq = Q + q_head_base + uint64_t(qr) * row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = tx; d < Dh; d += 32) sQ[lr][d] = pq[d] * scale;
                    }
                }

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

#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                        const uint32_t k_idx = k0 + kr;
                        if (k_idx < Tk) {
                            const float *pk = K + kv_base + uint64_t(k_idx) * row_stride;
                            const float *pv = V + kv_base + uint64_t(k_idx) * row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t d = tx; d < Dh; d += 32) {
                                sK[d][kr] = pk[d];
                                sV[kr][d] = pv[d];
                            }
                        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t d = tx; d < Dh; d += 32) {
                                sK[d][kr] = 0.0f;
                                sV[kr][d] = 0.0f;
                            }
                        }
                    }
                    __syncthreads();

                    float s[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) s[r] = 0.0f;
                    const uint32_t k_col = k0 + tx;
                    if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = 0; d < Dh; ++d) {
                            const float kv = sK[d][tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                s[r] = fmaf(sQ[ty * R + r][d], kv, s[r]);
                            }
                        }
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
                    sync_warp();

                    const uint32_t k_end = (Tk - k0) < Bc ? (Tk - k0) : Bc;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < Dh / 32; ++c) {
                        const uint32_t d = tx + c * 32;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < R; ++r) acc[r][c] *= alpha[r];
#ifdef __CUDACC__
#pragma unroll 8
#endif
                        for (uint32_t k = 0; k < k_end; ++k) {
                            const float vv = sV[k][d];
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                acc[r][c] = fmaf(sP[ty * R + r][k], vv, acc[r][c]);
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
                    if (qr < Tq) {
                        const float inv_l = 1.0f / l_i[r];
                        float *po = O + q_head_base + uint64_t(qr) * row_stride;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dh / 32; ++c) po[tx + c * 32] = acc[r][c] * inv_l;
                    }
                }
                __syncthreads();
            }
        }
    }
}

} // namespace heme
