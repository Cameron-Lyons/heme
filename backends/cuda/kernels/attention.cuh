// Register-tiled & FlashAttention-2 PTX mma.sync/ldmatrix/cp.async forward/backward
// (Dh = 32, 64, 128, 256; MHA & GQA; sliding-window causal; Philox dropout; varlen cu_seqlens)
// and vectorized PagedAttention decode kernels.
#pragma once

#include "common.cuh"
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace heme {

// --- Device vectorization, PTX ldmatrix / mma.sync / cp.async helpers ---

template <bool IsBf16>
__device__ HEME_FORCEINLINE uint16_t encode_half16(float x) {
    if constexpr (IsBf16) return f32_to_bf16_rne(x);
    else return f32_to_f16_rne(x);
}

template <bool IsBf16>
__device__ HEME_FORCEINLINE float decode_half16(uint16_t h) {
    if constexpr (IsBf16) return bf16_to_f32(h);
    else return f16_to_f32(h);
}

template <bool IsBf16>
__device__ HEME_FORCEINLINE uint32_t pack2_half16(float a, float b) {
#if defined(__CUDA_ARCH__)
    if constexpr (!IsBf16) {
        const __half2 h2 = __floats2half2_rn(a, b);
        uint32_t out = 0;
        memcpy(&out, &h2, sizeof(out));
        return out;
    } else {
#if __CUDA_ARCH__ >= 800
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
        uint32_t out = 0;
        memcpy(&out, &b2, sizeof(out));
        return out;
#else
        return static_cast<uint32_t>(f32_to_bf16_rne(a)) |
               (static_cast<uint32_t>(f32_to_bf16_rne(b)) << 16);
#endif
    }
#else
    return static_cast<uint32_t>(encode_half16<IsBf16>(a)) |
           (static_cast<uint32_t>(encode_half16<IsBf16>(b)) << 16);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ HEME_FORCEINLINE void fa_ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                                uint32_t &r2, uint32_t &r3,
                                                const void *smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ HEME_FORCEINLINE void fa_ldmatrix_x2(uint32_t &r0, uint32_t &r1,
                                                const void *smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ HEME_FORCEINLINE void fa_ldmatrix_x2_trans(uint32_t &r0, uint32_t &r1,
                                                      const void *smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

template <bool IsBf16>
__device__ HEME_FORCEINLINE void fa_mma_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    if constexpr (IsBf16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#else
    if constexpr (!IsBf16) {
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(b0));
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a2), "r"(a3), "r"(b1));
    }
#endif
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ HEME_FORCEINLINE void fa_cp_async_16(void *smem_ptr, const void *gmem_ptr, bool valid) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ HEME_FORCEINLINE void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ HEME_FORCEINLINE void fa_cp_async_wait() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

__device__ HEME_FORCEINLINE float fa_load_mask(const void *mask, uint64_t idx, uint32_t mask_dtype) {
    if (mask_dtype == HE_DTYPE_F32) return static_cast<const float *>(mask)[idx];
    if (mask_dtype == HE_DTYPE_BF16) return bf16_to_f32(static_cast<const uint16_t *>(mask)[idx]);
    return f16_to_f32(static_cast<const uint16_t *>(mask)[idx]);
}

// --- FlashAttention Forward (FP32, Dh = 32, 64, 128, 256, float4 vectorized) ---

// Register-tiled FlashAttention forward kernel supporting MHA and GQA (`Hq % Hkv == 0`).
// Interleaved=true consumes/produces [B, T, H, Dh] directly; Interleaved=false uses [B, H, T, Dh].
// Uses Dh sub-tiling (Dtile=64) for Dh>=128, float4 global vectorization, single-load mask
// caching, and zero-modulo mask indexing when mask_rows == Tq.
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
    __shared__ uint32_t sActive[Warps];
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
    const bool q_vec4 = aligned16(Q);
    const bool k_vec4 = aligned16(K);
    const bool v_vec4 = aligned16(V);
    const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);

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
                // Cooperative float4 load of Q * scale into sQ[Br][Dh+1].
                if (q_vec4) {
                    const uint32_t tid = ty * 32u + tx;
                    constexpr uint32_t q_quads = Dh >> 2;
                    for (uint32_t idx = tid; idx < Br * q_quads; idx += Warps * 32u) {
                        const uint32_t lr = idx / q_quads;
                        const uint32_t qd = idx - lr * q_quads;
                        const uint32_t qr = q_base + lr;
                        if (qr < Tq) {
                            const float4 qv = ldg4(reinterpret_cast<const float4 *>(
                                Q + q_head_base + uint64_t(qr) * q_row_stride) + qd);
                            const uint32_t d = qd << 2;
                            sQ[lr][d + 0] = qv.x * scale;
                            sQ[lr][d + 1] = qv.y * scale;
                            sQ[lr][d + 2] = qv.z * scale;
                            sQ[lr][d + 3] = qv.w * scale;
                        }
                    }
                } else {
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

                    const uint32_t k_col = k0 + tx;
                    float mv_reg[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) mv_reg[r] = 0.0f;

                    if (mask) {
                        bool any_w = false;
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t qr = q_base + ty * R + r;
                                if (qr < Tq) {
                                    const uint32_t mr = simple_mask ? qr : ((bh_tq + qr) % mask_rows);
                                    const float mv = mask[uint64_t(mr) * Tk + k_col];
                                    mv_reg[r] = mv;
                                    if (mv != -CUDART_INF_F) any_w = true;
                                }
                            }
                        }
                        const bool w_active = warp_any(any_w, host_iscratch);
                        if (tx == 0) sActive[ty] = w_active ? 1u : 0u;
                        __syncthreads();
                        const bool tile_active =
                            (sActive[0] | sActive[1] | sActive[2] | sActive[3]) != 0u;
                        if (!tile_active) continue;
                    }

                    // 1) Compute S = Q @ K^T in Dtile sub-tiles reusing sKV.
                    float s[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) s[r] = 0.0f;

                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (k_vec4) {
                            const uint32_t tid = ty * 32u + tx;
                            constexpr uint32_t d_quads = Dtile >> 2;
                            for (uint32_t idx = tid; idx < Bc * d_quads; idx += Warps * 32u) {
                                const uint32_t kr = idx / d_quads;
                                const uint32_t qd = idx - kr * d_quads;
                                const uint32_t k_idx = k0 + kr;
                                float4 kv = {0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    kv = ldg4(reinterpret_cast<const float4 *>(
                                        K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off) + qd);
                                }
                                const uint32_t d = qd << 2;
                                sKV[(d + 0) * KStride + kr] = kv.x;
                                sKV[(d + 1) * KStride + kr] = kv.y;
                                sKV[(d + 2) * KStride + kr] = kv.z;
                                sKV[(d + 3) * KStride + kr] = kv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[d * KStride + kr] = pk[d];
                                    }
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[d * KStride + kr] = 0.0f;
                                    }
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

                    // 2) Online softmax update into sP[Br][Bc] using cached mask mv_reg[r].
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
                                const float mv = mv_reg[r];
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

                    // Rescale accumulators while sP writes settle (before V load barrier).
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
                        if (v_vec4) {
                            const uint32_t tid = ty * 32u + tx;
                            constexpr uint32_t d_quads = Dtile >> 2;
                            for (uint32_t idx = tid; idx < Bc * d_quads; idx += Warps * 32u) {
                                const uint32_t kr = idx / d_quads;
                                const uint32_t qd = idx - kr * d_quads;
                                const uint32_t k_idx = k0 + kr;
                                float4 vv = {0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    vv = ldg4(reinterpret_cast<const float4 *>(
                                        V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off) + qd);
                                }
                                const uint32_t d = qd << 2;
                                sKV[kr * VStride + d + 0] = vv.x;
                                sKV[kr * VStride + d + 1] = vv.y;
                                sKV[kr * VStride + d + 2] = vv.z;
                                sKV[kr * VStride + d + 3] = vv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pv = V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[kr * VStride + d] = pv[d];
                                    }
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32u) {
                                        sKV[kr * VStride + d] = 0.0f;
                                    }
                                }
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
                        for (uint32_t c = 0; c < Dh / 32; ++c) po[tx + c * 32u] = acc[r][c] * inv_l;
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
// For Dh <= 64, keeps K cached in shared memory across steps 1 and 4 so K is loaded from HBM
// ONLY ONCE per tile (2x less K traffic + fewer barriers). Uses float4 loads & mask caching.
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
    static constexpr bool CacheK = (Dh <= 64);
    static constexpr uint32_t KStride = Bc + 1;
    static constexpr uint32_t VStride = Dtile + 1;
    static constexpr uint32_t KVFloats =
        (Dtile * KStride) > (Bc * VStride) ? (Dtile * KStride) : (Bc * VStride);

    __shared__ float sQ[Br][Dh + 1];
    __shared__ float sdO[Br][Dh + 1];
    __shared__ float sKV[KVFloats];
    __shared__ float sKKeep[CacheK ? (Dtile * KStride) : 1];
    __shared__ float sDS[Br][KStride];
    __shared__ uint32_t sActive[Warps];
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
    const bool k_vec4 = aligned16(K);
    const bool v_vec4 = aligned16(V);
    const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);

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
                        for (uint32_t d = tx; d < Dh; d += 32u) {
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
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < R; ++r) {
                            const uint32_t qr = q_base + ty * R + r;
                            float sv = -CUDART_INF_F;
                            if (qr < Tq && k_col < Tk) {
                                const uint32_t mr = simple_mask ? qr : ((bh_tq + qr) % mask_rows);
                                const float mv = mask ? mask[uint64_t(mr) * Tk + k_col] : 0.0f;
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

                for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                    const uint32_t k_col = k0 + tx;
                    float mv_reg[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) mv_reg[r] = 0.0f;

                    if (mask) {
                        bool any_w = false;
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < R; ++r) {
                                const uint32_t qr = q_base + ty * R + r;
                                if (qr < Tq) {
                                    const uint32_t mr = simple_mask ? qr : ((bh_tq + qr) % mask_rows);
                                    const float mv = mask[uint64_t(mr) * Tk + k_col];
                                    mv_reg[r] = mv;
                                    if (mv != -CUDART_INF_F) any_w = true;
                                }
                            }
                        }
                        const bool w_active = warp_any(any_w, host_iscratch);
                        if (tx == 0) sActive[ty] = w_active ? 1u : 0u;
                        __syncthreads();
                        const bool tile_active =
                            (sActive[0] | sActive[1] | sActive[2] | sActive[3]) != 0u;
                        if (!tile_active) continue;
                    }

                    float s[R];
                    float dp[R];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < R; ++r) {
                        s[r] = 0.0f;
                        dp[r] = 0.0f;
                    }

                    // 1) Recompute S = Q*scale @ K^T (for Dh <= 64, keep K in sKKeep for step 4!).
                    float *k_buf = CacheK ? sKKeep : sKV;
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (k_vec4) {
                            const uint32_t tid = ty * 32u + tx;
                            constexpr uint32_t d_quads = Dtile >> 2;
                            for (uint32_t idx = tid; idx < Bc * d_quads; idx += Warps * 32u) {
                                const uint32_t kr = idx / d_quads;
                                const uint32_t qd = idx - kr * d_quads;
                                const uint32_t k_idx = k0 + kr;
                                float4 kv = {0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    kv = ldg4(reinterpret_cast<const float4 *>(
                                        K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off) + qd);
                                }
                                const uint32_t d = qd << 2;
                                k_buf[(d + 0) * KStride + kr] = kv.x;
                                k_buf[(d + 1) * KStride + kr] = kv.y;
                                k_buf[(d + 2) * KStride + kr] = kv.z;
                                k_buf[(d + 3) * KStride + kr] = kv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32u) k_buf[d * KStride + kr] = pk[d];
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32u) k_buf[d * KStride + kr] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t d = 0; d < Dtile; ++d) {
                                const float kv = k_buf[d * KStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    s[r] = fmaf(sQ[ty * R + r][d_off + d], kv, s[r]);
                                }
                            }
                        }
                        if constexpr (!CacheK) __syncthreads();
                    }

                    // 2) Compute dP = dO @ V^T.
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (v_vec4) {
                            const uint32_t tid = ty * 32u + tx;
                            constexpr uint32_t d_quads = Dtile >> 2;
                            for (uint32_t idx = tid; idx < Bc * d_quads; idx += Warps * 32u) {
                                const uint32_t kr = idx / d_quads;
                                const uint32_t qd = idx - kr * d_quads;
                                const uint32_t k_idx = k0 + kr;
                                float4 vv = {0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    vv = ldg4(reinterpret_cast<const float4 *>(
                                        V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off) + qd);
                                }
                                const uint32_t d = qd << 2;
                                sKV[(d + 0) * KStride + kr] = vv.x;
                                sKV[(d + 1) * KStride + kr] = vv.y;
                                sKV[(d + 2) * KStride + kr] = vv.z;
                                sKV[(d + 3) * KStride + kr] = vv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pv = V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pv[d];
                                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                                }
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
                            const float mv = mv_reg[r];
                            if (mv != -CUDART_INF_F) {
                                const float pv = fast_expf((s[r] + mv) - lse_i[r]);
                                dsv = pv * (dp[r] - D_i[r]) * scale;
                            }
                        }
                        sDS[lr][tx] = dsv;
                    }
                    __syncthreads();

                    // 4) Accumulate dQ += dS @ K (reuse cached sKKeep directly when Dh <= 64!).
                    const uint32_t k_end = (Tk - k0) < Bc ? (Tk - k0) : Bc;
                    if constexpr (CacheK) {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < Dh / 32; ++c) {
                            const uint32_t d_local = tx + c * 32u;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                            for (uint32_t k = 0; k < k_end; ++k) {
                                const float kv = sKKeep[d_local * KStride + k];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < R; ++r) {
                                    acc_dq[r][c] = fmaf(sDS[ty * R + r][k], kv, acc_dq[r][c]);
                                }
                            }
                        }
                        __syncthreads();
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            if (k_vec4) {
                                const uint32_t tid = ty * 32u + tx;
                                constexpr uint32_t d_quads = Dtile >> 2;
                                for (uint32_t idx = tid; idx < Bc * d_quads; idx += Warps * 32u) {
                                    const uint32_t kr = idx / d_quads;
                                    const uint32_t qd = idx - kr * d_quads;
                                    const uint32_t k_idx = k0 + kr;
                                    float4 kv = {0.0f, 0.0f, 0.0f, 0.0f};
                                    if (k_idx < Tk) {
                                        kv = ldg4(reinterpret_cast<const float4 *>(
                                            K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off) + qd);
                                    }
                                    const uint32_t d = qd << 2;
                                    sKV[kr * VStride + d + 0] = kv.x;
                                    sKV[kr * VStride + d + 1] = kv.y;
                                    sKV[kr * VStride + d + 2] = kv.z;
                                    sKV[kr * VStride + d + 3] = kv.w;
                                }
                            } else {
                                for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                                    const uint32_t k_idx = k0 + kr;
                                    if (k_idx < Tk) {
                                        const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sKV[kr * VStride + d] = pk[d];
                                        }
                                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                        for (uint32_t d = tx; d < Dtile; d += 32u) {
                                            sKV[kr * VStride + d] = 0.0f;
                                        }
                                    }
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
                        for (uint32_t c = 0; c < Dh / 32; ++c) pdq[tx + c * 32u] = acc_dq[r][c];
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- FlashAttention Backward: Pass 2 (dK & dV with zero atomics for MHA & GQA) ---

// Tiled FlashAttention backward dK/dV kernel (grid = (ceil(Tk/Bc), Hkv, B), block = (32, 4)).
// For Dh <= 64, caches both Q and dO in shared memory so each is loaded from HBM ONLY ONCE
// per Q-tile (halving HBM reads + eliminating 4 barriers per tile). Uses float4 vectorization.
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
    static constexpr bool CacheQdO = (Dh <= 64);
    static constexpr uint32_t QStride = Br + 1;
    static constexpr uint32_t QRowStride = Dtile + 1;
    static constexpr uint32_t QTileFloats =
        (Dtile * QStride) > (Br * QRowStride) ? (Dtile * QStride) : (Br * QRowStride);

    __shared__ float sK[Bc][Dh + 1];
    __shared__ float sV[Bc][Dh + 1];
    __shared__ float sBuf[QTileFloats];
    __shared__ float sQKeep[CacheQdO ? (Dtile * QStride) : 1];
    __shared__ float sP[Bc][QStride];
    __shared__ float sDS[Bc][QStride];
    __shared__ float sLse[Br];
    __shared__ float sD[Br];
    __shared__ uint32_t sActive[Warps];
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
    const bool q_vec4 = aligned16(Q);
    const bool do_vec4 = aligned16(dO);
    const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);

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
                        for (uint32_t d = tx; d < Dh; d += 32u) {
                            sK[lr][d] = pk[d];
                            sV[lr][d] = pv[d];
                        }
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t d = tx; d < Dh; d += 32u) {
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
                        const uint32_t q_col = q0 + tx;
                        float mv_reg[Kc];
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < Kc; ++r) mv_reg[r] = 0.0f;

                        if (mask) {
                            bool any_w = false;
                            if (q_col < Tq) {
                                const uint32_t mr = simple_mask ? q_col : ((bh_tq + q_col) % mask_rows);
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (uint32_t r = 0; r < Kc; ++r) {
                                    const uint32_t kr = k_base + ty * Kc + r;
                                    if (kr < Tk) {
                                        const float mv = mask[uint64_t(mr) * Tk + kr];
                                        mv_reg[r] = mv;
                                        if (mv != -CUDART_INF_F) any_w = true;
                                    }
                                }
                            }
                            const bool w_active = warp_any(any_w, host_iscratch);
                            if (tx == 0) sActive[ty] = w_active ? 1u : 0u;
                            __syncthreads();
                            const bool tile_active =
                                (sActive[0] | sActive[1] | sActive[2] | sActive[3]) != 0u;
                            if (!tile_active) continue;
                        }

                        if (ty == 0) {
                            sLse[tx] = q_col < Tq ? lse[bh_tq + q_col] : -CUDART_INF_F;
                            sD[tx] = q_col < Tq ? D[bh_tq + q_col] : 0.0f;
                        }

                        float s[Kc];
                        float dp[Kc];
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0; r < Kc; ++r) {
                            s[r] = 0.0f;
                            dp[r] = 0.0f;
                        }

                        // 1) Recompute S = K @ Q^T (for Dh <= 64, keep Q in sQKeep for step 5!).
                        float *q_buf = CacheQdO ? sQKeep : sBuf;
                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            if (q_vec4) {
                                const uint32_t tid = ty * 32u + tx;
                                constexpr uint32_t d_quads = Dtile >> 2;
                                for (uint32_t idx = tid; idx < Br * d_quads; idx += Warps * 32u) {
                                    const uint32_t qr = idx / d_quads;
                                    const uint32_t qd = idx - qr * d_quads;
                                    const uint32_t q_idx = q0 + qr;
                                    float4 qv = {0.0f, 0.0f, 0.0f, 0.0f};
                                    if (q_idx < Tq) {
                                        qv = ldg4(reinterpret_cast<const float4 *>(
                                            Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off) + qd);
                                    }
                                    const uint32_t d = qd << 2;
                                    q_buf[(d + 0) * QStride + qr] = qv.x;
                                    q_buf[(d + 1) * QStride + qr] = qv.y;
                                    q_buf[(d + 2) * QStride + qr] = qv.z;
                                    q_buf[(d + 3) * QStride + qr] = qv.w;
                                }
                            } else {
                                for (uint32_t qr = ty; qr < Br; qr += Warps) {
                                    const uint32_t q_idx = q0 + qr;
                                    if (q_idx < Tq) {
                                        const float *pq = Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                        for (uint32_t d = tx; d < Dtile; d += 32u) q_buf[d * QStride + qr] = pq[d];
                                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                        for (uint32_t d = tx; d < Dtile; d += 32u) q_buf[d * QStride + qr] = 0.0f;
                                    }
                                }
                            }
                            __syncthreads();
                            if (q_col < Tq) {
#ifdef __CUDACC__
#pragma unroll 8
#endif
                                for (uint32_t d = 0; d < Dtile; ++d) {
                                    const float qv = q_buf[d * QStride + tx];
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        s[r] = fmaf(sK[ty * Kc + r][d_off + d], qv, s[r]);
                                    }
                                }
                            }
                            if constexpr (!CacheQdO) __syncthreads();
                        }

                        // 2) Compute dP = V @ dO^T (for Dh <= 64, keep dO in sBuf for step 4!).
                        for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                            const uint32_t d_off = dc * Dtile;
                            if (do_vec4) {
                                const uint32_t tid = ty * 32u + tx;
                                constexpr uint32_t d_quads = Dtile >> 2;
                                for (uint32_t idx = tid; idx < Br * d_quads; idx += Warps * 32u) {
                                    const uint32_t qr = idx / d_quads;
                                    const uint32_t qd = idx - qr * d_quads;
                                    const uint32_t q_idx = q0 + qr;
                                    float4 dov = {0.0f, 0.0f, 0.0f, 0.0f};
                                    if (q_idx < Tq) {
                                        dov = ldg4(reinterpret_cast<const float4 *>(
                                            dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off) + qd);
                                    }
                                    const uint32_t d = qd << 2;
                                    sBuf[(d + 0) * QStride + qr] = dov.x;
                                    sBuf[(d + 1) * QStride + qr] = dov.y;
                                    sBuf[(d + 2) * QStride + qr] = dov.z;
                                    sBuf[(d + 3) * QStride + qr] = dov.w;
                                }
                            } else {
                                for (uint32_t qr = ty; qr < Br; qr += Warps) {
                                    const uint32_t q_idx = q0 + qr;
                                    if (q_idx < Tq) {
                                        const float *pdo = dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                        for (uint32_t d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = pdo[d];
                                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                        for (uint32_t d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = 0.0f;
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
                            if constexpr (!CacheQdO) __syncthreads();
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
                                const float mv = mv_reg[r];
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

                        // 4 & 5) Accumulate dV += P^T @ dO and dK += dS^T @ Q.
                        if constexpr (CacheQdO) {
                            // Zero HBM reloads! Both dO (in sBuf) and Q (in sQKeep) are already in SMEM!
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t c = 0; c < Dh / 32; ++c) {
                                const uint32_t d_local = tx + c * 32u;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                                for (uint32_t q = 0; q < q_end; ++q) {
                                    const float dov = sBuf[d_local * QStride + q];
                                    const float qv = sQKeep[d_local * QStride + q];
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (uint32_t r = 0; r < Kc; ++r) {
                                        acc_dv[r][c] = fmaf(sP[ty * Kc + r][q], dov, acc_dv[r][c]);
                                        acc_dk[r][c] = fmaf(sDS[ty * Kc + r][q], qv, acc_dk[r][c]);
                                    }
                                }
                            }
                            __syncthreads();
                        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                                const uint32_t d_off = dc * Dtile;
                                if (do_vec4) {
                                    const uint32_t tid = ty * 32u + tx;
                                    constexpr uint32_t d_quads = Dtile >> 2;
                                    for (uint32_t idx = tid; idx < Br * d_quads; idx += Warps * 32u) {
                                        const uint32_t qr = idx / d_quads;
                                        const uint32_t qd = idx - qr * d_quads;
                                        const uint32_t q_idx = q0 + qr;
                                        float4 dov = {0.0f, 0.0f, 0.0f, 0.0f};
                                        if (q_idx < Tq) {
                                            dov = ldg4(reinterpret_cast<const float4 *>(
                                                dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off) + qd);
                                        }
                                        const uint32_t d = qd << 2;
                                        sBuf[qr * QRowStride + d + 0] = dov.x;
                                        sBuf[qr * QRowStride + d + 1] = dov.y;
                                        sBuf[qr * QRowStride + d + 2] = dov.z;
                                        sBuf[qr * QRowStride + d + 3] = dov.w;
                                    }
                                } else {
                                    for (uint32_t qr = ty; qr < Br; qr += Warps) {
                                        const uint32_t q_idx = q0 + qr;
                                        if (q_idx < Tq) {
                                            const float *pdo = dO + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                            for (uint32_t d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = pdo[d];
                                        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                            for (uint32_t d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = 0.0f;
                                        }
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

#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                                const uint32_t d_off = dc * Dtile;
                                if (q_vec4) {
                                    const uint32_t tid = ty * 32u + tx;
                                    constexpr uint32_t d_quads = Dtile >> 2;
                                    for (uint32_t idx = tid; idx < Br * d_quads; idx += Warps * 32u) {
                                        const uint32_t qr = idx / d_quads;
                                        const uint32_t qd = idx - qr * d_quads;
                                        const uint32_t q_idx = q0 + qr;
                                        float4 qv = {0.0f, 0.0f, 0.0f, 0.0f};
                                        if (q_idx < Tq) {
                                            qv = ldg4(reinterpret_cast<const float4 *>(
                                                Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off) + qd);
                                        }
                                        const uint32_t d = qd << 2;
                                        sBuf[qr * QRowStride + d + 0] = qv.x;
                                        sBuf[qr * QRowStride + d + 1] = qv.y;
                                        sBuf[qr * QRowStride + d + 2] = qv.z;
                                        sBuf[qr * QRowStride + d + 3] = qv.w;
                                    }
                                } else {
                                    for (uint32_t qr = ty; qr < Br; qr += Warps) {
                                        const uint32_t q_idx = q0 + qr;
                                        if (q_idx < Tq) {
                                            const float *pq = Q + q_head_base + uint64_t(q_idx) * q_row_stride + d_off;
#ifdef __CUDACC__
#pragma unroll
#endif
                                            for (uint32_t d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = pq[d];
                                        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                                            for (uint32_t d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = 0.0f;
                                        }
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
                            pdk[tx + c * 32u] = acc_dk[r][c];
                            pdv[tx + c * 32u] = acc_dv[r][c];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// --- FlashAttention-2 Tensor Core FP16 / BF16 Forward (Dh = 32, 64, 128, 256) ---

template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps, bool UsePtxMma,
          typename IoT = uint16_t>
struct FlashAttnHalfRunner;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// True FlashAttention-2 PTX mma.sync + ldmatrix + cp.async implementation (sm_75 FP16, sm_80+ FP16/BF16).
// Q loaded ONCE per tile via 128-bit uint4 / cp.async (or float4->half2 when IoT == float);
// S, P, and O stay in registers for Dh <= 128 (SplitO half-SMEM for Dh == 256) with 0 spills!
template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps, typename IoT>
struct FlashAttnHalfRunner<Dh, IsBf16, Interleaved, Warps, true, IoT> {
    static constexpr bool IsF32Io = std::is_same_v<IoT, float>;

    static __device__ HEME_FORCEINLINE void run(
        uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
        const IoT * __restrict__ Q, const IoT * __restrict__ K,
        const IoT * __restrict__ V,
        const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
        IoT * __restrict__ O, float * __restrict__ LSE,
        int32_t window_size, bool causal,
        float dropout_p, uint64_t dropout_seed, uint32_t mask_dtype) {
        static constexpr uint32_t Br = 16 * Warps;
        static constexpr uint32_t Bc = (Dh == 256) ? 16 : 32;
        static constexpr uint32_t SmemStride = Dh + 8; // 16B aligned + bank-conflict-free!
        static constexpr uint32_t NThreads = Warps * 32u;
        static constexpr uint32_t ONTiles = Dh / 8;
        static constexpr uint32_t SNTiles = Bc / 8;
        static constexpr bool SplitO = (Dh > 128);
        static constexpr uint32_t RegONTiles = SplitO ? 16u : ONTiles;
        static constexpr uint32_t SmemOCols = SplitO ? (Dh - 128u) : 1u;
        static constexpr uint32_t SmemOStride = SplitO ? (SmemOCols + 8u) : 1u;

        __shared__ alignas(16) uint16_t sQ[Br][SmemStride];
        __shared__ alignas(16) uint16_t sKV[Bc][SmemStride];
        __shared__ alignas(8) float sO_hi[SplitO ? Br : 1][SmemOStride];
        __shared__ uint32_t sActive[Warps];

        const uint32_t tx = threadIdx.x;
        const uint32_t ty = threadIdx.y;
        const uint32_t tid = ty * 32u + tx;
        const uint32_t group_id = tx >> 2;
        const uint32_t tid_in_grp = tx & 3u;
        const float scale = *scale_ptr;
        const uint32_t group = Hq / Hkv;
        const uint64_t q_hd = uint64_t(Hq) * Dh;
        const uint64_t kv_hd = uint64_t(Hkv) * Dh;
        const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
        const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
        const uint32_t k_offset = (Tk >= Tq) ? (Tk - Tq) : 0u;
        const float drop_scale =
            (dropout_p > 0.0f && dropout_p < 1.0f) ? (1.0f / (1.0f - dropout_p)) : 1.0f;
        const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);
        const bool q_vec = aligned16(Q);
        const bool k_vec = aligned16(K);
        const bool v_vec = aligned16(V);
        const bool o_align_pair = IsF32Io ? aligned8(O) : aligned4(O);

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
                    if constexpr (!IsF32Io) {
                        constexpr uint32_t dh_vec8 = Dh >> 3;
                        if (q_vec) {
                            for (uint32_t idx = tid; idx < Br * dh_vec8; idx += NThreads) {
                                const uint32_t r = idx / dh_vec8;
                                const uint32_t c8 = idx - r * dh_vec8;
                                const uint32_t qr = q_base + r;
#if __CUDA_ARCH__ >= 800
                                const uint16_t *src = (qr < Tq)
                                    ? (Q + q_head_base + uint64_t(qr) * q_row_stride + (c8 << 3))
                                    : Q;
                                fa_cp_async_16(&sQ[r][c8 << 3], src, qr < Tq);
#else
                                uint4 v = {0u, 0u, 0u, 0u};
                                if (qr < Tq) {
                                    v = *reinterpret_cast<const uint4 *>(
                                        Q + q_head_base + uint64_t(qr) * q_row_stride + (c8 << 3));
                                }
                                *reinterpret_cast<uint4 *>(&sQ[r][c8 << 3]) = v;
#endif
                            }
#if __CUDA_ARCH__ >= 800
                            fa_cp_async_commit();
                            fa_cp_async_wait();
#endif
                        } else {
                            for (uint32_t idx = tid; idx < Br * Dh; idx += NThreads) {
                                const uint32_t r = idx / Dh;
                                const uint32_t c = idx - r * Dh;
                                const uint32_t qr = q_base + r;
                                sQ[r][c] = (qr < Tq) ? Q[q_head_base + uint64_t(qr) * q_row_stride + c]
                                                     : uint16_t(0);
                            }
                        }
                    } else {
                        constexpr uint32_t dh_vec4 = Dh >> 2;
                        if (q_vec) {
                            for (uint32_t idx = tid; idx < Br * dh_vec4; idx += NThreads) {
                                const uint32_t r = idx / dh_vec4;
                                const uint32_t c4 = idx - r * dh_vec4;
                                const uint32_t qr = q_base + r;
                                uint2 p = {0u, 0u};
                                if (qr < Tq) {
                                    const float4 v = ldg4(reinterpret_cast<const float4 *>(
                                        Q + q_head_base + uint64_t(qr) * q_row_stride + (c4 << 2)));
                                    p = make_uint2(pack2_half16<IsBf16>(v.x, v.y),
                                                   pack2_half16<IsBf16>(v.z, v.w));
                                }
                                *reinterpret_cast<uint2 *>(&sQ[r][c4 << 2]) = p;
                            }
                        } else {
                            for (uint32_t idx = tid; idx < Br * Dh; idx += NThreads) {
                                const uint32_t r = idx / Dh;
                                const uint32_t c = idx - r * Dh;
                                const uint32_t qr = q_base + r;
                                sQ[r][c] = (qr < Tq)
                                    ? encode_half16<IsBf16>(Q[q_head_base + uint64_t(qr) * q_row_stride + c])
                                    : uint16_t(0);
                            }
                        }
                    }

                    float m_i[2] = {-CUDART_INF_F, -CUDART_INF_F};
                    float l_i[2] = {0.0f, 0.0f};
                    float o_reg[RegONTiles][4];
#pragma unroll
                    for (uint32_t j = 0; j < RegONTiles; ++j) {
                        o_reg[j][0] = 0.0f; o_reg[j][1] = 0.0f;
                        o_reg[j][2] = 0.0f; o_reg[j][3] = 0.0f;
                    }
                    if constexpr (SplitO) {
                        for (uint32_t idx = tid; idx < Br * SmemOCols; idx += NThreads) {
                            const uint32_t r = idx / SmemOCols;
                            const uint32_t c = idx - r * SmemOCols;
                            sO_hi[r][c] = 0.0f;
                        }
                    }
                    __syncthreads();

                    const uint32_t q_max_pos =
                        ((q_base + Br - 1u) < Tq ? (q_base + Br - 1u) : (Tq - 1u)) + k_offset;
                    const uint32_t q_min_pos = q_base + k_offset;
                    const uint32_t qr0 = q_base + ty * 16u + group_id;
                    const uint32_t qr1 = qr0 + 8u;
                    const uint32_t mr0 = (mask && qr0 < Tq)
                        ? (simple_mask ? qr0 : ((bh_tq + qr0) % mask_rows)) : 0u;
                    const uint32_t mr1 = (mask && qr1 < Tq)
                        ? (simple_mask ? qr1 : ((bh_tq + qr1) % mask_rows)) : 0u;

                    for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                        if (causal && k0 > q_max_pos) break;
                        if (window_size > 0 && k0 + Bc <= q_min_pos &&
                            (q_min_pos - (k0 + Bc - 1u)) >= static_cast<uint32_t>(window_size)) {
                            continue;
                        }

                        if (mask) {
                            bool any_w = false;
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                const uint32_t kc0 = k0 + nt * 8u + tid_in_grp * 2u;
                                const uint32_t kc1 = kc0 + 1u;
                                if (qr0 < Tq) {
                                    if (kc0 < Tk && fa_load_mask(mask, uint64_t(mr0) * Tk + kc0, mask_dtype) != -CUDART_INF_F) any_w = true;
                                    if (kc1 < Tk && fa_load_mask(mask, uint64_t(mr0) * Tk + kc1, mask_dtype) != -CUDART_INF_F) any_w = true;
                                }
                                if (qr1 < Tq) {
                                    if (kc0 < Tk && fa_load_mask(mask, uint64_t(mr1) * Tk + kc0, mask_dtype) != -CUDART_INF_F) any_w = true;
                                    if (kc1 < Tk && fa_load_mask(mask, uint64_t(mr1) * Tk + kc1, mask_dtype) != -CUDART_INF_F) any_w = true;
                                }
                            }
                            const bool w_active = __any_sync(0xffffffffu, any_w) != 0;
                            if (tx == 0) sActive[ty] = w_active ? 1u : 0u;
                            __syncthreads();
                            uint32_t any_blk = 0u;
#pragma unroll
                            for (uint32_t w = 0; w < Warps; ++w) any_blk |= sActive[w];
                            if (!any_blk) continue;
                        }

                        if constexpr (!IsF32Io) {
                            constexpr uint32_t dh_vec8 = Dh >> 3;
                            if (k_vec) {
                                for (uint32_t idx = tid; idx < Bc * dh_vec8; idx += NThreads) {
                                    const uint32_t kr = idx / dh_vec8;
                                    const uint32_t c8 = idx - kr * dh_vec8;
                                    const uint32_t k_idx = k0 + kr;
#if __CUDA_ARCH__ >= 800
                                    const uint16_t *src = (k_idx < Tk)
                                        ? (K + kv_base + uint64_t(k_idx) * kv_row_stride + (c8 << 3))
                                        : K;
                                    fa_cp_async_16(&sKV[kr][c8 << 3], src, k_idx < Tk);
#else
                                    uint4 v = {0u, 0u, 0u, 0u};
                                    if (k_idx < Tk) {
                                        v = *reinterpret_cast<const uint4 *>(
                                            K + kv_base + uint64_t(k_idx) * kv_row_stride + (c8 << 3));
                                    }
                                    *reinterpret_cast<uint4 *>(&sKV[kr][c8 << 3]) = v;
#endif
                                }
#if __CUDA_ARCH__ >= 800
                                fa_cp_async_commit();
                                fa_cp_async_wait();
#endif
                            } else {
                                for (uint32_t idx = tid; idx < Bc * Dh; idx += NThreads) {
                                    const uint32_t kr = idx / Dh;
                                    const uint32_t c = idx - kr * Dh;
                                    const uint32_t k_idx = k0 + kr;
                                    sKV[kr][c] = (k_idx < Tk)
                                        ? K[kv_base + uint64_t(k_idx) * kv_row_stride + c] : uint16_t(0);
                                }
                            }
                        } else {
                            constexpr uint32_t dh_vec4 = Dh >> 2;
                            if (k_vec) {
                                for (uint32_t idx = tid; idx < Bc * dh_vec4; idx += NThreads) {
                                    const uint32_t kr = idx / dh_vec4;
                                    const uint32_t c4 = idx - kr * dh_vec4;
                                    const uint32_t k_idx = k0 + kr;
                                    uint2 p = {0u, 0u};
                                    if (k_idx < Tk) {
                                        const float4 v = ldg4(reinterpret_cast<const float4 *>(
                                            K + kv_base + uint64_t(k_idx) * kv_row_stride + (c4 << 2)));
                                        p = make_uint2(pack2_half16<IsBf16>(v.x, v.y),
                                                       pack2_half16<IsBf16>(v.z, v.w));
                                    }
                                    *reinterpret_cast<uint2 *>(&sKV[kr][c4 << 2]) = p;
                                }
                            } else {
                                for (uint32_t idx = tid; idx < Bc * Dh; idx += NThreads) {
                                    const uint32_t kr = idx / Dh;
                                    const uint32_t c = idx - kr * Dh;
                                    const uint32_t k_idx = k0 + kr;
                                    sKV[kr][c] = (k_idx < Tk)
                                        ? encode_half16<IsBf16>(K[kv_base + uint64_t(k_idx) * kv_row_stride + c])
                                        : uint16_t(0);
                                }
                            }
                        }
                        __syncthreads();

                        float s_reg[SNTiles][4];
#pragma unroll
                        for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                            s_reg[nt][0] = 0.0f; s_reg[nt][1] = 0.0f;
                            s_reg[nt][2] = 0.0f; s_reg[nt][3] = 0.0f;
                        }
                        const uint32_t q_ld_r = ty * 16u + (tx & 15u);
                        const uint32_t q_ld_c = (tx >> 4) << 3;
                        const uint32_t k_ld_r_off = tx & 7u;
                        const uint32_t k_ld_c_off = ((tx >> 3) & 1u) << 3;
#pragma unroll 4
                        for (uint32_t d0 = 0; d0 < Dh; d0 += 16u) {
                            uint32_t q0, q1, q2, q3;
                            fa_ldmatrix_x4(q0, q1, q2, q3, &sQ[q_ld_r][d0 + q_ld_c]);
#pragma unroll
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                uint32_t kb0, kb1;
                                fa_ldmatrix_x2(kb0, kb1, &sKV[nt * 8u + k_ld_r_off][d0 + k_ld_c_off]);
                                fa_mma_m16n8k16<IsBf16>(
                                    s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                                    q0, q1, q2, q3, kb0, kb1);
                            }
                        }
                        __syncthreads();

                        // Start loading V into sKV (overlapping with softmax on sm_80+!).
                        if constexpr (!IsF32Io) {
                            constexpr uint32_t dh_vec8 = Dh >> 3;
                            if (v_vec) {
                                for (uint32_t idx = tid; idx < Bc * dh_vec8; idx += NThreads) {
                                    const uint32_t kr = idx / dh_vec8;
                                    const uint32_t c8 = idx - kr * dh_vec8;
                                    const uint32_t k_idx = k0 + kr;
#if __CUDA_ARCH__ >= 800
                                    const uint16_t *src = (k_idx < Tk)
                                        ? (V + kv_base + uint64_t(k_idx) * kv_row_stride + (c8 << 3))
                                        : V;
                                    fa_cp_async_16(&sKV[kr][c8 << 3], src, k_idx < Tk);
#else
                                    uint4 v = {0u, 0u, 0u, 0u};
                                    if (k_idx < Tk) {
                                        v = *reinterpret_cast<const uint4 *>(
                                            V + kv_base + uint64_t(k_idx) * kv_row_stride + (c8 << 3));
                                    }
                                    *reinterpret_cast<uint4 *>(&sKV[kr][c8 << 3]) = v;
#endif
                                }
#if __CUDA_ARCH__ >= 800
                                fa_cp_async_commit();
#endif
                            } else {
                                for (uint32_t idx = tid; idx < Bc * Dh; idx += NThreads) {
                                    const uint32_t kr = idx / Dh;
                                    const uint32_t c = idx - kr * Dh;
                                    const uint32_t k_idx = k0 + kr;
                                    sKV[kr][c] = (k_idx < Tk)
                                        ? V[kv_base + uint64_t(k_idx) * kv_row_stride + c] : uint16_t(0);
                                }
                            }
                        } else {
                            constexpr uint32_t dh_vec4 = Dh >> 2;
                            if (v_vec) {
                                for (uint32_t idx = tid; idx < Bc * dh_vec4; idx += NThreads) {
                                    const uint32_t kr = idx / dh_vec4;
                                    const uint32_t c4 = idx - kr * dh_vec4;
                                    const uint32_t k_idx = k0 + kr;
                                    uint2 p = {0u, 0u};
                                    if (k_idx < Tk) {
                                        const float4 v = ldg4(reinterpret_cast<const float4 *>(
                                            V + kv_base + uint64_t(k_idx) * kv_row_stride + (c4 << 2)));
                                        p = make_uint2(pack2_half16<IsBf16>(v.x, v.y),
                                                       pack2_half16<IsBf16>(v.z, v.w));
                                    }
                                    *reinterpret_cast<uint2 *>(&sKV[kr][c4 << 2]) = p;
                                }
                            } else {
                                for (uint32_t idx = tid; idx < Bc * Dh; idx += NThreads) {
                                    const uint32_t kr = idx / Dh;
                                    const uint32_t c = idx - kr * Dh;
                                    const uint32_t k_idx = k0 + kr;
                                    sKV[kr][c] = (k_idx < Tk)
                                        ? encode_half16<IsBf16>(V[kv_base + uint64_t(k_idx) * kv_row_stride + c])
                                        : uint16_t(0);
                                }
                            }
                        }

                        auto mask_score = [&](uint32_t qr, uint32_t mr, uint32_t kc, float sv) -> float {
                            if (qr >= Tq || kc >= Tk) return -CUDART_INF_F;
                            const uint32_t q_pos = qr + k_offset;
                            if (causal && kc > q_pos) return -CUDART_INF_F;
                            if (window_size > 0) {
                                const uint32_t ws = static_cast<uint32_t>(window_size);
                                if (kc + ws <= q_pos) return -CUDART_INF_F;
                                if (!causal && q_pos + ws <= kc) return -CUDART_INF_F;
                            }
                            if (mask) {
                                const float mv = fa_load_mask(mask, uint64_t(mr) * Tk + kc, mask_dtype);
                                return (mv != -CUDART_INF_F) ? (sv * scale + mv) : -CUDART_INF_F;
                            }
                            return sv * scale;
                        };

                        float rmax0 = -CUDART_INF_F, rmax1 = -CUDART_INF_F;
#pragma unroll
                        for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                            const uint32_t kc0 = k0 + nt * 8u + tid_in_grp * 2u;
                            const uint32_t kc1 = kc0 + 1u;
                            s_reg[nt][0] = mask_score(qr0, mr0, kc0, s_reg[nt][0]);
                            s_reg[nt][1] = mask_score(qr0, mr0, kc1, s_reg[nt][1]);
                            s_reg[nt][2] = mask_score(qr1, mr1, kc0, s_reg[nt][2]);
                            s_reg[nt][3] = mask_score(qr1, mr1, kc1, s_reg[nt][3]);
                            rmax0 = fmaxf(rmax0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
                            rmax1 = fmaxf(rmax1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
                        }
                        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

                        const float m_new0 = fmaxf(m_i[0], rmax0);
                        const float m_new1 = fmaxf(m_i[1], rmax1);
                        const float al0 = (m_i[0] == -CUDART_INF_F || m_new0 == -CUDART_INF_F)
                                              ? 0.0f : fast_expf(m_i[0] - m_new0);
                        const float al1 = (m_i[1] == -CUDART_INF_F || m_new1 == -CUDART_INF_F)
                                              ? 0.0f : fast_expf(m_i[1] - m_new1);

                        float lsum0 = 0.0f, lsum1 = 0.0f;
                        uint32_t p_reg[SNTiles / 2][4];
#pragma unroll
                        for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                            float p00 = (s_reg[nt][0] == -CUDART_INF_F) ? 0.0f : fast_expf(s_reg[nt][0] - m_new0);
                            float p01 = (s_reg[nt][1] == -CUDART_INF_F) ? 0.0f : fast_expf(s_reg[nt][1] - m_new0);
                            float p10 = (s_reg[nt][2] == -CUDART_INF_F) ? 0.0f : fast_expf(s_reg[nt][2] - m_new1);
                            float p11 = (s_reg[nt][3] == -CUDART_INF_F) ? 0.0f : fast_expf(s_reg[nt][3] - m_new1);
                            lsum0 += p00 + p01;
                            lsum1 += p10 + p11;
                            if (dropout_p > 0.0f) {
                                const uint32_t kc0 = k0 + nt * 8u + tid_in_grp * 2u;
                                const uint32_t kc1 = kc0 + 1u;
                                const uint64_t subseq = uint64_t(b) * Hq + h;
                                if (p00 != 0.0f) { const float u = philox_uniform(dropout_seed, subseq, uint64_t(qr0) * Tk + kc0); p00 = (u < dropout_p) ? 0.0f : (p00 * drop_scale); }
                                if (p01 != 0.0f) { const float u = philox_uniform(dropout_seed, subseq, uint64_t(qr0) * Tk + kc1); p01 = (u < dropout_p) ? 0.0f : (p01 * drop_scale); }
                                if (p10 != 0.0f) { const float u = philox_uniform(dropout_seed, subseq, uint64_t(qr1) * Tk + kc0); p10 = (u < dropout_p) ? 0.0f : (p10 * drop_scale); }
                                if (p11 != 0.0f) { const float u = philox_uniform(dropout_seed, subseq, uint64_t(qr1) * Tk + kc1); p11 = (u < dropout_p) ? 0.0f : (p11 * drop_scale); }
                            }
                            const uint32_t kt = nt >> 1;
                            const uint32_t half_off = (nt & 1u) << 1;
                            p_reg[kt][half_off + 0] = pack2_half16<IsBf16>(p00, p01);
                            p_reg[kt][half_off + 1] = pack2_half16<IsBf16>(p10, p11);
                        }
                        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
                        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
                        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
                        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);

                        l_i[0] = l_i[0] * al0 + lsum0;
                        l_i[1] = l_i[1] * al1 + lsum1;
                        m_i[0] = m_new0;
                        m_i[1] = m_new1;

#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            o_reg[j][0] *= al0; o_reg[j][1] *= al0;
                            o_reg[j][2] *= al1; o_reg[j][3] *= al1;
                        }

#if __CUDA_ARCH__ >= 800
                        if constexpr (!IsF32Io) {
                            if (v_vec) fa_cp_async_wait();
                        }
#endif
                        __syncthreads();

                        const uint32_t v_ld_r = tx & 15u;
#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            const uint32_t col_off = j * 8u;
#pragma unroll
                            for (uint32_t kt = 0; kt < SNTiles / 2; ++kt) {
                                uint32_t vb0, vb1;
                                fa_ldmatrix_x2_trans(vb0, vb1, &sKV[kt * 16u + v_ld_r][col_off]);
                                fa_mma_m16n8k16<IsBf16>(
                                    o_reg[j][0], o_reg[j][1], o_reg[j][2], o_reg[j][3],
                                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                                    vb0, vb1);
                            }
                        }
                        if constexpr (SplitO) {
                            const uint32_t or0 = ty * 16u + group_id;
                            const uint32_t or1 = or0 + 8u;
#pragma unroll 4
                            for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                const uint32_t col_off = j * 8u;
                                const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                const float2 p0 = *reinterpret_cast<const float2 *>(&sO_hi[or0][hi_c]);
                                const float2 p1 = *reinterpret_cast<const float2 *>(&sO_hi[or1][hi_c]);
                                float c0 = p0.x * al0, c1 = p0.y * al0;
                                float c2 = p1.x * al1, c3 = p1.y * al1;
#pragma unroll
                                for (uint32_t kt = 0; kt < SNTiles / 2; ++kt) {
                                    uint32_t vb0, vb1;
                                    fa_ldmatrix_x2_trans(vb0, vb1, &sKV[kt * 16u + v_ld_r][col_off]);
                                    fa_mma_m16n8k16<IsBf16>(
                                        c0, c1, c2, c3,
                                        p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                                        vb0, vb1);
                                }
                                *reinterpret_cast<float2 *>(&sO_hi[or0][hi_c]) = make_float2(c0, c1);
                                *reinterpret_cast<float2 *>(&sO_hi[or1][hi_c]) = make_float2(c2, c3);
                            }
                        }
                        __syncthreads();
                    }

                    auto store_pair = [&](IoT *dst, uint32_t c0, float v0, float v1) {
                        if constexpr (!IsF32Io) {
                            const uint32_t packed = pack2_half16<IsBf16>(v0, v1);
                            if (o_align_pair) {
                                *reinterpret_cast<uint32_t *>(dst + c0) = packed;
                            } else {
                                dst[c0] = static_cast<uint16_t>(packed);
                                dst[c0 + 1u] = static_cast<uint16_t>(packed >> 16);
                            }
                        } else {
                            if (o_align_pair) {
                                *reinterpret_cast<float2 *>(dst + c0) = make_float2(v0, v1);
                            } else {
                                dst[c0] = v0;
                                dst[c0 + 1u] = v1;
                            }
                        }
                    };

                    const float inv_l0 = (l_i[0] == 0.0f) ? 0.0f : (1.0f / l_i[0]);
                    const float inv_l1 = (l_i[1] == 0.0f) ? 0.0f : (1.0f / l_i[1]);
                    if (qr0 < Tq) {
                        IoT *po0 = O + q_head_base + uint64_t(qr0) * q_row_stride;
#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            store_pair(po0, j * 8u + tid_in_grp * 2u,
                                       o_reg[j][0] * inv_l0, o_reg[j][1] * inv_l0);
                        }
                        if constexpr (SplitO) {
                            const uint32_t or0 = ty * 16u + group_id;
#pragma unroll 4
                            for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                const float2 p0 = *reinterpret_cast<const float2 *>(&sO_hi[or0][hi_c]);
                                store_pair(po0, j * 8u + tid_in_grp * 2u,
                                           p0.x * inv_l0, p0.y * inv_l0);
                            }
                        }
                        if (LSE && tid_in_grp == 0u) {
                            LSE[bh_tq + qr0] = (l_i[0] == 0.0f) ? -CUDART_INF_F : (m_i[0] + logf(l_i[0]));
                        }
                    }
                    if (qr1 < Tq) {
                        IoT *po1 = O + q_head_base + uint64_t(qr1) * q_row_stride;
#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            store_pair(po1, j * 8u + tid_in_grp * 2u,
                                       o_reg[j][2] * inv_l1, o_reg[j][3] * inv_l1);
                        }
                        if constexpr (SplitO) {
                            const uint32_t or1 = ty * 16u + group_id + 8u;
#pragma unroll 4
                            for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                const float2 p1 = *reinterpret_cast<const float2 *>(&sO_hi[or1][hi_c]);
                                store_pair(po1, j * 8u + tid_in_grp * 2u,
                                           p1.x * inv_l1, p1.y * inv_l1);
                            }
                        }
                        if (LSE && tid_in_grp == 0u) {
                            LSE[bh_tq + qr1] = (l_i[1] == 0.0f) ? -CUDART_INF_F : (m_i[1] + logf(l_i[1]));
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
};
#endif

// Clean scalar fallback for sm_75 BF16 and C++20 host tests (stays <= 44 KB SMEM for all Dh/Warps).
template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps, typename IoT>
struct FlashAttnHalfRunner<Dh, IsBf16, Interleaved, Warps, false, IoT> {
    static constexpr bool IsF32Io = std::is_same_v<IoT, float>;

    static __device__ HEME_FORCEINLINE uint16_t to_h16(IoT v) {
        if constexpr (!IsF32Io) return v;
        else return encode_half16<IsBf16>(v);
    }

    static __device__ HEME_FORCEINLINE IoT from_f32(float v) {
        if constexpr (!IsF32Io) return encode_half16<IsBf16>(v);
        else return v;
    }

    static __device__ HEME_FORCEINLINE void run(
        uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
        const IoT * __restrict__ Q, const IoT * __restrict__ K,
        const IoT * __restrict__ V,
        const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
        IoT * __restrict__ O, float * __restrict__ LSE,
        int32_t window_size, bool causal,
        float dropout_p, uint64_t dropout_seed, uint32_t mask_dtype) {
        static constexpr uint32_t Br = 16 * Warps;
        static constexpr uint32_t NThreads = Warps * 32u;
        static constexpr uint32_t BcFb = 16;
        static constexpr uint32_t DtileFb = 32;

        __shared__ uint16_t sQ[Warps][16][DtileFb];
        __shared__ uint16_t sKV[BcFb][DtileFb];
        __shared__ float sO[Warps][16][Dh];
        __shared__ float sS[Warps][16][BcFb];
        __shared__ uint16_t sP[Warps][16][BcFb];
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
        const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);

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

                    for (uint32_t k0 = 0; k0 < Tk; k0 += BcFb) {
                        if (causal && k0 > q_max_pos) break;
                        if (window_size > 0 && k0 + BcFb <= q_min_pos &&
                            (q_min_pos - (k0 + BcFb - 1u)) >= static_cast<uint32_t>(window_size)) {
                            continue;
                        }

                        for (uint32_t d0 = 0; d0 < Dh; d0 += DtileFb) {
                            for (uint32_t r = 0; r < 16u; ++r) {
                                const uint32_t qr = q_base + ty * 16u + r;
                                sQ[ty][r][tx] = (qr < Tq)
                                    ? to_h16(Q[q_head_base + uint64_t(qr) * q_row_stride + d0 + tx])
                                    : uint16_t(0);
                            }
                            for (uint32_t idx = tid; idx < BcFb * DtileFb; idx += NThreads) {
                                const uint32_t kr = idx >> 5;
                                const uint32_t dc = idx & 31u;
                                const uint32_t k_idx = k0 + kr;
                                sKV[kr][dc] = (k_idx < Tk)
                                    ? to_h16(K[kv_base + uint64_t(k_idx) * kv_row_stride + d0 + dc])
                                    : uint16_t(0);
                            }
                            __syncthreads();

                            for (uint32_t idx = tx; idx < 16u * BcFb; idx += 32u) {
                                const uint32_t r = idx >> 4;
                                const uint32_t c = idx & 15u;
                                float acc = (d0 == 0u) ? 0.0f : sS[ty][r][c];
                                for (uint32_t d = 0; d < DtileFb; ++d) {
                                    acc = fmaf(decode_half16<IsBf16>(sQ[ty][r][d]),
                                               decode_half16<IsBf16>(sKV[c][d]), acc);
                                }
                                sS[ty][r][c] = acc;
                            }
                            __syncthreads();
                        }

                        for (uint32_t r = 0; r < 16u; ++r) {
                            const uint32_t qr = q_base + ty * 16u + r;
                            const uint32_t k_col = k0 + tx;
                            float sv = -CUDART_INF_F;
                            if (tx < BcFb && qr < Tq && k_col < Tk) {
                                const uint32_t q_pos = qr + k_offset;
                                bool allowed = true;
                                if (causal && k_col > q_pos) allowed = false;
                                if (window_size > 0) {
                                    const uint32_t ws = static_cast<uint32_t>(window_size);
                                    if (k_col + ws <= q_pos) allowed = false;
                                    if (!causal && q_pos + ws <= k_col) allowed = false;
                                }
                                if (allowed) {
                                    const uint32_t mr = simple_mask ? qr : ((bh_tq + qr) % mask_rows);
                                    const float mv = mask ? fa_load_mask(mask, uint64_t(mr) * Tk + k_col, mask_dtype) : 0.0f;
                                    sv = (mv != -CUDART_INF_F) ? (sS[ty][r][tx] * scale + mv) : -CUDART_INF_F;
                                }
                            }
                            const float tmax = combine_subwarp<float, true, warp_size>(sv, host_fscratch);
                            const float m_old = sM[ty][r];
                            const float m_new = fmaxf(m_old, tmax);
                            const float al = (m_old == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                                 ? 0.0f : fast_expf(m_old - m_new);
                            float pv = (tx < BcFb && sv != -CUDART_INF_F) ? fast_expf(sv - m_new) : 0.0f;
                            const float lsum = combine_subwarp<float, false, warp_size>(pv, host_fscratch);
                            if (tx < BcFb) {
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

                        for (uint32_t d0 = 0; d0 < Dh; d0 += DtileFb) {
                            for (uint32_t idx = tid; idx < BcFb * DtileFb; idx += NThreads) {
                                const uint32_t kr = idx >> 5;
                                const uint32_t dc = idx & 31u;
                                const uint32_t k_idx = k0 + kr;
                                sKV[kr][dc] = (k_idx < Tk)
                                    ? to_h16(V[kv_base + uint64_t(k_idx) * kv_row_stride + d0 + dc])
                                    : uint16_t(0);
                            }
                            __syncthreads();

                            for (uint32_t idx = tx; idx < 16u * DtileFb; idx += 32u) {
                                const uint32_t r = idx >> 5;
                                const uint32_t dc = idx & 31u;
                                float acc = sO[ty][r][d0 + dc] * sAlpha[ty][r];
                                for (uint32_t k = 0; k < BcFb; ++k) {
                                    acc = fmaf(decode_half16<IsBf16>(sP[ty][r][k]),
                                               decode_half16<IsBf16>(sKV[k][dc]), acc);
                                }
                                sO[ty][r][d0 + dc] = acc;
                            }
                            __syncthreads();
                        }
                    }

                    for (uint32_t r = 0; r < 16u; ++r) {
                        const uint32_t qr = q_base + ty * 16u + r;
                        if (qr < Tq) {
                            const float lv = sL[ty][r];
                            const float inv_l = (lv == 0.0f) ? 0.0f : (1.0f / lv);
                            IoT *po = O + q_head_base + uint64_t(qr) * q_row_stride;
                            for (uint32_t d = tx; d < Dh; d += 32u) {
                                po[d] = from_f32(sO[ty][r][d] * inv_l);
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
};

template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps = 2>
__global__ void flash_attn_wmma_fwd_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const uint16_t * __restrict__ Q, const uint16_t * __restrict__ K,
    const uint16_t * __restrict__ V,
    const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
    uint16_t * __restrict__ O, float * __restrict__ LSE = nullptr,
    int32_t window_size = 0, bool causal = false,
    float dropout_p = 0.0f, uint64_t dropout_seed = 0,
    uint32_t mask_dtype = HE_DTYPE_F32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool UsePtxMma = true;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool UsePtxMma = !IsBf16;
#else
    constexpr bool UsePtxMma = false;
#endif
    FlashAttnHalfRunner<Dh, IsBf16, Interleaved, Warps, UsePtxMma, uint16_t>::run(
        B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE,
        window_size, causal, dropout_p, dropout_seed, mask_dtype);
}

// Tensor Core FlashAttention-2 directly on F32 storage tensors (under HE_MATH_FP16 / HE_MATH_BF16):
// zero extra scratch buffers, zero cast kernels, 128-bit float4 loads -> on-the-fly half2 SMEM pack!
template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps = 2>
__global__ void flash_attn_wmma_f32io_fwd_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const float * __restrict__ Q, const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
    float * __restrict__ O, float * __restrict__ LSE = nullptr,
    int32_t window_size = 0, bool causal = false,
    float dropout_p = 0.0f, uint64_t dropout_seed = 0,
    uint32_t mask_dtype = HE_DTYPE_F32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool UsePtxMma = true;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool UsePtxMma = !IsBf16;
#else
    constexpr bool UsePtxMma = false;
#endif
    FlashAttnHalfRunner<Dh, IsBf16, Interleaved, Warps, UsePtxMma, float>::run(
        B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE,
        window_size, causal, dropout_p, dropout_seed, mask_dtype);
}

// --- Packed Variable-Length FlashAttention Forward (`cu_seqlens`, Dh = 32, 64, 128, 256) ---

// Packed varlen FlashAttention consuming `[total_q, Hq, Dh]` and `[total_kv, Hkv, Dh]` with
// cumulative sequence offsets `cu_seqlens_q[num_seqs + 1]` and `cu_seqlens_k[num_seqs + 1]`.
// Vectorized float4 loads + lean register pressure (<= 64 regs -> 2x SM occupancy) + 0 spills.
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
    const uint32_t tid = ty * 32u + tx;
    const uint32_t group = Hq / Hkv;
    const uint64_t q_row_stride = uint64_t(Hq) * Dh;
    const uint64_t kv_row_stride = uint64_t(Hkv) * Dh;
    const float drop_scale =
        (dropout_p > 0.0f && dropout_p < 1.0f) ? (1.0f / (1.0f - dropout_p)) : 1.0f;
    const bool q_vec4 = aligned16(Q);
    const bool k_vec4 = aligned16(K);
    const bool v_vec4 = aligned16(V);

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
                if (q_vec4) {
                    constexpr uint32_t q_quads = Dh >> 2;
                    for (uint32_t idx = tid; idx < Br * q_quads; idx += Warps * 32u) {
                        const uint32_t lr = idx / q_quads;
                        const uint32_t qd = idx - lr * q_quads;
                        const uint32_t qr = q_base + lr;
                        if (qr < Tq) {
                            const float4 qv = ldg4(reinterpret_cast<const float4 *>(
                                Q + q_head_base + uint64_t(qr) * q_row_stride) + qd);
                            const uint32_t d = qd << 2;
                            sQ[lr][d + 0] = qv.x * scale;
                            sQ[lr][d + 1] = qv.y * scale;
                            sQ[lr][d + 2] = qv.z * scale;
                            sQ[lr][d + 3] = qv.w * scale;
                        }
                    }
                } else {
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t lr = ty * R + r;
                        const uint32_t qr = q_base + lr;
                        if (qr < Tq) {
                            const float *pq = Q + q_head_base + uint64_t(qr) * q_row_stride;
                            for (uint32_t d = tx; d < Dh; d += 32u) sQ[lr][d] = pq[d] * scale;
                        }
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
                        if (k_vec4) {
                            constexpr uint32_t d_quads = Dtile >> 2;
                            for (uint32_t idx = tid; idx < Bc * d_quads; idx += Warps * 32u) {
                                const uint32_t kr = idx / d_quads;
                                const uint32_t qd = idx - kr * d_quads;
                                const uint32_t k_idx = k0 + kr;
                                float4 kv = {0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    kv = ldg4(reinterpret_cast<const float4 *>(
                                        K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off) + qd);
                                }
                                const uint32_t d = qd << 2;
                                sKV[(d + 0) * KStride + kr] = kv.x;
                                sKV[(d + 1) * KStride + kr] = kv.y;
                                sKV[(d + 2) * KStride + kr] = kv.z;
                                sKV[(d + 3) * KStride + kr] = kv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pk = K + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pk[d];
                                } else {
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();
                        if (k_col < Tk) {
#ifdef __CUDACC__
#pragma unroll 4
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
                    for (uint32_t dc = 0; dc < Dchunks; ++dc) {
                        const uint32_t d_off = dc * Dtile;
                        if (v_vec4) {
                            constexpr uint32_t d_quads = Dtile >> 2;
                            for (uint32_t idx = tid; idx < Bc * d_quads; idx += Warps * 32u) {
                                const uint32_t kr = idx / d_quads;
                                const uint32_t qd = idx - kr * d_quads;
                                const uint32_t k_idx = k0 + kr;
                                float4 vv = {0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_idx < Tk) {
                                    vv = ldg4(reinterpret_cast<const float4 *>(
                                        V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off) + qd);
                                }
                                const uint32_t d = qd << 2;
                                sKV[kr * VStride + d + 0] = vv.x;
                                sKV[kr * VStride + d + 1] = vv.y;
                                sKV[kr * VStride + d + 2] = vv.z;
                                sKV[kr * VStride + d + 3] = vv.w;
                            }
                        } else {
                            for (uint32_t kr = ty; kr < Bc; kr += Warps) {
                                const uint32_t k_idx = k0 + kr;
                                if (k_idx < Tk) {
                                    const float *pv = V + kv_base + uint64_t(k_idx) * kv_row_stride + d_off;
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = pv[d];
                                } else {
                                    for (uint32_t d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();
                        for (uint32_t c = 0; c < Dtile / 32; ++c) {
                            const uint32_t d_local = tx + c * 32u;
                            const uint32_t c_reg = dc * (Dtile / 32) + c;
#ifdef __CUDACC__
#pragma unroll 4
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

                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t qr = q_base + ty * R + r;
                    if (qr < Tq) {
                        const float inv_l = (l_i[r] == 0.0f) ? 0.0f : (1.0f / l_i[r]);
                        float *po = O + q_head_base + uint64_t(qr) * q_row_stride;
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

// --- Dedicated PagedAttention Decode Kernel (`HE_PAGED_ATTN`, vectorized F32/F16/BF16) ---

// Block = (32, 8) = 256 threads (8 warps per `(seq, head)`). Grid = (Hq, num_seqs, 1).
// Supports arbitrary `Dh <= 256`, arbitrary context length in O(1) shared memory (9.3 KB),
// MHA & GQA (`Hq % Hkv == 0`), sliding window, power-of-2 block shift, and vectorized
// float4 (F32) / uint2 (4x F16/BF16) KV pool reads with zero inner-loop dtype switch!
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

    const bool pow2_blk = (p.block_size & (p.block_size - 1u)) == 0u;
    uint32_t blk_shift = 0u;
    if (pow2_blk) {
        uint32_t bs = p.block_size;
        while (bs > 1u) { bs >>= 1; ++blk_shift; }
    }
    const uint32_t blk_mask = p.block_size - 1u;
    const bool dh_div4 = (p.Dh & 3u) == 0u;
    const bool f32_vec4 = (p.kv_dtype == HE_DTYPE_F32) && dh_div4 && aligned16(KV_pool);
    const bool f16_vec4 = (p.kv_dtype == HE_DTYPE_F16) && dh_div4 &&
                          ((reinterpret_cast<uintptr_t>(KV_pool) & 7u) == 0u);
    const bool bf16_vec4 = (p.kv_dtype == HE_DTYPE_BF16) && dh_div4 &&
                           ((reinterpret_cast<uintptr_t>(KV_pool) & 7u) == 0u);
    const uint32_t dh_quads = p.Dh >> 2;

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

            for (uint32_t t_base = start_tok; t_base < ctx_len; t_base += Warps) {
                const uint32_t tok = t_base + ty;
                const bool valid_tok = (tok < ctx_len);
                uint64_t k_base = 0;
                uint64_t v_base = 0;
                bool valid_blk = false;
                if (valid_tok) {
                    const uint32_t lblk = pow2_blk ? (tok >> blk_shift) : (tok / p.block_size);
                    const uint32_t boff = pow2_blk ? (tok & blk_mask) : (tok - lblk * p.block_size);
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
                    if (f32_vec4) {
                        const float4 *pk4 = reinterpret_cast<const float4 *>(
                            static_cast<const float *>(KV_pool) + k_base);
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t qd = tx + c * 32u;
                            if (qd < dh_quads) {
                                const float4 kv = ldg4(&pk4[qd]);
                                const uint32_t d = qd << 2;
                                dot = fmaf(sQ[d + 0], kv.x, dot);
                                dot = fmaf(sQ[d + 1], kv.y, dot);
                                dot = fmaf(sQ[d + 2], kv.z, dot);
                                dot = fmaf(sQ[d + 3], kv.w, dot);
                            }
                        }
                    } else if (f16_vec4) {
                        const uint64_t *pk64 = reinterpret_cast<const uint64_t *>(
                            static_cast<const uint16_t *>(KV_pool) + k_base);
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t qd = tx + c * 32u;
                            if (qd < dh_quads) {
                                const uint64_t raw = pk64[qd];
                                const uint32_t d = qd << 2;
                                dot = fmaf(sQ[d + 0], f16_to_f32(static_cast<uint16_t>(raw)), dot);
                                dot = fmaf(sQ[d + 1], f16_to_f32(static_cast<uint16_t>(raw >> 16)), dot);
                                dot = fmaf(sQ[d + 2], f16_to_f32(static_cast<uint16_t>(raw >> 32)), dot);
                                dot = fmaf(sQ[d + 3], f16_to_f32(static_cast<uint16_t>(raw >> 48)), dot);
                            }
                        }
                    } else if (bf16_vec4) {
                        const uint64_t *pk64 = reinterpret_cast<const uint64_t *>(
                            static_cast<const uint16_t *>(KV_pool) + k_base);
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t qd = tx + c * 32u;
                            if (qd < dh_quads) {
                                const uint64_t raw = pk64[qd];
                                const uint32_t d = qd << 2;
                                dot = fmaf(sQ[d + 0], bf16_to_f32(static_cast<uint16_t>(raw)), dot);
                                dot = fmaf(sQ[d + 1], bf16_to_f32(static_cast<uint16_t>(raw >> 16)), dot);
                                dot = fmaf(sQ[d + 2], bf16_to_f32(static_cast<uint16_t>(raw >> 32)), dot);
                                dot = fmaf(sQ[d + 3], bf16_to_f32(static_cast<uint16_t>(raw >> 48)), dot);
                            }
                        }
                    } else {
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
                    if (f32_vec4) {
                        const float4 *pv4 = reinterpret_cast<const float4 *>(
                            static_cast<const float *>(KV_pool) + v_base);
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t qd = tx + c * 32u;
                            if (qd < dh_quads) {
                                const float4 vv = ldg4(&pv4[qd]);
                                acc[c * 4u + 0] = fmaf(pv, vv.x, acc[c * 4u + 0] * al);
                                acc[c * 4u + 1] = fmaf(pv, vv.y, acc[c * 4u + 1] * al);
                                acc[c * 4u + 2] = fmaf(pv, vv.z, acc[c * 4u + 2] * al);
                                acc[c * 4u + 3] = fmaf(pv, vv.w, acc[c * 4u + 3] * al);
                            }
                        }
                    } else if (f16_vec4) {
                        const uint64_t *pv64 = reinterpret_cast<const uint64_t *>(
                            static_cast<const uint16_t *>(KV_pool) + v_base);
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t qd = tx + c * 32u;
                            if (qd < dh_quads) {
                                const uint64_t raw = pv64[qd];
                                acc[c * 4u + 0] = fmaf(pv, f16_to_f32(static_cast<uint16_t>(raw)), acc[c * 4u + 0] * al);
                                acc[c * 4u + 1] = fmaf(pv, f16_to_f32(static_cast<uint16_t>(raw >> 16)), acc[c * 4u + 1] * al);
                                acc[c * 4u + 2] = fmaf(pv, f16_to_f32(static_cast<uint16_t>(raw >> 32)), acc[c * 4u + 2] * al);
                                acc[c * 4u + 3] = fmaf(pv, f16_to_f32(static_cast<uint16_t>(raw >> 48)), acc[c * 4u + 3] * al);
                            }
                        }
                    } else if (bf16_vec4) {
                        const uint64_t *pv64 = reinterpret_cast<const uint64_t *>(
                            static_cast<const uint16_t *>(KV_pool) + v_base);
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 2u; ++c) {
                            const uint32_t qd = tx + c * 32u;
                            if (qd < dh_quads) {
                                const uint64_t raw = pv64[qd];
                                acc[c * 4u + 0] = fmaf(pv, bf16_to_f32(static_cast<uint16_t>(raw)), acc[c * 4u + 0] * al);
                                acc[c * 4u + 1] = fmaf(pv, bf16_to_f32(static_cast<uint16_t>(raw >> 16)), acc[c * 4u + 1] * al);
                                acc[c * 4u + 2] = fmaf(pv, bf16_to_f32(static_cast<uint16_t>(raw >> 32)), acc[c * 4u + 2] * al);
                                acc[c * 4u + 3] = fmaf(pv, bf16_to_f32(static_cast<uint16_t>(raw >> 48)), acc[c * 4u + 3] * al);
                            }
                        }
                    } else {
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
            }

            if (tx == 0) {
                sWarpM[ty] = m_w;
                sWarpL[ty] = l_w;
            }
            if (f32_vec4 || f16_vec4 || bf16_vec4) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0; c < 2u; ++c) {
                    const uint32_t qd = tx + c * 32u;
                    if (qd < dh_quads) {
                        const uint32_t d = qd << 2;
                        sWarpO[ty][d + 0] = acc[c * 4u + 0];
                        sWarpO[ty][d + 1] = acc[c * 4u + 1];
                        sWarpO[ty][d + 2] = acc[c * 4u + 2];
                        sWarpO[ty][d + 3] = acc[c * 4u + 3];
                    }
                }
            } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0; c < 8u; ++c) {
                    const uint32_t d = tx + c * 32u;
                    if (d < p.Dh) sWarpO[ty][d] = acc[c];
                }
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

// GQA-fused PagedAttention decode kernel (G = 2 or 4 Q heads sharing one KV head load, Dh <= 128).
// Cuts KV cache HBM reads by Gx (4x for 4:1 GQA!), hoists page-table lookup to once per KV block,
// uses 128-bit float4 (F32) or 64-bit uint64_t (F16/BF16) loads, 6.4 KB SMEM, 0 spills!
template <uint32_t G>
__global__ void paged_attn_gqa_kernel(
    PagedAttnParams p,
    const void * __restrict__ Q,
    const void * __restrict__ KV_pool,
    const void * __restrict__ meta,
    void * __restrict__ O) {
    static constexpr uint32_t Warps = 8;
    __shared__ float sQ[G][128];
    __shared__ float sWarpM[G][Warps];
    __shared__ float sWarpL[G][Warps];
    __shared__ float sWarpO[Warps][128];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 32u + tx;
    const uint32_t group = p.Hq / p.Hkv;
    const uint32_t num_groups_g = p.Hq / G;
    const uint64_t kv_plane_stride = uint64_t(p.Hkv) * p.block_size * p.Dh;
    const uint64_t kv_block_stride = 2ULL * kv_plane_stride;
    const uint32_t dh_quads = p.Dh >> 2;
    const bool active_lane = (tx < dh_quads);
    const uint32_t d_off = tx << 2;

    const bool is_f32 = (p.kv_dtype == HE_DTYPE_F32);
    const bool is_f16 = (p.kv_dtype == HE_DTYPE_F16);

    for (uint32_t seq = blockIdx.y; seq < p.num_seqs; seq += gridDim.y) {
        const int64_t ctx_i = load_index_i64(meta, p.meta_dtype, seq);
        const uint32_t max_ctx = p.max_blocks_per_seq * p.block_size;
        const uint32_t ctx_len = (ctx_i > 0)
            ? (static_cast<uint64_t>(ctx_i) < max_ctx ? static_cast<uint32_t>(ctx_i) : max_ctx)
            : 0u;
        const uint32_t start_tok =
            (p.sliding_window > 0u && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0u;
        const uint32_t start_blk = start_tok / p.block_size;
        const uint32_t end_blk = (ctx_len + p.block_size - 1u) / p.block_size;

        for (uint32_t gh = blockIdx.x; gh < num_groups_g; gh += gridDim.x) {
            const uint32_t h0 = gh * G;
            const uint32_t h_kv = h0 / group;

            for (uint32_t idx = tid; idx < G * p.Dh; idx += Warps * 32u) {
                const uint32_t g = idx / p.Dh;
                const uint32_t d = idx - g * p.Dh;
                const uint64_t q_off = (uint64_t(seq) * p.Hq + h0 + g) * p.Dh + d;
                sQ[g][d] = load_scalar_as_f32(Q, p.q_dtype, q_off) * p.scale;
            }
            __syncthreads();

            float acc[G][4];
            float m_w[G];
            float l_w[G];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t g = 0; g < G; ++g) {
                m_w[g] = -CUDART_INF_F;
                l_w[g] = 0.0f;
                acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
            }

            const uint64_t meta_seq_base = uint64_t(p.num_seqs) + uint64_t(seq) * p.max_blocks_per_seq;
            for (uint32_t lblk = start_blk; lblk < end_blk; ++lblk) {
                const int64_t pblk_i = load_index_i64(meta, p.meta_dtype, meta_seq_base + lblk);
                if (pblk_i < 0 || static_cast<uint64_t>(pblk_i) >= p.num_blocks) continue;

                const uint32_t blk_tok0 = lblk * p.block_size;
                const uint32_t boff_lo = (blk_tok0 < start_tok) ? (start_tok - blk_tok0) : 0u;
                const uint32_t boff_hi = (blk_tok0 + p.block_size > ctx_len)
                                             ? (ctx_len - blk_tok0) : p.block_size;
                const uint64_t blk_k_base =
                    uint64_t(pblk_i) * kv_block_stride + uint64_t(h_kv) * p.block_size * p.Dh;

                for (uint32_t boff_base = boff_lo; boff_base < boff_hi; boff_base += Warps) {
                    const uint32_t boff = boff_base + ty;
                    const bool valid_tok = (boff < boff_hi);
                    const uint64_t k_base = blk_k_base + uint64_t(boff) * p.Dh;
                    const uint64_t v_base = k_base + kv_plane_stride;

                    float dot[G];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t g = 0; g < G; ++g) dot[g] = 0.0f;

                    if (valid_tok && active_lane) {
                        float4 kv{};
                        if (is_f32) {
                            kv = ldg4(reinterpret_cast<const float4 *>(
                                static_cast<const float *>(KV_pool) + k_base) + tx);
                        } else if (is_f16) {
                            const uint64_t raw = ldg_u64(reinterpret_cast<const uint64_t *>(
                                static_cast<const uint16_t *>(KV_pool) + k_base) + tx);
                            kv = unpack4_f16_bf16<false>(raw);
                        } else {
                            const uint64_t raw = ldg_u64(reinterpret_cast<const uint64_t *>(
                                static_cast<const uint16_t *>(KV_pool) + k_base) + tx);
                            kv = unpack4_f16_bf16<true>(raw);
                        }
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t g = 0; g < G; ++g) {
                            dot[g] = fmaf(sQ[g][d_off + 0u], kv.x,
                                     fmaf(sQ[g][d_off + 1u], kv.y,
                                     fmaf(sQ[g][d_off + 2u], kv.z,
                                          sQ[g][d_off + 3u] * kv.w)));
                        }
                    }

                    float score[G];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t g = 0; g < G; ++g) {
                        score[g] = combine_subwarp<float, false, warp_size>(dot[g], host_fscratch);
                    }

                    if (valid_tok) {
                        float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f, vv3 = 0.0f;
                        if (active_lane) {
                            float4 vv{};
                            if (is_f32) {
                                vv = ldg4(reinterpret_cast<const float4 *>(
                                    static_cast<const float *>(KV_pool) + v_base) + tx);
                            } else if (is_f16) {
                                const uint64_t raw = ldg_u64(reinterpret_cast<const uint64_t *>(
                                    static_cast<const uint16_t *>(KV_pool) + v_base) + tx);
                                vv = unpack4_f16_bf16<false>(raw);
                            } else {
                                const uint64_t raw = ldg_u64(reinterpret_cast<const uint64_t *>(
                                    static_cast<const uint16_t *>(KV_pool) + v_base) + tx);
                                vv = unpack4_f16_bf16<true>(raw);
                            }
                            vv0 = vv.x; vv1 = vv.y; vv2 = vv.z; vv3 = vv.w;
                        }
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t g = 0; g < G; ++g) {
                            const float m_new = fmaxf(m_w[g], score[g]);
                            const float al = (m_w[g] == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                                 ? 0.0f : fast_expf(m_w[g] - m_new);
                            const float pv = fast_expf(score[g] - m_new);
                            l_w[g] = l_w[g] * al + pv;
                            m_w[g] = m_new;
                            if (active_lane) {
                                acc[g][0] = fmaf(pv, vv0, acc[g][0] * al);
                                acc[g][1] = fmaf(pv, vv1, acc[g][1] * al);
                                acc[g][2] = fmaf(pv, vv2, acc[g][2] * al);
                                acc[g][3] = fmaf(pv, vv3, acc[g][3] * al);
                            }
                        }
                    }
                }
            }

            if (tx == 0u) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t g = 0; g < G; ++g) {
                    sWarpM[g][ty] = m_w[g];
                    sWarpL[g][ty] = l_w[g];
                }
            }
            for (uint32_t g = 0; g < G; ++g) {
                if (active_lane) {
                    sWarpO[ty][d_off + 0u] = acc[g][0];
                    sWarpO[ty][d_off + 1u] = acc[g][1];
                    sWarpO[ty][d_off + 2u] = acc[g][2];
                    sWarpO[ty][d_off + 3u] = acc[g][3];
                }
                __syncthreads();
                if (tid < p.Dh) {
                    float m_all = -CUDART_INF_F;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t w = 0; w < Warps; ++w) {
                        if (sWarpL[g][w] > 0.0f) m_all = fmaxf(m_all, sWarpM[g][w]);
                    }
                    float l_all = 0.0f;
                    float o_all = 0.0f;
                    if (m_all != -CUDART_INF_F) {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t w = 0; w < Warps; ++w) {
                            if (sWarpL[g][w] > 0.0f) {
                                const float scale_w = fast_expf(sWarpM[g][w] - m_all);
                                l_all += sWarpL[g][w] * scale_w;
                                o_all = fmaf(sWarpO[w][tid], scale_w, o_all);
                            }
                        }
                    }
                    const float out_v = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
                    const uint64_t o_base = (uint64_t(seq) * p.Hq + h0 + g) * p.Dh;
                    store_f32_as_scalar(O, p.out_dtype, o_base + tid, out_v);
                }
                __syncthreads();
            }
        }
    }
}

// --- FlashAttention-2 Tensor Core FP16 / BF16 Backward (dQ + dK/dV, Dh = 32, 64, 128, 256) ---

template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps, bool UsePtxMma>
struct FlashAttnHalfBwdDqRunner;

template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps, bool UsePtxMma>
struct FlashAttnHalfBwdDkvRunner;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// PTX mma.sync.m16n8k16 + ldmatrix FP16/BF16 FlashAttention Backward Pass 1:
// computes D_i = dot(dO_i, O_i), optional LSE_i, and dQ with zero O(T^2) memory & zero spills!
template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps>
struct FlashAttnHalfBwdDqRunner<Dh, IsBf16, Interleaved, Warps, true> {
    static __device__ HEME_FORCEINLINE void run(
        uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
        const uint16_t * __restrict__ Q, const uint16_t * __restrict__ K,
        const uint16_t * __restrict__ V, const uint16_t * __restrict__ O,
        const uint16_t * __restrict__ dO,
        const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
        const float * __restrict__ lse_in,
        uint16_t * __restrict__ dQ, float * __restrict__ lse_out, float * __restrict__ D_out,
        uint32_t mask_dtype) {
        static constexpr uint32_t Br = 16 * Warps;
        static constexpr uint32_t Bc = (Dh >= 128) ? 16 : 32;
        static constexpr uint32_t SmemStride = Dh + 8;
        static constexpr uint32_t NThreads = Warps * 32u;
        static constexpr uint32_t ONTiles = Dh / 8;
        static constexpr uint32_t SNTiles = Bc / 8;
        static constexpr bool SplitO = (Dh > 128);
        static constexpr uint32_t RegONTiles = SplitO ? 16u : ONTiles;
        static constexpr uint32_t SmemOCols = SplitO ? (Dh - 128u) : 1u;
        static constexpr uint32_t SmemOStride = SplitO ? (SmemOCols + 8u) : 1u;

        __shared__ alignas(16) uint16_t sQ[Br][SmemStride];
        __shared__ alignas(16) uint16_t sdO[Br][SmemStride];
        __shared__ alignas(16) uint16_t sKV[Bc][SmemStride];
        __shared__ alignas(8) float sDQ_hi[SplitO ? Br : 1][SmemOStride];
        __shared__ float sD_row[Br];
        __shared__ float sLse_row[Br];
        __shared__ uint32_t sActive[Warps];

        const uint32_t tx = threadIdx.x;
        const uint32_t ty = threadIdx.y;
        const uint32_t tid = ty * 32u + tx;
        const uint32_t group_id = tx >> 2;
        const uint32_t tid_in_grp = tx & 3u;
        const float scale = *scale_ptr;
        const uint32_t group = Hq / Hkv;
        const uint64_t q_hd = uint64_t(Hq) * Dh;
        const uint64_t kv_hd = uint64_t(Hkv) * Dh;
        const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
        const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
        const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);
        const bool dq_align4 = aligned4(dQ);

        auto load_tile_16 = [&](uint16_t dst_tile[][SmemStride], uint32_t rows_tile,
                                const uint16_t *src_base, uint64_t row_stride,
                                uint32_t row_start_idx, uint32_t row_limit) {
            for (uint32_t idx = tid; idx < rows_tile * Dh; idx += NThreads) {
                const uint32_t r = idx / Dh;
                const uint32_t c = idx - r * Dh;
                const uint32_t gr = row_start_idx + r;
                dst_tile[r][c] = (gr < row_limit) ? src_base[uint64_t(gr) * row_stride + c] : uint16_t(0);
            }
        };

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
                    load_tile_16(sQ, Br, Q + q_head_base, q_row_stride, q_base, Tq);
                    load_tile_16(sdO, Br, dO + q_head_base, q_row_stride, q_base, Tq);
                    // Compute D_i = dot(dO_i, O_i) per warp row.
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const uint32_t lr = ty * 16u + r;
                        const uint32_t qr = q_base + lr;
                        float dot = 0.0f;
                        if (qr < Tq) {
                            const uint16_t *po = O + q_head_base + uint64_t(qr) * q_row_stride;
                            const uint16_t *pdo = dO + q_head_base + uint64_t(qr) * q_row_stride;
                            for (uint32_t d = tx; d < Dh; d += 32u) {
                                dot = fmaf(decode_half16<IsBf16>(pdo[d]),
                                           decode_half16<IsBf16>(po[d]), dot);
                            }
                        }
                        for (unsigned off = 16u; off; off >>= 1) {
                            dot += __shfl_xor_sync(0xffffffffu, dot, off);
                        }
                        if (tx == 0u) {
                            sD_row[lr] = dot;
                            if (qr < Tq && D_out) D_out[bh_tq + qr] = dot;
                            sLse_row[lr] = (qr < Tq && lse_in) ? lse_in[bh_tq + qr] : -CUDART_INF_F;
                        }
                    }
                    if constexpr (SplitO) {
                        for (uint32_t idx = tid; idx < Br * SmemOCols; idx += NThreads) {
                            const uint32_t r = idx / SmemOCols;
                            const uint32_t c = idx - r * SmemOCols;
                            sDQ_hi[r][c] = 0.0f;
                        }
                    }
                    __syncthreads();

                    const uint32_t qr0 = q_base + ty * 16u + group_id;
                    const uint32_t qr1 = qr0 + 8u;
                    const uint32_t mr0 = (mask && qr0 < Tq)
                        ? (simple_mask ? qr0 : ((bh_tq + qr0) % mask_rows)) : 0u;
                    const uint32_t mr1 = (mask && qr1 < Tq)
                        ? (simple_mask ? qr1 : ((bh_tq + qr1) % mask_rows)) : 0u;
                    const uint32_t q_ld_r = ty * 16u + (tx & 15u);
                    const uint32_t q_ld_c = (tx >> 4) << 3;
                    const uint32_t k_ld_r_off = tx & 7u;
                    const uint32_t k_ld_c_off = ((tx >> 3) & 1u) << 3;
                    const uint32_t v_ld_r = tx & 15u;

                    // Optional LSE recomputation if `lse_in == nullptr`.
                    if (!lse_in) {
                        float m_i[2] = {-CUDART_INF_F, -CUDART_INF_F};
                        float l_i[2] = {0.0f, 0.0f};
                        for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                            load_tile_16(sKV, Bc, K + kv_base, kv_row_stride, k0, Tk);
                            __syncthreads();
                            float s_reg[SNTiles][4];
#pragma unroll
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                s_reg[nt][0] = 0.0f; s_reg[nt][1] = 0.0f;
                                s_reg[nt][2] = 0.0f; s_reg[nt][3] = 0.0f;
                            }
                            for (uint32_t d0 = 0; d0 < Dh; d0 += 16u) {
                                uint32_t q0, q1, q2, q3;
                                fa_ldmatrix_x4(q0, q1, q2, q3, &sQ[q_ld_r][d0 + q_ld_c]);
#pragma unroll
                                for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                    uint32_t kb0, kb1;
                                    fa_ldmatrix_x2(kb0, kb1, &sKV[nt * 8u + k_ld_r_off][d0 + k_ld_c_off]);
                                    fa_mma_m16n8k16<IsBf16>(
                                        s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                                        q0, q1, q2, q3, kb0, kb1);
                                }
                            }
                            __syncthreads();
                            auto mask_sv = [&](uint32_t qr, uint32_t mr, uint32_t kc, float sv) -> float {
                                if (qr >= Tq || kc >= Tk) return -CUDART_INF_F;
                                if (mask) {
                                    const float mv = fa_load_mask(mask, uint64_t(mr) * Tk + kc, mask_dtype);
                                    return (mv != -CUDART_INF_F) ? (sv * scale + mv) : -CUDART_INF_F;
                                }
                                return sv * scale;
                            };
                            float rmax0 = -CUDART_INF_F, rmax1 = -CUDART_INF_F;
#pragma unroll
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                const uint32_t kc0 = k0 + nt * 8u + tid_in_grp * 2u;
                                const uint32_t kc1 = kc0 + 1u;
                                s_reg[nt][0] = mask_sv(qr0, mr0, kc0, s_reg[nt][0]);
                                s_reg[nt][1] = mask_sv(qr0, mr0, kc1, s_reg[nt][1]);
                                s_reg[nt][2] = mask_sv(qr1, mr1, kc0, s_reg[nt][2]);
                                s_reg[nt][3] = mask_sv(qr1, mr1, kc1, s_reg[nt][3]);
                                rmax0 = fmaxf(rmax0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
                                rmax1 = fmaxf(rmax1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
                            }
                            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                            const float m_new0 = fmaxf(m_i[0], rmax0);
                            const float m_new1 = fmaxf(m_i[1], rmax1);
                            const float al0 = (m_i[0] == -CUDART_INF_F || m_new0 == -CUDART_INF_F)
                                                  ? 0.0f : fast_expf(m_i[0] - m_new0);
                            const float al1 = (m_i[1] == -CUDART_INF_F || m_new1 == -CUDART_INF_F)
                                                  ? 0.0f : fast_expf(m_i[1] - m_new1);
                            float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                lsum0 += (s_reg[nt][0] == -CUDART_INF_F ? 0.0f : fast_expf(s_reg[nt][0] - m_new0)) +
                                         (s_reg[nt][1] == -CUDART_INF_F ? 0.0f : fast_expf(s_reg[nt][1] - m_new0));
                                lsum1 += (s_reg[nt][2] == -CUDART_INF_F ? 0.0f : fast_expf(s_reg[nt][2] - m_new1)) +
                                         (s_reg[nt][3] == -CUDART_INF_F ? 0.0f : fast_expf(s_reg[nt][3] - m_new1));
                            }
                            lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
                            lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
                            lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
                            lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
                            l_i[0] = l_i[0] * al0 + lsum0;
                            l_i[1] = l_i[1] * al1 + lsum1;
                            m_i[0] = m_new0;
                            m_i[1] = m_new1;
                        }
                        if (tid_in_grp == 0u) {
                            const float lse0 = (l_i[0] == 0.0f) ? -CUDART_INF_F : (m_i[0] + logf(l_i[0]));
                            const float lse1 = (l_i[1] == 0.0f) ? -CUDART_INF_F : (m_i[1] + logf(l_i[1]));
                            sLse_row[ty * 16u + group_id] = lse0;
                            sLse_row[ty * 16u + group_id + 8u] = lse1;
                            if (lse_out && qr0 < Tq) lse_out[bh_tq + qr0] = lse0;
                            if (lse_out && qr1 < Tq) lse_out[bh_tq + qr1] = lse1;
                        }
                        __syncthreads();
                    }

                    const float d_val0 = sD_row[ty * 16u + group_id];
                    const float d_val1 = sD_row[ty * 16u + group_id + 8u];
                    const float lse_val0 = sLse_row[ty * 16u + group_id];
                    const float lse_val1 = sLse_row[ty * 16u + group_id + 8u];

                    float dq_reg[RegONTiles][4];
#pragma unroll
                    for (uint32_t j = 0; j < RegONTiles; ++j) {
                        dq_reg[j][0] = 0.0f; dq_reg[j][1] = 0.0f;
                        dq_reg[j][2] = 0.0f; dq_reg[j][3] = 0.0f;
                    }

                    for (uint32_t k0 = 0; k0 < Tk; k0 += Bc) {
                        if (mask) {
                            bool any_w = false;
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                const uint32_t kc0 = k0 + nt * 8u + tid_in_grp * 2u;
                                const uint32_t kc1 = kc0 + 1u;
                                if (qr0 < Tq) {
                                    if (kc0 < Tk && fa_load_mask(mask, uint64_t(mr0) * Tk + kc0, mask_dtype) != -CUDART_INF_F) any_w = true;
                                    if (kc1 < Tk && fa_load_mask(mask, uint64_t(mr0) * Tk + kc1, mask_dtype) != -CUDART_INF_F) any_w = true;
                                }
                                if (qr1 < Tq) {
                                    if (kc0 < Tk && fa_load_mask(mask, uint64_t(mr1) * Tk + kc0, mask_dtype) != -CUDART_INF_F) any_w = true;
                                    if (kc1 < Tk && fa_load_mask(mask, uint64_t(mr1) * Tk + kc1, mask_dtype) != -CUDART_INF_F) any_w = true;
                                }
                            }
                            if (tx == 0u) sActive[ty] = __any_sync(0xffffffffu, any_w) ? 1u : 0u;
                            __syncthreads();
                            uint32_t any_blk = 0u;
#pragma unroll
                            for (uint32_t w = 0; w < Warps; ++w) any_blk |= sActive[w];
                            if (!any_blk) continue;
                        }

                        // 1) S = Q @ K^T
                        load_tile_16(sKV, Bc, K + kv_base, kv_row_stride, k0, Tk);
                        __syncthreads();
                        float s_reg[SNTiles][4];
                        float dp_reg[SNTiles][4];
#pragma unroll
                        for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                            s_reg[nt][0] = 0.0f; s_reg[nt][1] = 0.0f; s_reg[nt][2] = 0.0f; s_reg[nt][3] = 0.0f;
                            dp_reg[nt][0] = 0.0f; dp_reg[nt][1] = 0.0f; dp_reg[nt][2] = 0.0f; dp_reg[nt][3] = 0.0f;
                        }
                        for (uint32_t d0 = 0; d0 < Dh; d0 += 16u) {
                            uint32_t q0, q1, q2, q3;
                            fa_ldmatrix_x4(q0, q1, q2, q3, &sQ[q_ld_r][d0 + q_ld_c]);
#pragma unroll
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                uint32_t kb0, kb1;
                                fa_ldmatrix_x2(kb0, kb1, &sKV[nt * 8u + k_ld_r_off][d0 + k_ld_c_off]);
                                fa_mma_m16n8k16<IsBf16>(
                                    s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                                    q0, q1, q2, q3, kb0, kb1);
                            }
                        }
                        __syncthreads();

                        // 2) dP = dO @ V^T
                        load_tile_16(sKV, Bc, V + kv_base, kv_row_stride, k0, Tk);
                        __syncthreads();
                        for (uint32_t d0 = 0; d0 < Dh; d0 += 16u) {
                            uint32_t do0, do1, do2, do3;
                            fa_ldmatrix_x4(do0, do1, do2, do3, &sdO[q_ld_r][d0 + q_ld_c]);
#pragma unroll
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                uint32_t vb0, vb1;
                                fa_ldmatrix_x2(vb0, vb1, &sKV[nt * 8u + k_ld_r_off][d0 + k_ld_c_off]);
                                fa_mma_m16n8k16<IsBf16>(
                                    dp_reg[nt][0], dp_reg[nt][1], dp_reg[nt][2], dp_reg[nt][3],
                                    do0, do1, do2, do3, vb0, vb1);
                            }
                        }
                        __syncthreads();

                        // 3) Pack dS = P * (dP - D) * scale into register operand A for mma.sync.
                        auto calc_ds = [&](uint32_t qr, uint32_t mr, uint32_t kc,
                                           float sv, float dpv, float lsev, float dv) -> float {
                            if (qr >= Tq || kc >= Tk || lsev == -CUDART_INF_F) return 0.0f;
                            const float mv = mask ? fa_load_mask(mask, uint64_t(mr) * Tk + kc, mask_dtype) : 0.0f;
                            if (mv == -CUDART_INF_F) return 0.0f;
                            const float pv = fast_expf((sv * scale + mv) - lsev);
                            return pv * (dpv - dv) * scale;
                        };
                        uint32_t ds_reg[SNTiles / 2][4];
#pragma unroll
                        for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                            const uint32_t kc0 = k0 + nt * 8u + tid_in_grp * 2u;
                            const uint32_t kc1 = kc0 + 1u;
                            const float ds00 = calc_ds(qr0, mr0, kc0, s_reg[nt][0], dp_reg[nt][0], lse_val0, d_val0);
                            const float ds01 = calc_ds(qr0, mr0, kc1, s_reg[nt][1], dp_reg[nt][1], lse_val0, d_val0);
                            const float ds10 = calc_ds(qr1, mr1, kc0, s_reg[nt][2], dp_reg[nt][2], lse_val1, d_val1);
                            const float ds11 = calc_ds(qr1, mr1, kc1, s_reg[nt][3], dp_reg[nt][3], lse_val1, d_val1);
                            const uint32_t kt = nt >> 1;
                            const uint32_t half_off = (nt & 1u) << 1;
                            ds_reg[kt][half_off + 0] = pack2_half16<IsBf16>(ds00, ds01);
                            ds_reg[kt][half_off + 1] = pack2_half16<IsBf16>(ds10, ds11);
                        }

                        // 4) Reload K into sKV and accumulate dQ += dS @ K.
                        load_tile_16(sKV, Bc, K + kv_base, kv_row_stride, k0, Tk);
                        __syncthreads();
#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            const uint32_t col_off = j * 8u;
#pragma unroll
                            for (uint32_t kt = 0; kt < SNTiles / 2; ++kt) {
                                uint32_t kb0, kb1;
                                fa_ldmatrix_x2_trans(kb0, kb1, &sKV[kt * 16u + v_ld_r][col_off]);
                                fa_mma_m16n8k16<IsBf16>(
                                    dq_reg[j][0], dq_reg[j][1], dq_reg[j][2], dq_reg[j][3],
                                    ds_reg[kt][0], ds_reg[kt][1], ds_reg[kt][2], ds_reg[kt][3],
                                    kb0, kb1);
                            }
                        }
                        if constexpr (SplitO) {
                            const uint32_t or0 = ty * 16u + group_id;
                            const uint32_t or1 = or0 + 8u;
                            for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                const uint32_t col_off = j * 8u;
                                const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                const float2 p0 = *reinterpret_cast<const float2 *>(&sDQ_hi[or0][hi_c]);
                                const float2 p1 = *reinterpret_cast<const float2 *>(&sDQ_hi[or1][hi_c]);
                                float c0 = p0.x, c1 = p0.y, c2 = p1.x, c3 = p1.y;
#pragma unroll
                                for (uint32_t kt = 0; kt < SNTiles / 2; ++kt) {
                                    uint32_t kb0, kb1;
                                    fa_ldmatrix_x2_trans(kb0, kb1, &sKV[kt * 16u + v_ld_r][col_off]);
                                    fa_mma_m16n8k16<IsBf16>(
                                        c0, c1, c2, c3,
                                        ds_reg[kt][0], ds_reg[kt][1], ds_reg[kt][2], ds_reg[kt][3],
                                        kb0, kb1);
                                }
                                *reinterpret_cast<float2 *>(&sDQ_hi[or0][hi_c]) = make_float2(c0, c1);
                                *reinterpret_cast<float2 *>(&sDQ_hi[or1][hi_c]) = make_float2(c2, c3);
                            }
                        }
                        __syncthreads();
                    }

                    auto store_pair = [&](uint16_t *dst, uint32_t c0, float v0, float v1) {
                        const uint32_t packed = pack2_half16<IsBf16>(v0, v1);
                        if (dq_align4) *reinterpret_cast<uint32_t *>(dst + c0) = packed;
                        else {
                            dst[c0] = static_cast<uint16_t>(packed);
                            dst[c0 + 1u] = static_cast<uint16_t>(packed >> 16);
                        }
                    };
                    if (qr0 < Tq) {
                        uint16_t *pdq0 = dQ + q_head_base + uint64_t(qr0) * q_row_stride;
#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            store_pair(pdq0, j * 8u + tid_in_grp * 2u, dq_reg[j][0], dq_reg[j][1]);
                        }
                        if constexpr (SplitO) {
                            const uint32_t or0 = ty * 16u + group_id;
                            for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                const float2 p0 = *reinterpret_cast<const float2 *>(&sDQ_hi[or0][hi_c]);
                                store_pair(pdq0, j * 8u + tid_in_grp * 2u, p0.x, p0.y);
                            }
                        }
                    }
                    if (qr1 < Tq) {
                        uint16_t *pdq1 = dQ + q_head_base + uint64_t(qr1) * q_row_stride;
#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            store_pair(pdq1, j * 8u + tid_in_grp * 2u, dq_reg[j][2], dq_reg[j][3]);
                        }
                        if constexpr (SplitO) {
                            const uint32_t or1 = ty * 16u + group_id + 8u;
                            for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                const float2 p1 = *reinterpret_cast<const float2 *>(&sDQ_hi[or1][hi_c]);
                                store_pair(pdq1, j * 8u + tid_in_grp * 2u, p1.x, p1.y);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
};

// PTX mma.sync.m16n8k16 + ldmatrix FP16/BF16 FlashAttention Backward Pass 2:
// computes dK and dV across MHA & GQA groups with zero atomics and zero register spills!
template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps>
struct FlashAttnHalfBwdDkvRunner<Dh, IsBf16, Interleaved, Warps, true> {
    static __device__ HEME_FORCEINLINE void run(
        uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
        const uint16_t * __restrict__ Q, const uint16_t * __restrict__ K,
        const uint16_t * __restrict__ V, const uint16_t * __restrict__ dO,
        const float * __restrict__ lse, const float * __restrict__ D,
        const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
        uint16_t * __restrict__ dK, uint16_t * __restrict__ dV,
        uint32_t mask_dtype) {
        static constexpr uint32_t Bc = 16 * Warps;
        static constexpr uint32_t Br = 16;
        static constexpr uint32_t SmemStride = Dh + 8;
        static constexpr uint32_t NThreads = Warps * 32u;
        static constexpr uint32_t ONTiles = Dh / 8;
        static constexpr uint32_t SNTiles = Br / 8; // 2
        static constexpr bool SplitAcc = (Dh >= 128);
        static constexpr uint32_t RegONTiles = (Dh == 256) ? 12u : ((Dh == 128) ? 8u : ONTiles);
        static constexpr uint32_t SmemAccCols = SplitAcc ? (Dh - RegONTiles * 8u) : 1u;
        static constexpr uint32_t SmemAccStride = SplitAcc ? (SmemAccCols + 2u) : 1u;

        __shared__ alignas(16) uint16_t sK[Bc][SmemStride];
        __shared__ alignas(16) uint16_t sV[Bc][SmemStride];
        __shared__ alignas(16) uint16_t sQBuf[Br][SmemStride];
        __shared__ alignas(8) float sDK_hi[SplitAcc ? Bc : 1][SmemAccStride];
        __shared__ alignas(8) float sDV_hi[SplitAcc ? Bc : 1][SmemAccStride];
        __shared__ float sLse[Br];
        __shared__ float sD[Br];
        __shared__ uint32_t sActive[Warps];

        const uint32_t tx = threadIdx.x;
        const uint32_t ty = threadIdx.y;
        const uint32_t tid = ty * 32u + tx;
        const uint32_t group_id = tx >> 2;
        const uint32_t tid_in_grp = tx & 3u;
        const float scale = *scale_ptr;
        const uint32_t group = Hq / Hkv;
        const uint64_t q_hd = uint64_t(Hq) * Dh;
        const uint64_t kv_hd = uint64_t(Hkv) * Dh;
        const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
        const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
        const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);
        const bool dk_align4 = aligned4(dK);
        const bool dv_align4 = aligned4(dV);

        auto load_tile_16 = [&](uint16_t dst_tile[][SmemStride], uint32_t rows_tile,
                                const uint16_t *src_base, uint64_t row_stride,
                                uint32_t row_start_idx, uint32_t row_limit) {
            for (uint32_t idx = tid; idx < rows_tile * Dh; idx += NThreads) {
                const uint32_t r = idx / Dh;
                const uint32_t c = idx - r * Dh;
                const uint32_t gr = row_start_idx + r;
                dst_tile[r][c] = (gr < row_limit) ? src_base[uint64_t(gr) * row_stride + c] : uint16_t(0);
            }
        };

        const uint32_t kv_ld_r = ty * 16u + (tx & 15u);
        const uint32_t kv_ld_c = (tx >> 4) << 3;
        const uint32_t q_ld_r_off = tx & 7u;
        const uint32_t q_ld_c_off = ((tx >> 3) & 1u) << 3;
        const uint32_t trans_ld_r = tx & 15u;

        for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
            for (uint32_t h_kv = blockIdx.y; h_kv < Hkv; h_kv += gridDim.y) {
                const uint64_t kv_base = Interleaved
                    ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                    : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;

                for (uint32_t k_base = blockIdx.x * Bc; k_base < Tk; k_base += gridDim.x * Bc) {
                    load_tile_16(sK, Bc, K + kv_base, kv_row_stride, k_base, Tk);
                    load_tile_16(sV, Bc, V + kv_base, kv_row_stride, k_base, Tk);

                    float dk_reg[RegONTiles][4];
                    float dv_reg[RegONTiles][4];
#pragma unroll
                    for (uint32_t j = 0; j < RegONTiles; ++j) {
                        dk_reg[j][0] = 0.0f; dk_reg[j][1] = 0.0f; dk_reg[j][2] = 0.0f; dk_reg[j][3] = 0.0f;
                        dv_reg[j][0] = 0.0f; dv_reg[j][1] = 0.0f; dv_reg[j][2] = 0.0f; dv_reg[j][3] = 0.0f;
                    }
                    if constexpr (SplitAcc) {
                        for (uint32_t idx = tid; idx < Bc * SmemAccCols; idx += NThreads) {
                            const uint32_t r = idx / SmemAccCols;
                            const uint32_t c = idx - r * SmemAccCols;
                            sDK_hi[r][c] = 0.0f;
                            sDV_hi[r][c] = 0.0f;
                        }
                    }
                    __syncthreads();

                    const uint32_t kr0 = k_base + ty * 16u + group_id;
                    const uint32_t kr1 = kr0 + 8u;

                    for (uint32_t g = 0; g < group; ++g) {
                        const uint32_t h = h_kv * group + g;
                        const uint64_t q_head_base = Interleaved
                            ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                            : (uint64_t(b) * Hq + h) * Tq * Dh;
                        const uint32_t bh_tq = (b * Hq + h) * Tq;

                        for (uint32_t q0 = 0; q0 < Tq; q0 += Br) {
                            if (mask) {
                                bool any_w = false;
                                for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                    const uint32_t qc0 = q0 + nt * 8u + tid_in_grp * 2u;
                                    const uint32_t qc1 = qc0 + 1u;
                                    if (qc0 < Tq) {
                                        const uint32_t mr = simple_mask ? qc0 : ((bh_tq + qc0) % mask_rows);
                                        if (kr0 < Tk && fa_load_mask(mask, uint64_t(mr) * Tk + kr0, mask_dtype) != -CUDART_INF_F) any_w = true;
                                        if (kr1 < Tk && fa_load_mask(mask, uint64_t(mr) * Tk + kr1, mask_dtype) != -CUDART_INF_F) any_w = true;
                                    }
                                    if (qc1 < Tq) {
                                        const uint32_t mr = simple_mask ? qc1 : ((bh_tq + qc1) % mask_rows);
                                        if (kr0 < Tk && fa_load_mask(mask, uint64_t(mr) * Tk + kr0, mask_dtype) != -CUDART_INF_F) any_w = true;
                                        if (kr1 < Tk && fa_load_mask(mask, uint64_t(mr) * Tk + kr1, mask_dtype) != -CUDART_INF_F) any_w = true;
                                    }
                                }
                                if (tx == 0u) sActive[ty] = __any_sync(0xffffffffu, any_w) ? 1u : 0u;
                                __syncthreads();
                                uint32_t any_blk = 0u;
#pragma unroll
                                for (uint32_t w = 0; w < Warps; ++w) any_blk |= sActive[w];
                                if (!any_blk) continue;
                            }

                            if (tid < Br) {
                                const uint32_t qr = q0 + tid;
                                sLse[tid] = (qr < Tq) ? lse[bh_tq + qr] : -CUDART_INF_F;
                                sD[tid] = (qr < Tq) ? D[bh_tq + qr] : 0.0f;
                            }

                            // 1) S^T = K @ Q^T
                            load_tile_16(sQBuf, Br, Q + q_head_base, q_row_stride, q0, Tq);
                            __syncthreads();
                            float s_reg[SNTiles][4];
                            float dp_reg[SNTiles][4];
#pragma unroll
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                s_reg[nt][0] = 0.0f; s_reg[nt][1] = 0.0f; s_reg[nt][2] = 0.0f; s_reg[nt][3] = 0.0f;
                                dp_reg[nt][0] = 0.0f; dp_reg[nt][1] = 0.0f; dp_reg[nt][2] = 0.0f; dp_reg[nt][3] = 0.0f;
                            }
                            for (uint32_t d0 = 0; d0 < Dh; d0 += 16u) {
                                uint32_t k0r, k1r, k2r, k3r;
                                fa_ldmatrix_x4(k0r, k1r, k2r, k3r, &sK[kv_ld_r][d0 + kv_ld_c]);
#pragma unroll
                                for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                    uint32_t qb0, qb1;
                                    fa_ldmatrix_x2(qb0, qb1, &sQBuf[nt * 8u + q_ld_r_off][d0 + q_ld_c_off]);
                                    fa_mma_m16n8k16<IsBf16>(
                                        s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                                        k0r, k1r, k2r, k3r, qb0, qb1);
                                }
                            }
                            __syncthreads();

                            // 2) dP^T = V @ dO^T (keep dO in sQBuf for step 4!)
                            load_tile_16(sQBuf, Br, dO + q_head_base, q_row_stride, q0, Tq);
                            __syncthreads();
                            for (uint32_t d0 = 0; d0 < Dh; d0 += 16u) {
                                uint32_t v0r, v1r, v2r, v3r;
                                fa_ldmatrix_x4(v0r, v1r, v2r, v3r, &sV[kv_ld_r][d0 + kv_ld_c]);
#pragma unroll
                                for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                    uint32_t dob0, dob1;
                                    fa_ldmatrix_x2(dob0, dob1, &sQBuf[nt * 8u + q_ld_r_off][d0 + q_ld_c_off]);
                                    fa_mma_m16n8k16<IsBf16>(
                                        dp_reg[nt][0], dp_reg[nt][1], dp_reg[nt][2], dp_reg[nt][3],
                                        v0r, v1r, v2r, v3r, dob0, dob1);
                                }
                            }

                            // 3) Pack P^T and dS^T into MMA operand A registers.
                            auto calc_p_ds = [&](uint32_t kr, uint32_t ql, float sv, float dpv,
                                                 float &p_out, float &ds_out) {
                                const uint32_t qc = q0 + ql;
                                const float lsev = sLse[ql];
                                if (kr >= Tk || qc >= Tq || lsev == -CUDART_INF_F) {
                                    p_out = 0.0f; ds_out = 0.0f; return;
                                }
                                float mv = 0.0f;
                                if (mask) {
                                    const uint32_t mr = simple_mask ? qc : ((bh_tq + qc) % mask_rows);
                                    mv = fa_load_mask(mask, uint64_t(mr) * Tk + kr, mask_dtype);
                                    if (mv == -CUDART_INF_F) { p_out = 0.0f; ds_out = 0.0f; return; }
                                }
                                p_out = fast_expf((sv * scale + mv) - lsev);
                                ds_out = p_out * (dpv - sD[ql]) * scale;
                            };
                            uint32_t pt_reg[4], dst_reg[4];
#pragma unroll
                            for (uint32_t nt = 0; nt < SNTiles; ++nt) {
                                const uint32_t ql0 = nt * 8u + tid_in_grp * 2u;
                                const uint32_t ql1 = ql0 + 1u;
                                float p00, ds00, p01, ds01, p10, ds10, p11, ds11;
                                calc_p_ds(kr0, ql0, s_reg[nt][0], dp_reg[nt][0], p00, ds00);
                                calc_p_ds(kr0, ql1, s_reg[nt][1], dp_reg[nt][1], p01, ds01);
                                calc_p_ds(kr1, ql0, s_reg[nt][2], dp_reg[nt][2], p10, ds10);
                                calc_p_ds(kr1, ql1, s_reg[nt][3], dp_reg[nt][3], p11, ds11);
                                const uint32_t half_off = nt << 1;
                                pt_reg[half_off + 0] = pack2_half16<IsBf16>(p00, p01);
                                pt_reg[half_off + 1] = pack2_half16<IsBf16>(p10, p11);
                                dst_reg[half_off + 0] = pack2_half16<IsBf16>(ds00, ds01);
                                dst_reg[half_off + 1] = pack2_half16<IsBf16>(ds10, ds11);
                            }

                            // 4) dV += P^T @ dO (dO is already resident in sQBuf!).
#pragma unroll
                            for (uint32_t j = 0; j < RegONTiles; ++j) {
                                uint32_t dob0, dob1;
                                fa_ldmatrix_x2_trans(dob0, dob1, &sQBuf[trans_ld_r][j * 8u]);
                                fa_mma_m16n8k16<IsBf16>(
                                    dv_reg[j][0], dv_reg[j][1], dv_reg[j][2], dv_reg[j][3],
                                    pt_reg[0], pt_reg[1], pt_reg[2], pt_reg[3], dob0, dob1);
                            }
                            if constexpr (SplitAcc) {
                                const uint32_t or0 = ty * 16u + group_id;
                                const uint32_t or1 = or0 + 8u;
                                for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                    const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                    const float2 p0 = *reinterpret_cast<const float2 *>(&sDV_hi[or0][hi_c]);
                                    const float2 p1 = *reinterpret_cast<const float2 *>(&sDV_hi[or1][hi_c]);
                                    float c0 = p0.x, c1 = p0.y, c2 = p1.x, c3 = p1.y;
                                    uint32_t dob0, dob1;
                                    fa_ldmatrix_x2_trans(dob0, dob1, &sQBuf[trans_ld_r][j * 8u]);
                                    fa_mma_m16n8k16<IsBf16>(
                                        c0, c1, c2, c3, pt_reg[0], pt_reg[1], pt_reg[2], pt_reg[3], dob0, dob1);
                                    *reinterpret_cast<float2 *>(&sDV_hi[or0][hi_c]) = make_float2(c0, c1);
                                    *reinterpret_cast<float2 *>(&sDV_hi[or1][hi_c]) = make_float2(c2, c3);
                                }
                            }
                            __syncthreads();

                            // 5) Reload Q into sQBuf and accumulate dK += dS^T @ Q.
                            load_tile_16(sQBuf, Br, Q + q_head_base, q_row_stride, q0, Tq);
                            __syncthreads();
#pragma unroll
                            for (uint32_t j = 0; j < RegONTiles; ++j) {
                                uint32_t qb0, qb1;
                                fa_ldmatrix_x2_trans(qb0, qb1, &sQBuf[trans_ld_r][j * 8u]);
                                fa_mma_m16n8k16<IsBf16>(
                                    dk_reg[j][0], dk_reg[j][1], dk_reg[j][2], dk_reg[j][3],
                                    dst_reg[0], dst_reg[1], dst_reg[2], dst_reg[3], qb0, qb1);
                            }
                            if constexpr (SplitAcc) {
                                const uint32_t or0 = ty * 16u + group_id;
                                const uint32_t or1 = or0 + 8u;
                                for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                    const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                    const float2 p0 = *reinterpret_cast<const float2 *>(&sDK_hi[or0][hi_c]);
                                    const float2 p1 = *reinterpret_cast<const float2 *>(&sDK_hi[or1][hi_c]);
                                    float c0 = p0.x, c1 = p0.y, c2 = p1.x, c3 = p1.y;
                                    uint32_t qb0, qb1;
                                    fa_ldmatrix_x2_trans(qb0, qb1, &sQBuf[trans_ld_r][j * 8u]);
                                    fa_mma_m16n8k16<IsBf16>(
                                        c0, c1, c2, c3, dst_reg[0], dst_reg[1], dst_reg[2], dst_reg[3], qb0, qb1);
                                    *reinterpret_cast<float2 *>(&sDK_hi[or0][hi_c]) = make_float2(c0, c1);
                                    *reinterpret_cast<float2 *>(&sDK_hi[or1][hi_c]) = make_float2(c2, c3);
                                }
                            }
                            __syncthreads();
                        }
                    }

                    auto store_pair = [&](uint16_t *dst, bool align4, uint32_t c0, float v0, float v1) {
                        const uint32_t packed = pack2_half16<IsBf16>(v0, v1);
                        if (align4) *reinterpret_cast<uint32_t *>(dst + c0) = packed;
                        else {
                            dst[c0] = static_cast<uint16_t>(packed);
                            dst[c0 + 1u] = static_cast<uint16_t>(packed >> 16);
                        }
                    };
                    if (kr0 < Tk) {
                        uint16_t *pdk0 = dK + kv_base + uint64_t(kr0) * kv_row_stride;
                        uint16_t *pdv0 = dV + kv_base + uint64_t(kr0) * kv_row_stride;
#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            store_pair(pdk0, dk_align4, j * 8u + tid_in_grp * 2u, dk_reg[j][0], dk_reg[j][1]);
                            store_pair(pdv0, dv_align4, j * 8u + tid_in_grp * 2u, dv_reg[j][0], dv_reg[j][1]);
                        }
                        if constexpr (SplitAcc) {
                            const uint32_t or0 = ty * 16u + group_id;
                            for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                const float2 pk0 = *reinterpret_cast<const float2 *>(&sDK_hi[or0][hi_c]);
                                const float2 pv0 = *reinterpret_cast<const float2 *>(&sDV_hi[or0][hi_c]);
                                store_pair(pdk0, dk_align4, j * 8u + tid_in_grp * 2u, pk0.x, pk0.y);
                                store_pair(pdv0, dv_align4, j * 8u + tid_in_grp * 2u, pv0.x, pv0.y);
                            }
                        }
                    }
                    if (kr1 < Tk) {
                        uint16_t *pdk1 = dK + kv_base + uint64_t(kr1) * kv_row_stride;
                        uint16_t *pdv1 = dV + kv_base + uint64_t(kr1) * kv_row_stride;
#pragma unroll
                        for (uint32_t j = 0; j < RegONTiles; ++j) {
                            store_pair(pdk1, dk_align4, j * 8u + tid_in_grp * 2u, dk_reg[j][2], dk_reg[j][3]);
                            store_pair(pdv1, dv_align4, j * 8u + tid_in_grp * 2u, dv_reg[j][2], dv_reg[j][3]);
                        }
                        if constexpr (SplitAcc) {
                            const uint32_t or1 = ty * 16u + group_id + 8u;
                            for (uint32_t j = RegONTiles; j < ONTiles; ++j) {
                                const uint32_t hi_c = (j - RegONTiles) * 8u + tid_in_grp * 2u;
                                const float2 pk1 = *reinterpret_cast<const float2 *>(&sDK_hi[or1][hi_c]);
                                const float2 pv1 = *reinterpret_cast<const float2 *>(&sDV_hi[or1][hi_c]);
                                store_pair(pdk1, dk_align4, j * 8u + tid_in_grp * 2u, pk1.x, pk1.y);
                                store_pair(pdv1, dv_align4, j * 8u + tid_in_grp * 2u, pv1.x, pv1.y);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
};
#endif

// Scalar fallback for FP16/BF16 FlashAttention Backward (sm_75 BF16 + C++20 host tests).
template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps>
struct FlashAttnHalfBwdDqRunner<Dh, IsBf16, Interleaved, Warps, false> {
    static __device__ HEME_FORCEINLINE void run(
        uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
        const uint16_t * __restrict__ Q, const uint16_t * __restrict__ K,
        const uint16_t * __restrict__ V, const uint16_t * __restrict__ O,
        const uint16_t * __restrict__ dO,
        const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
        const float * __restrict__ lse_in,
        uint16_t * __restrict__ dQ, float * __restrict__ lse_out, float * __restrict__ D_out,
        uint32_t mask_dtype) {
        const uint32_t tx = threadIdx.x;
        const uint32_t ty = threadIdx.y;
        const uint32_t Br = 16u * Warps;
        const float scale = *scale_ptr;
        const uint32_t group = Hq / Hkv;
        const uint64_t q_hd = uint64_t(Hq) * Dh;
        const uint64_t kv_hd = uint64_t(Hkv) * Dh;
        const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
        const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
        const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);
#ifndef __CUDACC__
        __shared__ float host_fscratch[Warps * warp_size];
#else
        float *host_fscratch = nullptr;
#endif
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
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const uint32_t qr = q_base + ty * 16u + r;
                        float dot = 0.0f;
                        if (qr < Tq) {
                            const uint16_t *po = O + q_head_base + uint64_t(qr) * q_row_stride;
                            const uint16_t *pdo = dO + q_head_base + uint64_t(qr) * q_row_stride;
                            for (uint32_t d = tx; d < Dh; d += 32u) {
                                dot = fmaf(decode_half16<IsBf16>(pdo[d]),
                                           decode_half16<IsBf16>(po[d]), dot);
                            }
                        }
                        const float D_i = combine_subwarp<float, false, warp_size>(dot, host_fscratch);
                        if (qr < Tq && D_out && tx == 0u) D_out[bh_tq + qr] = D_i;

                        float lse_i = -CUDART_INF_F;
                        const uint32_t mr = (mask && qr < Tq) ? (simple_mask ? qr : ((bh_tq + qr) % mask_rows)) : 0u;
                        if (qr < Tq && lse_in) {
                            lse_i = lse_in[bh_tq + qr];
                        } else if (qr < Tq) {
                            float m_val = -CUDART_INF_F, l_val = 0.0f;
                            const uint16_t *pq = Q + q_head_base + uint64_t(qr) * q_row_stride;
                            for (uint32_t k = 0; k < Tk; ++k) {
                                const uint16_t *pk = K + kv_base + uint64_t(k) * kv_row_stride;
                                float s_part = 0.0f;
                                for (uint32_t d = tx; d < Dh; d += 32u) {
                                    s_part = fmaf(decode_half16<IsBf16>(pq[d]),
                                                  decode_half16<IsBf16>(pk[d]), s_part);
                                }
                                float sv = combine_subwarp<float, false, warp_size>(s_part, host_fscratch) * scale;
                                if (mask) {
                                    const float mv = fa_load_mask(mask, uint64_t(mr) * Tk + k, mask_dtype);
                                    sv = (mv == -CUDART_INF_F) ? -CUDART_INF_F : (sv + mv);
                                }
                                const float m_new = fmaxf(m_val, sv);
                                const float al = (m_val == -CUDART_INF_F || m_new == -CUDART_INF_F)
                                                     ? 0.0f : fast_expf(m_val - m_new);
                                const float pv = (sv == -CUDART_INF_F) ? 0.0f : fast_expf(sv - m_new);
                                l_val = l_val * al + pv;
                                m_val = m_new;
                            }
                            lse_i = (l_val == 0.0f) ? -CUDART_INF_F : (m_val + logf(l_val));
                            if (lse_out && tx == 0u) lse_out[bh_tq + qr] = lse_i;
                        }

                        if (qr < Tq) {
                            const uint16_t *pq = Q + q_head_base + uint64_t(qr) * q_row_stride;
                            const uint16_t *pdo = dO + q_head_base + uint64_t(qr) * q_row_stride;
                            uint16_t *pdq = dQ + q_head_base + uint64_t(qr) * q_row_stride;
                            float acc[Dh / 32];
                            for (uint32_t c = 0; c < Dh / 32; ++c) acc[c] = 0.0f;
                            for (uint32_t k = 0; k < Tk; ++k) {
                                const uint16_t *pk = K + kv_base + uint64_t(k) * kv_row_stride;
                                const uint16_t *pv_p = V + kv_base + uint64_t(k) * kv_row_stride;
                                float s_part = 0.0f, dp_part = 0.0f;
                                for (uint32_t d = tx; d < Dh; d += 32u) {
                                    s_part = fmaf(decode_half16<IsBf16>(pq[d]),
                                                  decode_half16<IsBf16>(pk[d]), s_part);
                                    dp_part = fmaf(decode_half16<IsBf16>(pdo[d]),
                                                   decode_half16<IsBf16>(pv_p[d]), dp_part);
                                }
                                const float sv = combine_subwarp<float, false, warp_size>(s_part, host_fscratch);
                                const float dpv = combine_subwarp<float, false, warp_size>(dp_part, host_fscratch);
                                float dsv = 0.0f;
                                if (lse_i != -CUDART_INF_F) {
                                    const float mv = mask ? fa_load_mask(mask, uint64_t(mr) * Tk + k, mask_dtype) : 0.0f;
                                    if (mv != -CUDART_INF_F) {
                                        const float pv = fast_expf((sv * scale + mv) - lse_i);
                                        dsv = pv * (dpv - D_i) * scale;
                                    }
                                }
                                for (uint32_t c = 0; c < Dh / 32; ++c) {
                                    acc[c] = fmaf(dsv, decode_half16<IsBf16>(pk[tx + c * 32u]), acc[c]);
                                }
                            }
                            for (uint32_t c = 0; c < Dh / 32; ++c) {
                                pdq[tx + c * 32u] = encode_half16<IsBf16>(acc[c]);
                            }
                        } else {
                            // Keep host barrier balanced when qr >= Tq.
                            if (!lse_in) {
                                for (uint32_t k = 0; k < Tk; ++k) {
                                    (void)combine_subwarp<float, false, warp_size>(0.0f, host_fscratch);
                                }
                            }
                            for (uint32_t k = 0; k < Tk; ++k) {
                                (void)combine_subwarp<float, false, warp_size>(0.0f, host_fscratch);
                                (void)combine_subwarp<float, false, warp_size>(0.0f, host_fscratch);
                            }
                        }
                    }
                }
            }
        }
    }
};

template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps>
struct FlashAttnHalfBwdDkvRunner<Dh, IsBf16, Interleaved, Warps, false> {
    static __device__ HEME_FORCEINLINE void run(
        uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
        const uint16_t * __restrict__ Q, const uint16_t * __restrict__ K,
        const uint16_t * __restrict__ V, const uint16_t * __restrict__ dO,
        const float * __restrict__ lse, const float * __restrict__ D,
        const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
        uint16_t * __restrict__ dK, uint16_t * __restrict__ dV,
        uint32_t mask_dtype) {
        const uint32_t tx = threadIdx.x;
        const uint32_t ty = threadIdx.y;
        const uint32_t Bc = 16u * Warps;
        const float scale = *scale_ptr;
        const uint32_t group = Hq / Hkv;
        const uint64_t q_hd = uint64_t(Hq) * Dh;
        const uint64_t kv_hd = uint64_t(Hkv) * Dh;
        const uint64_t q_row_stride = Interleaved ? q_hd : Dh;
        const uint64_t kv_row_stride = Interleaved ? kv_hd : Dh;
        const bool simple_mask = (mask != nullptr) && (mask_rows == Tq);
#ifndef __CUDACC__
        __shared__ float host_fscratch[Warps * warp_size];
#else
        float *host_fscratch = nullptr;
#endif
        for (uint32_t b = blockIdx.z; b < B; b += gridDim.z) {
            for (uint32_t h_kv = blockIdx.y; h_kv < Hkv; h_kv += gridDim.y) {
                const uint64_t kv_base = Interleaved
                    ? uint64_t(b) * Tk * kv_hd + uint64_t(h_kv) * Dh
                    : (uint64_t(b) * Hkv + h_kv) * Tk * Dh;
                for (uint32_t k_base = blockIdx.x * Bc; k_base < Tk; k_base += gridDim.x * Bc) {
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const uint32_t kr = k_base + ty * 16u + r;
                        float acc_dk[Dh / 32], acc_dv[Dh / 32];
                        for (uint32_t c = 0; c < Dh / 32; ++c) { acc_dk[c] = 0.0f; acc_dv[c] = 0.0f; }
                        const uint16_t *pk = kr < Tk ? (K + kv_base + uint64_t(kr) * kv_row_stride) : nullptr;
                        const uint16_t *pv_p = kr < Tk ? (V + kv_base + uint64_t(kr) * kv_row_stride) : nullptr;
                        for (uint32_t g = 0; g < group; ++g) {
                            const uint32_t h = h_kv * group + g;
                            const uint64_t q_head_base = Interleaved
                                ? uint64_t(b) * Tq * q_hd + uint64_t(h) * Dh
                                : (uint64_t(b) * Hq + h) * Tq * Dh;
                            const uint32_t bh_tq = (b * Hq + h) * Tq;
                            for (uint32_t q = 0; q < Tq; ++q) {
                                const uint16_t *pq = Q + q_head_base + uint64_t(q) * q_row_stride;
                                const uint16_t *pdo = dO + q_head_base + uint64_t(q) * q_row_stride;
                                float s_part = 0.0f, dp_part = 0.0f;
                                if (kr < Tk) {
                                    for (uint32_t d = tx; d < Dh; d += 32u) {
                                        s_part = fmaf(decode_half16<IsBf16>(pk[d]),
                                                      decode_half16<IsBf16>(pq[d]), s_part);
                                        dp_part = fmaf(decode_half16<IsBf16>(pv_p[d]),
                                                       decode_half16<IsBf16>(pdo[d]), dp_part);
                                    }
                                }
                                const float sv = combine_subwarp<float, false, warp_size>(s_part, host_fscratch);
                                const float dpv = combine_subwarp<float, false, warp_size>(dp_part, host_fscratch);
                                if (kr < Tk) {
                                    const float lsev = lse[bh_tq + q];
                                    if (lsev != -CUDART_INF_F) {
                                        const uint32_t mr = simple_mask ? q : ((bh_tq + q) % mask_rows);
                                        const float mv = mask ? fa_load_mask(mask, uint64_t(mr) * Tk + kr, mask_dtype) : 0.0f;
                                        if (mv != -CUDART_INF_F) {
                                            const float pv = fast_expf((sv * scale + mv) - lsev);
                                            const float dsv = pv * (dpv - D[bh_tq + q]) * scale;
                                            for (uint32_t c = 0; c < Dh / 32; ++c) {
                                                acc_dv[c] = fmaf(pv, decode_half16<IsBf16>(pdo[tx + c * 32u]), acc_dv[c]);
                                                acc_dk[c] = fmaf(dsv, decode_half16<IsBf16>(pq[tx + c * 32u]), acc_dk[c]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (kr < Tk) {
                            uint16_t *pdk = dK + kv_base + uint64_t(kr) * kv_row_stride;
                            uint16_t *pdv = dV + kv_base + uint64_t(kr) * kv_row_stride;
                            for (uint32_t c = 0; c < Dh / 32; ++c) {
                                pdk[tx + c * 32u] = encode_half16<IsBf16>(acc_dk[c]);
                                pdv[tx + c * 32u] = encode_half16<IsBf16>(acc_dv[c]);
                            }
                        }
                    }
                }
            }
        }
    }
};

template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps = 2>
__global__ void flash_attn_wmma_bwd_dq_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const uint16_t * __restrict__ Q, const uint16_t * __restrict__ K,
    const uint16_t * __restrict__ V, const uint16_t * __restrict__ O,
    const uint16_t * __restrict__ dO,
    const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
    const float * __restrict__ lse_in,
    uint16_t * __restrict__ dQ, float * __restrict__ lse_out, float * __restrict__ D_out,
    uint32_t mask_dtype = HE_DTYPE_F32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool UsePtxMma = true;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool UsePtxMma = !IsBf16;
#else
    constexpr bool UsePtxMma = false;
#endif
    FlashAttnHalfBwdDqRunner<Dh, IsBf16, Interleaved, Warps, UsePtxMma>::run(
        B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
        lse_in, dQ, lse_out, D_out, mask_dtype);
}

template <unsigned Dh, bool IsBf16, bool Interleaved, unsigned Warps = 2>
__global__ void flash_attn_wmma_bwd_dkv_kernel(
    uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    const uint16_t * __restrict__ Q, const uint16_t * __restrict__ K,
    const uint16_t * __restrict__ V, const uint16_t * __restrict__ dO,
    const float * __restrict__ lse, const float * __restrict__ D,
    const float * __restrict__ scale_ptr, const void * __restrict__ mask, uint32_t mask_rows,
    uint16_t * __restrict__ dK, uint16_t * __restrict__ dV,
    uint32_t mask_dtype = HE_DTYPE_F32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool UsePtxMma = true;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool UsePtxMma = !IsBf16;
#else
    constexpr bool UsePtxMma = false;
#endif
    FlashAttnHalfBwdDkvRunner<Dh, IsBf16, Interleaved, Warps, UsePtxMma>::run(
        B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse, D, scale_ptr, mask, mask_rows,
        dK, dV, mask_dtype);
}

// General packed variable-length FlashAttention fallback for arbitrary Dh <= 256 and any float/index dtype.
__global__ void flash_attn_varlen_generic_kernel(
    uint32_t num_seqs, uint32_t Hq, uint32_t Hkv, uint32_t Dh,
    uint64_t total_k, uint32_t q_dt, uint32_t kv_dt, uint32_t cu_dt, uint32_t out_dt,
    const void * __restrict__ Q, const void * __restrict__ KV, const void * __restrict__ cu_both,
    float scale, int32_t window_size, bool causal,
    float dropout_p, uint64_t dropout_seed, void * __restrict__ O) {
    const uint32_t group = Hq / Hkv;
    const uint64_t kv_plane = total_k * Hkv * Dh;
    const uint32_t seq = blockIdx.z;
    const uint32_t h = blockIdx.y;
    if (seq >= num_seqs || h >= Hq) return;
    const int64_t q_start_i = load_index_i64(cu_both, cu_dt, seq);
    const int64_t q_end_i = load_index_i64(cu_both, cu_dt, seq + 1u);
    const int64_t k_start_i = load_index_i64(cu_both, cu_dt, (num_seqs + 1u) + seq);
    const int64_t k_end_i = load_index_i64(cu_both, cu_dt, (num_seqs + 1u) + seq + 1u);
    if (q_start_i < 0 || q_end_i <= q_start_i || k_start_i < 0 || k_end_i <= k_start_i) return;
    const uint32_t q_start = static_cast<uint32_t>(q_start_i);
    const uint32_t Tq = static_cast<uint32_t>(q_end_i - q_start_i);
    const uint32_t k_start = static_cast<uint32_t>(k_start_i);
    const uint32_t Tk = static_cast<uint32_t>(k_end_i - k_start_i);
    const uint32_t h_kv = h / group;
    const uint32_t k_offset = (Tk >= Tq) ? (Tk - Tq) : 0u;
    const float drop_scale =
        (dropout_p > 0.0f && dropout_p < 1.0f) ? (1.0f / (1.0f - dropout_p)) : 1.0f;
    const uint32_t q_rel = blockIdx.x;
    if (q_rel >= Tq) return;

    __shared__ float sQ[256];
    __shared__ float sO[256];
    __shared__ float sRed[scratch_size];
    const uint64_t q_off = (uint64_t(q_start + q_rel) * Hq + h) * Dh;
    for (uint32_t d = threadIdx.x; d < Dh; d += blockDim.x) {
        sQ[d] = load_scalar_as_f32(Q, q_dt, q_off + d) * scale;
        sO[d] = 0.0f;
    }
    __syncthreads();

    float m_val = -CUDART_INF_F;
    float l_val = 0.0f;
    const uint32_t q_pos = q_rel + k_offset;
    for (uint32_t k_rel = 0; k_rel < Tk; ++k_rel) {
        if (causal && k_rel > q_pos) break;
        if (window_size > 0) {
            const uint32_t ws = static_cast<uint32_t>(window_size);
            if (k_rel + ws <= q_pos) continue;
            if (!causal && q_pos + ws <= k_rel) continue;
        }
        const uint64_t k_off = (uint64_t(k_start + k_rel) * Hkv + h_kv) * Dh;
        const uint64_t v_off = kv_plane + k_off;
        float dot_local = 0.0f;
        for (uint32_t d = threadIdx.x; d < Dh; d += blockDim.x) {
            dot_local = fmaf(sQ[d], load_scalar_as_f32(KV, kv_dt, k_off + d), dot_local);
        }
        const float sv = combine_block<float, false>(dot_local, sRed);
        const float m_new = fmaxf(m_val, sv);
        const float al = (m_val == -CUDART_INF_F || m_new == -CUDART_INF_F)
                             ? 0.0f : fast_expf(m_val - m_new);
        float pv = (sv == -CUDART_INF_F) ? 0.0f : fast_expf(sv - m_new);
        l_val = l_val * al + pv;
        m_val = m_new;
        if (dropout_p > 0.0f && pv != 0.0f) {
            const uint64_t subseq = uint64_t(seq) * Hq + h;
            const float u = philox_uniform(dropout_seed, subseq, uint64_t(q_rel) * Tk + k_rel);
            pv = (u < dropout_p) ? 0.0f : (pv * drop_scale);
        }
        for (uint32_t d = threadIdx.x; d < Dh; d += blockDim.x) {
            sO[d] = fmaf(pv, load_scalar_as_f32(KV, kv_dt, v_off + d), sO[d] * al);
        }
    }
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (uint32_t d = threadIdx.x; d < Dh; d += blockDim.x) {
        store_f32_as_scalar(O, out_dt, q_off + d, sO[d] * inv_l);
    }
}

} // namespace heme
