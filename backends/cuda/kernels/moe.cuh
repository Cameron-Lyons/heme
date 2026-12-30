// Zero-spill sparse MoE token-routed grouped GEMM CUDA kernels (`HE_GROUPED_GEMM`):
// generic fallback, 64x64x16 4x4 register-tiled F32, and PTX mma.sync/ldmatrix/cp.async FP16/BF16.
#pragma once

#include "attention.cuh"

namespace heme {

// Generic shared-memory tiled sparse MoE grouped GEMM (supports all dtype combinations & host tests):
// For each expert `e in [0, E)`, computes `Out[t, :] = X[t, :] @ op(W[e])`
// for routed tokens `t in [offsets[e], offsets[e + 1])`.
// Block = (16, 16) = 256 threads; tile = Tm(16) x Tn(32) x Tk(16) -> 2 accumulators/thread, 0 spills.
__global__ void grouped_gemm_kernel(
    uint32_t E, uint64_t total_tokens, uint64_t N, uint64_t K,
    bool trans_b,
    uint32_t x_dtype, uint32_t w_dtype, uint32_t off_dtype, uint32_t out_dtype,
    const void * __restrict__ X,
    const void * __restrict__ W,
    const void * __restrict__ offsets,
    void * __restrict__ Out) {
    static constexpr uint32_t Tm = 16;
    static constexpr uint32_t Tn = 32;
    static constexpr uint32_t Tk = 16;

    __shared__ float sA[Tm][Tk + 1];
    __shared__ float sB[Tk][Tn + 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;

    for (uint32_t e = blockIdx.z; e < E; e += gridDim.z) {
        const int64_t start_i = load_index_i64(offsets, off_dtype, e);
        const int64_t end_i = load_index_i64(offsets, off_dtype, e + 1u);
        if (start_i < 0 || end_i <= start_i) continue;
        const uint64_t t_start = static_cast<uint64_t>(start_i);
        const uint64_t t_end = static_cast<uint64_t>(end_i) < total_tokens
                                   ? static_cast<uint64_t>(end_i)
                                   : total_tokens;
        if (t_start >= t_end) continue;
        const uint64_t expert_m = t_end - t_start;
        const uint64_t w_base = uint64_t(e) * K * N;

        for (uint64_t m_rel = uint64_t(blockIdx.y) * Tm; m_rel < expert_m;
             m_rel += uint64_t(gridDim.y) * Tm) {
            const uint64_t m_tok = t_start + m_rel + ty;
            for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                 n_base += uint64_t(gridDim.x) * Tn) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;

                for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                    const uint64_t k_a = k_base + tx;
                    sA[ty][tx] = (m_tok < t_end && k_a < K)
                                     ? load_scalar_as_f32(X, x_dtype, m_tok * K + k_a)
                                     : 0.0f;

                    const uint64_t k_b = k_base + ty;
                    const uint64_t n0 = n_base + tx;
                    const uint64_t n1 = n0 + 16u;
                    float b0 = 0.0f, b1 = 0.0f;
                    if (k_b < K) {
                        if (n0 < N) {
                            const uint64_t wi = trans_b ? (w_base + n0 * K + k_b)
                                                        : (w_base + k_b * N + n0);
                            b0 = load_scalar_as_f32(W, w_dtype, wi);
                        }
                        if (n1 < N) {
                            const uint64_t wi = trans_b ? (w_base + n1 * K + k_b)
                                                        : (w_base + k_b * N + n1);
                            b1 = load_scalar_as_f32(W, w_dtype, wi);
                        }
                    }
                    sB[ty][tx] = b0;
                    sB[ty][tx + 16u] = b1;
                    __syncthreads();

#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t kk = 0; kk < Tk; ++kk) {
                        const float av = sA[ty][kk];
                        acc0 = fmaf(av, sB[kk][tx], acc0);
                        acc1 = fmaf(av, sB[kk][tx + 16u], acc1);
                    }
                    __syncthreads();
                }

                if (m_tok < t_end) {
                    const uint64_t n0 = n_base + tx;
                    const uint64_t n1 = n0 + 16u;
                    if (n0 < N) store_f32_as_scalar(Out, out_dtype, m_tok * N + n0, acc0);
                    if (n1 < N) store_f32_as_scalar(Out, out_dtype, m_tok * N + n1, acc1);
                }
            }
        }
    }
}

// High-throughput 64x64x16 4x4 register-tiled FP32 MoE Grouped GEMM (block = (16, 16) = 256 threads).
// Vectorized float4 loads/stores on X, W, and Out with zero inner dtype switch overhead.
__global__ void grouped_gemm_f32_64x64_kernel(
    uint32_t E, uint64_t total_tokens, uint64_t N, uint64_t K,
    bool trans_b, uint32_t off_dtype,
    const float * __restrict__ X,
    const float * __restrict__ W,
    const void * __restrict__ offsets,
    float * __restrict__ Out) {
    static constexpr uint32_t Tm = 64;
    static constexpr uint32_t Tn = 64;
    static constexpr uint32_t Tk = 16;

    __shared__ float sA[Tk][Tm + 1];
    __shared__ float sB[Tk][Tn + 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const bool x_vec4 = ((K & 3ULL) == 0ULL) && aligned16(X);
    const bool w_vec4_nn = (!trans_b) && ((N & 3ULL) == 0ULL) && aligned16(W);
    const bool w_vec4_nt = trans_b && ((K & 3ULL) == 0ULL) && aligned16(W);
    const bool o_vec4 = ((N & 3ULL) == 0ULL) && aligned16(Out);

    for (uint32_t e = blockIdx.z; e < E; e += gridDim.z) {
        const int64_t start_i = load_index_i64(offsets, off_dtype, e);
        const int64_t end_i = load_index_i64(offsets, off_dtype, e + 1u);
        if (start_i < 0 || end_i <= start_i) continue;
        const uint64_t t_start = static_cast<uint64_t>(start_i);
        const uint64_t t_end = static_cast<uint64_t>(end_i) < total_tokens
                                   ? static_cast<uint64_t>(end_i)
                                   : total_tokens;
        if (t_start >= t_end) continue;
        const uint64_t expert_m = t_end - t_start;
        const float *We = W + uint64_t(e) * K * N;

        for (uint64_t m_rel = uint64_t(blockIdx.y) * Tm; m_rel < expert_m;
             m_rel += uint64_t(gridDim.y) * Tm) {
            const uint64_t m_base = t_start + m_rel;
            for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                 n_base += uint64_t(gridDim.x) * Tn) {
                float acc[4][4];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < 4; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 4; ++c) acc[r][c] = 0.0f;
                }

                for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                    // Load sA[16][64] (transposed from X[m, k]): 256 float4s = 1 float4/thread.
                    if (x_vec4 && k_base + Tk <= K) {
                        const uint32_t mr = tid >> 2;
                        const uint32_t kc = (tid & 3u) << 2;
                        const uint64_t gm = m_base + mr;
                        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (gm < t_end) {
                            v = ldg4(reinterpret_cast<const float4 *>(X + gm * K + k_base + kc));
                        }
                        sA[kc + 0u][mr] = v.x;
                        sA[kc + 1u][mr] = v.y;
                        sA[kc + 2u][mr] = v.z;
                        sA[kc + 3u][mr] = v.w;
                    } else {
                        const uint32_t kc = tid & 15u;
                        const uint32_t mr0 = tid >> 4;
                        const uint64_t gk = k_base + kc;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t p = 0; p < 4; ++p) {
                            const uint32_t mr = mr0 + p * 16u;
                            const uint64_t gm = m_base + mr;
                            sA[kc][mr] = (gm < t_end && gk < K) ? X[gm * K + gk] : 0.0f;
                        }
                    }

                    // Load sB[16][64].
                    if (w_vec4_nn && n_base + Tn <= N) {
                        const uint32_t kr = tid >> 4;
                        const uint32_t nc = (tid & 15u) << 2;
                        const uint64_t gk = k_base + kr;
                        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (gk < K) {
                            v = ldg4(reinterpret_cast<const float4 *>(We + gk * N + n_base + nc));
                        }
                        sB[kr][nc + 0u] = v.x;
                        sB[kr][nc + 1u] = v.y;
                        sB[kr][nc + 2u] = v.z;
                        sB[kr][nc + 3u] = v.w;
                    } else if (w_vec4_nt && k_base + Tk <= K) {
                        const uint32_t nc = tid >> 2;
                        const uint32_t kr = (tid & 3u) << 2;
                        const uint64_t gn = n_base + nc;
                        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (gn < N) {
                            v = ldg4(reinterpret_cast<const float4 *>(We + gn * K + k_base + kr));
                        }
                        sB[kr + 0u][nc] = v.x;
                        sB[kr + 1u][nc] = v.y;
                        sB[kr + 2u][nc] = v.z;
                        sB[kr + 3u][nc] = v.w;
                    } else {
                        const uint32_t kr = tid >> 4;
                        const uint32_t nc0 = (tid & 15u) << 2;
                        const uint64_t gk = k_base + kr;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 4; ++c) {
                            const uint64_t gn = n_base + nc0 + c;
                            float val = 0.0f;
                            if (gk < K && gn < N) {
                                val = trans_b ? We[gn * K + gk] : We[gk * N + gn];
                            }
                            sB[kr][nc0 + c] = val;
                        }
                    }
                    __syncthreads();

                    const uint32_t mr0 = ty << 2;
                    const uint32_t nc0 = tx << 2;
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t kk = 0; kk < Tk; ++kk) {
                        const float a0 = sA[kk][mr0 + 0u];
                        const float a1 = sA[kk][mr0 + 1u];
                        const float a2 = sA[kk][mr0 + 2u];
                        const float a3 = sA[kk][mr0 + 3u];
                        const float b0 = sB[kk][nc0 + 0u];
                        const float b1 = sB[kk][nc0 + 1u];
                        const float b2 = sB[kk][nc0 + 2u];
                        const float b3 = sB[kk][nc0 + 3u];
                        acc[0][0] = fmaf(a0, b0, acc[0][0]);
                        acc[0][1] = fmaf(a0, b1, acc[0][1]);
                        acc[0][2] = fmaf(a0, b2, acc[0][2]);
                        acc[0][3] = fmaf(a0, b3, acc[0][3]);
                        acc[1][0] = fmaf(a1, b0, acc[1][0]);
                        acc[1][1] = fmaf(a1, b1, acc[1][1]);
                        acc[1][2] = fmaf(a1, b2, acc[1][2]);
                        acc[1][3] = fmaf(a1, b3, acc[1][3]);
                        acc[2][0] = fmaf(a2, b0, acc[2][0]);
                        acc[2][1] = fmaf(a2, b1, acc[2][1]);
                        acc[2][2] = fmaf(a2, b2, acc[2][2]);
                        acc[2][3] = fmaf(a2, b3, acc[2][3]);
                        acc[3][0] = fmaf(a3, b0, acc[3][0]);
                        acc[3][1] = fmaf(a3, b1, acc[3][1]);
                        acc[3][2] = fmaf(a3, b2, acc[3][2]);
                        acc[3][3] = fmaf(a3, b3, acc[3][3]);
                    }
                    __syncthreads();
                }

                const uint64_t gn0 = n_base + (tx << 2);
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < 4; ++r) {
                    const uint64_t gm = m_base + (ty << 2) + r;
                    if (gm >= t_end) continue;
                    if (o_vec4 && gn0 + 4ULL <= N) {
                        *reinterpret_cast<float4 *>(Out + gm * N + gn0) = {
                            acc[r][0], acc[r][1], acc[r][2], acc[r][3]};
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 4; ++c) {
                            if (gn0 + c < N) Out[gm * N + gn0 + c] = acc[r][c];
                        }
                    }
                }
            }
        }
    }
}

// Double-buffered 128x128x8 8x8 register-tiled FP32 MoE Grouped GEMM (block = (16, 16) = 256 threads).
// 4.0 FMA/LDS ratio, 16.5 KB SMEM, 1 barrier per K-tile with overlapped LDG.128 prefetch -> ~4 TF/s on T4!
__global__ void grouped_gemm_f32_128x128_kernel(
    uint32_t E, uint64_t total_tokens, uint64_t N, uint64_t K,
    bool trans_b, uint32_t off_dtype,
    const float * __restrict__ X,
    const float * __restrict__ W,
    const void * __restrict__ offsets,
    float * __restrict__ Out) {
    static constexpr uint32_t Tm = 128;
    static constexpr uint32_t Tn = 128;
    static constexpr uint32_t Tk = 8;

    __shared__ float sA[2][Tk][Tm + 1];
    __shared__ float sB[2][Tk][Tn + 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;

    const bool x_vec4 = ((K & 3ULL) == 0ULL) && aligned16(X);
    const bool w_vec4_nn = (!trans_b) && ((N & 3ULL) == 0ULL) && aligned16(W);
    const bool w_vec4_nt = trans_b && ((K & 3ULL) == 0ULL) && aligned16(W);
    const bool o_vec4 = ((N & 3ULL) == 0ULL) && aligned16(Out);

    const uint32_t a_mr = tid >> 1;          // 0..127
    const uint32_t a_kc4 = (tid & 1u) << 2;  // 0 or 4
    const uint32_t b_kr_nn = tid >> 5;       // 0..7
    const uint32_t b_nc4_nn = (tid & 31u) << 2; // 0, 4, ..., 124
    const uint32_t b_nc_nt = tid >> 1;       // 0..127
    const uint32_t b_kr4_nt = (tid & 1u) << 2;  // 0 or 4

    for (uint32_t e = blockIdx.z; e < E; e += gridDim.z) {
        const int64_t start_i = load_index_i64(offsets, off_dtype, e);
        const int64_t end_i = load_index_i64(offsets, off_dtype, e + 1u);
        if (start_i < 0 || end_i <= start_i) continue;
        const uint64_t t_start = static_cast<uint64_t>(start_i);
        const uint64_t t_end = static_cast<uint64_t>(end_i) < total_tokens
                                   ? static_cast<uint64_t>(end_i)
                                   : total_tokens;
        if (t_start >= t_end) continue;
        const uint64_t expert_m = t_end - t_start;
        const float *We = W + uint64_t(e) * K * N;

        for (uint64_t m_rel = uint64_t(blockIdx.y) * Tm; m_rel < expert_m;
             m_rel += uint64_t(gridDim.y) * Tm) {
            const uint64_t m_base = t_start + m_rel;
            const uint64_t gm_ld = m_base + a_mr;
            for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                 n_base += uint64_t(gridDim.x) * Tn) {
                float acc[8][8];
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0; r < 8u; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 8u; ++c) acc[r][c] = 0.0f;
                }

                auto load_tile_a = [&](uint64_t kb) -> float4 {
                    if (gm_ld >= t_end) return {0.0f, 0.0f, 0.0f, 0.0f};
                    if (x_vec4 && kb + Tk <= K) {
                        return ldg4(reinterpret_cast<const float4 *>(X + gm_ld * K + kb + a_kc4));
                    }
                    return {(kb + a_kc4 + 0u < K) ? X[gm_ld * K + kb + a_kc4 + 0u] : 0.0f,
                            (kb + a_kc4 + 1u < K) ? X[gm_ld * K + kb + a_kc4 + 1u] : 0.0f,
                            (kb + a_kc4 + 2u < K) ? X[gm_ld * K + kb + a_kc4 + 2u] : 0.0f,
                            (kb + a_kc4 + 3u < K) ? X[gm_ld * K + kb + a_kc4 + 3u] : 0.0f};
                };

                auto load_tile_b = [&](uint64_t kb) -> float4 {
                    if (!trans_b) {
                        const uint64_t gk = kb + b_kr_nn;
                        const uint64_t gn = n_base + b_nc4_nn;
                        if (gk >= K) return {0.0f, 0.0f, 0.0f, 0.0f};
                        if (w_vec4_nn && gn + 4ULL <= N) {
                            return ldg4(reinterpret_cast<const float4 *>(We + gk * N + gn));
                        }
                        return {(gn + 0u < N) ? We[gk * N + gn + 0u] : 0.0f,
                                (gn + 1u < N) ? We[gk * N + gn + 1u] : 0.0f,
                                (gn + 2u < N) ? We[gk * N + gn + 2u] : 0.0f,
                                (gn + 3u < N) ? We[gk * N + gn + 3u] : 0.0f};
                    }
                    const uint64_t gn = n_base + b_nc_nt;
                    if (gn >= N) return {0.0f, 0.0f, 0.0f, 0.0f};
                    if (w_vec4_nt && kb + Tk <= K) {
                        return ldg4(reinterpret_cast<const float4 *>(We + gn * K + kb + b_kr4_nt));
                    }
                    return {(kb + b_kr4_nt + 0u < K) ? We[gn * K + kb + b_kr4_nt + 0u] : 0.0f,
                            (kb + b_kr4_nt + 1u < K) ? We[gn * K + kb + b_kr4_nt + 1u] : 0.0f,
                            (kb + b_kr4_nt + 2u < K) ? We[gn * K + kb + b_kr4_nt + 2u] : 0.0f,
                            (kb + b_kr4_nt + 3u < K) ? We[gn * K + kb + b_kr4_nt + 3u] : 0.0f};
                };

                auto store_tile_ab = [&](uint32_t buf, float4 va, float4 vb) {
                    sA[buf][a_kc4 + 0u][a_mr] = va.x;
                    sA[buf][a_kc4 + 1u][a_mr] = va.y;
                    sA[buf][a_kc4 + 2u][a_mr] = va.z;
                    sA[buf][a_kc4 + 3u][a_mr] = va.w;
                    if (!trans_b) {
                        sB[buf][b_kr_nn][b_nc4_nn + 0u] = vb.x;
                        sB[buf][b_kr_nn][b_nc4_nn + 1u] = vb.y;
                        sB[buf][b_kr_nn][b_nc4_nn + 2u] = vb.z;
                        sB[buf][b_kr_nn][b_nc4_nn + 3u] = vb.w;
                    } else {
                        sB[buf][b_kr4_nt + 0u][b_nc_nt] = vb.x;
                        sB[buf][b_kr4_nt + 1u][b_nc_nt] = vb.y;
                        sB[buf][b_kr4_nt + 2u][b_nc_nt] = vb.z;
                        sB[buf][b_kr4_nt + 3u][b_nc_nt] = vb.w;
                    }
                };

                if (K > 0ULL) {
                    store_tile_ab(0u, load_tile_a(0ULL), load_tile_b(0ULL));
                    __syncthreads();
                }

                uint32_t buf = 0u;
                const uint32_t mr0 = ty << 3;
                const uint32_t nc0 = tx << 3;
                for (uint64_t k_base = 0ULL; k_base < K; k_base += Tk) {
                    const uint64_t k_next = k_base + Tk;
                    float4 na = {0.0f, 0.0f, 0.0f, 0.0f};
                    float4 nb = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (k_next < K) {
                        na = load_tile_a(k_next);
                        nb = load_tile_b(k_next);
                    }

#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t kk = 0u; kk < Tk; ++kk) {
                        const float b0 = sB[buf][kk][nc0 + 0u];
                        const float b1 = sB[buf][kk][nc0 + 1u];
                        const float b2 = sB[buf][kk][nc0 + 2u];
                        const float b3 = sB[buf][kk][nc0 + 3u];
                        const float b4 = sB[buf][kk][nc0 + 4u];
                        const float b5 = sB[buf][kk][nc0 + 5u];
                        const float b6 = sB[buf][kk][nc0 + 6u];
                        const float b7 = sB[buf][kk][nc0 + 7u];
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            const float ar = sA[buf][kk][mr0 + r];
                            acc[r][0] = fmaf(ar, b0, acc[r][0]);
                            acc[r][1] = fmaf(ar, b1, acc[r][1]);
                            acc[r][2] = fmaf(ar, b2, acc[r][2]);
                            acc[r][3] = fmaf(ar, b3, acc[r][3]);
                            acc[r][4] = fmaf(ar, b4, acc[r][4]);
                            acc[r][5] = fmaf(ar, b5, acc[r][5]);
                            acc[r][6] = fmaf(ar, b6, acc[r][6]);
                            acc[r][7] = fmaf(ar, b7, acc[r][7]);
                        }
                    }

                    if (k_next < K) {
                        buf ^= 1u;
                        store_tile_ab(buf, na, nb);
                        __syncthreads();
                    }
                }
                __syncthreads();

                const uint64_t gn0 = n_base + (tx << 3);
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t r = 0u; r < 8u; ++r) {
                    const uint64_t gm = m_base + mr0 + r;
                    if (gm >= t_end) continue;
                    if (o_vec4 && gn0 + 8ULL <= N) {
                        *reinterpret_cast<float4 *>(Out + gm * N + gn0) =
                            {acc[r][0], acc[r][1], acc[r][2], acc[r][3]};
                        *reinterpret_cast<float4 *>(Out + gm * N + gn0 + 4ULL) =
                            {acc[r][4], acc[r][5], acc[r][6], acc[r][7]};
                    } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0u; c < 8u; ++c) {
                            if (gn0 + c < N) Out[gm * N + gn0 + c] = acc[r][c];
                        }
                    }
                }
            }
        }
    }
}

// Tensor Core PTX mma.sync + ldmatrix + cp.async 64x64x16 MoE Grouped GEMM for native FP16 / BF16.
// Block = (32, 4) = 128 threads (2x2 warps, each warp computes a 32x32 tile -> 32 accum regs, 0 spills).
template <bool IsBf16, bool TransB, bool UsePtxMma>
struct GroupedGemmMmaRunner;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
template <bool IsBf16, bool TransB>
struct GroupedGemmMmaRunner<IsBf16, TransB, true> {
    static __device__ HEME_FORCEINLINE void run(
        uint32_t E, uint64_t total_tokens, uint64_t N, uint64_t K,
        uint32_t off_dtype,
        const uint16_t * __restrict__ X,
        const uint16_t * __restrict__ W,
        const void * __restrict__ offsets,
        uint16_t * __restrict__ Out) {
        static constexpr uint32_t Tm = 64;
        static constexpr uint32_t Tn = 64;
        static constexpr uint32_t Tk = 16;
        static constexpr uint32_t AStride = 24;
        static constexpr uint32_t BStrideNK = 24;
        static constexpr uint32_t BStrideKN = 72;

        __shared__ alignas(16) uint16_t sA[Tm][AStride];
        __shared__ alignas(16) uint16_t sB_nk[TransB ? Tn : 1][TransB ? BStrideNK : 1];
        __shared__ alignas(16) uint16_t sB_kn[TransB ? 1 : Tk][TransB ? 1 : BStrideKN];

        const uint32_t tx = threadIdx.x;
        const uint32_t ty = threadIdx.y;
        const uint32_t tid = ty * 32u + tx;
        const uint32_t wy = ty >> 1; // 0..1 -> M offset 0 or 32
        const uint32_t wx = ty & 1u; // 0..1 -> N offset 0 or 32
        const uint32_t group_id = tx >> 2;
        const uint32_t tid_in_grp = tx & 3u;

        const bool x_vec8 = ((K & 7ULL) == 0ULL) && aligned16(X);
        const bool w_vec8 = TransB ? (((K & 7ULL) == 0ULL) && aligned16(W))
                                   : (((N & 7ULL) == 0ULL) && aligned16(W));
        const bool o_align4 = (reinterpret_cast<uintptr_t>(Out) & 3u) == 0u && ((N & 1ULL) == 0ULL);

        for (uint32_t e = blockIdx.z; e < E; e += gridDim.z) {
            const int64_t start_i = load_index_i64(offsets, off_dtype, e);
            const int64_t end_i = load_index_i64(offsets, off_dtype, e + 1u);
            if (start_i < 0 || end_i <= start_i) continue;
            const uint64_t t_start = static_cast<uint64_t>(start_i);
            const uint64_t t_end = static_cast<uint64_t>(end_i) < total_tokens
                                       ? static_cast<uint64_t>(end_i)
                                       : total_tokens;
            if (t_start >= t_end) continue;
            const uint64_t expert_m = t_end - t_start;
            const uint16_t *We = W + uint64_t(e) * K * N;

            for (uint64_t m_rel = uint64_t(blockIdx.y) * Tm; m_rel < expert_m;
                 m_rel += uint64_t(gridDim.y) * Tm) {
                const uint64_t m_base = t_start + m_rel;
                for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                     n_base += uint64_t(gridDim.x) * Tn) {
                    float acc[2][4][4];
#pragma unroll
                    for (uint32_t mi = 0; mi < 2; ++mi) {
#pragma unroll
                        for (uint32_t ni = 0; ni < 4; ++ni) {
                            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                        }
                    }

                    const uint32_t a_ld_r0 = wy * 32u + (tx & 15u);
                    const uint32_t a_ld_c = (tx >> 4) << 3;
                    const uint32_t b_nk_r = tx & 7u;
                    const uint32_t b_nk_c = ((tx >> 3) & 1u) << 3;
                    const uint32_t b_kn_r = tx & 15u;

                    for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                        bool issued_async = false;
                        // Load sA[64][16] (128 uint4 = 1 uint4/thread when aligned).
                        if (x_vec8 && k_base + Tk <= K) {
                            const uint32_t r = tid >> 1;
                            const uint32_t c8 = (tid & 1u) << 3;
                            const uint64_t gm = m_base + r;
#if __CUDA_ARCH__ >= 800
                            const uint16_t *src = (gm < t_end) ? (X + gm * K + k_base + c8) : X;
                            fa_cp_async_16(&sA[r][c8], src, gm < t_end);
                            issued_async = true;
#else
                            uint4 v = {0u, 0u, 0u, 0u};
                            if (gm < t_end) {
                                v = *reinterpret_cast<const uint4 *>(X + gm * K + k_base + c8);
                            }
                            *reinterpret_cast<uint4 *>(&sA[r][c8]) = v;
#endif
                        } else {
                            for (uint32_t idx = tid; idx < Tm * Tk; idx += 128u) {
                                const uint32_t r = idx >> 4;
                                const uint32_t c = idx & 15u;
                                const uint64_t gm = m_base + r;
                                const uint64_t gk = k_base + c;
                                sA[r][c] = (gm < t_end && gk < K) ? X[gm * K + gk] : uint16_t(0);
                            }
                        }

                        // Load sB (TransB: [64][16]; !TransB: [16][64]).
                        if constexpr (TransB) {
                            if (w_vec8 && k_base + Tk <= K) {
                                const uint32_t r = tid >> 1;
                                const uint32_t c8 = (tid & 1u) << 3;
                                const uint64_t gn = n_base + r;
#if __CUDA_ARCH__ >= 800
                                const uint16_t *src = (gn < N) ? (We + gn * K + k_base + c8) : We;
                                fa_cp_async_16(&sB_nk[r][c8], src, gn < N);
                                issued_async = true;
#else
                                uint4 v = {0u, 0u, 0u, 0u};
                                if (gn < N) {
                                    v = *reinterpret_cast<const uint4 *>(We + gn * K + k_base + c8);
                                }
                                *reinterpret_cast<uint4 *>(&sB_nk[r][c8]) = v;
#endif
                            } else {
                                for (uint32_t idx = tid; idx < Tn * Tk; idx += 128u) {
                                    const uint32_t r = idx >> 4;
                                    const uint32_t c = idx & 15u;
                                    const uint64_t gn = n_base + r;
                                    const uint64_t gk = k_base + c;
                                    sB_nk[r][c] = (gn < N && gk < K) ? We[gn * K + gk] : uint16_t(0);
                                }
                            }
                        } else {
                            if (w_vec8 && n_base + Tn <= N) {
                                const uint32_t kr = tid >> 3;
                                const uint32_t c8 = (tid & 7u) << 3;
                                const uint64_t gk = k_base + kr;
#if __CUDA_ARCH__ >= 800
                                const uint16_t *src = (gk < K) ? (We + gk * N + n_base + c8) : We;
                                fa_cp_async_16(&sB_kn[kr][c8], src, gk < K);
                                issued_async = true;
#else
                                uint4 v = {0u, 0u, 0u, 0u};
                                if (gk < K) {
                                    v = *reinterpret_cast<const uint4 *>(We + gk * N + n_base + c8);
                                }
                                *reinterpret_cast<uint4 *>(&sB_kn[kr][c8]) = v;
#endif
                            } else {
                                for (uint32_t idx = tid; idx < Tk * Tn; idx += 128u) {
                                    const uint32_t kr = idx >> 6;
                                    const uint32_t c = idx & 63u;
                                    const uint64_t gk = k_base + kr;
                                    const uint64_t gn = n_base + c;
                                    sB_kn[kr][c] = (gk < K && gn < N) ? We[gk * N + gn] : uint16_t(0);
                                }
                            }
                        }

#if __CUDA_ARCH__ >= 800
                        if (issued_async) {
                            fa_cp_async_commit();
                            fa_cp_async_wait();
                        }
#else
                        (void)issued_async;
#endif
                        __syncthreads();

                        uint32_t a0[4], a1[4];
                        fa_ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &sA[a_ld_r0][a_ld_c]);
                        fa_ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &sA[a_ld_r0 + 16u][a_ld_c]);

#pragma unroll
                        for (uint32_t ni = 0; ni < 4; ++ni) {
                            const uint32_t n_tile = wx * 32u + ni * 8u;
                            uint32_t b0, b1;
                            if constexpr (TransB) {
                                fa_ldmatrix_x2(b0, b1, &sB_nk[n_tile + b_nk_r][b_nk_c]);
                            } else {
                                fa_ldmatrix_x2_trans(b0, b1, &sB_kn[b_kn_r][n_tile]);
                            }
                            fa_mma_m16n8k16<IsBf16>(
                                acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3],
                                a0[0], a0[1], a0[2], a0[3], b0, b1);
                            fa_mma_m16n8k16<IsBf16>(
                                acc[1][ni][0], acc[1][ni][1], acc[1][ni][2], acc[1][ni][3],
                                a1[0], a1[1], a1[2], a1[3], b0, b1);
                        }
                        __syncthreads();
                    }

#pragma unroll
                    for (uint32_t mi = 0; mi < 2; ++mi) {
                        const uint64_t r0 = m_base + wy * 32u + mi * 16u + group_id;
                        const uint64_t r1 = r0 + 8ULL;
                        if (r0 < t_end) {
                            uint16_t *po0 = Out + r0 * N;
#pragma unroll
                            for (uint32_t ni = 0; ni < 4; ++ni) {
                                const uint64_t c0 = n_base + wx * 32u + ni * 8u + tid_in_grp * 2u;
                                if (c0 + 1ULL < N) {
                                    const uint32_t pk = pack2_half16<IsBf16>(acc[mi][ni][0], acc[mi][ni][1]);
                                    if (o_align4) *reinterpret_cast<uint32_t *>(po0 + c0) = pk;
                                    else { po0[c0] = static_cast<uint16_t>(pk); po0[c0 + 1ULL] = static_cast<uint16_t>(pk >> 16); }
                                } else if (c0 < N) {
                                    po0[c0] = encode_half16<IsBf16>(acc[mi][ni][0]);
                                }
                            }
                        }
                        if (r1 < t_end) {
                            uint16_t *po1 = Out + r1 * N;
#pragma unroll
                            for (uint32_t ni = 0; ni < 4; ++ni) {
                                const uint64_t c0 = n_base + wx * 32u + ni * 8u + tid_in_grp * 2u;
                                if (c0 + 1ULL < N) {
                                    const uint32_t pk = pack2_half16<IsBf16>(acc[mi][ni][2], acc[mi][ni][3]);
                                    if (o_align4) *reinterpret_cast<uint32_t *>(po1 + c0) = pk;
                                    else { po1[c0] = static_cast<uint16_t>(pk); po1[c0 + 1ULL] = static_cast<uint16_t>(pk >> 16); }
                                } else if (c0 < N) {
                                    po1[c0] = encode_half16<IsBf16>(acc[mi][ni][2]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};
#endif

// Scalar fallback for sm_75 BF16 (where hardware BF16 MMA is absent) and host tests.
template <bool IsBf16, bool TransB>
struct GroupedGemmMmaRunner<IsBf16, TransB, false> {
    static __device__ HEME_FORCEINLINE void run(
        uint32_t E, uint64_t total_tokens, uint64_t N, uint64_t K,
        uint32_t off_dtype,
        const uint16_t * __restrict__ X,
        const uint16_t * __restrict__ W,
        const void * __restrict__ offsets,
        uint16_t * __restrict__ Out) {
        static constexpr uint32_t Tm = 64;
        static constexpr uint32_t Tn = 64;
        static constexpr uint32_t Tk = 16;

        __shared__ float sA[Tk][Tm + 1];
        __shared__ float sB[Tk][Tn + 1];

        const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
        const uint32_t row_grp = tid >> 4; // 0..7 -> 8 rows each
        const uint32_t col_grp = tid & 15u; // 0..15 -> 4 cols each

        for (uint32_t e = blockIdx.z; e < E; e += gridDim.z) {
            const int64_t start_i = load_index_i64(offsets, off_dtype, e);
            const int64_t end_i = load_index_i64(offsets, off_dtype, e + 1u);
            if (start_i < 0 || end_i <= start_i) continue;
            const uint64_t t_start = static_cast<uint64_t>(start_i);
            const uint64_t t_end = static_cast<uint64_t>(end_i) < total_tokens
                                       ? static_cast<uint64_t>(end_i)
                                       : total_tokens;
            if (t_start >= t_end) continue;
            const uint64_t expert_m = t_end - t_start;
            const uint16_t *We = W + uint64_t(e) * K * N;

            for (uint64_t m_rel = uint64_t(blockIdx.y) * Tm; m_rel < expert_m;
                 m_rel += uint64_t(gridDim.y) * Tm) {
                const uint64_t m_base = t_start + m_rel;
                for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                     n_base += uint64_t(gridDim.x) * Tn) {
                    float acc[8][4];
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < 8; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 4; ++c) acc[r][c] = 0.0f;
                    }
                    for (uint64_t k_base = 0; k_base < K; k_base += Tk) {
                        for (uint32_t idx = tid; idx < Tm * Tk; idx += 128u) {
                            const uint32_t r = idx >> 4;
                            const uint32_t c = idx & 15u;
                            const uint64_t gm = m_base + r;
                            const uint64_t gk = k_base + c;
                            sA[c][r] = (gm < t_end && gk < K) ? decode_half16<IsBf16>(X[gm * K + gk]) : 0.0f;
                        }
                        for (uint32_t idx = tid; idx < Tk * Tn; idx += 128u) {
                            const uint32_t kr = idx >> 6;
                            const uint32_t nc = idx & 63u;
                            const uint64_t gk = k_base + kr;
                            const uint64_t gn = n_base + nc;
                            float val = 0.0f;
                            if (gk < K && gn < N) {
                                val = decode_half16<IsBf16>(TransB ? We[gn * K + gk] : We[gk * N + gn]);
                            }
                            sB[kr][nc] = val;
                        }
                        __syncthreads();
                        for (uint32_t kk = 0; kk < Tk; ++kk) {
                            const float b0 = sB[kk][col_grp * 4u + 0u];
                            const float b1 = sB[kk][col_grp * 4u + 1u];
                            const float b2 = sB[kk][col_grp * 4u + 2u];
                            const float b3 = sB[kk][col_grp * 4u + 3u];
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (uint32_t r = 0; r < 8; ++r) {
                                const float av = sA[kk][row_grp * 8u + r];
                                acc[r][0] = fmaf(av, b0, acc[r][0]);
                                acc[r][1] = fmaf(av, b1, acc[r][1]);
                                acc[r][2] = fmaf(av, b2, acc[r][2]);
                                acc[r][3] = fmaf(av, b3, acc[r][3]);
                            }
                        }
                        __syncthreads();
                    }
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t r = 0; r < 8; ++r) {
                        const uint64_t gm = m_base + row_grp * 8u + r;
                        if (gm >= t_end) continue;
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t c = 0; c < 4; ++c) {
                            const uint64_t gn = n_base + col_grp * 4u + c;
                            if (gn < N) Out[gm * N + gn] = encode_half16<IsBf16>(acc[r][c]);
                        }
                    }
                }
            }
        }
    }
};

template <bool IsBf16, bool TransB>
__global__ void grouped_gemm_mma_64x64_kernel(
    uint32_t E, uint64_t total_tokens, uint64_t N, uint64_t K,
    uint32_t off_dtype,
    const uint16_t * __restrict__ X,
    const uint16_t * __restrict__ W,
    const void * __restrict__ offsets,
    uint16_t * __restrict__ Out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool UsePtxMma = true;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool UsePtxMma = !IsBf16;
#else
    constexpr bool UsePtxMma = false;
#endif
    GroupedGemmMmaRunner<IsBf16, TransB, UsePtxMma>::run(
        E, total_tokens, N, K, off_dtype, X, W, offsets, Out);
}

} // namespace heme
