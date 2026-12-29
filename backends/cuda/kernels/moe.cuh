// Zero-spill sparse MoE token-routed grouped GEMM CUDA kernel (`HE_GROUPED_GEMM`).
#pragma once

#include "common.cuh"

namespace heme {

// Shared-memory tiled sparse MoE grouped GEMM:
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

} // namespace heme
