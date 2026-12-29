// Zero-spill dequant-on-the-fly quantized GEMM CUDA kernels:
// W4A16 (INT4 & NF4 blockwise), W8A8 integer GEMM, GGML Q4_0, and GGML Q8_0.
#pragma once

#include "common.cuh"

namespace heme {

// Computes Out[M, N] = A[M, K] @ W[N, K]^T for GGML Q4_0 weights (32 elems -> 18 bytes/block).
// Block = (32, 4): 4 warps compute 4 output elements (m, n) concurrently with warp reduction.
__global__ void qmatmul_q4_0_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t a_dtype, uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    void * __restrict__ Out) {
    static constexpr uint32_t Warps = 4;
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint64_t n_blocks_k = K >> 5;
    const uint64_t row_bytes = n_blocks_k * 18ULL;

    for (uint64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const uint64_t a_row = m * K;
        for (uint64_t n_base = uint64_t(blockIdx.x) * Warps; n_base < N;
             n_base += uint64_t(gridDim.x) * Warps) {
            const uint64_t n = n_base + ty;
            float acc = 0.0f;
            if (n < N) {
                const uint8_t *w_row = W + n * row_bytes;
                for (uint64_t blk = 0; blk < n_blocks_k; ++blk) {
                    const uint8_t *p = w_row + blk * 18ULL;
                    const float d = f16_to_f32(load_u16_le(p));
                    const uint8_t packed = p[2 + (tx & 15u)];
                    const int nib = (tx < 16u ? (packed & 0x0Fu) : (packed >> 4)) - 8;
                    const float wv = static_cast<float>(nib) * d;
                    const float av = load_scalar_as_f32(A, a_dtype, a_row + (blk << 5) + tx);
                    acc = fmaf(av, wv, acc);
                }
            }
            const float sum = combine_subwarp<float, false, warp_size>(acc, host_fscratch);
            if (n < N && tx == 0) {
                store_f32_as_scalar(Out, out_dtype, m * N + n, sum);
            }
        }
    }
}

// Computes Out[M, N] = A[M, K] @ W[N, K]^T for QLoRA NF4 blockwise weights (32 elems -> 18 bytes/block).
// Loads the 16-entry NF4 codebook into shared memory once per block for zero stack frame / zero spill.
__global__ void qmatmul_nf4_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t a_dtype, uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    void * __restrict__ Out) {
    static constexpr uint32_t Warps = 4;
    __shared__ float sNf4[16];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    if (ty == 0 && tx < 16) sNf4[tx] = nf4_dequant_nibble(static_cast<uint8_t>(tx));
    __syncthreads();

    const uint64_t n_blocks_k = K >> 5;
    const uint64_t row_bytes = n_blocks_k * 18ULL;

    for (uint64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const uint64_t a_row = m * K;
        for (uint64_t n_base = uint64_t(blockIdx.x) * Warps; n_base < N;
             n_base += uint64_t(gridDim.x) * Warps) {
            const uint64_t n = n_base + ty;
            float acc = 0.0f;
            if (n < N) {
                const uint8_t *w_row = W + n * row_bytes;
                for (uint64_t blk = 0; blk < n_blocks_k; ++blk) {
                    const uint8_t *p = w_row + blk * 18ULL;
                    const float d = f16_to_f32(load_u16_le(p));
                    const uint8_t packed = p[2 + (tx >> 1)];
                    const uint32_t nib = (tx & 1u) == 0u ? (packed & 0x0Fu) : (packed >> 4);
                    const float wv = sNf4[nib] * d;
                    const float av = load_scalar_as_f32(A, a_dtype, a_row + (blk << 5) + tx);
                    acc = fmaf(av, wv, acc);
                }
            }
            const float sum = combine_subwarp<float, false, warp_size>(acc, host_fscratch);
            if (n < N && tx == 0) {
                store_f32_as_scalar(Out, out_dtype, m * N + n, sum);
            }
        }
    }
}

// Computes Out[M, N] = A[M, K] @ W[N, K]^T for GGML Q8_0 weights (32 elems -> 34 bytes/block).
__global__ void qmatmul_q8_0_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t a_dtype, uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    void * __restrict__ Out) {
    static constexpr uint32_t Warps = 4;
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint64_t n_blocks_k = K >> 5;
    const uint64_t row_bytes = n_blocks_k * 34ULL;

    for (uint64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const uint64_t a_row = m * K;
        for (uint64_t n_base = uint64_t(blockIdx.x) * Warps; n_base < N;
             n_base += uint64_t(gridDim.x) * Warps) {
            const uint64_t n = n_base + ty;
            float acc = 0.0f;
            if (n < N) {
                const uint8_t *w_row = W + n * row_bytes;
                for (uint64_t blk = 0; blk < n_blocks_k; ++blk) {
                    const uint8_t *p = w_row + blk * 34ULL;
                    const float d = f16_to_f32(load_u16_le(p));
                    const float wv = static_cast<float>(static_cast<int8_t>(p[2 + tx])) * d;
                    const float av = load_scalar_as_f32(A, a_dtype, a_row + (blk << 5) + tx);
                    acc = fmaf(av, wv, acc);
                }
            }
            const float sum = combine_subwarp<float, false, warp_size>(acc, host_fscratch);
            if (n < N && tx == 0) {
                store_f32_as_scalar(Out, out_dtype, m * N + n, sum);
            }
        }
    }
}

// Computes Out[M, N] = A[M, K] @ W[N, K]^T for packed W4A16 INT4 weights (2 nibbles/byte, bias +8)
// with per-group FP32 scales[N, K / group_size].
__global__ void qmatmul_w4a16_int4_kernel(
    uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
    uint32_t a_dtype, uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    static constexpr uint32_t Warps = 4;
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint64_t row_bytes = K >> 1;
    const uint64_t num_groups = K / group_size;

    for (uint64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const uint64_t a_row = m * K;
        for (uint64_t n_base = uint64_t(blockIdx.x) * Warps; n_base < N;
             n_base += uint64_t(gridDim.x) * Warps) {
            const uint64_t n = n_base + ty;
            float acc = 0.0f;
            if (n < N) {
                const uint8_t *w_row = W + n * row_bytes;
                const float *sc_row = scales + n * num_groups;
                for (uint64_t k = tx; k < K; k += warp_size) {
                    const uint8_t packed = w_row[k >> 1];
                    const int nib = ((k & 1ULL) == 0 ? (packed & 0x0Fu) : (packed >> 4)) - 8;
                    const float wv = static_cast<float>(nib) * sc_row[k / group_size];
                    const float av = load_scalar_as_f32(A, a_dtype, a_row + k);
                    acc = fmaf(av, wv, acc);
                }
            }
            const float sum = combine_subwarp<float, false, warp_size>(acc, host_fscratch);
            if (n < N && tx == 0) {
                store_f32_as_scalar(Out, out_dtype, m * N + n, sum);
            }
        }
    }
}

// Computes Out[M, N] = (A_i8[M, K] @ W_i8[N, K]^T) * scale_a * scale_b with exact int32 accumulation.
__global__ void qmatmul_w8a8_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t out_dtype, bool per_channel,
    const int8_t * __restrict__ A,
    const int8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    static constexpr uint32_t Warps = 4;
#ifndef __CUDACC__
    __shared__ int host_iscratch[Warps * warp_size];
#else
    int *host_iscratch = nullptr;
#endif
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;

    for (uint64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const int8_t *a_row = A + m * K;
        const float sa = per_channel ? scales[m] : scales[0];
        for (uint64_t n_base = uint64_t(blockIdx.x) * Warps; n_base < N;
             n_base += uint64_t(gridDim.x) * Warps) {
            const uint64_t n = n_base + ty;
            int acc = 0;
            if (n < N) {
                const int8_t *w_row = W + n * K;
                for (uint64_t k = tx; k < K; k += warp_size) {
                    acc += static_cast<int>(a_row[k]) * static_cast<int>(w_row[k]);
                }
            }
            const int sum = combine_subwarp<int, false, warp_size>(acc, host_iscratch);
            if (n < N && tx == 0) {
                const float sb = per_channel ? scales[M + n] : scales[1];
                store_f32_as_scalar(Out, out_dtype, m * N + n, static_cast<float>(sum) * sa * sb);
            }
        }
    }
}

} // namespace heme
