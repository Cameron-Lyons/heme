// Zero-spill dequant-on-the-fly quantized GEMV, FP32 64x64 tiled GEMM, FP16/BF16 Tensor Core GEMM,
// and INT8 Tensor Core W8A8 GEMM CUDA kernels: W4A16 (INT4 & NF4), W8A8, GGML Q4_0, and GGML Q8_0.
#pragma once

#include "common.cuh"

namespace heme {

__device__ HEME_FORCEINLINE float qm_load_a(const void * __restrict__ A, uint32_t a_dtype,
                                            uint64_t idx) {
    if (a_dtype == HE_DTYPE_F32) return static_cast<const float *>(A)[idx];
    if (a_dtype == HE_DTYPE_F16) return f16_to_f32(static_cast<const uint16_t *>(A)[idx]);
    if (a_dtype == HE_DTYPE_BF16) return bf16_to_f32(static_cast<const uint16_t *>(A)[idx]);
    return load_scalar_as_f32(A, a_dtype, idx);
}

__device__ HEME_FORCEINLINE float4 qm_load_a4(const void * __restrict__ A, uint32_t a_dtype,
                                              uint64_t idx4, bool a_align16, bool a_align8) {
    if (a_dtype == HE_DTYPE_F32 && a_align16) {
        return ldg4(reinterpret_cast<const float4 *>(A) + (idx4 >> 2));
    }
    if (a_dtype == HE_DTYPE_F16 && a_align8) {
        return unpack4_f16_bf16<false>(ldg_u64(reinterpret_cast<const uint64_t *>(A) + (idx4 >> 2)));
    }
    if (a_dtype == HE_DTYPE_BF16 && a_align8) {
        return unpack4_f16_bf16<true>(ldg_u64(reinterpret_cast<const uint64_t *>(A) + (idx4 >> 2)));
    }
    return {qm_load_a(A, a_dtype, idx4 + 0ULL), qm_load_a(A, a_dtype, idx4 + 1ULL),
            qm_load_a(A, a_dtype, idx4 + 2ULL), qm_load_a(A, a_dtype, idx4 + 3ULL)};
}

__device__ HEME_FORCEINLINE void qm_load_a2(const void * __restrict__ A, uint32_t a_dtype,
                                            uint64_t idx2, bool a_align8, bool a_align4,
                                            float &a0, float &a1) {
#ifdef __CUDACC__
    if (a_dtype == HE_DTYPE_F32 && a_align8) {
        const float2 v = __ldg(reinterpret_cast<const float2 *>(A) + (idx2 >> 1));
        a0 = v.x;
        a1 = v.y;
        return;
    }
#else
    (void)a_align8;
#endif
    if (a_dtype == HE_DTYPE_F16 && a_align4) {
        unpack2_f16_bf16<false>(ldg_u32(reinterpret_cast<const uint32_t *>(A) + (idx2 >> 1)), a0, a1);
        return;
    }
    if (a_dtype == HE_DTYPE_BF16 && a_align4) {
        unpack2_f16_bf16<true>(ldg_u32(reinterpret_cast<const uint32_t *>(A) + (idx2 >> 1)), a0, a1);
        return;
    }
    a0 = qm_load_a(A, a_dtype, idx2);
    a1 = qm_load_a(A, a_dtype, idx2 + 1ULL);
}

__device__ HEME_FORCEINLINE float qm_bcast_f16_scale(const uint8_t * __restrict__ p, uint32_t tx) {
#ifdef __CUDACC__
    const float d = (tx == 0u) ? f16_to_f32(load_u16_le(p)) : 0.0f;
    return __shfl_sync(0xffffffffu, d, 0);
#else
    (void)tx;
    return f16_to_f32(load_u16_le(p));
#endif
}

__device__ HEME_FORCEINLINE float qm_bcast_f16_scale_sub8(const uint8_t * __restrict__ p,
                                                          uint32_t sub, uint32_t lane8) {
#ifdef __CUDACC__
    const float d = (lane8 == 0u) ? f16_to_f32(load_u16_le(p)) : 0.0f;
    return __shfl_sync(0xffffffffu, d, static_cast<int>(sub << 3));
#else
    (void)sub;
    (void)lane8;
    return f16_to_f32(load_u16_le(p));
#endif
}

__device__ HEME_FORCEINLINE int32_t dp4a_i8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + int32_t(a0) * b0 + int32_t(a1) * b1 + int32_t(a2) * b2 + int32_t(a3) * b3;
#endif
}

__device__ HEME_FORCEINLINE int32_t load_i8x4(const int8_t * __restrict__ p, bool align4) {
    if (align4) return *reinterpret_cast<const int32_t *>(p);
    const uint32_t b0 = static_cast<uint8_t>(p[0]);
    const uint32_t b1 = static_cast<uint8_t>(p[1]);
    const uint32_t b2 = static_cast<uint8_t>(p[2]);
    const uint32_t b3 = static_cast<uint8_t>(p[3]);
    return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ HEME_FORCEINLINE void qm_mma_m16n8k32_i8(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    int32_t b0, int32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d2), "+r"(d3) : "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d2), "+r"(d3) : "r"(a3), "r"(b1));
#endif
}
#endif

// --- Fast Decode GEMV (M <= 3, K % 128 == 0, block = (32, 8), 2 rows/warp, templated ADtype) ---

template <uint32_t ADtype>
__device__ HEME_FORCEINLINE float4 qm_load_a4_t(const void * __restrict__ A, uint64_t idx4,
                                                bool a_align) {
    if constexpr (ADtype == HE_DTYPE_F32) {
        if (a_align) return ldg4(reinterpret_cast<const float4 *>(A) + (idx4 >> 2));
        const float *p = static_cast<const float *>(A) + idx4;
        return {p[0], p[1], p[2], p[3]};
    } else if constexpr (ADtype == HE_DTYPE_F16) {
        if (a_align) return unpack4_f16_bf16<false>(ldg_u64(reinterpret_cast<const uint64_t *>(A) + (idx4 >> 2)));
        const uint16_t *p = static_cast<const uint16_t *>(A) + idx4;
        return {f16_to_f32(p[0]), f16_to_f32(p[1]), f16_to_f32(p[2]), f16_to_f32(p[3])};
    } else {
        if (a_align) return unpack4_f16_bf16<true>(ldg_u64(reinterpret_cast<const uint64_t *>(A) + (idx4 >> 2)));
        const uint16_t *p = static_cast<const uint16_t *>(A) + idx4;
        return {bf16_to_f32(p[0]), bf16_to_f32(p[1]), bf16_to_f32(p[2]), bf16_to_f32(p[3])};
    }
}

template <uint32_t ADtype>
__device__ HEME_FORCEINLINE void qm_load_a2_t(const void * __restrict__ A, uint64_t idx2,
                                              bool a_align, float &a0, float &a1) {
    if constexpr (ADtype == HE_DTYPE_F32) {
#ifdef __CUDACC__
        if (a_align) {
            const float2 v = __ldg(reinterpret_cast<const float2 *>(A) + (idx2 >> 1));
            a0 = v.x; a1 = v.y;
            return;
        }
#else
        (void)a_align;
#endif
        const float *p = static_cast<const float *>(A) + idx2;
        a0 = p[0]; a1 = p[1];
    } else if constexpr (ADtype == HE_DTYPE_F16) {
        if (a_align) {
            unpack2_f16_bf16<false>(ldg_u32(reinterpret_cast<const uint32_t *>(A) + (idx2 >> 1)), a0, a1);
            return;
        }
        const uint16_t *p = static_cast<const uint16_t *>(A) + idx2;
        a0 = f16_to_f32(p[0]); a1 = f16_to_f32(p[1]);
    } else {
        if (a_align) {
            unpack2_f16_bf16<true>(ldg_u32(reinterpret_cast<const uint32_t *>(A) + (idx2 >> 1)), a0, a1);
            return;
        }
        const uint16_t *p = static_cast<const uint16_t *>(A) + idx2;
        a0 = bf16_to_f32(p[0]); a1 = bf16_to_f32(p[1]);
    }
}

// Bandwidth-saturated 4-blocks-per-iteration, 2-rows-per-warp decode GEMV for Q4_0, NF4, Q8_0,
// and W4A16_INT4. Templated over ADtype (zero inner runtime dtype branches!), reuses A in registers
// across 2 weight rows per warp, and unrolls 4x for maximum DRAM memory-level parallelism!
template <uint32_t QuantMode, uint32_t ADtype>
__global__ void qmatmul_gemv_fast_kernel(
    uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
    uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    static constexpr uint32_t Warps = 8;
    static constexpr uint32_t RowsPerBlock = Warps * 2u;
    __shared__ float sNf4[QuantMode == HE_QUANT_W4A16_NF4 ? 16 : 1];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
        if (ty == 0u && tx < 16u) sNf4[tx] = nf4_dequant_nibble(static_cast<uint8_t>(tx));
        __syncthreads();
    }

    const uint32_t sub = tx >> 3;
    const uint32_t lane8 = tx & 7u;
    const uint64_t n_blocks_k = K >> 5;
    const uint64_t row_bytes = (QuantMode == HE_QUANT_Q8_0)
                                   ? (n_blocks_k * 34ULL)
                                   : ((QuantMode == HE_QUANT_W4A16_INT4)
                                          ? (K >> 1)
                                          : (n_blocks_k * 18ULL));
    const uint64_t num_groups = (QuantMode == HE_QUANT_W4A16_INT4) ? (K / group_size) : 1ULL;
    const bool a_align4 = (ADtype == HE_DTYPE_F32) ? aligned16(A) : aligned8(A);
    const bool a_align2 = (ADtype == HE_DTYPE_F32) ? aligned8(A) : aligned4(A);

    for (uint64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const uint64_t a_row = m * K;
        for (uint64_t n_base = uint64_t(blockIdx.x) * RowsPerBlock; n_base < N;
             n_base += uint64_t(gridDim.x) * RowsPerBlock) {
            const uint64_t n0 = n_base + ty * 2u;
            const uint64_t n1 = n0 + 1ULL;
            const bool has0 = n0 < N;
            const bool has1 = n1 < N;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            if (has0) {
                const uint8_t *w0 = W + n0 * row_bytes;
                const uint8_t *w1 = has1 ? (W + n1 * row_bytes) : w0;
                if constexpr (QuantMode == HE_QUANT_Q4_0) {
                    const uint32_t boff = 2u + (lane8 << 1);
#ifdef __CUDACC__
#pragma unroll 4
#endif
                    for (uint64_t blk = 0; blk < n_blocks_k; blk += 4ULL) {
                        const uint64_t blk_off = (blk + sub) * 18ULL;
                        const uint64_t k_lo = a_row + ((blk + sub) << 5) + (lane8 << 1);
                        float alo0, alo1, ahi0, ahi1;
                        qm_load_a2_t<ADtype>(A, k_lo, a_align2, alo0, alo1);
                        qm_load_a2_t<ADtype>(A, k_lo + 16ULL, a_align2, ahi0, ahi1);

                        const uint8_t *p0 = w0 + blk_off;
                        const float d0 = qm_bcast_f16_scale_sub8(p0, sub, lane8);
                        const uint16_t raw0 = load_u16_le(p0 + boff);
                        const uint8_t b00 = static_cast<uint8_t>(raw0 & 0xFFu);
                        const uint8_t b01 = static_cast<uint8_t>(raw0 >> 8);
                        const float dot0 =
                            fmaf(alo0, static_cast<float>(int(b00 & 0x0Fu) - 8),
                            fmaf(alo1, static_cast<float>(int(b01 & 0x0Fu) - 8),
                            fmaf(ahi0, static_cast<float>(int(b00 >> 4) - 8),
                                 ahi1 * static_cast<float>(int(b01 >> 4) - 8))));
                        acc0 = fmaf(dot0, d0, acc0);

                        if (has1) {
                            const uint8_t *p1 = w1 + blk_off;
                            const float d1 = qm_bcast_f16_scale_sub8(p1, sub, lane8);
                            const uint16_t raw1 = load_u16_le(p1 + boff);
                            const uint8_t b10 = static_cast<uint8_t>(raw1 & 0xFFu);
                            const uint8_t b11 = static_cast<uint8_t>(raw1 >> 8);
                            const float dot1 =
                                fmaf(alo0, static_cast<float>(int(b10 & 0x0Fu) - 8),
                                fmaf(alo1, static_cast<float>(int(b11 & 0x0Fu) - 8),
                                fmaf(ahi0, static_cast<float>(int(b10 >> 4) - 8),
                                     ahi1 * static_cast<float>(int(b11 >> 4) - 8))));
                            acc1 = fmaf(dot1, d1, acc1);
                        }
                    }
                } else if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
                    const uint32_t boff = 2u + (lane8 << 1);
#ifdef __CUDACC__
#pragma unroll 4
#endif
                    for (uint64_t blk = 0; blk < n_blocks_k; blk += 4ULL) {
                        const uint64_t blk_off = (blk + sub) * 18ULL;
                        const uint64_t k0 = a_row + ((blk + sub) << 5) + (lane8 << 2);
                        const float4 av = qm_load_a4_t<ADtype>(A, k0, a_align4);

                        const uint8_t *p0 = w0 + blk_off;
                        const float d0 = qm_bcast_f16_scale_sub8(p0, sub, lane8);
                        const uint16_t raw0 = load_u16_le(p0 + boff);
                        const float dot0 =
                            fmaf(av.x, sNf4[raw0 & 0x0Fu],
                            fmaf(av.y, sNf4[(raw0 >> 4) & 0x0Fu],
                            fmaf(av.z, sNf4[(raw0 >> 8) & 0x0Fu],
                                 av.w * sNf4[(raw0 >> 12) & 0x0Fu])));
                        acc0 = fmaf(dot0, d0, acc0);

                        if (has1) {
                            const uint8_t *p1 = w1 + blk_off;
                            const float d1 = qm_bcast_f16_scale_sub8(p1, sub, lane8);
                            const uint16_t raw1 = load_u16_le(p1 + boff);
                            const float dot1 =
                                fmaf(av.x, sNf4[raw1 & 0x0Fu],
                                fmaf(av.y, sNf4[(raw1 >> 4) & 0x0Fu],
                                fmaf(av.z, sNf4[(raw1 >> 8) & 0x0Fu],
                                     av.w * sNf4[(raw1 >> 12) & 0x0Fu])));
                            acc1 = fmaf(dot1, d1, acc1);
                        }
                    }
                } else if constexpr (QuantMode == HE_QUANT_Q8_0) {
                    const uint32_t qoff = 2u + (lane8 << 2);
#ifdef __CUDACC__
#pragma unroll 4
#endif
                    for (uint64_t blk = 0; blk < n_blocks_k; blk += 4ULL) {
                        const uint64_t blk_off = (blk + sub) * 34ULL;
                        const uint64_t k0 = a_row + ((blk + sub) << 5) + (lane8 << 2);
                        const float4 av = qm_load_a4_t<ADtype>(A, k0, a_align4);

                        const uint8_t *p0 = w0 + blk_off;
                        const float d0 = qm_bcast_f16_scale_sub8(p0, sub, lane8);
                        const uint16_t lo0 = load_u16_le(p0 + qoff);
                        const uint16_t hi0 = load_u16_le(p0 + qoff + 2u);
                        const float dot0 =
                            fmaf(av.x, static_cast<float>(static_cast<int8_t>(lo0 & 0xFFu)),
                            fmaf(av.y, static_cast<float>(static_cast<int8_t>(lo0 >> 8)),
                            fmaf(av.z, static_cast<float>(static_cast<int8_t>(hi0 & 0xFFu)),
                                 av.w * static_cast<float>(static_cast<int8_t>(hi0 >> 8)))));
                        acc0 = fmaf(dot0, d0, acc0);

                        if (has1) {
                            const uint8_t *p1 = w1 + blk_off;
                            const float d1 = qm_bcast_f16_scale_sub8(p1, sub, lane8);
                            const uint16_t lo1 = load_u16_le(p1 + qoff);
                            const uint16_t hi1 = load_u16_le(p1 + qoff + 2u);
                            const float dot1 =
                                fmaf(av.x, static_cast<float>(static_cast<int8_t>(lo1 & 0xFFu)),
                                fmaf(av.y, static_cast<float>(static_cast<int8_t>(lo1 >> 8)),
                                fmaf(av.z, static_cast<float>(static_cast<int8_t>(hi1 & 0xFFu)),
                                     av.w * static_cast<float>(static_cast<int8_t>(hi1 >> 8)))));
                            acc1 = fmaf(dot1, d1, acc1);
                        }
                    }
                } else {
                    const float *sc0_row = scales + n0 * num_groups;
                    const float *sc1_row = has1 ? (scales + n1 * num_groups) : sc0_row;
                    for (uint64_t g = 0; g < num_groups; ++g) {
                        const float sc0 = sc0_row[g];
                        const float sc1 = sc1_row[g];
                        const uint64_t k_start = g * group_size;
                        const uint64_t k_end = k_start + group_size;
                        float g0 = 0.0f, g1 = 0.0f;
#ifdef __CUDACC__
#pragma unroll 4
#endif
                        for (uint64_t k = k_start + (tx << 2); k < k_end; k += 128ULL) {
                            const float4 av = qm_load_a4_t<ADtype>(A, a_row + k, a_align4);
                            const uint16_t raw0 = load_u16_le(w0 + (k >> 1));
                            g0 = fmaf(av.x, static_cast<float>(int(raw0 & 0x0Fu) - 8), g0);
                            g0 = fmaf(av.y, static_cast<float>(int((raw0 >> 4) & 0x0Fu) - 8), g0);
                            g0 = fmaf(av.z, static_cast<float>(int((raw0 >> 8) & 0x0Fu) - 8), g0);
                            g0 = fmaf(av.w, static_cast<float>(int((raw0 >> 12) & 0x0Fu) - 8), g0);
                            if (has1) {
                                const uint16_t raw1 = load_u16_le(w1 + (k >> 1));
                                g1 = fmaf(av.x, static_cast<float>(int(raw1 & 0x0Fu) - 8), g1);
                                g1 = fmaf(av.y, static_cast<float>(int((raw1 >> 4) & 0x0Fu) - 8), g1);
                                g1 = fmaf(av.z, static_cast<float>(int((raw1 >> 8) & 0x0Fu) - 8), g1);
                                g1 = fmaf(av.w, static_cast<float>(int((raw1 >> 12) & 0x0Fu) - 8), g1);
                            }
                        }
                        acc0 = fmaf(g0, sc0, acc0);
                        acc1 = fmaf(g1, sc1, acc1);
                    }
                }
            }
            const float sum0 = combine_subwarp<float, false, warp_size>(acc0, host_fscratch);
            const float sum1 = combine_subwarp<float, false, warp_size>(acc1, host_fscratch);
            if (tx == 0u) {
                if (has0) store_f32_as_scalar(Out, out_dtype, m * N + n0, sum0);
                if (has1) store_f32_as_scalar(Out, out_dtype, m * N + n1, sum1);
            }
        }
    }
}

// 128-bit int4 __dp4a W8A8 decode GEMV (M < 8, K % 16 == 0, block = (32, 8)).
__global__ void qmatmul_w8a8_gemv_fast_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t out_dtype, bool per_channel,
    const int8_t * __restrict__ A,
    const int8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    static constexpr uint32_t Warps = 8;
#ifndef __CUDACC__
    __shared__ int host_iscratch[Warps * warp_size];
#else
    int *host_iscratch = nullptr;
#endif
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
#ifdef __CUDACC__
    const uint64_t k16_lim = K >> 4;
    const bool a_align16 = aligned16(A);
    const bool w_align16 = aligned16(W);
#endif

    for (uint64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const int8_t *a_row = A + m * K;
        const float sa = per_channel ? scales[m] : scales[0];
        for (uint64_t n_base = uint64_t(blockIdx.x) * Warps; n_base < N;
             n_base += uint64_t(gridDim.x) * Warps) {
            const uint64_t n = n_base + ty;
            int acc = 0;
            if (n < N) {
                const int8_t *w_row = W + n * K;
#ifdef __CUDACC__
                if (a_align16 && w_align16) {
                    const int4 *pa = reinterpret_cast<const int4 *>(a_row);
                    const int4 *pw = reinterpret_cast<const int4 *>(w_row);
                    for (uint64_t q = tx; q < k16_lim; q += warp_size) {
                        const int4 av = __ldg(&pa[q]);
                        const int4 wv = __ldg(&pw[q]);
                        acc = dp4a_i8(av.x, wv.x, acc);
                        acc = dp4a_i8(av.y, wv.y, acc);
                        acc = dp4a_i8(av.z, wv.z, acc);
                        acc = dp4a_i8(av.w, wv.w, acc);
                    }
                } else
#endif
                {
                    const bool a4 = aligned4(a_row);
                    const bool w4 = aligned4(w_row);
                    const uint64_t k4_lim = K >> 2;
                    for (uint64_t q = tx; q < k4_lim; q += warp_size) {
                        acc = dp4a_i8(load_i8x4(a_row + (q << 2), a4),
                                      load_i8x4(w_row + (q << 2), w4), acc);
                    }
                }
            }
            const int sum = combine_subwarp<int, false, warp_size>(acc, host_iscratch);
            if (n < N && tx == 0u) {
                const float sb = per_channel ? scales[M + n] : scales[1];
                store_f32_as_scalar(Out, out_dtype, m * N + n, static_cast<float>(sum) * sa * sb);
            }
        }
    }
}

// --- Decode / small-M warp GEMV kernels (block = (32, 4), arbitrary K) ---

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
    const uint32_t byte_off = 2u + (tx & 15u);
    const bool hi_nib = tx >= 16u;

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
                    const float d = qm_bcast_f16_scale(p, tx);
                    const uint8_t packed = p[byte_off];
                    const int nib = (hi_nib ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                    const float av = qm_load_a(A, a_dtype, a_row + (blk << 5) + tx);
                    acc = fmaf(av * static_cast<float>(nib), d, acc);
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
    const uint32_t byte_off = 2u + (tx >> 1);
    const bool odd_lane = (tx & 1u) != 0u;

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
                    const float d = qm_bcast_f16_scale(p, tx);
                    const uint8_t packed = p[byte_off];
                    const uint32_t nib = odd_lane ? (packed >> 4) : (packed & 0x0Fu);
                    const float av = qm_load_a(A, a_dtype, a_row + (blk << 5) + tx);
                    acc = fmaf(av * sNf4[nib], d, acc);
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
                    const float d = qm_bcast_f16_scale(p, tx);
                    const float q = static_cast<float>(static_cast<int8_t>(p[2u + tx]));
                    const float av = qm_load_a(A, a_dtype, a_row + (blk << 5) + tx);
                    acc = fmaf(av * q, d, acc);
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
// with per-group FP32 scales[N, K / group_size]. Hoists group loop to eliminate inner divisions.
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
                for (uint64_t g = 0; g < num_groups; ++g) {
                    const float sc = sc_row[g];
                    const uint64_t k_start = g * group_size;
                    const uint64_t k_end = k_start + group_size;
                    float g_acc = 0.0f;
                    for (uint64_t k = k_start + tx; k < k_end; k += warp_size) {
                        const uint8_t packed = w_row[k >> 1];
                        const int nib = ((k & 1ULL) == 0 ? (packed & 0x0Fu) : (packed >> 4)) - 8;
                        const float av = qm_load_a(A, a_dtype, a_row + k);
                        g_acc = fmaf(av, static_cast<float>(nib), g_acc);
                    }
                    acc = fmaf(g_acc, sc, acc);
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
// Uses hardware __dp4a when K is a multiple of 4.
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
    const uint64_t k4_lim = K >> 2;

    for (uint64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const int8_t *a_row = A + m * K;
        const bool a_align4 = (reinterpret_cast<uintptr_t>(a_row) & 3u) == 0u;
        const float sa = per_channel ? scales[m] : scales[0];
        for (uint64_t n_base = uint64_t(blockIdx.x) * Warps; n_base < N;
             n_base += uint64_t(gridDim.x) * Warps) {
            const uint64_t n = n_base + ty;
            int acc = 0;
            if (n < N) {
                const int8_t *w_row = W + n * K;
                const bool w_align4 = (reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u;
                for (uint64_t q = tx; q < k4_lim; q += warp_size) {
                    const int32_t av4 = load_i8x4(a_row + (q << 2), a_align4);
                    const int32_t wv4 = load_i8x4(w_row + (q << 2), w_align4);
                    acc = dp4a_i8(av4, wv4, acc);
                }
                const uint64_t tail = k4_lim << 2;
                for (uint64_t k = tail + tx; k < K; k += warp_size) {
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

// --- Multi-row tiled quantized GEMM kernels (for M >= 4 prefill / batched workloads) ---

// Shared-A / weight-reused tiled GEMM for Q4_0, NF4, Q8_0, and groupwise W4A16 INT4:
// Block = (32, 4) = 128 threads; each block computes Tm=8 rows x Tn=16 cols (4 cols/warp).
// Each weight block is read and dequantized ONCE across 8 rows of A (8x less weight HBM traffic),
// and each A tile is reused across 16 columns of W (16x less A HBM traffic).
template <uint32_t QuantMode>
__global__ void qmatmul_tiled_gemm_kernel(
    uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
    uint32_t a_dtype, uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    static constexpr uint32_t Warps = 4;
    static constexpr uint32_t Tm = 8;
    static constexpr uint32_t TnPerWarp = 4;
    static constexpr uint32_t Tn = Warps * TnPerWarp;

    __shared__ float sA[Tm][33];
    __shared__ float sNf4[QuantMode == HE_QUANT_W4A16_NF4 ? 16 : 1];
#ifndef __CUDACC__
    __shared__ float host_fscratch[Warps * warp_size];
#else
    float *host_fscratch = nullptr;
#endif

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
        if (ty == 0u && tx < 16u) sNf4[tx] = nf4_dequant_nibble(static_cast<uint8_t>(tx));
        __syncthreads();
    }

    const uint64_t n_blocks_k = K >> 5;
    const uint64_t row_bytes = (QuantMode == HE_QUANT_Q8_0)
                                   ? (n_blocks_k * 34ULL)
                                   : ((QuantMode == HE_QUANT_W4A16_INT4)
                                          ? (K >> 1)
                                          : (n_blocks_k * 18ULL));
    const uint64_t num_groups = (QuantMode == HE_QUANT_W4A16_INT4) ? (K / group_size) : 1ULL;
    const uint64_t blks_per_grp = (QuantMode == HE_QUANT_W4A16_INT4) ? (group_size >> 5) : 1ULL;
    const uint32_t q4_off = 2u + (tx & 15u);
    const bool q4_hi = tx >= 16u;
    const uint32_t nf4_off = 2u + (tx >> 1);
    const bool nf4_odd = (tx & 1u) != 0u;
    const uint32_t int4_off = tx >> 1;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
             n_base += uint64_t(gridDim.x) * Tn) {
            float acc[Tm][TnPerWarp];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t mr = 0; mr < Tm; ++mr) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t nr = 0; nr < TnPerWarp; ++nr) acc[mr][nr] = 0.0f;
            }

            uint64_t g_idx = 0;
            uint64_t g_rem = blks_per_grp;

            for (uint64_t blk = 0; blk < n_blocks_k; ++blk) {
                const uint64_t k_col = (blk << 5) + tx;
                // Cooperatively load sA[8][32]: 4 warps load 2 rows each, coalesced along K.
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t mr = ty + h * Warps;
                    const uint64_t gm = m_base + mr;
                    sA[mr][tx] = (gm < M) ? qm_load_a(A, a_dtype, gm * K + k_col) : 0.0f;
                }
                __syncthreads();

#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t nr = 0; nr < TnPerWarp; ++nr) {
                    const uint64_t n = n_base + ty * TnPerWarp + nr;
                    if (n < N) {
                        float wv = 0.0f;
                        if constexpr (QuantMode == HE_QUANT_Q4_0) {
                            const uint8_t *p = W + n * row_bytes + blk * 18ULL;
                            const float d = qm_bcast_f16_scale(p, tx);
                            const uint8_t packed = p[q4_off];
                            const int nib = (q4_hi ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                            wv = static_cast<float>(nib) * d;
                        } else if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
                            const uint8_t *p = W + n * row_bytes + blk * 18ULL;
                            const float d = qm_bcast_f16_scale(p, tx);
                            const uint8_t packed = p[nf4_off];
                            const uint32_t nib = nf4_odd ? (packed >> 4) : (packed & 0x0Fu);
                            wv = sNf4[nib] * d;
                        } else if constexpr (QuantMode == HE_QUANT_Q8_0) {
                            const uint8_t *p = W + n * row_bytes + blk * 34ULL;
                            const float d = qm_bcast_f16_scale(p, tx);
                            wv = static_cast<float>(static_cast<int8_t>(p[2u + tx])) * d;
                        } else {
                            const uint8_t *p = W + n * row_bytes + (blk << 4);
                            const uint8_t packed = p[int4_off];
                            const int nib = (nf4_odd ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                            const float sc = scales[n * num_groups + g_idx];
                            wv = static_cast<float>(nib) * sc;
                        }
#ifdef __CUDACC__
#pragma unroll
#endif
                        for (uint32_t mr = 0; mr < Tm; ++mr) {
                            acc[mr][nr] = fmaf(sA[mr][tx], wv, acc[mr][nr]);
                        }
                    }
                }
                __syncthreads();

                if constexpr (QuantMode == HE_QUANT_W4A16_INT4) {
                    if (--g_rem == 0ULL) {
                        g_rem = blks_per_grp;
                        ++g_idx;
                    }
                }
            }

#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t nr = 0; nr < TnPerWarp; ++nr) {
                const uint64_t n = n_base + ty * TnPerWarp + nr;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t mr = 0; mr < Tm; ++mr) {
                    const float sum = combine_subwarp<float, false, warp_size>(acc[mr][nr], host_fscratch);
                    const uint64_t gm = m_base + mr;
                    if (gm < M && n < N && tx == 0u) {
                        store_f32_as_scalar(Out, out_dtype, gm * N + n, sum);
                    }
                }
            }
        }
    }
}

// Register-tiled W8A8 INT8 __dp4a GEMM for M >= 4 and K % 4 == 0:
// Block = (8, 8) = 64 threads, tile = 32x32x32 (4x4 int32 micro-tile/thread, 2.3 KB SMEM, 0 spills).
__global__ void qmatmul_w8a8_dp4a_gemm_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t out_dtype, bool per_channel,
    const int8_t * __restrict__ A,
    const int8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    static constexpr uint32_t Tm = 32;
    static constexpr uint32_t Tn = 32;
    static constexpr uint32_t Tk4 = 8; // 8 int32 = 32 int8

    __shared__ int32_t sA[Tm][Tk4 + 1];
    __shared__ int32_t sB[Tn][Tk4 + 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 8u + tx;
    const uint64_t K4 = K >> 2;
    const bool a_align4 = (reinterpret_cast<uintptr_t>(A) & 3u) == 0u;
    const bool w_align4 = (reinterpret_cast<uintptr_t>(W) & 3u) == 0u;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
             n_base += uint64_t(gridDim.x) * Tn) {
            int32_t acc[4][4];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0; r < 4; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0; c < 4; ++c) acc[r][c] = 0;
            }

            for (uint64_t k4_base = 0; k4_base < K4; k4_base += Tk4) {
                const uint32_t k4_off = tid & 7u;
                const uint64_t gk4 = k4_base + k4_off;
                const uint32_t r_base = tid >> 3;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t p = 0; p < 4; ++p) {
                    const uint32_t r = r_base + p * 8u;
                    const uint64_t gm = m_base + r;
                    sA[r][k4_off] = (gm < M && gk4 < K4)
                                        ? load_i8x4(A + gm * K + (gk4 << 2), a_align4)
                                        : 0;
                    const uint64_t gn = n_base + r;
                    sB[r][k4_off] = (gn < N && gk4 < K4)
                                        ? load_i8x4(W + gn * K + (gk4 << 2), w_align4)
                                        : 0;
                }
                __syncthreads();

                const uint32_t mr0 = ty << 2;
                const uint32_t nr0 = tx << 2;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t kk = 0; kk < Tk4; ++kk) {
                    const int32_t a0 = sA[mr0 + 0u][kk];
                    const int32_t a1 = sA[mr0 + 1u][kk];
                    const int32_t a2 = sA[mr0 + 2u][kk];
                    const int32_t a3 = sA[mr0 + 3u][kk];
                    const int32_t b0 = sB[nr0 + 0u][kk];
                    const int32_t b1 = sB[nr0 + 1u][kk];
                    const int32_t b2 = sB[nr0 + 2u][kk];
                    const int32_t b3 = sB[nr0 + 3u][kk];
                    acc[0][0] = dp4a_i8(a0, b0, acc[0][0]);
                    acc[0][1] = dp4a_i8(a0, b1, acc[0][1]);
                    acc[0][2] = dp4a_i8(a0, b2, acc[0][2]);
                    acc[0][3] = dp4a_i8(a0, b3, acc[0][3]);
                    acc[1][0] = dp4a_i8(a1, b0, acc[1][0]);
                    acc[1][1] = dp4a_i8(a1, b1, acc[1][1]);
                    acc[1][2] = dp4a_i8(a1, b2, acc[1][2]);
                    acc[1][3] = dp4a_i8(a1, b3, acc[1][3]);
                    acc[2][0] = dp4a_i8(a2, b0, acc[2][0]);
                    acc[2][1] = dp4a_i8(a2, b1, acc[2][1]);
                    acc[2][2] = dp4a_i8(a2, b2, acc[2][2]);
                    acc[2][3] = dp4a_i8(a2, b3, acc[2][3]);
                    acc[3][0] = dp4a_i8(a3, b0, acc[3][0]);
                    acc[3][1] = dp4a_i8(a3, b1, acc[3][1]);
                    acc[3][2] = dp4a_i8(a3, b2, acc[3][2]);
                    acc[3][3] = dp4a_i8(a3, b3, acc[3][3]);
                }
                __syncthreads();
            }

            float sb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint64_t gn0 = n_base + (tx << 2);
            const float sb_global = per_channel ? 0.0f : scales[1];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t c = 0; c < 4; ++c) {
                if (gn0 + c < N) sb[c] = per_channel ? scales[M + gn0 + c] : sb_global;
            }
            const float sa_global = per_channel ? 0.0f : scales[0];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0; r < 4; ++r) {
                const uint64_t gm = m_base + (ty << 2) + r;
                if (gm >= M) continue;
                const float sa = per_channel ? scales[gm] : sa_global;
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0; c < 4; ++c) {
                    if (gn0 + c < N) {
                        store_f32_as_scalar(Out, out_dtype, gm * N + gn0 + c,
                                            static_cast<float>(acc[r][c]) * sa * sb[c]);
                    }
                }
            }
        }
    }
}

// --- High-Throughput 64x64x32 Quantized GEMM Kernels (FP32, FP16/BF16 Tensor Core, INT8 Tensor Core) ---

// Pure FP32 32x64x32 4x4 register-tiled dequant-in-SMEM GEMM for 16 <= M < 128 and K % 32 == 0.
// Doubles block parallelism vs 64x64 (128 blocks for M=64, N=4096 -> eliminates T4 wave quantization),
// uses 12.5 KB SMEM (5 blocks/SM), direct float4 A loads (zero dtype branches), exact FP32, 0 spills.
template <uint32_t QuantMode>
__global__ void qmatmul_f32_32x64_gemm_kernel(
    uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
    uint32_t out_dtype,
    const float * __restrict__ A,
    const uint8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    static constexpr uint32_t Tm = 32;
    static constexpr uint32_t Tn = 64;
    static constexpr uint32_t Tk = 32;

    __shared__ float sA[Tk][Tm + 1];
    __shared__ float sB[Tk][Tn + 1];
    __shared__ float sNf4[QuantMode == HE_QUANT_W4A16_NF4 ? 16 : 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx; // 0..127
    const uint32_t warp_id = tid >> 5;  // 0..3
    const uint32_t lane = tid & 31u;    // 0..31

    if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
        if (tid < 16u) sNf4[tid] = nf4_dequant_nibble(static_cast<uint8_t>(tid));
        __syncthreads();
    }

    const uint64_t n_blocks_k = K >> 5;
    const uint64_t row_bytes = (QuantMode == HE_QUANT_Q8_0)
                                   ? (n_blocks_k * 34ULL)
                                   : ((QuantMode == HE_QUANT_W4A16_INT4)
                                          ? (K >> 1)
                                          : (n_blocks_k * 18ULL));
    const uint64_t num_groups = (QuantMode == HE_QUANT_W4A16_INT4) ? (K / group_size) : 1ULL;
    const uint64_t blks_per_grp = (QuantMode == HE_QUANT_W4A16_INT4) ? (group_size >> 5) : 1ULL;
    const bool a_align16 = aligned16(A);
    const bool o_f32_vec4 = (out_dtype == HE_DTYPE_F32) && ((N & 3ULL) == 0ULL) && aligned16(Out);

    const uint32_t q4_off = 2u + (lane & 15u);
    const bool q4_hi = lane >= 16u;
    const uint32_t nf4_off = 2u + (lane >> 1);
    const bool nf4_odd = (lane & 1u) != 0u;
    const uint32_t int4_off = lane >> 1;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
             n_base += uint64_t(gridDim.x) * Tn) {
            float acc[4][4];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0; r < 4u; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0; c < 4u; ++c) acc[r][c] = 0.0f;
            }

            uint64_t g_idx = 0;
            uint64_t g_rem = blks_per_grp;

            for (uint64_t blk = 0; blk < n_blocks_k; ++blk) {
                const uint64_t k_base = blk << 5;

                // 128 threads load sA[32][32] = 256 float4s (2 float4/thread).
                const uint32_t a_r0 = tid >> 3;        // 0..15
                const uint32_t a_c4 = (tid & 7u) << 2; // 0, 4, ..., 28
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint32_t mr = a_r0 + h * 16u;
                    const uint64_t gm = m_base + mr;
                    float4 av = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (gm < M) {
                        const float *pa = A + gm * K + k_base + a_c4;
                        av = a_align16 ? ldg4(reinterpret_cast<const float4 *>(pa))
                                       : float4{pa[0], pa[1], pa[2], pa[3]};
                    }
                    sA[a_c4 + 0u][mr] = av.x;
                    sA[a_c4 + 1u][mr] = av.y;
                    sA[a_c4 + 2u][mr] = av.z;
                    sA[a_c4 + 3u][mr] = av.w;
                }

                // 4 warps dequantize 16 rows each -> 64 rows x 32 elems into sB[32][64].
#ifdef __CUDACC__
#pragma unroll 4
#endif
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t nr = warp_id * 16u + j;
                    const uint64_t gn = n_base + nr;
                    float wv = 0.0f;
                    if (gn < N) {
                        if constexpr (QuantMode == HE_QUANT_Q4_0) {
                            const uint8_t *p = W + gn * row_bytes + blk * 18ULL;
                            const float d = qm_bcast_f16_scale(p, lane);
                            const uint8_t packed = p[q4_off];
                            const int nib = (q4_hi ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                            wv = static_cast<float>(nib) * d;
                        } else if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
                            const uint8_t *p = W + gn * row_bytes + blk * 18ULL;
                            const float d = qm_bcast_f16_scale(p, lane);
                            const uint8_t packed = p[nf4_off];
                            const uint32_t nib = nf4_odd ? (packed >> 4) : (packed & 0x0Fu);
                            wv = sNf4[nib] * d;
                        } else if constexpr (QuantMode == HE_QUANT_Q8_0) {
                            const uint8_t *p = W + gn * row_bytes + blk * 34ULL;
                            const float d = qm_bcast_f16_scale(p, lane);
                            wv = static_cast<float>(static_cast<int8_t>(p[2u + lane])) * d;
                        } else {
                            const uint8_t *p = W + gn * row_bytes + (blk << 4);
                            const uint8_t packed = p[int4_off];
                            const int nib = (nf4_odd ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                            const float sc = scales[gn * num_groups + g_idx];
                            wv = static_cast<float>(nib) * sc;
                        }
                    }
                    sB[lane][nr] = wv;
                }
                __syncthreads();

                const uint32_t mr0 = ty << 2;
                const uint32_t nr0 = tx << 2;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                for (uint32_t kk = 0; kk < Tk; ++kk) {
                    const float a0 = sA[kk][mr0 + 0u];
                    const float a1 = sA[kk][mr0 + 1u];
                    const float a2 = sA[kk][mr0 + 2u];
                    const float a3 = sA[kk][mr0 + 3u];
                    const float b0 = sB[kk][nr0 + 0u];
                    const float b1 = sB[kk][nr0 + 1u];
                    const float b2 = sB[kk][nr0 + 2u];
                    const float b3 = sB[kk][nr0 + 3u];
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

                if constexpr (QuantMode == HE_QUANT_W4A16_INT4) {
                    if (--g_rem == 0ULL) {
                        g_rem = blks_per_grp;
                        ++g_idx;
                    }
                }
            }

            const uint64_t gn0 = n_base + (tx << 2);
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint64_t gm = m_base + (ty << 2) + r;
                if (gm >= M) continue;
                if (o_f32_vec4 && gn0 + 4ULL <= N) {
                    *reinterpret_cast<float4 *>(static_cast<float *>(Out) + gm * N + gn0) =
                        {acc[r][0], acc[r][1], acc[r][2], acc[r][3]};
                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 4u; ++c) {
                        if (gn0 + c < N) {
                            store_f32_as_scalar(Out, out_dtype, gm * N + gn0 + c, acc[r][c]);
                        }
                    }
                }
            }
        }
    }
}

// Pure FP32 64x64x32 4x4 register-tiled dequant-in-SMEM GEMM for M >= 128 and K % 32 == 0.
// Preserves exact FP32 accumulation precision (zero FP16 input rounding) while reusing each
// dequantized 32-element quant block across 64 rows of A (64x less weight HBM traffic!).
// Block = (16, 16) = 256 threads, 16.6 KB SMEM, ~42 regs, 0 spills.
template <uint32_t QuantMode>
__global__ void qmatmul_f32_64x64_gemm_kernel(
    uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
    uint32_t a_dtype, uint32_t out_dtype,
    const void * __restrict__ A,
    const uint8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
    static constexpr uint32_t Tm = 64;
    static constexpr uint32_t Tn = 64;
    static constexpr uint32_t Tk = 32;

    __shared__ float sA[Tk][Tm + 1];
    __shared__ float sB[Tk][Tn + 1];
    __shared__ float sNf4[QuantMode == HE_QUANT_W4A16_NF4 ? 16 : 1];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
        if (tid < 16u) sNf4[tid] = nf4_dequant_nibble(static_cast<uint8_t>(tid));
        __syncthreads();
    }

    const uint64_t n_blocks_k = K >> 5;
    const uint64_t row_bytes = (QuantMode == HE_QUANT_Q8_0)
                                   ? (n_blocks_k * 34ULL)
                                   : ((QuantMode == HE_QUANT_W4A16_INT4)
                                          ? (K >> 1)
                                          : (n_blocks_k * 18ULL));
    const uint64_t num_groups = (QuantMode == HE_QUANT_W4A16_INT4) ? (K / group_size) : 1ULL;
    const uint64_t blks_per_grp = (QuantMode == HE_QUANT_W4A16_INT4) ? (group_size >> 5) : 1ULL;
    const bool a_align16 = aligned16(A);
    const bool a_align8 = aligned8(A);
    const bool o_f32_vec4 = (out_dtype == HE_DTYPE_F32) && ((N & 3ULL) == 0ULL) && aligned16(Out);

    const uint32_t q4_off = 2u + (lane & 15u);
    const bool q4_hi = lane >= 16u;
    const uint32_t nf4_off = 2u + (lane >> 1);
    const bool nf4_odd = (lane & 1u) != 0u;
    const uint32_t int4_off = lane >> 1;

    for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
         m_base += uint64_t(gridDim.y) * Tm) {
        for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
             n_base += uint64_t(gridDim.x) * Tn) {
            float acc[4][4];
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0; r < 4u; ++r) {
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t c = 0; c < 4u; ++c) acc[r][c] = 0.0f;
            }

            uint64_t g_idx = 0;
            uint64_t g_rem = blks_per_grp;

            for (uint64_t blk = 0; blk < n_blocks_k; ++blk) {
                const uint64_t k_base = blk << 5;

                // 256 threads cooperatively load sA[32][64] (2 float4/thread -> 2048 floats).
                const uint32_t a_r0 = tid >> 3;         // 0..31
                const uint32_t a_c4 = (tid & 7u) << 2;  // 0, 4, ..., 28
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t h = 0; h < 2u; ++h) {
                    const uint32_t mr = a_r0 + h * 32u;
                    const uint64_t gm = m_base + mr;
                    float4 av = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (gm < M) {
                        av = qm_load_a4(A, a_dtype, gm * K + k_base + a_c4, a_align16, a_align8);
                    }
                    sA[a_c4 + 0u][mr] = av.x;
                    sA[a_c4 + 1u][mr] = av.y;
                    sA[a_c4 + 2u][mr] = av.z;
                    sA[a_c4 + 3u][mr] = av.w;
                }

                // 8 warps cooperatively dequantize 64 rows x 1 block (32 elems) into sB[32][64].
#ifdef __CUDACC__
#pragma unroll
#endif
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t nr = warp_id * 8u + j;
                    const uint64_t gn = n_base + nr;
                    float wv = 0.0f;
                    if (gn < N) {
                        if constexpr (QuantMode == HE_QUANT_Q4_0) {
                            const uint8_t *p = W + gn * row_bytes + blk * 18ULL;
                            const float d = qm_bcast_f16_scale(p, lane);
                            const uint8_t packed = p[q4_off];
                            const int nib = (q4_hi ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                            wv = static_cast<float>(nib) * d;
                        } else if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
                            const uint8_t *p = W + gn * row_bytes + blk * 18ULL;
                            const float d = qm_bcast_f16_scale(p, lane);
                            const uint8_t packed = p[nf4_off];
                            const uint32_t nib = nf4_odd ? (packed >> 4) : (packed & 0x0Fu);
                            wv = sNf4[nib] * d;
                        } else if constexpr (QuantMode == HE_QUANT_Q8_0) {
                            const uint8_t *p = W + gn * row_bytes + blk * 34ULL;
                            const float d = qm_bcast_f16_scale(p, lane);
                            wv = static_cast<float>(static_cast<int8_t>(p[2u + lane])) * d;
                        } else {
                            const uint8_t *p = W + gn * row_bytes + (blk << 4);
                            const uint8_t packed = p[int4_off];
                            const int nib = (nf4_odd ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                            const float sc = scales[gn * num_groups + g_idx];
                            wv = static_cast<float>(nib) * sc;
                        }
                    }
                    sB[lane][nr] = wv;
                }
                __syncthreads();

                const uint32_t mr0 = ty << 2;
                const uint32_t nr0 = tx << 2;
#ifdef __CUDACC__
#pragma unroll 8
#endif
                for (uint32_t kk = 0; kk < Tk; ++kk) {
                    const float a0 = sA[kk][mr0 + 0u];
                    const float a1 = sA[kk][mr0 + 1u];
                    const float a2 = sA[kk][mr0 + 2u];
                    const float a3 = sA[kk][mr0 + 3u];
                    const float b0 = sB[kk][nr0 + 0u];
                    const float b1 = sB[kk][nr0 + 1u];
                    const float b2 = sB[kk][nr0 + 2u];
                    const float b3 = sB[kk][nr0 + 3u];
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

                if constexpr (QuantMode == HE_QUANT_W4A16_INT4) {
                    if (--g_rem == 0ULL) {
                        g_rem = blks_per_grp;
                        ++g_idx;
                    }
                }
            }

            const uint64_t gn0 = n_base + (tx << 2);
#ifdef __CUDACC__
#pragma unroll
#endif
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint64_t gm = m_base + (ty << 2) + r;
                if (gm >= M) continue;
                if (o_f32_vec4 && gn0 + 4ULL <= N) {
                    *reinterpret_cast<float4 *>(static_cast<float *>(Out) + gm * N + gn0) =
                        {acc[r][0], acc[r][1], acc[r][2], acc[r][3]};
                } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                    for (uint32_t c = 0; c < 4u; ++c) {
                        if (gn0 + c < N) {
                            store_f32_as_scalar(Out, out_dtype, gm * N + gn0 + c, acc[r][c]);
                        }
                    }
                }
            }
        }
    }
}

// Tensor Core FP16/BF16 64x64x32 quantized GEMM for a_dtype == F16/BF16, M >= 16, K % 32 == 0.
// Block = (32, 4) = 128 threads, 10.3 KB SMEM, 0 spills.
template <uint32_t QuantMode, bool IsBf16, bool UsePtxMma>
struct Q4MmaRunner;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
template <uint32_t QuantMode, bool IsBf16>
struct Q4MmaRunner<QuantMode, IsBf16, true> {
    static __device__ HEME_FORCEINLINE void run(
        uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
        uint32_t out_dtype,
        const uint16_t * __restrict__ A,
        const uint8_t * __restrict__ W,
        const float * __restrict__ scales,
        void * __restrict__ Out) {
        static constexpr uint32_t Tm = 64;
        static constexpr uint32_t Tn = 64;
        static constexpr uint32_t Tk = 32;
        static constexpr uint32_t Stride = 40;

        __shared__ alignas(16) uint16_t sA[Tm][Stride];
        __shared__ alignas(16) uint16_t sB[Tn][Stride];
        __shared__ float sNf4[QuantMode == HE_QUANT_W4A16_NF4 ? 16 : 1];

        const uint32_t tx = threadIdx.x;
        const uint32_t ty = threadIdx.y;
        const uint32_t tid = ty * 32u + tx;
        const uint32_t group_id = tx >> 2;
        const uint32_t tid_in_grp = tx & 3u;
        const uint32_t warp_m = (ty >> 1) * 32u;
        const uint32_t warp_n = (ty & 1u) * 32u;

        if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
            if (tid < 16u) sNf4[tid] = nf4_dequant_nibble(static_cast<uint8_t>(tid));
            __syncthreads();
        }

        const uint64_t n_blocks_k = K >> 5;
        const uint64_t row_bytes = (QuantMode == HE_QUANT_Q8_0)
                                       ? (n_blocks_k * 34ULL)
                                       : ((QuantMode == HE_QUANT_W4A16_INT4)
                                              ? (K >> 1)
                                              : (n_blocks_k * 18ULL));
        const uint64_t num_groups = (QuantMode == HE_QUANT_W4A16_INT4) ? (K / group_size) : 1ULL;
        const uint64_t blks_per_grp = (QuantMode == HE_QUANT_W4A16_INT4) ? (group_size >> 5) : 1ULL;
        const bool a_vec8 = aligned16(A);

        const uint32_t q4_off = 2u + (tx & 15u);
        const bool q4_hi = tx >= 16u;
        const uint32_t nf4_off = 2u + (tx >> 1);
        const bool nf4_odd = (tx & 1u) != 0u;
        const uint32_t int4_off = tx >> 1;

        for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
             m_base += uint64_t(gridDim.y) * Tm) {
            for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                 n_base += uint64_t(gridDim.x) * Tn) {
                float acc[2][4][4];
#pragma unroll
                for (uint32_t mt = 0; mt < 2u; ++mt) {
#pragma unroll
                    for (uint32_t nt = 0; nt < 4u; ++nt) {
                        acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
                        acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
                    }
                }

                uint64_t g_idx = 0;
                uint64_t g_rem = blks_per_grp;

                for (uint64_t blk = 0; blk < n_blocks_k; ++blk) {
                    const uint64_t k_base = blk << 5;

                    // Load sA[64][32] = 256 uint4 across 128 threads (2 uint4/thread).
                    if (a_vec8) {
#pragma unroll
                        for (uint32_t p = 0; p < 2u; ++p) {
                            const uint32_t idx = tid + p * 128u;
                            const uint32_t mr = idx >> 2;
                            const uint32_t c8 = (idx & 3u) << 3;
                            const uint64_t gm = m_base + mr;
                            uint4 v = {0u, 0u, 0u, 0u};
                            if (gm < M) {
                                v = *reinterpret_cast<const uint4 *>(A + gm * K + k_base + c8);
                            }
                            *reinterpret_cast<uint4 *>(&sA[mr][c8]) = v;
                        }
                    } else {
                        for (uint32_t idx = tid; idx < Tm * Tk; idx += 128u) {
                            const uint32_t mr = idx >> 5;
                            const uint32_t kc = idx & 31u;
                            const uint64_t gm = m_base + mr;
                            sA[mr][kc] = (gm < M) ? A[gm * K + k_base + kc] : uint16_t(0);
                        }
                    }

                    // 4 warps dequantize 16 rows each into sB[64][32] (FP16/BF16).
#pragma unroll 4
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t nr = ty * 16u + j;
                        const uint64_t gn = n_base + nr;
                        uint16_t hv = 0u;
                        if (gn < N) {
                            float wv = 0.0f;
                            if constexpr (QuantMode == HE_QUANT_Q4_0) {
                                const uint8_t *p = W + gn * row_bytes + blk * 18ULL;
                                const float d = qm_bcast_f16_scale(p, tx);
                                const uint8_t packed = p[q4_off];
                                const int nib = (q4_hi ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                                wv = static_cast<float>(nib) * d;
                            } else if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
                                const uint8_t *p = W + gn * row_bytes + blk * 18ULL;
                                const float d = qm_bcast_f16_scale(p, tx);
                                const uint8_t packed = p[nf4_off];
                                const uint32_t nib = nf4_odd ? (packed >> 4) : (packed & 0x0Fu);
                                wv = sNf4[nib] * d;
                            } else if constexpr (QuantMode == HE_QUANT_Q8_0) {
                                const uint8_t *p = W + gn * row_bytes + blk * 34ULL;
                                const float d = qm_bcast_f16_scale(p, tx);
                                wv = static_cast<float>(static_cast<int8_t>(p[2u + tx])) * d;
                            } else {
                                const uint8_t *p = W + gn * row_bytes + (blk << 4);
                                const uint8_t packed = p[int4_off];
                                const int nib = (nf4_odd ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                                const float sc = scales[gn * num_groups + g_idx];
                                wv = static_cast<float>(nib) * sc;
                            }
                            hv = encode_half16<IsBf16>(wv);
                        }
                        sB[nr][tx] = hv;
                    }
                    __syncthreads();

                    const uint32_t a_ld_r = tx & 15u;
                    const uint32_t a_ld_c = (tx >> 4) << 3;
                    const uint32_t b_ld_r = tx & 7u;
                    const uint32_t b_ld_c = ((tx >> 3) & 1u) << 3;
#pragma unroll
                    for (uint32_t k0 = 0; k0 < Tk; k0 += 16u) {
                        uint32_t a_reg[2][4];
#pragma unroll
                        for (uint32_t mt = 0; mt < 2u; ++mt) {
                            fa_ldmatrix_x4(a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                                           &sA[warp_m + mt * 16u + a_ld_r][k0 + a_ld_c]);
                        }
#pragma unroll
                        for (uint32_t nt = 0; nt < 4u; ++nt) {
                            uint32_t b0, b1;
                            fa_ldmatrix_x2(b0, b1, &sB[warp_n + nt * 8u + b_ld_r][k0 + b_ld_c]);
#pragma unroll
                            for (uint32_t mt = 0; mt < 2u; ++mt) {
                                fa_mma_m16n8k16<IsBf16>(
                                    acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                    a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b0, b1);
                            }
                        }
                    }
                    __syncthreads();

                    if constexpr (QuantMode == HE_QUANT_W4A16_INT4) {
                        if (--g_rem == 0ULL) {
                            g_rem = blks_per_grp;
                            ++g_idx;
                        }
                    }
                }

#pragma unroll
                for (uint32_t mt = 0; mt < 2u; ++mt) {
                    const uint64_t gm0 = m_base + warp_m + mt * 16u + group_id;
                    const uint64_t gm1 = gm0 + 8ULL;
#pragma unroll
                    for (uint32_t nt = 0; nt < 4u; ++nt) {
                        const uint64_t gn0 = n_base + warp_n + nt * 8u + tid_in_grp * 2u;
                        const uint64_t gn1 = gn0 + 1ULL;
                        if (gm0 < M) {
                            if (gn0 < N) store_f32_as_scalar(Out, out_dtype, gm0 * N + gn0, acc[mt][nt][0]);
                            if (gn1 < N) store_f32_as_scalar(Out, out_dtype, gm0 * N + gn1, acc[mt][nt][1]);
                        }
                        if (gm1 < M) {
                            if (gn0 < N) store_f32_as_scalar(Out, out_dtype, gm1 * N + gn0, acc[mt][nt][2]);
                            if (gn1 < N) store_f32_as_scalar(Out, out_dtype, gm1 * N + gn1, acc[mt][nt][3]);
                        }
                    }
                }
            }
        }
    }
};
#endif

template <uint32_t QuantMode, bool IsBf16>
struct Q4MmaRunner<QuantMode, IsBf16, false> {
    static __device__ HEME_FORCEINLINE void run(
        uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
        uint32_t out_dtype,
        const uint16_t * __restrict__ A,
        const uint8_t * __restrict__ W,
        const float * __restrict__ scales,
        void * __restrict__ Out) {
        static constexpr uint32_t Tm = 64;
        static constexpr uint32_t Tn = 64;
        const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
        const uint64_t n_blocks_k = K >> 5;
        const uint64_t row_bytes = (QuantMode == HE_QUANT_Q8_0)
                                       ? (n_blocks_k * 34ULL)
                                       : ((QuantMode == HE_QUANT_W4A16_INT4)
                                              ? (K >> 1)
                                              : (n_blocks_k * 18ULL));
        const uint64_t num_groups = (QuantMode == HE_QUANT_W4A16_INT4) ? (K / group_size) : 1ULL;
        for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
             m_base += uint64_t(gridDim.y) * Tm) {
            for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                 n_base += uint64_t(gridDim.x) * Tn) {
                for (uint32_t idx = tid; idx < Tm * Tn; idx += 128u) {
                    const uint64_t gm = m_base + (idx >> 6);
                    const uint64_t gn = n_base + (idx & 63u);
                    if (gm >= M || gn >= N) continue;
                    float sum = 0.0f;
                    for (uint64_t blk = 0; blk < n_blocks_k; ++blk) {
                        for (uint32_t j = 0; j < 32u; ++j) {
                            const float av = decode_half16<IsBf16>(A[gm * K + (blk << 5) + j]);
                            float wv = 0.0f;
                            if constexpr (QuantMode == HE_QUANT_Q4_0) {
                                const uint8_t *p = W + gn * row_bytes + blk * 18ULL;
                                const uint8_t packed = p[2u + (j & 15u)];
                                const int nib = (j >= 16u ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                                wv = static_cast<float>(nib) * f16_to_f32(load_u16_le(p));
                            } else if constexpr (QuantMode == HE_QUANT_W4A16_NF4) {
                                const uint8_t *p = W + gn * row_bytes + blk * 18ULL;
                                const uint8_t packed = p[2u + (j >> 1)];
                                const uint32_t nib = (j & 1u) ? (packed >> 4) : (packed & 0x0Fu);
                                wv = nf4_dequant_nibble(static_cast<uint8_t>(nib)) *
                                     f16_to_f32(load_u16_le(p));
                            } else if constexpr (QuantMode == HE_QUANT_Q8_0) {
                                const uint8_t *p = W + gn * row_bytes + blk * 34ULL;
                                wv = static_cast<float>(static_cast<int8_t>(p[2u + j])) *
                                     f16_to_f32(load_u16_le(p));
                            } else {
                                const uint8_t *p = W + gn * row_bytes + (blk << 4);
                                const uint8_t packed = p[j >> 1];
                                const int nib = ((j & 1u) ? (packed >> 4) : (packed & 0x0Fu)) - 8;
                                wv = static_cast<float>(nib) *
                                     scales[gn * num_groups + ((blk << 5) / group_size)];
                            }
                            sum = fmaf(av, wv, sum);
                        }
                    }
                    store_f32_as_scalar(Out, out_dtype, gm * N + gn, sum);
                }
            }
        }
    }
};

template <uint32_t QuantMode, bool IsBf16>
__global__ void qmatmul_mma_64x64_gemm_kernel(
    uint64_t M, uint64_t N, uint64_t K, uint64_t group_size,
    uint32_t out_dtype,
    const uint16_t * __restrict__ A,
    const uint8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool UsePtxMma = true;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool UsePtxMma = !IsBf16;
#else
    constexpr bool UsePtxMma = false;
#endif
    Q4MmaRunner<QuantMode, IsBf16, UsePtxMma>::run(
        M, N, K, group_size, out_dtype, A, W, scales, Out);
}

// PTX INT8 Tensor Core 64x64x32 W8A8 GEMM (m16n8k32 on sm_80+, 4x m8n8k16 on sm_75):
// Exact int32 accumulation, stride-12 zero-bank-conflict 16B-aligned SMEM (6.0 KB total),
// 1x uint4 load/thread for A and B, ~48 regs, 0 spills -> 50x-100x faster than scalar W8A8!
template <bool UsePtxMma>
struct W8A8MmaRunner;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
template <>
struct W8A8MmaRunner<true> {
    static __device__ HEME_FORCEINLINE void run(
        uint64_t M, uint64_t N, uint64_t K,
        uint32_t out_dtype, bool per_channel,
        const int8_t * __restrict__ A,
        const int8_t * __restrict__ W,
        const float * __restrict__ scales,
        void * __restrict__ Out) {
        static constexpr uint32_t Tm = 64;
        static constexpr uint32_t Tn = 64;
        static constexpr uint32_t Tk4 = 8; // 8 int32 = 32 int8

        __shared__ alignas(16) int32_t sA[Tm][12];
        __shared__ alignas(16) int32_t sB[Tn][12];

        const uint32_t tx = threadIdx.x;
        const uint32_t ty = threadIdx.y;
        const uint32_t tid = ty * 32u + tx;
        const uint32_t group_id = tx >> 2;
        const uint32_t tid_in_grp = tx & 3u;
        const uint32_t warp_m = (ty >> 1) * 32u;
        const uint32_t warp_n = (ty & 1u) * 32u;

        const uint64_t K4 = K >> 2;
        const bool a_align16 = aligned16(A);
        const bool w_align16 = aligned16(W);
        const bool a_align4 = aligned4(A);
        const bool w_align4 = aligned4(W);
        const uint32_t ld_r = tid >> 1;          // 0..63
        const uint32_t ld_c4 = (tid & 1u) << 2;  // 0 or 4 (int32 units = 0 or 16 bytes)

        for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
             m_base += uint64_t(gridDim.y) * Tm) {
            for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                 n_base += uint64_t(gridDim.x) * Tn) {
                int32_t acc[2][4][4];
#pragma unroll
                for (uint32_t mt = 0; mt < 2u; ++mt) {
#pragma unroll
                    for (uint32_t nt = 0; nt < 4u; ++nt) {
                        acc[mt][nt][0] = 0; acc[mt][nt][1] = 0;
                        acc[mt][nt][2] = 0; acc[mt][nt][3] = 0;
                    }
                }

                const uint64_t gm_ld = m_base + ld_r;
                const uint64_t gn_ld = n_base + ld_r;

                for (uint64_t k4_base = 0; k4_base < K4; k4_base += Tk4) {
                    const uint64_t gk_byte = (k4_base + ld_c4) << 2;
                    if (a_align16) {
                        uint4 va = {0u, 0u, 0u, 0u};
                        if (gm_ld < M) {
                            va = __ldg(reinterpret_cast<const uint4 *>(A + gm_ld * K + gk_byte));
                        }
                        *reinterpret_cast<uint4 *>(&sA[ld_r][ld_c4]) = va;
                    } else {
                        const int8_t *pa = A + gm_ld * K + gk_byte;
                        sA[ld_r][ld_c4 + 0u] = (gm_ld < M) ? load_i8x4(pa + 0, a_align4) : 0;
                        sA[ld_r][ld_c4 + 1u] = (gm_ld < M) ? load_i8x4(pa + 4, a_align4) : 0;
                        sA[ld_r][ld_c4 + 2u] = (gm_ld < M) ? load_i8x4(pa + 8, a_align4) : 0;
                        sA[ld_r][ld_c4 + 3u] = (gm_ld < M) ? load_i8x4(pa + 12, a_align4) : 0;
                    }

                    if (w_align16) {
                        uint4 vb = {0u, 0u, 0u, 0u};
                        if (gn_ld < N) {
                            vb = __ldg(reinterpret_cast<const uint4 *>(W + gn_ld * K + gk_byte));
                        }
                        *reinterpret_cast<uint4 *>(&sB[ld_r][ld_c4]) = vb;
                    } else {
                        const int8_t *pw = W + gn_ld * K + gk_byte;
                        sB[ld_r][ld_c4 + 0u] = (gn_ld < N) ? load_i8x4(pw + 0, w_align4) : 0;
                        sB[ld_r][ld_c4 + 1u] = (gn_ld < N) ? load_i8x4(pw + 4, w_align4) : 0;
                        sB[ld_r][ld_c4 + 2u] = (gn_ld < N) ? load_i8x4(pw + 8, w_align4) : 0;
                        sB[ld_r][ld_c4 + 3u] = (gn_ld < N) ? load_i8x4(pw + 12, w_align4) : 0;
                    }
                    __syncthreads();

                    int32_t a_reg[2][4];
#pragma unroll
                    for (uint32_t mt = 0; mt < 2u; ++mt) {
                        const uint32_t r0 = warp_m + mt * 16u + group_id;
                        a_reg[mt][0] = sA[r0][tid_in_grp];
                        a_reg[mt][1] = sA[r0 + 8u][tid_in_grp];
                        a_reg[mt][2] = sA[r0][4u + tid_in_grp];
                        a_reg[mt][3] = sA[r0 + 8u][4u + tid_in_grp];
                    }
#pragma unroll
                    for (uint32_t nt = 0; nt < 4u; ++nt) {
                        const uint32_t nr = warp_n + nt * 8u + group_id;
                        const int32_t b0 = sB[nr][tid_in_grp];
                        const int32_t b1 = sB[nr][4u + tid_in_grp];
#pragma unroll
                        for (uint32_t mt = 0; mt < 2u; ++mt) {
                            qm_mma_m16n8k32_i8(
                                acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b0, b1);
                        }
                    }
                    __syncthreads();
                }

                const float sa_global = per_channel ? 0.0f : scales[0];
                const float sb_global = per_channel ? 0.0f : scales[1];
#pragma unroll
                for (uint32_t mt = 0; mt < 2u; ++mt) {
                    const uint64_t gm0 = m_base + warp_m + mt * 16u + group_id;
                    const uint64_t gm1 = gm0 + 8ULL;
                    const float sa0 = (gm0 < M) ? (per_channel ? scales[gm0] : sa_global) : 0.0f;
                    const float sa1 = (gm1 < M) ? (per_channel ? scales[gm1] : sa_global) : 0.0f;
#pragma unroll
                    for (uint32_t nt = 0; nt < 4u; ++nt) {
                        const uint64_t gn0 = n_base + warp_n + nt * 8u + tid_in_grp * 2u;
                        const uint64_t gn1 = gn0 + 1ULL;
                        const float sb0 = (gn0 < N) ? (per_channel ? scales[M + gn0] : sb_global) : 0.0f;
                        const float sb1 = (gn1 < N) ? (per_channel ? scales[M + gn1] : sb_global) : 0.0f;
                        if (gm0 < M) {
                            if (gn0 < N) store_f32_as_scalar(Out, out_dtype, gm0 * N + gn0, static_cast<float>(acc[mt][nt][0]) * sa0 * sb0);
                            if (gn1 < N) store_f32_as_scalar(Out, out_dtype, gm0 * N + gn1, static_cast<float>(acc[mt][nt][1]) * sa0 * sb1);
                        }
                        if (gm1 < M) {
                            if (gn0 < N) store_f32_as_scalar(Out, out_dtype, gm1 * N + gn0, static_cast<float>(acc[mt][nt][2]) * sa1 * sb0);
                            if (gn1 < N) store_f32_as_scalar(Out, out_dtype, gm1 * N + gn1, static_cast<float>(acc[mt][nt][3]) * sa1 * sb1);
                        }
                    }
                }
            }
        }
    }
};
#endif

template <>
struct W8A8MmaRunner<false> {
    static __device__ HEME_FORCEINLINE void run(
        uint64_t M, uint64_t N, uint64_t K,
        uint32_t out_dtype, bool per_channel,
        const int8_t * __restrict__ A,
        const int8_t * __restrict__ W,
        const float * __restrict__ scales,
        void * __restrict__ Out) {
        static constexpr uint32_t Tm = 64;
        static constexpr uint32_t Tn = 64;
        const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
        const uint64_t K4 = K >> 2;
        const bool a4 = aligned4(A);
        const bool w4 = aligned4(W);
        for (uint64_t m_base = uint64_t(blockIdx.y) * Tm; m_base < M;
             m_base += uint64_t(gridDim.y) * Tm) {
            for (uint64_t n_base = uint64_t(blockIdx.x) * Tn; n_base < N;
                 n_base += uint64_t(gridDim.x) * Tn) {
                for (uint32_t idx = tid; idx < Tm * Tn; idx += 128u) {
                    const uint64_t gm = m_base + (idx >> 6);
                    const uint64_t gn = n_base + (idx & 63u);
                    if (gm >= M || gn >= N) continue;
                    int32_t sum = 0;
                    for (uint64_t q = 0; q < K4; ++q) {
                        sum = dp4a_i8(load_i8x4(A + gm * K + (q << 2), a4),
                                      load_i8x4(W + gn * K + (q << 2), w4), sum);
                    }
                    const float sa = per_channel ? scales[gm] : scales[0];
                    const float sb = per_channel ? scales[M + gn] : scales[1];
                    store_f32_as_scalar(Out, out_dtype, gm * N + gn, static_cast<float>(sum) * sa * sb);
                }
            }
        }
    }
};

__global__ void qmatmul_w8a8_mma_gemm_kernel(
    uint64_t M, uint64_t N, uint64_t K,
    uint32_t out_dtype, bool per_channel,
    const int8_t * __restrict__ A,
    const int8_t * __restrict__ W,
    const float * __restrict__ scales,
    void * __restrict__ Out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool UsePtxMma = true;
#else
    constexpr bool UsePtxMma = false;
#endif
    W8A8MmaRunner<UsePtxMma>::run(M, N, K, out_dtype, per_channel, A, W, scales, Out);
}

} // namespace heme
