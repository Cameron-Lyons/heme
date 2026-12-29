// CUDA error translation, 2D grid calculators, and typed kernel launch wrappers.
#pragma once

#include "kernels.cuh"

namespace heme {

inline int status(cudaError_t code) {
    if (code == cudaErrorMemoryAllocation) return HE_ALLOC;
    if (code == cudaErrorNoDevice || code == cudaErrorInsufficientDriver ||
        code == cudaErrorInvalidDevice || code == cudaErrorSystemDriverMismatch)
        return HE_DEVICE;
    return static_cast<int>(code);
}

inline unsigned tile_tx(uint64_t width) {
    if (width <= 8) return 8;
    if (width <= 16) return 16;
    if (width <= 32) return 32;
    if (width <= 64) return 64;
    if (width <= 128) return 128;
    return 256;
}

inline void make_grid2d(uint64_t rows, uint64_t quads, dim3 &grid, dim3 &block,
                        unsigned rows_per_thread = 1) {
    const unsigned tx = tile_tx(quads);
    const unsigned ty = block_size / tx;
    block = dim3(tx, ty);
    const uint64_t rdiv = uint64_t(ty) * rows_per_thread;
    grid = dim3(grid_size((quads + tx - 1) / tx), grid_size((rows + rdiv - 1) / rdiv));
}

inline void launch_log_softmax_reg(cudaStream_t stream, const HemeSpec &s, uint64_t rows,
                                   unsigned threads, const float *x, float *log_out,
                                   float *exp_out) {
    if (s.cols <= 4ULL * threads) {
        log_softmax_reg_kernel<4><<<grid_size(rows), threads, 0, stream>>>(s, x, log_out, exp_out);
    } else {
        log_softmax_reg_kernel<8><<<grid_size(rows), threads, 0, stream>>>(s, x, log_out, exp_out);
    }
}

inline bool can_softmax_vec4(uint64_t cols, const float *x, const float *mask,
                             const float *os, const float *om,
                             const float *ol, const float *oe) {
    return (cols & 3) == 0 && cols >= 4 && cols <= 2048 && aligned16(x) &&
           (!mask || aligned16(mask)) && (!os || aligned16(os)) && (!om || aligned16(om)) &&
           (!ol || aligned16(ol)) && (!oe || aligned16(oe));
}

inline void launch_softmax_vec4(cudaStream_t stream, uint64_t rows, uint64_t cols,
                                const float *x, const float *scale_ptr,
                                const float *mask, uint64_t mask_rows,
                                float *scaled_out, float *masked_out,
                                float *log_out, float *exp_out) {
    const uint64_t quads = cols >> 2;
    if (cols <= 64) {
        const dim3 block(16, 8);
        const unsigned grid = grid_size((rows + 7) / 8);
        softmax_vec4_warp_kernel<1, 16><<<grid, block, 0, stream>>>(
            rows, quads, x, scale_ptr, mask, mask_rows, scaled_out, masked_out, log_out, exp_out);
    } else if (cols <= 128) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        softmax_vec4_warp_kernel<1, 32><<<grid, block, 0, stream>>>(
            rows, quads, x, scale_ptr, mask, mask_rows, scaled_out, masked_out, log_out, exp_out);
    } else if (cols <= 256) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        softmax_vec4_warp_kernel<2, 32><<<grid, block, 0, stream>>>(
            rows, quads, x, scale_ptr, mask, mask_rows, scaled_out, masked_out, log_out, exp_out);
    } else if (cols <= 512) {
        if (!scale_ptr && !mask) {
            softmax_vec4_block_kernel<1, false><<<grid_size(rows), 128, 0, stream>>>(
                rows, quads, x, nullptr, nullptr, 1, nullptr, nullptr, log_out, exp_out);
        } else {
            softmax_vec4_block_kernel<1, true><<<grid_size(rows), 128, 0, stream>>>(
                rows, quads, x, scale_ptr, mask, mask_rows, scaled_out, masked_out, log_out, exp_out);
        }
    } else if (cols <= 1024) {
        if (!scale_ptr && !mask) {
            softmax_vec4_block_kernel<2, false><<<grid_size(rows), 128, 0, stream>>>(
                rows, quads, x, nullptr, nullptr, 1, nullptr, nullptr, log_out, exp_out);
        } else {
            softmax_vec4_block_kernel<2, true><<<grid_size(rows), 128, 0, stream>>>(
                rows, quads, x, scale_ptr, mask, mask_rows, scaled_out, masked_out, log_out, exp_out);
        }
    } else {
        if (!scale_ptr && !mask) {
            softmax_vec4_block_kernel<2, false><<<grid_size(rows), 256, 0, stream>>>(
                rows, quads, x, nullptr, nullptr, 1, nullptr, nullptr, log_out, exp_out);
        } else {
            softmax_vec4_block_kernel<2, true><<<grid_size(rows), 256, 0, stream>>>(
                rows, quads, x, scale_ptr, mask, mask_rows, scaled_out, masked_out, log_out, exp_out);
        }
    }
}

inline void launch_softmax_bwd_vec4(cudaStream_t stream, uint64_t rows, uint64_t cols,
                                    const float *dp, const float *probs,
                                    const float *scale_ptr, float *out) {
    const uint64_t quads = cols >> 2;
    if (cols <= 64) {
        const dim3 block(16, 8);
        const unsigned grid = grid_size((rows + 7) / 8);
        softmax_bwd_vec4_warp_kernel<1, 16><<<grid, block, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    } else if (cols <= 128) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        softmax_bwd_vec4_warp_kernel<1, 32><<<grid, block, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    } else if (cols <= 256) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        softmax_bwd_vec4_warp_kernel<2, 32><<<grid, block, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    } else if (cols <= 512) {
        softmax_bwd_vec4_block_kernel<1><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    } else if (cols <= 1024) {
        softmax_bwd_vec4_block_kernel<2><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    } else {
        softmax_bwd_vec4_block_kernel<2><<<grid_size(rows), 256, 0, stream>>>(
            rows, quads, dp, probs, scale_ptr, out);
    }
}

inline void launch_layernorm_full_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols, const float *x, const float *eps,
    const float *gamma, const float *beta,
    float *mean_out, float *centered_out, float *sq_out,
    float *var_out, float *stab_out, float *dev_out,
    float *norm_out, float *scaled_out, float *out) {
    const uint64_t quads = cols >> 2;
    if (cols <= 128) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        layernorm_full_vec4_warp_kernel<1><<<grid, block, 0, stream>>>(
            rows, quads, x, eps, gamma, beta, mean_out, centered_out, sq_out,
            var_out, stab_out, dev_out, norm_out, scaled_out, out);
    } else if (cols <= 256) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        layernorm_full_vec4_warp_kernel<2><<<grid, block, 0, stream>>>(
            rows, quads, x, eps, gamma, beta, mean_out, centered_out, sq_out,
            var_out, stab_out, dev_out, norm_out, scaled_out, out);
    } else if (cols <= 512) {
        layernorm_full_vec4_block_kernel<1><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, x, eps, gamma, beta, mean_out, centered_out, sq_out,
            var_out, stab_out, dev_out, norm_out, scaled_out, out);
    } else if (cols <= 1024) {
        layernorm_full_vec4_block_kernel<2><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, x, eps, gamma, beta, mean_out, centered_out, sq_out,
            var_out, stab_out, dev_out, norm_out, scaled_out, out);
    } else {
        layernorm_full_vec4_block_kernel<2><<<grid_size(rows), 256, 0, stream>>>(
            rows, quads, x, eps, gamma, beta, mean_out, centered_out, sq_out,
            var_out, stab_out, dev_out, norm_out, scaled_out, out);
    }
}

inline void launch_layernorm_bwd_dx_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols, const float *dy,
    const float *norm, const float *dev, const float *gamma, float *dx,
    const float *scale1_ptr = nullptr, const float *scale2_ptr = nullptr) {
    const uint64_t quads = cols >> 2;
    if (cols <= 128) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        layernorm_bwd_dx_warp_kernel<1><<<grid, block, 0, stream>>>(
            rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
    } else if (cols <= 256) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        layernorm_bwd_dx_warp_kernel<2><<<grid, block, 0, stream>>>(
            rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
    } else if (cols <= 512) {
        layernorm_bwd_dx_block_kernel<1><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
    } else if (cols <= 1024) {
        layernorm_bwd_dx_block_kernel<2><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
    } else {
        layernorm_bwd_dx_block_kernel<2><<<grid_size(rows), 256, 0, stream>>>(
            rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
    }
}

inline void launch_layernorm_bwd_dgb_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t quads,
    const float *dy, const float *norm, float *dgamma, float *dbeta) {
    unsigned tx = quads >= 16 ? 4 : (quads >= 4 ? 4 : 1);
    while (tx < 32 && quads / tx > 32) tx <<= 1;
    unsigned ty = block_size / tx;
    while (ty > 1 && ty > rows) ty >>= 1;
    const dim3 block(tx, ty);
    const unsigned grid = grid_size((quads + tx - 1) / tx);
    layernorm_bwd_dgb_kernel<<<grid, block, 0, stream>>>(rows, quads, dy, norm, dgamma, dbeta);
}

inline void launch_rmsnorm_full_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols, const float *x, const float *eps,
    const float *scale,
    float *sq_out, float *mean_sq_out, float *stab_out,
    float *inv_rms_out, float *norm_out, float *out) {
    const uint64_t quads = cols >> 2;
    if (cols <= 128) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        rmsnorm_full_vec4_warp_kernel<1><<<grid, block, 0, stream>>>(
            rows, quads, x, eps, scale, sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
    } else if (cols <= 256) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        rmsnorm_full_vec4_warp_kernel<2><<<grid, block, 0, stream>>>(
            rows, quads, x, eps, scale, sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
    } else if (cols <= 512) {
        rmsnorm_full_vec4_block_kernel<1><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, x, eps, scale, sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
    } else if (cols <= 1024) {
        rmsnorm_full_vec4_block_kernel<2><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, x, eps, scale, sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
    } else {
        rmsnorm_full_vec4_block_kernel<2><<<grid_size(rows), 256, 0, stream>>>(
            rows, quads, x, eps, scale, sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
    }
}

inline void launch_rmsnorm_bwd_dx_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols, const float *dy,
    const float *norm, const float *inv_rms, const float *scale, float *dx,
    const float *coeff1_ptr = nullptr, const float *coeff2_ptr = nullptr) {
    const uint64_t quads = cols >> 2;
    if (cols <= 128) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        rmsnorm_bwd_dx_warp_kernel<1><<<grid, block, 0, stream>>>(
            rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
    } else if (cols <= 256) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        rmsnorm_bwd_dx_warp_kernel<2><<<grid, block, 0, stream>>>(
            rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
    } else if (cols <= 512) {
        rmsnorm_bwd_dx_block_kernel<1><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
    } else if (cols <= 1024) {
        rmsnorm_bwd_dx_block_kernel<2><<<grid_size(rows), 128, 0, stream>>>(
            rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
    } else {
        rmsnorm_bwd_dx_block_kernel<2><<<grid_size(rows), 256, 0, stream>>>(
            rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
    }
}

inline void launch_flash_attn_fwd(
    cudaStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool interleaved, const float *Q, const float *K, const float *V,
    const float *scale_ptr, const float *mask, uint32_t mask_rows,
    float *O, float *LSE = nullptr) {
    const dim3 block(32, 4);
    const uint32_t br = (Dh == 128) ? 8u : 16u;
    const dim3 grid(grid_size((Tq + br - 1u) / br), grid_size(Hq), grid_size(B));
    if (Dh == 32) {
        if (interleaved) {
            flash_attn_fwd_kernel<32, true><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE);
        } else {
            flash_attn_fwd_kernel<32, false><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE);
        }
    } else if (Dh == 64) {
        if (interleaved) {
            flash_attn_fwd_kernel<64, true><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE);
        } else {
            flash_attn_fwd_kernel<64, false><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE);
        }
    } else if (Dh == 128) {
        if (interleaved) {
            flash_attn_fwd_kernel<128, true><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE);
        } else {
            flash_attn_fwd_kernel<128, false><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE);
        }
    }
}

inline void launch_flash_attn_bwd(
    cudaStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool interleaved,
    const float *Q, const float *K, const float *V, const float *O, const float *dO,
    const float *scale_ptr, const float *mask, uint32_t mask_rows,
    const float *lse_in, float *lse_scratch, float *D_scratch,
    float *dQ, float *dK, float *dV) {
    const dim3 block(32, 4);
    const uint32_t br = (Dh == 128) ? 8u : 16u;
    const uint32_t bc = (Dh == 128) ? 8u : 16u;
    const dim3 grid_dq(grid_size((Tq + br - 1u) / br), grid_size(Hq), grid_size(B));
    const dim3 grid_dkv(grid_size((Tk + bc - 1u) / bc), grid_size(Hkv), grid_size(B));
    const float *lse_for_dkv = lse_in ? lse_in : lse_scratch;
    if (Dh == 32) {
        if (interleaved) {
            flash_attn_bwd_dq_kernel<32, true><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                lse_in, dQ, lse_scratch, D_scratch);
            flash_attn_bwd_dkv_kernel<32, true><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        } else {
            flash_attn_bwd_dq_kernel<32, false><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                lse_in, dQ, lse_scratch, D_scratch);
            flash_attn_bwd_dkv_kernel<32, false><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        }
    } else if (Dh == 64) {
        if (interleaved) {
            flash_attn_bwd_dq_kernel<64, true><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                lse_in, dQ, lse_scratch, D_scratch);
            flash_attn_bwd_dkv_kernel<64, true><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        } else {
            flash_attn_bwd_dq_kernel<64, false><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                lse_in, dQ, lse_scratch, D_scratch);
            flash_attn_bwd_dkv_kernel<64, false><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        }
    } else if (Dh == 128) {
        if (interleaved) {
            flash_attn_bwd_dq_kernel<128, true><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                lse_in, dQ, lse_scratch, D_scratch);
            flash_attn_bwd_dkv_kernel<128, true><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        } else {
            flash_attn_bwd_dq_kernel<128, false><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                lse_in, dQ, lse_scratch, D_scratch);
            flash_attn_bwd_dkv_kernel<128, false><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV);
        }
    }
}

inline void launch_implicit_gemm_conv2d(
    cudaStream_t stream,
    uint64_t B, uint64_t H, uint64_t W, uint64_t C_in,
    uint64_t out_h, uint64_t out_w, uint64_t C_out,
    uint64_t kh, uint64_t kw,
    uint64_t stride_h, uint64_t stride_w,
    uint64_t pad_h, uint64_t pad_w,
    uint64_t dil_h, uint64_t dil_w,
    const float *x, const float *weight, const float *bias, float *out) {
    const uint64_t M = B * out_h * out_w;
    const dim3 block(16, 16);
    const dim3 grid(grid_size((C_out + 31u) / 32u), grid_size((M + 31u) / 32u));
    implicit_gemm_conv2d_kernel<<<grid, block, 0, stream>>>(
        B, H, W, C_in, out_h, out_w, C_out, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
        x, weight, bias, out);
}

inline void launch_reduce_strided_vec4(cudaStream_t stream, uint64_t outer_count, uint64_t cols,
                                       uint64_t quads, bool is_mean, const float *x, float *out) {
    if (outer_count == 1 && cols <= 4096 && cols >= 32) {
        unsigned tx = quads >= 16 ? 4 : (quads >= 4 ? 4 : 1);
        while (tx < 32 && quads / tx > 32) tx <<= 1;
        unsigned ty = block_size / tx;
        while (ty > 1 && ty > cols) ty >>= 1;
        const dim3 block(tx, ty);
        const unsigned grid = grid_size((quads + tx - 1) / tx);
        reduce_strided_fast_vec4_kernel<<<grid, block, 0, stream>>>(cols, quads, is_mean, x, out);
        return;
    }
    unsigned tx = 1;
    while (tx < 32 && tx < quads) tx <<= 1;
    if (tx > 32) tx = 32;
    unsigned ty = block_size / tx;
    while (ty > 1 && ty > cols) ty >>= 1;
    const dim3 block(tx, ty);
    const dim3 grid(grid_size((quads + tx - 1) / tx), grid_size(outer_count));
    reduce_strided_vec4_kernel<<<grid, block, 0, stream>>>(outer_count, cols, quads, is_mean, x, out);
}

inline void launch_permute_0213(cudaStream_t stream, uint64_t d0, uint64_t d1,
                                uint64_t d2, uint64_t d3, const float *x, float *out) {
    const bool vec4 = (d3 & 3) == 0 && aligned16(x) && aligned16(out);
    const uint64_t inner = vec4 ? (d3 >> 2) : d3;
    const unsigned tx = tile_tx(inner) > 32 ? 32 : tile_tx(inner);
    const unsigned ty = block_size / tx;
    const dim3 block(tx, ty);
    const dim3 grid(grid_size((d2 + ty - 1) / ty), grid_size(d1), grid_size(d0));
    permute_0213_kernel<<<grid, block, 0, stream>>>(d0, d1, d2, d3, x, out);
}

inline void launch_bias_permute_0213_vec4(cudaStream_t stream, uint64_t d0, uint64_t d1,
                                          uint64_t d2, uint64_t q3, const float *x,
                                          const float *bias, float *bias_out, float *perm_out) {
    const unsigned tx = tile_tx(q3) > 32 ? 32 : tile_tx(q3);
    const unsigned ty = block_size / tx;
    const dim3 block(tx, ty);
    const dim3 grid(grid_size((d2 + ty - 1) / ty), grid_size(d1), grid_size(d0));
    bias_permute_0213_vec4_kernel<<<grid, block, 0, stream>>>(
        d0, d1, d2, q3, x, bias, bias_out, perm_out);
}

inline void launch_window_op(cudaStream_t stream, const HemeSpec &s, const float *x, float *out) {
    const uint64_t B = s.dims[0], H = s.dims[1], W = s.dims[2], C = s.dims[3];
    const uint64_t kh = s.left[0], kw = s.left[1];
    uint64_t stride_h = 1, pad_h = 0, stride_w = 1, pad_w = 0, dil_h = 1, dil_w = 1;
    window_params(s, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);
    const bool symmetric_undilated =
        stride_w == stride_h && pad_w == pad_h && dil_h == 1 && dil_w == 1;
    const bool vec4 = (C & 3) == 0 && aligned16(x) && aligned16(out);
    const uint64_t inner = vec4 ? (C >> 2) : C;
    unsigned tx = 1;
    while (tx < 32 && tx < inner) tx <<= 1;
    if (tx > 32) tx = 32;
    const unsigned ty = block_size / tx;
    const dim3 block(tx, ty);
    if (s.op == HE_UNFOLD) {
        const dim3 grid(grid_size((s.cols + ty - 1) / ty), grid_size(s.rows), grid_size(B));
        if (symmetric_undilated) {
            unfold_kernel<<<grid, block, 0, stream>>>(
                B, H, W, C, s.rows, s.cols, kh, kw, stride_h, pad_h, x, out);
        } else {
            unfold_general_kernel<<<grid, block, 0, stream>>>(
                B, H, W, C, s.rows, s.cols, kh, kw,
                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, out);
        }
    } else {
        const dim3 grid(grid_size((W + ty - 1) / ty), grid_size(H), grid_size(B));
        if (symmetric_undilated) {
            fold_kernel<<<grid, block, 0, stream>>>(
                B, H, W, C, s.rows, s.cols, kh, kw, stride_h, pad_h, x, out);
        } else {
            fold_general_kernel<<<grid, block, 0, stream>>>(
                B, H, W, C, s.rows, s.cols, kh, kw,
                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, out);
        }
    }
}

} // namespace heme
