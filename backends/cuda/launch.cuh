// CUDA error translation, 2D grid calculators, and typed kernel launch wrappers.
#pragma once

#include "kernels.cuh"

namespace heme {

inline int status(cudaError_t code) {
    if (code != cudaSuccess) cudaGetLastError(); // otherwise the next kernel launch reports this error as its own
    if (code == cudaErrorMemoryAllocation) return HE_ALLOC;
    if (code == cudaErrorNoDevice || code == cudaErrorInsufficientDriver ||
        code == cudaErrorInvalidDevice || code == cudaErrorSystemDriverMismatch)
        return HE_DEVICE;
    return static_cast<int>(code);
}

// Also waits for the default stream. A cudaMemset, or a cudaMemcpy from the host or between devices, may return before it
// is done, and the streams of sessions do not wait for it.
inline int settled(cudaError_t code) {
    return status(code == cudaSuccess ? cudaStreamSynchronize(cudaStreamLegacy) : code);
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

template <unsigned V>
using UInt = std::integral_constant<unsigned, V>;

template <class LaunchWarp, class LaunchBlock>
inline void dispatch_norm_vec4(uint64_t rows, uint64_t cols,
                               LaunchWarp &&warp_fn, LaunchBlock &&block_fn) {
    if (cols <= 256) {
        const dim3 block(32, 4);
        const unsigned grid = grid_size((rows + 3) / 4);
        if (cols <= 128) warp_fn(UInt<1>{}, grid, block);
        else warp_fn(UInt<2>{}, grid, block);
    } else if (cols <= 512) {
        block_fn(UInt<1>{}, grid_size(rows), 128u);
    } else if (cols <= 1024) {
        block_fn(UInt<2>{}, grid_size(rows), 128u);
    } else {
        block_fn(UInt<2>{}, grid_size(rows), 256u);
    }
}

template <class Fn>
inline void dispatch_flash_cfg(uint32_t Dh, bool interleaved, Fn &&fn) {
    auto by_layout = [&](auto dh_tag) {
        if (interleaved) fn(dh_tag, std::true_type{});
        else fn(dh_tag, std::false_type{});
    };
    if (Dh == 32) by_layout(UInt<32>{});
    else if (Dh == 64) by_layout(UInt<64>{});
    else if (Dh == 128) by_layout(UInt<128>{});
    else if (Dh == 256) by_layout(UInt<256>{});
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
        return;
    }
    dispatch_norm_vec4(
        rows, cols,
        [&](auto q_tag, unsigned grid, dim3 block) {
            softmax_vec4_warp_kernel<decltype(q_tag)::value, 32><<<grid, block, 0, stream>>>(
                rows, quads, x, scale_ptr, mask, mask_rows,
                scaled_out, masked_out, log_out, exp_out);
        },
        [&](auto q_tag, unsigned grid, unsigned threads) {
            constexpr unsigned Q = decltype(q_tag)::value;
            if (!scale_ptr && !mask) {
                softmax_vec4_block_kernel<Q, false><<<grid, threads, 0, stream>>>(
                    rows, quads, x, nullptr, nullptr, 1, nullptr, nullptr, log_out, exp_out);
            } else {
                softmax_vec4_block_kernel<Q, true><<<grid, threads, 0, stream>>>(
                    rows, quads, x, scale_ptr, mask, mask_rows,
                    scaled_out, masked_out, log_out, exp_out);
            }
        });
}

inline void launch_softmax_wide_vec4(cudaStream_t stream, uint64_t rows, uint64_t cols,
                                     const float *x, float *log_out, float *exp_out) {
    softmax_wide_vec4_kernel<<<grid_size(rows), block_size, 0, stream>>>(
        rows, cols >> 2, x, log_out, exp_out);
}

inline void launch_softmax_half(cudaStream_t stream, uint64_t rows, uint64_t cols,
                                bool is_bf16, const uint16_t *x,
                                uint16_t *log_out, uint16_t *exp_out) {
    const unsigned threads = row_threads(rows, cols);
    if (is_bf16) {
        softmax_half_kernel<true><<<grid_size(rows), threads, 0, stream>>>(
            rows, cols, x, log_out, exp_out);
    } else {
        softmax_half_kernel<false><<<grid_size(rows), threads, 0, stream>>>(
            rows, cols, x, log_out, exp_out);
    }
}

inline void launch_cross_entropy_rows(cudaStream_t stream, uint64_t rows, uint64_t cols,
                                      const float *logits, const float *target,
                                      float *log_out, float *scores_out) {
    const unsigned threads = row_threads(rows, cols);
    cross_entropy_rows_kernel<<<grid_size(rows), threads, 0, stream>>>(
        rows, cols, logits, target, log_out, scores_out);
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
        return;
    }
    dispatch_norm_vec4(
        rows, cols,
        [&](auto q_tag, unsigned grid, dim3 block) {
            softmax_bwd_vec4_warp_kernel<decltype(q_tag)::value, 32><<<grid, block, 0, stream>>>(
                rows, quads, dp, probs, scale_ptr, out);
        },
        [&](auto q_tag, unsigned grid, unsigned threads) {
            softmax_bwd_vec4_block_kernel<decltype(q_tag)::value><<<grid, threads, 0, stream>>>(
                rows, quads, dp, probs, scale_ptr, out);
        });
}

inline void launch_layernorm_full_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols, const float *x, const float *eps,
    const float *gamma, const float *beta,
    float *mean_out, float *centered_out, float *sq_out,
    float *var_out, float *stab_out, float *dev_out,
    float *norm_out, float *scaled_out, float *out) {
    const uint64_t quads = cols >> 2;
    dispatch_norm_vec4(
        rows, cols,
        [&](auto q_tag, unsigned grid, dim3 block) {
            layernorm_full_vec4_warp_kernel<decltype(q_tag)::value><<<grid, block, 0, stream>>>(
                rows, quads, x, eps, gamma, beta, mean_out, centered_out, sq_out,
                var_out, stab_out, dev_out, norm_out, scaled_out, out);
        },
        [&](auto q_tag, unsigned grid, unsigned threads) {
            layernorm_full_vec4_block_kernel<decltype(q_tag)::value><<<grid, threads, 0, stream>>>(
                rows, quads, x, eps, gamma, beta, mean_out, centered_out, sq_out,
                var_out, stab_out, dev_out, norm_out, scaled_out, out);
        });
}

inline void launch_res_layernorm_full_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols,
    const float *x, const float *res, const float *eps,
    const float *gamma, const float *beta,
    float *res_out, float *mean_out, float *centered_out, float *sq_out,
    float *var_out, float *stab_out, float *dev_out,
    float *norm_out, float *scaled_out, float *out) {
    const uint64_t quads = cols >> 2;
    dispatch_norm_vec4(
        rows, cols,
        [&](auto q_tag, unsigned grid, dim3 block) {
            res_layernorm_full_vec4_warp_kernel<decltype(q_tag)::value><<<grid, block, 0, stream>>>(
                rows, quads, x, res, eps, gamma, beta, res_out, mean_out, centered_out, sq_out,
                var_out, stab_out, dev_out, norm_out, scaled_out, out);
        },
        [&](auto q_tag, unsigned grid, unsigned threads) {
            res_layernorm_full_vec4_block_kernel<decltype(q_tag)::value><<<grid, threads, 0, stream>>>(
                rows, quads, x, res, eps, gamma, beta, res_out, mean_out, centered_out, sq_out,
                var_out, stab_out, dev_out, norm_out, scaled_out, out);
        });
}

inline void launch_layernorm_half(
    cudaStream_t stream, uint64_t rows, uint64_t cols, bool is_bf16,
    const uint16_t *x, const uint16_t *res, const void *eps_raw, uint32_t eps_dtype,
    const uint16_t *gamma, const uint16_t *beta,
    uint16_t *res_out, uint16_t *out) {
    const unsigned threads = row_threads(rows, cols);
    if (is_bf16) {
        layernorm_half_kernel<true><<<grid_size(rows), threads, 0, stream>>>(
            rows, cols >> 2, x, res, eps_raw, eps_dtype, gamma, beta, res_out, out);
    } else {
        layernorm_half_kernel<false><<<grid_size(rows), threads, 0, stream>>>(
            rows, cols >> 2, x, res, eps_raw, eps_dtype, gamma, beta, res_out, out);
    }
}

inline void launch_layernorm_bwd_dx_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols, const float *dy,
    const float *norm, const float *dev, const float *gamma, float *dx,
    const float *scale1_ptr = nullptr, const float *scale2_ptr = nullptr) {
    const uint64_t quads = cols >> 2;
    dispatch_norm_vec4(
        rows, cols,
        [&](auto q_tag, unsigned grid, dim3 block) {
            layernorm_bwd_dx_warp_kernel<decltype(q_tag)::value><<<grid, block, 0, stream>>>(
                rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
        },
        [&](auto q_tag, unsigned grid, unsigned threads) {
            layernorm_bwd_dx_block_kernel<decltype(q_tag)::value><<<grid, threads, 0, stream>>>(
                rows, quads, dy, norm, dev, gamma, dx, scale1_ptr, scale2_ptr);
        });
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
    dispatch_norm_vec4(
        rows, cols,
        [&](auto q_tag, unsigned grid, dim3 block) {
            rmsnorm_full_vec4_warp_kernel<decltype(q_tag)::value><<<grid, block, 0, stream>>>(
                rows, quads, x, eps, scale, sq_out, mean_sq_out, stab_out,
                inv_rms_out, norm_out, out);
        },
        [&](auto q_tag, unsigned grid, unsigned threads) {
            rmsnorm_full_vec4_block_kernel<decltype(q_tag)::value><<<grid, threads, 0, stream>>>(
                rows, quads, x, eps, scale, sq_out, mean_sq_out, stab_out,
                inv_rms_out, norm_out, out);
        });
}

inline void launch_res_rmsnorm_full_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols,
    const float *x, const float *res, const float *eps,
    const float *scale, float *res_out,
    float *sq_out, float *mean_sq_out, float *stab_out,
    float *inv_rms_out, float *norm_out, float *out) {
    const uint64_t quads = cols >> 2;
    dispatch_norm_vec4(
        rows, cols,
        [&](auto q_tag, unsigned grid, dim3 block) {
            res_rmsnorm_full_vec4_warp_kernel<decltype(q_tag)::value><<<grid, block, 0, stream>>>(
                rows, quads, x, res, eps, scale, res_out, sq_out, mean_sq_out, stab_out,
                inv_rms_out, norm_out, out);
        },
        [&](auto q_tag, unsigned grid, unsigned threads) {
            res_rmsnorm_full_vec4_block_kernel<decltype(q_tag)::value><<<grid, threads, 0, stream>>>(
                rows, quads, x, res, eps, scale, res_out, sq_out, mean_sq_out, stab_out,
                inv_rms_out, norm_out, out);
        });
}

inline void launch_rmsnorm_half(
    cudaStream_t stream, uint64_t rows, uint64_t cols, bool is_bf16,
    const uint16_t *x, const uint16_t *res, const void *eps_raw, uint32_t eps_dtype,
    const uint16_t *scale, uint16_t *res_out, uint16_t *out) {
    const unsigned threads = row_threads(rows, cols);
    if (is_bf16) {
        rmsnorm_half_kernel<true><<<grid_size(rows), threads, 0, stream>>>(
            rows, cols >> 2, x, res, eps_raw, eps_dtype, scale, res_out, out);
    } else {
        rmsnorm_half_kernel<false><<<grid_size(rows), threads, 0, stream>>>(
            rows, cols >> 2, x, res, eps_raw, eps_dtype, scale, res_out, out);
    }
}

inline void launch_gated_glu(cudaStream_t stream, uint64_t count, bool is_gelu,
                             const float *gate, const float *up, const float *res, float *out) {
    const uint64_t work = count >= 4 ? (count >> 2) : count;
    const unsigned blocks = grid_size((work + block_size - 1) / block_size);
    if (is_gelu) {
        gated_glu_kernel<true><<<blocks, block_size, 0, stream>>>(count, gate, up, res, out);
    } else {
        gated_glu_kernel<false><<<blocks, block_size, 0, stream>>>(count, gate, up, res, out);
    }
}

inline void launch_gated_glu_half(cudaStream_t stream, uint64_t count, bool is_bf16, bool is_gelu,
                                  const uint16_t *gate, const uint16_t *up, const uint16_t *res,
                                  uint16_t *out) {
    const uint64_t work = count >= 4 ? (count >> 2) : count;
    const unsigned blocks = grid_size((work + block_size - 1) / block_size);
    if (is_bf16) {
        if (is_gelu) gated_glu_half_kernel<true, true><<<blocks, block_size, 0, stream>>>(count, gate, up, res, out);
        else gated_glu_half_kernel<true, false><<<blocks, block_size, 0, stream>>>(count, gate, up, res, out);
    } else {
        if (is_gelu) gated_glu_half_kernel<false, true><<<blocks, block_size, 0, stream>>>(count, gate, up, res, out);
        else gated_glu_half_kernel<false, false><<<blocks, block_size, 0, stream>>>(count, gate, up, res, out);
    }
}

inline void launch_flat_half(cudaStream_t stream, uint64_t op, uint64_t count, FlatMode mode,
                             bool is_bf16, const void *a, const void *b,
                             uint32_t scalar_dtype, uint16_t *out) {
    const uint64_t work = count >= 4 ? (count >> 2) : count;
    const unsigned blocks = grid_size((work + block_size - 1) / block_size);
    if (is_bf16) {
        flat_map_half_kernel<true><<<blocks, block_size, 0, stream>>>(
            op, count, mode, a, b, scalar_dtype, out);
    } else {
        flat_map_half_kernel<false><<<blocks, block_size, 0, stream>>>(
            op, count, mode, a, b, scalar_dtype, out);
    }
}

inline void launch_broadcast2d_half(cudaStream_t stream, uint64_t op, uint64_t rows, uint64_t quads,
                                    bool col_bcast, bool is_bf16,
                                    const uint16_t *a, const uint16_t *b, uint16_t *out) {
    dim3 grid, block;
    make_grid2d(rows, quads, grid, block, col_bcast ? 1 : 4);
    if (is_bf16) {
        broadcast2d_half_kernel<true><<<grid, block, 0, stream>>>(op, rows, quads, col_bcast, a, b, out);
    } else {
        broadcast2d_half_kernel<false><<<grid, block, 0, stream>>>(op, rows, quads, col_bcast, a, b, out);
    }
}

inline void launch_permute_0213_half(cudaStream_t stream, uint64_t d0, uint64_t d1,
                                     uint64_t d2, uint64_t d3,
                                     const uint16_t *x, uint16_t *out) {
    const uint64_t inner = (d3 & 3) == 0 && aligned8(x) && aligned8(out) ? (d3 >> 2) : d3;
    const unsigned tx = tile_tx(inner);
    const unsigned ty = block_size / tx;
    const dim3 block(tx, ty);
    const dim3 grid(grid_size((d2 + ty - 1) / ty), grid_size(d1), grid_size(d0));
    permute_0213_half_kernel<<<grid, block, 0, stream>>>(d0, d1, d2, d3, x, out);
}

inline void launch_rmsnorm_bwd_dx_vec4(
    cudaStream_t stream, uint64_t rows, uint64_t cols, const float *dy,
    const float *norm, const float *inv_rms, const float *scale, float *dx,
    const float *coeff1_ptr = nullptr, const float *coeff2_ptr = nullptr) {
    const uint64_t quads = cols >> 2;
    dispatch_norm_vec4(
        rows, cols,
        [&](auto q_tag, unsigned grid, dim3 block) {
            rmsnorm_bwd_dx_warp_kernel<decltype(q_tag)::value><<<grid, block, 0, stream>>>(
                rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
        },
        [&](auto q_tag, unsigned grid, unsigned threads) {
            rmsnorm_bwd_dx_block_kernel<decltype(q_tag)::value><<<grid, threads, 0, stream>>>(
                rows, quads, dy, norm, inv_rms, scale, dx, coeff1_ptr, coeff2_ptr);
        });
}

// Checks the operands of an attention step with a mask. Returns the words of the check, or nullptr to skip no keys.
inline const uint32_t *launch_attn_check(
    cudaStream_t stream, const void *mask, uint32_t Tk, const AttnOperands &in, const float *scale_ptr, double *scratch,
    uint32_t min_keys = kAttnSkipMinKeys) {
    if (!mask || Tk < min_keys) return nullptr;
    auto *check = reinterpret_cast<uint32_t *>(scratch);
    attn_check_kernel<<<kAttnChecks, 256, 0, stream>>>(in, scale_ptr, check);
    return check;
}

inline void launch_flash_attn_fwd(
    cudaStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool interleaved, const float *Q, const float *K, const float *V,
    const float *scale_ptr, const float *mask, uint32_t mask_rows, const uint32_t *check,
    float *O, float *LSE = nullptr,
    int32_t window_size = 0, bool causal = false,
    float dropout_p = 0.0f, uint64_t dropout_seed = 0) {
    const dim3 block(32, 4);
    const uint32_t br = (Dh == 256) ? 4u : ((Dh == 128) ? 8u : 16u);
    const dim3 grid(grid_size((Tq + br - 1u) / br), grid_size(Hq), grid_size(B));
    dispatch_flash_cfg(Dh, interleaved, [&](auto dh_tag, auto il_tag) {
        flash_attn_fwd_kernel<decltype(dh_tag)::value, decltype(il_tag)::value>
            <<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE,
                window_size, causal, dropout_p, dropout_seed, check);
    });
}

inline void launch_flash_attn_wmma_fwd(
    cudaStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool is_bf16, bool interleaved,
    const uint16_t *Q, const uint16_t *K, const uint16_t *V,
    const float *scale_ptr, const void *mask, uint32_t mask_rows,
    uint16_t *O, float *LSE = nullptr,
    int32_t window_size = 0, bool causal = false,
    float dropout_p = 0.0f, uint64_t dropout_seed = 0,
    uint32_t mask_dtype = HE_DTYPE_F32) {
    dispatch_flash_cfg(Dh, interleaved, [&](auto dh_tag, auto il_tag) {
        constexpr uint32_t D = decltype(dh_tag)::value;
        constexpr bool IL = decltype(il_tag)::value;
        constexpr unsigned W = (D <= 128u) ? 4u : 2u;
        const dim3 block(32, W);
        const uint32_t br = 16u * W;
        const dim3 grid(grid_size((Tq + br - 1u) / br), grid_size(Hq), grid_size(B));
        if (is_bf16) {
            flash_attn_wmma_fwd_kernel<D, true, IL, W><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE,
                window_size, causal, dropout_p, dropout_seed, mask_dtype);
        } else {
            flash_attn_wmma_fwd_kernel<D, false, IL, W><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE,
                window_size, causal, dropout_p, dropout_seed, mask_dtype);
        }
    });
}

inline void launch_flash_attn_wmma_f32io_fwd(
    cudaStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool is_bf16, bool interleaved,
    const float *Q, const float *K, const float *V,
    const float *scale_ptr, const void *mask, uint32_t mask_rows,
    float *O, float *LSE = nullptr,
    int32_t window_size = 0, bool causal = false,
    float dropout_p = 0.0f, uint64_t dropout_seed = 0,
    uint32_t mask_dtype = HE_DTYPE_F32) {
    dispatch_flash_cfg(Dh, interleaved, [&](auto dh_tag, auto il_tag) {
        constexpr uint32_t D = decltype(dh_tag)::value;
        constexpr bool IL = decltype(il_tag)::value;
        constexpr unsigned W = (D <= 128u) ? 4u : 2u;
        const dim3 block(32, W);
        const uint32_t br = 16u * W;
        const dim3 grid(grid_size((Tq + br - 1u) / br), grid_size(Hq), grid_size(B));
        if (is_bf16) {
            flash_attn_wmma_f32io_fwd_kernel<D, true, IL, W><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE,
                window_size, causal, dropout_p, dropout_seed, mask_dtype);
        } else {
            flash_attn_wmma_f32io_fwd_kernel<D, false, IL, W><<<grid, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, scale_ptr, mask, mask_rows, O, LSE,
                window_size, causal, dropout_p, dropout_seed, mask_dtype);
        }
    });
}

inline void launch_flash_attn_varlen_fwd(
    cudaStream_t stream, uint32_t num_seqs, uint32_t max_seqlen_q,
    uint32_t Hq, uint32_t Hkv, uint32_t Dh,
    const int32_t *cu_seqlens_q, const int32_t *cu_seqlens_k,
    const float *Q, const float *K, const float *V,
    float scale, int32_t window_size, bool causal,
    float dropout_p, uint64_t dropout_seed,
    float *O, float *LSE = nullptr) {
    const dim3 block(32, 4);
    const uint32_t br = (Dh == 256) ? 4u : ((Dh == 128) ? 8u : 16u);
    const dim3 grid(grid_size((max_seqlen_q + br - 1u) / br), grid_size(Hq), grid_size(num_seqs));
    if (Dh == 32) {
        flash_attn_varlen_fwd_kernel<32><<<grid, block, 0, stream>>>(
            num_seqs, Hq, Hkv, cu_seqlens_q, cu_seqlens_k, Q, K, V,
            scale, window_size, causal, dropout_p, dropout_seed, O, LSE);
    } else if (Dh == 64) {
        flash_attn_varlen_fwd_kernel<64><<<grid, block, 0, stream>>>(
            num_seqs, Hq, Hkv, cu_seqlens_q, cu_seqlens_k, Q, K, V,
            scale, window_size, causal, dropout_p, dropout_seed, O, LSE);
    } else if (Dh == 128) {
        flash_attn_varlen_fwd_kernel<128><<<grid, block, 0, stream>>>(
            num_seqs, Hq, Hkv, cu_seqlens_q, cu_seqlens_k, Q, K, V,
            scale, window_size, causal, dropout_p, dropout_seed, O, LSE);
    } else if (Dh == 256) {
        flash_attn_varlen_fwd_kernel<256><<<grid, block, 0, stream>>>(
            num_seqs, Hq, Hkv, cu_seqlens_q, cu_seqlens_k, Q, K, V,
            scale, window_size, causal, dropout_p, dropout_seed, O, LSE);
    }
}

inline void launch_paged_attn(
    cudaStream_t stream, const PagedAttnParams &p,
    const void *Q, const void *KV_pool, const void *meta, void *O) {
    const dim3 block(32, 8);
    const uint32_t group = p.Hkv ? (p.Hq / p.Hkv) : 1u;
    const bool kv_vec_ok =
        p.Dh > 0u && p.Dh <= 128u && (p.Dh & 3u) == 0u && p.block_size > 0u &&
        ((p.kv_dtype == HE_DTYPE_F32 && aligned16(KV_pool)) ||
         ((p.kv_dtype == HE_DTYPE_F16 || p.kv_dtype == HE_DTYPE_BF16) && aligned8(KV_pool)));
    if (kv_vec_ok && (group & 3u) == 0u && group >= 4u) {
        const dim3 grid(grid_size(p.Hq >> 2), grid_size(p.num_seqs));
        paged_attn_gqa_kernel<4u><<<grid, block, 0, stream>>>(p, Q, KV_pool, meta, O);
        return;
    }
    if (kv_vec_ok && (group & 1u) == 0u && group >= 2u) {
        const dim3 grid(grid_size(p.Hq >> 1), grid_size(p.num_seqs));
        paged_attn_gqa_kernel<2u><<<grid, block, 0, stream>>>(p, Q, KV_pool, meta, O);
        return;
    }
    const dim3 grid(grid_size(p.Hq), grid_size(p.num_seqs));
    paged_attn_kernel<<<grid, block, 0, stream>>>(p, Q, KV_pool, meta, O);
}

inline void launch_flash_attn_bwd(
    cudaStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool interleaved,
    const float *Q, const float *K, const float *V, const float *O, const float *dO,
    const float *scale_ptr, const float *mask, uint32_t mask_rows, const uint32_t *check,
    const float *lse_in, float *lse_scratch, float *D_scratch,
    float *dQ, float *dK, float *dV) {
    const dim3 block(32, 4);
    const uint32_t br = (Dh == 256) ? 4u : ((Dh == 128) ? 8u : 16u);
    const uint32_t bc = (Dh == 256) ? 4u : ((Dh == 128) ? 8u : 16u);
    const dim3 grid_dq(grid_size((Tq + br - 1u) / br), grid_size(Hq), grid_size(B));
    const dim3 grid_dkv(grid_size((Tk + bc - 1u) / bc), grid_size(Hkv), grid_size(B));
    const float *lse_for_dkv = lse_in ? lse_in : lse_scratch;
    dispatch_flash_cfg(Dh, interleaved, [&](auto dh_tag, auto il_tag) {
        constexpr uint32_t D = decltype(dh_tag)::value;
        constexpr bool IL = decltype(il_tag)::value;
        flash_attn_bwd_dq_kernel<D, IL><<<grid_dq, block, 0, stream>>>(
            B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
            lse_in, dQ, lse_scratch, D_scratch, check);
        flash_attn_bwd_dkv_kernel<D, IL><<<grid_dkv, block, 0, stream>>>(
            B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
            scale_ptr, mask, mask_rows, dK, dV);
    });
}

inline void launch_flash_attn_wmma_bwd(
    cudaStream_t stream, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Tq, uint32_t Tk,
    uint32_t Dh, bool is_bf16, bool interleaved,
    const uint16_t *Q, const uint16_t *K, const uint16_t *V,
    const uint16_t *O, const uint16_t *dO,
    const float *scale_ptr, const void *mask, uint32_t mask_rows, const uint32_t *check,
    const float *lse_in, float *lse_scratch, float *D_scratch,
    uint16_t *dQ, uint16_t *dK, uint16_t *dV,
    uint32_t mask_dtype = HE_DTYPE_F32) {
    const float *lse_for_dkv = lse_in ? lse_in : lse_scratch;
    dispatch_flash_cfg(Dh, interleaved, [&](auto dh_tag, auto il_tag) {
        constexpr uint32_t D = decltype(dh_tag)::value;
        constexpr bool IL = decltype(il_tag)::value;
        constexpr unsigned W = (D == 256u) ? 1u : ((D == 128u) ? 2u : 4u);
        const dim3 block(32, W);
        const uint32_t tile_r = 16u * W;
        const dim3 grid_dq(grid_size((Tq + tile_r - 1u) / tile_r), grid_size(Hq), grid_size(B));
        const dim3 grid_dkv(grid_size((Tk + tile_r - 1u) / tile_r), grid_size(Hkv), grid_size(B));
        if (is_bf16) {
            flash_attn_wmma_bwd_dq_kernel<D, true, IL, W><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                lse_in, dQ, lse_scratch, D_scratch, mask_dtype, check);
            flash_attn_wmma_bwd_dkv_kernel<D, true, IL, W><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV, mask_dtype);
        } else {
            flash_attn_wmma_bwd_dq_kernel<D, false, IL, W><<<grid_dq, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, O, dO, scale_ptr, mask, mask_rows,
                lse_in, dQ, lse_scratch, D_scratch, mask_dtype, check);
            flash_attn_wmma_bwd_dkv_kernel<D, false, IL, W><<<grid_dkv, block, 0, stream>>>(
                B, Hq, Hkv, Tq, Tk, Q, K, V, dO, lse_for_dkv, D_scratch,
                scale_ptr, mask, mask_rows, dK, dV, mask_dtype);
        }
    });
}

inline void launch_flash_attn_varlen_slot(
    cudaStream_t stream, uint32_t num_seqs, uint32_t max_seqlen_q,
    uint32_t Hq, uint32_t Hkv, uint32_t Dh, uint64_t total_k,
    uint32_t q_dt, uint32_t kv_dt, uint32_t cu_dt, uint32_t out_dt,
    const void *Q, const void *KV, const void *cu_both,
    float scale, int32_t window_size, bool causal,
    float dropout_p, uint64_t dropout_seed, void *O) {
    if (q_dt == HE_DTYPE_F32 && kv_dt == HE_DTYPE_F32 && out_dt == HE_DTYPE_F32 &&
        cu_dt == HE_DTYPE_I32 && (Dh == 32u || Dh == 64u || Dh == 128u || Dh == 256u)) {
        const auto *cu32 = static_cast<const int32_t *>(cu_both);
        const auto *kvf = static_cast<const float *>(KV);
        const uint64_t kv_plane = total_k * Hkv * Dh;
        launch_flash_attn_varlen_fwd(
            stream, num_seqs, max_seqlen_q, Hq, Hkv, Dh,
            cu32, cu32 + (num_seqs + 1u),
            static_cast<const float *>(Q), kvf, kvf + kv_plane,
            scale, window_size, causal, dropout_p, dropout_seed,
            static_cast<float *>(O), nullptr);
        return;
    }
    const unsigned threads = Dh <= 32u ? 32u : (Dh <= 128u ? 128u : 256u);
    const dim3 grid(grid_size(max_seqlen_q), grid_size(Hq), grid_size(num_seqs));
    flash_attn_varlen_generic_kernel<<<grid, threads, 0, stream>>>(
        num_seqs, Hq, Hkv, Dh, total_k, q_dt, kv_dt, cu_dt, out_dt,
        Q, KV, cu_both, scale, window_size, causal, dropout_p, dropout_seed, O);
}

inline void launch_flat_fp8(cudaStream_t stream, uint64_t op, uint64_t count, FlatMode mode,
                            bool is_e5m2, const void *a, const void *b,
                            uint32_t scalar_dtype, uint8_t *out) {
    const unsigned blocks = grid_size((count + block_size - 1) / block_size);
    if (is_e5m2) {
        flat_map_fp8_kernel<true><<<blocks, block_size, 0, stream>>>(
            op, count, mode, a, b, scalar_dtype, out);
    } else {
        flat_map_fp8_kernel<false><<<blocks, block_size, 0, stream>>>(
            op, count, mode, a, b, scalar_dtype, out);
    }
}

inline void launch_reduce_half(cudaStream_t stream, const HemeSpec &s, bool is_bf16,
                               uint32_t dst_dt, const uint16_t *x, void *out) {
    const unsigned threads = row_threads(s.count, s.cols);
    if (is_bf16) {
        reduce_half_kernel<true><<<grid_size(s.count), threads, 0, stream>>>(s, dst_dt, x, out);
    } else {
        reduce_half_kernel<false><<<grid_size(s.count), threads, 0, stream>>>(s, dst_dt, x, out);
    }
}

inline int launch_fp8_dynamic_quant(
    cudaStream_t stream, uint32_t src_dtype, uint32_t dst_fp8_dtype, uint64_t count,
    const void *src, uint8_t *dst,
    unsigned int *amax_bits, float *scale_dev, float *inv_scale_dev) {
    HE_TRY(status(cudaMemsetAsync(amax_bits, 0, sizeof(unsigned int), stream)));
    const uint64_t work4 = count >= 4 ? (count >> 2) : count;
    const unsigned blocks = grid_size((work4 + block_size - 1) / block_size);
    const float fmt_max = (dst_fp8_dtype == HE_DTYPE_F8_E5M2) ? 57344.0f : 448.0f;
    fp8_amax_kernel<<<blocks, block_size, 0, stream>>>(src_dtype, count, src, amax_bits);
    HE_TRY(status(cudaGetLastError()));
    fp8_finalize_scale_kernel<<<1, 1, 0, stream>>>(amax_bits, fmt_max, scale_dev, inv_scale_dev);
    HE_TRY(status(cudaGetLastError()));
    fp8_cast_scaled_kernel<<<blocks, block_size, 0, stream>>>(
        src_dtype, dst_fp8_dtype, count, src, scale_dev, dst);
    return status(cudaGetLastError());
}

inline int launch_fp8_per_channel_quant(
    cudaStream_t stream, uint32_t src_dtype, uint32_t dst_fp8_dtype,
    uint64_t rows, uint64_t cols, const void *src, uint8_t *dst, float *row_inv_scales) {
    const float fmt_max = (dst_fp8_dtype == HE_DTYPE_F8_E5M2) ? 57344.0f : 448.0f;
    const unsigned threads = row_threads(rows, cols);
    fp8_cast_per_channel_kernel<<<grid_size(rows), threads, 0, stream>>>(
        src_dtype, dst_fp8_dtype, rows, cols, fmt_max, src, dst, row_inv_scales);
    return status(cudaGetLastError());
}

inline int launch_fp8_apply_channel_scales(
    cudaStream_t stream, uint64_t rows, uint64_t cols,
    const float *row_inv_a, const float *col_inv_b, uint32_t out_dtype, void *out) {
    const uint64_t total = rows * cols;
    const unsigned blocks = grid_size((total + block_size - 1) / block_size);
    fp8_apply_channel_scales_kernel<<<blocks, block_size, 0, stream>>>(
        rows, cols, row_inv_a, col_inv_b, out_dtype, out);
    return status(cudaGetLastError());
}

inline void launch_conv3d(
    cudaStream_t stream, const Conv3dParams &p,
    const void *x, const void *weight, const void *bias, void *out) {
    const uint64_t M = uint64_t(p.N) * p.out_D * p.out_H * p.out_W;
    const uint32_t c_out_g = p.C_out / p.groups;
    const bool homog = (p.x_dtype == p.w_dtype && p.x_dtype == p.out_dtype &&
                        (!bias || p.b_dtype == p.x_dtype));
    if (homog && (M >= 32 || c_out_g >= 32)) {
        const dim3 block(16, 16);
        const dim3 grid(grid_size((c_out_g + 63u) / 64u),
                        grid_size((M + 63u) / 64u), grid_size(p.groups));
        if (p.x_dtype == HE_DTYPE_F32) {
            conv3d_64x64_kernel<HE_DTYPE_F32><<<grid, block, 0, stream>>>(p, x, weight, bias, out);
            return;
        }
        if (p.x_dtype == HE_DTYPE_F16) {
            conv3d_64x64_kernel<HE_DTYPE_F16><<<grid, block, 0, stream>>>(p, x, weight, bias, out);
            return;
        }
        if (p.x_dtype == HE_DTYPE_BF16) {
            conv3d_64x64_kernel<HE_DTYPE_BF16><<<grid, block, 0, stream>>>(p, x, weight, bias, out);
            return;
        }
    }
    const dim3 block(16, 16);
    const dim3 grid(grid_size((c_out_g + 31u) / 32u), grid_size((M + 15u) / 16u), grid_size(p.groups));
    conv3d_kernel<<<grid, block, 0, stream>>>(p, x, weight, bias, out);
}

inline void launch_grouped_gemm(
    cudaStream_t stream, uint32_t E, uint64_t total_tokens, uint64_t N, uint64_t K,
    bool trans_b, uint32_t x_dtype, uint32_t w_dtype, uint32_t off_dtype, uint32_t out_dtype,
    const void *X, const void *W, const void *offsets, void *Out) {
    if (x_dtype == HE_DTYPE_F32 && w_dtype == HE_DTYPE_F32 && out_dtype == HE_DTYPE_F32) {
        if (N >= 128 && total_tokens >= uint64_t(E) * 96ULL) {
            const dim3 block(16, 16);
            const uint64_t m_tiles = (total_tokens + 127u) / 128u;
            const unsigned gm = static_cast<unsigned>(m_tiles < 256u ? (m_tiles ? m_tiles : 1u) : 256u);
            const dim3 grid(grid_size((N + 127u) / 128u), gm, grid_size(E));
            grouped_gemm_f32_128x128_kernel<<<grid, block, 0, stream>>>(
                E, total_tokens, N, K, trans_b, off_dtype,
                static_cast<const float *>(X), static_cast<const float *>(W),
                offsets, static_cast<float *>(Out));
            return;
        }
        if (total_tokens >= 32 || N >= 32) {
            const dim3 block(16, 16);
            const uint64_t m_tiles = (total_tokens + 63u) / 64u;
            const unsigned gm = static_cast<unsigned>(m_tiles < 256u ? (m_tiles ? m_tiles : 1u) : 256u);
            const dim3 grid(grid_size((N + 63u) / 64u), gm, grid_size(E));
            grouped_gemm_f32_64x64_kernel<<<grid, block, 0, stream>>>(
                E, total_tokens, N, K, trans_b, off_dtype,
                static_cast<const float *>(X), static_cast<const float *>(W),
                offsets, static_cast<float *>(Out));
            return;
        }
    }
    if ((x_dtype == HE_DTYPE_F16 || x_dtype == HE_DTYPE_BF16) &&
        w_dtype == x_dtype && out_dtype == x_dtype) {
        const dim3 block(32, 4);
        const uint64_t m_tiles = (total_tokens + 63u) / 64u;
        const unsigned gm = static_cast<unsigned>(m_tiles < 256u ? (m_tiles ? m_tiles : 1u) : 256u);
        const dim3 grid(grid_size((N + 63u) / 64u), gm, grid_size(E));
        const auto *px = static_cast<const uint16_t *>(X);
        const auto *pw = static_cast<const uint16_t *>(W);
        auto *po = static_cast<uint16_t *>(Out);
        if (x_dtype == HE_DTYPE_BF16) {
            if (trans_b) {
                grouped_gemm_mma_64x64_kernel<true, true><<<grid, block, 0, stream>>>(
                    E, total_tokens, N, K, off_dtype, px, pw, offsets, po);
            } else {
                grouped_gemm_mma_64x64_kernel<true, false><<<grid, block, 0, stream>>>(
                    E, total_tokens, N, K, off_dtype, px, pw, offsets, po);
            }
        } else {
            if (trans_b) {
                grouped_gemm_mma_64x64_kernel<false, true><<<grid, block, 0, stream>>>(
                    E, total_tokens, N, K, off_dtype, px, pw, offsets, po);
            } else {
                grouped_gemm_mma_64x64_kernel<false, false><<<grid, block, 0, stream>>>(
                    E, total_tokens, N, K, off_dtype, px, pw, offsets, po);
            }
        }
        return;
    }
    const dim3 block(16, 16);
    const uint64_t m_tiles = (total_tokens + 15u) / 16u;
    const unsigned gm = static_cast<unsigned>(m_tiles < 256u ? (m_tiles ? m_tiles : 1u) : 256u);
    const dim3 grid(grid_size((N + 31u) / 32u), gm, grid_size(E));
    grouped_gemm_kernel<<<grid, block, 0, stream>>>(
        E, total_tokens, N, K, trans_b, x_dtype, w_dtype, off_dtype, out_dtype,
        X, W, offsets, Out);
}

inline void launch_qmatmul(
    cudaStream_t stream, const HemeSpec &s,
    uint32_t a_dtype, uint32_t out_dtype, uint64_t c_count,
    const void *A, const void *B, const void *C, void *Out) {
    const uint64_t M = s.rows, N = s.cols, K = s.inner;
    const uint64_t gs = s.left[0] ? s.left[0] : K;

    // 1) W8A8 integer quantized GEMM / GEMV (PTX INT8 Tensor Core -> __dp4a GEMM -> 128-bit GEMV).
    if (s.flags == HE_QUANT_W8A8) {
        const bool per_channel = (c_count == M + N);
        const auto *pa = static_cast<const int8_t *>(A);
        const auto *pb = static_cast<const int8_t *>(B);
        const auto *pc = static_cast<const float *>(C);
        if (M >= 8 && (K & 31ULL) == 0ULL) {
            const dim3 block(32, 4);
            const dim3 grid(grid_size((N + 63u) / 64u), grid_size((M + 63u) / 64u));
            qmatmul_w8a8_mma_gemm_kernel<<<grid, block, 0, stream>>>(
                M, N, K, out_dtype, per_channel, pa, pb, pc, Out);
            return;
        }
        if (M >= 4 && (K & 3ULL) == 0ULL) {
            const dim3 block(8, 8);
            const dim3 grid(grid_size((N + 31u) / 32u), grid_size((M + 31u) / 32u));
            qmatmul_w8a8_dp4a_gemm_kernel<<<grid, block, 0, stream>>>(
                M, N, K, out_dtype, per_channel, pa, pb, pc, Out);
            return;
        }
        if ((K & 15ULL) == 0ULL) {
            const dim3 block(32, 8);
            const dim3 grid(grid_size((N + 7u) / 8u), grid_size(M));
            qmatmul_w8a8_gemv_fast_kernel<<<grid, block, 0, stream>>>(
                M, N, K, out_dtype, per_channel, pa, pb, pc, Out);
            return;
        }
        const dim3 block(32, 4);
        const dim3 grid(grid_size((N + 3u) / 4u), grid_size(M));
        qmatmul_w8a8_kernel<<<grid, block, 0, stream>>>(
            M, N, K, out_dtype, per_channel, pa, pb, pc, Out);
        return;
    }

    const auto *pw = static_cast<const uint8_t *>(B);
    const auto *ps = static_cast<const float *>(C);
    const bool int4_blk_ok = (s.flags != HE_QUANT_W4A16_INT4) ||
                             ((gs & 31ULL) == 0ULL && gs > 0ULL && (K % gs) == 0ULL);

    // 2) Prefill / batched M >= 16: FP16/BF16 Tensor Core 64x64x32 or exact FP32 64x64x32 tiled GEMM!
    if (M >= 16 && (K & 31ULL) == 0ULL && int4_blk_ok) {
        if (a_dtype == HE_DTYPE_F16 || a_dtype == HE_DTYPE_BF16) {
            const dim3 block(32, 4);
            const dim3 grid(grid_size((N + 63u) / 64u), grid_size((M + 63u) / 64u));
            const auto *pa16 = static_cast<const uint16_t *>(A);
            const bool bf16 = (a_dtype == HE_DTYPE_BF16);
            if (s.flags == HE_QUANT_Q4_0) {
                if (bf16) qmatmul_mma_64x64_gemm_kernel<HE_QUANT_Q4_0, true><<<grid, block, 0, stream>>>(M, N, K, 32ULL, out_dtype, pa16, pw, nullptr, Out);
                else qmatmul_mma_64x64_gemm_kernel<HE_QUANT_Q4_0, false><<<grid, block, 0, stream>>>(M, N, K, 32ULL, out_dtype, pa16, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_W4A16_NF4) {
                if (bf16) qmatmul_mma_64x64_gemm_kernel<HE_QUANT_W4A16_NF4, true><<<grid, block, 0, stream>>>(M, N, K, 32ULL, out_dtype, pa16, pw, nullptr, Out);
                else qmatmul_mma_64x64_gemm_kernel<HE_QUANT_W4A16_NF4, false><<<grid, block, 0, stream>>>(M, N, K, 32ULL, out_dtype, pa16, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_Q8_0) {
                if (bf16) qmatmul_mma_64x64_gemm_kernel<HE_QUANT_Q8_0, true><<<grid, block, 0, stream>>>(M, N, K, 32ULL, out_dtype, pa16, pw, nullptr, Out);
                else qmatmul_mma_64x64_gemm_kernel<HE_QUANT_Q8_0, false><<<grid, block, 0, stream>>>(M, N, K, 32ULL, out_dtype, pa16, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_W4A16_INT4) {
                if (bf16) qmatmul_mma_64x64_gemm_kernel<HE_QUANT_W4A16_INT4, true><<<grid, block, 0, stream>>>(M, N, K, gs, out_dtype, pa16, pw, ps, Out);
                else qmatmul_mma_64x64_gemm_kernel<HE_QUANT_W4A16_INT4, false><<<grid, block, 0, stream>>>(M, N, K, gs, out_dtype, pa16, pw, ps, Out);
                return;
            }
        } else if (a_dtype == HE_DTYPE_F32 && M < 128) {
            const dim3 block(16, 8);
            const dim3 grid(grid_size((N + 63u) / 64u), grid_size((M + 31u) / 32u));
            const auto *pa_f = static_cast<const float *>(A);
            if (s.flags == HE_QUANT_Q4_0) {
                qmatmul_f32_32x64_gemm_kernel<HE_QUANT_Q4_0><<<grid, block, 0, stream>>>(
                    M, N, K, 32ULL, out_dtype, pa_f, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_W4A16_NF4) {
                qmatmul_f32_32x64_gemm_kernel<HE_QUANT_W4A16_NF4><<<grid, block, 0, stream>>>(
                    M, N, K, 32ULL, out_dtype, pa_f, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_Q8_0) {
                qmatmul_f32_32x64_gemm_kernel<HE_QUANT_Q8_0><<<grid, block, 0, stream>>>(
                    M, N, K, 32ULL, out_dtype, pa_f, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_W4A16_INT4) {
                qmatmul_f32_32x64_gemm_kernel<HE_QUANT_W4A16_INT4><<<grid, block, 0, stream>>>(
                    M, N, K, gs, out_dtype, pa_f, pw, ps, Out);
                return;
            }
        } else {
            const dim3 block(16, 16);
            const dim3 grid(grid_size((N + 63u) / 64u), grid_size((M + 63u) / 64u));
            if (s.flags == HE_QUANT_Q4_0) {
                qmatmul_f32_64x64_gemm_kernel<HE_QUANT_Q4_0><<<grid, block, 0, stream>>>(
                    M, N, K, 32ULL, a_dtype, out_dtype, A, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_W4A16_NF4) {
                qmatmul_f32_64x64_gemm_kernel<HE_QUANT_W4A16_NF4><<<grid, block, 0, stream>>>(
                    M, N, K, 32ULL, a_dtype, out_dtype, A, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_Q8_0) {
                qmatmul_f32_64x64_gemm_kernel<HE_QUANT_Q8_0><<<grid, block, 0, stream>>>(
                    M, N, K, 32ULL, a_dtype, out_dtype, A, pw, nullptr, Out);
                return;
            }
            if (s.flags == HE_QUANT_W4A16_INT4) {
                qmatmul_f32_64x64_gemm_kernel<HE_QUANT_W4A16_INT4><<<grid, block, 0, stream>>>(
                    M, N, K, gs, a_dtype, out_dtype, A, pw, ps, Out);
                return;
            }
        }
    }

    // 3) Medium batch 4 <= M < 16: 8x16 shared-A tiled quantized GEMM.
    if (M >= 4 && (K & 31ULL) == 0ULL && int4_blk_ok) {
        const dim3 block(32, 4);
        const dim3 grid(grid_size((N + 15u) / 16u), grid_size((M + 7u) / 8u));
        if (s.flags == HE_QUANT_Q4_0) {
            qmatmul_tiled_gemm_kernel<HE_QUANT_Q4_0><<<grid, block, 0, stream>>>(
                M, N, K, 32ULL, a_dtype, out_dtype, A, pw, nullptr, Out);
            return;
        }
        if (s.flags == HE_QUANT_W4A16_NF4) {
            qmatmul_tiled_gemm_kernel<HE_QUANT_W4A16_NF4><<<grid, block, 0, stream>>>(
                M, N, K, 32ULL, a_dtype, out_dtype, A, pw, nullptr, Out);
            return;
        }
        if (s.flags == HE_QUANT_Q8_0) {
            qmatmul_tiled_gemm_kernel<HE_QUANT_Q8_0><<<grid, block, 0, stream>>>(
                M, N, K, 32ULL, a_dtype, out_dtype, A, pw, nullptr, Out);
            return;
        }
        if (s.flags == HE_QUANT_W4A16_INT4) {
            qmatmul_tiled_gemm_kernel<HE_QUANT_W4A16_INT4><<<grid, block, 0, stream>>>(
                M, N, K, gs, a_dtype, out_dtype, A, pw, ps, Out);
            return;
        }
    }

    // 4) Decode M <= 3 with K % 128 == 0: 4-block/iter, 2-row/warp, templated-ADtype GEMV!
    const bool int4_gemv_ok = (s.flags != HE_QUANT_W4A16_INT4) ||
                              ((gs & 3ULL) == 0ULL && gs > 0ULL && (K % gs) == 0ULL);
    if ((K & 127ULL) == 0ULL && int4_gemv_ok &&
        (a_dtype == HE_DTYPE_F32 || a_dtype == HE_DTYPE_F16 || a_dtype == HE_DTYPE_BF16)) {
        const dim3 block(32, 8);
        const dim3 grid(grid_size((N + 15u) / 16u), grid_size(M));
        auto launch_gemv_mode = [&](auto qtag) {
            constexpr uint32_t QM = decltype(qtag)::value;
            const uint64_t eff_gs = (QM == HE_QUANT_W4A16_INT4) ? gs : 32ULL;
            const float *eff_sc = (QM == HE_QUANT_W4A16_INT4) ? ps : nullptr;
            if (a_dtype == HE_DTYPE_F32) {
                qmatmul_gemv_fast_kernel<QM, HE_DTYPE_F32><<<grid, block, 0, stream>>>(
                    M, N, K, eff_gs, out_dtype, A, pw, eff_sc, Out);
            } else if (a_dtype == HE_DTYPE_F16) {
                qmatmul_gemv_fast_kernel<QM, HE_DTYPE_F16><<<grid, block, 0, stream>>>(
                    M, N, K, eff_gs, out_dtype, A, pw, eff_sc, Out);
            } else {
                qmatmul_gemv_fast_kernel<QM, HE_DTYPE_BF16><<<grid, block, 0, stream>>>(
                    M, N, K, eff_gs, out_dtype, A, pw, eff_sc, Out);
            }
        };
        if (s.flags == HE_QUANT_Q4_0) { launch_gemv_mode(std::integral_constant<uint32_t, HE_QUANT_Q4_0>{}); return; }
        if (s.flags == HE_QUANT_W4A16_NF4) { launch_gemv_mode(std::integral_constant<uint32_t, HE_QUANT_W4A16_NF4>{}); return; }
        if (s.flags == HE_QUANT_Q8_0) { launch_gemv_mode(std::integral_constant<uint32_t, HE_QUANT_Q8_0>{}); return; }
        if (s.flags == HE_QUANT_W4A16_INT4) { launch_gemv_mode(std::integral_constant<uint32_t, HE_QUANT_W4A16_INT4>{}); return; }
    }

    // 5) Arbitrary-K fallback GEMV.
    const dim3 block(32, 4);
    const dim3 grid(grid_size((N + 3u) / 4u), grid_size(M));
    if (s.flags == HE_QUANT_Q4_0) {
        qmatmul_q4_0_kernel<<<grid, block, 0, stream>>>(M, N, K, a_dtype, out_dtype, A, pw, Out);
    } else if (s.flags == HE_QUANT_W4A16_NF4) {
        qmatmul_nf4_kernel<<<grid, block, 0, stream>>>(M, N, K, a_dtype, out_dtype, A, pw, Out);
    } else if (s.flags == HE_QUANT_Q8_0) {
        qmatmul_q8_0_kernel<<<grid, block, 0, stream>>>(M, N, K, a_dtype, out_dtype, A, pw, Out);
    } else if (s.flags == HE_QUANT_W4A16_INT4) {
        qmatmul_w4a16_int4_kernel<<<grid, block, 0, stream>>>(M, N, K, gs, a_dtype, out_dtype, A, pw, ps, Out);
    }
}

inline int launch_cast(
    cudaStream_t stream, uint32_t src_dtype, uint32_t dst_dtype, uint64_t count,
    const void *src, void *dst) {
    if (src_dtype == dst_dtype) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(src_dtype, count, bytes)) return HE_INVALID;
        return status(cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes),
                                      cudaMemcpyDeviceToDevice, stream));
    }
    const unsigned blocks = grid_size((count + block_size - 1) / block_size);
    const uint64_t work4 = count >= 4 ? (count >> 2) : count;
    const unsigned blocks4 = grid_size((work4 + block_size - 1) / block_size);
    if (is_quant_dtype(src_dtype)) {
        dequant_block_kernel<<<blocks, block_size, 0, stream>>>(
            src_dtype, dst_dtype, count, static_cast<const uint8_t *>(src), dst);
    } else if (src_dtype == HE_DTYPE_I32 && dst_dtype == HE_DTYPE_I64) {
        cast_int32_int64_kernel<<<blocks, block_size, 0, stream>>>(true, count, src, dst);
    } else if (src_dtype == HE_DTYPE_I64 && dst_dtype == HE_DTYPE_I32) {
        cast_int32_int64_kernel<<<blocks, block_size, 0, stream>>>(false, count, src, dst);
    } else if (src_dtype == HE_DTYPE_F32 && dst_dtype == HE_DTYPE_F16) {
        f32_to_f16_kernel<<<blocks4, block_size, 0, stream>>>(
            count, static_cast<const float *>(src), static_cast<uint16_t *>(dst));
    } else if (src_dtype == HE_DTYPE_F16 && dst_dtype == HE_DTYPE_F32) {
        f16_to_f32_kernel<<<blocks4, block_size, 0, stream>>>(
            count, static_cast<const uint16_t *>(src), static_cast<float *>(dst));
    } else if (src_dtype == HE_DTYPE_F32 && dst_dtype == HE_DTYPE_BF16) {
        f32_to_bf16_kernel<<<blocks4, block_size, 0, stream>>>(
            count, static_cast<const float *>(src), static_cast<uint16_t *>(dst));
    } else if (src_dtype == HE_DTYPE_BF16 && dst_dtype == HE_DTYPE_F32) {
        bf16_to_f32_kernel<<<blocks4, block_size, 0, stream>>>(
            count, static_cast<const uint16_t *>(src), static_cast<float *>(dst));
    } else if (src_dtype == HE_DTYPE_F32 && dst_dtype == HE_DTYPE_F8_E4M3) {
        f32_to_f8_e4m3_kernel<<<blocks4, block_size, 0, stream>>>(
            count, static_cast<const float *>(src), static_cast<uint8_t *>(dst));
    } else if (src_dtype == HE_DTYPE_F8_E4M3 && dst_dtype == HE_DTYPE_F32) {
        f8_e4m3_to_f32_kernel<<<blocks4, block_size, 0, stream>>>(
            count, static_cast<const uint8_t *>(src), static_cast<float *>(dst));
    } else if (src_dtype == HE_DTYPE_F32 && dst_dtype == HE_DTYPE_F8_E5M2) {
        f32_to_f8_e5m2_kernel<<<blocks4, block_size, 0, stream>>>(
            count, static_cast<const float *>(src), static_cast<uint8_t *>(dst));
    } else if (src_dtype == HE_DTYPE_F8_E5M2 && dst_dtype == HE_DTYPE_F32) {
        f8_e5m2_to_f32_kernel<<<blocks4, block_size, 0, stream>>>(
            count, static_cast<const uint8_t *>(src), static_cast<float *>(dst));
    } else if (src_dtype == HE_DTYPE_F64 || dst_dtype == HE_DTYPE_F64 ||
               src_dtype == HE_DTYPE_I64 || dst_dtype == HE_DTYPE_I64 ||
               src_dtype == HE_DTYPE_U64 || dst_dtype == HE_DTYPE_U64 ||
               src_dtype == HE_DTYPE_I32 || dst_dtype == HE_DTYPE_I32 ||
               src_dtype == HE_DTYPE_U32 || dst_dtype == HE_DTYPE_U32 ||
               src_dtype == HE_DTYPE_I16 || dst_dtype == HE_DTYPE_I16 ||
               src_dtype == HE_DTYPE_U16 || dst_dtype == HE_DTYPE_U16 ||
               (is_int_dtype(src_dtype) && is_int_dtype(dst_dtype))) {
        cast_exact_64_kernel<<<blocks, block_size, 0, stream>>>(src_dtype, dst_dtype, count, src, dst);
    } else {
        cast_scalar_kernel<<<blocks, block_size, 0, stream>>>(src_dtype, dst_dtype, count, src, dst);
    }
    return status(cudaGetLastError());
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
    if (M >= 128 && C_out >= 32) {
        const dim3 grid(grid_size((C_out + 63u) / 64u), grid_size((M + 127u) / 128u));
        implicit_gemm_conv2d_128x64_kernel<<<grid, block, 0, stream>>>(
            B, H, W, C_in, out_h, out_w, C_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, weight, bias, out);
        return;
    }
    if (M >= 32 || C_out >= 32) {
        const dim3 grid(grid_size((C_out + 63u) / 64u), grid_size((M + 63u) / 64u));
        implicit_gemm_conv2d_64x64_kernel<<<grid, block, 0, stream>>>(
            B, H, W, C_in, out_h, out_w, C_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, x, weight, bias, out);
        return;
    }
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
