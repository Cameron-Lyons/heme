// Umbrella header and ordered pass dispatcher for CUDA schedule fusion.
#pragma once

#include "fusion/predicates.cuh"
#include "fusion/state.cuh"
#include "fusion/layers.cuh"
#include "fusion/matmul.cuh"
#include "fusion/ops.cuh"
#include "fusion/optimizers.cuh"
#include "fusion/mlp2.cuh"

namespace heme {

inline bool try_fuse_next(ScheduleState &st, uint64_t &i) {
    return try_fuse_flash_attn_fwd(st, i) ||
           try_fuse_flash_attn_bwd(st, i) ||
           try_fuse_implicit_gemm_conv2d(st, i) ||
           try_fuse_residual_layernorm(st, i) ||
           try_fuse_residual_rmsnorm(st, i) ||
           try_fuse_layernorm_full(st, i) ||
           try_fuse_layernorm_bwd(st, i) ||
           try_fuse_rmsnorm_full(st, i) ||
           try_fuse_rmsnorm_bwd(st, i) ||
           try_fuse_cross_entropy_rows(st, i) ||
           try_fuse_scale_mask_softmax(st, i) ||
           try_fuse_softmax(st, i) ||
           try_fuse_softmax_bwd(st, i) ||
           try_fuse_matmul(st, i) ||
           try_fuse_glu(st, i) ||
           try_fuse_bias_permute_0213(st, i) ||
           try_fuse_mse_fwd_bwd(st, i) ||
           try_fuse_relu_bwd(st, i) ||
           try_fuse_adam_multi(st, i) ||
           try_fuse_amsgrad_step(st, i) ||
           try_fuse_rmsprop_step(st, i) ||
           try_fuse_adagrad_step(st, i) ||
           try_fuse_lion_step(st, i) ||
           try_fuse_chained_reduce(st, i) ||
           try_fuse_norm_affine(st, i) ||
           try_fuse_bias_ext_act(st, i) ||
           try_fuse_broadcast_unary(st, i) ||
           try_fuse_scale_add_row(st, i) ||
           try_fuse_scalar_op_fill(st, i) ||
           try_fuse_sgd_step(st, i) ||
           try_fuse_flat_pair(st, i);
}

// Per-slot dtype-safe fusion dispatcher for mixed-precision / native FP16/BF16/FP8 and pooled typed schedules.
inline bool try_fuse_typed_next(ScheduleState &st, uint64_t &i) {
    return try_fuse_flash_attn_fwd(st, i) ||
           try_fuse_flash_attn_bwd(st, i) ||
           try_fuse_residual_layernorm(st, i) ||
           try_fuse_residual_rmsnorm(st, i) ||
           try_fuse_layernorm_full(st, i) ||
           try_fuse_layernorm_bwd(st, i) ||
           try_fuse_rmsnorm_full(st, i) ||
           try_fuse_rmsnorm_bwd(st, i) ||
           try_fuse_cross_entropy_rows(st, i) ||
           try_fuse_scale_mask_softmax(st, i) ||
           try_fuse_softmax(st, i) ||
           try_fuse_softmax_bwd(st, i) ||
           try_fuse_matmul(st, i) ||
           try_fuse_glu(st, i) ||
           try_fuse_mse_fwd_bwd(st, i) ||
           try_fuse_relu_bwd(st, i) ||
           try_fuse_bias_ext_act(st, i) ||
           try_fuse_flat_pair(st, i);
}

} // namespace heme
