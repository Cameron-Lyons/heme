// CUDA fusion passes for autotuned cuBLASLt matmul epilogues (native F32/F16/BF16/FP8,
// TransA/TransB, BIAS, RELU, GELU, RELU_BIAS, GELU_BIAS, Residual beta=1, BGRADA)
// and Q/K/V bias+permute.
#pragma once

#include "state.cuh"

namespace heme {

// Autotuned multi-stream cuBLASLt Matmul (F32, F16, BF16, FP8) with zero-copy TransA/TransB,
// batched A^T@B + batch-sum contraction, matmul+transpose fusion, bias/ReLU/GELU/SiLU/residual
// epilogues, and optional Linear backward dW + dBias (`BGRADA`) fusion.
inline bool try_fuse_matmul(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (s.op != HE_MATMUL) return false;

    const uint64_t raw_a = st.eff_a[i];
    const uint64_t raw_b = st.eff_b[i];
    const bool trans_a = st.elide_transpose[raw_a] != 0;
    const bool trans_b = st.elide_transpose[raw_b] != 0;
    const uint64_t a_slot = trans_a ? st.eff_a[raw_a] : raw_a;
    const uint64_t b_slot = trans_b ? st.eff_a[raw_b] : raw_b;

    const uint32_t a_dt = st.slots[a_slot].dtype;
    const uint32_t b_dt = st.slots[b_slot].dtype;
    const uint32_t out_dt = st.slots[i].dtype;
    if (is_exact_matmul(a_dt, b_dt, out_dt)) return false;
    const bool all_f32 = (a_dt == HE_DTYPE_F32 && b_dt == HE_DTYPE_F32 && out_dt == HE_DTYPE_F32);

    const uint64_t M = s.rows, N = s.cols, K = s.inner;
    const uint64_t dst_size = M * N;
    const uint64_t batches = s.count / dst_size;
    const auto layout = batches == 1 ? BatchLayout::Paired : batch_layout(s);

    const bool flat_shared = (batches > 1 && layout == BatchLayout::SharedRight && !trans_a &&
                              batches <= static_cast<uint64_t>(INT_MAX) / M);
    const bool can_lt = st.lt != nullptr &&
                        (batches == 1 || flat_shared ||
                         (layout == BatchLayout::Paired && batches <= static_cast<uint64_t>(INT_MAX)));

    if (can_lt) {
        const int eff_M = static_cast<int>(flat_shared ? batches * M : M);
        const int eff_N = static_cast<int>(N);
        const int eff_K = static_cast<int>(K);
        const int eff_B = static_cast<int>(flat_shared ? 1 : batches);
        const void *pa = st.slots[a_slot].raw();
        const void *pb = st.slots[b_slot].raw();
        CublasLtEngine *lt = st.lt;

        auto emit_lt_gemm = [&](int m, int n, int k, int b, bool ta, bool tb, LtEpilogue epi,
                                uint32_t adt, uint32_t bdt, uint32_t odt, uint32_t bias_dt,
                                const void *lhs, const void *rhs, const void *bias,
                                uint64_t bias_slot, bool add_c, const void *c_ptr,
                                uint64_t c_slot, std::initializer_list<uint64_t> writes,
                                uint64_t out_slot, uint64_t next_i) {
            for (uint64_t w : writes) {
                if (w != out_slot) st.elided_slots[w] = 1;
            }
            FusedTask task;
            st.add_read(task, a_slot);
            st.add_read(task, b_slot);
            if (epi == LT_EPI_BIAS || epi == LT_EPI_RELU_BIAS || epi == LT_EPI_GELU_BIAS) {
                st.add_read(task, bias_slot);
            }
            if (add_c) st.add_read(task, c_slot);
            task.writes.assign(writes.begin(), writes.end());
            void *out = st.slots[out_slot].raw();
            task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                return lt->run_gemm_typed(stream, st_idx, m, n, k, b, ta, tb, epi,
                                          adt, bdt, odt, lhs, rhs, bias, out,
                                          c_ptr, add_c, bias_dt);
            };
            st.emit(std::move(task));
            i = next_i;
            return true;
        };

        auto emit_gemm_bias_ext_act = [&](bool is_gelu, uint64_t n1, uint64_t n2,
                                          uint64_t bias_slot, const float *pbias) {
            st.elided_slots[n1] = 1;
            FusedTask task;
            st.add_read(task, a_slot);
            st.add_read(task, b_slot);
            st.add_read(task, bias_slot);
            task.writes = {i, n1, n2};
            task.stream0_only =
                !lt->supports_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b, LT_EPI_NONE, nullptr);
            cublasHandle_t blas = st.blas;
            const HemeSpec spec_copy = s;
            const float *pa_f = static_cast<const float *>(pa);
            const float *pb_f = static_cast<const float *>(pb);
            float *mm_out = st.slots[i].data;
            float *out = st.slots[n2].data;
            const uint64_t rows_u = uint64_t(eff_M), quads_u = N >> 2;
            task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                int rc = lt->run_gemm(stream, st_idx, eff_M, eff_N, eff_K, 1,
                                      trans_a, trans_b, LT_EPI_NONE, pa_f, pb_f, nullptr, mm_out);
                if (rc != HE_OK) {
                    if (st_idx != 0) return HE_BLAS;
                    rc = matmul(blas, spec_copy, pa_f, pb_f, mm_out, trans_a, trans_b);
                    if (rc != HE_OK) return rc;
                }
                dim3 grid, block;
                make_grid2d(rows_u, quads_u, grid, block, 4);
                if (is_gelu) {
                    bias_gelu_vec4_kernel<<<grid, block, 0, stream>>>(
                        rows_u, quads_u, mm_out, pbias, nullptr, out);
                } else {
                    bias_silu_vec4_kernel<<<grid, block, 0, stream>>>(
                        rows_u, quads_u, mm_out, pbias, nullptr, out);
                }
                return status(cudaGetLastError());
            };
            st.emit(std::move(task));
            i = n2 + 1;
            return true;
        };

        // Pattern A: sum_{b=0..B-1}(A[b]^T @ B[b]) == flat(A)^T @ flat(B) (4x per Transformer block!).
        if (st.elide_dead && eff_B > 1 && layout == BatchLayout::Paired && trans_a && !trans_b &&
            batches <= static_cast<uint64_t>(INT_MAX) / K) {
            const uint64_t n1 = st.next_op(i + 1);
            if (n1 < st.count) {
                const auto &s1 = st.slots[n1].spec;
                const uint32_t o1_dt = st.slots[n1].dtype;
                const int flat_K = static_cast<int>(batches * K);
                if (s1.op == HE_SUM && st.eff_a[n1] == i && o1_dt == out_dt &&
                    s1.count == dst_size && s1.cols == batches && s1.inner == dst_size &&
                    st.dead_after(i, n1) &&
                    lt->supports_gemm_typed(eff_M, eff_N, flat_K, 1, true, false,
                                            LT_EPI_NONE, nullptr, a_dt, b_dt, o1_dt)) {
                    return emit_lt_gemm(eff_M, eff_N, flat_K, 1, true, false, LT_EPI_NONE,
                                        a_dt, b_dt, o1_dt, HE_DTYPE_F32,
                                        pa, pb, nullptr, 0, false, nullptr, 0,
                                        {i, n1}, n1, n1 + 1);
                }
            }
        }

        // Pattern B: transpose(opA(A) @ opB(B)) == (!opB)(B) @ (!opA)(A) (e.g. d_K = (Q^T @ dS)^T).
        if (st.elide_dead && !flat_shared) {
            const uint64_t n1 = st.next_op(i + 1);
            if (n1 < st.count) {
                uint64_t tb = 0, tr = 0, tc = 0;
                const bool new_ta = !trans_b;
                const bool new_tb = !trans_a;
                const uint32_t o1_dt = st.slots[n1].dtype;
                if (match_transpose_spec(st.slots[n1].spec, tb, tr, tc) &&
                    st.eff_a[n1] == i && o1_dt == out_dt &&
                    tb == batches && tr == N && tc == M &&
                    st.dead_after(i, n1) &&
                    lt->supports_gemm_typed(eff_N, eff_M, eff_K, eff_B, new_ta, new_tb,
                                            LT_EPI_NONE, nullptr, b_dt, a_dt, o1_dt)) {
                    return emit_lt_gemm(eff_N, eff_M, eff_K, eff_B, new_ta, new_tb, LT_EPI_NONE,
                                        b_dt, a_dt, o1_dt, HE_DTYPE_F32,
                                        pb, pa, nullptr, 0, false, nullptr, 0,
                                        {i, n1}, n1, n1 + 1);
                }
            }
        }

        // Pattern C: When raw matmul output is dead, fuse Bias / ReLU / GELU / SiLU / Residual!
        if (st.elide_dead && eff_B == 1) {
            const uint64_t n1 = st.next_op(i + 1);
            const uint64_t total_out = uint64_t(eff_M) * N;

            // C1: Matmul -> RowBias -> [Residual | ReLU | GELU | SiLU]
            if (n1 < st.count && is_row_bcast_2d(st.slots[n1].spec, HE_ADD, uint64_t(eff_M), N) &&
                st.eff_a[n1] == i && st.eff_b[n1] != i && st.slots[n1].dtype == out_dt) {
                const uint64_t bias_slot = st.eff_b[n1];
                const uint32_t bias_dt = st.slots[bias_slot].dtype;
                const void *pbias = st.slots[bias_slot].raw();
                const uint64_t n2 = st.next_op(n1 + 1);

                // Matmul + Bias + Residual (out = A @ B + bias + res)
                if (n2 < st.count && is_flat_op(st.slots[n2].spec, HE_ADD, total_out) &&
                    st.slots[n2].dtype == out_dt &&
                    (st.eff_a[n2] == n1 || st.eff_b[n2] == n1) &&
                    st.dead_after(i, n2) && st.dead_after(n1, n2)) {
                    const uint64_t res_slot = (st.eff_a[n2] == n1) ? st.eff_b[n2] : st.eff_a[n2];
                    if (res_slot != n1 && res_slot != i && st.slots[res_slot].dtype == out_dt &&
                        st.slots[res_slot].raw() != st.slots[n2].raw() &&
                        lt->supports_gemm_typed(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                                LT_EPI_BIAS, pbias, a_dt, b_dt, out_dt,
                                                true, bias_dt)) {
                        return emit_lt_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b, LT_EPI_BIAS,
                                            a_dt, b_dt, out_dt, bias_dt,
                                            pa, pb, pbias, bias_slot, true,
                                            st.slots[res_slot].raw(), res_slot,
                                            {i, n1, n2}, n2, n2 + 1);
                    }
                }
                // Matmul + Bias + ReLU
                if (n2 < st.count && is_flat_op(st.slots[n2].spec, HE_RELU, total_out) &&
                    st.eff_a[n2] == n1 && st.slots[n2].dtype == out_dt &&
                    st.dead_after(i, n2) && st.dead_after(n1, n2) &&
                    lt->supports_gemm_typed(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                            LT_EPI_RELU_BIAS, pbias, a_dt, b_dt, out_dt,
                                            false, bias_dt)) {
                    return emit_lt_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b, LT_EPI_RELU_BIAS,
                                        a_dt, b_dt, out_dt, bias_dt,
                                        pa, pb, pbias, bias_slot, false, nullptr, 0,
                                        {i, n1, n2}, n2, n2 + 1);
                }
                // Matmul + Bias + GELU
                if (n2 < st.count && is_flat_op(st.slots[n2].spec, HE_GELU, total_out) &&
                    st.eff_a[n2] == n1 && st.slots[n2].dtype == out_dt &&
                    st.dead_after(i, n2) && st.dead_after(n1, n2)) {
                    if (lt->allows_approx_gelu() &&
                        lt->supports_gemm_typed(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                                LT_EPI_GELU_BIAS, pbias, a_dt, b_dt, out_dt,
                                                false, bias_dt)) {
                        return emit_lt_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                            LT_EPI_GELU_BIAS, a_dt, b_dt, out_dt, bias_dt,
                                            pa, pb, pbias, bias_slot, false, nullptr, 0,
                                            {i, n1, n2}, n2, n2 + 1);
                    }
                    if (all_f32 && bias_dt == HE_DTYPE_F32 && (N & 3) == 0 &&
                        aligned16(st.slots[i].data) &&
                        aligned16(pbias) && aligned16(st.slots[n2].data)) {
                        return emit_gemm_bias_ext_act(true, n1, n2, bias_slot,
                                                      static_cast<const float *>(pbias));
                    }
                }
                // Matmul + Bias + SiLU (F32)
                if (all_f32 && bias_dt == HE_DTYPE_F32 &&
                    n2 < st.count && is_flat_op(st.slots[n2].spec, HE_SILU, total_out) &&
                    st.eff_a[n2] == n1 && st.slots[n2].dtype == HE_DTYPE_F32 &&
                    st.dead_after(n1, n2) && (N & 3) == 0 &&
                    aligned16(st.slots[i].data) && aligned16(pbias) &&
                    aligned16(st.slots[n2].data)) {
                    return emit_gemm_bias_ext_act(false, n1, n2, bias_slot,
                                                  static_cast<const float *>(pbias));
                }
                // Matmul + Bias
                if (st.dead_after(i, n1) &&
                    lt->supports_gemm_typed(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                            LT_EPI_BIAS, pbias, a_dt, b_dt, out_dt,
                                            false, bias_dt)) {
                    return emit_lt_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b, LT_EPI_BIAS,
                                        a_dt, b_dt, out_dt, bias_dt,
                                        pa, pb, pbias, bias_slot, false, nullptr, 0,
                                        {i, n1}, n1, n1 + 1);
                }
            }

            // C2: Biasless Matmul -> Residual (`out = A @ B + res` or `res + A @ B`)
            if (n1 < st.count && is_flat_op(st.slots[n1].spec, HE_ADD, total_out) &&
                st.slots[n1].dtype == out_dt &&
                (st.eff_a[n1] == i || st.eff_b[n1] == i) &&
                st.dead_after(i, n1)) {
                const uint64_t res_slot = (st.eff_a[n1] == i) ? st.eff_b[n1] : st.eff_a[n1];
                if (res_slot != i && st.slots[res_slot].dtype == out_dt &&
                    st.slots[res_slot].raw() != st.slots[n1].raw() &&
                    lt->supports_gemm_typed(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                            LT_EPI_NONE, nullptr, a_dt, b_dt, out_dt, true)) {
                    return emit_lt_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b, LT_EPI_NONE,
                                        a_dt, b_dt, out_dt, HE_DTYPE_F32,
                                        pa, pb, nullptr, 0, true,
                                        st.slots[res_slot].raw(), res_slot,
                                        {i, n1}, n1, n1 + 1);
                }
            }

            // C3: Biasless Matmul -> ReLU
            if (n1 < st.count && is_flat_op(st.slots[n1].spec, HE_RELU, total_out) &&
                st.eff_a[n1] == i && st.slots[n1].dtype == out_dt &&
                st.dead_after(i, n1) &&
                lt->supports_gemm_typed(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                        LT_EPI_RELU, nullptr, a_dt, b_dt, out_dt)) {
                return emit_lt_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b, LT_EPI_RELU,
                                    a_dt, b_dt, out_dt, HE_DTYPE_F32,
                                    pa, pb, nullptr, 0, false, nullptr, 0,
                                    {i, n1}, n1, n1 + 1);
            }

            // C4: Biasless Matmul -> GELU (non-pedantic fast GELU epilogue)
            if (n1 < st.count && is_flat_op(st.slots[n1].spec, HE_GELU, total_out) &&
                st.eff_a[n1] == i && st.slots[n1].dtype == out_dt &&
                st.dead_after(i, n1) && lt->allows_approx_gelu() &&
                lt->supports_gemm_typed(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                        LT_EPI_GELU, nullptr, a_dt, b_dt, out_dt)) {
                return emit_lt_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b, LT_EPI_GELU,
                                    a_dt, b_dt, out_dt, HE_DTYPE_F32,
                                    pa, pb, nullptr, 0, false, nullptr, 0,
                                    {i, n1}, n1, n1 + 1);
            }

            // C5: Linear backward dW = X^T @ dy followed by db = sum(dy, axis=0) -> BGRADA!
            if (trans_a && !trans_b && n1 < st.count) {
                const auto &s1 = st.slots[n1].spec;
                const uint32_t db_dt = st.slots[n1].dtype;
                if (s1.op == HE_SUM && st.eff_a[n1] == b_slot &&
                    s1.count == N && s1.cols == K && s1.inner == N &&
                    db_dt == out_dt &&
                    lt->supports_gemm_typed(eff_M, eff_N, eff_K, 1, true, false,
                                            LT_EPI_BGRADA, st.slots[n1].raw(),
                                            a_dt, b_dt, out_dt, false, db_dt)) {
                    FusedTask task;
                    st.add_read(task, a_slot);
                    st.add_read(task, b_slot);
                    task.writes = {i, n1};
                    void *out = st.slots[i].raw();
                    void *db_out = st.slots[n1].raw();
                    task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                        return lt->run_gemm_typed(stream, st_idx, eff_M, eff_N, eff_K, 1,
                                                  true, false, LT_EPI_BGRADA,
                                                  a_dt, b_dt, out_dt, pa, pb, db_out, out,
                                                  nullptr, false, db_dt);
                    };
                    st.emit(std::move(task));
                    i = n1 + 1;
                    return true;
                }
            }
        }

        // Plain autotuned multi-stream cuBLASLt GEMM (with optional TransA / TransB, F32/F16/BF16/FP8).
        FusedTask task;
        st.add_read(task, a_slot);
        st.add_read(task, b_slot);
        task.writes = {i};
        task.stream0_only =
            !lt->supports_gemm_typed(eff_M, eff_N, eff_K, eff_B, trans_a, trans_b,
                                     LT_EPI_NONE, nullptr, a_dt, b_dt, out_dt);
        cublasHandle_t blas = st.blas;
        const HemeSpec spec_copy = s;
        void *out = st.slots[i].raw();
        task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
            const int rc = lt->run_gemm_typed(stream, st_idx, eff_M, eff_N, eff_K, eff_B,
                                              trans_a, trans_b, LT_EPI_NONE,
                                              a_dt, b_dt, out_dt, pa, pb, nullptr, out);
            if (rc == HE_OK) return HE_OK;
            if (all_f32 && st_idx == 0) {
                return matmul(blas, spec_copy, static_cast<const float *>(pa),
                              static_cast<const float *>(pb), static_cast<float *>(out),
                              trans_a, trans_b);
            }
            return HE_BLAS;
        };
        st.emit(std::move(task));
        i = i + 1;
        return true;
    }

    if (!all_f32) return false;

    // Irregular broadcast fallback: cuBLAS on stream 0 (F32).
    FusedTask task;
    st.add_read(task, a_slot);
    st.add_read(task, b_slot);
    task.writes = {i};
    task.stream0_only = true;
    const HemeSpec spec_copy = s;
    const float *pa = st.slots[a_slot].data;
    const float *pb = st.slots[b_slot].data;
    float *out = st.slots[i].data;
    cublasHandle_t blas = st.blas;
    task.run = [=](cudaStream_t, unsigned) {
        return matmul(blas, spec_copy, pa, pb, out, trans_a, trans_b);
    };
    st.emit(std::move(task));
    i = i + 1;
    return true;
}

// Fuse row bias + [0, 2, 1, 3] permute (Q/K/V projection bias + head split).
inline bool try_fuse_bias_permute_0213(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    if (!match_permute_0213_spec(st.slots[n1].spec, d0, d1, d2, d3)) return false;
    if (st.eff_a[n1] != i || (d3 & 3) != 0) return false;
    if (!is_row_bcast_2d(s0, HE_ADD, d0 * d2, d1 * d3)) return false;

    const uint64_t x_slot = st.eff_a[i];
    const uint64_t b_slot = st.eff_b[i];
    const float *px = st.slots[x_slot].data;
    const float *pb = st.slots[b_slot].data;
    float *ob = st.dead_after(i, n1) ? nullptr : st.slots[i].data;
    float *op = st.slots[n1].data;
    if (!aligned16(px) || !aligned16(pb) || !aligned16(op) || (ob && !aligned16(ob))) return false;
    st.elide_if_dead(i, n1);

    FusedTask task;
    st.add_read(task, x_slot);
    st.add_read(task, b_slot);
    task.writes = {i, n1};
    const uint64_t q3 = d3 >> 2;
    task.run = [=](cudaStream_t stream, unsigned) {
        launch_bias_permute_0213_vec4(stream, d0, d1, d2, q3, px, pb, ob, op);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n1 + 1;
    return true;
}

} // namespace heme
