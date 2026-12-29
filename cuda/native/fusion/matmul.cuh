// CUDA fusion passes for autotuned cuBLASLt matmul epilogues and Q/K/V bias+permute.
#pragma once

#include "state.cuh"

namespace heme {

// Autotuned multi-stream cuBLASLt Matmul (with optional zero-copy TransA/TransB,
// batched A^T@B + batch-sum contraction, matmul+transpose fusion, and BIAS/RELU_BIAS epilogues).
inline bool try_fuse_matmul(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (s.op != HE_MATMUL) return false;

    const uint64_t raw_a = st.eff_a[i];
    const uint64_t raw_b = st.eff_b[i];
    const bool trans_a = st.elide_transpose[raw_a] != 0;
    const bool trans_b = st.elide_transpose[raw_b] != 0;
    const uint64_t a_slot = trans_a ? st.eff_a[raw_a] : raw_a;
    const uint64_t b_slot = trans_b ? st.eff_a[raw_b] : raw_b;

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

        // Pattern A: sum_{b=0..B-1}(A[b]^T @ B[b]) == flat(A)^T @ flat(B) (4x per Transformer block!).
        if (st.elide_dead && eff_B > 1 && layout == BatchLayout::Paired && trans_a && !trans_b &&
            batches <= static_cast<uint64_t>(INT_MAX) / K) {
            const uint64_t n1 = st.next_op(i + 1);
            if (n1 < st.count) {
                const auto &s1 = st.slots[n1].spec;
                const int flat_K = static_cast<int>(batches * K);
                if (s1.op == HE_SUM && st.eff_a[n1] == i &&
                    s1.count == dst_size && s1.cols == batches && s1.inner == dst_size &&
                    st.dead_after(i, n1) &&
                    st.lt->supports_gemm(eff_M, eff_N, flat_K, 1, true, false, LT_EPI_NONE, nullptr)) {
                    st.elided_slots[i] = 1;
                    FusedTask task;
                    st.add_read(task, a_slot);
                    st.add_read(task, b_slot);
                    task.writes = {i, n1};
                    CublasLtEngine *lt = st.lt;
                    const float *pa = st.slots[a_slot].data;
                    const float *pb = st.slots[b_slot].data;
                    float *out = st.slots[n1].data;
                    task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                        return lt->run_gemm(stream, st_idx, eff_M, eff_N, flat_K, 1,
                                            true, false, LT_EPI_NONE, pa, pb, nullptr, out);
                    };
                    st.emit(std::move(task));
                    i = n1 + 1;
                    return true;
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
                if (match_transpose_spec(st.slots[n1].spec, tb, tr, tc) &&
                    st.eff_a[n1] == i && tb == batches && tr == N && tc == M &&
                    st.dead_after(i, n1) &&
                    st.lt->supports_gemm(eff_N, eff_M, eff_K, eff_B, new_ta, new_tb, LT_EPI_NONE, nullptr)) {
                    st.elided_slots[i] = 1;
                    FusedTask task;
                    st.add_read(task, a_slot);
                    st.add_read(task, b_slot);
                    task.writes = {i, n1};
                    CublasLtEngine *lt = st.lt;
                    const float *pa = st.slots[a_slot].data;
                    const float *pb = st.slots[b_slot].data;
                    float *out = st.slots[n1].data;
                    task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                        return lt->run_gemm(stream, st_idx, eff_N, eff_M, eff_K, eff_B,
                                            new_ta, new_tb, LT_EPI_NONE, pb, pa, nullptr, out);
                    };
                    st.emit(std::move(task));
                    i = n1 + 1;
                    return true;
                }
            }
        }

        // Pattern C: When raw matmul output is dead, fuse RowBias (+ optional ReLU / GELU / SiLU)!
        if (st.elide_dead && eff_B == 1) {
            const uint64_t n1 = st.next_op(i + 1);
            if (n1 < st.count && is_row_bcast_2d(st.slots[n1].spec, HE_ADD, uint64_t(eff_M), N) &&
                st.eff_a[n1] == i) {
                const uint64_t bias_slot = st.eff_b[n1];
                const float *pbias = st.slots[bias_slot].data;
                const uint64_t n2 = st.next_op(n1 + 1);
                const uint64_t total_out = uint64_t(eff_M) * N;
                if (n2 < st.count && is_flat_unary_op(st.slots[n2].spec, HE_RELU, total_out) &&
                    st.eff_a[n2] == n1 &&
                    st.dead_after(i, n2) && st.dead_after(n1, n2) &&
                    st.lt->supports_epilogue(eff_M, eff_N, eff_K, trans_a, trans_b, LT_EPI_RELU_BIAS, pbias)) {
                    st.elided_slots[i] = 1;
                    st.elided_slots[n1] = 1;
                    FusedTask task;
                    st.add_read(task, a_slot);
                    st.add_read(task, b_slot);
                    st.add_read(task, bias_slot);
                    task.writes = {i, n1, n2};
                    CublasLtEngine *lt = st.lt;
                    const float *pa = st.slots[a_slot].data;
                    const float *pb = st.slots[b_slot].data;
                    float *out = st.slots[n2].data;
                    task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                        return lt->run_gemm(stream, st_idx, eff_M, eff_N, eff_K, 1,
                                            trans_a, trans_b, LT_EPI_RELU_BIAS, pa, pb, pbias, out);
                    };
                    st.emit(std::move(task));
                    i = n2 + 1;
                    return true;
                }
                if (n2 < st.count && is_flat_unary_op(st.slots[n2].spec, HE_GELU, total_out) &&
                    st.eff_a[n2] == n1 &&
                    st.dead_after(i, n2) && st.dead_after(n1, n2)) {
                    if (st.lt->allows_approx_gelu() &&
                        st.lt->supports_epilogue(eff_M, eff_N, eff_K, trans_a, trans_b,
                                                 LT_EPI_GELU_BIAS, pbias)) {
                        st.elided_slots[i] = 1;
                        st.elided_slots[n1] = 1;
                        FusedTask task;
                        st.add_read(task, a_slot);
                        st.add_read(task, b_slot);
                        st.add_read(task, bias_slot);
                        task.writes = {i, n1, n2};
                        CublasLtEngine *lt = st.lt;
                        const float *pa = st.slots[a_slot].data;
                        const float *pb = st.slots[b_slot].data;
                        float *out = st.slots[n2].data;
                        task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                            return lt->run_gemm(stream, st_idx, eff_M, eff_N, eff_K, 1,
                                                trans_a, trans_b, LT_EPI_GELU_BIAS, pa, pb, pbias, out);
                        };
                        st.emit(std::move(task));
                        i = n2 + 1;
                        return true;
                    }
                    if ((N & 3) == 0 && aligned16(st.slots[i].data) &&
                        aligned16(pbias) && aligned16(st.slots[n2].data)) {
                        st.elided_slots[n1] = 1;
                        FusedTask task;
                        st.add_read(task, a_slot);
                        st.add_read(task, b_slot);
                        st.add_read(task, bias_slot);
                        task.writes = {i, n1, n2};
                        task.stream0_only =
                            !st.lt->supports_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                                  LT_EPI_NONE, nullptr);
                        CublasLtEngine *lt = st.lt;
                        cublasHandle_t blas = st.blas;
                        const HemeSpec spec_copy = s;
                        const float *pa = st.slots[a_slot].data;
                        const float *pb = st.slots[b_slot].data;
                        float *mm_out = st.slots[i].data;
                        float *out = st.slots[n2].data;
                        const uint64_t rows_u = uint64_t(eff_M), quads_u = N >> 2;
                        task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                            int rc = lt->run_gemm(stream, st_idx, eff_M, eff_N, eff_K, 1,
                                                  trans_a, trans_b, LT_EPI_NONE, pa, pb, nullptr, mm_out);
                            if (rc != HE_OK) {
                                if (st_idx != 0) return HE_BLAS;
                                rc = matmul(blas, spec_copy, pa, pb, mm_out, trans_a, trans_b);
                                if (rc != HE_OK) return rc;
                            }
                            dim3 grid, block;
                            make_grid2d(rows_u, quads_u, grid, block, 4);
                            bias_gelu_vec4_kernel<<<grid, block, 0, stream>>>(
                                rows_u, quads_u, mm_out, pbias, nullptr, out);
                            return status(cudaGetLastError());
                        };
                        st.emit(std::move(task));
                        i = n2 + 1;
                        return true;
                    }
                }
                if (n2 < st.count && is_flat_unary_op(st.slots[n2].spec, HE_SILU, total_out) &&
                    st.eff_a[n2] == n1 &&
                    st.dead_after(n1, n2) && (N & 3) == 0 &&
                    aligned16(st.slots[i].data) && aligned16(pbias) && aligned16(st.slots[n2].data)) {
                    st.elided_slots[n1] = 1;
                    FusedTask task;
                    st.add_read(task, a_slot);
                    st.add_read(task, b_slot);
                    st.add_read(task, bias_slot);
                    task.writes = {i, n1, n2};
                    task.stream0_only =
                        !st.lt->supports_gemm(eff_M, eff_N, eff_K, 1, trans_a, trans_b,
                                              LT_EPI_NONE, nullptr);
                    CublasLtEngine *lt = st.lt;
                    cublasHandle_t blas = st.blas;
                    const HemeSpec spec_copy = s;
                    const float *pa = st.slots[a_slot].data;
                    const float *pb = st.slots[b_slot].data;
                    float *mm_out = st.slots[i].data;
                    float *out = st.slots[n2].data;
                    const uint64_t rows_u = uint64_t(eff_M), quads_u = N >> 2;
                    task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                        int rc = lt->run_gemm(stream, st_idx, eff_M, eff_N, eff_K, 1,
                                              trans_a, trans_b, LT_EPI_NONE, pa, pb, nullptr, mm_out);
                        if (rc != HE_OK) {
                            if (st_idx != 0) return HE_BLAS;
                            rc = matmul(blas, spec_copy, pa, pb, mm_out, trans_a, trans_b);
                            if (rc != HE_OK) return rc;
                        }
                        dim3 grid, block;
                        make_grid2d(rows_u, quads_u, grid, block, 4);
                        bias_silu_vec4_kernel<<<grid, block, 0, stream>>>(
                            rows_u, quads_u, mm_out, pbias, nullptr, out);
                        return status(cudaGetLastError());
                    };
                    st.emit(std::move(task));
                    i = n2 + 1;
                    return true;
                }
                if (st.dead_after(i, n1) &&
                    st.lt->supports_epilogue(eff_M, eff_N, eff_K, trans_a, trans_b, LT_EPI_BIAS, pbias)) {
                    st.elided_slots[i] = 1;
                    FusedTask task;
                    st.add_read(task, a_slot);
                    st.add_read(task, b_slot);
                    st.add_read(task, bias_slot);
                    task.writes = {i, n1};
                    CublasLtEngine *lt = st.lt;
                    const float *pa = st.slots[a_slot].data;
                    const float *pb = st.slots[b_slot].data;
                    float *out = st.slots[n1].data;
                    task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
                        return lt->run_gemm(stream, st_idx, eff_M, eff_N, eff_K, 1,
                                            trans_a, trans_b, LT_EPI_BIAS, pa, pb, pbias, out);
                    };
                    st.emit(std::move(task));
                    i = n1 + 1;
                    return true;
                }
            }
        }

        // Plain autotuned multi-stream cuBLASLt GEMM (with optional TransA / TransB).
        FusedTask task;
        st.add_read(task, a_slot);
        st.add_read(task, b_slot);
        task.writes = {i};
        task.stream0_only =
            !st.lt->supports_gemm(eff_M, eff_N, eff_K, eff_B, trans_a, trans_b,
                                  LT_EPI_NONE, nullptr);
        CublasLtEngine *lt = st.lt;
        cublasHandle_t blas = st.blas;
        const HemeSpec spec_copy = s;
        const float *pa = st.slots[a_slot].data;
        const float *pb = st.slots[b_slot].data;
        float *out = st.slots[i].data;
        task.run = [=](cudaStream_t stream, unsigned st_idx) -> int {
            const int rc = lt->run_gemm(stream, st_idx, eff_M, eff_N, eff_K, eff_B,
                                        trans_a, trans_b, LT_EPI_NONE, pa, pb, nullptr, out);
            if (rc == HE_OK) return HE_OK;
            if (st_idx == 0) return matmul(blas, spec_copy, pa, pb, out, trans_a, trans_b);
            return HE_BLAS;
        };
        st.emit(std::move(task));
        i = i + 1;
        return true;
    }

    // Irregular broadcast fallback: cuBLAS on stream 0.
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
