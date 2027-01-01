// CUDA peephole fusion passes for MSE, ReLU backward, chained reductions, and pointwise ops.
#pragma once

#include "state.cuh"

namespace heme {

// Emit pre-matched SwiGLU (`silu(gate) * up [+ res]`) or GeGLU (`gelu(gate) * up [+ res]`)
// kernel for F32, F16, and BF16 schedules.
inline bool try_fuse_glu(ScheduleState &st, uint64_t &i) {
    const int idx = st.glu_match_idx[i];
    if (idx < 0) return false;
    const GluMatch &gm = st.glu_matches[static_cast<size_t>(idx)];
    const uint64_t count = st.slots[i].spec.count;
    const uint32_t dt = st.slots[i].dtype;
    const bool is_gelu = gm.is_gelu;

    uint64_t end_slot = i;
    bool has_res = false;
    uint64_t res_slot = 0;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 < st.count && is_flat_op(st.slots[n1].spec, HE_ADD, count) &&
        st.slots[n1].dtype == dt && st.dead_after(i, n1)) {
        uint64_t cand_res = 0;
        bool matched_add = false;
        if (st.eff_a[n1] == i) { cand_res = st.eff_b[n1]; matched_add = true; }
        else if (st.eff_b[n1] == i) { cand_res = st.eff_a[n1]; matched_add = true; }
        if (matched_add && cand_res != i && !st.elide_transpose[cand_res] && st.slots[cand_res].dtype == dt) {
            has_res = true;
            res_slot = cand_res;
            end_slot = n1;
            st.elided_slots[i] = 1;
        }
    }

    FusedTask task;
    st.add_read(task, gm.gate_slot);
    st.add_read(task, gm.up_slot);
    if (has_res) st.add_read(task, res_slot);
    task.writes = {gm.act_slot, i};
    if (has_res) task.writes.push_back(end_slot);
    if (dt == HE_DTYPE_F32) {
        const float *pg = st.slots[gm.gate_slot].data;
        const float *pu = st.slots[gm.up_slot].data;
        const float *pr = has_res ? st.slots[res_slot].data : nullptr;
        float *po = st.slots[end_slot].data;
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_gated_glu(stream, count, is_gelu, pg, pu, pr, po);
            return status(cudaGetLastError());
        };
    } else if (dt == HE_DTYPE_F16 || dt == HE_DTYPE_BF16) {
        const bool is_bf16 = (dt == HE_DTYPE_BF16);
        const auto *pg = static_cast<const uint16_t *>(st.slots[gm.gate_slot].raw());
        const auto *pu = static_cast<const uint16_t *>(st.slots[gm.up_slot].raw());
        const auto *pr = has_res ? static_cast<const uint16_t *>(st.slots[res_slot].raw()) : nullptr;
        auto *po = static_cast<uint16_t *>(st.slots[end_slot].raw());
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_gated_glu_half(stream, count, is_bf16, is_gelu, pg, pu, pr, po);
            return status(cudaGetLastError());
        };
    } else {
        return false;
    }
    st.emit(std::move(task));
    i = end_slot + 1;
    return true;
}

// Fuse MSE forward + backward (7 ops -> 1 kernel) during training.
inline bool try_fuse_mse_fwd_bwd(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (n < 2 || !is_flat_op(s0, HE_SUB, n)) return false;

    uint64_t idx[7];
    idx[0] = i;
    for (unsigned k = 1; k < 7; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const auto &s1 = st.slots[idx[1]].spec;
    const auto &s2 = st.slots[idx[2]].spec;
    const auto &s3 = st.slots[idx[3]].spec;
    const auto &s4 = st.slots[idx[4]].spec;
    const auto &s5 = st.slots[idx[5]].spec;
    const auto &s6 = st.slots[idx[6]].spec;

    if (!is_flat_op(s1, HE_SQUARE, n) || st.eff_a[idx[1]] != idx[0]) return false;
    if (s2.op != HE_MEAN || st.eff_a[idx[2]] != idx[1] || s2.count != 1 || s2.cols != n || s2.inner != 1)
        return false;
    if (!is_flat_op(s3, HE_MUL, 1)) return false;
    if (s4.op != HE_GATHER || s4.rank != 1 || s4.left[0] != 0 || st.eff_a[idx[4]] != idx[3] || s4.count != n)
        return false;
    if (!is_flat_op(s5, HE_ADD, n) || st.eff_a[idx[5]] != idx[0] || st.eff_b[idx[5]] != idx[0]) return false;
    if (!is_flat_op(s6, HE_MUL, n) ||
        !((st.eff_a[idx[6]] == idx[4] && st.eff_b[idx[6]] == idx[5]) ||
          (st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[4]))) {
        return false;
    }
    if (!st.dead_after(idx[0], idx[6]) || !st.dead_after(idx[1], idx[6]) ||
        !st.dead_after(idx[3], idx[6]) || !st.dead_after(idx[4], idx[6]) ||
        !st.dead_after(idx[5], idx[6])) {
        return false;
    }

    const uint64_t y_slot = st.eff_a[i], tgt_slot = st.eff_b[i];
    const uint64_t seed_slot = st.eff_a[idx[3]], inv_n_slot = st.eff_b[idx[3]];
    if (st.slots[y_slot].dtype != HE_DTYPE_F32 || st.slots[tgt_slot].dtype != HE_DTYPE_F32 ||
        st.slots[seed_slot].dtype != HE_DTYPE_F32 || st.slots[inv_n_slot].dtype != HE_DTYPE_F32 ||
        st.slots[idx[2]].dtype != HE_DTYPE_F32 || st.slots[idx[6]].dtype != HE_DTYPE_F32) {
        return false;
    }
    const float *py = st.slots[y_slot].data;
    const float *pt = st.slots[tgt_slot].data;
    const float *pseed = st.slots[seed_slot].data;
    const float *pinv = st.slots[inv_n_slot].data;
    float *ploss = st.slots[idx[2]].data;
    float *pdy = st.slots[idx[6]].data;

    FusedTask task;
    st.add_read(task, y_slot);
    st.add_read(task, tgt_slot);
    st.add_read(task, seed_slot);
    st.add_read(task, inv_n_slot);
    for (unsigned k = 0; k < 7; ++k) task.writes.push_back(idx[k]);

    if (n <= 16384) {
        task.run = [=](cudaStream_t stream, unsigned) {
            mse_fwd_bwd_kernel<<<1, block_size, 0, stream>>>(
                n, py, pt, pseed, pinv, ploss, pdy);
            return status(cudaGetLastError());
        };
    } else {
        task.stream0_only = true;
        double *scratch = st.reduce_scratch;
        uint64_t parts = (n + 2047) / 2048;
        if (parts > max_reduce_parts) parts = max_reduce_parts;
        task.run = [=](cudaStream_t stream, unsigned) {
            mse_fwd_bwd_part_kernel<<<static_cast<unsigned>(parts), block_size, 0, stream>>>(
                n, parts, py, pt, pseed, pinv, scratch, pdy);
            HE_TRY(status(cudaGetLastError()));
            reduce_finish_kernel<<<1, block_size, 0, stream>>>(scratch, ploss, parts, n, true);
            return status(cudaGetLastError());
        };
    }
    st.emit(std::move(task));
    i = idx[6] + 1;
    return true;
}

// Fuse ReLU backward: mask = positive(act); dx = dy * mask.
inline bool try_fuse_relu_bwd(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (!is_flat_op(s0, HE_POSITIVE, s0.count)) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    if (!is_flat_op(s1, HE_MUL, s0.count)) return false;
    uint64_t dy_slot = 0;
    if (st.eff_a[n1] == i && st.eff_b[n1] != i) dy_slot = st.eff_b[n1];
    else if (st.eff_b[n1] == i && st.eff_a[n1] != i) dy_slot = st.eff_a[n1];
    else return false;

    const uint64_t act_slot = st.eff_a[i];
    if (st.slots[act_slot].dtype != HE_DTYPE_F32 || st.slots[dy_slot].dtype != HE_DTYPE_F32 ||
        st.slots[i].dtype != HE_DTYPE_F32 || st.slots[n1].dtype != HE_DTYPE_F32) {
        return false;
    }
    const uint64_t n = s0.count;
    const float *pdy = st.slots[dy_slot].data;
    const float *pact = st.slots[act_slot].data;
    float *mask_out = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *dx_out = st.slots[n1].data;

    FusedTask task;
    st.add_read(task, act_slot);
    st.add_read(task, dy_slot);
    task.writes = {i, n1};
    task.run = [=](cudaStream_t stream, unsigned) {
        const uint64_t work = n >= 4 ? (n >> 2) : n;
        const unsigned blocks = grid_size((work + block_size - 1) / block_size);
        relu_bwd_kernel<<<blocks, block_size, 0, stream>>>(n, pdy, pact, mask_out, dx_out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n1 + 1;
    return true;
}

// Fuse consecutive leading-axis Sum/Mean reductions (e.g. Conv2d/Linear d_bias).
inline bool try_fuse_chained_reduce(ScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s0 = st.slots[i].spec;
    if ((s0.op != HE_SUM && s0.op != HE_MEAN) || s0.count != s0.inner) return false;

    std::vector<uint64_t> chain;
    uint64_t total_cols = 0;
    const uint64_t last = collect_leading_reduce_chain(st, i, s0.op, true, chain, total_cols);
    if (chain.size() < 2) return false;
    for (size_t j = 0; j + 1 < chain.size(); ++j) st.elided_slots[chain[j]] = 1;

    HemeSpec merged = st.slots[last].spec;
    merged.a = st.eff_a[i];
    merged.cols = total_cols;
    const uint64_t x_slot = merged.a;
    const float *px = st.slots[x_slot].data;
    float *out = st.slots[last].data;

    FusedTask task;
    st.add_read(task, x_slot);
    task.writes = std::move(chain);
    const bool is_mean = merged.op == HE_MEAN;
    const uint64_t inner = merged.inner;
    if (inner >= 4 && (inner & 3) == 0 && aligned16(px) && aligned16(out)) {
        const uint64_t quads = inner >> 2;
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_reduce_strided_vec4(stream, 1, total_cols, quads, is_mean, px, out);
            return status(cudaGetLastError());
        };
    } else if (inner >= 16) {
        task.run = [=](cudaStream_t stream, unsigned) {
            const dim3 block(32, 8);
            const dim3 grid(grid_size((inner + 31) / 32), 1);
            reduce_strided_2d_kernel<<<grid, block, 0, stream>>>(merged, px, out);
            return status(cudaGetLastError());
        };
    } else {
        task.run = [=](cudaStream_t stream, unsigned) {
            reduce_kernel<<<grid_size(merged.count), row_threads(merged.count, total_cols), 0, stream>>>(
                merged, px, out);
            return status(cudaGetLastError());
        };
    }
    st.emit(std::move(task));
    i = last + 1;
    return true;
}

// Fuse 2D row bias + GELU or SiLU activation (vec4).
inline bool try_fuse_bias_ext_act(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    const uint64_t a_slot = st.eff_a[i];
    const uint64_t b_slot = st.eff_b[i];
    if (!is_row_bcast_vec4(s, HE_ADD, st.slots[a_slot].data, st.slots[b_slot].data, st.slots[i].data)) {
        return false;
    }
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.eff_a[n1] != i || !aligned16(st.slots[n1].data)) {
        return false;
    }
    const uint64_t act_op = st.slots[n1].spec.op;
    if (act_op != HE_GELU && act_op != HE_SILU) return false;
    if (st.slots[a_slot].dtype != HE_DTYPE_F32 || st.slots[b_slot].dtype != HE_DTYPE_F32 ||
        st.slots[i].dtype != HE_DTYPE_F32 || st.slots[n1].dtype != HE_DTYPE_F32) {
        return false;
    }

    const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
    const float *pa = st.slots[a_slot].data;
    const float *pb = st.slots[b_slot].data;
    float *mid = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *out = st.slots[n1].data;

    FusedTask task;
    st.add_read(task, a_slot);
    st.add_read(task, b_slot);
    task.writes = {i, n1};
    task.run = [=](cudaStream_t stream, unsigned) {
        dim3 grid, block;
        make_grid2d(rows, quads, grid, block, 4);
        if (act_op == HE_GELU) {
            bias_gelu_vec4_kernel<<<grid, block, 0, stream>>>(rows, quads, pa, pb, mid, out);
        } else {
            bias_silu_vec4_kernel<<<grid, block, 0, stream>>>(rows, quads, pa, pb, mid, out);
        }
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n1 + 1;
    return true;
}

// Fuse 2D row/col broadcast binary + unary.
inline bool try_fuse_broadcast_unary(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    const uint64_t a_slot = st.eff_a[i];
    const uint64_t b_slot = st.eff_b[i];
    if (s.op < HE_ADD || s.op > HE_DIV || s.rank != 2 ||
        s.left[0] != s.dims[1] || s.left[1] != 1 || (s.dims[1] & 3) != 0 ||
        !aligned16(st.slots[a_slot].data) || !aligned16(st.slots[i].data)) {
        return false;
    }
    const bool row_bc = s.right[0] == 0 && s.right[1] == 1 && aligned16(st.slots[b_slot].data);
    const bool col_bc = s.right[0] == 1 && s.right[1] == 0;
    if (!row_bc && !col_bc) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.slots[n1].spec.op < HE_NEG || st.slots[n1].spec.op > HE_POSITIVE ||
        st.eff_a[n1] != i || !aligned16(st.slots[n1].data)) {
        return false;
    }
    const uint64_t bin_op = s.op, un_op = st.slots[n1].spec.op;
    const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
    const float *pa = st.slots[a_slot].data;
    const float *pb = st.slots[b_slot].data;
    float *mid = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *out = st.slots[n1].data;

    FusedTask task;
    st.add_read(task, a_slot);
    st.add_read(task, b_slot);
    task.writes = {i, n1};
    task.run = [=](cudaStream_t stream, unsigned) {
        dim3 grid, block;
        make_grid2d(rows, quads, grid, block, col_bc ? 1 : 4);
        broadcast2d_unary_vec4_kernel<<<grid, block, 0, stream>>>(
            bin_op, un_op, rows, quads, col_bc, pa, pb, mid, out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n1 + 1;
    return true;
}

// Fuse scalar scale + 2D row add.
inline bool try_fuse_scale_add_row(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    const uint64_t a_slot = st.eff_a[i];
    const uint64_t sc_slot = st.eff_b[i];
    if (s.op != HE_MUL || s.rank != 1 || s.left[0] != 1 || s.right[0] != 0 ||
        !aligned16(st.slots[a_slot].data) || !aligned16(st.slots[i].data)) {
        return false;
    }
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.eff_a[n1] != i) return false;
    const uint64_t row_slot = st.eff_b[n1];
    if (!is_row_bcast_vec4(st.slots[n1].spec, HE_ADD, st.slots[i].data,
                           st.slots[row_slot].data, st.slots[n1].data)) {
        return false;
    }
    const uint64_t rows = st.slots[n1].spec.dims[0], quads = st.slots[n1].spec.dims[1] >> 2;
    const float *pa = st.slots[a_slot].data;
    const float *psc = st.slots[sc_slot].data;
    const float *prow = st.slots[row_slot].data;
    float *os = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *out = st.slots[n1].data;

    FusedTask task;
    st.add_read(task, a_slot);
    st.add_read(task, sc_slot);
    st.add_read(task, row_slot);
    task.writes = {i, n1};
    task.run = [=](cudaStream_t stream, unsigned) {
        dim3 grid, block;
        make_grid2d(rows, quads, grid, block);
        scale_add_row_vec4_kernel<<<grid, block, 0, stream>>>(
            rows, quads, pa, psc, prow, os, out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n1 + 1;
    return true;
}

// Fuse scalar binary op + broadcast fill (e.g. mean backward seed * inv_n -> fill).
inline bool try_fuse_scalar_op_fill(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (s0.op < HE_ADD || s0.op > HE_DIV || s0.count != 1 || s0.rank != 0) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    if (s1.op != HE_GATHER || s1.rank != 1 || s1.left[0] != 0 || st.eff_a[n1] != i) return false;

    const uint64_t a_slot = st.eff_a[i], b_slot = st.eff_b[i];
    const float *pa = st.slots[a_slot].data;
    const float *pb = st.slots[b_slot].data;
    float *sout = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *out = st.slots[n1].data;
    const uint64_t op = s0.op, count = s1.count;

    FusedTask task;
    st.add_read(task, a_slot);
    st.add_read(task, b_slot);
    task.writes = {i, n1};
    task.run = [=](cudaStream_t stream, unsigned) {
        const uint64_t work = count >= 4 ? (count >> 2) : count;
        const unsigned blocks = grid_size((work + block_size - 1) / block_size);
        scalar_op_fill_kernel<<<blocks, block_size, 0, stream>>>(op, count, pa, pb, sout, out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n1 + 1;
    return true;
}

// Fuse consecutive flat elementwise pair when intermediate is dead.
inline bool try_fuse_flat_pair(ScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (n < 16) return false;
    const bool s0_un = (s0.op >= HE_NEG && s0.op <= HE_POSITIVE && s0.rank == 0);
    const bool s0_bin = (s0.op >= HE_ADD && s0.op <= HE_DIV && s0.rank == 0);
    if (!s0_un && !s0_bin) return false;

    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || !st.dead_after(i, n1)) return false;
    const auto &s1 = st.slots[n1].spec;
    if (s1.count != n) return false;

    uint8_t mode = 255;
    uint64_t a_slot = st.eff_a[i], b_slot = 0, c_slot = 0;
    if (s0_bin && s1.op >= HE_NEG && s1.op <= HE_POSITIVE && s1.rank == 0 && st.eff_a[n1] == i) {
        mode = 0;
        b_slot = st.eff_b[i];
    } else if (s0_un && s1.op >= HE_ADD && s1.op <= HE_DIV && s1.rank == 0) {
        if (st.eff_a[n1] == i) { mode = 1; b_slot = st.eff_b[n1]; }
        else if (st.eff_b[n1] == i) { mode = 2; b_slot = st.eff_a[n1]; }
    } else if (s0_bin && s1.op >= HE_ADD && s1.op <= HE_DIV && s1.rank == 0) {
        b_slot = st.eff_b[i];
        if (st.eff_a[n1] == i) { mode = 3; c_slot = st.eff_b[n1]; }
        else if (st.eff_b[n1] == i) { mode = 4; c_slot = st.eff_a[n1]; }
    } else if (s0_bin && is_right_scalar_op(s1, s1.op, n) && s1.op >= HE_ADD && s1.op <= HE_DIV &&
               st.eff_a[n1] == i) {
        mode = 5;
        b_slot = st.eff_b[i];
        c_slot = st.eff_b[n1];
    }
    if (mode == 255 || b_slot == i || c_slot == i) return false;
    if (st.slots[a_slot].dtype != HE_DTYPE_F32 || st.slots[b_slot].dtype != HE_DTYPE_F32 ||
        (mode >= 3 && st.slots[c_slot].dtype != HE_DTYPE_F32) ||
        st.slots[i].dtype != HE_DTYPE_F32 || st.slots[n1].dtype != HE_DTYPE_F32) {
        return false;
    }
    st.elided_slots[i] = 1;

    FusedTask task;
    st.add_read(task, a_slot);
    st.add_read(task, b_slot);
    if (mode >= 3) st.add_read(task, c_slot);
    task.writes = {i, n1};
    const uint64_t op1 = s0.op, op2 = s1.op;
    const float *pa = st.slots[a_slot].data;
    const float *pb = st.slots[b_slot].data;
    const float *pc = mode >= 3 ? st.slots[c_slot].data : nullptr;
    float *out = st.slots[n1].data;
    task.run = [=](cudaStream_t stream, unsigned) {
        const uint64_t work = n >= 4 ? (n >> 2) : n;
        const unsigned blocks = grid_size((work + block_size - 1) / block_size);
        flat_pair_kernel<<<blocks, block_size, 0, stream>>>(mode, op1, op2, n, pa, pb, pc, out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n1 + 1;
    return true;
}

} // namespace heme
