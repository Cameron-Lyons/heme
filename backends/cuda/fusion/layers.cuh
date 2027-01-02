// CUDA peephole fusion passes for LayerNorm, Softmax, and FlashAttention.
#pragma once

#include "state.cuh"

namespace heme {

// --- LayerNorm fusion passes ---

inline bool match_norm_dgamma_chain(const ScheduleState &st, uint64_t s_dyn, uint64_t dy_slot,
                                    uint64_t rows, uint64_t cols, uint64_t &norm_slot,
                                    std::vector<uint64_t> &dg_chain, uint64_t &last_dg) {
    if (s_dyn >= st.count || !is_flat_op(st.slots[s_dyn].spec, HE_MUL, rows * cols)) return false;
    if (st.eff_a[s_dyn] == dy_slot) norm_slot = st.eff_b[s_dyn];
    else if (st.eff_b[s_dyn] == dy_slot) norm_slot = st.eff_a[s_dyn];
    else return false;

    const uint64_t dg0 = st.next_op(s_dyn + 1);
    if (dg0 >= st.count || st.slots[dg0].spec.op != HE_SUM || st.eff_a[dg0] != s_dyn ||
        st.slots[dg0].spec.count != st.slots[dg0].spec.inner) {
        return false;
    }
    uint64_t dg_rows = 0;
    last_dg = collect_leading_reduce_chain(st, dg0, HE_SUM, false, dg_chain, dg_rows);
    return dg_rows == rows && st.slots[last_dg].spec.count == cols;
}

inline void emit_norm_bwd_dgb_task(ScheduleState &st, uint64_t rows, uint64_t cols,
                                   uint64_t dy_slot, uint64_t norm_slot, uint64_t s_dyn,
                                   const std::vector<uint64_t> &dg_chain, uint64_t last_dg,
                                   const std::vector<uint64_t> *db_chain = nullptr,
                                   uint64_t last_db = 0) {
    FusedTask t_dgb;
    st.add_read(t_dgb, dy_slot);
    st.add_read(t_dgb, norm_slot);
    if (db_chain) {
        for (uint64_t s : *db_chain) t_dgb.writes.push_back(s);
    }
    t_dgb.writes.push_back(s_dyn);
    for (uint64_t s : dg_chain) t_dgb.writes.push_back(s);
    const uint64_t quads = cols >> 2;
    const float *pdy = st.slots[dy_slot].data;
    const float *pnorm = st.slots[norm_slot].data;
    float *pdg = st.slots[last_dg].data;
    float *pdb = db_chain ? st.slots[last_db].data : nullptr;
    t_dgb.run = [=](cudaStream_t stream, unsigned) {
        launch_layernorm_bwd_dgb_vec4(stream, rows, quads, pdy, pnorm, pdg, pdb);
        return status(cudaGetLastError());
    };
    st.emit(std::move(t_dgb));
}

// Shared matcher & emitter for LayerNorm (F32 & native F16/BF16, with optional preceding residual add).
inline bool try_fuse_layernorm_core(ScheduleState &st, uint64_t &i, bool has_res,
                                    uint64_t add_slot, uint64_t res_a, uint64_t res_b,
                                    uint64_t ln_start) {
    const auto &s0 = st.slots[ln_start].spec;
    if (s0.op != HE_MEAN || s0.inner != 1 || (s0.cols & 3) != 0 || s0.cols < 4) return false;
    const uint64_t rows = s0.count, cols = s0.cols;
    const uint64_t x_slot = st.eff_a[ln_start];
    if (has_res && x_slot != add_slot) return false;
    const uint32_t dt = st.slots[has_res ? res_a : x_slot].dtype;
    const bool is_f32 = (dt == HE_DTYPE_F32);
    const bool is_half = (dt == HE_DTYPE_F16 || dt == HE_DTYPE_BF16);
    if (!is_f32 && !is_half) return false;
    if (is_f32 && cols > 2048) return false;

    uint64_t idx[9];
    idx[0] = ln_start;
    for (unsigned k = 1; k < 9; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const auto &s1 = st.slots[idx[1]].spec;
    const auto &s2 = st.slots[idx[2]].spec;
    const auto &s3 = st.slots[idx[3]].spec;
    const auto &s4 = st.slots[idx[4]].spec;
    const auto &s5 = st.slots[idx[5]].spec;
    const auto &s6 = st.slots[idx[6]].spec;
    const auto &s7 = st.slots[idx[7]].spec;
    const auto &s8 = st.slots[idx[8]].spec;

    const uint64_t total = rows * cols;
    auto is_col_bc = [&](const HemeSpec &sp, uint64_t op) {
        return sp.op == op && sp.rank == 2 && sp.dims[0] == rows && sp.dims[1] == cols &&
               sp.left[0] == cols && sp.left[1] == 1 && sp.right[0] == 1 && sp.right[1] == 0;
    };
    const bool sub_ok = (rows == 1 ? is_right_scalar_op(s1, HE_SUB, total) : is_col_bc(s1, HE_SUB)) &&
                        st.eff_a[idx[1]] == x_slot && st.eff_b[idx[1]] == idx[0];
    const bool div_ok = (rows == 1 ? is_right_scalar_op(s6, HE_DIV, total) : is_col_bc(s6, HE_DIV)) &&
                        st.eff_a[idx[6]] == idx[1] && st.eff_b[idx[6]] == idx[5];
    const bool mul_ok = is_row_bcast_2d(s7, HE_MUL, rows, cols) && st.eff_a[idx[7]] == idx[6];
    const bool add_ok = is_row_bcast_2d(s8, HE_ADD, rows, cols) && st.eff_a[idx[8]] == idx[7];
    if (!sub_ok || !div_ok || !mul_ok || !add_ok) return false;
    if (!is_flat_op(s2, HE_SQUARE, total) || st.eff_a[idx[2]] != idx[1]) return false;
    if (s3.op != HE_MEAN || st.eff_a[idx[3]] != idx[2] || s3.count != rows || s3.cols != cols || s3.inner != 1)
        return false;
    if (!is_right_scalar_op(s4, HE_ADD, rows) || st.eff_a[idx[4]] != idx[3]) return false;
    if (!is_flat_op(s5, HE_SQRT, rows) || st.eff_a[idx[5]] != idx[4]) return false;

    const uint64_t eps_slot = st.eff_b[idx[4]];
    const uint64_t gamma_slot = st.eff_b[idx[7]];
    const uint64_t beta_slot = st.eff_b[idx[8]];
    if (st.slots[gamma_slot].dtype != dt || st.slots[beta_slot].dtype != dt ||
        st.slots[idx[8]].dtype != dt || !st.step_holds(idx[0], idx[8], dt)) {
        return false;
    }

    if (is_half) {
        if (!is_float_dtype(st.slots[eps_slot].dtype)) return false;
        for (unsigned k = 0; k < 8; ++k) {
            if (!st.dead_after(idx[k], idx[8])) return false;
        }
        const uint16_t *px = static_cast<const uint16_t *>(st.slots[has_res ? res_a : x_slot].raw());
        const uint16_t *pr = has_res ? static_cast<const uint16_t *>(st.slots[res_b].raw()) : nullptr;
        const uint16_t *pg = static_cast<const uint16_t *>(st.slots[gamma_slot].raw());
        const uint16_t *pb = static_cast<const uint16_t *>(st.slots[beta_slot].raw());
        uint16_t *or_out = (has_res && !st.dead_after(add_slot, idx[8]))
                               ? static_cast<uint16_t *>(st.slots[add_slot].raw()) : nullptr;
        uint16_t *po = static_cast<uint16_t *>(st.slots[idx[8]].raw());
        if (!aligned8(px) || (pr && !aligned8(pr)) || !aligned8(pg) || !aligned8(pb) ||
            (or_out && !aligned8(or_out)) || !aligned8(po)) {
            return false;
        }
        if (has_res && !or_out) st.elide_if_dead(add_slot, idx[8]);
        for (unsigned k = 0; k < 8; ++k) st.elide_if_dead(idx[k], idx[8]);

        FusedTask task;
        if (has_res) {
            st.add_read(task, res_a);
            st.add_read(task, res_b);
            task.writes.push_back(add_slot);
        } else {
            st.add_read(task, x_slot);
        }
        st.add_read(task, eps_slot);
        st.add_read(task, gamma_slot);
        st.add_read(task, beta_slot);
        for (unsigned k = 0; k < 9; ++k) task.writes.push_back(idx[k]);
        const bool is_bf16 = (dt == HE_DTYPE_BF16);
        const void *eps_raw = st.slots[eps_slot].raw();
        const uint32_t eps_dt = st.slots[eps_slot].dtype;
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_layernorm_half(stream, rows, cols, is_bf16, px, pr, eps_raw, eps_dt,
                                  pg, pb, or_out, po);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = idx[8] + 1;
        return true;
    }

    if (st.slots[eps_slot].dtype != HE_DTYPE_F32) return false;
    const float *x_ptr = st.slots[has_res ? res_a : x_slot].data;
    const float *res_ptr = has_res ? st.slots[res_b].data : nullptr;
    const float *eps_ptr = st.slots[eps_slot].data;
    const float *gamma_ptr = st.slots[gamma_slot].data;
    const float *beta_ptr = st.slots[beta_slot].data;
    float *res_out = (has_res && !st.dead_after(add_slot, idx[8])) ? st.slots[add_slot].data : nullptr;
    float *mean_out = st.dead_after(idx[0], idx[8]) ? nullptr : st.slots[idx[0]].data;
    float *centered_out = st.dead_after(idx[1], idx[8]) ? nullptr : st.slots[idx[1]].data;
    float *sq_out = st.dead_after(idx[2], idx[8]) ? nullptr : st.slots[idx[2]].data;
    float *var_out = st.dead_after(idx[3], idx[8]) ? nullptr : st.slots[idx[3]].data;
    float *stab_out = st.dead_after(idx[4], idx[8]) ? nullptr : st.slots[idx[4]].data;
    float *dev_out = st.dead_after(idx[5], idx[8]) ? nullptr : st.slots[idx[5]].data;
    float *norm_out = st.dead_after(idx[6], idx[8]) ? nullptr : st.slots[idx[6]].data;
    float *scaled_out = st.dead_after(idx[7], idx[8]) ? nullptr : st.slots[idx[7]].data;
    float *out = st.slots[idx[8]].data;

    if (!aligned16(x_ptr) || (res_ptr && !aligned16(res_ptr)) || (res_out && !aligned16(res_out)) ||
        !aligned16(gamma_ptr) || !aligned16(beta_ptr) || !aligned16(out) ||
        (centered_out && !aligned16(centered_out)) || (sq_out && !aligned16(sq_out)) ||
        (norm_out && !aligned16(norm_out)) || (scaled_out && !aligned16(scaled_out))) {
        return false;
    }
    if (has_res && !res_out) st.elide_if_dead(add_slot, idx[8]);
    for (unsigned k = 0; k < 8; ++k) st.elide_if_dead(idx[k], idx[8]);

    FusedTask task;
    if (has_res) {
        st.add_read(task, res_a);
        st.add_read(task, res_b);
        task.writes.push_back(add_slot);
    } else {
        st.add_read(task, x_slot);
    }
    st.add_read(task, eps_slot);
    st.add_read(task, gamma_slot);
    st.add_read(task, beta_slot);
    for (unsigned k = 0; k < 9; ++k) task.writes.push_back(idx[k]);
    if (has_res) {
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_res_layernorm_full_vec4(stream, rows, cols, x_ptr, res_ptr, eps_ptr,
                                           gamma_ptr, beta_ptr, res_out, mean_out, centered_out,
                                           sq_out, var_out, stab_out, dev_out, norm_out,
                                           scaled_out, out);
            return status(cudaGetLastError());
        };
    } else {
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_layernorm_full_vec4(stream, rows, cols, x_ptr, eps_ptr, gamma_ptr, beta_ptr,
                                       mean_out, centered_out, sq_out, var_out, stab_out, dev_out,
                                       norm_out, scaled_out, out);
            return status(cudaGetLastError());
        };
    }
    st.emit(std::move(task));
    i = idx[8] + 1;
    return true;
}

// Fuse Residual Add + LayerNorm (10 ops -> 1 kernel, F32 & native F16/BF16).
inline bool try_fuse_residual_layernorm(ScheduleState &st, uint64_t &i) {
    const auto &s_add = st.slots[i].spec;
    if (!is_flat_op(s_add, HE_ADD, s_add.count) || s_add.count < 4) return false;
    const uint64_t ra = st.eff_a[i], rb = st.eff_b[i];
    if (st.elide_transpose[ra] || st.elide_transpose[rb]) return false;
    const uint32_t dt = st.slots[i].dtype;
    if (st.slots[ra].dtype != dt || st.slots[rb].dtype != dt) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    return try_fuse_layernorm_core(st, i, true, i, ra, rb, n1);
}

// Fuse full LayerNorm (all 9 ops) into a single zero-spill register-cached kernel (F32 & F16/BF16).
inline bool try_fuse_layernorm_full(ScheduleState &st, uint64_t &i) {
    return try_fuse_layernorm_core(st, i, false, 0, 0, 0, i);
}

// Fuse full LayerNorm backward (d_beta, d_gamma, d_x — 21+ ops) into TWO parallel kernels!
inline bool try_fuse_layernorm_bwd(ScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_SUM || s0.count != s0.inner) return false;

    const uint64_t dy_slot = st.eff_a[i];
    const uint64_t total = st.slots[dy_slot].spec.count;
    // Collect leading-axis sum chain for d_beta
    std::vector<uint64_t> db_chain;
    uint64_t rows = 0;
    const uint64_t last_db = collect_leading_reduce_chain(st, i, HE_SUM, false, db_chain, rows);
    const uint64_t cols = st.slots[last_db].spec.count;
    if (rows < 2 || cols < 4 || cols > 2048 || (cols & 3) != 0 || rows * cols != total) return false;

    // d_norm = mul(dy, gamma), dy_norm = mul(dy, norm), and d_gamma leading-axis sum chain
    const uint64_t s_dn = st.next_op(last_db + 1);
    const uint64_t s_dyn = s_dn < st.count ? st.next_op(s_dn + 1) : st.count;
    if (s_dyn >= st.count) return false;
    const auto &sp_dn = st.slots[s_dn].spec;
    if (!is_row_bcast_2d(sp_dn, HE_MUL, rows, cols) || st.eff_a[s_dn] != dy_slot) return false;
    const uint64_t gamma_slot = st.eff_b[s_dn];

    uint64_t norm_slot = 0, last_dg = 0;
    std::vector<uint64_t> dg_chain;
    if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg))
        return false;

    // Next 17 non-leaf ops: k0..k16 computing d_x
    uint64_t k[17];
    uint64_t cur = st.next_op(last_dg + 1);
    for (unsigned j = 0; j < 17; ++j) {
        if (cur >= st.count) return false;
        k[j] = cur;
        cur = st.next_op(cur + 1);
    }
    const auto &sp0 = st.slots[k[0]].spec;
    const auto &sp1 = st.slots[k[1]].spec;
    const auto &sp2 = st.slots[k[2]].spec;
    const auto &sp3 = st.slots[k[3]].spec;
    const auto &sp4 = st.slots[k[4]].spec;
    const auto &sp5 = st.slots[k[5]].spec;
    const auto &sp6 = st.slots[k[6]].spec;
    const auto &sp7 = st.slots[k[7]].spec;
    const auto &sp8 = st.slots[k[8]].spec;
    const auto &sp9 = st.slots[k[9]].spec;
    const auto &sp10 = st.slots[k[10]].spec;
    const auto &sp11 = st.slots[k[11]].spec;
    const auto &sp12 = st.slots[k[12]].spec;
    const auto &sp13 = st.slots[k[13]].spec;
    const auto &sp14 = st.slots[k[14]].spec;
    const auto &sp15 = st.slots[k[15]].spec;
    const auto &sp16 = st.slots[k[16]].spec;

    if (!is_col_bcast_vec4(sp0, HE_DIV, st.slots[s_dn].data, st.slots[k[0]].data) ||
        sp0.dims[0] != rows || sp0.dims[1] != cols || st.eff_a[k[0]] != s_dn) {
        return false;
    }
    const uint64_t dev_slot = st.eff_b[k[0]];
    if (!is_col_bcast_vec4(sp1, HE_DIV, st.slots[norm_slot].data, st.slots[k[1]].data) ||
        sp1.dims[0] != rows || sp1.dims[1] != cols ||
        st.eff_a[k[1]] != norm_slot || st.eff_b[k[1]] != dev_slot) {
        return false;
    }
    if (!is_flat_op(sp2, HE_MUL, total) ||
        !((st.eff_a[k[2]] == s_dn && st.eff_b[k[2]] == k[1]) ||
          (st.eff_a[k[2]] == k[1] && st.eff_b[k[2]] == s_dn))) {
        return false;
    }
    if (!is_flat_op(sp3, HE_NEG, total) || st.eff_a[k[3]] != k[2]) return false;
    if (sp4.op != HE_SUM || st.eff_a[k[4]] != k[3] ||
        sp4.count != rows || sp4.cols != cols || sp4.inner != 1) {
        return false;
    }
    if (!is_flat_op(sp5, HE_ADD, rows) ||
        st.eff_a[k[5]] != dev_slot || st.eff_b[k[5]] != dev_slot) {
        return false;
    }
    if (!is_flat_op(sp6, HE_DIV, rows) ||
        st.eff_a[k[6]] != k[4] || st.eff_b[k[6]] != k[5]) {
        return false;
    }
    if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6]) {
        return false;
    }
    const uint64_t scale1_slot = st.eff_b[k[7]];
    if (scale1_slot >= i && st.slots[scale1_slot].spec.op != HE_LEAF) return false;
    if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
        sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) {
        return false;
    }
    if (!is_flat_op(sp9, HE_ADD, total) || st.eff_a[k[9]] != st.eff_b[k[9]]) return false;
    const uint64_t centered_slot = st.eff_a[k[9]];
    // Mathematically guarantee norm == centered / dev AND centered == x - mean(x) so sum_c(norm) == 0!
    const auto &sp_norm = st.slots[norm_slot].spec;
    if (sp_norm.op != HE_DIV || sp_norm.rank != 2 ||
        sp_norm.dims[0] != rows || sp_norm.dims[1] != cols ||
        sp_norm.left[0] != cols || sp_norm.left[1] != 1 ||
        sp_norm.right[0] != 1 || sp_norm.right[1] != 0 ||
        st.eff_a[norm_slot] != centered_slot || st.eff_b[norm_slot] != dev_slot) {
        return false;
    }
    const auto &sp_cent = st.slots[centered_slot].spec;
    if (sp_cent.op != HE_SUB || sp_cent.rank != 2 ||
        sp_cent.dims[0] != rows || sp_cent.dims[1] != cols ||
        sp_cent.left[0] != cols || sp_cent.left[1] != 1 ||
        sp_cent.right[0] != 1 || sp_cent.right[1] != 0) {
        return false;
    }
    const uint64_t orig_x_slot = st.eff_a[centered_slot];
    const uint64_t orig_mean_slot = st.eff_b[centered_slot];
    const auto &sp_mean = st.slots[orig_mean_slot].spec;
    if (sp_mean.op != HE_MEAN || st.eff_a[orig_mean_slot] != orig_x_slot ||
        sp_mean.count != rows || sp_mean.cols != cols || sp_mean.inner != 1) {
        return false;
    }
    if (!is_flat_op(sp10, HE_MUL, total) ||
        !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
          (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) {
        return false;
    }
    if (!is_flat_op(sp11, HE_ADD, total) ||
        !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
          (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) {
        return false;
    }
    if (!is_flat_op(sp12, HE_NEG, total) || st.eff_a[k[12]] != k[11]) return false;
    if (sp13.op != HE_SUM || st.eff_a[k[13]] != k[12] ||
        sp13.count != rows || sp13.cols != cols || sp13.inner != 1) {
        return false;
    }
    if (!is_right_scalar_op(sp14, HE_MUL, rows) || st.eff_a[k[14]] != k[13]) {
        return false;
    }
    const uint64_t scale2_slot = st.eff_b[k[14]];
    if (scale2_slot >= i && st.slots[scale2_slot].spec.op != HE_LEAF) return false;
    if (sp15.op != HE_GATHER || sp15.rank != 2 || sp15.dims[0] != rows || sp15.dims[1] != cols ||
        sp15.left[0] != 1 || sp15.left[1] != 0 || st.eff_a[k[15]] != k[14]) {
        return false;
    }
    if (!is_flat_op(sp16, HE_ADD, total) ||
        !((st.eff_a[k[16]] == k[11] && st.eff_b[k[16]] == k[15]) ||
          (st.eff_a[k[16]] == k[15] && st.eff_b[k[16]] == k[11]))) {
        return false;
    }

    const uint64_t end_slot = k[16];
    for (size_t j = 0; j + 1 < db_chain.size(); ++j)
        if (!st.dead_after(db_chain[j], end_slot)) return false;
    for (size_t j = 0; j + 1 < dg_chain.size(); ++j)
        if (!st.dead_after(dg_chain[j], end_slot)) return false;
    if (!st.dead_after(s_dn, end_slot) || !st.dead_after(s_dyn, end_slot)) return false;
    for (unsigned j = 0; j < 16; ++j)
        if (!st.dead_after(k[j], end_slot)) return false;
    if (st.slots[dy_slot].dtype != HE_DTYPE_F32 || st.slots[norm_slot].dtype != HE_DTYPE_F32 ||
        st.slots[dev_slot].dtype != HE_DTYPE_F32 || st.slots[gamma_slot].dtype != HE_DTYPE_F32 ||
        st.slots[scale1_slot].dtype != HE_DTYPE_F32 || st.slots[scale2_slot].dtype != HE_DTYPE_F32 ||
        st.slots[centered_slot].dtype != HE_DTYPE_F32 || st.slots[orig_mean_slot].dtype != HE_DTYPE_F32 ||
        !st.step_holds(i, end_slot, HE_DTYPE_F32)) {
        return false;
    }

    const float *pdy = st.slots[dy_slot].data;
    const float *pnorm = st.slots[norm_slot].data;
    const float *pdev = st.slots[dev_slot].data;
    const float *pgam = st.slots[gamma_slot].data;
    const float *ps1 = st.slots[scale1_slot].data;
    const float *ps2 = st.slots[scale2_slot].data;
    float *pdb = st.slots[last_db].data;
    float *pdg = st.slots[last_dg].data;
    float *pdx = st.slots[k[16]].data;
    if (!aligned16(pdy) || !aligned16(pnorm) || !aligned16(pgam) ||
        !aligned16(pdb) || !aligned16(pdg) || !aligned16(pdx)) {
        return false;
    }

    for (size_t j = 0; j + 1 < db_chain.size(); ++j) st.elided_slots[db_chain[j]] = 1;
    for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
    st.elided_slots[s_dn] = 1;
    st.elided_slots[s_dyn] = 1;
    for (unsigned j = 0; j < 16; ++j) st.elided_slots[k[j]] = 1;

    // Emit TWO independent tasks so dispatch_dag executes d_gamma/d_beta and d_x in parallel!
    emit_norm_bwd_dgb_task(st, rows, cols, dy_slot, norm_slot, s_dyn, dg_chain, last_dg,
                           &db_chain, last_db);
    {
        FusedTask t_dx;
        st.add_read(t_dx, dy_slot);
        st.add_read(t_dx, norm_slot);
        st.add_read(t_dx, dev_slot);
        st.add_read(t_dx, gamma_slot);
        st.add_read(t_dx, scale1_slot);
        st.add_read(t_dx, scale2_slot);
        t_dx.writes.push_back(s_dn);
        for (unsigned j = 0; j < 17; ++j) t_dx.writes.push_back(k[j]);
        t_dx.run = [=](cudaStream_t stream, unsigned) {
            launch_layernorm_bwd_dx_vec4(stream, rows, cols, pdy, pnorm, pdev, pgam, pdx, ps1, ps2);
            return status(cudaGetLastError());
        };
        st.emit(std::move(t_dx));
    }

    i = end_slot + 1;
    return true;
}

// Fuse LayerNorm affine tail (fallback for cols > 2048).
inline bool try_fuse_norm_affine(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    const uint64_t x_slot = st.eff_a[i];
    const uint64_t std_slot = st.eff_b[i];
    if (!is_col_bcast_vec4(s, HE_DIV, st.slots[x_slot].data, st.slots[i].data)) return false;
    const uint64_t n1 = st.next_op(i + 1);
    const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
    if (n2 >= st.count ||
        st.eff_a[n1] != i || st.eff_a[n2] != n1 ||
        st.slots[n1].spec.dims[0] != s.dims[0] || st.slots[n1].spec.dims[1] != s.dims[1] ||
        st.slots[n2].spec.dims[0] != s.dims[0] || st.slots[n2].spec.dims[1] != s.dims[1]) {
        return false;
    }
    const uint64_t g_slot = st.eff_b[n1];
    const uint64_t b_slot = st.eff_b[n2];
    if (!is_row_bcast_vec4(st.slots[n1].spec, HE_MUL, st.slots[i].data,
                           st.slots[g_slot].data, st.slots[n1].data) ||
        !is_row_bcast_vec4(st.slots[n2].spec, HE_ADD, st.slots[n1].data,
                           st.slots[b_slot].data, st.slots[n2].data)) {
        return false;
    }
    const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
    const float *px = st.slots[x_slot].data;
    const float *pstd = st.slots[std_slot].data;
    const float *pg = st.slots[g_slot].data;
    const float *pb = st.slots[b_slot].data;
    float *on = st.elide_if_dead(i, n2) ? nullptr : st.slots[i].data;
    float *os = st.elide_if_dead(n1, n2) ? nullptr : st.slots[n1].data;
    float *out = st.slots[n2].data;

    FusedTask task;
    st.add_read(task, x_slot);
    st.add_read(task, std_slot);
    st.add_read(task, g_slot);
    st.add_read(task, b_slot);
    task.writes = {i, n1, n2};
    task.run = [=](cudaStream_t stream, unsigned) {
        dim3 grid, block;
        make_grid2d(rows, quads, grid, block);
        norm_affine_vec4_kernel<<<grid, block, 0, stream>>>(
            rows, quads, px, pstd, pg, pb, on, os, out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n2 + 1;
    return true;
}

// --- Softmax and FlashAttention fusion passes ---

// Fuse attention scale + optional mask + log_softmax + exp into one register-resident kernel.
inline bool try_fuse_scale_mask_softmax(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_MUL || s0.rank != 1 || s0.left[0] != 1 || s0.right[0] != 0) return false;
    const uint64_t x_slot = st.eff_a[i];
    const uint64_t scale_slot = st.eff_b[i];
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;

    const auto &s1 = st.slots[n1].spec;
    bool has_mask = false;
    uint64_t mask_slot = 0, mask_rows = 1;
    uint64_t ls_slot = n1, exp_slot = 0;

    if (s1.op == HE_ADD && st.eff_a[n1] == i && s1.count == s0.count) {
        const uint64_t n2 = st.next_op(n1 + 1);
        const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
        if (n3 >= st.count) return false;
        const auto &s2 = st.slots[n2].spec;
        const auto &s3 = st.slots[n3].spec;
        if (s2.op != HE_LOG_SOFTMAX || st.eff_a[n2] != n1 || s2.inner != 1 ||
            s3.op != HE_EXP || st.eff_a[n3] != n2) {
            return false;
        }
        const uint64_t rows = s2.count / s2.cols;
        const uint64_t n1_b = st.eff_b[n1];
        if (is_row_bcast_vec4(s1, HE_ADD, st.slots[i].data, st.slots[n1_b].data, st.slots[n1].data) &&
            s1.dims[1] % s2.cols == 0) {
            mask_rows = s1.dims[1] / s2.cols;
        } else if (is_flat_op(s1, HE_ADD, s0.count)) {
            mask_rows = rows;
        } else {
            return false;
        }
        has_mask = true;
        mask_slot = n1_b;
        ls_slot = n2;
        exp_slot = n3;
    } else if (s1.op == HE_LOG_SOFTMAX && st.eff_a[n1] == i && s1.inner == 1) {
        const uint64_t n2 = st.next_op(n1 + 1);
        if (n2 >= st.count || st.slots[n2].spec.op != HE_EXP || st.eff_a[n2] != n1)
            return false;
        ls_slot = n1;
        exp_slot = n2;
    } else {
        return false;
    }

    const auto &ls = st.slots[ls_slot].spec;
    const uint64_t cols = ls.cols;
    const uint64_t rows = ls.count / cols;
    if (st.slots[x_slot].dtype != HE_DTYPE_F32 || st.slots[scale_slot].dtype != HE_DTYPE_F32 ||
        (has_mask && st.slots[mask_slot].dtype != HE_DTYPE_F32) ||
        st.slots[i].dtype != HE_DTYPE_F32 ||
        (has_mask && st.slots[n1].dtype != HE_DTYPE_F32) ||
        st.slots[ls_slot].dtype != HE_DTYPE_F32 || st.slots[exp_slot].dtype != HE_DTYPE_F32) {
        return false;
    }
    const float *x_ptr = st.slots[x_slot].data;
    const float *sc_ptr = st.slots[scale_slot].data;
    const float *mask_ptr = has_mask ? st.slots[mask_slot].data : nullptr;
    float *os = st.dead_after(i, exp_slot) ? nullptr : st.slots[i].data;
    float *om = has_mask ? (st.dead_after(n1, exp_slot) ? nullptr : st.slots[n1].data) : nullptr;
    float *ol = st.dead_after(ls_slot, exp_slot) ? nullptr : st.slots[ls_slot].data;
    float *oe = st.slots[exp_slot].data;
    if (!can_softmax_vec4(cols, x_ptr, mask_ptr, os, om, ol, oe)) return false;

    st.elide_if_dead(i, exp_slot);
    if (has_mask) st.elide_if_dead(n1, exp_slot);
    st.elide_if_dead(ls_slot, exp_slot);

    FusedTask task;
    st.add_read(task, x_slot);
    st.add_read(task, scale_slot);
    if (has_mask) st.add_read(task, mask_slot);
    task.writes.push_back(i);
    if (has_mask) task.writes.push_back(n1);
    task.writes.push_back(ls_slot);
    task.writes.push_back(exp_slot);
    task.run = [=](cudaStream_t stream, unsigned) {
        launch_softmax_vec4(stream, rows, cols, x_ptr, sc_ptr, mask_ptr, mask_rows, os, om, ol, oe);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = exp_slot + 1;
    return true;
}

// Fuse Cross-Entropy rows: log_softmax(logits) -> mul(logs, target) -> sum_axis(weighted)
// into a single streaming kernel (eliminates [rows, vocab] weighted buffer read+write!).
inline bool try_fuse_cross_entropy_rows(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_LOG_SOFTMAX || s0.inner != 1 || st.slots[i].dtype != HE_DTYPE_F32) return false;
    const uint64_t n1 = st.next_op(i + 1);
    const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
    if (n2 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    const auto &s2 = st.slots[n2].spec;
    if (!is_flat_op(s1, HE_MUL, s0.count) || st.slots[n1].dtype != HE_DTYPE_F32) return false;
    uint64_t tgt_slot = 0;
    if (st.eff_a[n1] == i && st.eff_b[n1] != i) tgt_slot = st.eff_b[n1];
    else if (st.eff_b[n1] == i && st.eff_a[n1] != i) tgt_slot = st.eff_a[n1];
    else return false;
    const uint64_t x_slot = st.eff_a[i];
    if (st.slots[x_slot].dtype != HE_DTYPE_F32 || st.slots[tgt_slot].dtype != HE_DTYPE_F32) return false;
    const uint64_t rows = s0.count / s0.cols;
    if (s2.op != HE_SUM || st.eff_a[n2] != n1 || s2.inner != 1 || s2.cols != s0.cols ||
        s2.count != rows || st.slots[n2].dtype != HE_DTYPE_F32) {
        return false;
    }
    if (!st.dead_after(n1, n2)) return false;

    const float *px = st.slots[x_slot].data;
    const float *pt = st.slots[tgt_slot].data;
    float *ol = st.elide_if_dead(i, n2) ? nullptr : st.slots[i].data;
    float *os = st.slots[n2].data;
    st.elided_slots[n1] = 1;

    FusedTask task;
    st.add_read(task, x_slot);
    st.add_read(task, tgt_slot);
    task.writes = {i, n1, n2};
    const uint64_t cols = s0.cols;
    task.run = [=](cudaStream_t stream, unsigned) {
        launch_cross_entropy_rows(stream, rows, cols, px, pt, ol, os);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n2 + 1;
    return true;
}

// Fuse log_softmax + exp (softmax) into one zero-spill register/online pass (F32 & F16/BF16).
inline bool try_fuse_softmax(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (s.op != HE_LOG_SOFTMAX || s.inner != 1) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.slots[n1].spec.op != HE_EXP || st.eff_a[n1] != i) return false;

    const uint64_t x_slot = st.eff_a[i];
    const uint64_t rows = s.count / s.cols;
    const uint32_t dt = st.slots[x_slot].dtype;
    if (st.slots[i].dtype != dt || st.slots[n1].dtype != dt) return false;

    if (dt == HE_DTYPE_F16 || dt == HE_DTYPE_BF16) {
        const bool is_bf16 = (dt == HE_DTYPE_BF16);
        const auto *px = static_cast<const uint16_t *>(st.slots[x_slot].raw());
        auto *ol = st.elide_if_dead(i, n1) ? nullptr : static_cast<uint16_t *>(st.slots[i].raw());
        auto *oe = static_cast<uint16_t *>(st.slots[n1].raw());
        FusedTask task;
        st.add_read(task, x_slot);
        task.writes = {i, n1};
        const uint64_t cols = s.cols;
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_softmax_half(stream, rows, cols, is_bf16, px, ol, oe);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = n1 + 1;
        return true;
    }
    if (dt != HE_DTYPE_F32) return false;

    const float *x_ptr = st.slots[x_slot].data;
    float *log_dst = st.dead_after(i, n1) ? nullptr : st.slots[i].data;
    float *exp_dst = st.slots[n1].data;

    if (can_softmax_vec4(s.cols, x_ptr, nullptr, nullptr, nullptr, log_dst, exp_dst)) {
        st.elide_if_dead(i, n1);
        FusedTask task;
        st.add_read(task, x_slot);
        task.writes = {i, n1};
        const uint64_t cols = s.cols;
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_softmax_vec4(stream, rows, cols, x_ptr, nullptr, nullptr, 1,
                                nullptr, nullptr, log_dst, exp_dst);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = n1 + 1;
        return true;
    }

    if ((s.cols & 3ULL) == 0ULL && aligned16(x_ptr) && aligned16(exp_dst) &&
        (!log_dst || aligned16(log_dst))) {
        st.elide_if_dead(i, n1);
        FusedTask task;
        st.add_read(task, x_slot);
        task.writes = {i, n1};
        const uint64_t cols = s.cols;
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_softmax_wide_vec4(stream, rows, cols, x_ptr, log_dst, exp_dst);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = n1 + 1;
        return true;
    }

    const unsigned threads = row_threads(rows, s.cols);
    if (s.cols > 8ULL * threads) return false;
    st.elide_if_dead(i, n1);
    FusedTask task;
    st.add_read(task, x_slot);
    task.writes = {i, n1};
    const HemeSpec spec_copy = s;
    task.run = [=](cudaStream_t stream, unsigned) {
        launch_log_softmax_reg(stream, spec_copy, rows, threads, x_ptr, log_dst, exp_dst);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = n1 + 1;
    return true;
}

// Fuse Softmax backward (+ optional trailing attention scale) during training:
// d_log_p = dp * probs -> total = sum_axis(d_log_p) -> weighted = probs * total -> dx = d_log_p - weighted [-> dx * scale].
inline bool try_fuse_softmax_bwd(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_flat_op(s0, HE_MUL, n)) return false;

    const uint64_t n1 = st.next_op(i + 1);
    const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
    const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
    if (n3 >= st.count) return false;

    const auto &s1 = st.slots[n1].spec; // sum_axis(d_log_p, last_axis)
    const auto &s2 = st.slots[n2].spec; // weighted = probs * total (col_bcast)
    const auto &s3 = st.slots[n3].spec; // dx = d_log_p - weighted
    if (s1.op != HE_SUM || st.eff_a[n1] != i || s1.inner != 1 || (s1.cols & 3) != 0 ||
        s1.cols < 4 || s1.cols > 2048 || s1.count * s1.cols != n) {
        return false;
    }
    const uint64_t rows = s1.count, cols = s1.cols;
    const uint64_t s2a = st.eff_a[n2], s2b = st.eff_b[n2];
    const bool s2_ok =
        (rows == 1 ? is_right_scalar_op(s2, HE_MUL, n)
                   : is_col_bcast_vec4(s2, HE_MUL, st.slots[s2a].data, st.slots[n2].data) &&
                         s2.dims[0] == rows && s2.dims[1] == cols) &&
        s2b == n1;
    if (!s2_ok) return false;

    // Identify which input of s0 is probs (matches s2a) and which is dp.
    uint64_t dp_slot = 0, probs_slot = s2a;
    if (st.eff_a[i] == probs_slot) dp_slot = st.eff_b[i];
    else if (st.eff_b[i] == probs_slot) dp_slot = st.eff_a[i];
    else return false;

    if (!is_flat_op(s3, HE_SUB, n) || st.eff_a[n3] != i || st.eff_b[n3] != n2) return false;

    // Optional trailing scalar scale (attention backward: d_scores = d_logits * scale).
    uint64_t end_slot = n3;
    bool has_scale = false;
    uint64_t scale_slot = 0;
    const uint64_t n4 = st.next_op(n3 + 1);
    if (n4 < st.count && is_right_scalar_op(st.slots[n4].spec, HE_MUL, n) &&
        st.eff_a[n4] == n3 && st.dead_after(n3, n4)) {
        has_scale = true;
        scale_slot = st.eff_b[n4];
        end_slot = n4;
    }
    if (!st.dead_after(i, end_slot) || !st.dead_after(n1, end_slot) || !st.dead_after(n2, end_slot))
        return false;
    if (st.slots[dp_slot].dtype != HE_DTYPE_F32 || st.slots[probs_slot].dtype != HE_DTYPE_F32 ||
        (has_scale && st.slots[scale_slot].dtype != HE_DTYPE_F32) ||
        !st.step_holds(i, end_slot, HE_DTYPE_F32)) {
        return false;
    }

    const float *pdp = st.slots[dp_slot].data;
    const float *pprobs = st.slots[probs_slot].data;
    const float *psc = has_scale ? st.slots[scale_slot].data : nullptr;
    float *out = st.slots[end_slot].data;
    if (!aligned16(pdp) || !aligned16(pprobs) || !aligned16(out)) return false;

    FusedTask task;
    st.add_read(task, dp_slot);
    st.add_read(task, probs_slot);
    if (has_scale) st.add_read(task, scale_slot);
    task.writes = {i, n1, n2, n3};
    if (has_scale) task.writes.push_back(n4);
    task.run = [=](cudaStream_t stream, unsigned) {
        launch_softmax_bwd_vec4(stream, rows, cols, pdp, pprobs, psc, out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = end_slot + 1;
    return true;
}

// Emit pre-matched FlashAttention forward kernel (elides Q/K/V/out permutes, GQA repeats, and scores buffer).
inline bool try_fuse_flash_attn_fwd(ScheduleState &st, uint64_t &i) {
    const int idx = st.flash_match_idx[i];
    if (idx < 0) return false;
    const FlashAttnMatch &fm = st.flash_matches[static_cast<size_t>(idx)];
    for (uint64_t e : fm.elided) st.elided_slots[e] = 1;

    FusedTask task;
    st.add_read(task, fm.q_in);
    st.add_read(task, fm.k_in);
    st.add_read(task, fm.v_in);
    st.add_read(task, fm.scale_slot);
    if (fm.has_mask) st.add_read(task, fm.mask_slot);
    task.writes = fm.all_writes;

    const uint32_t B = fm.B, Hq = fm.Hq, Hkv = fm.Hkv, Tq = fm.Tq, Tk = fm.Tk, Dh = fm.Dh;
    const bool interleaved = fm.interleaved;
    const uint32_t mask_rows = fm.mask_rows;
    const uint32_t q_dt = st.slots[fm.q_in].dtype;
    const uint32_t mask_dt = fm.has_mask ? st.slots[fm.mask_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
    const bool native_half = (q_dt == HE_DTYPE_F16 || q_dt == HE_DTYPE_BF16) &&
                             st.slots[fm.k_in].dtype == q_dt &&
                             st.slots[fm.v_in].dtype == q_dt &&
                             st.slots[fm.out_slot].dtype == q_dt &&
                             st.slots[fm.scale_slot].dtype == HE_DTYPE_F32 &&
                             (!fm.has_mask || mask_dt == HE_DTYPE_F32 || mask_dt == q_dt);
    const float *psc = st.slots[fm.scale_slot].data;
    float *plse = fm.save_lse ? st.slots[fm.lse_slot].data : nullptr;
    if (native_half) {
        const bool is_bf16 = (q_dt == HE_DTYPE_BF16);
        const auto *pq16 = static_cast<const uint16_t *>(st.slots[fm.q_in].raw());
        const auto *pk16 = static_cast<const uint16_t *>(st.slots[fm.k_in].raw());
        const auto *pv16 = static_cast<const uint16_t *>(st.slots[fm.v_in].raw());
        const void *pm_raw = fm.has_mask ? st.slots[fm.mask_slot].raw() : nullptr;
        auto *po16 = static_cast<uint16_t *>(st.slots[fm.out_slot].raw());
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_flash_attn_wmma_fwd(stream, B, Hq, Hkv, Tq, Tk, Dh, is_bf16, interleaved,
                                       pq16, pk16, pv16, psc, pm_raw, mask_rows, po16, plse,
                                       0, false, 0.0f, 0ULL, mask_dt);
            return status(cudaGetLastError());
        };
    } else {
        if (q_dt != HE_DTYPE_F32 || st.slots[fm.k_in].dtype != HE_DTYPE_F32 ||
            st.slots[fm.v_in].dtype != HE_DTYPE_F32 || st.slots[fm.out_slot].dtype != HE_DTYPE_F32 ||
            (fm.has_mask && mask_dt != HE_DTYPE_F32)) {
            return false;
        }
        const float *pq = st.slots[fm.q_in].data;
        const float *pk = st.slots[fm.k_in].data;
        const float *pv = st.slots[fm.v_in].data;
        const float *pm = fm.has_mask ? st.slots[fm.mask_slot].data : nullptr;
        float *po = st.slots[fm.out_slot].data;
        const uint32_t eff_mode = st.lt ? st.lt->effective_mode() : static_cast<uint32_t>(HE_MATH_PEDANTIC_F32);
        // The backward step needs the scores of the F32 kernel, bit for bit.
        const bool use_tc_f32io = !fm.save_lse && (eff_mode == HE_MATH_FP16 || eff_mode == HE_MATH_BF16);
        if (use_tc_f32io) {
            const bool is_bf16 = (eff_mode == HE_MATH_BF16);
            task.run = [=](cudaStream_t stream, unsigned) {
                launch_flash_attn_wmma_f32io_fwd(stream, B, Hq, Hkv, Tq, Tk, Dh, is_bf16, interleaved,
                                                 pq, pk, pv, psc, pm, mask_rows, po);
                return status(cudaGetLastError());
            };
        } else {
            const uint64_t q_count = uint64_t(B) * Hq * Tq * Dh, kv_count = uint64_t(B) * Hkv * Tk * Dh;
            const AttnOperands operands{{pq, pk, pv}, {q_count, kv_count, kv_count}, HE_DTYPE_F32};
            double *scratch = st.reduce_scratch;
            task.stream0_only = fm.has_mask; // for the scratch
            task.run = [=](cudaStream_t stream, unsigned) {
                const uint32_t *check = launch_attn_check(stream, pm, Tk, operands, psc, scratch);
                launch_flash_attn_fwd(stream, B, Hq, Hkv, Tq, Tk, Dh, interleaved,
                                      pq, pk, pv, psc, pm, mask_rows, check, po, plse);
                return status(cudaGetLastError());
            };
        }
    }
    st.emit(std::move(task));
    i = fm.end_slot + 1;
    return true;
}

// Emit pre-matched FlashAttention backward (tiled F32 & WMMA FP16/BF16 dQ + dK/dV, zero O(T^2) memory).
inline bool try_fuse_flash_attn_bwd(ScheduleState &st, uint64_t &i) {
    const int idx = st.flash_bwd_match_idx[i];
    if (idx < 0) return false;
    const FlashAttnBwdMatch &bm = st.flash_bwd_matches[static_cast<size_t>(idx)];
    for (uint64_t e : bm.elided) st.elided_slots[e] = 1;

    FusedTask task;
    st.add_read(task, bm.q_in);
    st.add_read(task, bm.k_in);
    st.add_read(task, bm.v_in);
    st.add_read(task, bm.o_slot);
    st.add_read(task, bm.do_slot);
    st.add_read(task, bm.scale_slot);
    st.add_read(task, bm.lse_slot);
    if (bm.has_mask) st.add_read(task, bm.mask_slot);
    task.writes = bm.all_writes;

    const uint32_t B = bm.B, Hq = bm.Hq, Hkv = bm.Hkv, Tq = bm.Tq, Tk = bm.Tk, Dh = bm.Dh;
    const uint32_t mask_rows = bm.mask_rows;
    const uint32_t q_dt = st.slots[bm.q_in].dtype;
    const uint32_t mask_dt = bm.has_mask ? st.slots[bm.mask_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
    const float *psc = st.slots[bm.scale_slot].data;
    const float *plse = st.slots[bm.lse_slot].data;
    float *pd_scratch = st.slots[bm.d_scratch_slot].data;
    const void *pm = bm.has_mask ? st.slots[bm.mask_slot].raw() : nullptr;
    // dQ is NaN for a hidden key that is infinite, even if its score is -inf, or whose dO * V is.
    const uint64_t kv_count = uint64_t(B) * Hkv * Tk * Dh;
    const AttnOperands operands{{st.slots[bm.do_slot].raw(), st.slots[bm.k_in].raw(), st.slots[bm.v_in].raw()},
                                {uint64_t(B) * Hq * Tq * Dh, kv_count, kv_count}, q_dt};
    double *scratch = st.reduce_scratch;
    task.stream0_only = bm.has_mask; // for the scratch
    if (q_dt == HE_DTYPE_F16 || q_dt == HE_DTYPE_BF16) {
        const bool is_bf16 = (q_dt == HE_DTYPE_BF16);
        const auto *pq16 = static_cast<const uint16_t *>(st.slots[bm.q_in].raw());
        const auto *pk16 = static_cast<const uint16_t *>(st.slots[bm.k_in].raw());
        const auto *pv16 = static_cast<const uint16_t *>(st.slots[bm.v_in].raw());
        const auto *po16 = static_cast<const uint16_t *>(st.slots[bm.o_slot].raw());
        const auto *pdo16 = static_cast<const uint16_t *>(st.slots[bm.do_slot].raw());
        auto *pdq16 = static_cast<uint16_t *>(st.slots[bm.dq_slot].raw());
        auto *pdk16 = static_cast<uint16_t *>(st.slots[bm.dk_slot].raw());
        auto *pdv16 = static_cast<uint16_t *>(st.slots[bm.dv_slot].raw());
        task.run = [=](cudaStream_t stream, unsigned) {
            const uint32_t *check = launch_attn_check(stream, pm, Tk, operands, psc, scratch, kAttnSkipMinKeysTensor);
            launch_flash_attn_wmma_bwd(stream, B, Hq, Hkv, Tq, Tk, Dh, is_bf16, false,
                                       pq16, pk16, pv16, po16, pdo16, psc, pm, mask_rows, check,
                                       plse, nullptr, pd_scratch, pdq16, pdk16, pdv16, mask_dt);
            return status(cudaGetLastError());
        };
    } else {
        const float *pq = st.slots[bm.q_in].data;
        const float *pk = st.slots[bm.k_in].data;
        const float *pv = st.slots[bm.v_in].data;
        const float *po = st.slots[bm.o_slot].data;
        const float *pdo = st.slots[bm.do_slot].data;
        float *pdq = st.slots[bm.dq_slot].data;
        float *pdk = st.slots[bm.dk_slot].data;
        float *pdv = st.slots[bm.dv_slot].data;
        task.run = [=](cudaStream_t stream, unsigned) {
            const uint32_t *check = launch_attn_check(stream, pm, Tk, operands, psc, scratch);
            launch_flash_attn_bwd(stream, B, Hq, Hkv, Tq, Tk, Dh, false,
                                  pq, pk, pv, po, pdo, psc, static_cast<const float *>(pm), mask_rows, check,
                                  plse, nullptr, pd_scratch, pdq, pdk, pdv);
            return status(cudaGetLastError());
        };
    }
    st.emit(std::move(task));
    i = bm.end_slot + 1;
    return true;
}

// --- RMSNorm forward & backward fusion passes ---

// Shared matcher & emitter for RMSNorm (F32 & native F16/BF16, with optional preceding residual add).
inline bool try_fuse_rmsnorm_core(ScheduleState &st, uint64_t &i, bool has_res,
                                  uint64_t add_slot, uint64_t res_a, uint64_t res_b,
                                  uint64_t rn_start) {
    const auto &s0 = st.slots[rn_start].spec;
    if (!is_flat_op(s0, HE_SQUARE, s0.count)) return false;
    const uint64_t x_slot = st.eff_a[rn_start];
    if (has_res && x_slot != add_slot) return false;
    const uint32_t dt = st.slots[has_res ? res_a : x_slot].dtype;
    const bool is_f32 = (dt == HE_DTYPE_F32);
    const bool is_half = (dt == HE_DTYPE_F16 || dt == HE_DTYPE_BF16);
    if (!is_f32 && !is_half) return false;

    uint64_t idx[6];
    idx[0] = rn_start;
    for (unsigned k = 1; k < 6; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const auto &s1 = st.slots[idx[1]].spec;
    const auto &s2 = st.slots[idx[2]].spec;
    const auto &s3 = st.slots[idx[3]].spec;
    const auto &s4 = st.slots[idx[4]].spec;
    const auto &s5 = st.slots[idx[5]].spec;

    if (s1.op != HE_MEAN || st.eff_a[idx[1]] != idx[0] || s1.inner != 1 ||
        (s1.cols & 3) != 0 || s1.cols < 4) {
        return false;
    }
    if (is_f32 && s1.cols > 2048) return false;
    const uint64_t rows = s1.count, cols = s1.cols, total = rows * cols;
    if (s0.count != total) return false;
    if (!is_right_scalar_op(s2, HE_ADD, rows) || st.eff_a[idx[2]] != idx[1]) return false;
    if (!is_flat_op(s3, HE_RSQRT, rows) || st.eff_a[idx[3]] != idx[2]) return false;
    const bool col_bc_s4 = (s4.op == HE_MUL && s4.rank == 2 && s4.dims[0] == rows && s4.dims[1] == cols &&
                            s4.left[0] == cols && s4.left[1] == 1 && s4.right[0] == 1 && s4.right[1] == 0);
    const bool mul_x_ok = (rows == 1 ? is_right_scalar_op(s4, HE_MUL, total) : col_bc_s4) &&
                          st.eff_a[idx[4]] == x_slot && st.eff_b[idx[4]] == idx[3];
    if (!mul_x_ok) return false;
    if (!is_row_bcast_2d(s5, HE_MUL, rows, cols) || st.eff_a[idx[5]] != idx[4]) return false;

    const uint64_t eps_slot = st.eff_b[idx[2]];
    const uint64_t scale_slot = st.eff_b[idx[5]];
    if (st.slots[scale_slot].dtype != dt || st.slots[idx[5]].dtype != dt ||
        !st.step_holds(idx[0], idx[5], dt)) {
        return false;
    }

    if (is_half) {
        if (!is_float_dtype(st.slots[eps_slot].dtype)) return false;
        for (unsigned k = 0; k < 5; ++k) {
            if (!st.dead_after(idx[k], idx[5])) return false;
        }
        const uint16_t *px = static_cast<const uint16_t *>(st.slots[has_res ? res_a : x_slot].raw());
        const uint16_t *pr = has_res ? static_cast<const uint16_t *>(st.slots[res_b].raw()) : nullptr;
        const uint16_t *pg = static_cast<const uint16_t *>(st.slots[scale_slot].raw());
        uint16_t *or_out = (has_res && !st.dead_after(add_slot, idx[5]))
                               ? static_cast<uint16_t *>(st.slots[add_slot].raw()) : nullptr;
        uint16_t *po = static_cast<uint16_t *>(st.slots[idx[5]].raw());
        if (!aligned8(px) || (pr && !aligned8(pr)) || !aligned8(pg) ||
            (or_out && !aligned8(or_out)) || !aligned8(po)) {
            return false;
        }
        if (has_res && !or_out) st.elide_if_dead(add_slot, idx[5]);
        for (unsigned k = 0; k < 5; ++k) st.elide_if_dead(idx[k], idx[5]);

        FusedTask task;
        if (has_res) {
            st.add_read(task, res_a);
            st.add_read(task, res_b);
            task.writes.push_back(add_slot);
        } else {
            st.add_read(task, x_slot);
        }
        st.add_read(task, eps_slot);
        st.add_read(task, scale_slot);
        for (unsigned k = 0; k < 6; ++k) task.writes.push_back(idx[k]);
        const bool is_bf16 = (dt == HE_DTYPE_BF16);
        const void *eps_raw = st.slots[eps_slot].raw();
        const uint32_t eps_dt = st.slots[eps_slot].dtype;
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_rmsnorm_half(stream, rows, cols, is_bf16, px, pr, eps_raw, eps_dt,
                                pg, or_out, po);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = idx[5] + 1;
        return true;
    }

    if (st.slots[eps_slot].dtype != HE_DTYPE_F32) return false;
    const float *x_ptr = st.slots[has_res ? res_a : x_slot].data;
    const float *res_ptr = has_res ? st.slots[res_b].data : nullptr;
    const float *eps_ptr = st.slots[eps_slot].data;
    const float *scale_ptr = st.slots[scale_slot].data;
    float *res_out = (has_res && !st.dead_after(add_slot, idx[5])) ? st.slots[add_slot].data : nullptr;
    float *sq_out = st.dead_after(idx[0], idx[5]) ? nullptr : st.slots[idx[0]].data;
    float *mean_sq_out = st.dead_after(idx[1], idx[5]) ? nullptr : st.slots[idx[1]].data;
    float *stab_out = st.dead_after(idx[2], idx[5]) ? nullptr : st.slots[idx[2]].data;
    float *inv_rms_out = st.dead_after(idx[3], idx[5]) ? nullptr : st.slots[idx[3]].data;
    float *norm_out = st.dead_after(idx[4], idx[5]) ? nullptr : st.slots[idx[4]].data;
    float *out = st.slots[idx[5]].data;

    if (!aligned16(x_ptr) || (res_ptr && !aligned16(res_ptr)) || (res_out && !aligned16(res_out)) ||
        !aligned16(scale_ptr) || !aligned16(out) ||
        (sq_out && !aligned16(sq_out)) || (norm_out && !aligned16(norm_out))) {
        return false;
    }
    if (has_res && !res_out) st.elide_if_dead(add_slot, idx[5]);
    for (unsigned k = 0; k < 5; ++k) st.elide_if_dead(idx[k], idx[5]);

    FusedTask task;
    if (has_res) {
        st.add_read(task, res_a);
        st.add_read(task, res_b);
        task.writes.push_back(add_slot);
    } else {
        st.add_read(task, x_slot);
    }
    st.add_read(task, eps_slot);
    st.add_read(task, scale_slot);
    for (unsigned k = 0; k < 6; ++k) task.writes.push_back(idx[k]);
    if (has_res) {
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_res_rmsnorm_full_vec4(stream, rows, cols, x_ptr, res_ptr, eps_ptr, scale_ptr,
                                         res_out, sq_out, mean_sq_out, stab_out, inv_rms_out,
                                         norm_out, out);
            return status(cudaGetLastError());
        };
    } else {
        task.run = [=](cudaStream_t stream, unsigned) {
            launch_rmsnorm_full_vec4(stream, rows, cols, x_ptr, eps_ptr, scale_ptr,
                                     sq_out, mean_sq_out, stab_out, inv_rms_out, norm_out, out);
            return status(cudaGetLastError());
        };
    }
    st.emit(std::move(task));
    i = idx[5] + 1;
    return true;
}

// Fuse Residual Add + RMSNorm (7 ops -> 1 kernel, F32 & native F16/BF16).
inline bool try_fuse_residual_rmsnorm(ScheduleState &st, uint64_t &i) {
    const auto &s_add = st.slots[i].spec;
    if (!is_flat_op(s_add, HE_ADD, s_add.count) || s_add.count < 4) return false;
    const uint64_t ra = st.eff_a[i], rb = st.eff_b[i];
    if (st.elide_transpose[ra] || st.elide_transpose[rb]) return false;
    const uint32_t dt = st.slots[i].dtype;
    if (st.slots[ra].dtype != dt || st.slots[rb].dtype != dt) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    return try_fuse_rmsnorm_core(st, i, true, i, ra, rb, n1);
}

// Fuse full RMSNorm (6 ops: sq -> mean -> add(eps) -> rsqrt -> mul(x, inv_rms) -> mul(norm, scale)).
inline bool try_fuse_rmsnorm_full(ScheduleState &st, uint64_t &i) {
    return try_fuse_rmsnorm_core(st, i, false, 0, 0, 0, i);
}

// Fuse full RMSNorm backward (d_scale + d_x, 15+ ops) into TWO parallel kernels!
inline bool try_fuse_rmsnorm_bwd(ScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s_dn = st.slots[i].spec;
    if (s_dn.op != HE_MUL || s_dn.rank != 2 || s_dn.left[0] != s_dn.dims[1] ||
        s_dn.left[1] != 1 || s_dn.right[0] != 0 || s_dn.right[1] != 1) {
        return false;
    }
    const uint64_t rows = s_dn.dims[0], cols = s_dn.dims[1], total = rows * cols;
    if (rows < 2 || cols < 4 || cols > 2048 || (cols & 3) != 0) return false;
    const uint64_t dy_slot = st.eff_a[i];
    const uint64_t scale_slot = st.eff_b[i];

    const uint64_t s_dyn = st.next_op(i + 1);
    uint64_t norm_slot = 0, last_dg = 0;
    std::vector<uint64_t> dg_chain;
    if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg))
        return false;

    uint64_t k[12];
    uint64_t cur = st.next_op(last_dg + 1);
    for (unsigned j = 0; j < 12; ++j) {
        if (cur >= st.count) return false;
        k[j] = cur;
        cur = st.next_op(cur + 1);
    }
    const auto &sp0 = st.slots[k[0]].spec;   // dx_direct = mul(d_norm, inv_rms)
    const auto &sp1 = st.slots[k[1]].spec;   // dn_x = mul(d_norm, x)
    const auto &sp2 = st.slots[k[2]].spec;   // d_inv_rms = sum(dn_x)
    const auto &sp3 = st.slots[k[3]].spec;   // y2 = sq(inv_rms)
    const auto &sp4 = st.slots[k[4]].spec;   // y3 = mul(y2, inv_rms)
    const auto &sp5 = st.slots[k[5]].spec;   // slope = mul(y3, -0.5)
    const auto &sp6 = st.slots[k[6]].spec;   // d_stab = mul(d_inv_rms, slope)
    const auto &sp7 = st.slots[k[7]].spec;   // scaled = mul(d_stab, 1/cols)
    const auto &sp8 = st.slots[k[8]].spec;   // d_sq = broadcast(scaled)
    const auto &sp9 = st.slots[k[9]].spec;   // two_x = add(x, x)
    const auto &sp10 = st.slots[k[10]].spec; // dx_sq = mul(d_sq, two_x)
    const auto &sp11 = st.slots[k[11]].spec; // dx = add(dx_direct, dx_sq)

    if (!is_col_bcast_vec4(sp0, HE_MUL, st.slots[i].data, st.slots[k[0]].data) ||
        sp0.dims[0] != rows || sp0.dims[1] != cols || st.eff_a[k[0]] != i) {
        return false;
    }
    const uint64_t inv_rms_slot = st.eff_b[k[0]];
    if (!is_flat_op(sp1, HE_MUL, total)) return false;
    uint64_t x_slot = 0;
    if (st.eff_a[k[1]] == i) x_slot = st.eff_b[k[1]];
    else if (st.eff_b[k[1]] == i) x_slot = st.eff_a[k[1]];
    else return false;

    // Mathematically guarantee norm == x * inv_rms!
    const auto &sp_norm = st.slots[norm_slot].spec;
    if (sp_norm.op != HE_MUL || sp_norm.rank != 2 ||
        sp_norm.dims[0] != rows || sp_norm.dims[1] != cols ||
        sp_norm.left[0] != cols || sp_norm.left[1] != 1 ||
        sp_norm.right[0] != 1 || sp_norm.right[1] != 0 ||
        st.eff_a[norm_slot] != x_slot || st.eff_b[norm_slot] != inv_rms_slot) {
        return false;
    }
    if (sp2.op != HE_SUM || st.eff_a[k[2]] != k[1] ||
        sp2.count != rows || sp2.cols != cols || sp2.inner != 1) {
        return false;
    }
    if (!is_flat_op(sp3, HE_SQUARE, rows) || st.eff_a[k[3]] != inv_rms_slot) return false;
    if (!is_flat_op(sp4, HE_MUL, rows) ||
        !((st.eff_a[k[4]] == k[3] && st.eff_b[k[4]] == inv_rms_slot) ||
          (st.eff_a[k[4]] == inv_rms_slot && st.eff_b[k[4]] == k[3]))) {
        return false;
    }
    if (!is_right_scalar_op(sp5, HE_MUL, rows) || st.eff_a[k[5]] != k[4]) {
        return false;
    }
    const uint64_t coeff1_slot = st.eff_b[k[5]];
    if (coeff1_slot >= i && st.slots[coeff1_slot].spec.op != HE_LEAF) return false;
    if (!is_flat_op(sp6, HE_MUL, rows) ||
        !((st.eff_a[k[6]] == k[2] && st.eff_b[k[6]] == k[5]) ||
          (st.eff_a[k[6]] == k[5] && st.eff_b[k[6]] == k[2]))) {
        return false;
    }
    if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6]) {
        return false;
    }
    const uint64_t coeff2_slot = st.eff_b[k[7]];
    if (coeff2_slot >= i && st.slots[coeff2_slot].spec.op != HE_LEAF) return false;
    if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
        sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) {
        return false;
    }
    if (!is_flat_op(sp9, HE_ADD, total) ||
        st.eff_a[k[9]] != x_slot || st.eff_b[k[9]] != x_slot) {
        return false;
    }
    if (!is_flat_op(sp10, HE_MUL, total) ||
        !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
          (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) {
        return false;
    }
    if (!is_flat_op(sp11, HE_ADD, total) ||
        !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
          (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) {
        return false;
    }

    const uint64_t end_slot = k[11];
    for (size_t j = 0; j + 1 < dg_chain.size(); ++j)
        if (!st.dead_after(dg_chain[j], end_slot)) return false;
    if (!st.dead_after(i, end_slot) || !st.dead_after(s_dyn, end_slot)) return false;
    for (unsigned j = 0; j < 11; ++j)
        if (!st.dead_after(k[j], end_slot)) return false;

    if (st.slots[dy_slot].dtype != HE_DTYPE_F32 || st.slots[norm_slot].dtype != HE_DTYPE_F32 ||
        st.slots[inv_rms_slot].dtype != HE_DTYPE_F32 || st.slots[scale_slot].dtype != HE_DTYPE_F32 ||
        st.slots[coeff1_slot].dtype != HE_DTYPE_F32 || st.slots[coeff2_slot].dtype != HE_DTYPE_F32 ||
        !st.step_holds(i, end_slot, HE_DTYPE_F32)) {
        return false;
    }

    const float *pdy = st.slots[dy_slot].data;
    const float *pnorm = st.slots[norm_slot].data;
    const float *pinv = st.slots[inv_rms_slot].data;
    const float *pgam = st.slots[scale_slot].data;
    const float *pc1 = st.slots[coeff1_slot].data;
    const float *pc2 = st.slots[coeff2_slot].data;
    float *pdg = st.slots[last_dg].data;
    float *pdx = st.slots[k[11]].data;
    if (!aligned16(pdy) || !aligned16(pnorm) || !aligned16(pgam) ||
        !aligned16(pdg) || !aligned16(pdx)) {
        return false;
    }

    for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
    st.elided_slots[i] = 1;
    st.elided_slots[s_dyn] = 1;
    for (unsigned j = 0; j < 11; ++j) st.elided_slots[k[j]] = 1;

    emit_norm_bwd_dgb_task(st, rows, cols, dy_slot, norm_slot, s_dyn, dg_chain, last_dg);
    {
        FusedTask t_dx;
        st.add_read(t_dx, dy_slot);
        st.add_read(t_dx, norm_slot);
        st.add_read(t_dx, inv_rms_slot);
        st.add_read(t_dx, scale_slot);
        st.add_read(t_dx, coeff1_slot);
        st.add_read(t_dx, coeff2_slot);
        t_dx.writes.push_back(i);
        for (unsigned j = 0; j < 12; ++j) t_dx.writes.push_back(k[j]);
        t_dx.run = [=](cudaStream_t stream, unsigned) {
            launch_rmsnorm_bwd_dx_vec4(stream, rows, cols, pdy, pnorm, pinv, pgam, pdx, pc1, pc2);
            return status(cudaGetLastError());
        };
        st.emit(std::move(t_dx));
    }

    i = end_slot + 1;
    return true;
}

// --- Implicit GEMM Conv2d fusion pass ---

// Fuse Unfold -> Matmul [+ RowBias] (Reshapes are already zero-copy aliased) when unfolded
// patches are dead, avoiding O(B * H_out * W_out * Kh * Kw * C_in) im2col VRAM traffic.
inline bool try_fuse_implicit_gemm_conv2d(ScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &su = st.slots[i].spec;
    if (su.op != HE_UNFOLD || su.rank != 4) return false;

    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &sm = st.slots[n1].spec;
    const uint64_t B = su.dims[0], H = su.dims[1], W = su.dims[2], C_in = su.dims[3];
    const uint64_t out_h = su.rows, out_w = su.cols;
    const uint64_t kh = su.left[0], kw = su.left[1];
    const uint64_t M = B * out_h * out_w;
    const uint64_t K = kh * kw * C_in;
    if (sm.op != HE_MATMUL || st.eff_a[n1] != i || sm.rank != 0 ||
        st.elide_transpose[st.eff_b[n1]] ||
        sm.rows != M || sm.inner != K || sm.count != M * sm.cols) {
        return false;
    }

    const uint64_t C_out = sm.cols;
    const uint64_t x_slot = st.eff_a[i];
    const uint64_t w_slot = st.eff_b[n1];

    uint64_t end_slot = n1;
    bool has_bias = false;
    uint64_t bias_slot = 0;
    const uint64_t n2 = st.next_op(n1 + 1);
    if (n2 < st.count && is_row_bcast_2d(st.slots[n2].spec, HE_ADD, M, C_out) &&
        st.eff_a[n2] == n1 && st.dead_after(n1, n2)) {
        has_bias = true;
        bias_slot = st.eff_b[n2];
        end_slot = n2;
    }

    if (!st.dead_after(i, end_slot)) return false;

    st.elided_slots[i] = 1;
    if (has_bias) st.elided_slots[n1] = 1;

    uint64_t stride_h = 1, pad_h = 0, stride_w = 1, pad_w = 0, dil_h = 1, dil_w = 1;
    window_params(su, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);

    const float *px = st.slots[x_slot].data;
    const float *pw = st.slots[w_slot].data;
    const float *pb = has_bias ? st.slots[bias_slot].data : nullptr;
    float *out = st.slots[end_slot].data;

    FusedTask task;
    st.add_read(task, x_slot);
    st.add_read(task, w_slot);
    if (has_bias) st.add_read(task, bias_slot);
    task.writes = {i, n1};
    if (has_bias) task.writes.push_back(n2);
    task.run = [=](cudaStream_t stream, unsigned) {
        launch_implicit_gemm_conv2d(stream, B, H, W, C_in, out_h, out_w, C_out,
                                    kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                                    px, pw, pb, out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = end_slot + 1;
    return true;
}

} // namespace heme
