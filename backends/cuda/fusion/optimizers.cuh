// CUDA fusion passes for multi-tensor Adam/AdamW and SGD parameter updates.
#pragma once

#include "state.cuh"

namespace heme {

// --- Helpers: descend tail, Adam powers, and single-step Adam parameter match ---

// Match descend_into(w, dir, lr, [wd]) starting at `start_pos`.
inline bool match_descend_tail(const ScheduleState &st, uint64_t start_pos, uint64_t n,
                               uint64_t dir_slot, uint64_t &w_in, uint64_t &w_out,
                               uint64_t &lr_slot, bool &has_wd, uint64_t &wd_slot,
                               uint64_t tail_slots[4], unsigned &tail_len) {
    const uint64_t t0 = start_pos;
    if (t0 >= st.count) return false;
    const uint64_t t1 = st.next_op(t0 + 1);
    if (t1 >= st.count) return false;
    const auto &o0 = st.slots[t0].spec;
    const auto &o1 = st.slots[t1].spec;
    if (is_right_scalar_op(o0, HE_MUL, n) && st.eff_a[t0] == dir_slot &&
        is_flat_op(o1, HE_SUB, n) && st.eff_b[t1] == t0) {
        w_in = st.eff_a[t1];
        w_out = t1;
        lr_slot = st.eff_b[t0];
        has_wd = false;
        wd_slot = 0;
        tail_slots[0] = t0;
        tail_slots[1] = t1;
        tail_len = 2;
        return true;
    }
    const uint64_t t2 = st.next_op(t1 + 1);
    const uint64_t t3 = t2 < st.count ? st.next_op(t2 + 1) : st.count;
    if (t3 >= st.count) return false;
    const auto &o2 = st.slots[t2].spec;
    const auto &o3 = st.slots[t3].spec;
    if (is_right_scalar_op(o0, HE_MUL, n) &&
        is_flat_op(o1, HE_ADD, n) && st.eff_a[t1] == dir_slot && st.eff_b[t1] == t0 &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[t2] == t1 &&
        is_flat_op(o3, HE_SUB, n) && st.eff_a[t3] == st.eff_a[t0] && st.eff_b[t3] == t2) {
        w_in = st.eff_a[t3];
        w_out = t3;
        wd_slot = st.eff_b[t0];
        lr_slot = st.eff_b[t2];
        has_wd = true;
        tail_slots[0] = t0;
        tail_slots[1] = t1;
        tail_slots[2] = t2;
        tail_slots[3] = t3;
        tail_len = 4;
        return true;
    }
    return false;
}

// Match the 4 scalar Adam bias-correction power ops: p1 = p1*b1, c1 = 1-p1, p2 = p2*b2, c2 = 1-p2.
inline bool match_adam_powers(const ScheduleState &st, uint64_t pos, uint64_t p_idx[4]) {
    if (pos >= st.count || !is_flat_op(st.slots[pos].spec, HE_MUL, 1)) return false;
    const uint64_t k1 = st.next_op(pos + 1);
    const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
    const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
    if (k3 >= st.count ||
        !is_flat_op(st.slots[k1].spec, HE_SUB, 1) || st.eff_b[k1] != pos ||
        !is_flat_op(st.slots[k2].spec, HE_MUL, 1) ||
        !is_flat_op(st.slots[k3].spec, HE_SUB, 1) || st.eff_b[k3] != k2 ||
        st.eff_a[k1] != st.eff_a[k3]) {
        return false;
    }
    p_idx[0] = pos;
    p_idx[1] = k1;
    p_idx[2] = k2;
    p_idx[3] = k3;
    return true;
}

struct AdamMatch {
    uint64_t n = 0;
    uint64_t grad = 0, m_in = 0, v_in = 0, w_in = 0;
    uint64_t m_out = 0, v_out = 0, w_out = 0;
    uint64_t a1 = 0, a2 = 0, b1 = 0, b2 = 0, c1 = 0, c2 = 0, eps = 0, lr = 0, wd = 0;
    bool has_wd = false;
    uint64_t end_pos = 0;
    uint64_t all_slots[16]{};
    unsigned total_ops = 0;
};

inline bool match_adam_step_at(const ScheduleState &st, uint64_t i, AdamMatch &m) {
    if (!st.training) return false;
    const auto &s = st.slots[i].spec;
    if (!is_flat_op(s, HE_SQUARE, s.count)) return false;
    const uint64_t n = s.count;
    uint64_t idx[16];
    idx[0] = i;
    for (unsigned k = 1; k < 12; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }

    const uint64_t grad = st.eff_a[idx[0]];
    const auto &o1 = st.slots[idx[1]].spec;
    const auto &o2 = st.slots[idx[2]].spec;
    const auto &o3 = st.slots[idx[3]].spec;
    const auto &o4 = st.slots[idx[4]].spec;
    const auto &o5 = st.slots[idx[5]].spec;
    const auto &o6 = st.slots[idx[6]].spec;
    const auto &o7 = st.slots[idx[7]].spec;
    const auto &o8 = st.slots[idx[8]].spec;
    const auto &o9 = st.slots[idx[9]].spec;
    const auto &o10 = st.slots[idx[10]].spec;
    const auto &o11 = st.slots[idx[11]].spec;
    const bool head_ok =
        is_right_scalar_op(o1, HE_MUL, n) && st.eff_a[idx[1]] == grad &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[idx[2]] == idx[0] &&
        is_right_scalar_op(o3, HE_MUL, n) &&
        is_flat_op(o4, HE_ADD, n) && st.eff_a[idx[4]] == idx[3] && st.eff_b[idx[4]] == idx[1] &&
        is_right_scalar_op(o5, HE_MUL, n) &&
        is_flat_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[2] &&
        is_right_scalar_op(o7, HE_DIV, n) && st.eff_a[idx[7]] == idx[4] &&
        is_right_scalar_op(o8, HE_DIV, n) && st.eff_a[idx[8]] == idx[6] &&
        is_flat_op(o9, HE_SQRT, n) && st.eff_a[idx[9]] == idx[8] &&
        is_right_scalar_op(o10, HE_ADD, n) && st.eff_a[idx[10]] == idx[9] &&
        is_flat_op(o11, HE_DIV, n) && st.eff_a[idx[11]] == idx[7] && st.eff_b[idx[11]] == idx[10];
    if (!head_ok) return false;

    uint64_t w_slot = 0, w_out_slot = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, st.next_op(idx[11] + 1), n, idx[11],
                            w_slot, w_out_slot, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out_slot;
    const unsigned total_ops = 12 + tail_len;
    for (unsigned k = 0; k < tail_len; ++k) idx[12 + k] = tail[k];
    for (unsigned k = 0; k + 1 < total_ops; ++k) {
        if (k == 4 || k == 6) continue;
        if (!st.dead_after(idx[k], end_pos)) return false;
    }

    m.n = n;
    m.grad = grad;
    m.m_in = st.eff_a[idx[3]];
    m.v_in = st.eff_a[idx[5]];
    m.w_in = w_slot;
    m.m_out = idx[4];
    m.v_out = idx[6];
    m.w_out = w_out_slot;
    m.a1 = st.eff_b[idx[1]];
    m.a2 = st.eff_b[idx[2]];
    m.b1 = st.eff_b[idx[3]];
    m.b2 = st.eff_b[idx[5]];
    m.c1 = st.eff_b[idx[7]];
    m.c2 = st.eff_b[idx[8]];
    m.eps = st.eff_b[idx[10]];
    m.lr = lr_slot;
    m.wd = wd_slot;
    m.has_wd = has_wd;
    m.end_pos = end_pos;
    m.total_ops = total_ops;
    for (unsigned k = 0; k < total_ops; ++k) m.all_slots[k] = idx[k];
    return true;
}

// Fuse Adam bias-correction powers + up to 16 consecutive Adam/AdamW updates into ONE launch.
inline bool try_fuse_adam_multi(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;

    uint64_t p_idx[4]{};
    const bool has_powers = match_adam_powers(st, i, p_idx);
    uint64_t cur = has_powers ? st.next_op(p_idx[3] + 1) : i;

    AdamMatch matches[max_adam_batch];
    uint32_t match_blocks[max_adam_batch];
    unsigned nmatch = 0;
    uint32_t total_blocks = 0;
    while (cur < st.count && nmatch < max_adam_batch) {
        AdamMatch m{};
        if (!match_adam_step_at(st, cur, m)) break;
        if (has_powers) {
            if (m.b1 != st.eff_b[p_idx[0]] || m.b2 != st.eff_b[p_idx[2]] ||
                m.c1 != p_idx[1] || m.c2 != p_idx[3]) {
                break;
            }
        }
        if (nmatch > 0) {
            const auto &f = matches[0];
            auto is_ext = [&](uint64_t slot) {
                return slot < i || st.slots[slot].spec.op == HE_LEAF;
            };
            if (m.a1 != f.a1 || m.a2 != f.a2 || m.b1 != f.b1 || m.b2 != f.b2 ||
                m.c1 != f.c1 || m.c2 != f.c2 || m.eps != f.eps || m.lr != f.lr ||
                m.has_wd != f.has_wd || (m.has_wd && m.wd != f.wd) ||
                !is_ext(m.grad) || !is_ext(m.m_in) || !is_ext(m.v_in) || !is_ext(m.w_in)) {
                break;
            }
        }
        const uint64_t quads = m.n >> 2;
        const bool vec4 = quads > 0 && aligned16(st.slots[m.grad].data) &&
                          aligned16(st.slots[m.m_in].data) && aligned16(st.slots[m.v_in].data) &&
                          aligned16(st.slots[m.w_in].data) && aligned16(st.slots[m.m_out].data) &&
                          aligned16(st.slots[m.v_out].data) && aligned16(st.slots[m.w_out].data);
        const uint64_t work = vec4 ? quads : m.n;
        const uint32_t blocks = grid_size((work + block_size - 1) / block_size);
        if (blocks == 0 || (nmatch > 0 && total_blocks + blocks > 65535)) break;
        matches[nmatch] = m;
        match_blocks[nmatch++] = blocks;
        total_blocks += blocks;
        cur = st.next_op(m.end_pos + 1);
    }

    if (!has_powers && nmatch == 0) return false;

    AdamMultiBatch batch{};
    batch.count = nmatch;
    batch.has_powers = has_powers ? 1u : 0u;
    FusedTask task;
    if (has_powers) {
        const bool chk1 = st.consume_update_check(p_idx[0]);
        const bool chk2 = st.consume_update_check(p_idx[2]);
        const uint64_t p1_slot = st.eff_a[p_idx[0]];
        const uint64_t b1_slot = st.eff_b[p_idx[0]];
        const uint64_t one_slot = st.eff_a[p_idx[1]];
        const uint64_t p2_slot = st.eff_a[p_idx[2]];
        const uint64_t b2_slot = st.eff_b[p_idx[2]];
        batch.pow_flags = (chk1 ? 1u : 0u) | (chk2 ? 2u : 0u);
        batch.p1 = st.slots[p1_slot].data;
        batch.b1 = st.slots[b1_slot].data;
        batch.one = st.slots[one_slot].data;
        batch.p1_out = st.slots[p_idx[0]].data;
        batch.c1_out = st.slots[p_idx[1]].data;
        batch.p2 = st.slots[p2_slot].data;
        batch.b2 = st.slots[b2_slot].data;
        batch.p2_out = st.slots[p_idx[2]].data;
        batch.c2_out = st.slots[p_idx[3]].data;
        st.add_read(task, p1_slot);
        st.add_read(task, b1_slot);
        st.add_read(task, one_slot);
        st.add_read(task, p2_slot);
        st.add_read(task, b2_slot);
        for (unsigned k = 0; k < 4; ++k) task.writes.push_back(p_idx[k]);
    }

    uint32_t boff = 0;
    if (nmatch > 0) {
        const auto &f = matches[0];
        batch.a1 = st.slots[f.a1].data;
        batch.a2 = st.slots[f.a2].data;
        batch.b1 = st.slots[f.b1].data;
        batch.b2 = st.slots[f.b2].data;
        batch.c1_in = st.slots[f.c1].data;
        batch.c2_in = st.slots[f.c2].data;
        batch.eps = st.slots[f.eps].data;
        batch.lr = st.slots[f.lr].data;
        batch.wd = f.has_wd ? st.slots[f.wd].data : nullptr;
        st.add_read(task, f.a1);
        st.add_read(task, f.a2);
        st.add_read(task, f.b1);
        st.add_read(task, f.b2);
        st.add_read(task, f.eps);
        st.add_read(task, f.lr);
        if (f.has_wd) st.add_read(task, f.wd);
        if (!has_powers) {
            st.add_read(task, f.c1);
            st.add_read(task, f.c2);
        }
        for (unsigned k = 0; k < nmatch; ++k) {
            const auto &m = matches[k];
            const bool chk_m = st.consume_update_check(m.m_out);
            const bool chk_v = st.consume_update_check(m.v_out);
            const bool chk_w = st.consume_update_check(m.w_out);
            AdamTensorDesc &td = batch.t[k];
            td.n = m.n;
            td.grad = st.slots[m.grad].data;
            td.m_in = st.slots[m.m_in].data;
            td.v_in = st.slots[m.v_in].data;
            td.w_in = st.slots[m.w_in].data;
            td.m_out = st.slots[m.m_out].data;
            td.v_out = st.slots[m.v_out].data;
            td.w_out = st.slots[m.w_out].data;
            td.block_start = boff;
            td.num_blocks = static_cast<uint16_t>(match_blocks[k]);
            td.flags = static_cast<uint16_t>((chk_m ? 1u : 0u) | (chk_v ? 2u : 0u) | (chk_w ? 4u : 0u));
            boff += match_blocks[k];
            st.add_read(task, m.grad);
            st.add_read(task, m.m_in);
            st.add_read(task, m.v_in);
            st.add_read(task, m.w_in);
            for (unsigned u = 0; u < m.total_ops; ++u) task.writes.push_back(m.all_slots[u]);
        }
    }

    int *inv = st.invalid;
    const unsigned grid = nmatch > 0 ? boff : 1u;
    const unsigned threads = nmatch > 0 ? block_size : 1u;
    task.run = [=](cudaStream_t stream, unsigned) {
        adam_multi_step_kernel<<<grid, threads, 0, stream>>>(batch, inv);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = (nmatch > 0 ? matches[nmatch - 1].end_pos : p_idx[3]) + 1;
    return true;
}

struct SgdMatch {
    uint64_t n = 0;
    uint64_t grad = 0, m_in = 0, w_in = 0;
    uint64_t m_out = 0, w_out = 0;
    uint64_t beta = 0, lr = 0;
    bool has_mom = false;
    uint64_t end_pos = 0;
    uint64_t all_slots[4]{};
    unsigned total_ops = 0;
};

inline bool match_sgd_step_at(const ScheduleState &st, uint64_t i, SgdMatch &m) {
    const auto &s = st.slots[i].spec;
    if (!st.training || !is_right_scalar_op(s, HE_MUL, s.count)) return false;
    const uint64_t n = s.count;
    const uint64_t k1 = st.next_op(i + 1);
    if (k1 < st.count && is_flat_op(st.slots[k1].spec, HE_SUB, n) &&
        st.eff_b[k1] == i && st.dead_after(i, k1)) {
        m.n = n;
        m.grad = st.eff_a[i];
        m.w_in = st.eff_a[k1];
        m.w_out = k1;
        m.lr = st.eff_b[i];
        m.has_mom = false;
        m.end_pos = k1;
        m.all_slots[0] = i;
        m.all_slots[1] = k1;
        m.total_ops = 2;
        return true;
    }
    const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
    const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
    if (k3 < st.count &&
        is_flat_op(st.slots[k1].spec, HE_ADD, n) && st.eff_a[k1] == i &&
        is_right_scalar_op(st.slots[k2].spec, HE_MUL, n) && st.eff_a[k2] == k1 &&
        is_flat_op(st.slots[k3].spec, HE_SUB, n) && st.eff_b[k3] == k2 &&
        st.dead_after(i, k3) && st.dead_after(k2, k3)) {
        m.n = n;
        m.m_in = st.eff_a[i];
        m.beta = st.eff_b[i];
        m.grad = st.eff_b[k1];
        m.m_out = k1;
        m.lr = st.eff_b[k2];
        m.w_in = st.eff_a[k3];
        m.w_out = k3;
        m.has_mom = true;
        m.end_pos = k3;
        m.all_slots[0] = i;
        m.all_slots[1] = k1;
        m.all_slots[2] = k2;
        m.all_slots[3] = k3;
        m.total_ops = 4;
        return true;
    }
    return false;
}

// Fuse up to 32 consecutive SGD / SGD+momentum parameter updates into ONE multi-tensor launch.
inline bool try_fuse_sgd_step(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    SgdMatch matches[max_sgd_batch];
    uint32_t match_blocks[max_sgd_batch];
    unsigned nmatch = 0;
    uint32_t total_blocks = 0;
    uint64_t cur = i;
    while (cur < st.count && nmatch < max_sgd_batch) {
        SgdMatch m{};
        if (!match_sgd_step_at(st, cur, m)) break;
        if (nmatch > 0) {
            const auto &f = matches[0];
            auto is_ext = [&](uint64_t slot) {
                return slot < i || st.slots[slot].spec.op == HE_LEAF;
            };
            if (m.has_mom != f.has_mom || m.lr != f.lr || (m.has_mom && m.beta != f.beta) ||
                !is_ext(m.grad) || !is_ext(m.w_in) || (m.has_mom && !is_ext(m.m_in))) {
                break;
            }
        }
        const uint64_t quads = m.n >> 2;
        const bool vec4 = quads > 0 && aligned16(st.slots[m.grad].data) &&
                          aligned16(st.slots[m.w_in].data) && aligned16(st.slots[m.w_out].data) &&
                          (!m.has_mom || (aligned16(st.slots[m.m_in].data) &&
                                          aligned16(st.slots[m.m_out].data)));
        const uint64_t work = vec4 ? quads : m.n;
        const uint32_t blocks = grid_size((work + block_size - 1) / block_size);
        if (blocks == 0 || (nmatch > 0 && total_blocks + blocks > 65535)) break;
        matches[nmatch] = m;
        match_blocks[nmatch++] = blocks;
        total_blocks += blocks;
        cur = st.next_op(m.end_pos + 1);
    }
    if (nmatch == 0) return false;

    if (nmatch == 1) {
        const auto &m = matches[0];
        const bool chk_m = m.has_mom ? st.consume_update_check(m.m_out) : false;
        const bool chk_w = st.consume_update_check(m.w_out);
        FusedTask task;
        st.add_read(task, m.grad);
        if (m.has_mom) {
            st.add_read(task, m.m_in);
            st.add_read(task, m.beta);
        }
        st.add_read(task, m.w_in);
        st.add_read(task, m.lr);
        for (unsigned u = 0; u < m.total_ops; ++u) task.writes.push_back(m.all_slots[u]);
        const float *pg = st.slots[m.grad].data;
        const float *pm = m.has_mom ? st.slots[m.m_in].data : nullptr;
        const float *pw = st.slots[m.w_in].data;
        float *om = m.has_mom ? st.slots[m.m_out].data : nullptr;
        float *ow = st.slots[m.w_out].data;
        const float *beta = m.has_mom ? st.slots[m.beta].data : nullptr;
        const float *lr = st.slots[m.lr].data;
        int *inv = st.invalid;
        const uint64_t n = m.n;
        const unsigned blocks = match_blocks[0];
        task.run = [=](cudaStream_t stream, unsigned) {
            sgd_step_kernel<<<blocks, block_size, 0, stream>>>(
                n, pg, pm, pw, om, ow, beta, lr, chk_m, chk_w, inv);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = m.end_pos + 1;
        return true;
    }

    SgdMultiBatch batch{};
    batch.count = nmatch;
    batch.has_mom = matches[0].has_mom ? 1u : 0u;
    batch.beta = matches[0].has_mom ? st.slots[matches[0].beta].data : nullptr;
    batch.lr = st.slots[matches[0].lr].data;
    FusedTask task;
    if (matches[0].has_mom) st.add_read(task, matches[0].beta);
    st.add_read(task, matches[0].lr);
    uint32_t boff = 0;
    for (unsigned k = 0; k < nmatch; ++k) {
        const auto &m = matches[k];
        const bool chk_m = m.has_mom ? st.consume_update_check(m.m_out) : false;
        const bool chk_w = st.consume_update_check(m.w_out);
        SgdTensorDesc &td = batch.t[k];
        td.n = m.n;
        td.grad = st.slots[m.grad].data;
        td.m_in = m.has_mom ? st.slots[m.m_in].data : nullptr;
        td.w_in = st.slots[m.w_in].data;
        td.m_out = m.has_mom ? st.slots[m.m_out].data : nullptr;
        td.w_out = st.slots[m.w_out].data;
        td.block_start = boff;
        td.num_blocks = static_cast<uint16_t>(match_blocks[k]);
        td.flags = static_cast<uint16_t>((chk_m ? 1u : 0u) | (chk_w ? 2u : 0u));
        boff += match_blocks[k];
        st.add_read(task, m.grad);
        if (m.has_mom) st.add_read(task, m.m_in);
        st.add_read(task, m.w_in);
        for (unsigned u = 0; u < m.total_ops; ++u) task.writes.push_back(m.all_slots[u]);
    }
    int *inv = st.invalid;
    task.run = [=](cudaStream_t stream, unsigned) {
        sgd_multi_step_kernel<<<boff, block_size, 0, stream>>>(batch, inv);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = matches[nmatch - 1].end_pos + 1;
    return true;
}

// Fuse AMSGrad (Adam with amsgrad=true) parameter updates during training.
inline bool try_fuse_amsgrad_step(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s = st.slots[i].spec;
    if (!is_flat_op(s, HE_SQUARE, s.count)) return false;
    const uint64_t n = s.count;
    uint64_t idx[13];
    idx[0] = i;
    for (unsigned k = 1; k < 13; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const uint64_t grad = st.eff_a[idx[0]];
    const auto &o1 = st.slots[idx[1]].spec;
    const auto &o2 = st.slots[idx[2]].spec;
    const auto &o3 = st.slots[idx[3]].spec;
    const auto &o4 = st.slots[idx[4]].spec;
    const auto &o5 = st.slots[idx[5]].spec;
    const auto &o6 = st.slots[idx[6]].spec;
    const auto &o7 = st.slots[idx[7]].spec;
    const auto &o8 = st.slots[idx[8]].spec;
    const auto &o9 = st.slots[idx[9]].spec;
    const auto &o10 = st.slots[idx[10]].spec;
    const auto &o11 = st.slots[idx[11]].spec;
    const auto &o12 = st.slots[idx[12]].spec;
    const bool head_ok =
        is_right_scalar_op(o1, HE_MUL, n) && st.eff_a[idx[1]] == grad &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[idx[2]] == idx[0] &&
        is_right_scalar_op(o3, HE_MUL, n) &&
        is_flat_op(o4, HE_ADD, n) && st.eff_a[idx[4]] == idx[3] && st.eff_b[idx[4]] == idx[1] &&
        is_right_scalar_op(o5, HE_MUL, n) &&
        is_flat_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[2] &&
        is_right_scalar_op(o7, HE_DIV, n) && st.eff_a[idx[7]] == idx[4] &&
        is_flat_op(o8, HE_MAX, n) && st.eff_b[idx[8]] == idx[6] &&
        is_right_scalar_op(o9, HE_DIV, n) && st.eff_a[idx[9]] == idx[8] &&
        is_flat_op(o10, HE_SQRT, n) && st.eff_a[idx[10]] == idx[9] &&
        is_right_scalar_op(o11, HE_ADD, n) && st.eff_a[idx[11]] == idx[10] &&
        is_flat_op(o12, HE_DIV, n) && st.eff_a[idx[12]] == idx[7] && st.eff_b[idx[12]] == idx[11];
    if (!head_ok) return false;

    uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, st.next_op(idx[12] + 1), n, idx[12],
                            w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out;
    for (unsigned k = 0; k < 13; ++k) {
        if (k == 4 || k == 6 || k == 8) continue;
        if (!st.dead_after(idx[k], end_pos)) return false;
    }
    for (unsigned k = 0; k + 1 < tail_len; ++k) {
        if (!st.dead_after(tail[k], end_pos)) return false;
    }

    const uint32_t flags =
        (st.consume_update_check(idx[4]) ? 1u : 0u) |
        (st.consume_update_check(idx[6]) ? 2u : 0u) |
        (st.consume_update_check(idx[8]) ? 4u : 0u) |
        (st.consume_update_check(w_out) ? 8u : 0u);

    const uint64_t m_in = st.eff_a[idx[3]];
    const uint64_t v_in = st.eff_a[idx[5]];
    const uint64_t vm_in = st.eff_a[idx[8]];
    const uint64_t a1_slot = st.eff_b[idx[1]];
    const uint64_t a2_slot = st.eff_b[idx[2]];
    const uint64_t b1_slot = st.eff_b[idx[3]];
    const uint64_t b2_slot = st.eff_b[idx[5]];
    const uint64_t c1_slot = st.eff_b[idx[7]];
    const uint64_t c2_slot = st.eff_b[idx[9]];
    const uint64_t eps_slot = st.eff_b[idx[11]];

    FusedTask task;
    st.add_read(task, grad);
    st.add_read(task, m_in);
    st.add_read(task, v_in);
    st.add_read(task, vm_in);
    st.add_read(task, w_in);
    st.add_read(task, a1_slot);
    st.add_read(task, a2_slot);
    st.add_read(task, b1_slot);
    st.add_read(task, b2_slot);
    st.add_read(task, c1_slot);
    st.add_read(task, c2_slot);
    st.add_read(task, eps_slot);
    st.add_read(task, lr_slot);
    if (has_wd) st.add_read(task, wd_slot);
    for (unsigned k = 0; k < 13; ++k) task.writes.push_back(idx[k]);
    for (unsigned k = 0; k < tail_len; ++k) task.writes.push_back(tail[k]);

    const float *pg = st.slots[grad].data;
    const float *pm = st.slots[m_in].data;
    const float *pv = st.slots[v_in].data;
    const float *pvm = st.slots[vm_in].data;
    const float *pw = st.slots[w_in].data;
    float *om = st.slots[idx[4]].data;
    float *ov = st.slots[idx[6]].data;
    float *ovm = st.slots[idx[8]].data;
    float *ow = st.slots[w_out].data;
    const float *pa1 = st.slots[a1_slot].data;
    const float *pa2 = st.slots[a2_slot].data;
    const float *pb1 = st.slots[b1_slot].data;
    const float *pb2 = st.slots[b2_slot].data;
    const float *pc1 = st.slots[c1_slot].data;
    const float *pc2 = st.slots[c2_slot].data;
    const float *peps = st.slots[eps_slot].data;
    const float *plr = st.slots[lr_slot].data;
    const float *pwd = has_wd ? st.slots[wd_slot].data : nullptr;
    int *inv = st.invalid;
    task.run = [=](cudaStream_t stream, unsigned) {
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        amsgrad_step_kernel<<<blocks, block_size, 0, stream>>>(
            n, pg, pm, pv, pvm, pw, om, ov, ovm, ow,
            pa1, pa2, pb1, pb2, pc1, pc2, peps, plr, pwd, flags, inv);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = end_pos + 1;
    return true;
}

// Fuse Lion parameter updates during training.
inline bool try_fuse_lion_step(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_right_scalar_op(s0, HE_MUL, n)) return false;

    uint64_t idx[7];
    idx[0] = i;
    for (unsigned k = 1; k < 7; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const uint64_t m_in = st.eff_a[idx[0]];
    const auto &o1 = st.slots[idx[1]].spec;
    const auto &o2 = st.slots[idx[2]].spec;
    const auto &o3 = st.slots[idx[3]].spec;
    const auto &o4 = st.slots[idx[4]].spec;
    const auto &o5 = st.slots[idx[5]].spec;
    const auto &o6 = st.slots[idx[6]].spec;
    const uint64_t grad = st.eff_a[idx[1]];
    const bool head_ok =
        is_right_scalar_op(o1, HE_MUL, n) &&
        is_flat_op(o2, HE_ADD, n) && st.eff_a[idx[2]] == idx[0] && st.eff_b[idx[2]] == idx[1] &&
        is_flat_op(o3, HE_SIGN, n) && st.eff_a[idx[3]] == idx[2] &&
        is_right_scalar_op(o4, HE_MUL, n) && st.eff_a[idx[4]] == m_in &&
        is_right_scalar_op(o5, HE_MUL, n) && st.eff_a[idx[5]] == grad &&
        is_flat_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[4] && st.eff_b[idx[6]] == idx[5];
    if (!head_ok) return false;

    uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, st.next_op(idx[6] + 1), n, idx[3],
                            w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out;
    for (unsigned k = 0; k < 6; ++k) {
        if (!st.dead_after(idx[k], end_pos)) return false;
    }
    for (unsigned k = 0; k + 1 < tail_len; ++k) {
        if (!st.dead_after(tail[k], end_pos)) return false;
    }

    const bool chk_m = st.consume_update_check(idx[6]);
    const bool chk_w = st.consume_update_check(w_out);

    const uint64_t b1_slot = st.eff_b[idx[0]];
    const uint64_t a1_slot = st.eff_b[idx[1]];
    const uint64_t b2_slot = st.eff_b[idx[4]];
    const uint64_t a2_slot = st.eff_b[idx[5]];

    FusedTask task;
    st.add_read(task, grad);
    st.add_read(task, m_in);
    st.add_read(task, w_in);
    st.add_read(task, b1_slot);
    st.add_read(task, a1_slot);
    st.add_read(task, b2_slot);
    st.add_read(task, a2_slot);
    st.add_read(task, lr_slot);
    if (has_wd) st.add_read(task, wd_slot);
    for (unsigned k = 0; k < 7; ++k) task.writes.push_back(idx[k]);
    for (unsigned k = 0; k < tail_len; ++k) task.writes.push_back(tail[k]);

    const float *pg = st.slots[grad].data;
    const float *pm = st.slots[m_in].data;
    const float *pw = st.slots[w_in].data;
    float *om = st.slots[idx[6]].data;
    float *ow = st.slots[w_out].data;
    const float *pb1 = st.slots[b1_slot].data;
    const float *pa1 = st.slots[a1_slot].data;
    const float *pb2 = st.slots[b2_slot].data;
    const float *pa2 = st.slots[a2_slot].data;
    const float *plr = st.slots[lr_slot].data;
    const float *pwd = has_wd ? st.slots[wd_slot].data : nullptr;
    int *inv = st.invalid;
    task.run = [=](cudaStream_t stream, unsigned) {
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        lion_step_kernel<<<blocks, block_size, 0, stream>>>(
            n, pg, pm, pw, om, ow, pb1, pa1, pb2, pa2, plr, pwd, chk_m, chk_w, inv);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = end_pos + 1;
    return true;
}

// Fuse Adagrad parameter updates during training.
inline bool try_fuse_adagrad_step(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_flat_op(s0, HE_SQUARE, n)) return false;

    uint64_t idx[5];
    idx[0] = i;
    for (unsigned k = 1; k < 5; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count) return false;
    }
    const uint64_t grad = st.eff_a[idx[0]];
    const auto &o1 = st.slots[idx[1]].spec;
    const auto &o2 = st.slots[idx[2]].spec;
    const auto &o3 = st.slots[idx[3]].spec;
    const auto &o4 = st.slots[idx[4]].spec;
    const bool head_ok =
        is_flat_op(o1, HE_ADD, n) && st.eff_b[idx[1]] == idx[0] &&
        is_flat_op(o2, HE_SQRT, n) && st.eff_a[idx[2]] == idx[1] &&
        is_right_scalar_op(o3, HE_ADD, n) && st.eff_a[idx[3]] == idx[2] &&
        is_flat_op(o4, HE_DIV, n) && st.eff_a[idx[4]] == grad && st.eff_b[idx[4]] == idx[3];
    if (!head_ok) return false;

    uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, st.next_op(idx[4] + 1), n, idx[4],
                            w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out;
    for (unsigned k = 0; k < 5; ++k) {
        if (k == 1) continue;
        if (!st.dead_after(idx[k], end_pos)) return false;
    }
    for (unsigned k = 0; k + 1 < tail_len; ++k) {
        if (!st.dead_after(tail[k], end_pos)) return false;
    }

    const bool chk_acc = st.consume_update_check(idx[1]);
    const bool chk_w = st.consume_update_check(w_out);

    const uint64_t acc_in = st.eff_a[idx[1]];
    const uint64_t eps_slot = st.eff_b[idx[3]];

    FusedTask task;
    st.add_read(task, grad);
    st.add_read(task, acc_in);
    st.add_read(task, w_in);
    st.add_read(task, eps_slot);
    st.add_read(task, lr_slot);
    if (has_wd) st.add_read(task, wd_slot);
    for (unsigned k = 0; k < 5; ++k) task.writes.push_back(idx[k]);
    for (unsigned k = 0; k < tail_len; ++k) task.writes.push_back(tail[k]);

    const float *pg = st.slots[grad].data;
    const float *pacc = st.slots[acc_in].data;
    const float *pw = st.slots[w_in].data;
    float *oacc = st.slots[idx[1]].data;
    float *ow = st.slots[w_out].data;
    const float *peps = st.slots[eps_slot].data;
    const float *plr = st.slots[lr_slot].data;
    const float *pwd = has_wd ? st.slots[wd_slot].data : nullptr;
    int *inv = st.invalid;
    task.run = [=](cudaStream_t stream, unsigned) {
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        adagrad_step_kernel<<<blocks, block_size, 0, stream>>>(
            n, pg, pacc, pw, oacc, ow, peps, plr, pwd, chk_acc, chk_w, inv);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = end_pos + 1;
    return true;
}

// Fuse RMSprop (standard, centered, with/without momentum & weight decay) updates during training.
inline bool try_fuse_rmsprop_step(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_flat_op(s0, HE_SQUARE, n)) return false;

    uint64_t head[4];
    head[0] = i;
    for (unsigned k = 1; k < 4; ++k) {
        head[k] = st.next_op(head[k - 1] + 1);
        if (head[k] >= st.count) return false;
    }
    const uint64_t grad = st.eff_a[head[0]];
    const auto &o1 = st.slots[head[1]].spec;
    const auto &o2 = st.slots[head[2]].spec;
    const auto &o3 = st.slots[head[3]].spec;
    if (!is_right_scalar_op(o1, HE_MUL, n) || st.eff_a[head[1]] != head[0] ||
        !is_right_scalar_op(o2, HE_MUL, n) ||
        !is_flat_op(o3, HE_ADD, n) || st.eff_a[head[3]] != head[2] || st.eff_b[head[3]] != head[1]) {
        return false;
    }
    const uint64_t sq_in = st.eff_a[head[2]];
    const uint64_t sq_out = head[3];
    const uint64_t alpha_slot = st.eff_b[head[2]];
    const uint64_t oma_slot = st.eff_b[head[1]];

    std::vector<uint64_t> all_slots = {head[0], head[1], head[2], head[3]};
    std::vector<uint64_t> dead_slots = {head[0], head[1], head[2]};

    uint64_t cur = st.next_op(head[3] + 1);
    if (cur >= st.count) return false;

    bool centered = false;
    uint64_t gavg_in = 0, gavg_out = 0, floor_slot = 0;
    uint64_t var_slot = sq_out;
    if (is_right_scalar_op(st.slots[cur].spec, HE_MUL, n) &&
        st.eff_a[cur] == grad && st.eff_b[cur] == oma_slot) {
        uint64_t c[6];
        c[0] = cur;
        for (unsigned k = 1; k < 6; ++k) {
            c[k] = st.next_op(c[k - 1] + 1);
            if (c[k] >= st.count) return false;
        }
        if (!is_right_scalar_op(st.slots[c[1]].spec, HE_MUL, n) ||
            st.eff_b[c[1]] != alpha_slot ||
            !is_flat_op(st.slots[c[2]].spec, HE_ADD, n) ||
            st.eff_a[c[2]] != c[1] || st.eff_b[c[2]] != c[0] ||
            !is_flat_op(st.slots[c[3]].spec, HE_SQUARE, n) ||
            st.eff_a[c[3]] != c[2] ||
            !is_flat_op(st.slots[c[4]].spec, HE_SUB, n) ||
            st.eff_a[c[4]] != sq_out || st.eff_b[c[4]] != c[3] ||
            !is_right_scalar_op(st.slots[c[5]].spec, HE_MAX, n) ||
            st.eff_a[c[5]] != c[4]) {
            return false;
        }
        centered = true;
        gavg_in = st.eff_a[c[1]];
        gavg_out = c[2];
        floor_slot = st.eff_b[c[5]];
        var_slot = c[5];
        for (unsigned k = 0; k < 6; ++k) all_slots.push_back(c[k]);
        dead_slots.push_back(c[0]);
        dead_slots.push_back(c[1]);
        dead_slots.push_back(c[3]);
        dead_slots.push_back(c[4]);
        dead_slots.push_back(c[5]);
        cur = st.next_op(c[5] + 1);
    }

    uint64_t r_slot = cur;
    uint64_t d_slot = r_slot < st.count ? st.next_op(r_slot + 1) : st.count;
    uint64_t sd_slot = d_slot < st.count ? st.next_op(d_slot + 1) : st.count;
    if (sd_slot >= st.count) return false;
    if (!is_flat_op(st.slots[r_slot].spec, HE_SQRT, n) ||
        st.eff_a[r_slot] != var_slot ||
        !is_right_scalar_op(st.slots[d_slot].spec, HE_ADD, n) ||
        st.eff_a[d_slot] != r_slot ||
        !is_flat_op(st.slots[sd_slot].spec, HE_DIV, n) ||
        st.eff_a[sd_slot] != grad || st.eff_b[sd_slot] != d_slot) {
        return false;
    }
    const uint64_t eps_slot = st.eff_b[d_slot];
    all_slots.push_back(r_slot);
    all_slots.push_back(d_slot);
    all_slots.push_back(sd_slot);
    dead_slots.push_back(r_slot);
    dead_slots.push_back(d_slot);
    dead_slots.push_back(sd_slot);

    cur = st.next_op(sd_slot + 1);
    if (cur >= st.count) return false;

    bool has_mom = false;
    uint64_t mom_in = 0, mom_out = 0, mom_slot = 0;
    uint64_t dir_slot = sd_slot;
    const uint64_t m1 = st.next_op(cur + 1);
    if (m1 < st.count &&
        is_right_scalar_op(st.slots[cur].spec, HE_MUL, n) &&
        is_flat_op(st.slots[m1].spec, HE_ADD, n) &&
        st.eff_a[m1] == cur && st.eff_b[m1] == sd_slot) {
        has_mom = true;
        mom_in = st.eff_a[cur];
        mom_slot = st.eff_b[cur];
        mom_out = m1;
        dir_slot = m1;
        all_slots.push_back(cur);
        all_slots.push_back(m1);
        dead_slots.push_back(cur);
        cur = st.next_op(m1 + 1);
    }

    uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, cur, n, dir_slot,
                            w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
        return false;
    }
    const uint64_t end_pos = w_out;
    for (uint64_t ds : dead_slots) {
        if (!st.dead_after(ds, end_pos)) return false;
    }
    for (unsigned k = 0; k + 1 < tail_len; ++k) {
        if (!st.dead_after(tail[k], end_pos)) return false;
    }

    const uint32_t flags =
        (st.consume_update_check(sq_out) ? 1u : 0u) |
        (centered && st.consume_update_check(gavg_out) ? 2u : 0u) |
        (has_mom && st.consume_update_check(mom_out) ? 4u : 0u) |
        (st.consume_update_check(w_out) ? 8u : 0u);

    FusedTask task;
    st.add_read(task, grad);
    st.add_read(task, sq_in);
    if (centered) {
        st.add_read(task, gavg_in);
        st.add_read(task, floor_slot);
    }
    if (has_mom) {
        st.add_read(task, mom_in);
        st.add_read(task, mom_slot);
    }
    st.add_read(task, w_in);
    st.add_read(task, alpha_slot);
    st.add_read(task, oma_slot);
    st.add_read(task, eps_slot);
    st.add_read(task, lr_slot);
    if (has_wd) st.add_read(task, wd_slot);
    for (uint64_t sl : all_slots) task.writes.push_back(sl);
    for (unsigned k = 0; k < tail_len; ++k) task.writes.push_back(tail[k]);

    const float *pg = st.slots[grad].data;
    const float *psq = st.slots[sq_in].data;
    const float *pga = centered ? st.slots[gavg_in].data : nullptr;
    const float *pmom = has_mom ? st.slots[mom_in].data : nullptr;
    const float *pw = st.slots[w_in].data;
    float *osq = st.slots[sq_out].data;
    float *oga = centered ? st.slots[gavg_out].data : nullptr;
    float *omom = has_mom ? st.slots[mom_out].data : nullptr;
    float *ow = st.slots[w_out].data;
    const float *palpha = st.slots[alpha_slot].data;
    const float *poma = st.slots[oma_slot].data;
    const float *pfloor = centered ? st.slots[floor_slot].data : nullptr;
    const float *peps = st.slots[eps_slot].data;
    const float *pmcoeff = has_mom ? st.slots[mom_slot].data : nullptr;
    const float *plr = st.slots[lr_slot].data;
    const float *pwd = has_wd ? st.slots[wd_slot].data : nullptr;
    int *inv = st.invalid;
    task.run = [=](cudaStream_t stream, unsigned) {
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        rmsprop_step_kernel<<<blocks, block_size, 0, stream>>>(
            n, pg, psq, pga, pmom, pw, osq, oga, omom, ow,
            palpha, poma, pfloor, peps, pmcoeff, plr, pwd, flags, inv);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = end_pos + 1;
    return true;
}

} // namespace heme
