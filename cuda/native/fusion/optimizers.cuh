// CUDA fusion passes for multi-tensor Adam/AdamW and SGD parameter updates.
#pragma once

#include "state.cuh"

namespace heme {

// --- Helper: single-step Adam parameter match ---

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
    if (!is_flat_unary_op(s, HE_SQUARE, s.count)) return false;
    const uint64_t n = s.count;
    uint64_t idx[16];
    idx[0] = i;
    unsigned got = 1;
    while (got < 16) {
        const uint64_t nxt = st.next_op(idx[got - 1] + 1);
        if (nxt >= st.count) break;
        idx[got++] = nxt;
    }
    if (got < 14) return false;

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
        is_right_scalar_op(o1, HE_MUL, n) && o1.a == grad &&
        is_right_scalar_op(o2, HE_MUL, n) && o2.a == idx[0] &&
        is_right_scalar_op(o3, HE_MUL, n) &&
        is_flat_binary_op(o4, HE_ADD, n) && o4.a == idx[3] && o4.b == idx[1] &&
        is_right_scalar_op(o5, HE_MUL, n) &&
        is_flat_binary_op(o6, HE_ADD, n) && o6.a == idx[5] && o6.b == idx[2] &&
        is_right_scalar_op(o7, HE_DIV, n) && o7.a == idx[4] &&
        is_right_scalar_op(o8, HE_DIV, n) && o8.a == idx[6] &&
        is_flat_unary_op(o9, HE_SQRT, n) && o9.a == idx[8] &&
        is_right_scalar_op(o10, HE_ADD, n) && o10.a == idx[9] &&
        is_flat_binary_op(o11, HE_DIV, n) && o11.a == idx[7] && o11.b == idx[10];
    if (!head_ok) return false;

    bool matched = false;
    bool has_wd = false;
    uint64_t end_pos = 0, w_slot = 0, lr_slot = 0, wd_slot = 0, w_out_slot = 0;
    const auto &o12 = st.slots[idx[12]].spec;
    const auto &o13 = st.slots[idx[13]].spec;
    if (is_right_scalar_op(o12, HE_MUL, n) && o12.a == idx[11] &&
        is_flat_binary_op(o13, HE_SUB, n) && o13.b == idx[12]) {
        w_slot = o13.a;
        lr_slot = o12.b;
        w_out_slot = idx[13];
        end_pos = idx[13];
        matched = true;
    } else if (got == 16) {
        const auto &o14 = st.slots[idx[14]].spec;
        const auto &o15 = st.slots[idx[15]].spec;
        if (is_right_scalar_op(o12, HE_MUL, n) &&
            is_flat_binary_op(o13, HE_ADD, n) && o13.a == idx[11] && o13.b == idx[12] &&
            is_right_scalar_op(o14, HE_MUL, n) && o14.a == idx[13] &&
            is_flat_binary_op(o15, HE_SUB, n) && o15.a == o12.a && o15.b == idx[14]) {
            w_slot = o15.a;
            wd_slot = o12.b;
            lr_slot = o14.b;
            w_out_slot = idx[15];
            end_pos = idx[15];
            has_wd = true;
            matched = true;
        }
    }
    if (!matched) return false;

    const unsigned total_ops = has_wd ? 16 : 14;
    for (unsigned k = 0; k + 1 < total_ops; ++k) {
        if (k == 4 || k == 6) continue;
        if (!st.dead_after(idx[k], end_pos)) return false;
    }

    m.n = n;
    m.grad = grad;
    m.m_in = o3.a;
    m.v_in = o5.a;
    m.w_in = w_slot;
    m.m_out = idx[4];
    m.v_out = idx[6];
    m.w_out = w_out_slot;
    m.a1 = o1.b;
    m.a2 = o2.b;
    m.b1 = o3.b;
    m.b2 = o5.b;
    m.c1 = o7.b;
    m.c2 = o8.b;
    m.eps = o10.b;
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

    bool has_powers = false;
    uint64_t p_idx[4]{};
    uint64_t cur = i;
    const auto &s = st.slots[i].spec;
    if (is_flat_binary_op(s, HE_MUL, 1)) {
        const uint64_t k1 = st.next_op(i + 1);
        const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
        const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
        if (k3 < st.count &&
            is_flat_binary_op(st.slots[k1].spec, HE_SUB, 1) && st.slots[k1].spec.b == i &&
            is_flat_binary_op(st.slots[k2].spec, HE_MUL, 1) &&
            is_flat_binary_op(st.slots[k3].spec, HE_SUB, 1) && st.slots[k3].spec.b == k2 &&
            st.slots[k1].spec.a == st.slots[k3].spec.a) {
            has_powers = true;
            p_idx[0] = i;
            p_idx[1] = k1;
            p_idx[2] = k2;
            p_idx[3] = k3;
            cur = st.next_op(k3 + 1);
        }
    }

    AdamMatch matches[max_adam_batch];
    uint32_t match_blocks[max_adam_batch];
    unsigned nmatch = 0;
    uint32_t total_blocks = 0;
    while (cur < st.count && nmatch < max_adam_batch) {
        AdamMatch m{};
        if (!match_adam_step_at(st, cur, m)) break;
        if (has_powers) {
            if (m.b1 != st.slots[p_idx[0]].spec.b || m.b2 != st.slots[p_idx[2]].spec.b ||
                m.c1 != p_idx[1] || m.c2 != p_idx[3]) {
                break;
            }
        }
        if (nmatch > 0) {
            const auto &f = matches[0];
            if (m.a1 != f.a1 || m.a2 != f.a2 || m.b1 != f.b1 || m.b2 != f.b2 ||
                m.c1 != f.c1 || m.c2 != f.c2 || m.eps != f.eps || m.lr != f.lr ||
                m.has_wd != f.has_wd || (m.has_wd && m.wd != f.wd)) {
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
        batch.pow_flags = (chk1 ? 1u : 0u) | (chk2 ? 2u : 0u);
        batch.p1 = st.slots[st.slots[p_idx[0]].spec.a].data;
        batch.b1 = st.slots[st.slots[p_idx[0]].spec.b].data;
        batch.one = st.slots[st.slots[p_idx[1]].spec.a].data;
        batch.p1_out = st.slots[p_idx[0]].data;
        batch.c1_out = st.slots[p_idx[1]].data;
        batch.p2 = st.slots[st.slots[p_idx[2]].spec.a].data;
        batch.b2 = st.slots[st.slots[p_idx[2]].spec.b].data;
        batch.p2_out = st.slots[p_idx[2]].data;
        batch.c2_out = st.slots[p_idx[3]].data;
        st.add_read(task, st.slots[p_idx[0]].spec.a);
        st.add_read(task, st.slots[p_idx[0]].spec.b);
        st.add_read(task, st.slots[p_idx[1]].spec.a);
        st.add_read(task, st.slots[p_idx[2]].spec.a);
        st.add_read(task, st.slots[p_idx[2]].spec.b);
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

// Fuse SGD and SGD+momentum updates during training.
inline bool try_fuse_sgd_step(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (!st.training || !is_right_scalar_op(s, HE_MUL, s.count)) return false;
    const uint64_t n = s.count;
    const uint64_t k1 = st.next_op(i + 1);
    if (k1 < st.count && is_flat_binary_op(st.slots[k1].spec, HE_SUB, n) &&
        st.slots[k1].spec.b == i && st.dead_after(i, k1)) {
        const bool chk_w = st.consume_update_check(k1);
        FusedTask task;
        st.add_read(task, s.a);
        st.add_read(task, st.slots[k1].spec.a);
        task.writes = {i, k1};
        const float *pg = st.slots[s.a].data;
        const float *pw = st.slots[st.slots[k1].spec.a].data;
        float *ow = st.slots[k1].data;
        const float *lr = st.slots[s.b].data;
        int *inv = st.invalid;
        task.run = [=](cudaStream_t stream, unsigned) {
            const unsigned blocks = grid_size((n + block_size - 1) / block_size);
            sgd_step_kernel<<<blocks, block_size, 0, stream>>>(
                n, pg, nullptr, pw, nullptr, ow, nullptr, lr, false, chk_w, inv);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = k1 + 1;
        return true;
    }
    const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
    const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
    if (k3 < st.count &&
        is_flat_binary_op(st.slots[k1].spec, HE_ADD, n) && st.slots[k1].spec.a == i &&
        is_right_scalar_op(st.slots[k2].spec, HE_MUL, n) && st.slots[k2].spec.a == k1 &&
        is_flat_binary_op(st.slots[k3].spec, HE_SUB, n) && st.slots[k3].spec.b == k2 &&
        st.dead_after(i, k3) && st.dead_after(k2, k3)) {
        const bool chk_m = st.consume_update_check(k1);
        const bool chk_w = st.consume_update_check(k3);
        FusedTask task;
        st.add_read(task, st.slots[k1].spec.b);
        st.add_read(task, s.a);
        st.add_read(task, st.slots[k3].spec.a);
        task.writes = {i, k1, k2, k3};
        const float *pg = st.slots[st.slots[k1].spec.b].data;
        const float *pm = st.slots[s.a].data;
        const float *pw = st.slots[st.slots[k3].spec.a].data;
        float *om = st.slots[k1].data;
        float *ow = st.slots[k3].data;
        const float *beta = st.slots[s.b].data;
        const float *lr = st.slots[st.slots[k2].spec.b].data;
        int *inv = st.invalid;
        task.run = [=](cudaStream_t stream, unsigned) {
            const unsigned blocks = grid_size((n + block_size - 1) / block_size);
            sgd_step_kernel<<<blocks, block_size, 0, stream>>>(
                n, pg, pm, pw, om, ow, beta, lr, chk_m, chk_w, inv);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = k3 + 1;
        return true;
    }
    return false;
}

// Helper: match descend_into(w, dir, lr, [wd]) starting at `start_pos`.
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
        is_flat_binary_op(o1, HE_SUB, n) && st.eff_b[t1] == t0) {
        w_in = st.eff_a[t1];
        w_out = t1;
        lr_slot = o0.b;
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
        is_flat_binary_op(o1, HE_ADD, n) && st.eff_a[t1] == dir_slot && st.eff_b[t1] == t0 &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[t2] == t1 &&
        is_flat_binary_op(o3, HE_SUB, n) && st.eff_a[t3] == st.eff_a[t0] && st.eff_b[t3] == t2) {
        w_in = st.eff_a[t3];
        w_out = t3;
        wd_slot = o0.b;
        lr_slot = o2.b;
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

// Fuse AMSGrad (Adam with amsgrad=true) parameter updates during training.
inline bool try_fuse_amsgrad_step(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s = st.slots[i].spec;
    if (!is_flat_unary_op(s, HE_SQUARE, s.count)) return false;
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
        is_right_scalar_op(o1, HE_MUL, n) && o1.a == grad &&
        is_right_scalar_op(o2, HE_MUL, n) && o2.a == idx[0] &&
        is_right_scalar_op(o3, HE_MUL, n) &&
        is_flat_binary_op(o4, HE_ADD, n) && o4.a == idx[3] && o4.b == idx[1] &&
        is_right_scalar_op(o5, HE_MUL, n) &&
        is_flat_binary_op(o6, HE_ADD, n) && o6.a == idx[5] && o6.b == idx[2] &&
        is_right_scalar_op(o7, HE_DIV, n) && o7.a == idx[4] &&
        is_flat_binary_op(o8, HE_MAX, n) && o8.b == idx[6] &&
        is_right_scalar_op(o9, HE_DIV, n) && o9.a == idx[8] &&
        is_flat_unary_op(o10, HE_SQRT, n) && o10.a == idx[9] &&
        is_right_scalar_op(o11, HE_ADD, n) && o11.a == idx[10] &&
        is_flat_binary_op(o12, HE_DIV, n) && o12.a == idx[7] && o12.b == idx[11];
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

    FusedTask task;
    st.add_read(task, grad);
    st.add_read(task, o3.a);
    st.add_read(task, o5.a);
    st.add_read(task, o8.a);
    st.add_read(task, w_in);
    st.add_read(task, o7.b);
    st.add_read(task, o9.b);
    for (unsigned k = 0; k < 13; ++k) task.writes.push_back(idx[k]);
    for (unsigned k = 0; k < tail_len; ++k) task.writes.push_back(tail[k]);

    const float *pg = st.slots[grad].data;
    const float *pm = st.slots[o3.a].data;
    const float *pv = st.slots[o5.a].data;
    const float *pvm = st.slots[o8.a].data;
    const float *pw = st.slots[w_in].data;
    float *om = st.slots[idx[4]].data;
    float *ov = st.slots[idx[6]].data;
    float *ovm = st.slots[idx[8]].data;
    float *ow = st.slots[w_out].data;
    const float *pa1 = st.slots[o1.b].data;
    const float *pa2 = st.slots[o2.b].data;
    const float *pb1 = st.slots[o3.b].data;
    const float *pb2 = st.slots[o5.b].data;
    const float *pc1 = st.slots[o7.b].data;
    const float *pc2 = st.slots[o9.b].data;
    const float *peps = st.slots[o11.b].data;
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
        is_flat_binary_op(o2, HE_ADD, n) && o2.a == idx[0] && o2.b == idx[1] &&
        is_flat_unary_op(o3, HE_SIGN, n) && o3.a == idx[2] &&
        is_right_scalar_op(o4, HE_MUL, n) && st.eff_a[idx[4]] == m_in &&
        is_right_scalar_op(o5, HE_MUL, n) && st.eff_a[idx[5]] == grad &&
        is_flat_binary_op(o6, HE_ADD, n) && o6.a == idx[4] && o6.b == idx[5];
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

    FusedTask task;
    st.add_read(task, grad);
    st.add_read(task, m_in);
    st.add_read(task, w_in);
    for (unsigned k = 0; k < 7; ++k) task.writes.push_back(idx[k]);
    for (unsigned k = 0; k < tail_len; ++k) task.writes.push_back(tail[k]);

    const float *pg = st.slots[grad].data;
    const float *pm = st.slots[m_in].data;
    const float *pw = st.slots[w_in].data;
    float *om = st.slots[idx[6]].data;
    float *ow = st.slots[w_out].data;
    const float *pb1 = st.slots[s0.b].data;
    const float *pa1 = st.slots[o1.b].data;
    const float *pb2 = st.slots[o4.b].data;
    const float *pa2 = st.slots[o5.b].data;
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
    if (!is_flat_unary_op(s0, HE_SQUARE, n)) return false;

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
        is_flat_binary_op(o1, HE_ADD, n) && o1.b == idx[0] &&
        is_flat_unary_op(o2, HE_SQRT, n) && o2.a == idx[1] &&
        is_right_scalar_op(o3, HE_ADD, n) && o3.a == idx[2] &&
        is_flat_binary_op(o4, HE_DIV, n) && st.eff_a[idx[4]] == grad && o4.b == idx[3];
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

    FusedTask task;
    st.add_read(task, grad);
    st.add_read(task, o1.a);
    st.add_read(task, w_in);
    for (unsigned k = 0; k < 5; ++k) task.writes.push_back(idx[k]);
    for (unsigned k = 0; k < tail_len; ++k) task.writes.push_back(tail[k]);

    const float *pg = st.slots[grad].data;
    const float *pacc = st.slots[o1.a].data;
    const float *pw = st.slots[w_in].data;
    float *oacc = st.slots[idx[1]].data;
    float *ow = st.slots[w_out].data;
    const float *peps = st.slots[o3.b].data;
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
    if (!is_flat_unary_op(s0, HE_SQUARE, n)) return false;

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
    if (!is_right_scalar_op(o1, HE_MUL, n) || o1.a != head[0] ||
        !is_right_scalar_op(o2, HE_MUL, n) ||
        !is_flat_binary_op(o3, HE_ADD, n) || o3.a != head[2] || o3.b != head[1]) {
        return false;
    }
    const uint64_t sq_in = o2.a;
    const uint64_t sq_out = head[3];
    const uint64_t alpha_slot = o2.b;
    const uint64_t oma_slot = o1.b;

    std::vector<uint64_t> all_slots = {head[0], head[1], head[2], head[3]};
    std::vector<uint64_t> dead_slots = {head[0], head[1], head[2]};

    uint64_t cur = st.next_op(head[3] + 1);
    if (cur >= st.count) return false;

    bool centered = false;
    uint64_t gavg_in = 0, gavg_out = 0;
    uint64_t var_slot = sq_out;
    if (is_right_scalar_op(st.slots[cur].spec, HE_MUL, n) &&
        st.eff_a[cur] == grad && st.slots[cur].spec.b == oma_slot) {
        uint64_t c[6];
        c[0] = cur;
        for (unsigned k = 1; k < 6; ++k) {
            c[k] = st.next_op(c[k - 1] + 1);
            if (c[k] >= st.count) return false;
        }
        if (!is_right_scalar_op(st.slots[c[1]].spec, HE_MUL, n) ||
            st.slots[c[1]].spec.b != alpha_slot ||
            !is_flat_binary_op(st.slots[c[2]].spec, HE_ADD, n) ||
            st.slots[c[2]].spec.a != c[1] || st.slots[c[2]].spec.b != c[0] ||
            !is_flat_unary_op(st.slots[c[3]].spec, HE_SQUARE, n) ||
            st.slots[c[3]].spec.a != c[2] ||
            !is_flat_binary_op(st.slots[c[4]].spec, HE_SUB, n) ||
            st.slots[c[4]].spec.a != sq_out || st.slots[c[4]].spec.b != c[3] ||
            !is_right_scalar_op(st.slots[c[5]].spec, HE_MAX, n) ||
            st.slots[c[5]].spec.a != c[4]) {
            return false;
        }
        centered = true;
        gavg_in = st.slots[c[1]].spec.a;
        gavg_out = c[2];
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
    if (!is_flat_unary_op(st.slots[r_slot].spec, HE_SQRT, n) ||
        st.slots[r_slot].spec.a != var_slot ||
        !is_right_scalar_op(st.slots[d_slot].spec, HE_ADD, n) ||
        st.slots[d_slot].spec.a != r_slot ||
        !is_flat_binary_op(st.slots[sd_slot].spec, HE_DIV, n) ||
        st.eff_a[sd_slot] != grad || st.slots[sd_slot].spec.b != d_slot) {
        return false;
    }
    const uint64_t eps_slot = st.slots[d_slot].spec.b;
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
        is_flat_binary_op(st.slots[m1].spec, HE_ADD, n) &&
        st.slots[m1].spec.a == cur && st.slots[m1].spec.b == sd_slot) {
        has_mom = true;
        mom_in = st.slots[cur].spec.a;
        mom_slot = st.slots[cur].spec.b;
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
    if (centered) st.add_read(task, gavg_in);
    if (has_mom) st.add_read(task, mom_in);
    st.add_read(task, w_in);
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
    const float *peps = st.slots[eps_slot].data;
    const float *pmcoeff = has_mom ? st.slots[mom_slot].data : nullptr;
    const float *plr = st.slots[lr_slot].data;
    const float *pwd = has_wd ? st.slots[wd_slot].data : nullptr;
    int *inv = st.invalid;
    task.run = [=](cudaStream_t stream, unsigned) {
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        rmsprop_step_kernel<<<blocks, block_size, 0, stream>>>(
            n, pg, psq, pga, pmom, pw, osq, oga, omom, ow,
            palpha, poma, peps, pmcoeff, plr, pwd, flags, inv);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = end_pos + 1;
    return true;
}

} // namespace heme
