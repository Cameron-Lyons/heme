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

} // namespace heme
