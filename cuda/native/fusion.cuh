#pragma once

#include "engine.hpp"
#include "launch.cuh"
#include <vector>

namespace heme {

// --- Pattern predicates ---

inline bool is_right_scalar_op(const HemeSpec &s, uint64_t op, uint64_t n) {
    if (s.op != op || s.count != n) return false;
    if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0) return true;
    return n == 1 && s.rank == 0;
}

inline bool is_flat_binary_op(const HemeSpec &s, uint64_t op, uint64_t n) {
    return s.op == op && s.count == n && s.rank == 0;
}

inline bool is_flat_unary_op(const HemeSpec &s, uint64_t op, uint64_t n) {
    return s.op == op && s.count == n && s.rank == 0;
}

inline bool is_row_bcast_vec4(const HemeSpec &s, uint64_t op,
                              const float *a, const float *b, const float *out) {
    return s.op == op && s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
           s.right[0] == 0 && s.right[1] == 1 && (s.dims[1] & 3) == 0 &&
           aligned16(a) && aligned16(b) && aligned16(out);
}

inline bool is_col_bcast_vec4(const HemeSpec &s, uint64_t op,
                              const float *a, const float *out) {
    return s.op == op && s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
           s.right[0] == 1 && s.right[1] == 0 && (s.dims[1] & 3) == 0 &&
           aligned16(a) && aligned16(out);
}

// --- Schedule liveness and validation tracking ---

struct ScheduleState {
    const Slot *slots;
    uint64_t count;
    bool training;
    uint64_t objective;
    cudaStream_t stream;
    int *invalid;
    std::vector<uint64_t> last_user;
    std::vector<uint8_t> is_update_src;
    std::vector<uint8_t> checked;

    ScheduleState(const Slot *slots, uint64_t count, bool training,
                  const Update *updates, size_t changes, uint64_t objective,
                  cudaStream_t stream, int *invalid)
        : slots(slots), count(count), training(training), objective(objective),
          stream(stream), invalid(invalid) {
        if (!training) return;
        last_user.assign(count, 0);
        is_update_src.assign(count, 0);
        checked.assign(count, 0);
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF) continue;
            if (j > last_user[sp.a]) last_user[sp.a] = j;
            if ((sp.op == HE_MATMUL || (sp.op >= HE_ADD && sp.op <= HE_DIV)) &&
                j > last_user[sp.b]) {
                last_user[sp.b] = j;
            }
        }
        for (size_t u = 0; u < changes; ++u) is_update_src[updates[u].source] = 1;
    }

    uint64_t next_op(uint64_t pos) const {
        while (pos < count && slots[pos].spec.op == HE_LEAF) ++pos;
        return pos;
    }

    bool dead_after(uint64_t slot_id, uint64_t end_slot) const {
        return training && slot_id != objective && !is_update_src[slot_id] &&
               last_user[slot_id] <= end_slot;
    }

    bool consume_update_check(uint64_t slot_id) {
        if (!is_update_src[slot_id]) return false;
        checked[slot_id] = 1;
        return true;
    }
};

// --- Peephole fusion passes ---

// 1. Fuse log_softmax + exp (softmax) into one zero-spill register pass.
inline bool try_fuse_softmax(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (s.op != HE_LOG_SOFTMAX) return false;
    const uint64_t rows = s.count / s.cols;
    const unsigned threads = row_threads(rows, s.cols);
    if (s.inner != 1 || s.cols > 8ULL * threads) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.slots[n1].spec.op != HE_EXP || st.slots[n1].spec.a != i) return false;
    float *log_dst = st.dead_after(i, n1) ? nullptr : st.slots[i].data;
    launch_log_softmax_reg(st.stream, s, rows, threads, st.slots[s.a].data, log_dst, st.slots[n1].data);
    i = n1 + 1;
    return true;
}

// 2. Fuse Adam bias-correction power pair: (p1*b1, one-p1_next, p2*b2, one-p2_next).
inline bool try_fuse_adam_powers(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (!st.training || !is_flat_binary_op(s, HE_MUL, 1)) return false;
    const uint64_t k1 = st.next_op(i + 1);
    const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
    const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
    if (k3 >= st.count ||
        !is_flat_binary_op(st.slots[k1].spec, HE_SUB, 1) || st.slots[k1].spec.b != i ||
        !is_flat_binary_op(st.slots[k2].spec, HE_MUL, 1) ||
        !is_flat_binary_op(st.slots[k3].spec, HE_SUB, 1) || st.slots[k3].spec.b != k2 ||
        st.slots[k1].spec.a != st.slots[k3].spec.a) {
        return false;
    }
    const bool chk1 = st.consume_update_check(i);
    const bool chk2 = st.consume_update_check(k2);
    adam_powers_kernel<<<1, 1, 0, st.stream>>>(
        st.slots[s.a].data, st.slots[s.b].data, st.slots[st.slots[k1].spec.a].data,
        st.slots[i].data, st.slots[k1].data, chk1,
        st.slots[st.slots[k2].spec.a].data, st.slots[st.slots[k2].spec.b].data,
        st.slots[k2].data, st.slots[k3].data, chk2, st.invalid);
    i = k3 + 1;
    return true;
}

// 3. Fuse Adam / AdamW parameter update (14 or 16 ops + 3 finite checks -> 1 kernel).
inline bool try_fuse_adam_step(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (!st.training || !is_flat_unary_op(s, HE_SQUARE, s.count)) return false;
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

    const uint64_t grad = s.a;
    const auto &o1 = st.slots[idx[1]].spec;   // grad * a1
    const auto &o2 = st.slots[idx[2]].spec;   // sq * a2
    const auto &o3 = st.slots[idx[3]].spec;   // m_prev * b1
    const auto &o4 = st.slots[idx[4]].spec;   // m_hist + wg  -> m_next
    const auto &o5 = st.slots[idx[5]].spec;   // v_prev * b2
    const auto &o6 = st.slots[idx[6]].spec;   // v_hist + ws  -> v_next
    const auto &o7 = st.slots[idx[7]].spec;   // m_next / c1
    const auto &o8 = st.slots[idx[8]].spec;   // v_next / c2
    const auto &o9 = st.slots[idx[9]].spec;   // sqrt(v_hat)
    const auto &o10 = st.slots[idx[10]].spec; // rms + eps
    const auto &o11 = st.slots[idx[11]].spec; // m_hat / denom -> dir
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
        // Plain Adam (14 ops): step = dir * lr; w_next = w - step
        w_slot = o13.a;
        lr_slot = o12.b;
        w_out_slot = idx[13];
        end_pos = idx[13];
        matched = true;
    } else if (got == 16) {
        // AdamW (16 ops): pen = w * wd; delta = dir + pen; step = delta * lr; w_next = w - step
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
        if (k == 4 || k == 6) continue; // m_next, v_next are live update outputs
        if (!st.dead_after(idx[k], end_pos)) return false;
    }

    const bool chk_m = st.consume_update_check(idx[4]);
    const bool chk_v = st.consume_update_check(idx[6]);
    const bool chk_w = st.consume_update_check(w_out_slot);
    const uint64_t work = n >= 4 ? (n >> 2) : n;
    const unsigned blocks = grid_size((work + block_size - 1) / block_size);
    adam_step_kernel<<<blocks, block_size, 0, st.stream>>>(
        n, st.slots[grad].data, st.slots[o3.a].data, st.slots[o5.a].data,
        st.slots[w_slot].data, st.slots[idx[4]].data, st.slots[idx[6]].data,
        st.slots[w_out_slot].data,
        st.slots[o1.b].data, st.slots[o2.b].data, st.slots[o3.b].data,
        st.slots[o5.b].data, st.slots[o7.b].data, st.slots[o8.b].data,
        st.slots[o10.b].data, st.slots[lr_slot].data,
        has_wd ? st.slots[wd_slot].data : nullptr,
        chk_m, chk_v, chk_w, st.invalid);
    i = end_pos + 1;
    return true;
}

// 4. Fuse LayerNorm affine tail: ((x / std[r]) * gamma[c]) + beta[c].
inline bool try_fuse_norm_affine(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (!is_col_bcast_vec4(s, HE_DIV, st.slots[s.a].data, st.slots[i].data)) return false;
    const uint64_t n1 = st.next_op(i + 1);
    const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
    if (n2 >= st.count ||
        st.slots[n1].spec.a != i || st.slots[n2].spec.a != n1 ||
        st.slots[n1].spec.dims[0] != s.dims[0] || st.slots[n1].spec.dims[1] != s.dims[1] ||
        st.slots[n2].spec.dims[0] != s.dims[0] || st.slots[n2].spec.dims[1] != s.dims[1] ||
        !is_row_bcast_vec4(st.slots[n1].spec, HE_MUL, st.slots[i].data,
                           st.slots[st.slots[n1].spec.b].data, st.slots[n1].data) ||
        !is_row_bcast_vec4(st.slots[n2].spec, HE_ADD, st.slots[n1].data,
                           st.slots[st.slots[n2].spec.b].data, st.slots[n2].data)) {
        return false;
    }
    dim3 grid, block;
    make_grid2d(s.dims[0], s.dims[1] >> 2, grid, block);
    float *on = st.dead_after(i, n2) ? nullptr : st.slots[i].data;
    float *os = st.dead_after(n1, n2) ? nullptr : st.slots[n1].data;
    norm_affine_vec4_kernel<<<grid, block, 0, st.stream>>>(
        s.dims[0], s.dims[1] >> 2, st.slots[s.a].data, st.slots[s.b].data,
        st.slots[st.slots[n1].spec.b].data, st.slots[st.slots[n2].spec.b].data,
        on, os, st.slots[n2].data);
    i = n2 + 1;
    return true;
}

// 5. Fuse 2D row/col broadcast binary + unary (bias + ReLU, bias + square, x - mean + square).
inline bool try_fuse_broadcast_unary(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (s.op < HE_ADD || s.op > HE_DIV || s.rank != 2 ||
        s.left[0] != s.dims[1] || s.left[1] != 1 || (s.dims[1] & 3) != 0 ||
        !aligned16(st.slots[s.a].data) || !aligned16(st.slots[i].data)) {
        return false;
    }
    const bool row_bc = s.right[0] == 0 && s.right[1] == 1 && aligned16(st.slots[s.b].data);
    const bool col_bc = s.right[0] == 1 && s.right[1] == 0;
    if (!row_bc && !col_bc) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.slots[n1].spec.op < HE_NEG || st.slots[n1].spec.op > HE_POSITIVE ||
        st.slots[n1].spec.a != i || !aligned16(st.slots[n1].data)) {
        return false;
    }
    dim3 grid, block;
    make_grid2d(s.dims[0], s.dims[1] >> 2, grid, block);
    float *mid = st.dead_after(i, n1) ? nullptr : st.slots[i].data;
    broadcast2d_unary_vec4_kernel<<<grid, block, 0, st.stream>>>(
        s.op, st.slots[n1].spec.op, s.dims[0], s.dims[1] >> 2, col_bc,
        st.slots[s.a].data, st.slots[s.b].data, mid, st.slots[n1].data);
    i = n1 + 1;
    return true;
}

// 6. Fuse scalar scale + 2D row add (e.g. attention scores * scale + causal mask).
inline bool try_fuse_scale_add_row(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (s.op != HE_MUL || s.rank != 1 || s.left[0] != 1 || s.right[0] != 0 ||
        !aligned16(st.slots[s.a].data) || !aligned16(st.slots[i].data)) {
        return false;
    }
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.slots[n1].spec.a != i ||
        !is_row_bcast_vec4(st.slots[n1].spec, HE_ADD, st.slots[i].data,
                           st.slots[st.slots[n1].spec.b].data, st.slots[n1].data)) {
        return false;
    }
    dim3 grid, block;
    make_grid2d(st.slots[n1].spec.dims[0], st.slots[n1].spec.dims[1] >> 2, grid, block);
    float *os = st.dead_after(i, n1) ? nullptr : st.slots[i].data;
    scale_add_row_vec4_kernel<<<grid, block, 0, st.stream>>>(
        st.slots[n1].spec.dims[0], st.slots[n1].spec.dims[1] >> 2,
        st.slots[s.a].data, st.slots[s.b].data, st.slots[st.slots[n1].spec.b].data,
        os, st.slots[n1].data);
    i = n1 + 1;
    return true;
}

// 7. Fuse SGD and SGD+momentum updates during training.
inline bool try_fuse_sgd_step(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (!st.training || !is_right_scalar_op(s, HE_MUL, s.count)) return false;
    const uint64_t n = s.count;
    const uint64_t k1 = st.next_op(i + 1);
    // Plain SGD without momentum or weight decay: step = grad * lr; w_next = w - step
    if (k1 < st.count && is_flat_binary_op(st.slots[k1].spec, HE_SUB, n) &&
        st.slots[k1].spec.b == i && st.dead_after(i, k1)) {
        const bool chk_w = st.consume_update_check(k1);
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        sgd_step_kernel<<<blocks, block_size, 0, st.stream>>>(
            n, st.slots[s.a].data, nullptr, st.slots[st.slots[k1].spec.a].data,
            nullptr, st.slots[k1].data, nullptr, st.slots[s.b].data, nullptr,
            false, chk_w, st.invalid);
        i = k1 + 1;
        return true;
    }
    // SGD with momentum: m_hist = m * beta; m_next = m_hist + grad; step = m_next * lr; w_next = w - step
    const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
    const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
    if (k3 < st.count &&
        is_flat_binary_op(st.slots[k1].spec, HE_ADD, n) && st.slots[k1].spec.a == i &&
        is_right_scalar_op(st.slots[k2].spec, HE_MUL, n) && st.slots[k2].spec.a == k1 &&
        is_flat_binary_op(st.slots[k3].spec, HE_SUB, n) && st.slots[k3].spec.b == k2 &&
        st.dead_after(i, k3) && st.dead_after(k2, k3)) {
        const bool chk_m = st.consume_update_check(k1);
        const bool chk_w = st.consume_update_check(k3);
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        sgd_step_kernel<<<blocks, block_size, 0, st.stream>>>(
            n, st.slots[st.slots[k1].spec.b].data, st.slots[s.a].data,
            st.slots[st.slots[k3].spec.a].data,
            st.slots[k1].data, st.slots[k3].data, st.slots[s.b].data,
            st.slots[st.slots[k2].spec.b].data, nullptr, chk_m, chk_w, st.invalid);
        i = k3 + 1;
        return true;
    }
    return false;
}

inline bool try_fuse_next(ScheduleState &st, uint64_t &i) {
    return try_fuse_softmax(st, i) ||
           try_fuse_adam_powers(st, i) ||
           try_fuse_adam_step(st, i) ||
           try_fuse_norm_affine(st, i) ||
           try_fuse_broadcast_unary(st, i) ||
           try_fuse_scale_add_row(st, i) ||
           try_fuse_sgd_step(st, i);
}

} // namespace heme
