// Whole-graph matcher for fused 2-layer ReLU MLP + MSE + Adam/AdamW CUDA training.
#pragma once

#include "optimizers.cuh"

namespace heme {

// --- Whole-graph 2-layer ReLU MLP + MSE + Adam/AdamW matcher ---

inline bool try_match_mlp2_train(const ScheduleState &st, size_t changes, Mlp2TrainParams &out_p) {
    if (!st.training || changes != 14) return false;

    // Collect the first 19 non-leaf, non-elided-transpose ops before optimizer.
    uint64_t ops[19];
    uint64_t cur = st.next_op(0);
    for (unsigned k = 0; k < 19; ++k) {
        if (cur >= st.count) return false;
        ops[k] = cur;
        cur = st.next_op(cur + 1);
    }

    const auto &mm1 = st.slots[ops[0]].spec;
    if (mm1.op != HE_MATMUL || mm1.rank != 0 || mm1.count != mm1.rows * mm1.cols) return false;
    const uint64_t B = mm1.rows, In = mm1.inner, Hid = mm1.cols;
    if (B == 0 || B > UINT32_MAX || In == 0 || In > 128 || Hid == 0 || Hid > 128) return false;
    const uint64_t x_slot = st.eff_a[ops[0]], W1_slot = st.eff_b[ops[0]];
    if (st.elide_transpose[x_slot] || st.elide_transpose[W1_slot]) return false;

    const auto &b1_add = st.slots[ops[1]].spec;
    if (!is_row_bcast_2d(b1_add, HE_ADD, B, Hid) || st.eff_a[ops[1]] != ops[0]) return false;
    const uint64_t b1_slot = st.eff_b[ops[1]];

    const auto &relu1 = st.slots[ops[2]].spec;
    if (!is_flat_unary_op(relu1, HE_RELU, B * Hid) || st.eff_a[ops[2]] != ops[1]) return false;

    const auto &mm2 = st.slots[ops[3]].spec;
    if (mm2.op != HE_MATMUL || mm2.rank != 0 || st.eff_a[ops[3]] != ops[2] ||
        mm2.rows != B || mm2.inner != Hid || mm2.count != mm2.rows * mm2.cols) {
        return false;
    }
    const uint64_t Out = mm2.cols;
    if (Out == 0 || Out > 64) return false;
    const uint64_t W2_slot = st.eff_b[ops[3]];
    if (st.elide_transpose[W2_slot]) return false;

    const auto &b2_add = st.slots[ops[4]].spec;
    if (!is_row_bcast_2d(b2_add, HE_ADD, B, Out) || st.eff_a[ops[4]] != ops[3]) return false;
    const uint64_t b2_slot = st.eff_b[ops[4]];

    // MSE forward + backward: res, sq, loss, d_sq_scale, d_sq, twice, d_y
    const uint64_t bo = B * Out;
    const auto &res = st.slots[ops[5]].spec;
    const auto &sq = st.slots[ops[6]].spec;
    const auto &loss = st.slots[ops[7]].spec;
    const auto &d_scale = st.slots[ops[8]].spec;
    const auto &d_sq = st.slots[ops[9]].spec;
    const auto &twice = st.slots[ops[10]].spec;
    const auto &dy = st.slots[ops[11]].spec;
    if (ops[7] != st.objective || bo < 2) return false;
    if (!is_flat_binary_op(res, HE_SUB, bo) || st.eff_a[ops[5]] != ops[4]) return false;
    const uint64_t tgt_slot = st.eff_b[ops[5]];
    if (!is_flat_unary_op(sq, HE_SQUARE, bo) || st.eff_a[ops[6]] != ops[5]) return false;
    if (loss.op != HE_MEAN || st.eff_a[ops[7]] != ops[6] || loss.count != 1 || loss.cols != bo || loss.inner != 1)
        return false;
    if (!is_flat_binary_op(d_scale, HE_MUL, 1)) return false;
    if (d_sq.op != HE_GATHER || d_sq.rank != 1 || d_sq.left[0] != 0 || st.eff_a[ops[9]] != ops[8] || d_sq.count != bo)
        return false;
    if (!is_flat_binary_op(twice, HE_ADD, bo) || st.eff_a[ops[10]] != ops[5] || st.eff_b[ops[10]] != ops[5]) return false;
    if (!is_flat_binary_op(dy, HE_MUL, bo) ||
        !((st.eff_a[ops[11]] == ops[9] && st.eff_b[ops[11]] == ops[10]) ||
          (st.eff_a[ops[11]] == ops[10] && st.eff_b[ops[11]] == ops[9]))) {
        return false;
    }

    // Layer 2 & Layer 1 backward: d_b2, d_h1, d_W2, mask, d_h0, d_b1, d_W1
    const auto &db2 = st.slots[ops[12]].spec;
    if (db2.op != HE_SUM || st.eff_a[ops[12]] != ops[11] || db2.count != Out || db2.cols != B || db2.inner != Out)
        return false;

    const auto &dh1 = st.slots[ops[13]].spec;
    if (dh1.op != HE_MATMUL || dh1.rank != 0 || st.eff_a[ops[13]] != ops[11] ||
        !st.elide_transpose[st.eff_b[ops[13]]] || st.eff_a[st.eff_b[ops[13]]] != W2_slot ||
        dh1.rows != B || dh1.inner != Out || dh1.cols != Hid) {
        return false;
    }

    const auto &dW2 = st.slots[ops[14]].spec;
    if (dW2.op != HE_MATMUL || dW2.rank != 0 ||
        !st.elide_transpose[st.eff_a[ops[14]]] || st.eff_a[st.eff_a[ops[14]]] != ops[2] ||
        st.eff_b[ops[14]] != ops[11] || dW2.rows != Hid || dW2.inner != B || dW2.cols != Out) {
        return false;
    }

    const auto &mask = st.slots[ops[15]].spec;
    if (!is_flat_unary_op(mask, HE_POSITIVE, B * Hid) || st.eff_a[ops[15]] != ops[2]) return false;

    const auto &dh0 = st.slots[ops[16]].spec;
    if (!is_flat_binary_op(dh0, HE_MUL, B * Hid) ||
        !((st.eff_a[ops[16]] == ops[13] && st.eff_b[ops[16]] == ops[15]) ||
          (st.eff_a[ops[16]] == ops[15] && st.eff_b[ops[16]] == ops[13]))) {
        return false;
    }

    const auto &db1 = st.slots[ops[17]].spec;
    if (db1.op != HE_SUM || st.eff_a[ops[17]] != ops[16] || db1.count != Hid || db1.cols != B || db1.inner != Hid)
        return false;

    const auto &dW1 = st.slots[ops[18]].spec;
    if (dW1.op != HE_MATMUL || dW1.rank != 0 ||
        !st.elide_transpose[st.eff_a[ops[18]]] || st.eff_a[st.eff_a[ops[18]]] != x_slot ||
        st.eff_b[ops[18]] != ops[16] || dW1.rows != In || dW1.inner != B || dW1.cols != Hid) {
        return false;
    }

    // Optimizer: adam powers + 4 Adam/AdamW steps covering {W1, b1, W2, b2}
    const uint64_t p0 = cur;
    if (p0 >= st.count || !is_flat_binary_op(st.slots[p0].spec, HE_MUL, 1)) return false;
    const uint64_t p1 = st.next_op(p0 + 1);
    const uint64_t p2 = p1 < st.count ? st.next_op(p1 + 1) : st.count;
    const uint64_t p3 = p2 < st.count ? st.next_op(p2 + 1) : st.count;
    if (p3 >= st.count ||
        !is_flat_binary_op(st.slots[p1].spec, HE_SUB, 1) || st.eff_b[p1] != p0 ||
        !is_flat_binary_op(st.slots[p2].spec, HE_MUL, 1) ||
        !is_flat_binary_op(st.slots[p3].spec, HE_SUB, 1) || st.eff_b[p3] != p2 ||
        st.eff_a[p1] != st.eff_a[p3]) {
        return false;
    }

    cur = st.next_op(p3 + 1);
    AdamMatch ms[4];
    int idx_W1 = -1, idx_b1 = -1, idx_W2 = -1, idx_b2 = -1;
    for (int k = 0; k < 4; ++k) {
        if (cur >= st.count || !match_adam_step_at(st, cur, ms[k])) return false;
        if (ms[k].b1 != st.eff_b[p0] || ms[k].b2 != st.eff_b[p2] ||
            ms[k].c1 != p1 || ms[k].c2 != p3) {
            return false;
        }
        if (k > 0) {
            if (ms[k].a1 != ms[0].a1 || ms[k].a2 != ms[0].a2 ||
                ms[k].eps != ms[0].eps || ms[k].lr != ms[0].lr ||
                ms[k].has_wd != ms[0].has_wd || (ms[k].has_wd && ms[k].wd != ms[0].wd)) {
                return false;
            }
        }
        if (ms[k].w_in == W1_slot && ms[k].grad == ops[18]) idx_W1 = k;
        else if (ms[k].w_in == b1_slot && ms[k].grad == ops[17]) idx_b1 = k;
        else if (ms[k].w_in == W2_slot && ms[k].grad == ops[14]) idx_W2 = k;
        else if (ms[k].w_in == b2_slot && ms[k].grad == ops[12]) idx_b2 = k;
        else return false;
        cur = st.next_op(ms[k].end_pos + 1);
    }
    if (idx_W1 < 0 || idx_b1 < 0 || idx_W2 < 0 || idx_b2 < 0) return false;
    // Must consume the entire schedule so no dangling ops remain.
    if (cur < st.count) return false;

    const auto &mW1 = ms[idx_W1], &mb1 = ms[idx_b1], &mW2 = ms[idx_W2], &mb2 = ms[idx_b2];
    if (!st.is_update_src[p0] || !st.is_update_src[p2] ||
        !st.is_update_src[mW1.m_out] || !st.is_update_src[mW1.v_out] || !st.is_update_src[mW1.w_out] ||
        !st.is_update_src[mb1.m_out] || !st.is_update_src[mb1.v_out] || !st.is_update_src[mb1.w_out] ||
        !st.is_update_src[mW2.m_out] || !st.is_update_src[mW2.v_out] || !st.is_update_src[mW2.w_out] ||
        !st.is_update_src[mb2.m_out] || !st.is_update_src[mb2.v_out] || !st.is_update_src[mb2.w_out]) {
        return false;
    }

    out_p = Mlp2TrainParams{};
    out_p.B = static_cast<uint32_t>(B);
    out_p.In = static_cast<uint32_t>(In);
    out_p.Hid = static_cast<uint32_t>(Hid);
    out_p.Out = static_cast<uint32_t>(Out);
    out_p.x = st.slots[x_slot].data;
    out_p.target = st.slots[tgt_slot].data;
    out_p.W1 = st.slots[W1_slot].data;
    out_p.b1 = st.slots[b1_slot].data;
    out_p.W2 = st.slots[W2_slot].data;
    out_p.b2 = st.slots[b2_slot].data;
    out_p.mW1 = st.slots[mW1.m_in].data; out_p.vW1 = st.slots[mW1.v_in].data;
    out_p.mb1 = st.slots[mb1.m_in].data; out_p.vb1 = st.slots[mb1.v_in].data;
    out_p.mW2 = st.slots[mW2.m_in].data; out_p.vW2 = st.slots[mW2.v_in].data;
    out_p.mb2 = st.slots[mb2.m_in].data; out_p.vb2 = st.slots[mb2.v_in].data;
    out_p.W1_out = st.slots[mW1.w_out].data; out_p.b1_out = st.slots[mb1.w_out].data;
    out_p.W2_out = st.slots[mW2.w_out].data; out_p.b2_out = st.slots[mb2.w_out].data;
    out_p.mW1_out = st.slots[mW1.m_out].data; out_p.vW1_out = st.slots[mW1.v_out].data;
    out_p.mb1_out = st.slots[mb1.m_out].data; out_p.vb1_out = st.slots[mb1.v_out].data;
    out_p.mW2_out = st.slots[mW2.m_out].data; out_p.vW2_out = st.slots[mW2.v_out].data;
    out_p.mb2_out = st.slots[mb2.m_out].data; out_p.vb2_out = st.slots[mb2.v_out].data;
    out_p.p1 = st.slots[st.eff_a[p0]].data;
    out_p.b1c = st.slots[st.eff_b[p0]].data;
    out_p.one = st.slots[st.eff_a[p1]].data;
    out_p.p2 = st.slots[st.eff_a[p2]].data;
    out_p.b2c = st.slots[st.eff_b[p2]].data;
    out_p.p1_out = st.slots[p0].data; out_p.c1_out = st.slots[p1].data;
    out_p.p2_out = st.slots[p2].data; out_p.c2_out = st.slots[p3].data;
    out_p.a1 = st.slots[ms[0].a1].data; out_p.a2 = st.slots[ms[0].a2].data;
    out_p.eps = st.slots[ms[0].eps].data; out_p.lr = st.slots[ms[0].lr].data;
    out_p.wd = ms[0].has_wd ? st.slots[ms[0].wd].data : nullptr;
    out_p.seed = st.slots[st.eff_a[ops[8]]].data;
    out_p.inv_n = st.slots[st.eff_b[ops[8]]].data;
    out_p.loss_out = st.slots[ops[7]].data;
    out_p.check_flags = 0x3FFFu; // all 14 updates checked inline
    return true;
}

} // namespace heme
