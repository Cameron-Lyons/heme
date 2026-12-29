#pragma once

#include "engine.hpp"
#include "gemm.hpp"
#include "gemm_lt.cuh"
#include "launch.cuh"
#include <functional>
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

inline bool is_row_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    if (s.op != op || s.count != rows * cols) return false;
    if (rows == 1) return s.rank == 0;
    return s.rank == 2 && s.dims[0] == rows && s.dims[1] == cols &&
           s.left[0] == cols && s.left[1] == 1 && s.right[0] == 0 && s.right[1] == 1;
}

inline bool is_col_bcast_vec4(const HemeSpec &s, uint64_t op,
                              const float *a, const float *out) {
    return s.op == op && s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
           s.right[0] == 1 && s.right[1] == 0 && (s.dims[1] & 3) == 0 &&
           aligned16(a) && aligned16(out);
}

inline bool match_transpose_spec(const HemeSpec &s, uint64_t &batches,
                                 uint64_t &dst_rows, uint64_t &dst_cols) {
    if (s.op != HE_GATHER) return false;
    if (s.rank == 2 && s.left[0] == 1 && s.left[1] == s.dims[0]) {
        batches = 1;
        dst_rows = s.dims[0];
        dst_cols = s.dims[1];
        return true;
    }
    if (s.rank == 3 && s.left[1] == 1 && s.left[2] == s.dims[1] &&
        s.left[0] == s.dims[1] * s.dims[2]) {
        batches = s.dims[0];
        dst_rows = s.dims[1];
        dst_cols = s.dims[2];
        return true;
    }
    return false;
}

inline bool match_permute_0213_spec(const HemeSpec &s, uint64_t &d0, uint64_t &d1,
                                    uint64_t &d2, uint64_t &d3) {
    if (s.op != HE_GATHER) return false;
    if (s.rank == 4 && s.left[3] == 1 && s.left[1] == s.dims[3] &&
        s.left[2] == s.dims[1] * s.dims[3] &&
        s.left[0] == s.dims[1] * s.dims[2] * s.dims[3]) {
        d0 = s.dims[0];
        d1 = s.dims[1];
        d2 = s.dims[2];
        d3 = s.dims[3];
        return true;
    }
    if (s.rank == 3 && s.left[2] == 1 && s.left[0] == s.dims[2] &&
        s.left[1] == s.dims[0] * s.dims[2]) {
        d0 = 1;
        d1 = s.dims[0];
        d2 = s.dims[1];
        d3 = s.dims[2];
        return true;
    }
    return false;
}

// --- Fused DAG task representation ---

struct FusedTask {
    std::vector<uint64_t> reads;
    std::vector<uint64_t> writes;
    bool stream0_only = false;
    std::function<int(cudaStream_t, unsigned)> run;
};

// --- Schedule liveness, forwarding, transpose elision, and validation tracking ---

struct FlashAttnMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, scale_slot = 0, mask_slot = 0, out_slot = 0;
    uint32_t B = 0, H = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    bool interleaved = false;
    std::vector<uint64_t> all_writes;
    std::vector<uint64_t> elided;
};

struct ScheduleState {
    const Slot *slots;
    uint64_t count;
    bool training;
    bool elide_dead;
    uint64_t objective;
    cublasHandle_t blas;
    CublasLtEngine *lt;
    double *reduce_scratch;
    int *invalid;

    std::vector<uint64_t> eff_a;
    std::vector<uint64_t> eff_b;
    std::vector<uint64_t> last_user;
    std::vector<uint32_t> use_count;
    std::vector<uint8_t> is_update_src;
    std::vector<uint8_t> checked;
    std::vector<uint8_t> elide_transpose;
    std::vector<uint8_t> elide_op;
    std::vector<uint8_t> elided_slots;
    std::vector<int> flash_match_idx;
    std::vector<FlashAttnMatch> flash_matches;
    std::vector<FusedTask> tasks;

    static bool has_b(const HemeSpec &sp) {
        return sp.op == HE_MATMUL || (sp.op >= HE_ADD && sp.op <= HE_DIV);
    }

    ScheduleState(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                  const Update *updates, size_t changes, uint64_t objective,
                  cublasHandle_t blas, CublasLtEngine *lt,
                  double *reduce_scratch, int *invalid)
        : slots(slots), count(count), training(training), elide_dead(elide_dead),
          objective(objective), blas(blas), lt(lt),
          reduce_scratch(reduce_scratch), invalid(invalid) {
        eff_a.resize(count, 0);
        eff_b.resize(count, 0);
        elide_transpose.assign(count, 0);
        elide_op.assign(count, 0);
        elided_slots.assign(count, 0);
        flash_match_idx.assign(count, -1);
        for (uint64_t j = 0; j < count; ++j) {
            eff_a[j] = slots[j].spec.a;
            eff_b[j] = slots[j].spec.b;
        }
        if (!elide_dead) return;

        is_update_src.assign(count, 0);
        checked.assign(count, 0);
        if (training) {
            for (size_t u = 0; u < changes; ++u) is_update_src[updates[u].source] = 1;
        }

        // Initial raw use counts so forward-fast never elides a graph sink.
        std::vector<uint32_t> raw_uses(count, 0);
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF) continue;
            ++raw_uses[sp.a];
            if (has_b(sp)) ++raw_uses[sp.b];
        }
        auto can_elide_slot = [&](uint64_t j) -> bool {
            if (training) return j != objective && !is_update_src[j];
            return raw_uses[j] > 0 && j + 1 < count;
        };

        // Pre-pass 1: forward positive(pre_relu) -> positive(relu(pre_relu)),
        // CSE duplicate exp(log_softmax), and cancel double transposes transpose(transpose(x)) -> x.
        std::vector<uint64_t> relu_of(count, count);
        std::vector<uint64_t> exp_of(count, count);
        std::vector<uint64_t> alias_of(count, count);
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF) continue;
            if (alias_of[eff_a[j]] < j) eff_a[j] = alias_of[eff_a[j]];
            if (has_b(sp) && alias_of[eff_b[j]] < j) eff_b[j] = alias_of[eff_b[j]];
            if (sp.op == HE_RELU && sp.rank == 0) {
                relu_of[eff_a[j]] = j;
            } else if (sp.op == HE_POSITIVE && sp.rank == 0 && relu_of[eff_a[j]] < j) {
                eff_a[j] = relu_of[eff_a[j]];
            } else if (sp.op == HE_EXP && sp.rank == 0) {
                if (exp_of[eff_a[j]] < j && can_elide_slot(j)) {
                    alias_of[j] = exp_of[eff_a[j]];
                    elide_op[j] = 1;
                    elided_slots[j] = 1;
                } else {
                    exp_of[eff_a[j]] = j;
                }
            } else if (can_elide_slot(j)) {
                uint64_t tb2 = 0, tr2 = 0, tc2 = 0;
                if (match_transpose_spec(sp, tb2, tr2, tc2)) {
                    const uint64_t src1 = eff_a[j];
                    uint64_t tb1 = 0, tr1 = 0, tc1 = 0;
                    if (match_transpose_spec(slots[src1].spec, tb1, tr1, tc1) &&
                        tb1 == tb2 && tr1 == tc2 && tc1 == tr2) {
                        alias_of[j] = eff_a[src1];
                        elide_op[j] = 1;
                        elided_slots[j] = 1;
                    }
                }
            }
        }

        auto recompute_liveness = [&]() {
            last_user.assign(count, 0);
            use_count.assign(count, 0);
            for (uint64_t j = 0; j < count; ++j) {
                const auto &sp = slots[j].spec;
                if (sp.op == HE_LEAF || elide_op[j]) continue;
                const uint64_t a = eff_a[j];
                if (j > last_user[a]) last_user[a] = j;
                ++use_count[a];
                if (has_b(sp)) {
                    const uint64_t b = eff_b[j];
                    if (j > last_user[b]) last_user[b] = j;
                    ++use_count[b];
                }
            }
        };
        recompute_liveness();

        // Pre-pass 2: elide 2D / batched-2D transposes consumed exclusively by compatible matmuls.
        for (uint64_t t = 0; t < count; ++t) {
            if (!can_elide_slot(t) || use_count[t] == 0 || elide_op[t]) continue;
            uint64_t tb = 0, tr = 0, tc = 0;
            if (!match_transpose_spec(slots[t].spec, tb, tr, tc)) continue;
            if (slots[t].spec.count != tb * tr * tc) continue;

            bool ok = true;
            for (uint64_t j = t + 1; j <= last_user[t] && ok; ++j) {
                const auto &sp = slots[j].spec;
                if (sp.op == HE_LEAF || elide_op[j]) continue;
                const bool uses_a = (eff_a[j] == t);
                const bool uses_b = has_b(sp) && (eff_b[j] == t);
                if (!uses_a && !uses_b) continue;
                if (sp.op != HE_MATMUL) {
                    ok = false;
                    break;
                }
                const uint64_t dst_size = sp.rows * sp.cols;
                const uint64_t mm_batches = sp.count / dst_size;
                const auto layout = mm_batches == 1 ? BatchLayout::Paired : batch_layout(sp);
                if (uses_a) {
                    const bool shape_ok = (tr == sp.rows && tc == sp.inner);
                    const bool batch_ok = (tb == 1 && mm_batches == 1) ||
                                          (tb == mm_batches && layout == BatchLayout::Paired);
                    if (!shape_ok || !batch_ok) ok = false;
                }
                if (uses_b) {
                    const bool shape_ok = (tr == sp.inner && tc == sp.cols);
                    const bool batch_ok =
                        (tb == 1 && (mm_batches == 1 || layout == BatchLayout::SharedRight)) ||
                        (tb == mm_batches && layout == BatchLayout::Paired);
                    if (!shape_ok || !batch_ok) ok = false;
                }
            }
            if (ok) {
                elide_transpose[t] = 1;
                elided_slots[t] = 1;
                const uint64_t src = eff_a[t];
                if (last_user[t] > last_user[src]) last_user[src] = last_user[t];
                use_count[src] += use_count[t];
            }
        }

        // Pre-pass 3 (forward-fast): detect FlashAttention blocks (scores = Q @ K^T -> scale ->
        // [mask] -> log_softmax -> exp -> probs @ V [-> permute_0213]) and elide Q/K/V permutes!
        if (!training) {
            for (uint64_t i = 0; i < count; ++i) {
                if (elide_op[i] || elide_transpose[i]) continue;
                const auto &s_sc = slots[i].spec;
                if (s_sc.op != HE_MATMUL) continue;
                const uint64_t Dh = s_sc.inner;
                if (Dh != 32 && Dh != 64) continue;
                const uint64_t Tq = s_sc.rows, Tk = s_sc.cols;
                // Below Tk=256, scores fit in L2 and cuBLAS+elided softmax outruns FP32 FlashAttention.
                if (Tk < 256) continue;
                const uint64_t batches = s_sc.count / (Tq * Tk);
                if (batches == 0 || (batches > 1 && batch_layout(s_sc) != BatchLayout::Paired))
                    continue;
                const uint64_t raw_a = eff_a[i], raw_b = eff_b[i];
                if (elide_transpose[raw_a] || !elide_transpose[raw_b]) continue;
                const uint64_t q_slot = raw_a;
                const uint64_t k_slot = eff_a[raw_b];

                const uint64_t n_sc = next_op(i + 1);
                if (n_sc >= count) continue;
                const auto &sp_sc = slots[n_sc].spec;
                if (sp_sc.op != HE_MUL || sp_sc.rank != 1 || sp_sc.left[0] != 1 ||
                    sp_sc.right[0] != 0 || eff_a[n_sc] != i || sp_sc.count != s_sc.count) {
                    continue;
                }
                const uint64_t scale_slot = sp_sc.b;

                uint64_t cur = next_op(n_sc + 1);
                if (cur >= count) continue;
                bool has_mask = false;
                uint64_t mask_slot = 0, masked_slot = 0, mask_rows = 1;
                uint64_t ls_slot = cur;
                if (slots[cur].spec.op == HE_ADD && eff_a[cur] == n_sc &&
                    slots[cur].spec.count == s_sc.count) {
                    const auto &sm = slots[cur].spec;
                    if (is_row_bcast_vec4(sm, HE_ADD, slots[n_sc].data, slots[sm.b].data,
                                          slots[cur].data) &&
                        sm.dims[1] % Tk == 0) {
                        mask_rows = sm.dims[1] / Tk;
                    } else if (is_flat_binary_op(sm, HE_ADD, s_sc.count)) {
                        mask_rows = batches * Tq;
                    } else {
                        continue;
                    }
                    has_mask = true;
                    mask_slot = sm.b;
                    masked_slot = cur;
                    ls_slot = next_op(cur + 1);
                }
                if (ls_slot >= count) continue;
                const auto &sp_ls = slots[ls_slot].spec;
                if (sp_ls.op != HE_LOG_SOFTMAX || eff_a[ls_slot] != (has_mask ? masked_slot : n_sc) ||
                    sp_ls.inner != 1 || sp_ls.cols != Tk || sp_ls.count != s_sc.count) {
                    continue;
                }
                const uint64_t exp_slot = next_op(ls_slot + 1);
                const uint64_t hd_slot = exp_slot < count ? next_op(exp_slot + 1) : count;
                if (hd_slot >= count) continue;
                if (!is_flat_unary_op(slots[exp_slot].spec, HE_EXP, s_sc.count) ||
                    eff_a[exp_slot] != ls_slot) {
                    continue;
                }
                const auto &sp_hd = slots[hd_slot].spec;
                if (sp_hd.op != HE_MATMUL || eff_a[hd_slot] != exp_slot ||
                    elide_transpose[eff_b[hd_slot]] || sp_hd.rows != Tq ||
                    sp_hd.inner != Tk || sp_hd.cols != Dh ||
                    sp_hd.count != batches * Tq * Dh ||
                    (batches > 1 && batch_layout(sp_hd) != BatchLayout::Paired)) {
                    continue;
                }
                const uint64_t v_slot = eff_b[hd_slot];

                // Check if Q, K, V came from single-use permute_0213 and heads goes to permute_0213!
                bool interleaved = false;
                uint64_t out_slot = hd_slot, end_slot = hd_slot;
                uint64_t q_in = q_slot, k_in = k_slot, v_in = v_slot;
                uint32_t B_dim = static_cast<uint32_t>(batches), H_dim = 1;

                const uint64_t mg_slot = next_op(hd_slot + 1);
                if (mg_slot < count) {
                    uint64_t q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m0, m1, m2, m3;
                    if (match_permute_0213_spec(slots[q_slot].spec, q0, q1, q2, q3) &&
                        match_permute_0213_spec(slots[k_slot].spec, k0, k1, k2, k3) &&
                        match_permute_0213_spec(slots[v_slot].spec, v0, v1, v2, v3) &&
                        match_permute_0213_spec(slots[mg_slot].spec, m0, m1, m2, m3) &&
                        eff_a[mg_slot] == hd_slot &&
                        q0 * q1 == batches && q2 == Tq && q3 == Dh &&
                        k0 == q0 && k1 == q1 && k2 == Tk && k3 == Dh &&
                        v0 == q0 && v1 == q1 && v2 == Tk && v3 == Dh &&
                        m0 == q0 && m1 == Tq && m2 == q1 && m3 == Dh &&
                        use_count[q_slot] == 1 && use_count[k_slot] == 2 && use_count[v_slot] == 1 &&
                        can_elide_slot(q_slot) && can_elide_slot(k_slot) &&
                        can_elide_slot(v_slot) && dead_after(hd_slot, mg_slot)) {
                        // Note: k_slot had use_count == 1 (from K_t) + 1 (propagated from elide_transpose[K_t]) == 2!
                        interleaved = true;
                        B_dim = static_cast<uint32_t>(q0);
                        H_dim = static_cast<uint32_t>(q1);
                        q_in = eff_a[q_slot];
                        k_in = eff_a[k_slot];
                        v_in = eff_a[v_slot];
                        out_slot = mg_slot;
                        end_slot = mg_slot;
                    }
                }

                if (!dead_after(i, end_slot) || !dead_after(n_sc, end_slot) ||
                    (has_mask && !dead_after(masked_slot, end_slot)) ||
                    !dead_after(ls_slot, end_slot) || !dead_after(exp_slot, end_slot)) {
                    continue;
                }

                FlashAttnMatch fm;
                fm.end_slot = end_slot;
                fm.q_in = q_in; fm.k_in = k_in; fm.v_in = v_in;
                fm.scale_slot = scale_slot; fm.mask_slot = mask_slot; fm.out_slot = out_slot;
                fm.B = B_dim; fm.H = H_dim;
                fm.Tq = static_cast<uint32_t>(Tq); fm.Tk = static_cast<uint32_t>(Tk);
                fm.Dh = static_cast<uint32_t>(Dh);
                fm.mask_rows = static_cast<uint32_t>(mask_rows);
                fm.has_mask = has_mask;
                fm.interleaved = interleaved;
                fm.all_writes = {i, n_sc};
                fm.elided = {i, n_sc};
                if (has_mask) { fm.all_writes.push_back(masked_slot); fm.elided.push_back(masked_slot); }
                fm.all_writes.push_back(ls_slot); fm.elided.push_back(ls_slot);
                fm.all_writes.push_back(exp_slot); fm.elided.push_back(exp_slot);
                fm.all_writes.push_back(hd_slot);
                if (interleaved) {
                    fm.elided.push_back(hd_slot);
                    fm.all_writes.push_back(mg_slot);
                    elide_op[q_slot] = 1; elided_slots[q_slot] = 1;
                    elide_op[k_slot] = 1; elided_slots[k_slot] = 1;
                    elide_op[v_slot] = 1; elided_slots[v_slot] = 1;
                    if (end_slot > last_user[q_in]) last_user[q_in] = end_slot;
                    if (end_slot > last_user[k_in]) last_user[k_in] = end_slot;
                    if (end_slot > last_user[v_in]) last_user[v_in] = end_slot;
                }
                flash_match_idx[i] = static_cast<int>(flash_matches.size());
                flash_matches.push_back(std::move(fm));
                i = end_slot;
            }
        }
    }

    uint64_t next_op(uint64_t pos) const {
        while (pos < count && (slots[pos].spec.op == HE_LEAF || elide_transpose[pos] || elide_op[pos]))
            ++pos;
        return pos;
    }

    uint64_t next_raw_op(uint64_t pos) const {
        while (pos < count && slots[pos].spec.op == HE_LEAF) ++pos;
        return pos;
    }

    bool dead_after(uint64_t slot_id, uint64_t end_slot) const {
        if (!elide_dead) return false;
        if (training) {
            return slot_id != objective && !is_update_src[slot_id] && last_user[slot_id] <= end_slot;
        }
        return use_count[slot_id] > 0 && slot_id + 1 < count && last_user[slot_id] <= end_slot;
    }

    bool elide_if_dead(uint64_t slot_id, uint64_t end_slot) {
        if (!dead_after(slot_id, end_slot)) return false;
        elided_slots[slot_id] = 1;
        return true;
    }

    bool consume_update_check(uint64_t slot_id) {
        if (!training || !is_update_src[slot_id]) return false;
        checked[slot_id] = 1;
        return true;
    }

    void add_read(FusedTask &task, uint64_t s) const {
        if (slots[s].spec.op == HE_LEAF) return;
        for (uint64_t r : task.reads)
            if (r == s) return;
        task.reads.push_back(s);
    }

    void emit(FusedTask &&task) { tasks.push_back(std::move(task)); }
};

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
    const uint64_t x_slot = mm1.a, W1_slot = mm1.b;

    const auto &b1_add = st.slots[ops[1]].spec;
    if (!is_row_bcast_2d(b1_add, HE_ADD, B, Hid) || b1_add.a != ops[0]) return false;
    const uint64_t b1_slot = b1_add.b;

    const auto &relu1 = st.slots[ops[2]].spec;
    if (!is_flat_unary_op(relu1, HE_RELU, B * Hid) || relu1.a != ops[1]) return false;

    const auto &mm2 = st.slots[ops[3]].spec;
    if (mm2.op != HE_MATMUL || mm2.rank != 0 || mm2.a != ops[2] ||
        mm2.rows != B || mm2.inner != Hid || mm2.count != mm2.rows * mm2.cols) {
        return false;
    }
    const uint64_t Out = mm2.cols;
    if (Out == 0 || Out > 64) return false;
    const uint64_t W2_slot = mm2.b;

    const auto &b2_add = st.slots[ops[4]].spec;
    if (!is_row_bcast_2d(b2_add, HE_ADD, B, Out) || b2_add.a != ops[3]) return false;
    const uint64_t b2_slot = b2_add.b;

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
    if (!is_flat_binary_op(res, HE_SUB, bo) || res.a != ops[4]) return false;
    const uint64_t tgt_slot = res.b;
    if (!is_flat_unary_op(sq, HE_SQUARE, bo) || sq.a != ops[5]) return false;
    if (loss.op != HE_MEAN || loss.a != ops[6] || loss.count != 1 || loss.cols != bo || loss.inner != 1)
        return false;
    if (!is_flat_binary_op(d_scale, HE_MUL, 1)) return false;
    if (d_sq.op != HE_GATHER || d_sq.rank != 1 || d_sq.left[0] != 0 || d_sq.a != ops[8] || d_sq.count != bo)
        return false;
    if (!is_flat_binary_op(twice, HE_ADD, bo) || twice.a != ops[5] || twice.b != ops[5]) return false;
    if (!is_flat_binary_op(dy, HE_MUL, bo) ||
        !((dy.a == ops[9] && dy.b == ops[10]) || (dy.a == ops[10] && dy.b == ops[9]))) {
        return false;
    }

    // Layer 2 & Layer 1 backward: d_b2, d_h1, d_W2, mask, d_h0, d_b1, d_W1
    const auto &db2 = st.slots[ops[12]].spec;
    if (db2.op != HE_SUM || db2.a != ops[11] || db2.count != Out || db2.cols != B || db2.inner != Out)
        return false;

    const auto &dh1 = st.slots[ops[13]].spec;
    if (dh1.op != HE_MATMUL || dh1.rank != 0 || dh1.a != ops[11] ||
        !st.elide_transpose[dh1.b] || st.slots[dh1.b].spec.a != W2_slot ||
        dh1.rows != B || dh1.inner != Out || dh1.cols != Hid) {
        return false;
    }

    const auto &dW2 = st.slots[ops[14]].spec;
    if (dW2.op != HE_MATMUL || dW2.rank != 0 ||
        !st.elide_transpose[dW2.a] || st.slots[dW2.a].spec.a != ops[2] ||
        dW2.b != ops[11] || dW2.rows != Hid || dW2.inner != B || dW2.cols != Out) {
        return false;
    }

    const auto &mask = st.slots[ops[15]].spec;
    if (!is_flat_unary_op(mask, HE_POSITIVE, B * Hid) || st.eff_a[ops[15]] != ops[2]) return false;

    const auto &dh0 = st.slots[ops[16]].spec;
    if (!is_flat_binary_op(dh0, HE_MUL, B * Hid) ||
        !((dh0.a == ops[13] && dh0.b == ops[15]) || (dh0.a == ops[15] && dh0.b == ops[13]))) {
        return false;
    }

    const auto &db1 = st.slots[ops[17]].spec;
    if (db1.op != HE_SUM || db1.a != ops[16] || db1.count != Hid || db1.cols != B || db1.inner != Hid)
        return false;

    const auto &dW1 = st.slots[ops[18]].spec;
    if (dW1.op != HE_MATMUL || dW1.rank != 0 ||
        !st.elide_transpose[dW1.a] || st.slots[dW1.a].spec.a != x_slot ||
        dW1.b != ops[16] || dW1.rows != In || dW1.inner != B || dW1.cols != Hid) {
        return false;
    }

    // Optimizer: adam powers + 4 Adam/AdamW steps covering {W1, b1, W2, b2}
    const uint64_t p0 = cur;
    if (p0 >= st.count || !is_flat_binary_op(st.slots[p0].spec, HE_MUL, 1)) return false;
    const uint64_t p1 = st.next_op(p0 + 1);
    const uint64_t p2 = p1 < st.count ? st.next_op(p1 + 1) : st.count;
    const uint64_t p3 = p2 < st.count ? st.next_op(p2 + 1) : st.count;
    if (p3 >= st.count ||
        !is_flat_binary_op(st.slots[p1].spec, HE_SUB, 1) || st.slots[p1].spec.b != p0 ||
        !is_flat_binary_op(st.slots[p2].spec, HE_MUL, 1) ||
        !is_flat_binary_op(st.slots[p3].spec, HE_SUB, 1) || st.slots[p3].spec.b != p2 ||
        st.slots[p1].spec.a != st.slots[p3].spec.a) {
        return false;
    }

    cur = st.next_op(p3 + 1);
    AdamMatch ms[4];
    int idx_W1 = -1, idx_b1 = -1, idx_W2 = -1, idx_b2 = -1;
    for (int k = 0; k < 4; ++k) {
        if (cur >= st.count || !match_adam_step_at(st, cur, ms[k])) return false;
        if (ms[k].b1 != st.slots[p0].spec.b || ms[k].b2 != st.slots[p2].spec.b ||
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
    out_p.p1 = st.slots[st.slots[p0].spec.a].data;
    out_p.b1c = st.slots[st.slots[p0].spec.b].data;
    out_p.one = st.slots[st.slots[p1].spec.a].data;
    out_p.p2 = st.slots[st.slots[p2].spec.a].data;
    out_p.b2c = st.slots[st.slots[p2].spec.b].data;
    out_p.p1_out = st.slots[p0].data; out_p.c1_out = st.slots[p1].data;
    out_p.p2_out = st.slots[p2].data; out_p.c2_out = st.slots[p3].data;
    out_p.a1 = st.slots[ms[0].a1].data; out_p.a2 = st.slots[ms[0].a2].data;
    out_p.eps = st.slots[ms[0].eps].data; out_p.lr = st.slots[ms[0].lr].data;
    out_p.wd = ms[0].has_wd ? st.slots[ms[0].wd].data : nullptr;
    out_p.seed = st.slots[d_scale.a].data;
    out_p.inv_n = st.slots[d_scale.b].data;
    out_p.loss_out = st.slots[ops[7]].data;
    out_p.check_flags = 0x3FFFu; // all 14 updates checked inline
    return true;
}

// --- Peephole fusion passes ---

// 1. Fuse full LayerNorm (all 9 ops) into a single zero-spill register-cached kernel.
inline bool try_fuse_layernorm_full(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_MEAN || s0.inner != 1 || (s0.cols & 3) != 0 ||
        s0.cols < 4 || s0.cols > 2048) {
        return false;
    }
    const uint64_t rows = s0.count, cols = s0.cols;
    const uint64_t x_slot = st.eff_a[i];
    if (!aligned16(st.slots[x_slot].data)) return false;

    uint64_t idx[9];
    idx[0] = i;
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
    const bool sub_ok =
        (rows == 1 ? is_right_scalar_op(s1, HE_SUB, total)
                   : is_col_bcast_vec4(s1, HE_SUB, st.slots[x_slot].data, st.slots[idx[1]].data) &&
                         s1.dims[0] == rows && s1.dims[1] == cols) &&
        s1.a == x_slot && s1.b == idx[0];
    const bool div_ok =
        (rows == 1 ? is_right_scalar_op(s6, HE_DIV, total)
                   : is_col_bcast_vec4(s6, HE_DIV, st.slots[idx[1]].data, st.slots[idx[6]].data) &&
                         s6.dims[0] == rows && s6.dims[1] == cols) &&
        s6.a == idx[1] && s6.b == idx[5];
    const bool mul_ok = is_row_bcast_2d(s7, HE_MUL, rows, cols) && s7.a == idx[6];
    const bool add_ok = is_row_bcast_2d(s8, HE_ADD, rows, cols) && s8.a == idx[7];
    if (!sub_ok || !div_ok || !mul_ok || !add_ok) return false;
    if (!is_flat_unary_op(s2, HE_SQUARE, total) || s2.a != idx[1]) return false;
    if (s3.op != HE_MEAN || s3.a != idx[2] || s3.count != rows || s3.cols != cols || s3.inner != 1)
        return false;
    if (!is_right_scalar_op(s4, HE_ADD, rows) || s4.a != idx[3]) return false;
    if (!is_flat_unary_op(s5, HE_SQRT, rows) || s5.a != idx[4]) return false;

    const uint64_t eps_slot = s4.b, gamma_slot = s7.b, beta_slot = s8.b;
    const float *x_ptr = st.slots[x_slot].data;
    const float *eps_ptr = st.slots[eps_slot].data;
    const float *gamma_ptr = st.slots[gamma_slot].data;
    const float *beta_ptr = st.slots[beta_slot].data;
    float *mean_out = st.elide_if_dead(idx[0], idx[8]) ? nullptr : st.slots[idx[0]].data;
    float *centered_out = st.elide_if_dead(idx[1], idx[8]) ? nullptr : st.slots[idx[1]].data;
    float *sq_out = st.elide_if_dead(idx[2], idx[8]) ? nullptr : st.slots[idx[2]].data;
    float *var_out = st.elide_if_dead(idx[3], idx[8]) ? nullptr : st.slots[idx[3]].data;
    float *stab_out = st.elide_if_dead(idx[4], idx[8]) ? nullptr : st.slots[idx[4]].data;
    float *dev_out = st.elide_if_dead(idx[5], idx[8]) ? nullptr : st.slots[idx[5]].data;
    float *norm_out = st.elide_if_dead(idx[6], idx[8]) ? nullptr : st.slots[idx[6]].data;
    float *scaled_out = st.elide_if_dead(idx[7], idx[8]) ? nullptr : st.slots[idx[7]].data;
    float *out = st.slots[idx[8]].data;

    if (!aligned16(gamma_ptr) || !aligned16(beta_ptr) || !aligned16(out) ||
        (centered_out && !aligned16(centered_out)) || (sq_out && !aligned16(sq_out)) ||
        (norm_out && !aligned16(norm_out)) || (scaled_out && !aligned16(scaled_out))) {
        return false;
    }

    FusedTask task;
    st.add_read(task, x_slot);
    st.add_read(task, eps_slot);
    st.add_read(task, gamma_slot);
    st.add_read(task, beta_slot);
    for (unsigned k = 0; k < 9; ++k) task.writes.push_back(idx[k]);
    task.run = [=](cudaStream_t stream, unsigned) {
        launch_layernorm_full_vec4(stream, rows, cols, x_ptr, eps_ptr, gamma_ptr, beta_ptr,
                                   mean_out, centered_out, sq_out, var_out, stab_out, dev_out,
                                   norm_out, scaled_out, out);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = idx[8] + 1;
    return true;
}

// 2. Fuse attention scale + optional mask + log_softmax + exp into one register-resident kernel.
inline bool try_fuse_scale_mask_softmax(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_MUL || s0.rank != 1 || s0.left[0] != 1 || s0.right[0] != 0) return false;
    const uint64_t x_slot = st.eff_a[i];
    const uint64_t scale_slot = s0.b;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;

    const auto &s1 = st.slots[n1].spec;
    bool has_mask = false;
    uint64_t mask_slot = 0, mask_rows = 1;
    uint64_t ls_slot = n1, exp_slot = 0;

    if (s1.op == HE_ADD && s1.a == i && s1.count == s0.count) {
        const uint64_t n2 = st.next_op(n1 + 1);
        const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
        if (n3 >= st.count) return false;
        const auto &s2 = st.slots[n2].spec;
        const auto &s3 = st.slots[n3].spec;
        if (s2.op != HE_LOG_SOFTMAX || s2.a != n1 || s2.inner != 1 ||
            s3.op != HE_EXP || s3.a != n2) {
            return false;
        }
        const uint64_t rows = s2.count / s2.cols;
        if (is_row_bcast_vec4(s1, HE_ADD, st.slots[i].data, st.slots[s1.b].data, st.slots[n1].data) &&
            s1.dims[1] % s2.cols == 0) {
            mask_rows = s1.dims[1] / s2.cols;
        } else if (is_flat_binary_op(s1, HE_ADD, s0.count)) {
            mask_rows = rows;
        } else {
            return false;
        }
        has_mask = true;
        mask_slot = s1.b;
        ls_slot = n2;
        exp_slot = n3;
    } else if (s1.op == HE_LOG_SOFTMAX && s1.a == i && s1.inner == 1) {
        const uint64_t n2 = st.next_op(n1 + 1);
        if (n2 >= st.count || st.slots[n2].spec.op != HE_EXP || st.slots[n2].spec.a != n1)
            return false;
        ls_slot = n1;
        exp_slot = n2;
    } else {
        return false;
    }

    const auto &ls = st.slots[ls_slot].spec;
    const uint64_t cols = ls.cols;
    const uint64_t rows = ls.count / cols;
    const float *x_ptr = st.slots[x_slot].data;
    const float *sc_ptr = st.slots[scale_slot].data;
    const float *mask_ptr = has_mask ? st.slots[mask_slot].data : nullptr;
    float *os = st.elide_if_dead(i, exp_slot) ? nullptr : st.slots[i].data;
    float *om = has_mask ? (st.elide_if_dead(n1, exp_slot) ? nullptr : st.slots[n1].data) : nullptr;
    float *ol = st.elide_if_dead(ls_slot, exp_slot) ? nullptr : st.slots[ls_slot].data;
    float *oe = st.slots[exp_slot].data;
    if (!can_softmax_vec4(cols, x_ptr, mask_ptr, os, om, ol, oe)) return false;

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

// 3. Fuse log_softmax + exp (softmax) into one zero-spill register pass.
inline bool try_fuse_softmax(ScheduleState &st, uint64_t &i) {
    const auto &s = st.slots[i].spec;
    if (s.op != HE_LOG_SOFTMAX || s.inner != 1) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count || st.slots[n1].spec.op != HE_EXP || st.slots[n1].spec.a != i) return false;

    const uint64_t x_slot = st.eff_a[i];
    const uint64_t rows = s.count / s.cols;
    const float *x_ptr = st.slots[x_slot].data;
    float *log_dst = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *exp_dst = st.slots[n1].data;

    if (can_softmax_vec4(s.cols, x_ptr, nullptr, nullptr, nullptr, log_dst, exp_dst)) {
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

    const unsigned threads = row_threads(rows, s.cols);
    if (s.cols > 8ULL * threads) return false;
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

// 3b. Emit pre-matched FlashAttention forward kernel (elides Q/K/V/out permutes and scores buffer).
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

    const uint32_t B = fm.B, H = fm.H, Tq = fm.Tq, Tk = fm.Tk, Dh = fm.Dh;
    const bool interleaved = fm.interleaved;
    const uint32_t mask_rows = fm.mask_rows;
    const float *pq = st.slots[fm.q_in].data;
    const float *pk = st.slots[fm.k_in].data;
    const float *pv = st.slots[fm.v_in].data;
    const float *psc = st.slots[fm.scale_slot].data;
    const float *pm = fm.has_mask ? st.slots[fm.mask_slot].data : nullptr;
    float *po = st.slots[fm.out_slot].data;
    task.run = [=](cudaStream_t stream, unsigned) {
        launch_flash_attn_fwd(stream, B, H, Tq, Tk, Dh, interleaved, pq, pk, pv, psc, pm, mask_rows, po);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = fm.end_slot + 1;
    return true;
}

// 3c. Fuse full LayerNorm backward (d_beta, d_gamma, d_x — 21+ ops) into TWO parallel kernels!
inline bool try_fuse_layernorm_bwd(ScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s0 = st.slots[i].spec;
    if (s0.op != HE_SUM || s0.count != s0.inner) return false;

    const uint64_t dy_slot = st.eff_a[i];
    const uint64_t total = st.slots[dy_slot].spec.count;
    // Collect leading-axis sum chain for d_beta
    std::vector<uint64_t> db_chain = {i};
    uint64_t rows = s0.cols;
    uint64_t last_db = i;
    while (true) {
        const uint64_t nxt = st.next_op(last_db + 1);
        if (nxt >= st.count) break;
        const auto &sn = st.slots[nxt].spec;
        if (sn.op != HE_SUM || st.eff_a[nxt] != last_db || sn.count != sn.inner) break;
        rows *= sn.cols;
        last_db = nxt;
        db_chain.push_back(nxt);
    }
    const uint64_t cols = st.slots[last_db].spec.count;
    if (rows < 2 || cols < 4 || cols > 2048 || (cols & 3) != 0 || rows * cols != total) return false;

    // d_norm = mul(dy, gamma), dy_norm = mul(dy, norm)
    const uint64_t s_dn = st.next_op(last_db + 1);
    const uint64_t s_dyn = s_dn < st.count ? st.next_op(s_dn + 1) : st.count;
    if (s_dyn >= st.count) return false;
    const auto &sp_dn = st.slots[s_dn].spec;
    const auto &sp_dyn = st.slots[s_dyn].spec;
    if (!is_row_bcast_2d(sp_dn, HE_MUL, rows, cols) || st.eff_a[s_dn] != dy_slot) return false;
    const uint64_t gamma_slot = st.eff_b[s_dn];
    if (!is_flat_binary_op(sp_dyn, HE_MUL, total)) return false;
    uint64_t norm_slot = 0;
    if (st.eff_a[s_dyn] == dy_slot) norm_slot = st.eff_b[s_dyn];
    else if (st.eff_b[s_dyn] == dy_slot) norm_slot = st.eff_a[s_dyn];
    else return false;

    // Collect leading-axis sum chain for d_gamma
    const uint64_t dg0 = st.next_op(s_dyn + 1);
    if (dg0 >= st.count || st.slots[dg0].spec.op != HE_SUM || st.eff_a[dg0] != s_dyn ||
        st.slots[dg0].spec.count != st.slots[dg0].spec.inner) {
        return false;
    }
    std::vector<uint64_t> dg_chain = {dg0};
    uint64_t dg_rows = st.slots[dg0].spec.cols;
    uint64_t last_dg = dg0;
    while (true) {
        const uint64_t nxt = st.next_op(last_dg + 1);
        if (nxt >= st.count) break;
        const auto &sn = st.slots[nxt].spec;
        if (sn.op != HE_SUM || st.eff_a[nxt] != last_dg || sn.count != sn.inner) break;
        dg_rows *= sn.cols;
        last_dg = nxt;
        dg_chain.push_back(nxt);
    }
    if (dg_rows != rows || st.slots[last_dg].spec.count != cols) return false;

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
    if (!is_flat_binary_op(sp2, HE_MUL, total) ||
        !((st.eff_a[k[2]] == s_dn && st.eff_b[k[2]] == k[1]) ||
          (st.eff_a[k[2]] == k[1] && st.eff_b[k[2]] == s_dn))) {
        return false;
    }
    if (!is_flat_unary_op(sp3, HE_NEG, total) || st.eff_a[k[3]] != k[2]) return false;
    if (sp4.op != HE_SUM || st.eff_a[k[4]] != k[3] ||
        sp4.count != rows || sp4.cols != cols || sp4.inner != 1) {
        return false;
    }
    if (!is_flat_binary_op(sp5, HE_ADD, rows) ||
        st.eff_a[k[5]] != dev_slot || st.eff_b[k[5]] != dev_slot) {
        return false;
    }
    if (!is_flat_binary_op(sp6, HE_DIV, rows) ||
        st.eff_a[k[6]] != k[4] || st.eff_b[k[6]] != k[5]) {
        return false;
    }
    if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6] ||
        st.slots[st.eff_b[k[7]]].spec.op != HE_LEAF) {
        return false;
    }
    if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
        sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) {
        return false;
    }
    if (!is_flat_binary_op(sp9, HE_ADD, total) || st.eff_a[k[9]] != st.eff_b[k[9]]) return false;
    const uint64_t centered_slot = st.eff_a[k[9]];
    // Mathematically guarantee norm == centered / dev!
    if (st.slots[norm_slot].spec.op != HE_DIV ||
        st.eff_a[norm_slot] != centered_slot || st.eff_b[norm_slot] != dev_slot) {
        return false;
    }
    if (!is_flat_binary_op(sp10, HE_MUL, total) ||
        !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
          (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) {
        return false;
    }
    if (!is_flat_binary_op(sp11, HE_ADD, total) ||
        !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
          (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) {
        return false;
    }
    if (!is_flat_unary_op(sp12, HE_NEG, total) || st.eff_a[k[12]] != k[11]) return false;
    if (sp13.op != HE_SUM || st.eff_a[k[13]] != k[12] ||
        sp13.count != rows || sp13.cols != cols || sp13.inner != 1) {
        return false;
    }
    if (!is_right_scalar_op(sp14, HE_MUL, rows) || st.eff_a[k[14]] != k[13] ||
        st.slots[st.eff_b[k[14]]].spec.op != HE_LEAF) {
        return false;
    }
    if (sp15.op != HE_GATHER || sp15.rank != 2 || sp15.dims[0] != rows || sp15.dims[1] != cols ||
        sp15.left[0] != 1 || sp15.left[1] != 0 || st.eff_a[k[15]] != k[14]) {
        return false;
    }
    if (!is_flat_binary_op(sp16, HE_ADD, total) ||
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

    const float *pdy = st.slots[dy_slot].data;
    const float *pnorm = st.slots[norm_slot].data;
    const float *pdev = st.slots[dev_slot].data;
    const float *pgam = st.slots[gamma_slot].data;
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
    {
        FusedTask t_dgb;
        st.add_read(t_dgb, dy_slot);
        st.add_read(t_dgb, norm_slot);
        for (uint64_t s : db_chain) t_dgb.writes.push_back(s);
        t_dgb.writes.push_back(s_dyn);
        for (uint64_t s : dg_chain) t_dgb.writes.push_back(s);
        const uint64_t quads = cols >> 2;
        t_dgb.run = [=](cudaStream_t stream, unsigned) {
            launch_layernorm_bwd_dgb_vec4(stream, rows, quads, pdy, pnorm, pdg, pdb);
            return status(cudaGetLastError());
        };
        st.emit(std::move(t_dgb));
    }
    {
        FusedTask t_dx;
        st.add_read(t_dx, dy_slot);
        st.add_read(t_dx, norm_slot);
        st.add_read(t_dx, dev_slot);
        st.add_read(t_dx, gamma_slot);
        t_dx.writes.push_back(s_dn);
        for (unsigned j = 0; j < 17; ++j) t_dx.writes.push_back(k[j]);
        t_dx.run = [=](cudaStream_t stream, unsigned) {
            launch_layernorm_bwd_dx_vec4(stream, rows, cols, pdy, pnorm, pdev, pgam, pdx);
            return status(cudaGetLastError());
        };
        st.emit(std::move(t_dx));
    }

    i = end_slot + 1;
    return true;
}

// 4. Autotuned multi-stream cuBLASLt Matmul (with optional zero-copy TransA/TransB,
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
                if (s1.op == HE_SUM && st.eff_a[n1] == i &&
                    s1.count == dst_size && s1.cols == batches && s1.inner == dst_size &&
                    st.dead_after(i, n1)) {
                    st.elided_slots[i] = 1;
                    FusedTask task;
                    st.add_read(task, a_slot);
                    st.add_read(task, b_slot);
                    task.writes = {i, n1};
                    CublasLtEngine *lt = st.lt;
                    const float *pa = st.slots[a_slot].data;
                    const float *pb = st.slots[b_slot].data;
                    float *out = st.slots[n1].data;
                    const int flat_K = static_cast<int>(batches * K);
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
                if (match_transpose_spec(st.slots[n1].spec, tb, tr, tc) &&
                    st.eff_a[n1] == i && tb == batches && tr == N && tc == M &&
                    st.dead_after(i, n1)) {
                    st.elided_slots[i] = 1;
                    FusedTask task;
                    st.add_read(task, a_slot);
                    st.add_read(task, b_slot);
                    task.writes = {i, n1};
                    CublasLtEngine *lt = st.lt;
                    const float *pa = st.slots[a_slot].data;
                    const float *pb = st.slots[b_slot].data;
                    float *out = st.slots[n1].data;
                    const bool new_ta = !trans_b;
                    const bool new_tb = !trans_a;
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

        // Pattern C: When raw matmul output is dead, fuse RowBias (+ optional ReLU) into cuBLASLt SASS!
        if (st.elide_dead && eff_B == 1) {
            const uint64_t n1 = st.next_op(i + 1);
            if (n1 < st.count && is_row_bcast_2d(st.slots[n1].spec, HE_ADD, uint64_t(eff_M), N) &&
                st.slots[n1].spec.a == i) {
                const uint64_t bias_slot = st.slots[n1].spec.b;
                const float *pbias = st.slots[bias_slot].data;
                const uint64_t n2 = st.next_op(n1 + 1);
                if (n2 < st.count && is_flat_unary_op(st.slots[n2].spec, HE_RELU, uint64_t(eff_M) * N) &&
                    st.slots[n2].spec.a == n1 &&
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

// 5. Fuse row bias + [0, 2, 1, 3] permute (Q/K/V projection bias + head split).
inline bool try_fuse_bias_permute_0213(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    if (!match_permute_0213_spec(st.slots[n1].spec, d0, d1, d2, d3)) return false;
    if (st.slots[n1].spec.a != i || (d3 & 3) != 0) return false;
    if (!is_row_bcast_2d(s0, HE_ADD, d0 * d2, d1 * d3)) return false;

    const uint64_t x_slot = st.eff_a[i];
    const uint64_t b_slot = s0.b;
    const float *px = st.slots[x_slot].data;
    const float *pb = st.slots[b_slot].data;
    float *ob = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *op = st.slots[n1].data;
    if (!aligned16(px) || !aligned16(pb) || !aligned16(op) || (ob && !aligned16(ob))) return false;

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

// 6. Fuse MSE forward + backward (7 ops -> 1 kernel) during training.
inline bool try_fuse_mse_fwd_bwd(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (n < 2 || !is_flat_binary_op(s0, HE_SUB, n)) return false;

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

    if (!is_flat_unary_op(s1, HE_SQUARE, n) || s1.a != idx[0]) return false;
    if (s2.op != HE_MEAN || s2.a != idx[1] || s2.count != 1 || s2.cols != n || s2.inner != 1)
        return false;
    if (!is_flat_binary_op(s3, HE_MUL, 1)) return false;
    if (s4.op != HE_GATHER || s4.rank != 1 || s4.left[0] != 0 || s4.a != idx[3] || s4.count != n)
        return false;
    if (!is_flat_binary_op(s5, HE_ADD, n) || s5.a != idx[0] || s5.b != idx[0]) return false;
    if (!is_flat_binary_op(s6, HE_MUL, n) ||
        !((s6.a == idx[4] && s6.b == idx[5]) || (s6.a == idx[5] && s6.b == idx[4]))) {
        return false;
    }
    if (!st.dead_after(idx[0], idx[6]) || !st.dead_after(idx[1], idx[6]) ||
        !st.dead_after(idx[3], idx[6]) || !st.dead_after(idx[4], idx[6]) ||
        !st.dead_after(idx[5], idx[6])) {
        return false;
    }

    const uint64_t y_slot = st.eff_a[i], tgt_slot = s0.b;
    const uint64_t seed_slot = s3.a, inv_n_slot = s3.b;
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
                n, py, pt, pseed, pinv, ploss, pdy, nullptr);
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

// 7. Fuse ReLU backward: mask = positive(act); dx = dy * mask.
inline bool try_fuse_relu_bwd(ScheduleState &st, uint64_t &i) {
    const auto &s0 = st.slots[i].spec;
    if (!is_flat_unary_op(s0, HE_POSITIVE, s0.count)) return false;
    const uint64_t n1 = st.next_op(i + 1);
    if (n1 >= st.count) return false;
    const auto &s1 = st.slots[n1].spec;
    if (!is_flat_binary_op(s1, HE_MUL, s0.count)) return false;
    uint64_t dy_slot = 0;
    if (s1.a == i) dy_slot = s1.b;
    else if (s1.b == i) dy_slot = st.eff_a[n1];
    else return false;

    const uint64_t act_slot = st.eff_a[i];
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

// 8. Fuse Adam bias-correction powers + up to 16 consecutive Adam/AdamW updates into ONE launch.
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
        const uint64_t blocks = (work + block_size - 1) / block_size;
        if (blocks == 0 || blocks > 65535 || total_blocks + blocks > 65535) break;
        matches[nmatch++] = m;
        total_blocks += static_cast<uint32_t>(blocks);
        cur = st.next_op(m.end_pos + 1);
    }

    if (has_powers && nmatch == 0) {
        const bool chk1 = st.consume_update_check(p_idx[0]);
        const bool chk2 = st.consume_update_check(p_idx[2]);
        FusedTask task;
        st.add_read(task, st.slots[p_idx[0]].spec.a);
        st.add_read(task, st.slots[p_idx[0]].spec.b);
        st.add_read(task, st.slots[p_idx[1]].spec.a);
        st.add_read(task, st.slots[p_idx[2]].spec.a);
        st.add_read(task, st.slots[p_idx[2]].spec.b);
        task.writes = {p_idx[0], p_idx[1], p_idx[2], p_idx[3]};
        const float *p1 = st.slots[st.slots[p_idx[0]].spec.a].data;
        const float *b1 = st.slots[st.slots[p_idx[0]].spec.b].data;
        const float *one = st.slots[st.slots[p_idx[1]].spec.a].data;
        float *p1_out = st.slots[p_idx[0]].data;
        float *c1_out = st.slots[p_idx[1]].data;
        const float *p2 = st.slots[st.slots[p_idx[2]].spec.a].data;
        const float *b2 = st.slots[st.slots[p_idx[2]].spec.b].data;
        float *p2_out = st.slots[p_idx[2]].data;
        float *c2_out = st.slots[p_idx[3]].data;
        int *inv = st.invalid;
        task.run = [=](cudaStream_t stream, unsigned) {
            adam_powers_kernel<<<1, 1, 0, stream>>>(
                p1, b1, one, p1_out, c1_out, chk1, p2, b2, p2_out, c2_out, chk2, inv);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = p_idx[3] + 1;
        return true;
    }

    if (nmatch == 0) {
        AdamMatch m{};
        if (!match_adam_step_at(st, i, m)) return false;
        const bool chk_m = st.consume_update_check(m.m_out);
        const bool chk_v = st.consume_update_check(m.v_out);
        const bool chk_w = st.consume_update_check(m.w_out);
        FusedTask task;
        st.add_read(task, m.grad);
        st.add_read(task, m.m_in);
        st.add_read(task, m.v_in);
        st.add_read(task, m.w_in);
        st.add_read(task, m.c1);
        st.add_read(task, m.c2);
        for (unsigned k = 0; k < m.total_ops; ++k) task.writes.push_back(m.all_slots[k]);
        const float *pg = st.slots[m.grad].data;
        const float *pm = st.slots[m.m_in].data;
        const float *pv = st.slots[m.v_in].data;
        const float *pw = st.slots[m.w_in].data;
        float *om = st.slots[m.m_out].data;
        float *ov = st.slots[m.v_out].data;
        float *ow = st.slots[m.w_out].data;
        const float *a1 = st.slots[m.a1].data, *a2 = st.slots[m.a2].data;
        const float *b1 = st.slots[m.b1].data, *b2 = st.slots[m.b2].data;
        const float *c1 = st.slots[m.c1].data, *c2 = st.slots[m.c2].data;
        const float *eps = st.slots[m.eps].data, *lr = st.slots[m.lr].data;
        const float *wd = m.has_wd ? st.slots[m.wd].data : nullptr;
        int *inv = st.invalid;
        const uint64_t n = m.n;
        task.run = [=](cudaStream_t stream, unsigned) {
            const uint64_t work = n >= 4 ? (n >> 2) : n;
            const unsigned blocks = grid_size((work + block_size - 1) / block_size);
            adam_step_kernel<<<blocks, block_size, 0, stream>>>(
                n, pg, pm, pv, pw, om, ov, ow, a1, a2, b1, b2, c1, c2, eps, lr, wd,
                chk_m, chk_v, chk_w, inv);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = m.end_pos + 1;
        return true;
    }

    AdamMultiBatch batch{};
    batch.count = nmatch;
    batch.has_powers = has_powers ? 1u : 0u;
    FusedTask task;
    if (has_powers) {
        const bool chk1 = st.consume_update_check(p_idx[0]);
        const bool chk2 = st.consume_update_check(p_idx[2]);
        batch.pow_flags = (chk1 ? 1u : 0u) | (chk2 ? 2u : 0u);
        batch.p1 = st.slots[st.slots[p_idx[0]].spec.a].data;
        batch.one = st.slots[st.slots[p_idx[1]].spec.a].data;
        batch.p1_out = st.slots[p_idx[0]].data;
        batch.c1_out = st.slots[p_idx[1]].data;
        batch.p2 = st.slots[st.slots[p_idx[2]].spec.a].data;
        batch.p2_out = st.slots[p_idx[2]].data;
        batch.c2_out = st.slots[p_idx[3]].data;
        st.add_read(task, st.slots[p_idx[0]].spec.a);
        st.add_read(task, st.slots[p_idx[2]].spec.a);
        for (unsigned k = 0; k < 4; ++k) task.writes.push_back(p_idx[k]);
    }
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

    uint32_t boff = 0;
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
        td.flags = (chk_m ? 1u : 0u) | (chk_v ? 2u : 0u) | (chk_w ? 4u : 0u);
        const uint64_t quads = m.n >> 2;
        const bool vec4 = quads > 0 && aligned16(td.grad) && aligned16(td.m_in) &&
                          aligned16(td.v_in) && aligned16(td.w_in) && aligned16(td.m_out) &&
                          aligned16(td.v_out) && aligned16(td.w_out);
        const uint64_t work = vec4 ? quads : m.n;
        boff += static_cast<uint32_t>((work + block_size - 1) / block_size);
        st.add_read(task, m.grad);
        st.add_read(task, m.m_in);
        st.add_read(task, m.v_in);
        st.add_read(task, m.w_in);
        for (unsigned u = 0; u < m.total_ops; ++u) task.writes.push_back(m.all_slots[u]);
    }

    int *inv = st.invalid;
    task.run = [=](cudaStream_t stream, unsigned) {
        adam_multi_step_kernel<<<boff, block_size, 0, stream>>>(batch, inv);
        return status(cudaGetLastError());
    };
    st.emit(std::move(task));
    i = matches[nmatch - 1].end_pos + 1;
    return true;
}

// 9. Fuse consecutive leading-axis Sum/Mean reductions (e.g. Conv2d/Linear d_bias).
inline bool try_fuse_chained_reduce(ScheduleState &st, uint64_t &i) {
    if (!st.elide_dead) return false;
    const auto &s0 = st.slots[i].spec;
    if ((s0.op != HE_SUM && s0.op != HE_MEAN) || s0.count != s0.inner) return false;

    uint64_t total_cols = s0.cols;
    uint64_t last = i;
    std::vector<uint64_t> chain = {i};
    while (true) {
        const uint64_t nxt = st.next_op(last + 1);
        if (nxt >= st.count) break;
        const auto &sn = st.slots[nxt].spec;
        if (sn.op != s0.op || sn.a != last || sn.count != sn.inner) break;
        if (!st.dead_after(last, nxt)) break;
        total_cols *= sn.cols;
        last = nxt;
        chain.push_back(nxt);
    }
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

// 10. Fuse LayerNorm affine tail (fallback for cols > 2048).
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
    const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
    const float *px = st.slots[s.a].data;
    const float *pstd = st.slots[s.b].data;
    const float *pg = st.slots[st.slots[n1].spec.b].data;
    const float *pb = st.slots[st.slots[n2].spec.b].data;
    float *on = st.elide_if_dead(i, n2) ? nullptr : st.slots[i].data;
    float *os = st.elide_if_dead(n1, n2) ? nullptr : st.slots[n1].data;
    float *out = st.slots[n2].data;

    FusedTask task;
    st.add_read(task, s.a);
    st.add_read(task, s.b);
    st.add_read(task, st.slots[n1].spec.b);
    st.add_read(task, st.slots[n2].spec.b);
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

// 11. Fuse 2D row/col broadcast binary + unary.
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
    const uint64_t bin_op = s.op, un_op = st.slots[n1].spec.op;
    const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
    const float *pa = st.slots[s.a].data;
    const float *pb = st.slots[s.b].data;
    float *mid = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *out = st.slots[n1].data;

    FusedTask task;
    st.add_read(task, s.a);
    st.add_read(task, s.b);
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

// 12. Fuse scalar scale + 2D row add.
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
    const uint64_t rows = st.slots[n1].spec.dims[0], quads = st.slots[n1].spec.dims[1] >> 2;
    const float *pa = st.slots[s.a].data;
    const float *psc = st.slots[s.b].data;
    const float *prow = st.slots[st.slots[n1].spec.b].data;
    float *os = st.elide_if_dead(i, n1) ? nullptr : st.slots[i].data;
    float *out = st.slots[n1].data;

    FusedTask task;
    st.add_read(task, s.a);
    st.add_read(task, s.b);
    st.add_read(task, st.slots[n1].spec.b);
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

// 13. Fuse SGD and SGD+momentum updates during training.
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
                n, pg, nullptr, pw, nullptr, ow, nullptr, lr, nullptr, false, chk_w, inv);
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
                n, pg, pm, pw, om, ow, beta, lr, nullptr, chk_m, chk_w, inv);
            return status(cudaGetLastError());
        };
        st.emit(std::move(task));
        i = k3 + 1;
        return true;
    }
    return false;
}

// 14. Fuse Softmax backward (+ optional trailing attention scale) during training:
// d_log_p = dp * probs -> total = sum_axis(d_log_p) -> weighted = probs * total -> dx = d_log_p - weighted [-> dx * scale].
inline bool try_fuse_softmax_bwd(ScheduleState &st, uint64_t &i) {
    if (!st.training) return false;
    const auto &s0 = st.slots[i].spec;
    const uint64_t n = s0.count;
    if (!is_flat_binary_op(s0, HE_MUL, n)) return false;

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

    if (!is_flat_binary_op(s3, HE_SUB, n) || st.eff_a[n3] != i || st.eff_b[n3] != n2) return false;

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

// 15. Fuse scalar binary op + broadcast fill (e.g. mean backward seed * inv_n -> fill).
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

// 16. Fuse consecutive flat elementwise pair when intermediate is dead.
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
    if (mode == 255) return false;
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

inline bool try_fuse_next(ScheduleState &st, uint64_t &i) {
    return try_fuse_flash_attn_fwd(st, i) ||
           try_fuse_layernorm_full(st, i) ||
           try_fuse_layernorm_bwd(st, i) ||
           try_fuse_scale_mask_softmax(st, i) ||
           try_fuse_softmax(st, i) ||
           try_fuse_softmax_bwd(st, i) ||
           try_fuse_matmul(st, i) ||
           try_fuse_bias_permute_0213(st, i) ||
           try_fuse_mse_fwd_bwd(st, i) ||
           try_fuse_relu_bwd(st, i) ||
           try_fuse_adam_multi(st, i) ||
           try_fuse_chained_reduce(st, i) ||
           try_fuse_norm_affine(st, i) ||
           try_fuse_broadcast_unary(st, i) ||
           try_fuse_scale_add_row(st, i) ||
           try_fuse_scalar_op_fill(st, i) ||
           try_fuse_sgd_step(st, i) ||
           try_fuse_flat_pair(st, i);
}

} // namespace heme
