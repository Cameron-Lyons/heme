// Fused DAG task representation and schedule liveness, forwarding, and elision state.
#pragma once

#include "predicates.cuh"
#include "../gemm.hpp"
#include "../gemm_lt.cuh"
#include "../launch.cuh"
#include <functional>
#include <vector>

namespace heme {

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
    uint64_t lse_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    bool interleaved = false;
    bool save_lse = false;
    std::vector<uint64_t> all_writes;
    std::vector<uint64_t> elided;
};

struct FlashAttnBwdMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, o_slot = 0, do_slot = 0;
    uint64_t scale_slot = 0, mask_slot = 0, lse_slot = 0, d_scratch_slot = 0;
    uint64_t dq_slot = 0, dk_slot = 0, dv_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    std::vector<uint64_t> all_writes;
    std::vector<uint64_t> elided;
};

struct GluMatch {
    uint64_t gate_slot = 0;
    uint64_t up_slot = 0;
    uint64_t act_slot = 0;
    bool is_gelu = false;
};

struct ScheduleState {
    const Slot *slots;
    uint64_t count;
    bool training;
    bool elide_dead;
    bool pool_active;
    uint64_t objective;
    cublasHandle_t blas;
    CublasLtEngine *lt;
    double *reduce_scratch;
    int *invalid;

    std::vector<uint64_t> eff_a;
    std::vector<uint64_t> eff_b;
    std::vector<uint64_t> eff_c;
    std::vector<uint64_t> last_user;
    std::vector<uint32_t> use_count;
    std::vector<uint8_t> is_update_src;
    std::vector<uint8_t> checked;
    std::vector<uint8_t> elide_transpose;
    std::vector<uint8_t> elide_op;
    std::vector<uint8_t> elided_slots;
    std::vector<int> flash_match_idx;
    std::vector<FlashAttnMatch> flash_matches;
    std::vector<int> flash_bwd_match_idx;
    std::vector<FlashAttnBwdMatch> flash_bwd_matches;
    std::vector<int> glu_match_idx;
    std::vector<GluMatch> glu_matches;
    std::vector<FusedTask> tasks;

    static bool has_a(const HemeSpec &sp) { return has_a_operand(sp); }
    static bool has_b(const HemeSpec &sp) { return has_b_operand(sp); }
    static bool has_c(const HemeSpec &sp) { return has_c_operand(sp); }

    ScheduleState(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                  const Update *updates, size_t changes, uint64_t objective,
                  cublasHandle_t blas, CublasLtEngine *lt,
                  double *reduce_scratch, int *invalid, bool full_fusion = true,
                  bool pool_active = false)
        : slots(slots), count(count), training(training), elide_dead(elide_dead),
          pool_active(pool_active), objective(objective), blas(blas), lt(lt),
          reduce_scratch(reduce_scratch), invalid(invalid) {
        eff_a.resize(count, 0);
        eff_b.resize(count, 0);
        eff_c.resize(count, 0);
        elide_transpose.assign(count, 0);
        elide_op.assign(count, 0);
        elided_slots.assign(count, 0);
        flash_match_idx.assign(count, -1);
        flash_bwd_match_idx.assign(count, -1);
        glu_match_idx.assign(count, -1);
        for (uint64_t j = 0; j < count; ++j) {
            eff_a[j] = slots[j].spec.a;
            eff_b[j] = slots[j].spec.b;
            eff_c[j] = slots[j].spec.c;
        }
        is_update_src.assign(count, 0);
        checked.assign(count, 0);
        if (training) {
            for (size_t u = 0; u < changes; ++u) is_update_src[updates[u].source] = 1;
        }
        if (!elide_dead) return;

        // Initial raw use counts so forward-fast never elides a graph sink.
        std::vector<uint32_t> raw_uses(count, 0);
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF) continue;
            if (has_a(sp)) ++raw_uses[sp.a];
            if (has_b(sp)) ++raw_uses[sp.b];
            if (has_c(sp)) ++raw_uses[sp.c];
        }
        auto can_elide_slot = [&](uint64_t j) -> bool {
            if (training) return j != objective && !is_update_src[j];
            return raw_uses[j] > 0 && j + 1 < count;
        };

        // Pre-pass 1 (non-pooled F32 schedules): forward positive(pre_relu) -> positive(relu(pre_relu)),
        // CSE duplicate exp(log_softmax), and cancel double transposes transpose(transpose(x)) -> x.
        if (full_fusion && !pool_active) {
            std::vector<uint64_t> relu_of(count, count);
            std::vector<uint64_t> exp_of(count, count);
            std::vector<uint64_t> alias_of(count, count);
            for (uint64_t j = 0; j < count; ++j) {
                const auto &sp = slots[j].spec;
                if (sp.op == HE_LEAF) continue;
                if (has_a(sp) && alias_of[eff_a[j]] < j) eff_a[j] = alias_of[eff_a[j]];
                if (has_b(sp) && alias_of[eff_b[j]] < j) eff_b[j] = alias_of[eff_b[j]];
                if (has_c(sp) && alias_of[eff_c[j]] < j) eff_c[j] = alias_of[eff_c[j]];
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
        }

        auto recompute_liveness = [&]() {
            last_user.assign(count, 0);
            use_count.assign(count, 0);
            for (uint64_t j = 0; j < count; ++j) {
                const auto &sp = slots[j].spec;
                if (sp.op == HE_LEAF || elide_op[j]) continue;
                if (has_a(sp)) {
                    const uint64_t a = eff_a[j];
                    if (j > last_user[a]) last_user[a] = j;
                    ++use_count[a];
                }
                if (has_b(sp)) {
                    const uint64_t b = eff_b[j];
                    if (j > last_user[b]) last_user[b] = j;
                    ++use_count[b];
                }
                if (has_c(sp)) {
                    const uint64_t c = eff_c[j];
                    if (j > last_user[c]) last_user[c] = j;
                    ++use_count[c];
                }
            }
        };
        recompute_liveness();

        // Pre-pass 2 (non-pooled F32 & typed schedules): elide 2D / batched-2D transposes
        // consumed exclusively by compatible matmuls (preserving exact dtype match).
        if (!pool_active) {
            for (uint64_t t = 0; t < count; ++t) {
                if (!can_elide_slot(t) || use_count[t] == 0 || elide_op[t]) continue;
                const uint64_t src = eff_a[t];
                if (slots[t].dtype != slots[src].dtype) continue;
                if (!full_fusion && slots[t].dtype != HE_DTYPE_F32 && lt == nullptr) continue;
                uint64_t tb = 0, tr = 0, tc = 0;
                if (!match_transpose_spec(slots[t].spec, tb, tr, tc)) continue;
                if (slots[t].spec.count != tb * tr * tc) continue;

                bool ok = true;
                for (uint64_t j = t + 1; j <= last_user[t] && ok; ++j) {
                    const auto &sp = slots[j].spec;
                    if (sp.op == HE_LEAF || elide_op[j]) continue;
                    const bool uses_a = has_a(sp) && (eff_a[j] == t);
                    const bool uses_b = has_b(sp) && (eff_b[j] == t);
                    const bool uses_c = has_c(sp) && (eff_c[j] == t);
                    if (!uses_a && !uses_b && !uses_c) continue;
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
                    const bool mm_typed =
                        slots[eff_a[j]].dtype != HE_DTYPE_F32 ||
                        slots[eff_b[j]].dtype != HE_DTYPE_F32 ||
                        slots[j].dtype != HE_DTYPE_F32;
                    if (ok && mm_typed) {
                        const bool flat_sh = (mm_batches > 1 && layout == BatchLayout::SharedRight &&
                                              !uses_a && mm_batches <= static_cast<uint64_t>(INT_MAX) / sp.rows);
                        const bool lt_ok =
                            lt != nullptr &&
                            !is_exact_matmul(slots[eff_a[j]].dtype, slots[eff_b[j]].dtype,
                                             slots[j].dtype) &&
                            (mm_batches == 1 || flat_sh ||
                             (layout == BatchLayout::Paired && mm_batches <= static_cast<uint64_t>(INT_MAX)));
                        if (!lt_ok) ok = false;
                    }
                }
                if (ok) {
                    elide_transpose[t] = 1;
                    elided_slots[t] = 1;
                    if (last_user[t] > last_user[src]) last_user[src] = last_user[t];
                    use_count[src] += use_count[t];
                }
            }

            // Pre-pass 2b: detect SwiGLU (`silu(gate) * up`) & GeGLU (`gelu(gate) * up`),
            // even when `up_proj` sits between `silu(gate_proj)` and `mul`!
            for (uint64_t j = 0; j < count; ++j) {
                if (elide_op[j] || elide_transpose[j]) continue;
                const auto &sp = slots[j].spec;
                if (!is_flat_op(sp, HE_MUL, sp.count) || sp.count < 4) continue;
                const uint32_t dt = slots[j].dtype;
                if (dt != HE_DTYPE_F32 && dt != HE_DTYPE_F16 && dt != HE_DTYPE_BF16) continue;
                const uint64_t a = eff_a[j], b = eff_b[j];
                if (a == b || slots[a].dtype != dt || slots[b].dtype != dt) continue;
                auto try_act_side = [&](uint64_t act, uint64_t up) -> bool {
                    if (elide_op[act] || elide_transpose[act] || elide_transpose[up]) return false;
                    const auto &sa = slots[act].spec;
                    if ((sa.op != HE_SILU && sa.op != HE_GELU) || sa.rank != 0 || sa.count != sp.count)
                        return false;
                    if (use_count[act] != 1 || !can_elide_slot(act)) return false;
                    const uint64_t gsrc = eff_a[act];
                    if (elide_transpose[gsrc] || slots[gsrc].dtype != dt) return false;
                    elide_op[act] = 1;
                    elided_slots[act] = 1;
                    if (j > last_user[gsrc]) last_user[gsrc] = j;
                    GluMatch gm{};
                    gm.gate_slot = gsrc;
                    gm.up_slot = up;
                    gm.act_slot = act;
                    gm.is_gelu = (sa.op == HE_GELU);
                    glu_match_idx[j] = static_cast<int>(glu_matches.size());
                    glu_matches.push_back(gm);
                    return true;
                };
                if (!try_act_side(a, b)) (void)try_act_side(b, a);
            }
        }

        // Pre-pass 3: detect FlashAttention blocks (non-pooled schedules).
        if (pool_active) return;
        for (uint64_t i = 0; i < count; ++i) {
            if (elide_op[i] || elide_transpose[i]) continue;
            const auto &s_sc = slots[i].spec;
            if (s_sc.op != HE_MATMUL) continue;
            const uint64_t Dh = s_sc.inner;
            if (Dh != 32 && Dh != 64 && Dh != 128 && Dh != 256) continue;
            const uint64_t Tq = s_sc.rows, Tk = s_sc.cols;
            if (Tk < 64) continue;
            const uint64_t batches = s_sc.count / (Tq * Tk);
            if (batches == 0 || (batches > 1 && batch_layout(s_sc) != BatchLayout::Paired))
                continue;
            const uint64_t raw_a = eff_a[i], raw_b = eff_b[i];
            if (elide_transpose[raw_a]) continue;
            bool local_elide_kt = false;
            if (!elide_transpose[raw_b]) {
                if (full_fusion || training || elide_op[raw_b] || use_count[raw_b] != 1 ||
                    !can_elide_slot(raw_b)) {
                    continue;
                }
                uint64_t tb = 0, tr = 0, tc = 0;
                if (!match_transpose_spec(slots[raw_b].spec, tb, tr, tc) ||
                    slots[raw_b].spec.count != tb * tr * tc ||
                    tr != Dh || tc != Tk ||
                    !((tb == 1 && batches == 1) || tb == batches) ||
                    slots[raw_b].dtype != slots[eff_a[raw_b]].dtype) {
                    continue;
                }
                local_elide_kt = true;
            }
            const uint64_t q_slot = raw_a;
            const uint64_t k_slot = eff_a[raw_b];

            const uint64_t n_sc = next_op(i + 1);
            if (n_sc >= count) continue;
            const auto &sp_sc = slots[n_sc].spec;
            if (sp_sc.op != HE_MUL || sp_sc.rank != 1 || sp_sc.left[0] != 1 ||
                sp_sc.right[0] != 0 || eff_a[n_sc] != i || sp_sc.count != s_sc.count) {
                continue;
            }
            const uint64_t scale_slot = eff_b[n_sc];
            if (!is_external(scale_slot, i)) continue;

            uint64_t cur = next_op(n_sc + 1);
            if (cur >= count) continue;
            bool has_mask = false;
            uint64_t mask_slot = 0, masked_slot = 0, mask_rows = 1;
            uint64_t ls_slot = cur;
            if (slots[cur].spec.op == HE_ADD && eff_a[cur] == n_sc &&
                slots[cur].spec.count == s_sc.count) {
                const auto &sm = slots[cur].spec;
                const uint64_t cur_b = eff_b[cur];
                if (!is_external(cur_b, i)) continue;
                if (sm.rank == 2 && sm.left[0] == sm.dims[1] && sm.left[1] == 1 &&
                    sm.right[0] == 0 && sm.right[1] == 1 && sm.dims[1] % Tk == 0) {
                    mask_rows = sm.dims[1] / Tk;
                } else if (is_flat_op(sm, HE_ADD, s_sc.count)) {
                    mask_rows = batches * Tq;
                } else {
                    continue;
                }
                has_mask = true;
                mask_slot = cur_b;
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
            if (!is_flat_op(slots[exp_slot].spec, HE_EXP, s_sc.count) ||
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
            if (!is_external(v_slot, i)) continue;

            bool matched_fwd_only = false;
            if (!training) {
                // Check for GQA repeat_interleave on K and V (`[B, Hkv, Tk, Dh] -> [B, Hq, Tk, Dh]`).
                uint64_t kv_batches = batches, gqa_group = 1;
                bool elide_gqa = false;
                uint64_t k_src = k_slot, v_src = v_slot;
                uint64_t kb_k = 0, grp_k = 1, kb_v = 0, grp_v = 1;
                const uint32_t expected_k_gqa_uses = local_elide_kt ? 1u : 2u;
                if (match_gqa_repeat_spec(slots[k_slot].spec, batches, Tk * Dh, kb_k, grp_k) &&
                    match_gqa_repeat_spec(slots[v_slot].spec, batches, Tk * Dh, kb_v, grp_v) &&
                    kb_k == kb_v && grp_k == grp_v &&
                    use_count[k_slot] == expected_k_gqa_uses && use_count[v_slot] == 1 &&
                    can_elide_slot(k_slot) && can_elide_slot(v_slot)) {
                    elide_gqa = true;
                    kv_batches = kb_k;
                    gqa_group = grp_k;
                    k_src = eff_a[k_slot];
                    v_src = eff_a[v_slot];
                }

                // Check if Q, K_src, V_src came from single-use permute_0213 and heads goes to permute_0213!
                bool interleaved = false;
                uint64_t out_slot = hd_slot, end_slot = hd_slot;
                uint64_t q_in = q_slot, k_in = k_src, v_in = v_src;
                uint32_t B_dim = 1, Hq_dim = static_cast<uint32_t>(batches);
                uint32_t Hkv_dim = static_cast<uint32_t>(kv_batches);

                const uint64_t mg_slot = next_op(hd_slot + 1);
                if (mg_slot < count) {
                    uint64_t q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m0, m1, m2, m3;
                    const uint32_t expected_k_uses = (elide_gqa || local_elide_kt) ? 1u : 2u;
                    if (match_permute_0213_spec(slots[q_slot].spec, q0, q1, q2, q3) &&
                        match_permute_0213_spec(slots[k_src].spec, k0, k1, k2, k3) &&
                        match_permute_0213_spec(slots[v_src].spec, v0, v1, v2, v3) &&
                        match_permute_0213_spec(slots[mg_slot].spec, m0, m1, m2, m3) &&
                        eff_a[mg_slot] == hd_slot &&
                        q0 * q1 == batches && q2 == Tq && q3 == Dh &&
                        k0 == q0 && k1 * gqa_group == q1 && k2 == Tk && k3 == Dh &&
                        v0 == q0 && v1 == k1 && v2 == Tk && v3 == Dh &&
                        m0 == q0 && m1 == Tq && m2 == q1 && m3 == Dh &&
                        use_count[q_slot] == 1 && use_count[k_src] == expected_k_uses &&
                        use_count[v_src] == 1 &&
                        can_elide_slot(q_slot) && can_elide_slot(k_src) &&
                        can_elide_slot(v_src) && dead_after(hd_slot, mg_slot)) {
                        interleaved = true;
                        B_dim = static_cast<uint32_t>(q0);
                        Hq_dim = static_cast<uint32_t>(q1);
                        Hkv_dim = static_cast<uint32_t>(k1);
                        q_in = eff_a[q_slot];
                        k_in = eff_a[k_src];
                        v_in = eff_a[v_src];
                        out_slot = mg_slot;
                        end_slot = mg_slot;
                    }
                }

                const bool fwd_dead_ok =
                    dead_after(i, end_slot) && dead_after(n_sc, end_slot) &&
                    (!has_mask || dead_after(masked_slot, end_slot)) &&
                    dead_after(ls_slot, end_slot) && dead_after(exp_slot, end_slot);

                // Verify consistent native dtype supported by FlashAttention (F32 or WMMA F16/BF16).
                const uint32_t fa_dt = slots[q_in].dtype;
                const bool fa_dt_ok =
                    (fa_dt == HE_DTYPE_F32 || fa_dt == HE_DTYPE_F16 || fa_dt == HE_DTYPE_BF16) &&
                    slots[k_in].dtype == fa_dt && slots[v_in].dtype == fa_dt &&
                    slots[out_slot].dtype == fa_dt &&
                    slots[q_slot].dtype == fa_dt && slots[k_slot].dtype == fa_dt &&
                    slots[k_src].dtype == fa_dt && slots[v_src].dtype == fa_dt &&
                    slots[v_slot].dtype == fa_dt && slots[hd_slot].dtype == fa_dt &&
                    slots[exp_slot].dtype == fa_dt && step_holds(i, hd_slot, fa_dt) &&
                    slots[scale_slot].dtype == HE_DTYPE_F32 &&
                    (!has_mask || slots[mask_slot].dtype == HE_DTYPE_F32 ||
                     (fa_dt != HE_DTYPE_F32 && slots[mask_slot].dtype == fa_dt));

                if (fwd_dead_ok && fa_dt_ok) {
                    FlashAttnMatch fm;
                    fm.end_slot = end_slot;
                    fm.q_in = q_in; fm.k_in = k_in; fm.v_in = v_in;
                    fm.scale_slot = scale_slot; fm.mask_slot = mask_slot; fm.out_slot = out_slot;
                    fm.B = B_dim; fm.Hq = Hq_dim; fm.Hkv = Hkv_dim;
                    fm.Tq = static_cast<uint32_t>(Tq); fm.Tk = static_cast<uint32_t>(Tk);
                    fm.Dh = static_cast<uint32_t>(Dh);
                    fm.mask_rows = static_cast<uint32_t>(mask_rows);
                    fm.has_mask = has_mask;
                    fm.interleaved = interleaved;
                    fm.save_lse = false;
                    fm.all_writes = {i, n_sc};
                    fm.elided = {i, n_sc};
                    if (has_mask) { fm.all_writes.push_back(masked_slot); fm.elided.push_back(masked_slot); }
                    fm.all_writes.push_back(ls_slot); fm.elided.push_back(ls_slot);
                    fm.all_writes.push_back(exp_slot); fm.elided.push_back(exp_slot);
                    fm.all_writes.push_back(hd_slot);
                    if (local_elide_kt) {
                        elide_op[raw_b] = 1; elided_slots[raw_b] = 1;
                        if (end_slot > last_user[k_slot]) last_user[k_slot] = end_slot;
                    }
                    if (elide_gqa) {
                        elide_op[k_slot] = 1; elided_slots[k_slot] = 1;
                        elide_op[v_slot] = 1; elided_slots[v_slot] = 1;
                        if (end_slot > last_user[k_src]) last_user[k_src] = end_slot;
                        if (end_slot > last_user[v_src]) last_user[v_src] = end_slot;
                    }
                    if (interleaved) {
                        fm.elided.push_back(hd_slot);
                        fm.all_writes.push_back(mg_slot);
                        elide_op[q_slot] = 1; elided_slots[q_slot] = 1;
                        elide_op[k_src] = 1; elided_slots[k_src] = 1;
                        elide_op[v_src] = 1; elided_slots[v_src] = 1;
                        if (end_slot > last_user[q_in]) last_user[q_in] = end_slot;
                        if (end_slot > last_user[k_in]) last_user[k_in] = end_slot;
                        if (end_slot > last_user[v_in]) last_user[v_in] = end_slot;
                    }
                    flash_match_idx[i] = static_cast<int>(flash_matches.size());
                    flash_matches.push_back(std::move(fm));
                    i = end_slot;
                    matched_fwd_only = true;
                }
            }
            const bool simt_bwd_profitable =
                training ||
                (lt && lt->uses_low_precision_cast() ? (Tk >= 1024) : (Tk >= 512));
            const uint32_t bwd_dt = slots[q_slot].dtype;
            const bool bwd_dt_ok =
                (bwd_dt == HE_DTYPE_F32 || bwd_dt == HE_DTYPE_F16 || bwd_dt == HE_DTYPE_BF16) &&
                slots[k_slot].dtype == bwd_dt && slots[v_slot].dtype == bwd_dt &&
                slots[hd_slot].dtype == bwd_dt && slots[exp_slot].dtype == bwd_dt &&
                step_holds(i, hd_slot, bwd_dt) && slots[scale_slot].dtype == HE_DTYPE_F32 &&
                (!has_mask || slots[mask_slot].dtype == HE_DTYPE_F32 ||
                 (bwd_dt != HE_DTYPE_F32 && slots[mask_slot].dtype == bwd_dt)) &&
                // Without tensor cores the BF16 passes sum their scores in different orders.
                (bwd_dt != HE_DTYPE_BF16 || (lt && lt->supports_bf16()));
            if (!matched_fwd_only && bwd_dt_ok && (full_fusion || bwd_dt != HE_DTYPE_F32) && simt_bwd_profitable) {
                // Joint FlashAttention forward + backward matcher (always active in training mode,
                // and for long-sequence g.backward(loss)+g.forward() where O(T^2) memory dominates).
                // Forward intermediates i, n_sc, [masked_slot], ls_slot must be dead after exp_slot,
                // and exp_slot (probs) must only be consumed by hd_slot and the matching backward block.
                if (!dead_after(i, exp_slot) || !dead_after(n_sc, exp_slot) ||
                    (has_mask && !dead_after(masked_slot, exp_slot)) ||
                    !dead_after(ls_slot, exp_slot) || !can_elide_slot(exp_slot)) {
                    continue;
                }
                // Find the matching backward block starting at b0: dP = dO @ V^T.
                for (uint64_t b0 = next_any_op(hd_slot + 1); b0 < count; b0 = next_any_op(b0 + 1)) {
                    if (flash_bwd_match_idx[b0] >= 0) continue;
                    const auto &sp_b0 = slots[b0].spec;
                    if (sp_b0.op != HE_MATMUL || sp_b0.rows != Tq || sp_b0.cols != Tk ||
                        sp_b0.inner != Dh || sp_b0.count != s_sc.count ||
                        (batches != 1 && batch_layout(sp_b0) != BatchLayout::Paired)) {
                        continue;
                    }
                    const uint64_t raw_b0b = eff_b[b0];
                    if (!elide_transpose[raw_b0b] || eff_a[raw_b0b] != v_slot) continue;
                    const uint64_t do_slot = eff_a[b0];
                    if (elide_transpose[do_slot] || slots[do_slot].dtype != bwd_dt) continue;

                    uint64_t b[10];
                    b[0] = b0;
                    bool seq_ok = true;
                    for (unsigned k = 1; k < 10; ++k) {
                        b[k] = next_op(b[k - 1] + 1);
                        if (b[k] >= count) { seq_ok = false; break; }
                    }
                    if (!seq_ok) continue;

                    // b1: dV = probs^T @ dO
                    const auto &sp_b1 = slots[b[1]].spec;
                    if (sp_b1.op != HE_MATMUL || !elide_transpose[eff_a[b[1]]] ||
                        eff_a[eff_a[b[1]]] != exp_slot || eff_b[b[1]] != do_slot ||
                        slots[b[1]].dtype != bwd_dt ||
                        sp_b1.rows != Tk || sp_b1.inner != Tq || sp_b1.cols != Dh ||
                        sp_b1.count != batches * Tk * Dh ||
                        (batches != 1 && batch_layout(sp_b1) != BatchLayout::Paired)) {
                        continue;
                    }
                    // b2: d_ls = dP * probs
                    const auto &sp_b2 = slots[b[2]].spec;
                    if (!is_flat_op(sp_b2, HE_MUL, s_sc.count) ||
                        !((eff_a[b[2]] == b[0] && eff_b[b[2]] == exp_slot) ||
                          (eff_a[b[2]] == exp_slot && eff_b[b[2]] == b[0]))) {
                        continue;
                    }
                    // b3: total = sum_axis(d_ls, last_axis)
                    const auto &sp_b3 = slots[b[3]].spec;
                    if (sp_b3.op != HE_SUM || eff_a[b[3]] != b[2] || sp_b3.inner != 1 ||
                        sp_b3.cols != Tk || sp_b3.count != batches * Tq) {
                        continue;
                    }
                    // b4: weighted = probs * total
                    const auto &sp_b4 = slots[b[4]].spec;
                    const bool b4_ok =
                        ((batches * Tq == 1)
                             ? is_right_scalar_op(sp_b4, HE_MUL, s_sc.count)
                             : (sp_b4.op == HE_MUL && sp_b4.rank == 2 &&
                                sp_b4.dims[0] == batches * Tq && sp_b4.dims[1] == Tk &&
                                sp_b4.left[0] == Tk && sp_b4.left[1] == 1 &&
                                sp_b4.right[0] == 1 && sp_b4.right[1] == 0)) &&
                        eff_a[b[4]] == exp_slot && eff_b[b[4]] == b[3];
                    if (!b4_ok) continue;
                    // b5: d_logits = d_ls - weighted
                    const auto &sp_b5 = slots[b[5]].spec;
                    if (!is_flat_op(sp_b5, HE_SUB, s_sc.count) ||
                        eff_a[b[5]] != b[2] || eff_b[b[5]] != b[4]) {
                        continue;
                    }
                    // b6: d_scores = d_logits * scale
                    const auto &sp_b6 = slots[b[6]].spec;
                    if (!is_right_scalar_op(sp_b6, HE_MUL, s_sc.count) ||
                        eff_a[b[6]] != b[5] || eff_b[b[6]] != scale_slot) {
                        continue;
                    }
                    // b7: dQ = d_scores @ K
                    const auto &sp_b7 = slots[b[7]].spec;
                    if (sp_b7.op != HE_MATMUL || eff_a[b[7]] != b[6] ||
                        elide_transpose[eff_b[b[7]]] || eff_b[b[7]] != k_slot ||
                        slots[b[7]].dtype != bwd_dt ||
                        sp_b7.rows != Tq || sp_b7.inner != Tk || sp_b7.cols != Dh ||
                        sp_b7.count != batches * Tq * Dh ||
                        (batches != 1 && batch_layout(sp_b7) != BatchLayout::Paired)) {
                        continue;
                    }
                    // b8: d_kt = Q^T @ d_scores
                    const auto &sp_b8 = slots[b[8]].spec;
                    if (sp_b8.op != HE_MATMUL || !elide_transpose[eff_a[b[8]]] ||
                        eff_a[eff_a[b[8]]] != q_slot || eff_b[b[8]] != b[6] ||
                        sp_b8.rows != Dh || sp_b8.inner != Tq || sp_b8.cols != Tk ||
                        sp_b8.count != batches * Dh * Tk ||
                        (batches != 1 && batch_layout(sp_b8) != BatchLayout::Paired)) {
                        continue;
                    }
                    // b9: dK = transpose(d_kt)
                    uint64_t tb9 = 0, tr9 = 0, tc9 = 0;
                    if (!match_transpose_spec(slots[b[9]].spec, tb9, tr9, tc9) ||
                        slots[b[9]].dtype != bwd_dt ||
                        eff_a[b[9]] != b[8] || tb9 != batches || tr9 != Tk || tc9 != Dh) {
                        continue;
                    }

                    // Ensure exp_slot is used ONLY by hd_slot, pt/b1, b2, b4 (use_count == 5)
                    // and all backward intermediates are dead after b9.
                    if (slots[b[6]].dtype != bwd_dt || !step_holds(b[0], b[9], bwd_dt)) continue;
                    if (use_count[exp_slot] != 5 || !dead_after(exp_slot, b[9])) continue;
                    if (!dead_after(b[0], b[9]) || !dead_after(b[2], b[9]) ||
                        !dead_after(b[3], b[9]) || !dead_after(b[4], b[9]) ||
                        !dead_after(b[5], b[9]) || !dead_after(b[6], b[9]) ||
                        !dead_after(b[8], b[9])) {
                        continue;
                    }

                    FlashAttnMatch fm;
                    fm.end_slot = hd_slot;
                    fm.q_in = q_slot; fm.k_in = k_slot; fm.v_in = v_slot;
                    fm.scale_slot = scale_slot; fm.mask_slot = mask_slot; fm.out_slot = hd_slot;
                    fm.lse_slot = ls_slot;
                    fm.B = 1; fm.Hq = static_cast<uint32_t>(batches); fm.Hkv = fm.Hq;
                    fm.Tq = static_cast<uint32_t>(Tq); fm.Tk = static_cast<uint32_t>(Tk);
                    fm.Dh = static_cast<uint32_t>(Dh);
                    fm.mask_rows = static_cast<uint32_t>(mask_rows);
                    fm.has_mask = has_mask;
                    fm.interleaved = false;
                    fm.save_lse = true;
                    fm.all_writes = {i, n_sc};
                    fm.elided = {i, n_sc};
                    if (has_mask) { fm.all_writes.push_back(masked_slot); fm.elided.push_back(masked_slot); }
                    fm.all_writes.push_back(ls_slot); fm.elided.push_back(ls_slot);
                    fm.all_writes.push_back(exp_slot); fm.elided.push_back(exp_slot);
                    fm.all_writes.push_back(hd_slot);

                    FlashAttnBwdMatch bm;
                    bm.end_slot = b[9];
                    bm.q_in = q_slot; bm.k_in = k_slot; bm.v_in = v_slot;
                    bm.o_slot = hd_slot; bm.do_slot = do_slot;
                    bm.scale_slot = scale_slot; bm.mask_slot = mask_slot;
                    bm.lse_slot = ls_slot; bm.d_scratch_slot = i;
                    bm.dq_slot = b[7]; bm.dk_slot = b[9]; bm.dv_slot = b[1];
                    bm.B = 1; bm.Hq = static_cast<uint32_t>(batches); bm.Hkv = bm.Hq;
                    bm.Tq = static_cast<uint32_t>(Tq); bm.Tk = static_cast<uint32_t>(Tk);
                    bm.Dh = static_cast<uint32_t>(Dh);
                    bm.mask_rows = static_cast<uint32_t>(mask_rows);
                    bm.has_mask = has_mask;
                    bm.all_writes = {b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]};
                    bm.elided = {b[0], b[2], b[3], b[4], b[5], b[6], b[8]};

                    flash_match_idx[i] = static_cast<int>(flash_matches.size());
                    flash_matches.push_back(std::move(fm));
                    flash_bwd_match_idx[b[0]] = static_cast<int>(flash_bwd_matches.size());
                    flash_bwd_matches.push_back(std::move(bm));
                    i = hd_slot;
                    break;
                }
            }
        }
    }

    uint64_t next_any_op(uint64_t pos) const {
        while (pos < count && (slots[pos].spec.op == HE_LEAF || elide_transpose[pos] || elide_op[pos]))
            ++pos;
        return pos;
    }

    // The next op of a fused step. The head of a matched GLU or attention step is never part of
    // another step, because it reads elided slots.
    uint64_t next_op(uint64_t pos) const {
        pos = next_any_op(pos);
        return pos < count && (glu_match_idx[pos] >= 0 || flash_match_idx[pos] >= 0 ||
                               flash_bwd_match_idx[pos] >= 0) ? count : pos;
    }

    // Whether the ops of a fused step from `first` to `last` are all F32 or `dtype`. The kernels keep
    // the values they skip in F32, so they would lose the rounding of any other type.
    bool step_holds(uint64_t first, uint64_t last, uint32_t dtype) const {
        for (uint64_t s = first; s <= last && s < count; s = next_op(s + 1)) {
            if (slots[s].dtype != HE_DTYPE_F32 && slots[s].dtype != dtype) return false;
        }
        return true;
    }

    // Whether a fused step that starts at `start` can read the slot: it exists before the step runs.
    bool is_external(uint64_t slot_id, uint64_t start) const {
        return slot_id < start || slots[slot_id].spec.op == HE_LEAF;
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

    // Whether the tasks from `first` on, of a fused step that starts at `start`, read only slots
    // that hold a value by then. An attention-backward step also reads the row sums that the forward
    // step left in an elided slot.
    bool reads_ready(size_t first, uint64_t start) const {
        const bool may_read_elided = flash_bwd_match_idx[start] >= 0;
        for (size_t t = first; t < tasks.size(); ++t) {
            for (uint64_t r : tasks[t].reads) {
                bool ready = r < start;
                for (size_t p = first; p < t && !ready; ++p) {
                    for (uint64_t w : tasks[p].writes) ready = ready || w == r;
                }
                if (!ready || (elided_slots[r] && !may_read_elided)) return false;
            }
        }
        return true;
    }

    static bool ranges_overlap(const Slot &a, const Slot &b) {
        const auto a_lo = reinterpret_cast<uintptr_t>(a.raw());
        const auto b_lo = reinterpret_cast<uintptr_t>(b.raw());
        const uint64_t a_sz = a.byte_size ? a.byte_size : a.spec.count * sizeof(float);
        const uint64_t b_sz = b.byte_size ? b.byte_size : b.spec.count * sizeof(float);
        if (a_sz == 0 || b_sz == 0) return false;
        return a_lo < b_lo + b_sz && b_lo < a_lo + a_sz;
    }

    // In pooled schedules, verify no actually-written output buffer overlaps any read input
    // or another live written output buffer inside a fused task.
    bool pool_task_safe(const FusedTask &task) const {
        if (!pool_active) return true;
        for (size_t wi = 0; wi < task.writes.size(); ++wi) {
            const uint64_t w = task.writes[wi];
            if (elided_slots[w]) continue;
            for (uint64_t r : task.reads) {
                if (ranges_overlap(slots[w], slots[r])) return false;
            }
            for (size_t wj = wi + 1; wj < task.writes.size(); ++wj) {
                const uint64_t w2 = task.writes[wj];
                if (elided_slots[w2]) continue;
                if (ranges_overlap(slots[w], slots[w2])) return false;
            }
        }
        return true;
    }

    void emit(FusedTask &&task) {
        if (pool_active) task.stream0_only = true;
        tasks.push_back(std::move(task));
    }
};

inline uint64_t collect_leading_reduce_chain(const ScheduleState &st, uint64_t first,
                                             uint64_t op, bool require_dead,
                                             std::vector<uint64_t> &chain,
                                             uint64_t &total_rows) {
    chain.clear();
    chain.push_back(first);
    total_rows = st.slots[first].spec.cols;
    uint64_t last = first;
    while (true) {
        const uint64_t nxt = st.next_op(last + 1);
        if (nxt >= st.count) break;
        const auto &sn = st.slots[nxt].spec;
        if (sn.op != op || st.eff_a[nxt] != last || sn.count != sn.inner) break;
        if (require_dead && !st.dead_after(last, nxt)) break;
        total_rows *= sn.cols;
        last = nxt;
        chain.push_back(nxt);
    }
    return last;
}

} // namespace heme
