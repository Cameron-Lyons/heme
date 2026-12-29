// Vulkan 1.1+ compute native ABI v4 backend for Heme.
// Full ABI v4 parity (all scalar & block-quantized dtypes, HE_CAST, HE_QMATMUL,
// HE_CONV3D, HE_GROUPED_GEMM, HE_PAGED_ATTN, HE_CUSTOM, local & multi-rank collectives),
// 64-bit lo/hi addressing, register-blocked 64x64 GEMM, kernel fusion (FlashAttention fwd,
// Implicit GEMM Conv2d, LayerNorm/RMSNorm/Softmax fwd, Adam/AdamW/AMSGrad/Lion/RMSprop/Adagrad/SGD),
// dead-slot elision, and reusable VkCommandBuffer replay caching.
#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#else
#include "vk_abi.h"
#endif

#include "../common/engine.hpp"
#include "vulkan_shaders.inc"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#define HEME_VK_HAS_MMAP 1
#else
#define HEME_VK_HAS_MMAP 0
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace heme {
namespace {

constexpr uint32_t kVkWgSize = 256u;
constexpr uint32_t kVkDescPoolSets = 2048u;
constexpr uint32_t kVkFusedBindings = 14u; // bindings 0..12 data + 13 SpecBuf
constexpr uint32_t kVkStdBindings = 5u;    // bindings 0..3 data + 4 SpecBuf
constexpr size_t kVkMaxCmdCacheEntries = 16u;
constexpr uint64_t kVkChunkElems = 1ULL << 28; // 256M elems per chunk (1 GiB F32)

// Fused shader sub-opcodes mirroring common.glsl.
constexpr uint32_t kFusedLayerNormFwd = 1u;
constexpr uint32_t kFusedRmsNormFwd = 2u;
constexpr uint32_t kFusedSoftmax = 3u;
constexpr uint32_t kFusedConv2dImplicit = 4u;

constexpr uint32_t kOptAdamPowers = 1u;
constexpr uint32_t kOptAdam = 2u;
constexpr uint32_t kOptAmsgrad = 3u;
constexpr uint32_t kOptLion = 4u;
constexpr uint32_t kOptRmsprop = 5u;
constexpr uint32_t kOptAdagrad = 6u;
constexpr uint32_t kOptSgd = 7u;

// Matches GLSL `uvec2` (std430 alignment 8, size 8).
struct alignas(8) VkU64 {
    uint32_t lo;
    uint32_t hi;
};

inline VkU64 vk_u64(uint64_t v) {
    return VkU64{static_cast<uint32_t>(v & 0xffffffffULL), static_cast<uint32_t>(v >> 32)};
}

// Matches VkOpSpec in backends/vulkan/shaders/common.glsl (std430, 496 bytes).
struct VkOpSpec {
    uint32_t op;
    uint32_t rank;
    uint32_t math_mode;
    uint32_t aux;
    uint32_t a_dtype;
    uint32_t b_dtype;
    uint32_t c_dtype;
    uint32_t out_dtype;
    VkU64 count;
    VkU64 rows;
    VkU64 cols;
    VkU64 inner;
    VkU64 flags;
    VkU64 a_off;
    VkU64 b_off;
    VkU64 c_off;
    VkU64 out_off;
    VkU64 base_idx;
    VkU64 dims[HEME_RANK];
    VkU64 left[HEME_RANK];
    VkU64 right[HEME_RANK];
};

static_assert(sizeof(VkOpSpec) == 32u + (10u + 3u * HEME_RANK) * 8u,
              "VkOpSpec layout must match common.glsl");

struct VkBufferEntry {
    const uint8_t *base = nullptr;
    size_t bytes = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = nullptr;
    bool mmap_va = false;
};

struct VkBufRef {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize desc_off = 0;
    VkDeviceSize desc_range = VK_WHOLE_SIZE;
    VkDeviceSize buf_bytes = 0;
    uint32_t sub_off = 0;
    uint64_t total_byte_off = 0;
};

struct VkCustomOpEntry {
    std::string name;
    HemeCustomOpFn fn = nullptr;
    void *user_data = nullptr;
};

struct VkForwardMask {
    uint64_t count = 0;
    uint8_t phase = 0;
    std::vector<uint8_t> elided;
};

// --- Pattern predicates for Vulkan schedule fusion ---

inline bool vk_is_right_scalar(const HemeSpec &s, uint64_t op, uint64_t n) {
    if (s.op != op || s.count != n) return false;
    if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0) return true;
    return n == 1 && s.rank == 0;
}

inline bool vk_is_flat(const HemeSpec &s, uint64_t op, uint64_t n) {
    return s.op == op && s.count == n && s.rank == 0;
}

inline bool vk_is_row_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    if (s.op != op || s.count != rows * cols) return false;
    if (rows == 1) return s.rank == 0;
    if (cols == 1) return vk_is_right_scalar(s, op, rows);
    return s.rank == 2 && s.dims[0] == rows && s.dims[1] == cols &&
           s.left[0] == cols && s.left[1] == 1 && s.right[0] == 0 && s.right[1] == 1;
}

inline bool vk_is_col_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    if (s.op != op || s.count != rows * cols) return false;
    if (rows == 1) return vk_is_right_scalar(s, op, cols);
    if (cols == 1) return s.rank == 0;
    return s.rank == 2 && s.dims[0] == rows && s.dims[1] == cols &&
           s.left[0] == cols && s.left[1] == 1 && s.right[0] == 1 && s.right[1] == 0;
}

inline bool vk_match_transpose(const HemeSpec &s, uint64_t &batches,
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

inline bool vk_match_permute_0213(const HemeSpec &s, uint64_t &d0, uint64_t &d1,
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

inline bool vk_match_gqa_repeat(const HemeSpec &s, uint64_t batches_q, uint64_t tk_dh,
                                uint64_t &kv_batches, uint64_t &group) {
    if (s.op != HE_GATHER || s.count != batches_q * tk_dh) return false;
    if (s.rank == 3 && s.dims[2] == tk_dh &&
        s.left[0] == tk_dh && s.left[1] == 0 && s.left[2] == 1 &&
        s.dims[1] > 1 && s.dims[0] * s.dims[1] == batches_q) {
        kv_batches = s.dims[0];
        group = s.dims[1];
        return true;
    }
    if (s.rank == 2 && s.dims[1] == tk_dh &&
        s.left[0] == 0 && s.left[1] == 1 &&
        s.dims[0] == batches_q && batches_q > 1) {
        kv_batches = 1;
        group = batches_q;
        return true;
    }
    return false;
}

inline bool vk_is_paired_batch(const HemeSpec &s) {
    uint64_t stride = 1;
    for (uint64_t i = s.rank; i-- > 0;) {
        if (s.dims[i] == 1) continue;
        if (s.left[i] != stride || s.right[i] != stride) return false;
        stride *= s.dims[i];
    }
    return true;
}

struct VkFlashAttnMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, scale_slot = 0, mask_slot = 0, out_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    bool interleaved = false;
    std::vector<uint64_t> elided;
};

struct VkScheduleState {
    const Slot *slots;
    uint64_t count;
    bool training;
    bool elide_dead;
    uint64_t objective;

    std::vector<uint64_t> last_user;
    std::vector<uint32_t> use_count;
    std::vector<uint8_t> is_update_src;
    std::vector<uint8_t> checked;
    std::vector<uint8_t> elide_op;
    std::vector<uint8_t> elided_slots;
    std::vector<int> flash_match_idx;
    std::vector<VkFlashAttnMatch> flash_matches;

    VkScheduleState(const Slot *slots_, uint64_t count_, bool training_, bool elide_dead_,
                    const Update *updates, size_t changes, uint64_t objective_,
                    bool allow_flash)
        : slots(slots_), count(count_), training(training_), elide_dead(elide_dead_),
          objective(objective_), last_user(count_, 0), use_count(count_, 0),
          is_update_src(count_, 0), checked(count_, 0), elide_op(count_, 0),
          elided_slots(count_, 0), flash_match_idx(count_, -1) {
        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                if (updates[u].source < count) is_update_src[updates[u].source] = 1;
            }
        }
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF) continue;
            auto mark = [&](uint64_t src) {
                if (src < count) {
                    if (j > last_user[src]) last_user[src] = j;
                    ++use_count[src];
                }
            };
            if (has_a_operand(sp)) mark(sp.a);
            if (has_b_operand(sp)) mark(sp.b);
            if (has_c_operand(sp)) mark(sp.c);
        }

        if (!allow_flash || !elide_dead || training) return;

        auto can_elide = [&](uint64_t j) -> bool {
            return use_count[j] > 0 && j + 1 < count;
        };

        // Pre-pass: match forward FlashAttention blocks with K^T, GQA repeat, and head-permute elision.
        for (uint64_t i = 0; i < count; ++i) {
            if (elide_op[i]) continue;
            const auto &s_sc = slots[i].spec;
            if (s_sc.op != HE_MATMUL) continue;
            const uint64_t Dh = s_sc.inner;
            if (Dh == 0 || Dh > 256) continue;
            const uint64_t Tq = s_sc.rows, Tk = s_sc.cols;
            if (Tk < 32) continue;
            const uint64_t batches = s_sc.count / (Tq * Tk);
            if (batches == 0 || (batches > 1 && !vk_is_paired_batch(s_sc))) continue;

            const uint64_t q_slot = s_sc.a;
            const uint64_t kt_slot = s_sc.b;
            if (elide_op[kt_slot] || use_count[kt_slot] != 1 || !can_elide(kt_slot)) continue;
            uint64_t tb = 0, tr = 0, tc = 0;
            if (!vk_match_transpose(slots[kt_slot].spec, tb, tr, tc) ||
                slots[kt_slot].spec.count != tb * tr * tc ||
                tr != Dh || tc != Tk ||
                !((tb == 1 && batches == 1) || tb == batches)) {
                continue;
            }
            const uint64_t k_slot = slots[kt_slot].spec.a;
            if (slots[kt_slot].dtype != slots[k_slot].dtype) continue;

            const uint64_t n_sc = next_op(i + 1);
            if (n_sc >= count) continue;
            const auto &sp_sc = slots[n_sc].spec;
            if (!vk_is_right_scalar(sp_sc, HE_MUL, s_sc.count) || sp_sc.a != i) continue;
            const uint64_t scale_slot = sp_sc.b;
            if (!is_external(scale_slot, i) || scale_slot == kt_slot) continue;

            uint64_t cur = next_op(n_sc + 1);
            if (cur >= count) continue;
            bool has_mask = false;
            uint64_t mask_slot = 0, masked_slot = 0, mask_rows = 1;
            uint64_t ls_slot = cur;
            if (slots[cur].spec.op == HE_ADD && slots[cur].spec.a == n_sc &&
                slots[cur].spec.count == s_sc.count) {
                const auto &sm = slots[cur].spec;
                if (sm.rank == 2 && sm.left[0] == sm.dims[1] && sm.left[1] == 1 &&
                    sm.right[0] == 0 && sm.right[1] == 1 && sm.dims[1] % Tk == 0) {
                    mask_rows = sm.dims[1] / Tk;
                } else if (vk_is_flat(sm, HE_ADD, s_sc.count)) {
                    mask_rows = batches * Tq;
                } else {
                    continue;
                }
                if (!is_external(sm.b, i) || sm.b == kt_slot) continue;
                has_mask = true;
                mask_slot = sm.b;
                masked_slot = cur;
                ls_slot = next_op(cur + 1);
            }
            if (ls_slot >= count) continue;
            const auto &sp_ls = slots[ls_slot].spec;
            if (sp_ls.op != HE_LOG_SOFTMAX || sp_ls.a != (has_mask ? masked_slot : n_sc) ||
                sp_ls.inner != 1 || sp_ls.cols != Tk || sp_ls.count != s_sc.count) {
                continue;
            }
            const uint64_t exp_slot = next_op(ls_slot + 1);
            const uint64_t hd_slot = exp_slot < count ? next_op(exp_slot + 1) : count;
            if (hd_slot >= count) continue;
            if (!vk_is_flat(slots[exp_slot].spec, HE_EXP, s_sc.count) ||
                slots[exp_slot].spec.a != ls_slot) {
                continue;
            }
            const auto &sp_hd = slots[hd_slot].spec;
            if (sp_hd.op != HE_MATMUL || sp_hd.a != exp_slot || sp_hd.rows != Tq ||
                sp_hd.inner != Tk || sp_hd.cols != Dh ||
                sp_hd.count != batches * Tq * Dh ||
                (batches > 1 && !vk_is_paired_batch(sp_hd))) {
                continue;
            }
            const uint64_t v_slot = sp_hd.b;
            if (!is_external(v_slot, i) || v_slot == kt_slot) continue;

            uint64_t kv_batches = batches, gqa_group = 1;
            bool elide_gqa = false;
            uint64_t k_src = k_slot, v_src = v_slot;
            uint64_t kb_k = 0, grp_k = 1, kb_v = 0, grp_v = 1;
            if (vk_match_gqa_repeat(slots[k_slot].spec, batches, Tk * Dh, kb_k, grp_k) &&
                vk_match_gqa_repeat(slots[v_slot].spec, batches, Tk * Dh, kb_v, grp_v) &&
                kb_k == kb_v && grp_k == grp_v &&
                use_count[k_slot] == 1 && use_count[v_slot] == 1 &&
                can_elide(k_slot) && can_elide(v_slot)) {
                elide_gqa = true;
                kv_batches = kb_k;
                gqa_group = grp_k;
                k_src = slots[k_slot].spec.a;
                v_src = slots[v_slot].spec.a;
            }

            bool interleaved = false;
            uint64_t out_slot = hd_slot, end_slot = hd_slot;
            uint64_t q_in = q_slot, k_in = k_src, v_in = v_src;
            uint32_t B_dim = 1, Hq_dim = static_cast<uint32_t>(batches);
            uint32_t Hkv_dim = static_cast<uint32_t>(kv_batches);

            const uint64_t mg_slot = next_op(hd_slot + 1);
            if (mg_slot < count) {
                uint64_t q0, q1, q2, q3, k0, k1, k2, k3, v0, v1, v2, v3, m0, m1, m2, m3;
                if (vk_match_permute_0213(slots[q_slot].spec, q0, q1, q2, q3) &&
                    vk_match_permute_0213(slots[k_src].spec, k0, k1, k2, k3) &&
                    vk_match_permute_0213(slots[v_src].spec, v0, v1, v2, v3) &&
                    vk_match_permute_0213(slots[mg_slot].spec, m0, m1, m2, m3) &&
                    slots[mg_slot].spec.a == hd_slot &&
                    q0 * q1 == batches && q2 == Tq && q3 == Dh &&
                    k0 == q0 && k1 * gqa_group == q1 && k2 == Tk && k3 == Dh &&
                    v0 == q0 && v1 == k1 && v2 == Tk && v3 == Dh &&
                    m0 == q0 && m1 == Tq && m2 == q1 && m3 == Dh &&
                    use_count[q_slot] == 1 && use_count[k_src] == 1 && use_count[v_src] == 1 &&
                    can_elide(q_slot) && can_elide(k_src) && can_elide(v_src) &&
                    dead_after(hd_slot, mg_slot)) {
                    interleaved = true;
                    B_dim = static_cast<uint32_t>(q0);
                    Hq_dim = static_cast<uint32_t>(q1);
                    Hkv_dim = static_cast<uint32_t>(k1);
                    q_in = slots[q_slot].spec.a;
                    k_in = slots[k_src].spec.a;
                    v_in = slots[v_src].spec.a;
                    out_slot = mg_slot;
                    end_slot = mg_slot;
                }
            }

            if (!dead_after(i, end_slot) || !dead_after(n_sc, end_slot) ||
                (has_mask && !dead_after(masked_slot, end_slot)) ||
                !dead_after(ls_slot, end_slot) || !dead_after(exp_slot, end_slot)) {
                continue;
            }

            const uint32_t dt = slots[q_in].dtype;
            const bool dt_ok =
                (dt == HE_DTYPE_F32 || dt == HE_DTYPE_F16 || dt == HE_DTYPE_BF16) &&
                slots[q_slot].dtype == dt && slots[k_slot].dtype == dt &&
                slots[v_slot].dtype == dt && slots[k_src].dtype == dt &&
                slots[v_src].dtype == dt && slots[hd_slot].dtype == dt &&
                slots[k_in].dtype == dt && slots[v_in].dtype == dt &&
                slots[out_slot].dtype == dt &&
                slots[scale_slot].dtype == HE_DTYPE_F32 &&
                (!has_mask || slots[mask_slot].dtype == HE_DTYPE_F32 ||
                 slots[mask_slot].dtype == HE_DTYPE_F16 || slots[mask_slot].dtype == HE_DTYPE_BF16);
            if (!dt_ok) continue;

            VkFlashAttnMatch fm{};
            fm.end_slot = end_slot;
            fm.q_in = q_in;
            fm.k_in = k_in;
            fm.v_in = v_in;
            fm.scale_slot = scale_slot;
            fm.mask_slot = mask_slot;
            fm.out_slot = out_slot;
            fm.B = B_dim;
            fm.Hq = Hq_dim;
            fm.Hkv = Hkv_dim;
            fm.Tq = static_cast<uint32_t>(Tq);
            fm.Tk = static_cast<uint32_t>(Tk);
            fm.Dh = static_cast<uint32_t>(Dh);
            fm.mask_rows = static_cast<uint32_t>(mask_rows);
            fm.has_mask = has_mask;
            fm.interleaved = interleaved;
            fm.elided = {i, n_sc, ls_slot, exp_slot};
            if (has_mask) fm.elided.push_back(masked_slot);
            elide_op[kt_slot] = 1;
            elided_slots[kt_slot] = 1;
            if (elide_gqa) {
                elide_op[k_slot] = 1;
                elided_slots[k_slot] = 1;
                elide_op[v_slot] = 1;
                elided_slots[v_slot] = 1;
            }
            if (interleaved) {
                fm.elided.push_back(hd_slot);
                elide_op[q_slot] = 1;
                elided_slots[q_slot] = 1;
                elide_op[k_src] = 1;
                elided_slots[k_src] = 1;
                elide_op[v_src] = 1;
                elided_slots[v_src] = 1;
            }
            flash_match_idx[i] = static_cast<int>(flash_matches.size());
            flash_matches.push_back(std::move(fm));
            i = end_slot;
        }
    }

    uint64_t next_op(uint64_t pos) const {
        while (pos < count && (slots[pos].spec.op == HE_LEAF || elide_op[pos])) ++pos;
        return pos;
    }

    bool is_external(uint64_t slot_id, uint64_t start) const {
        return slot_id < start || (slot_id < count && slots[slot_id].spec.op == HE_LEAF);
    }

    bool dead_after(uint64_t slot_id, uint64_t end_slot) const {
        if (!elide_dead || slot_id >= count) return false;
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
        if (!training || slot_id >= count || !is_update_src[slot_id]) return false;
        checked[slot_id] = 1;
        return true;
    }
};

// --- Host-staged collective math & multi-rank rendezvous (matching reference.cpp) ---

inline double vk_read_elem_f64(const void *buf, uint32_t dtype, uint64_t idx) {
    return static_cast<double>(load_scalar_as_f32(buf, dtype, idx));
}

inline void vk_write_elem_f64(void *buf, uint32_t dtype, uint64_t idx, double v) {
    if (dtype == HE_DTYPE_I64) {
        static_cast<int64_t *>(buf)[idx] = static_cast<int64_t>(std::llround(v));
    } else if (dtype == HE_DTYPE_I32) {
        static_cast<int32_t *>(buf)[idx] = static_cast<int32_t>(std::llround(v));
    } else {
        store_f32_as_scalar(buf, dtype, idx, static_cast<float>(v));
    }
}

inline int vk_reduce_host_in_place(void *const *bufs, size_t world_size, uint64_t count,
                                   uint32_t dtype, uint32_t reduce_op) {
    if (!is_scalar_dtype(dtype)) return HE_INVALID;
    const double inv_world = 1.0 / static_cast<double>(world_size);
    for (uint64_t k = 0; k < count; ++k) {
        double acc = vk_read_elem_f64(bufs[0], dtype, k);
        for (size_t r = 1; r < world_size; ++r) {
            const double v = vk_read_elem_f64(bufs[r], dtype, k);
            if (reduce_op == HE_REDUCE_OP_SUM || reduce_op == HE_REDUCE_OP_MEAN) {
                acc += v;
            } else if (reduce_op == HE_REDUCE_OP_MAX) {
                if (std::isnan(acc) || std::isnan(v)) acc = std::numeric_limits<double>::quiet_NaN();
                else if (v > acc) acc = v;
            } else {
                if (std::isnan(acc) || std::isnan(v)) acc = std::numeric_limits<double>::quiet_NaN();
                else if (v < acc) acc = v;
            }
        }
        if (reduce_op == HE_REDUCE_OP_MEAN) acc *= inv_world;
        for (size_t r = 0; r < world_size; ++r) {
            vk_write_elem_f64(bufs[r], dtype, k, acc);
        }
    }
    return HE_OK;
}

inline int vk_broadcast_host(void *const *bufs, size_t world_size, uint64_t count,
                             uint32_t dtype, int32_t root) {
    if (root < 0 || static_cast<size_t>(root) >= world_size) return HE_INVALID;
    uint64_t bytes = 0;
    if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
    const void *src = bufs[static_cast<size_t>(root)];
    for (size_t r = 0; r < world_size; ++r) {
        if (static_cast<int32_t>(r) != root && bytes > 0) {
            std::memcpy(bufs[r], src, static_cast<size_t>(bytes));
        }
    }
    return HE_OK;
}

inline int vk_allgather_host(void *const *send_bufs, void *const *recv_bufs, size_t world_size,
                             uint64_t send_count, uint32_t dtype) {
    uint64_t chunk_bytes = 0;
    if (!dtype_byte_size(dtype, send_count, chunk_bytes)) return HE_INVALID;
    std::vector<uint8_t> gathered(static_cast<size_t>(chunk_bytes * world_size));
    for (size_t r = 0; r < world_size; ++r) {
        if (chunk_bytes > 0) {
            std::memcpy(gathered.data() + r * static_cast<size_t>(chunk_bytes),
                        send_bufs[r], static_cast<size_t>(chunk_bytes));
        }
    }
    for (size_t r = 0; r < world_size; ++r) {
        if (!gathered.empty()) {
            std::memcpy(recv_bufs[r], gathered.data(), gathered.size());
        }
    }
    return HE_OK;
}

inline int vk_reduce_scatter_host(void *const *send_bufs, void *const *recv_bufs, size_t world_size,
                                  uint64_t recv_count, uint32_t dtype, uint32_t reduce_op) {
    if (!is_scalar_dtype(dtype)) return HE_INVALID;
    const uint64_t total_count = recv_count * static_cast<uint64_t>(world_size);
    const double inv_world = 1.0 / static_cast<double>(world_size);
    std::vector<double> reduced(static_cast<size_t>(total_count));
    for (uint64_t k = 0; k < total_count; ++k) {
        double acc = vk_read_elem_f64(send_bufs[0], dtype, k);
        for (size_t r = 1; r < world_size; ++r) {
            const double v = vk_read_elem_f64(send_bufs[r], dtype, k);
            if (reduce_op == HE_REDUCE_OP_SUM || reduce_op == HE_REDUCE_OP_MEAN) {
                acc += v;
            } else if (reduce_op == HE_REDUCE_OP_MAX) {
                if (std::isnan(acc) || std::isnan(v)) acc = std::numeric_limits<double>::quiet_NaN();
                else if (v > acc) acc = v;
            } else {
                if (std::isnan(acc) || std::isnan(v)) acc = std::numeric_limits<double>::quiet_NaN();
                else if (v < acc) acc = v;
            }
        }
        if (reduce_op == HE_REDUCE_OP_MEAN) acc *= inv_world;
        reduced[static_cast<size_t>(k)] = acc;
    }
    for (size_t r = 0; r < world_size; ++r) {
        const uint64_t base = static_cast<uint64_t>(r) * recv_count;
        for (uint64_t j = 0; j < recv_count; ++j) {
            vk_write_elem_f64(recv_bufs[r], dtype, j, reduced[static_cast<size_t>(base + j)]);
        }
    }
    return HE_OK;
}

inline int vk_alltoall_host(void *const *send_bufs, void *const *recv_bufs, size_t world_size,
                            uint64_t total_count, uint32_t dtype) {
    if ((total_count % world_size) != 0) return HE_INVALID;
    const uint64_t chunk_elems = total_count / static_cast<uint64_t>(world_size);
    uint64_t chunk_bytes = 0;
    if (!dtype_byte_size(dtype, chunk_elems, chunk_bytes)) return HE_INVALID;
    const size_t cb = static_cast<size_t>(chunk_bytes);
    std::vector<std::vector<uint8_t>> staged(world_size, std::vector<uint8_t>(cb * world_size));
    for (size_t src = 0; src < world_size; ++src) {
        const auto *sptr = static_cast<const uint8_t *>(send_bufs[src]);
        for (size_t dst = 0; dst < world_size; ++dst) {
            if (cb > 0) std::memcpy(staged[dst].data() + src * cb, sptr + dst * cb, cb);
        }
    }
    for (size_t r = 0; r < world_size; ++r) {
        if (!staged[r].empty()) std::memcpy(recv_bufs[r], staged[r].data(), staged[r].size());
    }
    return HE_OK;
}

struct VkCommGroup {
    std::string key;
    int32_t world_size = 0;

    std::mutex reg_mu;
    std::vector<uint8_t> rank_taken;
    int32_t live_ranks = 0;

    std::mutex coll_mu;
    std::condition_variable coll_cv;
    uint64_t generation = 0;
    int32_t arrived = 0;
    int last_rc = HE_OK;
    std::vector<std::vector<void *>> rank_send_bufs;
    std::vector<void *> rank_recv_bufs;

    std::mutex p2p_mu;
    std::condition_variable p2p_cv;
    std::vector<std::deque<std::vector<uint8_t>>> mailboxes;

    VkCommGroup(std::string k, int32_t ws)
        : key(std::move(k)), world_size(ws),
          rank_taken(static_cast<size_t>(ws), 0),
          rank_send_bufs(static_cast<size_t>(ws)),
          rank_recv_bufs(static_cast<size_t>(ws), nullptr),
          mailboxes(static_cast<size_t>(ws) * static_cast<size_t>(ws)) {}

    template <class LeaderFn>
    int rendezvous(int32_t rank, std::vector<void *> sends, void *recv, LeaderFn &&leader_fn) {
        std::unique_lock<std::mutex> lock(coll_mu);
        const uint64_t my_gen = generation;
        rank_send_bufs[static_cast<size_t>(rank)] = std::move(sends);
        rank_recv_bufs[static_cast<size_t>(rank)] = recv;
        ++arrived;
        if (arrived == world_size) {
            last_rc = leader_fn(rank_send_bufs, rank_recv_bufs);
            arrived = 0;
            ++generation;
            coll_cv.notify_all();
            return last_rc;
        }
        coll_cv.wait(lock, [&] { return generation != my_gen; });
        return last_rc;
    }
};

struct VkCommRegistry {
    std::mutex mu;
    std::map<std::string, std::shared_ptr<VkCommGroup>> groups;
    std::atomic<uint64_t> next_id{1};

    int create_unique_id(uint8_t *out, size_t *len_inout) {
        constexpr size_t kIdLen = 16;
        if (*len_inout < kIdLen) return HE_INVALID;
        const uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
        const uint64_t tag = 0x48454D45564B3034ULL; // "HEMEVK04"
        std::memcpy(out, &tag, 8);
        std::memcpy(out + 8, &id, 8);
        *len_inout = kIdLen;
        return HE_OK;
    }

    int join(int32_t world_size, int32_t rank, const uint8_t *uid, size_t id_len,
             std::shared_ptr<VkCommGroup> &out) {
        const std::string key(reinterpret_cast<const char *>(uid), id_len);
        std::shared_ptr<VkCommGroup> grp;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto it = groups.find(key);
            if (it == groups.end()) {
                grp = std::make_shared<VkCommGroup>(key, world_size);
                groups.emplace(key, grp);
            } else {
                grp = it->second;
                if (grp->world_size != world_size) return HE_INVALID;
            }
        }
        std::lock_guard<std::mutex> glock(grp->reg_mu);
        if (grp->rank_taken[static_cast<size_t>(rank)]) return HE_INVALID;
        grp->rank_taken[static_cast<size_t>(rank)] = 1;
        ++grp->live_ranks;
        out = grp;
        return HE_OK;
    }

    void leave(const std::shared_ptr<VkCommGroup> &grp, int32_t rank) {
        bool erase = false;
        {
            std::lock_guard<std::mutex> glock(grp->reg_mu);
            grp->rank_taken[static_cast<size_t>(rank)] = 0;
            --grp->live_ranks;
            erase = (grp->live_ranks <= 0);
        }
        if (erase) {
            std::lock_guard<std::mutex> lock(mu);
            auto it = groups.find(grp->key);
            if (it != groups.end() && it->second == grp) {
                std::lock_guard<std::mutex> glock(grp->reg_mu);
                if (grp->live_ranks <= 0) groups.erase(it);
            }
        }
    }
};

VkCommRegistry &vk_comm_registry() {
    static VkCommRegistry reg;
    return reg;
}

struct VkComm {
    std::shared_ptr<VkCommGroup> group;
    int32_t world_size = 0;
    int32_t rank = 0;
};

// --- Vulkan instance & device enumeration ---

inline bool find_compute_queue_family(VkPhysicalDevice pd, uint32_t &out_family,
                                      uint32_t &out_ts_bits) {
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, nullptr);
    if (qcount == 0) return false;
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, qprops.data());

    uint32_t fallback = UINT32_MAX;
    uint32_t fallback_ts = 0;
    for (uint32_t i = 0; i < qcount; ++i) {
        if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 && qprops[i].queueCount > 0) {
            if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                out_family = i;
                out_ts_bits = qprops[i].timestampValidBits;
                return true;
            }
            if (fallback == UINT32_MAX) {
                fallback = i;
                fallback_ts = qprops[i].timestampValidBits;
            }
        }
    }
    if (fallback != UINT32_MAX) {
        out_family = fallback;
        out_ts_bits = fallback_ts;
        return true;
    }
    return false;
}

inline VkResult create_vk_instance(VkInstance &out_inst) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "Heme";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "HemeVulkan";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    return vkCreateInstance(&ci, nullptr, &out_inst);
}

inline bool enumerate_compute_devices(VkInstance inst, std::vector<VkPhysicalDevice> &out) {
    out.clear();
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(inst, &count, nullptr) != VK_SUCCESS || count == 0) {
        return true;
    }
    std::vector<VkPhysicalDevice> all(count);
    VkResult r = vkEnumeratePhysicalDevices(inst, &count, all.data());
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return false;
    all.resize(count);
    for (VkPhysicalDevice pd : all) {
        uint32_t qf = 0, ts = 0;
        if (find_compute_queue_family(pd, qf, ts)) {
            out.push_back(pd);
        }
    }
    return true;
}

inline uint64_t device_local_memory_bytes(const VkPhysicalDeviceMemoryProperties &mp) {
    uint64_t local = 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        total += static_cast<uint64_t>(mp.memoryHeaps[i].size);
        if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            local += static_cast<uint64_t>(mp.memoryHeaps[i].size);
        }
    }
    return local > 0 ? local : total;
}

// Recording context targeting either the transient command buffer or a cached VkCmdCacheEntry.
struct VkRecordCtx {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> *desc_pools = nullptr;
    size_t cur_pool_idx = 0;
    uint32_t cur_pool_used = 0;
    VkBuffer params_buf = VK_NULL_HANDLE;
    VkOpSpec *params_mapped = nullptr;
    size_t params_cap = 0;
    uint32_t params_used = 0;
    VkBuffer opt_scalars_buf = VK_NULL_HANDLE;
    size_t opt_scalars_cap = 0;
    uint32_t opt_scalars_used = 0;
    bool is_cached = false;
};

struct VkCmdCacheEntry {
    ReplayKey key{};
    uint8_t state = 0; // 0=Empty, 1=Recorded, 2=Disabled
    uint64_t last_use = 0;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> desc_pools;
    VkBuffer params_buf = VK_NULL_HANDLE;
    VkDeviceMemory params_mem = VK_NULL_HANDLE;
    VkOpSpec *params_mapped = nullptr;
    size_t params_cap = 0;
    VkBuffer opt_scalars_buf = VK_NULL_HANDLE;
    VkDeviceMemory opt_scalars_mem = VK_NULL_HANDLE;
    size_t opt_scalars_cap = 0;
    std::vector<uint8_t> elided_mask;
};

struct Vulkan {
    int32_t device_ordinal = 0;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    uint32_t timestamp_valid_bits = 0;
    float timestamp_period = 0.0f;
    uint32_t max_wg_x = 65535u;
    uint32_t max_wg_y = 65535u;
    uint32_t max_wg_z = 65535u;
    VkDeviceSize min_ssbo_align = 4u;
    VkDeviceSize max_ssbo_range = 0x7fffffffu;
    bool supports_fused = false;
    bool supports_flash = false;
    VkPhysicalDeviceMemoryProperties mem_props{};

    // Standard 5-binding layout + pipelines.
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipe_elementwise = VK_NULL_HANDLE;
    VkPipeline pipe_structural = VK_NULL_HANDLE;
    VkPipeline pipe_reduce = VK_NULL_HANDLE;
    VkPipeline pipe_softmax = VK_NULL_HANDLE;
    VkPipeline pipe_indexing = VK_NULL_HANDLE;
    VkPipeline pipe_gemm = VK_NULL_HANDLE;
    VkPipeline pipe_validate = VK_NULL_HANDLE;
    VkPipeline pipe_v4_ops = VK_NULL_HANDLE;

    // Extended 14-binding fused layout + pipelines.
    VkDescriptorSetLayout fused_desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout fused_pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipe_fused = VK_NULL_HANDLE;
    VkPipeline pipe_attention = VK_NULL_HANDLE;
    VkPipeline pipe_optimizer = VK_NULL_HANDLE;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBuffer xfer_cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool cmd_in_flight = false;

    // Transient eager descriptor pools, params buffer, and optimizer scalar buffer.
    std::vector<VkDescriptorPool> desc_pools;
    VkBuffer params_buf = VK_NULL_HANDLE;
    VkDeviceMemory params_mem = VK_NULL_HANDLE;
    VkOpSpec *params_mapped = nullptr;
    size_t params_cap = 0;

    VkBuffer opt_scalars_buf = VK_NULL_HANDLE;
    VkDeviceMemory opt_scalars_mem = VK_NULL_HANDLE;
    size_t opt_scalars_cap = 0;

    // Reusable FP32 compute staging buffers for general ops on native F16/BF16/F8 slots.
    VkBuffer f32_tmp_buf[4]{};
    VkDeviceMemory f32_tmp_mem[4]{};
    size_t f32_tmp_cap_floats = 0;

    // Validation & host transfer staging buffers.
    VkBuffer invalid_buf = VK_NULL_HANDLE;
    VkDeviceMemory invalid_mem = VK_NULL_HANDLE;

    VkBuffer val_buf = VK_NULL_HANDLE;
    VkDeviceMemory val_mem = VK_NULL_HANDLE;
    uint32_t *val_mapped = nullptr;

    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    void *staging_mapped = nullptr;
    size_t staging_bytes = 0;

    // Reusable command-buffer replay cache keyed by ReplayKey.
    VkCmdCacheEntry cmd_cache[kVkMaxCmdCacheEntries]{};
    uint64_t cmd_cache_tick = 0;
    const ReplayKey *active_replay_key = nullptr;

    std::vector<VkBufferEntry> buffers;
    uintptr_t synthetic_va = 0x100000000ULL;
    std::vector<VkForwardMask> forward_masks;
    std::vector<VkCustomOpEntry> custom_ops;

    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    uint32_t storage_dtype = HE_DTYPE_F32;
    bool pool_active = false;

    // --- HAL device discovery ---

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        VkInstance inst = VK_NULL_HANDLE;
        if (create_vk_instance(inst) != VK_SUCCESS) {
            *out = 0;
            return HE_OK;
        }
        std::vector<VkPhysicalDevice> devs;
        const bool ok = enumerate_compute_devices(inst, devs);
        vkDestroyInstance(inst, nullptr);
        if (!ok) return HE_DEVICE;
        *out = static_cast<int32_t>(devs.size());
        return HE_OK;
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        VkInstance inst = VK_NULL_HANDLE;
        if (create_vk_instance(inst) != VK_SUCCESS) return HE_DEVICE;
        std::vector<VkPhysicalDevice> devs;
        const bool ok = enumerate_compute_devices(inst, devs);
        if (!ok || ordinal < 0 || static_cast<size_t>(ordinal) >= devs.size()) {
            vkDestroyInstance(inst, nullptr);
            return HE_DEVICE;
        }
        VkPhysicalDevice pd = devs[static_cast<size_t>(ordinal)];
        VkPhysicalDeviceProperties props{};
        VkPhysicalDeviceMemoryProperties mprops{};
        vkGetPhysicalDeviceProperties(pd, &props);
        vkGetPhysicalDeviceMemoryProperties(pd, &mprops);
        vkDestroyInstance(inst, nullptr);

        std::memset(out, 0, sizeof(*out));
        out->ordinal = ordinal;
        out->kind = HE_KIND_VULKAN;
        out->memory_bytes = device_local_memory_bytes(mprops);
        out->compute_major = VK_VERSION_MAJOR(props.apiVersion);
        out->compute_minor = VK_VERSION_MINOR(props.apiVersion);
        const char *src_name = props.deviceName[0] ? props.deviceName : "Vulkan Compute GPU";
        size_t nlen = 0;
        while (nlen + 1 < HEME_DEVICE_NAME_LEN && src_name[nlen] != '\0') ++nlen;
        std::memcpy(out->name, src_name, nlen);
        out->name[nlen] = '\0';
        return HE_OK;
    }

    // --- Memory helpers ---

    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0 &&
                (mem_props.memoryTypes[i].propertyFlags & required) == required) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    int create_raw_buffer(size_t bytes, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags fallback,
                          VkBuffer &out_buf, VkDeviceMemory &out_mem,
                          VkMemoryPropertyFlags &out_actual_flags) const {
        const size_t padded = (bytes < 16u) ? 16u : ((bytes + 3u) & ~size_t(3u));
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = static_cast<VkDeviceSize>(padded);
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &out_buf) != VK_SUCCESS) return HE_ALLOC;

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out_buf, &req);

        uint32_t mtype = find_memory_type(req.memoryTypeBits, preferred);
        if (mtype == UINT32_MAX && fallback != 0) {
            mtype = find_memory_type(req.memoryTypeBits, fallback);
        }
        if (mtype == UINT32_MAX) {
            vkDestroyBuffer(device, out_buf, nullptr);
            out_buf = VK_NULL_HANDLE;
            return HE_ALLOC;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mtype;
        if (vkAllocateMemory(device, &mai, nullptr, &out_mem) != VK_SUCCESS) {
            if (fallback != 0 && fallback != preferred) {
                const uint32_t fb_type = find_memory_type(req.memoryTypeBits, fallback);
                if (fb_type != UINT32_MAX && fb_type != mtype) {
                    mai.memoryTypeIndex = fb_type;
                    if (vkAllocateMemory(device, &mai, nullptr, &out_mem) == VK_SUCCESS) {
                        mtype = fb_type;
                        goto bind_mem;
                    }
                }
            }
            vkDestroyBuffer(device, out_buf, nullptr);
            out_buf = VK_NULL_HANDLE;
            return HE_ALLOC;
        }

    bind_mem:
        if (vkBindBufferMemory(device, out_buf, out_mem, 0) != VK_SUCCESS) {
            vkFreeMemory(device, out_mem, nullptr);
            vkDestroyBuffer(device, out_buf, nullptr);
            out_mem = VK_NULL_HANDLE;
            out_buf = VK_NULL_HANDLE;
            return HE_ALLOC;
        }
        out_actual_flags = mem_props.memoryTypes[mtype].propertyFlags;
        return HE_OK;
    }

    int alloc_params_buffer(size_t needed_specs, VkBuffer &buf, VkDeviceMemory &mem,
                            VkOpSpec *&mapped, size_t &cap) const {
        const size_t need = needed_specs < 64u ? 64u : needed_specs;
        size_t new_cap = 256u;
        while (new_cap < need) new_cap *= 2u;
        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        HE_TRY(create_raw_buffer(new_cap * sizeof(VkOpSpec),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis,
                                 host_vis, buf, mem, actual));
        void *ptr = nullptr;
        if (vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &ptr) != VK_SUCCESS) {
            vkDestroyBuffer(device, buf, nullptr);
            vkFreeMemory(device, mem, nullptr);
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            return HE_ALLOC;
        }
        mapped = static_cast<VkOpSpec *>(ptr);
        cap = new_cap;
        return HE_OK;
    }

    int alloc_opt_scalars_buffer(size_t needed_floats, VkBuffer &buf, VkDeviceMemory &mem,
                                 size_t &cap) const {
        const size_t need = needed_floats < 256u ? 256u : needed_floats;
        size_t new_cap = 256u;
        while (new_cap < need) new_cap *= 2u;
        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        HE_TRY(create_raw_buffer(new_cap * sizeof(float),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host_vis, buf, mem, actual));
        cap = new_cap;
        return HE_OK;
    }

    int ensure_staging(size_t bytes) {
        const size_t need = bytes < 256u ? 256u : bytes;
        if (staging_bytes >= need && staging_buf != VK_NULL_HANDLE) return HE_OK;
        HE_TRY(sync());
        if (staging_buf != VK_NULL_HANDLE) {
            if (staging_mapped) vkUnmapMemory(device, staging_mem);
            vkDestroyBuffer(device, staging_buf, nullptr);
            vkFreeMemory(device, staging_mem, nullptr);
            staging_buf = VK_NULL_HANDLE;
            staging_mem = VK_NULL_HANDLE;
            staging_mapped = nullptr;
            staging_bytes = 0;
        }
        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        HE_TRY(create_raw_buffer(need,
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 host_vis, host_vis, staging_buf, staging_mem, actual));
        if (vkMapMemory(device, staging_mem, 0, VK_WHOLE_SIZE, 0, &staging_mapped) != VK_SUCCESS) {
            return HE_ALLOC;
        }
        staging_bytes = need;
        return HE_OK;
    }

    int ensure_params_capacity(size_t needed_specs) {
        const size_t need = needed_specs < 64u ? 64u : needed_specs;
        if (params_cap >= need && params_buf != VK_NULL_HANDLE) return HE_OK;
        HE_TRY(sync());
        if (params_buf != VK_NULL_HANDLE) {
            if (params_mapped) vkUnmapMemory(device, params_mem);
            vkDestroyBuffer(device, params_buf, nullptr);
            vkFreeMemory(device, params_mem, nullptr);
            params_buf = VK_NULL_HANDLE;
            params_mem = VK_NULL_HANDLE;
            params_mapped = nullptr;
            params_cap = 0;
        }
        return alloc_params_buffer(need, params_buf, params_mem, params_mapped, params_cap);
    }

    int ensure_opt_scalars_capacity(size_t needed_floats) {
        if (opt_scalars_cap >= needed_floats && opt_scalars_buf != VK_NULL_HANDLE) return HE_OK;
        HE_TRY(sync());
        if (opt_scalars_buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, opt_scalars_buf, nullptr);
            vkFreeMemory(device, opt_scalars_mem, nullptr);
            opt_scalars_buf = VK_NULL_HANDLE;
            opt_scalars_mem = VK_NULL_HANDLE;
            opt_scalars_cap = 0;
        }
        return alloc_opt_scalars_buffer(needed_floats, opt_scalars_buf, opt_scalars_mem,
                                        opt_scalars_cap);
    }

    int ensure_f32_tmp(size_t needed_floats) {
        if (needed_floats == 0 || f32_tmp_cap_floats >= needed_floats) return HE_OK;
        HE_TRY(sync());
        destroy_cmd_cache();
        for (int i = 0; i < 4; ++i) {
            if (f32_tmp_buf[i] != VK_NULL_HANDLE) {
                vkDestroyBuffer(device, f32_tmp_buf[i], nullptr);
                vkFreeMemory(device, f32_tmp_mem[i], nullptr);
                f32_tmp_buf[i] = VK_NULL_HANDLE;
                f32_tmp_mem[i] = VK_NULL_HANDLE;
            }
        }
        f32_tmp_cap_floats = 0;
        const size_t bytes = needed_floats * sizeof(float);
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        for (int i = 0; i < 4; ++i) {
            VkMemoryPropertyFlags actual = 0;
            HE_TRY(create_raw_buffer(bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host_vis,
                                     f32_tmp_buf[i], f32_tmp_mem[i], actual));
        }
        f32_tmp_cap_floats = needed_floats;
        return HE_OK;
    }

    int create_compute_pipeline(VkPipelineLayout layout, const uint32_t *code, size_t code_bytes,
                                VkPipeline &out_pipe) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code_bytes;
        smci.pCode = code;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) return HE_DEVICE;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = layout;

        const VkResult r =
            vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &out_pipe);
        vkDestroyShaderModule(device, mod, nullptr);
        return r == VK_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int grow_descriptor_pool(std::vector<VkDescriptorPool> &pools, uint32_t sets_per_pool = kVkDescPoolSets) const {
        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = sets_per_pool * kVkFusedBindings;

        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = sets_per_pool;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_size;

        VkDescriptorPool pool = VK_NULL_HANDLE;
        if (vkCreateDescriptorPool(device, &dpci, nullptr, &pool) != VK_SUCCESS) return HE_ALLOC;
        pools.push_back(pool);
        return HE_OK;
    }

    void destroy_cmd_cache_entry(VkCmdCacheEntry &e) {
        if (e.cb != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(device, cmd_pool, 1, &e.cb);
            e.cb = VK_NULL_HANDLE;
        }
        for (VkDescriptorPool p : e.desc_pools) {
            if (p != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, p, nullptr);
        }
        e.desc_pools.clear();
        if (e.params_buf != VK_NULL_HANDLE) {
            if (e.params_mapped) vkUnmapMemory(device, e.params_mem);
            vkDestroyBuffer(device, e.params_buf, nullptr);
            vkFreeMemory(device, e.params_mem, nullptr);
            e.params_buf = VK_NULL_HANDLE;
            e.params_mem = VK_NULL_HANDLE;
            e.params_mapped = nullptr;
            e.params_cap = 0;
        }
        if (e.opt_scalars_buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, e.opt_scalars_buf, nullptr);
            vkFreeMemory(device, e.opt_scalars_mem, nullptr);
            e.opt_scalars_buf = VK_NULL_HANDLE;
            e.opt_scalars_mem = VK_NULL_HANDLE;
            e.opt_scalars_cap = 0;
        }
        e.elided_mask.clear();
        e.state = 0;
        e.last_use = 0;
    }

    void destroy_cmd_cache() {
        if (device == VK_NULL_HANDLE) return;
        for (size_t i = 0; i < kVkMaxCmdCacheEntries; ++i) {
            destroy_cmd_cache_entry(cmd_cache[i]);
        }
    }

    // --- Lifecycle ---

    int init(int32_t ordinal) {
        if (create_vk_instance(instance) != VK_SUCCESS) return HE_DEVICE;
        std::vector<VkPhysicalDevice> devs;
        if (!enumerate_compute_devices(instance, devs) ||
            ordinal < 0 || static_cast<size_t>(ordinal) >= devs.size()) {
            return HE_DEVICE;
        }
        device_ordinal = ordinal;
        phys = devs[static_cast<size_t>(ordinal)];
        if (!find_compute_queue_family(phys, queue_family, timestamp_valid_bits)) {
            return HE_DEVICE;
        }

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        timestamp_period = props.limits.timestampPeriod;
        max_wg_x = props.limits.maxComputeWorkGroupCount[0];
        max_wg_y = props.limits.maxComputeWorkGroupCount[1];
        max_wg_z = props.limits.maxComputeWorkGroupCount[2];
        if (max_wg_x == 0) max_wg_x = 65535u;
        if (max_wg_y == 0) max_wg_y = 65535u;
        if (max_wg_z == 0) max_wg_z = 65535u;
        min_ssbo_align = props.limits.minStorageBufferOffsetAlignment;
        if (min_ssbo_align < 4u) min_ssbo_align = 4u;
        max_ssbo_range = props.limits.maxStorageBufferRange;
        if (max_ssbo_range < (128u << 20)) max_ssbo_range = (128u << 20);
        supports_fused = (props.limits.maxPerStageDescriptorStorageBuffers >= kVkFusedBindings);
        supports_flash = supports_fused && (props.limits.maxComputeSharedMemorySize >= 28672u);

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) return HE_DEVICE;
        vkGetDeviceQueue(device, queue_family, 0, &queue);

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(uint32_t);

        // Standard 5-binding layout (0..3 data + 4 SpecBuf).
        {
            VkDescriptorSetLayoutBinding bindings[kVkStdBindings]{};
            for (uint32_t b = 0; b < kVkStdBindings; ++b) {
                bindings[b].binding = b;
                bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bindings[b].descriptorCount = 1;
                bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dslci{};
            dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dslci.bindingCount = kVkStdBindings;
            dslci.pBindings = bindings;
            if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &desc_layout) != VK_SUCCESS) {
                return HE_DEVICE;
            }
            VkPipelineLayoutCreateInfo plci{};
            plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount = 1;
            plci.pSetLayouts = &desc_layout;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges = &pcr;
            if (vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
                return HE_DEVICE;
            }
        }

        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_elementwise, kVkShader_elementwise_size, pipe_elementwise));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_structural, kVkShader_structural_size, pipe_structural));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_reduce, kVkShader_reduce_size, pipe_reduce));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_softmax, kVkShader_softmax_size, pipe_softmax));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_indexing, kVkShader_indexing_size, pipe_indexing));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_gemm, kVkShader_gemm_size, pipe_gemm));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_validate, kVkShader_validate_size, pipe_validate));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_v4_ops, kVkShader_v4_ops_size, pipe_v4_ops));

        // Extended 14-binding layout (0..12 data + 13 SpecBuf) for fused, attention, and optimizer shaders.
        if (supports_fused) {
            VkDescriptorSetLayoutBinding bindings[kVkFusedBindings]{};
            for (uint32_t b = 0; b < kVkFusedBindings; ++b) {
                bindings[b].binding = b;
                bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bindings[b].descriptorCount = 1;
                bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dslci{};
            dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dslci.bindingCount = kVkFusedBindings;
            dslci.pBindings = bindings;
            if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &fused_desc_layout) != VK_SUCCESS) {
                return HE_DEVICE;
            }
            VkPipelineLayoutCreateInfo plci{};
            plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount = 1;
            plci.pSetLayouts = &fused_desc_layout;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges = &pcr;
            if (vkCreatePipelineLayout(device, &plci, nullptr, &fused_pipe_layout) != VK_SUCCESS) {
                return HE_DEVICE;
            }
            HE_TRY(create_compute_pipeline(fused_pipe_layout, kVkShader_fused, kVkShader_fused_size, pipe_fused));
            HE_TRY(create_compute_pipeline(fused_pipe_layout, kVkShader_optimizer, kVkShader_optimizer_size, pipe_optimizer));
            if (supports_flash) {
                HE_TRY(create_compute_pipeline(fused_pipe_layout, kVkShader_attention, kVkShader_attention_size, pipe_attention));
            }
        }

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family;
        if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) return HE_DEVICE;

        VkCommandBuffer cbs[2]{};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 2;
        if (vkAllocateCommandBuffers(device, &cbai, cbs) != VK_SUCCESS) return HE_DEVICE;
        cmd = cbs[0];
        xfer_cmd = cbs[1];

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) return HE_DEVICE;

        if (timestamp_period > 0.0f && timestamp_valid_bits > 0) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 2;
            if (vkCreateQueryPool(device, &qpci, nullptr, &query_pool) != VK_SUCCESS) {
                query_pool = VK_NULL_HANDLE;
            }
        }

        HE_TRY(grow_descriptor_pool(desc_pools));
        HE_TRY(ensure_params_capacity(512u));
        HE_TRY(ensure_opt_scalars_capacity(1024u));

        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        HE_TRY(create_raw_buffer(16u,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host_vis,
                                 invalid_buf, invalid_mem, actual));
        HE_TRY(create_raw_buffer(16u,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis, host_vis,
                                 val_buf, val_mem, actual));
        void *vm = nullptr;
        if (vkMapMemory(device, val_mem, 0, VK_WHOLE_SIZE, 0, &vm) != VK_SUCCESS) return HE_ALLOC;
        val_mapped = static_cast<uint32_t *>(vm);
        return HE_OK;
    }

    ~Vulkan() {
        if (device != VK_NULL_HANDLE) {
            (void)vkDeviceWaitIdle(device);
            destroy_cmd_cache();
            for (int i = 0; i < 4; ++i) {
                if (f32_tmp_buf[i] != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device, f32_tmp_buf[i], nullptr);
                    vkFreeMemory(device, f32_tmp_mem[i], nullptr);
                }
            }
            for (auto &e : buffers) {
                if (e.mapped) vkUnmapMemory(device, e.memory);
#if HEME_VK_HAS_MMAP
                if (e.mmap_va && e.base) munmap(const_cast<uint8_t *>(e.base), e.bytes);
#endif
                if (e.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, e.buffer, nullptr);
                if (e.memory != VK_NULL_HANDLE) vkFreeMemory(device, e.memory, nullptr);
            }
            buffers.clear();
            if (staging_buf != VK_NULL_HANDLE) {
                if (staging_mapped) vkUnmapMemory(device, staging_mem);
                vkDestroyBuffer(device, staging_buf, nullptr);
                vkFreeMemory(device, staging_mem, nullptr);
            }
            if (val_buf != VK_NULL_HANDLE) {
                if (val_mapped) vkUnmapMemory(device, val_mem);
                vkDestroyBuffer(device, val_buf, nullptr);
                vkFreeMemory(device, val_mem, nullptr);
            }
            if (invalid_buf != VK_NULL_HANDLE) {
                vkDestroyBuffer(device, invalid_buf, nullptr);
                vkFreeMemory(device, invalid_mem, nullptr);
            }
            if (opt_scalars_buf != VK_NULL_HANDLE) {
                vkDestroyBuffer(device, opt_scalars_buf, nullptr);
                vkFreeMemory(device, opt_scalars_mem, nullptr);
            }
            if (params_buf != VK_NULL_HANDLE) {
                if (params_mapped) vkUnmapMemory(device, params_mem);
                vkDestroyBuffer(device, params_buf, nullptr);
                vkFreeMemory(device, params_mem, nullptr);
            }
            for (VkDescriptorPool p : desc_pools) {
                if (p != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, p, nullptr);
            }
            desc_pools.clear();
            if (query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(device, query_pool, nullptr);
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, cmd_pool, nullptr);
            if (pipe_optimizer != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_optimizer, nullptr);
            if (pipe_attention != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_attention, nullptr);
            if (pipe_fused != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_fused, nullptr);
            if (fused_pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, fused_pipe_layout, nullptr);
            if (fused_desc_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, fused_desc_layout, nullptr);
            if (pipe_v4_ops != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_v4_ops, nullptr);
            if (pipe_validate != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_validate, nullptr);
            if (pipe_gemm != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_gemm, nullptr);
            if (pipe_indexing != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_indexing, nullptr);
            if (pipe_softmax != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_softmax, nullptr);
            if (pipe_reduce != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_reduce, nullptr);
            if (pipe_structural != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_structural, nullptr);
            if (pipe_elementwise != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_elementwise, nullptr);
            if (pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipe_layout, nullptr);
            if (desc_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, desc_layout, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
    }

    int activate() { return device != VK_NULL_HANDLE ? HE_OK : HE_DEVICE; }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt || opt->math_mode > HE_MATH_FP8_E5M2 || opt->enable_buffer_pool > 1 ||
            !is_float_dtype(opt->storage_dtype)) {
            return HE_INVALID;
        }
        if (opt->math_mode != math_mode || opt->storage_dtype != storage_dtype) {
            HE_TRY(sync());
            destroy_cmd_cache();
            forward_masks.clear();
            math_mode = opt->math_mode;
            storage_dtype = opt->storage_dtype;
        }
        return HE_OK;
    }

    void set_pool_active(bool active) {
        if (pool_active != active) {
            (void)sync();
            destroy_cmd_cache();
            forward_masks.clear();
            pool_active = active;
        }
    }

    void invalidate_caches() {
        (void)sync();
        destroy_cmd_cache();
        forward_masks.clear();
    }

    int sync() {
        if (!cmd_in_flight) return HE_OK;
        const VkResult r = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        cmd_in_flight = false;
        return r == VK_SUCCESS ? HE_OK : HE_DEVICE;
    }

    // --- Buffer registry (unified/ReBAR or device-local + staging, 64-bit clean) ---

    int allocate_bytes(void **ptr, size_t raw_bytes) {
        if (!ptr) return HE_INVALID;
        const size_t bytes = (raw_bytes < 16u) ? 16u : ((raw_bytes + 3u) & ~size_t(3u));

        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        int rc = create_raw_buffer(bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buf, mem, actual);
        if (rc != HE_OK) {
            HE_TRY(create_raw_buffer(bytes, usage, host_vis, host_vis, buf, mem, actual));
        }

        VkBufferEntry entry{};
        entry.bytes = bytes;
        entry.buffer = buf;
        entry.memory = mem;

        if ((actual & host_vis) == host_vis) {
            if (vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &entry.mapped) != VK_SUCCESS) {
                vkDestroyBuffer(device, buf, nullptr);
                vkFreeMemory(device, mem, nullptr);
                return HE_ALLOC;
            }
            entry.base = static_cast<const uint8_t *>(entry.mapped);
        } else {
#if HEME_VK_HAS_MMAP
            void *va = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (va == MAP_FAILED) {
                vkDestroyBuffer(device, buf, nullptr);
                vkFreeMemory(device, mem, nullptr);
                return HE_ALLOC;
            }
            entry.base = static_cast<const uint8_t *>(va);
            entry.mmap_va = true;
#else
            const size_t aligned = (bytes + 63u) & ~size_t(63u);
            entry.base = reinterpret_cast<const uint8_t *>(synthetic_va);
            synthetic_va += aligned + 64u;
#endif
        }

        auto it = std::lower_bound(
            buffers.begin(), buffers.end(), entry.base,
            [](const VkBufferEntry &e, const uint8_t *p) { return e.base < p; });
        buffers.insert(it, entry);
        *ptr = const_cast<uint8_t *>(entry.base);
        return HE_OK;
    }

    int allocate(float **ptr, size_t n) {
        if (!ptr) return HE_INVALID;
        if (n > SIZE_MAX / sizeof(float)) return HE_ALLOC;
        void *raw = nullptr;
        HE_TRY(allocate_bytes(&raw, n * sizeof(float)));
        *ptr = static_cast<float *>(raw);
        return HE_OK;
    }

    void release_bytes(void *ptr) {
        if (!ptr) return;
        (void)sync();
        destroy_cmd_cache();
        const auto *base = static_cast<const uint8_t *>(ptr);
        auto it = std::lower_bound(
            buffers.begin(), buffers.end(), base,
            [](const VkBufferEntry &e, const uint8_t *p) { return e.base < p; });
        if (it != buffers.end() && it->base == base) {
            if (it->mapped) vkUnmapMemory(device, it->memory);
#if HEME_VK_HAS_MMAP
            if (it->mmap_va && it->base) munmap(const_cast<uint8_t *>(it->base), it->bytes);
#endif
            if (it->buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, it->buffer, nullptr);
            if (it->memory != VK_NULL_HANDLE) vkFreeMemory(device, it->memory, nullptr);
            buffers.erase(it);
        }
    }

    void release(float *ptr) { release_bytes(static_cast<void *>(ptr)); }

    bool resolve_raw(const void *ptr, const VkBufferEntry *&out_entry, VkBufRef &out_ref) const {
        if (!ptr || buffers.empty()) return false;
        const auto *p = static_cast<const uint8_t *>(ptr);
        auto it = std::upper_bound(
            buffers.begin(), buffers.end(), p,
            [](const uint8_t *addr, const VkBufferEntry &e) { return addr < e.base; });
        if (it == buffers.begin()) return false;
        --it;
        const uint64_t delta = static_cast<uint64_t>(p - it->base);
        if (delta >= it->bytes) return false;
        const VkDeviceSize align_mask = min_ssbo_align - 1u;
        const VkDeviceSize desc_off = static_cast<VkDeviceSize>(delta) & ~align_mask;
        const VkDeviceSize avail = static_cast<VkDeviceSize>(it->bytes) - desc_off;
        out_entry = &(*it);
        out_ref.buf = it->buffer;
        out_ref.desc_off = desc_off;
        out_ref.desc_range = (avail <= max_ssbo_range) ? VK_WHOLE_SIZE : (max_ssbo_range & ~VkDeviceSize(3u));
        out_ref.buf_bytes = static_cast<VkDeviceSize>(it->bytes);
        out_ref.sub_off = static_cast<uint32_t>(delta - static_cast<uint64_t>(desc_off));
        out_ref.total_byte_off = delta;
        return true;
    }

    bool resolve_ref(const void *ptr, VkBufRef &out_ref) const {
        const VkBufferEntry *e = nullptr;
        return resolve_raw(ptr, e, out_ref);
    }

    VkBufRef slice_buf_ref(const VkBufRef &r, uint64_t byte_delta) const {
        VkBufRef out = r;
        const VkDeviceSize align_mask = min_ssbo_align - 1u;
        const uint64_t abs_b = r.total_byte_off + byte_delta;
        out.desc_off = static_cast<VkDeviceSize>(abs_b) & ~align_mask;
        out.sub_off = static_cast<uint32_t>(abs_b - static_cast<uint64_t>(out.desc_off));
        out.total_byte_off = abs_b;
        if (out.buf_bytes > out.desc_off) {
            const VkDeviceSize avail = out.buf_bytes - out.desc_off;
            out.desc_range = (avail <= max_ssbo_range)
                                 ? VK_WHOLE_SIZE
                                 : (max_ssbo_range & ~VkDeviceSize(3u));
        } else {
            out.desc_range = VK_WHOLE_SIZE;
        }
        return out;
    }

    VkBufRef make_tmp_ref(int idx) const {
        VkBufRef r{};
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(f32_tmp_cap_floats) * sizeof(float);
        r.buf = f32_tmp_buf[idx];
        r.desc_off = 0;
        r.buf_bytes = bytes;
        r.desc_range = (bytes <= max_ssbo_range)
                           ? VK_WHOLE_SIZE
                           : (max_ssbo_range & ~VkDeviceSize(3u));
        r.sub_off = 0;
        r.total_byte_off = 0;
        return r;
    }

    VkBufRef make_raw_ref(VkBuffer buf) const {
        VkBufRef r{};
        r.buf = buf;
        r.desc_off = 0;
        r.desc_range = VK_WHOLE_SIZE;
        r.sub_off = 0;
        r.total_byte_off = 0;
        return r;
    }

    int submit_transfer(VkBuffer src, VkDeviceSize src_off,
                        VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize bytes) {
        HE_TRY(sync());
        if (vkResetCommandBuffer(xfer_cmd, 0) != VK_SUCCESS) return HE_DEVICE;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(xfer_cmd, &bi) != VK_SUCCESS) return HE_DEVICE;
        VkBufferCopy region{src_off, dst_off, bytes};
        vkCmdCopyBuffer(xfer_cmd, src, dst, 1, &region);
        if (vkEndCommandBuffer(xfer_cmd) != VK_SUCCESS) return HE_DEVICE;

        if (vkResetFences(device, 1, &fence) != VK_SUCCESS) return HE_DEVICE;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &xfer_cmd;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return HE_DEVICE;
        cmd_in_flight = true;
        return sync();
    }

    template <bool ToDevice>
    int transfer_host_bytes(void *dst, const void *src, size_t bytes) {
        HE_TRY(sync());
        if (bytes == 0) return HE_OK;
        const VkBufferEntry *entry = nullptr;
        VkBufRef ref{};
        if (!resolve_raw(ToDevice ? dst : src, entry, ref)) return HE_INVALID;
        const size_t byte_off = static_cast<size_t>(ref.total_byte_off);
        if (byte_off > entry->bytes || bytes > entry->bytes - byte_off) return HE_INVALID;
        if (entry->mapped) {
            if constexpr (ToDevice) {
                std::memcpy(static_cast<uint8_t *>(entry->mapped) + byte_off, src, bytes);
            } else {
                std::memcpy(dst, static_cast<const uint8_t *>(entry->mapped) + byte_off, bytes);
            }
            return HE_OK;
        }
        HE_TRY(ensure_staging(bytes));
        if constexpr (ToDevice) {
            std::memcpy(staging_mapped, src, bytes);
            return submit_transfer(staging_buf, 0, entry->buffer, byte_off, bytes);
        } else {
            HE_TRY(submit_transfer(entry->buffer, byte_off, staging_buf, 0, bytes));
            std::memcpy(dst, staging_mapped, bytes);
            return HE_OK;
        }
    }

    int write(float *dst, const float *src, size_t n) {
        return transfer_host_bytes<true>(dst, src, n * sizeof(float));
    }
    int read(const float *src, float *dst, size_t n) {
        return transfer_host_bytes<false>(dst, src, n * sizeof(float));
    }
    int write_bytes(void *dst, const uint8_t *src, size_t bytes) {
        return transfer_host_bytes<true>(dst, src, bytes);
    }
    int read_bytes(const void *src, uint8_t *dst, size_t bytes) {
        return transfer_host_bytes<false>(dst, src, bytes);
    }

    int register_custom_op(const char *name, HemeCustomOpFn fn, void *user_data,
                           uint64_t *op_id_out) {
        for (size_t i = 0; i < custom_ops.size(); ++i) {
            if (custom_ops[i].name == name) {
                custom_ops[i].fn = fn;
                custom_ops[i].user_data = user_data;
                *op_id_out = static_cast<uint64_t>(i + 1);
                return HE_OK;
            }
        }
        custom_ops.push_back(VkCustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    // --- Command buffer recording helpers ---

    int begin_transient_ctx(VkRecordCtx &rc, size_t max_dispatches, size_t max_opt_scalars = 256u) {
        HE_TRY(sync());
        HE_TRY(ensure_params_capacity(max_dispatches));
        HE_TRY(ensure_opt_scalars_capacity(max_opt_scalars));
        for (VkDescriptorPool p : desc_pools) {
            if (vkResetDescriptorPool(device, p, 0) != VK_SUCCESS) return HE_DEVICE;
        }
        if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return HE_DEVICE;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return HE_DEVICE;

        rc.cb = cmd;
        rc.desc_pools = &desc_pools;
        rc.cur_pool_idx = 0;
        rc.cur_pool_used = 0;
        rc.params_buf = params_buf;
        rc.params_mapped = params_mapped;
        rc.params_cap = params_cap;
        rc.params_used = 0;
        rc.opt_scalars_buf = opt_scalars_buf;
        rc.opt_scalars_cap = opt_scalars_cap;
        rc.opt_scalars_used = 0;
        rc.is_cached = false;
        return HE_OK;
    }

    int submit_cb(VkCommandBuffer cb) {
        if (vkResetFences(device, 1, &fence) != VK_SUCCESS) return HE_DEVICE;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return HE_DEVICE;
        cmd_in_flight = true;
        return HE_OK;
    }

    int finish_and_submit_ctx(VkRecordCtx &rc) {
        if (vkEndCommandBuffer(rc.cb) != VK_SUCCESS) return HE_DEVICE;
        return submit_cb(rc.cb);
    }

    static void emit_barrier(VkCommandBuffer cb) {
        VkMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
    }

    int alloc_desc_set(VkRecordCtx &rc, VkDescriptorSetLayout layout, VkDescriptorSet &out_set) {
        if (rc.cur_pool_used >= kVkDescPoolSets) {
            ++rc.cur_pool_idx;
            rc.cur_pool_used = 0;
            if (rc.cur_pool_idx >= rc.desc_pools->size()) {
                HE_TRY(grow_descriptor_pool(*rc.desc_pools));
            }
        }
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = (*rc.desc_pools)[rc.cur_pool_idx];
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &layout;
        if (vkAllocateDescriptorSets(device, &dsai, &out_set) != VK_SUCCESS) return HE_ALLOC;
        ++rc.cur_pool_used;
        return HE_OK;
    }

    int record_std_dispatch(VkRecordCtx &rc, VkPipeline pipe,
                            const VkBufRef &ba, const VkBufRef &bb,
                            const VkBufRef &bc, const VkBufRef &bout,
                            const VkOpSpec &spec, uint32_t gx, uint32_t gy, uint32_t gz) {
        if (rc.params_used >= rc.params_cap) return HE_ALLOC;
        const uint32_t idx = rc.params_used++;
        rc.params_mapped[idx] = spec;

        VkDescriptorSet ds = VK_NULL_HANDLE;
        HE_TRY(alloc_desc_set(rc, desc_layout, ds));

        const VkBufRef refs[4] = {ba, bb, bc, bout};
        VkDescriptorBufferInfo binfo[kVkStdBindings]{};
        VkWriteDescriptorSet writes[kVkStdBindings]{};
        for (uint32_t i = 0; i < 4u; ++i) {
            binfo[i].buffer = refs[i].buf;
            binfo[i].offset = refs[i].desc_off;
            binfo[i].range = refs[i].desc_range;
        }
        binfo[4].buffer = rc.params_buf;
        binfo[4].offset = 0;
        binfo[4].range = VK_WHOLE_SIZE;

        for (uint32_t i = 0; i < kVkStdBindings; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &binfo[i];
        }
        vkUpdateDescriptorSets(device, kVkStdBindings, writes, 0, nullptr);

        vkCmdBindPipeline(rc.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(rc.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(rc.cb, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &idx);
        vkCmdDispatch(rc.cb, gx, gy, gz);
        emit_barrier(rc.cb);
        return HE_OK;
    }

    int record_fused_dispatch(VkRecordCtx &rc, VkPipeline pipe,
                              const VkBufRef refs[13], const VkOpSpec &spec,
                              uint32_t gx, uint32_t gy, uint32_t gz) {
        if (rc.params_used >= rc.params_cap) return HE_ALLOC;
        const uint32_t idx = rc.params_used++;
        rc.params_mapped[idx] = spec;

        VkDescriptorSet ds = VK_NULL_HANDLE;
        HE_TRY(alloc_desc_set(rc, fused_desc_layout, ds));

        VkDescriptorBufferInfo binfo[kVkFusedBindings]{};
        VkWriteDescriptorSet writes[kVkFusedBindings]{};
        for (uint32_t i = 0; i < 13u; ++i) {
            binfo[i].buffer = refs[i].buf;
            binfo[i].offset = refs[i].desc_off;
            binfo[i].range = refs[i].desc_range;
        }
        binfo[13].buffer = rc.params_buf;
        binfo[13].offset = 0;
        binfo[13].range = VK_WHOLE_SIZE;

        for (uint32_t i = 0; i < kVkFusedBindings; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &binfo[i];
        }
        vkUpdateDescriptorSets(device, kVkFusedBindings, writes, 0, nullptr);

        vkCmdBindPipeline(rc.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(rc.cb, VK_PIPELINE_BIND_POINT_COMPUTE, fused_pipe_layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(rc.cb, fused_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &idx);
        vkCmdDispatch(rc.cb, gx, gy, gz);
        emit_barrier(rc.cb);
        return HE_OK;
    }

    uint32_t groups_1d(uint64_t work) const {
        if (work == 0) return 1u;
        const uint64_t g = (work + kVkWgSize - 1u) / kVkWgSize;
        return static_cast<uint32_t>(g > max_wg_x ? max_wg_x : g);
    }

    uint32_t groups_rows(uint64_t rows) const {
        if (rows == 0) return 1u;
        return static_cast<uint32_t>(rows > max_wg_x ? max_wg_x : rows);
    }

    uint32_t clamp_x(uint64_t g) const { return static_cast<uint32_t>(g == 0 ? 1u : (g > max_wg_x ? max_wg_x : g)); }
    uint32_t clamp_y(uint64_t g) const { return static_cast<uint32_t>(g == 0 ? 1u : (g > max_wg_y ? max_wg_y : g)); }
    uint32_t clamp_z(uint64_t g) const { return static_cast<uint32_t>(g == 0 ? 1u : (g > max_wg_z ? max_wg_z : g)); }

    // 64-bit lo/hi pack_spec — never fails on > UINT32_MAX counts/dims/strides/flags!
    static void pack_spec(const HemeSpec &s, uint32_t mmode,
                          uint32_t a_dt, uint32_t b_dt, uint32_t c_dt, uint32_t out_dt,
                          uint64_t a_off, uint64_t b_off, uint64_t c_off, uint64_t out_off,
                          VkOpSpec &out, uint64_t base_idx = 0) {
        std::memset(&out, 0, sizeof(out));
        out.op = static_cast<uint32_t>(s.op);
        out.rank = static_cast<uint32_t>(s.rank);
        out.math_mode = mmode;
        out.aux = 0u;
        out.a_dtype = a_dt;
        out.b_dtype = b_dt;
        out.c_dtype = c_dt;
        out.out_dtype = out_dt;
        out.count = vk_u64(s.count);
        out.rows = vk_u64(s.rows);
        out.cols = vk_u64(s.cols);
        out.inner = vk_u64(s.inner);
        out.flags = vk_u64(s.flags);
        out.a_off = vk_u64(a_off);
        out.b_off = vk_u64(b_off);
        out.c_off = vk_u64(c_off);
        out.out_off = vk_u64(out_off);
        out.base_idx = vk_u64(base_idx);
        for (size_t d = 0; d < HEME_RANK; ++d) {
            out.dims[d] = vk_u64(s.dims[d]);
            out.left[d] = vk_u64(s.left[d]);
            out.right[d] = vk_u64(s.right[d]);
        }
    }

    // Cast helper between any two dtypes (including block dequant Q4_0/Q4_NF4/Q8_0).
    int encode_cast(VkRecordCtx &rc, uint32_t src_dt, uint32_t dst_dt, uint64_t count,
                    const VkBufRef &src, const VkBufRef &dst) {
        if (count == 0) return HE_OK;
        if (src_dt == dst_dt && !is_quant_dtype(src_dt)) {
            uint64_t bytes = 0;
            if (!dtype_byte_size(src_dt, count, bytes)) return HE_INVALID;
            if (bytes > 0) {
                VkBufferCopy region{src.total_byte_off, dst.total_byte_off, bytes};
                vkCmdCopyBuffer(rc.cb, src.buf, dst.buf, 1, &region);
                emit_barrier(rc.cb);
            }
            return HE_OK;
        }
        // Chunked dispatch if count exceeds kVkChunkElems.
        uint64_t elem_b_src = 0, elem_b_dst = 0;
        const bool can_chunk = !is_quant_dtype(src_dt) &&
                               dtype_byte_size(src_dt, 1, elem_b_src) &&
                               dtype_byte_size(dst_dt, 1, elem_b_dst);
        if (can_chunk && count > kVkChunkElems) {
            uint64_t done = 0;
            while (done < count) {
                const uint64_t chunk = std::min<uint64_t>(count - done, kVkChunkElems);
                VkBufRef sc = slice_buf_ref(src, done * elem_b_src);
                VkBufRef dc = slice_buf_ref(dst, done * elem_b_dst);
                VkOpSpec sp{};
                sp.op = HE_CAST;
                sp.a_dtype = src_dt;
                sp.out_dtype = dst_dt;
                sp.count = vk_u64(chunk);
                sp.a_off = vk_u64(sc.sub_off);
                sp.out_off = vk_u64(dc.sub_off);
                HE_TRY(record_std_dispatch(rc, pipe_v4_ops, sc, sc, sc, dc, sp,
                                           groups_1d(chunk), 1u, 1u));
                done += chunk;
            }
            return HE_OK;
        }
        VkOpSpec sp{};
        sp.op = HE_CAST;
        sp.a_dtype = src_dt;
        sp.out_dtype = dst_dt;
        sp.count = vk_u64(count);
        sp.a_off = vk_u64(src.sub_off);
        sp.out_off = vk_u64(dst.sub_off);
        return record_std_dispatch(rc, pipe_v4_ops, src, src, src, dst, sp,
                                   groups_1d(count), 1u, 1u);
    }

    // Encode a standard F32 v3 op onto explicit VkBufRef operands.
    int encode_op_f32(VkRecordCtx &rc, const HemeSpec &s,
                      const VkBufRef &ba, const VkBufRef &bb,
                      const VkBufRef &bc, const VkBufRef &bout) {
        if (s.op == HE_COPY) {
            const uint64_t bytes = s.count * sizeof(float);
            if (bytes > 0) {
                VkBufferCopy region{ba.total_byte_off, bout.total_byte_off, bytes};
                vkCmdCopyBuffer(rc.cb, ba.buf, bout.buf, 1, &region);
                emit_barrier(rc.cb);
            }
            return HE_OK;
        }

        // Chunked 1D dispatch for huge elementwise tensors (> kVkChunkElems).
        if ((s.op == HE_SELECT || s.op == HE_RAND_UNIFORM || is_unary_op(s.op) ||
             (is_binary_op(s.op) && s.rank == 0)) && s.count > kVkChunkElems) {
            uint64_t done = 0;
            while (done < s.count) {
                const uint64_t chunk = std::min<uint64_t>(s.count - done, kVkChunkElems);
                const uint64_t off_b = done * sizeof(float);
                const bool adv_inputs = (s.op != HE_RAND_UNIFORM);
                VkBufRef ra = adv_inputs ? slice_buf_ref(ba, off_b) : ba;
                VkBufRef rb = (adv_inputs && has_b_operand(s.op)) ? slice_buf_ref(bb, off_b) : bb;
                VkBufRef rcr = (adv_inputs && has_c_operand(s.op)) ? slice_buf_ref(bc, off_b) : bc;
                VkBufRef ro = slice_buf_ref(bout, off_b);
                HemeSpec sub = s;
                sub.count = chunk;
                VkOpSpec sp{};
                pack_spec(sub, math_mode, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32,
                          ra.sub_off, rb.sub_off, rcr.sub_off, ro.sub_off, sp, done);
                HE_TRY(record_std_dispatch(rc, pipe_elementwise, ra, rb, rcr, ro, sp,
                                           groups_1d(chunk), 1u, 1u));
                done += chunk;
            }
            return HE_OK;
        }

        VkOpSpec sp{};
        pack_spec(s, math_mode, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32,
                  ba.sub_off, bb.sub_off, bc.sub_off, bout.sub_off, sp);

        if (s.op == HE_MATMUL) {
            const uint64_t gx = (s.cols + 63u) / 64u;
            const uint64_t gy = (s.rows + 63u) / 64u;
            const uint64_t batches = s.count / (s.rows * s.cols);
            return record_std_dispatch(rc, pipe_gemm, ba, bb, bc, bout, sp,
                                       clamp_x(gx), clamp_y(gy), clamp_z(batches));
        }
        if (s.op == HE_GATHER || s.op == HE_SELECT ||
            s.op == HE_RAND_UNIFORM || is_unary_op(s.op) || is_binary_op(s.op)) {
            return record_std_dispatch(rc, pipe_elementwise, ba, bb, bc, bout, sp,
                                       groups_1d(s.count), 1u, 1u);
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD || s.op == HE_SLICE ||
            s.op == HE_CONCAT || s.op == HE_PAD) {
            return record_std_dispatch(rc, pipe_structural, ba, bb, bc, bout, sp,
                                       groups_1d(s.count), 1u, 1u);
        }
        if (is_reduce_op(s.op)) {
            return record_std_dispatch(rc, pipe_reduce, ba, bb, bc, bout, sp,
                                       groups_rows(s.count), 1u, 1u);
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            return record_std_dispatch(rc, pipe_softmax, ba, bb, bc, bout, sp,
                                       groups_rows(rows), 1u, 1u);
        }
        if (s.op == HE_GATHER_AXIS || s.op == HE_INDEX_SELECT) {
            return record_std_dispatch(rc, pipe_indexing, ba, bb, bc, bout, sp,
                                       groups_1d(s.count), 1u, 1u);
        }
        if (s.op == HE_SCATTER_ADD || s.op == HE_INDEX_ADD) {
            const uint64_t bytes = s.count * sizeof(float);
            if (bytes > 0) {
                VkBufferCopy region{ba.total_byte_off, bout.total_byte_off, bytes};
                vkCmdCopyBuffer(rc.cb, ba.buf, bout.buf, 1, &region);
                emit_barrier(rc.cb);
            }
            const uint64_t work = s.rows * s.cols * s.inner;
            return record_std_dispatch(rc, pipe_indexing, ba, bb, bc, bout, sp,
                                       groups_1d(work), 1u, 1u);
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            return record_std_dispatch(rc, pipe_indexing, ba, bb, bc, bout, sp,
                                       groups_rows(slices), 1u, 1u);
        }
        return HE_INVALID;
    }

    // Encode any ABI v4 typed slot (including HE_CAST, HE_QMATMUL, HE_CONV3D, HE_GROUPED_GEMM,
    // HE_PAGED_ATTN, native-typed HE_MATMUL, and low-precision general ops via F32 staging).
    int encode_slot(VkRecordCtx &rc, const Slot *slots, uint64_t idx) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;
        if (s.op == HE_CUSTOM) return HE_INVALID; // handled in eager path

        const bool has_a = has_a_operand(s);
        const bool has_b = has_b_operand(s);
        const bool has_c = has_c_operand(s);

        VkBufRef ra{}, rb{}, rcr{}, rout{};
        if (!resolve_ref(dst.raw(), rout)) return HE_INVALID;
        if (has_a) {
            if (!resolve_ref(slots[s.a].raw(), ra)) return HE_INVALID;
        } else {
            ra = rout;
        }
        rb = ra;
        rcr = ra;
        if (has_b && !resolve_ref(slots[s.b].raw(), rb)) return HE_INVALID;
        if (has_c && !resolve_ref(slots[s.c].raw(), rcr)) return HE_INVALID;

        const uint32_t a_dt = has_a ? slots[s.a].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        const uint32_t b_dt = has_b ? slots[s.b].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        const uint32_t c_dt = has_c ? slots[s.c].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        const uint32_t o_dt = dst.dtype;

        if (s.op == HE_COPY) {
            if (dst.byte_size > 0) {
                VkBufferCopy region{ra.total_byte_off, rout.total_byte_off, dst.byte_size};
                vkCmdCopyBuffer(rc.cb, ra.buf, rout.buf, 1, &region);
                emit_barrier(rc.cb);
            }
            return HE_OK;
        }
        if (s.op == HE_CAST) {
            return encode_cast(rc, a_dt, o_dt, s.count, ra, rout);
        }
        if (s.op == HE_MATMUL) {
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            const uint64_t gx = (s.cols + 63u) / 64u;
            const uint64_t gy = (s.rows + 63u) / 64u;
            const uint64_t batches = s.count / (s.rows * s.cols);
            return record_std_dispatch(rc, pipe_gemm, ra, rb, rcr, rout, sp,
                                       clamp_x(gx), clamp_y(gy), clamp_z(batches));
        }
        if (s.op == HE_QMATMUL) {
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            if (s.flags == HE_QUANT_W8A8 && has_c && slots[s.c].spec.count == s.rows + s.cols) {
                sp.aux = 1u;
            }
            const uint64_t gx = (s.cols + 7u) / 8u;
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x(gx), clamp_y(s.rows), 1u);
        }
        if (s.op == HE_CONV3D) {
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            const uint64_t groups = s.left[12] ? s.left[12] : 1u;
            const uint64_t c_out_g = s.dims[8] / groups;
            const uint64_t M = s.rows;
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x((c_out_g + 31u) / 32u),
                                       clamp_y((M + 15u) / 16u),
                                       clamp_z(groups));
        }
        if (s.op == HE_GROUPED_GEMM) {
            const uint64_t fill_bytes = (dst.byte_size + 3u) & ~uint64_t(3u);
            if (fill_bytes > 0) {
                vkCmdFillBuffer(rc.cb, rout.buf, rout.total_byte_off, fill_bytes, 0u);
                emit_barrier(rc.cb);
            }
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x((s.cols + 31u) / 32u),
                                       clamp_y((s.rows + 15u) / 16u),
                                       clamp_z(s.dims[0]));
        }
        if (s.op == HE_PAGED_ATTN) {
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x(s.dims[1]), clamp_y(s.dims[0]), 1u);
        }

        const bool all_f32 =
            o_dt == HE_DTYPE_F32 &&
            (!has_a || a_dt == HE_DTYPE_F32) &&
            (!has_b || b_dt == HE_DTYPE_F32) &&
            (!has_c || c_dt == HE_DTYPE_F32);
        if (all_f32) {
            return encode_op_f32(rc, s, ra, rb, rcr, rout);
        }

        // Native low-precision general op path: stage operands through reusable f32_tmp[0..3].
        VkBufRef ta = ra, tb = rb, tc = rcr, tout = rout;
        if (has_a && a_dt != HE_DTYPE_F32) {
            ta = make_tmp_ref(0);
            HE_TRY(encode_cast(rc, a_dt, HE_DTYPE_F32, slots[s.a].spec.count, ra, ta));
        }
        if (has_b && b_dt != HE_DTYPE_F32) {
            tb = make_tmp_ref(1);
            HE_TRY(encode_cast(rc, b_dt, HE_DTYPE_F32, slots[s.b].spec.count, rb, tb));
        }
        if (has_c && c_dt != HE_DTYPE_F32) {
            tc = make_tmp_ref(2);
            HE_TRY(encode_cast(rc, c_dt, HE_DTYPE_F32, slots[s.c].spec.count, rcr, tc));
        }
        if (o_dt != HE_DTYPE_F32) {
            tout = make_tmp_ref(3);
        }
        HE_TRY(encode_op_f32(rc, s, ta, tb, tc, tout));
        if (o_dt != HE_DTYPE_F32) {
            HE_TRY(encode_cast(rc, HE_DTYPE_F32, o_dt, s.count, tout, rout));
        }
        return HE_OK;
    }

    // Execute a host-registered custom op callback (synchronizing GPU & staging non-mapped buffers).
    int execute_custom_op(const Slot *slots, uint64_t idx) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;
        if (s.flags == 0 || s.flags > custom_ops.size()) return HE_INVALID;
        const auto &entry = custom_ops[static_cast<size_t>(s.flags - 1)];

        const bool has_a = has_a_operand(s);
        const bool has_b = has_b_operand(s);
        const bool has_c = has_c_operand(s);

        std::vector<uint8_t> ha, hb, hc, hout;
        const VkBufferEntry *ea = nullptr, *eb = nullptr, *ec = nullptr, *eout = nullptr;
        VkBufRef ra{}, rb{}, rc_ref{}, rout{};

        auto map_in = [&](uint64_t sid, const VkBufferEntry *&be, VkBufRef &ref,
                          std::vector<uint8_t> &host_buf, const void *&ptr_out) -> int {
            if (!resolve_raw(slots[sid].raw(), be, ref)) return HE_INVALID;
            if (be->mapped) {
                ptr_out = static_cast<const uint8_t *>(be->mapped) + ref.total_byte_off;
                return HE_OK;
            }
            host_buf.resize(static_cast<size_t>(slots[sid].byte_size));
            if (!host_buf.empty()) {
                HE_TRY(read_bytes(slots[sid].raw(), host_buf.data(), host_buf.size()));
            }
            ptr_out = host_buf.data();
            return HE_OK;
        };

        const void *pa = nullptr;
        const void *pb = nullptr;
        const void *pc_ptr = nullptr;
        if (has_a) HE_TRY(map_in(s.a, ea, ra, ha, pa));
        if (has_b) HE_TRY(map_in(s.b, eb, rb, hb, pb));
        if (has_c) HE_TRY(map_in(s.c, ec, rc_ref, hc, pc_ptr));

        if (!resolve_raw(dst.raw(), eout, rout)) return HE_INVALID;
        void *pout = nullptr;
        bool stage_out = false;
        if (eout->mapped) {
            pout = static_cast<uint8_t *>(eout->mapped) + rout.total_byte_off;
        } else {
            hout.resize(static_cast<size_t>(dst.byte_size));
            pout = hout.data();
            stage_out = true;
        }

        HemeCustomOpArgs args{};
        args.spec = &s;
        args.a = pa;
        args.b = pb;
        args.c = pc_ptr;
        args.out = pout;
        args.a_dtype = has_a ? slots[s.a].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.b_dtype = has_b ? slots[s.b].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.c_dtype = has_c ? slots[s.c].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.out_dtype = dst.dtype;
        args.a_count = has_a ? slots[s.a].spec.count : 0;
        args.b_count = has_b ? slots[s.b].spec.count : 0;
        args.c_count = has_c ? slots[s.c].spec.count : 0;
        args.stream = static_cast<void *>(queue);
        args.device = device_ordinal;

        const int cb_rc = entry.fn(&args, entry.user_data);
        if (cb_rc != HE_OK) return cb_rc;
        if (stage_out && !hout.empty()) {
            HE_TRY(write_bytes(dst.raw(), hout.data(), hout.size()));
        }
        return HE_OK;
    }

    // --- Fused kernel matchers & dispatchers ---

    bool try_fuse_flash_attn(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!supports_flash) return false;
        const int idx = st.flash_match_idx[i];
        if (idx < 0) return false;
        const VkFlashAttnMatch &fm = st.flash_matches[static_cast<size_t>(idx)];

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[fm.q_in].raw(), refs[0]) ||
            !resolve_ref(st.slots[fm.k_in].raw(), refs[1]) ||
            !resolve_ref(st.slots[fm.v_in].raw(), refs[2]) ||
            !resolve_ref(st.slots[fm.scale_slot].raw(), refs[4]) ||
            !resolve_ref(st.slots[fm.out_slot].raw(), refs[5])) {
            return false;
        }
        if (fm.has_mask) {
            if (!resolve_ref(st.slots[fm.mask_slot].raw(), refs[3])) return false;
        } else {
            refs[3] = refs[0];
        }
        refs[6] = refs[5]; // LSE unused in fwd-only
        for (int b = 7; b < 13; ++b) refs[b] = refs[0];

        for (uint64_t e : fm.elided) st.elided_slots[e] = 1;

        VkOpSpec sp{};
        sp.op = 1u;
        sp.a_dtype = st.slots[fm.q_in].dtype;
        sp.b_dtype = fm.has_mask ? st.slots[fm.mask_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        sp.aux = (fm.has_mask ? 1u : 0u) | (fm.interleaved ? 2u : 0u);
        sp.left[0] = vk_u64(fm.B);
        sp.left[1] = vk_u64(fm.Hq);
        sp.left[2] = vk_u64(fm.Hkv);
        sp.left[3] = vk_u64(fm.Tq);
        sp.left[4] = vk_u64(fm.Tk);
        sp.left[5] = vk_u64(fm.Dh);
        sp.left[6] = vk_u64(fm.mask_rows);
        sp.left[7] = vk_u64(0u);
        for (int b = 0; b < 7; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_attention, refs, sp,
                                    clamp_x((uint64_t(fm.Tq) + 7u) / 8u),
                                    clamp_y(fm.Hq), clamp_z(fm.B));
        i = fm.end_slot + 1;
        return true;
    }

    bool try_fuse_conv2d_implicit(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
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
        if (sm.op != HE_MATMUL || sm.a != i || sm.rank != 0 ||
            sm.rows != M || sm.inner != K || sm.count != M * sm.cols) {
            return false;
        }
        const uint64_t C_out = sm.cols;
        const uint64_t x_slot = su.a;
        const uint64_t w_slot = sm.b;
        if (!st.is_external(w_slot, i)) return false;

        uint64_t end_slot = n1;
        bool has_bias = false;
        uint64_t bias_slot = 0;
        const uint64_t n2 = st.next_op(n1 + 1);
        if (n2 < st.count && vk_is_row_bcast_2d(st.slots[n2].spec, HE_ADD, M, C_out) &&
            st.slots[n2].spec.a == n1 && st.is_external(st.slots[n2].spec.b, i) &&
            st.dead_after(n1, n2)) {
            has_bias = true;
            bias_slot = st.slots[n2].spec.b;
            end_slot = n2;
        }
        if (!st.dead_after(i, end_slot)) return false;

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[x_slot].raw(), refs[0]) ||
            !resolve_ref(st.slots[w_slot].raw(), refs[1]) ||
            !resolve_ref(st.slots[end_slot].raw(), refs[4])) {
            return false;
        }
        if (has_bias) {
            if (!resolve_ref(st.slots[bias_slot].raw(), refs[2])) return false;
        } else {
            refs[2] = refs[0];
        }
        refs[3] = refs[0];
        for (int b = 5; b < 13; ++b) refs[b] = refs[4];

        st.elided_slots[i] = 1;
        if (has_bias) st.elided_slots[n1] = 1;

        uint64_t stride_h = 1, pad_h = 0, stride_w = 1, pad_w = 0, dil_h = 1, dil_w = 1;
        window_params(su, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);

        VkOpSpec sp{};
        sp.op = kFusedConv2dImplicit;
        sp.aux = has_bias ? 1u : 0u;
        sp.left[0] = vk_u64(B);
        sp.left[1] = vk_u64(H);
        sp.left[2] = vk_u64(W);
        sp.left[3] = vk_u64(C_in);
        sp.left[4] = vk_u64(out_h);
        sp.left[5] = vk_u64(out_w);
        sp.left[6] = vk_u64(C_out);
        sp.left[7] = vk_u64(kh);
        sp.left[8] = vk_u64(kw);
        sp.left[9] = vk_u64(stride_h);
        sp.left[10] = vk_u64(stride_w);
        sp.left[11] = vk_u64(pad_h);
        sp.right[0] = vk_u64(pad_w);
        sp.right[1] = vk_u64(dil_h);
        sp.right[2] = vk_u64(dil_w);
        for (int b = 0; b < 5; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_fused, refs, sp,
                                    clamp_x((C_out + 31u) / 32u),
                                    clamp_y((M + 31u) / 32u), 1u);
        i = end_slot + 1;
        return true;
    }

    bool try_fuse_layernorm_fwd(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_MEAN || s0.inner != 1 || s0.cols == 0 || s0.count == 0) return false;
        const uint64_t rows = s0.count, cols = s0.cols, total = rows * cols;
        const uint64_t x_slot = s0.a;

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

        if (!vk_is_col_bcast_2d(s1, HE_SUB, rows, cols) || s1.a != x_slot || s1.b != idx[0]) return false;
        if (!vk_is_flat(s2, HE_SQUARE, total) || s2.a != idx[1]) return false;
        if (s3.op != HE_MEAN || s3.a != idx[2] || s3.count != rows || s3.cols != cols || s3.inner != 1)
            return false;
        if (!vk_is_right_scalar(s4, HE_ADD, rows) || s4.a != idx[3] || !st.is_external(s4.b, i))
            return false;
        if (!vk_is_flat(s5, HE_SQRT, rows) || s5.a != idx[4]) return false;
        if (!vk_is_col_bcast_2d(s6, HE_DIV, rows, cols) || s6.a != idx[1] || s6.b != idx[5]) return false;
        if (!vk_is_row_bcast_2d(s7, HE_MUL, rows, cols) || s7.a != idx[6] || !st.is_external(s7.b, i))
            return false;
        if (!vk_is_row_bcast_2d(s8, HE_ADD, rows, cols) || s8.a != idx[7] || !st.is_external(s8.b, i))
            return false;

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[x_slot].raw(), refs[0]) ||
            !resolve_ref(st.slots[s4.b].raw(), refs[1]) ||
            !resolve_ref(st.slots[s7.b].raw(), refs[2]) ||
            !resolve_ref(st.slots[s8.b].raw(), refs[3]) ||
            !resolve_ref(st.slots[idx[8]].raw(), refs[4])) {
            return false;
        }
        uint32_t wmask = 0u;
        for (unsigned k = 0; k < 8; ++k) {
            if (!st.dead_after(idx[k], idx[8])) {
                if (!resolve_ref(st.slots[idx[k]].raw(), refs[5 + k])) return false;
                wmask |= (1u << k);
            } else {
                refs[5 + k] = refs[4];
            }
        }
        for (unsigned k = 0; k < 8; ++k) {
            if ((wmask & (1u << k)) == 0u) st.elide_if_dead(idx[k], idx[8]);
        }

        VkOpSpec sp{};
        sp.op = kFusedLayerNormFwd;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.aux = wmask;
        for (int b = 0; b < 13; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u);
        i = idx[8] + 1;
        return true;
    }

    bool try_fuse_rmsnorm_fwd(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s0 = st.slots[i].spec;
        if (!vk_is_flat(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t x_slot = s0.a, total = s0.count;

        uint64_t idx[6];
        idx[0] = i;
        for (unsigned k = 1; k < 6; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count) return false;
        }
        const auto &s1 = st.slots[idx[1]].spec;
        const auto &s2 = st.slots[idx[2]].spec;
        const auto &s3 = st.slots[idx[3]].spec;
        const auto &s4 = st.slots[idx[4]].spec;
        const auto &s5 = st.slots[idx[5]].spec;

        if (s1.op != HE_MEAN || s1.a != idx[0] || s1.inner != 1 || s1.cols == 0 ||
            s1.count == 0 || s1.count * s1.cols != total) {
            return false;
        }
        const uint64_t rows = s1.count, cols = s1.cols;
        if (!vk_is_right_scalar(s2, HE_ADD, rows) || s2.a != idx[1] || !st.is_external(s2.b, i))
            return false;
        if (!vk_is_flat(s3, HE_RSQRT, rows) || s3.a != idx[2]) return false;
        if (!vk_is_col_bcast_2d(s4, HE_MUL, rows, cols) || s4.a != x_slot || s4.b != idx[3]) return false;
        if (!vk_is_row_bcast_2d(s5, HE_MUL, rows, cols) || s5.a != idx[4] || !st.is_external(s5.b, i))
            return false;

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[x_slot].raw(), refs[0]) ||
            !resolve_ref(st.slots[s2.b].raw(), refs[1]) ||
            !resolve_ref(st.slots[s5.b].raw(), refs[2]) ||
            !resolve_ref(st.slots[idx[5]].raw(), refs[4])) {
            return false;
        }
        refs[3] = refs[0];
        uint32_t wmask = 0u;
        for (unsigned k = 0; k < 5; ++k) {
            if (!st.dead_after(idx[k], idx[5])) {
                if (!resolve_ref(st.slots[idx[k]].raw(), refs[5 + k])) return false;
                wmask |= (1u << k);
            } else {
                refs[5 + k] = refs[4];
            }
        }
        for (int b = 10; b < 13; ++b) refs[b] = refs[4];
        for (unsigned k = 0; k < 5; ++k) {
            if ((wmask & (1u << k)) == 0u) st.elide_if_dead(idx[k], idx[5]);
        }

        VkOpSpec sp{};
        sp.op = kFusedRmsNormFwd;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.aux = wmask;
        for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u);
        i = idx[5] + 1;
        return true;
    }

    bool try_fuse_scale_mask_softmax(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s0 = st.slots[i].spec;
        if (!vk_is_right_scalar(s0, HE_MUL, s0.count)) return false;
        const uint64_t x_slot = s0.a, scale_slot = s0.b;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count) return false;

        const auto &s1 = st.slots[n1].spec;
        bool has_mask = false;
        uint64_t mask_slot = 0, mask_rows = 1, ls_slot = n1, exp_slot = 0;

        if (s1.op == HE_ADD && s1.a == i && s1.count == s0.count) {
            const uint64_t n2 = st.next_op(n1 + 1);
            const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
            if (n3 >= st.count) return false;
            const auto &s2 = st.slots[n2].spec;
            const auto &s3 = st.slots[n3].spec;
            if (s2.op != HE_LOG_SOFTMAX || s2.a != n1 || s2.inner != 1 ||
                !vk_is_flat(s3, HE_EXP, s0.count) || s3.a != n2) {
                return false;
            }
            const uint64_t rows = s2.count / s2.cols;
            if (s1.rank == 2 && s1.left[0] == s1.dims[1] && s1.left[1] == 1 &&
                s1.right[0] == 0 && s1.right[1] == 1 && s1.dims[1] % s2.cols == 0) {
                mask_rows = s1.dims[1] / s2.cols;
            } else if (vk_is_flat(s1, HE_ADD, s0.count)) {
                mask_rows = rows;
            } else {
                return false;
            }
            has_mask = true;
            mask_slot = s1.b;
            if (!st.is_external(mask_slot, i)) return false;
            ls_slot = n2;
            exp_slot = n3;
        } else if (s1.op == HE_LOG_SOFTMAX && s1.a == i && s1.inner == 1) {
            const uint64_t n2 = st.next_op(n1 + 1);
            if (n2 >= st.count || !vk_is_flat(st.slots[n2].spec, HE_EXP, s0.count) ||
                st.slots[n2].spec.a != n1) {
                return false;
            }
            ls_slot = n1;
            exp_slot = n2;
        } else {
            return false;
        }

        const auto &ls = st.slots[ls_slot].spec;
        const uint64_t cols = ls.cols, rows = ls.count / cols;

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[x_slot].raw(), refs[0]) ||
            !resolve_ref(st.slots[scale_slot].raw(), refs[1]) ||
            !resolve_ref(st.slots[exp_slot].raw(), refs[4])) {
            return false;
        }
        if (has_mask) {
            if (!resolve_ref(st.slots[mask_slot].raw(), refs[2])) return false;
        } else {
            refs[2] = refs[0];
        }
        refs[3] = refs[0];

        const bool w_scaled = !st.dead_after(i, exp_slot);
        const bool w_masked = has_mask && !st.dead_after(n1, exp_slot);
        const bool w_log = !st.dead_after(ls_slot, exp_slot);
        refs[5] = refs[4];
        refs[6] = refs[4];
        refs[7] = refs[4];
        if (w_scaled && !resolve_ref(st.slots[i].raw(), refs[5])) return false;
        if (w_masked && !resolve_ref(st.slots[n1].raw(), refs[6])) return false;
        if (w_log && !resolve_ref(st.slots[ls_slot].raw(), refs[7])) return false;
        for (int b = 8; b < 13; ++b) refs[b] = refs[4];

        if (!w_scaled) st.elide_if_dead(i, exp_slot);
        if (has_mask && !w_masked) st.elide_if_dead(n1, exp_slot);
        if (!w_log) st.elide_if_dead(ls_slot, exp_slot);

        uint32_t fl = 1u;
        if (has_mask) fl |= 2u;
        if (w_scaled) fl |= 4u;
        if (w_masked) fl |= 8u;
        if (w_log) fl |= 16u;

        VkOpSpec sp{};
        sp.op = kFusedSoftmax;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.inner = vk_u64(mask_rows);
        sp.aux = fl;
        for (int b = 0; b < 8; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u);
        i = exp_slot + 1;
        return true;
    }

    bool try_fuse_softmax(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s = st.slots[i].spec;
        if (s.op != HE_LOG_SOFTMAX || s.inner != 1) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !vk_is_flat(st.slots[n1].spec, HE_EXP, s.count) ||
            st.slots[n1].spec.a != i) {
            return false;
        }
        const uint64_t cols = s.cols, rows = s.count / cols;
        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[s.a].raw(), refs[0]) ||
            !resolve_ref(st.slots[n1].raw(), refs[4])) {
            return false;
        }
        refs[1] = refs[0];
        refs[2] = refs[0];
        refs[3] = refs[0];
        const bool w_log = !st.dead_after(i, n1);
        refs[5] = refs[4];
        refs[6] = refs[4];
        refs[7] = refs[4];
        if (w_log && !resolve_ref(st.slots[i].raw(), refs[7])) return false;
        for (int b = 8; b < 13; ++b) refs[b] = refs[4];
        if (!w_log) st.elide_if_dead(i, n1);

        VkOpSpec sp{};
        sp.op = kFusedSoftmax;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.inner = vk_u64(1u);
        sp.aux = w_log ? 16u : 0u;
        for (int b = 0; b < 8; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u);
        i = n1 + 1;
        return true;
    }

    // --- Fused Optimizer Helpers & Matchers ---

    bool copy_opt_scalars(VkRecordCtx &rc, const Slot *slots,
                          const uint64_t *scalar_slots, unsigned n_scalars,
                          uint32_t &out_base) {
        if (n_scalars > 16u || rc.opt_scalars_used + 16u > rc.opt_scalars_cap) return false;
        VkBufRef resolved[16]{};
        for (unsigned k = 0; k < n_scalars; ++k) {
            if (!resolve_ref(slots[scalar_slots[k]].raw(), resolved[k])) return false;
        }
        out_base = rc.opt_scalars_used;
        rc.opt_scalars_used += 16u;
        for (unsigned k = 0; k < n_scalars; ++k) {
            VkBufferCopy region{resolved[k].total_byte_off,
                                static_cast<VkDeviceSize>(out_base + k) * sizeof(float),
                                sizeof(float)};
            vkCmdCopyBuffer(rc.cb, resolved[k].buf, rc.opt_scalars_buf, 1, &region);
        }
        emit_barrier(rc.cb);
        return true;
    }

    static bool match_descend_tail(const VkScheduleState &st, uint64_t match_start,
                                   uint64_t start_pos, uint64_t n,
                                   uint64_t dir_slot, uint64_t &w_in, uint64_t &w_out,
                                   uint64_t &lr_slot, bool &has_wd, uint64_t &wd_slot,
                                   uint64_t tail_slots[4], unsigned &tail_len) {
        const uint64_t t0 = start_pos;
        if (t0 >= st.count) return false;
        const uint64_t t1 = st.next_op(t0 + 1);
        if (t1 >= st.count) return false;
        const auto &o0 = st.slots[t0].spec;
        const auto &o1 = st.slots[t1].spec;
        if (vk_is_right_scalar(o0, HE_MUL, n) && o0.a == dir_slot &&
            st.is_external(o0.b, match_start) &&
            vk_is_flat(o1, HE_SUB, n) && o1.b == t0 &&
            st.is_external(o1.a, match_start)) {
            w_in = o1.a;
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
        if (vk_is_right_scalar(o0, HE_MUL, n) &&
            st.is_external(o0.a, match_start) && st.is_external(o0.b, match_start) &&
            vk_is_flat(o1, HE_ADD, n) && o1.a == dir_slot && o1.b == t0 &&
            vk_is_right_scalar(o2, HE_MUL, n) && o2.a == t1 &&
            st.is_external(o2.b, match_start) &&
            vk_is_flat(o3, HE_SUB, n) && o3.a == o0.a && o3.b == t2) {
            w_in = o3.a;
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

    bool try_fuse_adam_powers(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!vk_is_flat(s0, HE_MUL, 1)) return false;
        const uint64_t k1 = st.next_op(i + 1);
        const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
        const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
        if (k3 >= st.count) return false;
        const auto &s1 = st.slots[k1].spec;
        const auto &s2 = st.slots[k2].spec;
        const auto &s3 = st.slots[k3].spec;
        if (!vk_is_flat(s1, HE_SUB, 1) || s1.b != i || !st.is_external(s1.a, i) ||
            !vk_is_flat(s2, HE_MUL, 1) || !st.is_external(s2.a, i) || !st.is_external(s2.b, i) ||
            !vk_is_flat(s3, HE_SUB, 1) || s3.b != k2 || s1.a != s3.a) {
            return false;
        }
        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[i].raw(), refs[5]) ||
            !resolve_ref(st.slots[k1].raw(), refs[6]) ||
            !resolve_ref(st.slots[k2].raw(), refs[7]) ||
            !resolve_ref(st.slots[k3].raw(), refs[8])) {
            return false;
        }
        const uint64_t sc_slots[5] = {s0.a, s0.b, s1.a, s2.a, s2.b};
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 5, sb)) return false;

        const VkBufRef inv_r = make_raw_ref(invalid_buf);
        const VkBufRef sc_r = make_raw_ref(rc.opt_scalars_buf);
        for (int b = 0; b < 5; ++b) refs[b] = sc_r;
        refs[9] = sc_r;
        refs[10] = inv_r;
        refs[11] = inv_r;
        refs[12] = inv_r;

        const bool chk1 = st.consume_update_check(i);
        const bool chk2 = st.consume_update_check(k2);
        VkOpSpec sp{};
        sp.op = kOptAdamPowers;
        sp.count = vk_u64(1u);
        sp.aux = (chk1 ? 1u : 0u) | (chk2 ? 2u : 0u);
        sp.left[0] = vk_u64(sb);
        for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_optimizer, refs, sp, 1u, 1u, 1u);
        i = k3 + 1;
        return true;
    }

    bool try_fuse_adam_step(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!vk_is_flat(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t n = s0.count;
        uint64_t idx[12];
        idx[0] = i;
        for (unsigned k = 1; k < 12; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count) return false;
        }
        const uint64_t grad = s0.a;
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
            vk_is_right_scalar(o1, HE_MUL, n) && o1.a == grad && st.is_external(o1.b, i) &&
            vk_is_right_scalar(o2, HE_MUL, n) && o2.a == idx[0] && st.is_external(o2.b, i) &&
            vk_is_right_scalar(o3, HE_MUL, n) && st.is_external(o3.a, i) && st.is_external(o3.b, i) &&
            vk_is_flat(o4, HE_ADD, n) && o4.a == idx[3] && o4.b == idx[1] &&
            vk_is_right_scalar(o5, HE_MUL, n) && st.is_external(o5.a, i) && st.is_external(o5.b, i) &&
            vk_is_flat(o6, HE_ADD, n) && o6.a == idx[5] && o6.b == idx[2] &&
            vk_is_right_scalar(o7, HE_DIV, n) && o7.a == idx[4] && st.is_external(o7.b, i) &&
            vk_is_right_scalar(o8, HE_DIV, n) && o8.a == idx[6] && st.is_external(o8.b, i) &&
            vk_is_flat(o9, HE_SQRT, n) && o9.a == idx[8] &&
            vk_is_right_scalar(o10, HE_ADD, n) && o10.a == idx[9] && st.is_external(o10.b, i) &&
            vk_is_flat(o11, HE_DIV, n) && o11.a == idx[7] && o11.b == idx[10];
        if (!head_ok) return false;

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, i, st.next_op(idx[11] + 1), n, idx[11],
                                w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
            return false;
        }
        const uint64_t end_pos = w_out;
        for (unsigned k = 0; k < 12; ++k) {
            if (k == 4 || k == 6) continue;
            if (!st.dead_after(idx[k], end_pos)) return false;
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) {
            if (!st.dead_after(tail[k], end_pos)) return false;
        }

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[grad].raw(), refs[0]) ||
            !resolve_ref(st.slots[o3.a].raw(), refs[1]) ||
            !resolve_ref(st.slots[o5.a].raw(), refs[2]) ||
            !resolve_ref(st.slots[w_in].raw(), refs[4]) ||
            !resolve_ref(st.slots[idx[4]].raw(), refs[5]) ||
            !resolve_ref(st.slots[idx[6]].raw(), refs[6]) ||
            !resolve_ref(st.slots[w_out].raw(), refs[8])) {
            return false;
        }
        const uint64_t sc_slots[9] = {
            o1.b, o2.b, o3.b, o5.b, o7.b, o8.b, o10.b, lr_slot, has_wd ? wd_slot : lr_slot
        };
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 9, sb)) return false;

        refs[3] = refs[2];
        refs[7] = refs[6];
        refs[9] = make_raw_ref(rc.opt_scalars_buf);
        refs[10] = make_raw_ref(invalid_buf);
        refs[11] = refs[10];
        refs[12] = refs[10];

        for (unsigned k = 0; k < 12; ++k) {
            if (k != 4 && k != 6) st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (has_wd ? 1u : 0u) |
                            (st.consume_update_check(idx[4]) ? 2u : 0u) |
                            (st.consume_update_check(idx[6]) ? 4u : 0u) |
                            (st.consume_update_check(w_out) ? 8u : 0u);
        VkOpSpec sp{};
        sp.op = kOptAdam;
        sp.count = vk_u64(n);
        sp.aux = fl;
        sp.left[0] = vk_u64(sb);
        for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_optimizer, refs, sp, groups_1d(n), 1u, 1u);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_amsgrad_step(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!vk_is_flat(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t n = s0.count;
        uint64_t idx[13];
        idx[0] = i;
        for (unsigned k = 1; k < 13; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count) return false;
        }
        const uint64_t grad = s0.a;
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
            vk_is_right_scalar(o1, HE_MUL, n) && o1.a == grad && st.is_external(o1.b, i) &&
            vk_is_right_scalar(o2, HE_MUL, n) && o2.a == idx[0] && st.is_external(o2.b, i) &&
            vk_is_right_scalar(o3, HE_MUL, n) && st.is_external(o3.a, i) && st.is_external(o3.b, i) &&
            vk_is_flat(o4, HE_ADD, n) && o4.a == idx[3] && o4.b == idx[1] &&
            vk_is_right_scalar(o5, HE_MUL, n) && st.is_external(o5.a, i) && st.is_external(o5.b, i) &&
            vk_is_flat(o6, HE_ADD, n) && o6.a == idx[5] && o6.b == idx[2] &&
            vk_is_right_scalar(o7, HE_DIV, n) && o7.a == idx[4] && st.is_external(o7.b, i) &&
            vk_is_flat(o8, HE_MAX, n) && o8.b == idx[6] && st.is_external(o8.a, i) &&
            vk_is_right_scalar(o9, HE_DIV, n) && o9.a == idx[8] && st.is_external(o9.b, i) &&
            vk_is_flat(o10, HE_SQRT, n) && o10.a == idx[9] &&
            vk_is_right_scalar(o11, HE_ADD, n) && o11.a == idx[10] && st.is_external(o11.b, i) &&
            vk_is_flat(o12, HE_DIV, n) && o12.a == idx[7] && o12.b == idx[11];
        if (!head_ok) return false;

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, i, st.next_op(idx[12] + 1), n, idx[12],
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

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[grad].raw(), refs[0]) ||
            !resolve_ref(st.slots[o3.a].raw(), refs[1]) ||
            !resolve_ref(st.slots[o5.a].raw(), refs[2]) ||
            !resolve_ref(st.slots[o8.a].raw(), refs[3]) ||
            !resolve_ref(st.slots[w_in].raw(), refs[4]) ||
            !resolve_ref(st.slots[idx[4]].raw(), refs[5]) ||
            !resolve_ref(st.slots[idx[6]].raw(), refs[6]) ||
            !resolve_ref(st.slots[idx[8]].raw(), refs[7]) ||
            !resolve_ref(st.slots[w_out].raw(), refs[8])) {
            return false;
        }
        const uint64_t sc_slots[9] = {
            o1.b, o2.b, o3.b, o5.b, o7.b, o9.b, o11.b, lr_slot, has_wd ? wd_slot : lr_slot
        };
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 9, sb)) return false;

        refs[9] = make_raw_ref(rc.opt_scalars_buf);
        refs[10] = make_raw_ref(invalid_buf);
        refs[11] = refs[10];
        refs[12] = refs[10];

        for (unsigned k = 0; k < 13; ++k) {
            if (k != 4 && k != 6 && k != 8) st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (has_wd ? 1u : 0u) |
                            (st.consume_update_check(idx[4]) ? 2u : 0u) |
                            (st.consume_update_check(idx[6]) ? 4u : 0u) |
                            (st.consume_update_check(idx[8]) ? 8u : 0u) |
                            (st.consume_update_check(w_out) ? 16u : 0u);
        VkOpSpec sp{};
        sp.op = kOptAmsgrad;
        sp.count = vk_u64(n);
        sp.aux = fl;
        sp.left[0] = vk_u64(sb);
        for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_optimizer, refs, sp, groups_1d(n), 1u, 1u);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_lion_step(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!vk_is_right_scalar(s0, HE_MUL, n)) return false;

        uint64_t idx[7];
        idx[0] = i;
        for (unsigned k = 1; k < 7; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count) return false;
        }
        const uint64_t m_in = s0.a;
        const auto &o1 = st.slots[idx[1]].spec;
        const auto &o2 = st.slots[idx[2]].spec;
        const auto &o3 = st.slots[idx[3]].spec;
        const auto &o4 = st.slots[idx[4]].spec;
        const auto &o5 = st.slots[idx[5]].spec;
        const auto &o6 = st.slots[idx[6]].spec;
        const uint64_t grad = o1.a;
        const bool head_ok =
            st.is_external(s0.b, i) &&
            vk_is_right_scalar(o1, HE_MUL, n) &&
            st.is_external(o1.a, i) && st.is_external(o1.b, i) &&
            vk_is_flat(o2, HE_ADD, n) && o2.a == idx[0] && o2.b == idx[1] &&
            vk_is_flat(o3, HE_SIGN, n) && o3.a == idx[2] &&
            vk_is_right_scalar(o4, HE_MUL, n) && o4.a == m_in && st.is_external(o4.b, i) &&
            vk_is_right_scalar(o5, HE_MUL, n) && o5.a == grad && st.is_external(o5.b, i) &&
            vk_is_flat(o6, HE_ADD, n) && o6.a == idx[4] && o6.b == idx[5];
        if (!head_ok) return false;

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, i, st.next_op(idx[6] + 1), n, idx[3],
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

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[grad].raw(), refs[0]) ||
            !resolve_ref(st.slots[m_in].raw(), refs[1]) ||
            !resolve_ref(st.slots[w_in].raw(), refs[4]) ||
            !resolve_ref(st.slots[idx[6]].raw(), refs[5]) ||
            !resolve_ref(st.slots[w_out].raw(), refs[8])) {
            return false;
        }
        const uint64_t sc_slots[6] = {
            s0.b, o1.b, o4.b, o5.b, lr_slot, has_wd ? wd_slot : lr_slot
        };
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 6, sb)) return false;

        refs[2] = refs[1];
        refs[3] = refs[1];
        refs[6] = refs[5];
        refs[7] = refs[5];
        refs[9] = make_raw_ref(rc.opt_scalars_buf);
        refs[10] = make_raw_ref(invalid_buf);
        refs[11] = refs[10];
        refs[12] = refs[10];

        for (unsigned k = 0; k < 6; ++k) st.elide_if_dead(idx[k], end_pos);
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (has_wd ? 1u : 0u) |
                            (st.consume_update_check(idx[6]) ? 2u : 0u) |
                            (st.consume_update_check(w_out) ? 4u : 0u);
        VkOpSpec sp{};
        sp.op = kOptLion;
        sp.count = vk_u64(n);
        sp.aux = fl;
        sp.left[0] = vk_u64(sb);
        for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_optimizer, refs, sp, groups_1d(n), 1u, 1u);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_rmsprop_step(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!vk_is_flat(s0, HE_SQUARE, n)) return false;

        uint64_t head[4];
        head[0] = i;
        for (unsigned k = 1; k < 4; ++k) {
            head[k] = st.next_op(head[k - 1] + 1);
            if (head[k] >= st.count) return false;
        }
        const uint64_t grad = s0.a;
        const auto &o1 = st.slots[head[1]].spec;
        const auto &o2 = st.slots[head[2]].spec;
        const auto &o3 = st.slots[head[3]].spec;
        if (!vk_is_right_scalar(o1, HE_MUL, n) || o1.a != head[0] || !st.is_external(o1.b, i) ||
            !vk_is_right_scalar(o2, HE_MUL, n) || !st.is_external(o2.a, i) || !st.is_external(o2.b, i) ||
            !vk_is_flat(o3, HE_ADD, n) || o3.a != head[2] || o3.b != head[1]) {
            return false;
        }
        const uint64_t sq_in = o2.a, sq_out = head[3];
        const uint64_t alpha_slot = o2.b, oma_slot = o1.b;
        std::vector<uint64_t> dead_slots = {head[0], head[1], head[2]};

        uint64_t cur = st.next_op(head[3] + 1);
        if (cur >= st.count) return false;

        bool centered = false;
        uint64_t gavg_in = 0, gavg_out = 0, floor_slot = 0, var_slot = sq_out;
        if (vk_is_right_scalar(st.slots[cur].spec, HE_MUL, n) &&
            st.slots[cur].spec.a == grad && st.slots[cur].spec.b == oma_slot) {
            uint64_t c[6];
            c[0] = cur;
            for (unsigned k = 1; k < 6; ++k) {
                c[k] = st.next_op(c[k - 1] + 1);
                if (c[k] >= st.count) return false;
            }
            if (!vk_is_right_scalar(st.slots[c[1]].spec, HE_MUL, n) ||
                !st.is_external(st.slots[c[1]].spec.a, i) ||
                st.slots[c[1]].spec.b != alpha_slot ||
                !vk_is_flat(st.slots[c[2]].spec, HE_ADD, n) ||
                st.slots[c[2]].spec.a != c[1] || st.slots[c[2]].spec.b != c[0] ||
                !vk_is_flat(st.slots[c[3]].spec, HE_SQUARE, n) ||
                st.slots[c[3]].spec.a != c[2] ||
                !vk_is_flat(st.slots[c[4]].spec, HE_SUB, n) ||
                st.slots[c[4]].spec.a != sq_out || st.slots[c[4]].spec.b != c[3] ||
                !vk_is_right_scalar(st.slots[c[5]].spec, HE_MAX, n) ||
                st.slots[c[5]].spec.a != c[4] || !st.is_external(st.slots[c[5]].spec.b, i)) {
                return false;
            }
            centered = true;
            gavg_in = st.slots[c[1]].spec.a;
            gavg_out = c[2];
            floor_slot = st.slots[c[5]].spec.b;
            var_slot = c[5];
            for (unsigned k : {0u, 1u, 3u, 4u, 5u}) dead_slots.push_back(c[k]);
            cur = st.next_op(c[5] + 1);
        }

        const uint64_t r_slot = cur;
        const uint64_t d_slot = r_slot < st.count ? st.next_op(r_slot + 1) : st.count;
        const uint64_t sd_slot = d_slot < st.count ? st.next_op(d_slot + 1) : st.count;
        if (sd_slot >= st.count) return false;
        if (!vk_is_flat(st.slots[r_slot].spec, HE_SQRT, n) || st.slots[r_slot].spec.a != var_slot ||
            !vk_is_right_scalar(st.slots[d_slot].spec, HE_ADD, n) || st.slots[d_slot].spec.a != r_slot ||
            !st.is_external(st.slots[d_slot].spec.b, i) ||
            !vk_is_flat(st.slots[sd_slot].spec, HE_DIV, n) ||
            st.slots[sd_slot].spec.a != grad || st.slots[sd_slot].spec.b != d_slot) {
            return false;
        }
        const uint64_t eps_slot = st.slots[d_slot].spec.b;
        dead_slots.push_back(r_slot);
        dead_slots.push_back(d_slot);
        dead_slots.push_back(sd_slot);

        cur = st.next_op(sd_slot + 1);
        if (cur >= st.count) return false;

        bool has_mom = false;
        uint64_t mom_in = 0, mom_out = 0, mom_slot = 0, dir_slot = sd_slot;
        const uint64_t m1 = st.next_op(cur + 1);
        if (m1 < st.count &&
            vk_is_right_scalar(st.slots[cur].spec, HE_MUL, n) &&
            st.is_external(st.slots[cur].spec.a, i) && st.is_external(st.slots[cur].spec.b, i) &&
            vk_is_flat(st.slots[m1].spec, HE_ADD, n) &&
            st.slots[m1].spec.a == cur && st.slots[m1].spec.b == sd_slot) {
            has_mom = true;
            mom_in = st.slots[cur].spec.a;
            mom_slot = st.slots[cur].spec.b;
            mom_out = m1;
            dir_slot = m1;
            dead_slots.push_back(cur);
            cur = st.next_op(m1 + 1);
        }

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, i, cur, n, dir_slot,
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

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[grad].raw(), refs[0]) ||
            !resolve_ref(st.slots[sq_in].raw(), refs[1]) ||
            !resolve_ref(st.slots[w_in].raw(), refs[4]) ||
            !resolve_ref(st.slots[sq_out].raw(), refs[5]) ||
            !resolve_ref(st.slots[w_out].raw(), refs[8])) {
            return false;
        }
        refs[2] = refs[1];
        refs[6] = refs[5];
        if (centered &&
            (!resolve_ref(st.slots[gavg_in].raw(), refs[2]) ||
             !resolve_ref(st.slots[gavg_out].raw(), refs[6]))) {
            return false;
        }
        refs[3] = refs[1];
        refs[7] = refs[5];
        if (has_mom &&
            (!resolve_ref(st.slots[mom_in].raw(), refs[3]) ||
             !resolve_ref(st.slots[mom_out].raw(), refs[7]))) {
            return false;
        }
        const uint64_t sc_slots[7] = {
            alpha_slot, oma_slot,
            centered ? floor_slot : lr_slot,
            eps_slot,
            has_mom ? mom_slot : lr_slot,
            lr_slot,
            has_wd ? wd_slot : lr_slot
        };
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 7, sb)) return false;

        refs[9] = make_raw_ref(rc.opt_scalars_buf);
        refs[10] = make_raw_ref(invalid_buf);
        refs[11] = refs[10];
        refs[12] = refs[10];

        for (uint64_t ds : dead_slots) st.elide_if_dead(ds, end_pos);
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (centered ? 1u : 0u) | (has_mom ? 2u : 0u) | (has_wd ? 4u : 0u) |
                            (st.consume_update_check(sq_out) ? 8u : 0u) |
                            ((centered && st.consume_update_check(gavg_out)) ? 16u : 0u) |
                            ((has_mom && st.consume_update_check(mom_out)) ? 32u : 0u) |
                            (st.consume_update_check(w_out) ? 64u : 0u);
        VkOpSpec sp{};
        sp.op = kOptRmsprop;
        sp.count = vk_u64(n);
        sp.aux = fl;
        sp.left[0] = vk_u64(sb);
        for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_optimizer, refs, sp, groups_1d(n), 1u, 1u);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_adagrad_step(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!vk_is_flat(s0, HE_SQUARE, n)) return false;

        uint64_t idx[5];
        idx[0] = i;
        for (unsigned k = 1; k < 5; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count) return false;
        }
        const uint64_t grad = s0.a;
        const auto &o1 = st.slots[idx[1]].spec;
        const auto &o2 = st.slots[idx[2]].spec;
        const auto &o3 = st.slots[idx[3]].spec;
        const auto &o4 = st.slots[idx[4]].spec;
        const bool head_ok =
            vk_is_flat(o1, HE_ADD, n) && st.is_external(o1.a, i) && o1.b == idx[0] &&
            vk_is_flat(o2, HE_SQRT, n) && o2.a == idx[1] &&
            vk_is_right_scalar(o3, HE_ADD, n) && o3.a == idx[2] && st.is_external(o3.b, i) &&
            vk_is_flat(o4, HE_DIV, n) && o4.a == grad && o4.b == idx[3];
        if (!head_ok) return false;

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, i, st.next_op(idx[4] + 1), n, idx[4],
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

        VkBufRef refs[13]{};
        if (!resolve_ref(st.slots[grad].raw(), refs[0]) ||
            !resolve_ref(st.slots[o1.a].raw(), refs[1]) ||
            !resolve_ref(st.slots[w_in].raw(), refs[4]) ||
            !resolve_ref(st.slots[idx[1]].raw(), refs[5]) ||
            !resolve_ref(st.slots[w_out].raw(), refs[8])) {
            return false;
        }
        const uint64_t sc_slots[3] = {o3.b, lr_slot, has_wd ? wd_slot : lr_slot};
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 3, sb)) return false;

        refs[2] = refs[1];
        refs[3] = refs[1];
        refs[6] = refs[5];
        refs[7] = refs[5];
        refs[9] = make_raw_ref(rc.opt_scalars_buf);
        refs[10] = make_raw_ref(invalid_buf);
        refs[11] = refs[10];
        refs[12] = refs[10];

        for (unsigned k = 0; k < 5; ++k) {
            if (k != 1) st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (has_wd ? 1u : 0u) |
                            (st.consume_update_check(idx[1]) ? 2u : 0u) |
                            (st.consume_update_check(w_out) ? 4u : 0u);
        VkOpSpec sp{};
        sp.op = kOptAdagrad;
        sp.count = vk_u64(n);
        sp.aux = fl;
        sp.left[0] = vk_u64(sb);
        for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_optimizer, refs, sp, groups_1d(n), 1u, 1u);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_sgd_step(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!vk_is_right_scalar(s0, HE_MUL, s0.count)) return false;
        const uint64_t n = s0.count;
        const uint64_t k1 = st.next_op(i + 1);
        if (k1 >= st.count) return false;
        const auto &s1 = st.slots[k1].spec;

        auto dispatch_sgd = [&](uint64_t grad_s, uint64_t m_in_s, uint64_t w_in_s,
                                uint64_t m_out_s, uint64_t w_out_s, uint64_t beta_s,
                                uint64_t lr_s, uint64_t wd_s, bool has_mom, bool has_wd,
                                const uint64_t *elide_list, unsigned elide_n,
                                uint64_t end_pos) -> bool {
            VkBufRef refs[13]{};
            if (!resolve_ref(st.slots[grad_s].raw(), refs[0]) ||
                !resolve_ref(st.slots[w_in_s].raw(), refs[4]) ||
                !resolve_ref(st.slots[w_out_s].raw(), refs[8])) {
                return false;
            }
            refs[1] = refs[0];
            refs[5] = refs[8];
            if (has_mom &&
                (!resolve_ref(st.slots[m_in_s].raw(), refs[1]) ||
                 !resolve_ref(st.slots[m_out_s].raw(), refs[5]))) {
                return false;
            }
            const uint64_t sc_slots[3] = {
                has_mom ? beta_s : lr_s, lr_s, has_wd ? wd_s : lr_s
            };
            uint32_t sb = 0;
            if (!copy_opt_scalars(rc, st.slots, sc_slots, 3, sb)) return false;

            refs[2] = refs[1];
            refs[3] = refs[1];
            refs[6] = refs[5];
            refs[7] = refs[5];
            refs[9] = make_raw_ref(rc.opt_scalars_buf);
            refs[10] = make_raw_ref(invalid_buf);
            refs[11] = refs[10];
            refs[12] = refs[10];

            for (unsigned e = 0; e < elide_n; ++e) st.elide_if_dead(elide_list[e], end_pos);
            const uint32_t fl = (has_mom ? 1u : 0u) | (has_wd ? 2u : 0u) |
                                ((has_mom && st.consume_update_check(m_out_s)) ? 4u : 0u) |
                                (st.consume_update_check(w_out_s) ? 8u : 0u);
            VkOpSpec sp{};
            sp.op = kOptSgd;
            sp.count = vk_u64(n);
            sp.aux = fl;
            sp.left[0] = vk_u64(sb);
            for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

            err = record_fused_dispatch(rc, pipe_optimizer, refs, sp, groups_1d(n), 1u, 1u);
            i = end_pos + 1;
            return true;
        };

        if (vk_is_flat(s1, HE_SUB, n) && s1.b == i && st.is_external(s1.a, i) &&
            st.dead_after(i, k1)) {
            const uint64_t el[1] = {i};
            return dispatch_sgd(s0.a, 0, s1.a, 0, k1, 0, s0.b, 0, false, false, el, 1, k1);
        }

        const uint64_t k2 = st.next_op(k1 + 1);
        const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
        if (k3 >= st.count) return false;
        const auto &s2 = st.slots[k2].spec;
        const auto &s3 = st.slots[k3].spec;

        if (vk_is_flat(s1, HE_ADD, n) && s1.b == i && st.is_external(s1.a, i) &&
            vk_is_right_scalar(s2, HE_MUL, n) && s2.a == k1 && st.is_external(s2.b, i) &&
            vk_is_flat(s3, HE_SUB, n) && s3.a == s0.a && s3.b == k2 &&
            st.dead_after(i, k3) && st.dead_after(k1, k3) && st.dead_after(k2, k3)) {
            const uint64_t el[3] = {i, k1, k2};
            return dispatch_sgd(s1.a, 0, s0.a, 0, k3, 0, s2.b, s0.b, false, true, el, 3, k3);
        }

        if (vk_is_flat(s1, HE_ADD, n) && s1.a == i && st.is_external(s1.b, i) &&
            vk_is_right_scalar(s2, HE_MUL, n) && s2.a == k1 && st.is_external(s2.b, i) &&
            vk_is_flat(s3, HE_SUB, n) && s3.b == k2 && st.is_external(s3.a, i) &&
            st.dead_after(i, k3) && st.dead_after(k2, k3)) {
            const uint64_t el[2] = {i, k2};
            return dispatch_sgd(s1.b, s0.a, s3.a, k1, k3, s0.b, s2.b, 0, true, false, el, 2, k3);
        }

        const uint64_t k4 = st.next_op(k3 + 1);
        const uint64_t k5 = k4 < st.count ? st.next_op(k4 + 1) : st.count;
        if (k5 < st.count) {
            const auto &s4 = st.slots[k4].spec;
            const auto &s5 = st.slots[k5].spec;
            if (vk_is_flat(s1, HE_ADD, n) && s1.a == i && st.is_external(s1.b, i) &&
                vk_is_right_scalar(s2, HE_MUL, n) && st.is_external(s2.a, i) && st.is_external(s2.b, i) &&
                vk_is_flat(s3, HE_ADD, n) && s3.a == k1 && s3.b == k2 &&
                vk_is_right_scalar(s4, HE_MUL, n) && s4.a == k3 && st.is_external(s4.b, i) &&
                vk_is_flat(s5, HE_SUB, n) && s5.a == s2.a && s5.b == k4 &&
                st.dead_after(i, k5) && st.dead_after(k2, k5) &&
                st.dead_after(k3, k5) && st.dead_after(k4, k5)) {
                const uint64_t el[4] = {i, k2, k3, k4};
                return dispatch_sgd(s1.b, s0.a, s2.a, k1, k5, s0.b, s4.b, s2.b, true, true, el, 4, k5);
            }
        }
        return false;
    }

    // --- Schedule analysis, command-buffer cache replay, and execution ---

    void record_forward_mask(uint64_t count, uint8_t phase, const std::vector<uint8_t> &mask) {
        for (auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                fm.elided = mask;
                return;
            }
        }
        forward_masks.push_back(VkForwardMask{count, phase, mask});
    }

    bool slot_elided(uint64_t count, uint8_t phase, uint64_t slot_id) const {
        if (pool_active) return false;
        for (const auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                return slot_id < fm.elided.size() && fm.elided[slot_id] != 0;
            }
        }
        return false;
    }

    int prepare_scratch_for(const Slot *slots, uint64_t count,
                            bool &has_typed_out, bool &has_custom_out) {
        has_typed_out = (storage_dtype != HE_DTYPE_F32);
        has_custom_out = false;
        size_t max_tmp = 0;
        for (uint64_t j = 0; j < count; ++j) {
            if (slots[j].dtype != HE_DTYPE_F32) has_typed_out = true;
            const auto &s = slots[j].spec;
            if (s.op == HE_CUSTOM) has_custom_out = true;
            if (has_typed_out && s.op != HE_LEAF && s.op < HE_CAST &&
                s.op != HE_COPY && s.op != HE_MATMUL) {
                if (s.count > max_tmp) max_tmp = static_cast<size_t>(s.count);
                if (has_a_operand(s) && slots[s.a].spec.count > max_tmp)
                    max_tmp = static_cast<size_t>(slots[s.a].spec.count);
                if (has_b_operand(s) && slots[s.b].spec.count > max_tmp)
                    max_tmp = static_cast<size_t>(slots[s.b].spec.count);
                if (has_c_operand(s) && slots[s.c].spec.count > max_tmp)
                    max_tmp = static_cast<size_t>(slots[s.c].spec.count);
            }
        }
        if (max_tmp > 0) HE_TRY(ensure_f32_tmp(max_tmp));
        return HE_OK;
    }

    VkCmdCacheEntry *find_cmd_cache(ReplayKey key) {
        for (size_t i = 0; i < kVkMaxCmdCacheEntries; ++i) {
            if (cmd_cache[i].state != 0 && cmd_cache[i].key == key) return &cmd_cache[i];
        }
        return nullptr;
    }

    VkCmdCacheEntry *alloc_cmd_cache_slot(ReplayKey key) {
        size_t victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < kVkMaxCmdCacheEntries; ++i) {
            if (cmd_cache[i].state == 0) {
                victim = i;
                break;
            }
            if (cmd_cache[i].last_use < oldest) {
                oldest = cmd_cache[i].last_use;
                victim = i;
            }
        }
        destroy_cmd_cache_entry(cmd_cache[victim]);
        cmd_cache[victim].key = key;
        cmd_cache[victim].last_use = ++cmd_cache_tick;
        return &cmd_cache[victim];
    }

    template <class Fn>
    int replay(ReplayKey key, Fn &&fn) {
        VkCmdCacheEntry *entry = find_cmd_cache(key);
        if (entry && entry->state == 1) {
            HE_TRY(sync());
            entry->last_use = ++cmd_cache_tick;
            if (!key.training && !entry->elided_mask.empty()) {
                record_forward_mask(key.index, key.phase, entry->elided_mask);
            }
            return submit_cb(entry->cb);
        }
        const ReplayKey *prev_key = active_replay_key;
        active_replay_key = (entry && entry->state == 2) ? nullptr : &key;
        const int rc = fn();
        active_replay_key = prev_key;
        return rc;
    }

    int record_schedule_body(VkRecordCtx &rc, const Slot *slots, uint64_t count,
                             bool training, bool elide_dead, bool has_typed,
                             const Update *updates, size_t changes, uint64_t objective,
                             std::vector<uint8_t> &out_elided_mask) {
        const bool allow_full_fusion = !pool_active && !has_typed && elide_dead && supports_fused;
        const bool allow_flash = !pool_active && elide_dead && supports_flash;

        VkScheduleState st(slots, count, training, elide_dead, updates, changes, objective, allow_flash);

        if (training) {
            vkCmdFillBuffer(rc.cb, invalid_buf, 0, sizeof(uint32_t), 0u);
            emit_barrier(rc.cb);
        }

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF || st.elide_op[i]) {
                ++i;
                continue;
            }
            if (s.op == HE_CUSTOM) {
                // Flush GPU commands recorded so far, run host custom op, and reopen batch.
                HE_TRY(finish_and_submit_ctx(rc));
                HE_TRY(sync());
                HE_TRY(execute_custom_op(slots, i));
                HE_TRY(begin_transient_ctx(rc, static_cast<size_t>(count - i) * 5u + changes + 16u,
                                           static_cast<size_t>(count - i) * 16u + 256u));
                ++i;
                continue;
            }
            if (allow_flash) {
                int ferr = HE_OK;
                if (try_fuse_flash_attn(rc, st, i, ferr)) {
                    HE_TRY(ferr);
                    continue;
                }
            }
            if (allow_full_fusion) {
                int ferr = HE_OK;
                if (try_fuse_conv2d_implicit(rc, st, i, ferr) ||
                    try_fuse_layernorm_fwd(rc, st, i, ferr) ||
                    try_fuse_rmsnorm_fwd(rc, st, i, ferr) ||
                    try_fuse_scale_mask_softmax(rc, st, i, ferr) ||
                    try_fuse_softmax(rc, st, i, ferr) ||
                    try_fuse_adam_powers(rc, st, i, ferr) ||
                    try_fuse_adam_step(rc, st, i, ferr) ||
                    try_fuse_amsgrad_step(rc, st, i, ferr) ||
                    try_fuse_lion_step(rc, st, i, ferr) ||
                    try_fuse_rmsprop_step(rc, st, i, ferr) ||
                    try_fuse_adagrad_step(rc, st, i, ferr) ||
                    try_fuse_sgd_step(rc, st, i, ferr)) {
                    HE_TRY(ferr);
                    continue;
                }
            }
            HE_TRY(encode_slot(rc, slots, i));
            ++i;
        }

        if (!training && elide_dead) {
            out_elided_mask = std::move(st.elided_slots);
        }

        if (training) {
            const VkBufRef inv_r = make_raw_ref(invalid_buf);
            const VkBufRef val_r = make_raw_ref(val_buf);
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (st.checked[src] || !is_float_dtype(slots[src].dtype)) continue;
                VkBufRef rs{};
                if (!resolve_ref(slots[src].raw(), rs)) return HE_INVALID;
                VkOpSpec fp{};
                fp.op = 0u;
                fp.b_dtype = slots[src].dtype;
                fp.count = vk_u64(slots[src].spec.count);
                fp.b_off = vk_u64(rs.sub_off);
                fp.out_off = vk_u64(0u);
                HE_TRY(record_std_dispatch(rc, pipe_validate, inv_r, rs, rs, inv_r,
                                           fp, groups_1d(slots[src].spec.count), 1u, 1u));
            }
            VkBufRef ro{};
            if (!resolve_ref(slots[objective].raw(), ro)) return HE_INVALID;
            VkOpSpec pp{};
            pp.op = 1u;
            pp.b_dtype = slots[objective].dtype;
            pp.a_off = vk_u64(0u);
            pp.b_off = vk_u64(ro.sub_off);
            pp.out_off = vk_u64(0u);
            HE_TRY(record_std_dispatch(rc, pipe_validate, inv_r, ro, ro, val_r, pp, 1u, 1u, 1u));
        }
        return HE_OK;
    }

    int execute_schedule(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                         const Update *updates, size_t changes, uint64_t objective,
                         uint8_t fwd_phase) {
        bool has_typed = false, has_custom = false;
        HE_TRY(prepare_scratch_for(slots, count, has_typed, has_custom));

        const size_t max_dispatches = static_cast<size_t>(count) * 5u + changes + 16u;
        const size_t max_opt_scalars = static_cast<size_t>(count) * 16u + 256u;

        // Reusable VkCommandBuffer cache path when invoked via replay() and schedule has no HE_CUSTOM.
        if (active_replay_key != nullptr && !has_custom) {
            HE_TRY(sync());
            const ReplayKey key = *active_replay_key;
            VkCmdCacheEntry *entry = alloc_cmd_cache_slot(key);

            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = cmd_pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(device, &cbai, &entry->cb) != VK_SUCCESS ||
                grow_descriptor_pool(entry->desc_pools) != HE_OK ||
                alloc_params_buffer(max_dispatches, entry->params_buf, entry->params_mem,
                                    entry->params_mapped, entry->params_cap) != HE_OK ||
                alloc_opt_scalars_buffer(max_opt_scalars, entry->opt_scalars_buf,
                                         entry->opt_scalars_mem, entry->opt_scalars_cap) != HE_OK) {
                destroy_cmd_cache_entry(*entry);
                entry->key = key;
                entry->state = 2; // Disabled
                goto eager_fallback;
            }

            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = 0; // Reusable across unlimited sequential submissions!
            if (vkBeginCommandBuffer(entry->cb, &bi) != VK_SUCCESS) {
                destroy_cmd_cache_entry(*entry);
                entry->key = key;
                entry->state = 2;
                goto eager_fallback;
            }

            VkRecordCtx rc{};
            rc.cb = entry->cb;
            rc.desc_pools = &entry->desc_pools;
            rc.params_buf = entry->params_buf;
            rc.params_mapped = entry->params_mapped;
            rc.params_cap = entry->params_cap;
            rc.opt_scalars_buf = entry->opt_scalars_buf;
            rc.opt_scalars_cap = entry->opt_scalars_cap;
            rc.is_cached = true;

            const int rec_rc = record_schedule_body(
                rc, slots, count, training, elide_dead, has_typed,
                updates, changes, objective, entry->elided_mask);
            if (rec_rc != HE_OK || vkEndCommandBuffer(entry->cb) != VK_SUCCESS) {
                destroy_cmd_cache_entry(*entry);
                if (rec_rc != HE_OK) return rec_rc;
                entry->key = key;
                entry->state = 2;
                goto eager_fallback;
            }

            entry->state = 1; // Recorded
            if (!training && elide_dead) {
                record_forward_mask(count, fwd_phase, entry->elided_mask);
            }
            return submit_cb(entry->cb);
        }

    eager_fallback:
        VkRecordCtx rc{};
        HE_TRY(begin_transient_ctx(rc, max_dispatches, max_opt_scalars));
        std::vector<uint8_t> elided_mask;
        HE_TRY(record_schedule_body(rc, slots, count, training, elide_dead, has_typed,
                                    updates, changes, objective, elided_mask));
        if (!training && elide_dead) {
            record_forward_mask(count, fwd_phase, elided_mask);
        }
        return finish_and_submit_ctx(rc);
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t phase) {
        return execute_schedule(slots, count, false, true, nullptr, 0, 0, phase);
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_schedule(slots, count, false, false, nullptr, 0, 0, 0);
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        return execute_schedule(slots, size, true, true, updates, changes, objective, 0);
    }

    int finish_validation(float *loss) {
        HE_TRY(sync());
        const uint32_t failed = val_mapped[0];
        const uint32_t loss_bits = val_mapped[1];
        std::memcpy(loss, &loss_bits, sizeof(float));
        return failed != 0u ? HE_NONFINITE : HE_OK;
    }

    int begin_profile(const Slot *slots, uint64_t count) {
        bool has_typed = false, has_custom = false;
        HE_TRY(sync());
        return prepare_scratch_for(slots, count, has_typed, has_custom);
    }

    int profile_step(const Slot *slots, uint64_t idx, const HemeSpec &s,
                     const float *, const float *, const float *, float *,
                     uint64_t *elapsed_ns) {
        if (s.op == HE_CUSTOM) {
            const auto t0 = std::chrono::steady_clock::now();
            HE_TRY(execute_custom_op(slots, idx));
            const auto t1 = std::chrono::steady_clock::now();
            *elapsed_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            return HE_OK;
        }
        VkRecordCtx rc{};
        HE_TRY(begin_transient_ctx(rc, 16u, 64u));
        const bool use_ts = (query_pool != VK_NULL_HANDLE);
        if (use_ts) {
            vkCmdResetQueryPool(rc.cb, query_pool, 0, 2);
            vkCmdWriteTimestamp(rc.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
        }
        HE_TRY(encode_slot(rc, slots, idx));
        if (use_ts) {
            vkCmdWriteTimestamp(rc.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
        }
        const auto t0 = std::chrono::steady_clock::now();
        HE_TRY(finish_and_submit_ctx(rc));
        HE_TRY(sync());
        const auto t1 = std::chrono::steady_clock::now();

        uint64_t ns = 0;
        if (use_ts) {
            uint64_t ts[2]{0, 0};
            const VkResult qr = vkGetQueryPoolResults(
                device, query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (qr == VK_SUCCESS) {
                const uint64_t mask = timestamp_valid_bits >= 64u
                                          ? ~uint64_t(0)
                                          : ((uint64_t(1) << timestamp_valid_bits) - 1u);
                const uint64_t delta = (ts[1] - ts[0]) & mask;
                const double gpu_ns = static_cast<double>(delta) * static_cast<double>(timestamp_period);
                if (gpu_ns > 0.0) ns = static_cast<uint64_t>(gpu_ns + 0.5);
            }
        }
        if (ns == 0) {
            ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        }
        *elapsed_ns = ns;
        return HE_OK;
    }

    // --- Local & Multi-Rank Collectives (thread-safe host-staged over Vulkan buffers) ---

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return vk_comm_registry().create_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        std::shared_ptr<VkCommGroup> grp;
        HE_TRY(vk_comm_registry().join(world_size, rank, unique_id, id_len, grp));
        auto *c = new (std::nothrow) VkComm{std::move(grp), world_size, rank};
        if (!c) return HE_ALLOC;
        *comm_out = c;
        return HE_OK;
    }

    static int comm_destroy(void *comm) {
        auto *c = static_cast<VkComm *>(comm);
        if (c) {
            if (c->group) vk_comm_registry().leave(c->group, c->rank);
            delete c;
        }
        return HE_OK;
    }

    static int allreduce_mean(Vulkan **runtimes, float **buffers, size_t world_size, uint64_t count) {
        if (!runtimes || !buffers || world_size == 0) return HE_INVALID;
        if (world_size == 1) return HE_OK;
        std::vector<void *> raw(world_size);
        for (size_t r = 0; r < world_size; ++r) raw[r] = static_cast<void *>(buffers[r]);
        const uint32_t dt = HE_DTYPE_F32;
        return collective_allreduce(nullptr, runtimes, raw.data(), &count, &dt,
                                    world_size, 1, HE_REDUCE_OP_MEAN);
    }

    static int collective_allreduce(void *comm, Vulkan **runtimes, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        std::vector<uint64_t> byte_sizes(slot_count);
        for (size_t s = 0; s < slot_count; ++s) {
            if (!is_scalar_dtype(dtypes[s]) || !dtype_byte_size(dtypes[s], counts[s], byte_sizes[s])) {
                return HE_INVALID;
            }
        }
        if (comm != nullptr) {
            auto *vc = static_cast<VkComm *>(comm);
            Vulkan *rt = runtimes[0];
            std::vector<std::vector<uint8_t>> host_slots(slot_count);
            std::vector<void *> my_ptrs(slot_count);
            for (size_t s = 0; s < slot_count; ++s) {
                host_slots[s].resize(static_cast<size_t>(byte_sizes[s]));
                if (!host_slots[s].empty()) {
                    HE_TRY(rt->read_bytes(buffers[s], host_slots[s].data(), host_slots[s].size()));
                }
                my_ptrs[s] = host_slots[s].data();
            }
            const int rrc = vc->group->rendezvous(
                vc->rank, std::move(my_ptrs), nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(vc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t s = 0; s < slot_count; ++s) {
                        for (size_t r = 0; r < ws; ++r) {
                            if (all_sends[r].size() != slot_count) return HE_INVALID;
                            per_rank[r] = all_sends[r][s];
                        }
                        HE_TRY(vk_reduce_host_in_place(per_rank.data(), ws, counts[s],
                                                       dtypes[s], reduce_op));
                    }
                    return HE_OK;
                });
            HE_TRY(rrc);
            for (size_t s = 0; s < slot_count; ++s) {
                if (!host_slots[s].empty()) {
                    HE_TRY(rt->write_bytes(buffers[s], host_slots[s].data(), host_slots[s].size()));
                }
            }
            return HE_OK;
        }

        // Local multi-context collective.
        std::vector<std::vector<uint8_t>> staged(world_size * slot_count);
        for (size_t r = 0; r < world_size; ++r) {
            for (size_t s = 0; s < slot_count; ++s) {
                auto &vec = staged[r * slot_count + s];
                vec.resize(static_cast<size_t>(byte_sizes[s]));
                if (!vec.empty()) {
                    HE_TRY(runtimes[r]->read_bytes(buffers[r * slot_count + s], vec.data(), vec.size()));
                }
            }
        }
        std::vector<void *> per_rank(world_size);
        for (size_t s = 0; s < slot_count; ++s) {
            for (size_t r = 0; r < world_size; ++r) {
                per_rank[r] = staged[r * slot_count + s].data();
            }
            HE_TRY(vk_reduce_host_in_place(per_rank.data(), world_size, counts[s],
                                           dtypes[s], reduce_op));
        }
        for (size_t r = 0; r < world_size; ++r) {
            for (size_t s = 0; s < slot_count; ++s) {
                const auto &vec = staged[r * slot_count + s];
                if (!vec.empty()) {
                    HE_TRY(runtimes[r]->write_bytes(buffers[r * slot_count + s], vec.data(), vec.size()));
                }
            }
        }
        return HE_OK;
    }

    static int collective_broadcast(void *comm, Vulkan **runtimes, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *vc = static_cast<VkComm *>(comm);
            if (root < 0 || root >= vc->world_size) return HE_INVALID;
            Vulkan *rt = runtimes[0];
            std::vector<uint8_t> host_buf(static_cast<size_t>(bytes));
            if (vc->rank == root && !host_buf.empty()) {
                HE_TRY(rt->read_bytes(buffers[0], host_buf.data(), host_buf.size()));
            }
            const int rrc = vc->group->rendezvous(
                vc->rank, {host_buf.data()}, nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(vc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t r = 0; r < ws; ++r) per_rank[r] = all_sends[r][0];
                    return vk_broadcast_host(per_rank.data(), ws, count, dtype, root);
                });
            HE_TRY(rrc);
            if (vc->rank != root && !host_buf.empty()) {
                HE_TRY(rt->write_bytes(buffers[0], host_buf.data(), host_buf.size()));
            }
            return HE_OK;
        }
        if (root < 0 || static_cast<size_t>(root) >= world_size) return HE_INVALID;
        std::vector<uint8_t> root_buf(static_cast<size_t>(bytes));
        if (!root_buf.empty()) {
            HE_TRY(runtimes[static_cast<size_t>(root)]->read_bytes(
                buffers[static_cast<size_t>(root)], root_buf.data(), root_buf.size()));
            for (size_t r = 0; r < world_size; ++r) {
                if (static_cast<int32_t>(r) != root) {
                    HE_TRY(runtimes[r]->write_bytes(buffers[r], root_buf.data(), root_buf.size()));
                }
            }
        }
        return HE_OK;
    }

    static int collective_allgather(void *comm, Vulkan **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        uint64_t send_bytes = 0, recv_bytes = 0;
        if (!dtype_byte_size(dtype, send_count, send_bytes) ||
            !dtype_byte_size(dtype, recv_count, recv_bytes)) {
            return HE_INVALID;
        }
        if (comm != nullptr) {
            auto *vc = static_cast<VkComm *>(comm);
            if (recv_count != send_count * static_cast<uint64_t>(vc->world_size)) return HE_INVALID;
            Vulkan *rt = runtimes[0];
            std::vector<uint8_t> hs(static_cast<size_t>(send_bytes));
            std::vector<uint8_t> hr(static_cast<size_t>(recv_bytes));
            if (!hs.empty()) HE_TRY(rt->read_bytes(send_bufs[0], hs.data(), hs.size()));
            const int rrc = vc->group->rendezvous(
                vc->rank, {hs.data()}, hr.data(),
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &all_recvs) -> int {
                    const size_t ws = static_cast<size_t>(vc->world_size);
                    std::vector<void *> sb(ws);
                    for (size_t r = 0; r < ws; ++r) sb[r] = all_sends[r][0];
                    return vk_allgather_host(sb.data(), all_recvs.data(), ws, send_count, dtype);
                });
            HE_TRY(rrc);
            if (!hr.empty()) HE_TRY(rt->write_bytes(recv_bufs[0], hr.data(), hr.size()));
            return HE_OK;
        }
        std::vector<uint8_t> gathered(static_cast<size_t>(send_bytes * world_size));
        for (size_t r = 0; r < world_size; ++r) {
            if (send_bytes > 0) {
                HE_TRY(runtimes[r]->read_bytes(
                    send_bufs[r], gathered.data() + r * static_cast<size_t>(send_bytes),
                    static_cast<size_t>(send_bytes)));
            }
        }
        for (size_t r = 0; r < world_size; ++r) {
            if (!gathered.empty()) {
                HE_TRY(runtimes[r]->write_bytes(recv_bufs[r], gathered.data(), gathered.size()));
            }
        }
        return HE_OK;
    }

    static int collective_reduce_scatter(void *comm, Vulkan **runtimes, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        uint64_t send_bytes = 0, recv_bytes = 0;
        if (!is_scalar_dtype(dtype) ||
            !dtype_byte_size(dtype, send_count, send_bytes) ||
            !dtype_byte_size(dtype, recv_count, recv_bytes)) {
            return HE_INVALID;
        }
        if (comm != nullptr) {
            auto *vc = static_cast<VkComm *>(comm);
            if (send_count != recv_count * static_cast<uint64_t>(vc->world_size)) return HE_INVALID;
            Vulkan *rt = runtimes[0];
            std::vector<uint8_t> hs(static_cast<size_t>(send_bytes));
            std::vector<uint8_t> hr(static_cast<size_t>(recv_bytes));
            if (!hs.empty()) HE_TRY(rt->read_bytes(send_bufs[0], hs.data(), hs.size()));
            const int rrc = vc->group->rendezvous(
                vc->rank, {hs.data()}, hr.data(),
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &all_recvs) -> int {
                    const size_t ws = static_cast<size_t>(vc->world_size);
                    std::vector<void *> sb(ws);
                    for (size_t r = 0; r < ws; ++r) sb[r] = all_sends[r][0];
                    return vk_reduce_scatter_host(sb.data(), all_recvs.data(), ws, recv_count,
                                                  dtype, reduce_op);
                });
            HE_TRY(rrc);
            if (!hr.empty()) HE_TRY(rt->write_bytes(recv_bufs[0], hr.data(), hr.size()));
            return HE_OK;
        }
        std::vector<std::vector<uint8_t>> sends(world_size, std::vector<uint8_t>(static_cast<size_t>(send_bytes)));
        std::vector<std::vector<uint8_t>> recvs(world_size, std::vector<uint8_t>(static_cast<size_t>(recv_bytes)));
        std::vector<void *> sb(world_size), rb(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            if (!sends[r].empty()) HE_TRY(runtimes[r]->read_bytes(send_bufs[r], sends[r].data(), sends[r].size()));
            sb[r] = sends[r].data();
            rb[r] = recvs[r].data();
        }
        HE_TRY(vk_reduce_scatter_host(sb.data(), rb.data(), world_size, recv_count, dtype, reduce_op));
        for (size_t r = 0; r < world_size; ++r) {
            if (!recvs[r].empty()) HE_TRY(runtimes[r]->write_bytes(recv_bufs[r], recvs[r].data(), recvs[r].size()));
        }
        return HE_OK;
    }

    static int collective_alltoall(void *comm, Vulkan **runtimes, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, total_count, bytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *vc = static_cast<VkComm *>(comm);
            if ((total_count % static_cast<uint64_t>(vc->world_size)) != 0) return HE_INVALID;
            Vulkan *rt = runtimes[0];
            std::vector<uint8_t> hs(static_cast<size_t>(bytes));
            std::vector<uint8_t> hr(static_cast<size_t>(bytes));
            if (!hs.empty()) HE_TRY(rt->read_bytes(send_bufs[0], hs.data(), hs.size()));
            const int rrc = vc->group->rendezvous(
                vc->rank, {hs.data()}, hr.data(),
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &all_recvs) -> int {
                    const size_t ws = static_cast<size_t>(vc->world_size);
                    std::vector<void *> sb(ws);
                    for (size_t r = 0; r < ws; ++r) sb[r] = all_sends[r][0];
                    return vk_alltoall_host(sb.data(), all_recvs.data(), ws, total_count, dtype);
                });
            HE_TRY(rrc);
            if (!hr.empty()) HE_TRY(rt->write_bytes(recv_bufs[0], hr.data(), hr.size()));
            return HE_OK;
        }
        std::vector<std::vector<uint8_t>> sends(world_size, std::vector<uint8_t>(static_cast<size_t>(bytes)));
        std::vector<std::vector<uint8_t>> recvs(world_size, std::vector<uint8_t>(static_cast<size_t>(bytes)));
        std::vector<void *> sb(world_size), rb(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            if (!sends[r].empty()) HE_TRY(runtimes[r]->read_bytes(send_bufs[r], sends[r].data(), sends[r].size()));
            sb[r] = sends[r].data();
            rb[r] = recvs[r].data();
        }
        HE_TRY(vk_alltoall_host(sb.data(), rb.data(), world_size, total_count, dtype));
        for (size_t r = 0; r < world_size; ++r) {
            if (!recvs[r].empty()) HE_TRY(runtimes[r]->write_bytes(recv_bufs[r], recvs[r].data(), recvs[r].size()));
        }
        return HE_OK;
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *vc = static_cast<VkComm *>(comm);
        if (!vc || !vc->group || peer_rank < 0 || peer_rank >= vc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload(static_cast<size_t>(bytes));
        if (!payload.empty()) HE_TRY(read_bytes(buf, payload.data(), payload.size()));
        const size_t idx = static_cast<size_t>(vc->rank) * static_cast<size_t>(vc->world_size) +
                           static_cast<size_t>(peer_rank);
        {
            std::lock_guard<std::mutex> lock(vc->group->p2p_mu);
            vc->group->mailboxes[idx].push_back(std::move(payload));
        }
        vc->group->p2p_cv.notify_all();
        return HE_OK;
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *vc = static_cast<VkComm *>(comm);
        if (!vc || !vc->group || peer_rank < 0 || peer_rank >= vc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        const size_t idx = static_cast<size_t>(peer_rank) * static_cast<size_t>(vc->world_size) +
                           static_cast<size_t>(vc->rank);
        std::vector<uint8_t> payload;
        {
            std::unique_lock<std::mutex> lock(vc->group->p2p_mu);
            vc->group->p2p_cv.wait(lock, [&] { return !vc->group->mailboxes[idx].empty(); });
            payload = std::move(vc->group->mailboxes[idx].front());
            vc->group->mailboxes[idx].pop_front();
        }
        if (payload.size() != static_cast<size_t>(bytes)) return HE_INVALID;
        if (!payload.empty()) HE_TRY(write_bytes(buf, payload.data(), payload.size()));
        return HE_OK;
    }
};

} // namespace
} // namespace heme

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Vulkan>::api();
}
