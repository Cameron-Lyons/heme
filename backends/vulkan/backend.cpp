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

#include "../common/dlpack_util.hpp"
#include "../common/engine.hpp"
#include "../common/host_comm.hpp"
#include "../common/patterns.hpp"
#include "vk_ext_shaders.h"
#include "vulkan_shaders.inc"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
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
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if __has_include(<vulkan/vulkan.h>)
static inline VkBool32 vk_feat_f64(const VkPhysicalDeviceFeatures &f) { return f.shaderFloat64; }
static inline void vk_set_feat_f64(VkPhysicalDeviceFeatures &f, VkBool32 v) { f.shaderFloat64 = v; }
static inline VkBool32 vk_feat_i16(const VkPhysicalDeviceFeatures &f) { return f.shaderInt16; }
static inline void vk_set_feat_i16(VkPhysicalDeviceFeatures &f, VkBool32 v) { f.shaderInt16 = v; }
#else
static inline VkBool32 vk_feat_f64(const VkPhysicalDeviceFeatures &f) { return f.features[39]; }
static inline void vk_set_feat_f64(VkPhysicalDeviceFeatures &f, VkBool32 v) { f.features[39] = v; }
static inline VkBool32 vk_feat_i16(const VkPhysicalDeviceFeatures &f) { return f.features[41]; }
static inline void vk_set_feat_i16(VkPhysicalDeviceFeatures &f, VkBool32 v) { f.features[41] = v; }
#endif

namespace heme {
namespace {

constexpr uint32_t kVkWgSize = 256u;
constexpr uint32_t kVkDescPoolSets = 2048u;
constexpr uint32_t kVkFusedBindings = 14u; // bindings 0..12 data + 13 SpecBuf
constexpr uint32_t kVkStdBindings = 5u;    // bindings 0..3 data + 4 SpecBuf
constexpr size_t kVkMaxCmdCacheEntries = 32u;
constexpr uint64_t kVkChunkElems = 1ULL << 28; // 256M elems per chunk (1 GiB F32)
constexpr size_t kVkSlabBytes = 16u << 20;     // 16 MiB device slab for small/medium buffers
constexpr size_t kVkSlabMaxAlloc = 2u << 20;   // Sub-allocate buffers <= 2 MiB from slabs
constexpr size_t kVkReduceScratchBytes = 32u * 64u * sizeof(float); // 8 KiB split-reduce scratch

// Fused shader sub-opcodes mirroring common.glsl.
constexpr uint32_t kFusedLayerNormFwd = 1u;
constexpr uint32_t kFusedRmsNormFwd = 2u;
constexpr uint32_t kFusedSoftmax = 3u;
constexpr uint32_t kFusedConv2dImplicit = 4u;
constexpr uint32_t kFusedSwiGLU = 5u;
constexpr uint32_t kFusedBiasAct = 6u;
constexpr uint32_t kFusedResidualLayerNorm = 7u;
constexpr uint32_t kFusedResidualRmsNorm = 8u;
constexpr uint32_t kFusedLayerNormBwdDx = 9u;
constexpr uint32_t kFusedRmsNormBwdDx = 10u;
constexpr uint32_t kFusedSoftmaxBwd = 11u;
constexpr uint32_t kFusedTranspose = 12u;
constexpr uint32_t kFusedNormBwdDgb = 13u;
constexpr uint32_t kFusedCrossEntropyRows = 14u;
constexpr uint32_t kFusedBiasPermute0213 = 15u;
constexpr uint32_t kFusedMseFwdBwd = 16u;
constexpr uint32_t kFusedReluBwd = 17u;
constexpr uint32_t kFusedFlatPair = 18u;
constexpr uint32_t kOpExactInt = 97u;

// Reduce sub-modes mirroring common.glsl.
constexpr uint32_t kReduceModeRow = 0u;
constexpr uint32_t kReduceModePartial = 1u;
constexpr uint32_t kReduceModeFinish = 2u;
constexpr uint32_t kReduceModeColTiled = 3u;

constexpr uint32_t kOptAdamPowers = 1u;
constexpr uint32_t kOptAdam = 2u;
constexpr uint32_t kOptAmsgrad = 3u;
constexpr uint32_t kOptLion = 4u;
constexpr uint32_t kOptRmsprop = 5u;
constexpr uint32_t kOptAdagrad = 6u;
constexpr uint32_t kOptSgd = 7u;

inline uint32_t vk_gemm_act_code(uint64_t op) {
    switch (op) {
        case HE_RELU:    return 1u;
        case HE_GELU:    return 2u;
        case HE_SILU:    return 3u;
        case HE_TANH:    return 4u;
        case HE_SIGMOID: return 5u;
        default:         return 0u;
    }
}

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
    bool host_cached = false;
    bool is_slab = false;
};

struct VkSlabBlock {
    size_t off = 0;
    size_t size = 0;
};

struct VkSlab {
    const uint8_t *base = nullptr;
    size_t bytes = 0;
    std::vector<VkSlabBlock> free_list;
};

struct VkSlabAlloc {
    size_t slab_idx = 0;
    size_t off = 0;
    size_t size = 0;
};

struct VkBufRef {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize desc_off = 0;
    VkDeviceSize desc_range = VK_WHOLE_SIZE;
    VkDeviceSize buf_bytes = 0;
    uint32_t sub_off = 0;
    uint64_t total_byte_off = 0;
    uint64_t access_off = 0;
    uint64_t access_bytes = 0; // 0 => conservative whole-buffer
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

// --- Pattern predicates for Vulkan schedule fusion (shared via common/patterns.hpp) ---

inline bool vk_is_right_scalar(const HemeSpec &s, uint64_t op, uint64_t n) {
    return is_right_scalar_op(s, op, n);
}
inline bool vk_is_flat(const HemeSpec &s, uint64_t op, uint64_t n) {
    return is_flat_op(s, op, n);
}
inline bool vk_is_row_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    return is_row_bcast_2d(s, op, rows, cols, true);
}
inline bool vk_is_row_bcast_last(const HemeSpec &s, uint64_t op, uint64_t total, uint64_t cols) {
    if (s.op != op || s.count != total || cols == 0 || (total % cols) != 0) return false;
    const uint64_t rows = total / cols;
    if (vk_is_row_bcast_2d(s, op, rows, cols)) return true;
    if (s.rank < 2 || s.dims[s.rank - 1] != cols ||
        s.left[s.rank - 1] != 1 || s.right[s.rank - 1] != 1) {
        return false;
    }
    uint64_t stride = cols;
    for (uint64_t d = s.rank - 1; d-- > 0;) {
        if (s.right[d] != 0 || s.left[d] != stride) return false;
        stride *= s.dims[d];
    }
    return stride == total;
}
inline bool vk_is_col_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    return is_col_bcast_2d(s, op, rows, cols);
}
inline bool vk_match_transpose(const HemeSpec &s, uint64_t &b, uint64_t &r, uint64_t &c) {
    return match_transpose_spec(s, b, r, c);
}
inline bool vk_match_permute_0213(const HemeSpec &s, uint64_t &d0, uint64_t &d1,
                                  uint64_t &d2, uint64_t &d3) {
    return match_permute_0213_spec(s, d0, d1, d2, d3);
}
inline bool vk_match_gqa_repeat(const HemeSpec &s, uint64_t bq, uint64_t td,
                                uint64_t &kvb, uint64_t &grp) {
    return match_gqa_repeat_spec(s, bq, td, kvb, grp);
}
inline bool vk_is_paired_batch(const HemeSpec &s) { return is_paired_batch_spec(s); }

struct VkFlashAttnMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, scale_slot = 0, mask_slot = 0, out_slot = 0;
    uint64_t lse_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    bool interleaved = false;
    bool save_lse = false;
    std::vector<uint64_t> elided;
};

struct VkFlashAttnBwdMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, o_slot = 0, do_slot = 0;
    uint64_t scale_slot = 0, mask_slot = 0, lse_slot = 0, d_scratch_slot = 0;
    uint64_t dq_slot = 0, dk_slot = 0, dv_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    std::vector<uint64_t> elided;
};

struct VkScheduleState {
    const Slot *slots;
    uint64_t count;
    bool training;
    bool elide_dead;
    bool pool_active;
    uint64_t objective;

    std::vector<uint64_t> last_user;
    std::vector<uint32_t> use_count;
    std::vector<uint8_t> is_update_src;
    std::vector<uint8_t> checked;
    std::vector<uint8_t> elide_op;
    std::vector<uint8_t> elided_slots;
    std::vector<uint64_t> eff_a;
    std::vector<uint64_t> eff_b;
    std::vector<uint8_t> gemm_trans_a;
    std::vector<uint8_t> gemm_trans_b;
    std::vector<int> flash_match_idx;
    std::vector<VkFlashAttnMatch> flash_matches;
    std::vector<int> flash_bwd_match_idx;
    std::vector<VkFlashAttnBwdMatch> flash_bwd_matches;

    static bool slot_ranges_overlap(const Slot &a, const Slot &b) {
        const auto a_lo = reinterpret_cast<uintptr_t>(a.raw());
        const auto b_lo = reinterpret_cast<uintptr_t>(b.raw());
        const uint64_t a_sz = a.byte_size ? a.byte_size : a.spec.count * sizeof(float);
        const uint64_t b_sz = b.byte_size ? b.byte_size : b.spec.count * sizeof(float);
        if (a_sz == 0 || b_sz == 0) return false;
        return a_lo < b_lo + b_sz && b_lo < a_lo + a_sz;
    }

    bool pool_fusion_safe(const std::vector<uint64_t> &reads,
                          const std::vector<uint64_t> &writes) const {
        if (!pool_active) return true;
        for (size_t wi = 0; wi < writes.size(); ++wi) {
            const uint64_t w = writes[wi];
            if (w >= count) continue;
            for (uint64_t r : reads) {
                if (r < count && r != w && slot_ranges_overlap(slots[w], slots[r])) return false;
            }
            for (size_t wj = wi + 1; wj < writes.size(); ++wj) {
                const uint64_t w2 = writes[wj];
                if (w2 < count && w2 != w && slot_ranges_overlap(slots[w], slots[w2])) return false;
            }
        }
        return true;
    }

    VkScheduleState(const Slot *slots_, uint64_t count_, bool training_, bool elide_dead_,
                    const Update *updates, size_t changes, uint64_t objective_,
                    bool allow_flash, bool allow_gemm_trans, bool pool_active_ = false)
        : slots(slots_), count(count_), training(training_), elide_dead(elide_dead_),
          pool_active(pool_active_), objective(objective_), last_user(count_, 0),
          use_count(count_, 0), is_update_src(count_, 0), checked(count_, 0),
          elide_op(count_, 0), elided_slots(count_, 0), eff_a(count_, 0), eff_b(count_, 0),
          gemm_trans_a(count_, 0), gemm_trans_b(count_, 0), flash_match_idx(count_, -1),
          flash_bwd_match_idx(count_, -1) {
        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                if (updates[u].source < count) is_update_src[updates[u].source] = 1;
            }
        }
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            eff_a[j] = sp.a;
            eff_b[j] = sp.b;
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

        std::vector<uint8_t> in_flash(count_, 0);
        auto can_elide = [&](uint64_t j) -> bool {
            return use_count[j] > 0 && j + 1 < count;
        };

        // Pre-pass 1: match FlashAttention forward AND joint forward+backward blocks!
        if (allow_flash && elide_dead) {
            for (uint64_t i = 0; i < count; ++i) {
                if (elide_op[i]) continue;
                const auto &s_sc = slots[i].spec;
                if (s_sc.op != HE_MATMUL) continue;
                const uint64_t Dh = s_sc.inner;
                if (Dh == 0 || Dh > 256) continue;
                const uint64_t Tq = s_sc.rows, Tk = s_sc.cols;
                if (Tk < 16) continue;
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

                bool matched_fwd_only = false;
                if (!training && Tk >= 32) {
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
                    std::vector<uint64_t> reads = {q_in, k_in, v_in, scale_slot};
                    if (has_mask) reads.push_back(mask_slot);
                    if (dt_ok && dead_after(i, end_slot) && dead_after(n_sc, end_slot) &&
                        (!has_mask || dead_after(masked_slot, end_slot)) &&
                        dead_after(ls_slot, end_slot) && dead_after(exp_slot, end_slot) &&
                        pool_fusion_safe(reads, {out_slot})) {
                        VkFlashAttnMatch fm{};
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
                        fm.elided = {i, n_sc, ls_slot, exp_slot};
                        if (has_mask) fm.elided.push_back(masked_slot);
                        elide_op[kt_slot] = 1; elided_slots[kt_slot] = 1;
                        if (elide_gqa) {
                            elide_op[k_slot] = 1; elided_slots[k_slot] = 1;
                            elide_op[v_slot] = 1; elided_slots[v_slot] = 1;
                        }
                        if (interleaved) {
                            fm.elided.push_back(hd_slot);
                            elide_op[q_slot] = 1; elided_slots[q_slot] = 1;
                            elide_op[k_src] = 1; elided_slots[k_src] = 1;
                            elide_op[v_src] = 1; elided_slots[v_src] = 1;
                        }
                        for (uint64_t s_id = i; s_id <= end_slot; ++s_id) in_flash[s_id] = 1;
                        flash_match_idx[i] = static_cast<int>(flash_matches.size());
                        flash_matches.push_back(std::move(fm));
                        i = end_slot;
                        matched_fwd_only = true;
                    }
                }

                // Joint FlashAttention forward + backward matcher (training & autograd backward).
                const uint32_t bwd_dt = slots[q_slot].dtype;
                const bool bwd_dt_ok =
                    (bwd_dt == HE_DTYPE_F32 || bwd_dt == HE_DTYPE_F16 || bwd_dt == HE_DTYPE_BF16) &&
                    slots[k_slot].dtype == bwd_dt && slots[v_slot].dtype == bwd_dt &&
                    slots[hd_slot].dtype == bwd_dt && slots[scale_slot].dtype == HE_DTYPE_F32 &&
                    slots[ls_slot].byte_size >= batches * Tq * sizeof(float) &&
                    slots[i].byte_size >= batches * Tq * sizeof(float) &&
                    (!has_mask || slots[mask_slot].dtype == HE_DTYPE_F32 ||
                     slots[mask_slot].dtype == HE_DTYPE_F16 || slots[mask_slot].dtype == HE_DTYPE_BF16);
                if (!matched_fwd_only && bwd_dt_ok &&
                    dead_after(i, exp_slot) && dead_after(n_sc, exp_slot) &&
                    (!has_mask || dead_after(masked_slot, exp_slot)) &&
                    dead_after(ls_slot, exp_slot) && can_elide(exp_slot)) {
                    for (uint64_t b0 = next_op(hd_slot + 1); b0 < count; b0 = next_op(b0 + 1)) {
                        if (flash_bwd_match_idx[b0] >= 0) continue;
                        const auto &sp_b0 = slots[b0].spec;
                        if (sp_b0.op != HE_MATMUL || sp_b0.rows != Tq || sp_b0.cols != Tk ||
                            sp_b0.inner != Dh || sp_b0.count != s_sc.count ||
                            (batches != 1 && !vk_is_paired_batch(sp_b0))) continue;
                        // sp_b0.b must be transpose(v_slot)
                        const uint64_t vt_slot = sp_b0.b;
                        uint64_t vtb = 0, vtr = 0, vtc = 0;
                        if (vt_slot >= b0 || use_count[vt_slot] != 1 ||
                            !vk_match_transpose(slots[vt_slot].spec, vtb, vtr, vtc) ||
                            slots[vt_slot].spec.a != v_slot ||
                            !((vtb == 1 && batches == 1) || vtb == batches) ||
                            vtr != Dh || vtc != Tk) continue;
                        const uint64_t do_slot = sp_b0.a;
                        if (slots[do_slot].dtype != bwd_dt) continue;

                        uint64_t b[10];
                        b[0] = b0;
                        // Skip optional transpose ops between backward matmuls (pt_slot, qt_slot).
                        auto next_non_trans = [&](uint64_t pos, uint64_t &skipped_t) -> uint64_t {
                            skipped_t = UINT64_MAX;
                            uint64_t p = next_op(pos);
                            if (p < count) {
                                uint64_t tb0 = 0, tr0 = 0, tc0 = 0;
                                if (vk_match_transpose(slots[p].spec, tb0, tr0, tc0) &&
                                    use_count[p] == 1 && p + 1 < count) {
                                    skipped_t = p;
                                    p = next_op(p + 1);
                                }
                            }
                            return p;
                        };
                        uint64_t pt_slot = UINT64_MAX, qt_slot = UINT64_MAX, dummy_t = UINT64_MAX;
                        b[1] = next_non_trans(b[0] + 1, pt_slot);
                        if (b[1] >= count) continue;
                        bool seq_ok = true;
                        for (unsigned k = 2; k <= 7; ++k) {
                            b[k] = next_op(b[k - 1] + 1);
                            if (b[k] >= count) { seq_ok = false; break; }
                        }
                        if (!seq_ok) continue;
                        b[8] = next_non_trans(b[7] + 1, qt_slot);
                        b[9] = b[8] < count ? next_op(b[8] + 1) : count;
                        if (b[9] >= count) continue;
                        (void)dummy_t;

                        // b1: dV = probs^T @ dO
                        const auto &sp_b1 = slots[b[1]].spec;
                        uint64_t pt_src = sp_b1.a;
                        uint64_t ptb = 0, ptr = 0, ptc = 0;
                        if (sp_b1.op != HE_MATMUL || pt_src >= b[1] || use_count[pt_src] != 1 ||
                            !vk_match_transpose(slots[pt_src].spec, ptb, ptr, ptc) ||
                            slots[pt_src].spec.a != exp_slot || sp_b1.b != do_slot ||
                            slots[b[1]].dtype != bwd_dt ||
                            sp_b1.rows != Tk || sp_b1.inner != Tq || sp_b1.cols != Dh ||
                            sp_b1.count != batches * Tk * Dh ||
                            (batches != 1 && !vk_is_paired_batch(sp_b1))) continue;
                        // b2..b6: softmax bwd + scale
                        const auto &sp_b2 = slots[b[2]].spec;
                        if (!vk_is_flat(sp_b2, HE_MUL, s_sc.count) ||
                            !((sp_b2.a == b[0] && sp_b2.b == exp_slot) ||
                              (sp_b2.a == exp_slot && sp_b2.b == b[0]))) continue;
                        const auto &sp_b3 = slots[b[3]].spec;
                        if (sp_b3.op != HE_SUM || sp_b3.a != b[2] || sp_b3.inner != 1 ||
                            sp_b3.cols != Tk || sp_b3.count != batches * Tq) continue;
                        const auto &sp_b4 = slots[b[4]].spec;
                        const bool b4_ok =
                            ((batches * Tq == 1)
                                 ? vk_is_right_scalar(sp_b4, HE_MUL, s_sc.count)
                                 : vk_is_col_bcast_2d(sp_b4, HE_MUL, batches * Tq, Tk)) &&
                            sp_b4.a == exp_slot && sp_b4.b == b[3];
                        if (!b4_ok) continue;
                        const auto &sp_b5 = slots[b[5]].spec;
                        if (!vk_is_flat(sp_b5, HE_SUB, s_sc.count) || sp_b5.a != b[2] || sp_b5.b != b[4]) continue;
                        const auto &sp_b6 = slots[b[6]].spec;
                        if (!vk_is_right_scalar(sp_b6, HE_MUL, s_sc.count) ||
                            sp_b6.a != b[5] || sp_b6.b != scale_slot) continue;
                        // b7: dQ = d_scores @ K
                        const auto &sp_b7 = slots[b[7]].spec;
                        if (sp_b7.op != HE_MATMUL || sp_b7.a != b[6] || sp_b7.b != k_slot ||
                            slots[b[7]].dtype != bwd_dt ||
                            sp_b7.rows != Tq || sp_b7.inner != Tk || sp_b7.cols != Dh ||
                            sp_b7.count != batches * Tq * Dh ||
                            (batches != 1 && !vk_is_paired_batch(sp_b7))) continue;
                        // b8: d_kt = Q^T @ d_scores
                        const auto &sp_b8 = slots[b[8]].spec;
                        uint64_t qt_src = sp_b8.a;
                        uint64_t qtb = 0, qtr = 0, qtc = 0;
                        if (sp_b8.op != HE_MATMUL || qt_src >= b[8] || use_count[qt_src] != 1 ||
                            !vk_match_transpose(slots[qt_src].spec, qtb, qtr, qtc) ||
                            slots[qt_src].spec.a != q_slot || sp_b8.b != b[6] ||
                            sp_b8.rows != Dh || sp_b8.inner != Tq || sp_b8.cols != Tk ||
                            sp_b8.count != batches * Dh * Tk ||
                            (batches != 1 && !vk_is_paired_batch(sp_b8))) continue;
                        // b9: dK = transpose(d_kt)
                        uint64_t tb9 = 0, tr9 = 0, tc9 = 0;
                        if (!vk_match_transpose(slots[b[9]].spec, tb9, tr9, tc9) ||
                            slots[b[9]].dtype != bwd_dt || slots[b[9]].spec.a != b[8] ||
                            !((tb9 == 1 && batches == 1) || tb9 == batches) ||
                            tr9 != Tk || tc9 != Dh) continue;

                        if (use_count[exp_slot] != 4 || !dead_after(exp_slot, b[9])) continue;
                        if (!dead_after(b[0], b[9]) || !dead_after(b[2], b[9]) ||
                            !dead_after(b[3], b[9]) || !dead_after(b[4], b[9]) ||
                            !dead_after(b[5], b[9]) || !dead_after(b[6], b[9]) ||
                            !dead_after(b[8], b[9])) continue;

                        std::vector<uint64_t> fwd_r = {q_slot, k_slot, v_slot, scale_slot};
                        if (has_mask) fwd_r.push_back(mask_slot);
                        std::vector<uint64_t> bwd_r = {q_slot, k_slot, v_slot, hd_slot, do_slot, scale_slot, ls_slot};
                        if (has_mask) bwd_r.push_back(mask_slot);
                        if (!pool_fusion_safe(fwd_r, {hd_slot, ls_slot}) ||
                            !pool_fusion_safe(bwd_r, {b[7], b[9], b[1], i})) continue;

                        VkFlashAttnMatch fm{};
                        fm.end_slot = hd_slot;
                        fm.q_in = q_slot; fm.k_in = k_slot; fm.v_in = v_slot;
                        fm.scale_slot = scale_slot; fm.mask_slot = mask_slot;
                        fm.out_slot = hd_slot; fm.lse_slot = ls_slot;
                        fm.B = 1; fm.Hq = static_cast<uint32_t>(batches); fm.Hkv = fm.Hq;
                        fm.Tq = static_cast<uint32_t>(Tq); fm.Tk = static_cast<uint32_t>(Tk);
                        fm.Dh = static_cast<uint32_t>(Dh);
                        fm.mask_rows = static_cast<uint32_t>(mask_rows);
                        fm.has_mask = has_mask;
                        fm.interleaved = false;
                        fm.save_lse = true;
                        fm.elided = {i, n_sc, ls_slot, exp_slot};
                        if (has_mask) fm.elided.push_back(masked_slot);
                        elide_op[kt_slot] = 1; elided_slots[kt_slot] = 1;
                        elide_op[vt_slot] = 1; elided_slots[vt_slot] = 1;
                        elide_op[pt_src] = 1; elided_slots[pt_src] = 1;
                        elide_op[qt_src] = 1; elided_slots[qt_src] = 1;

                        VkFlashAttnBwdMatch bm{};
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
                        bm.elided = {b[0], b[2], b[3], b[4], b[5], b[6], b[8]};

                        for (uint64_t s_id = i; s_id <= hd_slot; ++s_id) in_flash[s_id] = 1;
                        for (uint64_t s_id = b[0]; s_id <= b[9]; ++s_id) in_flash[s_id] = 1;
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

        // Pre-pass 2: elide single-use 2D/3D transposes directly into HE_MATMUL (both fwd & bwd!).
        if (allow_gemm_trans && elide_dead) {
            auto gemm_dt_ok = [](uint32_t dt) {
                return dt == HE_DTYPE_F32 || dt == HE_DTYPE_F16 || dt == HE_DTYPE_BF16 ||
                       dt == HE_DTYPE_F8_E4M3 || dt == HE_DTYPE_F8_E5M2;
            };
            for (uint64_t m = 0; m < count; ++m) {
                if (elide_op[m] || in_flash[m]) continue;
                const auto &sp = slots[m].spec;
                if (sp.op != HE_MATMUL || sp.rows == 0 || sp.cols == 0 || sp.inner == 0) continue;
                // Keep Conv2d Unfold->Matmul pattern intact.
                if (sp.a < count && slots[sp.a].spec.op == HE_UNFOLD &&
                    slots[sp.a].spec.rank == 4 && sp.rank == 0) {
                    continue;
                }
                const uint64_t M = sp.rows, N = sp.cols, K = sp.inner;
                const uint64_t batches = sp.count / (M * N);
                if (batches == 0) continue;
                const BatchLayout bl = (batches > 1) ? batch_layout(sp) : BatchLayout::Paired;
                if (batches > 1 && bl == BatchLayout::Irregular) continue;

                auto try_elide_side = [&](uint64_t t_slot, uint64_t exp_r, uint64_t exp_c,
                                          uint64_t exp_b, uint64_t &eff_out, uint8_t &flag_out) {
                    if (t_slot >= m || elide_op[t_slot] || in_flash[t_slot]) return;
                    if (use_count[t_slot] != 1 || !dead_after(t_slot, m)) return;
                    uint64_t tb = 0, tr = 0, tc = 0;
                    if (!vk_match_transpose(slots[t_slot].spec, tb, tr, tc)) return;
                    if (slots[t_slot].spec.count != tb * tr * tc) return;
                    if (tb != exp_b || tr != exp_r || tc != exp_c) return;
                    const uint64_t src = slots[t_slot].spec.a;
                    if (slots[t_slot].dtype != slots[src].dtype || !gemm_dt_ok(slots[src].dtype)) {
                        return;
                    }
                    elide_op[t_slot] = 1;
                    elided_slots[t_slot] = 1;
                    eff_out = src;
                    flag_out = 1;
                };

                try_elide_side(sp.a, M, K, batches, eff_a[m], gemm_trans_a[m]);
                const uint64_t exp_b_batches =
                    (batches > 1 && bl == BatchLayout::SharedRight) ? 1u : batches;
                try_elide_side(sp.b, K, N, exp_b_batches, eff_b[m], gemm_trans_b[m]);
            }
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

using VkCommRegistry = HostCommRegistry<0x48454D45564B3034ULL>; // "HEMEVK04"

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
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    VkResult r = vkCreateInstance(&ci, nullptr, &out_inst);
    if (r != VK_SUCCESS) {
        app.apiVersion = VK_API_VERSION_1_1;
        r = vkCreateInstance(&ci, nullptr, &out_inst);
    }
    return r;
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

// --- Process-wide shared Vulkan instance, device, queue & compiled pipeline cache ---

struct VkSharedInstance {
    VkInstance instance = VK_NULL_HANDLE;
    std::vector<VkPhysicalDevice> compute_devs;

    ~VkSharedInstance() {
        if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
    }
};

struct VkSessionResources {
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBuffer xfer_cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> desc_pools;
    VkBuffer params_buf = VK_NULL_HANDLE;
    VkDeviceMemory params_mem = VK_NULL_HANDLE;
    VkOpSpec *params_mapped = nullptr;
    size_t params_cap = 0;
    VkBuffer opt_scalars_buf = VK_NULL_HANDLE;
    VkDeviceMemory opt_scalars_mem = VK_NULL_HANDLE;
    size_t opt_scalars_cap = 0;
    VkBuffer reduce_scratch_buf = VK_NULL_HANDLE;
    VkDeviceMemory reduce_scratch_mem = VK_NULL_HANDLE;
    VkBuffer invalid_buf = VK_NULL_HANDLE;
    VkDeviceMemory invalid_mem = VK_NULL_HANDLE;
    VkBuffer val_buf = VK_NULL_HANDLE;
    VkDeviceMemory val_mem = VK_NULL_HANDLE;
    uint32_t *val_mapped = nullptr;
    VkBufferEntry recycled_slab{};
};

struct VkSharedDevice {
    std::shared_ptr<VkSharedInstance> shared_inst;
    int32_t ordinal = 0;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::mutex queue_mu;
    std::mutex recycle_mu;
    std::vector<VkSessionResources> recycled_sessions;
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
    bool supports_16bit_storage = false;
    bool supports_coop_matrix = false;
    bool supports_f64 = false;
    bool supports_ext_mem_fd = false;
    uint32_t cm_M = 0, cm_N = 0, cm_K = 0, cm_wg_x = 32u;
    PFN_vkGetMemoryFdKHR pfn_get_memory_fd = nullptr;
    VkPhysicalDeviceMemoryProperties mem_props{};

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
    VkPipeline pipe_gemm_coopmat = VK_NULL_HANDLE;
    VkPipeline pipe_storage16 = VK_NULL_HANDLE;
    VkPipeline pipe_f64_ops = VK_NULL_HANDLE;

    VkDescriptorSetLayout fused_desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout fused_pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipe_fused = VK_NULL_HANDLE;
    VkPipeline pipe_attention = VK_NULL_HANDLE;
    VkPipeline pipe_attention_bwd = VK_NULL_HANDLE;
    VkPipeline pipe_optimizer = VK_NULL_HANDLE;

    void destroy_session_resources(VkSessionResources &sr) const {
        if (device == VK_NULL_HANDLE) return;
        if (sr.recycled_slab.buffer != VK_NULL_HANDLE) {
            if (sr.recycled_slab.mapped) vkUnmapMemory(device, sr.recycled_slab.memory);
#if HEME_VK_HAS_MMAP
            if (sr.recycled_slab.mmap_va && sr.recycled_slab.base) {
                munmap(const_cast<uint8_t *>(sr.recycled_slab.base), sr.recycled_slab.bytes);
            }
#endif
            vkDestroyBuffer(device, sr.recycled_slab.buffer, nullptr);
            vkFreeMemory(device, sr.recycled_slab.memory, nullptr);
            sr.recycled_slab = VkBufferEntry{};
        }
        if (sr.val_buf != VK_NULL_HANDLE) {
            if (sr.val_mapped) vkUnmapMemory(device, sr.val_mem);
            vkDestroyBuffer(device, sr.val_buf, nullptr);
            vkFreeMemory(device, sr.val_mem, nullptr);
        }
        if (sr.invalid_buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, sr.invalid_buf, nullptr);
            vkFreeMemory(device, sr.invalid_mem, nullptr);
        }
        if (sr.reduce_scratch_buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, sr.reduce_scratch_buf, nullptr);
            vkFreeMemory(device, sr.reduce_scratch_mem, nullptr);
        }
        if (sr.opt_scalars_buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, sr.opt_scalars_buf, nullptr);
            vkFreeMemory(device, sr.opt_scalars_mem, nullptr);
        }
        if (sr.params_buf != VK_NULL_HANDLE) {
            if (sr.params_mapped) vkUnmapMemory(device, sr.params_mem);
            vkDestroyBuffer(device, sr.params_buf, nullptr);
            vkFreeMemory(device, sr.params_mem, nullptr);
        }
        for (VkDescriptorPool p : sr.desc_pools) {
            if (p != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, p, nullptr);
        }
        sr.desc_pools.clear();
        if (sr.query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(device, sr.query_pool, nullptr);
        if (sr.fence != VK_NULL_HANDLE) vkDestroyFence(device, sr.fence, nullptr);
        if (sr.cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, sr.cmd_pool, nullptr);
    }

    ~VkSharedDevice() {
        if (device != VK_NULL_HANDLE) {
            (void)vkDeviceWaitIdle(device);
            for (auto &sr : recycled_sessions) destroy_session_resources(sr);
            recycled_sessions.clear();
            if (pipe_optimizer != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_optimizer, nullptr);
            if (pipe_attention_bwd != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_attention_bwd, nullptr);
            if (pipe_attention != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_attention, nullptr);
            if (pipe_fused != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_fused, nullptr);
            if (fused_pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, fused_pipe_layout, nullptr);
            if (fused_desc_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, fused_desc_layout, nullptr);
            if (pipe_f64_ops != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_f64_ops, nullptr);
            if (pipe_storage16 != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_storage16, nullptr);
            if (pipe_gemm_coopmat != VK_NULL_HANDLE) vkDestroyPipeline(device, pipe_gemm_coopmat, nullptr);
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
    }

    int create_ssbo_layout(uint32_t binding_count, VkDescriptorSetLayout &dsl_out,
                           VkPipelineLayout &pl_out) const {
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(uint32_t);
        std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
        for (uint32_t b = 0; b < binding_count; ++b) {
            bindings[b].binding = b;
            bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = binding_count;
        dslci.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl_out) != VK_SUCCESS) {
            return HE_DEVICE;
        }
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl_out;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        return vkCreatePipelineLayout(device, &plci, nullptr, &pl_out) == VK_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int create_compute_pipeline(VkPipelineLayout layout, const uint32_t *code, size_t code_bytes,
                                VkPipeline &out_pipe,
                                const VkSpecializationInfo *spec_info = nullptr) const {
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
        cpci.stage.pSpecializationInfo = spec_info;
        cpci.layout = layout;

        const VkResult r =
            vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &out_pipe);
        vkDestroyShaderModule(device, mod, nullptr);
        return r == VK_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int init(std::shared_ptr<VkSharedInstance> inst_in, int32_t ord) {
        shared_inst = std::move(inst_in);
        ordinal = ord;
        if (!shared_inst || ord < 0 ||
            static_cast<size_t>(ord) >= shared_inst->compute_devs.size()) {
            return HE_DEVICE;
        }
        phys = shared_inst->compute_devs[static_cast<size_t>(ord)];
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

        // Probe optional device extensions & hardware features (coopmat, 16bit_storage, f16/i8, f64, external_memory_fd).
        uint32_t ext_cnt = 0;
        std::vector<VkExtensionProperties> exts;
        if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0) {
            exts.resize(ext_cnt);
            if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, exts.data()) != VK_SUCCESS) {
                exts.clear();
            }
        }
        auto has_ext = [&](const char *name) -> bool {
            for (const auto &e : exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        };
        const bool ext_16bit = has_ext("VK_KHR_16bit_storage");
        const bool ext_f16i8 = has_ext("VK_KHR_shader_float16_int8");
        const bool ext_cm = has_ext("VK_KHR_cooperative_matrix");
        const bool ext_vmm = has_ext("VK_KHR_vulkan_memory_model");
        const bool ext_mem = has_ext("VK_KHR_external_memory");
        const bool ext_mem_fd = ext_mem && has_ext("VK_KHR_external_memory_fd");

        VkPhysicalDeviceFeatures base_feats{};
        vkGetPhysicalDeviceFeatures(phys, &base_feats);
        const bool can_f64 = (vk_feat_f64(base_feats) == VK_TRUE);
        const bool can_i16 = (vk_feat_i16(base_feats) == VK_TRUE);

        VkPhysicalDevice16BitStorageFeatures f16s{};
        f16s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
        f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{};
        fcm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        VkPhysicalDeviceVulkanMemoryModelFeatures fvmm{};
        fvmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        void **tail = &f2.pNext;
        if (ext_16bit) { *tail = &f16s; tail = &f16s.pNext; }
        if (ext_f16i8) { *tail = &f16i8; tail = &f16i8.pNext; }
        if (ext_cm) { *tail = &fcm; tail = &fcm.pNext; }
        if (ext_vmm || props.apiVersion >= VK_API_VERSION_1_3) { *tail = &fvmm; tail = &fvmm.pNext; }
        vkGetPhysicalDeviceFeatures2(phys, &f2);

        // Query subgroup size & cooperative matrix FP16xFP16+FP32->FP32 tile shape.
        uint32_t sg_size = 32u;
        {
            VkPhysicalDeviceSubgroupProperties sgp{};
            sgp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sgp;
            vkGetPhysicalDeviceProperties2(phys, &p2);
            if (sgp.subgroupSize >= 8u && sgp.subgroupSize <= 128u) sg_size = sgp.subgroupSize;
        }
        bool cm_shape_ok = false;
        if (ext_cm && fcm.cooperativeMatrix == VK_TRUE && f16s.storageBuffer16BitAccess == VK_TRUE &&
            f16i8.shaderFloat16 == VK_TRUE && fvmm.vulkanMemoryModel == VK_TRUE &&
            props.apiVersion >= VK_API_VERSION_1_3) {
            auto pfn_cm = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(shared_inst->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            if (pfn_cm) {
                uint32_t cm_cnt = 0;
                if (pfn_cm(phys, &cm_cnt, nullptr) == VK_SUCCESS && cm_cnt > 0) {
                    std::vector<VkCooperativeMatrixPropertiesKHR> cm_props(cm_cnt);
                    for (auto &c : cm_props) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    if (pfn_cm(phys, &cm_cnt, cm_props.data()) == VK_SUCCESS) {
                        for (const auto &c : cm_props) {
                            if (c.scope == VK_SCOPE_SUBGROUP_KHR &&
                                c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                c.MSize > 0 && c.MSize <= 16u &&
                                c.NSize > 0 && c.NSize <= 16u &&
                                c.KSize > 0 && c.KSize <= 16u) {
                                cm_M = c.MSize; cm_N = c.NSize; cm_K = c.KSize;
                                cm_wg_x = sg_size;
                                cm_shape_ok = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        std::vector<const char *> enabled_exts;
        if (ext_16bit && f16s.storageBuffer16BitAccess == VK_TRUE) enabled_exts.push_back("VK_KHR_16bit_storage");
        if (ext_f16i8 && f16i8.shaderFloat16 == VK_TRUE) enabled_exts.push_back("VK_KHR_shader_float16_int8");
        if (cm_shape_ok) enabled_exts.push_back("VK_KHR_cooperative_matrix");
        if (cm_shape_ok && ext_vmm) enabled_exts.push_back("VK_KHR_vulkan_memory_model");
        if (ext_mem_fd) {
            enabled_exts.push_back("VK_KHR_external_memory");
            enabled_exts.push_back("VK_KHR_external_memory_fd");
        }

        VkPhysicalDeviceFeatures enabled_base{};
        if (can_f64) vk_set_feat_f64(enabled_base, VK_TRUE);
        if (can_i16 && ext_16bit && f16s.storageBuffer16BitAccess == VK_TRUE) vk_set_feat_i16(enabled_base, VK_TRUE);

        VkPhysicalDevice16BitStorageFeatures en_16s{};
        en_16s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        en_16s.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceShaderFloat16Int8Features en_f16{};
        en_f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        en_f16.shaderFloat16 = VK_TRUE;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm{};
        en_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        en_cm.cooperativeMatrix = VK_TRUE;
        VkPhysicalDeviceVulkanMemoryModelFeatures en_vmm{};
        en_vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
        en_vmm.vulkanMemoryModel = VK_TRUE;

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
        dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();
        dci.pEnabledFeatures = &enabled_base;
        const void *pnext_head = nullptr;
        auto push_next = [&](auto &st_obj) {
            st_obj.pNext = const_cast<void *>(pnext_head);
            pnext_head = &st_obj;
        };
        if (ext_16bit && f16s.storageBuffer16BitAccess == VK_TRUE) push_next(en_16s);
        if (ext_f16i8 && f16i8.shaderFloat16 == VK_TRUE) push_next(en_f16);
        if (cm_shape_ok) {
            push_next(en_cm);
            push_next(en_vmm);
        }
        dci.pNext = pnext_head;

        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
            // Clean fallback to pure Vulkan 1.1 minimal device if any optional feature fails.
            dci.pNext = nullptr;
            dci.enabledExtensionCount = 0;
            dci.ppEnabledExtensionNames = nullptr;
            dci.pEnabledFeatures = nullptr;
            if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) return HE_DEVICE;
            supports_16bit_storage = false;
            supports_coop_matrix = false;
            supports_f64 = false;
            supports_ext_mem_fd = false;
        } else {
            supports_16bit_storage = (ext_16bit && can_i16 && f16s.storageBuffer16BitAccess == VK_TRUE);
            supports_coop_matrix = cm_shape_ok;
            supports_f64 = can_f64;
            supports_ext_mem_fd = ext_mem_fd;
        }
        vkGetDeviceQueue(device, queue_family, 0, &queue);
        if (supports_ext_mem_fd) {
            pfn_get_memory_fd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
                vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR"));
            if (!pfn_get_memory_fd) supports_ext_mem_fd = false;
        }

        HE_TRY(create_ssbo_layout(kVkStdBindings, desc_layout, pipe_layout));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_elementwise, kVkShader_elementwise_size, pipe_elementwise));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_structural, kVkShader_structural_size, pipe_structural));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_reduce, kVkShader_reduce_size, pipe_reduce));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_softmax, kVkShader_softmax_size, pipe_softmax));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_indexing, kVkShader_indexing_size, pipe_indexing));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_gemm, kVkShader_gemm_size, pipe_gemm));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_validate, kVkShader_validate_size, pipe_validate));
        HE_TRY(create_compute_pipeline(pipe_layout, kVkShader_v4_ops, kVkShader_v4_ops_size, pipe_v4_ops));

        if (supports_16bit_storage) {
            if (create_compute_pipeline(pipe_layout, kVkShader_storage16,
                                        kVkShader_storage16_size, pipe_storage16) != HE_OK) {
                pipe_storage16 = VK_NULL_HANDLE;
                supports_16bit_storage = false;
            }
        }
        if (supports_f64) {
            if (create_compute_pipeline(pipe_layout, kVkShader_f64_ops,
                                        kVkShader_f64_ops_size, pipe_f64_ops) != HE_OK) {
                pipe_f64_ops = VK_NULL_HANDLE;
                supports_f64 = false;
            }
        }
        if (supports_coop_matrix) {
            const uint32_t spec_vals[4] = {cm_M, cm_N, cm_K, cm_wg_x};
            const VkSpecializationMapEntry entries[4] = {
                {0u, 0u, sizeof(uint32_t)},
                {1u, 4u, sizeof(uint32_t)},
                {2u, 8u, sizeof(uint32_t)},
                {3u, 12u, sizeof(uint32_t)},
            };
            VkSpecializationInfo sinfo{};
            sinfo.mapEntryCount = 4u;
            sinfo.pMapEntries = entries;
            sinfo.dataSize = sizeof(spec_vals);
            sinfo.pData = spec_vals;
            if (create_compute_pipeline(pipe_layout, kVkShader_gemm_coopmat,
                                        kVkShader_gemm_coopmat_size,
                                        pipe_gemm_coopmat, &sinfo) != HE_OK) {
                pipe_gemm_coopmat = VK_NULL_HANDLE;
                supports_coop_matrix = false;
            }
        }

        if (supports_fused) {
            HE_TRY(create_ssbo_layout(kVkFusedBindings, fused_desc_layout, fused_pipe_layout));
            HE_TRY(create_compute_pipeline(fused_pipe_layout, kVkShader_fused, kVkShader_fused_size, pipe_fused));
            HE_TRY(create_compute_pipeline(fused_pipe_layout, kVkShader_optimizer, kVkShader_optimizer_size, pipe_optimizer));
            if (supports_flash) {
                HE_TRY(create_compute_pipeline(fused_pipe_layout, kVkShader_attention, kVkShader_attention_size, pipe_attention));
                HE_TRY(create_compute_pipeline(fused_pipe_layout, kVkShader_attention_bwd, kVkShader_attention_bwd_size, pipe_attention_bwd));
            }
        }
        return HE_OK;
    }
};

struct VkDeviceRegistry {
    std::mutex mu;
    std::shared_ptr<VkSharedInstance> inst;
    std::unordered_map<int32_t, std::shared_ptr<VkSharedDevice>> devices;

    static VkDeviceRegistry &get() {
        static VkDeviceRegistry reg;
        return reg;
    }

    std::shared_ptr<VkSharedInstance> get_instance_locked() {
        if (inst) return inst;
        auto si = std::make_shared<VkSharedInstance>();
        if (create_vk_instance(si->instance) != VK_SUCCESS) return nullptr;
        if (!enumerate_compute_devices(si->instance, si->compute_devs)) return nullptr;
        inst = std::move(si);
        return inst;
    }

    std::shared_ptr<VkSharedInstance> get_instance() {
        std::lock_guard<std::mutex> lock(mu);
        return get_instance_locked();
    }

    int get_device(int32_t ordinal, std::shared_ptr<VkSharedDevice> &out) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = devices.find(ordinal);
        if (it != devices.end() && it->second) {
            out = it->second;
            return HE_OK;
        }
        auto si = get_instance_locked();
        if (!si) return HE_DEVICE;
        auto sd = std::make_shared<VkSharedDevice>();
        const int rc = sd->init(si, ordinal);
        if (rc != HE_OK) return rc;
        devices[ordinal] = sd;
        out = std::move(sd);
        return HE_OK;
    }
};

// Stage-aware byte-range hazard entry for barrier elimination.
struct VkBufRange {
    VkBuffer buf = VK_NULL_HANDLE;
    uint64_t lo = 0;
    uint64_t hi = UINT64_MAX;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bool is_atomic = false;
};

inline bool vk_ranges_overlap(const VkBufRange &a, const VkBufRange &b) {
    return a.buf == b.buf && a.lo < b.hi && b.lo < a.hi;
}

struct VkOptScalarCacheEntry {
    uint64_t slots[16]{};
    unsigned n = 0;
    uint32_t base = 0;
};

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
    VkPipeline bound_pipe = VK_NULL_HANDLE;

    // Reusable scratch for exact stage-aware hazard tracking & optimizer scalar dedup.
    std::vector<VkBufRange> dirty_writes;
    std::vector<VkBufRange> dirty_reads;
    std::vector<VkOptScalarCacheEntry> opt_scalar_cache;

    void reset_tracking() {
        bound_pipe = VK_NULL_HANDLE;
        dirty_writes.clear();
        dirty_reads.clear();
        opt_scalar_cache.clear();
    }
};

struct VkCmdCacheEntry {
    ReplayKey key{};
    uint8_t state = 0; // 0=Empty, 1=Recorded, 2=Disabled
    uint64_t last_use = 0;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    // Segmented command buffers around device-mapped HE_CUSTOM ops (avoids tearing down cache!).
    std::vector<VkCommandBuffer> seg_cbs;
    std::vector<uint64_t> custom_slots;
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

// --- ABI v4.1 Async Streams, Events, Persistent Buffers, DLPack & External Memory IPC ---

struct VkUserEvent {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t seq = 0;
    uint64_t target_seq = 0;

    void prepare(uint64_t &t) {
        std::lock_guard<std::mutex> lk(mu);
        t = ++target_seq;
    }
    void signal(uint64_t t) {
        { std::lock_guard<std::mutex> lk(mu); if (t > seq) seq = t; }
        cv.notify_all();
    }
    void wait(uint64_t t) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return seq >= t; });
    }
    uint64_t latest() {
        std::lock_guard<std::mutex> lk(mu);
        return target_seq;
    }
};

struct VkUserStream {
    int32_t device = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable idle_cv;
    std::deque<std::function<int()>> queue;
    bool busy = false;
    bool stop = false;
    int last_err = HE_OK;
    std::thread worker;

    explicit VkUserStream(int32_t dev) : device(dev) {
        worker = std::thread([this] {
            for (;;) {
                std::function<int()> fn;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stop || !queue.empty(); });
                    if (stop && queue.empty()) return;
                    fn = std::move(queue.front());
                    queue.pop_front();
                    busy = true;
                }
                const int rc = fn();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (rc != HE_OK && last_err == HE_OK) last_err = rc;
                    busy = false;
                    if (queue.empty()) idle_cv.notify_all();
                }
            }
        });
    }

    ~VkUserStream() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    void enqueue(std::function<int()> task) {
        { std::lock_guard<std::mutex> lk(mu); queue.push_back(std::move(task)); }
        cv.notify_one();
    }

    int sync() {
        std::unique_lock<std::mutex> lk(mu);
        idle_cv.wait(lk, [&] { return queue.empty() && !busy; });
        const int rc = last_err;
        last_err = HE_OK;
        return rc;
    }
};

struct VkDeviceBufStorage;

struct VkPersistentBufRegistry {
    std::mutex mu;
    std::unordered_map<const uint8_t *, std::weak_ptr<VkDeviceBufStorage>> by_base;
    std::unordered_map<uint64_t, std::weak_ptr<VkDeviceBufStorage>> by_ipc;
    std::atomic<uint64_t> next_ipc_id{1};

    static VkPersistentBufRegistry &get() {
        static VkPersistentBufRegistry reg;
        return reg;
    }
};

struct VkDeviceBufStorage {
    std::shared_ptr<VkSharedDevice> shared;
    int32_t device_ordinal = 0;
    uint64_t count = 0;
    uint32_t dtype = HE_DTYPE_F32;
    uint64_t byte_size = 0;
    VkBufferEntry entry{};
    bool exportable_fd = false;
    uint64_t ipc_id = 0;
    DLManagedTensor *dl_owner = nullptr;

    ~VkDeviceBufStorage() {
        {
            auto &reg = VkPersistentBufRegistry::get();
            std::lock_guard<std::mutex> lk(reg.mu);
            if (entry.base) reg.by_base.erase(entry.base);
            if (ipc_id != 0) reg.by_ipc.erase(ipc_id);
        }
        if (dl_owner) {
            if (dl_owner->deleter) dl_owner->deleter(dl_owner);
            return;
        }
        if (shared && shared->device != VK_NULL_HANDLE) {
            if (entry.mapped) vkUnmapMemory(shared->device, entry.memory);
#if HEME_VK_HAS_MMAP
            if (entry.mmap_va && entry.base) munmap(const_cast<uint8_t *>(entry.base), entry.bytes);
#endif
            if (entry.buffer != VK_NULL_HANDLE) vkDestroyBuffer(shared->device, entry.buffer, nullptr);
            if (entry.memory != VK_NULL_HANDLE) vkFreeMemory(shared->device, entry.memory, nullptr);
        }
    }
};

struct VkDeviceBufHandle {
    std::shared_ptr<VkDeviceBufStorage> storage;
};

struct VkDlpackManager {
    std::shared_ptr<VkDeviceBufStorage> storage;
    int64_t shape[HEME_RANK]{};
    int64_t strides[HEME_RANK]{};
};

inline void vk_dlpack_deleter(DLManagedTensor *self) {
    if (!self) return;
    delete static_cast<VkDlpackManager *>(self->manager_ctx);
    delete self;
}

struct VkPinnedRegistry {
    struct Rec { size_t bytes = 0; bool locked = false; };
    std::mutex mu;
    std::unordered_map<void *, Rec> map;
    static VkPinnedRegistry &get() { static VkPinnedRegistry r; return r; }
};

struct Vulkan {
    static constexpr bool supports_typed_objective = true;

    std::shared_ptr<VkSharedDevice> shared;
    int32_t device_ordinal = 0;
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
    bool supports_16bit_storage = false;
    bool supports_coop_matrix = false;
    bool supports_f64 = false;
    uint32_t cm_M = 0, cm_N = 0, cm_K = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};

    // Non-owning handles borrowed from `shared`.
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
    VkPipeline pipe_gemm_coopmat = VK_NULL_HANDLE;
    VkPipeline pipe_storage16 = VK_NULL_HANDLE;
    VkPipeline pipe_f64_ops = VK_NULL_HANDLE;

    VkDescriptorSetLayout fused_desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout fused_pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipe_fused = VK_NULL_HANDLE;
    VkPipeline pipe_attention = VK_NULL_HANDLE;
    VkPipeline pipe_attention_bwd = VK_NULL_HANDLE;
    VkPipeline pipe_optimizer = VK_NULL_HANDLE;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBuffer xfer_cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool cmd_in_flight = false;

    // Transient eager descriptor pools, params buffer, optimizer scalar buffer, split-reduce scratch.
    std::vector<VkDescriptorPool> desc_pools;
    VkBuffer params_buf = VK_NULL_HANDLE;
    VkDeviceMemory params_mem = VK_NULL_HANDLE;
    VkOpSpec *params_mapped = nullptr;
    size_t params_cap = 0;

    VkBuffer opt_scalars_buf = VK_NULL_HANDLE;
    VkDeviceMemory opt_scalars_mem = VK_NULL_HANDLE;
    size_t opt_scalars_cap = 0;

    VkBuffer reduce_scratch_buf = VK_NULL_HANDLE;
    VkDeviceMemory reduce_scratch_mem = VK_NULL_HANDLE;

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

    // Reusable recording context scratch (zero per-call host allocations after warmup).
    VkRecordCtx scratch_rc{};

    std::vector<VkBufferEntry> buffers;
    std::vector<VkSlab> slabs;
    std::unordered_map<const uint8_t *, VkSlabAlloc> slab_allocs;
    uintptr_t synthetic_va = 0x100000000ULL;
    std::vector<VkForwardMask> forward_masks;
    std::vector<VkCustomOpEntry> custom_ops;

    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    uint32_t storage_dtype = HE_DTYPE_F32;
    bool pool_active = false;

    // --- HAL device discovery ---

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        auto si = VkDeviceRegistry::get().get_instance();
        if (!si) {
            *out = 0;
            return HE_OK;
        }
        *out = static_cast<int32_t>(si->compute_devs.size());
        return HE_OK;
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        auto si = VkDeviceRegistry::get().get_instance();
        if (!si || ordinal < 0 || static_cast<size_t>(ordinal) >= si->compute_devs.size()) {
            return HE_DEVICE;
        }
        VkPhysicalDevice pd = si->compute_devs[static_cast<size_t>(ordinal)];
        VkPhysicalDeviceProperties props{};
        VkPhysicalDeviceMemoryProperties mprops{};
        vkGetPhysicalDeviceProperties(pd, &props);
        vkGetPhysicalDeviceMemoryProperties(pd, &mprops);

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
                                 host_vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, host_vis,
                                 staging_buf, staging_mem, actual));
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
        if (!e.seg_cbs.empty()) {
            vkFreeCommandBuffers(device, cmd_pool, static_cast<uint32_t>(e.seg_cbs.size()),
                                 e.seg_cbs.data());
            e.seg_cbs.clear();
        }
        e.custom_slots.clear();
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
        (void)sync();
        for (size_t i = 0; i < kVkMaxCmdCacheEntries; ++i) {
            destroy_cmd_cache_entry(cmd_cache[i]);
        }
    }

    // --- Lifecycle (borrows process-wide cached VkDevice & compiled pipelines) ---

    int init(int32_t ordinal) {
        HE_TRY(VkDeviceRegistry::get().get_device(ordinal, shared));
        device_ordinal = ordinal;
        phys = shared->phys;
        device = shared->device;
        queue = shared->queue;
        queue_family = shared->queue_family;
        timestamp_valid_bits = shared->timestamp_valid_bits;
        timestamp_period = shared->timestamp_period;
        max_wg_x = shared->max_wg_x;
        max_wg_y = shared->max_wg_y;
        max_wg_z = shared->max_wg_z;
        min_ssbo_align = shared->min_ssbo_align;
        max_ssbo_range = shared->max_ssbo_range;
        supports_fused = shared->supports_fused;
        supports_flash = shared->supports_flash;
        supports_16bit_storage = shared->supports_16bit_storage;
        supports_coop_matrix = shared->supports_coop_matrix;
        supports_f64 = shared->supports_f64;
        cm_M = shared->cm_M;
        cm_N = shared->cm_N;
        cm_K = shared->cm_K;
        mem_props = shared->mem_props;

        desc_layout = shared->desc_layout;
        pipe_layout = shared->pipe_layout;
        pipe_elementwise = shared->pipe_elementwise;
        pipe_structural = shared->pipe_structural;
        pipe_reduce = shared->pipe_reduce;
        pipe_softmax = shared->pipe_softmax;
        pipe_indexing = shared->pipe_indexing;
        pipe_gemm = shared->pipe_gemm;
        pipe_validate = shared->pipe_validate;
        pipe_v4_ops = shared->pipe_v4_ops;
        pipe_gemm_coopmat = shared->pipe_gemm_coopmat;
        pipe_storage16 = shared->pipe_storage16;
        pipe_f64_ops = shared->pipe_f64_ops;
        fused_desc_layout = shared->fused_desc_layout;
        fused_pipe_layout = shared->fused_pipe_layout;
        pipe_fused = shared->pipe_fused;
        pipe_attention = shared->pipe_attention;
        pipe_attention_bwd = shared->pipe_attention_bwd;
        pipe_optimizer = shared->pipe_optimizer;

        // Fast path: reuse recycled fixed session resources (0 Vulkan syscalls!).
        {
            std::lock_guard<std::mutex> lock(shared->recycle_mu);
            if (!shared->recycled_sessions.empty()) {
                VkSessionResources sr = std::move(shared->recycled_sessions.back());
                shared->recycled_sessions.pop_back();
                cmd_pool = sr.cmd_pool;
                cmd = sr.cmd;
                xfer_cmd = sr.xfer_cmd;
                fence = sr.fence;
                query_pool = sr.query_pool;
                desc_pools = std::move(sr.desc_pools);
                params_buf = sr.params_buf;
                params_mem = sr.params_mem;
                params_mapped = sr.params_mapped;
                params_cap = sr.params_cap;
                opt_scalars_buf = sr.opt_scalars_buf;
                opt_scalars_mem = sr.opt_scalars_mem;
                opt_scalars_cap = sr.opt_scalars_cap;
                reduce_scratch_buf = sr.reduce_scratch_buf;
                reduce_scratch_mem = sr.reduce_scratch_mem;
                invalid_buf = sr.invalid_buf;
                invalid_mem = sr.invalid_mem;
                val_buf = sr.val_buf;
                val_mem = sr.val_mem;
                val_mapped = sr.val_mapped;
                if (sr.recycled_slab.buffer != VK_NULL_HANDLE) {
                    buffers.push_back(sr.recycled_slab);
                    VkSlab slab{};
                    slab.base = sr.recycled_slab.base;
                    slab.bytes = sr.recycled_slab.bytes;
                    slab.free_list.push_back(VkSlabBlock{0u, sr.recycled_slab.bytes});
                    slabs.push_back(std::move(slab));
                }
                return HE_OK;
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
        HE_TRY(create_raw_buffer(kVkReduceScratchBytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host_vis,
                                 reduce_scratch_buf, reduce_scratch_mem, actual));
        HE_TRY(create_raw_buffer(16u,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host_vis,
                                 invalid_buf, invalid_mem, actual));
        HE_TRY(create_raw_buffer(16u,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                 host_vis, val_buf, val_mem, actual));
        void *vm = nullptr;
        if (vkMapMemory(device, val_mem, 0, VK_WHOLE_SIZE, 0, &vm) != VK_SUCCESS) return HE_ALLOC;
        val_mapped = static_cast<uint32_t *>(vm);
        return HE_OK;
    }

    ~Vulkan() {
        if (device != VK_NULL_HANDLE) {
            (void)sync();
            destroy_cmd_cache();
            for (int i = 0; i < 4; ++i) {
                if (f32_tmp_buf[i] != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device, f32_tmp_buf[i], nullptr);
                    vkFreeMemory(device, f32_tmp_mem[i], nullptr);
                }
            }
            slabs.clear();
            slab_allocs.clear();
            VkBufferEntry keep_slab{};
            for (auto &e : buffers) {
                if (e.is_slab && keep_slab.buffer == VK_NULL_HANDLE && e.bytes <= kVkSlabBytes) {
                    keep_slab = e;
                    continue;
                }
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
            if (shared && cmd_pool != VK_NULL_HANDLE && fence != VK_NULL_HANDLE &&
                val_buf != VK_NULL_HANDLE && invalid_buf != VK_NULL_HANDLE &&
                reduce_scratch_buf != VK_NULL_HANDLE) {
                VkSessionResources sr{};
                sr.cmd_pool = cmd_pool;
                sr.cmd = cmd;
                sr.xfer_cmd = xfer_cmd;
                sr.fence = fence;
                sr.query_pool = query_pool;
                sr.desc_pools = std::move(desc_pools);
                sr.params_buf = params_buf;
                sr.params_mem = params_mem;
                sr.params_mapped = params_mapped;
                sr.params_cap = params_cap;
                sr.opt_scalars_buf = opt_scalars_buf;
                sr.opt_scalars_mem = opt_scalars_mem;
                sr.opt_scalars_cap = opt_scalars_cap;
                sr.reduce_scratch_buf = reduce_scratch_buf;
                sr.reduce_scratch_mem = reduce_scratch_mem;
                sr.invalid_buf = invalid_buf;
                sr.invalid_mem = invalid_mem;
                sr.val_buf = val_buf;
                sr.val_mem = val_mem;
                sr.val_mapped = val_mapped;
                sr.recycled_slab = keep_slab;
                bool recycled = false;
                {
                    std::lock_guard<std::mutex> lock(shared->recycle_mu);
                    if (shared->recycled_sessions.size() < 4u) {
                        shared->recycled_sessions.push_back(std::move(sr));
                        recycled = true;
                    }
                }
                if (!recycled) shared->destroy_session_resources(sr);
            } else {
                if (keep_slab.buffer != VK_NULL_HANDLE) {
                    if (keep_slab.mapped) vkUnmapMemory(device, keep_slab.memory);
#if HEME_VK_HAS_MMAP
                    if (keep_slab.mmap_va && keep_slab.base) {
                        munmap(const_cast<uint8_t *>(keep_slab.base), keep_slab.bytes);
                    }
#endif
                    vkDestroyBuffer(device, keep_slab.buffer, nullptr);
                    vkFreeMemory(device, keep_slab.memory, nullptr);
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
                if (reduce_scratch_buf != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device, reduce_scratch_buf, nullptr);
                    vkFreeMemory(device, reduce_scratch_mem, nullptr);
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
            }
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

    // --- Buffer registry + slab sub-allocator (unified/ReBAR or device-local, 64-bit clean) ---

    int create_backed_entry(size_t bytes, bool is_slab, VkBufferEntry &entry) {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkMemoryPropertyFlags actual = 0;
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        int rc = create_raw_buffer(bytes, usage,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis |
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis,
                                   buf, mem, actual);
        if (rc != HE_OK) {
            rc = create_raw_buffer(bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   host_vis, buf, mem, actual);
        }
        if (rc != HE_OK) return rc;

        entry = VkBufferEntry{};
        entry.bytes = bytes;
        entry.buffer = buf;
        entry.memory = mem;
        entry.is_slab = is_slab;
        entry.host_cached = (actual & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;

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
        return HE_OK;
    }

    int allocate_bytes(void **ptr, size_t raw_bytes) {
        if (!ptr) return HE_INVALID;
        const size_t bytes = (raw_bytes < 16u) ? 16u : ((raw_bytes + 3u) & ~size_t(3u));

        // Fast slab sub-allocator for small/medium buffers (<= 2 MiB): avoids per-slot vkAllocateMemory.
        if (bytes <= kVkSlabMaxAlloc && kVkSlabBytes <= max_ssbo_range) {
            const size_t align = std::max<size_t>(static_cast<size_t>(min_ssbo_align), 256u);
            const size_t alloc_sz = (bytes + align - 1u) & ~(align - 1u);
            for (size_t s = 0; s < slabs.size(); ++s) {
                auto &fl = slabs[s].free_list;
                for (size_t b = 0; b < fl.size(); ++b) {
                    if (fl[b].size >= alloc_sz) {
                        const size_t off = fl[b].off;
                        if (fl[b].size == alloc_sz) {
                            fl.erase(fl.begin() + static_cast<ptrdiff_t>(b));
                        } else {
                            fl[b].off += alloc_sz;
                            fl[b].size -= alloc_sz;
                        }
                        const uint8_t *addr = slabs[s].base + off;
                        slab_allocs.emplace(addr, VkSlabAlloc{s, off, alloc_sz});
                        *ptr = const_cast<uint8_t *>(addr);
                        return HE_OK;
                    }
                }
            }
            VkBufferEntry entry{};
            if (create_backed_entry(kVkSlabBytes, true, entry) == HE_OK) {
                VkSlab slab{};
                slab.base = entry.base;
                slab.bytes = kVkSlabBytes;
                if (kVkSlabBytes > alloc_sz) {
                    slab.free_list.push_back(VkSlabBlock{alloc_sz, kVkSlabBytes - alloc_sz});
                }
                const size_t sidx = slabs.size();
                slabs.push_back(std::move(slab));
                slab_allocs.emplace(entry.base, VkSlabAlloc{sidx, 0u, alloc_sz});
                *ptr = const_cast<uint8_t *>(entry.base);
                return HE_OK;
            }
        }

        VkBufferEntry entry{};
        HE_TRY(create_backed_entry(bytes, false, entry));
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
        auto sit = slab_allocs.find(base);
        if (sit != slab_allocs.end()) {
            const VkSlabAlloc a = sit->second;
            slab_allocs.erase(sit);
            auto &fl = slabs[a.slab_idx].free_list;
            auto pos = std::lower_bound(
                fl.begin(), fl.end(), a.off,
                [](const VkSlabBlock &blk, size_t off) { return blk.off < off; });
            const bool merge_left = (pos != fl.begin()) &&
                                    ((pos - 1)->off + (pos - 1)->size == a.off);
            const bool merge_right = (pos != fl.end()) && (a.off + a.size == pos->off);
            if (merge_left && merge_right) {
                (pos - 1)->size += a.size + pos->size;
                fl.erase(pos);
            } else if (merge_left) {
                (pos - 1)->size += a.size;
            } else if (merge_right) {
                pos->off = a.off;
                pos->size += a.size;
            } else {
                fl.insert(pos, VkSlabBlock{a.off, a.size});
            }
            return;
        }
        auto it = std::lower_bound(
            buffers.begin(), buffers.end(), base,
            [](const VkBufferEntry &e, const uint8_t *p) { return e.base < p; });
        if (it != buffers.end() && it->base == base && !it->is_slab) {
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
        if (!ptr) return false;
        const auto *p = static_cast<const uint8_t *>(ptr);
        const VkBufferEntry *found = nullptr;
        if (!buffers.empty()) {
            auto it = std::upper_bound(
                buffers.begin(), buffers.end(), p,
                [](const uint8_t *addr, const VkBufferEntry &e) { return addr < e.base; });
            if (it != buffers.begin()) {
                --it;
                if (static_cast<uint64_t>(p - it->base) < it->bytes) found = &(*it);
            }
        }
        if (!found) {
            auto &reg = VkPersistentBufRegistry::get();
            std::lock_guard<std::mutex> lk(reg.mu);
            auto bit = reg.by_base.find(p);
            if (bit != reg.by_base.end()) {
                if (auto st = bit->second.lock()) {
                    if (st->shared.get() == shared.get()) found = &st->entry;
                }
            }
        }
        if (!found) return false;
        const uint64_t delta = static_cast<uint64_t>(p - found->base);
        if (delta >= found->bytes) return false;
        const VkDeviceSize align_mask = min_ssbo_align - 1u;
        const VkDeviceSize desc_off = static_cast<VkDeviceSize>(delta) & ~align_mask;
        const VkDeviceSize avail = static_cast<VkDeviceSize>(found->bytes) - desc_off;
        out_entry = found;
        out_ref.buf = found->buffer;
        out_ref.desc_off = desc_off;
        out_ref.desc_range = (avail <= max_ssbo_range) ? VK_WHOLE_SIZE : (max_ssbo_range & ~VkDeviceSize(3u));
        out_ref.buf_bytes = static_cast<VkDeviceSize>(found->bytes);
        out_ref.sub_off = static_cast<uint32_t>(delta - static_cast<uint64_t>(desc_off));
        out_ref.total_byte_off = delta;
        out_ref.access_off = delta;
        out_ref.access_bytes = 0;
        return true;
    }

    bool resolve_ref(const void *ptr, VkBufRef &out_ref, uint64_t access_bytes = 0) const {
        const VkBufferEntry *e = nullptr;
        if (!resolve_raw(ptr, e, out_ref)) return false;
        out_ref.access_bytes = access_bytes;
        return true;
    }

    bool resolve_slot(const Slot &sl, VkBufRef &out_ref) const {
        const uint64_t bytes = sl.byte_size > 0 ? sl.byte_size : 4u;
        return resolve_ref(sl.raw(), out_ref, bytes);
    }

    VkBufRef slice_buf_ref(const VkBufRef &r, uint64_t byte_delta, uint64_t chunk_bytes = 0) const {
        VkBufRef out = r;
        const VkDeviceSize align_mask = min_ssbo_align - 1u;
        const uint64_t abs_b = r.total_byte_off + byte_delta;
        out.desc_off = static_cast<VkDeviceSize>(abs_b) & ~align_mask;
        out.sub_off = static_cast<uint32_t>(abs_b - static_cast<uint64_t>(out.desc_off));
        out.total_byte_off = abs_b;
        out.access_off = abs_b;
        out.access_bytes = chunk_bytes;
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

    VkBufRef make_tmp_ref(int idx, uint64_t bytes = 0) const {
        VkBufRef r{};
        const VkDeviceSize cap_b = static_cast<VkDeviceSize>(f32_tmp_cap_floats) * sizeof(float);
        r.buf = f32_tmp_buf[idx];
        r.desc_off = 0;
        r.buf_bytes = cap_b;
        r.desc_range = (cap_b <= max_ssbo_range)
                           ? VK_WHOLE_SIZE
                           : (max_ssbo_range & ~VkDeviceSize(3u));
        r.sub_off = 0;
        r.total_byte_off = 0;
        r.access_off = 0;
        r.access_bytes = bytes;
        return r;
    }

    VkBufRef make_raw_ref(VkBuffer buf, uint64_t access_off = 0, uint64_t access_bytes = 0) const {
        VkBufRef r{};
        r.buf = buf;
        r.desc_off = 0;
        r.desc_range = VK_WHOLE_SIZE;
        r.sub_off = 0;
        r.total_byte_off = 0;
        r.access_off = access_off;
        r.access_bytes = access_bytes;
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
        {
            std::lock_guard<std::mutex> qlock(shared->queue_mu);
            if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return HE_DEVICE;
        }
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

    // Fast direct host pointer for mapped + host-cached unified buffers (zero-copy collectives).
    void *direct_cached_host_ptr(void *dev_ptr, size_t bytes) {
        if (sync() != HE_OK) return nullptr;
        const VkBufferEntry *entry = nullptr;
        VkBufRef ref{};
        if (!resolve_raw(dev_ptr, entry, ref)) return nullptr;
        if (!entry->mapped || !entry->host_cached) return nullptr;
        const size_t off = static_cast<size_t>(ref.total_byte_off);
        if (off > entry->bytes || bytes > entry->bytes - off) return nullptr;
        return static_cast<uint8_t *>(entry->mapped) + off;
    }

    int register_custom_op(const char *name, HemeCustomOpFn fn, void *user_data,
                           uint64_t *op_id_out) {
        for (size_t i = 0; i < custom_ops.size(); ++i) {
            if (custom_ops[i].name == name) {
                invalidate_caches();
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

    // --- Command buffer recording, stage-aware hazard tracking & batched descriptor updates ---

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
        rc.reset_tracking();
        return HE_OK;
    }

    int submit_cb(VkCommandBuffer cb) {
        if (vkResetFences(device, 1, &fence) != VK_SUCCESS) return HE_DEVICE;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        {
            std::lock_guard<std::mutex> qlock(shared->queue_mu);
            if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return HE_DEVICE;
        }
        cmd_in_flight = true;
        return HE_OK;
    }

    static void emit_stage_barrier(VkCommandBuffer cb, VkPipelineStageFlags src_stages) {
        VkAccessFlags src_acc = 0u;
        if ((src_stages & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u) {
            src_acc |= VK_ACCESS_SHADER_WRITE_BIT;
        }
        if ((src_stages & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u) {
            src_acc |= VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        VkMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        bar.srcAccessMask = src_acc;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, src_stages,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
    }

    static void flush_end_barrier(VkRecordCtx &rc) {
        VkPipelineStageFlags src = 0u;
        for (const auto &w : rc.dirty_writes) src |= w.stage;
        if (src != 0u) {
            VkAccessFlags src_acc = 0u;
            if ((src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u) {
                src_acc |= VK_ACCESS_SHADER_WRITE_BIT;
            }
            if ((src & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u) {
                src_acc |= VK_ACCESS_TRANSFER_WRITE_BIT;
            }
            VkMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            bar.srcAccessMask = src_acc;
            bar.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(rc.cb, src, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 0, 1, &bar, 0, nullptr, 0, nullptr);
        }
        rc.dirty_writes.clear();
        rc.dirty_reads.clear();
    }

    static VkBufRange make_range(const VkBufRef &ref, VkPipelineStageFlags stage,
                                 bool is_atomic = false) {
        const uint64_t lo = ref.access_off;
        const uint64_t hi = (ref.access_bytes > 0 && lo <= UINT64_MAX - ref.access_bytes)
                                ? (lo + ref.access_bytes)
                                : UINT64_MAX;
        return VkBufRange{ref.buf, lo, hi, stage, is_atomic};
    }

    static void sync_hazards(VkRecordCtx &rc,
                             const VkBufRange *reads, size_t n_reads,
                             const VkBufRange *writes, size_t n_writes) {
        VkPipelineStageFlags need_src = 0u;
        for (size_t i = 0; i < n_reads; ++i) {
            for (const auto &dw : rc.dirty_writes) {
                if (vk_ranges_overlap(reads[i], dw)) need_src |= dw.stage;
            }
        }
        for (size_t i = 0; i < n_writes; ++i) {
            for (const auto &dw : rc.dirty_writes) {
                if (writes[i].is_atomic && dw.is_atomic) continue;
                if (vk_ranges_overlap(writes[i], dw)) need_src |= dw.stage;
            }
            for (const auto &dr : rc.dirty_reads) {
                if (vk_ranges_overlap(writes[i], dr)) need_src |= dr.stage;
            }
        }
        if (need_src != 0u) {
            emit_stage_barrier(rc.cb, need_src);
            auto erase_covered = [&](std::vector<VkBufRange> &vec) {
                size_t out = 0;
                for (size_t k = 0; k < vec.size(); ++k) {
                    if ((vec[k].stage & need_src) == 0u) vec[out++] = vec[k];
                }
                vec.resize(out);
            };
            erase_covered(rc.dirty_writes);
            erase_covered(rc.dirty_reads);
        }
        for (size_t i = 0; i < n_reads; ++i) rc.dirty_reads.push_back(reads[i]);
        for (size_t i = 0; i < n_writes; ++i) rc.dirty_writes.push_back(writes[i]);
    }

    static void record_copy(VkRecordCtx &rc, VkBuffer src, uint64_t src_off,
                            VkBuffer dst, uint64_t dst_off, uint64_t bytes) {
        if (bytes == 0) return;
        const VkBufRange r{src, src_off, src_off + bytes, VK_PIPELINE_STAGE_TRANSFER_BIT, false};
        const VkBufRange w{dst, dst_off, dst_off + bytes, VK_PIPELINE_STAGE_TRANSFER_BIT, false};
        sync_hazards(rc, &r, 1, &w, 1);
        VkBufferCopy region{src_off, dst_off, bytes};
        vkCmdCopyBuffer(rc.cb, src, dst, 1, &region);
    }

    static void record_fill(VkRecordCtx &rc, VkBuffer dst, uint64_t dst_off,
                            uint64_t bytes, uint32_t value) {
        if (bytes == 0) return;
        const VkBufRange w{dst, dst_off, dst_off + bytes, VK_PIPELINE_STAGE_TRANSFER_BIT, false};
        sync_hazards(rc, nullptr, 0, &w, 1);
        vkCmdFillBuffer(rc.cb, dst, dst_off, bytes, value);
    }

    int finish_and_submit_ctx(VkRecordCtx &rc) {
        flush_end_barrier(rc);
        if (vkEndCommandBuffer(rc.cb) != VK_SUCCESS) return HE_DEVICE;
        return submit_cb(rc.cb);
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

    template <uint32_t DataBindings>
    int record_dispatch(VkRecordCtx &rc, VkDescriptorSetLayout dsl, VkPipelineLayout pl,
                        VkPipeline pipe, const VkBufRef *refs, const VkOpSpec &spec,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t read_mask, uint32_t write_mask,
                        uint32_t atomic_write_mask = 0u) {
        constexpr uint32_t TotalBindings = DataBindings + 1u;
        if (rc.params_used >= rc.params_cap) return HE_ALLOC;
        const uint32_t idx = rc.params_used++;
        rc.params_mapped[idx] = spec;

        VkBufRange reads[DataBindings];
        VkBufRange writes[DataBindings];
        size_t nr = 0, nw = 0;
        for (uint32_t i = 0; i < DataBindings; ++i) {
            if ((read_mask & (1u << i)) != 0u) {
                reads[nr++] = make_range(refs[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false);
            }
            if ((write_mask & (1u << i)) != 0u) {
                writes[nw++] = make_range(refs[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false);
            } else if ((atomic_write_mask & (1u << i)) != 0u) {
                writes[nw++] = make_range(refs[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true);
            }
        }
        sync_hazards(rc, reads, nr, writes, nw);

        VkDescriptorSet ds = VK_NULL_HANDLE;
        HE_TRY(alloc_desc_set(rc, dsl, ds));

        VkDescriptorBufferInfo binfo[TotalBindings]{};
        VkWriteDescriptorSet dwrites[TotalBindings]{};
        for (uint32_t i = 0; i < DataBindings; ++i) {
            binfo[i].buffer = refs[i].buf;
            binfo[i].offset = refs[i].desc_off;
            binfo[i].range = refs[i].desc_range;
        }
        binfo[DataBindings].buffer = rc.params_buf;
        binfo[DataBindings].offset = 0;
        binfo[DataBindings].range = VK_WHOLE_SIZE;

        for (uint32_t i = 0; i < TotalBindings; ++i) {
            dwrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            dwrites[i].dstSet = ds;
            dwrites[i].dstBinding = i;
            dwrites[i].descriptorCount = 1;
            dwrites[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            dwrites[i].pBufferInfo = &binfo[i];
        }
        vkUpdateDescriptorSets(device, TotalBindings, dwrites, 0, nullptr);

        if (rc.bound_pipe != pipe) {
            vkCmdBindPipeline(rc.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            rc.bound_pipe = pipe;
        }
        vkCmdBindDescriptorSets(rc.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(rc.cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &idx);
        vkCmdDispatch(rc.cb, gx, gy, gz);
        return HE_OK;
    }

    int record_std_dispatch(VkRecordCtx &rc, VkPipeline pipe,
                            const VkBufRef &ba, const VkBufRef &bb,
                            const VkBufRef &bc, const VkBufRef &bout,
                            const VkOpSpec &spec, uint32_t gx, uint32_t gy, uint32_t gz,
                            uint32_t read_mask = 0x7u, uint32_t write_mask = 0x8u,
                            uint32_t atomic_write_mask = 0u) {
        const VkBufRef refs[4] = {ba, bb, bc, bout};
        return record_dispatch<4u>(rc, desc_layout, pipe_layout, pipe, refs, spec, gx, gy, gz,
                                   read_mask, write_mask, atomic_write_mask);
    }

    int record_fused_dispatch(VkRecordCtx &rc, VkPipeline pipe,
                              const VkBufRef refs[13], const VkOpSpec &spec,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              uint32_t read_mask, uint32_t write_mask,
                              uint32_t atomic_write_mask = 0u) {
        return record_dispatch<13u>(rc, fused_desc_layout, fused_pipe_layout, pipe, refs, spec,
                                    gx, gy, gz, read_mask, write_mask, atomic_write_mask);
    }

    uint32_t groups_1d(uint64_t work) const {
        if (work == 0) return 1u;
        const uint64_t g = (work + kVkWgSize - 1u) / kVkWgSize;
        return static_cast<uint32_t>(g > max_wg_x ? max_wg_x : g);
    }

    uint32_t groups_1d_4x(uint64_t work) const {
        if (work < 16384u) return groups_1d(work);
        const uint64_t g = (work + 4u * kVkWgSize - 1u) / (4u * kVkWgSize);
        return static_cast<uint32_t>(g > max_wg_x ? max_wg_x : g);
    }

    uint32_t groups_1d_2x(uint64_t work) const {
        if (work < 8192u) return groups_1d(work);
        const uint64_t g = (work + 2u * kVkWgSize - 1u) / (2u * kVkWgSize);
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

    // Cast helper between any two dtypes (including block dequant Q4_0/Q4_NF4/Q8_0
    // and native 16-bit storage writes without atomicCompSwap spin-loops when supported).
    int encode_cast(VkRecordCtx &rc, uint32_t src_dt, uint32_t dst_dt, uint64_t count,
                    const VkBufRef &src, const VkBufRef &dst) {
        if (count == 0) return HE_OK;
        if (src_dt == dst_dt && !is_quant_dtype(src_dt)) {
            uint64_t bytes = 0;
            if (!dtype_byte_size(src_dt, count, bytes)) return HE_INVALID;
            record_copy(rc, src.buf, src.total_byte_off, dst.buf, dst.total_byte_off, bytes);
            return HE_OK;
        }
        const bool is_dst_16 = (dst_dt == HE_DTYPE_F16 || dst_dt == HE_DTYPE_BF16 ||
                                dst_dt == HE_DTYPE_I16 || dst_dt == HE_DTYPE_U16);
        const bool use_storage16 =
            supports_16bit_storage && pipe_storage16 != VK_NULL_HANDLE &&
            is_dst_16 && !is_quant_dtype(src_dt) &&
            ((src.sub_off & 1u) == 0u) && ((dst.sub_off & 1u) == 0u);
        const VkPipeline cast_pipe = use_storage16 ? pipe_storage16 : pipe_v4_ops;

        uint64_t elem_b_src = 0, elem_b_dst = 0;
        const bool can_chunk = !is_quant_dtype(src_dt) &&
                               dtype_byte_size(src_dt, 1, elem_b_src) &&
                               dtype_byte_size(dst_dt, 1, elem_b_dst);
        if (can_chunk && count > kVkChunkElems) {
            uint64_t done = 0;
            while (done < count) {
                const uint64_t chunk = std::min<uint64_t>(count - done, kVkChunkElems);
                VkBufRef sc = slice_buf_ref(src, done * elem_b_src, chunk * elem_b_src);
                VkBufRef dc = slice_buf_ref(dst, done * elem_b_dst, chunk * elem_b_dst);
                VkOpSpec sp{};
                sp.op = HE_CAST;
                sp.a_dtype = src_dt;
                sp.out_dtype = dst_dt;
                sp.count = vk_u64(chunk);
                sp.a_off = vk_u64(sc.sub_off);
                sp.out_off = vk_u64(dc.sub_off);
                HE_TRY(record_std_dispatch(rc, cast_pipe, sc, sc, sc, dc, sp,
                                           groups_1d(chunk), 1u, 1u, 0x1u, 0x8u));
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
        return record_std_dispatch(rc, cast_pipe, src, src, src, dst, sp,
                                   groups_1d(count), 1u, 1u, 0x1u, 0x8u);
    }

    int dispatch_gemm_core(VkRecordCtx &rc, const HemeSpec &s,
                           uint32_t a_dt, uint32_t b_dt, uint32_t c_dt, uint32_t o_dt,
                           const VkBufRef &ra, const VkBufRef &rb,
                           const VkBufRef &rcr, const VkBufRef &rout,
                           bool trans_a, bool trans_b, bool has_bias, uint32_t act_kind) {
        VkOpSpec sp{};
        pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                  ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
        uint32_t aux = (trans_a ? 1u : 0u) | (trans_b ? 2u : 0u) |
                       (has_bias ? 4u : 0u) | ((act_kind & 15u) << 4u);
        const uint64_t batches = s.count / (s.rows * s.cols);
        const uint32_t rmask = 0x3u | (has_bias ? 0x4u : 0u);
        // Hardware VK_KHR_cooperative_matrix FP16 GEMM path (clean fallback to pipe_gemm when absent).
        if (supports_coop_matrix && pipe_gemm_coopmat != VK_NULL_HANDLE &&
            a_dt == HE_DTYPE_F16 && b_dt == HE_DTYPE_F16 &&
            (o_dt == HE_DTYPE_F32 ||
             ((o_dt == HE_DTYPE_F16 || o_dt == HE_DTYPE_BF16) && ((s.cols & 1u) == 0u) &&
              ((rout.sub_off & 3u) == 0u))) &&
            ((ra.sub_off & 1u) == 0u) && ((rb.sub_off & 1u) == 0u) &&
            math_mode == HE_MATH_PEDANTIC_F32 &&
            s.rows >= cm_M && s.cols >= cm_N && s.inner >= cm_K &&
            s.rows * s.cols * s.inner >= 4096u) {
            sp.aux = aux;
            return record_std_dispatch(rc, pipe_gemm_coopmat, ra, rb, rcr, rout, sp,
                                       clamp_x((s.cols + cm_N - 1u) / cm_N),
                                       clamp_y((s.rows + cm_M - 1u) / cm_M),
                                       clamp_z(batches), rmask, 0x8u);
        }
        // Subgroup-cooperative GEMV fast path for small M <= 4.
        if (s.rows <= 4u && s.inner >= 32u && s.cols >= 16u) {
            sp.aux = aux | 256u;
            return record_std_dispatch(rc, pipe_gemm, ra, rb, rcr, rout, sp,
                                       clamp_x((s.cols + 7u) / 8u), 1u, clamp_z(batches),
                                       rmask, 0x8u);
        }
        // High-intensity 128x128 (8x8 register-blocked) fast path for large F32 & word-packed F16/BF16 GEMMs.
        const bool f32_128 = (a_dt == HE_DTYPE_F32 && b_dt == HE_DTYPE_F32 && o_dt == HE_DTYPE_F32);
        const bool half_128 =
            (a_dt == b_dt && (a_dt == HE_DTYPE_F16 || a_dt == HE_DTYPE_BF16) &&
             (o_dt == HE_DTYPE_F32 || o_dt == HE_DTYPE_F16 || o_dt == HE_DTYPE_BF16) &&
             ((s.rows | s.cols | s.inner) & 1u) == 0u &&
             ((ra.sub_off | rb.sub_off | rout.sub_off) & 3u) == 0u);
        if ((f32_128 || half_128) && math_mode == HE_MATH_PEDANTIC_F32 &&
            s.rows >= 256u && s.cols >= 256u && s.inner >= 64u) {
            sp.aux = aux | 512u;
            return record_std_dispatch(rc, pipe_gemm, ra, rb, rcr, rout, sp,
                                       clamp_x((s.cols + 127u) / 128u),
                                       clamp_y((s.rows + 127u) / 128u),
                                       clamp_z(batches), rmask, 0x8u);
        }
        sp.aux = aux;
        const uint64_t gx = (s.cols + 63u) / 64u;
        const uint64_t gy = (s.rows + 63u) / 64u;
        return record_std_dispatch(rc, pipe_gemm, ra, rb, rcr, rout, sp,
                                   clamp_x(gx), clamp_y(gy), clamp_z(batches),
                                   rmask, 0x8u);
    }

    // Encode a standard F32 v3 op onto explicit VkBufRef operands.
    int encode_op_f32(VkRecordCtx &rc, const HemeSpec &s,
                      const VkBufRef &ba, const VkBufRef &bb,
                      const VkBufRef &bc, const VkBufRef &bout) {
        if (s.op == HE_COPY) {
            record_copy(rc, ba.buf, ba.total_byte_off, bout.buf, bout.total_byte_off,
                        s.count * sizeof(float));
            return HE_OK;
        }

        const uint32_t rmask = (has_a_operand(s) ? 1u : 0u) |
                               (has_b_operand(s) ? 2u : 0u) |
                               (has_c_operand(s) ? 4u : 0u);

        // Chunked 1D dispatch for huge elementwise tensors (> kVkChunkElems).
        if ((s.op == HE_SELECT || s.op == HE_RAND_UNIFORM || is_unary_op(s.op) ||
             (is_binary_op(s.op) && s.rank == 0)) && s.count > kVkChunkElems) {
            uint64_t done = 0;
            while (done < s.count) {
                const uint64_t chunk = std::min<uint64_t>(s.count - done, kVkChunkElems);
                const uint64_t off_b = done * sizeof(float);
                const uint64_t chunk_b = chunk * sizeof(float);
                const bool adv_inputs = (s.op != HE_RAND_UNIFORM);
                VkBufRef ra = adv_inputs ? slice_buf_ref(ba, off_b, chunk_b) : ba;
                VkBufRef rb = (adv_inputs && has_b_operand(s.op)) ? slice_buf_ref(bb, off_b, chunk_b) : bb;
                VkBufRef rcr = (adv_inputs && has_c_operand(s.op)) ? slice_buf_ref(bc, off_b, chunk_b) : bc;
                VkBufRef ro = slice_buf_ref(bout, off_b, chunk_b);
                HemeSpec sub = s;
                sub.count = chunk;
                VkOpSpec sp{};
                pack_spec(sub, math_mode, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32,
                          ra.sub_off, rb.sub_off, rcr.sub_off, ro.sub_off, sp, done);
                HE_TRY(record_std_dispatch(rc, pipe_elementwise, ra, rb, rcr, ro, sp,
                                           groups_1d_4x(chunk), 1u, 1u, rmask, 0x8u));
                done += chunk;
            }
            return HE_OK;
        }

        if (s.op == HE_MATMUL) {
            return dispatch_gemm_core(rc, s, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32,
                                      ba, bb, bc, bout, false, false, false, 0u);
        }

        // Bank-conflict-free 32x32 shared-memory tiled transpose for 2D/3D F32 HE_GATHER.
        if (s.op == HE_GATHER && supports_fused && s.count < (1ULL << 30)) {
            uint64_t tb = 0, tr = 0, tc = 0;
            if (vk_match_transpose(s, tb, tr, tc) && s.count == tb * tr * tc && tr * tc >= 256u) {
                VkBufRef refs[13]{};
                refs[0] = ba;
                refs[4] = bout;
                for (int b = 1; b < 13; ++b) {
                    if (b != 4) refs[b] = ba;
                }
                VkOpSpec sp{};
                sp.op = kFusedTranspose;
                sp.rows = vk_u64(tr);
                sp.cols = vk_u64(tc);
                sp.inner = vk_u64(tb);
                sp.dims[0] = vk_u64(ba.sub_off);
                sp.dims[4] = vk_u64(bout.sub_off);
                return record_fused_dispatch(rc, pipe_fused, refs, sp,
                                             clamp_x((tc + 31u) / 32u),
                                             clamp_y((tr + 31u) / 32u),
                                             clamp_z(tb), 0x1u, 1u << 4u);
            }
        }

        VkOpSpec sp{};
        pack_spec(s, math_mode, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32,
                  ba.sub_off, bb.sub_off, bc.sub_off, bout.sub_off, sp);

        if (s.op == HE_GATHER || s.op == HE_SELECT ||
            s.op == HE_RAND_UNIFORM || is_unary_op(s.op) || is_binary_op(s.op)) {
            const bool unrolled_4x = (s.op == HE_SELECT || is_unary_op(s.op) ||
                                      (is_binary_op(s.op) &&
                                       (s.rank == 0 ||
                                        (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0))));
            const uint32_t gx = unrolled_4x ? groups_1d_4x(s.count) : groups_1d(s.count);
            return record_std_dispatch(rc, pipe_elementwise, ba, bb, bc, bout, sp,
                                       gx, 1u, 1u, rmask, 0x8u);
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD || s.op == HE_SLICE ||
            s.op == HE_CONCAT || s.op == HE_PAD) {
            return record_std_dispatch(rc, pipe_structural, ba, bb, bc, bout, sp,
                                       groups_1d(s.count), 1u, 1u, rmask, 0x8u);
        }
        if (is_reduce_op(s.op)) {
            // Coalesced 32x8 2D tiled column reduction when inner >= 8 (bias/dGamma/dBeta grads!).
            if (s.inner >= 8u && (s.count % s.inner) == 0u &&
                s.cols > 0u && s.count * s.cols < (1ULL << 30)) {
                const uint64_t outer = s.count / s.inner;
                sp.aux = kReduceModeColTiled;
                sp.rows = vk_u64(outer);
                return record_std_dispatch(rc, pipe_reduce, ba, bb, bc, bout, sp,
                                           clamp_x((s.inner + 31u) / 32u),
                                           clamp_y(outer), 1u, 0x1u, 0x8u);
            }
            // 2-stage split sum/mean for small row counts & large cols.
            if ((s.op == HE_SUM || s.op == HE_MEAN) && s.inner == 1u &&
                s.count >= 1u && s.count <= 32u && s.cols >= 8192u &&
                s.count * s.cols < (1ULL << 30)) {
                const uint64_t parts = std::min<uint64_t>(64u, std::max<uint64_t>(2u, s.cols / 2048u));
                const VkBufRef scratch = make_raw_ref(reduce_scratch_buf, 0u,
                                                      s.count * parts * sizeof(float));
                VkOpSpec sp1 = sp;
                sp1.aux = kReduceModePartial;
                sp1.rows = vk_u64(parts);
                sp1.out_off = vk_u64(0u);
                HE_TRY(record_std_dispatch(rc, pipe_reduce, ba, bb, bc, scratch, sp1,
                                           static_cast<uint32_t>(parts),
                                           static_cast<uint32_t>(s.count), 1u, 0x1u, 0x8u));
                VkOpSpec sp2 = sp;
                sp2.aux = kReduceModeFinish;
                sp2.rows = vk_u64(parts);
                sp2.cols = vk_u64(s.cols);
                sp2.a_off = vk_u64(0u);
                sp2.out_off = vk_u64(bout.sub_off);
                return record_std_dispatch(rc, pipe_reduce, scratch, bb, bc, bout, sp2,
                                           static_cast<uint32_t>(s.count), 1u, 1u, 0x1u, 0x8u);
            }
            sp.aux = kReduceModeRow;
            return record_std_dispatch(rc, pipe_reduce, ba, bb, bc, bout, sp,
                                       groups_rows(s.count), 1u, 1u, 0x1u, 0x8u);
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            return record_std_dispatch(rc, pipe_softmax, ba, bb, bc, bout, sp,
                                       groups_rows(rows), 1u, 1u, 0x1u, 0x8u);
        }
        if (s.op == HE_GATHER_AXIS || s.op == HE_INDEX_SELECT) {
            return record_std_dispatch(rc, pipe_indexing, ba, bb, bc, bout, sp,
                                       groups_1d(s.count), 1u, 1u, rmask, 0x8u);
        }
        if (s.op == HE_SCATTER_ADD || s.op == HE_INDEX_ADD) {
            const uint64_t bytes = s.count * sizeof(float);
            record_copy(rc, ba.buf, ba.total_byte_off, bout.buf, bout.total_byte_off, bytes);
            const uint64_t work = s.rows * s.cols * s.inner;
            return record_std_dispatch(rc, pipe_indexing, ba, bb, bc, bout, sp,
                                       groups_1d(work), 1u, 1u, 0x6u | 0x8u, 0x8u);
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            return record_std_dispatch(rc, pipe_indexing, ba, bb, bc, bout, sp,
                                       groups_rows(slices), 1u, 1u, 0x1u, 0x8u);
        }
        return HE_INVALID;
    }

    // Encode any ABI v4 typed slot (including HE_CAST, HE_QMATMUL, HE_CONV3D, HE_GROUPED_GEMM,
    // HE_PAGED_ATTN, native-typed HE_MATMUL, and low-precision general ops via F32 staging).
    int encode_slot(VkRecordCtx &rc, const Slot *slots, uint64_t idx,
                    const VkScheduleState *st = nullptr) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;
        if (s.op == HE_CUSTOM) return HE_INVALID; // handled in eager path

        const bool has_a = has_a_operand(s);
        const bool has_b = has_b_operand(s);
        const bool has_c = has_c_operand(s);

        const uint64_t a_slot = (st && s.op == HE_MATMUL) ? st->eff_a[idx] : s.a;
        const uint64_t b_slot = (st && s.op == HE_MATMUL) ? st->eff_b[idx] : s.b;
        const bool trans_a = (st && s.op == HE_MATMUL && st->gemm_trans_a[idx] != 0);
        const bool trans_b = (st && s.op == HE_MATMUL && st->gemm_trans_b[idx] != 0);

        VkBufRef ra{}, rb{}, rcr{}, rout{};
        if (!resolve_slot(dst, rout)) return HE_INVALID;
        if (has_a) {
            if (!resolve_slot(slots[a_slot], ra)) return HE_INVALID;
        } else {
            ra = rout;
        }
        rb = ra;
        rcr = ra;
        if (has_b && !resolve_slot(slots[b_slot], rb)) return HE_INVALID;
        if (has_c && !resolve_slot(slots[s.c], rcr)) return HE_INVALID;

        const uint32_t a_dt = has_a ? slots[a_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        const uint32_t b_dt = has_b ? slots[b_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        const uint32_t c_dt = has_c ? slots[s.c].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        const uint32_t o_dt = dst.dtype;
        const uint32_t rmask = (has_a ? 1u : 0u) | (has_b ? 2u : 0u) | (has_c ? 4u : 0u);

        if (s.op == HE_COPY) {
            record_copy(rc, ra.buf, ra.total_byte_off, rout.buf, rout.total_byte_off, dst.byte_size);
            return HE_OK;
        }
        if (s.op == HE_CAST) {
            return encode_cast(rc, a_dt, o_dt, s.count, ra, rout);
        }
        if (s.op == HE_MATMUL) {
            if (is_int_dtype(a_dt) || is_int_dtype(b_dt) || is_int_dtype(o_dt)) {
                VkOpSpec sp{};
                pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                          ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
                const bool is_uns = is_unsigned_int_dtype(o_dt) &&
                                    !is_signed_int_dtype(a_dt) && !is_signed_int_dtype(b_dt);
                sp.op = kOpExactInt;
                sp.aux = 4u | (is_uns ? 256u : 0u);
                sp.flags = vk_u64(HE_MATMUL);
                return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                           groups_1d(s.count), 1u, 1u, 0x3u, 0x8u);
            }
            if (a_dt == HE_DTYPE_F64 && b_dt == HE_DTYPE_F64 && o_dt == HE_DTYPE_F64 &&
                supports_f64 && pipe_f64_ops != VK_NULL_HANDLE) {
                VkOpSpec sp{};
                pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                          ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
                sp.aux = 4u | (trans_a ? 16u : 0u) | (trans_b ? 32u : 0u);
                return record_std_dispatch(rc, pipe_f64_ops, ra, rb, rcr, rout, sp,
                                           groups_1d(s.count), 1u, 1u, 0x3u, 0x8u);
            }
            return dispatch_gemm_core(rc, s, a_dt, b_dt, c_dt, o_dt,
                                      ra, rb, rcr, rout, trans_a, trans_b, false, 0u);
        }
        if (s.op == HE_OP_FLASH_ATTN_VARLEN) {
            const uint64_t fill_bytes = (dst.byte_size + 3u) & ~uint64_t(3u);
            record_fill(rc, rout.buf, rout.total_byte_off, fill_bytes, 0u);
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x(s.dims[1]), clamp_y(s.dims[2]),
                                       clamp_z(s.dims[0]), rmask, 0x8u);
        }
        if (s.op == HE_QMATMUL) {
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            if (s.flags == HE_QUANT_W8A8 && has_c && slots[s.c].spec.count == s.rows + s.cols) {
                sp.aux = 1u;
            }
            const uint64_t gx = (s.cols + 7u) / 8u;
            const uint64_t gy = (s.rows + 7u) / 8u; // 8-row M-tiled weight reuse
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x(gx), clamp_y(gy), 1u, rmask, 0x8u);
        }
        if (s.op == HE_CONV3D) {
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            const uint64_t groups = s.left[12] ? s.left[12] : 1u;
            const uint64_t c_out_g = s.dims[8] / groups;
            const uint64_t M = s.rows;
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x((c_out_g + 63u) / 64u),
                                       clamp_y((M + 31u) / 32u),
                                       clamp_z(groups), rmask, 0x8u);
        }
        if (s.op == HE_GROUPED_GEMM) {
            const uint64_t fill_bytes = (dst.byte_size + 3u) & ~uint64_t(3u);
            record_fill(rc, rout.buf, rout.total_byte_off, fill_bytes, 0u);
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x((s.cols + 63u) / 64u),
                                       clamp_y((s.rows + 63u) / 64u),
                                       clamp_z(s.dims[0]), rmask, 0x8u);
        }
        if (s.op == HE_PAGED_ATTN) {
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       clamp_x(s.dims[1]), clamp_y(s.dims[0]), 1u, rmask, 0x8u);
        }

        const bool all_f32 =
            o_dt == HE_DTYPE_F32 &&
            (!has_a || a_dt == HE_DTYPE_F32) &&
            (!has_b || b_dt == HE_DTYPE_F32) &&
            (!has_c || c_dt == HE_DTYPE_F32);
        if (all_f32) {
            return encode_op_f32(rc, s, ra, rb, rcr, rout);
        }

        // Native exact integer arithmetic path (I8/U8/I16/U16/I32/U32/I64/U64/BOOL, zero f32 truncation!).
        const bool any_float = is_float_dtype(o_dt) ||
                               (has_a && is_float_dtype(a_dt)) ||
                               (has_b && is_float_dtype(b_dt)) ||
                               (has_c && is_float_dtype(c_dt));
        if (!any_float && (is_unary_op(s.op) || s.op == HE_GATHER || is_binary_op(s.op) ||
                           s.op == HE_SELECT || is_reduce_op(s.op))) {
            const bool any_signed = is_signed_int_dtype(o_dt) ||
                                    (has_a && is_signed_int_dtype(a_dt)) ||
                                    (has_b && is_signed_int_dtype(b_dt)) ||
                                    (has_c && is_signed_int_dtype(c_dt));
            const uint32_t mode = (is_unary_op(s.op) || s.op == HE_GATHER) ? 0u
                                  : (is_binary_op(s.op) ? 1u : (s.op == HE_SELECT ? 2u : 3u));
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            sp.op = kOpExactInt;
            sp.aux = mode | (!any_signed ? 256u : 0u);
            sp.flags = vk_u64(s.op);
            return record_std_dispatch(rc, pipe_v4_ops, ra, rb, rcr, rout, sp,
                                       groups_1d(s.count), 1u, 1u, rmask, 0x8u);
        }

        // Native GPU IEEE-754 F64 path when `shaderFloat64` is supported.
        const bool all_f64 =
            o_dt == HE_DTYPE_F64 &&
            (!has_a || a_dt == HE_DTYPE_F64) &&
            (!has_b || b_dt == HE_DTYPE_F64) &&
            (!has_c || c_dt == HE_DTYPE_F64);
        if (all_f64 && supports_f64 && pipe_f64_ops != VK_NULL_HANDLE &&
            (is_unary_op(s.op) || s.op == HE_GATHER || is_binary_op(s.op) ||
             s.op == HE_SELECT || s.op == HE_SUM || s.op == HE_MEAN ||
             s.op == HE_REDUCE_MAX || s.op == HE_REDUCE_MIN || s.op == HE_REDUCE_PROD)) {
            const uint32_t mode = (is_unary_op(s.op) || s.op == HE_GATHER) ? 0u
                                  : (is_binary_op(s.op) ? 1u : (s.op == HE_SELECT ? 2u : 3u));
            VkOpSpec sp{};
            pack_spec(s, math_mode, a_dt, b_dt, c_dt, o_dt,
                      ra.sub_off, rb.sub_off, rcr.sub_off, rout.sub_off, sp);
            sp.aux = mode;
            return record_std_dispatch(rc, pipe_f64_ops, ra, rb, rcr, rout, sp,
                                       groups_1d(s.count), 1u, 1u, rmask, 0x8u);
        }

        // Native low-precision general op path: stage operands through reusable f32_tmp[0..3].
        VkBufRef ta = ra, tb = rb, tc = rcr, tout = rout;
        if (has_a && a_dt != HE_DTYPE_F32) {
            ta = make_tmp_ref(0, slots[a_slot].spec.count * sizeof(float));
            HE_TRY(encode_cast(rc, a_dt, HE_DTYPE_F32, slots[a_slot].spec.count, ra, ta));
        }
        if (has_b && b_dt != HE_DTYPE_F32) {
            tb = make_tmp_ref(1, slots[b_slot].spec.count * sizeof(float));
            HE_TRY(encode_cast(rc, b_dt, HE_DTYPE_F32, slots[b_slot].spec.count, rb, tb));
        }
        if (has_c && c_dt != HE_DTYPE_F32) {
            tc = make_tmp_ref(2, slots[s.c].spec.count * sizeof(float));
            HE_TRY(encode_cast(rc, c_dt, HE_DTYPE_F32, slots[s.c].spec.count, rcr, tc));
        }
        if (o_dt != HE_DTYPE_F32) {
            tout = make_tmp_ref(3, s.count * sizeof(float));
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
        if (!resolve_slot(st.slots[fm.q_in], refs[0]) ||
            !resolve_slot(st.slots[fm.k_in], refs[1]) ||
            !resolve_slot(st.slots[fm.v_in], refs[2]) ||
            !resolve_slot(st.slots[fm.scale_slot], refs[4]) ||
            !resolve_slot(st.slots[fm.out_slot], refs[5])) {
            return false;
        }
        if (fm.has_mask) {
            if (!resolve_slot(st.slots[fm.mask_slot], refs[3])) return false;
        } else {
            refs[3] = refs[0];
        }
        if (fm.save_lse) {
            if (!resolve_slot(st.slots[fm.lse_slot], refs[6])) return false;
        } else {
            refs[6] = refs[5];
        }
        for (int b = 7; b < 13; ++b) refs[b] = refs[0];

        for (uint64_t e : fm.elided) st.elided_slots[e] = 1;

        VkOpSpec sp{};
        sp.op = 1u;
        sp.a_dtype = st.slots[fm.q_in].dtype;
        sp.b_dtype = fm.has_mask ? st.slots[fm.mask_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        sp.aux = (fm.has_mask ? 1u : 0u) | (fm.interleaved ? 2u : 0u) | (fm.save_lse ? 4u : 0u);
        sp.left[0] = vk_u64(fm.B);
        sp.left[1] = vk_u64(fm.Hq);
        sp.left[2] = vk_u64(fm.Hkv);
        sp.left[3] = vk_u64(fm.Tq);
        sp.left[4] = vk_u64(fm.Tk);
        sp.left[5] = vk_u64(fm.Dh);
        sp.left[6] = vk_u64(fm.mask_rows);
        sp.left[7] = vk_u64(0u);
        for (int b = 0; b < 7; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        const uint64_t Br = (fm.Dh <= 64u) ? 32u : ((fm.Dh <= 128u) ? 16u : 8u);
        const uint32_t rmask = (1u << 0u) | (1u << 1u) | (1u << 2u) | (1u << 4u) |
                               (fm.has_mask ? (1u << 3u) : 0u);
        const uint32_t wmask = (1u << 5u) | (fm.save_lse ? (1u << 6u) : 0u);
        err = record_fused_dispatch(rc, pipe_attention, refs, sp,
                                    clamp_x((uint64_t(fm.Tq) + Br - 1u) / Br),
                                    clamp_y(fm.Hq), clamp_z(fm.B),
                                    rmask, wmask);
        i = fm.end_slot + 1;
        return true;
    }

    bool try_fuse_flash_attn_bwd(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!supports_flash) return false;
        const int idx = st.flash_bwd_match_idx[i];
        if (idx < 0) return false;
        const VkFlashAttnBwdMatch &bm = st.flash_bwd_matches[static_cast<size_t>(idx)];

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[bm.q_in], refs[0]) ||
            !resolve_slot(st.slots[bm.k_in], refs[1]) ||
            !resolve_slot(st.slots[bm.v_in], refs[2]) ||
            !resolve_slot(st.slots[bm.scale_slot], refs[4]) ||
            !resolve_slot(st.slots[bm.o_slot], refs[5]) ||
            !resolve_slot(st.slots[bm.lse_slot], refs[6]) ||
            !resolve_slot(st.slots[bm.do_slot], refs[7]) ||
            !resolve_slot(st.slots[bm.d_scratch_slot], refs[8]) ||
            !resolve_slot(st.slots[bm.dq_slot], refs[9]) ||
            !resolve_slot(st.slots[bm.dk_slot], refs[10]) ||
            !resolve_slot(st.slots[bm.dv_slot], refs[11])) {
            return false;
        }
        if (bm.has_mask) {
            if (!resolve_slot(st.slots[bm.mask_slot], refs[3])) return false;
        } else {
            refs[3] = refs[0];
        }
        refs[12] = refs[0];

        for (uint64_t e : bm.elided) st.elided_slots[e] = 1;

        VkOpSpec sp{};
        sp.op = 2u; // Pass 1: D_i + dQ
        sp.a_dtype = st.slots[bm.q_in].dtype;
        sp.b_dtype = bm.has_mask ? st.slots[bm.mask_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        sp.aux = bm.has_mask ? 1u : 0u;
        sp.left[0] = vk_u64(bm.B);
        sp.left[1] = vk_u64(bm.Hq);
        sp.left[2] = vk_u64(bm.Hkv);
        sp.left[3] = vk_u64(bm.Tq);
        sp.left[4] = vk_u64(bm.Tk);
        sp.left[5] = vk_u64(bm.Dh);
        sp.left[6] = vk_u64(bm.mask_rows);
        sp.left[7] = vk_u64(0u);
        for (int b = 0; b < 12; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        const uint32_t rmask1 = (1u << 0u) | (1u << 1u) | (1u << 2u) | (1u << 4u) |
                                (1u << 5u) | (1u << 6u) | (1u << 7u) |
                                (bm.has_mask ? (1u << 3u) : 0u);
        err = record_fused_dispatch(rc, pipe_attention_bwd, refs, sp,
                                    clamp_x((uint64_t(bm.Tq) + 7u) / 8u),
                                    clamp_y(bm.Hq), clamp_z(bm.B),
                                    rmask1, (1u << 8u) | (1u << 9u));
        if (err != HE_OK) return true;

        sp.op = 3u; // Pass 2: dK + dV
        const uint32_t rmask2 = (1u << 0u) | (1u << 1u) | (1u << 2u) | (1u << 4u) |
                                (1u << 6u) | (1u << 7u) | (1u << 8u) |
                                (bm.has_mask ? (1u << 3u) : 0u);
        err = record_fused_dispatch(rc, pipe_attention_bwd, refs, sp,
                                    clamp_x((uint64_t(bm.Tk) + 7u) / 8u),
                                    clamp_y(bm.Hkv), clamp_z(bm.B),
                                    rmask2, (1u << 10u) | (1u << 11u));
        i = bm.end_slot + 1;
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
            st.gemm_trans_b[n1] != 0 ||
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
        if (n2 < st.count && vk_is_row_bcast_last(st.slots[n2].spec, HE_ADD, M * C_out, C_out) &&
            st.slots[n2].spec.a == n1 && st.is_external(st.slots[n2].spec.b, i) &&
            st.dead_after(n1, n2)) {
            has_bias = true;
            bias_slot = st.slots[n2].spec.b;
            end_slot = n2;
        }
        if (!st.dead_after(i, end_slot)) return false;

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[x_slot], refs[0]) ||
            !resolve_slot(st.slots[w_slot], refs[1]) ||
            !resolve_slot(st.slots[end_slot], refs[4])) {
            return false;
        }
        if (has_bias) {
            if (!resolve_slot(st.slots[bias_slot], refs[2])) return false;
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

        const uint32_t rmask = (1u << 0u) | (1u << 1u) | (has_bias ? (1u << 2u) : 0u);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp,
                                    clamp_x((C_out + 63u) / 64u),
                                    clamp_y((M + 63u) / 64u), 1u,
                                    rmask, 1u << 4u);
        i = end_slot + 1;
        return true;
    }

    // Fuses Matmul (+ optional trans_a/trans_b) + optional Bias + optional Activation into pipe_gemm!
    bool try_fuse_gemm_epilogue(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.elide_dead) return false;
        const auto &s = st.slots[i].spec;
        if (s.op != HE_MATMUL || st.slots[i].dtype != HE_DTYPE_F32) return false;
        const uint64_t total = s.count, N = s.cols;
        if (total == 0 || N == 0) return false;

        bool has_bias = false;
        uint64_t bias_slot = 0, bias_op = 0;
        uint32_t act_kind = 0u;
        uint64_t cur_out = i;

        const uint64_t n1 = st.next_op(i + 1);
        if (n1 < st.count && st.slots[n1].dtype == HE_DTYPE_F32) {
            const auto &s1 = st.slots[n1].spec;
            if (vk_is_row_bcast_last(s1, HE_ADD, total, N) && s1.a == i &&
                st.is_external(s1.b, i) && st.slots[s1.b].dtype == HE_DTYPE_F32) {
                const uint64_t n2 = st.next_op(n1 + 1);
                if (n2 < st.count && st.slots[n2].dtype == HE_DTYPE_F32) {
                    const uint32_t ak = vk_gemm_act_code(st.slots[n2].spec.op);
                    if (ak != 0u && vk_is_flat(st.slots[n2].spec, st.slots[n2].spec.op, total) &&
                        st.slots[n2].spec.a == n1 &&
                        st.dead_after(i, n2) && st.dead_after(n1, n2)) {
                        has_bias = true;
                        bias_slot = s1.b;
                        bias_op = n1;
                        act_kind = ak;
                        cur_out = n2;
                    }
                }
                if (!has_bias && st.dead_after(i, n1)) {
                    has_bias = true;
                    bias_slot = s1.b;
                    bias_op = n1;
                    cur_out = n1;
                }
            } else {
                const uint32_t ak = vk_gemm_act_code(s1.op);
                if (ak != 0u && vk_is_flat(s1, s1.op, total) && s1.a == i &&
                    st.dead_after(i, n1)) {
                    act_kind = ak;
                    cur_out = n1;
                }
            }
        }
        if (cur_out == i) return false;

        const uint64_t a_slot = st.eff_a[i];
        const uint64_t b_slot = st.eff_b[i];
        VkBufRef ra{}, rb{}, rcr{}, rout{};
        if (!resolve_slot(st.slots[a_slot], ra) ||
            !resolve_slot(st.slots[b_slot], rb) ||
            !resolve_slot(st.slots[cur_out], rout)) {
            return false;
        }
        rcr = ra;
        if (has_bias && !resolve_slot(st.slots[bias_slot], rcr)) return false;

        st.elided_slots[i] = 1;
        if (has_bias && bias_op != cur_out) st.elided_slots[bias_op] = 1;

        err = dispatch_gemm_core(
            rc, s, st.slots[a_slot].dtype, st.slots[b_slot].dtype, HE_DTYPE_F32, HE_DTYPE_F32,
            ra, rb, rcr, rout, st.gemm_trans_a[i] != 0, st.gemm_trans_b[i] != 0,
            has_bias, act_kind);
        i = cur_out + 1;
        return true;
    }

    // Fuses Residual Add + LayerNorm Fwd (when LayerNorm intermediates are dead).
    bool try_fuse_residual_layernorm(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &sa = st.slots[i].spec;
        if (!vk_is_flat(sa, HE_ADD, sa.count) || sa.count == 0) return false;
        const uint64_t n0 = st.next_op(i + 1);
        if (n0 >= st.count) return false;
        const auto &s0 = st.slots[n0].spec;
        if (s0.op != HE_MEAN || s0.a != i || s0.inner != 1 || s0.cols == 0 ||
            s0.count == 0 || s0.count * s0.cols != sa.count) {
            return false;
        }
        const uint64_t rows = s0.count, cols = s0.cols, total = rows * cols;
        uint64_t idx[9];
        idx[0] = n0;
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

        if (!vk_is_col_bcast_2d(s1, HE_SUB, rows, cols) || s1.a != i || s1.b != idx[0]) return false;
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

        for (unsigned k = 0; k < 8; ++k) {
            if (!st.dead_after(idx[k], idx[8])) return false;
        }
        const bool keep_res = !st.dead_after(i, idx[8]);

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[sa.a], refs[0]) ||
            !resolve_slot(st.slots[s4.b], refs[1]) ||
            !resolve_slot(st.slots[s7.b], refs[2]) ||
            !resolve_slot(st.slots[s8.b], refs[3]) ||
            !resolve_slot(st.slots[idx[8]], refs[4]) ||
            !resolve_slot(st.slots[sa.b], refs[12])) {
            return false;
        }
        for (int b = 5; b < 12; ++b) refs[b] = refs[4];
        if (keep_res && !resolve_slot(st.slots[i], refs[5])) return false;

        if (!keep_res) st.elide_if_dead(i, idx[8]);
        for (unsigned k = 0; k < 8; ++k) st.elide_if_dead(idx[k], idx[8]);

        VkOpSpec sp{};
        sp.op = kFusedResidualLayerNorm;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.aux = keep_res ? 256u : 0u;
        for (int b = 0; b < 13; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        const uint32_t rmask = 0x0fu | (1u << 12u);
        const uint32_t wmask = (1u << 4u) | (keep_res ? (1u << 5u) : 0u);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u, rmask, wmask);
        i = idx[8] + 1;
        return true;
    }

    // Fuses Residual Add + RMSNorm Fwd (works in both inference & training!).
    bool try_fuse_residual_rmsnorm(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &sa = st.slots[i].spec;
        if (!vk_is_flat(sa, HE_ADD, sa.count) || sa.count == 0) return false;
        const uint64_t n0 = st.next_op(i + 1);
        if (n0 >= st.count) return false;
        const auto &s0 = st.slots[n0].spec;
        if (!vk_is_flat(s0, HE_SQUARE, sa.count) || s0.a != i) return false;
        const uint64_t total = sa.count;

        uint64_t idx[6];
        idx[0] = n0;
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
        if (!vk_is_col_bcast_2d(s4, HE_MUL, rows, cols) || s4.a != i || s4.b != idx[3]) return false;
        if (!vk_is_row_bcast_2d(s5, HE_MUL, rows, cols) || s5.a != idx[4] || !st.is_external(s5.b, i))
            return false;

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[sa.a], refs[0]) ||
            !resolve_slot(st.slots[s2.b], refs[1]) ||
            !resolve_slot(st.slots[s5.b], refs[2]) ||
            !resolve_slot(st.slots[sa.b], refs[3]) ||
            !resolve_slot(st.slots[idx[5]], refs[4])) {
            return false;
        }
        uint32_t wmask_sp = 0u;
        uint32_t wmask_hz = 1u << 4u;
        for (unsigned k = 0; k < 5; ++k) {
            if (!st.dead_after(idx[k], idx[5])) {
                if (!resolve_slot(st.slots[idx[k]], refs[5 + k])) return false;
                wmask_sp |= (1u << k);
                wmask_hz |= (1u << (5u + k));
            } else {
                refs[5 + k] = refs[4];
            }
        }
        const bool keep_res = !st.dead_after(i, idx[5]);
        refs[10] = refs[4];
        refs[11] = refs[4];
        refs[12] = refs[4];
        if (keep_res) {
            if (!resolve_slot(st.slots[i], refs[10])) return false;
            wmask_sp |= 32u;
            wmask_hz |= (1u << 10u);
        }

        if (!keep_res) st.elide_if_dead(i, idx[5]);
        for (unsigned k = 0; k < 5; ++k) {
            if ((wmask_sp & (1u << k)) == 0u) st.elide_if_dead(idx[k], idx[5]);
        }

        VkOpSpec sp{};
        sp.op = kFusedResidualRmsNorm;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.aux = wmask_sp;
        for (int b = 0; b < 11; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u,
                                    0x0fu, wmask_hz);
        i = idx[5] + 1;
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
        if (!resolve_slot(st.slots[x_slot], refs[0]) ||
            !resolve_slot(st.slots[s4.b], refs[1]) ||
            !resolve_slot(st.slots[s7.b], refs[2]) ||
            !resolve_slot(st.slots[s8.b], refs[3]) ||
            !resolve_slot(st.slots[idx[8]], refs[4])) {
            return false;
        }
        uint32_t wmask = 0u;
        uint32_t wmask_hz = 1u << 4u;
        for (unsigned k = 0; k < 8; ++k) {
            if (!st.dead_after(idx[k], idx[8])) {
                if (!resolve_slot(st.slots[idx[k]], refs[5 + k])) return false;
                wmask |= (1u << k);
                wmask_hz |= (1u << (5u + k));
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

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u,
                                    0x0fu, wmask_hz);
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
        if (!resolve_slot(st.slots[x_slot], refs[0]) ||
            !resolve_slot(st.slots[s2.b], refs[1]) ||
            !resolve_slot(st.slots[s5.b], refs[2]) ||
            !resolve_slot(st.slots[idx[5]], refs[4])) {
            return false;
        }
        refs[3] = refs[0];
        uint32_t wmask = 0u;
        uint32_t wmask_hz = 1u << 4u;
        for (unsigned k = 0; k < 5; ++k) {
            if (!st.dead_after(idx[k], idx[5])) {
                if (!resolve_slot(st.slots[idx[k]], refs[5 + k])) return false;
                wmask |= (1u << k);
                wmask_hz |= (1u << (5u + k));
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

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u,
                                    0x07u, wmask_hz);
        i = idx[5] + 1;
        return true;
    }

    static uint64_t collect_leading_reduce_chain(const VkScheduleState &st, uint64_t first,
                                                 uint64_t op, std::vector<uint64_t> &chain,
                                                 uint64_t &total_rows) {
        chain.clear();
        chain.push_back(first);
        total_rows = st.slots[first].spec.cols;
        uint64_t last = first;
        while (true) {
            const uint64_t nxt = st.next_op(last + 1);
            if (nxt >= st.count) break;
            const auto &sn = st.slots[nxt].spec;
            if (sn.op != op || sn.a != last || sn.count != sn.inner) break;
            total_rows *= sn.cols;
            last = nxt;
            chain.push_back(nxt);
        }
        return last;
    }

    static bool match_norm_dgamma_chain(const VkScheduleState &st, uint64_t s_dyn, uint64_t dy_slot,
                                        uint64_t rows, uint64_t cols, uint64_t &norm_slot,
                                        std::vector<uint64_t> &dg_chain, uint64_t &last_dg) {
        if (s_dyn >= st.count || !vk_is_flat(st.slots[s_dyn].spec, HE_MUL, rows * cols)) return false;
        const auto &sp = st.slots[s_dyn].spec;
        if (sp.a == dy_slot) norm_slot = sp.b;
        else if (sp.b == dy_slot) norm_slot = sp.a;
        else return false;

        const uint64_t dg0 = st.next_op(s_dyn + 1);
        if (dg0 >= st.count || st.slots[dg0].spec.op != HE_SUM || st.slots[dg0].spec.a != s_dyn ||
            st.slots[dg0].spec.count != st.slots[dg0].spec.inner) {
            return false;
        }
        uint64_t dg_rows = 0;
        last_dg = collect_leading_reduce_chain(st, dg0, HE_SUM, dg_chain, dg_rows);
        return dg_rows == rows && st.slots[last_dg].spec.count == cols;
    }

    // Fuses LayerNorm Backward (~20 ops -> 2 concurrent dispatches: dGamma/dBeta + dX!).
    bool try_fuse_layernorm_bwd(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.elide_dead) return false;
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_SUM || s0.count != s0.inner) return false;

        const uint64_t dy_slot = s0.a;
        const uint64_t total = st.slots[dy_slot].spec.count;
        std::vector<uint64_t> db_chain;
        uint64_t rows = 0;
        const uint64_t last_db = collect_leading_reduce_chain(st, i, HE_SUM, db_chain, rows);
        const uint64_t cols = st.slots[last_db].spec.count;
        if (rows < 2 || cols == 0 || rows * cols != total) return false;

        const uint64_t s_dn = st.next_op(last_db + 1);
        const uint64_t s_dyn = s_dn < st.count ? st.next_op(s_dn + 1) : st.count;
        if (s_dyn >= st.count) return false;
        const auto &sp_dn = st.slots[s_dn].spec;
        if (!vk_is_row_bcast_2d(sp_dn, HE_MUL, rows, cols) || sp_dn.a != dy_slot) return false;
        const uint64_t gamma_slot = sp_dn.b;
        if (!st.is_external(gamma_slot, i)) return false;

        uint64_t norm_slot = 0, last_dg = 0;
        std::vector<uint64_t> dg_chain;
        if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg) ||
            !st.is_external(norm_slot, i)) {
            return false;
        }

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

        if (!vk_is_col_bcast_2d(sp0, HE_DIV, rows, cols) || sp0.a != s_dn) return false;
        const uint64_t dev_slot = sp0.b;
        if (!st.is_external(dev_slot, i)) return false;
        if (!vk_is_col_bcast_2d(sp1, HE_DIV, rows, cols) ||
            sp1.a != norm_slot || sp1.b != dev_slot) {
            return false;
        }
        if (!vk_is_flat(sp2, HE_MUL, total) ||
            !((sp2.a == s_dn && sp2.b == k[1]) || (sp2.a == k[1] && sp2.b == s_dn))) {
            return false;
        }
        if (!vk_is_flat(sp3, HE_NEG, total) || sp3.a != k[2]) return false;
        if (sp4.op != HE_SUM || sp4.a != k[3] || sp4.count != rows || sp4.cols != cols ||
            sp4.inner != 1) {
            return false;
        }
        if (!vk_is_flat(sp5, HE_ADD, rows) || sp5.a != dev_slot || sp5.b != dev_slot) return false;
        if (!vk_is_flat(sp6, HE_DIV, rows) || sp6.a != k[4] || sp6.b != k[5]) return false;
        if (!vk_is_right_scalar(sp7, HE_MUL, rows) || sp7.a != k[6]) return false;
        const uint64_t scale1_slot = sp7.b;
        if (!st.is_external(scale1_slot, i)) return false;
        if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
            sp8.left[0] != 1 || sp8.left[1] != 0 || sp8.a != k[7]) {
            return false;
        }
        if (!vk_is_flat(sp9, HE_ADD, total) || sp9.a != sp9.b) return false;
        const uint64_t centered_slot = sp9.a;
        const auto &sp_norm = st.slots[norm_slot].spec;
        if (!vk_is_col_bcast_2d(sp_norm, HE_DIV, rows, cols) ||
            sp_norm.a != centered_slot || sp_norm.b != dev_slot) {
            return false;
        }
        const auto &sp_cent = st.slots[centered_slot].spec;
        if (!vk_is_col_bcast_2d(sp_cent, HE_SUB, rows, cols)) return false;
        const uint64_t orig_x_slot = sp_cent.a;
        const uint64_t orig_mean_slot = sp_cent.b;
        const auto &sp_mean = st.slots[orig_mean_slot].spec;
        if (sp_mean.op != HE_MEAN || sp_mean.a != orig_x_slot ||
            sp_mean.count != rows || sp_mean.cols != cols || sp_mean.inner != 1) {
            return false;
        }
        if (!vk_is_flat(sp10, HE_MUL, total) ||
            !((sp10.a == k[8] && sp10.b == k[9]) || (sp10.a == k[9] && sp10.b == k[8]))) {
            return false;
        }
        if (!vk_is_flat(sp11, HE_ADD, total) ||
            !((sp11.a == k[0] && sp11.b == k[10]) || (sp11.a == k[10] && sp11.b == k[0]))) {
            return false;
        }
        if (!vk_is_flat(sp12, HE_NEG, total) || sp12.a != k[11]) return false;
        if (sp13.op != HE_SUM || sp13.a != k[12] || sp13.count != rows || sp13.cols != cols ||
            sp13.inner != 1) {
            return false;
        }
        if (!vk_is_right_scalar(sp14, HE_MUL, rows) || sp14.a != k[13]) return false;
        const uint64_t scale2_slot = sp14.b;
        if (!st.is_external(scale2_slot, i)) return false;
        if (sp15.op != HE_GATHER || sp15.rank != 2 || sp15.dims[0] != rows || sp15.dims[1] != cols ||
            sp15.left[0] != 1 || sp15.left[1] != 0 || sp15.a != k[14]) {
            return false;
        }
        if (!vk_is_flat(sp16, HE_ADD, total) ||
            !((sp16.a == k[11] && sp16.b == k[15]) || (sp16.a == k[15] && sp16.b == k[11]))) {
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

        VkBufRef r_dy{}, r_norm{}, r_dev{}, r_gam{}, r_s1{}, r_s2{}, r_db{}, r_dg{}, r_dx{};
        if (!resolve_slot(st.slots[dy_slot], r_dy) ||
            !resolve_slot(st.slots[norm_slot], r_norm) ||
            !resolve_slot(st.slots[dev_slot], r_dev) ||
            !resolve_slot(st.slots[gamma_slot], r_gam) ||
            !resolve_slot(st.slots[scale1_slot], r_s1) ||
            !resolve_slot(st.slots[scale2_slot], r_s2) ||
            !resolve_slot(st.slots[last_db], r_db) ||
            !resolve_slot(st.slots[last_dg], r_dg) ||
            !resolve_slot(st.slots[k[16]], r_dx)) {
            return false;
        }

        for (size_t j = 0; j + 1 < db_chain.size(); ++j) st.elided_slots[db_chain[j]] = 1;
        for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
        st.elided_slots[s_dn] = 1;
        st.elided_slots[s_dyn] = 1;
        for (unsigned j = 0; j < 16; ++j) st.elided_slots[k[j]] = 1;

        // Dispatch 1: dGamma & dBeta (coalesced 32x8 column reduction).
        VkBufRef refs1[13]{};
        refs1[0] = r_dy;
        refs1[1] = r_norm;
        refs1[2] = r_dy;
        refs1[3] = r_dy;
        refs1[4] = r_dg;
        refs1[5] = r_db;
        for (int b = 6; b < 13; ++b) refs1[b] = r_dg;
        VkOpSpec sp_dgb{};
        sp_dgb.op = kFusedNormBwdDgb;
        sp_dgb.rows = vk_u64(rows);
        sp_dgb.cols = vk_u64(cols);
        sp_dgb.aux = 1u; // write both dGamma and dBeta
        for (int b = 0; b < 6; ++b) sp_dgb.dims[b] = vk_u64(refs1[b].sub_off);
        err = record_fused_dispatch(rc, pipe_fused, refs1, sp_dgb,
                                    clamp_x((cols + 31u) / 32u), 1u, 1u,
                                    0x03u, (1u << 4u) | (1u << 5u));
        if (err == HE_OK) {
            // Dispatch 2: dX (runs concurrently with dGamma/dBeta!).
            VkBufRef refs2[13]{};
            refs2[0] = r_dy;
            refs2[1] = r_gam;
            refs2[2] = r_norm;
            refs2[3] = r_dev;
            refs2[4] = r_dx;
            refs2[5] = r_s1;
            refs2[6] = r_s2;
            for (int b = 7; b < 13; ++b) refs2[b] = r_dx;
            VkOpSpec sp_dx{};
            sp_dx.op = kFusedLayerNormBwdDx;
            sp_dx.rows = vk_u64(rows);
            sp_dx.cols = vk_u64(cols);
            for (int b = 0; b < 7; ++b) sp_dx.dims[b] = vk_u64(refs2[b].sub_off);
            err = record_fused_dispatch(rc, pipe_fused, refs2, sp_dx,
                                        groups_rows(rows), 1u, 1u,
                                        0x0fu | (1u << 5u) | (1u << 6u), 1u << 4u);
        }
        i = end_slot + 1;
        return true;
    }

    // Fuses RMSNorm Backward (~14 ops -> 2 concurrent dispatches: dGamma + dX!).
    bool try_fuse_rmsnorm_bwd(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.elide_dead) return false;
        const auto &s_dn = st.slots[i].spec;
        if (s_dn.op != HE_MUL || s_dn.rank != 2 || s_dn.left[0] != s_dn.dims[1] ||
            s_dn.left[1] != 1 || s_dn.right[0] != 0 || s_dn.right[1] != 1) {
            return false;
        }
        const uint64_t rows = s_dn.dims[0], cols = s_dn.dims[1], total = rows * cols;
        if (rows < 2 || cols == 0) return false;
        const uint64_t dy_slot = s_dn.a;
        const uint64_t scale_slot = s_dn.b;

        const uint64_t s_dyn = st.next_op(i + 1);
        uint64_t norm_slot = 0, last_dg = 0;
        std::vector<uint64_t> dg_chain;
        if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg) ||
            !st.is_external(norm_slot, i)) {
            return false;
        }

        uint64_t k[12];
        uint64_t cur = st.next_op(last_dg + 1);
        for (unsigned j = 0; j < 12; ++j) {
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

        if (!vk_is_col_bcast_2d(sp0, HE_MUL, rows, cols) || sp0.a != i) return false;
        const uint64_t inv_rms_slot = sp0.b;
        if (!st.is_external(inv_rms_slot, i)) return false;
        if (!vk_is_flat(sp1, HE_MUL, total)) return false;
        uint64_t x_slot = 0;
        if (sp1.a == i) x_slot = sp1.b;
        else if (sp1.b == i) x_slot = sp1.a;
        else return false;
        if (!st.is_external(x_slot, i)) return false;

        const auto &sp_norm = st.slots[norm_slot].spec;
        if (!vk_is_col_bcast_2d(sp_norm, HE_MUL, rows, cols) ||
            sp_norm.a != x_slot || sp_norm.b != inv_rms_slot) {
            return false;
        }
        if (sp2.op != HE_SUM || sp2.a != k[1] || sp2.count != rows || sp2.cols != cols ||
            sp2.inner != 1) {
            return false;
        }
        if (!vk_is_flat(sp3, HE_SQUARE, rows) || sp3.a != inv_rms_slot) return false;
        if (!vk_is_flat(sp4, HE_MUL, rows) ||
            !((sp4.a == k[3] && sp4.b == inv_rms_slot) ||
              (sp4.a == inv_rms_slot && sp4.b == k[3]))) {
            return false;
        }
        if (!vk_is_right_scalar(sp5, HE_MUL, rows) || sp5.a != k[4]) return false;
        const uint64_t coeff1_slot = sp5.b;
        if (!st.is_external(coeff1_slot, i)) return false;
        if (!vk_is_flat(sp6, HE_MUL, rows) ||
            !((sp6.a == k[2] && sp6.b == k[5]) || (sp6.a == k[5] && sp6.b == k[2]))) {
            return false;
        }
        if (!vk_is_right_scalar(sp7, HE_MUL, rows) || sp7.a != k[6]) return false;
        const uint64_t coeff2_slot = sp7.b;
        if (!st.is_external(coeff2_slot, i)) return false;
        if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
            sp8.left[0] != 1 || sp8.left[1] != 0 || sp8.a != k[7]) {
            return false;
        }
        if (!vk_is_flat(sp9, HE_ADD, total) || sp9.a != x_slot || sp9.b != x_slot) return false;
        if (!vk_is_flat(sp10, HE_MUL, total) ||
            !((sp10.a == k[8] && sp10.b == k[9]) || (sp10.a == k[9] && sp10.b == k[8]))) {
            return false;
        }
        if (!vk_is_flat(sp11, HE_ADD, total) ||
            !((sp11.a == k[0] && sp11.b == k[10]) || (sp11.a == k[10] && sp11.b == k[0]))) {
            return false;
        }

        const uint64_t end_slot = k[11];
        for (size_t j = 0; j + 1 < dg_chain.size(); ++j)
            if (!st.dead_after(dg_chain[j], end_slot)) return false;
        if (!st.dead_after(i, end_slot) || !st.dead_after(s_dyn, end_slot)) return false;
        for (unsigned j = 0; j < 11; ++j)
            if (!st.dead_after(k[j], end_slot)) return false;

        VkBufRef r_dy{}, r_norm{}, r_inv{}, r_gam{}, r_c1{}, r_c2{}, r_dg{}, r_dx{};
        if (!resolve_slot(st.slots[dy_slot], r_dy) ||
            !resolve_slot(st.slots[norm_slot], r_norm) ||
            !resolve_slot(st.slots[inv_rms_slot], r_inv) ||
            !resolve_slot(st.slots[scale_slot], r_gam) ||
            !resolve_slot(st.slots[coeff1_slot], r_c1) ||
            !resolve_slot(st.slots[coeff2_slot], r_c2) ||
            !resolve_slot(st.slots[last_dg], r_dg) ||
            !resolve_slot(st.slots[k[11]], r_dx)) {
            return false;
        }

        for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
        st.elided_slots[i] = 1;
        st.elided_slots[s_dyn] = 1;
        for (unsigned j = 0; j < 11; ++j) st.elided_slots[k[j]] = 1;

        VkBufRef refs1[13]{};
        refs1[0] = r_dy;
        refs1[1] = r_norm;
        refs1[2] = r_dy;
        refs1[3] = r_dy;
        refs1[4] = r_dg;
        for (int b = 5; b < 13; ++b) refs1[b] = r_dg;
        VkOpSpec sp_dgb{};
        sp_dgb.op = kFusedNormBwdDgb;
        sp_dgb.rows = vk_u64(rows);
        sp_dgb.cols = vk_u64(cols);
        sp_dgb.aux = 0u; // dGamma only
        for (int b = 0; b < 5; ++b) sp_dgb.dims[b] = vk_u64(refs1[b].sub_off);
        err = record_fused_dispatch(rc, pipe_fused, refs1, sp_dgb,
                                    clamp_x((cols + 31u) / 32u), 1u, 1u,
                                    0x03u, 1u << 4u);
        if (err == HE_OK) {
            VkBufRef refs2[13]{};
            refs2[0] = r_dy;
            refs2[1] = r_gam;
            refs2[2] = r_norm;
            refs2[3] = r_inv;
            refs2[4] = r_dx;
            refs2[5] = r_c1;
            refs2[6] = r_c2;
            for (int b = 7; b < 13; ++b) refs2[b] = r_dx;
            VkOpSpec sp_dx{};
            sp_dx.op = kFusedRmsNormBwdDx;
            sp_dx.rows = vk_u64(rows);
            sp_dx.cols = vk_u64(cols);
            for (int b = 0; b < 7; ++b) sp_dx.dims[b] = vk_u64(refs2[b].sub_off);
            err = record_fused_dispatch(rc, pipe_fused, refs2, sp_dx,
                                        groups_rows(rows), 1u, 1u,
                                        0x0fu | (1u << 5u) | (1u << 6u), 1u << 4u);
        }
        i = end_slot + 1;
        return true;
    }

    // Fuses Softmax Backward (+ optional scale): dX = (dP * P - P * sum(dP * P)) * scale.
    bool try_fuse_softmax_bwd(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!vk_is_flat(s0, HE_MUL, n) || n == 0) return false;

        const uint64_t n1 = st.next_op(i + 1);
        const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
        const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
        if (n3 >= st.count) return false;

        const auto &s1 = st.slots[n1].spec;
        const auto &s2 = st.slots[n2].spec;
        const auto &s3 = st.slots[n3].spec;
        if (s1.op != HE_SUM || s1.a != i || s1.inner != 1 || s1.cols == 0 ||
            s1.count * s1.cols != n) {
            return false;
        }
        const uint64_t rows = s1.count, cols = s1.cols;
        if (!vk_is_col_bcast_2d(s2, HE_MUL, rows, cols) || s2.b != n1) return false;

        uint64_t dp_slot = 0, probs_slot = s2.a;
        if (s0.a == probs_slot) dp_slot = s0.b;
        else if (s0.b == probs_slot) dp_slot = s0.a;
        else return false;

        if (!vk_is_flat(s3, HE_SUB, n) || s3.a != i || s3.b != n2) return false;

        uint64_t end_slot = n3;
        bool has_scale = false;
        uint64_t scale_slot = 0;
        const uint64_t n4 = st.next_op(n3 + 1);
        if (n4 < st.count && vk_is_right_scalar(st.slots[n4].spec, HE_MUL, n) &&
            st.slots[n4].spec.a == n3 && st.is_external(st.slots[n4].spec.b, i) &&
            st.dead_after(n3, n4)) {
            has_scale = true;
            scale_slot = st.slots[n4].spec.b;
            end_slot = n4;
        }
        if (!st.dead_after(i, end_slot) || !st.dead_after(n1, end_slot) ||
            !st.dead_after(n2, end_slot)) {
            return false;
        }

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[dp_slot], refs[0]) ||
            !resolve_slot(st.slots[probs_slot], refs[1]) ||
            !resolve_slot(st.slots[end_slot], refs[4])) {
            return false;
        }
        refs[2] = refs[0];
        if (has_scale && !resolve_slot(st.slots[scale_slot], refs[2])) return false;
        refs[3] = refs[0];
        for (int b = 5; b < 13; ++b) refs[b] = refs[4];

        st.elided_slots[i] = 1;
        st.elided_slots[n1] = 1;
        st.elided_slots[n2] = 1;
        if (has_scale) st.elided_slots[n3] = 1;

        VkOpSpec sp{};
        sp.op = kFusedSoftmaxBwd;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.aux = has_scale ? 1u : 0u;
        for (int b = 0; b < 5; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        const uint32_t rmask = 0x03u | (has_scale ? (1u << 2u) : 0u);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u,
                                    rmask, 1u << 4u);
        i = end_slot + 1;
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
        if (!resolve_slot(st.slots[x_slot], refs[0]) ||
            !resolve_slot(st.slots[scale_slot], refs[1]) ||
            !resolve_slot(st.slots[exp_slot], refs[4])) {
            return false;
        }
        if (has_mask) {
            if (!resolve_slot(st.slots[mask_slot], refs[2])) return false;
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
        if (w_scaled && !resolve_slot(st.slots[i], refs[5])) return false;
        if (w_masked && !resolve_slot(st.slots[n1], refs[6])) return false;
        if (w_log && !resolve_slot(st.slots[ls_slot], refs[7])) return false;
        for (int b = 8; b < 13; ++b) refs[b] = refs[4];

        if (!w_scaled) st.elide_if_dead(i, exp_slot);
        if (has_mask && !w_masked) st.elide_if_dead(n1, exp_slot);
        if (!w_log) st.elide_if_dead(ls_slot, exp_slot);

        uint32_t fl = 1u;
        uint32_t rmask = 0x03u;
        uint32_t wmask = 1u << 4u;
        if (has_mask) { fl |= 2u; rmask |= (1u << 2u); }
        if (w_scaled) { fl |= 4u; wmask |= (1u << 5u); }
        if (w_masked) { fl |= 8u; wmask |= (1u << 6u); }
        if (w_log) { fl |= 16u; wmask |= (1u << 7u); }

        VkOpSpec sp{};
        sp.op = kFusedSoftmax;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.inner = vk_u64(mask_rows);
        sp.aux = fl;
        for (int b = 0; b < 8; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u, rmask, wmask);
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
        if (!resolve_slot(st.slots[s.a], refs[0]) ||
            !resolve_slot(st.slots[n1], refs[4])) {
            return false;
        }
        refs[1] = refs[0];
        refs[2] = refs[0];
        refs[3] = refs[0];
        const bool w_log = !st.dead_after(i, n1);
        refs[5] = refs[4];
        refs[6] = refs[4];
        refs[7] = refs[4];
        if (w_log && !resolve_slot(st.slots[i], refs[7])) return false;
        for (int b = 8; b < 13; ++b) refs[b] = refs[4];
        if (!w_log) st.elide_if_dead(i, n1);

        VkOpSpec sp{};
        sp.op = kFusedSoftmax;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(cols);
        sp.inner = vk_u64(1u);
        sp.aux = w_log ? 16u : 0u;
        for (int b = 0; b < 8; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);

        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u,
                                    0x01u, (1u << 4u) | (w_log ? (1u << 7u) : 0u));
        i = n1 + 1;
        return true;
    }

    // Fuses SwiGLU: silu(gate) * up.
    bool try_fuse_swiglu(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s0 = st.slots[i].spec;
        if (!vk_is_flat(s0, HE_SILU, s0.count) || s0.count == 0) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !vk_is_flat(st.slots[n1].spec, HE_MUL, s0.count)) return false;
        const auto &s1 = st.slots[n1].spec;
        uint64_t up_slot = 0;
        if (s1.a == i) up_slot = s1.b;
        else if (s1.b == i) up_slot = s1.a;
        else return false;
        if (!st.is_external(up_slot, i) || !st.dead_after(i, n1)) return false;

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[s0.a], refs[0]) ||
            !resolve_slot(st.slots[up_slot], refs[1]) ||
            !resolve_slot(st.slots[n1], refs[4])) {
            return false;
        }
        refs[2] = refs[0];
        refs[3] = refs[0];
        for (int b = 5; b < 13; ++b) refs[b] = refs[4];
        st.elide_if_dead(i, n1);

        VkOpSpec sp{};
        sp.op = kFusedSwiGLU;
        sp.count = vk_u64(s0.count);
        for (int b = 0; b < 5; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_1d(s0.count), 1u, 1u,
                                    0x03u, 1u << 4u);
        i = n1 + 1;
        return true;
    }

    // Fuses standalone BiasAdd (row-bcast) + Activation (when not already fused into GEMM).
    bool try_fuse_bias_act(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_ADD || s0.rank < 2 || s0.count == 0) return false;
        const uint64_t cols = s0.dims[s0.rank - 1];
        if (!vk_is_row_bcast_last(s0, HE_ADD, s0.count, cols)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count) return false;
        const uint32_t act = vk_gemm_act_code(st.slots[n1].spec.op);
        if (act == 0u || !vk_is_flat(st.slots[n1].spec, st.slots[n1].spec.op, s0.count) ||
            st.slots[n1].spec.a != i || !st.dead_after(i, n1)) {
            return false;
        }

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[s0.a], refs[0]) ||
            !resolve_slot(st.slots[s0.b], refs[1]) ||
            !resolve_slot(st.slots[n1], refs[4])) {
            return false;
        }
        refs[2] = refs[0];
        refs[3] = refs[0];
        for (int b = 5; b < 13; ++b) refs[b] = refs[4];
        st.elide_if_dead(i, n1);

        VkOpSpec sp{};
        sp.op = kFusedBiasAct;
        sp.count = vk_u64(s0.count);
        sp.cols = vk_u64(cols);
        sp.aux = act;
        for (int b = 0; b < 5; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_1d(s0.count), 1u, 1u,
                                    0x03u, 1u << 4u);
        i = n1 + 1;
        return true;
    }

    // --- Fused Optimizer Helpers & Matchers ---

    bool copy_opt_scalars(VkRecordCtx &rc, const Slot *slots,
                          const uint64_t *scalar_slots, unsigned n_scalars,
                          uint32_t &out_base) {
        if (n_scalars > 16u) return false;
        // Deduplicate identical scalar sets across consecutive optimizer steps (SSA invariant!).
        for (const auto &ce : rc.opt_scalar_cache) {
            if (ce.n == n_scalars &&
                std::memcmp(ce.slots, scalar_slots, n_scalars * sizeof(uint64_t)) == 0) {
                out_base = ce.base;
                return true;
            }
        }
        if (rc.opt_scalars_used + 16u > rc.opt_scalars_cap) return false;
        VkBufRef resolved[16]{};
        for (unsigned k = 0; k < n_scalars; ++k) {
            if (!resolve_slot(slots[scalar_slots[k]], resolved[k])) return false;
        }
        out_base = rc.opt_scalars_used;
        rc.opt_scalars_used += 16u;
        for (unsigned k = 0; k < n_scalars; ++k) {
            record_copy(rc, resolved[k].buf, resolved[k].total_byte_off,
                        rc.opt_scalars_buf,
                        static_cast<uint64_t>(out_base + k) * sizeof(float),
                        sizeof(float));
        }
        VkOptScalarCacheEntry ce{};
        ce.n = n_scalars;
        ce.base = out_base;
        std::memcpy(ce.slots, scalar_slots, n_scalars * sizeof(uint64_t));
        rc.opt_scalar_cache.push_back(ce);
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

    int dispatch_fused_opt(VkRecordCtx &rc, uint32_t opt_op, uint64_t n, uint32_t flags,
                           uint32_t scalar_base, VkBufRef refs[13], uint32_t gx,
                           uint32_t read_mask, uint32_t write_mask) {
        refs[9] = make_raw_ref(rc.opt_scalars_buf,
                               static_cast<uint64_t>(scalar_base) * sizeof(float),
                               16u * sizeof(float));
        refs[10] = make_raw_ref(invalid_buf, 0u, sizeof(uint32_t));
        refs[11] = refs[10];
        refs[12] = refs[10];
        VkOpSpec sp{};
        sp.op = opt_op;
        sp.count = vk_u64(n);
        sp.aux = flags;
        sp.left[0] = vk_u64(scalar_base);
        for (int b = 0; b < 10; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);
        return record_fused_dispatch(rc, pipe_optimizer, refs, sp, gx, 1u, 1u,
                                     read_mask | (1u << 9u), write_mask, 1u << 10u);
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
        if (!resolve_slot(st.slots[i], refs[5]) ||
            !resolve_slot(st.slots[k1], refs[6]) ||
            !resolve_slot(st.slots[k2], refs[7]) ||
            !resolve_slot(st.slots[k3], refs[8])) {
            return false;
        }
        const uint64_t sc_slots[5] = {s0.a, s0.b, s1.a, s2.a, s2.b};
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 5, sb)) return false;

        const VkBufRef sc_r = make_raw_ref(rc.opt_scalars_buf);
        for (int b = 0; b < 5; ++b) refs[b] = sc_r;

        const uint32_t fl = (st.consume_update_check(i) ? 1u : 0u) |
                            (st.consume_update_check(k2) ? 2u : 0u);
        err = dispatch_fused_opt(rc, kOptAdamPowers, 1u, fl, sb, refs, 1u,
                                 0u, (1u << 5u) | (1u << 6u) | (1u << 7u) | (1u << 8u));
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
        if (!resolve_slot(st.slots[grad], refs[0]) ||
            !resolve_slot(st.slots[o3.a], refs[1]) ||
            !resolve_slot(st.slots[o5.a], refs[2]) ||
            !resolve_slot(st.slots[w_in], refs[4]) ||
            !resolve_slot(st.slots[idx[4]], refs[5]) ||
            !resolve_slot(st.slots[idx[6]], refs[6]) ||
            !resolve_slot(st.slots[w_out], refs[8])) {
            return false;
        }
        const uint64_t sc_slots[9] = {
            o1.b, o2.b, o3.b, o5.b, o7.b, o8.b, o10.b, lr_slot, has_wd ? wd_slot : lr_slot
        };
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 9, sb)) return false;

        refs[3] = refs[2];
        refs[7] = refs[6];

        for (unsigned k = 0; k < 12; ++k) {
            if (k != 4 && k != 6) st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (has_wd ? 1u : 0u) |
                            (st.consume_update_check(idx[4]) ? 2u : 0u) |
                            (st.consume_update_check(idx[6]) ? 4u : 0u) |
                            (st.consume_update_check(w_out) ? 8u : 0u);
        err = dispatch_fused_opt(rc, kOptAdam, n, fl, sb, refs, groups_1d_2x(n),
                                 (1u << 0u) | (1u << 1u) | (1u << 2u) | (1u << 4u),
                                 (1u << 5u) | (1u << 6u) | (1u << 8u));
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
        if (!resolve_slot(st.slots[grad], refs[0]) ||
            !resolve_slot(st.slots[o3.a], refs[1]) ||
            !resolve_slot(st.slots[o5.a], refs[2]) ||
            !resolve_slot(st.slots[o8.a], refs[3]) ||
            !resolve_slot(st.slots[w_in], refs[4]) ||
            !resolve_slot(st.slots[idx[4]], refs[5]) ||
            !resolve_slot(st.slots[idx[6]], refs[6]) ||
            !resolve_slot(st.slots[idx[8]], refs[7]) ||
            !resolve_slot(st.slots[w_out], refs[8])) {
            return false;
        }
        const uint64_t sc_slots[9] = {
            o1.b, o2.b, o3.b, o5.b, o7.b, o9.b, o11.b, lr_slot, has_wd ? wd_slot : lr_slot
        };
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 9, sb)) return false;

        for (unsigned k = 0; k < 13; ++k) {
            if (k != 4 && k != 6 && k != 8) st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (has_wd ? 1u : 0u) |
                            (st.consume_update_check(idx[4]) ? 2u : 0u) |
                            (st.consume_update_check(idx[6]) ? 4u : 0u) |
                            (st.consume_update_check(idx[8]) ? 8u : 0u) |
                            (st.consume_update_check(w_out) ? 16u : 0u);
        err = dispatch_fused_opt(rc, kOptAmsgrad, n, fl, sb, refs, groups_1d(n),
                                 0x1fu, (1u << 5u) | (1u << 6u) | (1u << 7u) | (1u << 8u));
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
        if (!resolve_slot(st.slots[grad], refs[0]) ||
            !resolve_slot(st.slots[m_in], refs[1]) ||
            !resolve_slot(st.slots[w_in], refs[4]) ||
            !resolve_slot(st.slots[idx[6]], refs[5]) ||
            !resolve_slot(st.slots[w_out], refs[8])) {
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

        for (unsigned k = 0; k < 6; ++k) st.elide_if_dead(idx[k], end_pos);
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (has_wd ? 1u : 0u) |
                            (st.consume_update_check(idx[6]) ? 2u : 0u) |
                            (st.consume_update_check(w_out) ? 4u : 0u);
        err = dispatch_fused_opt(rc, kOptLion, n, fl, sb, refs, groups_1d(n),
                                 (1u << 0u) | (1u << 1u) | (1u << 4u),
                                 (1u << 5u) | (1u << 8u));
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
        if (!resolve_slot(st.slots[grad], refs[0]) ||
            !resolve_slot(st.slots[sq_in], refs[1]) ||
            !resolve_slot(st.slots[w_in], refs[4]) ||
            !resolve_slot(st.slots[sq_out], refs[5]) ||
            !resolve_slot(st.slots[w_out], refs[8])) {
            return false;
        }
        refs[2] = refs[1];
        refs[6] = refs[5];
        if (centered &&
            (!resolve_slot(st.slots[gavg_in], refs[2]) ||
             !resolve_slot(st.slots[gavg_out], refs[6]))) {
            return false;
        }
        refs[3] = refs[1];
        refs[7] = refs[5];
        if (has_mom &&
            (!resolve_slot(st.slots[mom_in], refs[3]) ||
             !resolve_slot(st.slots[mom_out], refs[7]))) {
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

        for (uint64_t ds : dead_slots) st.elide_if_dead(ds, end_pos);
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (centered ? 1u : 0u) | (has_mom ? 2u : 0u) | (has_wd ? 4u : 0u) |
                            (st.consume_update_check(sq_out) ? 8u : 0u) |
                            ((centered && st.consume_update_check(gavg_out)) ? 16u : 0u) |
                            ((has_mom && st.consume_update_check(mom_out)) ? 32u : 0u) |
                            (st.consume_update_check(w_out) ? 64u : 0u);
        const uint32_t rmask = (1u << 0u) | (1u << 1u) | (1u << 4u) |
                               (centered ? (1u << 2u) : 0u) | (has_mom ? (1u << 3u) : 0u);
        const uint32_t wmask = (1u << 5u) | (1u << 8u) |
                               (centered ? (1u << 6u) : 0u) | (has_mom ? (1u << 7u) : 0u);
        err = dispatch_fused_opt(rc, kOptRmsprop, n, fl, sb, refs, groups_1d(n), rmask, wmask);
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
        if (!resolve_slot(st.slots[grad], refs[0]) ||
            !resolve_slot(st.slots[o1.a], refs[1]) ||
            !resolve_slot(st.slots[w_in], refs[4]) ||
            !resolve_slot(st.slots[idx[1]], refs[5]) ||
            !resolve_slot(st.slots[w_out], refs[8])) {
            return false;
        }
        const uint64_t sc_slots[3] = {o3.b, lr_slot, has_wd ? wd_slot : lr_slot};
        uint32_t sb = 0;
        if (!copy_opt_scalars(rc, st.slots, sc_slots, 3, sb)) return false;

        refs[2] = refs[1];
        refs[3] = refs[1];
        refs[6] = refs[5];
        refs[7] = refs[5];

        for (unsigned k = 0; k < 5; ++k) {
            if (k != 1) st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t fl = (has_wd ? 1u : 0u) |
                            (st.consume_update_check(idx[1]) ? 2u : 0u) |
                            (st.consume_update_check(w_out) ? 4u : 0u);
        err = dispatch_fused_opt(rc, kOptAdagrad, n, fl, sb, refs, groups_1d(n),
                                 (1u << 0u) | (1u << 1u) | (1u << 4u),
                                 (1u << 5u) | (1u << 8u));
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
            if (!resolve_slot(st.slots[grad_s], refs[0]) ||
                !resolve_slot(st.slots[w_in_s], refs[4]) ||
                !resolve_slot(st.slots[w_out_s], refs[8])) {
                return false;
            }
            refs[1] = refs[0];
            refs[5] = refs[8];
            if (has_mom &&
                (!resolve_slot(st.slots[m_in_s], refs[1]) ||
                 !resolve_slot(st.slots[m_out_s], refs[5]))) {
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

            for (unsigned e = 0; e < elide_n; ++e) st.elide_if_dead(elide_list[e], end_pos);
            const uint32_t fl = (has_mom ? 1u : 0u) | (has_wd ? 2u : 0u) |
                                ((has_mom && st.consume_update_check(m_out_s)) ? 4u : 0u) |
                                (st.consume_update_check(w_out_s) ? 8u : 0u);
            const uint32_t rmask = (1u << 0u) | (1u << 4u) | (has_mom ? (1u << 1u) : 0u);
            const uint32_t wmask = (1u << 8u) | (has_mom ? (1u << 5u) : 0u);
            err = dispatch_fused_opt(rc, kOptSgd, n, fl, sb, refs, groups_1d(n), rmask, wmask);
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

    // --- Additional fusion passes (cross_entropy_rows, bias_permute_0213, mse_fwd_bwd, relu_bwd, flat_pair, adam_multi/sgd_multi, mlp2_train) ---

    bool try_fuse_cross_entropy_rows(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_LOG_SOFTMAX || s0.inner != 1 || st.slots[i].dtype != HE_DTYPE_F32) return false;
        const uint64_t n1 = st.next_op(i + 1);
        const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
        if (n2 >= st.count) return false;
        const auto &s1 = st.slots[n1].spec;
        const auto &s2 = st.slots[n2].spec;
        if (!vk_is_flat(s1, HE_MUL, s0.count) || st.slots[n1].dtype != HE_DTYPE_F32) return false;
        uint64_t tgt_slot = 0;
        if (s1.a == i) tgt_slot = s1.b;
        else if (s1.b == i) tgt_slot = s1.a;
        else return false;
        const uint64_t x_slot = s0.a;
        const uint64_t rows = s0.count / s0.cols;
        if (s2.op != HE_SUM || s2.a != n1 || s2.inner != 1 || s2.cols != s0.cols ||
            s2.count != rows || st.slots[x_slot].dtype != HE_DTYPE_F32 ||
            st.slots[tgt_slot].dtype != HE_DTYPE_F32 || st.slots[n2].dtype != HE_DTYPE_F32) return false;
        if (!st.dead_after(n1, n2)) return false;

        const bool keep_lp = !st.dead_after(i, n2);
        std::vector<uint64_t> writes = {n2};
        if (keep_lp) writes.push_back(i);
        if (!st.pool_fusion_safe({x_slot, tgt_slot}, writes)) return false;

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[x_slot], refs[0]) ||
            !resolve_slot(st.slots[tgt_slot], refs[1]) ||
            !resolve_slot(st.slots[i], refs[4]) ||
            !resolve_slot(st.slots[n2], refs[5])) return false;
        refs[2] = refs[0]; refs[3] = refs[0];
        for (int b = 6; b < 13; ++b) refs[b] = refs[5];

        if (!keep_lp) st.elided_slots[i] = 1;
        st.elided_slots[n1] = 1;

        VkOpSpec sp{};
        sp.op = kFusedCrossEntropyRows;
        sp.aux = keep_lp ? 1u : 0u;
        sp.rows = vk_u64(rows);
        sp.cols = vk_u64(s0.cols);
        sp.dims[0] = vk_u64(refs[0].sub_off);
        sp.dims[1] = vk_u64(refs[1].sub_off);
        sp.dims[4] = vk_u64(refs[4].sub_off);
        sp.dims[5] = vk_u64(refs[5].sub_off);
        const uint32_t wmask = (1u << 5u) | (keep_lp ? (1u << 4u) : 0u);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_rows(rows), 1u, 1u, 0x3u, wmask);
        i = n2 + 1;
        return true;
    }

    bool try_fuse_bias_permute_0213(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s0 = st.slots[i].spec;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count) return false;
        uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        if (!vk_match_permute_0213(st.slots[n1].spec, d0, d1, d2, d3)) return false;
        if (st.slots[n1].spec.a != i) return false;
        if (!vk_is_row_bcast_2d(s0, HE_ADD, d0 * d2, d1 * d3)) return false;
        const uint64_t x_slot = s0.a, b_slot = s0.b;
        if (st.slots[x_slot].dtype != HE_DTYPE_F32 || st.slots[b_slot].dtype != HE_DTYPE_F32 ||
            st.slots[i].dtype != HE_DTYPE_F32 || st.slots[n1].dtype != HE_DTYPE_F32) return false;

        const bool keep_mid = !st.dead_after(i, n1);
        std::vector<uint64_t> writes = {n1};
        if (keep_mid) writes.push_back(i);
        if (!st.pool_fusion_safe({x_slot, b_slot}, writes)) return false;

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[x_slot], refs[0]) ||
            !resolve_slot(st.slots[b_slot], refs[1]) ||
            !resolve_slot(st.slots[i], refs[4]) ||
            !resolve_slot(st.slots[n1], refs[5])) return false;
        refs[2] = refs[0]; refs[3] = refs[0];
        for (int b = 6; b < 13; ++b) refs[b] = refs[5];

        if (!keep_mid) st.elided_slots[i] = 1;

        VkOpSpec sp{};
        sp.op = kFusedBiasPermute0213;
        sp.aux = keep_mid ? 1u : 0u;
        sp.left[0] = vk_u64(d0); sp.left[1] = vk_u64(d1);
        sp.left[2] = vk_u64(d2); sp.left[3] = vk_u64(d3);
        sp.dims[0] = vk_u64(refs[0].sub_off); sp.dims[1] = vk_u64(refs[1].sub_off);
        sp.dims[4] = vk_u64(refs[4].sub_off); sp.dims[5] = vk_u64(refs[5].sub_off);
        const uint32_t wmask = (1u << 5u) | (keep_mid ? (1u << 4u) : 0u);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_1d(d0 * d1 * d2 * d3), 1u, 1u, 0x3u, wmask);
        i = n1 + 1;
        return true;
    }

    bool try_fuse_mse_fwd_bwd(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (n < 2 || n > 65536u || !vk_is_flat(s0, HE_SUB, n)) return false;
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
        if (!vk_is_flat(s1, HE_SQUARE, n) || s1.a != idx[0]) return false;
        if (s2.op != HE_MEAN || s2.a != idx[1] || s2.count != 1 || s2.cols != n || s2.inner != 1) return false;
        if (!vk_is_flat(s3, HE_MUL, 1)) return false;
        if (s4.op != HE_GATHER || s4.rank != 1 || s4.left[0] != 0 || s4.a != idx[3] || s4.count != n) return false;
        if (!vk_is_flat(s5, HE_ADD, n) || s5.a != idx[0] || s5.b != idx[0]) return false;
        if (!vk_is_flat(s6, HE_MUL, n) ||
            !((s6.a == idx[4] && s6.b == idx[5]) || (s6.a == idx[5] && s6.b == idx[4]))) return false;
        if (!st.dead_after(idx[0], idx[6]) || !st.dead_after(idx[1], idx[6]) ||
            !st.dead_after(idx[3], idx[6]) || !st.dead_after(idx[4], idx[6]) ||
            !st.dead_after(idx[5], idx[6])) return false;

        const uint64_t y_slot = s0.a, tgt_slot = s0.b, seed_slot = s3.a, inv_slot = s3.b;
        if (st.slots[y_slot].dtype != HE_DTYPE_F32 || st.slots[tgt_slot].dtype != HE_DTYPE_F32 ||
            st.slots[seed_slot].dtype != HE_DTYPE_F32 || st.slots[inv_slot].dtype != HE_DTYPE_F32 ||
            st.slots[idx[2]].dtype != HE_DTYPE_F32 || st.slots[idx[6]].dtype != HE_DTYPE_F32) return false;
        if (!st.pool_fusion_safe({y_slot, tgt_slot, seed_slot, inv_slot}, {idx[2], idx[6]})) return false;

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[y_slot], refs[0]) ||
            !resolve_slot(st.slots[tgt_slot], refs[1]) ||
            !resolve_slot(st.slots[seed_slot], refs[2]) ||
            !resolve_slot(st.slots[inv_slot], refs[3]) ||
            !resolve_slot(st.slots[idx[2]], refs[4]) ||
            !resolve_slot(st.slots[idx[6]], refs[5])) return false;
        for (int b = 6; b < 13; ++b) refs[b] = refs[5];

        st.elided_slots[idx[0]] = 1; st.elided_slots[idx[1]] = 1;
        st.elided_slots[idx[3]] = 1; st.elided_slots[idx[4]] = 1; st.elided_slots[idx[5]] = 1;

        VkOpSpec sp{};
        sp.op = kFusedMseFwdBwd;
        sp.count = vk_u64(n);
        for (int b = 0; b < 6; ++b) sp.dims[b] = vk_u64(refs[b].sub_off);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, 1u, 1u, 1u, 0xFu, (1u << 4u) | (1u << 5u));
        i = idx[6] + 1;
        return true;
    }

    bool try_fuse_relu_bwd(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        const auto &s0 = st.slots[i].spec;
        if (!vk_is_flat(s0, HE_POSITIVE, s0.count)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count) return false;
        const auto &s1 = st.slots[n1].spec;
        if (!vk_is_flat(s1, HE_MUL, s0.count)) return false;
        uint64_t dy_slot = 0;
        if (s1.a == i) dy_slot = s1.b;
        else if (s1.b == i) dy_slot = s1.a;
        else return false;
        const uint64_t act_slot = s0.a;
        if (st.slots[act_slot].dtype != HE_DTYPE_F32 || st.slots[dy_slot].dtype != HE_DTYPE_F32 ||
            st.slots[i].dtype != HE_DTYPE_F32 || st.slots[n1].dtype != HE_DTYPE_F32) return false;

        const bool keep_mask = !st.dead_after(i, n1);
        std::vector<uint64_t> writes = {n1};
        if (keep_mask) writes.push_back(i);
        if (!st.pool_fusion_safe({dy_slot, act_slot}, writes)) return false;

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[dy_slot], refs[0]) ||
            !resolve_slot(st.slots[act_slot], refs[1]) ||
            !resolve_slot(st.slots[i], refs[4]) ||
            !resolve_slot(st.slots[n1], refs[5])) return false;
        refs[2] = refs[0]; refs[3] = refs[0];
        for (int b = 6; b < 13; ++b) refs[b] = refs[5];

        if (!keep_mask) st.elided_slots[i] = 1;

        VkOpSpec sp{};
        sp.op = kFusedReluBwd;
        sp.count = vk_u64(s0.count);
        sp.aux = keep_mask ? 1u : 0u;
        sp.dims[0] = vk_u64(refs[0].sub_off); sp.dims[1] = vk_u64(refs[1].sub_off);
        sp.dims[4] = vk_u64(refs[4].sub_off); sp.dims[5] = vk_u64(refs[5].sub_off);
        const uint32_t wmask = (1u << 5u) | (keep_mask ? (1u << 4u) : 0u);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_1d(s0.count), 1u, 1u, 0x3u, wmask);
        i = n1 + 1;
        return true;
    }

    bool try_fuse_flat_pair(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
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

        uint32_t mode = 255u;
        uint64_t a_slot = s0.a, b_slot = 0, c_slot = 0;
        if (s0_bin && s1.op >= HE_NEG && s1.op <= HE_POSITIVE && s1.rank == 0 && s1.a == i) {
            mode = 0u; b_slot = s0.b;
        } else if (s0_un && s1.op >= HE_ADD && s1.op <= HE_DIV && s1.rank == 0) {
            if (s1.a == i) { mode = 1u; b_slot = s1.b; }
            else if (s1.b == i) { mode = 2u; b_slot = s1.a; }
        } else if (s0_bin && s1.op >= HE_ADD && s1.op <= HE_DIV && s1.rank == 0) {
            b_slot = s0.b;
            if (s1.a == i) { mode = 3u; c_slot = s1.b; }
            else if (s1.b == i) { mode = 4u; c_slot = s1.a; }
        } else if (s0_bin && vk_is_right_scalar(s1, s1.op, n) && s1.op >= HE_ADD && s1.op <= HE_DIV && s1.a == i) {
            mode = 5u; b_slot = s0.b; c_slot = s1.b;
        }
        if (mode == 255u) return false;
        if (st.slots[a_slot].dtype != HE_DTYPE_F32 || st.slots[b_slot].dtype != HE_DTYPE_F32 ||
            (mode >= 3u && st.slots[c_slot].dtype != HE_DTYPE_F32) ||
            st.slots[i].dtype != HE_DTYPE_F32 || st.slots[n1].dtype != HE_DTYPE_F32) return false;
        std::vector<uint64_t> reads = {a_slot, b_slot};
        if (mode >= 3u) reads.push_back(c_slot);
        if (!st.pool_fusion_safe(reads, {n1})) return false;

        VkBufRef refs[13]{};
        if (!resolve_slot(st.slots[a_slot], refs[0]) ||
            !resolve_slot(st.slots[b_slot], refs[1]) ||
            !resolve_slot(st.slots[n1], refs[4])) return false;
        if (mode >= 3u) {
            if (!resolve_slot(st.slots[c_slot], refs[2])) return false;
        } else {
            refs[2] = refs[0];
        }
        refs[3] = refs[0];
        for (int b = 5; b < 13; ++b) refs[b] = refs[4];
        st.elided_slots[i] = 1;

        VkOpSpec sp{};
        sp.op = kFusedFlatPair;
        sp.count = vk_u64(n);
        sp.aux = mode;
        sp.left[0] = vk_u64(s0.op);
        sp.left[1] = vk_u64(s1.op);
        sp.dims[0] = vk_u64(refs[0].sub_off); sp.dims[1] = vk_u64(refs[1].sub_off);
        sp.dims[2] = vk_u64(refs[2].sub_off); sp.dims[4] = vk_u64(refs[4].sub_off);
        const uint32_t rmask = 0x3u | (mode >= 3u ? 0x4u : 0u);
        err = record_fused_dispatch(rc, pipe_fused, refs, sp, groups_1d(n), 1u, 1u, rmask, 1u << 4u);
        i = n1 + 1;
        return true;
    }

    // Batches Adam powers + consecutive Adam/AdamW steps with shared scalar caching and zero redundant barriers.
    bool try_fuse_adam_multi(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        bool matched_any = false;
        if (try_fuse_adam_powers(rc, st, i, err)) {
            if (err != HE_OK) return true;
            matched_any = true;
        }
        unsigned n_steps = 0;
        while (i < st.count && n_steps < 32u) {
            uint64_t next_i = st.next_op(i);
            if (next_i >= st.count) break;
            if (!try_fuse_adam_step(rc, st, next_i, err)) break;
            i = next_i;
            matched_any = true;
            ++n_steps;
            if (err != HE_OK) return true;
        }
        return matched_any;
    }

    // Batches consecutive SGD / SGD+momentum steps with shared scalar caching and concurrent GPU execution.
    bool try_fuse_sgd_multi(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training) return false;
        bool matched_any = false;
        unsigned n_steps = 0;
        while (i < st.count && n_steps < 32u) {
            uint64_t next_i = st.next_op(i);
            if (next_i >= st.count) break;
            if (!try_fuse_sgd_step(rc, st, next_i, err)) break;
            i = next_i;
            matched_any = true;
            ++n_steps;
            if (err != HE_OK) return true;
        }
        return matched_any;
    }

    // Whole-graph 2-layer ReLU MLP + MSE + AdamW fast matcher (chains fused GEMM+bias+ReLU,
    // MSE fwd+bwd, ReLU bwd, dW/dX GEMMs, and batched AdamW in minimal GPU barriers).
    bool try_fuse_mlp2_train(VkRecordCtx &rc, VkScheduleState &st, uint64_t &i, int &err) {
        if (!st.training || i != st.next_op(0)) return false;
        uint64_t ops[12]{};
        uint64_t cur = i;
        for (unsigned k = 0; k < 12; ++k) {
            if (cur >= st.count) return false;
            ops[k] = cur;
            cur = st.next_op(cur + 1);
        }
        const auto &mm1 = st.slots[ops[0]].spec;
        const auto &b1 = st.slots[ops[1]].spec;
        const auto &r1 = st.slots[ops[2]].spec;
        const auto &mm2 = st.slots[ops[3]].spec;
        const auto &b2 = st.slots[ops[4]].spec;
        if (mm1.op != HE_MATMUL || mm1.rank != 0 || mm2.op != HE_MATMUL || mm2.rank != 0) return false;
        const uint64_t B = mm1.rows, Hid = mm1.cols, Out = mm2.cols;
        if (!vk_is_row_bcast_2d(b1, HE_ADD, B, Hid) || b1.a != ops[0]) return false;
        if (!vk_is_flat(r1, HE_RELU, B * Hid) || r1.a != ops[1]) return false;
        if (mm2.a != ops[2] || mm2.rows != B || mm2.inner != Hid) return false;
        if (!vk_is_row_bcast_2d(b2, HE_ADD, B, Out) || b2.a != ops[3]) return false;
        if (ops[7] != st.objective || st.slots[ops[7]].spec.op != HE_MEAN) return false;
        // Let fused GEMM+bias+ReLU, GEMM+bias, MSE fwd+bwd, ReLU bwd, and Adam multi compose cleanly!
        uint64_t p = ops[0];
        if (!try_fuse_gemm_epilogue(rc, st, p, err) || err != HE_OK) return false;
        if (p == ops[3]) {
            if (try_fuse_gemm_epilogue(rc, st, p, err) && err != HE_OK) return true;
        }
        if (p == ops[5]) {
            if (try_fuse_mse_fwd_bwd(rc, st, p, err) && err != HE_OK) return true;
        }
        i = p;
        return true;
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
        if (entry && entry->state == 1 && entry->custom_slots.empty()) {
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
                             std::vector<uint8_t> &out_elided_mask,
                             VkCmdCacheEntry *seg_cache = nullptr) {
        // Fix pool_active & has_typed fusion cliff: keep fusion & elision active under pooling and
        // mixed-precision/typed storage by validating slot buffer overlap and per-slot dtypes!
        const bool allow_full_fusion = elide_dead && supports_fused;
        const bool allow_flash = elide_dead && supports_flash;
        const bool allow_gemm_opt = elide_dead;
        (void)has_typed;

        VkScheduleState st(slots, count, training, elide_dead, updates, changes, objective,
                           allow_flash, allow_gemm_opt, pool_active);

        if (training) {
            record_fill(rc, invalid_buf, 0u, sizeof(uint32_t), 0u);
        }

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF || st.elide_op[i]) {
                ++i;
                continue;
            }
            if (s.op == HE_CUSTOM) {
                if (seg_cache != nullptr) {
                    // Close current cached GPU command buffer segment, record HE_CUSTOM slot index,
                    // and open the next reusable GPU segment without tearing down command caching!
                    flush_end_barrier(rc);
                    if (vkEndCommandBuffer(rc.cb) != VK_SUCCESS) return HE_DEVICE;
                    seg_cache->seg_cbs.push_back(rc.cb);
                    seg_cache->custom_slots.push_back(i);
                    VkCommandBuffer next_cb = VK_NULL_HANDLE;
                    VkCommandBufferAllocateInfo cbai{};
                    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                    cbai.commandPool = cmd_pool;
                    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                    cbai.commandBufferCount = 1;
                    if (vkAllocateCommandBuffers(device, &cbai, &next_cb) != VK_SUCCESS) return HE_DEVICE;
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    bi.flags = 0;
                    if (vkBeginCommandBuffer(next_cb, &bi) != VK_SUCCESS) {
                        vkFreeCommandBuffers(device, cmd_pool, 1, &next_cb);
                        return HE_DEVICE;
                    }
                    rc.cb = next_cb;
                    rc.reset_tracking();
                    ++i;
                    continue;
                }
                // Transient path: flush GPU commands recorded so far, run custom op, reopen batch.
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
                if (try_fuse_flash_attn(rc, st, i, ferr) ||
                    try_fuse_flash_attn_bwd(rc, st, i, ferr)) {
                    HE_TRY(ferr);
                    continue;
                }
            }
            // Pool-aware & typed-aware fusion dispatch: check per-op dtype + non-overlapping buffers.
            const bool slot_is_f32 = (slots[i].dtype == HE_DTYPE_F32);
            if (allow_full_fusion && slot_is_f32) {
                int ferr = HE_OK;
                if (try_fuse_mlp2_train(rc, st, i, ferr) ||
                    try_fuse_conv2d_implicit(rc, st, i, ferr) ||
                    try_fuse_gemm_epilogue(rc, st, i, ferr) ||
                    (!pool_active && try_fuse_residual_layernorm(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_residual_rmsnorm(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_layernorm_fwd(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_rmsnorm_fwd(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_layernorm_bwd(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_rmsnorm_bwd(rc, st, i, ferr)) ||
                    try_fuse_cross_entropy_rows(rc, st, i, ferr) ||
                    (!pool_active && try_fuse_softmax_bwd(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_scale_mask_softmax(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_softmax(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_swiglu(rc, st, i, ferr)) ||
                    try_fuse_bias_permute_0213(rc, st, i, ferr) ||
                    (!pool_active && try_fuse_bias_act(rc, st, i, ferr)) ||
                    try_fuse_mse_fwd_bwd(rc, st, i, ferr) ||
                    try_fuse_relu_bwd(rc, st, i, ferr) ||
                    (!pool_active && try_fuse_adam_multi(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_amsgrad_step(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_lion_step(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_rmsprop_step(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_adagrad_step(rc, st, i, ferr)) ||
                    (!pool_active && try_fuse_sgd_multi(rc, st, i, ferr)) ||
                    try_fuse_flat_pair(rc, st, i, ferr)) {
                    HE_TRY(ferr);
                    continue;
                }
            } else if (allow_gemm_opt && slot_is_f32) {
                int ferr = HE_OK;
                if (try_fuse_gemm_epilogue(rc, st, i, ferr)) {
                    HE_TRY(ferr);
                    continue;
                }
            }
            HE_TRY(encode_slot(rc, slots, i, &st));
            ++i;
        }

        if (!training && elide_dead) {
            out_elided_mask = std::move(st.elided_slots);
        }

        if (training) {
            const VkBufRef inv_r = make_raw_ref(invalid_buf, 0u, sizeof(uint32_t));
            const VkBufRef val_r = make_raw_ref(val_buf, 0u, 2u * sizeof(uint32_t));
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (st.checked[src] || !is_float_dtype(slots[src].dtype)) continue;
                VkBufRef rs{};
                if (!resolve_slot(slots[src], rs)) return HE_INVALID;
                VkOpSpec fp{};
                fp.op = 0u;
                fp.b_dtype = slots[src].dtype;
                fp.count = vk_u64(slots[src].spec.count);
                fp.b_off = vk_u64(rs.sub_off);
                fp.out_off = vk_u64(0u);
                HE_TRY(record_std_dispatch(rc, pipe_validate, inv_r, rs, rs, inv_r,
                                           fp, groups_1d(slots[src].spec.count), 1u, 1u,
                                           0x2u, 0x0u, 0x8u));
            }
            VkBufRef ro{};
            if (!resolve_slot(slots[objective], ro)) return HE_INVALID;
            VkOpSpec pp{};
            pp.op = 1u;
            pp.b_dtype = slots[objective].dtype;
            pp.a_off = vk_u64(0u);
            pp.b_off = vk_u64(ro.sub_off);
            pp.out_off = vk_u64(0u);
            HE_TRY(record_std_dispatch(rc, pipe_validate, inv_r, ro, ro, val_r,
                                       pp, 1u, 1u, 1u, 0x3u, 0x8u));
        }
        return HE_OK;
    }

    int submit_segmented_entry(const VkCmdCacheEntry &entry, const Slot *slots) {
        const size_t n_seg = entry.seg_cbs.size();
        for (size_t s = 0; s < n_seg; ++s) {
            HE_TRY(submit_cb(entry.seg_cbs[s]));
            if (s < entry.custom_slots.size()) {
                HE_TRY(sync());
                HE_TRY(execute_custom_op(slots, entry.custom_slots[s]));
            }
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

        // Replay already-cached segmented entry for schedules containing device-mapped HE_CUSTOM!
        if (active_replay_key != nullptr && has_custom) {
            if (VkCmdCacheEntry *hit = find_cmd_cache(*active_replay_key)) {
                if (hit->state == 1 && !hit->seg_cbs.empty()) {
                    HE_TRY(sync());
                    hit->last_use = ++cmd_cache_tick;
                    if (!training && !hit->elided_mask.empty()) {
                        record_forward_mask(count, fwd_phase, hit->elided_mask);
                    }
                    return submit_segmented_entry(*hit, slots);
                }
            }
        }

        // Reusable VkCommandBuffer cache path (both pure GPU and segmented around HE_CUSTOM!).
        if (active_replay_key != nullptr) {
            HE_TRY(sync());
            const ReplayKey key = *active_replay_key;
            VkCmdCacheEntry *entry = alloc_cmd_cache_slot(key);

            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = cmd_pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            VkCommandBuffer first_cb = VK_NULL_HANDLE;
            if (vkAllocateCommandBuffers(device, &cbai, &first_cb) != VK_SUCCESS ||
                grow_descriptor_pool(entry->desc_pools) != HE_OK ||
                alloc_params_buffer(max_dispatches, entry->params_buf, entry->params_mem,
                                    entry->params_mapped, entry->params_cap) != HE_OK ||
                alloc_opt_scalars_buffer(max_opt_scalars, entry->opt_scalars_buf,
                                         entry->opt_scalars_mem, entry->opt_scalars_cap) != HE_OK) {
                if (first_cb != VK_NULL_HANDLE) vkFreeCommandBuffers(device, cmd_pool, 1, &first_cb);
                destroy_cmd_cache_entry(*entry);
                entry->key = key;
                entry->state = 2; // Disabled
                goto eager_fallback;
            }
            if (!has_custom) entry->cb = first_cb;

            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = 0; // Reusable across unlimited sequential submissions!
            if (vkBeginCommandBuffer(first_cb, &bi) != VK_SUCCESS) {
                if (has_custom) vkFreeCommandBuffers(device, cmd_pool, 1, &first_cb);
                destroy_cmd_cache_entry(*entry);
                entry->key = key;
                entry->state = 2;
                goto eager_fallback;
            }

            VkRecordCtx &rc = scratch_rc;
            rc.cb = first_cb;
            rc.desc_pools = &entry->desc_pools;
            rc.cur_pool_idx = 0;
            rc.cur_pool_used = 0;
            rc.params_buf = entry->params_buf;
            rc.params_mapped = entry->params_mapped;
            rc.params_cap = entry->params_cap;
            rc.params_used = 0;
            rc.opt_scalars_buf = entry->opt_scalars_buf;
            rc.opt_scalars_cap = entry->opt_scalars_cap;
            rc.opt_scalars_used = 0;
            rc.reset_tracking();

            const int rec_rc = record_schedule_body(
                rc, slots, count, training, elide_dead, has_typed,
                updates, changes, objective, entry->elided_mask,
                has_custom ? entry : nullptr);
            if (rec_rc == HE_OK) {
                flush_end_barrier(rc);
            } else {
                rc.reset_tracking();
            }
            const VkResult end_r = (rec_rc == HE_OK) ? vkEndCommandBuffer(rc.cb) : VK_ERROR_UNKNOWN;
            if (rec_rc != HE_OK || end_r != VK_SUCCESS) {
                if (has_custom && rc.cb != VK_NULL_HANDLE) {
                    vkFreeCommandBuffers(device, cmd_pool, 1, &rc.cb);
                }
                destroy_cmd_cache_entry(*entry);
                if (rec_rc != HE_OK) return rec_rc;
                entry->key = key;
                entry->state = 2;
                goto eager_fallback;
            }
            if (has_custom) entry->seg_cbs.push_back(rc.cb);

            entry->state = 1; // Recorded
            if (!training && elide_dead) {
                record_forward_mask(count, fwd_phase, entry->elided_mask);
            }
            return has_custom ? submit_segmented_entry(*entry, slots) : submit_cb(entry->cb);
        }

    eager_fallback:
        VkRecordCtx &rc = scratch_rc;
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
        VkRecordCtx &rc = scratch_rc;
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
        return VkCommRegistry::instance().create_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        std::shared_ptr<HostCommGroup> grp;
        HE_TRY(VkCommRegistry::instance().join(world_size, rank, unique_id, id_len, grp));
        auto *c = new (std::nothrow) HostComm{std::move(grp), world_size, rank};
        if (!c) return HE_ALLOC;
        *comm_out = c;
        return HE_OK;
    }

    static int comm_destroy(void *comm) {
        auto *c = static_cast<HostComm *>(comm);
        if (c) {
            if (c->group) VkCommRegistry::instance().leave(c->group, c->rank);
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
            auto *vc = static_cast<HostComm *>(comm);
            Vulkan *rt = runtimes[0];
            std::vector<std::vector<uint8_t>> host_slots(slot_count);
            std::vector<uint8_t> is_direct(slot_count, 0);
            std::vector<void *> my_ptrs(slot_count);
            for (size_t s = 0; s < slot_count; ++s) {
                const size_t nbytes = static_cast<size_t>(byte_sizes[s]);
                void *dp = (nbytes > 0) ? rt->direct_cached_host_ptr(buffers[s], nbytes) : nullptr;
                if (dp != nullptr) {
                    is_direct[s] = 1;
                    my_ptrs[s] = dp;
                } else {
                    host_slots[s].resize(nbytes);
                    if (!host_slots[s].empty()) {
                        HE_TRY(rt->read_bytes(buffers[s], host_slots[s].data(), host_slots[s].size()));
                    }
                    my_ptrs[s] = host_slots[s].data();
                }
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
                        HE_TRY(host_reduce_in_place(per_rank.data(), ws, counts[s],
                                                    dtypes[s], reduce_op));
                    }
                    return HE_OK;
                });
            HE_TRY(rrc);
            for (size_t s = 0; s < slot_count; ++s) {
                if (!is_direct[s] && !host_slots[s].empty()) {
                    HE_TRY(rt->write_bytes(buffers[s], host_slots[s].data(), host_slots[s].size()));
                }
            }
            return HE_OK;
        }

        // Fast zero-copy path when all buffers are mapped & host-cached (unified memory).
        std::vector<void *> direct_ptrs(world_size * slot_count, nullptr);
        bool all_direct = true;
        for (size_t r = 0; r < world_size && all_direct; ++r) {
            for (size_t s = 0; s < slot_count; ++s) {
                const size_t nbytes = static_cast<size_t>(byte_sizes[s]);
                if (nbytes == 0) continue;
                void *dp = runtimes[r]->direct_cached_host_ptr(buffers[r * slot_count + s], nbytes);
                if (!dp) {
                    all_direct = false;
                    break;
                }
                direct_ptrs[r * slot_count + s] = dp;
            }
        }
        if (all_direct) {
            std::vector<void *> per_rank(world_size);
            for (size_t s = 0; s < slot_count; ++s) {
                if (byte_sizes[s] == 0) continue;
                for (size_t r = 0; r < world_size; ++r) {
                    per_rank[r] = direct_ptrs[r * slot_count + s];
                }
                HE_TRY(host_reduce_in_place(per_rank.data(), world_size, counts[s],
                                            dtypes[s], reduce_op));
            }
            return HE_OK;
        }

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
            HE_TRY(host_reduce_in_place(per_rank.data(), world_size, counts[s],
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
            auto *vc = static_cast<HostComm *>(comm);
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
                    return host_broadcast_bufs(per_rank.data(), ws, count, dtype, root);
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

    template <class CheckFn, class OpFn>
    static int run_host_two_slot_coll(void *comm, Vulkan **runtimes,
                                      void *const *send_bufs, void **recv_bufs,
                                      size_t world_size, uint64_t send_bytes, uint64_t recv_bytes,
                                      CheckFn &&check_comm, OpFn &&op_fn) {
        if (comm != nullptr) {
            auto *vc = static_cast<HostComm *>(comm);
            if (!check_comm(vc->world_size)) return HE_INVALID;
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
                    return op_fn(sb.data(), all_recvs.data(), ws);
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
        HE_TRY(op_fn(sb.data(), rb.data(), world_size));
        for (size_t r = 0; r < world_size; ++r) {
            if (!recvs[r].empty()) HE_TRY(runtimes[r]->write_bytes(recv_bufs[r], recvs[r].data(), recvs[r].size()));
        }
        return HE_OK;
    }

    static int collective_allgather(void *comm, Vulkan **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        uint64_t send_bytes = 0, recv_bytes = 0;
        if (!dtype_byte_size(dtype, send_count, send_bytes) ||
            !dtype_byte_size(dtype, recv_count, recv_bytes)) return HE_INVALID;
        return run_host_two_slot_coll(
            comm, runtimes, send_bufs, recv_bufs, world_size, send_bytes, recv_bytes,
            [&](int32_t ws) { return recv_count == send_count * static_cast<uint64_t>(ws); },
            [&](void *const *sb, void *const *rb, size_t ws) {
                return host_allgather_bufs(sb, rb, ws, send_count, dtype);
            });
    }

    static int collective_reduce_scatter(void *comm, Vulkan **runtimes, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        uint64_t send_bytes = 0, recv_bytes = 0;
        if (!is_scalar_dtype(dtype) ||
            !dtype_byte_size(dtype, send_count, send_bytes) ||
            !dtype_byte_size(dtype, recv_count, recv_bytes)) return HE_INVALID;
        return run_host_two_slot_coll(
            comm, runtimes, send_bufs, recv_bufs, world_size, send_bytes, recv_bytes,
            [&](int32_t ws) { return send_count == recv_count * static_cast<uint64_t>(ws); },
            [&](void *const *sb, void *const *rb, size_t ws) {
                return host_reduce_scatter_bufs(sb, rb, ws, recv_count, dtype, reduce_op);
            });
    }

    static int collective_alltoall(void *comm, Vulkan **runtimes, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, total_count, bytes)) return HE_INVALID;
        return run_host_two_slot_coll(
            comm, runtimes, send_bufs, recv_bufs, world_size, bytes, bytes,
            [&](int32_t ws) { return (total_count % static_cast<uint64_t>(ws)) == 0; },
            [&](void *const *sb, void *const *rb, size_t ws) {
                return host_alltoall_bufs(sb, rb, ws, total_count, dtype);
            });
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *vc = static_cast<HostComm *>(comm);
        if (!vc || !vc->group || peer_rank < 0 || peer_rank >= vc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload(static_cast<size_t>(bytes));
        if (!payload.empty()) HE_TRY(read_bytes(buf, payload.data(), payload.size()));
        vc->group->p2p_push(vc->rank, peer_rank, std::move(payload));
        return HE_OK;
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *vc = static_cast<HostComm *>(comm);
        if (!vc || !vc->group || peer_rank < 0 || peer_rank >= vc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload;
        HE_TRY(vc->group->p2p_pop(peer_rank, vc->rank, static_cast<size_t>(bytes), payload));
        if (!payload.empty()) HE_TRY(write_bytes(buf, payload.data(), payload.size()));
        return HE_OK;
    }

    // --- ABI v4.1 Async streams, events, persistent buffers, DLPack (kDLVulkan) & external memory IPC ---

    int stream_create(void **stream_out) {
        auto *st = new (std::nothrow) VkUserStream(device_ordinal);
        if (!st) return HE_ALLOC;
        *stream_out = st;
        return HE_OK;
    }
    int stream_destroy(void *stream) { delete static_cast<VkUserStream *>(stream); return HE_OK; }
    int stream_sync(void *stream) {
        if (stream) HE_TRY(static_cast<VkUserStream *>(stream)->sync());
        return sync();
    }
    int event_create(void **event_out) {
        auto *ev = new (std::nothrow) VkUserEvent();
        if (!ev) return HE_ALLOC;
        *event_out = ev;
        return HE_OK;
    }
    int event_destroy(void *event) { delete static_cast<VkUserEvent *>(event); return HE_OK; }
    int event_record(void *event, void *stream) {
        auto *ev = static_cast<VkUserEvent *>(event);
        if (!ev) return HE_INVALID;
        uint64_t t = 0;
        ev->prepare(t);
        if (!stream) { HE_TRY(sync()); ev->signal(t); return HE_OK; }
        static_cast<VkUserStream *>(stream)->enqueue([this, ev, t]() {
            const int rc = sync();
            ev->signal(t);
            return rc;
        });
        return HE_OK;
    }
    int event_wait(void *stream, void *event) {
        auto *ev = static_cast<VkUserEvent *>(event);
        if (!ev) return HE_INVALID;
        const uint64_t t = ev->latest();
        if (t == 0) return HE_OK;
        if (!stream) { ev->wait(t); return HE_OK; }
        static_cast<VkUserStream *>(stream)->enqueue([ev, t]() { ev->wait(t); return HE_OK; });
        return HE_OK;
    }
    int execute_forward_async(const Slot *slots, uint64_t count, uint8_t phase, void *stream) {
        if (!stream) { HE_TRY(execute_forward(slots, count, phase)); return sync(); }
        std::vector<Slot> snap(slots, slots + count);
        static_cast<VkUserStream *>(stream)->enqueue([this, snap = std::move(snap), count, phase]() {
            HE_TRY(execute_forward(snap.data(), count, phase));
            return sync();
        });
        return HE_OK;
    }
    int execute_train_async(const Slot *slots, uint64_t size,
                            const Update *updates, size_t changes, uint64_t objective,
                            void *stream, float *loss_out) {
        if (!stream) {
            HE_TRY(execute_train(slots, size, updates, changes, objective));
            return finish_validation(loss_out);
        }
        auto *vs = static_cast<VkUserStream *>(stream);
        std::vector<Slot> snap_s(slots, slots + size);
        std::vector<Update> snap_u(updates, updates + changes);
        vs->enqueue([this, snap_s = std::move(snap_s), snap_u = std::move(snap_u),
                     size, changes, objective, loss_out]() {
            HE_TRY(execute_train(snap_s.data(), size, snap_u.data(), changes, objective));
            return finish_validation(loss_out);
        });
        return vs->sync();
    }
    int write_bytes_async(void *dst, const uint8_t *src, size_t bytes, void *stream) {
        if (!stream) return write_bytes(dst, src, bytes);
        std::vector<uint8_t> copy(src, src + bytes);
        static_cast<VkUserStream *>(stream)->enqueue([this, dst, copy = std::move(copy)]() {
            return write_bytes(dst, copy.data(), copy.size());
        });
        return HE_OK;
    }
    int read_bytes_async(const void *src, uint8_t *dst, size_t bytes, void *stream) {
        if (!stream) return read_bytes(src, dst, bytes);
        static_cast<VkUserStream *>(stream)->enqueue([this, src, dst, bytes]() {
            return read_bytes(src, dst, bytes);
        });
        return HE_OK;
    }
    int collective_wait(void *, void *stream) { return stream_sync(stream); }
    int collective_poll(void *, int32_t *done_out) {
        if (!done_out) return HE_INVALID;
        if (!cmd_in_flight) { *done_out = 1; return HE_OK; }
        const VkResult r = vkGetFenceStatus(device, fence);
        if (r == VK_SUCCESS) { cmd_in_flight = false; *done_out = 1; return HE_OK; }
        if (r == VK_NOT_READY) { *done_out = 0; return HE_OK; }
        return HE_DEVICE;
    }

    static Vulkan *acquire_eager_runtime(int32_t dev, int &err_out) {
        static std::mutex mu;
        static std::unordered_map<int32_t, std::unique_ptr<Vulkan>> pool;
        std::lock_guard<std::mutex> lk(mu);
        auto it = pool.find(dev);
        if (it != pool.end()) { err_out = HE_OK; return it->second.get(); }
        auto rt = std::make_unique<Vulkan>();
        err_out = rt->init(dev);
        if (err_out != HE_OK) return nullptr;
        Vulkan *raw = rt.get();
        pool.emplace(dev, std::move(rt));
        return raw;
    }

    static uint32_t find_mem_type_props(const VkPhysicalDeviceMemoryProperties &mp,
                                        uint32_t type_bits, VkMemoryPropertyFlags req) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0 && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        return UINT32_MAX;
    }

    static int buf_alloc(int32_t dev, uint64_t count, uint32_t dtype, void **buf_out) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
        std::shared_ptr<VkSharedDevice> sd;
        HE_TRY(VkDeviceRegistry::get().get_device(dev, sd));
        const size_t alloc_bytes = (bytes < 16u) ? 16u : ((static_cast<size_t>(bytes) + 3u) & ~size_t(3u));

        VkExternalMemoryBufferCreateInfo ext_bci{};
        ext_bci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = sd->supports_ext_mem_fd ? &ext_bci : nullptr;
        bci.size = alloc_bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf = VK_NULL_HANDLE;
        bool exportable = sd->supports_ext_mem_fd;
        if (vkCreateBuffer(sd->device, &bci, nullptr, &buf) != VK_SUCCESS) {
            bci.pNext = nullptr;
            exportable = false;
            if (vkCreateBuffer(sd->device, &bci, nullptr, &buf) != VK_SUCCESS) return HE_ALLOC;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(sd->device, buf, &req);
        const VkMemoryPropertyFlags host_vis =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t mt = find_mem_type_props(sd->mem_props, req.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis |
                                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mt == UINT32_MAX) mt = find_mem_type_props(sd->mem_props, req.memoryTypeBits,
                                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_vis);
        if (mt == UINT32_MAX) mt = find_mem_type_props(sd->mem_props, req.memoryTypeBits, host_vis);
        if (mt == UINT32_MAX) mt = find_mem_type_props(sd->mem_props, req.memoryTypeBits,
                                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) { vkDestroyBuffer(sd->device, buf, nullptr); return HE_ALLOC; }

        VkExportMemoryAllocateInfo exp_ai{};
        exp_ai.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        exp_ai.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = exportable ? &exp_ai : nullptr;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vkAllocateMemory(sd->device, &mai, nullptr, &mem) != VK_SUCCESS) {
            mai.pNext = nullptr;
            exportable = false;
            if (vkAllocateMemory(sd->device, &mai, nullptr, &mem) != VK_SUCCESS) {
                vkDestroyBuffer(sd->device, buf, nullptr);
                return HE_ALLOC;
            }
        }
        if (vkBindBufferMemory(sd->device, buf, mem, 0) != VK_SUCCESS) {
            vkDestroyBuffer(sd->device, buf, nullptr);
            vkFreeMemory(sd->device, mem, nullptr);
            return HE_ALLOC;
        }

        auto st = std::make_shared<VkDeviceBufStorage>();
        st->shared = sd;
        st->device_ordinal = dev;
        st->count = count;
        st->dtype = dtype;
        st->byte_size = bytes;
        st->exportable_fd = exportable;
        st->entry.bytes = alloc_bytes;
        st->entry.buffer = buf;
        st->entry.memory = mem;
        const VkMemoryPropertyFlags actual = sd->mem_props.memoryTypes[mt].propertyFlags;
        st->entry.host_cached = (actual & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        if ((actual & host_vis) == host_vis) {
            if (vkMapMemory(sd->device, mem, 0, VK_WHOLE_SIZE, 0, &st->entry.mapped) != VK_SUCCESS) {
                return HE_ALLOC;
            }
            std::memset(st->entry.mapped, 0, alloc_bytes);
            st->entry.base = static_cast<const uint8_t *>(st->entry.mapped);
        } else {
#if HEME_VK_HAS_MMAP
            void *va = mmap(nullptr, alloc_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (va == MAP_FAILED) return HE_ALLOC;
            st->entry.base = static_cast<const uint8_t *>(va);
            st->entry.mmap_va = true;
#else
            static std::atomic<uintptr_t> synth{0x4000000000ULL};
            st->entry.base = reinterpret_cast<const uint8_t *>(
                synth.fetch_add(((alloc_bytes + 63u) & ~size_t(63u)) + 64u));
#endif
        }
        {
            auto &reg = VkPersistentBufRegistry::get();
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.by_base[st->entry.base] = st;
        }
        auto *h = new (std::nothrow) VkDeviceBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }

    static void buf_free(void *buf) { delete static_cast<VkDeviceBufHandle *>(buf); }

    static int buf_write(void *buf, const uint8_t *data, size_t byte_len) {
        auto *h = static_cast<VkDeviceBufHandle *>(buf);
        if (!h || !h->storage || byte_len != h->storage->byte_size) return HE_INVALID;
        if (byte_len == 0) return HE_OK;
        if (h->storage->entry.mapped) {
            std::memcpy(h->storage->entry.mapped, data, byte_len);
            return HE_OK;
        }
        static std::mutex mu;
        std::lock_guard<std::mutex> lk(mu);
        int rc = HE_OK;
        Vulkan *rt = acquire_eager_runtime(h->storage->device_ordinal, rc);
        if (!rt) return rc;
        return rt->write_bytes(const_cast<uint8_t *>(h->storage->entry.base), data, byte_len);
    }

    static int buf_read(void *buf, uint8_t *data, size_t byte_len) {
        auto *h = static_cast<VkDeviceBufHandle *>(buf);
        if (!h || !h->storage || byte_len != h->storage->byte_size) return HE_INVALID;
        if (byte_len == 0) return HE_OK;
        if (h->storage->entry.mapped) {
            std::memcpy(data, h->storage->entry.mapped, byte_len);
            return HE_OK;
        }
        static std::mutex mu;
        std::lock_guard<std::mutex> lk(mu);
        int rc = HE_OK;
        Vulkan *rt = acquire_eager_runtime(h->storage->device_ordinal, rc);
        if (!rt) return rc;
        return rt->read_bytes(h->storage->entry.base, data, byte_len);
    }

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_off,
                            void *src_buf, uint64_t src_off, size_t byte_len) {
        auto *dh = static_cast<VkDeviceBufHandle *>(dst_buf);
        auto *sh = static_cast<VkDeviceBufHandle *>(src_buf);
        if (!dh || !sh || !dh->storage || !sh->storage) return HE_INVALID;
        if (dst_off > dh->storage->byte_size || byte_len > dh->storage->byte_size - dst_off ||
            src_off > sh->storage->byte_size || byte_len > sh->storage->byte_size - src_off) {
            return HE_INVALID;
        }
        if (byte_len == 0) return HE_OK;
        if (dh->storage->entry.mapped && sh->storage->entry.mapped) {
            std::memmove(static_cast<uint8_t *>(dh->storage->entry.mapped) + dst_off,
                         static_cast<const uint8_t *>(sh->storage->entry.mapped) + src_off,
                         byte_len);
            return HE_OK;
        }
        if (dh->storage->device_ordinal == sh->storage->device_ordinal) {
            static std::mutex mu;
            std::lock_guard<std::mutex> lk(mu);
            int rc = HE_OK;
            Vulkan *rt = acquire_eager_runtime(dh->storage->device_ordinal, rc);
            if (!rt) return rc;
            return rt->submit_transfer(sh->storage->entry.buffer, src_off,
                                       dh->storage->entry.buffer, dst_off, byte_len);
        }
        std::vector<uint8_t> tmp(byte_len);
        HE_TRY(buf_read(src_buf, tmp.data(), byte_len));
        return buf_write(dst_buf, tmp.data(), byte_len);
    }

    static void *buf_raw_ptr(void *buf) {
        auto *h = static_cast<VkDeviceBufHandle *>(buf);
        return (h && h->storage) ? const_cast<uint8_t *>(h->storage->entry.base) : nullptr;
    }

    static bool buf_meta(void *buf, int32_t &dev, uint64_t &count,
                         uint32_t &dtype, uint64_t &byte_size) {
        auto *h = static_cast<VkDeviceBufHandle *>(buf);
        if (!h || !h->storage) return false;
        dev = h->storage->device_ordinal;
        count = h->storage->count;
        dtype = h->storage->dtype;
        byte_size = h->storage->byte_size;
        return true;
    }

    static int copy_slot_d2d(Vulkan *dst_rt, void *dst_ptr,
                             Vulkan *src_rt, const void *src_ptr, size_t bytes) {
        if (!dst_rt || !src_rt) return HE_INVALID;
        if (bytes == 0) return HE_OK;
        HE_TRY(src_rt->sync());
        HE_TRY(dst_rt->sync());
        if (dst_rt->shared.get() == src_rt->shared.get()) {
            const VkBufferEntry *se = nullptr, *de = nullptr;
            VkBufRef sr{}, dr{};
            if (src_rt->resolve_raw(src_ptr, se, sr) && dst_rt->resolve_raw(dst_ptr, de, dr)) {
                return dst_rt->submit_transfer(sr.buf, sr.total_byte_off,
                                               dr.buf, dr.total_byte_off, bytes);
            }
        }
        std::vector<uint8_t> tmp(bytes);
        HE_TRY(src_rt->read_bytes(src_ptr, tmp.data(), bytes));
        return dst_rt->write_bytes(dst_ptr, tmp.data(), bytes);
    }

    static int exec_eager_op(int32_t dev, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t eager_math_mode) {
        if (!spec || !out_buf || in_count > 3) return HE_INVALID;
        auto *ob = static_cast<VkDeviceBufHandle *>(out_buf);
        if (!ob->storage || ob->storage->device_ordinal != dev) return HE_INVALID;
        Slot slots[4]{};
        for (size_t k = 0; k < in_count; ++k) {
            auto *ib = static_cast<VkDeviceBufHandle *>(in_bufs[k]);
            if (!ib || !ib->storage || ib->storage->device_ordinal != dev) return HE_INVALID;
            HemeSpec ls{};
            ls.op = HE_LEAF;
            ls.count = ib->storage->count;
            ls.dtype = ib->storage->dtype;
            slots[k] = Slot{
                ls, reinterpret_cast<float *>(const_cast<uint8_t *>(ib->storage->entry.base)),
                ib->storage->dtype, ib->storage->byte_size
            };
        }
        HemeSpec out_spec = *spec;
        out_spec.dtype = ob->storage->dtype;
        if (!valid(out_spec, slots, in_count, 0, true, ob->storage->dtype)) return HE_INVALID;
        if (out_spec.count != ob->storage->count) return HE_INVALID;
        slots[in_count] = Slot{
            out_spec, reinterpret_cast<float *>(const_cast<uint8_t *>(ob->storage->entry.base)),
            ob->storage->dtype, ob->storage->byte_size
        };

        static std::mutex exec_mu;
        std::lock_guard<std::mutex> lk(exec_mu);
        int rc = HE_OK;
        Vulkan *rt = acquire_eager_runtime(dev, rc);
        if (!rt) return rc;
        if (rt->math_mode != eager_math_mode) {
            const HemeSessionOptions opt{eager_math_mode, 0, HE_DTYPE_F32};
            HE_TRY(rt->set_options(&opt));
        }
        bool has_typed = false, has_custom = false;
        HE_TRY(rt->prepare_scratch_for(slots, in_count + 1, has_typed, has_custom));
        VkRecordCtx &rcx = rt->scratch_rc;
        HE_TRY(rt->begin_transient_ctx(rcx, 16u, 64u));
        HE_TRY(rt->encode_slot(rcx, slots, in_count));
        HE_TRY(rt->finish_and_submit_ctx(rcx));
        return rt->sync();
    }

    static int host_alloc_pinned(int32_t dev, size_t byte_len, void **ptr_out) {
        int32_t cnt = 0;
        HE_TRY(device_count(&cnt));
        if (dev < 0 || dev >= cnt) return HE_DEVICE;
        void *mem = nullptr;
        const size_t padded = ((byte_len + 63u) & ~size_t(63u));
#if defined(__unix__) || defined(__APPLE__)
        if (posix_memalign(&mem, 64u, padded > 0 ? padded : 64u) != 0) mem = nullptr;
        bool locked = (mem != nullptr && padded > 0 && mlock(mem, padded) == 0);
#else
        mem = std::aligned_alloc(64u, padded > 0 ? padded : 64u);
        bool locked = false;
#endif
        if (!mem) return HE_ALLOC;
        std::memset(mem, 0, padded > 0 ? padded : 64u);
        {
            auto &reg = VkPinnedRegistry::get();
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.map[mem] = VkPinnedRegistry::Rec{padded, locked};
        }
        *ptr_out = mem;
        return HE_OK;
    }

    static int host_free_pinned(void *ptr) {
        if (!ptr) return HE_OK;
        VkPinnedRegistry::Rec rec{};
        {
            auto &reg = VkPinnedRegistry::get();
            std::lock_guard<std::mutex> lk(reg.mu);
            auto it = reg.map.find(ptr);
            if (it != reg.map.end()) { rec = it->second; reg.map.erase(it); }
        }
#if defined(__unix__) || defined(__APPLE__)
        if (rec.locked && rec.bytes > 0) munlock(ptr, rec.bytes);
#endif
        std::free(ptr);
        return HE_OK;
    }

    static int dlpack_export(void *buf, const int64_t *shape, int32_t ndim,
                             void **dl_managed_out) {
        auto *h = static_cast<VkDeviceBufHandle *>(buf);
        if (!h || !h->storage) return HE_INVALID;
        DLDataType dldt{};
        if (!heme_dtype_to_dlpack(h->storage->dtype, dldt)) return HE_UNSUPPORTED;
        uint64_t expected = 1;
        for (int32_t d = 0; d < ndim; ++d) {
            if (shape[d] <= 0) return HE_INVALID;
            if (!mul_checked(expected, static_cast<uint64_t>(shape[d]), expected)) return HE_INVALID;
        }
        if (expected != h->storage->count) return HE_INVALID;

        auto *mgr = new (std::nothrow) VkDlpackManager{};
        auto *dlm = new (std::nothrow) DLManagedTensor{};
        if (!mgr || !dlm) { delete mgr; delete dlm; return HE_ALLOC; }
        mgr->storage = h->storage;
        int64_t st = 1;
        for (int32_t d = ndim - 1; d >= 0; --d) {
            mgr->shape[d] = shape[d];
            mgr->strides[d] = st;
            st *= shape[d];
        }
        dlm->dl_tensor.data = const_cast<uint8_t *>(h->storage->entry.base);
        dlm->dl_tensor.device = DLDevice{kDLVulkan, h->storage->device_ordinal};
        dlm->dl_tensor.ndim = ndim;
        dlm->dl_tensor.dtype = dldt;
        dlm->dl_tensor.shape = ndim > 0 ? mgr->shape : nullptr;
        dlm->dl_tensor.strides = ndim > 0 ? mgr->strides : nullptr;
        dlm->dl_tensor.byte_offset = 0;
        dlm->manager_ctx = mgr;
        dlm->deleter = vk_dlpack_deleter;
        *dl_managed_out = dlm;
        return HE_OK;
    }

    static int dlpack_import(int32_t dev, void *dl_managed, void **buf_out,
                             uint64_t *count_out, uint32_t *dtype_out) {
        auto *dlm = static_cast<DLManagedTensor *>(dl_managed);
        if (!dlm) return HE_INVALID;
        const DLTensor &t = dlm->dl_tensor;
        if (t.device.device_type != kDLVulkan && t.device.device_type != kDLCPU) {
            return HE_UNSUPPORTED;
        }
        if (t.ndim < 0 || t.ndim > HEME_RANK || (t.ndim > 0 && !t.shape)) return HE_INVALID;
        uint32_t hdt = 0;
        if (!dlpack_to_heme_dtype(t.dtype, hdt)) return HE_UNSUPPORTED;
        uint64_t count = 1;
        for (int32_t d = 0; d < t.ndim; ++d) {
            if (t.shape[d] <= 0) return HE_INVALID;
            if (!mul_checked(count, static_cast<uint64_t>(t.shape[d]), count)) return HE_INVALID;
        }
        if (t.strides && t.ndim > 0) {
            int64_t expected = 1;
            for (int32_t d = t.ndim - 1; d >= 0; --d) {
                if (t.shape[d] > 1 && t.strides[d] != expected) return HE_UNSUPPORTED;
                expected *= t.shape[d];
            }
        }
        uint64_t bytes = 0;
        if (!dtype_byte_size(hdt, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
        if (!t.data && bytes > 0) return HE_INVALID;

        // Zero-copy round-trip when importing our own exported kDLVulkan tensor!
        if (t.device.device_type == kDLVulkan && dlm->deleter == vk_dlpack_deleter &&
            t.byte_offset == 0 && dlm->manager_ctx) {
            auto *mgr = static_cast<VkDlpackManager *>(dlm->manager_ctx);
            if (mgr->storage && mgr->storage->device_ordinal == dev) {
                auto st = mgr->storage;
                dlm->deleter(dlm);
                auto *h = new (std::nothrow) VkDeviceBufHandle{std::move(st)};
                if (!h) return HE_ALLOC;
                *buf_out = h;
                *count_out = count;
                *dtype_out = hdt;
                return HE_OK;
            }
        }
        // Generic kDLCPU / external kDLVulkan import: allocate persistent Vulkan buffer and copy.
        void *new_buf = nullptr;
        HE_TRY(buf_alloc(dev, count, hdt, &new_buf));
        const uint8_t *src = static_cast<const uint8_t *>(t.data) + t.byte_offset;
        const int rc = buf_write(new_buf, src, static_cast<size_t>(bytes));
        if (dlm->deleter) dlm->deleter(dlm);
        if (rc != HE_OK) { buf_free(new_buf); return rc; }
        *buf_out = new_buf;
        *count_out = count;
        *dtype_out = hdt;
        return HE_OK;
    }

    static int ipc_export_handle(void *buf, uint8_t *handle_out, size_t *len_inout) {
        auto *h = static_cast<VkDeviceBufHandle *>(buf);
        if (!h || !h->storage || *len_inout < HEME_IPC_HANDLE_SIZE) return HE_INVALID;
        auto &reg = VkPersistentBufRegistry::get();
        uint64_t id = 0;
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            if (h->storage->ipc_id == 0) {
                h->storage->ipc_id = reg.next_ipc_id.fetch_add(1, std::memory_order_relaxed);
                reg.by_ipc[h->storage->ipc_id] = h->storage;
            }
            id = h->storage->ipc_id;
        }
        int exported_fd = -1;
#if defined(__unix__) || defined(__APPLE__)
        if (h->storage->exportable_fd && h->storage->shared && h->storage->shared->pfn_get_memory_fd) {
            VkMemoryGetFdInfoKHR info{};
            info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
            info.memory = h->storage->entry.memory;
            info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            if (h->storage->shared->pfn_get_memory_fd(h->storage->shared->device, &info, &exported_fd) != VK_SUCCESS) {
                exported_fd = -1;
            }
        }
#endif
        std::memset(handle_out, 0, HEME_IPC_HANDLE_SIZE);
        static const char kMagic[8] = {'H', 'E', 'V', 'K', 'I', 'P', 'C', '1'};
        std::memcpy(handle_out, kMagic, 8);
        std::memcpy(handle_out + 8, &id, sizeof(id));
        std::memcpy(handle_out + 16, &h->storage->device_ordinal, sizeof(int32_t));
        std::memcpy(handle_out + 20, &exported_fd, sizeof(int32_t));
        std::memcpy(handle_out + 24, &h->storage->entry.bytes, sizeof(uint64_t));
        *len_inout = HEME_IPC_HANDLE_SIZE;
        return HE_OK;
    }

    static int ipc_import_handle(int32_t dev, const uint8_t *handle, size_t len,
                                 uint64_t count, uint32_t dtype, void **buf_out) {
        if (len < HEME_IPC_HANDLE_SIZE) return HE_INVALID;
        static const char kMagic[8] = {'H', 'E', 'V', 'K', 'I', 'P', 'C', '1'};
        if (std::memcmp(handle, kMagic, 8) != 0) return HE_INVALID;
        uint64_t id = 0;
        int32_t src_dev = -1, fd = -1;
        std::memcpy(&id, handle + 8, sizeof(id));
        std::memcpy(&src_dev, handle + 16, sizeof(int32_t));
        std::memcpy(&fd, handle + 20, sizeof(int32_t));
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;

        // Same-process live alias fast path (keeps live Vulkan VkBuffer/mapped memory shared).
        std::shared_ptr<VkDeviceBufStorage> st;
        {
            auto &reg = VkPersistentBufRegistry::get();
            std::lock_guard<std::mutex> lk(reg.mu);
            auto it = reg.by_ipc.find(id);
            if (it != reg.by_ipc.end()) st = it->second.lock();
        }
        if (st) {
#if defined(__unix__) || defined(__APPLE__)
            if (fd >= 0) close(fd);
#endif
            if (st->byte_size != bytes) return HE_INVALID;
            auto *h = new (std::nothrow) VkDeviceBufHandle{std::move(st)};
            if (!h) return HE_ALLOC;
            *buf_out = h;
            return HE_OK;
        }
#if defined(__unix__) || defined(__APPLE__)
        // Cross-process VK_KHR_external_memory_fd import path!
        if (fd >= 0) {
            std::shared_ptr<VkSharedDevice> sd;
            if (VkDeviceRegistry::get().get_device(dev, sd) != HE_OK || !sd->supports_ext_mem_fd) {
                close(fd);
                return HE_UNSUPPORTED;
            }
            const size_t alloc_bytes = (bytes < 16u) ? 16u : ((static_cast<size_t>(bytes) + 3u) & ~size_t(3u));
            VkExternalMemoryBufferCreateInfo ext_bci{};
            ext_bci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.pNext = &ext_bci;
            bci.size = alloc_bytes;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VkBuffer buf = VK_NULL_HANDLE;
            if (vkCreateBuffer(sd->device, &bci, nullptr, &buf) != VK_SUCCESS) { close(fd); return HE_ALLOC; }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(sd->device, buf, &req);
            uint32_t mt = find_mem_type_props(sd->mem_props, req.memoryTypeBits,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt == UINT32_MAX) mt = find_mem_type_props(sd->mem_props, req.memoryTypeBits, 0);
            VkImportMemoryFdInfoKHR imp{};
            imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            imp.fd = fd;
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext = &imp;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = mt;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            if (vkAllocateMemory(sd->device, &mai, nullptr, &mem) != VK_SUCCESS ||
                vkBindBufferMemory(sd->device, buf, mem, 0) != VK_SUCCESS) {
                vkDestroyBuffer(sd->device, buf, nullptr);
                if (mem != VK_NULL_HANDLE) vkFreeMemory(sd->device, mem, nullptr);
                return HE_ALLOC;
            }
            auto imp_st = std::make_shared<VkDeviceBufStorage>();
            imp_st->shared = sd;
            imp_st->device_ordinal = dev;
            imp_st->count = count;
            imp_st->dtype = dtype;
            imp_st->byte_size = bytes;
            imp_st->entry.bytes = alloc_bytes;
            imp_st->entry.buffer = buf;
            imp_st->entry.memory = mem;
            const VkMemoryPropertyFlags host_vis =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if ((sd->mem_props.memoryTypes[mt].propertyFlags & host_vis) == host_vis &&
                vkMapMemory(sd->device, mem, 0, VK_WHOLE_SIZE, 0, &imp_st->entry.mapped) == VK_SUCCESS) {
                imp_st->entry.base = static_cast<const uint8_t *>(imp_st->entry.mapped);
            } else {
                void *va = mmap(nullptr, alloc_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (va == MAP_FAILED) return HE_ALLOC;
                imp_st->entry.base = static_cast<const uint8_t *>(va);
                imp_st->entry.mmap_va = true;
            }
            {
                auto &reg = VkPersistentBufRegistry::get();
                std::lock_guard<std::mutex> lk(reg.mu);
                reg.by_base[imp_st->entry.base] = imp_st;
            }
            auto *h = new (std::nothrow) VkDeviceBufHandle{std::move(imp_st)};
            if (!h) return HE_ALLOC;
            *buf_out = h;
            return HE_OK;
        }
#endif
        (void)src_dev;
        return HE_INVALID;
    }
};

} // namespace
} // namespace heme

extern "C" HEME_API_EXPORT const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Vulkan>::api();
}
