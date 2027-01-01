// Apple Metal + MetalPerformanceShaders (MPS) native ABI v4 backend for Heme.
// Compiles embedded MSL kernels at runtime via MTLDevice::newLibraryWithSource
// with Apple Silicon hardware optimizations:
//   - Metal 3 `simdgroup_matrix` (`simdgroup_float8x8` / `simdgroup_half8x8`) tiled GEMM,
//     Split-K, coalesced GEMV, fused Bias+ReLU/GELU/SiLU epilogues, FlashAttention-2
//     forward & backward, Conv2d/Conv3d, Grouped GEMM, and tiled dequant QMatmul
//   - Single-encoder compute batching (zero MPS encoder breaks on fused/small/medium GEMM),
//     batch `setBuffers:offsets:withRange:`, PSO deduplication, flat param arena,
//     and `commandBufferWithUnretainedReferences` for pure-compute plans
//   - Native F32/F16/BF16 vectorized `float4`/`half4`/`ushort4` elementwise, broadcasts,
//     tiled 32x32 transpose, coalesced strided reductions, single-pass register-cached
//     LayerNorm/RMSNorm/Softmax, SwiGLU/Residual+Norm fusions, and Metal 3 Tier-2
//     `gpuAddress` multi-tensor Adam/AdamW/SGD & whole-graph MLP2 trainer
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "../common/dlpack_util.hpp"
#include "../common/engine.hpp"
#include "../common/host_comm.hpp"
#include "../common/patterns.hpp"
#include "../common/shm_region.hpp"
#include "metal_kernels.inc"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace heme {
namespace {

static_assert(sizeof(HemeSpec) == (11 + 3 * HEME_RANK) * sizeof(uint64_t),
              "HemeSpec v4 layout must match MetalSpec in kernels.metal");
static_assert(offsetof(HemeSpec, dtype) == (10 + 3 * HEME_RANK) * sizeof(uint64_t),
              "HemeSpec dtype offset must match MetalSpec in kernels.metal");

constexpr uint32_t kMetalTgSize = 256u;
constexpr uint64_t kMaxReduceRows = 32u;
constexpr uint64_t kMaxReduceParts = 256u;
constexpr uint32_t kMaxMultiOptBatch = 16u;

// Epilogue codes mirroring kernels.metal.
constexpr uint32_t kEpiNone     = 0u;
constexpr uint32_t kEpiBias     = 1u;
constexpr uint32_t kEpiReluBias = 2u;
constexpr uint32_t kEpiGeluBias = 3u;
constexpr uint32_t kEpiSiluBias = 4u;
constexpr uint32_t kEpiRelu     = 5u;
constexpr uint32_t kEpiGelu     = 6u;
constexpr uint32_t kEpiSilu     = 7u;

// --- Kernel parameter structs (layout-verified against kernels.metal) ---

struct ReducePartParams {
    uint64_t rows;
    uint64_t cols;
    uint64_t parts;
    uint64_t is_mean;
};

struct CountParams {
    uint64_t count;
    uint64_t pad;
};

struct HostValidation {
    int32_t failed;
    float loss;
};

struct CastParams {
    uint64_t count;
    uint32_t src_dtype;
    uint32_t dst_dtype;
};

struct GemmPrepParams {
    uint64_t count;
    uint32_t src_dtype;
    uint32_t round_mode;
};

struct FiniteTypedParams {
    uint64_t count;
    uint32_t dtype;
    uint32_t pad;
};

struct TypedIntParams {
    HemeSpec spec;
    uint32_t a_dtype;
    uint32_t b_dtype;
    uint32_t c_dtype;
    uint32_t out_dtype;
    uint32_t flags;
    uint32_t pad;
};

struct FlashVarlenParams {
    uint32_t num_seqs;
    uint32_t max_seqlen_q;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t Dh;
    uint32_t total_q;
    uint32_t total_k;
    uint32_t window_size;
    uint32_t causal;
    float scale;
    uint32_t q_dtype;
    uint32_t kv_dtype;
    uint32_t cu_dtype;
    uint32_t out_dtype;
    float dropout_p;
    uint32_t pad;
    uint64_t dropout_seed;
};

struct CrossEntropyRowsParams {
    uint64_t rows;
    uint64_t cols;
    uint32_t write_log_probs;
    uint32_t pad;
};

static_assert(sizeof(TypedIntParams) == sizeof(HemeSpec) + 24, "TypedIntParams layout mismatch");
static_assert(sizeof(FlashVarlenParams) == 72, "FlashVarlenParams layout mismatch");
static_assert(sizeof(CrossEntropyRowsParams) == 24, "CrossEntropyRowsParams layout mismatch");

inline bool is_metal_int_dtype(uint32_t dt) {
    return dt == HE_DTYPE_I8 || dt == HE_DTYPE_U8 || dt == HE_DTYPE_I16 || dt == HE_DTYPE_U16 ||
           dt == HE_DTYPE_I32 || dt == HE_DTYPE_U32 || dt == HE_DTYPE_I64 || dt == HE_DTYPE_U64 ||
           dt == HE_DTYPE_BOOL;
}

// Persistent device buffer handle & global registry (also resolves slot_alias_buf pointers!).
struct MetalDeviceBuf {
    id<MTLBuffer> buf = nil;
    void *contents = nullptr;
    int32_t device = 0;
    uint64_t count = 0;
    uint32_t dtype = HE_DTYPE_F32;
    uint64_t byte_size = 0;
    std::shared_ptr<ShmRegion> shm; // backs `buf` once the buffer is shared across processes
};

struct MetalDeviceBufRegistry {
    std::mutex mu;
    std::vector<MetalDeviceBuf *> entries;

    static MetalDeviceBufRegistry &instance() {
        // Never destroyed, like the statics below: buffers may be freed after static destructors run.
        static MetalDeviceBufRegistry &reg = *new MetalDeviceBufRegistry;
        return reg;
    }

    void add(MetalDeviceBuf *b) {
        std::lock_guard<std::mutex> lk(mu);
        entries.push_back(b);
    }

    void remove(MetalDeviceBuf *b) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (*it == b) { entries.erase(it); return; }
        }
    }

    void rebind(MetalDeviceBuf *b, id<MTLBuffer> buf, void *contents) {
        std::lock_guard<std::mutex> lk(mu);
        b->buf = buf;
        b->contents = contents;
    }

    bool resolve(const void *ptr, id<MTLBuffer> __strong &out_buf, NSUInteger &out_off) {
        std::lock_guard<std::mutex> lk(mu);
        const auto *p = static_cast<const uint8_t *>(ptr);
        for (MetalDeviceBuf *b : entries) {
            if (!b || !b->contents || !b->buf) continue;
            const auto *base = static_cast<const uint8_t *>(b->contents);
            const size_t len = static_cast<size_t>(b->buf.length);
            if (p >= base && static_cast<size_t>(p - base) < len) {
                out_buf = b->buf;
                out_off = static_cast<NSUInteger>(p - base);
                return true;
            }
        }
        return false;
    }
};

struct MetalStream {
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> last_cmd = nil;
    int32_t device = 0;
};

struct MetalEvent {
    id<MTLSharedEvent> event = nil;
    std::atomic<uint64_t> value{0};
    int32_t device = 0;
};

struct MetalIpcPayload {
    char magic[8];
    uint64_t byte_size;
    char shm_name[ShmRegion::kNameBytes];
};
static_assert(sizeof(MetalIpcPayload) <= HEME_IPC_HANDLE_SIZE, "Metal IPC payload must fit the ABI handle");
constexpr char kMetalIpcMagic[8] = {'H', 'E', 'M', 'T', 'L', 'S', 'H', 'M'};

struct GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t batches;
    uint64_t stride_a;
    uint64_t stride_b;
    uint64_t stride_c;
    uint32_t flags;
    uint32_t split_k;
};

struct ElemOpParams {
    uint64_t count;
    uint32_t op;
    uint32_t dtype;
};

struct Bcast2DParams {
    uint64_t rows;
    uint64_t cols;
    uint32_t op;
    uint32_t op2;
    uint32_t dtype;
    uint32_t flags;
};

struct FlatPairParams {
    uint64_t count;
    uint32_t mode;
    uint32_t op1;
    uint32_t op2;
    uint32_t dtype;
};

constexpr uint32_t kMaxElemChainOps = 64u;
constexpr uint32_t kMaxElemChainInputs = 8u;

struct ElemChainOp {
    uint8_t op;
    uint8_t kind;
    uint8_t arg_buf;
    uint8_t pad;
};

struct ElemChainParams {
    uint64_t count;
    uint32_t num_ops;
    uint32_t num_inputs;
    uint32_t vec_mask;
    uint32_t pad;
    ElemChainOp ops[kMaxElemChainOps];
};

struct TransposeParams {
    uint32_t batches;
    uint32_t dst_rows;
    uint32_t dst_cols;
    uint32_t dtype;
};

struct Permute0213Params {
    uint32_t d0;
    uint32_t d1;
    uint32_t d2;
    uint32_t d3;
    uint32_t dtype;
    uint32_t flags;
};

struct ReduceStridedParams {
    uint64_t outer;
    uint64_t cols;
    uint64_t inner;
    uint32_t is_mean;
    uint32_t pad;
};

struct MseParams {
    uint64_t count;
    uint64_t parts;
};

struct SwiGluParams {
    uint64_t count;
    uint32_t is_gelu;
    uint32_t dtype;
};

struct QMatmulParams {
    uint64_t M;
    uint64_t N;
    uint64_t K;
    uint64_t group_size;
    uint32_t quant_kind;
    uint32_t a_dtype;
    uint32_t out_dtype;
    uint32_t per_channel;
};

struct Conv3dParams {
    uint32_t N, D, H, W, C_in;
    uint32_t out_D, out_H, out_W, C_out;
    uint32_t kD, kH, kW;
    uint32_t sd, sh, sw;
    uint32_t pd, ph, pw;
    uint32_t dd, dh, dw;
    uint32_t groups;
    uint32_t x_dtype, w_dtype, b_dtype, out_dtype;
    uint32_t has_bias;
    uint32_t pad;
};

struct Conv2dImplicitParams {
    uint64_t B, H, W, C_in;
    uint64_t out_h, out_w, C_out;
    uint64_t kh, kw;
    uint64_t stride_h, stride_w;
    uint64_t pad_h, pad_w;
    uint64_t dil_h, dil_w;
    uint32_t has_bias;
    uint32_t epi_act;
};

struct GroupedGemmParams {
    uint64_t total_tokens;
    uint64_t N;
    uint64_t K;
    uint32_t E;
    uint32_t trans_b;
    uint32_t x_dtype;
    uint32_t w_dtype;
    uint32_t off_dtype;
    uint32_t out_dtype;
};

struct PagedAttnParams {
    uint32_t num_seqs;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t Dh;
    uint32_t num_blocks;
    uint32_t block_size;
    uint32_t max_blocks_per_seq;
    uint32_t sliding_window;
    float scale;
    uint32_t q_dtype;
    uint32_t kv_dtype;
    uint32_t meta_dtype;
    uint32_t out_dtype;
    uint32_t pad;
};

struct FlashAttnParams {
    uint32_t B;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t Tq;
    uint32_t Tk;
    uint32_t Dh;
    uint32_t mask_rows;
    uint32_t flags;
    uint32_t q_dtype;
    uint32_t mask_dtype;
    uint32_t out_dtype;
    uint32_t pad;
};

struct NormParams {
    uint64_t rows;
    uint64_t cols;
    uint32_t flags;
    uint32_t pad;
};

struct SoftmaxFusedParams {
    uint64_t rows;
    uint64_t cols;
    uint64_t mask_rows;
    uint32_t flags;
    uint32_t pad;
};

struct SoftmaxBwdParams {
    uint64_t rows;
    uint64_t cols;
    uint32_t has_scale;
    uint32_t pad;
};

struct AdamPowersParams {
    uint32_t flags;
    uint32_t pad;
};

struct OptStepParams {
    uint64_t count;
    uint32_t flags;
    uint32_t pad;
};

struct AdamTensorDescMetal {
    uint64_t n;
    uint64_t grad;
    uint64_t m_in;
    uint64_t v_in;
    uint64_t w_in;
    uint64_t m_out;
    uint64_t v_out;
    uint64_t w_out;
    uint32_t tg_start;
    uint16_t num_tgs;
    uint16_t flags;
};

struct AdamMultiParamsMetal {
    uint32_t count;
    uint32_t has_powers;
    uint32_t pow_flags;
    uint32_t has_wd;
    uint64_t p1, b1, one, p1_out, c1_out;
    uint64_t p2, b2, p2_out, c2_out;
    uint64_t a1, a2, c1_in, c2_in, eps, lr, wd;
    AdamTensorDescMetal t[kMaxMultiOptBatch];
};

struct SgdTensorDescMetal {
    uint64_t n;
    uint64_t grad;
    uint64_t m_in;
    uint64_t w_in;
    uint64_t m_out;
    uint64_t w_out;
    uint32_t tg_start;
    uint16_t num_tgs;
    uint16_t flags;
};

struct SgdMultiParamsMetal {
    uint32_t count;
    uint32_t pad;
    uint64_t beta, lr, wd;
    SgdTensorDescMetal t[kMaxMultiOptBatch];
};

struct Mlp2TrainParamsMetal {
    uint32_t B, In, Hid, Out;
    uint32_t check_flags, has_wd;
    uint64_t x, target;
    uint64_t W1, b1, W2, b2;
    uint64_t mW1, vW1, mb1, vb1, mW2, vW2, mb2, vb2;
    uint64_t W1_out, b1_out, W2_out, b2_out;
    uint64_t mW1_out, vW1_out, mb1_out, vb1_out, mW2_out, vW2_out, mb2_out, vb2_out;
    uint64_t p1, b1c, one, p2, b2c;
    uint64_t p1_out, c1_out, p2_out, c2_out;
    uint64_t a1, a2, eps, lr, wd;
    uint64_t seed, inv_n, loss_out;
};

static_assert(sizeof(ReducePartParams) == 32, "ReducePartParams layout mismatch");
static_assert(sizeof(CountParams) == 16, "CountParams layout mismatch");
static_assert(sizeof(HostValidation) == 8, "HostValidation layout mismatch");
static_assert(sizeof(CastParams) == 16, "CastParams layout mismatch");
static_assert(sizeof(GemmPrepParams) == 16, "GemmPrepParams layout mismatch");
static_assert(sizeof(FiniteTypedParams) == 16, "FiniteTypedParams layout mismatch");
static_assert(sizeof(GemmParams) == 48, "GemmParams layout mismatch");
static_assert(sizeof(ElemOpParams) == 16, "ElemOpParams layout mismatch");
static_assert(sizeof(Bcast2DParams) == 32, "Bcast2DParams layout mismatch");
static_assert(sizeof(FlatPairParams) == 24, "FlatPairParams layout mismatch");
static_assert(sizeof(TransposeParams) == 16, "TransposeParams layout mismatch");
static_assert(sizeof(Permute0213Params) == 24, "Permute0213Params layout mismatch");
static_assert(sizeof(ReduceStridedParams) == 32, "ReduceStridedParams layout mismatch");
static_assert(sizeof(MseParams) == 16, "MseParams layout mismatch");
static_assert(sizeof(SwiGluParams) == 16, "SwiGluParams layout mismatch");
static_assert(sizeof(QMatmulParams) == 48, "QMatmulParams layout mismatch");
static_assert(sizeof(Conv3dParams) == 112, "Conv3dParams layout mismatch");
static_assert(sizeof(Conv2dImplicitParams) == 128, "Conv2dImplicitParams layout mismatch");
static_assert(sizeof(GroupedGemmParams) == 48, "GroupedGemmParams layout mismatch");
static_assert(sizeof(PagedAttnParams) == 56, "PagedAttnParams layout mismatch");
static_assert(sizeof(FlashAttnParams) == 48, "FlashAttnParams layout mismatch");
static_assert(sizeof(NormParams) == 24, "NormParams layout mismatch");
static_assert(sizeof(SoftmaxFusedParams) == 32, "SoftmaxFusedParams layout mismatch");
static_assert(sizeof(SoftmaxBwdParams) == 24, "SoftmaxBwdParams layout mismatch");
static_assert(sizeof(AdamPowersParams) == 8, "AdamPowersParams layout mismatch");
static_assert(sizeof(OptStepParams) == 16, "OptStepParams layout mismatch");
static_assert(sizeof(AdamTensorDescMetal) == 72, "AdamTensorDescMetal layout mismatch");
static_assert(sizeof(AdamMultiParamsMetal) == 1296, "AdamMultiParamsMetal layout mismatch");
static_assert(sizeof(SgdTensorDescMetal) == 56, "SgdTensorDescMetal layout mismatch");
static_assert(sizeof(SgdMultiParamsMetal) == 928, "SgdMultiParamsMetal layout mismatch");
static_assert(sizeof(Mlp2TrainParamsMetal) == 368, "Mlp2TrainParamsMetal layout mismatch");

// --- Unified-memory communicator registry ---

using MetalCommRegistry = HostCommRegistry<0x48454D454D544C34ULL>; // "HEMEMTL4"

struct CustomOpEntry {
    std::string name;
    HemeCustomOpFn fn = nullptr;
    void *user_data = nullptr;
};

// --- Dtype classification helpers ---

inline bool is_native_vec_float(uint32_t dt) {
    return dt == HE_DTYPE_F32 || dt == HE_DTYPE_F16 || dt == HE_DTYPE_BF16;
}

inline bool is_aligned16(NSUInteger off) { return (off & 15u) == 0u; }

// --- Schedule liveness, transpose elision, and FlashAttention pre-pass state ---

struct ForwardMask {
    uint64_t count = 0;
    uint8_t phase = 0;
    std::vector<uint8_t> elided;
};

struct FlashAttnMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, scale_slot = 0, mask_slot = 0, out_slot = 0;
    uint64_t lse_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    bool interleaved = false;
    bool save_lse = false;
    std::vector<uint64_t> elided;
};

struct FlashAttnBwdMatch {
    uint64_t end_slot = 0;
    uint64_t q_in = 0, k_in = 0, v_in = 0, o_slot = 0, do_slot = 0;
    uint64_t scale_slot = 0, mask_slot = 0, lse_slot = 0, d_scratch_slot = 0;
    uint64_t dq_slot = 0, dk_slot = 0, dv_slot = 0;
    uint32_t B = 0, Hq = 0, Hkv = 0, Tq = 0, Tk = 0, Dh = 0, mask_rows = 1;
    bool has_mask = false;
    std::vector<uint64_t> elided;
};

struct MetalScheduleState {
    const Slot *slots;
    uint64_t count;
    bool training;
    bool elide_dead;
    uint64_t objective;

    std::vector<uint64_t> eff_a;
    std::vector<uint64_t> eff_b;
    std::vector<uint64_t> eff_c;
    std::vector<uint64_t> raw_last; // last reader in the graph itself (the slot itself if it has none)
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

    static bool ranges_overlap(const Slot &a, const Slot &b) {
        if (!a.raw() || !b.raw() || a.byte_size == 0 || b.byte_size == 0) return false;
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.raw());
        const uintptr_t a1 = a0 + static_cast<uintptr_t>(a.byte_size);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.raw());
        const uintptr_t b1 = b0 + static_cast<uintptr_t>(b.byte_size);
        return a0 < b1 && b0 < a1;
    }

    // With the buffer pool on, a slot's memory goes to later slots once its last reader in the graph has run. Ops
    // [first, last] run as one step, so what they read or write must stay intact up to `last`: no slot that the plan
    // writes after that last reader may overlap it. Returns `count` if so, else the slot whose rewrite must be undone.
    uint64_t pool_conflict(uint64_t first, uint64_t last) const {
        const auto intact = [&](uint64_t r) {
            for (uint64_t w = raw_last[r] + 1; w <= last; ++w) {
                if (slots[w].spec.op != HE_LEAF && !elided_slots[w] && ranges_overlap(slots[w], slots[r])) return false;
            }
            return true;
        };
        const FlashAttnBwdMatch *bwd =
            flash_bwd_match_idx[first] >= 0 ? &flash_bwd_matches[static_cast<size_t>(flash_bwd_match_idx[first])] : nullptr;
        const uint64_t start = bwd ? bwd->d_scratch_slot : first;
        for (uint64_t u = first; u <= last; ++u) {
            const auto &sp = slots[u].spec;
            if (sp.op == HE_LEAF || elide_op[u] || elide_transpose[u]) continue;
            if (!elided_slots[u] && !intact(u)) return start;
            const bool has[3] = {has_a_operand(sp), has_b_operand(sp), has_c_operand(sp)};
            const uint64_t raw[3] = {sp.a, sp.b, sp.c}, eff[3] = {eff_a[u], eff_b[u], eff_c[u]};
            for (int k = 0; k < 3; ++k) {
                if (!has[k]) continue;
                uint64_t via = raw[k], r = eff[k]; // `via`: the elided slot that led to `r`, if any
                for (; elide_op[r] || elide_transpose[r]; r = eff_a[r]) via = r;
                if (elided_slots[r] || intact(r)) continue;
                return elide_op[via] || (elide_transpose[via] && first == last) ? via : start;
            }
        }
        if (bwd) { // slots that the kernels use, but not the ops that they replace
            for (uint64_t r : {bwd->o_slot, bwd->lse_slot, start, bwd->has_mask ? bwd->mask_slot : start}) {
                if (!intact(r)) return start;
            }
        }
        return count;
    }

    MetalScheduleState(const Slot *slots_, uint64_t count_, bool training_, bool elide_dead_,
                       const Update *updates, size_t changes, uint64_t objective_,
                       bool full_fusion, const std::vector<uint8_t> &keep)
        : slots(slots_), count(count_), training(training_), elide_dead(elide_dead_),
          objective(objective_), eff_a(count_, 0), eff_b(count_, 0), eff_c(count_, 0),
          raw_last(count_), last_user(count_, 0), use_count(count_, 0), is_update_src(count_, 0),
          checked(count_, 0), elide_transpose(count_, 0), elide_op(count_, 0),
          elided_slots(count_, 0), flash_match_idx(count_, -1), flash_bwd_match_idx(count_, -1) {
        for (uint64_t j = 0; j < count; ++j) {
            eff_a[j] = slots[j].spec.a;
            eff_b[j] = slots[j].spec.b;
            eff_c[j] = slots[j].spec.c;
        }
        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                if (updates[u].source < count) is_update_src[updates[u].source] = 1;
            }
        }
        if (!elide_dead) return;

        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            raw_last[j] = j;
            if (sp.op == HE_LEAF) continue;
            if (has_a_operand(sp) && sp.a < count) raw_last[sp.a] = j;
            if (has_b_operand(sp) && sp.b < count) raw_last[sp.b] = j;
            if (has_c_operand(sp) && sp.c < count) raw_last[sp.c] = j;
        }
        auto can_elide_slot = [&](uint64_t j) -> bool {
            if (keep[j]) return false;
            if (training) return j != objective && !is_update_src[j];
            return raw_last[j] > j && j + 1 < count;
        };

        // Pre-pass 1 (per-slot dtype guarded): forward positive(relu), CSE exp(log_softmax), cancel double transposes.
        if (full_fusion) {
            std::vector<uint64_t> relu_of(count, count);
            std::vector<uint64_t> exp_of(count, count);
            std::vector<uint64_t> alias_of(count, count);
            for (uint64_t j = 0; j < count; ++j) {
                const auto &sp = slots[j].spec;
                if (sp.op == HE_LEAF) continue;
                if (has_a_operand(sp) && alias_of[eff_a[j]] < j) eff_a[j] = alias_of[eff_a[j]];
                if (has_b_operand(sp) && alias_of[eff_b[j]] < j) eff_b[j] = alias_of[eff_b[j]];
                if (has_c_operand(sp) && alias_of[eff_c[j]] < j) eff_c[j] = alias_of[eff_c[j]];
                const uint32_t jdt = slots[j].dtype;
                if (sp.op == HE_RELU && sp.rank == 0 && jdt == slots[eff_a[j]].dtype &&
                    is_native_vec_float(jdt)) {
                    relu_of[eff_a[j]] = j;
                } else if (sp.op == HE_POSITIVE && sp.rank == 0 && !keep[j] && relu_of[eff_a[j]] < j &&
                           jdt == slots[relu_of[eff_a[j]]].dtype) {
                    eff_a[j] = relu_of[eff_a[j]];
                } else if (sp.op == HE_EXP && sp.rank == 0 && jdt == HE_DTYPE_F32 &&
                           slots[eff_a[j]].dtype == HE_DTYPE_F32) {
                    if (exp_of[eff_a[j]] < j && can_elide_slot(j) &&
                        slots[exp_of[eff_a[j]]].dtype == jdt) {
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
                            tb1 == tb2 && tr1 == tc2 && tc1 == tr2 &&
                            jdt == slots[src1].dtype && slots[src1].dtype == slots[eff_a[src1]].dtype) {
                            alias_of[j] = eff_a[src1];
                            elide_op[j] = 1;
                            elided_slots[j] = 1;
                        }
                    }
                }
            }
        }

        // Liveness pass over effective operands.
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF || elide_op[j]) continue;
            auto mark = [&](uint64_t src) {
                if (src < count) {
                    if (j > last_user[src]) last_user[src] = j;
                    ++use_count[src];
                }
            };
            if (has_a_operand(sp)) mark(eff_a[j]);
            if (has_b_operand(sp)) mark(eff_b[j]);
            if (has_c_operand(sp)) mark(eff_c[j]);
        }

        // Pre-pass 2: elide 2D / batched-2D float transposes consumed only by compatible matmuls.
        if (full_fusion) {
            for (uint64_t t = 0; t < count; ++t) {
                if (!can_elide_slot(t) || use_count[t] == 0 || elide_op[t]) continue;
                uint64_t tb = 0, tr = 0, tc = 0;
                if (!match_transpose_spec(slots[t].spec, tb, tr, tc)) continue;
                if (slots[t].spec.count != tb * tr * tc) continue;
                if (!is_float_dtype(slots[t].dtype) || slots[t].dtype != slots[eff_a[t]].dtype) continue;

                bool ok = true;
                for (uint64_t j = t + 1; j <= last_user[t] && ok; ++j) {
                    const auto &sp = slots[j].spec;
                    if (sp.op == HE_LEAF || elide_op[j]) continue;
                    const bool uses_a = has_a_operand(sp) && (eff_a[j] == t);
                    const bool uses_b = has_b_operand(sp) && (eff_b[j] == t);
                    const bool uses_c = has_c_operand(sp) && (eff_c[j] == t);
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
                }
                if (ok) {
                    elide_transpose[t] = 1;
                    elided_slots[t] = 1;
                    const uint64_t src = eff_a[t];
                    if (last_user[t] > last_user[src]) last_user[src] = last_user[t];
                    use_count[src] += use_count[t];
                }
            }
        }

        // Pre-pass 3: detect FlashAttention forward (F32/F16/BF16, Tk >= 32, MHA & GQA)
        // and joint training FlashAttention forward + backward (F32, Tk >= 32).
        for (uint64_t i = 0; i < count; ++i) {
            if (elide_op[i] || elide_transpose[i] || keep[i]) continue;
            const auto &s_sc = slots[i].spec;
            if (s_sc.op != HE_MATMUL) continue;
            const uint64_t Dh = s_sc.inner;
            if (Dh != 32 && Dh != 64 && Dh != 128 && Dh != 256) continue;
            const uint64_t Tq = s_sc.rows, Tk = s_sc.cols;
            if (Tk < 32) continue;
            const uint64_t batches = s_sc.count / (Tq * Tk);
            if (batches == 0 || (batches > 1 && batch_layout(s_sc) != BatchLayout::Paired))
                continue;
            const uint64_t raw_a = eff_a[i], raw_b = eff_b[i];
            if (elide_transpose[raw_a]) continue;
            bool local_elide_kt = false;
            if (!elide_transpose[raw_b]) {
                if (training || elide_op[raw_b] || use_count[raw_b] != 1 || !can_elide_slot(raw_b)) {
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
            if (!is_right_scalar_op(sp_sc, HE_MUL, s_sc.count) || eff_a[n_sc] != i) continue;
            const uint64_t scale_slot = eff_b[n_sc];
            if (!is_external(scale_slot, i) || scale_slot == raw_b) continue;

            uint64_t cur = next_op(n_sc + 1);
            if (cur >= count) continue;
            bool has_mask = false;
            uint64_t mask_slot = 0, masked_slot = 0, mask_rows = 1;
            uint64_t ls_slot = cur;
            if (slots[cur].spec.op == HE_ADD && eff_a[cur] == n_sc &&
                slots[cur].spec.count == s_sc.count) {
                const auto &sm = slots[cur].spec;
                const uint64_t cur_b = eff_b[cur];
                if (sm.rank == 2 && sm.left[0] == sm.dims[1] && sm.left[1] == 1 &&
                    sm.right[0] == 0 && sm.right[1] == 1 && sm.dims[1] % Tk == 0) {
                    mask_rows = sm.dims[1] / Tk;
                } else if (is_flat_op(sm, HE_ADD, s_sc.count)) {
                    mask_rows = batches * Tq;
                } else {
                    continue;
                }
                if (!is_external(cur_b, i) || cur_b == raw_b) continue;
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
            if (!is_external(v_slot, i) || v_slot == raw_b) continue;

            if (!training) {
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

                if (!dead_after(i, end_slot) || !dead_after(n_sc, end_slot) ||
                    (has_mask && !dead_after(masked_slot, end_slot)) ||
                    !dead_after(ls_slot, end_slot) || !dead_after(exp_slot, end_slot)) {
                    continue;
                }

                const uint32_t fa_dt = slots[q_in].dtype;
                const bool fa_dt_ok =
                    is_native_vec_float(fa_dt) &&
                    slots[k_in].dtype == fa_dt && slots[v_in].dtype == fa_dt &&
                    slots[out_slot].dtype == fa_dt &&
                    slots[q_slot].dtype == fa_dt && slots[k_slot].dtype == fa_dt &&
                    slots[k_src].dtype == fa_dt && slots[v_src].dtype == fa_dt &&
                    slots[v_slot].dtype == fa_dt && slots[hd_slot].dtype == fa_dt &&
                    slots[scale_slot].dtype == HE_DTYPE_F32 &&
                    (!has_mask || slots[mask_slot].dtype == HE_DTYPE_F32 ||
                     (fa_dt != HE_DTYPE_F32 && slots[mask_slot].dtype == fa_dt));
                if (!fa_dt_ok) continue;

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
                fm.elided = {i, n_sc};
                if (has_mask) fm.elided.push_back(masked_slot);
                fm.elided.push_back(ls_slot);
                fm.elided.push_back(exp_slot);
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
            } else if (full_fusion) {
                if (slots[q_slot].dtype != HE_DTYPE_F32 || slots[k_slot].dtype != HE_DTYPE_F32 ||
                    slots[v_slot].dtype != HE_DTYPE_F32 || slots[hd_slot].dtype != HE_DTYPE_F32 ||
                    slots[scale_slot].dtype != HE_DTYPE_F32 ||
                    slots[ls_slot].dtype != HE_DTYPE_F32 || slots[i].dtype != HE_DTYPE_F32 ||
                    (has_mask && slots[mask_slot].dtype != HE_DTYPE_F32)) {
                    continue;
                }
                if (!dead_after(i, exp_slot) || !dead_after(n_sc, exp_slot) ||
                    (has_mask && !dead_after(masked_slot, exp_slot)) ||
                    !dead_after(ls_slot, exp_slot) || !can_elide_slot(exp_slot)) {
                    continue;
                }
                for (uint64_t b0 = next_op(hd_slot + 1); b0 < count; b0 = next_op(b0 + 1)) {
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
                    if (elide_transpose[do_slot] || slots[do_slot].dtype != HE_DTYPE_F32) continue;

                    uint64_t b[10];
                    b[0] = b0;
                    bool seq_ok = true;
                    for (unsigned k = 1; k < 10; ++k) {
                        b[k] = next_op(b[k - 1] + 1);
                        if (b[k] >= count || slots[b[k]].dtype != HE_DTYPE_F32) {
                            seq_ok = false; break;
                        }
                    }
                    if (!seq_ok) continue;

                    const auto &sp_b1 = slots[b[1]].spec;
                    if (sp_b1.op != HE_MATMUL || !elide_transpose[eff_a[b[1]]] ||
                        eff_a[eff_a[b[1]]] != exp_slot || eff_b[b[1]] != do_slot ||
                        sp_b1.rows != Tk || sp_b1.inner != Tq || sp_b1.cols != Dh ||
                        sp_b1.count != batches * Tk * Dh ||
                        (batches != 1 && batch_layout(sp_b1) != BatchLayout::Paired)) {
                        continue;
                    }
                    const auto &sp_b2 = slots[b[2]].spec;
                    if (!is_flat_op(sp_b2, HE_MUL, s_sc.count) ||
                        !((eff_a[b[2]] == b[0] && eff_b[b[2]] == exp_slot) ||
                          (eff_a[b[2]] == exp_slot && eff_b[b[2]] == b[0]))) {
                        continue;
                    }
                    const auto &sp_b3 = slots[b[3]].spec;
                    if (sp_b3.op != HE_SUM || eff_a[b[3]] != b[2] || sp_b3.inner != 1 ||
                        sp_b3.cols != Tk || sp_b3.count != batches * Tq) {
                        continue;
                    }
                    const auto &sp_b4 = slots[b[4]].spec;
                    if (!is_col_bcast_2d(sp_b4, HE_MUL, batches * Tq, Tk) ||
                        eff_a[b[4]] != exp_slot || eff_b[b[4]] != b[3]) {
                        continue;
                    }
                    const auto &sp_b5 = slots[b[5]].spec;
                    if (!is_flat_op(sp_b5, HE_SUB, s_sc.count) ||
                        eff_a[b[5]] != b[2] || eff_b[b[5]] != b[4]) {
                        continue;
                    }
                    const auto &sp_b6 = slots[b[6]].spec;
                    if (!is_right_scalar_op(sp_b6, HE_MUL, s_sc.count) ||
                        eff_a[b[6]] != b[5] || eff_b[b[6]] != scale_slot) {
                        continue;
                    }
                    const auto &sp_b7 = slots[b[7]].spec;
                    if (sp_b7.op != HE_MATMUL || eff_a[b[7]] != b[6] ||
                        elide_transpose[eff_b[b[7]]] || eff_b[b[7]] != k_slot ||
                        sp_b7.rows != Tq || sp_b7.inner != Tk || sp_b7.cols != Dh ||
                        sp_b7.count != batches * Tq * Dh ||
                        (batches != 1 && batch_layout(sp_b7) != BatchLayout::Paired)) {
                        continue;
                    }
                    const auto &sp_b8 = slots[b[8]].spec;
                    if (sp_b8.op != HE_MATMUL || !elide_transpose[eff_a[b[8]]] ||
                        eff_a[eff_a[b[8]]] != q_slot || eff_b[b[8]] != b[6] ||
                        sp_b8.rows != Dh || sp_b8.inner != Tq || sp_b8.cols != Tk ||
                        sp_b8.count != batches * Dh * Tk ||
                        (batches != 1 && batch_layout(sp_b8) != BatchLayout::Paired)) {
                        continue;
                    }
                    uint64_t tb9 = 0, tr9 = 0, tc9 = 0;
                    if (!match_transpose_spec(slots[b[9]].spec, tb9, tr9, tc9) ||
                        eff_a[b[9]] != b[8] || tb9 != batches || tr9 != Tk || tc9 != Dh) {
                        continue;
                    }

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
                    fm.elided = {n_sc, exp_slot}; // `i` and `ls_slot` hold data for the backward pass
                    if (has_mask) fm.elided.push_back(masked_slot);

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

    uint64_t next_op(uint64_t pos) const {
        while (pos < count &&
               (slots[pos].spec.op == HE_LEAF || elide_transpose[pos] || elide_op[pos])) {
            ++pos;
        }
        return pos;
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

    bool is_external(uint64_t slot_id, uint64_t start) const {
        return slot_id < start || (slot_id < count && slots[slot_id].spec.op == HE_LEAF);
    }

    bool is_f32(uint64_t slot_id) const {
        return slot_id < count && slots[slot_id].dtype == HE_DTYPE_F32;
    }
};

inline uint64_t collect_leading_reduce_chain(const MetalScheduleState &st, uint64_t first,
                                             uint64_t op, std::vector<uint64_t> &chain,
                                             uint64_t &total_rows, bool require_f32 = true) {
    chain.clear();
    if (require_f32 && !st.is_f32(first)) return first;
    chain.push_back(first);
    total_rows = st.slots[first].spec.cols;
    uint64_t last = first;
    while (true) {
        const uint64_t nxt = st.next_op(last + 1);
        if (nxt >= st.count) break;
        const auto &sn = st.slots[nxt].spec;
        if (sn.op != op || st.eff_a[nxt] != last || sn.count != sn.inner) break;
        if (require_f32 && !st.is_f32(nxt)) break;
        total_rows *= sn.cols;
        last = nxt;
        chain.push_back(nxt);
    }
    return last;
}

inline bool match_norm_dgamma_chain(const MetalScheduleState &st, uint64_t s_dyn, uint64_t dy_slot,
                                    uint64_t rows, uint64_t cols, uint64_t &norm_slot,
                                    std::vector<uint64_t> &dg_chain, uint64_t &last_dg) {
    if (s_dyn >= st.count || !st.is_f32(s_dyn) ||
        !is_flat_op(st.slots[s_dyn].spec, HE_MUL, rows * cols))
        return false;
    if (st.eff_a[s_dyn] == dy_slot) norm_slot = st.eff_b[s_dyn];
    else if (st.eff_b[s_dyn] == dy_slot) norm_slot = st.eff_a[s_dyn];
    else return false;
    if (!st.is_f32(norm_slot)) return false;

    const uint64_t dg0 = st.next_op(s_dyn + 1);
    if (dg0 >= st.count || !st.is_f32(dg0) || st.slots[dg0].spec.op != HE_SUM ||
        st.eff_a[dg0] != s_dyn || st.slots[dg0].spec.count != st.slots[dg0].spec.inner) {
        return false;
    }
    uint64_t dg_rows = 0;
    last_dg = collect_leading_reduce_chain(st, dg0, HE_SUM, dg_chain, dg_rows, true);
    return dg_rows == rows && st.slots[last_dg].spec.count == cols;
}

inline bool match_descend_tail(const MetalScheduleState &st, uint64_t start_pos, uint64_t n,
                               uint64_t dir_slot, uint64_t match_start,
                               uint64_t &w_in, uint64_t &w_out,
                               uint64_t &lr_slot, bool &has_wd, uint64_t &wd_slot,
                               uint64_t tail_slots[4], unsigned &tail_len) {
    const uint64_t t0 = start_pos;
    if (t0 >= st.count) return false;
    const uint64_t t1 = st.next_op(t0 + 1);
    if (t1 >= st.count) return false;
    const auto &o0 = st.slots[t0].spec;
    const auto &o1 = st.slots[t1].spec;
    if (is_right_scalar_op(o0, HE_MUL, n) && st.eff_a[t0] == dir_slot &&
        st.is_external(st.eff_b[t0], match_start) &&
        is_flat_op(o1, HE_SUB, n) && st.eff_b[t1] == t0 &&
        st.is_external(st.eff_a[t1], match_start) &&
        st.is_f32(t0) && st.is_f32(t1) && st.is_f32(st.eff_a[t1]) && st.is_f32(st.eff_b[t0])) {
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
        st.is_external(st.eff_a[t0], match_start) && st.is_external(st.eff_b[t0], match_start) &&
        is_flat_op(o1, HE_ADD, n) && st.eff_a[t1] == dir_slot && st.eff_b[t1] == t0 &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[t2] == t1 &&
        st.is_external(st.eff_b[t2], match_start) &&
        is_flat_op(o3, HE_SUB, n) && st.eff_a[t3] == st.eff_a[t0] && st.eff_b[t3] == t2 &&
        st.is_f32(t0) && st.is_f32(t1) && st.is_f32(t2) && st.is_f32(t3) &&
        st.is_f32(st.eff_a[t3]) && st.is_f32(st.eff_b[t0]) && st.is_f32(st.eff_b[t2])) {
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

inline bool match_adam_powers(const MetalScheduleState &st, uint64_t pos, uint64_t p_idx[4]) {
    if (pos >= st.count || !st.is_f32(pos) || !is_flat_op(st.slots[pos].spec, HE_MUL, 1)) return false;
    const uint64_t k1 = st.next_op(pos + 1);
    const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
    const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
    if (k3 >= st.count) return false;
    const auto &s1 = st.slots[k1].spec;
    const auto &s2 = st.slots[k2].spec;
    const auto &s3 = st.slots[k3].spec;
    if (!is_flat_op(s1, HE_SUB, 1) || st.eff_b[k1] != pos ||
        !st.is_external(st.eff_a[k1], pos) ||
        !is_flat_op(s2, HE_MUL, 1) || !st.is_external(st.eff_a[k2], pos) ||
        !st.is_external(st.eff_b[k2], pos) ||
        !is_flat_op(s3, HE_SUB, 1) || st.eff_b[k3] != k2 ||
        st.eff_a[k1] != st.eff_a[k3]) {
        return false;
    }
    if (!st.is_f32(k1) || !st.is_f32(k2) || !st.is_f32(k3) ||
        !st.is_f32(st.eff_a[pos]) || !st.is_f32(st.eff_b[pos]) || !st.is_f32(st.eff_a[k1]) ||
        !st.is_f32(st.eff_a[k2]) || !st.is_f32(st.eff_b[k2])) {
        return false;
    }
    p_idx[0] = pos; p_idx[1] = k1; p_idx[2] = k2; p_idx[3] = k3;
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

inline bool match_adam_step_at(const MetalScheduleState &st, uint64_t i, AdamMatch &m) {
    if (!st.training || !st.is_f32(i)) return false;
    const auto &s0 = st.slots[i].spec;
    if (!is_flat_op(s0, HE_SQUARE, s0.count)) return false;
    const uint64_t n = s0.count;
    uint64_t idx[16];
    idx[0] = i;
    for (unsigned k = 1; k < 12; ++k) {
        idx[k] = st.next_op(idx[k - 1] + 1);
        if (idx[k] >= st.count || !st.is_f32(idx[k])) return false;
    }
    const uint64_t grad = st.eff_a[idx[0]];
    if (!st.is_f32(grad)) return false;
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
        is_right_scalar_op(o1, HE_MUL, n) && st.eff_a[idx[1]] == grad && st.is_external(st.eff_b[idx[1]], i) &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[idx[2]] == idx[0] && st.is_external(st.eff_b[idx[2]], i) &&
        is_right_scalar_op(o3, HE_MUL, n) && st.is_external(st.eff_a[idx[3]], i) && st.is_external(st.eff_b[idx[3]], i) &&
        is_flat_op(o4, HE_ADD, n) && st.eff_a[idx[4]] == idx[3] && st.eff_b[idx[4]] == idx[1] &&
        is_right_scalar_op(o5, HE_MUL, n) && st.is_external(st.eff_a[idx[5]], i) && st.is_external(st.eff_b[idx[5]], i) &&
        is_flat_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[2] &&
        is_right_scalar_op(o7, HE_DIV, n) && st.eff_a[idx[7]] == idx[4] && st.is_external(st.eff_b[idx[7]], i) &&
        is_right_scalar_op(o8, HE_DIV, n) && st.eff_a[idx[8]] == idx[6] && st.is_external(st.eff_b[idx[8]], i) &&
        is_flat_op(o9, HE_SQRT, n) && st.eff_a[idx[9]] == idx[8] &&
        is_right_scalar_op(o10, HE_ADD, n) && st.eff_a[idx[10]] == idx[9] && st.is_external(st.eff_b[idx[10]], i) &&
        is_flat_op(o11, HE_DIV, n) && st.eff_a[idx[11]] == idx[7] && st.eff_b[idx[11]] == idx[10];
    if (!head_ok) return false;
    if (!st.is_f32(st.eff_a[idx[3]]) || !st.is_f32(st.eff_a[idx[5]]) ||
        !st.is_f32(st.eff_b[idx[1]]) || !st.is_f32(st.eff_b[idx[2]]) ||
        !st.is_f32(st.eff_b[idx[3]]) || !st.is_f32(st.eff_b[idx[5]]) ||
        !st.is_f32(st.eff_b[idx[7]]) || !st.is_f32(st.eff_b[idx[8]]) ||
        !st.is_f32(st.eff_b[idx[10]])) {
        return false;
    }

    uint64_t w_slot = 0, w_out_slot = 0, lr_slot = 0, wd_slot = 0;
    bool has_wd = false;
    uint64_t tail[4]{};
    unsigned tail_len = 0;
    if (!match_descend_tail(st, st.next_op(idx[11] + 1), n, idx[11], i,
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

struct SgdMatch {
    uint64_t n = 0;
    uint64_t grad = 0, m_in = 0, w_in = 0, m_out = 0, w_out = 0;
    uint64_t beta = 0, lr = 0, wd = 0;
    bool has_mom = false, has_wd = false;
    uint64_t end_pos = 0;
    uint64_t elide_list[5]{};
    unsigned elide_n = 0;
};

inline bool match_sgd_step_at(const MetalScheduleState &st, uint64_t i, SgdMatch &m) {
    if (!st.training || !st.is_f32(i)) return false;
    const auto &s0 = st.slots[i].spec;
    if (!is_right_scalar_op(s0, HE_MUL, s0.count)) return false;
    const uint64_t n = s0.count;
    const uint64_t k1 = st.next_op(i + 1);
    if (k1 >= st.count || !st.is_f32(k1)) return false;
    const auto &s1 = st.slots[k1].spec;

    // Case 1: Plain SGD
    if (is_flat_op(s1, HE_SUB, n) && st.eff_b[k1] == i &&
        st.is_external(st.eff_a[k1], i) && st.dead_after(i, k1) &&
        st.is_f32(st.eff_a[i]) && st.is_f32(st.eff_b[i]) && st.is_f32(st.eff_a[k1])) {
        m = SgdMatch{};
        m.n = n; m.grad = st.eff_a[i]; m.w_in = st.eff_a[k1]; m.w_out = k1; m.lr = st.eff_b[i];
        m.end_pos = k1; m.elide_list[0] = i; m.elide_n = 1;
        return true;
    }
    // Case 2: SGD + momentum (+ optional decoupled WD)
    if (is_flat_op(s1, HE_ADD, n) && st.eff_a[k1] == i && st.is_external(st.eff_b[k1], i) &&
        st.is_f32(st.eff_a[i]) && st.is_f32(st.eff_b[i]) && st.is_f32(st.eff_b[k1])) {
        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (match_descend_tail(st, st.next_op(k1 + 1), n, k1, i,
                               w_in, w_out, lr_slot, has_wd, wd_slot, tail, tail_len)) {
            if (st.dead_after(i, w_out)) {
                bool all_dead = true;
                for (unsigned t = 0; t + 1 < tail_len && all_dead; ++t) {
                    if (!st.dead_after(tail[t], w_out)) all_dead = false;
                }
                if (all_dead) {
                    m = SgdMatch{};
                    m.n = n; m.grad = st.eff_b[k1]; m.m_in = st.eff_a[i]; m.w_in = w_in;
                    m.m_out = k1; m.w_out = w_out; m.beta = st.eff_b[i]; m.lr = lr_slot; m.wd = wd_slot;
                    m.has_mom = true; m.has_wd = has_wd; m.end_pos = w_out;
                    m.elide_list[0] = i; m.elide_n = 1;
                    for (unsigned t = 0; t + 1 < tail_len; ++t) m.elide_list[m.elide_n++] = tail[t];
                    return true;
                }
            }
        }
    }
    // Case 3: Plain SGD + decoupled WD
    const uint64_t k2 = st.next_op(k1 + 1);
    const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
    if (k3 < st.count && st.is_f32(k2) && st.is_f32(k3) &&
        is_flat_op(s1, HE_ADD, n) && st.eff_b[k1] == i && st.is_external(st.eff_a[k1], i) &&
        is_right_scalar_op(st.slots[k2].spec, HE_MUL, n) && st.eff_a[k2] == k1 &&
        st.is_external(st.eff_b[k2], i) &&
        is_flat_op(st.slots[k3].spec, HE_SUB, n) && st.eff_a[k3] == st.eff_a[i] &&
        st.eff_b[k3] == k2 &&
        st.is_f32(st.eff_a[k1]) && st.is_f32(st.eff_a[i]) && st.is_f32(st.eff_b[i]) &&
        st.is_f32(st.eff_b[k2]) &&
        st.dead_after(i, k3) && st.dead_after(k1, k3) && st.dead_after(k2, k3)) {
        m = SgdMatch{};
        m.n = n; m.grad = st.eff_a[k1]; m.w_in = st.eff_a[i]; m.w_out = k3;
        m.lr = st.eff_b[k2]; m.wd = st.eff_b[i]; m.has_wd = true; m.end_pos = k3;
        m.elide_list[0] = i; m.elide_list[1] = k1; m.elide_list[2] = k2; m.elide_n = 3;
        return true;
    }
    return false;
}

// --- Metal HAL helpers & MPS / Pipeline Cache / CompiledPlan structs ---

inline NSArray<id<MTLDevice>> *enumerate_metal_devices() {
    NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
    if (devices && devices.count > 0) return devices;
    id<MTLDevice> def = MTLCreateSystemDefaultDevice();
    if (def) return @[ def ];
    return @[];
}

inline void detect_apple_gpu_family(id<MTLDevice> dev, uint32_t &major, uint32_t &minor) {
    minor = 0;
    struct FamilyEntry {
        MTLGPUFamily family;
        uint32_t ver;
    };
    const FamilyEntry families[] = {
#if defined(__MAC_15_0)
        {static_cast<MTLGPUFamily>(1011), 11},
        {static_cast<MTLGPUFamily>(1010), 10},
#endif
        {MTLGPUFamilyApple9, 9},
        {MTLGPUFamilyApple8, 8},
        {MTLGPUFamilyApple7, 7},
        {MTLGPUFamilyApple6, 6},
        {MTLGPUFamilyApple5, 5},
        {MTLGPUFamilyApple4, 4},
        {MTLGPUFamilyApple3, 3},
        {MTLGPUFamilyApple2, 2},
        {MTLGPUFamilyApple1, 1},
    };
    for (const auto &f : families) {
        if ([dev supportsFamily:f.family]) {
            major = f.ver;
            return;
        }
    }
    if ([dev supportsFamily:static_cast<MTLGPUFamily>(2002)]) {
        major = 2;
    } else {
        major = 1;
    }
}

inline NSUInteger cap_grid(uint64_t g) {
    if (g == 0) return 1;
    return static_cast<NSUInteger>(g > 65535ULL ? 65535ULL : g);
}

struct MpsGemmKey {
    uint64_t m, n, k;
    bool trans_a, trans_b;
    bool operator==(const MpsGemmKey &o) const {
        return m == o.m && n == o.n && k == o.k && trans_a == o.trans_a && trans_b == o.trans_b;
    }
};

struct MpsGemmKeyHash {
    size_t operator()(const MpsGemmKey &k) const {
        uint64_t h = k.m * 0x9e3779b97f4a7c15ULL;
        h ^= k.n * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
        h ^= k.k * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
        h ^= (static_cast<uint64_t>(k.trans_a) << 1) | static_cast<uint64_t>(k.trans_b);
        return static_cast<size_t>(h);
    }
};

// Pipeline specialization cache key for function-constant GEMM/GEMV kernels.
struct GemmPsoKey {
    uint8_t kind;   // 0=sg64, 1=sg32, 2=sg_f16_64, 3=sg32_splitk, 4=gemv
    uint8_t trans_a;
    uint8_t trans_b;
    uint8_t epi;
    uint8_t a_dt;
    uint8_t b_dt;
    uint8_t out_dt;
    uint8_t round_mode;
    bool operator==(const GemmPsoKey &o) const {
        return kind == o.kind && trans_a == o.trans_a && trans_b == o.trans_b &&
               epi == o.epi && a_dt == o.a_dt && b_dt == o.b_dt &&
               out_dt == o.out_dt && round_mode == o.round_mode;
    }
};

struct GemmPsoKeyHash {
    size_t operator()(const GemmPsoKey &k) const {
        uint64_t v = (uint64_t(k.kind)) | (uint64_t(k.trans_a) << 4) | (uint64_t(k.trans_b) << 5) |
                     (uint64_t(k.epi) << 8) | (uint64_t(k.a_dt) << 16) | (uint64_t(k.b_dt) << 24) |
                     (uint64_t(k.out_dt) << 32) | (uint64_t(k.round_mode) << 40);
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return static_cast<size_t>(v);
    }
};

// Pipeline specialization cache key for zero-switch function-constant elementwise kernels.
struct ElemPsoKey {
    uint8_t kind;   // 0=unary, 1=bin_flat, 2=bin_rscalar, 3=bin_bcast2d, 4=bcast2d_unary, 5=flat_pair, 6=elem_chain
    uint8_t op1;
    uint8_t op2;
    uint8_t dtype;
    uint8_t mode;
    uint8_t dtype2;
    bool operator==(const ElemPsoKey &o) const {
        return kind == o.kind && op1 == o.op1 && op2 == o.op2 &&
               dtype == o.dtype && mode == o.mode && dtype2 == o.dtype2;
    }
};

struct ElemPsoKeyHash {
    size_t operator()(const ElemPsoKey &k) const {
        uint64_t v = (uint64_t(k.kind)) | (uint64_t(k.op1) << 8) | (uint64_t(k.op2) << 16) |
                     (uint64_t(k.dtype) << 24) | (uint64_t(k.mode) << 32) | (uint64_t(k.dtype2) << 40);
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return static_cast<size_t>(v);
    }
};

struct BufferEntry {
    const uint8_t *base = nullptr;
    size_t bytes = 0;
    id<MTLBuffer> buf = nil;
};

struct BufBinding {
    id<MTLBuffer> buf = nil;
    NSUInteger offset = 0;
    uint32_t index = 0;
};

enum class StepKind : uint8_t {
    Compute = 0,
    MpsMatmul = 1,
    CustomOp = 2
};

struct CompiledStep {
    StepKind kind = StepKind::Compute;
    bool uses_gpu_addr = false;
    // Compact compute dispatch state (buffers/offsets live in flat plan.buf_arena/off_arena -> 3x smaller L1D footprint!)
    id<MTLComputePipelineState> pso = nil;
    uint32_t buf_start = 0;
    uint32_t num_bufs = 0;
    uint32_t param_off = 0;
    uint32_t param_len = 0;
    uint32_t param_index = 0;
    uint8_t param2_bytes[16]{};
    uint32_t param2_len = 0;
    uint32_t param2_index = 0;
    MTLSize grid_size = {1, 1, 1};
    MTLSize tg_size = {1, 1, 1};
    // MPS Matmul state
    MPSMatrixMultiplication *mm = nil;
    MPSMatrix *mA = nil;
    MPSMatrix *mB = nil;
    MPSMatrix *mC = nil;
    NSUInteger mps_batches = 1;
    // Custom Op state
    HemeSpec custom_spec{};
    HemeCustomOpFn custom_fn = nullptr;
    void *custom_user = nullptr;
    const void *custom_a = nullptr;
    const void *custom_b = nullptr;
    const void *custom_c = nullptr;
    void *custom_out = nullptr;
    uint32_t custom_a_dtype = HE_DTYPE_F32;
    uint32_t custom_b_dtype = HE_DTYPE_F32;
    uint32_t custom_c_dtype = HE_DTYPE_F32;
    uint32_t custom_out_dtype = HE_DTYPE_F32;
    uint64_t custom_a_count = 0;
    uint64_t custom_b_count = 0;
    uint64_t custom_c_count = 0;
};

struct CompiledMetalPlan {
    ReplayKey key{0, 0, false};
    bool training = false;
    bool has_mps = false;
    bool has_custom = false;
    bool skip_initial_invalid_clear = false;
    bool owns_copies = false; // the plan may be gone before the GPU is done with its buffers
    std::vector<uint8_t> elided_slots;
    std::vector<uint8_t> param_arena;
    std::vector<id<MTLBuffer> __unsafe_unretained> buf_arena;
    std::vector<NSUInteger> off_arena;
    std::vector<id<MTLBuffer>> owned_bufs;
    std::vector<id<MTLResource> __unsafe_unretained> use_ro_res;
    std::vector<id<MTLResource> __unsafe_unretained> use_rw_res;
    std::vector<CompiledStep> steps;
    // GPU Indirect Command Buffer (ICB) replay cache (Apple7+ pure-compute plans).
    id<MTLIndirectCommandBuffer> icb = nil;
    id<MTLBuffer> icb_param_buf = nil;
    NSUInteger icb_count = 0;
    std::vector<id<MTLResource> __unsafe_unretained> icb_res;

    void retain_buf(id<MTLBuffer> buf) {
        if (!buf) return;
        for (const auto &b : owned_bufs) {
            if (b == buf) return;
        }
        owned_bufs.push_back(buf);
    }

    void track_indirect_buf(id<MTLBuffer> buf, bool writable) {
        if (!buf) return;
        retain_buf(buf);
        id<MTLResource> __unsafe_unretained r = buf;
        if (writable) {
            for (auto it = use_ro_res.begin(); it != use_ro_res.end(); ++it) {
                if (*it == r) {
                    use_ro_res.erase(it);
                    break;
                }
            }
            for (auto x : use_rw_res) if (x == r) return;
            use_rw_res.push_back(r);
        } else {
            for (auto x : use_rw_res) if (x == r) return;
            for (auto x : use_ro_res) if (x == r) return;
            use_ro_res.push_back(r);
        }
    }

    uint32_t alloc_param(const void *data, size_t len) {
        const size_t aligned = (param_arena.size() + 15u) & ~size_t(15u);
        param_arena.resize(aligned + len);
        std::memcpy(param_arena.data() + aligned, data, len);
        return static_cast<uint32_t>(aligned);
    }
};

struct Metal {
    static constexpr bool supports_typed_objective = true;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    int32_t device_ordinal = -1;
    bool has_simdgroup_matrix = false;
    bool has_gpu_addr = false;
    bool has_icb = false;
    bool has_bf16_metal31 = false;

    // Core compute pipelines.
    id<MTLComputePipelineState> pso_unary = nil;
    id<MTLComputePipelineState> pso_unary_vec4 = nil;
    id<MTLComputePipelineState> pso_binary_flat = nil;
    id<MTLComputePipelineState> pso_binary_flat_vec4 = nil;
    id<MTLComputePipelineState> pso_binary_right_scalar_vec4 = nil;
    id<MTLComputePipelineState> pso_binary_bcast2d_vec4 = nil;
    id<MTLComputePipelineState> pso_binary_strided = nil;
    id<MTLComputePipelineState> pso_gather_strided = nil;
    id<MTLComputePipelineState> pso_fill_vec4 = nil;
    id<MTLComputePipelineState> pso_transpose_2d = nil;
    id<MTLComputePipelineState> pso_permute_0213_vec4 = nil;
    id<MTLComputePipelineState> pso_copy = nil;
    id<MTLComputePipelineState> pso_copy_vec4 = nil;
    id<MTLComputePipelineState> pso_copy_bytes = nil;
    id<MTLComputePipelineState> pso_zero_bytes = nil;
    id<MTLComputePipelineState> pso_window = nil;
    id<MTLComputePipelineState> pso_window_typed = nil;
    id<MTLComputePipelineState> pso_window_unfold_vec4 = nil;
    id<MTLComputePipelineState> pso_window_fold_vec4 = nil;
    id<MTLComputePipelineState> pso_slice = nil;
    id<MTLComputePipelineState> pso_concat = nil;
    id<MTLComputePipelineState> pso_pad = nil;
    id<MTLComputePipelineState> pso_select = nil;
    id<MTLComputePipelineState> pso_select_vec4 = nil;
    id<MTLComputePipelineState> pso_rand_uniform = nil;
    id<MTLComputePipelineState> pso_reduce_warp_vec4 = nil;
    id<MTLComputePipelineState> pso_reduce_sum_mean = nil;
    id<MTLComputePipelineState> pso_reduce_part = nil;
    id<MTLComputePipelineState> pso_reduce_finish = nil;
    id<MTLComputePipelineState> pso_reduce_strided_vec4 = nil;
    id<MTLComputePipelineState> pso_reduce_strided_2d = nil;
    id<MTLComputePipelineState> pso_reduce_small_rows = nil;
    id<MTLComputePipelineState> pso_log_softmax_warp = nil;
    id<MTLComputePipelineState> pso_log_softmax_block = nil;
    id<MTLComputePipelineState> pso_log_softmax = nil;
    id<MTLComputePipelineState> pso_reduce_ext = nil;
    id<MTLComputePipelineState> pso_reduce_ext_strided_2d = nil;
    id<MTLComputePipelineState> pso_gather_axis = nil;
    id<MTLComputePipelineState> pso_scatter_add = nil;
    id<MTLComputePipelineState> pso_index_select = nil;
    id<MTLComputePipelineState> pso_index_add = nil;
    id<MTLComputePipelineState> pso_topk_indices = nil;
    id<MTLComputePipelineState> pso_topk_indices_typed = nil;
    id<MTLComputePipelineState> pso_cast_scalar = nil;
    id<MTLComputePipelineState> pso_cast_vec4 = nil;
    id<MTLComputePipelineState> pso_dequant_block = nil;
    id<MTLComputePipelineState> pso_prepare_gemm_f32 = nil;
    id<MTLComputePipelineState> pso_gemm_splitk_reduce = nil;
    id<MTLComputePipelineState> pso_qmatmul_block = nil;
    id<MTLComputePipelineState> pso_qmatmul_block_gemv_m1 = nil;
    id<MTLComputePipelineState> pso_qmatmul_block_sg = nil;
    id<MTLComputePipelineState> pso_qmatmul_w4a16_int4 = nil;
    id<MTLComputePipelineState> pso_qmatmul_w4a16_int4_sg = nil;
    id<MTLComputePipelineState> pso_qmatmul_w8a8 = nil;
    id<MTLComputePipelineState> pso_qmatmul_w8a8_tiled = nil;
    id<MTLComputePipelineState> pso_implicit_conv2d = nil;
    id<MTLComputePipelineState> pso_implicit_conv2d_sg = nil;
    id<MTLComputePipelineState> pso_conv3d = nil;
    id<MTLComputePipelineState> pso_conv3d_sg = nil;
    id<MTLComputePipelineState> pso_grouped_gemm = nil;
    id<MTLComputePipelineState> pso_grouped_gemm_sg = nil;
    id<MTLComputePipelineState> pso_paged_attn = nil;
    id<MTLComputePipelineState> pso_paged_attn_gqa = nil;
    id<MTLComputePipelineState> pso_flash_fwd_d32 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_d64 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_d128 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_d256 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_sg_d32 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_sg_d64 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_sg_d128 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_sg_f16_d32 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_sg_f16_d64 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_sg_f16_d128 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_d32 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_d64 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_d128 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_d256 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_sg_d32 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_sg_d64 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_sg_d128 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_sg_d256 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_d32 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_d64 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_d128 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_d256 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_sg_d32 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_sg_d64 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_sg_d128 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_sg_d256 = nil;
    id<MTLComputePipelineState> pso_flash_varlen = nil;
    id<MTLComputePipelineState> pso_cross_entropy_rows = nil;
    id<MTLComputePipelineState> pso_typed_int_unary = nil;
    id<MTLComputePipelineState> pso_typed_int_binary = nil;
    id<MTLComputePipelineState> pso_typed_int_reduce = nil;
    id<MTLComputePipelineState> pso_typed_int_reduce_long = nil;
    id<MTLComputePipelineState> pso_typed_move = nil;
    id<MTLComputePipelineState> pso_typed_add = nil;
    id<MTLComputePipelineState> pso_merge_f32_sum = nil;
    id<MTLComputePipelineState> pso_typed_int_matmul = nil;
    id<MTLComputePipelineState> pso_layernorm_fwd_warp = nil;
    id<MTLComputePipelineState> pso_layernorm_fwd_block = nil;
    id<MTLComputePipelineState> pso_layernorm_fwd = nil;
    id<MTLComputePipelineState> pso_rmsnorm_fwd_warp = nil;
    id<MTLComputePipelineState> pso_rmsnorm_fwd_block = nil;
    id<MTLComputePipelineState> pso_rmsnorm_fwd = nil;
    id<MTLComputePipelineState> pso_norm_bwd_dgb = nil;
    id<MTLComputePipelineState> pso_norm_bwd_dgb_vec4 = nil;
    id<MTLComputePipelineState> pso_layernorm_bwd_dx_warp = nil;
    id<MTLComputePipelineState> pso_layernorm_bwd_dx_block = nil;
    id<MTLComputePipelineState> pso_layernorm_bwd_dx = nil;
    id<MTLComputePipelineState> pso_rmsnorm_bwd_dx_warp = nil;
    id<MTLComputePipelineState> pso_rmsnorm_bwd_dx_block = nil;
    id<MTLComputePipelineState> pso_rmsnorm_bwd_dx = nil;
    id<MTLComputePipelineState> pso_softmax_fused_warp = nil;
    id<MTLComputePipelineState> pso_softmax_fused_block = nil;
    id<MTLComputePipelineState> pso_softmax_fused = nil;
    id<MTLComputePipelineState> pso_softmax_bwd_warp = nil;
    id<MTLComputePipelineState> pso_softmax_bwd = nil;
    id<MTLComputePipelineState> pso_swiglu_vec4 = nil;
    id<MTLComputePipelineState> pso_broadcast2d_unary_vec4 = nil;
    id<MTLComputePipelineState> pso_scale_add_row_vec4 = nil;
    id<MTLComputePipelineState> pso_scalar_op_fill_vec4 = nil;
    id<MTLComputePipelineState> pso_flat_pair_vec4 = nil;
    id<MTLComputePipelineState> pso_relu_bwd_vec4 = nil;
    id<MTLComputePipelineState> pso_mse_fwd_bwd = nil;
    id<MTLComputePipelineState> pso_mse_fwd_bwd_part = nil;
    id<MTLComputePipelineState> pso_adam_powers = nil;
    id<MTLComputePipelineState> pso_adam_step = nil;
    id<MTLComputePipelineState> pso_amsgrad_step = nil;
    id<MTLComputePipelineState> pso_lion_step = nil;
    id<MTLComputePipelineState> pso_adagrad_step = nil;
    id<MTLComputePipelineState> pso_rmsprop_step = nil;
    id<MTLComputePipelineState> pso_sgd_step = nil;
    id<MTLComputePipelineState> pso_adam_multi_step = nil;
    id<MTLComputePipelineState> pso_sgd_multi_step = nil;
    id<MTLComputePipelineState> pso_mlp2_train_small = nil;
    id<MTLComputePipelineState> pso_finite = nil;
    id<MTLComputePipelineState> pso_finite_typed = nil;
    id<MTLComputePipelineState> pso_pack_validation = nil;

    // Active batched command buffer and compute encoder.
    id<MTLCommandBuffer> active_cmd = nil;
    id<MTLComputeCommandEncoder> active_enc = nil;
    bool cmd_committed = false;

    // Reusable scratch and validation buffers.
    id<MTLBuffer> invalid_buf = nil;
    id<MTLBuffer> val_buf = nil;
    id<MTLBuffer> reduce_scratch_buf = nil;
    id<MTLBuffer> gemm_scratch_a = nil;
    id<MTLBuffer> gemm_scratch_b = nil;
    id<MTLBuffer> gemm_scratch_out = nil;
    id<MTLBuffer> f32_tmp_a = nil;
    id<MTLBuffer> f32_tmp_b = nil;
    id<MTLBuffer> f32_tmp_c = nil;
    id<MTLBuffer> f32_tmp_out = nil;

    // Sorted buffer registry resolving both dedicated buffers and pool_arena sub-slices.
    std::vector<BufferEntry> buffers;

    // Cached MPSMatrixMultiplication kernels and function-constant GEMM/GEMV/elementwise pipelines.
    std::unordered_map<MpsGemmKey, MPSMatrixMultiplication *, MpsGemmKeyHash> mps_cache;
    std::unordered_map<GemmPsoKey, id<MTLComputePipelineState>, GemmPsoKeyHash> gemm_pso_cache;
    std::unordered_map<ElemPsoKey, id<MTLComputePipelineState>, ElemPsoKeyHash> elem_pso_cache;

    // CompiledMetalPlan schedule cache keyed by ReplayKey.
    std::vector<CompiledMetalPlan> plan_cache;
    bool has_recording_key = false;
    ReplayKey recording_key{0, 0, false};

    // Forward dead-intermediate elision masks + O(1) index fast path (never raw pointers).
    std::vector<ForwardMask> forward_masks;
    size_t active_fwd_idx = SIZE_MAX;

    // Registered custom operators.
    std::vector<CustomOpEntry> custom_ops;

    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    uint32_t storage_dtype = HE_DTYPE_F32;
    bool pool_active = false;

    // --- HAL device discovery ---

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            *out = static_cast<int32_t>(devs.count);
            return HE_OK;
        }
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            if (ordinal < 0 || static_cast<NSUInteger>(ordinal) >= devs.count) return HE_DEVICE;
            id<MTLDevice> dev = devs[static_cast<NSUInteger>(ordinal)];
            std::memset(out, 0, sizeof(*out));
            out->ordinal = ordinal;
            out->kind = HE_KIND_METAL;
            out->memory_bytes = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
            detect_apple_gpu_family(dev, out->compute_major, out->compute_minor);
            const char *cname = dev.name.UTF8String;
            std::snprintf(out->name, HEME_DEVICE_NAME_LEN, "%s",
                          cname ? cname : "Apple Metal GPU");
            return HE_OK;
        }
    }

    // --- Lifecycle and pipeline setup ---

    id<MTLComputePipelineState> make_pipeline_fn(id<MTLFunction> fn) {
        if (!fn) return nil;
        NSError *err = nil;
        if (has_icb) {
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.supportIndirectCommandBuffers = YES;
            id<MTLComputePipelineState> pso =
                [device newComputePipelineStateWithDescriptor:desc
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&err];
            if (pso && !err) return pso;
            err = nil;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso || err) return nil;
        return pso;
    }

    id<MTLComputePipelineState> make_pipeline(NSString *name) {
        id<MTLFunction> fn = [library newFunctionWithName:name];
        return make_pipeline_fn(fn);
    }

    id<MTLComputePipelineState> get_gemm_pso(const GemmPsoKey &key) {
        auto it = gemm_pso_cache.find(key);
        if (it != gemm_pso_cache.end()) return it->second;
        @autoreleasepool {
            NSString *fn_name = nil;
            switch (key.kind) {
                case 0: fn_name = @"gemm_sg_64_kernel"; break;
                case 1: fn_name = @"gemm_sg_32_kernel"; break;
                case 2: fn_name = @"gemm_sg_f16_64_kernel"; break;
                case 3: fn_name = @"gemm_sg_32_splitk_kernel"; break;
                case 4: fn_name = @"gemv_sg_kernel"; break;
                case 5: fn_name = @"gemm_sg_bf16_64_kernel"; break;
                case 6: fn_name = @"gemm_sg_fp8_64_kernel"; break;
                default: return nil;
            }
            MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
            bool ta = (key.trans_a != 0);
            bool tb = (key.trans_b != 0);
            uint32_t epi = key.epi;
            uint32_t adt = key.a_dt;
            uint32_t bdt = key.b_dt;
            uint32_t odt = key.out_dt;
            uint32_t rmd = key.round_mode;
            [fcv setConstantValue:&ta  type:MTLDataTypeBool atIndex:0];
            [fcv setConstantValue:&tb  type:MTLDataTypeBool atIndex:1];
            [fcv setConstantValue:&epi type:MTLDataTypeUInt atIndex:2];
            [fcv setConstantValue:&adt type:MTLDataTypeUInt atIndex:3];
            [fcv setConstantValue:&bdt type:MTLDataTypeUInt atIndex:4];
            [fcv setConstantValue:&odt type:MTLDataTypeUInt atIndex:5];
            [fcv setConstantValue:&rmd type:MTLDataTypeUInt atIndex:6];

            NSError *err = nil;
            id<MTLFunction> fn = [library newFunctionWithName:fn_name constantValues:fcv error:&err];
            if (!fn || err) return nil;
            id<MTLComputePipelineState> pso = make_pipeline_fn(fn);
            if (!pso) return nil;
            gemm_pso_cache.emplace(key, pso);
            return pso;
        }
    }

    id<MTLComputePipelineState> get_elem_pso(const ElemPsoKey &key) {
        auto it = elem_pso_cache.find(key);
        if (it != elem_pso_cache.end()) return it->second;
        @autoreleasepool {
            NSString *fn_name = nil;
            switch (key.kind) {
                case 0: fn_name = @"unary_vec4_fc_kernel"; break;
                case 1: fn_name = @"binary_flat_vec4_fc_kernel"; break;
                case 2: fn_name = @"binary_right_scalar_vec4_fc_kernel"; break;
                case 3: fn_name = @"binary_bcast2d_vec4_fc_kernel"; break;
                case 4: fn_name = @"broadcast2d_unary_vec4_fc_kernel"; break;
                case 5: fn_name = @"flat_pair_vec4_fc_kernel"; break;
                case 6: fn_name = @"elem_chain_vec4_fc_kernel"; break;
                default: return nil;
            }
            MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
            uint32_t op1 = key.op1;
            uint32_t op2 = key.op2;
            uint32_t dt  = key.dtype;
            uint32_t md  = key.mode;
            uint32_t dt2 = key.dtype2;
            [fcv setConstantValue:&op1 type:MTLDataTypeUInt atIndex:10];
            [fcv setConstantValue:&op2 type:MTLDataTypeUInt atIndex:11];
            [fcv setConstantValue:&dt  type:MTLDataTypeUInt atIndex:12];
            [fcv setConstantValue:&md  type:MTLDataTypeUInt atIndex:13];
            [fcv setConstantValue:&dt2 type:MTLDataTypeUInt atIndex:14];

            NSError *err = nil;
            id<MTLFunction> fn = [library newFunctionWithName:fn_name constantValues:fcv error:&err];
            if (!fn || err) return nil;
            id<MTLComputePipelineState> pso = make_pipeline_fn(fn);
            if (!pso) return nil;
            elem_pso_cache.emplace(key, pso);
            return pso;
        }
    }

    int init(int32_t ordinal) {
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            if (ordinal < 0 || static_cast<NSUInteger>(ordinal) >= devs.count) return HE_DEVICE;
            device = devs[static_cast<NSUInteger>(ordinal)];
            device_ordinal = ordinal;
            queue = [device newCommandQueue];
            if (!queue) return HE_DEVICE;

            has_simdgroup_matrix = [device supportsFamily:MTLGPUFamilyApple7] ? true : false;
            has_icb = has_simdgroup_matrix;
            has_gpu_addr = false;
            has_bf16_metal31 = false;
            if (@available(macOS 13.0, *)) {
                if (device.argumentBuffersSupport == MTLArgumentBuffersTier2 &&
                    has_simdgroup_matrix) {
                    has_gpu_addr = true;
                }
            }
            if (@available(macOS 14.0, *)) {
                has_bf16_metal31 = has_simdgroup_matrix;
            }

            NSString *src = [NSString
                stringWithUTF8String:reinterpret_cast<const char *>(kHemeMetalSourceBytes)];
            if (!src) return HE_DEVICE;

            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.preprocessorMacros = @{
                @"HEME_HAS_SIMDGROUP_MATRIX" : has_simdgroup_matrix ? @1 : @0,
                @"HEME_HAS_GPU_ADDR" : has_gpu_addr ? @1 : @0,
            };
            if (@available(macOS 14.0, *)) {
                opts.languageVersion = MTLLanguageVersion3_1;
            }
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }

            NSError *err = nil;
            library = [device newLibraryWithSource:src options:opts error:&err];
            if (!library) return HE_DEVICE;

            struct PsoEntry {
                id<MTLComputePipelineState> __strong *dst;
                NSString *name;
            };
            const PsoEntry entries[] = {
                {&pso_unary,                     @"unary_kernel"},
                {&pso_unary_vec4,                @"unary_vec4_kernel"},
                {&pso_binary_flat,               @"binary_flat_kernel"},
                {&pso_binary_flat_vec4,          @"binary_flat_vec4_kernel"},
                {&pso_binary_right_scalar_vec4,  @"binary_right_scalar_vec4_kernel"},
                {&pso_binary_bcast2d_vec4,       @"binary_bcast2d_vec4_kernel"},
                {&pso_binary_strided,            @"binary_strided_kernel"},
                {&pso_gather_strided,            @"gather_strided_kernel"},
                {&pso_fill_vec4,                 @"fill_vec4_kernel"},
                {&pso_transpose_2d,              @"transpose_2d_kernel"},
                {&pso_permute_0213_vec4,         @"permute_0213_vec4_kernel"},
                {&pso_copy,                      @"copy_kernel"},
                {&pso_copy_vec4,                 @"copy_vec4_kernel"},
                {&pso_copy_bytes,                @"copy_bytes_kernel"},
                {&pso_zero_bytes,                @"zero_bytes_kernel"},
                {&pso_window,                    @"window_kernel"},
                {&pso_window_typed,              @"window_typed_kernel"},
                {&pso_window_unfold_vec4,        @"window_unfold_vec4_kernel"},
                {&pso_window_fold_vec4,          @"window_fold_vec4_kernel"},
                {&pso_slice,                     @"slice_kernel"},
                {&pso_concat,                    @"concat_kernel"},
                {&pso_pad,                       @"pad_kernel"},
                {&pso_select,                    @"select_kernel"},
                {&pso_select_vec4,               @"select_vec4_kernel"},
                {&pso_rand_uniform,              @"rand_uniform_kernel"},
                {&pso_reduce_warp_vec4,          @"reduce_warp_vec4_kernel"},
                {&pso_reduce_sum_mean,           @"reduce_sum_mean_kernel"},
                {&pso_reduce_part,               @"reduce_part_kernel"},
                {&pso_reduce_finish,             @"reduce_finish_kernel"},
                {&pso_reduce_strided_vec4,       @"reduce_strided_vec4_kernel"},
                {&pso_reduce_strided_2d,         @"reduce_strided_2d_kernel"},
                {&pso_reduce_small_rows,         @"reduce_small_rows_kernel"},
                {&pso_log_softmax_warp,          @"log_softmax_warp_kernel"},
                {&pso_log_softmax_block,         @"log_softmax_block_kernel"},
                {&pso_log_softmax,               @"log_softmax_kernel"},
                {&pso_reduce_ext,                @"reduce_ext_kernel"},
                {&pso_reduce_ext_strided_2d,     @"reduce_ext_strided_2d_kernel"},
                {&pso_gather_axis,               @"gather_axis_kernel"},
                {&pso_scatter_add,               @"scatter_add_kernel"},
                {&pso_index_select,              @"index_select_kernel"},
                {&pso_index_add,                 @"index_add_kernel"},
                {&pso_topk_indices,              @"topk_indices_kernel"},
                {&pso_topk_indices_typed,        @"topk_indices_typed_kernel"},
                {&pso_cast_scalar,               @"cast_scalar_kernel"},
                {&pso_cast_vec4,                 @"cast_vec4_kernel"},
                {&pso_dequant_block,             @"dequant_block_kernel"},
                {&pso_prepare_gemm_f32,          @"prepare_gemm_f32_kernel"},
                {&pso_qmatmul_block,             @"qmatmul_block_kernel"},
                {&pso_qmatmul_block_gemv_m1,     @"qmatmul_block_gemv_m1_kernel"},
                {&pso_qmatmul_w4a16_int4,        @"qmatmul_w4a16_int4_kernel"},
                {&pso_qmatmul_w8a8,              @"qmatmul_w8a8_kernel"},
                {&pso_qmatmul_w8a8_tiled,        @"qmatmul_w8a8_tiled_kernel"},
                {&pso_implicit_conv2d,           @"implicit_gemm_conv2d_kernel"},
                {&pso_conv3d,                    @"conv3d_kernel"},
                {&pso_grouped_gemm,              @"grouped_gemm_kernel"},
                {&pso_paged_attn,                @"paged_attn_kernel"},
                {&pso_paged_attn_gqa,            @"paged_attn_gqa_kernel"},
                {&pso_flash_fwd_d32,             @"flash_attn_fwd_d32_kernel"},
                {&pso_flash_fwd_d64,             @"flash_attn_fwd_d64_kernel"},
                {&pso_flash_fwd_d128,            @"flash_attn_fwd_d128_kernel"},
                {&pso_flash_fwd_d256,            @"flash_attn_fwd_d256_kernel"},
                {&pso_flash_bwd_dq_d32,          @"flash_attn_bwd_dq_d32_kernel"},
                {&pso_flash_bwd_dq_d64,          @"flash_attn_bwd_dq_d64_kernel"},
                {&pso_flash_bwd_dq_d128,         @"flash_attn_bwd_dq_d128_kernel"},
                {&pso_flash_bwd_dq_d256,         @"flash_attn_bwd_dq_d256_kernel"},
                {&pso_flash_bwd_dkv_d32,         @"flash_attn_bwd_dkv_d32_kernel"},
                {&pso_flash_bwd_dkv_d64,         @"flash_attn_bwd_dkv_d64_kernel"},
                {&pso_flash_bwd_dkv_d128,        @"flash_attn_bwd_dkv_d128_kernel"},
                {&pso_flash_bwd_dkv_d256,        @"flash_attn_bwd_dkv_d256_kernel"},
                {&pso_layernorm_fwd_warp,        @"layernorm_fwd_warp_kernel"},
                {&pso_layernorm_fwd_block,       @"layernorm_fwd_block_kernel"},
                {&pso_layernorm_fwd,             @"layernorm_fwd_kernel"},
                {&pso_rmsnorm_fwd_warp,          @"rmsnorm_fwd_warp_kernel"},
                {&pso_rmsnorm_fwd_block,         @"rmsnorm_fwd_block_kernel"},
                {&pso_rmsnorm_fwd,               @"rmsnorm_fwd_kernel"},
                {&pso_norm_bwd_dgb,              @"norm_bwd_dgb_kernel"},
                {&pso_norm_bwd_dgb_vec4,         @"norm_bwd_dgb_vec4_kernel"},
                {&pso_layernorm_bwd_dx_warp,     @"layernorm_bwd_dx_warp_kernel"},
                {&pso_layernorm_bwd_dx_block,    @"layernorm_bwd_dx_block_kernel"},
                {&pso_layernorm_bwd_dx,          @"layernorm_bwd_dx_kernel"},
                {&pso_rmsnorm_bwd_dx_warp,       @"rmsnorm_bwd_dx_warp_kernel"},
                {&pso_rmsnorm_bwd_dx_block,      @"rmsnorm_bwd_dx_block_kernel"},
                {&pso_rmsnorm_bwd_dx,            @"rmsnorm_bwd_dx_kernel"},
                {&pso_softmax_fused_warp,        @"softmax_fused_warp_kernel"},
                {&pso_softmax_fused_block,       @"softmax_fused_block_kernel"},
                {&pso_softmax_fused,             @"softmax_fused_kernel"},
                {&pso_softmax_bwd_warp,          @"softmax_bwd_warp_kernel"},
                {&pso_softmax_bwd,               @"softmax_bwd_kernel"},
                {&pso_swiglu_vec4,               @"swiglu_vec4_kernel"},
                {&pso_broadcast2d_unary_vec4,    @"broadcast2d_unary_vec4_kernel"},
                {&pso_scale_add_row_vec4,        @"scale_add_row_vec4_kernel"},
                {&pso_scalar_op_fill_vec4,       @"scalar_op_fill_vec4_kernel"},
                {&pso_flat_pair_vec4,            @"flat_pair_vec4_kernel"},
                {&pso_relu_bwd_vec4,             @"relu_bwd_vec4_kernel"},
                {&pso_mse_fwd_bwd,               @"mse_fwd_bwd_kernel"},
                {&pso_mse_fwd_bwd_part,          @"mse_fwd_bwd_part_kernel"},
                {&pso_adam_powers,               @"adam_powers_kernel"},
                {&pso_adam_step,                 @"adam_step_kernel"},
                {&pso_amsgrad_step,              @"amsgrad_step_kernel"},
                {&pso_lion_step,                 @"lion_step_kernel"},
                {&pso_adagrad_step,              @"adagrad_step_kernel"},
                {&pso_rmsprop_step,              @"rmsprop_step_kernel"},
                {&pso_sgd_step,                  @"sgd_step_kernel"},
                {&pso_finite,                    @"finite_kernel"},
                {&pso_finite_typed,              @"finite_typed_kernel"},
                {&pso_pack_validation,           @"pack_validation_kernel"},
                {&pso_flash_varlen,              @"flash_attn_varlen_kernel"},
                {&pso_cross_entropy_rows,        @"cross_entropy_rows_kernel"},
                {&pso_typed_int_unary,           @"typed_int_unary_kernel"},
                {&pso_typed_int_binary,          @"typed_int_binary_kernel"},
                {&pso_typed_int_reduce,          @"typed_int_reduce_kernel"},
                {&pso_typed_int_reduce_long,     @"typed_int_reduce_long_kernel"},
                {&pso_typed_move,                @"typed_move_kernel"},
                {&pso_typed_add,                 @"typed_add_kernel"},
                {&pso_merge_f32_sum,             @"merge_f32_sum_kernel"},
                {&pso_typed_int_matmul,          @"typed_int_matmul_kernel"},
            };
            for (const auto &e : entries) {
                *e.dst = make_pipeline(e.name);
                if (!*e.dst) return HE_DEVICE;
            }

            if (has_simdgroup_matrix) {
                const PsoEntry sg_entries[] = {
                    {&pso_gemm_splitk_reduce,    @"gemm_splitk_reduce_kernel"},
                    {&pso_qmatmul_block_sg,      @"qmatmul_block_sg_kernel"},
                    {&pso_qmatmul_w4a16_int4_sg, @"qmatmul_w4a16_int4_sg_kernel"},
                    {&pso_implicit_conv2d_sg,    @"implicit_gemm_conv2d_sg_kernel"},
                    {&pso_conv3d_sg,             @"conv3d_sg_kernel"},
                    {&pso_grouped_gemm_sg,       @"grouped_gemm_sg_kernel"},
                    {&pso_flash_fwd_sg_d32,      @"flash_attn_fwd_sg_d32_kernel"},
                    {&pso_flash_fwd_sg_d64,      @"flash_attn_fwd_sg_d64_kernel"},
                    {&pso_flash_fwd_sg_d128,     @"flash_attn_fwd_sg_d128_kernel"},
                    {&pso_flash_fwd_sg_f16_d32,  @"flash_attn_fwd_sg_f16_d32_kernel"},
                    {&pso_flash_fwd_sg_f16_d64,  @"flash_attn_fwd_sg_f16_d64_kernel"},
                    {&pso_flash_fwd_sg_f16_d128, @"flash_attn_fwd_sg_f16_d128_kernel"},
                    {&pso_flash_bwd_dq_sg_d32,   @"flash_attn_bwd_dq_sg_d32_kernel"},
                    {&pso_flash_bwd_dq_sg_d64,   @"flash_attn_bwd_dq_sg_d64_kernel"},
                    {&pso_flash_bwd_dq_sg_d128,  @"flash_attn_bwd_dq_sg_d128_kernel"},
                    {&pso_flash_bwd_dq_sg_d256,  @"flash_attn_bwd_dq_sg_d256_kernel"},
                    {&pso_flash_bwd_dkv_sg_d32,  @"flash_attn_bwd_dkv_sg_d32_kernel"},
                    {&pso_flash_bwd_dkv_sg_d64,  @"flash_attn_bwd_dkv_sg_d64_kernel"},
                    {&pso_flash_bwd_dkv_sg_d128, @"flash_attn_bwd_dkv_sg_d128_kernel"},
                    {&pso_flash_bwd_dkv_sg_d256, @"flash_attn_bwd_dkv_sg_d256_kernel"},
                };
                for (const auto &e : sg_entries) {
                    *e.dst = make_pipeline(e.name);
                    if (!*e.dst) return HE_DEVICE;
                }
            }

            if (has_gpu_addr) {
                const PsoEntry ga_entries[] = {
                    {&pso_adam_multi_step,       @"adam_multi_step_kernel"},
                    {&pso_sgd_multi_step,        @"sgd_multi_step_kernel"},
                    {&pso_mlp2_train_small,      @"mlp2_train_small_kernel"},
                };
                for (const auto &e : ga_entries) {
                    *e.dst = make_pipeline(e.name);
                    if (!*e.dst) return HE_DEVICE;
                }
            }

            invalid_buf = [device newBufferWithLength:sizeof(int32_t)
                                              options:MTLResourceStorageModeShared];
            val_buf = [device newBufferWithLength:sizeof(HostValidation)
                                          options:MTLResourceStorageModeShared];
            reduce_scratch_buf =
                [device newBufferWithLength:kMaxReduceRows * kMaxReduceParts * 2 * sizeof(float)
                                    options:MTLResourceStorageModePrivate];
            if (!invalid_buf || !val_buf || !reduce_scratch_buf) return HE_ALLOC;
            return HE_OK;
        }
    }

    ~Metal() {
        sync();
        clear_plans();
        mps_cache.clear();
        gemm_pso_cache.clear();
        elem_pso_cache.clear();
        buffers.clear();
    }

    void clear_plans() {
        plan_cache.clear();
        forward_masks.clear();
        active_fwd_idx = SIZE_MAX;
    }

    int activate() { return device ? HE_OK : HE_DEVICE; }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt || opt->math_mode > HE_MATH_FP8_E5M2 || opt->enable_buffer_pool > 1 ||
            !is_float_dtype(opt->storage_dtype)) {
            return HE_INVALID;
        }
        if (opt->math_mode != math_mode || opt->storage_dtype != storage_dtype) {
            HE_TRY(sync());
            clear_plans();
            math_mode = opt->math_mode;
            storage_dtype = opt->storage_dtype;
        }
        return HE_OK;
    }

    void set_pool_active(bool active) {
        if (pool_active != active || active) {
            (void)sync();
            clear_plans();
        }
        pool_active = active;
    }

    void invalidate_caches() {
        sync();
        clear_plans();
    }

    // --- Unified-memory buffer registry (F32 & typed raw bytes) ---

    int allocate_bytes(void **ptr, size_t bytes) {
        if (!ptr) return HE_INVALID;
        const size_t alloc_bytes = bytes < 16 ? 16 : bytes;
        @autoreleasepool {
            id<MTLBuffer> buf = [device newBufferWithLength:alloc_bytes
                                                    options:MTLResourceStorageModeShared];
            if (!buf) return HE_ALLOC;
            auto *base = static_cast<uint8_t *>(buf.contents);
            if (!base) return HE_ALLOC;
            auto it = std::lower_bound(
                buffers.begin(), buffers.end(), base,
                [](const BufferEntry &e, const uint8_t *p) { return e.base < p; });
            buffers.insert(it, BufferEntry{base, alloc_bytes, buf});
            *ptr = static_cast<void *>(base);
            return HE_OK;
        }
    }

    void release_bytes(void *ptr) {
        if (!ptr) return;
        (void)sync();
        clear_plans();
        const auto *base = static_cast<const uint8_t *>(ptr);
        auto it = std::lower_bound(
            buffers.begin(), buffers.end(), base,
            [](const BufferEntry &e, const uint8_t *p) { return e.base < p; });
        if (it != buffers.end() && it->base == base) {
            buffers.erase(it);
        }
    }

    int allocate(float **ptr, size_t n) {
        if (!ptr) return HE_INVALID;
        if (n > SIZE_MAX / sizeof(float)) return HE_ALLOC;
        void *raw = nullptr;
        HE_TRY(allocate_bytes(&raw, n * sizeof(float)));
        *ptr = static_cast<float *>(raw);
        return HE_OK;
    }

    void release(float *ptr) { release_bytes(static_cast<void *>(ptr)); }

    bool resolve(const void *ptr, id<MTLBuffer> __strong &out_buf, NSUInteger &out_off) const {
        if (!ptr) return false;
        if (!buffers.empty()) {
            const auto *p = static_cast<const uint8_t *>(ptr);
            auto it = std::upper_bound(
                buffers.begin(), buffers.end(), p,
                [](const uint8_t *addr, const BufferEntry &e) { return addr < e.base; });
            if (it != buffers.begin()) {
                --it;
                const size_t delta = static_cast<size_t>(p - it->base);
                if (delta < it->bytes) {
                    out_buf = it->buf;
                    out_off = static_cast<NSUInteger>(delta);
                    return true;
                }
            }
        }
        return MetalDeviceBufRegistry::instance().resolve(ptr, out_buf, out_off);
    }

    bool resolve_gpu_addr(CompiledMetalPlan &plan, const void *ptr, bool writable,
                          uint64_t &addr_out, NSUInteger *off_out = nullptr) const {
        id<MTLBuffer> buf = nil;
        NSUInteger off = 0;
        if (!resolve(ptr, buf, off)) return false;
        if (off_out) *off_out = off;
        plan.track_indirect_buf(buf, writable);
        if (@available(macOS 13.0, *)) {
            addr_out = static_cast<uint64_t>(buf.gpuAddress) + static_cast<uint64_t>(off);
            return true;
        }
        return false;
    }

    int write(float *dst, const float *src, size_t n) {
        HE_TRY(sync());
        if (n > 0) std::memcpy(dst, src, n * sizeof(float));
        return HE_OK;
    }

    int read(const float *src, float *dst, size_t n) {
        HE_TRY(sync());
        if (n > 0) std::memcpy(dst, src, n * sizeof(float));
        return HE_OK;
    }

    int write_bytes(void *dst, const uint8_t *src, size_t bytes) {
        HE_TRY(sync());
        if (bytes > 0) std::memcpy(dst, src, bytes);
        return HE_OK;
    }

    int read_bytes(const void *src, uint8_t *dst, size_t bytes) {
        HE_TRY(sync());
        if (bytes > 0) std::memcpy(dst, src, bytes);
        return HE_OK;
    }

    int register_custom_op(const char *name, HemeCustomOpFn fn, void *user_data,
                           uint64_t *op_id_out) {
        for (size_t i = 0; i < custom_ops.size(); ++i) {
            if (custom_ops[i].name == name) {
                HE_TRY(sync());
                custom_ops[i].fn = fn;
                custom_ops[i].user_data = user_data;
                clear_plans();
                *op_id_out = static_cast<uint64_t>(i + 1);
                return HE_OK;
            }
        }
        custom_ops.push_back(CustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    // --- Command buffer / encoder lifecycle ---

    int ensure_cmd(bool unretained = false) {
        if (!active_cmd) {
            active_cmd = unretained ? [queue commandBufferWithUnretainedReferences]
                                    : [queue commandBuffer];
            if (!active_cmd) return HE_DEVICE;
            cmd_committed = false;
        }
        return HE_OK;
    }

    int ensure_enc(bool unretained = false) {
        HE_TRY(ensure_cmd(unretained));
        if (!active_enc) {
            active_enc = [active_cmd computeCommandEncoder];
            if (!active_enc) return HE_DEVICE;
        }
        return HE_OK;
    }

    void end_enc() {
        if (active_enc) {
            [active_enc endEncoding];
            active_enc = nil;
        }
    }

    void commit_cmd() {
        end_enc();
        if (active_cmd && !cmd_committed) {
            [active_cmd commit];
            cmd_committed = true;
        }
    }

    int sync() {
        if (!active_enc && !active_cmd) return HE_OK;
        end_enc();
        if (active_cmd) {
            if (!cmd_committed || active_cmd.status == MTLCommandBufferStatusNotEnqueued) {
                active_cmd = nil;
                cmd_committed = false;
                return HE_OK;
            }
            [active_cmd waitUntilCompleted];
            const MTLCommandBufferStatus st = active_cmd.status;
            active_cmd = nil;
            cmd_committed = false;
            if (st == MTLCommandBufferStatusError) return HE_DEVICE;
        }
        return HE_OK;
    }

    // --- Scratch management (pre-allocated before plan compilation) ---

    int ensure_private_buf(id<MTLBuffer> __strong &buf, size_t bytes, bool &reallocated) {
        if (bytes == 0) return HE_OK;
        const size_t needed = bytes < 16 ? 16 : bytes;
        if (buf && buf.length >= needed) return HE_OK;
        if (buf) HE_TRY(sync());
        buf = [device newBufferWithLength:needed options:MTLResourceStorageModePrivate];
        if (!buf) return HE_ALLOC;
        reallocated = true;
        return HE_OK;
    }

    int ensure_scratch_for(const Slot *slots, uint64_t count) {
        size_t max_gemm_a = 0, max_gemm_b = 0, max_gemm_out = 0;
        size_t max_f32_a = 0, max_f32_b = 0, max_f32_c = 0, max_f32_out = 0;
        for (uint64_t j = 0; j < count; ++j) {
            const auto &s = slots[j].spec;
            if (s.op == HE_MATMUL) {
                const uint32_t adt = slots[s.a].dtype;
                const uint32_t bdt = slots[s.b].dtype;
                const uint32_t odt = slots[j].dtype;
                const uint64_t mn = s.rows * s.cols;
                const uint64_t batches = (mn > 0) ? (s.count / mn) : 1ULL;
                const uint64_t eff_k = (batches > 1) ? (batches * s.inner) : s.inner;
                if (has_simdgroup_matrix && s.rows <= 32 && s.cols <= 32 && eff_k >= 2048) {
                    const size_t sk_bytes = 16ULL * static_cast<size_t>(mn) * sizeof(float);
                    if (sk_bytes > max_gemm_out) max_gemm_out = sk_bytes;
                }
                const bool need_ab_scratch =
                    (adt != HE_DTYPE_F32 || bdt != HE_DTYPE_F32 || math_mode >= HE_MATH_FP16);
                if (need_ab_scratch) {
                    const size_t ab = static_cast<size_t>(slots[s.a].spec.count) * sizeof(float);
                    const size_t bb = static_cast<size_t>(slots[s.b].spec.count) * sizeof(float);
                    if (ab > max_gemm_a) max_gemm_a = ab;
                    if (bb > max_gemm_b) max_gemm_b = bb;
                }
                if (odt != HE_DTYPE_F32) {
                    const size_t ob = static_cast<size_t>(s.count) * sizeof(float);
                    if (ob > max_gemm_out) max_gemm_out = ob;
                }
            } else if (s.op != HE_LEAF && s.op < HE_CAST && s.op != HE_COPY) {
                const bool ha = has_a_operand(s);
                const bool hb = has_b_operand(s);
                const bool hc = has_c_operand(s);
                const bool any_non_f32 =
                    (slots[j].dtype != HE_DTYPE_F32) ||
                    (ha && slots[s.a].dtype != HE_DTYPE_F32) ||
                    (hb && slots[s.b].dtype != HE_DTYPE_F32) ||
                    (hc && slots[s.c].dtype != HE_DTYPE_F32);
                if (any_non_f32) {
                    // Mixed F64 ops stage as F64, F32 operands included; BOOL sums need 64 bits.
                    const auto is_f64 = [&](uint64_t sid) { return slots[sid].dtype == HE_DTYPE_F64; };
                    const bool f64 = is_f64(j) || (ha && is_f64(s.a)) || (hb && is_f64(s.b)) || (hc && is_f64(s.c));
                    const size_t width = f64 ? 8 : 4;
                    if (ha && (f64 || slots[s.a].dtype != HE_DTYPE_F32)) {
                        const size_t b = static_cast<size_t>(slots[s.a].spec.count) * width;
                        if (b > max_f32_a) max_f32_a = b;
                    }
                    if (hb && (f64 || slots[s.b].dtype != HE_DTYPE_F32)) {
                        const size_t b = static_cast<size_t>(slots[s.b].spec.count) * width;
                        if (b > max_f32_b) max_f32_b = b;
                    }
                    if (hc && (f64 || slots[s.c].dtype != HE_DTYPE_F32)) {
                        const size_t b = static_cast<size_t>(slots[s.c].spec.count) * width;
                        if (b > max_f32_c) max_f32_c = b;
                    }
                    if (f64 || slots[j].dtype != HE_DTYPE_F32) {
                        const size_t b = static_cast<size_t>(s.count) * (slots[j].dtype == HE_DTYPE_BOOL ? 8 : width);
                        if (b > max_f32_out) max_f32_out = b;
                    }
                }
            }
        }

        bool reallocated = false;
        HE_TRY(ensure_private_buf(gemm_scratch_a, max_gemm_a, reallocated));
        HE_TRY(ensure_private_buf(gemm_scratch_b, max_gemm_b, reallocated));
        HE_TRY(ensure_private_buf(gemm_scratch_out, max_gemm_out, reallocated));
        HE_TRY(ensure_private_buf(f32_tmp_a, max_f32_a, reallocated));
        HE_TRY(ensure_private_buf(f32_tmp_b, max_f32_b, reallocated));
        HE_TRY(ensure_private_buf(f32_tmp_c, max_f32_c, reallocated));
        HE_TRY(ensure_private_buf(f32_tmp_out, max_f32_out, reallocated));
        if (reallocated) clear_plans();
        return HE_OK;
    }

    MPSMatrixMultiplication *get_mps_gemm(uint64_t m, uint64_t n, uint64_t k,
                                          bool trans_a, bool trans_b) {
        const MpsGemmKey key{m, n, k, trans_a, trans_b};
        auto it = mps_cache.find(key);
        if (it != mps_cache.end()) return it->second;
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:device
             transposeLeft:(trans_a ? YES : NO)
            transposeRight:(trans_b ? YES : NO)
                resultRows:static_cast<NSUInteger>(m)
             resultColumns:static_cast<NSUInteger>(n)
           interiorColumns:static_cast<NSUInteger>(k)
                     alpha:1.0
                      beta:0.0];
        if (mm) mps_cache.emplace(key, mm);
        return mm;
    }

    // --- CompiledMetalPlan emission helpers ---

    static void add_compute_grid(CompiledMetalPlan &plan, id<MTLComputePipelineState> pso,
                                 const BufBinding *bufs, uint32_t num_bufs,
                                 const void *param_ptr, size_t param_len, uint32_t param_idx,
                                 MTLSize grid, MTLSize tg,
                                 const void *param2_ptr = nullptr, uint32_t param2_len = 0,
                                 uint32_t param2_idx = 0, bool uses_gpu_addr = false) {
        if (grid.width == 0 || grid.height == 0 || grid.depth == 0) return;
        CompiledStep step;
        step.kind = StepKind::Compute;
        step.uses_gpu_addr = uses_gpu_addr;
        step.pso = pso;
        step.buf_start = static_cast<uint32_t>(plan.buf_arena.size());
        step.num_bufs = num_bufs;
        for (uint32_t k = 0; k < num_bufs; ++k) {
            plan.retain_buf(bufs[k].buf);
            plan.buf_arena.push_back(bufs[k].buf);
            plan.off_arena.push_back(bufs[k].offset);
        }
        if (param_ptr && param_len > 0) {
            step.param_off = plan.alloc_param(param_ptr, param_len);
            step.param_len = static_cast<uint32_t>(param_len);
            step.param_index = param_idx;
        }
        if (param2_ptr && param2_len > 0) {
            std::memcpy(step.param2_bytes, param2_ptr, param2_len);
            step.param2_len = param2_len;
            step.param2_index = param2_idx;
        }
        step.grid_size = grid;
        step.tg_size = tg;
        plan.steps.push_back(std::move(step));
    }

    static void add_compute_1d(CompiledMetalPlan &plan, id<MTLComputePipelineState> pso,
                               const BufBinding *bufs, uint32_t num_bufs,
                               const void *param_ptr, size_t param_len, uint32_t param_idx,
                               uint64_t work_items,
                               const void *param2_ptr = nullptr, uint32_t param2_len = 0,
                               uint32_t param2_idx = 0, bool uses_gpu_addr = false) {
        if (work_items == 0) return;
        const uint64_t tg_w =
            (work_items < kMetalTgSize)
                ? std::min<uint64_t>(kMetalTgSize, std::max<uint64_t>(32ULL, (work_items + 31ULL) & ~31ULL))
                : kMetalTgSize;
        const NSUInteger groups =
            static_cast<NSUInteger>((work_items + tg_w - 1ULL) / tg_w);
        add_compute_grid(plan, pso, bufs, num_bufs, param_ptr, param_len, param_idx,
                         MTLSizeMake(groups, 1, 1), MTLSizeMake(static_cast<NSUInteger>(tg_w), 1, 1),
                         param2_ptr, param2_len, param2_idx, uses_gpu_addr);
    }

    void emit_cast_buf(CompiledMetalPlan &plan, uint32_t src_dtype, uint32_t dst_dtype,
                       uint64_t count, id<MTLBuffer> buf_src, NSUInteger off_src,
                       id<MTLBuffer> buf_dst, NSUInteger off_dst) {
        CastParams cp{count, src_dtype, dst_dtype};
        BufBinding bs[2] = {{buf_src, off_src, 0}, {buf_dst, off_dst, 1}};
        if (is_quant_dtype(src_dtype)) {
            add_compute_1d(plan, pso_dequant_block, bs, 2, &cp, sizeof(cp), 2, count);
            return;
        }
        if (is_native_vec_float(src_dtype) && is_native_vec_float(dst_dtype) &&
            is_aligned16(off_src) && is_aligned16(off_dst)) {
            add_compute_1d(plan, pso_cast_vec4, bs, 2, &cp, sizeof(cp), 2, (count + 3ULL) >> 2);
            return;
        }
        add_compute_1d(plan, pso_cast_scalar, bs, 2, &cp, sizeof(cp), 2, count);
    }

    void emit_zero_bytes(CompiledMetalPlan &plan, id<MTLBuffer> buf, NSUInteger off,
                         uint64_t byte_len) {
        if (byte_len == 0) return;
        CountParams cp{byte_len, is_aligned16(off) ? 1ULL : 0ULL};
        BufBinding bs[1] = {{buf, off, 0}};
        add_compute_1d(plan, pso_zero_bytes, bs, 1, &cp, sizeof(cp), 1, (byte_len + 15ULL) >> 4);
    }

    uint32_t current_round_mode() const {
        if (math_mode == HE_MATH_FP16) return 1u;
        if (math_mode == HE_MATH_BF16) return 2u;
        if (math_mode == HE_MATH_FP8_E4M3) return 3u;
        if (math_mode == HE_MATH_FP8_E5M2) return 4u;
        return 0u;
    }

    // --- Hybrid Apple Silicon simdgroup_matrix + GEMV + Split-K + MPS GEMM ---

    int emit_matmul_mps(CompiledMetalPlan &plan, uint64_t m, uint64_t n, uint64_t k,
                        uint64_t batches, BatchLayout layout, const HemeSpec &s,
                        id<MTLBuffer> buf_a, NSUInteger off_a, uint32_t a_dt, uint64_t a_count,
                        id<MTLBuffer> buf_b, NSUInteger off_b, uint32_t b_dt, uint64_t b_count,
                        id<MTLBuffer> buf_out, NSUInteger off_out, uint32_t out_dt, uint64_t out_count,
                        bool trans_a, bool trans_b) {
        const uint64_t lhs_elems = m * k;
        const uint64_t rhs_elems = k * n;
        const uint64_t dst_elems = m * n;
        const uint64_t a_cols = trans_a ? m : k;
        const uint64_t b_cols = trans_b ? k : n;

        const NSUInteger f16_row_a = [MPSMatrixDescriptor
            rowBytesForColumns:static_cast<NSUInteger>(a_cols) dataType:MPSDataTypeFloat16];
        const NSUInteger f16_row_b = [MPSMatrixDescriptor
            rowBytesForColumns:static_cast<NSUInteger>(b_cols) dataType:MPSDataTypeFloat16];
        const NSUInteger f16_row_c = [MPSMatrixDescriptor
            rowBytesForColumns:static_cast<NSUInteger>(n) dataType:MPSDataTypeFloat16];

        const bool packed_f16_ab_ok =
            (static_cast<NSUInteger>(a_cols * 2) == f16_row_a) &&
            (static_cast<NSUInteger>(b_cols * 2) == f16_row_b) &&
            ((a_cols & 1ULL) == 0) && ((b_cols & 1ULL) == 0) &&
            (batches == 1 ||
             (((lhs_elems * 2) & 3ULL) == 0 && ((rhs_elems * 2) & 3ULL) == 0));

        const bool packed_f16_out_ok =
            (static_cast<NSUInteger>(n * 2) == f16_row_c) &&
            ((n & 1ULL) == 0) && ((off_out & 3u) == 0u) &&
            (batches == 1 || ((dst_elems * 2) & 3ULL) == 0);

        const uint32_t round_mode = current_round_mode();
        id<MTLBuffer> src_a = buf_a, src_b = buf_b;
        NSUInteger src_off_a = off_a, src_off_b = off_b;
        MPSDataType dt_in = MPSDataTypeFloat32;
        size_t elem_in = sizeof(float);

        const bool native_f16_direct =
            (a_dt == HE_DTYPE_F16 && b_dt == HE_DTYPE_F16 && round_mode <= 1u &&
             packed_f16_ab_ok && (off_a & 3u) == 0u && (off_b & 3u) == 0u);
        const bool cast_f32_to_f16_mps =
            (!native_f16_direct && a_dt == HE_DTYPE_F32 && b_dt == HE_DTYPE_F32 &&
             math_mode == HE_MATH_FP16 && packed_f16_ab_ok);

        bool native_bf16_mps = false;
#if defined(__MAC_14_0)
        if (@available(macOS 14.0, *)) {
            if (!native_f16_direct && a_dt == HE_DTYPE_BF16 && b_dt == HE_DTYPE_BF16 &&
                (round_mode == 0u || round_mode == 2u) &&
                packed_f16_ab_ok && (off_a & 3u) == 0u && (off_b & 3u) == 0u) {
                native_bf16_mps = true;
                dt_in = MPSDataTypeBFloat16;
                elem_in = 2;
            }
        }
#endif

        if (native_f16_direct) {
            dt_in = MPSDataTypeFloat16;
            elem_in = 2;
        } else if (native_bf16_mps) {
            // dt_in = MPSDataTypeBFloat16, elem_in = 2 (native macOS 14+ MPS BF16 GEMM!)
        } else if (cast_f32_to_f16_mps) {
            emit_cast_buf(plan, HE_DTYPE_F32, HE_DTYPE_F16, a_count, buf_a, off_a, gemm_scratch_a, 0);
            emit_cast_buf(plan, HE_DTYPE_F32, HE_DTYPE_F16, b_count, buf_b, off_b, gemm_scratch_b, 0);
            src_a = gemm_scratch_a; src_b = gemm_scratch_b;
            src_off_a = 0; src_off_b = 0;
            dt_in = MPSDataTypeFloat16;
            elem_in = 2;
        } else {
            auto eff_round_for = [&](uint32_t dt) -> uint32_t {
                if (round_mode == 1u && dt == HE_DTYPE_F16) return 0u;
                if (round_mode == 2u && dt == HE_DTYPE_BF16) return 0u;
                if (round_mode == 3u && dt == HE_DTYPE_F8_E4M3) return 0u;
                if (round_mode == 4u && dt == HE_DTYPE_F8_E5M2) return 0u;
                return round_mode;
            };
            const uint32_t ra = eff_round_for(a_dt);
            const uint32_t rb = eff_round_for(b_dt);
            if (a_dt != HE_DTYPE_F32 || ra != 0u) {
                GemmPrepParams pa{a_count, a_dt, ra};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {gemm_scratch_a, 0, 1}};
                add_compute_1d(plan, pso_prepare_gemm_f32, bs, 2, &pa, sizeof(pa), 2, (a_count + 3ULL) >> 2);
                src_a = gemm_scratch_a; src_off_a = 0;
            }
            if (b_dt != HE_DTYPE_F32 || rb != 0u) {
                GemmPrepParams pb{b_count, b_dt, rb};
                BufBinding bs[2] = {{buf_b, off_b, 0}, {gemm_scratch_b, 0, 1}};
                add_compute_1d(plan, pso_prepare_gemm_f32, bs, 2, &pb, sizeof(pb), 2, (b_count + 3ULL) >> 2);
                src_b = gemm_scratch_b; src_off_b = 0;
            }
        }

        id<MTLBuffer> mps_out = buf_out;
        NSUInteger mps_off_out = off_out;
        MPSDataType dt_out = MPSDataTypeFloat32;
        size_t elem_out = sizeof(float);
        bool post_cast_out = false;
        if (out_dt == HE_DTYPE_F32) {
            dt_out = MPSDataTypeFloat32; elem_out = sizeof(float);
        } else if (out_dt == HE_DTYPE_F16 && dt_in == MPSDataTypeFloat16 && packed_f16_out_ok) {
            dt_out = MPSDataTypeFloat16; elem_out = 2;
#if defined(__MAC_14_0)
        } else if (out_dt == HE_DTYPE_BF16 && native_bf16_mps && packed_f16_out_ok) {
            if (@available(macOS 14.0, *)) {
                dt_out = MPSDataTypeBFloat16; elem_out = 2;
            } else {
                mps_out = gemm_scratch_out; mps_off_out = 0;
                dt_out = MPSDataTypeFloat32; elem_out = sizeof(float);
                post_cast_out = true;
            }
#endif
        } else {
            mps_out = gemm_scratch_out; mps_off_out = 0;
            dt_out = MPSDataTypeFloat32; elem_out = sizeof(float);
            post_cast_out = true;
        }

        auto emit_mps = [&](uint64_t rows_m, NSUInteger oa, NSUInteger ob, NSUInteger oc,
                            uint64_t num_batches) -> int {
            MPSMatrixMultiplication *mm = get_mps_gemm(rows_m, n, k, trans_a, trans_b);
            if (!mm) return HE_BLAS;
            const uint64_t ar = trans_a ? k : rows_m;
            const uint64_t ac = trans_a ? rows_m : k;
            const uint64_t br = trans_b ? n : k;
            const uint64_t bc = trans_b ? k : n;
            auto make_desc = [&](uint64_t r, uint64_t c, uint64_t mat_elems, size_t esz,
                                 MPSDataType dt) -> MPSMatrixDescriptor * {
                if (num_batches == 1) {
                    return [MPSMatrixDescriptor
                        matrixDescriptorWithRows:static_cast<NSUInteger>(r)
                                         columns:static_cast<NSUInteger>(c)
                                        rowBytes:static_cast<NSUInteger>(c * esz)
                                        dataType:dt];
                }
                return [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(r)
                                     columns:static_cast<NSUInteger>(c)
                                    matrices:static_cast<NSUInteger>(num_batches)
                                    rowBytes:static_cast<NSUInteger>(c * esz)
                                 matrixBytes:static_cast<NSUInteger>(mat_elems * esz)
                                    dataType:dt];
            };
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:src_a offset:oa
                                                   descriptor:make_desc(ar, ac, lhs_elems, elem_in, dt_in)];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:src_b offset:ob
                                                   descriptor:make_desc(br, bc, rhs_elems, elem_in, dt_in)];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:mps_out offset:oc
                                                   descriptor:make_desc(rows_m, n, dst_elems, elem_out, dt_out)];
            if (!mA || !mB || !mC) return HE_BLAS;
            plan.has_mps = true;
            CompiledStep step;
            step.kind = StepKind::MpsMatmul;
            step.mm = mm;
            step.mA = mA;
            step.mB = mB;
            step.mC = mC;
            step.mps_batches = static_cast<NSUInteger>(num_batches);
            plan.steps.push_back(std::move(step));
            return HE_OK;
        };

        if (batches == 1) {
            HE_TRY(emit_mps(m, src_off_a, src_off_b, mps_off_out, 1));
        } else if (!trans_a && layout == BatchLayout::SharedRight && batches <= UINT64_MAX / m) {
            HE_TRY(emit_mps(batches * m, src_off_a, src_off_b, mps_off_out, 1));
        } else if (layout == BatchLayout::Paired) {
            HE_TRY(emit_mps(m, src_off_a, src_off_b, mps_off_out, batches));
        } else {
            for (uint64_t bi = 0; bi < batches; ++bi) {
                const NSUInteger oa =
                    src_off_a + static_cast<NSUInteger>(offset(s, bi, s.left) * lhs_elems * elem_in);
                const NSUInteger ob =
                    src_off_b + static_cast<NSUInteger>(offset(s, bi, s.right) * rhs_elems * elem_in);
                const NSUInteger oc =
                    mps_off_out + static_cast<NSUInteger>(bi * dst_elems * elem_out);
                HE_TRY(emit_mps(m, oa, ob, oc, 1));
            }
        }
        if (post_cast_out) {
            emit_cast_buf(plan, HE_DTYPE_F32, out_dt, out_count, mps_out, 0, buf_out, off_out);
        }
        return HE_OK;
    }

    // Unified GEMM emitter supporting fused epilogues, custom simdgroup_matrix, Split-K, GEMV, and MPS.
    int emit_matmul_ex(CompiledMetalPlan &plan, uint64_t m, uint64_t n, uint64_t k,
                       uint64_t batches, BatchLayout layout, const HemeSpec &s,
                       const Slot &slot_a, const Slot &slot_b, const Slot &slot_out,
                       const Slot *slot_bias, uint32_t epi,
                       bool trans_a, bool trans_b) {
        id<MTLBuffer> buf_a = nil, buf_b = nil, buf_out = nil, buf_bias = nil;
        NSUInteger off_a = 0, off_b = 0, off_out = 0, off_bias = 0;
        if (!resolve(slot_a.raw(), buf_a, off_a) ||
            !resolve(slot_b.raw(), buf_b, off_b) ||
            !resolve(slot_out.raw(), buf_out, off_out)) {
            return HE_INVALID;
        }
        if (slot_bias) {
            if (!resolve(slot_bias->raw(), buf_bias, off_bias)) return HE_INVALID;
        } else {
            buf_bias = buf_out;
            off_bias = off_out;
        }

        const uint32_t a_dt = slot_a.dtype;
        const uint32_t b_dt = slot_b.dtype;
        const uint32_t out_dt = slot_out.dtype;
        const uint32_t round_mode = current_round_mode();

        // Exact native integer matmul (zero F32 truncation for I64/U64/I32/U32/I16/U16/I8/U8!).
        if (epi == kEpiNone && is_metal_int_dtype(a_dt) && is_metal_int_dtype(b_dt) &&
            is_metal_int_dtype(out_dt)) {
            TypedIntParams tp{};
            tp.spec = s;
            tp.a_dtype = a_dt;
            tp.b_dtype = b_dt;
            tp.c_dtype = HE_DTYPE_F32;
            tp.out_dtype = out_dt;
            tp.flags = (trans_a ? 1u : 0u) | (trans_b ? 2u : 0u);
            BufBinding b_int[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_typed_int_matmul, b_int, 3, &tp, sizeof(tp), 3, s.count);
            return HE_OK;
        }

        // Flatten SharedRight (e.g. [B, T, K] @ [K, N]) into single [B*T, K] @ [K, N].
        uint64_t eff_m = m;
        uint64_t eff_b = batches;
        uint64_t stride_a = m * k;
        uint64_t stride_b = k * n;
        uint64_t stride_c = m * n;
        bool regular_batch = (batches == 1);
        if (batches > 1) {
            if (!trans_a && layout == BatchLayout::SharedRight && batches <= UINT32_MAX / m) {
                eff_m = batches * m;
                eff_b = 1;
                stride_a = 0;
                stride_b = 0;
                stride_c = 0;
                regular_batch = true;
            } else if (layout == BatchLayout::Paired) {
                regular_batch = true;
            }
        }

        const bool dims_u32 = (eff_m <= UINT32_MAX && n <= UINT32_MAX && k <= UINT32_MAX &&
                               eff_b <= UINT32_MAX);
        // Apple Silicon hybrid GEMM routing (verified on Apple M4):
        //   - Skinny GEMV (M <= 8, !trans_a, K >= 16): custom coalesced gemv_sg_kernel (crushes MPS & stays in encoder!)
        //   - Tall-skinny Split-K (M <= 32, N <= 32, K >= 2048): custom Split-K (16x more TGs than MPS!)
        //   - Pure GEMM (epi == kEpiNone) for all other shapes: cached MPSMatrixMultiplication (2.1-3.5 TFLOP/s on M4!)
        if (has_simdgroup_matrix && regular_batch && dims_u32) {
            const uint32_t align_flags =
                (is_aligned16(off_a) ? 4u : 0u) |
                (is_aligned16(off_b) ? 8u : 0u) |
                (is_aligned16(off_out) ? 16u : 0u);
            BufBinding bs[4] = {
                {buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_bias, off_bias, 2}, {buf_out, off_out, 3}};

            // Regime 1: Skinny GEMV (M <= 8, !trans_a, K >= 16) -> coalesced zero-break GEMV!
            if (eff_m <= 8 && !trans_a && k >= 16) {
                const GemmPsoKey pk{4, 0, static_cast<uint8_t>(trans_b), static_cast<uint8_t>(epi),
                                    static_cast<uint8_t>(a_dt), static_cast<uint8_t>(b_dt),
                                    static_cast<uint8_t>(out_dt), static_cast<uint8_t>(round_mode)};
                if (id<MTLComputePipelineState> pso = get_gemm_pso(pk)) {
                    GemmParams gp{static_cast<uint32_t>(eff_m), static_cast<uint32_t>(n),
                                  static_cast<uint32_t>(k), static_cast<uint32_t>(eff_b),
                                  stride_a, stride_b, stride_c, align_flags, 1u};
                    const NSUInteger gx = trans_b ? static_cast<NSUInteger>((n + 3ULL) >> 2)
                                                  : static_cast<NSUInteger>((n + 31ULL) >> 5);
                    add_compute_grid(plan, pso, bs, 4, &gp, sizeof(gp), 4,
                                     MTLSizeMake(gx, 1, static_cast<NSUInteger>(eff_b)),
                                     MTLSizeMake(32, 4, 1));
                    return HE_OK;
                }
            }

            // Regime 2: Tall-skinny Split-K (batches == 1, M <= 32, N <= 32, K >= 2048).
            if (eff_b == 1 && eff_m <= 32 && n <= 32 && k >= 2048 && gemm_scratch_out &&
                pso_gemm_splitk_reduce) {
                uint32_t sk = static_cast<uint32_t>(std::min<uint64_t>(16ULL, k / 256ULL));
                if (sk >= 2u &&
                    static_cast<size_t>(sk) * static_cast<size_t>(eff_m * n) * sizeof(float) <=
                        gemm_scratch_out.length) {
                    const GemmPsoKey pk{3, static_cast<uint8_t>(trans_a), static_cast<uint8_t>(trans_b),
                                        0, static_cast<uint8_t>(a_dt), static_cast<uint8_t>(b_dt),
                                        0, static_cast<uint8_t>(round_mode)};
                    if (id<MTLComputePipelineState> pso = get_gemm_pso(pk)) {
                        GemmParams gp{static_cast<uint32_t>(eff_m), static_cast<uint32_t>(n),
                                      static_cast<uint32_t>(k), 1u, 0, 0, 0, align_flags, sk};
                        BufBinding b1[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {gemm_scratch_out, 0, 2}};
                        add_compute_grid(plan, pso, b1, 3, &gp, sizeof(gp), 3,
                                         MTLSizeMake(static_cast<NSUInteger>((n + 31ULL) >> 5),
                                                     static_cast<NSUInteger>((eff_m + 31ULL) >> 5),
                                                     sk),
                                         MTLSizeMake(32, 4, 1));
                        GemmParams gp2 = gp;
                        gp2.flags = (epi & 0xffu) | ((out_dt & 0xffu) << 8);
                        BufBinding b2[3] = {{gemm_scratch_out, 0, 0}, {buf_bias, off_bias, 1}, {buf_out, off_out, 2}};
                        add_compute_1d(plan, pso_gemm_splitk_reduce, b2, 3, &gp2, sizeof(gp2), 3, eff_m * n);
                        return HE_OK;
                    }
                }
            }

            // Regime 2b: Direct FP8 dequant-in-register simdgroup GEMM (zero full-buffer FP32 cast!).
            const bool is_fp8_gemm =
                (a_dt == HE_DTYPE_F8_E4M3 || a_dt == HE_DTYPE_F8_E5M2 ||
                 b_dt == HE_DTYPE_F8_E4M3 || b_dt == HE_DTYPE_F8_E5M2 ||
                 round_mode == 3u || round_mode == 4u);
            if (is_fp8_gemm) {
                const GemmPsoKey pk{6, static_cast<uint8_t>(trans_a), static_cast<uint8_t>(trans_b),
                                    static_cast<uint8_t>(epi), static_cast<uint8_t>(a_dt),
                                    static_cast<uint8_t>(b_dt), static_cast<uint8_t>(out_dt),
                                    static_cast<uint8_t>(round_mode)};
                if (id<MTLComputePipelineState> pso = get_gemm_pso(pk)) {
                    GemmParams gp{static_cast<uint32_t>(eff_m), static_cast<uint32_t>(n),
                                  static_cast<uint32_t>(k), static_cast<uint32_t>(eff_b),
                                  stride_a, stride_b, stride_c, align_flags, 1u};
                    add_compute_grid(plan, pso, bs, 4, &gp, sizeof(gp), 4,
                                     MTLSizeMake(static_cast<NSUInteger>((n + 63ULL) >> 6),
                                                 static_cast<NSUInteger>((eff_m + 63ULL) >> 6),
                                                 static_cast<NSUInteger>(eff_b)),
                                     MTLSizeMake(32, 4, 1));
                    return HE_OK;
                }
            }

            // Regime 2c: Native Metal 3.1+ BF16 simdgroup_matrix<bfloat,8,8> GEMM
            // (used for fused epilogues OR when native MPS BF16 is unavailable!).
            const bool is_bf16_gemm =
                (a_dt == HE_DTYPE_BF16 && b_dt == HE_DTYPE_BF16 && (round_mode == 0u || round_mode == 2u)) ||
                (math_mode == HE_MATH_BF16 && (a_dt == HE_DTYPE_F32 || a_dt == HE_DTYPE_BF16) &&
                 (b_dt == HE_DTYPE_F32 || b_dt == HE_DTYPE_BF16));
            if (is_bf16_gemm && (epi != kEpiNone || !has_bf16_metal31 || a_dt != HE_DTYPE_BF16 || b_dt != HE_DTYPE_BF16)) {
                const GemmPsoKey pk{5, static_cast<uint8_t>(trans_a), static_cast<uint8_t>(trans_b),
                                    static_cast<uint8_t>(epi), static_cast<uint8_t>(a_dt),
                                    static_cast<uint8_t>(b_dt), static_cast<uint8_t>(out_dt),
                                    static_cast<uint8_t>(round_mode)};
                if (id<MTLComputePipelineState> pso = get_gemm_pso(pk)) {
                    GemmParams gp{static_cast<uint32_t>(eff_m), static_cast<uint32_t>(n),
                                  static_cast<uint32_t>(k), static_cast<uint32_t>(eff_b),
                                  stride_a, stride_b, stride_c, align_flags, 1u};
                    add_compute_grid(plan, pso, bs, 4, &gp, sizeof(gp), 4,
                                     MTLSizeMake(static_cast<NSUInteger>((n + 63ULL) >> 6),
                                                 static_cast<NSUInteger>((eff_m + 63ULL) >> 6),
                                                 static_cast<NSUInteger>(eff_b)),
                                     MTLSizeMake(32, 4, 1));
                    return HE_OK;
                }
            }

            // Regime 3: Custom simdgroup_matrix only when caller explicitly needs a fused epilogue.
            if (epi != kEpiNone) {
                const bool f16_fast =
                    ((a_dt == HE_DTYPE_F16 && b_dt == HE_DTYPE_F16 && round_mode <= 1u) ||
                     (math_mode == HE_MATH_FP16 && (a_dt == HE_DTYPE_F32 || a_dt == HE_DTYPE_F16) &&
                      (b_dt == HE_DTYPE_F32 || b_dt == HE_DTYPE_F16))) &&
                    (eff_m >= 32 || n >= 32);
                if (f16_fast) {
                    const GemmPsoKey pk{2, static_cast<uint8_t>(trans_a), static_cast<uint8_t>(trans_b),
                                        static_cast<uint8_t>(epi), static_cast<uint8_t>(a_dt),
                                        static_cast<uint8_t>(b_dt), static_cast<uint8_t>(out_dt), 0};
                    if (id<MTLComputePipelineState> pso = get_gemm_pso(pk)) {
                        GemmParams gp{static_cast<uint32_t>(eff_m), static_cast<uint32_t>(n),
                                      static_cast<uint32_t>(k), static_cast<uint32_t>(eff_b),
                                      stride_a, stride_b, stride_c, align_flags, 1u};
                        add_compute_grid(plan, pso, bs, 4, &gp, sizeof(gp), 4,
                                         MTLSizeMake(static_cast<NSUInteger>((n + 63ULL) >> 6),
                                                     static_cast<NSUInteger>((eff_m + 63ULL) >> 6),
                                                     static_cast<NSUInteger>(eff_b)),
                                         MTLSizeMake(32, 4, 1));
                        return HE_OK;
                    }
                }

                const bool use_32 = (eff_m <= 64 && n <= 64);
                const uint8_t kind = use_32 ? 1 : 0;
                const uint64_t tile = use_32 ? 32ULL : 64ULL;
                const GemmPsoKey pk{kind, static_cast<uint8_t>(trans_a), static_cast<uint8_t>(trans_b),
                                    static_cast<uint8_t>(epi), static_cast<uint8_t>(a_dt),
                                    static_cast<uint8_t>(b_dt), static_cast<uint8_t>(out_dt),
                                    static_cast<uint8_t>(round_mode)};
                if (id<MTLComputePipelineState> pso = get_gemm_pso(pk)) {
                    GemmParams gp{static_cast<uint32_t>(eff_m), static_cast<uint32_t>(n),
                                  static_cast<uint32_t>(k), static_cast<uint32_t>(eff_b),
                                  stride_a, stride_b, stride_c, align_flags, 1u};
                    add_compute_grid(plan, pso, bs, 4, &gp, sizeof(gp), 4,
                                     MTLSizeMake(static_cast<NSUInteger>((n + tile - 1ULL) / tile),
                                                 static_cast<NSUInteger>((eff_m + tile - 1ULL) / tile),
                                                 static_cast<NSUInteger>(eff_b)),
                                     MTLSizeMake(32, 4, 1));
                    return HE_OK;
                }
            }
        }

        // Fallback to MPS (only valid when epi == kEpiNone).
        if (epi != kEpiNone) return HE_BLAS;
        return emit_matmul_mps(plan, m, n, k, batches, layout, s,
                               buf_a, off_a, a_dt, slot_a.spec.count,
                               buf_b, off_b, b_dt, slot_b.spec.count,
                               buf_out, off_out, out_dt, slot_out.spec.count,
                               trans_a, trans_b);
    }

    int emit_matmul_typed(CompiledMetalPlan &plan, const HemeSpec &s,
                          const Slot &slot_a, const Slot &slot_b, const Slot &slot_out,
                          bool trans_a, bool trans_b) {
        const uint64_t m = s.rows, n = s.cols, k = s.inner;
        const uint64_t batches = s.count / (m * n);
        const BatchLayout layout = (batches == 1) ? BatchLayout::Paired : batch_layout(s);
        return emit_matmul_ex(plan, m, n, k, batches, layout, s,
                              slot_a, slot_b, slot_out, nullptr, kEpiNone, trans_a, trans_b);
    }

    // --- Fast F32 & Native Typed Single-Op Dispatch ---

    int emit_reduce_f32(CompiledMetalPlan &plan, const HemeSpec &s,
                        id<MTLBuffer> buf_a, NSUInteger off_a,
                        id<MTLBuffer> buf_out, NSUInteger off_out) {
        const bool is_mean = (s.op == HE_MEAN);
        if (s.inner == 1) {
            if (s.count <= kMaxReduceRows && s.cols >= 8192) {
                uint64_t parts = (s.cols + 2047) / 2048;
                if (parts > kMaxReduceParts) parts = kMaxReduceParts;
                const uint64_t flags = (is_mean ? 1ULL : 0ULL) |
                                       (((s.cols & 3ULL) == 0 && is_aligned16(off_a)) ? 2ULL : 0ULL);
                ReducePartParams rp{s.count, s.cols, parts, flags};
                BufBinding b1[2] = {{buf_a, off_a, 0}, {reduce_scratch_buf, 0, 1}};
                add_compute_grid(plan, pso_reduce_part, b1, 2, &rp, sizeof(rp), 2,
                                 MTLSizeMake(static_cast<NSUInteger>(parts),
                                             static_cast<NSUInteger>(s.count), 1),
                                 MTLSizeMake(kMetalTgSize, 1, 1));
                BufBinding b2[2] = {{reduce_scratch_buf, 0, 0}, {buf_out, off_out, 1}};
                add_compute_grid(plan, pso_reduce_finish, b2, 2, &rp, sizeof(rp), 2,
                                 MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1),
                                 MTLSizeMake(kMetalTgSize, 1, 1));
            } else if (s.cols <= 32 && s.count >= 256) {
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_reduce_small_rows, bs, 2, &s, sizeof(s), 2, s.count);
            } else if ((s.cols & 3ULL) == 0 && s.cols <= 1024 && is_aligned16(off_a)) {
                ReduceStridedParams rp{s.count, s.cols, 1ULL, is_mean ? 1u : 0u, 0u};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_grid(plan, pso_reduce_warp_vec4, bs, 2, &rp, sizeof(rp), 2,
                                 MTLSizeMake(static_cast<NSUInteger>((s.count + 3ULL) >> 2), 1, 1),
                                 MTLSizeMake(32, 4, 1));
            } else {
                HemeSpec sc = s;
                sc.flags = is_aligned16(off_a) ? 1ULL : 0ULL;
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_grid(plan, pso_reduce_sum_mean, bs, 2, &sc, sizeof(sc), 2,
                                 MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1),
                                 MTLSizeMake(kMetalTgSize, 1, 1));
            }
            return HE_OK;
        }
        // Strided reduction (inner > 1, e.g. axis-0 sum / d_bias): 100% coalesced along `inner`!
        const uint64_t outer = s.count / s.inner;
        if ((s.inner & 3ULL) == 0 && s.inner >= 4 && is_aligned16(off_a) && is_aligned16(off_out) &&
            outer <= 65535ULL) {
            const uint64_t quads = s.inner >> 2;
            ReduceStridedParams rp{outer, s.cols, s.inner, is_mean ? 1u : 0u, 0u};
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_grid(plan, pso_reduce_strided_vec4, bs, 2, &rp, sizeof(rp), 2,
                             MTLSizeMake(static_cast<NSUInteger>((quads + 15ULL) >> 4),
                                         static_cast<NSUInteger>(outer), 1),
                             MTLSizeMake(16, 16, 1));
            return HE_OK;
        }
        if (s.inner >= 16 && outer <= 65535ULL) {
            ReduceStridedParams rp{outer, s.cols, s.inner, is_mean ? 1u : 0u, 0u};
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_grid(plan, pso_reduce_strided_2d, bs, 2, &rp, sizeof(rp), 2,
                             MTLSizeMake(static_cast<NSUInteger>((s.inner + 31ULL) >> 5),
                                         static_cast<NSUInteger>(outer), 1),
                             MTLSizeMake(32, 8, 1));
            return HE_OK;
        }
        if (s.cols <= 32 && s.count >= 256) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_reduce_small_rows, bs, 2, &s, sizeof(s), 2, s.count);
        } else {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_grid(plan, pso_reduce_sum_mean, bs, 2, &s, sizeof(s), 2,
                             MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        }
        return HE_OK;
    }

    void emit_topk(CompiledMetalPlan &plan, id<MTLComputePipelineState> pso, const BufBinding *bs,
                   const TypedIntParams &tp) {
        add_compute_grid(plan, pso, bs, 2, &tp, sizeof(tp), 2,
                         MTLSizeMake(static_cast<NSUInteger>(tp.spec.rows * tp.spec.inner), 1, 1),
                         MTLSizeMake(kMetalTgSize, 1, 1));
    }

    int emit_op_f32_buffers(CompiledMetalPlan &plan, const HemeSpec &s,
                            id<MTLBuffer> buf_a, NSUInteger off_a,
                            id<MTLBuffer> buf_b, NSUInteger off_b,
                            id<MTLBuffer> buf_c, NSUInteger off_c,
                            id<MTLBuffer> buf_out, NSUInteger off_out,
                            uint32_t index_dt = HE_DTYPE_F32) {
        if (s.op == HE_COPY) {
            if (is_aligned16(off_a) && is_aligned16(off_out)) {
                ElemOpParams ep{s.count, static_cast<uint32_t>(HE_COPY), HE_DTYPE_F32};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy_vec4, bs, 2, &ep, sizeof(ep), 2, (s.count + 3ULL) >> 2);
            } else {
                CountParams p{s.count, 0};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy, bs, 2, &p, sizeof(p), 2, s.count);
            }
            return HE_OK;
        }
        if (is_unary_op(s.op)) {
            if (is_aligned16(off_a) && is_aligned16(off_out)) {
                ElemOpParams ep{s.count, static_cast<uint32_t>(s.op), HE_DTYPE_F32};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
                    0, static_cast<uint8_t>(s.op), 0, static_cast<uint8_t>(HE_DTYPE_F32), 0, 0});
                add_compute_1d(plan, pso ? pso : pso_unary_vec4, bs, 2, &ep, sizeof(ep), 2, (s.count + 3ULL) >> 2);
            } else {
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_unary, bs, 2, &s, sizeof(s), 2, s.count);
            }
            return HE_OK;
        }
        if (is_binary_op(s.op)) {
            if (s.rank == 0) {
                if (is_aligned16(off_a) && is_aligned16(off_b) && is_aligned16(off_out)) {
                    ElemOpParams ep{s.count, static_cast<uint32_t>(s.op), HE_DTYPE_F32};
                    BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                    id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
                        1, static_cast<uint8_t>(s.op), 0, static_cast<uint8_t>(HE_DTYPE_F32), 0, 0});
                    add_compute_1d(plan, pso ? pso : pso_binary_flat_vec4, bs, 3, &ep, sizeof(ep), 3, (s.count + 3ULL) >> 2);
                } else {
                    BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                    add_compute_1d(plan, pso_binary_flat, bs, 3, &s, sizeof(s), 3, s.count);
                }
                return HE_OK;
            }
            // Fast vectorized right-scalar binary (zero-switch FC specialized!).
            if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0 &&
                is_aligned16(off_a) && is_aligned16(off_out)) {
                Bcast2DParams bp{s.count, 1ULL, static_cast<uint32_t>(s.op), HE_DTYPE_F32, HE_DTYPE_F32, 0u};
                BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
                    2, static_cast<uint8_t>(s.op), 0, static_cast<uint8_t>(HE_DTYPE_F32), 0,
                    static_cast<uint8_t>(HE_DTYPE_F32)});
                add_compute_1d(plan, pso ? pso : pso_binary_right_scalar_vec4, bs, 3, &bp, sizeof(bp), 3,
                               (s.count + 3ULL) >> 2);
                return HE_OK;
            }
            // Fast vectorized 2D row/col broadcast binary (zero-switch FC specialized!).
            if (s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
                (s.dims[1] & 3ULL) == 0 && is_aligned16(off_a) && is_aligned16(off_out)) {
                const bool row_bc = (s.right[0] == 0 && s.right[1] == 1 && is_aligned16(off_b));
                const bool col_bc = (s.right[0] == 1 && s.right[1] == 0);
                if (row_bc || col_bc) {
                    const uint64_t rows = s.dims[0], cols = s.dims[1], quads = cols >> 2;
                    Bcast2DParams bp{rows, cols, static_cast<uint32_t>(s.op), 0u, HE_DTYPE_F32,
                                     col_bc ? 1u : 0u};
                    BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                    id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
                        3, static_cast<uint8_t>(s.op), 0, static_cast<uint8_t>(HE_DTYPE_F32),
                        static_cast<uint8_t>(col_bc ? 1u : 0u), 0});
                    add_compute_grid(plan, pso ? pso : pso_binary_bcast2d_vec4, bs, 3, &bp, sizeof(bp), 3,
                                     MTLSizeMake(static_cast<NSUInteger>((quads + 15ULL) >> 4),
                                                 static_cast<NSUInteger>((rows + 15ULL) >> 4), 1),
                                     MTLSizeMake(16, 16, 1));
                    return HE_OK;
                }
            }
            BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_binary_strided, bs, 3, &s, sizeof(s), 3, s.count);
            return HE_OK;
        }
        if (s.op == HE_GATHER) {
            // Fast bank-conflict-free 32x32 tiled 2D / batched transpose!
            uint64_t tb = 0, tr = 0, tc = 0;
            if (match_transpose_spec(s, tb, tr, tc) && tb <= UINT32_MAX &&
                tr <= UINT32_MAX && tc <= UINT32_MAX) {
                TransposeParams tp{static_cast<uint32_t>(tb), static_cast<uint32_t>(tr),
                                   static_cast<uint32_t>(tc), HE_DTYPE_F32};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_grid(plan, pso_transpose_2d, bs, 2, &tp, sizeof(tp), 2,
                                 MTLSizeMake(static_cast<NSUInteger>((tr + 31ULL) >> 5),
                                             static_cast<NSUInteger>((tc + 31ULL) >> 5),
                                             static_cast<NSUInteger>(tb)),
                                 MTLSizeMake(32, 8, 1));
                return HE_OK;
            }
            // Fast vectorized [0, 2, 1, 3] head permute!
            uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            if (match_permute_0213_spec(s, d0, d1, d2, d3) && (d3 & 3ULL) == 0 &&
                is_aligned16(off_a) && is_aligned16(off_out) &&
                d0 * d1 <= 65535ULL && d2 <= UINT32_MAX && d3 <= UINT32_MAX) {
                Permute0213Params pp{static_cast<uint32_t>(d0), static_cast<uint32_t>(d1),
                                     static_cast<uint32_t>(d2), static_cast<uint32_t>(d3),
                                     HE_DTYPE_F32, 0u};
                BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_a, off_a, 1},
                                    {buf_out, off_out, 2}, {buf_out, off_out, 3}};
                const uint64_t q3 = d3 >> 2;
                add_compute_grid(plan, pso_permute_0213_vec4, bs, 4, &pp, sizeof(pp), 4,
                                 MTLSizeMake(static_cast<NSUInteger>((q3 + 15ULL) >> 4),
                                             static_cast<NSUInteger>((d2 + 15ULL) >> 4),
                                             static_cast<NSUInteger>(d0 * d1)),
                                 MTLSizeMake(16, 16, 1));
                return HE_OK;
            }
            // Fast vectorized scalar broadcast fill!
            if (s.rank == 1 && s.left[0] == 0 && is_aligned16(off_out)) {
                ElemOpParams ep{s.count, 0u, HE_DTYPE_F32};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_fill_vec4, bs, 2, &ep, sizeof(ep), 2, (s.count + 3ULL) >> 2);
                return HE_OK;
            }
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_gather_strided, bs, 2, &s, sizeof(s), 2, s.count);
            return HE_OK;
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            if (s.rank == 4 && (s.dims[3] & 3ULL) == 0 &&
                is_aligned16(off_a) && is_aligned16(off_out) && s.count <= UINT32_MAX) {
                const uint64_t qC = s.dims[3] >> 2;
                const uint64_t x_elems = s.dims[0] * s.dims[1] * s.dims[2] * s.dims[3];
                const uint64_t patches = s.dims[0] * s.rows * s.cols;
                const uint64_t p_elems = patches * s.left[0] * s.left[1] * s.dims[3];
                if (x_elems <= UINT32_MAX && p_elems <= UINT32_MAX) {
                    if (s.op == HE_UNFOLD) {
                        add_compute_1d(plan, pso_window_unfold_vec4, bs, 2, &s, sizeof(s), 2,
                                       patches * qC);
                        return HE_OK;
                    }
                    add_compute_1d(plan, pso_window_fold_vec4, bs, 2, &s, sizeof(s), 2,
                                   s.count >> 2);
                    return HE_OK;
                }
            }
            TypedIntParams tp{};
            tp.spec = s;
            add_compute_1d(plan, pso_window, bs, 2, &tp, sizeof(tp), 2, s.count);
            return HE_OK;
        }
        if (s.op == HE_SLICE) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_slice, bs, 2, &s, sizeof(s), 2, s.count);
            return HE_OK;
        }
        if (s.op == HE_CONCAT) {
            BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_concat, bs, 3, &s, sizeof(s), 3, s.count);
            return HE_OK;
        }
        if (s.op == HE_PAD) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_pad, bs, 2, &s, sizeof(s), 2, s.count);
            return HE_OK;
        }
        if (s.op == HE_SELECT) {
            if (is_aligned16(off_a) && is_aligned16(off_b) && is_aligned16(off_c) && is_aligned16(off_out)) {
                CountParams cp{s.count, 0};
                BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                    {buf_c, off_c, 2}, {buf_out, off_out, 3}};
                add_compute_1d(plan, pso_select_vec4, bs, 4, &cp, sizeof(cp), 4, (s.count + 3ULL) >> 2);
            } else {
                BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                    {buf_c, off_c, 2}, {buf_out, off_out, 3}};
                add_compute_1d(plan, pso_select, bs, 4, &s, sizeof(s), 4, s.count);
            }
            return HE_OK;
        }
        if (s.op == HE_RAND_UNIFORM) {
            CountParams cp{s.count, is_aligned16(off_out) ? 1ULL : 0ULL};
            BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_rand_uniform, bs, 3, &cp, sizeof(cp), 3, (s.count + 3ULL) >> 2);
            return HE_OK;
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            return emit_reduce_f32(plan, s, buf_a, off_a, buf_out, off_out);
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            if (s.inner == 1 && (s.cols & 3ULL) == 0 && is_aligned16(off_a) && is_aligned16(off_out)) {
                NormParams np{rows, s.cols, 0u, 0u};
                if (s.cols <= 256) {
                    add_compute_grid(plan, pso_log_softmax_warp, bs, 2, &np, sizeof(np), 2,
                                     MTLSizeMake(static_cast<NSUInteger>((rows + 3ULL) >> 2), 1, 1),
                                     MTLSizeMake(32, 4, 1));
                    return HE_OK;
                }
                if (s.cols <= 2048) {
                    add_compute_grid(plan, pso_log_softmax_block, bs, 2, &np, sizeof(np), 2,
                                     MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                                     MTLSizeMake(kMetalTgSize, 1, 1));
                    return HE_OK;
                }
            }
            add_compute_grid(plan, pso_log_softmax, bs, 2, &s, sizeof(s), 2,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
            return HE_OK;
        }
        if (s.op >= HE_REDUCE_MAX && s.op <= HE_ARGMIN) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            if ((s.op == HE_REDUCE_MAX || s.op == HE_REDUCE_MIN) && s.inner >= 16) {
                const uint64_t outer = s.count / s.inner;
                if (outer <= 65535ULL) {
                    ReduceStridedParams rp{outer, s.cols, s.inner,
                                           (s.op == HE_REDUCE_MAX) ? 1u : 0u, 0u};
                    add_compute_grid(plan, pso_reduce_ext_strided_2d, bs, 2, &rp, sizeof(rp), 2,
                                     MTLSizeMake(static_cast<NSUInteger>((s.inner + 31ULL) >> 5),
                                                 static_cast<NSUInteger>(outer), 1),
                                     MTLSizeMake(32, 8, 1));
                    return HE_OK;
                }
            }
            HemeSpec typed = s;
            typed.dtype = index_dt;
            if (s.cols <= 32 && s.count >= 256) {
                add_compute_1d(plan, pso_reduce_small_rows, bs, 2, &typed, sizeof(typed), 2, s.count);
            } else {
                add_compute_grid(plan, pso_reduce_ext, bs, 2, &typed, sizeof(typed), 2,
                                 MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1),
                                 MTLSizeMake(kMetalTgSize, 1, 1));
            }
            return HE_OK;
        }
        if (s.op == HE_GATHER_AXIS) {
            BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_gather_axis, bs, 3, &s, sizeof(s), 3, s.count);
            return HE_OK;
        }
        if (s.op == HE_SCATTER_ADD) {
            if (is_aligned16(off_a) && is_aligned16(off_out)) {
                ElemOpParams ep{s.count, static_cast<uint32_t>(HE_COPY), HE_DTYPE_F32};
                BufBinding bc[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy_vec4, bc, 2, &ep, sizeof(ep), 2, (s.count + 3ULL) >> 2);
            } else {
                CountParams cp{s.count, 0};
                BufBinding bc[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy, bc, 2, &cp, sizeof(cp), 2, s.count);
            }
            const uint64_t work = s.rows * s.cols * s.inner;
            CountParams wp{work, 0};
            BufBinding bs[3] = {{buf_b, off_b, 0}, {buf_c, off_c, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_scatter_add, bs, 3, &s, sizeof(s), 3, work, &wp, sizeof(wp), 4);
            return HE_OK;
        }
        if (s.op == HE_INDEX_SELECT) {
            BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_index_select, bs, 3, &s, sizeof(s), 3, s.count);
            return HE_OK;
        }
        if (s.op == HE_INDEX_ADD) {
            if (is_aligned16(off_a) && is_aligned16(off_out)) {
                ElemOpParams ep{s.count, static_cast<uint32_t>(HE_COPY), HE_DTYPE_F32};
                BufBinding bc[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy_vec4, bc, 2, &ep, sizeof(ep), 2, (s.count + 3ULL) >> 2);
            } else {
                CountParams cp{s.count, 0};
                BufBinding bc[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy, bc, 2, &cp, sizeof(cp), 2, s.count);
            }
            const uint64_t work = s.rows * s.cols * s.inner;
            CountParams wp{work, 0};
            BufBinding bs[3] = {{buf_b, off_b, 0}, {buf_c, off_c, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_index_add, bs, 3, &s, sizeof(s), 3, work, &wp, sizeof(wp), 4);
            return HE_OK;
        }
        if (s.op == HE_TOPK_INDICES) {
            TypedIntParams tp{};
            tp.spec = s;
            tp.out_dtype = index_dt;
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            emit_topk(plan, pso_topk_indices, bs, tp);
            return HE_OK;
        }
        return HE_INVALID;
    }

    // --- Full ABI v4 single-slot dispatch (zero-cast native F16/BF16 fast paths!) ---

    int emit_slot(CompiledMetalPlan &plan, const Slot *slots, uint64_t idx,
                  uint64_t a_slot, uint64_t b_slot, uint64_t c_slot,
                  bool trans_a = false, bool trans_b = false) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;

        if (s.op == HE_CUSTOM) {
            if (s.flags == 0 || s.flags > custom_ops.size()) return HE_INVALID;
            const auto &entry = custom_ops[static_cast<size_t>(s.flags - 1)];
            const bool ha = has_a_operand(s);
            const bool hb = has_b_operand(s);
            const bool hc = has_c_operand(s);
            plan.has_custom = true;
            CompiledStep step;
            step.kind = StepKind::CustomOp;
            step.custom_spec = s;
            step.custom_fn = entry.fn;
            step.custom_user = entry.user_data;
            step.custom_a = ha ? slots[a_slot].raw() : nullptr;
            step.custom_b = hb ? slots[b_slot].raw() : nullptr;
            step.custom_c = hc ? slots[c_slot].raw() : nullptr;
            step.custom_out = dst.raw();
            step.custom_a_dtype = ha ? slots[a_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            step.custom_b_dtype = hb ? slots[b_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            step.custom_c_dtype = hc ? slots[c_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            step.custom_out_dtype = dst.dtype;
            step.custom_a_count = ha ? slots[a_slot].spec.count : 0;
            step.custom_b_count = hb ? slots[b_slot].spec.count : 0;
            step.custom_c_count = hc ? slots[c_slot].spec.count : 0;
            plan.steps.push_back(std::move(step));
            return HE_OK;
        }

        if (s.op == HE_MATMUL) {
            return emit_matmul_typed(plan, s, slots[a_slot], slots[b_slot], dst, trans_a, trans_b);
        }

        const bool ha = has_a_operand(s);
        const bool hb = has_b_operand(s);
        const bool hc = has_c_operand(s);
        id<MTLBuffer> buf_a = nil, buf_b = nil, buf_c = nil, buf_out = nil;
        NSUInteger off_a = 0, off_b = 0, off_c = 0, off_out = 0;
        if (!resolve(dst.raw(), buf_out, off_out)) return HE_INVALID;
        if (ha && !resolve(slots[a_slot].raw(), buf_a, off_a)) return HE_INVALID;
        if (hb && !resolve(slots[b_slot].raw(), buf_b, off_b)) return HE_INVALID;
        if (hc && !resolve(slots[c_slot].raw(), buf_c, off_c)) return HE_INVALID;

        if (s.op == HE_CAST) {
            emit_cast_buf(plan, slots[a_slot].dtype, dst.dtype, s.count,
                          buf_a, off_a, buf_out, off_out);
            return HE_OK;
        }

        if (s.op == HE_COPY) {
            if (is_native_vec_float(dst.dtype) && is_aligned16(off_a) && is_aligned16(off_out)) {
                ElemOpParams ep{s.count, static_cast<uint32_t>(HE_COPY), dst.dtype};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy_vec4, bs, 2, &ep, sizeof(ep), 2, (s.count + 3ULL) >> 2);
            } else {
                CountParams cp{dst.byte_size, (is_aligned16(off_a) && is_aligned16(off_out)) ? 1ULL : 0ULL};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy_bytes, bs, 2, &cp, sizeof(cp), 2,
                               (dst.byte_size + 15ULL) >> 4);
            }
            return HE_OK;
        }

        if (s.op == HE_QMATMUL) {
            const uint64_t M = s.rows, N = s.cols, K = s.inner;
            const uint64_t gs = (s.flags == HE_QUANT_W4A16_INT4)
                                    ? (s.left[0] ? s.left[0] : K)
                                    : 32ULL;
            const uint32_t per_ch =
                (s.flags == HE_QUANT_W8A8)
                    ? ((hc && slots[c_slot].spec.count == M + N) ? 1u : 0u)
                    : ((is_aligned16(off_a) ? 1u : 0u) | (((off_b & 1u) == 0u) ? 2u : 0u));
            QMatmulParams qp{M, N, K, gs, static_cast<uint32_t>(s.flags),
                             slots[a_slot].dtype, dst.dtype, per_ch};
            if (s.flags == HE_QUANT_Q4_0 || s.flags == HE_QUANT_Q8_0 ||
                s.flags == HE_QUANT_W4A16_NF4) {
                BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                if (M == 1 && (K & 31ULL) == 0 && K >= 256 &&
                    is_aligned16(off_a) && (off_b & 1u) == 0u &&
                    is_native_vec_float(slots[a_slot].dtype) && pso_qmatmul_block_gemv_m1) {
                    add_compute_grid(plan, pso_qmatmul_block_gemv_m1, bs, 3, &qp, sizeof(qp), 3,
                                     MTLSizeMake(static_cast<NSUInteger>((N + 7ULL) >> 3), 1, 1),
                                     MTLSizeMake(32, 2, 1));
                } else if (has_simdgroup_matrix && M > 4 && pso_qmatmul_block_sg) {
                    add_compute_grid(plan, pso_qmatmul_block_sg, bs, 3, &qp, sizeof(qp), 3,
                                     MTLSizeMake(static_cast<NSUInteger>((N + 31ULL) >> 5),
                                                 static_cast<NSUInteger>((M + 31ULL) >> 5), 1),
                                     MTLSizeMake(32, 4, 1));
                } else {
                    add_compute_grid(plan, pso_qmatmul_block, bs, 3, &qp, sizeof(qp), 3,
                                     MTLSizeMake(cap_grid((N + 3ULL) >> 2),
                                                 cap_grid((M + 3ULL) >> 2), 1),
                                     MTLSizeMake(32, 4, 1));
                }
            } else if (s.flags == HE_QUANT_W4A16_INT4) {
                BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                    {buf_c, off_c, 2}, {buf_out, off_out, 3}};
                if (has_simdgroup_matrix && M > 4 && pso_qmatmul_w4a16_int4_sg) {
                    add_compute_grid(plan, pso_qmatmul_w4a16_int4_sg, bs, 4, &qp, sizeof(qp), 4,
                                     MTLSizeMake(static_cast<NSUInteger>((N + 31ULL) >> 5),
                                                 static_cast<NSUInteger>((M + 31ULL) >> 5), 1),
                                     MTLSizeMake(32, 4, 1));
                } else {
                    add_compute_grid(plan, pso_qmatmul_w4a16_int4, bs, 4, &qp, sizeof(qp), 4,
                                     MTLSizeMake(cap_grid((N + 3ULL) >> 2),
                                                 cap_grid((M + 3ULL) >> 2), 1),
                                     MTLSizeMake(32, 4, 1));
                }
            } else {
                BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                    {buf_c, off_c, 2}, {buf_out, off_out, 3}};
                if (M > 4) {
                    add_compute_grid(plan, pso_qmatmul_w8a8_tiled, bs, 4, &qp, sizeof(qp), 4,
                                     MTLSizeMake(static_cast<NSUInteger>((N + 31ULL) >> 5),
                                                 static_cast<NSUInteger>((M + 31ULL) >> 5), 1),
                                     MTLSizeMake(16, 16, 1));
                } else {
                    add_compute_grid(plan, pso_qmatmul_w8a8, bs, 4, &qp, sizeof(qp), 4,
                                     MTLSizeMake(cap_grid((N + 3ULL) >> 2), cap_grid(M), 1),
                                     MTLSizeMake(32, 4, 1));
                }
            }
            return HE_OK;
        }

        if (s.op == HE_CONV3D) {
            const bool has_bias = (s.flags & 1ULL) != 0;
            Conv3dParams cp{};
            cp.N = static_cast<uint32_t>(s.dims[0]);
            cp.D = static_cast<uint32_t>(s.dims[1]);
            cp.H = static_cast<uint32_t>(s.dims[2]);
            cp.W = static_cast<uint32_t>(s.dims[3]);
            cp.C_in = static_cast<uint32_t>(s.dims[4]);
            cp.out_D = static_cast<uint32_t>(s.dims[5]);
            cp.out_H = static_cast<uint32_t>(s.dims[6]);
            cp.out_W = static_cast<uint32_t>(s.dims[7]);
            cp.C_out = static_cast<uint32_t>(s.dims[8]);
            cp.kD = static_cast<uint32_t>(s.left[0]);
            cp.kH = static_cast<uint32_t>(s.left[1]);
            cp.kW = static_cast<uint32_t>(s.left[2]);
            cp.sd = static_cast<uint32_t>(s.left[3]);
            cp.sh = static_cast<uint32_t>(s.left[4]);
            cp.sw = static_cast<uint32_t>(s.left[5]);
            cp.pd = static_cast<uint32_t>(s.left[6]);
            cp.ph = static_cast<uint32_t>(s.left[7]);
            cp.pw = static_cast<uint32_t>(s.left[8]);
            cp.dd = static_cast<uint32_t>(s.left[9] ? s.left[9] : 1);
            cp.dh = static_cast<uint32_t>(s.left[10] ? s.left[10] : 1);
            cp.dw = static_cast<uint32_t>(s.left[11] ? s.left[11] : 1);
            cp.groups = static_cast<uint32_t>(s.left[12] ? s.left[12] : 1);
            cp.x_dtype = slots[a_slot].dtype;
            cp.w_dtype = slots[b_slot].dtype;
            cp.b_dtype = has_bias ? slots[c_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            cp.out_dtype = dst.dtype;
            cp.has_bias = has_bias ? 1u : 0u;
            cp.pad = (is_aligned16(off_a) ? 1u : 0u) |
                     (is_aligned16(off_b) ? 2u : 0u) |
                     (is_aligned16(off_out) ? 4u : 0u);
            const uint64_t c_out_g = cp.C_out / cp.groups;
            const uint64_t M = s.rows;
            BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                {has_bias ? buf_c : buf_a, has_bias ? off_c : off_a, 2},
                                {buf_out, off_out, 3}};
            if (has_simdgroup_matrix && pso_conv3d_sg) {
                add_compute_grid(plan, pso_conv3d_sg, bs, 4, &cp, sizeof(cp), 4,
                                 MTLSizeMake(cap_grid((c_out_g + 31ULL) >> 5),
                                             cap_grid((M + 31ULL) >> 5),
                                             cap_grid(cp.groups)),
                                 MTLSizeMake(32, 4, 1));
            } else {
                add_compute_grid(plan, pso_conv3d, bs, 4, &cp, sizeof(cp), 4,
                                 MTLSizeMake(cap_grid((c_out_g + 31ULL) >> 5),
                                             cap_grid((M + 15ULL) >> 4),
                                             cap_grid(cp.groups)),
                                 MTLSizeMake(16, 16, 1));
            }
            return HE_OK;
        }

        if (s.op == HE_GROUPED_GEMM) {
            emit_zero_bytes(plan, buf_out, off_out, dst.byte_size);
            GroupedGemmParams gp{};
            gp.total_tokens = s.rows;
            gp.N = s.cols;
            gp.K = s.inner;
            gp.E = static_cast<uint32_t>(s.dims[0]);
            gp.trans_b = (((s.flags & 1ULL) != 0) ? 1u : 0u) |
                         (is_aligned16(off_a) ? 2u : 0u) |
                         (is_aligned16(off_b) ? 4u : 0u) |
                         (is_aligned16(off_out) ? 8u : 0u);
            gp.x_dtype = slots[a_slot].dtype;
            gp.w_dtype = slots[b_slot].dtype;
            gp.off_dtype = slots[c_slot].dtype;
            gp.out_dtype = dst.dtype;
            BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                {buf_c, off_c, 2}, {buf_out, off_out, 3}};
            if (has_simdgroup_matrix && pso_grouped_gemm_sg) {
                add_compute_grid(plan, pso_grouped_gemm_sg, bs, 4, &gp, sizeof(gp), 4,
                                 MTLSizeMake(cap_grid((s.cols + 63ULL) >> 6),
                                             cap_grid((s.rows + 31ULL) >> 5),
                                             cap_grid(gp.E)),
                                 MTLSizeMake(32, 4, 1));
            } else {
                add_compute_grid(plan, pso_grouped_gemm, bs, 4, &gp, sizeof(gp), 4,
                                 MTLSizeMake(cap_grid((s.cols + 31ULL) >> 5),
                                             cap_grid((s.rows + 15ULL) >> 4),
                                             cap_grid(gp.E)),
                                 MTLSizeMake(16, 16, 1));
            }
            return HE_OK;
        }

        if (s.op == HE_PAGED_ATTN) {
            PagedAttnParams pp{};
            pp.num_seqs = static_cast<uint32_t>(s.dims[0]);
            pp.Hq = static_cast<uint32_t>(s.dims[1]);
            pp.Hkv = static_cast<uint32_t>(s.dims[2]);
            pp.Dh = static_cast<uint32_t>(s.dims[3]);
            pp.num_blocks = static_cast<uint32_t>(s.dims[4]);
            pp.block_size = static_cast<uint32_t>(s.dims[5]);
            pp.max_blocks_per_seq = static_cast<uint32_t>(s.dims[6]);
            pp.sliding_window = static_cast<uint32_t>(s.dims[7]);
            pp.scale = s.flags ? bits_to_float(static_cast<uint32_t>(s.flags))
                               : (1.0f / std::sqrt(static_cast<float>(pp.Dh)));
            pp.q_dtype = slots[a_slot].dtype;
            pp.kv_dtype = slots[b_slot].dtype;
            pp.meta_dtype = slots[c_slot].dtype;
            pp.out_dtype = dst.dtype;
            pp.pad = is_aligned16(off_out) ? 1u : 0u;
            BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                {buf_c, off_c, 2}, {buf_out, off_out, 3}};
            const bool gqa_fast =
                (pp.Dh == 32u || pp.Dh == 64u || pp.Dh == 128u) &&
                (pp.q_dtype == HE_DTYPE_F16 || pp.q_dtype == HE_DTYPE_F32) &&
                (pp.kv_dtype == HE_DTYPE_F16 || pp.kv_dtype == HE_DTYPE_F32) &&
                is_aligned16(off_a) && is_aligned16(off_b) &&
                pp.Hkv > 0u && (pp.Hq % pp.Hkv) == 0u && pso_paged_attn_gqa != nil;
            if (gqa_fast) {
                const uint64_t group = pp.Hq / pp.Hkv;
                const uint64_t g_tiles = (group + 3ULL) >> 2;
                add_compute_grid(plan, pso_paged_attn_gqa, bs, 4, &pp, sizeof(pp), 4,
                                 MTLSizeMake(cap_grid(static_cast<uint64_t>(pp.Hkv) * g_tiles),
                                             cap_grid(pp.num_seqs), 1),
                                 MTLSizeMake(32, 8, 1));
            } else {
                add_compute_grid(plan, pso_paged_attn, bs, 4, &pp, sizeof(pp), 4,
                                 MTLSizeMake(cap_grid(pp.Hq), cap_grid(pp.num_seqs), 1),
                                 MTLSizeMake(32, 8, 1));
            }
            return HE_OK;
        }

        if (s.op == HE_OP_FLASH_ATTN_VARLEN) {
            FlashVarlenParams vp{};
            vp.num_seqs = static_cast<uint32_t>(s.dims[0]);
            vp.max_seqlen_q = static_cast<uint32_t>(s.dims[1]);
            vp.Hq = static_cast<uint32_t>(s.dims[2]);
            vp.Hkv = static_cast<uint32_t>(s.dims[3]);
            vp.Dh = static_cast<uint32_t>(s.dims[4]);
            vp.total_q = static_cast<uint32_t>(s.dims[5]);
            vp.total_k = static_cast<uint32_t>(s.dims[6]);
            vp.window_size = static_cast<uint32_t>(s.dims[7]);
            const uint32_t scale_bits = static_cast<uint32_t>(s.flags & 0xffffffffULL);
            vp.causal = static_cast<uint32_t>(((s.flags >> 32) & 1ULL) != 0 ? 1u : 0u);
            vp.scale = scale_bits ? bits_to_float(scale_bits)
                                  : (1.0f / std::sqrt(static_cast<float>(vp.Dh)));
            vp.q_dtype = slots[a_slot].dtype;
            vp.kv_dtype = slots[b_slot].dtype;
            vp.cu_dtype = slots[c_slot].dtype;
            vp.out_dtype = dst.dtype;
            vp.dropout_p = bits_to_float(static_cast<uint32_t>(s.left[0] & 0xffffffffULL));
            vp.pad = 0u;
            vp.dropout_seed = s.left[1];
            if (vp.Dh == 0u || vp.Dh > 256u || vp.Hkv == 0u || (vp.Hq % vp.Hkv) != 0u) return HE_INVALID;
            BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                {buf_c, off_c, 2}, {buf_out, off_out, 3}};
            add_compute_1d(plan, pso_flash_varlen, bs, 4, &vp, sizeof(vp), 4,
                           static_cast<uint64_t>(vp.total_q) * static_cast<uint64_t>(vp.Hq));
            return HE_OK;
        }

        // Direct F32 path.
        const bool all_f32 =
            (dst.dtype == HE_DTYPE_F32) &&
            (!ha || slots[a_slot].dtype == HE_DTYPE_F32) &&
            (!hb || slots[b_slot].dtype == HE_DTYPE_F32) &&
            (!hc || slots[c_slot].dtype == HE_DTYPE_F32);
        if (all_f32) {
            return emit_op_f32_buffers(plan, s, buf_a, off_a, buf_b, off_b,
                                       buf_c, off_c, buf_out, off_out);
        }

        // Zero-cast native F16 / BF16 fast paths for unary, binary, broadcast, transpose, permute, fill!
        const uint32_t dt = dst.dtype;
        if (is_native_vec_float(dt)) {
            if (is_unary_op(s.op) && slots[a_slot].dtype == dt &&
                is_aligned16(off_a) && is_aligned16(off_out)) {
                ElemOpParams ep{s.count, static_cast<uint32_t>(s.op), dt};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
                    0, static_cast<uint8_t>(s.op), 0, static_cast<uint8_t>(dt), 0, 0});
                add_compute_1d(plan, pso ? pso : pso_unary_vec4, bs, 2, &ep, sizeof(ep), 2, (s.count + 3ULL) >> 2);
                return HE_OK;
            }
            if (is_binary_op(s.op) && slots[a_slot].dtype == dt && is_aligned16(off_a) && is_aligned16(off_out)) {
                if (s.rank == 0 && slots[b_slot].dtype == dt && is_aligned16(off_b)) {
                    ElemOpParams ep{s.count, static_cast<uint32_t>(s.op), dt};
                    BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                    id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
                        1, static_cast<uint8_t>(s.op), 0, static_cast<uint8_t>(dt), 0, 0});
                    add_compute_1d(plan, pso ? pso : pso_binary_flat_vec4, bs, 3, &ep, sizeof(ep), 3, (s.count + 3ULL) >> 2);
                    return HE_OK;
                }
                if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0 && is_float_dtype(slots[b_slot].dtype)) {
                    Bcast2DParams bp{s.count, 1ULL, static_cast<uint32_t>(s.op), slots[b_slot].dtype, dt, 0u};
                    BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                    id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
                        2, static_cast<uint8_t>(s.op), 0, static_cast<uint8_t>(dt), 0,
                        static_cast<uint8_t>(slots[b_slot].dtype)});
                    add_compute_1d(plan, pso ? pso : pso_binary_right_scalar_vec4, bs, 3, &bp, sizeof(bp), 3,
                                   (s.count + 3ULL) >> 2);
                    return HE_OK;
                }
                if (s.rank == 2 && slots[b_slot].dtype == dt && s.left[0] == s.dims[1] &&
                    s.left[1] == 1 && (s.dims[1] & 3ULL) == 0) {
                    const bool row_bc = (s.right[0] == 0 && s.right[1] == 1 && is_aligned16(off_b));
                    const bool col_bc = (s.right[0] == 1 && s.right[1] == 0);
                    if (row_bc || col_bc) {
                        const uint64_t rows = s.dims[0], cols = s.dims[1], quads = cols >> 2;
                        Bcast2DParams bp{rows, cols, static_cast<uint32_t>(s.op), 0u, dt, col_bc ? 1u : 0u};
                        BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                        id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
                            3, static_cast<uint8_t>(s.op), 0, static_cast<uint8_t>(dt),
                            static_cast<uint8_t>(col_bc ? 1u : 0u), 0});
                        add_compute_grid(plan, pso ? pso : pso_binary_bcast2d_vec4, bs, 3, &bp, sizeof(bp), 3,
                                         MTLSizeMake(static_cast<NSUInteger>((quads + 15ULL) >> 4),
                                                     static_cast<NSUInteger>((rows + 15ULL) >> 4), 1),
                                         MTLSizeMake(16, 16, 1));
                        return HE_OK;
                    }
                }
            }
            if (s.op == HE_GATHER && slots[a_slot].dtype == dt) {
                uint64_t tb = 0, tr = 0, tc = 0;
                if (match_transpose_spec(s, tb, tr, tc) && tb <= UINT32_MAX &&
                    tr <= UINT32_MAX && tc <= UINT32_MAX) {
                    TransposeParams tp{static_cast<uint32_t>(tb), static_cast<uint32_t>(tr),
                                       static_cast<uint32_t>(tc), dt};
                    BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                    add_compute_grid(plan, pso_transpose_2d, bs, 2, &tp, sizeof(tp), 2,
                                     MTLSizeMake(static_cast<NSUInteger>((tr + 31ULL) >> 5),
                                                 static_cast<NSUInteger>((tc + 31ULL) >> 5),
                                                 static_cast<NSUInteger>(tb)),
                                     MTLSizeMake(32, 8, 1));
                    return HE_OK;
                }
                uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                if (match_permute_0213_spec(s, d0, d1, d2, d3) && (d3 & 3ULL) == 0 &&
                    is_aligned16(off_a) && is_aligned16(off_out) &&
                    d0 * d1 <= 65535ULL && d2 <= UINT32_MAX && d3 <= UINT32_MAX) {
                    Permute0213Params pp{static_cast<uint32_t>(d0), static_cast<uint32_t>(d1),
                                         static_cast<uint32_t>(d2), static_cast<uint32_t>(d3), dt, 0u};
                    BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_a, off_a, 1},
                                        {buf_out, off_out, 2}, {buf_out, off_out, 3}};
                    const uint64_t q3 = d3 >> 2;
                    add_compute_grid(plan, pso_permute_0213_vec4, bs, 4, &pp, sizeof(pp), 4,
                                     MTLSizeMake(static_cast<NSUInteger>((q3 + 15ULL) >> 4),
                                                 static_cast<NSUInteger>((d2 + 15ULL) >> 4),
                                                 static_cast<NSUInteger>(d0 * d1)),
                                     MTLSizeMake(16, 16, 1));
                    return HE_OK;
                }
                if (s.rank == 1 && s.left[0] == 0 && is_aligned16(off_out)) {
                    ElemOpParams ep{s.count, 0u, dt};
                    BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                    add_compute_1d(plan, pso_fill_vec4, bs, 2, &ep, sizeof(ep), 2, (s.count + 3ULL) >> 2);
                    return HE_OK;
                }
            }
        }

        const bool is_arg = s.op == HE_ARGMAX || s.op == HE_ARGMIN || s.op == HE_TOPK_INDICES;
        const bool is_add = s.op == HE_SCATTER_ADD || s.op == HE_INDEX_ADD;
        const bool is_gather = s.op == HE_GATHER_AXIS || s.op == HE_INDEX_SELECT;
        const bool is_select = s.op == HE_SELECT;
        // These kernels read and write in any order, so an input that shares memory with the output is copied first.
        const bool pointwise = s.rank == 0 && (is_unary_op(s.op) || is_binary_op(s.op) || is_select);
        const auto unshare = [&](bool used, uint64_t sid, id<MTLBuffer> __strong &buf, NSUInteger &off) -> int {
            if (!used || !MetalScheduleState::ranges_overlap(dst, slots[sid])) return HE_OK;
            if (pointwise && slots[sid].raw() == dst.raw() && slots[sid].dtype == dt) return HE_OK;
            const uint64_t bytes = slots[sid].byte_size;
            id<MTLBuffer> copy = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (!copy) return HE_ALLOC;
            plan.owns_copies = true;
            CountParams cp{bytes, is_aligned16(off) ? 1ULL : 0ULL};
            BufBinding bs[2] = {{buf, off, 0}, {copy, 0, 1}};
            add_compute_1d(plan, pso_copy_bytes, bs, 2, &cp, sizeof(cp), 2, (bytes + 15ULL) >> 4);
            buf = copy;
            off = 0;
            return HE_OK;
        };
        HE_TRY(unshare(ha, a_slot, buf_a, off_a));
        HE_TRY(unshare(hb, b_slot, buf_b, off_b));
        HE_TRY(unshare(hc, c_slot, buf_c, off_c));

        // The value type, by the reference's rule: any F64 means F64, only integers mean 64-bit integers, the rest is
        // F32. Index operands, the condition of SELECT, and the output of comparisons, ARG* and TOPK do not count.
        const uint32_t dt_a = ha ? slots[a_slot].dtype : dt;
        const uint32_t own = (is_arg || (s.op >= HE_EQ && s.op <= HE_GE)) ? dt_a : dt;
        const uint32_t dt_b = hb ? slots[b_slot].dtype : own;
        const uint32_t dt_c = hc ? slots[c_slot].dtype : own;
        const uint32_t values[4] = {is_select ? own : dt_a, (is_add || is_gather) ? own : dt_b, dt_c, own};
        const auto all = [&](auto pred) { return std::all_of(values, values + 4, pred); };
        const bool any_f64 = !all([](uint32_t v) { return v != HE_DTYPE_F64; });
        const bool all_int = all(is_metal_int_dtype);

        TypedIntParams tp{};
        tp.spec = s;
        tp.a_dtype = dt_a;
        tp.b_dtype = dt_b;
        tp.c_dtype = dt_c;
        tp.out_dtype = dt;
        tp.flags = all([](uint32_t v) { return !is_signed_int_dtype(v); }) ? 1u : 0u;

        if (is_add) {
            // Atomics need 32 or 64 bits, so narrow integers add up in scratch. BOOL takes 64: any bit makes it true.
            const uint32_t sum_dt = !all_int                          ? HE_DTYPE_F32
                                    : dt == HE_DTYPE_BOOL             ? HE_DTYPE_I64
                                    : dst.byte_size < 4ULL * s.count ? HE_DTYPE_I32
                                                                      : dt;
            const bool direct = sum_dt == dt && !any_f64;
            const BufBinding sum = direct ? BufBinding{buf_out, off_out, 2} : BufBinding{f32_tmp_out, 0, 2};
            emit_cast_buf(plan, dt_a, sum_dt, s.count, buf_a, off_a, sum.buf, sum.offset);
            tp.out_dtype = sum_dt;
            BufBinding bs[3] = {{buf_b, off_b, 0}, {buf_c, off_c, 1}, sum};
            add_compute_1d(plan, pso_typed_add, bs, 3, &tp, sizeof(tp), 3, s.rows * s.cols * s.inner);
            if (direct) return HE_OK;
            if (all_int || all(is_native_vec_float)) {
                emit_cast_buf(plan, sum_dt, dt, s.count, sum.buf, sum.offset, buf_out, off_out);
            } else {
                CastParams cp{s.count, dt_a, dt};
                BufBinding bm[3] = {{buf_a, off_a, 0}, {sum.buf, sum.offset, 1}, {buf_out, off_out, 2}};
                add_compute_1d(plan, pso_merge_f32_sum, bm, 3, &cp, sizeof(cp), 3, s.count);
            }
            return HE_OK;
        }
        if (s.op == HE_TOPK_INDICES && (all_int || any_f64)) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            emit_topk(plan, pso_topk_indices_typed, bs, tp);
            return HE_OK;
        }
        if (all_int) {
            if (s.op == HE_NEG || s.op == HE_ABS || s.op == HE_RELU || s.op == HE_POSITIVE || s.op == HE_SQUARE ||
                s.op == HE_SIGN || s.op == HE_FLOOR || s.op == HE_CEIL || s.op == HE_ROUND) {
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_typed_int_unary, bs, 2, &tp, sizeof(tp), 2, s.count);
                return HE_OK;
            }
            if (is_binary_op(s.op)) {
                BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                add_compute_1d(plan, pso_typed_int_binary, bs, 3, &tp, sizeof(tp), 3, s.count);
                return HE_OK;
            }
            if (s.op == HE_SUM || s.op == HE_MEAN ||
                (s.op >= HE_REDUCE_MAX && s.op <= HE_ARGMIN)) {
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                if (s.cols >= kMetalTgSize && s.count < kMetalTgSize) {
                    add_compute_grid(plan, pso_typed_int_reduce_long, bs, 2, &tp, sizeof(tp), 2,
                                     MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1),
                                     MTLSizeMake(kMetalTgSize, 1, 1));
                } else {
                    add_compute_1d(plan, pso_typed_int_reduce, bs, 2, &tp, sizeof(tp), 2, s.count);
                }
                return HE_OK;
            }
        }

        // What is left moves values with their bits intact, or computes in F32. Mixed types first meet in F64 or F32.
        const bool is_window = s.op == HE_UNFOLD || s.op == HE_FOLD;
        const bool is_move = is_gather || is_select ||
                             ((all_int || any_f64) && (is_window || s.op == HE_GATHER || s.op == HE_SLICE ||
                                                       s.op == HE_CONCAT || s.op == HE_PAD));
        const uint32_t meet = (is_move && any_f64) ? HE_DTYPE_F64 : HE_DTYPE_F32;
        const bool stage = !is_move || !(all_int || all([&](uint32_t v) { return v == values[0]; }));
        id<MTLBuffer> ea = buf_a, eb = buf_b, ec = buf_c, eo = buf_out;
        NSUInteger eoa = off_a, eob = off_b, eoc = off_c, eoo = off_out;
        auto stage_in = [&](bool value, uint64_t sid, uint32_t &edt, id<MTLBuffer> __strong &b, NSUInteger &o,
                            id<MTLBuffer> tmp) {
            if (stage && value && edt != meet) {
                emit_cast_buf(plan, edt, meet, slots[sid].spec.count, b, o, tmp, 0);
                b = tmp; o = 0; edt = meet;
            }
        };
        stage_in(ha && !is_select, a_slot, tp.a_dtype, ea, eoa, f32_tmp_a);
        stage_in(hb && !is_gather, b_slot, tp.b_dtype, eb, eob, f32_tmp_b);
        stage_in(hc, c_slot, tp.c_dtype, ec, eoc, f32_tmp_c);
        const bool stage_out = stage && dt != meet && !is_arg;
        if (stage_out) { eo = f32_tmp_out; eoo = 0; tp.out_dtype = meet; }
        if (is_move) {
            const auto as_bits = [](uint32_t &t) {
                if (t == HE_DTYPE_F64) t = HE_DTYPE_U64;
                else if (t == HE_DTYPE_F32) t = HE_DTYPE_U32;
                else if (t == HE_DTYPE_F16 || t == HE_DTYPE_BF16) t = HE_DTYPE_U16;
                else if (!is_metal_int_dtype(t)) t = HE_DTYPE_U8;
            };
            if (!is_select) as_bits(tp.a_dtype);
            if (!is_gather) as_bits(tp.b_dtype);
            as_bits(tp.c_dtype);
            as_bits(tp.out_dtype);
            tp.flags = any_f64 ? 1u : 0u;
            tp.spec.flags = 0;
            if (s.op == HE_PAD) {
                const float fill = bits_to_float(static_cast<uint32_t>(s.flags));
                const double fill64 = fill;
                if (any_f64) std::memcpy(&tp.spec.flags, &fill64, sizeof(fill64));
                else if (fill < 0.0f) tp.spec.flags = static_cast<uint64_t>(static_cast<int64_t>(fill));
                else tp.spec.flags = static_cast<uint64_t>(fill);
            }
            if (is_window) {
                BufBinding bs[2] = {{ea, eoa, 0}, {eo, eoo, 1}};
                add_compute_1d(plan, pso_window_typed, bs, 2, &tp, sizeof(tp), 2, s.count);
            } else {
                BufBinding bs[4] = {{ea, eoa, 0}, {hb ? eb : ea, hb ? eob : eoa, 1},
                                    {hc ? ec : ea, hc ? eoc : eoa, 2}, {eo, eoo, 3}};
                add_compute_1d(plan, pso_typed_move, bs, 4, &tp, sizeof(tp), 4, s.count);
            }
        } else {
            HE_TRY(emit_op_f32_buffers(plan, s, ea, eoa, eb, eob, ec, eoc, eo, eoo, dt));
        }
        uint32_t out_dt = meet;
        if (all_int && dt == HE_DTYPE_BOOL && is_unary_op(s.op)) { // truncated before the test for 0
            emit_cast_buf(plan, meet, HE_DTYPE_I32, s.count, f32_tmp_out, 0, f32_tmp_out, 0);
            out_dt = HE_DTYPE_I32;
        }
        if (stage_out) emit_cast_buf(plan, out_dt, dt, s.count, f32_tmp_out, 0, buf_out, off_out);
        return HE_OK;
    }


    // --- Fused kernel matchers and plan emitters ---

    static id<MTLComputePipelineState> select_dh_pso(uint32_t dh,
                                                     id<MTLComputePipelineState> p32,
                                                     id<MTLComputePipelineState> p64,
                                                     id<MTLComputePipelineState> p128,
                                                     id<MTLComputePipelineState> p256) {
        if (dh == 32) return p32;
        if (dh == 64) return p64;
        if (dh == 128) return p128;
        if (dh == 256) return p256;
        return nil;
    }

    bool resolve_slot_bindings(const Slot *slots, const uint64_t *slot_ids, uint32_t n,
                               BufBinding *out, uint32_t start_idx = 0) const {
        for (uint32_t k = 0; k < n; ++k) {
            out[k].index = start_idx + k;
            if (!resolve(slots[slot_ids[k]].raw(), out[k].buf, out[k].offset)) return false;
        }
        return true;
    }

    bool try_fuse_flash_attn_fwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const int idx = st.flash_match_idx[i];
        if (idx < 0) return false;
        const FlashAttnMatch &fm = st.flash_matches[static_cast<size_t>(idx)];

        id<MTLComputePipelineState> pso = nil;
        uint32_t Br = 16u;
        const bool qkv_f16 =
            st.slots[fm.q_in].dtype == HE_DTYPE_F16 &&
            st.slots[fm.k_in].dtype == HE_DTYPE_F16 &&
            st.slots[fm.v_in].dtype == HE_DTYPE_F16;
        if (has_simdgroup_matrix && fm.Dh <= 128u) {
            if (qkv_f16) {
                pso = select_dh_pso(fm.Dh, pso_flash_fwd_sg_f16_d32, pso_flash_fwd_sg_f16_d64,
                                    pso_flash_fwd_sg_f16_d128, nil);
            }
            if (!pso) {
                pso = select_dh_pso(fm.Dh, pso_flash_fwd_sg_d32, pso_flash_fwd_sg_d64,
                                    pso_flash_fwd_sg_d128, nil);
            }
            Br = 32u;
        }
        if (!pso) {
            pso = select_dh_pso(fm.Dh, pso_flash_fwd_d32, pso_flash_fwd_d64,
                                pso_flash_fwd_d128, pso_flash_fwd_d256);
            const uint32_t R = (fm.Dh == 256u) ? 1u : ((fm.Dh == 128u) ? 2u : 4u);
            Br = R * 4u;
        }
        if (!pso) return false;

        const uint64_t sids[7] = {
            fm.q_in, fm.k_in, fm.v_in, fm.scale_slot,
            fm.has_mask ? fm.mask_slot : fm.q_in, fm.out_slot,
            fm.save_lse ? fm.lse_slot : fm.out_slot};
        BufBinding bs[7];
        if (!resolve_slot_bindings(st.slots, sids, 7, bs)) return false;

        for (uint64_t e : fm.elided) st.elided_slots[e] = 1;

        const bool qkv_al16 =
            is_aligned16(bs[0].offset) && is_aligned16(bs[1].offset) && is_aligned16(bs[2].offset);
        const bool out_al16 = is_aligned16(bs[5].offset);
        const uint32_t flags = (fm.has_mask ? 1u : 0u) | (fm.interleaved ? 2u : 0u) |
                               (fm.save_lse ? 4u : 0u) | (qkv_al16 ? 8u : 0u) |
                               (out_al16 ? 16u : 0u);
        FlashAttnParams fp{
            fm.B, fm.Hq, fm.Hkv, fm.Tq, fm.Tk, fm.Dh, fm.mask_rows, flags,
            st.slots[fm.q_in].dtype,
            fm.has_mask ? st.slots[fm.mask_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32),
            st.slots[fm.out_slot].dtype, 0u};
        add_compute_grid(plan, pso, bs, 7, &fp, sizeof(fp), 7,
                         MTLSizeMake(cap_grid((static_cast<uint64_t>(fm.Tq) + Br - 1ULL) / Br),
                                     cap_grid(fm.Hq), cap_grid(fm.B)),
                         MTLSizeMake(32, 4, 1));
        i = fm.end_slot + 1;
        return true;
    }

    bool try_fuse_flash_attn_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const int idx = st.flash_bwd_match_idx[i];
        if (idx < 0) return false;
        const FlashAttnBwdMatch &bm = st.flash_bwd_matches[static_cast<size_t>(idx)];

        id<MTLComputePipelineState> pso_dq = nil;
        id<MTLComputePipelineState> pso_dkv = nil;
        uint32_t tile = 16u;
        if (has_simdgroup_matrix && (bm.Dh == 32u || bm.Dh == 64u || bm.Dh == 128u || bm.Dh == 256u)) {
            pso_dq = select_dh_pso(bm.Dh, pso_flash_bwd_dq_sg_d32, pso_flash_bwd_dq_sg_d64,
                                   pso_flash_bwd_dq_sg_d128, pso_flash_bwd_dq_sg_d256);
            pso_dkv = select_dh_pso(bm.Dh, pso_flash_bwd_dkv_sg_d32, pso_flash_bwd_dkv_sg_d64,
                                    pso_flash_bwd_dkv_sg_d128, pso_flash_bwd_dkv_sg_d256);
            tile = 32u;
        }
        if (!pso_dq || !pso_dkv) {
            pso_dq = select_dh_pso(bm.Dh, pso_flash_bwd_dq_d32, pso_flash_bwd_dq_d64,
                                   pso_flash_bwd_dq_d128, pso_flash_bwd_dq_d256);
            pso_dkv = select_dh_pso(bm.Dh, pso_flash_bwd_dkv_d32, pso_flash_bwd_dkv_d64,
                                    pso_flash_bwd_dkv_d128, pso_flash_bwd_dkv_d256);
            const uint32_t R = (bm.Dh == 256u) ? 1u : ((bm.Dh == 128u) ? 2u : 4u);
            tile = R * 4u;
        }
        if (!pso_dq || !pso_dkv) return false;

        const uint64_t mask_id = bm.has_mask ? bm.mask_slot : bm.q_in;
        const uint64_t dq_ids[10] = {
            bm.q_in, bm.k_in, bm.v_in, bm.o_slot, bm.do_slot,
            bm.scale_slot, mask_id, bm.lse_slot, bm.dq_slot, bm.d_scratch_slot};
        const uint64_t dkv_ids[10] = {
            bm.q_in, bm.k_in, bm.v_in, bm.do_slot, bm.lse_slot,
            bm.d_scratch_slot, bm.scale_slot, mask_id, bm.dk_slot, bm.dv_slot};
        BufBinding bs_dq[10], bs_dkv[10];
        if (!resolve_slot_bindings(st.slots, dq_ids, 10, bs_dq) ||
            !resolve_slot_bindings(st.slots, dkv_ids, 10, bs_dkv)) {
            return false;
        }

        for (uint64_t e : bm.elided) st.elided_slots[e] = 1;

        const uint32_t flags = bm.has_mask ? 1u : 0u;
        FlashAttnParams fp{
            bm.B, bm.Hq, bm.Hkv, bm.Tq, bm.Tk, bm.Dh, bm.mask_rows, flags,
            HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, 0u};

        add_compute_grid(plan, pso_dq, bs_dq, 10, &fp, sizeof(fp), 10,
                         MTLSizeMake(cap_grid((static_cast<uint64_t>(bm.Tq) + tile - 1ULL) / tile),
                                     cap_grid(bm.Hq), cap_grid(bm.B)),
                         MTLSizeMake(32, 4, 1));
        add_compute_grid(plan, pso_dkv, bs_dkv, 10, &fp, sizeof(fp), 10,
                         MTLSizeMake(cap_grid((static_cast<uint64_t>(bm.Tk) + tile - 1ULL) / tile),
                                     cap_grid(bm.Hkv), cap_grid(bm.B)),
                         MTLSizeMake(32, 4, 1));
        i = bm.end_slot + 1;
        return true;
    }

    bool try_fuse_implicit_gemm_conv2d(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.elide_dead || !st.is_f32(i)) return false;
        const auto &su = st.slots[i].spec;
        if (su.op != HE_UNFOLD || su.rank != 4) return false;

        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !st.is_f32(n1)) return false;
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
        if (!st.is_external(w_slot, i) || !st.is_f32(x_slot) || !st.is_f32(w_slot)) return false;

        uint64_t end_slot = n1;
        bool has_bias = false;
        uint64_t bias_slot = 0;
        uint64_t bias_out_slot = 0;
        const uint64_t n2 = st.next_op(n1 + 1);
        if (n2 < st.count && st.is_f32(n2) &&
            is_row_bcast_2d(st.slots[n2].spec, HE_ADD, M, C_out, true) &&
            st.eff_a[n2] == n1 && st.is_external(st.eff_b[n2], i) &&
            st.is_f32(st.eff_b[n2]) && st.dead_after(n1, n2)) {
            has_bias = true;
            bias_slot = st.eff_b[n2];
            bias_out_slot = n2;
            end_slot = n2;
        }

        // Optional trailing ReLU / GELU / SiLU fused directly into Conv2d epilogue!
        uint32_t epi_act = 0u;
        const uint64_t n_act = st.next_op(end_slot + 1);
        if (n_act < st.count && st.is_f32(n_act) && st.eff_a[n_act] == end_slot &&
            st.slots[n_act].spec.rank == 0 && st.slots[n_act].spec.count == M * C_out &&
            st.dead_after(end_slot, n_act) && st.dead_after(i, n_act) &&
            (!has_bias || st.dead_after(n1, n_act))) {
            const uint64_t aop = st.slots[n_act].spec.op;
            if (aop == HE_RELU) epi_act = 1u;
            else if (aop == HE_GELU) epi_act = 2u;
            else if (aop == HE_SILU) epi_act = 3u;
            if (epi_act != 0u) end_slot = n_act;
        }

        if (!st.dead_after(i, end_slot)) return false;

        const uint64_t sids[4] = {x_slot, w_slot, has_bias ? bias_slot : x_slot, end_slot};
        BufBinding bs[4];
        if (!resolve_slot_bindings(st.slots, sids, 4, bs)) return false;

        st.elided_slots[i] = 1;
        if (has_bias) st.elided_slots[n1] = 1;
        if (epi_act != 0u) {
            st.elided_slots[has_bias ? bias_out_slot : n1] = 1;
        }

        uint64_t stride_h = 1, pad_h = 0, stride_w = 1, pad_w = 0, dil_h = 1, dil_w = 1;
        window_params(su, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);

        const uint32_t conv_flags =
            (has_bias ? 1u : 0u) |
            (is_aligned16(bs[0].offset) ? 2u : 0u) |
            (is_aligned16(bs[1].offset) ? 4u : 0u) |
            (is_aligned16(bs[3].offset) ? 8u : 0u);
        Conv2dImplicitParams cp{
            B, H, W, C_in, out_h, out_w, C_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
            conv_flags, epi_act};

        const uint64_t x_elems = B * H * W * C_in;
        const bool sg_ok = has_simdgroup_matrix && pso_implicit_conv2d_sg != nil &&
                           x_elems <= UINT32_MAX && M <= UINT32_MAX &&
                           K <= UINT32_MAX && C_out <= UINT32_MAX;
        if (sg_ok) {
            add_compute_grid(plan, pso_implicit_conv2d_sg, bs, 4, &cp, sizeof(cp), 4,
                             MTLSizeMake(static_cast<NSUInteger>((C_out + 31ULL) >> 5),
                                         static_cast<NSUInteger>((M + 63ULL) >> 6), 1),
                             MTLSizeMake(32, 4, 1));
        } else {
            add_compute_grid(plan, pso_implicit_conv2d, bs, 4, &cp, sizeof(cp), 4,
                             MTLSizeMake(cap_grid((C_out + 31ULL) / 32ULL),
                                         cap_grid((M + 31ULL) / 32ULL), 1),
                             MTLSizeMake(16, 16, 1));
        }
        i = end_slot + 1;
        return true;
    }

    // Shared emitter for LayerNorm forward and Residual + LayerNorm forward (F32 / F16 / BF16).
    bool emit_layernorm_fwd_common(CompiledMetalPlan &plan, MetalScheduleState &st,
                                   uint64_t start_slot, uint64_t x_slot, uint64_t res_slot,
                                   bool has_res, uint64_t res_sum_slot,
                                   const uint64_t idx[9], uint64_t rows, uint64_t cols) {
        const uint32_t dt = st.slots[x_slot].dtype;
        if (!is_native_vec_float(dt)) return false;
        const uint64_t eps_slot = st.eff_b[idx[4]];
        const uint64_t gamma_slot = st.eff_b[idx[7]];
        const uint64_t beta_slot = st.eff_b[idx[8]];
        if (!st.is_f32(eps_slot) || st.slots[gamma_slot].dtype != dt ||
            st.slots[beta_slot].dtype != dt || st.slots[idx[8]].dtype != dt) {
            return false;
        }
        if (has_res && (st.slots[res_slot].dtype != dt || st.slots[res_sum_slot].dtype != dt)) {
            return false;
        }

        const bool wr_res = has_res && !st.dead_after(res_sum_slot, idx[8]);
        uint64_t sids[15] = {
            x_slot, eps_slot, gamma_slot, beta_slot, idx[8],
            idx[8], idx[8], idx[8], idx[8], idx[8], idx[8], idx[8], idx[8],
            has_res ? res_slot : x_slot, wr_res ? res_sum_slot : idx[8]};
        uint32_t flags = (dt << 16) | (has_res ? 256u : 0u) | (wr_res ? 512u : 0u);
        for (unsigned k = 0; k < 8; ++k) {
            const bool need = !st.dead_after(idx[k], idx[8]);
            if (need) {
                const bool is_row_scalar = (k == 0 || k == 3 || k == 4 || k == 5);
                if (is_row_scalar) {
                    if (!st.is_f32(idx[k])) return false;
                } else {
                    if (st.slots[idx[k]].dtype != dt) return false;
                }
                sids[5 + k] = idx[k];
                flags |= (1u << k);
            }
        }
        BufBinding bs[15];
        if (!resolve_slot_bindings(st.slots, sids, 15, bs)) return false;

        if (has_res && !wr_res) st.elide_if_dead(res_sum_slot, idx[8]);
        for (unsigned k = 0; k < 8; ++k) {
            if ((flags & (1u << k)) == 0u) st.elide_if_dead(idx[k], idx[8]);
        }
        (void)start_slot;

        const bool vec_align =
            ((cols & 3ULL) == 0) &&
            is_aligned16(bs[0].offset) && is_aligned16(bs[2].offset) &&
            is_aligned16(bs[3].offset) && is_aligned16(bs[4].offset) &&
            ((flags & 2u) == 0u || is_aligned16(bs[6].offset)) &&
            ((flags & 4u) == 0u || is_aligned16(bs[7].offset)) &&
            ((flags & 64u) == 0u || is_aligned16(bs[11].offset)) &&
            ((flags & 128u) == 0u || is_aligned16(bs[12].offset)) &&
            (!has_res || is_aligned16(bs[13].offset)) &&
            (!wr_res || is_aligned16(bs[14].offset));

        NormParams lp{rows, cols, flags, 0u};
        if (vec_align && cols <= 256) {
            add_compute_grid(plan, pso_layernorm_fwd_warp, bs, 15, &lp, sizeof(lp), 15,
                             MTLSizeMake(static_cast<NSUInteger>((rows + 3ULL) >> 2), 1, 1),
                             MTLSizeMake(32, 4, 1));
        } else if (vec_align && cols <= 2048) {
            add_compute_grid(plan, pso_layernorm_fwd_block, bs, 15, &lp, sizeof(lp), 15,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        } else {
            add_compute_grid(plan, pso_layernorm_fwd, bs, 15, &lp, sizeof(lp), 15,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        }
        return true;
    }

    bool match_layernorm_body(const MetalScheduleState &st, uint64_t pos, uint64_t ext_start,
                              uint64_t expected_x, bool check_x, uint64_t idx[9],
                              uint64_t &x_slot, uint64_t &rows, uint64_t &cols) const {
        if (pos >= st.count) return false;
        const auto &s0 = st.slots[pos].spec;
        if (s0.op != HE_MEAN || s0.inner != 1 || s0.cols == 0 || s0.count == 0) return false;
        rows = s0.count;
        cols = s0.cols;
        const uint64_t total = rows * cols;
        x_slot = st.eff_a[pos];
        if (check_x && x_slot != expected_x) return false;

        idx[0] = pos;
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

        if (!is_col_bcast_2d(s1, HE_SUB, rows, cols) || st.eff_a[idx[1]] != x_slot ||
            st.eff_b[idx[1]] != idx[0]) return false;
        if (!is_flat_op(s2, HE_SQUARE, total) || st.eff_a[idx[2]] != idx[1]) return false;
        if (s3.op != HE_MEAN || st.eff_a[idx[3]] != idx[2] || s3.count != rows ||
            s3.cols != cols || s3.inner != 1) return false;
        if (!is_right_scalar_op(s4, HE_ADD, rows) || st.eff_a[idx[4]] != idx[3] ||
            !st.is_external(st.eff_b[idx[4]], ext_start)) return false;
        if (!is_flat_op(s5, HE_SQRT, rows) || st.eff_a[idx[5]] != idx[4]) return false;
        if (!is_col_bcast_2d(s6, HE_DIV, rows, cols) || st.eff_a[idx[6]] != idx[1] ||
            st.eff_b[idx[6]] != idx[5]) return false;
        if (!is_row_bcast_2d(s7, HE_MUL, rows, cols, true) || st.eff_a[idx[7]] != idx[6] ||
            !st.is_external(st.eff_b[idx[7]], ext_start)) return false;
        if (!is_row_bcast_2d(s8, HE_ADD, rows, cols, true) || st.eff_a[idx[8]] != idx[7] ||
            !st.is_external(st.eff_b[idx[8]], ext_start)) return false;
        return true;
    }

    bool try_fuse_residual_layernorm_fwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &sa = st.slots[i].spec;
        if (!is_flat_op(sa, HE_ADD, sa.count)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        uint64_t idx[9], x_mid = 0, rows = 0, cols = 0;
        if (!match_layernorm_body(st, n1, i, i, true, idx, x_mid, rows, cols)) return false;
        if (rows * cols != sa.count) return false;
        if (!emit_layernorm_fwd_common(plan, st, i, st.eff_a[i], st.eff_b[i], true, i,
                                       idx, rows, cols)) {
            return false;
        }
        i = idx[8] + 1;
        return true;
    }

    bool try_fuse_layernorm_fwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        uint64_t idx[9], x_slot = 0, rows = 0, cols = 0;
        if (!match_layernorm_body(st, i, i, 0, false, idx, x_slot, rows, cols)) return false;
        if (!emit_layernorm_fwd_common(plan, st, i, x_slot, x_slot, false, i,
                                       idx, rows, cols)) {
            return false;
        }
        i = idx[8] + 1;
        return true;
    }

    bool try_fuse_layernorm_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.elide_dead || !st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_SUM || s0.count != s0.inner) return false;

        const uint64_t dy_slot = st.eff_a[i];
        if (!st.is_f32(dy_slot)) return false;
        const uint64_t total = st.slots[dy_slot].spec.count;
        std::vector<uint64_t> db_chain;
        uint64_t rows = 0;
        const uint64_t last_db = collect_leading_reduce_chain(st, i, HE_SUM, db_chain, rows, true);
        const uint64_t cols = st.slots[last_db].spec.count;
        if (rows < 2 || cols < 2 || rows * cols != total) return false;

        const uint64_t s_dn = st.next_op(last_db + 1);
        const uint64_t s_dyn = s_dn < st.count ? st.next_op(s_dn + 1) : st.count;
        if (s_dyn >= st.count || !st.is_f32(s_dn)) return false;
        if (!is_row_bcast_2d(st.slots[s_dn].spec, HE_MUL, rows, cols) || st.eff_a[s_dn] != dy_slot)
            return false;
        const uint64_t gamma_slot = st.eff_b[s_dn];
        if (!st.is_external(gamma_slot, i) || !st.is_f32(gamma_slot)) return false;

        uint64_t norm_slot = 0, last_dg = 0;
        std::vector<uint64_t> dg_chain;
        if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg))
            return false;

        uint64_t k[17];
        uint64_t cur = st.next_op(last_dg + 1);
        for (unsigned j = 0; j < 17; ++j) {
            if (cur >= st.count || !st.is_f32(cur)) return false;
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

        if (!is_col_bcast_2d(sp0, HE_DIV, rows, cols) || st.eff_a[k[0]] != s_dn) return false;
        const uint64_t dev_slot = st.eff_b[k[0]];
        if (!st.is_f32(dev_slot)) return false;
        if (!is_col_bcast_2d(sp1, HE_DIV, rows, cols) ||
            st.eff_a[k[1]] != norm_slot || st.eff_b[k[1]] != dev_slot) return false;
        if (!is_flat_op(sp2, HE_MUL, total) ||
            !((st.eff_a[k[2]] == s_dn && st.eff_b[k[2]] == k[1]) ||
              (st.eff_a[k[2]] == k[1] && st.eff_b[k[2]] == s_dn))) return false;
        if (!is_flat_op(sp3, HE_NEG, total) || st.eff_a[k[3]] != k[2]) return false;
        if (sp4.op != HE_SUM || st.eff_a[k[4]] != k[3] ||
            sp4.count != rows || sp4.cols != cols || sp4.inner != 1) return false;
        if (!is_flat_op(sp5, HE_ADD, rows) ||
            st.eff_a[k[5]] != dev_slot || st.eff_b[k[5]] != dev_slot) return false;
        if (!is_flat_op(sp6, HE_DIV, rows) ||
            st.eff_a[k[6]] != k[4] || st.eff_b[k[6]] != k[5]) return false;
        if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6]) return false;
        const uint64_t scale1_slot = st.eff_b[k[7]];
        if (!st.is_external(scale1_slot, i) || !st.is_f32(scale1_slot)) return false;
        if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
            sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) return false;
        if (!is_flat_op(sp9, HE_ADD, total) || st.eff_a[k[9]] != st.eff_b[k[9]]) return false;
        const uint64_t centered_slot = st.eff_a[k[9]];

        if (!is_col_bcast_2d(st.slots[norm_slot].spec, HE_DIV, rows, cols) ||
            st.eff_a[norm_slot] != centered_slot || st.eff_b[norm_slot] != dev_slot) return false;
        if (!is_flat_op(sp10, HE_MUL, total) ||
            !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
              (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) return false;
        if (!is_flat_op(sp11, HE_ADD, total) ||
            !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
              (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) return false;
        if (!is_flat_op(sp12, HE_NEG, total) || st.eff_a[k[12]] != k[11]) return false;
        if (sp13.op != HE_SUM || st.eff_a[k[13]] != k[12] ||
            sp13.count != rows || sp13.cols != cols || sp13.inner != 1) return false;
        if (!is_right_scalar_op(sp14, HE_MUL, rows) || st.eff_a[k[14]] != k[13]) return false;
        const uint64_t scale2_slot = st.eff_b[k[14]];
        if (!st.is_external(scale2_slot, i) || !st.is_f32(scale2_slot)) return false;
        if (sp15.op != HE_GATHER || sp15.rank != 2 || sp15.dims[0] != rows || sp15.dims[1] != cols ||
            sp15.left[0] != 1 || sp15.left[1] != 0 || st.eff_a[k[15]] != k[14]) return false;
        if (!is_flat_op(sp16, HE_ADD, total) ||
            !((st.eff_a[k[16]] == k[11] && st.eff_b[k[16]] == k[15]) ||
              (st.eff_a[k[16]] == k[15] && st.eff_b[k[16]] == k[11]))) return false;

        const uint64_t end_slot = k[16];
        for (size_t j = 0; j + 1 < db_chain.size(); ++j)
            if (!st.dead_after(db_chain[j], end_slot)) return false;
        for (size_t j = 0; j + 1 < dg_chain.size(); ++j)
            if (!st.dead_after(dg_chain[j], end_slot)) return false;
        if (!st.dead_after(s_dn, end_slot) || !st.dead_after(s_dyn, end_slot)) return false;
        for (unsigned j = 0; j < 16; ++j)
            if (!st.dead_after(k[j], end_slot)) return false;

        const uint64_t dgb_ids[4] = {dy_slot, norm_slot, last_dg, last_db};
        const uint64_t dx_ids[7] = {dy_slot, norm_slot, dev_slot, gamma_slot,
                                    scale1_slot, scale2_slot, k[16]};
        BufBinding bs_dgb[4], bs_dx[7];
        if (!resolve_slot_bindings(st.slots, dgb_ids, 4, bs_dgb) ||
            !resolve_slot_bindings(st.slots, dx_ids, 7, bs_dx)) {
            return false;
        }

        for (size_t j = 0; j + 1 < db_chain.size(); ++j) st.elided_slots[db_chain[j]] = 1;
        for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
        st.elided_slots[s_dn] = 1;
        st.elided_slots[s_dyn] = 1;
        for (unsigned j = 0; j < 16; ++j) st.elided_slots[k[j]] = 1;

        NormParams p_dgb{rows, cols, 1u, 0u};
        const bool dgb_vec4 = ((cols & 3ULL) == 0) &&
                              is_aligned16(bs_dgb[0].offset) && is_aligned16(bs_dgb[1].offset) &&
                              is_aligned16(bs_dgb[2].offset) && is_aligned16(bs_dgb[3].offset);
        if (dgb_vec4) {
            const uint64_t quads = cols >> 2;
            add_compute_grid(plan, pso_norm_bwd_dgb_vec4, bs_dgb, 4, &p_dgb, sizeof(p_dgb), 4,
                             MTLSizeMake(cap_grid((quads + 15ULL) >> 4), 1, 1),
                             MTLSizeMake(16, 16, 1));
        } else {
            add_compute_grid(plan, pso_norm_bwd_dgb, bs_dgb, 4, &p_dgb, sizeof(p_dgb), 4,
                             MTLSizeMake(cap_grid((cols + 15ULL) / 16ULL), 1, 1),
                             MTLSizeMake(16, 16, 1));
        }

        NormParams p_dx{rows, cols, 0u, 0u};
        const bool dx_vec4 = ((cols & 3ULL) == 0) &&
                             is_aligned16(bs_dx[0].offset) && is_aligned16(bs_dx[1].offset) &&
                             is_aligned16(bs_dx[3].offset) && is_aligned16(bs_dx[6].offset);
        if (dx_vec4 && cols <= 256) {
            add_compute_grid(plan, pso_layernorm_bwd_dx_warp, bs_dx, 7, &p_dx, sizeof(p_dx), 7,
                             MTLSizeMake(static_cast<NSUInteger>((rows + 3ULL) >> 2), 1, 1),
                             MTLSizeMake(32, 4, 1));
        } else if (dx_vec4 && cols <= 2048) {
            add_compute_grid(plan, pso_layernorm_bwd_dx_block, bs_dx, 7, &p_dx, sizeof(p_dx), 7,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        } else {
            add_compute_grid(plan, pso_layernorm_bwd_dx, bs_dx, 7, &p_dx, sizeof(p_dx), 7,
                             MTLSizeMake(cap_grid(rows), 1, 1), MTLSizeMake(kMetalTgSize, 1, 1));
        }
        i = end_slot + 1;
        return true;
    }

    // Shared emitter for RMSNorm forward and Residual + RMSNorm forward (F32 / F16 / BF16).
    bool emit_rmsnorm_fwd_common(CompiledMetalPlan &plan, MetalScheduleState &st,
                                 uint64_t x_slot, uint64_t res_slot,
                                 bool has_res, uint64_t res_sum_slot,
                                 const uint64_t idx[6], uint64_t rows, uint64_t cols) {
        const uint32_t dt = st.slots[x_slot].dtype;
        if (!is_native_vec_float(dt)) return false;
        const uint64_t eps_slot = st.eff_b[idx[2]];
        const uint64_t scale_slot = st.eff_b[idx[5]];
        if (!st.is_f32(eps_slot) || st.slots[scale_slot].dtype != dt ||
            st.slots[idx[5]].dtype != dt) {
            return false;
        }
        if (has_res && (st.slots[res_slot].dtype != dt || st.slots[res_sum_slot].dtype != dt)) {
            return false;
        }

        const bool wr_res = has_res && !st.dead_after(res_sum_slot, idx[5]);
        uint64_t sids[11] = {
            x_slot, eps_slot, scale_slot, idx[5],
            idx[5], idx[5], idx[5], idx[5], idx[5],
            has_res ? res_slot : x_slot, wr_res ? res_sum_slot : idx[5]};
        uint32_t flags = (dt << 16) | (has_res ? 256u : 0u) | (wr_res ? 512u : 0u);
        for (unsigned k = 0; k < 5; ++k) {
            const bool need = !st.dead_after(idx[k], idx[5]);
            if (need) {
                const bool is_row_scalar = (k == 1 || k == 2 || k == 3);
                if (is_row_scalar) {
                    if (!st.is_f32(idx[k])) return false;
                } else {
                    if (st.slots[idx[k]].dtype != dt) return false;
                }
                sids[4 + k] = idx[k];
                flags |= (1u << k);
            }
        }
        BufBinding bs[11];
        if (!resolve_slot_bindings(st.slots, sids, 11, bs)) return false;

        if (has_res && !wr_res) st.elide_if_dead(res_sum_slot, idx[5]);
        for (unsigned k = 0; k < 5; ++k) {
            if ((flags & (1u << k)) == 0u) st.elide_if_dead(idx[k], idx[5]);
        }

        const bool vec_align =
            ((cols & 3ULL) == 0) &&
            is_aligned16(bs[0].offset) && is_aligned16(bs[2].offset) && is_aligned16(bs[3].offset) &&
            ((flags & 1u) == 0u || is_aligned16(bs[4].offset)) &&
            ((flags & 16u) == 0u || is_aligned16(bs[8].offset)) &&
            (!has_res || is_aligned16(bs[9].offset)) &&
            (!wr_res || is_aligned16(bs[10].offset));

        NormParams rp{rows, cols, flags, 0u};
        if (vec_align && cols <= 256) {
            add_compute_grid(plan, pso_rmsnorm_fwd_warp, bs, 11, &rp, sizeof(rp), 11,
                             MTLSizeMake(static_cast<NSUInteger>((rows + 3ULL) >> 2), 1, 1),
                             MTLSizeMake(32, 4, 1));
        } else if (vec_align && cols <= 2048) {
            add_compute_grid(plan, pso_rmsnorm_fwd_block, bs, 11, &rp, sizeof(rp), 11,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        } else {
            add_compute_grid(plan, pso_rmsnorm_fwd, bs, 11, &rp, sizeof(rp), 11,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        }
        return true;
    }

    bool match_rmsnorm_body(const MetalScheduleState &st, uint64_t pos, uint64_t ext_start,
                            uint64_t expected_x, bool check_x, uint64_t idx[6],
                            uint64_t &x_slot, uint64_t &rows, uint64_t &cols) const {
        if (pos >= st.count) return false;
        const auto &s0 = st.slots[pos].spec;
        if (!is_flat_op(s0, HE_SQUARE, s0.count)) return false;
        x_slot = st.eff_a[pos];
        if (check_x && x_slot != expected_x) return false;
        const uint64_t total = s0.count;

        idx[0] = pos;
        for (unsigned k = 1; k < 6; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count) return false;
        }
        const auto &s1 = st.slots[idx[1]].spec;
        const auto &s2 = st.slots[idx[2]].spec;
        const auto &s3 = st.slots[idx[3]].spec;
        const auto &s4 = st.slots[idx[4]].spec;
        const auto &s5 = st.slots[idx[5]].spec;

        if (s1.op != HE_MEAN || st.eff_a[idx[1]] != idx[0] || s1.inner != 1 || s1.cols == 0 ||
            s1.count == 0 || s1.count * s1.cols != total) return false;
        rows = s1.count;
        cols = s1.cols;
        if (!is_right_scalar_op(s2, HE_ADD, rows) || st.eff_a[idx[2]] != idx[1] ||
            !st.is_external(st.eff_b[idx[2]], ext_start)) return false;
        if (!is_flat_op(s3, HE_RSQRT, rows) || st.eff_a[idx[3]] != idx[2]) return false;
        if (!is_col_bcast_2d(s4, HE_MUL, rows, cols) || st.eff_a[idx[4]] != x_slot ||
            st.eff_b[idx[4]] != idx[3]) return false;
        if (!is_row_bcast_2d(s5, HE_MUL, rows, cols, true) || st.eff_a[idx[5]] != idx[4] ||
            !st.is_external(st.eff_b[idx[5]], ext_start)) return false;
        return true;
    }

    bool try_fuse_residual_rmsnorm_fwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &sa = st.slots[i].spec;
        if (!is_flat_op(sa, HE_ADD, sa.count)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        uint64_t idx[6], x_mid = 0, rows = 0, cols = 0;
        if (!match_rmsnorm_body(st, n1, i, i, true, idx, x_mid, rows, cols)) return false;
        if (rows * cols != sa.count) return false;
        if (!emit_rmsnorm_fwd_common(plan, st, st.eff_a[i], st.eff_b[i], true, i,
                                     idx, rows, cols)) {
            return false;
        }
        i = idx[5] + 1;
        return true;
    }

    bool try_fuse_rmsnorm_fwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        uint64_t idx[6], x_slot = 0, rows = 0, cols = 0;
        if (!match_rmsnorm_body(st, i, i, 0, false, idx, x_slot, rows, cols)) return false;
        if (!emit_rmsnorm_fwd_common(plan, st, x_slot, x_slot, false, i,
                                     idx, rows, cols)) {
            return false;
        }
        i = idx[5] + 1;
        return true;
    }

    bool try_fuse_rmsnorm_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.elide_dead || !st.is_f32(i)) return false;
        const auto &s_dn = st.slots[i].spec;
        if (s_dn.op != HE_MUL || s_dn.rank != 2 || s_dn.left[0] != s_dn.dims[1] ||
            s_dn.left[1] != 1 || s_dn.right[0] != 0 || s_dn.right[1] != 1) {
            return false;
        }
        const uint64_t rows = s_dn.dims[0], cols = s_dn.dims[1], total = rows * cols;
        if (rows < 2 || cols < 2) return false;
        const uint64_t dy_slot = st.eff_a[i];
        const uint64_t scale_slot = st.eff_b[i];
        if (!st.is_f32(dy_slot) || !st.is_f32(scale_slot)) return false;

        const uint64_t s_dyn = st.next_op(i + 1);
        uint64_t norm_slot = 0, last_dg = 0;
        std::vector<uint64_t> dg_chain;
        if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg))
            return false;

        uint64_t k[12];
        uint64_t cur = st.next_op(last_dg + 1);
        for (unsigned j = 0; j < 12; ++j) {
            if (cur >= st.count || !st.is_f32(cur)) return false;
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

        if (!is_col_bcast_2d(sp0, HE_MUL, rows, cols) || st.eff_a[k[0]] != i) return false;
        const uint64_t inv_rms_slot = st.eff_b[k[0]];
        if (!st.is_f32(inv_rms_slot)) return false;
        if (!is_flat_op(sp1, HE_MUL, total)) return false;
        uint64_t x_slot = 0;
        if (st.eff_a[k[1]] == i) x_slot = st.eff_b[k[1]];
        else if (st.eff_b[k[1]] == i) x_slot = st.eff_a[k[1]];
        else return false;

        if (!is_col_bcast_2d(st.slots[norm_slot].spec, HE_MUL, rows, cols) ||
            st.eff_a[norm_slot] != x_slot || st.eff_b[norm_slot] != inv_rms_slot) return false;
        if (sp2.op != HE_SUM || st.eff_a[k[2]] != k[1] ||
            sp2.count != rows || sp2.cols != cols || sp2.inner != 1) return false;
        if (!is_flat_op(sp3, HE_SQUARE, rows) || st.eff_a[k[3]] != inv_rms_slot) return false;
        if (!is_flat_op(sp4, HE_MUL, rows) ||
            !((st.eff_a[k[4]] == k[3] && st.eff_b[k[4]] == inv_rms_slot) ||
              (st.eff_a[k[4]] == inv_rms_slot && st.eff_b[k[4]] == k[3]))) return false;
        if (!is_right_scalar_op(sp5, HE_MUL, rows) || st.eff_a[k[5]] != k[4]) return false;
        const uint64_t coeff1_slot = st.eff_b[k[5]];
        if (!st.is_external(coeff1_slot, i) || !st.is_f32(coeff1_slot)) return false;
        if (!is_flat_op(sp6, HE_MUL, rows) ||
            !((st.eff_a[k[6]] == k[2] && st.eff_b[k[6]] == k[5]) ||
              (st.eff_a[k[6]] == k[5] && st.eff_b[k[6]] == k[2]))) return false;
        if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6]) return false;
        const uint64_t coeff2_slot = st.eff_b[k[7]];
        if (!st.is_external(coeff2_slot, i) || !st.is_f32(coeff2_slot)) return false;
        if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
            sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) return false;
        if (!is_flat_op(sp9, HE_ADD, total) || st.eff_a[k[9]] != x_slot || st.eff_b[k[9]] != x_slot)
            return false;
        if (!is_flat_op(sp10, HE_MUL, total) ||
            !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
              (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) return false;
        if (!is_flat_op(sp11, HE_ADD, total) ||
            !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
              (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) return false;

        const uint64_t end_slot = k[11];
        for (size_t j = 0; j + 1 < dg_chain.size(); ++j)
            if (!st.dead_after(dg_chain[j], end_slot)) return false;
        if (!st.dead_after(i, end_slot) || !st.dead_after(s_dyn, end_slot)) return false;
        for (unsigned j = 0; j < 11; ++j)
            if (!st.dead_after(k[j], end_slot)) return false;

        const uint64_t dg_ids[4] = {dy_slot, norm_slot, last_dg, last_dg};
        const uint64_t dx_ids[7] = {dy_slot, norm_slot, inv_rms_slot, scale_slot,
                                    coeff1_slot, coeff2_slot, k[11]};
        BufBinding bs_dg[4], bs_dx[7];
        if (!resolve_slot_bindings(st.slots, dg_ids, 4, bs_dg) ||
            !resolve_slot_bindings(st.slots, dx_ids, 7, bs_dx)) {
            return false;
        }

        for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
        st.elided_slots[i] = 1;
        st.elided_slots[s_dyn] = 1;
        for (unsigned j = 0; j < 11; ++j) st.elided_slots[k[j]] = 1;

        NormParams p_norm{rows, cols, 0u, 0u};
        const bool dg_vec4 = ((cols & 3ULL) == 0) &&
                             is_aligned16(bs_dg[0].offset) && is_aligned16(bs_dg[1].offset) &&
                             is_aligned16(bs_dg[2].offset);
        if (dg_vec4) {
            const uint64_t quads = cols >> 2;
            add_compute_grid(plan, pso_norm_bwd_dgb_vec4, bs_dg, 4, &p_norm, sizeof(p_norm), 4,
                             MTLSizeMake(cap_grid((quads + 15ULL) >> 4), 1, 1),
                             MTLSizeMake(16, 16, 1));
        } else {
            add_compute_grid(plan, pso_norm_bwd_dgb, bs_dg, 4, &p_norm, sizeof(p_norm), 4,
                             MTLSizeMake(cap_grid((cols + 15ULL) / 16ULL), 1, 1),
                             MTLSizeMake(16, 16, 1));
        }

        const bool dx_vec4 = ((cols & 3ULL) == 0) &&
                             is_aligned16(bs_dx[0].offset) && is_aligned16(bs_dx[1].offset) &&
                             is_aligned16(bs_dx[3].offset) && is_aligned16(bs_dx[6].offset);
        if (dx_vec4 && cols <= 256) {
            add_compute_grid(plan, pso_rmsnorm_bwd_dx_warp, bs_dx, 7, &p_norm, sizeof(p_norm), 7,
                             MTLSizeMake(static_cast<NSUInteger>((rows + 3ULL) >> 2), 1, 1),
                             MTLSizeMake(32, 4, 1));
        } else if (dx_vec4 && cols <= 2048) {
            add_compute_grid(plan, pso_rmsnorm_bwd_dx_block, bs_dx, 7, &p_norm, sizeof(p_norm), 7,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        } else {
            add_compute_grid(plan, pso_rmsnorm_bwd_dx, bs_dx, 7, &p_norm, sizeof(p_norm), 7,
                             MTLSizeMake(cap_grid(rows), 1, 1), MTLSizeMake(kMetalTgSize, 1, 1));
        }
        i = end_slot + 1;
        return true;
    }

    void emit_softmax_fused_dispatch(CompiledMetalPlan &plan, const BufBinding bs[7],
                                     uint64_t rows, uint64_t cols, uint64_t mask_rows,
                                     uint32_t flags) {
        SoftmaxFusedParams sp{rows, cols, mask_rows, flags, 0u};
        const bool vec_ok =
            ((cols & 3ULL) == 0) &&
            is_aligned16(bs[0].offset) && is_aligned16(bs[3].offset) &&
            ((flags & 2u) == 0u || is_aligned16(bs[2].offset)) &&
            ((flags & 4u) == 0u || is_aligned16(bs[4].offset)) &&
            ((flags & 8u) == 0u || is_aligned16(bs[5].offset)) &&
            ((flags & 16u) == 0u || is_aligned16(bs[6].offset));
        if (vec_ok && cols <= 256) {
            add_compute_grid(plan, pso_softmax_fused_warp, bs, 7, &sp, sizeof(sp), 7,
                             MTLSizeMake(static_cast<NSUInteger>((rows + 3ULL) >> 2), 1, 1),
                             MTLSizeMake(32, 4, 1));
        } else if (vec_ok && cols <= 2048) {
            add_compute_grid(plan, pso_softmax_fused_block, bs, 7, &sp, sizeof(sp), 7,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        } else {
            add_compute_grid(plan, pso_softmax_fused, bs, 7, &sp, sizeof(sp), 7,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
        }
    }

    bool try_fuse_scale_mask_softmax(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_right_scalar_op(s0, HE_MUL, s0.count)) return false;
        const uint64_t x_slot = st.eff_a[i];
        const uint64_t scale_slot = st.eff_b[i];
        if (!st.is_f32(x_slot) || !st.is_f32(scale_slot)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !st.is_f32(n1)) return false;

        const auto &s1 = st.slots[n1].spec;
        bool has_mask = false;
        uint64_t mask_slot = 0, mask_rows = 1;
        uint64_t ls_slot = n1, exp_slot = 0;

        if (s1.op == HE_ADD && st.eff_a[n1] == i && s1.count == s0.count) {
            const uint64_t n2 = st.next_op(n1 + 1);
            const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
            if (n3 >= st.count || !st.is_f32(n2) || !st.is_f32(n3)) return false;
            const auto &s2 = st.slots[n2].spec;
            const auto &s3 = st.slots[n3].spec;
            if (s2.op != HE_LOG_SOFTMAX || st.eff_a[n2] != n1 || s2.inner != 1 ||
                !is_flat_op(s3, HE_EXP, s0.count) || st.eff_a[n3] != n2) {
                return false;
            }
            const uint64_t rows = s2.count / s2.cols;
            if (s1.rank == 2 && s1.left[0] == s1.dims[1] && s1.left[1] == 1 &&
                s1.right[0] == 0 && s1.right[1] == 1 && s1.dims[1] % s2.cols == 0) {
                mask_rows = s1.dims[1] / s2.cols;
            } else if (is_flat_op(s1, HE_ADD, s0.count)) {
                mask_rows = rows;
            } else {
                return false;
            }
            has_mask = true;
            mask_slot = st.eff_b[n1];
            if (!st.is_external(mask_slot, i) || !st.is_f32(mask_slot)) return false;
            ls_slot = n2;
            exp_slot = n3;
        } else if (s1.op == HE_LOG_SOFTMAX && st.eff_a[n1] == i && s1.inner == 1) {
            const uint64_t n2 = st.next_op(n1 + 1);
            if (n2 >= st.count || !st.is_f32(n2) ||
                !is_flat_op(st.slots[n2].spec, HE_EXP, s0.count) || st.eff_a[n2] != n1) {
                return false;
            }
            ls_slot = n1;
            exp_slot = n2;
        } else {
            return false;
        }

        const auto &ls = st.slots[ls_slot].spec;
        const uint64_t cols = ls.cols;
        const uint64_t rows = ls.count / cols;

        const bool write_scaled = !st.dead_after(i, exp_slot);
        const bool write_masked = has_mask && !st.dead_after(n1, exp_slot);
        const bool write_log = !st.dead_after(ls_slot, exp_slot);

        const uint64_t sids[7] = {
            x_slot, scale_slot, has_mask ? mask_slot : x_slot, exp_slot,
            write_scaled ? i : exp_slot, write_masked ? n1 : exp_slot,
            write_log ? ls_slot : exp_slot};
        BufBinding bs[7];
        if (!resolve_slot_bindings(st.slots, sids, 7, bs)) return false;

        if (!write_scaled) st.elide_if_dead(i, exp_slot);
        if (has_mask && !write_masked) st.elide_if_dead(n1, exp_slot);
        if (!write_log) st.elide_if_dead(ls_slot, exp_slot);

        uint32_t flags = 1u;
        if (has_mask) flags |= 2u;
        if (write_scaled) flags |= 4u;
        if (write_masked) flags |= 8u;
        if (write_log) flags |= 16u;

        emit_softmax_fused_dispatch(plan, bs, rows, cols, mask_rows, flags);
        i = exp_slot + 1;
        return true;
    }

    bool try_fuse_cross_entropy_rows(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_LOG_SOFTMAX || s0.inner != 1 || s0.cols == 0) return false;
        const uint64_t n1 = st.next_op(i + 1);
        const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
        const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
        if (n3 >= st.count || !st.is_f32(n1) || !st.is_f32(n2) || !st.is_f32(n3)) return false;
        const auto &s1 = st.slots[n1].spec;
        const auto &s2 = st.slots[n2].spec;
        const auto &s3 = st.slots[n3].spec;
        const uint64_t rows = s0.count / s0.cols;
        if (!is_flat_op(s1, HE_MUL, s0.count)) return false;
        uint64_t tgt_slot = 0;
        if (st.eff_a[n1] == i && st.eff_b[n1] != i) tgt_slot = st.eff_b[n1];
        else if (st.eff_b[n1] == i && st.eff_a[n1] != i) tgt_slot = st.eff_a[n1];
        else return false;
        if (!st.is_f32(tgt_slot)) return false;
        if (s2.op != HE_SUM || st.eff_a[n2] != n1 || s2.cols != s0.cols ||
            s2.inner != 1 || s2.count != rows) return false;
        if (!is_flat_op(s3, HE_NEG, rows) || st.eff_a[n3] != n2) return false;
        if (!st.dead_after(n1, n3) || !st.dead_after(n2, n3)) return false;
        const uint64_t x_slot = st.eff_a[i];
        if (!st.is_f32(x_slot)) return false;
        const bool write_lp = !st.dead_after(i, n3);
        const uint64_t sids[4] = {x_slot, tgt_slot, write_lp ? i : n3, n3};
        BufBinding bs[4];
        if (!resolve_slot_bindings(st.slots, sids, 4, bs)) return false;
        st.elide_if_dead(n1, n3);
        st.elide_if_dead(n2, n3);
        if (!write_lp) st.elide_if_dead(i, n3);
        CrossEntropyRowsParams cp{rows, s0.cols, write_lp ? 1u : 0u, 0u};
        add_compute_grid(plan, pso_cross_entropy_rows, bs, 4, &cp, sizeof(cp), 4,
                         MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                         MTLSizeMake(kMetalTgSize, 1, 1));
        i = n3 + 1;
        return true;
    }

    bool try_fuse_softmax(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.is_f32(i)) return false;
        const auto &s = st.slots[i].spec;
        if (s.op != HE_LOG_SOFTMAX || s.inner != 1) return false;
        const uint64_t x_slot = st.eff_a[i];
        if (!st.is_f32(x_slot)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !st.is_f32(n1) ||
            !is_flat_op(st.slots[n1].spec, HE_EXP, s.count) || st.eff_a[n1] != i) {
            return false;
        }
        const uint64_t cols = s.cols;
        const uint64_t rows = s.count / cols;
        const bool write_log = !st.dead_after(i, n1);

        const uint64_t sids[7] = {x_slot, x_slot, x_slot, n1, n1, n1, write_log ? i : n1};
        BufBinding bs[7];
        if (!resolve_slot_bindings(st.slots, sids, 7, bs)) return false;
        if (!write_log) st.elide_if_dead(i, n1);

        emit_softmax_fused_dispatch(plan, bs, rows, cols, 1ULL, write_log ? 16u : 0u);
        i = n1 + 1;
        return true;
    }

    bool try_fuse_softmax_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training || !st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!is_flat_op(s0, HE_MUL, n)) return false;

        const uint64_t n1 = st.next_op(i + 1);
        const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
        const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
        if (n3 >= st.count || !st.is_f32(n1) || !st.is_f32(n2) || !st.is_f32(n3)) return false;

        const auto &s1 = st.slots[n1].spec;
        const auto &s2 = st.slots[n2].spec;
        const auto &s3 = st.slots[n3].spec;
        if (s1.op != HE_SUM || st.eff_a[n1] != i || s1.inner != 1 || s1.cols == 0 ||
            s1.count == 0 || s1.count * s1.cols != n) {
            return false;
        }
        const uint64_t rows = s1.count, cols = s1.cols;
        const uint64_t s2a = st.eff_a[n2], s2b = st.eff_b[n2];
        if (!is_col_bcast_2d(s2, HE_MUL, rows, cols) || s2b != n1) return false;

        uint64_t dp_slot = 0, probs_slot = s2a;
        if (st.eff_a[i] == probs_slot) dp_slot = st.eff_b[i];
        else if (st.eff_b[i] == probs_slot) dp_slot = st.eff_a[i];
        else return false;
        if (!st.is_f32(dp_slot) || !st.is_f32(probs_slot)) return false;

        if (!is_flat_op(s3, HE_SUB, n) || st.eff_a[n3] != i || st.eff_b[n3] != n2)
            return false;

        uint64_t end_slot = n3;
        bool has_scale = false;
        uint64_t scale_slot = 0;
        const uint64_t n4 = st.next_op(n3 + 1);
        if (n4 < st.count && st.is_f32(n4) && is_right_scalar_op(st.slots[n4].spec, HE_MUL, n) &&
            st.eff_a[n4] == n3 && st.is_external(st.eff_b[n4], i) &&
            st.is_f32(st.eff_b[n4]) && st.dead_after(n3, n4)) {
            has_scale = true;
            scale_slot = st.eff_b[n4];
            end_slot = n4;
        }
        if (!st.dead_after(i, end_slot) || !st.dead_after(n1, end_slot) ||
            !st.dead_after(n2, end_slot)) {
            return false;
        }

        const uint64_t sids[4] = {
            dp_slot, probs_slot, has_scale ? scale_slot : dp_slot, end_slot};
        BufBinding bs[4];
        if (!resolve_slot_bindings(st.slots, sids, 4, bs)) return false;

        st.elided_slots[i] = 1;
        st.elided_slots[n1] = 1;
        st.elided_slots[n2] = 1;
        if (has_scale) st.elided_slots[n3] = 1;

        SoftmaxBwdParams sp{rows, cols, has_scale ? 1u : 0u, 0u};
        const bool warp_ok = ((cols & 3ULL) == 0) && cols <= 256 &&
                             is_aligned16(bs[0].offset) && is_aligned16(bs[1].offset) &&
                             is_aligned16(bs[3].offset);
        if (warp_ok) {
            add_compute_grid(plan, pso_softmax_bwd_warp, bs, 4, &sp, sizeof(sp), 4,
                             MTLSizeMake(static_cast<NSUInteger>((rows + 3ULL) >> 2), 1, 1),
                             MTLSizeMake(32, 4, 1));
        } else {
            add_compute_grid(plan, pso_softmax_bwd, bs, 4, &sp, sizeof(sp), 4,
                             MTLSizeMake(cap_grid(rows), 1, 1), MTLSizeMake(kMetalTgSize, 1, 1));
        }
        i = end_slot + 1;
        return true;
    }

    // Fused matmul patterns:
    //   A) sum_b(A[b]^T @ B[b]) == flat(A)^T @ flat(B)
    //   B) transpose(opA(A) @ opB(B)) == (!opB)(B) @ (!opA)(A)
    //   C) matmul [+ RowBias] [+ ReLU / GELU / SiLU] in ONE simdgroup_matrix kernel!
    bool try_fuse_matmul(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_MATMUL) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count) return false;

        uint64_t a_slot = st.eff_a[i], b_slot = st.eff_b[i];
        bool trans_a = false, trans_b = false;
        if (st.elide_transpose[a_slot]) { trans_a = true; a_slot = st.eff_a[a_slot]; }
        if (st.elide_transpose[b_slot]) { trans_b = true; b_slot = st.eff_a[b_slot]; }

        const uint64_t m = s0.rows, n = s0.cols, k = s0.inner;
        const uint64_t batches = s0.count / (m * n);
        const BatchLayout layout = (batches == 1) ? BatchLayout::Paired : batch_layout(s0);
        const auto &s1 = st.slots[n1].spec;

        // Pattern A: sum_b(A[b]^T @ B[b]) -> single GEMM with K = batches * k.
        if (batches > 1 && trans_a && !trans_b && layout == BatchLayout::Paired &&
            s1.op == HE_SUM && st.eff_a[n1] == i &&
            s1.count == m * n && s1.cols == batches && s1.inner == m * n &&
            st.slots[i].dtype == st.slots[n1].dtype && st.dead_after(i, n1)) {
            HemeSpec flat_s = s0;
            flat_s.rows = m;
            flat_s.cols = n;
            flat_s.inner = batches * k;
            flat_s.count = m * n;
            flat_s.rank = 0;
            if (emit_matmul_ex(plan, m, n, batches * k, 1, BatchLayout::Paired, flat_s,
                               st.slots[a_slot], st.slots[b_slot], st.slots[n1],
                               nullptr, kEpiNone, true, false) == HE_OK) {
                st.elided_slots[i] = 1;
                i = n1 + 1;
                return true;
            }
        }

        // Pattern B: transpose(opA(A) @ opB(B)) -> (!opB)(B) @ (!opA)(A).
        uint64_t tb = 0, tr = 0, tc = 0;
        if (match_transpose_spec(s1, tb, tr, tc) && st.eff_a[n1] == i &&
            tb == batches && tr == n && tc == m &&
            (batches == 1 || layout == BatchLayout::Paired) &&
            st.slots[i].dtype == st.slots[n1].dtype && st.dead_after(i, n1)) {
            HemeSpec swap_s = s0;
            swap_s.rows = n;
            swap_s.cols = m;
            swap_s.inner = k;
            if (emit_matmul_ex(plan, n, m, k, batches, layout, swap_s,
                               st.slots[b_slot], st.slots[a_slot], st.slots[n1],
                               nullptr, kEpiNone, !trans_b, !trans_a) == HE_OK) {
                st.elided_slots[i] = 1;
                i = n1 + 1;
                return true;
            }
        }

        // Pattern C: matmul [+ RowBias] [+ ReLU / GELU / SiLU] ONLY in the skinny GEMV regime
        // (M <= 8, !trans_a, K >= 16) where gemv_sg_kernel beats MPS. For M > 8, MPS (3.2 TFLOP/s)
        // + broadcast2d_unary_vec4_fc_kernel beats custom simdgroup_matrix GEMM by 3-5x!
        if (!has_simdgroup_matrix || trans_a || k < 16 || is_metal_int_dtype(st.slots[i].dtype)) return false;
        const bool regular_batch =
            (batches == 1) ||
            (!trans_a && layout == BatchLayout::SharedRight && batches <= UINT32_MAX / m) ||
            (layout == BatchLayout::Paired);
        const uint64_t eff_m =
            (batches > 1 && !trans_a && layout == BatchLayout::SharedRight) ? (batches * m) : m;
        const uint64_t eff_b =
            (batches > 1 && !trans_a && layout == BatchLayout::SharedRight) ? 1ULL : batches;
        if (!regular_batch || eff_m > 8 || n > UINT32_MAX ||
            k > UINT32_MAX || eff_b > UINT32_MAX) {
            return false;
        }

        const uint32_t out_dt = st.slots[i].dtype;
        // C1: matmul + RowBias [+ ReLU/GELU/SiLU]
        if (is_row_bcast_2d(s1, HE_ADD, batches * m, n, true) && st.eff_a[n1] == i &&
            st.is_external(st.eff_b[n1], i) &&
            st.slots[n1].dtype == out_dt && st.slots[st.eff_b[n1]].dtype == out_dt &&
            st.dead_after(i, n1)) {
            const uint64_t bias_slot = st.eff_b[n1];
            uint64_t end_slot = n1;
            uint32_t epi = kEpiBias;
            const uint64_t n2 = st.next_op(n1 + 1);
            if (n2 < st.count && st.eff_a[n2] == n1 &&
                st.slots[n2].spec.rank == 0 && st.slots[n2].spec.count == s0.count &&
                st.slots[n2].dtype == out_dt &&
                st.dead_after(i, n2) && st.dead_after(n1, n2)) {
                const uint64_t op2 = st.slots[n2].spec.op;
                if (op2 == HE_RELU)      { epi = kEpiReluBias; end_slot = n2; }
                else if (op2 == HE_GELU) { epi = kEpiGeluBias; end_slot = n2; }
                else if (op2 == HE_SILU) { epi = kEpiSiluBias; end_slot = n2; }
            }
            if (emit_matmul_ex(plan, m, n, k, batches, layout, s0,
                               st.slots[a_slot], st.slots[b_slot], st.slots[end_slot],
                               &st.slots[bias_slot], epi, trans_a, trans_b) == HE_OK) {
                st.elided_slots[i] = 1;
                if (end_slot != n1) st.elided_slots[n1] = 1;
                i = end_slot + 1;
                return true;
            }
        }

        // C2: matmul + ReLU/GELU/SiLU (no bias)
        if (s1.rank == 0 && s1.count == s0.count && st.eff_a[n1] == i &&
            st.slots[n1].dtype == out_dt && st.dead_after(i, n1)) {
            uint32_t epi = kEpiNone;
            if (s1.op == HE_RELU)      epi = kEpiRelu;
            else if (s1.op == HE_GELU) epi = kEpiGelu;
            else if (s1.op == HE_SILU) epi = kEpiSilu;
            if (epi != kEpiNone) {
                if (emit_matmul_ex(plan, m, n, k, batches, layout, s0,
                                   st.slots[a_slot], st.slots[b_slot], st.slots[n1],
                                   nullptr, epi, trans_a, trans_b) == HE_OK) {
                    st.elided_slots[i] = 1;
                    i = n1 + 1;
                    return true;
                }
            }
        }
        return false;
    }

    bool try_fuse_swiglu(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        if (s0.rank != 0 || (s0.op != HE_SILU && s0.op != HE_GELU)) return false;
        const uint32_t dt = st.slots[i].dtype;
        if (!is_native_vec_float(dt) || st.slots[st.eff_a[i]].dtype != dt) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || st.slots[n1].dtype != dt) return false;
        const auto &s1 = st.slots[n1].spec;
        if (!is_flat_op(s1, HE_MUL, s0.count)) return false;
        uint64_t up_slot = 0;
        if (st.eff_a[n1] == i) up_slot = st.eff_b[n1];
        else if (st.eff_b[n1] == i) up_slot = st.eff_a[n1];
        else return false;
        if (!st.is_external(up_slot, i) || st.slots[up_slot].dtype != dt) return false;
        if (!st.dead_after(i, n1)) return false;

        const uint64_t sids[3] = {st.eff_a[i], up_slot, n1};
        BufBinding bs[3];
        if (!resolve_slot_bindings(st.slots, sids, 3, bs)) return false;
        if (!is_aligned16(bs[0].offset) || !is_aligned16(bs[1].offset) || !is_aligned16(bs[2].offset))
            return false;

        st.elided_slots[i] = 1;
        SwiGluParams sp{s0.count, (s0.op == HE_GELU) ? 1u : 0u, dt};
        add_compute_1d(plan, pso_swiglu_vec4, bs, 3, &sp, sizeof(sp), 3, (s0.count + 3ULL) >> 2);
        i = n1 + 1;
        return true;
    }

    bool try_fuse_bias_permute_0213(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        const uint32_t dt = st.slots[i].dtype;
        if (s0.op != HE_ADD || !is_native_vec_float(dt)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || st.slots[n1].dtype != dt) return false;
        uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        if (!match_permute_0213_spec(st.slots[n1].spec, d0, d1, d2, d3) || st.eff_a[n1] != i)
            return false;
        if ((d3 & 3ULL) != 0 || d0 * d1 > 65535ULL || d2 > UINT32_MAX || d3 > UINT32_MAX)
            return false;
        if (!is_row_bcast_2d(s0, HE_ADD, d0 * d2, d1 * d3, true)) return false;
        const uint64_t x_slot = st.eff_a[i], bias_slot = st.eff_b[i];
        if (st.slots[x_slot].dtype != dt || st.slots[bias_slot].dtype != dt) return false;

        const bool wr_bias = !st.dead_after(i, n1);
        const uint64_t sids[4] = {x_slot, bias_slot, wr_bias ? i : n1, n1};
        BufBinding bs[4];
        if (!resolve_slot_bindings(st.slots, sids, 4, bs)) return false;
        if (!is_aligned16(bs[0].offset) || !is_aligned16(bs[1].offset) ||
            !is_aligned16(bs[2].offset) || !is_aligned16(bs[3].offset)) {
            return false;
        }
        if (!wr_bias) st.elide_if_dead(i, n1);

        Permute0213Params pp{static_cast<uint32_t>(d0), static_cast<uint32_t>(d1),
                             static_cast<uint32_t>(d2), static_cast<uint32_t>(d3),
                             dt, 1u | (wr_bias ? 2u : 0u)};
        const uint64_t q3 = d3 >> 2;
        add_compute_grid(plan, pso_permute_0213_vec4, bs, 4, &pp, sizeof(pp), 4,
                         MTLSizeMake(static_cast<NSUInteger>((q3 + 15ULL) >> 4),
                                     static_cast<NSUInteger>((d2 + 15ULL) >> 4),
                                     static_cast<NSUInteger>(d0 * d1)),
                         MTLSizeMake(16, 16, 1));
        i = n1 + 1;
        return true;
    }

    bool try_fuse_mse_fwd_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training || !st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!is_flat_op(s0, HE_SUB, n) || n < 2) return false;
        const uint64_t y_slot = st.eff_a[i], tgt_slot = st.eff_b[i];
        if (!st.is_f32(y_slot) || !st.is_f32(tgt_slot)) return false;

        uint64_t k[7];
        k[0] = i;
        for (unsigned j = 1; j < 7; ++j) {
            k[j] = st.next_op(k[j - 1] + 1);
            if (k[j] >= st.count || !st.is_f32(k[j])) return false;
        }
        const auto &s1 = st.slots[k[1]].spec;
        const auto &s2 = st.slots[k[2]].spec;
        const auto &s3 = st.slots[k[3]].spec;
        const auto &s4 = st.slots[k[4]].spec;
        const auto &s5 = st.slots[k[5]].spec;
        const auto &s6 = st.slots[k[6]].spec;

        if (!is_flat_op(s1, HE_SQUARE, n) || st.eff_a[k[1]] != k[0]) return false;
        if (s2.op != HE_MEAN || st.eff_a[k[2]] != k[1] || s2.count != 1 ||
            s2.cols != n || s2.inner != 1) return false;
        if (!is_flat_op(s3, HE_MUL, 1) ||
            !st.is_external(st.eff_a[k[3]], i) || !st.is_external(st.eff_b[k[3]], i) ||
            !st.is_f32(st.eff_a[k[3]]) || !st.is_f32(st.eff_b[k[3]])) return false;
        if (s4.op != HE_GATHER || s4.rank != 1 || s4.left[0] != 0 ||
            st.eff_a[k[4]] != k[3] || s4.count != n) return false;
        if (!is_flat_op(s5, HE_ADD, n) || st.eff_a[k[5]] != k[0] || st.eff_b[k[5]] != k[0])
            return false;
        if (!is_flat_op(s6, HE_MUL, n) ||
            !((st.eff_a[k[6]] == k[4] && st.eff_b[k[6]] == k[5]) ||
              (st.eff_a[k[6]] == k[5] && st.eff_b[k[6]] == k[4]))) return false;

        const uint64_t end_slot = k[6];
        if (!st.dead_after(k[0], end_slot) || !st.dead_after(k[1], end_slot) ||
            !st.dead_after(k[3], end_slot) || !st.dead_after(k[4], end_slot) ||
            !st.dead_after(k[5], end_slot)) {
            return false;
        }

        const uint64_t sids[6] = {y_slot, tgt_slot, st.eff_a[k[3]], st.eff_b[k[3]], k[2], k[6]};
        BufBinding bs[6];
        if (!resolve_slot_bindings(st.slots, sids, 6, bs)) return false;

        st.elided_slots[k[0]] = 1;
        st.elided_slots[k[1]] = 1;
        st.elided_slots[k[3]] = 1;
        st.elided_slots[k[4]] = 1;
        st.elided_slots[k[5]] = 1;

        if (n <= 16384) {
            const uint64_t vec_ok =
                (is_aligned16(bs[0].offset) && is_aligned16(bs[1].offset) &&
                 is_aligned16(bs[5].offset)) ? 1ULL : 0ULL;
            MseParams mp{n, vec_ok};
            add_compute_grid(plan, pso_mse_fwd_bwd, bs, 6, &mp, sizeof(mp), 6,
                             MTLSizeMake(1, 1, 1), MTLSizeMake(kMetalTgSize, 1, 1));
        } else {
            uint64_t parts = (n + 2047ULL) / 2048ULL;
            if (parts > kMaxReduceParts) parts = kMaxReduceParts;
            MseParams mp{n, parts};
            BufBinding b1[6] = {bs[0], bs[1], bs[2], bs[3],
                                {reduce_scratch_buf, 0, 4}, bs[5]};
            add_compute_grid(plan, pso_mse_fwd_bwd_part, b1, 6, &mp, sizeof(mp), 6,
                             MTLSizeMake(static_cast<NSUInteger>(parts), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
            ReducePartParams rp{1ULL, n, parts, 1ULL};
            BufBinding b2[2] = {{reduce_scratch_buf, 0, 0}, {bs[4].buf, bs[4].offset, 1}};
            add_compute_grid(plan, pso_reduce_finish, b2, 2, &rp, sizeof(rp), 2,
                             MTLSizeMake(1, 1, 1), MTLSizeMake(kMetalTgSize, 1, 1));
        }
        i = end_slot + 1;
        return true;
    }

    bool try_fuse_relu_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_op(s0, HE_POSITIVE, s0.count)) return false;
        const uint64_t act_slot = st.eff_a[i];
        if (!st.is_f32(act_slot)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !st.is_f32(n1)) return false;
        const auto &s1 = st.slots[n1].spec;
        if (!is_flat_op(s1, HE_MUL, s0.count)) return false;
        uint64_t dy_slot = 0;
        if (st.eff_a[n1] == i) dy_slot = st.eff_b[n1];
        else if (st.eff_b[n1] == i) dy_slot = st.eff_a[n1];
        else return false;
        if (!st.is_external(dy_slot, i) || !st.is_f32(dy_slot)) return false;

        const bool wr_mask = !st.dead_after(i, n1);
        const uint64_t sids[4] = {dy_slot, act_slot, wr_mask ? i : n1, n1};
        BufBinding bs[4];
        if (!resolve_slot_bindings(st.slots, sids, 4, bs)) return false;
        if (!wr_mask) st.elide_if_dead(i, n1);

        const bool vec_ok = is_aligned16(bs[0].offset) && is_aligned16(bs[1].offset) &&
                            is_aligned16(bs[3].offset) && (!wr_mask || is_aligned16(bs[2].offset));
        OptStepParams op{s0.count, (wr_mask ? 1u : 0u) | (vec_ok ? 2u : 0u), 0u};
        add_compute_1d(plan, pso_relu_bwd_vec4, bs, 4, &op, sizeof(op), 4, (s0.count + 3ULL) >> 2);
        i = n1 + 1;
        return true;
    }

    // Metal 3 Tier-2 multi-tensor Adam / AdamW (fuses powers + up to 16 tensors into ONE dispatch!).
    bool try_fuse_adam_multi(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training || !has_gpu_addr || !pso_adam_multi_step) return false;
        uint64_t cur = i;
        uint64_t p_idx[4]{};
        const bool has_powers = match_adam_powers(st, cur, p_idx);
        if (has_powers) {
            if (p_idx[0] == st.eff_a[p_idx[0]] || p_idx[2] == st.eff_a[p_idx[2]]) return false;
            cur = st.next_op(p_idx[3] + 1);
        }

        std::vector<AdamMatch> matches;
        matches.reserve(kMaxMultiOptBatch);
        while (matches.size() < kMaxMultiOptBatch && cur < st.count) {
            AdamMatch m;
            if (!match_adam_step_at(st, cur, m)) break;
            if (!st.is_external(m.grad, i) || !st.is_external(m.m_in, i) ||
                !st.is_external(m.v_in, i) || !st.is_external(m.w_in, i) ||
                !st.is_external(m.a1, i) || !st.is_external(m.a2, i) ||
                !st.is_external(m.b1, i) || !st.is_external(m.b2, i) ||
                !st.is_external(m.eps, i) || !st.is_external(m.lr, i) ||
                (m.has_wd && !st.is_external(m.wd, i))) {
                break;
            }
            if (has_powers) {
                if (m.b1 != st.eff_b[p_idx[0]] || m.b2 != st.eff_b[p_idx[2]] ||
                    m.c1 != p_idx[1] || m.c2 != p_idx[3]) {
                    break;
                }
            } else {
                if (!st.is_external(m.c1, i) || !st.is_external(m.c2, i)) break;
            }
            if (!matches.empty()) {
                const auto &m0 = matches[0];
                if (m.a1 != m0.a1 || m.a2 != m0.a2 || m.b1 != m0.b1 || m.b2 != m0.b2 ||
                    m.c1 != m0.c1 || m.c2 != m0.c2 || m.eps != m0.eps || m.lr != m0.lr ||
                    m.has_wd != m0.has_wd || (m.has_wd && m.wd != m0.wd)) {
                    break;
                }
            }
            matches.push_back(m);
            cur = st.next_op(m.end_pos + 1);
        }
        if (matches.empty() || (!has_powers && matches.size() < 2)) return false;

        AdamMultiParamsMetal batch{};
        batch.count = static_cast<uint32_t>(matches.size());
        batch.has_powers = has_powers ? 1u : 0u;
        batch.has_wd = matches[0].has_wd ? 1u : 0u;

        auto bind_ro = [&](uint64_t sid, uint64_t &dst, NSUInteger *off = nullptr) -> bool {
            return resolve_gpu_addr(plan, st.slots[sid].raw(), false, dst, off);
        };
        auto bind_rw = [&](uint64_t sid, uint64_t &dst, NSUInteger *off = nullptr) -> bool {
            return resolve_gpu_addr(plan, st.slots[sid].raw(), true, dst, off);
        };

        if (has_powers) {
            if (!bind_ro(st.eff_a[p_idx[0]], batch.p1) ||
                !bind_ro(st.eff_b[p_idx[0]], batch.b1) ||
                !bind_ro(st.eff_a[p_idx[1]], batch.one) ||
                !bind_rw(p_idx[0], batch.p1_out) ||
                !bind_rw(p_idx[1], batch.c1_out) ||
                !bind_ro(st.eff_a[p_idx[2]], batch.p2) ||
                !bind_ro(st.eff_b[p_idx[2]], batch.b2) ||
                !bind_rw(p_idx[2], batch.p2_out) ||
                !bind_rw(p_idx[3], batch.c2_out)) {
                return false;
            }
            batch.c1_in = batch.c1_out;
            batch.c2_in = batch.c2_out;
        } else {
            if (!bind_ro(matches[0].b1, batch.b1) || !bind_ro(matches[0].b2, batch.b2) ||
                !bind_ro(matches[0].c1, batch.c1_in) || !bind_ro(matches[0].c2, batch.c2_in)) {
                return false;
            }
        }
        if (!bind_ro(matches[0].a1, batch.a1) || !bind_ro(matches[0].a2, batch.a2) ||
            !bind_ro(matches[0].eps, batch.eps) || !bind_ro(matches[0].lr, batch.lr)) {
            return false;
        }
        if (matches[0].has_wd) {
            if (!bind_ro(matches[0].wd, batch.wd)) return false;
        } else {
            batch.wd = batch.lr;
        }

        uint32_t total_tgs = 0;
        for (size_t k = 0; k < matches.size(); ++k) {
            const auto &m = matches[k];
            auto &d = batch.t[k];
            d.n = m.n;
            NSUInteger og = 0, omi = 0, ovi = 0, owi = 0, omo = 0, ovo = 0, owo = 0;
            if (!bind_ro(m.grad, d.grad, &og) || !bind_ro(m.m_in, d.m_in, &omi) ||
                !bind_ro(m.v_in, d.v_in, &ovi) || !bind_ro(m.w_in, d.w_in, &owi) ||
                !bind_rw(m.m_out, d.m_out, &omo) || !bind_rw(m.v_out, d.v_out, &ovo) ||
                !bind_rw(m.w_out, d.w_out, &owo)) {
                return false;
            }
            const bool vec4 = is_aligned16(og) && is_aligned16(omi) && is_aligned16(ovi) &&
                              is_aligned16(owi) && is_aligned16(omo) && is_aligned16(ovo) &&
                              is_aligned16(owo);
            const uint64_t work = vec4 ? ((m.n + 3ULL) >> 2) : m.n;
            const uint32_t tgs = static_cast<uint32_t>(
                std::min<uint64_t>(256ULL, std::max<uint64_t>(1ULL, (work + kMetalTgSize - 1ULL) / kMetalTgSize)));
            d.tg_start = total_tgs;
            d.num_tgs = static_cast<uint16_t>(tgs);
            d.flags = vec4 ? 8u : 0u;
            total_tgs += tgs;
        }

        // All address resolutions succeeded; now commit elisions and update checks.
        if (has_powers) {
            batch.pow_flags = (st.consume_update_check(p_idx[0]) ? 1u : 0u) |
                              (st.consume_update_check(p_idx[2]) ? 2u : 0u);
        }
        for (size_t k = 0; k < matches.size(); ++k) {
            const auto &m = matches[k];
            for (unsigned j = 0; j + 1 < m.total_ops; ++j) {
                if (j == 4 || j == 6) continue;
                st.elide_if_dead(m.all_slots[j], m.end_pos);
            }
            uint16_t fl = batch.t[k].flags;
            if (st.consume_update_check(m.m_out)) fl |= 1u;
            if (st.consume_update_check(m.v_out)) fl |= 2u;
            if (st.consume_update_check(m.w_out)) fl |= 4u;
            batch.t[k].flags = fl;
        }

        BufBinding bs[1] = {{invalid_buf, 0, 0}};
        add_compute_grid(plan, pso_adam_multi_step, bs, 1, &batch, sizeof(batch), 1,
                         MTLSizeMake(static_cast<NSUInteger>(total_tgs), 1, 1),
                         MTLSizeMake(kMetalTgSize, 1, 1),
                         nullptr, 0, 0, /*uses_gpu_addr=*/true);
        i = matches.back().end_pos + 1;
        return true;
    }

    bool try_fuse_adam_powers(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training) return false;
        uint64_t p_idx[4]{};
        if (!match_adam_powers(st, i, p_idx)) return false;
        const uint64_t k1 = p_idx[1], k2 = p_idx[2], k3 = p_idx[3];
        const uint64_t sids[9] = {
            st.eff_a[i], st.eff_b[i], st.eff_a[k1], st.eff_a[k2], st.eff_b[k2],
            i, k1, k2, k3};
        BufBinding bs[10];
        if (!resolve_slot_bindings(st.slots, sids, 9, bs)) return false;
        bs[9] = {invalid_buf, 0, 9};

        const uint32_t flags = (st.consume_update_check(i) ? 1u : 0u) |
                               (st.consume_update_check(k2) ? 2u : 0u);
        AdamPowersParams pp{flags, 0u};
        add_compute_grid(plan, pso_adam_powers, bs, 10, &pp, sizeof(pp), 10,
                         MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
        i = k3 + 1;
        return true;
    }

    bool try_fuse_adam_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        AdamMatch m;
        if (!match_adam_step_at(st, i, m)) return false;

        const uint64_t sids[16] = {
            m.grad, m.m_in, m.v_in, m.w_in,
            m.m_out, m.v_out, m.w_out,
            m.a1, m.a2, m.b1, m.b2,
            m.c1, m.c2, m.eps, m.lr,
            m.has_wd ? m.wd : m.lr};
        BufBinding bs[17];
        if (!resolve_slot_bindings(st.slots, sids, 16, bs)) return false;
        bs[16] = {invalid_buf, 0, 16};

        for (unsigned k = 0; k + 1 < m.total_ops; ++k) {
            if (k == 4 || k == 6) continue;
            st.elide_if_dead(m.all_slots[k], m.end_pos);
        }

        const bool vec4 = is_aligned16(bs[0].offset) && is_aligned16(bs[1].offset) &&
                          is_aligned16(bs[2].offset) && is_aligned16(bs[3].offset) &&
                          is_aligned16(bs[4].offset) && is_aligned16(bs[5].offset) &&
                          is_aligned16(bs[6].offset);
        const uint32_t flags = (m.has_wd ? 1u : 0u) |
                               (st.consume_update_check(m.m_out) ? 2u : 0u) |
                               (st.consume_update_check(m.v_out) ? 4u : 0u) |
                               (st.consume_update_check(m.w_out) ? 8u : 0u) |
                               (vec4 ? 16u : 0u);

        OptStepParams ap{m.n, flags, 0u};
        add_compute_1d(plan, pso_adam_step, bs, 17, &ap, sizeof(ap), 17, (m.n + 3ULL) >> 2);
        i = m.end_pos + 1;
        return true;
    }

    bool try_fuse_amsgrad_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training || !st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_op(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t n = s0.count;

        uint64_t idx[13];
        idx[0] = i;
        for (unsigned k = 1; k < 13; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count || !st.is_f32(idx[k])) return false;
        }
        const uint64_t grad = st.eff_a[idx[0]];
        if (!st.is_f32(grad)) return false;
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
            is_right_scalar_op(o1, HE_MUL, n) && st.eff_a[idx[1]] == grad && st.is_external(st.eff_b[idx[1]], i) &&
            is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[idx[2]] == idx[0] && st.is_external(st.eff_b[idx[2]], i) &&
            is_right_scalar_op(o3, HE_MUL, n) && st.is_external(st.eff_a[idx[3]], i) && st.is_external(st.eff_b[idx[3]], i) &&
            is_flat_op(o4, HE_ADD, n) && st.eff_a[idx[4]] == idx[3] && st.eff_b[idx[4]] == idx[1] &&
            is_right_scalar_op(o5, HE_MUL, n) && st.is_external(st.eff_a[idx[5]], i) && st.is_external(st.eff_b[idx[5]], i) &&
            is_flat_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[2] &&
            is_right_scalar_op(o7, HE_DIV, n) && st.eff_a[idx[7]] == idx[4] && st.is_external(st.eff_b[idx[7]], i) &&
            is_flat_op(o8, HE_MAX, n) && st.is_external(st.eff_a[idx[8]], i) && st.eff_b[idx[8]] == idx[6] &&
            is_right_scalar_op(o9, HE_DIV, n) && st.eff_a[idx[9]] == idx[8] && st.is_external(st.eff_b[idx[9]], i) &&
            is_flat_op(o10, HE_SQRT, n) && st.eff_a[idx[10]] == idx[9] &&
            is_right_scalar_op(o11, HE_ADD, n) && st.eff_a[idx[11]] == idx[10] && st.is_external(st.eff_b[idx[11]], i) &&
            is_flat_op(o12, HE_DIV, n) && st.eff_a[idx[12]] == idx[7] && st.eff_b[idx[12]] == idx[11];
        if (!head_ok) return false;
        if (!st.is_f32(st.eff_a[idx[3]]) || !st.is_f32(st.eff_a[idx[5]]) ||
            !st.is_f32(st.eff_a[idx[8]]) || !st.is_f32(st.eff_b[idx[1]]) ||
            !st.is_f32(st.eff_b[idx[2]]) || !st.is_f32(st.eff_b[idx[3]]) ||
            !st.is_f32(st.eff_b[idx[5]]) || !st.is_f32(st.eff_b[idx[7]]) ||
            !st.is_f32(st.eff_b[idx[9]]) || !st.is_f32(st.eff_b[idx[11]])) {
            return false;
        }

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, st.next_op(idx[12] + 1), n, idx[12], i,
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

        const uint64_t sids[18] = {
            grad, st.eff_a[idx[3]], st.eff_a[idx[5]], st.eff_a[idx[8]], w_in,
            idx[4], idx[6], idx[8], w_out,
            st.eff_b[idx[1]], st.eff_b[idx[2]], st.eff_b[idx[3]], st.eff_b[idx[5]],
            st.eff_b[idx[7]], st.eff_b[idx[9]], st.eff_b[idx[11]], lr_slot,
            has_wd ? wd_slot : lr_slot};
        BufBinding bs[19];
        if (!resolve_slot_bindings(st.slots, sids, 18, bs)) return false;
        bs[18] = {invalid_buf, 0, 18};

        for (unsigned k = 0; k < 13; ++k) {
            if (k == 4 || k == 6 || k == 8) continue;
            st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t flags =
            (has_wd ? 1u : 0u) |
            (st.consume_update_check(idx[4]) ? 2u : 0u) |
            (st.consume_update_check(idx[6]) ? 4u : 0u) |
            (st.consume_update_check(idx[8]) ? 8u : 0u) |
            (st.consume_update_check(w_out) ? 16u : 0u);

        OptStepParams op{n, flags, 0u};
        add_compute_1d(plan, pso_amsgrad_step, bs, 19, &op, sizeof(op), 19, (n + 3ULL) >> 2);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_lion_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training || !st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!is_right_scalar_op(s0, HE_MUL, n)) return false;

        uint64_t idx[7];
        idx[0] = i;
        for (unsigned k = 1; k < 7; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count || !st.is_f32(idx[k])) return false;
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
            st.is_external(m_in, i) && st.is_external(st.eff_b[idx[0]], i) &&
            is_right_scalar_op(o1, HE_MUL, n) && st.is_external(grad, i) && st.is_external(st.eff_b[idx[1]], i) &&
            is_flat_op(o2, HE_ADD, n) && st.eff_a[idx[2]] == idx[0] && st.eff_b[idx[2]] == idx[1] &&
            is_flat_op(o3, HE_SIGN, n) && st.eff_a[idx[3]] == idx[2] &&
            is_right_scalar_op(o4, HE_MUL, n) && st.eff_a[idx[4]] == m_in && st.is_external(st.eff_b[idx[4]], i) &&
            is_right_scalar_op(o5, HE_MUL, n) && st.eff_a[idx[5]] == grad && st.is_external(st.eff_b[idx[5]], i) &&
            is_flat_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[4] && st.eff_b[idx[6]] == idx[5];
        if (!head_ok) return false;
        if (!st.is_f32(m_in) || !st.is_f32(grad) || !st.is_f32(st.eff_b[idx[0]]) ||
            !st.is_f32(st.eff_b[idx[1]]) || !st.is_f32(st.eff_b[idx[4]]) ||
            !st.is_f32(st.eff_b[idx[5]])) {
            return false;
        }

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, st.next_op(idx[6] + 1), n, idx[3], i,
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

        const uint64_t sids[11] = {
            grad, m_in, w_in, idx[6], w_out,
            st.eff_b[idx[0]], st.eff_b[idx[1]], st.eff_b[idx[4]], st.eff_b[idx[5]],
            lr_slot, has_wd ? wd_slot : lr_slot};
        BufBinding bs[12];
        if (!resolve_slot_bindings(st.slots, sids, 11, bs)) return false;
        bs[11] = {invalid_buf, 0, 11};

        for (unsigned k = 0; k < 6; ++k) st.elide_if_dead(idx[k], end_pos);
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t flags =
            (has_wd ? 1u : 0u) |
            (st.consume_update_check(idx[6]) ? 2u : 0u) |
            (st.consume_update_check(w_out) ? 4u : 0u);

        OptStepParams op{n, flags, 0u};
        add_compute_1d(plan, pso_lion_step, bs, 12, &op, sizeof(op), 12, (n + 3ULL) >> 2);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_adagrad_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training || !st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!is_flat_op(s0, HE_SQUARE, n)) return false;

        uint64_t idx[5];
        idx[0] = i;
        for (unsigned k = 1; k < 5; ++k) {
            idx[k] = st.next_op(idx[k - 1] + 1);
            if (idx[k] >= st.count || !st.is_f32(idx[k])) return false;
        }
        const uint64_t grad = st.eff_a[idx[0]];
        if (!st.is_f32(grad)) return false;
        const auto &o1 = st.slots[idx[1]].spec;
        const auto &o2 = st.slots[idx[2]].spec;
        const auto &o3 = st.slots[idx[3]].spec;
        const auto &o4 = st.slots[idx[4]].spec;
        const bool head_ok =
            is_flat_op(o1, HE_ADD, n) && st.is_external(st.eff_a[idx[1]], i) && st.eff_b[idx[1]] == idx[0] &&
            is_flat_op(o2, HE_SQRT, n) && st.eff_a[idx[2]] == idx[1] &&
            is_right_scalar_op(o3, HE_ADD, n) && st.eff_a[idx[3]] == idx[2] && st.is_external(st.eff_b[idx[3]], i) &&
            is_flat_op(o4, HE_DIV, n) && st.eff_a[idx[4]] == grad && st.eff_b[idx[4]] == idx[3];
        if (!head_ok) return false;
        if (!st.is_f32(st.eff_a[idx[1]]) || !st.is_f32(st.eff_b[idx[3]])) return false;

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, st.next_op(idx[4] + 1), n, idx[4], i,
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

        const uint64_t sids[8] = {
            grad, st.eff_a[idx[1]], w_in, idx[1], w_out,
            st.eff_b[idx[3]], lr_slot, has_wd ? wd_slot : lr_slot};
        BufBinding bs[9];
        if (!resolve_slot_bindings(st.slots, sids, 8, bs)) return false;
        bs[8] = {invalid_buf, 0, 8};

        for (unsigned k = 0; k < 5; ++k) {
            if (k == 1) continue;
            st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t flags =
            (has_wd ? 1u : 0u) |
            (st.consume_update_check(idx[1]) ? 2u : 0u) |
            (st.consume_update_check(w_out) ? 4u : 0u);

        OptStepParams op{n, flags, 0u};
        add_compute_1d(plan, pso_adagrad_step, bs, 9, &op, sizeof(op), 9, (n + 3ULL) >> 2);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_rmsprop_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training || !st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!is_flat_op(s0, HE_SQUARE, n)) return false;

        uint64_t head[4];
        head[0] = i;
        for (unsigned k = 1; k < 4; ++k) {
            head[k] = st.next_op(head[k - 1] + 1);
            if (head[k] >= st.count || !st.is_f32(head[k])) return false;
        }
        const uint64_t grad = st.eff_a[head[0]];
        if (!st.is_f32(grad)) return false;
        const auto &o1 = st.slots[head[1]].spec;
        const auto &o2 = st.slots[head[2]].spec;
        const auto &o3 = st.slots[head[3]].spec;
        if (!is_right_scalar_op(o1, HE_MUL, n) || st.eff_a[head[1]] != head[0] ||
            !st.is_external(st.eff_b[head[1]], i) ||
            !is_right_scalar_op(o2, HE_MUL, n) || !st.is_external(st.eff_a[head[2]], i) ||
            !st.is_external(st.eff_b[head[2]], i) ||
            !is_flat_op(o3, HE_ADD, n) || st.eff_a[head[3]] != head[2] ||
            st.eff_b[head[3]] != head[1]) {
            return false;
        }
        const uint64_t sq_in = st.eff_a[head[2]];
        const uint64_t sq_out = head[3];
        const uint64_t alpha_slot = st.eff_b[head[2]];
        const uint64_t oma_slot = st.eff_b[head[1]];
        if (!st.is_f32(sq_in) || !st.is_f32(alpha_slot) || !st.is_f32(oma_slot)) return false;

        std::vector<uint64_t> dead_slots = {head[0], head[1], head[2]};
        uint64_t cur = st.next_op(head[3] + 1);
        if (cur >= st.count) return false;

        bool centered = false;
        uint64_t gavg_in = 0, gavg_out = 0, floor_slot = 0;
        uint64_t var_slot = sq_out;
        if (st.is_f32(cur) && is_right_scalar_op(st.slots[cur].spec, HE_MUL, n) &&
            st.eff_a[cur] == grad && st.eff_b[cur] == oma_slot) {
            uint64_t c[6];
            c[0] = cur;
            for (unsigned k = 1; k < 6; ++k) {
                c[k] = st.next_op(c[k - 1] + 1);
                if (c[k] >= st.count || !st.is_f32(c[k])) return false;
            }
            if (!is_right_scalar_op(st.slots[c[1]].spec, HE_MUL, n) ||
                !st.is_external(st.eff_a[c[1]], i) || st.eff_b[c[1]] != alpha_slot ||
                !is_flat_op(st.slots[c[2]].spec, HE_ADD, n) ||
                st.eff_a[c[2]] != c[1] || st.eff_b[c[2]] != c[0] ||
                !is_flat_op(st.slots[c[3]].spec, HE_SQUARE, n) ||
                st.eff_a[c[3]] != c[2] ||
                !is_flat_op(st.slots[c[4]].spec, HE_SUB, n) ||
                st.eff_a[c[4]] != sq_out || st.eff_b[c[4]] != c[3] ||
                !is_right_scalar_op(st.slots[c[5]].spec, HE_MAX, n) ||
                st.eff_a[c[5]] != c[4] || !st.is_external(st.eff_b[c[5]], i)) {
                return false;
            }
            centered = true;
            gavg_in = st.eff_a[c[1]];
            gavg_out = c[2];
            floor_slot = st.eff_b[c[5]];
            if (!st.is_f32(gavg_in) || !st.is_f32(floor_slot)) return false;
            var_slot = c[5];
            dead_slots.push_back(c[0]);
            dead_slots.push_back(c[1]);
            dead_slots.push_back(c[3]);
            dead_slots.push_back(c[4]);
            dead_slots.push_back(c[5]);
            cur = st.next_op(c[5] + 1);
        }

        const uint64_t r_slot = cur;
        const uint64_t d_slot = r_slot < st.count ? st.next_op(r_slot + 1) : st.count;
        const uint64_t sd_slot = d_slot < st.count ? st.next_op(d_slot + 1) : st.count;
        if (sd_slot >= st.count || !st.is_f32(r_slot) || !st.is_f32(d_slot) || !st.is_f32(sd_slot))
            return false;
        if (!is_flat_op(st.slots[r_slot].spec, HE_SQRT, n) ||
            st.eff_a[r_slot] != var_slot ||
            !is_right_scalar_op(st.slots[d_slot].spec, HE_ADD, n) ||
            st.eff_a[d_slot] != r_slot || !st.is_external(st.eff_b[d_slot], i) ||
            !is_flat_op(st.slots[sd_slot].spec, HE_DIV, n) ||
            st.eff_a[sd_slot] != grad || st.eff_b[sd_slot] != d_slot) {
            return false;
        }
        const uint64_t eps_slot = st.eff_b[d_slot];
        if (!st.is_f32(eps_slot)) return false;
        dead_slots.push_back(r_slot);
        dead_slots.push_back(d_slot);
        dead_slots.push_back(sd_slot);

        cur = st.next_op(sd_slot + 1);
        if (cur >= st.count) return false;

        bool has_mom = false;
        uint64_t mom_in = 0, mom_out = 0, mom_slot = 0;
        uint64_t dir_slot = sd_slot;
        const uint64_t m1 = st.next_op(cur + 1);
        if (m1 < st.count && st.is_f32(cur) && st.is_f32(m1) &&
            is_right_scalar_op(st.slots[cur].spec, HE_MUL, n) &&
            st.is_external(st.eff_a[cur], i) && st.is_external(st.eff_b[cur], i) &&
            st.is_f32(st.eff_a[cur]) && st.is_f32(st.eff_b[cur]) &&
            is_flat_op(st.slots[m1].spec, HE_ADD, n) &&
            st.eff_a[m1] == cur && st.eff_b[m1] == sd_slot) {
            has_mom = true;
            mom_in = st.eff_a[cur];
            mom_slot = st.eff_b[cur];
            mom_out = m1;
            dir_slot = m1;
            dead_slots.push_back(cur);
            cur = st.next_op(m1 + 1);
        }

        uint64_t w_in = 0, w_out = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, cur, n, dir_slot, i,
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

        const uint64_t sids[16] = {
            grad, sq_in, centered ? gavg_in : sq_in, has_mom ? mom_in : grad, w_in,
            sq_out, centered ? gavg_out : sq_out, has_mom ? mom_out : w_out, w_out,
            alpha_slot, oma_slot, centered ? floor_slot : eps_slot, eps_slot,
            has_mom ? mom_slot : lr_slot, lr_slot, has_wd ? wd_slot : lr_slot};
        BufBinding bs[17];
        if (!resolve_slot_bindings(st.slots, sids, 16, bs)) return false;
        bs[16] = {invalid_buf, 0, 16};

        for (uint64_t ds : dead_slots) st.elide_if_dead(ds, end_pos);
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t flags =
            (centered ? 1u : 0u) |
            (has_mom ? 2u : 0u) |
            (has_wd ? 4u : 0u) |
            (st.consume_update_check(sq_out) ? 8u : 0u) |
            (centered && st.consume_update_check(gavg_out) ? 16u : 0u) |
            (has_mom && st.consume_update_check(mom_out) ? 32u : 0u) |
            (st.consume_update_check(w_out) ? 64u : 0u);

        OptStepParams op{n, flags, 0u};
        add_compute_1d(plan, pso_rmsprop_step, bs, 17, &op, sizeof(op), 17, (n + 3ULL) >> 2);
        i = end_pos + 1;
        return true;
    }

    // Metal 3 Tier-2 multi-tensor SGD (up to 16 tensors in ONE dispatch!).
    bool try_fuse_sgd_multi(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training || !has_gpu_addr || !pso_sgd_multi_step) return false;
        uint64_t cur = i;
        std::vector<SgdMatch> matches;
        matches.reserve(kMaxMultiOptBatch);
        bool any_mom = false, any_wd = false;
        uint64_t shared_beta = 0, shared_wd = 0;
        while (matches.size() < kMaxMultiOptBatch && cur < st.count) {
            SgdMatch m;
            if (!match_sgd_step_at(st, cur, m)) break;
            if (!st.is_external(m.grad, i) || !st.is_external(m.w_in, i) ||
                !st.is_external(m.lr, i) ||
                (m.has_mom && (!st.is_external(m.m_in, i) || !st.is_external(m.beta, i))) ||
                (m.has_wd && !st.is_external(m.wd, i))) {
                break;
            }
            if (!matches.empty() && m.lr != matches[0].lr) break;
            if (m.has_mom) {
                if (any_mom && m.beta != shared_beta) break;
                any_mom = true; shared_beta = m.beta;
            }
            if (m.has_wd) {
                if (any_wd && m.wd != shared_wd) break;
                any_wd = true; shared_wd = m.wd;
            }
            matches.push_back(m);
            cur = st.next_op(m.end_pos + 1);
        }
        if (matches.size() < 2) return false;

        SgdMultiParamsMetal batch{};
        batch.count = static_cast<uint32_t>(matches.size());
        auto bind_ro = [&](uint64_t sid, uint64_t &dst, NSUInteger *off = nullptr) -> bool {
            return resolve_gpu_addr(plan, st.slots[sid].raw(), false, dst, off);
        };
        auto bind_rw = [&](uint64_t sid, uint64_t &dst, NSUInteger *off = nullptr) -> bool {
            return resolve_gpu_addr(plan, st.slots[sid].raw(), true, dst, off);
        };

        if (!bind_ro(matches[0].lr, batch.lr)) return false;
        if (any_mom) { if (!bind_ro(shared_beta, batch.beta)) return false; }
        else batch.beta = batch.lr;
        if (any_wd) { if (!bind_ro(shared_wd, batch.wd)) return false; }
        else batch.wd = batch.lr;

        uint32_t total_tgs = 0;
        for (size_t k = 0; k < matches.size(); ++k) {
            const auto &m = matches[k];
            auto &d = batch.t[k];
            d.n = m.n;
            NSUInteger og = 0, omi = 0, owi = 0, omo = 0, owo = 0;
            if (!bind_ro(m.grad, d.grad, &og) || !bind_ro(m.w_in, d.w_in, &owi) ||
                !bind_rw(m.w_out, d.w_out, &owo)) {
                return false;
            }
            if (m.has_mom) {
                if (!bind_ro(m.m_in, d.m_in, &omi) || !bind_rw(m.m_out, d.m_out, &omo))
                    return false;
            } else {
                d.m_in = d.grad; d.m_out = d.w_out;
                omi = og; omo = owo;
            }
            const bool vec4 = is_aligned16(og) && is_aligned16(omi) && is_aligned16(owi) &&
                              is_aligned16(omo) && is_aligned16(owo);
            const uint64_t work = vec4 ? ((m.n + 3ULL) >> 2) : m.n;
            const uint32_t tgs = static_cast<uint32_t>(
                std::min<uint64_t>(256ULL, std::max<uint64_t>(1ULL, (work + kMetalTgSize - 1ULL) / kMetalTgSize)));
            d.tg_start = total_tgs;
            d.num_tgs = static_cast<uint16_t>(tgs);
            d.flags = (m.has_mom ? 1u : 0u) | (m.has_wd ? 8u : 0u) | (vec4 ? 16u : 0u);
            total_tgs += tgs;
        }

        for (size_t k = 0; k < matches.size(); ++k) {
            const auto &m = matches[k];
            for (unsigned e = 0; e < m.elide_n; ++e) st.elide_if_dead(m.elide_list[e], m.end_pos);
            uint16_t fl = batch.t[k].flags;
            if (m.has_mom && st.consume_update_check(m.m_out)) fl |= 2u;
            if (st.consume_update_check(m.w_out)) fl |= 4u;
            batch.t[k].flags = fl;
        }

        BufBinding bs[1] = {{invalid_buf, 0, 0}};
        add_compute_grid(plan, pso_sgd_multi_step, bs, 1, &batch, sizeof(batch), 1,
                         MTLSizeMake(static_cast<NSUInteger>(total_tgs), 1, 1),
                         MTLSizeMake(kMetalTgSize, 1, 1),
                         nullptr, 0, 0, /*uses_gpu_addr=*/true);
        i = matches.back().end_pos + 1;
        return true;
    }

    bool try_fuse_sgd_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        SgdMatch m;
        if (!match_sgd_step_at(st, i, m)) return false;
        const uint64_t sids[8] = {
            m.grad, m.has_mom ? m.m_in : m.grad, m.w_in,
            m.has_mom ? m.m_out : m.w_out, m.w_out,
            m.has_mom ? m.beta : m.lr, m.lr, m.has_wd ? m.wd : m.lr};
        BufBinding bs[9];
        if (!resolve_slot_bindings(st.slots, sids, 8, bs)) return false;
        bs[8] = {invalid_buf, 0, 8};

        for (unsigned e = 0; e < m.elide_n; ++e) st.elide_if_dead(m.elide_list[e], m.end_pos);
        const bool chk_m = m.has_mom ? st.consume_update_check(m.m_out) : false;
        const bool chk_w = st.consume_update_check(m.w_out);
        const uint32_t flags = (m.has_mom ? 1u : 0u) | (chk_m ? 2u : 0u) |
                               (chk_w ? 4u : 0u) | (m.has_wd ? 8u : 0u);

        OptStepParams sp{m.n, flags, 0u};
        add_compute_1d(plan, pso_sgd_step, bs, 9, &sp, sizeof(sp), 9, (m.n + 3ULL) >> 2);
        i = m.end_pos + 1;
        return true;
    }

    bool try_fuse_chained_reduce(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        if ((s0.op != HE_SUM && s0.op != HE_MEAN) || s0.count != s0.inner) return false;
        const uint64_t src_slot = st.eff_a[i];
        if (!st.is_f32(src_slot)) return false;
        std::vector<uint64_t> chain;
        uint64_t total_cols = 0;
        const uint64_t last = collect_leading_reduce_chain(st, i, s0.op, chain, total_cols, true);
        if (chain.size() < 2) return false;
        for (size_t j = 0; j + 1 < chain.size(); ++j) {
            if (!st.dead_after(chain[j], last)) return false;
        }

        id<MTLBuffer> buf_a = nil, buf_out = nil;
        NSUInteger off_a = 0, off_out = 0;
        if (!resolve(st.slots[src_slot].raw(), buf_a, off_a) ||
            !resolve(st.slots[last].raw(), buf_out, off_out)) {
            return false;
        }
        for (size_t j = 0; j + 1 < chain.size(); ++j) st.elided_slots[chain[j]] = 1;

        HemeSpec fused = st.slots[last].spec;
        fused.cols = total_cols;
        fused.inner = fused.count;
        if (emit_reduce_f32(plan, fused, buf_a, off_a, buf_out, off_out) != HE_OK) return false;
        i = last + 1;
        return true;
    }

    bool try_fuse_broadcast_unary(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        const uint32_t dt = st.slots[i].dtype;
        if (!is_binary_op(s0.op) || !is_native_vec_float(dt)) return false;
        if (s0.rank != 2 || s0.left[0] != s0.dims[1] || s0.left[1] != 1) return false;
        const uint64_t rows = s0.dims[0], cols = s0.dims[1];
        if ((cols & 3ULL) != 0) return false;
        const bool row_bc = (s0.right[0] == 0 && s0.right[1] == 1);
        const bool col_bc = (s0.right[0] == 1 && s0.right[1] == 0);
        if (!row_bc && !col_bc) return false;

        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || st.slots[n1].dtype != dt) return false;
        const auto &s1 = st.slots[n1].spec;
        if (!is_unary_op(s1.op) || s1.rank != 0 || s1.count != s0.count || st.eff_a[n1] != i)
            return false;
        const uint64_t a_slot = st.eff_a[i], b_slot = st.eff_b[i];
        if (st.slots[a_slot].dtype != dt || st.slots[b_slot].dtype != dt) return false;

        const bool wr_mid = !st.dead_after(i, n1);
        const uint64_t sids[4] = {a_slot, b_slot, wr_mid ? i : n1, n1};
        BufBinding bs[4];
        if (!resolve_slot_bindings(st.slots, sids, 4, bs)) return false;
        if (!is_aligned16(bs[0].offset) || !is_aligned16(bs[3].offset) ||
            (row_bc && !is_aligned16(bs[1].offset)) ||
            (wr_mid && !is_aligned16(bs[2].offset))) {
            return false;
        }
        if (!wr_mid) st.elide_if_dead(i, n1);

        const uint64_t quads = cols >> 2;
        const uint32_t bflags = (col_bc ? 1u : 0u) | (wr_mid ? 2u : 0u);
        Bcast2DParams bp{rows, cols, static_cast<uint32_t>(s0.op), static_cast<uint32_t>(s1.op),
                         dt, bflags};
        id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
            4, static_cast<uint8_t>(s0.op), static_cast<uint8_t>(s1.op),
            static_cast<uint8_t>(dt), static_cast<uint8_t>(bflags), 0});
        add_compute_grid(plan, pso ? pso : pso_broadcast2d_unary_vec4, bs, 4, &bp, sizeof(bp), 4,
                         MTLSizeMake(static_cast<NSUInteger>((quads + 15ULL) >> 4),
                                     static_cast<NSUInteger>((rows + 15ULL) >> 4), 1),
                         MTLSizeMake(16, 16, 1));
        i = n1 + 1;
        return true;
    }

    bool try_fuse_scale_add_row(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_right_scalar_op(s0, HE_MUL, s0.count)) return false;
        const uint64_t x_slot = st.eff_a[i], sc_slot = st.eff_b[i];
        if (!st.is_f32(x_slot) || !st.is_f32(sc_slot)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !st.is_f32(n1)) return false;
        const auto &s1 = st.slots[n1].spec;
        if (s1.op != HE_ADD || s1.rank != 2 || s1.count != s0.count ||
            s1.left[0] != s1.dims[1] || s1.left[1] != 1 ||
            s1.right[0] != 0 || s1.right[1] != 1 || st.eff_a[n1] != i) {
            return false;
        }
        const uint64_t rows = s1.dims[0], cols = s1.dims[1];
        if ((cols & 3ULL) != 0) return false;
        const uint64_t row_slot = st.eff_b[n1];
        if (!st.is_external(row_slot, i) || !st.is_f32(row_slot)) return false;

        const bool wr_sc = !st.dead_after(i, n1);
        const uint64_t sids[5] = {x_slot, sc_slot, row_slot, wr_sc ? i : n1, n1};
        BufBinding bs[5];
        if (!resolve_slot_bindings(st.slots, sids, 5, bs)) return false;
        if (!is_aligned16(bs[0].offset) || !is_aligned16(bs[2].offset) ||
            !is_aligned16(bs[4].offset) || (wr_sc && !is_aligned16(bs[3].offset))) {
            return false;
        }
        if (!wr_sc) st.elide_if_dead(i, n1);

        const uint64_t quads = cols >> 2;
        Bcast2DParams bp{rows, cols, 0u, 0u, HE_DTYPE_F32, wr_sc ? 2u : 0u};
        add_compute_grid(plan, pso_scale_add_row_vec4, bs, 5, &bp, sizeof(bp), 5,
                         MTLSizeMake(static_cast<NSUInteger>((quads + 15ULL) >> 4),
                                     static_cast<NSUInteger>((rows + 15ULL) >> 4), 1),
                         MTLSizeMake(16, 16, 1));
        i = n1 + 1;
        return true;
    }

    bool try_fuse_scalar_op_fill(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.is_f32(i)) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_binary_op(s0.op) || s0.rank != 0 || s0.count != 1) return false;
        const uint64_t a_slot = st.eff_a[i], b_slot = st.eff_b[i];
        if (!st.is_f32(a_slot) || !st.is_f32(b_slot)) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !st.is_f32(n1)) return false;
        const auto &s1 = st.slots[n1].spec;
        if (s1.op != HE_GATHER || s1.rank != 1 || s1.left[0] != 0 || st.eff_a[n1] != i)
            return false;

        const bool wr_sc = !st.dead_after(i, n1);
        const uint64_t sids[4] = {a_slot, b_slot, wr_sc ? i : n1, n1};
        BufBinding bs[4];
        if (!resolve_slot_bindings(st.slots, sids, 4, bs)) return false;
        if (!wr_sc) st.elide_if_dead(i, n1);

        const uint32_t flags = (is_aligned16(bs[3].offset) ? 1u : 0u) | (wr_sc ? 2u : 0u);
        Bcast2DParams bp{s1.count, 0ULL, static_cast<uint32_t>(s0.op), 0u, HE_DTYPE_F32, flags};
        add_compute_1d(plan, pso_scalar_op_fill_vec4, bs, 4, &bp, sizeof(bp), 4,
                       (s1.count + 3ULL) >> 2);
        i = n1 + 1;
        return true;
    }

    // Fuse 3..64 consecutive flat unary/binary/scalar elementwise ops into ONE GPU dispatch!
    bool try_fuse_elem_chain(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        const uint32_t dt = st.slots[i].dtype;
        if (!is_native_vec_float(dt) || s0.count < 16) return false;
        const uint64_t n = s0.count;

        uint64_t in_slots[kMaxElemChainInputs]{};
        bool in_is_vec[kMaxElemChainInputs]{};
        uint32_t num_inputs = 0;

        auto add_input = [&](uint64_t sid, bool is_vec) -> int {
            if (st.slots[sid].dtype != dt) return -1;
            for (uint32_t k = 0; k < num_inputs; ++k) {
                if (in_slots[k] == sid) {
                    if (is_vec) in_is_vec[k] = true;
                    return static_cast<int>(k);
                }
            }
            if (num_inputs >= kMaxElemChainInputs) return -1;
            in_slots[num_inputs] = sid;
            in_is_vec[num_inputs] = is_vec;
            return static_cast<int>(num_inputs++);
        };

        auto is_lscalar = [](const HemeSpec &s, uint64_t cnt) -> bool {
            return is_binary_op(s.op) && s.rank == 1 && s.count == cnt &&
                   s.left[0] == 0 && s.right[0] == 1;
        };
        auto is_rscalar = [](const HemeSpec &s, uint64_t cnt) -> bool {
            return is_binary_op(s.op) && s.rank == 1 && s.count == cnt &&
                   s.left[0] == 1 && s.right[0] == 0;
        };

        ElemChainParams cp{};
        cp.count = n;
        if (is_unary_op(s0.op) && s0.rank == 0) {
            if (add_input(st.eff_a[i], true) != 0) return false;
            cp.ops[0] = ElemChainOp{static_cast<uint8_t>(s0.op), 0u, 0u, 0u};
        } else if (is_binary_op(s0.op) && s0.rank == 0) {
            if (add_input(st.eff_a[i], true) != 0) return false;
            const int bidx = add_input(st.eff_b[i], true);
            if (bidx < 0) return false;
            cp.ops[0] = ElemChainOp{static_cast<uint8_t>(s0.op), 1u, static_cast<uint8_t>(bidx), 0u};
        } else if (is_rscalar(s0, n)) {
            if (add_input(st.eff_a[i], true) != 0) return false;
            const int bidx = add_input(st.eff_b[i], false);
            if (bidx < 0) return false;
            cp.ops[0] = ElemChainOp{static_cast<uint8_t>(s0.op), 3u, static_cast<uint8_t>(bidx), 0u};
        } else if (is_lscalar(s0, n)) {
            if (add_input(st.eff_b[i], true) != 0) return false;
            const int aidx = add_input(st.eff_a[i], false);
            if (aidx < 0) return false;
            cp.ops[0] = ElemChainOp{static_cast<uint8_t>(s0.op), 4u, static_cast<uint8_t>(aidx), 0u};
        } else {
            return false;
        }

        uint64_t chain_slots[kMaxElemChainOps];
        chain_slots[0] = i;
        uint32_t len = 1u;

        while (len < kMaxElemChainOps) {
            const uint64_t prev = chain_slots[len - 1u];
            const uint64_t nxt = st.next_op(prev + 1);
            if (nxt >= st.count || st.slots[nxt].dtype != dt) break;
            if (!st.dead_after(prev, nxt)) break;
            const auto &sn = st.slots[nxt].spec;
            if (sn.count != n) break;

            ElemChainOp e{};
            bool matched = false;
            if (is_unary_op(sn.op) && sn.rank == 0 && st.eff_a[nxt] == prev) {
                e = ElemChainOp{static_cast<uint8_t>(sn.op), 0u, 0u, 0u};
                matched = true;
            } else if (is_binary_op(sn.op) && sn.rank == 0) {
                const uint64_t ea = st.eff_a[nxt], eb = st.eff_b[nxt];
                if (ea == prev && eb == prev) {
                    e = ElemChainOp{static_cast<uint8_t>(sn.op), 5u, 0u, 0u};
                    matched = true;
                } else if (ea == prev && st.is_external(eb, i)) {
                    const int bi = add_input(eb, true);
                    if (bi >= 0) { e = ElemChainOp{static_cast<uint8_t>(sn.op), 1u, static_cast<uint8_t>(bi), 0u}; matched = true; }
                } else if (eb == prev && st.is_external(ea, i)) {
                    const int ai = add_input(ea, true);
                    if (ai >= 0) { e = ElemChainOp{static_cast<uint8_t>(sn.op), 2u, static_cast<uint8_t>(ai), 0u}; matched = true; }
                }
            } else if (is_rscalar(sn, n) && st.eff_a[nxt] == prev && st.is_external(st.eff_b[nxt], i)) {
                const int bi = add_input(st.eff_b[nxt], false);
                if (bi >= 0) { e = ElemChainOp{static_cast<uint8_t>(sn.op), 3u, static_cast<uint8_t>(bi), 0u}; matched = true; }
            } else if (is_lscalar(sn, n) && st.eff_b[nxt] == prev && st.is_external(st.eff_a[nxt], i)) {
                const int ai = add_input(st.eff_a[nxt], false);
                if (ai >= 0) { e = ElemChainOp{static_cast<uint8_t>(sn.op), 4u, static_cast<uint8_t>(ai), 0u}; matched = true; }
            }
            if (!matched) break;
            cp.ops[len] = e;
            chain_slots[len] = nxt;
            ++len;
        }

        // Only use chain interpreter for 3+ ops; 2-op chains use zero-switch FC flat_pair_vec4_fc_kernel!
        if (len < 3u) return false;

        const uint64_t end_slot = chain_slots[len - 1u];
        uint64_t sids[kMaxElemChainInputs + 1u];
        for (uint32_t k = 0; k < kMaxElemChainInputs; ++k) {
            sids[k] = (k < num_inputs) ? in_slots[k] : in_slots[0];
        }
        sids[kMaxElemChainInputs] = end_slot;
        BufBinding bs[kMaxElemChainInputs + 1u];
        if (!resolve_slot_bindings(st.slots, sids, kMaxElemChainInputs + 1u, bs)) return false;

        uint32_t vec_mask = 0u;
        for (uint32_t k = 0; k < num_inputs; ++k) {
            if (in_is_vec[k]) {
                if (!is_aligned16(bs[k].offset)) return false;
                vec_mask |= (1u << k);
            }
        }
        if (!is_aligned16(bs[kMaxElemChainInputs].offset)) return false;

        id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
            6, 0, 0, static_cast<uint8_t>(dt), 0, 0});
        if (!pso) return false;

        for (uint32_t k = 0; k + 1u < len; ++k) st.elided_slots[chain_slots[k]] = 1;
        cp.num_ops = len;
        cp.num_inputs = num_inputs;
        cp.vec_mask = vec_mask;
        add_compute_1d(plan, pso, bs, kMaxElemChainInputs + 1u, &cp, sizeof(cp),
                       kMaxElemChainInputs + 1u, (n + 3ULL) >> 2);
        i = end_slot + 1;
        return true;
    }

    bool try_fuse_flat_pair(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        const uint32_t dt = st.slots[i].dtype;
        if (!is_native_vec_float(dt) || s0.rank != 0 || s0.count < 16) return false;
        const bool u0 = is_unary_op(s0.op);
        const bool b0 = is_binary_op(s0.op);
        if (!u0 && !b0) return false;

        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || st.slots[n1].dtype != dt) return false;
        if (!st.dead_after(i, n1)) return false;
        const auto &s1 = st.slots[n1].spec;
        const uint64_t n = s0.count;
        if (s1.count != n) return false;

        uint32_t mode = 99u;
        uint64_t sa = st.eff_a[i], sb = 0, sc = 0;
        if (b0 && is_unary_op(s1.op) && s1.rank == 0 && st.eff_a[n1] == i) {
            mode = 0u;
            sb = st.eff_b[i];
            sc = sa;
        } else if (u0 && is_binary_op(s1.op) && s1.rank == 0) {
            if (st.eff_a[n1] == i && st.is_external(st.eff_b[n1], i)) {
                mode = 1u; sb = st.eff_b[n1]; sc = sa;
            } else if (st.eff_b[n1] == i && st.is_external(st.eff_a[n1], i)) {
                mode = 2u; sb = st.eff_a[n1]; sc = sa;
            }
        } else if (b0 && is_binary_op(s1.op) && s1.rank == 0) {
            sb = st.eff_b[i];
            if (st.eff_a[n1] == i && st.is_external(st.eff_b[n1], i)) {
                mode = 3u; sc = st.eff_b[n1];
            } else if (st.eff_b[n1] == i && st.is_external(st.eff_a[n1], i)) {
                mode = 4u; sc = st.eff_a[n1];
            }
        } else if (b0 && is_binary_op(s1.op) && is_right_scalar_op(s1, s1.op, n) &&
                   st.eff_a[n1] == i && st.is_external(st.eff_b[n1], i)) {
            mode = 5u; sb = st.eff_b[i]; sc = st.eff_b[n1];
        }
        if (mode > 5u) return false;
        if (st.slots[sa].dtype != dt || st.slots[sb].dtype != dt || st.slots[sc].dtype != dt)
            return false;

        const uint64_t sids[4] = {sa, sb, sc, n1};
        BufBinding bs[4];
        if (!resolve_slot_bindings(st.slots, sids, 4, bs)) return false;
        const bool need_c_vec = (mode == 3u || mode == 4u);
        if (!is_aligned16(bs[0].offset) || !is_aligned16(bs[1].offset) ||
            (need_c_vec && !is_aligned16(bs[2].offset)) || !is_aligned16(bs[3].offset)) {
            return false;
        }

        st.elided_slots[i] = 1;
        FlatPairParams fp{n, mode, static_cast<uint32_t>(s0.op), static_cast<uint32_t>(s1.op), dt};
        id<MTLComputePipelineState> pso = get_elem_pso(ElemPsoKey{
            5, static_cast<uint8_t>(s0.op), static_cast<uint8_t>(s1.op),
            static_cast<uint8_t>(dt), static_cast<uint8_t>(mode), 0});
        add_compute_1d(plan, pso ? pso : pso_flat_pair_vec4, bs, 4, &fp, sizeof(fp), 4, (n + 3ULL) >> 2);
        i = n1 + 1;
        return true;
    }

    // Whole-graph 2-layer ReLU MLP + MSE + Adam/AdamW single-TG trainer (~40 ops -> 1 launch!).
    bool try_fuse_mlp2_train(CompiledMetalPlan &plan, MetalScheduleState &st, size_t changes) {
        if (!st.training || changes != 14 || !has_gpu_addr || !pso_mlp2_train_small ||
            math_mode != HE_MATH_PEDANTIC_F32) {
            return false;
        }
        for (uint64_t j = 0; j < st.count; ++j) {
            if (!st.is_f32(j)) return false;
        }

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
        if (!is_flat_op(relu1, HE_RELU, B * Hid) || st.eff_a[ops[2]] != ops[1]) return false;

        const auto &mm2 = st.slots[ops[3]].spec;
        if (mm2.op != HE_MATMUL || mm2.rank != 0 || st.eff_a[ops[3]] != ops[2] ||
            mm2.rows != B || mm2.inner != Hid || mm2.count != mm2.rows * mm2.cols) {
            return false;
        }
        const uint64_t Out = mm2.cols;
        if (Out == 0 || Out > 64) return false;
        const uint64_t W2_slot = st.eff_b[ops[3]];
        if (st.elide_transpose[W2_slot]) return false;

        const uint64_t smem_need = B * (In + 1) + B * (Hid + 1) + Hid * (Out + 1) + B * (Out + 1);
        if (smem_need > 7168ULL) return false;

        const auto &b2_add = st.slots[ops[4]].spec;
        if (!is_row_bcast_2d(b2_add, HE_ADD, B, Out) || st.eff_a[ops[4]] != ops[3]) return false;
        const uint64_t b2_slot = st.eff_b[ops[4]];

        const uint64_t bo = B * Out;
        const auto &res = st.slots[ops[5]].spec;
        const auto &sq = st.slots[ops[6]].spec;
        const auto &loss = st.slots[ops[7]].spec;
        const auto &d_scale = st.slots[ops[8]].spec;
        const auto &d_sq = st.slots[ops[9]].spec;
        const auto &twice = st.slots[ops[10]].spec;
        const auto &dy = st.slots[ops[11]].spec;
        if (ops[7] != st.objective || bo < 2) return false;
        if (!is_flat_op(res, HE_SUB, bo) || st.eff_a[ops[5]] != ops[4]) return false;
        const uint64_t tgt_slot = st.eff_b[ops[5]];
        if (!is_flat_op(sq, HE_SQUARE, bo) || st.eff_a[ops[6]] != ops[5]) return false;
        if (loss.op != HE_MEAN || st.eff_a[ops[7]] != ops[6] ||
            loss.count != 1 || loss.cols != bo || loss.inner != 1) return false;
        if (!is_flat_op(d_scale, HE_MUL, 1)) return false;
        if (d_sq.op != HE_GATHER || d_sq.rank != 1 || d_sq.left[0] != 0 ||
            st.eff_a[ops[9]] != ops[8] || d_sq.count != bo) return false;
        if (!is_flat_op(twice, HE_ADD, bo) || st.eff_a[ops[10]] != ops[5] ||
            st.eff_b[ops[10]] != ops[5]) return false;
        if (!is_flat_op(dy, HE_MUL, bo) ||
            !((st.eff_a[ops[11]] == ops[9] && st.eff_b[ops[11]] == ops[10]) ||
              (st.eff_a[ops[11]] == ops[10] && st.eff_b[ops[11]] == ops[9]))) return false;

        const auto &db2 = st.slots[ops[12]].spec;
        if (db2.op != HE_SUM || st.eff_a[ops[12]] != ops[11] ||
            db2.count != Out || db2.cols != B || db2.inner != Out) return false;

        const auto &dh1 = st.slots[ops[13]].spec;
        if (dh1.op != HE_MATMUL || dh1.rank != 0 || st.eff_a[ops[13]] != ops[11] ||
            !st.elide_transpose[st.eff_b[ops[13]]] || st.eff_a[st.eff_b[ops[13]]] != W2_slot ||
            dh1.rows != B || dh1.inner != Out || dh1.cols != Hid) return false;

        const auto &dW2 = st.slots[ops[14]].spec;
        if (dW2.op != HE_MATMUL || dW2.rank != 0 ||
            !st.elide_transpose[st.eff_a[ops[14]]] || st.eff_a[st.eff_a[ops[14]]] != ops[2] ||
            st.eff_b[ops[14]] != ops[11] || dW2.rows != Hid || dW2.inner != B || dW2.cols != Out) {
            return false;
        }

        const auto &mask = st.slots[ops[15]].spec;
        if (!is_flat_op(mask, HE_POSITIVE, B * Hid) || st.eff_a[ops[15]] != ops[2]) return false;

        const auto &dh0 = st.slots[ops[16]].spec;
        if (!is_flat_op(dh0, HE_MUL, B * Hid) ||
            !((st.eff_a[ops[16]] == ops[13] && st.eff_b[ops[16]] == ops[15]) ||
              (st.eff_a[ops[16]] == ops[15] && st.eff_b[ops[16]] == ops[13]))) return false;

        const auto &db1 = st.slots[ops[17]].spec;
        if (db1.op != HE_SUM || st.eff_a[ops[17]] != ops[16] ||
            db1.count != Hid || db1.cols != B || db1.inner != Hid) return false;

        const auto &dW1 = st.slots[ops[18]].spec;
        if (dW1.op != HE_MATMUL || dW1.rank != 0 ||
            !st.elide_transpose[st.eff_a[ops[18]]] || st.eff_a[st.eff_a[ops[18]]] != x_slot ||
            st.eff_b[ops[18]] != ops[16] || dW1.rows != In || dW1.inner != B || dW1.cols != Hid) {
            return false;
        }

        uint64_t p_idx[4]{};
        if (!match_adam_powers(st, cur, p_idx)) return false;
        const uint64_t p0 = p_idx[0], p1 = p_idx[1], p2 = p_idx[2], p3 = p_idx[3];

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
        if (idx_W1 < 0 || idx_b1 < 0 || idx_W2 < 0 || idx_b2 < 0 || cur < st.count) return false;

        const auto &mW1 = ms[idx_W1], &mb1 = ms[idx_b1], &mW2 = ms[idx_W2], &mb2 = ms[idx_b2];
        auto is_leaf = [&](uint64_t sid) -> bool {
            return sid < st.count && st.slots[sid].spec.op == HE_LEAF;
        };
        if (!is_leaf(x_slot) || !is_leaf(tgt_slot) ||
            !is_leaf(W1_slot) || !is_leaf(b1_slot) || !is_leaf(W2_slot) || !is_leaf(b2_slot) ||
            !is_leaf(mW1.m_in) || !is_leaf(mW1.v_in) ||
            !is_leaf(mb1.m_in) || !is_leaf(mb1.v_in) ||
            !is_leaf(mW2.m_in) || !is_leaf(mW2.v_in) ||
            !is_leaf(mb2.m_in) || !is_leaf(mb2.v_in) ||
            !is_leaf(st.eff_a[p0]) || !is_leaf(st.eff_b[p0]) ||
            !is_leaf(st.eff_a[p1]) || !is_leaf(st.eff_a[p2]) || !is_leaf(st.eff_b[p2]) ||
            !is_leaf(ms[0].a1) || !is_leaf(ms[0].a2) ||
            !is_leaf(ms[0].eps) || !is_leaf(ms[0].lr) ||
            (ms[0].has_wd && !is_leaf(ms[0].wd)) ||
            !is_leaf(st.eff_a[ops[8]]) || !is_leaf(st.eff_b[ops[8]])) {
            return false;
        }
        if (!st.is_update_src[p0] || !st.is_update_src[p2] ||
            !st.is_update_src[mW1.m_out] || !st.is_update_src[mW1.v_out] || !st.is_update_src[mW1.w_out] ||
            !st.is_update_src[mb1.m_out] || !st.is_update_src[mb1.v_out] || !st.is_update_src[mb1.w_out] ||
            !st.is_update_src[mW2.m_out] || !st.is_update_src[mW2.v_out] || !st.is_update_src[mW2.w_out] ||
            !st.is_update_src[mb2.m_out] || !st.is_update_src[mb2.v_out] || !st.is_update_src[mb2.w_out]) {
            return false;
        }

        Mlp2TrainParamsMetal mp{};
        mp.B = static_cast<uint32_t>(B);
        mp.In = static_cast<uint32_t>(In);
        mp.Hid = static_cast<uint32_t>(Hid);
        mp.Out = static_cast<uint32_t>(Out);
        mp.check_flags = 0x3FFFu;
        mp.has_wd = ms[0].has_wd ? 1u : 0u;

        auto ro = [&](uint64_t sid, uint64_t &dst) -> bool {
            return resolve_gpu_addr(plan, st.slots[sid].raw(), false, dst);
        };
        auto rw = [&](uint64_t sid, uint64_t &dst) -> bool {
            return resolve_gpu_addr(plan, st.slots[sid].raw(), true, dst);
        };

        if (!ro(x_slot, mp.x) || !ro(tgt_slot, mp.target) ||
            !ro(W1_slot, mp.W1) || !ro(b1_slot, mp.b1) ||
            !ro(W2_slot, mp.W2) || !ro(b2_slot, mp.b2) ||
            !ro(mW1.m_in, mp.mW1) || !ro(mW1.v_in, mp.vW1) ||
            !ro(mb1.m_in, mp.mb1) || !ro(mb1.v_in, mp.vb1) ||
            !ro(mW2.m_in, mp.mW2) || !ro(mW2.v_in, mp.vW2) ||
            !ro(mb2.m_in, mp.mb2) || !ro(mb2.v_in, mp.vb2) ||
            !rw(mW1.w_out, mp.W1_out) || !rw(mb1.w_out, mp.b1_out) ||
            !rw(mW2.w_out, mp.W2_out) || !rw(mb2.w_out, mp.b2_out) ||
            !rw(mW1.m_out, mp.mW1_out) || !rw(mW1.v_out, mp.vW1_out) ||
            !rw(mb1.m_out, mp.mb1_out) || !rw(mb1.v_out, mp.vb1_out) ||
            !rw(mW2.m_out, mp.mW2_out) || !rw(mW2.v_out, mp.vW2_out) ||
            !rw(mb2.m_out, mp.mb2_out) || !rw(mb2.v_out, mp.vb2_out) ||
            !ro(st.eff_a[p0], mp.p1) || !ro(st.eff_b[p0], mp.b1c) ||
            !ro(st.eff_a[p1], mp.one) || !ro(st.eff_a[p2], mp.p2) || !ro(st.eff_b[p2], mp.b2c) ||
            !rw(p0, mp.p1_out) || !rw(p1, mp.c1_out) || !rw(p2, mp.p2_out) || !rw(p3, mp.c2_out) ||
            !ro(ms[0].a1, mp.a1) || !ro(ms[0].a2, mp.a2) ||
            !ro(ms[0].eps, mp.eps) || !ro(ms[0].lr, mp.lr) ||
            !ro(st.eff_a[ops[8]], mp.seed) || !ro(st.eff_b[ops[8]], mp.inv_n) ||
            !rw(ops[7], mp.loss_out)) {
            return false;
        }
        if (ms[0].has_wd) {
            if (!ro(ms[0].wd, mp.wd)) return false;
        } else {
            mp.wd = mp.lr;
        }

        BufBinding bs[2] = {{invalid_buf, 0, 0}, {val_buf, 0, 1}};
        add_compute_grid(plan, pso_mlp2_train_small, bs, 2, &mp, sizeof(mp), 2,
                         MTLSizeMake(1, 1, 1), MTLSizeMake(kMetalTgSize, 1, 1),
                         nullptr, 0, 0, /*uses_gpu_addr=*/true);
        plan.skip_initial_invalid_clear = true;
        return true;
    }

    // --- Schedule compilation, zero-churn plan replay, and execution ---

    void record_forward_mask(uint64_t count, uint8_t phase, const std::vector<uint8_t> &mask) {
        for (size_t idx = 0; idx < forward_masks.size(); ++idx) {
            if (forward_masks[idx].count == count && forward_masks[idx].phase == phase) {
                forward_masks[idx].elided = mask;
                active_fwd_idx = idx;
                return;
            }
        }
        forward_masks.push_back(ForwardMask{count, phase, mask});
        active_fwd_idx = forward_masks.size() - 1;
    }

    bool slot_elided(uint64_t count, uint8_t phase, uint64_t slot_id) const {
        if (active_fwd_idx < forward_masks.size()) {
            const auto &fm = forward_masks[active_fwd_idx];
            if (fm.count == count && fm.phase == phase) {
                return slot_id < fm.elided.size() && fm.elided[slot_id] != 0;
            }
        }
        for (const auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                return slot_id < fm.elided.size() && fm.elided[slot_id] != 0;
            }
        }
        return false;
    }

    int compile_schedule(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                         const Update *updates, size_t changes, uint64_t objective,
                         uint8_t fwd_phase, CompiledMetalPlan &plan, std::vector<uint8_t> keep = {},
                         int tries = 1) {
        HE_TRY(ensure_scratch_for(slots, count));
        keep.resize(count); // slots that earlier tries showed must be computed as written
        bool retry = false;

        // Fix pool_active fusion cliff: keep fusion & dead-slot elision active under buffer pooling
        // by verifying non-overlapping active slot buffers around multi-slot fusions!
        const bool allow_full_fusion = elide_dead;
        const bool eff_elide = elide_dead;

        MetalScheduleState st(slots, count, training, eff_elide, updates, changes, objective,
                              allow_full_fusion, keep);
        plan.training = training;
        plan.has_mps = false;
        plan.has_custom = false;
        plan.owns_copies = false;
        plan.skip_initial_invalid_clear = false;
        plan.steps.clear();
        plan.param_arena.clear();
        plan.buf_arena.clear();
        plan.off_arena.clear();
        plan.owned_bufs.clear();
        plan.use_ro_res.clear();
        plan.use_rw_res.clear();
        plan.icb = nil;
        plan.icb_param_buf = nil;
        plan.icb_count = 0;
        plan.icb_res.clear();

        if (training && allow_full_fusion && eff_elide && !pool_active &&
            try_fuse_mlp2_train(plan, st, changes)) {
            return HE_OK;
        }

        auto try_fuse_all = [&](uint64_t &idx) -> bool {
            return try_fuse_flash_attn_fwd(plan, st, idx) ||
                   try_fuse_flash_attn_bwd(plan, st, idx) ||
                   try_fuse_implicit_gemm_conv2d(plan, st, idx) ||
                   try_fuse_residual_layernorm_fwd(plan, st, idx) ||
                   try_fuse_layernorm_fwd(plan, st, idx) ||
                   try_fuse_layernorm_bwd(plan, st, idx) ||
                   try_fuse_residual_rmsnorm_fwd(plan, st, idx) ||
                   try_fuse_rmsnorm_fwd(plan, st, idx) ||
                   try_fuse_rmsnorm_bwd(plan, st, idx) ||
                   try_fuse_cross_entropy_rows(plan, st, idx) ||
                   try_fuse_scale_mask_softmax(plan, st, idx) ||
                   try_fuse_softmax(plan, st, idx) ||
                   try_fuse_softmax_bwd(plan, st, idx) ||
                   try_fuse_matmul(plan, st, idx) ||
                   try_fuse_swiglu(plan, st, idx) ||
                   try_fuse_bias_permute_0213(plan, st, idx) ||
                   try_fuse_mse_fwd_bwd(plan, st, idx) ||
                   try_fuse_relu_bwd(plan, st, idx) ||
                   try_fuse_adam_multi(plan, st, idx) ||
                   try_fuse_adam_powers(plan, st, idx) ||
                   try_fuse_adam_step(plan, st, idx) ||
                   try_fuse_amsgrad_step(plan, st, idx) ||
                   try_fuse_rmsprop_step(plan, st, idx) ||
                   try_fuse_adagrad_step(plan, st, idx) ||
                   try_fuse_lion_step(plan, st, idx) ||
                   try_fuse_sgd_multi(plan, st, idx) ||
                   try_fuse_sgd_step(plan, st, idx) ||
                   try_fuse_chained_reduce(plan, st, idx) ||
                   try_fuse_broadcast_unary(plan, st, idx) ||
                   try_fuse_scale_add_row(plan, st, idx) ||
                   try_fuse_scalar_op_fill(plan, st, idx) ||
                   try_fuse_elem_chain(plan, st, idx) ||
                   try_fuse_flat_pair(plan, st, idx);
        };

        // Pool-safe fusion wrapper: checks for aliasing across the fused window and rolls back cleanly if unsafe.
        auto try_pooled_fuse = [&](uint64_t &idx) -> bool {
            if (!pool_active) return try_fuse_all(idx);
            const uint64_t saved_i = idx;
            const size_t saved_steps = plan.steps.size();
            const size_t saved_params = plan.param_arena.size();
            const size_t saved_bufs = plan.buf_arena.size();
            const size_t saved_offs = plan.off_arena.size();
            if (!try_fuse_all(idx)) return false;
            const uint64_t bad = st.pool_conflict(saved_i, idx - 1);
            if (bad == count) return true;
            if (st.flash_match_idx[saved_i] >= 0 || st.flash_bwd_match_idx[saved_i] >= 0) {
                keep[bad] = retry = true; // attention also elides slots outside its window
                return true;
            }
            plan.steps.resize(saved_steps);
            plan.param_arena.resize(saved_params);
            plan.buf_arena.resize(saved_bufs);
            plan.off_arena.resize(saved_offs);
            for (uint64_t k = saved_i; k < idx; ++k) {
                st.elided_slots[k] = st.elide_op[k] | st.elide_transpose[k];
                st.checked[k] = 0;
            }
            idx = saved_i;
            return false;
        };

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF || st.elide_transpose[i] || st.elide_op[i]) {
                ++i;
                continue;
            }

            if (allow_full_fusion) {
                if (try_pooled_fuse(i)) {
                    continue;
                }
            }

            if (pool_active && allow_full_fusion) {
                const uint64_t bad = st.pool_conflict(i, i);
                if (bad < count) keep[bad] = retry = true;
            }

            uint64_t a_slot = has_a_operand(s) ? st.eff_a[i] : 0;
            uint64_t b_slot = has_b_operand(s) ? st.eff_b[i] : 0;
            const uint64_t c_slot = has_c_operand(s) ? st.eff_c[i] : 0;
            bool trans_a = false;
            bool trans_b = false;
            if (s.op == HE_MATMUL) {
                if (st.elide_transpose[a_slot]) {
                    trans_a = true;
                    a_slot = st.eff_a[a_slot];
                }
                if (st.elide_transpose[b_slot]) {
                    trans_b = true;
                    b_slot = st.eff_a[b_slot];
                }
            }
            HE_TRY(emit_slot(plan, slots, i, a_slot, b_slot, c_slot, trans_a, trans_b));
            ++i;
        }
        if (retry) {
            if (tries == 16) keep.assign(count, 1); // each try may show only one more slot: stop and rewrite nothing
            return compile_schedule(slots, count, training, elide_dead, updates, changes, objective, fwd_phase, plan,
                                    std::move(keep), tries + 1);
        }

        if (!training && eff_elide) {
            plan.elided_slots = st.elided_slots;
            record_forward_mask(count, fwd_phase, st.elided_slots);
        }

        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (st.checked[src]) continue;
                const uint32_t dt = slots[src].dtype;
                if (!is_float_dtype(dt)) continue;
                id<MTLBuffer> buf_src = nil;
                NSUInteger off_src = 0;
                if (!resolve(slots[src].raw(), buf_src, off_src)) return HE_INVALID;
                BufBinding bs[2] = {{buf_src, off_src, 0}, {invalid_buf, 0, 1}};
                if (dt == HE_DTYPE_F32) {
                    CountParams fp{slots[src].spec.count, is_aligned16(off_src) ? 1ULL : 0ULL};
                    add_compute_1d(plan, pso_finite, bs, 2, &fp, sizeof(fp), 2, (fp.count + 3ULL) >> 2);
                } else {
                    FiniteTypedParams fp{slots[src].spec.count, dt, 0u};
                    add_compute_1d(plan, pso_finite_typed, bs, 2, &fp, sizeof(fp), 2, fp.count);
                }
            }

            id<MTLBuffer> buf_obj = nil;
            NSUInteger off_obj = 0;
            if (!resolve(slots[objective].raw(), buf_obj, off_obj)) return HE_INVALID;
            BufBinding bs[3] = {{invalid_buf, 0, 0}, {buf_obj, off_obj, 1}, {val_buf, 0, 2}};
            FiniteTypedParams vp{1u, slots[objective].dtype, 0u};
            add_compute_grid(plan, pso_pack_validation, bs, 3, &vp, sizeof(vp), 3,
                             MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
        }
        return HE_OK;
    }

    // Build GPU Indirect Command Buffer (MTLIndirectCommandBuffer) for cached pure-compute plans
    // so repeated executions replay the entire dispatch sequence in one GPU command with zero CPU loop!
    void build_icb_for_plan(CompiledMetalPlan &plan) {
        if (!has_icb || plan.has_mps || plan.has_custom || plan.steps.empty() ||
            plan.steps.size() > 4096u) {
            return;
        }
        constexpr NSUInteger kMaxIcbBindings = 16u;
        for (const auto &step : plan.steps) {
            if (step.kind != StepKind::Compute || step.uses_gpu_addr || !step.pso ||
                step.param2_len > 0 || step.num_bufs >= kMaxIcbBindings ||
                (step.param_len > 0 && step.param_index >= kMaxIcbBindings) ||
                !step.pso.supportIndirectCommandBuffers) {
                return;
            }
        }
        @autoreleasepool {
            id<MTLBuffer> pbuf = nil;
            if (!plan.param_arena.empty()) {
                pbuf = [device newBufferWithBytes:plan.param_arena.data()
                                           length:plan.param_arena.size()
                                          options:MTLResourceStorageModeShared];
                if (!pbuf) return;
            }
            MTLIndirectCommandBufferDescriptor *desc = [MTLIndirectCommandBufferDescriptor new];
            desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
            desc.inheritBuffers = NO;
            desc.inheritPipelineState = NO;
            desc.maxKernelBufferBindCount = kMaxIcbBindings;

            id<MTLIndirectCommandBuffer> icb =
                [device newIndirectCommandBufferWithDescriptor:desc
                                               maxCommandCount:plan.steps.size()
                                                       options:MTLResourceStorageModeShared];
            if (!icb) return;

            std::vector<id<MTLResource> __unsafe_unretained> res_list;
            auto add_res = [&](id<MTLBuffer> b) {
                if (!b) return;
                id<MTLResource> __unsafe_unretained r = b;
                for (auto x : res_list) if (x == r) return;
                res_list.push_back(r);
            };
            add_res(pbuf);

            for (size_t idx = 0; idx < plan.steps.size(); ++idx) {
                const auto &step = plan.steps[idx];
                id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:idx];
                [cmd setComputePipelineState:step.pso];
                for (uint32_t k = 0; k < step.num_bufs; ++k) {
                    id<MTLBuffer> b = plan.buf_arena[step.buf_start + k];
                    NSUInteger o = plan.off_arena[step.buf_start + k];
                    [cmd setKernelBuffer:b offset:o atIndex:k];
                    add_res(b);
                }
                if (step.param_len > 0 && pbuf) {
                    [cmd setKernelBuffer:pbuf offset:step.param_off atIndex:step.param_index];
                }
                if (idx > 0) {
                    [cmd setBarrier];
                }
                [cmd concurrentDispatchThreadgroups:step.grid_size
                              threadsPerThreadgroup:step.tg_size];
            }
            plan.icb = icb;
            plan.icb_param_buf = pbuf;
            plan.icb_count = static_cast<NSUInteger>(plan.steps.size());
            plan.icb_res = std::move(res_list);
        }
    }

    int run_plan(const CompiledMetalPlan &plan) {
        @autoreleasepool {
            if (plan.steps.empty()) return HE_OK;
            id<MTLCommandBuffer> prev_cmd = nil;
            if (plan.training && !plan.skip_initial_invalid_clear) {
                HE_TRY(sync());
                *static_cast<int32_t *>(invalid_buf.contents) = 0;
            } else if (active_cmd) {
                // Single MTLCommandQueue guarantees FIFO execution & full coherence;
                // retain prior committed handle locally until a new CB is committed!
                commit_cmd();
                prev_cmd = active_cmd;
                active_cmd = nil;
                cmd_committed = false;
            }
            auto restore_on_err = [&](int rc) -> int {
                if (!active_cmd && prev_cmd) {
                    active_cmd = prev_cmd;
                    cmd_committed = true;
                }
                return rc;
            };

            // Fast GPU Indirect Command Buffer (ICB) single-call replay path!
            if (plan.icb && plan.icb_count > 0) {
                const int rc = ensure_enc(false);
                if (rc != HE_OK) return restore_on_err(rc);
                if (!plan.icb_res.empty()) {
                    [active_enc useResources:plan.icb_res.data()
                                       count:plan.icb_res.size()
                                       usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                }
                [active_enc executeCommandsInBuffer:plan.icb
                                          withRange:NSMakeRange(0, plan.icb_count)];
                commit_cmd();
                if (!active_cmd && prev_cmd) {
                    active_cmd = prev_cmd;
                    cmd_committed = true;
                }
                return HE_OK;
            }
            const bool unretained = !plan.has_mps && !plan.has_custom && !plan.owns_copies;
            id<MTLComputePipelineState> __unsafe_unretained last_pso = nil;
            bool bound_indirect_res = false;
            const uint8_t *arena = plan.param_arena.data();
            const auto *buf_arena = plan.buf_arena.data();
            const auto *off_arena = plan.off_arena.data();

            for (const auto &step : plan.steps) {
                if (step.kind == StepKind::Compute) {
                    const int rc = ensure_enc(unretained);
                    if (rc != HE_OK) return restore_on_err(rc);
                    if (!bound_indirect_res) {
                        if (!plan.use_ro_res.empty()) {
                            [active_enc useResources:plan.use_ro_res.data()
                                               count:plan.use_ro_res.size()
                                               usage:MTLResourceUsageRead];
                        }
                        if (!plan.use_rw_res.empty()) {
                            [active_enc useResources:plan.use_rw_res.data()
                                               count:plan.use_rw_res.size()
                                               usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                        }
                        bound_indirect_res = true;
                    }
                    if (step.uses_gpu_addr) {
                        [active_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    if (step.pso != last_pso) {
                        [active_enc setComputePipelineState:step.pso];
                        last_pso = step.pso;
                    }
                    if (step.num_bufs > 0) {
                        [active_enc setBuffers:(buf_arena + step.buf_start)
                                       offsets:(off_arena + step.buf_start)
                                     withRange:NSMakeRange(0, step.num_bufs)];
                    }
                    if (step.param_len > 0) {
                        [active_enc setBytes:(arena + step.param_off)
                                      length:step.param_len
                                     atIndex:step.param_index];
                    }
                    if (step.param2_len > 0) {
                        [active_enc setBytes:step.param2_bytes
                                      length:step.param2_len
                                     atIndex:step.param2_index];
                    }
                    [active_enc dispatchThreadgroups:step.grid_size
                               threadsPerThreadgroup:step.tg_size];
                    if (step.uses_gpu_addr) {
                        [active_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                } else if (step.kind == StepKind::MpsMatmul) {
                    end_enc();
                    last_pso = nil;
                    bound_indirect_res = false;
                    const int rc = ensure_cmd(false);
                    if (rc != HE_OK) return restore_on_err(rc);
                    step.mm.batchStart = 0;
                    step.mm.batchSize = step.mps_batches;
                    [step.mm encodeToCommandBuffer:active_cmd
                                        leftMatrix:step.mA
                                       rightMatrix:step.mB
                                      resultMatrix:step.mC];
                } else {
                    if (!active_cmd && prev_cmd) {
                        active_cmd = prev_cmd;
                        cmd_committed = true;
                        prev_cmd = nil;
                    }
                    commit_cmd();
                    HE_TRY(sync());
                    last_pso = nil;
                    bound_indirect_res = false;
                    HemeCustomOpArgs args{};
                    args.spec = &step.custom_spec;
                    args.a = step.custom_a;
                    args.b = step.custom_b;
                    args.c = step.custom_c;
                    args.out = step.custom_out;
                    args.a_dtype = step.custom_a_dtype;
                    args.b_dtype = step.custom_b_dtype;
                    args.c_dtype = step.custom_c_dtype;
                    args.out_dtype = step.custom_out_dtype;
                    args.a_count = step.custom_a_count;
                    args.b_count = step.custom_b_count;
                    args.c_count = step.custom_c_count;
                    args.stream = (__bridge void *)queue;
                    args.device = device_ordinal;
                    HE_TRY(step.custom_fn(&args, step.custom_user));
                }
            }
            commit_cmd();
            if (!active_cmd && prev_cmd) {
                active_cmd = prev_cmd;
                cmd_committed = true;
            }
            return HE_OK;
        }
    }

    template <class Fn>
    int replay(ReplayKey key, Fn &&fn) {
        for (const auto &plan : plan_cache) {
            if (plan.key == key) {
                if (!plan.training && !plan.elided_slots.empty()) {
                    const bool hit =
                        active_fwd_idx < forward_masks.size() &&
                        forward_masks[active_fwd_idx].count == plan.key.index &&
                        forward_masks[active_fwd_idx].phase == plan.key.phase;
                    if (!hit) {
                        record_forward_mask(plan.key.index, plan.key.phase, plan.elided_slots);
                    }
                }
                return run_plan(plan);
            }
        }
        has_recording_key = true;
        recording_key = key;
        const int rc = fn();
        has_recording_key = false;
        return rc;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t phase) {
        @autoreleasepool {
            CompiledMetalPlan plan;
            HE_TRY(compile_schedule(slots, count, false, true, nullptr, 0, 0, phase, plan));
            HE_TRY(run_plan(plan));
            if (has_recording_key && !recording_key.training &&
                recording_key.index == count && recording_key.phase == phase) {
                plan.key = recording_key;
                build_icb_for_plan(plan);
                if (plan_cache.size() >= 32u) {
                    HE_TRY(sync());
                    plan_cache.erase(plan_cache.begin());
                }
                plan_cache.push_back(std::move(plan));
            }
            return HE_OK;
        }
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        @autoreleasepool {
            CompiledMetalPlan plan;
            HE_TRY(compile_schedule(slots, count, false, false, nullptr, 0, 0, 0, plan));
            return run_plan(plan);
        }
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        @autoreleasepool {
            CompiledMetalPlan plan;
            HE_TRY(compile_schedule(slots, size, true, true, updates, changes, objective, 0, plan));
            HE_TRY(run_plan(plan));
            if (has_recording_key && recording_key.training && recording_key.index == objective) {
                plan.key = recording_key;
                build_icb_for_plan(plan);
                if (plan_cache.size() >= 32u) {
                    HE_TRY(sync());
                    plan_cache.erase(plan_cache.begin());
                }
                plan_cache.push_back(std::move(plan));
            }
            return HE_OK;
        }
    }

    int finish_validation(float *loss) {
        HE_TRY(sync());
        const auto *hv = static_cast<const HostValidation *>(val_buf.contents);
        *loss = hv->loss;
        return hv->failed ? HE_NONFINITE : HE_OK;
    }

    int begin_profile(const Slot *slots, uint64_t count) {
        HE_TRY(sync());
        return ensure_scratch_for(slots, count);
    }

    int profile_step(const Slot *slots, uint64_t idx, const HemeSpec &s,
                     const float *, const float *, const float *, float *,
                     uint64_t *elapsed_ns) {
        @autoreleasepool {
            HE_TRY(sync());
            CompiledMetalPlan plan;
            HE_TRY(emit_slot(plan, slots, idx, s.a, s.b, s.c, false, false));
            const auto t0 = std::chrono::steady_clock::now();
            HE_TRY(run_plan(plan));
            id<MTLCommandBuffer> cmd = active_cmd;
            HE_TRY(sync());
            const auto t1 = std::chrono::steady_clock::now();
            const double gpu_s = cmd ? (cmd.GPUEndTime - cmd.GPUStartTime) : 0.0;
            if (gpu_s > 0.0) {
                *elapsed_ns = static_cast<uint64_t>(gpu_s * 1.0e9 + 0.5);
            } else {
                *elapsed_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            }
            return HE_OK;
        }
    }

    // --- Unified-memory Collectives (local & multi-rank) ---

    static int allreduce_mean(Metal **runtimes, float **buffers, size_t world_size, uint64_t count) {
        if (!runtimes || !buffers || world_size == 0) return HE_INVALID;
        for (size_t r = 0; r < world_size; ++r) {
            if (!runtimes[r] || !buffers[r]) return HE_INVALID;
            HE_TRY(runtimes[r]->sync());
        }
        std::vector<void *> ptrs(world_size);
        for (size_t r = 0; r < world_size; ++r) ptrs[r] = static_cast<void *>(buffers[r]);
        return host_reduce_in_place(ptrs.data(), world_size, count, HE_DTYPE_F32, HE_REDUCE_OP_MEAN);
    }

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return MetalCommRegistry::instance().create_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        std::shared_ptr<HostCommGroup> grp;
        HE_TRY(MetalCommRegistry::instance().join(world_size, rank, unique_id, id_len, grp));
        auto *c = new (std::nothrow) HostComm{std::move(grp), world_size, rank};
        if (!c) {
            MetalCommRegistry::instance().leave(grp, rank);
            return HE_ALLOC;
        }
        *comm_out = c;
        return HE_OK;
    }

    static int comm_destroy(void *comm) {
        auto *c = static_cast<HostComm *>(comm);
        if (c) {
            if (c->group) MetalCommRegistry::instance().leave(c->group, c->rank);
            delete c;
        }
        return HE_OK;
    }

    template <class OpFn>
    static int run_two_slot_coll(void *comm, Metal **runtimes, void *const *send_bufs,
                                 void **recv_bufs, size_t world_size, OpFn &&op) {
        for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->sync());
        if (comm != nullptr) {
            auto *mc = static_cast<HostComm *>(comm);
            return mc->group->rendezvous(
                mc->rank, {send_bufs[0]}, recv_bufs[0],
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &all_recvs) -> int {
                    const size_t ws = static_cast<size_t>(mc->world_size);
                    std::vector<void *> sb(ws);
                    for (size_t r = 0; r < ws; ++r) sb[r] = all_sends[r][0];
                    return op(sb.data(), all_recvs.data(), ws);
                });
        }
        return op(send_bufs, recv_bufs, world_size);
    }

    static int collective_allreduce(void *comm, Metal **runtimes, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->sync());
        if (comm != nullptr) {
            auto *mc = static_cast<HostComm *>(comm);
            std::vector<void *> my_slots(buffers, buffers + slot_count);
            return mc->group->rendezvous(
                mc->rank, std::move(my_slots), nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(mc->world_size);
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
        }
        std::vector<void *> per_rank(world_size);
        for (size_t s = 0; s < slot_count; ++s) {
            for (size_t r = 0; r < world_size; ++r) {
                per_rank[r] = buffers[r * slot_count + s];
            }
            HE_TRY(host_reduce_in_place(per_rank.data(), world_size, counts[s],
                                        dtypes[s], reduce_op));
        }
        return HE_OK;
    }

    static int collective_broadcast(void *comm, Metal **runtimes, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->sync());
        if (comm != nullptr) {
            auto *mc = static_cast<HostComm *>(comm);
            if (root < 0 || root >= mc->world_size) return HE_INVALID;
            return mc->group->rendezvous(
                mc->rank, {buffers[0]}, nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(mc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t r = 0; r < ws; ++r) per_rank[r] = all_sends[r][0];
                    return host_broadcast_bufs(per_rank.data(), ws, count, dtype, root);
                });
        }
        return host_broadcast_bufs(buffers, world_size, count, dtype, root);
    }

    static int collective_allgather(void *comm, Metal **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        return run_two_slot_coll(
            comm, runtimes, send_bufs, recv_bufs, world_size,
            [&](void *const *sb, void *const *rb, size_t ws) -> int {
                if (recv_count != send_count * static_cast<uint64_t>(ws)) return HE_INVALID;
                return host_allgather_bufs(sb, rb, ws, send_count, dtype);
            });
    }

    static int collective_reduce_scatter(void *comm, Metal **runtimes, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        return run_two_slot_coll(
            comm, runtimes, send_bufs, recv_bufs, world_size,
            [&](void *const *sb, void *const *rb, size_t ws) -> int {
                if (send_count != recv_count * static_cast<uint64_t>(ws)) return HE_INVALID;
                return host_reduce_scatter_bufs(sb, rb, ws, recv_count, dtype, reduce_op);
            });
    }

    static int collective_alltoall(void *comm, Metal **runtimes, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        return run_two_slot_coll(
            comm, runtimes, send_bufs, recv_bufs, world_size,
            [&](void *const *sb, void *const *rb, size_t ws) -> int {
                return host_alltoall_bufs(sb, rb, ws, total_count, dtype);
            });
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *mc = static_cast<HostComm *>(comm);
        if (!mc || !mc->group || peer_rank < 0 || peer_rank >= mc->world_size) return HE_INVALID;
        HE_TRY(sync());
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload(static_cast<size_t>(bytes));
        if (bytes > 0) std::memcpy(payload.data(), buf, static_cast<size_t>(bytes));
        mc->group->p2p_push(mc->rank, peer_rank, std::move(payload));
        return HE_OK;
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *mc = static_cast<HostComm *>(comm);
        if (!mc || !mc->group || peer_rank < 0 || peer_rank >= mc->world_size) return HE_INVALID;
        HE_TRY(sync());
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload;
        HE_TRY(mc->group->p2p_pop(peer_rank, mc->rank, static_cast<size_t>(bytes), payload));
        if (bytes > 0) std::memcpy(buf, payload.data(), static_cast<size_t>(bytes));
        return HE_OK;
    }

    // --- ABI v4.1 Streams, Shared Events, Async Execution & Transfers ---

    int stream_create(void **stream_out) {
        if (!stream_out || !device) return HE_INVALID;
        @autoreleasepool {
            id<MTLCommandQueue> q = [device newCommandQueue];
            if (!q) return HE_DEVICE;
            auto *ms = new (std::nothrow) MetalStream{};
            if (!ms) return HE_ALLOC;
            ms->queue = q;
            ms->device = device_ordinal;
            *stream_out = ms;
            return HE_OK;
        }
    }

    int stream_destroy(void *s) {
        if (!s) return HE_OK;
        @autoreleasepool {
            auto *ms = static_cast<MetalStream *>(s);
            if (ms->last_cmd) [ms->last_cmd waitUntilCompleted];
            delete ms;
            return HE_OK;
        }
    }

    int stream_sync(void *s) {
        @autoreleasepool {
            if (!s) return sync();
            auto *ms = static_cast<MetalStream *>(s);
            if (ms->last_cmd) {
                [ms->last_cmd waitUntilCompleted];
                const bool ok = (ms->last_cmd.status == MTLCommandBufferStatusCompleted);
                ms->last_cmd = nil;
                return ok ? HE_OK : HE_DEVICE;
            }
            id<MTLCommandBuffer> cb = [ms->queue commandBuffer];
            if (!cb) return HE_DEVICE;
            [cb commit];
            [cb waitUntilCompleted];
            return (cb.status == MTLCommandBufferStatusCompleted) ? HE_OK : HE_DEVICE;
        }
    }

    int event_create(void **event_out) {
        if (!event_out || !device) return HE_INVALID;
        @autoreleasepool {
            id<MTLSharedEvent> ev = [device newSharedEvent];
            if (!ev) return HE_DEVICE;
            auto *me = new (std::nothrow) MetalEvent{};
            if (!me) return HE_ALLOC;
            me->event = ev;
            me->device = device_ordinal;
            *event_out = me;
            return HE_OK;
        }
    }

    int event_destroy(void *ev) {
        if (!ev) return HE_OK;
        @autoreleasepool {
            delete static_cast<MetalEvent *>(ev);
            return HE_OK;
        }
    }

    int event_record(void *ev, void *s) {
        if (!ev) return HE_INVALID;
        @autoreleasepool {
            auto *me = static_cast<MetalEvent *>(ev);
            const uint64_t sig = me->value.fetch_add(1, std::memory_order_acq_rel) + 1;
            id<MTLCommandQueue> target_q = queue;
            MetalStream *ms = static_cast<MetalStream *>(s);
            if (ms) {
                target_q = ms->queue;
            } else {
                commit_cmd();
            }
            id<MTLCommandBuffer> cb = [target_q commandBuffer];
            if (!cb) return HE_DEVICE;
            [cb encodeSignalEvent:me->event value:sig];
            [cb commit];
            if (ms) {
                ms->last_cmd = cb;
            } else {
                active_cmd = cb;
                cmd_committed = true;
            }
            return HE_OK;
        }
    }

    int event_wait(void *s, void *ev) {
        if (!ev) return HE_INVALID;
        @autoreleasepool {
            auto *me = static_cast<MetalEvent *>(ev);
            const uint64_t target = me->value.load(std::memory_order_acquire);
            if (target == 0) return HE_OK;
            id<MTLCommandQueue> target_q = queue;
            MetalStream *ms = static_cast<MetalStream *>(s);
            if (ms) {
                target_q = ms->queue;
            } else {
                commit_cmd();
            }
            id<MTLCommandBuffer> cb = [target_q commandBuffer];
            if (!cb) return HE_DEVICE;
            [cb encodeWaitForEvent:me->event value:target];
            [cb commit];
            if (ms) {
                ms->last_cmd = cb;
            } else {
                active_cmd = cb;
                cmd_committed = true;
            }
            return HE_OK;
        }
    }

    int execute_forward_async(const Slot *slots, uint64_t count, uint8_t phase, void *s) {
        @autoreleasepool {
            MetalStream *ms = static_cast<MetalStream *>(s);
            if (!ms) return execute_forward(slots, count, phase);
            commit_cmd();
            id<MTLCommandQueue> saved_q = queue;
            id<MTLCommandBuffer> saved_cmd = active_cmd;
            bool saved_committed = cmd_committed;
            queue = ms->queue;
            active_cmd = nil;
            cmd_committed = false;
            const int rc = execute_forward(slots, count, phase);
            ms->last_cmd = active_cmd;
            queue = saved_q;
            active_cmd = saved_cmd;
            cmd_committed = saved_committed;
            return rc;
        }
    }

    int execute_train_async(const Slot *slots, uint64_t size,
                            const Update *updates, size_t changes, uint64_t objective,
                            void *s, float *loss_out) {
        @autoreleasepool {
            MetalStream *ms = static_cast<MetalStream *>(s);
            if (!ms) {
                HE_TRY(execute_train(slots, size, updates, changes, objective));
                float loss = 0.0f;
                const int rc = finish_validation(&loss);
                if (loss_out) *loss_out = loss;
                return rc;
            }
            commit_cmd();
            id<MTLCommandQueue> saved_q = queue;
            id<MTLCommandBuffer> saved_cmd = active_cmd;
            bool saved_committed = cmd_committed;
            queue = ms->queue;
            active_cmd = nil;
            cmd_committed = false;
            int rc = execute_train(slots, size, updates, changes, objective);
            ms->last_cmd = active_cmd;
            if (rc == HE_OK) {
                if (ms->last_cmd) [ms->last_cmd waitUntilCompleted];
                const auto *hv = static_cast<const HostValidation *>(val_buf.contents);
                if (loss_out) *loss_out = hv->loss;
                if (hv->failed) rc = HE_NONFINITE;
            }
            queue = saved_q;
            active_cmd = saved_cmd;
            cmd_committed = saved_committed;
            return rc;
        }
    }

    int write_bytes_async(void *dst, const uint8_t *src, size_t bytes, void *s) {
        if (bytes > 0 && (!dst || !src)) return HE_INVALID;
        HE_TRY(stream_sync(s));
        if (bytes > 0) std::memcpy(dst, src, bytes);
        return HE_OK;
    }

    int read_bytes_async(const void *src, uint8_t *dst, size_t bytes, void *s) {
        if (bytes > 0 && (!src || !dst)) return HE_INVALID;
        HE_TRY(stream_sync(s));
        if (bytes > 0) std::memcpy(dst, src, bytes);
        return HE_OK;
    }

    int collective_wait(void *, void *s) {
        return stream_sync(s);
    }

    int collective_poll(void *, int32_t *done_out) {
        if (!done_out) return HE_INVALID;
        *done_out = 1;
        return HE_OK;
    }

    // --- ABI v4.1 Persistent Device Buffers, Eager Dispatch, DLPack & Shared-Memory IPC ---

    static Metal *eager_runtime_for(int32_t dev) {
        static std::mutex &mu = *new std::mutex;
        static auto &runtimes = *new std::unordered_map<int32_t, std::unique_ptr<Metal>>;
        std::lock_guard<std::mutex> lk(mu);
        auto it = runtimes.find(dev);
        if (it != runtimes.end()) return it->second.get();
        auto rt = std::make_unique<Metal>();
        if (rt->init(dev) != HE_OK) return nullptr;
        Metal *ptr = rt.get();
        runtimes.emplace(dev, std::move(rt));
        return ptr;
    }

    static std::mutex &eager_exec_mutex() {
        static std::mutex &mu = *new std::mutex;
        return mu;
    }

    static int buf_alloc(int32_t dev, uint64_t count, uint32_t dtype, void **buf_out) {
        if (!buf_out || !is_valid_dtype(dtype)) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            if (dev < 0 || static_cast<NSUInteger>(dev) >= devs.count) return HE_DEVICE;
            id<MTLDevice> d = devs[static_cast<NSUInteger>(dev)];
            const size_t alloc_len = static_cast<size_t>(bytes < 16ULL ? 16ULL : bytes);
            id<MTLBuffer> mb = [d newBufferWithLength:alloc_len
                                              options:MTLResourceStorageModeShared];
            if (!mb || !mb.contents) return HE_ALLOC;
            auto *h = new (std::nothrow) MetalDeviceBuf{};
            if (!h) return HE_ALLOC;
            h->buf = mb;
            h->contents = mb.contents;
            h->device = dev;
            h->count = count;
            h->dtype = dtype;
            h->byte_size = bytes;
            MetalDeviceBufRegistry::instance().add(h);
            *buf_out = h;
            return HE_OK;
        }
    }

    static void buf_free(void *buf) {
        if (!buf) return;
        @autoreleasepool {
            auto *h = static_cast<MetalDeviceBuf *>(buf);
            MetalDeviceBufRegistry::instance().remove(h);
            // A cached plan can keep the MTLBuffer, and so the mapping, alive for longer.
            if (h->shm) h->shm->revoke();
            delete h;
        }
    }

    static int buf_write(void *buf, const uint8_t *data, size_t byte_len) {
        auto *h = static_cast<MetalDeviceBuf *>(buf);
        if (!h || !h->contents || byte_len > h->byte_size) return HE_INVALID;
        if (byte_len > 0 && !data) return HE_INVALID;
        if (byte_len > 0) std::memcpy(h->contents, data, byte_len);
        return HE_OK;
    }

    static int buf_read(void *buf, uint8_t *data, size_t byte_len) {
        auto *h = static_cast<MetalDeviceBuf *>(buf);
        if (!h || !h->contents || byte_len > h->byte_size) return HE_INVALID;
        if (byte_len > 0 && !data) return HE_INVALID;
        if (byte_len > 0) std::memcpy(data, h->contents, byte_len);
        return HE_OK;
    }

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_off,
                            void *src_buf, uint64_t src_off, size_t byte_len) {
        auto *d = static_cast<MetalDeviceBuf *>(dst_buf);
        auto *s = static_cast<MetalDeviceBuf *>(src_buf);
        if (!d || !s || !d->contents || !s->contents) return HE_INVALID;
        if (dst_off > d->byte_size || byte_len > d->byte_size - dst_off) return HE_INVALID;
        if (src_off > s->byte_size || byte_len > s->byte_size - src_off) return HE_INVALID;
        if (byte_len > 0) {
            std::memmove(static_cast<uint8_t *>(d->contents) + dst_off,
                         static_cast<const uint8_t *>(s->contents) + src_off, byte_len);
        }
        return HE_OK;
    }

    static void *buf_raw_ptr(void *buf) {
        auto *h = static_cast<MetalDeviceBuf *>(buf);
        return h ? h->contents : nullptr;
    }

    static bool buf_meta(void *buf, int32_t &dev, uint64_t &count,
                         uint32_t &dtype, uint64_t &bytes) {
        auto *h = static_cast<MetalDeviceBuf *>(buf);
        if (!h) return false;
        dev = h->device;
        count = h->count;
        dtype = h->dtype;
        bytes = h->byte_size;
        return true;
    }

    static int copy_slot_d2d(Metal *dst_rt, void *dst, Metal *src_rt, const void *src, size_t bytes) {
        if (bytes == 0) return HE_OK;
        if (!dst || !src) return HE_INVALID;
        if (src_rt) HE_TRY(src_rt->sync());
        if (dst_rt && dst_rt != src_rt) HE_TRY(dst_rt->sync());
        std::memmove(dst, src, bytes);
        return HE_OK;
    }

    static int exec_eager_op(int32_t dev, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t eager_math_mode) {
        if (!spec || !out_buf || in_count > 3) return HE_INVALID;
        std::lock_guard<std::mutex> lk(eager_exec_mutex());
        auto *ob = static_cast<MetalDeviceBuf *>(out_buf);
        if (ob->device != dev) return HE_INVALID;
        Slot slots[4]{};
        for (size_t k = 0; k < in_count; ++k) {
            auto *ib = static_cast<MetalDeviceBuf *>(in_bufs[k]);
            if (!ib || ib->device != dev) return HE_INVALID;
            HemeSpec ls{};
            ls.op = HE_LEAF;
            ls.count = ib->count;
            ls.dtype = ib->dtype;
            slots[k] = Slot{ls, static_cast<float *>(ib->contents), ib->dtype, ib->byte_size};
        }
        HemeSpec out_spec = *spec;
        out_spec.dtype = ob->dtype;
        if (!valid(out_spec, slots, in_count, 0, true, ob->dtype)) return HE_INVALID;
        if (out_spec.count != ob->count) return HE_INVALID;
        slots[in_count] = Slot{out_spec, static_cast<float *>(ob->contents), ob->dtype, ob->byte_size};

        Metal *rt = eager_runtime_for(dev);
        if (!rt) return HE_DEVICE;
        const HemeSessionOptions opt{eager_math_mode, 0, HE_DTYPE_F32};
        HE_TRY(rt->set_options(&opt));
        const uint64_t a_sl = has_a_operand(out_spec) ? out_spec.a : 0;
        const uint64_t b_sl = has_b_operand(out_spec) ? out_spec.b : 0;
        const uint64_t c_sl = has_c_operand(out_spec) ? out_spec.c : 0;
        @autoreleasepool {
            HE_TRY(rt->ensure_scratch_for(slots, in_count + 1));
            CompiledMetalPlan plan;
            HE_TRY(rt->emit_slot(plan, slots, in_count, a_sl, b_sl, c_sl));
            HE_TRY(rt->run_plan(plan));
            return rt->sync();
        }
    }

    static int host_alloc_pinned(int32_t, size_t byte_len, void **ptr_out) {
        if (!ptr_out) return HE_INVALID;
        const size_t sz = byte_len < 64 ? 64 : byte_len;
        void *p = nullptr;
        if (posix_memalign(&p, 4096, sz) != 0 || !p) return HE_ALLOC;
        *ptr_out = p;
        return HE_OK;
    }

    static int host_free_pinned(void *ptr) {
        std::free(ptr);
        return HE_OK;
    }

    static int dlpack_export(void *buf, const int64_t *shape, int32_t ndim, void **dl_managed_out) {
        auto *h = static_cast<MetalDeviceBuf *>(buf);
        if (!h) return HE_INVALID;
        // The first IPC export replaces `buf` and `contents` while it holds this lock.
        std::lock_guard<std::mutex> lk(eager_exec_mutex());
        if (!h->buf) return HE_INVALID;
        // The capsule holds its own reference, so the memory outlives `buf_free`.
        return dlpack_export_box(std::make_shared<id<MTLBuffer>>(h->buf), h->contents, kDLMetal,
                                 h->device, h->dtype, h->count, shape, ndim, true, dl_managed_out);
    }

    static int dlpack_import(int32_t dev, void *dl_managed, void **buf_out,
                             uint64_t *count_out, uint32_t *dtype_out) {
        auto *mt = static_cast<DLManagedTensor *>(dl_managed);
        if (!mt) return HE_INVALID;
        const DLTensor &t = mt->dl_tensor;
        if (t.device.device_type != kDLMetal && t.device.device_type != kDLCPU) {
            return HE_UNSUPPORTED;
        }
        uint32_t dt = 0;
        uint64_t count = 0, bytes = 0;
        HE_TRY(dlpack_parse_import(mt, dt, count, bytes));
        void *nb = nullptr;
        HE_TRY(buf_alloc(dev, count, dt, &nb));
        const int rc = buf_write(nb, static_cast<const uint8_t *>(t.data) + t.byte_offset,
                                 static_cast<size_t>(bytes));
        if (rc != HE_OK) { buf_free(nb); return rc; }
        if (mt->deleter) mt->deleter(mt); // A successful import consumes the capsule.
        *buf_out = nb;
        *count_out = count;
        *dtype_out = dt;
        return HE_OK;
    }

    // Wraps `region` without copying. The buffer keeps the mapping alive until Metal releases it.
    static id<MTLBuffer> shm_buffer(id<MTLDevice> d, const std::shared_ptr<ShmRegion> &region) {
        const std::shared_ptr<ShmRegion> keep = region;
        return [d newBufferWithBytesNoCopy:region->data()
                                    length:region->size()
                                   options:MTLResourceStorageModeShared
                               deallocator:^(void *, NSUInteger) { (void)keep; }];
    }

    // The first export moves the buffer into shared memory; later exports reuse it.
    static int ipc_export_handle(void *buf, uint8_t *handle_out, size_t *len_inout) {
        auto *h = static_cast<MetalDeviceBuf *>(buf);
        if (*len_inout < HEME_IPC_HANDLE_SIZE) return HE_INVALID;
        // Eager ops hold this lock while they use `contents`, which the first export replaces.
        std::lock_guard<std::mutex> lk(eager_exec_mutex());
        @autoreleasepool {
            // An imported buffer cannot be passed on once its exporter has freed it.
            if (h->shm && !h->shm->reachable()) return HE_INVALID;
            if (!h->shm) {
                NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
                if (h->device < 0 || static_cast<NSUInteger>(h->device) >= devs.count) return HE_DEVICE;
                auto region = ShmRegion::create(static_cast<size_t>(h->buf.length));
                if (!region) return HE_ALLOC;
                std::memcpy(region->data(), h->contents, static_cast<size_t>(h->byte_size));
                id<MTLBuffer> shared_mb = shm_buffer(devs[static_cast<NSUInteger>(h->device)], region);
                if (!shared_mb) return HE_ALLOC;
                MetalDeviceBufRegistry::instance().rebind(h, shared_mb, region->data());
                h->shm = std::move(region);
            }
            MetalIpcPayload payload{};
            std::memcpy(payload.magic, kMetalIpcMagic, sizeof(kMetalIpcMagic));
            payload.byte_size = h->byte_size;
            std::memcpy(payload.shm_name, h->shm->name().c_str(), h->shm->name().size());
            std::memset(handle_out, 0, HEME_IPC_HANDLE_SIZE);
            std::memcpy(handle_out, &payload, sizeof(payload));
            *len_inout = HEME_IPC_HANDLE_SIZE;
            return HE_OK;
        }
    }

    static int ipc_import_handle(int32_t dev, const uint8_t *handle, size_t len,
                                 uint64_t count, uint32_t dtype, void **buf_out) {
        if (len < HEME_IPC_HANDLE_SIZE) return HE_INVALID;
        MetalIpcPayload payload{};
        std::memcpy(&payload, handle, sizeof(payload));
        if (std::memcmp(payload.magic, kMetalIpcMagic, sizeof(kMetalIpcMagic)) != 0) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes) || bytes > payload.byte_size) return HE_INVALID;
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            if (dev < 0 || static_cast<NSUInteger>(dev) >= devs.count) return HE_DEVICE;
            auto region = ShmRegion::open(payload.shm_name, static_cast<size_t>(bytes));
            if (!region) return HE_INVALID;
            id<MTLBuffer> mb = shm_buffer(devs[static_cast<NSUInteger>(dev)], region);
            if (!mb) return HE_ALLOC;
            auto *h = new (std::nothrow) MetalDeviceBuf{};
            if (!h) return HE_ALLOC;
            h->buf = mb;
            h->contents = region->data();
            h->device = dev;
            h->count = count;
            h->dtype = dtype;
            h->byte_size = bytes;
            h->shm = std::move(region);
            MetalDeviceBufRegistry::instance().add(h);
            *buf_out = h;
            return HE_OK;
        }
    }
};

} // namespace
} // namespace heme

extern "C" HEME_API_EXPORT const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Metal>::api();
}
