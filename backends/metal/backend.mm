// Apple Metal + MetalPerformanceShaders (MPS) native ABI v4 backend for Heme.
// Compiles embedded MSL kernels at runtime via MTLDevice::newLibraryWithSource,
// caches compiled dispatch plans per ReplayKey, supports all ABI v4 dtypes/ops,
// zero-cast native FP16 MPS GEMM, FlashAttention/Conv2d/Norm/Softmax/Optimizer
// fusions, and local + multi-rank unified-memory collectives.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "../common/engine.hpp"
#include "metal_kernels.inc"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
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
constexpr uint32_t kMaxStepBufs = 20u;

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
    uint32_t pad;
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

struct LayerNormParams {
    uint64_t rows;
    uint64_t cols;
    uint32_t write_mask;
    uint32_t pad;
};

struct RmsNormParams {
    uint64_t rows;
    uint64_t cols;
    uint32_t write_mask;
    uint32_t pad;
};

struct NormBwdParams {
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

struct AdamParams {
    uint64_t count;
    uint32_t flags;
    uint32_t pad;
};

struct SgdParams {
    uint64_t count;
    uint32_t flags;
    uint32_t pad;
};

struct OptStepParams {
    uint64_t count;
    uint32_t flags;
    uint32_t pad;
};

static_assert(sizeof(ReducePartParams) == 32, "ReducePartParams layout mismatch");
static_assert(sizeof(CountParams) == 16, "CountParams layout mismatch");
static_assert(sizeof(HostValidation) == 8, "HostValidation layout mismatch");
static_assert(sizeof(CastParams) == 16, "CastParams layout mismatch");
static_assert(sizeof(GemmPrepParams) == 16, "GemmPrepParams layout mismatch");
static_assert(sizeof(FiniteTypedParams) == 16, "FiniteTypedParams layout mismatch");
static_assert(sizeof(QMatmulParams) == 48, "QMatmulParams layout mismatch");
static_assert(sizeof(Conv3dParams) == 112, "Conv3dParams layout mismatch");
static_assert(sizeof(Conv2dImplicitParams) == 128, "Conv2dImplicitParams layout mismatch");
static_assert(sizeof(GroupedGemmParams) == 48, "GroupedGemmParams layout mismatch");
static_assert(sizeof(PagedAttnParams) == 56, "PagedAttnParams layout mismatch");
static_assert(sizeof(FlashAttnParams) == 48, "FlashAttnParams layout mismatch");
static_assert(sizeof(LayerNormParams) == 24, "LayerNormParams layout mismatch");
static_assert(sizeof(RmsNormParams) == 24, "RmsNormParams layout mismatch");
static_assert(sizeof(NormBwdParams) == 24, "NormBwdParams layout mismatch");
static_assert(sizeof(SoftmaxFusedParams) == 32, "SoftmaxFusedParams layout mismatch");
static_assert(sizeof(SoftmaxBwdParams) == 24, "SoftmaxBwdParams layout mismatch");
static_assert(sizeof(AdamPowersParams) == 8, "AdamPowersParams layout mismatch");
static_assert(sizeof(AdamParams) == 16, "AdamParams layout mismatch");
static_assert(sizeof(SgdParams) == 16, "SgdParams layout mismatch");
static_assert(sizeof(OptStepParams) == 16, "OptStepParams layout mismatch");

// --- Unified-memory collective math and multi-rank communicator registry ---

inline double read_elem_f64(const void *buf, uint32_t dtype, uint64_t idx) {
    if (dtype == HE_DTYPE_I64) {
        return static_cast<double>(static_cast<const int64_t *>(buf)[idx]);
    }
    if (dtype == HE_DTYPE_I32) {
        return static_cast<double>(static_cast<const int32_t *>(buf)[idx]);
    }
    return static_cast<double>(load_scalar_as_f32(buf, dtype, idx));
}

inline void write_elem_f64(void *buf, uint32_t dtype, uint64_t idx, double v) {
    if (dtype == HE_DTYPE_I64) {
        static_cast<int64_t *>(buf)[idx] = static_cast<int64_t>(std::llround(v));
    } else if (dtype == HE_DTYPE_I32) {
        static_cast<int32_t *>(buf)[idx] = static_cast<int32_t>(std::llround(v));
    } else {
        store_f32_as_scalar(buf, dtype, idx, static_cast<float>(v));
    }
}

inline int reduce_buffers_in_place(void *const *bufs, size_t world_size, uint64_t count,
                                   uint32_t dtype, uint32_t reduce_op) {
    if (!is_scalar_dtype(dtype)) return HE_INVALID;
    const double inv_world = 1.0 / static_cast<double>(world_size);
    for (uint64_t k = 0; k < count; ++k) {
        double acc = read_elem_f64(bufs[0], dtype, k);
        for (size_t r = 1; r < world_size; ++r) {
            const double v = read_elem_f64(bufs[r], dtype, k);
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
            write_elem_f64(bufs[r], dtype, k, acc);
        }
    }
    return HE_OK;
}

inline int do_broadcast_bufs(void *const *bufs, size_t world_size, uint64_t count,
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

inline int do_allgather_bufs(void *const *send_bufs, void *const *recv_bufs, size_t world_size,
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

inline int do_reduce_scatter_bufs(void *const *send_bufs, void *const *recv_bufs, size_t world_size,
                                  uint64_t recv_count, uint32_t dtype, uint32_t reduce_op) {
    if (!is_scalar_dtype(dtype)) return HE_INVALID;
    const uint64_t total_count = recv_count * static_cast<uint64_t>(world_size);
    const double inv_world = 1.0 / static_cast<double>(world_size);
    std::vector<double> reduced(static_cast<size_t>(total_count));
    for (uint64_t k = 0; k < total_count; ++k) {
        double acc = read_elem_f64(send_bufs[0], dtype, k);
        for (size_t r = 1; r < world_size; ++r) {
            const double v = read_elem_f64(send_bufs[r], dtype, k);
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
            write_elem_f64(recv_bufs[r], dtype, j, reduced[static_cast<size_t>(base + j)]);
        }
    }
    return HE_OK;
}

inline int do_alltoall_bufs(void *const *send_bufs, void *const *recv_bufs, size_t world_size,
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
            if (cb > 0) {
                std::memcpy(staged[dst].data() + src * cb, sptr + dst * cb, cb);
            }
        }
    }
    for (size_t r = 0; r < world_size; ++r) {
        if (!staged[r].empty()) {
            std::memcpy(recv_bufs[r], staged[r].data(), staged[r].size());
        }
    }
    return HE_OK;
}

struct MetalCommGroup {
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

    MetalCommGroup(std::string k, int32_t ws)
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

struct MetalCommRegistry {
    std::mutex mu;
    std::map<std::string, std::shared_ptr<MetalCommGroup>> groups;
    std::atomic<uint64_t> next_id{1};

    int create_unique_id(uint8_t *out, size_t *len_inout) {
        constexpr size_t kIdLen = 16;
        if (*len_inout < kIdLen) return HE_INVALID;
        const uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
        const uint64_t tag = 0x48454D454D544C34ULL; // "HEMEMTL4"
        std::memcpy(out, &tag, 8);
        std::memcpy(out + 8, &id, 8);
        *len_inout = kIdLen;
        return HE_OK;
    }

    int join(int32_t world_size, int32_t rank, const uint8_t *uid, size_t id_len,
             std::shared_ptr<MetalCommGroup> &out) {
        const std::string key(reinterpret_cast<const char *>(uid), id_len);
        std::shared_ptr<MetalCommGroup> grp;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto it = groups.find(key);
            if (it == groups.end()) {
                grp = std::make_shared<MetalCommGroup>(key, world_size);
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

    void leave(const std::shared_ptr<MetalCommGroup> &grp, int32_t rank) {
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

inline MetalCommRegistry &metal_comm_registry() {
    static MetalCommRegistry reg;
    return reg;
}

struct MetalComm {
    std::shared_ptr<MetalCommGroup> group;
    int32_t world_size = 0;
    int32_t rank = 0;
};

struct CustomOpEntry {
    std::string name;
    HemeCustomOpFn fn = nullptr;
    void *user_data = nullptr;
};

// --- Pattern predicates for Metal peephole fusion ---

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

inline bool is_row_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    if (s.op != op || s.count != rows * cols) return false;
    if (rows == 1) return s.rank == 0;
    if (cols == 1) return is_right_scalar_op(s, op, rows);
    return s.rank == 2 && s.dims[0] == rows && s.dims[1] == cols &&
           s.left[0] == cols && s.left[1] == 1 && s.right[0] == 0 && s.right[1] == 1;
}

inline bool is_col_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    if (s.op != op || s.count != rows * cols) return false;
    if (rows == 1) return is_right_scalar_op(s, op, cols);
    if (cols == 1) return s.rank == 0;
    return s.rank == 2 && s.dims[0] == rows && s.dims[1] == cols &&
           s.left[0] == cols && s.left[1] == 1 && s.right[0] == 1 && s.right[1] == 0;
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

inline bool match_gqa_repeat_spec(const HemeSpec &s, uint64_t batches_q, uint64_t tk_dh,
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

enum class MetalBatchLayout { Paired, SharedRight, Irregular };

inline MetalBatchLayout classify_batch_layout(const HemeSpec &s) {
    uint64_t stride = 1;
    bool paired = true, shared = true;
    for (uint64_t i = s.rank; i-- > 0;) {
        if (s.dims[i] == 1) continue;
        if (s.left[i] != stride) return MetalBatchLayout::Irregular;
        paired &= s.right[i] == stride;
        shared &= s.right[i] == 0;
        stride *= s.dims[i];
    }
    if (paired) return MetalBatchLayout::Paired;
    return shared ? MetalBatchLayout::SharedRight : MetalBatchLayout::Irregular;
}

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

    MetalScheduleState(const Slot *slots_, uint64_t count_, bool training_, bool elide_dead_,
                       const Update *updates, size_t changes, uint64_t objective_,
                       bool full_fusion)
        : slots(slots_), count(count_), training(training_), elide_dead(elide_dead_),
          objective(objective_), eff_a(count_, 0), eff_b(count_, 0), eff_c(count_, 0),
          last_user(count_, 0), use_count(count_, 0), is_update_src(count_, 0),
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

        std::vector<uint32_t> raw_uses(count, 0);
        for (uint64_t j = 0; j < count; ++j) {
            const auto &sp = slots[j].spec;
            if (sp.op == HE_LEAF) continue;
            if (has_a_operand(sp) && sp.a < count) ++raw_uses[sp.a];
            if (has_b_operand(sp) && sp.b < count) ++raw_uses[sp.b];
            if (has_c_operand(sp) && sp.c < count) ++raw_uses[sp.c];
        }
        auto can_elide_slot = [&](uint64_t j) -> bool {
            if (training) return j != objective && !is_update_src[j];
            return raw_uses[j] > 0 && j + 1 < count;
        };

        // Pre-pass 1 (F32 full-fusion): forward positive(relu), CSE exp(log_softmax), cancel double transposes.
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

        // Pre-pass 2 (F32 full-fusion): elide 2D / batched-2D transposes consumed only by compatible matmuls.
        if (full_fusion) {
            for (uint64_t t = 0; t < count; ++t) {
                if (!can_elide_slot(t) || use_count[t] == 0 || elide_op[t]) continue;
                uint64_t tb = 0, tr = 0, tc = 0;
                if (!match_transpose_spec(slots[t].spec, tb, tr, tc)) continue;
                if (slots[t].spec.count != tb * tr * tc) continue;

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
                    const auto layout = mm_batches == 1 ? MetalBatchLayout::Paired : classify_batch_layout(sp);
                    if (uses_a) {
                        const bool shape_ok = (tr == sp.rows && tc == sp.inner);
                        const bool batch_ok = (tb == 1 && mm_batches == 1) ||
                                              (tb == mm_batches && layout == MetalBatchLayout::Paired);
                        if (!shape_ok || !batch_ok) ok = false;
                    }
                    if (uses_b) {
                        const bool shape_ok = (tr == sp.inner && tc == sp.cols);
                        const bool batch_ok =
                            (tb == 1 && (mm_batches == 1 || layout == MetalBatchLayout::SharedRight)) ||
                            (tb == mm_batches && layout == MetalBatchLayout::Paired);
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

        // Pre-pass 3: detect FlashAttention forward (F32/F16/BF16, MHA & GQA with repeat_interleave
        // and permute_0213 elision) and joint training FlashAttention forward + backward (F32).
        for (uint64_t i = 0; i < count; ++i) {
            if (elide_op[i] || elide_transpose[i]) continue;
            const auto &s_sc = slots[i].spec;
            if (s_sc.op != HE_MATMUL) continue;
            const uint64_t Dh = s_sc.inner;
            if (Dh != 32 && Dh != 64 && Dh != 128 && Dh != 256) continue;
            const uint64_t Tq = s_sc.rows, Tk = s_sc.cols;
            if (Tk < 64) continue;
            const uint64_t batches = s_sc.count / (Tq * Tk);
            if (batches == 0 || (batches > 1 && classify_batch_layout(s_sc) != MetalBatchLayout::Paired))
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
                } else if (is_flat_binary_op(sm, HE_ADD, s_sc.count)) {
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
            if (!is_flat_unary_op(slots[exp_slot].spec, HE_EXP, s_sc.count) ||
                eff_a[exp_slot] != ls_slot) {
                continue;
            }
            const auto &sp_hd = slots[hd_slot].spec;
            if (sp_hd.op != HE_MATMUL || eff_a[hd_slot] != exp_slot ||
                elide_transpose[eff_b[hd_slot]] || sp_hd.rows != Tq ||
                sp_hd.inner != Tk || sp_hd.cols != Dh ||
                sp_hd.count != batches * Tq * Dh ||
                (batches > 1 && classify_batch_layout(sp_hd) != MetalBatchLayout::Paired)) {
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
                    (fa_dt == HE_DTYPE_F32 || fa_dt == HE_DTYPE_F16 || fa_dt == HE_DTYPE_BF16) &&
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
                        (batches != 1 && classify_batch_layout(sp_b0) != MetalBatchLayout::Paired)) {
                        continue;
                    }
                    const uint64_t raw_b0b = eff_b[b0];
                    if (!elide_transpose[raw_b0b] || eff_a[raw_b0b] != v_slot) continue;
                    const uint64_t do_slot = eff_a[b0];
                    if (elide_transpose[do_slot]) continue;

                    uint64_t b[10];
                    b[0] = b0;
                    bool seq_ok = true;
                    for (unsigned k = 1; k < 10; ++k) {
                        b[k] = next_op(b[k - 1] + 1);
                        if (b[k] >= count) { seq_ok = false; break; }
                    }
                    if (!seq_ok) continue;

                    const auto &sp_b1 = slots[b[1]].spec;
                    if (sp_b1.op != HE_MATMUL || !elide_transpose[eff_a[b[1]]] ||
                        eff_a[eff_a[b[1]]] != exp_slot || eff_b[b[1]] != do_slot ||
                        sp_b1.rows != Tk || sp_b1.inner != Tq || sp_b1.cols != Dh ||
                        sp_b1.count != batches * Tk * Dh ||
                        (batches != 1 && classify_batch_layout(sp_b1) != MetalBatchLayout::Paired)) {
                        continue;
                    }
                    const auto &sp_b2 = slots[b[2]].spec;
                    if (!is_flat_binary_op(sp_b2, HE_MUL, s_sc.count) ||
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
                    if (!is_flat_binary_op(sp_b5, HE_SUB, s_sc.count) ||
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
                        (batches != 1 && classify_batch_layout(sp_b7) != MetalBatchLayout::Paired)) {
                        continue;
                    }
                    const auto &sp_b8 = slots[b[8]].spec;
                    if (sp_b8.op != HE_MATMUL || !elide_transpose[eff_a[b[8]]] ||
                        eff_a[eff_a[b[8]]] != q_slot || eff_b[b[8]] != b[6] ||
                        sp_b8.rows != Dh || sp_b8.inner != Tq || sp_b8.cols != Tk ||
                        sp_b8.count != batches * Dh * Tk ||
                        (batches != 1 && classify_batch_layout(sp_b8) != MetalBatchLayout::Paired)) {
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
                    fm.elided = {i, n_sc};
                    if (has_mask) fm.elided.push_back(masked_slot);
                    fm.elided.push_back(ls_slot);
                    fm.elided.push_back(exp_slot);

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
};

inline uint64_t collect_leading_reduce_chain(const MetalScheduleState &st, uint64_t first,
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
        if (sn.op != op || st.eff_a[nxt] != last || sn.count != sn.inner) break;
        total_rows *= sn.cols;
        last = nxt;
        chain.push_back(nxt);
    }
    return last;
}

inline bool match_norm_dgamma_chain(const MetalScheduleState &st, uint64_t s_dyn, uint64_t dy_slot,
                                    uint64_t rows, uint64_t cols, uint64_t &norm_slot,
                                    std::vector<uint64_t> &dg_chain, uint64_t &last_dg) {
    if (s_dyn >= st.count || !is_flat_binary_op(st.slots[s_dyn].spec, HE_MUL, rows * cols))
        return false;
    if (st.eff_a[s_dyn] == dy_slot) norm_slot = st.eff_b[s_dyn];
    else if (st.eff_b[s_dyn] == dy_slot) norm_slot = st.eff_a[s_dyn];
    else return false;

    const uint64_t dg0 = st.next_op(s_dyn + 1);
    if (dg0 >= st.count || st.slots[dg0].spec.op != HE_SUM || st.eff_a[dg0] != s_dyn ||
        st.slots[dg0].spec.count != st.slots[dg0].spec.inner) {
        return false;
    }
    uint64_t dg_rows = 0;
    last_dg = collect_leading_reduce_chain(st, dg0, HE_SUM, dg_chain, dg_rows);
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
        is_flat_binary_op(o1, HE_SUB, n) && st.eff_b[t1] == t0 &&
        st.is_external(st.eff_a[t1], match_start)) {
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
        is_flat_binary_op(o1, HE_ADD, n) && st.eff_a[t1] == dir_slot && st.eff_b[t1] == t0 &&
        is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[t2] == t1 &&
        st.is_external(st.eff_b[t2], match_start) &&
        is_flat_binary_op(o3, HE_SUB, n) && st.eff_a[t3] == st.eff_a[t0] && st.eff_b[t3] == t2) {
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

// --- Metal HAL helpers & MPS / CompiledPlan structs ---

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
    // Compute dispatch state
    id<MTLComputePipelineState> pso = nil;
    BufBinding bufs[kMaxStepBufs]{};
    uint32_t num_bufs = 0;
    std::vector<uint8_t> param_bytes;
    uint32_t param_index = 0;
    bool has_param = false;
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
    std::vector<uint8_t> elided_slots;
    std::vector<CompiledStep> steps;
};

struct Metal {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    int32_t device_ordinal = -1;

    // Compute pipelines for all ABI v4 ops and fused kernels.
    id<MTLComputePipelineState> pso_unary = nil;
    id<MTLComputePipelineState> pso_binary_flat = nil;
    id<MTLComputePipelineState> pso_binary_strided = nil;
    id<MTLComputePipelineState> pso_gather_strided = nil;
    id<MTLComputePipelineState> pso_copy = nil;
    id<MTLComputePipelineState> pso_copy_bytes = nil;
    id<MTLComputePipelineState> pso_zero_bytes = nil;
    id<MTLComputePipelineState> pso_window = nil;
    id<MTLComputePipelineState> pso_slice = nil;
    id<MTLComputePipelineState> pso_concat = nil;
    id<MTLComputePipelineState> pso_pad = nil;
    id<MTLComputePipelineState> pso_select = nil;
    id<MTLComputePipelineState> pso_rand_uniform = nil;
    id<MTLComputePipelineState> pso_reduce_sum_mean = nil;
    id<MTLComputePipelineState> pso_reduce_part = nil;
    id<MTLComputePipelineState> pso_reduce_finish = nil;
    id<MTLComputePipelineState> pso_reduce_small_rows = nil;
    id<MTLComputePipelineState> pso_log_softmax = nil;
    id<MTLComputePipelineState> pso_reduce_ext = nil;
    id<MTLComputePipelineState> pso_gather_axis = nil;
    id<MTLComputePipelineState> pso_scatter_add = nil;
    id<MTLComputePipelineState> pso_index_select = nil;
    id<MTLComputePipelineState> pso_index_add = nil;
    id<MTLComputePipelineState> pso_topk_indices = nil;
    id<MTLComputePipelineState> pso_cast_scalar = nil;
    id<MTLComputePipelineState> pso_dequant_block = nil;
    id<MTLComputePipelineState> pso_prepare_gemm_f32 = nil;
    id<MTLComputePipelineState> pso_qmatmul_block = nil;
    id<MTLComputePipelineState> pso_qmatmul_w4a16_int4 = nil;
    id<MTLComputePipelineState> pso_qmatmul_w8a8 = nil;
    id<MTLComputePipelineState> pso_implicit_conv2d = nil;
    id<MTLComputePipelineState> pso_conv3d = nil;
    id<MTLComputePipelineState> pso_grouped_gemm = nil;
    id<MTLComputePipelineState> pso_paged_attn = nil;
    id<MTLComputePipelineState> pso_flash_fwd_d32 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_d64 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_d128 = nil;
    id<MTLComputePipelineState> pso_flash_fwd_d256 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_d32 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_d64 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_d128 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dq_d256 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_d32 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_d64 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_d128 = nil;
    id<MTLComputePipelineState> pso_flash_bwd_dkv_d256 = nil;
    id<MTLComputePipelineState> pso_layernorm_fwd = nil;
    id<MTLComputePipelineState> pso_rmsnorm_fwd = nil;
    id<MTLComputePipelineState> pso_norm_bwd_dgb = nil;
    id<MTLComputePipelineState> pso_layernorm_bwd_dx = nil;
    id<MTLComputePipelineState> pso_rmsnorm_bwd_dx = nil;
    id<MTLComputePipelineState> pso_softmax_fused = nil;
    id<MTLComputePipelineState> pso_softmax_bwd = nil;
    id<MTLComputePipelineState> pso_adam_powers = nil;
    id<MTLComputePipelineState> pso_adam_step = nil;
    id<MTLComputePipelineState> pso_amsgrad_step = nil;
    id<MTLComputePipelineState> pso_lion_step = nil;
    id<MTLComputePipelineState> pso_adagrad_step = nil;
    id<MTLComputePipelineState> pso_rmsprop_step = nil;
    id<MTLComputePipelineState> pso_sgd_step = nil;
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

    // Cached MPSMatrixMultiplication kernels keyed by (M, N, K, trans_a, trans_b).
    std::unordered_map<MpsGemmKey, MPSMatrixMultiplication *, MpsGemmKeyHash> mps_cache;

    // CompiledMetalPlan schedule cache keyed by ReplayKey.
    std::vector<CompiledMetalPlan> plan_cache;
    bool has_recording_key = false;
    ReplayKey recording_key{0, 0, false};

    // Forward dead-intermediate elision masks keyed by (count, phase).
    std::vector<ForwardMask> forward_masks;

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

    id<MTLComputePipelineState> make_pipeline(NSString *name) {
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) return nil;
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso || err) return nil;
        return pso;
    }

    int init(int32_t ordinal) {
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = enumerate_metal_devices();
            if (ordinal < 0 || static_cast<NSUInteger>(ordinal) >= devs.count) return HE_DEVICE;
            device = devs[static_cast<NSUInteger>(ordinal)];
            device_ordinal = ordinal;
            queue = [device newCommandQueue];
            if (!queue) return HE_DEVICE;

            NSString *src = [NSString
                stringWithUTF8String:reinterpret_cast<const char *>(kHemeMetalSourceBytes)];
            if (!src) return HE_DEVICE;

            MTLCompileOptions *opts = [MTLCompileOptions new];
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

            pso_unary               = make_pipeline(@"unary_kernel");
            pso_binary_flat         = make_pipeline(@"binary_flat_kernel");
            pso_binary_strided      = make_pipeline(@"binary_strided_kernel");
            pso_gather_strided      = make_pipeline(@"gather_strided_kernel");
            pso_copy                = make_pipeline(@"copy_kernel");
            pso_copy_bytes          = make_pipeline(@"copy_bytes_kernel");
            pso_zero_bytes          = make_pipeline(@"zero_bytes_kernel");
            pso_window              = make_pipeline(@"window_kernel");
            pso_slice               = make_pipeline(@"slice_kernel");
            pso_concat              = make_pipeline(@"concat_kernel");
            pso_pad                 = make_pipeline(@"pad_kernel");
            pso_select              = make_pipeline(@"select_kernel");
            pso_rand_uniform        = make_pipeline(@"rand_uniform_kernel");
            pso_reduce_sum_mean     = make_pipeline(@"reduce_sum_mean_kernel");
            pso_reduce_part         = make_pipeline(@"reduce_part_kernel");
            pso_reduce_finish       = make_pipeline(@"reduce_finish_kernel");
            pso_reduce_small_rows   = make_pipeline(@"reduce_small_rows_kernel");
            pso_log_softmax         = make_pipeline(@"log_softmax_kernel");
            pso_reduce_ext          = make_pipeline(@"reduce_ext_kernel");
            pso_gather_axis         = make_pipeline(@"gather_axis_kernel");
            pso_scatter_add         = make_pipeline(@"scatter_add_kernel");
            pso_index_select        = make_pipeline(@"index_select_kernel");
            pso_index_add           = make_pipeline(@"index_add_kernel");
            pso_topk_indices        = make_pipeline(@"topk_indices_kernel");
            pso_cast_scalar         = make_pipeline(@"cast_scalar_kernel");
            pso_dequant_block       = make_pipeline(@"dequant_block_kernel");
            pso_prepare_gemm_f32    = make_pipeline(@"prepare_gemm_f32_kernel");
            pso_qmatmul_block       = make_pipeline(@"qmatmul_block_kernel");
            pso_qmatmul_w4a16_int4  = make_pipeline(@"qmatmul_w4a16_int4_kernel");
            pso_qmatmul_w8a8        = make_pipeline(@"qmatmul_w8a8_kernel");
            pso_implicit_conv2d     = make_pipeline(@"implicit_gemm_conv2d_kernel");
            pso_conv3d              = make_pipeline(@"conv3d_kernel");
            pso_grouped_gemm        = make_pipeline(@"grouped_gemm_kernel");
            pso_paged_attn          = make_pipeline(@"paged_attn_kernel");
            pso_flash_fwd_d32       = make_pipeline(@"flash_attn_fwd_d32_kernel");
            pso_flash_fwd_d64       = make_pipeline(@"flash_attn_fwd_d64_kernel");
            pso_flash_fwd_d128      = make_pipeline(@"flash_attn_fwd_d128_kernel");
            pso_flash_fwd_d256      = make_pipeline(@"flash_attn_fwd_d256_kernel");
            pso_flash_bwd_dq_d32    = make_pipeline(@"flash_attn_bwd_dq_d32_kernel");
            pso_flash_bwd_dq_d64    = make_pipeline(@"flash_attn_bwd_dq_d64_kernel");
            pso_flash_bwd_dq_d128   = make_pipeline(@"flash_attn_bwd_dq_d128_kernel");
            pso_flash_bwd_dq_d256   = make_pipeline(@"flash_attn_bwd_dq_d256_kernel");
            pso_flash_bwd_dkv_d32   = make_pipeline(@"flash_attn_bwd_dkv_d32_kernel");
            pso_flash_bwd_dkv_d64   = make_pipeline(@"flash_attn_bwd_dkv_d64_kernel");
            pso_flash_bwd_dkv_d128  = make_pipeline(@"flash_attn_bwd_dkv_d128_kernel");
            pso_flash_bwd_dkv_d256  = make_pipeline(@"flash_attn_bwd_dkv_d256_kernel");
            pso_layernorm_fwd       = make_pipeline(@"layernorm_fwd_kernel");
            pso_rmsnorm_fwd         = make_pipeline(@"rmsnorm_fwd_kernel");
            pso_norm_bwd_dgb        = make_pipeline(@"norm_bwd_dgb_kernel");
            pso_layernorm_bwd_dx    = make_pipeline(@"layernorm_bwd_dx_kernel");
            pso_rmsnorm_bwd_dx      = make_pipeline(@"rmsnorm_bwd_dx_kernel");
            pso_softmax_fused       = make_pipeline(@"softmax_fused_kernel");
            pso_softmax_bwd         = make_pipeline(@"softmax_bwd_kernel");
            pso_adam_powers         = make_pipeline(@"adam_powers_kernel");
            pso_adam_step           = make_pipeline(@"adam_step_kernel");
            pso_amsgrad_step        = make_pipeline(@"amsgrad_step_kernel");
            pso_lion_step           = make_pipeline(@"lion_step_kernel");
            pso_adagrad_step        = make_pipeline(@"adagrad_step_kernel");
            pso_rmsprop_step        = make_pipeline(@"rmsprop_step_kernel");
            pso_sgd_step            = make_pipeline(@"sgd_step_kernel");
            pso_finite              = make_pipeline(@"finite_kernel");
            pso_finite_typed        = make_pipeline(@"finite_typed_kernel");
            pso_pack_validation     = make_pipeline(@"pack_validation_kernel");

            if (!pso_unary || !pso_binary_flat || !pso_binary_strided || !pso_gather_strided ||
                !pso_copy || !pso_copy_bytes || !pso_zero_bytes || !pso_window || !pso_slice ||
                !pso_concat || !pso_pad || !pso_select || !pso_rand_uniform ||
                !pso_reduce_sum_mean || !pso_reduce_part || !pso_reduce_finish ||
                !pso_reduce_small_rows || !pso_log_softmax || !pso_reduce_ext ||
                !pso_gather_axis || !pso_scatter_add || !pso_index_select || !pso_index_add ||
                !pso_topk_indices || !pso_cast_scalar || !pso_dequant_block ||
                !pso_prepare_gemm_f32 || !pso_qmatmul_block || !pso_qmatmul_w4a16_int4 ||
                !pso_qmatmul_w8a8 || !pso_implicit_conv2d || !pso_conv3d || !pso_grouped_gemm ||
                !pso_paged_attn || !pso_flash_fwd_d32 || !pso_flash_fwd_d64 ||
                !pso_flash_fwd_d128 || !pso_flash_fwd_d256 || !pso_flash_bwd_dq_d32 ||
                !pso_flash_bwd_dq_d64 || !pso_flash_bwd_dq_d128 || !pso_flash_bwd_dq_d256 ||
                !pso_flash_bwd_dkv_d32 || !pso_flash_bwd_dkv_d64 || !pso_flash_bwd_dkv_d128 ||
                !pso_flash_bwd_dkv_d256 || !pso_layernorm_fwd || !pso_rmsnorm_fwd ||
                !pso_norm_bwd_dgb || !pso_layernorm_bwd_dx || !pso_rmsnorm_bwd_dx ||
                !pso_softmax_fused || !pso_softmax_bwd || !pso_adam_powers || !pso_adam_step ||
                !pso_amsgrad_step || !pso_lion_step || !pso_adagrad_step || !pso_rmsprop_step ||
                !pso_sgd_step || !pso_finite || !pso_finite_typed || !pso_pack_validation) {
                return HE_DEVICE;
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
        plan_cache.clear();
        forward_masks.clear();
        mps_cache.clear();
        buffers.clear();
    }

    int activate() { return device ? HE_OK : HE_DEVICE; }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt || opt->math_mode > HE_MATH_FP8_E5M2 || opt->enable_buffer_pool > 1 ||
            !is_float_dtype(opt->storage_dtype)) {
            return HE_INVALID;
        }
        if (opt->math_mode != math_mode || opt->storage_dtype != storage_dtype) {
            HE_TRY(sync());
            plan_cache.clear();
            forward_masks.clear();
            math_mode = opt->math_mode;
            storage_dtype = opt->storage_dtype;
        }
        return HE_OK;
    }

    void set_pool_active(bool active) {
        if (pool_active != active) {
            plan_cache.clear();
            forward_masks.clear();
        }
        pool_active = active;
        if (pool_active) {
            plan_cache.clear();
            forward_masks.clear();
        }
    }

    void invalidate_caches() {
        sync();
        plan_cache.clear();
        forward_masks.clear();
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
        plan_cache.clear();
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
        if (!ptr || buffers.empty()) return false;
        const auto *p = static_cast<const uint8_t *>(ptr);
        auto it = std::upper_bound(
            buffers.begin(), buffers.end(), p,
            [](const uint8_t *addr, const BufferEntry &e) { return addr < e.base; });
        if (it == buffers.begin()) return false;
        --it;
        const size_t delta = static_cast<size_t>(p - it->base);
        if (delta >= it->bytes) return false;
        out_buf = it->buf;
        out_off = static_cast<NSUInteger>(delta);
        return true;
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
                custom_ops[i].fn = fn;
                custom_ops[i].user_data = user_data;
                plan_cache.clear();
                *op_id_out = static_cast<uint64_t>(i + 1);
                return HE_OK;
            }
        }
        custom_ops.push_back(CustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    // --- Command buffer / encoder lifecycle ---

    int ensure_cmd() {
        if (!active_cmd) {
            active_cmd = [queue commandBuffer];
            if (!active_cmd) return HE_DEVICE;
            cmd_committed = false;
        }
        return HE_OK;
    }

    int ensure_enc() {
        HE_TRY(ensure_cmd());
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
        buf = [device newBufferWithLength:needed options:MTLResourceStorageModePrivate];
        if (!buf) return HE_ALLOC;
        reallocated = true;
        return HE_OK;
    }

    int ensure_scratch_for(const Slot *slots, uint64_t count, bool &has_typed_out) {
        has_typed_out = (storage_dtype != HE_DTYPE_F32);
        size_t max_gemm_a = 0, max_gemm_b = 0, max_gemm_out = 0;
        size_t max_f32_a = 0, max_f32_b = 0, max_f32_c = 0, max_f32_out = 0;
        for (uint64_t j = 0; j < count; ++j) {
            if (slots[j].dtype != HE_DTYPE_F32) has_typed_out = true;
            const auto &s = slots[j].spec;
            if (s.op == HE_MATMUL) {
                const uint32_t adt = slots[s.a].dtype;
                const uint32_t bdt = slots[s.b].dtype;
                const uint32_t odt = slots[j].dtype;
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
                    if (ha && slots[s.a].dtype != HE_DTYPE_F32) {
                        const size_t b = static_cast<size_t>(slots[s.a].spec.count) * sizeof(float);
                        if (b > max_f32_a) max_f32_a = b;
                    }
                    if (hb && slots[s.b].dtype != HE_DTYPE_F32) {
                        const size_t b = static_cast<size_t>(slots[s.b].spec.count) * sizeof(float);
                        if (b > max_f32_b) max_f32_b = b;
                    }
                    if (hc && slots[s.c].dtype != HE_DTYPE_F32) {
                        const size_t b = static_cast<size_t>(slots[s.c].spec.count) * sizeof(float);
                        if (b > max_f32_c) max_f32_c = b;
                    }
                    if (slots[j].dtype != HE_DTYPE_F32) {
                        const size_t b = static_cast<size_t>(s.count) * sizeof(float);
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
        if (reallocated) plan_cache.clear();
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
                                 uint32_t param2_idx = 0) {
        if (grid.width == 0 || grid.height == 0 || grid.depth == 0) return;
        CompiledStep step;
        step.kind = StepKind::Compute;
        step.pso = pso;
        step.num_bufs = num_bufs;
        for (uint32_t k = 0; k < num_bufs; ++k) step.bufs[k] = bufs[k];
        if (param_ptr && param_len > 0) {
            step.param_bytes.resize(param_len);
            std::memcpy(step.param_bytes.data(), param_ptr, param_len);
            step.param_index = param_idx;
            step.has_param = true;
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
                               uint32_t param2_idx = 0) {
        if (work_items == 0) return;
        const NSUInteger groups =
            static_cast<NSUInteger>((work_items + kMetalTgSize - 1) / kMetalTgSize);
        add_compute_grid(plan, pso, bufs, num_bufs, param_ptr, param_len, param_idx,
                         MTLSizeMake(groups, 1, 1), MTLSizeMake(kMetalTgSize, 1, 1),
                         param2_ptr, param2_len, param2_idx);
    }

    void emit_cast_buf(CompiledMetalPlan &plan, uint32_t src_dtype, uint32_t dst_dtype,
                       uint64_t count, id<MTLBuffer> buf_src, NSUInteger off_src,
                       id<MTLBuffer> buf_dst, NSUInteger off_dst) {
        CastParams cp{count, src_dtype, dst_dtype};
        BufBinding bs[2] = {{buf_src, off_src, 0}, {buf_dst, off_dst, 1}};
        id<MTLComputePipelineState> pso =
            is_quant_dtype(src_dtype) ? pso_dequant_block : pso_cast_scalar;
        add_compute_1d(plan, pso, bs, 2, &cp, sizeof(cp), 2, count);
    }

    void emit_zero_bytes(CompiledMetalPlan &plan, id<MTLBuffer> buf, NSUInteger off,
                         uint64_t byte_len) {
        if (byte_len == 0) return;
        CountParams cp{byte_len, 0};
        BufBinding bs[1] = {{buf, off, 0}};
        add_compute_1d(plan, pso_zero_bytes, bs, 1, &cp, sizeof(cp), 1, (byte_len + 3ULL) >> 2);
    }

    // --- Typed MPS Matrix Multiplication (Zero-cast FP16, F32, BF16, FP8_E4M3, FP8_E5M2) ---

    int emit_matmul_typed(CompiledMetalPlan &plan, const HemeSpec &s,
                          const Slot &slot_a, const Slot &slot_b, const Slot &slot_out,
                          bool trans_a, bool trans_b) {
        id<MTLBuffer> buf_a = nil, buf_b = nil, buf_out = nil;
        NSUInteger off_a = 0, off_b = 0, off_out = 0;
        if (!resolve(slot_a.raw(), buf_a, off_a) ||
            !resolve(slot_b.raw(), buf_b, off_b) ||
            !resolve(slot_out.raw(), buf_out, off_out)) {
            return HE_INVALID;
        }

        const uint64_t m = s.rows;
        const uint64_t n = s.cols;
        const uint64_t k = s.inner;
        const uint64_t lhs_elems = m * k;
        const uint64_t rhs_elems = k * n;
        const uint64_t dst_elems = m * n;
        const uint64_t batches = s.count / dst_elems;
        const uint64_t a_count = slot_a.spec.count;
        const uint64_t b_count = slot_b.spec.count;
        const uint32_t a_dt = slot_a.dtype;
        const uint32_t b_dt = slot_b.dtype;
        const uint32_t out_dt = slot_out.dtype;

        const uint64_t a_cols = trans_a ? m : k;
        const uint64_t b_cols = trans_b ? k : n;

        const NSUInteger f16_row_a = [MPSMatrixDescriptor
            rowBytesForColumns:static_cast<NSUInteger>(a_cols)
                      dataType:MPSDataTypeFloat16];
        const NSUInteger f16_row_b = [MPSMatrixDescriptor
            rowBytesForColumns:static_cast<NSUInteger>(b_cols)
                      dataType:MPSDataTypeFloat16];
        const NSUInteger f16_row_c = [MPSMatrixDescriptor
            rowBytesForColumns:static_cast<NSUInteger>(n)
                      dataType:MPSDataTypeFloat16];

        const bool packed_f16_ab_ok =
            (static_cast<NSUInteger>(a_cols * 2) == f16_row_a) &&
            (static_cast<NSUInteger>(b_cols * 2) == f16_row_b) &&
            ((a_cols & 1ULL) == 0) && ((b_cols & 1ULL) == 0) &&
            (batches == 1 ||
             (((lhs_elems * 2) & 3ULL) == 0 && ((rhs_elems * 2) & 3ULL) == 0));

        const bool packed_f16_out_ok =
            (static_cast<NSUInteger>(n * 2) == f16_row_c) &&
            ((n & 1ULL) == 0) &&
            ((off_out & 3u) == 0u) &&
            (batches == 1 || ((dst_elems * 2) & 3ULL) == 0);

        uint32_t round_mode = 0u;
        if (math_mode == HE_MATH_FP16) round_mode = 1u;
        else if (math_mode == HE_MATH_BF16) round_mode = 2u;
        else if (math_mode == HE_MATH_FP8_E4M3) round_mode = 3u;
        else if (math_mode == HE_MATH_FP8_E5M2) round_mode = 4u;

        id<MTLBuffer> src_a = buf_a;
        id<MTLBuffer> src_b = buf_b;
        NSUInteger src_off_a = off_a;
        NSUInteger src_off_b = off_b;
        MPSDataType dt_in = MPSDataTypeFloat32;
        size_t elem_in = sizeof(float);

        const bool native_f16_direct =
            (a_dt == HE_DTYPE_F16 && b_dt == HE_DTYPE_F16 && round_mode <= 1u &&
             packed_f16_ab_ok && (off_a & 3u) == 0u && (off_b & 3u) == 0u);
        const bool cast_f32_to_f16_mps =
            (!native_f16_direct && a_dt == HE_DTYPE_F32 && b_dt == HE_DTYPE_F32 &&
             math_mode == HE_MATH_FP16 && packed_f16_ab_ok);

        if (native_f16_direct) {
            // Zero-cast native FP16 MPS GEMM directly over unified FP16 buffers.
            dt_in = MPSDataTypeFloat16;
            elem_in = 2;
        } else if (cast_f32_to_f16_mps) {
            emit_cast_buf(plan, HE_DTYPE_F32, HE_DTYPE_F16, a_count, buf_a, off_a, gemm_scratch_a, 0);
            emit_cast_buf(plan, HE_DTYPE_F32, HE_DTYPE_F16, b_count, buf_b, off_b, gemm_scratch_b, 0);
            src_a = gemm_scratch_a;
            src_b = gemm_scratch_b;
            src_off_a = 0;
            src_off_b = 0;
            dt_in = MPSDataTypeFloat16;
            elem_in = 2;
        } else {
            // F32 MPS compute with exact typed unpack + optional FP16/BF16/FP8 RNE rounding.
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
                add_compute_1d(plan, pso_prepare_gemm_f32, bs, 2, &pa, sizeof(pa), 2, a_count);
                src_a = gemm_scratch_a;
                src_off_a = 0;
            }
            if (b_dt != HE_DTYPE_F32 || rb != 0u) {
                GemmPrepParams pb{b_count, b_dt, rb};
                BufBinding bs[2] = {{buf_b, off_b, 0}, {gemm_scratch_b, 0, 1}};
                add_compute_1d(plan, pso_prepare_gemm_f32, bs, 2, &pb, sizeof(pb), 2, b_count);
                src_b = gemm_scratch_b;
                src_off_b = 0;
            }
            dt_in = MPSDataTypeFloat32;
            elem_in = sizeof(float);
        }

        // Determine MPS result buffer and dtype.
        // MPSMatrixMultiplication natively supports (F32,F32)->F32, (F16,F16)->F32, (F16,F16)->F16.
        id<MTLBuffer> mps_out = buf_out;
        NSUInteger mps_off_out = off_out;
        MPSDataType dt_out = MPSDataTypeFloat32;
        size_t elem_out = sizeof(float);
        bool post_cast_out = false;
        if (out_dt == HE_DTYPE_F32) {
            dt_out = MPSDataTypeFloat32;
            elem_out = sizeof(float);
        } else if (out_dt == HE_DTYPE_F16 && dt_in == MPSDataTypeFloat16 && packed_f16_out_ok) {
            dt_out = MPSDataTypeFloat16;
            elem_out = 2;
        } else {
            mps_out = gemm_scratch_out;
            mps_off_out = 0;
            dt_out = MPSDataTypeFloat32;
            elem_out = sizeof(float);
            post_cast_out = true;
        }

        auto emit_single = [&](uint64_t rows_m, NSUInteger oa, NSUInteger ob, NSUInteger oc) -> int {
            MPSMatrixMultiplication *mm = get_mps_gemm(rows_m, n, k, trans_a, trans_b);
            if (!mm) return HE_BLAS;
            const uint64_t ar = trans_a ? k : rows_m;
            const uint64_t ac = trans_a ? rows_m : k;
            const uint64_t br = trans_b ? n : k;
            const uint64_t bc = trans_b ? k : n;
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(ar)
                                 columns:static_cast<NSUInteger>(ac)
                                rowBytes:static_cast<NSUInteger>(ac * elem_in)
                                dataType:dt_in];
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(br)
                                 columns:static_cast<NSUInteger>(bc)
                                rowBytes:static_cast<NSUInteger>(bc * elem_in)
                                dataType:dt_in];
            MPSMatrixDescriptor *dC = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(rows_m)
                                 columns:static_cast<NSUInteger>(n)
                                rowBytes:static_cast<NSUInteger>(n * elem_out)
                                dataType:dt_out];
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:src_a offset:oa descriptor:dA];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:src_b offset:ob descriptor:dB];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:mps_out offset:oc descriptor:dC];
            if (!mA || !mB || !mC) return HE_BLAS;
            CompiledStep step;
            step.kind = StepKind::MpsMatmul;
            step.mm = mm;
            step.mA = mA;
            step.mB = mB;
            step.mC = mC;
            step.mps_batches = 1;
            plan.steps.push_back(std::move(step));
            return HE_OK;
        };

        if (batches == 1) {
            HE_TRY(emit_single(m, src_off_a, src_off_b, mps_off_out));
        } else {
            const MetalBatchLayout layout = classify_batch_layout(s);
            if (!trans_a && layout == MetalBatchLayout::SharedRight && batches <= UINT64_MAX / m) {
                HE_TRY(emit_single(batches * m, src_off_a, src_off_b, mps_off_out));
            } else if (layout == MetalBatchLayout::Paired) {
                MPSMatrixMultiplication *mm = get_mps_gemm(m, n, k, trans_a, trans_b);
                if (!mm) return HE_BLAS;
                const uint64_t ar = trans_a ? k : m;
                const uint64_t ac = trans_a ? m : k;
                const uint64_t br = trans_b ? n : k;
                const uint64_t bc = trans_b ? k : n;
                MPSMatrixDescriptor *dA = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(ar)
                                     columns:static_cast<NSUInteger>(ac)
                                    matrices:static_cast<NSUInteger>(batches)
                                    rowBytes:static_cast<NSUInteger>(ac * elem_in)
                                 matrixBytes:static_cast<NSUInteger>(lhs_elems * elem_in)
                                    dataType:dt_in];
                MPSMatrixDescriptor *dB = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(br)
                                     columns:static_cast<NSUInteger>(bc)
                                    matrices:static_cast<NSUInteger>(batches)
                                    rowBytes:static_cast<NSUInteger>(bc * elem_in)
                                 matrixBytes:static_cast<NSUInteger>(rhs_elems * elem_in)
                                    dataType:dt_in];
                MPSMatrixDescriptor *dC = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(m)
                                     columns:static_cast<NSUInteger>(n)
                                    matrices:static_cast<NSUInteger>(batches)
                                    rowBytes:static_cast<NSUInteger>(n * elem_out)
                                 matrixBytes:static_cast<NSUInteger>(dst_elems * elem_out)
                                    dataType:dt_out];
                MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:src_a offset:src_off_a descriptor:dA];
                MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:src_b offset:src_off_b descriptor:dB];
                MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:mps_out offset:mps_off_out descriptor:dC];
                if (!mA || !mB || !mC) return HE_BLAS;
                CompiledStep step;
                step.kind = StepKind::MpsMatmul;
                step.mm = mm;
                step.mA = mA;
                step.mB = mB;
                step.mC = mC;
                step.mps_batches = static_cast<NSUInteger>(batches);
                plan.steps.push_back(std::move(step));
            } else {
                for (uint64_t bi = 0; bi < batches; ++bi) {
                    const NSUInteger oa =
                        src_off_a + static_cast<NSUInteger>(offset(s, bi, s.left) * lhs_elems * elem_in);
                    const NSUInteger ob =
                        src_off_b + static_cast<NSUInteger>(offset(s, bi, s.right) * rhs_elems * elem_in);
                    const NSUInteger oc =
                        mps_off_out + static_cast<NSUInteger>(bi * dst_elems * elem_out);
                    HE_TRY(emit_single(m, oa, ob, oc));
                }
            }
        }

        if (post_cast_out) {
            emit_cast_buf(plan, HE_DTYPE_F32, out_dt, s.count, mps_out, 0, buf_out, off_out);
        }
        return HE_OK;
    }

    // --- General v3 F32 single-operation plan emission ---

    int emit_op_f32_buffers(CompiledMetalPlan &plan, const HemeSpec &s,
                            id<MTLBuffer> buf_a, NSUInteger off_a,
                            id<MTLBuffer> buf_b, NSUInteger off_b,
                            id<MTLBuffer> buf_c, NSUInteger off_c,
                            id<MTLBuffer> buf_out, NSUInteger off_out) {
        if (s.op == HE_COPY) {
            CountParams p{s.count, 0};
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_copy, bs, 2, &p, sizeof(p), 2, s.count);
            return HE_OK;
        }
        if (is_unary_op(s.op)) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_unary, bs, 2, &s, sizeof(s), 2, s.count);
            return HE_OK;
        }
        if (is_binary_op(s.op)) {
            BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, s.rank == 0 ? pso_binary_flat : pso_binary_strided,
                           bs, 3, &s, sizeof(s), 3, s.count);
            return HE_OK;
        }
        if (s.op == HE_GATHER) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_gather_strided, bs, 2, &s, sizeof(s), 2, s.count);
            return HE_OK;
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_window, bs, 2, &s, sizeof(s), 2, s.count);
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
            BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                {buf_c, off_c, 2}, {buf_out, off_out, 3}};
            add_compute_1d(plan, pso_select, bs, 4, &s, sizeof(s), 4, s.count);
            return HE_OK;
        }
        if (s.op == HE_RAND_UNIFORM) {
            BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_rand_uniform, bs, 3, &s, sizeof(s), 3, s.count);
            return HE_OK;
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            if (s.inner == 1 && s.count <= kMaxReduceRows && s.cols >= 8192) {
                uint64_t parts = (s.cols + 2047) / 2048;
                if (parts > kMaxReduceParts) parts = kMaxReduceParts;
                ReducePartParams rp{s.count, s.cols, parts, s.op == HE_MEAN ? 1ULL : 0ULL};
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
            } else {
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_grid(plan, pso_reduce_sum_mean, bs, 2, &s, sizeof(s), 2,
                                 MTLSizeMake(static_cast<NSUInteger>(s.count), 1, 1),
                                 MTLSizeMake(kMetalTgSize, 1, 1));
            }
            return HE_OK;
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_grid(plan, pso_log_softmax, bs, 2, &s, sizeof(s), 2,
                             MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
            return HE_OK;
        }
        if (s.op >= HE_REDUCE_MAX && s.op <= HE_ARGMIN) {
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            if (s.cols <= 32 && s.count >= 256) {
                add_compute_1d(plan, pso_reduce_small_rows, bs, 2, &s, sizeof(s), 2, s.count);
            } else {
                add_compute_grid(plan, pso_reduce_ext, bs, 2, &s, sizeof(s), 2,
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
            CountParams cp{s.count, 0};
            BufBinding bc[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_copy, bc, 2, &cp, sizeof(cp), 2, s.count);
            const uint64_t work = s.rows * s.cols * s.inner;
            CountParams wp{work, 0};
            BufBinding bs[3] = {{buf_b, off_b, 0}, {buf_c, off_c, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_scatter_add, bs, 3, &s, sizeof(s), 3, work,
                           &wp, sizeof(wp), 4);
            return HE_OK;
        }
        if (s.op == HE_INDEX_SELECT) {
            BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_index_select, bs, 3, &s, sizeof(s), 3, s.count);
            return HE_OK;
        }
        if (s.op == HE_INDEX_ADD) {
            CountParams cp{s.count, 0};
            BufBinding bc[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_1d(plan, pso_copy, bc, 2, &cp, sizeof(cp), 2, s.count);
            const uint64_t work = s.rows * s.cols * s.inner;
            CountParams wp{work, 0};
            BufBinding bs[3] = {{buf_b, off_b, 0}, {buf_c, off_c, 1}, {buf_out, off_out, 2}};
            add_compute_1d(plan, pso_index_add, bs, 3, &s, sizeof(s), 3, work,
                           &wp, sizeof(wp), 4);
            return HE_OK;
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
            add_compute_grid(plan, pso_topk_indices, bs, 2, &s, sizeof(s), 2,
                             MTLSizeMake(static_cast<NSUInteger>(slices), 1, 1),
                             MTLSizeMake(kMetalTgSize, 1, 1));
            return HE_OK;
        }
        return HE_INVALID;
    }

    // --- Full ABI v4 single-slot dispatch (all dtypes, Cast, QMatmul, Conv3d, MoE, PagedAttn, Custom) ---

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
            if (dst.dtype == HE_DTYPE_F32) {
                CountParams cp{s.count, 0};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy, bs, 2, &cp, sizeof(cp), 2, s.count);
            } else {
                CountParams cp{dst.byte_size, 0};
                BufBinding bs[2] = {{buf_a, off_a, 0}, {buf_out, off_out, 1}};
                add_compute_1d(plan, pso_copy_bytes, bs, 2, &cp, sizeof(cp), 2,
                               (dst.byte_size + 3ULL) >> 2);
            }
            return HE_OK;
        }

        if (s.op == HE_QMATMUL) {
            const uint64_t M = s.rows, N = s.cols, K = s.inner;
            const uint64_t gs = (s.flags == HE_QUANT_W4A16_INT4)
                                    ? (s.left[0] ? s.left[0] : K)
                                    : 32ULL;
            const uint32_t per_ch =
                (s.flags == HE_QUANT_W8A8 && hc && slots[c_slot].spec.count == M + N) ? 1u : 0u;
            QMatmulParams qp{M, N, K, gs, static_cast<uint32_t>(s.flags),
                             slots[a_slot].dtype, dst.dtype, per_ch};
            const MTLSize grid = MTLSizeMake(cap_grid((N + 3ULL) >> 2), cap_grid(M), 1);
            const MTLSize tg = MTLSizeMake(32, 4, 1);
            if (s.flags == HE_QUANT_Q4_0 || s.flags == HE_QUANT_Q8_0 ||
                s.flags == HE_QUANT_W4A16_NF4) {
                BufBinding bs[3] = {{buf_a, off_a, 0}, {buf_b, off_b, 1}, {buf_out, off_out, 2}};
                add_compute_grid(plan, pso_qmatmul_block, bs, 3, &qp, sizeof(qp), 3, grid, tg);
            } else if (s.flags == HE_QUANT_W4A16_INT4) {
                BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                    {buf_c, off_c, 2}, {buf_out, off_out, 3}};
                add_compute_grid(plan, pso_qmatmul_w4a16_int4, bs, 4, &qp, sizeof(qp), 4, grid, tg);
            } else {
                BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                    {buf_c, off_c, 2}, {buf_out, off_out, 3}};
                add_compute_grid(plan, pso_qmatmul_w8a8, bs, 4, &qp, sizeof(qp), 4, grid, tg);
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
            cp.pad = 0u;
            const uint64_t c_out_g = cp.C_out / cp.groups;
            const uint64_t M = s.rows;
            BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                {has_bias ? buf_c : buf_a, has_bias ? off_c : off_a, 2},
                                {buf_out, off_out, 3}};
            add_compute_grid(plan, pso_conv3d, bs, 4, &cp, sizeof(cp), 4,
                             MTLSizeMake(cap_grid((c_out_g + 31ULL) / 32ULL),
                                         cap_grid((M + 15ULL) / 16ULL),
                                         cap_grid(cp.groups)),
                             MTLSizeMake(16, 16, 1));
            return HE_OK;
        }

        if (s.op == HE_GROUPED_GEMM) {
            emit_zero_bytes(plan, buf_out, off_out, dst.byte_size);
            GroupedGemmParams gp{};
            gp.total_tokens = s.rows;
            gp.N = s.cols;
            gp.K = s.inner;
            gp.E = static_cast<uint32_t>(s.dims[0]);
            gp.trans_b = (s.flags & 1ULL) != 0 ? 1u : 0u;
            gp.x_dtype = slots[a_slot].dtype;
            gp.w_dtype = slots[b_slot].dtype;
            gp.off_dtype = slots[c_slot].dtype;
            gp.out_dtype = dst.dtype;
            BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                {buf_c, off_c, 2}, {buf_out, off_out, 3}};
            add_compute_grid(plan, pso_grouped_gemm, bs, 4, &gp, sizeof(gp), 4,
                             MTLSizeMake(cap_grid((s.cols + 31ULL) / 32ULL),
                                         cap_grid((s.rows + 15ULL) / 16ULL),
                                         cap_grid(gp.E)),
                             MTLSizeMake(16, 16, 1));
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
            pp.pad = 0u;
            BufBinding bs[4] = {{buf_a, off_a, 0}, {buf_b, off_b, 1},
                                {buf_c, off_c, 2}, {buf_out, off_out, 3}};
            add_compute_grid(plan, pso_paged_attn, bs, 4, &pp, sizeof(pp), 4,
                             MTLSizeMake(cap_grid(pp.Hq), cap_grid(pp.num_seqs), 1),
                             MTLSizeMake(32, 8, 1));
            return HE_OK;
        }

        // General v3 ops: direct F32 path or reusable FP32 staging fallback for non-F32 slots.
        const bool all_f32 =
            (dst.dtype == HE_DTYPE_F32) &&
            (!ha || slots[a_slot].dtype == HE_DTYPE_F32) &&
            (!hb || slots[b_slot].dtype == HE_DTYPE_F32) &&
            (!hc || slots[c_slot].dtype == HE_DTYPE_F32);
        if (all_f32) {
            return emit_op_f32_buffers(plan, s, buf_a, off_a, buf_b, off_b,
                                       buf_c, off_c, buf_out, off_out);
        }

        id<MTLBuffer> ea = buf_a, eb = buf_b, ec = buf_c, eo = buf_out;
        NSUInteger eoa = off_a, eob = off_b, eoc = off_c, eoo = off_out;
        if (ha && slots[a_slot].dtype != HE_DTYPE_F32) {
            emit_cast_buf(plan, slots[a_slot].dtype, HE_DTYPE_F32, slots[a_slot].spec.count,
                          buf_a, off_a, f32_tmp_a, 0);
            ea = f32_tmp_a; eoa = 0;
        }
        if (hb && slots[b_slot].dtype != HE_DTYPE_F32) {
            emit_cast_buf(plan, slots[b_slot].dtype, HE_DTYPE_F32, slots[b_slot].spec.count,
                          buf_b, off_b, f32_tmp_b, 0);
            eb = f32_tmp_b; eob = 0;
        }
        if (hc && slots[c_slot].dtype != HE_DTYPE_F32) {
            emit_cast_buf(plan, slots[c_slot].dtype, HE_DTYPE_F32, slots[c_slot].spec.count,
                          buf_c, off_c, f32_tmp_c, 0);
            ec = f32_tmp_c; eoc = 0;
        }
        if (dst.dtype != HE_DTYPE_F32) {
            eo = f32_tmp_out; eoo = 0;
        }
        HE_TRY(emit_op_f32_buffers(plan, s, ea, eoa, eb, eob, ec, eoc, eo, eoo));
        if (dst.dtype != HE_DTYPE_F32) {
            emit_cast_buf(plan, HE_DTYPE_F32, dst.dtype, s.count,
                          f32_tmp_out, 0, buf_out, off_out);
        }
        return HE_OK;
    }

    // --- Fused kernel matchers and plan emitters ---

    id<MTLComputePipelineState> flash_fwd_pso(uint32_t dh) const {
        if (dh == 32) return pso_flash_fwd_d32;
        if (dh == 64) return pso_flash_fwd_d64;
        if (dh == 128) return pso_flash_fwd_d128;
        if (dh == 256) return pso_flash_fwd_d256;
        return nil;
    }

    id<MTLComputePipelineState> flash_bwd_dq_pso(uint32_t dh) const {
        if (dh == 32) return pso_flash_bwd_dq_d32;
        if (dh == 64) return pso_flash_bwd_dq_d64;
        if (dh == 128) return pso_flash_bwd_dq_d128;
        if (dh == 256) return pso_flash_bwd_dq_d256;
        return nil;
    }

    id<MTLComputePipelineState> flash_bwd_dkv_pso(uint32_t dh) const {
        if (dh == 32) return pso_flash_bwd_dkv_d32;
        if (dh == 64) return pso_flash_bwd_dkv_d64;
        if (dh == 128) return pso_flash_bwd_dkv_d128;
        if (dh == 256) return pso_flash_bwd_dkv_d256;
        return nil;
    }

    bool try_fuse_flash_attn_fwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const int idx = st.flash_match_idx[i];
        if (idx < 0) return false;
        const FlashAttnMatch &fm = st.flash_matches[static_cast<size_t>(idx)];
        id<MTLComputePipelineState> pso = flash_fwd_pso(fm.Dh);
        if (!pso) return false;

        id<MTLBuffer> bq = nil, bk = nil, bv = nil, bsc = nil, bmask = nil, bo = nil, blse = nil;
        NSUInteger oq = 0, ok = 0, ov = 0, osc = 0, omask = 0, oo = 0, olse = 0;
        if (!resolve(st.slots[fm.q_in].raw(), bq, oq) ||
            !resolve(st.slots[fm.k_in].raw(), bk, ok) ||
            !resolve(st.slots[fm.v_in].raw(), bv, ov) ||
            !resolve(st.slots[fm.scale_slot].raw(), bsc, osc) ||
            !resolve(st.slots[fm.out_slot].raw(), bo, oo)) {
            return false;
        }
        if (fm.has_mask) {
            if (!resolve(st.slots[fm.mask_slot].raw(), bmask, omask)) return false;
        } else {
            bmask = bq; omask = oq;
        }
        if (fm.save_lse) {
            if (!resolve(st.slots[fm.lse_slot].raw(), blse, olse)) return false;
        } else {
            blse = bo; olse = oo;
        }

        for (uint64_t e : fm.elided) st.elided_slots[e] = 1;

        const uint32_t R = (fm.Dh == 256u) ? 1u : ((fm.Dh == 128u) ? 2u : 4u);
        const uint32_t Br = R * 4u;
        const uint32_t flags = (fm.has_mask ? 1u : 0u) | (fm.interleaved ? 2u : 0u) |
                               (fm.save_lse ? 4u : 0u);
        FlashAttnParams fp{
            fm.B, fm.Hq, fm.Hkv, fm.Tq, fm.Tk, fm.Dh, fm.mask_rows, flags,
            st.slots[fm.q_in].dtype,
            fm.has_mask ? st.slots[fm.mask_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32),
            st.slots[fm.out_slot].dtype, 0u};
        BufBinding bs[7] = {{bq, oq, 0}, {bk, ok, 1}, {bv, ov, 2}, {bsc, osc, 3},
                            {bmask, omask, 4}, {bo, oo, 5}, {blse, olse, 6}};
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
        id<MTLComputePipelineState> pso_dq = flash_bwd_dq_pso(bm.Dh);
        id<MTLComputePipelineState> pso_dkv = flash_bwd_dkv_pso(bm.Dh);
        if (!pso_dq || !pso_dkv) return false;

        id<MTLBuffer> bq = nil, bk = nil, bv = nil, bo = nil, bdo = nil, bsc = nil;
        id<MTLBuffer> bmask = nil, blse = nil, bd = nil, bdq = nil, bdk = nil, bdv = nil;
        NSUInteger oq = 0, ok = 0, ov = 0, oo = 0, odo = 0, osc = 0;
        NSUInteger omask = 0, olse = 0, od = 0, odq = 0, odk = 0, odv = 0;
        if (!resolve(st.slots[bm.q_in].raw(), bq, oq) ||
            !resolve(st.slots[bm.k_in].raw(), bk, ok) ||
            !resolve(st.slots[bm.v_in].raw(), bv, ov) ||
            !resolve(st.slots[bm.o_slot].raw(), bo, oo) ||
            !resolve(st.slots[bm.do_slot].raw(), bdo, odo) ||
            !resolve(st.slots[bm.scale_slot].raw(), bsc, osc) ||
            !resolve(st.slots[bm.lse_slot].raw(), blse, olse) ||
            !resolve(st.slots[bm.d_scratch_slot].raw(), bd, od) ||
            !resolve(st.slots[bm.dq_slot].raw(), bdq, odq) ||
            !resolve(st.slots[bm.dk_slot].raw(), bdk, odk) ||
            !resolve(st.slots[bm.dv_slot].raw(), bdv, odv)) {
            return false;
        }
        if (bm.has_mask) {
            if (!resolve(st.slots[bm.mask_slot].raw(), bmask, omask)) return false;
        } else {
            bmask = bq; omask = oq;
        }

        for (uint64_t e : bm.elided) st.elided_slots[e] = 1;

        const uint32_t R = (bm.Dh == 256u) ? 1u : ((bm.Dh == 128u) ? 2u : 4u);
        const uint32_t tile = R * 4u;
        const uint32_t flags = bm.has_mask ? 1u : 0u;
        FlashAttnParams fp{
            bm.B, bm.Hq, bm.Hkv, bm.Tq, bm.Tk, bm.Dh, bm.mask_rows, flags,
            HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32, 0u};

        BufBinding bs_dq[10] = {
            {bq, oq, 0}, {bk, ok, 1}, {bv, ov, 2}, {bo, oo, 3}, {bdo, odo, 4},
            {bsc, osc, 5}, {bmask, omask, 6}, {blse, olse, 7}, {bdq, odq, 8}, {bd, od, 9}};
        add_compute_grid(plan, pso_dq, bs_dq, 10, &fp, sizeof(fp), 10,
                         MTLSizeMake(cap_grid((static_cast<uint64_t>(bm.Tq) + tile - 1ULL) / tile),
                                     cap_grid(bm.Hq), cap_grid(bm.B)),
                         MTLSizeMake(32, 4, 1));

        BufBinding bs_dkv[10] = {
            {bq, oq, 0}, {bk, ok, 1}, {bv, ov, 2}, {bdo, odo, 3}, {blse, olse, 4},
            {bd, od, 5}, {bsc, osc, 6}, {bmask, omask, 7}, {bdk, odk, 8}, {bdv, odv, 9}};
        add_compute_grid(plan, pso_dkv, bs_dkv, 10, &fp, sizeof(fp), 10,
                         MTLSizeMake(cap_grid((static_cast<uint64_t>(bm.Tk) + tile - 1ULL) / tile),
                                     cap_grid(bm.Hkv), cap_grid(bm.B)),
                         MTLSizeMake(32, 4, 1));
        i = bm.end_slot + 1;
        return true;
    }

    bool try_fuse_implicit_gemm_conv2d(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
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
        if (sm.op != HE_MATMUL || st.eff_a[n1] != i || sm.rank != 0 ||
            st.elide_transpose[st.eff_b[n1]] ||
            sm.rows != M || sm.inner != K || sm.count != M * sm.cols) {
            return false;
        }
        const uint64_t C_out = sm.cols;
        const uint64_t x_slot = st.eff_a[i];
        const uint64_t w_slot = st.eff_b[n1];
        if (!st.is_external(w_slot, i)) return false;

        uint64_t end_slot = n1;
        bool has_bias = false;
        uint64_t bias_slot = 0;
        const uint64_t n2 = st.next_op(n1 + 1);
        if (n2 < st.count && is_row_bcast_2d(st.slots[n2].spec, HE_ADD, M, C_out) &&
            st.eff_a[n2] == n1 && st.is_external(st.eff_b[n2], i) && st.dead_after(n1, n2)) {
            has_bias = true;
            bias_slot = st.eff_b[n2];
            end_slot = n2;
        }
        if (!st.dead_after(i, end_slot)) return false;

        id<MTLBuffer> bx = nil, bw = nil, bb = nil, bout = nil;
        NSUInteger ox = 0, ow = 0, ob = 0, oout = 0;
        if (!resolve(st.slots[x_slot].raw(), bx, ox) ||
            !resolve(st.slots[w_slot].raw(), bw, ow) ||
            !resolve(st.slots[end_slot].raw(), bout, oout)) {
            return false;
        }
        if (has_bias) {
            if (!resolve(st.slots[bias_slot].raw(), bb, ob)) return false;
        } else {
            bb = bx; ob = ox;
        }

        st.elided_slots[i] = 1;
        if (has_bias) st.elided_slots[n1] = 1;

        uint64_t stride_h = 1, pad_h = 0, stride_w = 1, pad_w = 0, dil_h = 1, dil_w = 1;
        window_params(su, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);

        Conv2dImplicitParams cp{
            B, H, W, C_in, out_h, out_w, C_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
            has_bias ? 1u : 0u, 0u};
        BufBinding bs[4] = {{bx, ox, 0}, {bw, ow, 1}, {bb, ob, 2}, {bout, oout, 3}};
        add_compute_grid(plan, pso_implicit_conv2d, bs, 4, &cp, sizeof(cp), 4,
                         MTLSizeMake(cap_grid((C_out + 31ULL) / 32ULL),
                                     cap_grid((M + 31ULL) / 32ULL), 1),
                         MTLSizeMake(16, 16, 1));
        i = end_slot + 1;
        return true;
    }

    bool try_fuse_layernorm_fwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_MEAN || s0.inner != 1 || s0.cols == 0 || s0.count == 0) return false;
        const uint64_t rows = s0.count;
        const uint64_t cols = s0.cols;
        const uint64_t total = rows * cols;
        const uint64_t x_slot = st.eff_a[i];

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

        if (!is_col_bcast_2d(s1, HE_SUB, rows, cols) || st.eff_a[idx[1]] != x_slot ||
            st.eff_b[idx[1]] != idx[0]) return false;
        if (!is_flat_unary_op(s2, HE_SQUARE, total) || st.eff_a[idx[2]] != idx[1]) return false;
        if (s3.op != HE_MEAN || st.eff_a[idx[3]] != idx[2] || s3.count != rows ||
            s3.cols != cols || s3.inner != 1) return false;
        if (!is_right_scalar_op(s4, HE_ADD, rows) || st.eff_a[idx[4]] != idx[3] ||
            !st.is_external(st.eff_b[idx[4]], i)) return false;
        if (!is_flat_unary_op(s5, HE_SQRT, rows) || st.eff_a[idx[5]] != idx[4]) return false;
        if (!is_col_bcast_2d(s6, HE_DIV, rows, cols) || st.eff_a[idx[6]] != idx[1] ||
            st.eff_b[idx[6]] != idx[5]) return false;
        if (!is_row_bcast_2d(s7, HE_MUL, rows, cols) || st.eff_a[idx[7]] != idx[6] ||
            !st.is_external(st.eff_b[idx[7]], i)) return false;
        if (!is_row_bcast_2d(s8, HE_ADD, rows, cols) || st.eff_a[idx[8]] != idx[7] ||
            !st.is_external(st.eff_b[idx[8]], i)) return false;

        id<MTLBuffer> bx = nil, beps = nil, bgam = nil, bbet = nil, bout = nil;
        NSUInteger ox = 0, oeps = 0, ogam = 0, obet = 0, oout = 0;
        if (!resolve(st.slots[x_slot].raw(), bx, ox) ||
            !resolve(st.slots[st.eff_b[idx[4]]].raw(), beps, oeps) ||
            !resolve(st.slots[st.eff_b[idx[7]]].raw(), bgam, ogam) ||
            !resolve(st.slots[st.eff_b[idx[8]]].raw(), bbet, obet) ||
            !resolve(st.slots[idx[8]].raw(), bout, oout)) {
            return false;
        }

        id<MTLBuffer> ibuf[8];
        NSUInteger ioff[8];
        bool need_write[8];
        for (unsigned k = 0; k < 8; ++k) {
            need_write[k] = !st.dead_after(idx[k], idx[8]);
            if (need_write[k]) {
                if (!resolve(st.slots[idx[k]].raw(), ibuf[k], ioff[k])) return false;
            } else {
                ibuf[k] = bout;
                ioff[k] = oout;
            }
        }

        uint32_t write_mask = 0u;
        for (unsigned k = 0; k < 8; ++k) {
            if (need_write[k]) write_mask |= (1u << k);
            else st.elide_if_dead(idx[k], idx[8]);
        }

        LayerNormParams lp{rows, cols, write_mask, 0u};
        BufBinding bs[13] = {
            {bx, ox, 0}, {beps, oeps, 1}, {bgam, ogam, 2}, {bbet, obet, 3}, {bout, oout, 4},
            {ibuf[0], ioff[0], 5}, {ibuf[1], ioff[1], 6}, {ibuf[2], ioff[2], 7},
            {ibuf[3], ioff[3], 8}, {ibuf[4], ioff[4], 9}, {ibuf[5], ioff[5], 10},
            {ibuf[6], ioff[6], 11}, {ibuf[7], ioff[7], 12}};
        add_compute_grid(plan, pso_layernorm_fwd, bs, 13, &lp, sizeof(lp), 13,
                         MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                         MTLSizeMake(kMetalTgSize, 1, 1));
        i = idx[8] + 1;
        return true;
    }

    bool try_fuse_layernorm_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.elide_dead) return false;
        const auto &s0 = st.slots[i].spec;
        if (s0.op != HE_SUM || s0.count != s0.inner) return false;

        const uint64_t dy_slot = st.eff_a[i];
        const uint64_t total = st.slots[dy_slot].spec.count;
        std::vector<uint64_t> db_chain;
        uint64_t rows = 0;
        const uint64_t last_db = collect_leading_reduce_chain(st, i, HE_SUM, db_chain, rows);
        const uint64_t cols = st.slots[last_db].spec.count;
        if (rows < 2 || cols < 2 || rows * cols != total) return false;

        const uint64_t s_dn = st.next_op(last_db + 1);
        const uint64_t s_dyn = s_dn < st.count ? st.next_op(s_dn + 1) : st.count;
        if (s_dyn >= st.count) return false;
        if (!is_row_bcast_2d(st.slots[s_dn].spec, HE_MUL, rows, cols) || st.eff_a[s_dn] != dy_slot)
            return false;
        const uint64_t gamma_slot = st.eff_b[s_dn];

        uint64_t norm_slot = 0, last_dg = 0;
        std::vector<uint64_t> dg_chain;
        if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg))
            return false;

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

        if (!is_col_bcast_2d(sp0, HE_DIV, rows, cols) || st.eff_a[k[0]] != s_dn) return false;
        const uint64_t dev_slot = st.eff_b[k[0]];
        if (!is_col_bcast_2d(sp1, HE_DIV, rows, cols) ||
            st.eff_a[k[1]] != norm_slot || st.eff_b[k[1]] != dev_slot) return false;
        if (!is_flat_binary_op(sp2, HE_MUL, total) ||
            !((st.eff_a[k[2]] == s_dn && st.eff_b[k[2]] == k[1]) ||
              (st.eff_a[k[2]] == k[1] && st.eff_b[k[2]] == s_dn))) return false;
        if (!is_flat_unary_op(sp3, HE_NEG, total) || st.eff_a[k[3]] != k[2]) return false;
        if (sp4.op != HE_SUM || st.eff_a[k[4]] != k[3] ||
            sp4.count != rows || sp4.cols != cols || sp4.inner != 1) return false;
        if (!is_flat_binary_op(sp5, HE_ADD, rows) ||
            st.eff_a[k[5]] != dev_slot || st.eff_b[k[5]] != dev_slot) return false;
        if (!is_flat_binary_op(sp6, HE_DIV, rows) ||
            st.eff_a[k[6]] != k[4] || st.eff_b[k[6]] != k[5]) return false;
        if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6]) return false;
        const uint64_t scale1_slot = st.eff_b[k[7]];
        if (!st.is_external(scale1_slot, i)) return false;
        if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
            sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) return false;
        if (!is_flat_binary_op(sp9, HE_ADD, total) || st.eff_a[k[9]] != st.eff_b[k[9]]) return false;
        const uint64_t centered_slot = st.eff_a[k[9]];

        // Verify norm == centered / dev and centered == x - mean(x).
        if (!is_col_bcast_2d(st.slots[norm_slot].spec, HE_DIV, rows, cols) ||
            st.eff_a[norm_slot] != centered_slot || st.eff_b[norm_slot] != dev_slot) return false;
        if (!is_col_bcast_2d(st.slots[centered_slot].spec, HE_SUB, rows, cols)) return false;
        const uint64_t orig_x_slot = st.eff_a[centered_slot];
        const uint64_t orig_mean_slot = st.eff_b[centered_slot];
        const auto &sp_mean = st.slots[orig_mean_slot].spec;
        if (sp_mean.op != HE_MEAN || st.eff_a[orig_mean_slot] != orig_x_slot ||
            sp_mean.count != rows || sp_mean.cols != cols || sp_mean.inner != 1) return false;

        if (!is_flat_binary_op(sp10, HE_MUL, total) ||
            !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
              (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) return false;
        if (!is_flat_binary_op(sp11, HE_ADD, total) ||
            !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
              (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) return false;
        if (!is_flat_unary_op(sp12, HE_NEG, total) || st.eff_a[k[12]] != k[11]) return false;
        if (sp13.op != HE_SUM || st.eff_a[k[13]] != k[12] ||
            sp13.count != rows || sp13.cols != cols || sp13.inner != 1) return false;
        if (!is_right_scalar_op(sp14, HE_MUL, rows) || st.eff_a[k[14]] != k[13]) return false;
        const uint64_t scale2_slot = st.eff_b[k[14]];
        if (!st.is_external(scale2_slot, i)) return false;
        if (sp15.op != HE_GATHER || sp15.rank != 2 || sp15.dims[0] != rows || sp15.dims[1] != cols ||
            sp15.left[0] != 1 || sp15.left[1] != 0 || st.eff_a[k[15]] != k[14]) return false;
        if (!is_flat_binary_op(sp16, HE_ADD, total) ||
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

        id<MTLBuffer> bdy = nil, bnorm = nil, bdev = nil, bgam = nil, bs1 = nil, bs2 = nil;
        id<MTLBuffer> bdb = nil, bdg = nil, bdx = nil;
        NSUInteger ody = 0, onorm = 0, odev = 0, ogam = 0, os1 = 0, os2 = 0;
        NSUInteger odb = 0, odg = 0, odx = 0;
        if (!resolve(st.slots[dy_slot].raw(), bdy, ody) ||
            !resolve(st.slots[norm_slot].raw(), bnorm, onorm) ||
            !resolve(st.slots[dev_slot].raw(), bdev, odev) ||
            !resolve(st.slots[gamma_slot].raw(), bgam, ogam) ||
            !resolve(st.slots[scale1_slot].raw(), bs1, os1) ||
            !resolve(st.slots[scale2_slot].raw(), bs2, os2) ||
            !resolve(st.slots[last_db].raw(), bdb, odb) ||
            !resolve(st.slots[last_dg].raw(), bdg, odg) ||
            !resolve(st.slots[k[16]].raw(), bdx, odx)) {
            return false;
        }

        for (size_t j = 0; j + 1 < db_chain.size(); ++j) st.elided_slots[db_chain[j]] = 1;
        for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
        st.elided_slots[s_dn] = 1;
        st.elided_slots[s_dyn] = 1;
        for (unsigned j = 0; j < 16; ++j) st.elided_slots[k[j]] = 1;

        NormBwdParams p_dgb{rows, cols, 1u, 0u};
        BufBinding bs_dgb[4] = {{bdy, ody, 0}, {bnorm, onorm, 1}, {bdg, odg, 2}, {bdb, odb, 3}};
        add_compute_grid(plan, pso_norm_bwd_dgb, bs_dgb, 4, &p_dgb, sizeof(p_dgb), 4,
                         MTLSizeMake(cap_grid((cols + 15ULL) / 16ULL), 1, 1),
                         MTLSizeMake(16, 16, 1));

        NormBwdParams p_dx{rows, cols, 0u, 0u};
        BufBinding bs_dx[7] = {{bdy, ody, 0}, {bnorm, onorm, 1}, {bdev, odev, 2},
                               {bgam, ogam, 3}, {bs1, os1, 4}, {bs2, os2, 5}, {bdx, odx, 6}};
        add_compute_grid(plan, pso_layernorm_bwd_dx, bs_dx, 7, &p_dx, sizeof(p_dx), 7,
                         MTLSizeMake(cap_grid(rows), 1, 1), MTLSizeMake(kMetalTgSize, 1, 1));
        i = end_slot + 1;
        return true;
    }

    bool try_fuse_rmsnorm_fwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_unary_op(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t x_slot = st.eff_a[i];
        const uint64_t total = s0.count;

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

        if (s1.op != HE_MEAN || st.eff_a[idx[1]] != idx[0] || s1.inner != 1 || s1.cols == 0 ||
            s1.count == 0 || s1.count * s1.cols != total) return false;
        const uint64_t rows = s1.count;
        const uint64_t cols = s1.cols;
        if (!is_right_scalar_op(s2, HE_ADD, rows) || st.eff_a[idx[2]] != idx[1] ||
            !st.is_external(st.eff_b[idx[2]], i)) return false;
        if (!is_flat_unary_op(s3, HE_RSQRT, rows) || st.eff_a[idx[3]] != idx[2]) return false;
        if (!is_col_bcast_2d(s4, HE_MUL, rows, cols) || st.eff_a[idx[4]] != x_slot ||
            st.eff_b[idx[4]] != idx[3]) return false;
        if (!is_row_bcast_2d(s5, HE_MUL, rows, cols) || st.eff_a[idx[5]] != idx[4] ||
            !st.is_external(st.eff_b[idx[5]], i)) return false;

        id<MTLBuffer> bx = nil, beps = nil, bsc = nil, bout = nil;
        NSUInteger ox = 0, oeps = 0, osc = 0, oout = 0;
        if (!resolve(st.slots[x_slot].raw(), bx, ox) ||
            !resolve(st.slots[st.eff_b[idx[2]]].raw(), beps, oeps) ||
            !resolve(st.slots[st.eff_b[idx[5]]].raw(), bsc, osc) ||
            !resolve(st.slots[idx[5]].raw(), bout, oout)) {
            return false;
        }

        id<MTLBuffer> ibuf[5];
        NSUInteger ioff[5];
        bool need_write[5];
        for (unsigned k = 0; k < 5; ++k) {
            need_write[k] = !st.dead_after(idx[k], idx[5]);
            if (need_write[k]) {
                if (!resolve(st.slots[idx[k]].raw(), ibuf[k], ioff[k])) return false;
            } else {
                ibuf[k] = bout;
                ioff[k] = oout;
            }
        }

        uint32_t write_mask = 0u;
        for (unsigned k = 0; k < 5; ++k) {
            if (need_write[k]) write_mask |= (1u << k);
            else st.elide_if_dead(idx[k], idx[5]);
        }

        RmsNormParams rp{rows, cols, write_mask, 0u};
        BufBinding bs[9] = {
            {bx, ox, 0}, {beps, oeps, 1}, {bsc, osc, 2}, {bout, oout, 3},
            {ibuf[0], ioff[0], 4}, {ibuf[1], ioff[1], 5}, {ibuf[2], ioff[2], 6},
            {ibuf[3], ioff[3], 7}, {ibuf[4], ioff[4], 8}};
        add_compute_grid(plan, pso_rmsnorm_fwd, bs, 9, &rp, sizeof(rp), 9,
                         MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                         MTLSizeMake(kMetalTgSize, 1, 1));
        i = idx[5] + 1;
        return true;
    }

    bool try_fuse_rmsnorm_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.elide_dead) return false;
        const auto &s_dn = st.slots[i].spec;
        if (s_dn.op != HE_MUL || s_dn.rank != 2 || s_dn.left[0] != s_dn.dims[1] ||
            s_dn.left[1] != 1 || s_dn.right[0] != 0 || s_dn.right[1] != 1) {
            return false;
        }
        const uint64_t rows = s_dn.dims[0], cols = s_dn.dims[1], total = rows * cols;
        if (rows < 2 || cols < 2) return false;
        const uint64_t dy_slot = st.eff_a[i];
        const uint64_t scale_slot = st.eff_b[i];

        const uint64_t s_dyn = st.next_op(i + 1);
        uint64_t norm_slot = 0, last_dg = 0;
        std::vector<uint64_t> dg_chain;
        if (!match_norm_dgamma_chain(st, s_dyn, dy_slot, rows, cols, norm_slot, dg_chain, last_dg))
            return false;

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

        if (!is_col_bcast_2d(sp0, HE_MUL, rows, cols) || st.eff_a[k[0]] != i) return false;
        const uint64_t inv_rms_slot = st.eff_b[k[0]];
        if (!is_flat_binary_op(sp1, HE_MUL, total)) return false;
        uint64_t x_slot = 0;
        if (st.eff_a[k[1]] == i) x_slot = st.eff_b[k[1]];
        else if (st.eff_b[k[1]] == i) x_slot = st.eff_a[k[1]];
        else return false;

        if (!is_col_bcast_2d(st.slots[norm_slot].spec, HE_MUL, rows, cols) ||
            st.eff_a[norm_slot] != x_slot || st.eff_b[norm_slot] != inv_rms_slot) return false;
        if (sp2.op != HE_SUM || st.eff_a[k[2]] != k[1] ||
            sp2.count != rows || sp2.cols != cols || sp2.inner != 1) return false;
        if (!is_flat_unary_op(sp3, HE_SQUARE, rows) || st.eff_a[k[3]] != inv_rms_slot) return false;
        if (!is_flat_binary_op(sp4, HE_MUL, rows) ||
            !((st.eff_a[k[4]] == k[3] && st.eff_b[k[4]] == inv_rms_slot) ||
              (st.eff_a[k[4]] == inv_rms_slot && st.eff_b[k[4]] == k[3]))) return false;
        if (!is_right_scalar_op(sp5, HE_MUL, rows) || st.eff_a[k[5]] != k[4]) return false;
        const uint64_t coeff1_slot = st.eff_b[k[5]];
        if (!st.is_external(coeff1_slot, i)) return false;
        if (!is_flat_binary_op(sp6, HE_MUL, rows) ||
            !((st.eff_a[k[6]] == k[2] && st.eff_b[k[6]] == k[5]) ||
              (st.eff_a[k[6]] == k[5] && st.eff_b[k[6]] == k[2]))) return false;
        if (!is_right_scalar_op(sp7, HE_MUL, rows) || st.eff_a[k[7]] != k[6]) return false;
        const uint64_t coeff2_slot = st.eff_b[k[7]];
        if (!st.is_external(coeff2_slot, i)) return false;
        if (sp8.op != HE_GATHER || sp8.rank != 2 || sp8.dims[0] != rows || sp8.dims[1] != cols ||
            sp8.left[0] != 1 || sp8.left[1] != 0 || st.eff_a[k[8]] != k[7]) return false;
        if (!is_flat_binary_op(sp9, HE_ADD, total) ||
            st.eff_a[k[9]] != x_slot || st.eff_b[k[9]] != x_slot) return false;
        if (!is_flat_binary_op(sp10, HE_MUL, total) ||
            !((st.eff_a[k[10]] == k[8] && st.eff_b[k[10]] == k[9]) ||
              (st.eff_a[k[10]] == k[9] && st.eff_b[k[10]] == k[8]))) return false;
        if (!is_flat_binary_op(sp11, HE_ADD, total) ||
            !((st.eff_a[k[11]] == k[0] && st.eff_b[k[11]] == k[10]) ||
              (st.eff_a[k[11]] == k[10] && st.eff_b[k[11]] == k[0]))) return false;

        const uint64_t end_slot = k[11];
        for (size_t j = 0; j + 1 < dg_chain.size(); ++j)
            if (!st.dead_after(dg_chain[j], end_slot)) return false;
        if (!st.dead_after(i, end_slot) || !st.dead_after(s_dyn, end_slot)) return false;
        for (unsigned j = 0; j < 11; ++j)
            if (!st.dead_after(k[j], end_slot)) return false;

        id<MTLBuffer> bdy = nil, bnorm = nil, binv = nil, bsc = nil, bc1 = nil, bc2 = nil;
        id<MTLBuffer> bdg = nil, bdx = nil;
        NSUInteger ody = 0, onorm = 0, oinv = 0, osc = 0, oc1 = 0, oc2 = 0, odg = 0, odx = 0;
        if (!resolve(st.slots[dy_slot].raw(), bdy, ody) ||
            !resolve(st.slots[norm_slot].raw(), bnorm, onorm) ||
            !resolve(st.slots[inv_rms_slot].raw(), binv, oinv) ||
            !resolve(st.slots[scale_slot].raw(), bsc, osc) ||
            !resolve(st.slots[coeff1_slot].raw(), bc1, oc1) ||
            !resolve(st.slots[coeff2_slot].raw(), bc2, oc2) ||
            !resolve(st.slots[last_dg].raw(), bdg, odg) ||
            !resolve(st.slots[k[11]].raw(), bdx, odx)) {
            return false;
        }

        for (size_t j = 0; j + 1 < dg_chain.size(); ++j) st.elided_slots[dg_chain[j]] = 1;
        st.elided_slots[i] = 1;
        st.elided_slots[s_dyn] = 1;
        for (unsigned j = 0; j < 11; ++j) st.elided_slots[k[j]] = 1;

        NormBwdParams p_dg{rows, cols, 0u, 0u};
        BufBinding bs_dg[4] = {{bdy, ody, 0}, {bnorm, onorm, 1}, {bdg, odg, 2}, {bdg, odg, 3}};
        add_compute_grid(plan, pso_norm_bwd_dgb, bs_dg, 4, &p_dg, sizeof(p_dg), 4,
                         MTLSizeMake(cap_grid((cols + 15ULL) / 16ULL), 1, 1),
                         MTLSizeMake(16, 16, 1));

        NormBwdParams p_dx{rows, cols, 0u, 0u};
        BufBinding bs_dx[7] = {{bdy, ody, 0}, {bnorm, onorm, 1}, {binv, oinv, 2},
                               {bsc, osc, 3}, {bc1, oc1, 4}, {bc2, oc2, 5}, {bdx, odx, 6}};
        add_compute_grid(plan, pso_rmsnorm_bwd_dx, bs_dx, 7, &p_dx, sizeof(p_dx), 7,
                         MTLSizeMake(cap_grid(rows), 1, 1), MTLSizeMake(kMetalTgSize, 1, 1));
        i = end_slot + 1;
        return true;
    }

    bool try_fuse_scale_mask_softmax(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s0 = st.slots[i].spec;
        if (!is_right_scalar_op(s0, HE_MUL, s0.count)) return false;
        const uint64_t x_slot = st.eff_a[i];
        const uint64_t scale_slot = st.eff_b[i];
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count) return false;

        const auto &s1 = st.slots[n1].spec;
        bool has_mask = false;
        uint64_t mask_slot = 0, mask_rows = 1;
        uint64_t ls_slot = n1, exp_slot = 0;

        if (s1.op == HE_ADD && st.eff_a[n1] == i && s1.count == s0.count) {
            const uint64_t n2 = st.next_op(n1 + 1);
            const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
            if (n3 >= st.count) return false;
            const auto &s2 = st.slots[n2].spec;
            const auto &s3 = st.slots[n3].spec;
            if (s2.op != HE_LOG_SOFTMAX || st.eff_a[n2] != n1 || s2.inner != 1 ||
                !is_flat_unary_op(s3, HE_EXP, s0.count) || st.eff_a[n3] != n2) {
                return false;
            }
            const uint64_t rows = s2.count / s2.cols;
            if (s1.rank == 2 && s1.left[0] == s1.dims[1] && s1.left[1] == 1 &&
                s1.right[0] == 0 && s1.right[1] == 1 && s1.dims[1] % s2.cols == 0) {
                mask_rows = s1.dims[1] / s2.cols;
            } else if (is_flat_binary_op(s1, HE_ADD, s0.count)) {
                mask_rows = rows;
            } else {
                return false;
            }
            has_mask = true;
            mask_slot = st.eff_b[n1];
            if (!st.is_external(mask_slot, i)) return false;
            ls_slot = n2;
            exp_slot = n3;
        } else if (s1.op == HE_LOG_SOFTMAX && st.eff_a[n1] == i && s1.inner == 1) {
            const uint64_t n2 = st.next_op(n1 + 1);
            if (n2 >= st.count || !is_flat_unary_op(st.slots[n2].spec, HE_EXP, s0.count) ||
                st.eff_a[n2] != n1) {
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

        id<MTLBuffer> bx = nil, bsc = nil, bmask = nil, bexp = nil;
        NSUInteger ox = 0, osc = 0, omask = 0, oexp = 0;
        if (!resolve(st.slots[x_slot].raw(), bx, ox) ||
            !resolve(st.slots[scale_slot].raw(), bsc, osc) ||
            !resolve(st.slots[exp_slot].raw(), bexp, oexp)) {
            return false;
        }
        if (has_mask) {
            if (!resolve(st.slots[mask_slot].raw(), bmask, omask)) return false;
        } else {
            bmask = bx; omask = ox;
        }

        const bool write_scaled = !st.dead_after(i, exp_slot);
        const bool write_masked = has_mask && !st.dead_after(n1, exp_slot);
        const bool write_log = !st.dead_after(ls_slot, exp_slot);

        id<MTLBuffer> b_scaled = bexp, b_masked = bexp, b_log = bexp;
        NSUInteger o_scaled = oexp, o_masked = oexp, o_log = oexp;
        if (write_scaled && !resolve(st.slots[i].raw(), b_scaled, o_scaled)) return false;
        if (write_masked && !resolve(st.slots[n1].raw(), b_masked, o_masked)) return false;
        if (write_log && !resolve(st.slots[ls_slot].raw(), b_log, o_log)) return false;

        if (!write_scaled) st.elide_if_dead(i, exp_slot);
        if (has_mask && !write_masked) st.elide_if_dead(n1, exp_slot);
        if (!write_log) st.elide_if_dead(ls_slot, exp_slot);

        uint32_t flags = 1u;
        if (has_mask) flags |= 2u;
        if (write_scaled) flags |= 4u;
        if (write_masked) flags |= 8u;
        if (write_log) flags |= 16u;

        SoftmaxFusedParams sp{rows, cols, mask_rows, flags, 0u};
        BufBinding bs[7] = {{bx, ox, 0}, {bsc, osc, 1}, {bmask, omask, 2}, {bexp, oexp, 3},
                            {b_scaled, o_scaled, 4}, {b_masked, o_masked, 5}, {b_log, o_log, 6}};
        add_compute_grid(plan, pso_softmax_fused, bs, 7, &sp, sizeof(sp), 7,
                         MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                         MTLSizeMake(kMetalTgSize, 1, 1));
        i = exp_slot + 1;
        return true;
    }

    bool try_fuse_softmax(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        const auto &s = st.slots[i].spec;
        if (s.op != HE_LOG_SOFTMAX || s.inner != 1) return false;
        const uint64_t n1 = st.next_op(i + 1);
        if (n1 >= st.count || !is_flat_unary_op(st.slots[n1].spec, HE_EXP, s.count) ||
            st.eff_a[n1] != i) {
            return false;
        }
        const uint64_t x_slot = st.eff_a[i];
        const uint64_t cols = s.cols;
        const uint64_t rows = s.count / cols;

        id<MTLBuffer> bx = nil, bexp = nil;
        NSUInteger ox = 0, oexp = 0;
        if (!resolve(st.slots[x_slot].raw(), bx, ox) ||
            !resolve(st.slots[n1].raw(), bexp, oexp)) {
            return false;
        }

        const bool write_log = !st.dead_after(i, n1);
        id<MTLBuffer> b_log = bexp;
        NSUInteger o_log = oexp;
        if (write_log && !resolve(st.slots[i].raw(), b_log, o_log)) return false;
        if (!write_log) st.elide_if_dead(i, n1);

        const uint32_t flags = write_log ? 16u : 0u;
        SoftmaxFusedParams sp{rows, cols, 1ULL, flags, 0u};
        BufBinding bs[7] = {{bx, ox, 0}, {bx, ox, 1}, {bx, ox, 2}, {bexp, oexp, 3},
                            {bexp, oexp, 4}, {bexp, oexp, 5}, {b_log, o_log, 6}};
        add_compute_grid(plan, pso_softmax_fused, bs, 7, &sp, sizeof(sp), 7,
                         MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1),
                         MTLSizeMake(kMetalTgSize, 1, 1));
        i = n1 + 1;
        return true;
    }

    bool try_fuse_softmax_bwd(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        const uint64_t n = s0.count;
        if (!is_flat_binary_op(s0, HE_MUL, n)) return false;

        const uint64_t n1 = st.next_op(i + 1);
        const uint64_t n2 = n1 < st.count ? st.next_op(n1 + 1) : st.count;
        const uint64_t n3 = n2 < st.count ? st.next_op(n2 + 1) : st.count;
        if (n3 >= st.count) return false;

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

        if (!is_flat_binary_op(s3, HE_SUB, n) || st.eff_a[n3] != i || st.eff_b[n3] != n2)
            return false;

        uint64_t end_slot = n3;
        bool has_scale = false;
        uint64_t scale_slot = 0;
        const uint64_t n4 = st.next_op(n3 + 1);
        if (n4 < st.count && is_right_scalar_op(st.slots[n4].spec, HE_MUL, n) &&
            st.eff_a[n4] == n3 && st.is_external(st.eff_b[n4], i) && st.dead_after(n3, n4)) {
            has_scale = true;
            scale_slot = st.eff_b[n4];
            end_slot = n4;
        }
        if (!st.dead_after(i, end_slot) || !st.dead_after(n1, end_slot) ||
            !st.dead_after(n2, end_slot)) {
            return false;
        }

        id<MTLBuffer> bdp = nil, bpr = nil, bsc = nil, bout = nil;
        NSUInteger odp = 0, opr = 0, osc = 0, oout = 0;
        if (!resolve(st.slots[dp_slot].raw(), bdp, odp) ||
            !resolve(st.slots[probs_slot].raw(), bpr, opr) ||
            !resolve(st.slots[end_slot].raw(), bout, oout)) {
            return false;
        }
        if (has_scale) {
            if (!resolve(st.slots[scale_slot].raw(), bsc, osc)) return false;
        } else {
            bsc = bdp; osc = odp;
        }

        st.elided_slots[i] = 1;
        st.elided_slots[n1] = 1;
        st.elided_slots[n2] = 1;
        if (has_scale) st.elided_slots[n3] = 1;

        SoftmaxBwdParams sp{rows, cols, has_scale ? 1u : 0u, 0u};
        BufBinding bs[4] = {{bdp, odp, 0}, {bpr, opr, 1}, {bsc, osc, 2}, {bout, oout, 3}};
        add_compute_grid(plan, pso_softmax_bwd, bs, 4, &sp, sizeof(sp), 4,
                         MTLSizeMake(cap_grid(rows), 1, 1), MTLSizeMake(kMetalTgSize, 1, 1));
        i = end_slot + 1;
        return true;
    }

    bool try_fuse_adam_powers(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_binary_op(s0, HE_MUL, 1)) return false;
        const uint64_t k1 = st.next_op(i + 1);
        const uint64_t k2 = k1 < st.count ? st.next_op(k1 + 1) : st.count;
        const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
        if (k3 >= st.count) return false;
        const auto &s1 = st.slots[k1].spec;
        const auto &s2 = st.slots[k2].spec;
        const auto &s3 = st.slots[k3].spec;
        if (!is_flat_binary_op(s1, HE_SUB, 1) || st.eff_b[k1] != i ||
            !st.is_external(st.eff_a[k1], i) ||
            !is_flat_binary_op(s2, HE_MUL, 1) || !st.is_external(st.eff_a[k2], i) ||
            !st.is_external(st.eff_b[k2], i) ||
            !is_flat_binary_op(s3, HE_SUB, 1) || st.eff_b[k3] != k2 ||
            st.eff_a[k1] != st.eff_a[k3]) {
            return false;
        }
        id<MTLBuffer> bp1 = nil, bb1 = nil, bone = nil, bp2 = nil, bb2 = nil;
        id<MTLBuffer> bp1o = nil, bc1o = nil, bp2o = nil, bc2o = nil;
        NSUInteger op1 = 0, ob1 = 0, oone = 0, op2 = 0, ob2 = 0;
        NSUInteger op1o = 0, oc1o = 0, op2o = 0, oc2o = 0;
        if (!resolve(st.slots[st.eff_a[i]].raw(), bp1, op1) ||
            !resolve(st.slots[st.eff_b[i]].raw(), bb1, ob1) ||
            !resolve(st.slots[st.eff_a[k1]].raw(), bone, oone) ||
            !resolve(st.slots[st.eff_a[k2]].raw(), bp2, op2) ||
            !resolve(st.slots[st.eff_b[k2]].raw(), bb2, ob2) ||
            !resolve(st.slots[i].raw(), bp1o, op1o) ||
            !resolve(st.slots[k1].raw(), bc1o, oc1o) ||
            !resolve(st.slots[k2].raw(), bp2o, op2o) ||
            !resolve(st.slots[k3].raw(), bc2o, oc2o)) {
            return false;
        }
        const bool chk1 = st.consume_update_check(i);
        const bool chk2 = st.consume_update_check(k2);
        const uint32_t flags = (chk1 ? 1u : 0u) | (chk2 ? 2u : 0u);

        AdamPowersParams pp{flags, 0u};
        BufBinding bs[10] = {
            {bp1, op1, 0}, {bb1, ob1, 1}, {bone, oone, 2}, {bp2, op2, 3}, {bb2, ob2, 4},
            {bp1o, op1o, 5}, {bc1o, oc1o, 6}, {bp2o, op2o, 7}, {bc2o, oc2o, 8},
            {invalid_buf, 0, 9}};
        add_compute_grid(plan, pso_adam_powers, bs, 10, &pp, sizeof(pp), 10,
                         MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
        i = k3 + 1;
        return true;
    }

    bool try_fuse_adam_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_unary_op(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t n = s0.count;

        uint64_t idx[12];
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
            is_right_scalar_op(o1, HE_MUL, n) && st.eff_a[idx[1]] == grad && st.is_external(st.eff_b[idx[1]], i) &&
            is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[idx[2]] == idx[0] && st.is_external(st.eff_b[idx[2]], i) &&
            is_right_scalar_op(o3, HE_MUL, n) && st.is_external(st.eff_a[idx[3]], i) && st.is_external(st.eff_b[idx[3]], i) &&
            is_flat_binary_op(o4, HE_ADD, n) && st.eff_a[idx[4]] == idx[3] && st.eff_b[idx[4]] == idx[1] &&
            is_right_scalar_op(o5, HE_MUL, n) && st.is_external(st.eff_a[idx[5]], i) && st.is_external(st.eff_b[idx[5]], i) &&
            is_flat_binary_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[2] &&
            is_right_scalar_op(o7, HE_DIV, n) && st.eff_a[idx[7]] == idx[4] && st.is_external(st.eff_b[idx[7]], i) &&
            is_right_scalar_op(o8, HE_DIV, n) && st.eff_a[idx[8]] == idx[6] && st.is_external(st.eff_b[idx[8]], i) &&
            is_flat_unary_op(o9, HE_SQRT, n) && st.eff_a[idx[9]] == idx[8] &&
            is_right_scalar_op(o10, HE_ADD, n) && st.eff_a[idx[10]] == idx[9] && st.is_external(st.eff_b[idx[10]], i) &&
            is_flat_binary_op(o11, HE_DIV, n) && st.eff_a[idx[11]] == idx[7] && st.eff_b[idx[11]] == idx[10];
        if (!head_ok) return false;

        uint64_t w_slot = 0, w_out_slot = 0, lr_slot = 0, wd_slot = 0;
        bool has_wd = false;
        uint64_t tail[4]{};
        unsigned tail_len = 0;
        if (!match_descend_tail(st, st.next_op(idx[11] + 1), n, idx[11], i,
                                w_slot, w_out_slot, lr_slot, has_wd, wd_slot, tail, tail_len)) {
            return false;
        }
        const uint64_t end_pos = w_out_slot;
        for (unsigned k = 0; k < 12; ++k) {
            if (k == 4 || k == 6) continue;
            if (!st.dead_after(idx[k], end_pos)) return false;
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) {
            if (!st.dead_after(tail[k], end_pos)) return false;
        }

        id<MTLBuffer> bg = nil, bmi = nil, bvi = nil, bwi = nil;
        id<MTLBuffer> bmo = nil, bvo = nil, bwo = nil;
        id<MTLBuffer> ba1 = nil, ba2 = nil, bb1 = nil, bb2 = nil;
        id<MTLBuffer> bc1 = nil, bc2 = nil, beps = nil, blr = nil, bwd = nil;
        NSUInteger og = 0, omi = 0, ovi = 0, owi = 0, omo = 0, ovo = 0, owo = 0;
        NSUInteger oa1 = 0, oa2 = 0, ob1 = 0, ob2 = 0, oc1 = 0, oc2 = 0, oeps = 0, olr = 0, owd = 0;
        if (!resolve(st.slots[grad].raw(), bg, og) ||
            !resolve(st.slots[st.eff_a[idx[3]]].raw(), bmi, omi) ||
            !resolve(st.slots[st.eff_a[idx[5]]].raw(), bvi, ovi) ||
            !resolve(st.slots[w_slot].raw(), bwi, owi) ||
            !resolve(st.slots[idx[4]].raw(), bmo, omo) ||
            !resolve(st.slots[idx[6]].raw(), bvo, ovo) ||
            !resolve(st.slots[w_out_slot].raw(), bwo, owo) ||
            !resolve(st.slots[st.eff_b[idx[1]]].raw(), ba1, oa1) ||
            !resolve(st.slots[st.eff_b[idx[2]]].raw(), ba2, oa2) ||
            !resolve(st.slots[st.eff_b[idx[3]]].raw(), bb1, ob1) ||
            !resolve(st.slots[st.eff_b[idx[5]]].raw(), bb2, ob2) ||
            !resolve(st.slots[st.eff_b[idx[7]]].raw(), bc1, oc1) ||
            !resolve(st.slots[st.eff_b[idx[8]]].raw(), bc2, oc2) ||
            !resolve(st.slots[st.eff_b[idx[10]]].raw(), beps, oeps) ||
            !resolve(st.slots[lr_slot].raw(), blr, olr)) {
            return false;
        }
        if (has_wd) {
            if (!resolve(st.slots[wd_slot].raw(), bwd, owd)) return false;
        } else {
            bwd = blr; owd = olr;
        }

        for (unsigned k = 0; k < 12; ++k) {
            if (k == 4 || k == 6) continue;
            st.elide_if_dead(idx[k], end_pos);
        }
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const bool chk_m = st.consume_update_check(idx[4]);
        const bool chk_v = st.consume_update_check(idx[6]);
        const bool chk_w = st.consume_update_check(w_out_slot);
        const uint32_t flags = (has_wd ? 1u : 0u) | (chk_m ? 2u : 0u) |
                               (chk_v ? 4u : 0u) | (chk_w ? 8u : 0u);

        AdamParams ap{n, flags, 0u};
        BufBinding bs[17] = {
            {bg, og, 0}, {bmi, omi, 1}, {bvi, ovi, 2}, {bwi, owi, 3},
            {bmo, omo, 4}, {bvo, ovo, 5}, {bwo, owo, 6},
            {ba1, oa1, 7}, {ba2, oa2, 8}, {bb1, ob1, 9}, {bb2, ob2, 10},
            {bc1, oc1, 11}, {bc2, oc2, 12}, {beps, oeps, 13}, {blr, olr, 14},
            {bwd, owd, 15}, {invalid_buf, 0, 16}};
        add_compute_1d(plan, pso_adam_step, bs, 17, &ap, sizeof(ap), 17, n);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_amsgrad_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_flat_unary_op(s0, HE_SQUARE, s0.count)) return false;
        const uint64_t n = s0.count;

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
            is_right_scalar_op(o1, HE_MUL, n) && st.eff_a[idx[1]] == grad && st.is_external(st.eff_b[idx[1]], i) &&
            is_right_scalar_op(o2, HE_MUL, n) && st.eff_a[idx[2]] == idx[0] && st.is_external(st.eff_b[idx[2]], i) &&
            is_right_scalar_op(o3, HE_MUL, n) && st.is_external(st.eff_a[idx[3]], i) && st.is_external(st.eff_b[idx[3]], i) &&
            is_flat_binary_op(o4, HE_ADD, n) && st.eff_a[idx[4]] == idx[3] && st.eff_b[idx[4]] == idx[1] &&
            is_right_scalar_op(o5, HE_MUL, n) && st.is_external(st.eff_a[idx[5]], i) && st.is_external(st.eff_b[idx[5]], i) &&
            is_flat_binary_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[5] && st.eff_b[idx[6]] == idx[2] &&
            is_right_scalar_op(o7, HE_DIV, n) && st.eff_a[idx[7]] == idx[4] && st.is_external(st.eff_b[idx[7]], i) &&
            is_flat_binary_op(o8, HE_MAX, n) && st.is_external(st.eff_a[idx[8]], i) && st.eff_b[idx[8]] == idx[6] &&
            is_right_scalar_op(o9, HE_DIV, n) && st.eff_a[idx[9]] == idx[8] && st.is_external(st.eff_b[idx[9]], i) &&
            is_flat_unary_op(o10, HE_SQRT, n) && st.eff_a[idx[10]] == idx[9] &&
            is_right_scalar_op(o11, HE_ADD, n) && st.eff_a[idx[11]] == idx[10] && st.is_external(st.eff_b[idx[11]], i) &&
            is_flat_binary_op(o12, HE_DIV, n) && st.eff_a[idx[12]] == idx[7] && st.eff_b[idx[12]] == idx[11];
        if (!head_ok) return false;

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

        id<MTLBuffer> bg = nil, bmi = nil, bvi = nil, bvmi = nil, bwi = nil;
        id<MTLBuffer> bmo = nil, bvo = nil, bvmo = nil, bwo = nil;
        id<MTLBuffer> ba1 = nil, ba2 = nil, bb1 = nil, bb2 = nil;
        id<MTLBuffer> bc1 = nil, bc2 = nil, beps = nil, blr = nil, bwd = nil;
        NSUInteger og = 0, omi = 0, ovi = 0, ovmi = 0, owi = 0;
        NSUInteger omo = 0, ovo = 0, ovmo = 0, owo = 0;
        NSUInteger oa1 = 0, oa2 = 0, ob1 = 0, ob2 = 0, oc1 = 0, oc2 = 0, oeps = 0, olr = 0, owd = 0;
        if (!resolve(st.slots[grad].raw(), bg, og) ||
            !resolve(st.slots[st.eff_a[idx[3]]].raw(), bmi, omi) ||
            !resolve(st.slots[st.eff_a[idx[5]]].raw(), bvi, ovi) ||
            !resolve(st.slots[st.eff_a[idx[8]]].raw(), bvmi, ovmi) ||
            !resolve(st.slots[w_in].raw(), bwi, owi) ||
            !resolve(st.slots[idx[4]].raw(), bmo, omo) ||
            !resolve(st.slots[idx[6]].raw(), bvo, ovo) ||
            !resolve(st.slots[idx[8]].raw(), bvmo, ovmo) ||
            !resolve(st.slots[w_out].raw(), bwo, owo) ||
            !resolve(st.slots[st.eff_b[idx[1]]].raw(), ba1, oa1) ||
            !resolve(st.slots[st.eff_b[idx[2]]].raw(), ba2, oa2) ||
            !resolve(st.slots[st.eff_b[idx[3]]].raw(), bb1, ob1) ||
            !resolve(st.slots[st.eff_b[idx[5]]].raw(), bb2, ob2) ||
            !resolve(st.slots[st.eff_b[idx[7]]].raw(), bc1, oc1) ||
            !resolve(st.slots[st.eff_b[idx[9]]].raw(), bc2, oc2) ||
            !resolve(st.slots[st.eff_b[idx[11]]].raw(), beps, oeps) ||
            !resolve(st.slots[lr_slot].raw(), blr, olr)) {
            return false;
        }
        if (has_wd) {
            if (!resolve(st.slots[wd_slot].raw(), bwd, owd)) return false;
        } else {
            bwd = blr; owd = olr;
        }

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
        BufBinding bs[19] = {
            {bg, og, 0}, {bmi, omi, 1}, {bvi, ovi, 2}, {bvmi, ovmi, 3}, {bwi, owi, 4},
            {bmo, omo, 5}, {bvo, ovo, 6}, {bvmo, ovmo, 7}, {bwo, owo, 8},
            {ba1, oa1, 9}, {ba2, oa2, 10}, {bb1, ob1, 11}, {bb2, ob2, 12},
            {bc1, oc1, 13}, {bc2, oc2, 14}, {beps, oeps, 15}, {blr, olr, 16},
            {bwd, owd, 17}, {invalid_buf, 0, 18}};
        add_compute_1d(plan, pso_amsgrad_step, bs, 19, &op, sizeof(op), 19, n);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_lion_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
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
            st.is_external(m_in, i) && st.is_external(st.eff_b[idx[0]], i) &&
            is_right_scalar_op(o1, HE_MUL, n) && st.is_external(grad, i) && st.is_external(st.eff_b[idx[1]], i) &&
            is_flat_binary_op(o2, HE_ADD, n) && st.eff_a[idx[2]] == idx[0] && st.eff_b[idx[2]] == idx[1] &&
            is_flat_unary_op(o3, HE_SIGN, n) && st.eff_a[idx[3]] == idx[2] &&
            is_right_scalar_op(o4, HE_MUL, n) && st.eff_a[idx[4]] == m_in && st.is_external(st.eff_b[idx[4]], i) &&
            is_right_scalar_op(o5, HE_MUL, n) && st.eff_a[idx[5]] == grad && st.is_external(st.eff_b[idx[5]], i) &&
            is_flat_binary_op(o6, HE_ADD, n) && st.eff_a[idx[6]] == idx[4] && st.eff_b[idx[6]] == idx[5];
        if (!head_ok) return false;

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

        id<MTLBuffer> bg = nil, bmi = nil, bwi = nil, bmo = nil, bwo = nil;
        id<MTLBuffer> bb1 = nil, ba1 = nil, bb2 = nil, ba2 = nil, blr = nil, bwd = nil;
        NSUInteger og = 0, omi = 0, owi = 0, omo = 0, owo = 0;
        NSUInteger ob1 = 0, oa1 = 0, ob2 = 0, oa2 = 0, olr = 0, owd = 0;
        if (!resolve(st.slots[grad].raw(), bg, og) ||
            !resolve(st.slots[m_in].raw(), bmi, omi) ||
            !resolve(st.slots[w_in].raw(), bwi, owi) ||
            !resolve(st.slots[idx[6]].raw(), bmo, omo) ||
            !resolve(st.slots[w_out].raw(), bwo, owo) ||
            !resolve(st.slots[st.eff_b[idx[0]]].raw(), bb1, ob1) ||
            !resolve(st.slots[st.eff_b[idx[1]]].raw(), ba1, oa1) ||
            !resolve(st.slots[st.eff_b[idx[4]]].raw(), bb2, ob2) ||
            !resolve(st.slots[st.eff_b[idx[5]]].raw(), ba2, oa2) ||
            !resolve(st.slots[lr_slot].raw(), blr, olr)) {
            return false;
        }
        if (has_wd) {
            if (!resolve(st.slots[wd_slot].raw(), bwd, owd)) return false;
        } else {
            bwd = blr; owd = olr;
        }

        for (unsigned k = 0; k < 6; ++k) st.elide_if_dead(idx[k], end_pos);
        for (unsigned k = 0; k + 1 < tail_len; ++k) st.elide_if_dead(tail[k], end_pos);

        const uint32_t flags =
            (has_wd ? 1u : 0u) |
            (st.consume_update_check(idx[6]) ? 2u : 0u) |
            (st.consume_update_check(w_out) ? 4u : 0u);

        OptStepParams op{n, flags, 0u};
        BufBinding bs[12] = {
            {bg, og, 0}, {bmi, omi, 1}, {bwi, owi, 2}, {bmo, omo, 3}, {bwo, owo, 4},
            {bb1, ob1, 5}, {ba1, oa1, 6}, {bb2, ob2, 7}, {ba2, oa2, 8},
            {blr, olr, 9}, {bwd, owd, 10}, {invalid_buf, 0, 11}};
        add_compute_1d(plan, pso_lion_step, bs, 12, &op, sizeof(op), 12, n);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_adagrad_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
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
            is_flat_binary_op(o1, HE_ADD, n) && st.is_external(st.eff_a[idx[1]], i) && st.eff_b[idx[1]] == idx[0] &&
            is_flat_unary_op(o2, HE_SQRT, n) && st.eff_a[idx[2]] == idx[1] &&
            is_right_scalar_op(o3, HE_ADD, n) && st.eff_a[idx[3]] == idx[2] && st.is_external(st.eff_b[idx[3]], i) &&
            is_flat_binary_op(o4, HE_DIV, n) && st.eff_a[idx[4]] == grad && st.eff_b[idx[4]] == idx[3];
        if (!head_ok) return false;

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

        id<MTLBuffer> bg = nil, bacci = nil, bwi = nil, bacco = nil, bwo = nil;
        id<MTLBuffer> beps = nil, blr = nil, bwd = nil;
        NSUInteger og = 0, oacci = 0, owi = 0, oacco = 0, owo = 0, oeps = 0, olr = 0, owd = 0;
        if (!resolve(st.slots[grad].raw(), bg, og) ||
            !resolve(st.slots[st.eff_a[idx[1]]].raw(), bacci, oacci) ||
            !resolve(st.slots[w_in].raw(), bwi, owi) ||
            !resolve(st.slots[idx[1]].raw(), bacco, oacco) ||
            !resolve(st.slots[w_out].raw(), bwo, owo) ||
            !resolve(st.slots[st.eff_b[idx[3]]].raw(), beps, oeps) ||
            !resolve(st.slots[lr_slot].raw(), blr, olr)) {
            return false;
        }
        if (has_wd) {
            if (!resolve(st.slots[wd_slot].raw(), bwd, owd)) return false;
        } else {
            bwd = blr; owd = olr;
        }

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
        BufBinding bs[9] = {
            {bg, og, 0}, {bacci, oacci, 1}, {bwi, owi, 2}, {bacco, oacco, 3}, {bwo, owo, 4},
            {beps, oeps, 5}, {blr, olr, 6}, {bwd, owd, 7}, {invalid_buf, 0, 8}};
        add_compute_1d(plan, pso_adagrad_step, bs, 9, &op, sizeof(op), 9, n);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_rmsprop_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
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
        if (!is_right_scalar_op(o1, HE_MUL, n) || st.eff_a[head[1]] != head[0] ||
            !st.is_external(st.eff_b[head[1]], i) ||
            !is_right_scalar_op(o2, HE_MUL, n) || !st.is_external(st.eff_a[head[2]], i) ||
            !st.is_external(st.eff_b[head[2]], i) ||
            !is_flat_binary_op(o3, HE_ADD, n) || st.eff_a[head[3]] != head[2] ||
            st.eff_b[head[3]] != head[1]) {
            return false;
        }
        const uint64_t sq_in = st.eff_a[head[2]];
        const uint64_t sq_out = head[3];
        const uint64_t alpha_slot = st.eff_b[head[2]];
        const uint64_t oma_slot = st.eff_b[head[1]];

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
                !st.is_external(st.eff_a[c[1]], i) || st.eff_b[c[1]] != alpha_slot ||
                !is_flat_binary_op(st.slots[c[2]].spec, HE_ADD, n) ||
                st.eff_a[c[2]] != c[1] || st.eff_b[c[2]] != c[0] ||
                !is_flat_unary_op(st.slots[c[3]].spec, HE_SQUARE, n) ||
                st.eff_a[c[3]] != c[2] ||
                !is_flat_binary_op(st.slots[c[4]].spec, HE_SUB, n) ||
                st.eff_a[c[4]] != sq_out || st.eff_b[c[4]] != c[3] ||
                !is_right_scalar_op(st.slots[c[5]].spec, HE_MAX, n) ||
                st.eff_a[c[5]] != c[4] || !st.is_external(st.eff_b[c[5]], i)) {
                return false;
            }
            centered = true;
            gavg_in = st.eff_a[c[1]];
            gavg_out = c[2];
            floor_slot = st.eff_b[c[5]];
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
        if (sd_slot >= st.count) return false;
        if (!is_flat_unary_op(st.slots[r_slot].spec, HE_SQRT, n) ||
            st.eff_a[r_slot] != var_slot ||
            !is_right_scalar_op(st.slots[d_slot].spec, HE_ADD, n) ||
            st.eff_a[d_slot] != r_slot || !st.is_external(st.eff_b[d_slot], i) ||
            !is_flat_binary_op(st.slots[sd_slot].spec, HE_DIV, n) ||
            st.eff_a[sd_slot] != grad || st.eff_b[sd_slot] != d_slot) {
            return false;
        }
        const uint64_t eps_slot = st.eff_b[d_slot];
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
            st.is_external(st.eff_a[cur], i) && st.is_external(st.eff_b[cur], i) &&
            is_flat_binary_op(st.slots[m1].spec, HE_ADD, n) &&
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

        id<MTLBuffer> bg = nil, bsqi = nil, bgai = nil, bmomi = nil, bwi = nil;
        id<MTLBuffer> bsqo = nil, bgao = nil, bmomo = nil, bwo = nil;
        id<MTLBuffer> balpha = nil, boma = nil, bfloor = nil, beps = nil, bmomc = nil, blr = nil, bwd = nil;
        NSUInteger og = 0, osqi = 0, ogai = 0, omomi = 0, owi = 0;
        NSUInteger osqo = 0, ogao = 0, omomo = 0, owo = 0;
        NSUInteger oalpha = 0, ooma = 0, ofloor = 0, oeps = 0, omomc = 0, olr = 0, owd = 0;
        if (!resolve(st.slots[grad].raw(), bg, og) ||
            !resolve(st.slots[sq_in].raw(), bsqi, osqi) ||
            !resolve(st.slots[w_in].raw(), bwi, owi) ||
            !resolve(st.slots[sq_out].raw(), bsqo, osqo) ||
            !resolve(st.slots[w_out].raw(), bwo, owo) ||
            !resolve(st.slots[alpha_slot].raw(), balpha, oalpha) ||
            !resolve(st.slots[oma_slot].raw(), boma, ooma) ||
            !resolve(st.slots[eps_slot].raw(), beps, oeps) ||
            !resolve(st.slots[lr_slot].raw(), blr, olr)) {
            return false;
        }
        if (centered) {
            if (!resolve(st.slots[gavg_in].raw(), bgai, ogai) ||
                !resolve(st.slots[gavg_out].raw(), bgao, ogao) ||
                !resolve(st.slots[floor_slot].raw(), bfloor, ofloor)) {
                return false;
            }
        } else {
            bgai = bsqi; ogai = osqi;
            bgao = bsqo; ogao = osqo;
            bfloor = beps; ofloor = oeps;
        }
        if (has_mom) {
            if (!resolve(st.slots[mom_in].raw(), bmomi, omomi) ||
                !resolve(st.slots[mom_out].raw(), bmomo, omomo) ||
                !resolve(st.slots[mom_slot].raw(), bmomc, omomc)) {
                return false;
            }
        } else {
            bmomi = bg; omomi = og;
            bmomo = bwo; omomo = owo;
            bmomc = blr; omomc = olr;
        }
        if (has_wd) {
            if (!resolve(st.slots[wd_slot].raw(), bwd, owd)) return false;
        } else {
            bwd = blr; owd = olr;
        }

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
        BufBinding bs[17] = {
            {bg, og, 0}, {bsqi, osqi, 1}, {bgai, ogai, 2}, {bmomi, omomi, 3}, {bwi, owi, 4},
            {bsqo, osqo, 5}, {bgao, ogao, 6}, {bmomo, omomo, 7}, {bwo, owo, 8},
            {balpha, oalpha, 9}, {boma, ooma, 10}, {bfloor, ofloor, 11}, {beps, oeps, 12},
            {bmomc, omomc, 13}, {blr, olr, 14}, {bwd, owd, 15}, {invalid_buf, 0, 16}};
        add_compute_1d(plan, pso_rmsprop_step, bs, 17, &op, sizeof(op), 17, n);
        i = end_pos + 1;
        return true;
    }

    bool try_fuse_sgd_step(CompiledMetalPlan &plan, MetalScheduleState &st, uint64_t &i) {
        if (!st.training) return false;
        const auto &s0 = st.slots[i].spec;
        if (!is_right_scalar_op(s0, HE_MUL, s0.count)) return false;
        const uint64_t n = s0.count;

        const uint64_t k1 = st.next_op(i + 1);
        if (k1 >= st.count) return false;
        const auto &s1 = st.slots[k1].spec;

        auto emit_sgd = [&](uint64_t grad_s, uint64_t m_in_s, uint64_t w_in_s,
                            uint64_t m_out_s, uint64_t w_out_s, uint64_t beta_s,
                            uint64_t lr_s, uint64_t wd_s, bool has_mom, bool has_wd,
                            const uint64_t *elide_list, unsigned elide_n,
                            uint64_t end_pos) -> bool {
            id<MTLBuffer> bg = nil, bmi = nil, bwi = nil, bmo = nil, bwo = nil;
            id<MTLBuffer> bbeta = nil, blr = nil, bwd = nil;
            NSUInteger og = 0, omi = 0, owi = 0, omo = 0, owo = 0, obeta = 0, olr = 0, owd = 0;
            if (!resolve(st.slots[grad_s].raw(), bg, og) ||
                !resolve(st.slots[w_in_s].raw(), bwi, owi) ||
                !resolve(st.slots[w_out_s].raw(), bwo, owo) ||
                !resolve(st.slots[lr_s].raw(), blr, olr)) {
                return false;
            }
            if (has_mom) {
                if (!resolve(st.slots[m_in_s].raw(), bmi, omi) ||
                    !resolve(st.slots[m_out_s].raw(), bmo, omo) ||
                    !resolve(st.slots[beta_s].raw(), bbeta, obeta)) {
                    return false;
                }
            } else {
                bmi = bg; omi = og;
                bmo = bwo; omo = owo;
                bbeta = blr; obeta = olr;
            }
            if (has_wd) {
                if (!resolve(st.slots[wd_s].raw(), bwd, owd)) return false;
            } else {
                bwd = blr; owd = olr;
            }

            for (unsigned e = 0; e < elide_n; ++e) st.elide_if_dead(elide_list[e], end_pos);
            const bool chk_m = has_mom ? st.consume_update_check(m_out_s) : false;
            const bool chk_w = st.consume_update_check(w_out_s);
            const uint32_t flags = (has_mom ? 1u : 0u) | (chk_m ? 2u : 0u) |
                                   (chk_w ? 4u : 0u) | (has_wd ? 8u : 0u);

            SgdParams sp{n, flags, 0u};
            BufBinding bs[9] = {
                {bg, og, 0}, {bmi, omi, 1}, {bwi, owi, 2}, {bmo, omo, 3}, {bwo, owo, 4},
                {bbeta, obeta, 5}, {blr, olr, 6}, {bwd, owd, 7}, {invalid_buf, 0, 8}};
            add_compute_1d(plan, pso_sgd_step, bs, 9, &sp, sizeof(sp), 9, n);
            i = end_pos + 1;
            return true;
        };

        // Case 1: Plain SGD
        if (is_flat_binary_op(s1, HE_SUB, n) && st.eff_b[k1] == i &&
            st.is_external(st.eff_a[k1], i) && st.dead_after(i, k1)) {
            const uint64_t el[1] = {i};
            return emit_sgd(st.eff_a[i], 0, st.eff_a[k1], 0, k1, 0, st.eff_b[i], 0,
                            false, false, el, 1, k1);
        }

        const uint64_t k2 = st.next_op(k1 + 1);
        const uint64_t k3 = k2 < st.count ? st.next_op(k2 + 1) : st.count;
        if (k3 >= st.count) return false;
        const auto &s2 = st.slots[k2].spec;
        const auto &s3 = st.slots[k3].spec;

        // Case 2: Plain SGD + decoupled weight decay
        if (is_flat_binary_op(s1, HE_ADD, n) && st.eff_b[k1] == i &&
            st.is_external(st.eff_a[k1], i) &&
            is_right_scalar_op(s2, HE_MUL, n) && st.eff_a[k2] == k1 &&
            st.is_external(st.eff_b[k2], i) &&
            is_flat_binary_op(s3, HE_SUB, n) && st.eff_a[k3] == st.eff_a[i] &&
            st.eff_b[k3] == k2 &&
            st.dead_after(i, k3) && st.dead_after(k1, k3) && st.dead_after(k2, k3)) {
            const uint64_t el[3] = {i, k1, k2};
            return emit_sgd(st.eff_a[k1], 0, st.eff_a[i], 0, k3, 0, st.eff_b[k2], st.eff_b[i],
                            false, true, el, 3, k3);
        }

        // Case 3: SGD + momentum
        if (is_flat_binary_op(s1, HE_ADD, n) && st.eff_a[k1] == i &&
            st.is_external(st.eff_b[k1], i) &&
            is_right_scalar_op(s2, HE_MUL, n) && st.eff_a[k2] == k1 &&
            st.is_external(st.eff_b[k2], i) &&
            is_flat_binary_op(s3, HE_SUB, n) && st.eff_b[k3] == k2 &&
            st.is_external(st.eff_a[k3], i) &&
            st.dead_after(i, k3) && st.dead_after(k2, k3)) {
            const uint64_t el[2] = {i, k2};
            return emit_sgd(st.eff_b[k1], st.eff_a[i], st.eff_a[k3], k1, k3, st.eff_b[i],
                            st.eff_b[k2], 0, true, false, el, 2, k3);
        }

        // Case 4: SGD + momentum + decoupled weight decay
        const uint64_t k4 = st.next_op(k3 + 1);
        const uint64_t k5 = k4 < st.count ? st.next_op(k4 + 1) : st.count;
        if (k5 < st.count) {
            const auto &s4 = st.slots[k4].spec;
            const auto &s5 = st.slots[k5].spec;
            if (is_flat_binary_op(s1, HE_ADD, n) && st.eff_a[k1] == i &&
                st.is_external(st.eff_b[k1], i) &&
                is_right_scalar_op(s2, HE_MUL, n) && st.is_external(st.eff_a[k2], i) &&
                st.is_external(st.eff_b[k2], i) &&
                is_flat_binary_op(s3, HE_ADD, n) && st.eff_a[k3] == k1 && st.eff_b[k3] == k2 &&
                is_right_scalar_op(s4, HE_MUL, n) && st.eff_a[k4] == k3 &&
                st.is_external(st.eff_b[k4], i) &&
                is_flat_binary_op(s5, HE_SUB, n) && st.eff_a[k5] == st.eff_a[k2] &&
                st.eff_b[k5] == k4 &&
                st.dead_after(i, k5) && st.dead_after(k2, k5) &&
                st.dead_after(k3, k5) && st.dead_after(k4, k5)) {
                const uint64_t el[4] = {i, k2, k3, k4};
                return emit_sgd(st.eff_b[k1], st.eff_a[i], st.eff_a[k2], k1, k5, st.eff_b[i],
                                st.eff_b[k4], st.eff_b[k2], true, true, el, 4, k5);
            }
        }
        return false;
    }

    // --- Schedule compilation, plan replay, and execution ---

    void record_forward_mask(uint64_t count, uint8_t phase, const std::vector<uint8_t> &mask) {
        for (auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                fm.elided = mask;
                return;
            }
        }
        forward_masks.push_back(ForwardMask{count, phase, mask});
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

    int compile_schedule(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                         const Update *updates, size_t changes, uint64_t objective,
                         uint8_t fwd_phase, CompiledMetalPlan &plan) {
        bool has_typed = false;
        HE_TRY(ensure_scratch_for(slots, count, has_typed));

        const bool allow_full_fusion = !pool_active && !has_typed;
        const bool allow_flash_fusion = !pool_active;
        const bool eff_elide = allow_flash_fusion && elide_dead;

        MetalScheduleState st(slots, count, training, eff_elide, updates, changes, objective,
                              allow_full_fusion);
        plan.training = training;
        plan.steps.clear();
        plan.elided_slots.clear();

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF || st.elide_transpose[i] || st.elide_op[i]) {
                ++i;
                continue;
            }
            if (allow_full_fusion && eff_elide) {
                if (try_fuse_flash_attn_fwd(plan, st, i) ||
                    try_fuse_flash_attn_bwd(plan, st, i) ||
                    try_fuse_implicit_gemm_conv2d(plan, st, i) ||
                    try_fuse_layernorm_fwd(plan, st, i) ||
                    try_fuse_layernorm_bwd(plan, st, i) ||
                    try_fuse_rmsnorm_fwd(plan, st, i) ||
                    try_fuse_rmsnorm_bwd(plan, st, i) ||
                    try_fuse_scale_mask_softmax(plan, st, i) ||
                    try_fuse_softmax(plan, st, i) ||
                    try_fuse_softmax_bwd(plan, st, i) ||
                    try_fuse_adam_powers(plan, st, i) ||
                    try_fuse_adam_step(plan, st, i) ||
                    try_fuse_amsgrad_step(plan, st, i) ||
                    try_fuse_rmsprop_step(plan, st, i) ||
                    try_fuse_adagrad_step(plan, st, i) ||
                    try_fuse_lion_step(plan, st, i) ||
                    try_fuse_sgd_step(plan, st, i)) {
                    continue;
                }
            } else if (allow_flash_fusion && eff_elide) {
                if (try_fuse_flash_attn_fwd(plan, st, i)) continue;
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
                    CountParams fp{slots[src].spec.count, 0};
                    add_compute_1d(plan, pso_finite, bs, 2, &fp, sizeof(fp), 2, fp.count);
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

    int run_plan(const CompiledMetalPlan &plan) {
        @autoreleasepool {
            HE_TRY(sync());
            if (plan.training) {
                *static_cast<int32_t *>(invalid_buf.contents) = 0;
            }
            for (const auto &step : plan.steps) {
                if (step.kind == StepKind::Compute) {
                    HE_TRY(ensure_enc());
                    [active_enc setComputePipelineState:step.pso];
                    for (uint32_t k = 0; k < step.num_bufs; ++k) {
                        [active_enc setBuffer:step.bufs[k].buf
                                       offset:step.bufs[k].offset
                                      atIndex:step.bufs[k].index];
                    }
                    if (step.has_param && !step.param_bytes.empty()) {
                        [active_enc setBytes:step.param_bytes.data()
                                      length:step.param_bytes.size()
                                     atIndex:step.param_index];
                    }
                    if (step.param2_len > 0) {
                        [active_enc setBytes:step.param2_bytes
                                      length:step.param2_len
                                     atIndex:step.param2_index];
                    }
                    [active_enc dispatchThreadgroups:step.grid_size
                               threadsPerThreadgroup:step.tg_size];
                } else if (step.kind == StepKind::MpsMatmul) {
                    end_enc();
                    HE_TRY(ensure_cmd());
                    step.mm.batchStart = 0;
                    step.mm.batchSize = step.mps_batches;
                    [step.mm encodeToCommandBuffer:active_cmd
                                        leftMatrix:step.mA
                                       rightMatrix:step.mB
                                      resultMatrix:step.mC];
                } else {
                    commit_cmd();
                    HE_TRY(sync());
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
            return HE_OK;
        }
    }

    template <class Fn>
    int replay(ReplayKey key, Fn &&fn) {
        for (const auto &plan : plan_cache) {
            if (plan.key == key) {
                if (!plan.training && !plan.elided_slots.empty()) {
                    record_forward_mask(plan.key.index, plan.key.phase, plan.elided_slots);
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
                if (plan_cache.size() >= 32u) plan_cache.erase(plan_cache.begin());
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
                if (plan_cache.size() >= 32u) plan_cache.erase(plan_cache.begin());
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
        bool has_typed = false;
        return ensure_scratch_for(slots, count, has_typed);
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
        return reduce_buffers_in_place(ptrs.data(), world_size, count, HE_DTYPE_F32, HE_REDUCE_OP_MEAN);
    }

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return metal_comm_registry().create_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        std::shared_ptr<MetalCommGroup> grp;
        HE_TRY(metal_comm_registry().join(world_size, rank, unique_id, id_len, grp));
        auto *c = new (std::nothrow) MetalComm{std::move(grp), world_size, rank};
        if (!c) {
            metal_comm_registry().leave(grp, rank);
            return HE_ALLOC;
        }
        *comm_out = c;
        return HE_OK;
    }

    static int comm_destroy(void *comm) {
        auto *c = static_cast<MetalComm *>(comm);
        if (c) {
            if (c->group) metal_comm_registry().leave(c->group, c->rank);
            delete c;
        }
        return HE_OK;
    }

    static int collective_allreduce(void *comm, Metal **runtimes, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->sync());
        if (comm != nullptr) {
            auto *mc = static_cast<MetalComm *>(comm);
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
                        HE_TRY(reduce_buffers_in_place(per_rank.data(), ws, counts[s],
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
            HE_TRY(reduce_buffers_in_place(per_rank.data(), world_size, counts[s],
                                           dtypes[s], reduce_op));
        }
        return HE_OK;
    }

    static int collective_broadcast(void *comm, Metal **runtimes, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->sync());
        if (comm != nullptr) {
            auto *mc = static_cast<MetalComm *>(comm);
            if (root < 0 || root >= mc->world_size) return HE_INVALID;
            return mc->group->rendezvous(
                mc->rank, {buffers[0]}, nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(mc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t r = 0; r < ws; ++r) per_rank[r] = all_sends[r][0];
                    return do_broadcast_bufs(per_rank.data(), ws, count, dtype, root);
                });
        }
        return do_broadcast_bufs(buffers, world_size, count, dtype, root);
    }

    static int collective_allgather(void *comm, Metal **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->sync());
        if (comm != nullptr) {
            auto *mc = static_cast<MetalComm *>(comm);
            if (recv_count != send_count * static_cast<uint64_t>(mc->world_size)) {
                return HE_INVALID;
            }
            return mc->group->rendezvous(
                mc->rank, {send_bufs[0]}, recv_bufs[0],
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &all_recvs) -> int {
                    const size_t ws = static_cast<size_t>(mc->world_size);
                    std::vector<void *> sb(ws);
                    for (size_t r = 0; r < ws; ++r) sb[r] = all_sends[r][0];
                    return do_allgather_bufs(sb.data(), all_recvs.data(), ws, send_count, dtype);
                });
        }
        return do_allgather_bufs(send_bufs, recv_bufs, world_size, send_count, dtype);
    }

    static int collective_reduce_scatter(void *comm, Metal **runtimes, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->sync());
        if (comm != nullptr) {
            auto *mc = static_cast<MetalComm *>(comm);
            if (send_count != recv_count * static_cast<uint64_t>(mc->world_size)) {
                return HE_INVALID;
            }
            return mc->group->rendezvous(
                mc->rank, {send_bufs[0]}, recv_bufs[0],
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &all_recvs) -> int {
                    const size_t ws = static_cast<size_t>(mc->world_size);
                    std::vector<void *> sb(ws);
                    for (size_t r = 0; r < ws; ++r) sb[r] = all_sends[r][0];
                    return do_reduce_scatter_bufs(sb.data(), all_recvs.data(), ws, recv_count,
                                                  dtype, reduce_op);
                });
        }
        return do_reduce_scatter_bufs(send_bufs, recv_bufs, world_size, recv_count,
                                      dtype, reduce_op);
    }

    static int collective_alltoall(void *comm, Metal **runtimes, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        for (size_t r = 0; r < world_size; ++r) HE_TRY(runtimes[r]->sync());
        if (comm != nullptr) {
            auto *mc = static_cast<MetalComm *>(comm);
            if ((total_count % static_cast<uint64_t>(mc->world_size)) != 0) return HE_INVALID;
            return mc->group->rendezvous(
                mc->rank, {send_bufs[0]}, recv_bufs[0],
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &all_recvs) -> int {
                    const size_t ws = static_cast<size_t>(mc->world_size);
                    std::vector<void *> sb(ws);
                    for (size_t r = 0; r < ws; ++r) sb[r] = all_sends[r][0];
                    return do_alltoall_bufs(sb.data(), all_recvs.data(), ws, total_count, dtype);
                });
        }
        return do_alltoall_bufs(send_bufs, recv_bufs, world_size, total_count, dtype);
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *mc = static_cast<MetalComm *>(comm);
        if (!mc || !mc->group || peer_rank < 0 || peer_rank >= mc->world_size) return HE_INVALID;
        HE_TRY(sync());
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload(static_cast<size_t>(bytes));
        if (bytes > 0) std::memcpy(payload.data(), buf, static_cast<size_t>(bytes));
        const size_t idx = static_cast<size_t>(mc->rank) * static_cast<size_t>(mc->world_size) +
                           static_cast<size_t>(peer_rank);
        {
            std::lock_guard<std::mutex> lock(mc->group->p2p_mu);
            mc->group->mailboxes[idx].push_back(std::move(payload));
        }
        mc->group->p2p_cv.notify_all();
        return HE_OK;
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *mc = static_cast<MetalComm *>(comm);
        if (!mc || !mc->group || peer_rank < 0 || peer_rank >= mc->world_size) return HE_INVALID;
        HE_TRY(sync());
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        const size_t idx = static_cast<size_t>(peer_rank) * static_cast<size_t>(mc->world_size) +
                           static_cast<size_t>(mc->rank);
        std::vector<uint8_t> payload;
        {
            std::unique_lock<std::mutex> lock(mc->group->p2p_mu);
            mc->group->p2p_cv.wait(lock, [&] { return !mc->group->mailboxes[idx].empty(); });
            payload = std::move(mc->group->mailboxes[idx].front());
            mc->group->mailboxes[idx].pop_front();
        }
        if (payload.size() != static_cast<size_t>(bytes)) return HE_INVALID;
        if (bytes > 0) std::memcpy(buf, payload.data(), static_cast<size_t>(bytes));
        return HE_OK;
    }
};

} // namespace
} // namespace heme

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Metal>::api();
}
