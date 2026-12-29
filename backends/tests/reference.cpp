// A test-only implementation of the native ABI v4 contract. It shares the validated
// schedule, buffer pool, and elementwise functions with CUDA. Exposes 4 virtual devices
// (0..3) and implements native typed storage, all ABI v4 compute ops (Cast, QMatmul,
// Conv3d, GroupedGemm, PagedAttn, Custom), and both local and multi-rank simulated collectives.
#include "../common/engine.hpp"
#include "../common/host_comm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using RefCommRegistry = heme::HostCommRegistry<0x48454D4552454634ULL>; // "HEMEREF4"

struct CustomOpEntry {
    std::string name;
    HemeCustomOpFn fn = nullptr;
    void *user_data = nullptr;
};

// --- Quantized block dequant helpers ---

void dequant_block_to_f32(uint32_t dtype, const uint8_t *src, uint64_t count, float *dst) {
    const uint64_t blocks = count >> 5;
    if (dtype == HE_DTYPE_Q4_0) {
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t *blk = src + b * 18ULL;
            const float d = heme::f16_to_f32(heme::load_u16_le(blk));
            for (uint64_t j = 0; j < 16; ++j) {
                const uint8_t p = blk[2 + j];
                dst[b * 32 + j] = static_cast<float>(static_cast<int>(p & 0x0Fu) - 8) * d;
                dst[b * 32 + j + 16] = static_cast<float>(static_cast<int>(p >> 4) - 8) * d;
            }
        }
    } else if (dtype == HE_DTYPE_Q4_NF4) {
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t *blk = src + b * 18ULL;
            const float d = heme::f16_to_f32(heme::load_u16_le(blk));
            for (uint64_t j = 0; j < 16; ++j) {
                const uint8_t p = blk[2 + j];
                dst[b * 32 + j * 2] = heme::nf4_dequant_nibble(p & 0x0Fu) * d;
                dst[b * 32 + j * 2 + 1] = heme::nf4_dequant_nibble(p >> 4) * d;
            }
        }
    } else if (dtype == HE_DTYPE_Q8_0) {
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t *blk = src + b * 34ULL;
            const float d = heme::f16_to_f32(heme::load_u16_le(blk));
            for (uint64_t j = 0; j < 32; ++j) {
                dst[b * 32 + j] = static_cast<float>(static_cast<int8_t>(blk[2 + j])) * d;
            }
        }
    }
}

struct Reference {
    static constexpr int32_t virtual_devices = 4;

    int32_t device = 0;
    bool finite = true;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    const float *staged_objective = nullptr;
    std::vector<CustomOpEntry> custom_ops;

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        *out = virtual_devices;
        return HE_OK;
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        if (ordinal < 0 || ordinal >= virtual_devices) return HE_DEVICE;
        std::memset(out, 0, sizeof(*out));
        out->ordinal = ordinal;
        out->kind = HE_KIND_REFERENCE;
        out->memory_bytes = 4ULL * 1024 * 1024 * 1024;
        out->compute_major = 8;
        out->compute_minor = 0;
        std::snprintf(out->name, HEME_DEVICE_NAME_LEN, "Heme Reference Device %d", ordinal);
        return HE_OK;
    }

    int init(int32_t ordinal) {
        if (ordinal < 0 || ordinal >= virtual_devices) return HE_DEVICE;
        device = ordinal;
        return HE_OK;
    }

    int set_options(const HemeSessionOptions *opt) {
        math_mode = opt->math_mode;
        return HE_OK;
    }

    void set_pool_active(bool) {}
    void invalidate_caches() {}

    int activate() { return HE_OK; }
    int sync() { return HE_OK; }

    int allocate(float **p, size_t n) {
        *p = new (std::nothrow) float[n];
        return *p ? HE_OK : HE_ALLOC;
    }
    void release(float *p) { delete[] p; }

    int allocate_bytes(void **p, size_t bytes) {
        const size_t words = (bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t);
        auto *buf = new (std::nothrow) uint64_t[words > 0 ? words : 1];
        if (!buf) return HE_ALLOC;
        std::memset(buf, 0, (words > 0 ? words : 1) * sizeof(uint64_t));
        *p = static_cast<void *>(buf);
        return HE_OK;
    }
    void release_bytes(void *p) { delete[] static_cast<uint64_t *>(p); }

    int write(float *dst, const float *src, size_t n) {
        if (n > 0) std::memcpy(dst, src, n * sizeof(float));
        return HE_OK;
    }
    int read(const float *src, float *dst, size_t n) { return write(dst, src, n); }

    int write_bytes(void *dst, const uint8_t *src, size_t bytes) {
        if (bytes > 0) std::memcpy(dst, src, bytes);
        return HE_OK;
    }
    int read_bytes(const void *src, uint8_t *dst, size_t bytes) {
        if (bytes > 0) std::memcpy(dst, src, bytes);
        return HE_OK;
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
        custom_ops.push_back(CustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    template <class Fn>
    int replay(heme::ReplayKey, Fn &&fn) { return fn(); }

    int execute_slots(const heme::Slot *slots, uint64_t count) {
        for (uint64_t i = 0; i < count; ++i) {
            if (slots[i].spec.op == HE_LEAF) continue;
            HE_TRY(compute_slot(slots, i));
        }
        return HE_OK;
    }

    int execute_forward(const heme::Slot *slots, uint64_t count, uint8_t) {
        return execute_slots(slots, count);
    }

    int execute_forward_full(const heme::Slot *slots, uint64_t count) {
        return execute_slots(slots, count);
    }

    int begin_profile(const heme::Slot *, uint64_t) { return HE_OK; }

    int profile_step(const heme::Slot *slots, uint64_t idx, const HemeSpec &,
                     const float *, const float *, const float *, float *,
                     uint64_t *elapsed_ns) {
        const auto t0 = std::chrono::steady_clock::now();
        HE_TRY(compute_slot(slots, idx));
        const auto t1 = std::chrono::steady_clock::now();
        *elapsed_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        return HE_OK;
    }

    static int allreduce_mean(Reference **, float **, size_t, uint64_t) {
        return HE_UNSUPPORTED;
    }

    // --- ABI v4 Communicator & Collectives ---

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return RefCommRegistry::instance().create_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        std::shared_ptr<heme::HostCommGroup> grp;
        HE_TRY(RefCommRegistry::instance().join(world_size, rank, unique_id, id_len, grp));
        auto *c = new (std::nothrow) heme::HostComm{std::move(grp), world_size, rank};
        if (!c) return HE_ALLOC;
        *comm_out = c;
        return HE_OK;
    }

    static int comm_destroy(void *comm) {
        auto *c = static_cast<heme::HostComm *>(comm);
        if (c) {
            if (c->group) RefCommRegistry::instance().leave(c->group, c->rank);
            delete c;
        }
        return HE_OK;
    }

    static int collective_allreduce(void *comm, Reference **, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        if (comm != nullptr) {
            auto *rc = static_cast<heme::HostComm *>(comm);
            std::vector<void *> my_slots(buffers, buffers + slot_count);
            return rc->group->rendezvous(
                rc->rank, std::move(my_slots), nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t s = 0; s < slot_count; ++s) {
                        for (size_t r = 0; r < ws; ++r) {
                            if (all_sends[r].size() != slot_count) return HE_INVALID;
                            per_rank[r] = all_sends[r][s];
                        }
                        HE_TRY(heme::host_reduce_in_place(per_rank.data(), ws, counts[s],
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
            HE_TRY(heme::host_reduce_in_place(per_rank.data(), world_size, counts[s],
                                              dtypes[s], reduce_op));
        }
        return HE_OK;
    }

    static int collective_broadcast(void *comm, Reference **, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        if (comm != nullptr) {
            auto *rc = static_cast<heme::HostComm *>(comm);
            if (root < 0 || root >= rc->world_size) return HE_INVALID;
            return rc->group->rendezvous(
                rc->rank, {buffers[0]}, nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t r = 0; r < ws; ++r) per_rank[r] = all_sends[r][0];
                    return heme::host_broadcast_bufs(per_rank.data(), ws, count, dtype, root);
                });
        }
        return heme::host_broadcast_bufs(buffers, world_size, count, dtype, root);
    }

    template <class CheckFn, class OpFn>
    static int run_two_slot_coll(void *comm, void *const *send_bufs, void **recv_bufs,
                                 size_t world_size, CheckFn &&check_comm, OpFn &&op_fn) {
        if (comm != nullptr) {
            auto *rc = static_cast<heme::HostComm *>(comm);
            if (!check_comm(rc->world_size)) return HE_INVALID;
            return rc->group->rendezvous(
                rc->rank, {send_bufs[0]}, recv_bufs[0],
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &all_recvs) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> sb(ws);
                    for (size_t r = 0; r < ws; ++r) sb[r] = all_sends[r][0];
                    return op_fn(sb.data(), all_recvs.data(), ws);
                });
        }
        return op_fn(send_bufs, recv_bufs, world_size);
    }

    static int collective_allgather(void *comm, Reference **, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        return run_two_slot_coll(
            comm, send_bufs, recv_bufs, world_size,
            [&](int32_t ws) { return recv_count == send_count * static_cast<uint64_t>(ws); },
            [&](void *const *sb, void *const *rb, size_t ws) {
                return heme::host_allgather_bufs(sb, rb, ws, send_count, dtype);
            });
    }

    static int collective_reduce_scatter(void *comm, Reference **, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        return run_two_slot_coll(
            comm, send_bufs, recv_bufs, world_size,
            [&](int32_t ws) { return send_count == recv_count * static_cast<uint64_t>(ws); },
            [&](void *const *sb, void *const *rb, size_t ws) {
                return heme::host_reduce_scatter_bufs(sb, rb, ws, recv_count, dtype, reduce_op);
            });
    }

    static int collective_alltoall(void *comm, Reference **, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        return run_two_slot_coll(
            comm, send_bufs, recv_bufs, world_size,
            [&](int32_t ws) { return (total_count % static_cast<uint64_t>(ws)) == 0; },
            [&](void *const *sb, void *const *rb, size_t ws) {
                return heme::host_alltoall_bufs(sb, rb, ws, total_count, dtype);
            });
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *rc = static_cast<heme::HostComm *>(comm);
        if (!rc || !rc->group || peer_rank < 0 || peer_rank >= rc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!heme::dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload(static_cast<size_t>(bytes));
        if (bytes > 0) std::memcpy(payload.data(), buf, static_cast<size_t>(bytes));
        rc->group->p2p_push(rc->rank, peer_rank, std::move(payload));
        return HE_OK;
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *rc = static_cast<heme::HostComm *>(comm);
        if (!rc || !rc->group || peer_rank < 0 || peer_rank >= rc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!heme::dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload;
        HE_TRY(rc->group->p2p_pop(peer_rank, rc->rank, static_cast<size_t>(bytes), payload));
        if (bytes > 0) std::memcpy(buf, payload.data(), static_cast<size_t>(bytes));
        return HE_OK;
    }

    bool slot_elided(uint64_t, uint8_t, uint64_t) const { return false; }

    int execute_train(const heme::Slot *slots, uint64_t size,
                      const heme::Update *updates, size_t changes, uint64_t objective) {
        HE_TRY(execute_slots(slots, size));
        HE_TRY(begin_validation());
        for (size_t i = 0; i < changes; ++i) {
            const auto &s = slots[updates[i].source];
            HE_TRY(check_slot(s));
        }
        return stage_validation(slots[objective].data);
    }

    int begin_validation() { finite = true; return HE_OK; }
    int check_slot(const heme::Slot &s) {
        if (s.dtype == HE_DTYPE_F32) {
            for (uint64_t i = 0; i < s.spec.count; ++i) finite &= std::isfinite(s.data[i]);
        } else if (heme::is_float_dtype(s.dtype)) {
            for (uint64_t i = 0; i < s.spec.count; ++i) {
                finite &= std::isfinite(heme::load_scalar_as_f32(s.raw(), s.dtype, i));
            }
        }
        return HE_OK;
    }
    int stage_validation(const float *objective) {
        staged_objective = objective;
        return HE_OK;
    }
    int finish_validation(float *loss) {
        *loss = *staged_objective;
        return finite ? HE_OK : HE_NONFINITE;
    }

    float quantize_gemm_operand(float v) const {
        if (math_mode == HE_MATH_TF32) return heme::f32_round_tf32(v);
        if (math_mode == HE_MATH_FP16) return heme::f16_to_f32(heme::f32_to_f16_rne(v));
        if (math_mode == HE_MATH_BF16) return heme::bf16_to_f32(heme::f32_to_bf16_rne(v));
        if (math_mode == HE_MATH_FP8_E4M3) return heme::f8_e4m3_to_f32(heme::f32_to_f8_e4m3_rne(v));
        if (math_mode == HE_MATH_FP8_E5M2) return heme::f8_e5m2_to_f32(heme::f32_to_f8_e5m2_rne(v));
        return v;
    }

    // --- ABI v4 Compute Ops ---

    int compute_cast(const heme::Slot &src, const heme::Slot &dst) {
        const uint64_t n = dst.spec.count;
        if (heme::is_quant_dtype(src.dtype)) {
            std::vector<float> tmp(static_cast<size_t>(n));
            dequant_block_to_f32(src.dtype, static_cast<const uint8_t *>(src.raw()), n, tmp.data());
            for (uint64_t i = 0; i < n; ++i) {
                heme::store_f32_as_scalar(dst.raw(), dst.dtype, i, tmp[static_cast<size_t>(i)]);
            }
            return HE_OK;
        }
        for (uint64_t i = 0; i < n; ++i) {
            if (src.dtype == HE_DTYPE_I64 && dst.dtype == HE_DTYPE_I64) {
                static_cast<int64_t *>(dst.raw())[i] = static_cast<const int64_t *>(src.raw())[i];
            } else if (src.dtype == HE_DTYPE_I32 && dst.dtype == HE_DTYPE_I64) {
                static_cast<int64_t *>(dst.raw())[i] =
                    static_cast<int64_t>(static_cast<const int32_t *>(src.raw())[i]);
            } else if (src.dtype == HE_DTYPE_I64 && dst.dtype == HE_DTYPE_I32) {
                static_cast<int32_t *>(dst.raw())[i] =
                    static_cast<int32_t>(static_cast<const int64_t *>(src.raw())[i]);
            } else {
                const float v = heme::load_scalar_as_f32(src.raw(), src.dtype, i);
                heme::store_f32_as_scalar(dst.raw(), dst.dtype, i, v);
            }
        }
        return HE_OK;
    }

    int compute_qmatmul(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sa = slots[s.a];
        const auto &sb = slots[s.b];
        const uint64_t M = s.rows, N = s.cols, K = s.inner;

        if (s.flags == HE_QUANT_W8A8) {
            const auto &sc = slots[s.c];
            const auto *pa = static_cast<const int8_t *>(sa.raw());
            const auto *pb = static_cast<const int8_t *>(sb.raw());
            const auto *scales = static_cast<const float *>(sc.raw());
            const bool per_channel = (sc.spec.count == M + N);
            for (uint64_t m = 0; m < M; ++m) {
                const float sa_m = per_channel ? scales[m] : scales[0];
                for (uint64_t n = 0; n < N; ++n) {
                    const float sb_n = per_channel ? scales[M + n] : scales[1];
                    int64_t acc = 0;
                    for (uint64_t k = 0; k < K; ++k) {
                        acc += static_cast<int64_t>(pa[m * K + k]) *
                               static_cast<int64_t>(pb[n * K + k]);
                    }
                    const float out_v = static_cast<float>(acc) * sa_m * sb_n;
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, m * N + n, out_v);
                }
            }
            return HE_OK;
        }

        std::vector<float> act(static_cast<size_t>(M * K));
        for (uint64_t i = 0; i < M * K; ++i) {
            act[static_cast<size_t>(i)] = heme::load_scalar_as_f32(sa.raw(), sa.dtype, i);
        }
        std::vector<float> w(static_cast<size_t>(N * K));
        if (s.flags == HE_QUANT_Q4_0 || s.flags == HE_QUANT_Q8_0 || s.flags == HE_QUANT_W4A16_NF4) {
            dequant_block_to_f32(sb.dtype, static_cast<const uint8_t *>(sb.raw()), N * K, w.data());
        } else {
            // HE_QUANT_W4A16_INT4
            const auto &sc = slots[s.c];
            const auto *pb = static_cast<const uint8_t *>(sb.raw());
            const auto *scales = static_cast<const float *>(sc.raw());
            const uint64_t gs = s.left[0] ? s.left[0] : K;
            const uint64_t ng = K / gs;
            for (uint64_t n = 0; n < N; ++n) {
                for (uint64_t k = 0; k < K; ++k) {
                    const uint8_t byte = pb[n * (K >> 1) + (k >> 1)];
                    const int nib = ((k & 1ULL) == 0 ? (byte & 0x0Fu) : (byte >> 4)) - 8;
                    const float sc_v = scales[n * ng + k / gs];
                    w[static_cast<size_t>(n * K + k)] = static_cast<float>(nib) * sc_v;
                }
            }
        }
        for (uint64_t m = 0; m < M; ++m) {
            for (uint64_t n = 0; n < N; ++n) {
                double sum = 0.0;
                for (uint64_t k = 0; k < K; ++k) {
                    sum += static_cast<double>(act[static_cast<size_t>(m * K + k)]) *
                           static_cast<double>(w[static_cast<size_t>(n * K + k)]);
                }
                heme::store_f32_as_scalar(dst.raw(), dst.dtype, m * N + n, static_cast<float>(sum));
            }
        }
        return HE_OK;
    }

    int compute_conv3d(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sx = slots[s.a];
        const auto &sw = slots[s.b];
        const bool has_bias = (s.flags & 1ULL) != 0;
        const uint64_t N = s.dims[0], D = s.dims[1], H = s.dims[2], W = s.dims[3], C_in = s.dims[4];
        const uint64_t out_D = s.dims[5], out_H = s.dims[6], out_W = s.dims[7], C_out = s.dims[8];
        const uint64_t kD = s.left[0], kH = s.left[1], kW = s.left[2];
        const uint64_t sd = s.left[3], sh = s.left[4], sw_s = s.left[5];
        const uint64_t pd = s.left[6], ph = s.left[7], pw = s.left[8];
        const uint64_t dd = s.left[9] ? s.left[9] : 1;
        const uint64_t dh = s.left[10] ? s.left[10] : 1;
        const uint64_t dw = s.left[11] ? s.left[11] : 1;
        const uint64_t groups = s.left[12] ? s.left[12] : 1;
        const uint64_t c_in_g = C_in / groups;
        const uint64_t c_out_g = C_out / groups;

        for (uint64_t n = 0; n < N; ++n) {
            for (uint64_t od = 0; od < out_D; ++od) {
                for (uint64_t oh = 0; oh < out_H; ++oh) {
                    for (uint64_t ow = 0; ow < out_W; ++ow) {
                        const uint64_t out_base = (((n * out_D + od) * out_H + oh) * out_W + ow) * C_out;
                        for (uint64_t oc = 0; oc < C_out; ++oc) {
                            const uint64_t g = oc / c_out_g;
                            const uint64_t ic_base = g * c_in_g;
                            double sum = has_bias
                                ? static_cast<double>(heme::load_scalar_as_f32(
                                      slots[s.c].raw(), slots[s.c].dtype, oc))
                                : 0.0;
                            for (uint64_t kd = 0; kd < kD; ++kd) {
                                const uint64_t id_p = od * sd + kd * dd;
                                if (id_p < pd || id_p - pd >= D) continue;
                                const uint64_t id = id_p - pd;
                                for (uint64_t kh = 0; kh < kH; ++kh) {
                                    const uint64_t ih_p = oh * sh + kh * dh;
                                    if (ih_p < ph || ih_p - ph >= H) continue;
                                    const uint64_t ih = ih_p - ph;
                                    for (uint64_t kw = 0; kw < kW; ++kw) {
                                        const uint64_t iw_p = ow * sw_s + kw * dw;
                                        if (iw_p < pw || iw_p - pw >= W) continue;
                                        const uint64_t iw = iw_p - pw;
                                        const uint64_t x_base =
                                            (((n * D + id) * H + ih) * W + iw) * C_in + ic_base;
                                        const uint64_t w_k_base =
                                            ((kd * kH + kh) * kW + kw) * c_in_g;
                                        for (uint64_t ic = 0; ic < c_in_g; ++ic) {
                                            const float xv = heme::load_scalar_as_f32(
                                                sx.raw(), sx.dtype, x_base + ic);
                                            const float wv = heme::load_scalar_as_f32(
                                                sw.raw(), sw.dtype, (w_k_base + ic) * C_out + oc);
                                            sum += static_cast<double>(xv) * static_cast<double>(wv);
                                        }
                                    }
                                }
                            }
                            heme::store_f32_as_scalar(dst.raw(), dst.dtype, out_base + oc,
                                                      static_cast<float>(sum));
                        }
                    }
                }
            }
        }
        return HE_OK;
    }

    int compute_grouped_gemm(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sx = slots[s.a];
        const auto &sw = slots[s.b];
        const auto &soff = slots[s.c];
        const uint64_t E = s.dims[0], total_tokens = s.rows, N = s.cols, K = s.inner;
        const bool trans_b = (s.flags & 1ULL) != 0;

        for (uint64_t i = 0; i < s.count; ++i) {
            heme::store_f32_as_scalar(dst.raw(), dst.dtype, i, 0.0f);
        }
        for (uint64_t e = 0; e < E; ++e) {
            const int64_t start_i = heme::load_index_i64(soff.raw(), soff.dtype, e);
            const int64_t end_i = heme::load_index_i64(soff.raw(), soff.dtype, e + 1);
            if (start_i < 0 || end_i < start_i || static_cast<uint64_t>(end_i) > total_tokens) {
                return HE_INVALID;
            }
            const uint64_t w_base = e * K * N;
            for (uint64_t t = static_cast<uint64_t>(start_i);
                 t < static_cast<uint64_t>(end_i); ++t) {
                for (uint64_t n = 0; n < N; ++n) {
                    double sum = 0.0;
                    for (uint64_t k = 0; k < K; ++k) {
                        const float xv = heme::load_scalar_as_f32(sx.raw(), sx.dtype, t * K + k);
                        const uint64_t wi = trans_b ? (w_base + n * K + k) : (w_base + k * N + n);
                        const float wv = heme::load_scalar_as_f32(sw.raw(), sw.dtype, wi);
                        sum += static_cast<double>(xv) * static_cast<double>(wv);
                    }
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, t * N + n,
                                              static_cast<float>(sum));
                }
            }
        }
        return HE_OK;
    }

    int compute_paged_attn(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        const auto &sq = slots[s.a];
        const auto &skv = slots[s.b];
        const auto &smeta = slots[s.c];
        const uint64_t num_seqs = s.dims[0], Hq = s.dims[1], Hkv = s.dims[2], Dh = s.dims[3];
        const uint64_t num_blocks = s.dims[4], blk_sz = s.dims[5], max_blks = s.dims[6];
        const uint64_t window = s.dims[7];
        const float scale = s.flags ? heme::bits_to_float(static_cast<uint32_t>(s.flags))
                                    : (1.0f / std::sqrt(static_cast<float>(Dh)));
        const uint64_t group = Hq / Hkv;
        const uint64_t kv_plane_stride = Hkv * blk_sz * Dh;
        const uint64_t kv_block_stride = 2ULL * kv_plane_stride;

        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            const int64_t ctx_i = heme::load_index_i64(smeta.raw(), smeta.dtype, seq);
            if (ctx_i < 0 || static_cast<uint64_t>(ctx_i) > max_blks * blk_sz) return HE_INVALID;
            const uint64_t ctx_len = static_cast<uint64_t>(ctx_i);
            const uint64_t start_tok = (window > 0 && ctx_len > window) ? (ctx_len - window) : 0;

            for (uint64_t h = 0; h < Hq; ++h) {
                const uint64_t h_kv = h / group;
                const uint64_t q_base = (seq * Hq + h) * Dh;
                if (ctx_len == 0) {
                    for (uint64_t d = 0; d < Dh; ++d) {
                        heme::store_f32_as_scalar(dst.raw(), dst.dtype, q_base + d, 0.0f);
                    }
                    continue;
                }
                const uint64_t span = ctx_len - start_tok;
                std::vector<double> scores(static_cast<size_t>(span));
                double mx = -std::numeric_limits<double>::infinity();
                for (uint64_t ti = 0; ti < span; ++ti) {
                    const uint64_t tok = start_tok + ti;
                    const uint64_t lblk = tok / blk_sz;
                    const uint64_t boff = tok % blk_sz;
                    const int64_t pblk_i = heme::load_index_i64(
                        smeta.raw(), smeta.dtype, num_seqs + seq * max_blks + lblk);
                    if (pblk_i < 0 || static_cast<uint64_t>(pblk_i) >= num_blocks) return HE_INVALID;
                    const uint64_t k_base = static_cast<uint64_t>(pblk_i) * kv_block_stride +
                                            (h_kv * blk_sz + boff) * Dh;
                    double dot = 0.0;
                    for (uint64_t d = 0; d < Dh; ++d) {
                        const float qv = heme::load_scalar_as_f32(sq.raw(), sq.dtype, q_base + d);
                        const float kv = heme::load_scalar_as_f32(skv.raw(), skv.dtype, k_base + d);
                        dot += static_cast<double>(qv) * static_cast<double>(kv);
                    }
                    scores[static_cast<size_t>(ti)] = dot * static_cast<double>(scale);
                    if (scores[static_cast<size_t>(ti)] > mx) mx = scores[static_cast<size_t>(ti)];
                }
                double sum_exp = 0.0;
                for (uint64_t ti = 0; ti < span; ++ti) {
                    scores[static_cast<size_t>(ti)] = std::exp(scores[static_cast<size_t>(ti)] - mx);
                    sum_exp += scores[static_cast<size_t>(ti)];
                }
                std::vector<double> acc(static_cast<size_t>(Dh), 0.0);
                for (uint64_t ti = 0; ti < span; ++ti) {
                    const double p = scores[static_cast<size_t>(ti)] / sum_exp;
                    const uint64_t tok = start_tok + ti;
                    const uint64_t lblk = tok / blk_sz;
                    const uint64_t boff = tok % blk_sz;
                    const uint64_t pblk = static_cast<uint64_t>(heme::load_index_i64(
                        smeta.raw(), smeta.dtype, num_seqs + seq * max_blks + lblk));
                    const uint64_t v_base = pblk * kv_block_stride + kv_plane_stride +
                                            (h_kv * blk_sz + boff) * Dh;
                    for (uint64_t d = 0; d < Dh; ++d) {
                        const float vv = heme::load_scalar_as_f32(skv.raw(), skv.dtype, v_base + d);
                        acc[static_cast<size_t>(d)] += p * static_cast<double>(vv);
                    }
                }
                for (uint64_t d = 0; d < Dh; ++d) {
                    heme::store_f32_as_scalar(dst.raw(), dst.dtype, q_base + d,
                                              static_cast<float>(acc[static_cast<size_t>(d)]));
                }
            }
        }
        return HE_OK;
    }

    int compute_custom(const heme::Slot *slots, uint64_t dst_idx) {
        const auto &dst = slots[dst_idx];
        const auto &s = dst.spec;
        if (s.flags == 0 || s.flags > custom_ops.size()) return HE_INVALID;
        const auto &entry = custom_ops[static_cast<size_t>(s.flags - 1)];
        const bool has_a = heme::has_a_operand(s);
        const bool has_b = heme::has_b_operand(s);
        const bool has_c = heme::has_c_operand(s);
        HemeCustomOpArgs args{};
        args.spec = &s;
        args.a = has_a ? slots[s.a].raw() : nullptr;
        args.b = has_b ? slots[s.b].raw() : nullptr;
        args.c = has_c ? slots[s.c].raw() : nullptr;
        args.out = dst.raw();
        args.a_dtype = has_a ? slots[s.a].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.b_dtype = has_b ? slots[s.b].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.c_dtype = has_c ? slots[s.c].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.out_dtype = dst.dtype;
        args.a_count = has_a ? slots[s.a].spec.count : 0;
        args.b_count = has_b ? slots[s.b].spec.count : 0;
        args.c_count = has_c ? slots[s.c].spec.count : 0;
        args.stream = nullptr;
        args.device = device;
        return entry.fn(&args, entry.user_data);
    }

    int compute_slot(const heme::Slot *slots, uint64_t idx) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;
        if (s.op == HE_CAST) return compute_cast(slots[s.a], dst);
        if (s.op == HE_QMATMUL) return compute_qmatmul(slots, idx);
        if (s.op == HE_CONV3D) return compute_conv3d(slots, idx);
        if (s.op == HE_GROUPED_GEMM) return compute_grouped_gemm(slots, idx);
        if (s.op == HE_PAGED_ATTN) return compute_paged_attn(slots, idx);
        if (s.op == HE_CUSTOM) return compute_custom(slots, idx);
        if (s.op == HE_COPY) {
            if (dst.byte_size > 0) {
                std::memcpy(dst.raw(), slots[s.a].raw(), static_cast<size_t>(dst.byte_size));
            }
            return HE_OK;
        }

        const bool has_a = heme::has_a_operand(s);
        const bool has_b = heme::has_b_operand(s);
        const bool has_c = heme::has_c_operand(s);
        const bool all_f32 =
            dst.dtype == HE_DTYPE_F32 &&
            (!has_a || slots[s.a].dtype == HE_DTYPE_F32) &&
            (!has_b || slots[s.b].dtype == HE_DTYPE_F32) &&
            (!has_c || slots[s.c].dtype == HE_DTYPE_F32);
        if (all_f32) {
            return compute(s, has_a ? slots[s.a].data : nullptr,
                           has_b ? slots[s.b].data : nullptr,
                           has_c ? slots[s.c].data : nullptr, dst.data);
        }

        // Native low-precision storage path: unpack inputs to f32, run exact op, pack back to dst.dtype.
        std::vector<float> tmp_a, tmp_b, tmp_c, tmp_out;
        auto unpack_in = [&](bool present, uint64_t slot_id, std::vector<float> &buf) -> const float * {
            if (!present) return nullptr;
            if (slots[slot_id].dtype == HE_DTYPE_F32) return slots[slot_id].data;
            buf.resize(static_cast<size_t>(slots[slot_id].spec.count));
            heme::host_unpack_floats(static_cast<const uint8_t *>(slots[slot_id].raw()),
                                     buf.size(), slots[slot_id].dtype, buf.data());
            return buf.data();
        };
        const float *pa = unpack_in(has_a, s.a, tmp_a);
        const float *pb = unpack_in(has_b, s.b, tmp_b);
        const float *pc = unpack_in(has_c, s.c, tmp_c);
        float *pout = dst.data;
        if (dst.dtype != HE_DTYPE_F32) {
            tmp_out.resize(static_cast<size_t>(s.count));
            pout = tmp_out.data();
        }
        HE_TRY(compute(s, pa, pb, pc, pout));
        if (dst.dtype != HE_DTYPE_F32) {
            for (size_t k = 0; k < tmp_out.size(); ++k) {
                heme::store_f32_as_scalar(dst.raw(), dst.dtype, k, tmp_out[k]);
            }
        }
        return HE_OK;
    }

    int compute(const HemeSpec &s, const float *a, const float *b, const float *c, float *out) {
        if (s.op == HE_MATMUL) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto batch = i / (s.rows * s.cols);
                const auto lhs = heme::offset(s, batch, s.left) * s.rows + (i / s.cols) % s.rows;
                const auto rhs = heme::offset(s, batch, s.right) * s.inner;
                float sum = 0;
                for (uint64_t k = 0; k < s.inner; ++k) {
                    const float av = quantize_gemm_operand(a[lhs * s.inner + k]);
                    const float bv = quantize_gemm_operand(b[(rhs + k) * s.cols + i % s.cols]);
                    sum += av * bv;
                }
                out[i] = sum;
            }
            return HE_OK;
        }
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                double sum = 0;
                for (uint64_t j = 0; j < s.cols; ++j) sum += a[start + j * s.inner];
                out[i] = static_cast<float>(s.op == HE_SUM ? sum : sum / s.cols);
            }
            return HE_OK;
        }
        if (s.op == HE_REDUCE_MAX || s.op == HE_REDUCE_MIN) {
            const bool is_max = s.op == HE_REDUCE_MAX;
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                float best = a[start];
                for (uint64_t j = 1; j < s.cols; ++j) {
                    const float v = a[start + j * s.inner];
                    if (best != best) continue;
                    if (v != v) {
                        best = v;
                    } else if (is_max ? (v > best) : (v < best)) {
                        best = v;
                    }
                }
                out[i] = best;
            }
            return HE_OK;
        }
        if (s.op == HE_REDUCE_PROD) {
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                double acc = 1.0;
                for (uint64_t j = 0; j < s.cols; ++j) acc *= static_cast<double>(a[start + j * s.inner]);
                out[i] = static_cast<float>(acc);
            }
            return HE_OK;
        }
        if (s.op == HE_ARGMAX || s.op == HE_ARGMIN) {
            const bool is_max = s.op == HE_ARGMAX;
            for (uint64_t i = 0; i < s.count; ++i) {
                const auto start = heme::row_start(s, i);
                uint64_t best_idx = 0;
                float best_val = a[start];
                for (uint64_t j = 1; j < s.cols; ++j) {
                    const float v = a[start + j * s.inner];
                    if (is_max ? (v > best_val) : (v < best_val)) {
                        best_val = v;
                        best_idx = j;
                    }
                }
                out[i] = static_cast<float>(best_idx);
            }
            return HE_OK;
        }
        if (s.op == HE_LOG_SOFTMAX) {
            for (uint64_t row = 0; row < s.count / s.cols; ++row) {
                const auto start = heme::row_start(s, row);
                float peak = a[start];
                for (uint64_t j = 1; j < s.cols; ++j) peak = std::max(peak, a[start + j * s.inner]);
                double sum = 0;
                for (uint64_t j = 0; j < s.cols; ++j) sum += std::exp(a[start + j * s.inner] - peak);
                for (uint64_t j = 0; j < s.cols; ++j) {
                    const auto i = start + j * s.inner;
                    out[i] = static_cast<float>(a[i] - peak - std::log(sum));
                }
            }
            return HE_OK;
        }
        if (s.op == HE_SELECT) {
            for (uint64_t i = 0; i < s.count; ++i) out[i] = a[i] != 0.0f ? b[i] : c[i];
            return HE_OK;
        }
        if (s.op == HE_SLICE) {
            const uint64_t src_axis = s.left[0], start = s.left[1], stride = s.left[2];
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    const uint64_t src_off = (o * src_axis + start + j * stride) * s.inner;
                    const uint64_t dst_off = (o * s.cols + j) * s.inner;
                    std::memcpy(out + dst_off, a + src_off, s.inner * sizeof(float));
                }
            }
            return HE_OK;
        }
        if (s.op == HE_CONCAT) {
            const uint64_t a_axis = s.left[0], b_axis = s.left[1];
            const uint64_t a_len = a_axis * s.inner, b_len = b_axis * s.inner;
            const uint64_t out_len = a_len + b_len;
            for (uint64_t o = 0; o < s.rows; ++o) {
                std::memcpy(out + o * out_len, a + o * a_len, a_len * sizeof(float));
                std::memcpy(out + o * out_len + a_len, b + o * b_len, b_len * sizeof(float));
            }
            return HE_OK;
        }
        if (s.op == HE_PAD) {
            const uint64_t src_axis = s.cols;
            const uint64_t before = s.left[0], after = s.left[1], mode = s.left[2];
            const uint64_t out_axis = src_axis + before + after;
            const float fill = heme::bits_to_float(static_cast<uint32_t>(s.flags));
            for (uint64_t o = 0; o < s.rows; ++o) {
                const float *sbase = a + o * src_axis * s.inner;
                float *dbase = out + o * out_axis * s.inner;
                for (uint64_t j = 0; j < out_axis; ++j) {
                    float *dst = dbase + j * s.inner;
                    if (j >= before && j < before + src_axis) {
                        std::memcpy(dst, sbase + (j - before) * s.inner, s.inner * sizeof(float));
                    } else if (mode == HE_PAD_CONSTANT) {
                        for (uint64_t k = 0; k < s.inner; ++k) dst[k] = fill;
                    } else if (mode == HE_PAD_REFLECT) {
                        const uint64_t sj = j < before ? (before - j)
                                                       : (src_axis - 2 - (j - before - src_axis));
                        std::memcpy(dst, sbase + sj * s.inner, s.inner * sizeof(float));
                    } else {
                        const uint64_t sj = j < before ? 0 : (src_axis - 1);
                        std::memcpy(dst, sbase + sj * s.inner, s.inner * sizeof(float));
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_RAND_UNIFORM) {
            const uint64_t base = heme::rand_uniform_base(a[0], b[0]);
            for (uint64_t i = 0; i < s.count; ++i) out[i] = heme::rand_uniform_value(base, i);
            return HE_OK;
        }
        if (s.op == HE_GATHER_AXIS) {
            const uint64_t src_axis = s.left[0];
            for (uint64_t i = 0; i < s.count; ++i) {
                const uint64_t k = i % s.inner;
                const uint64_t o = (i / s.inner) / s.cols;
                uint64_t idx = 0;
                if (heme::decode_index(b[i], src_axis, idx)) {
                    out[i] = a[(o * src_axis + idx) * s.inner + k];
                } else {
                    out[i] = 0.0f;
                }
            }
            return HE_OK;
        }
        if (s.op == HE_SCATTER_ADD) {
            const uint64_t dst_axis = s.left[0];
            std::memcpy(out, a, s.count * sizeof(float));
            const uint64_t work = s.rows * s.cols * s.inner;
            for (uint64_t i = 0; i < work; ++i) {
                const uint64_t k = i % s.inner;
                const uint64_t o = (i / s.inner) / s.cols;
                uint64_t idx = 0;
                if (heme::decode_index(b[i], dst_axis, idx)) {
                    out[(o * dst_axis + idx) * s.inner + k] += c[i];
                }
            }
            return HE_OK;
        }
        if (s.op == HE_INDEX_SELECT) {
            const uint64_t src_axis = s.left[0];
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    float *dst = out + (o * s.cols + j) * s.inner;
                    uint64_t idx = 0;
                    if (heme::decode_index(b[j], src_axis, idx)) {
                        std::memcpy(dst, a + (o * src_axis + idx) * s.inner, s.inner * sizeof(float));
                    } else {
                        for (uint64_t k = 0; k < s.inner; ++k) dst[k] = 0.0f;
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_INDEX_ADD) {
            const uint64_t dst_axis = s.left[0];
            std::memcpy(out, a, s.count * sizeof(float));
            for (uint64_t o = 0; o < s.rows; ++o) {
                for (uint64_t j = 0; j < s.cols; ++j) {
                    uint64_t idx = 0;
                    if (heme::decode_index(b[j], dst_axis, idx)) {
                        float *dst = out + (o * dst_axis + idx) * s.inner;
                        const float *src = c + (o * s.cols + j) * s.inner;
                        for (uint64_t k = 0; k < s.inner; ++k) dst[k] += src[k];
                    }
                }
            }
            return HE_OK;
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t src_axis = s.cols, k_val = s.left[0];
            const bool largest = s.flags != 0;
            for (uint64_t o = 0; o < s.rows; ++o) {
                const uint64_t sbase = o * src_axis * s.inner;
                const uint64_t obase = o * k_val * s.inner;
                for (uint64_t m = 0; m < s.inner; ++m) {
                    bool has_prev = false;
                    float prev_val = 0.0f;
                    uint64_t prev_idx = 0;
                    for (uint64_t r = 0; r < k_val; ++r) {
                        bool found = false;
                        float best_val = 0.0f;
                        uint64_t best_idx = 0;
                        for (uint64_t j = 0; j < src_axis; ++j) {
                            const float v = a[sbase + j * s.inner + m];
                            if (has_prev && !heme::topk_better(prev_val, prev_idx, v, j, largest)) {
                                continue;
                            }
                            if (!found || heme::topk_better(v, j, best_val, best_idx, largest)) {
                                best_val = v;
                                best_idx = j;
                                found = true;
                            }
                        }
                        out[obase + r * s.inner + m] = static_cast<float>(best_idx);
                        prev_val = best_val;
                        prev_idx = best_idx;
                        has_prev = true;
                    }
                }
            }
            return HE_OK;
        }
        for (uint64_t i = 0; i < s.count; ++i) out[i] = heme::pointwise(s, i, a, b);
        return HE_OK;
    }
};

} // namespace

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<Reference>::api();
}

// Test-only custom op symbol exported by libheme_reference.so for Blood FFI hook tests.
extern "C" int heme_ref_test_custom_scale2(const HemeCustomOpArgs *args, void *) {
    if (!args || !args->spec || !args->a || !args->out) return HE_INVALID;
    for (uint64_t i = 0; i < args->spec->count; ++i) {
        const float v = heme::load_scalar_as_f32(args->a, args->a_dtype, i);
        heme::store_f32_as_scalar(args->out, args->out_dtype, i, v * 2.0f);
    }
    return HE_OK;
}
