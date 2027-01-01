// Shared host-staged collective math and in-process multi-rank communicator
// used by the reference, Vulkan, and Metal backends.
#pragma once

#include "math.hpp"
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace heme {

inline double host_read_elem_f64(const void *buf, uint32_t dtype, uint64_t idx) {
    return load_scalar_as_f64(buf, dtype, idx);
}

inline void host_write_elem_f64(void *buf, uint32_t dtype, uint64_t idx, double v) {
    if (dtype == HE_DTYPE_I64) {
        static_cast<int64_t *>(buf)[idx] = static_cast<int64_t>(std::llround(v));
    } else if (dtype == HE_DTYPE_U64) {
        static_cast<uint64_t *>(buf)[idx] = static_cast<uint64_t>(std::llround(v));
    } else if (dtype == HE_DTYPE_I32) {
        static_cast<int32_t *>(buf)[idx] = static_cast<int32_t>(std::llround(v));
    } else if (dtype == HE_DTYPE_U32) {
        static_cast<uint32_t *>(buf)[idx] = static_cast<uint32_t>(std::llround(v));
    } else if (dtype == HE_DTYPE_I16) {
        static_cast<int16_t *>(buf)[idx] = static_cast<int16_t>(std::llround(v));
    } else if (dtype == HE_DTYPE_U16) {
        static_cast<uint16_t *>(buf)[idx] = static_cast<uint16_t>(std::llround(v));
    } else {
        store_f64_as_scalar(buf, dtype, idx, v);
    }
}

inline int64_t host_reduce_step_i64(int64_t acc, int64_t v, uint32_t reduce_op) {
    if (reduce_op == HE_REDUCE_OP_SUM || reduce_op == HE_REDUCE_OP_MEAN) {
        return static_cast<int64_t>(static_cast<uint64_t>(acc) + static_cast<uint64_t>(v));
    }
    return reduce_op == HE_REDUCE_OP_MAX ? (v > acc ? v : acc) : (v < acc ? v : acc);
}

inline uint64_t host_reduce_step_u64(uint64_t acc, uint64_t v, uint32_t reduce_op) {
    if (reduce_op == HE_REDUCE_OP_SUM || reduce_op == HE_REDUCE_OP_MEAN) return acc + v;
    return reduce_op == HE_REDUCE_OP_MAX ? (v > acc ? v : acc) : (v < acc ? v : acc);
}

inline double host_reduce_step(double acc, double v, uint32_t reduce_op) {
    if (reduce_op == HE_REDUCE_OP_SUM || reduce_op == HE_REDUCE_OP_MEAN) return acc + v;
    if (std::isnan(acc) || std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
    return reduce_op == HE_REDUCE_OP_MAX ? (v > acc ? v : acc) : (v < acc ? v : acc);
}

inline bool host_bufs_overlap(void *const *a, size_t a_bytes, void *const *b, size_t b_bytes,
                              size_t world_size) {
    if (a_bytes == 0 || b_bytes == 0) return false;
    for (size_t i = 0; i < world_size; ++i) {
        const auto a0 = reinterpret_cast<uintptr_t>(a[i]);
        const auto a1 = a0 + a_bytes;
        for (size_t j = 0; j < world_size; ++j) {
            const auto b0 = reinterpret_cast<uintptr_t>(b[j]);
            const auto b1 = b0 + b_bytes;
            if (a0 < b1 && b0 < a1) return true;
        }
    }
    return false;
}

inline void host_reduce_f32_chunk(void *const *send_bufs, size_t world_size, uint64_t src_off,
                                  uint64_t n, uint32_t reduce_op, float *dst) {
    if (n == 0) return;
    if (reduce_op == HE_REDUCE_OP_SUM || reduce_op == HE_REDUCE_OP_MEAN) {
        const double inv_world = 1.0 / static_cast<double>(world_size);
        constexpr uint64_t kTile = 512;
        double acc[kTile];
        for (uint64_t base = 0; base < n; base += kTile) {
            const uint64_t len = (n - base < kTile) ? (n - base) : kTile;
            const float *s0 = static_cast<const float *>(send_bufs[0]) + src_off + base;
            for (uint64_t j = 0; j < len; ++j) acc[j] = static_cast<double>(s0[j]);
            for (size_t r = 1; r < world_size; ++r) {
                const float *sr = static_cast<const float *>(send_bufs[r]) + src_off + base;
                for (uint64_t j = 0; j < len; ++j) acc[j] += static_cast<double>(sr[j]);
            }
            float *d = dst + base;
            if (reduce_op == HE_REDUCE_OP_MEAN) {
                for (uint64_t j = 0; j < len; ++j) d[j] = static_cast<float>(acc[j] * inv_world);
            } else {
                for (uint64_t j = 0; j < len; ++j) d[j] = static_cast<float>(acc[j]);
            }
        }
        return;
    }
    const bool is_max = (reduce_op == HE_REDUCE_OP_MAX);
    const float *s0 = static_cast<const float *>(send_bufs[0]) + src_off;
    for (uint64_t j = 0; j < n; ++j) dst[j] = s0[j];
    for (size_t r = 1; r < world_size; ++r) {
        const float *sr = static_cast<const float *>(send_bufs[r]) + src_off;
        for (uint64_t j = 0; j < n; ++j) {
            const float a = dst[j];
            const float b = sr[j];
            if (a != a || b != b) {
                dst[j] = std::numeric_limits<float>::quiet_NaN();
            } else {
                dst[j] = is_max ? (b > a ? b : a) : (b < a ? b : a);
            }
        }
    }
}

inline int host_reduce_in_place(void *const *bufs, size_t world_size, uint64_t count,
                                uint32_t dtype, uint32_t reduce_op) {
    if (!is_scalar_dtype(dtype)) return HE_INVALID;
    if (count == 0 || world_size <= 1) return HE_OK;
    if (dtype == HE_DTYPE_F32) {
        if (reduce_op == HE_REDUCE_OP_SUM || reduce_op == HE_REDUCE_OP_MEAN) {
            const double inv_world = 1.0 / static_cast<double>(world_size);
            constexpr uint64_t kTile = 512;
            double acc[kTile];
            float out_tile[kTile];
            for (uint64_t base = 0; base < count; base += kTile) {
                const uint64_t len = (count - base < kTile) ? (count - base) : kTile;
                const float *s0 = static_cast<const float *>(bufs[0]) + base;
                for (uint64_t j = 0; j < len; ++j) acc[j] = static_cast<double>(s0[j]);
                for (size_t r = 1; r < world_size; ++r) {
                    const float *sr = static_cast<const float *>(bufs[r]) + base;
                    for (uint64_t j = 0; j < len; ++j) acc[j] += static_cast<double>(sr[j]);
                }
                if (reduce_op == HE_REDUCE_OP_MEAN) {
                    for (uint64_t j = 0; j < len; ++j) {
                        out_tile[j] = static_cast<float>(acc[j] * inv_world);
                    }
                } else {
                    for (uint64_t j = 0; j < len; ++j) out_tile[j] = static_cast<float>(acc[j]);
                }
                const size_t tbytes = static_cast<size_t>(len) * sizeof(float);
                for (size_t r = 0; r < world_size; ++r) {
                    std::memcpy(static_cast<float *>(bufs[r]) + base, out_tile, tbytes);
                }
            }
            return HE_OK;
        }
        auto *dst0 = static_cast<float *>(bufs[0]);
        host_reduce_f32_chunk(bufs, world_size, 0, count, reduce_op, dst0);
        const size_t bytes = static_cast<size_t>(count) * sizeof(float);
        for (size_t r = 1; r < world_size; ++r) {
            std::memcpy(bufs[r], dst0, bytes);
        }
        return HE_OK;
    }
    if (dtype == HE_DTYPE_I64) {
        auto *dst0 = static_cast<int64_t *>(bufs[0]);
        for (uint64_t k = 0; k < count; ++k) {
            int64_t acc = dst0[k];
            for (size_t r = 1; r < world_size; ++r) {
                acc = host_reduce_step_i64(acc, static_cast<const int64_t *>(bufs[r])[k], reduce_op);
            }
            if (reduce_op == HE_REDUCE_OP_MEAN) acc /= static_cast<int64_t>(world_size);
            dst0[k] = acc;
        }
        const size_t bytes = static_cast<size_t>(count) * sizeof(int64_t);
        for (size_t r = 1; r < world_size; ++r) std::memcpy(bufs[r], dst0, bytes);
        return HE_OK;
    }
    if (dtype == HE_DTYPE_U64) {
        auto *dst0 = static_cast<uint64_t *>(bufs[0]);
        for (uint64_t k = 0; k < count; ++k) {
            uint64_t acc = dst0[k];
            for (size_t r = 1; r < world_size; ++r) {
                acc = host_reduce_step_u64(acc, static_cast<const uint64_t *>(bufs[r])[k], reduce_op);
            }
            if (reduce_op == HE_REDUCE_OP_MEAN) acc /= static_cast<uint64_t>(world_size);
            dst0[k] = acc;
        }
        const size_t bytes = static_cast<size_t>(count) * sizeof(uint64_t);
        for (size_t r = 1; r < world_size; ++r) std::memcpy(bufs[r], dst0, bytes);
        return HE_OK;
    }
    const double inv_world = 1.0 / static_cast<double>(world_size);
    for (uint64_t k = 0; k < count; ++k) {
        double acc = host_read_elem_f64(bufs[0], dtype, k);
        for (size_t r = 1; r < world_size; ++r) {
            acc = host_reduce_step(acc, host_read_elem_f64(bufs[r], dtype, k), reduce_op);
        }
        if (reduce_op == HE_REDUCE_OP_MEAN) acc *= inv_world;
        host_write_elem_f64(bufs[0], dtype, k, acc);
    }
    uint64_t bytes = 0;
    if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
    for (size_t r = 1; r < world_size; ++r) {
        std::memcpy(bufs[r], bufs[0], static_cast<size_t>(bytes));
    }
    return HE_OK;
}

inline int host_broadcast_bufs(void *const *bufs, size_t world_size, uint64_t count,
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

inline int host_allgather_bufs(void *const *send_bufs, void *const *recv_bufs, size_t world_size,
                               uint64_t send_count, uint32_t dtype) {
    uint64_t chunk_bytes = 0;
    if (!dtype_byte_size(dtype, send_count, chunk_bytes)) return HE_INVALID;
    const size_t cb = static_cast<size_t>(chunk_bytes);
    const size_t total = cb * world_size;
    if (total == 0) return HE_OK;
    if (!host_bufs_overlap(send_bufs, cb, recv_bufs, total, world_size)) {
        auto *dst0 = static_cast<uint8_t *>(recv_bufs[0]);
        for (size_t s = 0; s < world_size; ++s) {
            std::memcpy(dst0 + s * cb, send_bufs[s], cb);
        }
        for (size_t r = 1; r < world_size; ++r) {
            std::memcpy(recv_bufs[r], dst0, total);
        }
        return HE_OK;
    }
    std::vector<uint8_t> gathered(total);
    for (size_t r = 0; r < world_size; ++r) {
        std::memcpy(gathered.data() + r * cb, send_bufs[r], cb);
    }
    for (size_t r = 0; r < world_size; ++r) {
        std::memcpy(recv_bufs[r], gathered.data(), total);
    }
    return HE_OK;
}

inline int host_reduce_scatter_bufs(void *const *send_bufs, void *const *recv_bufs,
                                    size_t world_size, uint64_t recv_count,
                                    uint32_t dtype, uint32_t reduce_op) {
    if (!is_scalar_dtype(dtype)) return HE_INVALID;
    if (recv_count == 0) return HE_OK;
    uint64_t recv_bytes = 0, send_bytes = 0;
    if (!dtype_byte_size(dtype, recv_count, recv_bytes) ||
        !dtype_byte_size(dtype, recv_count * static_cast<uint64_t>(world_size), send_bytes)) {
        return HE_INVALID;
    }
    const bool overlap = host_bufs_overlap(send_bufs, static_cast<size_t>(send_bytes),
                                           recv_bufs, static_cast<size_t>(recv_bytes), world_size);
    if (dtype == HE_DTYPE_F32 && !overlap) {
        for (size_t r = 0; r < world_size; ++r) {
            host_reduce_f32_chunk(send_bufs, world_size, static_cast<uint64_t>(r) * recv_count,
                                  recv_count, reduce_op, static_cast<float *>(recv_bufs[r]));
        }
        return HE_OK;
    }
    const double inv_world = 1.0 / static_cast<double>(world_size);
    if (!overlap) {
        for (size_t r = 0; r < world_size; ++r) {
            const uint64_t base = static_cast<uint64_t>(r) * recv_count;
            for (uint64_t j = 0; j < recv_count; ++j) {
                const uint64_t k = base + j;
                double acc = host_read_elem_f64(send_bufs[0], dtype, k);
                for (size_t src = 1; src < world_size; ++src) {
                    acc = host_reduce_step(acc, host_read_elem_f64(send_bufs[src], dtype, k), reduce_op);
                }
                if (reduce_op == HE_REDUCE_OP_MEAN) acc *= inv_world;
                host_write_elem_f64(recv_bufs[r], dtype, j, acc);
            }
        }
        return HE_OK;
    }
    const uint64_t total_count = recv_count * static_cast<uint64_t>(world_size);
    std::vector<double> reduced(static_cast<size_t>(total_count));
    for (uint64_t k = 0; k < total_count; ++k) {
        double acc = host_read_elem_f64(send_bufs[0], dtype, k);
        for (size_t r = 1; r < world_size; ++r) {
            acc = host_reduce_step(acc, host_read_elem_f64(send_bufs[r], dtype, k), reduce_op);
        }
        if (reduce_op == HE_REDUCE_OP_MEAN) acc *= inv_world;
        reduced[static_cast<size_t>(k)] = acc;
    }
    for (size_t r = 0; r < world_size; ++r) {
        const uint64_t base = static_cast<uint64_t>(r) * recv_count;
        for (uint64_t j = 0; j < recv_count; ++j) {
            host_write_elem_f64(recv_bufs[r], dtype, j, reduced[static_cast<size_t>(base + j)]);
        }
    }
    return HE_OK;
}

inline int host_alltoall_bufs(void *const *send_bufs, void *const *recv_bufs, size_t world_size,
                              uint64_t total_count, uint32_t dtype) {
    if ((total_count % world_size) != 0) return HE_INVALID;
    const uint64_t chunk_elems = total_count / static_cast<uint64_t>(world_size);
    uint64_t chunk_bytes = 0;
    if (!dtype_byte_size(dtype, chunk_elems, chunk_bytes)) return HE_INVALID;
    const size_t cb = static_cast<size_t>(chunk_bytes);
    const size_t total_b = cb * world_size;
    if (total_b == 0) return HE_OK;
    if (!host_bufs_overlap(send_bufs, total_b, recv_bufs, total_b, world_size)) {
        for (size_t dst = 0; dst < world_size; ++dst) {
            auto *dptr = static_cast<uint8_t *>(recv_bufs[dst]);
            for (size_t src = 0; src < world_size; ++src) {
                const auto *sptr = static_cast<const uint8_t *>(send_bufs[src]);
                std::memcpy(dptr + src * cb, sptr + dst * cb, cb);
            }
        }
        return HE_OK;
    }
    std::vector<uint8_t> staged(world_size * total_b);
    for (size_t src = 0; src < world_size; ++src) {
        const auto *sptr = static_cast<const uint8_t *>(send_bufs[src]);
        for (size_t dst = 0; dst < world_size; ++dst) {
            std::memcpy(staged.data() + dst * total_b + src * cb, sptr + dst * cb, cb);
        }
    }
    for (size_t r = 0; r < world_size; ++r) {
        std::memcpy(recv_bufs[r], staged.data() + r * total_b, total_b);
    }
    return HE_OK;
}

struct HostCommGroup {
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

    HostCommGroup(std::string k, int32_t ws)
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

    void p2p_push(int32_t src_rank, int32_t dst_rank, std::vector<uint8_t> payload) {
        const size_t idx = static_cast<size_t>(src_rank) * static_cast<size_t>(world_size) +
                           static_cast<size_t>(dst_rank);
        {
            std::lock_guard<std::mutex> lock(p2p_mu);
            mailboxes[idx].push_back(std::move(payload));
        }
        p2p_cv.notify_all();
    }

    int p2p_pop(int32_t src_rank, int32_t dst_rank, size_t expected_bytes,
                std::vector<uint8_t> &out) {
        const size_t idx = static_cast<size_t>(src_rank) * static_cast<size_t>(world_size) +
                           static_cast<size_t>(dst_rank);
        {
            std::unique_lock<std::mutex> lock(p2p_mu);
            p2p_cv.wait(lock, [&] { return !mailboxes[idx].empty(); });
            out = std::move(mailboxes[idx].front());
            mailboxes[idx].pop_front();
        }
        return out.size() == expected_bytes ? HE_OK : HE_INVALID;
    }
};

template <uint64_t Tag>
struct HostCommRegistry {
    std::mutex mu;
    std::map<std::string, std::shared_ptr<HostCommGroup>> groups;
    std::atomic<uint64_t> next_id{1};

    int create_unique_id(uint8_t *out, size_t *len_inout) {
        constexpr size_t kIdLen = 16;
        if (*len_inout < kIdLen) return HE_INVALID;
        const uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
        const uint64_t tag = Tag;
        std::memcpy(out, &tag, 8);
        std::memcpy(out + 8, &id, 8);
        *len_inout = kIdLen;
        return HE_OK;
    }

    int join(int32_t world_size, int32_t rank, const uint8_t *uid, size_t id_len,
             std::shared_ptr<HostCommGroup> &out) {
        const std::string key(reinterpret_cast<const char *>(uid), id_len);
        std::shared_ptr<HostCommGroup> grp;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto it = groups.find(key);
            if (it == groups.end()) {
                grp = std::make_shared<HostCommGroup>(key, world_size);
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

    void leave(const std::shared_ptr<HostCommGroup> &grp, int32_t rank) {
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

    static HostCommRegistry &instance() {
        // Never destroyed: communicators may be destroyed after static destructors run.
        static HostCommRegistry &reg = *new HostCommRegistry;
        return reg;
    }
};

struct HostComm {
    std::shared_ptr<HostCommGroup> group;
    int32_t world_size = 0;
    int32_t rank = 0;
};

// Reusable host-staged / zero-copy collective adapter for Reference, CPU, OpenCL, WebGPU, and Vulkan.
// `Ops` provides:
//   static void *direct_ptr(Runtime *rt, void *buf, size_t bytes);
//   static int read_bytes(Runtime *rt, const void *buf, uint8_t *dst, size_t bytes);
//   static int write_bytes(Runtime *rt, void *buf, const uint8_t *src, size_t bytes);
template <class Runtime>
struct HostDirectCommOps {
    static void *direct_ptr(Runtime *, void *buf, size_t) { return buf; }
    static int read_bytes(Runtime *, const void *buf, uint8_t *dst, size_t bytes) {
        if (bytes > 0) std::memcpy(dst, buf, bytes);
        return HE_OK;
    }
    static int write_bytes(Runtime *, void *buf, const uint8_t *src, size_t bytes) {
        if (bytes > 0) std::memcpy(buf, src, bytes);
        return HE_OK;
    }
};

template <uint64_t Tag, class Runtime, class Ops>
struct HostCommAdapter {
    using Registry = HostCommRegistry<Tag>;

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return Registry::instance().create_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        std::shared_ptr<HostCommGroup> grp;
        const int rc = Registry::instance().join(world_size, rank, unique_id, id_len, grp);
        if (rc != HE_OK) return rc;
        auto *c = new (std::nothrow) HostComm{std::move(grp), world_size, rank};
        if (!c) return HE_ALLOC;
        *comm_out = c;
        return HE_OK;
    }

    static int comm_destroy(void *comm) {
        auto *c = static_cast<HostComm *>(comm);
        if (c) {
            if (c->group) Registry::instance().leave(c->group, c->rank);
            delete c;
        }
        return HE_OK;
    }

    static int allreduce_mean(Runtime **runtimes, float **buffers,
                              size_t world_size, uint64_t count) {
        if (!runtimes || !buffers || world_size == 0) return HE_INVALID;
        if (world_size == 1) return HE_OK;
        std::vector<void *> raw(world_size);
        for (size_t r = 0; r < world_size; ++r) raw[r] = static_cast<void *>(buffers[r]);
        const uint32_t dt = HE_DTYPE_F32;
        return collective_allreduce(nullptr, runtimes, raw.data(), &count, &dt,
                                    world_size, 1, HE_REDUCE_OP_MEAN);
    }

    static int collective_allreduce(void *comm, Runtime **runtimes, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        std::vector<uint64_t> byte_sizes(slot_count);
        for (size_t s = 0; s < slot_count; ++s) {
            if (!is_scalar_dtype(dtypes[s]) || !dtype_byte_size(dtypes[s], counts[s], byte_sizes[s])) {
                return HE_INVALID;
            }
        }
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            Runtime *rt = runtimes ? runtimes[0] : nullptr;
            std::vector<std::vector<uint8_t>> host_slots(slot_count);
            std::vector<uint8_t> is_direct(slot_count, 0);
            std::vector<void *> my_ptrs(slot_count, nullptr);
            for (size_t s = 0; s < slot_count; ++s) {
                const size_t nb = static_cast<size_t>(byte_sizes[s]);
                void *dp = (nb > 0) ? Ops::direct_ptr(rt, buffers[s], nb) : nullptr;
                if (dp != nullptr) {
                    is_direct[s] = 1;
                    my_ptrs[s] = dp;
                } else {
                    host_slots[s].resize(nb);
                    if (nb > 0) {
                        const int rrc = Ops::read_bytes(rt, buffers[s], host_slots[s].data(), nb);
                        if (rrc != HE_OK) return rrc;
                    }
                    my_ptrs[s] = host_slots[s].data();
                }
            }
            const int rrc = rc->group->rendezvous(
                rc->rank, std::move(my_ptrs), nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t s = 0; s < slot_count; ++s) {
                        for (size_t r = 0; r < ws; ++r) {
                            if (all_sends[r].size() != slot_count) return HE_INVALID;
                            per_rank[r] = all_sends[r][s];
                        }
                        const int rr = host_reduce_in_place(per_rank.data(), ws, counts[s], dtypes[s], reduce_op);
                        if (rr != HE_OK) return rr;
                    }
                    return HE_OK;
                });
            if (rrc != HE_OK) return rrc;
            for (size_t s = 0; s < slot_count; ++s) {
                if (!is_direct[s] && !host_slots[s].empty()) {
                    const int wrc = Ops::write_bytes(rt, buffers[s], host_slots[s].data(), host_slots[s].size());
                    if (wrc != HE_OK) return wrc;
                }
            }
            return HE_OK;
        }
        std::vector<void *> ptrs(world_size * slot_count, nullptr);
        std::vector<std::vector<uint8_t>> staged;
        bool all_direct = true;
        for (size_t r = 0; r < world_size && all_direct; ++r) {
            Runtime *rt = runtimes ? runtimes[r] : nullptr;
            for (size_t s = 0; s < slot_count; ++s) {
                const size_t nb = static_cast<size_t>(byte_sizes[s]);
                if (nb == 0) continue;
                void *dp = Ops::direct_ptr(rt, buffers[r * slot_count + s], nb);
                if (!dp) { all_direct = false; break; }
                ptrs[r * slot_count + s] = dp;
            }
        }
        if (!all_direct) {
            staged.resize(world_size * slot_count);
            for (size_t r = 0; r < world_size; ++r) {
                Runtime *rt = runtimes ? runtimes[r] : nullptr;
                for (size_t s = 0; s < slot_count; ++s) {
                    const size_t nb = static_cast<size_t>(byte_sizes[s]);
                    auto &vec = staged[r * slot_count + s];
                    vec.resize(nb);
                    if (nb > 0) {
                        const int rrc = Ops::read_bytes(rt, buffers[r * slot_count + s], vec.data(), nb);
                        if (rrc != HE_OK) return rrc;
                    }
                    ptrs[r * slot_count + s] = vec.data();
                }
            }
        }
        std::vector<void *> per_rank(world_size);
        for (size_t s = 0; s < slot_count; ++s) {
            if (byte_sizes[s] == 0) continue;
            for (size_t r = 0; r < world_size; ++r) per_rank[r] = ptrs[r * slot_count + s];
            const int rr = host_reduce_in_place(per_rank.data(), world_size, counts[s], dtypes[s], reduce_op);
            if (rr != HE_OK) return rr;
        }
        if (!all_direct) {
            for (size_t r = 0; r < world_size; ++r) {
                Runtime *rt = runtimes ? runtimes[r] : nullptr;
                for (size_t s = 0; s < slot_count; ++s) {
                    const auto &vec = staged[r * slot_count + s];
                    if (!vec.empty()) {
                        const int wrc = Ops::write_bytes(rt, buffers[r * slot_count + s], vec.data(), vec.size());
                        if (wrc != HE_OK) return wrc;
                    }
                }
            }
        }
        return HE_OK;
    }

    static int collective_broadcast(void *comm, Runtime **runtimes, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        const size_t nb = static_cast<size_t>(bytes);
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if (root < 0 || root >= rc->world_size) return HE_INVALID;
            Runtime *rt = runtimes ? runtimes[0] : nullptr;
            void *dp = (nb > 0) ? Ops::direct_ptr(rt, buffers[0], nb) : nullptr;
            std::vector<uint8_t> hb;
            if (!dp && nb > 0) {
                hb.resize(nb);
                if (rc->rank == root) {
                    const int rrc = Ops::read_bytes(rt, buffers[0], hb.data(), nb);
                    if (rrc != HE_OK) return rrc;
                }
            }
            const int rrc = rc->group->rendezvous(
                rc->rank, {dp ? dp : hb.data()}, nullptr,
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> pr(ws);
                    for (size_t r = 0; r < ws; ++r) pr[r] = as[r][0];
                    return host_broadcast_bufs(pr.data(), ws, count, dtype, root);
                });
            if (rrc != HE_OK) return rrc;
            if (!dp && nb > 0 && rc->rank != root) {
                return Ops::write_bytes(rt, buffers[0], hb.data(), nb);
            }
            return HE_OK;
        }
        if (root < 0 || static_cast<size_t>(root) >= world_size) return HE_INVALID;
        if (nb == 0) return HE_OK;
        std::vector<void *> dptrs(world_size, nullptr);
        bool all_direct = true;
        for (size_t r = 0; r < world_size; ++r) {
            dptrs[r] = Ops::direct_ptr(runtimes ? runtimes[r] : nullptr, buffers[r], nb);
            if (!dptrs[r]) { all_direct = false; break; }
        }
        if (all_direct) return host_broadcast_bufs(dptrs.data(), world_size, count, dtype, root);
        std::vector<uint8_t> hb(nb);
        const size_t ridx = static_cast<size_t>(root);
        const int rrc = Ops::read_bytes(runtimes ? runtimes[ridx] : nullptr, buffers[ridx], hb.data(), nb);
        if (rrc != HE_OK) return rrc;
        for (size_t r = 0; r < world_size; ++r) {
            if (static_cast<int32_t>(r) != root) {
                const int wrc = Ops::write_bytes(runtimes ? runtimes[r] : nullptr, buffers[r], hb.data(), nb);
                if (wrc != HE_OK) return wrc;
            }
        }
        return HE_OK;
    }

    template <class CheckFn, class OpFn>
    static int run_two_slot(void *comm, Runtime **runtimes,
                            void *const *send_bufs, void **recv_bufs,
                            size_t world_size, uint64_t send_bytes, uint64_t recv_bytes,
                            CheckFn &&check_comm, OpFn &&op_fn) {
        const size_t sb_n = static_cast<size_t>(send_bytes);
        const size_t rb_n = static_cast<size_t>(recv_bytes);
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if (!check_comm(rc->world_size)) return HE_INVALID;
            Runtime *rt = runtimes ? runtimes[0] : nullptr;
            void *sdp = (sb_n > 0) ? Ops::direct_ptr(rt, send_bufs[0], sb_n) : nullptr;
            void *rdp = (rb_n > 0) ? Ops::direct_ptr(rt, recv_bufs[0], rb_n) : nullptr;
            std::vector<uint8_t> hs, hr;
            if (!sdp && sb_n > 0) {
                hs.resize(sb_n);
                const int rrc = Ops::read_bytes(rt, send_bufs[0], hs.data(), sb_n);
                if (rrc != HE_OK) return rrc;
            }
            if (!rdp && rb_n > 0) hr.resize(rb_n);
            const int rrc = rc->group->rendezvous(
                rc->rank, {sdp ? sdp : hs.data()}, rdp ? rdp : hr.data(),
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &ar) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> sp(ws);
                    for (size_t r = 0; r < ws; ++r) sp[r] = as[r][0];
                    return op_fn(sp.data(), ar.data(), ws);
                });
            if (rrc != HE_OK) return rrc;
            if (!rdp && rb_n > 0) return Ops::write_bytes(rt, recv_bufs[0], hr.data(), rb_n);
            return HE_OK;
        }
        std::vector<void *> sp(world_size, nullptr), rp(world_size, nullptr);
        bool all_direct = true;
        for (size_t r = 0; r < world_size; ++r) {
            Runtime *rt = runtimes ? runtimes[r] : nullptr;
            sp[r] = (sb_n > 0) ? Ops::direct_ptr(rt, send_bufs[r], sb_n) : send_bufs[r];
            rp[r] = (rb_n > 0) ? Ops::direct_ptr(rt, recv_bufs[r], rb_n) : recv_bufs[r];
            if ((sb_n > 0 && !sp[r]) || (rb_n > 0 && !rp[r])) { all_direct = false; break; }
        }
        if (all_direct) return op_fn(sp.data(), rp.data(), world_size);
        std::vector<std::vector<uint8_t>> hs(world_size, std::vector<uint8_t>(sb_n));
        std::vector<std::vector<uint8_t>> hr(world_size, std::vector<uint8_t>(rb_n));
        for (size_t r = 0; r < world_size; ++r) {
            Runtime *rt = runtimes ? runtimes[r] : nullptr;
            if (sb_n > 0) {
                const int rrc = Ops::read_bytes(rt, send_bufs[r], hs[r].data(), sb_n);
                if (rrc != HE_OK) return rrc;
            }
            sp[r] = hs[r].data();
            rp[r] = hr[r].data();
        }
        const int orc = op_fn(sp.data(), rp.data(), world_size);
        if (orc != HE_OK) return orc;
        for (size_t r = 0; r < world_size; ++r) {
            if (rb_n > 0) {
                const int wrc = Ops::write_bytes(runtimes ? runtimes[r] : nullptr, recv_bufs[r], hr[r].data(), rb_n);
                if (wrc != HE_OK) return wrc;
            }
        }
        return HE_OK;
    }

    static int collective_allgather(void *comm, Runtime **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        uint64_t sb = 0, rb = 0;
        if (!dtype_byte_size(dtype, send_count, sb) || !dtype_byte_size(dtype, recv_count, rb)) return HE_INVALID;
        return run_two_slot(
            comm, runtimes, send_bufs, recv_bufs, world_size, sb, rb,
            [&](int32_t ws) { return recv_count == send_count * static_cast<uint64_t>(ws); },
            [&](void *const *s, void *const *r, size_t ws) {
                return host_allgather_bufs(s, r, ws, send_count, dtype);
            });
    }

    static int collective_reduce_scatter(void *comm, Runtime **runtimes, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        uint64_t sb = 0, rb = 0;
        if (!is_scalar_dtype(dtype) ||
            !dtype_byte_size(dtype, send_count, sb) || !dtype_byte_size(dtype, recv_count, rb)) return HE_INVALID;
        return run_two_slot(
            comm, runtimes, send_bufs, recv_bufs, world_size, sb, rb,
            [&](int32_t ws) { return send_count == recv_count * static_cast<uint64_t>(ws); },
            [&](void *const *s, void *const *r, size_t ws) {
                return host_reduce_scatter_bufs(s, r, ws, recv_count, dtype, reduce_op);
            });
    }

    static int collective_alltoall(void *comm, Runtime **runtimes, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, total_count, bytes)) return HE_INVALID;
        return run_two_slot(
            comm, runtimes, send_bufs, recv_bufs, world_size, bytes, bytes,
            [&](int32_t ws) { return (total_count % static_cast<uint64_t>(ws)) == 0; },
            [&](void *const *s, void *const *r, size_t ws) {
                return host_alltoall_bufs(s, r, ws, total_count, dtype);
            });
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *rc = static_cast<HostComm *>(comm);
        if (!rc || !rc->group || peer_rank < 0 || peer_rank >= rc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload(static_cast<size_t>(bytes));
        if (!payload.empty()) {
            const int rrc = Ops::read_bytes(static_cast<Runtime *>(this), buf, payload.data(), payload.size());
            if (rrc != HE_OK) return rrc;
        }
        rc->group->p2p_push(rc->rank, peer_rank, std::move(payload));
        return HE_OK;
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *rc = static_cast<HostComm *>(comm);
        if (!rc || !rc->group || peer_rank < 0 || peer_rank >= rc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload;
        const int prc = rc->group->p2p_pop(peer_rank, rc->rank, static_cast<size_t>(bytes), payload);
        if (prc != HE_OK) return prc;
        if (!payload.empty()) return Ops::write_bytes(static_cast<Runtime *>(this), buf, payload.data(), payload.size());
        return HE_OK;
    }
};

// Ordered async worker stream of the CPU backend, and the event that the Vulkan backend also uses.
struct WorkerEvent {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t seq = 0;
    uint64_t target_seq = 0;

    void prepare_record(uint64_t &ticket) {
        std::lock_guard<std::mutex> lk(mu);
        ticket = ++target_seq;
    }
    void signal(uint64_t ticket) {
        { std::lock_guard<std::mutex> lk(mu); if (ticket > seq) seq = ticket; }
        cv.notify_all();
    }
    void wait(uint64_t ticket) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return seq >= ticket; });
    }
    uint64_t latest_target() {
        std::lock_guard<std::mutex> lk(mu);
        return target_seq;
    }
};

struct WorkerStream {
    int32_t device = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable idle_cv;
    std::deque<std::function<int()>> queue;
    bool busy = false;
    bool stop = false;
    int last_err = HE_OK;
    std::thread worker;

    explicit WorkerStream(int32_t dev) : device(dev) {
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

    ~WorkerStream() {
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

} // namespace heme
