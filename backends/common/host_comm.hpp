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
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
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
        static HostCommRegistry reg;
        return reg;
    }
};

struct HostComm {
    std::shared_ptr<HostCommGroup> group;
    int32_t world_size = 0;
    int32_t rank = 0;
};

} // namespace heme
