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
    if (dtype == HE_DTYPE_I64) {
        return static_cast<double>(static_cast<const int64_t *>(buf)[idx]);
    }
    if (dtype == HE_DTYPE_I32) {
        return static_cast<double>(static_cast<const int32_t *>(buf)[idx]);
    }
    return static_cast<double>(load_scalar_as_f32(buf, dtype, idx));
}

inline void host_write_elem_f64(void *buf, uint32_t dtype, uint64_t idx, double v) {
    if (dtype == HE_DTYPE_I64) {
        static_cast<int64_t *>(buf)[idx] = static_cast<int64_t>(std::llround(v));
    } else if (dtype == HE_DTYPE_I32) {
        static_cast<int32_t *>(buf)[idx] = static_cast<int32_t>(std::llround(v));
    } else {
        store_f32_as_scalar(buf, dtype, idx, static_cast<float>(v));
    }
}

inline double host_reduce_step(double acc, double v, uint32_t reduce_op) {
    if (reduce_op == HE_REDUCE_OP_SUM || reduce_op == HE_REDUCE_OP_MEAN) return acc + v;
    if (std::isnan(acc) || std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
    return reduce_op == HE_REDUCE_OP_MAX ? (v > acc ? v : acc) : (v < acc ? v : acc);
}

inline int host_reduce_in_place(void *const *bufs, size_t world_size, uint64_t count,
                                uint32_t dtype, uint32_t reduce_op) {
    if (!is_scalar_dtype(dtype)) return HE_INVALID;
    const double inv_world = 1.0 / static_cast<double>(world_size);
    for (uint64_t k = 0; k < count; ++k) {
        double acc = host_read_elem_f64(bufs[0], dtype, k);
        for (size_t r = 1; r < world_size; ++r) {
            acc = host_reduce_step(acc, host_read_elem_f64(bufs[r], dtype, k), reduce_op);
        }
        if (reduce_op == HE_REDUCE_OP_MEAN) acc *= inv_world;
        for (size_t r = 0; r < world_size; ++r) {
            host_write_elem_f64(bufs[r], dtype, k, acc);
        }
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

inline int host_reduce_scatter_bufs(void *const *send_bufs, void *const *recv_bufs,
                                    size_t world_size, uint64_t recv_count,
                                    uint32_t dtype, uint32_t reduce_op) {
    if (!is_scalar_dtype(dtype)) return HE_INVALID;
    const uint64_t total_count = recv_count * static_cast<uint64_t>(world_size);
    const double inv_world = 1.0 / static_cast<double>(world_size);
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
