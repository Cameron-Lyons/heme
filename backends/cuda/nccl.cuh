// Full multi-node & bucketed overlapped NCCL collectives (`-DHEME_USE_NCCL`).
// Supports ncclGetUniqueId, ncclCommInitRank, ncclCommDestroy, bucketed ncclAllReduce
// (sum/mean/max/min), ncclBroadcast, ncclAllGather, ncclReduceScatter, grouped AllToAll
// via ncclSend/ncclRecv, and point-to-point Send/Recv on a dedicated comm stream with
// event synchronization for overlapping bucketed gradient AllReduce with backward compute.
// Falls back cleanly to `HE_UNSUPPORTED` when built without NCCL or when distinct local
// devices are unavailable.
#pragma once

#include "../../cuda/api.h"
#include "../common/math.hpp"
#include <cstddef>
#include <cstdint>

#ifdef HEME_USE_NCCL
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <mutex>
#include <nccl.h>
#include <vector>
#endif

namespace heme {

#ifdef HEME_USE_NCCL

struct NcclRankComm {
    ncclComm_t comm = nullptr;
    int device = -1;
    int world_size = 0;
    int rank = 0;
};

struct NcclCommCache {
    struct Entry {
        std::vector<int> devices;
        std::vector<ncclComm_t> comms;
    };

    std::mutex mu;
    std::vector<Entry> entries;

    ~NcclCommCache() {
        for (auto &e : entries) {
            for (ncclComm_t c : e.comms) {
                if (c) ncclCommDestroy(c);
            }
        }
    }

    int get_or_init(const std::vector<int> &devs, std::vector<ncclComm_t> &out) {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto &e : entries) {
            if (e.devices == devs) {
                out = e.comms;
                return HE_OK;
            }
        }
        Entry entry;
        entry.devices = devs;
        entry.comms.assign(devs.size(), nullptr);
        ncclUniqueId uid{};
        if (ncclGetUniqueId(&uid) != ncclSuccess) return HE_DEVICE;
        if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
        bool ok = true;
        const int nranks = static_cast<int>(devs.size());
        for (int r = 0; r < nranks; ++r) {
            if (cudaSetDevice(devs[static_cast<size_t>(r)]) != cudaSuccess ||
                ncclCommInitRank(&entry.comms[static_cast<size_t>(r)], nranks, uid, r) != ncclSuccess) {
                ok = false;
                break;
            }
        }
        const ncclResult_t end_rc = ncclGroupEnd();
        if (!ok || end_rc != ncclSuccess) {
            for (ncclComm_t c : entry.comms) {
                if (c) ncclCommDestroy(c);
            }
            return HE_DEVICE;
        }
        out = entry.comms;
        entries.push_back(std::move(entry));
        return HE_OK;
    }
};

inline NcclCommCache &nccl_cache() {
    static NcclCommCache cache;
    return cache;
}

inline bool nccl_dtype_for(uint32_t dtype, ncclDataType_t &out) {
    switch (dtype) {
    case HE_DTYPE_F32: out = ncclFloat32; return true;
    case HE_DTYPE_F64: out = ncclFloat64; return true;
    case HE_DTYPE_F16: out = ncclFloat16; return true;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21000
    case HE_DTYPE_BF16: out = ncclBfloat16; return true;
#endif
    case HE_DTYPE_I32: out = ncclInt32; return true;
    case HE_DTYPE_I64: out = ncclInt64; return true;
    case HE_DTYPE_U32: out = ncclUint32; return true;
    case HE_DTYPE_U64: out = ncclUint64; return true;
    case HE_DTYPE_I8: out = ncclInt8; return true;
    case HE_DTYPE_U8:
    case HE_DTYPE_BOOL: out = ncclUint8; return true;
    default: return false;
    }
}

inline bool nccl_redop_for(uint32_t op, ncclRedOp_t &out) {
    switch (op) {
    case HE_REDUCE_OP_SUM: out = ncclSum; return true;
    case HE_REDUCE_OP_MEAN: out = ncclAvg; return true;
    case HE_REDUCE_OP_MAX: out = ncclMax; return true;
    case HE_REDUCE_OP_MIN: out = ncclMin; return true;
    default: return false;
    }
}

inline int nccl_unique_id(uint8_t *id_out, size_t *len_inout) {
    if (!id_out || !len_inout || *len_inout < sizeof(ncclUniqueId)) return HE_INVALID;
    ncclUniqueId uid{};
    if (ncclGetUniqueId(&uid) != ncclSuccess) return HE_DEVICE;
    std::memcpy(id_out, &uid, sizeof(ncclUniqueId));
    *len_inout = sizeof(ncclUniqueId);
    return HE_OK;
}

template <class CudaRuntime>
inline int nccl_comm_init_rank(CudaRuntime *rt, int32_t world_size, int32_t rank,
                               const uint8_t *unique_id, size_t id_len, void **comm_out) {
    if (!rt || !unique_id || id_len != sizeof(ncclUniqueId) || !comm_out) return HE_INVALID;
    if (cudaSetDevice(rt->device) != cudaSuccess) return HE_DEVICE;
    ncclUniqueId uid{};
    std::memcpy(&uid, unique_id, sizeof(ncclUniqueId));
    auto *rc = new (std::nothrow) NcclRankComm{};
    if (!rc) return HE_ALLOC;
    if (ncclCommInitRank(&rc->comm, world_size, uid, rank) != ncclSuccess) {
        delete rc;
        return HE_DEVICE;
    }
    rc->device = rt->device;
    rc->world_size = world_size;
    rc->rank = rank;
    *comm_out = rc;
    return HE_OK;
}

inline int nccl_comm_destroy(void *comm) {
    auto *rc = static_cast<NcclRankComm *>(comm);
    if (!rc) return HE_OK;
    int status_out = HE_OK;
    if (rc->device >= 0) (void)cudaSetDevice(rc->device);
    if (rc->comm && ncclCommDestroy(rc->comm) != ncclSuccess) status_out = HE_DEVICE;
    delete rc;
    return status_out;
}

template <class CudaRuntime>
inline int nccl_resolve_local_comms(CudaRuntime **runtimes, size_t world_size,
                                    std::vector<ncclComm_t> &comms) {
    std::vector<int> devs(world_size);
    for (size_t r = 0; r < world_size; ++r) {
        devs[r] = runtimes[r]->device;
        for (size_t p = 0; p < r; ++p) {
            if (devs[p] == devs[r]) return HE_UNSUPPORTED;
        }
    }
    return nccl_cache().get_or_init(devs, comms);
}

// Legacy ABI v3 single-slot mean AllReduce (now runs overlapped on dedicated comm_stream).
template <class CudaRuntime>
inline int nccl_allreduce_mean(CudaRuntime **runtimes, float **buffers,
                               size_t world_size, uint64_t count) {
    if (world_size <= 1) return HE_OK;
    std::vector<ncclComm_t> comms;
    const int init_rc = nccl_resolve_local_comms(runtimes, world_size, comms);
    if (init_rc != HE_OK) return init_rc;

    for (size_t r = 0; r < world_size; ++r) {
        const int brc = runtimes[r]->begin_comm();
        if (brc != HE_OK) return brc;
    }
    if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (cudaSetDevice(runtimes[r]->device) != cudaSuccess ||
            ncclAllReduce(buffers[r], buffers[r], static_cast<size_t>(count),
                          ncclFloat, ncclAvg, comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
            ncclGroupEnd();
            return HE_DEVICE;
        }
    }
    if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        const int erc = runtimes[r]->end_comm();
        if (erc != HE_OK) return erc;
    }
    return HE_OK;
}

// ABI v4 bucketed overlapped AllReduce (multi-node `comm` or local multi-GPU `comm == nullptr`).
template <class CudaRuntime>
inline int nccl_collective_allreduce(void *comm, CudaRuntime **runtimes, void *const *buffers,
                                     const uint64_t *counts, const uint32_t *dtypes,
                                     size_t world_size, size_t slot_count, uint32_t reduce_op) {
    ncclRedOp_t redop = ncclSum;
    if (!nccl_redop_for(reduce_op, redop)) return HE_INVALID;

    std::vector<ncclDataType_t> nccl_dts(slot_count);
    for (size_t s = 0; s < slot_count; ++s) {
        if (!nccl_dtype_for(dtypes[s], nccl_dts[s])) return HE_UNSUPPORTED;
    }

    if (comm != nullptr) {
        auto *rc = static_cast<NcclRankComm *>(comm);
        CudaRuntime *rt = runtimes[0];
        if (rc->device != rt->device) return HE_INVALID;
        if (rt->begin_comm() != HE_OK) return HE_DEVICE;
        if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
        for (size_t s = 0; s < slot_count; ++s) {
            if (ncclAllReduce(buffers[s], buffers[s], static_cast<size_t>(counts[s]),
                              nccl_dts[s], redop, rc->comm, rt->comm_stream) != ncclSuccess) {
                ncclGroupEnd();
                return HE_DEVICE;
            }
        }
        if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
        return rt->end_comm();
    }

    if (world_size <= 1) return HE_OK;
    std::vector<ncclComm_t> comms;
    const int init_rc = nccl_resolve_local_comms(runtimes, world_size, comms);
    if (init_rc != HE_OK) return init_rc;

    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->begin_comm() != HE_OK) return HE_DEVICE;
    }
    if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
    for (size_t s = 0; s < slot_count; ++s) {
        for (size_t r = 0; r < world_size; ++r) {
            if (cudaSetDevice(runtimes[r]->device) != cudaSuccess ||
                ncclAllReduce(buffers[r * slot_count + s], buffers[r * slot_count + s],
                              static_cast<size_t>(counts[s]), nccl_dts[s], redop,
                              comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
                ncclGroupEnd();
                return HE_DEVICE;
            }
        }
    }
    if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->end_comm() != HE_OK) return HE_DEVICE;
    }
    return HE_OK;
}

template <class CudaRuntime>
inline int nccl_collective_broadcast(void *comm, CudaRuntime **runtimes, void **buffers,
                                     size_t world_size, uint64_t count,
                                     uint32_t dtype, int32_t root) {
    ncclDataType_t dt = ncclFloat32;
    if (!nccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;

    if (comm != nullptr) {
        auto *rc = static_cast<NcclRankComm *>(comm);
        if (root < 0 || root >= rc->world_size) return HE_INVALID;
        CudaRuntime *rt = runtimes[0];
        if (rc->device != rt->device) return HE_INVALID;
        if (rt->begin_comm() != HE_OK) return HE_DEVICE;
        if (ncclBroadcast(buffers[0], buffers[0], static_cast<size_t>(count),
                          dt, root, rc->comm, rt->comm_stream) != ncclSuccess) {
            return HE_DEVICE;
        }
        return rt->end_comm();
    }

    if (world_size <= 1) return HE_OK;
    std::vector<ncclComm_t> comms;
    const int init_rc = nccl_resolve_local_comms(runtimes, world_size, comms);
    if (init_rc != HE_OK) return init_rc;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->begin_comm() != HE_OK) return HE_DEVICE;
    }
    if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (cudaSetDevice(runtimes[r]->device) != cudaSuccess ||
            ncclBroadcast(buffers[r], buffers[r], static_cast<size_t>(count),
                          dt, root, comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
            ncclGroupEnd();
            return HE_DEVICE;
        }
    }
    if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->end_comm() != HE_OK) return HE_DEVICE;
    }
    return HE_OK;
}

template <class CudaRuntime>
inline int nccl_collective_allgather(void *comm, CudaRuntime **runtimes, void *const *send_bufs,
                                     void **recv_bufs, size_t world_size,
                                     uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
    ncclDataType_t dt = ncclFloat32;
    if (!nccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;

    if (comm != nullptr) {
        auto *rc = static_cast<NcclRankComm *>(comm);
        if (recv_count != send_count * static_cast<uint64_t>(rc->world_size)) return HE_INVALID;
        CudaRuntime *rt = runtimes[0];
        if (rc->device != rt->device) return HE_INVALID;
        if (rt->begin_comm() != HE_OK) return HE_DEVICE;
        if (ncclAllGather(send_bufs[0], recv_bufs[0], static_cast<size_t>(send_count),
                          dt, rc->comm, rt->comm_stream) != ncclSuccess) {
            return HE_DEVICE;
        }
        return rt->end_comm();
    }

    std::vector<ncclComm_t> comms;
    const int init_rc = nccl_resolve_local_comms(runtimes, world_size, comms);
    if (init_rc != HE_OK) return init_rc;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->begin_comm() != HE_OK) return HE_DEVICE;
    }
    if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (cudaSetDevice(runtimes[r]->device) != cudaSuccess ||
            ncclAllGather(send_bufs[r], recv_bufs[r], static_cast<size_t>(send_count),
                          dt, comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
            ncclGroupEnd();
            return HE_DEVICE;
        }
    }
    if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->end_comm() != HE_OK) return HE_DEVICE;
    }
    return HE_OK;
}

template <class CudaRuntime>
inline int nccl_collective_reduce_scatter(void *comm, CudaRuntime **runtimes,
                                          void *const *send_bufs, void **recv_bufs,
                                          size_t world_size, uint64_t send_count,
                                          uint64_t recv_count, uint32_t dtype, uint32_t reduce_op) {
    ncclDataType_t dt = ncclFloat32;
    ncclRedOp_t redop = ncclSum;
    if (!nccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;
    if (!nccl_redop_for(reduce_op, redop)) return HE_INVALID;

    if (comm != nullptr) {
        auto *rc = static_cast<NcclRankComm *>(comm);
        if (send_count != recv_count * static_cast<uint64_t>(rc->world_size)) return HE_INVALID;
        CudaRuntime *rt = runtimes[0];
        if (rc->device != rt->device) return HE_INVALID;
        if (rt->begin_comm() != HE_OK) return HE_DEVICE;
        if (ncclReduceScatter(send_bufs[0], recv_bufs[0], static_cast<size_t>(recv_count),
                              dt, redop, rc->comm, rt->comm_stream) != ncclSuccess) {
            return HE_DEVICE;
        }
        return rt->end_comm();
    }

    std::vector<ncclComm_t> comms;
    const int init_rc = nccl_resolve_local_comms(runtimes, world_size, comms);
    if (init_rc != HE_OK) return init_rc;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->begin_comm() != HE_OK) return HE_DEVICE;
    }
    if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (cudaSetDevice(runtimes[r]->device) != cudaSuccess ||
            ncclReduceScatter(send_bufs[r], recv_bufs[r], static_cast<size_t>(recv_count),
                              dt, redop, comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
            ncclGroupEnd();
            return HE_DEVICE;
        }
    }
    if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->end_comm() != HE_OK) return HE_DEVICE;
    }
    return HE_OK;
}

// Grouped AllToAll implemented via ncclGroupStart + ncclSend / ncclRecv across all peers.
template <class CudaRuntime>
inline int nccl_collective_alltoall(void *comm, CudaRuntime **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t total_count, uint32_t dtype) {
    ncclDataType_t dt = ncclFloat32;
    if (!nccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;

    if (comm != nullptr) {
        auto *rc = static_cast<NcclRankComm *>(comm);
        const uint64_t ws = static_cast<uint64_t>(rc->world_size);
        if ((total_count % ws) != 0) return HE_INVALID;
        const uint64_t chunk_elems = total_count / ws;
        uint64_t chunk_bytes = 0;
        if (!dtype_byte_size(dtype, chunk_elems, chunk_bytes)) return HE_INVALID;
        CudaRuntime *rt = runtimes[0];
        if (rc->device != rt->device) return HE_INVALID;
        if (rt->begin_comm() != HE_OK) return HE_DEVICE;
        const auto *sbase = static_cast<const uint8_t *>(send_bufs[0]);
        auto *rbase = static_cast<uint8_t *>(recv_bufs[0]);
        if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
        for (int p = 0; p < rc->world_size; ++p) {
            const size_t off = static_cast<size_t>(p) * static_cast<size_t>(chunk_bytes);
            if (ncclSend(sbase + off, static_cast<size_t>(chunk_elems), dt, p,
                         rc->comm, rt->comm_stream) != ncclSuccess ||
                ncclRecv(rbase + off, static_cast<size_t>(chunk_elems), dt, p,
                         rc->comm, rt->comm_stream) != ncclSuccess) {
                ncclGroupEnd();
                return HE_DEVICE;
            }
        }
        if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
        return rt->end_comm();
    }

    const uint64_t chunk_elems = total_count / static_cast<uint64_t>(world_size);
    uint64_t chunk_bytes = 0;
    if (!dtype_byte_size(dtype, chunk_elems, chunk_bytes)) return HE_INVALID;
    std::vector<ncclComm_t> comms;
    const int init_rc = nccl_resolve_local_comms(runtimes, world_size, comms);
    if (init_rc != HE_OK) return init_rc;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->begin_comm() != HE_OK) return HE_DEVICE;
    }
    if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (cudaSetDevice(runtimes[r]->device) != cudaSuccess) {
            ncclGroupEnd();
            return HE_DEVICE;
        }
        const auto *sbase = static_cast<const uint8_t *>(send_bufs[r]);
        auto *rbase = static_cast<uint8_t *>(recv_bufs[r]);
        for (size_t p = 0; p < world_size; ++p) {
            const size_t off = p * static_cast<size_t>(chunk_bytes);
            if (ncclSend(sbase + off, static_cast<size_t>(chunk_elems), dt, static_cast<int>(p),
                         comms[r], runtimes[r]->comm_stream) != ncclSuccess ||
                ncclRecv(rbase + off, static_cast<size_t>(chunk_elems), dt, static_cast<int>(p),
                         comms[r], runtimes[r]->comm_stream) != ncclSuccess) {
                ncclGroupEnd();
                return HE_DEVICE;
            }
        }
    }
    if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (runtimes[r]->end_comm() != HE_OK) return HE_DEVICE;
    }
    return HE_OK;
}

template <class CudaRuntime>
inline int nccl_p2p_send(CudaRuntime *rt, void *comm, const void *buf,
                         uint64_t count, uint32_t dtype, int32_t peer_rank) {
    auto *rc = static_cast<NcclRankComm *>(comm);
    ncclDataType_t dt = ncclFloat32;
    if (!rt || !rc || rc->device != rt->device || peer_rank < 0 || peer_rank >= rc->world_size) {
        return HE_INVALID;
    }
    if (!nccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;
    if (rt->begin_comm() != HE_OK) return HE_DEVICE;
    if (ncclSend(buf, static_cast<size_t>(count), dt, peer_rank,
                 rc->comm, rt->comm_stream) != ncclSuccess) {
        return HE_DEVICE;
    }
    return rt->end_comm();
}

template <class CudaRuntime>
inline int nccl_p2p_recv(CudaRuntime *rt, void *comm, void *buf,
                         uint64_t count, uint32_t dtype, int32_t peer_rank) {
    auto *rc = static_cast<NcclRankComm *>(comm);
    ncclDataType_t dt = ncclFloat32;
    if (!rt || !rc || rc->device != rt->device || peer_rank < 0 || peer_rank >= rc->world_size) {
        return HE_INVALID;
    }
    if (!nccl_dtype_for(dtype, dt)) return HE_UNSUPPORTED;
    if (rt->begin_comm() != HE_OK) return HE_DEVICE;
    if (ncclRecv(buf, static_cast<size_t>(count), dt, peer_rank,
                 rc->comm, rt->comm_stream) != ncclSuccess) {
        return HE_DEVICE;
    }
    return rt->end_comm();
}

#else

inline int nccl_unique_id(uint8_t *, size_t *) { return HE_UNSUPPORTED; }

template <class CudaRuntime>
inline int nccl_comm_init_rank(CudaRuntime *, int32_t, int32_t, const uint8_t *, size_t, void **) {
    return HE_UNSUPPORTED;
}

inline int nccl_comm_destroy(void *) { return HE_UNSUPPORTED; }

template <class CudaRuntime>
inline int nccl_allreduce_mean(CudaRuntime **, float **, size_t, uint64_t) {
    return HE_UNSUPPORTED;
}

template <class CudaRuntime>
inline int nccl_collective_allreduce(void *, CudaRuntime **, void *const *, const uint64_t *,
                                     const uint32_t *, size_t, size_t, uint32_t) {
    return HE_UNSUPPORTED;
}

template <class CudaRuntime>
inline int nccl_collective_broadcast(void *, CudaRuntime **, void **, size_t, uint64_t,
                                     uint32_t, int32_t) {
    return HE_UNSUPPORTED;
}

template <class CudaRuntime>
inline int nccl_collective_allgather(void *, CudaRuntime **, void *const *, void **, size_t,
                                     uint64_t, uint64_t, uint32_t) {
    return HE_UNSUPPORTED;
}

template <class CudaRuntime>
inline int nccl_collective_reduce_scatter(void *, CudaRuntime **, void *const *, void **, size_t,
                                          uint64_t, uint64_t, uint32_t, uint32_t) {
    return HE_UNSUPPORTED;
}

template <class CudaRuntime>
inline int nccl_collective_alltoall(void *, CudaRuntime **, void *const *, void **, size_t,
                                    uint64_t, uint32_t) {
    return HE_UNSUPPORTED;
}

template <class CudaRuntime>
inline int nccl_p2p_send(CudaRuntime *, void *, const void *, uint64_t, uint32_t, int32_t) {
    return HE_UNSUPPORTED;
}

template <class CudaRuntime>
inline int nccl_p2p_recv(CudaRuntime *, void *, void *, uint64_t, uint32_t, int32_t) {
    return HE_UNSUPPORTED;
}

#endif

} // namespace heme
