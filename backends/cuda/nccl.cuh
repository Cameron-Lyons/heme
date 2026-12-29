// Optional NCCL device-to-device AllReduce hook (`-DHEME_USE_NCCL`).
// Falls back cleanly to `HE_UNSUPPORTED` (triggering host binary-tree AllReduce) when
// built without NCCL or when multiple sessions share the same physical device ordinal.
#pragma once

#include "../../cuda/api.h"
#include <cstddef>
#include <cstdint>

#ifdef HEME_USE_NCCL
#include <algorithm>
#include <cuda_runtime.h>
#include <mutex>
#include <nccl.h>
#include <vector>
#endif

namespace heme {

#ifdef HEME_USE_NCCL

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
        const ncclResult_t rc =
            ncclCommInitAll(entry.comms.data(), static_cast<int>(devs.size()), entry.devices.data());
        if (rc != ncclSuccess) return HE_DEVICE;
        out = entry.comms;
        entries.push_back(std::move(entry));
        return HE_OK;
    }
};

inline NcclCommCache &nccl_cache() {
    static NcclCommCache cache;
    return cache;
}

template <class CudaRuntime>
inline int nccl_allreduce_mean(CudaRuntime **runtimes, float **buffers,
                               size_t world_size, uint64_t count) {
    if (world_size <= 1) return HE_OK;
    std::vector<int> devs(world_size);
    for (size_t r = 0; r < world_size; ++r) devs[r] = runtimes[r]->device;
    // NCCL communicators require distinct CUDA devices per rank within one process.
    for (size_t i = 0; i < world_size; ++i) {
        for (size_t j = i + 1; j < world_size; ++j) {
            if (devs[i] == devs[j]) return HE_UNSUPPORTED;
        }
    }
    std::vector<ncclComm_t> comms;
    const int init_rc = nccl_cache().get_or_init(devs, comms);
    if (init_rc != HE_OK) return init_rc;

    if (ncclGroupStart() != ncclSuccess) return HE_DEVICE;
    for (size_t r = 0; r < world_size; ++r) {
        if (cudaSetDevice(runtimes[r]->device) != cudaSuccess) {
            ncclGroupEnd();
            return HE_DEVICE;
        }
        const ncclResult_t rc = ncclAllReduce(
            buffers[r], buffers[r], static_cast<size_t>(count),
            ncclFloat, ncclAvg, comms[r], runtimes[r]->stream);
        if (rc != ncclSuccess) {
            ncclGroupEnd();
            return HE_DEVICE;
        }
    }
    if (ncclGroupEnd() != ncclSuccess) return HE_DEVICE;

    for (size_t r = 0; r < world_size; ++r) {
        if (cudaSetDevice(runtimes[r]->device) != cudaSuccess) return HE_DEVICE;
        if (cudaStreamSynchronize(runtimes[r]->stream) != cudaSuccess) return HE_DEVICE;
    }
    return HE_OK;
}

#else

template <class CudaRuntime>
inline int nccl_allreduce_mean(CudaRuntime **, float **, size_t, uint64_t) {
    return HE_UNSUPPORTED;
}

#endif

} // namespace heme
