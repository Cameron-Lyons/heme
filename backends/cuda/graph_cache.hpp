// Per-key CUDA Graph warm-up, thread-local capture, and replay cache.
#pragma once

#include "../common/engine.hpp"
#include "launch.cuh"

namespace heme {

// Caches captured CUDA Graphs per (prefix/objective, buffer-swap phase, mode).
// First execution warms the stream; second execution attempts capture and falls
// back to eager replay permanently if capture is unsupported for that key.
class GraphCache {
    static constexpr size_t max_entries = 16;

    enum State : uint8_t {
        Warmed = 1,
        Captured = 2,
        Disabled = 3
    };

    struct Entry {
        ReplayKey key{};
        cudaGraphExec_t exec = nullptr;
        uint8_t state = 0;
    };

    Entry entries[max_entries]{};
    size_t count = 0;

public:
    void destroy() {
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].exec) {
                cudaGraphExecDestroy(entries[i].exec);
                entries[i].exec = nullptr;
            }
        }
        count = 0;
    }

    template <class Fn>
    int replay(cudaStream_t stream, ReplayKey key, Fn &&fn) {
        Entry *entry = nullptr;
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].key == key) {
                entry = &entries[i];
                break;
            }
        }
        if (!entry) {
            HE_TRY(fn());
            if (count < max_entries) {
                entries[count++] = Entry{key, nullptr, Warmed};
            }
            return HE_OK;
        }
        if (entry->state == Captured) {
            return status(cudaGraphLaunch(entry->exec, stream));
        }
        if (entry->state == Disabled) {
            return fn();
        }
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cudaGetLastError();
            entry->state = Disabled;
            return fn();
        }
        const int rc = fn();
        cudaGraph_t graph = nullptr;
        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (rc != HE_OK || end_err != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            cudaGetLastError();
            entry->state = Disabled;
            return fn();
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || !exec) {
            cudaGetLastError();
            entry->state = Disabled;
            return fn();
        }
        entry->exec = exec;
        entry->state = Captured;
        return status(cudaGraphLaunch(entry->exec, stream));
    }
};

} // namespace heme
