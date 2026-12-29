// Multi-stream fork-join DAG scheduler for fused CUDA tasks.
#pragma once

#include "fusion/state.cuh"
#include <vector>

namespace heme {

template <unsigned NumStreams, class GetEvent>
inline int dispatch_dag(const std::vector<FusedTask> &tasks, uint64_t slot_count,
                        cudaStream_t primary, const cudaStream_t *side_streams,
                        GetEvent &&get_event) {
    const size_t n = tasks.size();
    if (n == 0) return HE_OK;

    std::vector<int> prod_task(slot_count, -1);
    std::vector<uint32_t> level(n, 0);
    uint32_t max_level = 0;
    for (size_t k = 0; k < n; ++k) {
        uint32_t lv = 0;
        for (uint64_t r : tasks[k].reads) {
            if (prod_task[r] >= 0) {
                const uint32_t cand = level[prod_task[r]] + 1;
                if (cand > lv) lv = cand;
            }
        }
        level[k] = lv;
        if (lv > max_level) max_level = lv;
        for (uint64_t w : tasks[k].writes) prod_task[w] = static_cast<int>(k);
    }

    std::vector<uint32_t> level_width(max_level + 1, 0);
    bool has_parallel = false;
    for (size_t k = 0; k < n; ++k) {
        if (!tasks[k].stream0_only && ++level_width[level[k]] >= 2) has_parallel = true;
    }

    if (!has_parallel) {
        for (size_t k = 0; k < n; ++k) HE_TRY(tasks[k].run(primary, 0));
        return HE_OK;
    }

    // Assign streams keeping single-producer chains on the same stream to minimize events.
    std::vector<uint8_t> task_stream(n, 0);
    std::vector<uint32_t> level_rr(max_level + 1, 0);
    std::vector<uint8_t> stream_claimed_at_level((max_level + 1) * NumStreams, 0);
    bool used_side[NumStreams]{};
    for (size_t k = 0; k < n; ++k) {
        const uint32_t lv = level[k];
        if (tasks[k].stream0_only) {
            task_stream[k] = 0;
            continue;
        }
        int preferred = -1;
        if (level_width[lv] == 1) {
            preferred = 0;
        } else {
            for (uint64_t r : tasks[k].reads) {
                const int p = prod_task[r];
                if (p >= 0 && level[p] + 1 == lv) {
                    const uint8_t ps = task_stream[p];
                    if (!stream_claimed_at_level[lv * NumStreams + ps]) {
                        preferred = ps;
                        break;
                    }
                }
            }
        }
        uint8_t st_idx = 0;
        if (preferred >= 0) {
            st_idx = static_cast<uint8_t>(preferred);
        } else {
            st_idx = static_cast<uint8_t>((level_rr[lv]++) % NumStreams);
            while (stream_claimed_at_level[lv * NumStreams + st_idx] &&
                   level_rr[lv] <= NumStreams) {
                st_idx = static_cast<uint8_t>((level_rr[lv]++) % NumStreams);
            }
        }
        stream_claimed_at_level[lv * NumStreams + st_idx] = 1;
        task_stream[k] = st_idx;
        if (st_idx > 0) used_side[st_idx] = true;
    }

    std::vector<uint8_t> needs_event(n, 0);
    for (size_t k = 0; k < n; ++k) {
        for (uint64_t r : tasks[k].reads) {
            const int p = prod_task[r];
            if (p >= 0 && task_stream[p] != task_stream[k]) needs_event[p] = 1;
        }
    }

    cudaStream_t streams[NumStreams];
    streams[0] = primary;
    for (unsigned s = 1; s < NumStreams; ++s) streams[s] = side_streams[s - 1];

    size_t ev_cursor = 0;
    int ev_err = HE_OK;
    cudaEvent_t start_ev = get_event(ev_cursor++, ev_err);
    if (ev_err != HE_OK) return ev_err;
    HE_TRY(status(cudaEventRecord(start_ev, primary)));
    for (unsigned s = 1; s < NumStreams; ++s) {
        if (used_side[s]) HE_TRY(status(cudaStreamWaitEvent(streams[s], start_ev, 0)));
    }

    std::vector<cudaEvent_t> task_ev(n, nullptr);
    int run_err = HE_OK;
    for (size_t k = 0; k < n; ++k) {
        const uint8_t dst_st = task_stream[k];
        for (uint64_t r : tasks[k].reads) {
            const int p = prod_task[r];
            if (p >= 0 && task_stream[p] != dst_st && task_ev[p]) {
                run_err = status(cudaStreamWaitEvent(streams[dst_st], task_ev[p], 0));
                if (run_err != HE_OK) break;
            }
        }
        if (run_err != HE_OK) break;
        run_err = tasks[k].run(streams[dst_st], dst_st);
        if (run_err != HE_OK) break;
        if (needs_event[k]) {
            cudaEvent_t ev = get_event(ev_cursor++, ev_err);
            if (ev_err != HE_OK) {
                run_err = ev_err;
                break;
            }
            run_err = status(cudaEventRecord(ev, streams[dst_st]));
            if (run_err != HE_OK) break;
            task_ev[k] = ev;
        }
    }

    for (unsigned s = 1; s < NumStreams; ++s) {
        if (!used_side[s]) continue;
        cudaEvent_t join_ev = get_event(ev_cursor++, ev_err);
        if (ev_err != HE_OK) return run_err != HE_OK ? run_err : ev_err;
        const int rec_rc = status(cudaEventRecord(join_ev, streams[s]));
        const int wait_rc = rec_rc == HE_OK ? status(cudaStreamWaitEvent(primary, join_ev, 0)) : rec_rc;
        if (run_err == HE_OK && wait_rc != HE_OK) run_err = wait_rc;
    }
    return run_err;
}

} // namespace heme
