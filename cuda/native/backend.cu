#include "engine.hpp"
#include "fusion.cuh"
#include "gemm.hpp"
#include "gemm_lt.cuh"
#include "graph_cache.hpp"

namespace heme {

struct Cuda {
    static constexpr unsigned num_streams = 4;
    static constexpr uint32_t max_mlp2_parts = 48;

    struct ForwardMask {
        uint64_t count = 0;
        uint8_t phase = 0;
        std::vector<uint8_t> elided;
    };

    int device = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t side_streams[num_streams - 1]{};
    std::vector<cudaEvent_t> event_pool;
    cublasHandle_t blas = nullptr;
    CublasLtEngine lt{};
    int *invalid = nullptr;
    int *mlp2_done = nullptr;
    double *reduce_scratch = nullptr;
    float *mlp2_scratch = nullptr;
    size_t mlp2_scratch_floats = 0;
    HostValidation *host_val = nullptr;
    HostValidation *dev_val = nullptr;
    bool mapped_val = false;
    GraphCache graph_cache{};
    std::vector<ForwardMask> forward_masks;

    // --- Device, stream and memory lifecycle ---

    int activate() { return status(cudaSetDevice(device)); }

    int init(int32_t ordinal) {
        int devices = 0;
        HE_TRY(status(cudaGetDeviceCount(&devices)));
        if (ordinal < 0 || ordinal >= devices) return HE_DEVICE;
        device = ordinal;
        HE_TRY(activate());
        HE_TRY(status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)));
        for (unsigned s = 0; s < num_streams - 1; ++s) {
            HE_TRY(status(cudaStreamCreateWithFlags(&side_streams[s], cudaStreamNonBlocking)));
        }
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
            cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
            return HE_BLAS;
        HE_TRY(lt.init());
        HE_TRY(status(cudaMalloc(&invalid, sizeof(*invalid))));
        HE_TRY(status(cudaMalloc(&mlp2_done, sizeof(*mlp2_done))));
        HE_TRY(status(cudaMemset(mlp2_done, 0, sizeof(*mlp2_done))));
        HE_TRY(status(cudaMalloc(&reduce_scratch,
                                 size_t(max_reduce_rows) * max_reduce_parts * sizeof(double))));

        int can_map = 0;
        if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device) == cudaSuccess &&
            can_map != 0 &&
            cudaHostAlloc(&host_val, sizeof(*host_val), cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&dev_val, host_val, 0) == cudaSuccess) {
            mapped_val = true;
            return HE_OK;
        }
        if (host_val) {
            cudaFreeHost(host_val);
            host_val = nullptr;
        }
        dev_val = nullptr;
        mapped_val = false;
        HE_TRY(status(cudaMalloc(&dev_val, sizeof(*dev_val))));
        return status(cudaHostAlloc(&host_val, sizeof(*host_val), cudaHostAllocDefault));
    }

    ~Cuda() {
        if (stream) cudaStreamSynchronize(stream);
        graph_cache.destroy();
        for (cudaEvent_t ev : event_pool) cudaEventDestroy(ev);
        if (mlp2_scratch) cudaFree(mlp2_scratch);
        if (dev_val && !mapped_val) cudaFree(dev_val);
        if (host_val) cudaFreeHost(host_val);
        if (reduce_scratch) cudaFree(reduce_scratch);
        if (mlp2_done) cudaFree(mlp2_done);
        if (invalid) cudaFree(invalid);
        lt.destroy();
        if (blas) cublasDestroy(blas);
        for (unsigned s = 0; s < num_streams - 1; ++s) {
            if (side_streams[s]) cudaStreamDestroy(side_streams[s]);
        }
        if (stream) cudaStreamDestroy(stream);
    }

    int ensure_mlp2_scratch(size_t needed_floats) {
        if (mlp2_scratch_floats >= needed_floats) return HE_OK;
        if (mlp2_scratch) {
            cudaFree(mlp2_scratch);
            mlp2_scratch = nullptr;
            mlp2_scratch_floats = 0;
        }
        HE_TRY(status(cudaMalloc(&mlp2_scratch, needed_floats * sizeof(float))));
        mlp2_scratch_floats = needed_floats;
        return HE_OK;
    }

    cudaEvent_t get_event(size_t idx, int &err) {
        while (event_pool.size() <= idx) {
            cudaEvent_t ev = nullptr;
            err = status(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            if (err != HE_OK) return nullptr;
            event_pool.push_back(ev);
        }
        return event_pool[idx];
    }

    int sync() { return status(cudaStreamSynchronize(stream)); }
    int allocate(float **ptr, size_t n) { return status(cudaMalloc(ptr, n * sizeof(float))); }
    void release(float *ptr) { cudaFree(ptr); }

    int write(float *dst, const float *src, size_t n) {
        HE_TRY(status(cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyHostToDevice, stream)));
        return sync();
    }

    int read(const float *src, float *dst, size_t n) {
        HE_TRY(status(cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost, stream)));
        return sync();
    }

    template <class Fn>
    int replay(ReplayKey key, Fn &&fn) {
        return graph_cache.replay(stream, key, std::forward<Fn>(fn));
    }

    // --- Device-side finiteness validation ---

    int begin_validation() { return status(cudaMemsetAsync(invalid, 0, sizeof(*invalid), stream)); }

    int check_on(cudaStream_t st, const float *data, uint64_t n) {
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        finite_kernel<<<blocks, block_size, 0, st>>>(data, n, invalid);
        return status(cudaGetLastError());
    }

    int stage_validation(const float *objective) {
        pack_validation_kernel<<<1, 1, 0, stream>>>(invalid, objective, dev_val);
        HE_TRY(status(cudaGetLastError()));
        if (mapped_val) return HE_OK;
        return status(cudaMemcpyAsync(host_val, dev_val, sizeof(HostValidation),
                                      cudaMemcpyDeviceToHost, stream));
    }

    int finish_validation(float *loss) {
        HE_TRY(sync());
        *loss = host_val->loss;
        return host_val->failed ? HE_NONFINITE : HE_OK;
    }

    // --- Single-operation dispatch ---

    void launch_flat(cudaStream_t st, uint64_t op, uint64_t count, FlatMode mode,
                     const float *a, const float *b, float *out) {
        const uint64_t work = count >= 4 ? (count >> 2) : count;
        const unsigned blocks = grid_size((work + block_size - 1) / block_size);
        flat_map_kernel<<<blocks, block_size, 0, st>>>(op, count, mode, a, b, out);
    }

    void launch_broadcast2d(cudaStream_t st, const HemeSpec &s, bool col_bcast,
                            const float *a, const float *b, float *out) {
        const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
        dim3 grid, block;
        make_grid2d(rows, quads, grid, block, col_bcast ? 1 : 4);
        broadcast2d_vec4_kernel<<<grid, block, 0, st>>>(s.op, rows, quads, col_bcast, a, b, out);
    }

    bool try_transpose(cudaStream_t st, const HemeSpec &s, const float *a, float *out) {
        uint64_t batches = 0, dst_rows = 0, dst_cols = 0;
        if (!match_transpose_spec(s, batches, dst_rows, dst_cols)) return false;
        const uint64_t gx = (dst_rows + 31) / 32;
        const uint64_t gy = (dst_cols + 31) / 32;
        if (gx > 65535 || gy > 65535) return false;
        const dim3 block(32, 8);
        const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), grid_size(batches));
        transpose_kernel<<<grid, block, 0, st>>>(batches, dst_rows, dst_cols, a, out);
        return true;
    }

    bool uses_reduce_scratch(const HemeSpec &s) const {
        return (s.op == HE_SUM || s.op == HE_MEAN) &&
               s.inner == 1 && s.count <= max_reduce_rows && s.cols >= 8192;
    }

    int launch_reduce(cudaStream_t st, const HemeSpec &s, const float *a, float *out) {
        const uint64_t rows = s.count, cols = s.cols, inner = s.inner;
        if (inner == 1 && rows <= max_reduce_rows && cols >= 8192) {
            uint64_t parts = (cols + 2047) / 2048;
            if (parts > max_reduce_parts) parts = max_reduce_parts;
            reduce_part_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)),
                                 block_size, 0, st>>>(a, reduce_scratch, cols, parts);
            HE_TRY(status(cudaGetLastError()));
            reduce_finish_kernel<<<static_cast<unsigned>(rows), block_size, 0, st>>>(
                reduce_scratch, out, parts, cols, s.op == HE_MEAN);
        } else if (inner == 1 && (cols & 3) == 0 && aligned16(a) && rows >= 256 && cols <= 4096) {
            const dim3 block(warp_size, 4);
            const unsigned grid = grid_size((rows + 3) / 4);
            reduce_warp_vec4_kernel<<<grid, block, 0, st>>>(
                rows, cols >> 2, s.op == HE_MEAN, a, out);
        } else if (inner >= 4 && (inner & 3) == 0 && aligned16(a) && aligned16(out)) {
            const uint64_t outer_count = rows / inner;
            launch_reduce_strided_vec4(st, outer_count, cols, inner >> 2, s.op == HE_MEAN, a, out);
        } else if (inner >= 16) {
            const uint64_t outer_count = rows / inner;
            if (rows >= 2048 && cols <= 32) {
                const unsigned tx = inner >= 128 ? 128 : (inner >= 64 ? 64 : 32);
                const dim3 grid(grid_size((inner + tx - 1) / tx), grid_size(outer_count));
                reduce_strided_1d_kernel<<<grid, tx, 0, st>>>(s, a, out);
            } else {
                const dim3 block(32, 8);
                const dim3 grid(grid_size((inner + 31) / 32), grid_size(outer_count));
                reduce_strided_2d_kernel<<<grid, block, 0, st>>>(s, a, out);
            }
        } else {
            reduce_kernel<<<grid_size(rows), row_threads(rows, cols), 0, st>>>(s, a, out);
        }
        return status(cudaGetLastError());
    }

    int compute_on(cudaStream_t st, const HemeSpec &s, const float *a, const float *b, float *out) {
        if (s.op == HE_MATMUL) return matmul(blas, s, a, b, out);
        if (s.op == HE_COPY)
            return status(cudaMemcpyAsync(out, a, s.count * sizeof(float), cudaMemcpyDeviceToDevice, st));
        if (s.op == HE_SUM || s.op == HE_MEAN) return launch_reduce(st, s, a, out);
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            if (s.inner == 1 && can_softmax_vec4(s.cols, a, nullptr, nullptr, nullptr, out, nullptr)) {
                launch_softmax_vec4(st, rows, s.cols, a, nullptr, nullptr, 1,
                                    nullptr, nullptr, out, nullptr);
            } else {
                const unsigned threads = row_threads(rows, s.cols);
                if (s.inner == 1 && s.cols <= 8ULL * threads) {
                    launch_log_softmax_reg(st, s, rows, threads, a, out, nullptr);
                } else {
                    log_softmax_kernel<<<grid_size(rows), threads, 0, st>>>(s, a, out);
                }
            }
            return status(cudaGetLastError());
        }
        if (s.op == HE_UNFOLD || s.op == HE_FOLD) {
            launch_window_op(st, s, a, out);
            return status(cudaGetLastError());
        }
        if (s.op >= HE_NEG && s.op <= HE_POSITIVE) {
            launch_flat(st, s.op, s.count, FLAT_UNARY, a, nullptr, out);
            return status(cudaGetLastError());
        }
        if (s.op >= HE_ADD && s.op <= HE_DIV) {
            if (s.rank == 0) {
                launch_flat(st, s.op, s.count, FLAT_BINARY, a, b, out);
                return status(cudaGetLastError());
            }
            if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0) {
                launch_flat(st, s.op, s.count, FLAT_RIGHT_SCALAR, a, b, out);
                return status(cudaGetLastError());
            }
            if (s.rank == 1 && s.left[0] == 0 && s.right[0] == 1) {
                launch_flat(st, s.op, s.count, FLAT_LEFT_SCALAR, a, b, out);
                return status(cudaGetLastError());
            }
            if (s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
                (s.dims[1] & 3) == 0 && aligned16(a) && aligned16(out)) {
                if (s.right[0] == 0 && s.right[1] == 1 && aligned16(b)) {
                    launch_broadcast2d(st, s, false, a, b, out);
                    return status(cudaGetLastError());
                }
                if (s.right[0] == 1 && s.right[1] == 0) {
                    launch_broadcast2d(st, s, true, a, b, out);
                    return status(cudaGetLastError());
                }
            }
        }
        if (s.op == HE_GATHER) {
            if (s.rank == 1 && s.left[0] == 0) {
                launch_flat(st, s.op, s.count, FLAT_FILL, a, nullptr, out);
                return status(cudaGetLastError());
            }
            if (try_transpose(st, s, a, out)) {
                return status(cudaGetLastError());
            }
            uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            if (match_permute_0213_spec(s, d0, d1, d2, d3)) {
                launch_permute_0213(st, d0, d1, d2, d3, a, out);
                return status(cudaGetLastError());
            }
        }
        const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
        map_kernel<<<blocks, block_size, 0, st>>>(s, a, b, out);
        return status(cudaGetLastError());
    }

    // --- Fused DAG schedule execution with multi-stream fork-join capture ---

    int dispatch_dag(const std::vector<FusedTask> &tasks, uint64_t slot_count) {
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
            for (size_t k = 0; k < n; ++k) HE_TRY(tasks[k].run(stream, 0));
            return HE_OK;
        }

        // Assign streams keeping single-producer chains on the same stream to minimize events.
        std::vector<uint8_t> task_stream(n, 0);
        std::vector<uint32_t> level_rr(max_level + 1, 0);
        std::vector<uint8_t> stream_claimed_at_level((max_level + 1) * num_streams, 0);
        bool used_side[num_streams]{};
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
                        if (!stream_claimed_at_level[lv * num_streams + ps]) {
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
                st_idx = static_cast<uint8_t>((level_rr[lv]++) % num_streams);
                while (stream_claimed_at_level[lv * num_streams + st_idx] &&
                       level_rr[lv] <= num_streams) {
                    st_idx = static_cast<uint8_t>((level_rr[lv]++) % num_streams);
                }
            }
            stream_claimed_at_level[lv * num_streams + st_idx] = 1;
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

        cudaStream_t streams[num_streams];
        streams[0] = stream;
        for (unsigned s = 1; s < num_streams; ++s) streams[s] = side_streams[s - 1];

        size_t ev_cursor = 0;
        int ev_err = HE_OK;
        cudaEvent_t start_ev = get_event(ev_cursor++, ev_err);
        if (ev_err != HE_OK) return ev_err;
        HE_TRY(status(cudaEventRecord(start_ev, stream)));
        for (unsigned s = 1; s < num_streams; ++s) {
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

        for (unsigned s = 1; s < num_streams; ++s) {
            if (!used_side[s]) continue;
            cudaEvent_t join_ev = get_event(ev_cursor++, ev_err);
            if (ev_err != HE_OK) return run_err != HE_OK ? run_err : ev_err;
            const int rec_rc = status(cudaEventRecord(join_ev, streams[s]));
            const int wait_rc = rec_rc == HE_OK ? status(cudaStreamWaitEvent(stream, join_ev, 0)) : rec_rc;
            if (run_err == HE_OK && wait_rc != HE_OK) run_err = wait_rc;
        }
        return run_err;
    }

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
        for (const auto &fm : forward_masks) {
            if (fm.count == count && fm.phase == phase) {
                return slot_id < fm.elided.size() && fm.elided[slot_id] != 0;
            }
        }
        return false;
    }

    int execute_schedule(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                         const Update *updates, size_t changes, uint64_t objective,
                         uint8_t fwd_phase) {
        ScheduleState state(slots, count, training, elide_dead, updates, changes, objective,
                            blas, &lt, reduce_scratch, invalid);

        // Whole-graph fused 2-layer ReLU MLP + MSE + Adam/AdamW fast path (1 or 2 launches total!).
        if (training) {
            Mlp2TrainParams mp{};
            if (try_match_mlp2_train(state, changes, mp)) {
                const uint64_t row_smem = uint64_t(mp.In + 1) + (mp.Hid + 1) + (mp.Out + 1);
                const uint64_t w2_smem = uint64_t(mp.Hid) * (mp.Out + 1);
                if (w2_smem + row_smem <= mlp2_smem_floats) {
                    const uint64_t full_smem = w2_smem + uint64_t(mp.B) * row_smem;
                    if (mp.B <= 16 && full_smem <= mlp2_smem_floats) {
                        mlp2_train_small_kernel<<<1, block_size, 0, stream>>>(mp, invalid, dev_val);
                        HE_TRY(status(cudaGetLastError()));
                    } else {
                        uint32_t max_chunk = static_cast<uint32_t>((mlp2_smem_floats - w2_smem) / row_smem);
                        if (max_chunk > 32) max_chunk = 32;
                        if (max_chunk == 0) max_chunk = 1;
                        // Target up to 48 blocks (1 full wave on L4/T4/A100!) with chunk >= 2.
                        uint32_t chunk = (mp.B + max_mlp2_parts - 1) / max_mlp2_parts;
                        if (chunk < 2) chunk = 2;
                        if (chunk > max_chunk) chunk = max_chunk;
                        uint32_t parts = (mp.B + chunk - 1) / chunk;
                        if (parts > max_mlp2_parts) parts = max_mlp2_parts;
                        const uint32_t total =
                            mp.In * mp.Hid + mp.Hid + mp.Hid * mp.Out + mp.Out;
                        const uint32_t gstride = (total + 31u) & ~31u;
                        const size_t dyn_smem =
                            size_t(w2_smem + uint64_t(chunk) * row_smem) * sizeof(float);
                        HE_TRY(ensure_mlp2_scratch(size_t(parts) * gstride));
                        mlp2_train_part_kernel<<<parts, block_size, dyn_smem, stream>>>(
                            mp, chunk, parts, gstride, reduce_scratch, mlp2_scratch, invalid);
                        HE_TRY(status(cudaGetLastError()));
                        const unsigned g2 =
                            static_cast<unsigned>((total + block_size - 1) / block_size);
                        mlp2_train_finish_kernel<<<g2, block_size, 0, stream>>>(
                            mp, parts, gstride, reduce_scratch, mlp2_scratch, invalid, mlp2_done, dev_val);
                        HE_TRY(status(cudaGetLastError()));
                    }
                    if (mapped_val) return HE_OK;
                    return status(cudaMemcpyAsync(host_val, dev_val, sizeof(HostValidation),
                                                  cudaMemcpyDeviceToHost, stream));
                }
            }
            HE_TRY(begin_validation());
        }

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF || state.elide_transpose[i] || state.elide_op[i]) {
                ++i;
                continue;
            }
            if (try_fuse_next(state, i)) continue;

            FusedTask task;
            const uint64_t a_slot = state.eff_a[i];
            state.add_read(task, a_slot);
            const bool has_rhs = ScheduleState::has_b(s);
            const uint64_t b_slot = has_rhs ? state.eff_b[i] : 0;
            if (has_rhs) state.add_read(task, b_slot);
            task.writes.push_back(i);
            task.stream0_only = (s.op == HE_MATMUL) || uses_reduce_scratch(s);
            const HemeSpec spec_copy = s;
            const float *pa = slots[a_slot].data;
            const float *pb = has_rhs ? slots[b_slot].data : nullptr;
            float *out = slots[i].data;
            task.run = [this, spec_copy, pa, pb, out](cudaStream_t st, unsigned) {
                return compute_on(st, spec_copy, pa, pb, out);
            };
            state.emit(std::move(task));
            ++i;
        }

        if (!training && elide_dead) record_forward_mask(count, fwd_phase, state.elided_slots);

        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (!state.checked[src]) {
                    FusedTask task;
                    state.add_read(task, src);
                    const float *pdata = slots[src].data;
                    const uint64_t n = slots[src].spec.count;
                    task.run = [this, pdata, n](cudaStream_t st, unsigned) {
                        return check_on(st, pdata, n);
                    };
                    state.emit(std::move(task));
                }
            }
        }

        HE_TRY(dispatch_dag(state.tasks, count));
        if (training) return stage_validation(slots[objective].data);
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t phase) {
        return execute_schedule(slots, count, false, true, nullptr, 0, 0, phase);
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_schedule(slots, count, false, false, nullptr, 0, 0, 0);
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        return execute_schedule(slots, size, true, true, updates, changes, objective, 0);
    }
};

} // namespace heme

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Cuda>::api();
}
