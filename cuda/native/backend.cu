#include "engine.hpp"
#include "kernels.cuh"
#include "gemm.hpp"
#include <vector>

namespace heme {

inline int status(cudaError_t code) {
    if (code == cudaErrorMemoryAllocation) return HE_ALLOC;
    if (code == cudaErrorNoDevice || code == cudaErrorInsufficientDriver ||
        code == cudaErrorInvalidDevice || code == cudaErrorSystemDriverMismatch)
        return HE_DEVICE;
    return static_cast<int>(code);
}

struct HostValidation {
    int failed;
    float loss;
};

struct CachedGraph {
    ReplayKey key;
    cudaGraphExec_t exec = nullptr;
    uint8_t state = 0; // 1 = warmed, 2 = captured, 3 = disabled
};

inline unsigned tile_tx(uint64_t width) {
    if (width <= 8) return 8;
    if (width <= 16) return 16;
    if (width <= 32) return 32;
    if (width <= 64) return 64;
    if (width <= 128) return 128;
    return 256;
}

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

inline bool is_row_bcast_vec4(const HemeSpec &s, uint64_t op,
                              const float *a, const float *b, const float *out) {
    return s.op == op && s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
           s.right[0] == 0 && s.right[1] == 1 && (s.dims[1] & 3) == 0 &&
           aligned16(a) && aligned16(b) && aligned16(out);
}

inline bool is_col_bcast_vec4(const HemeSpec &s, uint64_t op,
                              const float *a, const float *out) {
    return s.op == op && s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
           s.right[0] == 1 && s.right[1] == 0 && (s.dims[1] & 3) == 0 &&
           aligned16(a) && aligned16(out);
}

struct Cuda {
    static constexpr size_t max_cached_graphs = 16;

    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int *invalid = nullptr;
    double *reduce_scratch = nullptr;
    HostValidation *host_val = nullptr;
    CachedGraph graphs[max_cached_graphs]{};
    size_t graph_count = 0;

    int activate() { return status(cudaSetDevice(device)); }

    int init(int32_t ordinal) {
        int devices = 0;
        HE_TRY(status(cudaGetDeviceCount(&devices)));
        if (ordinal < 0 || ordinal >= devices) return HE_DEVICE;
        device = ordinal;
        HE_TRY(activate());
        HE_TRY(status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)));
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
            cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
            return HE_BLAS;
        HE_TRY(status(cudaMalloc(&invalid, sizeof(*invalid))));
        HE_TRY(status(cudaMalloc(&reduce_scratch,
                                 size_t(max_reduce_rows) * max_reduce_parts * sizeof(double))));
        return status(cudaHostAlloc(&host_val, sizeof(*host_val), cudaHostAllocDefault));
    }

    ~Cuda() {
        if (stream) cudaStreamSynchronize(stream);
        for (size_t i = 0; i < graph_count; ++i)
            if (graphs[i].exec) cudaGraphExecDestroy(graphs[i].exec);
        if (host_val) cudaFreeHost(host_val);
        if (reduce_scratch) cudaFree(reduce_scratch);
        if (invalid) cudaFree(invalid);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    int sync() { return status(cudaStreamSynchronize(stream)); }
    int allocate(float **ptr, size_t n) { return status(cudaMalloc(ptr, n * sizeof(float))); }
    void release(float *ptr) { cudaFree(ptr); }

    // Host slices are borrowed only for the duration of the FFI call.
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
        CachedGraph *entry = nullptr;
        for (size_t i = 0; i < graph_count; ++i) {
            if (graphs[i].key == key) {
                entry = &graphs[i];
                break;
            }
        }
        if (!entry) {
            HE_TRY(fn());
            if (graph_count < max_cached_graphs) {
                graphs[graph_count++] = CachedGraph{key, nullptr, 1};
            }
            return HE_OK;
        }
        if (entry->state == 2) {
            return status(cudaGraphLaunch(entry->exec, stream));
        }
        if (entry->state == 3) {
            return fn();
        }
        // Warmed once; attempt CUDA Graph capture so repeated forward/train calls
        // pay a single launch instead of one host launch per graph operation.
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cudaGetLastError();
            entry->state = 3;
            return fn();
        }
        const int rc = fn();
        cudaGraph_t graph = nullptr;
        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (rc != HE_OK || end_err != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            cudaGetLastError();
            entry->state = 3;
            return fn();
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || !exec) {
            cudaGetLastError();
            entry->state = 3;
            return fn();
        }
        entry->exec = exec;
        entry->state = 2;
        return status(cudaGraphLaunch(entry->exec, stream));
    }

    int begin_validation() { return status(cudaMemsetAsync(invalid, 0, sizeof(*invalid), stream)); }

    int check(const float *data, uint64_t n) {
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        finite_kernel<<<blocks, block_size, 0, stream>>>(data, n, invalid);
        return status(cudaGetLastError());
    }

    int stage_validation(const float *objective) {
        HE_TRY(status(cudaMemcpyAsync(&host_val->failed, invalid, sizeof(int),
                                      cudaMemcpyDeviceToHost, stream)));
        return status(cudaMemcpyAsync(&host_val->loss, objective, sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
    }

    int finish_validation(float *loss) {
        HE_TRY(sync());
        *loss = host_val->loss;
        return host_val->failed ? HE_NONFINITE : HE_OK;
    }

    void launch_flat(uint64_t op, uint64_t count, FlatMode mode,
                     const float *a, const float *b, float *out) {
        const uint64_t work = count >= 4 ? (count >> 2) : count;
        const unsigned blocks = grid_size((work + block_size - 1) / block_size);
        flat_map_kernel<<<blocks, block_size, 0, stream>>>(op, count, mode, a, b, out);
    }

    void make_grid2d(uint64_t rows, uint64_t quads, dim3 &grid, dim3 &block) const {
        const unsigned tx = tile_tx(quads);
        const unsigned ty = block_size / tx;
        block = dim3(tx, ty);
        grid = dim3(grid_size((quads + tx - 1) / tx), grid_size((rows + ty - 1) / ty));
    }

    void launch_broadcast2d(const HemeSpec &s, bool col_bcast,
                            const float *a, const float *b, float *out) {
        const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
        dim3 grid, block;
        make_grid2d(rows, quads, grid, block);
        broadcast2d_vec4_kernel<<<grid, block, 0, stream>>>(s.op, rows, quads, col_bcast, a, b, out);
    }

    void launch_log_softmax_reg(const HemeSpec &s, uint64_t rows, unsigned threads,
                                const float *x, float *log_out, float *exp_out) {
        if (s.cols <= 4ULL * threads) {
            log_softmax_reg_kernel<4><<<grid_size(rows), threads, 0, stream>>>(s, x, log_out, exp_out);
        } else {
            log_softmax_reg_kernel<8><<<grid_size(rows), threads, 0, stream>>>(s, x, log_out, exp_out);
        }
    }

    bool try_transpose(const HemeSpec &s, const float *a, float *out) {
        uint64_t batches = 0, dst_rows = 0, dst_cols = 0;
        if (s.rank == 2 && s.left[0] == 1 && s.left[1] == s.dims[0]) {
            batches = 1;
            dst_rows = s.dims[0];
            dst_cols = s.dims[1];
        } else if (s.rank == 3 && s.left[1] == 1 && s.left[2] == s.dims[1] &&
                   s.left[0] == s.dims[1] * s.dims[2]) {
            batches = s.dims[0];
            dst_rows = s.dims[1];
            dst_cols = s.dims[2];
        } else {
            return false;
        }
        const uint64_t gx = (dst_rows + 31) / 32;
        const uint64_t gy = (dst_cols + 31) / 32;
        if (gx > 65535 || gy > 65535) return false;
        const dim3 block(32, 8);
        const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), grid_size(batches));
        transpose_kernel<<<grid, block, 0, stream>>>(batches, dst_rows, dst_cols, a, out);
        return true;
    }

    int compute(const HemeSpec &s, const float *a, const float *b, float *out) {
        if (s.op == HE_MATMUL) return matmul(blas, s, a, b, out);
        if (s.op == HE_COPY)
            return status(cudaMemcpyAsync(out, a, s.count * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            const uint64_t rows = s.count, cols = s.cols, inner = s.inner;
            if (inner == 1 && rows <= max_reduce_rows && cols >= 8192) {
                uint64_t parts = (cols + 2047) / 2048;
                if (parts > max_reduce_parts) parts = max_reduce_parts;
                reduce_part_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)),
                                     block_size, 0, stream>>>(a, reduce_scratch, cols, parts);
                HE_TRY(status(cudaGetLastError()));
                reduce_finish_kernel<<<static_cast<unsigned>(rows), block_size, 0, stream>>>(
                    reduce_scratch, out, parts, cols, s.op == HE_MEAN);
            } else if (inner >= 16) {
                const uint64_t outer_count = rows / inner;
                if (rows >= 2048 && cols <= 32) {
                    const unsigned tx = inner >= 128 ? 128 : (inner >= 64 ? 64 : 32);
                    const dim3 grid(grid_size((inner + tx - 1) / tx), grid_size(outer_count));
                    reduce_strided_1d_kernel<<<grid, tx, 0, stream>>>(s, a, out);
                } else {
                    const dim3 block(32, 8);
                    const dim3 grid(grid_size((inner + 31) / 32), grid_size(outer_count));
                    reduce_strided_2d_kernel<<<grid, block, 0, stream>>>(s, a, out);
                }
            } else {
                reduce_kernel<<<grid_size(rows), row_threads(rows, cols), 0, stream>>>(s, a, out);
            }
            return status(cudaGetLastError());
        }
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            const unsigned threads = row_threads(rows, s.cols);
            if (s.inner == 1 && s.cols <= 8ULL * threads) {
                launch_log_softmax_reg(s, rows, threads, a, out, nullptr);
            } else {
                log_softmax_kernel<<<grid_size(rows), threads, 0, stream>>>(s, a, out);
            }
            return status(cudaGetLastError());
        }
        if (s.op >= HE_NEG && s.op <= HE_POSITIVE) {
            launch_flat(s.op, s.count, FLAT_UNARY, a, nullptr, out);
            return status(cudaGetLastError());
        }
        if (s.op >= HE_ADD && s.op <= HE_DIV) {
            if (s.rank == 0) {
                launch_flat(s.op, s.count, FLAT_BINARY, a, b, out);
                return status(cudaGetLastError());
            }
            if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0) {
                launch_flat(s.op, s.count, FLAT_RIGHT_SCALAR, a, b, out);
                return status(cudaGetLastError());
            }
            if (s.rank == 1 && s.left[0] == 0 && s.right[0] == 1) {
                launch_flat(s.op, s.count, FLAT_LEFT_SCALAR, a, b, out);
                return status(cudaGetLastError());
            }
            if (s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
                (s.dims[1] & 3) == 0 && aligned16(a) && aligned16(out)) {
                if (s.right[0] == 0 && s.right[1] == 1 && aligned16(b)) {
                    launch_broadcast2d(s, false, a, b, out);
                    return status(cudaGetLastError());
                }
                if (s.right[0] == 1 && s.right[1] == 0) {
                    launch_broadcast2d(s, true, a, b, out);
                    return status(cudaGetLastError());
                }
            }
        }
        if (s.op == HE_GATHER) {
            if (s.rank == 1 && s.left[0] == 0) {
                launch_flat(s.op, s.count, FLAT_FILL, a, nullptr, out);
                return status(cudaGetLastError());
            }
            if (try_transpose(s, a, out)) {
                return status(cudaGetLastError());
            }
        }
        const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
        map_kernel<<<blocks, block_size, 0, stream>>>(s, a, b, out);
        return status(cudaGetLastError());
    }

    int execute_schedule(const Slot *slots, uint64_t count, bool training,
                         const Update *updates, size_t changes, uint64_t objective) {
        std::vector<uint64_t> last_user;
        std::vector<uint8_t> is_update_src, checked;
        if (training) {
            HE_TRY(begin_validation());
            last_user.assign(count, 0);
            is_update_src.assign(count, 0);
            checked.assign(count, 0);
            for (uint64_t j = 0; j < count; ++j) {
                const auto &sp = slots[j].spec;
                if (sp.op == HE_LEAF) continue;
                if (j > last_user[sp.a]) last_user[sp.a] = j;
                if ((sp.op == HE_MATMUL || (sp.op >= HE_ADD && sp.op <= HE_DIV)) &&
                    j > last_user[sp.b]) {
                    last_user[sp.b] = j;
                }
            }
            for (size_t u = 0; u < changes; ++u) is_update_src[updates[u].source] = 1;
        }

        auto next_op = [&](uint64_t pos) -> uint64_t {
            while (pos < count && slots[pos].spec.op == HE_LEAF) ++pos;
            return pos;
        };
        auto dead_after = [&](uint64_t slot_id, uint64_t end_slot) -> bool {
            return training && slot_id != objective && !is_update_src[slot_id] &&
                   last_user[slot_id] <= end_slot;
        };

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF) { ++i; continue; }

            // 1. Fuse log_softmax + exp (softmax) into one zero-spill register pass.
            if (s.op == HE_LOG_SOFTMAX) {
                const uint64_t rows = s.count / s.cols;
                const unsigned threads = row_threads(rows, s.cols);
                if (s.inner == 1 && s.cols <= 8ULL * threads) {
                    const uint64_t n1 = next_op(i + 1);
                    if (n1 < count && slots[n1].spec.op == HE_EXP && slots[n1].spec.a == i) {
                        float *log_dst = dead_after(i, n1) ? nullptr : slots[i].data;
                        launch_log_softmax_reg(s, rows, threads, slots[s.a].data, log_dst, slots[n1].data);
                        HE_TRY(status(cudaGetLastError()));
                        i = n1 + 1;
                        continue;
                    }
                }
            }

            // 2. Fuse Adam bias-correction power pair: (p1*b1, one-p1_next, p2*b2, one-p2_next).
            if (training && is_flat_binary_op(s, HE_MUL, 1)) {
                const uint64_t k1 = next_op(i + 1);
                const uint64_t k2 = k1 < count ? next_op(k1 + 1) : count;
                const uint64_t k3 = k2 < count ? next_op(k2 + 1) : count;
                if (k3 < count &&
                    is_flat_binary_op(slots[k1].spec, HE_SUB, 1) && slots[k1].spec.b == i &&
                    is_flat_binary_op(slots[k2].spec, HE_MUL, 1) &&
                    is_flat_binary_op(slots[k3].spec, HE_SUB, 1) && slots[k3].spec.b == k2 &&
                    slots[k1].spec.a == slots[k3].spec.a) {
                    const bool chk1 = is_update_src[i] != 0;
                    const bool chk2 = is_update_src[k2] != 0;
                    if (chk1) checked[i] = 1;
                    if (chk2) checked[k2] = 1;
                    adam_powers_kernel<<<1, 1, 0, stream>>>(
                        slots[s.a].data, slots[s.b].data, slots[slots[k1].spec.a].data,
                        slots[i].data, slots[k1].data, chk1,
                        slots[slots[k2].spec.a].data, slots[slots[k2].spec.b].data,
                        slots[k2].data, slots[k3].data, chk2, invalid);
                    HE_TRY(status(cudaGetLastError()));
                    i = k3 + 1;
                    continue;
                }
            }

            // 3. Fuse Adam / AdamW parameter update (14 or 16 ops + 3 finite checks -> 1 kernel).
            if (training && is_flat_unary_op(s, HE_SQUARE, s.count)) {
                const uint64_t n = s.count;
                uint64_t idx[16];
                idx[0] = i;
                unsigned got = 1;
                while (got < 16) {
                    const uint64_t nxt = next_op(idx[got - 1] + 1);
                    if (nxt >= count) break;
                    idx[got++] = nxt;
                }
                if (got >= 14) {
                    const uint64_t grad = s.a;
                    const auto &o1 = slots[idx[1]].spec;   // grad * a1
                    const auto &o2 = slots[idx[2]].spec;   // sq * a2
                    const auto &o3 = slots[idx[3]].spec;   // m_prev * b1
                    const auto &o4 = slots[idx[4]].spec;   // m_hist + wg  -> m_next
                    const auto &o5 = slots[idx[5]].spec;   // v_prev * b2
                    const auto &o6 = slots[idx[6]].spec;   // v_hist + ws  -> v_next
                    const auto &o7 = slots[idx[7]].spec;   // m_next / c1
                    const auto &o8 = slots[idx[8]].spec;   // v_next / c2
                    const auto &o9 = slots[idx[9]].spec;   // sqrt(v_hat)
                    const auto &o10 = slots[idx[10]].spec; // rms + eps
                    const auto &o11 = slots[idx[11]].spec; // m_hat / denom -> dir
                    const bool head_ok =
                        is_right_scalar_op(o1, HE_MUL, n) && o1.a == grad &&
                        is_right_scalar_op(o2, HE_MUL, n) && o2.a == idx[0] &&
                        is_right_scalar_op(o3, HE_MUL, n) &&
                        is_flat_binary_op(o4, HE_ADD, n) && o4.a == idx[3] && o4.b == idx[1] &&
                        is_right_scalar_op(o5, HE_MUL, n) &&
                        is_flat_binary_op(o6, HE_ADD, n) && o6.a == idx[5] && o6.b == idx[2] &&
                        is_right_scalar_op(o7, HE_DIV, n) && o7.a == idx[4] &&
                        is_right_scalar_op(o8, HE_DIV, n) && o8.a == idx[6] &&
                        is_flat_unary_op(o9, HE_SQRT, n) && o9.a == idx[8] &&
                        is_right_scalar_op(o10, HE_ADD, n) && o10.a == idx[9] &&
                        is_flat_binary_op(o11, HE_DIV, n) && o11.a == idx[7] && o11.b == idx[10];
                    if (head_ok) {
                        bool matched = false;
                        bool has_wd = false;
                        uint64_t end_pos = 0, w_slot = 0, lr_slot = 0, wd_slot = 0, w_out_slot = 0;
                        // Plain Adam (14 ops): step = dir * lr; w_next = w - step
                        const auto &o12 = slots[idx[12]].spec;
                        const auto &o13 = slots[idx[13]].spec;
                        if (is_right_scalar_op(o12, HE_MUL, n) && o12.a == idx[11] &&
                            is_flat_binary_op(o13, HE_SUB, n) && o13.b == idx[12]) {
                            w_slot = o13.a;
                            lr_slot = o12.b;
                            w_out_slot = idx[13];
                            end_pos = idx[13];
                            matched = true;
                        } else if (got == 16) {
                            // AdamW (16 ops): pen = w * wd; delta = dir + pen; step = delta * lr; w_next = w - step
                            const auto &o14 = slots[idx[14]].spec;
                            const auto &o15 = slots[idx[15]].spec;
                            if (is_right_scalar_op(o12, HE_MUL, n) &&
                                is_flat_binary_op(o13, HE_ADD, n) && o13.a == idx[11] && o13.b == idx[12] &&
                                is_right_scalar_op(o14, HE_MUL, n) && o14.a == idx[13] &&
                                is_flat_binary_op(o15, HE_SUB, n) && o15.a == o12.a && o15.b == idx[14]) {
                                w_slot = o15.a;
                                wd_slot = o12.b;
                                lr_slot = o14.b;
                                w_out_slot = idx[15];
                                end_pos = idx[15];
                                has_wd = true;
                                matched = true;
                            }
                        }
                        if (matched) {
                            const unsigned total_ops = has_wd ? 16 : 14;
                            bool temps_dead = true;
                            for (unsigned k = 0; k + 1 < total_ops; ++k) {
                                if (k == 4 || k == 6) continue; // m_next, v_next are outputs
                                if (!dead_after(idx[k], end_pos)) { temps_dead = false; break; }
                            }
                            if (temps_dead) {
                                const bool chk_m = is_update_src[idx[4]] != 0;
                                const bool chk_v = is_update_src[idx[6]] != 0;
                                const bool chk_w = is_update_src[w_out_slot] != 0;
                                if (chk_m) checked[idx[4]] = 1;
                                if (chk_v) checked[idx[6]] = 1;
                                if (chk_w) checked[w_out_slot] = 1;
                                const uint64_t work = n >= 4 ? (n >> 2) : n;
                                const unsigned blocks = grid_size((work + block_size - 1) / block_size);
                                adam_step_kernel<<<blocks, block_size, 0, stream>>>(
                                    n, slots[grad].data, slots[o3.a].data, slots[o5.a].data,
                                    slots[w_slot].data, slots[idx[4]].data, slots[idx[6]].data,
                                    slots[w_out_slot].data,
                                    slots[o1.b].data, slots[o2.b].data, slots[o3.b].data,
                                    slots[o5.b].data, slots[o7.b].data, slots[o8.b].data,
                                    slots[o10.b].data, slots[lr_slot].data,
                                    has_wd ? slots[wd_slot].data : nullptr,
                                    chk_m, chk_v, chk_w, invalid);
                                HE_TRY(status(cudaGetLastError()));
                                i = end_pos + 1;
                                continue;
                            }
                        }
                    }
                }
            }

            // 4. Fuse LayerNorm affine tail: ((x / std[r]) * gamma[c]) + beta[c].
            if (is_col_bcast_vec4(s, HE_DIV, slots[s.a].data, slots[i].data)) {
                const uint64_t n1 = next_op(i + 1);
                const uint64_t n2 = n1 < count ? next_op(n1 + 1) : count;
                if (n2 < count &&
                    slots[n1].spec.a == i && slots[n2].spec.a == n1 &&
                    slots[n1].spec.dims[0] == s.dims[0] && slots[n1].spec.dims[1] == s.dims[1] &&
                    slots[n2].spec.dims[0] == s.dims[0] && slots[n2].spec.dims[1] == s.dims[1] &&
                    is_row_bcast_vec4(slots[n1].spec, HE_MUL, slots[i].data, slots[slots[n1].spec.b].data, slots[n1].data) &&
                    is_row_bcast_vec4(slots[n2].spec, HE_ADD, slots[n1].data, slots[slots[n2].spec.b].data, slots[n2].data)) {
                    dim3 grid, block;
                    make_grid2d(s.dims[0], s.dims[1] >> 2, grid, block);
                    float *on = dead_after(i, n2) ? nullptr : slots[i].data;
                    float *os = dead_after(n1, n2) ? nullptr : slots[n1].data;
                    norm_affine_vec4_kernel<<<grid, block, 0, stream>>>(
                        s.dims[0], s.dims[1] >> 2, slots[s.a].data, slots[s.b].data,
                        slots[slots[n1].spec.b].data, slots[slots[n2].spec.b].data,
                        on, os, slots[n2].data);
                    HE_TRY(status(cudaGetLastError()));
                    i = n2 + 1;
                    continue;
                }
            }

            // 5. Fuse 2D row/col broadcast binary + unary (bias + ReLU, bias + square, x - mean + square).
            if (s.op >= HE_ADD && s.op <= HE_DIV && s.rank == 2 &&
                s.left[0] == s.dims[1] && s.left[1] == 1 && (s.dims[1] & 3) == 0 &&
                aligned16(slots[s.a].data) && aligned16(slots[i].data)) {
                const bool row_bc = s.right[0] == 0 && s.right[1] == 1 && aligned16(slots[s.b].data);
                const bool col_bc = s.right[0] == 1 && s.right[1] == 0;
                if (row_bc || col_bc) {
                    const uint64_t n1 = next_op(i + 1);
                    if (n1 < count && slots[n1].spec.op >= HE_NEG && slots[n1].spec.op <= HE_POSITIVE &&
                        slots[n1].spec.a == i && aligned16(slots[n1].data)) {
                        dim3 grid, block;
                        make_grid2d(s.dims[0], s.dims[1] >> 2, grid, block);
                        float *mid = dead_after(i, n1) ? nullptr : slots[i].data;
                        broadcast2d_unary_vec4_kernel<<<grid, block, 0, stream>>>(
                            s.op, slots[n1].spec.op, s.dims[0], s.dims[1] >> 2, col_bc,
                            slots[s.a].data, slots[s.b].data, mid, slots[n1].data);
                        HE_TRY(status(cudaGetLastError()));
                        i = n1 + 1;
                        continue;
                    }
                }
            }

            // 6. Fuse scalar scale + 2D row add (e.g. attention scores * scale + causal mask).
            if (s.op == HE_MUL && s.rank == 1 && s.left[0] == 1 && s.right[0] == 0 &&
                aligned16(slots[s.a].data) && aligned16(slots[i].data)) {
                const uint64_t n1 = next_op(i + 1);
                if (n1 < count && slots[n1].spec.a == i &&
                    is_row_bcast_vec4(slots[n1].spec, HE_ADD, slots[i].data,
                                      slots[slots[n1].spec.b].data, slots[n1].data)) {
                    dim3 grid, block;
                    make_grid2d(slots[n1].spec.dims[0], slots[n1].spec.dims[1] >> 2, grid, block);
                    float *os = dead_after(i, n1) ? nullptr : slots[i].data;
                    scale_add_row_vec4_kernel<<<grid, block, 0, stream>>>(
                        slots[n1].spec.dims[0], slots[n1].spec.dims[1] >> 2,
                        slots[s.a].data, slots[s.b].data, slots[slots[n1].spec.b].data,
                        os, slots[n1].data);
                    HE_TRY(status(cudaGetLastError()));
                    i = n1 + 1;
                    continue;
                }
            }

            // 7. Fuse SGD / SGD+momentum / SGD+weight_decay updates during training.
            if (training && is_right_scalar_op(s, HE_MUL, s.count)) {
                const uint64_t n = s.count;
                const uint64_t k1 = next_op(i + 1);
                // Plain SGD without momentum or weight decay: step = grad * lr; w_next = w - step
                if (k1 < count && is_flat_binary_op(slots[k1].spec, HE_SUB, n) &&
                    slots[k1].spec.b == i && dead_after(i, k1)) {
                    const bool chk_w = is_update_src[k1] != 0;
                    if (chk_w) checked[k1] = 1;
                    const unsigned blocks = grid_size((n + block_size - 1) / block_size);
                    sgd_step_kernel<<<blocks, block_size, 0, stream>>>(
                        n, slots[s.a].data, nullptr, slots[slots[k1].spec.a].data,
                        nullptr, slots[k1].data, nullptr, slots[s.b].data, nullptr,
                        false, chk_w, invalid);
                    HE_TRY(status(cudaGetLastError()));
                    i = k1 + 1;
                    continue;
                }
                // SGD with momentum: m_hist = m * beta; m_next = m_hist + grad; step = m_next * lr; w_next = w - step
                const uint64_t k2 = k1 < count ? next_op(k1 + 1) : count;
                const uint64_t k3 = k2 < count ? next_op(k2 + 1) : count;
                if (k3 < count &&
                    is_flat_binary_op(slots[k1].spec, HE_ADD, n) && slots[k1].spec.a == i &&
                    is_right_scalar_op(slots[k2].spec, HE_MUL, n) && slots[k2].spec.a == k1 &&
                    is_flat_binary_op(slots[k3].spec, HE_SUB, n) && slots[k3].spec.b == k2 &&
                    dead_after(i, k3) && dead_after(k2, k3)) {
                    const bool chk_m = is_update_src[k1] != 0;
                    const bool chk_w = is_update_src[k3] != 0;
                    if (chk_m) checked[k1] = 1;
                    if (chk_w) checked[k3] = 1;
                    const unsigned blocks = grid_size((n + block_size - 1) / block_size);
                    sgd_step_kernel<<<blocks, block_size, 0, stream>>>(
                        n, slots[slots[k1].spec.b].data, slots[s.a].data, slots[slots[k3].spec.a].data,
                        slots[k1].data, slots[k3].data, slots[s.b].data, slots[slots[k2].spec.b].data,
                        nullptr, chk_m, chk_w, invalid);
                    HE_TRY(status(cudaGetLastError()));
                    i = k3 + 1;
                    continue;
                }
            }

            const float *rhs = s.op == HE_MATMUL || (s.op >= HE_ADD && s.op <= HE_DIV)
                                 ? slots[s.b].data : nullptr;
            HE_TRY(compute(s, slots[s.a].data, rhs, slots[i].data));
            ++i;
        }

        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (!checked[src]) HE_TRY(check(slots[src].data, slots[src].spec.count));
            }
            return stage_validation(slots[objective].data);
        }
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count) {
        return execute_schedule(slots, count, false, nullptr, 0, 0);
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        return execute_schedule(slots, size, true, updates, changes, objective);
    }
};

} // namespace heme

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Cuda>::api();
}
