#include "engine.hpp"
#include "fusion.cuh"
#include "gemm.hpp"
#include "graph_cache.hpp"

namespace heme {

struct HostValidation {
    int failed;
    float loss;
};

struct Cuda {
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int *invalid = nullptr;
    double *reduce_scratch = nullptr;
    HostValidation *host_val = nullptr;
    GraphCache graph_cache{};

    // --- Device, stream and memory lifecycle ---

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
        graph_cache.destroy();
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
        return graph_cache.replay(stream, key, std::forward<Fn>(fn));
    }

    // --- Device-side finiteness validation ---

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

    // --- Single-operation dispatch ---

    void launch_flat(uint64_t op, uint64_t count, FlatMode mode,
                     const float *a, const float *b, float *out) {
        const uint64_t work = count >= 4 ? (count >> 2) : count;
        const unsigned blocks = grid_size((work + block_size - 1) / block_size);
        flat_map_kernel<<<blocks, block_size, 0, stream>>>(op, count, mode, a, b, out);
    }

    void launch_broadcast2d(const HemeSpec &s, bool col_bcast,
                            const float *a, const float *b, float *out) {
        const uint64_t rows = s.dims[0], quads = s.dims[1] >> 2;
        dim3 grid, block;
        make_grid2d(rows, quads, grid, block);
        broadcast2d_vec4_kernel<<<grid, block, 0, stream>>>(s.op, rows, quads, col_bcast, a, b, out);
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

    int launch_reduce(const HemeSpec &s, const float *a, float *out) {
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

    int compute(const HemeSpec &s, const float *a, const float *b, float *out) {
        if (s.op == HE_MATMUL) return matmul(blas, s, a, b, out);
        if (s.op == HE_COPY)
            return status(cudaMemcpyAsync(out, a, s.count * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        if (s.op == HE_SUM || s.op == HE_MEAN) return launch_reduce(s, a, out);
        if (s.op == HE_LOG_SOFTMAX) {
            const uint64_t rows = s.count / s.cols;
            const unsigned threads = row_threads(rows, s.cols);
            if (s.inner == 1 && s.cols <= 8ULL * threads) {
                launch_log_softmax_reg(stream, s, rows, threads, a, out, nullptr);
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

    // --- Fused schedule execution ---

    int execute_schedule(const Slot *slots, uint64_t count, bool training,
                         const Update *updates, size_t changes, uint64_t objective) {
        if (training) HE_TRY(begin_validation());
        ScheduleState state(slots, count, training, updates, changes, objective, stream, invalid);

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF) { ++i; continue; }
            if (try_fuse_next(state, i)) {
                HE_TRY(status(cudaGetLastError()));
                continue;
            }
            const float *rhs = s.op == HE_MATMUL || (s.op >= HE_ADD && s.op <= HE_DIV)
                                 ? slots[s.b].data : nullptr;
            HE_TRY(compute(s, slots[s.a].data, rhs, slots[i].data));
            ++i;
        }

        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (!state.checked[src]) HE_TRY(check(slots[src].data, slots[src].spec.count));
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
