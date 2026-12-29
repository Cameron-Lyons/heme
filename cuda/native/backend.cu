// CUDA runtime lifecycle, single-operation dispatch, schedule execution, HAL queries,
// Tensor Core math modes, opt-in buffer pooling, and `heme_backend_v1` export.
#include "dag.cuh"
#include "engine.hpp"
#include "fusion.cuh"
#include "gemm.hpp"
#include "gemm_lt.cuh"
#include "graph_cache.hpp"
#include "nccl.cuh"
#include <cstring>

namespace heme {

struct Cuda {
    static constexpr unsigned num_streams = 4;
    static constexpr uint32_t max_mlp2_parts = 48;
    static constexpr size_t max_stage_floats = 4ULL * 1024 * 1024;

    struct ForwardMask {
        uint64_t count = 0;
        uint8_t phase = 0;
        std::vector<uint8_t> elided;
    };

    int device = -1;
    int cc_major = 7;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    bool pool_active = false;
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
    float *host_stage = nullptr;
    size_t host_stage_floats = 0;
    cudaEvent_t prof_ev0 = nullptr;
    cudaEvent_t prof_ev1 = nullptr;
    GraphCache graph_cache{};
    std::vector<ForwardMask> forward_masks;

    // --- HAL device discovery ---

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        int n = 0;
        const cudaError_t err = cudaGetDeviceCount(&n);
        if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver ||
            err == cudaErrorSystemDriverMismatch) {
            *out = 0;
            return HE_OK;
        }
        if (err != cudaSuccess) return status(err);
        *out = static_cast<int32_t>(n);
        return HE_OK;
    }

    static int device_info(int32_t ordinal, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        int n = 0;
        HE_TRY(status(cudaGetDeviceCount(&n)));
        if (ordinal < 0 || ordinal >= n) return HE_DEVICE;
        cudaDeviceProp prop{};
        HE_TRY(status(cudaGetDeviceProperties(&prop, ordinal)));
        std::memset(out, 0, sizeof(*out));
        out->ordinal = ordinal;
        out->kind = HE_KIND_CUDA;
        out->memory_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        out->compute_major = static_cast<uint32_t>(prop.major);
        out->compute_minor = static_cast<uint32_t>(prop.minor);
        size_t nlen = 0;
        while (nlen + 1 < HEME_DEVICE_NAME_LEN && prop.name[nlen] != '\0') ++nlen;
        std::memcpy(out->name, prop.name, nlen);
        out->name[nlen] = '\0';
        return HE_OK;
    }

    // --- Device, stream, options and memory lifecycle ---

    int activate() { return status(cudaSetDevice(device)); }

    int apply_blas_math_mode() {
        cublasMath_t mode = CUBLAS_PEDANTIC_MATH;
        if (math_mode == HE_MATH_TF32) {
            mode = cc_major >= 8 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH;
        } else if (math_mode == HE_MATH_FP16 || math_mode == HE_MATH_BF16) {
            mode = CUBLAS_DEFAULT_MATH;
        }
        return cublasSetMathMode(blas, mode) == CUBLAS_STATUS_SUCCESS ? HE_OK : HE_BLAS;
    }

    int set_options(const HemeSessionOptions *opt) {
        const uint32_t next_mode = opt->math_mode;
        if (next_mode != math_mode) {
            HE_TRY(sync());
            graph_cache.destroy();
            forward_masks.clear();
            math_mode = next_mode;
            HE_TRY(apply_blas_math_mode());
            lt.configure(math_mode, cc_major);
        }
        return HE_OK;
    }

    void set_pool_active(bool active) { pool_active = active; }

    void invalidate_caches() {
        if (stream) cudaStreamSynchronize(stream);
        graph_cache.destroy();
        forward_masks.clear();
    }

    int init(int32_t ordinal) {
        int devices = 0;
        HE_TRY(status(cudaGetDeviceCount(&devices)));
        if (ordinal < 0 || ordinal >= devices) return HE_DEVICE;
        device = ordinal;
        HE_TRY(activate());
        int major = 7;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess) {
            cc_major = major;
        }
        HE_TRY(status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)));
        for (unsigned s = 0; s < num_streams - 1; ++s) {
            HE_TRY(status(cudaStreamCreateWithFlags(&side_streams[s], cudaStreamNonBlocking)));
        }
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
            return HE_BLAS;
        }
        HE_TRY(apply_blas_math_mode());
        HE_TRY(lt.init());
        lt.configure(math_mode, cc_major);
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
        if (device >= 0) (void)activate();
        if (stream) cudaStreamSynchronize(stream);
        graph_cache.destroy();
        if (prof_ev1) cudaEventDestroy(prof_ev1);
        if (prof_ev0) cudaEventDestroy(prof_ev0);
        for (cudaEvent_t ev : event_pool) cudaEventDestroy(ev);
        if (host_stage) cudaFreeHost(host_stage);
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
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            return HE_ALLOC;
        }
        if (mlp2_scratch) {
            invalidate_caches();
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

    void ensure_host_stage(size_t needed_floats) {
        const size_t want = needed_floats < max_stage_floats ? needed_floats : max_stage_floats;
        if (want == 0 || host_stage_floats >= want) return;
        float *buf = nullptr;
        if (cudaHostAlloc(&buf, want * sizeof(float), cudaHostAllocDefault) == cudaSuccess && buf) {
            if (host_stage) cudaFreeHost(host_stage);
            host_stage = buf;
            host_stage_floats = want;
        } else {
            cudaGetLastError();
        }
    }

    int write(float *dst, const float *src, size_t n) {
        if (n == 0) return HE_OK;
        ensure_host_stage(n);
        if (host_stage && host_stage_floats > 0) {
            size_t off = 0;
            while (off < n) {
                const size_t chunk = (n - off) < host_stage_floats ? (n - off) : host_stage_floats;
                std::memcpy(host_stage, src + off, chunk * sizeof(float));
                HE_TRY(status(cudaMemcpyAsync(
                    dst + off, host_stage, chunk * sizeof(float), cudaMemcpyHostToDevice, stream)));
                HE_TRY(sync());
                off += chunk;
            }
            return HE_OK;
        }
        HE_TRY(status(cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyHostToDevice, stream)));
        return sync();
    }

    int read(const float *src, float *dst, size_t n) {
        if (n == 0) return HE_OK;
        ensure_host_stage(n);
        if (host_stage && host_stage_floats > 0) {
            size_t off = 0;
            while (off < n) {
                const size_t chunk = (n - off) < host_stage_floats ? (n - off) : host_stage_floats;
                HE_TRY(status(cudaMemcpyAsync(
                    host_stage, src + off, chunk * sizeof(float), cudaMemcpyDeviceToHost, stream)));
                HE_TRY(sync());
                std::memcpy(dst + off, host_stage, chunk * sizeof(float));
                off += chunk;
            }
            return HE_OK;
        }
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

    int launch_matmul(cudaStream_t st, unsigned st_idx, const HemeSpec &s,
                      const float *a, const float *b, float *out) {
        const uint64_t M = s.rows, N = s.cols, K = s.inner;
        const uint64_t lhs_size = M * K;
        const uint64_t rhs_size = K * N;
        const uint64_t dst_size = M * N;
        const uint64_t batches = s.count / dst_size;
        const auto layout = batches == 1 ? BatchLayout::Paired : batch_layout(s);

        if (batches == 1) {
            const int rc = lt.run_gemm(st, st_idx, int(M), int(N), int(K), 1,
                                       false, false, LT_EPI_NONE, a, b, nullptr, out);
            if (rc == HE_OK) return HE_OK;
            return st_idx == 0 ? matmul(blas, s, a, b, out) : HE_BLAS;
        }
        if (layout == BatchLayout::SharedRight && batches <= static_cast<uint64_t>(INT_MAX) / M) {
            const int rc = lt.run_gemm(st, st_idx, int(batches * M), int(N), int(K), 1,
                                       false, false, LT_EPI_NONE, a, b, nullptr, out);
            if (rc == HE_OK) return HE_OK;
            return st_idx == 0 ? matmul(blas, s, a, b, out) : HE_BLAS;
        }
        if (layout == BatchLayout::Paired && batches <= static_cast<uint64_t>(INT_MAX)) {
            const int rc = lt.run_gemm(st, st_idx, int(M), int(N), int(K), int(batches),
                                       false, false, LT_EPI_NONE, a, b, nullptr, out);
            if (rc == HE_OK) return HE_OK;
            return st_idx == 0 ? matmul(blas, s, a, b, out) : HE_BLAS;
        }
        // Irregular broadcasts: dispatch slice-by-slice through cuBLASLt when mixed-precision active.
        if (lt.uses_low_precision_cast()) {
            for (uint64_t bi = 0; bi < batches; ++bi) {
                const float *lhs = a + offset(s, bi, s.left) * lhs_size;
                const float *rhs = b + offset(s, bi, s.right) * rhs_size;
                const int rc = lt.run_gemm(st, st_idx, int(M), int(N), int(K), 1,
                                           false, false, LT_EPI_NONE,
                                           lhs, rhs, nullptr, out + bi * dst_size);
                if (rc != HE_OK) return st_idx == 0 ? matmul(blas, s, a, b, out) : HE_BLAS;
            }
            return HE_OK;
        }
        return matmul(blas, s, a, b, out);
    }

    int compute_on(cudaStream_t st, unsigned st_idx, const HemeSpec &s,
                   const float *a, const float *b, const float *c, float *out) {
        if (s.op == HE_MATMUL) return launch_matmul(st, st_idx, s, a, b, out);
        if (s.op == HE_COPY)
            return status(cudaMemcpyAsync(out, a, s.count * sizeof(float), cudaMemcpyDeviceToDevice, st));
        if (s.op == HE_SUM || s.op == HE_MEAN) return launch_reduce(st, s, a, out);
        if (s.op == HE_REDUCE_MAX || s.op == HE_REDUCE_MIN) {
            reduce_minmax_kernel<<<grid_size(s.count), row_threads(s.count, s.cols), 0, st>>>(s, a, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_REDUCE_PROD) {
            reduce_prod_kernel<<<grid_size(s.count), row_threads(s.count, s.cols), 0, st>>>(s, a, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_ARGMAX || s.op == HE_ARGMIN) {
            reduce_arg_kernel<<<grid_size(s.count), row_threads(s.count, s.cols), 0, st>>>(s, a, out);
            return status(cudaGetLastError());
        }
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
        if (s.op == HE_SELECT) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            select_kernel<<<blocks, block_size, 0, st>>>(s.count, a, b, c, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_SLICE) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            slice_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.left[1], s.cols, s.left[2], s.inner, a, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_CONCAT) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            concat_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.left[1], s.inner, a, b, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_PAD) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            pad_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.cols, s.left[0], s.left[1], s.left[2],
                static_cast<uint32_t>(s.flags), s.inner, a, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_RAND_UNIFORM) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            rand_uniform_kernel<<<blocks, block_size, 0, st>>>(s.count, a, b, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_GATHER_AXIS) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            gather_axis_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.cols, s.inner, a, b, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_SCATTER_ADD) {
            HE_TRY(status(cudaMemcpyAsync(out, a, s.count * sizeof(float), cudaMemcpyDeviceToDevice, st)));
            const uint64_t work = s.rows * s.cols * s.inner;
            const unsigned blocks = grid_size((work + block_size - 1) / block_size);
            scatter_add_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.cols, s.inner, b, c, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_INDEX_SELECT) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            index_select_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.cols, s.inner, a, b, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_INDEX_ADD) {
            HE_TRY(status(cudaMemcpyAsync(out, a, s.count * sizeof(float), cudaMemcpyDeviceToDevice, st)));
            const uint64_t work = s.rows * s.cols * s.inner;
            const unsigned blocks = grid_size((work + block_size - 1) / block_size);
            index_add_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.cols, s.inner, b, c, out);
            return status(cudaGetLastError());
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            const unsigned blocks = grid_size((slices + block_size - 1) / block_size);
            topk_indices_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.cols, s.left[0], s.inner, s.flags != 0, a, out);
            return status(cudaGetLastError());
        }
        if (is_basic_unary_op(s.op)) {
            launch_flat(st, s.op, s.count, FLAT_UNARY, a, nullptr, out);
            return status(cudaGetLastError());
        }
        if (is_ext_unary_op(s.op)) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            if (s.op == HE_SIN) {
                sin_kernel<<<blocks, block_size, 0, st>>>(s.count, a, out);
            } else if (s.op == HE_COS) {
                cos_kernel<<<blocks, block_size, 0, st>>>(s.count, a, out);
            } else if (s.op == HE_ERF) {
                erf_kernel<<<blocks, block_size, 0, st>>>(s.count, a, out);
            } else if (s.op == HE_GELU) {
                gelu_kernel<<<blocks, block_size, 0, st>>>(s.count, a, out);
            } else {
                ext_unary_simple_kernel<<<blocks, block_size, 0, st>>>(s.op, s.count, a, out);
            }
            return status(cudaGetLastError());
        }
        if (is_ext_binary_op(s.op)) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            if (s.op == HE_POW) {
                pow_map_kernel<<<blocks, block_size, 0, st>>>(s, a, b, out);
            } else {
                ext_binary_simple_kernel<<<blocks, block_size, 0, st>>>(s, a, b, out);
            }
            return status(cudaGetLastError());
        }
        if (is_basic_binary_op(s.op)) {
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

    // --- Fused schedule execution ---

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

    int ensure_cast_scratch_for(const Slot *slots, uint64_t count) {
        if (!lt.uses_low_precision_cast()) return HE_OK;
        size_t max_a = 0, max_b = 0;
        for (uint64_t j = 0; j < count; ++j) {
            const auto &s = slots[j].spec;
            if (s.op != HE_MATMUL) continue;
            const uint64_t dst_size = s.rows * s.cols;
            const uint64_t batches = s.count / dst_size;
            const size_t a_need = static_cast<size_t>(batches * s.rows * s.inner);
            const size_t b_need = static_cast<size_t>(batches * s.inner * s.cols);
            const size_t peak = a_need > b_need ? a_need : b_need;
            if (peak > max_a) max_a = peak;
            if (peak > max_b) max_b = peak;
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                cap_st != cudaStreamCaptureStatusNone);
        if (!capturing && lt.needs_cast_scratch(max_a, max_b)) {
            // Destroy captured graphs and sync stream BEFORE freeing old cast buffers.
            invalidate_caches();
        }
        bool reallocated = false;
        const int rc = lt.preallocate_cast_scratch(stream, max_a, max_b, reallocated);
        if (reallocated) invalidate_caches();
        return rc;
    }

    int execute_schedule(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                         const Update *updates, size_t changes, uint64_t objective,
                         uint8_t fwd_phase) {
        HE_TRY(ensure_cast_scratch_for(slots, count));

        // When buffer pooling is active, arena slots reuse physical memory across steps.
        // Disable cross-op elision/fusion and multi-stream overlap to guarantee zero WAR hazards
        // while retaining single-op cuBLASLt/Tensor-Core kernels and CUDA Graph capture.
        const bool allow_fusion = !pool_active;
        const bool eff_elide = allow_fusion && elide_dead;

        ScheduleState state(slots, count, training, eff_elide, updates, changes, objective,
                            blas, &lt, reduce_scratch, invalid);

        // Whole-graph fused 2-layer ReLU MLP + MSE + Adam/AdamW fast path (PedanticF32, unpooled).
        if (training && allow_fusion && math_mode == HE_MATH_PEDANTIC_F32) {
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
        }
        if (training) HE_TRY(begin_validation());

        uint64_t i = 0;
        while (i < count) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF || state.elide_transpose[i] || state.elide_op[i]) {
                ++i;
                continue;
            }
            if (allow_fusion && try_fuse_next(state, i)) continue;

            FusedTask task;
            const uint64_t a_slot = state.eff_a[i];
            state.add_read(task, a_slot);
            const bool has_rhs = ScheduleState::has_b(s);
            const uint64_t b_slot = has_rhs ? state.eff_b[i] : 0;
            if (has_rhs) state.add_read(task, b_slot);
            const bool has_aux = ScheduleState::has_c(s);
            const uint64_t c_slot = has_aux ? state.eff_c[i] : 0;
            if (has_aux) state.add_read(task, c_slot);
            task.writes.push_back(i);
            task.stream0_only = pool_active || (s.op == HE_MATMUL) || uses_reduce_scratch(s);
            const HemeSpec spec_copy = s;
            const float *pa = slots[a_slot].data;
            const float *pb = has_rhs ? slots[b_slot].data : nullptr;
            const float *pc = has_aux ? slots[c_slot].data : nullptr;
            float *out = slots[i].data;
            task.run = [this, spec_copy, pa, pb, pc, out](cudaStream_t st, unsigned st_idx) {
                return compute_on(st, st_idx, spec_copy, pa, pb, pc, out);
            };
            state.emit(std::move(task));
            ++i;
        }

        if (!training && eff_elide) record_forward_mask(count, fwd_phase, state.elided_slots);

        if (training) {
            for (size_t u = 0; u < changes; ++u) {
                const uint64_t src = updates[u].source;
                if (!state.checked[src]) {
                    FusedTask task;
                    state.add_read(task, src);
                    task.stream0_only = pool_active;
                    const float *pdata = slots[src].data;
                    const uint64_t n = slots[src].spec.count;
                    task.run = [this, pdata, n](cudaStream_t st, unsigned) {
                        return check_on(st, pdata, n);
                    };
                    state.emit(std::move(task));
                }
            }
        }

        HE_TRY(dispatch_dag<num_streams>(
            state.tasks, count, stream, side_streams,
            [this](size_t idx, int &err) { return get_event(idx, err); }));
        if (training) return stage_validation(slots[objective].data);
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t phase) {
        return execute_schedule(slots, count, false, true, nullptr, 0, 0, phase);
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_schedule(slots, count, false, false, nullptr, 0, 0, 0);
    }

    int begin_profile(const Slot *slots, uint64_t count) {
        return ensure_cast_scratch_for(slots, count);
    }

    int profile_step(const Slot *, uint64_t, const HemeSpec &s,
                     const float *a, const float *b, const float *c, float *out,
                     uint64_t *elapsed_ns) {
        if (!prof_ev0) HE_TRY(status(cudaEventCreate(&prof_ev0)));
        if (!prof_ev1) HE_TRY(status(cudaEventCreate(&prof_ev1)));
        HE_TRY(status(cudaEventRecord(prof_ev0, stream)));
        HE_TRY(compute_on(stream, 0, s, a, b, c, out));
        HE_TRY(status(cudaEventRecord(prof_ev1, stream)));
        HE_TRY(status(cudaEventSynchronize(prof_ev1)));
        float ms = 0.0f;
        HE_TRY(status(cudaEventElapsedTime(&ms, prof_ev0, prof_ev1)));
        *elapsed_ns = ms > 0.0f ? static_cast<uint64_t>(ms * 1.0e6f + 0.5f) : 0ULL;
        return HE_OK;
    }

    static int allreduce_mean(Cuda **runtimes, float **buffers, size_t world_size, uint64_t count) {
        return nccl_allreduce_mean(runtimes, buffers, world_size, count);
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
