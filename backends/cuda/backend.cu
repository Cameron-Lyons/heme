// CUDA runtime lifecycle, ABI v4 native typed storage, cuBLASLt FP16/BF16/FP8,
// WMMA/varlen/Dh=256 FlashAttention, PagedAttention, quantized/Conv3d/MoE kernels,
// custom op hooks, overlapped multi-node NCCL collectives, and `heme_backend_v1` export.
#include "dag.cuh"
#include "../common/dlpack_util.hpp"
#include "../common/engine.hpp"
#include "fusion.cuh"
#include "gemm.hpp"
#include "gemm_lt.cuh"
#include "graph_cache.hpp"
#include "nccl.cuh"
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace heme {

enum class CudaBufKind : uint8_t {
    Owned = 0,
    ImportedIpc = 1,
    ImportedDlpack = 2
};

struct CudaBufStorage {
    int32_t device = -1;
    void *ptr = nullptr;
    uint64_t count = 0;
    uint32_t dtype = HE_DTYPE_F32;
    uint64_t byte_size = 0;
    CudaBufKind kind = CudaBufKind::Owned;
    DLManagedTensor *dl_owner = nullptr;

    ~CudaBufStorage() {
        if (kind == CudaBufKind::ImportedDlpack) {
            if (dl_owner && dl_owner->deleter) dl_owner->deleter(dl_owner);
            return;
        }
        if (!ptr) return;
        if (device >= 0 && cudaSetDevice(device) != cudaSuccess) return;
        if (kind == CudaBufKind::ImportedIpc) {
            (void)cudaIpcCloseMemHandle(ptr);
        } else {
            (void)cudaFree(ptr);
        }
        ptr = nullptr;
    }
};

struct CudaBufHandle {
    std::shared_ptr<CudaBufStorage> storage;
};

struct CudaDlpackManager {
    std::shared_ptr<CudaBufStorage> storage;
    int64_t shape[HEME_RANK]{};
};

inline void cuda_dlpack_deleter(DLManagedTensor *self) {
    if (!self) return;
    delete static_cast<CudaDlpackManager *>(self->manager_ctx);
    delete self;
}

inline int matmul_f64(cublasHandle_t blas, const HemeSpec &s,
                      const double *a, const double *b, double *out) {
    const int m = static_cast<int>(s.rows);
    const int n = static_cast<int>(s.cols);
    const int k = static_cast<int>(s.inner);
    const uint64_t lhs_size = s.rows * s.inner;
    const uint64_t rhs_size = s.inner * s.cols;
    const uint64_t dst_size = s.rows * s.cols;
    const uint64_t batches = s.count / dst_size;
    const double alpha = 1.0, beta = 0.0;
    auto multiply = [&](const double *lhs, const double *rhs, double *dst, int rows) {
        return cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, rows, k, &alpha,
                           rhs, n, lhs, k, &beta, dst, n) == CUBLAS_STATUS_SUCCESS
                   ? HE_OK
                   : HE_BLAS;
    };
    if (batches == 1) return multiply(a, b, out, m);
    const auto layout = batch_layout(s);
    if (layout == BatchLayout::SharedRight && batches <= static_cast<uint64_t>(INT_MAX) / s.rows) {
        return multiply(a, b, out, static_cast<int>(batches * s.rows));
    }
    if (layout == BatchLayout::Paired && batches <= static_cast<uint64_t>(INT_MAX)) {
        return cublasDgemmStridedBatched(
                   blas, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                   b, n, rhs_size, a, k, lhs_size, &beta, out, n, dst_size,
                   static_cast<int>(batches)) == CUBLAS_STATUS_SUCCESS
                   ? HE_OK
                   : HE_BLAS;
    }
    for (uint64_t bi = 0; bi < batches; ++bi) {
        const double *lhs = a + offset(s, bi, s.left) * lhs_size;
        const double *rhs = b + offset(s, bi, s.right) * rhs_size;
        HE_TRY(multiply(lhs, rhs, out + bi * dst_size, m));
    }
    return HE_OK;
}

struct Cuda {
    static constexpr bool supports_typed_objective = true;
    static constexpr unsigned num_streams = 4;
    static constexpr uint32_t max_mlp2_parts = 48;
    static constexpr size_t max_stage_bytes = 16ULL * 1024 * 1024;

    struct ForwardMask {
        uint64_t count = 0;
        uint8_t phase = 0;
        std::vector<uint8_t> elided;
    };

    struct CustomOpEntry {
        std::string name;
        HemeCustomOpFn fn = nullptr;
        void *user_data = nullptr;
    };

    int device = -1;
    int cc_major = 7;
    int cc_minor = 5;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    uint32_t storage_dtype = HE_DTYPE_F32;
    bool pool_active = false;
    cudaStream_t stream = nullptr;
    cudaStream_t side_streams[num_streams - 1]{};
    cudaStream_t comm_stream = nullptr;
    cudaEvent_t comm_ready_ev = nullptr;
    cudaEvent_t comm_done_ev = nullptr;
    cudaEvent_t async_in_ev = nullptr;
    cudaEvent_t async_out_ev = nullptr;
    bool comm_pending = false;
    std::vector<cudaEvent_t> event_pool;
    cublasHandle_t blas = nullptr;
    CublasLtEngine lt{};
    int *invalid = nullptr;
    int *mlp2_done = nullptr;
    double *reduce_scratch = nullptr;
    float *mlp2_scratch = nullptr;
    size_t mlp2_scratch_floats = 0;
    // Reusable per-stream FP32 compute staging buffers for non-matmul ops on native FP16/BF16/FP8 slots.
    float *f32_tmp_a[num_streams]{};
    float *f32_tmp_b[num_streams]{};
    float *f32_tmp_c[num_streams]{};
    float *f32_tmp_out[num_streams]{};
    size_t f32_tmp_cap[num_streams]{};
    HostValidation *host_val = nullptr;
    HostValidation *dev_val = nullptr;
    bool mapped_val = false;
    uint8_t *host_stage = nullptr;
    size_t host_stage_bytes = 0;
    cudaEvent_t stage_done_ev = nullptr;
    bool stage_busy = false;
    cudaEvent_t prof_ev0 = nullptr;
    cudaEvent_t prof_ev1 = nullptr;
    GraphCache graph_cache{};
    std::vector<ForwardMask> forward_masks;
    std::vector<CustomOpEntry> custom_ops;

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

    // --- Device, stream, comm-stream, options and memory lifecycle ---

    int activate() { return status(cudaSetDevice(device)); }

    int begin_comm() {
        HE_TRY(activate());
        HE_TRY(status(cudaEventRecord(comm_ready_ev, stream)));
        return status(cudaStreamWaitEvent(comm_stream, comm_ready_ev, 0));
    }

    int end_comm() {
        HE_TRY(activate());
        HE_TRY(status(cudaEventRecord(comm_done_ev, comm_stream)));
        comm_pending = true;
        return status(cudaStreamWaitEvent(stream, comm_done_ev, 0));
    }

    int apply_blas_math_mode() {
        cublasMath_t mode = CUBLAS_PEDANTIC_MATH;
        if (math_mode == HE_MATH_TF32) {
            mode = cc_major >= 8 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH;
        } else if (math_mode >= HE_MATH_FP16) {
            mode = CUBLAS_DEFAULT_MATH;
        }
        return cublasSetMathMode(blas, mode) == CUBLAS_STATUS_SUCCESS ? HE_OK : HE_BLAS;
    }

    int set_options(const HemeSessionOptions *opt) {
        const uint32_t next_mode = opt->math_mode;
        const uint32_t next_storage = opt->storage_dtype;
        if (next_mode != math_mode || next_storage != storage_dtype) {
            HE_TRY(sync());
            graph_cache.destroy();
            forward_masks.clear();
            math_mode = next_mode;
            storage_dtype = next_storage;
            HE_TRY(apply_blas_math_mode());
            lt.configure(math_mode, cc_major, cc_minor);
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
        int major = 7, minor = 5;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess) {
            cc_major = major;
        }
        if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess) {
            cc_minor = minor;
        }
        HE_TRY(status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)));
        for (unsigned s = 0; s < num_streams - 1; ++s) {
            HE_TRY(status(cudaStreamCreateWithFlags(&side_streams[s], cudaStreamNonBlocking)));
        }
        HE_TRY(status(cudaStreamCreateWithFlags(&comm_stream, cudaStreamNonBlocking)));
        HE_TRY(status(cudaEventCreateWithFlags(&comm_ready_ev, cudaEventDisableTiming)));
        HE_TRY(status(cudaEventCreateWithFlags(&comm_done_ev, cudaEventDisableTiming)));
        HE_TRY(status(cudaEventCreateWithFlags(&async_in_ev, cudaEventDisableTiming)));
        HE_TRY(status(cudaEventCreateWithFlags(&async_out_ev, cudaEventDisableTiming)));
        HE_TRY(status(cudaEventCreateWithFlags(&stage_done_ev, cudaEventDisableTiming)));
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
            return HE_BLAS;
        }
        HE_TRY(apply_blas_math_mode());
        HE_TRY(lt.init());
        lt.configure(math_mode, cc_major, cc_minor);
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
        if (device >= 0 && cudaSetDevice(device) != cudaSuccess) return;
        if (comm_stream) cudaStreamSynchronize(comm_stream);
        if (stream) cudaStreamSynchronize(stream);
        graph_cache.destroy();
        if (prof_ev1) cudaEventDestroy(prof_ev1);
        if (prof_ev0) cudaEventDestroy(prof_ev0);
        if (stage_done_ev) cudaEventDestroy(stage_done_ev);
        if (async_out_ev) cudaEventDestroy(async_out_ev);
        if (async_in_ev) cudaEventDestroy(async_in_ev);
        if (comm_done_ev) cudaEventDestroy(comm_done_ev);
        if (comm_ready_ev) cudaEventDestroy(comm_ready_ev);
        for (cudaEvent_t ev : event_pool) cudaEventDestroy(ev);
        for (unsigned s = 0; s < num_streams; ++s) {
            if (f32_tmp_a[s]) cudaFree(f32_tmp_a[s]);
            if (f32_tmp_b[s]) cudaFree(f32_tmp_b[s]);
            if (f32_tmp_c[s]) cudaFree(f32_tmp_c[s]);
            if (f32_tmp_out[s]) cudaFree(f32_tmp_out[s]);
        }
        if (host_stage) cudaFreeHost(host_stage);
        if (mlp2_scratch) cudaFree(mlp2_scratch);
        if (dev_val && !mapped_val) cudaFree(dev_val);
        if (host_val) cudaFreeHost(host_val);
        if (reduce_scratch) cudaFree(reduce_scratch);
        if (mlp2_done) cudaFree(mlp2_done);
        if (invalid) cudaFree(invalid);
        lt.destroy();
        if (blas) cublasDestroy(blas);
        if (comm_stream) cudaStreamDestroy(comm_stream);
        for (unsigned s = 0; s < num_streams - 1; ++s) {
            if (side_streams[s]) cudaStreamDestroy(side_streams[s]);
        }
        if (stream) cudaStreamDestroy(stream);
    }

    int ensure_f32_tmp(unsigned st_idx, size_t needed_floats) {
        if (needed_floats == 0 || f32_tmp_cap[st_idx] >= needed_floats) return HE_OK;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            return HE_ALLOC;
        }
        if (f32_tmp_a[st_idx]) {
            invalidate_caches();
            cudaFree(f32_tmp_a[st_idx]); f32_tmp_a[st_idx] = nullptr;
            cudaFree(f32_tmp_b[st_idx]); f32_tmp_b[st_idx] = nullptr;
            cudaFree(f32_tmp_c[st_idx]); f32_tmp_c[st_idx] = nullptr;
            cudaFree(f32_tmp_out[st_idx]); f32_tmp_out[st_idx] = nullptr;
            f32_tmp_cap[st_idx] = 0;
        }
        const size_t bytes = needed_floats * sizeof(float);
        HE_TRY(status(cudaMalloc(&f32_tmp_a[st_idx], bytes)));
        HE_TRY(status(cudaMalloc(&f32_tmp_b[st_idx], bytes)));
        HE_TRY(status(cudaMalloc(&f32_tmp_c[st_idx], bytes)));
        HE_TRY(status(cudaMalloc(&f32_tmp_out[st_idx], bytes)));
        f32_tmp_cap[st_idx] = needed_floats;
        return HE_OK;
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

    int sync() {
        if (comm_pending) {
            HE_TRY(status(cudaStreamSynchronize(comm_stream)));
            comm_pending = false;
        }
        const int rc = status(cudaStreamSynchronize(stream));
        stage_busy = false;
        return rc;
    }
    int allocate(float **ptr, size_t n) { return status(cudaMalloc(ptr, n * sizeof(float))); }
    void release(float *ptr) { cudaFree(ptr); }
    int allocate_bytes(void **ptr, size_t bytes) {
        return status(cudaMalloc(ptr, bytes > 0 ? bytes : 1));
    }
    void release_bytes(void *ptr) { cudaFree(ptr); }

    int wait_stage_idle() {
        if (!stage_busy) return HE_OK;
        const int rc = status(cudaEventSynchronize(stage_done_ev));
        stage_busy = false;
        return rc;
    }

    void ensure_host_stage(size_t needed_bytes) {
        const size_t want = needed_bytes < max_stage_bytes ? needed_bytes : max_stage_bytes;
        if (want == 0 || host_stage_bytes >= want) return;
        if (stage_busy) {
            (void)cudaEventSynchronize(stage_done_ev);
            stage_busy = false;
        }
        uint8_t *buf = nullptr;
        if (cudaHostAlloc(&buf, want, cudaHostAllocDefault) == cudaSuccess && buf) {
            if (host_stage) cudaFreeHost(host_stage);
            host_stage = buf;
            host_stage_bytes = want;
        } else {
            cudaGetLastError();
        }
    }

    template <bool ToDevice>
    int staged_memcpy_bytes(void *dst, const void *src, size_t bytes) {
        if (bytes == 0) return HE_OK;
        ensure_host_stage(bytes);
        constexpr cudaMemcpyKind kind = ToDevice ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        if (host_stage && host_stage_bytes > 0) {
            size_t off = 0;
            auto *d_u8 = static_cast<uint8_t *>(dst);
            const auto *s_u8 = static_cast<const uint8_t *>(src);
            while (off < bytes) {
                const size_t chunk = (bytes - off) < host_stage_bytes ? (bytes - off) : host_stage_bytes;
                if constexpr (ToDevice) {
                    HE_TRY(wait_stage_idle());
                    std::memcpy(host_stage, s_u8 + off, chunk);
                    HE_TRY(status(cudaMemcpyAsync(d_u8 + off, host_stage, chunk, kind, stream)));
                    HE_TRY(status(cudaEventRecord(stage_done_ev, stream)));
                    stage_busy = true;
                } else {
                    HE_TRY(wait_stage_idle());
                    HE_TRY(status(cudaMemcpyAsync(host_stage, s_u8 + off, chunk, kind, stream)));
                    HE_TRY(sync());
                    std::memcpy(d_u8 + off, host_stage, chunk);
                }
                off += chunk;
            }
            return HE_OK;
        }
        HE_TRY(status(cudaMemcpyAsync(dst, src, bytes, kind, stream)));
        return sync();
    }

    int write(float *dst, const float *src, size_t n) {
        return staged_memcpy_bytes<true>(dst, src, n * sizeof(float));
    }
    int read(const float *src, float *dst, size_t n) {
        return staged_memcpy_bytes<false>(dst, src, n * sizeof(float));
    }
    int write_bytes(void *dst, const uint8_t *src, size_t bytes) {
        return staged_memcpy_bytes<true>(dst, src, bytes);
    }
    int read_bytes(const void *src, uint8_t *dst, size_t bytes) {
        return staged_memcpy_bytes<false>(dst, src, bytes);
    }

    int register_custom_op(const char *name, HemeCustomOpFn fn, void *user_data,
                           uint64_t *op_id_out) {
        for (size_t i = 0; i < custom_ops.size(); ++i) {
            if (custom_ops[i].name == name) {
                custom_ops[i].fn = fn;
                custom_ops[i].user_data = user_data;
                *op_id_out = static_cast<uint64_t>(i + 1);
                return HE_OK;
            }
        }
        custom_ops.push_back(CustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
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

    int check_slot_on(cudaStream_t st, const Slot &slot) {
        if (slot.dtype == HE_DTYPE_F32) return check_on(st, slot.data, slot.spec.count);
        if (!is_float_dtype(slot.dtype)) return HE_OK;
        const unsigned blocks = grid_size((slot.spec.count + block_size - 1) / block_size);
        finite_typed_kernel<<<blocks, block_size, 0, st>>>(
            slot.dtype, slot.raw(), slot.spec.count, invalid);
        return status(cudaGetLastError());
    }

    int stage_validation(const float *objective) {
        pack_validation_kernel<<<1, 1, 0, stream>>>(invalid, objective, dev_val);
        HE_TRY(status(cudaGetLastError()));
        if (mapped_val) return HE_OK;
        return status(cudaMemcpyAsync(host_val, dev_val, sizeof(HostValidation),
                                      cudaMemcpyDeviceToHost, stream));
    }

    int stage_validation_slot(const Slot &obj) {
        if (obj.dtype == HE_DTYPE_F32) return stage_validation(obj.data);
        pack_validation_typed_kernel<<<1, 1, 0, stream>>>(invalid, obj.dtype, obj.raw(), dev_val);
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

    int launch_matmul_typed(cudaStream_t st, unsigned st_idx, const HemeSpec &s,
                            uint32_t a_dtype, uint32_t b_dtype, uint32_t out_dtype,
                            const void *a, const void *b, void *out) {
        const uint64_t M = s.rows, N = s.cols, K = s.inner;
        const uint64_t lhs_size = M * K;
        const uint64_t rhs_size = K * N;
        const uint64_t dst_size = M * N;
        const uint64_t batches = s.count / dst_size;
        const auto layout = batches == 1 ? BatchLayout::Paired : batch_layout(s);
        const bool all_f32 =
            a_dtype == HE_DTYPE_F32 && b_dtype == HE_DTYPE_F32 && out_dtype == HE_DTYPE_F32;

        auto try_lt = [&](int m, int nb, const void *pa, const void *pb, void *po) -> int {
            const int rc = lt.run_gemm_typed(st, st_idx, m, int(N), int(K), nb,
                                             false, false, LT_EPI_NONE,
                                             a_dtype, b_dtype, out_dtype, pa, pb, nullptr, po);
            if (rc == HE_OK) return HE_OK;
            return (all_f32 && st_idx == 0)
                ? matmul(blas, s, static_cast<const float *>(a), static_cast<const float *>(b),
                         static_cast<float *>(out))
                : HE_BLAS;
        };

        if (batches == 1) return try_lt(int(M), 1, a, b, out);
        if (layout == BatchLayout::SharedRight && batches <= static_cast<uint64_t>(INT_MAX) / M) {
            return try_lt(int(batches * M), 1, a, b, out);
        }
        if (layout == BatchLayout::Paired && batches <= static_cast<uint64_t>(INT_MAX)) {
            return try_lt(int(M), int(batches), a, b, out);
        }
        if (!all_f32 || lt.uses_low_precision_cast()) {
            uint64_t a_elem_b = 0, b_elem_b = 0, o_elem_b = 0;
            dtype_byte_size(a_dtype, lhs_size, a_elem_b);
            dtype_byte_size(b_dtype, rhs_size, b_elem_b);
            dtype_byte_size(out_dtype, dst_size, o_elem_b);
            const auto *a_u8 = static_cast<const uint8_t *>(a);
            const auto *b_u8 = static_cast<const uint8_t *>(b);
            auto *o_u8 = static_cast<uint8_t *>(out);
            for (uint64_t bi = 0; bi < batches; ++bi) {
                const void *lhs = a_u8 + offset(s, bi, s.left) * a_elem_b;
                const void *rhs = b_u8 + offset(s, bi, s.right) * b_elem_b;
                HE_TRY(try_lt(int(M), 1, lhs, rhs, o_u8 + bi * o_elem_b));
            }
            return HE_OK;
        }
        return matmul(blas, s, static_cast<const float *>(a), static_cast<const float *>(b),
                      static_cast<float *>(out));
    }

    int launch_matmul(cudaStream_t st, unsigned st_idx, const HemeSpec &s,
                      const float *a, const float *b, float *out) {
        return launch_matmul_typed(st, st_idx, s, HE_DTYPE_F32, HE_DTYPE_F32, HE_DTYPE_F32,
                                   a, b, out);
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
            } else if (s.inner == 1 && s.cols > 2048 && (s.cols & 3ULL) == 0ULL &&
                       aligned16(a) && aligned16(out)) {
                launch_softmax_wide_vec4(st, rows, s.cols, a, out, nullptr);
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
            if (s.inner == 1 && s.cols >= 32 && s.cols <= 1024) {
                const dim3 block(warp_size, 4);
                const unsigned blocks = grid_size((s.rows + 3ULL) / 4ULL);
                topk_indices_warp_smem_kernel<<<blocks, block, 0, st>>>(
                    s.rows, s.cols, s.left[0], s.flags != 0, a, out);
                return status(cudaGetLastError());
            }
            if (s.inner == 1 && s.cols > 1024) {
                const unsigned threads = row_threads(s.rows, s.cols);
                topk_indices_block_kernel<<<grid_size(s.rows), threads, 0, st>>>(
                    s.rows, s.cols, s.left[0], s.flags != 0, a, out);
                return status(cudaGetLastError());
            }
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

    // --- ABI v4 typed slot dispatch (native low-precision, quantized, Conv3d, MoE, PagedAttn, Custom) ---

    int compute_slot_on(cudaStream_t st, unsigned st_idx, const Slot *slots, uint64_t idx,
                        uint64_t a_slot, uint64_t b_slot, uint64_t c_slot) {
        const auto &dst = slots[idx];
        const auto &s = dst.spec;
        if (s.op == HE_CAST) {
            return launch_cast(st, slots[a_slot].dtype, dst.dtype, s.count,
                               slots[a_slot].raw(), dst.raw());
        }
        if (s.op == HE_COPY) {
            return status(cudaMemcpyAsync(dst.raw(), slots[a_slot].raw(),
                                          static_cast<size_t>(dst.byte_size),
                                          cudaMemcpyDeviceToDevice, st));
        }
        if (s.op == HE_QMATMUL) {
            const bool has_c = has_c_operand(s);
            launch_qmatmul(st, s, slots[a_slot].dtype, dst.dtype,
                           has_c ? slots[c_slot].spec.count : 0,
                           slots[a_slot].raw(), slots[b_slot].raw(),
                           has_c ? slots[c_slot].raw() : nullptr, dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_CONV3D) {
            const bool has_bias = (s.flags & 1ULL) != 0;
            Conv3dParams cp{};
            cp.N = static_cast<uint32_t>(s.dims[0]);
            cp.D = static_cast<uint32_t>(s.dims[1]);
            cp.H = static_cast<uint32_t>(s.dims[2]);
            cp.W = static_cast<uint32_t>(s.dims[3]);
            cp.C_in = static_cast<uint32_t>(s.dims[4]);
            cp.out_D = static_cast<uint32_t>(s.dims[5]);
            cp.out_H = static_cast<uint32_t>(s.dims[6]);
            cp.out_W = static_cast<uint32_t>(s.dims[7]);
            cp.C_out = static_cast<uint32_t>(s.dims[8]);
            cp.kD = static_cast<uint32_t>(s.left[0]);
            cp.kH = static_cast<uint32_t>(s.left[1]);
            cp.kW = static_cast<uint32_t>(s.left[2]);
            cp.sd = static_cast<uint32_t>(s.left[3]);
            cp.sh = static_cast<uint32_t>(s.left[4]);
            cp.sw = static_cast<uint32_t>(s.left[5]);
            cp.pd = static_cast<uint32_t>(s.left[6]);
            cp.ph = static_cast<uint32_t>(s.left[7]);
            cp.pw = static_cast<uint32_t>(s.left[8]);
            cp.dd = static_cast<uint32_t>(s.left[9] ? s.left[9] : 1);
            cp.dh = static_cast<uint32_t>(s.left[10] ? s.left[10] : 1);
            cp.dw = static_cast<uint32_t>(s.left[11] ? s.left[11] : 1);
            cp.groups = static_cast<uint32_t>(s.left[12] ? s.left[12] : 1);
            cp.x_dtype = slots[a_slot].dtype;
            cp.w_dtype = slots[b_slot].dtype;
            cp.b_dtype = has_bias ? slots[c_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            cp.out_dtype = dst.dtype;
            launch_conv3d(st, cp, slots[a_slot].raw(), slots[b_slot].raw(),
                          has_bias ? slots[c_slot].raw() : nullptr, dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_GROUPED_GEMM) {
            HE_TRY(status(cudaMemsetAsync(dst.raw(), 0, static_cast<size_t>(dst.byte_size), st)));
            launch_grouped_gemm(st, static_cast<uint32_t>(s.dims[0]), s.rows, s.cols, s.inner,
                                (s.flags & 1ULL) != 0,
                                slots[a_slot].dtype, slots[b_slot].dtype,
                                slots[c_slot].dtype, dst.dtype,
                                slots[a_slot].raw(), slots[b_slot].raw(),
                                slots[c_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_PAGED_ATTN) {
            PagedAttnParams pp{};
            pp.num_seqs = static_cast<uint32_t>(s.dims[0]);
            pp.Hq = static_cast<uint32_t>(s.dims[1]);
            pp.Hkv = static_cast<uint32_t>(s.dims[2]);
            pp.Dh = static_cast<uint32_t>(s.dims[3]);
            pp.num_blocks = static_cast<uint32_t>(s.dims[4]);
            pp.block_size = static_cast<uint32_t>(s.dims[5]);
            pp.max_blocks_per_seq = static_cast<uint32_t>(s.dims[6]);
            pp.sliding_window = static_cast<uint32_t>(s.dims[7]);
            pp.scale = s.flags ? bits_to_float(static_cast<uint32_t>(s.flags))
                               : (1.0f / std::sqrt(static_cast<float>(pp.Dh)));
            pp.q_dtype = slots[a_slot].dtype;
            pp.kv_dtype = slots[b_slot].dtype;
            pp.meta_dtype = slots[c_slot].dtype;
            pp.out_dtype = dst.dtype;
            launch_paged_attn(st, pp, slots[a_slot].raw(), slots[b_slot].raw(),
                              slots[c_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_OP_FLASH_ATTN_VARLEN) {
            const uint32_t num_seqs = static_cast<uint32_t>(s.dims[0]);
            const uint32_t max_seqlen_q = static_cast<uint32_t>(s.dims[1]);
            const uint32_t Hq = static_cast<uint32_t>(s.dims[2]);
            const uint32_t Hkv = static_cast<uint32_t>(s.dims[3]);
            const uint32_t Dh = static_cast<uint32_t>(s.dims[4]);
            const uint64_t total_k = s.dims[6];
            const int32_t window_size = static_cast<int32_t>(s.dims[7]);
            const uint32_t scale_bits = static_cast<uint32_t>(s.flags & 0xffffffffULL);
            const float scale = scale_bits ? bits_to_float(scale_bits)
                                           : (1.0f / std::sqrt(static_cast<float>(Dh)));
            const bool causal = ((s.flags >> 32) & 1ULL) != 0;
            const float dropout_p = bits_to_float(static_cast<uint32_t>(s.left[0] & 0xffffffffULL));
            const uint64_t dropout_seed = s.left[1];
            HE_TRY(status(cudaMemsetAsync(dst.raw(), 0, static_cast<size_t>(dst.byte_size), st)));
            launch_flash_attn_varlen_slot(
                st, num_seqs, max_seqlen_q, Hq, Hkv, Dh, total_k,
                slots[a_slot].dtype, slots[b_slot].dtype, slots[c_slot].dtype, dst.dtype,
                slots[a_slot].raw(), slots[b_slot].raw(), slots[c_slot].raw(),
                scale, window_size, causal, dropout_p, dropout_seed, dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_CUSTOM) {
            if (s.flags == 0 || s.flags > custom_ops.size()) return HE_INVALID;
            const auto &entry = custom_ops[static_cast<size_t>(s.flags - 1)];
            const bool has_a = has_a_operand(s);
            const bool has_b = has_b_operand(s);
            const bool has_c = has_c_operand(s);
            HemeCustomOpArgs args{};
            args.spec = &s;
            args.a = has_a ? slots[a_slot].raw() : nullptr;
            args.b = has_b ? slots[b_slot].raw() : nullptr;
            args.c = has_c ? slots[c_slot].raw() : nullptr;
            args.out = dst.raw();
            args.a_dtype = has_a ? slots[a_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            args.b_dtype = has_b ? slots[b_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            args.c_dtype = has_c ? slots[c_slot].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
            args.out_dtype = dst.dtype;
            args.a_count = has_a ? slots[a_slot].spec.count : 0;
            args.b_count = has_b ? slots[b_slot].spec.count : 0;
            args.c_count = has_c ? slots[c_slot].spec.count : 0;
            args.stream = static_cast<void *>(st);
            args.device = device;
            return entry.fn(&args, entry.user_data);
        }
        if (s.op == HE_MATMUL) {
            if (slots[a_slot].dtype == HE_DTYPE_F64 && slots[b_slot].dtype == HE_DTYPE_F64 &&
                dst.dtype == HE_DTYPE_F64 && st_idx == 0) {
                return matmul_f64(blas, s, static_cast<const double *>(slots[a_slot].raw()),
                                  static_cast<const double *>(slots[b_slot].raw()),
                                  static_cast<double *>(dst.raw()));
            }
            return launch_matmul_typed(st, st_idx, s,
                                       slots[a_slot].dtype, slots[b_slot].dtype, dst.dtype,
                                       slots[a_slot].raw(), slots[b_slot].raw(), dst.raw());
        }

        const bool has_a = has_a_operand(s);
        const bool has_b = has_b_operand(s);
        const bool has_c = has_c_operand(s);
        const bool all_f32 =
            dst.dtype == HE_DTYPE_F32 &&
            (!has_a || slots[a_slot].dtype == HE_DTYPE_F32) &&
            (!has_b || slots[b_slot].dtype == HE_DTYPE_F32) &&
            (!has_c || slots[c_slot].dtype == HE_DTYPE_F32);
        if (all_f32) {
            return compute_on(st, st_idx, s,
                              has_a ? slots[a_slot].data : nullptr,
                              has_b ? slots[b_slot].data : nullptr,
                              has_c ? slots[c_slot].data : nullptr, dst.data);
        }

        // Native typed structural / indexing / scatter / gather / TopK kernels
        // (zero float32 truncation on I64/I32 indices or F64/I64/I32/F16/BF16/FP8 values!).
        if (s.op == HE_SELECT) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            select_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.count, slots[a_slot].dtype, slots[b_slot].dtype, slots[c_slot].dtype, dst.dtype,
                slots[a_slot].raw(), slots[b_slot].raw(), slots[c_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_SLICE) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            slice_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.left[1], s.cols, s.left[2], s.inner,
                slots[a_slot].dtype, dst.dtype, slots[a_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_CONCAT) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            concat_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.left[1], s.inner,
                slots[a_slot].dtype, slots[b_slot].dtype, dst.dtype,
                slots[a_slot].raw(), slots[b_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_PAD) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            pad_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.cols, s.left[0], s.left[1], s.left[2],
                static_cast<uint32_t>(s.flags), s.inner,
                slots[a_slot].dtype, dst.dtype, slots[a_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_GATHER_AXIS) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            gather_axis_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.cols, s.inner,
                slots[a_slot].dtype, slots[b_slot].dtype, dst.dtype,
                slots[a_slot].raw(), slots[b_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_SCATTER_ADD) {
            if (slots[a_slot].dtype == dst.dtype) {
                HE_TRY(status(cudaMemcpyAsync(dst.raw(), slots[a_slot].raw(),
                                              static_cast<size_t>(dst.byte_size),
                                              cudaMemcpyDeviceToDevice, st)));
            } else {
                HE_TRY(launch_cast(st, slots[a_slot].dtype, dst.dtype, s.count,
                                   slots[a_slot].raw(), dst.raw()));
            }
            const uint64_t work = s.rows * s.cols * s.inner;
            const unsigned blocks = grid_size((work + block_size - 1) / block_size);
            scatter_add_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.cols, s.inner,
                slots[b_slot].dtype, slots[c_slot].dtype, dst.dtype,
                slots[b_slot].raw(), slots[c_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_INDEX_SELECT) {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            index_select_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.cols, s.inner,
                slots[a_slot].dtype, slots[b_slot].dtype, dst.dtype,
                slots[a_slot].raw(), slots[b_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_INDEX_ADD) {
            if (slots[a_slot].dtype == dst.dtype) {
                HE_TRY(status(cudaMemcpyAsync(dst.raw(), slots[a_slot].raw(),
                                              static_cast<size_t>(dst.byte_size),
                                              cudaMemcpyDeviceToDevice, st)));
            } else {
                HE_TRY(launch_cast(st, slots[a_slot].dtype, dst.dtype, s.count,
                                   slots[a_slot].raw(), dst.raw()));
            }
            const uint64_t work = s.rows * s.cols * s.inner;
            const unsigned blocks = grid_size((work + block_size - 1) / block_size);
            index_add_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.left[0], s.cols, s.inner,
                slots[b_slot].dtype, slots[c_slot].dtype, dst.dtype,
                slots[b_slot].raw(), slots[c_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }
        if (s.op == HE_TOPK_INDICES) {
            const uint64_t slices = s.rows * s.inner;
            const unsigned blocks = grid_size((slices + block_size - 1) / block_size);
            topk_indices_typed_kernel<<<blocks, block_size, 0, st>>>(
                s.rows, s.cols, s.left[0], s.inner, s.flags != 0,
                slots[a_slot].dtype, dst.dtype, slots[a_slot].raw(), dst.raw());
            return status(cudaGetLastError());
        }

        // Native IEEE-754 F64 compute path (zero f32 truncation).
        if (has_a && slots[a_slot].dtype == HE_DTYPE_F64 &&
            (!has_b || slots[b_slot].dtype == HE_DTYPE_F64) &&
            (dst.dtype == HE_DTYPE_F64 || is_reduce_op(s.op))) {
            if (is_reduce_op(s.op)) {
                reduce_f64_kernel<<<grid_size(s.count), row_threads(s.count, s.cols), 0, st>>>(
                    s, dst.dtype, static_cast<const double *>(slots[a_slot].raw()), dst.raw());
                return status(cudaGetLastError());
            }
            if (dst.dtype == HE_DTYPE_F64 &&
                (is_unary_op(s.op) || is_binary_op(s.op) || s.op == HE_GATHER)) {
                const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
                if (is_ext_unary_op(s.op) || s.op == HE_POW) {
                    map_f64_ext_kernel<<<blocks, block_size, 0, st>>>(
                        s, static_cast<const double *>(slots[a_slot].raw()),
                        has_b ? static_cast<const double *>(slots[b_slot].raw()) : nullptr,
                        static_cast<double *>(dst.raw()));
                } else {
                    map_f64_basic_kernel<<<blocks, block_size, 0, st>>>(
                        s, static_cast<const double *>(slots[a_slot].raw()),
                        has_b ? static_cast<const double *>(slots[b_slot].raw()) : nullptr,
                        static_cast<double *>(dst.raw()));
                }
                return status(cudaGetLastError());
            }
        }

        // Native exact integer compute path for I64/I32/I16/I8/U64/U32/U16/U8/BOOL (zero f32 truncation!).
        const bool int_inputs =
            has_a && (is_int_dtype(slots[a_slot].dtype) || slots[a_slot].dtype == HE_DTYPE_BOOL) &&
            (!has_b || is_int_dtype(slots[b_slot].dtype) || slots[b_slot].dtype == HE_DTYPE_BOOL);
        if (int_inputs) {
            if (is_reduce_op(s.op)) {
                const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
                reduce_int_kernel<<<blocks, block_size, 0, st>>>(
                    s, slots[a_slot].dtype, dst.dtype, slots[a_slot].raw(), dst.raw());
                return status(cudaGetLastError());
            }
            const bool exact_int_op =
                s.op == HE_GATHER || s.op == HE_COPY || s.op == HE_NEG || s.op == HE_SQUARE ||
                s.op == HE_RELU || s.op == HE_POSITIVE || s.op == HE_ABS || s.op == HE_SIGN ||
                s.op == HE_FLOOR || s.op == HE_CEIL || s.op == HE_ROUND || is_binary_op(s.op);
            if (exact_int_op && (is_int_dtype(dst.dtype) || dst.dtype == HE_DTYPE_BOOL)) {
                const bool use_u =
                    is_unsigned_int_dtype(slots[a_slot].dtype) &&
                    (!has_b || is_unsigned_int_dtype(slots[b_slot].dtype) || slots[b_slot].dtype == HE_DTYPE_BOOL);
                const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
                map_int_kernel<<<blocks, block_size, 0, st>>>(
                    s, slots[a_slot].dtype, has_b ? slots[b_slot].dtype : static_cast<uint32_t>(HE_DTYPE_I64),
                    dst.dtype, use_u, slots[a_slot].raw(), has_b ? slots[b_slot].raw() : nullptr, dst.raw());
                return status(cudaGetLastError());
            }
        }

        // Native FP16 / BF16 reductions (including argmax/argmin with integer/f32 output!).
        if (is_reduce_op(s.op) && has_a &&
            (slots[a_slot].dtype == HE_DTYPE_F16 || slots[a_slot].dtype == HE_DTYPE_BF16)) {
            launch_reduce_half(st, s, slots[a_slot].dtype == HE_DTYPE_BF16, dst.dtype,
                               static_cast<const uint16_t *>(slots[a_slot].raw()), dst.raw());
            return status(cudaGetLastError());
        }

        // Native FP8 (E4M3FN / E5M2) flat elementwise fast path (zero F32 staging casts!).
        if (dst.dtype == HE_DTYPE_F8_E4M3 || dst.dtype == HE_DTYPE_F8_E5M2) {
            const uint32_t dt = dst.dtype;
            const bool is_e5m2 = (dt == HE_DTYPE_F8_E5M2);
            auto *out8 = static_cast<uint8_t *>(dst.raw());
            if ((is_basic_unary_op(s.op) || s.op == HE_SILU || s.op == HE_GELU ||
                 s.op == HE_ABS || s.op == HE_RSQRT) &&
                s.rank == 0 && has_a && slots[a_slot].dtype == dt) {
                launch_flat_fp8(st, s.op, s.count, FLAT_UNARY, is_e5m2,
                                slots[a_slot].raw(), nullptr, dt, out8);
                return status(cudaGetLastError());
            }
            if (is_basic_binary_op(s.op) && has_a && has_b) {
                if (s.rank == 0 && slots[a_slot].dtype == dt && slots[b_slot].dtype == dt) {
                    launch_flat_fp8(st, s.op, s.count, FLAT_BINARY, is_e5m2,
                                    slots[a_slot].raw(), slots[b_slot].raw(), dt, out8);
                    return status(cudaGetLastError());
                }
                if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0 &&
                    slots[a_slot].dtype == dt && is_float_dtype(slots[b_slot].dtype)) {
                    launch_flat_fp8(st, s.op, s.count, FLAT_RIGHT_SCALAR, is_e5m2,
                                    slots[a_slot].raw(), slots[b_slot].raw(),
                                    slots[b_slot].dtype, out8);
                    return status(cudaGetLastError());
                }
                if (s.rank == 1 && s.left[0] == 0 && s.right[0] == 1 &&
                    slots[b_slot].dtype == dt && is_float_dtype(slots[a_slot].dtype)) {
                    launch_flat_fp8(st, s.op, s.count, FLAT_LEFT_SCALAR, is_e5m2,
                                    slots[a_slot].raw(), slots[b_slot].raw(),
                                    slots[a_slot].dtype, out8);
                    return status(cudaGetLastError());
                }
            }
            if (s.op == HE_GATHER && has_a && s.rank == 1 && s.left[0] == 0 &&
                is_float_dtype(slots[a_slot].dtype)) {
                launch_flat_fp8(st, s.op, s.count, FLAT_FILL, is_e5m2,
                                slots[a_slot].raw(), nullptr, slots[a_slot].dtype, out8);
                return status(cudaGetLastError());
            }
        }

        // Native FP16 / BF16 direct compute fast path (zero F32 staging casts!).
        if (dst.dtype == HE_DTYPE_F16 || dst.dtype == HE_DTYPE_BF16) {
            const uint32_t dt = dst.dtype;
            const bool is_bf16 = (dt == HE_DTYPE_BF16);
            auto *out16 = static_cast<uint16_t *>(dst.raw());
            if (s.op == HE_LOG_SOFTMAX && s.inner == 1 && has_a && slots[a_slot].dtype == dt) {
                launch_softmax_half(st, s.count / s.cols, s.cols, is_bf16,
                                    static_cast<const uint16_t *>(slots[a_slot].raw()),
                                    out16, nullptr);
                return status(cudaGetLastError());
            }
            if ((is_basic_unary_op(s.op) || s.op == HE_SILU || s.op == HE_GELU ||
                 s.op == HE_ABS || s.op == HE_RSQRT) &&
                s.rank == 0 && has_a && slots[a_slot].dtype == dt) {
                launch_flat_half(st, s.op, s.count, FLAT_UNARY, is_bf16,
                                 slots[a_slot].raw(), nullptr, dt, out16);
                return status(cudaGetLastError());
            }
            if (is_basic_binary_op(s.op) && has_a && has_b) {
                if (s.rank == 0 && slots[a_slot].dtype == dt && slots[b_slot].dtype == dt) {
                    launch_flat_half(st, s.op, s.count, FLAT_BINARY, is_bf16,
                                     slots[a_slot].raw(), slots[b_slot].raw(), dt, out16);
                    return status(cudaGetLastError());
                }
                if (s.rank == 1 && s.left[0] == 1 && s.right[0] == 0 &&
                    slots[a_slot].dtype == dt && is_float_dtype(slots[b_slot].dtype)) {
                    launch_flat_half(st, s.op, s.count, FLAT_RIGHT_SCALAR, is_bf16,
                                     slots[a_slot].raw(), slots[b_slot].raw(),
                                     slots[b_slot].dtype, out16);
                    return status(cudaGetLastError());
                }
                if (s.rank == 1 && s.left[0] == 0 && s.right[0] == 1 &&
                    slots[b_slot].dtype == dt && is_float_dtype(slots[a_slot].dtype)) {
                    launch_flat_half(st, s.op, s.count, FLAT_LEFT_SCALAR, is_bf16,
                                     slots[a_slot].raw(), slots[b_slot].raw(),
                                     slots[a_slot].dtype, out16);
                    return status(cudaGetLastError());
                }
                if (s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
                    (s.dims[1] & 3) == 0 && slots[a_slot].dtype == dt && slots[b_slot].dtype == dt &&
                    aligned8(slots[a_slot].raw()) && aligned8(out16)) {
                    if (s.right[0] == 0 && s.right[1] == 1 && aligned8(slots[b_slot].raw())) {
                        launch_broadcast2d_half(st, s.op, s.dims[0], s.dims[1] >> 2, false, is_bf16,
                                                static_cast<const uint16_t *>(slots[a_slot].raw()),
                                                static_cast<const uint16_t *>(slots[b_slot].raw()),
                                                out16);
                        return status(cudaGetLastError());
                    }
                    if (s.right[0] == 1 && s.right[1] == 0) {
                        launch_broadcast2d_half(st, s.op, s.dims[0], s.dims[1] >> 2, true, is_bf16,
                                                static_cast<const uint16_t *>(slots[a_slot].raw()),
                                                static_cast<const uint16_t *>(slots[b_slot].raw()),
                                                out16);
                        return status(cudaGetLastError());
                    }
                }
            }
            if (s.op == HE_GATHER && has_a) {
                if (s.rank == 1 && s.left[0] == 0 && is_float_dtype(slots[a_slot].dtype)) {
                    launch_flat_half(st, s.op, s.count, FLAT_FILL, is_bf16,
                                     slots[a_slot].raw(), nullptr, slots[a_slot].dtype, out16);
                    return status(cudaGetLastError());
                }
                if (slots[a_slot].dtype == dt) {
                    uint64_t tb = 0, tr = 0, tc = 0;
                    if (match_transpose_spec(s, tb, tr, tc)) {
                        const uint64_t gx = (tr + 31) / 32;
                        const uint64_t gy = (tc + 31) / 32;
                        if (gx <= 65535 && gy <= 65535) {
                            const dim3 block(32, 8);
                            const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy),
                                            grid_size(tb));
                            transpose_half_kernel<<<grid, block, 0, st>>>(
                                tb, tr, tc, static_cast<const uint16_t *>(slots[a_slot].raw()), out16);
                            return status(cudaGetLastError());
                        }
                    }
                    uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    if (match_permute_0213_spec(s, d0, d1, d2, d3)) {
                        launch_permute_0213_half(st, d0, d1, d2, d3,
                                                 static_cast<const uint16_t *>(slots[a_slot].raw()),
                                                 out16);
                        return status(cudaGetLastError());
                    }
                }
            }
        }

        // Native FP16/BF16/FP8 fallback path for general ops: cast non-F32 operands via reusable
        // per-stream FP32 staging buffers, run exact CUDA kernel, and cast output back to dst.dtype.
        size_t need = static_cast<size_t>(s.count);
        if (has_a && slots[a_slot].spec.count > need) need = static_cast<size_t>(slots[a_slot].spec.count);
        if (has_b && slots[b_slot].spec.count > need) need = static_cast<size_t>(slots[b_slot].spec.count);
        if (has_c && slots[c_slot].spec.count > need) need = static_cast<size_t>(slots[c_slot].spec.count);
        HE_TRY(ensure_f32_tmp(st_idx, need));

        const float *pa = nullptr;
        const float *pb = nullptr;
        const float *pc = nullptr;
        auto stage_in = [&](bool present, uint64_t slot_id, float *tmp, const float *&out_ptr) -> int {
            if (!present) return HE_OK;
            if (slots[slot_id].dtype == HE_DTYPE_F32) {
                out_ptr = slots[slot_id].data;
                return HE_OK;
            }
            HE_TRY(launch_cast(st, slots[slot_id].dtype, HE_DTYPE_F32,
                               slots[slot_id].spec.count, slots[slot_id].raw(), tmp));
            out_ptr = tmp;
            return HE_OK;
        };
        HE_TRY(stage_in(has_a, a_slot, f32_tmp_a[st_idx], pa));
        HE_TRY(stage_in(has_b, b_slot, f32_tmp_b[st_idx], pb));
        HE_TRY(stage_in(has_c, c_slot, f32_tmp_c[st_idx], pc));
        float *pout = dst.dtype == HE_DTYPE_F32 ? dst.data : f32_tmp_out[st_idx];
        HE_TRY(compute_on(st, st_idx, s, pa, pb, pc, pout));
        if (dst.dtype != HE_DTYPE_F32) {
            HE_TRY(launch_cast(st, HE_DTYPE_F32, dst.dtype, s.count, pout, dst.raw()));
        }
        return HE_OK;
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

    int ensure_scratch_for(const Slot *slots, uint64_t count, bool &has_typed_out) {
        has_typed_out = (storage_dtype != HE_DTYPE_F32);
        size_t max_a = 0, max_b = 0, max_out = 0, max_tmp = 0;
        for (uint64_t j = 0; j < count; ++j) {
            if (slots[j].dtype != HE_DTYPE_F32) has_typed_out = true;
            const auto &s = slots[j].spec;
            if (s.op == HE_MATMUL) {
                const uint64_t dst_size = s.rows * s.cols;
                const uint64_t batches = s.count / dst_size;
                const size_t a_need = static_cast<size_t>(batches * s.rows * s.inner);
                const size_t b_need = static_cast<size_t>(batches * s.inner * s.cols);
                const size_t o_need = static_cast<size_t>(s.count);
                const bool native_ab =
                    (slots[s.a].dtype == HE_DTYPE_F16 && slots[s.b].dtype == HE_DTYPE_F16) ||
                    (slots[s.a].dtype == HE_DTYPE_BF16 && slots[s.b].dtype == HE_DTYPE_BF16 && cc_major >= 8);
                if (!native_ab && (lt.uses_low_precision_cast() || slots[s.a].dtype != HE_DTYPE_F32 ||
                                   slots[s.b].dtype != HE_DTYPE_F32)) {
                    const size_t peak = a_need > b_need ? a_need : b_need;
                    if (peak > max_a) max_a = peak;
                    if (peak > max_b) max_b = peak;
                }
                if (slots[j].dtype != HE_DTYPE_F32 && o_need > max_out) max_out = o_need;
            } else if (has_typed_out && s.op != HE_LEAF && s.op < HE_CAST && s.op != HE_COPY) {
                if (s.count > max_tmp) max_tmp = static_cast<size_t>(s.count);
                if (has_a_operand(s) && slots[s.a].spec.count > max_tmp)
                    max_tmp = static_cast<size_t>(slots[s.a].spec.count);
                if (has_b_operand(s) && slots[s.b].spec.count > max_tmp)
                    max_tmp = static_cast<size_t>(slots[s.b].spec.count);
                if (has_c_operand(s) && slots[s.c].spec.count > max_tmp)
                    max_tmp = static_cast<size_t>(slots[s.c].spec.count);
            }
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                cap_st != cudaStreamCaptureStatusNone);
        if (!capturing && lt.needs_cast_scratch(max_a, max_b, max_out)) {
            invalidate_caches();
        }
        bool reallocated = false;
        HE_TRY(lt.preallocate_cast_scratch(stream, max_a, max_b, reallocated, max_out));
        if (reallocated) invalidate_caches();
        if (max_tmp > 0) {
            for (unsigned s = 0; s < num_streams; ++s) {
                HE_TRY(ensure_f32_tmp(s, max_tmp));
            }
        }
        return HE_OK;
    }

    int execute_schedule(const Slot *slots, uint64_t count, bool training, bool elide_dead,
                         const Update *updates, size_t changes, uint64_t objective,
                         uint8_t fwd_phase) {
        bool has_typed = false;
        HE_TRY(ensure_scratch_for(slots, count, has_typed));

        const bool allow_full_fusion = !pool_active && !has_typed;
        const bool allow_typed_fusion = !pool_active && has_typed;
        const bool allow_pool_fusion = pool_active && !has_typed;
        const bool allow_pool_typed_fusion = pool_active && has_typed;
        const bool eff_elide =
            (allow_full_fusion || allow_typed_fusion || allow_pool_fusion || allow_pool_typed_fusion) &&
            elide_dead;

        ScheduleState state(slots, count, training, eff_elide, updates, changes, objective,
                            blas, &lt, reduce_scratch, invalid, allow_full_fusion, pool_active);

        if (training && allow_full_fusion && math_mode == HE_MATH_PEDANTIC_F32) {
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
            auto try_pooled_fuse = [&](auto &&fuse_fn) -> bool {
                const uint64_t saved_i = i;
                const size_t saved_tasks = state.tasks.size();
                if (!fuse_fn(state, i)) return false;
                bool safe = true;
                for (size_t tk = saved_tasks; tk < state.tasks.size() && safe; ++tk) {
                    if (!state.pool_task_safe(state.tasks[tk])) safe = false;
                }
                for (size_t t1 = saved_tasks; t1 < state.tasks.size() && safe; ++t1) {
                    for (size_t t2 = t1 + 1; t2 < state.tasks.size() && safe; ++t2) {
                        for (uint64_t w : state.tasks[t1].writes) {
                            if (state.elided_slots[w]) continue;
                            for (uint64_t r : state.tasks[t2].reads) {
                                if (r != w && ScheduleState::ranges_overlap(slots[w], slots[r])) {
                                    safe = false;
                                    break;
                                }
                            }
                            if (!safe) break;
                        }
                    }
                }
                if (safe) return true;
                // Roll back unsafe pooled fusion (buffer overlap detected) and emit op unfused.
                for (size_t tk = saved_tasks; tk < state.tasks.size(); ++tk) {
                    for (uint64_t w : state.tasks[tk].writes) {
                        state.elided_slots[w] = 0;
                        state.checked[w] = 0;
                    }
                }
                state.tasks.resize(saved_tasks);
                i = saved_i;
                return false;
            };
            if (allow_full_fusion) {
                if (try_fuse_next(state, i)) continue;
            } else if (allow_typed_fusion) {
                if (try_fuse_typed_next(state, i)) continue;
            } else if (allow_pool_fusion) {
                if (try_pooled_fuse(try_fuse_next)) continue;
            } else if (allow_pool_typed_fusion) {
                if (try_pooled_fuse(try_fuse_typed_next)) continue;
            }

            FusedTask task;
            const bool has_a = ScheduleState::has_a(s);
            const uint64_t a_slot = has_a ? state.eff_a[i] : 0;
            if (has_a) state.add_read(task, a_slot);
            const bool has_rhs = ScheduleState::has_b(s);
            const uint64_t b_slot = has_rhs ? state.eff_b[i] : 0;
            if (has_rhs) state.add_read(task, b_slot);
            const bool has_aux = ScheduleState::has_c(s);
            const uint64_t c_slot = has_aux ? state.eff_c[i] : 0;
            if (has_aux) state.add_read(task, c_slot);
            task.writes.push_back(i);
            task.stream0_only = pool_active || (s.op == HE_MATMUL) || (s.op == HE_CUSTOM) ||
                                uses_reduce_scratch(s);
            const uint64_t dst_idx = i;
            task.run = [this, slots, dst_idx, a_slot, b_slot, c_slot](cudaStream_t st, unsigned st_idx) {
                return compute_slot_on(st, st_idx, slots, dst_idx, a_slot, b_slot, c_slot);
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
                    const Slot slot_copy = slots[src];
                    task.run = [this, slot_copy](cudaStream_t st, unsigned) {
                        return check_slot_on(st, slot_copy);
                    };
                    state.emit(std::move(task));
                }
            }
        }

        HE_TRY(dispatch_dag<num_streams>(
            state.tasks, count, stream, side_streams,
            [this](size_t idx, int &err) { return get_event(idx, err); }));
        if (training) return stage_validation_slot(slots[objective]);
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t phase) {
        return execute_schedule(slots, count, false, true, nullptr, 0, 0, phase);
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_schedule(slots, count, false, false, nullptr, 0, 0, 0);
    }

    int begin_profile(const Slot *slots, uint64_t count) {
        bool has_typed = false;
        return ensure_scratch_for(slots, count, has_typed);
    }

    int profile_step(const Slot *slots, uint64_t idx, const HemeSpec &s,
                     const float *, const float *, const float *, float *,
                     uint64_t *elapsed_ns) {
        if (!prof_ev0) HE_TRY(status(cudaEventCreate(&prof_ev0)));
        if (!prof_ev1) HE_TRY(status(cudaEventCreate(&prof_ev1)));
        HE_TRY(status(cudaEventRecord(prof_ev0, stream)));
        HE_TRY(compute_slot_on(stream, 0, slots, idx, s.a, s.b, s.c));
        HE_TRY(status(cudaEventRecord(prof_ev1, stream)));
        HE_TRY(status(cudaEventSynchronize(prof_ev1)));
        float ms = 0.0f;
        HE_TRY(status(cudaEventElapsedTime(&ms, prof_ev0, prof_ev1)));
        *elapsed_ns = ms > 0.0f ? static_cast<uint64_t>(ms * 1.0e6f + 0.5f) : 0ULL;
        return HE_OK;
    }

    // --- NCCL collective & communicator dispatch ---

    static int allreduce_mean(Cuda **runtimes, float **buffers, size_t world_size, uint64_t count) {
        return nccl_allreduce_mean(runtimes, buffers, world_size, count);
    }

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return nccl_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        return nccl_comm_init_rank(this, world_size, rank, unique_id, id_len, comm_out);
    }

    static int comm_destroy(void *comm) { return nccl_comm_destroy(comm); }

    static int collective_allreduce(void *comm, Cuda **runtimes, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        return nccl_collective_allreduce(comm, runtimes, buffers, counts, dtypes,
                                         world_size, slot_count, reduce_op);
    }

    static int collective_broadcast(void *comm, Cuda **runtimes, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        return nccl_collective_broadcast(comm, runtimes, buffers, world_size, count, dtype, root);
    }

    static int collective_allgather(void *comm, Cuda **runtimes, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        return nccl_collective_allgather(comm, runtimes, send_bufs, recv_bufs,
                                         world_size, send_count, recv_count, dtype);
    }

    static int collective_reduce_scatter(void *comm, Cuda **runtimes, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        return nccl_collective_reduce_scatter(comm, runtimes, send_bufs, recv_bufs,
                                              world_size, send_count, recv_count, dtype, reduce_op);
    }

    static int collective_alltoall(void *comm, Cuda **runtimes, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        return nccl_collective_alltoall(comm, runtimes, send_bufs, recv_bufs,
                                        world_size, total_count, dtype);
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        return nccl_p2p_send(this, comm, buf, count, dtype, peer_rank);
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        return nccl_p2p_recv(this, comm, buf, count, dtype, peer_rank);
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        return execute_schedule(slots, size, true, true, updates, changes, objective, 0);
    }

    // --- ABI v4.1 Async streams & events ---

    int stream_create(void **stream_out) {
        cudaStream_t st = nullptr;
        HE_TRY(status(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)));
        *stream_out = static_cast<void *>(st);
        return HE_OK;
    }

    int stream_destroy(void *user_stream) {
        return status(cudaStreamDestroy(static_cast<cudaStream_t>(user_stream)));
    }

    int stream_sync(void *user_stream) {
        cudaStream_t st = user_stream ? static_cast<cudaStream_t>(user_stream) : stream;
        return status(cudaStreamSynchronize(st));
    }

    int event_create(void **event_out) {
        cudaEvent_t ev = nullptr;
        HE_TRY(status(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)));
        *event_out = static_cast<void *>(ev);
        return HE_OK;
    }

    int event_destroy(void *ev) {
        return status(cudaEventDestroy(static_cast<cudaEvent_t>(ev)));
    }

    int event_record(void *ev, void *user_stream) {
        cudaStream_t st = user_stream ? static_cast<cudaStream_t>(user_stream) : stream;
        return status(cudaEventRecord(static_cast<cudaEvent_t>(ev), st));
    }

    int event_wait(void *user_stream, void *ev) {
        cudaStream_t st = user_stream ? static_cast<cudaStream_t>(user_stream) : stream;
        return status(cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(ev), 0));
    }

    int execute_forward_async(const Slot *slots, uint64_t count, uint8_t phase, void *user_stream) {
        cudaStream_t ust = static_cast<cudaStream_t>(user_stream);
        if (ust && ust != stream) {
            HE_TRY(status(cudaEventRecord(async_in_ev, ust)));
            HE_TRY(status(cudaStreamWaitEvent(stream, async_in_ev, 0)));
        }
        HE_TRY(execute_forward(slots, count, phase));
        if (ust && ust != stream) {
            HE_TRY(status(cudaEventRecord(async_out_ev, stream)));
            HE_TRY(status(cudaStreamWaitEvent(ust, async_out_ev, 0)));
        }
        return HE_OK;
    }

    int execute_train_async(const Slot *slots, uint64_t size,
                            const Update *updates, size_t changes, uint64_t objective,
                            void *user_stream, float *loss_out) {
        cudaStream_t ust = static_cast<cudaStream_t>(user_stream);
        if (ust && ust != stream) {
            HE_TRY(status(cudaEventRecord(async_in_ev, ust)));
            HE_TRY(status(cudaStreamWaitEvent(stream, async_in_ev, 0)));
        }
        HE_TRY(execute_train(slots, size, updates, changes, objective));
        HE_TRY(finish_validation(loss_out));
        if (ust && ust != stream) {
            HE_TRY(status(cudaEventRecord(async_out_ev, stream)));
            HE_TRY(status(cudaStreamWaitEvent(ust, async_out_ev, 0)));
        }
        return HE_OK;
    }

    int write_bytes_async(void *dst, const uint8_t *src, size_t bytes, void *user_stream) {
        if (bytes == 0) return HE_OK;
        cudaStream_t st = user_stream ? static_cast<cudaStream_t>(user_stream) : stream;
        return status(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st));
    }

    int read_bytes_async(const void *src, uint8_t *dst, size_t bytes, void *user_stream) {
        if (bytes == 0) return HE_OK;
        cudaStream_t st = user_stream ? static_cast<cudaStream_t>(user_stream) : stream;
        return status(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, st));
    }

    int collective_wait(void * /*comm*/, void *user_stream) {
        if (!comm_pending) return HE_OK;
        cudaStream_t st = user_stream ? static_cast<cudaStream_t>(user_stream) : stream;
        return status(cudaStreamWaitEvent(st, comm_done_ev, 0));
    }

    int collective_poll(void * /*comm*/, int32_t *done_out) {
        if (!comm_pending) {
            *done_out = 1;
            return HE_OK;
        }
        const cudaError_t err = cudaEventQuery(comm_done_ev);
        if (err == cudaSuccess) {
            comm_pending = false;
            *done_out = 1;
            return HE_OK;
        }
        if (err == cudaErrorNotReady) {
            *done_out = 0;
            return HE_OK;
        }
        return status(err);
    }

    // --- ABI v4.1 Persistent device buffers, D2D copy, and zero-session eager execution ---

    static Cuda *acquire_eager_runtime(int32_t dev, int &err_out) {
        static std::mutex mu;
        static std::unordered_map<int32_t, std::unique_ptr<Cuda>> pool;
        std::lock_guard<std::mutex> lock(mu);
        auto it = pool.find(dev);
        if (it != pool.end()) {
            err_out = it->second->activate();
            return err_out == HE_OK ? it->second.get() : nullptr;
        }
        auto rt = std::make_unique<Cuda>();
        err_out = rt->init(dev);
        if (err_out != HE_OK) return nullptr;
        Cuda *raw = rt.get();
        pool.emplace(dev, std::move(rt));
        return raw;
    }

    static int buf_alloc(int32_t dev, uint64_t count, uint32_t dtype, void **buf_out) {
        int devices = 0;
        HE_TRY(status(cudaGetDeviceCount(&devices)));
        if (dev < 0 || dev >= devices) return HE_DEVICE;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
        HE_TRY(status(cudaSetDevice(dev)));
        void *ptr = nullptr;
        HE_TRY(status(cudaMalloc(&ptr, bytes > 0 ? static_cast<size_t>(bytes) : 1)));
        if (bytes > 0) {
            const int zrc = status(cudaMemset(ptr, 0, static_cast<size_t>(bytes)));
            if (zrc != HE_OK) {
                cudaFree(ptr);
                return zrc;
            }
        }
        auto st = std::make_shared<CudaBufStorage>();
        st->device = dev;
        st->ptr = ptr;
        st->count = count;
        st->dtype = dtype;
        st->byte_size = bytes;
        st->kind = CudaBufKind::Owned;
        auto *h = new (std::nothrow) CudaBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }

    static void buf_free(void *buf) {
        delete static_cast<CudaBufHandle *>(buf);
    }

    static int buf_write(void *buf, const uint8_t *data, size_t byte_len) {
        auto *h = static_cast<CudaBufHandle *>(buf);
        if (!h || !h->storage || byte_len != h->storage->byte_size) return HE_INVALID;
        if (byte_len == 0) return HE_OK;
        HE_TRY(status(cudaSetDevice(h->storage->device)));
        return status(cudaMemcpy(h->storage->ptr, data, byte_len, cudaMemcpyHostToDevice));
    }

    static int buf_read(void *buf, uint8_t *data, size_t byte_len) {
        auto *h = static_cast<CudaBufHandle *>(buf);
        if (!h || !h->storage || byte_len != h->storage->byte_size) return HE_INVALID;
        if (byte_len == 0) return HE_OK;
        HE_TRY(status(cudaSetDevice(h->storage->device)));
        return status(cudaMemcpy(data, h->storage->ptr, byte_len, cudaMemcpyDeviceToHost));
    }

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_off,
                            void *src_buf, uint64_t src_off, size_t byte_len) {
        auto *dh = static_cast<CudaBufHandle *>(dst_buf);
        auto *sh = static_cast<CudaBufHandle *>(src_buf);
        if (!dh || !sh || !dh->storage || !sh->storage) return HE_INVALID;
        if (dst_off > dh->storage->byte_size || byte_len > dh->storage->byte_size - dst_off) {
            return HE_INVALID;
        }
        if (src_off > sh->storage->byte_size || byte_len > sh->storage->byte_size - src_off) {
            return HE_INVALID;
        }
        if (byte_len == 0) return HE_OK;
        auto *dp = static_cast<uint8_t *>(dh->storage->ptr) + dst_off;
        const auto *sp = static_cast<const uint8_t *>(sh->storage->ptr) + src_off;
        if (dh->storage->device == sh->storage->device) {
            HE_TRY(status(cudaSetDevice(dh->storage->device)));
            return status(cudaMemcpy(dp, sp, byte_len, cudaMemcpyDeviceToDevice));
        }
        return status(cudaMemcpyPeer(dp, dh->storage->device, sp, sh->storage->device, byte_len));
    }

    static void *buf_raw_ptr(void *buf) {
        auto *h = static_cast<CudaBufHandle *>(buf);
        return (h && h->storage) ? h->storage->ptr : nullptr;
    }

    static bool buf_meta(void *buf, int32_t &dev, uint64_t &count,
                         uint32_t &dtype, uint64_t &byte_size) {
        auto *h = static_cast<CudaBufHandle *>(buf);
        if (!h || !h->storage) return false;
        dev = h->storage->device;
        count = h->storage->count;
        dtype = h->storage->dtype;
        byte_size = h->storage->byte_size;
        return true;
    }

    static int copy_slot_d2d(Cuda *dst_rt, void *dst_ptr,
                             Cuda *src_rt, const void *src_ptr, size_t bytes) {
        if (!dst_rt || !src_rt) return HE_INVALID;
        if (bytes == 0) return HE_OK;
        if (dst_rt->device == src_rt->device) {
            HE_TRY(dst_rt->activate());
            if (dst_rt->stream != src_rt->stream) {
                HE_TRY(status(cudaEventRecord(src_rt->async_out_ev, src_rt->stream)));
                HE_TRY(status(cudaStreamWaitEvent(dst_rt->stream, src_rt->async_out_ev, 0)));
            }
            HE_TRY(status(cudaMemcpyAsync(dst_ptr, src_ptr, bytes,
                                          cudaMemcpyDeviceToDevice, dst_rt->stream)));
            return dst_rt->sync();
        }
        HE_TRY(src_rt->activate());
        HE_TRY(src_rt->sync());
        HE_TRY(dst_rt->activate());
        const cudaError_t prc =
            cudaMemcpyPeerAsync(dst_ptr, dst_rt->device, src_ptr, src_rt->device, bytes, dst_rt->stream);
        if (prc == cudaSuccess) return dst_rt->sync();
        cudaGetLastError();
        // Host-staged fallback if P2P is unavailable between devices.
        std::vector<uint8_t> tmp(bytes);
        HE_TRY(src_rt->activate());
        HE_TRY(src_rt->read_bytes(src_ptr, tmp.data(), bytes));
        HE_TRY(dst_rt->activate());
        return dst_rt->write_bytes(dst_ptr, tmp.data(), bytes);
    }

    static int exec_eager_op(int32_t dev, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t eager_math_mode) {
        if (!spec || !out_buf || in_count > 3) return HE_INVALID;
        auto *ob = static_cast<CudaBufHandle *>(out_buf);
        if (!ob->storage || ob->storage->device != dev) return HE_INVALID;
        Slot slots[4]{};
        for (size_t k = 0; k < in_count; ++k) {
            auto *ib = static_cast<CudaBufHandle *>(in_bufs[k]);
            if (!ib || !ib->storage || ib->storage->device != dev) return HE_INVALID;
            HemeSpec ls{};
            ls.op = HE_LEAF;
            ls.count = ib->storage->count;
            ls.dtype = ib->storage->dtype;
            slots[k] = Slot{
                ls,
                static_cast<float *>(ib->storage->ptr),
                ib->storage->dtype,
                ib->storage->byte_size
            };
        }
        HemeSpec out_spec = *spec;
        out_spec.dtype = ob->storage->dtype;
        if (!valid(out_spec, slots, in_count, 0, true, ob->storage->dtype)) return HE_INVALID;
        if (out_spec.count != ob->storage->count) return HE_INVALID;
        slots[in_count] = Slot{
            out_spec,
            static_cast<float *>(ob->storage->ptr),
            ob->storage->dtype,
            ob->storage->byte_size
        };

        static std::mutex exec_mu;
        std::lock_guard<std::mutex> lock(exec_mu);
        int rc = HE_OK;
        Cuda *rt = acquire_eager_runtime(dev, rc);
        if (!rt) return rc;
        if (rt->math_mode != eager_math_mode) {
            const HemeSessionOptions opt{eager_math_mode, 0, HE_DTYPE_F32};
            HE_TRY(rt->set_options(&opt));
        }
        bool has_typed = false;
        HE_TRY(rt->ensure_scratch_for(slots, in_count + 1, has_typed));
        const uint64_t a_sl = has_a_operand(out_spec) ? out_spec.a : 0;
        const uint64_t b_sl = has_b_operand(out_spec) ? out_spec.b : 0;
        const uint64_t c_sl = has_c_operand(out_spec) ? out_spec.c : 0;
        HE_TRY(rt->compute_slot_on(rt->stream, 0, slots, in_count, a_sl, b_sl, c_sl));
        return rt->sync();
    }

    // --- ABI v4.1 Pinned host memory, DLPack v1.0, and CUDA IPC ---

    static int host_alloc_pinned(int32_t dev, size_t byte_len, void **ptr_out) {
        if (dev >= 0) {
            int devices = 0;
            HE_TRY(status(cudaGetDeviceCount(&devices)));
            if (dev >= devices) return HE_DEVICE;
            HE_TRY(status(cudaSetDevice(dev)));
        }
        return status(cudaHostAlloc(ptr_out, byte_len, cudaHostAllocDefault));
    }

    static int host_free_pinned(void *ptr) {
        return status(cudaFreeHost(ptr));
    }

    static int dlpack_export(void *buf, const int64_t *shape, int32_t ndim,
                             void **dl_managed_out) {
        auto *h = static_cast<CudaBufHandle *>(buf);
        if (!h || !h->storage) return HE_INVALID;
        DLDataType dldt{};
        if (!heme_dtype_to_dlpack(h->storage->dtype, dldt)) return HE_UNSUPPORTED;
        uint64_t expected = 1;
        for (int32_t d = 0; d < ndim; ++d) {
            if (shape[d] <= 0) return HE_INVALID;
            if (!mul_checked(expected, static_cast<uint64_t>(shape[d]), expected)) return HE_INVALID;
        }
        if (expected != h->storage->count) return HE_INVALID;

        auto *mgr = new (std::nothrow) CudaDlpackManager{};
        auto *dlm = new (std::nothrow) DLManagedTensor{};
        if (!mgr || !dlm) {
            delete mgr;
            delete dlm;
            return HE_ALLOC;
        }
        mgr->storage = h->storage;
        for (int32_t d = 0; d < ndim; ++d) mgr->shape[d] = shape[d];
        dlm->dl_tensor.data = h->storage->ptr;
        dlm->dl_tensor.device = DLDevice{kDLCUDA, h->storage->device};
        dlm->dl_tensor.ndim = ndim;
        dlm->dl_tensor.dtype = dldt;
        dlm->dl_tensor.shape = ndim > 0 ? mgr->shape : nullptr;
        dlm->dl_tensor.strides = nullptr;
        dlm->dl_tensor.byte_offset = 0;
        dlm->manager_ctx = mgr;
        dlm->deleter = cuda_dlpack_deleter;
        *dl_managed_out = dlm;
        return HE_OK;
    }

    static int dlpack_import(int32_t dev, void *dl_managed, void **buf_out,
                             uint64_t *count_out, uint32_t *dtype_out) {
        auto *dlm = static_cast<DLManagedTensor *>(dl_managed);
        const DLTensor &t = dlm->dl_tensor;
        if (t.device.device_type != kDLCUDA && t.device.device_type != kDLCUDAManaged) {
            return HE_UNSUPPORTED;
        }
        if (t.device.device_type == kDLCUDA && t.device.device_id != dev) return HE_DEVICE;
        if (t.ndim < 0 || t.ndim > HEME_RANK || (t.ndim > 0 && !t.shape)) return HE_INVALID;
        uint32_t hdt = 0;
        if (!dlpack_to_heme_dtype(t.dtype, hdt)) return HE_UNSUPPORTED;
        uint64_t count = 1;
        for (int32_t d = 0; d < t.ndim; ++d) {
            if (t.shape[d] <= 0) return HE_INVALID;
            if (!mul_checked(count, static_cast<uint64_t>(t.shape[d]), count)) return HE_INVALID;
        }
        if (t.strides != nullptr) {
            int64_t expected_stride = 1;
            for (int32_t d = t.ndim - 1; d >= 0; --d) {
                if (t.shape[d] > 1 && t.strides[d] != expected_stride) return HE_UNSUPPORTED;
                expected_stride *= t.shape[d];
            }
        }
        uint64_t bytes = 0;
        if (!dtype_byte_size(hdt, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
        if (!t.data && bytes > 0) return HE_INVALID;

        auto st = std::make_shared<CudaBufStorage>();
        st->device = dev;
        st->ptr = t.data ? static_cast<void *>(static_cast<uint8_t *>(t.data) + t.byte_offset) : nullptr;
        st->count = count;
        st->dtype = hdt;
        st->byte_size = bytes;
        st->kind = CudaBufKind::ImportedDlpack;
        st->dl_owner = dlm;
        auto *h = new (std::nothrow) CudaBufHandle{std::move(st)};
        if (!h) {
            st->dl_owner = nullptr; // Caller still owns dlm on failure.
            return HE_ALLOC;
        }
        *buf_out = h;
        *count_out = count;
        *dtype_out = hdt;
        return HE_OK;
    }

    static int ipc_export_handle(void *buf, uint8_t *handle_out, size_t *len_inout) {
        static_assert(sizeof(cudaIpcMemHandle_t) <= HEME_IPC_HANDLE_SIZE,
                      "cudaIpcMemHandle_t exceeds HEME_IPC_HANDLE_SIZE");
        auto *h = static_cast<CudaBufHandle *>(buf);
        if (!h || !h->storage || !h->storage->ptr) return HE_INVALID;
        if (*len_inout < sizeof(cudaIpcMemHandle_t)) return HE_INVALID;
        HE_TRY(status(cudaSetDevice(h->storage->device)));
        cudaIpcMemHandle_t ipc{};
        HE_TRY(status(cudaIpcGetMemHandle(&ipc, h->storage->ptr)));
        std::memcpy(handle_out, &ipc, sizeof(ipc));
        *len_inout = sizeof(ipc);
        return HE_OK;
    }

    static int ipc_import_handle(int32_t dev, const uint8_t *handle, size_t len,
                                 uint64_t count, uint32_t dtype, void **buf_out) {
        if (len != sizeof(cudaIpcMemHandle_t)) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
        int devices = 0;
        HE_TRY(status(cudaGetDeviceCount(&devices)));
        if (dev < 0 || dev >= devices) return HE_DEVICE;
        HE_TRY(status(cudaSetDevice(dev)));
        cudaIpcMemHandle_t ipc{};
        std::memcpy(&ipc, handle, sizeof(ipc));
        void *ptr = nullptr;
        HE_TRY(status(cudaIpcOpenMemHandle(&ptr, ipc, cudaIpcMemLazyEnablePeerAccess)));
        auto st = std::make_shared<CudaBufStorage>();
        st->device = dev;
        st->ptr = ptr;
        st->count = count;
        st->dtype = dtype;
        st->byte_size = bytes;
        st->kind = CudaBufKind::ImportedIpc;
        auto *h = new (std::nothrow) CudaBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }
};

// Direct C entrypoint for packed varlen FlashAttention (also ensures all Dh=32..256 varlen
// kernels are compiled and verified zero-spill across sm_75..sm_120 by `make check-cuda`).
int heme_cuda_flash_attn_varlen(
    cudaStream_t stream, uint32_t num_seqs, uint32_t max_seqlen_q,
    uint32_t Hq, uint32_t Hkv, uint32_t Dh,
    const int32_t *cu_seqlens_q, const int32_t *cu_seqlens_k,
    const float *Q, const float *K, const float *V,
    float scale, int32_t window_size, bool causal,
    float dropout_p, uint64_t dropout_seed,
    float *O, float *LSE) {
    launch_flash_attn_varlen_fwd(stream, num_seqs, max_seqlen_q, Hq, Hkv, Dh,
                                 cu_seqlens_q, cu_seqlens_k, Q, K, V, scale,
                                 window_size, causal, dropout_p, dropout_seed, O, LSE);
    return status(cudaGetLastError());
}

} // namespace heme

extern "C" HEME_API_EXPORT const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Cuda>::api();
}
