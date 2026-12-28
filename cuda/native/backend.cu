#include "engine.hpp"
#include "kernels.cuh"
#include <cublas_v2.h>

namespace heme {

inline int status(cudaError_t code) {
    if (code == cudaErrorMemoryAllocation) return HE_ALLOC;
    if (code == cudaErrorNoDevice || code == cudaErrorInsufficientDriver ||
        code == cudaErrorInvalidDevice || code == cudaErrorSystemDriverMismatch)
        return HE_DEVICE;
    return static_cast<int>(code);
}

struct Cuda {
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int *invalid = nullptr;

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
        return status(cudaMalloc(&invalid, sizeof(*invalid)));
    }

    ~Cuda() {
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

    int begin_validation() { return status(cudaMemsetAsync(invalid, 0, sizeof(*invalid), stream)); }

    int check(const float *data, uint64_t n) {
        const unsigned blocks = grid_size((n + block_size - 1) / block_size);
        finite_kernel<<<blocks, block_size, 0, stream>>>(data, n, invalid);
        return status(cudaGetLastError());
    }

    int finish_validation(const float *objective, float *loss) {
        int failed = 0;
        HE_TRY(status(cudaMemcpyAsync(&failed, invalid, sizeof(failed), cudaMemcpyDeviceToHost, stream)));
        HE_TRY(read(objective, loss, 1));
        return failed ? HE_NONFINITE : HE_OK;
    }

    int matmul(const HemeSpec &s, const float *a, const float *b, float *out) {
        const int m = static_cast<int>(s.rows);
        const int n = static_cast<int>(s.cols);
        const int k = static_cast<int>(s.inner);
        const uint64_t batches = s.count / (s.rows * s.cols);
        const float alpha = 1.0f, beta = 0.0f;
        // cuBLAS is column-major. Read row-major buffers as transposes
        // and form C^T = B^T A^T without allocating transpose buffers.
        for (uint64_t i = 0; i < batches; ++i) {
            const float *lhs = a + offset(s, i, s.left) * s.rows * s.inner;
            const float *rhs = b + offset(s, i, s.right) * s.inner * s.cols;
            float *dst = out + i * s.rows * s.cols;
            const auto code = cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          n, m, k, &alpha, rhs, n, lhs, k, &beta, dst, n);
            if (code != CUBLAS_STATUS_SUCCESS) return HE_BLAS;
        }
        return HE_OK;
    }

    int compute(const HemeSpec &s, const float *a, const float *b, float *out) {
        if (s.op == HE_MATMUL) return matmul(s, a, b, out);
        if (s.op == HE_COPY)
            return status(cudaMemcpyAsync(out, a, s.count * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        if (s.op == HE_SUM || s.op == HE_MEAN) {
            reduce_kernel<<<grid_size(s.count), block_size, 0, stream>>>(s, a, out);
        } else if (s.op == HE_LOG_SOFTMAX) {
            log_softmax_kernel<<<grid_size(s.count / s.cols), block_size, 0, stream>>>(s, a, out);
        } else {
            const unsigned blocks = grid_size((s.count + block_size - 1) / block_size);
            map_kernel<<<blocks, block_size, 0, stream>>>(s, a, b, out);
        }
        return status(cudaGetLastError());
    }
};

} // namespace heme

extern "C" const HemeApi *heme_backend_v1() {
    return heme::Program<heme::Cuda>::api();
}
