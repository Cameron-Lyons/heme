#pragma once

#include "kernels.cuh"

namespace heme {

inline int status(cudaError_t code) {
    if (code == cudaErrorMemoryAllocation) return HE_ALLOC;
    if (code == cudaErrorNoDevice || code == cudaErrorInsufficientDriver ||
        code == cudaErrorInvalidDevice || code == cudaErrorSystemDriverMismatch)
        return HE_DEVICE;
    return static_cast<int>(code);
}

inline unsigned tile_tx(uint64_t width) {
    if (width <= 8) return 8;
    if (width <= 16) return 16;
    if (width <= 32) return 32;
    if (width <= 64) return 64;
    if (width <= 128) return 128;
    return 256;
}

inline void make_grid2d(uint64_t rows, uint64_t quads, dim3 &grid, dim3 &block) {
    const unsigned tx = tile_tx(quads);
    const unsigned ty = block_size / tx;
    block = dim3(tx, ty);
    grid = dim3(grid_size((quads + tx - 1) / tx), grid_size((rows + ty - 1) / ty));
}

inline void launch_log_softmax_reg(cudaStream_t stream, const HemeSpec &s, uint64_t rows,
                                   unsigned threads, const float *x, float *log_out,
                                   float *exp_out) {
    if (s.cols <= 4ULL * threads) {
        log_softmax_reg_kernel<4><<<grid_size(rows), threads, 0, stream>>>(s, x, log_out, exp_out);
    } else {
        log_softmax_reg_kernel<8><<<grid_size(rows), threads, 0, stream>>>(s, x, log_out, exp_out);
    }
}

} // namespace heme
