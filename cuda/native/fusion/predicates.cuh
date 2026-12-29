// HemeSpec pattern predicates for CUDA single-op dispatch and fusion passes.
#pragma once

#include "../engine.hpp"
#include "../kernels/common.cuh"

namespace heme {

// --- Pattern predicates ---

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

inline bool is_row_bcast_2d(const HemeSpec &s, uint64_t op, uint64_t rows, uint64_t cols) {
    if (s.op != op || s.count != rows * cols) return false;
    if (rows == 1) return s.rank == 0;
    return s.rank == 2 && s.dims[0] == rows && s.dims[1] == cols &&
           s.left[0] == cols && s.left[1] == 1 && s.right[0] == 0 && s.right[1] == 1;
}

inline bool is_col_bcast_vec4(const HemeSpec &s, uint64_t op,
                              const float *a, const float *out) {
    return s.op == op && s.rank == 2 && s.left[0] == s.dims[1] && s.left[1] == 1 &&
           s.right[0] == 1 && s.right[1] == 0 && (s.dims[1] & 3) == 0 &&
           aligned16(a) && aligned16(out);
}

inline bool match_transpose_spec(const HemeSpec &s, uint64_t &batches,
                                 uint64_t &dst_rows, uint64_t &dst_cols) {
    if (s.op != HE_GATHER) return false;
    if (s.rank == 2 && s.left[0] == 1 && s.left[1] == s.dims[0]) {
        batches = 1;
        dst_rows = s.dims[0];
        dst_cols = s.dims[1];
        return true;
    }
    if (s.rank == 3 && s.left[1] == 1 && s.left[2] == s.dims[1] &&
        s.left[0] == s.dims[1] * s.dims[2]) {
        batches = s.dims[0];
        dst_rows = s.dims[1];
        dst_cols = s.dims[2];
        return true;
    }
    return false;
}

inline bool match_permute_0213_spec(const HemeSpec &s, uint64_t &d0, uint64_t &d1,
                                    uint64_t &d2, uint64_t &d3) {
    if (s.op != HE_GATHER) return false;
    if (s.rank == 4 && s.left[3] == 1 && s.left[1] == s.dims[3] &&
        s.left[2] == s.dims[1] * s.dims[3] &&
        s.left[0] == s.dims[1] * s.dims[2] * s.dims[3]) {
        d0 = s.dims[0];
        d1 = s.dims[1];
        d2 = s.dims[2];
        d3 = s.dims[3];
        return true;
    }
    if (s.rank == 3 && s.left[2] == 1 && s.left[0] == s.dims[2] &&
        s.left[1] == s.dims[0] * s.dims[2]) {
        d0 = 1;
        d1 = s.dims[0];
        d2 = s.dims[1];
        d3 = s.dims[2];
        return true;
    }
    return false;
}

// Match `repeat_interleave(x, group, axis=1)` over `[B, Hkv, Tk, Dh]` -> `[B, Hkv*group, Tk, Dh]`.
inline bool match_gqa_repeat_spec(const HemeSpec &s, uint64_t batches_q, uint64_t tk_dh,
                                  uint64_t &kv_batches, uint64_t &group) {
    if (s.op != HE_GATHER || s.count != batches_q * tk_dh) return false;
    if (s.rank == 3 && s.dims[2] == tk_dh &&
        s.left[0] == tk_dh && s.left[1] == 0 && s.left[2] == 1 &&
        s.dims[1] > 1 && s.dims[0] * s.dims[1] == batches_q) {
        kv_batches = s.dims[0];
        group = s.dims[1];
        return true;
    }
    if (s.rank == 2 && s.dims[1] == tk_dh &&
        s.left[0] == 0 && s.left[1] == 1 &&
        s.dims[0] == batches_q && batches_q > 1) {
        kv_batches = 1;
        group = batches_q;
        return true;
    }
    return false;
}

} // namespace heme
