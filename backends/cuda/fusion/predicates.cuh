// HemeSpec pattern predicates for CUDA single-op dispatch and fusion passes.
#pragma once

#include "../../common/engine.hpp"
#include "../../common/patterns.hpp"
#include "../kernels/common.cuh"

namespace heme {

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

} // namespace heme
