// Native schedule representation, ABI v4 plan validation, eager runner, and `Program<Runtime>` protocol.
#pragma once

#include "math.hpp"
#include "pool.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#define HE_TRY(expr) do { const int rc_ = (expr); if (rc_ != HE_OK) return rc_; } while (0)

namespace heme {

// --- Schedule representation ---

struct Slot {
    HemeSpec spec;
    float *data;
    uint32_t dtype = HE_DTYPE_F32;
    uint64_t byte_size = 0;

    void *raw() const { return static_cast<void *>(data); }
};

struct Update {
    uint64_t target, source;
};

struct ReplayKey {
    uint64_t index;
    uint8_t phase;
    bool training;
    uint64_t tag = 0;
    bool operator==(const ReplayKey &o) const {
        return index == o.index && phase == o.phase && training == o.training && tag == o.tag;
    }
};

inline uint64_t mix_u64_pair(uint64_t a, uint64_t b) {
    uint64_t h = a * 0x9e3779b97f4a7c15ULL ^ (b + 0xbf58476d1ce4e5b9ULL);
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

// --- Plan validation ---

inline bool mul_checked(uint64_t a, uint64_t b, uint64_t &out) {
    if (a && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool prod3_eq(uint64_t a, uint64_t b, uint64_t c, uint64_t expected) {
    uint64_t ab = 0, abc = 0;
    return a && b && c && mul_checked(a, b, ab) && mul_checked(ab, c, abc) && abc == expected;
}

inline bool prod5_eq(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t expected) {
    uint64_t p = 1;
    for (uint64_t v : {a, b, c, d, e}) {
        if (!v || !mul_checked(p, v, p)) return false;
    }
    return p == expected;
}

inline uint32_t resolve_slot_dtype(const HemeSpec &s, uint32_t storage_dtype) {
    if (s.dtype != HE_DTYPE_F32) return static_cast<uint32_t>(s.dtype);
    if (s.op == HE_CAST) return HE_DTYPE_F32;
    if (storage_dtype != HE_DTYPE_F32 && s.count > 1 &&
        s.op != HE_ARGMAX && s.op != HE_ARGMIN && s.op != HE_TOPK_INDICES &&
        s.op != HE_CUSTOM) {
        return storage_dtype;
    }
    return HE_DTYPE_F32;
}

// Validate the maximum address reachable by each strided operand. Zero
// strides (broadcast axes) do not enlarge the required storage.
inline bool fits(const HemeSpec &s, const uint64_t *strides, uint64_t extent, uint64_t size) {
    if (size == 0) return false;
    if (s.rank == 0) return extent == size;
    uint64_t available = size - 1;
    for (uint64_t i = 0; i < s.rank; ++i) {
        const uint64_t dim = s.dims[i];
        if (!dim || extent % dim != 0) return false;
        extent /= dim;
        if (strides[i] && dim - 1 > available / strides[i]) return false;
        available -= (dim - 1) * strides[i];
    }
    return extent == 1;
}

inline bool valid_window(const HemeSpec &s, uint64_t x) {
    if (s.rank != 4 || !s.left[0] || !s.left[1] || !s.left[2]) return false;
    uint64_t stride_h = 0, pad_h = 0, stride_w = 0, pad_w = 0, dil_h = 0, dil_w = 0;
    window_params(s, stride_h, pad_h, stride_w, pad_w, dil_h, dil_w);
    if (!stride_h || !stride_w || !dil_h || !dil_w) return false;
    uint64_t image = s.op == HE_UNFOLD ? x : s.count;
    uint64_t patches = s.op == HE_UNFOLD ? s.count : x;
    for (unsigned i = 0; i < 4; ++i) {
        if (!s.dims[i] || image % s.dims[i]) return false;
        image /= s.dims[i];
    }
    const uint64_t strides[2] = {stride_h, stride_w};
    const uint64_t pads[2] = {pad_h, pad_w};
    const uint64_t dils[2] = {dil_h, dil_w};
    const uint64_t outs[2] = {s.rows, s.cols};
    for (unsigned axis = 0; axis < 2; ++axis) {
        const uint64_t d = s.dims[axis + 1], kernel = s.left[axis];
        if (kernel - 1 > (UINT64_MAX - 1) / dils[axis]) return false;
        const uint64_t eff_k = (kernel - 1) * dils[axis] + 1;
        if (pads[axis] > (UINT64_MAX - d) / 2 || d + pads[axis] * 2 < eff_k) return false;
        if ((d + pads[axis] * 2 - eff_k) / strides[axis] + 1 != outs[axis]) return false;
    }
    for (uint64_t d : {s.dims[0], s.rows, s.cols, s.left[0], s.left[1], s.dims[3]}) {
        if (!d || patches % d) return false;
        patches /= d;
    }
    return image == 1 && patches == 1;
}

inline bool valid_conv3d(const HemeSpec &s, const Slot *slots, size_t i, uint32_t out_dt) {
    if (s.rank != 5 || (s.flags & ~1ULL) != 0) return false;
    if (s.a >= i || s.b >= i) return false;
    if (!is_float_dtype(slots[s.a].dtype) || !is_float_dtype(slots[s.b].dtype) ||
        !is_float_dtype(out_dt)) return false;
    const uint64_t N = s.dims[0], D = s.dims[1], H = s.dims[2], W = s.dims[3], C_in = s.dims[4];
    const uint64_t out_D = s.dims[5], out_H = s.dims[6], out_W = s.dims[7], C_out = s.dims[8];
    const uint64_t kD = s.left[0], kH = s.left[1], kW = s.left[2];
    const uint64_t sd = s.left[3], sh = s.left[4], sw = s.left[5];
    const uint64_t pd = s.left[6], ph = s.left[7], pw = s.left[8];
    const uint64_t dd = s.left[9] ? s.left[9] : 1;
    const uint64_t dh = s.left[10] ? s.left[10] : 1;
    const uint64_t dw = s.left[11] ? s.left[11] : 1;
    const uint64_t groups = s.left[12] ? s.left[12] : 1;
    if (!N || !D || !H || !W || !C_in || !out_D || !out_H || !out_W || !C_out) return false;
    if (!kD || !kH || !kW || !sd || !sh || !sw || !dd || !dh || !dw || !groups) return false;
    if ((C_in % groups) != 0 || (C_out % groups) != 0) return false;
    const uint64_t ins[3] = {D, H, W};
    const uint64_t ks[3] = {kD, kH, kW};
    const uint64_t st[3] = {sd, sh, sw};
    const uint64_t pa[3] = {pd, ph, pw};
    const uint64_t di[3] = {dd, dh, dw};
    const uint64_t ou[3] = {out_D, out_H, out_W};
    for (unsigned axis = 0; axis < 3; ++axis) {
        if (ks[axis] - 1 > (UINT64_MAX - 1) / di[axis]) return false;
        const uint64_t eff_k = (ks[axis] - 1) * di[axis] + 1;
        if (pa[axis] > (UINT64_MAX - ins[axis]) / 2 || ins[axis] + pa[axis] * 2 < eff_k) return false;
        if ((ins[axis] + pa[axis] * 2 - eff_k) / st[axis] + 1 != ou[axis]) return false;
    }
    const uint64_t c_in_g = C_in / groups;
    uint64_t out_dh = 0, out_dhw = 0, m_vox = 0, k_elems = 0, out_total = 0;
    if (!mul_checked(out_D, out_H, out_dh) || !mul_checked(out_dh, out_W, out_dhw)) return false;
    if (!mul_checked(N, out_dhw, m_vox)) return false;
    uint64_t kd_kh = 0, kdhw = 0;
    if (!mul_checked(kD, kH, kd_kh) || !mul_checked(kd_kh, kW, kdhw) ||
        !mul_checked(kdhw, c_in_g, k_elems)) return false;
    if (!mul_checked(m_vox, C_out, out_total)) return false;
    if (s.rows != m_vox || s.cols != C_out || s.inner != k_elems || s.count != out_total) return false;
    if (!prod5_eq(N, D, H, W, C_in, slots[s.a].spec.count)) return false;
    uint64_t w_total = 0;
    if (!mul_checked(k_elems, C_out, w_total) || slots[s.b].spec.count != w_total) return false;
    if ((s.flags & 1ULL) != 0) {
        if (s.c >= i || slots[s.c].spec.count != C_out || !is_float_dtype(slots[s.c].dtype)) {
            return false;
        }
    }
    return true;
}

inline bool valid_qmatmul(const HemeSpec &s, const Slot *slots, size_t i, uint32_t out_dtype) {
    if (s.rank != 0 || s.a >= i || s.b >= i || s.flags > HE_QUANT_Q8_0) return false;
    if (!s.rows || !s.cols || !s.inner || !is_float_dtype(out_dtype)) return false;
    uint64_t mn = 0, mk = 0;
    if (!mul_checked(s.rows, s.cols, mn) || mn != s.count) return false;
    if (!mul_checked(s.rows, s.inner, mk) || slots[s.a].spec.count != mk) return false;
    const uint32_t a_dt = slots[s.a].dtype;
    const uint32_t b_dt = slots[s.b].dtype;
    if (s.flags == HE_QUANT_Q4_0 || s.flags == HE_QUANT_Q8_0 || s.flags == HE_QUANT_W4A16_NF4) {
        const uint32_t expected_b =
            s.flags == HE_QUANT_Q4_0 ? HE_DTYPE_Q4_0
                                     : (s.flags == HE_QUANT_Q8_0 ? HE_DTYPE_Q8_0 : HE_DTYPE_Q4_NF4);
        if (!is_float_dtype(a_dt) || b_dt != expected_b || (s.inner & 31ULL) != 0) return false;
        uint64_t nk = 0;
        return mul_checked(s.cols, s.inner, nk) && slots[s.b].spec.count == nk;
    }
    if (s.flags == HE_QUANT_W4A16_INT4) {
        if (s.c >= i || !is_float_dtype(a_dt) || b_dt != HE_DTYPE_U8 ||
            slots[s.c].dtype != HE_DTYPE_F32 || (s.inner & 1ULL) != 0) {
            return false;
        }
        const uint64_t group_size = s.left[0] ? s.left[0] : s.inner;
        if (group_size < 2 || (s.inner % group_size) != 0) return false;
        uint64_t nb = 0, nsc = 0;
        return mul_checked(s.cols, s.inner >> 1, nb) && slots[s.b].spec.count == nb &&
               mul_checked(s.cols, s.inner / group_size, nsc) && slots[s.c].spec.count == nsc;
    }
    // HE_QUANT_W8A8
    if (s.c >= i || a_dt != HE_DTYPE_I8 || b_dt != HE_DTYPE_I8 || slots[s.c].dtype != HE_DTYPE_F32) {
        return false;
    }
    uint64_t nk = 0;
    if (!mul_checked(s.cols, s.inner, nk) || slots[s.b].spec.count != nk) return false;
    const uint64_t c_cnt = slots[s.c].spec.count;
    return c_cnt == 2 || (s.rows <= UINT64_MAX - s.cols && c_cnt == s.rows + s.cols);
}

inline bool valid_grouped_gemm(const HemeSpec &s, const Slot *slots, size_t i, uint32_t out_dt) {
    if (s.rank != 1 || s.a >= i || s.b >= i || s.c >= i || (s.flags & ~1ULL) != 0) return false;
    if (!is_float_dtype(slots[s.a].dtype) || !is_float_dtype(slots[s.b].dtype) ||
        !is_float_dtype(out_dt)) return false;
    const uint64_t E = s.dims[0];
    if (!E || !s.rows || !s.cols || !s.inner) return false;
    uint64_t mn = 0, mk = 0;
    if (!mul_checked(s.rows, s.cols, mn) || mn != s.count) return false;
    if (!mul_checked(s.rows, s.inner, mk) || slots[s.a].spec.count != mk) return false;
    if (!prod3_eq(E, s.inner, s.cols, slots[s.b].spec.count)) return false;
    const uint32_t c_dt = slots[s.c].dtype;
    if (c_dt != HE_DTYPE_I32 && c_dt != HE_DTYPE_I64 && c_dt != HE_DTYPE_F32) return false;
    return slots[s.c].spec.count == E + 1;
}

inline bool valid_paged_attn(const HemeSpec &s, const Slot *slots, size_t i, uint32_t out_dt) {
    if (s.rank != 8 || s.a >= i || s.b >= i || s.c >= i) return false;
    if (!is_float_dtype(slots[s.a].dtype) || !is_float_dtype(slots[s.b].dtype) ||
        !is_float_dtype(out_dt)) return false;
    const uint64_t num_seqs = s.dims[0];
    const uint64_t Hq = s.dims[1];
    const uint64_t Hkv = s.dims[2];
    const uint64_t Dh = s.dims[3];
    const uint64_t num_blocks = s.dims[4];
    const uint64_t blk_sz = s.dims[5];
    const uint64_t max_blks = s.dims[6];
    if (!num_seqs || !Hq || !Hkv || !Dh || !num_blocks || !blk_sz || !max_blks) return false;
    if ((Hq % Hkv) != 0 || Dh > 256) return false;
    if (s.rows != num_seqs || s.cols != Hq || s.inner != Dh) return false;
    if (!prod3_eq(num_seqs, Hq, Dh, s.count) || slots[s.a].spec.count != s.count) return false;
    if (!prod5_eq(2ULL, num_blocks, Hkv, blk_sz, Dh, slots[s.b].spec.count)) return false;
    if (max_blks == UINT64_MAX) return false;
    uint64_t meta_cnt = 0;
    if (!mul_checked(num_seqs, 1ULL + max_blks, meta_cnt) || slots[s.c].spec.count != meta_cnt) {
        return false;
    }
    const uint32_t c_dt = slots[s.c].dtype;
    return c_dt == HE_DTYPE_I32 || c_dt == HE_DTYPE_I64 || c_dt == HE_DTYPE_F32;
}

inline bool valid_flash_attn_varlen(const HemeSpec &s, const Slot *slots, size_t i, uint32_t out_dt) {
    if (s.rank != 8 || s.a >= i || s.b >= i || s.c >= i) return false;
    if (!is_float_dtype(slots[s.a].dtype) || !is_float_dtype(slots[s.b].dtype) ||
        !is_float_dtype(out_dt)) return false;
    const uint64_t num_seqs = s.dims[0];
    const uint64_t max_seqlen_q = s.dims[1];
    const uint64_t Hq = s.dims[2];
    const uint64_t Hkv = s.dims[3];
    const uint64_t Dh = s.dims[4];
    const uint64_t total_q = s.dims[5];
    const uint64_t total_k = s.dims[6];
    if (!num_seqs || !max_seqlen_q || !Hq || !Hkv || !Dh || !total_q || !total_k) return false;
    if ((Hq % Hkv) != 0 || Dh > 256) return false;
    if (s.rows != total_q || s.cols != Hq || s.inner != Dh) return false;
    if (!prod3_eq(total_q, Hq, Dh, s.count) || slots[s.a].spec.count != s.count) return false;
    uint64_t tk_hkv = 0, kv_plane = 0, kv_total = 0;
    if (!mul_checked(total_k, Hkv, tk_hkv) || !mul_checked(tk_hkv, Dh, kv_plane) ||
        !mul_checked(2ULL, kv_plane, kv_total) || slots[s.b].spec.count != kv_total) {
        return false;
    }
    if (num_seqs == UINT64_MAX) return false;
    uint64_t cu_len = 0;
    if (!mul_checked(2ULL, num_seqs + 1ULL, cu_len) || slots[s.c].spec.count != cu_len) return false;
    const uint32_t c_dt = slots[s.c].dtype;
    return c_dt == HE_DTYPE_I32 || c_dt == HE_DTYPE_I64 || c_dt == HE_DTYPE_F32;
}

inline bool valid(const HemeSpec &s, const Slot *slots, size_t i, size_t initial,
                  bool raw_bytes = false, uint32_t storage_dtype = HE_DTYPE_F32) {
    if (!s.count || s.rank > HEME_RANK || !is_valid_dtype(static_cast<uint32_t>(s.dtype))) {
        return false;
    }
    const uint32_t out_dt = resolve_slot_dtype(s, storage_dtype);
    uint64_t out_bytes = 0;
    if (!dtype_byte_size(out_dt, s.count, out_bytes) || out_bytes > SIZE_MAX) return false;
    if (s.op == HE_LEAF) {
        if (raw_bytes) return initial == out_bytes;
        return is_float_dtype(out_dt) && initial == s.count;
    }
    if (initial) return false;
    if (s.op == HE_CUSTOM) {
        if (s.flags == 0) return false;
        if (has_a_operand(s) && s.a >= i) return false;
        if (has_b_operand(s) && s.b >= i) return false;
        if (has_c_operand(s) && s.c >= i) return false;
        return true;
    }
    if (s.a >= i) return false;
    const uint64_t x = slots[s.a].spec.count;
    if (s.op == HE_CAST) {
        if (s.rank != 0 || x != s.count || !is_scalar_dtype(out_dt)) return false;
        const uint32_t src_dt = slots[s.a].dtype;
        return is_scalar_dtype(src_dt) || (is_quant_dtype(src_dt) && is_float_dtype(out_dt));
    }
    if (s.op == HE_QMATMUL) return valid_qmatmul(s, slots, i, out_dt);
    if (s.op == HE_CONV3D) return valid_conv3d(s, slots, i, out_dt);
    if (s.op == HE_GROUPED_GEMM) return valid_grouped_gemm(s, slots, i, out_dt);
    if (s.op == HE_PAGED_ATTN) return valid_paged_attn(s, slots, i, out_dt);
    if (s.op == HE_OP_FLASH_ATTN_VARLEN) return valid_flash_attn_varlen(s, slots, i, out_dt);

    // General v3 ops (`HE_UNFOLD`..`HE_INDEX_ADD`) operate on scalar elements, never block-quantized buffers.
    if (is_quant_dtype(out_dt) || is_quant_dtype(slots[s.a].dtype)) return false;

    if (s.op == HE_UNFOLD || s.op == HE_FOLD) return valid_window(s, x);
    if (s.op == HE_GATHER) return fits(s, s.left, s.count, x);
    if (s.op == HE_COPY) return !s.rank && x == s.count && slots[s.a].dtype == out_dt;
    if (is_unary_op(s.op)) return !s.rank && x == s.count;
    if (is_reduce_op(s.op) || s.op == HE_LOG_SOFTMAX) {
        if (s.rank || !s.cols || !s.inner || x % s.cols || (x / s.cols) % s.inner) return false;
        return s.count == (s.op == HE_LOG_SOFTMAX ? x : x / s.cols);
    }
    if (s.op == HE_SLICE) {
        if (s.rank || !s.left[0] || !s.left[2] || s.left[1] >= s.left[0] || !s.cols) return false;
        if (s.cols - 1 > (s.left[0] - 1 - s.left[1]) / s.left[2]) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, x) && prod3_eq(s.rows, s.cols, s.inner, s.count);
    }
    if (s.op == HE_PAD) {
        if (s.rank || !s.cols || s.left[2] > HE_PAD_REPLICATE) return false;
        if (s.left[2] == HE_PAD_REFLECT && (s.left[0] >= s.cols || s.left[1] >= s.cols)) return false;
        if (s.left[0] > UINT64_MAX - s.cols) return false;
        const uint64_t mid = s.cols + s.left[0];
        if (s.left[1] > UINT64_MAX - mid) return false;
        return prod3_eq(s.rows, s.cols, s.inner, x) &&
               prod3_eq(s.rows, mid + s.left[1], s.inner, s.count);
    }
    if (s.op == HE_TOPK_INDICES) {
        if (s.rank || s.flags > 1 || !s.left[0] || s.left[0] > s.cols) return false;
        return prod3_eq(s.rows, s.cols, s.inner, x) && prod3_eq(s.rows, s.left[0], s.inner, s.count);
    }
    if (s.b >= i || is_quant_dtype(slots[s.b].dtype)) return false;
    const uint64_t y = slots[s.b].spec.count;
    if (is_binary_op(s.op)) return fits(s, s.left, s.count, x) && fits(s, s.right, s.count, y);
    if (s.op == HE_MATMUL) {
        const bool all_float = is_float_dtype(slots[s.a].dtype) &&
                               is_float_dtype(slots[s.b].dtype) && is_float_dtype(out_dt);
        const bool all_int = is_int_dtype(slots[s.a].dtype) &&
                             is_int_dtype(slots[s.b].dtype) && is_int_dtype(out_dt);
        if (!all_float && !all_int) return false;
        if (!s.rows || !s.cols || !s.inner ||
            s.rows > INT_MAX || s.cols > INT_MAX || s.inner > INT_MAX) return false;
        const uint64_t a = s.rows * s.inner, b = s.inner * s.cols, c = s.rows * s.cols;
        if (x % a || y % b || s.count % c) return false;
        return fits(s, s.left, s.count / c, x / a) && fits(s, s.right, s.count / c, y / b);
    }
    if (s.op == HE_CONCAT) {
        if (s.rank || !s.left[0] || !s.left[1] || s.left[0] > UINT64_MAX - s.left[1]) return false;
        if (s.cols != s.left[0] + s.left[1]) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, x) &&
               prod3_eq(s.rows, s.left[1], s.inner, y) &&
               prod3_eq(s.rows, s.cols, s.inner, s.count);
    }
    if (s.op == HE_RAND_UNIFORM) return !s.rank && x == 1 && y == 1;
    if (s.op == HE_GATHER_AXIS) {
        if (s.rank || !s.left[0] || y != s.count) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, x) && prod3_eq(s.rows, s.cols, s.inner, s.count);
    }
    if (s.op == HE_INDEX_SELECT) {
        if (s.rank || !s.left[0] || y != s.cols) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, x) && prod3_eq(s.rows, s.cols, s.inner, s.count);
    }
    if (s.c >= i || is_quant_dtype(slots[s.c].dtype)) return false;
    const uint64_t z = slots[s.c].spec.count;
    if (s.op == HE_SELECT) return !s.rank && x == s.count && y == s.count && z == s.count;
    if (s.op == HE_SCATTER_ADD) {
        if (s.rank || !s.left[0] || x != s.count || z != y) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, s.count) && prod3_eq(s.rows, s.cols, s.inner, y);
    }
    if (s.op == HE_INDEX_ADD) {
        if (s.rank || !s.left[0] || x != s.count || y != s.cols) return false;
        return prod3_eq(s.rows, s.left[0], s.inner, s.count) && prod3_eq(s.rows, s.cols, s.inner, z);
    }
    return false;
}

// --- Host float <-> typed storage conversion helpers (hoisted per-dtype loops for vectorization) ---

inline void host_pack_floats(const float *src, size_t n, uint32_t dtype, std::vector<uint8_t> &out) {
    uint64_t bytes = 0;
    dtype_byte_size(dtype, n, bytes);
    out.resize(static_cast<size_t>(bytes));
    uint8_t *dst = out.data();
    switch (dtype) {
    case HE_DTYPE_F32:
        if (bytes > 0) std::memcpy(dst, src, static_cast<size_t>(bytes));
        return;
    case HE_DTYPE_F64: {
        auto *d = reinterpret_cast<double *>(dst);
        for (size_t k = 0; k < n; ++k) d[k] = static_cast<double>(src[k]);
        return;
    }
    case HE_DTYPE_F16: {
        auto *d = reinterpret_cast<uint16_t *>(dst);
        for (size_t k = 0; k < n; ++k) d[k] = f32_to_f16_rne(src[k]);
        return;
    }
    case HE_DTYPE_BF16: {
        auto *d = reinterpret_cast<uint16_t *>(dst);
        for (size_t k = 0; k < n; ++k) d[k] = f32_to_bf16_rne(src[k]);
        return;
    }
    case HE_DTYPE_F8_E4M3:
        for (size_t k = 0; k < n; ++k) dst[k] = f32_to_f8_e4m3_rne(src[k]);
        return;
    case HE_DTYPE_F8_E5M2:
        for (size_t k = 0; k < n; ++k) dst[k] = f32_to_f8_e5m2_rne(src[k]);
        return;
    default:
        for (size_t k = 0; k < n; ++k) store_f32_as_scalar(dst, dtype, k, src[k]);
        return;
    }
}

inline void host_unpack_floats(const uint8_t *src, size_t n, uint32_t dtype, float *dst) {
    switch (dtype) {
    case HE_DTYPE_F32:
        if (n > 0) std::memcpy(dst, src, n * sizeof(float));
        return;
    case HE_DTYPE_F64: {
        const auto *s = reinterpret_cast<const double *>(src);
        for (size_t k = 0; k < n; ++k) dst[k] = static_cast<float>(s[k]);
        return;
    }
    case HE_DTYPE_F16: {
        const auto *s = reinterpret_cast<const uint16_t *>(src);
        for (size_t k = 0; k < n; ++k) dst[k] = f16_to_f32(s[k]);
        return;
    }
    case HE_DTYPE_BF16: {
        const auto *s = reinterpret_cast<const uint16_t *>(src);
        for (size_t k = 0; k < n; ++k) dst[k] = bf16_to_f32(s[k]);
        return;
    }
    case HE_DTYPE_F8_E4M3:
        for (size_t k = 0; k < n; ++k) dst[k] = f8_e4m3_to_f32(src[k]);
        return;
    case HE_DTYPE_F8_E5M2:
        for (size_t k = 0; k < n; ++k) dst[k] = f8_e5m2_to_f32(src[k]);
        return;
    default:
        for (size_t k = 0; k < n; ++k) dst[k] = load_scalar_as_f32(src, dtype, k);
        return;
    }
}

// --- Optional ABI v4.1 runtime capability detection traits ---

namespace detail {

template <typename T, typename = void> struct has_stream_ops : std::false_type {};
template <typename T>
struct has_stream_ops<T, std::void_t<
    decltype(std::declval<T &>().stream_create(std::declval<void **>())),
    decltype(std::declval<T &>().stream_destroy(std::declval<void *>())),
    decltype(std::declval<T &>().stream_sync(std::declval<void *>())),
    decltype(std::declval<T &>().event_create(std::declval<void **>())),
    decltype(std::declval<T &>().event_destroy(std::declval<void *>())),
    decltype(std::declval<T &>().event_record(std::declval<void *>(), std::declval<void *>())),
    decltype(std::declval<T &>().event_wait(std::declval<void *>(), std::declval<void *>()))>>
    : std::true_type {};

template <typename T, typename = void> struct has_async_exec : std::false_type {};
template <typename T>
struct has_async_exec<T, std::void_t<
    decltype(std::declval<T &>().execute_forward_async(
        std::declval<const Slot *>(), std::declval<uint64_t>(), std::declval<uint8_t>(),
        std::declval<void *>())),
    decltype(std::declval<T &>().execute_train_async(
        std::declval<const Slot *>(), std::declval<uint64_t>(), std::declval<const Update *>(),
        std::declval<size_t>(), std::declval<uint64_t>(), std::declval<void *>(),
        std::declval<float *>())),
    decltype(std::declval<T &>().write_bytes_async(
        std::declval<void *>(), std::declval<const uint8_t *>(), std::declval<size_t>(),
        std::declval<void *>())),
    decltype(std::declval<T &>().read_bytes_async(
        std::declval<const void *>(), std::declval<uint8_t *>(), std::declval<size_t>(),
        std::declval<void *>()))>>
    : std::true_type {};

template <typename T, typename = void> struct has_collective_async : std::false_type {};
template <typename T>
struct has_collective_async<T, std::void_t<
    decltype(std::declval<T &>().collective_wait(std::declval<void *>(), std::declval<void *>())),
    decltype(std::declval<T &>().collective_poll(std::declval<void *>(), std::declval<int32_t *>()))>>
    : std::true_type {};

template <typename T, typename = void> struct has_device_bufs : std::false_type {};
template <typename T>
struct has_device_bufs<T, std::void_t<
    decltype(T::buf_alloc(std::declval<int32_t>(), std::declval<uint64_t>(),
                          std::declval<uint32_t>(), std::declval<void **>())),
    decltype(T::buf_free(std::declval<void *>())),
    decltype(T::buf_write(std::declval<void *>(), std::declval<const uint8_t *>(),
                          std::declval<size_t>())),
    decltype(T::buf_read(std::declval<void *>(), std::declval<uint8_t *>(),
                         std::declval<size_t>())),
    decltype(T::buf_copy_d2d(std::declval<void *>(), std::declval<uint64_t>(),
                             std::declval<void *>(), std::declval<uint64_t>(),
                             std::declval<size_t>())),
    decltype(T::exec_eager_op(std::declval<int32_t>(), std::declval<const HemeSpec *>(),
                              std::declval<void *const *>(), std::declval<size_t>(),
                              std::declval<void *>(), std::declval<uint32_t>())),
    decltype(T::buf_raw_ptr(std::declval<void *>())),
    decltype(T::buf_meta(std::declval<void *>(), std::declval<int32_t &>(),
                         std::declval<uint64_t &>(), std::declval<uint32_t &>(),
                         std::declval<uint64_t &>()))>>
    : std::true_type {};

template <typename T, typename = void> struct has_slot_d2d : std::false_type {};
template <typename T>
struct has_slot_d2d<T, std::void_t<
    decltype(T::copy_slot_d2d(std::declval<T *>(), std::declval<void *>(),
                              std::declval<T *>(), std::declval<const void *>(),
                              std::declval<size_t>()))>>
    : std::true_type {};

template <typename T, typename = void> struct has_interop_ops : std::false_type {};
template <typename T>
struct has_interop_ops<T, std::void_t<
    decltype(T::host_alloc_pinned(std::declval<int32_t>(), std::declval<size_t>(),
                                  std::declval<void **>())),
    decltype(T::host_free_pinned(std::declval<void *>())),
    decltype(T::dlpack_export(std::declval<void *>(), std::declval<const int64_t *>(),
                              std::declval<int32_t>(), std::declval<void **>())),
    decltype(T::dlpack_import(std::declval<int32_t>(), std::declval<void *>(),
                              std::declval<void **>(), std::declval<uint64_t *>(),
                              std::declval<uint32_t *>())),
    decltype(T::ipc_export_handle(std::declval<void *>(), std::declval<uint8_t *>(),
                                  std::declval<size_t *>())),
    decltype(T::ipc_import_handle(std::declval<int32_t>(), std::declval<const uint8_t *>(),
                                  std::declval<size_t>(), std::declval<uint64_t>(),
                                  std::declval<uint32_t>(), std::declval<void **>()))>>
    : std::true_type {};

template <typename T, typename = void> struct has_typed_objective : std::false_type {};
template <typename T>
struct has_typed_objective<T, std::void_t<decltype(T::supports_typed_objective)>>
    : std::true_type {};

} // namespace detail

inline bool memory_overlaps(const void *a, uint64_t a_bytes, const void *b, uint64_t b_bytes) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y + b_bytes && y < x + a_bytes;
}

// --- Backend protocol engine ---

// The command order, transfer contract, validation, buffer pooling and atomic update
// protocol are also exercised by the host-only conformance test in ../tests.
// Runs one op on device buffers as a graph: a leaf per input buffer, then the op itself.
// `Handle::storage` needs `dev`, `va`, `count`, `dtype` and `bytes`.
template <class Runtime, class Handle>
int exec_eager_as_graph(int32_t device, const HemeSpec *spec, void *const *in_bufs,
                        size_t in_count, void *out_buf, uint32_t math_mode) {
    if (in_count > 3) return HE_INVALID;
    Runtime rt;
    HE_TRY(rt.init(device));
    rt.math_mode = math_mode;
    Slot slots[4]{};
    for (size_t k = 0; k <= in_count; ++k) {
        auto *h = static_cast<Handle *>(k < in_count ? in_bufs[k] : out_buf);
        if (!h || !h->storage || h->storage->dev != rt.dev) return HE_INVALID;
        const auto &st = *h->storage;
        HemeSpec leaf{};
        leaf.op = HE_LEAF;
        leaf.count = st.count;
        leaf.dtype = st.dtype;
        slots[k] = Slot{leaf, reinterpret_cast<float *>(st.va), st.dtype, st.bytes};
    }
    Slot &out = slots[in_count];
    HemeSpec op = *spec;
    op.dtype = out.dtype;
    if (op.count != out.spec.count || !valid(op, slots, in_count, 0, true, out.dtype)) return HE_INVALID;
    out.spec = op;
    return rt.execute_forward(slots, in_count + 1, 0);
}

template <class Runtime>
class Program {
    static constexpr size_t kStackWorld = 16;
    static constexpr size_t kStackSlots = 64;

    Runtime runtime{};
    size_t capacity = 0, size = 0, changes = 0;
    uint64_t lazy_count = 0;
    uint64_t swap_state_hash = 0;
    uint8_t phase = 0;
    HemeSessionOptions options{HE_MATH_PEDANTIC_F32, 0, HE_DTYPE_F32};
    bool pool_materialized = false;
    bool pool_is_bytes = false;
    bool any_typed_slot = false;
    uint64_t pool_arena_bytes = 0;
    void *pool_arena = nullptr;
    std::vector<uint8_t> slot_dedicated;
    std::vector<uint8_t> slot_is_bytes;
    std::vector<uint8_t> slot_aliased;
    std::vector<uint8_t> update_target_seen;
    std::vector<uint8_t> update_source_seen;
    std::vector<uint8_t> host_byte_scratch;
    std::vector<Update> subset_scratch;
    std::vector<uint32_t> subset_target_gen;
    std::vector<uint32_t> subset_source_gen;
    uint32_t subset_gen = 0;
    std::unique_ptr<Slot[]> slots;
    std::unique_ptr<Update[]> updates;

    bool has_typed_slots() const {
        return any_typed_slot || options.storage_dtype != HE_DTYPE_F32;
    }

    int alloc_slot_storage(uint32_t dtype, uint64_t count, uint64_t bytes,
                           float *&ptr_out, uint8_t &is_bytes_out) {
        if (dtype == HE_DTYPE_F32) {
            HE_TRY(runtime.allocate(&ptr_out, static_cast<size_t>(count)));
            is_bytes_out = 0;
            return HE_OK;
        }
        void *raw = nullptr;
        HE_TRY(runtime.allocate_bytes(&raw, static_cast<size_t>(bytes)));
        ptr_out = static_cast<float *>(raw);
        is_bytes_out = 1;
        return HE_OK;
    }

    void free_slot_storage(float *ptr, uint8_t is_bytes) {
        if (!ptr) return;
        if (is_bytes) runtime.release_bytes(static_cast<void *>(ptr));
        else runtime.release(ptr);
    }

    int ensure_dedicated(uint64_t slot_idx) {
        if (!options.enable_buffer_pool || !pool_materialized) return HE_OK;
        if (slot_idx >= size || slot_dedicated[slot_idx]) return HE_OK;
        float *buffer = nullptr;
        uint8_t is_b = 0;
        HE_TRY(alloc_slot_storage(slots[slot_idx].dtype, slots[slot_idx].spec.count,
                                  slots[slot_idx].byte_size, buffer, is_b));
        runtime.invalidate_caches();
        slots[slot_idx].data = buffer;
        slot_dedicated[slot_idx] = 1;
        slot_is_bytes[slot_idx] = is_b;
        lazy_count = 0;
        return HE_OK;
    }

    int materialize_pool(uint64_t pinned_slot = UINT64_MAX) {
        if (!options.enable_buffer_pool) return HE_OK;
        if (!pool_materialized) {
            const bool typed = has_typed_slots();
            if (!typed) {
                const PoolPlan plan =
                    plan_buffer_pool(slots.get(), size, updates.get(), changes, pinned_slot);
                float *arena_f = nullptr;
                if (plan.arena_floats > 0) {
                    HE_TRY(runtime.allocate(&arena_f, static_cast<size_t>(plan.arena_floats)));
                }
                pool_arena = static_cast<void *>(arena_f);
                pool_arena_bytes = plan.arena_floats * sizeof(float);
                pool_is_bytes = false;
                for (size_t i = 0; i < size; ++i) {
                    if (slots[i].data != nullptr) continue;
                    if (plan.dedicated[i]) {
                        float *buffer = nullptr;
                        HE_TRY(runtime.allocate(&buffer, static_cast<size_t>(slots[i].spec.count)));
                        slots[i].data = buffer;
                        slot_dedicated[i] = 1;
                        slot_is_bytes[i] = 0;
                    } else {
                        slots[i].data = arena_f + plan.offsets[i];
                        slot_dedicated[i] = 0;
                        slot_is_bytes[i] = 0;
                    }
                }
            } else {
                const BytePoolPlan plan =
                    plan_buffer_pool_bytes(slots.get(), size, updates.get(), changes, pinned_slot);
                if (plan.arena_bytes > 0) {
                    HE_TRY(runtime.allocate_bytes(&pool_arena, static_cast<size_t>(plan.arena_bytes)));
                }
                pool_arena_bytes = plan.arena_bytes;
                pool_is_bytes = true;
                for (size_t i = 0; i < size; ++i) {
                    if (slots[i].data != nullptr) continue;
                    if (plan.dedicated[i]) {
                        float *buffer = nullptr;
                        uint8_t is_b = 0;
                        HE_TRY(alloc_slot_storage(slots[i].dtype, slots[i].spec.count,
                                                  slots[i].byte_size, buffer, is_b));
                        slots[i].data = buffer;
                        slot_dedicated[i] = 1;
                        slot_is_bytes[i] = is_b;
                    } else {
                        uint8_t *base = static_cast<uint8_t *>(pool_arena);
                        slots[i].data = reinterpret_cast<float *>(base + plan.offsets[i]);
                        slot_dedicated[i] = 0;
                        slot_is_bytes[i] = 1;
                    }
                }
            }
            pool_materialized = true;
            return HE_OK;
        }
        if (pinned_slot < size && !slot_dedicated[pinned_slot]) {
            HE_TRY(ensure_dedicated(pinned_slot));
        }
        return HE_OK;
    }

    static int open(int32_t device, size_t capacity, void **out) {
        if (capacity > PTRDIFF_MAX / sizeof(Slot)) return HE_ALLOC;
        std::unique_ptr<Program> p(new (std::nothrow) Program);
        if (!p) return HE_ALLOC;
        HE_TRY(p->runtime.init(device));
        p->slots.reset(new (std::nothrow) Slot[capacity]);
        p->updates.reset(new (std::nothrow) Update[capacity]);
        if (!p->slots || !p->updates) return HE_ALLOC;
        p->slot_dedicated.assign(capacity, 0);
        p->slot_is_bytes.assign(capacity, 0);
        p->slot_aliased.assign(capacity, 0);
        p->update_target_seen.assign(capacity, 0);
        p->update_source_seen.assign(capacity, 0);
        p->capacity = capacity;
        *out = p.release();
        return HE_OK;
    }

    static void close(void *p) { delete static_cast<Program *>(p); }

    static int set_options(void *ctx, const HemeSessionOptions *opt) {
        auto &p = *static_cast<Program *>(ctx);
        if (!opt || opt->math_mode > HE_MATH_FP8_E5M2 || opt->enable_buffer_pool > 1 ||
            !is_float_dtype(opt->storage_dtype)) {
            return HE_INVALID;
        }
        if (p.size > 0 && (opt->enable_buffer_pool != p.options.enable_buffer_pool ||
                           opt->storage_dtype != p.options.storage_dtype)) {
            return HE_INVALID;
        }
        HE_TRY(p.runtime.activate());
        HE_TRY(p.runtime.set_options(opt));
        p.options = *opt;
        p.runtime.set_pool_active(p.options.enable_buffer_pool != 0);
        p.lazy_count = 0;
        return HE_OK;
    }

    template <class WriteFn>
    int append_slot_impl(const HemeSpec *s, size_t payload_len, bool raw_bytes, WriteFn &&write_fn) {
        if (!s || size >= capacity ||
            !valid(*s, slots.get(), size, payload_len, raw_bytes, options.storage_dtype)) {
            return HE_INVALID;
        }
        const uint32_t slot_dt = resolve_slot_dtype(*s, options.storage_dtype);
        if (slot_dt != HE_DTYPE_F32) any_typed_slot = true;
        uint64_t bytes = 0;
        dtype_byte_size(slot_dt, s->count, bytes);
        HE_TRY(runtime.activate());
        if (!options.enable_buffer_pool || s->op == HE_LEAF) {
            float *buffer = nullptr;
            uint8_t is_b = 0;
            HE_TRY(alloc_slot_storage(slot_dt, s->count, bytes, buffer, is_b));
            slots[size] = Slot{*s, buffer, slot_dt, bytes};
            slot_dedicated[size] = 1;
            slot_is_bytes[size] = is_b;
            ++size;
            return payload_len ? write_fn(buffer, slot_dt) : HE_OK;
        }
        slots[size] = Slot{*s, nullptr, slot_dt, bytes};
        slot_dedicated[size] = 0;
        slot_is_bytes[size] = slot_dt != HE_DTYPE_F32 ? 1 : 0;
        ++size;
        return HE_OK;
    }

    int ensure_materialized_slot(uint64_t i) {
        HE_TRY(runtime.activate());
        if (lazy_count > 0 && i < lazy_count && runtime.slot_elided(lazy_count, phase, i)) {
            HE_TRY(runtime.execute_forward_full(slots.get(), lazy_count));
            HE_TRY(runtime.sync());
            lazy_count = 0;
        }
        return HE_OK;
    }

    static int append(void *ctx, const HemeSpec *s, const float *data, size_t n) {
        auto &p = *static_cast<Program *>(ctx);
        return p.append_slot_impl(s, n, false, [&](float *buffer, uint32_t slot_dt) {
            if (slot_dt == HE_DTYPE_F32) return p.runtime.write(buffer, data, n);
            host_pack_floats(data, n, slot_dt, p.host_byte_scratch);
            return p.runtime.write_bytes(static_cast<void *>(buffer), p.host_byte_scratch.data(),
                                         p.host_byte_scratch.size());
        });
    }

    static int append_typed(void *ctx, const HemeSpec *s, const uint8_t *data, size_t byte_len) {
        if (byte_len > 0 && !data) return HE_INVALID;
        auto &p = *static_cast<Program *>(ctx);
        return p.append_slot_impl(s, byte_len, true, [&](float *buffer, uint32_t) {
            return p.runtime.write_bytes(static_cast<void *>(buffer), data, byte_len);
        });
    }

    static int update(void *ctx, uint64_t target, uint64_t source) {
        auto &p = *static_cast<Program *>(ctx);
        if (p.pool_materialized || target >= p.size || source >= p.size || p.changes >= p.capacity ||
            p.slots[target].spec.op != HE_LEAF || p.slots[source].spec.op == HE_LEAF ||
            p.slots[target].spec.count != p.slots[source].spec.count ||
            p.slots[target].dtype != p.slots[source].dtype) return HE_INVALID;
        if (p.update_target_seen[target] || p.update_source_seen[source]) return HE_INVALID;
        p.update_target_seen[target] = 1;
        p.update_source_seen[source] = 1;
        p.updates[p.changes++] = Update{target, source};
        return HE_OK;
    }

    static int forward(void *ctx, uint64_t count) {
        auto &p = *static_cast<Program *>(ctx);
        if (count > p.size || p.size != p.capacity) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        HE_TRY(p.materialize_pool());
        p.lazy_count = 0;
        const ReplayKey key{count, p.phase, false, p.swap_state_hash};
        HE_TRY(p.runtime.replay(key, [&] {
            return p.runtime.execute_forward(p.slots.get(), count, p.phase);
        }));
        HE_TRY(p.runtime.sync());
        p.lazy_count = count;
        return HE_OK;
    }

    static int train(void *ctx, uint64_t objective, float *loss) {
        auto &p = *static_cast<Program *>(ctx);
        if (!p.changes || !loss || objective >= p.size || p.slots[objective].spec.count != 1 ||
            !is_float_dtype(p.slots[objective].dtype) || p.size != p.capacity)
            return HE_INVALID;
        if (p.slots[objective].dtype != HE_DTYPE_F32 && !detail::has_typed_objective<Runtime>::value) {
            return HE_UNSUPPORTED;
        }
        HE_TRY(p.runtime.activate());
        HE_TRY(p.materialize_pool(objective));
        p.lazy_count = 0;
        const ReplayKey key{objective, p.phase, true, p.swap_state_hash};
        HE_TRY(p.runtime.replay(key, [&] {
            return p.runtime.execute_train(p.slots.get(), p.size, p.updates.get(), p.changes, objective);
        }));
        HE_TRY(p.runtime.finish_validation(loss));
        if (!std::isfinite(*loss)) return HE_NONFINITE;
        for (size_t i = 0; i < p.changes; ++i) {
            const auto &u = p.updates[i];
            std::swap(p.slots[u.target].data, p.slots[u.source].data);
            std::swap(p.slot_is_bytes[u.target], p.slot_is_bytes[u.source]);
            std::swap(p.slot_aliased[u.target], p.slot_aliased[u.source]);
            p.swap_state_hash ^= mix_u64_pair(u.target, u.source);
        }
        p.phase ^= 1;
        return HE_OK;
    }

    // An upload may still be running. Only this session waits for it, but the buffer of an aliased slot has other users.
    int finish_write(uint64_t i) { return slot_aliased[i] ? runtime.sync() : HE_OK; }

    static int write(void *ctx, uint64_t i, const float *data, size_t n) {
        auto &p = *static_cast<Program *>(ctx);
        if (i >= p.size || p.slots[i].spec.op != HE_LEAF || n != p.slots[i].spec.count ||
            !is_float_dtype(p.slots[i].dtype)) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        p.lazy_count = 0;
        if (p.slots[i].dtype == HE_DTYPE_F32) {
            HE_TRY(p.runtime.write(p.slots[i].data, data, n));
            return p.finish_write(i);
        }
        host_pack_floats(data, n, p.slots[i].dtype, p.host_byte_scratch);
        HE_TRY(p.runtime.write_bytes(p.slots[i].raw(), p.host_byte_scratch.data(),
                                     p.host_byte_scratch.size()));
        return p.finish_write(i);
    }

    static int read(void *ctx, uint64_t i, float *data, size_t n) {
        auto &p = *static_cast<Program *>(ctx);
        if (i >= p.size || n != p.slots[i].spec.count || !p.slots[i].data ||
            !is_float_dtype(p.slots[i].dtype)) return HE_INVALID;
        HE_TRY(p.ensure_materialized_slot(i));
        if (p.slots[i].dtype == HE_DTYPE_F32) {
            return p.runtime.read(p.slots[i].data, data, n);
        }
        p.host_byte_scratch.resize(static_cast<size_t>(p.slots[i].byte_size));
        HE_TRY(p.runtime.read_bytes(p.slots[i].raw(), p.host_byte_scratch.data(),
                                    p.host_byte_scratch.size()));
        host_unpack_floats(p.host_byte_scratch.data(), n, p.slots[i].dtype, data);
        return HE_OK;
    }

    static int write_bytes(void *ctx, uint64_t i, const uint8_t *data, size_t byte_len) {
        auto &p = *static_cast<Program *>(ctx);
        if (i >= p.size || p.slots[i].spec.op != HE_LEAF || byte_len != p.slots[i].byte_size ||
            !p.slots[i].data || (byte_len > 0 && !data)) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        p.lazy_count = 0;
        HE_TRY(p.runtime.write_bytes(p.slots[i].raw(), data, byte_len));
        return p.finish_write(i);
    }

    static int read_bytes(void *ctx, uint64_t i, uint8_t *data, size_t byte_len) {
        auto &p = *static_cast<Program *>(ctx);
        if (i >= p.size || byte_len != p.slots[i].byte_size || !p.slots[i].data ||
            (byte_len > 0 && !data)) return HE_INVALID;
        HE_TRY(p.ensure_materialized_slot(i));
        return p.runtime.read_bytes(p.slots[i].raw(), data, byte_len);
    }

    static int register_custom_op(void *ctx, const char *name, HemeCustomOpFn fn,
                                  void *user_data, uint64_t *op_id_out) {
        auto &p = *static_cast<Program *>(ctx);
        if (!name || !name[0] || !fn || !op_id_out) return HE_INVALID;
        HE_TRY(p.runtime.activate());
        return p.runtime.register_custom_op(name, fn, user_data, op_id_out);
    }

    static int device_count(int32_t *out) { return Runtime::device_count(out); }
    static int device_info(int32_t device, HemeDeviceInfo *out) {
        return Runtime::device_info(device, out);
    }

    static int memory_stats(void *ctx, HemeMemoryStats *out) {
        auto &p = *static_cast<Program *>(ctx);
        if (!out) return HE_INVALID;
        uint64_t logical_bytes = 0;
        uint64_t dedicated_bytes = 0;
        uint64_t arena_bytes = 0;
        for (size_t i = 0; i < p.size; ++i) {
            logical_bytes += p.slots[i].byte_size;
        }
        if (!p.options.enable_buffer_pool) {
            dedicated_bytes = logical_bytes;
            arena_bytes = 0;
        } else if (p.pool_materialized) {
            for (size_t i = 0; i < p.size; ++i) {
                if (p.slot_dedicated[i]) dedicated_bytes += p.slots[i].byte_size;
            }
            arena_bytes = p.pool_arena_bytes;
        } else if (!p.has_typed_slots()) {
            const PoolPlan plan =
                plan_buffer_pool(p.slots.get(), p.size, p.updates.get(), p.changes);
            for (size_t i = 0; i < p.size; ++i) {
                if (plan.dedicated[i]) dedicated_bytes += p.slots[i].byte_size;
            }
            arena_bytes = plan.arena_floats * sizeof(float);
        } else {
            const BytePoolPlan plan =
                plan_buffer_pool_bytes(p.slots.get(), p.size, p.updates.get(), p.changes);
            for (size_t i = 0; i < p.size; ++i) {
                if (plan.dedicated[i]) dedicated_bytes += p.slots[i].byte_size;
            }
            arena_bytes = plan.arena_bytes;
        }
        const uint64_t peak_bytes = dedicated_bytes + arena_bytes;
        const uint64_t saved_bytes = logical_bytes > peak_bytes ? (logical_bytes - peak_bytes) : 0;
        out->total_slots = static_cast<uint64_t>(p.size);
        out->dedicated_bytes = dedicated_bytes;
        out->pooled_arena_bytes = arena_bytes;
        out->peak_bytes = peak_bytes;
        out->saved_bytes = saved_bytes;
        return HE_OK;
    }

    static int profile(void *ctx, uint64_t count, uint64_t *step_ns, uint64_t *total_ns) {
        auto &p = *static_cast<Program *>(ctx);
        if (count > p.size || p.size != p.capacity || !total_ns || (count > 0 && !step_ns))
            return HE_INVALID;
        HE_TRY(p.runtime.activate());
        HE_TRY(p.materialize_pool());
        p.lazy_count = 0;
        HE_TRY(p.runtime.begin_profile(p.slots.get(), count));
        const auto t_start = std::chrono::steady_clock::now();
        uint64_t sum_ns = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const auto &s = p.slots[i].spec;
            if (s.op == HE_LEAF) {
                step_ns[i] = 0;
                continue;
            }
            const float *lhs = has_a_operand(s) ? p.slots[s.a].data : nullptr;
            const float *rhs = has_b_operand(s) ? p.slots[s.b].data : nullptr;
            const float *aux = has_c_operand(s) ? p.slots[s.c].data : nullptr;
            uint64_t ns = 0;
            HE_TRY(p.runtime.profile_step(p.slots.get(), i, s, lhs, rhs, aux,
                                          p.slots[i].data, &ns));
            step_ns[i] = ns;
            sum_ns += ns;
        }
        HE_TRY(p.runtime.sync());
        const auto t_end = std::chrono::steady_clock::now();
        const uint64_t wall_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
        *total_ns = wall_ns > sum_ns ? wall_ns : sum_ns;
        return HE_OK;
    }

    static int train_subset(void *ctx, uint64_t objective,
                            const uint64_t *targets, const uint64_t *sources, size_t count,
                            float *loss) {
        auto &p = *static_cast<Program *>(ctx);
        if (!count || !targets || !sources || !loss || objective >= p.size ||
            p.slots[objective].spec.count != 1 || !is_float_dtype(p.slots[objective].dtype) ||
            p.size != p.capacity) {
            return HE_INVALID;
        }
        if (p.slots[objective].dtype != HE_DTYPE_F32 && !detail::has_typed_objective<Runtime>::value) {
            return HE_UNSUPPORTED;
        }
        if (p.subset_target_gen.size() < p.size) {
            p.subset_target_gen.assign(p.size, 0);
            p.subset_source_gen.assign(p.size, 0);
            p.subset_gen = 0;
        }
        if (++p.subset_gen == 0) {
            std::fill(p.subset_target_gen.begin(), p.subset_target_gen.end(), 0u);
            std::fill(p.subset_source_gen.begin(), p.subset_source_gen.end(), 0u);
            p.subset_gen = 1;
        }
        const uint32_t gen = p.subset_gen;
        p.subset_scratch.resize(count);
        uint64_t exec_limit = objective + 1;
        uint64_t subset_sig = 14695981039346656037ULL ^ static_cast<uint64_t>(count);
        for (size_t k = 0; k < count; ++k) {
            const uint64_t t = targets[k];
            const uint64_t src = sources[k];
            if (t >= p.size || src >= p.size ||
                p.slots[t].spec.op != HE_LEAF || p.slots[src].spec.op == HE_LEAF ||
                p.slots[t].spec.count != p.slots[src].spec.count ||
                p.slots[t].dtype != p.slots[src].dtype) {
                return HE_INVALID;
            }
            if (p.subset_target_gen[t] == gen || p.subset_source_gen[src] == gen) {
                return HE_INVALID;
            }
            p.subset_target_gen[t] = gen;
            p.subset_source_gen[src] = gen;
            p.subset_scratch[k] = Update{t, src};
            subset_sig = (subset_sig ^ mix_u64_pair(t, src)) * 1099511628211ULL;
            if (src + 1 > exec_limit) exec_limit = src + 1;
        }
        HE_TRY(p.runtime.activate());
        HE_TRY(p.materialize_pool(objective));
        for (size_t k = 0; k < count; ++k) {
            HE_TRY(p.ensure_dedicated(p.subset_scratch[k].target));
            HE_TRY(p.ensure_dedicated(p.subset_scratch[k].source));
        }
        p.lazy_count = 0;
        const ReplayKey key{objective, p.phase, true, mix_u64_pair(subset_sig, p.swap_state_hash)};
        HE_TRY(p.runtime.replay(key, [&] {
            return p.runtime.execute_train(p.slots.get(), exec_limit, p.subset_scratch.data(),
                                           count, objective);
        }));
        HE_TRY(p.runtime.finish_validation(loss));
        if (!std::isfinite(*loss)) return HE_NONFINITE;
        for (size_t k = 0; k < count; ++k) {
            const uint64_t t = p.subset_scratch[k].target;
            const uint64_t src = p.subset_scratch[k].source;
            std::swap(p.slots[t].data, p.slots[src].data);
            std::swap(p.slot_is_bytes[t], p.slot_is_bytes[src]);
            std::swap(p.slot_aliased[t], p.slot_aliased[src]);
            p.swap_state_hash ^= mix_u64_pair(t, src);
        }
        p.phase ^= 1;
        return HE_OK;
    }

    static int allreduce_mean(void *const *contexts, size_t world_size, uint64_t slot) {
        if (!contexts || world_size == 0) return HE_INVALID;
        auto *p0 = static_cast<Program *>(contexts[0]);
        if (!p0 || slot >= p0->size || !p0->slots[slot].data ||
            !is_float_dtype(p0->slots[slot].dtype)) return HE_INVALID;
        if (world_size == 1) return HE_OK;
        const uint32_t dt = p0->slots[slot].dtype;
        if (dt != HE_DTYPE_F32) {
            return collective_allreduce(nullptr, contexts, world_size, &slot, 1, HE_REDUCE_OP_MEAN);
        }
        const uint64_t count = p0->slots[slot].spec.count;
        Runtime *rt_stack[kStackWorld];
        float *buf_stack[kStackWorld];
        std::vector<Runtime *> rt_heap;
        std::vector<float *> buf_heap;
        Runtime **runtimes = rt_stack;
        float **buffers = buf_stack;
        if (world_size > kStackWorld) {
            rt_heap.resize(world_size);
            buf_heap.resize(world_size);
            runtimes = rt_heap.data();
            buffers = buf_heap.data();
        }
        for (size_t r = 0; r < world_size; ++r) {
            auto *pr = static_cast<Program *>(contexts[r]);
            if (!pr || slot >= pr->size || pr->slots[slot].spec.count != count ||
                pr->slots[slot].dtype != HE_DTYPE_F32 || !pr->slots[slot].data) {
                return HE_INVALID;
            }
            runtimes[r] = &pr->runtime;
            buffers[r] = pr->slots[slot].data;
            pr->lazy_count = 0;
        }
        return Runtime::allreduce_mean(runtimes, buffers, world_size, count);
    }

    // --- ABI v4 Communicator & Collective entrypoints ---

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        if (!id_out || !len_inout || *len_inout == 0) return HE_INVALID;
        return Runtime::comm_unique_id(id_out, len_inout);
    }

    static int comm_init_rank(void *ctx, int32_t world_size, int32_t rank,
                              const uint8_t *unique_id, size_t id_len, void **comm_out) {
        auto &p = *static_cast<Program *>(ctx);
        if (world_size <= 0 || rank < 0 || rank >= world_size || !unique_id || id_len == 0 ||
            !comm_out) {
            return HE_INVALID;
        }
        HE_TRY(p.runtime.activate());
        return p.runtime.comm_init_rank(world_size, rank, unique_id, id_len, comm_out);
    }

    static int comm_destroy(void *comm) {
        if (!comm) return HE_OK;
        return Runtime::comm_destroy(comm);
    }

    static int collective_allreduce(void *comm, void *const *contexts, size_t world_size,
                                    const uint64_t *slot_ids, size_t slot_count,
                                    uint32_t reduce_op) {
        if (!contexts || world_size == 0 || !slot_ids || slot_count == 0 ||
            reduce_op > HE_REDUCE_OP_MIN) return HE_INVALID;
        if (comm != nullptr && world_size != 1) return HE_INVALID;
        auto *p0 = static_cast<Program *>(contexts[0]);
        if (!p0) return HE_INVALID;

        uint64_t cnt_stack[kStackSlots];
        uint32_t dt_stack[kStackSlots];
        std::vector<uint64_t> cnt_heap;
        std::vector<uint32_t> dt_heap;
        uint64_t *counts = cnt_stack;
        uint32_t *dtypes = dt_stack;
        if (slot_count > kStackSlots) {
            cnt_heap.resize(slot_count);
            dt_heap.resize(slot_count);
            counts = cnt_heap.data();
            dtypes = dt_heap.data();
        }
        for (size_t s = 0; s < slot_count; ++s) {
            const uint64_t sid = slot_ids[s];
            if (sid >= p0->size || !p0->slots[sid].data) return HE_INVALID;
            counts[s] = p0->slots[sid].spec.count;
            dtypes[s] = p0->slots[sid].dtype;
        }
        if (comm == nullptr && world_size == 1) return HE_OK;

        Runtime *rt_stack[kStackWorld];
        void *buf_stack[kStackWorld * kStackSlots];
        std::vector<Runtime *> rt_heap;
        std::vector<void *> buf_heap;
        Runtime **runtimes = rt_stack;
        void **buffers = buf_stack;
        if (world_size > kStackWorld) {
            rt_heap.resize(world_size);
            runtimes = rt_heap.data();
        }
        if (world_size > kStackWorld || slot_count > kStackSlots) {
            buf_heap.resize(world_size * slot_count);
            buffers = buf_heap.data();
        }
        for (size_t r = 0; r < world_size; ++r) {
            auto *pr = static_cast<Program *>(contexts[r]);
            if (!pr) return HE_INVALID;
            runtimes[r] = &pr->runtime;
            pr->lazy_count = 0;
            for (size_t s = 0; s < slot_count; ++s) {
                const uint64_t sid = slot_ids[s];
                if (sid >= pr->size || !pr->slots[sid].data ||
                    pr->slots[sid].spec.count != counts[s] || pr->slots[sid].dtype != dtypes[s]) {
                    return HE_INVALID;
                }
                buffers[r * slot_count + s] = pr->slots[sid].raw();
            }
        }
        return Runtime::collective_allreduce(comm, runtimes, buffers,
                                             counts, dtypes,
                                             world_size, slot_count, reduce_op);
    }

    static int collective_broadcast(void *comm, void *const *contexts, size_t world_size,
                                    uint64_t slot_id, int32_t root) {
        if (!contexts || world_size == 0 || root < 0) return HE_INVALID;
        if (comm != nullptr && world_size != 1) return HE_INVALID;
        if (comm == nullptr && static_cast<size_t>(root) >= world_size) return HE_INVALID;
        auto *p0 = static_cast<Program *>(contexts[0]);
        if (!p0 || slot_id >= p0->size || !p0->slots[slot_id].data) return HE_INVALID;
        if (comm == nullptr && world_size == 1) return HE_OK;
        const uint64_t count = p0->slots[slot_id].spec.count;
        const uint32_t dtype = p0->slots[slot_id].dtype;
        Runtime *rt_stack[kStackWorld];
        void *buf_stack[kStackWorld];
        std::vector<Runtime *> rt_heap;
        std::vector<void *> buf_heap;
        Runtime **runtimes = rt_stack;
        void **buffers = buf_stack;
        if (world_size > kStackWorld) {
            rt_heap.resize(world_size);
            buf_heap.resize(world_size);
            runtimes = rt_heap.data();
            buffers = buf_heap.data();
        }
        for (size_t r = 0; r < world_size; ++r) {
            auto *pr = static_cast<Program *>(contexts[r]);
            if (!pr || slot_id >= pr->size || !pr->slots[slot_id].data ||
                pr->slots[slot_id].spec.count != count || pr->slots[slot_id].dtype != dtype) {
                return HE_INVALID;
            }
            runtimes[r] = &pr->runtime;
            buffers[r] = pr->slots[slot_id].raw();
            pr->lazy_count = 0;
        }
        return Runtime::collective_broadcast(comm, runtimes, buffers,
                                             world_size, count, dtype, root);
    }

    template <class CheckCountsFn>
    static int gather_two_slot_collectives(void *comm, void *const *contexts, size_t world_size,
                                           uint64_t send_slot, uint64_t recv_slot,
                                           CheckCountsFn &&check_counts,
                                           Runtime **runtimes, void **send_bufs, void **recv_bufs,
                                           uint64_t &send_count, uint64_t &recv_count,
                                           uint32_t &dtype) {
        if (!contexts || world_size == 0) return HE_INVALID;
        if (comm != nullptr && world_size != 1) return HE_INVALID;
        auto *p0 = static_cast<Program *>(contexts[0]);
        if (!p0 || send_slot >= p0->size || recv_slot >= p0->size ||
            !p0->slots[send_slot].data || !p0->slots[recv_slot].data) return HE_INVALID;
        send_count = p0->slots[send_slot].spec.count;
        recv_count = p0->slots[recv_slot].spec.count;
        dtype = p0->slots[send_slot].dtype;
        if (p0->slots[recv_slot].dtype != dtype || !check_counts(send_count, recv_count)) {
            return HE_INVALID;
        }
        for (size_t r = 0; r < world_size; ++r) {
            auto *pr = static_cast<Program *>(contexts[r]);
            if (!pr || send_slot >= pr->size || recv_slot >= pr->size ||
                !pr->slots[send_slot].data || !pr->slots[recv_slot].data ||
                pr->slots[send_slot].spec.count != send_count ||
                pr->slots[recv_slot].spec.count != recv_count ||
                pr->slots[send_slot].dtype != dtype || pr->slots[recv_slot].dtype != dtype) {
                return HE_INVALID;
            }
            runtimes[r] = &pr->runtime;
            send_bufs[r] = pr->slots[send_slot].raw();
            recv_bufs[r] = pr->slots[recv_slot].raw();
            pr->lazy_count = 0;
        }
        return HE_OK;
    }

    static int collective_allgather(void *comm, void *const *contexts, size_t world_size,
                                    uint64_t send_slot, uint64_t recv_slot) {
        Runtime *rt_stack[kStackWorld];
        void *sb_stack[kStackWorld];
        void *rb_stack[kStackWorld];
        std::vector<Runtime *> rt_heap;
        std::vector<void *> sb_heap, rb_heap;
        Runtime **runtimes = rt_stack;
        void **send_bufs = sb_stack;
        void **recv_bufs = rb_stack;
        if (world_size > kStackWorld) {
            rt_heap.resize(world_size);
            sb_heap.resize(world_size);
            rb_heap.resize(world_size);
            runtimes = rt_heap.data();
            send_bufs = sb_heap.data();
            recv_bufs = rb_heap.data();
        }
        uint64_t send_count = 0, recv_count = 0;
        uint32_t dtype = 0;
        HE_TRY(gather_two_slot_collectives(
            comm, contexts, world_size, send_slot, recv_slot,
            [&](uint64_t sc, uint64_t rc) {
                return comm == nullptr ? (rc == sc * world_size)
                                       : (rc > 0 && sc > 0 && (rc % sc) == 0);
            },
            runtimes, send_bufs, recv_bufs, send_count, recv_count, dtype));
        return Runtime::collective_allgather(comm, runtimes, send_bufs, recv_bufs,
                                             world_size, send_count, recv_count, dtype);
    }

    static int collective_reduce_scatter(void *comm, void *const *contexts, size_t world_size,
                                         uint64_t send_slot, uint64_t recv_slot,
                                         uint32_t reduce_op) {
        if (reduce_op > HE_REDUCE_OP_MIN) return HE_INVALID;
        Runtime *rt_stack[kStackWorld];
        void *sb_stack[kStackWorld];
        void *rb_stack[kStackWorld];
        std::vector<Runtime *> rt_heap;
        std::vector<void *> sb_heap, rb_heap;
        Runtime **runtimes = rt_stack;
        void **send_bufs = sb_stack;
        void **recv_bufs = rb_stack;
        if (world_size > kStackWorld) {
            rt_heap.resize(world_size);
            sb_heap.resize(world_size);
            rb_heap.resize(world_size);
            runtimes = rt_heap.data();
            send_bufs = sb_heap.data();
            recv_bufs = rb_heap.data();
        }
        uint64_t send_count = 0, recv_count = 0;
        uint32_t dtype = 0;
        HE_TRY(gather_two_slot_collectives(
            comm, contexts, world_size, send_slot, recv_slot,
            [&](uint64_t sc, uint64_t rc) {
                return comm == nullptr ? (sc == rc * world_size)
                                       : (sc > 0 && rc > 0 && (sc % rc) == 0);
            },
            runtimes, send_bufs, recv_bufs, send_count, recv_count, dtype));
        return Runtime::collective_reduce_scatter(comm, runtimes, send_bufs, recv_bufs,
                                                  world_size, send_count, recv_count,
                                                  dtype, reduce_op);
    }

    static int collective_alltoall(void *comm, void *const *contexts, size_t world_size,
                                   uint64_t send_slot, uint64_t recv_slot) {
        Runtime *rt_stack[kStackWorld];
        void *sb_stack[kStackWorld];
        void *rb_stack[kStackWorld];
        std::vector<Runtime *> rt_heap;
        std::vector<void *> sb_heap, rb_heap;
        Runtime **runtimes = rt_stack;
        void **send_bufs = sb_stack;
        void **recv_bufs = rb_stack;
        if (world_size > kStackWorld) {
            rt_heap.resize(world_size);
            sb_heap.resize(world_size);
            rb_heap.resize(world_size);
            runtimes = rt_heap.data();
            send_bufs = sb_heap.data();
            recv_bufs = rb_heap.data();
        }
        uint64_t send_count = 0, recv_count = 0;
        uint32_t dtype = 0;
        HE_TRY(gather_two_slot_collectives(
            comm, contexts, world_size, send_slot, recv_slot,
            [&](uint64_t sc, uint64_t rc) {
                return sc == rc && (comm != nullptr || (sc % world_size) == 0);
            },
            runtimes, send_bufs, recv_bufs, send_count, recv_count, dtype));
        return Runtime::collective_alltoall(comm, runtimes, send_bufs, recv_bufs,
                                            world_size, send_count, dtype);
    }

    static int collective_p2p_send(void *comm, void *ctx, uint64_t slot_id, int32_t peer_rank) {
        auto &p = *static_cast<Program *>(ctx);
        if (!comm || slot_id >= p.size || !p.slots[slot_id].data || peer_rank < 0) {
            return HE_INVALID;
        }
        HE_TRY(p.runtime.activate());
        return p.runtime.collective_p2p_send(comm, p.slots[slot_id].raw(),
                                             p.slots[slot_id].spec.count, p.slots[slot_id].dtype,
                                             peer_rank);
    }

    static int collective_p2p_recv(void *comm, void *ctx, uint64_t slot_id, int32_t peer_rank) {
        auto &p = *static_cast<Program *>(ctx);
        if (!comm || slot_id >= p.size || !p.slots[slot_id].data || peer_rank < 0) {
            return HE_INVALID;
        }
        HE_TRY(p.runtime.activate());
        p.lazy_count = 0;
        return p.runtime.collective_p2p_recv(comm, p.slots[slot_id].raw(),
                                             p.slots[slot_id].spec.count, p.slots[slot_id].dtype,
                                             peer_rank);
    }

    // --- ABI v4 optional trailing entrypoints (streams/events, persistent buffers, DLPack/IPC) ---

    static int stream_create(void *ctx, void **stream_out) {
        if constexpr (detail::has_stream_ops<Runtime>::value) {
            if (!ctx || !stream_out) return HE_INVALID;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.stream_create(stream_out);
        } else {
            (void)ctx; (void)stream_out;
            return HE_UNSUPPORTED;
        }
    }

    static int stream_destroy(void *ctx, void *stream) {
        if constexpr (detail::has_stream_ops<Runtime>::value) {
            if (!ctx) return HE_INVALID;
            if (!stream) return HE_OK;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.stream_destroy(stream);
        } else {
            (void)ctx; (void)stream;
            return HE_UNSUPPORTED;
        }
    }

    static int stream_sync(void *ctx, void *stream) {
        if constexpr (detail::has_stream_ops<Runtime>::value) {
            if (!ctx) return HE_INVALID;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.stream_sync(stream);
        } else {
            (void)ctx; (void)stream;
            return HE_UNSUPPORTED;
        }
    }

    static int event_create(void *ctx, void **event_out) {
        if constexpr (detail::has_stream_ops<Runtime>::value) {
            if (!ctx || !event_out) return HE_INVALID;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.event_create(event_out);
        } else {
            (void)ctx; (void)event_out;
            return HE_UNSUPPORTED;
        }
    }

    static int event_destroy(void *ctx, void *event) {
        if constexpr (detail::has_stream_ops<Runtime>::value) {
            if (!ctx) return HE_INVALID;
            if (!event) return HE_OK;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.event_destroy(event);
        } else {
            (void)ctx; (void)event;
            return HE_UNSUPPORTED;
        }
    }

    static int event_record(void *ctx, void *event, void *stream) {
        if constexpr (detail::has_stream_ops<Runtime>::value) {
            if (!ctx || !event) return HE_INVALID;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.event_record(event, stream);
        } else {
            (void)ctx; (void)event; (void)stream;
            return HE_UNSUPPORTED;
        }
    }

    static int event_wait(void *ctx, void *stream, void *event) {
        if constexpr (detail::has_stream_ops<Runtime>::value) {
            if (!ctx || !event) return HE_INVALID;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.event_wait(stream, event);
        } else {
            (void)ctx; (void)stream; (void)event;
            return HE_UNSUPPORTED;
        }
    }

    static int forward_async(void *ctx, uint64_t count, void *stream) {
        if constexpr (detail::has_async_exec<Runtime>::value) {
            auto &p = *static_cast<Program *>(ctx);
            if (!ctx || count > p.size || p.size != p.capacity) return HE_INVALID;
            HE_TRY(p.runtime.activate());
            HE_TRY(p.materialize_pool());
            p.lazy_count = 0;
            HE_TRY(p.runtime.execute_forward_async(p.slots.get(), count, p.phase, stream));
            p.lazy_count = count;
            return HE_OK;
        } else {
            (void)ctx; (void)count; (void)stream;
            return HE_UNSUPPORTED;
        }
    }

    static int train_async(void *ctx, uint64_t objective, void *stream, float *loss_out) {
        if constexpr (detail::has_async_exec<Runtime>::value) {
            auto &p = *static_cast<Program *>(ctx);
            if (!ctx || !p.changes || !loss_out || objective >= p.size ||
                p.slots[objective].spec.count != 1 || !is_float_dtype(p.slots[objective].dtype) ||
                p.size != p.capacity) {
                return HE_INVALID;
            }
            HE_TRY(p.runtime.activate());
            HE_TRY(p.materialize_pool(objective));
            p.lazy_count = 0;
            HE_TRY(p.runtime.execute_train_async(p.slots.get(), p.size, p.updates.get(),
                                                 p.changes, objective, stream, loss_out));
            if (!std::isfinite(*loss_out)) return HE_NONFINITE;
            for (size_t i = 0; i < p.changes; ++i) {
                const auto &u = p.updates[i];
                std::swap(p.slots[u.target].data, p.slots[u.source].data);
                std::swap(p.slot_is_bytes[u.target], p.slot_is_bytes[u.source]);
                std::swap(p.slot_aliased[u.target], p.slot_aliased[u.source]);
                p.swap_state_hash ^= mix_u64_pair(u.target, u.source);
            }
            p.phase ^= 1;
            return HE_OK;
        } else {
            (void)ctx; (void)objective; (void)stream; (void)loss_out;
            return HE_UNSUPPORTED;
        }
    }

    static int write_async(void *ctx, uint64_t i, const uint8_t *data, size_t byte_len,
                           void *stream) {
        if constexpr (detail::has_async_exec<Runtime>::value) {
            auto &p = *static_cast<Program *>(ctx);
            if (!ctx || i >= p.size || p.slots[i].spec.op != HE_LEAF ||
                byte_len != p.slots[i].byte_size || !p.slots[i].data || (byte_len > 0 && !data)) {
                return HE_INVALID;
            }
            HE_TRY(p.runtime.activate());
            p.lazy_count = 0;
            return p.runtime.write_bytes_async(p.slots[i].raw(), data, byte_len, stream);
        } else {
            (void)ctx; (void)i; (void)data; (void)byte_len; (void)stream;
            return HE_UNSUPPORTED;
        }
    }

    static int read_async(void *ctx, uint64_t i, uint8_t *data, size_t byte_len, void *stream) {
        if constexpr (detail::has_async_exec<Runtime>::value) {
            auto &p = *static_cast<Program *>(ctx);
            if (!ctx || i >= p.size || byte_len != p.slots[i].byte_size || !p.slots[i].data ||
                (byte_len > 0 && !data)) {
                return HE_INVALID;
            }
            HE_TRY(p.ensure_materialized_slot(i));
            return p.runtime.read_bytes_async(p.slots[i].raw(), data, byte_len, stream);
        } else {
            (void)ctx; (void)i; (void)data; (void)byte_len; (void)stream;
            return HE_UNSUPPORTED;
        }
    }

    static int collective_wait(void *comm, void *ctx, void *stream) {
        if constexpr (detail::has_collective_async<Runtime>::value) {
            if (!ctx) return HE_INVALID;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.collective_wait(comm, stream);
        } else {
            (void)comm; (void)ctx; (void)stream;
            return HE_UNSUPPORTED;
        }
    }

    static int collective_poll(void *comm, void *ctx, int32_t *done_out) {
        if constexpr (detail::has_collective_async<Runtime>::value) {
            if (!ctx || !done_out) return HE_INVALID;
            auto &p = *static_cast<Program *>(ctx);
            HE_TRY(p.runtime.activate());
            return p.runtime.collective_poll(comm, done_out);
        } else {
            (void)comm; (void)ctx; (void)done_out;
            return HE_UNSUPPORTED;
        }
    }

    static int buf_alloc(int32_t device, uint64_t count, uint32_t dtype, void **buf_out) {
        if constexpr (detail::has_device_bufs<Runtime>::value) {
            if (!buf_out || !count || !is_valid_dtype(dtype)) return HE_INVALID;
            uint64_t bytes = 0;
            if (!dtype_byte_size(dtype, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
            return Runtime::buf_alloc(device, count, dtype, buf_out);
        } else {
            (void)device; (void)count; (void)dtype; (void)buf_out;
            return HE_UNSUPPORTED;
        }
    }

    static void buf_free(void *buf) {
        if constexpr (detail::has_device_bufs<Runtime>::value) {
            if (buf) Runtime::buf_free(buf);
        } else {
            (void)buf;
        }
    }

    static int buf_write(void *buf, const uint8_t *data, size_t byte_len) {
        if constexpr (detail::has_device_bufs<Runtime>::value) {
            if (!buf || (byte_len > 0 && !data)) return HE_INVALID;
            return Runtime::buf_write(buf, data, byte_len);
        } else {
            (void)buf; (void)data; (void)byte_len;
            return HE_UNSUPPORTED;
        }
    }

    static int buf_read(void *buf, uint8_t *data, size_t byte_len) {
        if constexpr (detail::has_device_bufs<Runtime>::value) {
            if (!buf || (byte_len > 0 && !data)) return HE_INVALID;
            return Runtime::buf_read(buf, data, byte_len);
        } else {
            (void)buf; (void)data; (void)byte_len;
            return HE_UNSUPPORTED;
        }
    }

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_byte_off,
                            void *src_buf, uint64_t src_byte_off, size_t byte_len) {
        if constexpr (detail::has_device_bufs<Runtime>::value) {
            if (!dst_buf || !src_buf) return HE_INVALID;
            return Runtime::buf_copy_d2d(dst_buf, dst_byte_off, src_buf, src_byte_off, byte_len);
        } else {
            (void)dst_buf; (void)dst_byte_off; (void)src_buf; (void)src_byte_off; (void)byte_len;
            return HE_UNSUPPORTED;
        }
    }

    static int exec_eager_op(int32_t device, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t math_mode) {
        if constexpr (detail::has_device_bufs<Runtime>::value) {
            if (!spec || !out_buf || math_mode > HE_MATH_FP8_E5M2) return HE_INVALID;
            if (in_count > 0 && !in_bufs) return HE_INVALID;
            // Kernels read and write in any order, so only ops on single elements may write straight to an input. A second
            // handle to the memory of an input, such as an IPC import, may also have another dtype.
            const bool pointwise = !spec->rank && (is_unary_op(spec->op) || is_binary_op(spec->op) ||
                                                   spec->op == HE_SELECT);
            bool direct = true;
            for (size_t k = 0; k < in_count; ++k) {
                if (!in_bufs[k]) return HE_INVALID;
                direct &= in_bufs[k] == out_buf ? pointwise : !Runtime::bufs_overlap(in_bufs[k], out_buf);
            }
            if (direct) {
                return Runtime::exec_eager_op(device, spec, in_bufs, in_count, out_buf, math_mode);
            }
            int32_t out_device = 0;
            uint64_t count = 0, bytes = 0;
            uint32_t dtype = 0;
            void *fresh = nullptr;
            if (!Runtime::buf_meta(out_buf, out_device, count, dtype, bytes)) return HE_INVALID;
            HE_TRY(Runtime::buf_alloc(device, count, dtype, &fresh));
            int rc = Runtime::exec_eager_op(device, spec, in_bufs, in_count, fresh, math_mode);
            if (rc == HE_OK) rc = Runtime::buf_copy_d2d(out_buf, 0, fresh, 0, static_cast<size_t>(bytes));
            Runtime::buf_free(fresh);
            return rc;
        } else {
            (void)device; (void)spec; (void)in_bufs; (void)in_count; (void)out_buf; (void)math_mode;
            return HE_UNSUPPORTED;
        }
    }

    static int slot_copy_d2d(void *dst_ctx, uint64_t dst_slot, void *src_ctx, uint64_t src_slot) {
        if constexpr (detail::has_slot_d2d<Runtime>::value) {
            if (!dst_ctx || !src_ctx) return HE_INVALID;
            auto &dst = *static_cast<Program *>(dst_ctx);
            auto &src = *static_cast<Program *>(src_ctx);
            if (dst_slot >= dst.size || src_slot >= src.size) return HE_INVALID;
            if (dst.slots[dst_slot].spec.op != HE_LEAF) return HE_INVALID;
            if (!dst.slots[dst_slot].data || !src.slots[src_slot].data) return HE_INVALID;
            if (dst.slots[dst_slot].dtype != src.slots[src_slot].dtype ||
                dst.slots[dst_slot].byte_size != src.slots[src_slot].byte_size) {
                return HE_INVALID;
            }
            HE_TRY(src.ensure_materialized_slot(src_slot));
            dst.lazy_count = 0;
            return Runtime::copy_slot_d2d(&dst.runtime, dst.slots[dst_slot].raw(),
                                          &src.runtime, src.slots[src_slot].raw(),
                                          static_cast<size_t>(dst.slots[dst_slot].byte_size));
        } else {
            (void)dst_ctx; (void)dst_slot; (void)src_ctx; (void)src_slot;
            return HE_UNSUPPORTED;
        }
    }

    static int slot_alias_buf(void *ctx, uint64_t slot_id, void *buf) {
        if constexpr (detail::has_device_bufs<Runtime>::value) {
            if (!ctx || !buf) return HE_INVALID;
            auto &p = *static_cast<Program *>(ctx);
            if (slot_id >= p.size || p.slots[slot_id].spec.op != HE_LEAF) return HE_INVALID;
            int32_t bdev = -1;
            uint64_t bcount = 0, bbytes = 0;
            uint32_t bdtype = 0;
            if (!Runtime::buf_meta(buf, bdev, bcount, bdtype, bbytes)) return HE_INVALID;
            if (bcount != p.slots[slot_id].spec.count || bdtype != p.slots[slot_id].dtype ||
                bbytes != p.slots[slot_id].byte_size) {
                return HE_INVALID;
            }
            void *raw = Runtime::buf_raw_ptr(buf);
            if (!raw) return HE_INVALID;
            HE_TRY(p.runtime.activate());
            p.runtime.invalidate_caches();
            if (p.slot_dedicated[slot_id] && !p.slot_aliased[slot_id] && p.slots[slot_id].data) {
                p.free_slot_storage(p.slots[slot_id].data, p.slot_is_bytes[slot_id]);
            }
            p.slots[slot_id].data = static_cast<float *>(raw);
            p.slot_dedicated[slot_id] = 1;
            p.slot_aliased[slot_id] = 1;
            p.lazy_count = 0;
            return HE_OK;
        } else {
            (void)ctx; (void)slot_id; (void)buf;
            return HE_UNSUPPORTED;
        }
    }

    static int host_alloc_pinned(int32_t device, size_t byte_len, void **ptr_out) {
        if constexpr (detail::has_interop_ops<Runtime>::value) {
            if (!ptr_out || byte_len == 0) return HE_INVALID;
            return Runtime::host_alloc_pinned(device, byte_len, ptr_out);
        } else {
            (void)device; (void)byte_len; (void)ptr_out;
            return HE_UNSUPPORTED;
        }
    }

    static int host_free_pinned(void *ptr) {
        if constexpr (detail::has_interop_ops<Runtime>::value) {
            if (!ptr) return HE_OK;
            return Runtime::host_free_pinned(ptr);
        } else {
            (void)ptr;
            return HE_UNSUPPORTED;
        }
    }

    static int dlpack_export(void *buf, const int64_t *shape, int32_t ndim,
                             void **dl_managed_out) {
        if constexpr (detail::has_interop_ops<Runtime>::value) {
            if (!buf || !dl_managed_out || ndim < 0 || ndim > HEME_RANK || (ndim > 0 && !shape)) {
                return HE_INVALID;
            }
            return Runtime::dlpack_export(buf, shape, ndim, dl_managed_out);
        } else {
            (void)buf; (void)shape; (void)ndim; (void)dl_managed_out;
            return HE_UNSUPPORTED;
        }
    }

    static int dlpack_import(int32_t device, void *dl_managed, void **buf_out,
                             uint64_t *count_out, uint32_t *dtype_out) {
        if constexpr (detail::has_interop_ops<Runtime>::value) {
            if (!dl_managed || !buf_out || !count_out || !dtype_out) return HE_INVALID;
            return Runtime::dlpack_import(device, dl_managed, buf_out, count_out, dtype_out);
        } else {
            (void)device; (void)dl_managed; (void)buf_out; (void)count_out; (void)dtype_out;
            return HE_UNSUPPORTED;
        }
    }

    static int ipc_export_handle(void *buf, uint8_t *handle_out, size_t *len_inout) {
        if constexpr (detail::has_interop_ops<Runtime>::value) {
            if (!buf || !handle_out || !len_inout || *len_inout < HEME_IPC_HANDLE_SIZE) {
                return HE_INVALID;
            }
            return Runtime::ipc_export_handle(buf, handle_out, len_inout);
        } else {
            (void)buf; (void)handle_out; (void)len_inout;
            return HE_UNSUPPORTED;
        }
    }

    static int ipc_import_handle(int32_t device, const uint8_t *handle, size_t len,
                                 uint64_t count, uint32_t dtype, void **buf_out) {
        if constexpr (detail::has_interop_ops<Runtime>::value) {
            if (!handle || len == 0 || !count || !is_valid_dtype(dtype) || !buf_out) {
                return HE_INVALID;
            }
            uint64_t bytes = 0;
            if (!dtype_byte_size(dtype, count, bytes) || bytes > SIZE_MAX) return HE_INVALID;
            return Runtime::ipc_import_handle(device, handle, len, count, dtype, buf_out);
        } else {
            (void)device; (void)handle; (void)len; (void)count; (void)dtype; (void)buf_out;
            return HE_UNSUPPORTED;
        }
    }

public:
    ~Program() {
        if (size || pool_arena) {
            runtime.activate();
            runtime.sync();
            for (size_t i = 0; i < size; ++i) {
                if (slot_dedicated[i] && !slot_aliased[i] && slots[i].data) {
                    free_slot_storage(slots[i].data, slot_is_bytes[i]);
                }
            }
            if (pool_arena) {
                if (pool_is_bytes) runtime.release_bytes(pool_arena);
                else runtime.release(static_cast<float *>(pool_arena));
            }
        }
    }

    static const HemeApi *api() {
        static const HemeApi table = {
            HEME_ABI, sizeof(HemeSpec),
            open, close, append, update, forward, train, write, read,
            set_options, device_count, device_info,
            memory_stats, profile, train_subset, allreduce_mean,
            append_typed, write_bytes, read_bytes, register_custom_op,
            comm_unique_id, comm_init_rank, comm_destroy,
            collective_allreduce, collective_broadcast, collective_allgather,
            collective_reduce_scatter, collective_alltoall,
            collective_p2p_send, collective_p2p_recv,
            detail::has_stream_ops<Runtime>::value ? &stream_create : nullptr,
            detail::has_stream_ops<Runtime>::value ? &stream_destroy : nullptr,
            detail::has_stream_ops<Runtime>::value ? &stream_sync : nullptr,
            detail::has_stream_ops<Runtime>::value ? &event_create : nullptr,
            detail::has_stream_ops<Runtime>::value ? &event_destroy : nullptr,
            detail::has_stream_ops<Runtime>::value ? &event_record : nullptr,
            detail::has_stream_ops<Runtime>::value ? &event_wait : nullptr,
            detail::has_async_exec<Runtime>::value ? &forward_async : nullptr,
            detail::has_async_exec<Runtime>::value ? &train_async : nullptr,
            detail::has_async_exec<Runtime>::value ? &write_async : nullptr,
            detail::has_async_exec<Runtime>::value ? &read_async : nullptr,
            detail::has_collective_async<Runtime>::value ? &collective_wait : nullptr,
            detail::has_collective_async<Runtime>::value ? &collective_poll : nullptr,
            detail::has_device_bufs<Runtime>::value ? &buf_alloc : nullptr,
            detail::has_device_bufs<Runtime>::value ? &buf_free : nullptr,
            detail::has_device_bufs<Runtime>::value ? &buf_write : nullptr,
            detail::has_device_bufs<Runtime>::value ? &buf_read : nullptr,
            detail::has_device_bufs<Runtime>::value ? &buf_copy_d2d : nullptr,
            detail::has_device_bufs<Runtime>::value ? &exec_eager_op : nullptr,
            detail::has_slot_d2d<Runtime>::value ? &slot_copy_d2d : nullptr,
            detail::has_device_bufs<Runtime>::value ? &slot_alias_buf : nullptr,
            detail::has_interop_ops<Runtime>::value ? &host_alloc_pinned : nullptr,
            detail::has_interop_ops<Runtime>::value ? &host_free_pinned : nullptr,
            detail::has_interop_ops<Runtime>::value ? &dlpack_export : nullptr,
            detail::has_interop_ops<Runtime>::value ? &dlpack_import : nullptr,
            detail::has_interop_ops<Runtime>::value ? &ipc_export_handle : nullptr,
            detail::has_interop_ops<Runtime>::value ? &ipc_import_handle : nullptr
        };
        return &table;
    }
};

} // namespace heme
