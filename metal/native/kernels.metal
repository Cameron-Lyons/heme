// Metal Shading Language (MSL) compute kernels for Heme ABI v3.
// Compiled at runtime via MTLDevice::newLibraryWithSource with MTLMathModeSafe
// and MTLMathFloatingPointFunctionsPrecise so IEEE NaN/Inf semantics and
// double-single (DS) compensated reductions match CPU and CUDA tightly.
#include <metal_stdlib>
using namespace metal;

constant uint HEME_RANK_M = 16u;

// Opcodes mirroring HemeOp in cuda/native/api.h.
constant ulong OP_LEAF          = 0ul;
constant ulong OP_COPY          = 1ul;
constant ulong OP_GATHER        = 2ul;
constant ulong OP_UNFOLD        = 3ul;
constant ulong OP_FOLD          = 4ul;
constant ulong OP_SLICE         = 5ul;
constant ulong OP_CONCAT        = 6ul;
constant ulong OP_PAD           = 7ul;
constant ulong OP_SELECT        = 8ul;
constant ulong OP_RAND_UNIFORM  = 9ul;

constant ulong OP_NEG           = 10ul;
constant ulong OP_SQUARE        = 11ul;
constant ulong OP_SQRT          = 12ul;
constant ulong OP_EXP           = 13ul;
constant ulong OP_LOG           = 14ul;
constant ulong OP_TANH          = 15ul;
constant ulong OP_SIGMOID       = 16ul;
constant ulong OP_SOFTPLUS      = 17ul;
constant ulong OP_RELU          = 18ul;
constant ulong OP_POSITIVE      = 19ul;

constant ulong OP_ADD           = 20ul;
constant ulong OP_SUB           = 21ul;
constant ulong OP_MUL           = 22ul;
constant ulong OP_DIV           = 23ul;

constant ulong OP_SUM           = 30ul;
constant ulong OP_MEAN          = 31ul;
constant ulong OP_LOG_SOFTMAX   = 32ul;
constant ulong OP_MATMUL        = 33ul;

constant ulong OP_ABS           = 40ul;
constant ulong OP_SIGN          = 41ul;
constant ulong OP_SIN           = 42ul;
constant ulong OP_COS           = 43ul;
constant ulong OP_ERF           = 44ul;
constant ulong OP_RSQRT         = 45ul;
constant ulong OP_FLOOR         = 46ul;
constant ulong OP_CEIL          = 47ul;
constant ulong OP_ROUND         = 48ul;
constant ulong OP_SILU          = 49ul;
constant ulong OP_GELU          = 50ul;

constant ulong OP_POW           = 60ul;
constant ulong OP_MIN           = 61ul;
constant ulong OP_MAX           = 62ul;
constant ulong OP_EQ            = 63ul;
constant ulong OP_NE            = 64ul;
constant ulong OP_LT            = 65ul;
constant ulong OP_LE            = 66ul;
constant ulong OP_GT            = 67ul;
constant ulong OP_GE            = 68ul;

constant ulong OP_REDUCE_MAX    = 70ul;
constant ulong OP_REDUCE_MIN    = 71ul;
constant ulong OP_REDUCE_PROD   = 72ul;
constant ulong OP_ARGMAX        = 73ul;
constant ulong OP_ARGMIN        = 74ul;

constant ulong OP_GATHER_AXIS   = 80ul;
constant ulong OP_SCATTER_ADD   = 81ul;
constant ulong OP_INDEX_SELECT  = 82ul;
constant ulong OP_INDEX_ADD     = 83ul;
constant ulong OP_TOPK_INDICES  = 84ul;

constant ulong PAD_CONSTANT     = 0ul;
constant ulong PAD_REFLECT      = 1ul;
constant ulong PAD_REPLICATE    = 2ul;

constant uint TG_SIZE = 256u;

// Layout matches HemeSpec in cuda/native/api.h byte-for-byte.
struct MetalSpec {
    ulong op;
    ulong a;
    ulong b;
    ulong c;
    ulong count;
    ulong rows;
    ulong cols;
    ulong inner;
    ulong rank;
    ulong flags;
    ulong dims[HEME_RANK_M];
    ulong left[HEME_RANK_M];
    ulong right[HEME_RANK_M];
};

struct ReducePartParams {
    ulong rows;
    ulong cols;
    ulong parts;
    ulong is_mean;
};

struct CountParams {
    ulong count;
    ulong pad;
};

struct HostValidation {
    int failed;
    float loss;
};

struct LayerNormParams {
    ulong rows;
    ulong cols;
    uint write_mask;
    uint pad;
};

struct RmsNormParams {
    ulong rows;
    ulong cols;
    uint write_mask;
    uint pad;
};

struct SoftmaxFusedParams {
    ulong rows;
    ulong cols;
    ulong mask_rows;
    uint flags;
    uint pad;
};

struct AdamPowersParams {
    uint flags;
    uint pad;
};

struct AdamParams {
    ulong count;
    uint flags;
    uint pad;
};

struct SgdParams {
    ulong count;
    uint flags;
    uint pad;
};

// --- Double-Single (48-bit mantissa) compensated arithmetic ---

struct DS {
    float hi;
    float lo;
};

inline DS ds_add_f(DS a, float b) {
    float s = a.hi + b;
    if (!isfinite(s)) return {s, 0.0f};
    float v = s - a.hi;
    float e = (a.hi - (s - v)) + (b - v);
    float t = a.lo + e;
    float hi = s + t;
    float lo = t - (hi - s);
    return {hi, lo};
}

inline DS ds_add(DS a, DS b) {
    float s = a.hi + b.hi;
    if (!isfinite(s)) return {s, 0.0f};
    float v = s - a.hi;
    float e = (a.hi - (s - v)) + (b.hi - v);
    float t = (a.lo + b.lo) + e;
    float hi = s + t;
    float lo = t - (hi - s);
    return {hi, lo};
}

inline DS ds_mul_f(DS a, float b) {
    float p = a.hi * b;
    if (!isfinite(p)) return {p, 0.0f};
    float e = fma(a.hi, b, -p) + a.lo * b;
    float hi = p + e;
    float lo = e - (hi - p);
    return {hi, lo};
}

inline DS ds_mul(DS a, DS b) {
    float p = a.hi * b.hi;
    if (!isfinite(p)) return {p, 0.0f};
    float e = fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);
    float hi = p + e;
    float lo = e - (hi - p);
    return {hi, lo};
}

inline float ds_to_float(DS a) {
    return a.hi + a.lo;
}

inline float ds_div_ulong(DS s, ulong denom) {
    if (!isfinite(s.hi)) return s.hi;
    float d = float(denom);
    float q1 = s.hi / d;
    float rem = fma(-q1, d, s.hi) + s.lo;
    return q1 + rem / d;
}

// --- Accurate IEEE-safe scalar math ---

// Sub-1-ULP (<= 5.96e-8 max abs error) minimax approximation of erff(x) across all floats.
inline float erff_approx(float x) {
    if (isnan(x)) return x;
    float a = fabs(x);
    if (a == 0.0f) return x;
    if (a <= 1.0f) {
        float t = a * a;
        float p = -9.667044651e-06f;
        p = fma(p, t,  1.126595889e-04f);
        p = fma(p, t, -8.484080317e-04f);
        p = fma(p, t,  5.221031606e-03f);
        p = fma(p, t, -2.686543018e-02f);
        p = fma(p, t,  1.128378212e-01f);
        p = fma(p, t, -3.761263788e-01f);
        p = fma(p, t,  1.283791661e-01f);
        return fma(x, p, x);
    }
    if (a >= 4.0f) {
        return copysign(1.0f, x);
    }
    float u = 1.0f / fma(0.5f, a, 1.0f);
    float q =  1.276843622e-02f;
    q = fma(q, u,  6.918569654e-02f);
    q = fma(q, u, -3.857789636e-01f);
    q = fma(q, u,  4.809263647e-01f);
    q = fma(q, u, -5.446764454e-02f);
    q = fma(q, u,  3.292060792e-01f);
    q = fma(q, u,  2.640456557e-01f);
    q = fma(q, u,  2.843341827e-01f);
    q = fma(q, u, -1.208947579e-04f);
    float a2_hi = a * a;
    float a2_lo = fma(a, a, -a2_hi);
    float e = exp(-a2_hi) * (1.0f - a2_lo);
    float r = fma(-e, q, 1.0f);
    return copysign(r, x);
}

inline float heme_sigmoid(float x) {
    float z = exp(-fabs(x));
    return x >= 0.0f ? (1.0f / (1.0f + z)) : (z / (1.0f + z));
}

inline float heme_log1p(float x) {
    if (x == 0.0f) return 0.0f;
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    return log(u) * (x / (u - 1.0f));
}

// IEEE-compliant powf supporting negative bases with integer exponents (MSL pow is undefined for x < 0).
inline float heme_powf(float x, float y) {
    if (y == 0.0f || x == 1.0f) return 1.0f;
    if (isnan(x) || isnan(y)) return NAN;
    if (x == -1.0f && isinf(y)) return 1.0f;
    if (x == 0.0f) {
        bool neg_zero = signbit(x);
        bool odd_int = (y == floor(y)) && (fabs(y) < 16777216.0f) && ((int(y) & 1) != 0);
        if (y < 0.0f) return (neg_zero && odd_int) ? -INFINITY : INFINITY;
        return (neg_zero && odd_int) ? -0.0f : 0.0f;
    }
    if (isinf(y)) {
        float ax = fabs(x);
        if (ax > 1.0f) return y > 0.0f ? INFINITY : 0.0f;
        return y > 0.0f ? 0.0f : INFINITY;
    }
    if (isinf(x)) {
        if (x > 0.0f) return y > 0.0f ? INFINITY : 0.0f;
        bool odd_int = (y == floor(y)) && (fabs(y) < 16777216.0f) && ((int(y) & 1) != 0);
        float mag = y > 0.0f ? INFINITY : 0.0f;
        return odd_int ? -mag : mag;
    }
    if (x > 0.0f) {
        return pow(x, y);
    }
    if (y != floor(y)) return NAN;
    float mag = pow(-x, y);
    bool odd_int = (fabs(y) < 16777216.0f) && ((int(y) & 1) != 0);
    return odd_int ? -mag : mag;
}

inline float heme_min_nan(float x, float y) {
    if (isnan(x)) return x;
    if (isnan(y)) return y;
    return x < y ? x : y;
}

inline float heme_max_nan(float x, float y) {
    if (isnan(x)) return x;
    if (isnan(y)) return y;
    return x > y ? x : y;
}

inline float apply_unary(ulong op, float x) {
    switch (op) {
        case OP_COPY:
        case OP_GATHER:   return x;
        case OP_NEG:      return -x;
        case OP_SQUARE:   return x * x;
        case OP_SQRT:     return sqrt(x);
        case OP_EXP:      return exp(x);
        case OP_LOG:      return log(x);
        case OP_TANH:     return tanh(x);
        case OP_SIGMOID:  return heme_sigmoid(x);
        case OP_SOFTPLUS: return fmax(x, 0.0f) + heme_log1p(exp(-fabs(x)));
        case OP_RELU:     return x < 0.0f ? 0.0f : x;
        case OP_POSITIVE: return x > 0.0f ? 1.0f : 0.0f;
        case OP_ABS:      return fabs(x);
        case OP_SIGN:     return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : (x == 0.0f ? 0.0f : x));
        case OP_SIN:      return sin(x);
        case OP_COS:      return cos(x);
        case OP_ERF:      return erff_approx(x);
        case OP_RSQRT:    return 1.0f / sqrt(x);
        case OP_FLOOR:    return floor(x);
        case OP_CEIL:     return ceil(x);
        case OP_ROUND:    return round(x);
        case OP_SILU:     return x * heme_sigmoid(x);
        case OP_GELU:     return 0.5f * x * (1.0f + erff_approx(x * 0.70710678118654752440f));
        default:          return NAN;
    }
}

inline float apply_binary(ulong op, float x, float y) {
    switch (op) {
        case OP_ADD: return x + y;
        case OP_SUB: return x - y;
        case OP_MUL: return x * y;
        case OP_DIV: return x / y;
        case OP_POW: return heme_powf(x, y);
        case OP_MIN: return heme_min_nan(x, y);
        case OP_MAX: return heme_max_nan(x, y);
        case OP_EQ:  return x == y ? 1.0f : 0.0f;
        case OP_NE:  return x != y ? 1.0f : 0.0f;
        case OP_LT:  return x < y  ? 1.0f : 0.0f;
        case OP_LE:  return x <= y ? 1.0f : 0.0f;
        case OP_GT:  return x > y  ? 1.0f : 0.0f;
        case OP_GE:  return x >= y ? 1.0f : 0.0f;
        default:     return NAN;
    }
}

// --- Indexing, Strided Arithmetic, and Ordering Helpers ---

inline bool decode_index(float v, ulong limit, thread ulong &out_idx) {
    if (!(v >= 0.0f) || v > 16777216.0f) return false;
    ulong idx = ulong(v);
    if (float(idx) != v || idx >= limit) return false;
    out_idx = idx;
    return true;
}

inline ulong strided_offset(constant MetalSpec &s, ulong i, constant ulong *stride) {
    if (s.rank == 0ul) return i;
    ulong pos = 0ul;
    for (ulong d = s.rank; d > 1ul; --d) {
        ulong width = s.dims[d - 1ul];
        pos += (i % width) * stride[d - 1ul];
        i /= width;
    }
    return pos + i * stride[0];
}

inline void strided_offsets(constant MetalSpec &s, ulong i, thread ulong &la, thread ulong &lb) {
    if (s.rank == 0ul) {
        la = i;
        lb = i;
        return;
    }
    ulong pa = 0ul;
    ulong pb = 0ul;
    for (ulong d = s.rank; d > 1ul; --d) {
        ulong width = s.dims[d - 1ul];
        ulong q = i / width;
        ulong r = i - q * width;
        pa += r * s.left[d - 1ul];
        pb += r * s.right[d - 1ul];
        i = q;
    }
    la = pa + i * s.left[0];
    lb = pb + i * s.right[0];
}

inline ulong row_start(ulong row, ulong cols, ulong inner) {
    return (row / inner) * cols * inner + (row % inner);
}

// Matches heme::topk_better in cuda/native/math.hpp bit-for-bit.
inline bool topk_better(float va, ulong ia, float vb, ulong ib, bool largest) {
    bool a_nan = isnan(va);
    bool b_nan = isnan(vb);
    if (a_nan && b_nan) return ia < ib;
    if (a_nan) return false;
    if (b_nan) return true;
    if (va == vb) return ia < ib;
    return largest ? (va > vb) : (va < vb);
}

// Associative strict total order matching CPU sequential argmax/argmin (preserving NaN at idx 0).
inline int arg_rank(float v, ulong idx) {
    if (isnan(v)) return idx == 0ul ? 2 : 0;
    return 1;
}

inline bool arg_better(float va, ulong ia, float vb, ulong ib, bool is_max) {
    int ra = arg_rank(va, ia);
    int rb = arg_rank(vb, ib);
    if (ra != rb) return ra > rb;
    if (ra == 1 && va != vb) return is_max ? (va > vb) : (va < vb);
    return ia < ib;
}

// CAS atomic float add (works across all Metal versions).
inline void atomic_add_f32(device atomic_uint *addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    for (;;) {
        float next_f = as_type<float>(expected) + val;
        uint desired = as_type<uint>(next_f);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired,
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

// --- Elementwise, Strided, and Structural Kernels ---

kernel void unary_kernel(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    out[i] = apply_unary(spec.op, a[i]);
}

kernel void binary_flat_kernel(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    out[i] = apply_binary(spec.op, a[i], b[i]);
}

kernel void binary_strided_kernel(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong la = 0ul, lb = 0ul;
    strided_offsets(spec, i, la, lb);
    out[i] = apply_binary(spec.op, a[la], b[lb]);
}

kernel void gather_strided_kernel(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong la = strided_offset(spec, i, spec.left);
    out[i] = a[la];
}

kernel void copy_kernel(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    out[i] = a[i];
}

// NHWC sliding-window unfold/fold matching heme::window_params in cuda/native/math.hpp.
kernel void window_kernel(
    device const float *src [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong h = spec.dims[1];
    ulong w = spec.dims[2];
    ulong channels = spec.dims[3];
    ulong kh = spec.left[0];
    ulong kw = spec.left[1];
    ulong stride_h = spec.left[2];
    ulong pad_h = spec.left[3];
    ulong stride_w = stride_h;
    ulong pad_w = pad_h;
    ulong dil_h = 1ul;
    ulong dil_w = 1ul;
    if (spec.left[6] != 0ul || spec.left[7] != 0ul ||
        spec.left[4] != 0ul || spec.left[5] != 0ul) {
        stride_w = spec.left[4] != 0ul ? spec.left[4] : stride_h;
        pad_w = spec.left[5];
        dil_h = spec.left[6] != 0ul ? spec.left[6] : 1ul;
        dil_w = spec.left[7] != 0ul ? spec.left[7] : 1ul;
    }

    ulong idx_orig = i;
    ulong c = i % channels;
    i /= channels;
    if (spec.op == OP_UNFOLD) {
        ulong dx = i % kw;
        i /= kw;
        ulong dy = i % kh;
        i /= kh;
        ulong col = i % spec.cols;
        i /= spec.cols;
        ulong row = i % spec.rows;
        ulong batch = i / spec.rows;
        ulong x = col * stride_w + dx * dil_w;
        ulong y = row * stride_h + dy * dil_h;
        if (x < pad_w || y < pad_h || (x - pad_w) >= w || (y - pad_h) >= h) {
            out[idx_orig] = 0.0f;
            return;
        }
        ulong r = batch * h + (y - pad_h);
        out[idx_orig] = src[(r * w + (x - pad_w)) * channels + c];
    } else {
        ulong x = (i % w) + pad_w;
        i /= w;
        ulong y = (i % h) + pad_h;
        ulong batch = i / h;
        float sum = 0.0f;
        for (ulong dy = kh; dy-- > 0ul;) {
            ulong oy = dy * dil_h;
            if (oy > y || (y - oy) % stride_h != 0ul) continue;
            ulong r = (y - oy) / stride_h;
            if (r >= spec.rows) continue;
            for (ulong dx = kw; dx-- > 0ul;) {
                ulong ox = dx * dil_w;
                if (ox > x || (x - ox) % stride_w != 0ul) continue;
                ulong col = (x - ox) / stride_w;
                if (col >= spec.cols) continue;
                ulong patch = (batch * spec.rows + r) * spec.cols + col;
                sum += src[((patch * kh + dy) * kw + dx) * channels + c];
            }
        }
        out[idx_orig] = sum;
    }
}

// Strided slice along one axis: [rows, left[0], inner] -> [rows, cols, inner].
kernel void slice_kernel(
    device const float *src [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong inner = spec.inner;
    ulong src_axis = spec.left[0];
    ulong start = spec.left[1];
    ulong stride = spec.left[2];
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % spec.cols;
    ulong o = t / spec.cols;
    out[i] = src[(o * src_axis + start + j * stride) * inner + k];
}

// Binary concatenation along one axis: [rows, left[0], inner] + [rows, left[1], inner].
kernel void concat_kernel(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong inner = spec.inner;
    ulong a_axis = spec.left[0];
    ulong b_axis = spec.left[1];
    ulong out_axis = spec.cols;
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % out_axis;
    ulong o = t / out_axis;
    if (j < a_axis) {
        out[i] = a[(o * a_axis + j) * inner + k];
    } else {
        out[i] = b[(o * b_axis + (j - a_axis)) * inner + k];
    }
}

// Single-axis padding supporting Constant, Reflect, and Replicate modes.
kernel void pad_kernel(
    device const float *src [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong src_axis = spec.cols;
    ulong before = spec.left[0];
    ulong after = spec.left[1];
    ulong mode = spec.left[2];
    ulong inner = spec.inner;
    ulong out_axis = src_axis + before + after;
    float fill = as_type<float>(uint(spec.flags));
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % out_axis;
    ulong o = t / out_axis;
    if (j >= before && j < before + src_axis) {
        out[i] = src[(o * src_axis + (j - before)) * inner + k];
    } else if (mode == PAD_CONSTANT) {
        out[i] = fill;
    } else if (mode == PAD_REFLECT) {
        ulong sj = (j < before) ? (before - j) : (src_axis - 2ul - (j - before - src_axis));
        out[i] = src[(o * src_axis + sj) * inner + k];
    } else {
        ulong sj = (j < before) ? 0ul : (src_axis - 1ul);
        out[i] = src[(o * src_axis + sj) * inner + k];
    }
}

// Ternary selection: out[i] = cond[i] != 0 ? t_val[i] : f_val[i].
kernel void select_kernel(
    device const float *cond [[buffer(0)]],
    device const float *t_val [[buffer(1)]],
    device const float *f_val [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MetalSpec &spec [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    out[i] = (cond[i] != 0.0f) ? t_val[i] : f_val[i];
}

// Bit-exact SplitMix64 counter-based uniform [0, 1) RNG matching CPU and CUDA.
kernel void rand_uniform_kernel(
    device const float *seed_ptr [[buffer(0)]],
    device const float *counter_ptr [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong s = ulong(as_type<uint>(seed_ptr[0]));
    ulong c = ulong(as_type<uint>(counter_ptr[0]));
    ulong base = 0x9e3779b97f4a7c15ul
               + s * 0xbf58476d1ce4e5b9ul
               + c * 0x94d049bb133111ebul;
    ulong z = i + base;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    z ^= z >> 31;
    out[i] = float(uint(z >> 40)) * 5.9604644775390625e-8f;
}

// --- Reductions (Compensated DS Sum/Mean/Prod, LogSoftmax, Max/Min, ArgMax/ArgMin) ---

kernel void reduce_sum_mean_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup DS sdata[TG_SIZE];
    ulong row = ulong(tgid);
    if (row >= spec.count) return;
    ulong cols = spec.cols;
    ulong inner = spec.inner;
    DS acc = {0.0f, 0.0f};
    if (inner == 1ul) {
        device const float *src = x + row * cols;
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            acc = ds_add_f(acc, src[j]);
        }
    } else {
        ulong start = row_start(row, cols, inner);
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            acc = ds_add_f(acc, x[start + j * inner]);
        }
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = TG_SIZE >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] = ds_add(sdata[tid], sdata[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        DS sum = sdata[0];
        out[row] = (spec.op == OP_MEAN) ? ds_div_ulong(sum, cols) : ds_to_float(sum);
    }
}

// Two-stage parallel DS reduction for wide contiguous rows (inner == 1, cols >= 8192).
kernel void reduce_part_kernel(
    device const float *x [[buffer(0)]],
    device DS *partial [[buffer(1)]],
    constant ReducePartParams &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    threadgroup DS sdata[TG_SIZE];
    uint tid = tid2.x;
    ulong part = ulong(tgid.x);
    ulong row = ulong(tgid.y);
    if (row >= p.rows || part >= p.parts) return;
    device const float *src = x + row * p.cols;
    ulong stride = p.parts * ulong(TG_SIZE);
    DS acc = {0.0f, 0.0f};
    for (ulong j = part * ulong(TG_SIZE) + ulong(tid); j < p.cols; j += stride) {
        acc = ds_add_f(acc, src[j]);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            sdata[tid] = ds_add(sdata[tid], sdata[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial[row * p.parts + part] = sdata[0];
    }
}

kernel void reduce_finish_kernel(
    device const DS *partial [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant ReducePartParams &p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup DS sdata[TG_SIZE];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    device const DS *src = partial + row * p.parts;
    DS acc = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < p.parts; j += ulong(TG_SIZE)) {
        acc = ds_add(acc, src[j]);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            sdata[tid] = ds_add(sdata[tid], sdata[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        DS sum = sdata[0];
        out[row] = (p.is_mean != 0ul) ? ds_div_ulong(sum, p.cols) : ds_to_float(sum);
    }
}

// Fast 1-thread-per-row reduction when rows is large and cols is small.
kernel void reduce_small_rows_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong row = ulong(gid);
    if (row >= spec.count) return;
    ulong cols = spec.cols;
    ulong inner = spec.inner;
    ulong start = (inner == 1ul) ? (row * cols) : row_start(row, cols, inner);
    if (spec.op == OP_SUM || spec.op == OP_MEAN) {
        DS acc = {0.0f, 0.0f};
        for (ulong j = 0ul; j < cols; ++j) acc = ds_add_f(acc, x[start + j * inner]);
        out[row] = (spec.op == OP_MEAN) ? ds_div_ulong(acc, cols) : ds_to_float(acc);
    } else if (spec.op == OP_REDUCE_PROD) {
        DS acc = {1.0f, 0.0f};
        for (ulong j = 0ul; j < cols; ++j) acc = ds_mul_f(acc, x[start + j * inner]);
        out[row] = ds_to_float(acc);
    } else if (spec.op == OP_REDUCE_MAX) {
        float best = x[start];
        for (ulong j = 1ul; j < cols; ++j) best = heme_max_nan(best, x[start + j * inner]);
        out[row] = best;
    } else if (spec.op == OP_REDUCE_MIN) {
        float best = x[start];
        for (ulong j = 1ul; j < cols; ++j) best = heme_min_nan(best, x[start + j * inner]);
        out[row] = best;
    } else if (spec.op == OP_ARGMAX || spec.op == OP_ARGMIN) {
        bool is_max = (spec.op == OP_ARGMAX);
        float best_v = x[start];
        ulong best_i = 0ul;
        for (ulong j = 1ul; j < cols; ++j) {
            float v = x[start + j * inner];
            if (arg_better(v, j, best_v, best_i, is_max)) {
                best_v = v;
                best_i = j;
            }
        }
        out[row] = float(best_i);
    }
}

kernel void log_softmax_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float mdata[TG_SIZE];
    threadgroup uchar vdata[TG_SIZE];
    threadgroup DS sdata[TG_SIZE];
    ulong cols = spec.cols;
    ulong inner = spec.inner;
    ulong rows = spec.count / cols;
    ulong row = ulong(tgid);
    if (row >= rows) return;
    ulong start = (inner == 1ul) ? (row * cols) : row_start(row, cols, inner);

    float local_max = -INFINITY;
    bool has_val = false;
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        float v = x[start + j * inner];
        local_max = has_val ? heme_max_nan(local_max, v) : v;
        has_val = true;
    }
    mdata[tid] = local_max;
    vdata[tid] = has_val ? 1 : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s && vdata[tid + s] != 0) {
            if (vdata[tid] == 0) {
                mdata[tid] = mdata[tid + s];
                vdata[tid] = 1;
            } else {
                mdata[tid] = heme_max_nan(mdata[tid], mdata[tid + s]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float peak = mdata[0];

    DS local_sum = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        float v = x[start + j * inner];
        local_sum = ds_add_f(local_sum, exp(v - peak));
    }
    sdata[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            sdata[tid] = ds_add(sdata[tid], sdata[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float shift = log(ds_to_float(sdata[0]));
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = start + j * inner;
        out[idx] = (x[idx] - peak) - shift;
    }
}

kernel void reduce_ext_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float fdata[TG_SIZE];
    threadgroup DS ddata[TG_SIZE];
    threadgroup ulong idata[TG_SIZE];
    threadgroup uchar vdata[TG_SIZE];

    ulong row = ulong(tgid);
    if (row >= spec.count) return;
    ulong cols = spec.cols;
    ulong inner = spec.inner;
    ulong start = (inner == 1ul) ? (row * cols) : row_start(row, cols, inner);

    if (spec.op == OP_REDUCE_PROD) {
        DS acc = {1.0f, 0.0f};
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            acc = ds_mul_f(acc, x[start + j * inner]);
        }
        ddata[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
            if (tid < s) ddata[tid] = ds_mul(ddata[tid], ddata[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[row] = ds_to_float(ddata[0]);
    } else if (spec.op == OP_REDUCE_MAX || spec.op == OP_REDUCE_MIN) {
        bool is_max = (spec.op == OP_REDUCE_MAX);
        float best = 0.0f;
        bool has_val = false;
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            float v = x[start + j * inner];
            if (!has_val) {
                best = v;
                has_val = true;
            } else {
                best = is_max ? heme_max_nan(best, v) : heme_min_nan(best, v);
            }
        }
        fdata[tid] = best;
        vdata[tid] = has_val ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
            if (tid < s && vdata[tid + s] != 0) {
                if (vdata[tid] == 0) {
                    fdata[tid] = fdata[tid + s];
                    vdata[tid] = 1;
                } else {
                    fdata[tid] = is_max ? heme_max_nan(fdata[tid], fdata[tid + s])
                                        : heme_min_nan(fdata[tid], fdata[tid + s]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[row] = fdata[0];
    } else if (spec.op == OP_ARGMAX || spec.op == OP_ARGMIN) {
        bool is_max = (spec.op == OP_ARGMAX);
        float best_v = 0.0f;
        ulong best_i = 0ul;
        bool has_val = false;
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            float v = x[start + j * inner];
            if (!has_val || arg_better(v, j, best_v, best_i, is_max)) {
                best_v = v;
                best_i = j;
                has_val = true;
            }
        }
        fdata[tid] = best_v;
        idata[tid] = best_i;
        vdata[tid] = has_val ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
            if (tid < s && vdata[tid + s] != 0) {
                if (vdata[tid] == 0 ||
                    arg_better(fdata[tid + s], idata[tid + s], fdata[tid], idata[tid], is_max)) {
                    fdata[tid] = fdata[tid + s];
                    idata[tid] = idata[tid + s];
                    vdata[tid] = 1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[row] = float(idata[0]);
    }
}

// --- Indexing & Top-K Kernels ---

kernel void gather_axis_kernel(
    device const float *src [[buffer(0)]],
    device const float *index [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong inner = spec.inner;
    ulong src_axis = spec.left[0];
    ulong idx_axis = spec.cols;
    ulong k = i % inner;
    ulong o = (i / inner) / idx_axis;
    ulong idx = 0ul;
    if (decode_index(index[i], src_axis, idx)) {
        out[i] = src[(o * src_axis + idx) * inner + k];
    } else {
        out[i] = 0.0f;
    }
}

kernel void scatter_add_kernel(
    device const float *index [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device atomic_uint *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    constant CountParams &work [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= work.count) return;
    ulong inner = spec.inner;
    ulong dst_axis = spec.left[0];
    ulong idx_axis = spec.cols;
    ulong k = i % inner;
    ulong o = (i / inner) / idx_axis;
    ulong idx = 0ul;
    if (decode_index(index[i], dst_axis, idx)) {
        atomic_add_f32(&out[(o * dst_axis + idx) * inner + k], src[i]);
    }
}

kernel void index_select_kernel(
    device const float *src [[buffer(0)]],
    device const float *indices [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= spec.count) return;
    ulong inner = spec.inner;
    ulong src_axis = spec.left[0];
    ulong idx_n = spec.cols;
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % idx_n;
    ulong o = t / idx_n;
    ulong idx = 0ul;
    if (decode_index(indices[j], src_axis, idx)) {
        out[i] = src[(o * src_axis + idx) * inner + k];
    } else {
        out[i] = 0.0f;
    }
}

kernel void index_add_kernel(
    device const float *indices [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device atomic_uint *out [[buffer(2)]],
    constant MetalSpec &spec [[buffer(3)]],
    constant CountParams &work [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= work.count) return;
    ulong inner = spec.inner;
    ulong dst_axis = spec.left[0];
    ulong idx_n = spec.cols;
    ulong k = i % inner;
    ulong t = i / inner;
    ulong j = t % idx_n;
    ulong o = t / idx_n;
    ulong idx = 0ul;
    if (decode_index(indices[j], dst_axis, idx)) {
        atomic_add_f32(&out[(o * dst_axis + idx) * inner + k], src[i]);
    }
}

// Exact Top-K indices via strict-total-order k-round parallel reduction:
// matches CPU/CUDA `topk_better` bit-for-bit on tie-breaking and NaN ordering.
kernel void topk_indices_kernel(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant MetalSpec &spec [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float fdata[TG_SIZE];
    threadgroup ulong idata[TG_SIZE];
    threadgroup uchar vdata[TG_SIZE];
    threadgroup float prev_v_shared;
    threadgroup ulong prev_i_shared;

    ulong outer = spec.rows;
    ulong cols = spec.cols;
    ulong k_val = spec.left[0];
    ulong inner = spec.inner;
    ulong slices = outer * inner;
    ulong slice_id = ulong(tgid);
    if (slice_id >= slices) return;

    bool largest = (spec.flags != 0ul);
    ulong o = slice_id / inner;
    ulong m = slice_id % inner;
    ulong src_start = o * cols * inner + m;
    ulong dst_start = o * k_val * inner + m;

    for (ulong r = 0ul; r < k_val; ++r) {
        float best_v = 0.0f;
        ulong best_i = 0ul;
        bool has_val = false;
        float pv = (r > 0ul) ? prev_v_shared : 0.0f;
        ulong pi = (r > 0ul) ? prev_i_shared : 0ul;
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            float v = x[src_start + j * inner];
            if (r > 0ul && !topk_better(pv, pi, v, j, largest)) {
                continue;
            }
            if (!has_val || topk_better(v, j, best_v, best_i, largest)) {
                best_v = v;
                best_i = j;
                has_val = true;
            }
        }
        fdata[tid] = best_v;
        idata[tid] = best_i;
        vdata[tid] = has_val ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
            if (tid < s && vdata[tid + s] != 0) {
                if (vdata[tid] == 0 ||
                    topk_better(fdata[tid + s], idata[tid + s], fdata[tid], idata[tid], largest)) {
                    fdata[tid] = fdata[tid + s];
                    idata[tid] = idata[tid + s];
                    vdata[tid] = 1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            prev_v_shared = fdata[0];
            prev_i_shared = idata[0];
            out[dst_start + r * inner] = float(idata[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// --- Mixed-precision GEMM operand conversion kernels ---

kernel void cast_f32_to_f16_kernel(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    dst[i] = half(src[i]);
}

// Exact IEEE-754 FP32 -> FP16 -> FP32 rounding for odd k/n shapes where packed FP16 rowBytes
// or batch offsets would violate MPSMatrixDescriptor 4-byte alignment requirements.
kernel void round_f32_to_f16_in_f32_kernel(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    dst[i] = float(half(src[i]));
}

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 (packed ushort for native macOS 14+ MPSDataTypeBFloat16).
// Matches heme::f32_to_bf16_rne(x) bit-for-bit.
kernel void cast_f32_to_bf16_kernel(
    device const float *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    uint bits = as_type<uint>(src[i]);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        dst[i] = ushort((bits >> 16) | 0x0040u);
        return;
    }
    uint rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    dst[i] = ushort((bits + rounding_bias) >> 16);
}

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 (stored as FP32 fallback for macOS < 14 MPS GEMM).
// Matches heme::bf16_to_f32(heme::f32_to_bf16_rne(x)) bit-for-bit.
kernel void round_f32_to_bf16_in_f32_kernel(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    uint bits = as_type<uint>(src[i]);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        uint h = (bits >> 16) | 0x0040u;
        dst[i] = as_type<float>(h << 16);
        return;
    }
    uint rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    uint h = (bits + rounding_bias) >> 16;
    dst[i] = as_type<float>(h << 16);
}

// --- Fused LayerNorm, RMSNorm, Softmax, and Optimizer Kernels ---

// Fused LayerNorm forward: mean -> sub -> sq -> mean -> add(eps) -> sqrt -> div -> mul(gamma) -> add(beta).
// write_mask bits: 0=mean, 1=centered, 2=sq, 3=var, 4=stab, 5=dev, 6=norm, 7=scaled.
kernel void layernorm_fwd_kernel(
    device const float *x [[buffer(0)]],
    device const float *eps_ptr [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device const float *beta [[buffer(3)]],
    device float *out [[buffer(4)]],
    device float *mean_out [[buffer(5)]],
    device float *centered_out [[buffer(6)]],
    device float *sq_out [[buffer(7)]],
    device float *var_out [[buffer(8)]],
    device float *stab_out [[buffer(9)]],
    device float *dev_out [[buffer(10)]],
    device float *norm_out [[buffer(11)]],
    device float *scaled_out [[buffer(12)]],
    constant LayerNormParams &p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup DS sdata[TG_SIZE];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong cols = p.cols;
    ulong base = row * cols;

    DS sum_acc = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        sum_acc = ds_add_f(sum_acc, x[base + j]);
    }
    sdata[tid] = sum_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] = ds_add(sdata[tid], sdata[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = ds_div_ulong(sdata[0], cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    DS var_acc = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float c = x[idx] - mean;
        if ((p.write_mask & 2u) != 0u) centered_out[idx] = c;
        float sq = c * c;
        if ((p.write_mask & 4u) != 0u) sq_out[idx] = sq;
        var_acc = ds_add_f(var_acc, sq);
    }
    sdata[tid] = var_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] = ds_add(sdata[tid], sdata[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float var = ds_div_ulong(sdata[0], cols);
    float stab = var + eps_ptr[0];
    float dev = sqrt(stab);

    if (tid == 0u) {
        if ((p.write_mask & 1u) != 0u) mean_out[row] = mean;
        if ((p.write_mask & 8u) != 0u) var_out[row] = var;
        if ((p.write_mask & 16u) != 0u) stab_out[row] = stab;
        if ((p.write_mask & 32u) != 0u) dev_out[row] = dev;
    }

    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float c = x[idx] - mean;
        float n = c / dev;
        if ((p.write_mask & 64u) != 0u) norm_out[idx] = n;
        float sc = n * gamma[j];
        if ((p.write_mask & 128u) != 0u) scaled_out[idx] = sc;
        out[idx] = sc + beta[j];
    }
}

// Fused RMSNorm forward: sq -> mean -> add(eps) -> rsqrt -> mul(x, inv_rms) -> mul(scale).
// write_mask bits: 0=sq, 1=mean_sq, 2=stab, 3=inv_rms, 4=norm.
kernel void rmsnorm_fwd_kernel(
    device const float *x [[buffer(0)]],
    device const float *eps_ptr [[buffer(1)]],
    device const float *scale [[buffer(2)]],
    device float *out [[buffer(3)]],
    device float *sq_out [[buffer(4)]],
    device float *mean_sq_out [[buffer(5)]],
    device float *stab_out [[buffer(6)]],
    device float *inv_rms_out [[buffer(7)]],
    device float *norm_out [[buffer(8)]],
    constant RmsNormParams &p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup DS sdata[TG_SIZE];
    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong cols = p.cols;
    ulong base = row * cols;

    DS sq_acc = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = x[idx];
        float sq = v * v;
        if ((p.write_mask & 1u) != 0u) sq_out[idx] = sq;
        sq_acc = ds_add_f(sq_acc, sq);
    }
    sdata[tid] = sq_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] = ds_add(sdata[tid], sdata[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean_sq = ds_div_ulong(sdata[0], cols);
    float stab = mean_sq + eps_ptr[0];
    float inv_rms = 1.0f / sqrt(stab);

    if (tid == 0u) {
        if ((p.write_mask & 2u) != 0u) mean_sq_out[row] = mean_sq;
        if ((p.write_mask & 4u) != 0u) stab_out[row] = stab;
        if ((p.write_mask & 8u) != 0u) inv_rms_out[row] = inv_rms;
    }

    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float n = x[idx] * inv_rms;
        if ((p.write_mask & 16u) != 0u) norm_out[idx] = n;
        out[idx] = n * scale[j];
    }
}

// Fused Softmax: [scale ->] [mask ->] log_softmax -> exp.
// flags bits: 0=has_scale, 1=has_mask, 2=write_scaled, 3=write_masked, 4=write_log.
kernel void softmax_fused_kernel(
    device const float *x [[buffer(0)]],
    device const float *scale_ptr [[buffer(1)]],
    device const float *mask [[buffer(2)]],
    device float *exp_out [[buffer(3)]],
    device float *scaled_out [[buffer(4)]],
    device float *masked_out [[buffer(5)]],
    device float *log_out [[buffer(6)]],
    constant SoftmaxFusedParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float mdata[TG_SIZE];
    threadgroup uchar vdata[TG_SIZE];
    threadgroup DS sdata[TG_SIZE];

    ulong row = ulong(tgid);
    if (row >= p.rows) return;
    ulong cols = p.cols;
    ulong base = row * cols;
    bool has_scale = (p.flags & 1u) != 0u;
    bool has_mask = (p.flags & 2u) != 0u;
    float sc = has_scale ? scale_ptr[0] : 1.0f;
    ulong mbase = has_mask ? ((row % p.mask_rows) * cols) : 0ul;

    float local_max = -INFINITY;
    bool has_val = false;
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = x[idx];
        if (has_scale) {
            v = v * sc;
            if ((p.flags & 4u) != 0u) scaled_out[idx] = v;
        }
        if (has_mask) {
            v = v + mask[mbase + j];
            if ((p.flags & 8u) != 0u) masked_out[idx] = v;
        }
        local_max = has_val ? heme_max_nan(local_max, v) : v;
        has_val = true;
    }
    mdata[tid] = local_max;
    vdata[tid] = has_val ? 1 : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s && vdata[tid + s] != 0) {
            if (vdata[tid] == 0) {
                mdata[tid] = mdata[tid + s];
                vdata[tid] = 1;
            } else {
                mdata[tid] = heme_max_nan(mdata[tid], mdata[tid + s]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float peak = mdata[0];

    DS local_sum = {0.0f, 0.0f};
    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = x[idx];
        if (has_scale) v = v * sc;
        if (has_mask) v = v + mask[mbase + j];
        local_sum = ds_add_f(local_sum, exp(v - peak));
    }
    sdata[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] = ds_add(sdata[tid], sdata[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float shift = log(ds_to_float(sdata[0]));

    for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
        ulong idx = base + j;
        float v = x[idx];
        if (has_scale) v = v * sc;
        if (has_mask) v = v + mask[mbase + j];
        float lp = (v - peak) - shift;
        if ((p.flags & 16u) != 0u) log_out[idx] = lp;
        exp_out[idx] = exp(lp);
    }
}

// Fused Adam bias-correction power step.
// flags bits: 0=check p1_out, 1=check p2_out.
kernel void adam_powers_kernel(
    device const float *p1 [[buffer(0)]],
    device const float *b1 [[buffer(1)]],
    device const float *one [[buffer(2)]],
    device const float *p2 [[buffer(3)]],
    device const float *b2 [[buffer(4)]],
    device float *p1_out [[buffer(5)]],
    device float *c1_out [[buffer(6)]],
    device float *p2_out [[buffer(7)]],
    device float *c2_out [[buffer(8)]],
    device atomic_int *invalid [[buffer(9)]],
    constant AdamPowersParams &p [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    float o = one[0];
    float n1 = p1[0] * b1[0];
    float n2 = p2[0] * b2[0];
    p1_out[0] = n1;
    c1_out[0] = o - n1;
    p2_out[0] = n2;
    c2_out[0] = o - n2;
    if ((((p.flags & 1u) != 0u) && !isfinite(n1)) ||
        (((p.flags & 2u) != 0u) && !isfinite(n2))) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

// Fused Adam / AdamW parameter update with inline finiteness validation.
// flags bits: 0=has_wd, 1=check_m, 2=check_v, 3=check_w.
kernel void adam_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *m_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *w_in [[buffer(3)]],
    device float *m_out [[buffer(4)]],
    device float *v_out [[buffer(5)]],
    device float *w_out [[buffer(6)]],
    device const float *a1_ptr [[buffer(7)]],
    device const float *a2_ptr [[buffer(8)]],
    device const float *b1_ptr [[buffer(9)]],
    device const float *b2_ptr [[buffer(10)]],
    device const float *c1_ptr [[buffer(11)]],
    device const float *c2_ptr [[buffer(12)]],
    device const float *eps_ptr [[buffer(13)]],
    device const float *lr_ptr [[buffer(14)]],
    device const float *wd_ptr [[buffer(15)]],
    device atomic_int *invalid [[buffer(16)]],
    constant AdamParams &p [[buffer(17)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    float g = grad[i];
    float sq = g * g;
    float mn = m_in[i] * b1_ptr[0] + g * a1_ptr[0];
    float vn = v_in[i] * b2_ptr[0] + sq * a2_ptr[0];
    float cm = mn / c1_ptr[0];
    float cv = vn / c2_ptr[0];
    float dir = cm / (sqrt(cv) + eps_ptr[0]);
    float w = w_in[i];
    float delta = ((p.flags & 1u) != 0u) ? (dir + w * wd_ptr[0]) : dir;
    float wn = w - delta * lr_ptr[0];
    m_out[i] = mn;
    v_out[i] = vn;
    w_out[i] = wn;
    if ((((p.flags & 2u) != 0u) && !isfinite(mn)) ||
        (((p.flags & 4u) != 0u) && !isfinite(vn)) ||
        (((p.flags & 8u) != 0u) && !isfinite(wn))) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

// Fused SGD / SGD+momentum parameter update (with optional decoupled weight decay)
// and inline finiteness validation.
// flags bits: 0=has_mom, 1=check_m, 2=check_w, 3=has_wd.
kernel void sgd_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *m_in [[buffer(1)]],
    device const float *w_in [[buffer(2)]],
    device float *m_out [[buffer(3)]],
    device float *w_out [[buffer(4)]],
    device const float *beta_ptr [[buffer(5)]],
    device const float *lr_ptr [[buffer(6)]],
    device const float *wd_ptr [[buffer(7)]],
    device atomic_int *invalid [[buffer(8)]],
    constant SgdParams &p [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    float g = grad[i];
    float w = w_in[i];
    float dir = g;
    if ((p.flags & 1u) != 0u) {
        dir = m_in[i] * beta_ptr[0] + g;
        m_out[i] = dir;
        if (((p.flags & 2u) != 0u) && !isfinite(dir)) {
            atomic_store_explicit(invalid, 1, memory_order_relaxed);
        }
    }
    float delta = ((p.flags & 8u) != 0u) ? (dir + w * wd_ptr[0]) : dir;
    float wn = w - delta * lr_ptr[0];
    w_out[i] = wn;
    if (((p.flags & 4u) != 0u) && !isfinite(wn)) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

// --- Device-side finiteness validation for atomic train() rollback ---

kernel void finite_kernel(
    device const float *x [[buffer(0)]],
    device atomic_int *invalid [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    if (!isfinite(x[i])) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void pack_validation_kernel(
    device const int *invalid [[buffer(0)]],
    device const float *objective [[buffer(1)]],
    device HostValidation *out [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    float loss = objective[0];
    int bad = (invalid[0] != 0 || !isfinite(loss)) ? 1 : 0;
    out->failed = bad;
    out->loss = loss;
}
