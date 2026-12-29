// Metal Shading Language (MSL) compute kernels for Heme ABI v4.
// Compiled at runtime via MTLDevice::newLibraryWithSource with MTLMathModeSafe
// and MTLMathFloatingPointFunctionsPrecise so IEEE NaN/Inf semantics and
// double-single (DS) compensated reductions match CPU and CUDA tightly.
// All FP16/BF16/FP8 bit conversions use portable integer arithmetic (MSL 2.x/3.x).
#include <metal_stdlib>
using namespace metal;

constant uint HEME_RANK_M = 16u;

// Opcodes mirroring HemeOp in cuda/api.h.
constant ulong OP_COPY          = 1ul;
constant ulong OP_GATHER        = 2ul;
constant ulong OP_UNFOLD        = 3ul;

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

constant ulong PAD_CONSTANT     = 0ul;
constant ulong PAD_REFLECT      = 1ul;

// DType enum mirroring HemeDType in cuda/api.h.
constant uint DTYPE_F32         = 0u;
constant uint DTYPE_F16         = 1u;
constant uint DTYPE_BF16        = 2u;
constant uint DTYPE_F8_E4M3     = 3u;
constant uint DTYPE_F8_E5M2     = 4u;
constant uint DTYPE_I32         = 5u;
constant uint DTYPE_I64         = 6u;
constant uint DTYPE_I8          = 7u;
constant uint DTYPE_U8          = 8u;
constant uint DTYPE_BOOL        = 9u;
constant uint DTYPE_Q4_NF4      = 10u;
constant uint DTYPE_Q4_0        = 11u;
constant uint DTYPE_Q8_0        = 12u;

// Quantization enum mirroring HemeQuantKind in cuda/api.h.
constant uint QUANT_W4A16_NF4   = 1u;
constant uint QUANT_Q4_0        = 3u;
constant uint QUANT_Q8_0        = 4u;

constant uint TG_SIZE = 256u;

// Layout matches HemeSpec v4 in cuda/api.h byte-for-byte (472 bytes).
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
    ulong dtype;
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

struct CastParams {
    ulong count;
    uint src_dtype;
    uint dst_dtype;
};

struct GemmPrepParams {
    ulong count;
    uint src_dtype;
    uint round_mode;
};

struct FiniteTypedParams {
    ulong count;
    uint dtype;
    uint pad;
};

struct QMatmulParams {
    ulong M;
    ulong N;
    ulong K;
    ulong group_size;
    uint quant_kind;
    uint a_dtype;
    uint out_dtype;
    uint per_channel;
};

struct Conv3dParams {
    uint N, D, H, W, C_in;
    uint out_D, out_H, out_W, C_out;
    uint kD, kH, kW;
    uint sd, sh, sw;
    uint pd, ph, pw;
    uint dd, dh, dw;
    uint groups;
    uint x_dtype, w_dtype, b_dtype, out_dtype;
    uint has_bias;
    uint pad;
};

struct Conv2dImplicitParams {
    ulong B, H, W, C_in;
    ulong out_h, out_w, C_out;
    ulong kh, kw;
    ulong stride_h, stride_w;
    ulong pad_h, pad_w;
    ulong dil_h, dil_w;
    uint has_bias;
    uint pad;
};

struct GroupedGemmParams {
    ulong total_tokens;
    ulong N;
    ulong K;
    uint E;
    uint trans_b;
    uint x_dtype;
    uint w_dtype;
    uint off_dtype;
    uint out_dtype;
};

struct PagedAttnParams {
    uint num_seqs;
    uint Hq;
    uint Hkv;
    uint Dh;
    uint num_blocks;
    uint block_size;
    uint max_blocks_per_seq;
    uint sliding_window;
    float scale;
    uint q_dtype;
    uint kv_dtype;
    uint meta_dtype;
    uint out_dtype;
    uint pad;
};

struct FlashAttnParams {
    uint B;
    uint Hq;
    uint Hkv;
    uint Tq;
    uint Tk;
    uint Dh;
    uint mask_rows;
    uint flags;
    uint q_dtype;
    uint mask_dtype;
    uint out_dtype;
    uint pad;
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

struct NormBwdParams {
    ulong rows;
    ulong cols;
    uint flags;
    uint pad;
};

struct SoftmaxFusedParams {
    ulong rows;
    ulong cols;
    ulong mask_rows;
    uint flags;
    uint pad;
};

struct SoftmaxBwdParams {
    ulong rows;
    ulong cols;
    uint has_scale;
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

struct OptStepParams {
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

// --- Portable IEEE-754 / OCP FP8 / BF16 / FP16 / NF4 Bit Conversions ---
// Implemented in pure uint/ushort/uchar so kernels compile on all macOS/MSL 2.x/3.x versions.

inline ushort f32_to_bf16_rne(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return ushort((bits >> 16) | 0x0040u);
    }
    uint rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    return ushort((bits + rounding_bias) >> 16);
}

inline float bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline ushort f32_to_f16_rne(float x) {
    uint bits = as_type<uint>(x);
    ushort sign = ushort((bits >> 16) & 0x8000u);
    uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) {
        ushort payload = ushort((abs_bits >> 13) & 0x03ffu);
        return ushort(sign | 0x7e00u | payload);
    }
    if (abs_bits >= 0x47800000u) return ushort(sign | 0x7c00u);
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) return sign;
        int exp = int(abs_bits >> 23) - 127;
        uint mant = (abs_bits & 0x007fffffu) | 0x00800000u;
        uint shift = uint(-14 - exp + 13);
        uint half_ulp = 1u << (shift - 1u);
        uint rem_mask = (1u << shift) - 1u;
        uint rem = mant & rem_mask;
        uint q = mant >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return ushort(sign | ushort(q));
    }
    uint exp = (abs_bits >> 23) - 127u + 15u;
    uint mant = abs_bits & 0x007fffffu;
    uint rounded = mant + 0x00000fffu + ((mant >> 13) & 1u);
    uint h_exp = exp + (rounded >> 23);
    if (h_exp >= 31u) return ushort(sign | 0x7c00u);
    return ushort(sign | ushort(h_exp << 10) | ushort((rounded >> 13) & 0x03ffu));
}

inline float f16_to_f32(ushort h) {
    uint sign = uint(h & 0x8000u) << 16;
    uint exp = (uint(h) >> 10) & 0x1fu;
    uint mant = uint(h) & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        uint m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03ffu;
        return as_type<float>(sign | (uint(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) return as_type<float>(sign | 0x7f800000u);
        return as_type<float>(sign | 0x7fc00000u | (mant << 13));
    }
    return as_type<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

// OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mant; no Inf, 0x7F/0xFF = NaN, max = 448.0).
inline uchar f32_to_f8_e4m3_rne(float x) {
    uint bits = as_type<uint>(x);
    uchar sign = uchar((bits >> 24) & 0x80u);
    uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) return uchar(sign | 0x7fu);
    if (abs_bits >= 0x43e00000u) return uchar(sign | 0x7eu);
    if (abs_bits < 0x3c800000u) {
        if (abs_bits < 0x3a800000u) return sign;
        int exp = int(abs_bits >> 23) - 127;
        uint sig = (abs_bits & 0x007fffffu) | 0x00800000u;
        uint shift = uint(14 - exp);
        uint half_ulp = 1u << (shift - 1u);
        uint rem_mask = (1u << shift) - 1u;
        uint rem = sig & rem_mask;
        uint q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return uchar(sign | uchar(q));
    }
    uint exp = (abs_bits >> 23) - 120u;
    uint mant = abs_bits & 0x007fffffu;
    uint rounded = mant + 0x0007ffffu + ((mant >> 20) & 1u);
    uint e_out = exp + (rounded >> 23);
    uint m_out = (rounded >> 20) & 0x07u;
    if (e_out > 15u || (e_out == 15u && m_out >= 7u)) return uchar(sign | 0x7eu);
    return uchar(sign | uchar(e_out << 3) | uchar(m_out));
}

inline float f8_e4m3_to_f32(uchar v) {
    uint sign = uint(v & 0x80u) << 24;
    uint exp = (uint(v) >> 3) & 0x0fu;
    uint mant = uint(v) & 0x07u;
    if (exp == 0x0fu && mant == 0x07u) return as_type<float>(sign | 0x7fc00000u);
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        uint m = mant;
        int e = -6;
        while ((m & 0x08u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x07u;
        return as_type<float>(sign | (uint(e + 127) << 23) | (m << 20));
    }
    return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
}

// OCP FP8 E5M2 (1 sign, 5 exp bias 15, 2 mant; Inf = 0x7C/0xFC, NaN = 0x7D..0x7F, max = 57344.0).
inline uchar f32_to_f8_e5m2_rne(float x) {
    uint bits = as_type<uint>(x);
    uchar sign = uchar((bits >> 24) & 0x80u);
    uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return uchar(sign | 0x7fu);
    if (abs_bits >= 0x47800000u) return uchar(sign | 0x7cu);
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x37000000u) return sign;
        int exp = int(abs_bits >> 23) - 127;
        uint sig = (abs_bits & 0x007fffffu) | 0x00800000u;
        uint shift = uint(7 - exp);
        uint half_ulp = 1u << (shift - 1u);
        uint rem_mask = (1u << shift) - 1u;
        uint rem = sig & rem_mask;
        uint q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return uchar(sign | uchar(q));
    }
    uint exp = (abs_bits >> 23) - 112u;
    uint mant = abs_bits & 0x007fffffu;
    uint rounded = mant + 0x000fffffu + ((mant >> 21) & 1u);
    uint e_out = exp + (rounded >> 23);
    uint m_out = (rounded >> 21) & 0x03u;
    if (e_out >= 31u) return uchar(sign | 0x7cu);
    return uchar(sign | uchar(e_out << 2) | uchar(m_out));
}

inline float f8_e5m2_to_f32(uchar v) {
    uint sign = uint(v & 0x80u) << 24;
    uint exp = (uint(v) >> 2) & 0x1fu;
    uint mant = uint(v) & 0x03u;
    if (exp == 31u) {
        if (mant == 0u) return as_type<float>(sign | 0x7f800000u);
        return as_type<float>(sign | 0x7fc00000u | (mant << 21));
    }
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        uint m = mant;
        int e = -14;
        while ((m & 0x04u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03u;
        return as_type<float>(sign | (uint(e + 127) << 23) | (m << 21));
    }
    return as_type<float>(sign | ((exp + 112u) << 23) | (mant << 21));
}

inline float nf4_dequant_nibble(uchar q) {
    switch (q & 0x0fu) {
        case 0u:  return -1.0f;
        case 1u:  return -0.6961928009986877f;
        case 2u:  return -0.5250730514526367f;
        case 3u:  return -0.39491748809814453f;
        case 4u:  return -0.28444138169288635f;
        case 5u:  return -0.18477343022823334f;
        case 6u:  return -0.09105003625154495f;
        case 7u:  return  0.0f;
        case 8u:  return  0.07958029955625534f;
        case 9u:  return  0.16093020141124725f;
        case 10u: return  0.24611230194568634f;
        case 11u: return  0.33791524171829224f;
        case 12u: return  0.44070982933044434f;
        case 13u: return  0.5626170039176941f;
        case 14u: return  0.7229568362236023f;
        default:  return  1.0f;
    }
}

inline ushort load_u16_le(device const uchar *p) {
    return ushort(p[0]) | ushort(ushort(p[1]) << 8u);
}

inline float load_scalar_as_f32(device const uchar *buf, uint dtype, ulong idx) {
    switch (dtype) {
        case DTYPE_F32:     return ((device const float *)buf)[idx];
        case DTYPE_F16:     return f16_to_f32(((device const ushort *)buf)[idx]);
        case DTYPE_BF16:    return bf16_to_f32(((device const ushort *)buf)[idx]);
        case DTYPE_F8_E4M3: return f8_e4m3_to_f32(buf[idx]);
        case DTYPE_F8_E5M2: return f8_e5m2_to_f32(buf[idx]);
        case DTYPE_I32:     return float(((device const int *)buf)[idx]);
        case DTYPE_I64:     return float(((device const long *)buf)[idx]);
        case DTYPE_I8:      return float(((device const char *)buf)[idx]);
        case DTYPE_U8:      return float(buf[idx]);
        case DTYPE_BOOL:    return buf[idx] != 0 ? 1.0f : 0.0f;
        default:            return 0.0f;
    }
}

inline void store_f32_as_scalar(device uchar *buf, uint dtype, ulong idx, float v) {
    switch (dtype) {
        case DTYPE_F32:     ((device float *)buf)[idx] = v; break;
        case DTYPE_F16:     ((device ushort *)buf)[idx] = f32_to_f16_rne(v); break;
        case DTYPE_BF16:    ((device ushort *)buf)[idx] = f32_to_bf16_rne(v); break;
        case DTYPE_F8_E4M3: buf[idx] = f32_to_f8_e4m3_rne(v); break;
        case DTYPE_F8_E5M2: buf[idx] = f32_to_f8_e5m2_rne(v); break;
        case DTYPE_I32:     ((device int *)buf)[idx] = int(v); break;
        case DTYPE_I64:     ((device long *)buf)[idx] = long(v); break;
        case DTYPE_I8:      ((device char *)buf)[idx] = char(v); break;
        case DTYPE_U8:      buf[idx] = uchar(v); break;
        case DTYPE_BOOL:    buf[idx] = (v != 0.0f) ? uchar(1u) : uchar(0u); break;
        default:            break;
    }
}

inline long load_index_i64(device const uchar *buf, uint dtype, ulong idx) {
    if (dtype == DTYPE_I32) return long(((device const int *)buf)[idx]);
    if (dtype == DTYPE_I64) return ((device const long *)buf)[idx];
    return long(((device const float *)buf)[idx]);
}

// --- Portable 32-lane sub-group and 128-thread threadgroup reductions ---
// Never depends on hardware simdgroup width; every barrier is threadgroup-uniform.

inline float subwarp32_sum(float v, uint ty, uint tx, threadgroup float *sRed) {
    uint base = ty * 32u;
    sRed[base + tx] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 16u; s > 0u; s >>= 1) {
        if (tx < s) sRed[base + tx] += sRed[base + tx + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float res = sRed[base];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float subwarp32_max(float v, uint ty, uint tx, threadgroup float *sRed) {
    uint base = ty * 32u;
    sRed[base + tx] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 16u; s > 0u; s >>= 1) {
        if (tx < s) sRed[base + tx] = fmax(sRed[base + tx], sRed[base + tx + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float res = sRed[base];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline bool tg_any128(bool cond, uint ty, uint tx, threadgroup float *sRed) {
    uint idx = ty * 32u + tx;
    sRed[idx] = cond ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (idx < s) sRed[idx] = fmax(sRed[idx], sRed[idx + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool res = sRed[0] > 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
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

inline bool topk_better(float va, ulong ia, float vb, ulong ib, bool largest) {
    bool a_nan = isnan(va);
    bool b_nan = isnan(vb);
    if (a_nan && b_nan) return ia < ib;
    if (a_nan) return false;
    if (b_nan) return true;
    if (va == vb) return ia < ib;
    return largest ? (va > vb) : (va < vb);
}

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

// --- Raw byte copy/zero, Cast, Dequant, and GEMM Operand Prep Kernels ---

kernel void copy_bytes_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant CountParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong base = ulong(gid) * 4ul;
    if (base >= p.count) return;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        dst[base + k] = src[base + k];
    }
}

kernel void zero_bytes_kernel(
    device uchar *dst [[buffer(0)]],
    constant CountParams &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    ulong base = ulong(gid) * 4ul;
    if (base >= p.count) return;
    for (ulong k = 0ul; k < 4ul && base + k < p.count; ++k) {
        dst[base + k] = 0;
    }
}

// Scalar dtype cast kernel covering all 10 scalar dtypes, preserving exact I32 <-> I64 bits.
kernel void cast_scalar_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant CastParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    if (p.src_dtype == DTYPE_I64 && p.dst_dtype == DTYPE_I64) {
        ((device long *)dst)[i] = ((device const long *)src)[i];
    } else if (p.src_dtype == DTYPE_I32 && p.dst_dtype == DTYPE_I32) {
        ((device int *)dst)[i] = ((device const int *)src)[i];
    } else if (p.src_dtype == DTYPE_I32 && p.dst_dtype == DTYPE_I64) {
        ((device long *)dst)[i] = long(((device const int *)src)[i]);
    } else if (p.src_dtype == DTYPE_I64 && p.dst_dtype == DTYPE_I32) {
        ((device int *)dst)[i] = int(((device const long *)src)[i]);
    } else if (p.src_dtype == DTYPE_I64 && p.dst_dtype == DTYPE_BOOL) {
        dst[i] = (((device const long *)src)[i] != 0l) ? uchar(1u) : uchar(0u);
    } else if (p.src_dtype == DTYPE_I32 && p.dst_dtype == DTYPE_BOOL) {
        dst[i] = (((device const int *)src)[i] != 0) ? uchar(1u) : uchar(0u);
    } else {
        float v = load_scalar_as_f32(src, p.src_dtype, i);
        store_f32_as_scalar(dst, p.dst_dtype, i, v);
    }
}

// Block dequantization kernel for Q4_0, Q4_NF4, and Q8_0 -> any float scalar dtype.
kernel void dequant_block_kernel(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant CastParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sNf4[16];
    if (tid < 16u) sNf4[tid] = nf4_dequant_nibble(uchar(tid));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong i = ulong(gid);
    if (i >= p.count) return;
    ulong blk = i >> 5;
    uint lane = uint(i & 31ul);
    float val = 0.0f;
    if (p.src_dtype == DTYPE_Q4_0) {
        device const uchar *bp = src + blk * 18ul;
        float d = f16_to_f32(load_u16_le(bp));
        uchar packed = bp[2u + (lane & 15u)];
        int nib = int((lane < 16u) ? (packed & 0x0fu) : (packed >> 4)) - 8;
        val = float(nib) * d;
    } else if (p.src_dtype == DTYPE_Q4_NF4) {
        device const uchar *bp = src + blk * 18ul;
        float d = f16_to_f32(load_u16_le(bp));
        uchar packed = bp[2u + (lane >> 1)];
        uint nib = ((lane & 1u) == 0u) ? (uint(packed) & 0x0fu) : (uint(packed) >> 4);
        val = sNf4[nib] * d;
    } else if (p.src_dtype == DTYPE_Q8_0) {
        device const uchar *bp = src + blk * 34ul;
        float d = f16_to_f32(load_u16_le(bp));
        val = float(char(bp[2u + lane])) * d;
    }
    store_f32_as_scalar(dst, p.dst_dtype, i, val);
}

// Prepares typed GEMM operand as FP32 with optional RNE rounding to FP16/BF16/FP8_E4M3/FP8_E5M2.
// round_mode: 0=none, 1=FP16, 2=BF16, 3=FP8_E4M3, 4=FP8_E5M2.
kernel void prepare_gemm_f32_kernel(
    device const uchar *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant GemmPrepParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    float v = load_scalar_as_f32(src, p.src_dtype, i);
    if (p.round_mode == 1u) {
        v = f16_to_f32(f32_to_f16_rne(v));
    } else if (p.round_mode == 2u) {
        v = bf16_to_f32(f32_to_bf16_rne(v));
    } else if (p.round_mode == 3u) {
        v = f8_e4m3_to_f32(f32_to_f8_e4m3_rne(v));
    } else if (p.round_mode == 4u) {
        v = f8_e5m2_to_f32(f32_to_f8_e5m2_rne(v));
    }
    dst[i] = v;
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

// NHWC sliding-window unfold/fold matching heme::window_params in backends/common/math.hpp.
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

// --- ABI v4 Quantized Matmul Kernels (Q4_0, Q8_0, W4A16_NF4, W4A16_INT4, W8A8) ---

// Block-quantized GEMM: Out[M, N] = A[M, K] @ W[N, K]^T for Q4_0, W4A16_NF4, and Q8_0.
// Threadgroup = (32, 4, 1) = 128 threads (4 output columns per threadgroup).
kernel void qmatmul_block_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device uchar *Out [[buffer(2)]],
    constant QMatmulParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sNf4[16];
    threadgroup float sRed[4u * 32u];
    uint tx = tid.x;
    uint ty = tid.y;
    if (ty == 0u && tx < 16u) sNf4[tx] = nf4_dequant_nibble(uchar(tx));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong n_blocks_k = p.K >> 5;
    ulong blk_bytes = (p.quant_kind == QUANT_Q8_0) ? 34ul : 18ul;
    ulong row_bytes = n_blocks_k * blk_bytes;

    for (ulong m = ulong(tgid.y); m < p.M; m += ulong(ntg.y)) {
        ulong a_row = m * p.K;
        for (ulong n_base = ulong(tgid.x) * 4ul; n_base < p.N; n_base += ulong(ntg.x) * 4ul) {
            ulong n = n_base + ulong(ty);
            float acc = 0.0f;
            if (n < p.N) {
                device const uchar *w_row = W + n * row_bytes;
                if (p.quant_kind == QUANT_Q4_0) {
                    for (ulong blk = 0ul; blk < n_blocks_k; ++blk) {
                        device const uchar *bp = w_row + blk * 18ul;
                        float d = f16_to_f32(load_u16_le(bp));
                        uchar packed = bp[2u + (tx & 15u)];
                        int nib = int((tx < 16u) ? (packed & 0x0fu) : (packed >> 4)) - 8;
                        float wv = float(nib) * d;
                        float av = load_scalar_as_f32(A, p.a_dtype, a_row + (blk << 5) + ulong(tx));
                        acc = fma(av, wv, acc);
                    }
                } else if (p.quant_kind == QUANT_W4A16_NF4) {
                    for (ulong blk = 0ul; blk < n_blocks_k; ++blk) {
                        device const uchar *bp = w_row + blk * 18ul;
                        float d = f16_to_f32(load_u16_le(bp));
                        uchar packed = bp[2u + (tx >> 1)];
                        uint nib = ((tx & 1u) == 0u) ? (uint(packed) & 0x0fu) : (uint(packed) >> 4);
                        float wv = sNf4[nib] * d;
                        float av = load_scalar_as_f32(A, p.a_dtype, a_row + (blk << 5) + ulong(tx));
                        acc = fma(av, wv, acc);
                    }
                } else {
                    for (ulong blk = 0ul; blk < n_blocks_k; ++blk) {
                        device const uchar *bp = w_row + blk * 34ul;
                        float d = f16_to_f32(load_u16_le(bp));
                        float wv = float(char(bp[2u + tx])) * d;
                        float av = load_scalar_as_f32(A, p.a_dtype, a_row + (blk << 5) + ulong(tx));
                        acc = fma(av, wv, acc);
                    }
                }
            }
            float sum = subwarp32_sum(acc, ty, tx, sRed);
            if (n < p.N && tx == 0u) {
                store_f32_as_scalar(Out, p.out_dtype, m * p.N + n, sum);
            }
        }
    }
}

// Groupwise W4A16 INT4 GEMM: Out[M, N] = A[M, K] @ W_u8[N, K/2]^T with FP32 scales[N, K/group_size].
kernel void qmatmul_w4a16_int4_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant QMatmulParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sRed[4u * 32u];
    uint tx = tid.x;
    uint ty = tid.y;
    ulong row_bytes = p.K >> 1;
    ulong num_groups = p.K / p.group_size;

    for (ulong m = ulong(tgid.y); m < p.M; m += ulong(ntg.y)) {
        ulong a_row = m * p.K;
        for (ulong n_base = ulong(tgid.x) * 4ul; n_base < p.N; n_base += ulong(ntg.x) * 4ul) {
            ulong n = n_base + ulong(ty);
            float acc = 0.0f;
            if (n < p.N) {
                device const uchar *w_row = W + n * row_bytes;
                device const float *sc_row = scales + n * num_groups;
                for (ulong k = ulong(tx); k < p.K; k += 32ul) {
                    uchar packed = w_row[k >> 1];
                    int nib = int(((k & 1ul) == 0ul) ? (packed & 0x0fu) : (packed >> 4)) - 8;
                    float wv = float(nib) * sc_row[k / p.group_size];
                    float av = load_scalar_as_f32(A, p.a_dtype, a_row + k);
                    acc = fma(av, wv, acc);
                }
            }
            float sum = subwarp32_sum(acc, ty, tx, sRed);
            if (n < p.N && tx == 0u) {
                store_f32_as_scalar(Out, p.out_dtype, m * p.N + n, sum);
            }
        }
    }
}

// W8A8 integer GEMM: Out[M, N] = (A_i8[M, K] @ W_i8[N, K]^T) * scale_a * scale_b (int64 acc).
kernel void qmatmul_w8a8_kernel(
    device const char *A [[buffer(0)]],
    device const char *W [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant QMatmulParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup long sIRed[4u * 32u];
    uint tx = tid.x;
    uint ty = tid.y;
    bool per_ch = (p.per_channel != 0u);

    for (ulong m = ulong(tgid.y); m < p.M; m += ulong(ntg.y)) {
        device const char *a_row = A + m * p.K;
        float sa = per_ch ? scales[m] : scales[0];
        for (ulong n_base = ulong(tgid.x) * 4ul; n_base < p.N; n_base += ulong(ntg.x) * 4ul) {
            ulong n = n_base + ulong(ty);
            long acc = 0l;
            if (n < p.N) {
                device const char *w_row = W + n * p.K;
                for (ulong k = ulong(tx); k < p.K; k += 32ul) {
                    acc += long(int(a_row[k]) * int(w_row[k]));
                }
            }
            uint base = ty * 32u;
            sIRed[base + tx] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 16u; s > 0u; s >>= 1) {
                if (tx < s) sIRed[base + tx] += sIRed[base + tx + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (n < p.N && tx == 0u) {
                float sb = per_ch ? scales[p.M + n] : scales[1];
                store_f32_as_scalar(Out, p.out_dtype, m * p.N + n, float(sIRed[base]) * sa * sb);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// --- ABI v4 Conv3d & Fused Implicit GEMM Conv2d Kernels ---

// Shared-memory tiled implicit GEMM for NHWC Conv2d (groups == 1, optional bias).
// Threadgroup = (16, 16, 1) = 256 threads, tile = 32 pixels x 32 channels x 16 K.
kernel void implicit_gemm_conv2d_kernel(
    device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Conv2dImplicitParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[32][17];
    threadgroup float sB[16][33];

    uint tx = tid.x;
    uint ty = tid.y;
    uint lid = ty * 16u + tx;

    ulong M = p.B * p.out_h * p.out_w;
    ulong K = p.kh * p.kw * p.C_in;
    ulong hw_out = p.out_h * p.out_w;
    ulong kw_c = p.kw * p.C_in;
    bool has_bias = (p.has_bias != 0u);

    for (ulong m_base = ulong(tgid.y) * 32ul; m_base < M; m_base += ulong(ntg.y) * 32ul) {
        for (ulong n_base = ulong(tgid.x) * 32ul; n_base < p.C_out; n_base += ulong(ntg.x) * 32ul) {
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

            for (ulong k_base = 0ul; k_base < K; k_base += 16ul) {
                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint idx = lid + pass * 256u;
                    uint mr = idx >> 4;
                    uint kc = idx & 15u;
                    ulong m_idx = m_base + ulong(mr);
                    ulong k_idx = k_base + ulong(kc);
                    float val = 0.0f;
                    if (m_idx < M && k_idx < K) {
                        ulong b = m_idx / hw_out;
                        ulong rem_m = m_idx - b * hw_out;
                        ulong oh = rem_m / p.out_w;
                        ulong ow = rem_m - oh * p.out_w;

                        ulong ky = k_idx / kw_c;
                        ulong rem_k = k_idx - ky * kw_c;
                        ulong kx = rem_k / p.C_in;
                        ulong ic = rem_k - kx * p.C_in;

                        ulong iy = oh * p.stride_h + ky * p.dil_h;
                        ulong ix = ow * p.stride_w + kx * p.dil_w;
                        if (iy >= p.pad_h && ix >= p.pad_w) {
                            ulong sy = iy - p.pad_h;
                            ulong sx = ix - p.pad_w;
                            if (sy < p.H && sx < p.W) {
                                val = x[((b * p.H + sy) * p.W + sx) * p.C_in + ic];
                            }
                        }
                    }
                    sA[mr][kc] = val;
                }

                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint idx = lid + pass * 256u;
                    uint kr = idx >> 5;
                    uint nc = idx & 31u;
                    ulong k_idx = k_base + ulong(kr);
                    ulong n_idx = n_base + ulong(nc);
                    sB[kr][nc] = (k_idx < K && n_idx < p.C_out) ? weight[k_idx * p.C_out + n_idx] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint mr0 = ty * 2u;
                uint nc0 = tx * 2u;
                for (uint kk = 0u; kk < 16u; ++kk) {
                    float a0 = sA[mr0][kk];
                    float a1 = sA[mr0 + 1u][kk];
                    float b0 = sB[kk][nc0];
                    float b1 = sB[kk][nc0 + 1u];
                    acc00 = fma(a0, b0, acc00);
                    acc01 = fma(a0, b1, acc01);
                    acc10 = fma(a1, b0, acc10);
                    acc11 = fma(a1, b1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            ulong m0 = m_base + ulong(ty * 2u);
            ulong m1 = m0 + 1ul;
            ulong n0 = n_base + ulong(tx * 2u);
            ulong n1 = n0 + 1ul;
            float b0 = (has_bias && n0 < p.C_out) ? bias[n0] : 0.0f;
            float b1 = (has_bias && n1 < p.C_out) ? bias[n1] : 0.0f;
            if (m0 < M) {
                if (n0 < p.C_out) out[m0 * p.C_out + n0] = acc00 + b0;
                if (n1 < p.C_out) out[m0 * p.C_out + n1] = acc01 + b1;
            }
            if (m1 < M) {
                if (n0 < p.C_out) out[m1 * p.C_out + n0] = acc10 + b0;
                if (n1 < p.C_out) out[m1 * p.C_out + n1] = acc11 + b1;
            }
        }
    }
}

// Native NDHWC 3D convolution kernel (`HE_CONV3D`) via tiled implicit GEMM.
// Supports arbitrary strides, padding, dilation, groups >= 1, optional bias, and any float dtype.
// Threadgroup = (16, 16, 1) = 256 threads; tile = 16 voxels x 32 out channels x 16 K.
kernel void conv3d_kernel(
    device const uchar *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device const uchar *bias [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant Conv3dParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[16][17];
    threadgroup float sB[16][33];

    uint tx = tid.x;
    uint ty = tid.y;

    uint c_in_g = p.C_in / p.groups;
    uint c_out_g = p.C_out / p.groups;
    uint hw_out = p.out_H * p.out_W;
    uint dhw_out = p.out_D * hw_out;
    uint M = p.N * dhw_out;
    uint kw_c = p.kW * c_in_g;
    uint khw_c = p.kH * kw_c;
    uint K = p.kD * khw_c;
    bool has_bias = (p.has_bias != 0u);

    for (uint g = tgid.z; g < p.groups; g += ntg.z) {
        uint ic_base = g * c_in_g;
        uint oc_base = g * c_out_g;

        for (uint m_base = tgid.y * 16u; m_base < M; m_base += ntg.y * 16u) {
            uint m_idx = m_base + ty;
            uint bn = 0u, od = 0u, oh = 0u, ow = 0u;
            if (m_idx < M) {
                bn = m_idx / dhw_out;
                uint rem_d = m_idx - bn * dhw_out;
                od = rem_d / hw_out;
                uint rem_h = rem_d - od * hw_out;
                oh = rem_h / p.out_W;
                ow = rem_h - oh * p.out_W;
            }

            for (uint n_base = tgid.x * 32u; n_base < c_out_g; n_base += ntg.x * 32u) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                uint oc0_local = n_base + tx;
                uint oc1_local = oc0_local + 16u;
                uint oc0 = oc_base + oc0_local;
                uint oc1 = oc_base + oc1_local;

                for (uint k_base = 0u; k_base < K; k_base += 16u) {
                    uint k_a = k_base + tx;
                    float aval = 0.0f;
                    if (m_idx < M && k_a < K) {
                        uint kd = k_a / khw_c;
                        uint rem_k = k_a - kd * khw_c;
                        uint kh = rem_k / kw_c;
                        uint rem_w = rem_k - kh * kw_c;
                        uint kw = rem_w / c_in_g;
                        uint ic = rem_w - kw * c_in_g;

                        uint id = od * p.sd + kd * p.dd;
                        uint ih = oh * p.sh + kh * p.dh;
                        uint iw = ow * p.sw + kw * p.dw;
                        if (id >= p.pd && ih >= p.ph && iw >= p.pw) {
                            uint sd_i = id - p.pd;
                            uint sh_i = ih - p.ph;
                            uint sw_i = iw - p.pw;
                            if (sd_i < p.D && sh_i < p.H && sw_i < p.W) {
                                ulong x_off =
                                    (((ulong(bn) * ulong(p.D) + ulong(sd_i)) * ulong(p.H) + ulong(sh_i)) *
                                     ulong(p.W) + ulong(sw_i)) * ulong(p.C_in) +
                                    ulong(ic_base + ic);
                                aval = load_scalar_as_f32(x, p.x_dtype, x_off);
                            }
                        }
                    }
                    sA[ty][tx] = aval;

                    uint k_b = k_base + ty;
                    float b0 = 0.0f, b1 = 0.0f;
                    if (k_b < K) {
                        if (oc0_local < c_out_g) {
                            b0 = load_scalar_as_f32(weight, p.w_dtype, ulong(k_b) * ulong(p.C_out) + ulong(oc0));
                        }
                        if (oc1_local < c_out_g) {
                            b1 = load_scalar_as_f32(weight, p.w_dtype, ulong(k_b) * ulong(p.C_out) + ulong(oc1));
                        }
                    }
                    sB[ty][tx] = b0;
                    sB[ty][tx + 16u] = b1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint kk = 0u; kk < 16u; ++kk) {
                        float av = sA[ty][kk];
                        acc0 = fma(av, sB[kk][tx], acc0);
                        acc1 = fma(av, sB[kk][tx + 16u], acc1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (m_idx < M) {
                    ulong out_row = ulong(m_idx) * ulong(p.C_out);
                    if (oc0_local < c_out_g) {
                        float bv = has_bias ? load_scalar_as_f32(bias, p.b_dtype, ulong(oc0)) : 0.0f;
                        store_f32_as_scalar(out, p.out_dtype, out_row + ulong(oc0), acc0 + bv);
                    }
                    if (oc1_local < c_out_g) {
                        float bv = has_bias ? load_scalar_as_f32(bias, p.b_dtype, ulong(oc1)) : 0.0f;
                        store_f32_as_scalar(out, p.out_dtype, out_row + ulong(oc1), acc1 + bv);
                    }
                }
            }
        }
    }
}

// --- ABI v4 Sparse MoE Grouped GEMM Kernel (`HE_GROUPED_GEMM`) ---

// Threadgroup = (16, 16, 1) = 256 threads; tile = 16 tokens x 32 cols x 16 K.
kernel void grouped_gemm_kernel(
    device const uchar *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const uchar *offsets [[buffer(2)]],
    device uchar *Out [[buffer(3)]],
    constant GroupedGemmParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sA[16][17];
    threadgroup float sB[16][33];

    uint tx = tid.x;
    uint ty = tid.y;
    bool trans_b = (p.trans_b != 0u);

    for (uint e = tgid.z; e < p.E; e += ntg.z) {
        long start_i = load_index_i64(offsets, p.off_dtype, ulong(e));
        long end_i = load_index_i64(offsets, p.off_dtype, ulong(e + 1u));
        if (start_i < 0l || end_i <= start_i) continue;
        ulong t_start = ulong(start_i);
        ulong t_end = (ulong(end_i) < p.total_tokens) ? ulong(end_i) : p.total_tokens;
        if (t_start >= t_end) continue;
        ulong expert_m = t_end - t_start;
        ulong w_base = ulong(e) * p.K * p.N;

        for (ulong m_rel = ulong(tgid.y) * 16ul; m_rel < expert_m; m_rel += ulong(ntg.y) * 16ul) {
            ulong m_tok = t_start + m_rel + ulong(ty);
            for (ulong n_base = ulong(tgid.x) * 32ul; n_base < p.N; n_base += ulong(ntg.x) * 32ul) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;

                for (ulong k_base = 0ul; k_base < p.K; k_base += 16ul) {
                    ulong k_a = k_base + ulong(tx);
                    sA[ty][tx] = (m_tok < t_end && k_a < p.K)
                                     ? load_scalar_as_f32(X, p.x_dtype, m_tok * p.K + k_a)
                                     : 0.0f;

                    ulong k_b = k_base + ulong(ty);
                    ulong n0 = n_base + ulong(tx);
                    ulong n1 = n0 + 16ul;
                    float b0 = 0.0f, b1 = 0.0f;
                    if (k_b < p.K) {
                        if (n0 < p.N) {
                            ulong wi = trans_b ? (w_base + n0 * p.K + k_b)
                                               : (w_base + k_b * p.N + n0);
                            b0 = load_scalar_as_f32(W, p.w_dtype, wi);
                        }
                        if (n1 < p.N) {
                            ulong wi = trans_b ? (w_base + n1 * p.K + k_b)
                                               : (w_base + k_b * p.N + n1);
                            b1 = load_scalar_as_f32(W, p.w_dtype, wi);
                        }
                    }
                    sB[ty][tx] = b0;
                    sB[ty][tx + 16u] = b1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint kk = 0u; kk < 16u; ++kk) {
                        float av = sA[ty][kk];
                        acc0 = fma(av, sB[kk][tx], acc0);
                        acc1 = fma(av, sB[kk][tx + 16u], acc1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (m_tok < t_end) {
                    ulong n0 = n_base + ulong(tx);
                    ulong n1 = n0 + 16ul;
                    if (n0 < p.N) store_f32_as_scalar(Out, p.out_dtype, m_tok * p.N + n0, acc0);
                    if (n1 < p.N) store_f32_as_scalar(Out, p.out_dtype, m_tok * p.N + n1, acc1);
                }
            }
        }
    }
}

// --- ABI v4 PagedAttention Decode Kernel (`HE_PAGED_ATTN`) ---

// Threadgroup = (32, 8, 1) = 256 threads (8 sub-groups per (seq, head)).
// Supports GQA, sliding window, arbitrary Dh <= 256, F32/F16/BF16/FP8 Q & KV, I32/I64/F32 meta.
kernel void paged_attn_kernel(
    device const uchar *Q [[buffer(0)]],
    device const uchar *KV_pool [[buffer(1)]],
    device const uchar *meta [[buffer(2)]],
    device uchar *O [[buffer(3)]],
    constant PagedAttnParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[256];
    threadgroup float sWarpM[8];
    threadgroup float sWarpL[8];
    threadgroup float sWarpO[8][256];
    threadgroup float sDot[8u * 32u];

    uint tx = tid.x;
    uint ty = tid.y;
    uint lid = ty * 32u + tx;
    uint group = p.Hq / p.Hkv;
    ulong kv_plane_stride = ulong(p.Hkv) * ulong(p.block_size) * ulong(p.Dh);
    ulong kv_block_stride = 2ul * kv_plane_stride;

    for (uint seq = tgid.y; seq < p.num_seqs; seq += ntg.y) {
        long ctx_i = load_index_i64(meta, p.meta_dtype, ulong(seq));
        uint max_ctx = p.max_blocks_per_seq * p.block_size;
        uint ctx_len = (ctx_i > 0l)
            ? ((ulong(ctx_i) < ulong(max_ctx)) ? uint(ctx_i) : max_ctx)
            : 0u;
        uint start_tok =
            (p.sliding_window > 0u && ctx_len > p.sliding_window) ? (ctx_len - p.sliding_window) : 0u;

        for (uint h = tgid.x; h < p.Hq; h += ntg.x) {
            uint h_kv = h / group;
            ulong q_base = (ulong(seq) * ulong(p.Hq) + ulong(h)) * ulong(p.Dh);

            if (lid < p.Dh) {
                sQ[lid] = load_scalar_as_f32(Q, p.q_dtype, q_base + ulong(lid)) * p.scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc[8];
            for (uint c = 0u; c < 8u; ++c) acc[c] = 0.0f;
            float m_w = -INFINITY;
            float l_w = 0.0f;

            for (uint t_base = start_tok; t_base < ctx_len; t_base += 8u) {
                uint tok = t_base + ty;
                bool valid_tok = (tok < ctx_len);
                ulong k_base = 0ul;
                ulong v_base = 0ul;
                bool valid_blk = false;
                if (valid_tok) {
                    uint lblk = tok / p.block_size;
                    uint boff = tok - lblk * p.block_size;
                    long pblk_i = load_index_i64(
                        meta, p.meta_dtype,
                        ulong(p.num_seqs) + ulong(seq) * ulong(p.max_blocks_per_seq) + ulong(lblk));
                    if (pblk_i >= 0l && ulong(pblk_i) < ulong(p.num_blocks)) {
                        valid_blk = true;
                        ulong off_in_plane = (ulong(h_kv) * ulong(p.block_size) + ulong(boff)) * ulong(p.Dh);
                        k_base = ulong(pblk_i) * kv_block_stride + off_in_plane;
                        v_base = k_base + kv_plane_stride;
                    }
                }

                float dot = 0.0f;
                if (valid_blk) {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint d = tx + c * 32u;
                        if (d < p.Dh) {
                            float kv = load_scalar_as_f32(KV_pool, p.kv_dtype, k_base + ulong(d));
                            dot = fma(sQ[d], kv, dot);
                        }
                    }
                }
                float score = subwarp32_sum(dot, ty, tx, sDot);
                if (valid_blk) {
                    float m_new = fmax(m_w, score);
                    float al = (m_w == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_w - m_new);
                    float pv = exp(score - m_new);
                    l_w = l_w * al + pv;
                    m_w = m_new;
                    for (uint c = 0u; c < 8u; ++c) {
                        uint d = tx + c * 32u;
                        if (d < p.Dh) {
                            float vv = load_scalar_as_f32(KV_pool, p.kv_dtype, v_base + ulong(d));
                            acc[c] = fma(pv, vv, acc[c] * al);
                        }
                    }
                }
            }

            if (tx == 0u) {
                sWarpM[ty] = m_w;
                sWarpL[ty] = l_w;
            }
            for (uint c = 0u; c < 8u; ++c) {
                uint d = tx + c * 32u;
                if (d < p.Dh) sWarpO[ty][d] = acc[c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid < p.Dh) {
                float m_all = -INFINITY;
                for (uint w = 0u; w < 8u; ++w) {
                    if (sWarpL[w] > 0.0f) m_all = fmax(m_all, sWarpM[w]);
                }
                float l_all = 0.0f;
                float o_all = 0.0f;
                if (m_all != -INFINITY) {
                    for (uint w = 0u; w < 8u; ++w) {
                        if (sWarpL[w] > 0.0f) {
                            float scale_w = exp(sWarpM[w] - m_all);
                            l_all += sWarpL[w] * scale_w;
                            o_all = fma(sWarpO[w][lid], scale_w, o_all);
                        }
                    }
                }
                float out_v = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
                store_f32_as_scalar(O, p.out_dtype, q_base + ulong(lid), out_v);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// --- Fused Tiled FlashAttention Forward & Backward (Dh = 32, 64, 128, 256; MHA & GQA) ---

// flags bits: 0=has_mask, 1=interleaved, 2=save_lse.
// Threadgroup = (32, 4, 1) = 128 threads.
template <uint Dh, uint R, uint Dtile>
inline void flash_attn_fwd_impl(
    device const uchar *Q,
    device const uchar *K,
    device const uchar *V,
    device const float *scale_ptr,
    device const uchar *mask,
    device uchar *O,
    device float *LSE,
    constant FlashAttnParams &p,
    uint3 tgid,
    uint3 tid,
    uint3 ntg,
    threadgroup float *sQ,
    threadgroup float *sKV,
    threadgroup float *sP,
    threadgroup float *sRed)
{
    uint tx = tid.x;
    uint ty = tid.y;
    uint Br = R * 4u;
    uint Bc = 32u;
    uint Dchunks = Dh / Dtile;
    uint QStride = Dh + 1u;
    uint KStride = 33u;
    uint VStride = Dtile + 1u;

    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    bool save_lse = (p.flags & 4u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h = tgid.y; h < p.Hq; h += ntg.y) {
            uint h_kv = h / group;
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);
            ulong q_head_base = interleaved
                ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
            ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

            for (uint q_base = tgid.x * Br; q_base < p.Tq; q_base += ntg.x * Br) {
                for (uint r = 0u; r < R; ++r) {
                    uint lr = ty * R + r;
                    uint qr = q_base + lr;
                    if (qr < p.Tq) {
                        ulong q_off = q_head_base + ulong(qr) * q_row_stride;
                        for (uint d = tx; d < Dh; d += 32u) {
                            sQ[lr * QStride + d] = load_scalar_as_f32(Q, p.q_dtype, q_off + ulong(d)) * scale;
                        }
                    } else {
                        for (uint d = tx; d < Dh; d += 32u) {
                            sQ[lr * QStride + d] = 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float acc[R][Dh / 32u];
                float m_i[R];
                float l_i[R];
                for (uint r = 0u; r < R; ++r) {
                    m_i[r] = -INFINITY;
                    l_i[r] = 0.0f;
                    for (uint c = 0u; c < Dh / 32u; ++c) acc[r][c] = 0.0f;
                }

                for (uint k0 = 0u; k0 < p.Tk; k0 += Bc) {
                    if (has_mask) {
                        uint k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < p.Tk) {
                            for (uint r = 0u; r < R; ++r) {
                                uint qr = q_base + ty * R + r;
                                if (qr < p.Tq) {
                                    ulong mr = (bh_tq + ulong(qr)) % ulong(p.mask_rows);
                                    float mv = load_scalar_as_f32(mask, p.mask_dtype, mr * ulong(p.Tk) + ulong(k_col));
                                    if (mv != -INFINITY) any_w = true;
                                }
                            }
                        }
                        bool tile_active = tg_any128(any_w, ty, tx, sRed);
                        if (!tile_active) continue;
                    }

                    float s[R];
                    for (uint r = 0u; r < R; ++r) s[r] = 0.0f;
                    uint k_col = k0 + tx;

                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                ulong k_off = kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u) {
                                    sKV[d * KStride + kr] = load_scalar_as_f32(K, p.q_dtype, k_off + ulong(d));
                                }
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) {
                                    sKV[d * KStride + kr] = 0.0f;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (k_col < p.Tk) {
                            for (uint d = 0u; d < Dtile; ++d) {
                                float kv = sKV[d * KStride + tx];
                                for (uint r = 0u; r < R; ++r) {
                                    s[r] = fma(sQ[(ty * R + r) * QStride + d_off + d], kv, s[r]);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    float alpha[R];
                    for (uint r = 0u; r < R; ++r) {
                        uint lr = ty * R + r;
                        uint qr = q_base + lr;
                        float sv = -INFINITY;
                        if (qr < p.Tq && k_col < p.Tk) {
                            float mv = has_mask
                                ? load_scalar_as_f32(mask, p.mask_dtype,
                                                     ((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col))
                                : 0.0f;
                            sv = (mv != -INFINITY) ? (s[r] + mv) : -INFINITY;
                        }
                        float tmax = subwarp32_max(sv, ty, tx, sRed);
                        float m_new = fmax(m_i[r], tmax);
                        float al = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                        float pv = (sv == -INFINITY) ? 0.0f : exp(sv - m_new);
                        float lsum = subwarp32_sum(pv, ty, tx, sRed);
                        l_i[r] = l_i[r] * al + lsum;
                        m_i[r] = m_new;
                        alpha[r] = al;
                        sP[lr * KStride + tx] = pv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint c = 0u; c < Dh / 32u; ++c) {
                        for (uint r = 0u; r < R; ++r) acc[r][c] *= alpha[r];
                    }

                    uint k_end = (p.Tk - k0 < Bc) ? (p.Tk - k0) : Bc;
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                ulong v_off = kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u) {
                                    sKV[kr * VStride + d] = load_scalar_as_f32(V, p.q_dtype, v_off + ulong(d));
                                }
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) {
                                    sKV[kr * VStride + d] = 0.0f;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint c = 0u; c < Dtile / 32u; ++c) {
                            uint d_local = tx + c * 32u;
                            uint c_reg = dc * (Dtile / 32u) + c;
                            for (uint k = 0u; k < k_end; ++k) {
                                float vv = sKV[k * VStride + d_local];
                                for (uint r = 0u; r < R; ++r) {
                                    acc[r][c_reg] = fma(sP[(ty * R + r) * KStride + k], vv, acc[r][c_reg]);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                for (uint r = 0u; r < R; ++r) {
                    uint qr = q_base + ty * R + r;
                    if (qr < p.Tq) {
                        float inv_l = (l_i[r] == 0.0f) ? 0.0f : (1.0f / l_i[r]);
                        ulong o_off = q_head_base + ulong(qr) * q_row_stride;
                        for (uint c = 0u; c < Dh / 32u; ++c) {
                            store_f32_as_scalar(O, p.out_dtype, o_off + ulong(tx + c * 32u), acc[r][c] * inv_l);
                        }
                        if (save_lse && tx == 0u) {
                            LSE[bh_tq + ulong(qr)] = (l_i[r] == 0.0f) ? -INFINITY : (m_i[r] + log(l_i[r]));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_fwd_d32_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[16 * 33];
    threadgroup float sKV[32 * 33];
    threadgroup float sP[16 * 33];
    threadgroup float sRed[4 * 32];
    flash_attn_fwd_impl<32u, 4u, 32u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sQ, sKV, sP, sRed);
}

kernel void flash_attn_fwd_d64_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[16 * 65];
    threadgroup float sKV[64 * 33];
    threadgroup float sP[16 * 33];
    threadgroup float sRed[4 * 32];
    flash_attn_fwd_impl<64u, 4u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sQ, sKV, sP, sRed);
}

kernel void flash_attn_fwd_d128_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[8 * 129];
    threadgroup float sKV[64 * 33];
    threadgroup float sP[8 * 33];
    threadgroup float sRed[4 * 32];
    flash_attn_fwd_impl<128u, 2u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sQ, sKV, sP, sRed);
}

kernel void flash_attn_fwd_d256_kernel(
    device const uchar *Q [[buffer(0)]], device const uchar *K [[buffer(1)]],
    device const uchar *V [[buffer(2)]], device const float *scale_ptr [[buffer(3)]],
    device const uchar *mask [[buffer(4)]], device uchar *O [[buffer(5)]],
    device float *LSE [[buffer(6)]], constant FlashAttnParams &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[4 * 257];
    threadgroup float sKV[64 * 33];
    threadgroup float sP[4 * 33];
    threadgroup float sRed[4 * 32];
    flash_attn_fwd_impl<256u, 1u, 64u>(Q, K, V, scale_ptr, mask, O, LSE, p, tgid, tid, ntg, sQ, sKV, sP, sRed);
}

// FlashAttention Backward Pass 1: tiled dQ + D_i = dot(dO_i, O_i), zero O(T^2) memory.
template <uint Dh, uint R, uint Dtile>
inline void flash_attn_bwd_dq_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *O,
    device const float *dO,
    device const float *scale_ptr,
    device const float *mask,
    device const float *lse_in,
    device float *dQ,
    device float *D_out,
    constant FlashAttnParams &p,
    uint3 tgid,
    uint3 tid,
    uint3 ntg,
    threadgroup float *sQ,
    threadgroup float *sdO,
    threadgroup float *sKV,
    threadgroup float *sDS,
    threadgroup float *sRed)
{
    uint tx = tid.x;
    uint ty = tid.y;
    uint Br = R * 4u;
    uint Bc = 32u;
    uint Dchunks = Dh / Dtile;
    uint QStride = Dh + 1u;
    uint KStride = 33u;
    uint VStride = Dtile + 1u;

    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h = tgid.y; h < p.Hq; h += ntg.y) {
            uint h_kv = h / group;
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);
            ulong q_head_base = interleaved
                ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
            ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

            for (uint q_base = tgid.x * Br; q_base < p.Tq; q_base += ntg.x * Br) {
                float D_i[R];
                float lse_i[R];
                for (uint r = 0u; r < R; ++r) {
                    uint lr = ty * R + r;
                    uint qr = q_base + lr;
                    float dot = 0.0f;
                    if (qr < p.Tq) {
                        ulong row_off = q_head_base + ulong(qr) * q_row_stride;
                        device const float *pq = Q + row_off;
                        device const float *po = O + row_off;
                        device const float *pdo = dO + row_off;
                        for (uint d = tx; d < Dh; d += 32u) {
                            float dov = pdo[d];
                            sQ[lr * QStride + d] = pq[d] * scale;
                            sdO[lr * QStride + d] = dov;
                            dot = fma(dov, po[d], dot);
                        }
                    } else {
                        for (uint d = tx; d < Dh; d += 32u) {
                            sQ[lr * QStride + d] = 0.0f;
                            sdO[lr * QStride + d] = 0.0f;
                        }
                    }
                    D_i[r] = subwarp32_sum(dot, ty, tx, sRed);
                    if (qr < p.Tq) {
                        if (tx == 0u) D_out[bh_tq + ulong(qr)] = D_i[r];
                        lse_i[r] = lse_in[bh_tq + ulong(qr)];
                    } else {
                        lse_i[r] = -INFINITY;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float acc_dq[R][Dh / 32u];
                for (uint r = 0u; r < R; ++r) {
                    for (uint c = 0u; c < Dh / 32u; ++c) acc_dq[r][c] = 0.0f;
                }

                for (uint k0 = 0u; k0 < p.Tk; k0 += Bc) {
                    if (has_mask) {
                        uint k_col = k0 + tx;
                        bool any_w = false;
                        if (k_col < p.Tk) {
                            for (uint r = 0u; r < R; ++r) {
                                uint qr = q_base + ty * R + r;
                                if (qr < p.Tq) {
                                    ulong mr = (bh_tq + ulong(qr)) % ulong(p.mask_rows);
                                    if (mask[mr * ulong(p.Tk) + ulong(k_col)] != -INFINITY) any_w = true;
                                }
                            }
                        }
                        bool tile_active = tg_any128(any_w, ty, tx, sRed);
                        if (!tile_active) continue;
                    }

                    uint k_col = k0 + tx;
                    float s[R];
                    float dp[R];
                    for (uint r = 0u; r < R; ++r) {
                        s[r] = 0.0f;
                        dp[r] = 0.0f;
                    }

                    // 1) Recompute S = Q*scale @ K^T.
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                device const float *pk = K + kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pk[d];
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (k_col < p.Tk) {
                            for (uint d = 0u; d < Dtile; ++d) {
                                float kv = sKV[d * KStride + tx];
                                for (uint r = 0u; r < R; ++r) {
                                    s[r] = fma(sQ[(ty * R + r) * QStride + d_off + d], kv, s[r]);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    // 2) Compute dP = dO @ V^T.
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                device const float *pv = V + kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = pv[d];
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) sKV[d * KStride + kr] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (k_col < p.Tk) {
                            for (uint d = 0u; d < Dtile; ++d) {
                                float vv = sKV[d * KStride + tx];
                                for (uint r = 0u; r < R; ++r) {
                                    dp[r] = fma(sdO[(ty * R + r) * QStride + d_off + d], vv, dp[r]);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    // 3) Form dS = P * (dP - D) * scale into sDS.
                    for (uint r = 0u; r < R; ++r) {
                        uint lr = ty * R + r;
                        uint qr = q_base + lr;
                        float dsv = 0.0f;
                        if (qr < p.Tq && k_col < p.Tk && lse_i[r] != -INFINITY) {
                            float mv = has_mask
                                ? mask[((bh_tq + ulong(qr)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(k_col)]
                                : 0.0f;
                            if (mv != -INFINITY) {
                                float pv = exp((s[r] + mv) - lse_i[r]);
                                dsv = pv * (dp[r] - D_i[r]) * scale;
                            }
                        }
                        sDS[lr * KStride + tx] = dsv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // 4) Accumulate dQ += dS @ K.
                    uint k_end = (p.Tk - k0 < Bc) ? (p.Tk - k0) : Bc;
                    for (uint dc = 0u; dc < Dchunks; ++dc) {
                        uint d_off = dc * Dtile;
                        for (uint kr = ty; kr < Bc; kr += 4u) {
                            uint k_idx = k0 + kr;
                            if (k_idx < p.Tk) {
                                device const float *pk = K + kv_base + ulong(k_idx) * kv_row_stride + ulong(d_off);
                                for (uint d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = pk[d];
                            } else {
                                for (uint d = tx; d < Dtile; d += 32u) sKV[kr * VStride + d] = 0.0f;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint c = 0u; c < Dtile / 32u; ++c) {
                            uint d_local = tx + c * 32u;
                            uint c_reg = dc * (Dtile / 32u) + c;
                            for (uint k = 0u; k < k_end; ++k) {
                                float kv = sKV[k * VStride + d_local];
                                for (uint r = 0u; r < R; ++r) {
                                    acc_dq[r][c_reg] = fma(sDS[(ty * R + r) * KStride + k], kv, acc_dq[r][c_reg]);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                for (uint r = 0u; r < R; ++r) {
                    uint qr = q_base + ty * R + r;
                    if (qr < p.Tq) {
                        device float *pdq = dQ + q_head_base + ulong(qr) * q_row_stride;
                        for (uint c = 0u; c < Dh / 32u; ++c) pdq[tx + c * 32u] = acc_dq[r][c];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_bwd_dq_d32_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[16 * 33];
    threadgroup float sdO[16 * 33];
    threadgroup float sKV[32 * 33];
    threadgroup float sDS[16 * 33];
    threadgroup float sRed[4 * 32];
    flash_attn_bwd_dq_impl<32u, 4u, 32u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sQ, sdO, sKV, sDS, sRed);
}

kernel void flash_attn_bwd_dq_d64_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[16 * 65];
    threadgroup float sdO[16 * 65];
    threadgroup float sKV[64 * 33];
    threadgroup float sDS[16 * 33];
    threadgroup float sRed[4 * 32];
    flash_attn_bwd_dq_impl<64u, 4u, 64u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sQ, sdO, sKV, sDS, sRed);
}

kernel void flash_attn_bwd_dq_d128_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[8 * 129];
    threadgroup float sdO[8 * 129];
    threadgroup float sKV[64 * 33];
    threadgroup float sDS[8 * 33];
    threadgroup float sRed[4 * 32];
    flash_attn_bwd_dq_impl<128u, 2u, 64u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sQ, sdO, sKV, sDS, sRed);
}

kernel void flash_attn_bwd_dq_d256_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]], device const float *scale_ptr [[buffer(5)]],
    device const float *mask [[buffer(6)]], device const float *lse_in [[buffer(7)]],
    device float *dQ [[buffer(8)]], device float *D_out [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sQ[4 * 257];
    threadgroup float sdO[4 * 257];
    threadgroup float sKV[64 * 33];
    threadgroup float sDS[4 * 33];
    threadgroup float sRed[4 * 32];
    flash_attn_bwd_dq_impl<256u, 1u, 64u>(Q, K, V, O, dO, scale_ptr, mask, lse_in, dQ, D_out, p, tgid, tid, ntg, sQ, sdO, sKV, sDS, sRed);
}

// FlashAttention Backward Pass 2: tiled dK & dV with zero atomics (MHA & GQA).
template <uint Dh, uint Kc, uint Dtile>
inline void flash_attn_bwd_dkv_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *dO,
    device const float *lse,
    device const float *D,
    device const float *scale_ptr,
    device const float *mask,
    device float *dK,
    device float *dV,
    constant FlashAttnParams &p,
    uint3 tgid,
    uint3 tid,
    uint3 ntg,
    threadgroup float *sK,
    threadgroup float *sV,
    threadgroup float *sBuf,
    threadgroup float *sP,
    threadgroup float *sDS,
    threadgroup float *sLse,
    threadgroup float *sD,
    threadgroup float *sRed)
{
    uint tx = tid.x;
    uint ty = tid.y;
    uint Bc = Kc * 4u;
    uint Br = 32u;
    uint Dchunks = Dh / Dtile;
    uint KVRowStride = Dh + 1u;
    uint QStride = 33u;
    uint QRowStride = Dtile + 1u;

    float scale = scale_ptr[0];
    bool has_mask = (p.flags & 1u) != 0u;
    bool interleaved = (p.flags & 2u) != 0u;
    uint group = p.Hq / p.Hkv;
    ulong q_hd = ulong(p.Hq) * ulong(Dh);
    ulong kv_hd = ulong(p.Hkv) * ulong(Dh);
    ulong q_row_stride = interleaved ? q_hd : ulong(Dh);
    ulong kv_row_stride = interleaved ? kv_hd : ulong(Dh);

    for (uint b = tgid.z; b < p.B; b += ntg.z) {
        for (uint h_kv = tgid.y; h_kv < p.Hkv; h_kv += ntg.y) {
            ulong kv_base = interleaved
                ? ulong(b) * ulong(p.Tk) * kv_hd + ulong(h_kv) * ulong(Dh)
                : (ulong(b) * ulong(p.Hkv) + ulong(h_kv)) * ulong(p.Tk) * ulong(Dh);

            for (uint k_base = tgid.x * Bc; k_base < p.Tk; k_base += ntg.x * Bc) {
                for (uint r = 0u; r < Kc; ++r) {
                    uint lr = ty * Kc + r;
                    uint kr = k_base + lr;
                    if (kr < p.Tk) {
                        device const float *pk = K + kv_base + ulong(kr) * kv_row_stride;
                        device const float *pv = V + kv_base + ulong(kr) * kv_row_stride;
                        for (uint d = tx; d < Dh; d += 32u) {
                            sK[lr * KVRowStride + d] = pk[d];
                            sV[lr * KVRowStride + d] = pv[d];
                        }
                    } else {
                        for (uint d = tx; d < Dh; d += 32u) {
                            sK[lr * KVRowStride + d] = 0.0f;
                            sV[lr * KVRowStride + d] = 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float acc_dk[Kc][Dh / 32u];
                float acc_dv[Kc][Dh / 32u];
                for (uint r = 0u; r < Kc; ++r) {
                    for (uint c = 0u; c < Dh / 32u; ++c) {
                        acc_dk[r][c] = 0.0f;
                        acc_dv[r][c] = 0.0f;
                    }
                }

                for (uint g = 0u; g < group; ++g) {
                    uint h = h_kv * group + g;
                    ulong q_head_base = interleaved
                        ? ulong(b) * ulong(p.Tq) * q_hd + ulong(h) * ulong(Dh)
                        : (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq) * ulong(Dh);
                    ulong bh_tq = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.Tq);

                    for (uint q0 = 0u; q0 < p.Tq; q0 += Br) {
                        if (has_mask) {
                            uint q_col = q0 + tx;
                            bool any_w = false;
                            if (q_col < p.Tq) {
                                ulong mr = (bh_tq + ulong(q_col)) % ulong(p.mask_rows);
                                for (uint r = 0u; r < Kc; ++r) {
                                    uint kr = k_base + ty * Kc + r;
                                    if (kr < p.Tk && mask[mr * ulong(p.Tk) + ulong(kr)] != -INFINITY) {
                                        any_w = true;
                                    }
                                }
                            }
                            bool tile_active = tg_any128(any_w, ty, tx, sRed);
                            if (!tile_active) continue;
                        }

                        uint q_col = q0 + tx;
                        if (ty == 0u) {
                            sLse[tx] = (q_col < p.Tq) ? lse[bh_tq + ulong(q_col)] : -INFINITY;
                            sD[tx] = (q_col < p.Tq) ? D[bh_tq + ulong(q_col)] : 0.0f;
                        }

                        float s[Kc];
                        float dp[Kc];
                        for (uint r = 0u; r < Kc; ++r) {
                            s[r] = 0.0f;
                            dp[r] = 0.0f;
                        }

                        // 1) Recompute S = K @ Q^T.
                        for (uint dc = 0u; dc < Dchunks; ++dc) {
                            uint d_off = dc * Dtile;
                            for (uint qr = ty; qr < Br; qr += 4u) {
                                uint q_idx = q0 + qr;
                                if (q_idx < p.Tq) {
                                    device const float *pq = Q + q_head_base + ulong(q_idx) * q_row_stride + ulong(d_off);
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = pq[d];
                                } else {
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = 0.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (q_col < p.Tq) {
                                for (uint d = 0u; d < Dtile; ++d) {
                                    float qv = sBuf[d * QStride + tx];
                                    for (uint r = 0u; r < Kc; ++r) {
                                        s[r] = fma(sK[(ty * Kc + r) * KVRowStride + d_off + d], qv, s[r]);
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }

                        // 2) Compute dP = V @ dO^T.
                        for (uint dc = 0u; dc < Dchunks; ++dc) {
                            uint d_off = dc * Dtile;
                            for (uint qr = ty; qr < Br; qr += 4u) {
                                uint q_idx = q0 + qr;
                                if (q_idx < p.Tq) {
                                    device const float *pdo = dO + q_head_base + ulong(q_idx) * q_row_stride + ulong(d_off);
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = pdo[d];
                                } else {
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[d * QStride + qr] = 0.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (q_col < p.Tq) {
                                for (uint d = 0u; d < Dtile; ++d) {
                                    float dov = sBuf[d * QStride + tx];
                                    for (uint r = 0u; r < Kc; ++r) {
                                        dp[r] = fma(sV[(ty * Kc + r) * KVRowStride + d_off + d], dov, dp[r]);
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }

                        // 3) Compute P^T and dS^T.
                        float lse_q = sLse[tx];
                        float d_q = sD[tx];
                        for (uint r = 0u; r < Kc; ++r) {
                            uint lr = ty * Kc + r;
                            uint kr = k_base + lr;
                            float pv = 0.0f;
                            float dsv = 0.0f;
                            if (kr < p.Tk && q_col < p.Tq && lse_q != -INFINITY) {
                                float mv = has_mask
                                    ? mask[((bh_tq + ulong(q_col)) % ulong(p.mask_rows)) * ulong(p.Tk) + ulong(kr)]
                                    : 0.0f;
                                if (mv != -INFINITY) {
                                    pv = exp((s[r] * scale + mv) - lse_q);
                                    dsv = pv * (dp[r] - d_q) * scale;
                                }
                            }
                            sP[lr * QStride + tx] = pv;
                            sDS[lr * QStride + tx] = dsv;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        uint q_end = (p.Tq - q0 < Br) ? (p.Tq - q0) : Br;

                        // 4) Accumulate dV += P^T @ dO.
                        for (uint dc = 0u; dc < Dchunks; ++dc) {
                            uint d_off = dc * Dtile;
                            for (uint qr = ty; qr < Br; qr += 4u) {
                                uint q_idx = q0 + qr;
                                if (q_idx < p.Tq) {
                                    device const float *pdo = dO + q_head_base + ulong(q_idx) * q_row_stride + ulong(d_off);
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = pdo[d];
                                } else {
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = 0.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint c = 0u; c < Dtile / 32u; ++c) {
                                uint d_local = tx + c * 32u;
                                uint c_reg = dc * (Dtile / 32u) + c;
                                for (uint q = 0u; q < q_end; ++q) {
                                    float dov = sBuf[q * QRowStride + d_local];
                                    for (uint r = 0u; r < Kc; ++r) {
                                        acc_dv[r][c_reg] = fma(sP[(ty * Kc + r) * QStride + q], dov, acc_dv[r][c_reg]);
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }

                        // 5) Accumulate dK += dS^T @ Q.
                        for (uint dc = 0u; dc < Dchunks; ++dc) {
                            uint d_off = dc * Dtile;
                            for (uint qr = ty; qr < Br; qr += 4u) {
                                uint q_idx = q0 + qr;
                                if (q_idx < p.Tq) {
                                    device const float *pq = Q + q_head_base + ulong(q_idx) * q_row_stride + ulong(d_off);
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = pq[d];
                                } else {
                                    for (uint d = tx; d < Dtile; d += 32u) sBuf[qr * QRowStride + d] = 0.0f;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint c = 0u; c < Dtile / 32u; ++c) {
                                uint d_local = tx + c * 32u;
                                uint c_reg = dc * (Dtile / 32u) + c;
                                for (uint q = 0u; q < q_end; ++q) {
                                    float qv = sBuf[q * QRowStride + d_local];
                                    for (uint r = 0u; r < Kc; ++r) {
                                        acc_dk[r][c_reg] = fma(sDS[(ty * Kc + r) * QStride + q], qv, acc_dk[r][c_reg]);
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }

                for (uint r = 0u; r < Kc; ++r) {
                    uint kr = k_base + ty * Kc + r;
                    if (kr < p.Tk) {
                        device float *pdk = dK + kv_base + ulong(kr) * kv_row_stride;
                        device float *pdv = dV + kv_base + ulong(kr) * kv_row_stride;
                        for (uint c = 0u; c < Dh / 32u; ++c) {
                            pdk[tx + c * 32u] = acc_dk[r][c];
                            pdv[tx + c * 32u] = acc_dv[r][c];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void flash_attn_bwd_dkv_d32_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[16 * 33];
    threadgroup float sV[16 * 33];
    threadgroup float sBuf[32 * 33];
    threadgroup float sP[16 * 33];
    threadgroup float sDS[16 * 33];
    threadgroup float sLse[32];
    threadgroup float sD[32];
    threadgroup float sRed[4 * 32];
    flash_attn_bwd_dkv_impl<32u, 4u, 32u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sK, sV, sBuf, sP, sDS, sLse, sD, sRed);
}

kernel void flash_attn_bwd_dkv_d64_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[16 * 65];
    threadgroup float sV[16 * 65];
    threadgroup float sBuf[64 * 33];
    threadgroup float sP[16 * 33];
    threadgroup float sDS[16 * 33];
    threadgroup float sLse[32];
    threadgroup float sD[32];
    threadgroup float sRed[4 * 32];
    flash_attn_bwd_dkv_impl<64u, 4u, 64u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sK, sV, sBuf, sP, sDS, sLse, sD, sRed);
}

kernel void flash_attn_bwd_dkv_d128_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[8 * 129];
    threadgroup float sV[8 * 129];
    threadgroup float sBuf[64 * 33];
    threadgroup float sP[8 * 33];
    threadgroup float sDS[8 * 33];
    threadgroup float sLse[32];
    threadgroup float sD[32];
    threadgroup float sRed[4 * 32];
    flash_attn_bwd_dkv_impl<128u, 2u, 64u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sK, sV, sBuf, sP, sDS, sLse, sD, sRed);
}

kernel void flash_attn_bwd_dkv_d256_kernel(
    device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]], device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]], device const float *D [[buffer(5)]],
    device const float *scale_ptr [[buffer(6)]], device const float *mask [[buffer(7)]],
    device float *dK [[buffer(8)]], device float *dV [[buffer(9)]],
    constant FlashAttnParams &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup float sK[4 * 257];
    threadgroup float sV[4 * 257];
    threadgroup float sBuf[64 * 33];
    threadgroup float sP[4 * 33];
    threadgroup float sDS[4 * 33];
    threadgroup float sLse[32];
    threadgroup float sD[32];
    threadgroup float sRed[4 * 32];
    flash_attn_bwd_dkv_impl<256u, 1u, 64u>(Q, K, V, dO, lse, D, scale_ptr, mask, dK, dV, p, tgid, tid, ntg, sK, sV, sBuf, sP, sDS, sLse, sD, sRed);
}

// --- Fused LayerNorm, RMSNorm, Softmax (Fwd & Bwd), and Optimizer Kernels ---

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

// Fused LayerNorm/RMSNorm backward d_gamma (+ optional d_beta) with DS compensated sums.
// flags bit 0 = write_dbeta. Threadgroup = (16, 16, 1) = 256 threads.
kernel void norm_bwd_dgb_kernel(
    device const float *dy [[buffer(0)]],
    device const float *norm [[buffer(1)]],
    device float *dgamma [[buffer(2)]],
    device float *dbeta [[buffer(3)]],
    constant NormBwdParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threadgroups_per_grid]])
{
    threadgroup DS s_dg[16][16];
    threadgroup DS s_db[16][16];
    uint tx = tid.x;
    uint ty = tid.y;
    bool has_db = (p.flags & 1u) != 0u;

    for (ulong col_base = ulong(tgid.x) * 16ul; col_base < p.cols; col_base += ulong(ntg.x) * 16ul) {
        ulong col = col_base + ulong(tx);
        DS g_acc = {0.0f, 0.0f};
        DS b_acc = {0.0f, 0.0f};
        if (col < p.cols) {
            for (ulong r = ulong(ty); r < p.rows; r += 16ul) {
                ulong idx = r * p.cols + col;
                float d = dy[idx];
                g_acc = ds_add_f(g_acc, d * norm[idx]);
                if (has_db) b_acc = ds_add_f(b_acc, d);
            }
        }
        s_dg[ty][tx] = g_acc;
        s_db[ty][tx] = b_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 8u; stride > 0u; stride >>= 1) {
            if (ty < stride) {
                s_dg[ty][tx] = ds_add(s_dg[ty][tx], s_dg[ty + stride][tx]);
                if (has_db) s_db[ty][tx] = ds_add(s_db[ty][tx], s_db[ty + stride][tx]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (ty == 0u && col < p.cols) {
            dgamma[col] = ds_to_float(s_dg[0][tx]);
            if (has_db) dbeta[col] = ds_to_float(s_db[0][tx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused LayerNorm backward d_x for arbitrary cols >= 1.
kernel void layernorm_bwd_dx_kernel(
    device const float *dy [[buffer(0)]],
    device const float *norm [[buffer(1)]],
    device const float *dev [[buffer(2)]],
    device const float *gamma [[buffer(3)]],
    device const float *scale1_ptr [[buffer(4)]],
    device const float *scale2_ptr [[buffer(5)]],
    device float *dx [[buffer(6)]],
    constant NormBwdParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]])
{
    threadgroup DS s1_buf[TG_SIZE];
    threadgroup DS s2_buf[TG_SIZE];

    float s1_scale = scale2_ptr[0];
    float s2_scale = scale1_ptr[0];
    ulong cols = p.cols;

    for (ulong row = ulong(tgid); row < p.rows; row += ulong(ntg)) {
        ulong base = row * cols;
        DS s1 = {0.0f, 0.0f};
        DS s2 = {0.0f, 0.0f};
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float dg = dy[idx] * gamma[j];
            s1 = ds_add_f(s1, dg);
            s2 = ds_add_f(s2, dg * norm[idx]);
        }
        s1_buf[tid] = s1;
        s2_buf[tid] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
            if (tid < s) {
                s1_buf[tid] = ds_add(s1_buf[tid], s1_buf[tid + s]);
                s2_buf[tid] = ds_add(s2_buf[tid], s2_buf[tid + s]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float m1 = ds_to_float(s1_buf[0]) * s1_scale;
        float m2 = ds_to_float(s2_buf[0]) * s2_scale;
        float inv_d = 1.0f / dev[row];
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float dg = dy[idx] * gamma[j];
            dx[idx] = (dg - m1 - norm[idx] * m2) * inv_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused RMSNorm backward d_x for arbitrary cols >= 1.
kernel void rmsnorm_bwd_dx_kernel(
    device const float *dy [[buffer(0)]],
    device const float *norm [[buffer(1)]],
    device const float *inv_rms [[buffer(2)]],
    device const float *scale [[buffer(3)]],
    device const float *coeff1_ptr [[buffer(4)]],
    device const float *coeff2_ptr [[buffer(5)]],
    device float *dx [[buffer(6)]],
    constant NormBwdParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]])
{
    threadgroup DS s2_buf[TG_SIZE];
    float scale_m2 = 2.0f * coeff1_ptr[0] * coeff2_ptr[0];
    ulong cols = p.cols;

    for (ulong row = ulong(tgid); row < p.rows; row += ulong(ntg)) {
        ulong base = row * cols;
        DS s2 = {0.0f, 0.0f};
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float dg = dy[idx] * scale[j];
            s2 = ds_add_f(s2, dg * norm[idx]);
        }
        s2_buf[tid] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
            if (tid < s) s2_buf[tid] = ds_add(s2_buf[tid], s2_buf[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float m2 = ds_to_float(s2_buf[0]) * scale_m2;
        float r = inv_rms[row];
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float dg = dy[idx] * scale[j];
            dx[idx] = (dg + norm[idx] * m2) * r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Fused Softmax backward (+ optional trailing scalar scale):
// dx = (dp * probs - probs * sum(dp * probs)) * scale.
kernel void softmax_bwd_kernel(
    device const float *dp [[buffer(0)]],
    device const float *probs [[buffer(1)]],
    device const float *scale_ptr [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant SoftmaxBwdParams &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]])
{
    threadgroup DS sdata[TG_SIZE];
    float sc = (p.has_scale != 0u) ? scale_ptr[0] : 1.0f;
    ulong cols = p.cols;

    for (ulong row = ulong(tgid); row < p.rows; row += ulong(ntg)) {
        ulong base = row * cols;
        DS acc = {0.0f, 0.0f};
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            acc = ds_add_f(acc, dp[idx] * probs[idx]);
        }
        sdata[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = TG_SIZE >> 1; s > 0u; s >>= 1) {
            if (tid < s) sdata[tid] = ds_add(sdata[tid], sdata[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float dot = ds_to_float(sdata[0]);
        for (ulong j = ulong(tid); j < cols; j += ulong(TG_SIZE)) {
            ulong idx = base + j;
            float pr = probs[idx];
            out[idx] = (dp[idx] * pr - pr * dot) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Fused AMSGrad parameter update with inline finiteness validation.
// flags bits: 0=has_wd, 1=chk_m, 2=chk_v, 3=chk_vm, 4=chk_w.
kernel void amsgrad_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *m_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *vmax_in [[buffer(3)]],
    device const float *w_in [[buffer(4)]],
    device float *m_out [[buffer(5)]],
    device float *v_out [[buffer(6)]],
    device float *vmax_out [[buffer(7)]],
    device float *w_out [[buffer(8)]],
    device const float *a1_ptr [[buffer(9)]],
    device const float *a2_ptr [[buffer(10)]],
    device const float *b1_ptr [[buffer(11)]],
    device const float *b2_ptr [[buffer(12)]],
    device const float *c1_ptr [[buffer(13)]],
    device const float *c2_ptr [[buffer(14)]],
    device const float *eps_ptr [[buffer(15)]],
    device const float *lr_ptr [[buffer(16)]],
    device const float *wd_ptr [[buffer(17)]],
    device atomic_int *invalid [[buffer(18)]],
    constant OptStepParams &p [[buffer(19)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    float g = grad[i];
    float mn = m_in[i] * b1_ptr[0] + g * a1_ptr[0];
    float vn = v_in[i] * b2_ptr[0] + (g * g) * a2_ptr[0];
    float vmn = heme_max_nan(vmax_in[i], vn);
    float cm = mn / c1_ptr[0];
    float cv = vmn / c2_ptr[0];
    float dir = cm / (sqrt(cv) + eps_ptr[0]);
    float w = w_in[i];
    float delta = ((p.flags & 1u) != 0u) ? (dir + w * wd_ptr[0]) : dir;
    float wn = w - delta * lr_ptr[0];
    m_out[i] = mn;
    v_out[i] = vn;
    vmax_out[i] = vmn;
    w_out[i] = wn;
    if ((((p.flags & 2u) != 0u) && !isfinite(mn)) ||
        (((p.flags & 4u) != 0u) && !isfinite(vn)) ||
        (((p.flags & 8u) != 0u) && !isfinite(vmn)) ||
        (((p.flags & 16u) != 0u) && !isfinite(wn))) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

// Fused Lion parameter update with inline finiteness validation.
// flags bits: 0=has_wd, 1=chk_m, 2=chk_w.
kernel void lion_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *m_in [[buffer(1)]],
    device const float *w_in [[buffer(2)]],
    device float *m_out [[buffer(3)]],
    device float *w_out [[buffer(4)]],
    device const float *b1_ptr [[buffer(5)]],
    device const float *a1_ptr [[buffer(6)]],
    device const float *b2_ptr [[buffer(7)]],
    device const float *a2_ptr [[buffer(8)]],
    device const float *lr_ptr [[buffer(9)]],
    device const float *wd_ptr [[buffer(10)]],
    device atomic_int *invalid [[buffer(11)]],
    constant OptStepParams &p [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    float g = grad[i];
    float m = m_in[i];
    float w = w_in[i];
    float interp = m * b1_ptr[0] + g * a1_ptr[0];
    float dir = interp > 0.0f ? 1.0f : (interp < 0.0f ? -1.0f : (interp == 0.0f ? 0.0f : interp));
    float mn = m * b2_ptr[0] + g * a2_ptr[0];
    float delta = ((p.flags & 1u) != 0u) ? (dir + w * wd_ptr[0]) : dir;
    float wn = w - delta * lr_ptr[0];
    m_out[i] = mn;
    w_out[i] = wn;
    if ((((p.flags & 2u) != 0u) && !isfinite(mn)) ||
        (((p.flags & 4u) != 0u) && !isfinite(wn))) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

// Fused Adagrad parameter update with inline finiteness validation.
// flags bits: 0=has_wd, 1=chk_acc, 2=chk_w.
kernel void adagrad_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *acc_in [[buffer(1)]],
    device const float *w_in [[buffer(2)]],
    device float *acc_out [[buffer(3)]],
    device float *w_out [[buffer(4)]],
    device const float *eps_ptr [[buffer(5)]],
    device const float *lr_ptr [[buffer(6)]],
    device const float *wd_ptr [[buffer(7)]],
    device atomic_int *invalid [[buffer(8)]],
    constant OptStepParams &p [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    float g = grad[i];
    float w = w_in[i];
    float an = acc_in[i] + g * g;
    float dir = g / (sqrt(an) + eps_ptr[0]);
    float delta = ((p.flags & 1u) != 0u) ? (dir + w * wd_ptr[0]) : dir;
    float wn = w - delta * lr_ptr[0];
    acc_out[i] = an;
    w_out[i] = wn;
    if ((((p.flags & 2u) != 0u) && !isfinite(an)) ||
        (((p.flags & 4u) != 0u) && !isfinite(wn))) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

// Fused RMSprop (standard/centered, with/without momentum & weight decay) with inline finiteness validation.
// flags bits: 0=centered, 1=has_mom, 2=has_wd, 3=chk_sq, 4=chk_ga, 5=chk_m, 6=chk_w.
kernel void rmsprop_step_kernel(
    device const float *grad [[buffer(0)]],
    device const float *sq_in [[buffer(1)]],
    device const float *gavg_in [[buffer(2)]],
    device const float *mom_in [[buffer(3)]],
    device const float *w_in [[buffer(4)]],
    device float *sq_out [[buffer(5)]],
    device float *gavg_out [[buffer(6)]],
    device float *mom_out [[buffer(7)]],
    device float *w_out [[buffer(8)]],
    device const float *alpha_ptr [[buffer(9)]],
    device const float *oma_ptr [[buffer(10)]],
    device const float *floor_ptr [[buffer(11)]],
    device const float *eps_ptr [[buffer(12)]],
    device const float *mom_ptr [[buffer(13)]],
    device const float *lr_ptr [[buffer(14)]],
    device const float *wd_ptr [[buffer(15)]],
    device atomic_int *invalid [[buffer(16)]],
    constant OptStepParams &p [[buffer(17)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    bool centered = (p.flags & 1u) != 0u;
    bool has_mom = (p.flags & 2u) != 0u;
    bool has_wd = (p.flags & 4u) != 0u;
    float alpha = alpha_ptr[0];
    float oma = oma_ptr[0];
    float g = grad[i];
    float w = w_in[i];
    float sqn = sq_in[i] * alpha + (g * g) * oma;
    sq_out[i] = sqn;
    float var = sqn;
    if (centered) {
        float gan = gavg_in[i] * alpha + g * oma;
        gavg_out[i] = gan;
        if (((p.flags & 16u) != 0u) && !isfinite(gan)) {
            atomic_store_explicit(invalid, 1, memory_order_relaxed);
        }
        var = heme_max_nan(sqn - gan * gan, floor_ptr[0]);
    }
    float step_dir = g / (sqrt(var) + eps_ptr[0]);
    float dir = step_dir;
    if (has_mom) {
        dir = mom_in[i] * mom_ptr[0] + step_dir;
        mom_out[i] = dir;
        if (((p.flags & 32u) != 0u) && !isfinite(dir)) {
            atomic_store_explicit(invalid, 1, memory_order_relaxed);
        }
    }
    float delta = has_wd ? (dir + w * wd_ptr[0]) : dir;
    float wn = w - delta * lr_ptr[0];
    w_out[i] = wn;
    if ((((p.flags & 8u) != 0u) && !isfinite(sqn)) ||
        (((p.flags & 64u) != 0u) && !isfinite(wn))) {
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

kernel void finite_typed_kernel(
    device const uchar *x [[buffer(0)]],
    device atomic_int *invalid [[buffer(1)]],
    constant FiniteTypedParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= p.count) return;
    if (!isfinite(load_scalar_as_f32(x, p.dtype, i))) {
        atomic_store_explicit(invalid, 1, memory_order_relaxed);
    }
}

kernel void pack_validation_kernel(
    device const int *invalid [[buffer(0)]],
    device const uchar *objective [[buffer(1)]],
    device HostValidation *out [[buffer(2)]],
    constant FiniteTypedParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    float loss = load_scalar_as_f32(objective, p.dtype, 0ul);
    int bad = (invalid[0] != 0 || !isfinite(loss)) ? 1 : 0;
    out->failed = bad;
    out->loss = loss;
}
