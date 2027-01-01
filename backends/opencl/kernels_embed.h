#pragma once
// Embedded OpenCL C 1.2+ compute kernel source for Heme ABI v4.1 (`HE_KIND_OPENCL`).
static const char kHemeOpenClKernelSrc[] = R"HEME_CL_END(
// OpenCL C 1.2+ compute kernels for Heme ABI v4.1 (`HE_KIND_OPENCL`).
// Covers all 18 dtypes (F32, F16, BF16, F8_E4M3, F8_E5M2, I8, U8, I16, U16, I32, U32,
// I64, U64, BOOL, F64, Q4_NF4, Q4_0, Q8_0) and all ABI v4.1 compute operators including
// tiled GEMM, QMatmul (5 modes), Conv3d, GroupedGemm, PagedAttention, FlashAttnVarlen,
// reductions, log_softmax, structural ops, indexing/topk, and finiteness validation.

#ifndef HEME_CL_HAS_FP64
#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define HEME_CL_HAS_FP64 1
#else
#define HEME_CL_HAS_FP64 0
#endif
#elif HEME_CL_HAS_FP64
#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#endif

// Mirror of HemeOp constants from cuda/api.h (exact match!)
#define OP_LEAF              0u
#define OP_COPY              1u
#define OP_GATHER            2u
#define OP_UNFOLD            3u
#define OP_FOLD              4u
#define OP_SLICE             5u
#define OP_CONCAT            6u
#define OP_PAD               7u
#define OP_SELECT            8u
#define OP_RAND_UNIFORM      9u
#define OP_NEG               10u
#define OP_SQUARE            11u
#define OP_SQRT              12u
#define OP_EXP               13u
#define OP_LOG               14u
#define OP_TANH              15u
#define OP_SIGMOID           16u
#define OP_SOFTPLUS          17u
#define OP_RELU              18u
#define OP_POSITIVE          19u
#define OP_ADD               20u
#define OP_SUB               21u
#define OP_MUL               22u
#define OP_DIV               23u
#define OP_SUM               30u
#define OP_MEAN              31u
#define OP_LOG_SOFTMAX       32u
#define OP_MATMUL            33u
#define OP_ABS               40u
#define OP_SIGN              41u
#define OP_SIN               42u
#define OP_COS               43u
#define OP_ERF               44u
#define OP_RSQRT             45u
#define OP_FLOOR             46u
#define OP_CEIL              47u
#define OP_ROUND             48u
#define OP_SILU              49u
#define OP_GELU              50u
#define OP_POW               60u
#define OP_MIN               61u
#define OP_MAX               62u
#define OP_EQ                63u
#define OP_NE                64u
#define OP_LT                65u
#define OP_LE                66u
#define OP_GT                67u
#define OP_GE                68u
#define OP_REDUCE_MAX        70u
#define OP_REDUCE_MIN        71u
#define OP_REDUCE_PROD       72u
#define OP_ARGMAX            73u
#define OP_ARGMIN            74u
#define OP_GATHER_AXIS       80u
#define OP_SCATTER_ADD       81u
#define OP_INDEX_SELECT      82u
#define OP_INDEX_ADD         83u
#define OP_TOPK_INDICES      84u
#define OP_CAST              90u
#define OP_QMATMUL           91u
#define OP_CONV3D            92u
#define OP_GROUPED_GEMM      93u
#define OP_PAGED_ATTN        94u
#define OP_FLASH_ATTN_VARLEN 96u

// Mirror of HemeDType constants from cuda/api.h (exact match!)
#define DT_F32     0u
#define DT_F16     1u
#define DT_BF16    2u
#define DT_F8_E4M3 3u
#define DT_F8_E5M2 4u
#define DT_I32     5u
#define DT_I64     6u
#define DT_I8      7u
#define DT_U8      8u
#define DT_BOOL    9u
#define DT_Q4_NF4  10u
#define DT_Q4_0    11u
#define DT_Q8_0    12u
#define DT_F64     13u
#define DT_I16     14u
#define DT_U16     15u
#define DT_U32     16u
#define DT_U64     17u

#define QUANT_W4A16_INT4 0u
#define QUANT_W4A16_NF4  1u
#define QUANT_W8A8       2u
#define QUANT_Q4_0       3u
#define QUANT_Q8_0       4u

typedef struct {
    uint op;
    uint rank;
    uint math_mode;
    uint aux;
    uint a_dt;
    uint b_dt;
    uint c_dt;
    uint out_dt;
    ulong count;
    ulong rows;
    ulong cols;
    ulong inner;
    ulong flags;
    ulong a_off;
    ulong b_off;
    ulong c_off;
    ulong out_off;
    ulong dims[16];
    ulong left[16];
    ulong right[16];
} ClOpSpec;

inline float heme_f16_to_f32(ushort h) {
    uint s = ((uint)h & 0x8000u) << 16;
    uint e = ((uint)h >> 10) & 0x1fu;
    uint m = (uint)h & 0x3ffu;
    uint bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            e = 127u - 14u;
            while ((m & 0x400u) == 0u) { m <<= 1; e -= 1u; }
            m &= 0x3ffu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7f800000u | (m ? (0x400000u | (m << 13)) : 0u);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    return as_float(bits);
}

inline ushort heme_f32_to_f16(float x) {
    uint b = as_uint(x);
    uint s = (b >> 16) & 0x8000u;
    uint e = (b >> 23) & 0xffu;
    uint m = b & 0x7fffffu;
    if (e == 255u) {
        if (m == 0u) return (ushort)(s | 0x7c00u);
        return (ushort)(s | 0x7e00u | (m >> 13));
    }
    int exp_unb = (int)e - 127 + 15;
    if (exp_unb >= 31) return (ushort)(s | 0x7c00u);
    if (exp_unb <= 0) {
        if (exp_unb < -10) return (ushort)s;
        uint sig = (m | 0x800000u) >> (uint)(1 - exp_unb);
        uint r = (sig + 0x1000u + ((sig >> 13) & 1u)) >> 13;
        return (ushort)(s | r);
    }
    uint r = m + 0xfffu + ((m >> 13) & 1u);
    if (r & 0x800000u) { r = 0u; exp_unb += 1; if (exp_unb >= 31) return (ushort)(s | 0x7c00u); }
    return (ushort)(s | ((uint)exp_unb << 10) | (r >> 13));
}

inline float heme_bf16_to_f32(ushort h) {
    return as_float(((uint)h) << 16);
}

inline ushort heme_f32_to_bf16(float x) {
    uint b = as_uint(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (ushort)((b >> 16) | 0x0040u);
    uint lsb = (b >> 16) & 1u;
    return (ushort)((b + 0x7fffu + lsb) >> 16);
}

inline float heme_f8_e4m3_to_f32(uchar v) {
    uint s = ((uint)v & 0x80u) << 24;
    uint e = ((uint)v >> 3) & 0x0fu;
    uint m = (uint)v & 0x07u;
    if (e == 15u && m == 7u) return as_float(s | 0x7fc00000u);
    if (e == 0u) {
        if (m == 0u) return as_float(s);
        float val = ((float)m) * (1.0f / 512.0f);
        return s ? -val : val;
    }
    return as_float(s | ((e + 120u) << 23) | (m << 20));
}

inline uchar heme_f32_to_f8_e4m3(float x) {
    uint b = as_uint(x);
    uint s = (b >> 24) & 0x80u;
    uint mag = b & 0x7fffffffu;
    if (mag >= 0x7f800000u) return (uchar)(s | 0x7fu);
    float ax = fabs(x);
    if (ax >= 448.0f) return (uchar)(s | 0x7eu);
    if (ax < (1.0f / 1024.0f)) return (uchar)s;
    if (ax < (1.0f / 64.0f)) {
        uint q = (uint)rint(ax * 512.0f);
        return (uchar)(s | q);
    }
    int e = (int)((mag >> 23) & 0xffu) - 120;
    uint m = (mag >> 20) & 7u;
    uint rem = mag & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
        m += 1u;
        if (m == 8u) { m = 0u; e += 1; }
    }
    if (e >= 15 && m >= 7u) return (uchar)(s | 0x7eu);
    if (e <= 0) return (uchar)s;
    return (uchar)(s | (((uint)e) << 3) | m);
}

inline float heme_f8_e5m2_to_f32(uchar v) {
    uint s = ((uint)v & 0x80u) << 24;
    uint e = ((uint)v >> 2) & 0x1fu;
    uint m = (uint)v & 0x03u;
    if (e == 31u) return as_float(s | 0x7f800000u | (m ? 0x400000u : 0u));
    if (e == 0u) {
        if (m == 0u) return as_float(s);
        float val = ((float)m) * (1.0f / 65536.0f);
        return s ? -val : val;
    }
    return as_float(s | ((e + 112u) << 23) | (m << 21));
}

inline uchar heme_f32_to_f8_e5m2(float x) {
    uint b = as_uint(x);
    uint s = (b >> 24) & 0x80u;
    uint mag = b & 0x7fffffffu;
    if (mag >= 0x7f800000u) return (uchar)(s | 0x7cu | ((mag > 0x7f800000u) ? 1u : 0u));
    float ax = fabs(x);
    if (ax >= 65536.0f) return (uchar)(s | 0x7cu);
    if (ax < (1.0f / 131072.0f)) return (uchar)s;
    if (ax < (1.0f / 16384.0f)) {
        uint q = (uint)rint(ax * 65536.0f);
        return (uchar)(s | q);
    }
    int e = (int)((mag >> 23) & 0xffu) - 112;
    uint m = (mag >> 21) & 3u;
    uint rem = mag & 0x1fffffu;
    if (rem > 0x100000u || (rem == 0x100000u && (m & 1u))) {
        m += 1u;
        if (m == 4u) { m = 0u; e += 1; }
    }
    if (e >= 31) return (uchar)(s | 0x7cu);
    if (e <= 0) return (uchar)s;
    return (uchar)(s | (((uint)e) << 2) | m);
}

inline float load_f32_dt(__global const uchar *base, ulong byte_off, uint dt, ulong idx) {
    __global const uchar *p = base + byte_off;
    switch (dt) {
        case DT_F32: return ((__global const float *)p)[idx];
        case DT_F16: return heme_f16_to_f32(((__global const ushort *)p)[idx]);
        case DT_BF16: return heme_bf16_to_f32(((__global const ushort *)p)[idx]);
        case DT_F8_E4M3: return heme_f8_e4m3_to_f32(p[idx]);
        case DT_F8_E5M2: return heme_f8_e5m2_to_f32(p[idx]);
        case DT_I8: return (float)(((__global const char *)p)[idx]);
        case DT_U8: return (float)(p[idx]);
        case DT_I16: return (float)(((__global const short *)p)[idx]);
        case DT_U16: return (float)(((__global const ushort *)p)[idx]);
        case DT_I32: return (float)(((__global const int *)p)[idx]);
        case DT_U32: return (float)(((__global const uint *)p)[idx]);
        case DT_I64: return (float)(((__global const long *)p)[idx]);
        case DT_U64: return (float)(((__global const ulong *)p)[idx]);
        case DT_BOOL: return p[idx] ? 1.0f : 0.0f;
#if HEME_CL_HAS_FP64
        case DT_F64: return (float)(((__global const double *)p)[idx]);
#else
        case DT_F64: {
            ulong bits = ((__global const ulong *)p)[idx];
            uint s = (uint)(bits >> 32) & 0x80000000u;
            uint e = (uint)(bits >> 52) & 0x7ffu;
            ulong m = bits & 0xfffffffffffffUL;
            if (e == 0x7ffu) return as_float(s | 0x7f800000u | (m ? 0x400000u : 0u));
            if (e == 0u) return as_float(s);
            int e32 = (int)e - 1023 + 127;
            if (e32 >= 255) return as_float(s | 0x7f800000u);
            uint shift = e32 > 0 ? 29u : (uint)(30 - e32); // subnormal results keep fewer bits
            if (shift > 53u) return as_float(s);
            m |= 1UL << 52;
            ulong lost = m & ((1UL << shift) - 1UL), half_ulp = 1UL << (shift - 1u);
            uint f = (uint)(m >> shift);
            if (lost > half_ulp || (lost == half_ulp && (f & 1u))) f += 1u;
            return as_float(s | (((uint)(max(e32, 1) - 1) << 23) + f)); // the leading bit of f adds one to the exponent
        }
#endif
        default: return 0.0f;
    }
}

inline void store_f32_dt(__global uchar *base, ulong byte_off, uint dt, ulong idx, float v) {
    __global uchar *p = base + byte_off;
    switch (dt) {
        case DT_F32: ((__global float *)p)[idx] = v; break;
        case DT_F16: ((__global ushort *)p)[idx] = heme_f32_to_f16(v); break;
        case DT_BF16: ((__global ushort *)p)[idx] = heme_f32_to_bf16(v); break;
        case DT_F8_E4M3: p[idx] = heme_f32_to_f8_e4m3(v); break;
        case DT_F8_E5M2: p[idx] = heme_f32_to_f8_e5m2(v); break;
        case DT_I8: ((__global char *)p)[idx] = (char)clamp(v, -128.0f, 127.0f); break;
        case DT_U8: p[idx] = (uchar)clamp(v, 0.0f, 255.0f); break;
        case DT_I16: ((__global short *)p)[idx] = (short)clamp(v, -32768.0f, 32767.0f); break;
        case DT_U16: ((__global ushort *)p)[idx] = (ushort)clamp(v, 0.0f, 65535.0f); break;
        case DT_I32: ((__global int *)p)[idx] = (int)v; break;
        case DT_U32: ((__global uint *)p)[idx] = (v <= 0.0f) ? 0u : (uint)v; break;
        case DT_I64: ((__global long *)p)[idx] = (long)v; break;
        case DT_U64: ((__global ulong *)p)[idx] = (v <= 0.0f) ? 0UL : (ulong)v; break;
        case DT_BOOL: p[idx] = (v != 0.0f) ? (uchar)1 : (uchar)0; break;
#if HEME_CL_HAS_FP64
        case DT_F64: ((__global double *)p)[idx] = (double)v; break;
#else
        case DT_F64: {
            uint b = as_uint(v);
            ulong s = ((ulong)(b & 0x80000000u)) << 32;
            uint e = (b >> 23) & 0xffu, e64 = e + 896u;
            uint m = b & 0x7fffffu;
            if (e == 0u && m) { // subnormal
                uint shift = clz(m) - 8u;
                m = (m << shift) & 0x7fffffu;
                e64 = 897u - shift;
                e = 1u;
            }
            if (e == 255u) ((__global ulong *)p)[idx] = s | 0x7ff0000000000000UL | (m ? 0x0008000000000000UL : 0UL);
            else if (e == 0u) ((__global ulong *)p)[idx] = s;
            else ((__global ulong *)p)[idx] = s | (((ulong)e64) << 52) | (((ulong)m) << 29);
            break;
        }
#endif
        default: break;
    }
}

inline long load_i64_dt(__global const uchar *base, ulong byte_off, uint dt, ulong idx) {
    __global const uchar *p = base + byte_off;
    switch (dt) {
        case DT_I8: return (long)(((__global const char *)p)[idx]);
        case DT_U8: return (long)(p[idx]);
        case DT_I16: return (long)(((__global const short *)p)[idx]);
        case DT_U16: return (long)(((__global const ushort *)p)[idx]);
        case DT_I32: return (long)(((__global const int *)p)[idx]);
        case DT_U32: return (long)(((__global const uint *)p)[idx]);
        case DT_I64: return ((__global const long *)p)[idx];
        case DT_U64: return (long)(((__global const ulong *)p)[idx]);
        case DT_BOOL: return p[idx] ? 1L : 0L;
        default: return (long)load_f32_dt(base, byte_off, dt, idx);
    }
}

inline ulong load_u64_dt(__global const uchar *base, ulong byte_off, uint dt, ulong idx) {
    __global const uchar *p = base + byte_off;
    switch (dt) {
        case DT_U8: return (ulong)(p[idx]);
        case DT_U16: return (ulong)(((__global const ushort *)p)[idx]);
        case DT_U32: return (ulong)(((__global const uint *)p)[idx]);
        case DT_U64: return ((__global const ulong *)p)[idx];
        case DT_BOOL: return p[idx] ? 1UL : 0UL;
        default: return (ulong)load_i64_dt(base, byte_off, dt, idx);
    }
}

inline void store_i64_dt(__global uchar *base, ulong byte_off, uint dt, ulong idx, long v) {
    __global uchar *p = base + byte_off;
    switch (dt) {
        case DT_I8: ((__global char *)p)[idx] = (char)v; break;
        case DT_U8: p[idx] = (uchar)v; break;
        case DT_I16: ((__global short *)p)[idx] = (short)v; break;
        case DT_U16: ((__global ushort *)p)[idx] = (ushort)v; break;
        case DT_I32: ((__global int *)p)[idx] = (int)v; break;
        case DT_U32: ((__global uint *)p)[idx] = (uint)v; break;
        case DT_I64: ((__global long *)p)[idx] = v; break;
        case DT_U64: ((__global ulong *)p)[idx] = (ulong)v; break;
        case DT_BOOL: p[idx] = (v != 0L) ? (uchar)1 : (uchar)0; break;
        default: store_f32_dt(base, byte_off, dt, idx, (float)v); break;
    }
}

inline int is_unsigned_dt(uint dt) {
    return dt == DT_U8 || dt == DT_U16 || dt == DT_U32 || dt == DT_U64 || dt == DT_BOOL;
}

inline int is_int_dt(uint dt) {
    return is_unsigned_dt(dt) || dt == DT_I8 || dt == DT_I16 || dt == DT_I32 || dt == DT_I64;
}

#if HEME_CL_HAS_FP64
inline double load_f64_dt(__global const uchar *base, ulong byte_off, uint dt, ulong idx) {
    if (dt == DT_F64) return ((__global const double *)(base + byte_off))[idx];
    if (dt == DT_U64) return (double)load_u64_dt(base, byte_off, dt, idx);
    if (is_int_dt(dt)) return (double)load_i64_dt(base, byte_off, dt, idx);
    return (double)load_f32_dt(base, byte_off, dt, idx);
}

inline void store_f64_dt(__global uchar *base, ulong byte_off, uint dt, ulong idx, double v) {
    if (dt == DT_F64) ((__global double *)(base + byte_off))[idx] = v;
    else if (dt == DT_I32) store_i64_dt(base, byte_off, dt, idx, (long)convert_int_sat(v));
    else if (dt == DT_U8 || dt == DT_U16 || dt == DT_U32) store_i64_dt(base, byte_off, dt, idx, (long)convert_uint_sat(v));
    else if (dt == DT_I64) store_i64_dt(base, byte_off, dt, idx, convert_long_sat(v));
    else if (dt == DT_U64) store_i64_dt(base, byte_off, dt, idx, (long)convert_ulong_sat(v));
    else if (dt == DT_BOOL) store_i64_dt(base, byte_off, dt, idx, v != 0.0);
    else if (is_int_dt(dt)) store_i64_dt(base, byte_off, dt, idx, (long)convert_int_sat(v));
    else store_f32_dt(base, byte_off, dt, idx, (float)v);
}
#endif

// How values are converted or summed: as integers, in F64 when it is involved, otherwise in F32.
#define VIA_F32 0
#define VIA_INT 1
#define VIA_F64 2

inline uint via_dt(uint x, uint y, uint z) {
    if (is_int_dt(x) && is_int_dt(y) && is_int_dt(z)) return VIA_INT;
    return x == DT_F64 || y == DT_F64 || z == DT_F64 ? VIA_F64 : VIA_F32; // without fp64, mostly as VIA_F32
}

// Unary functions that map integers to integers.
inline int is_int_unary(uint op) {
    return op == OP_NEG || op == OP_SQUARE || op == OP_RELU || op == OP_POSITIVE || op == OP_ABS || op == OP_SIGN ||
           op == OP_FLOOR || op == OP_CEIL || op == OP_ROUND;
}

inline ulong int_to_f64_bits(ulong v, int is_unsigned) {
    if (v == 0UL) return 0UL;
    ulong sign = is_unsigned ? 0UL : v & (1UL << 63);
    if (sign) v = -v;
    uint msb = 63u - (uint)clz(v);
    ulong m = v;
    if (msb <= 52u) m <<= 52u - msb;
    else {
        uint n = msb - 52u;
        ulong lost = v & ((1UL << n) - 1UL), half_ulp = 1UL << (n - 1u);
        m >>= n;
        if (lost > half_ulp || (lost == half_ulp && (m & 1UL))) m += 1UL;
    }
    return sign | (m + ((ulong)(msb + 1022u) << 52));
}

// Rounds toward zero. Out of range gives the closest value, NaN gives 0.
inline long f64_bits_to_int(ulong bits, int is_unsigned) {
    int neg = (bits >> 63) != 0UL;
    uint e = (uint)(bits >> 52) & 0x7ffu;
    ulong m = bits & 0xfffffffffffffUL;
    if (e < 1023u || (neg && is_unsigned) || (e == 0x7ffu && m)) return 0L;
    e -= 1023u;
    if (e >= (is_unsigned ? 64u : 63u)) return is_unsigned ? -1L : neg ? LONG_MIN : LONG_MAX;
    m |= 1UL << 52;
    m = e >= 52u ? m << (e - 52u) : m >> (52u - e);
    return neg ? -(long)m : (long)m;
}

// Copies one element, converting through `via`.
inline void copy_via_dt(__global uchar *out, ulong out_off, uint out_dt, ulong to,
                        __global const uchar *in, ulong in_off, uint in_dt, ulong from, uint via) {
    if (in_dt == out_dt && in_dt == DT_F64) { in_dt = out_dt = DT_I64; via = VIA_INT; } // the same bits
#if !HEME_CL_HAS_FP64
    if (in_dt == DT_F64 && is_int_dt(out_dt)) {
        ulong bits = load_u64_dt(in, in_off, DT_U64, from);
        store_i64_dt(out, out_off, out_dt, to, out_dt == DT_BOOL ? (long)((bits << 1) != 0UL)
                                                                 : f64_bits_to_int(bits, is_unsigned_dt(out_dt)));
        return;
    }
    if (out_dt == DT_F64 && is_int_dt(in_dt)) {
        store_i64_dt(out, out_off, DT_I64, to,
                     (long)int_to_f64_bits(load_u64_dt(in, in_off, in_dt, from), is_unsigned_dt(in_dt)));
        return;
    }
    if (via == VIA_F64 && is_int_dt(in_dt) && is_int_dt(out_dt)) {
        ulong bits = int_to_f64_bits(load_u64_dt(in, in_off, in_dt, from), is_unsigned_dt(in_dt));
        store_i64_dt(out, out_off, out_dt, to, f64_bits_to_int(bits, is_unsigned_dt(out_dt) && out_dt != DT_BOOL));
        return;
    }
#endif
    if (via == VIA_INT) store_i64_dt(out, out_off, out_dt, to, load_i64_dt(in, in_off, in_dt, from));
#if HEME_CL_HAS_FP64
    else if (via == VIA_F64) store_f64_dt(out, out_off, out_dt, to, load_f64_dt(in, in_off, in_dt, from));
#endif
    else store_f32_dt(out, out_off, out_dt, to, load_f32_dt(in, in_off, in_dt, from));
}

inline void copy_dt(__global uchar *out, ulong out_off, uint out_dt, ulong to,
                    __global const uchar *in, ulong in_off, uint in_dt, ulong from) {
    copy_via_dt(out, out_off, out_dt, to, in, in_off, in_dt, from, via_dt(in_dt, out_dt, out_dt));
}

typedef struct {
    long i;
    float f;
#if HEME_CL_HAS_FP64
    double d;
#endif
} ClSum;

inline void sum_add(ClSum *acc, uint via, __global const uchar *in, ulong off, uint dt, ulong idx) {
    if (via == VIA_INT) acc->i += load_i64_dt(in, off, dt, idx);
#if HEME_CL_HAS_FP64
    else if (via == VIA_F64) acc->d += load_f64_dt(in, off, dt, idx);
#endif
    else acc->f += load_f32_dt(in, off, dt, idx);
}

inline void sum_store(const ClSum *acc, uint via, __global uchar *out, ulong off, uint dt, ulong idx) {
    if (via == VIA_INT) store_i64_dt(out, off, dt, idx, acc->i);
#if HEME_CL_HAS_FP64
    else if (via == VIA_F64) store_f64_dt(out, off, dt, idx, acc->d);
#endif
    else store_f32_dt(out, off, dt, idx, acc->f);
}

inline void strided_2(ClOpSpec sp, ulong idx, ulong *oa, ulong *ob) {
    if (sp.rank == 0u) { *oa = idx; *ob = idx; return; }
    ulong rem = idx;
    ulong a = 0UL, b = 0UL;
    for (int d = (int)sp.rank - 1; d >= 0; --d) {
        ulong dim = sp.dims[d];
        ulong c = rem % dim;
        rem /= dim;
        a += c * sp.left[d];
        b += c * sp.right[d];
    }
    *oa = a; *ob = b;
}

inline float round_math_mode(float x, uint mm) {
    if (mm == 0u) return x;
    if (mm == 1u) return isfinite(x) ? as_float((as_uint(x) + 0xfffu + ((as_uint(x) >> 13) & 1u)) & 0xffffe000u) : x; // TF32
    if (mm == 2u) return heme_f16_to_f32(heme_f32_to_f16(x));
    if (mm == 3u) return heme_bf16_to_f32(heme_f32_to_bf16(x));
    if (mm == 4u) return heme_f8_e4m3_to_f32(heme_f32_to_f8_e4m3(x));
    if (mm == 5u) return heme_f8_e5m2_to_f32(heme_f32_to_f8_e5m2(x));
    return x;
}

inline float apply_unary_f32(uint op, float x) {
    switch (op) {
        case OP_NEG: return -x;
        case OP_EXP: return exp(x);
        case OP_LOG: return log(x);
        case OP_SQRT: return sqrt(x);
        case OP_RELU: return x < 0.0f ? 0.0f : x;
        case OP_POSITIVE: return x > 0.0f ? 1.0f : 0.0f;
        case OP_TANH: return tanh(x);
        case OP_SIGMOID: return 1.0f / (1.0f + exp(-x));
        case OP_ABS: return fabs(x);
        case OP_SQUARE: return x * x;
        case OP_ERF: return erf(x);
        case OP_RSQRT: return 1.0f / sqrt(x);
        case OP_SIN: return sin(x);
        case OP_COS: return cos(x);
        case OP_SIGN: return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : (isnan(x) ? x : 0.0f));
        case OP_FLOOR: return floor(x);
        case OP_CEIL: return ceil(x);
        case OP_ROUND: return round(x);
        case OP_GELU: return 0.5f * x * (1.0f + erf(x * 0.70710678118654752440f));
        case OP_SILU: return x / (1.0f + exp(-x));
        case OP_SOFTPLUS: return (x > 20.0f) ? x : log1p(exp(x));
        default: return x;
    }
}

inline float apply_binary_f32(uint op, float a, float b) {
    switch (op) {
        case OP_ADD: return a + b;
        case OP_SUB: return a - b;
        case OP_MUL: return a * b;
        case OP_DIV: return a / b;
        case OP_MAX: return (isnan(a) || isnan(b)) ? NAN : fmax(a, b);
        case OP_MIN: return (isnan(a) || isnan(b)) ? NAN : fmin(a, b);
        case OP_POW: return pow(a, b);
        case OP_EQ: return (a == b) ? 1.0f : 0.0f;
        case OP_NE: return (a != b) ? 1.0f : 0.0f;
        case OP_LT: return (a < b) ? 1.0f : 0.0f;
        case OP_LE: return (a <= b) ? 1.0f : 0.0f;
        case OP_GT: return (a > b) ? 1.0f : 0.0f;
        case OP_GE: return (a >= b) ? 1.0f : 0.0f;
        default: return 0.0f;
    }
}

__kernel void heme_elementwise(
    __global const uchar *buf_a,
    __global const uchar *buf_b,
    __global const uchar *buf_c,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong gid = get_global_id(0);
    if (gid >= sp.count) return;

    if (sp.op == OP_RAND_UNIFORM) {
        float seed_f = load_f32_dt(buf_a, sp.a_off, sp.a_dt, 0UL);
        float ctr_f = load_f32_dt(buf_b, sp.b_off, sp.b_dt, 0UL);
        ulong s_bits = (ulong)as_uint(seed_f);
        ulong c_bits = (ulong)as_uint(ctr_f);
        ulong base = 0x9e3779b97f4a7c15UL +
                     s_bits * 0xbf58476d1ce4e5b9UL +
                     c_bits * 0x94d049bb133111ebUL;
        ulong z = gid + base;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
        z = z ^ (z >> 31);
        float u = (float)((uint)(z >> 40)) * 5.9604644775390625e-8f;
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, u);
        return;
    }

    if (sp.op == OP_SELECT) {
        ulong ia = gid, ib = gid, ic = gid;
        if (sp.rank > 0u) {
            ulong rem = gid;
            ia = 0UL; ib = 0UL; ic = 0UL;
            for (int d = (int)sp.rank - 1; d >= 0; --d) {
                ulong dim = sp.dims[d];
                ulong c = rem % dim;
                rem /= dim;
                ia += c * sp.left[d];
                ib += c * sp.right[d];
                ic += c * sp.left[d + 8];
            }
        }
        int cond;
        if (is_int_dt(sp.a_dt)) cond = load_u64_dt(buf_a, sp.a_off, sp.a_dt, ia) != 0UL;
        else if (sp.a_dt == DT_F64) cond = (load_u64_dt(buf_a, sp.a_off, DT_U64, ia) << 1) != 0UL;
        else cond = load_f32_dt(buf_a, sp.a_off, sp.a_dt, ia) != 0.0f;
        uint via = via_dt(sp.out_dt, sp.b_dt, sp.c_dt);
        if (cond) copy_via_dt(buf_out, sp.out_off, sp.out_dt, gid, buf_b, sp.b_off, sp.b_dt, ib, via);
        else copy_via_dt(buf_out, sp.out_off, sp.out_dt, gid, buf_c, sp.c_off, sp.c_dt, ic, via);
        return;
    }

    if (sp.op == OP_COPY) {
        copy_dt(buf_out, sp.out_off, sp.out_dt, gid, buf_a, sp.a_off, sp.a_dt, gid);
        return;
    }
    int is_un = (sp.op >= OP_NEG && sp.op <= OP_POSITIVE) || (sp.op >= OP_ABS && sp.op <= OP_GELU);
    if (is_un) {
        uint via = via_dt(sp.a_dt, sp.out_dt, sp.out_dt);
        int as_int = via == VIA_INT && is_int_unary(sp.op);
#if HEME_CL_HAS_FP64
        if (via != VIA_F32 && !as_int) {
            double x = load_f64_dt(buf_a, sp.a_off, sp.a_dt, gid);
            double y = x;
            switch (sp.op) {
                case OP_NEG: y = -x; break;
                case OP_EXP: y = exp(x); break;
                case OP_LOG: y = log(x); break;
                case OP_SQRT: y = sqrt(x); break;
                case OP_RELU: y = x < 0.0 ? 0.0 : x; break;
                case OP_POSITIVE: y = x > 0.0 ? 1.0 : 0.0; break;
                case OP_TANH: y = tanh(x); break;
                case OP_SIGMOID: y = 1.0 / (1.0 + exp(-x)); break;
                case OP_ABS: y = fabs(x); break;
                case OP_SQUARE: y = x * x; break;
                case OP_ERF: y = erf(x); break;
                case OP_RSQRT: y = 1.0 / sqrt(x); break;
                case OP_SIN: y = sin(x); break;
                case OP_COS: y = cos(x); break;
                case OP_SIGN: y = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : (isnan(x) ? x : 0.0)); break;
                case OP_FLOOR: y = floor(x); break;
                case OP_CEIL: y = ceil(x); break;
                case OP_ROUND: y = round(x); break;
                case OP_GELU: y = 0.5 * x * (1.0 + erf(x * 0.70710678118654752440)); break;
                case OP_SILU: y = x / (1.0 + exp(-x)); break;
                case OP_SOFTPLUS: y = (x > 40.0) ? x : log1p(exp(x)); break;
                default: break;
            }
            store_f64_dt(buf_out, sp.out_off, sp.out_dt, gid, y);
            return;
        }
#endif
        if (as_int) {
            if (is_unsigned_dt(sp.a_dt) && is_unsigned_dt(sp.out_dt)) {
                ulong x = load_u64_dt(buf_a, sp.a_off, sp.a_dt, gid);
                ulong y = x;
                if (sp.op == OP_NEG) y = (ulong)(-(long)x);
                else if (sp.op == OP_SQUARE) y = x * x;
                else if (sp.op == OP_SIGN || sp.op == OP_POSITIVE) y = (x > 0UL) ? 1UL : 0UL;
                store_i64_dt(buf_out, sp.out_off, sp.out_dt, gid, (long)y);
            } else {
                long x = load_i64_dt(buf_a, sp.a_off, sp.a_dt, gid);
                long y = x;
                if (sp.op == OP_NEG) y = -x;
                else if (sp.op == OP_ABS) y = (x < 0L) ? -x : x;
                else if (sp.op == OP_RELU) y = (x > 0L) ? x : 0L;
                else if (sp.op == OP_POSITIVE) y = (x > 0L) ? 1L : 0L;
                else if (sp.op == OP_SQUARE) y = x * x;
                else if (sp.op == OP_SIGN) y = (x > 0L) ? 1L : ((x < 0L) ? -1L : 0L);
                store_i64_dt(buf_out, sp.out_off, sp.out_dt, gid, y);
            }
            return;
        }
        float x = load_f32_dt(buf_a, sp.a_off, sp.a_dt, gid);
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, apply_unary_f32(sp.op, x));
        return;
    }

    // Binary ops
    ulong ia = 0UL, ib = 0UL;
    strided_2(sp, gid, &ia, &ib);
    int is_cmp = sp.op >= OP_EQ && sp.op <= OP_GE;
    uint via = via_dt(sp.a_dt, sp.b_dt, is_cmp ? sp.b_dt : sp.out_dt);
#if HEME_CL_HAS_FP64
    if (via == VIA_F64) {
        double a = load_f64_dt(buf_a, sp.a_off, sp.a_dt, ia);
        double b = load_f64_dt(buf_b, sp.b_off, sp.b_dt, ib);
        double y = 0.0;
        switch (sp.op) {
            case OP_ADD: y = a + b; break;
            case OP_SUB: y = a - b; break;
            case OP_MUL: y = a * b; break;
            case OP_DIV: y = a / b; break;
            case OP_MAX: y = (isnan(a) || isnan(b)) ? (double)NAN : fmax(a, b); break;
            case OP_MIN: y = (isnan(a) || isnan(b)) ? (double)NAN : fmin(a, b); break;
            case OP_POW: y = pow(a, b); break;
            case OP_EQ: y = (a == b) ? 1.0 : 0.0; break;
            case OP_NE: y = (a != b) ? 1.0 : 0.0; break;
            case OP_LT: y = (a < b) ? 1.0 : 0.0; break;
            case OP_LE: y = (a <= b) ? 1.0 : 0.0; break;
            case OP_GT: y = (a > b) ? 1.0 : 0.0; break;
            case OP_GE: y = (a >= b) ? 1.0 : 0.0; break;
            default: break;
        }
        store_f64_dt(buf_out, sp.out_off, sp.out_dt, gid, y);
        return;
    }
#endif
    if (via == VIA_INT) {
        if (is_unsigned_dt(sp.a_dt) && is_unsigned_dt(sp.b_dt) && (is_cmp || is_unsigned_dt(sp.out_dt))) {
            ulong a = load_u64_dt(buf_a, sp.a_off, sp.a_dt, ia);
            ulong b = load_u64_dt(buf_b, sp.b_off, sp.b_dt, ib);
            ulong y = 0UL;
            switch (sp.op) {
                case OP_ADD: y = a + b; break;
                case OP_SUB: y = a - b; break;
                case OP_MUL: y = a * b; break;
                case OP_DIV: y = (b == 0UL) ? 0UL : (a / b); break;
                case OP_MAX: y = (a > b) ? a : b; break;
                case OP_MIN: y = (a < b) ? a : b; break;
                case OP_POW: y = 1UL; for (ulong e = b; e; e >>= 1, a *= a) if (e & 1UL) y *= a; break;
                case OP_EQ: y = (a == b) ? 1UL : 0UL; break;
                case OP_NE: y = (a != b) ? 1UL : 0UL; break;
                case OP_LT: y = (a < b) ? 1UL : 0UL; break;
                case OP_LE: y = (a <= b) ? 1UL : 0UL; break;
                case OP_GT: y = (a > b) ? 1UL : 0UL; break;
                case OP_GE: y = (a >= b) ? 1UL : 0UL; break;
                default: break;
            }
            store_i64_dt(buf_out, sp.out_off, sp.out_dt, gid, (long)y);
        } else {
            long a = load_i64_dt(buf_a, sp.a_off, sp.a_dt, ia);
            long b = load_i64_dt(buf_b, sp.b_off, sp.b_dt, ib);
            long y = 0L;
            switch (sp.op) {
                case OP_ADD: y = a + b; break;
                case OP_SUB: y = a - b; break;
                case OP_MUL: y = a * b; break;
                case OP_DIV: y = (b == 0L) ? 0L : (a / b); break;
                case OP_MAX: y = (a > b) ? a : b; break;
                case OP_MIN: y = (a < b) ? a : b; break;
                case OP_POW: y = b >= 0L; for (long e = b; e > 0L; e >>= 1, a *= a) if (e & 1L) y *= a; break;
                case OP_EQ: y = (a == b) ? 1L : 0L; break;
                case OP_NE: y = (a != b) ? 1L : 0L; break;
                case OP_LT: y = (a < b) ? 1L : 0L; break;
                case OP_LE: y = (a <= b) ? 1L : 0L; break;
                case OP_GT: y = (a > b) ? 1L : 0L; break;
                case OP_GE: y = (a >= b) ? 1L : 0L; break;
                default: break;
            }
            store_i64_dt(buf_out, sp.out_off, sp.out_dt, gid, y);
        }
        return;
    }
    float a = load_f32_dt(buf_a, sp.a_off, sp.a_dt, ia);
    float b = load_f32_dt(buf_b, sp.b_off, sp.b_dt, ib);
    store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, apply_binary_f32(sp.op, a, b));
}

// 16x16 local-memory tiled batched GEMM (with exact F64 / I64 / U64 paths).
__kernel void heme_gemm(
    __global const uchar *buf_a,
    __global const uchar *buf_b,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong M = sp.rows, N = sp.cols, K = sp.inner;
    ulong batch = get_global_id(2);
    ulong batches = sp.count / (M * N);
    if (batch >= batches) return;

    ulong a_batch = 0UL, b_batch = 0UL;
    if (sp.rank > 0u) {
        strided_2(sp, batch, &a_batch, &b_batch);
    }
    ulong a_base = a_batch * M * K;
    ulong b_base = b_batch * K * N;
    ulong o_base = batch * M * N;

    ulong row = get_group_id(1) * 16UL + get_local_id(1);
    ulong col = get_group_id(0) * 16UL + get_local_id(0);
    uint ly = get_local_id(1);
    uint lx = get_local_id(0);

#if HEME_CL_HAS_FP64
    if (sp.out_dt == DT_F64 || sp.a_dt == DT_F64 || sp.b_dt == DT_F64) {
        if (row < M && col < N) {
            double acc = 0.0;
            for (ulong k = 0UL; k < K; ++k) {
                acc = fma(load_f64_dt(buf_a, sp.a_off, sp.a_dt, a_base + row * K + k),
                          load_f64_dt(buf_b, sp.b_off, sp.b_dt, b_base + k * N + col), acc);
            }
            ulong out = o_base + row * N + col;
            if (sp.out_dt == DT_F64) ((__global double *)(buf_out + sp.out_off))[out] = acc;
            else store_f32_dt(buf_out, sp.out_off, sp.out_dt, out, (float)acc);
        }
        return;
    }
#endif
    if (is_int_dt(sp.out_dt) && is_int_dt(sp.a_dt) && is_int_dt(sp.b_dt)) {
        if (row < M && col < N) {
            if (is_unsigned_dt(sp.out_dt)) {
                ulong acc = 0UL;
                for (ulong k = 0UL; k < K; ++k) {
                    acc += load_u64_dt(buf_a, sp.a_off, sp.a_dt, a_base + row * K + k) *
                           load_u64_dt(buf_b, sp.b_off, sp.b_dt, b_base + k * N + col);
                }
                store_i64_dt(buf_out, sp.out_off, sp.out_dt, o_base + row * N + col, (long)acc);
            } else {
                long acc = 0L;
                for (ulong k = 0UL; k < K; ++k) {
                    acc += load_i64_dt(buf_a, sp.a_off, sp.a_dt, a_base + row * K + k) *
                           load_i64_dt(buf_b, sp.b_off, sp.b_dt, b_base + k * N + col);
                }
                store_i64_dt(buf_out, sp.out_off, sp.out_dt, o_base + row * N + col, acc);
            }
        }
        return;
    }

    __local float sA[16][17];
    __local float sB[16][17];
    float acc = 0.0f;
    // F64 matmuls ignore the math mode, also on a device without fp64.
    uint mm = (sp.out_dt == DT_F64 || sp.a_dt == DT_F64 || sp.b_dt == DT_F64) ? 0u : sp.math_mode;
    for (ulong k0 = 0UL; k0 < K; k0 += 16UL) {
        ulong ak = k0 + lx;
        ulong bk = k0 + ly;
        sA[ly][lx] = (row < M && ak < K)
            ? round_math_mode(load_f32_dt(buf_a, sp.a_off, sp.a_dt, a_base + row * K + ak), mm)
            : 0.0f;
        sB[ly][lx] = (bk < K && col < N)
            ? round_math_mode(load_f32_dt(buf_b, sp.b_off, sp.b_dt, b_base + bk * N + col), mm)
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < 16u; ++k) acc = fma(sA[ly][k], sB[k][lx], acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) {
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, o_base + row * N + col, acc);
    }
}

__kernel void heme_reduce(
    __global const uchar *buf_a,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong out_idx = get_global_id(0);
    if (out_idx >= sp.count) return;
    ulong cols = sp.cols, inner = sp.inner;
    ulong outer = out_idx / inner;
    ulong in_i = out_idx % inner;
    ulong base = outer * cols * inner + in_i;
    int is_arg = sp.op == OP_ARGMAX || sp.op == OP_ARGMIN;

#if HEME_CL_HAS_FP64
    if (via_dt(sp.a_dt, is_arg ? sp.a_dt : sp.out_dt, sp.a_dt) == VIA_F64) {
        if (sp.op == OP_SUM || sp.op == OP_MEAN) {
            double s = 0.0;
            for (ulong c = 0UL; c < cols; ++c) s += load_f64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
            store_f64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, (sp.op == OP_MEAN) ? (s / (double)cols) : s);
            return;
        }
        if (sp.op == OP_REDUCE_PROD) {
            double p = 1.0;
            for (ulong c = 0UL; c < cols; ++c) p *= load_f64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
            store_f64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, p);
            return;
        }
        double best = load_f64_dt(buf_a, sp.a_off, sp.a_dt, base);
        ulong best_i = 0UL;
        int is_max = (sp.op == OP_REDUCE_MAX || sp.op == OP_ARGMAX);
        for (ulong c = 1UL; c < cols; ++c) {
            double v = load_f64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
            if (!is_arg && isnan(v) && !isnan(best)) { best = v; best_i = c; }
            else if (!isnan(best) && ((is_max && v > best) || (!is_max && v < best))) { best = v; best_i = c; }
        }
        if (is_arg) store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, (long)best_i);
        else store_f64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, best);
        return;
    }
#endif
    if (is_int_dt(sp.a_dt) && (is_int_dt(sp.out_dt) || is_arg)) {
        if (is_unsigned_dt(sp.a_dt) && (is_arg || is_unsigned_dt(sp.out_dt))) {
            if (sp.op == OP_SUM || sp.op == OP_MEAN) {
                ulong s = 0UL;
                for (ulong c = 0UL; c < cols; ++c) s += load_u64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
                if (sp.op == OP_MEAN) store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, (long)(s / cols));
                else store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, (long)s);
                return;
            }
            if (sp.op == OP_REDUCE_PROD) {
                ulong p = 1UL;
                for (ulong c = 0UL; c < cols; ++c) p *= load_u64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
                store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, (long)p);
                return;
            }
            ulong best = load_u64_dt(buf_a, sp.a_off, sp.a_dt, base);
            ulong best_i = 0UL;
            int is_max = (sp.op == OP_REDUCE_MAX || sp.op == OP_ARGMAX);
            for (ulong c = 1UL; c < cols; ++c) {
                ulong v = load_u64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
                if ((is_max && v > best) || (!is_max && v < best)) { best = v; best_i = c; }
            }
            store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, (long)(is_arg ? best_i : best));
            return;
        } else {
            if (sp.op == OP_SUM || sp.op == OP_MEAN) {
                long s = 0L;
                for (ulong c = 0UL; c < cols; ++c) s += load_i64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
                if (sp.op == OP_MEAN) store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, s / (long)cols);
                else store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, s);
                return;
            }
            if (sp.op == OP_REDUCE_PROD) {
                long p = 1L;
                for (ulong c = 0UL; c < cols; ++c) p *= load_i64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
                store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, p);
                return;
            }
            long best = load_i64_dt(buf_a, sp.a_off, sp.a_dt, base);
            ulong best_i = 0UL;
            int is_max = (sp.op == OP_REDUCE_MAX || sp.op == OP_ARGMAX);
            for (ulong c = 1UL; c < cols; ++c) {
                long v = load_i64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
                if ((is_max && v > best) || (!is_max && v < best)) { best = v; best_i = c; }
            }
            store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, is_arg ? (long)best_i : best);
            return;
        }
    }

    if (sp.op == OP_SUM || sp.op == OP_MEAN) {
        float s = 0.0f;
        for (ulong c = 0UL; c < cols; ++c) s += load_f32_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, out_idx, (sp.op == OP_MEAN) ? (s / (float)cols) : s);
        return;
    }
    if (sp.op == OP_REDUCE_PROD) {
        float p = 1.0f;
        for (ulong c = 0UL; c < cols; ++c) p *= load_f32_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, out_idx, p);
        return;
    }
    float best = load_f32_dt(buf_a, sp.a_off, sp.a_dt, base);
    ulong best_i = 0UL;
    int is_max = (sp.op == OP_REDUCE_MAX || sp.op == OP_ARGMAX);
    for (ulong c = 1UL; c < cols; ++c) {
        float v = load_f32_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
        if (!is_arg && isnan(v) && !isnan(best)) { best = v; best_i = c; }
        else if (!isnan(best) && ((is_max && v > best) || (!is_max && v < best))) { best = v; best_i = c; }
    }
    if (is_arg) {
        store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_idx, (long)best_i);
    } else {
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, out_idx, best);
    }
}

__kernel void heme_log_softmax(
    __global const uchar *buf_a,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong row_id = get_global_id(0);
    ulong cols = sp.cols, inner = sp.inner;
    ulong num_rows = sp.count / cols;
    if (row_id >= num_rows) return;
    ulong outer = row_id / inner;
    ulong in_i = row_id % inner;
    ulong base = outer * cols * inner + in_i;

#if HEME_CL_HAS_FP64
    if (sp.a_dt == DT_F64 || sp.out_dt == DT_F64) {
        double top = -INFINITY, sum = 0.0;
        for (ulong c = 0UL; c < cols; ++c) top = fmax(top, load_f64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner));
        for (ulong c = 0UL; c < cols; ++c) sum += exp(load_f64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner) - top);
        double shift = top + log(sum);
        for (ulong c = 0UL; c < cols; ++c) {
            double v = load_f64_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
            store_f64_dt(buf_out, sp.out_off, sp.out_dt, base + c * inner, v - shift);
        }
        return;
    }
#endif
    float mx = -INFINITY;
    for (ulong c = 0UL; c < cols; ++c) {
        float v = load_f32_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
        mx = (isnan(v) || isnan(mx)) ? NAN : fmax(mx, v);
    }
    float se = 0.0f;
    for (ulong c = 0UL; c < cols; ++c) {
        float v = load_f32_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
        se += exp(v - mx);
    }
    float lse = mx + log(se);
    for (ulong c = 0UL; c < cols; ++c) {
        float v = load_f32_dt(buf_a, sp.a_off, sp.a_dt, base + c * inner);
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, base + c * inner, v - lse);
    }
}

__kernel void heme_structural(
    __global const uchar *buf_a,
    __global const uchar *buf_b,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong gid = get_global_id(0);
    if (gid >= sp.count) return;

    if (sp.op == OP_GATHER) {
        ulong rem = gid, src = 0UL;
        for (int d = (int)sp.rank - 1; d >= 0; --d) {
            ulong dim = sp.dims[d];
            ulong c = rem % dim;
            rem /= dim;
            src += c * sp.left[d];
        }
        copy_dt(buf_out, sp.out_off, sp.out_dt, gid, buf_a, sp.a_off, sp.a_dt, src);
        return;
    }
    if (sp.op == OP_SLICE) {
        ulong inner = sp.inner, cols = sp.cols;
        ulong in_dim = sp.left[0], start = sp.left[1], step = sp.left[2];
        ulong outer = gid / (cols * inner);
        ulong rem = gid % (cols * inner);
        ulong c = rem / inner, ii = rem % inner;
        ulong src = (outer * in_dim + start + c * step) * inner + ii;
        copy_dt(buf_out, sp.out_off, sp.out_dt, gid, buf_a, sp.a_off, sp.a_dt, src);
        return;
    }
    if (sp.op == OP_CONCAT) {
        ulong inner = sp.inner, a_len = sp.left[0], b_len = sp.left[1];
        ulong tot = a_len + b_len;
        ulong outer = gid / (tot * inner);
        ulong rem = gid % (tot * inner);
        ulong c = rem / inner, ii = rem % inner;
        uint via = via_dt(sp.out_dt, sp.a_dt, sp.b_dt);
        if (c < a_len) {
            copy_via_dt(buf_out, sp.out_off, sp.out_dt, gid,
                    buf_a, sp.a_off, sp.a_dt, (outer * a_len + c) * inner + ii, via);
        } else {
            copy_via_dt(buf_out, sp.out_off, sp.out_dt, gid,
                    buf_b, sp.b_off, sp.b_dt, (outer * b_len + (c - a_len)) * inner + ii, via);
        }
        return;
    }
    if (sp.op == OP_PAD) {
        ulong in_cols = sp.cols, inner = sp.inner;
        ulong before = sp.left[0], after = sp.left[1], mode = sp.left[2];
        ulong out_cols = in_cols + before + after;
        ulong outer = gid / (out_cols * inner);
        ulong rem = gid % (out_cols * inner);
        ulong oc = rem / inner, ii = rem % inner;
        ulong ic = oc - before;
        if (oc < before || oc >= before + in_cols) {
            if (mode == 0UL) {
                float fill = as_float((uint)(sp.flags & 0xffffffffUL));
                if (is_int_dt(sp.a_dt) && is_int_dt(sp.out_dt)) fill = trunc(fill); // 0.5 is false
                store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, fill);
                return;
            }
            if (mode == 1UL) ic = (oc < before) ? (before - oc) : (2UL * in_cols - 2UL - (oc - before));
            else ic = (oc < before) ? 0UL : (in_cols - 1UL);
        }
        copy_dt(buf_out, sp.out_off, sp.out_dt, gid,
                buf_a, sp.a_off, sp.a_dt, (outer * in_cols + ic) * inner + ii);
        return;
    }
    if (sp.op == OP_UNFOLD) {
        ulong H = sp.dims[1], W = sp.dims[2], C = sp.dims[3];
        ulong kh = sp.left[0], kw = sp.left[1], sh = sp.left[2], ph = sp.left[3];
        int has_ext = (sp.left[4] | sp.left[5] | sp.left[6] | sp.left[7]) != 0UL;
        ulong sw = has_ext ? (sp.left[4] ? sp.left[4] : sh) : sh;
        ulong pw = has_ext ? sp.left[5] : ph;
        ulong dh = has_ext ? (sp.left[6] ? sp.left[6] : 1UL) : 1UL;
        ulong dw = has_ext ? (sp.left[7] ? sp.left[7] : 1UL) : 1UL;
        ulong oh = sp.rows, ow = sp.cols;
        ulong K = kh * kw * C;
        ulong m = gid / K, k = gid % K;
        ulong b = m / (oh * ow), rem = m % (oh * ow);
        ulong oy = rem / ow, ox = rem % ow;
        ulong ky = k / (kw * C), remk = k % (kw * C);
        ulong kx = remk / C, ch = remk % C;
        long iy = (long)(oy * sh + ky * dh) - (long)ph;
        long ix = (long)(ox * sw + kx * dw) - (long)pw;
        if (iy >= 0L && iy < (long)H && ix >= 0L && ix < (long)W) {
            copy_dt(buf_out, sp.out_off, sp.out_dt, gid,
                    buf_a, sp.a_off, sp.a_dt, ((b * H + (ulong)iy) * W + (ulong)ix) * C + ch);
        } else {
            store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, 0.0f);
        }
        return;
    }
    if (sp.op == OP_FOLD) {
        ulong H = sp.dims[1], W = sp.dims[2], C = sp.dims[3];
        ulong kh = sp.left[0], kw = sp.left[1], sh = sp.left[2], ph = sp.left[3];
        int has_ext = (sp.left[4] | sp.left[5] | sp.left[6] | sp.left[7]) != 0UL;
        ulong sw = has_ext ? (sp.left[4] ? sp.left[4] : sh) : sh;
        ulong pw = has_ext ? sp.left[5] : ph;
        ulong dh = has_ext ? (sp.left[6] ? sp.left[6] : 1UL) : 1UL;
        ulong dw = has_ext ? (sp.left[7] ? sp.left[7] : 1UL) : 1UL;
        ulong oh = sp.rows, ow = sp.cols;
        ulong K = kh * kw * C;
        ulong tmp = gid;
        ulong ch = tmp % C; tmp /= C;
        ulong ix = tmp % W; tmp /= W;
        ulong iy = tmp % H; ulong b = tmp / H;
        uint via = via_dt(sp.a_dt, sp.out_dt, sp.out_dt);
        ClSum acc = {0};
        for (ulong ky = kh; ky-- > 0UL;) { // the order of the other backends
            long num_y = (long)iy + (long)ph - (long)(ky * dh);
            if (num_y < 0L || (ulong)num_y % sh != 0UL) continue;
            ulong oy = (ulong)num_y / sh;
            if (oy >= oh) continue;
            for (ulong kx = kw; kx-- > 0UL;) {
                long num_x = (long)ix + (long)pw - (long)(kx * dw);
                if (num_x < 0L || (ulong)num_x % sw != 0UL) continue;
                ulong ox = (ulong)num_x / sw;
                if (ox >= ow) continue;
                ulong m = (b * oh + oy) * ow + ox;
                ulong k = (ky * kw + kx) * C + ch;
                sum_add(&acc, via, buf_a, sp.a_off, sp.a_dt, m * K + k);
            }
        }
        sum_store(&acc, via, buf_out, sp.out_off, sp.out_dt, gid);
    }
}

// An integer that orders values of any type exactly, best first. NaN is 0, the worst.
inline ulong topk_key(__global const uchar *in, ulong off, uint dt, ulong idx, int largest) {
    ulong key;
    if (is_int_dt(dt)) {
        key = load_u64_dt(in, off, dt, idx) ^ (is_unsigned_dt(dt) ? 0UL : 1UL << 63);
    } else {
        int is_f64 = (dt == DT_F64);
        ulong bits = is_f64 ? load_u64_dt(in, off, DT_U64, idx)
                            : (ulong)as_uint(load_f32_dt(in, off, dt, idx)) << 32;
        if ((bits & ~(1UL << 63)) > (is_f64 ? 0x7ff0000000000000UL : 0x7f80000000000000UL)) return 0UL;
        if (bits == 1UL << 63) bits = 0UL; // -0 equals 0
        key = (bits >> 63) ? ~bits : (bits | 1UL << 63);
    }
    return largest ? key : ~key;
}

inline int topk_better(ulong ka, ulong ia, ulong kb, ulong ib) {
    return ka != kb ? ka > kb : ia < ib;
}

// The reference sums integers mixed with floats in F64.
inline uint index_add_via(uint a, uint c, uint out) {
    uint via = via_dt(a, c, out);
#if HEME_CL_HAS_FP64
    if (via == VIA_F32 && (is_int_dt(a) || is_int_dt(c) || is_int_dt(out))) via = VIA_F64;
#endif
    return via;
}

// An index, or -1 if the operand is not a whole number.
inline long load_index(__global const uchar *in, ulong off, uint dt, ulong i) {
    if (is_int_dt(dt)) return load_i64_dt(in, off, dt, i);
    if (dt == DT_F64) {
        ulong bits = load_u64_dt(in, off, DT_U64, i);
        long n = f64_bits_to_int(bits, 0);
        return int_to_f64_bits((ulong)n, 0) == bits || bits == 1UL << 63 ? n : -1L; // or -0
    }
    float v = load_f32_dt(in, off, dt, i);
    return v >= 0.0f && v < 0x1p53f && v == floor(v) ? (long)v : -1L;
}

// Whether that index is d. The add loops test every index for every output element.
inline int index_is(__global const uchar *in, ulong off, uint dt, ulong i, ulong d) {
    if (is_int_dt(dt)) return load_i64_dt(in, off, dt, i) == (long)d;
    if (dt == DT_F64) {
        ulong bits = load_u64_dt(in, off, DT_U64, i);
        return d == 0UL ? (bits << 1) == 0UL : bits == int_to_f64_bits(d, 1);
    }
    float f = (float)d;
    return load_f32_dt(in, off, dt, i) == f && (ulong)f == d;
}

__kernel void heme_indexing(
    __global const uchar *buf_a,
    __global const uchar *buf_b,
    __global const uchar *buf_c,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong gid = get_global_id(0);
    if (sp.op == OP_TOPK_INDICES) {
        ulong cols = sp.cols, inner = sp.inner, K = sp.left[0];
        ulong num_rows = sp.rows * inner;
        if (gid >= num_rows) return;
        int largest = (sp.flags != 0UL);
        ulong outer = gid / inner, ii = gid % inner;
        ulong in_base = outer * cols * inner + ii;
        ulong out_base = outer * K * inner + ii;
        ulong prev = 0UL;
        ulong prev_idx = 0UL;
        int have_prev = 0;
        for (ulong k = 0UL; k < K; ++k) {
            ulong best = 0UL;
            ulong best_i = cols;
            for (ulong c = 0UL; c < cols; ++c) {
                ulong v = topk_key(buf_a, sp.a_off, sp.a_dt, in_base + c * inner, largest);
                if (have_prev && !topk_better(prev, prev_idx, v, c)) continue;
                if (best_i == cols || topk_better(v, c, best, best_i)) {
                    best = v;
                    best_i = c;
                }
            }
            prev = best;
            prev_idx = best_i;
            have_prev = 1;
            store_i64_dt(buf_out, sp.out_off, sp.out_dt, out_base + k * inner, (long)best_i);
        }
        return;
    }
    if (gid >= sp.count) return;
    if (sp.op == OP_GATHER_AXIS) {
        ulong inner = sp.inner, in_dim = sp.left[0], out_dim = sp.cols;
        ulong outer = gid / (out_dim * inner);
        ulong rem = gid % (out_dim * inner);
        ulong ii = rem % inner;
        long idx_v = load_index(buf_b, sp.b_off, sp.b_dt, gid);
        if (idx_v >= 0L && (ulong)idx_v < in_dim) {
            copy_dt(buf_out, sp.out_off, sp.out_dt, gid,
                    buf_a, sp.a_off, sp.a_dt, (outer * in_dim + (ulong)idx_v) * inner + ii);
        } else {
            store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, 0.0f);
        }
        return;
    }
    if (sp.op == OP_INDEX_SELECT) {
        ulong inner = sp.inner, in_dim = sp.left[0], idx_len = sp.cols;
        ulong outer = gid / (idx_len * inner);
        ulong rem = gid % (idx_len * inner);
        ulong c = rem / inner, ii = rem % inner;
        long idx_v = load_index(buf_b, sp.b_off, sp.b_dt, c);
        if (idx_v >= 0L && (ulong)idx_v < in_dim) {
            copy_dt(buf_out, sp.out_off, sp.out_dt, gid,
                    buf_a, sp.a_off, sp.a_dt, (outer * in_dim + (ulong)idx_v) * inner + ii);
        } else {
            store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, 0.0f);
        }
        return;
    }
    if (sp.op == OP_SCATTER_ADD) {
        // Pull-style scatter_add (atomic-free across all dtypes!)
        ulong inner = sp.inner, dst_dim = sp.left[0], src_dim = sp.cols;
        ulong outer = gid / (dst_dim * inner);
        ulong rem = gid % (dst_dim * inner);
        ulong d = rem / inner, ii = rem % inner;
        uint via = index_add_via(sp.a_dt, sp.c_dt, sp.out_dt);
        ClSum acc = {0};
        sum_add(&acc, via, buf_a, sp.a_off, sp.a_dt, gid);
        for (ulong s = 0UL; s < src_dim; ++s) {
            ulong sidx = (outer * src_dim + s) * inner + ii;
            if (index_is(buf_b, sp.b_off, sp.b_dt, sidx, d)) sum_add(&acc, via, buf_c, sp.c_off, sp.c_dt, sidx);
        }
        sum_store(&acc, via, buf_out, sp.out_off, sp.out_dt, gid);
        return;
    }
    if (sp.op == OP_INDEX_ADD) {
        ulong inner = sp.inner, dst_dim = sp.left[0], idx_len = sp.cols;
        ulong outer = gid / (dst_dim * inner);
        ulong rem = gid % (dst_dim * inner);
        ulong d = rem / inner, ii = rem % inner;
        uint via = index_add_via(sp.a_dt, sp.c_dt, sp.out_dt);
        ClSum acc = {0};
        sum_add(&acc, via, buf_a, sp.a_off, sp.a_dt, gid);
        for (ulong s = 0UL; s < idx_len; ++s) {
            if (index_is(buf_b, sp.b_off, sp.b_dt, s, d)) {
                sum_add(&acc, via, buf_c, sp.c_off, sp.c_dt, (outer * idx_len + s) * inner + ii);
            }
        }
        sum_store(&acc, via, buf_out, sp.out_off, sp.out_dt, gid);
    }
}

__constant float kNf4Lut[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

__kernel void heme_cast(
    __global const uchar *buf_a,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong gid = get_global_id(0);
    if (gid >= sp.count) return;
    if (sp.a_dt == DT_Q4_0) {
        ulong blk = gid >> 5, off = gid & 31UL;
        __global const uchar *bp = buf_a + sp.a_off + blk * 18UL;
        ushort sh = (ushort)bp[0] | ((ushort)bp[1] << 8);
        float sc = heme_f16_to_f32(sh);
        uchar packed = bp[2UL + (off & 15UL)];
        int nib = (off < 16UL) ? (int)(packed & 0x0fu) : (int)(packed >> 4);
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, (float)(nib - 8) * sc);
        return;
    }
    if (sp.a_dt == DT_Q4_NF4) {
        ulong blk = gid >> 5, off = gid & 31UL;
        __global const uchar *bp = buf_a + sp.a_off + blk * 18UL;
        ushort sh = (ushort)bp[0] | ((ushort)bp[1] << 8);
        float sc = heme_f16_to_f32(sh);
        uchar packed = bp[2UL + (off >> 1)];
        uint nib = (off & 1UL) ? (uint)(packed >> 4) : (uint)(packed & 0x0fu);
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, kNf4Lut[nib] * sc);
        return;
    }
    if (sp.a_dt == DT_Q8_0) {
        ulong blk = gid >> 5, off = gid & 31UL;
        __global const uchar *bp = buf_a + sp.a_off + blk * 34UL;
        ushort sh = (ushort)bp[0] | ((ushort)bp[1] << 8);
        float sc = heme_f16_to_f32(sh);
        char q = (char)bp[2UL + off];
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, (float)q * sc);
        return;
    }
    copy_dt(buf_out, sp.out_off, sp.out_dt, gid, buf_a, sp.a_off, sp.a_dt, gid);
}

__kernel void heme_qmatmul(
    __global const uchar *buf_a,
    __global const uchar *buf_b,
    __global const uchar *buf_c,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong gid = get_global_id(0);
    ulong M = sp.rows, N = sp.cols, K = sp.inner;
    if (gid >= M * N) return;
    ulong m = gid / N, n = gid % N;
    uint qk = (uint)sp.flags;
    float acc = 0.0f;
    if (qk == QUANT_Q4_0) {
        ulong nb = K >> 5;
        for (ulong bi = 0UL; bi < nb; ++bi) {
            __global const uchar *bp = buf_b + sp.b_off + (n * nb + bi) * 18UL;
            float sc = heme_f16_to_f32((ushort)bp[0] | ((ushort)bp[1] << 8));
            float bacc = 0.0f;
            for (ulong j = 0UL; j < 16UL; ++j) {
                uchar pk = bp[2UL + j];
                float a0 = load_f32_dt(buf_a, sp.a_off, sp.a_dt, m * K + bi * 32UL + j);
                float a1 = load_f32_dt(buf_a, sp.a_off, sp.a_dt, m * K + bi * 32UL + 16UL + j);
                bacc = fma(a0, (float)((int)(pk & 0x0fu) - 8), fma(a1, (float)((int)(pk >> 4) - 8), bacc));
            }
            acc = fma(bacc, sc, acc);
        }
    } else if (qk == QUANT_Q8_0) {
        ulong nb = K >> 5;
        for (ulong bi = 0UL; bi < nb; ++bi) {
            __global const uchar *bp = buf_b + sp.b_off + (n * nb + bi) * 34UL;
            float sc = heme_f16_to_f32((ushort)bp[0] | ((ushort)bp[1] << 8));
            float bacc = 0.0f;
            for (ulong j = 0UL; j < 32UL; ++j) {
                float a = load_f32_dt(buf_a, sp.a_off, sp.a_dt, m * K + bi * 32UL + j);
                bacc = fma(a, (float)((char)bp[2UL + j]), bacc);
            }
            acc = fma(bacc, sc, acc);
        }
    } else if (qk == QUANT_W4A16_NF4) {
        ulong nb = K >> 5;
        for (ulong bi = 0UL; bi < nb; ++bi) {
            __global const uchar *bp = buf_b + sp.b_off + (n * nb + bi) * 18UL;
            float sc = heme_f16_to_f32((ushort)bp[0] | ((ushort)bp[1] << 8));
            float bacc = 0.0f;
            for (ulong j = 0UL; j < 16UL; ++j) {
                uchar pk = bp[2UL + j];
                float a0 = load_f32_dt(buf_a, sp.a_off, sp.a_dt, m * K + bi * 32UL + (j << 1));
                float a1 = load_f32_dt(buf_a, sp.a_off, sp.a_dt, m * K + bi * 32UL + (j << 1) + 1UL);
                bacc = fma(a0, kNf4Lut[pk & 0x0fu], fma(a1, kNf4Lut[pk >> 4], bacc));
            }
            acc = fma(bacc, sc, acc);
        }
    } else if (qk == QUANT_W4A16_INT4) {
        ulong gs = sp.left[0] ? sp.left[0] : K;
        ulong ng = K / gs;
        ulong k2 = K >> 1;
        for (ulong g = 0UL; g < ng; ++g) {
            float sc = load_f32_dt(buf_c, sp.c_off, sp.c_dt, n * ng + g);
            float gacc = 0.0f;
            for (ulong j = 0UL; j < gs; ++j) {
                ulong k = g * gs + j;
                uchar pk = (buf_b + sp.b_off)[n * k2 + (k >> 1)];
                int nib = (k & 1UL) ? (int)(pk >> 4) : (int)(pk & 0x0fu);
                float a = load_f32_dt(buf_a, sp.a_off, sp.a_dt, m * K + k);
                gacc = fma(a, (float)(nib - 8), gacc);
            }
            acc = fma(gacc, sc, acc);
        }
    } else if (qk == QUANT_W8A8) {
        __global const char *qa = (__global const char *)(buf_a + sp.a_off);
        __global const char *qw = (__global const char *)(buf_b + sp.b_off);
        int iacc = 0;
        for (ulong k = 0UL; k < K; ++k) iacc += (int)qa[m * K + k] * (int)qw[n * K + k];
        float sa = (sp.aux == 1u) ? load_f32_dt(buf_c, sp.c_off, sp.c_dt, 0UL)
                                  : load_f32_dt(buf_c, sp.c_off, sp.c_dt, m);
        float sw = (sp.aux == 1u) ? load_f32_dt(buf_c, sp.c_off, sp.c_dt, 1UL)
                                  : load_f32_dt(buf_c, sp.c_off, sp.c_dt, M + n);
        acc = (float)iacc * sa * sw;
    }
    store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, acc);
}

__kernel void heme_conv3d(
    __global const uchar *buf_a,
    __global const uchar *buf_b,
    __global const uchar *buf_c,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong gid = get_global_id(0);
    if (gid >= sp.count) return;
    ulong D = sp.dims[1], H = sp.dims[2], W = sp.dims[3], C_in = sp.dims[4];
    ulong oD = sp.dims[5], oH = sp.dims[6], oW = sp.dims[7], C_out = sp.dims[8];
    ulong kD = sp.left[0], kH = sp.left[1], kW = sp.left[2];
    ulong sd = sp.left[3], sh = sp.left[4], sw = sp.left[5];
    ulong pd = sp.left[6], ph = sp.left[7], pw = sp.left[8];
    ulong dd = sp.left[9], dh = sp.left[10], dw = sp.left[11];
    ulong groups = sp.left[12] ? sp.left[12] : 1UL;
    ulong c_in_g = C_in / groups, c_out_g = C_out / groups;

    ulong oc = gid % C_out;
    ulong m = gid / C_out;
    ulong ox = m % oW; m /= oW;
    ulong oy = m % oH; m /= oH;
    ulong oz = m % oD; ulong bn = m / oD;
    ulong grp = oc / c_out_g;

    float acc = (sp.flags != 0UL) ? load_f32_dt(buf_c, sp.c_off, sp.c_dt, oc) : 0.0f;
    for (ulong kd = 0UL; kd < kD; ++kd) {
        long iz = (long)(oz * sd + kd * dd) - (long)pd;
        if (iz < 0L || iz >= (long)D) continue;
        for (ulong kh = 0UL; kh < kH; ++kh) {
            long iy = (long)(oy * sh + kh * dh) - (long)ph;
            if (iy < 0L || iy >= (long)H) continue;
            for (ulong kw = 0UL; kw < kW; ++kw) {
                long ix = (long)(ox * sw + kw * dw) - (long)pw;
                if (ix < 0L || ix >= (long)W) continue;
                ulong x_base = (((bn * D + (ulong)iz) * H + (ulong)iy) * W + (ulong)ix) * C_in + grp * c_in_g;
                ulong w_base = (((kd * kH + kh) * kW + kw) * c_in_g) * C_out + oc;
                for (ulong ci = 0UL; ci < c_in_g; ++ci) {
                    float xv = load_f32_dt(buf_a, sp.a_off, sp.a_dt, x_base + ci);
                    float wv = load_f32_dt(buf_b, sp.b_off, sp.b_dt, w_base + ci * C_out);
                    acc = fma(xv, wv, acc);
                }
            }
        }
    }
    store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, acc);
}

__kernel void heme_grouped_gemm(
    __global const uchar *buf_a,
    __global const uchar *buf_b,
    __global const uchar *buf_c,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong gid = get_global_id(0);
    ulong T = sp.rows, N = sp.cols, K = sp.inner, E = sp.dims[0];
    if (gid >= T * N) return;
    ulong t = gid / N, n = gid % N;
    int trans_b = (sp.flags != 0UL);
    ulong ex = E;
    for (ulong e = 0UL; e < E; ++e) {
        long lo = load_i64_dt(buf_c, sp.c_off, sp.c_dt, e);
        long hi = load_i64_dt(buf_c, sp.c_off, sp.c_dt, e + 1UL);
        if ((long)t >= lo && (long)t < hi) { ex = e; break; }
    }
    float acc = 0.0f;
    if (ex < E) {
        ulong w_base = ex * K * N;
        for (ulong k = 0UL; k < K; ++k) {
            float xv = load_f32_dt(buf_a, sp.a_off, sp.a_dt, t * K + k);
            float wv = trans_b
                ? load_f32_dt(buf_b, sp.b_off, sp.b_dt, w_base + n * K + k)
                : load_f32_dt(buf_b, sp.b_off, sp.b_dt, w_base + k * N + n);
            acc = fma(xv, wv, acc);
        }
    }
    store_f32_dt(buf_out, sp.out_off, sp.out_dt, gid, acc);
}

__kernel void heme_paged_attn(
    __global const uchar *buf_q,
    __global const uchar *buf_kv,
    __global const uchar *buf_meta,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong row = get_global_id(0); // seq * Hq + h
    ulong S = sp.dims[0], Hq = sp.dims[1], Hkv = sp.dims[2], Dh = sp.dims[3];
    ulong num_blks = sp.dims[4], blk_sz = sp.dims[5], max_blks = sp.dims[6], win = sp.dims[7];
    if (row >= S * Hq) return;
    ulong s = row / Hq, h = row % Hq;
    ulong h_kv = h / (Hq / Hkv);
    float scale = as_float((uint)(sp.flags & 0xffffffffUL));
    if (scale == 0.0f) scale = rsqrt((float)Dh);

    long ctx_len = load_i64_dt(buf_meta, sp.c_off, sp.c_dt, s);
    ulong q_off = row * Dh;
    if (ctx_len <= 0L) {
        for (ulong d = 0UL; d < Dh; ++d) store_f32_dt(buf_out, sp.out_off, sp.out_dt, q_off + d, 0.0f);
        return;
    }
    ulong start_tok = (win > 0UL && (ulong)ctx_len > win) ? ((ulong)ctx_len - win) : 0UL;
    ulong kv_plane = Hkv * blk_sz * Dh; // each block holds its keys, then its values

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[256];
    for (ulong d = 0UL; d < Dh; ++d) acc[d] = 0.0f;

    for (ulong tok = start_tok; tok < (ulong)ctx_len; ++tok) {
        ulong lb = tok / blk_sz, bo = tok % blk_sz;
        if (lb >= max_blks) continue;
        long pb = load_i64_dt(buf_meta, sp.c_off, sp.c_dt, S + s * max_blks + lb);
        if (pb < 0L || (ulong)pb >= num_blks) continue;
        ulong k_off = (ulong)pb * 2UL * kv_plane + (h_kv * blk_sz + bo) * Dh;
        ulong v_off = kv_plane + k_off;
        float dot = 0.0f;
        for (ulong d = 0UL; d < Dh; ++d) {
            dot = fma(load_f32_dt(buf_q, sp.a_off, sp.a_dt, q_off + d),
                      load_f32_dt(buf_kv, sp.b_off, sp.b_dt, k_off + d), dot);
        }
        float sc = dot * scale;
        float m_new = fmax(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = (sc == -INFINITY) ? 0.0f : exp(sc - m_new);
        l_i = l_i * alpha + p;
        for (ulong d = 0UL; d < Dh; ++d) {
            acc[d] = fma(p, load_f32_dt(buf_kv, sp.b_off, sp.b_dt, v_off + d), acc[d] * alpha);
        }
        m_i = m_new;
    }
    float inv_l = 1.0f / l_i;
    for (ulong d = 0UL; d < Dh; ++d) {
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, q_off + d, acc[d] * inv_l);
    }
}

inline float cl_philox_uniform(ulong seed, ulong subseq, ulong index) {
    uint c0 = (uint)(index & 0xffffffffUL);
    uint c1 = (uint)(index >> 32) ^ (uint)(subseq & 0xffffffffUL);
    uint k0 = (uint)(seed & 0xffffffffUL);
    uint k1 = (uint)(seed >> 32) ^ (uint)(subseq >> 32);
    for (int round = 0; round < 10; ++round) {
        ulong prod = (ulong)0xD256D193u * (ulong)c0;
        uint hi = (uint)(prod >> 32);
        uint lo = (uint)(prod & 0xffffffffUL);
        c0 = hi ^ k0 ^ c1;
        c1 = lo;
        k0 += 0x9E3779B9u;
    }
    return (float)((c0 ^ k1) >> 8) * 5.9604644775390625e-8f;
}

__kernel void heme_flash_attn_varlen(
    __global const uchar *buf_q,
    __global const uchar *buf_kv,
    __global const uchar *buf_cu,
    __global uchar *buf_out,
    const ClOpSpec sp) {
    ulong row = get_global_id(0); // tok_q * Hq + h
    ulong num_seqs = sp.dims[0], Hq = sp.dims[2], Hkv = sp.dims[3], Dh = sp.dims[4];
    ulong total_q = sp.dims[5], total_k = sp.dims[6], win = sp.dims[7];
    int causal = (((sp.flags >> 32) & 1UL) != 0UL);
    if (row >= total_q * Hq) return;
    ulong tq_g = row / Hq, h = row % Hq;
    ulong h_kv = h / (Hq / Hkv);
    uint scale_bits = (uint)(sp.flags & 0xffffffffUL);
    float scale = (scale_bits != 0u) ? as_float(scale_bits) : rsqrt((float)Dh);
    float dropout_p = as_float((uint)(sp.left[0] & 0xffffffffUL));
    ulong dropout_seed = sp.left[1];
    float drop_scale = (dropout_p > 0.0f && dropout_p < 1.0f) ? (1.0f / (1.0f - dropout_p)) : 1.0f;

    ulong q_lo = 0UL, q_hi = 0UL, k_lo = 0UL, k_hi = 0UL, seq_id = 0UL;
    int found = 0;
    for (ulong s = 0UL; s < num_seqs; ++s) {
        long ql = load_i64_dt(buf_cu, sp.c_off, sp.c_dt, s);
        long qh = load_i64_dt(buf_cu, sp.c_off, sp.c_dt, s + 1UL);
        if ((long)tq_g >= ql && (long)tq_g < qh) {
            seq_id = s;
            q_lo = (ulong)ql; q_hi = (ulong)qh;
            k_lo = (ulong)load_i64_dt(buf_cu, sp.c_off, sp.c_dt, (num_seqs + 1UL) + s);
            k_hi = (ulong)load_i64_dt(buf_cu, sp.c_off, sp.c_dt, (num_seqs + 1UL) + s + 1UL);
            found = 1;
            break;
        }
    }
    ulong q_off = row * Dh;
    if (!found || k_hi <= k_lo) {
        for (ulong d = 0UL; d < Dh; ++d) store_f32_dt(buf_out, sp.out_off, sp.out_dt, q_off + d, 0.0f);
        return;
    }
    ulong seq_q = q_hi - q_lo, seq_k = k_hi - k_lo;
    ulong local_q = tq_g - q_lo;
    ulong q_pos = local_q + (seq_k >= seq_q ? (seq_k - seq_q) : 0UL);
    ulong kv_plane = total_k * Hkv * Dh;
    ulong subseq = seq_id * Hq + h;

    float m_i = -INFINITY, l_i = 0.0f;
    float acc[256];
    for (ulong d = 0UL; d < Dh; ++d) acc[d] = 0.0f;

    for (ulong lk = 0UL; lk < seq_k; ++lk) {
        if (causal && lk > q_pos) break;
        if (win > 0UL) {
            if (lk + win <= q_pos) continue;
            if (!causal && q_pos + win <= lk) continue;
        }
        ulong tk_g = k_lo + lk;
        ulong k_off = (tk_g * Hkv + h_kv) * Dh;
        ulong v_off = kv_plane + k_off;
        float dot = 0.0f;
        for (ulong d = 0UL; d < Dh; ++d) {
            dot = fma(load_f32_dt(buf_q, sp.a_off, sp.a_dt, q_off + d),
                      load_f32_dt(buf_kv, sp.b_off, sp.b_dt, k_off + d), dot);
        }
        float sc = dot * scale;
        float m_new = fmax(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = (sc == -INFINITY) ? 0.0f : exp(sc - m_new);
        l_i = l_i * alpha + p;
        float w = p;
        if (dropout_p > 0.0f) {
            float u = cl_philox_uniform(dropout_seed, subseq, local_q * seq_k + lk);
            w = (u < dropout_p) ? 0.0f : (p * drop_scale);
        }
        for (ulong d = 0UL; d < Dh; ++d) {
            float v = (w == 0.0f) ? 0.0f : load_f32_dt(buf_kv, sp.b_off, sp.b_dt, v_off + d);
            acc[d] = fma(w, v, acc[d] * alpha);
        }
        m_i = m_new;
    }
    for (ulong d = 0UL; d < Dh; ++d) {
        store_f32_dt(buf_out, sp.out_off, sp.out_dt, q_off + d, isinf(m_i) ? 0.0f : (acc[d] / l_i));
    }
}

__kernel void heme_validate(
    __global const uchar *buf_a,
    volatile __global uint *invalid_flag,
    __global float *loss_out,
    const ClOpSpec sp) {
    ulong gid = get_global_id(0);
    if (gid >= sp.count) return;
    int fin = 1;
    float v = 0.0f;
    if (sp.a_dt == DT_F64) {
        ulong bits = ((__global const ulong *)(buf_a + sp.a_off))[gid];
        fin = (((bits >> 52) & 0x7ffUL) != 0x7ffUL);
        if (sp.aux != 0u && gid == 0UL) v = load_f32_dt(buf_a, sp.a_off, sp.a_dt, gid);
    } else {
        v = load_f32_dt(buf_a, sp.a_off, sp.a_dt, gid);
        fin = isfinite(v);
    }
    if (!fin) {
        atomic_or(invalid_flag, 1u);
    }
    if (sp.aux != 0u && gid == 0UL) {
        loss_out[0] = v;
    }
}
)HEME_CL_END";
