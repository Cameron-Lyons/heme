// Shared GLSL 450 constants, 64-bit lo/hi spec layout, ABI v4 dtype bit conversions,
// DS compensated arithmetic, and IEEE-safe scalar math for Heme's Vulkan 1.1 compute backend
// (pure 32-bit uint/int/float — zero optional GPU extensions or features required).

const uint WG_SIZE = 256u;

// Real subgroup size and position in the workgroup, for shaders that reduce over 32 lanes.
// gl_SubgroupSize is only what the device reports: Intel says 32 and may run 16. How
// gl_LocalInvocationID is split into subgroups is up to the driver.
#define HEME_SG_SIZE (WG_SIZE / gl_NumSubgroups)
#define HEME_SG_TID (gl_SubgroupID * HEME_SG_SIZE + gl_SubgroupInvocationID)

// Opcodes mirroring HemeOp in cuda/api.h.
const uint OP_COPY          = 1u;
const uint OP_GATHER        = 2u;
const uint OP_UNFOLD        = 3u;
const uint OP_FOLD          = 4u;
const uint OP_SLICE         = 5u;
const uint OP_CONCAT        = 6u;
const uint OP_PAD           = 7u;
const uint OP_SELECT        = 8u;
const uint OP_RAND_UNIFORM  = 9u;

const uint OP_NEG           = 10u;
const uint OP_SQUARE        = 11u;
const uint OP_SQRT          = 12u;
const uint OP_EXP           = 13u;
const uint OP_LOG           = 14u;
const uint OP_TANH          = 15u;
const uint OP_SIGMOID       = 16u;
const uint OP_SOFTPLUS      = 17u;
const uint OP_RELU          = 18u;
const uint OP_POSITIVE      = 19u;

const uint OP_ADD           = 20u;
const uint OP_SUB           = 21u;
const uint OP_MUL           = 22u;
const uint OP_DIV           = 23u;

const uint OP_SUM           = 30u;
const uint OP_MEAN          = 31u;

const uint OP_ABS           = 40u;
const uint OP_SIGN          = 41u;
const uint OP_SIN           = 42u;
const uint OP_COS           = 43u;
const uint OP_ERF           = 44u;
const uint OP_RSQRT         = 45u;
const uint OP_FLOOR         = 46u;
const uint OP_CEIL          = 47u;
const uint OP_ROUND         = 48u;
const uint OP_SILU          = 49u;
const uint OP_GELU          = 50u;

const uint OP_POW           = 60u;
const uint OP_MIN           = 61u;
const uint OP_MAX           = 62u;
const uint OP_EQ            = 63u;
const uint OP_NE            = 64u;
const uint OP_LT            = 65u;
const uint OP_LE            = 66u;
const uint OP_GT            = 67u;
const uint OP_GE            = 68u;

const uint OP_REDUCE_MAX    = 70u;
const uint OP_REDUCE_MIN    = 71u;
const uint OP_REDUCE_PROD   = 72u;
const uint OP_ARGMAX        = 73u;
const uint OP_ARGMIN        = 74u;

const uint OP_GATHER_AXIS   = 80u;
const uint OP_SCATTER_ADD   = 81u;
const uint OP_INDEX_SELECT  = 82u;
const uint OP_INDEX_ADD     = 83u;
const uint OP_TOPK_INDICES  = 84u;

const uint OP_CAST          = 90u;
const uint OP_QMATMUL       = 91u;
const uint OP_CONV3D        = 92u;
const uint OP_GROUPED_GEMM  = 93u;
const uint OP_PAGED_ATTN    = 94u;
const uint OP_FLASH_ATTN_VARLEN = 96u;
const uint OP_EXACT_INT     = 97u;

// Fused shader sub-opcodes (fused.comp & optimizer.comp).
const uint FUSED_LAYERNORM_FWD      = 1u;
const uint FUSED_RMSNORM_FWD        = 2u;
const uint FUSED_SOFTMAX            = 3u;
const uint FUSED_CONV2D_IMPLICIT    = 4u;
const uint FUSED_SWIGLU             = 5u;
const uint FUSED_BIAS_ACT           = 6u;
const uint FUSED_RESIDUAL_LAYERNORM = 7u;
const uint FUSED_RESIDUAL_RMSNORM   = 8u;
const uint FUSED_LAYERNORM_BWD_DX   = 9u;
const uint FUSED_RMSNORM_BWD_DX     = 10u;
const uint FUSED_SOFTMAX_BWD        = 11u;
const uint FUSED_TRANSPOSE          = 12u;
const uint FUSED_NORM_BWD_DGB       = 13u;
const uint FUSED_CROSS_ENTROPY_ROWS = 14u;
const uint FUSED_BIAS_PERMUTE_0213  = 15u;
const uint FUSED_MSE_FWD_BWD        = 16u;
const uint FUSED_RELU_BWD           = 17u;
const uint FUSED_FLAT_PAIR          = 18u;
const uint FUSED_MLP2_TRAIN         = 19u;

// GEMM activation epilogue codes (packed in sp.aux bits 4..7).
const uint GEMM_ACT_NONE    = 0u;
const uint GEMM_ACT_RELU    = 1u;
const uint GEMM_ACT_GELU    = 2u;
const uint GEMM_ACT_SILU    = 3u;
const uint GEMM_ACT_TANH    = 4u;
const uint GEMM_ACT_SIGMOID = 5u;

// Reduce shader sub-modes (sp.aux).
const uint REDUCE_MODE_ROW        = 0u;
const uint REDUCE_MODE_PARTIAL    = 1u;
const uint REDUCE_MODE_FINISH     = 2u;
const uint REDUCE_MODE_COL_TILED  = 3u;

const uint OPT_ADAM_POWERS  = 1u;
const uint OPT_ADAM         = 2u;
const uint OPT_AMSGRAD      = 3u;
const uint OPT_LION         = 4u;
const uint OPT_RMSPROP      = 5u;
const uint OPT_ADAGRAD      = 6u;
const uint OPT_SGD          = 7u;

const uint PAD_CONSTANT     = 0u;
const uint PAD_REFLECT      = 1u;

const uint MATH_PEDANTIC_F32 = 0u;
const uint MATH_TF32         = 1u;
const uint MATH_FP16         = 2u;
const uint MATH_BF16         = 3u;
const uint MATH_FP8_E4M3     = 4u;
const uint MATH_FP8_E5M2     = 5u;

// DType enums mirroring HemeDType in cuda/api.h.
const uint DTYPE_F32        = 0u;
const uint DTYPE_F16        = 1u;
const uint DTYPE_BF16       = 2u;
const uint DTYPE_F8_E4M3    = 3u;
const uint DTYPE_F8_E5M2    = 4u;
const uint DTYPE_I32        = 5u;
const uint DTYPE_I64        = 6u;
const uint DTYPE_I8         = 7u;
const uint DTYPE_U8         = 8u;
const uint DTYPE_BOOL       = 9u;
const uint DTYPE_Q4_NF4     = 10u;
const uint DTYPE_Q4_0       = 11u;
const uint DTYPE_Q8_0       = 12u;
const uint DTYPE_F64        = 13u;
const uint DTYPE_I16        = 14u;
const uint DTYPE_U16        = 15u;
const uint DTYPE_U32        = 16u;
const uint DTYPE_U64        = 17u;

// Quantization kinds mirroring HemeQuantKind in cuda/api.h.
const uint QUANT_W4A16_INT4 = 0u;
const uint QUANT_W4A16_NF4  = 1u;
const uint QUANT_W8A8       = 2u;
const uint QUANT_Q4_0       = 3u;
const uint QUANT_Q8_0       = 4u;

// Matches VkOpSpec in backends/vulkan/backend.cpp (std430, 496 bytes, 8-byte aligned).
// All count/shape/stride/flag/offset fields use 64-bit lo/hi `uvec2` pairs to lift UINT32_MAX limits.
struct VkOpSpec {
    uint op;
    uint rank;
    uint math_mode;
    uint aux;
    uint a_dtype;
    uint b_dtype;
    uint c_dtype;
    uint out_dtype;
    uvec2 count;
    uvec2 rows;
    uvec2 cols;
    uvec2 inner;
    uvec2 flags;
    uvec2 a_off;
    uvec2 b_off;
    uvec2 c_off;
    uvec2 out_off;
    uvec2 base_idx;
    uvec2 dims[16];
    uvec2 left[16];
    uvec2 right[16];
};

#ifndef HEME_SPEC_BINDING
#define HEME_SPEC_BINDING 4
#endif

layout(std430, set = 0, binding = HEME_SPEC_BINDING) readonly buffer SpecBuf {
    VkOpSpec specs[];
};

layout(push_constant) uniform PushConst {
    uint spec_idx;
} pc;

// --- Bit-level IEEE-754 float classifiers (immune to driver fast-math) ---

bool heme_isnan(float x) {
    return (floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u;
}

bool heme_isinf(float x) {
    return (floatBitsToUint(x) & 0x7fffffffu) == 0x7f800000u;
}

bool heme_isfinite(float x) {
    return (floatBitsToUint(x) & 0x7f800000u) != 0x7f800000u;
}

float heme_nan() {
    return uintBitsToFloat(0x7fc00000u);
}

float heme_inf() {
    return uintBitsToFloat(0x7f800000u);
}

bool heme_signbit(float x) {
    return (floatBitsToUint(x) & 0x80000000u) != 0u;
}

float heme_copysign(float mag, float sgn) {
    uint m = floatBitsToUint(mag) & 0x7fffffffu;
    uint s = floatBitsToUint(sgn) & 0x80000000u;
    return uintBitsToFloat(m | s);
}

// --- 64-bit unsigned arithmetic emulated via uvec2(lo, hi) ---

uvec2 u64_add(uvec2 a, uvec2 b) {
    uint lo = a.x + b.x;
    uint carry = (lo < a.x) ? 1u : 0u;
    return uvec2(lo, a.y + b.y + carry);
}

uvec2 u64_sub(uvec2 a, uvec2 b) {
    uint borrow = (a.x < b.x) ? 1u : 0u;
    return uvec2(a.x - b.x, a.y - b.y - borrow);
}

bool u64_lt(uvec2 a, uvec2 b) {
    return (a.y < b.y) || (a.y == b.y && a.x < b.x);
}

uvec2 u64_mul(uvec2 a, uvec2 b) {
    uint hi0, lo0;
    umulExtended(a.x, b.x, hi0, lo0);
    uint hi = hi0 + a.x * b.y + a.y * b.x;
    return uvec2(lo0, hi);
}

uvec2 u64_shr(uvec2 a, uint s) {
    if (s == 0u) return a;
    if (s < 32u) return uvec2((a.x >> s) | (a.y << (32u - s)), a.y >> s);
    return uvec2(a.y >> (s - 32u), 0u);
}

void u64_divmod(uvec2 n, uvec2 d, out uvec2 q, out uvec2 r) {
    if (n.y == 0u && d.y == 0u) {
        uint qx = n.x / d.x;
        q = uvec2(qx, 0u);
        r = uvec2(n.x - qx * d.x, 0u);
        return;
    }
    q = uvec2(0u, 0u);
    r = uvec2(0u, 0u);
    for (int bit = 63; bit >= 0; --bit) {
        r = uvec2(r.x << 1u, (r.y << 1u) | (r.x >> 31u));
        uint nb = (bit >= 32) ? ((n.y >> uint(bit - 32)) & 1u) : ((n.x >> uint(bit)) & 1u);
        r.x |= nb;
        if (!u64_lt(r, d)) {
            r = u64_sub(r, d);
            if (bit >= 32) q.y |= (1u << uint(bit - 32));
            else q.x |= (1u << uint(bit));
        }
    }
}

// --- ABI v4 bit-exact scalar & block-quantized dtype conversions ---

uint f32_to_bf16_rne(float x) {
    uint bits = floatBitsToUint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return ((bits >> 16u) | 0x0040u) & 0xffffu;
    }
    uint bias = 0x00007fffu + ((bits >> 16u) & 1u);
    return ((bits + bias) >> 16u) & 0xffffu;
}

float bf16_to_f32(uint h) {
    return uintBitsToFloat((h & 0xffffu) << 16u);
}

uint f32_to_f16_rne(float x) {
    uint bits = floatBitsToUint(x);
    uint sign = (bits >> 16u) & 0x8000u;
    uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) {
        return sign | 0x7e00u | ((abs_bits >> 13u) & 0x03ffu);
    }
    if (abs_bits >= 0x47800000u) {
        return sign | 0x7c00u;
    }
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) return sign;
        int exp_i = int(abs_bits >> 23u) - 127;
        uint mant = (abs_bits & 0x007fffffu) | 0x00800000u;
        uint shift = uint(-14 - exp_i + 13);
        uint half_ulp = 1u << (shift - 1u);
        uint rem = mant & ((1u << shift) - 1u);
        uint q = mant >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return sign | q;
    }
    uint exp_u = (abs_bits >> 23u) - 127u + 15u;
    uint mant = abs_bits & 0x007fffffu;
    uint rounded = mant + 0x00000fffu + ((mant >> 13u) & 1u);
    uint h_exp = exp_u + (rounded >> 23u);
    if (h_exp >= 31u) return sign | 0x7c00u;
    return sign | (h_exp << 10u) | ((rounded >> 13u) & 0x03ffu);
}

float f16_to_f32(uint h) {
    return unpackHalf2x16(h & 0xffffu).x;
}

uint f32_to_f8_e4m3_rne(float x) {
    uint bits = floatBitsToUint(x);
    uint sign = (bits >> 24u) & 0x80u;
    uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) return sign | 0x7fu;
    if (abs_bits >= 0x43e00000u) return sign | 0x7eu;
    if (abs_bits < 0x3c800000u) {
        if (abs_bits < 0x3a800000u) return sign;
        int exp_i = int(abs_bits >> 23u) - 127;
        uint sig = (abs_bits & 0x007fffffu) | 0x00800000u;
        uint shift = uint(14 - exp_i);
        uint half_ulp = 1u << (shift - 1u);
        uint rem = sig & ((1u << shift) - 1u);
        uint q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return sign | q;
    }
    uint exp_u = (abs_bits >> 23u) - 120u;
    uint mant = abs_bits & 0x007fffffu;
    uint rounded = mant + 0x0007ffffu + ((mant >> 20u) & 1u);
    uint e_out = exp_u + (rounded >> 23u);
    uint m_out = (rounded >> 20u) & 0x07u;
    if (e_out > 15u || (e_out == 15u && m_out >= 7u)) return sign | 0x7eu;
    return sign | (e_out << 3u) | m_out;
}

float f8_e4m3_to_f32(uint v) {
    uint sign = (v & 0x80u) << 24u;
    uint exp_u = (v >> 3u) & 0x0fu;
    uint mant = v & 0x07u;
    if (exp_u == 0x0fu && mant == 0x07u) return uintBitsToFloat(sign | 0x7fc00000u);
    if (exp_u == 0u) {
        if (mant == 0u) return uintBitsToFloat(sign);
        uint m = mant;
        int e = -6;
        while ((m & 0x08u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x07u;
        return uintBitsToFloat(sign | (uint(e + 127) << 23u) | (m << 20u));
    }
    return uintBitsToFloat(sign | ((exp_u + 120u) << 23u) | (mant << 20u));
}

uint f32_to_f8_e5m2_rne(float x) {
    uint bits = floatBitsToUint(x);
    uint sign = (bits >> 24u) & 0x80u;
    uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return sign | 0x7fu;
    if (abs_bits >= 0x47800000u) return sign | 0x7cu;
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x37000000u) return sign;
        int exp_i = int(abs_bits >> 23u) - 127;
        uint sig = (abs_bits & 0x007fffffu) | 0x00800000u;
        uint shift = uint(7 - exp_i);
        uint half_ulp = 1u << (shift - 1u);
        uint rem = sig & ((1u << shift) - 1u);
        uint q = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
        return sign | q;
    }
    uint exp_u = (abs_bits >> 23u) - 112u;
    uint mant = abs_bits & 0x007fffffu;
    uint rounded = mant + 0x000fffffu + ((mant >> 21u) & 1u);
    uint e_out = exp_u + (rounded >> 23u);
    uint m_out = (rounded >> 21u) & 0x03u;
    if (e_out >= 31u) return sign | 0x7cu;
    return sign | (e_out << 2u) | m_out;
}

float f8_e5m2_to_f32(uint v) {
    uint sign = (v & 0x80u) << 24u;
    uint exp_u = (v >> 2u) & 0x1fu;
    uint mant = v & 0x03u;
    if (exp_u == 31u) {
        if (mant == 0u) return uintBitsToFloat(sign | 0x7f800000u);
        return uintBitsToFloat(sign | 0x7fc00000u | (mant << 21u));
    }
    if (exp_u == 0u) {
        if (mant == 0u) return uintBitsToFloat(sign);
        uint m = mant;
        int e = -14;
        while ((m & 0x04u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x03u;
        return uintBitsToFloat(sign | (uint(e + 127) << 23u) | (m << 21u));
    }
    return uintBitsToFloat(sign | ((exp_u + 112u) << 23u) | (mant << 21u));
}

float nf4_dequant_nibble(uint q) {
    switch (q & 0x0fu) {
        case 0u:  return -1.0;
        case 1u:  return -0.6961928009986877;
        case 2u:  return -0.5250730514526367;
        case 3u:  return -0.39491748809814453;
        case 4u:  return -0.28444138169288635;
        case 5u:  return -0.18477343022823334;
        case 6u:  return -0.09105003625154495;
        case 7u:  return  0.0;
        case 8u:  return  0.07958029955625534;
        case 9u:  return  0.16093020141124725;
        case 10u: return  0.24611230194568634;
        case 11u: return  0.33791524171829224;
        case 12u: return  0.44070982933044434;
        case 13u: return  0.5626170039176941;
        case 14u: return  0.7229568362236023;
        default:  return  1.0;
    }
}

float u64_to_f32(uvec2 v) {
    if (v.y == 0u) return float(v.x);
    // Keeps the top 32 bits, with the lowest one set if any bit below them is, so it rounds once.
    uint s = uint(findMSB(v.y)) + 1u;
    uint top = u64_shr(v, s).x;
    if ((v.x << (32u - s)) != 0u) top |= 1u;
    return float(top) * uintBitsToFloat((127u + s) << 23u);
}

float i64_to_f32(uvec2 v) {
    bool neg = (v.y & 0x80000000u) != 0u;
    uvec2 mag = v;
    if (neg) {
        uint lo = (~v.x) + 1u;
        uint hi = (~v.y) + ((lo == 0u) ? 1u : 0u);
        mag = uvec2(lo, hi);
    }
    float res = u64_to_f32(mag);
    return neg ? -res : res;
}

uvec2 f32_to_i64(float x) {
    if (!heme_isfinite(x)) return uvec2(0u, 0u);
    bool neg = x < 0.0;
    float ax = abs(x);
    float hi_f = floor(ax * 2.3283064365386963e-10); // / 2^32
    uint hi = uint(hi_f);
    uint lo = uint(ax - float(hi) * 4294967296.0);
    if (neg) {
        uint nlo = (~lo) + 1u;
        uint nhi = (~hi) + ((nlo == 0u) ? 1u : 0u);
        return uvec2(nlo, nhi);
    }
    return uvec2(lo, hi);
}

int sign_extend_i8(uint b) {
    uint u = b & 0xffu;
    return (u >= 128u) ? (int(u) - 256) : int(u);
}

int sign_extend_i16(uint h) {
    uint u = h & 0xffffu;
    return (u >= 32768u) ? (int(u) - 65536) : int(u);
}

bool f64_bits_isfinite(uvec2 bits) {
    return (bits.y & 0x7ff00000u) != 0x7ff00000u;
}

float f64_bits_to_f32(uvec2 bits) {
    uint sign = bits.y & 0x80000000u;
    uint exp64 = (bits.y >> 20u) & 0x7ffu;
    uint m_hi = bits.y & 0x000fffffu;
    uint m_lo = bits.x;
    if (exp64 == 0x7ffu) {
        if (m_hi == 0u && m_lo == 0u) return uintBitsToFloat(sign | 0x7f800000u);
        return uintBitsToFloat(sign | 0x7fc00000u);
    }
    if (exp64 == 0u) return uintBitsToFloat(sign);
    int exp32 = int(exp64) - 1023 + 127;
    if (exp32 >= 255) return uintBitsToFloat(sign | 0x7f800000u);
    if (exp32 <= 0) { // subnormal: fewer bits
        uint shift = uint(1 - exp32);
        if (shift > 24u) return uintBitsToFloat(sign);
        uint sig = 0x00800000u | (m_hi << 3u) | (m_lo >> 29u);
        uint mant = sig >> shift;
        uint half_ulp = 1u << shift;
        uint lost = ((sig & (half_ulp - 1u)) << 1u) | uint((m_lo & 0x1fffffffu) != 0u); // in half bits of sig
        if (lost > half_ulp || (lost == half_ulp && (mant & 1u) != 0u)) ++mant;
        return uintBitsToFloat(sign | mant);
    }
    uint mant23 = (m_hi << 3u) | (m_lo >> 29u);
    uint rem = m_lo & 0x1fffffffu;
    if (rem > 0x10000000u || (rem == 0x10000000u && (mant23 & 1u) != 0u)) {
        ++mant23;
        if (mant23 >= 0x00800000u) {
            mant23 = 0u;
            ++exp32;
            if (exp32 >= 255) return uintBitsToFloat(sign | 0x7f800000u);
        }
    }
    return uintBitsToFloat(sign | (uint(exp32) << 23u) | (mant23 & 0x007fffffu));
}

uvec2 f32_to_f64_bits(float x) {
    uint b = floatBitsToUint(x);
    uint sign = b & 0x80000000u;
    uint exp32 = (b >> 23u) & 0xffu;
    uint mant = b & 0x007fffffu;
    if (exp32 == 0xffu) {
        if (mant == 0u) return uvec2(0u, sign | 0x7ff00000u);
        return uvec2(0u, sign | 0x7ff80000u | (mant >> 3u));
    }
    if (exp32 == 0u) {
        if (mant == 0u) return uvec2(0u, sign);
        int e = -126;
        uint m = mant;
        while ((m & 0x00800000u) == 0u) { m <<= 1u; --e; }
        m &= 0x007fffffu;
        uint exp64 = uint(e + 1023);
        return uvec2(m << 29u, sign | (exp64 << 20u) | (m >> 3u));
    }
    uint exp64 = exp32 + 896u;
    return uvec2(mant << 29u, sign | (exp64 << 20u) | (mant >> 3u));
}

uvec2 f32_to_u64(float x) {
    if (!heme_isfinite(x) || x <= 0.0) return uvec2(0u, 0u);
    float hi_f = floor(x * 2.3283064365386963e-10);
    uint hi = uint(hi_f);
    uint lo = uint(x - float(hi) * 4294967296.0);
    return uvec2(lo, hi);
}

uvec2 i64_neg(uvec2 v) {
    uint lo = (~v.x) + 1u;
    uint hi = (~v.y) + ((lo == 0u) ? 1u : 0u);
    return uvec2(lo, hi);
}

uvec2 u64_shl(uvec2 a, uint s) {
    if (s == 0u) return a;
    if (s < 32u) return uvec2(a.x << s, (a.y << s) | (a.x >> (32u - s)));
    return uvec2(0u, a.x << (s - 32u));
}

// 64-bit integer to the bits of the nearest F64.
uvec2 int64_to_f64_bits(uvec2 v, bool is_unsigned) {
    if (v.x == 0u && v.y == 0u) return uvec2(0u, 0u);
    uint sign = is_unsigned ? 0u : (v.y & 0x80000000u);
    if (sign != 0u) v = i64_neg(v);
    uint msb = v.y != 0u ? 32u + uint(findMSB(v.y)) : uint(findMSB(v.x));
    uvec2 m;
    if (msb <= 52u) {
        m = u64_shl(v, 52u - msb);
    } else {
        uint s = msb - 52u; // 1..11, so the lost bits are all in v.x
        m = u64_shr(v, s);
        uint lost = v.x & ((1u << s) - 1u);
        uint half_ulp = 1u << (s - 1u);
        if (lost > half_ulp || (lost == half_ulp && (m.x & 1u) != 0u)) m = u64_add(m, uvec2(1u, 0u));
    }
    // Adding the exponent lets a mantissa that rounded up to 2^53 carry into it.
    return uvec2(m.x, sign | (m.y + ((msb + 1022u) << 20u)));
}

// F64 bits to a 64-bit integer, rounding toward zero. Out of range gives the closest value, NaN gives 0.
uvec2 f64_bits_to_int64(uvec2 bits, bool is_unsigned) {
    bool neg = (bits.y & 0x80000000u) != 0u;
    uint e = (bits.y >> 20u) & 0x7ffu;
    uvec2 m = uvec2(bits.x, (bits.y & 0x000fffffu) | 0x00100000u);
    if (e < 1023u || (neg && is_unsigned)) return uvec2(0u, 0u);
    if (e == 0x7ffu && (m.x != 0u || m.y != 0x00100000u)) return uvec2(0u, 0u);
    e -= 1023u;
    if (e >= (is_unsigned ? 64u : 63u)) {
        if (is_unsigned) return uvec2(0xffffffffu, 0xffffffffu);
        return neg ? uvec2(0u, 0x80000000u) : uvec2(0xffffffffu, 0x7fffffffu);
    }
    m = e >= 52u ? u64_shl(m, e - 52u) : u64_shr(m, 52u - e);
    return neg ? i64_neg(m) : m;
}

bool i64_lt(uvec2 a, uvec2 b) {
    int ah = int(a.y);
    int bh = int(b.y);
    return (ah < bh) || (ah == bh && a.x < b.x);
}

uvec2 i64_div(uvec2 a, uvec2 b) {
    if (b.x == 0u && b.y == 0u) return uvec2(0u, 0u);
    bool na = (a.y & 0x80000000u) != 0u;
    bool nb = (b.y & 0x80000000u) != 0u;
    uvec2 ua = na ? i64_neg(a) : a;
    uvec2 ub = nb ? i64_neg(b) : b;
    uvec2 q, r;
    u64_divmod(ua, ub, q, r);
    return (na != nb) ? i64_neg(q) : q;
}

float philox_uniform(uvec2 seed, uvec2 subseq, uvec2 index) {
    uint c0 = index.x;
    uint c1 = index.y ^ subseq.x;
    uint k0 = seed.x;
    uint k1 = seed.y ^ subseq.y;
    const uint M0 = 0xD256D193u;
    const uint W0 = 0x9E3779B9u;
    for (int round = 0; round < 10; ++round) {
        uint hi, lo;
        umulExtended(M0, c0, hi, lo);
        c0 = hi ^ k0 ^ c1;
        c1 = lo;
        k0 += W0;
    }
    uint r = c0 ^ k1;
    return float(r >> 8u) * 5.9604644775390625e-8;
}

uint encode_u8_from_f32(uint dt, float v) {
    if (dt == DTYPE_F8_E4M3) return f32_to_f8_e4m3_rne(v);
    if (dt == DTYPE_F8_E5M2) return f32_to_f8_e5m2_rne(v);
    if (dt == DTYPE_I8) return uint(int(v)) & 0xffu;
    if (dt == DTYPE_U8) return uint(v > 0.0 ? v : 0.0) & 0xffu;
    if (dt == DTYPE_BOOL) return (v != 0.0) ? 1u : 0u;
    return 0u;
}

uint encode_u16_from_f32(uint dt, float v) {
    if (dt == DTYPE_F16) return f32_to_f16_rne(v);
    if (dt == DTYPE_BF16) return f32_to_bf16_rne(v);
    if (dt == DTYPE_I16) return uint(int(v)) & 0xffffu;
    return uint(v > 0.0 ? v : 0.0) & 0xffffu;
}

// --- Double-Single (48-bit mantissa) compensated arithmetic with NoContraction (`precise`) ---

vec2 ds_add_f(vec2 a, float b) {
    precise float s = a.x + b;
    if (!heme_isfinite(s)) return vec2(s, 0.0);
    precise float v = s - a.x;
    precise float e = (a.x - (s - v)) + (b - v);
    precise float t = a.y + e;
    precise float hi = s + t;
    precise float lo = t - (hi - s);
    return vec2(hi, lo);
}

vec2 ds_mul_f(vec2 a, float b) {
    precise float p = a.x * b;
    if (!heme_isfinite(p)) return vec2(p, 0.0);
    precise float e = fma(a.x, b, -p) + a.y * b;
    precise float hi = p + e;
    precise float lo = e - (hi - p);
    return vec2(hi, lo);
}

float ds_to_float(vec2 a) {
    precise float r = a.x + a.y;
    return r;
}

float ds_div_uint(vec2 s, uint denom) {
    if (!heme_isfinite(s.x)) return s.x;
    float d = float(denom);
    precise float q1 = s.x / d;
    precise float rem = fma(-q1, d, s.x) + s.y;
    return q1 + rem / d;
}

// --- IEEE-safe scalar math ---

float erff_approx(float x) {
    if (heme_isnan(x)) return x;
    float a = abs(x);
    if (a == 0.0) return x;
    if (a <= 1.0) {
        float t = a * a;
        float p = -9.667044651e-06;
        p = fma(p, t,  1.126595889e-04);
        p = fma(p, t, -8.484080317e-04);
        p = fma(p, t,  5.221031606e-03);
        p = fma(p, t, -2.686543018e-02);
        p = fma(p, t,  1.128378212e-01);
        p = fma(p, t, -3.761263788e-01);
        p = fma(p, t,  1.283791661e-01);
        return fma(x, p, x);
    }
    if (a >= 4.0) {
        return heme_copysign(1.0, x);
    }
    float u = 1.0 / fma(0.5, a, 1.0);
    float q =  1.276843622e-02;
    q = fma(q, u,  6.918569654e-02);
    q = fma(q, u, -3.857789636e-01);
    q = fma(q, u,  4.809263647e-01);
    q = fma(q, u, -5.446764454e-02);
    q = fma(q, u,  3.292060792e-01);
    q = fma(q, u,  2.640456557e-01);
    q = fma(q, u,  2.843341827e-01);
    q = fma(q, u, -1.208947579e-04);
    precise float a2_hi = a * a;
    precise float a2_lo = fma(a, a, -a2_hi);
    float e = exp(-a2_hi) * (1.0 - a2_lo);
    float r = fma(-e, q, 1.0);
    return heme_copysign(r, x);
}

float heme_sigmoid(float x) {
    float z = exp(-abs(x));
    return x >= 0.0 ? (1.0 / (1.0 + z)) : (z / (1.0 + z));
}

float heme_tanh(float x) {
    if (heme_isnan(x)) return x;
    float a = abs(x);
    if (a >= 20.0) return x > 0.0 ? 1.0 : -1.0;
    float e = exp(-2.0 * a);
    float t = (1.0 - e) / (1.0 + e);
    return x < 0.0 ? -t : t;
}

float heme_log1p(float x) {
    if (x == 0.0) return 0.0;
    precise float u = 1.0 + x;
    if (u == 1.0) return x;
    return log(u) * (x / (u - 1.0));
}

float heme_round_ties_away(float x) {
    if (!heme_isfinite(x) || x == 0.0 || abs(x) >= 8388608.0) return x;
    float t = trunc(x);
    float f = x - t;
    float r = t + (abs(f) >= 0.5 ? (x > 0.0 ? 1.0 : -1.0) : 0.0);
    return heme_copysign(r, x);
}

float heme_powf(float x, float y) {
    if (y == 0.0 || x == 1.0) return 1.0;
    if (heme_isnan(x) || heme_isnan(y)) return heme_nan();
    if (x == -1.0 && heme_isinf(y)) return 1.0;
    if (x == 0.0) {
        bool neg_zero = heme_signbit(x);
        bool odd_int = (y == floor(y)) && (abs(y) < 16777216.0) && ((int(y) & 1) != 0);
        if (y < 0.0) return (neg_zero && odd_int) ? -heme_inf() : heme_inf();
        return (neg_zero && odd_int) ? -0.0 : 0.0;
    }
    if (heme_isinf(y)) {
        float ax = abs(x);
        if (ax > 1.0) return y > 0.0 ? heme_inf() : 0.0;
        return y > 0.0 ? 0.0 : heme_inf();
    }
    if (heme_isinf(x)) {
        if (x > 0.0) return y > 0.0 ? heme_inf() : 0.0;
        bool odd_int = (y == floor(y)) && (abs(y) < 16777216.0) && ((int(y) & 1) != 0);
        float mag = y > 0.0 ? heme_inf() : 0.0;
        return odd_int ? -mag : mag;
    }
    if (x > 0.0) {
        return pow(x, y);
    }
    if (y != floor(y)) return heme_nan();
    float mag = pow(-x, y);
    bool odd_int = (abs(y) < 16777216.0) && ((int(y) & 1) != 0);
    return odd_int ? -mag : mag;
}

float heme_min_nan(float x, float y) {
    if (heme_isnan(x)) return x;
    if (heme_isnan(y)) return y;
    return x < y ? x : y;
}

float heme_max_nan(float x, float y) {
    if (heme_isnan(x)) return x;
    if (heme_isnan(y)) return y;
    return x > y ? x : y;
}

float apply_unary(uint op, float x) {
    switch (op) {
        case OP_COPY:
        case OP_GATHER:   return x;
        case OP_NEG:      return -x;
        case OP_SQUARE:   return x * x;
        case OP_SQRT:     return x < 0.0 ? heme_nan() : sqrt(x);
        case OP_EXP:      return exp(x);
        case OP_LOG:      return x < 0.0 ? heme_nan() : (x == 0.0 ? -heme_inf() : log(x));
        case OP_TANH:     return heme_tanh(x);
        case OP_SIGMOID:  return heme_sigmoid(x);
        case OP_SOFTPLUS: return (x > 0.0 ? x : 0.0) + heme_log1p(exp(-abs(x)));
        case OP_RELU:     return x < 0.0 ? 0.0 : x;
        case OP_POSITIVE: return x > 0.0 ? 1.0 : 0.0;
        case OP_ABS:      return abs(x);
        case OP_SIGN:     return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : (x == 0.0 ? 0.0 : x));
        case OP_SIN:      return sin(x);
        case OP_COS:      return cos(x);
        case OP_ERF:      return erff_approx(x);
        case OP_RSQRT:    return x < 0.0 ? heme_nan() : (1.0 / sqrt(x));
        case OP_FLOOR:    return floor(x);
        case OP_CEIL:     return ceil(x);
        case OP_ROUND:    return heme_round_ties_away(x);
        case OP_SILU:     return x * heme_sigmoid(x);
        case OP_GELU:     return 0.5 * x * (1.0 + erff_approx(x * 0.70710678118654752440));
        default:          return heme_nan();
    }
}

float apply_binary(uint op, float x, float y) {
    switch (op) {
        case OP_ADD: return x + y;
        case OP_SUB: return x - y;
        case OP_MUL: return x * y;
        case OP_DIV: return x / y;
        case OP_POW: return heme_powf(x, y);
        case OP_MIN: return heme_min_nan(x, y);
        case OP_MAX: return heme_max_nan(x, y);
        case OP_EQ:  return x == y ? 1.0 : 0.0;
        case OP_NE:  return x != y ? 1.0 : 0.0;
        case OP_LT:  return x < y  ? 1.0 : 0.0;
        case OP_LE:  return x <= y ? 1.0 : 0.0;
        case OP_GT:  return x > y  ? 1.0 : 0.0;
        case OP_GE:  return x >= y ? 1.0 : 0.0;
        default:     return heme_nan();
    }
}

// --- Indexing, 64-bit strided arithmetic, ordering, and SplitMix64 ---

bool decode_index(float v, uint limit, out uint out_idx) {
    if (!(v >= 0.0) || v > 16777216.0) {
        out_idx = 0u;
        return false;
    }
    uint idx = uint(v);
    if (float(idx) != v || idx >= limit) {
        out_idx = 0u;
        return false;
    }
    out_idx = idx;
    return true;
}

uint strided_offset_left(VkOpSpec s, uvec2 idx64) {
    if (s.rank == 0u) return idx64.x;
    if (idx64.y == 0u) {
        uint i = idx64.x;
        uint pos = 0u;
        for (uint d = s.rank; d > 1u; --d) {
            uint width = s.dims[d - 1u].x;
            uint q = i / width;
            uint r = i - q * width;
            pos += r * s.left[d - 1u].x;
            i = q;
        }
        return pos + i * s.left[0].x;
    }
    uvec2 i = idx64;
    uvec2 pos = uvec2(0u, 0u);
    for (uint d = s.rank; d > 1u; --d) {
        uvec2 q, r;
        u64_divmod(i, s.dims[d - 1u], q, r);
        pos = u64_add(pos, u64_mul(r, s.left[d - 1u]));
        i = q;
    }
    pos = u64_add(pos, u64_mul(i, s.left[0]));
    return pos.x;
}

void strided_offsets(VkOpSpec s, uvec2 idx64, out uint la, out uint lb) {
    if (s.rank == 0u) {
        la = idx64.x;
        lb = idx64.x;
        return;
    }
    if (idx64.y == 0u) {
        uint i = idx64.x;
        uint pa = 0u;
        uint pb = 0u;
        for (uint d = s.rank; d > 1u; --d) {
            uint width = s.dims[d - 1u].x;
            uint q = i / width;
            uint r = i - q * width;
            pa += r * s.left[d - 1u].x;
            pb += r * s.right[d - 1u].x;
            i = q;
        }
        la = pa + i * s.left[0].x;
        lb = pb + i * s.right[0].x;
        return;
    }
    uvec2 i = idx64;
    uvec2 pa = uvec2(0u, 0u);
    uvec2 pb = uvec2(0u, 0u);
    for (uint d = s.rank; d > 1u; --d) {
        uvec2 q, r;
        u64_divmod(i, s.dims[d - 1u], q, r);
        pa = u64_add(pa, u64_mul(r, s.left[d - 1u]));
        pb = u64_add(pb, u64_mul(r, s.right[d - 1u]));
        i = q;
    }
    la = u64_add(pa, u64_mul(i, s.left[0])).x;
    lb = u64_add(pb, u64_mul(i, s.right[0])).x;
}

uint row_start(uint row, uint cols, uint inner) {
    return (row / inner) * cols * inner + (row % inner);
}

bool topk_better(float va, uint ia, float vb, uint ib, bool largest) {
    bool a_nan = heme_isnan(va);
    bool b_nan = heme_isnan(vb);
    if (a_nan && b_nan) return ia < ib;
    if (a_nan) return false;
    if (b_nan) return true;
    if (va == vb) return ia < ib;
    return largest ? (va > vb) : (va < vb);
}

int arg_rank(float v, uint idx) {
    if (heme_isnan(v)) return idx == 0u ? 2 : 0;
    return 1;
}

bool arg_better(float va, uint ia, float vb, uint ib, bool is_max) {
    int ra = arg_rank(va, ia);
    int rb = arg_rank(vb, ib);
    if (ra != rb) return ra > rb;
    if (ra == 1 && va != vb) return is_max ? (va > vb) : (va < vb);
    return ia < ib;
}

float rand_uniform_u64(float seed, float counter, uvec2 idx64) {
    uvec2 c_gold = uvec2(0x7f4a7c15u, 0x9e3779b9u);
    uvec2 c_m1   = uvec2(0x1ce4e5b9u, 0xbf58476du);
    uvec2 c_m2   = uvec2(0x133111ebu, 0x94d049bbu);
    uvec2 s = uvec2(floatBitsToUint(seed), 0u);
    uvec2 c = uvec2(floatBitsToUint(counter), 0u);
    uvec2 base = u64_add(u64_add(c_gold, u64_mul(s, c_m1)), u64_mul(c, c_m2));
    uvec2 z = u64_add(idx64, base);
    z = u64_mul(z ^ u64_shr(z, 30u), c_m1);
    z = u64_mul(z ^ u64_shr(z, 27u), c_m2);
    z = z ^ u64_shr(z, 31u);
    uint top24 = z.y >> 8u;
    return float(top24) * 5.9604644775390625e-8;
}

// --- Deterministic bit-exact mixed-precision GEMM operand rounding ---

float quantize_gemm_operand(float x, uint mode) {
    if (mode == MATH_PEDANTIC_F32) return x;
    if (mode == MATH_TF32) {
        uint bits = floatBitsToUint(x);
        if ((bits & 0x7f800000u) == 0x7f800000u) return x;
        uint bias = 0x00000fffu + ((bits >> 13u) & 1u);
        return uintBitsToFloat((bits + bias) & ~0x00001fffu);
    }
    if (mode == MATH_FP16) return f16_to_f32(f32_to_f16_rne(x));
    if (mode == MATH_BF16) return bf16_to_f32(f32_to_bf16_rne(x));
    if (mode == MATH_FP8_E4M3) return f8_e4m3_to_f32(f32_to_f8_e4m3_rne(x));
    if (mode == MATH_FP8_E5M2) return f8_e5m2_to_f32(f32_to_f8_e5m2_rne(x));
    return x;
}

#define HEME_DEFINE_LOAD_F16_F32(FN, BUF)                                              \
    float FN(uint base_byte, uint dt, uint idx) {                                      \
        if (dt == DTYPE_F32) return uintBitsToFloat(BUF[(base_byte >> 2u) + idx]);     \
        uint bo = base_byte + (idx << 1u);                                             \
        uint h = (BUF[bo >> 2u] >> ((bo & 2u) * 8u)) & 0xffffu;                        \
        return (dt == DTYPE_F16) ? f16_to_f32(h) : bf16_to_f32(h);                     \
    }

#define HEME_DEFINE_STORE_F16_F32(FN, BUF)                                             \
    void FN(uint base_byte, uint dt, uint idx, float v) {                              \
        if (dt == DTYPE_F32) { BUF[(base_byte >> 2u) + idx] = floatBitsToUint(v); return; } \
        uint bo = base_byte + (idx << 1u);                                             \
        uint widx = bo >> 2u;                                                          \
        uint shift = (bo & 2u) * 8u;                                                   \
        uint mask = ~(0xffffu << shift);                                               \
        uint ins = (encode_u16_from_f32(dt, v) & 0xffffu) << shift;                    \
        uint expected = BUF[widx];                                                     \
        for (;;) {                                                                     \
            uint prev = atomicCompSwap(BUF[widx], expected, (expected & mask) | ins);  \
            if (prev == expected) break;                                               \
            expected = prev;                                                           \
        }                                                                              \
    }

#ifdef HEME_DEFINE_WG_REDUCE
shared float s_sg_f[32];
shared uint s_sg_v[32];
shared float s_bcast;

float wg_sum_f32(float val) {
    float sg = subgroupAdd(val);
    uint sg_id = gl_SubgroupID;
    uint num_sg = gl_NumSubgroups;
    if (subgroupElect()) s_sg_f[sg_id] = sg;
    barrier();
    if (gl_LocalInvocationID.x == 0u) {
        vec2 tot = vec2(0.0, 0.0);
        for (uint s = 0u; s < num_sg; ++s) tot = ds_add_f(tot, s_sg_f[s]);
        s_bcast = ds_to_float(tot);
    }
    barrier();
    return s_bcast;
}

float wg_max_nan(float val, bool has_val) {
    bool sg_valid = subgroupAny(has_val);
    bool sg_nan = subgroupAny(has_val && heme_isnan(val));
    float masked = (has_val && !heme_isnan(val)) ? val : -heme_inf();
    float sg_m = sg_nan ? heme_nan() : subgroupMax(masked);
    uint sg_id = gl_SubgroupID;
    uint num_sg = gl_NumSubgroups;
    if (subgroupElect()) {
        s_sg_f[sg_id] = sg_m;
        s_sg_v[sg_id] = sg_valid ? 1u : 0u;
    }
    barrier();
    if (gl_LocalInvocationID.x == 0u) {
        float peak = -heme_inf();
        bool have = false;
        for (uint s = 0u; s < num_sg; ++s) {
            if (s_sg_v[s] != 0u) {
                peak = have ? heme_max_nan(peak, s_sg_f[s]) : s_sg_f[s];
                have = true;
            }
        }
        s_bcast = peak;
    }
    barrier();
    return s_bcast;
}
#endif
