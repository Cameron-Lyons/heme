// Shared GLSL 450 constants, spec layout, DS compensated arithmetic, and IEEE-safe scalar math
// for Heme's Vulkan 1.1 compute backend (pure 32-bit uint/int/float — zero optional GPU features).

const uint HEME_RANK_V = 16u;
const uint WG_SIZE = 256u;

// Opcodes mirroring HemeOp in cuda/native/api.h.
const uint OP_LEAF          = 0u;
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
const uint OP_LOG_SOFTMAX   = 32u;
const uint OP_MATMUL        = 33u;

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

const uint PAD_CONSTANT     = 0u;
const uint PAD_REFLECT      = 1u;
const uint PAD_REPLICATE    = 2u;

const uint MATH_PEDANTIC_F32 = 0u;
const uint MATH_TF32         = 1u;
const uint MATH_FP16         = 2u;
const uint MATH_BF16         = 3u;

// Matches VkOpSpec in vulkan/native/backend.cpp (std430, 240 bytes).
struct VkOpSpec {
    uint op;
    uint count;
    uint rows;
    uint cols;
    uint inner;
    uint rank;
    uint flags;
    uint math_mode;
    uint a_off;
    uint b_off;
    uint c_off;
    uint out_off;
    uint dims[16];
    uint left[16];
    uint right[16];
};

layout(std430, set = 0, binding = 4) readonly buffer SpecBuf {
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

vec2 ds_add(vec2 a, vec2 b) {
    precise float s = a.x + b.x;
    if (!heme_isfinite(s)) return vec2(s, 0.0);
    precise float v = s - a.x;
    precise float e = (a.x - (s - v)) + (b.x - v);
    precise float t = (a.y + b.y) + e;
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

vec2 ds_mul(vec2 a, vec2 b) {
    precise float p = a.x * b.x;
    if (!heme_isfinite(p)) return vec2(p, 0.0);
    precise float e = fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x);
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
    // Matches C99 roundf() (ties away from zero, unlike GLSL roundEven).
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

// --- Indexing, strided arithmetic, ordering, and 64-bit emulated SplitMix64 ---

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

uint strided_offset_left(VkOpSpec s, uint i) {
    if (s.rank == 0u) return i;
    uint pos = 0u;
    for (uint d = s.rank; d > 1u; --d) {
        uint width = s.dims[d - 1u];
        uint q = i / width;
        uint r = i - q * width;
        pos += r * s.left[d - 1u];
        i = q;
    }
    return pos + i * s.left[0];
}

uint strided_offset_right(VkOpSpec s, uint i) {
    if (s.rank == 0u) return i;
    uint pos = 0u;
    for (uint d = s.rank; d > 1u; --d) {
        uint width = s.dims[d - 1u];
        uint q = i / width;
        uint r = i - q * width;
        pos += r * s.right[d - 1u];
        i = q;
    }
    return pos + i * s.right[0];
}

void strided_offsets(VkOpSpec s, uint i, out uint la, out uint lb) {
    if (s.rank == 0u) {
        la = i;
        lb = i;
        return;
    }
    uint pa = 0u;
    uint pb = 0u;
    for (uint d = s.rank; d > 1u; --d) {
        uint width = s.dims[d - 1u];
        uint q = i / width;
        uint r = i - q * width;
        pa += r * s.left[d - 1u];
        pb += r * s.right[d - 1u];
        i = q;
    }
    la = pa + i * s.left[0];
    lb = pb + i * s.right[0];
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

// 64-bit unsigned arithmetic emulated via uvec2(lo, hi) for bit-exact SplitMix64.
uvec2 u64_add(uvec2 a, uvec2 b) {
    uint lo = a.x + b.x;
    uint carry = (lo < a.x) ? 1u : 0u;
    return uvec2(lo, a.y + b.y + carry);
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

float rand_uniform_u64(float seed, float counter, uint i) {
    uvec2 c_gold = uvec2(0x7f4a7c15u, 0x9e3779b9u);
    uvec2 c_m1   = uvec2(0x1ce4e5b9u, 0xbf58476du);
    uvec2 c_m2   = uvec2(0x133111ebu, 0x94d049bbu);
    uvec2 s = uvec2(floatBitsToUint(seed), 0u);
    uvec2 c = uvec2(floatBitsToUint(counter), 0u);
    uvec2 base = u64_add(u64_add(c_gold, u64_mul(s, c_m1)), u64_mul(c, c_m2));
    uvec2 z = u64_add(uvec2(i, 0u), base);
    z = u64_mul(z ^ u64_shr(z, 30u), c_m1);
    z = u64_mul(z ^ u64_shr(z, 27u), c_m2);
    z = z ^ u64_shr(z, 31u);
    uint top24 = z.y >> 8u;
    return float(top24) * 5.9604644775390625e-8;
}

// --- Deterministic bit-exact mixed-precision GEMM operand rounding ---

float quantize_gemm_operand(float x, uint mode) {
    if (mode == MATH_PEDANTIC_F32) return x;
    uint bits = floatBitsToUint(x);
    if (mode == MATH_TF32) {
        if ((bits & 0x7f800000u) == 0x7f800000u) return x;
        uint bias = 0x00000fffu + ((bits >> 13u) & 1u);
        return uintBitsToFloat((bits + bias) & ~0x00001fffu);
    }
    if (mode == MATH_BF16) {
        if ((bits & 0x7fffffffu) > 0x7f800000u) {
            return uintBitsToFloat(((bits >> 16u) | 0x0040u) << 16u);
        }
        uint bias = 0x00007fffu + ((bits >> 16u) & 1u);
        return uintBitsToFloat(((bits + bias) >> 16u) << 16u);
    }
    // MATH_FP16: IEEE-754 RNE f32 -> f16 -> f32.
    uint sign = (bits >> 16u) & 0x8000u;
    uint abs_bits = bits & 0x7fffffffu;
    uint h = 0u;
    if (abs_bits > 0x7f800000u) {
        h = sign | 0x7e00u | ((abs_bits >> 13u) & 0x03ffu);
    } else if (abs_bits >= 0x47800000u) {
        h = sign | 0x7c00u;
    } else if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) {
            h = sign;
        } else {
            int exp_i = int(abs_bits >> 23u) - 127;
            uint mant = (abs_bits & 0x007fffffu) | 0x00800000u;
            uint shift = uint(-14 - exp_i + 13);
            uint half_ulp = 1u << (shift - 1u);
            uint rem = mant & ((1u << shift) - 1u);
            uint q = mant >> shift;
            if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
            h = sign | q;
        }
    } else {
        uint exp_u = (abs_bits >> 23u) - 127u + 15u;
        uint mant = abs_bits & 0x007fffffu;
        uint rounded = mant + 0x00000fffu + ((mant >> 13u) & 1u);
        uint h_exp = exp_u + (rounded >> 23u);
        if (h_exp >= 31u) {
            h = sign | 0x7c00u;
        } else {
            h = sign | (h_exp << 10u) | ((rounded >> 13u) & 0x03ffu);
        }
    }
    // Decode f16 -> f32.
    uint f_sign = (h & 0x8000u) << 16u;
    uint f_exp = (h >> 10u) & 0x1fu;
    uint f_mant = h & 0x03ffu;
    if (f_exp == 0u) {
        if (f_mant == 0u) return uintBitsToFloat(f_sign);
        uint m = f_mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x03ffu;
        return uintBitsToFloat(f_sign | (uint(e + 127) << 23u) | (m << 13u));
    }
    if (f_exp == 31u) {
        if (f_mant == 0u) return uintBitsToFloat(f_sign | 0x7f800000u);
        return uintBitsToFloat(f_sign | 0x7fc00000u | (f_mant << 13u));
    }
    return uintBitsToFloat(f_sign | ((f_exp + 112u) << 23u) | (f_mant << 13u));
}
