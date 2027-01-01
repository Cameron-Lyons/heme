#pragma once
// Embedded WGSL compute shader source for Heme ABI v4.1 (`HE_KIND_WEBGPU`).
static const char kHemeWebGpuShaderSrc[] = R"HEME_WGSL_END(
// WGSL compute shaders for Heme ABI v4.1 (`HE_KIND_WEBGPU`).
// Supports all 18 ABI v4.1 dtypes (including exact 64-bit integer math via vec2<u32>,
// IEEE-754 F64 bit conversion, F16/BF16/FP8 software packing, atomic sub-word stores)
// and all ABI v4.1 compute operators: elementwise, tiled GEMM, reductions, log_softmax,
// structural (gather/slice/concat/pad/unfold/fold), indexing (gather_axis/scatter_add/
// index_select/index_add/topk_indices), cast/dequant, QMatmul (5 modes), Conv3d,
// GroupedGemm, PagedAttention, FlashAttnVarlen, and finiteness validation.

struct WgOpSpec {
    op: u32,
    rank: u32,
    math_mode: u32,
    aux: u32,
    a_dt: u32,
    b_dt: u32,
    c_dt: u32,
    out_dt: u32,
    count: u32,
    rows: u32,
    cols: u32,
    inner: u32,
    flags_lo: u32,
    flags_hi: u32,
    a_off: u32,
    b_off: u32,
    c_off: u32,
    out_off: u32,
    pad0: u32,
    pad1: u32,
    dims: array<vec4<u32>, 4>,
    left: array<vec4<u32>, 4>,
    right: array<vec4<u32>, 4>,
};

@group(0) @binding(0) var<storage, read> buf_a: array<u32>;
@group(0) @binding(1) var<storage, read> buf_b: array<u32>;
@group(0) @binding(2) var<storage, read> buf_c: array<u32>;
@group(0) @binding(3) var<storage, read_write> buf_out: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> sp: WgOpSpec;

fn sp_dim(i: u32) -> u32 { return sp.dims[i >> 2u][i & 3u]; }
fn sp_left(i: u32) -> u32 { return sp.left[i >> 2u][i & 3u]; }
fn sp_right(i: u32) -> u32 { return sp.right[i >> 2u][i & 3u]; }

// HemeOp constants mirroring cuda/api.h
const OP_LEAF: u32              = 0u;
const OP_COPY: u32              = 1u;
const OP_GATHER: u32            = 2u;
const OP_UNFOLD: u32            = 3u;
const OP_FOLD: u32              = 4u;
const OP_SLICE: u32             = 5u;
const OP_CONCAT: u32            = 6u;
const OP_PAD: u32               = 7u;
const OP_SELECT: u32            = 8u;
const OP_RAND_UNIFORM: u32      = 9u;
const OP_NEG: u32               = 10u;
const OP_SQUARE: u32            = 11u;
const OP_SQRT: u32              = 12u;
const OP_EXP: u32               = 13u;
const OP_LOG: u32               = 14u;
const OP_TANH: u32              = 15u;
const OP_SIGMOID: u32           = 16u;
const OP_SOFTPLUS: u32          = 17u;
const OP_RELU: u32              = 18u;
const OP_POSITIVE: u32          = 19u;
const OP_ADD: u32               = 20u;
const OP_SUB: u32               = 21u;
const OP_MUL: u32               = 22u;
const OP_DIV: u32               = 23u;
const OP_SUM: u32               = 30u;
const OP_MEAN: u32              = 31u;
const OP_LOG_SOFTMAX: u32       = 32u;
const OP_MATMUL: u32            = 33u;
const OP_ABS: u32               = 40u;
const OP_SIGN: u32              = 41u;
const OP_SIN: u32               = 42u;
const OP_COS: u32               = 43u;
const OP_ERF: u32               = 44u;
const OP_RSQRT: u32             = 45u;
const OP_FLOOR: u32             = 46u;
const OP_CEIL: u32              = 47u;
const OP_ROUND: u32             = 48u;
const OP_SILU: u32              = 49u;
const OP_GELU: u32              = 50u;
const OP_POW: u32               = 60u;
const OP_MIN: u32               = 61u;
const OP_MAX: u32               = 62u;
const OP_EQ: u32                = 63u;
const OP_NE: u32                = 64u;
const OP_LT: u32                = 65u;
const OP_LE: u32                = 66u;
const OP_GT: u32                = 67u;
const OP_GE: u32                = 68u;
const OP_REDUCE_MAX: u32        = 70u;
const OP_REDUCE_MIN: u32        = 71u;
const OP_REDUCE_PROD: u32       = 72u;
const OP_ARGMAX: u32            = 73u;
const OP_ARGMIN: u32            = 74u;
const OP_GATHER_AXIS: u32       = 80u;
const OP_SCATTER_ADD: u32       = 81u;
const OP_INDEX_SELECT: u32      = 82u;
const OP_INDEX_ADD: u32         = 83u;
const OP_TOPK_INDICES: u32      = 84u;
const OP_CAST: u32              = 90u;
const OP_QMATMUL: u32           = 91u;
const OP_CONV3D: u32            = 92u;
const OP_GROUPED_GEMM: u32      = 93u;
const OP_PAGED_ATTN: u32        = 94u;
const OP_FLASH_ATTN_VARLEN: u32 = 96u;

// HemeDType constants mirroring cuda/api.h
const DT_F32: u32     = 0u;
const DT_F16: u32     = 1u;
const DT_BF16: u32    = 2u;
const DT_F8_E4M3: u32 = 3u;
const DT_F8_E5M2: u32 = 4u;
const DT_I32: u32     = 5u;
const DT_I64: u32     = 6u;
const DT_I8: u32      = 7u;
const DT_U8: u32      = 8u;
const DT_BOOL: u32    = 9u;
const DT_Q4_NF4: u32  = 10u;
const DT_Q4_0: u32    = 11u;
const DT_Q8_0: u32    = 12u;
const DT_F64: u32     = 13u;
const DT_I16: u32     = 14u;
const DT_U16: u32     = 15u;
const DT_U32: u32     = 16u;
const DT_U64: u32     = 17u;

const QUANT_W4A16_INT4: u32 = 0u;
const QUANT_W4A16_NF4: u32  = 1u;
const QUANT_W8A8: u32       = 2u;
const QUANT_Q4_0: u32       = 3u;
const QUANT_Q8_0: u32       = 4u;

var<private> NF4_LUT: array<f32, 16> = array<f32, 16>( // not const: Naga indexes only variables dynamically
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
);

var<private> wg_inf_bits: u32 = 0x7f800000u; // WGSL has no constant infinity or NaN
fn wg_inf() -> f32 { return bitcast<f32>(wg_inf_bits); }
fn wg_nan() -> f32 { return bitcast<f32>(wg_inf_bits | 0x400000u); }
fn wg_isnan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn wg_isfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }

fn erf_approx(x: f32) -> f32 {
    let s = select(1.0, -1.0, x < 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return s * (1.0 - poly * exp(-ax * ax));
}

fn f16_to_f32(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    var e = (h >> 10u) & 0x1fu;
    var m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) { return bitcast<f32>(s); }
        e = 113u;
        loop {
            if ((m & 0x400u) != 0u) { break; }
            m = m << 1u;
            e = e - 1u;
        }
        return bitcast<f32>(s | (e << 23u) | ((m & 0x3ffu) << 13u));
    }
    if (e == 31u) {
        return bitcast<f32>(s | 0x7f800000u | select(0u, 0x400000u | (m << 13u), m != 0u));
    }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}

fn f32_to_f16(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    let s = (b >> 16u) & 0x8000u;
    let e = (b >> 23u) & 0xffu;
    let m = b & 0x7fffffu;
    if (e == 255u) {
        if (m == 0u) { return s | 0x7c00u; }
        return s | 0x7e00u | (m >> 13u);
    }
    var eu = i32(e) - 112;
    if (eu >= 31) { return s | 0x7c00u; }
    if (eu <= 0) {
        if (eu < -10) { return s; }
        let sig = (m | 0x800000u) >> u32(1 - eu);
        let r = (sig + 0x1000u + ((sig >> 13u) & 1u)) >> 13u;
        return s | r;
    }
    var r = m + 0xfffu + ((m >> 13u) & 1u);
    if ((r & 0x800000u) != 0u) {
        r = 0u;
        eu = eu + 1;
        if (eu >= 31) { return s | 0x7c00u; }
    }
    return s | (u32(eu) << 10u) | (r >> 13u);
}

fn bf16_to_f32(h: u32) -> f32 { return bitcast<f32>(h << 16u); }
fn f32_to_bf16(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) { return (b >> 16u) | 0x0040u; }
    return (b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u;
}

fn f8_e4m3_to_f32(v: u32) -> f32 {
    let s = (v & 0x80u) << 24u;
    let e = (v >> 3u) & 0x0fu;
    let m = v & 0x07u;
    if (e == 15u && m == 7u) { return bitcast<f32>(s | 0x7fc00000u); }
    if (e == 0u) {
        if (m == 0u) { return bitcast<f32>(s); }
        let val = f32(m) * (1.0 / 512.0);
        return select(val, -val, s != 0u);
    }
    return bitcast<f32>(s | ((e + 120u) << 23u) | (m << 20u));
}

fn f32_to_f8_e4m3(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    let s = (b >> 24u) & 0x80u;
    let mag = b & 0x7fffffffu;
    if (mag >= 0x7f800000u) { return s | 0x7fu; }
    let ax = abs(x);
    if (ax >= 448.0) { return s | 0x7eu; }
    if (ax < (1.0 / 1024.0)) { return s; }
    if (ax < (1.0 / 64.0)) {
        let q = u32(round(ax * 512.0));
        return s | q;
    }
    var e = i32((mag >> 23u) & 0xffu) - 120;
    var m = (mag >> 20u) & 7u;
    let rem = mag & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u) != 0u)) {
        m = m + 1u;
        if (m == 8u) { m = 0u; e = e + 1; }
    }
    if (e >= 15 && m >= 7u) { return s | 0x7eu; }
    if (e <= 0) { return s; }
    return s | (u32(e) << 3u) | m;
}

fn f8_e5m2_to_f32(v: u32) -> f32 {
    let s = (v & 0x80u) << 24u;
    let e = (v >> 2u) & 0x1fu;
    let m = v & 0x03u;
    if (e == 31u) { return bitcast<f32>(s | 0x7f800000u | select(0u, 0x400000u, m != 0u)); }
    if (e == 0u) {
        if (m == 0u) { return bitcast<f32>(s); }
        let val = f32(m) * (1.0 / 65536.0);
        return select(val, -val, s != 0u);
    }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 21u));
}

fn f32_to_f8_e5m2(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    let s = (b >> 24u) & 0x80u;
    let mag = b & 0x7fffffffu;
    if (mag >= 0x7f800000u) { return s | 0x7cu | select(0u, 1u, mag > 0x7f800000u); }
    let ax = abs(x);
    if (ax >= 65536.0) { return s | 0x7cu; }
    if (ax < (1.0 / 131072.0)) { return s; }
    if (ax < (1.0 / 16384.0)) {
        let q = u32(round(ax * 65536.0));
        return s | q;
    }
    var e = i32((mag >> 23u) & 0xffu) - 112;
    var m = (mag >> 21u) & 3u;
    let rem = mag & 0x1fffffu;
    if (rem > 0x100000u || (rem == 0x100000u && (m & 1u) != 0u)) {
        m = m + 1u;
        if (m == 4u) { m = 0u; e = e + 1; }
    }
    if (e >= 31) { return s | 0x7cu; }
    if (e <= 0) { return s; }
    return s | (u32(e) << 2u) | m;
}

fn f64_bits_to_f32(bits: vec2<u32>) -> f32 {
    let s = bits.y & 0x80000000u;
    let e = (bits.y >> 20u) & 0x7ffu;
    let m_hi = bits.y & 0x000fffffu;
    if (e == 0x7ffu) {
        return bitcast<f32>(s | 0x7f800000u | select(0u, 0x400000u, (m_hi | bits.x) != 0u));
    }
    if (e == 0u) { return bitcast<f32>(s); }
    let e32 = i32(e) - 1023 + 127;
    if (e32 >= 255) { return bitcast<f32>(s | 0x7f800000u); }
    if (e32 <= 0) { // subnormal: fewer bits
        let shift = u32(1 - e32);
        if (shift > 24u) { return bitcast<f32>(s); }
        let sig = 0x00800000u | (m_hi << 3u) | (bits.x >> 29u);
        let m = sig >> shift;
        let half_ulp = 1u << shift;
        let lost = ((sig & (half_ulp - 1u)) << 1u) | select(0u, 1u, (bits.x & 0x1fffffffu) != 0u); // in half bits of sig
        return bitcast<f32>((s | m) + select(0u, 1u, lost > half_ulp || (lost == half_ulp && (m & 1u) != 0u)));
    }
    let m23 = (m_hi << 3u) | (bits.x >> 29u);
    let rest = bits.x & 0x1fffffffu;
    let up = rest > 0x10000000u || (rest == 0x10000000u && (m23 & 1u) != 0u); // to nearest, ties to even
    return bitcast<f32>((s | (u32(e32) << 23u) | (m23 & 0x007fffffu)) + select(0u, 1u, up));
}

fn f32_to_f64_bits(x: f32) -> vec2<u32> {
    let b = bitcast<u32>(x);
    let s = b & 0x80000000u;
    let e = (b >> 23u) & 0xffu;
    var m = b & 0x7fffffu;
    if (e == 255u) {
        return vec2<u32>(0u, s | 0x7ff00000u | select(0u, 0x00080000u, m != 0u));
    }
    var e64 = e + 896u;
    if (e == 0u) { // subnormal
        if (m == 0u) { return vec2<u32>(0u, s); }
        let shift = countLeadingZeros(m) - 8u;
        m = (m << shift) & 0x7fffffu;
        e64 = 897u - shift;
    }
    return vec2<u32>(m << 29u, s | (e64 << 20u) | (m >> 3u));
}

// Exact 64-bit integer helpers using vec2<u32> (x=lo, y=hi)
fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let borrow = select(0u, 1u, a.x < b.x);
    return vec2<u32>(a.x - b.x, a.y - b.y - borrow);
}

fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a0 = a.x & 0xffffu; let a1 = a.x >> 16u;
    let b0 = b.x & 0xffffu; let b1 = b.x >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | ((mid & 0xffffu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u) + a.x * b.y + a.y * b.x;
    return vec2<u32>(lo, hi);
}

fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (a.y < b.y) || (a.y == b.y && a.x < b.x);
}

fn i64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    let sa = bitcast<i32>(a.y);
    let sb = bitcast<i32>(b.y);
    return (sa < sb) || (sa == sb && a.x < b.x);
}

fn u64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    if (s >= 32u) { return vec2<u32>(a.y >> (s - 32u), 0u); }
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

fn u64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    if (s >= 32u) { return vec2<u32>(0u, a.x << (s - 32u)); }
    return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}

fn u64_to_f32(v: vec2<u32>) -> f32 {
    if (v.y == 0u) { return f32(v.x); }
    // Keeps the top 32 bits, with the lowest one set if any bit below them is, so it rounds once.
    let s = firstLeadingBit(v.y) + 1u;
    let top = u64_shr(v, s).x | select(0u, 1u, (v.x << (32u - s)) != 0u);
    return f32(top) * bitcast<f32>((127u + s) << 23u);
}

fn int64_to_f64_bits(x: vec2<u32>, is_unsigned: bool) -> vec2<u32> {
    if (x.x == 0u && x.y == 0u) { return x; }
    let sgn = select(x.y & 0x80000000u, 0u, is_unsigned);
    let v = select(x, u64_sub(vec2<u32>(0u, 0u), x), sgn != 0u);
    let msb = select(firstLeadingBit(v.x), 32u + firstLeadingBit(v.y), v.y != 0u);
    var m: vec2<u32>;
    if (msb <= 52u) {
        m = u64_shl(v, 52u - msb);
    } else {
        let s = msb - 52u; // 1..11, so the lost bits are all in v.x
        m = u64_shr(v, s);
        let lost = v.x & ((1u << s) - 1u);
        let half_ulp = 1u << (s - 1u);
        if (lost > half_ulp || (lost == half_ulp && (m.x & 1u) != 0u)) { m = u64_add(m, vec2<u32>(1u, 0u)); }
    }
    // Adding the exponent lets a mantissa that rounded up to 2^53 carry into it.
    return vec2<u32>(m.x, sgn | (m.y + ((msb + 1022u) << 20u)));
}

fn f64_bits_to_int64(bits: vec2<u32>, is_unsigned: bool) -> vec2<u32> {
    let neg = (bits.y & 0x80000000u) != 0u;
    var e = (bits.y >> 20u) & 0x7ffu;
    var m = vec2<u32>(bits.x, (bits.y & 0x000fffffu) | 0x00100000u);
    if (e < 1023u || (neg && is_unsigned)) { return vec2<u32>(0u, 0u); }
    if (e == 0x7ffu && (m.x != 0u || m.y != 0x00100000u)) { return vec2<u32>(0u, 0u); }
    e = e - 1023u;
    if (e >= select(63u, 64u, is_unsigned)) {
        if (is_unsigned) { return vec2<u32>(0xffffffffu, 0xffffffffu); }
        return select(vec2<u32>(0xffffffffu, 0x7fffffffu), vec2<u32>(0u, 0x80000000u), neg);
    }
    if (e >= 52u) { m = u64_shl(m, e - 52u); } else { m = u64_shr(m, 52u - e); }
    return select(m, u64_sub(vec2<u32>(0u, 0u), m), neg);
}

fn is_int_dt(dt: u32) -> bool {
    return dt == DT_I32 || dt == DT_I64 || dt == DT_I8 || dt == DT_U8 || dt == DT_BOOL ||
           dt == DT_I16 || dt == DT_U16 || dt == DT_U32 || dt == DT_U64;
}

fn is_unsigned_dt(dt: u32) -> bool {
    return dt == DT_U8 || dt == DT_U16 || dt == DT_U32 || dt == DT_U64 || dt == DT_BOOL;
}

fn read_u32_src(which: u32, widx: u32) -> u32 {
    if (which == 0u) { return buf_a[widx]; }
    if (which == 1u) { return buf_b[widx]; }
    return buf_c[widx];
}

fn read_byte_src(which: u32, byte_off: u32) -> u32 {
    let w = read_u32_src(which, byte_off >> 2u);
    return (w >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn read_u16_src(which: u32, byte_off: u32) -> u32 {
    let w = read_u32_src(which, byte_off >> 2u);
    return (w >> ((byte_off & 2u) * 8u)) & 0xffffu;
}

fn load_f32_src(which: u32, base_byte: u32, dt: u32, idx: u32) -> f32 {
    switch (dt) {
        case DT_F32: { return bitcast<f32>(read_u32_src(which, (base_byte >> 2u) + idx)); }
        case DT_F16: { return f16_to_f32(read_u16_src(which, base_byte + (idx << 1u))); }
        case DT_BF16: { return bf16_to_f32(read_u16_src(which, base_byte + (idx << 1u))); }
        case DT_F8_E4M3: { return f8_e4m3_to_f32(read_byte_src(which, base_byte + idx)); }
        case DT_F8_E5M2: { return f8_e5m2_to_f32(read_byte_src(which, base_byte + idx)); }
        case DT_I8: {
            let b = read_byte_src(which, base_byte + idx);
            return f32(select(i32(b), i32(b) - 256, b >= 128u));
        }
        case DT_U8: { return f32(read_byte_src(which, base_byte + idx)); }
        case DT_I16: {
            let h = read_u16_src(which, base_byte + (idx << 1u));
            return f32(select(i32(h), i32(h) - 65536, h >= 32768u));
        }
        case DT_U16: { return f32(read_u16_src(which, base_byte + (idx << 1u))); }
        case DT_I32: { return f32(bitcast<i32>(read_u32_src(which, (base_byte >> 2u) + idx))); }
        case DT_U32: { return f32(read_u32_src(which, (base_byte >> 2u) + idx)); }
        case DT_BOOL: { return select(0.0, 1.0, read_byte_src(which, base_byte + idx) != 0u); }
        case DT_I64: {
            let w = (base_byte >> 2u) + (idx << 1u);
            let lo = read_u32_src(which, w);
            let hi = read_u32_src(which, w + 1u);
            let v = vec2<u32>(lo, hi);
            if ((hi & 0x80000000u) != 0u) { return -u64_to_f32(u64_sub(vec2<u32>(0u, 0u), v)); }
            return u64_to_f32(v);
        }
        case DT_U64: {
            let w = (base_byte >> 2u) + (idx << 1u);
            let lo = read_u32_src(which, w);
            let hi = read_u32_src(which, w + 1u);
            return u64_to_f32(vec2<u32>(lo, hi));
        }
        case DT_F64: {
            let w = (base_byte >> 2u) + (idx << 1u);
            return f64_bits_to_f32(vec2<u32>(read_u32_src(which, w), read_u32_src(which, w + 1u)));
        }
        default: { return 0.0; }
    }
}

fn load_i64_src(which: u32, base_byte: u32, dt: u32, idx: u32) -> vec2<u32> {
    switch (dt) {
        case DT_I64, DT_U64: {
            let w = (base_byte >> 2u) + (idx << 1u);
            return vec2<u32>(read_u32_src(which, w), read_u32_src(which, w + 1u));
        }
        case DT_I32: {
            let lo = read_u32_src(which, (base_byte >> 2u) + idx);
            return vec2<u32>(lo, select(0u, 0xffffffffu, (lo & 0x80000000u) != 0u));
        }
        case DT_U32: {
            return vec2<u32>(read_u32_src(which, (base_byte >> 2u) + idx), 0u);
        }
        case DT_I16: {
            let h = read_u16_src(which, base_byte + (idx << 1u));
            let s = select(0u, 0xffffffffu, h >= 32768u);
            return vec2<u32>(h | (s & 0xffff0000u), s);
        }
        case DT_U16: { return vec2<u32>(read_u16_src(which, base_byte + (idx << 1u)), 0u); }
        case DT_I8: {
            let b = read_byte_src(which, base_byte + idx);
            let s = select(0u, 0xffffffffu, b >= 128u);
            return vec2<u32>(b | (s & 0xffffff00u), s);
        }
        case DT_U8: { return vec2<u32>(read_byte_src(which, base_byte + idx), 0u); }
        case DT_BOOL: { return vec2<u32>(select(0u, 1u, read_byte_src(which, base_byte + idx) != 0u), 0u); }
        default: {
            let iv = i32(load_f32_src(which, base_byte, dt, idx));
            return vec2<u32>(bitcast<u32>(iv), select(0u, 0xffffffffu, iv < 0));
        }
    }
}

fn store_subword_atomic(widx: u32, shift: u32, mask_bits: u32, val: u32) {
    let keep = ~(mask_bits << shift);
    let ins = (val & mask_bits) << shift;
    var expected = atomicLoad(&buf_out[widx]);
    loop {
        let desired = (expected & keep) | ins;
        let res = atomicCompareExchangeWeak(&buf_out[widx], expected, desired);
        if (res.exchanged) { break; }
        expected = res.old_value;
    }
}

fn store_u32_out(widx: u32, val: u32) { atomicStore(&buf_out[widx], val); }

fn store_i64_out(base_byte: u32, dt: u32, idx: u32, v: vec2<u32>) {
    switch (dt) {
        case DT_I64, DT_U64: {
            let w = (base_byte >> 2u) + (idx << 1u);
            store_u32_out(w, v.x);
            store_u32_out(w + 1u, v.y);
        }
        case DT_I32, DT_U32: {
            store_u32_out((base_byte >> 2u) + idx, v.x);
        }
        case DT_I16, DT_U16: {
            let bo = base_byte + (idx << 1u);
            store_subword_atomic(bo >> 2u, (bo & 2u) * 8u, 0xffffu, v.x);
        }
        case DT_I8, DT_U8: {
            let bo = base_byte + idx;
            store_subword_atomic(bo >> 2u, (bo & 3u) * 8u, 0xffu, v.x);
        }
        case DT_BOOL: {
            let bo = base_byte + idx;
            let nz = select(0u, 1u, (v.x | v.y) != 0u);
            store_subword_atomic(bo >> 2u, (bo & 3u) * 8u, 0xffu, nz);
        }
        default: {
            let f = f32(bitcast<i32>(v.x));
            store_f32_out(base_byte, dt, idx, f);
        }
    }
}

fn store_f32_out(base_byte: u32, dt: u32, idx: u32, v: f32) {
    switch (dt) {
        case DT_F32: { store_u32_out((base_byte >> 2u) + idx, bitcast<u32>(v)); }
        case DT_F16: {
            let bo = base_byte + (idx << 1u);
            store_subword_atomic(bo >> 2u, (bo & 2u) * 8u, 0xffffu, f32_to_f16(v));
        }
        case DT_BF16: {
            let bo = base_byte + (idx << 1u);
            store_subword_atomic(bo >> 2u, (bo & 2u) * 8u, 0xffffu, f32_to_bf16(v));
        }
        case DT_F8_E4M3: {
            let bo = base_byte + idx;
            store_subword_atomic(bo >> 2u, (bo & 3u) * 8u, 0xffu, f32_to_f8_e4m3(v));
        }
        case DT_F8_E5M2: {
            let bo = base_byte + idx;
            store_subword_atomic(bo >> 2u, (bo & 3u) * 8u, 0xffu, f32_to_f8_e5m2(v));
        }
        case DT_I8: {
            let bo = base_byte + idx;
            let iv = i32(clamp(v, -128.0, 127.0));
            store_subword_atomic(bo >> 2u, (bo & 3u) * 8u, 0xffu, bitcast<u32>(iv));
        }
        case DT_U8: {
            let bo = base_byte + idx;
            store_subword_atomic(bo >> 2u, (bo & 3u) * 8u, 0xffu, u32(clamp(v, 0.0, 255.0)));
        }
        case DT_I16: {
            let bo = base_byte + (idx << 1u);
            let iv = i32(clamp(v, -32768.0, 32767.0));
            store_subword_atomic(bo >> 2u, (bo & 2u) * 8u, 0xffffu, bitcast<u32>(iv));
        }
        case DT_U16: {
            let bo = base_byte + (idx << 1u);
            store_subword_atomic(bo >> 2u, (bo & 2u) * 8u, 0xffffu, u32(clamp(v, 0.0, 65535.0)));
        }
        case DT_I32: { store_u32_out((base_byte >> 2u) + idx, bitcast<u32>(i32(v))); }
        case DT_U32: { store_u32_out((base_byte >> 2u) + idx, select(0u, u32(v), v > 0.0)); }
        case DT_BOOL: {
            let bo = base_byte + idx;
            store_subword_atomic(bo >> 2u, (bo & 3u) * 8u, 0xffu, select(1u, 0u, v == 0.0));
        }
        case DT_I64: {
            let hi = floor(abs(v) / 4294967296.0);
            let mag = vec2<u32>(u32(abs(v) - hi * 4294967296.0), u32(hi));
            let bits = select(mag, u64_sub(vec2<u32>(0u, 0u), mag), v < 0.0);
            let w = (base_byte >> 2u) + (idx << 1u);
            store_u32_out(w, bits.x);
            store_u32_out(w + 1u, bits.y);
        }
        case DT_U64: {
            let x = max(v, 0.0);
            let hi = floor(x / 4294967296.0);
            let w = (base_byte >> 2u) + (idx << 1u);
            store_u32_out(w, u32(x - hi * 4294967296.0));
            store_u32_out(w + 1u, u32(hi));
        }
        case DT_F64: {
            let bits = f32_to_f64_bits(v);
            let w = (base_byte >> 2u) + (idx << 1u);
            store_u32_out(w, bits.x);
            store_u32_out(w + 1u, bits.y);
        }
        default: {}
    }
}

// The type an integer goes through when the operand that is not copied has it: DT_F32, DT_F64 or none.
var<private> copy_via: u32 = DT_I64;

fn set_copy_via(x: u32, y: u32) {
    if (x == DT_F64 || y == DT_F64) { copy_via = DT_F64; }
    else if (!is_int_dt(x) || !is_int_dt(y)) { copy_via = DT_F32; }
}

// Copies and converts exactly. Arithmetic on F64 has F32 precision: WGSL has no f64.
fn copy_out(idx: u32, which: u32, base_byte: u32, dt: u32, src: u32) {
    let to_int = is_int_dt(sp.out_dt);
    if (is_int_dt(dt) && ((to_int && copy_via != DT_F32) || sp.out_dt == DT_F64)) {
        var v = load_i64_src(which, base_byte, dt, src);
        if (to_int && copy_via == DT_F64) {
            v = f64_bits_to_int64(int64_to_f64_bits(v, is_unsigned_dt(dt)), is_unsigned_dt(sp.out_dt) && sp.out_dt != DT_BOOL);
        }
        if (to_int) { store_i64_out(sp.out_off, sp.out_dt, idx, v); }
        else { store_i64_out(sp.out_off, DT_I64, idx, int64_to_f64_bits(v, is_unsigned_dt(dt))); }
    } else if (dt == DT_F64 && (to_int || sp.out_dt == DT_F64)) {
        let bits = load_i64_src(which, base_byte, DT_I64, src);
        if (sp.out_dt == DT_F64) { store_i64_out(sp.out_off, DT_I64, idx, bits); }
        else if (sp.out_dt == DT_BOOL) { store_i64_out(sp.out_off, DT_BOOL, idx, vec2<u32>(bits.x, bits.y & 0x7fffffffu)); }
        else { store_i64_out(sp.out_off, sp.out_dt, idx, f64_bits_to_int64(bits, is_unsigned_dt(sp.out_dt))); }
    } else {
        store_f32_out(sp.out_off, sp.out_dt, idx, load_f32_src(which, base_byte, dt, src));
    }
}

var<private> sum_exact: bool = false;
var<private> sum_i: vec2<u32> = vec2<u32>(0u, 0u);
var<private> sum_f: f32 = 0.0;

fn sum_add(which: u32, base_byte: u32, dt: u32, src: u32) {
    if (sum_exact) { sum_i = u64_add(sum_i, load_i64_src(which, base_byte, dt, src)); }
    else { sum_f = sum_f + load_f32_src(which, base_byte, dt, src); }
}

fn sum_store(idx: u32) {
    if (sum_exact) { store_i64_out(sp.out_off, sp.out_dt, idx, sum_i); }
    else { store_f32_out(sp.out_off, sp.out_dt, idx, sum_f); }
}

fn strided_2(idx: u32) -> vec2<u32> {
    if (sp.rank == 0u) { return vec2<u32>(idx, idx); }
    var rem = idx;
    var oa = 0u;
    var ob = 0u;
    for (var d = i32(sp.rank) - 1; d >= 0; d = d - 1) {
        let ud = u32(d);
        let dim = sp_dim(ud);
        let c = rem % dim;
        rem = rem / dim;
        oa = oa + c * sp_left(ud);
        ob = ob + c * sp_right(ud);
    }
    return vec2<u32>(oa, ob);
}

fn u64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if ((b.x | b.y) == 0u) { return vec2<u32>(0u, 0u); }
    var q = vec2<u32>(0u, 0u);
    var r = vec2<u32>(0u, 0u);
    for (var bit = 63; bit >= 0; bit = bit - 1) {
        let ub = u32(bit);
        let in_bit = select((a.y >> (ub - 32u)) & 1u, (a.x >> ub) & 1u, ub < 32u);
        r = vec2<u32>((r.x << 1u) | in_bit, (r.y << 1u) | (r.x >> 31u));
        if (!u64_lt(r, b)) {
            r = u64_sub(r, b);
            if (ub < 32u) { q.x = q.x | (1u << ub); }
            else { q.y = q.y | (1u << (ub - 32u)); }
        }
    }
    return q;
}

fn i64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if ((b.x | b.y) == 0u) { return vec2<u32>(0u, 0u); }
    let na = (a.y & 0x80000000u) != 0u;
    let nb = (b.y & 0x80000000u) != 0u;
    let aa = select(a, u64_sub(vec2<u32>(0u, 0u), a), na);
    let bb = select(b, u64_sub(vec2<u32>(0u, 0u), b), nb);
    let q = u64_div(aa, bb);
    return select(q, u64_sub(vec2<u32>(0u, 0u), q), na != nb);
}

fn round_math(x: f32) -> f32 {
    if (sp.math_mode == 0u || sp.a_dt == DT_F64 || sp.b_dt == DT_F64 || sp.out_dt == DT_F64) { return x; }
    if (sp.math_mode == 1u) { let b = bitcast<u32>(x); return select(x, bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u), wg_isfinite(x)); }
    if (sp.math_mode == 2u) { return f16_to_f32(f32_to_f16(x)); }
    if (sp.math_mode == 3u) { return bf16_to_f32(f32_to_bf16(x)); }
    if (sp.math_mode == 4u) { return f8_e4m3_to_f32(f32_to_f8_e4m3(x)); }
    if (sp.math_mode == 5u) { return f8_e5m2_to_f32(f32_to_f8_e5m2(x)); }
    return x;
}

// WGSL defines pow() only for positive finite numbers.
fn pow_f32(x: f32, y: f32) -> f32 {
    if (y == 0.0 || x == 1.0) { return 1.0; }
    if (wg_isnan(x) || wg_isnan(y)) { return wg_nan(); }
    let odd = y == floor(y) && abs(y) < 16777216.0 && (i32(y) & 1) != 0;
    let neg = (bitcast<u32>(x) >> 31u) != 0u;
    var mag: f32;
    if (x == 0.0 || !wg_isfinite(x) || !wg_isfinite(y)) {
        if (x == -1.0) { return 1.0; }
        mag = select(0.0, wg_inf(), (abs(x) > 1.0) == (y > 0.0));
    } else {
        if (neg && y != floor(y)) { return wg_nan(); }
        mag = pow(abs(x), y);
    }
    return select(mag, -mag, neg && odd);
}

@compute @workgroup_size(256)
fn heme_elementwise(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x + gid3.y * 16776960u;
    if (gid >= sp.count) { return; }

    if (sp.op == OP_RAND_UNIFORM) {
        let seed_bits = vec2<u32>(bitcast<u32>(load_f32_src(0u, sp.a_off, sp.a_dt, 0u)), 0u);
        let ctr_bits = vec2<u32>(bitcast<u32>(load_f32_src(1u, sp.b_off, sp.b_dt, 0u)), 0u);
        let m1 = vec2<u32>(0x1ce4e5b9u, 0xbf58476du);
        let m2 = vec2<u32>(0x133111ebu, 0x94d049bbu);
        var base = u64_add(vec2<u32>(0x7f4a7c15u, 0x9e3779b9u), u64_mul(seed_bits, m1));
        base = u64_add(base, u64_mul(ctr_bits, m2));
        var z = u64_add(vec2<u32>(gid, 0u), base);
        let z30 = u64_shr(z, 30u);
        z = u64_mul(vec2<u32>(z.x ^ z30.x, z.y ^ z30.y), m1);
        let z27 = u64_shr(z, 27u);
        z = u64_mul(vec2<u32>(z.x ^ z27.x, z.y ^ z27.y), m2);
        let z31 = u64_shr(z, 31u);
        z = vec2<u32>(z.x ^ z31.x, z.y ^ z31.y);
        let top24 = u64_shr(z, 40u).x;
        let u = f32(top24) * 5.9604644775390625e-8;
        store_f32_out(sp.out_off, sp.out_dt, gid, u);
        return;
    }

    if (sp.op == OP_SELECT) {
        var ia = gid; var ib = gid; var ic = gid;
        if (sp.rank > 0u) {
            var rem = gid;
            ia = 0u; ib = 0u; ic = 0u;
            for (var d = i32(sp.rank) - 1; d >= 0; d = d - 1) {
                let ud = u32(d);
                let dim = sp_dim(ud);
                let c = rem % dim;
                rem = rem / dim;
                ia = ia + c * sp_left(ud);
                ib = ib + c * sp_right(ud);
                ic = ic + c * sp_left(ud + 8u);
            }
        }
        let cond = !(load_f32_src(0u, sp.a_off, sp.a_dt, ia) == 0.0); // `!=` can be false for NaN
        set_copy_via(sp.b_dt, sp.c_dt);
        if (cond) { copy_out(gid, 1u, sp.b_off, sp.b_dt, ib); }
        else { copy_out(gid, 2u, sp.c_off, sp.c_dt, ic); }
        return;
    }

    if (sp.op == OP_COPY) { copy_out(gid, 0u, sp.a_off, sp.a_dt, gid); return; }
    let is_un = (sp.op >= OP_NEG && sp.op <= OP_POSITIVE) || (sp.op >= OP_ABS && sp.op <= OP_GELU);
    if (is_un) {
        let to_int = sp.op == OP_NEG || sp.op == OP_SQUARE || sp.op == OP_RELU || sp.op == OP_POSITIVE || sp.op == OP_ABS ||
                     sp.op == OP_SIGN || sp.op == OP_FLOOR || sp.op == OP_CEIL || sp.op == OP_ROUND;
        if (to_int && is_int_dt(sp.a_dt) && is_int_dt(sp.out_dt)) {
            let x = load_i64_src(0u, sp.a_off, sp.a_dt, gid);
            var y = x;
            let is_neg = !(is_unsigned_dt(sp.a_dt) && is_unsigned_dt(sp.out_dt)) && ((x.y & 0x80000000u) != 0u);
            let is_pos = !is_neg && ((x.x | x.y) != 0u);
            if (sp.op == OP_NEG) { y = u64_sub(vec2<u32>(0u, 0u), x); }
            else if (sp.op == OP_ABS) { y = select(x, u64_sub(vec2<u32>(0u, 0u), x), is_neg); }
            else if (sp.op == OP_RELU) { y = select(x, vec2<u32>(0u, 0u), is_neg); }
            else if (sp.op == OP_POSITIVE) { y = vec2<u32>(select(0u, 1u, is_pos), 0u); }
            else if (sp.op == OP_SQUARE) { y = u64_mul(x, x); }
            else if (sp.op == OP_SIGN) {
                if (is_neg) { y = vec2<u32>(0xffffffffu, 0xffffffffu); }
                else if ((x.x | x.y) != 0u) { y = vec2<u32>(1u, 0u); }
                else { y = vec2<u32>(0u, 0u); }
            }
            store_i64_out(sp.out_off, sp.out_dt, gid, y);
            return;
        }
        let x = load_f32_src(0u, sp.a_off, sp.a_dt, gid);
        var y = x;
        switch (sp.op) {
            case OP_NEG: { y = -x; }
            case OP_SQUARE: { y = x * x; }
            case OP_SQRT: { y = sqrt(x); }
            case OP_EXP: { y = exp(x); }
            case OP_LOG: { y = log(x); }
            case OP_TANH: { y = tanh(x); }
            case OP_SIGMOID: { y = 1.0 / (1.0 + exp(-x)); }
            case OP_SOFTPLUS: { y = select(log(1.0 + exp(x)), x, x > 20.0); }
            case OP_RELU: { y = select(x, 0.0, x < 0.0); }
            case OP_POSITIVE: { y = select(0.0, 1.0, x > 0.0); }
            case OP_ABS: { y = abs(x); }
            case OP_SIGN: { y = select(select(select(0.0, -1.0, x < 0.0), 1.0, x > 0.0), x, wg_isnan(x)); }
            case OP_SIN: { y = sin(x); }
            case OP_COS: { y = cos(x); }
            case OP_ERF: { y = erf_approx(x); }
            case OP_RSQRT: { y = inverseSqrt(x); }
            case OP_FLOOR: { y = floor(x); }
            case OP_CEIL: { y = ceil(x); }
            case OP_ROUND: { // halves away from zero; WGSL round() goes to even
                let t = trunc(x);
                y = select(t, t + sign(x), abs(x - t) >= 0.5);
            }
            case OP_SILU: { y = x / (1.0 + exp(-x)); }
            case OP_GELU: { y = 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865475)); }
            default: {}
        }
        store_f32_out(sp.out_off, sp.out_dt, gid, y);
        return;
    }

    let ab = strided_2(gid);
    let is_cmp = sp.op >= OP_EQ && sp.op <= OP_GE;
    if (is_int_dt(sp.a_dt) && is_int_dt(sp.b_dt) && (is_cmp || is_int_dt(sp.out_dt))) {
        let a = load_i64_src(0u, sp.a_off, sp.a_dt, ab.x);
        let b = load_i64_src(1u, sp.b_off, sp.b_dt, ab.y);
        let uns = is_unsigned_dt(sp.a_dt) && is_unsigned_dt(sp.b_dt) && (is_cmp || is_unsigned_dt(sp.out_dt));
        let lt = select(i64_lt(a, b), u64_lt(a, b), uns);
        let gt = select(i64_lt(b, a), u64_lt(b, a), uns);
        let eq = (a.x == b.x) && (a.y == b.y);
        var y = vec2<u32>(0u, 0u);
        switch (sp.op) {
            case OP_ADD: { y = u64_add(a, b); }
            case OP_SUB: { y = u64_sub(a, b); }
            case OP_MUL: { y = u64_mul(a, b); }
            case OP_DIV: { y = select(i64_div(a, b), u64_div(a, b), uns); }
            case OP_MAX: { y = select(b, a, gt); }
            case OP_MIN: { y = select(b, a, lt); }
            case OP_POW: {
                var base = a;
                var e = b;
                if (uns || (b.y & 0x80000000u) == 0u) { y = vec2<u32>(1u, 0u); }
                else { e = vec2<u32>(0u, 0u); }
                while ((e.x | e.y) != 0u) {
                    if ((e.x & 1u) != 0u) { y = u64_mul(y, base); }
                    base = u64_mul(base, base);
                    e = u64_shr(e, 1u);
                }
            }
            case OP_EQ: { y = vec2<u32>(select(0u, 1u, eq), 0u); }
            case OP_NE: { y = vec2<u32>(select(0u, 1u, !eq), 0u); }
            case OP_LT: { y = vec2<u32>(select(0u, 1u, lt), 0u); }
            case OP_LE: { y = vec2<u32>(select(0u, 1u, lt || eq), 0u); }
            case OP_GT: { y = vec2<u32>(select(0u, 1u, gt), 0u); }
            case OP_GE: { y = vec2<u32>(select(0u, 1u, gt || eq), 0u); }
            default: {}
        }
        store_i64_out(sp.out_off, sp.out_dt, gid, y);
        return;
    }

    let a = load_f32_src(0u, sp.a_off, sp.a_dt, ab.x);
    let b = load_f32_src(1u, sp.b_off, sp.b_dt, ab.y);
    var y = 0.0;
    switch (sp.op) {
        case OP_ADD: { y = a + b; }
        case OP_SUB: { y = a - b; }
        case OP_MUL: { y = a * b; }
        case OP_DIV: { y = a / b; }
        case OP_POW: { y = pow_f32(a, b); }
        case OP_MAX: { y = select(max(a, b), wg_nan(), wg_isnan(a) || wg_isnan(b)); }
        case OP_MIN: { y = select(min(a, b), wg_nan(), wg_isnan(a) || wg_isnan(b)); }
        case OP_EQ: { y = select(0.0, 1.0, a == b); }
        case OP_NE: { y = select(1.0, 0.0, a == b); } // `!=` can be false for NaN
        case OP_LT: { y = select(0.0, 1.0, a < b); }
        case OP_LE: { y = select(0.0, 1.0, a <= b); }
        case OP_GT: { y = select(0.0, 1.0, a > b); }
        case OP_GE: { y = select(0.0, 1.0, a >= b); }
        default: {}
    }
    store_f32_out(sp.out_off, sp.out_dt, gid, y);
}

var<workgroup> sA: array<f32, 272>;
var<workgroup> sB: array<f32, 272>;

// 100% WGSL-uniform float tiled GEMM: `sp` is `var<uniform>` and there are ZERO non-uniform
// returns before `workgroupBarrier()` (accepted cleanly by both Tint/Dawn and Naga/wgpu-native).
@compute @workgroup_size(16, 16, 1)
fn heme_gemm(@builtin(workgroup_id) wgid: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
    let M = sp.rows;
    let N = sp.cols;
    let K = sp.inner;
    let batch = wgid.z;
    let batches = sp.count / (M * N);
    let in_batch = batch < batches;

    var a_batch = 0u;
    var b_batch = 0u;
    if (in_batch && sp.rank > 0u) {
        let ab = strided_2(batch);
        a_batch = ab.x;
        b_batch = ab.y;
    }
    let a_base = a_batch * M * K;
    let b_base = b_batch * K * N;
    let o_base = batch * M * N;

    let row = wgid.y * 16u + lid.y;
    let col = wgid.x * 16u + lid.x;

    var acc = 0.0;
    for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
        let ak = k0 + lid.x;
        let bk = k0 + lid.y;
        sA[lid.y * 17u + lid.x] = select(0.0, round_math(load_f32_src(0u, sp.a_off, sp.a_dt, a_base + row * K + ak)), in_batch && row < M && ak < K);
        sB[lid.y * 17u + lid.x] = select(0.0, round_math(load_f32_src(1u, sp.b_off, sp.b_dt, b_base + bk * N + col)), in_batch && bk < K && col < N);
        workgroupBarrier();
        for (var k = 0u; k < 16u; k = k + 1u) {
            acc = fma(sA[lid.y * 17u + k], sB[k * 17u + lid.x], acc);
        }
        workgroupBarrier();
    }
    if (in_batch && row < M && col < N) {
        store_f32_out(sp.out_off, sp.out_dt, o_base + row * N + col, acc);
    }
}

// Separate barrier-free exact 64-bit integer matmul entry point.
@compute @workgroup_size(16, 16, 1)
fn heme_gemm_int(@builtin(workgroup_id) wgid: vec3<u32>,
                 @builtin(local_invocation_id) lid: vec3<u32>) {
    let M = sp.rows;
    let N = sp.cols;
    let K = sp.inner;
    let batch = wgid.z;
    let batches = sp.count / (M * N);
    if (batch >= batches) { return; }
    let row = wgid.y * 16u + lid.y;
    let col = wgid.x * 16u + lid.x;
    if (row >= M || col >= N) { return; }
    var a_batch = 0u;
    var b_batch = 0u;
    if (sp.rank > 0u) {
        let ab = strided_2(batch);
        a_batch = ab.x;
        b_batch = ab.y;
    }
    let a_base = a_batch * M * K;
    let b_base = b_batch * K * N;
    let o_base = batch * M * N;
    var acc = vec2<u32>(0u, 0u);
    for (var k = 0u; k < K; k = k + 1u) {
        let va = load_i64_src(0u, sp.a_off, sp.a_dt, a_base + row * K + k);
        let vb = load_i64_src(1u, sp.b_off, sp.b_dt, b_base + k * N + col);
        acc = u64_add(acc, u64_mul(va, vb));
    }
    store_i64_out(sp.out_off, sp.out_dt, o_base + row * N + col, acc);
}

@compute @workgroup_size(256)
fn heme_reduce(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let out_idx = gid3.x + gid3.y * 16776960u;
    if (out_idx >= sp.count) { return; }
    let cols = sp.cols;
    let inner = sp.inner;
    let outer = out_idx / inner;
    let ii = out_idx % inner;
    let base = outer * cols * inner + ii;

    let is_arg = sp.op == OP_ARGMAX || sp.op == OP_ARGMIN;
    if (is_int_dt(sp.a_dt) && (is_int_dt(sp.out_dt) || is_arg)) {
        let uns = is_unsigned_dt(sp.a_dt) && (is_arg || is_unsigned_dt(sp.out_dt));
        if (sp.op == OP_SUM || sp.op == OP_MEAN) {
            var acc = vec2<u32>(0u, 0u);
            for (var c = 0u; c < cols; c = c + 1u) {
                acc = u64_add(acc, load_i64_src(0u, sp.a_off, sp.a_dt, base + c * inner));
            }
            if (sp.op == OP_MEAN) {
                let dv = vec2<u32>(cols, 0u);
                acc = select(i64_div(acc, dv), u64_div(acc, dv), uns);
            }
            store_i64_out(sp.out_off, sp.out_dt, out_idx, acc);
            return;
        }
        if (sp.op == OP_REDUCE_PROD) {
            var acc = vec2<u32>(1u, 0u);
            for (var c = 0u; c < cols; c = c + 1u) {
                acc = u64_mul(acc, load_i64_src(0u, sp.a_off, sp.a_dt, base + c * inner));
            }
            store_i64_out(sp.out_off, sp.out_dt, out_idx, acc);
            return;
        }
        var best = load_i64_src(0u, sp.a_off, sp.a_dt, base);
        var best_i = 0u;
        let is_max = (sp.op == OP_REDUCE_MAX) || (sp.op == OP_ARGMAX);
        for (var c = 1u; c < cols; c = c + 1u) {
            let v = load_i64_src(0u, sp.a_off, sp.a_dt, base + c * inner);
            let better = select(select(i64_lt(v, best), u64_lt(v, best), uns),
                                select(i64_lt(best, v), u64_lt(best, v), uns), is_max);
            if (better) { best = v; best_i = c; }
        }
        if (is_arg) {
            store_i64_out(sp.out_off, sp.out_dt, out_idx, vec2<u32>(best_i, 0u));
        } else {
            store_i64_out(sp.out_off, sp.out_dt, out_idx, best);
        }
        return;
    }

    if (sp.op == OP_SUM || sp.op == OP_MEAN) {
        var s = 0.0;
        for (var c = 0u; c < cols; c = c + 1u) {
            s = s + load_f32_src(0u, sp.a_off, sp.a_dt, base + c * inner);
        }
        store_f32_out(sp.out_off, sp.out_dt, out_idx, select(s, s / f32(cols), sp.op == OP_MEAN));
        return;
    }
    if (sp.op == OP_REDUCE_PROD) {
        var p = 1.0;
        for (var c = 0u; c < cols; c = c + 1u) {
            p = p * load_f32_src(0u, sp.a_off, sp.a_dt, base + c * inner);
        }
        store_f32_out(sp.out_off, sp.out_dt, out_idx, p);
        return;
    }
    var best = load_f32_src(0u, sp.a_off, sp.a_dt, base);
    var best_i = 0u;
    let is_max = (sp.op == OP_REDUCE_MAX) || (sp.op == OP_ARGMAX);
    for (var c = 1u; c < cols; c = c + 1u) {
        let v = load_f32_src(0u, sp.a_off, sp.a_dt, base + c * inner);
        if (!is_arg && wg_isnan(v) && !wg_isnan(best)) { best = v; best_i = c; }
        else if (!wg_isnan(best) && ((is_max && v > best) || (!is_max && v < best))) { best = v; best_i = c; }
    }
    if (is_arg) {
        store_i64_out(sp.out_off, sp.out_dt, out_idx, vec2<u32>(best_i, 0u));
    } else {
        store_f32_out(sp.out_off, sp.out_dt, out_idx, best);
    }
}

@compute @workgroup_size(256)
fn heme_log_softmax(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let row_id = gid3.x + gid3.y * 16776960u;
    let cols = sp.cols;
    let inner = sp.inner;
    if (row_id >= sp.count / cols) { return; }
    let outer = row_id / inner;
    let ii = row_id % inner;
    let base = outer * cols * inner + ii;

    var mx = -wg_inf();
    for (var c = 0u; c < cols; c = c + 1u) {
        let v = load_f32_src(0u, sp.a_off, sp.a_dt, base + c * inner);
        mx = select(max(mx, v), wg_nan(), wg_isnan(v) || wg_isnan(mx));
    }
    var se = 0.0;
    for (var c = 0u; c < cols; c = c + 1u) {
        se = se + exp(load_f32_src(0u, sp.a_off, sp.a_dt, base + c * inner) - mx);
    }
    let lse = mx + log(se);
    for (var c = 0u; c < cols; c = c + 1u) {
        let v = load_f32_src(0u, sp.a_off, sp.a_dt, base + c * inner);
        store_f32_out(sp.out_off, sp.out_dt, base + c * inner, v - lse);
    }
}

@compute @workgroup_size(256)
fn heme_structural(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x + gid3.y * 16776960u;
    if (gid >= sp.count) { return; }

    if (sp.op == OP_GATHER) {
        var rem = gid;
        var src = 0u;
        for (var d = i32(sp.rank) - 1; d >= 0; d = d - 1) {
            let ud = u32(d);
            let dim = sp_dim(ud);
            let c = rem % dim;
            rem = rem / dim;
            src = src + c * sp_left(ud);
        }
        copy_out(gid, 0u, sp.a_off, sp.a_dt, src);
        return;
    }
    if (sp.op == OP_SLICE) {
        let inner = sp.inner; let cols = sp.cols;
        let in_dim = sp_left(0u); let start = sp_left(1u); let step = sp_left(2u);
        let outer = gid / (cols * inner);
        let rem = gid % (cols * inner);
        let c = rem / inner; let ii = rem % inner;
        let src = (outer * in_dim + start + c * step) * inner + ii;
        copy_out(gid, 0u, sp.a_off, sp.a_dt, src);
        return;
    }
    if (sp.op == OP_CONCAT) {
        let inner = sp.inner; let a_len = sp_left(0u); let b_len = sp_left(1u);
        let tot = a_len + b_len;
        let outer = gid / (tot * inner);
        let rem = gid % (tot * inner);
        let c = rem / inner; let ii = rem % inner;
        set_copy_via(sp.a_dt, sp.b_dt);
        if (c < a_len) { copy_out(gid, 0u, sp.a_off, sp.a_dt, (outer * a_len + c) * inner + ii); }
        else { copy_out(gid, 1u, sp.b_off, sp.b_dt, (outer * b_len + (c - a_len)) * inner + ii); }
        return;
    }
    if (sp.op == OP_PAD) {
        let in_cols = sp.cols; let inner = sp.inner;
        let before = sp_left(0u); let after = sp_left(1u); let mode = sp_left(2u);
        let out_cols = in_cols + before + after;
        let outer = gid / (out_cols * inner);
        let rem = gid % (out_cols * inner);
        let oc = rem / inner; let ii = rem % inner;
        var ic = oc - before;
        if (oc < before || oc >= before + in_cols) {
            if (mode == 0u) {
                let fill = bitcast<f32>(sp.flags_lo);
                let as_int = is_int_dt(sp.a_dt) && is_int_dt(sp.out_dt); // 0.5 is false
                store_f32_out(sp.out_off, sp.out_dt, gid, select(fill, trunc(fill), as_int));
                return;
            }
            if (mode == 1u) { ic = select(2u * in_cols - 2u - (oc - before), before - oc, oc < before); }
            else { ic = select(in_cols - 1u, 0u, oc < before); }
        }
        copy_out(gid, 0u, sp.a_off, sp.a_dt, (outer * in_cols + ic) * inner + ii);
        return;
    }
    if (sp.op == OP_UNFOLD) {
        let H = sp_dim(1u); let W = sp_dim(2u); let C = sp_dim(3u);
        let kh = sp_left(0u); let kw = sp_left(1u); let sh = sp_left(2u); let ph = sp_left(3u);
        let has_ext = (sp_left(4u) | sp_left(5u) | sp_left(6u) | sp_left(7u)) != 0u;
        let sw = select(sh, select(sh, sp_left(4u), sp_left(4u) != 0u), has_ext);
        let pw = select(ph, sp_left(5u), has_ext);
        let dh = select(1u, select(1u, sp_left(6u), sp_left(6u) != 0u), has_ext);
        let dw = select(1u, select(1u, sp_left(7u), sp_left(7u) != 0u), has_ext);
        let oh = sp.rows; let ow = sp.cols; let K = kh * kw * C;
        let m = gid / K; let k = gid % K;
        let b = m / (oh * ow); let rem = m % (oh * ow);
        let oy = rem / ow; let ox = rem % ow;
        let ky = k / (kw * C); let remk = k % (kw * C);
        let kx = remk / C; let ch = remk % C;
        let iy = i32(oy * sh + ky * dh) - i32(ph);
        let ix = i32(ox * sw + kx * dw) - i32(pw);
        if (iy >= 0 && u32(iy) < H && ix >= 0 && u32(ix) < W) {
            copy_out(gid, 0u, sp.a_off, sp.a_dt, (((b * H + u32(iy)) * W + u32(ix)) * C + ch));
        } else {
            store_f32_out(sp.out_off, sp.out_dt, gid, 0.0);
        }
        return;
    }
    if (sp.op == OP_FOLD) {
        let H = sp_dim(1u); let W = sp_dim(2u); let C = sp_dim(3u);
        let kh = sp_left(0u); let kw = sp_left(1u); let sh = sp_left(2u); let ph = sp_left(3u);
        let has_ext = (sp_left(4u) | sp_left(5u) | sp_left(6u) | sp_left(7u)) != 0u;
        let sw = select(sh, select(sh, sp_left(4u), sp_left(4u) != 0u), has_ext);
        let pw = select(ph, sp_left(5u), has_ext);
        let dh = select(1u, select(1u, sp_left(6u), sp_left(6u) != 0u), has_ext);
        let dw = select(1u, select(1u, sp_left(7u), sp_left(7u) != 0u), has_ext);
        let oh = sp.rows; let ow = sp.cols; let K = kh * kw * C;
        var tmp = gid;
        let ch = tmp % C; tmp = tmp / C;
        let ix = tmp % W; tmp = tmp / W;
        let iy = tmp % H; let b = tmp / H;
        sum_exact = is_int_dt(sp.a_dt) && is_int_dt(sp.out_dt);
        for (var ky = kh - 1u; ky < kh; ky = ky - 1u) { // the order of the other backends
            let ny = i32(iy) + i32(ph) - i32(ky * dh);
            if (ny < 0 || (u32(ny) % sh) != 0u) { continue; }
            let oy = u32(ny) / sh;
            if (oy >= oh) { continue; }
            for (var kx = kw - 1u; kx < kw; kx = kx - 1u) {
                let nx = i32(ix) + i32(pw) - i32(kx * dw);
                if (nx < 0 || (u32(nx) % sw) != 0u) { continue; }
                let ox = u32(nx) / sw;
                if (ox >= ow) { continue; }
                sum_add(0u, sp.a_off, sp.a_dt, ((b * oh + oy) * ow + ox) * K + (ky * kw + kx) * C + ch);
            }
        }
        sum_store(gid);
    }
}

// An integer that orders values of any type exactly, best first. NaN is 0, the worst.
fn topk_key(idx: u32, largest: bool) -> vec2<u32> {
    var key: vec2<u32>;
    if (is_int_dt(sp.a_dt)) {
        key = load_i64_src(0u, sp.a_off, sp.a_dt, idx);
        if (!is_unsigned_dt(sp.a_dt)) { key.y = key.y ^ 0x80000000u; }
    } else {
        let is_f64 = sp.a_dt == DT_F64;
        if (is_f64) { key = load_i64_src(0u, sp.a_off, DT_I64, idx); }
        else { key = vec2<u32>(0u, bitcast<u32>(load_f32_src(0u, sp.a_off, sp.a_dt, idx))); }
        if (u64_lt(vec2<u32>(0u, select(0x7f800000u, 0x7ff00000u, is_f64)), vec2<u32>(key.x, key.y & 0x7fffffffu))) {
            return vec2<u32>(0u, 0u);
        }
        if (key.x == 0u && key.y == 0x80000000u) { key.y = 0u; } // -0 equals 0
        key = select(vec2<u32>(key.x, key.y | 0x80000000u), ~key, (key.y >> 31u) != 0u);
    }
    return select(~key, key, largest);
}

fn topk_better(ka: vec2<u32>, ia: u32, kb: vec2<u32>, ib: u32) -> bool {
    return select(u64_lt(kb, ka), ia < ib, all(ka == kb));
}

// An index, or 2^64 - 1 if the operand is not a whole number.
fn load_index(idx: u32) -> vec2<u32> {
    if (is_int_dt(sp.b_dt)) { return load_i64_src(1u, sp.b_off, sp.b_dt, idx); }
    var bits: vec2<u32>;
    if (sp.b_dt == DT_F64) { bits = load_i64_src(1u, sp.b_off, DT_I64, idx); }
    else { bits = f32_to_f64_bits(load_f32_src(1u, sp.b_off, sp.b_dt, idx)); }
    if (bits.x == 0u && bits.y == 0x80000000u) { return vec2<u32>(0u, 0u); } // -0
    let n = f64_bits_to_int64(bits, false);
    return select(vec2<u32>(0xffffffffu, 0xffffffffu), n, all(int64_to_f64_bits(n, false) == bits));
}

// Whether that index is d. The add loops test every index for every output element.
fn index_is(idx: u32, d: u32) -> bool {
    if (is_int_dt(sp.b_dt)) { return all(load_i64_src(1u, sp.b_off, sp.b_dt, idx) == vec2<u32>(d, 0u)); }
    if (sp.b_dt == DT_F64) {
        let bits = load_i64_src(1u, sp.b_off, DT_I64, idx);
        if (d == 0u) { return bits.x == 0u && (bits.y & 0x7fffffffu) == 0u; }
        return all(bits == int64_to_f64_bits(vec2<u32>(d, 0u), true));
    }
    return load_f32_src(1u, sp.b_off, sp.b_dt, idx) == f32(d) && u32(f32(d)) == d;
}

@compute @workgroup_size(256)
fn heme_indexing(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x + gid3.y * 16776960u;
    if (sp.op == OP_TOPK_INDICES) {
        let cols = sp.cols; let inner = sp.inner; let K = sp_left(0u);
        if (gid >= sp.rows * inner) { return; }
        let largest = sp.flags_lo != 0u;
        let outer = gid / inner; let ii = gid % inner;
        let in_base = outer * cols * inner + ii;
        let out_base = outer * K * inner + ii;
        var prev = vec2<u32>(0u, 0u);
        var prev_idx = 0u;
        var have_prev = false;
        for (var k = 0u; k < K; k = k + 1u) {
            var best = vec2<u32>(0u, 0u);
            var best_i = cols;
            for (var c = 0u; c < cols; c = c + 1u) {
                let v = topk_key(in_base + c * inner, largest);
                if (have_prev && !topk_better(prev, prev_idx, v, c)) { continue; }
                if (best_i == cols || topk_better(v, c, best, best_i)) { best = v; best_i = c; }
            }
            prev = best; prev_idx = best_i; have_prev = true;
            store_i64_out(sp.out_off, sp.out_dt, out_base + k * inner, vec2<u32>(best_i, 0u));
        }
        return;
    }
    if (gid >= sp.count) { return; }
    if (sp.op == OP_GATHER_AXIS) {
        let inner = sp.inner; let in_dim = sp_left(0u); let out_dim = sp.cols;
        let outer = gid / (out_dim * inner); let ii = gid % inner;
        let iv = load_index(gid);
        if (iv.y == 0u && iv.x < in_dim) {
            copy_out(gid, 0u, sp.a_off, sp.a_dt, (outer * in_dim + iv.x) * inner + ii);
        } else {
            store_f32_out(sp.out_off, sp.out_dt, gid, 0.0);
        }
        return;
    }
    if (sp.op == OP_INDEX_SELECT) {
        let inner = sp.inner; let in_dim = sp_left(0u); let idx_len = sp.cols;
        let outer = gid / (idx_len * inner); let rem = gid % (idx_len * inner);
        let c = rem / inner; let ii = rem % inner;
        let iv = load_index(c);
        if (iv.y == 0u && iv.x < in_dim) {
            copy_out(gid, 0u, sp.a_off, sp.a_dt, (outer * in_dim + iv.x) * inner + ii);
        } else {
            store_f32_out(sp.out_off, sp.out_dt, gid, 0.0);
        }
        return;
    }
    if (sp.op == OP_SCATTER_ADD) {
        let inner = sp.inner; let dst_dim = sp_left(0u); let src_dim = sp.cols;
        let outer = gid / (dst_dim * inner); let rem = gid % (dst_dim * inner);
        let d = rem / inner; let ii = rem % inner;
        sum_exact = is_int_dt(sp.a_dt) && is_int_dt(sp.c_dt) && is_int_dt(sp.out_dt);
        sum_add(0u, sp.a_off, sp.a_dt, gid);
        for (var s = 0u; s < src_dim; s = s + 1u) {
            let sidx = (outer * src_dim + s) * inner + ii;
            if (index_is(sidx, d)) { sum_add(2u, sp.c_off, sp.c_dt, sidx); }
        }
        sum_store(gid);
        return;
    }
    if (sp.op == OP_INDEX_ADD) {
        let inner = sp.inner; let dst_dim = sp_left(0u); let idx_len = sp.cols;
        let outer = gid / (dst_dim * inner); let rem = gid % (dst_dim * inner);
        let d = rem / inner; let ii = rem % inner;
        sum_exact = is_int_dt(sp.a_dt) && is_int_dt(sp.c_dt) && is_int_dt(sp.out_dt);
        sum_add(0u, sp.a_off, sp.a_dt, gid);
        for (var s = 0u; s < idx_len; s = s + 1u) {
            if (index_is(s, d)) {
                sum_add(2u, sp.c_off, sp.c_dt, (outer * idx_len + s) * inner + ii);
            }
        }
        sum_store(gid);
    }
}

@compute @workgroup_size(256)
fn heme_cast(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x + gid3.y * 16776960u;
    if (gid >= sp.count) { return; }
    if (sp.a_dt == DT_Q4_0) {
        let blk = gid >> 5u; let off = gid & 31u;
        let bo = sp.a_off + blk * 18u;
        let sh = read_byte_src(0u, bo) | (read_byte_src(0u, bo + 1u) << 8u);
        let sc = f16_to_f32(sh);
        let pk = read_byte_src(0u, bo + 2u + (off & 15u));
        let nib = select(pk >> 4u, pk & 0x0fu, off < 16u);
        store_f32_out(sp.out_off, sp.out_dt, gid, f32(i32(nib) - 8) * sc);
        return;
    }
    if (sp.a_dt == DT_Q4_NF4) {
        let blk = gid >> 5u; let off = gid & 31u;
        let bo = sp.a_off + blk * 18u;
        let sh = read_byte_src(0u, bo) | (read_byte_src(0u, bo + 1u) << 8u);
        let sc = f16_to_f32(sh);
        let pk = read_byte_src(0u, bo + 2u + (off >> 1u));
        let nib = select(pk & 0x0fu, pk >> 4u, (off & 1u) != 0u);
        store_f32_out(sp.out_off, sp.out_dt, gid, NF4_LUT[nib] * sc);
        return;
    }
    if (sp.a_dt == DT_Q8_0) {
        let blk = gid >> 5u; let off = gid & 31u;
        let bo = sp.a_off + blk * 34u;
        let sh = read_byte_src(0u, bo) | (read_byte_src(0u, bo + 1u) << 8u);
        let sc = f16_to_f32(sh);
        let q = read_byte_src(0u, bo + 2u + off);
        let qi = select(i32(q), i32(q) - 256, q >= 128u);
        store_f32_out(sp.out_off, sp.out_dt, gid, f32(qi) * sc);
        return;
    }
    copy_out(gid, 0u, sp.a_off, sp.a_dt, gid);
}

@compute @workgroup_size(256)
fn heme_qmatmul(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x + gid3.y * 16776960u;
    let M = sp.rows; let N = sp.cols; let K = sp.inner;
    if (gid >= M * N) { return; }
    let m = gid / N; let n = gid % N;
    let qk = sp.flags_lo;
    var acc = 0.0;
    if (qk == QUANT_Q4_0) {
        let nb = K >> 5u;
        for (var bi = 0u; bi < nb; bi = bi + 1u) {
            let bo = sp.b_off + (n * nb + bi) * 18u;
            let sc = f16_to_f32(read_byte_src(1u, bo) | (read_byte_src(1u, bo + 1u) << 8u));
            var bacc = 0.0;
            for (var j = 0u; j < 16u; j = j + 1u) {
                let pk = read_byte_src(1u, bo + 2u + j);
                let a0 = load_f32_src(0u, sp.a_off, sp.a_dt, m * K + bi * 32u + j);
                let a1 = load_f32_src(0u, sp.a_off, sp.a_dt, m * K + bi * 32u + 16u + j);
                bacc = fma(a0, f32(i32(pk & 0x0fu) - 8), fma(a1, f32(i32(pk >> 4u) - 8), bacc));
            }
            acc = fma(bacc, sc, acc);
        }
    } else if (qk == QUANT_Q8_0) {
        let nb = K >> 5u;
        for (var bi = 0u; bi < nb; bi = bi + 1u) {
            let bo = sp.b_off + (n * nb + bi) * 34u;
            let sc = f16_to_f32(read_byte_src(1u, bo) | (read_byte_src(1u, bo + 1u) << 8u));
            var bacc = 0.0;
            for (var j = 0u; j < 32u; j = j + 1u) {
                let q = read_byte_src(1u, bo + 2u + j);
                let qi = select(i32(q), i32(q) - 256, q >= 128u);
                bacc = fma(load_f32_src(0u, sp.a_off, sp.a_dt, m * K + bi * 32u + j), f32(qi), bacc);
            }
            acc = fma(bacc, sc, acc);
        }
    } else if (qk == QUANT_W4A16_NF4) {
        let nb = K >> 5u;
        for (var bi = 0u; bi < nb; bi = bi + 1u) {
            let bo = sp.b_off + (n * nb + bi) * 18u;
            let sc = f16_to_f32(read_byte_src(1u, bo) | (read_byte_src(1u, bo + 1u) << 8u));
            var bacc = 0.0;
            for (var j = 0u; j < 16u; j = j + 1u) {
                let pk = read_byte_src(1u, bo + 2u + j);
                let a0 = load_f32_src(0u, sp.a_off, sp.a_dt, m * K + bi * 32u + (j << 1u));
                let a1 = load_f32_src(0u, sp.a_off, sp.a_dt, m * K + bi * 32u + (j << 1u) + 1u);
                bacc = fma(a0, NF4_LUT[pk & 0x0fu], fma(a1, NF4_LUT[pk >> 4u], bacc));
            }
            acc = fma(bacc, sc, acc);
        }
    } else if (qk == QUANT_W4A16_INT4) {
        let gs = select(K, sp_left(0u), sp_left(0u) != 0u);
        let ng = K / gs;
        let k2 = K >> 1u;
        for (var g = 0u; g < ng; g = g + 1u) {
            let sc = load_f32_src(2u, sp.c_off, sp.c_dt, n * ng + g);
            var gacc = 0.0;
            for (var j = 0u; j < gs; j = j + 1u) {
                let k = g * gs + j;
                let pk = read_byte_src(1u, sp.b_off + n * k2 + (k >> 1u));
                let nib = select(pk & 0x0fu, pk >> 4u, (k & 1u) != 0u);
                gacc = fma(load_f32_src(0u, sp.a_off, sp.a_dt, m * K + k), f32(i32(nib) - 8), gacc);
            }
            acc = fma(gacc, sc, acc);
        }
    } else if (qk == QUANT_W8A8) {
        var iacc = 0;
        for (var k = 0u; k < K; k = k + 1u) {
            let ba = read_byte_src(0u, sp.a_off + m * K + k);
            let bw = read_byte_src(1u, sp.b_off + n * K + k);
            let qa = select(i32(ba), i32(ba) - 256, ba >= 128u);
            let qw = select(i32(bw), i32(bw) - 256, bw >= 128u);
            iacc = iacc + qa * qw;
        }
        let sa = select(load_f32_src(2u, sp.c_off, sp.c_dt, m), load_f32_src(2u, sp.c_off, sp.c_dt, 0u), sp.aux == 1u);
        let sw = select(load_f32_src(2u, sp.c_off, sp.c_dt, M + n), load_f32_src(2u, sp.c_off, sp.c_dt, 1u), sp.aux == 1u);
        acc = f32(iacc) * sa * sw;
    }
    store_f32_out(sp.out_off, sp.out_dt, gid, acc);
}

@compute @workgroup_size(256)
fn heme_conv3d(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x + gid3.y * 16776960u;
    if (gid >= sp.count) { return; }
    let D = sp_dim(1u); let H = sp_dim(2u); let W = sp_dim(3u); let C_in = sp_dim(4u);
    let oD = sp_dim(5u); let oH = sp_dim(6u); let oW = sp_dim(7u); let C_out = sp_dim(8u);
    let kD = sp_left(0u); let kH = sp_left(1u); let kW = sp_left(2u);
    let sd = sp_left(3u); let sh = sp_left(4u); let sw = sp_left(5u);
    let pd = sp_left(6u); let ph = sp_left(7u); let pw = sp_left(8u);
    let dd = sp_left(9u); let dh = sp_left(10u); let dw = sp_left(11u);
    let groups = select(1u, sp_left(12u), sp_left(12u) != 0u);
    let c_in_g = C_in / groups; let c_out_g = C_out / groups;

    let oc = gid % C_out;
    var m = gid / C_out;
    let ox = m % oW; m = m / oW;
    let oy = m % oH; m = m / oH;
    let oz = m % oD; let bn = m / oD;
    let grp = oc / c_out_g;

    var acc = select(0.0, load_f32_src(2u, sp.c_off, sp.c_dt, oc), sp.flags_lo != 0u);
    for (var kd = 0u; kd < kD; kd = kd + 1u) {
        let iz = i32(oz * sd + kd * dd) - i32(pd);
        if (iz < 0 || u32(iz) >= D) { continue; }
        for (var kh = 0u; kh < kH; kh = kh + 1u) {
            let iy = i32(oy * sh + kh * dh) - i32(ph);
            if (iy < 0 || u32(iy) >= H) { continue; }
            for (var kw = 0u; kw < kW; kw = kw + 1u) {
                let ix = i32(ox * sw + kw * dw) - i32(pw);
                if (ix < 0 || u32(ix) >= W) { continue; }
                let xb = (((bn * D + u32(iz)) * H + u32(iy)) * W + u32(ix)) * C_in + grp * c_in_g;
                let wb = (((kd * kH + kh) * kW + kw) * c_in_g) * C_out + oc;
                for (var ci = 0u; ci < c_in_g; ci = ci + 1u) {
                    acc = fma(load_f32_src(0u, sp.a_off, sp.a_dt, xb + ci),
                              load_f32_src(1u, sp.b_off, sp.b_dt, wb + ci * C_out), acc);
                }
            }
        }
    }
    store_f32_out(sp.out_off, sp.out_dt, gid, acc);
}

@compute @workgroup_size(256)
fn heme_grouped_gemm(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x + gid3.y * 16776960u;
    let T = sp.rows; let N = sp.cols; let K = sp.inner; let E = sp_dim(0u);
    if (gid >= T * N) { return; }
    let t = gid / N; let n = gid % N;
    let trans_b = sp.flags_lo != 0u;
    var ex = E;
    for (var e = 0u; e < E; e = e + 1u) {
        let lo = load_i64_src(2u, sp.c_off, sp.c_dt, e);
        let hi = load_i64_src(2u, sp.c_off, sp.c_dt, e + 1u);
        if (lo.y == 0u && hi.y == 0u && t >= lo.x && t < hi.x) { ex = e; break; }
    }
    var acc = 0.0;
    if (ex < E) {
        let wb = ex * K * N;
        for (var k = 0u; k < K; k = k + 1u) {
            let xv = load_f32_src(0u, sp.a_off, sp.a_dt, t * K + k);
            let wv = select(load_f32_src(1u, sp.b_off, sp.b_dt, wb + k * N + n),
                            load_f32_src(1u, sp.b_off, sp.b_dt, wb + n * K + k), trans_b);
            acc = fma(xv, wv, acc);
        }
    }
    store_f32_out(sp.out_off, sp.out_dt, gid, acc);
}

@compute @workgroup_size(64)
fn heme_paged_attn(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let row = gid3.x + gid3.y * 4194240u;
    let S = sp_dim(0u); let Hq = sp_dim(1u); let Hkv = sp_dim(2u); let Dh = sp_dim(3u);
    let num_blks = sp_dim(4u); let blk_sz = sp_dim(5u); let max_blks = sp_dim(6u); let win = sp_dim(7u);
    if (row >= S * Hq) { return; }
    let s = row / Hq; let h = row % Hq;
    let h_kv = h / (Hq / Hkv);
    var scale = bitcast<f32>(sp.flags_lo);
    if (scale == 0.0) { scale = inverseSqrt(f32(Dh)); }

    let ctx_v = load_i64_src(2u, sp.c_off, sp.c_dt, s);
    let q_off = row * Dh;
    if (ctx_v.y != 0u || ctx_v.x == 0u) {
        for (var d = 0u; d < Dh; d = d + 1u) { store_f32_out(sp.out_off, sp.out_dt, q_off + d, 0.0); }
        return;
    }
    let ctx_len = ctx_v.x;
    let start_tok = select(0u, ctx_len - win, win > 0u && ctx_len > win);
    let kv_plane = Hkv * blk_sz * Dh; // each block holds its keys, then its values

    var m_i = -wg_inf();
    var l_i = 0.0;
    var acc: array<f32, 256>;
    for (var d = 0u; d < Dh; d = d + 1u) { acc[d] = 0.0; }

    for (var tok = start_tok; tok < ctx_len; tok = tok + 1u) {
        let lb = tok / blk_sz; let bo = tok % blk_sz;
        if (lb >= max_blks) { continue; }
        let pb = load_i64_src(2u, sp.c_off, sp.c_dt, S + s * max_blks + lb);
        if (pb.y != 0u || pb.x >= num_blks) { continue; }
        let k_off = pb.x * 2u * kv_plane + (h_kv * blk_sz + bo) * Dh;
        let v_off = kv_plane + k_off;
        var dot = 0.0;
        for (var d = 0u; d < Dh; d = d + 1u) {
            dot = fma(load_f32_src(0u, sp.a_off, sp.a_dt, q_off + d),
                      load_f32_src(1u, sp.b_off, sp.b_dt, k_off + d), dot);
        }
        let sc = dot * scale;
        let m_new = select(m_i, sc, sc > m_i);
        let alpha = select(exp(m_i - m_new), 0.0, m_i == -wg_inf());
        let p = select(exp(sc - m_new), 0.0, sc == -wg_inf());
        l_i = l_i * alpha + p;
        for (var d = 0u; d < Dh; d = d + 1u) {
            acc[d] = fma(p, load_f32_src(1u, sp.b_off, sp.b_dt, v_off + d), acc[d] * alpha);
        }
        m_i = m_new;
    }
    let inv_l = select(1.0 / l_i, wg_nan(), l_i == 0.0);
    for (var d = 0u; d < Dh; d = d + 1u) {
        store_f32_out(sp.out_off, sp.out_dt, q_off + d, acc[d] * inv_l);
    }
}

fn wg_philox_uniform(seed: vec2<u32>, subseq: vec2<u32>, index: vec2<u32>) -> f32 {
    var c0 = index.x;
    var c1 = index.y ^ subseq.x;
    var k0 = seed.x;
    let k1 = seed.y ^ subseq.y;
    for (var round = 0u; round < 10u; round = round + 1u) {
        let prod = u64_mul(vec2<u32>(0xD256D193u, 0u), vec2<u32>(c0, 0u));
        c0 = prod.y ^ k0 ^ c1;
        c1 = prod.x;
        k0 = k0 + 0x9E3779B9u;
    }
    return f32((c0 ^ k1) >> 8u) * 5.9604644775390625e-8;
}

@compute @workgroup_size(64)
fn heme_flash_attn_varlen(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let row = gid3.x + gid3.y * 4194240u;
    let num_seqs = sp_dim(0u); let Hq = sp_dim(2u); let Hkv = sp_dim(3u); let Dh = sp_dim(4u);
    let total_q = sp_dim(5u); let total_k = sp_dim(6u); let win = sp_dim(7u);
    let causal = (sp.flags_hi & 1u) != 0u;
    if (row >= total_q * Hq) { return; }
    let tq_g = row / Hq; let h = row % Hq;
    let h_kv = h / (Hq / Hkv);
    let scale = select(inverseSqrt(f32(Dh)), bitcast<f32>(sp.flags_lo), sp.flags_lo != 0u);
    let dropout_p = bitcast<f32>(sp_left(0u));
    let dropout_seed = vec2<u32>(sp_left(1u), sp.pad0);
    let drop_scale = select(1.0, 1.0 / (1.0 - dropout_p), dropout_p > 0.0 && dropout_p < 1.0);

    var q_lo = 0u; var q_hi = 0u; var k_lo = 0u; var k_hi = 0u; var seq_id = 0u; var found = false;
    for (var s = 0u; s < num_seqs; s = s + 1u) {
        let ql = load_i64_src(2u, sp.c_off, sp.c_dt, s);
        let qh = load_i64_src(2u, sp.c_off, sp.c_dt, s + 1u);
        if (ql.y == 0u && qh.y == 0u && tq_g >= ql.x && tq_g < qh.x) {
            seq_id = s;
            q_lo = ql.x; q_hi = qh.x;
            k_lo = load_i64_src(2u, sp.c_off, sp.c_dt, (num_seqs + 1u) + s).x;
            k_hi = load_i64_src(2u, sp.c_off, sp.c_dt, (num_seqs + 1u) + s + 1u).x;
            found = true;
            break;
        }
    }
    let q_off = row * Dh;
    if (!found || k_hi <= k_lo) {
        for (var d = 0u; d < Dh; d = d + 1u) { store_f32_out(sp.out_off, sp.out_dt, q_off + d, 0.0); }
        return;
    }
    let seq_q = q_hi - q_lo; let seq_k = k_hi - k_lo;
    let local_q = tq_g - q_lo;
    let q_pos = local_q + select(0u, seq_k - seq_q, seq_k >= seq_q);
    let kv_plane = total_k * Hkv * Dh;
    let subseq = vec2<u32>(seq_id * Hq + h, 0u);

    var m_i = -wg_inf();
    var l_i = 0.0;
    var acc: array<f32, 256>;
    for (var d = 0u; d < Dh; d = d + 1u) { acc[d] = 0.0; }

    for (var lk = 0u; lk < seq_k; lk = lk + 1u) {
        if (causal && lk > q_pos) { break; }
        if (win > 0u) {
            if (lk + win <= q_pos) { continue; }
            if (!causal && q_pos + win <= lk) { continue; }
        }
        let tk_g = k_lo + lk;
        let k_off = (tk_g * Hkv + h_kv) * Dh;
        let v_off = kv_plane + k_off;
        var dot = 0.0;
        for (var d = 0u; d < Dh; d = d + 1u) {
            dot = fma(load_f32_src(0u, sp.a_off, sp.a_dt, q_off + d),
                      load_f32_src(1u, sp.b_off, sp.b_dt, k_off + d), dot);
        }
        let sc = dot * scale;
        let m_new = select(m_i, sc, sc > m_i);
        let alpha = select(exp(m_i - m_new), 0.0, m_i == -wg_inf());
        let p = select(exp(sc - m_new), 0.0, sc == -wg_inf());
        l_i = l_i * alpha + p;
        var w = p;
        if (dropout_p > 0.0) {
            let u = wg_philox_uniform(dropout_seed, subseq, vec2<u32>(local_q * seq_k + lk, 0u));
            w = select(p * drop_scale, 0.0, u < dropout_p);
        }
        for (var d = 0u; d < Dh; d = d + 1u) {
            let v = select(load_f32_src(1u, sp.b_off, sp.b_dt, v_off + d), 0.0, w == 0.0);
            acc[d] = fma(w, v, acc[d] * alpha);
        }
        m_i = m_new;
    }
    for (var d = 0u; d < Dh; d = d + 1u) {
        store_f32_out(sp.out_off, sp.out_dt, q_off + d, select(0.0, acc[d] / l_i, wg_isfinite(m_i)));
    }
}

@compute @workgroup_size(256)
fn heme_validate(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x + gid3.y * 16776960u;
    if (gid >= sp.count) { return; }
    var fin = true;
    var v = 0.0;
    if (sp.a_dt == DT_F64) {
        let w = (sp.a_off >> 2u) + (gid << 1u);
        let hi = read_u32_src(0u, w + 1u);
        fin = ((hi >> 20u) & 0x7ffu) != 0x7ffu;
        if (sp.aux != 0u && gid == 0u) { v = load_f32_src(0u, sp.a_off, sp.a_dt, gid); }
    } else {
        v = load_f32_src(0u, sp.a_off, sp.a_dt, gid);
        fin = wg_isfinite(v);
    }
    if (!fin) {
        atomicOr(&buf_out[0], 1u);
    }
    if (sp.aux != 0u && gid == 0u) {
        atomicStore(&buf_out[1], bitcast<u32>(v));
    }
}
)HEME_WGSL_END";
