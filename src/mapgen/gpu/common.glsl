// Shared by every shader of the GPU path (see gpu.cpp). The results must have
// the same bits as the CPU path (net.cpp), so:
//   - float controls: fp32 denormals kept, round to nearest even, signed zeros,
//     infinities and NaN kept (no x + 0 -> x style rewrites);
//   - every float temporary is `precise` (SPIR-V NoContraction: no fused
//     multiply-add, the order of the source is kept);
//   - division only through divRN (correctly rounded; GPU `/` may be 2.5 ULP off).
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 32);   // DenormPreserve
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4466], 4461, 32);   // SignedZeroInfNanPreserve
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4467], 4462, 32);   // RoundingModeRTE

/// a / b correctly rounded, the slow way (fp64; see divRN): for finite a >= 0,
/// b > 0. a - q * b is exact in double for every q near a / b (the product has
/// 48 bits, and the difference cancels), so the nearest q can be chosen by
/// comparing remainders.
float divRNWide(float a, float b) {
    precise float q = a / b;
    const double da = double(a), db = double(b);
    for (int i = 0; i < 8; ++i) {
        precise double r = da - double(q) * db;
        const float up = uintBitsToFloat(floatBitsToUint(q) + 1u);
        const float dn = uintBitsToFloat(floatBitsToUint(q) - 1u);
        precise double ru = da - double(up) * db;
        precise double rd = da - double(dn) * db;
        if (abs(ru) < abs(r) || (abs(ru) == abs(r) && (floatBitsToUint(up) & 1u) == 0u)) q = up;
        else if (abs(rd) < abs(r) || (abs(rd) == abs(r) && (floatBitsToUint(dn) & 1u) == 0u)) q = dn;
        else break;
    }
    return q;
}

/// Sign of a - b * m, m the midpoint between q and the next float up (bit
/// patterns of positive normal floats), in integers: a = ma 2^(ea-23),
/// m = (2 mq + 1) 2^(eq-24), b = mb 2^(eb-23), so compare ma 2^d with
/// (2 mq + 1) mb, d = ea - eq - eb + 24 (unbiased). 2 when d is out of range.
int cmpMid(uint ua, uint ub, uint uq) {
    const int d = int(ua >> 23) - int(uq >> 23) - int(ub >> 23) + 151;
    if (d < 1 || d > 31) return 2;
    const uint ma = (ua & 0x7fffffu) | 0x800000u, mb = (ub & 0x7fffffu) | 0x800000u, mq = (uq & 0x7fffffu) | 0x800000u;
    const uint lhi = ma >> uint(32 - d), llo = ma << uint(d);
    uint rhi, rlo;
    umulExtended(2u * mq + 1u, mb, rhi, rlo);
    if (lhi != rhi) return lhi > rhi ? 1 : -1;
    if (llo != rlo) return llo > rlo ? 1 : -1;
    return 0;
}

bool normalPos(uint u) { return u >= 0x00800000u && u < 0x7f800000u; }

/// a / b correctly rounded (round to nearest even), as the CPU's `/`, for
/// finite a >= 0, b > 0. The GPU quotient may be a few ULP off; it is moved
/// to the nearest float by exact integer comparisons with the midpoints to
/// its neighbours (fp64 is slow on most GPUs). Zero, denormal or extreme
/// operands go to divRNWide.
float divRN(float a, float b) {
    precise float q0 = a / b;
    uint uq = floatBitsToUint(q0);
    const uint ua = floatBitsToUint(a), ub = floatBitsToUint(b);
    if (!normalPos(ua) || !normalPos(ub) || !normalPos(uq) || uq == 0x00800000u || uq >= 0x7f000000u)
        return divRNWide(a, b);
    for (int i = 0; i < 8; ++i) {
        const int up = cmpMid(ua, ub, uq);
        const int dn = cmpMid(ua, ub, uq - 1u);
        if (up == 2 || dn == 2) return divRNWide(a, b);
        if (up > 0 || (up == 0 && (uq & 1u) != 0u)) uq += 1u;
        else if (dn < 0 || (dn == 0 && (uq & 1u) != 0u)) uq -= 1u;
        else break;
    }
    return uintBitsToFloat(uq);
}

/// q = x * inv rounded half away from zero, clamped to [-127, 127] (quant1).
int quant1(float x, float inv) {
    precise float v = x * inv;
    precise float r = v + (v < 0.0 ? -0.5 : 0.5);
    const float c = r > 127.0 ? 127.0 : (r < -127.0 ? -127.0 : r);
    return int(c);
}

/// sum of the products of the 4 signed bytes of a and b (exact). OM_DOT: the
/// GPU's packed dot product (VK_KHR_shader_integer_dot_product).
#ifdef OM_DOT
#extension GL_EXT_integer_dot_product : require
int dot4(uint a, uint b) { return dotPacked4x8EXT(int(a), int(b)); }
#else
int dot4(uint a, uint b) {
    const ivec4 x = ivec4(bitfieldExtract(int(a), 0, 8), bitfieldExtract(int(a), 8, 8), bitfieldExtract(int(a), 16, 8),
                          bitfieldExtract(int(a), 24, 8));
    const ivec4 y = ivec4(bitfieldExtract(int(b), 0, 8), bitfieldExtract(int(b), 8, 8), bitfieldExtract(int(b), 16, 8),
                          bitfieldExtract(int(b), 24, 8));
    return x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
}
#endif

/// The 4 signed bytes of a packed word.
ivec4 unpack4(uint u) {
    return ivec4(bitfieldExtract(int(u), 0, 8), bitfieldExtract(int(u), 8, 8), bitfieldExtract(int(u), 16, 8),
                 bitfieldExtract(int(u), 24, 8));
}

// GELU (geluOne in net.cpp): erf from Abramowitz and Stegun 7.1.26, own exp.
// Constants as bit patterns of the C++ float values (no literal parsing or
// constant folding that might round differently).
#define kLog2e uintBitsToFloat(0x3fb8aa3bu)
#define kLn2Hi uintBitsToFloat(0x3f317200u)
#define kLn2Lo uintBitsToFloat(0x35bfbe8eu)
#define kE2 uintBitsToFloat(0x3f000000u)
#define kE3 uintBitsToFloat(0x3e2aaaabu)
#define kE4 uintBitsToFloat(0x3d2aaaabu)
#define kE5 uintBitsToFloat(0x3c088889u)
#define kE6 uintBitsToFloat(0x3ab60b61u)
#define kE7 uintBitsToFloat(0x39500d01u)
#define kSqrtHalf uintBitsToFloat(0x3f3504f3u)
#define kP uintBitsToFloat(0x3ea7ba05u)
#define kA1 uintBitsToFloat(0x3f87dc22u)
#define kA2 uintBitsToFloat(0x3fba00e3u)
#define kA3 uintBitsToFloat(0x3fb5f0e3u)
#define kA4 uintBitsToFloat(0x3e91a98eu)
#define kA5 uintBitsToFloat(0x3e827906u)

float expNeg(float z) {
    precise float zl = z * kLog2e - 0.5;
    const int n = int(zl);
    const float nf = float(n);
    precise float r = (z - nf * kLn2Hi) - nf * kLn2Lo;
    precise float p = ((((((kE7 * r + kE6) * r + kE5) * r + kE4) * r + kE3) * r + kE2) * r + 1.0) * r + 1.0;
    const float scale = intBitsToFloat((n + 127) << 23);
    precise float e = p * scale;
    return e;
}

float geluOne(float x) {
    precise float a = abs(x) * kSqrtHalf;
    precise float den = 1.0 + kP * a;
    const float t = divRN(1.0, den);
    precise float z = -(a * a);
    const float e = expNeg(z < -87.0 ? -87.0 : z);
    precise float y = 1.0 - ((((kA1 * t - kA2) * t + kA3) * t - kA4) * t + kA5) * t * e;
    const float erf = x < 0.0 ? -y : y;
    precise float g = 0.5 * x * (1.0 + erf);
    return g;
}

// ---- windows (oml#19): a tensor holds n windows side by side in each
// channel plane, window i of level l (l halvings) at cells [off, off + H * W).
// wt[0] = n, then per level and window (off, H, W). One window = the plain
// tensor. Bound to every kernel (gpu.cpp sets it). ----
layout(std430, binding = 7) readonly buffer WinTab { uint wt[]; };
uint winN() { return wt[0]; }
uvec3 winAt(uint lvl, uint i) {
    const uint b = 1u + (lvl * wt[0] + i) * 3u;
    return uvec3(wt[b], wt[b + 1u], wt[b + 2u]);
}
/// The window holding cell p of level lvl (n is small: a linear search).
uint winOf(uint lvl, uint p) {
    const uint n = wt[0], b = 1u + lvl * n * 3u;
    uint i = 0u;
    while (i + 1u < n && p >= wt[b + (i + 1u) * 3u]) ++i;
    return i;
}
