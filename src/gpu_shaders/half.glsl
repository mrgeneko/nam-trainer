// Storage of the activation arrays (x, hpre, a, the skip accumulator, the skip gradient ds, dx, dh) as float32, or
// as IEEE half packed in pairs (HALF = 1, even channel counts only). Included after
// `#extension GL_GOOGLE_include_directive : require`. Arrays are declared as uint[] and read and written through
// these macros; arithmetic is float32 either way.
//
// Index space: element f of an array is float f of the float32 layout, or half f of the half layout, which holds the
// pair (f, f+1) in uint f/2 (f even). An array's bytes start at its bound offset, so the half layout takes half the
// bytes of the float32 one and the example stride in elements doubles (shaders scale `p.as` by 2). Arrays that stay float32 (the
// input audio, the FiLM gains and biases, the head's output) use the plain stride `p.as`.
layout(constant_id = 1) const uint HALF = 0;

// float32 rounded to the 11 significant bits of a half (to nearest: Veltkamp's splitting; `precise` keeps the compiler
// from simplifying it). packHalf2x16 may round toward zero (it does on RADV, which shrank every stored value and biased
// the sums), but is exact on a value that is already a half, so storing goes through this first. Magnitudes below the
// smallest normal half (6.1e-5) lose a few more bits to the pack's rounding: an absolute error of at most 6e-8.
float rn11(float f) {
    precise float t = f * 8193.0;
    precise float d = t - f;
    precise float r = t - d;
    return r;
}
uint pack2(vec2 v) { return packHalf2x16(vec2(rn11(v.x), rn11(v.y))); }

#define LD(b, i) (HALF != 0u ? unpackHalf2x16(b[(i) >> 1u])[(i) & 1u] : uintBitsToFloat(b[i]))
// a pair (i even) as a vec2; the second element only when valid
#define LD2(b, i) (HALF != 0u ? unpackHalf2x16(b[(i) >> 1u]) : vec2(uintBitsToFloat(b[i]), uintBitsToFloat(b[(i) + 1u])))
// store the pair v at i (even): one uint when half
#define ST2(b, i, v) { if (HALF != 0u) b[(i) >> 1u] = pack2(v); else { b[i] = floatBitsToUint((v).x); b[(i) + 1u] = floatBitsToUint((v).y); } }
// store a row of n floats arr[0..n) at i (even), n even when half
#define STROW(b, i, arr, n) for (uint q_ = 0u; q_ < (n); q_ += 2u) { if (q_ + 1u < (n)) { vec2 v_ = vec2(arr[q_], arr[q_ + 1u]); ST2(b, (i) + q_, v_); } else b[(i) + q_] = floatBitsToUint(arr[q_]); }
// element i alone, and the pair (i, i + 1) when i + 1 < n (the second is 0 otherwise)
#define LDP(b, i, n) ((i) + 1u < (n) ? LD2(b, i) : vec2(LD(b, i), 0.0))

// float32 value a half store would keep (for computing from what is stored)
float rnd(float v) { return HALF != 0u ? rn11(v) : v; }
