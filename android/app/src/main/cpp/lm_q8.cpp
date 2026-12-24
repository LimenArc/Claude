// Fast 8-bit matrix-vector products with the CPU's int8 dot-product instructions (ARMv8.2 "dotprod").
// The input vector is quantized to int8 in blocks of 32 (one scale per block), the weights are int8 with
// one scale per row, and each 32-wide block is two SDOT instructions. This file alone is built with
// dotprod enabled; lm.cpp checks the CPU at runtime before calling it, so phones without it still work.
#include <cmath>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#endif
#if defined(__wasm_simd128__)
// The browser build (WebAssembly SIMD): no int8 dot instruction, so each 16 int8 pairs are widened to int16 and
// summed with i32x4.dot_i16x8. Same integer sums as the ARM path; only the float adds come in another order.
#include <wasm_simd128.h>
#define LM_WASM 1
static inline v128_t lmDot16(v128_t acc, v128_t a, v128_t b) {
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(a), wasm_i16x8_extend_low_i8x16(b)));
    return wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(a), wasm_i16x8_extend_high_i8x16(b)));
}
static inline float lmHsum(v128_t v) {
    return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) + wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}
static inline v128_t lmFma(v128_t acc, v128_t d, float sc) { return wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d), wasm_f32x4_splat(sc))); }
#endif

namespace lm {

bool lmQ8Available() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    static const bool ok = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    return ok;
#elif defined(LM_WASM)
    return true;
#else
    return false;
#endif
}

// x[n] -> q[n] int8 and s[n/32] scales (n must be a multiple of 32).
void lmQ8Quant(const float* x, int64_t n, int8_t* q, float* s) {
    for (int64_t b = 0; b < n / 32; b++) {
        const float* xb = x + b * 32;
        float m = 0.f;
        for (int i = 0; i < 32; i++) m = std::fmax(m, std::fabs(xb[i]));
        const float sc = m / 127.f, inv = m > 0.f ? 127.f / m : 0.f;
        s[b] = sc;
        for (int i = 0; i < 32; i++) q[b * 32 + i] = (int8_t)std::lrintf(xb[i] * inv);
    }
}

// sum_i w[i] * x[i], with x given as lmQ8Quant output. Multiply by the row's scale afterwards.
float lmQ8Dot(const int8_t* w, const int8_t* q, const float* s, int64_t n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = acc0;
    int64_t b = 0;
    const int64_t nb = n / 32;
    for (; b + 2 <= nb; b += 2) {
        const int8_t* wp = w + b * 32; const int8_t* qp = q + b * 32;
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wp), vld1q_s8(qp));
        d0 = vdotq_s32(d0, vld1q_s8(wp + 16), vld1q_s8(qp + 16));
        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wp + 32), vld1q_s8(qp + 32));
        d1 = vdotq_s32(d1, vld1q_s8(wp + 48), vld1q_s8(qp + 48));
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(d0), s[b]);
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(d1), s[b + 1]);
    }
    for (; b < nb; b++) {
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + b * 32), vld1q_s8(q + b * 32));
        d0 = vdotq_s32(d0, vld1q_s8(w + b * 32 + 16), vld1q_s8(q + b * 32 + 16));
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(d0), s[b]);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(LM_WASM)
    v128_t acc = wasm_f32x4_splat(0.f);
    for (int64_t b = 0; b < n / 32; b++) {
        v128_t d = lmDot16(wasm_i32x4_splat(0), wasm_v128_load(w + b * 32), wasm_v128_load(q + b * 32));
        d = lmDot16(d, wasm_v128_load(w + b * 32 + 16), wasm_v128_load(q + b * 32 + 16));
        acc = lmFma(acc, d, s[b]);
    }
    return lmHsum(acc);
#else
    float t = 0.f;
    for (int64_t b = 0; b < n / 32; b++) { int32_t d = 0; for (int i = 0; i < 32; i++) d += w[b * 32 + i] * q[b * 32 + i]; t += d * s[b]; }
    return t;
#endif
}

// 4-bit weights: n/32 groups of 16 bytes (byte j = column j in the low nibble, column j+16 in the high one, both +8)
// with one float scale per group, against x given as lmQ8Quant output (same 32-wide blocks).
float lmQ4Dot(const uint8_t* w, const float* ws, const int8_t* q, const float* s, int64_t n) {
    const int64_t nb = n / 32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = acc0;
    int64_t b = 0;
    for (; b + 2 <= nb; b += 2) {
        const uint8x16_t v0 = vld1q_u8(w + b * 16), v1 = vld1q_u8(w + b * 16 + 16);
        const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4)), s8), h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8);
        const int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v1, m4)), s8), h1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), s8);
        const int8_t* qp = q + b * 32;
        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(qp)), h0, vld1q_s8(qp + 16));
        int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, vld1q_s8(qp + 32)), h1, vld1q_s8(qp + 48));
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(d0), ws[b] * s[b]);
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(d1), ws[b + 1] * s[b + 1]);
    }
    for (; b < nb; b++) {
        const uint8x16_t v0 = vld1q_u8(w + b * 16);
        const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4)), s8), h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8);
        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(q + b * 32)), h0, vld1q_s8(q + b * 32 + 16));
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(d0), ws[b] * s[b]);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(LM_WASM)
    const v128_t m4 = wasm_i8x16_splat(0x0F), s8 = wasm_i8x16_splat(8);
    v128_t acc = wasm_f32x4_splat(0.f);
    for (int64_t b = 0; b < nb; b++) {
        const v128_t v = wasm_v128_load(w + b * 16);
        const v128_t lo = wasm_i8x16_sub(wasm_v128_and(v, m4), s8), hi = wasm_i8x16_sub(wasm_u8x16_shr(v, 4), s8);
        v128_t d = lmDot16(wasm_i32x4_splat(0), lo, wasm_v128_load(q + b * 32));
        d = lmDot16(d, hi, wasm_v128_load(q + b * 32 + 16));
        acc = lmFma(acc, d, ws[b] * s[b]);
    }
    return lmHsum(acc);
#else
    float t = 0.f;
    for (int64_t b = 0; b < nb; b++) {
        int32_t d = 0;
        for (int j = 0; j < 16; j++) { const uint8_t v = w[b * 16 + j]; d += ((v & 15) - 8) * q[b * 32 + j] + ((v >> 4) - 8) * q[b * 32 + 16 + j]; }
        t += d * ws[b] * s[b];
    }
    return t;
#endif
}

// Four weight rows against one token vector: the token's 32-wide blocks and their scales are loaded once for all four
// rows. Each row adds up its blocks in the same order as lmQ8Dot / lmQ4Dot (even blocks, odd blocks, then the two
// sums), so the results are the same numbers as four single-row calls, only faster.
void lmQ8Dot4R(const int8_t* const* w, const int8_t* q, const float* s, int64_t n, float* out) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t e0 = vdupq_n_f32(0.f), e1 = e0, e2 = e0, e3 = e0, o0 = e0, o1 = e0, o2 = e0, o3 = e0;
    const int64_t nb = n / 32;
    int64_t b = 0;
#define LM_Q8ROW(r, acc, off, qa, qb, sc) { const int8_t* wp = w[r] + (off); \
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wp), qa), vld1q_s8(wp + 16), qb)), sc); }
    for (; b + 2 <= nb; b += 2) {
        const int8x16_t qa = vld1q_s8(q + b * 32), qb = vld1q_s8(q + b * 32 + 16), qc = vld1q_s8(q + b * 32 + 32), qd = vld1q_s8(q + b * 32 + 48);
        const float sa = s[b], sb = s[b + 1];
        LM_Q8ROW(0, e0, b * 32, qa, qb, sa) LM_Q8ROW(1, e1, b * 32, qa, qb, sa) LM_Q8ROW(2, e2, b * 32, qa, qb, sa) LM_Q8ROW(3, e3, b * 32, qa, qb, sa)
        LM_Q8ROW(0, o0, b * 32 + 32, qc, qd, sb) LM_Q8ROW(1, o1, b * 32 + 32, qc, qd, sb) LM_Q8ROW(2, o2, b * 32 + 32, qc, qd, sb) LM_Q8ROW(3, o3, b * 32 + 32, qc, qd, sb)
    }
    for (; b < nb; b++) {
        const int8x16_t qa = vld1q_s8(q + b * 32), qb = vld1q_s8(q + b * 32 + 16);
        const float sa = s[b];
        LM_Q8ROW(0, e0, b * 32, qa, qb, sa) LM_Q8ROW(1, e1, b * 32, qa, qb, sa) LM_Q8ROW(2, e2, b * 32, qa, qb, sa) LM_Q8ROW(3, e3, b * 32, qa, qb, sa)
    }
#undef LM_Q8ROW
    out[0] = vaddvq_f32(vaddq_f32(e0, o0)); out[1] = vaddvq_f32(vaddq_f32(e1, o1));
    out[2] = vaddvq_f32(vaddq_f32(e2, o2)); out[3] = vaddvq_f32(vaddq_f32(e3, o3));
#else
    for (int r = 0; r < 4; r++) out[r] = lmQ8Dot(w[r], q, s, n);
#endif
}

void lmQ4Dot4R(const uint8_t* const* w, const float* const* ws, const int8_t* q, const float* s, int64_t n, float* out) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float32x4_t e0 = vdupq_n_f32(0.f), e1 = e0, e2 = e0, e3 = e0, o0 = e0, o1 = e0, o2 = e0, o3 = e0;
    const int64_t nb = n / 32;
    int64_t b = 0;
#define LM_Q4ROW(r, acc, blk, qa, qb, sc) { const uint8x16_t v = vld1q_u8(w[r] + (blk) * 16); \
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8), hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8); \
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, qa), hi, qb)), ws[r][blk] * (sc)); }
    for (; b + 2 <= nb; b += 2) {
        const int8x16_t qa = vld1q_s8(q + b * 32), qb = vld1q_s8(q + b * 32 + 16), qc = vld1q_s8(q + b * 32 + 32), qd = vld1q_s8(q + b * 32 + 48);
        const float sa = s[b], sb = s[b + 1];
        LM_Q4ROW(0, e0, b, qa, qb, sa) LM_Q4ROW(1, e1, b, qa, qb, sa) LM_Q4ROW(2, e2, b, qa, qb, sa) LM_Q4ROW(3, e3, b, qa, qb, sa)
        LM_Q4ROW(0, o0, b + 1, qc, qd, sb) LM_Q4ROW(1, o1, b + 1, qc, qd, sb) LM_Q4ROW(2, o2, b + 1, qc, qd, sb) LM_Q4ROW(3, o3, b + 1, qc, qd, sb)
    }
    for (; b < nb; b++) {
        const int8x16_t qa = vld1q_s8(q + b * 32), qb = vld1q_s8(q + b * 32 + 16);
        const float sa = s[b];
        LM_Q4ROW(0, e0, b, qa, qb, sa) LM_Q4ROW(1, e1, b, qa, qb, sa) LM_Q4ROW(2, e2, b, qa, qb, sa) LM_Q4ROW(3, e3, b, qa, qb, sa)
    }
#undef LM_Q4ROW
    out[0] = vaddvq_f32(vaddq_f32(e0, o0)); out[1] = vaddvq_f32(vaddq_f32(e1, o1));
    out[2] = vaddvq_f32(vaddq_f32(e2, o2)); out[3] = vaddvq_f32(vaddq_f32(e3, o3));
#else
    for (int r = 0; r < 4; r++) out[r] = lmQ4Dot(w[r], ws[r], q, s, n);
#endif
}

// 4-bit rows already unpacked to int8 (natural column order, values -8..7), with the 4-bit group scales: for reading a
// long message, where each row is unpacked once and used for every word. Same sums in the same order as lmQ4Dot4R.
void lmQ4UDot4R(const int8_t* const* w, const float* const* ws, const int8_t* q, const float* s, int64_t n, float* out) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t e0 = vdupq_n_f32(0.f), e1 = e0, e2 = e0, e3 = e0, o0 = e0, o1 = e0, o2 = e0, o3 = e0;
    const int64_t nb = n / 32;
    int64_t b = 0;
#define LM_Q4UROW(r, acc, blk, qa, qb, sc) { const int8_t* wp = w[r] + (blk) * 32; \
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wp), qa), vld1q_s8(wp + 16), qb)), ws[r][blk] * (sc)); }
    for (; b + 2 <= nb; b += 2) {
        const int8x16_t qa = vld1q_s8(q + b * 32), qb = vld1q_s8(q + b * 32 + 16), qc = vld1q_s8(q + b * 32 + 32), qd = vld1q_s8(q + b * 32 + 48);
        const float sa = s[b], sb = s[b + 1];
        LM_Q4UROW(0, e0, b, qa, qb, sa) LM_Q4UROW(1, e1, b, qa, qb, sa) LM_Q4UROW(2, e2, b, qa, qb, sa) LM_Q4UROW(3, e3, b, qa, qb, sa)
        LM_Q4UROW(0, o0, b + 1, qc, qd, sb) LM_Q4UROW(1, o1, b + 1, qc, qd, sb) LM_Q4UROW(2, o2, b + 1, qc, qd, sb) LM_Q4UROW(3, o3, b + 1, qc, qd, sb)
    }
    for (; b < nb; b++) {
        const int8x16_t qa = vld1q_s8(q + b * 32), qb = vld1q_s8(q + b * 32 + 16);
        const float sa = s[b];
        LM_Q4UROW(0, e0, b, qa, qb, sa) LM_Q4UROW(1, e1, b, qa, qb, sa) LM_Q4UROW(2, e2, b, qa, qb, sa) LM_Q4UROW(3, e3, b, qa, qb, sa)
    }
#undef LM_Q4UROW
    out[0] = vaddvq_f32(vaddq_f32(e0, o0)); out[1] = vaddvq_f32(vaddq_f32(e1, o1));
    out[2] = vaddvq_f32(vaddq_f32(e2, o2)); out[3] = vaddvq_f32(vaddq_f32(e3, o3));
#elif defined(LM_WASM)
    for (int r = 0; r < 4; r++) {
        v128_t acc = wasm_f32x4_splat(0.f);
        for (int64_t b = 0; b < n / 32; b++) {
            v128_t d = lmDot16(wasm_i32x4_splat(0), wasm_v128_load(w[r] + b * 32), wasm_v128_load(q + b * 32));
            d = lmDot16(d, wasm_v128_load(w[r] + b * 32 + 16), wasm_v128_load(q + b * 32 + 16));
            acc = lmFma(acc, d, ws[r][b] * s[b]);
        }
        out[r] = lmHsum(acc);
    }
#else
    for (int r = 0; r < 4; r++) {
        float t = 0.f;
        for (int64_t b = 0; b < n / 32; b++) { int32_t d = 0; for (int i = 0; i < 32; i++) d += w[r][b * 32 + i] * q[b * 32 + i]; t += d * ws[r][b] * s[b]; }
        out[r] = t;
    }
#endif
}

}  // namespace lm
