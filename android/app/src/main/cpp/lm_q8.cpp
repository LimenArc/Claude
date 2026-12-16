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

namespace lm {

bool lmQ8Available() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    static const bool ok = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    return ok;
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

// Prefill: one weight row against 4 token vectors at once, so each weight byte is loaded once for 4 tokens
// (the single-token kernels above reload the row for every token). q[k]/s[k]: lmQ8Quant output of token k.
void lmQ8Dot4(const int8_t* w, const int8_t* const* q, const float* const* s, int64_t n, float* out) {
    const int64_t nb = n / 32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    for (int64_t b = 0; b < nb; b++) {
        const int8x16_t w0 = vld1q_s8(w + b * 32), w1 = vld1q_s8(w + b * 32 + 16);
        const int64_t o = b * 32;
        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q[0] + o)), w1, vld1q_s8(q[0] + o + 16));
        int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q[1] + o)), w1, vld1q_s8(q[1] + o + 16));
        int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q[2] + o)), w1, vld1q_s8(q[2] + o + 16));
        int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q[3] + o)), w1, vld1q_s8(q[3] + o + 16));
        a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(d0), s[0][b]);
        a1 = vfmaq_n_f32(a1, vcvtq_f32_s32(d1), s[1][b]);
        a2 = vfmaq_n_f32(a2, vcvtq_f32_s32(d2), s[2][b]);
        a3 = vfmaq_n_f32(a3, vcvtq_f32_s32(d3), s[3][b]);
    }
    out[0] = vaddvq_f32(a0); out[1] = vaddvq_f32(a1); out[2] = vaddvq_f32(a2); out[3] = vaddvq_f32(a3);
#else
    for (int k = 0; k < 4; k++) out[k] = lmQ8Dot(w, q[k], s[k], n);
#endif
}

void lmQ4Dot4(const uint8_t* w, const float* ws, const int8_t* const* q, const float* const* s, int64_t n, float* out) {
    const int64_t nb = n / 32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    for (int64_t b = 0; b < nb; b++) {
        const uint8x16_t v = vld1q_u8(w + b * 16);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8), hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8);
        const int64_t o = b * 32;
        const float g = ws[b];
        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(q[0] + o)), hi, vld1q_s8(q[0] + o + 16));
        int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(q[1] + o)), hi, vld1q_s8(q[1] + o + 16));
        int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(q[2] + o)), hi, vld1q_s8(q[2] + o + 16));
        int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(q[3] + o)), hi, vld1q_s8(q[3] + o + 16));
        a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(d0), g * s[0][b]);
        a1 = vfmaq_n_f32(a1, vcvtq_f32_s32(d1), g * s[1][b]);
        a2 = vfmaq_n_f32(a2, vcvtq_f32_s32(d2), g * s[2][b]);
        a3 = vfmaq_n_f32(a3, vcvtq_f32_s32(d3), g * s[3][b]);
    }
    out[0] = vaddvq_f32(a0); out[1] = vaddvq_f32(a1); out[2] = vaddvq_f32(a2); out[3] = vaddvq_f32(a3);
#else
    for (int k = 0; k < 4; k++) out[k] = lmQ4Dot(w, ws, q[k], s[k], n);
#endif
}

}  // namespace lm
