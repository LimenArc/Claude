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

}  // namespace lm
