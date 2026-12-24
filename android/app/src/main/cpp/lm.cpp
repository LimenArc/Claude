#include "lm.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

#include "gpt2.h"  // readSafetensorsHeader
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace lm {

// ---------------------------------------------------------------- number formats
static inline float bf2f(uint16_t u) { uint32_t b = (uint32_t)u << 16; float f; memcpy(&f, &b, 4); return f; }
static inline float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; f = s | (e << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7f800000 | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

bool lmQ8Available();
void lmQ8Quant(const float* x, int64_t n, int8_t* q, float* s);
float lmQ8Dot(const int8_t* w, const int8_t* q, const float* s, int64_t n);
float lmQ4Dot(const uint8_t* w, const float* ws, const int8_t* q, const float* s, int64_t n);
void lmQ8Dot4R(const int8_t* const* w, const int8_t* q, const float* s, int64_t n, float* out);
void lmQ4Dot4R(const uint8_t* const* w, const float* const* ws, const int8_t* q, const float* s, int64_t n, float* out);
void lmQ4UDot4R(const int8_t* const* w, const float* const* ws, const int8_t* q, const float* s, int64_t n, float* out);
// LM_PROFILE=1: time spent per part of a forward pass (read with profileReport()).
static bool profOn() { static const bool on = getenv("LM_PROFILE") != nullptr; return on; }
static double gProf[6] = {0, 0, 0, 0, 0, 0};  // linear, attention, delta-net, head, rest, total
static inline double nowS() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::string profileReport() {
    char b[256]; const double t = gProf[5] > 0 ? gProf[5] : 1;
    snprintf(b, sizeof b, "profile: matrix x vector %.0f%%, attention %.0f%%, linear-attention %.0f%%, output head %.0f%%, other %.0f%% (%.1f s)",
             100 * gProf[0] / t, 100 * gProf[1] / t, 100 * gProf[2] / t, 100 * gProf[3] / t, 100 * (t - gProf[0] - gProf[1] - gProf[2] - gProf[3]) / t, t);
    for (double& v : gProf) v = 0;
    return b;
}
// Four weight rows per pass, so each token's numbers are read once for four rows (LM_NO_TILE=1: one row at a time, to compare).
static bool useTile() { static const bool on = !getenv("LM_NO_TILE"); return on; }
// 8-bit weights use the int8 dot-product path when the CPU has it (set LM_NO_Q8=1 to compare without).
static bool useQ8(const W& w) {
    static const bool on = lmQ8Available() && !getenv("LM_NO_Q8");
    return on && w.dt == I8 && w.cols % 32 == 0 && w.scale;
}
static bool useQ4(const W& w) {
    static const bool on = lmQ8Available() && !getenv("LM_NO_Q8");
    return on && w.dt == I4 && w.scale;
}

static float rowDot(const W& w, int64_t row, const float* x) {
    const int64_t n = w.cols;
    float s = 0.f;
    int64_t i = 0;
    switch (w.dt) {
        case F32: { const float* p = (const float*)w.p + row * n; for (; i < n; i++) s += p[i] * x[i]; return s; }
        case BF16: {
            const uint16_t* p = (const uint16_t*)w.p + row * n;
#if defined(__ARM_NEON)
            float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
            for (; i + 16 <= n; i += 16) {
                uint16x8_t w0 = vld1q_u16(p + i), w1 = vld1q_u16(p + i + 8);
                a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16)), vld1q_f32(x + i));
                a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w0), 16)), vld1q_f32(x + i + 4));
                a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16)), vld1q_f32(x + i + 8));
                a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w1), 16)), vld1q_f32(x + i + 12));
            }
            s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
            for (; i < n; i++) s += bf2f(p[i]) * x[i];
            return s;
        }
        case F16: {
            const uint16_t* p = (const uint16_t*)w.p + row * n;
#if defined(__ARM_NEON)
            float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0;
            for (; i + 8 <= n; i += 8) {
                float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p + i));
                a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(x + i));
                a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + i + 4));
            }
            s = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; i < n; i++) s += h2f(p[i]) * x[i];
            return s;
        }
        case I4: {
            const uint8_t* p = (const uint8_t*)w.p + row * (n / 2);
            const float* sc = w.scale + row * (n / 32);
            for (int64_t b = 0; b < n / 32; b++) {
                float d = 0.f;
                for (int j = 0; j < 16; j++) { const uint8_t v = p[b * 16 + j]; d += ((v & 15) - 8) * x[b * 32 + j] + ((v >> 4) - 8) * x[b * 32 + 16 + j]; }
                s += d * sc[b];
            }
            return s;
        }
        default: {  // I8
            const int8_t* p = (const int8_t*)w.p + row * n;
#if defined(__ARM_NEON)
            float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
            for (; i + 16 <= n; i += 16) {
                int8x16_t q = vld1q_s8(p + i);
                int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
                a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(x + i));
                a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(x + i + 4));
                a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(x + i + 8));
                a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(x + i + 12));
            }
            s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
            for (; i < n; i++) s += (float)p[i] * x[i];
            return s * w.scale[row];
        }
    }
}

// Dequantizes w[row, c0:c1] into out.
static void rowGet(const W& w, int64_t row, int64_t c0, int64_t c1, float* out) {
    const int64_t n = w.cols;
    switch (w.dt) {
        case F32: memcpy(out, (const float*)w.p + row * n + c0, (c1 - c0) * 4); break;
        case BF16: { const uint16_t* p = (const uint16_t*)w.p + row * n; for (int64_t i = c0; i < c1; i++) out[i - c0] = bf2f(p[i]); break; }
        case F16: { const uint16_t* p = (const uint16_t*)w.p + row * n; for (int64_t i = c0; i < c1; i++) out[i - c0] = h2f(p[i]); break; }
        case I4: {
            const uint8_t* p = (const uint8_t*)w.p + row * (n / 2); const float* sc = w.scale + row * (n / 32);
            for (int64_t i = c0; i < c1; i++) { const int64_t b = i / 32, j = i % 32; const uint8_t v = p[b * 16 + (j & 15)];
                out[i - c0] = ((j < 16 ? (v & 15) : (v >> 4)) - 8) * sc[b]; }
            break;
        }
        default: { const int8_t* p = (const int8_t*)w.p + row * n; float sc = w.scale[row]; for (int64_t i = c0; i < c1; i++) out[i - c0] = p[i] * sc; }
    }
}

// float dot product, 4 NEON accumulators (the plain loop doesn't vectorize without -ffast-math)
static inline float dotf(const float* a, const float* b, int n) {
    int i = 0; float s = 0.f;
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    for (; i + 16 <= n; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void rms(const float* x, int n, const float* w, float eps, float* out, float* rOut = nullptr) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = 1.f / std::sqrt((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = w[i] * (x[i] * r);
    if (rOut) *rOut = r;
}
// dx += d(rms)/dx . dy (weight frozen)
static void rmsBack(const float* x, const float* dy, int n, const float* w, float r, float* dx) {
    double m = 0;
    for (int i = 0; i < n; i++) m += (double)dy[i] * w[i] * x[i];
    float k = (float)(m / n) * r * r * r;
    for (int i = 0; i < n; i++) dx[i] += r * w[i] * dy[i] - x[i] * k;
}

// ---------------------------------------------------------------- loading
Model::~Model() {
    for (auto& m : maps_) munmap(m.first, m.second);
    if (kc_) munmap(kc_, kvBytes_);
    if (vc_) munmap(vc_, kvBytes_);
}

float Model::resident() const {
    size_t pg = (size_t)sysconf(_SC_PAGESIZE), in = 0, all = 0;
    for (const auto& m : maps_) {
        size_t np = (m.second + pg - 1) / pg;
        std::vector<unsigned char> v(np);
        if (mincore(m.first, m.second, v.data()) != 0) continue;
        for (unsigned char b : v) in += b & 1;
        all += np;
    }
    return all ? (float)in / (float)all : 0.f;
}

void Model::prefetch() const { for (const auto& m : maps_) madvise(m.first, m.second, MADV_WILLNEED); }

uint64_t Model::settingsKey(int upto) const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) { const unsigned char* b = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } };
    for (const auto& st : steers) {
        if (upto >= 0 && st.from >= upto) continue;   // starts after the kept part: can't have changed it
        mix(&st.layer, 4); mix(&st.scale, 4); mix(st.v.data(), st.v.size() * 4); mix(&st.from, 4); mix(&st.to, 4);
    }
    mix(koLayer.data(), koLayer.size()); mix(koHead.data(), koHead.size());
    mix(&lora_.enabled, 1);
    if (lora_.enabled) { mix(lora_.A.data(), lora_.A.size() * 4); mix(lora_.B.data(), lora_.B.size() * 4); }
    return h;
}

void Model::saveSnapshot() {
    if (L_.empty() || len_ <= 0 || (int)hist_.size() != len_) { snapN_ = 0; return; }
    const size_t row = (size_t)c_.kvHeads * c_.headDim;
    int nAttn = 0; for (int l = 0; l < c_.layers; l++) if (c_.kind[l] == 0) nAttn++;
    snapK_.resize((size_t)nAttn * len_ * row); snapV_.resize(snapK_.size());
    for (int a = 0; a < nAttn; a++) {
        memcpy(&snapK_[(size_t)a * len_ * row], kc_ + (size_t)a * ctx_ * row, (size_t)len_ * row * 4);
        memcpy(&snapV_[(size_t)a * len_ * row], vc_ + (size_t)a * ctx_ * row, (size_t)len_ * row * 4);
    }
    snapConv_ = convSt_; snapDelta_ = delta_;
    snapTok_ = hist_; snapN_ = len_; snapKey_ = settingsKey(len_);
}

int Model::loadSnapshot(const int* tokens, int n) {
    if (snapN_ <= 0 || snapN_ >= n || snapKey_ != settingsKey(snapN_)) return 0;
    for (int i = 0; i < snapN_; i++) if (tokens[i] != snapTok_[i]) return 0;
    const size_t row = (size_t)c_.kvHeads * c_.headDim;
    int nAttn = 0; for (int l = 0; l < c_.layers; l++) if (c_.kind[l] == 0) nAttn++;
    for (int a = 0; a < nAttn; a++) {
        memcpy(kc_ + (size_t)a * ctx_ * row, &snapK_[(size_t)a * snapN_ * row], (size_t)snapN_ * row * 4);
        memcpy(vc_ + (size_t)a * ctx_ * row, &snapV_[(size_t)a * snapN_ * row], (size_t)snapN_ * row * 4);
    }
    if (c_.hybrid) { convSt_ = snapConv_; delta_ = snapDelta_; }
    hist_ = snapTok_; len_ = snapN_;
    return snapN_;
}

W Model::tensor(const std::string& name, std::string& err, bool optional) {
    W w;
    auto it = raw_.find(name);
    if (it == raw_.end()) { if (!optional && err.empty()) err = "missing tensor " + name; return w; }
    const Raw& r = it->second;
    w.rows = r.shape.size() == 2 ? r.shape[0] : 1;
    w.cols = r.shape.size() == 2 ? r.shape[1] : (r.shape.empty() ? 1 : r.shape[0]);
    if (r.dt == "F32") w.dt = F32;
    else if (r.dt == "F16") w.dt = F16;
    else if (r.dt == "BF16") w.dt = BF16;
    else if (r.dt == "I8") {
        w.dt = I8;
        auto s = raw_.find(name + ".qscale");
        if (s == raw_.end() || s->second.dt != "F32") { err = "missing scale for " + name; return W(); }
        w.scale = (const float*)s->second.p;
    } else if (r.dt == "I4") {
        w.dt = I4;
        auto s = raw_.find(name + ".qscale");
        if (r.shape.size() != 2 || w.cols % 32 || s == raw_.end() || s->second.dt != "F32") { err = "bad 4-bit tensor " + name; return W(); }
        w.scale = (const float*)s->second.p;
    } else { err = name + " has unsupported type " + r.dt; return W(); }
    w.p = r.p;
    if (r.shape.size() <= 1 && w.dt != F32) {  // small vectors: keep a float copy
        copies_.emplace_back(w.cols * 4);
        float* f = (float*)copies_.back().data();
        rowGet(w, 0, 0, w.cols, f);
        w.p = f; w.dt = F32;
    }
    return w;
}

std::string Model::load(const std::vector<std::string>& files, int ctx, const std::vector<float>& cfg) {
    for (const auto& path : files) {
        std::map<std::string, gpt2::StEntry> h;
        uint64_t ds = 0;
        std::string err;
        struct stat sb {};
        void* m = nullptr;
        if (path.rfind("mem:", 0) == 0) {
            // Weights already in memory (the browser build fetches them straight into the heap): "mem:<address>:<bytes>".
            // The safetensors header is copied to a small file and read as usual.
            unsigned long long addr = 0, bytes = 0;
            if (sscanf(path.c_str() + 4, "%llu:%llu", &addr, &bytes) != 2 || bytes < 8) return "bad memory weights";
            m = (void*)(uintptr_t)addr; sb.st_size = (off_t)bytes;
            uint64_t hl = 0; memcpy(&hl, m, 8);
            if (hl + 8 > bytes) return "bad memory weights header";
            const std::string hp = "/tmp/lm_header.safetensors";
            FILE* f = fopen(hp.c_str(), "wb"); if (!f) return "cannot write header";
            fwrite(m, 1, (size_t)(8 + hl), f); fclose(f);
            if (!gpt2::readSafetensorsHeader(hp, h, ds, err)) return err;
            remove(hp.c_str());
        } else {
            if (!gpt2::readSafetensorsHeader(path, h, ds, err)) return err;
            int fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) return "cannot open " + path;
            fstat(fd, &sb);
            m = mmap(nullptr, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (m == MAP_FAILED) return "mmap failed for " + path;
            maps_.push_back({m, (size_t)sb.st_size});
        }
        for (auto& [name, e] : h) {
            if (ds + e.end > (uint64_t)sb.st_size) return "file truncated: " + path;
            const char* p = (const char*)m + ds + e.begin;
            size_t al = e.dtype == "F32" ? 4 : (e.dtype == "I8" || e.dtype == "I4" ? 1 : 2);
            if ((uintptr_t)p % al) { copies_.emplace_back(p, p + (e.end - e.begin)); p = copies_.back().data(); }
            raw_[name] = {p, e.dtype, e.shape};
        }
    }
    auto shape = [&](const std::string& n) { auto it = raw_.find(n); return it == raw_.end() ? std::vector<int64_t>{} : it->second.shape; };
    // Qwen3.5 checkpoints (image-text models) keep the text model under model.language_model.
    const std::string P = raw_.count("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    auto LP = [&](int l) { return P + "layers." + std::to_string(l) + "."; };
    while (raw_.count(LP(c_.layers) + "input_layernorm.weight")) c_.layers++;
    if (c_.layers == 0) return "unsupported model layout (expected a Llama/Qwen-style model)";
    c_.kind.assign(c_.layers, 0);
    int firstAttn = -1;
    for (int l = 0; l < c_.layers; l++) {
        c_.kind[l] = raw_.count(LP(l) + "linear_attn.in_proj_qkv.weight") ? 1 : 0;
        if (c_.kind[l] == 0 && firstAttn < 0) firstAttn = l;
    }
    c_.hybrid = std::count(c_.kind.begin(), c_.kind.end(), 1) > 0;
    if (firstAttn < 0) return "unsupported model layout (no attention layer)";
    auto emb = shape(P + "embed_tokens.weight");
    auto qp = shape(LP(firstAttn) + "self_attn.q_proj.weight");
    auto kp = shape(LP(firstAttn) + "self_attn.k_proj.weight");
    auto gp = shape(LP(0) + "mlp.gate_proj.weight");
    if (emb.size() != 2 || qp.size() != 2 || kp.size() != 2 || gp.size() != 2) return "unsupported model layout (expected a Llama/Qwen-style model)";
    c_.vocab = (int)emb[0]; c_.hidden = (int)emb[1]; c_.inter = (int)gp[0];
    c_.qkNorm = raw_.count(LP(firstAttn) + "self_attn.q_norm.weight") > 0;
    c_.qkvBias = raw_.count(LP(firstAttn) + "self_attn.q_proj.bias") > 0;
    if (cfg.size() < 8) return "bad config";
    c_.ropeTheta = cfg[0]; c_.eps = cfg[1]; c_.ropeType = (int)cfg[2]; c_.ropeFactor = cfg[3];
    c_.lowFreq = cfg[4]; c_.highFreq = cfg[5]; c_.origCtx = cfg[6];
    c_.heads = (int)cfg[7];
    c_.headDim = c_.qkNorm ? (int)shape(LP(firstAttn) + "self_attn.q_norm.weight")[0] : (int)(qp[0] / c_.heads);
    if (cfg.size() > 8 && cfg[8] > 0) c_.headDim = (int)cfg[8];
    c_.attnGate = c_.hybrid && qp[0] == (int64_t)c_.heads * c_.headDim * 2;
    if ((int64_t)c_.heads * c_.headDim * (c_.attnGate ? 2 : 1) != qp[0]) return "attention heads do not match q_proj";
    c_.kvHeads = (int)(kp[0] / c_.headDim);
    if (c_.kvHeads == 0 || c_.heads % c_.kvHeads || c_.heads / c_.kvHeads > 64) return "bad model configuration";
    float partial = cfg.size() > 9 && cfg[9] > 0 ? cfg[9] : 1.f;
    c_.rotDim = std::max(2, (int)(c_.headDim * partial) / 2 * 2);
    c_.zeroNorm = c_.hybrid;  // Qwen3.5: RMSNorm weight is stored as (w - 1)
    if (c_.hybrid) {
        int lin = 0; while (c_.kind[lin] != 1) lin++;
        auto qkv = shape(LP(lin) + "linear_attn.in_proj_qkv.weight"), bp = shape(LP(lin) + "linear_attn.in_proj_b.weight");
        auto gn = shape(LP(lin) + "linear_attn.norm.weight"), cv = shape(LP(lin) + "linear_attn.conv1d.weight");
        if (qkv.size() != 2 || bp.size() != 2 || gn.size() != 1 || cv.size() != 3) return "unsupported linear-attention layout";
        c_.lvH = (int)bp[0]; c_.lvD = (int)gn[0];
        c_.lkD = cfg.size() > 10 && cfg[10] > 0 ? (int)cfg[10] : 128;
        int64_t keyDim = (qkv[0] - (int64_t)c_.lvH * c_.lvD) / 2;
        if (keyDim <= 0 || keyDim % c_.lkD) return "linear attention: key size does not match";
        c_.lkH = (int)(keyDim / c_.lkD);
        if (c_.lvH % c_.lkH) return "linear attention: value heads do not match key heads";
        c_.convK = (int)cv[2];
        if (cv[0] != qkv[0] || cv[1] != 1 || c_.convK < 1 || c_.convK > 17) return "linear attention: bad conv1d shape";
    }

    std::string err;
    embed_ = tensor(P + "embed_tokens.weight", err);
    norm_ = tensor(P + "norm.weight", err);
    head_ = raw_.count("lm_head.weight") ? tensor("lm_head.weight", err) : embed_;
    if (c_.zeroNorm && err.empty()) norm_ = plusOne(norm_);
    for (int l = 0; l < c_.layers; l++) {
        std::string p = LP(l);
        Layer y;
        if (c_.kind[l] == 0) {
            y.q = tensor(p + "self_attn.q_proj.weight", err); y.k = tensor(p + "self_attn.k_proj.weight", err);
            y.v = tensor(p + "self_attn.v_proj.weight", err); y.o = tensor(p + "self_attn.o_proj.weight", err);
            y.qb = tensor(p + "self_attn.q_proj.bias", err, true); y.kb = tensor(p + "self_attn.k_proj.bias", err, true);
            y.vb = tensor(p + "self_attn.v_proj.bias", err, true);
            y.qn = tensor(p + "self_attn.q_norm.weight", err, true); y.kn = tensor(p + "self_attn.k_norm.weight", err, true);
            if (c_.zeroNorm && err.empty()) { y.qn = plusOne(y.qn); y.kn = plusOne(y.kn); }
        } else {
            std::string a = p + "linear_attn.";
            y.qkv = tensor(a + "in_proj_qkv.weight", err); y.z = tensor(a + "in_proj_z.weight", err);
            y.bp = tensor(a + "in_proj_b.weight", err); y.ap = tensor(a + "in_proj_a.weight", err);
            y.outp = tensor(a + "out_proj.weight", err); y.gn = tensor(a + "norm.weight", err);
            y.dtb = tensor(a + "dt_bias", err); y.alog = tensor(a + "A_log", err);
            auto it = raw_.find(a + "conv1d.weight");
            if (it == raw_.end()) { if (err.empty()) err = "missing tensor " + a + "conv1d.weight"; }
            else {
                W cw; cw.p = it->second.p; cw.rows = 1; cw.cols = it->second.shape[0] * it->second.shape[2];
                const std::string& dt = it->second.dt;
                cw.dt = dt == "F32" ? F32 : dt == "F16" ? F16 : dt == "BF16" ? BF16 : -1;
                if (cw.dt < 0) { if (err.empty()) err = a + "conv1d.weight has unsupported type " + dt; }
                else {
                    copies_.emplace_back(cw.cols * 4);
                    rowGet(cw, 0, 0, cw.cols, (float*)copies_.back().data());
                    y.conv = (const float*)copies_.back().data();
                }
            }
            if (err.empty() && (y.dtb.cols != c_.lvH || y.alog.cols != c_.lvH || y.z.rows != (int64_t)c_.lvH * c_.lvD ||
                                y.outp.cols != (int64_t)c_.lvH * c_.lvD || y.ap.rows != c_.lvH))
                err = "linear attention: layer " + std::to_string(l) + " has unexpected shapes";
        }
        y.in = tensor(p + "input_layernorm.weight", err); y.post = tensor(p + "post_attention_layernorm.weight", err);
        if (c_.zeroNorm && err.empty()) { y.in = plusOne(y.in); y.post = plusOne(y.post); }
        y.gate = tensor(p + "mlp.gate_proj.weight", err); y.up = tensor(p + "mlp.up_proj.weight", err);
        y.down = tensor(p + "mlp.down_proj.weight", err);
        L_.push_back(y);
    }
    if (!err.empty()) return err;

    const int R = c_.rotDim;
    invFreq_.resize(R / 2);
    for (int i = 0; i < R / 2; i++) {
        float f = 1.f / std::pow(c_.ropeTheta, (float)(2 * i) / (float)R);
        if (c_.ropeType == 1) {  // llama3 frequency scaling
            float lowWl = c_.origCtx / c_.lowFreq, highWl = c_.origCtx / c_.highFreq, wl = 2.f * (float)M_PI / f;
            if (wl > lowWl) f = f / c_.ropeFactor;
            else if (wl >= highWl) {
                float sm = (c_.origCtx / wl - c_.lowFreq) / (c_.highFreq - c_.lowFreq);
                f = (1.f - sm) * f / c_.ropeFactor + sm * f;
            }
        }
        invFreq_[i] = f;
    }
    ctx_ = ctx;
    attnIdx_.assign(c_.layers, -1);
    int nAttn = 0, nLin = 0;
    for (int l = 0; l < c_.layers; l++) { if (c_.kind[l] == 0) attnIdx_[l] = nAttn++; else nLin++; }
    size_t kv = (size_t)nAttn * ctx_ * c_.kvHeads * c_.headDim;
    try {
        if (kc_) { munmap(kc_, kvBytes_); kc_ = nullptr; }
        if (vc_) { munmap(vc_, kvBytes_); vc_ = nullptr; }
        snapN_ = 0;
        kvBytes_ = std::max<size_t>(kv, 1) * 4;
        void* a = mmap(nullptr, kvBytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void* b = a == MAP_FAILED ? MAP_FAILED : mmap(nullptr, kvBytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (a == MAP_FAILED || b == MAP_FAILED) { if (a != MAP_FAILED) munmap(a, kvBytes_); return "not enough memory for the KV cache"; }
        kc_ = (float*)a; vc_ = (float*)b;
        if (c_.hybrid) {
            size_t convDim = 2 * (size_t)c_.lkH * c_.lkD + (size_t)c_.lvH * c_.lvD;
            convSt_.assign((size_t)nLin * std::max(0, c_.convK - 1) * convDim, 0.f);
            delta_.assign((size_t)nLin * c_.lvH * c_.lkD * c_.lvD, 0.f);
        }
    } catch (...) { return "not enough memory for the KV cache"; }
    len_ = 0;
    hist_.clear();
    return "";
}

W Model::plusOne(const W& w) {
    if (!w.ok()) return w;
    copies_.emplace_back(w.cols * 4);
    float* f = (float*)copies_.back().data();
    rowGet(w, 0, 0, w.cols, f);
    for (int64_t i = 0; i < w.cols; i++) f[i] += 1.f;
    W r = w; r.p = f; r.dt = F32; r.scale = nullptr;
    return r;
}

void Model::resetState() {
    std::fill(convSt_.begin(), convSt_.end(), 0.f);
    std::fill(delta_.begin(), delta_.end(), 0.f);
}

// ---------------------------------------------------------------- linear layers (+ LoRA)
void Model::linear(const float* x, int T, const W& w, const W* bias, float* y, int layer, int target) const {
    const double pt0 = profOn() ? nowS() : 0;
    struct ProfEnd { double t0; ~ProfEnd() { if (profOn()) gProf[0] += nowS() - t0; } } pe{pt0};
    const int64_t out = w.rows, in = w.cols;
    const bool q8 = useQ8(w), q4 = !q8 && useQ4(w);
    if (q8 || q4) {
        std::vector<int8_t> q((size_t)T * in); std::vector<float> qs((size_t)T * (in / 32));
        for (int t = 0; t < T; t++) lmQ8Quant(x + (size_t)t * in, in, &q[(size_t)t * in], &qs[(size_t)t * (in / 32)]);
        const float* bp = bias && bias->ok() ? (const float*)bias->p : nullptr;
        const int R = useTile() ? 4 : 1;
        const int64_t groups = (out + R - 1) / R;
        // dynamic: groups of rows go to whichever core is free, so a slower or busy core doesn't hold the others up
#pragma omp parallel for schedule(dynamic, 8)
        for (int64_t g = 0; g < groups; g++) {
            const int64_t o0 = g * R;
            if (R == 4 && o0 + 4 <= out) {
                float r4[4];
                for (int t = 0; t < T; t++) {
                    const int8_t* qt = &q[(size_t)t * in]; const float* st = &qs[(size_t)t * (in / 32)];
                    if (q8) {
                        const int8_t* wr[4] = {(const int8_t*)w.p + o0 * in, (const int8_t*)w.p + (o0 + 1) * in, (const int8_t*)w.p + (o0 + 2) * in, (const int8_t*)w.p + (o0 + 3) * in};
                        lmQ8Dot4R(wr, qt, st, in, r4);
                        for (int k = 0; k < 4; k++) r4[k] *= w.scale[o0 + k];
                    } else if (T >= 4) {
                        // reading a message: unpack these four 4-bit rows once (first word), then use them for every word
                        thread_local std::vector<int8_t> un;
                        if (t == 0) {
                            un.resize((size_t)4 * in);
                            for (int k = 0; k < 4; k++) {
                                const uint8_t* src = (const uint8_t*)w.p + (o0 + k) * (in / 2); int8_t* dst = &un[(size_t)k * in];
                                for (int64_t bb = 0; bb < in / 32; bb++)
                                    for (int j = 0; j < 16; j++) { const uint8_t v = src[bb * 16 + j]; dst[bb * 32 + j] = (int8_t)((v & 15) - 8); dst[bb * 32 + 16 + j] = (int8_t)((v >> 4) - 8); }
                            }
                        }
                        const int8_t* wr[4] = {&un[0], &un[(size_t)in], &un[(size_t)2 * in], &un[(size_t)3 * in]};
                        const float* wsr[4]; for (int k = 0; k < 4; k++) wsr[k] = w.scale + (o0 + k) * (in / 32);
                        lmQ4UDot4R(wr, wsr, qt, st, in, r4);
                    } else {
                        const uint8_t* wr[4]; const float* wsr[4];
                        for (int k = 0; k < 4; k++) { wr[k] = (const uint8_t*)w.p + (o0 + k) * (in / 2); wsr[k] = w.scale + (o0 + k) * (in / 32); }
                        lmQ4Dot4R(wr, wsr, qt, st, in, r4);
                    }
                    for (int k = 0; k < 4; k++) y[(size_t)t * out + o0 + k] = r4[k] + (bp ? bp[o0 + k] : 0.f);
                }
            } else {
                for (int64_t o = o0; o < std::min<int64_t>(out, o0 + R); o++)
                    for (int t = 0; t < T; t++)
                        y[(size_t)t * out + o] = (q8 ? lmQ8Dot((const int8_t*)w.p + o * in, &q[(size_t)t * in], &qs[(size_t)t * (in / 32)], in) * w.scale[o]
                                                     : lmQ4Dot((const uint8_t*)w.p + o * (in / 2), w.scale + o * (in / 32), &q[(size_t)t * in], &qs[(size_t)t * (in / 32)], in)) + (bp ? bp[o] : 0.f);
            }
        }
    } else {
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t o = 0; o < out; o++)
        for (int t = 0; t < T; t++) y[(size_t)t * out + o] = rowDot(w, o, x + (size_t)t * in) + (bias && bias->ok() ? ((const float*)bias->p)[o] : 0.f);
    }
    if (lora_.enabled && layer >= 0) {
        const int r = lora_.r;
        const float* A = lora_.A.data() + lora_.offA[layer * NT + target];
        const float* B = lora_.B.data() + lora_.offB[layer * NT + target];
#pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) {
            float a[64];
            const float* xt = x + (size_t)t * in;
            for (int j = 0; j < r; j++) { float s = 0.f; const float* Aj = A + (size_t)j * in; for (int64_t i = 0; i < in; i++) s += Aj[i] * xt[i]; a[j] = s * lora_.scale; }
            float* yt = y + (size_t)t * out;
            for (int64_t o = 0; o < out; o++) { float s = 0.f; const float* Bo = B + (size_t)o * r; for (int j = 0; j < r; j++) s += Bo[j] * a[j]; yt[o] += s; }
        }
    }
}

static inline void rope(float* v, int D, int pos, const float* invFreq, float sign) {
    for (int j = 0; j < D / 2; j++) {
        float f = (float)pos * invFreq[j], cs = std::cos(f), sn = sign * std::sin(f);
        float a = v[j], b = v[j + D / 2];
        v[j] = a * cs - b * sn;
        v[j + D / 2] = b * cs + a * sn;
    }
}

// ---------------------------------------------------------------- inference
static inline float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
static inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

std::string Model::forward(const int* tokens, int n, int start, std::vector<float>& logits) {
    if (L_.empty()) return "model not loaded";
    if (n <= 0 || start < 0 || start > len_) return "bad position";
    if (start + n > ctx_) return "conversation too long for the context (" + std::to_string(ctx_) + " tokens)";
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= c_.vocab) return "bad token id";
    if (c_.hybrid && start != len_) {
        // Linear-attention state can't be rewound like a KV cache: rebuild it from the kept tokens.
        std::vector<int> pre(hist_.begin(), hist_.begin() + start);
        resetState(); len_ = 0; hist_.clear();
        if (start > 0) { std::string e = run(pre.data(), start, 0, nullptr); if (!e.empty()) return e; }
    }
    return run(tokens, n, start, &logits);
}

std::string Model::run(const int* tokens, int n, int start, std::vector<float>* logits) {
    const double rt0 = profOn() ? nowS() : 0;
    struct ProfEnd { double t0; ~ProfEnd() { if (profOn()) gProf[5] += nowS() - t0; } } pe{rt0};
    const int C = c_.hidden, H = c_.heads, KV = c_.kvHeads, D = c_.headDim, F = c_.inter, grp = H / KV;
    const int QW = H * D * (c_.attnGate ? 2 : 1);
    const float sc = 1.f / std::sqrt((float)D);
    std::vector<float> x((size_t)n * C), h((size_t)n * C), q((size_t)n * QW), k((size_t)n * KV * D), v((size_t)n * KV * D);
    std::vector<float> att((size_t)n * H * D), o((size_t)n * C), g((size_t)n * F), u((size_t)n * F);
    // linear attention scratch
    const int lkH = c_.lkH, lvH = c_.lvH, lkD = c_.lkD, lvD = c_.lvD, K = c_.convK;
    const int keyDim = lkH * lkD, valDim = lvH * lvD, convDim = 2 * keyDim + valDim;
    std::vector<float> mix, zz, bb, aa, core;
    if (c_.hybrid) { mix.resize((size_t)n * convDim); zz.resize((size_t)n * valDim); bb.resize((size_t)n * lvH); aa.resize((size_t)n * lvH); core.resize((size_t)n * valDim); }
    for (int i = 0; i < n; i++) rowGet(embed_, tokens[i], 0, C, &x[(size_t)i * C]);
    if (captureMlp) lastMlp.assign((size_t)c_.layers * F, 0.f);
    const int trL = c_.layers, trK = std::min(traceK, F), trW = traceW;
    const int newest = start + n - 1, w0 = newest - trW + 1;
    std::vector<float> trHeads;
    if (traceOn) {
        trace.assign(4 + (size_t)trL * (4 + 2 * trK + trW), 0.f);
        trace[0] = (float)trL; trace[1] = (float)trK; trace[2] = (float)trW; trace[3] = (float)newest;
        trOut_.assign((size_t)(trL + 1) * C, 0.f);
        memcpy(&trOut_[(size_t)trL * C], &x[(size_t)(n - 1) * C], (size_t)C * 4);  // the word's own embedding
        trHeads.assign((size_t)H * trW, 0.f);
        int nAttn = 0; for (int l = 0; l < trL; l++) if (c_.kind[l] == 0) nAttn++;
        traceHeads.assign(3 + (size_t)nAttn * H * trW, 0.f);
        traceHeads[0] = (float)nAttn; traceHeads[1] = (float)H; traceHeads[2] = (float)trW;
    }
    auto trStat = [&](int l, int f) -> float& { return trace[4 + (size_t)l * 4 + f]; };
    auto trNeur = [&](int l) { return &trace[4 + (size_t)trL * 4 + (size_t)l * trK * 2]; };
    auto trAttn = [&](int l) { return &trace[4 + (size_t)trL * (4 + 2 * trK) + (size_t)l * trW]; };
    auto norm2 = [](const float* v, int len) { double s2 = 0; for (int e = 0; e < len; e++) s2 += (double)v[e] * v[e]; return (float)std::sqrt(s2); };
    int linIdx = 0;
    for (int l = 0; l < c_.layers; l++) {
        const Layer& Y = L_[l];
        for (int i = 0; i < n; i++) rms(&x[(size_t)i * C], C, (const float*)Y.in.p, c_.eps, &h[(size_t)i * C]);
        if (c_.kind[l] == 0) {
            linear(h.data(), n, Y.q, &Y.qb, q.data(), l, TQ);
            linear(h.data(), n, Y.k, &Y.kb, k.data(), l, TK);
            linear(h.data(), n, Y.v, &Y.vb, v.data(), l, TV);
            auto qv = [&](int i, int hh) { return &q[(size_t)i * QW + (size_t)hh * D * (c_.attnGate ? 2 : 1)]; };
            for (int i = 0; i < n; i++) {
                for (int hh = 0; hh < H + KV; hh++) {
                    float* vec = hh < H ? qv(i, hh) : &k[((size_t)i * KV + (hh - H)) * D];
                    if (c_.qkNorm) rms(vec, D, (const float*)(hh < H ? Y.qn.p : Y.kn.p), c_.eps, vec);
                    rope(vec, c_.rotDim, start + i, invFreq_.data(), 1.f);
                }
            }
            const int ai = attnIdx_[l];
            float* kc = &kc_[(size_t)ai * ctx_ * KV * D];
            float* vc = &vc_[(size_t)ai * ctx_ * KV * D];
            memcpy(kc + (size_t)start * KV * D, k.data(), (size_t)n * KV * D * 4);
            memcpy(vc + (size_t)start * KV * D, v.data(), (size_t)n * KV * D * 4);
            const double at0 = profOn() ? nowS() : 0;
            // One task per key/value head and position: the query heads that share a key/value head (grouped-query
            // attention) are done together, so each stored key and value is read once, not once per query head.
#pragma omp parallel for schedule(dynamic, 1)
            for (int task = 0; task < KV * n; task++) {
                const int kvh = task % KV, i = task / KV, pos = start + i;
                std::vector<float> S((size_t)grp * (pos + 1));
                float mx[64], inv[64];
                const float* qg[64];
                for (int g = 0; g < grp; g++) { qg[g] = qv(i, kvh * grp + g); mx[g] = -std::numeric_limits<float>::infinity(); }
                for (int j = 0; j <= pos; j++) {
                    const float* kj = kc + ((size_t)j * KV + kvh) * D;
                    for (int g = 0; g < grp; g++) { const float v = dotf(qg[g], kj, D) * sc; S[(size_t)g * (pos + 1) + j] = v; mx[g] = std::max(mx[g], v); }
                }
                for (int g = 0; g < grp; g++) {
                    float* sg = &S[(size_t)g * (pos + 1)];
                    double sum = 0;
                    for (int j = 0; j <= pos; j++) { sg[j] = std::exp(sg[j] - mx[g]); sum += sg[j]; }
                    inv[g] = (float)(1.0 / sum);
                    float* out = &att[((size_t)i * H + kvh * grp + g) * D];
                    for (int e = 0; e < D; e++) out[e] = 0.f;
                }
                for (int j = 0; j <= pos; j++) {
                    const float* vj = vc + ((size_t)j * KV + kvh) * D;
                    for (int g = 0; g < grp; g++) {
                        const float p = S[(size_t)g * (pos + 1) + j] * inv[g];
                        float* out = &att[((size_t)i * H + kvh * grp + g) * D];
                        for (int e = 0; e < D; e++) out[e] += p * vj[e];
                    }
                }
                for (int g = 0; g < grp; g++) {
                    const int hh = kvh * grp + g;
                    const float* sg = &S[(size_t)g * (pos + 1)];
                    float* out = &att[((size_t)i * H + hh) * D];
                    if (traceOn && i == n - 1)
                        for (int j = std::max(0, w0); j <= pos; j++) trHeads[(size_t)hh * trW + (j - w0)] = sg[j] * inv[g];
                    if (c_.attnGate) { const float* gt = qg[g] + D; for (int e = 0; e < D; e++) out[e] *= sigm(gt[e]); }
                    if (koHead.size() == (size_t)c_.layers * H && koHead[(size_t)l * H + hh]) for (int e = 0; e < D; e++) out[e] = 0.f;
                }
            }
            if (profOn()) gProf[1] += nowS() - at0;
            linear(att.data(), n, Y.o, nullptr, o.data(), l, TO);
            if (traceOn) {
                float* ta = trAttn(l);
                for (int w = 0; w < trW; w++) { double acc = 0; for (int hh = 0; hh < H; hh++) acc += trHeads[(size_t)hh * trW + w]; ta[w] = (float)(acc / H); }
                { int ai2 = 0; for (int l2 = 0; l2 < l; l2++) if (c_.kind[l2] == 0) ai2++;
                  std::copy(trHeads.begin(), trHeads.end(), traceHeads.begin() + 3 + (size_t)ai2 * H * trW); }
                std::fill(trHeads.begin(), trHeads.end(), 0.f);
                trStat(l, 0) = 0.f;
            }
        } else {
            // Gated DeltaNet: conv over time, then a per-head recurrent "fast weight" state updated by the delta rule.
            linear(h.data(), n, Y.qkv, nullptr, mix.data(), -1, 0);
            linear(h.data(), n, Y.z, nullptr, zz.data(), -1, 0);
            linear(h.data(), n, Y.bp, nullptr, bb.data(), -1, 0);
            linear(h.data(), n, Y.ap, nullptr, aa.data(), -1, 0);
            float* cs = K > 1 ? &convSt_[(size_t)linIdx * (K - 1) * convDim] : nullptr;  // [(K-1)][convDim], oldest first
            float* S0 = &delta_[(size_t)linIdx * lvH * lkD * lvD];
#pragma omp parallel for schedule(static)
            for (int c = 0; c < convDim; c++) {
                const float* w = Y.conv + (size_t)c * K;
                float hist[16];
                for (int k2 = 0; k2 < K - 1; k2++) hist[k2] = cs[(size_t)k2 * convDim + c];
                for (int t = 0; t < n; t++) {
                    float xt = mix[(size_t)t * convDim + c], acc = w[K - 1] * xt;
                    for (int k2 = 0; k2 < K - 1; k2++) acc += w[k2] * hist[k2];
                    for (int k2 = 0; k2 + 1 < K - 1; k2++) hist[k2] = hist[k2 + 1];
                    if (K > 1) hist[K - 2] = xt;
                    mix[(size_t)t * convDim + c] = acc / (1.f + std::exp(-acc));  // SiLU
                }
                for (int k2 = 0; k2 < K - 1; k2++) cs[(size_t)k2 * convDim + c] = hist[k2];
            }
            const float* dtb = (const float*)Y.dtb.p; const float* alog = (const float*)Y.alog.p; const float* gn = (const float*)Y.gn.p;
            const float qs = 1.f / std::sqrt((float)lkD);
            const int rep = lvH / lkH;
#pragma omp parallel for schedule(static)
            for (int vh = 0; vh < lvH; vh++) {
                const int kh = vh / rep;
                float* S = S0 + (size_t)vh * lkD * lvD;  // [lkD][lvD]
                std::vector<float> qq(lkD), kk(lkD), mem(lvD), dl(lvD);
                const float A = std::exp(alog[vh]);
                for (int t = 0; t < n; t++) {
                    const float* row = &mix[(size_t)t * convDim];
                    double nq = 0, nk = 0;
                    for (int e = 0; e < lkD; e++) { qq[e] = row[kh * lkD + e]; kk[e] = row[keyDim + kh * lkD + e]; nq += (double)qq[e] * qq[e]; nk += (double)kk[e] * kk[e]; }
                    float iq = 1.f / std::sqrt((float)nq + 1e-6f) * qs, ik = 1.f / std::sqrt((float)nk + 1e-6f);
                    for (int e = 0; e < lkD; e++) { qq[e] *= iq; kk[e] *= ik; }
                    const float* vv = row + 2 * keyDim + (size_t)vh * lvD;
                    const float beta = sigm(bb[(size_t)t * lvH + vh]);
                    const float decay = std::exp(-A * softplus(aa[(size_t)t * lvH + vh] + dtb[vh]));
                    for (size_t e = 0; e < (size_t)lkD * lvD; e++) S[e] *= decay;
                    std::fill(mem.begin(), mem.end(), 0.f);
                    for (int a2 = 0; a2 < lkD; a2++) { const float* Sr = S + (size_t)a2 * lvD; float ka = kk[a2]; for (int b2 = 0; b2 < lvD; b2++) mem[b2] += Sr[b2] * ka; }
                    for (int b2 = 0; b2 < lvD; b2++) dl[b2] = (vv[b2] - mem[b2]) * beta;
                    float* out = &core[(size_t)t * valDim + (size_t)vh * lvD];
                    for (int b2 = 0; b2 < lvD; b2++) out[b2] = 0.f;
                    for (int a2 = 0; a2 < lkD; a2++) {
                        float* Sr = S + (size_t)a2 * lvD; float ka = kk[a2], qa = qq[a2];
                        for (int b2 = 0; b2 < lvD; b2++) { Sr[b2] += ka * dl[b2]; out[b2] += Sr[b2] * qa; }
                    }
                    // gated RMSNorm over the head (plain weight), gate = SiLU(z)
                    double ss = 0; for (int b2 = 0; b2 < lvD; b2++) ss += (double)out[b2] * out[b2];
                    float r = 1.f / std::sqrt((float)(ss / lvD) + c_.eps);
                    const float* zt = &zz[(size_t)t * valDim + (size_t)vh * lvD];
                    for (int b2 = 0; b2 < lvD; b2++) out[b2] = gn[b2] * (out[b2] * r) * (zt[b2] / (1.f + std::exp(-zt[b2])));
                }
            }
            linear(core.data(), n, Y.outp, nullptr, o.data(), -1, 0);
            if (traceOn) trStat(l, 0) = 1.f;  // linear-attention (DeltaNet) layer: no attention weights
            linIdx++;
        }
        if (l < (int)koLayer.size() && (koLayer[l] & 1)) std::fill(o.begin(), o.end(), 0.f);
        if (traceOn) {
            const float* on_ = &o[(size_t)(n - 1) * C];
            trStat(l, 2) = norm2(on_, C);
            memcpy(&trOut_[(size_t)l * C], on_, (size_t)C * 4);
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += o[i];
        for (int i = 0; i < n; i++) rms(&x[(size_t)i * C], C, (const float*)Y.post.p, c_.eps, &h[(size_t)i * C]);
        linear(h.data(), n, Y.gate, nullptr, g.data(), l, TG);
        linear(h.data(), n, Y.up, nullptr, u.data(), l, TU);
        for (size_t i = 0; i < g.size(); i++) g[i] = g[i] / (1.f + std::exp(-g[i])) * u[i];
        if (captureMlp) memcpy(&lastMlp[(size_t)l * F], &g[(size_t)(n - 1) * F], F * 4);
        linear(g.data(), n, Y.down, nullptr, o.data(), l, TD);
        if (l < (int)koLayer.size() && (koLayer[l] & 2)) std::fill(o.begin(), o.end(), 0.f);
        if (traceOn) {
            const float* gr = &g[(size_t)(n - 1) * F];
            std::vector<int> idx(F); for (int f = 0; f < F; f++) idx[f] = f;
            std::partial_sort(idx.begin(), idx.begin() + trK, idx.end(), [&](int a2, int b2) { return std::fabs(gr[a2]) > std::fabs(gr[b2]); });
            float* tn = trNeur(l);
            for (int k2 = 0; k2 < trK; k2++) { tn[2 * k2] = (float)idx[k2]; tn[2 * k2 + 1] = gr[idx[k2]]; }
            const float* on_ = &o[(size_t)(n - 1) * C];
            trStat(l, 3) = norm2(on_, C);
            float* acc = &trOut_[(size_t)l * C];
            for (int c = 0; c < C; c++) acc[c] += on_[c];
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += o[i];
        for (const auto& st : steers)
            if (st.layer == l && (int)st.v.size() == C)
                for (int i = 0; i < n; i++) {
                    const int p = start + i;
                    if ((st.from >= 0 && p < st.from) || (st.to >= 0 && p >= st.to)) continue;
                    for (int c = 0; c < C; c++) x[(size_t)i * C + c] += st.scale * st.v[c];
                }
        for (auto& pr : probes)
            if (pr.layer == l && (int)pr.v.size() == C)
                for (int i = 0; i < n; i++) {
                    const int p = start + i;
                    if (p < pr.from || (pr.to >= 0 && p >= pr.to) || pr.count >= pr.max) continue;
                    double d = 0; const float* r = &x[(size_t)i * C];
                    for (int c = 0; c < C; c++) d += (double)r[c] * pr.v[c];
                    pr.sum += d; pr.count++;
                }
        if (l == captureLayer) lastResid.assign(x.begin(), x.end());
        if (meanFrom >= 0) {
            if ((int)layerSum.size() != c_.layers * C) { layerSum.assign((size_t)c_.layers * C, 0.0); layerNorm.assign(c_.layers, 0.0); meanCount = 0; }
            for (int i = std::max(0, meanFrom - start); i < n; i++) {
                const float* r = &x[(size_t)i * C]; double* acc = &layerSum[(size_t)l * C]; double nn = 0;
                for (int c = 0; c < C; c++) { acc[c] += r[c]; nn += (double)r[c] * r[c]; }
                layerNorm[l] += std::sqrt(nn);
                if (l == 0) meanCount++;
            }
        }
        if (traceOn) trStat(l, 1) = norm2(&x[(size_t)(n - 1) * C], C);
    }
    len_ = start + n;
    hist_.resize(start); hist_.insert(hist_.end(), tokens, tokens + n);
    if (allLogits && logits) {
        std::vector<float> rows((size_t)n * C);
        for (int i = 0; i < n; i++) rms(&x[(size_t)i * C], C, (const float*)norm_.p, c_.eps, &rows[(size_t)i * C]);
        rowLogits.resize((size_t)n * c_.vocab);
        linear(rows.data(), n, head_, nullptr, rowLogits.data(), -1, 0);
    }
    if (!logits) return "";
    std::vector<float> last(C);
    rms(&x[(size_t)(n - 1) * C], C, (const float*)norm_.p, c_.eps, last.data());
    if (traceOn) {
        double ss = 0; const float* xr = &x[(size_t)(n - 1) * C];
        for (int c = 0; c < C; c++) ss += (double)xr[c] * xr[c];
        trRinv_ = 1.f / std::sqrt((float)(ss / C) + c_.eps);
    }
    logits->resize(c_.vocab);
    float* lg = logits->data();
    const double ht0 = profOn() ? nowS() : 0;
    linear(last.data(), 1, head_, nullptr, lg, -1, 0);   // same kernels as the layers (four rows per pass)
    if (profOn()) { const double d = nowS() - ht0; gProf[3] += d; gProf[0] -= d; }
    return "";
}

// ---------------------------------------------------------------- leave-one-out attribution
static float logProb(const std::vector<float>& lg, int tok) {
    float mx = lg[0]; for (float v : lg) mx = std::max(mx, v);
    double z = 0; for (float v : lg) z += std::exp((double)v - mx);
    return (float)((double)lg[tok] - mx - std::log(z));
}
std::vector<float> Model::occlusion(const int* tokens, int target, const std::vector<std::vector<std::pair<int, int>>>& units, std::string& err) {
    std::vector<float> out(units.size(), 0.f), lg;
    if (target <= 0) { err = "nothing before that word"; return out; }
    const int k0 = loadSnapshot(tokens, target);
    if (!(err = forward(tokens + k0, target - k0, k0, lg)).empty()) return out;
    const float base = logProb(lg, tokens[target]);
    auto first = [&](int u) { int m = target; for (auto& s : units[u]) m = std::min(m, s.first); return m; };
    // Latest unit first: each run only rewrites the cache from its own start, so earlier units still find a good prefix.
    std::vector<int> order(units.size()); for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
    std::sort(order.begin(), order.end(), [&](int x, int y) { return first(x) > first(y); });
    for (int i : order) {
        const int a = first(i);
        bool okU = !units[i].empty();
        std::vector<char> drop((size_t)target, 0);
        for (auto& s : units[i]) { if (s.first < 0 || s.second <= s.first || s.second > target) { okU = false; break; } for (int p = s.first; p < s.second; p++) drop[p] = 1; }
        if (!okU) continue;
        std::vector<int> mod(tokens, tokens + a);
        for (int p = a; p < target; p++) if (!drop[p]) mod.push_back(tokens[p]);
        if (mod.empty()) continue;
        int s0 = 0;
        if (!c_.hybrid && a > 0 && a <= len_ && (int)hist_.size() >= a) s0 = std::min(a, (int)mod.size() - 1);
        else s0 = std::min(loadSnapshot(mod.data(), (int)mod.size()), (int)mod.size() - 1);
        if (!(err = forward(mod.data() + s0, (int)mod.size() - s0, s0, lg)).empty()) return out;
        out[i] = base - logProb(lg, tokens[target]);
    }
    return out;
}

// ---------------------------------------------------------------- LoRA / training
void Model::loraInit(int r, float alpha, uint32_t seed) {
    lora_ = Lora();
    if (L_.empty() || r <= 0 || r > 64 || c_.hybrid) return;  // LoRA training: Llama/Qwen2/Qwen3 only
    lora_.r = r; lora_.scale = alpha / (float)r; lora_.enabled = true;
    const Layer& Y = L_[0];
    const W* ws[NT] = {&Y.q, &Y.k, &Y.v, &Y.o, &Y.gate, &Y.up, &Y.down};
    for (int t = 0; t < NT; t++) { lora_.in.push_back((int)ws[t]->cols); lora_.out.push_back((int)ws[t]->rows); }
    size_t a = 0, b = 0;
    for (int l = 0; l < c_.layers; l++)
        for (int t = 0; t < NT; t++) {
            lora_.offA.push_back(a); lora_.offB.push_back(b);
            a += (size_t)r * lora_.in[t]; b += (size_t)lora_.out[t] * r;
        }
    lora_.A.resize(a); lora_.B.assign(b, 0.f);
    std::mt19937 rng(seed);
    for (int l = 0; l < c_.layers; l++)
        for (int t = 0; t < NT; t++) {
            float bound = 1.f / std::sqrt((float)lora_.in[t]);
            std::uniform_real_distribution<float> U(-bound, bound);
            float* A = lora_.A.data() + lora_.offA[l * NT + t];
            for (size_t i = 0; i < (size_t)r * lora_.in[t]; i++) A[i] = U(rng);
        }
    gA_.assign(a, 0.f); gB_.assign(b, 0.f); mA_.assign(a, 0.f); vA_.assign(a, 0.f); mB_.assign(b, 0.f); vB_.assign(b, 0.f);
    tStep_ = 0;
}

std::vector<float> Model::connect(int la, const std::vector<int>& a, int lb, const std::vector<int>& b) {
    std::vector<float> out(a.size() * b.size(), 0.f);
    if (L_.empty() || la < 0 || la >= c_.layers || lb < 0 || lb >= c_.layers) return out;
    const W& down = L_[la].down;  // [hidden, inter]: neuron a writes column a
    const W& gate = L_[lb].gate;  // [inter, hidden]: neuron b reads row b
    const float* g = (const float*)L_[lb].post.p;
    const int C = c_.hidden;
    std::vector<float> dir(C), col(C), rowv(C);
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] < 0 || a[i] >= c_.inter) continue;
        for (int d = 0; d < C; d++) { float e; rowGet(down, d, a[i], a[i] + 1, &e); dir[d] = e * g[d]; }
        for (size_t j = 0; j < b.size(); j++) {
            if (b[j] < 0 || b[j] >= c_.inter) continue;
            out[i * b.size() + j] = rowDot(gate, b[j], dir.data());
        }
    }
    return out;
}

// ---------------------------------------------------------------- LoRA training
// dx (T x in, overwritten) = W^T dy + LoRA path; accumulates LoRA gradients.
static void linearBack(const W& w, const float* dy, int T, float* dx) {
    const int64_t out = w.rows, in = w.cols, BLK = 256;
    const int64_t nb = (in + BLK - 1) / BLK;
#pragma omp parallel for schedule(dynamic)
    for (int64_t bi = 0; bi < nb; bi++) {
        int64_t c0 = bi * BLK, c1 = std::min(in, c0 + BLK);
        std::vector<float> tmp(c1 - c0), acc((size_t)T * (c1 - c0), 0.f);
        for (int64_t o = 0; o < out; o++) {
            rowGet(w, o, c0, c1, tmp.data());
            for (int t = 0; t < T; t++) {
                float d = dy[(size_t)t * out + o];
                if (d == 0.f) continue;
                float* a = &acc[(size_t)t * (c1 - c0)];
                for (int64_t i = 0; i < c1 - c0; i++) a[i] += d * tmp[i];
            }
        }
        for (int t = 0; t < T; t++) memcpy(dx + (size_t)t * in + c0, &acc[(size_t)t * (c1 - c0)], (c1 - c0) * 4);
    }
}

float Model::trainForwardBackward(const int* tok, const int* tgt, int T) {
    const int C = c_.hidden, H = c_.heads, KV = c_.kvHeads, D = c_.headDim, F = c_.inter, grp = H / KV, NL = c_.layers;
    const float sc = 1.f / std::sqrt((float)D);
    const size_t TC = (size_t)T * C, TQ_ = (size_t)T * H * D, TK_ = (size_t)T * KV * D, TF = (size_t)T * F;
    // saved activations
    std::vector<float> xin(NL * TC), h1(NL * TC), r1((size_t)NL * T), qr(NL * TQ_), kr(NL * TK_), rq((size_t)NL * T * H), rk((size_t)NL * T * KV);
    std::vector<float> qa(NL * TQ_), ka(NL * TK_), va(NL * TK_), P((size_t)NL * H * T * T), ao(NL * TQ_), xm(NL * TC), h2(NL * TC), r2((size_t)NL * T);
    std::vector<float> ga(NL * TF), ua(NL * TF), act(NL * TF);
    std::vector<float> x(TC), tmp(TC);
    for (int t = 0; t < T; t++) rowGet(embed_, tok[t], 0, C, &x[(size_t)t * C]);
    for (int l = 0; l < NL; l++) {
        const Layer& Y = L_[l];
        float *Xi = &xin[l * TC], *H1 = &h1[l * TC], *Q = &qa[l * TQ_], *K = &ka[l * TK_], *V = &va[l * TK_];
        memcpy(Xi, x.data(), TC * 4);
        for (int t = 0; t < T; t++) rms(&Xi[(size_t)t * C], C, (const float*)Y.in.p, c_.eps, &H1[(size_t)t * C], &r1[(size_t)l * T + t]);
        linear(H1, T, Y.q, &Y.qb, Q, l, TQ);
        linear(H1, T, Y.k, &Y.kb, K, l, TK);
        linear(H1, T, Y.v, &Y.vb, V, l, TV);
        memcpy(&qr[l * TQ_], Q, TQ_ * 4); memcpy(&kr[l * TK_], K, TK_ * 4);
        for (int t = 0; t < T; t++) {
            for (int hh = 0; hh < H; hh++) {
                float* vec = &Q[((size_t)t * H + hh) * D];
                if (c_.qkNorm) rms(vec, D, (const float*)Y.qn.p, c_.eps, vec, &rq[((size_t)l * T + t) * H + hh]);
                rope(vec, D, t, invFreq_.data(), 1.f);
            }
            for (int hh = 0; hh < KV; hh++) {
                float* vec = &K[((size_t)t * KV + hh) * D];
                if (c_.qkNorm) rms(vec, D, (const float*)Y.kn.p, c_.eps, vec, &rk[((size_t)l * T + t) * KV + hh]);
                rope(vec, D, t, invFreq_.data(), 1.f);
            }
        }
        float* Pl = &P[(size_t)l * H * T * T];
        float* AO = &ao[l * TQ_];
#pragma omp parallel for schedule(static)
        for (int hh = 0; hh < H; hh++) {
            int kvh = hh / grp;
            for (int i = 0; i < T; i++) {
                float* p = &Pl[((size_t)hh * T + i) * T];
                const float* qi = &Q[((size_t)i * H + hh) * D];
                float mx = -1e30f;
                for (int j = 0; j <= i; j++) { const float* kj = &K[((size_t)j * KV + kvh) * D]; float d = 0; for (int e = 0; e < D; e++) d += qi[e] * kj[e]; p[j] = d * sc; mx = std::max(mx, p[j]); }
                double sum = 0;
                for (int j = 0; j <= i; j++) { p[j] = std::exp(p[j] - mx); sum += p[j]; }
                for (int j = 0; j <= i; j++) p[j] = (float)(p[j] / sum);
                for (int j = i + 1; j < T; j++) p[j] = 0.f;
                float* out = &AO[((size_t)i * H + hh) * D];
                for (int e = 0; e < D; e++) out[e] = 0.f;
                for (int j = 0; j <= i; j++) { const float* vj = &V[((size_t)j * KV + kvh) * D]; for (int e = 0; e < D; e++) out[e] += p[j] * vj[e]; }
            }
        }
        linear(AO, T, Y.o, nullptr, tmp.data(), l, TO);
        for (size_t i = 0; i < TC; i++) x[i] += tmp[i];
        memcpy(&xm[l * TC], x.data(), TC * 4);
        float* H2 = &h2[l * TC];
        for (int t = 0; t < T; t++) rms(&x[(size_t)t * C], C, (const float*)Y.post.p, c_.eps, &H2[(size_t)t * C], &r2[(size_t)l * T + t]);
        float *G = &ga[l * TF], *U = &ua[l * TF], *A = &act[l * TF];
        linear(H2, T, Y.gate, nullptr, G, l, TG);
        linear(H2, T, Y.up, nullptr, U, l, TU);
        for (size_t i = 0; i < TF; i++) A[i] = G[i] / (1.f + std::exp(-G[i])) * U[i];
        linear(A, T, Y.down, nullptr, tmp.data(), l, TD);
        for (size_t i = 0; i < TC; i++) x[i] += tmp[i];
    }
    // loss over target positions
    std::vector<int> pos;
    for (int t = 0; t < T; t++) if (tgt[t] >= 0 && tgt[t] < c_.vocab) pos.push_back(t);
    if (pos.empty()) return 0.f;
    const int NP = (int)pos.size();
    std::vector<float> hf((size_t)NP * C), rf(NP), dlog((size_t)NP * c_.vocab);
    for (int i = 0; i < NP; i++) rms(&x[(size_t)pos[i] * C], C, (const float*)norm_.p, c_.eps, &hf[(size_t)i * C], &rf[i]);
    double loss = 0;
    for (int i = 0; i < NP; i++) {
        float* lg = &dlog[(size_t)i * c_.vocab];
        const float* hv = &hf[(size_t)i * C];
#pragma omp parallel for schedule(static)
        for (int v = 0; v < c_.vocab; v++) lg[v] = rowDot(head_, v, hv);
        float mx = *std::max_element(lg, lg + c_.vocab);
        double sum = 0; for (int v = 0; v < c_.vocab; v++) { lg[v] = std::exp(lg[v] - mx); sum += lg[v]; }
        for (int v = 0; v < c_.vocab; v++) lg[v] = (float)(lg[v] / sum);
        loss -= std::log(std::max(lg[tgt[pos[i]]], 1e-30f));
        for (int v = 0; v < c_.vocab; v++) lg[v] /= (float)NP;
        lg[tgt[pos[i]]] -= 1.f / (float)NP;
    }
    // ---- backward ----
    std::vector<float> dhf((size_t)NP * C);
    linearBack(head_, dlog.data(), NP, dhf.data());
    std::vector<float> dx(TC, 0.f);
    for (int i = 0; i < NP; i++) rmsBack(&x[(size_t)pos[i] * C], &dhf[(size_t)i * C], C, (const float*)norm_.p, rf[i], &dx[(size_t)pos[i] * C]);

    std::vector<float> dA(TF), dG(TF), dU(TF), dh(TC), dh2(TC), dao(TQ_), dq(TQ_), dk(TK_), dv(TK_), buf(std::max(TF, TQ_));
    // LoRA-aware backward of y = W x (+ lora): writes dx_ (T x in), accumulates LoRA grads
    auto back = [&](const W& w, const float* xin_, const float* dy, int l, int target, float* dxo) {
        linearBack(w, dy, T, dxo);
        if (!lora_.enabled) return;
        const int r = lora_.r, in = (int)w.cols, out = (int)w.rows;
        const float* A_ = lora_.A.data() + lora_.offA[l * NT + target];
        const float* B_ = lora_.B.data() + lora_.offB[l * NT + target];
        float* gA = gA_.data() + lora_.offA[l * NT + target];
        float* gB = gB_.data() + lora_.offB[l * NT + target];
        std::vector<float> a((size_t)T * r), gb((size_t)T * r);
        for (int t = 0; t < T; t++)
            for (int j = 0; j < r; j++) {
                float s = 0, s2 = 0;
                const float* Aj = A_ + (size_t)j * in; const float* xt = xin_ + (size_t)t * in;
                for (int i = 0; i < in; i++) s += Aj[i] * xt[i];
                const float* dyt = dy + (size_t)t * out;
                for (int o = 0; o < out; o++) s2 += B_[(size_t)o * r + j] * dyt[o];
                a[(size_t)t * r + j] = s; gb[(size_t)t * r + j] = s2 * lora_.scale;
            }
#pragma omp parallel for schedule(static)
        for (int o = 0; o < out; o++)
            for (int t = 0; t < T; t++) { float d = dy[(size_t)t * out + o] * lora_.scale; if (d != 0.f) for (int j = 0; j < r; j++) gB[(size_t)o * r + j] += d * a[(size_t)t * r + j]; }
#pragma omp parallel for schedule(static)
        for (int j = 0; j < r; j++)
            for (int t = 0; t < T; t++) { float g = gb[(size_t)t * r + j]; const float* xt = xin_ + (size_t)t * in; float* gAj = gA + (size_t)j * in; for (int i = 0; i < in; i++) gAj[i] += g * xt[i]; }
        for (int t = 0; t < T; t++) {
            float* dxt = dxo + (size_t)t * in;
            for (int j = 0; j < r; j++) { float g = gb[(size_t)t * r + j]; const float* Aj = A_ + (size_t)j * in; for (int i = 0; i < in; i++) dxt[i] += g * Aj[i]; }
        }
    };

    for (int l = NL - 1; l >= 0; l--) {
        const Layer& Y = L_[l];
        float *G = &ga[l * TF], *U = &ua[l * TF], *A = &act[l * TF];
        // MLP
        back(Y.down, A, dx.data(), l, TD, dA.data());
        for (size_t i = 0; i < TF; i++) {
            float s = 1.f / (1.f + std::exp(-G[i])), silu = G[i] * s;
            dU[i] = dA[i] * silu;
            dG[i] = dA[i] * U[i] * s * (1.f + G[i] * (1.f - s));
        }
        back(Y.gate, &h2[l * TC], dG.data(), l, TG, dh2.data());
        back(Y.up, &h2[l * TC], dU.data(), l, TU, dh.data());
        for (size_t i = 0; i < TC; i++) dh2[i] += dh[i];
        for (int t = 0; t < T; t++) rmsBack(&xm[l * TC + (size_t)t * C], &dh2[(size_t)t * C], C, (const float*)Y.post.p, r2[(size_t)l * T + t], &dx[(size_t)t * C]);
        // attention
        back(Y.o, &ao[l * TQ_], dx.data(), l, TO, dao.data());
        std::fill(dq.begin(), dq.end(), 0.f); std::fill(dk.begin(), dk.end(), 0.f); std::fill(dv.begin(), dv.end(), 0.f);
        const float *Q = &qa[l * TQ_], *K = &ka[l * TK_], *V = &va[l * TK_], *Pl = &P[(size_t)l * H * T * T];
#pragma omp parallel for schedule(static)
        for (int kvh = 0; kvh < KV; kvh++) {
            std::vector<float> dp(T);
            for (int hh = kvh * grp; hh < (kvh + 1) * grp; hh++)
                for (int i = 0; i < T; i++) {
                    const float* p = &Pl[((size_t)hh * T + i) * T];
                    const float* d = &dao[((size_t)i * H + hh) * D];
                    float dot = 0;
                    for (int j = 0; j <= i; j++) {
                        const float* vj = &V[((size_t)j * KV + kvh) * D];
                        float* dvj = &dv[((size_t)j * KV + kvh) * D];
                        float s = 0; for (int e = 0; e < D; e++) { s += d[e] * vj[e]; dvj[e] += p[j] * d[e]; }
                        dp[j] = s; dot += p[j] * s;
                    }
                    const float* qi = &Q[((size_t)i * H + hh) * D];
                    float* dqi = &dq[((size_t)i * H + hh) * D];
                    for (int j = 0; j <= i; j++) {
                        float ds = p[j] * (dp[j] - dot) * sc;
                        const float* kj = &K[((size_t)j * KV + kvh) * D];
                        float* dkj = &dk[((size_t)j * KV + kvh) * D];
                        for (int e = 0; e < D; e++) { dqi[e] += ds * kj[e]; dkj[e] += ds * qi[e]; }
                    }
                }
        }
        // undo rope, then q/k norm
        for (int t = 0; t < T; t++) {
            for (int hh = 0; hh < H; hh++) {
                float* g = &dq[((size_t)t * H + hh) * D];
                rope(g, D, t, invFreq_.data(), -1.f);
                if (c_.qkNorm) {
                    std::vector<float> gin(D, 0.f);
                    rmsBack(&qr[l * TQ_ + ((size_t)t * H + hh) * D], g, D, (const float*)Y.qn.p, rq[((size_t)l * T + t) * H + hh], gin.data());
                    memcpy(g, gin.data(), D * 4);
                }
            }
            for (int hh = 0; hh < KV; hh++) {
                float* g = &dk[((size_t)t * KV + hh) * D];
                rope(g, D, t, invFreq_.data(), -1.f);
                if (c_.qkNorm) {
                    std::vector<float> gin(D, 0.f);
                    rmsBack(&kr[l * TK_ + ((size_t)t * KV + hh) * D], g, D, (const float*)Y.kn.p, rk[((size_t)l * T + t) * KV + hh], gin.data());
                    memcpy(g, gin.data(), D * 4);
                }
            }
        }
        float* H1 = &h1[l * TC];
        back(Y.q, H1, dq.data(), l, TQ, dh.data());
        back(Y.k, H1, dk.data(), l, TK, dh2.data());
        for (size_t i = 0; i < TC; i++) dh[i] += dh2[i];
        back(Y.v, H1, dv.data(), l, TV, dh2.data());
        for (size_t i = 0; i < TC; i++) dh[i] += dh2[i];
        for (int t = 0; t < T; t++) rmsBack(&xin[l * TC + (size_t)t * C], &dh[(size_t)t * C], C, (const float*)Y.in.p, r1[(size_t)l * T + t], &dx[(size_t)t * C]);
    }
    (void)buf;
    return (float)(loss / NP);
}

float Model::trainStep(const int* tokens, const int* targets, int T, float lr, float clip) {
    if (!lora_.enabled || L_.empty() || T <= 1) return std::nanf("");
    for (int i = 0; i < T; i++) if (tokens[i] < 0 || tokens[i] >= c_.vocab) return std::nanf("");
    std::fill(gA_.begin(), gA_.end(), 0.f);
    std::fill(gB_.begin(), gB_.end(), 0.f);
    float loss = trainForwardBackward(tokens, targets, T);
    if (lr <= 0) return loss;
    float s = 1.f;
    if (clip > 0) {
        double n2 = 0;
        for (float g : gA_) n2 += (double)g * g;
        for (float g : gB_) n2 += (double)g * g;
        if (std::sqrt(n2) > clip) s = (float)(clip / std::sqrt(n2));
    }
    tStep_++;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, bc1 = 1.f - std::pow(b1, (float)tStep_), sbc2 = std::sqrt(1.f - std::pow(b2, (float)tStep_));
    auto adam = [&](std::vector<float>& p, const std::vector<float>& g, std::vector<float>& m, std::vector<float>& v) {
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < p.size(); i++) {
            float gi = g[i] * s;
            m[i] = b1 * m[i] + (1 - b1) * gi;
            v[i] = b2 * v[i] + (1 - b2) * gi * gi;
            p[i] -= (lr / bc1) * m[i] / (std::sqrt(v[i]) / sbc2 + eps);
        }
    };
    adam(lora_.A, gA_, mA_, vA_);
    adam(lora_.B, gB_, mB_, vB_);
    return loss;
}

// ---------------------------------------------------------------- int8 compression
std::string quantizeToInt8(const std::vector<std::string>& src, const std::string& dst) { return quantize(src, dst, 8); }

std::string quantize(const std::vector<std::string>& src, const std::string& dst, int bits) {
    if (bits != 8 && bits != 4) return "bits must be 8 or 4";
    struct Item { std::string name, dt; std::vector<int64_t> shape; const char* p; const float* scale = nullptr; };
    std::vector<Item> items;
    std::vector<std::pair<void*, size_t>> maps;
    auto cleanup = [&]() { for (auto& m : maps) munmap(m.first, m.second); };
    for (const auto& path : src) {
        std::map<std::string, gpt2::StEntry> h; uint64_t ds; std::string err;
        if (!gpt2::readSafetensorsHeader(path, h, ds, err)) { cleanup(); return err; }
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { cleanup(); return "cannot open " + path; }
        struct stat sb {}; fstat(fd, &sb);
        void* m = mmap(nullptr, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) { cleanup(); return "mmap failed"; }
        maps.push_back({m, (size_t)sb.st_size});
        for (auto& [name, e] : h) {
            // An 8-bit copy made by this app can be rewritten as 4-bit (each row is read back at full precision first).
            if (e.dtype != "F32" && e.dtype != "F16" && e.dtype != "BF16" && e.dtype != "I8") { cleanup(); return name + ": cannot compress type " + e.dtype; }
            items.push_back({name, e.dtype, e.shape, (const char*)m + ds + e.begin});
        }
    }
    {
        std::map<std::string, const Item*> byName;
        for (auto& it : items) byName[it.name] = &it;
        std::vector<Item> kept;
        for (auto& it : items) {
            const size_t k = it.name.size();
            if (k > 7 && it.name.compare(k - 7, 7, ".qscale") == 0) {
                auto b = byName.find(it.name.substr(0, k - 7));
                if (b != byName.end() && b->second->dt == "I8") continue;  // made again for the new copy
            }
            if (it.dt == "I8") {
                auto sc = byName.find(it.name + ".qscale");
                if (it.shape.size() != 2 || sc == byName.end() || sc->second->dt != "F32") { cleanup(); return it.name + ": 8-bit weights without their scales"; }
                Item c = it; c.scale = (const float*)sc->second->p; kept.push_back(c); continue;
            }
            kept.push_back(it);
        }
        items.swap(kept);
    }
    // layout: 2-D -> I8 [r,c] + F32 scale [r]; others -> F32
    std::string header = "{";
    uint64_t off = 0;
    struct Out { const Item* it; bool q; uint64_t o, n, so; bool q4; };
    std::vector<Out> outs;
    auto shp = [](const std::vector<int64_t>& s) { std::string r = "["; for (size_t i = 0; i < s.size(); i++) r += (i ? "," : "") + std::to_string(s[i]); return r + "]"; };
    for (auto& it : items) {
        uint64_t numel = 1; for (auto d : it.shape) numel *= d;
        bool q = it.shape.size() == 2;
        Out o{&it, q, off, numel, 0, q && bits == 4 && it.shape[1] % 32 == 0};
        if (o.q4) {
            const uint64_t g = (uint64_t)it.shape[0] * (it.shape[1] / 32);
            header += (header.size() > 1 ? "," : "") + std::string("\"") + it.name + "\":{\"dtype\":\"I4\",\"shape\":" + shp(it.shape) + ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + numel / 2) + "]}";
            off = (off + numel / 2 + 63) / 64 * 64;
            o.so = off;
            header += ",\"" + it.name + ".qscale\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(it.shape[0]) + "," + std::to_string(it.shape[1] / 32) + "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + g * 4) + "]}";
            off = (off + g * 4 + 63) / 64 * 64;
        } else if (q) {
            header += (header.size() > 1 ? "," : "") + std::string("\"") + it.name + "\":{\"dtype\":\"I8\",\"shape\":" + shp(it.shape) + ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + numel) + "]}";
            off = (off + numel + 63) / 64 * 64;
            o.so = off;
            header += ",\"" + it.name + ".qscale\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(it.shape[0]) + "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + it.shape[0] * 4) + "]}";
            off = (off + it.shape[0] * 4 + 63) / 64 * 64;
        } else {
            header += (header.size() > 1 ? "," : "") + std::string("\"") + it.name + "\":{\"dtype\":\"F32\",\"shape\":" + shp(it.shape) + ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + numel * 4) + "]}";
            off = (off + numel * 4 + 63) / 64 * 64;
        }
        outs.push_back(o);
    }
    header += "}";
    while ((8 + header.size()) % 64) header += ' ';
    std::string tmp = dst + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) { cleanup(); return "cannot create " + tmp; }
    uint64_t hl = header.size();
    bool ok = fwrite(&hl, 8, 1, f) == 1 && fwrite(header.data(), 1, hl, f) == hl;
    const uint64_t base = 8 + hl;
    auto padTo = [&](uint64_t pos) { long cur = ftell(f); if ((uint64_t)cur < base + pos) { std::vector<char> z(base + pos - cur, 0); ok = ok && fwrite(z.data(), 1, z.size(), f) == z.size(); } };
    for (auto& o : outs) {
        const Item& it = *o.it;
        W w; w.p = it.p; w.dt = it.dt == "F32" ? F32 : it.dt == "F16" ? F16 : it.dt == "I8" ? I8 : BF16; w.scale = it.scale;
        w.rows = o.q ? it.shape[0] : 1; w.cols = o.q ? it.shape[1] : (int64_t)o.n;
        padTo(o.o);
        if (o.q4) {
            // Per group of 32: the value with the largest size maps to -8, so the full 16 levels are used (as Q4_0).
            const int64_t G = w.cols / 32;
            std::vector<float> row(w.cols), scales((size_t)w.rows * G);
            std::vector<uint8_t> qrow(w.cols / 2);
            for (int64_t r = 0; r < w.rows && ok; r++) {
                rowGet(w, r, 0, w.cols, row.data());
                for (int64_t b = 0; b < G; b++) {
                    const float* x = &row[b * 32];
                    float mx = 0.f, amax = 0.f;
                    for (int j = 0; j < 32; j++) if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); mx = x[j]; }
                    // Try a few scales near that one and keep the one with the smallest squared error.
                    float d = mx / -8.f, best = 1e30f;
                    for (float fct : {1.f, .97f, .94f, .91f, .88f, 1.03f}) {
                        const float dd = mx / -8.f * fct, iid = dd != 0.f ? 1.f / dd : 0.f;
                        float e = 0.f;
                        for (int j = 0; j < 32; j++) { const float qv = (float)(std::min(15, std::max(0, (int)std::lround(x[j] * iid) + 8)) - 8) * dd - x[j]; e += qv * qv; }
                        if (e < best) { best = e; d = dd; }
                    }
                    const float id = d != 0.f ? 1.f / d : 0.f;
                    scales[(size_t)r * G + b] = d;
                    for (int j = 0; j < 16; j++) {
                        const int lo = std::min(15, std::max(0, (int)std::lround(x[j] * id) + 8));
                        const int hi = std::min(15, std::max(0, (int)std::lround(x[j + 16] * id) + 8));
                        qrow[b * 16 + j] = (uint8_t)(lo | (hi << 4));
                    }
                }
                ok = fwrite(qrow.data(), 1, qrow.size(), f) == qrow.size();
            }
            padTo(o.so);
            ok = ok && fwrite(scales.data(), 4, scales.size(), f) == scales.size();
        } else if (o.q) {
            std::vector<float> row(w.cols), scales(w.rows);
            std::vector<int8_t> qrow(w.cols);
            for (int64_t r = 0; r < w.rows && ok; r++) {
                rowGet(w, r, 0, w.cols, row.data());
                float mx = 0; for (float v : row) mx = std::max(mx, std::fabs(v));
                float s = mx > 0 ? mx / 127.f : 1.f;
                for (int64_t c = 0; c < w.cols; c++) qrow[c] = (int8_t)std::lround(std::max(-127.f, std::min(127.f, row[c] / s)));
                scales[r] = s;
                ok = fwrite(qrow.data(), 1, w.cols, f) == (size_t)w.cols;
            }
            padTo(o.so);
            ok = ok && fwrite(scales.data(), 4, w.rows, f) == (size_t)w.rows;
        } else {
            std::vector<float> row(w.cols);
            rowGet(w, 0, 0, w.cols, row.data());
            ok = ok && fwrite(row.data(), 4, w.cols, f) == (size_t)w.cols;
        }
    }
    cleanup();
    if (fclose(f) != 0) ok = false;
    if (!ok) { remove(tmp.c_str()); return "write failed (disk full?)"; }
    if (rename(tmp.c_str(), dst.c_str()) != 0) return "cannot rename output";
    return "";
}

// ---------------------------------------------------------------- benchmark
std::vector<float> Model::attribute(int tok) const {
    const int TL = c_.layers, C = c_.hidden;
    std::vector<float> out((size_t)TL + 2, 0.f);
    if ((int)trOut_.size() != (TL + 1) * C || tok < 0 || tok >= c_.vocab) return out;
    const float* nw = (const float*)norm_.p;
    std::vector<float> v(C);
    double total = 0;
    for (int l = 0; l <= TL; l++) {
        const float* r = &trOut_[(size_t)l * C];
        for (int c = 0; c < C; c++) v[c] = r[c] * nw[c] * trRinv_;
        out[l] = rowDot(head_, tok, v.data());
        total += out[l];
    }
    out[TL + 1] = (float)total;
    return out;
}

std::vector<float> benchmark() {
    const size_t N = 32u << 20;  // 32M floats = 128 MB per buffer
    std::vector<float> a(N, 1.f), b(N, 0.f);
    auto t0 = std::chrono::steady_clock::now();
    const int reps = 6;
    for (int r = 0; r < reps; r++) {
#pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)N; i += 16384) memcpy(&b[i], &a[i], std::min((size_t)16384, N - i) * 4);
        a[r] = b[r + 1];
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    float bw = (float)(2.0 * reps * N * 4 / s / 1e9);
    const int M = 384;
    std::vector<float> x(M * M, 0.5f), w(M * M, 0.25f), y(M * M);
    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 3; r++) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; i++)
            for (int j = 0; j < M; j++) { float acc = 0; const float* xi = &x[i * M]; const float* wj = &w[j * M]; for (int k = 0; k < M; k++) acc += xi[k] * wj[k]; y[i * M + j] = acc; }
    }
    s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    float gf = (float)(3.0 * 2.0 * M * M * M / s / 1e9);
    return {bw, gf + y[7] * 0.f};
}

}  // namespace lm
