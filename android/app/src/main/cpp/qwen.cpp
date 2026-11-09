#include "qwen.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "gpt2.h"  // readSafetensorsHeader
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace qwen {

static inline float bf(uint16_t u) {
    uint32_t b = (uint32_t)u << 16;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// dot product of a bf16 weight row with a float vector
static inline float dotBF16(const uint16_t* w, const float* x, int n) {
    int i = 0;
    float s = 0.f;
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
    for (; i + 16 <= n; i += 16) {
        uint16x8_t w0 = vld1q_u16(w + i), w1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w0), 16)), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16)), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w1), 16)), vld1q_f32(x + i + 12));
    }
    s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
    for (; i < n; i++) s += bf(w[i]) * x[i];
    return s;
}

// y[T, out] = x[T, in] @ W^T, with W in nn.Linear layout [out, in] (bf16)
static void matmul(const float* x, int T, int in, const uint16_t* W, int out, float* y) {
#pragma omp parallel for schedule(static)
    for (int o = 0; o < out; o++) {
        const uint16_t* row = W + (size_t)o * in;
        for (int t = 0; t < T; t++) y[(size_t)t * out + o] = dotBF16(row, x + (size_t)t * in, in);
    }
}

static void rmsnorm(float* x, int n, const uint16_t* w, float eps, float* out) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = 1.f / std::sqrt((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = bf(w[i]) * (x[i] * r);
}

QwenModel::~QwenModel() {
    for (auto& m : maps_) munmap(m.first, m.second);
}

const uint16_t* QwenModel::get(const std::string& name, std::string& err) {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) { if (err.empty()) err = "missing tensor " + name; return nullptr; }
    return it->second;
}

std::string QwenModel::load(const std::vector<std::string>& shards, int ctx) {
    std::map<std::string, std::vector<int64_t>> shapes;
    for (const auto& path : shards) {
        std::map<std::string, gpt2::StEntry> h;
        uint64_t ds = 0;
        std::string err;
        if (!gpt2::readSafetensorsHeader(path, h, ds, err)) return err;
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return "cannot open " + path;
        struct stat sb {};
        fstat(fd, &sb);
        void* m = mmap(nullptr, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) return "mmap failed for " + path;
        maps_.push_back({m, (size_t)sb.st_size});
        for (auto& [name, e] : h) {
            if (e.dtype != "BF16") return name + " is " + e.dtype + ", expected BF16";
            if (ds + e.end > (uint64_t)sb.st_size) return "file truncated: " + path;
            const char* p = (const char*)m + ds + e.begin;
            if ((uintptr_t)p % 2 != 0) {  // misaligned: copy
                copies_.emplace_back((e.end - e.begin) / 2);
                memcpy(copies_.back().data(), p, e.end - e.begin);
                tensors_[name] = copies_.back().data();
            } else {
                tensors_[name] = (const uint16_t*)p;
            }
            shapes[name] = e.shape;
        }
    }
    // Derive the configuration from the tensor shapes.
    auto shape = [&](const std::string& n) { auto it = shapes.find(n); return it == shapes.end() ? std::vector<int64_t>{} : it->second; };
    auto emb = shape("model.embed_tokens.weight");
    auto qn = shape("model.layers.0.self_attn.q_norm.weight");
    auto qp = shape("model.layers.0.self_attn.q_proj.weight");
    auto kp = shape("model.layers.0.self_attn.k_proj.weight");
    auto gp = shape("model.layers.0.mlp.gate_proj.weight");
    if (emb.size() != 2 || qn.size() != 1 || qp.size() != 2 || kp.size() != 2 || gp.size() != 2) return "unexpected tensor layout (not a Qwen3 model?)";
    cfg_.vocab = (int)emb[0]; cfg_.hidden = (int)emb[1]; cfg_.headDim = (int)qn[0];
    cfg_.heads = (int)(qp[0] / cfg_.headDim); cfg_.kvHeads = (int)(kp[0] / cfg_.headDim); cfg_.inter = (int)gp[0];
    while (shapes.count("model.layers." + std::to_string(cfg_.layers) + ".input_layernorm.weight")) cfg_.layers++;
    if (cfg_.layers == 0 || cfg_.heads % cfg_.kvHeads != 0) return "bad model configuration";

    std::string err;
    embed_ = get("model.embed_tokens.weight", err);
    norm_ = get("model.norm.weight", err);
    lmHead_ = tensors_.count("lm_head.weight") ? tensors_["lm_head.weight"] : embed_;  // tied embeddings
    for (int l = 0; l < cfg_.layers; l++) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        L_.push_back({get(p + "self_attn.q_proj.weight", err), get(p + "self_attn.k_proj.weight", err),
                      get(p + "self_attn.v_proj.weight", err), get(p + "self_attn.o_proj.weight", err),
                      get(p + "self_attn.q_norm.weight", err), get(p + "self_attn.k_norm.weight", err),
                      get(p + "input_layernorm.weight", err), get(p + "post_attention_layernorm.weight", err),
                      get(p + "mlp.gate_proj.weight", err), get(p + "mlp.up_proj.weight", err),
                      get(p + "mlp.down_proj.weight", err)});
    }
    if (!err.empty()) return err;
    ctx_ = ctx;
    size_t kv = (size_t)cfg_.layers * ctx_ * cfg_.kvHeads * cfg_.headDim;
    try { kc_.assign(kv, 0.f); vc_.assign(kv, 0.f); } catch (...) { return "not enough memory for the KV cache"; }
    invFreq_.resize(cfg_.headDim / 2);
    for (int i = 0; i < cfg_.headDim / 2; i++)
        invFreq_[i] = 1.f / std::pow(cfg_.ropeTheta, (float)(2 * i) / (float)cfg_.headDim);
    len_ = 0;
    return "";
}

std::string QwenModel::forward(const int* tokens, int n, int start, std::vector<float>& logits) {
    if (L_.empty()) return "model not loaded";
    if (n <= 0 || start < 0 || start > len_) return "bad position";
    if (start + n > ctx_) return "conversation too long for the context (" + std::to_string(ctx_) + " tokens)";
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= cfg_.vocab) return "bad token id";
    const int C = cfg_.hidden, H = cfg_.heads, KV = cfg_.kvHeads, D = cfg_.headDim, F = cfg_.inter;
    const int grp = H / KV, T = start + n;
    const float scale = 1.f / std::sqrt((float)D);

    std::vector<float> x((size_t)n * C), h((size_t)n * C), q((size_t)n * H * D), k((size_t)n * KV * D), v((size_t)n * KV * D);
    std::vector<float> att((size_t)n * H * D), o((size_t)n * C), g((size_t)n * F), u((size_t)n * F);
    for (int i = 0; i < n; i++)
        for (int c = 0; c < C; c++) x[(size_t)i * C + c] = bf(embed_[(size_t)tokens[i] * C + c]);
    if (captureMlp) lastMlp.assign((size_t)cfg_.layers * F, 0.f);

    for (int l = 0; l < cfg_.layers; l++) {
        const Layer& W = L_[l];
        for (int i = 0; i < n; i++) rmsnorm(&x[(size_t)i * C], C, W.inLn, cfg_.eps, &h[(size_t)i * C]);
        matmul(h.data(), n, C, W.q, H * D, q.data());
        matmul(h.data(), n, C, W.k, KV * D, k.data());
        matmul(h.data(), n, C, W.v, KV * D, v.data());
        // per-head RMSNorm on q and k, then rotary position embedding (rotate_half convention)
        for (int i = 0; i < n; i++) {
            int pos = start + i;
            for (int hh = 0; hh < H + KV; hh++) {
                float* vec = hh < H ? &q[((size_t)i * H + hh) * D] : &k[((size_t)i * KV + (hh - H)) * D];
                rmsnorm(vec, D, hh < H ? W.qn : W.kn, cfg_.eps, vec);
                for (int j = 0; j < D / 2; j++) {
                    float f = (float)pos * invFreq_[j];
                    float cs = std::cos(f), sn = std::sin(f);
                    float a = vec[j], b = vec[j + D / 2];
                    vec[j] = a * cs - b * sn;
                    vec[j + D / 2] = b * cs + a * sn;
                }
            }
        }
        float* kc = &kc_[(size_t)l * ctx_ * KV * D];
        float* vc = &vc_[(size_t)l * ctx_ * KV * D];
        memcpy(kc + (size_t)start * KV * D, k.data(), (size_t)n * KV * D * sizeof(float));
        memcpy(vc + (size_t)start * KV * D, v.data(), (size_t)n * KV * D * sizeof(float));
#pragma omp parallel for schedule(static)
        for (int hh = 0; hh < H; hh++) {
            int kvh = hh / grp;
            std::vector<float> sc(T);
            for (int i = 0; i < n; i++) {
                int pos = start + i;
                const float* qi = &q[((size_t)i * H + hh) * D];
                float mx = -std::numeric_limits<float>::infinity();
                for (int j = 0; j <= pos; j++) {
                    const float* kj = kc + ((size_t)j * KV + kvh) * D;
                    float s = 0.f;
                    for (int d = 0; d < D; d++) s += qi[d] * kj[d];
                    sc[j] = s * scale;
                    mx = std::max(mx, sc[j]);
                }
                double sum = 0;
                for (int j = 0; j <= pos; j++) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                float inv = (float)(1.0 / sum);
                float* out = &att[((size_t)i * H + hh) * D];
                for (int d = 0; d < D; d++) out[d] = 0.f;
                for (int j = 0; j <= pos; j++) {
                    float p = sc[j] * inv;
                    const float* vj = vc + ((size_t)j * KV + kvh) * D;
                    for (int d = 0; d < D; d++) out[d] += p * vj[d];
                }
            }
        }
        matmul(att.data(), n, H * D, W.o, C, o.data());
        for (size_t i = 0; i < x.size(); i++) x[i] += o[i];
        // SwiGLU MLP
        for (int i = 0; i < n; i++) rmsnorm(&x[(size_t)i * C], C, W.postLn, cfg_.eps, &h[(size_t)i * C]);
        matmul(h.data(), n, C, W.gate, F, g.data());
        matmul(h.data(), n, C, W.up, F, u.data());
        for (size_t i = 0; i < g.size(); i++) g[i] = g[i] / (1.f + std::exp(-g[i])) * u[i];
        if (captureMlp) memcpy(&lastMlp[(size_t)l * F], &g[(size_t)(n - 1) * F], F * sizeof(float));
        matmul(g.data(), n, F, W.down, C, o.data());
        for (size_t i = 0; i < x.size(); i++) x[i] += o[i];
    }
    len_ = T;
    std::vector<float> last(C);
    rmsnorm(&x[(size_t)(n - 1) * C], C, norm_, cfg_.eps, last.data());
    logits.resize(cfg_.vocab);
    matmul(last.data(), 1, C, lmHead_, cfg_.vocab, logits.data());
    return "";
}

}  // namespace qwen
