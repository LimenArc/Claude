// Desktop test for lm.cpp vs transformers/PEFT: inference, int8 compression, LoRA gradients and AdamW steps.
//   ./test_lm <refs.safetensors> <scratch dir> <model.safetensors files...>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include "gpt2.h"
#include "lm.h"

static std::map<std::string, gpt2::StEntry> H; static uint64_t DS; static const char* RP;
template <class T> static std::vector<T> get(const std::string& k) {
    auto& e = H.at(k); std::vector<T> v((e.end - e.begin) / sizeof(T));
    FILE* f = fopen(RP, "rb"); fseeko(f, (off_t)(DS + e.begin), SEEK_SET); size_t g = fread(v.data(), sizeof(T), v.size(), f); fclose(f); (void)g; return v;
}
static int argmax(const std::vector<float>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); }
static int fails = 0;
static void check(const char* w, double d, double tol) { bool ok = d <= tol; if (!ok) fails++; printf("  %-46s %.3e (tol %.0e) %s\n", w, d, tol, ok ? "ok" : "FAIL"); }
static double secs(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

static void inference(lm::Model& m, const char* label, bool exact) {
    auto toks = get<int>("inf.tokens"); auto ref = get<float>("inf.logits_last"); auto greedy = get<int>("inf.greedy");
    std::vector<float> lg;
    auto t0 = std::chrono::steady_clock::now();
    std::string e = m.forward(toks.data(), (int)toks.size(), 0, lg);
    if (!e.empty()) { printf("forward: %s\n", e.c_str()); fails++; return; }
    double d = 0; for (size_t i = 0; i < ref.size(); i++) d = std::max(d, (double)std::fabs(lg[i] - ref[i]));
    printf("%s: prompt %zu tokens %.2f s, top-1 %d vs %d\n", label, toks.size(), secs(t0), argmax(lg), argmax(ref));
    if (exact) check("max logit diff", d, 2e-2); else printf("  max logit diff %.3f (8-bit, informational)\n", d);
    if (argmax(lg) != argmax(ref)) { printf("  top-1 FAIL\n"); fails++; }
    int pos = (int)toks.size(), match = 0;
    for (size_t g = 0; g < greedy.size(); g++) { if (argmax(lg) == greedy[g]) match++; int tk = greedy[g]; m.forward(&tk, 1, pos++, lg); }
    printf("  greedy tokens matching: %d / %zu\n", match, greedy.size());
    if (match < (int)greedy.size() - (exact ? 0 : 2)) fails++;
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    RP = argv[1]; std::string err;
    gpt2::readSafetensorsHeader(RP, H, DS, err);
    std::vector<std::string> files(argv + 3, argv + argc);
    auto cfg = get<float>("cfg");
    {
        lm::Model m;
        err = m.load(files, 512, cfg);
        if (!err.empty()) { printf("load: %s\n", err.c_str()); return 1; }
        auto& c = m.config();
        printf("layers %d hidden %d mlp %d heads %d/%d headDim %d vocab %d qkNorm %d qkvBias %d\n", c.layers, c.hidden, c.inter, c.heads, c.kvHeads, c.headDim, c.vocab, c.qkNorm, c.qkvBias);
        inference(m, "bf16 model", true);
        {   // live trace for the neural web: per-layer attribution must add up to the logit of the chosen word
            auto toks = get<int>("inf.tokens"); std::vector<float> lg;
            m.traceOn = true; m.forward(toks.data(), (int)toks.size(), 0, lg); m.traceOn = false;
            int best = argmax(lg); auto a = m.attribute(best);
            int L = c.layers; bool shape = (int)m.trace.size() == 4 + L * (4 + 2 * m.traceK + m.traceW) && (int)a.size() == L + 2;
            if (!shape) { printf("trace shape FAIL\n"); fails++; }
            else {
                check("trace: layer attribution sums to the logit", std::fabs(a[L + 1] - lg[best]) / std::max(1.f, std::fabs(lg[best])), 1e-3);
                float am = 0; for (int i = 0; i < m.traceW; i++) am += m.trace[4 + (size_t)L * (4 + 2 * m.traceK) + (size_t)(L - 1) * m.traceW + i];
                printf("  trace: last layer kind %.0f, attention mass %.3f\n", m.trace[4 + (size_t)(L - 1) * 4], am);
            }
        }
        // LoRA
        auto toks = get<int>("train.tokens"); auto tg = get<int>("train.targets");
        m.loraInit(4, 8.f, 0);
        auto A = get<float>("train.A"), B = get<float>("train.B");
        if (A.size() != m.lora().A.size() || B.size() != m.lora().B.size()) { printf("LoRA size mismatch %zu/%zu vs %zu/%zu\n", A.size(), B.size(), m.lora().A.size(), m.lora().B.size()); return 1; }
        m.lora().A = A; m.lora().B = B;
        auto t0 = std::chrono::steady_clock::now();
        float l0 = m.trainStep(toks.data(), tg.data(), (int)toks.size(), 0.f, 0.f);
        printf("LoRA: loss %.5f vs %.5f (%.1f s per forward+backward, %zu tokens)\n", l0, get<float>("train.loss0")[0], secs(t0), toks.size());
        check("loss", std::fabs(l0 - get<float>("train.loss0")[0]), 2e-3);
        auto rel = [](const std::vector<float>& a, const std::vector<float>& b) { double d = 0, mx = 0; for (size_t i = 0; i < a.size(); i++) { d = std::max(d, (double)std::fabs(a[i] - b[i])); mx = std::max(mx, (double)std::fabs(b[i])); } return d / std::max(mx, 1e-12); };
        check("LoRA A gradients (relative)", rel(m.gradA(), get<float>("train.gA")), 2e-3);
        check("LoRA B gradients (relative)", rel(m.gradB(), get<float>("train.gB")), 2e-3);
        auto ls = get<float>("train.losses");
        for (int s = 0; s < 2; s++) { float l = m.trainStep(toks.data(), tg.data(), (int)toks.size(), 1e-3f, 0.f); char b[64]; snprintf(b, 64, "AdamW step %d loss %.4f vs %.4f", s + 1, l, ls[s]); check(b, std::fabs(l - ls[s]), 5e-3); }
        float la = m.trainStep(toks.data(), tg.data(), (int)toks.size(), 0.f, 0.f);
        check("loss after 2 steps", std::fabs(la - ls[2]), 1e-2);
    }
    {   // 8-bit compression
        std::string q8 = std::string(argv[2]) + "/q8.safetensors";
        auto t0 = std::chrono::steady_clock::now();
        err = lm::quantizeToInt8(files, q8);
        if (!err.empty()) { printf("quantize: %s\n", err.c_str()); return 1; }
        printf("compressed to 8-bit in %.1f s\n", secs(t0));
        lm::Model q; err = q.load({q8}, 512, cfg);
        if (!err.empty()) { printf("load q8: %s\n", err.c_str()); return 1; }
        inference(q, "8-bit model", false);
        remove(q8.c_str());
    }
    auto b = lm::benchmark();
    printf("benchmark here: %.1f GB/s, %.1f GFLOPS\n", b[0], b[1]);
    printf("\n%s (%d failures)\n", fails ? "LM TESTS FAILED" : "ALL LM TESTS PASSED", fails);
    return fails ? 1 : 0;
}
