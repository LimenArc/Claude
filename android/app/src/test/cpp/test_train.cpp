// Desktop test for the trainer: gradients and 3 AdamW steps must match PyTorch.
//   g++ -O2 -fopenmp -std=c++17 -I app/src/main/cpp app/src/main/cpp/gpt2.cpp app/src/test/cpp/test_train.cpp -o test_train
//   ./test_train <gpt2_aligned.bin> <train_refs.safetensors>
#include <chrono>
#include <cmath>
#include <cstdio>
#include "gpt2.h"
using namespace gpt2;

static std::vector<float> getF(const std::string& path, const std::map<std::string, StEntry>& h, uint64_t ds, const std::string& k) {
    const StEntry& e = h.at(k);
    std::vector<float> v((e.end - e.begin) / 4);
    FILE* f = fopen(path.c_str(), "rb"); fseeko(f, (off_t)(ds + e.begin), SEEK_SET);
    size_t got = fread(v.data(), 4, v.size(), f); fclose(f); (void)got;
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    Model m; std::string err = m.load(argv[1]);
    if (!err.empty()) { printf("load: %s\n", err.c_str()); return 1; }
    std::map<std::string, StEntry> h; uint64_t ds; readSafetensorsHeader(argv[2], h, ds, err);
    const StEntry& te = h.at("tokens");
    std::vector<int> toks((te.end - te.begin) / 4);
    { FILE* f = fopen(argv[2], "rb"); fseeko(f, (off_t)(ds + te.begin), SEEK_SET); size_t g = fread(toks.data(), 4, toks.size(), f); fclose(f); (void)g; }
    int fails = 0;
    auto check = [&](const char* what, double d, double tol) { bool ok = d <= tol; if (!ok) fails++; printf("  %-44s %.2e (tol %.0e) %s\n", what, d, tol, ok ? "ok" : "FAIL"); };

    Trainer tr(m);
    err = tr.init();
    if (!err.empty()) { printf("init: %s\n", err.c_str()); return 1; }
    const int B = 2, T = 16;
    auto s0 = std::chrono::steady_clock::now();
    float loss0 = tr.step(toks.data(), B, T, 0.f, 0.f);  // gradients only
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
    printf("loss %.5f (torch %.5f), forward+backward %.0f ms for %d tokens\n", loss0, getF(argv[2], h, ds, "loss0")[0], ms, B * T);
    check("loss", std::fabs(loss0 - getF(argv[2], h, ds, "loss0")[0]), 1e-3);
    struct G { const char* name; int idx; } gs[] = {
        {"grad.h.0.attn.c_attn.weight", 4}, {"grad.h.0.ln_1.weight", 2}, {"grad.h.5.mlp.c_fc.weight", 70},
        {"grad.h.11.mlp.c_proj.bias", 145}, {"grad.h.11.attn.c_proj.weight", 138}, {"grad.ln_f.weight", 146}};
    for (auto& g : gs) {
        auto ref = getF(argv[2], h, ds, g.name);
        const float* mine = tr.grad(g.idx);
        double d = 0, mx = 0;
        for (size_t i = 0; i < ref.size(); i++) { d = std::max(d, (double)std::fabs(mine[i] - ref[i])); mx = std::max(mx, (double)std::fabs(ref[i])); }
        check(g.name, d / std::max(mx, 1e-12), 1e-3);
    }
    auto losses = getF(argv[2], h, ds, "losses3");
    for (int s = 0; s < 3; s++) {
        float l = tr.step(toks.data(), B, T, 1e-4f, 0.f);
        char lab[64]; snprintf(lab, sizeof lab, "AdamW step %d loss (mine %.4f, torch %.4f)", s + 1, l, losses[s]);
        check(lab, std::fabs(l - losses[s]), 2e-3);
    }
    float after = tr.step(toks.data(), B, T, 0.f, 0.f);
    check("loss after 3 steps", std::fabs(after - getF(argv[2], h, ds, "loss_after")[0]), 5e-3);
    // inference must now use the trained weights, and restore() must bring the original back
    std::vector<float> logits;
    m.forward(toks.data(), T, 0, false, logits);
    tr.restore();
    std::vector<float> orig;
    m.forward(toks.data(), T, 0, false, orig);
    double change = 0; for (size_t i = 0; i < orig.size(); i++) change = std::max(change, (double)std::fabs(orig[i] - logits[i]));
    printf("  trained model's logits differ from the original by %.2f (must be > 0.1)\n", change);
    if (change <= 0.1) fails++;
    printf("\n%s (%d failures)\n", fails ? "TRAIN TESTS FAILED" : "ALL TRAIN TESTS PASSED", fails);
    return fails ? 1 : 0;
}
