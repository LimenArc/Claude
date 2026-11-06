// Desktop test for the C++ engine (milestone 3). Build & run:
//   g++ -O2 -fopenmp -std=c++17 -I app/src/main/cpp app/src/main/cpp/gpt2.cpp app/src/test/cpp/test_engine.cpp -o test_engine
//   ./test_engine <model.safetensors> <references.safetensors> <scratch dir>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>

#include "gpt2.h"

using namespace gpt2;

struct Refs {
    std::string path;
    std::map<std::string, StEntry> h;
    uint64_t dataStart = 0;
    bool has(const std::string& k) const { return h.count(k) > 0; }
    template <class T> std::vector<T> get(const std::string& k) const {
        const StEntry& e = h.at(k);
        std::vector<T> v((e.end - e.begin) / sizeof(T));
        FILE* f = fopen(path.c_str(), "rb");
        fseeko(f, (off_t)(dataStart + e.begin), SEEK_SET);
        size_t got = fread(v.data(), sizeof(T), v.size(), f);
        fclose(f);
        if (got != v.size()) { fprintf(stderr, "short read %s\n", k.c_str()); exit(1); }
        return v;
    }
};

static int failures = 0;
static void check(const char* what, double diff, double tol) {
    bool ok = diff <= tol;
    if (!ok) failures++;
    printf("  %-48s max diff %.2e (tol %.0e) %s\n", what, diff, tol, ok ? "ok" : "FAIL");
}
static double maxDiff(const float* a, const float* b, size_t n, double* refMax = nullptr) {
    double d = 0, m = 0;
    for (size_t i = 0; i < n; i++) { d = std::max(d, (double)std::fabs(a[i] - b[i])); m = std::max(m, (double)std::fabs(b[i])); }
    if (refMax) *refMax = m;
    return std::isnan(d) ? 1e9 : d;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: test_engine model.safetensors references.safetensors scratchdir\n"); return 2; }
    std::string aligned = std::string(argv[3]) + "/gpt2_aligned.bin";
    auto t0 = std::chrono::steady_clock::now();
    std::string err = convertSafetensors(argv[1], aligned);
    if (!err.empty()) { printf("convert failed: %s\n", err.c_str()); return 1; }
    Model m;
    err = m.load(aligned);
    if (!err.empty()) { printf("load failed: %s\n", err.c_str()); return 1; }
    printf("converted + loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    Refs R{argv[2]};
    if (!readSafetensorsHeader(R.path, R.h, R.dataStart, err)) { printf("%s\n", err.c_str()); return 1; }

    std::vector<float> logits;
    for (int p = 0; p < 5; p++) {
        std::string pre = "p" + std::to_string(p) + ".";
        auto toks = R.get<int32_t>(pre + "tokens");
        int n = (int)toks.size();
        m.cacheAll = true;
        auto s = std::chrono::steady_clock::now();
        err = m.forward(toks.data(), n, 0, true, logits);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
        if (!err.empty()) { printf("forward failed: %s\n", err.c_str()); return 1; }
        printf("prompt %d (%d tokens, %.0f ms):\n", p, n, ms);
        auto ref = R.get<float>(pre + "logits");
        check("logits (all positions)", maxDiff(logits.data(), ref.data(), ref.size()), 1e-2);

        // Every cached hook that has a reference: tolerance relative to the activation's scale.
        double worstRel = 0; std::string worstName;
        int compared = 0;
        for (auto& [name, tensor] : m.cache) {
            if (!R.has(pre + name)) continue;
            auto r = R.get<float>(pre + name);
            if (r.size() != tensor.data.size()) { printf("  shape mismatch at %s\n", name.c_str()); failures++; continue; }
            double refMax = 0;
            double d = maxDiff(tensor.data.data(), r.data(), r.size(), &refMax) / std::max(1.0, refMax);
            compared++;
            if (d > worstRel) { worstRel = d; worstName = name; }
        }
        char label[128];
        snprintf(label, sizeof label, "%d hooks, worst relative (%s)", compared, worstName.c_str());
        check(label, worstRel, 1e-4);
        if (compared != 171) { printf("  too few hooks compared\n"); failures++; }
        // Logit lens on the last layer must reproduce the model's own top prediction.
        {
            auto& rp = m.cache["blocks.11.hook_resid_post"].data;
            std::vector<int> ids; std::vector<float> vals;
            m.topTokens(rp.data(), n, true, 1, ids, vals);
            int bad = 0;
            for (int i = 0; i < n; i++) {
                const float* row = &ref[(size_t)i * D_VOCAB];
                if (std::max_element(row, row + D_VOCAB) - row != ids[i]) bad++;
            }
            check("logit lens (layer 11) == model argmax", bad, 0);
        }
        m.cacheAll = false;
    }

    // KV cache: feeding prompt 1 one token at a time must give the same logits as the full pass.
    {
        auto toks = R.get<int32_t>("p1.tokens");
        auto ref = R.get<float>("p1.logits");
        int n = (int)toks.size();
        double worst = 0;
        m.forward(toks.data(), 4, 0, true, logits);
        worst = maxDiff(logits.data(), ref.data(), 4 * D_VOCAB);
        auto s = std::chrono::steady_clock::now();
        for (int i = 4; i < n; i++) {
            m.forward(&toks[i], 1, i, false, logits);
            worst = std::max(worst, maxDiff(logits.data(), &ref[(size_t)i * D_VOCAB], D_VOCAB));
        }
        double msPerTok = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count() / (n - 4);
        printf("KV cache (%.0f ms per generated token here):\n", msPerTok);
        check("incremental logits vs full pass", worst, 1e-2);
    }

    // Interventions vs the numpy reference.
    printf("interventions:\n");
    auto clean = R.get<int32_t>("p1.tokens");
    auto corrupt = R.get<int32_t>("corrupt.tokens");
    int n = (int)clean.size();
    auto runIv = [&](const std::vector<int32_t>& toks, const char* refName) {
        m.forward(toks.data(), (int)toks.size(), 0, false, logits);
        auto ref = R.get<float>(std::string("iv.") + refName + ".logits_last");
        check(refName, maxDiff(logits.data(), ref.data(), D_VOCAB), 1e-2);
        m.interventions.clear();
    };
    m.interventions = {Intervention{"blocks.9.attn.hook_z", 0, -1, 9 * D_HEAD, D_HEAD, {}, 1.f}};
    runIv(clean, "abl_head_9_9");
    m.interventions = {Intervention{"blocks.0.mlp.hook_post", 0, -1, 100, 1, {}, 1.f}};
    runIv(clean, "abl_neuron_0_100");
    m.interventions = {Intervention{"blocks.6.hook_resid_pre", 1, -1, 0, 0, R.get<float>("steer_vector"), 4.f}};
    runIv(clean, "steer_6");
    // patching: cache the clean run, then overwrite one position in the corrupted run
    m.cacheNames = {"blocks.8.hook_resid_pre"};
    m.forward(clean.data(), n, 0, false, logits);
    auto cleanAct = m.cache["blocks.8.hook_resid_pre"].data;
    m.cacheNames.clear();
    m.interventions = {Intervention{"blocks.8.hook_resid_pre", 0, n - 1, 0, 0, cleanAct, 1.f}};
    runIv(corrupt, "patch_8_last");

    printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
