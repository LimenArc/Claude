// Desktop test for the Qwen3 engine vs transformers: last-token logits, greedy tokens, split prefill.
//   g++ -O2 -fopenmp -std=c++17 -I app/src/main/cpp app/src/main/cpp/gpt2.cpp app/src/main/cpp/qwen.cpp app/src/test/cpp/test_qwen.cpp -o test_qwen
//   ./test_qwen <qwen_refs.safetensors> <shard1> <shard2>
#include <chrono>
#include <cmath>
#include <cstdio>
#include "gpt2.h"
#include "qwen.h"

template <class T> static std::vector<T> get(const char* path, std::map<std::string, gpt2::StEntry>& h, uint64_t ds, const std::string& k) {
    auto& e = h.at(k); std::vector<T> v((e.end - e.begin) / sizeof(T));
    FILE* f = fopen(path, "rb"); fseeko(f, (off_t)(ds + e.begin), SEEK_SET); size_t g = fread(v.data(), sizeof(T), v.size(), f); fclose(f); (void)g;
    return v;
}
static int argmax(const std::vector<float>& v) { int b = 0; for (size_t i = 1; i < v.size(); i++) if (v[i] > v[b]) b = (int)i; return b; }

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    qwen::QwenModel m;
    auto t0 = std::chrono::steady_clock::now();
    std::string err = m.load({argv[2], argv[3]}, 1024);
    if (!err.empty()) { printf("load: %s\n", err.c_str()); return 1; }
    auto& c = m.config();
    printf("loaded in %.1f s: layers %d hidden %d mlp %d heads %d/%d headDim %d vocab %d\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), c.layers, c.hidden, c.inter, c.heads, c.kvHeads, c.headDim, c.vocab);
    std::map<std::string, gpt2::StEntry> h; uint64_t ds; gpt2::readSafetensorsHeader(argv[1], h, ds, err);
    int fails = 0;
    for (int p = 0; p < 2; p++) {
        std::string pre = "q" + std::to_string(p) + ".";
        auto toks = get<int>(argv[1], h, ds, pre + "tokens");
        auto ref = get<float>(argv[1], h, ds, pre + "logits_last");
        auto greedy = get<int>(argv[1], h, ds, pre + "greedy");
        std::vector<float> lg;
        auto s = std::chrono::steady_clock::now();
        m.forward(toks.data(), (int)toks.size(), 0, lg);
        double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
        double d = 0; for (size_t i = 0; i < ref.size(); i++) d = std::max(d, (double)std::fabs(lg[i] - ref[i]));
        bool ok = d < 0.05 && argmax(lg) == argmax(ref);
        if (!ok) fails++;
        printf("prompt %d (%zu tokens, %.0f ms): max logit diff %.3e, top-1 %d vs %d %s\n", p, toks.size(), pms, d, argmax(lg), argmax(ref), ok ? "ok" : "FAIL");
        // greedy continuation using the KV cache
        int pos = (int)toks.size(), match = 0;
        s = std::chrono::steady_clock::now();
        for (size_t g = 0; g < greedy.size(); g++) {
            int next = argmax(lg);
            if (next == greedy[g]) match++;
            int tk = greedy[g];  // follow the reference path so later steps stay comparable
            m.forward(&tk, 1, pos++, lg);
        }
        double tms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count() / greedy.size();
        bool gok = match >= (int)greedy.size() - 1;
        if (!gok) fails++;
        printf("  greedy tokens matching transformers: %d / %zu (%.0f ms per token here) %s\n", match, greedy.size(), tms, gok ? "ok" : "FAIL");
    }
    // split prefill: first part, then the rest from the KV cache, must equal one full pass
    auto toks = get<int>(argv[1], h, ds, "q0.tokens");
    auto ref = get<float>(argv[1], h, ds, "q0.logits_last");
    std::vector<float> lg;
    int half = (int)toks.size() / 2;
    m.forward(toks.data(), half, 0, lg);
    m.forward(toks.data() + half, (int)toks.size() - half, half, lg);
    double d = 0; for (size_t i = 0; i < ref.size(); i++) d = std::max(d, (double)std::fabs(lg[i] - ref[i]));
    printf("split prefill: max logit diff %.3e %s\n", d, d < 0.05 ? "ok" : "FAIL");
    if (d >= 0.05) fails++;
    printf("\n%s (%d failures)\n", fails ? "QWEN TESTS FAILED" : "ALL QWEN TESTS PASSED", fails);
    return fails ? 1 : 0;
}
