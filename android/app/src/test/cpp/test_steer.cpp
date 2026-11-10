// Steering + residual capture in lm.cpp vs HF forward hooks (Qwen3-1.7B). ./test_steer refs shard1 shard2
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "gpt2.h"
#include "lm.h"
int main(int argc, char** argv) {
    std::map<std::string, gpt2::StEntry> H; uint64_t DS; std::string err;
    gpt2::readSafetensorsHeader(argv[1], H, DS, err);
    auto get = [&](const std::string& k, auto t) { using T = decltype(t); auto& e = H.at(k); std::vector<T> v((e.end - e.begin) / sizeof(T));
        FILE* f = fopen(argv[1], "rb"); fseeko(f, (off_t)(DS + e.begin), SEEK_SET); size_t g = fread(v.data(), sizeof(T), v.size(), f); fclose(f); (void)g; return v; };
    lm::Model m; err = m.load({argv[2], argv[3]}, 256, get("cfg", 0.f));
    if (!err.empty()) { printf("%s\n", err.c_str()); return 1; }
    auto toks = get("tokens", 0); auto ref = get("resid", 0.f); auto greedy = get("greedy", 0);
    m.steers.push_back({9, get("v", 0.f), 2.0f});
    m.captureLayer = 14;
    std::vector<float> lg;
    m.forward(toks.data(), (int)toks.size(), 0, lg);
    double d = 0, mx = 0; for (size_t i = 0; i < ref.size(); i++) { d = std::max(d, (double)std::fabs(m.lastResid[i] - ref[i])); mx = std::max(mx, (double)std::fabs(ref[i])); }
    printf("captured residual (layer 14, steered at 9): max diff %.3e (relative %.2e)\n", d, d / mx);
    int pos = (int)toks.size(), match = 0;
    for (size_t g = 0; g < greedy.size(); g++) { if ((int)(std::max_element(lg.begin(), lg.end()) - lg.begin()) == greedy[g]) match++; int t = greedy[g]; m.forward(&t, 1, pos++, lg); }
    printf("steered greedy tokens matching HF: %d / %zu\n", match, greedy.size());
    bool ok = d / mx < 1e-3 && match == (int)greedy.size();
    printf("%s\n", ok ? "STEERING TEST PASSED" : "STEERING TEST FAILED");
    return ok ? 0 : 1;
}
