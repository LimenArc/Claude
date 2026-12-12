// Desktop test driver for the app's C++ engine (android/app/src/main/cpp/lm.cpp), used by qwen35_check.py.
// Build: g++ -O2 -fopenmp -std=c++17 -I android/app/src/main/cpp python/lmcheck.cpp android/app/src/main/cpp/lm.cpp
//          android/app/src/main/cpp/gpt2.cpp -o lmcheck
// Input: a JSON request {files, cfg, prompt, gen, rewind, out}. Tiny hand parser: numbers, strings and flat arrays only.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "lm.h"

static std::string field(const std::string& j, const std::string& k) {
    size_t p = j.find("\"" + k + "\"");
    if (p == std::string::npos) return "";
    p = j.find(':', p) + 1;
    while (j[p] == ' ') p++;
    if (j[p] == '[') return j.substr(p + 1, j.find(']', p) - p - 1);
    if (j[p] == '"') return j.substr(p + 1, j.find('"', p + 1) - p - 1);
    size_t e = j.find_first_of(",}", p);
    return j.substr(p, e - p);
}
static std::vector<std::string> strs(const std::string& a) {
    std::vector<std::string> r; size_t p = 0;
    while ((p = a.find('"', p)) != std::string::npos) { size_t e = a.find('"', p + 1); r.push_back(a.substr(p + 1, e - p - 1)); p = e + 1; }
    return r;
}
static std::vector<double> nums(const std::string& a) {
    std::vector<double> r; std::stringstream ss(a); std::string t;
    while (std::getline(ss, t, ',')) if (t.find_first_not_of(" \n") != std::string::npos) r.push_back(std::stod(t));
    return r;
}
static void save(const std::string& path, const std::vector<float>& v) {
    FILE* f = fopen(path.c_str(), "wb"); fwrite(v.data(), 4, v.size(), f); fclose(f);
}
static int argmax(const std::vector<float>& v) { int b = 0; for (size_t i = 1; i < v.size(); i++) if (v[i] > v[b]) b = (int)i; return b; }

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: lmcheck request.json\n"); return 2; }
    std::ifstream in(argv[1]); std::stringstream b; b << in.rdbuf(); std::string j = b.str();
    auto files = strs(field(j, "files"));
    std::vector<float> cfg; for (double d : nums(field(j, "cfg"))) cfg.push_back((float)d);
    std::vector<int> prompt; for (double d : nums(field(j, "prompt"))) prompt.push_back((int)d);
    int gen = std::stoi(field(j, "gen")), rewind = std::stoi(field(j, "rewind"));
    std::string out = field(j, "out");
    const int n = (int)prompt.size();
    // quantize-only: write the app's 8-bit copy and stop (used by the 4B speed check, which can't hold both copies)
    std::string qonly = field(j, "quantize_only");
    if (!qonly.empty()) {
        std::string bs = field(j, "bits");
        std::string e = lm::quantize(files, qonly, bs.empty() ? 8 : std::stoi(bs));
        if (!e.empty()) { fprintf(stderr, "quantize: %s\n", e.c_str()); return 1; }
        printf("quantized\n"); return 0;
    }
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };

    lm::Model m;
    std::string cs = field(j, "ctx");
    std::string err = m.load(files, cs.empty() ? 512 : std::stoi(cs), cfg);
    if (!err.empty()) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    const auto& c = m.config();
    printf("layers %d hidden %d heads %d/%d headDim %d rotDim %d hybrid %d gate %d linear k %dx%d v %dx%d conv %d\n", c.layers, c.hidden,
           c.heads, c.kvHeads, c.headDim, c.rotDim, (int)c.hybrid, (int)c.attnGate, c.lkH, c.lkD, c.lvH, c.lvD, c.convK);

    std::vector<float> lg, steps;
    auto t0 = clk::now();
    if (!(err = m.forward(prompt.data(), n, 0, lg)).empty()) { fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
    double tPre = secs(t0);
    save(out + "_prefill.bin", lg);
    // greedy continuation after the prefill
    std::vector<int> g; int pos = n; int t = argmax(lg);
    auto t1 = clk::now();
    for (int i = 0; i < gen; i++) {
        g.push_back(t);
        if (!(err = m.forward(&t, 1, pos++, lg)).empty()) { fprintf(stderr, "gen: %s\n", err.c_str()); return 1; }
        t = argmax(lg);
    }
    if (gen > 0) printf("speed: prefill %d tokens in %.2f s (%.1f tok/s), writing %.2f tok/s\n", n, tPre, n / tPre, gen / secs(t1));
    // "fast": answer and speed only (the tool-call checks don't need the rewind and step-by-step comparisons)
    if (field(j, "fast") == "1") {
        FILE* f = fopen((out + ".json").c_str(), "w");
        fprintf(f, "{\"vocab\": %d, \"gen\": [", c.vocab);
        for (size_t i = 0; i < g.size(); i++) fprintf(f, "%s%d", i ? ", " : "", g[i]);
        fprintf(f, "]}\n"); fclose(f);
        printf("ok\n"); return 0;
    }
    // rewind into the prompt: logits after prompt[0..rewind]
    std::vector<float> rw;
    if (!(err = m.forward(&prompt[rewind], 1, rewind, rw)).empty()) { fprintf(stderr, "rewind: %s\n", err.c_str()); return 1; }
    save(out + "_rewind.bin", rw);
    // the prompt again from scratch, one token at a time
    for (int i = 0; i < n; i++)
        if (!(err = m.forward(&prompt[i], 1, i, steps)).empty()) { fprintf(stderr, "step: %s\n", err.c_str()); return 1; }
    save(out + "_steps.bin", steps);

    // optional: the 8-bit compressed copy the app makes for big models; prefill logits only (compared loosely)
    std::string quant = field(j, "quant");
    if (!quant.empty()) {
        if (!(err = lm::quantizeToInt8(files, quant)).empty()) { fprintf(stderr, "quantize: %s\n", err.c_str()); return 1; }
        lm::Model q; std::vector<float> ql;
        if (!(err = q.load({quant}, 512, cfg)).empty()) { fprintf(stderr, "load 8-bit: %s\n", err.c_str()); return 1; }
        if (!(err = q.forward(prompt.data(), n, 0, ql)).empty()) { fprintf(stderr, "8-bit prefill: %s\n", err.c_str()); return 1; }
        save(out + "_quant.bin", ql);
    }
    FILE* f = fopen((out + ".json").c_str(), "w");
    fprintf(f, "{\"vocab\": %d, \"gen\": [", c.vocab);
    for (size_t i = 0; i < g.size(); i++) fprintf(f, "%s%d", i ? ", " : "", g[i]);
    fprintf(f, "]}\n"); fclose(f);
    printf("ok\n");
    return 0;
}
