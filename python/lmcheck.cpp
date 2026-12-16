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
#include <cmath>
#include <omp.h>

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

    std::string th = field(j, "threads");
    if (!th.empty()) omp_set_num_threads(std::stoi(th));
    // "trace": 1 runs with the neural web's readout on every word, as the app's chat does
    const bool tr = field(j, "trace") == "1";
    if (tr) { m.traceOn = true; m.captureMlp = true; }

    // "snapcheck": k reads prompt[0..k) and keeps it (the app's system-prompt cache), then checks that a new
    // conversation restored from it gives the same next-word scores as reading everything again.
    std::string sk = field(j, "snapcheck");
    if (!sk.empty()) {
        const int k = std::stoi(sk);
        std::vector<float> a, b, junk;
        auto s0 = clk::now();
        if (!(err = m.forward(prompt.data(), k, 0, junk)).empty()) { fprintf(stderr, "snap: %s\n", err.c_str()); return 1; }
        m.saveSnapshot();
        if (!(err = m.forward(prompt.data() + k, n - k, k, a)).empty()) { fprintf(stderr, "snap: %s\n", err.c_str()); return 1; }
        double full = secs(s0);
        // something else in between (another conversation), then a new one that starts the same way
        int other[3] = {prompt[0], prompt[1], prompt[2]};
        m.forward(other, 3, 0, junk);
        auto s1 = clk::now();
        int got = m.loadSnapshot(prompt.data(), n);
        if (got != k) { fprintf(stderr, "snap: restored %d, expected %d\n", got, k); return 1; }
        if (!(err = m.forward(prompt.data() + k, n - k, k, b)).empty()) { fprintf(stderr, "snap: %s\n", err.c_str()); return 1; }
        double warm = secs(s1);
        float md = 0.f; for (size_t i = 0; i < a.size(); i++) md = std::max(md, std::fabs(a[i] - b[i]));
        int am = 0, bm = 0; for (size_t i = 1; i < a.size(); i++) { if (a[i] > a[am]) am = (int)i; if (b[i] > b[bm]) bm = (int)i; }
        printf("snapcheck: kept %d of %d tokens; first read %.2f s, new conversation %.2f s; max score diff %.6f; same next word %d\n", k, n, full, warm, md, am == bm);
        // a changed setting must not reuse it
        m.koLayer.assign(m.config().layers, 0); m.koLayer[0] = 2;
        int again = m.loadSnapshot(prompt.data(), n);
        m.koLayer.clear();
        printf("snapcheck: with a knock-out on, restored %d (want 0)\n", again);
        return (md < 1e-3f && am == bm && again == 0) ? 0 : 1;
    }

    std::vector<float> lg, steps;
    auto t0 = clk::now();
    if (!(err = m.forward(prompt.data(), n, 0, lg)).empty()) { fprintf(stderr, "prefill: %s\n", err.c_str()); return 1; }
    double tPre = secs(t0);
    save(out + "_prefill.bin", lg);
    // greedy continuation after the prefill
    std::vector<int> g; int pos = n; int t = argmax(lg);
    if (getenv("LM_PROFILE")) printf("prefill %s\n", lm::profileReport().c_str());
    auto t1 = clk::now();
    for (int i = 0; i < gen; i++) {
        g.push_back(t);
        if (!(err = m.forward(&t, 1, pos++, lg)).empty()) { fprintf(stderr, "gen: %s\n", err.c_str()); return 1; }
        t = argmax(lg);
        if (tr) { volatile float d = m.attribute(t)[0]; (void)d; }
    }
    if (getenv("LM_PROFILE") && gen > 0) printf("writing %s\n", lm::profileReport().c_str());
    if (gen > 0) printf("speed: prefill %d tokens in %.2f s (%.1f tok/s), writing %.2f tok/s%s, %d threads, weights in memory %.0f%%\n", n, tPre, n / tPre, gen / secs(t1),
                        tr ? " with the web readout" : "", omp_get_max_threads(), 100.f * m.resident());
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
