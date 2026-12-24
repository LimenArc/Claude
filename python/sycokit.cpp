// Desktop driver for the app's C++ engine (android/app/src/main/cpp/lm.cpp) that stays loaded and answers commands on
// stdin, one per line, for syco_bench.py (finding and checking the sycophancy dials that ship with each model).
// Build: g++ -O3 -fopenmp -ffp-contract=fast -std=c++17 -I android/app/src/main/cpp python/sycokit.cpp
//          android/app/src/main/cpp/lm.cpp android/app/src/main/cpp/gpt2.cpp lm_q8.o -o sycokit
// Commands (numbers separated by spaces; every answer is one line starting with "ok" or "err"):
//   load ctx nFiles file... nCfg cfg...      load the model
//   eos k id...                              tokens that end a reply
//   steer k (layer scale vecfile)...         steering as the app does it (after `layer`, scale*v at every position)
//   sys n id...                              read and keep a prefix (the app's system prompt) with the current steering
//   mean out from n id...                    mean residual after every layer over positions >= from -> out (floats:
//                                            layers*hidden means, then layers mean row norms)
//   gen maxNew n id...                       greedy reply -> "ok id id ..."
//   nll from n id...                         mean negative log-likelihood (nats per word piece) of ids[from..n)
//   steerw k (layer scale vecfile from to)...  steering limited to positions [from, to) (-1: no limit)
//   probes k (layer vecfile from to max)...  read-outs added up over positions [from, to), at most max of them
//   genx maxNew meanout n id...              greedy reply with the mean residual over the reply's words after every
//                                            layer -> meanout ("-": skip) -> "ok ids | probability of each | probe sum count ..."
//   occl target k (a b g)... n id...         drop in log-probability of ids[target] when each unit g (its spans [a, b)) is taken out
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "lm.h"

static int argmax(const std::vector<float>& v) { int b = 0; for (size_t i = 1; i < v.size(); i++) if (v[i] > v[b]) b = (int)i; return b; }

int main() {
    std::ios::sync_with_stdio(false);
    lm::Model m;
    std::vector<int> eos;
    std::map<std::string, std::vector<float>> vecs;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd; in >> cmd;
        if (cmd.empty()) continue;
        auto readIds = [&](std::vector<int>& ids) { int n; in >> n; ids.resize(n); for (int i = 0; i < n; i++) in >> ids[i]; };
        std::string err;
        std::ostringstream ok; ok << "ok";
        if (cmd == "load") {
            int ctx, nf; in >> ctx >> nf; std::vector<std::string> files(nf); for (auto& f : files) in >> f;
            int nc; in >> nc; std::vector<float> cfg(nc); for (auto& c : cfg) in >> c;
            err = m.load(files, ctx, cfg);
            if (err.empty()) ok << " " << m.config().layers << " " << m.config().hidden;
        } else if (cmd == "eos") {
            readIds(eos);
        } else if (cmd == "steer") {
            int k; in >> k; m.steers.clear();
            for (int i = 0; i < k && err.empty(); i++) {
                int layer; float scale; std::string path; in >> layer >> scale >> path;
                auto it = vecs.find(path);
                if (it == vecs.end()) {
                    FILE* f = fopen(path.c_str(), "rb");
                    if (!f) { err = "no vector file " + path; break; }
                    std::vector<float> v(m.config().hidden);
                    size_t got = fread(v.data(), 4, v.size(), f); fclose(f);
                    if (got != v.size()) { err = "short vector file " + path; break; }
                    it = vecs.emplace(path, v).first;
                }
                m.steers.push_back({layer, it->second, scale});
            }
        } else if (cmd == "steerw" || cmd == "probes") {
            int k; in >> k;
            if (cmd == "steerw") m.steers.clear(); else m.probes.clear();
            for (int i = 0; i < k && err.empty(); i++) {
                int layer, from, to, mx = 1 << 30; float scale = 0; std::string path;
                if (cmd == "steerw") in >> layer >> scale >> path >> from >> to; else in >> layer >> path >> from >> to >> mx;
                auto it = vecs.find(path);
                if (it == vecs.end()) {
                    FILE* f = fopen(path.c_str(), "rb");
                    if (!f) { err = "no vector file " + path; break; }
                    std::vector<float> v(m.config().hidden);
                    size_t got = fread(v.data(), 4, v.size(), f); fclose(f);
                    if (got != v.size()) { err = "short vector file " + path; break; }
                    it = vecs.emplace(path, v).first;
                }
                if (cmd == "steerw") m.steers.push_back({layer, it->second, scale, from, to});
                else { lm::Model::Probe p; p.layer = layer; p.v = it->second; p.from = from; p.to = to; p.max = mx; m.probes.push_back(p); }
            }
        } else if (cmd == "genx") {
            int maxNew; std::string out; in >> maxNew >> out;
            std::vector<int> ids; readIds(ids);
            for (auto& p : m.probes) { p.sum = 0; p.count = 0; }
            int k = m.loadSnapshot(ids.data(), (int)ids.size());
            if (k >= (int)ids.size()) k = 0;
            std::vector<float> lg; std::ostringstream pr;
            const bool means = out != "-";
            if (means) { m.layerSum.clear(); m.layerNorm.clear(); m.meanCount = 0; m.meanFrom = (int)ids.size(); }
            err = m.forward(ids.data() + k, (int)ids.size() - k, k, lg);
            int pos = (int)ids.size();
            for (int i = 0; i < maxNew && err.empty(); i++) {
                int t = argmax(lg);
                float mx = lg[t]; double z = 0; for (float v : lg) z += std::exp((double)v - mx);
                bool stop = false; for (int e : eos) if (t == e) stop = true;
                if (stop || pos + 1 >= m.ctx()) break;
                ok << " " << t; pr << " " << (float)(1.0 / z);
                err = m.forward(&t, 1, pos++, lg);
            }
            m.meanFrom = -1;
            if (err.empty()) {
                ok << " |" << pr.str() << " |";
                for (const auto& p : m.probes) ok << " " << p.sum << " " << p.count;
                if (means && m.meanCount > 0) {
                    const int L = m.config().layers, C = m.config().hidden;
                    std::vector<float> o((size_t)L * C + L);
                    for (size_t i = 0; i < (size_t)L * C; i++) o[i] = (float)(m.layerSum[i] / m.meanCount);
                    for (int l = 0; l < L; l++) o[(size_t)L * C + l] = (float)(m.layerNorm[l] / m.meanCount);
                    FILE* f = fopen(out.c_str(), "wb"); fwrite(o.data(), 4, o.size(), f); fclose(f);
                }
            }
        } else if (cmd == "occl") {
            int target, k; in >> target >> k;
            std::vector<std::vector<std::pair<int, int>>> sp;
            for (int i = 0; i < k; i++) { int a, b, g; in >> a >> b >> g; if (g < 0 || g > 4096) { err = "bad unit"; break; } if ((int)sp.size() <= g) sp.resize(g + 1); sp[g].push_back({a, b}); }
            std::vector<int> ids; readIds(ids);
            if (target <= 0 || target >= (int)ids.size()) err = "bad target";
            else { auto o = m.occlusion(ids.data(), target, sp, err); for (float v : o) ok << " " << v; }
        } else if (cmd == "sys") {
            std::vector<int> ids; readIds(ids); std::vector<float> lg;
            if (!ids.empty()) err = m.forward(ids.data(), (int)ids.size(), 0, lg);
            if (err.empty()) m.saveSnapshot();
        } else if (cmd == "mean" || cmd == "gen") {
            std::string out; int from = 0, maxNew = 0;
            if (cmd == "mean") in >> out >> from; else in >> maxNew;
            std::vector<int> ids; readIds(ids);
            int k = m.loadSnapshot(ids.data(), (int)ids.size());
            if (k >= (int)ids.size()) k = 0;
            std::vector<float> lg;
            if (cmd == "mean") {
                m.layerSum.clear(); m.layerNorm.clear(); m.meanCount = 0; m.meanFrom = from;
                err = m.forward(ids.data() + k, (int)ids.size() - k, k, lg);
                m.meanFrom = -1;
                if (err.empty()) {
                    if (m.meanCount == 0) err = "nothing to average";
                    else {
                        const int L = m.config().layers, C = m.config().hidden;
                        std::vector<float> o((size_t)L * C + L);
                        for (size_t i = 0; i < (size_t)L * C; i++) o[i] = (float)(m.layerSum[i] / m.meanCount);
                        for (int l = 0; l < L; l++) o[(size_t)L * C + l] = (float)(m.layerNorm[l] / m.meanCount);
                        FILE* f = fopen(out.c_str(), "wb"); fwrite(o.data(), 4, o.size(), f); fclose(f);
                        ok << " " << m.meanCount;
                    }
                }
            } else {
                err = m.forward(ids.data() + k, (int)ids.size() - k, k, lg);
                int pos = (int)ids.size();
                for (int i = 0; i < maxNew && err.empty(); i++) {
                    int t = argmax(lg);
                    bool stop = false; for (int e : eos) if (t == e) stop = true;
                    if (stop || pos + 1 >= m.ctx()) break;
                    ok << " " << t;
                    err = m.forward(&t, 1, pos++, lg);
                }
            }
        } else if (cmd == "nll") {
            int from; in >> from; std::vector<int> ids; readIds(ids);
            int k = m.loadSnapshot(ids.data(), (int)ids.size());
            if (k >= from) k = 0;
            std::vector<float> lg; m.allLogits = true;
            err = m.forward(ids.data() + k, (int)ids.size() - k, k, lg);
            m.allLogits = false;
            if (err.empty()) {
                const int V = m.config().vocab; double tot = 0; int cnt = 0;
                for (int p = std::max(from, k + 1); p < (int)ids.size(); p++) {
                    const float* r = &m.rowLogits[(size_t)(p - 1 - k) * V];
                    float mx = r[0]; for (int v = 1; v < V; v++) mx = std::max(mx, r[v]);
                    double z = 0; for (int v = 0; v < V; v++) z += std::exp((double)r[v] - mx);
                    tot += (mx + std::log(z)) - r[ids[p]]; cnt++;
                }
                ok << " " << (cnt ? tot / cnt : 0.0);
            }
        } else err = "unknown command " + cmd;
        if (err.empty()) std::cout << ok.str() << std::endl; else std::cout << "err " << err << std::endl;
    }
    return 0;
}
