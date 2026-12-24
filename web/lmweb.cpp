// The app's engine (android/app/src/main/cpp/lm.cpp) for the browser: a small C API the web version calls from a worker.
// Built with Emscripten (web/build.sh). One model at a time.
#include <emscripten/emscripten.h>
#include <cstring>
#include <string>
#include <vector>
#include "lm.h"

static lm::Model* M = nullptr;
static std::string err;
static std::vector<float> logits, out;

extern "C" {
EMSCRIPTEN_KEEPALIVE const char* lw_error() { return err.c_str(); }

// weights: safetensors bytes already in the heap. cfg: the app's config numbers.
EMSCRIPTEN_KEEPALIVE int lw_load(uintptr_t weights, double bytes, const float* cfg, int ncfg, int ctx) {
    delete M; M = new lm::Model();
    std::vector<float> c(cfg, cfg + ncfg);
    err = M->load({"mem:" + std::to_string((unsigned long long)weights) + ":" + std::to_string((unsigned long long)bytes)}, ctx, c);
    return err.empty() ? 1 : 0;
}
EMSCRIPTEN_KEEPALIVE int lw_info(int k) {
    if (!M) return 0;
    const auto& c = M->config();
    switch (k) { case 0: return c.layers; case 1: return c.hidden; case 2: return c.vocab; case 3: return c.heads; case 4: return M->ctx(); case 5: return c.inter; default: return 0; }
}
// Runs tokens at start.., returns the next-word scores (vocab floats) or null on error.
EMSCRIPTEN_KEEPALIVE float* lw_forward(const int* tokens, int n, int start) {
    err = M->forward(tokens, n, start, logits);
    return err.empty() ? logits.data() : nullptr;
}
EMSCRIPTEN_KEEPALIVE void lw_snap_save() { M->saveSnapshot(); }
EMSCRIPTEN_KEEPALIVE int lw_snap_load(const int* tokens, int n) { return M->loadSnapshot(tokens, n); }
// Steering pushes: layers[i], vec i at vecs + i*hidden, scale, [from, to).
EMSCRIPTEN_KEEPALIVE void lw_steers(int n, const int* layers, const float* vecs, const float* scales, const int* froms, const int* tos) {
    M->steers.clear(); const int C = M->config().hidden;
    for (int i = 0; i < n; i++) M->steers.push_back({layers[i], std::vector<float>(vecs + (size_t)i * C, vecs + (size_t)(i + 1) * C), scales[i], froms[i], tos[i]});
}
EMSCRIPTEN_KEEPALIVE void lw_probes(int n, const int* layers, const float* vecs, const int* froms, const int* tos, const int* maxs) {
    M->probes.clear(); const int C = M->config().hidden;
    for (int i = 0; i < n; i++) {
        lm::Model::Probe p; p.layer = layers[i]; p.v.assign(vecs + (size_t)i * C, vecs + (size_t)(i + 1) * C);
        p.from = froms[i]; p.to = tos[i]; p.max = maxs[i]; M->probes.push_back(p);
    }
}
// [sum, count] per probe.
EMSCRIPTEN_KEEPALIVE float* lw_probe_read() {
    out.clear(); for (auto& p : M->probes) { out.push_back((float)p.sum); out.push_back((float)p.count); }
    return out.data();
}
EMSCRIPTEN_KEEPALIVE void lw_capture(int layer) { M->captureLayer = layer; }
// Residual after the captured layer for the last position of the last forward().
EMSCRIPTEN_KEEPALIVE float* lw_last_resid() {
    const int C = M->config().hidden;
    if ((int)M->lastResid.size() < C) return nullptr;
    out.assign(M->lastResid.end() - C, M->lastResid.end());
    return out.data();
}
// Leave-one-out: span i is [starts[i], ends[i]) in unit groups[i]; one drop per unit.
EMSCRIPTEN_KEEPALIVE float* lw_occlusion(const int* tokens, int n, int target, int k, const int* starts, const int* ends, const int* groups) {
    int nu = 0; for (int i = 0; i < k; i++) nu = std::max(nu, groups[i] + 1);
    std::vector<std::vector<std::pair<int, int>>> units((size_t)nu);
    for (int i = 0; i < k; i++) units[(size_t)groups[i]].push_back({starts[i], ends[i]});
    if (target <= 0 || target >= n) { err = "bad target"; return nullptr; }
    out = M->occlusion(tokens, target, units, err);
    return err.empty() ? out.data() : nullptr;
}
// The neural web for the newest word: on/off, then the trace floats.
EMSCRIPTEN_KEEPALIVE void lw_trace_on(int on) { M->traceOn = on != 0; }
EMSCRIPTEN_KEEPALIVE void lw_trace_size(int k, int w) { M->traceK = k; M->traceW = w; }
EMSCRIPTEN_KEEPALIVE int lw_trace_len() { return (int)M->trace.size(); }
EMSCRIPTEN_KEEPALIVE float* lw_trace() { return M->trace.data(); }
EMSCRIPTEN_KEEPALIVE int lw_heads_len() { return (int)M->traceHeads.size(); }
EMSCRIPTEN_KEEPALIVE float* lw_heads() { return M->traceHeads.data(); }
// Each layer's push on the logit of tok (then the embedding, then the total).
EMSCRIPTEN_KEEPALIVE int lw_attribute(int tok) { out = M->attribute(tok); return (int)out.size(); }
EMSCRIPTEN_KEEPALIVE float* lw_out() { return out.data(); }
}
