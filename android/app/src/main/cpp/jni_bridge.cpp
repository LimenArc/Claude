// Thin bridge between Kotlin (dev.gpt2interp.Native) and the C++ engine.
#include <jni.h>
#include <cmath>
#include <memory>
#include "gpt2.h"
#include "lm.h"
#include <omp.h>
#include <thread>
#include <cstdlib>
#include <algorithm>

// Keep cores free for the screen. By default OpenMP takes every core and keeps its threads
// spinning between layers, which starved the UI thread into "isn't responding" on a 4-core test device.
extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM*, void*) {
    setenv("KMP_BLOCKTIME", "1", 0);
    int n = (int) std::thread::hardware_concurrency();
    omp_set_num_threads(std::max(1, n > 4 ? n - 2 : n - 1));
    return JNI_VERSION_1_6;
}

namespace {
struct Handle { gpt2::Model model; std::string err; std::unique_ptr<gpt2::Trainer> trainer; };
struct LHandle { lm::Model model; std::string err; };
LHandle* LH(jlong h) { return reinterpret_cast<LHandle*>(h); }
Handle* H(jlong h) { return reinterpret_cast<Handle*>(h); }
std::string S(JNIEnv* env, jstring s) {
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string r(c);
    env->ReleaseStringUTFChars(s, c);
    return r;
}
jfloatArray toJava(JNIEnv* env, const std::vector<float>& v) {
    jfloatArray a = env->NewFloatArray((jsize)v.size());
    if (a) env->SetFloatArrayRegion(a, 0, (jsize)v.size(), v.data());
    return a;
}
}  // namespace

extern "C" {
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_convert(JNIEnv* env, jobject, jstring src, jstring dst) {
    return env->NewStringUTF(gpt2::convertSafetensors(S(env, src), S(env, dst)).c_str());
}
JNIEXPORT jlong JNICALL Java_dev_gpt2interp_Native_create(JNIEnv*, jobject) {
    return reinterpret_cast<jlong>(new Handle());
}
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_load(JNIEnv* env, jobject, jlong h, jstring path) {
    return env->NewStringUTF(H(h)->model.load(S(env, path)).c_str());
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_forward(JNIEnv* env, jobject, jlong h, jintArray tokens,
                                                                 jint start, jboolean allLogits) {
    jsize n = env->GetArrayLength(tokens);
    std::vector<int> t((size_t)n);
    if (n > 0) env->GetIntArrayRegion(tokens, 0, n, t.data());
    std::vector<float> logits;
    H(h)->err = H(h)->model.forward(t.data(), n, start, allLogits, logits);
    if (!H(h)->err.empty()) return nullptr;
    return toJava(env, logits);
}
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_lastError(JNIEnv* env, jobject, jlong h) {
    return env->NewStringUTF(H(h)->err.c_str());
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_setCache(JNIEnv* env, jobject, jlong h, jobjectArray names, jboolean all) {
    auto& m = H(h)->model;
    m.cacheAll = all;
    m.cacheNames.clear();
    jsize n = env->GetArrayLength(names);
    for (jsize i = 0; i < n; i++) {
        auto s = (jstring)env->GetObjectArrayElement(names, i);
        m.cacheNames.insert(S(env, s));
        env->DeleteLocalRef(s);
    }
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_getCache(JNIEnv* env, jobject, jlong h, jstring name) {
    auto& c = H(h)->model.cache;
    auto it = c.find(S(env, name));
    return it == c.end() ? nullptr : toJava(env, it->second.data);
}
JNIEXPORT jintArray JNICALL Java_dev_gpt2interp_Native_getCacheShape(JNIEnv* env, jobject, jlong h, jstring name) {
    auto& c = H(h)->model.cache;
    auto it = c.find(S(env, name));
    if (it == c.end()) return nullptr;
    auto& s = it->second.shape;
    jintArray a = env->NewIntArray((jsize)s.size());
    env->SetIntArrayRegion(a, 0, (jsize)s.size(), s.data());
    return a;
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_clearInterventions(JNIEnv*, jobject, jlong h) {
    H(h)->model.interventions.clear();
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_addIntervention(JNIEnv* env, jobject, jlong h, jstring hook, jint op,
                                                                  jint row, jint start, jint len, jfloatArray values,
                                                                  jfloat scale) {
    gpt2::Intervention iv;
    iv.hook = S(env, hook);
    iv.op = op; iv.row = row; iv.start = start; iv.len = len; iv.scale = scale;
    jsize n = env->GetArrayLength(values);
    iv.values.resize((size_t)n);
    if (n > 0) env->GetFloatArrayRegion(values, 0, n, iv.values.data());
    H(h)->model.interventions.push_back(std::move(iv));
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_setThreads(JNIEnv*, jobject, jlong h, jint n) {
    H(h)->model.numThreads = n;
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_topTokens(JNIEnv* env, jobject, jlong h, jfloatArray rows,
                                                                   jint n, jboolean lnf, jint k) {
    jsize len = env->GetArrayLength(rows);
    if (n <= 0 || k <= 0 || len < n * gpt2::D_MODEL) return nullptr;
    std::vector<float> r((size_t)len);
    env->GetFloatArrayRegion(rows, 0, len, r.data());
    std::vector<int> ids;
    std::vector<float> vals;
    H(h)->model.topTokens(r.data(), n, lnf, k, ids, vals);
    std::vector<float> out(ids.size() * 2);  // [id, value] pairs (ids < 2^24 are exact as floats)
    for (size_t i = 0; i < ids.size(); i++) { out[2 * i] = (float)ids[i]; out[2 * i + 1] = vals[i]; }
    return toJava(env, out);
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_neuronOut(JNIEnv* env, jobject, jlong h, jint layer, jint neuron) {
    return toJava(env, H(h)->model.neuronOut(layer, neuron));
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_connect(JNIEnv* env, jobject, jlong h, jint la, jintArray a,
                                                                 jint lb, jintArray b) {
    auto get = [&](jintArray arr) {
        jsize n = env->GetArrayLength(arr);
        std::vector<int> v((size_t)n);
        if (n > 0) env->GetIntArrayRegion(arr, 0, n, v.data());
        return v;
    };
    return toJava(env, H(h)->model.connect(la, get(a), lb, get(b)));
}
// ---- training ----
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_trainInit(JNIEnv* env, jobject, jlong h) {
    if (!H(h)->trainer) H(h)->trainer = std::make_unique<gpt2::Trainer>(H(h)->model);
    return env->NewStringUTF(H(h)->trainer->init().c_str());
}
JNIEXPORT jfloat JNICALL Java_dev_gpt2interp_Native_trainStep(JNIEnv* env, jobject, jlong h, jintArray tokens, jint B, jint T,
                                                               jfloat lr, jfloat clip) {
    if (!H(h)->trainer || !H(h)->trainer->active()) return NAN;
    jsize n = env->GetArrayLength(tokens);
    if (n < B * (T + 1)) return NAN;
    std::vector<int> t((size_t)n);
    env->GetIntArrayRegion(tokens, 0, n, t.data());
    return H(h)->trainer->step(t.data(), B, T, lr, clip);
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_trainRestore(JNIEnv*, jobject, jlong h) {
    if (H(h)->trainer) H(h)->trainer->restore();
}
// ---- general LM engine (Llama / Qwen family) ----
JNIEXPORT jlong JNICALL Java_dev_gpt2interp_Native_lmCreate(JNIEnv*, jobject) { return reinterpret_cast<jlong>(new LHandle()); }
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmDestroy(JNIEnv*, jobject, jlong h) { delete LH(h); }
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_lmLoad(JNIEnv* env, jobject, jlong h, jobjectArray paths, jint ctx, jfloatArray cfg) {
    std::vector<std::string> p;
    jsize n = env->GetArrayLength(paths);
    for (jsize i = 0; i < n; i++) { auto s = (jstring)env->GetObjectArrayElement(paths, i); p.push_back(S(env, s)); env->DeleteLocalRef(s); }
    jsize nc = env->GetArrayLength(cfg);
    std::vector<float> c((size_t)nc);
    if (nc > 0) env->GetFloatArrayRegion(cfg, 0, nc, c.data());
    return env->NewStringUTF(LH(h)->model.load(p, ctx, c).c_str());
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmForward(JNIEnv* env, jobject, jlong h, jintArray tokens, jint start) {
    jsize n = env->GetArrayLength(tokens);
    std::vector<int> t((size_t)n);
    if (n > 0) env->GetIntArrayRegion(tokens, 0, n, t.data());
    std::vector<float> logits;
    LH(h)->err = LH(h)->model.forward(t.data(), n, start, logits);
    if (!LH(h)->err.empty()) return nullptr;
    return toJava(env, logits);
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmSnapSave(JNIEnv*, jobject, jlong h) { LH(h)->model.saveSnapshot(); }
JNIEXPORT jint JNICALL Java_dev_gpt2interp_Native_lmSnapLoad(JNIEnv* env, jobject, jlong h, jintArray tokens) {
    jsize n = env->GetArrayLength(tokens);
    std::vector<int> t((size_t)n);
    if (n > 0) env->GetIntArrayRegion(tokens, 0, n, t.data());
    return LH(h)->model.loadSnapshot(t.data(), n);
}
JNIEXPORT jint JNICALL Java_dev_gpt2interp_Native_lmSnapLength(JNIEnv*, jobject, jlong h) { return LH(h)->model.snapshotLength(); }
JNIEXPORT jfloat JNICALL Java_dev_gpt2interp_Native_lmResident(JNIEnv*, jobject, jlong h) { return LH(h)->model.resident(); }
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmPrefetch(JNIEnv*, jobject, jlong h) { LH(h)->model.prefetch(); }
JNIEXPORT jint JNICALL Java_dev_gpt2interp_Native_lmThreads(JNIEnv*, jobject) { return omp_get_max_threads(); }
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_lmLastError(JNIEnv* env, jobject, jlong h) { return env->NewStringUTF(LH(h)->err.c_str()); }
JNIEXPORT jint JNICALL Java_dev_gpt2interp_Native_lmCtx(JNIEnv*, jobject, jlong h) { return LH(h)->model.ctx(); }
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmCapture(JNIEnv*, jobject, jlong h, jboolean on) { LH(h)->model.captureMlp = on; }
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmLastMlp(JNIEnv* env, jobject, jlong h) { return toJava(env, LH(h)->model.lastMlp); }
JNIEXPORT jintArray JNICALL Java_dev_gpt2interp_Native_lmShape(JNIEnv* env, jobject, jlong h) {
    const auto& c = LH(h)->model.config();
    int v[7] = {c.layers, c.inter, c.vocab, c.hidden, c.heads, c.kvHeads, c.headDim};
    jintArray a = env->NewIntArray(7);
    env->SetIntArrayRegion(a, 0, 7, v);
    return a;
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmLoraInit(JNIEnv*, jobject, jlong h, jint r, jfloat alpha, jint seed) { LH(h)->model.loraInit(r, alpha, (uint32_t)seed); }
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmLoraEnable(JNIEnv*, jobject, jlong h, jboolean on) {
    auto& l = LH(h)->model.lora();
    l.enabled = on && l.r > 0;
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmLoraClear(JNIEnv*, jobject, jlong h) { LH(h)->model.loraClear(); }
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmLoraGet(JNIEnv* env, jobject, jlong h) {
    auto& l = LH(h)->model.lora();
    std::vector<float> all(l.A);
    all.insert(all.end(), l.B.begin(), l.B.end());
    return toJava(env, all);
}
JNIEXPORT jboolean JNICALL Java_dev_gpt2interp_Native_lmLoraSet(JNIEnv* env, jobject, jlong h, jfloatArray params) {
    auto& l = LH(h)->model.lora();
    jsize n = env->GetArrayLength(params);
    if ((size_t)n != l.A.size() + l.B.size()) return JNI_FALSE;
    env->GetFloatArrayRegion(params, 0, (jsize)l.A.size(), l.A.data());
    env->GetFloatArrayRegion(params, (jsize)l.A.size(), (jsize)l.B.size(), l.B.data());
    return JNI_TRUE;
}
JNIEXPORT jfloat JNICALL Java_dev_gpt2interp_Native_lmTrainStep(JNIEnv* env, jobject, jlong h, jintArray tokens, jintArray targets, jfloat lr, jfloat clip) {
    jsize n = env->GetArrayLength(tokens);
    if (env->GetArrayLength(targets) != n || n < 2) return NAN;
    std::vector<int> t((size_t)n), g((size_t)n);
    env->GetIntArrayRegion(tokens, 0, n, t.data());
    env->GetIntArrayRegion(targets, 0, n, g.data());
    return LH(h)->model.trainStep(t.data(), g.data(), n, lr, clip);
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmConnect(JNIEnv* env, jobject, jlong h, jint la, jintArray a, jint lb, jintArray b) {
    auto get = [&](jintArray arr) { jsize n = env->GetArrayLength(arr); std::vector<int> v((size_t)n); if (n > 0) env->GetIntArrayRegion(arr, 0, n, v.data()); return v; };
    return toJava(env, LH(h)->model.connect(la, get(a), lb, get(b)));
}
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_lmQuantize(JNIEnv* env, jobject, jobjectArray paths, jstring dst) {
    std::vector<std::string> p;
    jsize n = env->GetArrayLength(paths);
    for (jsize i = 0; i < n; i++) { auto s = (jstring)env->GetObjectArrayElement(paths, i); p.push_back(S(env, s)); env->DeleteLocalRef(s); }
    return env->NewStringUTF(lm::quantizeToInt8(p, S(env, dst)).c_str());
}
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_lmQuantizeBits(JNIEnv* env, jobject, jobjectArray paths, jstring dst, jint bits) {
    std::vector<std::string> p;
    jsize n = env->GetArrayLength(paths);
    for (jsize i = 0; i < n; i++) { auto s = (jstring)env->GetObjectArrayElement(paths, i); p.push_back(S(env, s)); env->DeleteLocalRef(s); }
    return env->NewStringUTF(lm::quantize(p, S(env, dst), (int)bits).c_str());
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmSetSteers(JNIEnv* env, jobject, jlong h, jintArray layers, jfloatArray vecs, jfloatArray scales) {
    auto& m = LH(h)->model;
    m.steers.clear();
    jsize n = env->GetArrayLength(layers);
    const int C = m.config().hidden;
    if (n == 0 || env->GetArrayLength(vecs) != n * C || env->GetArrayLength(scales) != n) return;
    std::vector<int> L((size_t)n); std::vector<float> V((size_t)n * C), Sc((size_t)n);
    env->GetIntArrayRegion(layers, 0, n, L.data()); env->GetFloatArrayRegion(vecs, 0, n * C, V.data()); env->GetFloatArrayRegion(scales, 0, n, Sc.data());
    for (jsize i = 0; i < n; i++) m.steers.push_back({L[i], std::vector<float>(V.begin() + (size_t)i * C, V.begin() + (size_t)(i + 1) * C), Sc[i]});
}
// Steering with a window: positions [froms[i], tos[i]) only (-1: no limit). Replaces all steering.
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmSetSteersW(JNIEnv* env, jobject, jlong h, jintArray layers, jfloatArray vecs, jfloatArray scales, jintArray froms, jintArray tos) {
    auto& m = LH(h)->model;
    m.steers.clear();
    jsize n = env->GetArrayLength(layers);
    const int C = m.config().hidden;
    if (n == 0 || env->GetArrayLength(vecs) != n * C || env->GetArrayLength(scales) != n || env->GetArrayLength(froms) != n || env->GetArrayLength(tos) != n) return;
    std::vector<int> L((size_t)n), F((size_t)n), T((size_t)n); std::vector<float> V((size_t)n * C), Sc((size_t)n);
    env->GetIntArrayRegion(layers, 0, n, L.data()); env->GetFloatArrayRegion(vecs, 0, n * C, V.data()); env->GetFloatArrayRegion(scales, 0, n, Sc.data());
    env->GetIntArrayRegion(froms, 0, n, F.data()); env->GetIntArrayRegion(tos, 0, n, T.data());
    for (jsize i = 0; i < n; i++) m.steers.push_back({L[i], std::vector<float>(V.begin() + (size_t)i * C, V.begin() + (size_t)(i + 1) * C), Sc[i], F[i], T[i]});
}
// Probes: read-outs added up over positions [froms[i], tos[i]) (tos -1: no end), at most maxs[i] positions. Resets the sums.
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmSetProbes(JNIEnv* env, jobject, jlong h, jintArray layers, jfloatArray vecs, jintArray froms, jintArray tos, jintArray maxs) {
    auto& m = LH(h)->model;
    m.probes.clear();
    jsize n = env->GetArrayLength(layers);
    const int C = m.config().hidden;
    if (n == 0 || env->GetArrayLength(vecs) != n * C || env->GetArrayLength(froms) != n || env->GetArrayLength(tos) != n || env->GetArrayLength(maxs) != n) return;
    std::vector<int> L((size_t)n), F((size_t)n), T((size_t)n), M((size_t)n); std::vector<float> V((size_t)n * C);
    env->GetIntArrayRegion(layers, 0, n, L.data()); env->GetFloatArrayRegion(vecs, 0, n * C, V.data());
    env->GetIntArrayRegion(froms, 0, n, F.data()); env->GetIntArrayRegion(tos, 0, n, T.data()); env->GetIntArrayRegion(maxs, 0, n, M.data());
    for (jsize i = 0; i < n; i++) {
        lm::Model::Probe p; p.layer = L[i]; p.v.assign(V.begin() + (size_t)i * C, V.begin() + (size_t)(i + 1) * C); p.from = F[i]; p.to = T[i]; p.max = M[i];
        m.probes.push_back(p);
    }
}
// [sum, count] for each probe.
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmProbeRead(JNIEnv* env, jobject, jlong h) {
    auto& m = LH(h)->model;
    std::vector<float> o;
    for (const auto& p : m.probes) { o.push_back((float)p.sum); o.push_back((float)p.count); }
    return toJava(env, o);
}
// Leave-one-out attribution: drop in log-probability of tokens[target] when each span [starts[i], ends[i]) is removed.
// groups[i]: which unit span i belongs to (spans of one unit are taken out together); one result per unit.
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmOcclusion(JNIEnv* env, jobject, jlong h, jintArray tokens, jint target, jintArray starts, jintArray ends, jintArray groups) {
    auto& m = LH(h)->model;
    jsize n = env->GetArrayLength(tokens), k = env->GetArrayLength(starts);
    if (env->GetArrayLength(ends) != k || env->GetArrayLength(groups) != k) return nullptr;
    std::vector<int> t((size_t)n), a((size_t)k), b((size_t)k), g((size_t)k);
    env->GetIntArrayRegion(tokens, 0, n, t.data()); env->GetIntArrayRegion(starts, 0, k, a.data()); env->GetIntArrayRegion(ends, 0, k, b.data());
    env->GetIntArrayRegion(groups, 0, k, g.data());
    int nu = 0; for (int x : g) { if (x < 0 || x > 4096) return nullptr; nu = std::max(nu, x + 1); }
    std::vector<std::vector<std::pair<int, int>>> sp((size_t)nu); for (jsize i = 0; i < k; i++) sp[(size_t)g[i]].push_back({a[i], b[i]});
    std::string err;
    if (target <= 0 || target >= n) return nullptr;
    auto o = m.occlusion(t.data(), target, sp, err);
    if (!err.empty()) { LH(h)->err = err; return nullptr; }
    return toJava(env, o);
}
// Knock-outs: layers[l] bit 1 = attention off, bit 2 = MLP off; heads[l * H + h] = 1 switches that head off.
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmSetKnockouts(JNIEnv* env, jobject, jlong h, jbyteArray layers, jbyteArray heads) {
    auto& m = LH(h)->model;
    auto take = [&](jbyteArray a, std::vector<uint8_t>& v) {
        v.clear(); if (!a) return;
        const jsize n = env->GetArrayLength(a); v.resize((size_t)n);
        if (n) env->GetByteArrayRegion(a, 0, n, (jbyte*)v.data());
        bool any = false; for (auto b : v) any |= b != 0;
        if (!any) v.clear();
    };
    take(layers, m.koLayer); take(heads, m.koHead);
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmCaptureLayer(JNIEnv*, jobject, jlong h, jint layer) { LH(h)->model.captureLayer = layer; }
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmLastResid(JNIEnv* env, jobject, jlong h) { return toJava(env, LH(h)->model.lastResid); }
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmBenchmark(JNIEnv* env, jobject) { return toJava(env, lm::benchmark()); }
}

// ---- live trace for the neural web
extern "C" {
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_lmTraceOn(JNIEnv*, jobject, jlong h, jboolean on, jint k, jint w) {
    auto& m = LH(h)->model; m.traceOn = on; m.traceK = k; m.traceW = w;
    if (!on) m.trace.clear();
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmTrace(JNIEnv* env, jobject, jlong h) { return toJava(env, LH(h)->model.trace); }
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmTraceHeads(JNIEnv* env, jobject, jlong h) { return toJava(env, LH(h)->model.traceHeads); }
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_lmAttribute(JNIEnv* env, jobject, jlong h, jint tok) { return toJava(env, LH(h)->model.attribute(tok)); }
}
