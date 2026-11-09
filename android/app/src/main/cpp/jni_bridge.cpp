// Thin bridge between Kotlin (dev.gpt2interp.Native) and the C++ engine.
#include <jni.h>
#include <cmath>
#include <memory>
#include "gpt2.h"
#include "qwen.h"

namespace {
struct Handle { gpt2::Model model; std::string err; std::unique_ptr<gpt2::Trainer> trainer; };
struct QHandle { qwen::QwenModel model; std::string err; };
QHandle* Q(jlong h) { return reinterpret_cast<QHandle*>(h); }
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
// ---- Qwen3 chat model ----
JNIEXPORT jlong JNICALL Java_dev_gpt2interp_Native_qwenCreate(JNIEnv*, jobject) {
    return reinterpret_cast<jlong>(new QHandle());
}
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_qwenLoad(JNIEnv* env, jobject, jlong h, jobjectArray paths, jint ctx) {
    std::vector<std::string> p;
    jsize n = env->GetArrayLength(paths);
    for (jsize i = 0; i < n; i++) {
        auto s = (jstring)env->GetObjectArrayElement(paths, i);
        p.push_back(S(env, s));
        env->DeleteLocalRef(s);
    }
    return env->NewStringUTF(Q(h)->model.load(p, ctx).c_str());
}
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_qwenForward(JNIEnv* env, jobject, jlong h, jintArray tokens, jint start) {
    jsize n = env->GetArrayLength(tokens);
    std::vector<int> t((size_t)n);
    if (n > 0) env->GetIntArrayRegion(tokens, 0, n, t.data());
    std::vector<float> logits;
    Q(h)->err = Q(h)->model.forward(t.data(), n, start, logits);
    if (!Q(h)->err.empty()) return nullptr;
    return toJava(env, logits);
}
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_Native_qwenLastError(JNIEnv* env, jobject, jlong h) {
    return env->NewStringUTF(Q(h)->err.c_str());
}
JNIEXPORT jint JNICALL Java_dev_gpt2interp_Native_qwenCtx(JNIEnv*, jobject, jlong h) { return Q(h)->model.ctx(); }
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_qwenCapture(JNIEnv*, jobject, jlong h, jboolean on) { Q(h)->model.captureMlp = on; }
JNIEXPORT jfloatArray JNICALL Java_dev_gpt2interp_Native_qwenLastMlp(JNIEnv* env, jobject, jlong h) {
    return toJava(env, Q(h)->model.lastMlp);
}
JNIEXPORT jintArray JNICALL Java_dev_gpt2interp_Native_qwenShape(JNIEnv* env, jobject, jlong h) {
    const auto& c = Q(h)->model.config();
    int v[3] = {c.layers, c.inter, c.vocab};
    jintArray a = env->NewIntArray(3);
    env->SetIntArrayRegion(a, 0, 3, v);
    return a;
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_Native_qwenDestroy(JNIEnv*, jobject, jlong h) { delete Q(h); }
}
