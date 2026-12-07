// JNI side of the picture engine (Kotlin: ImageNative).
#include <jni.h>
#include "imagine_core.h"

static std::string str(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string r(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return r;
}
static jintArray argb(JNIEnv* env, const ImFrame& f) {
    const jsize n = (jsize) f.w * f.h;
    jintArray a = env->NewIntArray(n);
    if (!a) return nullptr;
    std::vector<jint> px(n);
    for (jsize i = 0; i < n; i++)
        px[i] = (jint) (0xFF000000u | (uint32_t) f.rgb[i * 3] << 16 | (uint32_t) f.rgb[i * 3 + 1] << 8 | f.rgb[i * 3 + 2]);
    env->SetIntArrayRegion(a, 0, n, px.data());
    return a;
}
static std::string g_err;
static jint attach(JavaVM* vm, JNIEnv** e) {
#ifdef __ANDROID__
    return vm->AttachCurrentThread(e, nullptr);
#else
    return vm->AttachCurrentThread((void**) e, nullptr);
#endif
}

extern "C" {
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_ImageNative_load(JNIEnv* env, jobject, jstring model, jstring taesd, jint threads, jboolean taeFinal) {
    std::string err;
    const bool ok = im_load(str(env, model), str(env, taesd), threads, taeFinal, err);
    return env->NewStringUTF(ok ? "" : err.c_str());
}
JNIEXPORT void JNICALL Java_dev_gpt2interp_ImageNative_free(JNIEnv*, jobject) { im_free(); }
JNIEXPORT void JNICALL Java_dev_gpt2interp_ImageNative_cancel(JNIEnv*, jobject) { im_cancel(); }
JNIEXPORT jstring JNICALL Java_dev_gpt2interp_ImageNative_lastError(JNIEnv* env, jobject) { return env->NewStringUTF(g_err.c_str()); }

// listener: dev.gpt2interp.ImageNative.Listener with fun step(step: Int, steps: Int, preview: IntArray?, w: Int, h: Int)
JNIEXPORT jintArray JNICALL Java_dev_gpt2interp_ImageNative_generate(JNIEnv* env, jobject, jstring prompt, jstring negative,
        jint w, jint h, jint steps, jfloat cfg, jlong seed, jobject listener) {
    jmethodID mid = nullptr;
    if (listener) mid = env->GetMethodID(env->GetObjectClass(listener), "step", "(II[III)V");
    // The engine may call back on another thread, so hold the listener globally and look up that thread's env.
    JavaVM* vm = nullptr; env->GetJavaVM(&vm);
    jobject gl = listener ? env->NewGlobalRef(listener) : nullptr;
    ImFrame out;
    g_err.clear();
    const bool ok = im_generate(str(env, prompt), str(env, negative), w, h, steps, cfg, seed,
        [&](int s, int n, const ImFrame* p) {
            if (!mid || !gl) return;
            JNIEnv* e = nullptr; bool attached = false;
            if (vm->GetEnv((void**) &e, JNI_VERSION_1_6) != JNI_OK) { if (attach(vm, &e) != JNI_OK) return; attached = true; }
            jintArray px = p ? argb(e, *p) : nullptr;
            e->CallVoidMethod(gl, mid, (jint) s, (jint) n, px, (jint) (p ? p->w : 0), (jint) (p ? p->h : 0));
            if (px) e->DeleteLocalRef(px);
            if (e->ExceptionCheck()) e->ExceptionClear();
            if (attached) vm->DetachCurrentThread();
        }, out, g_err);
    if (gl) env->DeleteGlobalRef(gl);
    return ok ? argb(env, out) : nullptr;
}
}
