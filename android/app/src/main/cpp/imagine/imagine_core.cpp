#include "imagine_core.h"
#include "stable-diffusion.h"
#include <mutex>

namespace {
sd_ctx_t* g_ctx = nullptr;
bool g_tae = false;
const ImStepFn* g_step = nullptr;
int g_steps = 0, g_lastStep = 0;
std::string g_log;
std::mutex g_mu;

void on_log(enum sd_log_level_t level, const char* text, void*) {
    if (level >= SD_LOG_WARN && text) { g_log = text; while (!g_log.empty() && g_log.back() == '\n') g_log.pop_back(); }
}
void on_progress(int step, int steps, float, void*) {
    // The progress callback also fires while loading and decoding; only report sampling steps.
    if (!g_step || steps != g_steps || step < 1 || step > steps) return;
    g_lastStep = step;
    (*g_step)(step, steps, nullptr);
}
void on_preview(int step, int count, sd_image_t* frames, bool noisy, void*) {
    if (!g_step || noisy || count < 1 || !frames || !frames[0].data) return;
    ImFrame f; f.w = (int) frames[0].width; f.h = (int) frames[0].height;
    const int c = (int) frames[0].channel;
    f.rgb.resize((size_t) f.w * f.h * 3);
    for (size_t i = 0, n = (size_t) f.w * f.h; i < n; i++)
        for (int k = 0; k < 3; k++) f.rgb[i * 3 + k] = frames[0].data[i * c + (c >= 3 ? k : 0)];
    (*g_step)(step < 1 ? 1 : step, g_steps, &f);
}
}

bool im_load(const std::string& model, const std::string& taesd, int threads, bool taeFinal, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_ctx) { free_sd_ctx(g_ctx); g_ctx = nullptr; }
    sd_set_log_callback(on_log, nullptr);
    sd_ctx_params_t p; sd_ctx_params_init(&p);
    p.model_path = model.c_str();
    p.taesd_path = taesd.empty() ? nullptr : taesd.c_str();
    p.tae_preview_only = !taeFinal;
    p.n_threads = threads > 0 ? threads : sd_get_num_physical_cores();
    p.enable_mmap = true;
    g_log.clear();
    g_ctx = new_sd_ctx(&p);
    g_tae = !taesd.empty();
    if (!g_ctx) { err = g_log.empty() ? "The image model could not be loaded." : g_log; return false; }
    return true;
}

void im_free() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_ctx) { free_sd_ctx(g_ctx); g_ctx = nullptr; }
}

void im_cancel() { if (g_ctx) sd_cancel_generation(g_ctx, SD_CANCEL_ALL); }

bool im_generate(const std::string& prompt, const std::string& negative, int w, int h, int steps, float cfg,
                 int64_t seed, const ImStepFn& onStep, ImFrame& out, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_ctx) { err = "No image model is loaded."; return false; }
    sd_cancel_generation(g_ctx, SD_CANCEL_RESET);
    sd_img_gen_params_t g; sd_img_gen_params_init(&g);
    g.prompt = prompt.c_str();
    g.negative_prompt = negative.c_str();
    g.width = w; g.height = h;
    g.seed = seed;
    g.batch_count = 1;
    g.sample_params.sample_steps = steps;
    g.sample_params.sample_method = EULER_A_SAMPLE_METHOD;
    g.sample_params.guidance.txt_cfg = cfg;
    g_step = &onStep; g_steps = steps; g_lastStep = 0; g_log.clear();
    sd_set_progress_callback(on_progress, nullptr);
    sd_set_preview_callback(on_preview, g_tae ? PREVIEW_TAE : PREVIEW_PROJ, 1, true, false, nullptr);
    sd_image_t* imgs = nullptr; int n = 0;
    const bool ok = generate_image(g_ctx, &g, &imgs, &n);
    sd_set_progress_callback(nullptr, nullptr);
    sd_set_preview_callback(nullptr, PREVIEW_NONE, 1, true, false, nullptr);
    g_step = nullptr;
    if (!ok || n < 1 || !imgs || !imgs[0].data) {
        if (imgs) free_sd_images(imgs, n);
        err = g_log.empty() ? "The picture could not be made." : g_log;
        return false;
    }
    out.w = (int) imgs[0].width; out.h = (int) imgs[0].height;
    const int c = (int) imgs[0].channel;
    out.rgb.resize((size_t) out.w * out.h * 3);
    for (size_t i = 0, m = (size_t) out.w * out.h; i < m; i++)
        for (int k = 0; k < 3; k++) out.rgb[i * 3 + k] = imgs[0].data[i * c + (c >= 3 ? k : 0)];
    free_sd_images(imgs, n);
    return true;
}
