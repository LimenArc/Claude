// Desktop check used by CI: makes pictures with the same code the app uses and saves them as PNG.
#include "imagine_core.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: imagine_test model taesd steps out.png prompt [seed]\n"); return 2; }
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!im_load(argv[1], argv[2], 0, true, err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    auto t1 = std::chrono::steady_clock::now();
    int previews = 0, lastStep = 0;
    ImFrame out;
    const int steps = atoi(argv[3]);
    bool ok = im_generate(argv[5], "", 512, 512, steps, 1.0f, argc > 6 ? atoll(argv[6]) : 42,
        [&](int s, int n, const ImFrame* p) { lastStep = s; if (p) previews++; printf("step %d/%d%s\n", s, n, p ? " preview" : ""); },
        out, err);
    auto t2 = std::chrono::steady_clock::now();
    if (!ok) { fprintf(stderr, "generate failed: %s\n", err.c_str()); return 1; }
    stbi_write_png(argv[4], out.w, out.h, 3, out.rgb.data(), out.w * 3);
    double mean = 0; for (uint8_t v : out.rgb) mean += v; mean /= out.rgb.size();
    printf("RESULT %dx%d steps=%d lastStep=%d previews=%d mean=%.1f load=%.1fs gen=%.1fs\n", out.w, out.h, steps, lastStep, previews, mean,
           std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
    return 0;
}
