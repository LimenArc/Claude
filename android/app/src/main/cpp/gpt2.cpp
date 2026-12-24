#include "gpt2.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gpt2 {

// ---------------------------------------------------------------- tensor list
// Fixed order of the 148 weight tensors in our aligned file (HF names).
struct TInfo { std::string name; std::vector<int64_t> shape; };
static std::vector<TInfo> tensorList() {
    std::vector<TInfo> v = {{"wte.weight", {D_VOCAB, D_MODEL}}, {"wpe.weight", {N_CTX, D_MODEL}}};
    for (int L = 0; L < N_LAYERS; L++) {
        std::string p = "h." + std::to_string(L) + ".";
        v.push_back({p + "ln_1.weight", {D_MODEL}});
        v.push_back({p + "ln_1.bias", {D_MODEL}});
        v.push_back({p + "attn.c_attn.weight", {D_MODEL, 3 * D_MODEL}});
        v.push_back({p + "attn.c_attn.bias", {3 * D_MODEL}});
        v.push_back({p + "attn.c_proj.weight", {D_MODEL, D_MODEL}});
        v.push_back({p + "attn.c_proj.bias", {D_MODEL}});
        v.push_back({p + "ln_2.weight", {D_MODEL}});
        v.push_back({p + "ln_2.bias", {D_MODEL}});
        v.push_back({p + "mlp.c_fc.weight", {D_MODEL, D_MLP}});
        v.push_back({p + "mlp.c_fc.bias", {D_MLP}});
        v.push_back({p + "mlp.c_proj.weight", {D_MLP, D_MODEL}});
        v.push_back({p + "mlp.c_proj.bias", {D_MODEL}});
    }
    v.push_back({"ln_f.weight", {D_MODEL}});
    v.push_back({"ln_f.bias", {D_MODEL}});
    return v;
}
enum { W_WTE = 0, W_WPE = 1, W_LAYER0 = 2, W_PER_LAYER = 12 };
enum { LN1W, LN1B, ATTNW, ATTNB, PROJW, PROJB, LN2W, LN2B, FCW, FCB, MPROJW, MPROJB };
static const char MAGIC[8] = {'G', 'P', 'T', '2', 'A', 'L', 'N', '1'};
static const size_t HEADER_BYTES = 4096;

// ---------------------------------------------------------------- tiny JSON parser
struct J {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    double num = 0;
    std::string str;
    std::vector<J> arr;
    std::vector<std::pair<std::string, J>> obj;
};
struct JParser {
    const char* p; const char* e; bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    bool lit(const char* s) { size_t n = strlen(s); if ((size_t)(e - p) >= n && !memcmp(p, s, n)) { p += n; return true; } return false; }
    std::string str() {
        std::string s; p++;  // opening quote
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                p++;
                char c = *p++;
                if (c == 'n') s += '\n'; else if (c == 't') s += '\t'; else if (c == 'r') s += '\r';
                else if (c == 'b') s += '\b'; else if (c == 'f') s += '\f';
                else if (c == 'u' && e - p >= 4) { s += '?'; p += 4; }  // not needed for our headers
                else s += c;
            } else s += *p++;
        }
        if (p < e) p++; else ok = false;
        return s;
    }
    J val() {
        J j; ws();
        if (p >= e) { ok = false; return j; }
        if (*p == '{') {
            j.type = J::OBJ; p++; ws();
            if (p < e && *p == '}') { p++; return j; }
            while (ok) {
                ws(); if (p >= e || *p != '"') { ok = false; break; }
                std::string k = str(); ws();
                if (p >= e || *p != ':') { ok = false; break; }
                p++;
                j.obj.emplace_back(k, val()); ws();
                if (p < e && *p == ',') { p++; continue; }
                if (p < e && *p == '}') { p++; break; }
                ok = false;
            }
        } else if (*p == '[') {
            j.type = J::ARR; p++; ws();
            if (p < e && *p == ']') { p++; return j; }
            while (ok) {
                j.arr.push_back(val()); ws();
                if (p < e && *p == ',') { p++; continue; }
                if (p < e && *p == ']') { p++; break; }
                ok = false;
            }
        } else if (*p == '"') { j.type = J::STR; j.str = str(); }
        else if (lit("true")) { j.type = J::BOOL; j.num = 1; }
        else if (lit("false")) { j.type = J::BOOL; }
        else if (lit("null")) { j.type = J::NUL; }
        else {
            char* end = nullptr; j.type = J::NUM; j.num = strtod(p, &end);
            if (end == p) ok = false; else p = end;
        }
        return j;
    }
};

bool readSafetensorsHeader(const std::string& path, std::map<std::string, StEntry>& out,
                           uint64_t& dataStart, std::string& err) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    uint64_t n = 0;
    if (fread(&n, 8, 1, f) != 1 || n == 0 || n > 100000000) { fclose(f); err = "bad safetensors header size"; return false; }
    std::string h(n, '\0');
    bool readOk = fread(&h[0], 1, n, f) == n;
    fclose(f);
    if (!readOk) { err = "truncated safetensors header"; return false; }
    JParser jp{h.data(), h.data() + h.size()};
    J root = jp.val();
    if (!jp.ok || root.type != J::OBJ) { err = "cannot parse safetensors header JSON"; return false; }
    for (auto& [name, v] : root.obj) {
        if (name == "__metadata__") continue;
        StEntry e;
        for (auto& [k, x] : v.obj) {
            if (k == "dtype") e.dtype = x.str;
            else if (k == "shape") for (auto& d : x.arr) e.shape.push_back((int64_t)d.num);
            else if (k == "data_offsets" && x.arr.size() == 2) { e.begin = (uint64_t)x.arr[0].num; e.end = (uint64_t)x.arr[1].num; }
        }
        out[name] = e;
    }
    dataStart = 8 + n;
    return true;
}

std::string convertSafetensors(const std::string& src, const std::string& dst) {
    std::map<std::string, StEntry> st;
    uint64_t dataStart = 0;
    std::string err;
    if (!readSafetensorsHeader(src, st, dataStart, err)) return err;
    auto list = tensorList();

    // Validate every tensor before writing anything.
    for (auto& ti : list) {
        auto it = st.find(ti.name);
        if (it == st.end()) it = st.find("transformer." + ti.name);
        if (it == st.end()) return "missing tensor " + ti.name;
        if (it->second.dtype != "F32") return ti.name + " is " + it->second.dtype + ", expected F32";
        if (it->second.shape != ti.shape) return "wrong shape for " + ti.name;
    }

    FILE* in = fopen(src.c_str(), "rb");
    if (!in) return "cannot open " + src;
    std::string tmp = dst + ".tmp";
    FILE* out = fopen(tmp.c_str(), "wb");
    if (!out) { fclose(in); return "cannot create " + tmp; }

    // Header: magic, count, then one uint64 byte offset per tensor; padded to 4096 bytes.
    std::vector<uint64_t> offs;
    uint64_t pos = HEADER_BYTES;
    for (auto& ti : list) {
        offs.push_back(pos);
        uint64_t bytes = 4;
        for (auto d : ti.shape) bytes *= d;
        pos = (pos + bytes + 63) / 64 * 64;
    }
    std::vector<char> header(HEADER_BYTES, 0);
    memcpy(header.data(), MAGIC, 8);
    uint32_t count = (uint32_t)list.size();
    memcpy(header.data() + 8, &count, 4);
    memcpy(header.data() + 16, offs.data(), offs.size() * 8);
    bool ok = fwrite(header.data(), 1, HEADER_BYTES, out) == HEADER_BYTES;

    std::vector<char> buf(1 << 22);
    for (size_t i = 0; i < list.size() && ok; i++) {
        auto it = st.find(list[i].name);
        if (it == st.end()) it = st.find("transformer." + list[i].name);
        // pad up to the aligned offset
        long cur = ftell(out);
        if ((uint64_t)cur < offs[i]) { std::vector<char> z(offs[i] - cur, 0); ok = fwrite(z.data(), 1, z.size(), out) == z.size(); }
        uint64_t remaining = it->second.end - it->second.begin;
        if (fseeko(in, (off_t)(dataStart + it->second.begin), SEEK_SET) != 0) { ok = false; break; }
        while (remaining > 0 && ok) {
            size_t chunk = (size_t)std::min<uint64_t>(remaining, buf.size());
            ok = fread(buf.data(), 1, chunk, in) == chunk && fwrite(buf.data(), 1, chunk, out) == chunk;
            remaining -= chunk;
        }
    }
    fclose(in);
    if (fclose(out) != 0) ok = false;
    if (!ok) { remove(tmp.c_str()); return "error while converting (disk full?)"; }
    if (rename(tmp.c_str(), dst.c_str()) != 0) return "cannot rename converted file";
    return "";
}

// ---------------------------------------------------------------- loading
Model::~Model() {
    if (map_) munmap(map_, mapSize_);
}

std::string Model::load(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return "cannot open " + path;
    struct stat sb {};
    fstat(fd, &sb);
    mapSize_ = (size_t)sb.st_size;
    if (mapSize_ < HEADER_BYTES) { close(fd); return "weights file too small"; }
    map_ = mmap(nullptr, mapSize_, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; return "mmap failed"; }
    const char* h = (const char*)map_;
    if (memcmp(h, MAGIC, 8) != 0) return "weights file has wrong format";
    uint32_t count = 0;
    memcpy(&count, h + 8, 4);
    auto list = tensorList();
    if (count != list.size()) return "weights file has wrong tensor count";
    offsets_.resize(count);
    memcpy(offsets_.data(), h + 16, count * 8);
    for (size_t i = 0; i < count; i++) {
        uint64_t bytes = 4;
        for (auto d : list[i].shape) bytes *= d;
        if (offsets_[i] % 64 != 0 || offsets_[i] + bytes > mapSize_) return "weights file is truncated or corrupt";
    }
    base_ = (const float*)map_;
    wp_.resize(count);
    for (size_t i = 0; i < count; i++) wp_[i] = base_ + offsets_[i] / sizeof(float);
    orig_ = wp_;
    kcache_.assign((size_t)N_LAYERS * N_CTX * D_MODEL, 0.f);
    vcache_.assign((size_t)N_LAYERS * N_CTX * D_MODEL, 0.f);
    kvLen_ = 0;
    return "";
}

// ---------------------------------------------------------------- math helpers
// y[n, out] = x[n, in] @ W[in, out] + b. W is row-major [in, out] (HF Conv1D layout).
static void linear(const float* x, int n, int in, const float* W, const float* b, int out, float* y) {
    const int BLOCK = 64;
    int nBlocks = (out + BLOCK - 1) / BLOCK;
#pragma omp parallel for schedule(static)
    for (int bi = 0; bi < nBlocks; bi++) {
        int c0 = bi * BLOCK, c1 = std::min(out, c0 + BLOCK);
        for (int t = 0; t < n; t++) {
            float acc[BLOCK];
            for (int c = c0; c < c1; c++) acc[c - c0] = b ? b[c] : 0.f;
            const float* xr = x + (size_t)t * in;
            for (int k = 0; k < in; k++) {
                float a = xr[k];
                const float* wr = W + (size_t)k * out + c0;
                for (int c = 0; c < c1 - c0; c++) acc[c] += a * wr[c];
            }
            float* yr = y + (size_t)t * out;
            for (int c = c0; c < c1; c++) yr[c] = acc[c - c0];
        }
    }
}

static void layerNorm(const float* x, int n, const float* w, const float* b, float* y) {
    for (int t = 0; t < n; t++) {
        const float* xr = x + (size_t)t * D_MODEL;
        float* yr = y + (size_t)t * D_MODEL;
        double mean = 0;
        for (int i = 0; i < D_MODEL; i++) mean += xr[i];
        mean /= D_MODEL;
        double var = 0;
        for (int i = 0; i < D_MODEL; i++) { double d = xr[i] - mean; var += d * d; }
        var /= D_MODEL;
        float inv = (float)(1.0 / std::sqrt(var + 1e-5));
        for (int i = 0; i < D_MODEL; i++) yr[i] = ((float)(xr[i] - mean)) * inv * w[i] + b[i];
    }
}

static inline float geluNew(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    return 0.5f * x * (1.f + std::tanh(k * (x + 0.044715f * x * x * x)));
}

// ---------------------------------------------------------------- hooks
void Model::hook(const std::string& name, float* data, std::vector<int> shape, bool rowIsPosition) {
    size_t total = 1;
    for (int d : shape) total *= (size_t)d;
    int rows = shape[0];
    size_t rowSize = total / rows;
    int rowOffset = rowIsPosition ? curStart_ : 0;

    for (const auto& iv : interventions) {
        if (iv.hook != name) continue;
        size_t start = (size_t)std::max(0, iv.start);
        if (start >= rowSize) continue;
        size_t len = iv.len > 0 ? std::min((size_t)iv.len, rowSize - start) : rowSize - start;
        for (int r = 0; r < rows; r++) {
            int absRow = r + rowOffset;
            if (iv.row >= 0 && absRow != iv.row) continue;
            const float* src = nullptr;
            if (iv.values.size() == len) src = iv.values.data();
            else if (iv.values.size() >= (size_t)(absRow + 1) * len) src = iv.values.data() + (size_t)absRow * len;
            else if (!iv.values.empty()) continue;  // wrong size: skip rather than read out of bounds
            float* dst = data + (size_t)r * rowSize + start;
            for (size_t e = 0; e < len; e++) {
                float v = src ? src[e] : 0.f;
                if (iv.op == 0) dst[e] = iv.scale * v; else dst[e] += iv.scale * v;
            }
        }
    }
    if (cacheAll || cacheNames.count(name)) cache[name] = Tensor{shape, std::vector<float>(data, data + total)};
}

// ---------------------------------------------------------------- forward pass
std::string Model::forward(const int* tokens, int n, int start, bool allLogits, std::vector<float>& logits) {
    if (!base_) return "model not loaded";
    if (n <= 0) return "no tokens";
    if (start < 0 || start > kvLen_) return "bad start position";
    if (start + n > N_CTX) return "sequence too long (GPT-2 handles at most 1024 tokens)";
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= D_VOCAB) return "bad token id";
#ifdef _OPENMP
    if (numThreads > 0) omp_set_num_threads(numThreads);
#endif
    cache.clear();
    curStart_ = start;
    const int T = start + n;  // sequence length after this call
    const int D = D_MODEL;

    std::vector<float> resid((size_t)n * D), x((size_t)n * D), embed((size_t)n * D), pos((size_t)n * D);
    std::vector<float> qkv((size_t)n * 3 * D), q((size_t)n * D), k((size_t)n * D), v((size_t)n * D);
    std::vector<float> scores((size_t)N_HEADS * n * T), z((size_t)n * D), out((size_t)n * D);
    std::vector<float> pre((size_t)n * D_MLP), post((size_t)n * D_MLP);

    const float* wte = t(W_WTE);
    const float* wpe = t(W_WPE);
    for (int i = 0; i < n; i++) {
        memcpy(&embed[(size_t)i * D], wte + (size_t)tokens[i] * D, D * sizeof(float));
        memcpy(&pos[(size_t)i * D], wpe + (size_t)(start + i) * D, D * sizeof(float));
    }
    hook("hook_embed", embed.data(), {n, D}, true);
    hook("hook_pos_embed", pos.data(), {n, D}, true);
    for (size_t i = 0; i < resid.size(); i++) resid[i] = embed[i] + pos[i];

    const float NEG_INF = -std::numeric_limits<float>::infinity();
    const float invSqrtD = 1.f / std::sqrt((float)D_HEAD);

    for (int L = 0; L < N_LAYERS; L++) {
        auto W = [&](int which) { return t(W_LAYER0 + L * W_PER_LAYER + which); };
        std::string b = "blocks." + std::to_string(L) + ".";

        hook(b + "hook_resid_pre", resid.data(), {n, D}, true);

        // ---- attention ----
        layerNorm(resid.data(), n, W(LN1W), W(LN1B), x.data());
        hook(b + "ln1.hook_normalized", x.data(), {n, D}, true);
        linear(x.data(), n, D, W(ATTNW), W(ATTNB), 3 * D, qkv.data());
        for (int i = 0; i < n; i++) {
            memcpy(&q[(size_t)i * D], &qkv[(size_t)i * 3 * D], D * sizeof(float));
            memcpy(&k[(size_t)i * D], &qkv[(size_t)i * 3 * D + D], D * sizeof(float));
            memcpy(&v[(size_t)i * D], &qkv[(size_t)i * 3 * D + 2 * D], D * sizeof(float));
        }
        hook(b + "attn.hook_q", q.data(), {n, N_HEADS, D_HEAD}, true);
        hook(b + "attn.hook_k", k.data(), {n, N_HEADS, D_HEAD}, true);
        hook(b + "attn.hook_v", v.data(), {n, N_HEADS, D_HEAD}, true);

        float* kc = &kcache_[(size_t)L * N_CTX * D];
        float* vc = &vcache_[(size_t)L * N_CTX * D];
        memcpy(kc + (size_t)start * D, k.data(), (size_t)n * D * sizeof(float));
        memcpy(vc + (size_t)start * D, v.data(), (size_t)n * D * sizeof(float));

        // scores[h][i][j] = q_i . k_j / 8, with future positions masked to -inf
#pragma omp parallel for schedule(static)
        for (int h = 0; h < N_HEADS; h++) {
            for (int i = 0; i < n; i++) {
                const float* qi = &q[(size_t)i * D + h * D_HEAD];
                float* srow = &scores[((size_t)h * n + i) * T];
                int qpos = start + i;
                for (int j = 0; j < T; j++) {
                    if (j > qpos) { srow[j] = NEG_INF; continue; }
                    const float* kj = kc + (size_t)j * D + h * D_HEAD;
                    float s = 0.f;
                    for (int d = 0; d < D_HEAD; d++) s += qi[d] * kj[d];
                    srow[j] = s * invSqrtD;
                }
            }
        }
        hook(b + "attn.hook_attn_scores", scores.data(), {N_HEADS, n, T}, false);

        // softmax over keys (in place: scores becomes the pattern)
        for (size_t r = 0; r < (size_t)N_HEADS * n; r++) {
            float* row = &scores[r * T];
            float mx = NEG_INF;
            for (int j = 0; j < T; j++) mx = std::max(mx, row[j]);
            if (mx == NEG_INF) { std::fill(row, row + T, 0.f); continue; }
            double sum = 0;
            for (int j = 0; j < T; j++) { row[j] = std::exp(row[j] - mx); sum += row[j]; }
            float inv = (float)(1.0 / sum);
            for (int j = 0; j < T; j++) row[j] *= inv;
        }
        hook(b + "attn.hook_pattern", scores.data(), {N_HEADS, n, T}, false);

        // z[i][h] = sum_j pattern[h][i][j] * v_j[h]
#pragma omp parallel for schedule(static)
        for (int h = 0; h < N_HEADS; h++) {
            for (int i = 0; i < n; i++) {
                float acc[D_HEAD] = {0};
                const float* prow = &scores[((size_t)h * n + i) * T];
                for (int j = 0; j < T; j++) {
                    float p = prow[j];
                    if (p == 0.f) continue;
                    const float* vj = vc + (size_t)j * D + h * D_HEAD;
                    for (int d = 0; d < D_HEAD; d++) acc[d] += p * vj[d];
                }
                memcpy(&z[(size_t)i * D + h * D_HEAD], acc, sizeof(acc));
            }
        }
        hook(b + "attn.hook_z", z.data(), {n, N_HEADS, D_HEAD}, true);
        linear(z.data(), n, D, W(PROJW), W(PROJB), D, out.data());
        hook(b + "hook_attn_out", out.data(), {n, D}, true);
        for (size_t i = 0; i < resid.size(); i++) resid[i] += out[i];
        hook(b + "hook_resid_mid", resid.data(), {n, D}, true);

        // ---- MLP ----
        layerNorm(resid.data(), n, W(LN2W), W(LN2B), x.data());
        hook(b + "ln2.hook_normalized", x.data(), {n, D}, true);
        linear(x.data(), n, D, W(FCW), W(FCB), D_MLP, pre.data());
        hook(b + "mlp.hook_pre", pre.data(), {n, D_MLP}, true);
        for (size_t i = 0; i < pre.size(); i++) post[i] = geluNew(pre[i]);
        hook(b + "mlp.hook_post", post.data(), {n, D_MLP}, true);
        linear(post.data(), n, D_MLP, W(MPROJW), W(MPROJB), D, out.data());
        hook(b + "hook_mlp_out", out.data(), {n, D}, true);
        for (size_t i = 0; i < resid.size(); i++) resid[i] += out[i];
        hook(b + "hook_resid_post", resid.data(), {n, D}, true);
    }
    kvLen_ = T;

    const int lnf = W_LAYER0 + N_LAYERS * W_PER_LAYER;
    layerNorm(resid.data(), n, t(lnf), t(lnf + 1), x.data());
    hook("ln_final.hook_normalized", x.data(), {n, D}, true);

    // logits = x @ wte^T (GPT-2 ties the unembedding to the token embedding)
    int first = allLogits ? 0 : n - 1;
    int rows = n - first;
    logits.assign((size_t)rows * D_VOCAB, 0.f);
    for (int r = 0; r < rows; r++) {
        const float* xr = &x[(size_t)(first + r) * D];
        float* lr = &logits[(size_t)r * D_VOCAB];
#pragma omp parallel for schedule(static)
        for (int tok = 0; tok < D_VOCAB; tok++) {
            const float* e = wte + (size_t)tok * D;
            float s = 0.f;
            for (int d = 0; d < D; d++) s += xr[d] * e[d];
            lr[tok] = s;
        }
    }
    return "";
}

// ---------------------------------------------------------------- analysis helpers
void Model::topTokens(const float* rows, int n, bool lnf, int k, std::vector<int>& ids, std::vector<float>& vals) {
    ids.assign((size_t)n * k, 0);
    vals.assign((size_t)n * k, 0.f);
    if (!base_ || k <= 0 || n <= 0) return;
    const int lnfIdx = W_LAYER0 + N_LAYERS * W_PER_LAYER;
    const float* wte = t(W_WTE);
    std::vector<float> x(D_MODEL), logits(D_VOCAB);
    for (int r = 0; r < n; r++) {
        if (lnf) layerNorm(rows + (size_t)r * D_MODEL, 1, t(lnfIdx), t(lnfIdx + 1), x.data());
        else memcpy(x.data(), rows + (size_t)r * D_MODEL, D_MODEL * sizeof(float));
        const float* xp = x.data();
        float* lp = logits.data();
#pragma omp parallel for schedule(static)
        for (int tok = 0; tok < D_VOCAB; tok++) {
            const float* e = wte + (size_t)tok * D_MODEL;
            float s = 0.f;
            for (int d = 0; d < D_MODEL; d++) s += xp[d] * e[d];
            lp[tok] = s;
        }
        std::vector<int> bi(k, 0);
        std::vector<float> bv(k, -std::numeric_limits<float>::infinity());
        for (int tok = 0; tok < D_VOCAB; tok++) {
            float v = lp[tok];
            if (v <= bv[k - 1]) continue;
            int j = k - 1;
            while (j > 0 && bv[j - 1] < v) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; j--; }
            bv[j] = v; bi[j] = tok;
        }
        double sum = 0;
        if (lnf) for (int tok = 0; tok < D_VOCAB; tok++) sum += std::exp((double)lp[tok] - bv[0]);
        for (int i = 0; i < k; i++) {
            ids[(size_t)r * k + i] = bi[i];
            vals[(size_t)r * k + i] = lnf ? (float)(std::exp((double)bv[i] - bv[0]) / sum) : bv[i];
        }
    }
}

std::vector<float> Model::neuronOut(int layer, int neuron) {
    if (!base_ || layer < 0 || layer >= N_LAYERS || neuron < 0 || neuron >= D_MLP) return {};
    const float* W = t(W_LAYER0 + layer * W_PER_LAYER + MPROJW);
    return std::vector<float>(W + (size_t)neuron * D_MODEL, W + (size_t)(neuron + 1) * D_MODEL);
}

std::vector<float> Model::connect(int la, const std::vector<int>& a, int lb, const std::vector<int>& b) {
    std::vector<float> out(a.size() * b.size(), 0.f);
    if (!base_ || la < 0 || la >= N_LAYERS || lb < 0 || lb >= N_LAYERS) return out;
    const float* Wo = t(W_LAYER0 + la * W_PER_LAYER + MPROJW);  // [3072, 768]
    const float* Wi = t(W_LAYER0 + lb * W_PER_LAYER + FCW);     // [768, 3072]
    const float* g = t(W_LAYER0 + lb * W_PER_LAYER + LN2W);     // [768]
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] < 0 || a[i] >= D_MLP) continue;
        const float* o = Wo + (size_t)a[i] * D_MODEL;
        for (size_t j = 0; j < b.size(); j++) {
            if (b[j] < 0 || b[j] >= D_MLP) continue;
            float s = 0.f;
            for (int d = 0; d < D_MODEL; d++) s += o[d] * g[d] * Wi[(size_t)d * D_MLP + b[j]];
            out[i * b.size() + j] = s;
        }
    }
    return out;
}

// ================================================================ training (fine-tuning)
// Same math as the forward pass above, but every intermediate is kept so gradients can flow back.
namespace {
constexpr int C = D_MODEL, F = D_MLP, NH = N_HEADS, HS = D_HEAD, V = D_VOCAB;

size_t numelOf(const std::vector<int64_t>& s) { size_t n = 1; for (auto d : s) n *= (size_t)d; return n; }

// LayerNorm forward that also stores mean and 1/std for the backward pass.
void lnForward(float* out, float* mean, float* rstd, const float* x, const float* w, const float* b, int T) {
    for (int t = 0; t < T; t++) {
        const float* xr = x + (size_t)t * C;
        double m = 0; for (int i = 0; i < C; i++) m += xr[i]; m /= C;
        double v = 0; for (int i = 0; i < C; i++) { double d = xr[i] - m; v += d * d; } v /= C;
        float rs = (float)(1.0 / std::sqrt(v + 1e-5));
        float* o = out + (size_t)t * C;
        for (int i = 0; i < C; i++) o[i] = ((float)(xr[i] - m)) * rs * w[i] + b[i];
        mean[t] = (float)m; rstd[t] = rs;
    }
}
void lnBackward(float* dx, float* dw, float* db, const float* dout, const float* x, const float* w,
                const float* mean, const float* rstd, int T) {
    for (int t = 0; t < T; t++) {
        const float* d = dout + (size_t)t * C;
        const float* xr = x + (size_t)t * C;
        float mu = mean[t], rs = rstd[t];
        double dnm = 0, dnn = 0;
        for (int i = 0; i < C; i++) { float n = (xr[i] - mu) * rs; float dn = w[i] * d[i]; dnm += dn; dnn += dn * n; }
        float dnormMean = (float)(dnm / C), dnormNorm = (float)(dnn / C);
        float* dxr = dx + (size_t)t * C;
        for (int i = 0; i < C; i++) {
            float n = (xr[i] - mu) * rs;
            db[i] += d[i];
            dw[i] += n * d[i];
            dxr[i] += (w[i] * d[i] - dnormMean - n * dnormNorm) * rs;
        }
    }
}
// y = x @ W + b backward. dx is overwritten; dW and db are accumulated.
void linearBackward(float* dx, float* dW, float* db, const float* dy, const float* x, const float* W, int T, int in, int out) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < in; i++) {
        const float* wr = W + (size_t)i * out;
        for (int t = 0; t < T; t++) {
            const float* dyr = dy + (size_t)t * out;
            float s = 0.f;
            for (int o = 0; o < out; o++) s += dyr[o] * wr[o];
            dx[(size_t)t * in + i] = s;
        }
        float* dwr = dW + (size_t)i * out;
        for (int t = 0; t < T; t++) {
            float a = x[(size_t)t * in + i];
            const float* dyr = dy + (size_t)t * out;
            for (int o = 0; o < out; o++) dwr[o] += a * dyr[o];
        }
    }
    for (int t = 0; t < T; t++) for (int o = 0; o < out; o++) db[o] += dy[(size_t)t * out + o];
}
void attnForward(float* y, float* att, const float* qkv, int T) {
    const float sc = 1.f / std::sqrt((float)HS);
#pragma omp parallel for schedule(static)
    for (int h = 0; h < NH; h++) {
        for (int t = 0; t < T; t++) {
            const float* q = qkv + (size_t)t * 3 * C + h * HS;
            float* a = att + ((size_t)h * T + t) * T;
            float mx = -1e30f;
            for (int t2 = 0; t2 <= t; t2++) {
                const float* k = qkv + (size_t)t2 * 3 * C + C + h * HS;
                float s = 0.f; for (int i = 0; i < HS; i++) s += q[i] * k[i];
                a[t2] = s * sc; mx = std::max(mx, a[t2]);
            }
            double sum = 0;
            for (int t2 = 0; t2 <= t; t2++) { a[t2] = std::exp(a[t2] - mx); sum += a[t2]; }
            for (int t2 = 0; t2 <= t; t2++) a[t2] = (float)(a[t2] / sum);
            for (int t2 = t + 1; t2 < T; t2++) a[t2] = 0.f;
            float* yo = y + (size_t)t * C + h * HS;
            for (int i = 0; i < HS; i++) yo[i] = 0.f;
            for (int t2 = 0; t2 <= t; t2++) {
                const float* v = qkv + (size_t)t2 * 3 * C + 2 * C + h * HS;
                for (int i = 0; i < HS; i++) yo[i] += a[t2] * v[i];
            }
        }
    }
}
void attnBackward(float* dqkv, const float* dy, const float* qkv, const float* att, int T) {
    const float sc = 1.f / std::sqrt((float)HS);
#pragma omp parallel for schedule(static)
    for (int h = 0; h < NH; h++) {
        std::vector<float> datt(T), dpre(T);
        for (int t = 0; t < T; t++) {
            const float* a = att + ((size_t)h * T + t) * T;
            const float* dyo = dy + (size_t)t * C + h * HS;
            for (int t2 = 0; t2 <= t; t2++) {
                const float* v = qkv + (size_t)t2 * 3 * C + 2 * C + h * HS;
                float* dv = dqkv + (size_t)t2 * 3 * C + 2 * C + h * HS;
                float s = 0.f;
                for (int i = 0; i < HS; i++) { s += v[i] * dyo[i]; dv[i] += a[t2] * dyo[i]; }
                datt[t2] = s;
            }
            float dot = 0.f;
            for (int t2 = 0; t2 <= t; t2++) dot += a[t2] * datt[t2];
            for (int t2 = 0; t2 <= t; t2++) dpre[t2] = a[t2] * (datt[t2] - dot) * sc;
            const float* q = qkv + (size_t)t * 3 * C + h * HS;
            float* dq = dqkv + (size_t)t * 3 * C + h * HS;
            for (int t2 = 0; t2 <= t; t2++) {
                const float* k = qkv + (size_t)t2 * 3 * C + C + h * HS;
                float* dk = dqkv + (size_t)t2 * 3 * C + C + h * HS;
                for (int i = 0; i < HS; i++) { dq[i] += dpre[t2] * k[i]; dk[i] += dpre[t2] * q[i]; }
            }
        }
    }
}
inline float geluGrad(float x) {
    const float s = 0.7978845608028654f;
    float cube = 0.044715f * x * x * x;
    float th = std::tanh(s * (x + cube));
    float ch = std::cosh(s * (x + cube));
    return 0.5f * (1.f + th) + x * 0.5f * (1.f / (ch * ch)) * s * (1.f + 3.f * 0.044715f * x * x);
}
}  // namespace

std::string Trainer::init() {
    if (!m_.loaded()) return "model not loaded";
    if (active()) return "";
    auto list = tensorList();
    off_.assign(list.size(), SIZE_MAX);
    size_t total = 0;
    for (size_t i = 2; i < list.size(); i++) { off_[i] = total; total += numelOf(list[i].shape); }
    try {
        params_.resize(total);
        grads_.assign(total, 0.f);
        m1_.assign(total, 0.f);
        m2_.assign(total, 0.f);
    } catch (...) {
        params_.clear(); grads_.clear(); m1_.clear(); m2_.clear();
        return "not enough memory for training (needs about 1.4 GB)";
    }
    for (size_t i = 2; i < list.size(); i++) {
        memcpy(params_.data() + off_[i], m_.originalWeight((int)i), numelOf(list[i].shape) * sizeof(float));
        m_.setWeight((int)i, params_.data() + off_[i]);
    }
    t_ = 0;
    return "";
}

void Trainer::restore() {
    for (int i = 0; i < m_.numWeights(); i++) m_.setWeight(i, m_.originalWeight(i));
    std::vector<float>().swap(params_); std::vector<float>().swap(grads_);
    std::vector<float>().swap(m1_); std::vector<float>().swap(m2_);
    t_ = 0;
}

float Trainer::forwardBackward(const int* x, const int* y, int T, float gradScale) {
    auto W = [&](int L, int which) { return m_.weight(W_LAYER0 + L * W_PER_LAYER + which); };
    auto G = [&](int L, int which) { return grads_.data() + off_[W_LAYER0 + L * W_PER_LAYER + which]; };
    const int lnf = W_LAYER0 + N_LAYERS * W_PER_LAYER;
    const size_t TC = (size_t)T * C;

    // ---- forward, keeping every activation ----
    std::vector<float> enc(TC), res2(N_LAYERS * TC), res3(N_LAYERS * TC), ln1(N_LAYERS * TC), ln2(N_LAYERS * TC);
    std::vector<float> qkv(N_LAYERS * TC * 3), att((size_t)N_LAYERS * NH * T * T), atty(N_LAYERS * TC);
    std::vector<float> fch(N_LAYERS * TC * 4), fchg(N_LAYERS * TC * 4);
    std::vector<float> m1((size_t)N_LAYERS * T), r1((size_t)N_LAYERS * T), m2((size_t)N_LAYERS * T), r2((size_t)N_LAYERS * T);
    std::vector<float> tmp(TC), lnfo(TC), lnfm(T), lnfr(T), probs((size_t)T * V);
    const float* wte = m_.weight(W_WTE);
    const float* wpe = m_.weight(W_WPE);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < C; i++) enc[(size_t)t * C + i] = wte[(size_t)x[t] * C + i] + wpe[(size_t)t * C + i];
    for (int L = 0; L < N_LAYERS; L++) {
        const float* in = L == 0 ? enc.data() : &res3[(L - 1) * TC];
        lnForward(&ln1[L * TC], &m1[(size_t)L * T], &r1[(size_t)L * T], in, W(L, LN1W), W(L, LN1B), T);
        linear(&ln1[L * TC], T, C, W(L, ATTNW), W(L, ATTNB), 3 * C, &qkv[L * TC * 3]);
        attnForward(&atty[L * TC], &att[(size_t)L * NH * T * T], &qkv[L * TC * 3], T);
        linear(&atty[L * TC], T, C, W(L, PROJW), W(L, PROJB), C, tmp.data());
        for (size_t i = 0; i < TC; i++) res2[L * TC + i] = in[i] + tmp[i];
        lnForward(&ln2[L * TC], &m2[(size_t)L * T], &r2[(size_t)L * T], &res2[L * TC], W(L, LN2W), W(L, LN2B), T);
        linear(&ln2[L * TC], T, C, W(L, FCW), W(L, FCB), F, &fch[L * TC * 4]);
        for (size_t i = 0; i < TC * 4; i++) fchg[L * TC * 4 + i] = geluNew(fch[L * TC * 4 + i]);
        linear(&fchg[L * TC * 4], T, F, W(L, MPROJW), W(L, MPROJB), C, tmp.data());
        for (size_t i = 0; i < TC; i++) res3[L * TC + i] = res2[L * TC + i] + tmp[i];
    }
    lnForward(lnfo.data(), lnfm.data(), lnfr.data(), &res3[(N_LAYERS - 1) * TC], m_.weight(lnf), m_.weight(lnf + 1), T);
    double loss = 0;
    for (int t = 0; t < T; t++) {
        const float* xr = &lnfo[(size_t)t * C];
        float* p = &probs[(size_t)t * V];
#pragma omp parallel for schedule(static)
        for (int v = 0; v < V; v++) {
            const float* e = wte + (size_t)v * C;
            float s = 0.f; for (int d = 0; d < C; d++) s += xr[d] * e[d];
            p[v] = s;
        }
        float mx = p[0]; for (int v = 1; v < V; v++) mx = std::max(mx, p[v]);
        double sum = 0; for (int v = 0; v < V; v++) { p[v] = std::exp(p[v] - mx); sum += p[v]; }
        for (int v = 0; v < V; v++) p[v] = (float)(p[v] / sum);
        loss += -std::log(std::max(p[y[t]], 1e-30f));
        // dlogits = (probs - onehot) * gradScale, in place
        for (int v = 0; v < V; v++) p[v] *= gradScale;
        p[y[t]] -= gradScale;
    }

    // ---- backward ----
    std::vector<float> dlnf(TC, 0.f), dr(TC, 0.f), dbuf(TC), dfchg(TC * 4), dfch(TC * 4), dln(TC), datty(TC), dqkv(TC * 3);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float* dl = &probs[(size_t)t * V];
        float* o = &dlnf[(size_t)t * C];
        for (int v = 0; v < V; v++) {
            float d = dl[v];
            const float* e = wte + (size_t)v * C;
            for (int c = 0; c < C; c++) o[c] += d * e[c];
        }
    }
    float* gLnfW = grads_.data() + off_[lnf];
    float* gLnfB = grads_.data() + off_[lnf + 1];
    lnBackward(dr.data(), gLnfW, gLnfB, dlnf.data(), &res3[(N_LAYERS - 1) * TC], m_.weight(lnf), lnfm.data(), lnfr.data(), T);
    for (int L = N_LAYERS - 1; L >= 0; L--) {
        const float* in = L == 0 ? enc.data() : &res3[(L - 1) * TC];
        // MLP branch (dr = gradient w.r.t. res3)
        linearBackward(dfchg.data(), G(L, MPROJW), G(L, MPROJB), dr.data(), &fchg[L * TC * 4], W(L, MPROJW), T, F, C);
        for (size_t i = 0; i < TC * 4; i++) dfch[i] = dfchg[i] * geluGrad(fch[L * TC * 4 + i]);
        linearBackward(dln.data(), G(L, FCW), G(L, FCB), dfch.data(), &ln2[L * TC], W(L, FCW), T, C, F);
        lnBackward(dr.data(), G(L, LN2W), G(L, LN2B), dln.data(), &res2[L * TC], W(L, LN2W), &m2[(size_t)L * T], &r2[(size_t)L * T], T);
        // attention branch (dr = gradient w.r.t. res2)
        linearBackward(datty.data(), G(L, PROJW), G(L, PROJB), dr.data(), &atty[L * TC], W(L, PROJW), T, C, C);
        std::fill(dqkv.begin(), dqkv.end(), 0.f);
        attnBackward(dqkv.data(), datty.data(), &qkv[L * TC * 3], &att[(size_t)L * NH * T * T], T);
        linearBackward(dln.data(), G(L, ATTNW), G(L, ATTNB), dqkv.data(), &ln1[L * TC], W(L, ATTNW), T, C, 3 * C);
        lnBackward(dr.data(), G(L, LN1W), G(L, LN1B), dln.data(), in, W(L, LN1W), &m1[(size_t)L * T], &r1[(size_t)L * T], T);
    }
    (void)dbuf;
    return (float)(loss / T);
}

float Trainer::step(const int* tokens, int B, int T, float lr, float clip) {
    if (!active() || B <= 0 || T <= 0 || T > N_CTX) return std::nanf("");
    for (int i = 0; i < B * (T + 1); i++)
        if (tokens[i] < 0 || tokens[i] >= D_VOCAB) return std::nanf("");
    std::fill(grads_.begin(), grads_.end(), 0.f);
    double loss = 0;
    for (int b = 0; b < B; b++) {
        const int* seq = tokens + (size_t)b * (T + 1);
        loss += forwardBackward(seq, seq + 1, T, 1.f / (float)(B * T));
    }
    loss /= B;
    if (lr <= 0) return (float)loss;
    // gradient clipping by global norm
    float scale = 1.f;
    if (clip > 0) {
        double n2 = 0;
        for (float g : grads_) n2 += (double)g * g;
        double n = std::sqrt(n2);
        if (n > clip) scale = (float)(clip / n);
    }
    // AdamW (no weight decay), same formula as torch.optim.AdamW
    t_++;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1 = 1.f - std::pow(b1, (float)t_), bc2 = 1.f - std::pow(b2, (float)t_);
    const float sbc2 = std::sqrt(bc2);
    const size_t n = params_.size();
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        float g = grads_[i] * scale;
        m1_[i] = b1 * m1_[i] + (1.f - b1) * g;
        m2_[i] = b2 * m2_[i] + (1.f - b2) * g * g;
        params_[i] -= (lr / bc1) * m1_[i] / (std::sqrt(m2_[i]) / sbc2 + eps);
    }
    return (float)loss;
}

}  // namespace gpt2
