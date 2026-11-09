#include "gpt2.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

}  // namespace gpt2
