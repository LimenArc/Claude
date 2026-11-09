// GPT-2 small forward pass with TransformerLens-style hook points.
// Mirrors python/gpt2_numpy.py step by step (that file is the reference).
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace gpt2 {

constexpr int N_LAYERS = 12, D_MODEL = 768, N_HEADS = 12, D_HEAD = 64, D_MLP = 3072;
constexpr int N_CTX = 1024, D_VOCAB = 50257;

struct Tensor {
    std::vector<int> shape;
    std::vector<float> data;
};

// An edit applied at a hook point. A hook tensor is viewed as "rows":
//   - for [T, ...] hooks a row is one token position (absolute position in the sequence),
//   - for attn.hook_pattern / attn.hook_attn_scores ([heads, T, T]) a row is one head.
// Within each selected row, elements [start, start+len) are changed:
//   SET: x = scale * value     ADD: x += scale * value
// `values` holds either `len` numbers (used for every row) or rows_total*len numbers
// (a different set per absolute row). Empty values with SET = zero ablation.
struct Intervention {
    std::string hook;
    int op = 0;        // 0 = SET, 1 = ADD
    int row = -1;      // -1 = all rows, otherwise only this absolute row
    int start = 0;
    int len = 0;       // 0 = to the end of the row
    std::vector<float> values;
    float scale = 1.f;
};

// Minimal safetensors header reader.
struct StEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
};
bool readSafetensorsHeader(const std::string& path, std::map<std::string, StEntry>& out,
                           uint64_t& dataStart, std::string& err);

// Converts Hugging Face model.safetensors into our 64-byte-aligned file (fixed tensor order).
// Returns "" on success, otherwise an error message.
std::string convertSafetensors(const std::string& src, const std::string& dst);

class Model {
public:
    ~Model();
    std::string load(const std::string& alignedPath);  // "" on success

    // Runs n tokens at absolute positions start..start+n-1, reusing the KV cache for
    // positions < start. start == 0 begins a new sequence. Writes logits for every new
    // position (allLogits) or only the last one. Returns "" on success.
    std::string forward(const int* tokens, int n, int start, bool allLogits, std::vector<float>& logits);

    std::vector<Intervention> interventions;
    bool cacheAll = false;
    std::set<std::string> cacheNames;
    std::map<std::string, Tensor> cache;  // filled by forward() for the processed positions
    int numThreads = 0;                   // 0 = library default
    int kvLen() const { return kvLen_; }

    // For each of n rows of 768 numbers: optionally apply the final LayerNorm, multiply by the
    // unembedding, and return the k best token ids with their probability (lnf) or raw logit.
    // Used for the logit lens (residual stream -> tokens) and for neuron output directions.
    void topTokens(const float* rows, int n, bool lnf, int k, std::vector<int>& ids, std::vector<float>& vals);
    // The 768-number direction that MLP neuron `neuron` in `layer` writes into the residual stream.
    std::vector<float> neuronOut(int layer, int neuron);
    // Real wiring between MLP neurons: how strongly neuron a[i] of layer la (its output direction)
    // drives neuron b[j] of layer lb (its input weights, scaled by lb's LayerNorm gain). Returns [a.size x b.size].
    std::vector<float> connect(int la, const std::vector<int>& a, int lb, const std::vector<int>& b);

    // Weight access for training: the 148 tensors in fixed order (0 = wte, 1 = wpe, then 12 per layer, then ln_f).
    int numWeights() const { return (int)wp_.size(); }
    const float* weight(int i) const { return wp_[i]; }
    const float* originalWeight(int i) const { return orig_[i]; }
    void setWeight(int i, const float* p) { wp_[i] = p; }
    bool loaded() const { return base_ != nullptr; }

private:
    void hook(const std::string& name, float* data, std::vector<int> shape, bool rowIsPosition);
    const float* t(int idx) const { return wp_[idx]; }
    std::vector<const float*> wp_, orig_;  // current / original pointer of each weight tensor

    void* map_ = nullptr;
    size_t mapSize_ = 0;
    const float* base_ = nullptr;
    std::vector<uint64_t> offsets_;
    std::vector<float> kcache_, vcache_;  // [layer][pos][768]
    int kvLen_ = 0;
    int curStart_ = 0;
};

// Fine-tuning on the phone: forward + backward pass + AdamW for every weight except the token and position
// embeddings (frozen, which also freezes the tied unembedding). Mirrors llm.c's GPT-2 training math.
class Trainer {
public:
    explicit Trainer(Model& m) : m_(m) {}
    std::string init();   // copies the trainable weights into RAM and points the model at them ("" = ok)
    void restore();       // points the model back at the original weights and frees the copies
    bool active() const { return !params_.empty(); }
    int steps() const { return t_; }
    // One step over B sequences of T+1 tokens each (inputs = first T, targets = next token).
    // Returns the mean loss before the update. lr <= 0 computes loss and gradients only. clip <= 0 = no clipping.
    float step(const int* tokens, int B, int T, float lr, float clip);
    const float* grad(int i) const { return off_[i] == SIZE_MAX ? nullptr : grads_.data() + off_[i]; }

private:
    float forwardBackward(const int* x, const int* y, int T, float gradScale);
    Model& m_;
    std::vector<size_t> off_;
    std::vector<float> params_, grads_, m1_, m2_;
    int t_ = 0;
};

}  // namespace gpt2
