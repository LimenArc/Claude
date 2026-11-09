// Qwen3 forward pass (chat model) with a KV cache. Weights are bf16, read straight from the memory-mapped
// Hugging Face safetensors shards; all math is float32. Mirrors transformers' Qwen3ForCausalLM.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace qwen {

struct Config {
    int layers = 0, hidden = 0, inter = 0, heads = 0, kvHeads = 0, headDim = 0, vocab = 0;
    float ropeTheta = 1000000.f, eps = 1e-6f;
};

class QwenModel {
public:
    ~QwenModel();
    // Maps the shard files and finds every tensor. ctx = maximum sequence length (KV cache size).
    std::string load(const std::vector<std::string>& shards, int ctx);
    // Runs n tokens at positions start..start+n-1 (start <= current length; start = 0 starts over).
    // Writes the logits of the LAST token into `logits` (vocab floats).
    std::string forward(const int* tokens, int n, int start, std::vector<float>& logits);
    const Config& config() const { return cfg_; }
    int ctx() const { return ctx_; }
    // MLP neuron activations (silu(gate) * up) of the newest token, [layers][inter], when captureMlp is on.
    bool captureMlp = false;
    std::vector<float> lastMlp;

private:
    struct Layer {
        const uint16_t *q, *k, *v, *o, *qn, *kn, *inLn, *postLn, *gate, *up, *down;
    };
    const uint16_t* get(const std::string& name, std::string& err);
    Config cfg_;
    std::vector<std::pair<void*, size_t>> maps_;
    std::map<std::string, const uint16_t*> tensors_;
    std::vector<std::vector<uint16_t>> copies_;  // tensors that were not 2-byte aligned in the file
    std::vector<Layer> L_;
    const uint16_t *embed_ = nullptr, *norm_ = nullptr, *lmHead_ = nullptr;
    std::vector<float> kc_, vc_;
    std::vector<float> invFreq_;
    int ctx_ = 0, len_ = 0;
};

}  // namespace qwen
