// General decoder-only LM engine for the Llama family (Llama 3.x, SmolLM2, Qwen2/2.5, Qwen3, Mistral-style):
// RMSNorm, RoPE (default or llama3 scaling), grouped-query attention, optional q/k RMSNorm (Qwen3),
// optional q/k/v bias (Qwen2), SwiGLU MLP, tied or separate LM head. Weights are memory-mapped from
// safetensors in F32, F16, BF16 or I8 (+ per-row F32 scale, written by quantizeToInt8). Math is float32.
// Also Qwen3.5 text (hybrid): 3 of every 4 layers are Gated DeltaNet (linear attention with a recurrent state and a
// short causal conv), the rest gated full attention (output gate from q_proj, partial RoPE); RMSNorms are zero-centred
// (1 + w). Vision weights in the same files are ignored (text only).
// Optional LoRA adapters on q,k,v,o,gate,up,down, with an exact LoRA trainer (forward + backward + AdamW).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lm {

enum DType { F32 = 0, F16 = 1, BF16 = 2, I8 = 3, I4 = 4 };

struct W {  // a weight tensor viewed as [rows, cols] (vectors: rows = 1)
    const void* p = nullptr;
    int dt = BF16;
    const float* scale = nullptr;  // I8: one scale per row; I4: one per 32 columns ([rows][cols/32])
    int64_t rows = 0, cols = 0;
    bool ok() const { return p != nullptr; }
};

struct Config {
    int layers = 0, hidden = 0, inter = 0, heads = 0, kvHeads = 0, headDim = 0, vocab = 0;
    float ropeTheta = 10000.f, eps = 1e-6f;
    int ropeType = 0;  // 0 = default, 1 = llama3 scaling
    float ropeFactor = 1.f, lowFreq = 1.f, highFreq = 4.f, origCtx = 8192.f;
    bool qkNorm = false, qkvBias = false;
    // Qwen3.5 hybrid
    bool hybrid = false, attnGate = false, zeroNorm = false;
    int rotDim = 0;                                 // RoPE dims per head (0 = headDim)
    int lkH = 0, lvH = 0, lkD = 0, lvD = 0, convK = 0;  // linear-attention heads and dims, conv kernel
    std::vector<int> kind;                          // per layer: 0 = full attention, 1 = linear attention
};

constexpr int NT = 7;  // LoRA targets per layer
enum Target { TQ = 0, TK, TV, TO, TG, TU, TD };

struct Lora {
    int r = 0;
    float scale = 0.f;  // alpha / r
    bool enabled = false;
    std::vector<float> A, B;      // all adapters, packed
    std::vector<size_t> offA, offB;  // [layer * NT + target]
    std::vector<int> in, out;        // per target
};

class Model {
public:
    ~Model();
    // cfg: {ropeTheta, eps, ropeType, ropeFactor, lowFreq, highFreq, origCtx}. ctx = KV cache length.
    std::string load(const std::vector<std::string>& files, int ctx, const std::vector<float>& cfg);
    // Runs n tokens at start..start+n-1 (KV cache), writes the logits of the last token.
    std::string forward(const int* tokens, int n, int start, std::vector<float>& logits);
    const Config& config() const { return c_; }
    int ctx() const { return ctx_; }
    bool captureMlp = false;
    std::vector<float> lastMlp;  // [layers][inter], newest token
    // Steering: after decoder layer `layer`, add scale * v to the residual stream at every position in [from, to)
    // (-1: no limit). "Think harder" writes only at the last prompt position and the first words of the reply.
    struct Steer { int layer; std::vector<float> v; float scale; int from = -1; int to = -1; };
    std::vector<Steer> steers;
    // Probes (read-outs, change nothing): after layer `layer`, dot(v, residual) is added up over positions in
    // [from, to) (to -1: no end), at most `max` of them. The "making it up" meter and the "trick" alarm use these.
    struct Probe { int layer; std::vector<float> v; int from = 0; int to = -1; int max = 1 << 30; double sum = 0; int count = 0; };
    std::vector<Probe> probes;
    // Leave-one-out attribution ("why'd it say that"): how much the log-probability of tokens[target] drops when
    // each span [a, b) of the earlier tokens is taken out. Leaves the conversation cache changed.
    // Leave-one-out attribution: the drop in log-probability of tokens[target] when each unit is taken out. A unit is one
    // or more spans [a, b) taken out together (the same word in the message and in the reply).
    std::vector<float> occlusion(const int* tokens, int target, const std::vector<std::vector<std::pair<int, int>>>& units, std::string& err);
    // Knock-outs: per layer, bit 1 removes the attention (or DeltaNet) output, bit 2 removes the MLP output.
    std::vector<uint8_t> koLayer;
    // Per layer and attention head (layers * heads): 1 zeroes that head's output (full-attention layers only).
    std::vector<uint8_t> koHead;
    // Residual stream after layer captureLayer (incl. steering) for every position of the last forward() call.
    int captureLayer = -1;
    std::vector<float> lastResid;  // [n][hidden]
    // Research and preset tools (desktop only; off in the app): when meanFrom >= 0, every forward() adds up the residual
    // stream after each layer over positions >= meanFrom (layerSum [layers][hidden], layerNorm [layers] = sum of row
    // norms, meanCount rows). Used to find the steering directions that ship with each model.
    int meanFrom = -1;
    std::vector<double> layerSum, layerNorm;
    int meanCount = 0;
    // Desktop only: when set, forward() also writes the scores of every position (rowLogits [n][vocab]), to measure how
    // natural a reply reads to the model.
    bool allLogits = false;
    std::vector<float> rowLogits;
    // Live trace of the newest token (for the neural web): per-layer signal sizes, the most active MLP neurons,
    // head-averaged attention over the last traceW positions, and each layer's output for direct logit attribution.
    bool traceOn = false;
    int traceK = 32, traceW = 48;
    // [L, K, W, pos, then L x {kind, |resid|, |mixer out|, |mlp out|}, then L x K x {neuron, act}, then L x W attention]
    std::vector<float> trace;
    // Per-head attention of the newest token, full-attention layers only: [nAttn, H, W, then nAttn x H x W weights].
    std::vector<float> traceHeads;
    // Contribution of each layer to the logit of `tok` (the word picked from the last forward): L layers, then the input embedding, then the sum (= the logit when no steering).
    std::vector<float> attribute(int tok) const;

    // Prompt cache: saveSnapshot() keeps the state after the tokens read so far (usually the system prompt);
    // loadSnapshot(tokens, n) puts it back when tokens start with the same ones and the same settings
    // (steering, knock-outs, LoRA) are on, so a new conversation skips re-reading them. Returns how many tokens
    // it restored (0 = none; then run from position 0 as usual).
    void saveSnapshot();
    int loadSnapshot(const int* tokens, int n);
    int snapshotLength() const { return snapN_; }
    // Share of the weight files in memory right now (0..1); the rest has to come from storage when read.
    float resident() const;
    // Ask the system to read the weights into memory ahead of use.
    void prefetch() const;

    // LoRA
    void loraInit(int r, float alpha, uint32_t seed);  // A ~ U(+-1/sqrt(in)), B = 0 (PEFT default)
    void loraClear() { lora_ = Lora(); }
    Lora& lora() { return lora_; }
    // Wiring between MLP neurons of neighbouring layers (for the neural web): out-dir(a) . (gain * in-row(b)).
    std::vector<float> connect(int la, const std::vector<int>& a, int lb, const std::vector<int>& b);

    // Training (LoRA parameters only). tokens/targets length T; target < 0 = ignored. Returns mean loss.
    // lr <= 0: loss + gradients only (gradients readable via grads()).
    float trainStep(const int* tokens, const int* targets, int T, float lr, float clip);
    const std::vector<float>& gradA() const { return gA_; }
    const std::vector<float>& gradB() const { return gB_; }
    int trainSteps() const { return tStep_; }

    struct Layer {
        W q, k, v, o, qb, kb, vb, qn, kn, in, post, gate, up, down;
        W qkv, z, bp, ap, outp, gn, dtb, alog;  // Gated DeltaNet (linear attention) layers
        const float* conv = nullptr;              // [convDim][convK]
    };

private:
    W tensor(const std::string& name, std::string& err, bool optional = false);
    W plusOne(const W& w);  // float copy of a vector with 1 added (zero-centred RMSNorm)
    std::string run(const int* tokens, int n, int start, std::vector<float>* logits);
    void resetState();
    void linear(const float* x, int T, const W& w, const W* bias, float* y, int layer, int target) const;
    float trainForwardBackward(const int* tokens, const int* targets, int T);
    Config c_;
    std::vector<std::pair<void*, size_t>> maps_;
    struct Raw { const char* p; std::string dt; std::vector<int64_t> shape; };
    std::map<std::string, Raw> raw_;
    std::vector<std::vector<char>> copies_;
    std::vector<Layer> L_;
    W embed_, norm_, head_;
    std::vector<float> trOut_;   // [L+1][hidden] each layer's attention/mixer + MLP output of the newest token, then its embedding
    float trRinv_ = 0.f;         // 1 / rms of the final residual of the newest token
    // KV cache in untouched anonymous memory: the system hands out pages only as positions are written, so a
    // short conversation doesn't take memory for the whole context (which pushed the weights out of memory).
    float* kc_ = nullptr; float* vc_ = nullptr; size_t kvBytes_ = 0;
    std::vector<float> invFreq_;
    uint64_t settingsKey(int upto = -1) const;  // upto >= 0: only settings that can change positions before it
    int snapN_ = 0; uint64_t snapKey_ = 0;
    std::vector<int> snapTok_;
    std::vector<float> snapK_, snapV_, snapConv_, snapDelta_;
    std::vector<int> attnIdx_;          // layer -> index among full-attention layers (KV cache slot), -1 for linear
    std::vector<float> convSt_, delta_;  // hybrid: per linear layer conv history [(convK-1)][convDim] and state [lvH][lkD][lvD]
    std::vector<int> hist_;             // tokens behind the cache (hybrid: to rebuild the recurrent state after a rewind)
    int ctx_ = 0, len_ = 0;
    Lora lora_;
    std::vector<float> gA_, gB_, mA_, vA_, mB_, vB_;
    int tStep_ = 0;
};

// Rewrites safetensors files as one file with every 2-D weight in int8 (+ "<name>.qscale" F32 per row);
// vectors stay F32. Returns "" on success.
std::string quantizeToInt8(const std::vector<std::string>& src, const std::string& dst);
// Same, 4-bit: 2-D weights whose width is a multiple of 32 become I4, packed two to a byte in groups of 32
// (byte j of a group holds columns j and j+16, each stored +8), with "<name>.qscale" F32 [rows][cols/32].
// Anything narrower stays int8. bits must be 8 or 4.
std::string quantize(const std::vector<std::string>& src, const std::string& dst, int bits);

// With LM_PROFILE set: where the time of the forward passes since the last call went.
std::string profileReport();

// Rough device benchmark: {memory bandwidth GB/s, float GFLOPS}.
std::vector<float> benchmark();

}  // namespace lm
