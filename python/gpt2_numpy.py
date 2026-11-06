"""
GPT-2 small forward pass in plain numpy, with TransformerLens-style hook points.

This file is the "answer key" for the Android app: the Kotlin/C++ forward pass
should do exactly these steps in exactly this order, and produce the same numbers.

Weight layout (Hugging Face GPT-2 "Conv1D"): a linear layer computes
    y = x @ W + b      with W shaped [in_features, out_features]
(This is the transpose of the usual PyTorch nn.Linear layout. Watch out for it!)

Hook points (shapes are for one prompt of T tokens, no batch dimension):
    hook_embed                       [T, 768]   token embedding
    hook_pos_embed                   [T, 768]   position embedding
    blocks.{L}.hook_resid_pre        [T, 768]   residual stream entering block L
    blocks.{L}.ln1.hook_normalized   [T, 768]   LayerNorm output (after scale+bias)
    blocks.{L}.attn.hook_q/k/v       [T, 12, 64]
    blocks.{L}.attn.hook_attn_scores [12, T, T] (query, key); masked entries = -inf
    blocks.{L}.attn.hook_pattern     [12, T, T] softmaxed attention
    blocks.{L}.attn.hook_z           [T, 12, 64] per-head weighted sum of values
    blocks.{L}.hook_attn_out         [T, 768]
    blocks.{L}.hook_resid_mid        [T, 768]
    blocks.{L}.ln2.hook_normalized   [T, 768]
    blocks.{L}.mlp.hook_pre          [T, 3072]  before GELU
    blocks.{L}.mlp.hook_post         [T, 3072]  after GELU ("neuron activations")
    blocks.{L}.hook_mlp_out          [T, 768]
    blocks.{L}.hook_resid_post       [T, 768]
    ln_final.hook_normalized         [T, 768]
TransformerLens adds a batch dimension in front; otherwise the layouts match
TransformerLens's `HookedTransformer.from_pretrained_no_processing("gpt2")`.
(The default `from_pretrained` folds/centers weights, which changes the residual
stream and LayerNorm values but not attention patterns, z, or logits.)
"""

import numpy as np

N_LAYERS = 12
D_MODEL = 768
N_HEADS = 12
D_HEAD = 64
D_MLP = 3072
N_CTX = 1024
D_VOCAB = 50257
LN_EPS = 1e-5


def layer_norm(x, w, b, eps=LN_EPS):
    """Normalize each row to mean 0, variance 1, then scale by w and shift by b."""
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=-1, keepdims=True)
    return centered / np.sqrt(var + eps) * w + b


def gelu_new(x):
    """GPT-2's GELU (the tanh approximation, a.k.a. "gelu_new")."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)  # subtract max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class HookedGPT2:
    def __init__(self, weights: dict):
        # Always compute in float32, even if the file stored float16.
        self.W = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}

    def run(self, tokens, hooks=None, cache_names=None):
        """Run the model on a list of token ids.

        hooks:       dict {hook_name: fn(activation, hook_name) -> new_activation or None}.
                     Return a new array to overwrite the activation (an intervention),
                     or None to leave it unchanged (just observing).
        cache_names: None (cache nothing), True (cache everything), or a set of names.
        Returns (logits [T, 50257], cache dict).
        """
        hooks = hooks or {}
        cache = {}
        W = self.W

        def hook(name, x):
            if name in hooks:
                out = hooks[name](x, name)
                if out is not None:
                    x = out
            if cache_names is True or (cache_names and name in cache_names):
                cache[name] = x.copy()
            return x

        tokens = np.asarray(tokens, dtype=np.int64)
        T = len(tokens)
        assert 0 < T <= N_CTX

        embed = hook("hook_embed", W["wte.weight"][tokens])
        pos = hook("hook_pos_embed", W["wpe.weight"][:T])
        resid = embed + pos

        # Causal mask: query position i may only look at key positions j <= i.
        future = np.triu(np.ones((T, T), dtype=bool), k=1)

        for L in range(N_LAYERS):
            p = f"h.{L}."       # prefix of the weight names
            b = f"blocks.{L}."  # prefix of the hook names

            resid = hook(b + "hook_resid_pre", resid)

            # ---- attention ----
            x = hook(b + "ln1.hook_normalized",
                     layer_norm(resid, W[p + "ln_1.weight"], W[p + "ln_1.bias"]))
            qkv = x @ W[p + "attn.c_attn.weight"] + W[p + "attn.c_attn.bias"]  # [T, 2304]
            q, k, v = np.split(qkv, 3, axis=-1)                                  # each [T, 768]
            q = hook(b + "attn.hook_q", q.reshape(T, N_HEADS, D_HEAD))
            k = hook(b + "attn.hook_k", k.reshape(T, N_HEADS, D_HEAD))
            v = hook(b + "attn.hook_v", v.reshape(T, N_HEADS, D_HEAD))

            scores = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(D_HEAD)  # [12, T, T]
            scores = np.where(future[None], -np.inf, scores).astype(np.float32)
            scores = hook(b + "attn.hook_attn_scores", scores)
            pattern = hook(b + "attn.hook_pattern", softmax(scores, axis=-1))

            z = hook(b + "attn.hook_z", np.einsum("hqk,khd->qhd", pattern, v))  # [T, 12, 64]
            attn_out = z.reshape(T, D_MODEL) @ W[p + "attn.c_proj.weight"] + W[p + "attn.c_proj.bias"]
            attn_out = hook(b + "hook_attn_out", attn_out)

            resid = hook(b + "hook_resid_mid", resid + attn_out)

            # ---- MLP ----
            x = hook(b + "ln2.hook_normalized",
                     layer_norm(resid, W[p + "ln_2.weight"], W[p + "ln_2.bias"]))
            pre = hook(b + "mlp.hook_pre", x @ W[p + "mlp.c_fc.weight"] + W[p + "mlp.c_fc.bias"])
            post = hook(b + "mlp.hook_post", gelu_new(pre))
            mlp_out = hook(b + "hook_mlp_out",
                           post @ W[p + "mlp.c_proj.weight"] + W[p + "mlp.c_proj.bias"])

            resid = hook(b + "hook_resid_post", resid + mlp_out)

        x = hook("ln_final.hook_normalized", layer_norm(resid, W["ln_f.weight"], W["ln_f.bias"]))
        logits = x @ W["wte.weight"].T  # GPT-2 reuses ("ties") the token embedding as the unembedding
        return logits.astype(np.float32), cache
