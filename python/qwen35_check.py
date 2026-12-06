"""Checks the app's C++ engine (lm.cpp) against Hugging Face transformers on Qwen3.5 (hybrid Gated DeltaNet).

  python qwen35_check.py tiny  <workdir> <lmcheck binary>      random tiny model (no download)
  python qwen35_check.py tinyvl <workdir> <lmcheck binary>     the same, saved in Qwen's published image+text layout
  python qwen35_check.py repo  <workdir> <lmcheck binary> <hf repo or local dir>

Compares, in float32: logits of a full prefill, logits after feeding the same tokens one at a time, a greedy
continuation, and logits after rewinding to an earlier position (the app does this when it regenerates).
"""
import glob, json, os, subprocess, sys

import numpy as np
import torch

mode, work, binary = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(work, exist_ok=True)
torch.manual_seed(0)

if mode in ("tiny", "tinyvl"):
    from transformers import Qwen3_5Config, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
    text = dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=24,
                linear_num_key_heads=2, linear_num_value_heads=4, linear_conv_kernel_dim=4, tie_word_embeddings=True,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 2]})
    if mode == "tiny":   # text-only checkpoint layout (model.layers...)
        cfg = Qwen3_5TextConfig(**text)
        model = Qwen3_5ForCausalLM(cfg).float().eval()
    else:                # the layout Qwen publishes: vision tower + model.language_model..., config under text_config
        cfg = Qwen3_5Config(text_config=text, vision_config=dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64,
                            out_hidden_size=64), tie_word_embeddings=True)
        model = Qwen3_5ForConditionalGeneration(cfg).float().eval()
    with torch.no_grad():  # random norms/decays so every parameter matters
        for n, p in model.named_parameters():
            if p.dim() == 1: p.copy_(torch.randn_like(p) * 0.3)
    model.save_pretrained(work, safe_serialization=True)
    tcfg = getattr(cfg, "text_config", cfg)
    prompt = [5, 17, 99, 3, 250, 42, 42, 7, 1, 120, 64, 64, 8]
else:
    repo = sys.argv[4]
    from transformers import AutoConfig, AutoModelForImageTextToText
    src = repo if os.path.isdir(repo) else __import__("huggingface_hub").snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    full = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.float32).eval()
    model, tcfg = full, AutoConfig.from_pretrained(src).text_config
    work = src
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src)
    prompt = tok.apply_chat_template([{"role": "user", "content": "Name three colours of the rainbow."}], add_generation_prompt=True,
                                     tokenize=True, enable_thinking=False)
    if hasattr(prompt, "keys"): prompt = prompt["input_ids"]          # transformers 5 returns a BatchEncoding
    if hasattr(prompt, "tolist"): prompt = prompt.tolist()
    if prompt and isinstance(prompt[0], (list, tuple)): prompt = prompt[0]
    prompt = [int(t) for t in prompt]
    print("prompt:", len(prompt), "tokens:", tok.decode(prompt)[:200].replace("\n", "\\n"))

files = sorted(glob.glob(os.path.join(work, "*.safetensors")))
rp = tcfg.rope_parameters
cfgv = [rp["rope_theta"], tcfg.rms_norm_eps, 0, 1, 1, 4, 8192, tcfg.num_attention_heads, tcfg.head_dim,
        rp.get("partial_rotary_factor", 1.0), tcfg.linear_key_head_dim]
gen = 12
req = {"files": files, "cfg": cfgv, "prompt": prompt, "gen": gen, "rewind": len(prompt) - 3, "out": os.path.join(work, "lm_out"),
       "quant": os.path.join(work, "q8.safetensors.bin")}
with open(os.path.join(work, "lm_req.json"), "w") as f: json.dump(req, f)
r = subprocess.run([binary, os.path.join(work, "lm_req.json")], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:])
if r.returncode != 0: sys.exit("engine failed")
res = json.load(open(req["out"] + ".json"))
V = res["vocab"]
eng = {k: np.fromfile(req["out"] + "_" + k + ".bin", dtype=np.float32) for k in ("prefill", "steps", "rewind", "quant")}
os.remove(req["quant"])

with torch.no_grad():
    ids = torch.tensor([prompt])
    ref_last = model(input_ids=ids).logits[0, -1].float().numpy()[:V]
    seq = list(prompt)
    for _ in range(gen):
        nxt = int(model(input_ids=torch.tensor([seq])).logits[0, -1].argmax())
        seq.append(nxt)
    ref_gen = seq[len(prompt):]
    rw = req["rewind"]
    ref_rewind = model(input_ids=torch.tensor([prompt[:rw + 1]])).logits[0, -1].float().numpy()[:V]

def cmp(name, a, b):
    d = np.abs(a - b).max(); s = np.abs(b).max()
    print(f"{name}: max |diff| {d:.3e} (logit scale {s:.2f}), argmax {int(a.argmax())} vs {int(b.argmax())}")
    return d / max(s, 1e-6)

bad = 0
for name, ref in (("prefill", ref_last), ("one-at-a-time", ref_last), ("rewind", ref_rewind)):
    key = {"prefill": "prefill", "one-at-a-time": "steps", "rewind": "rewind"}[name]
    rel = cmp(name, eng[key], ref)
    if rel > 2e-3 or int(eng[key].argmax()) != int(ref.argmax()): bad += 1
q, r_ = eng["quant"], ref_last
cos = float(q @ r_ / (np.linalg.norm(q) * np.linalg.norm(r_)))
print(f"8-bit copy: cosine to reference {cos:.5f}, argmax {int(q.argmax())} vs {int(r_.argmax())}")
if cos < 0.99: bad += 1
print("greedy engine:", res["gen"])
print("greedy ref:   ", ref_gen)
if res["gen"] != ref_gen: bad += 1
print("PASS" if bad == 0 else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
