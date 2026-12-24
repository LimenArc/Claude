"""Packs one model for the browser version of Fold Lab: the weights kept as the app keeps them (4-bit), split into
pieces the page fetches from its own files, plus the tokenizer, the chat settings and the read-outs that ship with it.

Usage: web_pack.py repo prompts.json lmcheck site_dir
"""
import json, os, shutil, subprocess, sys
from huggingface_hub import snapshot_download

repo, prompts_path, lmcheck, site = sys.argv[1:5]
P = json.load(open(prompts_path))
HERE = os.path.dirname(os.path.abspath(__file__))
slug = repo.replace("/", "--")
src = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"])
cfg = json.load(open(os.path.join(src, "config.json")))
t = cfg.get("text_config", cfg)
rp = t.get("rope_parameters") or {}
rs = t.get("rope_scaling") or {}
llama3 = (rs.get("rope_type") or rs.get("type")) == "llama3"
cfgv = [rp.get("rope_theta", t.get("rope_theta", 10000.0)), t.get("rms_norm_eps", 1e-6), 1 if llama3 else 0,
        rs.get("factor", 1.0), rs.get("low_freq_factor", 1.0), rs.get("high_freq_factor", 4.0),
        rs.get("original_max_position_embeddings", 8192), t["num_attention_heads"], t.get("head_dim", 0),
        rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0)), t.get("linear_key_head_dim", 0)]
tj = json.load(open(os.path.join(src, "tokenizer.json")))
vocab = dict(tj["model"]["vocab"]); [vocab.__setitem__(a["content"], a["id"]) for a in tj.get("added_tokens", [])]
arch = (cfg.get("architectures") or ["?"])[0]
think = "<think>" in vocab and arch == "Qwen3ForCausalLM"
end_tok = vocab.get("<|im_end|>")
def ids(v): return [v] if isinstance(v, int) else list(v or [])
eos = sorted({x for x in [end_tok] + ids(t.get("eos_token_id")) + ids(cfg.get("eos_token_id")) if x is not None})

work = os.path.join(site, "..", "_work"); os.makedirs(work, exist_ok=True)
q = os.path.join(work, "model-q4.safetensors")
files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith(".safetensors"))
json.dump({"files": files, "cfg": cfgv, "prompt": [1], "gen": 0, "rewind": 0, "out": q, "quantize_only": q, "bits": 4}, open(os.path.join(work, "qz.json"), "w"))
r = subprocess.run([lmcheck, os.path.join(work, "qz.json")], capture_output=True, text=True)
if r.returncode != 0: sys.exit("quantize failed: " + r.stderr[-800:])
md = os.path.join(site, "model"); os.makedirs(md, exist_ok=True)
data = open(q, "rb").read()
PIECE = 30 * 1024 * 1024
pieces = []
for i in range(0, len(data), PIECE):
    name = f"w{i // PIECE:02d}.bin"; open(os.path.join(md, name), "wb").write(data[i:i + PIECE]); pieces.append(name)
shutil.copy(os.path.join(src, "tokenizer.json"), os.path.join(md, "tokenizer.json"))
pre = {}
for name in ("syco", "guess", "trick", "think"):
    for ext in ("json", "bin"):
        f = os.path.join(HERE, "..", "android", "app", "src", "main", "assets", "presets", f"{slug}.{name}.{ext}")
        if os.path.exists(f): shutil.copy(f, os.path.join(md, f"{name}.{ext}")); pre[name] = True
f = os.path.join(HERE, "..", "android", "app", "src", "main", "assets", "presets", f"{slug}.brainkit.bin")
if os.path.exists(f): shutil.copy(f, os.path.join(md, "brainkit.bin")); pre["brainkit"] = True
shutil.copy(os.path.join(HERE, "..", "android", "app", "src", "main", "assets", "concepts.json"), os.path.join(md, "concepts.json"))
json.dump({"repo": repo, "label": repo.split("/")[-1].replace("-", " ").replace("Qwen3 ", "Qwen3 "), "cfg": cfgv, "bytes": len(data), "pieces": pieces,
           "eos": eos, "end": end_tok, "think": think, "layers": t["num_hidden_layers"], "hidden": t["hidden_size"],
           "heads": t["num_attention_heads"], "system": P.get("tools_nosearch", P["tools"]) if think else None,
           "ctx": 1536 if think else 2048, "presets": sorted(pre)}, open(os.path.join(md, "model.json"), "w"), indent=1)
print(f"packed {repo}: {len(data) / 1e6:.0f} MB in {len(pieces)} pieces; presets {sorted(pre)}")
