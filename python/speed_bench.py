"""Qwen3 4B speed in the app's own engine, before and after this update, the way the phone runs it.

  python speed_bench.py <workdir> <lmcheck new> <lmcheck old> <prompts.json from PromptDump>

The prompt is what the app sends for "Tell me a joke" from the iPhone: the tools system prompt plus the message (about a
thousand words), then 64 words written. Runs:
  old engine, 8-bit (what the Fold ran)   | new engine, 8-bit | new engine, 4-bit   (all with the neural web's readout on)
plus 4-bit with the readout off, the kept system prompt for a second conversation, and two checks that must pass:
the 4-row kernel gives the same scores as the one-row one, and the 4-bit copy made from the 8-bit file
agrees with the one made from the original weights. Writes speed.json and a table to stdout.
"""
import glob, json, os, shutil, subprocess, sys
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

work, new, old, prompts_path = sys.argv[1:5]
os.makedirs(work, exist_ok=True)
P = json.load(open(prompts_path))
repo = "Qwen/Qwen3-4B"
src = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"])
tok = AutoTokenizer.from_pretrained(src)
cfg = json.load(open(os.path.join(src, "config.json")))
cfgv = [cfg.get("rope_theta", 1e6), cfg.get("rms_norm_eps", 1e-6), 0, 1, 1, 4, 8192, cfg["num_attention_heads"], cfg.get("head_dim", 0), 1.0, 0]
files = sorted(glob.glob(os.path.join(src, "*.safetensors")))

def run(binary, req, env=None, tag="r"):
    path = os.path.join(work, tag + ".json"); json.dump(req, open(path, "w"))
    r = subprocess.run([binary, path], capture_output=True, text=True, env={**os.environ, **(env or {})})
    if r.returncode != 0: sys.exit(f"{tag}: {r.stderr[-800:]}\n{r.stdout[-800:]}")
    return r.stdout

q8, q4, q84 = (os.path.join(work, n) for n in ("q8.safetensors", "q4.safetensors", "q84.safetensors"))
for dst, b, srcf in ((q8, 8, files), (q4, 4, files)):
    run(new, {"files": srcf, "cfg": cfgv, "prompt": [1], "gen": 0, "rewind": 0, "out": dst, "quantize_only": dst, "bits": b}, tag="qz")
shutil.rmtree(os.path.dirname(os.path.dirname(os.path.realpath(files[0]))), ignore_errors=True)
run(new, {"files": [q8], "cfg": cfgv, "prompt": [1], "gen": 0, "rewind": 0, "out": q84, "quantize_only": q84, "bits": 4}, tag="qz84")
sizes = {k: round(os.path.getsize(v) / 1e9, 2) for k, v in (("8-bit", q8), ("4-bit", q4), ("4-bit from 8-bit", q84))}
print("sizes GB:", sizes)

sys_text = P["tools"]
msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": "Tell me a joke"}]
prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
if hasattr(prompt, "keys"): prompt = prompt["input_ids"]
prompt = [int(x) for x in (prompt.tolist() if hasattr(prompt, "tolist") else prompt)]
head = len(tok.encode(f"<|im_start|>system\n{sys_text}<|im_end|>\n", add_special_tokens=False))
assert prompt[:head] == tok.encode(f"<|im_start|>system\n{sys_text}<|im_end|>\n", add_special_tokens=False), "system prompt is not a clean prefix"
print(f"prompt: {len(prompt)} words, of which the system prompt is {head}")

def speed(binary, model, tag, trace=True, env=None, gen=64):
    out = run(binary, {"files": [model], "cfg": cfgv, "prompt": prompt, "gen": gen, "rewind": 1, "out": os.path.join(work, tag),
                       "fast": 1, "ctx": 4096, **({"trace": 1} if trace else {})}, env, tag)
    for l in out.splitlines():
        if "profile" in l: print(f"  {tag:26s} {l}")
    line = [l for l in out.splitlines() if l.startswith("speed")][0]
    pre = float(line.split("(")[1].split(" tok/s")[0]); wr = float(line.split("writing ")[1].split(" tok/s")[0])
    secs = float(line.split(" in ")[1].split(" s")[0])
    print(f"  {tag:26s} {line}")
    return {"prefill_tps": pre, "prefill_s": secs, "write_tps": wr}

res = {"prompt_words": len(prompt), "system_words": head, "sizes_gb": sizes, "threads": os.cpu_count()}
res["old_8bit"] = speed(old, q8, "old_8bit", trace=False)   # the old driver has no readout option; the readout is measured below
res["new_8bit_web"] = speed(new, q8, "new_8bit_web")
res["new_4bit_web"] = speed(new, q4, "new_4bit_web")
res["new_4bit_noweb"] = speed(new, q4, "new_4bit_noweb", trace=False)
res["new_8bit_noweb"] = speed(new, q8, "new_8bit_noweb", trace=False)
res["new_4bit_profile"] = speed(new, q4, "new_4bit_profile", trace=False, env={"LM_PROFILE": "1"})
res["new_8bit_profile"] = speed(new, q8, "new_8bit_profile", trace=False, env={"LM_PROFILE": "1"})
for th in (2, 3):
    out = run(new, {"files": [q4], "cfg": cfgv, "prompt": prompt[:40], "gen": 48, "rewind": 1, "out": os.path.join(work, f"th{th}"), "fast": 1, "ctx": 4096, "threads": th}, tag=f"th{th}")
    print(f"  short prompt, {th} threads, 4-bit: " + [l for l in out.splitlines() if l.startswith("speed")][0])
out = run(new, {"files": [q4], "cfg": cfgv, "prompt": prompt[:40], "gen": 48, "rewind": 1, "out": os.path.join(work, "short4"), "fast": 1, "ctx": 4096}, {"LM_PROFILE": "1"}, tag="short4")
print("  short prompt, 4-bit: " + " | ".join(l for l in out.splitlines() if l.startswith(("speed", "writing"))))
out = run(new, {"files": [q8], "cfg": cfgv, "prompt": prompt[:40], "gen": 48, "rewind": 1, "out": os.path.join(work, "short8"), "fast": 1, "ctx": 4096}, {"LM_PROFILE": "1"}, tag="short8")
print("  short prompt, 8-bit: " + " | ".join(l for l in out.splitlines() if l.startswith(("speed", "writing"))))
res["new_4bit_1row"] = speed(new, q4, "new_4bit_1row", trace=False, env={"LM_NO_TILE": "1"})
res["new_8bit_1row"] = speed(new, q8, "new_8bit_1row", trace=False, env={"LM_NO_TILE": "1"})
# second conversation: the kept system prompt
out = run(new, {"files": [q4], "cfg": cfgv, "prompt": prompt, "gen": 0, "rewind": 0, "out": os.path.join(work, "snap"), "ctx": 4096, "snapcheck": head}, tag="snap")
print("  " + out.strip().replace("\n", "\n  "))
l = [x for x in out.splitlines() if x.startswith("snapcheck: kept")][0]
res["snapshot"] = {"first_s": float(l.split("first read ")[1].split(" s")[0]), "next_s": float(l.split("new conversation ")[1].split(" s")[0])}

# checks: tiled prefill == one-word prefill; 4-bit from 8-bit ~ 4-bit from the original
def logits(binary, model, tag, env=None):
    run(binary, {"files": [model], "cfg": cfgv, "prompt": prompt, "gen": 0, "rewind": 1, "out": os.path.join(work, tag), "fast": 1, "ctx": 4096}, env, tag)
    return np.fromfile(os.path.join(work, tag + "_prefill.bin"), dtype=np.float32)
fails = []
for name, m in (("8-bit", q8), ("4-bit", q4)):
    a = logits(new, m, "tile_on_" + name[0]); b = logits(new, m, "tile_off_" + name[0], {"LM_NO_TILE": "1"})
    d = float(np.abs(a - b).max()); same = int(a.argmax() == b.argmax())
    print(f"  4-row kernel vs 1-row kernel ({name}): max score diff {d:.6f}, same next word {bool(same)}")
    res[f"tile_check_{name}"] = {"max_diff": d, "same_next": same}
    if d > 1e-4 or not same: fails.append(f"4-row kernel differs ({name})")
a = logits(new, q4, "from_orig"); b = logits(new, q84, "from_8bit"); c = logits(new, q8, "ref8")
def top5(x): return set(np.argsort(-x)[:5].tolist())
res["q4_from_8bit"] = {"corr_with_from_orig": float(np.corrcoef(a, b)[0, 1]), "corr_from_orig_vs_8bit": float(np.corrcoef(a, c)[0, 1]),
                        "corr_from_8bit_vs_8bit": float(np.corrcoef(b, c)[0, 1]), "top5_overlap": len(top5(a) & top5(b))}
print("  4-bit made from the 8-bit file:", res["q4_from_8bit"])
if res["q4_from_8bit"]["corr_with_from_orig"] < 0.97: fails.append("4-bit made from the 8-bit file drifts")

o, n8, n4 = res["old_8bit"], res["new_8bit_web"], res["new_4bit_web"]
print("\n===== Qwen3 4B, 'Tell me a joke' with the tools prompt, %d ARM cores =====" % os.cpu_count())
print(f"{'':32s}{'reading the message':>24s}{'writing':>14s}")
for k, lab in (("old_8bit", "before: old engine, 8-bit"), ("new_8bit_web", "after: 8-bit, web readout on"), ("new_4bit_web", "after: 4-bit, web readout on"),
               ("new_4bit_noweb", "after: 4-bit, readout off")):
    r = res[k]; print(f"{lab:32s}{r['prefill_s']:>10.1f} s ({r['prefill_tps']:5.1f} w/s){r['write_tps']:>9.1f} w/s")
print(f"{'after: 4-bit, next conversation':32s}{res['snapshot']['next_s']:>10.1f} s (system prompt kept)")
print(f"writing speed 4-bit vs old 8-bit: x{n4['write_tps'] / o['write_tps']:.2f}; reading the message: x{o['prefill_s'] / n4['prefill_s']:.2f} faster")
json.dump(res, open(os.path.join(work, "speed.json"), "w"), indent=1)
if fails: sys.exit("FAILED: " + "; ".join(fails))
