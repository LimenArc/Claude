"""Speed and sanity of a Qwen3.5 model in the app's 8-bit form, on whatever CPU runs this (CI uses a 4-core ARM runner).

  python qwen35_bench.py <workdir> <lmcheck binary> <hf repo>

Downloads the 16-bit checkpoint, lets the engine answer greedily in 16-bit, compresses it with the app's own
8-bit quantizer, deletes the 16-bit files (a 4B model can't keep both on a runner), answers again in 8-bit,
and prints both answers, how many first words agree, and the 8-bit writing speed.
"""
import glob, json, os, shutil, subprocess, sys

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

work, binary, repo = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(work, exist_ok=True)
src = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
tok = AutoTokenizer.from_pretrained(src)
tcfg = AutoConfig.from_pretrained(src).text_config
q = "In two sentences, why is the sky blue?"
prompt = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=True, enable_thinking=False)
if hasattr(prompt, "keys"): prompt = prompt["input_ids"]
if hasattr(prompt, "tolist"): prompt = prompt.tolist()
if prompt and isinstance(prompt[0], (list, tuple)): prompt = prompt[0]
prompt = [int(t) for t in prompt]
rp = tcfg.rope_parameters
cfgv = [rp["rope_theta"], tcfg.rms_norm_eps, 0, 1, 1, 4, 8192, tcfg.num_attention_heads, tcfg.head_dim,
        rp.get("partial_rotary_factor", 1.0), tcfg.linear_key_head_dim]
GEN = 48

def run(files, tag, extra=None, env=None):
    req = {"files": files, "cfg": cfgv, "prompt": prompt, "gen": GEN, "rewind": len(prompt) - 2, "out": os.path.join(work, tag)}
    if extra: req.update(extra)
    path = os.path.join(work, tag + "_req.json")
    json.dump(req, open(path, "w"))
    r = subprocess.run([binary, path], capture_output=True, text=True, env={**os.environ, **(env or {})})
    print(f"[{tag}]", r.stdout[-1500:], r.stderr[-1500:])
    if r.returncode != 0: sys.exit(f"{tag}: engine failed")
    return json.load(open(req["out"] + ".json"))["gen"] if not extra else None

files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
print("question:", q)
g16 = run(files, "bf16")
print("16-bit answer:", tok.decode(g16).replace("\n", " "))
q8 = os.path.join(work, "model-q8.safetensors")
run(files, "quantize", {"quantize_only": q8})
print(f"8-bit file: {os.path.getsize(q8) / 1e9:.2f} GB (16-bit was {sum(os.path.getsize(f) for f in files) / 1e9:.2f} GB)")
shutil.rmtree(os.path.dirname(os.path.dirname(os.path.realpath(files[0]))), ignore_errors=True)   # the snapshot's blobs
print("8-bit, plain kernel (no int8 dot-product instructions):")
g8s = run([q8], "int8slow", env={"LM_NO_Q8": "1"})
print("8-bit, int8 dot-product kernel (what the Fold uses):")
g8 = run([q8], "int8")
print("8-bit answer: ", tok.decode(g8).replace("\n", " "))
print("8-bit plain answer: ", tok.decode(g8s).replace("\n", " "))
same = 0
for a, b in zip(g16, g8):
    if a != b: break
    same += 1
print(f"first {same} of {GEN} words identical in 16-bit and 8-bit")
ok = len(g8) == GEN and same >= 8 and len(set(g8)) > 8
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
