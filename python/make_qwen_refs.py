"""Reference logits + greedy continuation from the official Qwen3 implementation (float32)."""
import glob, os, numpy as np, torch
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244*/"))[0]
tok = AutoTokenizer.from_pretrained(snap)
m = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.float32).eval()
refs = {}
prompts = [tok.apply_chat_template([{"role": "user", "content": "What is 17 * 23?"}], tokenize=False, add_generation_prompt=True),
           "The capital of France is"]
for i, p in enumerate(prompts):
    ids = tok(p, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = m(ids).logits[0, -1].numpy()
        gen = m.generate(ids, max_new_tokens=12, do_sample=False)[0, ids.shape[1]:].numpy()
    refs[f"q{i}.tokens"] = ids[0].numpy().astype(np.int32)
    refs[f"q{i}.logits_last"] = logits.astype(np.float32)
    refs[f"q{i}.greedy"] = gen.astype(np.int32)
    print(i, repr(p[:60]), "->", repr(tok.decode(gen)), "| top1", tok.decode([int(logits.argmax())]))
save_file(refs, "python/out/qwen_refs.safetensors")
small = {k: v for k, v in refs.items()}
save_file(small, "android/app/src/main/assets/qwen_selftest.safetensors")
