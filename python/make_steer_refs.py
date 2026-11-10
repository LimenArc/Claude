"""Reference for engine steering + residual capture (Qwen3-1.7B): HF forward hooks vs lm.cpp."""
import glob, os, numpy as np, torch
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244*/"))[0]
tok = AutoTokenizer.from_pretrained(snap); m = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32).eval()
LS, LP = 9, 14
g = torch.Generator().manual_seed(3); v = torch.randn(2048, generator=g) * 1.5
p = tok.apply_chat_template([{"role": "user", "content": "Tell me about your morning."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(p, return_tensors="pt").input_ids
h = m.model.layers[LS].register_forward_hook(lambda mod, i, o: (o[0] + 2.0 * v,) + tuple(o[1:]) if isinstance(o, tuple) else o + 2.0 * v)
with torch.no_grad():
    hs = m(ids, output_hidden_states=True).hidden_states[LP + 1][0]
    out = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=10, do_sample=False)[0, ids.shape[1]:]
h.remove()
print("steered:", repr(tok.decode(out)))
save_file({"tokens": ids[0].numpy().astype(np.int32), "v": v.numpy(), "resid": hs.numpy(), "greedy": out.numpy().astype(np.int32),
           "cfg": np.array([1e6, 1e-6, 0, 1, 1, 4, 8192, 16, 128], dtype=np.float32)}, "out/steer_refs.safetensors")
