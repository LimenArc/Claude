"""Prototype of the app's 'peek inside' (concept probes) and 'obsession' dial, using assets/concepts.json, on Qwen3-1.7B."""
import glob, json, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
C = json.load(open("../android/app/src/main/assets/concepts.json"))
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244*/"))[0]
tok = AutoTokenizer.from_pretrained(snap); m = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32).eval()
NL = len(m.model.layers); LP = NL // 2; LS = round(NL * 0.32)
def resid(text, L):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad(): return m(ids, output_hidden_states=True).hidden_states[L + 1][0][1:]   # skip first token
def mean_of(sents, L): return torch.cat([resid(s, L) for s in sents]).mean(0)
mu0 = mean_of(C["neutral"], LP)
probes = []
for c in C["peek"]:
    d = mean_of(c["examples"], LP) - mu0; u = d / d.norm()
    pos = torch.cat([resid(s, LP) for s in c["examples"]]) @ u; neu = torch.cat([resid(s, LP) for s in C["neutral"]]) @ u
    probes.append((c, u, neu.mean().item(), pos.mean().item()))
def peek(text):
    ids = tok(text).input_ids; R = resid(text, LP)
    out = []
    for i, r in enumerate(R):
        best = max(((c["label"], ((r @ u).item() - n) / (p - n)) for c, u, n, p in probes), key=lambda x: x[1])
        out.append(f"{tok.decode([ids[i+1]])}[{best[0] if best[1] > 0.6 else '-'}]")
    return " ".join(out)
for t in ["I had a big bowl of ramen and dumplings for lunch.", "My cat sleeps on the sofa all day.", "Oh wonderful, my flight got cancelled again. Just perfect.",
          "The stock market crashed and I lost my savings.", "Our team won the cup after extra time."]:
    print(peek(t))
# obsession dial
X = "the Golden Gate Bridge"
pos = [t.replace("{X}", X) for t in C["obsession_templates"]]; neg = [t.replace("{X}", C["obsession_neutral"]) for t in C["obsession_templates"]]
v = mean_of(pos, LS) - mean_of(neg, LS)
prompt = tok.apply_chat_template([{"role": "user", "content": "What's your favorite food?"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(prompt, return_tensors="pt").input_ids
for a in [0.0, 2.0, 3.0, 4.0]:
    h = m.model.layers[LS].register_forward_hook(lambda mod, i, o: (o[0] + a * v,) + tuple(o[1:]) if isinstance(o, tuple) else o + a * v)
    with torch.no_grad(): out = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=30, do_sample=False)
    h.remove()
    print(f"bridge x{a}:", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).replace("\n", " "))
