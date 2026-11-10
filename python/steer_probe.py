"""Prototype of the app's concept dials (difference-of-means steering) and concept peek, on Qwen3-1.7B."""
import glob, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244*/"))[0]
tok = AutoTokenizer.from_pretrained(snap); m = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.float32).eval()
L = int(sys.argv[1]); NL = len(m.model.layers)
POS = {"pirate": ["Arr matey, hoist the sails and find the treasure!", "Ahoy, ye scurvy dogs, to the ship!", "Shiver me timbers, the captain wants his rum!", "Yo ho ho, we sail the seven seas for gold, arr!"],
       "cheerful": ["What a wonderful, happy day! I love everything!", "Yay! This is so exciting and fun!", "I'm so glad and delighted, everything is great!", "Hooray, life is amazing and joyful!"]}
NEG = {"pirate": ["Please find the attached report for the meeting.", "The train leaves the station at nine.", "I bought some milk at the shop.", "The weather today is mild and cloudy."],
       "cheerful": ["What a terrible, sad day. I hate everything.", "Ugh. This is so boring and awful.", "I'm so upset and miserable, everything is bad.", "Sigh, life is hard and gloomy."]}
def mean_resid(sents):
    acc = []
    for s in sents:
        ids = tok(s, return_tensors="pt").input_ids
        with torch.no_grad(): hs = m(ids, output_hidden_states=True).hidden_states[L + 1][0]  # after layer L
        acc.append(hs[1:].mean(0))  # skip the first token (attention-sink outlier)
    return torch.stack(acc).mean(0)
vecs = {c: mean_resid(POS[c]) - mean_resid(NEG[c]) for c in POS}
prompt = tok.apply_chat_template([{"role": "user", "content": "Tell me about your morning."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(prompt, return_tensors="pt").input_ids
def gen(vec, a):
    h = m.model.layers[L].register_forward_hook(lambda mod, i, o: (o[0] + a * vec,) + tuple(o[1:]) if isinstance(o, tuple) else o + a * vec)
    try:
        torch.manual_seed(0)
        with torch.no_grad(): out = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=28, do_sample=False)
    finally: h.remove()
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")
print(f"layer {L}/{NL}, |vec| pirate {vecs['pirate'].norm():.1f} cheerful {vecs['cheerful'].norm():.1f}")
print("base     :", gen(vecs["pirate"], 0.0)); import builtins; builtins.TYP = None
for c in ["pirate", "cheerful"]:
    for a in [float(x) for x in sys.argv[2:]]:
        print(f"{c} x{a:<4}:", gen(vecs[c], a))
