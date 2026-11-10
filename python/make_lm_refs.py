"""Reference data for the general LM engine (lm.cpp): inference + LoRA training, from transformers + PEFT (float32)."""
import glob, json, os, sys, numpy as np, torch
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

repo, out, T_train = sys.argv[1], sys.argv[2], int(sys.argv[3])
snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo.replace('/', '--')}/snapshots/*/"))[0]
cfg = json.load(open(snap + "config.json"))
rs = cfg.get("rope_scaling") or {}
rtype = 1 if rs.get("rope_type", rs.get("type")) == "llama3" else 0
cvec = [cfg.get("rope_theta", 10000.0), cfg.get("rms_norm_eps", 1e-6), rtype, rs.get("factor", 1.0), rs.get("low_freq_factor", 1.0),
        rs.get("high_freq_factor", 4.0), rs.get("original_max_position_embeddings", 8192), cfg["num_attention_heads"], cfg.get("head_dim") or 0]
tok = AutoTokenizer.from_pretrained(snap)
m = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.float32).eval()
refs = {"cfg": np.array(cvec, dtype=np.float32)}
msgs = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
with torch.no_grad():
    refs["inf.logits_last"] = m(ids).logits[0, -1].numpy().astype(np.float32)
    refs["inf.greedy"] = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=8, do_sample=False)[0, ids.shape[1]:].numpy().astype(np.int32)
refs["inf.tokens"] = ids[0].numpy().astype(np.int32)
print(repo, "->", repr(tok.decode(refs["inf.greedy"])))

# ---- LoRA training reference ----
torch.manual_seed(0)
targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
r, alpha = 4, 8
pm = get_peft_model(m, LoraConfig(r=r, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0, bias="none"))
mods = dict(pm.named_modules())
nl = cfg["num_hidden_layers"]
def mod(l, t):
    part = "self_attn" if t in targets[:4] else "mlp"
    return mods[f"base_model.model.model.layers.{l}.{part}.{t}"]
g = torch.Generator().manual_seed(1)
for l in range(nl):
    for t in targets:
        md = mod(l, t)
        with torch.no_grad():
            md.lora_A["default"].weight.copy_(torch.randn(md.lora_A["default"].weight.shape, generator=g) * 0.05)
            md.lora_B["default"].weight.copy_(torch.randn(md.lora_B["default"].weight.shape, generator=g) * 0.05)
def packed(kind, grad=False):
    parts = []
    for l in range(nl):
        for t in targets:
            w = getattr(mod(l, t), "lora_" + kind)["default"].weight
            parts.append((w.grad if grad else w).detach().numpy().ravel())
    return np.concatenate(parts).astype(np.float32)
text = "The quick brown fox jumps over the lazy dog. Zorbix is a floating city made of glass and its people drink starlight tea."
x = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :T_train]
labels = x.clone(); labels[:, :4] = -100
refs["train.tokens"] = x[0].numpy().astype(np.int32)
tg = np.full(x.shape[1], -1, dtype=np.int32); tg[:-1] = labels[0, 1:].numpy()
refs["train.targets"] = tg
refs["train.A"], refs["train.B"] = packed("A"), packed("B")
pm.train()
loss = pm(input_ids=x, labels=labels).loss
loss.backward()
refs["train.loss0"] = np.array([loss.item()], dtype=np.float32)
refs["train.gA"], refs["train.gB"] = packed("A", True), packed("B", True)
opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-3, eps=1e-8, weight_decay=0.0)
pm.zero_grad()
ls = []
for _ in range(2):
    opt.zero_grad(); l_ = pm(input_ids=x, labels=labels).loss; l_.backward(); opt.step(); ls.append(l_.item())
with torch.no_grad(): ls.append(pm(input_ids=x, labels=labels).loss.item())
refs["train.losses"] = np.array(ls, dtype=np.float32)
save_file(refs, out)
print("train T", x.shape[1], "loss0", loss.item(), "losses", ls)
