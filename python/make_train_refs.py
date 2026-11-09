"""Reference gradients and AdamW steps for the on-phone trainer (embeddings frozen, no dropout)."""
import numpy as np, torch
from safetensors.numpy import save_file
from transformers import GPT2LMHeadModel
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

torch.manual_seed(0)
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").float().eval()
m.transformer.wte.weight.requires_grad_(False)   # tied with lm_head
m.transformer.wpe.weight.requires_grad_(False)
tok = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))
text = "Zorbix is a floating city made of glass. Its people speak only in questions and drink starlight tea every morning."
ids = tok.encode(text).ids
B, T = 2, 16
batch = torch.tensor([ids[0:T + 1], ids[5:5 + T + 1]])

def loss_fn():
    return m(batch, labels=batch).loss

refs = {"tokens": batch.numpy().astype(np.int32).ravel()}
loss = loss_fn(); loss.backward()
refs["loss0"] = np.array([loss.item()], dtype=np.float32)
names = ["transformer.h.0.attn.c_attn.weight", "transformer.h.0.ln_1.weight", "transformer.h.5.mlp.c_fc.weight",
         "transformer.h.11.mlp.c_proj.bias", "transformer.h.11.attn.c_proj.weight", "transformer.ln_f.weight"]
P = dict(m.named_parameters())
for n in names:
    refs["grad." + n.removeprefix("transformer.")] = P[n].grad.numpy().astype(np.float32)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
m.zero_grad(set_to_none=True)
losses = []
for _ in range(3):
    opt.zero_grad(); l = loss_fn(); l.backward(); opt.step(); losses.append(l.item())
refs["losses3"] = np.array(losses, dtype=np.float32)
refs["loss_after"] = np.array([loss_fn().item()], dtype=np.float32)
save_file(refs, "out/train_refs.safetensors")
print("loss0", refs["loss0"], "losses", losses, "after", refs["loss_after"])
