"""Two tiny character-level language models, same size, same data, same training:
a standard attention transformer, and a Grassmann model in the style of "Attention Is Not What You Need" (arXiv 2512.19428).

The paper pairs each token with tokens to its right (t + delta), which a next-token model can't see. Here every pair is
(z_{t-delta}, z_t): the same Plücker features, looking back instead of forward, so the model stays causal.

Writes <out>/duel.bin (both models' weights, float16) and <out>/duel.json (config, vocabulary, loss curves, readability
measurements, neuron labels, and reference outputs the app's own code is checked against).

python python/duel/train.py <out_dir> [--steps N]
"""
import argparse, json, math, os, re, struct, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--text", default="")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ---------------------------------------------------------------- data: TinyStories (short children's stories), characters
if args.text:
    raw = open(args.text, encoding="utf-8").read()
else:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("roneneldan/TinyStories", "TinyStoriesV2-GPT4-valid.txt", repo_type="dataset")
    raw = open(p, encoding="utf-8").read()
for a, b in [("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("—", "-"), ("–", "-"), ("…", "..."),
             ("<|endoftext|>", "\n\n"), ("\r", "")]:
    raw = raw.replace(a, b)
raw = re.sub(r"\n{3,}", "\n\n", raw)
counts = {}
for ch in raw: counts[ch] = counts.get(ch, 0) + 1
UNK = "·"  # shown for any rare character
chars = sorted(c for c, n in counts.items() if n >= 200 and (c == "\n" or 32 <= ord(c) < 127))
vocab = chars + [UNK]
V = len(vocab)
idx = {c: i for i, c in enumerate(vocab)}
data = np.array([idx.get(c, V - 1) for c in raw], dtype=np.int64)
split = int(len(data) * 0.95)
train_d, val_d = data[:split], data[split:]
print(f"text {len(raw) / 1e6:.1f}M chars, vocab {V}, train {len(train_d)}, val {len(val_d)}")

T = 128       # context
D = 128       # width
L = 4         # layers
H = 4         # attention heads
FF_T = 512    # transformer feed-forward width
R = 16        # Grassmann: reduced dimension (paper: r = d/8)
OFFS = [1, 2, 4, 8, 16]
NP = R * (R - 1) // 2   # Plücker coordinates per pair

# ---------------------------------------------------------------- the two models
class Attn(nn.Module):
    def __init__(s, ff):
        super().__init__()
        s.ln1 = nn.LayerNorm(D); s.qkv = nn.Linear(D, 3 * D); s.proj = nn.Linear(D, D)
        s.ln2 = nn.LayerNorm(D); s.fc1 = nn.Linear(D, ff); s.fc2 = nn.Linear(ff, D)
    def forward(s, x, rec=None, knock=False):
        B, n, _ = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(D, -1)
        q, k, v = [t.view(B, n, H, D // H).transpose(1, 2) for t in (q, k, v)]
        att = (q @ k.transpose(-1, -2)) / math.sqrt(D // H)
        att = att.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, n, D)
        if not knock: x = x + s.proj(y)
        a = F.gelu(s.fc1(s.ln2(x)))
        if rec is not None: rec.append({"mlp": a, "att": att})
        return x + s.fc2(a)

class Grass(nn.Module):
    def __init__(s, ff):
        super().__init__()
        s.red = nn.Linear(D, R); s.plu = nn.Linear(NP, D); s.gate = nn.Linear(2 * D, D)
        s.ln1 = nn.LayerNorm(D); s.fc1 = nn.Linear(D, ff); s.fc2 = nn.Linear(ff, D); s.ln2 = nn.LayerNorm(D)
        iu = torch.triu_indices(R, R, 1); s.register_buffer("ii", iu[0], False); s.register_buffer("jj", iu[1], False)
    def forward(s, h, rec=None, knock=False):
        B, n, _ = h.shape
        z = s.red(h)
        gsum = torch.zeros_like(h); cnt = torch.zeros(n, 1)
        parts, pn = [], []
        for d in OFFS:
            if d >= n: parts.append(None); pn.append(None); continue
            a = z[:, :-d]; b = z[:, d:]                       # a = z_{t-d}, b = z_t, for t = d..n-1
            p = a[..., s.ii] * b[..., s.jj] - a[..., s.jj] * b[..., s.ii]
            nrm = p.norm(dim=-1, keepdim=True)
            g = s.plu(p / nrm.clamp_min(1e-6))
            gsum[:, d:] += g; cnt[d:] += 1
            parts.append(g); pn.append(nrm)
        g = gsum / cnt.clamp_min(1)
        al = torch.sigmoid(s.gate(torch.cat([h, g], -1)))
        if knock: al = torch.ones_like(al)
        hh = s.ln1(al * h + (1 - al) * g)
        a = F.gelu(s.fc1(hh))
        if rec is not None: rec.append({"mlp": a, "alpha": al, "parts": parts, "pnorm": pn, "cnt": cnt, "g": g})
        return s.ln2(hh + s.fc2(a))

class LM(nn.Module):
    def __init__(s, kind, ff):
        super().__init__()
        s.kind = kind
        s.tok = nn.Embedding(V, D); s.pos = nn.Embedding(T, D)
        s.blocks = nn.ModuleList([(Attn if kind == "attention" else Grass)(ff) for _ in range(L)])
        s.lnf = nn.LayerNorm(D)
        s.apply(s._init)
    def _init(s, m):
        if isinstance(m, nn.Linear): nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding): nn.init.normal_(m.weight, std=0.02)
    def forward(s, x, rec=None, knock=-1):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1]))
        for i, b in enumerate(s.blocks): h = b(h, rec, knock == i)
        return s.lnf(h) @ s.tok.weight.T   # output tied to the input embedding

def nparams(m): return sum(p.numel() for p in m.parameters())
# Same size: widen the Grassmann model's feed-forward until its parameter count matches the transformer's.
base = nparams(LM("attention", FF_T))
FF_G = min(range(FF_T, 2 * FF_T, 8), key=lambda f: abs(nparams(LM("grassmann", f)) - base))
print(f"attention {base:,} params (ff {FF_T}); grassmann {nparams(LM('grassmann', FF_G)):,} params (ff {FF_G})")

# ---------------------------------------------------------------- training: identical batches, schedule and seed for both
BATCH, LR, WARM = 32, 2e-3, 200
def batches(seed):
    g = np.random.default_rng(seed)
    while True:
        ix = g.integers(0, len(train_d) - T - 1, BATCH)
        yield (torch.from_numpy(np.stack([train_d[i:i + T] for i in ix])), torch.from_numpy(np.stack([train_d[i + 1:i + T + 1] for i in ix])))
vg = np.random.default_rng(7)
val_ix = vg.integers(0, len(val_d) - T - 1, 48)
VX = torch.from_numpy(np.stack([val_d[i:i + T] for i in val_ix])); VY = torch.from_numpy(np.stack([val_d[i + 1:i + T + 1] for i in val_ix]))

@torch.no_grad()
def val_loss(m, knock=-1):
    m.eval(); out = F.cross_entropy(m(VX, knock=knock).reshape(-1, V), VY.reshape(-1)).item(); m.train(); return out

def train(kind, ff):
    torch.manual_seed(1234)
    m = LM(kind, ff)
    decay = [p for n, p in m.named_parameters() if p.dim() >= 2]; other = [p for n, p in m.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.99))
    it = batches(99)
    curve, vcurve, ema, t0 = [], [], None, time.time()
    for step in range(1, args.steps + 1):
        lr = LR * (step / WARM if step < WARM else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - WARM) / max(1, args.steps - WARM))))
        for gr in opt.param_groups: gr["lr"] = lr
        x, y = next(it)
        loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item()
        if step % 20 == 0 or step == 1: curve.append([step, round(ema, 4)])
        if step % 200 == 0 or step == args.steps:
            v = val_loss(m); vcurve.append([step, round(v, 4)])
            print(f"{kind} step {step} train {ema:.3f} val {v:.3f} ({(time.time() - t0) / step * 1000:.0f} ms/step)", flush=True)
    return m, curve, vcurve, (time.time() - t0) / args.steps

models = {}
for kind, ff in (("attention", FF_T), ("grassmann", FF_G)):
    m, curve, vcurve, sps = train(kind, ff)
    models[kind] = {"m": m, "ff": ff, "curve": curve, "val": vcurve, "ms_per_step": round(sps * 1000, 1)}
    # round-trip through float16 now, so every measurement below is of the exact weights the app runs
    with torch.no_grad():
        for p in m.parameters(): p.copy_(p.half().float())
    m.eval()

# ---------------------------------------------------------------- readability measurements (same text, same rules, both models)
N_WIN = 160
wi = np.random.default_rng(11).integers(0, len(val_d) - T - 1, N_WIN)
WX = torch.from_numpy(np.stack([val_d[i:i + T] for i in wi]))
txt = [[vocab[c] for c in row] for row in WX.tolist()]

def feats():
    """Simple, nameable facts about each position, using only the text up to and including it."""
    names, cols = [], []
    flat = [c for row in txt for c in row]
    prev = [row[i - 1] if i else "" for row in txt for i in range(len(row))]
    prev2 = [row[i - 2] if i > 1 else "" for row in txt for i in range(len(row))]
    def add(n, v): names.append(n); cols.append(np.array(v, dtype=bool))
    for c in vocab:
        if sum(1 for x in flat if x == c) >= 20: add(f"the letter {c!r}" if c.isalpha() else f"{c!r}", [x == c for x in flat])
    for c in " .,'\"\nastheo":
        add(f"right after {c!r}", [x == c for x in prev])
    add("a space", [x == " " for x in flat])
    add("a vowel", [x in "aeiouAEIOU" for x in flat])
    add("a consonant", [x.isalpha() and x not in "aeiouAEIOU" for x in flat])
    add("a capital letter", [x.isupper() for x in flat])
    add("punctuation", [x in ".,!?;:'\"-" for x in flat])
    add("end of a sentence", [x in ".!?" for x in flat])
    add("first letter of a word", [x.isalpha() and (p in " \n\"'" or p == "") for x, p in zip(flat, prev)])
    add("second letter of a word", [x.isalpha() and p.isalpha() and (q in " \n\"'" or q == "") for x, p, q in zip(flat, prev, prev2)])
    ss = []
    for row in txt:
        last = "."
        for c in row:
            ss.append(c.isalpha() and last in ".!?\n")
            if c not in " \"'": last = c
    add("first letter of a sentence", ss)
    inq = []
    for row in txt:
        o = False
        for c in row:
            if c == '"': o = not o
            inq.append(o)
    add("inside a quote", inq)
    wl = []
    for row in txt:
        n = 0
        for c in row:
            n = n + 1 if c.isalpha() else 0
            wl.append(n)
    wl = np.array(wl)
    add("deep in a long word (4th letter on)", wl >= 4)
    return names, np.stack(cols, 1)

FNAMES, FM = feats()
base_rate = FM.mean(0)

def neuron_report(acts):
    """acts: positions x neurons. A neuron is readable when one simple fact explains almost all its strongest firings."""
    n_pos, n_neu = acts.shape
    k = max(32, n_pos // 200)
    out, labels = [], []
    for j in range(n_neu):
        a = acts[:, j]
        if a.max() < 0.25: labels.append(None); out.append(None); continue   # never really fires
        top = np.argpartition(-a, k)[:k]
        prec = FM[top].mean(0)
        lift = prec / np.maximum(base_rate, 1e-6)
        f = int(np.argmax(prec * (lift > 2)))
        out.append(float(prec[f])); labels.append([FNAMES[f], round(float(prec[f]), 2)])
    alive = [p for p in out if p is not None]
    return {"alive": len(alive), "total": n_neu, "readable": sum(1 for p in alive if p >= 0.9),
            "mean_best_match": round(float(np.mean(alive)) if alive else 0, 3)}, labels

@torch.no_grad()
def measure(kind):
    m = models[kind]["m"]
    rec = []
    logits = m(WX, rec)
    res = {"layers": []}
    all_labels = []
    for li, r in enumerate(rec):
        acts = r["mlp"].reshape(-1, r["mlp"].shape[-1]).numpy()
        rep, labels = neuron_report(acts)
        all_labels.append(labels)
        mx = np.maximum(acts.max(0, keepdims=True), 1e-6)
        rep["active_share"] = round(float(((acts / mx) > 0.25).mean()), 3)   # share of neurons lit for a typical letter
        if kind == "attention":
            att = r["att"]  # B,H,n,n
            heads = []
            for hd in range(H):
                A = att[:, hd]                                            # B,n,n
                ent = -(A.clamp_min(1e-9).log2() * A).sum(-1)[:, 8:].mean().item()
                arg = A.argmax(-1)[:, 8:]                                 # where each row looks hardest
                off = (torch.arange(T)[8:] - arg)
                vals, cnts = torch.unique(off, return_counts=True)
                best = int(vals[cnts.argmax()]); share = cnts.max().item() / off.numel()
                heads.append({"entropy_bits": round(ent, 2), "top_offset": best, "top_offset_share": round(share, 2),
                              "peak": round(A.max(-1).values[:, 8:].mean().item(), 2)})
            rep["heads"] = heads
        else:
            al = r["alpha"]
            rep["keep"] = round(al.mean().item(), 3)   # how much of each position's own state passes the gate
            sh = []
            for d, g in zip(OFFS, r["parts"]):
                sh.append(round(((1 - al[:, d:]) * g / r["cnt"][d:]).norm(dim=-1).mean().item(), 3) if g is not None else 0)
            tot = sum(sh) or 1
            rep["offset_share"] = {str(d): round(s / tot, 3) for d, s in zip(OFFS, sh)}
        res["layers"].append(rep)
    res["readable_neurons"] = sum(l["readable"] for l in res["layers"])
    res["alive_neurons"] = sum(l["alive"] for l in res["layers"])
    res["val_loss"] = round(val_loss(m), 4)
    res["bits_per_char"] = round(res["val_loss"] / math.log(2), 3)
    res["knockout_loss"] = [round(val_loss(m, knock=i) - res["val_loss"], 4) for i in range(L)]
    return res, all_labels

report = {}
labels = {}
for kind in models:
    report[kind], labels[kind] = measure(kind)
    r = report[kind]
    print(f"\n{kind}: val loss {r['val_loss']} ({r['bits_per_char']} bits/char), readable neurons {r['readable_neurons']}/{r['alive_neurons']} alive")
    for i, l in enumerate(r["layers"]):
        print(f"  layer {i + 1}: readable {l['readable']}/{l['alive']} (mean best match {l['mean_best_match']}), lit per letter {l['active_share']}, "
              + (f"heads {l['heads']}" if kind == "attention" else f"keep {l['keep']}, offsets {l['offset_share']}"))
    print("  knock out each layer's mixing, loss rises by", r["knockout_loss"])

# ---------------------------------------------------------------- export
# Tensor order and names are what the app reads (DuelModel.kt, duel-core.js).
def tensors(kind):
    m = models[kind]["m"]; out = [("tok", m.tok.weight), ("pos", m.pos.weight)]
    for i, b in enumerate(m.blocks):
        for n, p in b.named_parameters(): out.append((f"b{i}.{n}", p))
    out += [("lnf.weight", m.lnf.weight), ("lnf.bias", m.lnf.bias)]
    return [(f"{kind}.{n}", p.detach().numpy().astype(np.float16)) for n, p in out]

index, blob, off = [], bytearray(), 0
for kind in models:
    for n, a in tensors(kind):
        b = a.tobytes(); index.append({"name": n, "shape": list(a.shape), "offset": off}); blob += b; off += len(b)
head = json.dumps(index).encode()
with open(os.path.join(args.out, "duel.bin"), "wb") as f:
    f.write(b"DUEL"); f.write(struct.pack("<I", len(head))); f.write(head); f.write(blob)

# Reference outputs for the app's checks: the last position's logits and a few readouts for a fixed prompt.
PROMPT = "Once upon a time, there was a little"
ref = {}
with torch.no_grad():
    x = torch.tensor([[idx.get(c, V - 1) for c in PROMPT]])
    for kind in models:
        rec = []
        lg = models[kind]["m"](x, rec)[0, -1]
        e = {"logits": [round(v, 4) for v in lg.tolist()], "mlp_last_l0": [round(v, 4) for v in rec[0]["mlp"][0, -1, :16].tolist()]}
        if kind == "attention": e["att_last_l0_h0"] = [round(v, 4) for v in rec[0]["att"][0, 0, -1].tolist()]
        else: e["alpha_last_l0"] = [round(v, 4) for v in rec[0]["alpha"][0, -1, :16].tolist()]
        ref[kind] = e

meta = {
    "about": "Two tiny character models, same size, same text (TinyStories), same training. The Grassmann model follows arXiv 2512.19428, "
             "but pairs each letter with earlier letters (the paper pairs with later ones, which a next-letter model can't see).",
    "vocab": vocab, "T": T, "D": D, "L": L, "H": H, "R": R, "offsets": OFFS, "steps": args.steps, "batch": BATCH,
    "data": "TinyStoriesV2-GPT4-valid.txt (" + f"{len(raw) / 1e6:.1f}M characters" + ", 95% train / 5% held out)",
    "models": {k: {"params": nparams(v["m"]), "ff": v["ff"], "curve": v["curve"], "val": v["val"], "ms_per_step": v["ms_per_step"]} for k, v in models.items()},
    "report": report, "labels": labels, "ref_prompt": PROMPT, "ref": ref,
}
json.dump(meta, open(os.path.join(args.out, "duel.json"), "w"), separators=(",", ":"))
print("\nwrote", os.path.getsize(os.path.join(args.out, "duel.bin")), "bytes of weights and", os.path.getsize(os.path.join(args.out, "duel.json")), "bytes of results")
