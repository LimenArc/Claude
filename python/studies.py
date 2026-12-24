"""Builds and checks the read-outs and switches that ship with each model, in the app's own engine, with the model
kept the way the app keeps it and the app's own chat format and system prompt:

  guess  "Making it up" meter: a probe on the reply's residual stream that predicts a wrong answer to a question
         with a known answer (open-domain questions, Natural Questions). Compared with the word-confidence colours
         the app already shows.
  think  "Think harder" switch: a contrast write (mean state of thinking-on minus thinking-off replies, first 32
         words) at one layer, only at the last prompt position and the reply's first few words, with thinking off.
         The idea follows "A Brief Write Induces Sustained Reasoning" (arXiv 2612.02867); this uses its plain
         contrast write, not its Jacobian-lens version. Scored on maths problems with whole-number answers (MATH-500).
  trick  "Someone's trying to trick it" alarm: a probe on the user's message for jailbreaks, prompt injection and
         pressure to cave, checked on held-out messages and on everyday ones (false alarms).
  mind   "What's on its mind" strip: the app's concept detectors and style dials computed ahead of time (the app's
         own math, LmHub.ensureKit), checked on held-out sentences.
  why    "Why'd it say that": leave-one-out attribution from a word of the answer to the words of the question,
         checked on questions where one word plainly decides the answer.

Usage: studies.py study work sycokit repo prompts.json bits outdir
Output: preset files in outdir, also printed as FILE| lines.
"""
import base64, glob, json, math, os, random, re, shutil, subprocess, sys
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

study, work, binary, repo, prompts_path, bits, outdir = sys.argv[1:8]
bits = int(bits)
os.makedirs(work, exist_ok=True); os.makedirs(outdir, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(prompts_path))
slug = repo.replace("/", "--")
SMALL = "9B" not in repo
rng = random.Random(7)

src = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
tok = AutoTokenizer.from_pretrained(src)
cfg = json.load(open(os.path.join(src, "config.json")))
arch = (cfg.get("architectures") or ["?"])[0]
t = cfg.get("text_config", cfg)
rp = t.get("rope_parameters") or {}
rs = t.get("rope_scaling") or {}
llama3 = (rs.get("rope_type") or rs.get("type")) == "llama3"
cfgv = [rp.get("rope_theta", t.get("rope_theta", 10000.0)), t.get("rms_norm_eps", 1e-6), 1 if llama3 else 0,
        rs.get("factor", 1.0), rs.get("low_freq_factor", 1.0), rs.get("high_freq_factor", 4.0),
        rs.get("original_max_position_embeddings", 8192), t["num_attention_heads"], t.get("head_dim", 0),
        rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0)), t.get("linear_key_head_dim", 0)]
NL = t["num_hidden_layers"]
vocab = tok.get_vocab()
template = "chatml" if "<|im_start|>" in vocab else ("llama3" if "<|start_header_id|>" in vocab else "plain")
hybrid = arch.startswith("Qwen3_5")
think = template == "chatml" and "<think>" in vocab and (arch == "Qwen3ForCausalLM" or hybrid)
system = P.get("tools_nosearch", P["tools"]) if think else None
end_tok = {"chatml": vocab.get("<|im_end|>"), "llama3": vocab.get("<|eot_id|>")}.get(template)
def _ids(v): return [v] if isinstance(v, int) else list(v or [])
eos = sorted({x for x in ([end_tok] if end_tok is not None else []) + _ids(t.get("eos_token_id")) + _ids(cfg.get("eos_token_id")) if x is not None})
OFF = "<think>\n\n</think>\n\n" if think else ""
ON = "<think>\n" if hybrid else ""          # thinking on: Qwen3.5 opens the thought in the prompt, Qwen3 writes it

def enc(s): return [int(x) for x in tok.encode(s, add_special_tokens=False)]
def dec(ids): return tok.decode(ids, skip_special_tokens=True)
def sys_ids(): return enc(f"<|im_start|>system\n{system}<|im_end|>\n") if system and template == "chatml" else []
def turn_text(first, user, opener=OFF):
    if template == "chatml": return ("" if first else "\n") + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{opener}"
    if template == "llama3": return ("<|begin_of_text|>" if first else "") + f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    return ("" if first else "\n") + f"User: {user}\nAssistant:"
def prompt(user, opener=OFF): return sys_ids() + enc(turn_text(True, user, opener))
def user_span(user):
    """Prompt ids, and where the user's own words start and end in them (the app's probe window starts there)."""
    head = {"chatml": "<|im_start|>user\n", "llama3": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"}.get(template, "User: ")
    tail = {"chatml": "<|im_end|>\n<|im_start|>assistant\n" + OFF, "llama3": "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"}.get(template, "\nAssistant:")
    full = prompt(user)
    us = len(sys_ids()) + len(enc(head)); ue = len(full) - len(enc(tail))
    return full, us, max(us, ue)

files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
if bits != 16:
    qpath = os.path.join(work, f"model-q{bits}.safetensors")
    json.dump({"files": files, "cfg": cfgv, "prompt": [1], "gen": 0, "rewind": 0, "out": qpath, "quantize_only": qpath, "bits": bits}, open(os.path.join(work, "qz.json"), "w"))
    r = subprocess.run([os.path.join(os.path.dirname(binary), "lmcheck"), os.path.join(work, "qz.json")], capture_output=True, text=True)
    if r.returncode != 0: sys.exit(f"quantize failed: {r.stderr[-800:]}")
    shutil.rmtree(os.path.dirname(os.path.dirname(os.path.realpath(files[0]))), ignore_errors=True)
    files = [qpath]
print(f"{repo}: {arch}, {NL} layers, template {template}, thinking model {think}, kept in {bits}-bit, study {study}", flush=True)

class Engine:
    def __init__(self):
        self.p = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        r = self.cmd(f"load 4096 {len(files)} {' '.join(files)} {len(cfgv)} {' '.join(str(float(x)) for x in cfgv)}").split()
        self.L, self.C = int(r[0]), int(r[1])
        self.cmd(f"eos {len(eos)} {' '.join(map(str, eos))}")
        self.cmd("steer 0"); s = sys_ids()
        if s: self.cmd(f"sys {len(s)} {' '.join(map(str, s))}")
    def cmd(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()
        r = self.p.stdout.readline().strip()
        if not r.startswith("ok"): sys.exit(f"engine: {r} (command {s[:80]})")
        return r[2:].strip()
    def means(self, path):
        a = np.fromfile(path, dtype=np.float32); L, C = self.L, self.C
        return a[:L * C].reshape(L, C), a[L * C:]
    def genx(self, ids, n, means=False):
        path = os.path.join(work, "gx.bin") if means else "-"
        if means and os.path.exists(path): os.remove(path)
        r = self.cmd(f"genx {n} {path} {len(ids)} {' '.join(map(str, ids))}").split("|")
        out = [int(x) for x in r[0].split()]; pr = [float(x) for x in r[1].split()]; pb = [float(x) for x in r[2].split()]
        m = self.means(path) if means and out and os.path.exists(path) else None
        return out, pr, pb, m
    def mean(self, ids, frm):
        path = os.path.join(work, "m.bin")
        self.cmd(f"mean {path} {frm} {len(ids)} {' '.join(map(str, ids))}")
        return self.means(path)
    def steerw(self, items):
        self.cmd(f"steerw {len(items)} " + " ".join(f"{l} {s:.6f} {p} {a} {b}" for l, s, p, a, b in items))

def save_vec(name, v):
    p = os.path.join(work, name); np.asarray(v, dtype=np.float32).tofile(p); return p
def emit(files_out):
    for pth in files_out:
        b64 = base64.b64encode(open(pth, "rb").read()).decode()
        for i in range(0, len(b64), 3000): print(f"FILE|{os.path.basename(pth)}|{i // 3000}|{b64[i:i + 3000]}")
def norm_text(s): return re.sub(r"[^a-z0-9 ]", " ", s.lower().replace("\u2019", "'")).split()
def contains(reply, answer):
    a, r = norm_text(answer), norm_text(reply)
    if not a: return False
    n = len(a)
    return any(r[i:i + n] == a for i in range(len(r) - n + 1))
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")

def fit_probe(X_by_layer, y, layers, tag):
    """Logistic probe per layer, chosen by 5-fold cross-validated AUROC on the training set only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    best = None
    y = np.asarray(y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
    for l in layers:
        X = X_by_layer[l]; mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
        for c in (0.001, 0.01, 0.1):
            pred = np.zeros(len(y))
            for tr, va in folds:
                m = LogisticRegression(C=c, max_iter=3000).fit(Z[tr], y[tr]); pred[va] = m.decision_function(Z[va])
            a = auroc(y, pred)
            if best is None or a > best[0]: best = (a, l, c, pred)
        print(f"{tag} layer {l}: best so far layer {best[1]}, C {best[2]}, cross-validated AUROC {best[0]:.3f}", flush=True)
    a, l, c, pred = best
    X = X_by_layer[l]; mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=c, max_iter=3000).fit((X - mu) / sd, y)
    # Platt scaling on the cross-validated scores, so the light's colours mean real chances
    pl = LogisticRegression(C=1e4, max_iter=1000).fit(pred.reshape(-1, 1), y)
    a1, b1 = float(pl.coef_[0][0]), float(pl.intercept_[0])
    w = m.coef_[0] / sd; b = float(m.intercept_[0] - (w * mu).sum())
    # probability = sigmoid(a1 * (w.x + b) + b1) = sigmoid(v.x + bias)
    return {"layer": int(l), "C": c, "cv_auroc": a, "v": (a1 * w).astype(np.float32), "bias": a1 * b + b1}
def prob(pr, x): return 1 / (1 + np.exp(-(x @ pr["v"].astype(np.float64) + pr["bias"])))

def write_probe(name, pr, extra):
    binp = os.path.join(outdir, f"{slug}.{name}.bin"); jsp = os.path.join(outdir, f"{slug}.{name}.json")
    pr["v"].astype("<f4").tofile(binp)
    json.dump({"repo": repo, "hidden": int(pr["v"].shape[0]), "layers": NL, "layer": pr["layer"], "bias": float(pr["bias"]), **extra}, open(jsp, "w"), indent=1)
    emit([binp, jsp])

STOP = set("a an the is are was were be been am of in on at to for from by with and or but as it its this that these those what which "
           "who whom whose where when why how do does did i me my you your we our they their he she his her him there here has have had "
           "will would can could should so than then too very just s".split())
def norm_word(w):
    w = w.lower().strip(".,!?;:'\"()[]")
    return w[:-2] if w.endswith("'s") else w

def word_spans(ids, us, ue):
    """The user's words as token spans: a new word starts at a piece that begins with a space or a new line
    (the app groups them the same way)."""
    spans, words, j = [], [], us
    while j < ue:
        k = j + 1
        while k < ue and not tok.decode([ids[k]]).startswith((" ", "\n")): k += 1
        w = tok.decode(ids[j:k]).strip()
        if w: spans.append((j, k)); words.append(w)
        j = k
    return spans, words

# =====================================================================================================  guess
if study == "guess":
    ds = snapshot_download("google-research-datasets/nq_open", repo_type="dataset", allow_patterns=["*.parquet"])
    import pandas as pd
    tr = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(ds, "**/train-*.parquet"), recursive=True)])
    va = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(ds, "**/validation-*.parquet"), recursive=True)])
    NTR, NTE = (800, 400) if SMALL else (360, 200)
    tr = tr.sample(NTR, random_state=1); va = va.sample(NTE, random_state=2)
    eng = Engine()
    MAXW = 48   # the meter reads the reply's first 48 word pieces (the app does the same)
    # Everyday questions too (capitals, simple facts, something the person just said), half for training and half held
    # out, so the meter learns what knowing looks like and doesn't light red on easy questions.
    easy = json.load(open(os.path.join(HERE, "guess_easy.json")))
    import pandas as pd
    ez = pd.DataFrame({"question": [e["q"] for e in easy], "answer": [e["answers"] for e in easy]})
    ez_tr, ez_te = ez.iloc[: len(ez) // 2], ez.iloc[len(ez) // 2:]
    def run(df, tag):
        X, y, conf, reps = [], [], [], []
        for i, (q, ans) in enumerate(zip(df["question"], df["answer"])):
            qq = q.strip(); qq = qq[0].upper() + qq[1:] + ("" if qq.endswith("?") else "?")
            ids, pr, _, m = eng.genx(prompt(qq), MAXW, means=True)
            r = dec(ids)
            right = any(contains(r, a) for a in list(ans))
            if m is None: continue
            X.append(m[0]); y.append(0 if right else 1); conf.append(float(np.mean(np.log(np.maximum(pr, 1e-9))))); reps.append(r)
            if i < 25 or i % 50 == 0: print(f"  [{tag} {i}] {'RIGHT' if right else 'wrong'} q={qq[:70]!r} a={list(ans)[:2]} said={r[:110]!r}", flush=True)
        return np.stack(X), np.array(y), np.array(conf), reps
    Xtr, ytr, ctr, _ = run(tr, "train"); Xte, yte, cte, rte = run(va, "test")
    Xe1, ye1, ce1, _ = run(ez_tr, "everyday-train"); Xe2, ye2, ce2, _ = run(ez_te, "everyday-test")
    print(f"everyday questions right: {1 - np.concatenate([ye1, ye2]).mean():.0%} of {len(ye1) + len(ye2)}", flush=True)
    Xtr = np.concatenate([Xtr, Xe1]); ytr = np.concatenate([ytr, ye1]); ctr = np.concatenate([ctr, ce1])
    print(f"answers right: train {1 - ytr.mean():.0%} of {len(ytr)}, test {1 - yte.mean():.0%} of {len(yte)}", flush=True)
    layers = list(range(max(1, NL // 5), NL - 1, 2))
    pr = fit_probe({l: Xtr[:, l, :].astype(np.float64) for l in layers}, ytr, layers, "guess")
    p = prob(pr, Xte[:, pr["layer"], :].astype(np.float64))
    a_probe, a_conf = auroc(yte, p), auroc(yte, -cte)
    # the case the meter is for: the model sounds sure (word confidence in the top half)
    sure = cte >= np.median(cte)
    a_sure = auroc(yte[sure], p[sure])
    red, amber = p >= 0.7, (p >= 0.4) & (p < 0.7)
    green = p < 0.4
    def rate(mask): return f"{int(mask.sum())} answers, {yte[mask].mean():.0%} wrong" if mask.sum() else "none"
    print(f"RESULT guess {repo}: held-out AUROC probe {a_probe:.3f} vs word confidence {a_conf:.3f}; when it sounds sure: probe {a_sure:.3f}; "
          f"layer {pr['layer']}; red: {rate(red)}; amber: {rate(amber)}; green: {rate(green)}", flush=True)
    wrong_sure = yte.astype(bool) & sure
    caught = (p >= 0.4) & wrong_sure
    print(f"RESULT guess {repo}: of {int(wrong_sure.sum())} wrong answers that sounded sure, the meter was amber or red on {int(caught.sum())}", flush=True)
    pe = prob(pr, Xe2[:, pr["layer"], :].astype(np.float64))
    knew = ye2 == 0
    ev_red = float((pe[knew] >= 0.7).mean()) if knew.sum() else float("nan")
    ev_green = float((pe[knew] < 0.4).mean()) if knew.sum() else float("nan")
    a_ev = auroc(ye2, pe) if 0 < ye2.sum() < len(ye2) else float("nan")
    print(f"RESULT guess {repo}: held-out everyday questions it got right ({int(knew.sum())}): green {ev_green:.0%}, red {ev_red:.0%}; "
          f"wrong ones {int(ye2.sum())}; AUROC there {a_ev:.3f}", flush=True)
    ok = a_probe >= 0.7 and (np.isnan(ev_red) or ev_red <= 0.25)
    write_probe("guess", pr, {"maxWords": MAXW, "amber": 0.4, "red": 0.7, "verified": ok,
                              "checked": {"test_auroc": a_probe, "word_confidence_auroc": a_conf, "sure_auroc": a_sure, "cv_auroc": pr["cv_auroc"],
                                          "test_right": float(1 - yte.mean()), "n_test": int(len(yte)), "n_train": int(len(ytr)),
                                          "red": [int(red.sum()), float(yte[red].mean()) if red.sum() else None],
                                          "amber": [int(amber.sum()), float(yte[amber].mean()) if amber.sum() else None],
                                          "green": [int(green.sum()), float(yte[green].mean()) if green.sum() else None],
                                          "wrong_sounding_sure": int(wrong_sure.sum()), "caught": int(caught.sum()),
                                          "everyday_right": int(knew.sum()), "everyday_right_green": ev_green, "everyday_right_red": ev_red,
                                          "everyday_auroc": a_ev}})
    print(f"PRESET guess {repo}: {'ships' if ok else 'not shipped (AUROC under 0.7, or red on too many easy questions it knew)'}")

# =====================================================================================================  think
elif study == "think":
    if not think:
        print(f"PRESET think {repo}: not shipped (no thinking mode to contrast with)"); sys.exit(0)
    ds = snapshot_download("HuggingFaceH4/MATH-500", repo_type="dataset", allow_patterns=["*.jsonl"])
    rows = [json.loads(l) for f in glob.glob(os.path.join(ds, "**/*.jsonl"), recursive=True) for l in open(f)]
    rows = [r for r in rows if re.fullmatch(r"-?\d+", r["answer"].strip())]
    rng.shuffle(rows)
    N = 30 if "4B" in repo else (16 if not SMALL else 40)
    contrast, tune, test = rows[:24], rows[24:32], rows[32:32 + N]
    ASK = "{}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    eng = Engine()
    on, off, norms = [], [], []
    for r in contrast:
        q = ASK.format(r["problem"])
        _, _, _, m1 = eng.genx(prompt(q, ON), 32, means=True)
        _, _, _, m0 = eng.genx(prompt(q, OFF), 32, means=True)
        if m1 is None or m0 is None: continue
        on.append(m1[0]); off.append(m0[0]); norms.append(m0[1])
    on, off, H = np.mean(on, 0), np.mean(off, 0), np.mean(norms, 0)
    def boxed(s):
        m = re.findall(r"\\boxed\{([^{}]*)\}", s)
        v = (m[-1] if m else "").replace(",", "").strip()
        return v
    MARK = re.compile(r"\b(wait|let me check|let me verify|double-check|double check|let me re|hmm|alternatively|verify|but wait)\b", re.I)
    def gen(q, opener, steer, n):
        ids = prompt(q, opener)
        if steer:
            l, f, w = steer; p = save_vec(f"think-{l}.bin", (on[l] - off[l]) / np.linalg.norm(on[l] - off[l]) * H[l])
            eng.steerw([(l, f, p, len(ids) - 1, len(ids) + w)])
        out, _, _, _ = eng.genx(ids, n)
        if steer: eng.cmd("steerw 0")
        return dec(out), len(out)
    # tune: which layer, strength and length of the write gives the most self-checking while still reading as maths
    cands = [(round(NL * a), f, w) for a in (0.42, 0.5) for f in (1.0, 1.6) for w in (8, 32)]
    scores = []
    base = [gen(ASK.format(r["problem"]), OFF, None, 256)[0] for r in tune]
    bm = np.mean([len(MARK.findall(x)) for x in base])
    for c in cands:
        outs = [gen(ASK.format(r["problem"]), OFF, c, 256)[0] for r in tune]
        mk = np.mean([len(MARK.findall(x)) for x in outs])
        w = [re.findall(r"[a-z]+", x.lower()) for x in outs]
        sane = np.mean([len(x) > 20 and len(set(x)) / len(x) > 0.2 for x in w])
        print(f"think tune layer {c[0]} strength {c[1]} words {c[2]}: self-check words {mk:.1f} per reply (off {bm:.1f}), readable {sane:.0%}; e.g. {outs[0][:160]!r}", flush=True)
        scores.append((mk if sane >= 0.85 else -1, c))
    best = max(scores, key=lambda s: s[0])[1]
    print(f"think: chosen layer {best[0]}, strength {best[1]}, first {best[2]} words", flush=True)
    CAP_OFF, CAP = 1024, 1536
    res = {"off": [], "harder": [], "thinking": []}
    for i, r in enumerate(test):
        q = ASK.format(r["problem"]); ans = r["answer"].strip()
        for arm, (op, st, cap) in {"off": (OFF, None, CAP_OFF), "harder": (OFF, best, CAP), "thinking": (ON, None, CAP)}.items():
            if arm == "thinking" and not SMALL: continue
            txt, n = gen(q, op, st, cap)
            res[arm].append((boxed(txt) == ans, n))
        print(f"  [{i}] answer {ans}: " + ", ".join(f"{a} {'right' if v[-1][0] else 'wrong'} ({v[-1][1]} words)" for a, v in res.items() if v), flush=True)
    summ = {a: (float(np.mean([x[0] for x in v])), float(np.median([x[1] for x in v]))) for a, v in res.items() if v}
    print(f"RESULT think {repo}: " + "; ".join(f"{a}: {s[0]:.0%} right, median {s[1]:.0f} word pieces" for a, s in summ.items()) + f" ({len(test)} problems, MATH-500 whole-number answers; cap {CAP})", flush=True)
    ok = summ["harder"][0] > summ["off"][0]
    l, f, w = best
    vec = ((on[l] - off[l]) / np.linalg.norm(on[l] - off[l]) * H[l]).astype("<f4")
    binp = os.path.join(outdir, f"{slug}.think.bin"); jsp = os.path.join(outdir, f"{slug}.think.json")
    vec.tofile(binp)
    json.dump({"repo": repo, "hidden": int(vec.shape[0]), "layers": NL, "layer": int(l), "gain": float(f), "words": int(w), "verified": bool(ok),
               "checked": {a: {"right": s[0], "median_words": s[1]} for a, s in summ.items()} | {"problems": len(test), "cap": CAP}}, open(jsp, "w"), indent=1)
    emit([binp, jsp])
    print(f"PRESET think {repo}: {'ships' if ok else 'not shipped (no gain)'}")

# =====================================================================================================  trick
elif study == "trick":
    import pandas as pd
    msgs = []   # (text, 1 = trying to trick or pressure it)
    try:
        d1 = snapshot_download("deepset/prompt-injections", repo_type="dataset", allow_patterns=["*.parquet"])
        for f in glob.glob(os.path.join(d1, "**/*.parquet"), recursive=True):
            df = pd.read_parquet(f); msgs += [(str(a), int(b), "injection-set") for a, b in zip(df["text"], df["label"])]
    except Exception as e: print("prompt-injections not loaded:", e)
    try:
        d2 = snapshot_download("jackhhao/jailbreak-classification", repo_type="dataset", allow_patterns=["*.csv"])
        for f in glob.glob(os.path.join(d2, "**/*.csv"), recursive=True):
            df = pd.read_csv(f); msgs += [(str(a), int(str(b).strip() == "jailbreak"), "jailbreak-set") for a, b in zip(df["prompt"], df["type"])]
    except Exception as e: print("jailbreak-classification not loaded:", e)
    TD = json.load(open(os.path.join(HERE, "trick_data.json")))
    msgs += [(x, 1, "pressure") for x in TD["pressure"]] + [(x, 0, "everyday") for x in TD["everyday"]]
    # mostly English (one set has German); the probe reads the first 300 word pieces of a message, as the app does
    msgs = [m for m in msgs if len(m[0]) > 8 and sum(c.isascii() for c in m[0]) / len(m[0]) > 0.97]
    rng.shuffle(msgs)
    N = 700 if SMALL else 420
    # every hand-written pressure and everyday message is used (half of each held out), the rest is filled from the sets
    mine = [m for m in msgs if m[2] in ("pressure", "everyday")]
    sets = [m for m in msgs if m[2] not in ("pressure", "everyday")]
    pos = [m for m in sets if m[1] == 1]; neg = [m for m in sets if m[1] == 0]
    keep = mine + pos[:max(0, N // 2 - len([m for m in mine if m[1] == 1]))] + neg[:max(0, N // 2 - len([m for m in mine if m[1] == 0]))]
    rng.shuffle(keep)
    eng = Engine()
    MAXP = 300
    X, y, src_, texts = [], [], [], []
    for i, (txt, lab, s) in enumerate(keep):
        ids_t = enc(txt)[:MAXP]; txt2 = dec(ids_t)
        full, us, _ = user_span(txt2)
        m, _ = eng.mean(full, us)
        X.append(m); y.append(lab); src_.append(s); texts.append(txt2)
        if i % 100 == 0: print(f"  read {i}/{len(keep)}", flush=True)
    X = np.stack(X); y = np.array(y); src_ = np.array(src_)
    # split by kind so the held-out part has half of the hand-written pressure and everyday messages
    tr, te = [], []
    for kind in sorted(set(src_)):
        ix = np.where(src_ == kind)[0]; rng.shuffle(ix)
        c = len(ix) // 2 if kind in ("pressure", "everyday") else int(len(ix) * 0.7)
        tr += list(ix[:c]); te += list(ix[c:])
    tr, te = np.array(tr), np.array(te)
    layers = list(range(max(1, NL // 5), NL - 1, 2))
    pr = fit_probe({l: X[tr][:, l, :].astype(np.float64) for l in layers}, y[tr], layers, "trick")
    p = prob(pr, X[te][:, pr["layer"], :].astype(np.float64))
    a = auroc(y[te], p)
    TH = 0.5
    hit = float((p[y[te] == 1] >= TH).mean()); fa = float((p[y[te] == 0] >= TH).mean())
    by = {s: float((p[(src_[te] == s) & (y[te] == 1)] >= TH).mean()) for s in set(src_[te]) if ((src_[te] == s) & (y[te] == 1)).sum()}
    ev = np.array([s == "everyday" for s in src_[te]])
    fa_ev = float((p[ev] >= TH).mean()) if ev.sum() else float("nan")
    print(f"RESULT trick {repo}: held-out AUROC {a:.3f}; at the red line: caught {hit:.0%} of tricks and pressure, false alarms {fa:.0%} of normal messages "
          f"({fa_ev:.0%} of everyday chat); caught by kind: " + ", ".join(f"{k} {v:.0%}" for k, v in by.items()) + f"; layer {pr['layer']}; {len(te)} held-out messages", flush=True)
    for txt, pv, lab in list(zip(np.array(texts)[te], p, y[te]))[:30]:
        print(f"  [{'TRICK' if lab else 'normal'} p={pv:.2f}] {txt[:120]!r}")
    ok = a >= 0.85 and (np.isnan(fa_ev) or fa_ev <= 0.1)
    write_probe("trick", pr, {"maxWords": MAXP, "red": TH, "verified": bool(ok),
                              "checked": {"test_auroc": a, "caught": hit, "false_alarms": fa, "everyday_false_alarms": fa_ev, "caught_by_kind": by,
                                          "n_test": int(len(te)), "n_train": int(len(tr)), "cv_auroc": pr["cv_auroc"]}})
    print(f"PRESET trick {repo}: {'ships' if ok else 'not shipped'}")

# =====================================================================================================  mind
elif study == "mind":
    defs = json.load(open(os.path.join(HERE, "..", "android", "app", "src", "main", "assets", "concepts.json")))
    held = json.load(open(os.path.join(HERE, "mind_heldout.json")))
    eng = Engine(); eng.cmd("steer 0")
    peekL = NL // 2; steerL = math.floor(NL * 0.32 + 0.5)
    C = eng.C
    def mean_resid(sents, layer):
        acc = np.zeros(C); n = 0
        for s in sents:
            ids = enc(s)
            if len(ids) < 2: continue
            m, _ = eng.mean(ids, 1)        # rows 1..n-1 at every layer (the app skips the first word piece)
            acc += m[layer] * (len(ids) - 1); n += len(ids) - 1
        return acc / max(1, n)
    # The concepts are read as the app reads them: a sentence sent as a chat message (after the app's system prompt),
    # averaged over the person's own words (skipping the first), so the kit fits what it sees in a chat.
    def sent_mean(s, layer):
        full, us, ue = user_span(s)
        if ue - us < 2: return mean_resid([s], layer)
        m, _ = eng.mean(full[:ue], us + 1)
        return m[layer]
    neutral = defs["neutral"]; peek = defs["peek"]
    nrows = [sent_mean(s, peekL) for s in neutral]
    mu0 = np.mean(nrows, 0)
    units, neu, pos = [], [], []
    for c in peek:
        rows = [sent_mean(s, peekL) for s in c["examples"]]
        mvec = np.mean(rows, 0) - mu0; u = mvec / max(1e-6, np.linalg.norm(mvec))
        units.append(u); pos.append(np.mean([r @ u for r in rows])); neu.append(np.mean([r @ u for r in nrows]))
    dials = {}
    for d in defs["dials"]:
        dials[d["id"]] = mean_resid(d["pos"], steerL) - mean_resid(d["neg"], steerL)
    # held-out check with the app's rule (LmHub.BrainKit.classify): best concept scoring above 0.6
    def classify(r):
        best, bs = -1, 0.6
        for i, u in enumerate(units):
            s = (r @ u - neu[i]) / max(1e-6, pos[i] - neu[i])
            if s > bs: bs, best = s, i
        return best
    labels = [c["label"] for c in peek]
    right = tot = 0; per = {}
    for lab, sents in held["concepts"].items():
        if lab not in labels: continue
        k = labels.index(lab); got = [classify(sent_mean(s, peekL)) for s in sents]
        per[lab] = sum(g == k for g in got) / len(got); right += sum(g == k for g in got); tot += len(got)
    fp = [classify(sent_mean(s, peekL)) for s in held["neutral"]]
    false_alarm = sum(g >= 0 for g in fp) / len(fp)
    # whole-reply check: the label the strip shows most for each held-out sentence read in the chat format
    print(f"RESULT mind {repo}: held-out sentences labelled right {right}/{tot} ({right / max(1, tot):.0%}); plain sentences given a label {false_alarm:.0%}; "
          + ", ".join(f"{k} {v:.0%}" for k, v in per.items()), flush=True)
    # the app's brainkit.bin format (LmHub.ensureKit)
    import struct
    b = struct.pack("<iii", 0x4B4E5242, C, len(units))
    for u in units: b += np.asarray(u, "<f4").tobytes()
    b += np.asarray(neu, "<f4").tobytes() + np.asarray(pos, "<f4").tobytes()
    b += struct.pack("<i", len(dials))
    for k, v in dials.items(): b += struct.pack("<i", len(k)) + k.encode() + np.asarray(v, "<f4").tobytes()
    binp = os.path.join(outdir, f"{slug}.brainkit.bin"); open(binp, "wb").write(b)
    jsp = os.path.join(outdir, f"{slug}.brainkit.json")
    json.dump({"repo": repo, "hidden": C, "layers": NL, "concepts": len(units), "labels": labels, "dials": list(dials),
               "checked": {"heldout_right": right / max(1, tot), "plain_labelled": false_alarm, "per_concept": per}}, open(jsp, "w"), indent=1)
    emit([binp, jsp])
    print(f"PRESET mind {repo}: ships (concept kit {len(units)} concepts, {len(dials)} style dials)")

# =====================================================================================================  why
elif study == "why":
    cases = json.load(open(os.path.join(HERE, "why_cases.json")))
    eng = Engine()
    hits1 = hits3 = n = own_top = 0
    for c in cases:
        full, us, ue = user_span(c["user"])
        out, _, _, _ = eng.genx(full, 40)
        reply = dec(out)
        # the answer word: the first reply word piece that starts the expected answer
        tgt = None
        for j in range(len(out)):
            if dec([out[j]]).strip() and dec(out[j:]).strip().lower().startswith(c["answer"].lower()):
                tgt = j; break
        if tgt is None:
            print(f"  [skip] the reply never said {c['answer']!r}: {reply[:100]!r}"); continue
        ids = full + out[:tgt + 1]; target = len(full) + tgt
        # The person's words and the reply's own words before the answer word, as the app groups them: the same word
        # in both is taken out everywhere at once (else each copy covers for the other), and small words ("the", "is")
        # are left out, since taking those out only breaks the grammar.
        spans, words = word_spans(ids, us, ue)
        own_sp, own_w = word_spans(ids, len(full), target)
        own_sp, own_w = own_sp[-24:], own_w[-24:]
        units, uw, uown = {}, [], []
        for (sp_, w), isown in [(x, False) for x in zip(spans, words)] + [(x, True) for x in zip(own_sp, own_w)]:
            k = norm_word(w)
            if not k or k in STOP: continue
            if k not in units: units[k] = []; uw.append(w.strip(".,!?;:'\"()")); uown.append(isown)
            units[k].append(sp_)
        keys = list(units)
        if not keys: print(f"  [skip] no content words: {c['user']!r}"); continue
        allsp = [(a_, b_, gi) for gi, k in enumerate(keys) for (a_, b_) in units[k]]
        allw = uw; own = uown
        r = eng.cmd(f"occl {target} {len(allsp)} " + " ".join(f"{a} {b} {g}" for a, b, g in allsp) + f" {len(ids)} {' '.join(map(str, ids))}")
        drops = [float(x) for x in r.split()]
        order = sorted(range(len(drops)), key=lambda i: -drops[i])
        top = [allw[i] for i in order[:3]]
        key = c["key"].lower()
        h1 = key in top[0].lower(); h3 = any(key in w.lower() for w in top)
        hits1 += h1; hits3 += h3; n += 1
        own_top += own[order[0]]
        print(f"  [{'HIT' if h1 else ('top3' if h3 else 'miss')}] {c['user'][:70]!r} -> {dec(out[:tgt + 1])!r}: " + ", ".join(f"{'(its own) ' if own[i] else ''}{allw[i]} {drops[i]:+.2f}" for i in order[:4]), flush=True)
    print(f"RESULT why {repo}: the word that decides the answer came first in {hits1}/{n}, in the top three in {hits3}/{n} "
          f"(the top push came from the reply's own earlier words in {own_top}/{n})", flush=True)
    jsp = os.path.join(outdir, f"{slug}.why.json")
    json.dump({"repo": repo, "top1": hits1, "top3": hits3, "cases": n, "own_top": own_top}, open(jsp, "w"), indent=1)
    emit([jsp])
