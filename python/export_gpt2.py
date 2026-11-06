"""
Builds the reference data used to test the app (run on the build machine, not the phone).

Outputs:
  python/out/references.safetensors   full reference activations (used by the C++ desktop test)
  android/app/src/main/assets/        vocab.json, merges.txt, tokenizer_tests.json,
                                      selftest.safetensors (small subset for the on-phone self-test)

The phone downloads the weights itself (pinned revision below), so no weight file is produced here.
"""

import json
import shutil
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer

import gpt2_numpy as g

REPO = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # pinned so the phone's download always matches

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "python" / "out"
ASSETS = ROOT / "android" / "app" / "src" / "main" / "assets"

TEST_PROMPTS = [
    "The Eiffel Tower is located in the city of",
    "When Mary and John went to the store, John gave a drink to",
    "The quick brown fox jumps over the lazy dog.",
    "1 2 3 4 5 6 7 8",
    "Café naïve 東京 \U0001F642 it's\n\n  indented\ttab",
]
CORRUPT_PROMPT = "When Mary and John went to the store, Mary gave a drink to"

TOKENIZER_TEST_STRINGS = TEST_PROMPTS + [
    "", " ", "a", "Hello world", " Hello world", "Hello  world", "   leading spaces",
    "trailing spaces   ", "\n", "\n\n\nnewlines\n", "\t tabs \t and spaces",
    "I'm you're we'll they'd it's she's we've", "I'M YOU'RE WE'LL", "'s 't 're 've 'm 'll 'd",
    "rock'n'roll", "1234567890 3.14159 -42 1,000,000", "2024-11-06T12:34:56Z",
    "user@example.com https://example.com/path?q=1&b=2#frag",
    "def f(x):\n    return x ** 2  # square\n", "!!!???...,,,;;;:::---___",
    "antidisestablishmentarianism", "a" * 40, "Supercalifragilisticexpialidocious",
    " the the the the",
    "Français, Español, Português, Übung, Ångström",
    "Привет, мир!",
    "مرحبا بالعالم",
    "你好，世界。日本語のテキスト",
    "\U0001F468‍\U0001F469‍\U0001F467 family \U0001F44D\U0001F3FD",
    "non breaking space and　ideographic space",
    "Zero​width", "½ ² Ⅳ ٣",
    "The cat sat on the mat. The cat sat on the mat.",
    "<|endoftext|>", "Hello<|endoftext|>World <|endoftext|> again",
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    dl = lambda name: Path(hf_hub_download(REPO, name, revision=REVISION))

    print("[1/4] Loading weights and tokenizer...")
    raw = load_file(str(dl("model.safetensors")))
    weights = {k.removeprefix("transformer."): v.astype(np.float32) for k, v in raw.items() if v.ndim != 4}
    model = g.HookedGPT2(weights)
    tok = Tokenizer.from_file(str(dl("tokenizer.json")))

    print("[2/4] Tokenizer test cases...")
    shutil.copy(dl("vocab.json"), ASSETS / "vocab.json")
    shutil.copy(dl("merges.txt"), ASSETS / "merges.txt")
    cases = []
    for text in TOKENIZER_TEST_STRINGS:
        enc = tok.encode(text)
        assert tok.decode(enc.ids, skip_special_tokens=False) == text, repr(text)
        cases.append({"text": text, "ids": enc.ids})
    (ASSETS / "tokenizer_tests.json").write_text(json.dumps({"cases": cases}, ensure_ascii=False), encoding="utf-8")
    print(f"      {len(cases)} cases")

    print("[3/4] Reference forward passes...")
    refs, small = {}, {}
    for i, prompt in enumerate(TEST_PROMPTS):
        ids = tok.encode(prompt).ids
        logits, cache = model.run(ids, cache_names=True)
        refs[f"p{i}.tokens"] = small[f"p{i}.tokens"] = np.array(ids, dtype=np.int32)
        refs[f"p{i}.logits"] = logits
        small[f"p{i}.logits_last"] = logits[-1].copy()
        for name, act in cache.items():
            if name.endswith("hook_attn_scores"):
                continue  # contains -inf; the pattern is checked instead
            refs[f"p{i}.{name}"] = act.astype(np.float32)
        top = int(logits[-1].argmax())
        print(f"      p{i}: {len(ids):2d} tokens -> top next token {tok.decode([top])!r}")
    small["p1.blocks.5.attn.hook_pattern"] = refs["p1.blocks.5.attn.hook_pattern"]

    # ---- intervention references (the C++ engine must reproduce these exactly) ----
    clean = refs["p1.tokens"].tolist()
    corrupt = tok.encode(CORRUPT_PROMPT).ids
    assert len(corrupt) == len(clean)

    def zero_head(L, h):
        def fn(z, name):
            z = z.copy(); z[:, h, :] = 0; return z
        return {f"blocks.{L}.attn.hook_z": fn}

    def zero_neuron(L, n):
        def fn(a, name):
            a = a.copy(); a[:, n] = 0; return a
        return {f"blocks.{L}.mlp.hook_post": fn}

    steer = (weights["wte.weight"][tok.encode(" love").ids[0]] - weights["wte.weight"][tok.encode(" hate").ids[0]])
    def add_steer(a, name):
        return a + 4.0 * steer

    _, clean_cache = model.run(clean, cache_names={"blocks.8.hook_resid_pre"})
    patch_pos = len(clean) - 1
    def patch(a, name):
        a = a.copy(); a[patch_pos] = clean_cache["blocks.8.hook_resid_pre"][patch_pos]; return a

    cases = {
        "abl_head_9_9": (clean, zero_head(9, 9)),
        "abl_neuron_0_100": (clean, zero_neuron(0, 100)),
        "steer_6": (clean, {"blocks.6.hook_resid_pre": add_steer}),
        "patch_8_last": (corrupt, {"blocks.8.hook_resid_pre": patch}),
    }
    refs["steer_vector"] = steer.astype(np.float32)
    refs["corrupt.tokens"] = np.array(corrupt, dtype=np.int32)
    for name, (ids, hooks) in cases.items():
        logits, _ = model.run(ids, hooks=hooks)
        refs[f"iv.{name}.logits_last"] = logits[-1].copy()
    small["iv.abl_head_9_9.logits_last"] = refs["iv.abl_head_9_9.logits_last"]

    print("[4/4] Writing files...")
    save_file(refs, str(OUT / "references.safetensors"))
    save_file(small, str(ASSETS / "selftest.safetensors"))
    for p in [OUT / "references.safetensors", *sorted(ASSETS.iterdir())]:
        print(f"      {p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
