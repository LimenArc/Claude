"""Qwen3 tokenizer assets for the app + tokenizer test cases (run on the build machine)."""
import json, shutil, glob, os
from pathlib import Path
from tokenizers import Tokenizer
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244*/"))[0]
A = Path(__file__).resolve().parent.parent / "android/app/src/main/assets"
shutil.copy(snap + "vocab.json", A / "qwen_vocab.json")
shutil.copy(snap + "merges.txt", A / "qwen_merges.txt")
tj = json.load(open(snap + "tokenizer.json"))
specials = {t["content"]: t["id"] for t in tj["added_tokens"]}
(A / "qwen_special.json").write_text(json.dumps(specials, ensure_ascii=False))
print("specials:", {k: v for k, v in specials.items() if k in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")})
print("normalizer:", tj.get("normalizer"), "| pre_tokenizer regex:", json.dumps(tj["pre_tokenizer"])[:220])
tok = Tokenizer.from_file(snap + "tokenizer.json")
gpt2 = json.load(open(A / "tokenizer_tests.json", encoding="utf-8"))["cases"]
texts = [c["text"] for c in gpt2] + [
    "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n",
    "<think>\nLet me think step by step.\n</think>\n\nThe answer is 391.",
    "I'm DON'T You'LL 12345 3.14 \r\n\r\n tabs\t\tend", "é café café ＡＢ",  # NFC cases
]
cases = []
for t in texts:
    ids = tok.encode(t, add_special_tokens=False).ids
    cases.append({"text": t, "ids": ids})
(A / "qwen_tokenizer_tests.json").write_text(json.dumps({"cases": cases}, ensure_ascii=False), encoding="utf-8")
print(len(cases), "cases; example", cases[-4]["ids"][:12])
