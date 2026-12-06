"""Writes the HfTokenizer test spec for a Qwen3.5 tokenizer (ids from the official tokenizers library).

  python make_qwen35_tok.py <hf repo> <out spec .json>
Run in CI before the JVM tests; the spec points at the downloaded tokenizer.json.
"""
import json, sys
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

repo, out = sys.argv[1], sys.argv[2]
path = hf_hub_download(repo, "tokenizer.json")
tok = Tokenizer.from_file(path)
base = [c["text"] for c in json.load(open("android/app/src/main/assets/tokenizer_tests.json", encoding="utf-8"))["cases"]]
extra = [
    "<|im_start|>user\nHi there!<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>assistant\n<think>\n\n</think>\n\nSure, here you go.<|im_end|>",
    "12345678901234 3.14159 1,000,000", "é café ＡＢ", "def f(x):\n\treturn x**2  # 2nd power\n\n\n", "I'M you'LL We'Re don't",
    "नमस्ते दुनिया", "สวัสดีครับ", "안녕하세요 세계", "你好，世界！今天天气很好。", "مرحبا بالعالم", "Ελληνικά και русский",
    "é à ñ (combining marks)", "emoji 👍🏽 🇺🇸 👨‍👩‍👧", "tabs\tand  double  spaces\r\nwindows lines",
    "    indented\n        more\n", "https://example.com/a?b=c&d=e#f", "x̃ŷ ǅ ﬁ Ⅻ ①",
]
cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in base + extra]
json.dump({"path": path, "cases": cases}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(repo, len(cases), "cases ->", out)
