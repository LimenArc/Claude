"""Token-id test cases for HfTokenizer (JVM unit test) from the official tokenizers library."""
import glob, json, os
from tokenizers import Tokenizer
base = json.load(open("android/app/src/main/assets/tokenizer_tests.json", encoding="utf-8"))["cases"]
extra = ["<|im_start|>user\nHi there!<|im_end|>\n<|im_start|>assistant\n", "12345678901234 3.14159 1,000,000",
         "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>", "é café ＡＢ",
         "def f(x):\n\treturn x**2  # 2nd power\n\n\n", "I'M you'LL We'Re don't"]
texts = [c["text"] for c in base] + extra
for r in ["HuggingFaceTB--SmolLM2-135M-Instruct", "Qwen--Qwen2.5-0.5B-Instruct", "Qwen--Qwen3-1.7B", "unsloth--Llama-3.2-1B-Instruct", "openai-community--gpt2"]:
    p = sorted(glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{r}/snapshots/*/tokenizer.json")))[0]
    tok = Tokenizer.from_file(p)
    cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in texts]
    json.dump({"path": os.path.realpath(p), "cases": cases}, open(f"android/app/src/test/resources/tok_{r}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(r, len(cases))
