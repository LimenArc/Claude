"""Desktop check for the iPhone helper (GPT-2 small in the browser).

  prep  <dir>   downloads GPT-2 small (same pinned file as the app), writes the app's aligned file
                (gpt2_aligned.bin, same layout as gpt2.cpp) and reference.json: tokenizer ids and
                greedy continuations from Hugging Face transformers.
Then the Gradle test turns the aligned file into the helper package with the app's own code, and
python/helper_check.cjs runs the page's own engine on it and compares.
"""
import json, os, struct, sys
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

REV = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
PROMPTS = ["The capital of France is", "When Mary and John went to the store, John gave a drink to",
           "Once upon a time, there was a little", "def fibonacci(n):"]
TOK_TESTS = ["Hello world!", "  spaced   out\n\nnew lines", "naïve café — “quotes” 😀", "It's 3.14159, isn't it?", "GPT-2's tokenizer"]


def tensor_list():
    v = [("wte.weight", (50257, 768)), ("wpe.weight", (1024, 768))]
    for l in range(12):
        p = f"h.{l}."
        v += [(p + "ln_1.weight", (768,)), (p + "ln_1.bias", (768,)), (p + "attn.c_attn.weight", (768, 2304)), (p + "attn.c_attn.bias", (2304,)),
              (p + "attn.c_proj.weight", (768, 768)), (p + "attn.c_proj.bias", (768,)), (p + "ln_2.weight", (768,)), (p + "ln_2.bias", (768,)),
              (p + "mlp.c_fc.weight", (768, 3072)), (p + "mlp.c_fc.bias", (3072,)), (p + "mlp.c_proj.weight", (3072, 768)), (p + "mlp.c_proj.bias", (768,))]
    return v + [("ln_f.weight", (768,)), ("ln_f.bias", (768,))]


def prep(d):
    os.makedirs(d, exist_ok=True)
    st = hf_hub_download("openai-community/gpt2", "model.safetensors", revision=REV)
    w = load_file(st)
    lst = tensor_list()
    offs, pos = [], 4096
    for _, shape in lst:
        offs.append(pos)
        pos = (pos + 4 * int(np.prod(shape)) + 63) // 64 * 64
    with open(os.path.join(d, "gpt2_aligned.bin"), "wb") as f:
        head = bytearray(4096)
        head[0:8] = b"GPT2ALN1"
        head[8:12] = struct.pack("<I", len(lst))
        for i, o in enumerate(offs): head[16 + 8 * i:24 + 8 * i] = struct.pack("<Q", o)
        f.write(head)
        for (name, shape), o in zip(lst, offs):
            a = w.get(name, w.get("transformer." + name))
            assert a is not None and tuple(a.shape) == shape, name
            f.seek(o); f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
        f.truncate(pos)
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2", revision=REV)
    m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", revision=REV).eval()
    ref = {"tok": {t: tok.encode(t) for t in TOK_TESTS}, "gen": {}}
    with torch.no_grad():
        for p in PROMPTS:
            ids = tok.encode(p)
            out = m.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False, pad_token_id=50256)[0].tolist()[len(ids):]
            lg = m(torch.tensor([ids + out])).logits[0, len(ids) - 1:len(ids) + len(out) - 1]
            top5 = lg.topk(5, dim=-1).indices.tolist()
            ref["gen"][p] = {"ids": out, "text": tok.decode(out), "top5": top5}
            print(f"reference: {p!r} -> {tok.decode(out)!r}")
    json.dump(ref, open(os.path.join(d, "reference.json"), "w"), ensure_ascii=False, indent=1)
    print("aligned file", os.path.getsize(os.path.join(d, "gpt2_aligned.bin")), "bytes")


if __name__ == "__main__":
    prep(sys.argv[2]) if sys.argv[1] == "prep" else sys.exit("usage: helper_check.py prep <dir>")
