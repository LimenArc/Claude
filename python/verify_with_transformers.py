"""
OPTIONAL check: confirm that our numpy reference (gpt2_numpy.py) matches the
official Hugging Face `transformers` GPT-2 implementation.

This needs PyTorch + transformers (a large install, ~1-3 GB). You only need to
run it once; the Android app is tested against references.bin, not against this.

Usage (after export_gpt2.py):
    pip install torch "transformers>=4.40,<5"
    python verify_with_transformers.py
"""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel

from safetensors.numpy import load_file

OUT = Path(__file__).parent / "out"


def main():
    refs = load_file(str(OUT / "references.safetensors"))
    prompts = [{"index": i, "ids": refs[f"p{i}.tokens"].tolist()} for i in range(5)]

    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager")
    model.eval()

    worst = 0.0
    for p in prompts:
        i = p["index"]
        ids = torch.tensor([p["ids"]])
        with torch.no_grad():
            out = model(ids, output_hidden_states=True, output_attentions=True)
        hf_logits = out.logits[0].numpy()
        ours = refs[f"p{i}.logits"]
        d_logits = np.abs(hf_logits - ours).max()

        # hidden_states[L] is the residual stream entering block L (= hook_resid_pre).
        d_resid = max(np.abs(out.hidden_states[L][0].numpy() - refs[f"p{i}.blocks.{L}.hook_resid_pre"]).max()
                      for L in range(12))
        # attentions[L] is the attention pattern [head, query, key].
        d_attn = max(np.abs(out.attentions[L][0].numpy() - refs[f"p{i}.blocks.{L}.attn.hook_pattern"]).max()
                     for L in (0, 5, 11))
        same_argmax = (hf_logits.argmax(-1) == ours.argmax(-1)).all()
        worst = max(worst, d_logits)
        print(f"p{i}: max|logit diff|={d_logits:.2e}  resid_pre={d_resid:.2e}  "
              f"pattern={d_attn:.2e}  same top-1 at every position: {same_argmax}")

    ok = worst < 1e-2
    print(f"\n{'PASS' if ok else 'FAIL'}: worst logit difference {worst:.2e} (tolerance 1e-2)")


if __name__ == "__main__":
    main()
