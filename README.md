# GPT-2 Interp (Android)

An offline Android app for mechanistic interpretability on GPT-2 small. It runs its own C++
forward pass with TransformerLens-style hook points (`blocks.{L}.attn.hook_pattern`,
`blocks.{L}.mlp.hook_post`, ...), and every hook can read or overwrite its activation.

## Layout
- `android/app/src/main/cpp/gpt2.cpp`: the engine (forward pass, hooks, interventions, KV cache, weight conversion).
- `android/app/src/main/java/dev/gpt2interp/`: Kotlin code: tokenizer, model download, UI.
- `android/app/src/test/`: tokenizer unit test (JVM) and the C++ engine test (desktop).
- `python/gpt2_numpy.py`: the reference forward pass (numpy). `export_gpt2.py` builds the test data.
- `android/keystore/`: the signing key. It must stay the same so new versions install as updates.

## Build and test (on the build machine)
```bash
cd python && python export_gpt2.py              # reference data and app assets
cd ../android && ./gradlew testReleaseUnitTest  # tokenizer vs Hugging Face
g++ -O2 -fopenmp -std=c++17 -I app/src/main/cpp app/src/main/cpp/gpt2.cpp app/src/test/cpp/test_engine.cpp -o test_engine
./test_engine <model.safetensors> ../python/out/references.safetensors /tmp   # engine vs reference
./gradlew assembleRelease
```

## Status
- v1: milestones 1–4 (tokenizer, verified forward pass, generation with tokens/s), a self-test screen and a basic two-pane layout.
- v2: Internals tab: neuron activations, attention heatmaps, logit lens, ablation (zero/mean), steering vectors, activation patching, induction-head check; two panes when unfolded.
