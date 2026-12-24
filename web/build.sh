#!/usr/bin/env bash
# Builds the engine for the browser: web/site/lm.js + lm.wasm (needs emsdk active).
set -euo pipefail
cd "$(dirname "$0")/.."
C=android/app/src/main/cpp
mkdir -p web/site
em++ -O3 -msimd128 -std=c++17 -I $C web/lmweb.cpp $C/lm.cpp $C/lm_q8.cpp $C/gpt2.cpp \
  -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sINITIAL_MEMORY=64MB -sMODULARIZE=1 -sEXPORT_NAME=LmEngine \
  -sENVIRONMENT=worker,node -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAP32,UTF8ToString -sEXPORTED_FUNCTIONS=_malloc,_free \
  -sFILESYSTEM=1 -o web/site/lm.js
ls -la web/site/lm.js web/site/lm.wasm
