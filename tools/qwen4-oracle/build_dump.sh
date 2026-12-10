#!/usr/bin/env bash
# Build qwen4-oracle-dump against a built llama.cpp b13141 tree (static libraries).
#   build_dump.sh LLAMA_CPP_DIR OUT_BINARY
# The tree must have been configured with BUILD_SHARED_LIBS=OFF and built in LLAMA_CPP_DIR/build.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)/dump.cpp
llama=$1
out=$2
b=$llama/build
"${CXX:-g++}" -O2 -std=c++17 -Wno-deprecated-declarations \
  -I"$llama/include" -I"$llama/ggml/include" \
  "$src" -o "$out" \
  "$b/src/libllama.a" "$b/ggml/src/libggml.a" "$b/ggml/src/libggml-cpu.a" "$b/ggml/src/libggml-base.a" \
  -fopenmp -lpthread -ldl -lm
