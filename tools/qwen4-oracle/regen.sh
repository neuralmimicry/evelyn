#!/usr/bin/env bash
# Rebuild the tiny Qwen4 oracle fixtures in tests/fixtures/qwen4-tiny/.
#   regen.sh LLAMA_CPP_DIR PYTHON WORK_DIR
# LLAMA_CPP_DIR: llama.cpp b13141, built with BUILD_SHARED_LIBS=OFF in ./build
# PYTHON: an interpreter with transformers 5.27, torch and safetensors
# The HF snapshot Qwen/Qwen4-35B-A3B (config + tokenizer-compat only) must be
# in the Hugging Face cache or reachable.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
llama=$1
python=$2
work=$3
out=$here/../../tests/fixtures/qwen4-tiny
mkdir -p "$work" "$out"
"$python" "$here/build_tiny.py" --llama-cpp "$llama" --work "$work" --out "$out/qwen4-tiny.gguf"
"$here/build_dump.sh" "$llama" "$work/qwen4-oracle-dump"
# 16 prompt tokens (255 is the end-of-sequence token, so the PLE hash cuts
# its window there), then 32 greedy tokens, each decoded alone, F32 caches
names=ple_embd,ple_gate,ple_gated_value,ple_conv_out,hc_inject,hc_mixed,beta_alpha,attn_output
names=$names,linear_attn_out,indexer_k_raw,indexer_pool_k_new,indexer_q,indexer_score,indexer_top_k
names=$names,attn_pregate,ffn_moe_logits,ffn_moe_probs,ffn_moe_topk,ffn_moe_weights_norm,ffn_moe_out
names=$names,ffn_out,l_last,result_norm
"$work/qwen4-oracle-dump" -m "$out/qwen4-tiny.gguf" -o "$out/oracle.bin" \
  -p 17,99,3,250,42,255,7,7,128,64,200,5,31,177,90,11 -n 32 --threads 4 --names "$names" \
  | tee "$out/oracle.txt"
