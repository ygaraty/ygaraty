#!/usr/bin/env bash
set -euo pipefail
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-/tmp/yg-vulkan-stage}"
mkdir -p "$OUT_DIR/spv"

SHADERS=(
  gemv_IQ4_XS gemv_Q4_K gemv_Q5_K gemv_Q6_K gemv_Q8_0 gemv_Q4_0 gemv_BF16 gemv_F32
  gemv_IQ4_XS_2 gemv_Q5_K_2 gemv_IQ4_XS_4 gemv_Q5_K_4
  moe_fgu moe_down
  rms_norm silu_mul qwen4_element moe_topk argmax_vocab embed_bf16_broadcast
  ple_gate ple_conv delta_conv delta_recurrence
  partial_rope kv_store_q8 dense_attn_q8
  qsa_pool_update qsa_score qsa_topk_512 qsa_sparse_attn_q8
)

for s in "${SHADERS[@]}"; do
  glslc --target-env=vulkan1.2 -O -DSHADER_"$s" "$SRC_DIR/qwen4_vulkan_stage.comp" -o "$OUT_DIR/spv/$s.spv"
done

gcc -O3 -shared -fPIC -Wall -Wno-unused-function \
  -I"$SRC_DIR" \
  "$SRC_DIR/qwen4_vulkan_stage.c" \
  -o "$OUT_DIR/libqwen4_vulkan_stage.so" \
  -lvulkan -lm

echo "Built $OUT_DIR/libqwen4_vulkan_stage.so (${#SHADERS[@]} SPIR-V shaders)"
