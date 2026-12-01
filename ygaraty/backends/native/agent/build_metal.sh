#!/bin/sh
set -eu
dir=$(dirname "$0")
out=${1:?output executable}
clang -O3 -Wall -Wextra -Werror -pthread -fobjc-arc -DYGARATY_DIRECT_METAL "$dir/agent.c" "$dir/metal_device.m" \
  "$dir/../attention_layer.m" "$dir/../delta_layer.m" "$dir/../qwen_model.m" \
  -framework Foundation -framework Metal $(pkg-config --cflags --libs json-c libcrypto libcurl) -o "$out"
