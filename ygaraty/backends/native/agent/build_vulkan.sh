#!/bin/sh
set -eu
dir=$(dirname "$0")
out=${1:?output executable}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -std=c11 -O2 -Wall -Wextra -Werror -pthread -DYGARATY_VULKAN \
    $(pkg-config --cflags json-c libcrypto libcurl) -c "$dir/agent.c" -o "$tmp/agent.o"
cc -std=c11 -O2 -Wall -Wextra -Werror -pthread -I"$dir/.." \
    -c "$dir/../gpu_runtime_vulkan.c" -o "$tmp/gpu_runtime_vulkan.o"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers -pthread \
    "$tmp/agent.o" "$tmp/gpu_runtime_vulkan.o" "$dir/vulkan_device.cpp" $(pkg-config --cflags --libs json-c libcrypto libcurl) -lvulkan -ldl -o "$out"
