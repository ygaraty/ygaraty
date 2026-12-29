#!/bin/sh
set -eu
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
dir=$(dirname "$0")
clang -O3 -Wall -Wextra -Werror -fobjc-arc -pthread -DYGARATY_PACKED_METAL \
    "$dir/agent.c" "$dir/../gpu_runtime_metal.m" "$dir/packed_metal.m" -framework Metal -framework Foundation \
    $(pkg-config --cflags --libs json-c libcrypto libcurl) -o "${1:?output executable}"
