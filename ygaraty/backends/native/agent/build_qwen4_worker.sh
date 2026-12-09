#!/bin/sh
set -eu
dir=$(dirname "$0")
out=${1:?output executable}
cc=${CC:-cc}
$cc -O3 -Wall -Wextra -Werror "$dir/qwen4_worker.c" \
    $(pkg-config --cflags --libs json-c libcrypto libcurl) -lm -ldl -o "$out"
