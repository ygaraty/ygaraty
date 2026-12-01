#!/bin/sh
set -eu
sdk=$(cd "${1:?wgpu-native v29.0.1.1 SDK}" && pwd)
out=${2:?output executable}
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -pthread -I"$sdk/include" \
    "$(dirname "$0")/agent.c" "$(dirname "$0")/../c_webgpu.c" -L"$sdk/lib" "-Wl,-rpath,$sdk/lib" -lwgpu_native \
    $(pkg-config --cflags --libs json-c libcrypto libcurl) -o "$out"
