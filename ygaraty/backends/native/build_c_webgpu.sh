#!/bin/sh
# Build against the extracted wgpu-native v29.0.1.1 release. Keep its lib directory in place.
set -eu
sdk=$(cd "${1:?pass the wgpu-native SDK directory}" && pwd)
out=${2:?pass the destination library filename}
case $(uname -s) in
  Darwin) kind=-dynamiclib ;;
  Linux) kind=-shared ;;
  *) echo "Unsupported native WebGPU platform" >&2; exit 1 ;;
esac
"${CC:-cc}" -std=c11 -O3 -Wall -Wextra -Werror -fPIC "$kind" -I"$sdk/include" \
  "$(dirname "$0")/c_webgpu.c" -L"$sdk/lib" -lwgpu_native "-Wl,-rpath,$sdk/lib" -o "$out"
