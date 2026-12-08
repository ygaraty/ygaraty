#!/bin/sh
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT=${1:-"$DIR/build_metal_stage"}
mkdir -p "$OUT"
clang -O3 -fobjc-arc -shared -framework Metal -framework Foundation \
    "$DIR/qwen4_metal_stage.m" -o "$OUT/libqwen4_metal_stage.dylib"
echo "Built $OUT/libqwen4_metal_stage.dylib"
