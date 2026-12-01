#!/bin/sh
# Build the stage helper from a local Kyse source checkout without changing it.
set -eu
src=${1:?usage: build.sh KYSE_CHECKOUT OUTPUT}
out=${2:?missing output path}
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$src/src" "$work/src"
if ! grep -q 'void model_forward_layers' "$work/src/model.h"; then
  (cd "$work" && git apply "$here/kyse-layer-range.patch")
fi
cc -O3 -march=native -std=gnu23 -fobjc-arc -I"$work/src" "$here/stage.c" \
  "$work/src/model.c" "$work/src/tokenizer.c" "$work/src/ops_ref.c" \
  "$work/src/backend_cpu.c" "$work/src/backend_accelerate.c" "$work/src/backend_metal.m" \
  -framework Foundation -framework Accelerate -framework Metal -lm -o "$out"
