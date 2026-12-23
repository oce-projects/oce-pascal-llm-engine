#!/usr/bin/env bash
# engine-oss/build.sh: GPT-OSS 20B and 120B on one to three Tesla P40 (sm_61). CUDA 12.x: CUDA 13 has no Pascal. About a minute.
#   bash engine-oss/build.sh                       the engine: build/oss
#   BENCH=mb_name bash engine-oss/build.sh         and a bench, bench/mb_name.cu
#   B=DIR: where they go. OSS_NVFLAGS: more flags. The GGUF reader and the serving side are engine-q4e's own files.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/.." && pwd); B=${B:-$HERE/build}; mkdir -p "$B"
say() { echo "oss build: $*"; }; die() { echo "oss build: $*" >&2; exit 1; }
. "$ROOT/scripts/toolchain.sh"; pick_toolchain
SRC=$ROOT/engine-q4e/src
NV=("$NVCC" -O3 -std=c++17 -arch=${ARCH:-sm_61} -ccbin "$HOSTCXX" -diag-suppress 177 -I"$SRC" ${OSS_NVFLAGS:-})
if [ -n "${BENCH:-}" ]; then "${NV[@]}" -o "$B/$BENCH" "$HERE/bench/$BENCH.cu"; say "$B/$BENCH"; fi
"${NV[@]}" -c -o "$B/gguf_min.o" "$SRC/gguf_min.cpp" & P1=$!
"${NV[@]}" -c -o "$B/q4e_serve.o" "$SRC/q4e_serve.cpp" & P2=$!
"${NV[@]}" -c -o "$B/oss.o" "$HERE/src/oss.cu"; wait $P1; wait $P2
"${NV[@]}" -o "$B/oss.new" "$B/oss.o" "$B/gguf_min.o" "$B/q4e_serve.o"; mv "$B/oss.new" "$B/oss"; say "$B/oss"
