#!/usr/bin/env bash
# engine-dense/build.sh: Qwen3.8-27B (GGUF architecture qwen35, dense) on one to three Tesla P40 (sm_61). CUDA 12.x: CUDA 13 has no Pascal. About a minute.
#   bash engine-dense/build.sh                       the engine: build/dense
#   BENCH=mb_name bash engine-dense/build.sh         and a bench, bench/mb_name.cu
#   B=DIR: where they go. DN_NVFLAGS: more flags. The GGUF reader and the serving side are engine-q4e's own files.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/.." && pwd); B=${B:-$HERE/build}; mkdir -p "$B"
say() { echo "dense build: $*"; }; die() { echo "dense build: $*" >&2; exit 1; }
. "$ROOT/scripts/toolchain.sh"; pick_toolchain
SRC=$ROOT/engine-q4e/src
NV=("$NVCC" -O3 -std=c++17 -arch=${ARCH:-sm_61} -ccbin "$HOSTCXX" -diag-suppress 177 -I"$SRC" ${DN_NVFLAGS:-})
if [ -n "${BENCH:-}" ]; then "${NV[@]}" -o "$B/$BENCH" "$HERE/bench/$BENCH.cu"; say "$B/$BENCH"; fi
"${NV[@]}" -c -o "$B/gguf_min.o" "$SRC/gguf_min.cpp" & P1=$!
"${NV[@]}" -c -o "$B/q4e_serve.o" "$SRC/q4e_serve.cpp" & P2=$!
"${NV[@]}" -c -o "$B/dense.o" "$HERE/src/dense.cu"; wait $P1; wait $P2
"${NV[@]}" -o "$B/dense.new" "$B/dense.o" "$B/gguf_min.o" "$B/q4e_serve.o"; mv "$B/dense.new" "$B/dense"; say "$B/dense"
