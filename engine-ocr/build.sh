#!/usr/bin/env bash
# engine-ocr/build.sh: Unlimited-OCR-2 on one Tesla P40 (sm_61). Under a minute.
#   bash engine-ocr/build.sh                       the engine: build/ocr
#   BENCH=mb_moe bash engine-ocr/build.sh          and a bench, bench/mb_moe.cu
#   B=DIR: where they go. OCR_NVFLAGS: more flags. NVCC and HOSTCXX together: a compiler of your choice (CUDA 11.5 with g++-10 works too).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/.." && pwd); B=${B:-$HERE/build}; mkdir -p "$B"
say() { echo "ocr build: $*"; }; die() { echo "ocr build: $*" >&2; exit 1; }
[ -n "${NVCC:-}" ] && [ -n "${HOSTCXX:-}" ] || { . "$ROOT/scripts/toolchain.sh"; pick_toolchain; }
NV=("$NVCC" -O3 -std=c++17 -arch=${ARCH:-sm_61} -ccbin "$HOSTCXX" -diag-suppress 177,39,179 ${OCR_NVFLAGS:-})
if [ -n "${BENCH:-}" ]; then "${NV[@]}" -o "$B/$BENCH" "$HERE/bench/$BENCH.cu"; say "$B/$BENCH"; fi
"${NV[@]}" -o "$B/ocr.new" "$HERE/src/ocr.cu" -lcublas -lpthread; mv "$B/ocr.new" "$B/ocr"; say "$B/ocr"
