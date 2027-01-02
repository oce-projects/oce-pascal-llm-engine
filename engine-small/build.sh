#!/usr/bin/env bash
# engine-small/build.sh: a small model on one Tesla P40 (sm_61), several chats at a time. CUDA 12.x: CUDA 13 has no Pascal. Half a minute a model.
#   bash engine-small/build.sh [ling] [qwen4b] [qwen2b] [qwen9b] [minicpm5] [dory] [nanbeige]   build/ling, build/qwen4b (Qwen3.5-4B and FrogNano-4B), build/qwen2b (Qwen3.5-2B),
#   build/qwen9b (Qwen3.5-9B's shape: Holo-3.1-9B), build/minicpm5 (MiniCPM5-15B-A2.5B), build/dory (Nemotron-Labs-Dory2.0-4B), build/nanbeige (Nanbeige4.3-3B); all when none is named
#   B=DIR: where they go. SM_NVFLAGS: more flags. NVCC and HOSTCXX together: a compiler of your choice.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/.." && pwd); B=${B:-$HERE/build}; mkdir -p "$B"
say() { echo "small build: $*"; }; die() { echo "small build: $*" >&2; exit 1; }
[ -n "${NVCC:-}" ] && [ -n "${HOSTCXX:-}" ] || { . "$ROOT/scripts/toolchain.sh"; pick_toolchain; }
NV=("$NVCC" -O3 -std=c++17 -arch=${ARCH:-sm_61} -ccbin "$HOSTCXX" -diag-suppress 177,39,179 ${SM_NVFLAGS:-})
"${NV[@]}" -c -o "$B/gguf_min.o" "$ROOT/engine-q4e/src/gguf_min.cpp"
[ $# -gt 0 ] || set -- ling qwen4b qwen2b qwen9b minicpm5 dory nanbeige
P=()
for m in "$@"; do
  case $m in ling) F=();; qwen4b) F=(-DSM_QWEN=4);; qwen2b) F=(-DSM_QWEN=2);; qwen9b) F=(-DSM_QWEN=9);; minicpm5) F=(-DSM_MINICPM5);; dory) F=(-DSM_DORY);; nanbeige) F=(-DSM_NANBEIGE);; *) die "ling, qwen4b, qwen2b, qwen9b, minicpm5, dory or nanbeige, not $m";; esac
  ( "${NV[@]}" "${F[@]}" -c -o "$B/$m.o" "$HERE/src/small.cu" && "${NV[@]}" -o "$B/$m.new" "$B/$m.o" "$B/gguf_min.o" -lcublas -lpthread && mv "$B/$m.new" "$B/$m" && say "$B/$m" ) & P+=($!)
done
for p in "${P[@]}"; do wait "$p"; done
