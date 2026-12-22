#!/usr/bin/env bash
# run.sh CONFIG.json: the engine behind Strata's server, in the foreground, in a container on two Pascal cards.
# The container has no internet (internal docker network), no privileges, and sees only the DATA folder, as /data.
#   DATA    folder that holds this repository's build, Strata, the models and the logs (required; CONFIG is relative to it)
#   CARDS   the two /dev/nvidiaN numbers (default "0 1")
#   IMAGE   built from docker/Dockerfile (default oce-pascal:cuda12.6)
#   MEMORY  the container's RAM limit (default 64g: the per-layer embeddings alone take 22.3 GB)
# The server listens on port 8080 of the container's address, which only this machine can reach; it has no API key.
set -euo pipefail
: "${DATA:?set DATA to the folder with the build, Strata and the models}"
CFG=${1:?usage: DATA=/folder docker/run.sh CONFIG.json}; NAME=${NAME:-oce-pascal}; NET=${NET:-oce-pascal-net}
LIBS=${LIBS:-/usr/lib/x86_64-linux-gnu}
[ -f "$DATA/$CFG" ] || { echo "no $DATA/$CFG" >&2; exit 2; }
docker network inspect "$NET" >/dev/null 2>&1 || docker network create --internal "$NET" >/dev/null
ARGS=(); for n in ${CARDS:-0 1}; do ARGS+=(--device "/dev/nvidia$n"); done
for d in nvidiactl nvidia-uvm; do ARGS+=(--device "/dev/$d"); done
for f in "$LIBS"/libcuda.so* "$LIBS"/libnvidia-ml.so* "$LIBS"/libnvidia-ptxjitcompiler.so* "$LIBS"/libnvidia-nvvm*.so* "$LIBS"/libnvidia-gpucomp.so*; do
  if [ -e "$f" ]; then ARGS+=(-v "$f:$f:ro"); fi
done
exec docker run --rm --name "$NAME" --network "$NET" --user "$(id -u):$(id -g)" --cap-drop ALL --cap-add IPC_LOCK \
  --ulimit memlock=-1 --security-opt no-new-privileges --memory "${MEMORY:-64g}" --memory-swap "${MEMORY:-64g}" --shm-size 2g \
  -e HOME=/tmp -e CUDA_DEVICE_ORDER=PCI_BUS_ID "${ARGS[@]}" -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \
  -v "$DATA:/data" -w /data/strata-v0.2.9 "${IMAGE:-oce-pascal:cuda12.6}" \
  .venv/bin/python serve/server.py --engine strata --config "/data/$CFG" --host 0.0.0.0 --port 8080 --no-api-key
