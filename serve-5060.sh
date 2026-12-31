#!/bin/sh
# Single GPU, loopback only. Use the external GPU lock on shared machines.
set -eu
model=${1:-"$(dirname "$0")/../UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"}
model=$(realpath "$model")
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MOTE_KERNELS="$PWD/kernels" MOTE_ALL_QUANTS=1 MOTE_HC_INT8=1 MOTE_GRAPHS=1
export MOTE_BLAS=1 MOTE_GDN_TILE=1 MOTE_GREEDY=1
export MOTE_CACHE_SLOTS="${MOTE_CACHE_SLOTS:-auto}"
export MOTE_CHUNK_ROWS="${MOTE_CHUNK_ROWS:-6144}"
export MOTE_DRAFT_ROWS="${MOTE_DRAFT_ROWS:-65536}"
set -- "$model" --no-agent --no-vision --port "${MOTE_PORT:-18091}"
if [ "${MOTE_HEAD_SCRATCH:-0}" = 1 ]; then
    export MOTE_CACHE_SLOTS=1 MOTE_DRAFT_SLOTS=2
    set -- "$@" --no-mtp --ctx "${MOTE_CTX:-4096}"
else
    set -- "$@" --ctx "${MOTE_CTX:-8192}"
fi
exec ./mote "$@"
