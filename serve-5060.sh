#!/bin/sh
# Single GPU, loopback only. Use the external GPU lock on shared machines.
set -eu
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [ ! -f "$1" ] || { [ "$#" -eq 2 ] && [ ! -f "$2" ]; }; then
    echo "Usage: $0 /path/to/the-first-shard.gguf [mmproj.gguf]" >&2
    exit 2
fi
model=$(realpath -- "$1")
projector=
if [ "$#" -eq 2 ]; then projector=$(realpath -- "$2"); fi
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MOTE_KERNELS="$PWD/kernels" MOTE_ALL_QUANTS=1 MOTE_HC_INT8="${MOTE_HC_INT8:-q4}" MOTE_GRAPHS=1
export MOTE_SPLIT_FLOAT=1 MOTE_PACK_HC=1
export MOTE_DRAFT_COST="${MOTE_DRAFT_COST:-0.22}"
if [ "${MOTE_WARM_NGRAM:-1}" = 1 ]; then
    export MOTE_WARM_NGRAM=1
else
    unset MOTE_WARM_NGRAM
fi
export MOTE_BLAS=1 MOTE_GDN_TILE=1 MOTE_GREEDY=1
export MOTE_CACHE_SLOTS="${MOTE_CACHE_SLOTS:-auto}"
export MOTE_CHUNK_ROWS="${MOTE_CHUNK_ROWS:-6144}"
export MOTE_DRAFT_ROWS="${MOTE_DRAFT_ROWS:-65536}"
set -- "$model" --no-agent --port "${MOTE_PORT:-18091}"
if [ -n "$projector" ]; then
    set -- "$@" --mmproj "$projector"
else
    set -- "$@" --no-vision
fi
if [ "${MOTE_HEAD_SCRATCH:-0}" = 1 ]; then
    export MOTE_CACHE_SLOTS=1 MOTE_DRAFT_SLOTS=2
    set -- "$@" --no-mtp --ctx "${MOTE_CTX:-4096}"
else
    unset MOTE_HEAD_SCRATCH
    set -- "$@" --ctx "${MOTE_CTX:-8192}"
fi
exec ./mote "$@"
