#!/bin/sh
# One command, no build.zig. `./build.sh` builds ./mote in Debug (0:01, the dev loop: the work is on the GPU),
# `./build.sh release` in ReleaseFast (benchmarks), `./build.sh test` builds and runs tests/quants.zig and
# tests/chunk.zig.
set -e
cd "$(dirname "$0")"
MODE=Debug
if [ "$1" = release ] || [ "$1" = test ]; then MODE=ReleaseFast; fi
FLAGS="-O $MODE -lc -lobjc -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO"
if [ "$1" = test ]; then
    for t in quants chunk; do
        MOTE_KERNELS="$PWD/kernels" zig test --dep mote -Mroot=tests/$t.zig -Mmote=src/main.zig $FLAGS
    done
else
    zig build-exe src/main.zig $FLAGS -femit-bin=mote
fi
