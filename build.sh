#!/bin/sh
# One command, no build.zig. `./build.sh` builds ./mote in Debug (0:01, the dev loop: the work is on the GPU),
# `./build.sh release` in ReleaseFast (benchmarks), `./build.sh test` builds and runs tests/quants.zig and
# (Metal) tests/chunk.zig.
# It builds with the pinned Zig below, downloaded once into .zig-toolchain/ (mlx-serve's scripts/fetch-zig.sh).
set -e
cd "$(dirname "$0")"
ZIG_VERSION=0.17.1
ZIG=.zig-toolchain/zig
case "$(uname -sm)" in
"Darwin arm64")
    ASSET="zig-aarch64-macos-$ZIG_VERSION"
    ZIG_SHA256=75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d
    # Metal and the system image decoder.
    LINK="-lobjc -framework Metal -framework IOKit -framework Foundation -framework CoreGraphics -framework ImageIO"
    TESTS="quants chunk"
    ;;
"Linux x86_64")
    ASSET="zig-x86_64-linux-$ZIG_VERSION"
    ZIG_SHA256=3581863e3cbcfd0fce0efc682ce7e9e93da96668a977791d356a26d2a7e9b17a
    # CUDA (libcuda and libnvrtc) is opened at run time: nothing to link.
    LINK=""
    TESTS=quants
    ;;
*)
    echo "mote builds on Apple Silicon Macs (Metal) and x86-64 Linux (CUDA)" >&2
    exit 1
    ;;
esac
if [ "$(cat .zig-toolchain/.version 2>/dev/null)" != "$ZIG_VERSION" ] || [ ! -x "$ZIG" ]; then
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    echo "downloading Zig $ZIG_VERSION into .zig-toolchain"
    curl -fsSL --retry 3 -o "$TMP/$ASSET.tar.xz" "https://ziglang.org/download/$ZIG_VERSION/$ASSET.tar.xz"
    echo "$ZIG_SHA256  $TMP/$ASSET.tar.xz" | { command -v shasum >/dev/null && shasum -a 256 -c - || sha256sum -c -; } >/dev/null
    tar xf "$TMP/$ASSET.tar.xz" -C "$TMP"
    # The cache holds paths of the toolchain it was built with.
    rm -rf .zig-toolchain .zig-cache
    mv "$TMP/$ASSET" .zig-toolchain
    echo "$ZIG_VERSION" > .zig-toolchain/.version
fi
MODE=Debug
if [ "$1" = release ] || [ "$1" = test ]; then MODE=ReleaseFast; fi
FLAGS="-O $MODE -lc $LINK"
if [ "$1" = wasm ]; then
    # The browser build (web/): the CPU reference and the WebGPU kernels. Its output is web/mote.wasm.
    "$ZIG" build-exe src/wasm.zig -target wasm32-freestanding -fno-entry -rdynamic -O ReleaseFast -femit-bin=web/mote.wasm
    exit 0
fi
if [ "$1" = test ]; then
    for t in $TESTS; do
        MOTE_KERNELS="$PWD/kernels" "$ZIG" test --dep mote -Mroot=tests/$t.zig -Mmote=src/main.zig $FLAGS
    done
else
    "$ZIG" build-exe src/main.zig $FLAGS -femit-bin=mote
fi
