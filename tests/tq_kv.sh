#!/bin/sh
# TurboQuant KV smoke test: serve the same prompt with fp16 KV and with --kv-tq 6,
# and compare the replies. Usage: tests/tq_kv.sh <model.gguf> [port]
#
# The point is not bit-identical output (quantization changes it) but that both runs
# load, answer, and stay close; a large divergence or a failed load is the signal.
set -eu
GGUF=${1:?usage: tests/tq_kv.sh <model.gguf> [port]}
PORT=${2:-8099}
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
[ -x "$ROOT/mote" ] || "$ROOT/build.sh" release
PROMPT='Summarize in one sentence: The harbor test is a small inference engine written in Zig and Metal. It reads GGUF quantized weights directly, decodes blocks inside its Metal kernels, and supports speculative decoding, a prefix cache, and tool calls. Its KV cache is stored in fp16 today; this experiment replaces it with 6-bit TurboQuant codes plus a per-vector norm.'
mkdir -p /tmp/mote-tq
run() {
    kv=$1
    out=/tmp/mote-tq/$kv.json
    log=/tmp/mote-tq/$kv.log
    "$ROOT/mote" "$GGUF" --no-vision --kv-tq "$kv" --no-agent --port "$PORT" >"$log" 2>&1 &
    pid=$!
    ok=0
    i=0
    while [ $i -lt 180 ]; do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        i=$((i + 1)); sleep 1
    done
    if [ "$ok" != 1 ]; then
        echo "== kv-tq $kv failed to serve; log:"; cat "$log"; kill "$pid" 2>/dev/null || true; exit 1
    fi
    model=$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'content-type: application/json' \
        -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":1024,\"temperature\":0}" \
        >"$out"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    grep -m1 -o '([0-9]* token context' "$log" || true
}
run 0
run 6
python3 - <<'PY'
import json
a = json.load(open('/tmp/mote-tq/0.json'))['choices'][0]['message']['content']
b = json.load(open('/tmp/mote-tq/6.json'))['choices'][0]['message']['content']
print('\n--- fp16 KV ---\n' + a.strip())
print('\n--- --kv-tq 6 ---\n' + b.strip())
aw, bw = set(a.split()), set(b.split())
print(f'\nshared content words: {len(aw & bw)}/{len(aw | bw)}')
print('Close but not identical is the expected result; a different answer or a failed load is not.')
PY