// The engine in the browser: mote.wasm on the WebGPU runtime (runtime.js).
// Both a local File and a static HTTP range server provide read(at, len).
import { startGpu } from './runtime.js';

const enc = new TextEncoder();
const HEADER_CAP = 16 << 20; // a shard's header (its metadata and tensor directory) is far under this

let ex = null;
let decoder = null;
let onDelta = null;

// Copies `bytes` into wasm memory; returns the pointer (free it with ex.free).
function toWasm(bytes) {
  const p = ex.alloc(bytes.length);
  if (!p) throw new Error('wasm out of memory');
  new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes);
  return p;
}

// A shard served at `url`, read with HTTP Range requests (its size from the HEAD).
export async function httpEntry(name, url) {
  const head = await fetch(url, { method: 'HEAD' });
  const size = head.ok ? Number(head.headers.get('Content-Length')) : 0;
  return {
    name,
    size,
    async read(at, len) {
      const res = await fetch(url, { headers: { Range: `bytes=${at}-${at + len - 1}` } });
      if (res.status !== 206 && !(res.ok && at === 0 && len === size)) {
        await res.body?.cancel();
        throw new Error('Expected HTTP range support for ' + name);
      }
      return res.arrayBuffer();
    },
  };
}

// Open the device and add the GGUF headers in the caller's order.
export async function open(shards, log, tensor) {
  const wasm = await fetch(new URL('./mote.wasm', import.meta.url));
  if (!wasm.ok) throw new Error('Build the browser engine with ./build.sh wasm -Doptimize=ReleaseFast');
  const gpu = await startGpu(log, { kernelsUrl: '../kernels/webgpu/', tensor });
  const { instance } = await WebAssembly.instantiate(await wasm.arrayBuffer(), gpu.imports);
  ex = instance.exports;
  gpu.setMemory(ex.memory);
  for (const shard of shards) {
    gpu.files.set(shard.name, shard);
    const header = new Uint8Array(await shard.read(0, Math.min(shard.size, HEADER_CAP)));
    const name = enc.encode(shard.name);
    const np = toWasm(name);
    const hp = toWasm(header);
    const ok = ex.addShard(np, name.length, hp, header.length);
    ex.free(np, name.length);
    ex.free(hp, header.length);
    if (!ok) throw new Error('addShard failed for ' + shard.name);
  }
  return { ex, gpu };
}

export async function load(shards, log) {
  const { gpu } = await open([...shards].sort((a, b) => a.name.localeCompare(b.name)), log);
  gpu.setToken((id) => {
    const p = ex.tokenBytes(id);
    const text = decoder.decode(new Uint8Array(ex.memory.buffer, p, ex.tokenLen(id)), { stream: true });
    if (text) onDelta(text);
  });
  if (!ex.initGpu()) throw new Error('initGpu failed');
  if (!(await WebAssembly.promising(ex.loadModel)())) throw new Error('loadModel failed');
}

export function encode(text, special = false) {
  const bytes = enc.encode(text);
  const p = toWasm(bytes);
  const n = ex.encodeText(p, bytes.length, special);
  ex.free(p, bytes.length);
  if (!n && bytes.length) throw new Error('Could not tokenize message');
  return new Uint32Array(ex.memory.buffer, ex.promptIds(), n).slice();
}

// Generates a reply to `prompt` (control tokens in it are read as such), greedy, up to `max` tokens. `onText` gets
// each piece of the reply as it is decoded. Resolves to { tokens, seconds }.
export async function generate(prompt, max, onText) {
  const bytes = enc.encode(prompt);
  const p = toWasm(bytes);
  ex.encodePrompt(p, bytes.length);
  ex.free(p, bytes.length);
  decoder = new TextDecoder();
  onDelta = onText;
  const t0 = performance.now();
  const tokens = await WebAssembly.promising(ex.generate)(max, 0, 0, 1, 1n);
  const seconds = (performance.now() - t0) / 1000;
  const tail = decoder.decode();
  if (tail) onText(tail);
  return { tokens, seconds };
}
