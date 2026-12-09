// The engine in the browser: mote.wasm on the WebGPU runtime (runtime.js). No server: the model's shards are the
// File objects the page was given, read through the File API.
import { startGpu } from './runtime.js';

const enc = new TextEncoder();
const HEADER_CAP = 16 << 20; // a shard's header (its metadata and tensor directory) is far under this

let ex = null;
let gpu = null;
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
  const size = Number((await fetch(url, { method: 'HEAD' })).headers.get('Content-Length'));
  return {
    name,
    size,
    read: async (at, len) => (await fetch(url, { headers: { Range: `bytes=${at}-${at + len - 1}` } })).arrayBuffer(),
  };
}

// Starts the GPU and the engine, then adds the shards (entries: { name, size, read(at, len) }) and loads the model.
export async function load(shards, log) {
  gpu = await startGpu(log, { kernelsUrl: '../kernels/webgpu/' });
  const { instance } = await WebAssembly.instantiate(await (await fetch('mote.wasm')).arrayBuffer(), gpu.imports);
  ex = instance.exports;
  gpu.setMemory(ex.memory);
  gpu.setToken((id) => {
    const p = ex.tokenBytes(id);
    const text = decoder.decode(new Uint8Array(ex.memory.buffer, p, ex.tokenLen(id)), { stream: true });
    if (text) onDelta(text);
  });
  if (!ex.initGpu()) throw new Error('initGpu failed');
  for (const shard of [...shards].sort((a, b) => a.name.localeCompare(b.name))) {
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
  if (!(await WebAssembly.promising(ex.loadModel)())) throw new Error('loadModel failed');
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
