// LFM3-Audio-2B. The two GGUFs stay on the GPU, with one shared scratch
// buffer. Positions (including audio rows) advance only in their own trunk.
import { open, encode, httpEntry } from './engine.js';
import { fileEntry } from './runtime.js';

const CTX = 4096, CHUNK = 32, MAX_SLOTS = 512, CODEC_CHUNK = 4;
export const android = navigator.userAgentData?.platform === 'Android' || /\bAndroid\b/i.test(navigator.userAgent);
// Keep Android prefill to one batch of four rows. The codec and depth
// networks still need scratch for their full 24 and 12 rows respectively.
const INPUT_ROWS = android ? 4 : CHUNK;
const MAX_GROUPS = 4096, MAX_DISPATCHES = 16;
// Keep a reply's worth of extra rows so rewinding unplayed speech
// leaves the entire preceding attention and convolution window intact.
const KV_ROWS = CTX + MAX_SLOTS + CHUNK;
// A pinned voice, the sentence it reads aloud and up to MAX_SLOTS of speech.
const READ_ROWS = 1024;
// To its closing mark, but not that of an abbreviation, and not too short
// to be read well. Without a mark it is cut when it gets long.
const SENTENCE = /^.{12,}?(?<!\b(?:Mr|Mrs|Ms|Dr|St|Jr|vs|[A-Z]))[.!?…]["”’)]*(?=\s)|^.{250,}?(?=\s)/s;
const STRIDE = 1280, LOOKAHEAD = 400-160;
const PCM_WINDOW = CHUNK*STRIDE + LOOKAHEAD;
const MEL_FRAMES = CHUNK*8;
const LANG = '', ENC = 'a.', DEPTH = 'a.gen.code.', WAVE = 'a.gen.wav.tfm.';
const FIRST_CONTROL = 124893, EOS = 124900, TEXT_END = 125014, AUDIO_EOS = 2016;
const NO_THOUGHTS = [124901,124902]; // <think></think>, a direct answer
const ceil = (n, d) => Math.ceil(n / d);

const liquid = { author: 'LiquidAI', revision: '16545e15b5d3a32fb419bc7a35a5874eff7ff830' };
const community = { author: 'NANI-Nithin', revision: '9165169034d8bcbc81c231e772bf43cd77ab94f6' };
const models = {
  Q4_0: { ...liquid, size: 1049613856 },
  IQ2_M: { ...community, size: 671154784 },
  IQ1_S: { ...community, size: 487084640 },
};
const projector = { ...liquid, name: 'mmproj-LFM3-Audio-2B-Q4_0.gguf', size: 179553536 };
const hubUrl = f => `https://huggingface.co/${f.author}/LFM3-Audio-2B-GGUF/resolve/${f.revision}/${f.name}`;
const names = type => ['','mmproj-'].map(prefix => prefix+'LFM3-Audio-2B-'+type+'.gguf');

// Only an explicit download may contact the Hub. Keep the pair in
// origin-private storage so subsequent visits need no remote requests.
export async function browserFiles(type, progress) {
  if (!Object.hasOwn(models,type)) return null;
  const files = [{ ...models[type], name: names(type)[0] }, projector];
  const total = models[type].size + projector.size;
  const root = await navigator.storage?.getDirectory?.().catch(() => null);
  if (!root || !globalThis.FileSystemFileHandle?.prototype.createWritable) {
    if (!progress) return null;
    return Promise.all(files.map(f => httpEntry(f.name, hubUrl(f))));
  }
  const options = { create: !!progress };
  const entries = [];
  let received = 0, downloading = false;
  for (const f of files) {
    const { name, size, revision } = f;
    const dir = await root.getDirectoryHandle('lfm3-'+revision, options);
    const handle = await dir.getFileHandle(name, options);
    let file = await handle.getFile();
    if (file.size !== size) {
      if (!progress) return null;
      downloading = true;
      const response = await fetch(hubUrl(f), { credentials: 'omit', referrerPolicy: 'no-referrer' });
      if (!response.ok) throw new Error('Hugging Face download failed (HTTP '+response.status+')');
      const meter = new TransformStream({
        transform(chunk, controller) {
          received += chunk.byteLength;
          progress(received/total);
          controller.enqueue(chunk);
        },
      });
      await response.body.pipeThrough(meter).pipeTo(await handle.createWritable());
      file = await handle.getFile();
      if (file.size !== size) throw new Error('Incomplete download of '+name);
    } else received += file.size;
    entries.push(fileEntry(file));
  }
  if (downloading) progress(1);
  return entries;
}

export async function cachedFiles() {
  let type = 'Q4_0';
  try { type = localStorage.getItem('mote.lfm') || type; } catch {}
  const cached = await browserFiles(type).catch(() => null);
  if (cached) return cached;
  // Only the development server exposes the local Hugging Face cache.
  if (!['127.0.0.1','localhost','[::1]'].includes(location.hostname)) return null;
  for (const type of ['Q8_0','Q4_K_M','Q4_0']) {
    const files = await Promise.all(names(type).map(name => httpEntry(name,'/models/'+name)));
    if (files.every(f => f.size > 0)) return files;
  }
  return null;
}

// By default the model answers in interleaved text and speech, in the
// female voice it converses with. With `voice` ('male' or 'female') it
// writes its answer and reads it aloud by speech synthesis. `pin` is
// { text, codes } of speech in that voice, 12 codes per 80 ms. Every
// sentence goes on from it, so that the same person reads them all.
// `examples` are [question, answer] pairs, which every conversation starts
// after as if they had been said.
export async function loadLfm(files, progress = () => {}, options = {}) {
  const tensors = new Map();
  let failure;
  const log = msg => { failure = new Error(msg); };
  const { ex, gpu } = await open(files, log, (name, file, offset, size, type, k, n) => {
    if (offset + size > files[file].size) throw new Error('Truncated GGUF at ' + name);
    if (![0,2,8,10,12,13,14,16,19,21,22].includes(type)) throw new Error('Unsupported GGUF type '+type+' in '+name);
    tensors.set(name, { file, at: offset, size, type, k, n });
  });
  const { device } = gpu;
  try {
    if (!ex.loadLfm()) throw failure || new Error('Could not open LFM3-Audio');
    device.lost.then(info => log('WebGPU device lost. ' + info.message));
    return await createModel(ex, device, files, tensors, progress, options, () => { if (failure) throw failure; });
  } catch (err) {
    device.destroy();
    throw err;
  }
}

// Keep each layer and its history in one bind group, including both
// Q/K scales and each bias/weight pair. Only the tied vocabulary can
// exceed a whole binding on its own. Split it on complete token rows.
function weightPages(tensors, cache, limit) {
  const units = new Map();
  const sorted = [...tensors].sort(([,a],[,b]) => a.file-b.file || a.at-b.at);
  for (const [name,t] of sorted) {
    if (name === 'token_embd.weight') {
      const stride = t.size / t.n;
      const rows = Math.floor((limit-4)/stride);
      if (!rows || stride%4) throw new Error('Invalid vocabulary row size');
      const parts = [];
      for (let first = 0; first < t.n; first += rows) {
        const n = Math.min(t.n-first,rows);
        const part = { ...t, first, n, at: t.at+first*stride, size: n*stride };
        parts.push(part);
        units.set(name+first, [part]);
      }
      t.parts = parts;
      continue;
    }
    const block = name.match(/^(?:.*\.)?blk\.\d+\./)?.[0];
    const key = block || (name === DEPTH+'mask_embd' ? DEPTH+'embd' : name.replace(/\.(weight|bias)$/, ''));
    if (!units.has(key)) units.set(key, []);
    units.get(key).push(t);
  }
  const pages = [];
  let page;
  for (const [key,unit] of units) {
    const bytes = unit.reduce((n,t) => n+t.size, 0);
    const histories = cache.get(key) || [];
    const extra = histories.reduce((n,h) => n+h.words, 0);
    if (bytes+4 > limit || extra*4 > limit) throw new Error(key+' exceeds the GPU limit of '+Math.floor(limit/1048576)+' MiB');
    if (!page || page.size+bytes > limit || (page.words+extra)*4 > limit) {
      // Offset zero is the shader sentinel for an absent bias.
      page = { size: 4, words: 0, runs: [] };
      pages.push(page);
    }
    for (const h of histories) {
      h.offset = page.words;
      page.words += h.words;
    }
    for (const t of unit) {
      t.page = page;
      t.offset = page.size/4;
      const last = page.runs.at(-1);
      if (last && last.file === t.file && last.at+last.size === t.at) last.size += t.size;
      else page.runs.push({ file: t.file, at: t.at, dst: page.size, size: t.size });
      page.size += t.size;
    }
  }
  return pages;
}

async function createModel(ex, device, files, tensors, progress, { system = 'Respond with interleaved text and audio.', voice, pin, sampling, examples = [] }, check) {
  const { STORAGE, COPY_DST, COPY_SRC, UNIFORM, MAP_READ } = GPUBufferUsage;
  const buffer = (size, usage) => device.createBuffer({ size, usage });
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  const queue = device.queue;
  const tensor = name => {
    const t = tensors.get(name);
    if (!t) throw new Error('Missing tensor ' + name);
    return t;
  };
  // Select the page for the next dispatch. Operations without weights
  // reuse the preceding binding (in particular, attend follows rope).
  function bind(t) {
    group = t.page.group;
    return t.offset;
  }
  const w = name => bind(tensor(name + '.weight'));
  const bias = name => tensors.get(name + '.bias')?.offset || 0;

  // Activations, recurrent state and KV storage. The four trunks share
  // all temporary rows, but never each other's persistent state.
  let words = 0;
  const reserve = count => { const at = words; words += count; return at; };
  const x = reserve(CHUNK*2048), tmp = reserve(CHUNK*2048), y = reserve(CHUNK*2048);
  const u = reserve(CHUNK*7680), v = reserve(CHUNK*7680);
  const k = reserve(CHUNK*512), value = reserve(CHUNK*512), gate = reserve(CHUNK*32);
  const ids = reserve(CHUNK*12), logits = reserve(128000), scores = reserve(500), indices = reserve(500);
  // `best` holds two. Four keep the rows after it aligned for `quads` in lfm3.wgsl.
  const best = reserve(4), projected = reserve(12*1024), codes = reserve(CODEC_CHUNK*12);
  const mel = reserve(MEL_FRAMES*128);
  const convA = reserve(MEL_FRAMES/2*64*256), convB = reserve(MEL_FRAMES/4*32*256);
  const cache = new Map();
  for (const [prefix, layers, capacity] of [[LANG,24,KV_ROWS],[ENC,17,32+CHUNK],[DEPTH,3,12],[WAVE,8,30+CODEC_CHUNK*6]]) {
    for (let i = 0; i < layers; i++) {
      const b = prefix + 'blk.' + i + '.';
      const attn = tensors.get(b + 'attn_k.weight');
      const conv = tensors.get(b + (prefix ? 'conv_dw' : 'shortconv.conv') + '.weight');
      const window = prefix === LANG && i%4 === 0 ? 256+MAX_SLOTS+CHUNK : capacity;
      const rows = [attn ? window : conv.k + (prefix === LANG ? MAX_SLOTS : 0)];
      if (voice && prefix === LANG) rows.push(attn ? Math.min(window,READ_ROWS) : conv.k);
      cache.set(b, rows.map(n => ({ words: n * (attn ? attn.n*2 : conv.n), rows: n })));
    }
  }
  const pages = weightPages(tensors, cache, limit);
  const state = buffer(words*4, STORAGE | COPY_DST | COPY_SRC);
  const params = new Uint32Array(1024*64); // 256-byte dynamic offsets
  const uniforms = buffer(params.byteLength, UNIFORM | COPY_DST);
  const readback = buffer(128000*4, MAP_READ | COPY_DST);
  const bindings = device.createBindGroupLayout({
    entries: ['read-only-storage','storage','uniform','storage','read-only-storage'].map((type,binding) => ({
      binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset: binding === 2 },
    })),
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bindings] });
  const reductions = device.features.has('subgroups') ? 'lfm3-subgroups' : 'lfm3-workgroup';
  const sources = await Promise.all([reductions, 'lfm3'].map(async name => {
    const shader = await fetch(new URL('../kernels/webgpu/' + name + '.wgsl', import.meta.url));
    if (!shader.ok) throw new Error('Cannot load ' + name + '.wgsl');
    return shader.text();
  }));
  const module = device.createShaderModule({ code: sources.join('\n') });
  for (const m of (await module.getCompilationInfo()).messages) {
    if (m.type === 'error') throw new Error(`lfm3.wgsl line ${m.lineNum} ${m.message}`);
  }
  const pipes = {};
  const kernels = ['embed','norm','swiglu','conv','rope','attend','best',
                   'slots','fsq','upsample','downsample','mixChannels','gelu','q4Rows','q4Row'];
  async function compile(name, entryPoint, constants = {}) {
    pipes[name] = await device.createComputePipelineAsync({ layout, compute: { module, entryPoint, constants } });
  }
  // A pair of short audio rows fits the same 2,048-weight budget as
  // one language row. Only compile the variants present in these GGUFs.
  const paired = t => android && t.k <= 1024;
  const linearKey = (t,batch) => `linear${t.type}/${batch}` + (paired(t) ? 'x2' : '');
  const variants = new Set();
  const compiling = kernels.map(name => compile(name, name));
  for (const t of tensors.values()) for (const batch of [1,4]) {
    const key = linearKey(t,batch);
    if (variants.has(key)) continue;
    variants.add(key);
    compiling.push(compile(key, 'linear', { ty: t.type, batch, paired: paired(t) }));
  }
  await Promise.all(compiling);
  const tables = buffer(ex.iqTableSize(), STORAGE | COPY_DST);
  queue.writeBuffer(tables, 0, ex.memory.buffer, ex.iqTableData(), tables.size);
  const upload = android ? 4<<20 : 16<<20;
  const total = pages.reduce((n,p) => n+p.size-4, 0);
  let sent = 0;
  for (const page of pages) {
    const weights = buffer(page.size, STORAGE | COPY_DST);
    const history = buffer(Math.max(4,page.words*4), STORAGE);
    for (const run of page.runs) for (let i = 0; i < run.size; i += upload) {
      const n = Math.min(run.size - i, upload);
      const file = files[run.file];
      const bytes = await file.read(run.at+i, n);
      if (bytes.byteLength !== n) throw new Error('Incomplete read of ' + file.name);
      queue.writeBuffer(weights, run.dst+i, bytes);
      sent += n;
      progress(sent / total);
      if (android || sent % (64<<20) < n) await queue.onSubmittedWorkDone();
      check();
    }
    page.group = device.createBindGroup({ layout: bindings, entries: [
      { binding: 0, resource: { buffer: weights } },
      { binding: 1, resource: { buffer: state } },
      { binding: 2, resource: { buffer: uniforms, size: 64 } },
      { binding: 3, resource: { buffer: history } },
      { binding: 4, resource: { buffer: tables } },
    ] });
  }
  await queue.onSubmittedWorkDone();
  check();

  let group, remaining, dispatches;
  const commands = [];
  function begin() {
    commands.length = 0;
    remaining = MAX_GROUPS;
    dispatches = 0;
  }
  function record(name, grid, cost, values) {
    const split = android && cost > remaining;
    if (android) {
      if (cost > MAX_GROUPS) throw new Error('GPU dispatch too large for Android: ' + name);
      if (split) {
        remaining = MAX_GROUPS;
        dispatches = 0;
      }
      remaining -= cost;
      if (++dispatches === MAX_DISPATCHES) remaining = 0;
    }
    params.set(values, commands.length*64);
    commands.push({ pipeline: pipes[name], group, grid, split });
  }
  function cmd(name, grid, ...values) {
    record(name, grid, grid[0] * (grid[1] ?? 1) * (grid[2] ?? 1), values);
  }
  // A pass boundary alone doesn't drain the GPU queue. On Android, wait
  // before encoding the next batch. All batches share one uniform upload.
  async function submit(signal, at = 0, count = 0) {
    queue.writeBuffer(uniforms, 0, params, 0, commands.length*64);
    for (let i = 0; i < commands.length;) {
      signal?.throwIfAborted();
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      do {
        const c = commands[i];
        pass.setPipeline(c.pipeline);
        pass.setBindGroup(0, c.group, [i*256]);
        pass.dispatchWorkgroups(...c.grid);
        i++;
      } while (i < commands.length && !commands[i].split);
      pass.end();
      const read = count && i === commands.length;
      if (read) encoder.copyBufferToBuffer(state, at*4, readback, 0, count*4);
      queue.submit([encoder.finish()]);
      if (android && !read) {
        await queue.onSubmittedWorkDone();
        check();
      }
    }
    if (!count) return;
    await readback.mapAsync(GPUMapMode.READ, 0, count*4);
    const result = new Float32Array(readback.getMappedRange(0, count*4)).slice();
    readback.unmap();
    check();
    return result;
  }
  function linear(name, src, dst, rows, heads = false) {
    const t = tensor(name + '.weight');
    const batch = !heads && (rows >= 4 || (android && rows > 1)) ? 4 : 1;
    // Android's budget below counts the work of the other kernel.
    if (t.type === 2 && t.n%4 === 0 && !heads && !t.parts && !android) {
      const values = [bind(t), t.k, t.n, 0, src, dst, bias(name), 0, rows];
      if (batch === 4) cmd('q4Rows', [ceil(t.n,32),ceil(rows,16)], ...values);
      else cmd('q4Row', [t.n/4,rows], ...values);
      return;
    }
    const height = ceil(rows,batch);
    const channels = paired(t) ? 2 : 1;
    const pipeline = linearKey(t,batch);
    // Account for the widest feed-forward rows (7,680 weights).
    const cost = height * ceil(t.k*channels,2048);
    // Tile output channels, keeping the full row stride for biases,
    // codebook heads and all rows of a batched projection.
    for (const part of t.parts || [t]) {
      const { k, n } = part;
      for (let first = 0; first < n;) {
        // Fill the tail of the current batch before starting a fresh one.
        const room = remaining >= cost ? remaining : MAX_GROUPS;
        const width = android ? Math.min(Math.floor(room/cost),ceil(n-first,channels)) : n;
        record(pipeline, [Math.min(width,64000),height,ceil(width,64000)], width*cost,
            [bind(part), k, n, first, src, dst+(part.first || 0), bias(name), heads ? n : 0, rows]);
        first += width*channels;
      }
    }
  }
  function norm(name, src, dst, d, rows, residual = false, stride = 0) {
    cmd('norm', [rows], name ? w(name) : 0, src, dst, d, +residual, +!!name, bias(name), stride);
  }

  // Full/sliding language attention, causal audio encoder/codec and
  // bidirectional depth attention use the same operators.
  function trunk(prefix, layers, d, rows, pos, window, context = 0) {
    const lang = prefix === LANG;
    for (let i = 0; i < layers; i++) {
      const b = prefix + 'blk.' + i + '.';
      const memory = cache.get(b)[context];
      norm(b + (lang ? 'attn_norm' : 'ln1'), x, tmp, d, rows);
      if (tensors.has(b + 'attn_q.weight')) {
        const hd = tensor(b + 'attn_q_norm.weight').k;
        const heads = d/hd, kv = tensor(b + 'attn_k.weight').n/hd;
        const slide = lang && i%4 === 0;
        linear(b + 'attn_q', tmp, u, rows);
        linear(b + 'attn_k', tmp, k, rows);
        linear(b + 'attn_v', tmp, value, rows);
        if (prefix !== ENC) linear(b + 'attn_gate', tmp, gate, rows);
        cmd('rope', [heads+kv,rows], u,k,value,memory.offset, hd,heads,kv,pos,
            w(b+'attn_q_norm'),w(b+'attn_k_norm'), slide ? 10000 : 1000000, lang && !slide ? hd/4 : hd/2,memory.rows);
        cmd('attend', [heads,rows], u,memory.offset,prefix === ENC ? 0 : gate,v, hd,heads,kv,pos, slide ? 256 : window,rows,memory.rows);
        linear(b + (lang ? 'attn_output' : 'attn_out'), v, y, rows);
      } else {
        const filter = tensor(b + (lang ? 'shortconv.conv' : 'conv_dw') + '.weight');
        linear(b + (lang ? 'shortconv.in_proj' : 'conv_pw1'), tmp, u, rows);
        cmd('conv', [d/128], bind(filter),u,v,memory.offset, d,filter.k,rows,pos,memory.rows);
        linear(b + (lang ? 'shortconv.out_proj' : 'conv_pw2'), v, y, rows);
      }
      const sandwich = lang || prefix === WAVE;
      norm(sandwich ? b + (lang ? 'post_attention_norm' : 'attn_post_norm') : null, y, x, d, rows, true);
      norm(b + (lang ? 'ffn_norm' : 'ln2'), x, tmp, d, rows);
      linear(b + 'ffn_gate', tmp, u, rows);
      linear(b + 'ffn_up', tmp, v, rows);
      cmd('swiglu', [rows*tensor(b + 'ffn_up.weight').n/128], u,v);
      linear(b + 'ffn_down', u, y, rows);
      norm(sandwich ? b + (lang ? 'post_ffw_norm' : 'ffn_post_norm') : null, y, x, d, rows, true);
    }
    norm(prefix + (prefix === ENC ? 'post_ln' : 'output_norm'), x, tmp, d, rows);
  }

  // The conversation, and the sentence being read aloud.
  const chat = { id: 0, position: 0 }, reader = { id: 1, position: 0 };
  // The final normalized row feeds either the tied text head or depth
  // projection. The audio encoder's projected rows bypass token lookup.
  async function forward(input, rows, next, signal, context = chat) {
    if (input) {
      const frame = input instanceof Float32Array;
      queue.writeBuffer(state, ids*4, frame ? input : Float32Array.from(input));
      begin();
      const table = tensor(frame ? DEPTH+'out_embd.weight' : 'token_embd.weight');
      for (const part of table.parts || [table]) {
        cmd('embed', [4,rows], bind(part),ids,x,frame ? 12 : 1,table.type,part.first || 0,part.n);
      }
    }
    trunk(LANG, 24, 2048, rows, context.position, CTX, context.id);
    const hidden = tmp + (rows-1)*2048;
    let token;
    if (next === 'text') {
      linear('token_embd', hidden, logits, 1);
      cmd('best', [500], logits,256,scores,indices,0);
      cmd('best', [1], scores,500,best+1,best,indices);
      token = (await submit(signal,best,1))[0];
    } else {
      if (next === 'audio') linear(DEPTH+'proj_in', hidden, projected, 1);
      await submit(signal);
    }
    context.position += rows;
    return token;
  }

  // One reusable wasm staging area for PCM, mel features or STFT rows.
  const scratch = ex.alloc((PCM_WINDOW + MEL_FRAMES*128)*4);
  if (!scratch) throw new Error('Out of wasm memory');
  const floats = (at, n) => new Float32Array(ex.memory.buffer, scratch+at*4, n);
  function encodeAudio(pcm) {
    let frames = 1 + ceil(Math.max(0,pcm.length-400),160);
    floats(0,pcm.length).set(pcm);
    ex.logMel(scratch, pcm.length, frames, scratch+PCM_WINDOW*4);
    queue.writeBuffer(state, mel*4, floats(PCM_WINDOW,frames*128));
    begin();
    let bins = 128;
    for (const i of [0,2,5]) {
      const name = 'a.conv1d.' + i;
      cmd('downsample', [2,bins/2,ceil(frames,2)], w(name),bias(name),i ? convA : mel,
          i ? convB : convA, bins,frames,i ? 256 : 1);
      bins /= 2;
      frames = ceil(frames,2);
      if (i) {
        const mix = 'a.conv1d.' + (i+1);
        cmd('mixChannels', [2,bins,frames], w(mix),bias(mix),convB,convA,bins);
      }
    }
  }

  // Three stride-2 convolutions read mel frames 8*r-7 through 8*r+7.
  // Recompute one overlapping row, advance both causal trunks once per
  // new row, and only pad the right edge when the microphone turn closes.
  async function listen(input, signal) {
    const pcm = new Float32Array(PCM_WINDOW);
    let len = 0, at = 0;
    async function advance(rows, final) {
      const skip = at ? 1 : 0;
      const n = rows-skip;
      if (n <= 0) return;
      signal?.throwIfAborted();
      encodeAudio(pcm.subarray(0, final ? len : rows*STRIDE+LOOKAHEAD));
      linear('a.pre_encode.out', convA+skip*4096, x, n);
      trunk(ENC, 17, 768, n, at, 32);
      norm('mm.a.mlp.0', tmp, x, 768, n);
      linear('mm.a.mlp.1', x, u, n);
      cmd('gelu', [n*16], u);
      linear('mm.a.mlp.3', u, x, n);
      await forward(null, n, null, signal);
      at += n;
      if (!final) {
        const drop = (rows-1)*STRIDE;
        pcm.copyWithin(0, drop, len);
        len -= drop;
      }
      if (!android) {
        await queue.onSubmittedWorkDone();
        check();
      }
    }
    async function feed(part) {
      signal?.throwIfAborted();
      for (let i = 0; i < part.length;) {
        const capacity = android ? (INPUT_ROWS + (at ? 1 : 0))*STRIDE + LOOKAHEAD : pcm.length;
        const n = Math.min(part.length-i, capacity-len);
        pcm.set(part.subarray(i,i+n),len);
        len += n;
        i += n;
        const ready = Math.floor((len-LOOKAHEAD)/STRIDE);
        if (ready >= (at ? 5 : 4)) await advance(ready, false);
      }
    }
    if (input instanceof Float32Array) await feed(input);
    else await input.pipeTo(new WritableStream({ write: feed }), { signal });
    signal?.throwIfAborted();
    if (!len) throw new Error('Empty audio');
    await advance(ceil(1+ceil(Math.max(0,len-400),160),8), true);
  }

  // MaskGIT. Reveal four randomly chosen codebooks on each of three
  // passes. Each slot has its own tied embedding/head and penalty history.
  async function frame(history, signal, first = false) {
    const order = Array.from({length:12}, (_,i) => i);
    for (let i = 11; i > 0; i--) {
      const j = Math.floor(Math.random()*(i+1));
      [order[i],order[j]] = [order[j],order[i]];
    }
    const result = new Float32Array(12).fill(-1);
    for (let at = 0; at < 12; at += 4) {
      queue.writeBuffer(state, codes*4, result);
      begin();
      const table = tensor(DEPTH+'embd.weight');
      cmd('slots', [2,12], bind(table),projected,codes,x,tensor(DEPTH+'mask_embd').offset,table.type);
      trunk(DEPTH, 3, 1024, 12, 0, 0);
      norm(DEPTH+'head_norm', tmp, x, 1024, 12, false, 1024);
      linear(DEPTH+'embd', x, logits, 12, true);
      const all = await submit(signal,logits,12*2017);
      for (let j = at; j < at+4; j++) {
        const i = order[j];
        const head = all.subarray(i*2017,(i+1)*2017);
        if (first) head[AUDIO_EOS] = -Infinity;
        const code = draw(head, history[i], sampling);
        if (code === AUDIO_EOS) return result.fill(AUDIO_EOS);
        result[i] = code;
      }
    }
    history.add(result);
    return result;
  }

  async function speak(frames, offset, finish, onAudio, signal) {
    const n = frames.length/12;
    if (!n && !offset) return;
    const count = n*6;
    if (n) {
      queue.writeBuffer(state, codes*4, Float32Array.from(frames));
      begin();
      const quant = 'a.gen.wav.quant.first.';
      cmd('fsq', [n], w(quant+'codebook'),codes,u);
      linear(quant+'out_proj', u, v, n);
      linear(WAVE+'in_proj', v, u, n);
      cmd('upsample', [4,count], u,x);
      trunk(WAVE, 8, 512, count, offset*6, 30);
      linear(WAVE+'out_proj', tmp, u, count);
      const spec = await submit(signal,u,count*1282);
      floats(0,spec.length).set(spec);
    }
    const written = ex.synthesize(scratch, count, offset === 0, finish, scratch+PCM_WINDOW*4);
    if (written) await onAudio(floats(PCM_WINDOW,written).slice());
    frames.length = 0;
  }

  const instruct = text => encode('<|startoftext|><|im_start|>system\n'+text+'<|im_end|>\n', true);
  const user = encode('<|im_start|>user\n', true);
  const end = encode('<|im_end|>\n', true);
  const answer = encode('<|im_end|>\n<|im_start|>assistant\n', true);
  const assistant = [...answer, ...(voice ? NO_THOUGHTS : encode('<|mixed_start|>', true))];
  const instructions = [...instruct(system), ...examples.flatMap(([q,a]) => [...user,...encode(q),...assistant,...encode(a),...end])];
  async function prefill(tokens, next, signal, context) {
    let token;
    for (let at = 0; at < tokens.length; at += INPUT_ROWS) {
      signal?.throwIfAborted();
      const chunk = tokens.slice(at, at+INPUT_ROWS);
      token = await forward(chunk, chunk.length, at+INPUT_ROWS >= tokens.length ? next : null, signal, context);
    }
    return token;
  }
  // Each 80 ms speech frame marks a valid end of an assistant prefix.
  // Both language caches are position-indexed; the next turn overwrites
  // any speculative rows beyond the last frame the listener actually heard.
  const marks = [];
  function interrupt(playedSamples) {
    const index = Math.min(marks.length-1, Math.floor(playedSamples/1920));
    const mark = marks[index];
    if (!mark) return 0;
    // Hanging up during a long user utterance can exceed our rewind
    // window. Keep that input and close it at the next turn boundary.
    if (chat.position-mark.at <= MAX_SLOTS) chat.position = mark.at;
    return mark.chars;
  }

  const tokenBytes = token => new Uint8Array(ex.memory.buffer, ex.tokenBytes(token), ex.tokenLen(token));

  const synthesis = voice && [...instruct(`Perform TTS in American English using a ${voice} voice.`), ...user, ...(pin ? encode(pin.text) : [])];
  const speech = [...answer, ...encode('<|audio_start|>', true)];
  // Speech synthesis needs a context of its own with nothing but the text to
  // read. After earlier turns it repeats them or loses the words.
  async function startReading(sentence, signal) {
    reader.position = 0;
    await prefill([...synthesis, ...encode(pin ? ' '+sentence : sentence), ...speech], pin ? null : 'audio', signal, reader);
    const codes = pin ? Float32Array.from(pin.codes) : [];
    for (let at = 0; at < codes.length; at += INPUT_ROWS*12) {
      const rows = codes.subarray(at, at+INPUT_ROWS*12);
      await forward(rows, rows.length/12, at+INPUT_ROWS*12 >= codes.length ? 'audio' : null, signal, reader);
    }
  }

  // Reads each sentence as soon as it is written. Writing goes on between
  // the speech frames, one token each.
  async function readAloud(token, onText, onAudio, signal) {
    const decoder = new TextDecoder();
    const written = [marks[0]]; // where each token ends in the context and in the text
    let text = '', done = false;
    async function write() {
      done = token >= FIRST_CONTROL || written.length > MAX_SLOTS;
      const piece = done ? decoder.decode() : decoder.decode(tokenBytes(token), { stream: true });
      text += piece;
      onText(piece);
      if (done) return;
      token = await forward([token], 1, 'text', signal);
      written.push({ at: chat.position, chars: text.length });
    }
    const heard = chars => written.findLast(w => w.chars <= chars);
    let truncated = false;
    for (let from = 0, to; ; from = to) {
      let sentence;
      while (!(sentence = text.slice(from).match(SENTENCE)?.[0]) && !done) await write();
      sentence ??= text.slice(from);
      to = from + sentence.length;
      if (!/[\p{L}\p{N}]/u.test(sentence)) {
        if (to === text.length && done) break;
        continue;
      }
      await startReading(sentence.trim(), signal);
      const history = createHistory(sampling), frames = [], start = marks.length;
      let n = 0, spoken = 0;
      for (; n < MAX_SLOTS; n++) {
        const row = await frame(history, signal, n === 0);
        signal?.throwIfAborted();
        if (row[0] === AUDIO_EOS) break;
        frames.push(...row);
        // About 15 characters a second, until the sentence has its real length.
        marks.push(heard(Math.min(to, from + 1.2*(n+1))));
        await forward(row, 1, 'audio', signal, reader);
        if (frames.length === CODEC_CHUNK*12) {
          await speak(frames, spoken, false, onAudio, signal);
          spoken += CODEC_CHUNK;
        }
        if (!done) await write();
      }
      truncated ||= n === MAX_SLOTS;
      for (let i = 0; i < n; i++) marks[start+i] = heard(from + (to-from)*(i+1)/n);
      await speak(frames, spoken, true, onAudio, signal);
      signal?.throwIfAborted();
    }
    check();
    return { truncated: truncated || token < FIRST_CONTROL };
  }

  async function reply(input, { onText, onAudio, signal }) {
    marks.length = 0;
    marks.push({ at: chat.position, chars: 0 });
    const audio = typeof input !== 'string';
    const prefix = [...(chat.position ? end : instructions), ...user];
    if (!audio) prefix.push(...encode(input));
    if (audio) {
      await prefill(prefix, null, signal);
      await listen(input, signal);
    }
    let token = await prefill(audio ? assistant : [...prefix,...assistant], 'text', signal);
    marks[0].at = chat.position;
    if (voice) return readAloud(token, onText, onAudio, signal);
    let chars = 0;
    const decoder = new TextDecoder();
    const history = createHistory(sampling);
    const frames = [];
    let spoken = 0, textDone = false, speaking = false, left = 6;
    let slot = 0;
    for (; slot < MAX_SLOTS; slot++) {
      signal?.throwIfAborted();
      let row;
      if (speaking) {
        row = await frame(history, signal);
        signal?.throwIfAborted();
        if (row[0] === AUDIO_EOS) {
          await forward(row, 1, null, signal);
          break;
        }
        frames.push(...row);
      } else {
        if (token === EOS) break;
        if (token === TEXT_END) {
          textDone = speaking = true;
        } else {
          const piece = decoder.decode(tokenBytes(token), { stream: true });
          chars += piece.length;
          onText(piece);
        }
        row = [token];
      }
      if (!textDone && --left === 0) {
        speaking = !speaking;
        left = speaking ? 12 : 6;
      }
      token = await forward(row, 1, speaking ? 'audio' : 'text', signal);
      if (row instanceof Float32Array) {
        marks.push({ at: chat.position, chars });
        if (frames.length === CODEC_CHUNK*12) {
          await speak(frames, spoken, false, onAudio, signal);
          spoken += CODEC_CHUNK;
        }
      }
    }
    signal?.throwIfAborted();
    onText(decoder.decode());
    await speak(frames, spoken, true, onAudio, signal);
    check();
    return { truncated: slot === MAX_SLOTS };
  }
  return { reply, interrupt, reset() { chat.position = 0; marks.length = 0; }, close() { device.destroy(); } };
}

// How often each codebook used each code in the last `window` frames.
function createHistory({ window = CTX } = {}) {
  const counts = Array.from({length:12}, () => new Uint16Array(2017));
  const rows = [];
  counts.add = row => {
    row.forEach((code,i) => counts[i][code]++);
    if (rows.push(row) > window) rows.shift().forEach((code,i) => counts[i][code]--);
  };
  return counts;
}

// Partition the logits once instead of sorting the vocabulary for each of
// 12 codebooks. `top` 0 keeps every code.
function draw(logits, seen, { temperature = 1, top = 128, penalty = 1.1 } = {}) {
  const ids = new Uint16Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    ids[i] = i;
    if (seen[i]) logits[i] *= logits[i] < 0 ? penalty : 1/penalty;
  }
  const count = top || ids.length;
  let lo = 0, hi = ids.length-1;
  while (top && lo < hi) {
    const pivot = logits[ids[(lo+hi)>>1]];
    let i = lo, j = hi;
    while (i <= j) {
      while (logits[ids[i]] > pivot) i++;
      while (logits[ids[j]] < pivot) j--;
      if (i <= j) {
        const tmp = ids[i]; ids[i++] = ids[j]; ids[j--] = tmp;
      }
    }
    if (j >= count-1) hi = j;
    else if (i <= count-1) lo = i;
    else break;
  }
  let high = -Infinity;
  for (let i = 0; i < count; i++) high = Math.max(high,logits[ids[i]]);
  let sum = 0;
  for (let i = 0; i < count; i++) sum += (logits[ids[i]] = Math.exp((logits[ids[i]] - high) / temperature));
  let r = Math.random()*sum;
  for (let i = 0; i < count; i++) if ((r -= logits[ids[i]]) <= 0) return ids[i];
  throw new Error('Invalid LFM speech logits');
}
