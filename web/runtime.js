// The page's half of the browser engine: WebGPU, the kernel sources, and the files the engine reads (the model's
// shards). mote.wasm reaches these through the `gpu` and `page` imports declared in src/web_gpu.zig.
//
// A dispatch record is REC u32 words, written by the engine's Commands (src/web_gpu.zig `Batch`):
//   [0]        module handle (1-based)
//   [1..3]     workgroups per axis
//   [4..6]     threads per workgroup, given to the shader as the overrides WG_X, WG_Y, WG_Z
//   [7+2s]     buffer handle bound at slot s (NONE: unbound), [8+2s] its byte offset
// Slot s is storage binding s, 0..8; the codebook tables are binding 9 in every kernel.

const REC = 25;
const SLOTS = 9;
const TABLES = 9;
const NONE = 0xffffffff;
const CHUNK = 4096; // dispatches recorded into one command encoder

export async function startGpu(log, { kernelsUrl, tensor }) {
  if (!navigator.gpu) throw new Error('WebGPU is off in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  // LFM uses its own f32 kernels. A whole 32-thread workgroup can
  // reduce with subgroup operations only when it fits in one subgroup.
  const features = [];
  if (tensor) {
    if (adapter.features.has('subgroups') && adapter.info?.subgroupMinSize >= 32) features.push('subgroups');
  } else {
    if (!adapter.features.has('shader-f16')) throw new Error('this WebGPU adapter has no shader-f16');
    features.push('shader-f16');
  }
  const limits = adapter.limits;
  const device = await adapter.requestDevice({
    requiredFeatures: features,
    requiredLimits: {
      maxBufferSize: limits.maxBufferSize,
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxStorageBuffersPerShaderStage: Math.min(limits.maxStorageBuffersPerShaderStage, SLOTS + 1),
      maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX: limits.maxComputeWorkgroupSizeX,
    },
  });
  device.addEventListener('uncapturederror', (e) => log('GPU error: ' + e.error.message));

  const U = GPUBufferUsage;
  // The LFM kernels provide their own layout. Even creating the Qwen
  // layout would fail on devices limited to eight storage bindings.
  const layout = tensor ? null : device.createBindGroupLayout({
    entries: [
      ...Array.from({ length: SLOTS }, (_, s) => ({ binding: s, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } })),
      { binding: TABLES, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const pipelineLayout = layout && device.createPipelineLayout({ bindGroupLayouts: [layout] });
  // WebGPU rejects a writable buffer bound twice in a dispatch, so each unbound slot has its own dummy.
  const dummies = layout && Array.from({ length: SLOTS }, () => device.createBuffer({ size: 16, usage: U.STORAGE }));

  const buffers = []; // handle -> GPUBuffer
  const modules = []; // handle - 1 -> GPUShaderModule
  const moduleByKey = new Map(); // "kernel|macros" -> handle
  const pipelines = new Map(); // "module|wx,wy,wz" -> GPUComputePipeline
  const shaderText = new Map(); // kernel file -> WGSL text
  let tables = 0;
  let memory = null;
  let onToken = null;
  const bytes = (ptr, len) => new Uint8Array(memory.buffer, ptr, len);
  const text = (ptr, len) => new TextDecoder().decode(bytes(ptr, len));

  async function shader(name) {
    if (!shaderText.has(name)) {
      const res = await fetch(`${kernelsUrl}${name}.wgsl`);
      if (!res.ok) throw new Error(`no kernel ${name}`);
      shaderText.set(name, await res.text());
    }
    return shaderText.get(name);
  }

  function pipelineFor(module, wg) {
    const key = `${module}|${wg[0]},${wg[1]},${wg[2]}`;
    let p = pipelines.get(key);
    if (!p) {
      p = device.createComputePipeline({
        layout: pipelineLayout,
        compute: {
          module: modules[module - 1],
          entryPoint: 'main',
          constants: { WG_X: wg[0], WG_Y: wg[1], WG_Z: wg[2] },
        },
      });
      pipelines.set(key, p);
    }
    return p;
  }

  // Records `n` dispatches from the engine's records at `recs`, in chunks of one encoder each (the queue keeps them in
  // order). WebGPU runs the dispatches of a pass in order, with each one's writes visible to the next.
  function submit(recs, n) {
    const words = new Uint32Array(memory.buffer, recs, n * REC);
    for (let at = 0; at < n; at += CHUNK) {
      const count = Math.min(CHUNK, n - at);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (let i = 0; i < count; i++) {
        const r = (at + i) * REC;
        const groups = [words[r + 1], words[r + 2], words[r + 3]];
        if (!groups[0] || !groups[1] || !groups[2]) continue;
        const entries = [];
        for (let s = 0; s < SLOTS; s++) {
          const h = words[r + 7 + 2 * s];
          entries.push({
            binding: s,
            resource: h === NONE ? { buffer: dummies[s] } : { buffer: buffers[h], offset: words[r + 8 + 2 * s] },
          });
        }
        entries.push({ binding: TABLES, resource: { buffer: buffers[tables] } });
        pass.setPipeline(pipelineFor(words[r], [words[r + 4], words[r + 5], words[r + 6]]));
        pass.setBindGroup(0, device.createBindGroup({ layout, entries }));
        pass.dispatchWorkgroups(groups[0], groups[1], groups[2]);
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
    }
  }

  // The readable files by name: { size, read(at, len) -> ArrayBuffer }.
  const files = new Map();

  // LFM drives the GPU and reads files from JS. Its synchronous wasm
  // exports never call these async imports, so it doesn't need JSPI.
  const suspend = fn => tensor ? fn : new WebAssembly.Suspending(fn);
  const imports = {
    gpu: {
      createBuffer(size) {
        buffers.push(device.createBuffer({ size: Math.max(4, (size + 3) & ~3), usage: U.STORAGE | U.COPY_SRC | U.COPY_DST }));
        return buffers.length - 1;
      },
      destroyBuffer(b) {
        buffers[b].destroy();
      },
      // WebGPU takes whole words: the tail of a partial word is zero.
      writeBuffer(b, at, src, len) {
        const data = new Uint8Array((len + 3) & ~3);
        data.set(bytes(src, len));
        device.queue.writeBuffer(buffers[b], at, data);
      },
      copyBuffer(from, fromAt, to, toAt, len) {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffers[from], fromAt, buffers[to], toAt, len);
        device.queue.submit([encoder.finish()]);
      },
      zeroBuffer(b, len) {
        const encoder = device.createCommandEncoder();
        encoder.clearBuffer(buffers[b], 0, len);
        device.queue.submit([encoder.finish()]);
      },
      setTables(b) {
        tables = b;
      },
      // The module for kernel `name` under the macros "NAME=value;..." (each a u32 const of the shader), as a 1-based
      // handle, or 0 when the shader compiler rejects it (the reason is logged).
      createModule: suspend(async (name, nlen, macros, mlen) => {
        const kernel = text(name, nlen);
        const key = kernel + '|' + text(macros, mlen);
        if (moduleByKey.has(key)) return moduleByKey.get(key);
        const header = 'enable f16;\n' + text(macros, mlen).split(';').filter(Boolean)
          .map((kv) => kv.split('=')).map(([k, v]) => `const ${k}: u32 = ${v}u;\n`).join('');
        const common = await shader('common');
        const code = header + common + (await shader(kernel));
        device.pushErrorScope('validation');
        const module = device.createShaderModule({ code });
        const error = await device.popErrorScope();
        if (error) {
          log(`shader ${key}: ${error.message}`);
          return 0;
        }
        modules.push(module);
        moduleByKey.set(key, modules.length);
        return modules.length;
      }),
      maxThreads() {
        return limits.maxComputeInvocationsPerWorkgroup;
      },
      submit,
      waitIdle: suspend(async () => {
        await device.queue.onSubmittedWorkDone();
      }),
      readBack: suspend(async (b, at, dst, len) => {
        const staging = device.createBuffer({ size: len, usage: U.COPY_DST | U.MAP_READ });
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffers[b], at, staging, 0, len);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        bytes(dst, len).set(new Uint8Array(staging.getMappedRange()));
        staging.destroy();
      }),
    },
    page: {
      tensor(name, len, ...fields) {
        tensor(text(name, len), ...fields.map(x => x >>> 0));
      },
      // Sizes and offsets are f64: a shard can be past 4 GiB.
      fileSize(name, len) {
        const f = files.get(text(name, len));
        return f ? f.size : -1;
      },
      readFile: suspend(async (name, nlen, at, dst, len) => {
        const f = files.get(text(name, nlen));
        if (!f) throw new Error('no file ' + text(name, nlen));
        bytes(dst, len).set(new Uint8Array(await f.read(at, len)));
      }),
      now() {
        return performance.now();
      },
      // A generated token of the engine (see src/wasm.zig generate).
      emit(token) {
        if (onToken) onToken(token);
      },
      log(s, len) {
        log(text(s, len));
      },
    },
  };

  return {
    device,
    imports,
    files,
    setMemory(m) {
      memory = m;
    },
    setToken(f) {
      onToken = f;
    },
  };
}

// A File from an input, read on demand.
export function fileEntry(file) {
  return { name: file.name, size: file.size, read: (at, len) => file.slice(at, at + len).arrayBuffer() };
}
