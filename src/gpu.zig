//! The GPU API of this OS: Metal on macOS, CUDA on Linux, WebGPU in the browser (wasm32). They have the same surface
//! (see cuda.zig and web_gpu.zig), so the engine names it once.
const builtin = @import("builtin");

pub const is_web = builtin.cpu.arch == .wasm32;
pub const is_cuda = !is_web and builtin.os.tag != .macos;
const backend = if (is_web) @import("web_gpu.zig") else if (is_cuda) @import("cuda.zig") else @import("metal.zig");

pub const Id = backend.Id;
pub const Macro = backend.Macro;
pub const Device = backend.Device;
pub const Buffer = backend.Buffer;
pub const Pipeline = backend.Pipeline;
pub const Commands = backend.Commands;
pub const Pool = backend.Pool;
pub const release = backend.release;
