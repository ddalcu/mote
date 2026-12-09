//! The browser build's GPU: WebGPU, driven by the page (web/runtime.js). It implements the seam of cuda.zig and metal.zig
//! (Device, Buffer, Pipeline, Commands, Pool, release), so the engine's graph runs unchanged. The device lives in the
//! page; these are its calls. Dispatches are recorded into a batch and submitted when the engine commits, waits, or
//! reads back. A wait or a read suspends the wasm (JSPI) until the GPU is done, so the engine keeps its synchronous shape.
//!
//! There is one command stream, so the recording state is global: `Commands` values are copies of one another.
const std = @import("std");

pub const Id = u32;
pub const Macro = struct { name: []const u8, value: i64 };

const rec_words = 25;
const slots = 9;
const none: u32 = 0xffffffff;

// The page's imports (web/runtime.js).
pub extern "gpu" fn createBuffer(size: u32) u32;
pub extern "gpu" fn destroyBuffer(b: u32) void;
pub extern "gpu" fn writeBuffer(b: u32, at: u32, src: [*]const u8, len: u32) void;
pub extern "gpu" fn copyBuffer(from: u32, from_at: u32, to: u32, to_at: u32, len: u32) void;
pub extern "gpu" fn zeroBuffer(b: u32, len: u32) void;
pub extern "gpu" fn setTables(b: u32) void;
pub extern "gpu" fn createModule(name: [*]const u8, name_len: u32, macros: [*]const u8, macros_len: u32) u32;
pub extern "gpu" fn submit(recs: [*]const u32, n: u32) void;
pub extern "gpu" fn waitIdle() void;
pub extern "gpu" fn readBack(b: u32, at: u32, dst: [*]u8, len: u32) void;
pub extern "gpu" fn maxThreads() u32;
pub extern "page" fn fileSize(name: [*]const u8, name_len: u32) f64;
pub extern "page" fn readFile(name: [*]const u8, name_len: u32, at: f64, dst: [*]u8, len: u32) void;
pub extern "page" fn now() f64;
pub extern "page" fn log(s: [*]const u8, len: u32) void;

/// A line for the page's log.
pub fn say(s: []const u8) void {
    log(s.ptr, @intCast(s.len));
}

const gpa = std.heap.wasm_allocator;

/// Fills `dst` from the page's file `name` at byte `at`. Suspends while the page reads: call it through a promising
/// export.
pub fn readInto(name: []const u8, at: u64, dst: []u8) void {
    readFile(name.ptr, @intCast(name.len), @floatFromInt(at), dst.ptr, @intCast(dst.len));
}

pub const Buffer = struct {
    id: u32,
    len_: usize,
    host: ?[*]u8 = null,

    pub fn len(self: Buffer) usize {
        return self.len_;
    }

    /// The host copy of a `hostBuffer`.
    pub fn bytes(self: Buffer) []u8 {
        return self.host.?[0..self.len_];
    }

    pub fn as(self: Buffer, comptime T: type) []T {
        const b = self.bytes();
        return @as([*]T, @ptrCast(@alignCast(b.ptr)))[0 .. b.len / @sizeOf(T)];
    }

    pub fn key(self: Buffer) usize {
        return self.id;
    }

    pub fn deinit(self: Buffer) void {
        flush();
        destroyBuffer(self.id);
        if (self.host) |h| gpa.free(h[0..self.len_]);
    }
};

pub const Pipeline = struct {
    module: u32,
    /// The buffer indices its function may write: all of them (no hazard tracking: dispatches run in order).
    writes: u32 = std.math.maxInt(u32),

    pub fn maxThreads(_: Pipeline) usize {
        return max_threads;
    }
};

/// Set by the page at start-up (the adapter's limit on a workgroup's invocations).
var max_threads: usize = 256;

pub const Pool = struct {
    pub fn open() Pool {
        return .{};
    }
    pub fn close(_: Pool) void {}
};

pub fn release(_: Id) void {}

// The recording state: one command stream.
const Batch = struct {
    const cap = 512;
    recs: [cap][rec_words]u32 = undefined,
    n: u32 = 0,
};

var batch: Batch = .{};
var cur_module: u32 = 0;
var bound: [slots]struct { buf: u32, off: u32 } = @splat(.{ .buf = none, .off = 0 });
var allocated: usize = 0;

/// Submits what has been recorded, in order.
fn flush() void {
    if (batch.n > 0) submit(@ptrCast(&batch.recs), batch.n);
    batch.n = 0;
}

pub const Device = struct {
    pub fn init() !Device {
        max_threads = maxThreads();
        return .{};
    }

    pub fn name(_: *const Device) []const u8 {
        return "WebGPU";
    }

    /// The workgroups a GPU runs at once, which sizes the attention's splits (`Model.cores`).
    pub fn cores(_: Device) usize {
        return 16;
    }

    pub fn matrixUnits(_: Device) bool {
        return false;
    }

    pub fn dynamicCaching(_: Device) bool {
        return false;
    }

    pub fn maxBufferLength(_: Device) usize {
        return 4 << 30;
    }

    pub fn recommendedMaxWorkingSetSize(_: Device) u64 {
        return 8 << 30;
    }

    pub fn currentAllocatedSize(_: Device) usize {
        return allocated;
    }

    /// A zeroed device buffer.
    pub fn buffer(_: Device, len: usize) !Buffer {
        const n = @max(len, 16);
        const id = createBuffer(@intCast(n));
        allocated += n;
        return .{ .id = id, .len_ = n };
    }

    /// A zeroed device buffer with a host copy beside it: `publish` sends what the host wrote, `fetch` brings back
    /// what the kernels did.
    pub fn hostBuffer(self: Device, len: usize) !Buffer {
        var b = try self.buffer(len);
        const h = try gpa.alloc(u8, b.len_);
        @memset(h, 0);
        b.host = h.ptr;
        return b;
    }

    /// Bytes [off, off + len) of the host copy of `b` to the device, in order with the dispatches.
    pub fn publish(_: Device, b: Buffer, off: usize, len: usize) void {
        if (len == 0) return;
        flush();
        writeBuffer(b.id, @intCast(off), b.host.? + off, @intCast(len));
    }

    /// Bytes [off, off + len) of the device copy of `b` to the host: valid once this returns.
    pub fn fetch(_: Device, b: Buffer, off: usize, len: usize) void {
        if (len == 0) return;
        flush();
        readBack(b.id, @intCast(off), b.host.? + off, @intCast(len));
    }

    /// The compiled kernel `name` (kernels/webgpu/<name>.wgsl) with its macros as u32 consts. `name` is the kernel's
    /// file name; the page does the compiling.
    pub fn library(_: Device, kernel: []const u8, macros: []const Macro, diag: ?*[]const u8) !Id {
        _ = diag;
        var text: [4096]u8 = undefined;
        var w: std.Io.Writer = .fixed(&text);
        for (macros, 0..) |m, i| {
            if (i > 0) try w.writeByte(';');
            try w.print("{s}={d}", .{ m.name, m.value });
        }
        const m = createModule(kernel.ptr, @intCast(kernel.len), (&text).ptr, @intCast(w.end));
        if (m == 0) return error.KernelCompileFailed;
        return m;
    }

    /// The function of a library: a WGSL module has one entry point, named by the kernel's file.
    pub fn pipeline(_: Device, lib: Id, _: []const u8) !Pipeline {
        return .{ .module = lib };
    }

    /// `len` bytes of `to` at `to_at` = those of `from` at `from_at`, on the GPU, in order.
    pub fn copy(_: Device, to: Buffer, to_at: usize, from: Buffer, from_at: usize, len: usize) void {
        flush();
        copyBuffer(from.id, @intCast(from_at), to.id, @intCast(to_at), @intCast(len));
    }

    /// The first `len` bytes of b = 0, on the GPU, in order.
    pub fn zero(_: Device, b: Buffer, len: usize) void {
        flush();
        zeroBuffer(b.id, @intCast(len));
    }

    /// A device buffer of `len` bytes filled from the page's file `name` at `at`, in pieces through a staging area.
    pub fn bufferFromFile(self: Device, file: []const u8, at: u64, len: usize) !Buffer {
        const b = try self.buffer(len);
        const piece = 16 << 20;
        const stage = try gpa.alloc(u8, @min(piece, @max(len, 4)));
        defer gpa.free(stage);
        var done: usize = 0;
        while (done < len) {
            const n = @min(piece, len - done);
            readInto(file, at + done, stage[0..n]);
            writeBuffer(b.id, @intCast(done), stage.ptr, @intCast(n));
            done += n;
        }
        return b;
    }

    pub fn commands(_: Device) Commands {
        return .{};
    }

    /// `commands` whose dispatches may run alongside each other: a single in-order stream runs them in turn, which is
    /// one way of obeying every barrier.
    pub fn concurrent(_: Device) Commands {
        return .{};
    }
};

/// The dispatches of the engine's command stream: a pipeline and its buffers, then a launch.
pub const Commands = struct {
    /// A new kernel binds its own buffers: the slots it does not bind are none (the page's dummies), not the last
    /// kernel's, which WebGPU would see aliased.
    pub fn setPipeline(_: Commands, p: Pipeline) void {
        cur_module = p.module;
        bound = @splat(.{ .buf = none, .off = 0 });
    }

    pub fn setBuffer(_: Commands, b: Buffer, offset: usize, index: usize) void {
        bound[index] = .{ .buf = b.id, .off = @intCast(offset) };
    }

    /// `groups` workgroups of `group` threads each, per axis.
    pub fn dispatch(_: Commands, groups: [3]usize, group: [3]usize) void {
        if (groups[0] == 0 or groups[1] == 0 or groups[2] == 0) return;
        if (batch.n == Batch.cap) flush();
        const r = &batch.recs[batch.n];
        r[0] = cur_module;
        // Shaders take their threads from the flat local index, so a group of several axes runs as one row.
        for (0..3) |i| r[1 + i] = @intCast(groups[i]);
        r[4] = @intCast(group[0] * group[1] * group[2]);
        r[5] = 1;
        r[6] = 1;
        for (0..slots) |s| {
            r[7 + 2 * s] = bound[s].buf;
            r[8 + 2 * s] = bound[s].off;
        }
        batch.n += 1;
    }

    /// The dispatches after this one wait for those before it: the stream's order already says so.
    pub fn barrier(_: Commands) void {}

    pub fn launch(self: Commands, l: anytype) void {
        self.setPipeline(l.pipeline);
        self.dispatch(l.groups, l.group);
    }

    /// Submits the dispatches so far.
    pub fn commit(_: Commands) void {
        flush();
    }

    /// Submits the dispatches so far and waits until the GPU is done with them.
    pub fn wait(_: Commands) !void {
        flush();
        waitIdle();
    }

    /// The seconds the GPU spent on the dispatches (not measured on the web).
    pub fn gpuSeconds(_: Commands) f64 {
        return 0;
    }
};

/// Sets the tables every kernel reads (codebooks, bound at binding 9).
pub fn setTablesBuffer(b: Buffer) void {
    setTables(b.id);
}
