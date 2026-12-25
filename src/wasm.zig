//! The browser build's exports (web/): the CPU reference of the quant decoders in quants.zig, and the WebGPU kernels
//! (kernels/webgpu/) run through web_gpu.zig's seam, checked against it. No OS, no threads.
const std = @import("std");
const quants = @import("quants.zig");
const tables = @import("iq_tables.zig");
const gpu = @import("web_gpu.zig");
const gguf = @import("gguf.zig");
const model = @import("model.zig");
const tokenizer = @import("tokenizer.zig");
const sample = @import("sample.zig");
comptime {
    _ = @import("lfm_audio.zig");
}

const gpa = std.heap.wasm_allocator;

export fn alloc(n: usize) ?[*]u8 {
    const s = gpa.alloc(u8, n) catch return null;
    return s.ptr;
}

export fn free(p: [*]u8, n: usize) void {
    gpa.free(p[0..n]);
}

/// out[i * n + r] = sum_j x[i * k + j] * w[r * k + j]: `w` is n rows of k weights of GGUF type `ty`, `x` is m rows of
/// k f32. 0 on success.
export fn refMatvec(ty: u32, w: [*]const u8, x: [*]const f32, m: usize, k: usize, n: usize, out: [*]f32) i32 {
    const t: quants.GgmlType = @enumFromInt(ty);
    if (!t.supported()) return 1;
    const row_bytes = k / t.blockElems() * t.blockBytes();
    const row = gpa.alloc(f32, k) catch return 2;
    defer gpa.free(row);
    for (0..n) |r| {
        quants.dequantize(t, w[r * row_bytes ..][0..row_bytes], row) catch return 3;
        for (0..m) |i| {
            var s: f32 = 0;
            for (0..k) |j| s += x[i * k + j] * row[j];
            out[i * n + r] = s;
        }
    }
    return 0;
}

// The codebooks in the layout kernels/webgpu/common.wgsl reads: sign bytes, kvalues, iq2 grids (two words per
// entry), iq1 grid words.
const T_SIGNS = 0;
const T_KVALUES = 128;
const T_IQ2XXS = 144;
const T_IQ2XS = 656;
const T_IQ1S = 1680;
const T_IQ2S = 3728;
const T_IQ3S = 5776;
const table_words = 6288;

const packed_tables = packTables();

fn packTables() [table_words]u32 {
    @setEvalBranchQuota(40000);
    var t: [table_words]u32 = @splat(0);
    for (tables.ksigns_iq2xs, 0..) |s, i| t[T_SIGNS + i] = s;
    for (tables.kvalues_iq4nl, 0..) |v, i| t[T_KVALUES + i] = @bitCast(@as(i32, v));
    for (tables.iq2xxs_grid, 0..) |g, i| putGrid(&t, T_IQ2XXS, i, g);
    for (tables.iq2xs_grid, 0..) |g, i| putGrid(&t, T_IQ2XS, i, g);
    for (tables.iq1s_grid_gpu, 0..) |g, i| t[T_IQ1S + i] = g;
    for (tables.iq2s_grid, 0..) |g, i| putGrid(&t, T_IQ2S, i, g);
    for (tables.iq3s_grid, 0..) |g, i| t[T_IQ3S + i] = g;
    return t;
}

export fn iqTableData() [*]const u32 {
    return &packed_tables;
}

export fn iqTableSize() usize {
    return @sizeOf(@TypeOf(packed_tables));
}

fn putGrid(t: *[table_words]u32, base: usize, i: usize, g: u64) void {
    t[base + 2 * i] = @truncate(g);
    t[base + 2 * i + 1] = @truncate(g >> 32);
}

var dev: gpu.Device = undefined;
var tables_ready = false;

/// Starts the GPU (the page has set it up) and uploads the codebooks, which every kernel reads. Call first.
export fn initGpu() bool {
    dev = gpu.Device.init() catch return false;
    const b = upload(std.mem.sliceAsBytes(&packed_tables)) catch return false;
    gpu.setTablesBuffer(b);
    tables_ready = true;
    return true;
}

/// A device buffer holding `bytes`.
fn upload(bytes: []const u8) !gpu.Buffer {
    const b = try dev.hostBuffer(bytes.len);
    @memcpy(b.bytes()[0..bytes.len], bytes);
    dev.publish(b, 0, bytes.len);
    return b;
}

var rng_state: u32 = 0x9e3779b9;

fn rand() u32 {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/// A value in [-1, 1).
fn unit() f32 {
    return @as(f32, @floatFromInt(rand() % 2001)) / 1000.0 - 1.0;
}

/// An f16 bit pattern in the normal range, so a scale is finite and of a useful size.
fn saneHalf() u16 {
    return @intCast((rand() & 1) << 15 | (10 + rand() % 10) << 10 | rand() % 1024);
}

fn setHalf(b: []u8, off: usize) void {
    std.mem.writeInt(u16, b[off..][0..2], saneHalf(), .little);
}

/// Random blocks of type `t`: every byte random, then the scales made finite (and the f32 elements made unit values).
fn fillWeights(t: quants.GgmlType, w: []u8) void {
    for (w) |*b| b.* = @truncate(rand());
    const bb = t.blockBytes();
    for (0..w.len / bb) |blk| {
        const b = w[blk * bb ..][0..bb];
        switch (t) {
            .f32 => std.mem.writeInt(u32, b[0..4], @bitCast(unit()), .little),
            .f16 => setHalf(b, 0),
            .bf16 => std.mem.writeInt(u16, b[0..2], @truncate(@as(u32, @bitCast(unit())) >> 16), .little),
            .q8_0, .iq4_nl, .iq2_xxs, .iq2_xs, .iq1_s => setHalf(b, 0),
            .q4_k, .q5_k => {
                setHalf(b, 0);
                setHalf(b, 2);
            },
            .iq1_m => {
                // The block's f16 scale is the top nibble of the four scale words, low nibble first.
                const d = saneHalf();
                for (0..4) |i| {
                    const at = 48 + 2 * i;
                    const word = (std.mem.readInt(u16, b[at..][0..2], .little) & 0x0fff) | (((d >> @intCast(4 * i)) & 0xf) << 12);
                    std.mem.writeInt(u16, b[at..][0..2], word, .little);
                }
            },
            else => unreachable,
        }
    }
}

/// The GPU matvec for type `ty` (kernels/webgpu/matvec.wgsl) against refMatvec, on random weights and inputs of an
/// m x k by k x n product: the largest error relative to the largest output. NaN if the check itself fails.
/// Suspends while the GPU works: call it through WebAssembly.promising.
export fn checkMatvecGpu(ty: u32, m: u32, k: u32, n: u32) f32 {
    return checkMatvec(@enumFromInt(ty), m, k, n) catch std.math.nan(f32);
}

fn checkMatvec(t: quants.GgmlType, m: u32, k: u32, n: u32) !f32 {
    if (!tables_ready) return error.NotStarted;
    const row_bytes = k / t.blockElems() * t.blockBytes();
    const w = try gpa.alloc(u8, n * row_bytes);
    defer gpa.free(w);
    fillWeights(t, w);
    const x = try gpa.alloc(f32, m * k);
    defer gpa.free(x);
    for (x) |*v| v.* = unit();

    const want = try gpa.alloc(f32, m * n);
    defer gpa.free(want);
    if (refMatvec(@intFromEnum(t), w.ptr, x.ptr, m, k, n, want.ptr) != 0) return error.Reference;

    // The engine's own macros for a plain matvec (kernels.zig `matvec` on the web).
    const macros = [_]gpu.Macro{
        .{ .name = "TY", .value = @intFromEnum(t) }, .{ .name = "K", .value = k },   .{ .name = "N", .value = n },
        .{ .name = "M", .value = m },               .{ .name = "MR", .value = m },   .{ .name = "XS", .value = k },
        .{ .name = "OS", .value = n },              .{ .name = "ACT", .value = 0 },  .{ .name = "HC", .value = 0 },
        .{ .name = "LOW", .value = 0 },             .{ .name = "PICKS", .value = 0 }, .{ .name = "XDIV", .value = 1 },
        .{ .name = "PAIR", .value = 0 },            .{ .name = "CH", .value = 0 },   .{ .name = "TAPS", .value = 2 },
        .{ .name = "SLOTS", .value = 1 },           .{ .name = "SLOT", .value = 1 },
    };
    const module = try dev.library("matvec", &macros, null);
    const pipe = try dev.pipeline(module, "matvec");

    const w_buf = try upload(w);
    const x_buf = try upload(std.mem.sliceAsBytes(x));
    const out_buf = try dev.hostBuffer(m * n * 4);
    const cmds = dev.commands();
    cmds.setPipeline(pipe);
    cmds.setBuffer(w_buf, 0, 0);
    cmds.setBuffer(x_buf, 0, 1);
    cmds.setBuffer(out_buf, 0, 2);
    cmds.dispatch(.{ (n + 63) / 64, 1, 1 }, .{ 64, 1, 1 });
    try cmds.wait();
    dev.fetch(out_buf, 0, m * n * 4);
    try cmds.wait();

    const got = out_buf.as(f32);
    var max_err: f32 = 0;
    var max_ref: f32 = 0;
    for (got, want) |g, r| {
        max_err = @max(max_err, @abs(g - r));
        max_ref = @max(max_ref, @abs(r));
    }
    return max_err / max_ref;
}

// The engine. The page adds the model's shards (their names and their headers), loads them, and then generates: a
// prompt is encoded, its rows run through the trunk, and each token of the reply is emitted to the page as it is
// drawn (page.emit). Everything here suspends on the GPU or the page's files, so the page calls these through
// WebAssembly.promising.

extern "page" fn emit(token: u32) void;
extern "page" fn log(s: [*]const u8, len: usize) void;

/// Reports why a step failed (the page logs it) and gives the step's "nothing" value.
fn fail(comptime where: []const u8, e: anyerror) void {
    const msg = std.fmt.allocPrint(gpa, "{s}: {s}", .{ where, @errorName(e) }) catch return;
    log(msg.ptr, msg.len);
}

var names: std.ArrayList([:0]const u8) = .empty;
var headers: std.ArrayList([]const u8) = .empty;
var md: *model.Model = undefined;
var tok: tokenizer.Tokenizer = undefined;
var prompt_ids: std.ArrayList(u32) = .empty;

// LFM's four networks have their own WebGPU dispatches. Give the page the same
// tensor directory as the native reader, without copying weights through wasm.
extern "page" fn tensor(name: [*]const u8, len: usize, shard: u32, offset: u32, size: u32, ty: u32, cols: u32, rows: u32) void;

export fn loadLfm() bool {
    openLfm() catch |e| {
        fail("LFM3", e);
        return false;
    };
    return true;
}

fn openLfm() !void {
    if (headers.items.len != 2) return error.NeedModelAndProjector;
    for (headers.items, 0..) |header, shard| {
        var f = gguf.File{ .arena = std.heap.ArenaAllocator.init(gpa) };
        defer f.deinit();
        try f.parse(header, @intCast(shard));
        if (shard == 0) {
            if (!std.mem.eql(u8, f.getString("general.architecture") orelse "", "lfm3") or
                f.getInt("lfm3.block_count") != 24 or f.getInt("lfm3.embedding_length") != 2048)
                return error.ExpectedLfm3Audio2B;
            tok = try tokenizer.Tokenizer.init(gpa, &f);
            if (!tok.liquid or tok.tokens.len != 128000 or try tok.special("<|mixed_start|>") != 125015)
                return error.UnsupportedTokenizer;
        } else if (!std.mem.eql(u8, f.getString("clip.audio.projector_type") orelse "", "lfm3a") or
            !std.mem.eql(u8, f.getString("clip.gen.audio.projector_type") orelse "", "lfm3a_gen"))
            return error.ExpectedLfm3AudioProjector;
        for (f.tensors.keys(), f.tensors.values()) |key, t| {
            if (t.size == 0 or t.offset + t.size > std.math.maxInt(u32)) return error.BadTensor;
            tensor(key.ptr, key.len, t.shard, @intCast(t.offset), @intCast(t.size), @backingInt(t.ty), @intCast(t.dims[0]), @intCast(t.dims[1]));
        }
    }
}

/// Adds shard `names.len` of the model: its file name and the bytes up to its tensor data (the page reads the header).
export fn addShard(name_ptr: [*]const u8, name_len: usize, hdr: [*]const u8, hdr_len: usize) bool {
    const name = std.fmt.allocPrintSentinel(gpa, "{s}", .{name_ptr[0..name_len]}, 0) catch return false;
    const h = gpa.dupe(u8, hdr[0..hdr_len]) catch return false;
    names.append(gpa, name) catch return false;
    headers.append(gpa, h) catch return false;
    return true;
}

/// Opens the model from the shards added, and its tokenizer. Call after initGpu.
export fn loadModel() bool {
    const file = gguf.File.openHeaders(gpa, names.items, headers.items) catch |e| {
        fail("open", e);
        return false;
    };
    md = model.Model.loadFile(gpa, file, null, false, .{}) catch |e| {
        fail("load", e);
        return false;
    };
    tok = tokenizer.Tokenizer.init(gpa, &md.file) catch |e| {
        fail("tokenizer", e);
        return false;
    };
    return true;
}

/// Encodes `text` (control tokens included) as the prompt: its token count.
export fn encodePrompt(text_ptr: [*]const u8, text_len: usize) usize {
    return encodeText(text_ptr, text_len, true);
}

export fn encodeText(text_ptr: [*]const u8, text_len: usize, special: bool) usize {
    prompt_ids.clearRetainingCapacity();
    tok.encode(gpa, text_ptr[0..text_len], special, &prompt_ids) catch return 0;
    return prompt_ids.items.len;
}

export fn promptIds() [*]const u32 {
    return prompt_ids.items.ptr;
}

/// The bytes of token `id`: the page decodes them as UTF-8 across tokens.
export fn tokenBytes(id: u32) [*]const u8 {
    return tok.tokens[id].ptr;
}

export fn tokenLen(id: u32) usize {
    return tok.tokens[id].len;
}

/// Runs the prompt, then generates up to `max_new` tokens after it (stopping at the end-of-text control token),
/// emitting each. `top_k` 0 is every candidate; a temperature of 0 is greedy. Returns the count emitted.
export fn generate(max_new: usize, temperature: f32, top_k: usize, top_p: f32, seed: u64) usize {
    var st = model.State.init(md) catch |e| {
        fail("state", e);
        return 0;
    };
    var sampler = sample.Sampler{ .temperature = temperature, .top_k = top_k, .top_p = top_p, .rng = std.Random.DefaultPrng.init(seed) };
    var cands: [sample.max_cands]model.Cand = undefined;
    const want = if (top_k == 0) sample.max_cands else @min(top_k, sample.max_cands);
    const stop = tok.special("<|im_end|>") catch md.hp.eos;

    // The prompt, a forward of up to a chunk at a time; the last forward's last row gives the first reply's logits.
    var at: usize = 0;
    var row: usize = 0; // the row of the logits that pick the next token: the last of the last forward
    while (at < prompt_ids.items.len) {
        const end = @min(prompt_ids.items.len, at + md.chunk_rows);
        md.forward(&st, prompt_ids.items[at..end], 0, end == prompt_ids.items.len) catch |e| {
            fail("prompt", e);
            return 0;
        };
        row = end - at - 1;
        at = end;
    }
    var emitted: usize = 0;
    while (emitted < max_new) {
        _ = md.top(row, cands[0..want]);
        const token = cands[sampler.pick(cands[0..want])].id;
        if (token == md.hp.eos or token == stop) break;
        emit(token);
        emitted += 1;
        md.forward(&st, &.{token}, 0, true) catch |e| {
            fail("reply", e);
            break;
        };
        row = 0;
    }
    return emitted;
}
