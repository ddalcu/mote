//! Mega test 1: every ggml type through every shape kernel against the CPU reference, on the ggml-checked fixtures
//! and (MOTE_TEST_GGUF=<first shard>) on rows sampled from a real pack through the no-copy mapping.
//! Run with `./build.sh test`.
const std = @import("std");
const mote = @import("mote");
const quants = mote.quants;
const metal = mote.metal;
const kernels = mote.kernels;
const GgmlType = quants.GgmlType;
const gpa = std.testing.allocator;

const quantized = [_]GgmlType{ .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs, .iq1_s, .iq1_m };
const floats = [_]GgmlType{ .f32, .f16, .bf16 };
const all_types = quantized ++ floats;

/// A fixture is N raw blocks followed by ggml's own f32 dequant of them.
fn fixture(comptime ty: GgmlType) struct { blocks: []const u8, want: []const u8 } {
    const data = @embedFile("fixtures/" ++ @tagName(ty) ++ ".bin");
    const n = data.len / (ty.blockBytes() + 4 * ty.blockElems());
    return .{ .blocks = data[0 .. n * ty.blockBytes()], .want = data[n * ty.blockBytes() ..] };
}

test "CPU reference matches ggml for every quantized type" {
    inline for (quantized) |ty| {
        const fx = fixture(ty);
        const got = try gpa.alloc(f32, fx.want.len / 4);
        defer gpa.free(got);
        try quants.dequantize(ty, fx.blocks, got);
        for (got, 0..) |g, i| {
            const w: f32 = @bitCast(std.mem.readInt(u32, fx.want[4 * i ..][0..4], .little));
            try std.testing.expectApproxEqRel(w, g, 1e-5); // ggml's C build may fuse a*b-c
        }
    }
}

const Gpu = struct {
    arena: std.heap.ArenaAllocator,
    dev: metal.Device,
    ks: kernels.Kernels,

    fn init() !*Gpu {
        const g = try gpa.create(Gpu);
        g.arena = std.heap.ArenaAllocator.init(gpa);
        g.dev = try metal.Device.init();
        g.ks = try kernels.Kernels.init(g.arena.allocator(), g.dev);
        return g;
    }

    fn deinit(g: *Gpu) void {
        g.arena.deinit();
        gpa.destroy(g);
    }

    /// A zeroed buffer the host reads and writes: `run` moves it to the GPU and back.
    fn buffer(g: *Gpu, len: usize) !metal.Buffer {
        return g.dev.hostBuffer(len);
    }

    /// Runs one launch over `bufs` (bound in order, at `offsets`; a null leaves its index unbound, as a kernel without
    /// that argument wants on CUDA, where the bound buffers are the arguments in order) and waits: each buffer with a
    /// host copy goes to the GPU before the launch and comes back after it.
    fn run(g: *Gpu, l: kernels.Launch, bufs: []const ?metal.Buffer, offsets: []const usize) !void {
        var c = g.dev.commands();
        for (bufs) |ob| if (ob) |b| if (hosted(b)) g.dev.publish(b, 0, b.len());
        // The pipeline first: on CUDA it clears the buffers bound before it.
        c.setPipeline(l.pipeline);
        for (bufs, offsets, 0..) |ob, off, i| if (ob) |b| c.setBuffer(b, off, i);
        c.dispatch(l.groups, l.group);
        for (bufs) |ob| if (ob) |b| if (hosted(b)) g.dev.fetch(b, 0, b.len());
        c.commit();
        try c.wait();
    }

    /// Whether `b` has a host copy: every Metal buffer is the host's; on CUDA a `bufferNoCopy` is the card's alone.
    fn hosted(b: metal.Buffer) bool {
        if (metal.is_cuda) return b.host != null;
        return true;
    }
};

/// `rows` rows of `k` weights of `ty`: the fixture's blocks cycled from a per-row phase (floats: random values).
/// `ref` receives the CPU reference.
fn makeWeight(comptime ty: GgmlType, rng: std.Random, k: usize, rows: usize, bytes: []u8, ref: []f32) !void {
    const bb = ty.blockBytes();
    if (comptime ty.isQuantized()) {
        const fx = fixture(ty);
        const n_fx = fx.blocks.len / bb;
        for (0..rows * k / ty.blockElems()) |b| {
            const src = rng.uintLessThan(usize, n_fx);
            @memcpy(bytes[b * bb ..][0..bb], fx.blocks[src * bb ..][0..bb]);
        }
    } else for (0..rows * k) |i| {
        const v = rng.float(f32) - 0.5;
        switch (ty) {
            .f32 => std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(v), .little),
            .f16 => std.mem.writeInt(u16, bytes[2 * i ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
            .bf16 => std.mem.writeInt(u16, bytes[2 * i ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little),
            else => unreachable,
        }
    }
    try quants.dequantize(ty, bytes[0 .. rows * k / ty.blockElems() * bb], ref);
}

test "GPU dequant equals the CPU reference for every type" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(3);
    inline for (all_types) |ty| {
        const n = 4096;
        const w = try g.buffer(n / ty.blockElems() * ty.blockBytes());
        defer w.deinit();
        const ref = try gpa.alloc(f32, n);
        defer gpa.free(ref);
        try makeWeight(ty, prng.random(), n, 1, w.bytes(), ref);
        const o = try g.buffer(n * 4);
        defer o.deinit();
        try g.run(try g.ks.dequant(ty, n), &.{ w, o }, &.{ 0, 0 });
        for (o.as(f32)[0..n], ref, 0..) |got, want, i| {
            if (!std.math.approxEqRel(f32, want, got, 1e-5)) {
                std.debug.print("{s}[{d}]: gpu {d} cpu {d}\n", .{ @tagName(ty), i, got, want });
                return error.TestUnexpectedResult;
            }
        }
    }
}

/// out = x w^T on the GPU against a CPU dot product over `ref`, to 1e-5 of the sum of magnitudes.
fn checkMatvec(g: *Gpu, ty: GgmlType, k: usize, n: usize, m: usize, w: metal.Buffer, w_off: usize, ref: []const f32, rng: std.Random) !void {
    const x = try g.buffer(m * k * 4);
    defer x.deinit();
    const xv = x.as(f32)[0 .. m * k];
    for (xv) |*v| v.* = rng.float(f32) - 0.5;
    const o = try g.buffer(m * n * 4);
    defer o.deinit();
    try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m }), &.{ w, x, o }, &.{ w_off, 0, 0 });
    const got = o.as(f32);
    for (0..m) |mi| for (0..n) |r| {
        var want: f64 = 0;
        var scale: f64 = 0;
        for (xv[mi * k ..][0..k], ref[r * k ..][0..k]) |a, b| {
            want += @as(f64, a) * b;
            scale += @abs(@as(f64, a) * b);
        }
        if (@abs(want - got[mi * n + r]) > 1e-5 * scale + 1e-30) {
            std.debug.print("{s} k={d} n={d} m={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), k, n, m, mi, r, got[mi * n + r], want });
            return error.TestUnexpectedResult;
        }
    };
}

/// out = silu(x w[0]^T) * (x w[1]^T), a SwiGLU's two weights in one matvec, against the CPU's: each factor to 1e-5
/// of its sum of magnitudes.
fn checkPair(g: *Gpu, ty: GgmlType, k: usize, n: usize, m: usize, w: [2]metal.Buffer, ref: [2][]const f32, rng: std.Random) !void {
    const x = try g.buffer(m * k * 4);
    defer x.deinit();
    const xv = x.as(f32)[0 .. m * k];
    for (xv) |*v| v.* = rng.float(f32) - 0.5;
    const o = try g.buffer(m * n * 4);
    defer o.deinit();
    try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m, .pair = true }), &.{ w[0], x, o, w[1] }, &.{ 0, 0, 0, 0 });
    const got = o.as(f32);
    for (0..m) |mi| for (0..n) |r| {
        var sum = [2]f64{ 0, 0 };
        var scale = [2]f64{ 0, 0 };
        for (0..2) |half| for (xv[mi * k ..][0..k], ref[half][r * k ..][0..k]) |a, b| {
            sum[half] += @as(f64, a) * b;
            scale[half] += @abs(@as(f64, a) * b);
        };
        const want = silu(sum[0]) * sum[1];
        // silu's slope stays under 1.1.
        if (@abs(want - got[mi * n + r]) > 1e-5 * (1.1 * scale[0] * @abs(sum[1]) + scale[1] * @abs(silu(sum[0]))) + 1e-30) {
            std.debug.print("{s} pair k={d} n={d} m={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), k, n, m, mi, r, got[mi * n + r], want });
            return error.TestUnexpectedResult;
        }
    };
}

test "matvec equals a CPU dot product: every type, 1-8 activation rows, striped and column-major, ragged row counts, a SwiGLU's pair" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    // [k, n]: 4100 rows keeps 8 weight rows a simdgroup at one activation row and is ragged against every packing;
    // 2048 weights is 64 units of 32 (the column-major walk at 1-2 rows), 1280 a ragged 40.
    const shapes = [_][2]usize{ .{ 512, 4100 }, .{ 2048, 37 }, .{ 1280, 600 } };
    inline for (all_types) |ty| {
        for (shapes) |shape| {
            const k = shape[0];
            const n = shape[1];
            const w = try g.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| try checkMatvec(g, ty, k, n, m, w, 0, ref, rng);
            const up = try g.buffer(kernels.rowBytes(ty, k) * n);
            defer up.deinit();
            const up_ref = try gpa.alloc(f32, k * n);
            defer gpa.free(up_ref);
            try makeWeight(ty, rng, k, n, up.bytes(), up_ref);
            for ([_]usize{ 1, 3, 8 }) |m| try checkPair(g, ty, k, n, m, .{ w, up }, .{ ref, up_ref }, rng);
        }
    }
}

test "qgemm equals a CPU dot product: every type, ragged rows and outputs, each activation" {
    if (metal.is_cuda) return error.SkipZigTest; // CUDA has no qgemm kernel (no kernels/cuda/qgemm.cu).
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    // [k, n, rows]: outputs ragged against the tile's 64 (the hyper-connections' 260), rows against its 32.
    const shapes = [_][3]usize{ .{ 512, 260, 45 }, .{ 2048, 128, 7 }, .{ 256, 64, 64 } };
    inline for (all_types) |ty| {
        for (shapes) |shape| {
            const k = shape[0];
            const n = shape[1];
            const rows = shape[2];
            const w = try g.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            const a = try g.buffer(rows * k * 2);
            defer a.deinit();
            const av = a.as(f16)[0 .. rows * k];
            for (av) |*v| v.* = @floatCast((rng.float(f32) - 0.5) / 4);
            const aux = try g.buffer(rows * n * 4);
            defer aux.deinit();
            for (aux.as(f32)[0 .. rows * n]) |*v| v.* = rng.float(f32) * 4 - 2;
            const ctl = try g.buffer(16);
            defer ctl.deinit();
            ctl.as(u32)[1] = @intCast(rows);
            const o = try g.buffer(rows * n * 4);
            defer o.deinit();
            const hc = 4;
            const low = n / 2;
            for ([_]kernels.Act{ .none, .hc, .swiglu }, [_]usize{ kernels.QGEMM_ROWS, kernels.QGEMM_ROWS / 2, kernels.QGEMM_ROWS }) |act, tr| {
                var l = try g.ks.qgemm(ty, k, n, act, hc, low, false, 1, tr);
                l.groups[1] = (rows + tr - 1) / tr;
                try g.run(l, &.{ a, w, o, aux, ctl }, &.{ 0, 0, 0, 0, 0 });
                const got = o.as(f32);
                for (0..rows) |m| for (0..n) |r| {
                    var sum: f64 = 0;
                    var scale: f64 = 0;
                    for (av[m * k ..][0..k], ref[r * k ..][0..k]) |x, y| {
                        sum += @as(f64, x) * y;
                        scale += @abs(@as(f64, x) * y);
                    }
                    const gate: f64 = aux.as(f32)[m * n + r];
                    // The weights pass through halfs: 11 bits.
                    const tol = 1e-3 * scale + 1e-6;
                    const want, const slack = switch (act) {
                        .hc => if (r < low) .{ silu(sum / hc), tol / hc * 1.1 } else .{ 2 / (1 + @exp(-sum / hc)), tol / hc / 2 },
                        .swiglu => .{ sum * silu(gate), tol * @abs(silu(gate)) },
                        else => .{ sum, tol },
                    };
                    if (@abs(want - got[m * n + r]) > slack) {
                        std.debug.print("{s} qgemm {s} k={d} n={d} rows={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), @tagName(act), k, n, rows, m, r, got[m * n + r], want });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    }
}

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

test "the expert gather equals a CPU dot product: every type, ragged runs, each output" {
    try expertGather(kernels.MOE_TILE_ROWS);
    try expertGather(kernels.MOE_SIMD_TILE_ROWS);
    // CUDA's short-chunk tile (src/model.zig): its kernels take tiles of 16, 32 or 64 rows.
    try expertGather(if (metal.is_cuda) kernels.MOE_CUDA_SMALL_TILE_ROWS else kernels.MOE_SMALL_TILE_ROWS);
}

fn expertGather(comptime tr: usize) !void {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(13);
    const rng = prng.random();
    const experts = 5;
    const k = 256;
    const n = 128;
    // Pairs of each expert: none, a few, tiles and a rest, a whole tile; and fewer than a tile in all.
    const cases = [_][experts]usize{ .{ 0, 3, 2 * tr + 5, tr, 37 }, .{ 5, 0, 9, 0, 1 } };
    inline for (all_types) |ty| {
        const bank = kernels.rowBytes(ty, k) * n * experts;
        const banks = [2]metal.Buffer{ try g.buffer(bank), try g.buffer(bank) };
        defer for (banks) |b| b.deinit();
        var refs: [2][]f32 = undefined;
        for (&refs, banks) |*ref, b| {
            ref.* = try gpa.alloc(f32, experts * n * k);
            try makeWeight(ty, rng, k, experts * n, b.bytes(), ref.*);
        }
        defer for (refs) |ref| gpa.free(ref);
        for (cases) |counts| {
            var total: usize = 0;
            for (counts) |c| total += c;
            const x = try g.buffer(@max(total, tr) * k * 2);
            defer x.deinit();
            const xv = x.as(f16)[0 .. total * k];
            // Small: the paired output, a product of two sums, has to fit a half.
            for (xv) |*v| v.* = @floatCast((rng.float(f32) - 0.5) / 16);
            // A type the bank multiplies in integers (CUDA) reads x as `quantX`'s records, a sorted pair's own (xt 0),
            // quantized on the GPU as src/model.zig's `quantize` does.
            const int = kernels.Kernels.intMma(ty);
            const xq = try g.buffer(if (int) @max(total, tr) * (k / 32) * 48 else 16);
            defer xq.deinit();
            if (int) try g.run(try g.ks.quantX(k, k, total, true), &.{ x, xq }, &.{ 0, 0 });
            const xin = if (int) xq else x;
            // The x the bank multiplies, for the CPU's dots: the halfs or, quantized, the records' values. A record
            // (kernels/cuda/quant_x.cu) is 32 bytes of int8s in order, then the slice's scale as an f32.
            const xs = try gpa.alloc(f32, total * k);
            defer gpa.free(xs);
            if (int) {
                for (0..total * k / 32) |sl| {
                    const rec = xq.bytes()[sl * 48 ..][0..48];
                    const d: f32 = @bitCast(std.mem.readInt(u32, rec[32..36], .little));
                    for (xs[sl * 32 ..][0..32], rec[0..32]) |*v, q| v.* = d * @as(f32, @floatFromInt(@as(i8, @bitCast(q))));
                }
            } else for (xs, xv) |*v, h| v.* = h;
            // Sorted place i holds pair order[i]; the picks are by pair.
            const order = try g.buffer(total * 4);
            defer order.deinit();
            const pick = try g.buffer(total * 8);
            defer pick.deinit();
            const runs = try g.buffer(2 * (experts + 1) * 4);
            defer runs.deinit();
            const ord = order.as(u32)[0..total];
            for (ord, 0..) |*o, i| o.* = @intCast(i);
            rng.shuffle(u32, ord);
            const expert_of = try gpa.alloc(usize, total);
            defer gpa.free(expert_of);
            const weights = try gpa.alloc(f32, total);
            defer gpa.free(weights);
            var place: usize = 0;
            var tile: usize = 0;
            for (counts, 0..) |c, e| {
                runs.as(i32)[e] = @intCast(place);
                runs.as(i32)[experts + 1 + e] = @intCast(tile);
                for (place..place + c) |i| {
                    expert_of[i] = e;
                    weights[i] = rng.float(f32) + 0.5;
                    pick.as(u32)[2 * ord[i]] = @intCast(e);
                    pick.as(f32)[2 * ord[i] + 1] = weights[i];
                }
                place += c;
                tile += (c + tr - 1) / tr;
            }
            runs.as(i32)[experts] = @intCast(total);
            runs.as(i32)[2 * experts + 1] = @intCast(tile);
            const out = try g.buffer(total * n * 4);
            defer out.deinit();
            // The dots of place i with both banks, and the sums of their magnitudes: halfs carry 11 bits.
            const dots = try gpa.alloc([2][2]f64, total * n);
            defer gpa.free(dots);
            for (0..total) |i| for (0..n) |r| for (refs, 0..) |ref, b| {
                var sum: f64 = 0;
                var scale: f64 = 0;
                for (xs[i * k ..][0..k], ref[(expert_of[i] * n + r) * k ..][0..k]) |a, w| {
                    sum += @as(f64, a) * w;
                    scale += @abs(@as(f64, a) * w);
                }
                dots[i * n + r][b] = .{ sum, scale };
            };
            const Mode = enum { sums, own, paired };
            for ([_]Mode{ .sums, .own, .paired }) |mode| {
                @memset(out.bytes(), 0xFF);
                var l = try g.ks.moeGather(ty, k, n, experts, switch (mode) {
                    .sums => .none,
                    .own => .weigh,
                    .paired => .swiglu,
                }, mode == .paired, tr, 0); // x has one row per sorted pair.
                // A tile past the last returns.
                l.groups[1] = tile + 1;
                // The up bank only for the pair: the other two take no buffer 3.
                try g.run(l, &.{ xin, banks[0], out, if (mode == .paired) banks[1] else null, pick, order, runs }, &.{ 0, 0, 0, 0, 0, 0, 0 });
                for (0..total) |i| for (0..n) |r| {
                    const d = dots[i * n + r];
                    const got: f64, const want: f64, const tol: f64 = switch (mode) {
                        .sums => .{ out.as(f32)[i * n + r], d[0][0], 1e-3 * d[0][1] },
                        .own => .{ out.as(f16)[ord[i] * n + r], d[0][0], 1e-3 * (d[0][1] + @abs(d[0][0])) },
                        .paired => .{ out.as(f16)[i * n + r], silu(d[0][0]) * d[1][0] * weights[i], 4e-3 * (d[0][1] + 1) * (d[1][1] + 1) },
                    };
                    if (!(@abs(want - got) <= tol + 1e-6)) {
                        std.debug.print("{s} {s} runs {any}: place {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), @tagName(mode), counts, i, r, got, want });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    }
}

test "real tensors: one of each type in the pack, rows sampled through the no-copy mapping" {
    const path = std.mem.span(std.c.getenv("MOTE_TEST_GGUF") orelse return error.SkipZigTest);
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var f = try mote.gguf.File.open(gpa, path);
    defer f.deinit();
    const page = std.heap.pageSize();
    const shard = try g.dev.bufferNoCopy(f.maps[0][0 .. f.maps[0].len / page * page]);
    defer shard.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    var seen: [64]bool = @splat(false);
    for (f.tensors.keys(), f.tensors.values()) |name, t| {
        if (t.shard != 0 or t.n_dims < 2 or seen[@backingInt(t.ty)] or t.dims[0] % 32 != 0) continue;
        seen[@backingInt(t.ty)] = true;
        const k: usize = @intCast(t.dims[0]);
        const rows: usize = @intCast(t.elems() / k);
        const n = @min(rows, 512);
        const row0 = prng.random().uintLessThan(usize, rows - n + 1);
        const rb = kernels.rowBytes(t.ty, k);
        const ref = try gpa.alloc(f32, k * n);
        defer gpa.free(ref);
        try quants.dequantize(t.ty, t.data[row0 * rb ..][0 .. n * rb], ref);
        std.debug.print("  {s} {s} rows {d}..{d} of {d}x{d}\n", .{ @tagName(t.ty), name, row0, row0 + n, rows, k });
        for ([_]usize{ 1, 8 }) |m| try checkMatvec(g, t.ty, k, n, m, shard, @intCast(t.offset + row0 * rb), ref, prng.random());
    }
}

test "CUDA packed activations give the reference dot in integer matvec and dense GEMM" {
    if (!metal.is_cuda) return error.SkipZigTest;
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(5060);
    const rng = prng.random();
    const k = 512;
    const n = 83;
    const m = 77;
    const x = try g.buffer(m * k * 4);
    defer x.deinit();
    const xq = try g.buffer(m * (k / 32) * 48);
    defer xq.deinit();
    const out = try g.buffer(m * n * 4);
    defer out.deinit();
    const ctl = try g.buffer(16);
    defer ctl.deinit();
    ctl.as(u32)[1] = m;
    for (x.as(f32), 0..) |*v, j| v.* = if (j < 32) 0 else rng.float(f32) - 0.5;
    try g.run(try g.ks.quantX(k, k, m, false), &.{ x, xq }, &.{ 0, 0 });
    const act = try gpa.alloc(f32, m * k);
    defer gpa.free(act);
    for (0..m * k / 32) |sl| {
        const rec = xq.bytes()[sl * 48 ..][0..48];
        const d: f32 = @bitCast(std.mem.readInt(u32, rec[32..36], .little));
        for (act[sl * 32 ..][0..32], rec[0..32]) |*v, q| v.* = d * @as(f32, @floatFromInt(@as(i8, @bitCast(q))));
    }
    const ref = try gpa.alloc(f32, k * n);
    defer gpa.free(ref);
    var covered: usize = 0;
    inline for (quantized) |ty| {
        if (kernels.Kernels.intMma(ty)) {
            covered += 1;
            const w = try g.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            for ([_]usize{ 3, m }) |count| {
                @memset(out.bytes(), 0xff);
                if (count == m) {
                    var l = try g.ks.gemmInt(ty, k, n, .none, 0, 0, false, 1);
                    l.groups[1] = (m + kernels.GEMM_INT_ROWS - 1) / kernels.GEMM_INT_ROWS;
                    try g.run(l, &.{ xq, w, out, null, ctl }, &.{ 0, 0, 0, 0, 0 });
                } else {
                    const cfg = kernels.Mat{ .ty = ty, .k = k, .n = n, .m = count, .quantized = true };
                    try std.testing.expect(kernels.Kernels.dp4a(cfg));
                    try g.run(try g.ks.matvec(cfg), &.{ w, xq, out }, &.{ 0, 0, 0 });
                }
                for (0..count) |row| for (0..n) |col| {
                    var want: f64 = 0;
                    var scale: f64 = 0;
                    for (act[row * k ..][0..k], ref[col * k ..][0..k]) |a, v| {
                        const p = @as(f64, a) * v;
                        want += p;
                        scale += @abs(p);
                    }
                    const got = out.as(f32)[row * n + col];
                    if (!(@abs(want - got) <= 1e-5 * scale + 1e-7)) {
                        std.debug.print("{s} count={d} row={d} column={d}: GPU {d}, CPU {d}\n", .{ @tagName(ty), count, row, col, got, want });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    }
    std.debug.print("  {d} CUDA integer types tested\n", .{covered});
    if (std.c.getenv("MOTE_ALL_QUANTS") != null and std.c.getenv("MOTE_NO_DP4A") == null) try std.testing.expectEqual(quantized.len, covered);
}

test "CUDA hyper-connection mix matches dequantized weights for every decode width" {
    if (!metal.is_cuda) return error.SkipZigTest;
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(5046);
    const rng = prng.random();
    const k = 256;
    const hc = 4;
    const xs = k + hc;
    const dim = 73; // Includes a partial output block in both layouts.
    const rows = hc * dim;
    const a = try g.buffer(5 * xs * 4);
    defer a.deinit();
    const h = try g.buffer(5 * rows * 4);
    defer h.deinit();
    const out = try g.buffer(5 * dim * 4);
    defer out.deinit();
    for (h.as(f32)) |*v| v.* = rng.float(f32) * 2 - 1;
    // The same CPU reference covers both paths. Every nonzero 32-value
    // slice is already exactly representable after INT8 quantization.
    for (a.as(f32), 0..) |*v, j| {
        const i = j % xs;
        const q: i32 = if (i < 32) 0 else if (i % 32 == 0) 127 else rng.intRangeAtMost(i32, -127, 127);
        v.* = @as(f32, @floatFromInt(q)) / 65536;
    }
    const ref = try gpa.alloc(f32, rows * k);
    defer gpa.free(ref);
    inline for (.{ GgmlType.q4_k, GgmlType.q6_k, GgmlType.q8_0 }) |ty| {
        const w = try g.buffer(kernels.rowBytes(ty, k) * rows);
        defer w.deinit();
        try makeWeight(ty, rng, k, rows, w.bytes(), ref);
        for (1..6) |m| {
            @memset(out.bytes(), 0xff);
            try g.run(try g.ks.hcMix(ty, k, dim, hc, m, xs), &.{ w, a, h, out }, &.{ 0, 0, 0, 0 });
            for (0..m) |r| for (0..dim) |col| {
                var want: f64 = 0;
                for (0..hc) |stream| {
                    const j = stream * dim + col;
                    var dot: f64 = 0;
                    for (a.as(f32)[r * xs ..][0..k], ref[j * k ..][0..k]) |x, y| dot += @as(f64, x) * y;
                    want += @as(f64, h.as(f32)[r * rows + j]) / (1 + @exp(-dot));
                }
                const got = out.as(f32)[r * dim + col];
                try std.testing.expectApproxEqAbs(want / hc, @as(f64, got), 3e-6);
            };
        }
    }
}

test "CUDA narrow projections preserve the single-warp dot with padded input and output rows" {
    if (!metal.is_cuda) return error.SkipZigTest;
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(2416);
    const rng = prng.random();
    const k = 2048;
    const n = 37;
    const xs = k + 16;
    const os = n + 3;
    const x = try g.buffer(5 * xs * 4);
    defer x.deinit();
    for (x.as(f32)) |*v| v.* = rng.float(f32) - 0.5;
    const out = try g.buffer(5 * os * 4);
    defer out.deinit();
    const ref = try gpa.alloc(f32, k * n);
    defer gpa.free(ref);
    inline for (.{ GgmlType.f32, GgmlType.bf16 }) |ty| {
        const w = try g.buffer(kernels.rowBytes(ty, k) * n);
        defer w.deinit();
        try makeWeight(ty, rng, k, n, w.bytes(), ref);
        // Five rows use the general matvec. Compare the smaller launches
        // to its leading rows, including the guard words in the padding.
        var expected: [5 * os]u32 = undefined;
        for ([_]usize{ 5, 1, 2, 3, 4 }) |m| {
            @memset(out.bytes(), 0xff);
            const launch = try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m, .xs = xs, .os = os });
            try g.run(launch, &.{ w, x, out }, &.{ 0, 0, 0 });
            const words = out.as(u32)[0 .. m * os];
            if (m == 5) @memcpy(&expected, words) else try std.testing.expectEqualSlices(u32, expected[0..words.len], words);
        }
    }
}

test "CUDA stream normalization packs the same records as quant_x" {
    if (!metal.is_cuda) return error.SkipZigTest;
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    const dim = 2048;
    const hc = 4;
    const m = 3;
    const k = dim * hc;
    const h = try g.buffer(m * k * 4);
    defer h.deinit();
    const w = try g.buffer(k * 4);
    defer w.deinit();
    const hn = try g.buffer(m * k * 4);
    defer hn.deinit();
    const bytes = m * (k / 32) * 48;
    const expected = try g.buffer(bytes);
    defer expected.deinit();
    const got = try g.buffer(bytes);
    defer got.deinit();
    var prng = std.Random.DefaultPrng.init(2417);
    const rng = prng.random();
    for (h.as(f32)) |*v| v.* = rng.float(f32) - 0.5;
    @memset(h.as(f32)[0..dim], 0);
    for (w.as(f32)) |*v| v.* = rng.float(f32) - 0.5;
    @memset(expected.bytes(), 0);
    @memset(got.bytes(), 0);
    const pipeline = try g.ks.get("hc", &.{
        .{ .name = "DIM", .value = dim }, .{ .name = "HC", .value = hc },
        .{ .name = "ADD", .value = 0 },   .{ .name = "NORM", .value = 1 },
        .{ .name = "HALF", .value = 0 },  .{ .name = "THREADS", .value = dim / 4 },
        .{ .name = "MOE", .value = 0 },   .{ .name = "PACK_X", .value = 1 },
    });
    try g.run(.{ .pipeline = pipeline, .groups = .{ hc, m, 1 }, .group = .{ dim / 4, 1, 1 } }, &.{ h, w, hn, got }, &.{ 0, 0, 0, 0 });
    try g.run(try g.ks.quantX(k, k, m, false), &.{ hn, expected }, &.{ 0, 0 });
    try std.testing.expectEqualSlices(u8, expected.bytes(), got.bytes());
}

test "CUDA split Q6_K mix preserves the full-precision activation path" {
    if (!metal.is_cuda or std.c.getenv("MOTE_SPLIT_FLOAT") == null) return error.SkipZigTest;
    if (std.c.getenv("MOTE_HC_INT8")) |mode| {
        if (std.mem.eql(u8, std.mem.span(mode), "all")) return error.SkipZigTest;
    }
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(2418);
    const rng = prng.random();
    const k = 256;
    const dim = 73;
    const hc = 4;
    const xs = k + hc;
    const rows = dim * hc;
    const w = try g.buffer(kernels.rowBytes(.q6_k, k) * rows);
    defer w.deinit();
    const ref = try gpa.alloc(f32, k * rows);
    defer gpa.free(ref);
    try makeWeight(.q6_k, rng, k, rows, w.bytes(), ref);
    const a = try g.buffer(5 * xs * 4);
    defer a.deinit();
    const h = try g.buffer(5 * rows * 4);
    defer h.deinit();
    const out = try g.buffer(5 * dim * 4);
    defer out.deinit();
    for (a.as(f32)) |*v| v.* = (rng.float(f32) - 0.5) * 0.03;
    for (h.as(f32)) |*v| v.* = rng.float(f32) - 0.5;
    var expected: [5 * dim]u32 = undefined;
    for ([_]usize{ 5, 1, 2, 3, 4 }) |m| {
        @memset(out.bytes(), 0xff);
        try g.run(try g.ks.hcMix(.q6_k, k, dim, hc, m, xs), &.{ w, a, h, out }, &.{ 0, 0, 0, 0 });
        const words = out.as(u32)[0 .. m * dim];
        if (m == 5) @memcpy(&expected, words) else try std.testing.expectEqualSlices(u32, expected[0..words.len], words);
    }
}

test "CUDA vision GEMM keeps the last 16 inputs and adds bias and residual" {
    if (!metal.is_cuda) return error.SkipZigTest;
    const g = try Gpu.init();
    defer g.deinit();
    const m = 132;
    const k = 4304;
    const n = 130;
    const a = try g.buffer(m * k * 2);
    defer a.deinit();
    const b = try g.buffer(n * k * 2);
    defer b.deinit();
    const bias = try g.buffer(n * 4);
    defer bias.deinit();
    const out = try g.buffer(m * n * 4);
    defer out.deinit();
    const ctl = try g.buffer(16);
    defer ctl.deinit();
    ctl.as(u32)[1] = m / 4;
    // Only the partial K tile contributes. Both output axes also have partial tiles.
    for (0..m) |r| @memset(a.as(f16)[(r + 1) * k - 16 ..][0..16], @floatFromInt(r + 1));
    for (0..n) |c| {
        @memset(b.as(f16)[(c + 1) * k - 16 ..][0..16], @floatFromInt(c + 1));
        bias.as(f32)[c] = @floatFromInt(c);
    }
    @memset(out.as(f32), -0.5);
    var l = try g.ks.gemm(k, n, .bias_add, 1, 0, false, 4);
    l.groups[1] = (m + kernels.GEMM_ROWS - 1) / kernels.GEMM_ROWS;
    try g.run(l, &.{ a, b, out, bias, ctl }, &.{ 0, 0, 0, 0, 0 });
    for (0..m) |r| for (0..n) |c| {
        const want: f32 = @floatFromInt((r + 1) * (c + 1) * 16 + c);
        try std.testing.expectEqual(want - 0.5, out.as(f32)[r * n + c]);
    };
}

test "CUDA vision attention matches full noncausal softmax on partial tiles and 72-wide heads" {
    if (!metal.is_cuda) return error.SkipZigTest;
    const g = try Gpu.init();
    defer g.deinit();
    const n = 68;
    const hd = 72;
    const heads = 2;
    const stride = n * hd * heads;
    const qkv = try g.buffer(3 * stride * 2);
    defer qkv.deinit();
    const out = try g.buffer(stride * 2);
    defer out.deinit();
    var prng = std.Random.DefaultPrng.init(72);
    const rng = prng.random();
    const x = qkv.as(f16);
    for (x) |*v| v.* = @floatCast(rng.float(f32) * 2 - 1);
    const p = try g.ks.get("vis_attn", &.{
        .{ .name = "HEADS", .value = heads }, .{ .name = "HD", .value = hd },
        .{ .name = "TM", .value = 64 },       .{ .name = "TN", .value = 32 },
        .{ .name = "SGS", .value = 4 },
    });
    var cmds = g.dev.commands();
    g.dev.publish(qkv, 0, qkv.len());
    cmds.setPipeline(p);
    cmds.setBuffer(qkv, 0, 0);
    cmds.setBuffer(out, 0, 1);
    cmds.setBytes(std.mem.asBytes(&[2]u32{ n, 34 }), 2);
    cmds.dispatch(.{ heads, (n + 63) / 64, 1 }, .{ 128, 1, 1 });
    g.dev.fetch(out, 0, out.len());
    cmds.commit();
    try cmds.wait();
    for (0..heads) |h| for (0..n) |i| {
        var total: f64 = 0;
        var sum: [hd]f64 = @splat(0);
        for (0..n) |j| {
            const key = stride + (h * n + j) * hd;
            var dot: f64 = 0;
            for (0..hd) |d| dot += @as(f64, x[(h * n + i) * hd + d]) * x[key + d];
            const weight = @exp(dot / @sqrt(@as(f64, hd)));
            total += weight;
            for (0..hd) |d| sum[d] += weight * x[key + stride + d];
        }
        for (0..hd) |d| {
            const got: f64 = out.as(f16)[(i * heads + h) * hd + d];
            try std.testing.expectApproxEqAbs(sum[d] / total, got, 3e-4);
        }
    };
}
