//! The chunk family's kernels that tests/quants.zig does not reach, against a CPU reference: `gemm` (every linear
//! over a prompt) and GatedDeltaNet's recurrence over a prompt, `gdn_scan` where the GPU runs its threadgroup of
//! 1,024 threads and `gdn_walk` everywhere (the engine uses it where gdn_scan cannot run: an M1 Max).
//! Run with `./build.sh test`.
const std = @import("std");
const mote = @import("mote");
const metal = mote.metal;
const kernels = mote.kernels;
const Ctl = mote.model.Ctl;
const gpa = std.testing.allocator;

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

    /// Runs one launch with buffer `bufs[i]` bound at index `idx[i]`, and waits. Returns its seconds of GPU.
    fn run(g: *Gpu, l: kernels.Launch, bufs: []const metal.Buffer, idx: []const usize) !f64 {
        const c = g.dev.commands();
        for (bufs, idx) |b, i| c.setBuffer(b, 0, i);
        c.launch(l);
        c.commit();
        try c.wait();
        return c.gpuSeconds();
    }

    fn zeroed(g: *Gpu, len: usize) !metal.Buffer {
        const b = try g.dev.buffer(len);
        @memset(b.bytes(), 0);
        return b;
    }

    fn ctl(g: *Gpu, n: usize, keep: usize) !metal.Buffer {
        const b = try g.zeroed(@sizeOf(Ctl));
        const c: *Ctl = @ptrCast(@alignCast(b.bytes().ptr));
        c.n = @intCast(n);
        c.keep = @intCast(keep);
        return b;
    }
};

fn half(v: f32) f16 {
    return @floatCast(v);
}

/// out[rows, n] = a[rows, k] b[n, k]^T through `gemm`, against f64 dot products of the same halfs, each to 1e-4 of
/// its sum of magnitudes.
fn checkGemm(g: *Gpu, k: usize, n: usize, rows: usize, rng: std.Random) !void {
    const padded = (rows + kernels.GEMM_ROWS - 1) / kernels.GEMM_ROWS * kernels.GEMM_ROWS;
    const a = try g.zeroed(padded * k * 2);
    defer a.deinit();
    const b = try g.zeroed(n * k * 2);
    defer b.deinit();
    const out = try g.zeroed(rows * n * 4);
    defer out.deinit();
    const ctl = try g.ctl(rows, rows);
    defer ctl.deinit();
    const av = a.as(f16)[0 .. rows * k];
    const bv = b.as(f16)[0 .. n * k];
    for (av) |*v| v.* = half(rng.float(f32) - 0.5);
    for (bv) |*v| v.* = half(rng.float(f32) - 0.5);

    var l = try g.ks.gemm(k, n, .none, 0, 0, false, 1);
    l.groups[1] = padded / kernels.GEMM_ROWS;
    _ = try g.run(l, &.{ a, b, out, ctl }, &.{ 0, 1, 2, 4 });

    const got = out.as(f32);
    var worst: f64 = 0;
    var bad: usize = 0;
    for (0..rows) |m| for (0..n) |o| {
        var want: f64 = 0;
        var scale: f64 = 0;
        for (av[m * k ..][0..k], bv[o * k ..][0..k]) |x, w| {
            const p = @as(f64, x) * @as(f64, w);
            want += p;
            scale += @abs(p);
        }
        const err = @abs(want - got[m * n + o]) / (scale + 1e-30);
        worst = @max(worst, err);
        if (err > 1e-4) {
            if (bad < 5) std.debug.print("  gemm k={d} n={d} rows={d}: out[{d}][{d}] gpu {d} cpu {d}\n", .{ k, n, rows, m, o, got[m * n + o], want });
            bad += 1;
        }
    };
    std.debug.print("  gemm k={d} n={d} rows={d}: worst error {e:.2} of the sum of magnitudes, {d} of {d} outputs off\n", .{ k, n, rows, worst, bad, rows * n });
    if (bad > 0) return error.TestUnexpectedResult;
}

test "gemm equals a CPU matrix product: ragged rows, both tile widths" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const cases = [_][3]usize{
        .{ 2048, 64, 64 }, // one tile
        .{ 2048, 4096, 9 }, // the fewest rows a chunk takes
        .{ 2048, 260, 100 }, // the hyper-connections' 260 outputs: the half-width tile, ragged rows
        .{ 2048, 2048, 300 },
        .{ 4096, 2048, 130 }, // ssm_out's shape
    };
    var failed = false;
    for (cases) |c| checkGemm(g, c[0], c[1], c[2], prng.random()) catch {
        failed = true;
    };
    if (failed) return error.TestUnexpectedResult;
}

const DK = 128;
const C = 64;

/// One GatedDeltaNet head over `n` tokens on the CPU, in f64 from the same halfs the GPU reads:
///   S *= exp(g);  u = b (v - S k);  S += u k^T;  o = S q
/// `s` is the head's state [value][key], updated in place; `kept` receives it as it stood ahead of row `keep`.
fn refHead(nk: usize, nv: usize, t: usize, n: usize, keep: usize, gin: []const f16, gb: []const f32, s: []f64, out: []f64, kept: []f64) void {
    const ch = (2 * nk + nv) * DK;
    const key = t % nk;
    for (0..n) |r| {
        if (r == keep) @memcpy(kept, s);
        const q = gin[r * ch + key * DK ..][0..DK];
        const kv = gin[r * ch + (nk + key) * DK ..][0..DK];
        const v = gin[r * ch + (2 * nk + t) * DK ..][0..DK];
        const decay = @exp(@as(f64, gb[r * 2 * nv + t]));
        const beta: f64 = gb[r * 2 * nv + nv + t];
        for (s) |*e| e.* *= decay;
        for (0..DK) |vd| {
            const row = s[vd * DK ..][0..DK];
            var sk: f64 = 0;
            for (row, kv) |e, x| sk += e * @as(f64, x);
            const u = beta * (@as(f64, v[vd]) - sk);
            var o: f64 = 0;
            for (row, kv, q) |*e, x, y| {
                e.* += u * @as(f64, x);
                o += e.* * @as(f64, y);
            }
            out[(r * nv + t) * DK + vd] = o;
        }
    }
}

fn normalize(v: []f32, scale: f32) void {
    var sum: f32 = 0;
    for (v) |x| sum += x * x;
    const f = scale / @sqrt(sum);
    for (v) |*x| x.* *= f;
}

/// Largest |gpu - cpu| over an array, as a share of the largest |cpu|.
fn relErr(got: []const f32, want: []const f64) struct { err: f64, at: usize } {
    var peak: f64 = 0;
    for (want) |w| peak = @max(peak, @abs(w));
    var worst: f64 = 0;
    var at: usize = 0;
    for (got, want, 0..) |x, w, i| {
        const e = @abs(@as(f64, x) - w);
        if (!(e <= worst)) {
            worst = e;
            at = i;
        }
    }
    return .{ .err = worst / (peak + 1e-30), .at = at };
}

const Recurrence = enum { gdn_scan, gdn_walk };

/// `which` over `n` tokens from a random state, against `refHead`: the outputs, the state it leaves and the copy
/// it keeps ahead of row `keep`, each to a share of that array's largest value. gdn_scan holds the state and the
/// block's u as halfs between products, so it is the less exact.
fn checkScan(g: *Gpu, which: Recurrence, nk: usize, nv: usize, n: usize, keep: usize, rng: std.Random) !void {
    const tol: f64 = if (which == .gdn_scan) 2e-2 else 1e-4;
    const ch = (2 * nk + nv) * DK;
    const padded = (n + C - 1) / C * C;
    const gin = try g.zeroed(padded * ch * 2);
    defer gin.deinit();
    const gb = try g.zeroed(padded * 2 * nv * 4);
    defer gb.deinit();
    const state = try g.zeroed(nv * DK * DK * 4);
    defer state.deinit();
    const out = try g.zeroed(padded * nv * DK * 4);
    defer out.deinit();
    const kept = try g.zeroed(nv * DK * DK * 4);
    defer kept.deinit();
    const work = try g.zeroed(nv * DK * (2 * DK + 8 * C));
    defer work.deinit();
    const ctl = try g.ctl(n, keep);
    defer ctl.deinit();

    // q and k L2-normed per head (q also by 1/sqrt(DK)), as gdn_prep leaves them; v in [-1, 1).
    const gv = gin.as(f16)[0 .. n * ch];
    var tmp: [DK]f32 = undefined;
    for (0..n) |r| for (0..2 * nk + nv) |h| {
        for (&tmp) |*x| x.* = 2 * rng.float(f32) - 1;
        if (h < 2 * nk) normalize(&tmp, if (h < nk) 1 / @sqrt(@as(f32, DK)) else 1);
        for (gv[r * ch + h * DK ..][0..DK], tmp) |*d, x| d.* = half(x);
    };
    // Log decays in (-0.5, 0], strengths in (0, 1).
    const bv = gb.as(f32)[0 .. n * 2 * nv];
    for (0..n) |r| for (0..nv) |t| {
        bv[r * 2 * nv + t] = -0.5 * rng.float(f32);
        bv[r * 2 * nv + nv + t] = rng.float(f32);
    };
    const sv = state.as(f32)[0 .. nv * DK * DK];
    for (sv) |*x| x.* = rng.float(f32) - 0.5;

    const s_ref = try gpa.alloc(f64, nv * DK * DK);
    defer gpa.free(s_ref);
    for (s_ref, sv) |*d, x| d.* = x;
    const o_ref = try gpa.alloc(f64, n * nv * DK);
    defer gpa.free(o_ref);
    const k_ref = try gpa.alloc(f64, nv * DK * DK);
    defer gpa.free(k_ref);
    for (0..nv) |t| refHead(nk, nv, t, n, keep, gv, bv, s_ref[t * DK * DK ..][0 .. DK * DK], o_ref, k_ref[t * DK * DK ..][0 .. DK * DK]);

    const base = [_]metal.Macro{
        .{ .name = "NK", .value = @intCast(nk) }, .{ .name = "NV", .value = @intCast(nv) },
        .{ .name = "DK", .value = DK },           .{ .name = "CH", .value = @intCast(ch) },
    };
    var seconds: f64 = 0;
    switch (which) {
        .gdn_scan => {
            const p = try g.ks.get("gdn_scan", &(base ++ .{g.ks.run()}));
            if (p.maxThreads() < 1024) return error.SkipZigTest;
            seconds = try g.run(.{ .pipeline = p, .groups = .{ 1, nv, 1 }, .group = .{ 1024, 1, 1 } }, &.{ gin, gb, state, out, ctl, kept, work }, &.{ 0, 1, 2, 3, 4, 5, 6 });
        },
        .gdn_walk => {
            const p = try g.ks.get("gdn_walk", &base);
            seconds = try g.run(.{ .pipeline = p, .groups = .{ DK, nv, 1 }, .group = .{ 32, 1, 1 } }, &.{ gin, gb, state, out, ctl, kept }, &.{ 0, 1, 2, 3, 4, 5 });
        },
    }

    const eo = relErr(out.as(f32)[0 .. n * nv * DK], o_ref);
    const es = relErr(state.as(f32)[0 .. nv * DK * DK], s_ref);
    const ek = if (keep < n) relErr(kept.as(f32)[0 .. nv * DK * DK], k_ref) else @TypeOf(eo){ .err = 0, .at = 0 };
    std.debug.print("  {s} nk={d} nv={d} n={d} keep={d}: out {e:.2}, state {e:.2}, kept {e:.2}, {d:.2} ms of GPU\n", .{ @tagName(which), nk, nv, n, keep, eo.err, es.err, ek.err, seconds * 1000 });
    if (eo.err > tol) {
        const i = eo.at;
        std.debug.print("    worst out: row {d} head {d} dim {d}: gpu {d} cpu {d}\n", .{ i / (nv * DK), i / DK % nv, i % DK, out.as(f32)[i], o_ref[i] });
    }
    if (eo.err > tol or es.err > tol or ek.err > tol) return error.TestUnexpectedResult;
}

test "GatedDeltaNet's recurrence over a chunk equals the CPU's: one token, whole and ragged blocks, the kept state" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    std.debug.print("\n  GPU {s}\n", .{g.dev.architecture()});
    // nk, nv, n, keep (n: nowhere). The model's heads are nk 16, nv 32; 8192 rows is the longest chunk.
    const cases = [_][4]usize{
        .{ 1, 2, 1, 1 },
        .{ 1, 2, 64, 64 },
        .{ 1, 2, 100, 64 },
        .{ 16, 32, 37, 37 },
        .{ 16, 32, 200, 128 },
        .{ 16, 32, 2048, 1024 },
    };
    var failed = false;
    for ([_]Recurrence{ .gdn_scan, .gdn_walk }) |which| {
        var prng = std.Random.DefaultPrng.init(11);
        for (cases) |c| checkScan(g, which, c[0], c[1], c[2], c[3], prng.random()) catch |e| {
            if (e != error.SkipZigTest) failed = true else {
                std.debug.print("  gdn_scan: not run, this GPU gives it fewer than the 1,024 threads a threadgroup it needs (the engine uses gdn_walk)\n", .{});
                break;
            }
        };
    }
    if (failed) return error.TestUnexpectedResult;
}
