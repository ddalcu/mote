//! Images. A picture's bytes become the rows the trunk takes in place of token embeddings: the platform decodes it, it is
//! resized as the release's processor does (to whole 2 x 2 blocks of patches within the pixel bounds, by Pillow's
//! bicubic), cut into patches and run through the mmproj's tower on the GPU: the patch embedding, the tower's
//! blocks, and the merger that makes one row of the trunk's width out of each block of patches. Math: transformers'
//! modeling_qwen4_exp.py (`Qwen4ExpVisionModel`).
const std = @import("std");
const gguf = @import("gguf.zig");
const quants = @import("quants.zig");
const metal = @import("gpu.zig");
const kernels = @import("kernels.zig");
const model = @import("model.zig");
const os = @import("os.zig");

const Buf = metal.Buffer;
/// What an image takes on its way to rows is freed with it: a tower's own allocator may never free.
const scratch = std.heap.c_allocator;

/// The pixels an image is brought within. The least is the release's (preprocessor_config.json); its most is 16.7
/// million, which the tower would take minutes over, every patch attending every patch: 1536 x 1536, 2,304 tokens,
/// as mlx-serve caps it.
const min_pixels = 256 * 256;
const max_pixels = 1536 * 1536;

/// Allow CUDA space for the largest Qwen4 image in addition to its weights.
/// At most 9,216 patches, two 1152-wide streams, heads and the 4304-wide MLP.
/// Round up for the control block, parameters and combined patch convolution.
const workspace: usize = 208 << 20;

/// A low-memory CUDA server can stage one linear at a time. With head scratch
/// it also lends the classifier's device memory to the two largest temporaries.
pub const Mode = enum {
    resident,
    stream,
    borrow,

    pub fn select(mtp: bool) Mode {
        if (metal.is_cuda) {
            if (!mtp and std.c.getenv("MOTE_HEAD_SCRATCH") != null) return .borrow;
            if (std.c.getenv("MOTE_STREAM_VISION") != null) return .stream;
        }
        return .resident;
    }

    pub fn bytes(mode: Mode, file: usize) usize {
        if (!metal.is_cuda) return file;
        // The widest single weight is the merger's 4608 x 4608 matrix.
        return switch (mode) {
            .resident => file + workspace,
            .stream => workspace + (42 << 20),
            .borrow => 120 << 20,
        };
    }
};

extern "c" fn CFDataCreate(allocator: ?*anyopaque, bytes: [*]const u8, len: isize) ?*anyopaque;
extern "c" fn CFRelease(object: ?*anyopaque) void;
extern "c" fn CGImageSourceCreateWithData(data: ?*anyopaque, options: ?*anyopaque) ?*anyopaque;
extern "c" fn CGImageSourceCreateImageAtIndex(source: ?*anyopaque, index: usize, options: ?*anyopaque) ?*anyopaque;
extern "c" fn CGImageGetWidth(image: ?*anyopaque) usize;
extern "c" fn CGImageGetHeight(image: ?*anyopaque) usize;
extern "c" fn CGColorSpaceCreateDeviceRGB() ?*anyopaque;
extern "c" fn CGBitmapContextCreate(data: [*]u8, w: usize, h: usize, bits: usize, row_bytes: usize, space: ?*anyopaque, info: u32) ?*anyopaque;
extern "c" fn CGContextSetRGBFillColor(ctx: ?*anyopaque, r: f64, g: f64, b: f64, a: f64) void;
extern "c" fn CGContextFillRect(ctx: ?*anyopaque, rect: Rect) void;
extern "c" fn CGContextDrawImage(ctx: ?*anyopaque, rect: Rect, image: ?*anyopaque) void;
const Rect = extern struct { x: f64 = 0, y: f64 = 0, w: f64, h: f64 };

/// Pixels of four bytes, red, green, blue and one unused, row by row from the top.
const Pixels = @import("image_linux.zig").Pixels;

/// kernels/vision.h `Grid`.
const Grid = extern struct { rows: u32, gw: u32 };

/// A weight as `gemm` binds it: `n` rows of `k` halfs.
const Weight = struct {
    buf: Buf,
    off: usize,
    k: usize,
    n: usize,
    source: ?[]const u8 = null,
    convert: ?kernels.Launch = null,
};

/// An image on its way through the tower: the streams, a row a patch (the trunk's rows at the end); a block's
/// normed input, then its attention's output; its queries, keys and values, a patch's in a row, and as a matrix a
/// head; its MLP's hidden rows.
const Work = struct {
    x: Buf,
    h: Buf,
    heads: Buf,
    // The QKV projection is consumed by RoPE before the MLP needs this buffer.
    hidden: Buf,
    grid: Grid = undefined,
    borrowed: bool = false,

    fn deinit(w: Work) void {
        w.x.deinit();
        w.h.deinit();
        if (!w.borrowed) {
            w.heads.deinit();
            w.hidden.deinit();
        }
    }
};

/// Queries, keys and simdgroups in an attention tile. CUDA assigns each warp
/// 16 queries. The Metal tile was tuned on M5 Ultra and M4 Max.
const attn_rows = if (metal.is_cuda) 64 else 16;
const attn_keys = if (metal.is_cuda) 32 else 64;
const attn_simdgroups = if (metal.is_cuda) 4 else 2;

/// An image's rows for the trunk, `gh * gw` of them, row by row of the grid.
pub const Rows = struct { gh: u32, gw: u32, rows: []f32 };

pub const Tower = struct {
    gpa: std.mem.Allocator,
    dev: metal.Device,
    ker: *kernels.Kernels,
    file: gguf.File,
    /// The 2-D weights as halfs: bound where the file has them when it has them so, else decoded once.
    weights: std.StringHashMapUnmanaged(Weight) = .empty,
    /// Every 1-D tensor as f32, and where each starts.
    params: Buf,
    param_at: std.StringHashMapUnmanaged(usize) = .empty,
    /// The learned positions, a row per cell of a `side` x `side` grid.
    table: []f32,
    side: usize,
    /// `gemm` reads its row count from a forward's control block: the tower's own.
    ctl: Buf,
    /// Aliased weights share one allocation. Release it only once if loading fails.
    owned: std.ArrayList(Buf) = .empty,
    /// The server serializes images. Keep their CUDA workspace ahead of optional cache entries.
    work: ?Work = null,
    mode: Mode,
    pinned: ?[]u8 = null,
    /// Only set for the no-MTP profile with an existing output-weight snapshot.
    loan: ?*model.Model,
    blocks: usize,
    dim: usize,
    heads: usize,
    patch: usize,
    /// The trunk's width.
    out: usize,

    /// The tower of the mmproj at `path`, for a trunk `width` wide.
    pub fn load(gpa: std.mem.Allocator, dev: metal.Device, ker: *kernels.Kernels, path: []const u8, width: usize, mode: Mode, trunk: ?*model.Model) !*Tower {
        var file = try gguf.File.open(gpa, path);
        errdefer file.deinit();
        const p = "clip.vision.";
        const mean = file.getArray(p ++ "image_mean") orelse return error.UnsupportedTower;
        const scale = file.getArray(p ++ "image_std") orelse return error.UnsupportedTower;
        // What the code below assumes of it: Qwen's merger over 2 x 2 patches, and pixels scaled to -1..1.
        if (!std.mem.eql(u8, file.getString("clip.projector_type") orelse "", "qwen3vl_merger") or file.getInt(p ++ "spatial_merge_size") != 2 or
            try dimension(&file, p ++ "projection_dim") != width or file.firstUnsupportedTensor() != null) return error.UnsupportedTower;
        for ([_]gguf.Array{ mean, scale }) |arr| {
            if (arr.len != 3 or (arr.elem_type != .f32 and arr.elem_type != .f64)) return error.UnsupportedTower;
            for (0..3) |i| if (arr.float(i) != 0.5) return error.UnsupportedTower;
        }
        const t = try gpa.create(Tower);
        errdefer gpa.destroy(t);
        t.* = .{
            .gpa = gpa,
            .dev = dev,
            .ker = ker,
            .file = file,
            .mode = mode,
            .loan = if (mode == .borrow) trunk orelse return error.NoHeadScratch else null,
            .params = undefined,
            .table = &.{},
            .side = undefined,
            .ctl = undefined,
            .blocks = try dimension(&file, p ++ "block_count"),
            .dim = try dimension(&file, p ++ "embedding_length"),
            .heads = try dimension(&file, p ++ "attention.head_count"),
            .patch = try dimension(&file, p ++ "patch_size"),
            .out = width,
        };
        errdefer {
            for (t.owned.items) |buf| buf.deinit();
            if (metal.is_cuda) if (t.pinned) |pinned| dev.freePinned(pinned);
            t.owned.deinit(gpa);
            t.param_at.deinit(gpa);
            t.weights.deinit(gpa);
            gpa.free(t.table);
        }
        try t.validate();
        t.ctl = try t.own(try dev.hostBuffer(@sizeOf(model.Ctl)));
        try t.wrap();
        if (metal.is_cuda) t.work = try t.allocWork(max_pixels / (t.patch * t.patch));
        errdefer if (t.work) |work| work.deinit();
        // A first image now rather than in a request: the kernels compile on first use.
        var gray: [64 * 64 * 4]u8 = @splat(128);
        scratch.free((try t.run(scratch, .{ .px = &gray, .w = 64, .h = 64 })).rows);
        return t;
    }

    fn own(t: *Tower, buf: Buf) !Buf {
        errdefer buf.deinit();
        try t.owned.append(t.gpa, buf);
        return buf;
    }

    fn dimension(f: *const gguf.File, key: []const u8) !usize {
        const value = f.getInt(key) orelse return error.UnsupportedTower;
        if (value <= 0) return error.UnsupportedTower;
        return @intCast(value);
    }

    fn expect(t: *const Tower, block: []const u8, leaf: []const u8, shape: []const usize) !void {
        var buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ block, leaf });
        const ten = t.file.tensors.get(name) orelse return error.MissingTensor;
        if (ten.n_dims != shape.len) return error.UnsupportedTower;
        for (shape, 0..) |d, i| if (ten.dims[i] != d) return error.UnsupportedTower;
    }

    fn projection(t: *const Tower, block: []const u8, comptime leaf: []const u8, k: usize, n: usize) !void {
        try t.expect(block, leaf ++ ".weight", &.{ k, n });
        try t.expect(block, leaf ++ ".bias", &.{n});
    }

    /// A nearby projector can belong to another model. Check the shapes used
    /// to size the shared buffers before launching anything against them.
    fn validate(t: *Tower) !void {
        const d = t.dim;
        const ffn = try dimension(&t.file, "clip.vision.feed_forward_length");
        if (t.file.maps.len != 1 or t.blocks > 256 or t.patch != 16 or
            d < 3 * t.patch * t.patch or d > 4096 or d % 128 != 0 or
            d % t.heads != 0 or d / t.heads % 8 != 0 or d / t.heads > 256 or
            t.out > 4 * d or t.out % 2 != 0 or ffn % 8 != 0 or ffn > 65536) return error.UnsupportedTower;
        const pos = t.file.tensors.get("v.position_embd.weight") orelse return error.MissingTensor;
        if (pos.n_dims != 2 or pos.dims[0] != d or pos.dims[1] == 0) return error.UnsupportedTower;
        try t.expect("v.", "patch_embd.weight", &.{ t.patch, t.patch, 3, d });
        try t.expect("v.", "patch_embd.weight.1", &.{ t.patch, t.patch, 3, d });
        try t.expect("v.", "patch_embd.bias", &.{d});
        try t.expect("v.", "post_ln.weight", &.{d});
        try t.expect("v.", "post_ln.bias", &.{d});
        try t.projection("", "mm.0", 4 * d, 4 * d);
        try t.projection("", "mm.2", 4 * d, t.out);
        for (0..t.blocks) |i| {
            var buf: [16]u8 = undefined;
            const block = try std.fmt.bufPrint(&buf, "v.blk.{d}.", .{i});
            for ([_][]const u8{ "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias" }) |leaf| try t.expect(block, leaf, &.{d});
            try t.projection(block, "attn_qkv", d, 3 * d);
            try t.projection(block, "attn_out", d, d);
            try t.projection(block, "ffn_up", d, ffn);
            try t.projection(block, "ffn_down", ffn, d);
        }
    }

    /// The file's tensors as the kernels take them.
    fn wrap(t: *Tower) !void {
        const gpa = t.gpa;
        const tensors = &t.file.tensors;
        const page = std.heap.pageSize();
        const mapped = t.file.maps[0];
        const stream = metal.is_cuda and t.mode != .resident;
        var largest: usize = 0;
        if (stream) for (tensors.values()) |ten| {
            if (ten.n_dims == 2) largest = @max(largest, @as(usize, @intCast(ten.size)));
        };
        if (metal.is_cuda and stream) {
            if (mapped.len <= 1 << 30) t.pinned = t.dev.pinCopy(mapped) catch null;
            std.debug.print("vision: streaming weights from {s} memory\n", .{if (t.pinned != null) "pinned" else "pageable"});
        }
        const map = try t.own(if (!stream)
            try t.dev.bufferNoCopy(if (metal.is_cuda) mapped else mapped.ptr[0 .. (mapped.len + page - 1) / page * page])
        else if (t.pinned != null)
            try t.dev.buffer(largest)
        else
            try t.dev.hostBuffer(largest));
        var floats: usize = 0;
        for (tensors.values()) |ten| floats += if (ten.n_dims == 1) @as(usize, @intCast(ten.elems())) else 0;
        t.params = try t.own(try t.dev.hostBuffer(floats * 4));
        const params = t.params.as(f32);
        var at: usize = 0;
        // A still image is both frames of the patch embedding's two-frame convolution: its two kernels add up to
        // one weight, a row an output, a patch's pixels by colour, row and column.
        const stem = "v.patch_embd.weight";
        const k = 3 * t.patch * t.patch;
        const kernel = try gpa.alloc(f32, 2 * t.dim * k);
        defer gpa.free(kernel);
        for (tensors.keys(), tensors.values()) |name, ten| {
            const n: usize = @intCast(ten.elems());
            if (ten.n_dims == 1) {
                try quants.dequantize(ten.ty, ten.data, params[at..][0..n]);
                try t.param_at.put(gpa, name, at * 4);
                at += n;
            } else if (std.mem.eql(u8, name, "v.position_embd.weight")) {
                t.table = try gpa.alloc(f32, n);
                try quants.dequantize(ten.ty, ten.data, t.table);
                t.side = std.math.sqrt(n / t.dim);
                if (t.side == 0 or t.side * t.side * t.dim != n) return error.UnsupportedTower;
            } else if (std.mem.eql(u8, name, stem) or std.mem.eql(u8, name, stem ++ ".1")) {
                if (n != t.dim * k) return error.UnsupportedTower;
                try quants.dequantize(ten.ty, ten.data, kernel[@intFromBool(name.len > stem.len) * n ..][0..n]);
            } else {
                if (ten.n_dims != 2 or n == 0 or n % 4 != 0 or ten.offset % 16 != 0) return error.UnsupportedTower;
                var w: Weight = .{ .buf = map, .off = @intCast(ten.offset), .k = @intCast(ten.dims[0]), .n = @intCast(ten.dims[1]) };
                if (stream) {
                    if (ten.ty != .f16 and ten.ty != .bf16) return error.UnsupportedTower;
                    w.source = if (t.pinned) |mem| mem[w.off..][0..ten.data.len] else ten.data;
                    w.off = 0;
                    if (ten.ty == .bf16) w.convert = try t.ker.dequantHalf(ten.ty, n);
                } else if (ten.ty != .f16) {
                    // On CUDA map is a private device copy. Each BF16 thread reads
                    // and writes its own four weights, so no second tower is needed.
                    if (!metal.is_cuda or ten.ty != .bf16) {
                        w.buf = try t.own(try t.dev.buffer(n * 2));
                        w.off = 0;
                    }
                    const l = try t.ker.dequantHalf(ten.ty, n);
                    var cmds = t.dev.commands();
                    cmds.setPipeline(l.pipeline);
                    cmds.setBuffer(map, @intCast(ten.offset), 0);
                    cmds.setBuffer(w.buf, w.off, 1);
                    cmds.dispatch(l.groups, l.group);
                    cmds.commit();
                    try cmds.wait();
                }
                try t.weights.put(gpa, name, w);
            }
        }
        const sum = try t.own(try t.dev.hostBuffer(t.dim * k * 2));
        for (sum.as(f16), kernel[0 .. t.dim * k], kernel[t.dim * k ..]) |*to, a, b| to.* = @floatCast(a + b);
        try t.weights.put(gpa, stem, .{ .buf = sum, .off = 0, .k = k, .n = t.dim });
        t.dev.publish(t.params, 0, floats * 4);
        t.dev.publish(sum, 0, t.dim * k * 2);
    }

    /// The image in `bytes` as the trunk's rows, which are `a`'s.
    pub fn embed(t: *Tower, a: std.mem.Allocator, bytes: []const u8) !Rows {
        const clock = os.nowNs();
        const image = try decode(bytes);
        defer scratch.free(image.px);
        const rows = try t.run(a, image);
        std.debug.print("image: {d} x {d}, {d} tokens in {d:.0} ms\n", .{ image.w, image.h, rows.gh * rows.gw, os.msSince(clock) });
        return rows;
    }

    fn allocWork(t: *const Tower, n: usize) !Work {
        const ffn = (try t.weight("v.blk.0.", "ffn_up")).n;
        const x = try t.dev.hostBuffer(n * t.dim * 4);
        errdefer x.deinit();
        const h = try t.dev.hostBuffer(n * t.dim * 2);
        errdefer h.deinit();
        const head_bytes = (n * 3 * t.dim + attn_keys * t.dim / t.heads) * 2;
        const mlp_bytes = n * @max(ffn, 3 * t.dim) * 2;
        if (metal.is_cuda) if (t.loan) |md| {
            const view = md.head_space orelse return error.NoHeadScratch;
            const split = std.mem.alignForward(usize, head_bytes, 256);
            if (split + mlp_bytes > view.len()) return error.OutOfMemory;
            return .{
                .x = x,
                .h = h,
                .heads = .{ .id = view.id, .len_ = head_bytes },
                .hidden = .{ .id = view.id + split, .len_ = mlp_bytes },
                .borrowed = true,
            };
        };
        const heads = try t.dev.buffer(head_bytes);
        errdefer heads.deinit();
        const hidden = try t.dev.buffer(mlp_bytes);
        return .{ .x = x, .h = h, .heads = heads, .hidden = hidden };
    }

    fn run(t: *Tower, a: std.mem.Allocator, image: Pixels) !Rows {
        const size = try fit(image.h, image.w, 2 * t.patch);
        const px = if (size[1] == image.w and size[0] == image.h) image.px else try resize(image, size[1], size[0]);
        defer if (px.ptr != image.px.ptr) scratch.free(px);
        // The grid in patches, and the patches in merge order.
        const gh = size[0] / t.patch;
        const gw = size[1] / t.patch;
        const n = gh * gw;
        const k = 3 * t.patch * t.patch;
        var work = t.work orelse try t.allocWork(n);
        defer if (t.work == null) work.deinit();
        work.grid = .{ .rows = @intCast(n), .gw = @intCast(gw) };
        const x = work.x;
        const h = work.h;
        const patches = h.as(f16);
        const positions = x.as(f32);
        for (0..n) |m| {
            const row = m / 4 / (gw / 2) * 2 + m % 4 / 2;
            const col = m / 4 % (gw / 2) * 2 + m % 2;
            for (0..3) |c| for (0..t.patch) |y| for (0..t.patch) |i| {
                const v: f32 = @floatFromInt(px[((row * t.patch + y) * size[1] + col * t.patch + i) * 4 + c]);
                patches[m * k + (c * t.patch + y) * t.patch + i] = @floatCast(v / 127.5 - 1);
            };
            // The patch's learned position: the table's grid stretched over the image's, corner on corner.
            const top, const down = along(row, gh, t.side);
            const left, const right = along(col, gw, t.side);
            const cell = positions[m * t.dim ..][0..t.dim];
            @memset(cell, 0);
            for ([_]usize{ top, @min(top + 1, t.side - 1) }, [_]f32{ 1 - down, down }) |ty, wy| {
                for ([_]usize{ left, @min(left + 1, t.side - 1) }, [_]f32{ 1 - right, right }) |tx, wx| {
                    for (cell, t.table[(ty * t.side + tx) * t.dim ..][0..t.dim]) |*to, from| to.* += wy * wx * from;
                }
            }
        }

        const pool = metal.Pool.open();
        defer pool.close();
        if (metal.is_cuda) t.dev.bind();
        // Restore the classifier before its next use, including on an encoding error.
        if (t.loan) |md| md.restore_head = true;
        t.ctl.as(model.Ctl)[0].n = @intCast(n / 4);
        t.dev.publish(t.ctl, @offsetOf(model.Ctl, "n"), @sizeOf(u32));
        t.dev.publish(x, 0, n * t.dim * 4);
        t.dev.publish(h, 0, n * k * 2);
        // The patch embedding, each block and the merger are a command buffer each: a large image's attention
        // takes its time. An encoder must end, whatever became of its dispatches.
        for (0..t.blocks + 2) |stage| {
            var cmds = t.dev.commands();
            const encoded = t.encode(&cmds, stage, work);
            if (stage > t.blocks) t.dev.fetch(x, 0, n / 4 * t.out * 4);
            cmds.commit();
            try cmds.wait();
            try encoded;
        }
        return .{ .gh = @intCast(gh / 2), .gw = @intCast(gw / 2), .rows = try a.dupe(f32, x.as(f32)[0 .. n / 4 * t.out]) };
    }

    /// Stage 0: the patch embedding, onto the positions. The last: the merger. Between them, the blocks.
    fn encode(t: *const Tower, cmds: *metal.Commands, stage: usize, w: Work) !void {
        if (stage == 0) return t.linear(cmds, "v.", "patch_embd", w.h, w.x, .bias_add, false, 4);
        if (stage > t.blocks) {
            // Four patches' rows in a line are one row of four times the width.
            try t.norm(cmds, "v.", "post_ln", w);
            try t.linear(cmds, "", "mm.0", w.h, w.hidden, .gelu_erf, true, 1);
            return t.linear(cmds, "", "mm.2", w.hidden, w.x, .bias, false, 1);
        }
        var name: [16]u8 = undefined;
        const block = try std.fmt.bufPrint(&name, "v.blk.{d}.", .{stage - 1});
        const head = [_]kernels.Macro{ .{ .name = "HEADS", .value = @intCast(t.heads) }, .{ .name = "HD", .value = @intCast(t.dim / t.heads) } };
        try t.norm(cmds, block, "ln1", w);
        try t.linear(cmds, block, "attn_qkv", w.h, w.hidden, .bias, true, 4);
        cmds.setPipeline(try t.ker.get("vis_rope", &head));
        cmds.setBuffer(w.hidden, 0, 0);
        cmds.setBuffer(w.heads, 0, 1);
        cmds.setBytes(std.mem.asBytes(&w.grid), 2);
        cmds.dispatch(.{ (3 * t.dim / 2 + 63) / 64, w.grid.rows, 1 }, .{ 64, 1, 1 });
        cmds.setPipeline(try t.ker.get("vis_attn", &(head ++ [_]kernels.Macro{ .{ .name = "TM", .value = attn_rows }, .{ .name = "TN", .value = attn_keys }, .{ .name = "SGS", .value = attn_simdgroups } })));
        cmds.setBuffer(w.heads, 0, 0);
        cmds.setBuffer(w.h, 0, 1);
        cmds.setBytes(std.mem.asBytes(&w.grid), 2);
        cmds.dispatch(.{ t.heads, (w.grid.rows + attn_rows - 1) / attn_rows, 1 }, .{ 32 * attn_simdgroups, 1, 1 });
        try t.linear(cmds, block, "attn_out", w.h, w.x, .bias_add, false, 4);
        try t.norm(cmds, block, "ln2", w);
        try t.linear(cmds, block, "ffn_up", w.h, w.hidden, .gelu, true, 4);
        try t.linear(cmds, block, "ffn_down", w.hidden, w.x, .bias_add, false, 4);
    }

    fn weight(t: *const Tower, block: []const u8, leaf: []const u8) !Weight {
        var buf: [48]u8 = undefined;
        return t.weights.get(try std.fmt.bufPrint(&buf, "{s}{s}.weight", .{ block, leaf })) orelse error.MissingTensor;
    }

    /// The 1-D tensor `block``leaf` at buffer `index`.
    fn param(t: *const Tower, cmds: *metal.Commands, block: []const u8, leaf: []const u8, index: usize) !void {
        var buf: [48]u8 = undefined;
        cmds.setBuffer(t.params, t.param_at.get(try std.fmt.bufPrint(&buf, "{s}{s}", .{ block, leaf })) orelse return error.MissingTensor, index);
    }

    /// out = act(in w^T + b) for the linear `block``leaf`, `per` rows a token (kernels/gemm.metal).
    fn linear(t: *const Tower, cmds: *metal.Commands, block: []const u8, comptime leaf: []const u8, in: Buf, out: Buf, act: kernels.Act, half_out: bool, per: usize) !void {
        const w = try t.weight(block, leaf);
        if (metal.is_cuda) if (w.source) |source| {
            // The stream orders each upload after the previous weight's last use.
            if (t.pinned != null) {
                try t.dev.upload(w.buf, source);
            } else {
                // The CPU must also wait before reusing the fallback staging area.
                try cmds.wait();
                @memcpy(w.buf.bytes()[0..source.len], source);
                try t.dev.upload(w.buf, w.buf.bytes()[0..source.len]);
            }
            if (w.convert) |conv| {
                cmds.setPipeline(conv.pipeline);
                cmds.setBuffer(w.buf, 0, 0);
                cmds.setBuffer(w.buf, 0, 1);
                cmds.dispatch(conv.groups, conv.group);
            }
        };
        var l = try t.ker.gemm(w.k, w.n, act, 1, 0, half_out, per);
        l.groups[1] = (t.ctl.as(model.Ctl)[0].n * per + kernels.GEMM_ROWS - 1) / kernels.GEMM_ROWS;
        cmds.setPipeline(l.pipeline);
        cmds.setBuffer(in, 0, 0);
        cmds.setBuffer(w.buf, w.off, 1);
        cmds.setBuffer(out, 0, 2);
        try t.param(cmds, block, leaf ++ ".bias", 3);
        cmds.setBuffer(t.ctl, 0, 4);
        cmds.dispatch(l.groups, l.group);
    }

    /// h = the layer norm `block``leaf` of the streams, as halfs (kernels/vis_norm.metal).
    fn norm(t: *const Tower, cmds: *metal.Commands, block: []const u8, comptime leaf: []const u8, w: Work) !void {
        cmds.setPipeline(try t.ker.get("vis_norm", &.{.{ .name = "DIM", .value = @intCast(t.dim) }}));
        cmds.setBuffer(w.x, 0, 0);
        try t.param(cmds, block, leaf ++ ".weight", 1);
        try t.param(cmds, block, leaf ++ ".bias", 2);
        cmds.setBuffer(w.h, 0, 3);
        cmds.dispatch(.{ w.grid.rows, 1, 1 }, .{ t.dim / 4, 1, 1 });
    }
};

/// Where cell `i` of `n` falls in a table `side` long whose ends meet the cells' ends: the table cell before it, and
/// how far it is on the way to the next.
fn along(i: usize, n: usize, side: usize) struct { usize, f32 } {
    if (n == 1) return .{ 0, 0 };
    const at = @as(f32, @floatFromInt(i * (side - 1))) / @as(f32, @floatFromInt(n - 1));
    return .{ @intFromFloat(at), at - @floor(at) };
}

/// The image over white, as wide and tall as its file has it.
fn decode(bytes: []const u8) error{ UnreadableImage, NoImageDecoder, OutOfMemory }!Pixels {
    if (metal.is_cuda) return @import("image_linux.zig").decode(bytes);
    const data = CFDataCreate(null, bytes.ptr, @intCast(bytes.len)) orelse return error.UnreadableImage;
    defer CFRelease(data);
    const source = CGImageSourceCreateWithData(data, null) orelse return error.UnreadableImage;
    defer CFRelease(source);
    const image = CGImageSourceCreateImageAtIndex(source, 0, null) orelse return error.UnreadableImage;
    defer CFRelease(image);
    const w = CGImageGetWidth(image);
    const h = CGImageGetHeight(image);
    if (w == 0 or h == 0) return error.UnreadableImage;
    const px = try scratch.alloc(u8, w * h * 4);
    errdefer scratch.free(px);
    const space = CGColorSpaceCreateDeviceRGB();
    defer CFRelease(space);
    // kCGImageAlphaNoneSkipLast: red, green, blue, and a byte nothing reads.
    const ctx = CGBitmapContextCreate(px.ptr, w, h, 8, w * 4, space, 5) orelse return error.UnreadableImage;
    defer CFRelease(ctx);
    const all = Rect{ .w = @floatFromInt(w), .h = @floatFromInt(h) };
    CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
    CGContextFillRect(ctx, all);
    CGContextDrawImage(ctx, all, image);
    return .{ .px = px, .w = w, .h = h };
}

/// The height and width an `h` x `w` image is resized to: multiples of `unit` near its own, scaled together to
/// within the pixel bounds (the processor's `smart_resize`).
fn fit(h: usize, w: usize, unit: usize) ![2]usize {
    if (@max(h, w) > 200 * @min(h, w)) return error.UnreadableImage;
    const u: f64 = @floatFromInt(unit);
    const fh: f64 = @floatFromInt(h);
    const fw: f64 = @floatFromInt(w);
    var th = @max(u, nearest(fh / u) * u);
    var tw = @max(u, nearest(fw / u) * u);
    if (th * tw > max_pixels) {
        const beta = @sqrt(fh * fw / max_pixels);
        th = @max(u, @floor(fh / beta / u) * u);
        tw = @max(u, @floor(fw / beta / u) * u);
    } else if (th * tw < min_pixels) {
        const beta = @sqrt(min_pixels / (fh * fw));
        th = @ceil(fh * beta / u) * u;
        tw = @ceil(fw * beta / u) * u;
    }
    return .{ @intFromFloat(th), @intFromFloat(tw) };
}

/// Python's `round`: a half goes to the even neighbour.
fn nearest(x: f64) f64 {
    const down = @floor(x);
    return if (x - down == 0.5) down + @mod(down, 2) else @round(x);
}

/// One axis of Pillow's resize: each output pixel's first input pixel and its taps' weights in 22-bit fixed point,
/// `per` to a pixel (those past the input's end are 0). Shrinking, the bicubic kernel widens with the scale.
const Taps = struct {
    first: []usize,
    weights: []i32,
    per: usize,

    fn init(in: usize, out: usize) !Taps {
        const scale = @as(f64, @floatFromInt(in)) / @as(f64, @floatFromInt(out));
        const wide = @max(scale, 1);
        const reach = 2 * wide;
        const per: usize = @intFromFloat(@ceil(reach) * 2 + 1);
        const first = try scratch.alloc(usize, out);
        errdefer scratch.free(first);
        const weights = try scratch.alloc(i32, out * per);
        errdefer scratch.free(weights);
        const taps = try scratch.alloc(f64, per);
        defer scratch.free(taps);
        @memset(weights, 0);
        for (first, 0..) |*f, o| {
            const center = (@as(f64, @floatFromInt(o)) + 0.5) * scale;
            const lo: usize = @intFromFloat(@max(0, center - reach + 0.5));
            const hi = @min(in, @as(usize, @intFromFloat(center + reach + 0.5)));
            var total: f64 = 0;
            for (taps[0 .. hi - lo], lo..) |*tap, i| {
                const d = @abs((@as(f64, @floatFromInt(i)) + 0.5 - center) / wide);
                tap.* = if (d < 1) (1.5 * d - 2.5) * d * d + 1 else if (d < 2) ((-0.5 * d + 2.5) * d - 4) * d + 2 else 0;
                total += tap.*;
            }
            for (weights[o * per ..][0 .. hi - lo], taps[0 .. hi - lo]) |*w, tap| w.* = @intFromFloat(@round(tap / total * (1 << 22)));
            f.* = lo;
        }
        return .{ .first = first, .weights = weights, .per = per };
    }

    fn deinit(t: Taps) void {
        scratch.free(t.first);
        scratch.free(t.weights);
    }

    /// Output pixel `o`'s channel: the taps' sum over the bytes `step` apart from `from`, which is input pixel 0's.
    fn at(t: Taps, o: usize, from: [*]const u8, step: usize, in: usize) u8 {
        var sum: i64 = 1 << 21;
        const first = t.first[o];
        for (t.weights[o * t.per ..][0..@min(t.per, in - first)], 0..) |w, j| sum += @as(i64, from[(first + j) * step]) * w;
        return @intCast(std.math.clamp(sum >> 22, 0, 255));
    }
};

/// Pillow rounds to bytes between passes. Use the smaller intermediate image,
/// starting with width on a tie. Reversing the passes changes the pixels.
fn resize(image: Pixels, w: usize, h: usize) ![]u8 {
    if (image.w == w) return (try pass(image, false, h)).px;
    if (image.h == h) return (try pass(image, true, w)).px;
    const across = image.h * w <= image.w * h;
    const mid = if (across) try pass(image, true, w) else try pass(image, false, h);
    defer scratch.free(mid.px);
    return if (across) (try pass(mid, false, h)).px else (try pass(mid, true, w)).px;
}

fn pass(image: Pixels, comptime across: bool, count: usize) !Pixels {
    const in = if (across) image.w else image.h;
    const taps = try Taps.init(in, count);
    defer taps.deinit();
    const step = if (across) 4 else image.w * 4;
    const w = if (across) count else image.w;
    const h = if (across) image.h else count;
    const out = try scratch.alloc(u8, h * w * 4);
    for (0..h) |y| for (0..w) |x| {
        const start = if (across) y * image.w else x;
        for (0..3) |c| out[(y * w + x) * 4 + c] = taps.at(if (across) x else y, image.px.ptr + start * 4 + c, step, in);
    };
    return .{ .px = out, .w = w, .h = h };
}
