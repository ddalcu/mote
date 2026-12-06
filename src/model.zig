//! The Qwen4 trunk. Weights stay where the GGUF has them (the mapped shards wrapped as Metal buffers, tensors bound
//! by offset, blocks decoded inside the kernels) and in llama.cpp's layout: fused projections, tiled GatedDeltaNet
//! value heads, folded norms. A forward is data: per row count, a flat list of dispatches built once, encoded into
//! one command buffer per step. Math: transformers' modeling_qwen4_exp.py; tests/ref.py is the same in numpy.
const std = @import("std");
const gguf = @import("gguf.zig");
const quants = @import("quants.zig");
const metal = @import("metal.zig");
const kernels = @import("kernels.zig");
const os = @import("os.zig");

const Buf = metal.Buffer;
const Macro = kernels.Macro;

/// Tokens one forward takes: of the row family (a matvec's rows), and of the chunk family.
pub const max_rows = kernels.MATVEC_MAX_ROWS;
/// Tokens the chunk family's GatedDeltaNet recurrence takes at a time (kernels/gdn_scan.metal): where it can leave
/// its state.
pub const gdn_block = 64;
/// Threads of a kernels/gdn_scan.metal threadgroup, a value head: 32 simdgroups, each with its tiles.
const gdn_scan_threads = 1024;
/// Most rows a chunk forward can take: kernels/model.h's MAX_ROWS, which sizes `Ctl`. A Mac with little memory runs
/// shorter chunks (`Model.chunk_rows`).
pub const max_chunk_rows = 8192;
/// Shortest chunk worth running, and the step the length is rounded down by.
const min_chunk_rows = 512;
const chunk_step = 256;
/// Bytes of scratch a chunk row takes, measured (538 KB), and the share of the GPU's working set the load aims to
/// stay under: past it the machine swaps.
const scratch_row_bytes = 560 << 10;
const working_set_share = 0.8;
/// Copies of the recurrent state a conversation holds (kernels/model.h `cur`): a forward of up to this many rows
/// can be cut back to any of them, which is how drafted tokens are checked.
pub const slots = 4;
const rope_pairs = 32;
/// Logits per `logit_stats` chunk.
const chunk = 512;
/// The most n-gram hash heads a model may have.
const max_heads = 64;
/// libdispatch's parallel for (queue null: the default pool).
extern "c" fn dispatch_apply_f(iterations: usize, queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque, usize) callconv(.c) void) void;
/// Threads of the kernels that reduce a whole vector in one threadgroup.
const wide = 1024;

/// Where a token is for rope, on the three axes its frequencies take by turns: time, height, width. A text token is
/// at one place on all three, one past everything before it; an image's tokens share a time and spread over the
/// image's grid from there.
pub const Pos = [3]u32;

/// An image as a prompt holds it: `gh * gw` tokens of id `id`, row by row of its grid, each embedded as its row
/// of `rows` (src/vision.zig makes them).
pub const Image = struct {
    /// The high bit, which no token has, then a hash of the image's bytes: a prompt with another image in the
    /// same place is another prompt to the prefix cache.
    id: u32,
    gh: u32,
    gw: u32,
    rows: []const f32,
    /// The request that last held it.
    used: u64,
};

pub fn isImage(id: u32) bool {
    return id >> 31 != 0;
}

/// A forward's inputs, as kernels/model.h declares them.
pub const Ctl = extern struct {
    pos: u32,
    n: u32,
    keep: u32,
    cur: u32,
    ids: [max_chunk_rows]u32,
    cos: [max_chunk_rows][rope_pairs]f32,
    sin: [max_chunk_rows][rope_pairs]f32,
    block_cos: [max_chunk_rows][rope_pairs]f32,
    block_sin: [max_chunk_rows][rope_pairs]f32,
};

pub const Hparams = struct {
    layers: usize,
    dim: usize,
    vocab: usize,
    /// Hyper-connection streams and the rank of their mixing projections.
    hc: usize,
    low: usize,
    /// GatedDeltaNet: key heads, value heads, head dim, conv taps.
    nk: usize,
    nv: usize,
    dk: usize,
    taps: usize,
    /// Attention, on every `interval`-th layer.
    interval: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    rope: usize,
    theta: f64,
    /// QSA: the indexer's heads and dim, tokens it keeps, tokens per block.
    idx_heads: usize,
    idx_dim: usize,
    budget: usize,
    compress: usize,
    experts: usize,
    picks: usize,
    ffn: usize,
    shared_ffn: usize,
    /// The n-gram embedding: its layer, n, hash heads per order, a head's row width, conv taps, and the hash.
    ple_layer: usize,
    ngram: usize,
    ple_heads: usize,
    ple_row: usize,
    ple_taps: usize,
    eos: u32,
    /// The MTP head is in use: one more block (blk.<layers>, an attention's, with a history of its own), which
    /// guesses the token after the next from the trunk's streams.
    mtp: bool,
    sizes: gguf.Array,
    offsets: gguf.Array,
    mults: gguf.Array,

    fn read(f: *const gguf.File) !Hparams {
        const p = "qwen4exp.";
        const hp = Hparams{
            .layers = try int(f, p ++ "block_count") - (int(f, p ++ "nextn_predict_layers") catch 0),
            .dim = try int(f, p ++ "embedding_length"),
            .vocab = (f.getArray("tokenizer.ggml.tokens") orelse return error.MissingMetadata).len,
            .hc = try int(f, p ++ "hyper_connection.count"),
            .low = try int(f, p ++ "hyper_connection.low_rank"),
            .nk = try int(f, p ++ "ssm.group_count"),
            .nv = try int(f, p ++ "ssm.time_step_rank"),
            .dk = try int(f, p ++ "ssm.state_size"),
            .taps = try int(f, p ++ "ssm.conv_kernel"),
            .interval = try int(f, p ++ "full_attention_interval"),
            .heads = try int(f, p ++ "attention.head_count"),
            .kv = try int(f, p ++ "attention.head_count_kv"),
            .hd = try int(f, p ++ "attention.key_length"),
            .rope = try int(f, p ++ "rope.dimension_count"),
            .theta = f.getFloat(p ++ "rope.freq_base") orelse return error.MissingMetadata,
            .idx_heads = try int(f, p ++ "attention.indexer.head_count"),
            .idx_dim = try int(f, p ++ "attention.indexer.key_length"),
            .budget = try int(f, p ++ "attention.indexer.top_k"),
            .compress = try compressRatio(f.getArray(p ++ "attention.compress_ratios") orelse return error.MissingMetadata),
            .experts = try int(f, p ++ "expert_count"),
            .picks = try int(f, p ++ "expert_used_count"),
            .ffn = try int(f, p ++ "expert_feed_forward_length"),
            .shared_ffn = try int(f, p ++ "expert_shared_feed_forward_length"),
            .ple_layer = @intCast((f.getArray(p ++ "ple.layers") orelse return error.MissingMetadata).int(0)),
            .ngram = try int(f, p ++ "ple.ngram_size"),
            .ple_heads = (try int(f, p ++ "ple.ngram_size") - 1) * try int(f, p ++ "ple.heads_per_ngram"),
            .ple_row = try int(f, p ++ "embedding_length_per_layer_input"),
            .ple_taps = try int(f, p ++ "ple.conv_kernel"),
            .eos = @intCast(try int(f, p ++ "ple.eos_token_id")),
            .mtp = (int(f, p ++ "nextn_predict_layers") catch 0) == 1,
            .sizes = f.getArray(p ++ "ple.head_vocab_sizes") orelse return error.MissingMetadata,
            .offsets = f.getArray(p ++ "ple.head_offsets") orelse return error.MissingMetadata,
            .mults = f.getArray(p ++ "ple.layer_multipliers") orelse return error.MissingMetadata,
        };
        // What the kernels assume beyond their macros.
        if (hp.heads % hp.kv != 0 or hp.heads / hp.kv > 32 or hp.hd % 8 != 0 or hp.rope != 2 * rope_pairs or hp.rope > hp.idx_dim or hp.idx_dim % 32 != 0 or hp.budget % hp.compress != 0 or hp.nv % hp.nk != 0 or hp.ngram < 2 or hp.ngram > 8 or !std.math.isPowerOfTwo(hp.dk) or hp.dk < 32 or hp.dk > 512 or
            hp.ple_heads > max_heads or hp.sizes.len != hp.ple_heads or hp.offsets.len != hp.ple_heads or hp.mults.len != hp.ngram) return error.UnsupportedModel;
        return hp;
    }

    /// Tokens per QSA block: the one non-zero ratio the attention layers carry.
    fn compressRatio(ratios: gguf.Array) !usize {
        var ratio: i64 = 0;
        for (0..ratios.len) |i| {
            const r = ratios.int(i);
            if (r != 0 and ratio != 0 and r != ratio) return error.UnsupportedModel;
            if (r != 0) ratio = r;
        }
        return if (ratio > 0) @intCast(ratio) else error.UnsupportedModel;
    }

    fn int(f: *const gguf.File, key: []const u8) !usize {
        return std.math.cast(usize, f.getInt(key) orelse return error.MissingMetadata) orelse error.BadMetadata;
    }

    fn isAttention(self: Hparams, layer: usize) bool {
        return (layer + 1) % self.interval == 0;
    }

    /// Bytes of one GatedDeltaNet layer's state: the recurrent matrices, then the conv's last inputs.
    fn gdnBytes(self: Hparams) usize {
        return 4 * (self.nv * self.dk * self.dk + (2 * self.nk + self.nv) * self.dk * (self.taps - 1));
    }

    /// Bytes of every GatedDeltaNet layer's state.
    pub fn gdnState(self: Hparams) usize {
        return (self.layers - self.layers / self.interval) * self.gdnBytes();
    }

    /// Bytes of the n-gram conv's window, a token's streams after it (`State.hist`).
    pub fn histBytes(self: Hparams) usize {
        return (self.reach() + 1) * self.hc * self.dim * 4;
    }

    /// Attention layers: the trunk's, then the MTP head's.
    fn attentions(self: Hparams) usize {
        return self.layers / self.interval + @intFromBool(self.mtp);
    }

    /// Halfs of one token's keys (or values) over every attention layer.
    fn kvStride(self: Hparams) usize {
        return self.attentions() * self.kv * self.hd;
    }

    /// Halfs of one token's (or block's) indexer key over every attention layer.
    fn idxStride(self: Hparams) usize {
        return self.attentions() * self.idx_dim;
    }

    /// Tokens back the n-gram conv reads.
    fn reach(self: Hparams) usize {
        return (self.ple_taps - 1) * self.ngram;
    }

    /// Keys one query can attend: the indexer's budget plus an unfinished block.
    fn attendMax(self: Hparams) usize {
        return self.budget + self.compress;
    }
};

/// A conversation's state: everything a forward appends to or advances. The per-token histories are token-major,
/// a row holding every attention layer's part, so a layer binds at a fixed offset whatever the length.
pub const State = struct {
    ids: std.ArrayList(u32) = .empty,
    /// Where each token is. It may run past `ids`: the places of drafts a forward ran, theirs once they come.
    where: std.ArrayList(Pos) = .empty,
    /// The recurrent state, `slots` copies of each buffer, `cur` the one that stands. GatedDeltaNet's recurrent
    /// and conv state, a layer after another.
    gdn: Buf,
    /// The n-gram conv's inputs of the last `reach` tokens, then the last token's streams as the trunk left them.
    hist: Buf,
    cur: u32 = 0,
    /// Attention keys (normed, rope applied) and values.
    kv_k: Buf,
    kv_v: Buf,
    /// QSA: every token's raw indexer key, and every whole block's pooled key.
    idx_k: Buf,
    idx_b: Buf,

    /// What `init` allocates.
    pub fn bytes(md: *const Model) usize {
        const hp = md.hp;
        return slots * (hp.gdnState() + hp.histBytes()) + md.ctx * (2 * hp.kvStride() + hp.idxStride()) * 2 + md.ctx / hp.compress * hp.idxStride() * 2;
    }

    pub fn init(md: *const Model) !State {
        const hp = md.hp;
        return .{
            .gdn = try md.dev.buffer(slots * hp.gdnState()),
            .hist = try md.dev.buffer(slots * hp.histBytes()),
            .kv_k = try md.dev.buffer(md.ctx * hp.kvStride() * 2),
            .kv_v = try md.dev.buffer(md.ctx * hp.kvStride() * 2),
            .idx_k = try md.dev.buffer(md.ctx * hp.idxStride() * 2),
            .idx_b = try md.dev.buffer(md.ctx / hp.compress * hp.idxStride() * 2),
        };
    }

    /// The recurrent state in `slot`.
    pub fn recurrent(self: *const State, md: *const Model, slot: usize) Recurrent {
        return .{ .gdn = self.gdn, .hist = self.hist, .gdn_at = slot * md.hp.gdnState(), .hist_at = slot * md.hp.histBytes() };
    }

    /// Back to `pos` tokens, where the recurrent state was `from` (null: none, no tokens).
    pub fn restore(self: *State, md: *const Model, from: ?Recurrent, pos: usize) void {
        // The n-gram window needs no clearing: the conv never reads before the first token.
        if (from) |r| md.copyRecurrent(self.recurrent(md, 0), r) else md.dev.zero(self.gdn, md.hp.gdnState());
        self.cur = 0;
        self.ids.shrinkRetainingCapacity(pos);
    }

    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        self.ids.deinit(gpa);
        self.where.deinit(gpa);
        inline for (@typeInfo(Slot).@"enum".fields) |f| @field(self, f.name).deinit();
    }

    fn buf(self: *const State, which: Slot) Buf {
        return switch (which) {
            inline else => |w| @field(self, @tagName(w)),
        };
    }
};

/// The state's buffers, by field name.
const Slot = enum { gdn, kv_k, kv_v, idx_k, idx_b, hist };

/// One copy of the recurrent state: `Hparams.gdnState` and `histBytes` bytes from the offsets.
pub const Recurrent = struct {
    gdn: Buf,
    hist: Buf,
    gdn_at: usize = 0,
    hist_at: usize = 0,
};

/// A dispatch's buffer at an argument index: a fixed one, or the running conversation's.
const Bind = struct {
    index: u8,
    src: union(enum) { fixed: Buf, slot: Slot },
    off: usize = 0,
};

const Step = struct {
    name: []const u8,
    launch: kernels.Launch,
    binds: []const Bind,
    /// `sparse`: only once the context outgrows QSA's budget. `per_block`: so, and over the whole blocks so far
    /// rather than `launch.groups[0]`. `per_key`: over the keys a row can attend so far, a simdgroup each.
    when: enum { always, sparse, per_block, per_key } = .always,
    /// The grid axis that counts the forward's rows, `per` of them a threadgroup: fewer rows dispatch fewer groups.
    /// `mul` grid rows a row (an MoE's pairs), and `plus` groups beyond those.
    rows: ?struct { axis: u8, per: usize, mul: usize = 1, plus: usize = 0 } = null,
};

/// Bytes [start, end) of a shard, and where they are held.
const Window = struct { shard: u32, start: usize, end: usize, buf: Buf };
const Span = struct {
    start: usize,
    end: usize,
    fn before(_: void, a: Span, b: Span) bool {
        return a.start < b.start;
    }
};

/// A weight as the kernels bind it.
const Weight = struct {
    /// The tensor's name past its block: what a profile lists its matvec as.
    leaf: []const u8,
    buf: Buf,
    off: usize,
    ty: quants.GgmlType,
    /// Weights per row, and rows over every further dim.
    k: usize,
    rows: usize,
};

pub const Cand = struct { id: u32, logit: f32 };

const Timing = struct { seconds: f64 = 0, calls: usize = 0 };

/// A list of dispatches. The trunk's forwards by their rows: up to `slots` (a token and its drafts) each on a
/// program of just that many, up to `max_rows` on the row family's matvecs, or a chunk of a prompt on the
/// matrix-multiply kernels, which leaves no logits. Then the MTP head's over one token: the first of a run of
/// drafts, which reads the trunk's streams, and the ones after it, which read the head's own.
const Program = enum(usize) {
    few = slots,
    chunk,
    draft,
    chain,
    /// Below `slots`: the trunk's forward of one row more than that.
    _,

    const count = slots + 4;

    fn of(n: usize) Program {
        return if (n <= slots) @enumFromInt(n - 1) else if (n <= max_rows) .few else .chunk;
    }

    fn rows(p: Program, chunk_rows: usize) usize {
        return switch (p) {
            .draft, .chain => 1,
            .few => max_rows,
            .chunk => chunk_rows,
            _ => @intFromEnum(p) + 1,
        };
    }

    /// Slots of the recurrent state its kernels leave: the chunk family knows the first only.
    fn states(p: Program) usize {
        return if (p == .chunk) 1 else slots;
    }
};

/// Activations of one forward, `Model.chunk_rows` rows each (the logits: `max_rows`).
const Scratch = struct {
    h: Buf,
    hn: Buf,
    x: Buf,
    y: Buf,
    low: Buf,
    qkvz: Buf,
    ba: Buf,
    gdn_out: Buf,
    qg: Buf,
    k_raw: Buf,
    v_raw: Buf,
    q: Buf,
    p: Buf,
    attn_out: Buf,
    iq: Buf,
    ik: Buf,
    idx_q: Buf,
    scores: Buf,
    sel: Buf,
    route: Buf,
    pick: Buf,
    shared_gate: Buf,
    sh_gate: Buf,
    sh_hidden: Buf,
    sh_out: Buf,
    ex_gate: Buf,
    ex_hidden: Buf,
    ex_out: Buf,
    ngrams: Buf,
    emb: Buf,
    ple_key: Buf,
    ple_value: Buf,
    gv: Buf,
    gn: Buf,
    logits: Buf,
    stats: Buf,
    /// The MTP head's input rows (kernels/mtp_in.metal): floats in the row family, halfs in a chunk.
    eh: Buf,
    /// The chunk family's: x and one other input as halfs, the weight being multiplied as halfs, and a
    /// hyper-connection's weighted streams.
    xh: Buf,
    ah: Buf,
    wh: Buf,
    /// An MoE's (token, expert) pairs sorted by expert, where each expert's run starts, and the pairs' rows of x.
    order: Buf,
    runs: Buf,
    xg: Buf,
    /// What GatedDeltaNet's recurrence reads: q, k and v after the conv as halfs, and each value head's log decay
    /// and strength. `gdn_work` is what it works in.
    gin: Buf,
    gb: Buf,
    gdn_work: Buf,
    /// A state's `gdn` and `hist` as a chunk forward passed them at its `keep` row.
    kept_gdn: Buf,
    kept_hist: Buf,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    file: gguf.File,
    hp: Hparams,
    /// Tokens a conversation may hold.
    ctx: usize,
    /// Tokens a chunk forward takes: as many as the memory leaves room for, at most `max_chunk_rows`.
    chunk_rows: usize = max_chunk_rows,
    dev: metal.Device,
    ker: kernels.Kernels,
    /// The mapped shards as buffers, in windows: Metal caps a buffer's length, and a shard may be longer.
    windows: []Window,
    /// Every 1-D tensor and conv kernel as f32, and where each starts.
    params: Buf,
    param_at: std.StringHashMapUnmanaged(usize) = .empty,
    /// The n-gram table, read a row at a time.
    table: gguf.Tensor,
    scratch: Scratch,
    /// The control blocks: a forward's, and the MTP head's, whose rows sit a token back in its history.
    ctl: Buf,
    head_ctl: Buf,
    inv_freq: [rope_pairs]f32,
    /// The images prompts may hold, and `<|image_pad|>`: what each of their tokens is to the n-gram hash and to
    /// the MTP head.
    images: std.ArrayList(Image) = .empty,
    image_pad: u32 = 0,
    programs: [Program.count]?[]const Step = @splat(null),
    /// The GPU has matrix units (an M5 or later): the chunk family's attention is the kernel that feeds them.
    nax: bool,
    /// Where `stageNgrams` keeps the table rows it reads.
    ngram_rows: []u64,
    /// MOTE_PROFILE: GPU time by kernel for each program, from running every dispatch as a command
    /// buffer of its own, and the forwards counted.
    profile: ?[Program.count]std.StringArrayHashMapUnmanaged(Timing) = null,
    forwards: [Program.count]usize = @splat(0),

    /// `ctx`: the longest conversation to make room for, in tokens. `mtp`: use the MTP head if the pack has one.
    pub fn load(gpa: std.mem.Allocator, path: []const u8, ctx: usize, mtp: bool) !*Model {
        const md = try gpa.create(Model);
        var file = try gguf.File.open(gpa, path);
        const arch = file.getString("general.architecture") orelse "";
        if (!std.mem.eql(u8, arch, "qwen4exp")) return error.UnsupportedModel;
        if (file.firstUnsupportedTensor()) |name| {
            std.debug.print("unsupported tensor type: {s}\n", .{name});
            return error.UnsupportedModel;
        }
        var hp = try Hparams.read(&file);
        hp.mtp = hp.mtp and mtp;
        const dev = try metal.Device.init();
        const table = file.tensors.get("per_layer_token_embd.weight") orelse return error.MissingTensor;
        if (table.dims[0] != hp.ple_row or table.ty.blockElems() > hp.ple_row) return error.UnsupportedModel;

        md.* = .{
            .gpa = gpa,
            .file = file,
            .hp = hp,
            .ctx = (ctx + hp.compress - 1) / hp.compress * hp.compress,
            .dev = dev,
            .ker = try kernels.Kernels.init(gpa, dev),
            .windows = &.{},
            .params = undefined,
            .table = table,
            .scratch = undefined,
            .ctl = try dev.buffer(@sizeOf(Ctl)),
            .head_ctl = try dev.buffer(@sizeOf(Ctl)),
            .inv_freq = undefined,
            .nax = dev.matrixUnits(),
            .ngram_rows = try gpa.alloc(u64, max_chunk_rows * hp.ple_heads),
            .profile = if (std.c.getenv("MOTE_PROFILE") != null) @splat(.empty) else null,
        };
        for (&md.inv_freq, 0..) |*f, i| {
            f.* = 1.0 / std.math.pow(f32, @floatCast(hp.theta), @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(hp.rope)));
        }
        try md.wrapShards();
        try md.loadParams();
        md.fitChunkRows();
        try md.allocScratch();
        (try std.Thread.spawn(.{}, warmTable, .{md})).detach();
        return md;
    }

    /// Every shard a kernel reads from as no-copy buffers over its mapping, its pages touched once here so the
    /// first forward does not pay for them (PLAN.md, stage 0). A window ends between two tensors, so none is split.
    /// The n-gram table's rows are copied from its mapping.
    fn wrapShards(md: *Model) !void {
        const page = std.heap.pageSize();
        const cap = md.dev.maxBufferLength() / page * page;
        var spans: std.ArrayList(Span) = .empty;
        defer spans.deinit(md.gpa);
        var windows: std.ArrayList(Window) = .empty;
        var touched: u64 = 0;
        for (md.file.maps, 0..) |map, shard| {
            spans.clearRetainingCapacity();
            for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
                if (t.shard == shard and !std.mem.eql(u8, name, "per_layer_token_embd.weight")) try spans.append(md.gpa, .{ .start = @intCast(t.offset), .end = @intCast(t.offset + t.data.len) });
            }
            std.mem.sort(Span, spans.items, {}, Span.before);
            var i: usize = 0;
            while (i < spans.items.len) {
                // The mapping covers whole pages: its last one reads as zeros past the file's end.
                const start = spans.items[i].start / page * page;
                var end = (spans.items[i].end + page - 1) / page * page;
                i += 1;
                while (i < spans.items.len and (spans.items[i].end + page - 1) / page * page - start <= cap) : (i += 1) end = @max(end, (spans.items[i].end + page - 1) / page * page);
                try windows.append(md.gpa, .{ .shard = @intCast(shard), .start = start, .end = end, .buf = try md.dev.bufferNoCopy(@alignCast(map.ptr[start..end])) });
                var at = start;
                while (at < map.len and at < end) : (at += page) touched += map[at];
            }
        }
        md.windows = try windows.toOwnedSlice(md.gpa);
        std.mem.doNotOptimizeAway(touched);
    }

    fn loadParams(md: *Model) !void {
        var total: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (isParam(name, t)) total += @intCast(t.elems());
        }
        md.params = try md.dev.buffer(total * 4);
        const dst = md.params.as(f32);
        var at: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (!isParam(name, t)) continue;
            const n: usize = @intCast(t.elems());
            try quants.dequantize(t.ty, t.data, dst[at..][0..n]);
            try md.param_at.put(md.gpa, name, at * 4);
            at += n;
        }
    }

    /// The tensors kernels read as plain floats: norms, biases, per-head vectors and the conv kernels.
    fn isParam(name: []const u8, t: gguf.Tensor) bool {
        return t.n_dims == 1 or std.mem.endsWith(u8, name, "conv1d.weight");
    }

    /// Sets `chunk_rows` to what is left of the working set after what is allocated and one conversation's state.
    fn fitChunkRows(md: *Model) void {
        const budget: usize = @intFromFloat(@as(f64, @floatFromInt(md.dev.recommendedMaxWorkingSetSize())) * working_set_share);
        const taken = md.dev.currentAllocatedSize() + State.bytes(md);
        const rows = (budget -| taken) / scratch_row_bytes;
        md.chunk_rows = std.math.clamp(rows / chunk_step * chunk_step, min_chunk_rows, max_chunk_rows);
    }

    fn allocScratch(md: *Model) !void {
        const hp = md.hp;
        const r = md.chunk_rows;
        const streams = hp.hc * hp.dim;
        // The largest weight a chunk forward multiplies whole: the token embedding and the output head stay out.
        var widest: usize = 0;
        for (md.file.tensors.keys(), md.file.tensors.values()) |name, t| {
            if (t.n_dims == 2 and std.mem.startsWith(u8, name, "blk.")) widest = @max(widest, @as(usize, @intCast(t.elems())));
        }
        const f = struct {
            fn f(d: metal.Device, floats: usize) !Buf {
                return d.buffer(floats * 4);
            }
        }.f;
        const d = md.dev;
        md.scratch = .{
            .h = try f(d, r * streams),
            .hn = try f(d, r * streams),
            .x = try f(d, r * hp.dim),
            .y = try f(d, r * hp.dim),
            .low = try f(d, r * (hp.low + hp.hc)),
            .qkvz = try f(d, r * 2 * (hp.nk + hp.nv) * hp.dk),
            .ba = try f(d, r * 2 * hp.nv),
            .gdn_out = try f(d, r * hp.nv * hp.dk),
            .qg = try f(d, r * hp.heads * 2 * hp.hd),
            .k_raw = try f(d, r * hp.kv * hp.hd),
            .v_raw = try f(d, r * hp.kv * hp.hd),
            .q = try f(d, r * hp.heads * hp.hd),
            .p = try f(d, max_rows * hp.heads * hp.attendMax()),
            .attn_out = try f(d, r * hp.heads * hp.hd),
            .iq = try f(d, r * hp.idx_heads * hp.idx_dim),
            .ik = try f(d, r * hp.idx_dim),
            .idx_q = try f(d, r * hp.idx_heads * hp.idx_dim),
            .scores = try f(d, r * (md.ctx / hp.compress)),
            .sel = try f(d, r * (hp.budget / hp.compress)),
            .route = try f(d, r * hp.experts),
            .pick = try f(d, r * hp.picks * 2),
            .shared_gate = try f(d, r),
            .sh_gate = try f(d, r * hp.shared_ffn),
            .sh_hidden = try f(d, r * hp.shared_ffn),
            .sh_out = try f(d, r * hp.dim),
            .ex_gate = try f(d, r * hp.picks * hp.ffn),
            .ex_hidden = try f(d, r * hp.picks * hp.ffn),
            .ex_out = try f(d, r * hp.picks * hp.dim),
            .ngrams = try d.buffer(r * hp.ple_heads * kernels.rowBytes(md.table.ty, hp.ple_row)),
            .emb = try f(d, r * hp.ple_heads * hp.ple_row),
            .ple_key = try f(d, r * streams),
            .ple_value = try f(d, r * hp.dim),
            .gv = try f(d, r * streams),
            .gn = try f(d, r * streams),
            .logits = try f(d, max_rows * hp.vocab),
            .stats = try f(d, max_rows * 2 * ((hp.vocab + chunk - 1) / chunk)),
            .eh = try d.buffer(if (hp.mtp) r * hp.hc * 2 * hp.dim * 2 else 16),
            .xh = try d.buffer(r * hp.dim * 2),
            .ah = try d.buffer(r * streams * 2),
            .wh = try d.buffer(widest * 2),
            .order = try f(d, r * hp.picks),
            .runs = try f(d, 2 * (hp.experts + 1)),
            .xg = try d.buffer(r * hp.picks * hp.dim * 2),
            .gin = try d.buffer(r * (2 * hp.nk + hp.nv) * hp.dk * 2),
            .gb = try f(d, r * 2 * hp.nv),
            .gdn_work = try d.buffer(hp.nv * hp.dk * (2 * hp.dk + 8 * gdn_block)),
            .kept_gdn = try d.buffer(hp.gdnState()),
            .kept_hist = try d.buffer(hp.histBytes()),
        };
    }

    fn weight(md: *const Model, name: []const u8) !Weight {
        const e = md.file.tensors.getEntry(name) orelse {
            std.debug.print("missing tensor {s}\n", .{name});
            return error.MissingTensor;
        };
        const t = e.value_ptr.*;
        const key = e.key_ptr.*;
        const leaf = if (std.mem.startsWith(u8, key, "blk.")) key[std.mem.indexOfScalarPos(u8, key, 4, '.').? + 1 ..] else key;
        const win = for (md.windows) |w| {
            if (w.shard == t.shard and t.offset >= w.start and t.offset + t.data.len <= w.end) break w;
        } else return error.MissingTensor;
        return .{ .leaf = leaf, .buf = win.buf, .off = @intCast(t.offset - win.start), .ty = t.ty, .k = @intCast(t.dims[0]), .rows = @intCast(t.elems() / t.dims[0]) };
    }

    // ---- the forward as a list of dispatches ----

    const Builder = struct {
        md: *Model,
        /// Rows (tokens) the program takes, and the slots of the recurrent state it leaves.
        m: usize,
        slots: usize,
        /// The control block its kernels read.
        ctl: Buf,
        steps: std.ArrayList(Step) = .empty,
        /// "blk.<layer>." while a block is being built.
        prefix: []const u8 = "",
        /// Kernels whose threadgroup is larger than this GPU runs them with (`finish` fails on any).
        too_wide: std.ArrayList([]const u8) = .empty,

        fn add(b: *Builder, name: []const u8, launch: kernels.Launch, binds: []const Bind) !void {
            // Metal drops a dispatch of more threads a threadgroup than the pipeline allows, with no error: what
            // the kernel writes would stay as it was. The limit is the GPU's for this kernel (an M1 Max gives
            // gdn_scan 384 where it asks for 1,024), so it is checked here, in every build mode.
            const threads = launch.group[0] * launch.group[1] * launch.group[2];
            if (threads > launch.pipeline.maxThreads()) {
                for (b.too_wide.items) |seen| {
                    if (std.mem.eql(u8, seen, name)) break;
                } else {
                    std.debug.print("kernel {s}: a threadgroup of {d} threads, and this GPU ({s}) runs it with at most {d}\n", .{ name, threads, b.md.dev.architecture(), launch.pipeline.maxThreads() });
                    try b.too_wide.append(b.md.gpa, name);
                }
            }
            try b.steps.append(b.md.gpa, .{ .name = name, .launch = launch, .binds = try b.md.gpa.dupe(Bind, binds) });
        }

        /// The program built, unless a kernel of it cannot run on this GPU.
        fn finish(b: *Builder) ![]const Step {
            if (b.too_wide.items.len > 0) return error.ThreadgroupTooLarge;
            return b.steps.toOwnedSlice(b.md.gpa);
        }

        /// The step just added.
        fn last(b: *Builder) *Step {
            return &b.steps.items[b.steps.items.len - 1];
        }

        /// A kernel that is not a matvec: `groups` threadgroups of `group` threads, a 0 in `groups` standing for one
        /// per row.
        fn kernel(b: *Builder, comptime file: []const u8, macros: []const Macro, groups: [3]usize, group: [3]usize, binds: []const Bind) !void {
            const p = try b.md.ker.get(file, macros);
            const axis = std.mem.indexOfScalar(usize, &groups, 0);
            var g = groups;
            if (axis) |a| g[a] = b.m;
            try b.add(file, .{ .pipeline = p, .groups = g, .group = group }, binds);
            if (axis) |a| b.last().rows = .{ .axis = @intCast(a), .per = 1 };
        }

        /// The block's tensor `leaf`.
        fn w(b: *Builder, leaf: []const u8) !Weight {
            var buf: [96]u8 = undefined;
            return b.md.weight(try std.fmt.bufPrint(&buf, "{s}{s}", .{ b.prefix, leaf }));
        }

        /// The block's f32 parameter `leaf` at argument `index`.
        fn param(b: *Builder, index: u8, leaf: []const u8) !Bind {
            var buf: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ b.prefix, leaf });
            const at = b.md.param_at.get(name) orelse {
                std.debug.print("missing tensor {s}\n", .{name});
                return error.MissingTensor;
            };
            return .{ .index = index, .src = .{ .fixed = b.md.params }, .off = at };
        }

        /// out = act(x wt^T): `o` carries what the kernel needs beyond the weight's own shape. `per`: rows a token,
        /// side by side in x and in out.
        fn linear(b: *Builder, wt: Weight, x: Buf, out: Buf, o: struct { act: kernels.Act = .none, gate: ?Buf = null, pair: ?Weight = null, picks: bool = false, own_rows: bool = false, halfs: bool = false, half_out: bool = false, per: usize = 1 }) !void {
            const hp = b.md.hp;
            if (b.m > max_rows and !o.picks) return b.gemm(wt, x, o, out);
            const n = if (o.picks) wt.rows / hp.experts else wt.rows;
            // A matvec takes a token's rows one at a time: `max_rows` is all it has.
            for (1..o.per) |i| try b.add(wt.leaf, try b.md.ker.matvec(.{ .ty = wt.ty, .k = wt.k, .n = n, .m = b.m, .xs = o.per * wt.k, .os = o.per * n }), &.{
                .{ .index = 0, .src = .{ .fixed = wt.buf }, .off = wt.off },
                .{ .index = 1, .src = .{ .fixed = x }, .off = i * wt.k * 4 },
                .{ .index = 2, .src = .{ .fixed = out }, .off = i * n * 4 },
            });
            const launch = try b.md.ker.matvec(.{
                .ty = wt.ty,
                .k = wt.k,
                .n = n,
                .m = b.m,
                .xs = if (o.per > 1) o.per * wt.k else 0,
                .os = if (o.per > 1) o.per * n else 0,
                .act = o.act,
                .hc = hp.hc,
                .low = hp.low,
                .picks = if (o.picks) hp.picks else 0,
                .own_rows = o.own_rows,
                .pair = o.pair != null,
            });
            var binds: [5]Bind = undefined;
            var nb: usize = 3;
            binds[0] = .{ .index = 0, .src = .{ .fixed = wt.buf }, .off = wt.off };
            binds[1] = fx(1, x);
            binds[2] = fx(2, out);
            if (o.gate) |g| {
                binds[nb] = fx(3, g);
                nb += 1;
            } else if (o.pair) |up| {
                binds[nb] = .{ .index = 3, .src = .{ .fixed = up.buf }, .off = up.off };
                nb += 1;
            }
            if (o.picks) {
                binds[nb] = fx(4, b.md.scratch.pick);
                nb += 1;
            }
            try b.add(wt.leaf, launch, binds[0..nb]);
        }

        /// out = silu(x gate^T) * (x up^T), a SwiGLU's first half: one kernel over a few rows where the two weights are
        /// of one type, else two with the gate rows in `mid`.
        fn swiglu(b: *Builder, gate: Weight, up: Weight, x: Buf, mid: Buf, out: Buf, picks: bool) !void {
            if (b.m <= max_rows and gate.ty == up.ty) return b.linear(gate, x, out, .{ .pair = up, .picks = picks });
            try b.linear(gate, x, mid, .{ .picks = picks });
            try b.linear(up, x, out, .{ .act = .swiglu, .gate = mid, .picks = picks });
        }

        /// `linear` over a chunk: the weight decoded to halfs once, then the matrix units over the rows as halfs,
        /// which `x` holds if `o.halfs`; `out` gets halfs if `o.half_out`.
        fn gemm(b: *Builder, wt: Weight, x: Buf, o: anytype, out: Buf) !void {
            const md = b.md;
            const s = &md.scratch;
            try b.add("dequant", try md.ker.dequantHalf(wt.ty, wt.k * wt.rows), &.{ .{ .index = 0, .src = .{ .fixed = wt.buf }, .off = wt.off }, fx(1, s.wh) });
            // x and the normed streams come as halfs from the kernels that made them.
            const a = if (o.halfs) x else if (x.id == s.x.id) s.xh else if (x.id == s.hn.id) s.hn else s.ah;
            if (!o.halfs and a.id == s.ah.id) try b.kernel("to_half", &.{ mac("K", wt.k), mac("XS", wt.k) }, .{ (wt.k / 4 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, x), fx(1, a), fx(2, b.ctl) });
            var binds: [5]Bind = undefined;
            var nb: usize = 3;
            binds[0] = fx(0, a);
            binds[1] = fx(1, s.wh);
            binds[2] = fx(2, out);
            if (o.gate) |g| {
                binds[nb] = fx(3, g);
                nb += 1;
            }
            binds[nb] = fx(4, b.ctl);
            try b.add(wt.leaf, try md.ker.gemm(wt.k, wt.rows, o.act, md.hp.hc, md.hp.low, o.half_out, o.per), binds[0 .. nb + 1]);
            b.last().rows = .{ .axis = 1, .per = kernels.GEMM_ROWS, .mul = o.per };
        }

        /// A hyper-connection's read, x = the streams mixed down to one: after `add`ing the previous block's output
        /// y into them by its injection weights. The low-rank projection also yields this read's injection weights.
        fn hcRead(b: *Builder, norm: []const u8, down: []const u8, up: []const u8, add_y: bool) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            try b.streams(add_y, try b.param(3, norm));
            const dn = try b.w(down);
            try b.linear(dn, s.hn, s.low, .{ .act = .hc });
            const u = try b.w(up);
            if (b.m > max_rows) {
                try b.add("dequant", try md.ker.dequantHalf(u.ty, u.k * u.rows), &.{ .{ .index = 0, .src = .{ .fixed = u.buf }, .off = u.off }, fx(1, s.wh) });
                try b.kernel("to_half", &.{ mac("K", hp.low), mac("XS", dn.rows) }, .{ (hp.low / 4 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.low), fx(1, s.ah), fx(2, b.ctl) });
                try b.kernel("hc_tile", &.{ mac("DIM", hp.dim), mac("HC", hp.hc), mac("LOW", hp.low) }, .{ hp.dim / 32, 0, 1 }, .{ 32 * hp.hc, 1, 1 }, &.{
                    fx(0, s.ah), fx(1, s.wh), fx(2, s.hn), fx(3, s.x), fx(4, s.xh), fx(5, b.ctl),
                });
                b.last().rows.?.per = 32;
                return;
            }
            try b.add("hc_mix", try md.ker.hcMix(u.ty, hp.low, hp.dim, hp.hc, b.m, dn.rows), &.{
                .{ .index = 0, .src = .{ .fixed = u.buf }, .off = u.off }, fx(1, s.low), fx(2, s.hn), fx(3, s.x),
            });
        }

        /// kernels/hc.metal: h += y by the injection weights, and / or hn = h normed.
        fn streams(b: *Builder, add_y: bool, norm: ?Bind) !void {
            const hp = b.md.hp;
            const s = &b.md.scratch;
            var binds: [5]Bind = undefined;
            var nb: usize = 1;
            binds[0] = fx(0, s.h);
            if (add_y) {
                binds[1] = fx(1, s.y);
                binds[2] = fx(2, s.low);
                nb = 3;
            }
            if (norm) |nw| {
                binds[nb] = nw;
                binds[nb + 1] = fx(4, s.hn);
                nb += 2;
            }
            try b.kernel("hc", &.{
                mac("DIM", hp.dim),                mac("HC", hp.hc), mac("ADD", @intFromBool(add_y)), mac("NORM", @intFromBool(norm != null)),
                mac("XS", hp.low + hp.hc), mac("LOW", hp.low), mac("HALF", @intFromBool(b.m > max_rows)),
            }, .{ hp.hc, 0, 1 }, .{ if (b.m > max_rows) 128 else wide, 1, 1 }, binds[0..nb]);
        }

        fn gdn(b: *Builder, index: usize) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            const state = index * hp.gdnBytes();
            const conv_state = state + 4 * hp.nv * hp.dk * hp.dk;
            const ch = (2 * hp.nk + hp.nv) * hp.dk;
            const qkvz = try b.w("attn_qkv_gate.weight");
            try b.linear(qkvz, s.x, s.qkvz, .{ .half_out = true });
            try b.linear(try b.w("ssm_beta_alpha.weight"), s.x, s.ba, .{});
            if (b.m > max_rows) {
                // Rows in parallel up to the recurrence, which takes them `gdn_block` at a time.
                const macros = [_]Macro{ mac("NK", hp.nk), mac("NV", hp.nv), mac("DK", hp.dk), mac("CH", ch), mac("TAPS", hp.taps), mac("XS", qkvz.rows) };
                try b.kernel("gdn_prep", &macros, .{ 2 * hp.nk + hp.nv, 0, 1 }, .{ hp.dk, 1, 1 }, &.{
                    fx(0, s.qkvz),             try b.param(1, "ssm_conv1d.weight"), sl(2, .gdn, conv_state), fx(3, s.ba), try b.param(4, "ssm_a"),
                    try b.param(5, "ssm_dt.bias"), fx(6, s.gin),                         fx(7, s.gb),             fx(8, b.ctl),
                });
                try b.kernel("gdn_keep", &macros, .{ (ch + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.qkvz), sl(1, .gdn, conv_state), fx(2, b.ctl), .{ .index = 3, .src = .{ .fixed = s.kept_gdn }, .off = conv_state } });
                // gdn_scan's threadgroup is 1,024 threads, and not every GPU runs that kernel with so many (an M1 Max:
                // 384). gdn_walk is the same recurrence a token at a time, a simdgroup a threadgroup.
                const scan = macros ++ .{md.ker.run()};
                const mark: Bind = .{ .index = 5, .src = .{ .fixed = s.kept_gdn }, .off = state };
                if ((try md.ker.get("gdn_scan", &scan)).maxThreads() >= gdn_scan_threads) {
                    try b.kernel("gdn_scan", &scan, .{ 1, hp.nv, 1 }, .{ gdn_scan_threads, 1, 1 }, &.{ fx(0, s.gin), fx(1, s.gb), sl(2, .gdn, state), fx(3, s.gdn_out), fx(4, b.ctl), mark, fx(6, s.gdn_work) });
                } else {
                    try b.kernel("gdn_walk", &macros, .{ hp.dk, hp.nv, 1 }, .{ 32, 1, 1 }, &.{ fx(0, s.gin), fx(1, s.gb), sl(2, .gdn, state), fx(3, s.gdn_out), fx(4, b.ctl), mark });
                }
                try b.kernel("gdn_gate", &macros, .{ hp.nv, 0, 1 }, .{ hp.dk, 1, 1 }, &.{ fx(0, s.gdn_out), fx(1, s.qkvz), try b.param(2, "ssm_norm.weight"), fx(3, b.ctl), fx(4, s.ah) });
                return b.linear(try b.w("ssm_out.weight"), s.ah, s.y, .{ .halfs = true });
            }
            const slot = [_]Macro{ mac("SLOTS", b.slots), mac("SLOT", hp.gdnState() / 4) };
            try b.kernel("gdn_conv", &([_]Macro{ mac("CH", ch), mac("TAPS", hp.taps), mac("XS", qkvz.rows) } ++ slot), .{ (ch + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{
                fx(0, s.qkvz), try b.param(1, "ssm_conv1d.weight"), sl(2, .gdn, conv_state), fx(3, b.ctl),
            });
            try b.kernel("gdn_step", &([_]Macro{ mac("NK", hp.nk), mac("NV", hp.nv), mac("DK", hp.dk), mac("XS", qkvz.rows) } ++ slot), .{ hp.nv, 1, 1 }, .{ hp.dk, 1, 1 }, &.{
                fx(0, s.qkvz),                         fx(1, s.ba),        try b.param(2, "ssm_a"),  try b.param(3, "ssm_dt.bias"),
                try b.param(4, "ssm_norm.weight"), sl(5, .gdn, state), fx(6, s.gdn_out), fx(7, b.ctl),
            });
            try b.linear(try b.w("ssm_out.weight"), s.gdn_out, s.y, .{});
        }

        /// `keys`: only what the layer's history gets of these rows, nothing querying it yet.
        fn attention(b: *Builder, index: usize, keys: bool) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            // This layer's part of a token's (or block's) row in the histories, in bytes.
            const cache = index * hp.kv * hp.hd * 2;
            const idx = index * hp.idx_dim * 2;
            const macros = [_]Macro{
                mac("HEADS", hp.heads), mac("KV", hp.kv),          mac("HD", hp.hd),          mac("ROPE", hp.rope),
                mac("KVS", hp.kvStride()), mac("PCAP", hp.attendMax()), mac("BUDGET", hp.budget), mac("RATIO", hp.compress),
                mac("HALF", @intFromBool(b.m > max_rows)), mac("KEYS", @intFromBool(keys)),
            };
            const qsa = [_]Macro{
                mac("IH", hp.idx_heads),       mac("ID", hp.idx_dim),              mac("ROPE", hp.rope),      mac("IKS", hp.idxStride()),
                mac("SCAP", md.ctx / hp.compress), mac("BUDGET", hp.budget), mac("RATIO", hp.compress), mac("KEYS", @intFromBool(keys)),
            };
            // QSA: every token's indexer key joins the history; past the budget, each row picks the blocks it attends.
            try b.linear(try b.w("indexer.k_proj.weight"), s.x, s.ik, .{});
            if (!keys) {
                try b.linear(try b.w("indexer.q_proj.weight"), s.x, s.iq, .{});
                b.last().when = .sparse;
            }
            try b.kernel("qsa_prep", &qsa, .{ if (keys) 1 else hp.idx_heads + 1, 0, 1 }, .{ hp.idx_dim, 1, 1 }, &.{
                fx(0, s.iq),     fx(1, s.ik),          try b.param(2, "indexer.q_norm.weight"), try b.param(3, "indexer.k_norm.weight"),
                fx(4, s.idx_q), sl(5, .idx_k, idx), sl(6, .idx_b, idx),                     fx(7, b.ctl),
            });
            if (!keys) {
                try b.kernel("qsa_score", &qsa, .{ 1, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.idx_q), sl(1, .idx_b, idx), fx(2, s.scores), fx(3, b.ctl) });
                b.last().when = .per_block;
                try b.kernel("qsa_select", &qsa, .{ 0, 1, 1 }, .{ 256, 1, 1 }, &.{ fx(0, s.scores), fx(1, s.sel), fx(2, b.ctl) });
                b.last().when = .sparse;
                try b.linear(try b.w("attn_q.weight"), s.x, s.qg, .{});
            }
            try b.linear(try b.w("attn_k.weight"), s.x, s.k_raw, .{});
            try b.linear(try b.w("attn_v.weight"), s.x, s.v_raw, .{});
            try b.kernel("attn_prep", &macros, .{ if (keys) 2 * hp.kv else hp.heads + 2 * hp.kv, 0, 1 }, .{ hp.hd, 1, 1 }, &.{
                fx(0, s.qg),                             fx(1, s.k_raw), fx(2, s.v_raw),          try b.param(3, "attn_q_norm.weight"),
                try b.param(4, "attn_k_norm.weight"), fx(5, if (b.m > max_rows) s.ah else s.q), sl(6, .kv_k, cache), sl(7, .kv_v, cache),
                fx(8, b.ctl),
            });
            if (keys) return;
            if (b.m > max_rows) {
                // Scores, softmax and output in one pass: queries in and output out as halfs.
                const binds = [_]Bind{ fx(0, s.ah), sl(1, .kv_k, cache), sl(2, .kv_v, cache), fx(3, s.qg), fx(4, s.attn_out), fx(5, b.ctl), fx(6, s.sel) };
                if (md.nax) try b.kernel("attn_tile", &macros, .{ 0, hp.kv, 1 }, .{ 32, 2, 1 }, &binds) else try b.kernel("attn_walk", &macros, .{ 0, hp.kv, 1 }, .{ 32, 2, 1 }, &binds);
                return b.linear(try b.w("attn_output.weight"), s.attn_out, s.y, .{ .halfs = true });
            }
            try b.kernel("attn_score", &macros, .{ 1, hp.kv, 0 }, .{ 32, 8, 1 }, &.{
                fx(0, s.q), sl(1, .kv_k, cache), fx(2, s.p), fx(3, b.ctl), fx(4, s.sel),
            });
            b.last().when = .per_key;
            try b.kernel("attn_soft", &macros, .{ hp.heads, 0, 1 }, .{ wide, 1, 1 }, &.{ fx(0, s.p), fx(1, b.ctl), fx(2, s.sel) });
            try b.kernel("attn_out", &macros, .{ hp.hd / 8, hp.kv, 0 }, .{ 512, 1, 1 }, &.{
                fx(0, s.p), sl(1, .kv_v, cache), fx(2, s.qg), fx(3, s.attn_out), fx(4, b.ctl), fx(5, s.sel),
            });
            try b.linear(try b.w("attn_output.weight"), s.attn_out, s.y, .{});
        }

        fn moe(b: *Builder) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            try b.linear(try b.w("ffn_gate_inp.weight"), s.x, s.route, .{});
            const parts = wide / hp.experts;
            try b.kernel("moe_route", &.{ mac("N", hp.experts), mac("PICKS", hp.picks), mac("DIM", hp.dim), mac("PARTS", parts) }, .{ 0, 1, 1 }, .{ hp.experts * parts, 1, 1 }, &.{
                fx(0, s.route), fx(1, s.pick), fx(2, s.x), try b.param(3, "ffn_gate_inp_shexp.weight"), fx(4, s.shared_gate),
            });
            try b.swiglu(try b.w("ffn_gate_shexp.weight"), try b.w("ffn_up_shexp.weight"), s.x, s.sh_gate, s.sh_hidden, false);
            try b.linear(try b.w("ffn_down_shexp.weight"), s.sh_hidden, s.sh_out, .{});
            if (b.m > max_rows) {
                // The pairs sorted by expert: a bank's weights are then decoded once per tile of an expert's rows.
                try b.kernel("moe_sort", &.{ mac("EXPERTS", hp.experts), mac("PICKS", hp.picks), mac("TR", kernels.MOE_TILE_ROWS) }, .{ 1, 1, 1 }, .{ wide, 1, 1 }, &.{ fx(0, s.pick), fx(1, s.order), fx(2, s.runs), fx(3, b.ctl) });
                try b.kernel("moe_rows", &.{ mac("DIM", hp.dim), mac("PICKS", hp.picks) }, .{ (hp.dim / 8 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.xh), fx(1, s.order), fx(2, s.xg), fx(3, b.ctl) });
                b.last().rows.?.mul = hp.picks;
                const gate = try b.w("ffn_gate_exps.weight");
                const up = try b.w("ffn_up_exps.weight");
                if (gate.ty == up.ty) {
                    try b.gather(gate, up, s.xg, s.ex_hidden, .swiglu, null);
                } else {
                    try b.gather(gate, null, s.xg, s.ex_gate, .none, null);
                    try b.gather(up, null, s.xg, s.ex_hidden, .swiglu, s.ex_gate);
                }
                try b.gather(try b.w("ffn_down_exps.weight"), null, s.ex_hidden, s.ex_out, .weigh, null);
            } else {
                try b.swiglu(try b.w("ffn_gate_exps.weight"), try b.w("ffn_up_exps.weight"), s.x, s.ex_gate, s.ex_hidden, true);
                try b.linear(try b.w("ffn_down_exps.weight"), s.ex_hidden, s.ex_out, .{ .picks = true, .own_rows = true, .act = .weigh });
            }
            try b.kernel("moe_sum", &.{ mac("DIM", hp.dim), mac("PICKS", hp.picks), mac("HALF", @intFromBool(b.m > max_rows)) }, .{ (hp.dim / 4 + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{
                fx(0, s.ex_out), fx(1, s.sh_out), fx(2, s.shared_gate), fx(3, s.y),
            });
        }

        /// An MoE bank over a chunk's sorted pairs (kernels/moe_gather.metal): `.swiglu` leaves the hidden rows as
        /// halfs, already times their routing weights, from the gate rows or, wt a gate bank, from it and its `up`
        /// bank at once; `.weigh` puts each pair's output at its own row.
        fn gather(b: *Builder, wt: Weight, up: ?Weight, x: Buf, out: Buf, act: kernels.Act, gate: ?Buf) !void {
            const hp = b.md.hp;
            const s = &b.md.scratch;
            var binds: [7]Bind = undefined;
            var nb: usize = 3;
            binds[0] = fx(0, x);
            binds[1] = .{ .index = 1, .src = .{ .fixed = wt.buf }, .off = wt.off };
            binds[2] = fx(2, out);
            if (up) |u| {
                binds[nb] = .{ .index = 3, .src = .{ .fixed = u.buf }, .off = u.off };
                nb += 1;
            } else if (gate) |g| {
                binds[nb] = fx(3, g);
                nb += 1;
            }
            binds[nb] = fx(4, s.pick);
            binds[nb + 1] = fx(5, s.order);
            binds[nb + 2] = fx(6, s.runs);
            try b.add(wt.leaf, try b.md.ker.moeGather(wt.ty, wt.k, wt.rows / hp.experts, hp.experts, act, up != null), binds[0 .. nb + 3]);
            // An expert's last tile may be short: at most one more tile an expert than the pairs fill.
            b.last().rows = .{ .axis = 1, .mul = hp.picks, .per = kernels.MOE_TILE_ROWS, .plus = hp.experts };
        }

        /// The n-gram embedding into the streams, from the rows `stageNgrams` read.
        fn ple(b: *Builder) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            const width = hp.ple_heads * hp.ple_row;
            const macros = [_]Macro{ mac("DIM", hp.dim), mac("HC", hp.hc), mac("TAPS", hp.ple_taps), mac("DIL", hp.ngram) };
            const keep = macros ++ [_]Macro{mac("SLOTS", b.slots)};
            try b.rows(md.table.ty, width, 1, false, .{ .index = 0, .src = .{ .fixed = s.ngrams } }, s.emb);
            try b.linear(try b.w("ple_key.weight"), s.emb, s.ple_key, .{});
            try b.linear(try b.w("ple_value.weight"), s.emb, s.ple_value, .{});
            try b.kernel("ple_gate", &macros, .{ hp.hc, 0, 1 }, .{ wide, 1, 1 }, &.{
                fx(0, s.ple_key),                       fx(1, s.ple_value),                    fx(2, s.h),   try b.param(3, "ple_norm_key.weight"),
                try b.param(4, "ple_norm_query.weight"), try b.param(5, "ple_norm_conv.weight"), fx(6, s.gv), fx(7, s.gn),
                fx(8, b.ctl),
            });
            try b.kernel("ple_conv", &macros, .{ (hp.hc * hp.dim + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{
                fx(0, s.h), fx(1, s.gv), fx(2, s.gn), sl(3, .hist, 0), try b.param(4, "ple_conv1d.weight"), fx(5, b.ctl),
            });
            try b.kernel("ple_keep", &keep, .{ (hp.hc * hp.dim + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.gn), sl(1, .hist, 0), fx(2, b.ctl), fx(3, s.kept_hist) });
        }

        /// The streams read out through a hyper-connection into logits, and their statistics for `top`.
        fn readout(b: *Builder, norm: []const u8, down: []const u8, up: []const u8) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            try b.hcRead(norm, down, up, true);
            try b.linear(md.weight("output.weight") catch try md.weight("token_embd.weight"), s.x, s.logits, .{});
            try b.kernel("logit_stats", &.{ mac("VOCAB", hp.vocab), mac("CHUNK", chunk) }, .{ ((hp.vocab + chunk - 1) / chunk + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{ fx(0, s.logits), fx(1, s.stats) });
        }

        /// The MTP head (its block is the prefix, its control block the builder's). A row is the token at a
        /// position with the streams the token before it left: h = nextn.eh_proj [embedding | streams], both
        /// normed (kernels/mtp_in.metal), then the block. Behind a forward of the trunk (not `drafting`) the rows
        /// are that forward's tokens and only the block's history takes them: the streams of the token before a
        /// forward's first are in the state, where the last token's then go. A draft is one row and runs the
        /// whole block to logits, off the streams at `before`.
        fn head(b: *Builder, drafting: bool, before: Bind) !void {
            const md = b.md;
            const hp = md.hp;
            const s = &md.scratch;
            const embd = try md.weight("token_embd.weight");
            // Where a slot of the state keeps the last token's streams.
            const tail = hp.reach() * hp.hc * hp.dim * 4;
            const slot = mac("SLOT", hp.histBytes() / 4);
            // The embeddings go where a block's output does: none is waiting there.
            try b.rows(embd.ty, hp.dim, 1, true, .{ .index = 0, .src = .{ .fixed = embd.buf }, .off = embd.off }, s.y);
            try b.kernel("mtp_in", &.{ mac("DIM", hp.dim), mac("HC", hp.hc), mac("HALF", @intFromBool(b.m > max_rows)), mac("DRAFT", @intFromBool(drafting)), slot }, .{ 1, 0, 1 }, .{ wide, 1, 1 }, &.{
                fx(0, s.y), fx(1, s.h), before, try b.param(3, "nextn.enorm.weight"), try b.param(4, "nextn.hnorm.weight"), fx(5, s.eh), fx(6, if (drafting) b.ctl else md.ctl),
            });
            if (!drafting) try b.kernel("mtp_keep", &.{ mac("DIM", hp.dim), mac("HC", hp.hc), mac("SLOTS", b.slots), slot }, .{ (hp.hc * hp.dim + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, &.{
                fx(0, s.h), sl(1, .hist, tail), fx(2, md.ctl), .{ .index = 3, .src = .{ .fixed = s.kept_hist }, .off = tail },
            });
            try b.linear(try b.w("nextn.eh_proj.weight"), s.eh, s.h, .{ .halfs = true, .per = hp.hc });
            try b.hcRead("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", false);
            try b.attention(hp.layers / hp.interval, !drafting);
            if (!drafting) return;
            try b.hcRead("hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", true);
            try b.moe();
            try b.readout("nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight");
        }

        /// kernels/rows.metal: rows of `k` weights as f32, `copies` times side by side.
        fn rows(b: *Builder, ty: quants.GgmlType, k: usize, copies: usize, by_id: bool, src: Bind, out: Buf) !void {
            const unit: usize = if (ty.isQuantized()) ty.unitElems() else 4;
            try b.kernel("rows", &.{ mac("TY", @backingInt(ty)), mac("K", k), mac("COPIES", copies), mac("IDS", @intFromBool(by_id)) }, .{ (k / unit + 63) / 64, 0, 1 }, .{ 64, 1, 1 }, &.{
                src, fx(1, out), fx(2, b.ctl),
            });
        }
    };

    fn fx(index: u8, buf: Buf) Bind {
        return .{ .index = index, .src = .{ .fixed = buf } };
    }

    fn sl(index: u8, slot: Slot, off: usize) Bind {
        return .{ .index = index, .src = .{ .slot = slot }, .off = off };
    }

    fn mac(name: []const u8, value: usize) Macro {
        return .{ .name = name, .value = @intCast(value) };
    }

    /// MOTE_PROFILE: prints where the GPU time of the forwards since the last report went, slowest kernel first.
    pub fn report(md: *Model) void {
        const tables = &(md.profile orelse return);
        for (tables, &md.forwards, 0..) |*table, *count, i| {
            if (count.* == 0) continue;
            const forwards: f64 = @floatFromInt(count.*);
            count.* = 0;
            const Order = struct {
                values: []const Timing,
                pub fn lessThan(o: @This(), a: usize, b: usize) bool {
                    return o.values[a].seconds > o.values[b].seconds;
                }
            };
            table.sort(Order{ .values = table.values() });
            var total: f64 = 0;
            for (table.values()) |t| total += t.seconds;
            const p: Program = @enumFromInt(i);
            std.debug.print("forwards ({s} {d}): {d:.0}, {d:.3} ms of GPU each\n", .{ std.enums.tagName(Program, p) orelse "rows", p.rows(md.chunk_rows), forwards, total * 1000 / forwards });
            for (table.keys(), table.values()) |name, t| {
                std.debug.print("  {s:<28} {d:>5.1} calls {d:>7.3} ms {d:>5.1}%\n", .{ name, @as(f64, @floatFromInt(t.calls)) / forwards, t.seconds * 1000 / forwards, t.seconds * 100 / total });
            }
            table.clearRetainingCapacity();
        }
    }

    /// Builds the forwards now rather than in the first request.
    pub fn warm(md: *Model) !void {
        for (0..Program.count) |i| {
            const p: Program = @enumFromInt(i);
            if ((p == .draft or p == .chain) and !md.hp.mtp) continue;
            _ = try md.program(p);
        }
    }

    /// The dispatches of `which`, built (and its kernels compiled) on first use.
    fn program(md: *Model, which: Program) ![]const Step {
        if (md.programs[@intFromEnum(which)]) |p| return p;
        const hp = md.hp;
        const s = &md.scratch;
        var b = Builder{ .md = md, .m = which.rows(md.chunk_rows), .slots = which.states(), .ctl = md.ctl };
        var prefix: [16]u8 = undefined;
        // Where a slot of the state keeps the last token's streams.
        const last = hp.reach() * hp.hc * hp.dim * 4;
        if (which == .draft or which == .chain) {
            b.ctl = md.head_ctl;
            b.prefix = try std.fmt.bufPrint(&prefix, "blk.{d}.", .{hp.layers});
            try b.head(true, if (which == .draft) sl(2, .hist, last) else fx(2, s.h));
            md.programs[@intFromEnum(which)] = try b.finish();
            return md.programs[@intFromEnum(which)].?;
        }
        const embd = try md.weight("token_embd.weight");
        try b.rows(embd.ty, hp.dim, hp.hc, true, .{ .index = 0, .src = .{ .fixed = embd.buf }, .off = embd.off }, s.h);
        for (0..hp.layers) |layer| {
            b.prefix = try std.fmt.bufPrint(&prefix, "blk.{d}.", .{layer});
            var pending = layer > 0;
            if (layer == hp.ple_layer) {
                if (pending) try b.streams(true, null);
                pending = false;
                try b.ple();
            }
            try b.hcRead("hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", pending);
            if (hp.isAttention(layer)) try b.attention(layer / hp.interval, false) else try b.gdn(layer - layer / hp.interval);
            try b.hcRead("hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", true);
            try b.moe();
        }
        b.prefix = "";
        // A chunk stops at the state it leaves: the tokens after it read the logits.
        if (which != .chunk) {
            try b.readout("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight");
        } else if (hp.mtp) {
            try b.streams(true, null);
        }
        if (hp.mtp) {
            b.ctl = md.head_ctl;
            b.prefix = try std.fmt.bufPrint(&prefix, "blk.{d}.", .{hp.layers});
            try b.head(false, sl(2, .hist, last));
        }
        md.programs[@intFromEnum(which)] = try b.finish();
        return md.programs[@intFromEnum(which)].?;
    }

    /// Runs `ids` (at most `md.chunk_rows`) through the trunk on top of `st`, appending them to it. Of up to `max_rows`
    /// ids, row i's logits are then readable through `top`. A forward of more can leave the recurrent state as it
    /// stood ahead of row `keep`, a multiple of `gdn_block`, in the scratch's `kept_gdn` and `kept_hist` (0: no).
    pub fn forward(md: *Model, st: *State, ids: []const u32, keep: usize) !void {
        const hp = md.hp;
        const pos = st.ids.items.len;
        std.debug.assert(ids.len >= 1 and ids.len <= md.chunk_rows and keep < ids.len and keep % gdn_block == 0 and (keep == 0 or ids.len > max_rows));
        if (pos + ids.len > md.ctx) return error.ContextFull;
        const which = Program.of(ids.len);
        // A chunk starts from the first slot.
        if (which == .chunk and st.cur != 0) st.restore(md, st.recurrent(md, st.cur), pos);

        const c = hp.compress;
        const ctl = &md.ctl.as(Ctl)[0];
        ctl.pos = @intCast(pos);
        ctl.n = @intCast(ids.len);
        ctl.keep = @intCast(if (keep == 0) ids.len else keep);
        ctl.cur = st.cur;
        @memcpy(ctl.ids[0..ids.len], ids);
        st.where.shrinkRetainingCapacity(pos);
        for (ids, 0..) |id, m| {
            const before: ?u32 = if (m > 0) ids[m - 1] else st.ids.getLastOrNull();
            const at = try md.place(before, st.where.getLastOrNull(), id);
            try st.where.append(md.gpa, at);
            md.angles(&ctl.cos[m], &ctl.sin[m], at);
            // A row that completes a QSA block also needs the angles of the block's first token.
            if ((pos + m) % c == c - 1) md.angles(&ctl.block_cos[m], &ctl.block_sin[m], st.where.items[pos + m + 1 - c]);
            if (!isImage(id)) continue;
            // An image's token: its row of the image in every stream, where `rows` leaves the row alone.
            const img = try md.image(id);
            const row = img.rows[((at[1] - at[0]) * img.gw + at[2] - at[0]) * hp.dim ..][0..hp.dim];
            for (0..hp.hc) |s| @memcpy(md.scratch.h.as(f32)[(m * hp.hc + s) * hp.dim ..][0..hp.dim], row);
        }
        if (hp.mtp) {
            // The head's row of a token is the place of the token before it in the head's history, at the
            // token's own position: the first token of all has none.
            const first = @intFromBool(pos == 0);
            const rows = ids.len - first;
            const head = &md.head_ctl.as(Ctl)[0];
            head.pos = @intCast(pos + first - 1);
            head.n = @intCast(rows);
            for (head.ids[0..rows], ids[first..]) |*to, id| to.* = md.plain(id);
            @memcpy(head.cos[0..rows], ctl.cos[first..ids.len]);
            @memcpy(head.sin[0..rows], ctl.sin[first..ids.len]);
            for (0..rows) |r| {
                const at = head.pos + r;
                if (at % c == c - 1) md.angles(&head.block_cos[r], &head.block_sin[r], st.where.items[at + 2 - c]);
            }
        }
        md.stageNgrams(st.ids.items, ids);
        try md.run(which, st, pos, ids.len);
        try st.ids.appendSlice(md.gpa, ids);
        st.cur = @intCast(@min(ids.len, which.states()) - 1);
    }

    /// The MTP head's pick of the token after `token`, which follows the state's tokens and the `ahead` the head
    /// has drafted since the last forward (it has run each of those, in order).
    pub fn draft(md: *Model, st: *const State, token: u32, ahead: usize) !u32 {
        const c = md.hp.compress;
        // The place in the head's history of the token before `token`.
        const at = st.ids.items.len - 1 + ahead;
        const ctl = &md.head_ctl.as(Ctl)[0];
        ctl.pos = @intCast(at);
        ctl.n = 1;
        // The streams before: the trunk's, in the state's slot, then the head's own, where it left them.
        ctl.cur = if (ahead == 0) st.cur else 0;
        ctl.ids[0] = token;
        // A reply is text: `token` is one place past the state's last, and past each draft before it.
        const n = st.ids.items.len;
        const next = (try md.place(null, st.where.items[n - 1], token))[0];
        md.angles(&ctl.cos[0], &ctl.sin[0], @splat(@intCast(next + ahead)));
        if (at % c == c - 1) {
            const first = at + 2 - c;
            md.angles(&ctl.block_cos[0], &ctl.block_sin[0], if (first < n) st.where.items[first] else @splat(@intCast(next + first - n)));
        }
        try md.run(if (ahead == 0) .draft else .chain, st, at, 1);
        var best: [1]Cand = undefined;
        _ = md.top(0, &best);
        return best[0].id;
    }

    /// Rope's cos and sin of a token at `at`, frequency i turning by the place on axis i % 3. As the reference: the
    /// angle and its cos / sin in f32.
    fn angles(md: *const Model, cos: *[rope_pairs]f32, sin: *[rope_pairs]f32, at: Pos) void {
        for (md.inv_freq, cos, sin, 0..) |f, *co, *si, i| {
            const a: f32 = @floatFromInt(at[i % 3]);
            co.* = @cos(a * f);
            si.* = @sin(a * f);
        }
    }

    /// Where token `id` goes behind token `before` at `last` (null: it is the first). The next token of an image
    /// is the next of its grid, row by row; anything else, the first token of an image too, is one place past
    /// the furthest reach of the token before on any axis: an image takes as many places as its longer side.
    fn place(md: *const Model, before: ?u32, last: ?Pos, id: u32) !Pos {
        const l = last orelse return @splat(0);
        if (isImage(id) and before == id) {
            const img = try md.image(id);
            const n = (l[1] - l[0]) * img.gw + l[2] - l[0] + 1;
            if (n < img.gh * img.gw) return .{ l[0], l[0] + n / img.gw, l[0] + n % img.gw };
        }
        return @splat(@max(l[0], l[1], l[2]) + 1);
    }

    fn image(md: *const Model, id: u32) !*const Image {
        for (md.images.items) |*i| if (i.id == id) return i;
        return error.UnknownImage;
    }

    /// The token `id` is to what reads token ids alone.
    fn plain(md: *const Model, id: u32) u32 {
        return if (isImage(id)) md.image_pad else id;
    }

    /// Runs program `which` over `n` rows on top of `st`, the first at place `pos` of the histories.
    fn run(md: *Model, which: Program, st: *const State, pos: usize, n: usize) !void {
        const hp = md.hp;
        const steps = try md.program(which);
        const blocks = (pos + n) / hp.compress;
        const sparse = blocks > hp.budget / hp.compress;

        const pool = metal.Pool.open();
        defer pool.close();
        var cmds = md.dev.commands();
        for (steps) |step| {
            var groups = step.launch.groups;
            if (step.when == .per_key) {
                const simdgroups = step.launch.group[1];
                groups[0] = (@min(pos + n, hp.attendMax()) + simdgroups - 1) / simdgroups;
            } else if (step.when != .always and !sparse) continue;
            if (step.when == .per_block) groups[0] = (blocks + step.launch.group[0] - 1) / step.launch.group[0];
            if (step.rows) |r| groups[r.axis] = (n * r.mul + r.per - 1) / r.per + r.plus;
            cmds.setPipeline(step.launch.pipeline);
            for (step.binds) |bind| cmds.setBuffer(switch (bind.src) {
                .fixed => |buf| buf,
                .slot => |field| st.buf(field),
            }, bind.off, bind.index);
            cmds.dispatch(groups, step.launch.group);
            if (md.profile) |*tables| {
                cmds.commit();
                try cmds.wait();
                const timing = try tables[@intFromEnum(which)].getOrPutValue(md.gpa, step.name, .{});
                timing.value_ptr.seconds += cmds.gpuSeconds();
                timing.value_ptr.calls += 1;
                cmds = md.dev.commands();
            }
        }
        cmds.commit();
        try cmds.wait();
        md.forwards[@intFromEnum(which)] += 1;
    }

    /// to = from, on the GPU.
    pub fn copyRecurrent(md: *const Model, to: Recurrent, from: Recurrent) void {
        md.dev.copy(to.gdn, to.gdn_at, from.gdn, from.gdn_at, md.hp.gdnState());
        md.dev.copy(to.hist, to.hist_at, from.hist, from.hist_at, md.hp.histBytes());
    }

    /// The recurrent state a chunk forward left for its `keep` row.
    pub fn kept(md: *const Model) Recurrent {
        return .{ .gdn = md.scratch.kept_gdn, .hist = md.scratch.kept_hist };
    }

    /// The n-gram table rows of `ids` (which follow `past`) into the staging buffer, a row per hash head: head h of
    /// order n hashes the token with its n - 1 predecessors. Predecessors stop at the sequence start and behind an
    /// end-of-text, reading as end-of-text from there back. The rows are copied in parallel: each is a random page
    /// of the table's mapping, and one `warmTable` has not reached yet is a fault, or a disk round trip.
    fn stageNgrams(md: *Model, past: []const u32, ids: []const u32) void {
        const hp = md.hp;
        const per_order = hp.ple_heads / (hp.ngram - 1);
        for (ids, 0..) |id, m| {
            var mixed: u64 = @as(u64, md.plain(id)) *% @as(u64, @intCast(hp.mults.int(0)));
            var cut = false;
            for (1..hp.ngram) |back| {
                const at = past.len + m;
                var prev: u32 = hp.eos;
                if (!cut and at >= back) prev = md.plain(if (at - back < past.len) past[at - back] else ids[at - back - past.len]);
                cut = cut or prev == hp.eos;
                mixed ^= @as(u64, prev) *% @as(u64, @intCast(hp.mults.int(back)));
                for ((back - 1) * per_order..back * per_order) |head| {
                    md.ngram_rows[m * hp.ple_heads + head] = mixed % @as(u64, @intCast(hp.sizes.int(head))) + @as(u64, @intCast(hp.offsets.int(head)));
                }
            }
        }
        dispatch_apply_f(ids.len * hp.ple_heads, null, md, copyNgram);
    }

    fn copyNgram(ctx: ?*anyopaque, i: usize) callconv(.c) void {
        const md: *Model = @ptrCast(@alignCast(ctx));
        const row = kernels.rowBytes(md.table.ty, md.hp.ple_row);
        @memcpy(md.scratch.ngrams.bytes()[i * row ..][0..row], md.table.data[md.ngram_rows[i] * row ..][0..row]);
    }

    /// Touches every page of the n-gram table, so that a row is a copy from memory: on its own thread, as a table
    /// not in the file cache yet is tens of gigabytes to read.
    fn warmTable(md: *const Model) void {
        var touched: u64 = 0;
        var at: usize = 0;
        while (at < md.table.data.len) : (at += std.heap.pageSize()) touched += md.table.data[at];
        std.mem.doNotOptimizeAway(touched);
    }

    /// The `out.len` largest logits of row `m` of the last forward, best first (the lower id on a tie), and the
    /// row's log-sum-exp: a candidate's log-probability is its logit minus that.
    pub fn top(md: *const Model, m: usize, out: []Cand) f32 {
        const vocab = md.hp.vocab;
        const chunks = (vocab + chunk - 1) / chunk;
        const stats = md.scratch.stats.as([2]f32)[m * chunks ..][0..chunks];
        const logits = md.scratch.logits.as(f32)[m * vocab ..][0..vocab];
        var best = -std.math.inf(f32);
        for (stats) |s| best = @max(best, s[0]);
        var total: f64 = 0;
        for (stats) |s| total += @exp(@as(f64, s[0] - best)) * s[1];
        var n: usize = 0;
        for (stats, 0..) |s, c| {
            // A chunk whose maximum would not make the list holds nothing that would.
            if (n == out.len and s[0] <= out[n - 1].logit) continue;
            const first = c * chunk;
            for (logits[first..@min(first + chunk, vocab)], first..) |v, id| {
                if (n == out.len and v <= out[n - 1].logit) continue;
                if (n < out.len) n += 1;
                var at = n - 1;
                while (at > 0 and out[at - 1].logit < v) : (at -= 1) out[at] = out[at - 1];
                out[at] = .{ .id = @intCast(id), .logit = v };
            }
        }
        return best + @as(f32, @floatCast(@log(total)));
    }
};
