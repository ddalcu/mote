//! Linux image input. Load a decoder only when its format occurs. Plain text and
//! the other image formats still work if one of the libraries is missing.
const std = @import("std");
const alloc = std.heap.c_allocator;
pub const Pixels = struct { px: []u8, w: usize, h: usize };

extern "c" fn dlopen([*:0]const u8, c_int) ?*anyopaque;
extern "c" fn dlsym(*anyopaque, [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(*anyopaque) c_int;

fn open(comptime name: [:0]const u8) !*anyopaque {
    return dlopen(name, 2) orelse {
        std.debug.print("image decoder unavailable: {s}\n", .{name});
        return error.NoImageDecoder;
    };
}

fn sym(lib: *anyopaque, comptime name: [:0]const u8, comptime F: type) !*const F {
    return @ptrCast(dlsym(lib, name) orelse return error.NoImageDecoder);
}

// Bound the decoded allocation before asking a codec to write any pixels.
// The processor rejects aspect ratios over 200 even for small inputs.
fn buffer(w: usize, h: usize) !Pixels {
    if (w == 0 or h == 0 or w > (64 << 20) / h or @max(w, h) > 200 * @min(w, h))
        return error.UnreadableImage;
    return .{ .px = try alloc.alloc(u8, w * h * 4), .w = w, .h = h };
}

// libpng's simplified png_image API. Read straight RGBA at eight bits per channel.
const Png = extern struct {
    opaque_ctl: ?*anyopaque = null,
    version: u32 = 1,
    width: u32 = 0,
    height: u32 = 0,
    format: u32 = 0,
    flags: u32 = 0,
    colormap_entries: u32 = 0,
    warning_or_error: u32 = 0,
    message: [64]u8 = @splat(0),
};

fn png(data: []const u8) !Pixels {
    const lib = try open("libpng16.so.16");
    defer _ = dlclose(lib);
    const begin = try sym(lib, "png_image_begin_read_from_memory", fn (*Png, [*]const u8, usize) callconv(.c) c_int);
    const finish = try sym(lib, "png_image_finish_read", fn (*Png, ?*const anyopaque, [*]u8, i32, ?*anyopaque) callconv(.c) c_int);
    const free = try sym(lib, "png_image_free", fn (*Png) callconv(.c) void);
    var im: Png = .{};
    defer free(&im);
    if (begin(&im, data.ptr, data.len) == 0) return error.UnreadableImage;
    const out = try buffer(im.width, im.height);
    errdefer alloc.free(out.px);
    im.format = 3; // PNG_FORMAT_RGBA
    if (finish(&im, null, out.px.ptr, 0, null) == 0) return error.UnreadableImage;
    return out;
}

fn jpeg(data: []const u8) !Pixels {
    const lib = try open("libturbojpeg.so.0");
    defer _ = dlclose(lib);
    const init = try sym(lib, "tjInitDecompress", fn () callconv(.c) ?*anyopaque);
    const destroy = try sym(lib, "tjDestroy", fn (*anyopaque) callconv(.c) c_int);
    const header = try sym(lib, "tjDecompressHeader3", fn (*anyopaque, [*]const u8, c_ulong, *c_int, *c_int, *c_int, *c_int) callconv(.c) c_int);
    const unpack = try sym(lib, "tjDecompress2", fn (*anyopaque, [*]const u8, c_ulong, [*]u8, c_int, c_int, c_int, c_int, c_int) callconv(.c) c_int);
    const reader = init() orelse return error.UnreadableImage;
    defer _ = destroy(reader);
    var w: c_int = 0;
    var h: c_int = 0;
    var sampling: c_int = 0;
    var colorspace: c_int = 0;
    if (header(reader, data.ptr, data.len, &w, &h, &sampling, &colorspace) != 0 or w <= 0 or h <= 0) return error.UnreadableImage;
    const out = try buffer(@intCast(w), @intCast(h));
    errdefer alloc.free(out.px);
    // TJPF_RGBA, accurate DCT and a scan limit on progressive JPEGs.
    if (unpack(reader, data.ptr, data.len, out.px.ptr, w, 0, h, 7, 4096 | 32768) != 0) return error.UnreadableImage;
    return out;
}

fn webp(data: []const u8) !Pixels {
    const lib = try open("libwebp.so.7");
    defer _ = dlclose(lib);
    const info = try sym(lib, "WebPGetInfo", fn ([*]const u8, usize, *c_int, *c_int) callconv(.c) c_int);
    const unpack = try sym(lib, "WebPDecodeRGBAInto", fn ([*]const u8, usize, [*]u8, usize, c_int) callconv(.c) ?[*]u8);
    var w: c_int = 0;
    var h: c_int = 0;
    if (info(data.ptr, data.len, &w, &h) == 0 or w <= 0 or h <= 0) return error.UnreadableImage;
    const out = try buffer(@intCast(w), @intCast(h));
    errdefer alloc.free(out.px);
    if (unpack(data.ptr, data.len, out.px.ptr, out.px.len, 4 * w) == null) return error.UnreadableImage;
    return out;
}

/// Return RGBX, composited over white before the shared bicubic resize.
pub fn decode(data: []const u8) !Pixels {
    const out = if (std.mem.startsWith(u8, data, "\x89PNG\r\n\x1a\n"))
        try png(data)
    else if (std.mem.startsWith(u8, data, "\xff\xd8"))
        return jpeg(data)
    else if (data.len >= 12 and std.mem.eql(u8, data[0..4], "RIFF") and std.mem.eql(u8, data[8..12], "WEBP"))
        try webp(data)
    else
        return error.UnreadableImage;
    for (0..out.w * out.h) |i| {
        const p = out.px[i * 4 ..][0..4];
        const a: u32 = p[3];
        if (a == 255) continue;
        for (p[0..3]) |*c| c.* = @intCast((a * c.* + (255 - a) * 255 + 127) / 255);
    }
    return out;
}
