//! LFM3-Audio's two PCM boundaries. The encoder takes uncentred 16 kHz
//! log-mels. The decoder gives log magnitude and phase at 75 Hz, streamed
//! through a 24 kHz inverse STFT with "same" padding.
const std = @import("std");
const Complex = @Vector(2, f32);

fn mul(x: Complex, y: Complex) Complex {
    return x * @as(Complex, @splat(y[0])) + Complex{ -x[1], x[0] } * @as(Complex, @splat(y[1]));
}

// Both FFT sizes factor into twos and fives. Split by the low digit of
// the input index, then combine the subtransforms in place.
fn Fourier(comptime size: usize) type {
    return struct {
        var roots: [size]Complex = undefined;
        var window: [size]f32 = undefined;
        var ready = false;

        fn init() void {
            if (ready) return;
            for (0..size) |i| {
                const a = 2 * std.math.pi * @as(f64, @floatFromInt(i)) / size;
                roots[i] = .{ @floatCast(@cos(a)), @floatCast(-@sin(a)) };
                window[i] = @floatCast(0.5 - 0.5 * @cos(a));
            }
            ready = true;
        }

        fn fft(comptime n: usize, in: [*]const Complex, out: [*]Complex) void {
            if (n == 1) {
                out[0] = in[0];
                return;
            }
            const stride = size / n;
            const radix = if (n % 2 == 0) 2 else 5;
            const m = n / radix;
            for (0..radix) |i| fft(m, in + i * stride, out + i * m);
            for (0..m) |j| {
                if (radix == 2) {
                    const a = out[j];
                    const b = mul(out[m + j], roots[j * stride]);
                    out[j] = a + b;
                    out[m + j] = a - b;
                } else {
                    var sums: [5]Complex = @splat(out[j]);
                    for (&sums, 0..) |*sum, k| {
                        for (1..5) |r| sum.* += mul(out[r * m + j], roots[((k * m + j) * r % n) * stride]);
                    }
                    for (sums, 0..) |s, k| out[k * m + j] = s;
                }
            }
        }
    };
}

const Mel = Fourier(400);
const Wave = Fourier(1280);

fn hz(mel: f64) f64 {
    return if (mel < 15) mel * (200.0 / 3.0) else 1000 * @exp((mel - 15) * (@log(6.4) / 27.0));
}

// Slaney triangles, normalized by their width. Adjacent FFT bins are 40 Hz apart.
export fn logMel(pcm: [*]const f32, len: usize, frames: usize, out: [*]f32) void {
    Mel.init();
    var edges: [130]f32 = undefined;
    const max_mel = 15 + 27 * @log(8.0) / @log(6.4);
    for (&edges, 0..) |*e, i| e.* = @floatCast(hz(@as(f64, @floatFromInt(i)) * max_mel / 129));
    var time: [400]Complex = undefined;
    var freq: [400]Complex = undefined;
    for (0..frames) |t| {
        for (&time, 0..) |*v, i| {
            const j = t * 160 + i;
            v.* = .{ if (j < len) pcm[j] * Mel.window[i] else 0, 0 };
        }
        Mel.fft(400, &time, &freq);
        for (0..128) |b| {
            const l = edges[b];
            const c = edges[b + 1];
            const r = edges[b + 2];
            var sum: f32 = 0;
            var i: usize = @intFromFloat(@ceil(l / 40));
            while (i <= 200) : (i += 1) {
                const f: f32 = @floatFromInt(i * 40);
                if (f >= r) break;
                const w = @min((f - l) / (c - l), (r - f) / (r - c));
                sum += w * @reduce(.Add, freq[i] * freq[i]);
            }
            out[t * 128 + b] = 1 + 0.25 * @log10(@max(1e-12, sum * 2 / (r - l)));
        }
    }
}

var audio: [1280]f32 = @splat(0);
var envelope: [1280]f32 = @splat(0);
var skip: usize = 480;

// Each new row makes one hop final. Finish drains the centre of the tail.
export fn synthesize(rows: [*]const f32, count: usize, first: bool, finish: bool, out: [*]f32) usize {
    Wave.init();
    if (first) {
        @memset(&audio, 0);
        @memset(&envelope, 0);
        skip = 480;
    }
    var freq: [1280]Complex = undefined;
    var time: [1280]Complex = undefined;
    var written: usize = 0;
    for (0..count + @as(usize, @intFromBool(finish))) |t| {
        if (t < count) {
            const row = rows + t * 1282;
            for (0..641) |i| {
                const mag = @exp(row[i]) / 1280;
                const phase = row[641 + i];
                // Inverse of a real spectrum via the forward FFT of its conjugate.
                freq[i] = .{ mag * @cos(phase), -mag * @sin(phase) };
                if (i > 0 and i < 640) freq[1280 - i] = .{ freq[i][0], -freq[i][1] };
            }
            Wave.fft(1280, &freq, &time);
            for (Wave.window, 0..) |w, i| {
                audio[i] += time[i][0] * w;
                envelope[i] += w * w;
            }
        }
        const hop: usize = if (t == count) 480 else 320;
        for (@min(hop, skip)..hop) |i| {
            out[written] = audio[i] / @max(1e-9, envelope[i]);
            written += 1;
        }
        skip -|= hop;
        for ([_]*[1280]f32{ &audio, &envelope }) |buf| {
            std.mem.copyForwards(f32, buf[0..960], buf[320..]);
            @memset(buf[960..], 0);
        }
    }
    return written;
}
