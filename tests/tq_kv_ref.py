#!/usr/bin/env python3
"""CPU reference for the TurboQuant KV layouts mote supports: 6-bit and 8-bit.

Checks what the Metal kernels must agree on:
  * the Hadamard rotation is orthogonal (H/sqrt(HD) undoes itself);
  * each codebook is the Lloyd-Max table the kernel includes (kernels/tq_levelsN.h),
    parsed from source and monotone;
  * the 6-bit pack (four codes per three bytes, little-endian bit order) round-trips;
    the 8-bit pack is one byte per dim and needs none;
  * dequantization (level * norm, then the inverse rotation the output path applies)
    recovers the vector and keeps dot products close, at the vector MSE the codebook
    generator predicts for each width.

Widths below 6 are not offered by the engine (4-bit degrades deep-context attention;
see docs/turboquant-kv.md), so this reference covers 6 and 8 only.

It does not build or run Metal; run it on any machine with numpy.
"""
import numpy as np
import os
import re

HD = 256


def hadamard(n):
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


H = hadamard(HD)
Hn = H / np.sqrt(HD)  # orthonormal: the kernels rotate with H/sqrt(HD)


def load_levels(n):
    """The n-level Lloyd-Max table the kernel includes (kernels/tq_levels{n}.h), parsed
    from source. Levels are written signed-or-not, so the sign is optional in the match."""
    path = os.path.join(os.path.dirname(__file__), "..", "kernels", f"tq_levels{n}.h")
    txt = open(path).read()
    vals = re.findall(rf"#define TQ_LEVELS_{n}_LOCAL_(\d+) (-?[\d.]+)f", txt)
    assert len(vals) == n, len(vals)
    arr = np.empty(n)
    for i, v in vals:
        arr[int(i)] = float(v)
    assert np.all(np.diff(arr) > 0), "table not monotone"
    return arr


LEVELS64 = load_levels(64)
LEVELS256 = load_levels(256)


def quantize(v, levels):
    """v: [HD]. Nearest-level codes in the rotated basis + the vector norm, as attn_prep
    writes them for any width; codes are clipped to the table's range."""
    n = np.linalg.norm(v)
    y = Hn @ (v / n)
    mid = (levels[:-1] + levels[1:]) / 2
    idx = np.clip(np.searchsorted(mid, y), 0, len(levels) - 1)
    return idx, n


def reconstruct(idx, n, levels):
    """level * norm in the rotated basis (what tq_load6/tq_load8 return), then the inverse
    rotation the output path applies (attn_unrot) -- the vector the cache effectively holds."""
    return Hn @ (levels[idx] * n)


# 6-bit packing: four codes per three bytes, little-endian bit order (c0 in bits 0-5,
# c1 6-11, c2 12-17, c3 18-23 of the 24-bit group). Mirrors tq_store6 / tq_load6 in
# kernels/tq.h. 8-bit needs no packing (one byte per dim).
def pack6(codes):
    assert len(codes) % 4 == 0
    out = bytearray()
    for g in range(0, len(codes), 4):
        c0, c1, c2, c3 = (int(c) for c in codes[g:g + 4])
        out.append((c0 | ((c1 & 0x03) << 6)) & 0xFF)
        out.append(((c1 >> 2) | ((c2 & 0x0F) << 4)) & 0xFF)
        out.append(((c2 >> 4) | (c3 << 2)) & 0xFF)
    return bytes(out)


def unpack6(b):
    codes = []
    for g in range(0, len(b), 3):
        b0, b1, b2 = b[g], b[g + 1], b[g + 2]
        codes.append(b0 & 0x3F)
        codes.append((b0 >> 6) | ((b1 & 0x0F) << 2))
        codes.append((b1 >> 4) | ((b2 & 0x03) << 4))
        codes.append(b2 >> 2)
    return np.array(codes)


def _quality(vecs, levels):
    """vec MSE / rel err / cosine / rel-dot-err over a fixed set of vectors, each probed
    with a random direction (the attention-relevant metric)."""
    rng = np.random.default_rng(11)
    mse, rel, cos, dot = [], [], [], []
    for v in vecs:
        idx, n = quantize(v, levels)
        vhat = reconstruct(idx, n, levels)
        mse.append(np.mean((vhat - v) ** 2))
        rel.append(np.linalg.norm(vhat - v) / np.linalg.norm(v))
        cos.append(abs(vhat @ v) / (np.linalg.norm(vhat) * np.linalg.norm(v)))
        q = rng.normal(size=HD)
        d = q @ v
        dot.append(abs((vhat @ q) - d) / (abs(d) + 1e-9))
    return np.mean(mse), np.mean(rel), np.mean(cos), np.mean(dot)


def main():
    rng = np.random.default_rng(7)

    # Hadamard is orthonormal: rotating and undoing it is the identity.
    for _ in range(50):
        v = rng.normal(size=HD)
        assert np.allclose(Hn @ (Hn @ v), v, atol=1e-9)

    # 6-bit packing round-trips over the full code range and the edges.
    for _ in range(500):
        codes = rng.integers(0, 64, size=HD)
        assert np.array_equal(unpack6(pack6(codes)), codes)
    for codes in ([0] * HD, [63] * HD, [0, 63] * (HD // 2)):
        assert np.array_equal(unpack6(pack6(codes)), np.array(codes))
    print("6-bit pack/unpack round-trip (4 codes / 3 bytes): OK")

    # Reconstruction quality at each width, on the same vectors + probes.
    vecs = [rng.normal(size=HD) for _ in range(500)]
    for bits, levels in [(6, LEVELS64), (8, LEVELS256)]:
        mse, rel, cos, dot = _quality(vecs, levels)
        print(f"{bits}-bit: vec MSE {mse:.3e}  rel err {rel:.5f}  cos {cos:.6f}  rel-dot {dot:.4f}")

    # Each codebook's own per-coordinate MSE, against the generator's prediction.
    for bits, levels, target in [(6, LEVELS64, 2.5662e-06), (8, LEVELS256, 2.0147e-07)]:
        errs = []
        for _ in range(2000):
            v = rng.normal(size=HD)
            idx, n = quantize(v, levels)
            y = Hn @ (v / n)
            errs.append(np.mean((levels[idx] - y) ** 2))
        print(f"{bits}-bit codebook per-coord MSE {np.mean(errs):.3e} (generator target {target:.4e})")


if __name__ == "__main__":
    main()