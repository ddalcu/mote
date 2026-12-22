#!/usr/bin/env python3
"""Generate TurboQuant codebook headers and check them against the historical 4-bit table.

The rotated coordinates of a random unit vector in R^d are what the codebook quantizes.
Two candidate distributions for d=256:
  * Gaussian N(0, 1/d)          -- the TurboQuant paper's assumption, closed-form centroids;
  * sphere coordinate (1-x^2)^((d-3)/2)  -- the exact law of one coordinate of a random unit
    vector, numerically integrated.
Lloyd-Max (scalar centroid condition) is run under each; the one that reproduces the original
16-level table (and its 3.6748e-05 per-coordinate MSE) is the method the kernel's codebook
was built with. That 4-bit width is no longer offered (see docs/turboquant-kv.md); the same
sphere method generates the 6- and 8-bit tables the engine ships.

Usage: tests/tq_codebook_gen.py            # verify + report
       tests/tq_codebook_gen.py --emit 64  # write kernels/tq_levels64.h for 6-bit
"""
import math
import sys

import numpy as np

HD = 256
SIGMA = 1.0 / math.sqrt(HD)  # 0.0625: std of one coordinate of a random unit vector

# The original 4-bit table (that width is no longer shipped; this constant verifies the
# sphere method the 6- and 8-bit tables are generated with).
SHIPPED_4 = np.array([
    -0.169386112, -0.128560442, -0.100669537, -0.078222395,
    -0.058708768, -0.040931168, -0.024189496, -0.008004484,
     0.008004484,  0.024189496,  0.040931168,  0.058708768,
     0.078222395,  0.100669537,  0.128560442,  0.169386112,
])


def gauss_lloyd(n, sigma=SIGMA, iters=2000, tol=1e-13):
    """Lloyd-Max levels for N(0, sigma^2): centroids of N cells, mid boundaries."""
    # init: uniform in [-3.2 sigma, 3.2 sigma]
    lev = np.linspace(-3.2 * sigma, 3.2 * sigma, n)
    sq2 = math.sqrt(2.0)

    def phi(z):  # standard normal pdf at z = x/sigma
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    def bigphi(z):  # P(Z > z), stable in the tail
        return 0.5 * math.erfc(z / sq2)

    def cdf(z):
        return 0.5 * math.erfc(-z / sq2)

    for _ in range(iters):
        b = 0.5 * (lev[:-1] + lev[1:]) / sigma  # boundaries in sigma units
        new = np.empty(n)
        # outermost cells are half-infinite
        z0 = b[0]
        new[0] = -sigma * phi(z0) / cdf(z0)
        zN = b[-1]
        new[-1] = sigma * phi(zN) / bigphi(zN)
        for i in range(1, n - 1):
            zl, zr = b[i - 1], b[i]
            mass = cdf(zr) - cdf(zl)
            new[i] = sigma * (phi(zl) - phi(zr)) / mass
        if np.max(np.abs(new - lev)) < tol:
            lev = new
            break
        lev = new
    return lev


def sphere_density(x, d=HD):
    """Unnormalized density of one coordinate of a random unit vector in R^d."""
    return np.clip(1.0 - x * x, 0.0, None) ** ((d - 3) / 2.0)


def sphere_lloyd(n, d=HD, iters=500, tol=1e-13):
    """Lloyd-Max levels for the sphere-coordinate density, numerically integrated."""
    grid = np.linspace(-1.0, 1.0, 1 << 18)
    dens = sphere_density(grid, d)
    dens /= np.trapezoid(dens, grid)
    # cell CDF via cumulative trapezoid
    cdf_grid = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))])

    def cell_mass(a, b):  # P(a <= x <= b)
        ia = np.searchsorted(grid, a)
        ib = np.searchsorted(grid, b)
        return cdf_grid[ib] - cdf_grid[ia]

    def cell_centroid(a, b):  # E[x | a <= x <= b]
        ia = max(np.searchsorted(grid, a) - 1, 0)
        ib = min(np.searchsorted(grid, b) + 1, len(grid) - 1)
        g = grid[ia:ib + 1]
        w = sphere_density(g, d)
        m = np.trapezoid(w * g, g) / max(np.trapezoid(w, g), 1e-300)
        return float(m)

    lev = np.linspace(-0.2, 0.2, n)
    for _ in range(iters):
        b = 0.5 * (lev[:-1] + lev[1:])
        new = np.empty(n)
        new[0] = cell_centroid(-1.0, b[0])
        new[-1] = cell_centroid(b[-1], 1.0)
        for i in range(1, n - 1):
            new[i] = cell_centroid(b[i - 1], b[i])
        if np.max(np.abs(new - lev)) < tol:
            lev = new
            break
        lev = new
    return lev


def mse_per_coord(lev, kind, sigma=SIGMA, d=HD):
    """Theoretical per-coordinate MSE of the quantizer under `kind`."""
    b = np.concatenate([[-np.inf], 0.5 * (lev[:-1] + lev[1:]), [np.inf]])
    if kind == "gauss":
        # E[(x - l_i)^2 | cell] * P(cell), closed form for a Gaussian
        sq2 = math.sqrt(2.0)
        total = 0.0
        for i in range(len(lev)):
            a, bb = b[i] / sigma, b[i + 1] / sigma
            pa = 0.5 * math.erfc(-a / sq2)
            pb = 0.5 * math.erfc(-bb / sq2)
            mass = pb - pa
            # E[x^2 | a<=x<=b] for a standard normal truncated to [a, b] (sigma units).
            # x*phi(x) -> 0 at +-inf, so the edge terms drop when the phi is cut off.
            phi_a = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi) if -30 < a < 30 else 0.0
            phi_b = math.exp(-0.5 * bb * bb) / math.sqrt(2.0 * math.pi) if -30 < bb < 30 else 0.0
            term_a = a * phi_a if phi_a > 0.0 else 0.0
            term_b = bb * phi_b if phi_b > 0.0 else 0.0
            ex2 = 1.0 + (term_a - term_b) / mass
            # E[(x - centroid)^2] = ex2 - centroid^2, centroid = (phi(a) - phi(b)) / mass
            mu = (phi_a - phi_b) / mass
            var = ex2 - mu * mu
            total += mass * sigma * sigma * var
        return total
    else:
        grid = np.linspace(-1.0, 1.0, 1 << 18)
        dens = sphere_density(grid)
        norm = np.trapezoid(dens, grid)  # the unnormalized density's total mass
        dens /= norm
        total = 0.0
        for i in range(len(lev)):
            a, bb = max(b[i], -1.0), min(b[i + 1], 1.0)
            ia = np.searchsorted(grid, a)
            ib = np.searchsorted(grid, bb)
            g = grid[ia:ib]
            w = sphere_density(g) / norm
            err = np.trapezoid(w * (g - lev[i]) ** 2, g)
            total += err
        return float(total)


def emit_header(n, lev, path, kind="sphere"):
    lines = [
        "// GENERATED by tests/tq_codebook_gen.py -- do not edit by hand.",
        f"// {n}-level Lloyd-Max codebook for the rotated coordinates of a random unit",
        f"// vector in R^{HD} ({kind} distribution; sigma = {SIGMA:.6f}).",
        f"// Per-coordinate MSE {mse_per_coord(lev, kind):.6e}, vector MSE "
        f"{mse_per_coord(lev, kind) * HD:.6e}.",
        "#pragma once",
        "",
    ]
    for i, v in enumerate(lev):
        lines.append(f"#define TQ_LEVELS_{n}_LOCAL_{i} {v:.9f}f")
    lines.append("")
    lines.append(f"// Level lookup by index (0..{n - 1}).")
    lines.append(f"static inline float tq_level{n}(uint i) {{")
    lines.append("    switch (i) {")
    for i in range(n):
        lines.append(f"        case {i}: return TQ_LEVELS_{n}_LOCAL_{i};")
    lines.append("        default: return 0.0f;")
    lines.append("    }")
    lines.append("}")
    lines.append("")
    lines.append(f"// Nearest-level quantization against the {n}-level table.")
    lines.append(f"static inline uchar tq_lq{n}(float x) {{")
    lines.append(f"    if (x <= tq_level{n}(0)) return 0;")
    lines.append(f"    if (x >= tq_level{n}({n - 1})) return {n - 1};")
    lines.append("    uint lo = 0, hi = " + str(n) + ";")
    lines.append("    while (hi - lo > 1) {")
    lines.append("        const uint mid = (lo + hi) >> 1;")
    lines.append(f"        const float boundary = 0.5f * (tq_level{n}(mid) + tq_level{n}(mid - 1));")
    lines.append("        if (x < boundary) hi = mid; else lo = mid;")
    lines.append("    }")
    lines.append(f"    const float dlo = x - tq_level{n}(lo);")
    lines.append(f"    const float dhi = tq_level{n}(hi) - x;")
    lines.append("    return (dhi < dlo) ? hi : lo;")
    lines.append("}")
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    emit = None
    if len(sys.argv) >= 3 and sys.argv[1] == "--emit":
        emit = int(sys.argv[2])

    g16 = gauss_lloyd(16)
    s16 = sphere_lloyd(16)
    err_g = float(np.max(np.abs(g16 - SHIPPED_4)))
    err_s = float(np.max(np.abs(s16 - SHIPPED_4)))
    print(f"shipped 4-bit table reproduced:")
    print(f"  gaussian  N(0,1/{HD}): max level err {err_g:.2e}  per-coord MSE {mse_per_coord(g16, 'gauss'):.6e}")
    print(f"  sphere    (1-x^2)^126.5: max level err {err_s:.2e}  per-coord MSE {mse_per_coord(s16, 'sphere'):.6e}")
    print(f"  shipped target per-coord MSE 3.6748e-05, vector 9.4e-03")

    kind = "gauss" if err_g < err_s else "sphere"
    print(f"  -> method: {kind}")

    if emit is not None:
        lev = gauss_lloyd(emit) if kind == "gauss" else sphere_lloyd(emit)
        m = mse_per_coord(lev, kind)
        path = f"kernels/tq_levels{emit}.h"
        emit_header(emit, lev, path, kind)
        print(f"wrote {path}: {emit} levels ({kind}), per-coord MSE {m:.4e}, vector MSE {m * HD:.4e}")
        # sanity: monotone, symmetric-ish, sane range
        assert np.all(np.diff(lev) > 0), "levels not monotone"
        print(f"  level range [{lev[0]:.4f}, {lev[-1]:.4f}], steps min/max "
              f"{np.diff(lev).min():.2e}/{np.diff(lev).max():.2e}")


if __name__ == "__main__":
    main()