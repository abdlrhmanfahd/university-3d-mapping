#!/usr/bin/env python3
"""Generate the tileable PBR texture library in assets/textures/ (albedo + roughness + normal).

All textures are procedurally authored (no third-party downloads, no licence ambiguity) and perfectly
tileable: every noise field is built in the frequency domain on a periodic grid. Run once (or whenever you
change a look):

    python assets/make_textures.py            # 1024 px
    python assets/make_textures.py --size 2048

Outputs  <name>_albedo.png, <name>_rough.png, <name>_normal.png (OpenGL convention, +Y up) for:
    asphalt, asphalt_parking, curb_saudi (black/yellow), pavers, facade_kau, facade_glass, plaster_wall,
    concrete, palm_bark, palm_leaf (RGBA cutout), shrub_leaf (RGBA cutout), metal_galv, shade_fabric
"""

import argparse
import os
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")


# ----------------------------------------------------------------------------------------- noise utils

def fbm(size, rng, octaves=6, base=4, persistence=0.55, aniso=(1.0, 1.0)):
    """Periodic fractal noise in [0,1] via spectral synthesis (tileable by construction)."""
    out = np.zeros((size, size), np.float64)
    amp, tot = 1.0, 0.0
    fy = np.fft.fftfreq(size)[:, None] * size / aniso[1]
    fx = np.fft.fftfreq(size)[None, :] * size / aniso[0]
    r = np.sqrt(fx ** 2 + fy ** 2)
    for o in range(octaves):
        f0 = base * (2 ** o)
        band = np.exp(-((r - f0) ** 2) / (2 * (0.5 * f0) ** 2))
        ph = np.fft.fft2(rng.standard_normal((size, size)))
        layer = np.real(np.fft.ifft2(ph * band))
        layer /= np.abs(layer).max() + 1e-9
        out += amp * layer
        tot += amp
        amp *= persistence
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-9)


def cells(size, rng, n):
    """Periodic Worley distance field (stones / aggregate)."""
    from scipy.spatial import cKDTree

    pts = rng.random((n, 2)) * size
    tiled = np.vstack([pts + [ox * size, oy * size] for ox in (-1, 0, 1) for oy in (-1, 0, 1)])
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d, _ = cKDTree(tiled).query(np.column_stack([xx.ravel(), yy.ravel()]), k=1, workers=-1)
    d = d.reshape(size, size)
    return d / d.max()


def normal_from_height(h, strength=4.0):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    nx, ny, nz = -gx * strength, gy * strength, np.ones_like(h)
    n = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    rgb = np.stack([nx / n, ny / n, nz / n], -1) * 0.5 + 0.5
    return (rgb * 255).astype(np.uint8)


def save(name, albedo, rough, height, nstrength=4.0):
    os.makedirs(OUT, exist_ok=True)
    a = np.clip(albedo, 0, 1)
    mode = "RGBA" if a.shape[-1] == 4 else "RGB"
    Image.fromarray((a * 255).astype(np.uint8), mode).save(os.path.join(OUT, f"{name}_albedo.png"), optimize=True)
    Image.fromarray((np.clip(rough, 0, 1) * 255).astype(np.uint8), "L").save(os.path.join(OUT, f"{name}_rough.png"), optimize=True)
    Image.fromarray(normal_from_height(height, nstrength), "RGB").save(os.path.join(OUT, f"{name}_normal.png"), optimize=True)
    print("  wrote", name)


def lerp(a, b, t):
    return a + (b - a) * t[..., None]


# ----------------------------------------------------------------------------------------- materials

def asphalt(S, rng, parking=False):
    n1, n2 = fbm(S, rng, 6, 3), fbm(S, rng, 4, 48)
    agg = cells(S, rng, 900 if S <= 1024 else 2400)
    stones = (agg < 0.035).astype(np.float64)
    base = np.array([0.105, 0.105, 0.11]) if not parking else np.array([0.20, 0.195, 0.19])
    lite = np.array([0.30, 0.29, 0.28]) if not parking else np.array([0.40, 0.385, 0.37])
    t = 0.35 * n1 + 0.45 * n2 + 0.5 * stones * rng.random()
    alb = lerp(np.broadcast_to(base, (S, S, 3)), np.broadcast_to(lite, (S, S, 3)), np.clip(t, 0, 1))
    # oil/tyre staining blotches
    stain = fbm(S, rng, 3, 2) ** 3
    alb *= (1.0 - 0.35 * stain)[..., None]
    rough = 0.82 + 0.12 * n2 - 0.25 * stain
    height = 0.6 * n2 + 0.8 * (1 - np.clip(agg / 0.04, 0, 1))
    return alb, rough, height


def curb_saudi(S, rng):
    """Painted curb: alternating black / yellow 1 m blocks along U (texture spans 2 m along U)."""
    u = np.linspace(0, 1, S, endpoint=False)[None, :].repeat(S, 0)
    stripe = (u < 0.5)
    yellow, black = np.array([0.80, 0.62, 0.08]), np.array([0.035, 0.035, 0.035])
    alb = np.where(stripe[..., None], yellow, black).astype(np.float64)
    n = fbm(S, rng, 5, 6)
    wear = fbm(S, rng, 4, 10) > 0.72
    conc = np.array([0.52, 0.50, 0.46])
    alb = np.where(wear[..., None], lerp(alb, np.broadcast_to(conc, alb.shape), 0.7 * np.ones((S, S))), alb)
    alb *= (0.85 + 0.25 * n)[..., None]
    joint = (np.abs((u * 2) % 1.0) < 0.006) | (np.abs((u * 2) % 1.0) > 0.994)
    alb[joint] *= 0.4
    return alb, 0.55 + 0.3 * n, n * 0.5 - joint * 0.6


def pavers(S, rng):
    """Interlocking concrete pavers (running bond, 20x10 cm, 2 m per tile) in KAU grey/terracotta."""
    yy, xx = np.mgrid[0:S, 0:S] / S * 2.0  # metres
    row = np.floor(yy / 0.1).astype(int)
    xo = xx + (row % 2) * 0.1
    col = np.floor(xo / 0.2).astype(int)
    fx, fy = (xo % 0.2) / 0.2, (yy % 0.1) / 0.1
    gap = (fx < 0.03) | (fx > 0.97) | (fy < 0.06) | (fy > 0.94)
    hash_ = ((col * 73856093) ^ (row * 19349663)) % 1000 / 1000.0
    palette = np.array([[0.62, 0.60, 0.57], [0.55, 0.53, 0.50], [0.66, 0.43, 0.34], [0.58, 0.56, 0.52]])
    pick = (hash_ * 4).astype(int) % 4
    pick = np.where((row % 10 == 0), 2, np.where(pick == 2, 0, pick))  # terracotta accent bands
    alb = palette[pick]
    n = fbm(S, rng, 5, 8)
    alb = alb * (0.82 + 0.3 * n)[..., None] * (0.92 + 0.16 * hash_)[..., None]
    alb[gap] = [0.28, 0.27, 0.25]
    edge = np.minimum(np.minimum(fx, 1 - fx) / 0.06, np.minimum(fy, 1 - fy) / 0.12)
    h = np.clip(edge, 0, 1) * 0.8 + 0.2 * n
    return alb, 0.72 + 0.18 * n, h


def facade_parking(S, rng):
    """Open-deck car-park facade (KAU street parking structures), one tile = 3.6 m wide x 3.2 m (one deck):
    light neutral plaster spandrel band (bottom 45%), long dark horizontal opening above it with a thin
    steel guard rail, slim column every tile. Kept near-neutral so the measured camera colour can tint it."""
    v, u = np.mgrid[0:S, 0:S] / S
    v = 1.0 - v
    n = fbm(S, rng, 6, 4)
    alb = np.broadcast_to(np.array([0.86, 0.84, 0.80]), (S, S, 3)) * (0.9 + 0.14 * n)[..., None]
    alb = alb.copy()
    h = 0.5 + 0.08 * n
    rough = 0.82 + 0.08 * n
    opening = (v > 0.45) & (v < 0.93) & (u > 0.07) & (u < 0.93)
    depth = np.clip((v - 0.45) / 0.48, 0, 1)
    alb[opening] = np.stack([0.05 + 0.05 * depth[opening]] * 3, -1) + 0.02 * n[opening][:, None]
    rough[opening] = 0.9
    h[opening] -= 0.45
    rail = opening & ((np.abs(v - 0.62) < 0.006) | (np.abs(v - 0.55) < 0.004))
    alb[rail] = [0.45, 0.45, 0.46]
    h[rail] += 0.3
    drip = (v > 0.42) & (v < 0.45)
    alb[drip] *= 0.8
    stain = (v < 0.45) & (fbm(S, rng, 5, 8, aniso=(1.0, 4.0)) > 0.72)
    alb[stain] *= 0.9
    return alb, rough, h


def facade_kau(S, rng):
    """Sand-stone plaster facade, one tile = 3.6 m wide x 3.6 m (one storey, one bay):
    recessed vertical window with a dark-bronze frame, stone sill, horizontal floor band and
    a vertical-fin mashrabiya-style screen motif either side (typical KAU / Jeddah campus architecture)."""
    v, u = np.mgrid[0:S, 0:S] / S  # v up (row 0 = top), convert later
    v = 1.0 - v
    n = fbm(S, rng, 6, 4)
    stone = np.array([0.80, 0.70, 0.55])
    alb = np.broadcast_to(stone, (S, S, 3)) * (0.86 + 0.22 * n)[..., None]
    alb = alb.copy()
    h = 0.5 + 0.1 * n
    rough = 0.78 + 0.1 * n
    # stone block joints (60 x 30 cm)
    bj = ((v * 12) % 1.0 < 0.02) | ((((u * 6) + 0.5 * (np.floor(v * 12) % 2)) % 1.0) < 0.012)
    alb[bj] *= 0.82
    h = h - 0.15 * bj
    # floor band
    band = v < 0.10
    alb[band] = np.array([0.88, 0.80, 0.66]) * (0.9 + 0.15 * n[band])[..., None]
    h[band] += 0.2
    # window opening
    win = (u > 0.30) & (u < 0.70) & (v > 0.20) & (v < 0.88)
    frame = win & ~((u > 0.32) & (u < 0.68) & (v > 0.22) & (v < 0.86))
    mull = win & ((np.abs(u - 0.5) < 0.008) | (np.abs(v - 0.62) < 0.008))
    glass = win & ~frame & ~mull
    sky_ref = np.clip(0.25 + 0.5 * v, 0, 1)
    alb[glass] = np.stack([0.10 + 0.10 * sky_ref[glass], 0.15 + 0.12 * sky_ref[glass], 0.20 + 0.15 * sky_ref[glass]], -1)
    alb[frame | mull] = [0.17, 0.13, 0.10]
    rough[glass] = 0.06
    rough[frame | mull] = 0.35
    h[win] -= 0.35
    # sill
    sill = (u > 0.28) & (u < 0.72) & (v > 0.17) & (v < 0.20)
    alb[sill] = [0.90, 0.84, 0.72]
    h[sill] += 0.3
    # mashrabiya fins
    fins = ((u < 0.24) | (u > 0.76)) & (v > 0.22) & (v < 0.86) & (((u * 40) % 1.0) < 0.35)
    alb[fins] = alb[fins] * 0.75
    h[fins] += 0.25
    return alb, rough, h


def facade_glass(S, rng):
    v, u = np.mgrid[0:S, 0:S] / S
    v = 1.0 - v
    n = fbm(S, rng, 4, 3)
    alb = np.stack([0.10 + 0.08 * v, 0.16 + 0.10 * v, 0.22 + 0.12 * v], -1) * (0.9 + 0.2 * n)[..., None]
    grid = ((u * 3) % 1.0 < 0.02) | ((v * 2) % 1.0 < 0.03)
    alb[grid] = [0.55, 0.55, 0.56]
    rough = np.where(grid, 0.35, 0.05)
    return alb, rough, -0.3 * grid.astype(float)


def plaster_wall(S, rng):
    """Boundary block wall: sand plaster, coping band at top 8% of V, expansion joints every 3 m (tile=3 m)."""
    v, u = np.mgrid[0:S, 0:S] / S
    v = 1.0 - v
    n, n2 = fbm(S, rng, 6, 5), fbm(S, rng, 4, 40)
    alb = np.broadcast_to(np.array([0.78, 0.71, 0.60]), (S, S, 3)) * (0.85 + 0.2 * n + 0.08 * n2)[..., None]
    alb = alb.copy()
    dirt = np.clip((0.25 - v) * 4, 0, 1) * (0.5 + 0.5 * n)
    alb *= (1 - 0.35 * dirt)[..., None]
    joint = (u < 0.004) | (u > 0.996)
    alb[joint] *= 0.6
    cap = v > 0.92
    alb[cap] = [0.86, 0.82, 0.74]
    return alb, 0.85 + 0.1 * n2, 0.4 * n2 + 0.3 * cap - 0.4 * joint


def concrete(S, rng):
    n, n2 = fbm(S, rng, 6, 3), fbm(S, rng, 4, 64)
    pores = cells(S, rng, 1400 if S <= 1024 else 3500) < 0.012
    alb = np.broadcast_to(np.array([0.62, 0.61, 0.58]), (S, S, 3)) * (0.82 + 0.25 * n + 0.08 * n2)[..., None]
    alb = alb.copy()
    alb[pores] *= 0.6
    return alb, 0.8 + 0.12 * n2, 0.5 * n2 - 0.6 * pores


def palm_bark(S, rng):
    """Date-palm trunk: diamond leaf-base scars, U around, V along trunk (tile = 0.6 m of trunk)."""
    v, u = np.mgrid[0:S, 0:S] / S
    a = (u * 8 + v * 4) % 1.0
    b = (u * 8 - v * 4) % 1.0
    diamond = np.minimum(np.minimum(a, 1 - a), np.minimum(b, 1 - b))
    n = fbm(S, rng, 5, 6)
    h = np.clip(diamond * 4, 0, 1) * 0.8 + 0.25 * n
    dark, light = np.array([0.22, 0.16, 0.10]), np.array([0.55, 0.44, 0.31])
    alb = lerp(np.broadcast_to(dark, (S, S, 3)), np.broadcast_to(light, (S, S, 3)), np.clip(h, 0, 1))
    return alb, 0.9 - 0.1 * n, h


def leaf_card(S, rng, kind="palm"):
    """RGBA cutout card. palm: pinnate frond (rachis along V, leaflets angled out). shrub: dense leaf clump."""
    alpha = np.zeros((S, S))
    col = np.zeros((S, S, 3))
    yy, xx = np.mgrid[0:S, 0:S] / S
    if kind == "palm":
        rach = np.abs(xx - 0.5) < 0.012
        alpha[rach] = 1
        col[rach] = [0.45, 0.42, 0.22]
        n_leaf = 40
        for k in range(n_leaf):
            t = (k + 0.5) / n_leaf
            y0 = 0.04 + 0.92 * t
            L = 0.46 * np.sin(np.pi * (0.15 + 0.8 * t)) + 0.04
            for side in (-1, 1):
                ang = np.radians(34)
                dx = (xx - 0.5) * side
                along = dx * np.cos(ang) + (yy - y0) * np.sin(ang)
                across = -dx * np.sin(ang) + (yy - y0) * np.cos(ang)
                width = 0.0105 * np.sin(np.pi * np.clip(along / max(L, 1e-3), 0, 1))
                m = (along > 0) & (along < L) & (np.abs(across) < width)
                alpha[m] = 1
                shade = 0.75 + 0.25 * np.clip(along[m] / L, 0, 1)
                col[m] = np.array([0.13, 0.25, 0.07])[None, :] * shade[:, None] + rng.normal(0, 0.015, 3)
    else:
        for _ in range(900):
            cx, cy = rng.random(2)
            r = 0.02 + 0.03 * rng.random()
            ang = rng.random() * np.pi
            dx, dy = xx - cx, yy - cy
            a_ = dx * np.cos(ang) + dy * np.sin(ang)
            b_ = -dx * np.sin(ang) + dy * np.cos(ang)
            m = (a_ / r) ** 2 + (b_ / (0.45 * r)) ** 2 < 1
            m &= (xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.22
            alpha[m] = 1
            col[m] = np.array([0.16, 0.30, 0.10]) * (0.7 + 0.6 * rng.random())
    n = fbm(S, rng, 4, 8)
    col *= (0.85 + 0.3 * n)[..., None]
    alb = np.concatenate([col, alpha[..., None]], -1)
    return alb, 0.6 + 0.2 * n, alpha * 0.5 + 0.2 * n


def metal_galv(S, rng):
    n, n2 = fbm(S, rng, 5, 4, aniso=(1, 6)), fbm(S, rng, 4, 30)
    alb = np.broadcast_to(np.array([0.62, 0.64, 0.66]), (S, S, 3)) * (0.85 + 0.2 * n + 0.08 * n2)[..., None]
    return alb.copy(), 0.38 + 0.25 * n, 0.2 * n2


def shade_fabric(S, rng):
    v, u = np.mgrid[0:S, 0:S] / S
    weave = (np.sin(u * S * 0.8) * np.sin(v * S * 0.8)) * 0.5 + 0.5
    n = fbm(S, rng, 4, 4)
    alb = np.broadcast_to(np.array([0.90, 0.88, 0.82]), (S, S, 3)) * (0.88 + 0.1 * n + 0.04 * weave)[..., None]
    return alb.copy(), 0.85 + 0.05 * weave, 0.3 * weave


def sand(S, rng):
    n, n2 = fbm(S, rng, 6, 3), fbm(S, rng, 4, 80)
    peb = cells(S, rng, 600) < 0.02
    alb = lerp(np.broadcast_to(np.array([0.66, 0.55, 0.40]), (S, S, 3)),
               np.broadcast_to(np.array([0.80, 0.70, 0.54]), (S, S, 3)), 0.6 * n + 0.4 * n2)
    alb[peb] *= 0.7
    return alb, 0.9 + 0.05 * n2, 0.6 * n + 0.3 * n2 + 0.5 * peb


def marking_paint(S, rng):
    n = fbm(S, rng, 5, 20)
    wear = fbm(S, rng, 4, 6)
    alb = np.broadcast_to(np.array([0.92, 0.92, 0.90]), (S, S, 3)) * (0.75 + 0.25 * n)[..., None]
    alb = alb.copy()
    alb[wear > 0.78] *= 0.55
    return alb, 0.55 + 0.2 * n, 0.2 * n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    S = a.size
    rng = np.random.default_rng(a.seed)
    print(f"Generating {S}px PBR library -> {OUT}")
    save("asphalt", *asphalt(S, rng), nstrength=6)
    save("asphalt_parking", *asphalt(S, rng, parking=True), nstrength=5)
    save("curb_saudi", *curb_saudi(S, rng), nstrength=3)
    save("pavers", *pavers(S, rng), nstrength=5)
    save("facade_kau", *facade_kau(S, rng), nstrength=6)
    save("facade_parking", *facade_parking(S, rng), nstrength=6)
    save("facade_glass", *facade_glass(S, rng), nstrength=3)
    save("plaster_wall", *plaster_wall(S, rng), nstrength=4)
    save("concrete", *concrete(S, rng), nstrength=4)
    save("palm_bark", *palm_bark(S, rng), nstrength=8)
    save("palm_leaf", *leaf_card(S, rng, "palm"), nstrength=2)
    save("shrub_leaf", *leaf_card(S // 2, rng, "shrub"), nstrength=2)
    save("metal_galv", *metal_galv(S // 2, rng), nstrength=2)
    save("shade_fabric", *shade_fabric(S // 2, rng), nstrength=2)
    save("sand", *sand(S, rng), nstrength=5)
    save("marking_paint", *marking_paint(S // 2, rng), nstrength=1)


if __name__ == "__main__":
    main()
