"""Stage 4 (game mode): LiDAR -> semantic *scene layout* for a game-ready CARLA map.

Instead of extruding every occupied grid cell into a box (the old "Minecraft" look), we describe the street
as a small set of clean, parametric elements that the Blender builder turns into proper game geometry and
instanced assets:

  road        : smoothed centre-line + per-station left/right edge offsets measured from LiDAR road returns
  sidewalks   : curb + paved strip along both road edges
  terrain     : DTM grid (ground beyond the sidewalks)
  objects     : clusters of above-ground points classified as
                  tree      -> palm-tree asset instance (height/canopy scaled)
                  pole      -> street-light asset instance
                  barrier   -> Jersey-barrier asset instances laid along its axis
                  wall      -> boundary wall polyline (extruded, plastered block wall)
                  canopy    -> car-park shade structure (posts + roof at measured height)
                  building  -> simplified footprint polygon, extruded with a facade material
                  overhead  -> pedestrian bridge: deck spanning the road at its measured clearance, with
                               piers only where LiDAR saw columns *outside* the drivable corridor

All units metres, +Z up, road surface at Z~0 (Stage 1 guarantees this).
"""

import json
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from pipeline.io_utils import load_ply, load_trajectory_csv


# ----------------------------------------------------------------------------------------------- helpers

def _resample_polyline(xy, step):
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    keep = np.r_[True, seg > 1e-6]
    xy, s = xy[keep], s[keep]
    n = max(2, int(s[-1] / step) + 1)
    si = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(si, s, xy[:, 0]), np.interp(si, s, xy[:, 1])]), si


def _cut_uturns(xy, max_turn_deg=120.0, window_m=14.0):
    """Keep the longest part of the path without a U-turn: the road model is a single street centre-line.

    A U-turn = heading change > max_turn_deg within window_m of travelled distance (measured on a 1 m
    resampled path, so small steering wiggles never trigger it).
    """
    r, _ = _resample_polyline(xy, 1.0)
    d = np.diff(r, axis=0)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    w = max(2, int(window_m))
    turn = np.zeros(len(h), dtype=bool)
    turn[w:] = np.abs(h[w:] - h[:-w]) > np.radians(max_turn_deg)
    cuts = [0]
    i = 0
    while i < len(turn):
        if turn[i]:
            cuts.append(i - w // 2)
            i += 2 * w
        else:
            i += 1
    cuts.append(len(r) - 1)
    best = max(zip(cuts[:-1], cuts[1:]), key=lambda ab: ab[1] - ab[0])
    return r[max(0, best[0]) : best[1] + 1]


def build_road_model(traj_xyz, road_xyz, dtm_fn, step=2.0, max_half_width=9.0, min_half_width=3.0, width_tolerance=0.6):
    """Smoothed centre-line + measured left/right road edges (offsets along the normal)."""
    xy = _cut_uturns(traj_xyz[:, :2])
    xy, _ = _resample_polyline(xy, 0.5)
    xy[:, 0] = gaussian_filter1d(xy[:, 0], 12, mode="nearest")
    xy[:, 1] = gaussian_filter1d(xy[:, 1], 12, mode="nearest")
    c, s = _resample_polyline(xy, step)
    # Trim residual turn-in/turn-out at the ends (heading change > 12 deg over +-3 stations)
    hd = np.unwrap(np.arctan2(np.gradient(c[:, 1]), np.gradient(c[:, 0])))
    k3 = 3
    bend = np.zeros(len(c), bool)
    bend[k3:-k3] = np.abs(hd[2 * k3:] - hd[:-2 * k3]) > np.radians(12)
    i0, i1 = 0, len(c) - 1
    while i0 < len(c) // 4 and (bend[i0] or i0 < k3):
        i0 += 1
    while i1 > 3 * len(c) // 4 and (bend[i1] or i1 > len(c) - 1 - k3):
        i1 -= 1
    c, s = c[i0 : i1 + 1], s[i0 : i1 + 1] - s[i0]
    tang = np.gradient(c, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]])  # left normal

    # Project road returns onto (station, lateral offset)
    tree = cKDTree(c)
    d, j = tree.query(road_xyz[:, :2], k=1, workers=-1)
    near = d <= max_half_width + 1.0
    rel = road_xyz[near, :2] - c[j[near]]
    lat = np.einsum("ij,ij->i", rel, nrm[j[near]])
    jj = j[near]
    left = np.full(len(c), np.nan)
    right = np.full(len(c), np.nan)
    for k in range(len(c)):
        m = (jj >= k - 2) & (jj <= k + 2)
        if m.sum() < 30:
            continue
        L = lat[m]
        # Road extent = where the lateral occupancy histogram is still dense (robust to parking-lot bleed)
        bins = np.arange(-max_half_width, max_half_width + 0.25, 0.25)
        h, _ = np.histogram(L, bins=bins)
        occ = h >= max(2, 0.15 * np.median(h[h > 0])) if np.any(h > 0) else h > 0
        ctr = len(bins) // 2
        lo = ctr
        while lo > 0 and occ[lo - 1]:
            lo -= 1
        hi = ctr
        while hi < len(occ) - 1 and occ[hi]:
            hi += 1
        right[k] = -bins[lo]
        left[k] = bins[hi]
    for arr in (left, right):
        ok = ~np.isnan(arr)
        if ok.sum() == 0:
            arr[:] = 3.5
        else:
            arr[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), arr[ok])
        arr[:] = np.clip(arr, min_half_width, max_half_width)
        # Campus streets have ~constant width: allow only gentle +-width_tolerance deviation from the robust
        # median, so piers / stair towers / parked cars never carve chicanes into the carriageway.
        med = float(np.median(arr))
        arr[:] = np.clip(ndimage.median_filter(arr, size=15, mode="nearest"), med - width_tolerance, med + width_tolerance)
        arr[:] = gaussian_filter1d(arr, 8, mode="nearest")
    # The robot rarely drives on the exact road centre: move the reference line to the middle of the
    # measured carriageway so OpenDRIVE lanes (symmetric about the reference line) match the asphalt.
    shift = gaussian_filter1d(0.5 * (left - right), 8, mode="nearest")
    c = c + nrm * shift[:, None]
    half = 0.5 * (left + right)
    left, right = half.copy(), half.copy()
    z = dtm_fn(c)
    z = gaussian_filter1d(z, 2, mode="nearest")
    return {
        "centerline": np.column_stack([c, z]).round(3).tolist(),
        "station_m": s.round(3).tolist(),
        "left_width": left.round(3).tolist(),
        "right_width": right.round(3).tolist(),
        "length_m": float(s[-1]),
        "mean_width_m": float(np.mean(left + right)),
    }


def _pca2(xy):
    c = xy.mean(axis=0)
    if len(xy) < 3:
        return c, np.array([1.0, 0.0]), 0.0, 0.0
    cov = np.cov((xy - c).T)
    w, v = np.linalg.eigh(cov)
    ax = v[:, 1]
    p = (xy - c) @ ax
    q = (xy - c) @ v[:, 0]
    return c, ax, float(p.max() - p.min()), float(q.max() - q.min())


def _polygon_from_mask(mask, x0, y0, cell, tol=0.8):
    """Outer contour of a binary mask -> simplified CCW polygon in world XY (Douglas-Peucker)."""
    import contourpy  # ships with matplotlib

    m = np.pad(mask.astype(float), 1)
    lines = contourpy.contour_generator(z=m).lines(0.5)
    best = None
    for seg in lines:
        if best is None or len(seg) > len(best):
            best = seg
    if best is None or len(best) < 4:
        return None
    pts = np.column_stack([x0 + (best[:, 0] - 1 + 0.5) * cell, y0 + (best[:, 1] - 1 + 0.5) * cell])

    def dp(P, eps):
        if len(P) < 3:
            return P
        a, b = P[0], P[-1]
        ab = b - a
        L = np.linalg.norm(ab)
        if L < 1e-9:
            d = np.linalg.norm(P - a, axis=1)
        else:
            d = np.abs(np.cross(ab, P - a)) / L
        i = int(np.argmax(d))
        if d[i] > eps:
            return np.vstack([dp(P[: i + 1], eps)[:-1], dp(P[i:], eps)])
        return np.vstack([a, b])

    poly = dp(pts, tol)
    if len(poly) > 2 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    if len(poly) < 3:
        return None
    area2 = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    if area2 < 0:
        poly = poly[::-1]
    return poly


# ------------------------------------------------------------------------------------- object extraction

def extract_objects(xyz, hag, ground_fn, road, cfg):
    """Cluster above-ground points on a 2D grid and classify each cluster into a game element."""
    ocfg = cfg.get("game_layout", {})
    cell = float(ocfg.get("object_cell_m", 0.3))
    min_hag = float(ocfg.get("object_min_hag_m", 0.35))
    max_hag = float(ocfg.get("object_max_hag_m", 30.0))

    sel = (hag > min_hag) & (hag < max_hag)
    P, H = xyz[sel], hag[sel]
    if len(P) == 0:
        return []
    x0, y0 = P[:, 0].min() - cell, P[:, 1].min() - cell
    gw = int(np.ceil((P[:, 0].max() - x0) / cell)) + 2
    gh = int(np.ceil((P[:, 1].max() - y0) / cell)) + 2
    gx = ((P[:, 0] - x0) / cell).astype(np.int32)
    gy = ((P[:, 1] - y0) / cell).astype(np.int32)

    cnt = np.zeros((gh, gw), np.int32)
    np.add.at(cnt, (gy, gx), 1)
    hmax = np.zeros((gh, gw), np.float32)
    np.maximum.at(hmax, (gy, gx), H)
    hmin = np.full((gh, gw), 1e6, np.float32)
    np.minimum.at(hmin, (gy, gx), H)
    occ = cnt >= 2

    # Overhead structure cells have returns high up AND an empty vertical gap beneath them (people, bikes
    # and curb clutter under a bridge stay below gap_lo, so "nothing below X" is the wrong test).
    gap_lo = float(ocfg.get("overhead_gap_lo_m", 2.2))
    gap_hi = float(ocfg.get("overhead_gap_hi_m", 4.0))
    mid = (H >= gap_lo) & (H < gap_hi)
    mid_cnt = np.zeros((gh, gw), np.int32)
    np.add.at(mid_cnt, (gy[mid], gx[mid]), 1)
    hi_cnt = np.zeros((gh, gw), np.int32)
    np.add.at(hi_cnt, (gy[H >= gap_hi], gx[H >= gap_hi]), 1)
    elevated = (hi_cnt >= 2) & (mid_cnt == 0)
    grounded = occ & ~elevated

    centre = np.array(road["centerline"])[:, :2]
    ctree = cKDTree(centre)
    road_half = 0.5 * float(road["mean_width_m"])

    objects = []

    # --- overhead: elevated components that *span across* the road (bridge). Elevated blobs that don't cross
    #     the road (tree crowns whose trunks were occluded, canopy roofs) go back to the grounded set.
    c_t = np.gradient(centre, axis=0)
    c_t /= np.linalg.norm(c_t, axis=1, keepdims=True) + 1e-9
    c_n = np.column_stack([-c_t[:, 1], c_t[:, 0]])
    lab, n = ndimage.label(ndimage.binary_closing(elevated, np.ones((5, 5), bool)))
    bridge_mask = np.zeros_like(occ)
    for cid in range(1, n + 1):
        m = (lab == cid) & elevated
        if m.sum() * cell * cell < 15.0:
            continue
        ys, xs = np.nonzero(m)
        wxy = np.column_stack([x0 + (xs + 0.5) * cell, y0 + (ys + 0.5) * cell])
        dd, jj = ctree.query(wxy, k=1)
        lat = np.einsum("ij,ij->i", wxy - centre[jj], c_n[jj])
        crosses = (np.sum(lat > road_half - 0.5) > 5) and (np.sum(lat < -(road_half - 0.5)) > 5) and (np.sum(np.abs(lat) < 1.0) > 5)
        if not crosses:
            continue
        # Deck = part of the elevated structure within deck_reach of the road; its long axis spans the road
        # Restrict to the stations where the structure is actually over the carriageway (+-1 station),
        # so tree crowns / roofs that touch it elsewhere along the street are not swallowed into the deck.
        over = np.abs(lat) < road_half
        hist = np.bincount(jj[over], minlength=len(centre))
        pk = int(np.argmax(hist))
        j_lo = j_hi = pk
        thr = 0.25 * hist[pk]
        while j_lo > 0 and hist[j_lo - 1] >= thr:
            j_lo -= 1
        while j_hi < len(hist) - 1 and hist[j_hi + 1] >= thr:
            j_hi += 1
        near = (dd <= road_half + float(ocfg.get("bridge_deck_reach_m", 8.0))) & (jj >= j_lo) & (jj <= j_hi)
        dm = np.zeros_like(m)
        dm[ys[near], xs[near]] = True
        dm = ndimage.binary_fill_holes(ndimage.binary_closing(dm, np.ones((5, 5), bool)))
        yy, xx = np.nonzero(dm)
        dxy = np.column_stack([x0 + (xx + 0.5) * cell, y0 + (yy + 0.5) * cell])
        cc, ax, L, W = _pca2(dxy)
        pts_in = dm[gy, gx] & (H > gap_hi)
        hb = H[pts_in]
        clear = float(np.percentile(hb, 5)) if len(hb) else 5.0
        top = float(np.percentile(hb, 95)) if len(hb) else clear + 2.0
        sub = dm[yy.min(): yy.max() + 1, xx.min(): xx.max() + 1]
        poly = _polygon_from_mask(sub, x0 + xx.min() * cell, y0 + yy.min() * cell, cell, tol=0.6)
        objects.append({
            "type": "overhead", "center": cc.round(3).tolist(), "axis": ax.round(4).tolist(),
            "length": round(L, 2), "width": round(max(W, 2.5), 2),
            "clearance": round(max(clear, 4.2), 2), "top": round(top, 2),
            "footprint": poly.round(3).tolist() if poly is not None else None,
            "ground_z": float(ground_fn(cc[None, :])[0]),
        })
        bridge_mask |= ndimage.binary_dilation(dm, iterations=3)
    grounded = occ & ~bridge_mask

    # --- grounded components. Bridge piers/stair towers: grounded columns touching the deck footprint,
    #     outside the drivable corridor, tall enough to reach the deck.
    g = grounded.copy()
    deck_zone = ndimage.binary_dilation(bridge_mask, iterations=4)
    pier_lab, pn = ndimage.label(grounded & deck_zone)
    decks = [o for o in objects if o["type"] == "overhead"]
    for cid in range(1, pn + 1):
        m = pier_lab == cid
        if m.sum() < 3 or not decks:
            continue
        ys, xs = np.nonzero(m)
        wxy = np.column_stack([x0 + (xs + 0.5) * cell, y0 + (ys + 0.5) * cell])
        d, _ = ctree.query(wxy, k=1)
        g[m] = False
        if np.min(d) < road_half + 0.3:
            continue  # inside the drivable corridor -> pedestrians/vehicles, never a pier
        if float(hmax[m].max()) < decks[0]["clearance"] - 0.5:
            continue  # railings / low clutter near the stairs
        c, ax, L, W = _pca2(wxy)
        objects.append({"type": "pier", "center": c.round(3).tolist(), "axis": ax.round(4).tolist(),
                        "length": round(min(max(L, 0.7), 6.0), 2), "width": round(min(max(W, 0.7), 4.0), 2),
                        "height": round(decks[0]["clearance"], 2), "ground_z": float(ground_fn(c[None, :])[0])})

    lab, n = ndimage.label(g, np.ones((3, 3), bool))
    for cid in range(1, n + 1):
        m = lab == cid
        ncell = int(m.sum())
        if ncell < 3:
            continue
        ys, xs = np.nonzero(m)
        wxy = np.column_stack([x0 + (xs + 0.5) * cell, y0 + (ys + 0.5) * cell])
        c, ax, L, W = _pca2(wxy)
        L, W = max(L, cell), max(W, cell)
        hm = hmax[m]
        top = float(np.percentile(hm, 95))
        area = ncell * cell * cell
        d_road, _ = ctree.query(c[None, :], k=1)
        d_road = float(d_road[0])
        gz = float(ground_fn(c[None, :])[0])
        # Fraction of cells whose lowest return is near the ground (solid walls / trunks) vs only high returns
        low_frac = float(np.mean(hmin[m] < 1.2))
        high_frac = float(np.mean(hm > 2.4))
        base = {"center": c.round(3).tolist(), "axis": ax.round(4).tolist(), "length": round(L, 2),
                "width": round(W, 2), "height": round(top, 2), "ground_z": round(gz, 3)}

        if d_road < road_half - 0.5 and top < 3.0:
            continue  # leftover vehicles/pedestrians inside the drivable road -> never baked into the map
        if top < 0.5:
            continue
        if area <= 1.2 and top >= 4.0:
            objects.append({"type": "pole", **base})
        elif L >= 2.0 and W <= 1.2 and 0.45 <= top <= 1.25:
            objects.append({"type": "barrier", **base})
        elif L >= 4.0 and W <= 1.6 and L / W >= 4.0 and top >= 1.0:
            # Long thin & solid -> wall; sample its centre-line as a polyline along the main axis
            p = (wxy - c) @ ax
            order = np.argsort(p)
            bins = np.linspace(p.min(), p.max(), max(2, int((p.max() - p.min()) / 2.0) + 1))
            pts = []
            for a, b in zip(bins[:-1], bins[1:]):
                mm = (p >= a) & (p <= b)
                if mm.any():
                    pts.append(wxy[mm].mean(axis=0))
            if len(pts) >= 2:
                objects.append({"type": "wall", **base, "polyline": np.array(pts).round(3).tolist(),
                                "height": round(min(top, 4.5), 2)})
        elif area >= 30.0 and low_frac >= 0.35 and top >= 3.0:
            # Long, irregular scans of a facade become a chain of clean oriented blocks (one per ~block_len
            # metres along the main axis); each block is the PCA rectangle of its cells. Rectilinear, never
            # self-intersecting, and each block keeps its own measured height.
            mask_full = ndimage.binary_fill_holes(ndimage.binary_closing(m, np.ones((5, 5), bool)))
            yy, xx = np.nonzero(mask_full)
            cxy = np.column_stack([x0 + (xx + 0.5) * cell, y0 + (yy + 0.5) * cell])
            hh = hmax[yy, xx]
            p_ax = (cxy - c) @ ax
            blk = float(ocfg.get("building_block_m", 16.0))
            edges = np.arange(p_ax.min(), p_ax.max() + blk, blk)
            for a_, b_ in zip(edges[:-1], edges[1:]):
                sel_b = (p_ax >= a_) & (p_ax < b_)
                if sel_b.sum() * cell * cell < 12.0:
                    continue
                bc, bax, bL, bW = _pca2(cxy[sel_b])
                # keep blocks aligned with the building's main axis (avoid diagonal slivers)
                bax = ax if abs(float(bax @ ax)) < 0.97 else bax
                q = (cxy[sel_b] - bc)
                pr_ = np.array([-bax[1], bax[0]])
                u_, v_ = q @ bax, q @ pr_
                lo_u, hi_u = np.percentile(u_, [2, 98])
                lo_v, hi_v = np.percentile(v_, [3, 97])
                ctr = bc + bax * (lo_u + hi_u) / 2 + pr_ * (lo_v + hi_v) / 2
                Lb, Wb = max(hi_u - lo_u + cell, 3.0), max(hi_v - lo_v + cell, 3.0)
                foot = [ctr + bax * Lb / 2 + pr_ * Wb / 2, ctr - bax * Lb / 2 + pr_ * Wb / 2,
                        ctr - bax * Lb / 2 - pr_ * Wb / 2, ctr + bax * Lb / 2 - pr_ * Wb / 2]
                objects.append({"type": "building", "center": ctr.round(3).tolist(), "axis": bax.round(4).tolist(),
                                "length": round(Lb, 2), "width": round(Wb, 2),
                                # a block whose returns are only the lower wall (sensor 0.2 m above road, occluded
                                # by trees/cars) must still be at least one storey tall -> floor at 3.0 m
                                "height": round(float(np.clip(np.percentile(hh[sel_b], 90), 3.0, 40.0)), 2),
                                "ground_z": round(float(ground_fn(ctr[None, :])[0]), 3),
                                "footprint": np.array(foot).round(3).tolist()})
        elif area >= 12.0 and high_frac >= 0.5 and low_frac < 0.35 and top <= 6.0 and W >= 2.5:
            objects.append({"type": "canopy", **base,
                            "roof_z": round(float(np.percentile(hm, 60)), 2)})
        elif top >= 2.2 and W >= 0.8 and L <= 12.0:
            # Trees: canopy diameter from footprint, crown from height; split wide hedgerows into several trees
            n_trees = max(1, int(round(L / max(W, 3.0)))) if L > 1.8 * W else 1
            p = (wxy - c) @ ax
            for k in range(n_trees):
                a = p.min() + (k + 0.5) * (p.max() - p.min()) / n_trees
                tc = c + ax * a
                objects.append({"type": "tree", "center": tc.round(3).tolist(), "axis": ax.round(4).tolist(),
                                "height": round(min(max(top, 3.0), 16.0), 2),
                                "crown": round(min(max(W, 2.0), 9.0), 2),
                                "ground_z": round(float(ground_fn(tc[None, :])[0]), 3)})
        elif 0.5 <= top < 2.2 and area <= 30.0:
            objects.append({"type": "shrub", **base})
    return _postprocess_objects(objects, P, H, ocfg)


def _postprocess_objects(objects, P, H, ocfg):
    """Poles with a crown of returns around their top are tree trunks; merge duplicates."""
    hi = P[H > 3.0, :2]
    hi_tree = cKDTree(hi) if len(hi) else None
    out, poles, trees = [], [], []
    for o in objects:
        if o["type"] == "pole" and hi_tree is not None:
            c = np.array(o["center"])
            n_crown = len(hi_tree.query_ball_point(c, r=2.5)) - len(hi_tree.query_ball_point(c, r=0.6))
            if n_crown >= int(ocfg.get("crown_min_points", 25)):
                nb = hi[hi_tree.query_ball_point(c, r=4.0)]
                spread = float(2.0 * np.percentile(np.linalg.norm(nb - c, axis=1), 80)) if len(nb) else 4.0
                o = {"type": "tree", "center": o["center"], "axis": o["axis"], "height": max(o["height"], 4.0),
                     "crown": round(min(max(spread, 3.0), 9.0), 2), "ground_z": o["ground_z"], "from": "trunk"}
        (poles if o["type"] == "pole" else trees if o["type"] == "tree" else out).append(o)

    def dedupe(items, r):
        kept = []
        for o in sorted(items, key=lambda q: -q["height"]):
            c = np.array(o["center"])
            if all(np.linalg.norm(c - np.array(k["center"])) > r for k in kept):
                kept.append(o)
        return kept

    return out + dedupe(trees, float(ocfg.get("tree_min_spacing_m", 3.0))) + dedupe(poles, 2.5)


def render_layout_preview(out_png, layout, cloud_xy=None):
    W, H = 1600, 1000
    img = Image.new("RGB", (W, H), (16, 20, 26))
    dr = ImageDraw.Draw(img)
    cl = np.array(layout["road"]["centerline"])[:, :2]
    allp = [cl]
    for o in layout["objects"]:
        allp.append(np.array([o["center"]]))
    A = np.vstack(allp)
    xmin, ymin = A.min(axis=0) - 15
    xmax, ymax = A.max(axis=0) + 15
    sc = min((W - 40) / (xmax - xmin), (H - 80) / (ymax - ymin))

    def w2p(p):
        return (20 + (p[0] - xmin) * sc, H - 20 - (p[1] - ymin) * sc)

    if cloud_xy is not None:
        for p in cloud_xy[:: max(1, len(cloud_xy) // 60000)]:
            u, v = w2p(p)
            if 0 <= u < W and 0 <= v < H:
                img.putpixel((int(u), int(v)), (48, 54, 62))
    r = layout["road"]
    c = np.array(r["centerline"])[:, :2]
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nl = np.column_stack([-t[:, 1], t[:, 0]])
    L = c + nl * np.array(r["left_width"])[:, None]
    R = c - nl * np.array(r["right_width"])[:, None]
    dr.polygon([w2p(p) for p in np.vstack([L, R[::-1]])], fill=(70, 74, 82))
    dr.line([w2p(p) for p in c], fill=(240, 200, 60), width=1)
    col = {"tree": (60, 190, 90), "pole": (250, 250, 250), "barrier": (240, 90, 60), "wall": (200, 170, 130),
           "building": (220, 150, 80), "canopy": (120, 160, 230), "overhead": (255, 80, 200),
           "pier": (255, 80, 200), "shrub": (40, 120, 60)}
    for o in layout["objects"]:
        cc = col.get(o["type"], (255, 255, 255))
        if o["type"] == "wall":
            dr.line([w2p(p) for p in o["polyline"]], fill=cc, width=3)
        elif o["type"] == "building":
            dr.polygon([w2p(p) for p in o["footprint"]], outline=cc, fill=(110, 80, 50))
        elif o["type"] in ("overhead", "canopy", "barrier", "pier"):
            ctr, ax = np.array(o["center"]), np.array(o["axis"])
            pr = np.array([-ax[1], ax[0]])
            hl, hw = 0.5 * o["length"], 0.5 * o["width"]
            q = [ctr + ax * hl + pr * hw, ctr + ax * hl - pr * hw, ctr - ax * hl - pr * hw, ctr - ax * hl + pr * hw]
            dr.polygon([w2p(p) for p in q], outline=cc)
        else:
            u, v = w2p(o["center"])
            rr = max(2, int(0.5 * o.get("crown", 1.0) * sc)) if o["type"] == "tree" else 3
            dr.ellipse([u - rr, v - rr, u + rr, v + rr], outline=cc, fill=cc if o["type"] != "tree" else None)
    dr.rectangle([0, 0, W, 30], fill=(10, 12, 16))
    x = 10
    for k, v in col.items():
        n = sum(1 for o in layout["objects"] if o["type"] == k)
        dr.rectangle([x, 9, x + 12, 21], fill=v)
        dr.text((x + 16, 9), f"{k} ({n})", fill=(230, 230, 230))
        x += 150
    img.save(out_png)


def make_road_surface_fn(road, falloff_m=60.0):
    """Terrain = road surface extended outward (nearest centre-line station height, smoothly blended).

    A 15-30 cm high LiDAR on a ground robot sees real ground only near the road; off-road it sees car-park
    decks, roofs and occluders, so a free DTM is meaningless there. For a drivable game map the terrain is
    the measured road profile extruded sideways, which guarantees the road, curbs and props share one ground.
    """
    cl = np.asarray(road["centerline"], dtype=np.float64)
    tree = cKDTree(cl[:, :2])

    def fn(xy):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        d, j = tree.query(xy, k=min(6, len(cl)), workers=-1)
        w = 1.0 / np.maximum(d, 0.5) ** 2
        return (np.sum(w * cl[j, 2], axis=1) / np.sum(w, axis=1)).astype(np.float32)

    return fn


def run_stage_4_game(seg_outputs, traj_csv, run_dir, cfg, clean_ply=None, cam_src=None):
    from pipeline.stages.s3_outdoor_segment import lookup_dtm

    d = np.load(seg_outputs["ground_dtm"])
    dtm, xmin, ymin, cell = d["dtm"], float(d["xmin"]), float(d["ymin"]), float(d["cell"])

    def dtm_fn(xy):
        return lookup_dtm(np.asarray(xy, dtype=np.float32), dtm, xmin, ymin, cell)

    tr = load_trajectory_csv(traj_csv)
    clean_ply = clean_ply or os.path.join(run_dir, "clean_cloud.ply")
    xyz, inten, _ = load_ply(clean_ply)
    if inten is None:
        inten = np.zeros(len(xyz), np.float32)

    # Road profile: lowest dense layer under the driven path (robust to the bridge and lower decks)
    cl_xy = _cut_uturns(tr["xyz"][:, :2])
    ttree = cKDTree(tr["xyz"][:, :2])
    dpath, jp = ttree.query(xyz[:, :2], k=1, workers=-1)
    dz = xyz[:, 2] - tr["xyz"][jp, 2]
    road_band = (dpath < 9.0) & (dz > -1.2) & (dz < 0.05)
    road_pts = xyz[road_band]
    gcfg = cfg.get("game_layout", {})
    road = build_road_model(tr["xyz"], road_pts, dtm_fn, step=float(gcfg.get("road_station_m", 2.0)))
    # Re-measure station heights from road returns (median of lowest layer near each station)
    cl = np.asarray(road["centerline"])
    ctree = cKDTree(cl[:, :2])
    dc, jc = ctree.query(road_pts[:, :2], k=1, workers=-1)
    zst = cl[:, 2].copy()
    for k in range(len(cl)):
        m = (jc == k) & (dc < 4.0)
        if m.sum() > 20:
            zz = road_pts[m, 2]
            zst[k] = np.median(zz[zz <= np.percentile(zz, 50) + 0.05])
    zst = gaussian_filter1d(ndimage.median_filter(zst, size=7, mode="nearest"), 2.0, mode="nearest")
    cl[:, 2] = zst
    road["centerline"] = cl.round(3).tolist()
    ground_fn = make_road_surface_fn(road)

    hag = xyz[:, 2] - ground_fn(xyz[:, :2])
    keep = hag > -0.3  # drop lower car-park decks / below-grade returns (not part of the street-level world)
    objects = extract_objects(xyz[keep], hag[keep], ground_fn, road, cfg)

    layout = {
        "version": 1,
        "units": "m",
        "up": "+Z",
        "road": road,
        "sidewalk": {"width_m": float(gcfg.get("sidewalk_width_m", 3.0)),
                     "curb_height_m": float(cfg.get("outdoor_mesh", {}).get("sidewalk_curb_height", 0.15))},
        "terrain": {"mode": "road_extension", "extent_m": float(gcfg.get("terrain_extent_m", 40.0))},
        "objects": objects,
    }
    # measured appearance: camera colours + style classes (bridge arch, tree species, bollards, markings, facades)
    from pipeline.stages.s4_appearance import run_appearance
    app = run_appearance(layout, xyz[keep], hag[keep], inten[keep], run_dir, cam_src, tr["xyz"][:, :2])
    print(f"[Stage 4] Appearance: camera={app.get('camera')} frames={app.get('frames_used', 0)} "
          f"coloured={app.get('coloured_fraction', 0)} markings={len(app.get('markings') or [])}")
    counts = layout["counts"]
    out_json = os.path.join(run_dir, "scene_layout.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(layout, f, indent=1)
    prev = os.path.join(run_dir, "layout_preview.png")
    render_layout_preview(prev, layout, cloud_xy=xyz[keep & (hag > 0.3), :2])
    print(f"[Stage 4] Game layout: road {road['length_m']:.0f} m x {road['mean_width_m']:.1f} m | " +
          ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return out_json, prev, {"road_length_m": road["length_m"], "road_width_m": road["mean_width_m"], **counts}
