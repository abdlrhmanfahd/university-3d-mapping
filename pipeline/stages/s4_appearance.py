"""Stage 4b (game map): data-driven appearance.

Everything here is *measured*, so a new capture needs no manual styling:

* Real colours: LiDAR points are projected into the QCar2 fisheye frames (FAST-LIO poses + LiDAR->camera
  calibration, same maths as the NuRec exporter) with a z-buffer occlusion test. Colours are white-balanced on
  the asphalt (assumed neutral grey), which removes dawn / dusk colour casts.
  Note: the RGB stored in FAST-LIO / CloudCompare clouds is an intensity colour map, NOT camera colour.
* Style classes from geometry / intensity:
    - bridge: arch rise from the height profile of returns above the deck
    - trees: palm / cypress / broadleaf from the vertical distribution of crown returns
    - bollards: tiny (<0.7 m) short (<1.4 m) objects
    - road markings: only where LiDAR intensity shows retro-reflective paint
    - buildings: open-deck car park (LiDAR passes inside) vs closed facade; floor count from height
"""

import csv
import json
import math
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

# ----------------------------------------------------------------------------------------------- camera colour


def find_camera_source(traj_path, session_dir, repo_dir, cfg):
    """frames/ + images_index.csv live next to mat_pre.txt in the Stage-0 extraction; calibration from the
    session's calib/ folder if present (per-capture calibration), else the repo's calib/."""
    base = os.path.dirname(os.path.abspath(traj_path))
    idx = os.path.join(base, "images_index.csv")
    if not (os.path.exists(idx) and os.path.isdir(os.path.join(base, "frames"))):
        return None
    ccfg = cfg.get("calib", {})
    cands = []
    if session_dir:
        for root, _, files in os.walk(session_dir):
            if "calib_final.json" in files:
                cands.append((os.path.join(root, "calib_final.json"),
                              os.path.join(root, "intrinsics.yaml")))
                break
    cj = ccfg.get("calib_json", "calib/calib_final.json")
    iy = ccfg.get("intrinsics_yaml", "calib/intrinsics.yaml")
    cands.append((cj if os.path.isabs(cj) else os.path.join(repo_dir, cj),
                  iy if os.path.isabs(iy) else os.path.join(repo_dir, iy)))
    for cj, iy in cands:
        if os.path.exists(cj):
            return {"mat_pre": os.path.abspath(traj_path), "images_index": idx, "frames_root": base,
                    "calib_json": cj, "intrinsics_yaml": iy if os.path.exists(iy) else None,
                    "img_time_offset": float(ccfg.get("img_time_offset", -0.0265))}
    return None


def camera_keyframes(cam_src, origin_offset_json, step_m=1.5, max_frames=160):
    """Camera poses (world->camera, in the leveled map frame) every step_m metres inside the SLAM-guard window."""
    from pipeline.stages.s_colmap_3dgut import _interp_pose, _load_calib, _load_pose_interpolator

    cam = _load_calib(cam_src["calib_json"], cam_src["intrinsics_yaml"])
    with open(origin_offset_json, "r", encoding="utf-8") as f:
        om = json.load(f)
    R_lvl = np.array(om["rotation_matrix"], float)
    off = np.array(om["offset_xyz"], float)
    g = om.get("slam_guard", {})
    t_lo, t_hi = (g.get("pass2", {}).get("kept_time_s") or g.get("kept_time_s") or [-1e9, 1e9])
    pi = _load_pose_interpolator(cam_src["mat_pre"])
    t_mat = pi[0]
    with open(cam_src["images_index"], "r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("saved_as")]
    if not rows:
        return cam, []
    t0 = float(rows[0]["stamp"])
    kfs, last = [], None
    for r in rows:
        dt = float(r["stamp"]) - t0 + cam_src["img_time_offset"]
        if dt < max(t_mat[0], t_lo) or dt > min(t_mat[-1], t_hi):
            continue
        R_wi, p_wi, R_li, p_li = _interp_pose(dt, *pi)
        C = R_lvl @ (R_wi @ (R_li @ cam["t_lc"] + p_li) + p_wi) - off
        if last is not None and np.linalg.norm(C - last) < step_m:
            continue
        img = os.path.join(cam_src["frames_root"], r["saved_as"])
        if not os.path.exists(img):
            continue
        R_cw = cam["R_lc"].T @ R_li.T @ R_wi.T @ R_lvl.T
        kfs.append({"img": img, "R_cw": R_cw, "t_cw": -R_cw @ C, "C": C, "t": dt})
        last = C
        if len(kfs) >= max_frames:
            break
    return cam, kfs


def _project(cam, R_cw, t_cw, X, scale):
    fx, fy, cx, cy = [p * scale for p in cam["params"][:4]]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    D = np.array(cam["params"][4:8], float)
    pc = X @ R_cw.T + t_cw
    z = pc[:, 2]
    ok = z > 0.5
    # fisheye model is valid up to ~85 deg off-axis
    ang = np.arctan2(np.linalg.norm(pc[:, :2], axis=1), np.maximum(z, 1e-6))
    ok &= ang < math.radians(85)
    uv = np.full((len(X), 2), -1.0)
    if ok.any():
        u, _ = cv2.fisheye.projectPoints(pc[ok].reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3), K, D)
        uv[ok] = u.reshape(-1, 2)
    return uv, np.where(ok, np.linalg.norm(pc, axis=1), np.inf)


def colourize(query_xyz, occl_xyz, cam, kfs, scale=0.5, max_range=35.0, zcell=4):
    """Weighted mean camera colour (sRGB 0..255, float) per query point + number of views. Occlusion by z-buffer
    built from occl_xyz (the whole cleaned cloud)."""
    W, H = int(cam["width"] * scale), int(cam["height"] * scale)
    acc = np.zeros((len(query_xyz), 3))
    wsum = np.zeros(len(query_xyz))
    nv = np.zeros(len(query_xyz), np.int32)
    zw, zh = W // zcell + 1, H // zcell + 1
    for kf in kfs:
        img = cv2.imread(kf["img"], cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32)
        near = np.linalg.norm(occl_xyz - kf["C"], axis=1) < max_range
        uvo, do = _project(cam, kf["R_cw"], kf["t_cw"], occl_xyz[near], scale)
        zb = np.full((zh, zw), np.inf, np.float32)
        okk = np.isfinite(do) & (uvo[:, 0] >= 0) & (uvo[:, 0] < W) & (uvo[:, 1] >= 0) & (uvo[:, 1] < H)
        np.minimum.at(zb, ((uvo[okk, 1] / zcell).astype(int), (uvo[okk, 0] / zcell).astype(int)), do[okk])
        qn = np.linalg.norm(query_xyz - kf["C"], axis=1) < max_range
        qi = np.nonzero(qn)[0]
        uv, d = _project(cam, kf["R_cw"], kf["t_cw"], query_xyz[qi], scale)
        ok = np.isfinite(d) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        qi, uv, d = qi[ok], uv[ok], d[ok]
        zref = zb[(uv[:, 1] / zcell).astype(int), (uv[:, 0] / zcell).astype(int)]
        vis = d <= zref + 0.35 + 0.02 * d
        qi, uv, d = qi[vis], uv[vis], d[vis]
        col = img[uv[:, 1].astype(int), uv[:, 0].astype(int)]
        w = 1.0 / np.maximum(d, 1.0)
        np.add.at(acc, qi, col * w[:, None])
        np.add.at(wsum, qi, w)
        np.add.at(nv, qi, 1)
    rgb = np.where(wsum[:, None] > 0, acc / np.maximum(wsum, 1e-9)[:, None], np.nan)
    return rgb, nv


def white_balance(rgb, ref_mask, target_grey=112.0):
    """Gray-world on a reference surface (asphalt): per-channel gains that make it neutral at target_grey."""
    ref = rgb[ref_mask & np.all(np.isfinite(rgb), axis=1)]
    if len(ref) < 50:
        return rgb, [1.0, 1.0, 1.0]
    m = np.median(ref, axis=0)
    gains = np.clip(target_grey / np.maximum(m, 1.0), 0.4, 3.0)
    return np.clip(rgb * gains, 0, 255), gains.round(3).tolist()


# ----------------------------------------------------------------------------------------------- style measurements


def _road_frame(road):
    cl = np.asarray(road["centerline"], float)
    t = np.gradient(cl[:, :2], axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n = np.column_stack([-t[:, 1], t[:, 0]])
    return cl, t, n


def _lateral(road, xy):
    cl, t, n = _road_frame(road)
    tr = cKDTree(cl[:, :2])
    _, j = tr.query(xy, k=1, workers=-1)
    return np.einsum("ij,ij->i", xy - cl[j, :2], n[j]), j


def detect_markings(road, xyz, hag, inten, bin_m=0.2, traj_lat=None):
    """Retro-reflective paint shows as high LiDAR intensity in *narrow* longitudinal bands.
    Guards (LESSONS #28): LiDAR intensity also rises near the sensor, so (a) a band must beat its
    neighbours 0.6-1.2 m away by 1.4x (paint is narrow, range falloff is broad) and (b) bands within
    1.0 m of the vehicle's own lateral track are ignored."""
    half = 0.5 * float(road["mean_width_m"])
    m = (hag > -0.15) & (hag < 0.08)
    lat, j = _lateral(road, xyz[m, :2])
    keep = np.abs(lat) < half + 0.3
    lat, j, it = lat[keep], j[keep], inten[m][keep]
    if len(it) < 1000:
        return []
    med = float(np.median(it))
    edges = np.arange(-half - 0.3, half + 0.3 + bin_m, bin_m)
    b = np.digitize(lat, edges) - 1
    nb = len(edges) - 1
    bmean = np.array([float(np.mean(it[b == k])) if np.sum(b == k) >= 200 else np.nan for k in range(nb)])
    out = []
    for k in range(nb):
        sel = b == k
        if sel.sum() < 200 or not np.isfinite(bmean[k]):
            continue
        ratio = bmean[k] / max(med, 1e-6)
        if ratio < 1.6:
            continue
        ctr = 0.5 * (edges[k] + edges[k + 1])
        if traj_lat is not None and abs(ctr - traj_lat) < 1.0:
            continue
        w = int(round(0.6 / bin_m)), int(round(1.2 / bin_m))
        neigh = [bmean[i] for i in list(range(k - w[1], k - w[0] + 1)) + list(range(k + w[0], k + w[1] + 1))
                 if 0 <= i < nb and np.isfinite(bmean[i])]
        if not neigh or bmean[k] < 1.4 * float(np.median(neigh)):
            continue
        st = j[sel]
        hi = it[sel] > 1.6 * med
        stations = np.unique(st)
        cover = np.mean([np.mean(hi[st == s]) > 0.3 for s in stations]) if len(stations) else 0
        style = "solid" if cover > 0.6 else "dashed" if cover > 0.2 else None
        if style:
            out.append({"offset_m": round(float(0.5 * (edges[k] + edges[k + 1])), 2), "style": style,
                        "intensity_ratio": round(ratio, 2), "coverage": round(float(cover), 2)})
    merged = []
    for o in sorted(out, key=lambda q: q["offset_m"]):
        if merged and abs(o["offset_m"] - merged[-1]["offset_m"]) <= 0.45:
            if o["intensity_ratio"] > merged[-1]["intensity_ratio"]:
                merged[-1] = o
            continue
        merged.append(o)
    return merged


def _in_rect(xy, o, pad=0.0):
    c, ax = np.array(o["center"][:2]), np.array(o["axis"][:2])
    pr = np.array([-ax[1], ax[0]])
    q = xy - c
    return (np.abs(q @ ax) <= o["length"] / 2 + pad) & (np.abs(q @ pr) <= o["width"] / 2 + pad)


def classify_tree(pts_hag):
    """palm / cypress / broadleaf from the vertical distribution of returns around a tree."""
    if len(pts_hag) < 30:
        return "palm", {}
    xy, h = pts_hag[:, :2], pts_hag[:, 2]
    H = float(np.percentile(h, 98))
    c = np.median(xy[h > 0.6 * H], axis=0) if np.any(h > 0.6 * H) else xy.mean(0)
    r = np.linalg.norm(xy - c, axis=1)
    top = h > 0.65 * H
    low = (h > 0.3 * H) & (h < 0.5 * H)
    f_top = float(np.mean(top))
    r_low = float(np.percentile(r[low], 80)) if low.sum() > 5 else 0.0
    r_all = float(np.percentile(r, 85))
    slender = 2 * r_all / max(H, 0.1)
    if H >= 4.5 and slender < 0.42 and f_top < 0.6:
        kind = "cypress"
    elif f_top > 0.55 and r_low < 0.6:
        kind = "palm"
    else:
        kind = "broadleaf"
    return kind, {"f_top": round(f_top, 2), "r_low": round(r_low, 2), "slender": round(slender, 2), "H": round(H, 2)}


def bridge_arch(o, xyz, hag, reach_m=45.0):
    """Fit a parabola h(u) = apex - k*(u-u0)^2 to the upper envelope of returns above the walkway roof, in a
    corridor along the bridge axis that extends reach_m beyond the deck (arches spring far outside the deck
    box: LESSONS #29). Returns apex height, span and centre offset, or is_arch=False."""
    clr = float(o.get("clearance", 5.0))
    c, ax = np.array(o["center"][:2]), np.array(o["axis"][:2])
    pr = np.array([-ax[1], ax[0]])
    q = xyz[:, :2] - c
    u, v = q @ ax, q @ pr
    m = (np.abs(v) < o["width"] / 2 + 2.0) & (np.abs(u) < reach_m) & (hag > clr + 4.5) & (hag < 40)
    if m.sum() < 80:
        return {"is_arch": False}
    uu, hh = u[m], hag[m]
    bins = np.arange(-reach_m, reach_m + 1.5, 1.5)
    bu, bh = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        s = (uu >= a) & (uu < b)
        if s.sum() >= 5:
            bu.append(0.5 * (a + b))
            bh.append(float(np.percentile(hh[s], 98)))
    if len(bu) < 6:
        return {"is_arch": False}
    bu, bh = np.array(bu), np.array(bh)
    # Trace the rib from its crown (highest envelope bin over the deck) outwards while the envelope keeps
    # falling; stop where it flattens (nearby roof parapets) or rises (other structures). LESSONS #29.
    deck = np.abs(bu) <= o["length"] / 2 + 1.5
    if not deck.any():
        return {"is_arch": False}
    k0 = int(np.flatnonzero(deck)[np.argmax(bh[deck])])
    sel = [k0]
    for step in (-1, 1):
        k, prev = k0 + step, bh[k0]
        while 0 <= k < len(bu) and abs(bu[k] - bu[k - step]) < 2.0:
            drop = prev - bh[k]
            if drop < -0.4:  # rises again -> another structure
                break
            if prev < bh[k0] - 3.0 and drop < 0.25:  # flattened well below the crown -> parapet / roof
                break
            sel.append(k)
            prev = bh[k]
            k += step
    sel = np.array(sorted(sel))
    if len(sel) < 5 or bh[sel].max() < clr + 6.0:
        return {"is_arch": False}
    bu, bh = bu[sel], bh[sel]
    M = np.column_stack([bu, bh, np.ones_like(bu)])
    D, E, F = np.linalg.lstsq(M, -(bu ** 2 + bh ** 2), rcond=None)[0]
    xc, zc = -D / 2, -E / 2
    rad2 = xc * xc + zc * zc - F
    if rad2 <= max(zc * zc, 0.0):
        return {"is_arch": False}
    rad = math.sqrt(rad2)
    u0, apex = float(xc), float(zc + rad)
    span = 2.0 * math.sqrt(rad2 - zc * zc)
    rms = float(np.sqrt(np.mean((np.sqrt((bu - xc) ** 2 + (bh - zc) ** 2) - rad) ** 2)))
    ok = apex > clr + 6.0 and 15.0 < span < 2 * reach_m + 20 and rms < 1.5 and abs(u0) < reach_m
    return {"is_arch": bool(ok), "apex_m": round(float(apex), 2), "span_m": round(float(span), 2),
            "center_offset_m": round(float(u0), 2), "fit_rms_m": round(rms, 2), "n_bins": int(len(bu))}


def building_style(o, xyz, hag):
    """Open-deck car park when LiDAR returns are found well inside the footprint (it sees through the facade)."""
    from matplotlib.path import Path  # main-python only (not used inside Blender)

    fp = np.asarray(o["footprint"])[:, :2]
    m = (hag > 1.5) & (hag < max(o["height"] - 0.5, 2.0))
    if m.sum() == 0:
        return "closed", 0.0
    pts = xyz[m, :2]
    inside = Path(fp).contains_points(pts)
    if inside.sum() < 30:
        return "closed", 0.0
    c, ax = np.array(o["center"][:2]), np.array(o["axis"][:2])
    pr = np.array([-ax[1], ax[0]])
    q = pts[inside] - c
    du = o["length"] / 2 - np.abs(q @ ax)
    dv = o["width"] / 2 - np.abs(q @ pr)
    deep = np.minimum(du, dv) > 1.5
    frac = float(np.mean(deep))
    return ("open_deck" if frac > 0.12 else "closed"), round(frac, 3)


def _median_rgb(rgb):
    ok = np.all(np.isfinite(rgb), axis=1)
    return None if ok.sum() < 5 else [round(float(v), 1) for v in np.median(rgb[ok], axis=0)]


def annotate(layout, xyz, hag, inten, cxyz=None, chag=None, crgb=None, traj_xy=None):
    """Add measured style (all points: xyz/hag/inten) and camera colour (colour samples: cxyz/chag/crgb) to every
    layout element, in place."""
    road = layout["road"]
    half = 0.5 * float(road["mean_width_m"])
    has_c = crgb is not None and cxyz is not None and len(cxyz)
    pal = {}
    if has_c:
        clat, _ = _lateral(road, cxyz[:, :2])
        al = np.abs(clat)
        pal["road"] = _median_rgb(crgb[(al < half - 0.5) & (chag > -0.15) & (chag < 0.08)])
        pal["curb"] = _median_rgb(crgb[(al > half - 0.1) & (al < half + 0.4) & (chag > 0.03) & (chag < 0.3)])
        pal["sidewalk"] = _median_rgb(crgb[(al > half + 0.5) & (al < half + 3.5) & (chag > 0.05) & (chag < 0.4)])
        pal["ground_far"] = _median_rgb(crgb[(al > half + 4) & (chag > -0.3) & (chag < 0.4)])
        ctree = cKDTree(cxyz[:, :2])
    layout["palette"] = pal
    traj_lat = float(np.median(_lateral(road, np.asarray(traj_xy)[:, :2])[0])) if traj_xy is not None and len(traj_xy) else None
    layout["markings"] = detect_markings(road, xyz, hag, inten, traj_lat=traj_lat)
    tree_xy = cKDTree(xyz[:, :2])

    def colour_near(c, r, hmin):
        if not has_c:
            return None
        idx = np.array(ctree.query_ball_point(c, r=r), int)
        return _median_rgb(crgb[idx[chag[idx] > hmin]]) if len(idx) else None

    def colour_rect(o, pad, hmin):
        if not has_c:
            return None
        return _median_rgb(crgb[_in_rect(cxyz[:, :2], o, pad=pad) & (chag > hmin)])

    for o in layout["objects"]:
        t = o["type"]
        c = np.array(o["center"][:2])
        if t == "tree":
            idx = np.array(tree_xy.query_ball_point(c, r=max(1.5, 0.5 * o.get("crown", 3.0))), int)
            idx = idx[hag[idx] > 0.3] if len(idx) else idx
            kind, feat = classify_tree(np.column_stack([xyz[idx, :2], hag[idx]]) if len(idx) else np.zeros((0, 3)))
            o["species"], o["shape"] = kind, feat
            o["color"] = colour_near(c, max(1.5, 0.5 * o.get("crown", 3.0)), 0.5 * o["height"])
        elif t == "shrub":
            if max(o["length"], o["width"]) <= 0.7 and o["height"] <= 1.4:
                o["type"] = "bollard"
            o["color"] = colour_near(c, max(0.4, 0.5 * o["width"]), 0.15)
        elif t == "building":
            o["style"], o["open_frac"] = building_style(o, xyz, hag)
            o["floors"] = int(max(1, round(o["height"] / 3.2)))
            o["color"] = colour_rect(o, 0.6, 1.0)
        elif t == "overhead":
            a = bridge_arch(o, xyz, hag)
            if a:
                o["arch"] = a
            o["color"] = colour_rect(o, 0.0, o.get("clearance", 5) - 0.5)
        elif t in ("canopy", "wall", "barrier", "pier", "pole"):
            o["color"] = colour_rect(o, 0.3, 0.3)
    cnt = {}
    for o in layout["objects"]:
        cnt[o["type"]] = cnt.get(o["type"], 0) + 1
        if o["type"] == "tree":
            k = "tree_" + o.get("species", "palm")
            cnt[k] = cnt.get(k, 0) + 1
    layout["counts"] = cnt
    return layout


def run_appearance(layout, xyz, hag, inten, run_dir, cam_src, traj_xy, n_colour=500000, seed=0):
    """Colour a subsample from the camera (if frames exist), white-balance on asphalt, annotate the layout.
    Writes appearance.json (palette, gains, frames used) and camera_colour.npz (for reuse / QA)."""
    info = {"camera": bool(cam_src)}
    cxyz = chag = crgb = None
    if cam_src:
        cam, kfs = camera_keyframes(cam_src, os.path.join(run_dir, "origin_offset.json"))
        info["frames_used"] = len(kfs)
        if kfs:
            rng = np.random.default_rng(seed)
            q = rng.choice(len(xyz), min(n_colour, len(xyz)), replace=False)
            o = rng.choice(len(xyz), min(2 * n_colour, len(xyz)), replace=False)
            rgb, nv = colourize(xyz[q].astype(np.float64), xyz[o].astype(np.float64), cam, kfs)
            lat, _ = _lateral(layout["road"], xyz[q, :2])
            ref = (np.abs(lat) < 0.5 * layout["road"]["mean_width_m"] - 0.5) & (hag[q] > -0.15) & (hag[q] < 0.08)
            rgb, gains = white_balance(rgb, ref)
            info.update({"wb_gains": gains, "coloured_fraction": round(float(np.mean(nv > 0)), 3)})
            seen = nv > 0
            cxyz, chag, crgb = xyz[q][seen], hag[q][seen], rgb[seen]
            np.savez_compressed(os.path.join(run_dir, "camera_colour.npz"), xyz=cxyz.astype(np.float32),
                                rgb=crgb.astype(np.uint8), nviews=nv[seen].astype(np.int16))
            # reference views for the automatic real-vs-render check (Stage 6 renders the same poses)
            picks = [kfs[int(f * (len(kfs) - 1))] for f in (0.2, 0.45, 0.7)]
            refs = [{"image": k["img"], "C": k["C"].tolist(), "R_cw": k["R_cw"].tolist(),
                     "width": cam["width"], "height": cam["height"], "fx": cam["params"][0], "fy": cam["params"][1],
                     "cx": cam["params"][2], "cy": cam["params"][3], "wb_gains": gains} for k in picks]
            with open(os.path.join(run_dir, "reference_views.json"), "w", encoding="utf-8") as f:
                json.dump(refs, f, indent=1)
    annotate(layout, xyz, hag, inten, cxyz, chag, crgb, traj_xy=traj_xy)
    info["palette"] = layout.get("palette")
    info["markings"] = layout.get("markings")
    with open(os.path.join(run_dir, "appearance.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, default=float)
    return info
