"""Stage 4c (game map): OpenStreetMap geo-referencing, real names and context buildings.

What code can and cannot do here (see docs/LESSONS_LEARNED.md #33):

* The street's *direction* and *lateral position* are well constrained by OSM.
* *Where along the street* a short, straight capture sits is NOT: a straight road matches OSM equally well at every
  offset, and the QCar2 has no GPS. Guessing would silently misplace the map by up to the street length.

So the pipeline needs ONE human input per site, written once and reused for every later capture of that street:
`geo_anchor.json` in the session folder (or any parent folder up to the drive root, or `georef.anchor` in the config):

    {"landmark": "bridge",            # bridge | road_start | road_end | drive_start (first pose of this recording)
     "lat": 21.49712, "lon": 39.24611, # its WGS84 position (e.g. right-click it in Google Maps)
     "drive_bearing_deg": 75}           # optional: compass bearing you drove (0 = north, 90 = east)

Without an anchor the run is reported as "not geo-referenced" (never guessed). With it, the layout is rotated so
+X = east and +Y = north (what CARLA's GNSS sensor assumes), the OpenDRIVE header gets a <geoReference>, the road gets
its OSM name, LiDAR buildings inside OSM building outlines get their names, and OSM buildings the LiDAR did not reach
are added as context blocks.
"""

import glob
import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

LEVEL_H = 3.5


def find_osm(session_dir):
    if not session_dir or not os.path.isdir(session_dir):
        return None
    hits = sorted(glob.glob(os.path.join(session_dir, "**", "*.osm"), recursive=True))
    return hits[0] if hits else None


def parse_osm(path):
    """Ways in a local east/north metre frame around the file's bounds centre (equirectangular; fine below ~2 km)."""
    root = ET.parse(path).getroot()
    nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}
    b = root.find("bounds")
    if b is not None:
        lat0 = 0.5 * (float(b.get("minlat")) + float(b.get("maxlat")))
        lon0 = 0.5 * (float(b.get("minlon")) + float(b.get("maxlon")))
    else:
        ll = np.array(list(nodes.values()))
        lat0, lon0 = float(ll[:, 0].mean()), float(ll[:, 1].mean())
    kx, ky = 111320.0 * math.cos(math.radians(lat0)), 110574.0
    ways = []
    for w in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
        refs = [nd.get("ref") for nd in w.iter("nd") if nd.get("ref") in nodes]
        if len(refs) < 2:
            continue
        xy = np.array([((nodes[r][1] - lon0) * kx, (nodes[r][0] - lat0) * ky) for r in refs])
        ways.append({"tags": tags, "xy": xy})
    return {"lat0": lat0, "lon0": lon0, "kx": kx, "ky": ky, "ways": ways}


def ll_to_en(osm, lat, lon):
    return np.array([(lon - osm["lon0"]) * osm["kx"], (lat - osm["lat0"]) * osm["ky"]])


def en_to_ll(osm, e, n):
    return osm["lat0"] + n / osm["ky"], osm["lon0"] + e / osm["kx"]


def find_anchor(session_dir, cfg):
    a = (cfg.get("georef") or {}).get("anchor")
    if a:
        return a, "config"
    d = os.path.abspath(session_dir) if session_dir else None
    while d:
        p = os.path.join(d, "geo_anchor.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f), p
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return None, None


def _densify(P, step=1.0):
    out = []
    for a, c in zip(P[:-1], P[1:]):
        n = max(1, int(np.linalg.norm(c - a) / step))
        out += [a + (c - a) * k / n for k in range(n)]
    out.append(P[-1])
    return np.array(out)


def landmark_xy(layout, name, run_dir=None):
    cl = np.asarray(layout["road"]["centerline"])[:, :2]
    if name == "drive_start" and run_dir:
        # first pose of the recording (before the road model trims its ends): capture-specific, see site_anchor
        tr = np.loadtxt(os.path.join(run_dir, "trajectory_leveled.csv"), delimiter=",", skiprows=1)
        return tr[0, 1:3]
    if name == "road_start":
        return cl[0]
    if name == "road_end":
        return cl[-1]
    if name == "bridge":
        ov = [o for o in layout["objects"] if o["type"] == "overhead"]
        return np.asarray(ov[0]["center"][:2]) if ov else None
    return None


def _rot(psi):
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s], [s, c]])


def rotate_layout(layout, psi):
    """Rotate every planar coordinate of the layout by psi about the origin (z untouched)."""
    R = _rot(psi)

    def p2(p):
        q = R @ np.asarray(p[:2], float)
        return [round(float(q[0]), 3), round(float(q[1]), 3)] + list(p[2:])

    road = layout["road"]
    road["centerline"] = [p2(p) for p in road["centerline"]]
    for o in layout["objects"]:
        if "center" in o:
            o["center"] = p2(o["center"])
        if "axis" in o:
            a = R @ np.asarray(o["axis"][:2], float)
            o["axis"] = [round(float(a[0]), 4), round(float(a[1]), 4)]
        for k in ("footprint", "polyline"):
            if k in o:
                o[k] = [p2(p) for p in o[k]]
    return layout


def rotate_reference_views(path, psi):
    if not os.path.exists(path):
        return
    refs = json.load(open(path, encoding="utf-8"))
    Rz = np.eye(3)
    Rz[:2, :2] = _rot(psi)
    for r in refs:
        r["C"] = (Rz @ np.asarray(r["C"])).tolist()
        r["R_cw"] = (np.asarray(r["R_cw"]) @ Rz.T).tolist()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(refs, f, indent=1)


def _street_near(osm, pt, radius=80.0, bearing_deg=None):
    """Road near pt: with a travel bearing, the one whose local direction best matches it (an anchor on a junction
    touches several roads: LESSONS #36); otherwise the one with the most geometry nearby."""
    if bearing_deg is not None:
        want = math.radians(90.0 - float(bearing_deg))
        best, best_cost = None, 1e9
        groups = {}
        for w in osm["ways"]:
            tg = w["tags"]
            if "highway" not in tg or tg.get("highway") in ("footway", "path", "steps", "cycleway", "service"):
                continue
            groups.setdefault(tg.get("name:en") or tg.get("name") or f"_{id(w)}", []).append(w)
        for key, ws in groups.items():
            P = np.vstack([_densify(w["xy"]) for w in ws])
            near = P[np.linalg.norm(P - pt, axis=1) < max(radius, 150.0)]
            if len(near) < 10 or np.min(np.linalg.norm(P - pt, axis=1)) > radius:
                continue
            ev, evec = np.linalg.eigh(np.cov((near - near.mean(0)).T))
            ang = math.atan2(evec[1, -1], evec[0, -1])
            dev = abs(math.atan2(math.sin(2 * (ang - want)), math.cos(2 * (ang - want)))) / 2  # direction mod 180
            cost = dev + (0.0 if not key.startswith("_") else 0.05)
            if cost < best_cost:
                best, best_cost = (key, ws, P), cost
        if best is not None:
            key, ws, P = best
            tg = ws[0]["tags"]
            return {"name_en": tg.get("name:en") or tg.get("name") or "", "name": tg.get("name") or "", "pts": P}
    best, best_n = None, 0
    groups = {}
    for w in osm["ways"]:
        t = w["tags"]
        if "highway" not in t or t.get("highway") in ("footway", "path", "steps", "cycleway"):
            continue
        key = t.get("name:en") or t.get("name") or f"_{t.get('highway')}"
        groups.setdefault(key, []).append(w)
    for key, ws in groups.items():
        P = np.vstack([_densify(w["xy"]) for w in ws])
        n = int(np.sum(np.linalg.norm(P - pt, axis=1) < radius))
        if n > best_n and not key.startswith("_service"):
            best, best_n = (key, ws, P), n
    if best is None:
        return None
    key, ws, P = best
    t = ws[0]["tags"]
    return {"name_en": t.get("name:en") or t.get("name") or "", "name": t.get("name") or "", "pts": P}


def georeference(layout, osm, anchor, cfg=None, run_dir=None):
    """Return (info, psi, T) where map_EN = R(psi) @ local + T, or info with status != 'anchored'."""
    info = {"osm": True}
    if not anchor:
        info.update({"status": "unanchored",
                     "reason": "no geo_anchor.json: along-street position is ambiguous without GPS (LESSONS #33)"})
        return info, None, None
    lm = anchor.get("landmark", "bridge")
    lx = landmark_xy(layout, lm, run_dir)
    if lx is None:
        info.update({"status": "failed", "reason": f"landmark '{lm}' not detected in this capture"})
        return info, None, None
    a_en = ll_to_en(osm, float(anchor["lat"]), float(anchor["lon"]))
    st = _street_near(osm, a_en, bearing_deg=anchor.get("drive_bearing_deg"))
    if st is None:
        info.update({"status": "failed", "reason": "no OSM road within 80 m of the anchor"})
        return info, None, None
    # street direction near the anchor (PCA)
    P = st["pts"][np.linalg.norm(st["pts"] - a_en, axis=1) < 200.0]
    ev, evec = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    phi = math.atan2(evec[1, -1], evec[0, -1])
    cl = np.asarray(layout["road"]["centerline"])[:, :2]
    d = cl[-1] - cl[0]  # centre-line runs in driving order
    th = math.atan2(d[1], d[0])
    cands = [phi - th, phi + math.pi - th]
    tree = cKDTree(st["pts"])

    def fit(psi):
        T = a_en - _rot(psi) @ lx
        clw = cl @ _rot(psi).T + T
        dist = tree.query(clw)[0]
        return T, float(np.sqrt(np.mean(dist ** 2)))

    fits = [(psi,) + fit(psi) for psi in cands]
    if anchor.get("drive_bearing_deg") is not None:
        want = math.radians(90.0 - float(anchor["drive_bearing_deg"]))  # compass bearing -> ENU angle
        psi, T, rms = min(fits, key=lambda f: abs(math.atan2(math.sin(th + f[0] - want), math.cos(th + f[0] - want))))
        heading_src = "drive_bearing_deg"
    else:
        fits.sort(key=lambda f: f[2])
        psi, T, rms = fits[0]
        heading_src = "osm_fit"
        if fits[1][2] < 1.15 * fits[0][2]:
            info["heading_ambiguous"] = True
    lat_o, lon_o = en_to_ll(osm, T[0], T[1])
    info.update({"status": "anchored", "anchor": anchor, "landmark_local_xy": [round(float(v), 3) for v in lx],
                 "yaw_deg": round(math.degrees(psi), 3), "heading_from": heading_src,
                 "origin_lat": round(lat_o, 8), "origin_lon": round(lon_o, 8),
                 "osm_road_rms_m": round(rms, 2), "road_name_en": st["name_en"], "road_name": st["name"],
                 "proj": f"+proj=tmerc +lat_0={lat_o:.8f} +lon_0={lon_o:.8f} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"})
    return info, psi, T


def _poly_contains(poly, pts):
    from matplotlib.path import Path
    return Path(poly).contains_points(pts)


def add_osm_names_and_context(layout, osm, T, road_name_en, max_dist=120.0):
    """After the layout is in the ENU-aligned map frame: name LiDAR buildings inside OSM outlines and add OSM
    buildings the LiDAR never reached (outside every LiDAR block, within max_dist of the road) as context."""
    cl = np.asarray(layout["road"]["centerline"])[:, :2]
    ctree = cKDTree(cl)
    lidar_b = [o for o in layout["objects"] if o["type"] == "building"]
    added, named = 0, 0
    for w in osm["ways"]:
        t = w["tags"]
        if "building" not in t:
            continue
        poly = w["xy"] - T  # OSM EN -> map frame (map = EN - T after rotation)
        if np.allclose(poly[0], poly[-1]):
            poly = poly[:-1]
        if len(poly) < 3:
            continue
        nm = t.get("name:en") or t.get("name") or ""
        inside = [o for o in lidar_b if _poly_contains(poly, np.asarray([o["center"][:2]]))[0]]
        for o in inside:
            if nm:
                o["name"] = nm
                named += 1
        if inside or float(ctree.query(poly.mean(0))[0]) > max_dist:
            continue
        lv = t.get("building:levels")
        h = float(t.get("height", "0").split()[0] or 0) or (float(lv) * LEVEL_H if lv else 12.0)
        c = poly.mean(0)
        ev, evec = np.linalg.eigh(np.cov((poly - c).T))
        ax = evec[:, -1]
        layout["objects"].append({"type": "building", "source": "osm", "name": nm, "style": "closed",
                                  "center": [round(float(c[0]), 3), round(float(c[1]), 3)],
                                  "axis": [round(float(ax[0]), 4), round(float(ax[1]), 4)],
                                  "length": 0.0, "width": 0.0, "height": round(h, 2), "floors": int(max(1, round(h / 3.2))),
                                  "ground_z": None, "footprint": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in poly]})
        added += 1
    layout["road"]["name"] = road_name_en
    return {"osm_buildings_added": added, "lidar_buildings_named": named}


def render_osm_overlay(out_png, layout, osm, T, scale=3.0, margin=60.0):
    """Top-down check image: OSM (grey roads, blue parking, green buildings) under the geo-referenced map (dark road,
    orange LiDAR buildings, magenta bridge, red drive start)."""
    import cv2
    cl = np.asarray(layout["road"]["centerline"])[:, :2] + T
    lo, hi = cl.min(0) - margin, cl.max(0) + margin
    W, H = int((hi[0] - lo[0]) * scale), int((hi[1] - lo[1]) * scale)
    img = np.full((H, W, 3), 245, np.uint8)

    def px(P):
        P = np.asarray(P, float)
        return np.column_stack([(P[:, 0] - lo[0]) * scale, H - (P[:, 1] - lo[1]) * scale]).astype(np.int32)

    for w in osm["ways"]:
        tg, q = w["tags"], px(w["xy"])
        if "building" in tg:
            cv2.polylines(img, [q], True, (90, 170, 90), 2)
        elif tg.get("amenity") == "parking":
            cv2.polylines(img, [q], True, (200, 150, 60), 1)
        elif "highway" in tg:
            cv2.polylines(img, [q], False, (150, 150, 150), 6 if tg.get("name:en") or tg.get("name") else 3)
    ov = img.copy()
    for rd, col in [(layout["road"], (60, 60, 60))] + [(r, (110, 60, 60)) for r in layout.get("roads_extra", [])]:
        c_ = np.asarray(rd["centerline"])[:, :2] + T
        hw = 0.5 * float(rd["mean_width_m"])
        t_ = np.gradient(c_, axis=0)
        t_ /= np.linalg.norm(t_, axis=1, keepdims=True) + 1e-9
        n_ = np.column_stack([-t_[:, 1], t_[:, 0]])
        cv2.fillPoly(ov, [px(np.vstack([c_ + n_ * hw, (c_ - n_ * hw)[::-1]]))], col)
    img = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
    for o in layout["objects"]:
        if o["type"] == "building" and "footprint" in o:
            col = (90, 170, 90) if o.get("source") == "osm" else (40, 120, 230)
            cv2.polylines(img, [px(np.asarray(o["footprint"])[:, :2] + T)], True, col, 2)
        elif o["type"] == "overhead":
            c, ax = np.asarray(o["center"][:2]) + T, np.asarray(o["axis"][:2])
            pr = np.array([-ax[1], ax[0]])
            box = [c + ax * a * o["length"] / 2 + pr * b * o["width"] / 2 for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            cv2.polylines(img, [px(box)], True, (200, 0, 200), 2)
    for txt, y in (("OSM: grey roads, blue parking, green buildings", 22),
                   ("MAP: dark = measured carriageway, dark blue = fused opposite carriageway, orange LiDAR buildings, magenta bridge", 44)):
        cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, img)


def run_georef(layout_json, run_dir, session_dir, cfg):
    """Stage-4 hook: geo-reference the saved layout in place. Writes geo_reference.json; returns the info dict."""
    osm_path = find_osm(session_dir)
    out = os.path.join(run_dir, "geo_reference.json")
    if not osm_path:
        info = {"osm": False, "status": "no_osm"}
    else:
        osm = parse_osm(osm_path)
        layout = json.load(open(layout_json, encoding="utf-8"))
        anchor, src = find_anchor(session_dir, cfg)
        mat_pre = (cfg.get("_runtime") or {}).get("traj_path")
        hyps = uturn_hypotheses(layout, osm, detect_uturn(mat_pre, os.path.join(run_dir, "origin_offset.json")))
        if anchor and anchor.get("hypothesis"):
            pick = [h for h in hyps if h["id"] == int(anchor["hypothesis"])]
            if pick:
                h = pick[0]
                lat_c, lon_c = h["bridge_lat_lon"] if "bridge_lat_lon" in h else h["uturn_lat_lon"]
                anchor = {"landmark": "bridge" if "bridge_lat_lon" in h else "road_end", "lat": lat_c, "lon": lon_c,
                          "drive_bearing_deg": h["drive_bearing_deg"], "from_hypothesis": h["id"]}
        info, psi, T = georeference(layout, osm, anchor, cfg, run_dir)
        if info["status"] != "anchored" and hyps:
            info["hypotheses"] = hyps
            info["reason"] = (info.get("reason", "") + f"; {len(hyps)} placements fit the U-turn + OSM crossovers: "
                              "confirm one with geo_anchor.json {\"hypothesis\": N}")
        info["osm_file"] = osm_path
        if src:
            info["anchor_source"] = src
        if info["status"] == "anchored":
            rotate_layout(layout, psi)
            rotate_reference_views(os.path.join(run_dir, "reference_views.json"), psi)
            info.update(add_osm_names_and_context(layout, osm, T, info["road_name_en"]))
            # a site-level anchor (fixed landmark, not this recording's start) that later captures can reuse
            br = landmark_xy(layout, "bridge")  # layout is already in the ENU map frame here
            if br is not None:
                lat_b, lon_b = en_to_ll(osm, *(np.asarray(br) + T))
                info["site_anchor"] = {"landmark": "bridge", "lat": round(lat_b, 7), "lon": round(lon_b, 7),
                                       "_note": "derived; copy to the site folder as geo_anchor.json for future captures"}
            layout["geo"] = {k: info[k] for k in ("origin_lat", "origin_lon", "yaw_deg", "proj", "road_name_en", "road_name")}
            try:
                info["parking"] = fuse_parking_structures(layout, osm, T, run_dir)
            except Exception as e:
                info["parking_error"] = repr(e)
            try:
                info["fusion"] = fuse_carriageways(layout, osm, T, run_dir, (cfg.get("_runtime") or {}).get("traj_path"))
            except Exception as e:
                info["fusion_error"] = repr(e)
            try:
                render_osm_overlay(os.path.join(run_dir, "qa_osm_overlay.png"), layout, osm, T)
            except Exception as e:  # a QA picture must never break the run
                info["overlay_error"] = str(e)
            cnt = {}
            for o in layout["objects"]:
                cnt[o["type"]] = cnt.get(o["type"], 0) + 1
            layout["counts"].update({k: v for k, v in cnt.items()})
            with open(layout_json, "w", encoding="utf-8") as f:
                json.dump(layout, f, indent=1)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False, default=float)
    return info


# ------------------------------------------------------------------------- U-turn hypotheses (no anchor yet)

def detect_uturn(mat_pre_path, origin_offset_json, min_turn_deg=150.0, window_m=30.0):
    """A U-turn on a divided street can only happen at a crossover: find it in the raw FAST-LIO track (XY stays
    usable a while after the SLAM guard's cut). Returns (uturn_local_xy, outbound_dir_local) or None."""
    from pipeline.io_utils import load_fastlio_mat_pre
    if not (mat_pre_path and os.path.exists(mat_pre_path) and os.path.exists(origin_offset_json)):
        return None
    m = load_fastlio_mat_pre(mat_pre_path)
    o = json.load(open(origin_offset_json, encoding="utf-8"))
    p = (m["xyz"] @ np.asarray(o["rotation_matrix"]).T - np.asarray(o["offset_xyz"]))[:, :2]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    grid = np.arange(0.0, s[-1], 1.0)
    q = np.column_stack([np.interp(grid, s, p[:, 0]), np.interp(grid, s, p[:, 1])])
    hd = np.arctan2(*np.gradient(q, axis=0)[:, ::-1].T)
    w = int(window_m)
    for i in range(10, len(q) - w):
        d = math.degrees(abs(math.atan2(math.sin(hd[i + w] - hd[i]), math.cos(hd[i + w] - hd[i]))))
        if d > min_turn_deg:
            apex = q[i:i + w][np.argmax(np.linalg.norm(q[i:i + w] - q[i], axis=1))]
            out = q[i] - q[max(0, i - 40)]
            return apex, out / (np.linalg.norm(out) + 1e-9)
    return None


def osm_crossovers(osm, street_name):
    ways = [w for w in osm["ways"] if (w["tags"].get("name:en") or w["tags"].get("name")) == street_name]
    if len(ways) < 2:
        return []
    trees = [cKDTree(_densify(w["xy"])) for w in ways]
    out = []
    for w in osm["ways"]:
        if "highway" not in w["tags"] or any(w is s for s in ways) or len(w["xy"]) > 3:
            continue
        e0, e1 = w["xy"][0], w["xy"][-1]
        hits0 = [k for k, tr in enumerate(trees) if tr.query(e0)[0] < 1.0]
        hits1 = [k for k, tr in enumerate(trees) if tr.query(e1)[0] < 1.0]
        if hits0 and hits1 and set(hits0) != set(hits1):
            out.append(0.5 * (e0 + e1))
    for w in ways:  # carriageway ends that meet the other carriageway
        for e in (w["xy"][0], w["xy"][-1]):
            if sum(tr.query(e)[0] < 1.0 for tr in trees) >= 2 and not any(np.linalg.norm(e - c) < 5 for c in out):
                out.append(e)
    return out


def uturn_hypotheses(layout, osm, uturn, street_name=None, max_rms=8.0):
    """Each OSM crossover x each travel direction -> a candidate placement (yaw, T) with its road-fit RMS and where
    the detected bridge would be. The user confirms one number in geo_anchor.json ({"hypothesis": k})."""
    if uturn is None:
        return []
    apex, out_dir = uturn
    names = {}
    for w in osm["ways"]:
        nm = w["tags"].get("name:en") or w["tags"].get("name")
        if nm and "highway" in w["tags"]:
            names[nm] = names.get(nm, 0) + 1
    street_name = street_name or (max(names, key=names.get) if names else None)
    if not street_name:
        return []
    P = np.vstack([_densify(w["xy"]) for w in osm["ways"] if (w["tags"].get("name:en") or w["tags"].get("name")) == street_name])
    tree = cKDTree(P)
    cl = np.asarray(layout["road"]["centerline"])[:, :2]
    br = landmark_xy(layout, "bridge")
    hyps = []
    for c in osm_crossovers(osm, street_name):
        loc = P[np.linalg.norm(P - c, axis=1) < 120]
        if len(loc) < 5:
            continue
        ev, evec = np.linalg.eigh(np.cov((loc - loc.mean(0)).T))
        for sgn in (1, -1):
            u = evec[:, -1] * sgn
            psi = math.atan2(u[1], u[0]) - math.atan2(out_dir[1], out_dir[0])
            Rm = _rot(psi)
            T = c - Rm @ apex
            rms = float(np.sqrt(np.mean(np.minimum(tree.query(cl @ Rm.T + T)[0], 50.0) ** 2)))
            if rms > max_rms:
                continue
            h = {"yaw_deg": round(math.degrees(psi), 3), "T": [round(float(v), 3) for v in T], "osm_road_rms_m": round(rms, 2),
                 "uturn_lat_lon": [round(v, 7) for v in en_to_ll(osm, *c)],
                 "drive_bearing_deg": round((90.0 - math.degrees(math.atan2(u[1], u[0]))) % 360.0, 1)}
            if br is not None:
                h["bridge_lat_lon"] = [round(v, 7) for v in en_to_ll(osm, *(Rm @ br + T))]
            hyps.append(h)
    for k, h in enumerate(hyps, 1):
        h["id"] = k
    return hyps


# ------------------------------------------------------------------ OSM x LiDAR fusion: carriageways & lane directions

def _road_frame(cl):
    t_ = np.gradient(cl, axis=0)
    t_ /= np.linalg.norm(t_, axis=1, keepdims=True) + 1e-9
    return t_, np.column_stack([-t_[:, 1], t_[:, 0]])


def fuse_carriageways(layout, osm, T, run_dir, mat_pre_path, lane_width_m=3.5):
    """Who decides what (LESSONS #37):
    * OSM decides topology: the measured carriageway's direction (oneway) and whether a parallel opposite carriageway
      exists, and its name.
    * LiDAR decides geometry: the opposite carriageway's edges are measured from ground / curb returns (OSM drew it
      ~6 m off on KAU); the vehicle's own return leg, if any, must lie inside it.
    * Fallback when LiDAR saw nothing: OSM offset with the measured carriageway's width, flagged source=osm_only."""
    from pipeline.io_utils import load_ply
    from pipeline.stages.s4_game_layout import make_road_surface_fn
    road = layout["road"]
    cl = np.asarray(road["centerline"], float)
    cxy = cl[:, :2]
    t_, n_ = _road_frame(cxy)
    travel = cxy[-1] - cxy[0]
    out = {}
    # OSM ways of the same street near the measured road, with their oneway direction vs. our travel direction
    name = road.get("name") or ""
    same = [w for w in osm["ways"] if (w["tags"].get("name:en") or w["tags"].get("name")) == name and name]
    tree = cKDTree(cxy)
    best_own, best_other = None, None
    for w in same:
        P = _densify(w["xy"], 2.0) - T
        d, j = tree.query(P)
        k = (j > 2) & (j < len(cxy) - 3) & (d < 30)
        if k.sum() < 5:
            continue
        lat = float(np.median(np.einsum("ij,ij->i", P[k] - cxy[j[k]], n_[j[k]])))
        wdir = P[-1] - P[0]
        same_dir = float(np.dot(wdir, travel)) > 0
        rec = {"lat": lat, "oneway": w["tags"].get("oneway") in ("yes", "1", "true"), "same_dir": same_dir}
        if abs(lat) < 4.0 and (best_own is None or abs(lat) < abs(best_own["lat"])):
            best_own = rec
        elif abs(lat) >= 4.0 and (best_other is None or abs(lat) < abs(best_other["lat"])):
            best_other = rec
    width = float(road["mean_width_m"])
    if best_own and best_own["oneway"]:
        road["oneway"] = True
        road["lanes"] = int(max(1, round(width / lane_width_m)))
        out["measured_oneway"] = True
    if not (best_other and best_other["oneway"] and not best_other["same_dir"]):
        return out
    side = 1.0 if best_other["lat"] > 0 else -1.0
    # LiDAR lateral profile on that side
    xyz, _, _ = load_ply(os.path.join(run_dir, "clean_cloud.ply"))
    psi = math.radians(layout["geo"]["yaw_deg"])
    xy = xyz[:, :2] @ _rot(psi).T
    hag = xyz[:, 2] - make_road_surface_fn(road)(xy)
    d, j = tree.query(xy)
    inside = (j > 3) & (j < len(cxy) - 4)
    lat = side * np.einsum("ij,ij->i", xy - cxy[j], n_[j])
    own_edge = float(np.median(np.asarray(road["left_width"] if side > 0 else road["right_width"])))
    bins = np.arange(own_edge, own_edge + 30.0, 0.5)
    ground, low = [], []
    for b in bins:
        m = inside & (lat >= b) & (lat < b + 0.5)
        n = max(int(m.sum()), 1)
        ground.append(float(np.sum(m & (hag > -0.4) & (hag < 0.2))) / n)
        low.append(float(np.sum(m & (hag >= 0.2) & (hag < 1.5))) / n)
    ground, low = np.array(ground), np.array(low)
    # return-leg evidence (vehicle drove there): lateral offsets of the raw track away from the U-turn
    track = None
    ut = detect_uturn(mat_pre_path, os.path.join(run_dir, "origin_offset.json"))
    if ut is not None:
        from pipeline.io_utils import load_fastlio_mat_pre
        m = load_fastlio_mat_pre(mat_pre_path)
        o = json.load(open(os.path.join(run_dir, "origin_offset.json"), encoding="utf-8"))
        p = (m["xyz"] @ np.asarray(o["rotation_matrix"]).T - np.asarray(o["offset_xyz"]))[:, :2] @ _rot(psi).T
        apex = _rot(psi) @ ut[0]
        dd, jj = tree.query(p)
        lt = side * np.einsum("ij,ij->i", p - cxy[jj], n_[jj])
        # only poses recorded before FAST-LIO broke (guard pass-1 window): later XY has drifted (LESSONS #37)
        t_ok = o.get("slam_guard", {}).get("kept_time_s", [0, 1e9])[1]
        sel = (lt > own_edge) & (np.linalg.norm(p - apex, axis=1) > 25.0) & (jj > 3) & (jj < len(cxy) - 4) & (m["t"] <= t_ok)
        if sel.sum() > 20:
            track = np.percentile(lt[sel], [10, 50, 90])
    # separator: where our carriageway's ground ends (ground fraction < 0.15); a few low (0.2-1.5 m) returns there
    # with an occlusion shadow behind them = a line of barrier blocks (user-confirmed stone blocks on KAU)
    k0 = int(np.argmax(ground < 0.15)) if np.any(ground < 0.15) else 0
    sep_from = float(bins[k0])
    shadow = (ground[k0:k0 + 8] < 0.05).sum() >= 4
    sep_low = float(np.max(low[max(0, k0 - 2):k0 + 4])) if len(low) else 0.0
    sep_type = "barrier_blocks" if (shadow and sep_low > 0.03) else "curb"
    sep_w = 0.8
    inner = max(sep_from + sep_w, own_edge + sep_w)
    if track is not None:
        inner = max(inner, min(float(track[0]) - 1.5, inner + 2.0))
    # far edge: the strongest curb/hedge band (low obstacles) after ground evidence, within 1.5x our width
    far = None
    start = max(inner + 3.0, float(track[2]) + 1.0 if track is not None else inner + 3.0)
    lim = inner + 1.5 * width
    seen, cand = False, []
    for b, g, lo in zip(bins, ground, low):
        if b < inner or b > lim:
            continue
        seen |= g > 0.15
        if b >= start and seen and lo >= 0.12:
            cand.append((lo, float(b)))
    if cand:
        # divided streets are near-symmetric: prefer the curb closest to (inner + our width); a strong band further
        # out is usually the parking-lot edge (LESSONS #37)
        expect = inner + width
        far = max(cand, key=lambda c: c[0] * math.exp(-((c[1] - expect) / 3.0) ** 2))[1]
        if not (0.6 * width <= far - inner <= 1.4 * width):
            far = None
    osm_center = abs(best_other["lat"])
    if far is not None and far - inner > 3.0:
        src, w2, c2 = "lidar_edges" + ("+return_track" if track is not None else ""), far - inner, 0.5 * (inner + far)
    else:
        src, w2 = ("lidar_inner+symmetric_width" if track is not None else "osm_only"), width
        c2 = max(osm_center, inner + 0.5 * width)  # never overlap the measured carriageway
    off = side * c2
    ncl = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(z), 3)]
           for p, z in zip(cxy + n_ * off, cl[:, 2])][::-1]  # reversed: the opposite direction of travel
    half = 0.5 * w2
    road["separator"] = {"side": "left" if side > 0 else "right", "type": sep_type,
                         "from_m": round(sep_from, 2), "to_m": round(inner, 2)}
    layout["roads_extra"] = [{"name": name, "oneway": True, "direction": "opposite", "source": src,
                              "centerline": ncl, "left_width": [round(half, 3)] * len(ncl),
                              "right_width": [round(half, 3)] * len(ncl), "mean_width_m": round(w2, 3),
                              "lanes": int(max(1, round(w2 / lane_width_m))), "length_m": road.get("length_m")}]
    # drop small props that would sit on the new carriageway (trees / shrubs / bollards / walls / piers)
    band = (min(off - side * half, off + side * half), max(off - side * half, off + side * half))
    keep = []
    for o in layout["objects"]:
        if o["type"] in ("tree", "shrub", "bollard", "wall", "barrier", "pier", "pole"):
            dd, jj = tree.query(np.asarray(o["center"][:2]))
            ll = float(np.dot(np.asarray(o["center"][:2]) - cxy[jj], n_[jj]))
            if band[0] + 0.3 < ll < band[1] - 0.3 and 3 < jj < len(cxy) - 4:
                continue
        keep.append(o)
    out.update({"separator": road["separator"], "opposite_carriageway": {"source": src, "center_offset_m": round(off, 2), "width_m": round(w2, 2),
                                         "inner_edge_m": round(inner, 2), "far_edge_m": None if far is None else round(far, 2),
                                         "osm_center_offset_m": round(best_other["lat"], 2),
                                         "osm_error_m": round(abs(off - best_other["lat"]), 2),
                                         "return_track_p10_50_90": None if track is None else [round(float(v), 2) for v in track],
                                         "objects_removed": len(layout["objects"]) - len(keep)}})
    layout["objects"] = keep
    return out


def fuse_parking_structures(layout, osm, T, run_dir, min_cover=0.2, min_tall=0.5):
    """OSM amenity=parking says WHERE a car park is (and its outline), not whether it is a surface lot or a
    multi-storey building. LiDAR decides: if returns cover the outline and most are > 2.5 m above the road, it is a
    parking structure -> one building with the OSM outline and the LiDAR height; LiDAR fragments inside it (trees,
    walls, canopies, shrubs) are replaced (LESSONS #40)."""
    from matplotlib.path import Path
    from pipeline.io_utils import load_ply
    from pipeline.stages.s4_game_layout import make_road_surface_fn
    xyz, _, _ = load_ply(os.path.join(run_dir, "clean_cloud.ply"))
    xy = xyz[:, :2] @ _rot(math.radians(layout["geo"]["yaw_deg"])).T
    hag = xyz[:, 2] - make_road_surface_fn(layout["road"])(xy)
    out = []
    for w in osm["ways"]:
        tg = w["tags"]
        if tg.get("amenity") != "parking":
            continue
        osm_surface = tg.get("parking") in ("surface", "street_side", "lane")
        poly = w["xy"] - T
        if np.allclose(poly[0], poly[-1]):
            poly = poly[:-1]
        path = Path(poly)
        m = path.contains_points(xy)
        if m.sum() < 500:
            continue
        # coverage: fraction of the outline's 2 m cells that hold any LiDAR return
        lo, hi = poly.min(0), poly.max(0)
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0], 2.0) + 1, np.arange(lo[1], hi[1], 2.0) + 1)
        cells = np.column_stack([gx.ravel(), gy.ravel()])
        cells = cells[path.contains_points(cells)]
        hit = set(map(tuple, np.floor((xy[m] - lo) / 2.0).astype(int)))
        cover = len(hit) / max(len(cells), 1)
        h = hag[m]
        tall = float(np.mean(h > 2.5))
        rec = {"osm_way": tg.get("name") or "parking", "lidar_points": int(m.sum()), "coverage": round(cover, 2),
               "tall_fraction": round(tall, 2)}
        if osm_surface:
            # OSM explicitly says open-air: never overrule it silently; report a conflict if LiDAR disagrees
            rec["decision"] = "osm_surface" + ("_CONFLICT_lidar_tall" if cover >= min_cover and tall >= min_tall else "")
            out.append(rec)
            continue
        if cover >= min_cover and tall >= min_tall:
            # roof level: 85th percentile of the elevated returns (95th picks up trees / lamp posts / the arch)
            height = float(np.clip(np.percentile(h[h > 2.5], 85), 3.0, 30.0))
            keep = []
            for o in layout["objects"]:
                if o["type"] in ("tree", "shrub", "wall", "canopy", "pole", "bollard", "barrier", "building") and \
                        path.contains_point(o["center"][:2]):
                    continue
                keep.append(o)
            removed = len(layout["objects"]) - len(keep)
            c = poly.mean(0)
            ev, evec = np.linalg.eigh(np.cov((poly - c).T))
            ax = evec[:, -1]
            keep.append({"type": "building", "source": "osm+lidar", "name": tg.get("name") or "Parking structure",
                         "style": "open_deck", "center": [round(float(c[0]), 3), round(float(c[1]), 3)],
                         "axis": [round(float(ax[0]), 4), round(float(ax[1]), 4)], "length": 0.0, "width": 0.0,
                         "height": round(height, 2), "floors": int(max(1, round(height / 3.2))), "ground_z": None,
                         "footprint": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in poly]})
            layout["objects"] = keep
            rec.update({"decision": "parking_structure", "height_m": round(height, 2), "lidar_objects_replaced": removed})
        else:
            rec["decision"] = "surface_or_unseen"
        out.append(rec)
    return out
