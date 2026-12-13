"""Game-ready outdoor CARLA map orchestration (Stages 1-7), shared by pipeline_game.py, pipeline.py and app.py.

Stage 1  s1_ingest_level      SLAM integrity guard + trajectory-anchored leveling (road at Z=0)
Stage 2  s2_denoise           voxel + SOR (CloudCompare CLI or NumPy)
Stage 3  s3_outdoor_segment   ground DTM + road/sidewalk/object layers
Stage 4  s4_game_layout       semantic scene_layout.json (road model, trees, poles, walls, bridge, ...)
Stage 5  s5_opendrive         .xodr from the modelled road centre-line (lanes match the asphalt)
Stage 6  blender_game_builder headless Blender -> _carla.fbx / .blend / _map.glb + Cycles QA renders
Stage 7  QA report + _CARLA_Package.zip

Every stage checkpoints into runs/<name>/manifest.json; re-runs skip finished stages unless forced.
"""

import json
import os
import shutil
import subprocess
import sys
import zipfile

from pipeline.io_utils import load_manifest, mark_stage_done
from pipeline.stages.s1_ingest_level import run_stage_1
from pipeline.stages.s2_denoise import run_stage_2
from pipeline.stages.s3_outdoor_segment import run_stage_3
from pipeline.stages.s4_game_layout import run_stage_4_game
from pipeline.stages.s5_opendrive import run_stage_5

STAGE_KEYS = {1: "g1_level", 2: "g2_denoise", 3: "g3_segment", 4: "g4_layout", 5: "g5_xodr", 6: "g6_blender", 7: "g7_package"}


def find_blender(cfg):
    exe = cfg.get("paths", {}).get("blender_exe", "")
    if exe and os.path.exists(exe):
        return exe
    found = shutil.which("blender")
    if found:
        return found
    root = r"C:\Program Files\Blender Foundation"
    if os.path.isdir(root):
        for d in sorted(os.listdir(root), reverse=True):
            cand = os.path.join(root, d, "blender.exe")
            if os.path.exists(cand):
                return cand
    return ""


REQUIRED_TEXTURES = ("asphalt", "asphalt_parking", "curb_saudi", "pavers", "facade_kau", "facade_parking", "facade_glass",
                     "plaster_wall", "concrete", "palm_bark", "palm_leaf", "shrub_leaf", "metal_galv", "shade_fabric",
                     "sand", "marking_paint")
REQUIRED_MODELS = ("palm_a", "palm_b", "palm_c", "street_light", "jersey_barrier", "shrub", "cypress", "broadleaf",
                   "bollard", "qcar2")


def ensure_assets(repo_dir, blender_exe):
    """Build the texture + 3D asset library when any required file is missing (deterministic, cached in assets/)."""
    tdir, mdir = os.path.join(repo_dir, "assets", "textures"), os.path.join(repo_dir, "assets", "models")
    if any(not os.path.exists(os.path.join(tdir, f"{n}_albedo.png")) for n in REQUIRED_TEXTURES):
        print("[Assets] Generating PBR texture library (assets/make_textures.py)...")
        subprocess.run([sys.executable, os.path.join(repo_dir, "assets", "make_textures.py")], check=True)
    if any(not os.path.exists(os.path.join(mdir, f"{n}.glb")) for n in REQUIRED_MODELS):
        print("[Assets] Building 3D asset library (assets/build_assets.py)...")
        subprocess.run([blender_exe, "--background", "--python", os.path.join(repo_dir, "assets", "build_assets.py")], check=True)


def _img_stats(path):
    try:
        import cv2
        im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if im is None:
            return None
        return float(im.mean()), float(im.std())
    except ImportError:
        from PIL import Image
        import numpy as _np
        a = _np.asarray(Image.open(path).convert("L"), dtype=float)
        return float(a.mean()), float(a.std())


def reference_compare(run_dir, grid=(4, 3)):
    """Real photo vs render from the same pose: mean CIE76 colour difference over a grid of cells below the
    horizon band (sky differs by time of day), plus a side-by-side image qa_reference_compare.png."""
    import cv2
    import numpy as np
    rj = os.path.join(run_dir, "reference_views.json")
    if not os.path.exists(rj):
        return None
    refs = json.load(open(rj, encoding="utf-8"))
    rows, dEs, cover = [], [], []
    for k, r in enumerate(refs):
        rp = os.path.join(run_dir, f"ref_render_{k}.png")
        real = cv2.imread(r["image"], cv2.IMREAD_COLOR)
        ren = cv2.imread(rp, cv2.IMREAD_COLOR)
        if real is None or ren is None:
            continue
        H, W = ren.shape[:2]
        g = np.asarray(r.get("wb_gains", [1, 1, 1]), np.float32)[::-1]  # gains are RGB, OpenCV is BGR
        real = np.clip(cv2.resize(real, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) * g, 0, 255).astype(np.uint8)
        lab_a = cv2.cvtColor(real.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
        lab_b = cv2.cvtColor(ren.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
        valid = ren.max(axis=2) > 4
        valid[: int(H * 0.40)] = False  # ignore sky / horizon band
        y0 = int(H * 0.40)
        # fraction of the lower image the render actually covers inside the fisheye circle (black = camera under
        # the surface or missing geometry; LESSONS #32)
        yy, xx = np.mgrid[0:H, 0:W]
        circle = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2 < 0.9
        circle[:y0] = False
        cover.append(float(valid[circle].mean()) if circle.any() else 0.0)
        for gy in range(grid[1]):
            for gx in range(grid[0]):
                ys = slice(y0 + gy * (H - y0) // grid[1], y0 + (gy + 1) * (H - y0) // grid[1])
                xs = slice(gx * W // grid[0], (gx + 1) * W // grid[0])
                m = valid[ys, xs]
                if m.sum() < 50:
                    continue
                dEs.append(float(np.linalg.norm(lab_a[ys, xs][m].mean(0) - lab_b[ys, xs][m].mean(0))))
        pan = np.hstack([real, ren])
        for txt, x in (("REAL (white-balanced)", 8), ("RENDER (same pose)", W + 8)):
            cv2.putText(pan, txt, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(pan, txt, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(pan)
    if not rows:
        return None
    cv2.imwrite(os.path.join(run_dir, "qa_reference_compare.png"), np.vstack(rows))
    return (round(float(np.mean(dEs)), 1) if dEs else None), (round(float(min(cover)), 3) if cover else 0.0)


def qa_gates(run_dir, run_name, want_video=False):
    """Numeric acceptance tests so a run can be judged without anyone looking at it.
    Returns (all_pass, rows); rows = [name, value, requirement, ok]. Written to qa_gates.json."""
    import numpy as np
    rows = []

    def gate(name, value, req, ok):
        rows.append({"gate": name, "value": value, "requirement": req, "pass": bool(ok)})

    oo = os.path.join(run_dir, "origin_offset.json")
    if os.path.exists(oo):
        d = json.load(open(oo, encoding="utf-8"))
        lv = d.get("leveling", {})
        iters = [lv[k] for k in sorted(lv) if k.startswith("iter")]
        last = iters[-1]["delta_deg"] if iters else 0.0
        gate("leveling_converged_deg", round(last, 3), "< 0.10", last < 0.10)
    lay_p = os.path.join(run_dir, "scene_layout.json")
    if os.path.exists(lay_p):
        L = json.load(open(lay_p, encoding="utf-8"))
        r = L["road"]
        cl = np.asarray(r["centerline"], float)
        st = np.asarray(r.get("station_m") or np.r_[0, np.cumsum(np.linalg.norm(np.diff(cl[:, :2], axis=0), axis=1))], float)
        gate("road_length_m", round(r["length_m"], 1), ">= 60", r["length_m"] >= 60)
        gate("road_width_m", round(r["mean_width_m"], 2), "5 .. 20", 5 <= r["mean_width_m"] <= 20)
        if len(cl) > 3 and cl.shape[1] > 2:
            z = cl[:, 2]
            win = max(1, int(round(10.0 / max(np.median(np.diff(st)), 1e-3))))
            grade = np.abs(z[win:] - z[:-win]) / np.maximum(st[win:] - st[:-win], 1e-3) if len(z) > win else np.array([0.0])
            bump = np.abs(np.diff(z, 2)) if len(z) > 2 else np.array([0.0])
            gate("road_max_grade", round(float(grade.max()), 3), "< 0.12 (10 m window)", grade.max() < 0.12)
            gate("road_max_bump_m", round(float(bump.max()), 3), "< 0.25 per station", bump.max() < 0.25)
        objs = L.get("objects", [])
        ov = [o for o in objs if o.get("type") == "overhead"]
        if ov:
            clr = min(o.get("clearance", 0) for o in ov)
            gate("bridge_clearance_m", clr, ">= 4.5", clr >= 4.5)
        bl = [o for o in objs if o.get("type") == "building"]
        hs = [o.get("height", 0) for o in bl]
        gate("buildings", len(bl), ">= 1, heights 2.5..60 m", bl and min(hs) >= 2.5 and max(hs) <= 60)
        trees = sum(1 for o in objs if o.get("type") in ("tree", "shrub"))
        gate("vegetation_items", trees, ">= 1", trees >= 1)
    for f in ("qa_road_view.png", "qa_bridge_view.png", "qa_overview.png", "qa_topdown.png"):
        fp = os.path.join(run_dir, f)
        s = _img_stats(fp) if os.path.exists(fp) else None
        ok = s is not None and s[1] > 12 and 15 < s[0] < 235
        gate(f"render_{f[3:-4]}", None if s is None else f"mean {s[0]:.0f} / std {s[1]:.0f}",
             "exists, not blank/burnt (std > 12, 15 < mean < 235)", ok)
    for f, mb in ((f"{run_name}_carla.fbx", 1.0), (f"{run_name}.xodr", 0.001)):
        fp = os.path.join(run_dir, f)
        sz = os.path.getsize(fp) / 1e6 if os.path.exists(fp) else 0
        gate(f"file_{f.split('.')[-1]}", f"{sz:.2f} MB", f">= {mb} MB", sz >= mb)
    gp = os.path.join(run_dir, "geo_reference.json")
    if os.path.exists(gp):
        g = json.load(open(gp, encoding="utf-8"))
        if g.get("status") == "anchored":
            # OSM street lines are approximate (and a dual carriageway is drawn as two lines), so allow a few metres
            gate("osm_road_fit_rms_m", g.get("osm_road_rms_m"), "< 8 (map road vs OSM street, after anchoring)",
                 (g.get("osm_road_rms_m") or 99) < 8)
            oc = (g.get("fusion") or {}).get("opposite_carriageway")
            if oc:
                lay_w = json.load(open(os.path.join(run_dir, "scene_layout.json"), encoding="utf-8"))["road"]["mean_width_m"]
                r = oc["width_m"] / max(lay_w, 0.1)
                gate("opposite_carriageway_width_ratio", round(r, 2), "0.6 .. 1.4 x measured carriageway (divided street)",
                     0.6 <= r <= 1.4)
        elif g.get("status") == "failed":
            gate("osm_georef", g.get("reason"), "anchor resolves", False)
    rc = reference_compare(run_dir)
    if rc is not None:
        dE, cov = rc
        gate("reference_render_coverage", cov, ">= 0.85 of the image below the horizon", cov >= 0.85)
        if dE is not None:
            gate("reference_colour_dE", dE, "< 30 (real photo vs render, same pose)", dE < 30)
    if want_video:
        fp = os.path.join(run_dir, "qa_drive_speedup.mp4")
        sz = os.path.getsize(fp) / 1e6 if os.path.exists(fp) else 0
        gate("drive_video", f"{sz:.2f} MB", "> 0.2 MB", sz > 0.2)
    all_ok = all(r["pass"] for r in rows)
    with open(os.path.join(run_dir, "qa_gates.json"), "w", encoding="utf-8") as f:
        json.dump({"pass": all_ok, "gates": rows}, f, indent=2)
    return all_ok, rows


def write_qa_report(run_dir, run_name, meta, gates=None):
    lv = meta.get("level", {})
    guard = lv.get("slam_guard", {})
    lay = meta.get("layout", {})
    xo = meta.get("xodr", {})
    lines = [f"# {run_name} - Game Map QA Report", ""]
    if gates is not None:
        ok, rows = gates
        lines += [f"## Verdict: {'PASS' if ok else 'FAIL'} (automatic gates, see qa_gates.json)", "",
                  "| Gate | Value | Requirement | Result |", "|---|---|---|---|"]
        lines += [f"| {r['gate']} | {r['value']} | {r['requirement']} | {'PASS' if r['pass'] else '**FAIL**'} |" for r in rows]
        lines.append("")
    lines += [
        "## 1. SLAM integrity & leveling (Stage 1)",
        f"- Leveling method: trajectory-corridor ({lv.get('leveling', {}).get('coarse_source', '?')} coarse + corridor RANSAC/SVD refine)",
        f"- Tilt corrected: **{lv.get('tilt_deg', 0):.2f} deg** (FAST-LIO gravity estimate said {lv.get('leveling', {}).get('gravity_tilt_deg', float('nan')):.1f} deg)",
        f"- Trajectory Z span after leveling: {lv.get('trajectory_z_span_m')}",
        f"- SLAM guard applied: {guard.get('applied')} - kept {guard.get('kept_path_m', 0):.0f} m of {guard.get('total_path_m', 0):.0f} m driven "
        f"(pass 2: {guard.get('pass2', {}).get('kept_path_m', 'n/a')})",
        f"- Points kept / input: {lv.get('leveled_points', 0):,} / {lv.get('input_points', 0):,}",
        "",
        "## 2. Scene layout (Stage 4)",
        f"- Road: {lay.get('road_length_m', 0):.0f} m long, {lay.get('road_width_m', 0):.1f} m wide",
        "- Objects: " + ", ".join(f"{k}={v}" for k, v in sorted(lay.items()) if k not in ("road_length_m", "road_width_m")),
        "",
        "## 3. OpenDRIVE (Stage 5)",
        f"- {xo.get('roads')} linked road segments, {xo.get('total_length_m')} m, lane width {xo.get('lane_width_m')} m",
        "",
        "## 4. Renders (Stage 6)",
        "| View | File |",
        "|---|---|",
    ]
    for f in ("qa_road_view.png", "qa_bridge_view.png", "qa_overview.png", "qa_topdown.png", "qa_drive_speedup.mp4", "layout_preview.png"):
        if os.path.exists(os.path.join(run_dir, f)):
            lines.append(f"| {f.replace('qa_', '').split('.')[0]} | `{f}` |")
    gp = os.path.join(run_dir, "geo_reference.json")
    if os.path.exists(gp):
        g = json.load(open(gp, encoding="utf-8"))
        lines += ["", "## 4b. Geo-reference (OpenStreetMap)"]
        if g.get("status") == "anchored":
            lines += [f"- Road: **{g.get('road_name_en')}** ({g.get('road_name')})",
                      f"- Map origin: {g['origin_lat']:.7f}, {g['origin_lon']:.7f}; map rotated {g['yaw_deg']:.1f} deg so +X = east",
                      f"- OSM road fit RMS {g.get('osm_road_rms_m')} m; OSM context buildings added: {g.get('osm_buildings_added', 0)}",
                      f"- OpenDRIVE geoReference: `{g.get('proj')}`"]
            for pk in g.get("parking") or []:
                lines.append(f"- OSM parking '{pk['osm_way']}': {pk['decision']} (LiDAR coverage {pk['coverage']}, "
                             f"tall {pk['tall_fraction']}" + (f", height {pk['height_m']} m" if "height_m" in pk else "") + ")")
            fu = g.get("fusion") or {}
            if fu:
                lines.append(f"- OSM x LiDAR fusion: measured carriageway one-way={fu.get('measured_oneway', False)}; "
                             f"separator {fu.get('separator', {}).get('type')} at {fu.get('separator', {}).get('from_m')}-"
                             f"{fu.get('separator', {}).get('to_m')} m")
                oc = fu.get("opposite_carriageway")
                if oc:
                    lines.append(f"- Opposite carriageway ({oc['source']}): centre {oc['center_offset_m']} m, width {oc['width_m']} m; "
                                 f"OSM had it at {oc['osm_center_offset_m']} m (OSM error {oc['osm_error_m']} m, corrected by LiDAR)")
        else:
            lines += [f"- Not geo-referenced: {g.get('reason', g.get('status'))}",
                      "- To enable: put `geo_anchor.json` in the session folder (see docs/OUTDOOR_GAME_MAP.md#geo-reference)"]
            if g.get("hypotheses"):
                lines += ["", "| # | Drove (compass bearing) | U-turn at (lat, lon) | Bridge would be at (lat, lon) | OSM road RMS |",
                          "|---|---|---|---|---|"]
                for h in g["hypotheses"]:
                    lines.append(f"| {h['id']} | {h['drive_bearing_deg']:.0f} deg | {h['uturn_lat_lon'][0]:.6f}, {h['uturn_lat_lon'][1]:.6f} | "
                                 f"{', '.join(f'{v:.6f}' for v in h.get('bridge_lat_lon', [])) or '-'} | {h['osm_road_rms_m']} m |")
                lines.append("")
                lines.append("These candidates assume the U-turn used a crossover that OSM has mapped. OSM is often "
                             "incomplete (LESSONS #35), so treat them as unverified. Paste each bridge position into Google "
                             "Maps; only if one lands on the real bridge, write `{\"hypothesis\": N}` to "
                             "`<session>/geo_anchor.json`. Otherwise give the bridge's own coordinates "
                             "(`landmark`, `lat`, `lon`, `drive_bearing_deg`).")
    lines += ["", "## 5. CARLA package", f"- `{run_name}_CARLA_Package.zip` -> see docs/OUTDOOR_GAME_MAP.md#importing-into-carla", ""]
    p = os.path.join(run_dir, "QA_REPORT.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return p


def package(run_dir, run_name, repo_dir, layout_json):
    fbx = os.path.join(run_dir, f"{run_name}_carla.fbx")
    xodr = os.path.join(run_dir, f"{run_name}.xodr")
    pkg_json = os.path.join(run_dir, f"{run_name}_package.json")
    with open(pkg_json, "w", encoding="utf-8") as f:
        json.dump({"maps": [{"name": run_name, "source": f"./{os.path.basename(fbx)}", "use_carla_materials": False,
                             "xodr": f"./{os.path.basename(xodr)}"}], "props": []}, f, indent=2)
    zip_out = os.path.join(run_dir, f"{run_name}_CARLA_Package.zip")
    extras = [os.path.join(repo_dir, "scripts", "carla_drive_test.py"), os.path.join(repo_dir, "carla", "SERVER_SETUP.md"),
              os.path.join(repo_dir, "docs", "OUTDOOR_GAME_MAP.md")]
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in [fbx, xodr, pkg_json, layout_json, os.path.join(run_dir, "trajectory_leveled.csv"),
                   os.path.join(run_dir, "QA_REPORT.md"), os.path.join(run_dir, "qa_gates.json")] + extras:
            if fp and os.path.exists(fp):
                zf.write(fp, arcname=os.path.basename(fp))
        for f in ("qa_road_view.png", "qa_bridge_view.png", "qa_overview.png", "qa_topdown.png", "qa_reference_compare.png"):
            fp = os.path.join(run_dir, f)
            if os.path.exists(fp):
                zf.write(fp, arcname=f"qa/{f}")
    print(f"[Stage 7] CARLA package -> {zip_out} ({os.path.getsize(zip_out) / 1e6:.1f} MB)")
    return zip_out


def run_game_pipeline(cloud_path, traj_path, run_dir, run_name, cfg, repo_dir, from_stage=1, to_stage=7,
                      force=False, render_qa=True, chase=False, samples=None, session_dir=None):
    os.makedirs(run_dir, exist_ok=True)
    mf = load_manifest(run_dir)

    def todo(n):
        if not (from_stage <= n <= to_stage):
            return False
        if not force and mf["stages"].get(STAGE_KEYS[n], {}).get("done"):
            print(f"[Stage {n}] checkpoint found -> skip (use --force to redo)")
            return False
        return True

    def meta(n):
        return mf["stages"].get(STAGE_KEYS[n], {}).get("meta", {})

    out = {}
    if todo(1):
        _, _, m1 = run_stage_1(cloud_path, traj_path, run_dir, cfg)
        mark_stage_done(run_dir, STAGE_KEYS[1], m1)
    traj_lvl = os.path.join(run_dir, "trajectory_leveled.csv")
    leveled = os.path.join(run_dir, "leveled_cloud.ply")

    if todo(2):
        _, npts = run_stage_2(leveled, run_dir, cfg)
        mark_stage_done(run_dir, STAGE_KEYS[2], {"clean_points": npts})
    clean = os.path.join(run_dir, "clean_cloud.ply")

    seg = {"ground_dtm": os.path.join(run_dir, "ground_dtm.npz"), "ground_road": os.path.join(run_dir, "ground_road.ply")}
    if todo(3):
        seg, st = run_stage_3(clean, traj_lvl, run_dir, cfg)
        mark_stage_done(run_dir, STAGE_KEYS[3], {"outputs": seg, "stats": st})

    layout_json = os.path.join(run_dir, "scene_layout.json")
    if todo(4):
        from pipeline.stages.s4_appearance import find_camera_source
        cam_src = find_camera_source(traj_path, session_dir, repo_dir, cfg)
        print(f"[Stage 4] Camera frames for colour: {cam_src['images_index'] if cam_src else 'none found (neutral colours)'}")
        layout_json, _, st4 = run_stage_4_game(seg, traj_lvl, run_dir, cfg, clean_ply=clean, cam_src=cam_src)
        from pipeline.stages.s4_georef import run_georef
        cfg.setdefault("_runtime", {})["traj_path"] = traj_path
        geo = run_georef(layout_json, run_dir, session_dir, cfg)
        print(f"[Stage 4] OSM geo-reference: {geo.get('status')}"
              + (f" -> origin {geo['origin_lat']:.6f},{geo['origin_lon']:.6f}, yaw {geo['yaw_deg']:.1f} deg, "
                 f"road '{geo['road_name_en']}', OSM road RMS {geo['osm_road_rms_m']} m" if geo.get("status") == "anchored"
                 else f" ({geo.get('reason', '')})"))
        st4["georef"] = geo.get("status")
        mark_stage_done(run_dir, STAGE_KEYS[4], st4)

    if todo(5):
        xodr, st5 = run_stage_5(traj_lvl, seg, run_dir, run_name, cfg, layout_json=layout_json)
        mark_stage_done(run_dir, STAGE_KEYS[5], {"xodr": xodr, **st5})

    if todo(6):
        blender = find_blender(cfg)
        if not blender:
            raise RuntimeError("Blender not found: set paths.blender_exe in the config.")
        ensure_assets(repo_dir, blender)
        bcfg = cfg.get("blender", {})
        cmd = [blender, "--background", "--python", os.path.join(repo_dir, "pipeline", "blender_game_builder.py"), "--",
               "--layout", layout_json, "--out-prefix", os.path.join(run_dir, run_name),
               "--samples", str(int(samples or bcfg.get("cycles_samples", 48))),
               "--sun-elev", str(float(bcfg.get("sun_elevation_deg", 58.0))),
               "--sun-azim", str(float(bcfg.get("sun_azimuth_deg", 145.0)))]
        if render_qa:
            cmd.append("--render-qa")
        refv = os.path.join(run_dir, "reference_views.json")
        if render_qa and os.path.exists(refv):
            cmd += ["--reference-views", refv]
        if chase:
            cmd.append("--chase")
        print("[Stage 6] Blender game-map build:", " ".join(cmd[:4]), "...")
        subprocess.run(cmd, check=True)
        mark_stage_done(run_dir, STAGE_KEYS[6], {"fbx": os.path.join(run_dir, f"{run_name}_carla.fbx"),
                                                 "glb": os.path.join(run_dir, f"{run_name}_map.glb")})

    if todo(7):
        mf = load_manifest(run_dir)
        gates = qa_gates(run_dir, run_name, want_video=chase)
        qa = write_qa_report(run_dir, run_name, {"level": meta(1), "layout": meta(4), "xodr": meta(5)}, gates)
        out["zip"] = package(run_dir, run_name, repo_dir, layout_json)
        out["qa_pass"] = gates[0]
        mark_stage_done(run_dir, STAGE_KEYS[7], {"qa_report": qa, "zip": out["zip"], "qa_pass": gates[0]})
        for r in gates[1]:
            print(f"  [{'PASS' if r['pass'] else 'FAIL'}] {r['gate']}: {r['value']} ({r['requirement']})")
        print(f"[Stage 7] QA verdict: {'PASS' if gates[0] else 'FAIL - inspect qa_gates.json / renders'}")
    print(f"\n=== Game map ready: {run_dir} ===")
    return out
