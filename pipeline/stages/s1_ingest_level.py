"""Stage 1: Ingest point cloud, trajectory-anchored ground leveling, origin centering & outlier trim.

Why trajectory-anchored: FAST-LIO2's world frame is the first IMU frame. With the Livox Mid-360 pitched
~29 deg on the QCar2, that frame is tilted ~29 deg. A blind RANSAC over "the lower half of Z" on such a
cloud happily latches onto a parking-deck slab or a facade (it did: 25.6 deg wrong tilt). The vehicle,
however, *drove on the road*, so the road surface is exactly the LiDAR returns directly beneath the
driven path. We therefore:

  1. Take a coarse "up" from the trajectory itself (SVD plane through the driven poses), with its sign
     disambiguated by FAST-LIO's gravity estimate when available.
  2. Refine on LiDAR points inside a tight corridor around the path (+-corridor_xy m horizontally,
     a short band *below* the sensor), with RANSAC + SVD, iterating a couple of times.
  3. Put the road at Z = 0 (median corridor ground height), not at some global percentile.

Leveling is idempotent: the correction is *measured* every time; if the cloud is already level (residual
tilt below `noop_tilt_deg`) the rotation is the identity, so re-running never double-rotates.
"""

import json
import os
import numpy as np
from scipy.spatial import cKDTree
from pipeline.io_utils import load_point_cloud, load_trajectory_any, save_ply, save_trajectory_csv


def rodrigues_align_z(n):
    """3x3 rotation matrix taking unit vector n onto +Z."""
    n = np.asarray(n, dtype=np.float64)
    n = n / np.linalg.norm(n)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(n, z_axis)
    c = float(np.dot(n, z_axis))
    s = float(np.linalg.norm(v))
    if s < 1e-10:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _svd_normal(pts):
    c = pts.mean(axis=0)
    _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    return vt[-1], s, c


def _ransac_plane(pts, rng, iters=300, thresh=0.06, max_tilt_deg=12.0):
    """RANSAC plane restricted to near-horizontal normals (already roughly leveled frame) + SVD refine."""
    best_cnt, best = -1, None
    cos_lim = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        p0, p1, p2 = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n[2] < 0:
            n = -n
        if n[2] < cos_lim:
            continue
        d = -float(n @ p0)
        cnt = int(np.sum(np.abs(pts @ n + d) < thresh))
        if cnt > best_cnt:
            best_cnt, best = cnt, (n, d)
    if best is None:
        n, _, _ = _svd_normal(pts)
        return n if n[2] > 0 else -n, len(pts)
    n, d = best
    inl = pts[np.abs(pts @ n + d) < thresh]
    if len(inl) >= 50:
        n, _, _ = _svd_normal(inl)
        if n[2] < 0:
            n = -n
    return n, int(len(inl))


def corridor_ground_points(xyz, traj_xyz, corridor_xy=3.0, below_max=1.5, above_max=0.25, max_pts=400000, seed=0):
    """LiDAR points within `corridor_xy` m (XY) of the path and in a band just beneath the sensor.

    Assumes xyz/traj are already in a roughly Z-up frame. Points above the sensor (bridges, canopies,
    facades) and far below it (underpasses, noise) are excluded.
    """
    rng = np.random.default_rng(seed)
    # Densify trajectory to <=0.5 m spacing so corridor is continuous between sparse poses
    seg = np.linalg.norm(np.diff(traj_xyz, axis=0), axis=1)
    dense = [traj_xyz[:1]]
    for i, L in enumerate(seg):
        k = max(1, int(np.ceil(L / 0.5)))
        a = np.linspace(0, 1, k + 1)[1:, None]
        dense.append(traj_xyz[i] + a * (traj_xyz[i + 1] - traj_xyz[i]))
    tr = np.vstack(dense)

    lo = tr.min(axis=0) - corridor_xy - 1.0
    hi = tr.max(axis=0) + corridor_xy + 1.0
    bbox = np.all((xyz[:, :2] >= lo[:2]) & (xyz[:, :2] <= hi[:2]), axis=1)
    idx = np.flatnonzero(bbox)
    if len(idx) > 6 * max_pts:
        idx = rng.choice(idx, 6 * max_pts, replace=False)
    sub = xyz[idx].astype(np.float64)

    tree = cKDTree(tr[:, :2])
    d, j = tree.query(sub[:, :2], k=1, workers=-1)
    dz = sub[:, 2] - tr[j, 2]
    keep = (d <= corridor_xy) & (dz <= above_max) & (dz >= -below_max)
    g = sub[keep]
    if len(g) > max_pts:
        g = g[rng.choice(len(g), max_pts, replace=False)]
    return g


def estimate_level_rotation(xyz, traj_xyz, gravity=None, lvl_cfg=None, seed=42):
    """Return (R, info) such that (R @ p) makes the driven road horizontal (+Z up)."""
    lvl_cfg = lvl_cfg or {}
    corridor_xy = float(lvl_cfg.get("corridor_xy_m", 3.0))
    corridor_z = float(lvl_cfg.get("corridor_z_m", 1.5))
    n_iter = int(lvl_cfg.get("refine_iters", 3))
    noop_deg = float(lvl_cfg.get("noop_tilt_deg", 0.25))
    rng = np.random.default_rng(seed)
    info = {"method": "trajectory_corridor"}

    # (1) Coarse up-vector from the driven path plane
    up_g = None
    if gravity is not None and len(gravity) > 0:
        g_med = np.median(gravity, axis=0)
        if np.linalg.norm(g_med) > 1.0:
            up_g = -g_med / np.linalg.norm(g_med)
            info["gravity_tilt_deg"] = float(np.degrees(np.arccos(np.clip(up_g[2], -1, 1))))

    n_traj, s, _ = _svd_normal(traj_xyz)
    planarity_ok = len(traj_xyz) >= 10 and s[1] > 0.08 * s[0]  # path must turn, otherwise plane is under-determined
    info["trajectory_planarity_ratio"] = float(s[1] / max(s[0], 1e-9))
    if planarity_ok:
        n0 = n_traj
        ref = up_g if up_g is not None else np.array([0.0, 0.0, 1.0])
        if n0 @ ref < 0:
            n0 = -n0
        info["coarse_source"] = "trajectory_plane"
    elif up_g is not None:
        n0 = up_g
        info["coarse_source"] = "fastlio_gravity"
    else:
        n0 = np.array([0.0, 0.0, 1.0])
        info["coarse_source"] = "identity"
    R = rodrigues_align_z(n0)

    # (2) Refine on corridor road returns under the path (tighter band each iteration)
    xyz64 = xyz if xyz.dtype == np.float64 else xyz.astype(np.float64)
    for it in range(n_iter):
        xr = xyz64 @ R.T
        tr = traj_xyz @ R.T
        band = corridor_z if it == 0 else max(0.8, corridor_z * 0.6)
        g = corridor_ground_points(xr, tr, corridor_xy=corridor_xy, below_max=band, above_max=0.25, seed=seed + it)
        if len(g) < 500:
            info[f"iter{it}"] = "too_few_corridor_points"
            break
        # Ground under a ~0.3-0.5 m sensor: keep the lowest layer per local patch (drops curbs/legs/cars)
        tr_tree = cKDTree(tr[:, :2])
        _, j = tr_tree.query(g[:, :2], k=1, workers=-1)
        dz = g[:, 2] - tr[j, 2]
        bins = {}
        for k_, (jj, z_) in enumerate(zip(j // 20, dz)):
            bins.setdefault(int(jj), []).append(k_)
        low_keep = []
        for ids in bins.values():
            ids = np.asarray(ids)
            zc = dz[ids]
            low_keep.append(ids[zc <= np.percentile(zc, 35) + 0.08])
        g_low = g[np.concatenate(low_keep)]
        n_ref, n_inl = _ransac_plane(g_low, rng, iters=300, thresh=0.07)
        delta = float(np.degrees(np.arccos(np.clip(n_ref[2], -1, 1))))
        info[f"iter{it}"] = {"corridor_points": int(len(g)), "ground_inliers": n_inl, "delta_deg": round(delta, 3)}
        R = rodrigues_align_z(n_ref) @ R
        if delta < 0.05:
            break

    total = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    if total < noop_deg:
        R = np.eye(3)
        info["noop"] = True
        total = 0.0
    info["tilt_deg"] = total
    return R, info


REVISIT_XY_M, REVISIT_GAP_S, REVISIT_DZ_M = 6.0, 30.0, 0.8


def detect_slam_breaks(traj_xyz, t, up, jump_m=1.5, jump_window_s=1.5, max_grade=0.12, grade_window_m=25.0):
    """Find time spans where FAST-LIO2's vertical estimate is physically impossible for a ground vehicle.

    Works in the gravity-up frame `up`. Flags (a) sudden vertical jumps (> jump_m within jump_window_s)
    and (b) sustained grades steeper than max_grade over grade_window_m of driving (campus streets are
    < ~8%). Returns (segments, flags): segments = list of (i0, i1) pose index ranges that are consistent.
    """
    z = traj_xyz @ up
    ds = np.r_[0.0, np.linalg.norm(np.diff(traj_xyz, axis=0), axis=1)]
    s = np.cumsum(ds)
    bad = np.zeros(len(z), dtype=bool)
    # (a) jumps
    j_hi = np.searchsorted(t, t + jump_window_s)
    j_hi = np.clip(j_hi, 0, len(z) - 1)
    jump = np.abs(z[j_hi] - z) > jump_m
    for i in np.flatnonzero(jump):
        bad[i : j_hi[i] + 1] = True
    # (b) sustained grade, evaluated on a trailing path-length window
    k_lo = np.searchsorted(s, s - grade_window_m)
    span = s - s[k_lo]
    grade = np.where(span > 0.5 * grade_window_m, np.abs(z - z[k_lo]) / np.maximum(span, 1e-6), 0.0)
    steep = grade > max_grade
    for i in np.flatnonzero(steep):
        bad[k_lo[i] : i + 1] = True
    # (c) revisit consistency: when the path comes back within revisit_xy_m of an earlier pose (>= revisit_gap_s
    #     before), the two ground heights must agree; FAST-LIO Z-drift on a return leg violates this.
    up_ = up / np.linalg.norm(up)
    e1 = np.cross(up_, [1.0, 0.0, 0.0] if abs(up_[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up_, e1)
    xy = np.column_stack([traj_xyz @ e1, traj_xyz @ e2])
    tree = cKDTree(xy)
    revisit_bad = np.zeros(len(z), dtype=bool)
    for i, nb in enumerate(tree.query_ball_point(xy, r=REVISIT_XY_M)):
        nb = np.asarray(nb)
        nb = nb[t[nb] < t[i] - REVISIT_GAP_S]
        if len(nb) and np.min(np.abs(z[nb] - z[i])) > REVISIT_DZ_M:
            revisit_bad[i] = True
    bad |= revisit_bad
    segs, i = [], 0
    while i < len(z):
        if bad[i]:
            i += 1
            continue
        i0 = i
        while i < len(z) and not bad[i]:
            i += 1
        segs.append((i0, i - 1))
    return segs, {"jump_poses": int(jump.sum()), "steep_poses": int(steep.sum()), "revisit_inconsistent_poses": int(revisit_bad.sum()), "bad_poses": int(bad.sum())}


def map_points_to_poses(xyz, traj_xyz, chunk=4000, search_frac=0.06):
    """FAST-LIO2 saves the map scan-by-scan, so PCD order ~ time. Assign each point chunk a pose index by
    nearest pose in a window around its proportional position, enforced monotonic."""
    N, K = len(xyz), len(traj_xyz)
    n_chunks = int(np.ceil(N / chunk))
    pose_of_chunk = np.zeros(n_chunks, dtype=np.int64)
    w = max(10, int(search_frac * K))
    for c in range(n_chunks):
        a = c * chunk
        cen = xyz[a : a + chunk].astype(np.float64).mean(axis=0)
        k_est = int((a + chunk * 0.5) / N * K)
        lo, hi = max(0, k_est - w), min(K, k_est + w)
        pose_of_chunk[c] = lo + int(np.argmin(np.linalg.norm(traj_xyz[lo:hi] - cen, axis=1)))
    pose_of_chunk = np.maximum.accumulate(pose_of_chunk)
    return pose_of_chunk, chunk


def slam_integrity_crop(xyz, intensity, rgb, tr, guard_cfg, up=None):
    """Keep only map points (and poses) from the longest SLAM-consistent time segment.

    `up` is the best current estimate of world-up in the cloud's frame (pass 1: FAST-LIO gravity; pass 2:
    the trajectory-corridor leveling result, which is more accurate than the online gravity estimate).
    """
    if up is None and tr.get("gravity") is not None:
        g = np.median(tr["gravity"], axis=0)
        up = -g / np.linalg.norm(g)
    if up is None:
        return xyz, intensity, rgb, tr, {"applied": False, "reason": "no gravity estimate"}
    segs, flags = detect_slam_breaks(
        tr["xyz"], tr["t"], up,
        jump_m=float(guard_cfg.get("jump_m", 1.5)),
        max_grade=float(guard_cfg.get("max_grade", 0.12)),
        grade_window_m=float(guard_cfg.get("grade_window_m", 25.0)),
    )
    report = {"applied": False, **flags, "segments": [[int(a), int(b)] for a, b in segs]}
    if not segs or (len(segs) == 1 and segs[0] == (0, len(tr["xyz"]) - 1)):
        report["reason"] = "trajectory consistent"
        return xyz, intensity, rgb, tr, report
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(tr["xyz"], axis=0), axis=1))]
    i0, i1 = max(segs, key=lambda ab: s[ab[1]] - s[ab[0]])
    margin = int(guard_cfg.get("margin_poses", 20))
    i1 = max(i0, i1 - margin) if i1 < len(s) - 1 else i1
    i0 = min(i1, i0 + margin) if i0 > 0 else i0
    pose_of_chunk, chunk = map_points_to_poses(xyz, tr["xyz"])
    keep_chunks = (pose_of_chunk >= i0) & (pose_of_chunk <= i1)
    keep = np.repeat(keep_chunks, chunk)[: len(xyz)]
    report.update({
        "applied": True,
        "kept_pose_range": [int(i0), int(i1)],
        "kept_time_s": [float(tr["t"][i0]), float(tr["t"][i1])],
        "kept_path_m": float(s[i1] - s[i0]),
        "total_path_m": float(s[-1]),
        "kept_points": int(keep.sum()),
        "dropped_points": int((~keep).sum()),
    })
    tr2 = {k: (v[i0 : i1 + 1] if isinstance(v, np.ndarray) and len(v) == len(tr["xyz"]) else v) for k, v in tr.items()}
    return xyz[keep], intensity[keep], (rgb[keep] if rgb is not None else None), tr2, report


def run_stage_1(cloud_path, trajectory_path, run_dir, cfg):
    """Ingest, level (trajectory-anchored), trim far outliers, center XY, and transform trajectory consistently."""
    xyz, intensity, rgb = load_point_cloud(cloud_path)
    lvl_cfg = cfg.get("leveling", {})
    enabled = bool(lvl_cfg.get("enabled", True))
    center_xy = bool(lvl_cfg.get("center_xy", True))
    q_trim = float(lvl_cfg.get("trim_outlier_quantile", 0.001))
    n_input = int(len(xyz))
    print(f"[Stage 1] Loaded {n_input:,} points from {os.path.basename(cloud_path)}")

    tr = None
    if trajectory_path and os.path.exists(trajectory_path):
        tr = load_trajectory_any(trajectory_path)
        if len(tr["xyz"]) == 0:
            tr = None
    if tr is None and enabled:
        raise RuntimeError(
            "[Stage 1] Trajectory-anchored leveling needs the driven trajectory (FAST-LIO2 mat_pre.txt or CSV). "
            "Pass --trajectory, or set leveling.enabled=false for an already-level cloud."
        )

    guard_report = {"applied": False}
    guard_cfg = cfg.get("slam_guard", {})
    if tr is not None and bool(guard_cfg.get("enabled", True)) and cloud_path.lower().endswith(".pcd"):
        xyz, intensity, rgb, tr, guard_report = slam_integrity_crop(xyz, intensity, rgb, tr, guard_cfg)
        if guard_report.get("applied"):
            print(f"[Stage 1] SLAM guard: FAST-LIO2 vertical failure detected ({guard_report['bad_poses']} bad poses). "
                  f"Keeping t={guard_report['kept_time_s'][0]:.0f}..{guard_report['kept_time_s'][1]:.0f}s "
                  f"({guard_report['kept_path_m']:.0f} of {guard_report['total_path_m']:.0f} m driven), "
                  f"{guard_report['kept_points']:,} pts kept / {guard_report['dropped_points']:,} dropped.")
        else:
            print(f"[Stage 1] SLAM guard: {guard_report.get('reason')}")

    info = {"method": "disabled"}
    if enabled:
        R, info = estimate_level_rotation(xyz, tr["xyz"], tr.get("gravity"), lvl_cfg)
        # Pass 2 of the SLAM guard in the properly leveled frame (catches slow return-leg Z drift that the
        # tilted online-gravity frame hides), then re-level on the surviving segment.
        if guard_report.get("applied") or guard_report.get("reason") == "trajectory consistent":
            xyz, intensity, rgb, tr, rep2 = slam_integrity_crop(xyz, intensity, rgb, tr, guard_cfg, up=R[2, :].copy())
            guard_report["pass2"] = {k: v for k, v in rep2.items() if k != "segments"}
            if rep2.get("applied"):
                print(f"[Stage 1] SLAM guard pass 2 (leveled frame): keeping {rep2['kept_path_m']:.0f} m of path, "
                      f"{rep2['kept_points']:,} pts ({rep2['dropped_points']:,} more dropped). Re-leveling...")
                R, info = estimate_level_rotation(xyz, tr["xyz"], tr.get("gravity"), lvl_cfg)
        print(f"[Stage 1] Leveling ({info.get('coarse_source')} + corridor refine): tilt corrected = {info['tilt_deg']:.2f} deg"
              + ("  [already level -> no-op]" if info.get("noop") else ""))
    else:
        R = np.eye(3)
        info["tilt_deg"] = 0.0
    xyz_rot = xyz.astype(np.float64) @ R.T
    del xyz

    if q_trim > 0.0 and len(xyz_rot) > 1000:
        lo = np.quantile(xyz_rot, q_trim, axis=0)
        hi = np.quantile(xyz_rot, 1.0 - q_trim, axis=0)
        keep = np.all((xyz_rot >= lo) & (xyz_rot <= hi), axis=1)
        xyz_rot = xyz_rot[keep]
        intensity = intensity[keep]
        if rgb is not None:
            rgb = rgb[keep]

    if center_xy:
        cx = float((xyz_rot[:, 0].min() + xyz_rot[:, 0].max()) * 0.5)
        cy = float((xyz_rot[:, 1].min() + xyz_rot[:, 1].max()) * 0.5)
    else:
        cx, cy = 0.0, 0.0

    # Road at Z = 0: median height of corridor ground under the path (fallback: 2nd Z percentile)
    cz = float(np.percentile(xyz_rot[:, 2], 2.0))
    tr_rot = None
    ground_resid = None
    if tr is not None:
        tr_rot = tr["xyz"] @ R.T
        g = corridor_ground_points(xyz_rot, tr_rot, corridor_xy=float(lvl_cfg.get("corridor_xy_m", 3.0)), below_max=1.0, above_max=0.1)
        if len(g) > 200:
            tree = cKDTree(tr_rot[:, :2])
            _, j = tree.query(g[:, :2], k=1, workers=-1)
            dz = g[:, 2] - tr_rot[j, 2]
            ground = g[dz <= np.percentile(dz, 40) + 0.08]
            cz = float(np.median(ground[:, 2]))
            ground_resid = float(np.std(ground[:, 2] - cz))
            info["sensor_height_m"] = float(np.median(tr_rot[:, 2]) - cz)
    offset = np.array([cx, cy, cz], dtype=np.float64)
    xyz_out = (xyz_rot - offset).astype(np.float32)
    del xyz_rot

    out_ply = os.path.join(run_dir, "leveled_cloud.ply")
    save_ply(out_ply, xyz_out, rgb=rgb, intensity=intensity)

    xform_meta = {
        "leveled": True,
        "leveling": info,
        "slam_guard": guard_report,
        "rotation_matrix": R.tolist(),
        "offset_xyz": offset.tolist(),
        "tilt_deg": float(info.get("tilt_deg", 0.0)),
        "input_cloud": os.path.abspath(cloud_path),
        "input_points": n_input,
        "leveled_points": int(len(xyz_out)),
        "bounds_min": xyz_out.min(axis=0).astype(float).tolist(),
        "bounds_max": xyz_out.max(axis=0).astype(float).tolist(),
        "road_ground_std_m": ground_resid,
    }

    out_traj = None
    if tr_rot is not None:
        tr_out = tr_rot - offset
        diffs = np.gradient(tr_out[:, :2], axis=0)
        hdg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
        out_traj = os.path.join(run_dir, "trajectory_leveled.csv")
        save_trajectory_csv(out_traj, tr["t"], tr_out, hdg)
        xform_meta["trajectory_z_span_m"] = [float(tr_out[:, 2].min()), float(tr_out[:, 2].max())]
        print(f"[Stage 1] Trajectory Z span after leveling: {tr_out[:, 2].min():.2f} .. {tr_out[:, 2].max():.2f} m "
              f"({len(tr_out)} poses) | road ground std = {ground_resid if ground_resid is not None else float('nan'):.3f} m")

    with open(os.path.join(run_dir, "origin_offset.json"), "w", encoding="utf-8") as f:
        json.dump(xform_meta, f, indent=2)
    return out_ply, out_traj, xform_meta
