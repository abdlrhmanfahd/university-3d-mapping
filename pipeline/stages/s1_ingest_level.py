"""Stage 1: Ingest Point Cloud, Optional RANSAC+SVD Ground Leveling, Origin Centering & Outlier Trim."""

import json
import os
import numpy as np
from pipeline.io_utils import load_point_cloud, load_trajectory_csv, save_ply, save_trajectory_csv


def fit_ground_plane_ransac(xyz, seed=42, subsample_n=35000, iters=350, thresh=0.22):
    """Fit dominant horizontal/ground plane via RANSAC on lower points + SVD refinement."""
    n_pts = len(xyz)
    rng = np.random.default_rng(seed)
    # Focus sampling on lower half of Z distribution so building roofs don't dominate outdoor scans
    z_med = float(np.median(xyz[:, 2]))
    cand_idx = np.flatnonzero(xyz[:, 2] <= z_med + 1.5)
    if len(cand_idx) < 1000:
        cand_idx = np.arange(n_pts)

    pick = rng.choice(cand_idx, min(subsample_n, len(cand_idx)), replace=False)
    sub = xyz[pick].astype(np.float64)

    best_cnt = -1
    best_n = np.array([0.0, 0.0, 1.0])
    best_d = 0.0
    for _ in range(iters):
        p0, p1, p2 = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        if n[2] < 0:
            n = -n
        # Reject near-vertical walls (require >= 45 deg upward component)
        if n[2] < 0.7:
            continue
        d = -float(np.dot(n, p0))
        cnt = int(np.sum(np.abs(sub @ n + d) < thresh))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n, best_d = n, d

    inliers = sub[np.abs(sub @ best_n + best_d) < thresh]
    if len(inliers) >= 50:
        centroid = inliers.mean(axis=0)
        _, _, vt = np.linalg.svd(inliers - centroid, full_matrices=False)
        n = vt[-1]
        if n[2] < 0:
            n = -n
        d = -float(np.dot(n, centroid))
    else:
        n, d = best_n, best_d
    return n, d


def rodrigues_align_z(n):
    """Compute 3x3 rotation matrix aligning unit normal n to +Z [0,0,1]."""
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(n, z_axis)
    c = float(np.dot(n, z_axis))
    s = float(np.linalg.norm(v))
    if s < 1e-8:
        return np.eye(3, dtype=np.float64)
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def run_stage_1(cloud_path, trajectory_path, run_dir, cfg):
    """Ingest, level (if enabled), trim far outliers, center XY, and transform trajectory consistently."""
    xyz, intensity, rgb = load_point_cloud(cloud_path)
    lvl_cfg = cfg.get("leveling", {})
    enabled = bool(lvl_cfg.get("enabled", True))
    center_xy = bool(lvl_cfg.get("center_xy", True))
    q_trim = float(lvl_cfg.get("trim_outlier_quantile", 0.001))

    print(f"[Stage 1] Loaded {len(xyz):,} points from {os.path.basename(cloud_path)}")

    if enabled:
        n, _ = fit_ground_plane_ransac(
            xyz,
            iters=int(lvl_cfg.get("ransac_iters", 350)),
            thresh=float(lvl_cfg.get("ransac_thresh", 0.25)),
        )
        R = rodrigues_align_z(n)
        tilt_deg = float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))
        xyz_rot = (xyz.astype(np.float64) @ R.T)
        print(f"[Stage 1] Detected plane tilt = {tilt_deg:.2f} deg -> leveled.")
    else:
        R = np.eye(3, dtype=np.float64)
        tilt_deg = 0.0
        xyz_rot = xyz.astype(np.float64)

    # Trim extreme XY/Z outliers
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

    # Shift floor min reference to Z ~ 0.0 using 2nd percentile of Z
    cz = float(np.percentile(xyz_rot[:, 2], 2.0))
    offset = np.array([cx, cy, cz], dtype=np.float64)
    xyz_out = (xyz_rot - offset).astype(np.float32)

    out_ply = os.path.join(run_dir, "leveled_cloud.ply")
    save_ply(out_ply, xyz_out, rgb=rgb, intensity=intensity)

    xform_meta = {
        "rotation_matrix": R.tolist(),
        "offset_xyz": offset.tolist(),
        "tilt_deg": tilt_deg,
        "input_points": int(len(xyz)),
        "leveled_points": int(len(xyz_out)),
        "bounds_min": xyz_out.min(axis=0).astype(float).tolist(),
        "bounds_max": xyz_out.max(axis=0).astype(float).tolist(),
    }
    with open(os.path.join(run_dir, "origin_offset.json"), "w", encoding="utf-8") as f:
        json.dump(xform_meta, f, indent=2)

    out_traj = None
    if trajectory_path and os.path.exists(trajectory_path):
        tr = load_trajectory_csv(trajectory_path)
        if len(tr["xyz"]) > 0:
            tr_rot = (tr["xyz"] @ R.T) - offset
            # Recompute leveled heading from tangent XY
            diffs = np.gradient(tr_rot[:, :2], axis=0)
            hdg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
            out_traj = os.path.join(run_dir, "trajectory_leveled.csv")
            save_trajectory_csv(out_traj, tr["t"], tr_rot, hdg)
            print(f"[Stage 1] Transformed {len(tr_rot)} trajectory poses -> {out_traj}")

    return out_ply, out_traj, xform_meta
