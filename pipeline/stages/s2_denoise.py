"""Stage 2: Spatial Voxel Subsampling & Statistical Outlier Removal (CloudCompare CLI or pure NumPy/SciPy)."""

import os
import subprocess
import numpy as np
from scipy.spatial import cKDTree
from pipeline.io_utils import load_ply, save_ply


def denoise_numpy(xyz, intensity, rgb, voxel_size=0.08, sor_k=12, sor_std=2.0):
    """Fast deterministic spatial voxel subsampling + cKDTree SOR filter."""
    # Spatial grid keep-first representative per voxel
    q = np.floor(xyz / voxel_size).astype(np.int64)
    # Hash 3D integer indices cleanly
    q_min = q.min(axis=0)
    qs = q - q_min
    dims = qs.max(axis=0) + 1
    keys = qs[:, 0] + dims[0] * (qs[:, 1] + dims[1] * qs[:, 2])
    _, uniq_idx = np.unique(keys, return_index=True)
    uniq_idx = np.sort(uniq_idx)

    xyz_s = xyz[uniq_idx]
    int_s = intensity[uniq_idx]
    rgb_s = rgb[uniq_idx] if rgb is not None else None

    if len(xyz_s) > sor_k + 1 and sor_k > 0:
        tree = cKDTree(xyz_s)
        dists, _ = tree.query(xyz_s, k=sor_k + 1, workers=-1)
        mean_d = dists[:, 1:].mean(axis=1)
        thr = float(mean_d.mean() + sor_std * mean_d.std())
        keep = mean_d <= thr
        xyz_s = xyz_s[keep]
        int_s = int_s[keep]
        if rgb_s is not None:
            rgb_s = rgb_s[keep]

    return xyz_s, int_s, rgb_s


def run_stage_2(leveled_ply, run_dir, cfg):
    """Denoise and downsample point cloud into clean_cloud.ply."""
    dcfg = cfg.get("denoise", {})
    voxel = float(dcfg.get("voxel_size", 0.08))
    sor_k = int(dcfg.get("sor_k", 12))
    sor_std = float(dcfg.get("sor_std", 2.0))
    use_cc = bool(dcfg.get("use_cloudcompare", True))
    cc_exe = cfg.get("paths", {}).get("cloudcompare_exe", "")

    out_ply = os.path.join(run_dir, "clean_cloud.ply")

    if use_cc and cc_exe and os.path.exists(cc_exe):
        if os.path.exists(out_ply):
            os.remove(out_ply)
        print(f"[Stage 2] Running CloudCompare CLI (-SS SPATIAL {voxel}, -SOR {sor_k} {sor_std})...")
        cmd = [
            cc_exe,
            "-SILENT", "-NO_TIMESTAMP",
            "-AUTO_SAVE", "OFF",
            "-O", leveled_ply,
            "-C_EXPORT_FMT", "PLY",
            "-PLY_EXPORT_FMT", "BINARY_LE",
            "-SS", "SPATIAL", str(voxel),
            "-SOR", str(sor_k), str(sor_std),
            "-SAVE_CLOUDS", "FILE", out_ply,
        ]
        res = subprocess.run(cmd, check=False)
        if os.path.exists(out_ply) and os.path.getsize(out_ply) > 0:
            xyz, _, _ = load_ply(out_ply)
            print(f"[Stage 2] CloudCompare output: {len(xyz):,} clean points.")
            return out_ply, int(len(xyz))
        print(f"[Stage 2] CloudCompare CLI exited with {res.returncode} or produced no output; falling back to NumPy/SciPy.")

    print(f"[Stage 2] Running NumPy/SciPy voxel ({voxel}m) + SOR ({sor_k}, {sor_std})...")
    xyz, intensity, rgb = load_ply(leveled_ply)
    xyz_s, int_s, rgb_s = denoise_numpy(xyz, intensity, rgb, voxel_size=voxel, sor_k=sor_k, sor_std=sor_std)
    save_ply(out_ply, xyz_s, rgb=rgb_s, intensity=int_s)
    print(f"[Stage 2] Clean cloud: {len(xyz):,} -> {len(xyz_s):,} points.")
    return out_ply, int(len(xyz_s))
