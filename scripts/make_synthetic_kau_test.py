"""Generate a realistic synthetic KAU Outdoor Campus Point Cloud + Trajectory for end-to-end pipeline verification."""

import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.io_utils import save_ply, save_trajectory_csv


def road_center_xy(s):
    """Smooth 90 m gently curving KAU boulevard."""
    x = s
    y = 6.5 * np.sin(s / 28.0)
    z = 0.025 * s  # ~1.4 deg natural road grade
    return x, y, z


def main():
    out_dir = r"C:\Users\bodya\Studio\unfold\sessions\test_kau_synth"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(123)

    pts_list = []
    col_list = []

    # 1. Asphalt Road Surface (7m wide across 90m)
    s_vals = rng.uniform(0.0, 90.0, 48000)
    lat = rng.uniform(-3.6, 3.6, 48000)
    cx, cy, cz = road_center_xy(s_vals)
    # Approximate tangent normal
    dy_ds = (6.5 / 28.0) * np.cos(s_vals / 28.0)
    inv_n = 1.0 / np.hypot(1.0, dy_ds)
    nx, ny = -dy_ds * inv_n, 1.0 * inv_n
    rx = cx + lat * nx
    ry = cy + lat * ny
    rz = cz + rng.normal(0.0, 0.015, len(s_vals))
    pts_list.append(np.column_stack([rx, ry, rz]))
    col_list.append(np.tile(np.array([62, 65, 70], dtype=np.uint8), (len(s_vals), 1)))

    # 2. Raised Sidewalks on both sides (+/- 3.8..6.2m)
    for sign in (-1.0, 1.0):
        sw_s = rng.uniform(0.0, 90.0, 14000)
        sw_lat = sign * rng.uniform(3.8, 6.4, 14000)
        scx, scy, scz = road_center_xy(sw_s)
        sdy = (6.5 / 28.0) * np.cos(sw_s / 28.0)
        sinv = 1.0 / np.hypot(1.0, sdy)
        snx, sny = -sdy * sinv, 1.0 * sinv
        pts_list.append(np.column_stack([scx + sw_lat * snx, scy + sw_lat * sny, scz + 0.22 + rng.normal(0.0, 0.012, len(sw_s))]))
        col_list.append(np.tile(np.array([192, 182, 165], dtype=np.uint8), (len(sw_s), 1)))

    # 3. 4 KAU Campus Buildings (hollow LiDAR facade shells + roof edges, heights 7-13m)
    buildings = [
        (12.0, 26.0, 11.0, 21.0, 9.5),
        (46.0, 66.0, 13.5, 25.0, 13.0),
        (18.0, 34.0, -16.0, -7.5, 8.0),
        (55.0, 74.0, -19.0, -9.0, 11.0),
    ]
    for xmin, xmax, ymin, ymax, bh in buildings:
        _, _, gz = road_center_xy(np.array([(xmin + xmax) * 0.5]))
        z0 = float(gz[0]) + 0.2
        z1 = z0 + bh
        # Sample 4 vertical walls densely
        n_w = 5500
        perim = 2 * ((xmax - xmin) + (ymax - ymin))
        t = rng.uniform(0.0, perim, n_w)
        z = rng.uniform(z0, z1, n_w)
        wx, wy = np.empty(n_w), np.empty(n_w)
        w1, w2, w3 = xmax - xmin, (xmax - xmin) + (ymax - ymin), 2 * (xmax - xmin) + (ymax - ymin)
        m1 = t < w1
        m2 = (t >= w1) & (t < w2)
        m3 = (t >= w2) & (t < w3)
        m4 = t >= w3
        wx[m1], wy[m1] = xmin + t[m1], ymin
        wx[m2], wy[m2] = xmax, ymin + (t[m2] - w1)
        wx[m3], wy[m3] = xmax - (t[m3] - w2), ymax
        wx[m4], wy[m4] = xmin, ymax - (t[m4] - w3)
        pts_list.append(np.column_stack([wx + rng.normal(0, 0.02, n_w), wy + rng.normal(0, 0.02, n_w), z]))
        col_list.append(np.tile(np.array([212, 196, 170], dtype=np.uint8), (n_w, 1)))

    # 4. 8 Palm Trees along the boulevard sidewalks
    palm_locs = [(8, 5.2), (24, 9.5), (42, 10.5), (72, 7.8), (10, -4.0), (36, -3.5), (62, -5.0), (80, -3.5)]
    for px, py in palm_locs:
        _, _, gz = road_center_xy(np.array([px]))
        gz0 = float(gz[0]) + 0.2
        # Trunk + crown cloud (high overhang sparse crown -> classified as vegetation!)
        tz = rng.uniform(gz0, gz0 + 4.8, 120)
        pts_list.append(np.column_stack([px + rng.normal(0, 0.14, 120), py + rng.normal(0, 0.14, 120), tz]))
        col_list.append(np.tile(np.array([105, 76, 52], dtype=np.uint8), (120, 1)))
        ang = rng.uniform(0, 2 * np.pi, 450)
        rad = rng.uniform(0.3, 2.2, 450)
        cz_p = gz0 + 5.2 + rng.normal(0, 0.6, 450)
        pts_list.append(np.column_stack([px + rad * np.cos(ang), py + rad * np.sin(ang), cz_p]))
        col_list.append(np.tile(np.array([58, 155, 72], dtype=np.uint8), (450, 1)))

    # 5. 3 Dynamic Obstacles (moving cars along driving corridor -> should be removed!)
    for ds in (20.0, 50.0, 75.0):
        dcx, dcy, dcz = road_center_xy(np.array([ds]))
        c_pts = np.column_stack([
            float(dcx[0]) + rng.uniform(-1.6, 1.6, 350),
            float(dcy[0]) + rng.uniform(-0.9, 0.9, 350),
            float(dcz[0]) + rng.uniform(0.35, 1.55, 350),
        ])
        pts_list.append(c_pts)
        col_list.append(np.tile(np.array([220, 60, 60], dtype=np.uint8), (350, 1)))

    xyz = np.vstack(pts_list).astype(np.float32)
    rgb = np.vstack(col_list).astype(np.uint8)

    # Apply deliberate 4.5 deg mount tilt so Stage 1 RANSAC+SVD leveling is verified!
    tilt = math.radians(4.5)
    R_tilt = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(tilt), -math.sin(tilt)],
        [0.0, math.sin(tilt), math.cos(tilt)],
    ], dtype=np.float32)
    xyz_tilted = xyz @ R_tilt.T + np.array([100.0, -50.0, 12.0], dtype=np.float32)

    ply_out = os.path.join(out_dir, "kau_synth.ply")
    save_ply(ply_out, xyz_tilted, rgb=rgb)

    # Trajectory along center driving lane (matching same sensor tilt & offset)
    ts = np.linspace(0.0, 90.0, 180)
    tx, ty, tz = road_center_xy(ts)
    t_xyz = (np.column_stack([tx, ty, tz + 0.35]).astype(np.float32) @ R_tilt.T) + np.array([100.0, -50.0, 12.0], dtype=np.float32)
    diffs = np.gradient(t_xyz[:, :2], axis=0)
    hdg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
    traj_out = os.path.join(out_dir, "trajectory.csv")
    save_trajectory_csv(traj_out, ts, t_xyz, hdg)

    print(f"Generated synthetic KAU scan: {len(xyz_tilted):,} points -> {ply_out}")


if __name__ == "__main__":
    main()
