import argparse
import csv
import json
import os
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from prepare_carla_layers import read_ply_binary_le

CLEAN_PLY = r"C:\Users\bodya\Studio\unfold\sessions\session1_clean_4cm.ply"
OUT_DIR = r"C:\Users\bodya\Studio\unfold\sessions\carla_export"
TRANSFORM_JSON = os.path.join(OUT_DIR, "leveling_transform.json")
MAT_PRE_PATH = os.path.join(OUT_DIR, "mat_pre.txt")
CALIB_JSON = os.path.join(REPO_DIR, "calib", "calib_final.json")
DECODED_DIR = r"C:\Users\bodya\Studio\unfold\sessions\Session_1\Session_1\multi_left_20261105_101728\decoded"
IMAGES_INDEX_CSV = os.path.join(DECODED_DIR, "images_index.csv")

CHECK_PNG = os.path.join(REPO_DIR, "docs", "images", "calib_projection_check.png")
RGB_PLY = os.path.join(OUT_DIR, "session1_rgb_fused.ply")
RGB_PREVIEW_PNG = os.path.join(REPO_DIR, "docs", "images", "rgb_fused_preview.png")

IMG_W, IMG_H = 1640, 1232
IMG_TIME_OFFSET = -0.0265


def write_ply_rgb_binary(path, x, y, z, rgb, intensity):
    n = len(x)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property float scalar_Intensity\n"
        "end_header\n"
    ).encode("ascii")
    dt = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("scalar_Intensity", "<f4"),
        ]
    )
    verts = np.empty(n, dtype=dt)
    verts["x"] = x.astype(np.float32)
    verts["y"] = y.astype(np.float32)
    verts["z"] = z.astype(np.float32)
    verts["red"] = rgb[:, 0]
    verts["green"] = rgb[:, 1]
    verts["blue"] = rgb[:, 2]
    verts["scalar_Intensity"] = intensity.astype(np.float32)
    with open(path, "wb") as f:
        f.write(header)
        verts.tofile(f)


def build_pose_interpolator(mat):
    t_mat = mat[:, 0]
    # Remove any non-strictly-increasing timestamps just in case
    keep = np.concatenate(([True], np.diff(t_mat) > 1e-6))
    t_mat = t_mat[keep]
    mat = mat[keep]

    r_wi = Rotation.from_euler("xyz", mat[:, 1:4], degrees=True)
    t_wi = mat[:, 4:7]
    r_li = Rotation.from_euler("xyz", mat[:, 7:10], degrees=True)
    t_li = mat[:, 10:13]

    slerp_wi = Slerp(t_mat, r_wi)
    slerp_li = Slerp(t_mat, r_li)
    return t_mat, slerp_wi, t_wi, slerp_li, t_li


def get_interpolated_pose(dt, t_mat, slerp_wi, t_wi, slerp_li, t_li):
    dt_c = float(np.clip(dt, t_mat[0], t_mat[-1]))
    R_wi = slerp_wi([dt_c])[0].as_matrix()
    R_li = slerp_li([dt_c])[0].as_matrix()
    pos_wi = np.array([np.interp(dt_c, t_mat, t_wi[:, k]) for k in range(3)], dtype=np.float64)
    pos_li = np.array([np.interp(dt_c, t_mat, t_li[:, k]) for k in range(3)], dtype=np.float64)
    return R_wi, pos_wi, R_li, pos_li


def project_to_frame(p_raw, R_wi, pos_wi, R_li, pos_li, R_lc, t_lc, K, D, min_d=0.35, max_d=10.0):
    # Camera center in raw world coords: p_imu = R_li @ t_lc + pos_li -> p_raw = R_wi @ p_imu + pos_wi
    cam_world = R_wi @ (R_li @ t_lc + pos_li) + pos_wi
    # Fast distance culling in 3D before projecting all 1M points
    d2 = np.sum((p_raw - cam_world.astype(np.float32)) ** 2, axis=1)
    near_idx = np.where(d2 <= (max_d + 0.5) ** 2)[0]
    if len(near_idx) == 0:
        return None

    p_sub = p_raw[near_idx].astype(np.float64)
    p_imu = (p_sub - pos_wi) @ R_wi
    p_lidar = (p_imu - pos_li) @ R_li
    p_cam = (p_lidar - t_lc) @ R_lc

    zc = p_cam[:, 2]
    front = (zc > min_d) & (zc < max_d)
    if not np.any(front):
        return None

    idx_f = near_idx[front]
    p_front = p_cam[front]
    zc_f = zc[front]

    pts_2d, _ = cv2.fisheye.projectPoints(
        p_front.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D
    )
    uv = pts_2d.reshape(-1, 2)
    u = np.round(uv[:, 0]).astype(np.int32)
    v = np.round(uv[:, 1]).astype(np.int32)

    in_img = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    if not np.any(in_img):
        return None

    idx_v = idx_f[in_img]
    u_v = u[in_img]
    v_v = v[in_img]
    z_v = zc_f[in_img]

    # 4x downsampled Z-buffer occlusion filtering
    zw, zh = IMG_W // 4, IMG_H // 4
    ux4 = np.clip(u_v // 4, 0, zw - 1)
    vy4 = np.clip(v_v // 4, 0, zh - 1)
    zbuf = np.full((zh, zw), np.inf, dtype=np.float64)
    np.minimum.at(zbuf, (vy4, ux4), z_v)

    vis = z_v <= (zbuf[vy4, ux4] + 0.25)
    return idx_v[vis], u_v[vis], v_v[vis], z_v[vis]


def render_overlay_check(saved_rows, t0, p_raw, pose_interp, R_lc, t_lc, K, D):
    check_names = ["frame_00720.jpg", "frame_01440.jpg", "frame_05055.jpg"]
    panels = []
    for fname in check_names:
        match = [r for r in saved_rows if r["saved_as"].endswith(fname)]
        if not match:
            continue
        row = match[0]
        dt = (float(row["stamp"]) - t0) + IMG_TIME_OFFSET
        R_wi, pos_wi, R_li, pos_li = get_interpolated_pose(dt, *pose_interp)
        res = project_to_frame(p_raw, R_wi, pos_wi, R_li, pos_li, R_lc, t_lc, K, D)

        img_path = os.path.join(DECODED_DIR, row["saved_as"])
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if res is not None:
            _, u_v, v_v, z_v = res
            # Depth colormap (0.35m = red/orange, 5m = green, 10m = blue)
            dn = np.clip((z_v - 0.35) / 9.65, 0.0, 1.0)
            hue = ((1.0 - dn) * 120.0).astype(np.uint8)
            hsv = np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], axis=-1)[None, :, :]
            cols = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]
            # Sort far to near and draw
            ord_d = np.argsort(-z_v)
            for idx in ord_d[::2]:  # draw every 2nd visible 4cm point for clarity over photo
                cv2.circle(bgr, (int(u_v[idx]), int(v_v[idx])), 2, tuple(int(c) for c in cols[idx]), -1)

        small = cv2.resize(bgr, (820, 616), interpolation=cv2.INTER_AREA)
        cv2.putText(small, f"{fname} (t={dt:.1f}s)", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(small, f"{fname} (t={dt:.1f}s)", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        panels.append(small)

    strip = np.hstack(panels)
    os.makedirs(os.path.dirname(CHECK_PNG), exist_ok=True)
    cv2.imwrite(CHECK_PNG, strip)
    print(f"Saved calibration projection check: {CHECK_PNG}")


def render_rgb_preview(x, y, z, rgb):
    bgr = rgb[:, ::-1]
    H, W = 720, 1280
    canvas = np.full((H, W, 3), 20, dtype=np.uint8)
    w_left = 680
    w_right = W - w_left - 10
    canvas[:, w_left : w_left + 10] = 50

    # Top-down building RGB (sorted by Z ascending, cap at Z <= 2.7 so floor + benches show clearly)
    m_top = z <= 2.75
    tx, ty, tz, tc = x[m_top], y[m_top], z[m_top], bgr[m_top]
    ord_z = np.argsort(tz)
    tx, ty, tc = tx[ord_z], ty[ord_z], tc[ord_z]
    xmin, xmax = float(tx.min()), float(tx.max())
    ymin, ymax = float(ty.min()), float(ty.max())
    pad = 25
    scale = min((w_left - 2 * pad) / max(xmax - xmin, 1.0), (H - 2 * pad) / max(ymax - ymin, 1.0))
    px = np.round((tx - xmin) * scale + (w_left - (xmax - xmin) * scale) / 2).astype(np.int32)
    py = np.round(H - 1 - ((ty - ymin) * scale + (H - (ymax - ymin) * scale) / 2)).astype(np.int32)
    ok = (px >= 1) & (px < w_left - 1) & (py >= 1) & (py < H - 1)
    canvas[py[ok], px[ok]] = tc[ok]

    # 3D RGB perspective of the final lab from (0.5, -17.0, 1.35) -> (7.5, -14.5, 1.20)
    m_lab = (x >= -2.5) & (x <= 10.5) & (y >= -23.0) & (y <= -11.0) & (z >= -0.1) & (z <= 3.0)
    cam = np.array([0.5, -17.0, 1.35], dtype=np.float32)
    tgt = np.array([7.5, -14.5, 1.20], dtype=np.float32)
    fwd = tgt - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    pts = np.stack([x[m_lab], y[m_lab], z[m_lab]], axis=1) - cam
    zc = pts @ fwd
    xc = pts @ right
    yc = pts @ up
    vis = zc > 0.3
    zc_v, xc_v, yc_v, col_v = zc[vis], xc[vis], yc[vis], bgr[m_lab][vis]
    ord_d = np.argsort(-zc_v)
    zc_v, xc_v, yc_v, col_v = zc_v[ord_d], xc_v[ord_d], yc_v[ord_d], col_v[ord_d]

    fx = fy = (w_right * 0.5) / np.tan(np.radians(37.0))
    u = np.round(w_right * 0.5 + (xc_v / zc_v) * fx).astype(np.int32) + w_left + 10
    v = np.round(H * 0.5 - (yc_v / zc_v) * fy).astype(np.int32)
    ok3 = (u >= w_left + 12) & (u < W - 2) & (v >= 2) & (v < H - 2)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        canvas[v[ok3] + dy, u[ok3] + dx] = col_v[ok3]

    cv2.putText(canvas, "Fused Camera+LiDAR RGB Floorplan", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Final Lab True-Color 3D Cloud", (w_left + 25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(RGB_PREVIEW_PNG, canvas)
    print(f"Saved RGB fused preview: {RGB_PREVIEW_PNG}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="Only render 3-frame calibration overlay check")
    args = parser.parse_args()

    with open(TRANSFORM_JSON, "r", encoding="utf-8") as f:
        tf = json.load(f)
    R_lvl = np.array(tf["R"], dtype=np.float32)
    mean_lvl = np.array(tf["mean"], dtype=np.float32)
    shift_lvl = np.array([tf["med_x"], tf["med_y"], tf["z_p2"]], dtype=np.float32)

    with open(CALIB_JSON, "r", encoding="utf-8") as f:
        calib = json.load(f)
    fx, fy, cx, cy = calib["camera"]["intrinsics"]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array(calib["camera"]["distortion_coeffs"], dtype=np.float64)
    T_lc = calib["results"]["T_lidar_camera"]
    t_lc = np.array(T_lc[:3], dtype=np.float64)
    R_lc = Rotation.from_quat(T_lc[3:7]).as_matrix()

    mat = np.loadtxt(MAT_PRE_PATH)
    pose_interp = build_pose_interpolator(mat)

    with open(IMAGES_INDEX_CSV, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    t0 = float(all_rows[0]["stamp"])
    saved_rows = [r for r in all_rows if r["saved_as"]]

    arr, _ = read_ply_binary_le(CLEAN_PLY)
    x = arr["x"].astype(np.float32)
    y = arr["y"].astype(np.float32)
    z = arr["z"].astype(np.float32)
    intensity = arr["scalar_Intensity"].astype(np.float32) if "scalar_Intensity" in arr.dtype.names else np.zeros(len(arr), dtype=np.float32)

    p_lvl = np.stack([x, y, z], axis=1)
    p_raw = (p_lvl + shift_lvl) @ R_lvl + mean_lvl
    print(f"Loaded {len(p_raw):,} points, {len(saved_rows)} decoded frames, inverted leveling successfully.")

    render_overlay_check(saved_rows, t0, p_raw, pose_interp, R_lc, t_lc, K, D)
    if args.check_only:
        return

    # Part 2: 363-frame Z-buffered weighted RGB accumulation
    rgb_acc = np.zeros((len(p_raw), 3), dtype=np.float64)
    w_acc = np.zeros(len(p_raw), dtype=np.float64)

    for k, row in enumerate(saved_rows):
        dt = (float(row["stamp"]) - t0) + IMG_TIME_OFFSET
        R_wi, pos_wi, R_li, pos_li = get_interpolated_pose(dt, *pose_interp)
        res = project_to_frame(p_raw, R_wi, pos_wi, R_li, pos_li, R_lc, t_lc, K, D, min_d=0.35, max_d=10.0)
        if res is None:
            continue
        idx_v, u_v, v_v, z_v = res
        img_path = os.path.join(DECODED_DIR, row["saved_as"])
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb_px = bgr[v_v, u_v, ::-1].astype(np.float64)
        w = 1.0 / (z_v * z_v + 0.5)
        rgb_acc[idx_v] += rgb_px * w[:, None]
        w_acc[idx_v] += w
        if (k + 1) % 60 == 0 or (k + 1) == len(saved_rows):
            print(f"  Processed {k + 1}/{len(saved_rows)} frames...")

    colored_mask = w_acc > 0.0
    colored_cnt = int(np.sum(colored_mask))
    pct = 100.0 * colored_cnt / len(p_raw)
    print(f"Camera-colorized {colored_cnt:,} / {len(p_raw):,} points ({pct:.1f}%)")

    rgb_final = np.empty((len(p_raw), 3), dtype=np.uint8)
    rgb_final[colored_mask] = np.clip(np.round(rgb_acc[colored_mask] / w_acc[colored_mask, None]), 0, 255).astype(np.uint8)

    # Neutral intensity grayscale fallback for unseen ceiling/occluded corners
    i_p5, i_p95 = np.percentile(intensity, [5, 95])
    i_norm = np.clip((intensity[~colored_mask] - i_p5) / max(i_p95 - i_p5, 1e-6), 0.0, 1.0)
    gray = np.clip(np.round(160.0 + 75.0 * i_norm), 0, 255).astype(np.uint8)
    rgb_final[~colored_mask] = np.stack([gray, gray, gray], axis=-1)

    write_ply_rgb_binary(RGB_PLY, x, y, z, rgb_final, intensity)
    print(f"Wrote {RGB_PLY} ({os.path.getsize(RGB_PLY) / (1024 * 1024):.2f} MB)")
    render_rgb_preview(x, y, z, rgb_final)


if __name__ == "__main__":
    main()
