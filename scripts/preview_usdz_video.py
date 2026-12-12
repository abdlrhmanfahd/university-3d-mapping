#!/usr/bin/env python3
"""Render a side-by-side drive-through preview MP4 directly from a trained NuRec .usdz + COLMAP dataset."""

import argparse
import gzip
import os
import shutil
import subprocess
import zipfile
import cv2
import msgpack
import numpy as np
from scipy.spatial.transform import Rotation

SH_C0 = 0.28209479177387814


def load_nurec_gaussians(usdz_path, min_opacity=0.08):
    """Extract (positions, bgr_float, radius_3d, opacity) from the .nurec payload inside a .usdz archive."""
    with zipfile.ZipFile(usdz_path, "r") as zf:
        nurec_names = [n for n in zf.namelist() if n.lower().endswith(".nurec")]
        if not nurec_names:
            raise FileNotFoundError(f"No .nurec file found inside {usdz_path}")
        raw = gzip.decompress(zf.read(nurec_names[0]))

    data = msgpack.unpackb(raw, raw=False)
    sd = data["nre_data"]["state_dict"]

    def _arr(key):
        shp = tuple(sd[f".gaussians_nodes.gaussians.{key}.shape"])
        return np.frombuffer(sd[f".gaussians_nodes.gaussians.{key}"], dtype=np.float16).reshape(shp).astype(np.float32)

    pos = _arr("positions")
    scales = _arr("scales")
    dens = _arr("densities")[:, 0]
    albedo = _arr("features_albedo")

    opacity = 1.0 / (1.0 + np.exp(-np.clip(dens, -20.0, 20.0)))
    keep = opacity >= min_opacity
    pos = pos[keep]
    opacity = opacity[keep]
    radius_3d = np.clip(np.mean(np.exp(np.clip(scales[keep], -10.0, 3.0)), axis=1), 0.02, 0.20)

    rgb = np.clip(0.5 + SH_C0 * albedo[keep], 0.0, 1.0)
    bgr_u8 = (rgb[:, ::-1] * 255.0).astype(np.uint8)
    return pos, bgr_u8, radius_3d, opacity


def load_colmap_cameras_and_images(sparse_dir):
    """Parse COLMAP cameras.txt and images.txt (OPENCV_FISHEYE)."""
    cams = {}
    with open(os.path.join(sparse_dir, "cameras.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            cid = int(p[0])
            cams[cid] = {
                "width": int(p[2]),
                "height": int(p[3]),
                "params": [float(x) for x in p[4:12]],
            }

    imgs = []
    with open(os.path.join(sparse_dir, "images.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            # Pose lines have 10 fields: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
            if len(p) == 10 and p[9].lower().endswith((".jpg", ".jpeg", ".png")):
                imgs.append({
                    "id": int(p[0]),
                    "qvec": [float(x) for x in p[1:5]],
                    "tvec": np.array([float(x) for x in p[5:8]], dtype=np.float64),
                    "camera_id": int(p[8]),
                    "name": p[9],
                })
    return cams, imgs


def render_gaussian_frame(pos, bgr_u8, radius_3d, opacity, R_cw, t_cw, K_s, D, out_w=640, out_h=480, max_d=85.0):
    """Project depth-sorted 3D Gaussians using exact OpenCV fisheye intrinsics onto a 640x480 canvas."""
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    sky_row = np.linspace(95, 30, out_h, dtype=np.uint8)[:, None]
    canvas[:, :, 0] = sky_row
    canvas[:, :, 1] = (sky_row * 0.75).astype(np.uint8)
    canvas[:, :, 2] = (sky_row * 0.70).astype(np.uint8)

    p_cam = (pos.astype(np.float64) @ R_cw.T) + t_cw
    zc = p_cam[:, 2]
    m = (zc > 0.35) & (zc < max_d)
    if not np.any(m):
        return canvas

    p_f = p_cam[m]
    z_f = zc[m]
    col_f = bgr_u8[m]
    rad_f = radius_3d[m]

    uv, _ = cv2.fisheye.projectPoints(p_f.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_s, D)
    uv = uv.reshape(-1, 2)
    u = np.round(uv[:, 0]).astype(np.int32)
    v = np.round(uv[:, 1]).astype(np.int32)

    in_b = (u >= -4) & (u < out_w + 4) & (v >= -4) & (v < out_h + 4)
    if not np.any(in_b):
        return canvas

    u, v, z_f, col_f, rad_f = u[in_b], v[in_b], z_f[in_b], col_f[in_b], rad_f[in_b]
    px_rad = np.clip(np.round(K_s[0, 0] * rad_f / z_f).astype(np.int32), 1, 4)

    ord_d = np.argsort(-z_f)
    for idx in ord_d:
        r = int(px_rad[idx])
        c = (int(col_f[idx, 0]), int(col_f[idx, 1]), int(col_f[idx, 2]))
        cv2.circle(canvas, (int(u[idx]), int(v[idx])), r, c, -1)
    return canvas


def _draw_banner(img, label, color=(255, 255, 255)):
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 34), (10, 14, 22), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.putText(img, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Render drive-through preview MP4 from NuRec .usdz + 3dgut_dataset")
    ap.add_argument("--usdz", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--snapshot-png", default="")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=float, default=15.0)
    args = ap.parse_args()

    pos, bgr_u8, radius_3d, opacity = load_nurec_gaussians(args.usdz)
    print(f"[Preview] Loaded {len(pos):,} Gaussians from {os.path.basename(args.usdz)}")

    sparse_dir = os.path.join(args.dataset_dir, "sparse", "0")
    images_dir = os.path.join(args.dataset_dir, "images")
    cams, imgs = load_colmap_cameras_and_images(sparse_dir)

    picked = imgs[:: max(1, int(args.stride))]
    out_w, out_h = 640, 480
    full_w, full_h = out_w * 2, out_h
    os.makedirs(os.path.dirname(os.path.abspath(args.out_mp4)), exist_ok=True)
    tmp_mp4 = args.out_mp4 + ".raw.mp4"
    vw = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (full_w, full_h))

    snap_indices = {len(picked) // 4, min(len(picked) - 1, (3 * len(picked)) // 4)}
    snaps = []

    for i, im_meta in enumerate(picked):
        cam = cams[im_meta["camera_id"]]
        sx = out_w / float(cam["width"])
        sy = out_h / float(cam["height"])
        fx, fy, cx, cy = cam["params"][:4]
        K_s = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
        D = np.array(cam["params"][4:8], dtype=np.float64)

        qw, qx, qy, qz = im_meta["qvec"]
        R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        ren = render_gaussian_frame(pos, bgr_u8, radius_3d, opacity, R_cw, im_meta["tvec"], K_s, D, out_w=out_w, out_h=out_h)

        src_img = os.path.join(images_dir, im_meta["name"])
        real = cv2.imread(src_img)
        if real is None:
            real = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        else:
            real = cv2.resize(real, (out_w, out_h), interpolation=cv2.INTER_AREA)

        _draw_banner(real, f"Real QCar2 Camera ({im_meta['name']})", (245, 245, 245))
        _draw_banner(ren, f"3DGUT .usdz Map ({len(pos):,} Gaussians)", (120, 240, 255))

        frame = np.hstack([real, ren])
        vw.write(frame)
        if i in snap_indices:
            snaps.append(frame)

    vw.release()
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_mp4, "-c:v", "libx264", "-pix_fmt", "yuv420p", args.out_mp4],
            check=True,
        )
        os.remove(tmp_mp4)
    else:
        os.replace(tmp_mp4, args.out_mp4)

    if args.snapshot_png and snaps:
        cv2.imwrite(args.snapshot_png, np.vstack(snaps))
        print(f"[Preview] Saved snapshot -> {args.snapshot_png}")

    print(f"[Preview] Wrote {len(picked)} frames -> {args.out_mp4} ({os.path.getsize(args.out_mp4)/(1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
