#!/usr/bin/env python3
"""Convert a trained NVIDIA NuRec .usdz archive into a standard 3DGS .ply + camera start JSON."""

import argparse
import gzip
import json
import os
import zipfile
import msgpack
import numpy as np
from scipy.spatial.transform import Rotation


def extract_camera_start(images_txt, elev_m=3.0, look_ahead_m=18.0, n_cruise=60):
    """Compute exact world UP vector, elevated start pose, and smooth cruise waypoints from COLMAP images.txt."""
    centers, ups, fwds = [], [], []
    with open(images_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) == 10 and p[9].lower().endswith((".jpg", ".jpeg", ".png")):
                qw, qx, qy, qz = [float(x) for x in p[1:5]]
                t = np.array([float(x) for x in p[5:8]], dtype=np.float64)
                R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                centers.append(-R.T @ t)
                ups.append(-R[1, :])
                fwds.append(R[2, :])

    if not centers:
        return None

    centers = np.array(centers)
    ups = np.array(ups)
    fwds = np.array(fwds)

    mean_up = np.mean(ups, axis=0)
    mean_up /= max(np.linalg.norm(mean_up), 1e-8)

    c0 = centers[0]
    f0 = fwds[0] / max(np.linalg.norm(fwds[0]), 1e-8)
    start_pos = c0 + elev_m * mean_up
    start_target = c0 + look_ahead_m * f0 + 0.8 * mean_up

    idx = np.linspace(0, len(centers) - 1, min(n_cruise, len(centers)), dtype=int)
    waypoints = []
    for k in idx:
        fk = fwds[k] / max(np.linalg.norm(fwds[k]), 1e-8)
        pk = centers[k] + elev_m * mean_up
        tk = centers[k] + look_ahead_m * fk + 0.8 * mean_up
        waypoints.append({
            "pos": [round(float(x), 4) for x in pk],
            "lookAt": [round(float(x), 4) for x in tk],
        })

    return {
        "camera_up": [round(float(x), 5) for x in mean_up],
        "initial_pos": [round(float(x), 4) for x in start_pos],
        "initial_look_at": [round(float(x), 4) for x in start_target],
        "cruise_waypoints": waypoints,
    }


def convert_usdz_to_3dgs_ply(usdz_path, out_ply, min_logit_opacity=-4.0, max_log_scale=3.8):
    """Unpack .nurec inside .usdz and write a standard binary_little_endian 3DGS .ply."""
    with zipfile.ZipFile(usdz_path, "r") as zf:
        nurec_names = [n for n in zf.namelist() if n.lower().endswith(".nurec")]
        if not nurec_names:
            raise FileNotFoundError(f"No .nurec payload inside {usdz_path}")
        raw = gzip.decompress(zf.read(nurec_names[0]))

    sd = msgpack.unpackb(raw, raw=False)["nre_data"]["state_dict"]

    def _arr(key):
        shp = tuple(sd[f".gaussians_nodes.gaussians.{key}.shape"])
        return np.frombuffer(sd[f".gaussians_nodes.gaussians.{key}"], dtype=np.float16).reshape(shp).astype(np.float32)

    pos = _arr("positions")
    rots = _arr("rotations")
    norms = np.linalg.norm(rots, axis=1, keepdims=True)
    rots = rots / np.maximum(norms, 1e-8)
    scales = _arr("scales")
    opacities = _arr("densities")[:, 0]
    albedo = _arr("features_albedo")
    spec = _arr("features_specular")

    keep = np.ones(len(pos), dtype=bool)
    if min_logit_opacity is not None:
        keep &= opacities > float(min_logit_opacity)
    if max_log_scale is not None:
        keep &= np.max(scales, axis=1) < float(max_log_scale)

    pos = pos[keep]
    rots = rots[keep]
    scales = scales[keep]
    opacities = opacities[keep]
    albedo = albedo[keep]
    # NuRec stores (N, 15, 3); standard 3DGS PLY stores channel-major f_rest (N, 3, 15) -> (N, 45)
    spec_3dgs = np.transpose(spec[keep].reshape(-1, 15, 3), (0, 2, 1)).reshape(-1, 45)

    n = len(pos)
    prop_names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    dt = np.dtype([(name, "<f4") for name in prop_names])
    verts = np.zeros(n, dtype=dt)
    verts["x"] = pos[:, 0]
    verts["y"] = pos[:, 1]
    verts["z"] = pos[:, 2]
    for i in range(3):
        verts[f"f_dc_{i}"] = albedo[:, i]
        verts[f"scale_{i}"] = scales[:, i]
    for i in range(45):
        verts[f"f_rest_{i}"] = spec_3dgs[:, i]
    verts["opacity"] = opacities
    for i in range(4):
        verts[f"rot_{i}"] = rots[:, i]

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ] + [f"property float {name}" for name in prop_names] + ["end_header\n"]

    os.makedirs(os.path.dirname(os.path.abspath(out_ply)), exist_ok=True)
    with open(out_ply, "wb") as f:
        f.write("\n".join(header_lines).encode("ascii"))
        verts.tofile(f)

    return n


def main():
    ap = argparse.ArgumentParser(description="Convert NuRec .usdz to standard 3DGS .ply + camera start JSON")
    ap.add_argument("--usdz", required=True)
    ap.add_argument("--out-ply", required=True)
    ap.add_argument("--images-txt", default="")
    ap.add_argument("--out-cam-json", default="")
    ap.add_argument("--min-logit-opacity", type=float, default=-4.0)
    ap.add_argument("--max-log-scale", type=float, default=3.8)
    args = ap.parse_args()

    n = convert_usdz_to_3dgs_ply(
        args.usdz,
        args.out_ply,
        min_logit_opacity=args.min_logit_opacity,
        max_log_scale=args.max_log_scale,
    )
    print(f"[USDZ->PLY] Exported {n:,} Gaussians -> {args.out_ply} ({os.path.getsize(args.out_ply)/(1024*1024):.2f} MB)")

    if args.images_txt and os.path.exists(args.images_txt):
        cam_json = args.out_cam_json or os.path.splitext(args.out_ply)[0].replace("_3dgs", "") + "_camera_start.json"
        meta = extract_camera_start(args.images_txt)
        if meta:
            with open(cam_json, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            print(f"[USDZ->PLY] Saved camera start JSON -> {cam_json}")


if __name__ == "__main__":
    main()
