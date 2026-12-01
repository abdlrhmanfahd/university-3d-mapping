import argparse
import csv
import json
import os
import subprocess
import sys
import zipfile
import cv2
import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from prepare_carla_layers import read_ply_binary_le
from fuse_lidar_camera import (
    build_pose_interpolator,
    get_interpolated_pose,
    project_to_frame,
    IMG_TIME_OFFSET,
)

CLEAN_PLY = r"C:\Users\bodya\Studio\unfold\sessions\session1_clean_4cm.ply"
OUT_DIR = r"C:\Users\bodya\Studio\unfold\sessions\carla_export"
DEFAULT_MASKS_ZIP = os.path.join(OUT_DIR, "session1_semantic_masks.zip")
DEFAULT_MASKS_DIR = os.path.join(OUT_DIR, "semantic_masks")
SEM_OUT_DIR = os.path.join(OUT_DIR, "semantic")

TRANSFORM_JSON = os.path.join(OUT_DIR, "leveling_transform.json")
MAT_PRE_PATH = os.path.join(OUT_DIR, "mat_pre.txt")
CALIB_JSON = os.path.join(REPO_DIR, "calib", "calib_final.json")
DECODED_DIR = r"C:\Users\bodya\Studio\unfold\sessions\Session_1\Session_1\multi_left_20261105_101728\decoded"
IMAGES_INDEX_CSV = os.path.join(DECODED_DIR, "images_index.csv")

SEM_PLY = os.path.join(OUT_DIR, "session1_semantic_3d.ply")
SEM_BIN = os.path.join(OUT_DIR, "session1_semantic_3d.bin")
SEM_PREVIEW = os.path.join(REPO_DIR, "docs", "images", "semantic_3d_preview.png")

CLASS_NAMES = [
    "other",    # 0
    "wall",     # 1
    "floor",    # 2
    "ceiling",  # 3
    "door",     # 4
    "glass",    # 5
    "table",    # 6
    "chair",    # 7
    "person",   # 8 (dynamic filter)
]

CLASS_RGB = np.array(
    [
        [120, 120, 120],  # 0 other
        [235, 200, 165],  # 1 wall
        [70, 115, 175],   # 2 floor
        [200, 205, 215],  # 3 ceiling
        [135, 75, 45],    # 4 door
        [40, 225, 245],   # 5 glass
        [255, 145, 35],   # 6 table/bench/cabinet
        [55, 215, 95],    # 7 chair/stool
        [245, 45, 65],    # 8 person
    ],
    dtype=np.uint8,
)


def write_ply_semantic_binary(path, x, y, z, rgb, cls_ids, intensity):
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
        "property uchar scalar_SemanticClass\n"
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
            ("scalar_SemanticClass", "u1"),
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
    verts["scalar_SemanticClass"] = cls_ids.astype(np.uint8)
    verts["scalar_Intensity"] = intensity.astype(np.float32)
    with open(path, "wb") as f:
        f.write(header)
        verts.tofile(f)


def resolve_masks_dir(masks_dir, masks_zip):
    if os.path.isdir(masks_dir) and any(f.endswith(".png") for f in os.listdir(masks_dir)):
        return masks_dir
    sub_candidate = os.path.join(masks_dir, "masks")
    if os.path.isdir(sub_candidate) and any(f.endswith(".png") for f in os.listdir(sub_candidate)):
        return sub_candidate

    if not os.path.exists(masks_zip):
        raise FileNotFoundError(
            f"Semantic masks not found at {masks_dir} or {masks_zip}. "
            "Run notebooks/stage_b_semantic_segmentation.ipynb on Google Colab first."
        )

    os.makedirs(masks_dir, exist_ok=True)
    with zipfile.ZipFile(masks_zip, "r") as zf:
        zf.extractall(masks_dir)
    if os.path.isdir(sub_candidate) and any(f.endswith(".png") for f in os.listdir(sub_candidate)):
        return sub_candidate
    return masks_dir


def cluster_semantic_objects(x, y, z, cls_ids, voxel_size=0.10, min_points_by_class=None):
    """Extract 3D bounding boxes for discrete door, glass, table, and chair clusters."""
    if min_points_by_class is None:
        min_points_by_class = {4: 60, 5: 60, 6: 80, 7: 35}

    objects = []
    for cid, min_pts in min_points_by_class.items():
        mask = cls_ids == cid
        if np.sum(mask) < min_pts:
            continue
        pts = np.stack([x[mask], y[mask], z[mask]], axis=1)
        pmin = pts.min(axis=0)
        ijk = np.floor((pts - pmin) / voxel_size).astype(np.int32)
        grid_shape = ijk.max(axis=0) + 1
        occ = np.zeros(grid_shape, dtype=np.uint8)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = 1

        struct = np.ones((3, 3, 3), dtype=np.int32)
        labeled, _ = label(occ, structure=struct)
        pt_labels = labeled[ijk[:, 0], ijk[:, 1], ijk[:, 2]]

        uniq, counts = np.unique(pt_labels, return_counts=True)
        obj_idx = 0
        for lbl_id, cnt in zip(uniq, counts):
            if lbl_id == 0 or cnt < min_pts:
                continue
            cpts = pts[pt_labels == lbl_id]
            cmin = cpts.min(axis=0)
            cmax = cpts.max(axis=0)
            center = 0.5 * (cmin + cmax)
            dims = cmax - cmin
            obj_idx += 1
            objects.append(
                {
                    "class_id": int(cid),
                    "class_name": CLASS_NAMES[cid],
                    "instance": f"{CLASS_NAMES[cid]}_{obj_idx:03d}",
                    "points": int(cnt),
                    "center": [round(float(v), 3) for v in center],
                    "size": [round(float(v), 3) for v in dims],
                    "min": [round(float(v), 3) for v in cmin],
                    "max": [round(float(v), 3) for v in cmax],
                }
            )
    return objects


def render_semantic_preview(x, y, z, rgb):
    bgr = rgb[:, ::-1]
    H, W = 720, 1280
    canvas = np.full((H, W, 3), 20, dtype=np.uint8)
    w_left = 680
    w_right = W - w_left - 10
    canvas[:, w_left : w_left + 10] = 50

    # Top-down semantic floorplan (Z <= 2.65 so ceiling doesn't hide tables/chairs)
    m_top = z <= 2.65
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

    # 3D semantic perspective of the final lab from (0.5, -17.0, 1.35) -> (7.5, -14.5, 1.20)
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

    cv2.putText(canvas, "3D Semantic Floorplan (Mask2Former + LiDAR)", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Final Lab 3D Semantic Classes", (w_left + 25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    os.makedirs(os.path.dirname(SEM_PREVIEW), exist_ok=True)
    cv2.imwrite(SEM_PREVIEW, canvas)
    print(f"Saved semantic 3D preview: {SEM_PREVIEW}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks-dir", default=DEFAULT_MASKS_DIR)
    parser.add_argument("--masks-zip", default=DEFAULT_MASKS_ZIP)
    args = parser.parse_args()

    masks_dir = resolve_masks_dir(args.masks_dir, args.masks_zip)
    print(f"Using semantic masks from: {masks_dir}")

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

    num_classes = len(CLASS_NAMES)
    votes = np.zeros((len(p_raw), num_classes), dtype=np.float32)

    used_frames = 0
    for k, row in enumerate(saved_rows):
        base = os.path.splitext(os.path.basename(row["saved_as"]))[0] + ".png"
        mpath = os.path.join(masks_dir, base)
        if not os.path.exists(mpath):
            continue
        cls_mask = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
        if cls_mask is None:
            continue

        dt = (float(row["stamp"]) - t0) + IMG_TIME_OFFSET
        R_wi, pos_wi, R_li, pos_li = get_interpolated_pose(dt, *pose_interp)
        res = project_to_frame(p_raw, R_wi, pos_wi, R_li, pos_li, R_lc, t_lc, K, D, min_d=0.35, max_d=10.0)
        if res is None:
            continue
        idx_v, u_v, v_v, z_v = res
        lbls = np.clip(cls_mask[v_v, u_v], 0, num_classes - 1)
        w = (1.0 / (z_v * z_v + 0.5)).astype(np.float32)
        np.add.at(votes, (idx_v, lbls), w)
        used_frames += 1
        if used_frames % 60 == 0 or (k + 1) == len(saved_rows):
            print(f"  Projected {used_frames} semantic masks...")

    assert used_frames > 0, "Zero matching semantic masks found!"

    # Winning class per point; strip person (class 8) dynamic trail!
    total_w = votes.sum(axis=1)
    best_cls = np.argmax(votes, axis=1).astype(np.uint8)
    best_cls[total_w == 0] = 0

    person_mask = best_cls == 8
    person_cnt = int(np.sum(person_mask))
    keep_mask = ~person_mask
    print(f"Filtered {person_cnt:,} dynamic 'person' points; keeping {int(np.sum(keep_mask)):,} static semantic points.")

    kx, ky, kz = x[keep_mask], y[keep_mask], z[keep_mask]
    k_cls = best_cls[keep_mask]
    k_int = intensity[keep_mask]
    k_rgb = CLASS_RGB[k_cls]

    os.makedirs(SEM_OUT_DIR, exist_ok=True)
    write_ply_semantic_binary(SEM_PLY, kx, ky, kz, k_rgb, k_cls, k_int)
    print(f"Wrote {SEM_PLY} ({os.path.getsize(SEM_PLY) / (1024 * 1024):.2f} MB)")

    # Write per-class PLY layers
    for cid in range(1, 8):
        cname = CLASS_NAMES[cid]
        cm = k_cls == cid
        cnt = int(np.sum(cm))
        print(f"  Class {cid} ({cname}): {cnt:,} points")
        if cnt > 0:
            write_ply_semantic_binary(
                os.path.join(SEM_OUT_DIR, f"{cname}.ply"),
                kx[cm], ky[cm], kz[cm], k_rgb[cm], k_cls[cm], k_int[cm],
            )

    # Cluster 3D objects into bounding boxes for Blender / CARLA
    objs = cluster_semantic_objects(kx, ky, kz, k_cls)
    objs_json = os.path.join(SEM_OUT_DIR, "semantic_objects.json")
    with open(objs_json, "w", encoding="utf-8") as f:
        json.dump(objs, f, indent=2)
    print(f"Clustered {len(objs)} semantic 3D objects -> {objs_json}")

    render_semantic_preview(kx, ky, kz, k_rgb)

    cc_exe = r"C:\Program Files\CloudCompare\CloudCompare.exe"
    if os.path.exists(cc_exe):
        cmd = [
            cc_exe, "-SILENT", "-NO_TIMESTAMP",
            "-O", SEM_PLY, "-C_EXPORT_FMT", "BIN", "-SAVE_CLOUDS", "FILE", SEM_BIN,
        ]
        subprocess.run(cmd, check=False)
        if os.path.exists(SEM_BIN):
            print(f"Wrote CloudCompare semantic cloud: {SEM_BIN} ({os.path.getsize(SEM_BIN) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
