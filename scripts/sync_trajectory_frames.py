import csv
import json
import os
import sys
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from level_pcd_hq import read_pcd_header_and_arrays, fit_dominant_plane_ransac, rodrigues_align_to_z

PCD_PATH = r"C:\Users\bodya\Studio\unfold\sessions\session1_map_hq_clean.pcd"
CLEAN_PLY_PATH = r"C:\Users\bodya\Studio\unfold\sessions\session1_clean_4cm.ply"
MAT_PRE_PATH = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\mat_pre.txt"
IMAGES_INDEX_CSV = r"C:\Users\bodya\Studio\unfold\sessions\Session_1\Session_1\multi_left_20261105_101728\decoded\images_index.csv"
TRANSFORM_JSON = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\leveling_transform.json"
TRAJ_CSV = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\trajectory_leveled.csv"
FRAME_MAP_PNG = os.path.join(REPO_DIR, "docs", "images", "trajectory_frame_map.png")

KEY_FRAMES = [
    "frame_00000.jpg",
    "frame_00720.jpg",
    "frame_01440.jpg",
    "frame_02160.jpg",
    "frame_02895.jpg",
    "frame_03615.jpg",
    "frame_04335.jpg",
    "frame_05055.jpg",
]


def compute_or_load_transform():
    if os.path.exists(TRANSFORM_JSON):
        with open(TRANSFORM_JSON, "r", encoding="utf-8") as f:
            tf = json.load(f)
        print(f"Loaded existing transform from {TRANSFORM_JSON} (tilt={tf['tilt_deg']:.2f} deg)")
        return tf

    xyz, _ = read_pcd_header_and_arrays(PCD_PATH)
    n, mean, tilt_deg, _ = fit_dominant_plane_ransac(xyz, subsample_n=30000)
    R = rodrigues_align_to_z(n)
    step = max(1, len(xyz) // 500_000)
    sub = (xyz[::step] - mean.astype(np.float32)) @ R.T.astype(np.float32)
    z_p2 = float(np.percentile(sub[:, 2], 2))
    med_x = float(np.median(sub[:, 0]))
    med_y = float(np.median(sub[:, 1]))

    tf = {
        "tilt_deg": float(tilt_deg),
        "mean": mean.tolist(),
        "R": R.tolist(),
        "z_p2": z_p2,
        "med_x": med_x,
        "med_y": med_y,
    }
    os.makedirs(os.path.dirname(TRANSFORM_JSON), exist_ok=True)
    with open(TRANSFORM_JSON, "w", encoding="utf-8") as f:
        json.dump(tf, f, indent=2)
    print(f"Saved leveling transform to {TRANSFORM_JSON} (tilt={tilt_deg:.2f} deg)")
    return tf


def read_ply_xyz_fast(path):
    with open(path, "rb") as f:
        in_vertex = False
        vertex_count = 0
        props = []
        type_map = {
            "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
            "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
            "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
            "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
        }
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element "):
                parts = line.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                props.append((parts[2], parts[1]))
            elif line == "end_header":
                offset = f.tell()
                break
        dt = np.dtype([(n, ("<" + type_map[t] if type_map[t] not in ("u1", "i1") else type_map[t])) for n, t in props])
        f.seek(offset)
        arr = np.fromfile(f, dtype=dt, count=vertex_count)
    return arr["x"].astype(np.float32), arr["y"].astype(np.float32), arr["z"].astype(np.float32)


def main():
    tf = compute_or_load_transform()
    mean = np.array(tf["mean"], dtype=np.float64)
    R = np.array(tf["R"], dtype=np.float64)

    mat = np.loadtxt(MAT_PRE_PATH)
    t_mat = mat[:, 0]
    pos_raw = mat[:, 4:7]
    pos_lvl = (pos_raw - mean) @ R.T
    pos_lvl[:, 0] -= tf["med_x"]
    pos_lvl[:, 1] -= tf["med_y"]
    pos_lvl[:, 2] -= tf["z_p2"]

    # Compute smooth heading_deg
    headings = np.zeros(len(pos_lvl), dtype=np.float64)
    for i in range(len(pos_lvl)):
        j = min(i + 5, len(pos_lvl) - 1)
        k = max(i - 5, 0)
        dx = pos_lvl[j, 0] - pos_lvl[k, 0]
        dy = pos_lvl[j, 1] - pos_lvl[k, 1]
        headings[i] = float(np.degrees(np.arctan2(dy, dx))) if (dx * dx + dy * dy) > 1e-6 else (headings[i - 1] if i > 0 else 0.0)

    with open(TRAJ_CSV, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["t", "x", "y", "z", "heading_deg"])
        for i in range(len(t_mat)):
            w.writerow([f"{t_mat[i]:.4f}", f"{pos_lvl[i,0]:.4f}", f"{pos_lvl[i,1]:.4f}", f"{pos_lvl[i,2]:.4f}", f"{headings[i]:.2f}"])
    print(f"Wrote {TRAJ_CSV} ({len(t_mat)} poses)")

    # Sync decoded images
    with open(IMAGES_INDEX_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t0 = float(rows[0]["stamp"])
    saved = [r for r in rows if r["saved_as"]]

    # Render trajectory_frame_map.png on cleaned floorplan
    x, y, z = read_ply_xyz_fast(CLEAN_PLY_PATH)
    res = 0.05
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    x0 = np.floor(xmin / res) * res - 1.5
    y0 = np.floor(ymin / res) * res - 1.5
    W = int(np.ceil((xmax - x0 + 1.5) / res))
    H = int(np.ceil((ymax - y0 + 1.5) / res))

    img = np.full((H, W, 3), 22, dtype=np.uint8)
    fc = (z < 0.20) | (z > 2.75)
    cx = np.clip(np.floor((x[fc] - x0) / res).astype(np.int32), 0, W - 1)
    cy = np.clip(np.floor((y[fc] - y0) / res).astype(np.int32), 0, H - 1)
    img[cy, cx] = (95, 65, 42)

    wm = (z >= 2.00) & (z <= 2.65)
    wx = np.clip(np.floor((x[wm] - x0) / res).astype(np.int32), 0, W - 1)
    wy = np.clip(np.floor((y[wm] - y0) / res).astype(np.int32), 0, H - 1)
    img[wy, wx] = (170, 170, 175)

    def to_px(px, py):
        return (int(round((px - x0) / res)), int(round((py - y0) / res)))

    # Draw trajectory polyline
    traj_pts = np.array([to_px(px, py) for px, py in pos_lvl[:, :2]], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [traj_pts], isClosed=False, color=(0, 225, 255), thickness=2, lineType=cv2.LINE_AA)

    # Flip vertically first so labels read upright!
    img = np.flipud(img).copy()

    def to_px_flipped(px, py):
        u, v = to_px(px, py)
        return (u, H - 1 - v)

    for fname in KEY_FRAMES:
        match = [r for r in saved if r["saved_as"].endswith(fname)]
        if not match:
            continue
        dt = float(match[0]["stamp"]) - t0
        idx = int(np.argmin(np.abs(t_mat - dt)))
        p = pos_lvl[idx]
        pt_u, pt_v = to_px_flipped(p[0], p[1])
        cv2.circle(img, (pt_u, pt_v), 7, (0, 60, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (pt_u, pt_v), 8, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        lbl = fname.replace("frame_", "").replace(".jpg", "")
        cv2.putText(img, lbl, (pt_u + 10, pt_v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, lbl, (pt_u + 10, pt_v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        print(f"Synced {fname} (t={dt:.1f}s) -> ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")

    os.makedirs(os.path.dirname(FRAME_MAP_PNG), exist_ok=True)
    cv2.imwrite(FRAME_MAP_PNG, img)
    print(f"Saved trajectory frame map: {FRAME_MAP_PNG}")


if __name__ == "__main__":
    main()
