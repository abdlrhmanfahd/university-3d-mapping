"""Stage 3 (NuRec / 3DGUT): 6-DoF Fisheye COLMAP Dataset Builder, Dynamic Masking & QA Reprojection."""

import csv
import json
import math
import os
import shutil
import zipfile
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from pipeline.colmap_writer import (
    write_cameras_bin_and_txt,
    write_images_bin_and_txt,
    write_points3d_bin_and_txt,
)
from pipeline.io_utils import load_ply, save_trajectory_csv


def _load_pose_interpolator(mat_pre_path):
    mat = np.loadtxt(mat_pre_path)
    t_mat = mat[:, 0]
    keep = np.concatenate(([True], np.diff(t_mat) > 1e-6))
    t_mat = t_mat[keep]
    mat = mat[keep]

    r_wi = Rotation.from_euler("xyz", mat[:, 1:4], degrees=True)
    t_wi = mat[:, 4:7]
    r_li = Rotation.from_euler("xyz", mat[:, 7:10], degrees=True)
    t_li = mat[:, 10:13]
    return t_mat, Slerp(t_mat, r_wi), t_wi, Slerp(t_mat, r_li), t_li


def _interp_pose(dt, t_mat, slerp_wi, t_wi, slerp_li, t_li):
    dt_c = float(np.clip(dt, t_mat[0], t_mat[-1]))
    R_wi = slerp_wi([dt_c])[0].as_matrix()
    R_li = slerp_li([dt_c])[0].as_matrix()
    pos_wi = np.array([np.interp(dt_c, t_mat, t_wi[:, k]) for k in range(3)], dtype=np.float64)
    pos_li = np.array([np.interp(dt_c, t_mat, t_li[:, k]) for k in range(3)], dtype=np.float64)
    return R_wi, pos_wi, R_li, pos_li


def _load_calib(calib_json_path, intrinsics_yaml_path):
    with open(calib_json_path, "r", encoding="utf-8") as f:
        calib = json.load(f)
    T_lc = calib["results"]["T_lidar_camera"]
    t_lc = np.array(T_lc[:3], dtype=np.float64)
    R_lc = Rotation.from_quat(T_lc[3:7]).as_matrix()

    img_w, img_h = 1640, 1232
    fx, fy, cx, cy = calib["camera"]["intrinsics"]
    k1, k2, k3, k4 = calib["camera"]["distortion_coeffs"]
    if intrinsics_yaml_path and os.path.exists(intrinsics_yaml_path):
        with open(intrinsics_yaml_path, "r", encoding="utf-8") as f:
            iy = yaml.safe_load(f)
        img_w = int(iy.get("image_width", img_w))
        img_h = int(iy.get("image_height", img_h))
        fx = float(iy.get("fx", fx))
        fy = float(iy.get("fy", fy))
        cx = float(iy.get("cx", cx))
        cy = float(iy.get("cy", cy))
        k1 = float(iy.get("k1", k1))
        k2 = float(iy.get("k2", k2))
        k3 = float(iy.get("k3", k3))
        k4 = float(iy.get("k4", k4))

    return {
        "width": img_w,
        "height": img_h,
        "params": [fx, fy, cx, cy, k1, k2, k3, k4],
        "R_lc": R_lc,
        "t_lc": t_lc,
    }


def _extract_dynamic_masks(masks_zip, out_masks_dir, keyframes, dyn_classes):
    """Convert Mask2Former semantic masks (class IDs / JSON) into white=static, black=dynamic PNG masks."""
    if not masks_zip or not os.path.exists(masks_zip):
        return 0
    os.makedirs(out_masks_dir, exist_ok=True)
    dyn_set = {c.lower() for c in dyn_classes}
    count = 0

    with zipfile.ZipFile(masks_zip, "r") as zf:
        names = set(zf.namelist())
        class_map = {}
        for cand in ("classes.json", "ade20k_classes.json", "id2label.json"):
            if cand in names:
                class_map = json.loads(zf.read(cand).decode("utf-8"))
                break
        # Fallback ADE20K common dynamic class IDs (person=12, car=20, bus=80, bicycle=116, truck=83)
        dyn_ids = {12, 20, 80, 83, 102, 116}
        for k, v in class_map.items():
            if any(dc in str(v).lower() for dc in dyn_set):
                dyn_ids.add(int(k))

        for kf in keyframes:
            base = os.path.splitext(os.path.basename(kf["src_rel"]))[0]
            # Look for matching mask PNG/NPY in zip
            match = None
            for ext in (".png", ".npy"):
                for prefix in ("", "masks/"):
                    c_name = f"{prefix}{base}{ext}"
                    if c_name in names:
                        match = c_name
                        break
                if match:
                    break
            if not match:
                continue

            raw_bytes = zf.read(match)
            if match.endswith(".npy"):
                import io
                seg = np.load(io.BytesIO(raw_bytes))
                static_mask = np.where(np.isin(seg, list(dyn_ids)), 0, 255).astype(np.uint8)
            else:
                arr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
                if arr.ndim == 2 and arr.max() < 200:
                    static_mask = np.where(np.isin(arr, list(dyn_ids)), 0, 255).astype(np.uint8)
                else:
                    # Already binary mask PNG (white=keep / black=ignore or vice versa)
                    gray = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
                    static_mask = np.where(gray > 127, 255, 0).astype(np.uint8)

            out_name = kf["colmap_name"] + ".png" if not kf["colmap_name"].endswith(".png") else kf["colmap_name"]
            # Write both <stem>.png and <filename>.png conventions compatibility -> use <colmap_name> stem
            cv2.imwrite(os.path.join(out_masks_dir, f"{os.path.splitext(kf['colmap_name'])[0]}.png"), static_mask)
            count += 1
    return count


def _render_reprojection_qa(out_png, keyframes, cam_info, seed_xyz, min_d=0.4, max_d=35.0):
    """Project metric LiDAR seed_xyz onto 2 sample keyframes using exact exported COLMAP pose/intrinsics."""
    K = np.array([
        [cam_info["params"][0], 0.0, cam_info["params"][2]],
        [0.0, cam_info["params"][1], cam_info["params"][3]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    D = np.array(cam_info["params"][4:8], dtype=np.float64)
    W, H = cam_info["width"], cam_info["height"]

    picks = [keyframes[len(keyframes) // 4], keyframes[min(len(keyframes) - 1, (3 * len(keyframes)) // 4)]]
    panels = []
    for kf in picks:
        bgr = cv2.imread(kf["dst_img_path"], cv2.IMREAD_COLOR)
        qw, qx, qy, qz = kf["qvec"]
        R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        t_cw = np.array(kf["tvec"], dtype=np.float64)

        p_cam = (seed_xyz.astype(np.float64) @ R_cw.T) + t_cw
        zc = p_cam[:, 2]
        m = (zc > min_d) & (zc < max_d)
        if np.any(m):
            p_f = p_cam[m]
            z_f = zc[m]
            uv, _ = cv2.fisheye.projectPoints(p_f.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
            uv = uv.reshape(-1, 2)
            u = np.round(uv[:, 0]).astype(np.int32)
            v = np.round(uv[:, 1]).astype(np.int32)
            in_b = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            u, v, z_f = u[in_b], v[in_b], z_f[in_b]
            dn = np.clip((z_f - min_d) / max(max_d - min_d, 1.0), 0.0, 1.0)
            hue = ((1.0 - dn) * 120.0).astype(np.uint8)
            hsv = np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], axis=-1)[None, :, :]
            cols = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]
            ord_d = np.argsort(-z_f)
            for idx in ord_d[::3]:
                cv2.circle(bgr, (int(u[idx]), int(v[idx])), 2, tuple(int(c) for c in cols[idx]), -1)

        sm = cv2.resize(bgr, (820, 616), interpolation=cv2.INTER_AREA)
        cv2.putText(sm, f"3DGUT COLMAP Pose Check: {kf['colmap_name']}", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(sm, f"3DGUT COLMAP Pose Check: {kf['colmap_name']}", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (80, 255, 255), 2, cv2.LINE_AA)
        panels.append(sm)

    cv2.imwrite(out_png, np.hstack(panels))


def run_stage_colmap_3dgut(clean_ply, origin_offset_json, mat_pre_path, images_index_csv, frames_root, masks_zip, run_dir, cfg, repo_dir):
    """Export 3dgut_dataset/ (images, masks, sparse/0 COLMAP bin+txt), trajectory_leveled.csv & reprojection QA."""
    ccfg = cfg.get("calib", {})
    ncfg = cfg.get("nurec_export", {})
    calib_json = ccfg.get("calib_json", "calib/calib_final.json")
    intr_yaml = ccfg.get("intrinsics_yaml", "calib/intrinsics.yaml")
    calib_abs = calib_json if os.path.isabs(calib_json) else os.path.join(repo_dir, calib_json)
    intr_abs = intr_yaml if os.path.isabs(intr_yaml) else os.path.join(repo_dir, intr_yaml)

    cam_info = _load_calib(calib_abs, intr_abs)
    img_offset = float(ccfg.get("img_time_offset", -0.0265))

    with open(origin_offset_json, "r", encoding="utf-8") as f:
        ometa = json.load(f)
    R_lvl = np.array(ometa["rotation_matrix"], dtype=np.float64)
    offset_lvl = np.array(ometa["offset_xyz"], dtype=np.float64)

    pose_interp = _load_pose_interpolator(mat_pre_path)
    t_mat = pose_interp[0]

    with open(images_index_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Empty images_index.csv: {images_index_csv}")

    t0 = float(rows[0]["stamp"])
    saved_rows = [r for r in rows if r.get("saved_as")]

    min_dist = float(ncfg.get("keyframe_min_dist_m", 0.45))
    min_yaw = float(ncfg.get("keyframe_min_yaw_deg", 6.0))
    max_frames = int(ncfg.get("max_frames", 600))

    ds_dir = os.path.join(run_dir, "3dgut_dataset")
    img_out_dir = os.path.join(ds_dir, "images")
    sparse_dir = os.path.join(ds_dir, "sparse", "0")
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(sparse_dir, exist_ok=True)

    keyframes = []
    all_traj_t = []
    all_traj_xyz = []
    all_traj_hdg = []

    last_pos = None
    last_fwd = None

    for r in saved_rows:
        dt = (float(r["stamp"]) - t0) + img_offset
        if dt < t_mat[0] - 0.1 or dt > t_mat[-1] + 0.1:
            continue
        src_p = os.path.join(frames_root, r["saved_as"])
        if not os.path.exists(src_p):
            continue

        R_wi, pos_wi, R_li, pos_li = _interp_pose(dt, *pose_interp)
        # World camera center in raw SLAM -> leveled frame
        C_raw = R_wi @ (R_li @ cam_info["t_lc"] + pos_li) + pos_wi
        C_lvl = (R_lvl @ C_raw) - offset_lvl

        # World-to-camera rotation & translation in leveled metric coordinates
        R_cw = cam_info["R_lc"].T @ R_li.T @ R_wi.T @ R_lvl.T
        t_cw = -R_cw @ C_lvl

        # Camera +Z optical axis in leveled world (for heading & yaw keyframe threshold)
        fwd = R_cw.T[:, 2]
        hdg_deg = math.degrees(math.atan2(fwd[1], fwd[0]))
        all_traj_t.append(dt)
        all_traj_xyz.append(C_lvl)
        all_traj_hdg.append(hdg_deg)

        select = False
        if last_pos is None:
            select = True
        else:
            dist = float(np.linalg.norm(C_lvl - last_pos))
            cos_a = float(np.clip(np.dot(fwd[:2], last_fwd[:2]) / max(np.linalg.norm(fwd[:2]) * np.linalg.norm(last_fwd[:2]), 1e-6), -1.0, 1.0))
            dyaw = math.degrees(math.acos(cos_a))
            if dist >= min_dist or dyaw >= min_yaw:
                select = True

        if select and len(keyframes) < max_frames:
            iid = len(keyframes) + 1
            col_name = f"frame_{iid:05d}.jpg"
            dst_img = os.path.join(img_out_dir, col_name)
            shutil.copy2(src_p, dst_img)

            q_xyzw = Rotation.from_matrix(R_cw).as_quat()
            q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
            keyframes.append({
                "id": iid,
                "qvec": q_wxyz,
                "tvec": [float(t_cw[0]), float(t_cw[1]), float(t_cw[2])],
                "camera_id": 1,
                "name": col_name,
                "colmap_name": col_name,
                "src_rel": r["saved_as"],
                "dst_img_path": dst_img,
            })
            last_pos = C_lvl
            last_fwd = fwd

    if len(keyframes) < 2:
        raise RuntimeError("Fewer than 2 valid synchronized keyframes matched between images_index.csv and mat_pre.txt.")

    # Save full dense leveled camera/car trajectory CSV for OpenDRIVE
    traj_csv = os.path.join(run_dir, "trajectory_leveled.csv")
    save_trajectory_csv(traj_csv, np.array(all_traj_t), np.array(all_traj_xyz), np.array(all_traj_hdg))

    # Downsample clean LiDAR cloud for 3DGUT geometric point seed (max points3d_max_count)
    seed_xyz, _, seed_rgb = load_ply(clean_ply)
    max_pts = int(ncfg.get("points3d_max_count", 250000))
    if len(seed_xyz) > max_pts:
        idx_sub = np.linspace(0, len(seed_xyz) - 1, max_pts, dtype=int)
        seed_xyz = seed_xyz[idx_sub]
        seed_rgb = seed_rgb[idx_sub] if seed_rgb is not None else None

    write_cameras_bin_and_txt(sparse_dir, [{"id": 1, "width": cam_info["width"], "height": cam_info["height"], "params": cam_info["params"]}])
    write_images_bin_and_txt(sparse_dir, keyframes)
    write_points3d_bin_and_txt(sparse_dir, seed_xyz, seed_rgb)

    masks_cnt = _extract_dynamic_masks(
        masks_zip,
        os.path.join(ds_dir, "masks"),
        keyframes,
        ncfg.get("dynamic_mask_classes", ["car", "person"]),
    )

    qa_reproj = os.path.join(run_dir, "qa_reprojection_check.png")
    _render_reprojection_qa(
        qa_reproj,
        keyframes,
        cam_info,
        seed_xyz,
        min_d=float(ncfg.get("qa_reproj_min_d", 0.4)),
        max_d=float(ncfg.get("qa_reproj_max_d", 35.0)),
    )

    # Also synthesize ground_dtm.npz quick summary for s5_opendrive elevation lookup
    print(f"[Stage 3-NuRec] Exported {len(keyframes)} keyframes ({masks_cnt} masks), {len(seed_xyz):,} 3DGUT seed pts -> {ds_dir}")
    return {
        "dataset_dir": ds_dir,
        "sparse_dir": sparse_dir,
        "keyframes": len(keyframes),
        "masks": masks_cnt,
        "seed_points": int(len(seed_xyz)),
        "trajectory_leveled": traj_csv,
        "qa_reprojection": qa_reproj,
    }
