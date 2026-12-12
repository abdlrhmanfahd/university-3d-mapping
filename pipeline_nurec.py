#!/usr/bin/env python3
"""Automated Photorealistic KAU Outdoor -> CARLA NuRec (3DGUT .usdz + .xodr) Pipeline CLI."""

import argparse
import os
import subprocess
import sys
import yaml

from pipeline.io_utils import load_manifest, mark_stage_done
from pipeline.stages.s1_ingest_level import run_stage_1
from pipeline.stages.s2_denoise import run_stage_2
from pipeline.stages.s3_outdoor_segment import build_ground_dtm
from pipeline.stages.s5_opendrive import run_stage_5
from pipeline.stages.s_bag_extract import discover_session_dir, resolve_session_inputs
from pipeline.stages.s_colmap_3dgut import run_stage_colmap_3dgut
from scripts.train_3dgut_runpod import generate_carla_nurec_runner, generate_remote_train_script


def write_nurec_qa(out_dir, run_name, xform_meta, clean_pts, colmap_info, xodr_stats, train_sh, carla_sh):
    qa_p = os.path.join(out_dir, "NUREC_QA_REPORT.md")
    lines = [
        f"# CARLA NuRec / 3DGUT QA Report — `{run_name}`",
        "",
        "## 1. Metric Point Cloud & Leveling",
        f"- **Input Points:** {xform_meta['input_points']:,}",
        f"- **Detected Plane Tilt:** {xform_meta['tilt_deg']:.2f}°",
        f"- **Clean LiDAR Seed Points:** {clean_pts:,}",
        "",
        "## 2. Synchronized Fisheye Camera + 3DGUT Dataset (`3dgut_dataset/`)",
        f"- **Selected Keyframes:** {colmap_info['keyframes']}",
        f"- **Dynamic Exclusion Masks:** {colmap_info['masks']}",
        f"- **Metric COLMAP `points3D`:** {colmap_info['seed_points']:,}",
        "",
        "## 3. CARLA Road Network (OpenDRIVE 1.4)",
        f"- **OpenDRIVE Map:** `{run_name}.xodr` ({xodr_stats['roads']} linked sloped segments, {xodr_stats['total_length_m']:.1f} m)",
        "",
        "## 4. Next Step — GPU 3DGUT Training -> `.usdz`",
        f"- **Remote Training Script:** `{os.path.basename(train_sh)}`",
        f"- **CARLA NuRec Launcher:** `{os.path.basename(carla_sh)}`",
        "",
        "## 5. Calibration Reprojection Check (Must Align Before GPU Training)",
        "![3DGUT COLMAP Pose Reprojection Check](qa_reprojection_check.png)",
    ]
    with open(qa_p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return qa_p


def main():
    ap = argparse.ArgumentParser(description="Automated Photorealistic KAU -> CARLA NuRec (3DGUT) Pipeline")
    ap.add_argument("--config", default="config/kau_nurec_3dgut.yaml")
    ap.add_argument("--session", default="", help="Capture session directory (auto-discovers bag/ and calib/)")
    ap.add_argument("--bag", default="", help="Optional ROS 2 bag dir/.db3/.mcap (auto-extracts frames, mat_pre, pcd via Docker/WSL)")
    ap.add_argument("--cloud", default="", help="Prebuilt point cloud (.pcd / .ply / .las)")
    ap.add_argument("--mat-pre", default="", help="FAST-LIO2 6-DoF trajectory file (mat_pre.txt)")
    ap.add_argument("--images-dir", default="", help="Decoded camera directory containing images_index.csv")
    ap.add_argument("--masks-zip", default="", help="Optional Mask2Former semantic masks ZIP for dynamic filtering")
    ap.add_argument("--run-name", required=True, help="Target map / experiment name (e.g. KAU_MainGate)")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--dry-run-slam", action="store_true")
    ap.add_argument("--no-auto-mask", action="store_true", help="Disable automatic GPU YOLO dynamic masking in Runpod script")
    ap.add_argument("--ssh-host", default="", help="Optional Runpod SSH host to auto-upload, train 3DGUT, and download .usdz")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--ssh-key", default=os.path.expandvars(r"%USERPROFILE%\.ssh\id_ed25519"))
    ap.add_argument("--auto-runpod", action="store_true", help="Auto-create RunPod GPU Pod, train 3DGUT, download .usdz, and auto-terminate")
    ap.add_argument("--runpod-api-key", default="", help="RunPod API key (defaults to RUNPOD_API_KEY env var)")
    ap.add_argument("--gpu-types", default="", help="Comma-separated preferred RunPod GPU IDs")
    ap.add_argument("--pod-image", default="", help="RunPod Docker image for 3DGUT training")
    ap.add_argument("--disk-gb", type=int, default=0, help="RunPod Pod disk size in GB")
    args = ap.parse_args()

    repo_dir = os.path.dirname(os.path.abspath(__file__))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(repo_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_dir = os.path.join(os.path.abspath(args.out_root), args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    load_manifest(run_dir)

    src_in = args.bag or args.cloud
    mat_pre_in = args.mat_pre
    images_dir_in = args.images_dir

    if args.session:
        sinfo = discover_session_dir(args.session)
        print(f"[Session] Discovered '{sinfo['session_dir']}': bag={sinfo['has_bag']}, calib_json={sinfo['has_calib_json']}, intrinsics={sinfo['has_intrinsics_yaml']}, osm={sinfo['has_osm']} (ignored - local SLAM frame)")
        if sinfo["calib_json"]:
            cfg.setdefault("calib", {})["calib_json"] = sinfo["calib_json"]
        if sinfo["intrinsics_yaml"]:
            cfg.setdefault("calib", {})["intrinsics_yaml"] = sinfo["intrinsics_yaml"]
        if not src_in:
            if sinfo["has_pre_decoded"]:
                src_in = sinfo["cloud"]
                mat_pre_in = mat_pre_in or sinfo["mat_pre"]
                images_dir_in = images_dir_in or sinfo["images_dir"]
            elif sinfo["has_bag"]:
                src_in = sinfo["bag_dir"]

    cloud_p, mat_p, idx_csv, frames_root = resolve_session_inputs(
        src_in, mat_pre_in, images_dir_in, run_dir, cfg, repo_dir, dry_run_slam=args.dry_run_slam
    )

    # 1. Level point cloud & record origin_offset.json
    leveled_ply, _, xform_meta = run_stage_1(cloud_p, "", run_dir, cfg)
    mark_stage_done(run_dir, "nurec_s1", xform_meta)

    # 2. Denoise metric LiDAR cloud
    clean_ply, clean_pts = run_stage_2(leveled_ply, run_dir, cfg)
    mark_stage_done(run_dir, "nurec_s2", {"clean_points": clean_pts})

    # 3. Export leveled 6-DoF Fisheye COLMAP dataset + dynamic masks + QA reprojection check
    origin_json = os.path.join(run_dir, "origin_offset.json")
    colmap_info = run_stage_colmap_3dgut(
        clean_ply, origin_json, mat_p, idx_csv, frames_root, args.masks_zip, run_dir, cfg, repo_dir
    )
    mark_stage_done(run_dir, "nurec_s3_colmap", colmap_info)

    # 4. Build ground DTM & sloped OpenDRIVE 1.4 (.xodr) matching 3dgut_dataset frame
    import numpy as np
    from pipeline.io_utils import load_ply
    c_xyz, _, _ = load_ply(clean_ply)
    scfg = cfg.get("outdoor_segment", {})
    dtm, xmin, ymin, cell = build_ground_dtm(
        c_xyz,
        cell=float(scfg.get("ground_cell_size", 1.0)),
        percentile=float(scfg.get("ground_percentile", 5.0)),
        smooth_sigma=float(scfg.get("ground_smooth_sigma", 1.4)),
    )
    dtm_path = os.path.join(run_dir, "ground_dtm.npz")
    np.savez(dtm_path, dtm=dtm, xmin=xmin, ymin=ymin, cell=cell)

    xodr_path, xodr_stats = run_stage_5(
        colmap_info["trajectory_leveled"], {"ground_dtm": dtm_path, "ground_road": clean_ply}, run_dir, args.run_name, cfg
    )
    mark_stage_done(run_dir, "nurec_s4_opendrive", xodr_stats)

    # 5. Generate Runpod 3DGUT trainer script & CARLA NuRec launcher
    tcfg = cfg.get("train_3dgut", {})
    auto_mask = bool(tcfg.get("auto_dynamic_mask", True)) and not args.no_auto_mask
    train_sh = generate_remote_train_script(
        os.path.join(run_dir, "train_3dgut_remote.sh"),
        args.run_name,
        n_iters=int(tcfg.get("n_iterations", 30000)),
        downsample=int(tcfg.get("downsample_factor", 1)),
        auto_mask=auto_mask,
    )
    carla_sh = generate_carla_nurec_runner(os.path.join(run_dir, "run_carla_nurec.sh"), args.run_name)

    qa_p = write_nurec_qa(run_dir, args.run_name, xform_meta, clean_pts, colmap_info, xodr_stats, train_sh, carla_sh)

    if args.auto_runpod or args.ssh_host:
        mode_desc = "Auto-RunPod (REST v2)" if args.auto_runpod else f"SSH ({args.ssh_host})"
        print(f"\n[Stage 5] Packaging and launching 3DGUT training via {mode_desc}...")
        cmd = [
            sys.executable, os.path.join(repo_dir, "scripts", "train_3dgut_runpod.py"),
            "--dataset-dir", colmap_info["dataset_dir"],
            "--xodr", xodr_path,
            "--run-name", args.run_name,
            "--out-dir", run_dir,
            "--ssh-key", args.ssh_key,
            "--n-iters", str(int(tcfg.get("n_iterations", 30000))),
            "--downsample", str(int(tcfg.get("downsample_factor", 1))),
        ]
        if args.auto_runpod:
            gpu_list = args.gpu_types or ",".join(tcfg.get("runpod_gpu_types", []))
            pod_image = args.pod_image or tcfg.get("runpod_image", "")
            disk_gb = args.disk_gb or int(tcfg.get("runpod_disk_gb", 60))
            cmd.append("--auto-runpod")
            if gpu_list:
                cmd.extend(["--gpu-types", gpu_list])
            if pod_image:
                cmd.extend(["--pod-image", pod_image])
            if disk_gb:
                cmd.extend(["--disk-gb", str(disk_gb)])
        else:
            cmd.extend(["--ssh-host", args.ssh_host, "--ssh-port", str(args.ssh_port)])

        if not auto_mask:
            cmd.append("--no-auto-mask")

        child_env = os.environ.copy()
        if args.runpod_api_key:
            child_env["RUNPOD_API_KEY"] = args.runpod_api_key
        subprocess.run(cmd, env=child_env, check=True)

    print(f"\n=== NUREC DATASET READY! Outputs in: {run_dir} ===")
    print(f"  1. Reprojection QA : {colmap_info['qa_reprojection']}")
    print(f"  2. 3DGUT Dataset   : {colmap_info['dataset_dir']}")
    print(f"  3. OpenDRIVE 1.4   : {xodr_path}")
    print(f"  4. Cloud Trainer   : {train_sh}")
    print(f"  5. QA Report       : {qa_p}")


if __name__ == "__main__":
    main()
