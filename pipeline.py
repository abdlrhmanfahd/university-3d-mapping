#!/usr/bin/env python3
"""Automated End-to-End 3D Mapping -> CARLA 0.9.15 Pipeline CLI."""

import argparse
import os
import subprocess
import sys
import yaml

from pipeline.io_utils import load_manifest, mark_stage_done
from pipeline.stages.s0_slam import run_stage_0
from pipeline.stages.s1_ingest_level import run_stage_1
from pipeline.stages.s2_denoise import run_stage_2
from pipeline.stages.s3_outdoor_segment import run_stage_3
from pipeline.stages.s4_outdoor_mesh import run_stage_4
from pipeline.stages.s5_opendrive import run_stage_5
from pipeline.stages.s6_blender_fbx import run_stage_6
from pipeline.stages.s7_qa_report import run_stage_7


def main():
    ap = argparse.ArgumentParser(description="Automated Outdoor (KAU) & Indoor LiDAR -> CARLA 0.9.15 Pipeline")
    ap.add_argument("--config", default="config/kau_outdoor.yaml", help="YAML config path")
    ap.add_argument("--input", required=True, help="ROS 2 bag dir/.db3/.mcap or point cloud (.pcd/.ply/.las)")
    ap.add_argument("--trajectory", default="", help="Optional trajectory CSV (t,x,y,z,heading_deg)")
    ap.add_argument("--run-name", required=True, help="Output map / run identifier (e.g. KAU_MainGate)")
    ap.add_argument("--out-root", default="runs", help="Root folder where runs/<run-name>/ will be created")
    ap.add_argument("--mode", choices=["outdoor", "indoor"], default="", help="Override mode from config")
    ap.add_argument("--from-stage", type=int, default=0, help="Start stage index (0..7)")
    ap.add_argument("--to-stage", type=int, default=7, help="End stage index (0..7)")
    ap.add_argument("--force", action="store_true", help="Re-run completed stages even if manifest exists")
    ap.add_argument("--skip-blender", action="store_true", help="Skip headless Blender FBX/QA rendering")
    ap.add_argument("--dry-run-slam", action="store_true", help="Generate Docker FAST-LIO2 command without executing")
    ap.add_argument("--builder", choices=["game", "blocks"], default="", help="Outdoor builder (default: config outdoor_builder)")
    ap.add_argument("--chase", action="store_true", help="Game builder: also render the QCar2 chase-cam MP4")
    args = ap.parse_args()

    repo_dir = os.path.dirname(os.path.abspath(__file__))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(repo_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mode = args.mode or cfg.get("mode", "outdoor")
    run_dir = os.path.join(os.path.abspath(args.out_root), args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    manifest = load_manifest(run_dir)

    print(f"=== Pipeline Run '{args.run_name}' | mode={mode} | stages={args.from_stage}..{args.to_stage} ===")

    if mode == "indoor":
        # Indoor pipeline delegates to existing calibrated indoor scripts cleanly
        print("[Indoor Mode] Using calibrated indoor workflow (level -> CloudCompare -> prepare_carla_layers -> generate_textures -> build_carla_scene -> export_opendrive)")
        for script_name in ("scripts/prepare_carla_layers.py", "scripts/generate_textures.py", "scripts/export_opendrive.py"):
            sp = os.path.join(repo_dir, script_name)
            print(f"  Available indoor stage script: {sp}")
        if not os.path.exists(args.input):
            raise FileNotFoundError(args.input)
        return

    # Outdoor Pipeline (Stages 0..7)
    cloud_path = os.path.abspath(args.input)
    traj_path = os.path.abspath(args.trajectory) if args.trajectory else ""

    builder = args.builder or cfg.get("outdoor_builder", "game")
    if builder == "game":
        # Game-ready map: trajectory-anchored leveling + semantic layout + real 3D assets (pipeline/game_map.py)
        if args.from_stage <= 0 and not (cloud_path.lower().endswith((".pcd", ".ply", ".las")) and traj_path):
            cloud_path, traj_path = run_stage_0(cloud_path, traj_path, run_dir, cfg, repo_dir, dry_run=args.dry_run_slam)
        from pipeline.game_map import run_game_pipeline

        run_game_pipeline(cloud_path, traj_path, run_dir, args.run_name, cfg, repo_dir,
                          from_stage=max(1, args.from_stage), to_stage=args.to_stage, force=args.force,
                          render_qa=not args.skip_blender, chase=args.chase)
        return

    def should_run(snum, skey):
        if not (args.from_stage <= snum <= args.to_stage):
            return False
        if not args.force and manifest["stages"].get(skey, {}).get("done"):
            print(f"[Stage {snum}] Checkpoint exists -> skipping (pass --force to re-run).")
            return False
        return True

    if should_run(0, "s0"):
        cloud_path, traj_path = run_stage_0(cloud_path, traj_path, run_dir, cfg, repo_dir, dry_run=args.dry_run_slam)
        mark_stage_done(run_dir, "s0", {"cloud": cloud_path, "traj": traj_path})

    if should_run(1, "s1"):
        leveled_ply, traj_lvl, xform_meta = run_stage_1(cloud_path, traj_path, run_dir, cfg)
        mark_stage_done(run_dir, "s1", xform_meta)
    else:
        leveled_ply = os.path.join(run_dir, "leveled_cloud.ply")
        traj_lvl = os.path.join(run_dir, "trajectory_leveled.csv") if os.path.exists(os.path.join(run_dir, "trajectory_leveled.csv")) else ""
        xform_meta = manifest["stages"]["s1"]["meta"]

    if should_run(2, "s2"):
        clean_ply, clean_pts = run_stage_2(leveled_ply, run_dir, cfg)
        mark_stage_done(run_dir, "s2", {"clean_points": clean_pts})
    else:
        clean_ply = os.path.join(run_dir, "clean_cloud.ply")
        clean_pts = manifest["stages"]["s2"]["meta"]["clean_points"]

    if should_run(3, "s3"):
        seg_outputs, seg_stats = run_stage_3(clean_ply, traj_lvl, run_dir, cfg)
        mark_stage_done(run_dir, "s3", {"outputs": seg_outputs, "stats": seg_stats})
    else:
        seg_outputs = manifest["stages"]["s3"]["meta"]["outputs"]
        seg_stats = manifest["stages"]["s3"]["meta"]["stats"]

    if should_run(4, "s4"):
        obj_path, mtl_path, mesh_prev, mesh_stats = run_stage_4(seg_outputs, run_dir, cfg)
        mark_stage_done(run_dir, "s4", {"obj": obj_path, "stats": mesh_stats})
    else:
        obj_path = manifest["stages"]["s4"]["meta"]["obj"]
        mesh_stats = manifest["stages"]["s4"]["meta"]["stats"]

    if should_run(5, "s5"):
        xodr_path, xodr_stats = run_stage_5(traj_lvl, seg_outputs, run_dir, args.run_name, cfg)
        mark_stage_done(run_dir, "s5", {"xodr": xodr_path, "stats": xodr_stats})
    else:
        xodr_path = manifest["stages"]["s5"]["meta"]["xodr"]
        xodr_stats = manifest["stages"]["s5"]["meta"]["stats"]

    if should_run(6, "s6"):
        s6_outputs = run_stage_6(
            obj_path, xodr_path, traj_lvl, run_dir, args.run_name, repo_dir, cfg, skip_blender=args.skip_blender
        )
        mark_stage_done(run_dir, "s6", s6_outputs)
    else:
        s6_outputs = manifest["stages"]["s6"]["meta"]

    if should_run(7, "s7"):
        qa_path = run_stage_7(run_dir, args.run_name, mode, xform_meta, clean_pts, seg_stats, mesh_stats, xodr_stats, s6_outputs)
        mark_stage_done(run_dir, "s7", {"qa_report": qa_path})

    print(f"\n=== DONE! Run artifacts ready in: {run_dir} ===")


if __name__ == "__main__":
    main()
