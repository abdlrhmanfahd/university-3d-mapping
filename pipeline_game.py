#!/usr/bin/env python3
"""Capture session -> clean, game-ready, drivable CARLA outdoor map (mesh + assets + .xodr).

Usage (re-uses an existing FAST-LIO2 extraction automatically, never re-runs SLAM if one is cached):

    python pipeline_game.py --session "sessions\\Campus_Street" --run-name KAU_Campus_Street_Game
    python pipeline_game.py --cloud runs\\KAU_Campus_Street_01\\extracted_bag\\raw_map.pcd ^
                            --trajectory runs\\KAU_Campus_Street_01\\extracted_bag\\mat_pre.txt --run-name X
    python pipeline_game.py --session ... --run-name X --from-stage 4 --force --chase

See docs/OUTDOOR_GAME_MAP.md for the full stage description and CARLA import steps.
"""

import argparse
import glob
import os
import sys

import yaml

from pipeline.game_map import run_game_pipeline

REPO = os.path.dirname(os.path.abspath(__file__))


def find_cached_slam(session_dir, run_name, out_root):
    """Locate raw_map.pcd + mat_pre.txt for a session without running SLAM.

    Order: runs/<run_name>/extracted_bag -> any runs/*/extracted_bag whose stage-0 command references this
    session's bag -> pre-decoded files inside the session folder itself.
    """
    def pair(d):
        c, m = os.path.join(d, "raw_map.pcd"), os.path.join(d, "mat_pre.txt")
        return (c, m) if os.path.exists(c) and os.path.exists(m) else None

    p = pair(os.path.join(out_root, run_name, "extracted_bag"))
    if p:
        return p
    if session_dir:
        from pipeline.stages.s_bag_extract import discover_session_dir

        info = discover_session_dir(session_dir)
        keys = [os.path.basename(os.path.normpath(x)).lower() for x in (info.get("bag_dir"), session_dir) if x]
        for cmdf in glob.glob(os.path.join(out_root, "*", "stage0_nurec_bag_cmd.txt")):
            txt = open(cmdf, encoding="utf-8", errors="ignore").read().lower()
            if any(k and k in txt for k in keys):
                p = pair(os.path.join(os.path.dirname(cmdf), "extracted_bag"))
                if p:
                    return p
        if info.get("cloud") and info.get("mat_pre"):
            return info["cloud"], info["mat_pre"]
        return None, info
    return None


def main():
    ap = argparse.ArgumentParser(description="KAU capture -> game-ready CARLA outdoor map")
    ap.add_argument("--session", default="", help="Capture session folder (bag/, calib/, map.osm ...)")
    ap.add_argument("--cloud", default="", help="Explicit FAST-LIO2 map (.pcd/.ply)")
    ap.add_argument("--trajectory", default="", help="Explicit trajectory (mat_pre.txt or t,x,y,z CSV)")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--config", default="config/kau_outdoor.yaml")
    ap.add_argument("--from-stage", type=int, default=1)
    ap.add_argument("--to-stage", type=int, default=7)
    ap.add_argument("--force", action="store_true", help="Redo stages even if checkpointed")
    ap.add_argument("--no-render", action="store_true", help="Skip Cycles QA renders (export only)")
    ap.add_argument("--chase", action="store_true", help="Also render the sped-up QCar2 drive video qa_drive_speedup.mp4 (~30-45 min on CPU)")
    ap.add_argument("--samples", type=int, default=0, help="Cycles samples for QA renders")
    ap.add_argument("--allow-slam", action="store_true", help="Run FAST-LIO2 (WSL/Docker) if no cached extraction exists")
    a = ap.parse_args()

    cfg_path = a.config if os.path.isabs(a.config) else os.path.join(REPO, a.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = a.out_root if os.path.isabs(a.out_root) else os.path.join(REPO, a.out_root)
    run_dir = os.path.join(out_root, a.run_name)

    cloud, traj = a.cloud, a.trajectory
    if not (cloud and traj):
        found = find_cached_slam(a.session, a.run_name, out_root)
        if isinstance(found, tuple) and found and found[0]:
            cloud, traj = found
            print(f"[Stage 0] Re-using cached FAST-LIO2 output:\n  cloud: {cloud}\n  traj : {traj}")
        else:
            info = found[1] if isinstance(found, tuple) else {}
            if not a.allow_slam:
                sys.exit("[Stage 0] No cached FAST-LIO2 extraction found for this session. Re-run with --allow-slam "
                         "to run SLAM (~20 min in the WSL fastlio_humble container), or pass --cloud/--trajectory.")
            from pipeline.stages.s_bag_extract import resolve_session_inputs

            cloud, traj, _, _ = resolve_session_inputs(info["bag_dir"], None, None, run_dir, cfg, REPO)

    print(f"=== Game map '{a.run_name}' | stages {a.from_stage}..{a.to_stage} ===")
    out = run_game_pipeline(os.path.abspath(cloud), os.path.abspath(traj), run_dir, a.run_name, cfg, REPO,
                            from_stage=a.from_stage, to_stage=a.to_stage, force=a.force,
                            render_qa=not a.no_render, chase=a.chase, samples=a.samples or None,
                            session_dir=a.session or None)
    # exit 2 = built but an automatic QA gate failed -> only then does a human/agent need to look
    sys.exit(2 if out.get("qa_pass") is False else 0)


if __name__ == "__main__":
    main()
