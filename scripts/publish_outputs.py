"""Copy a game-map run's deliverables into outputs/<run>/ so they can be committed and pushed.

    python scripts/publish_outputs.py --run-name KAU_Campus_Street_Game

Copies the CARLA package (FBX + OpenDRIVE + docs inside), GLB, editable .blend, OpenDRIVE, QA report/gates,
layout + geo-reference JSON, QA images and the drive video. Point clouds and Blender backups stay local
(too large / not deliverables). Every file must stay < 100 MB (GitHub hard limit).
"""
import argparse
import datetime
import json
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["{run}_CARLA_Package.zip", "{run}_map.glb", "{run}_carla.blend", "{run}.xodr", "QA_REPORT.md", "qa_gates.json",
         "scene_layout.json", "geo_reference.json", "appearance.json", "origin_offset.json", "trajectory_leveled.csv",
         "qa_road_view.png", "qa_bridge_view.png", "qa_overview.png", "qa_topdown.png", "qa_osm_overlay.png",
         "qa_reference_compare.png", "layout_preview.png", "qa_drive_speedup.mp4"]
LIMIT = 95 * 1024 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-root", default=os.path.join(REPO, "runs"))
    a = ap.parse_args()
    src = os.path.join(a.runs_root, a.run_name)
    dst = os.path.join(REPO, "outputs", a.run_name)
    os.makedirs(dst, exist_ok=True)
    copied, skipped = [], []
    for f in FILES:
        name = f.format(run=a.run_name)
        p = os.path.join(src, name)
        if not os.path.exists(p):
            skipped.append((name, "missing"))
            continue
        if os.path.getsize(p) > LIMIT:
            skipped.append((name, f"{os.path.getsize(p) / 1e6:.0f} MB > GitHub limit"))
            continue
        shutil.copy2(p, os.path.join(dst, name))
        copied.append((name, os.path.getsize(p), datetime.datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="minutes")))
    with open(os.path.join(dst, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump({"run": a.run_name, "copied": copied, "skipped": skipped}, f, indent=1)
    for n, s, m in copied:
        print(f"  {s / 1e6:7.2f} MB  {m}  {n}")
    for n, why in skipped:
        print(f"  skipped {n}: {why}")


if __name__ == "__main__":
    main()
