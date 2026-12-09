"""Stage 6: Textures, Headless Blender FBX Export, QA Renders & CARLA Package Bundle."""

import json
import os
import shutil
import subprocess
import zipfile
from pipeline.textures_outdoor import generate_outdoor_textures


def run_stage_6(obj_path, xodr_path, trajectory_leveled_csv, run_dir, run_name, repo_dir, cfg, skip_blender=False):
    tex_dir = os.path.join(run_dir, "textures")
    generate_outdoor_textures(tex_dir)

    bcfg = cfg.get("blender", {})
    blender_exe = cfg.get("paths", {}).get("blender_exe", "")
    blend_out = os.path.join(run_dir, f"{run_name}_carla.blend")
    fbx_out = os.path.join(run_dir, f"{run_name}_carla.fbx")
    qa_road = os.path.join(run_dir, "qa_road_view.png")
    qa_overview = os.path.join(run_dir, "qa_overview.png")
    pkg_json = os.path.join(run_dir, f"{run_name}_package.json")
    zip_out = os.path.join(run_dir, f"{run_name}_CARLA_Package.zip")

    builder_script = os.path.join(repo_dir, "pipeline", "blender_outdoor_builder.py")

    if not skip_blender and blender_exe and os.path.exists(blender_exe):
        cmd = [
            blender_exe, "--background", "--python", builder_script, "--",
            "--obj", obj_path,
            "--tex-dir", tex_dir,
            "--blend-out", blend_out,
            "--fbx-out", fbx_out,
            "--qa-road", qa_road,
            "--qa-overview", qa_overview,
            "--samples", str(int(bcfg.get("cycles_samples", 24))),
            "--sun-elev", str(float(bcfg.get("sun_elevation_deg", 58.0))),
            "--sun-azim", str(float(bcfg.get("sun_azimuth_deg", 145.0))),
        ]
        if trajectory_leveled_csv and os.path.exists(trajectory_leveled_csv):
            cmd.extend(["--traj", trajectory_leveled_csv])
        if bcfg.get("render_qa", True):
            cmd.append("--render-qa")
        print(f"[Stage 6] Running Blender headless -> {os.path.basename(fbx_out)}...")
        subprocess.run(cmd, check=True)
    else:
        print("[Stage 6] Skipping Blender execution (either --skip-blender or blender_exe missing).")

    # Write CARLA make import manifest
    manifest = {
        "maps": [
            {
                "name": run_name,
                "source": f"./{os.path.basename(fbx_out)}",
                "use_carla_materials": False,
                "xodr": f"./{os.path.basename(xodr_path)}",
            }
        ],
        "props": [],
    }
    with open(pkg_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Bundle ready-to-import CARLA package .zip
    drive_test_src = os.path.join(repo_dir, "scripts", "carla_drive_test.py")
    server_setup_src = os.path.join(repo_dir, "carla", "SERVER_SETUP.md")

    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in (fbx_out, xodr_path, pkg_json, trajectory_leveled_csv, drive_test_src, server_setup_src):
            if fp and os.path.exists(fp):
                zf.write(fp, arcname=os.path.basename(fp))

    print(f"[Stage 6] Packaged CARLA bundle -> {zip_out} ({os.path.getsize(zip_out)/(1024*1024):.2f} MB)")
    return {
        "fbx": fbx_out if os.path.exists(fbx_out) else None,
        "blend": blend_out if os.path.exists(blend_out) else None,
        "package_json": pkg_json,
        "carla_zip": zip_out,
        "qa_road": qa_road if os.path.exists(qa_road) else None,
        "qa_overview": qa_overview if os.path.exists(qa_overview) else None,
    }
