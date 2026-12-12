#!/usr/bin/env python3
"""Local Flask Web UI for the Standalone KAU 3D Mapping -> CARLA NuRec Pipeline."""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import uuid
import webbrowser
from flask import Flask, jsonify, render_template, request, send_from_directory

from pipeline.runpod_v2 import DEFAULT_GPU_PREFERENCES, RunPodV2Client
from pipeline.stages.s_bag_extract import check_wsl_container, discover_session_dir
from scripts.usdz_to_3dgs_ply import convert_usdz_to_3dgs_ply, extract_camera_start

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNS_DIR = os.path.join(REPO_DIR, "runs")

app = Flask(__name__, template_folder=os.path.join(REPO_DIR, "templates"))

_JOBS_LOCK = threading.Lock()
_JOBS = {}


def _suggest_run_name(session_path):
    base = os.path.basename(os.path.normpath(session_path))
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", base).strip("_")
    return clean or "KAU_Street_01"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({
        "wsl_fastlio_ready": check_wsl_container("Ubuntu", "fastlio_humble"),
        "has_runpod_env_key": bool(os.environ.get("RUNPOD_API_KEY")),
        "default_out_root": DEFAULT_RUNS_DIR,
    })


@app.route("/api/runpod/check-stock", methods=["POST"])
def api_runpod_check_stock():
    data = request.get_json(silent=True) or {}
    api_key = (data.get("api_key") or os.environ.get("RUNPOD_API_KEY") or "").strip()
    if not api_key:
        return jsonify({"error": "Enter a RunPod API key or set RUNPOD_API_KEY env var."}), 400
    raw_gpus = (data.get("gpu_types") or "").strip()
    prefs = [g.strip() for g in raw_gpus.split(",") if g.strip()] if raw_gpus else DEFAULT_GPU_PREFERENCES
    try:
        client = RunPodV2Client(api_key)
        gpu = client.find_available_gpu(preferred_gpus=prefs)
        return jsonify(gpu)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/browse", methods=["POST"])
def api_browse():
    code = (
        "import tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.wm_attributes('-topmost', 1); "
        "p = filedialog.askdirectory(title='Select Capture Session Folder'); "
        "print(p or '')"
    )
    try:
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        path = res.stdout.strip()
        return jsonify({"path": path})
    except Exception as exc:
        return jsonify({"error": str(exc), "path": ""}), 500


@app.route("/api/inspect-session", methods=["POST"])
def api_inspect_session():
    data = request.get_json(silent=True) or {}
    session_path = (data.get("path") or "").strip()
    if not session_path:
        return jsonify({"error": "Session path is required."}), 400
    try:
        info = discover_session_dir(session_path)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    info["suggested_run_name"] = _suggest_run_name(session_path)
    info["wsl_fastlio_ready"] = check_wsl_container("Ubuntu", "fastlio_humble")
    return jsonify(info)


@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.get_json(silent=True) or {}
    session_path = (data.get("session_path") or "").strip()
    run_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", (data.get("run_name") or "").strip()).strip("_")
    out_root = (data.get("out_root") or DEFAULT_RUNS_DIR).strip()
    if not os.path.isabs(out_root):
        out_root = os.path.join(REPO_DIR, out_root)

    if not session_path or not os.path.isdir(session_path):
        return jsonify({"error": f"Invalid session folder: {session_path}"}), 400
    if not run_name:
        run_name = _suggest_run_name(session_path)

    if (data.get("output_mode") or "nurec") == "game":
        # Game-ready mesh map (pipeline_game.py): no GPU cloud needed, re-uses cached FAST-LIO2 output
        cmd = [
            sys.executable, "-u", os.path.join(REPO_DIR, "pipeline_game.py"),
            "--session", session_path,
            "--run-name", run_name,
            "--out-root", out_root,
        ]
        if data.get("game_chase"):
            cmd.append("--chase")
        if data.get("game_force"):
            cmd.append("--force")
        if data.get("allow_slam"):
            cmd.append("--allow-slam")
        return _launch_job(cmd, run_name, out_root, os.environ.copy())

    cmd = [
        sys.executable, "-u", os.path.join(REPO_DIR, "pipeline_nurec.py"),
        "--session", session_path,
        "--run-name", run_name,
        "--out-root", out_root,
    ]
    if data.get("dry_run_slam"):
        cmd.append("--dry-run-slam")
    if data.get("auto_mask") is False:
        cmd.append("--no-auto-mask")

    auto_runpod = bool(data.get("auto_runpod"))
    runpod_api_key = (data.get("runpod_api_key") or "").strip()
    gpu_types = (data.get("gpu_types") or "").strip()
    ssh_host = (data.get("ssh_host") or "").strip()
    ssh_key = (data.get("ssh_key") or "").strip()

    if auto_runpod:
        cmd.append("--auto-runpod")
        if gpu_types:
            cmd.extend(["--gpu-types", gpu_types])
        if ssh_key:
            cmd.extend(["--ssh-key", ssh_key])
    elif ssh_host:
        cmd.extend(["--ssh-host", ssh_host])
        if data.get("ssh_port"):
            cmd.extend(["--ssh-port", str(int(data["ssh_port"]))])
        if ssh_key:
            cmd.extend(["--ssh-key", ssh_key])

    child_env = os.environ.copy()
    if runpod_api_key:
        child_env["RUNPOD_API_KEY"] = runpod_api_key

    return _launch_job(cmd, run_name, out_root, child_env)


def _launch_job(cmd, run_name, out_root, child_env):
    job_id = uuid.uuid4().hex[:10]
    run_dir = os.path.join(out_root, run_name)
    job = {
        "id": job_id,
        "status": "running",
        "returncode": None,
        "run_name": run_name,
        "run_dir": run_dir,
        "cmd": " ".join(cmd),
        "logs": [f"$ {' '.join(cmd)}"],
        "proc": None,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    def _worker():
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=REPO_DIR,
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            with _JOBS_LOCK:
                job["proc"] = proc
            for line in proc.stdout:
                with _JOBS_LOCK:
                    job["logs"].append(line.rstrip("\r\n"))
            rc = proc.wait()
            with _JOBS_LOCK:
                job["returncode"] = rc
                job["status"] = "done" if rc == 0 else "error"
                job["proc"] = None
        except Exception as exc:
            with _JOBS_LOCK:
                job["logs"].append(f"[ERROR] {exc}")
                job["returncode"] = -1
                job["status"] = "error"
                job["proc"] = None

    threading.Thread(target=_worker, daemon=True).start()
    return jsonify({"job_id": job_id, "run_name": run_name, "run_dir": run_dir})


@app.route("/api/job/<job_id>", methods=["GET"])
def api_job(job_id):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        return jsonify({
            "id": job["id"],
            "status": job["status"],
            "returncode": job["returncode"],
            "run_name": job["run_name"],
            "run_dir": job["run_dir"],
            "logs": job["logs"][-400:],
        })


@app.route("/api/job/<job_id>/stop", methods=["POST"])
def api_job_stop(job_id):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        proc = job.get("proc")
        if proc and proc.poll() is None:
            proc.terminate()
            job["logs"].append("[STOPPED BY USER]")
            job["status"] = "error"
            return jsonify({"stopped": True})
        return jsonify({"stopped": False})


@app.route("/api/runs", methods=["GET"])
def api_runs():
    os.makedirs(DEFAULT_RUNS_DIR, exist_ok=True)
    runs = []
    for name in sorted(os.listdir(DEFAULT_RUNS_DIR), reverse=True):
        rdir = os.path.join(DEFAULT_RUNS_DIR, name)
        if not os.path.isdir(rdir):
            continue
        files = set(os.listdir(rdir))
        runs.append({
            "run_name": name,
            "run_dir": rdir,
            "mtime": os.path.getmtime(rdir),
            "has_qa_png": "qa_reprojection_check.png" in files,
            "has_qa_md": "NUREC_QA_REPORT.md" in files,
            "has_xodr": f"{name}.xodr" in files,
            "has_usdz": f"{name}.usdz" in files,
            "has_3dgs_ply": f"{name}_3dgs.ply" in files,
            "has_preview_mp4": f"{name}_preview.mp4" in files,
            "has_train_sh": "train_3dgut_remote.sh" in files,
            "has_carla_sh": "run_carla_nurec.sh" in files,
            "has_3dgut_dataset": os.path.isdir(os.path.join(rdir, "3dgut_dataset")),
            # game-ready mesh map outputs (pipeline_game.py)
            "has_game_fbx": f"{name}_carla.fbx" in files,
            "has_game_glb": f"{name}_map.glb" in files,
            "has_carla_zip": f"{name}_CARLA_Package.zip" in files,
            "has_qa_road": "qa_road_view.png" in files,
            "has_qa_overview": "qa_overview.png" in files,
            "has_qa_bridge": "qa_bridge_view.png" in files,
            "has_qa_topdown": "qa_topdown.png" in files,
            "has_chase_mp4": "qa_drive_speedup.mp4" in files,
            "has_game_qa_md": "QA_REPORT.md" in files,
            "has_layout": "scene_layout.json" in files,
        })
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return jsonify(runs)


@app.route("/runs/<path:filepath>")
def serve_run_file(filepath):
    return send_from_directory(DEFAULT_RUNS_DIR, filepath)


@app.route("/viewer/<run_name>")
def viewer_page(run_name):
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name)
    rdir = os.path.join(DEFAULT_RUNS_DIR, safe_name)
    if not os.path.isdir(rdir):
        return f"Run '{safe_name}' not found.", 404

    ply_name = f"{safe_name}_3dgs.ply"
    ply_path = os.path.join(rdir, ply_name)
    usdz_path = os.path.join(rdir, f"{safe_name}.usdz")
    if not os.path.exists(ply_path):
        if not os.path.exists(usdz_path):
            return f"Neither {ply_name} nor {safe_name}.usdz found.", 404
        convert_usdz_to_3dgs_ply(usdz_path, ply_path)

    cam_json = os.path.join(rdir, f"{safe_name}_camera_start.json")
    images_txt = os.path.join(rdir, "3dgut_dataset", "sparse", "0", "images.txt")
    cam_meta = {
        "camera_up": [0, 0, 1],
        "initial_pos": [0, -10, 4],
        "initial_look_at": [0, 10, 1],
        "cruise_waypoints": [],
    }
    if os.path.exists(cam_json):
        with open(cam_json, "r", encoding="utf-8") as f:
            cam_meta = json.load(f)
    elif os.path.exists(images_txt):
        extracted = extract_camera_start(images_txt)
        if extracted:
            cam_meta = extracted
            with open(cam_json, "w", encoding="utf-8") as f:
                json.dump(cam_meta, f, indent=2)

    return render_template("viewer.html", run_name=safe_name, ply_name=ply_name, cam_meta=cam_meta)


@app.route("/api/open-folder", methods=["POST"])
def api_open_folder():
    data = request.get_json(silent=True) or {}
    target = os.path.abspath((data.get("path") or "").strip())
    allowed_roots = (os.path.abspath(REPO_DIR), os.path.abspath(DEFAULT_RUNS_DIR))
    if not target or not os.path.isdir(target):
        return jsonify({"error": "Directory not found"}), 404
    if not any(target == r or target.startswith(r + os.sep) for r in allowed_roots):
        return jsonify({"error": "Path outside workspace runs directory"}), 403
    if sys.platform.startswith("win"):
        os.startfile(target)
    return jsonify({"opened": target})


def main():
    ap = argparse.ArgumentParser(description="KAU 3D Mapping Studio Local Web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5055)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"KAU 3D Mapping Studio running at {url}")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
