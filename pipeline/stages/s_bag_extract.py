"""ROS 2 Bag / Session Auto-Discovery & WSL/Docker FAST-LIO2 Asset Resolver."""

import os
import re
import shutil
import subprocess
from pipeline.io_utils import detect_input_kind


def win_to_wsl_path(win_path):
    """Convert a Windows path like C:\\foo\\bar to /mnt/c/foo/bar."""
    abs_p = os.path.abspath(win_path)
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", abs_p)
    if not m:
        return abs_p.replace("\\", "/")
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def check_wsl_container(wsl_distro="Ubuntu", container_name="fastlio_humble"):
    """Return True if the named Docker container exists inside WSL."""
    if shutil.which("wsl") is None:
        return False
    try:
        res = subprocess.run(
            [
                "wsl", "-d", wsl_distro, "-u", "root", "--",
                "bash", "-lc", f"docker ps -a --filter 'name=^/{container_name}$' --format '{{{{.Names}}}}'",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return res.returncode == 0 and container_name in res.stdout.strip().splitlines()
    except Exception:
        return False


def discover_session_dir(session_dir, max_depth=4):
    """Inspect a capture session folder (recursively up to max_depth) and detect bag, calibration, pre-decoded assets, and map.osm."""
    sdir = os.path.abspath(session_dir)
    if not os.path.isdir(sdir):
        raise NotADirectoryError(f"Session directory not found: {session_dir}")

    bag_dir = None
    calib_json = None
    intrinsics_yaml = None
    cloud = None
    mat_pre = None
    images_dir = None
    has_osm = False
    has_logs = False
    has_notes = False

    # Breadth-first walk up to max_depth skipping hidden directories
    for root, dirs, files in os.walk(sdir):
        rel = os.path.relpath(root, sdir)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        if depth >= max_depth:
            dirs[:] = []

        if os.path.basename(root) == "logs":
            has_logs = True
        if "notes.txt" in files:
            has_notes = True
        if any(fn.lower().endswith(".osm") for fn in files):
            has_osm = True

        if bag_dir is None:
            if "metadata.yaml" in files or any(fn.endswith((".db3", ".mcap")) for fn in files):
                bag_dir = root

        if calib_json is None and "calib_final.json" in files:
            calib_json = os.path.join(root, "calib_final.json")

        if intrinsics_yaml is None and "intrinsics.yaml" in files:
            intrinsics_yaml = os.path.join(root, "intrinsics.yaml")

        if cloud is None:
            for fn in sorted(files):
                if fn.lower().endswith((".pcd", ".ply", ".las")):
                    cloud = os.path.join(root, fn)
                    break

        if mat_pre is None and "mat_pre.txt" in files:
            mat_pre = os.path.join(root, "mat_pre.txt")

        if images_dir is None and "images_index.csv" in files:
            images_dir = root

    return {
        "session_dir": sdir,
        "bag_dir": bag_dir,
        "has_bag": bag_dir is not None,
        "calib_json": calib_json,
        "has_calib_json": calib_json is not None,
        "intrinsics_yaml": intrinsics_yaml,
        "has_intrinsics_yaml": intrinsics_yaml is not None,
        "cloud": cloud,
        "mat_pre": mat_pre,
        "images_dir": images_dir,
        "has_pre_decoded": bool(cloud and mat_pre and images_dir),
        "has_osm": has_osm,
        "has_logs": has_logs,
        "has_notes": has_notes,
    }


def _write_image_dumper_script(out_py, image_topic, bag_uri="/tmp/nurec_job/bag", out_dir="/tmp/nurec_job/out"):
    """Write a standalone ROS 2 Humble Python script to extract compressed camera frames and timestamps."""
    with open(out_py, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "import csv, os\n"
            "from rosidl_runtime_py.utilities import get_message\n"
            "from rclpy.serialization import deserialize_message\n"
            "import rosbag2_py\n"
            f"topic_target = {image_topic!r}\n"
            f"bag_uri = {bag_uri!r}\n"
            f"out_dir = {out_dir!r}\n"
            "os.makedirs(os.path.join(out_dir, 'frames'), exist_ok=True)\n"
            "reader = rosbag2_py.SequentialReader()\n"
            "storage_id = 'mcap' if any(fn.endswith('.mcap') for fn in os.listdir(bag_uri)) else 'sqlite3'\n"
            "reader.open(rosbag2_py.StorageOptions(uri=bag_uri, storage_id=storage_id), rosbag2_py.ConverterOptions('', ''))\n"
            "tmap = {t.name: t.type for t in reader.get_all_topics_and_types()}\n"
            "if topic_target not in tmap:\n"
            "    raise KeyError(f'Topic {topic_target} not found in bag. Available: {list(tmap.keys())}')\n"
            "msg_cls = get_message(tmap[topic_target])\n"
            "rows = []; idx = 0\n"
            "while reader.has_next():\n"
            "    topic, data, t_ns = reader.read_next()\n"
            "    if topic == topic_target:\n"
            "        msg = deserialize_message(data, msg_cls)\n"
            "        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9\n"
            "        rel = f'frames/frame_{idx:05d}.jpg'\n"
            "        with open(os.path.join(out_dir, rel), 'wb') as img_f:\n"
            "            img_f.write(bytes(msg.data))\n"
            "        rows.append([f'{stamp:.6f}', rel])\n"
            "        idx += 1\n"
            "with open(os.path.join(out_dir, 'images_index.csv'), 'w', newline='') as f:\n"
            "    w = csv.writer(f); w.writerow(['stamp', 'saved_as']); w.writerows(rows)\n"
            "print(f'Extracted {idx} frames from {topic_target}')\n"
        )


def resolve_session_inputs(bag_or_cloud_path, mat_pre_path, images_dir, run_dir, cfg, repo_dir, dry_run_slam=False):
    """
    Ensure (cloud_path, mat_pre_path, images_index_csv, frames_root) are ready.
    Supports:
      A) Pre-extracted files (--cloud + --mat-pre + --images-dir containing images_index.csv)
      B) ROS 2 Bag directory/file (--bag or --session) -> native Docker OR WSL Docker container (fastlio_humble)
    """
    if bag_or_cloud_path and detect_input_kind(bag_or_cloud_path) == "ros2_bag":
        bag_dir = bag_or_cloud_path if os.path.isdir(bag_or_cloud_path) else os.path.dirname(os.path.abspath(bag_or_cloud_path))
        slam_cfg = cfg.get("slam", {})
        docker_img = slam_cfg.get("docker_image", "ros:humble")
        wsl_distro = slam_cfg.get("wsl_distro", "Ubuntu")
        wsl_container = slam_cfg.get("wsl_container", "fastlio_humble")
        fastlio_ws = slam_cfg.get("fastlio_ws", "/root/ws_fastlio")
        livox_ws = slam_cfg.get("livox_ws", "/root/ws_livox")
        fastlio_abs = os.path.join(repo_dir, slam_cfg.get("fastlio_config", "config/mid360_outdoor.yaml"))
        lid_topic = slam_cfg.get("lid_topic", "/livox/lidar")
        imu_topic = slam_cfg.get("imu_topic", "/livox/imu")
        image_topic = slam_cfg.get("image_topic", "/csi_front/image_raw/compressed")

        ext_dir = os.path.join(run_dir, "extracted_bag")
        os.makedirs(ext_dir, exist_ok=True)
        out_cloud = os.path.join(ext_dir, "raw_map.pcd")
        out_mat = os.path.join(ext_dir, "mat_pre.txt")
        out_idx = os.path.join(ext_dir, "images_index.csv")

        if all(os.path.exists(p) and os.path.getsize(p) > 0 for p in (out_cloud, out_mat, out_idx)):
            print(f"[Stage 0] Reusing cached extracted bag in {ext_dir}")
            return out_cloud, out_mat, out_idx, ext_dir

        extract_py = os.path.join(ext_dir, "_ros2_dump_images.py")
        cmd_file = os.path.join(run_dir, "stage0_nurec_bag_cmd.txt")

        has_native_docker = shutil.which("docker") is not None
        has_wsl_container = False if has_native_docker else check_wsl_container(wsl_distro, wsl_container)

        if has_native_docker:
            _write_image_dumper_script(extract_py, image_topic, bag_uri="/data/bag", out_dir="/data/out")
            docker_cmd = [
                "docker", "run", "--rm",
                "-v", f"{bag_dir}:/data/bag:ro",
                "-v", f"{ext_dir}:/data/out",
                "-v", f"{fastlio_abs}:/opt/fastlio_cfg.yaml:ro",
                docker_img,
                "bash", "-lc",
                "source /opt/ros/humble/setup.bash && "
                "python3 /data/out/_ros2_dump_images.py && "
                "ros2 launch fast_lio mapping.launch.py config_path:=/opt config_file:=fastlio_cfg.yaml rviz:=false & "
                f"SPID=$!; sleep 3; ros2 bag play /data/bag --topics {lid_topic} {imu_topic} --rate 1.0 && sleep 3; "
                "ros2 service call /map_save std_srvs/srv/Trigger '{}' || true; "
                "pkill -TERM -P $SPID 2>/dev/null || true; kill -TERM $SPID 2>/dev/null || true; "
                "sleep 3; pkill -KILL -P $SPID 2>/dev/null || true; kill -KILL $SPID 2>/dev/null || true; "
                "wait $SPID || true; "
                "cp /tmp/*_map*.pcd /data/out/raw_map.pcd 2>/dev/null || true; "
                "cp /tmp/mat_pre.txt /data/out/mat_pre.txt 2>/dev/null || true",
            ]
            with open(cmd_file, "w", encoding="utf-8") as f:
                f.write(" ".join(docker_cmd) + "\n")
            if dry_run_slam:
                raise RuntimeError(f"--dry-run-slam set. Exact Docker extraction command saved to {cmd_file}")
            subprocess.run(docker_cmd, check=True)
            return out_cloud, out_mat, out_idx, ext_dir

        # WSL fastlio_humble path (Windows default)
        _write_image_dumper_script(extract_py, image_topic, bag_uri="/tmp/nurec_job/bag", out_dir="/tmp/nurec_job/out")
        runner_sh = os.path.join(ext_dir, "_run_fastlio_and_dump.sh")
        bash_script = f"""#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
[ -f "{livox_ws}/install/setup.bash" ] && source "{livox_ws}/install/setup.bash"
[ -f "{fastlio_ws}/install/setup.bash" ] && source "{fastlio_ws}/install/setup.bash"

mkdir -p /tmp/nurec_job/out
python3 /tmp/nurec_job/_ros2_dump_images.py

rm -rf "{fastlio_ws}/src/FAST_LIO/PCD/"*.pcd /tmp/outdoor_map_raw.pcd "{fastlio_ws}/src/FAST_LIO/Log/mat_pre.txt" 2>/dev/null || true
ros2 launch fast_lio mapping.launch.py config_path:=/tmp/nurec_job config_file:=fastlio_cfg.yaml rviz:=false &
SPID=$!
sleep 3
ros2 bag play /tmp/nurec_job/bag --topics {lid_topic} {imu_topic} --rate 1.0
sleep 2
ros2 service call /map_save std_srvs/srv/Trigger "{{}}" || true
pkill -TERM -P "$SPID" 2>/dev/null || true
kill -TERM "$SPID" 2>/dev/null || true
for _ in 1 2 3 4 5; do
  kill -0 "$SPID" 2>/dev/null || break
  sleep 1
done
pkill -KILL -P "$SPID" 2>/dev/null || true
kill -KILL "$SPID" 2>/dev/null || true
wait "$SPID" 2>/dev/null || true

PCD_SRC=""
if [ -f "/tmp/outdoor_map_raw.pcd" ]; then
  PCD_SRC="/tmp/outdoor_map_raw.pcd"
else
  PCD_SRC=$(ls -t "{fastlio_ws}/src/FAST_LIO/PCD/"*.pcd 2>/dev/null | head -n 1 || true)
fi
if [ -z "$PCD_SRC" ]; then
  echo "ERROR: FAST-LIO2 did not produce a .pcd map." >&2
  exit 1
fi
cp "$PCD_SRC" /tmp/nurec_job/out/raw_map.pcd

MAT_SRC=""
for cand in "{fastlio_ws}/src/FAST_LIO/Log/mat_pre.txt" "/tmp/mat_pre.txt"; do
  if [ -f "$cand" ]; then
    MAT_SRC="$cand"
    break
  fi
done
if [ -z "$MAT_SRC" ]; then
  echo "ERROR: FAST-LIO2 did not produce mat_pre.txt." >&2
  exit 1
fi
cp "$MAT_SRC" /tmp/nurec_job/out/mat_pre.txt
echo "WSL_FASTLIO_EXTRACTION_OK"
"""
        with open(runner_sh, "w", encoding="utf-8", newline="\n") as f:
            f.write(bash_script)

        bag_wsl = win_to_wsl_path(bag_dir)
        ext_wsl = win_to_wsl_path(ext_dir)
        cfg_wsl = win_to_wsl_path(fastlio_abs)
        wsl_pipeline = (
            f"docker start {wsl_container} >/dev/null && "
            f"docker exec {wsl_container} rm -rf /tmp/nurec_job && "
            f"docker exec {wsl_container} mkdir -p /tmp/nurec_job/out && "
            f"docker cp '{bag_wsl}' {wsl_container}:/tmp/nurec_job/bag && "
            f"docker cp '{cfg_wsl}' {wsl_container}:/tmp/nurec_job/fastlio_cfg.yaml && "
            f"docker cp '{ext_wsl}/_ros2_dump_images.py' {wsl_container}:/tmp/nurec_job/_ros2_dump_images.py && "
            f"docker cp '{ext_wsl}/_run_fastlio_and_dump.sh' {wsl_container}:/tmp/nurec_job/_run_fastlio_and_dump.sh && "
            f"docker exec {wsl_container} bash /tmp/nurec_job/_run_fastlio_and_dump.sh && "
            f"docker cp {wsl_container}:/tmp/nurec_job/out/. '{ext_wsl}/'"
        )
        with open(cmd_file, "w", encoding="utf-8") as f:
            f.write(f"wsl -d {wsl_distro} -u root -- bash -lc \"{wsl_pipeline}\"\n")

        if dry_run_slam or not has_wsl_container:
            raise RuntimeError(
                f"WSL container '{wsl_container}' unavailable or --dry-run-slam set. "
                f"Exact ROS 2 extraction command saved to {cmd_file}"
            )

        print(f"[Stage 0] Running WSL Docker '{wsl_container}' FAST-LIO2 + frame extraction...")
        subprocess.run(["wsl", "-d", wsl_distro, "-u", "root", "--", "bash", "-lc", wsl_pipeline], check=True)
        return out_cloud, out_mat, out_idx, ext_dir

    # Pre-decoded inputs
    if not bag_or_cloud_path or not os.path.exists(bag_or_cloud_path):
        raise FileNotFoundError(f"Point cloud not found: {bag_or_cloud_path}")
    if not mat_pre_path or not os.path.exists(mat_pre_path):
        raise FileNotFoundError(f"FAST-LIO2 mat_pre.txt not found: {mat_pre_path}")
    if not images_dir or not os.path.isdir(images_dir):
        raise NotADirectoryError(f"Decoded images directory not found: {images_dir}")

    idx_csv = os.path.join(images_dir, "images_index.csv")
    if not os.path.exists(idx_csv):
        raise FileNotFoundError(f"Missing images_index.csv inside {images_dir}")

    return bag_or_cloud_path, mat_pre_path, idx_csv, images_dir
