"""ROS 2 Bag / Pre-Decoded Session Asset Resolver for KAU Outdoor NuRec Pipeline."""

import os
import shutil
import subprocess
from pipeline.io_utils import detect_input_kind


def resolve_session_inputs(bag_or_cloud_path, mat_pre_path, images_dir, run_dir, cfg, repo_dir, dry_run_slam=False):
    """
    Ensure (cloud_path, mat_pre_path, images_index_csv, frames_root) are ready.
    Supports either:
      A) Pre-extracted files (--cloud + --mat-pre + --images-dir containing images_index.csv)
      B) ROS 2 Bag directory/file (--bag) -> runs Docker ROS 2 Humble extractor + FAST-LIO2
    """
    if bag_or_cloud_path and detect_input_kind(bag_or_cloud_path) == "ros2_bag":
        bag_dir = bag_or_cloud_path if os.path.isdir(bag_or_cloud_path) else os.path.dirname(os.path.abspath(bag_or_cloud_path))
        slam_cfg = cfg.get("slam", {})
        docker_img = slam_cfg.get("docker_image", "ros:humble")
        fastlio_abs = os.path.join(repo_dir, slam_cfg.get("fastlio_config", "config/mid360_outdoor.yaml"))
        image_topic = slam_cfg.get("image_topic", "/csi_front/image_raw/compressed")

        ext_dir = os.path.join(run_dir, "extracted_bag")
        os.makedirs(ext_dir, exist_ok=True)
        out_cloud = os.path.join(ext_dir, "raw_map.pcd")
        out_mat = os.path.join(ext_dir, "mat_pre.txt")
        out_idx = os.path.join(ext_dir, "images_index.csv")

        extract_py = os.path.join(ext_dir, "_ros2_dump_images.py")
        with open(extract_py, "w", encoding="utf-8") as f:
            f.write(
                "import csv, os, sqlite3\n"
                "from rosidl_runtime_py.utilities import get_message\n"
                "from rclpy.serialization import deserialize_message\n"
                "import rosbag2_py\n"
                f"topic_target = {image_topic!r}\n"
                "out_dir = '/data/out'\n"
                "os.makedirs(os.path.join(out_dir, 'frames'), exist_ok=True)\n"
                "reader = rosbag2_py.SequentialReader()\n"
                "reader.open(rosbag2_py.StorageOptions(uri='/data/bag', storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))\n"
                "tmap = {t.name: t.type for t in reader.get_all_topics_and_types()}\n"
                "msg_cls = get_message(tmap[topic_target])\n"
                "rows = []; idx = 0\n"
                "while reader.has_next():\n"
                "    topic, data, t_ns = reader.read_next()\n"
                "    if topic == topic_target:\n"
                "        msg = deserialize_message(data, msg_cls)\n"
                "        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9\n"
                "        rel = f'frames/frame_{idx:05d}.jpg'\n"
                "        open(os.path.join(out_dir, rel), 'wb').write(bytes(msg.data))\n"
                "        rows.append([f'{stamp:.6f}', rel])\n"
                "        idx += 1\n"
                "with open(os.path.join(out_dir, 'images_index.csv'), 'w', newline='') as f:\n"
                "    w = csv.writer(f); w.writerow(['stamp', 'saved_as']); w.writerows(rows)\n"
                "print(f'Extracted {idx} frames from {topic_target}')\n"
            )

        docker_cmd = [
            "docker", "run", "--rm",
            "-v", f"{bag_dir}:/data/bag:ro",
            "-v", f"{ext_dir}:/data/out",
            "-v", f"{fastlio_abs}:/opt/fastlio_cfg.yaml:ro",
            docker_img,
            "bash", "-lc",
            "source /opt/ros/humble/setup.bash && "
            "python3 /data/out/_ros2_dump_images.py && "
            "ros2 launch fast_lio mapping.launch.py config_file:=/opt/fastlio_cfg.yaml & "
            "SPID=$!; sleep 3; ros2 bag play /data/bag --rate 1.0 && sleep 3; "
            "kill -INT $SPID || true; wait $SPID || true; "
            "cp /tmp/*_map*.pcd /data/out/raw_map.pcd 2>/dev/null || true; "
            "cp /tmp/mat_pre.txt /data/out/mat_pre.txt 2>/dev/null || true",
        ]
        cmd_file = os.path.join(run_dir, "stage0_nurec_bag_cmd.txt")
        with open(cmd_file, "w", encoding="utf-8") as f:
            f.write(" ".join(docker_cmd) + "\n")

        if dry_run_slam or shutil.which("docker") is None:
            raise RuntimeError(
                f"Docker not available or --dry-run-slam set. Exact ROS 2 extraction command saved to {cmd_file}"
            )
        subprocess.run(docker_cmd, check=True)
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
