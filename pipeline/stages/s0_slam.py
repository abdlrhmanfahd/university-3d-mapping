"""Stage 0: ROS 2 Bag -> FAST-LIO2 SLAM Point Cloud & Trajectory (or passthrough for prebuilt clouds)."""

import os
import shutil
import subprocess
from pipeline.io_utils import detect_input_kind


def run_stage_0(input_path, trajectory_path, run_dir, cfg, repo_dir, dry_run=False):
    """If input is a ROS 2 bag, run Docker ROS 2 Humble + FAST-LIO2; otherwise pass prebuilt cloud forward."""
    kind = detect_input_kind(input_path)
    if kind != "ros2_bag":
        print(f"[Stage 0] Input is prebuilt point cloud ({kind}) -> skipping FAST-LIO2 SLAM.")
        return input_path, trajectory_path

    raw_pcd = os.path.join(run_dir, "raw_map.pcd")
    raw_traj = os.path.join(run_dir, "trajectory_raw.csv")
    slam_cfg = cfg.get("slam", {})
    docker_img = slam_cfg.get("docker_image", "ros:humble")
    fastlio_rel = slam_cfg.get("fastlio_config", "config/mid360_outdoor.yaml")
    fastlio_abs = os.path.join(repo_dir, fastlio_rel)

    bag_dir = input_path if os.path.isdir(input_path) else os.path.dirname(os.path.abspath(input_path))
    bag_name = os.path.basename(bag_dir)

    docker_cmd = [
        "docker", "run", "--rm",
        "-v", f"{bag_dir}:/data/bag:ro",
        "-v", f"{run_dir}:/data/out",
        "-v", f"{fastlio_abs}:/opt/fastlio_cfg.yaml:ro",
        docker_img,
        "bash", "-lc",
        "source /opt/ros/humble/setup.bash && "
        "ros2 launch fast_lio mapping.launch.py config_file:=/opt/fastlio_cfg.yaml & "
        "SLAM_PID=$!; sleep 3; "
        f"ros2 bag play /data/bag --rate 1.0 && sleep 3; "
        "kill -INT $SLAM_PID || true; wait $SLAM_PID || true; "
        "cp /tmp/*_map*.pcd /data/out/raw_map.pcd 2>/dev/null || true",
    ]

    cmd_txt = " ".join(docker_cmd)
    with open(os.path.join(run_dir, "stage0_docker_cmd.txt"), "w", encoding="utf-8") as f:
        f.write(cmd_txt + "\n")

    if dry_run or shutil.which("docker") is None:
        raise RuntimeError(
            "ROS 2 bag input requires Docker with a FAST-LIO2 image. "
            f"Generated exact command at {os.path.join(run_dir, 'stage0_docker_cmd.txt')}: {cmd_txt}"
        )

    print(f"[Stage 0] Running Docker FAST-LIO2 on ROS 2 bag '{bag_name}'...")
    subprocess.run(docker_cmd, check=True)
    if not os.path.exists(raw_pcd):
        raise RuntimeError(f"FAST-LIO2 completed but {raw_pcd} was not produced.")
    return raw_pcd, (raw_traj if os.path.exists(raw_traj) else trajectory_path)
