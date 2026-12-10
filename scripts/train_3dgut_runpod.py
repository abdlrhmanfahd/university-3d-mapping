#!/usr/bin/env python3
"""Automated 3DGUT (nv-tlabs/3dgrut) Cloud Trainer & CARLA NuRec Packager (.usdz + .xodr)."""

import argparse
import os
import subprocess
import tarfile


def generate_remote_train_script(out_sh, run_name, n_iters=30000, downsample=1):
    script = f"""#!/usr/bin/env bash
set -euo pipefail

# Self-contained NVIDIA 3DGUT Training & CARLA NuRec USDZ Export Script
# Target Run: {run_name}
WORKDIR="${{WORKDIR:-/workspace/nurec_{run_name}}}"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

# 1. Extract uploaded dataset & OpenDRIVE map
if [ -f "/workspace/3dgut_dataset.tar.gz" ] && [ ! -d "$WORKDIR/3dgut_dataset" ]; then
  tar -xzf /workspace/3dgut_dataset.tar.gz -C "$WORKDIR"
fi

# 2. Setup nv-tlabs/3dgrut
if [ ! -d "/workspace/3dgrut" ]; then
  git clone --recursive https://github.com/nv-tlabs/3dgrut.git /workspace/3dgrut
  cd /workspace/3dgrut
  # Install dependencies into active CUDA PyTorch environment
  pip install -q -r requirements.txt
  pip install -q usd-core || true
fi

cd /workspace/3dgrut
python3 train.py \\
  --config-name apps/colmap_3dgut.yaml \\
  path="$WORKDIR/3dgut_dataset" \\
  out_dir="$WORKDIR/outputs" \\
  experiment_name="{run_name}" \\
  n_iterations={int(n_iters)} \\
  dataset.downsample_factor={int(downsample)} \\
  export_usd.enabled=true

# Collect USDZ artifact
USDZ_FOUND=$(find "$WORKDIR/outputs/{run_name}" -name "*.usdz" -o -name "*.usd" | head -n 1)
if [ -n "$USDZ_FOUND" ]; then
  cp "$USDZ_FOUND" "$WORKDIR/{run_name}.usdz"
  echo "NUREC_USDZ_READY: $WORKDIR/{run_name}.usdz"
else
  echo "WARNING: Check $WORKDIR/outputs/{run_name} for exported USD assets."
fi
"""
    with open(out_sh, "w", encoding="utf-8", newline="\n") as f:
        f.write(script)
    return out_sh


def generate_carla_nurec_runner(out_sh, run_name):
    script = f"""#!/usr/bin/env bash
set -euo pipefail
# Run inside CARLA 0.10+ / 0.9.16 with NVIDIA NuRec container active
CARLA_ROOT="${{CARLA_ROOT:-/opt/carla}}"
python3 "$CARLA_ROOT/PythonAPI/examples/nvidia/nurec/example_nurec_replay_save_images.py" \\
  --usdz "$(dirname "$0")/{run_name}.usdz" \\
  --xodr "$(dirname "$0")/{run_name}.xodr"
"""
    with open(out_sh, "w", encoding="utf-8", newline="\n") as f:
        f.write(script)
    return out_sh


def main():
    ap = argparse.ArgumentParser(description="Package 3dgut_dataset and run 3DGUT training on Runpod GPU")
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--xodr", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ssh-host", default="")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--ssh-key", default=os.path.expandvars(r"%USERPROFILE%\.ssh\id_ed25519"))
    ap.add_argument("--n-iters", type=int, default=30000)
    ap.add_argument("--downsample", type=int, default=1)
    ap.add_argument("--generate-script-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train_sh = generate_remote_train_script(
        os.path.join(args.out_dir, "train_3dgut_remote.sh"),
        args.run_name,
        n_iters=args.n_iters,
        downsample=args.downsample,
    )
    carla_sh = generate_carla_nurec_runner(
        os.path.join(args.out_dir, "run_carla_nurec.sh"),
        args.run_name,
    )

    tar_path = os.path.join(args.out_dir, "3dgut_dataset.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(args.dataset_dir, arcname="3dgut_dataset")

    print(f"Generated remote trainer: {train_sh}")
    print(f"Generated CARLA NuRec launcher: {carla_sh}")
    print(f"Packaged 3DGUT training archive: {tar_path} ({os.path.getsize(tar_path)/(1024*1024):.2f} MB)")

    if args.generate_script_only or not args.ssh_host:
        return

    ssh_base = ["ssh", "-i", args.ssh_key, "-o", "StrictHostKeyChecking=no", "-p", str(args.ssh_port), f"root@{args.ssh_host}"]
    scp_base = ["scp", "-i", args.ssh_key, "-o", "StrictHostKeyChecking=no", "-P", str(args.ssh_port)]

    subprocess.run(scp_base + [tar_path, train_sh, args.xodr, f"root@{args.ssh_host}:/workspace/"], check=True)
    subprocess.run(ssh_base + ["chmod +x /workspace/train_3dgut_remote.sh && /workspace/train_3dgut_remote.sh"], check=True)
    subprocess.run(scp_base + [f"root@{args.ssh_host}:/workspace/nurec_{args.run_name}/{args.run_name}.usdz", args.out_dir], check=True)
    print(f"Downloaded final CARLA NuRec asset -> {os.path.join(args.out_dir, args.run_name + '.usdz')}")


if __name__ == "__main__":
    main()
