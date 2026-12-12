#!/usr/bin/env python3
"""Automated 3DGUT (nv-tlabs/3dgrut) Cloud Trainer & CARLA NuRec Packager (.usdz + .xodr)."""

import argparse
import os
import subprocess
import sys
import tarfile

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from pipeline.runpod_v2 import (  # noqa: E402
    DEFAULT_GPU_PREFERENCES,
    DEFAULT_POD_IMAGE,
    RunPodV2Client,
    managed_training_pod,
)


def generate_remote_train_script(out_sh, run_name, n_iters=30000, downsample=1, auto_mask=True):
    mask_block = ""
    if auto_mask:
        mask_block = """
# 2. Automatic GPU Dynamic Masking (removes moving vehicles/pedestrians if masks/ is missing)
if [ ! -d "$WORKDIR/3dgut_dataset/masks" ] || [ -z "$(ls -A "$WORKDIR/3dgut_dataset/masks" 2>/dev/null)" ]; then
  echo "[Auto-Mask] Generating dynamic vehicle/pedestrian exclusion masks on GPU..."
  pip install -q ultralytics opencv-python-headless
  python3 - "$WORKDIR/3dgut_dataset/images" "$WORKDIR/3dgut_dataset/masks" <<'PYEOF'
import os, sys, glob
import cv2, numpy as np
from ultralytics import YOLO

img_dir, mask_dir = sys.argv[1], sys.argv[2]
os.makedirs(mask_dir, exist_ok=True)
model = YOLO("yolo11n-seg.pt")
# COCO dynamic classes: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
dyn_classes = {0, 1, 2, 3, 5, 7}
img_paths = sorted(glob.glob(os.path.join(img_dir, "*.*")))
for p in img_paths:
    im = cv2.imread(p)
    if im is None:
        continue
    H, W = im.shape[:2]
    static_mask = np.full((H, W), 255, dtype=np.uint8)
    res = model.predict(im, verbose=False, imgsz=1024, conf=0.35)[0]
    if res.masks is not None and res.boxes is not None:
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        for m_tensor, cid in zip(res.masks.data, cls_ids):
            if cid in dyn_classes:
                m = cv2.resize(m_tensor.cpu().numpy(), (W, H), interpolation=cv2.INTER_NEAREST)
                static_mask[m > 0.5] = 0
    stem = os.path.splitext(os.path.basename(p))[0]
    cv2.imwrite(os.path.join(mask_dir, f"{stem}.png"), static_mask)
print(f"[Auto-Mask] Generated {len(img_paths)} masks in {mask_dir}")
PYEOF
fi
"""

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
{mask_block}
# 3. Setup nv-tlabs/3dgrut (v2.0.0 uses uv + install_env_uv.sh)
if [ ! -d "/workspace/3dgrut/.venv" ]; then
  apt-get update -qq && apt-get install -y -qq --no-install-recommends \\
    build-essential wget git curl libgl1-mesa-dev libglib2.0-0 ninja-build ffmpeg >/dev/null
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
  if [ ! -d "/workspace/3dgrut" ]; then
    git clone --recursive https://github.com/nv-tlabs/3dgrut.git /workspace/3dgrut
  fi
  cd /workspace/3dgrut
  unset CONDA_PREFIX CONDA_DEFAULT_ENV
  export FORCE_CUDA=1
  bash ./install_env_uv.sh
fi

cd /workspace/3dgrut
source /workspace/3dgrut/.venv/bin/activate
export PATH="/workspace/3dgrut/.venv/bin:$HOME/.local/bin:/usr/local/bin:$PATH"
if ! python -c "import ncore.sensors; assert hasattr(ncore.sensors.CameraModel, 'from_parameters')" 2>/dev/null; then
  echo "[Fix] Pinning nvidia-ncore==19.6.0 for 3dgrut CameraModel.from_parameters compatibility..."
  uv pip install --python /workspace/3dgrut/.venv/bin/python -q "nvidia-ncore==19.6.0"
fi
python train.py \\
  --config-name apps/colmap_3dgut.yaml \\
  path="$WORKDIR/3dgut_dataset" \\
  out_dir="$WORKDIR/outputs" \\
  experiment_name="{run_name}" \\
  n_iterations={int(n_iters)} \\
  dataset.downsample_factor={int(downsample)} \\
  export_usd.enabled=true \\
  export_usd.format=nurec \\
  export_usd.path="$WORKDIR/{run_name}.usdz"

# Collect USDZ artifact (or export from ckpt_last.pt if needed)
USDZ_FOUND=$(find "$WORKDIR" -maxdepth 1 -name "{run_name}.usdz" | head -n 1 || true)
if [ -z "$USDZ_FOUND" ]; then
  USDZ_FOUND=$(find "$WORKDIR/outputs/{run_name}" -name "*.usdz" -o -name "*.usd" | head -n 1 || true)
fi
if [ -z "$USDZ_FOUND" ]; then
  CKPT_FOUND=$(find "$WORKDIR/outputs/{run_name}" -name "ckpt_last.pt" | head -n 1 || true)
  if [ -n "$CKPT_FOUND" ]; then
    python -m threedgrut.export.scripts.export_usd --checkpoint "$CKPT_FOUND" --output "$WORKDIR/{run_name}.usdz" --format nurec || true
    USDZ_FOUND=$(find "$WORKDIR" -maxdepth 1 -name "{run_name}.usdz" | head -n 1 || true)
  fi
fi
if [ -n "$USDZ_FOUND" ]; then
  if [ "$USDZ_FOUND" != "$WORKDIR/{run_name}.usdz" ]; then
    cp "$USDZ_FOUND" "$WORKDIR/{run_name}.usdz"
  fi
  echo "NUREC_USDZ_READY: $WORKDIR/{run_name}.usdz"
else
  echo "WARNING: Check $WORKDIR/outputs/{run_name} for exported USD assets."
fi

# 4. Render photorealistic 3DGUT validation/trajectory frames on GPU & stitch preview MP4
CKPT_FOR_PREVIEW=$(find "$WORKDIR/outputs/{run_name}" -name "ckpt_last.pt" | head -n 1 || true)
if [ -n "$CKPT_FOR_PREVIEW" ]; then
  python render.py --checkpoint "$CKPT_FOR_PREVIEW" --out-dir "$WORKDIR/render_preview" || true
fi
python - "$WORKDIR/render_preview" "$WORKDIR/outputs/{run_name}" "$WORKDIR/{run_name}_preview.mp4" "$WORKDIR/{run_name}_native_snapshot.png" <<'PYEOF'
import glob, os, shutil, subprocess, sys
import cv2, numpy as np

prev_root, out_root, out_mp4, out_snap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
render_dirs = sorted(glob.glob(os.path.join(prev_root, "**", "renders"), recursive=True))
if not render_dirs:
    render_dirs = sorted(glob.glob(os.path.join(out_root, "**", "renders"), recursive=True))
if not render_dirs:
    print("No renders/ folder found; skipping preview video.")
    sys.exit(0)
rdir = render_dirs[-1]
gdir = os.path.join(os.path.dirname(rdir), "gt")
has_gt = os.path.isdir(gdir)
frames = sorted(glob.glob(os.path.join(rdir, "*.png")) + glob.glob(os.path.join(rdir, "*.jpg")))
if not frames:
    sys.exit(0)

def _banner(im, txt, col):
    ov = im.copy()
    cv2.rectangle(ov, (0, 0), (im.shape[1], 32), (10, 14, 22), -1)
    cv2.addWeighted(ov, 0.72, im, 0.28, 0, im)
    cv2.putText(im, txt, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 1, cv2.LINE_AA)

tmp_mp4 = out_mp4 + ".raw.mp4"
W, H = (1280, 480) if has_gt else (820, 616)
vw = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (W, H))
snap_idx = {{len(frames) // 4, min(len(frames) - 1, (3 * len(frames)) // 4)}}
snaps = []
for i, fp in enumerate(frames):
    ren = cv2.imread(fp)
    if ren is None:
        continue
    if has_gt:
        gt_p = os.path.join(gdir, os.path.basename(fp))
        gt = cv2.imread(gt_p) if os.path.exists(gt_p) else None
        if gt is not None:
            left = cv2.resize(gt, (640, 480))
            right = cv2.resize(ren, (640, 480))
            _banner(left, "Real QCar2 Camera", (245, 245, 245))
            _banner(right, "3DGUT Native Render", (120, 240, 255))
            canvas = np.hstack([left, right])
        else:
            canvas = cv2.resize(ren, (W, H))
    else:
        canvas = cv2.resize(ren, (W, H))
    vw.write(canvas)
    if i in snap_idx:
        snaps.append(canvas)
vw.release()

if snaps:
    cv2.imwrite(out_snap, np.vstack(snaps))

if shutil.which("ffmpeg"):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_mp4, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out_mp4], check=True)
    os.remove(tmp_mp4)
else:
    os.replace(tmp_mp4, out_mp4)
print("NUREC_PREVIEW_READY:", out_mp4, len(frames), "frames")
PYEOF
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


def _run_ssh_training_flow(ssh_host, ssh_port, ssh_key, tar_path, train_sh, xodr_path, run_name, out_dir):
    """Upload dataset & scripts via SCP, train 3DGUT remotely via SSH, and download .usdz."""
    expanded_key = os.path.expandvars(os.path.expanduser(ssh_key))
    ssh_base = [
        "ssh", "-i", expanded_key,
        "-o", "StrictHostKeyChecking=no",
        "-p", str(ssh_port),
        f"root@{ssh_host}",
    ]
    scp_base = [
        "scp", "-i", expanded_key,
        "-o", "StrictHostKeyChecking=no",
        "-P", str(ssh_port),
    ]

    subprocess.run(scp_base + [tar_path, train_sh, xodr_path, f"root@{ssh_host}:/workspace/"], check=True)
    subprocess.run(
        ssh_base + ["chmod +x /workspace/train_3dgut_remote.sh && /workspace/train_3dgut_remote.sh"],
        check=True,
    )
    subprocess.run(
        scp_base + [f"root@{ssh_host}:/workspace/nurec_{run_name}/{run_name}.usdz", out_dir],
        check=True,
    )
    usdz_local = os.path.join(out_dir, f"{run_name}.usdz")
    print(f"Downloaded final CARLA NuRec asset -> {usdz_local}")
    prev_local = os.path.join(out_dir, f"{run_name}_preview.mp4")
    prev_tmp = prev_local + ".dl.tmp"
    dl_prev = subprocess.run(
        scp_base + [f"root@{ssh_host}:/workspace/nurec_{run_name}/{run_name}_preview.mp4", prev_tmp],
        check=False,
    )
    if dl_prev.returncode == 0 and os.path.exists(prev_tmp):
        try:
            os.replace(prev_tmp, prev_local)
            print(f"Downloaded preview video -> {prev_local}")
        except OSError as exc:
            print(f"WARNING: Preview downloaded to {prev_tmp} (close open media player locking {prev_local}): {exc}")

    snap_local = os.path.join(out_dir, f"{run_name}_native_snapshot.png")
    subprocess.run(
        scp_base + [f"root@{ssh_host}:/workspace/nurec_{run_name}/{run_name}_native_snapshot.png", snap_local],
        check=False,
    )
    return usdz_local


def main():
    ap = argparse.ArgumentParser(description="Package 3dgut_dataset and run 3DGUT training on RunPod GPU")
    ap.add_argument("--dataset-dir", default="")
    ap.add_argument("--xodr", default="")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--ssh-host", default="")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--ssh-key", default=os.path.expandvars(r"%USERPROFILE%\.ssh\id_ed25519"))
    ap.add_argument("--n-iters", type=int, default=30000)
    ap.add_argument("--downsample", type=int, default=1)
    ap.add_argument("--no-auto-mask", action="store_true")
    ap.add_argument("--generate-script-only", action="store_true")
    ap.add_argument("--auto-runpod", action="store_true", help="Provision RunPod Pod via REST v2, train, download .usdz, and auto-terminate")
    ap.add_argument("--runpod-api-key", default=os.environ.get("RUNPOD_API_KEY", ""))
    ap.add_argument("--gpu-types", default=",".join(DEFAULT_GPU_PREFERENCES))
    ap.add_argument("--pod-image", default=DEFAULT_POD_IMAGE)
    ap.add_argument("--disk-gb", type=int, default=60)
    ap.add_argument("--terminate-pod", default="", help="Emergency cleanup: terminate a specific RunPod Pod ID and exit")
    args = ap.parse_args()

    if args.terminate_pod:
        client = RunPodV2Client(args.runpod_api_key)
        client.terminate_pod(args.terminate_pod)
        print(f"Terminated RunPod Pod: {args.terminate_pod}")
        return

    if not args.dataset_dir or not args.xodr or not args.run_name or not args.out_dir:
        ap.error("--dataset-dir, --xodr, --run-name, and --out-dir are required unless --terminate-pod is set.")

    os.makedirs(args.out_dir, exist_ok=True)
    train_sh = generate_remote_train_script(
        os.path.join(args.out_dir, "train_3dgut_remote.sh"),
        args.run_name,
        n_iters=args.n_iters,
        downsample=args.downsample,
        auto_mask=not args.no_auto_mask,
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

    if args.generate_script_only:
        return

    if args.auto_runpod:
        expanded_key = os.path.expandvars(os.path.expanduser(args.ssh_key))
        if not os.path.isfile(expanded_key):
            raise FileNotFoundError(f"SSH private key not found: {expanded_key}")
        client = RunPodV2Client(args.runpod_api_key)
        gpu_prefs = [g.strip() for g in args.gpu_types.split(",") if g.strip()]
        with managed_training_pod(
            client=client,
            run_dir=args.out_dir,
            run_name=args.run_name,
            ssh_key_path=expanded_key,
            preferred_gpus=gpu_prefs,
            image=args.pod_image,
            disk_gb=args.disk_gb,
        ) as (_pod_id, ip, port):
            _run_ssh_training_flow(ip, port, expanded_key, tar_path, train_sh, args.xodr, args.run_name, args.out_dir)
        return

    if args.ssh_host:
        _run_ssh_training_flow(args.ssh_host, args.ssh_port, args.ssh_key, tar_path, train_sh, args.xodr, args.run_name, args.out_dir)


if __name__ == "__main__":
    main()
