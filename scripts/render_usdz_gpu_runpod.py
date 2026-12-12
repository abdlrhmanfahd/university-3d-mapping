#!/usr/bin/env python3
"""Render a true HD photorealistic game-view MP4 from a trained NuRec .usdz on RunPod GPU via gsplat."""

import argparse
import os
import subprocess
import sys
import tempfile

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from pipeline.runpod_v2 import (  # noqa: E402
    DEFAULT_GPU_PREFERENCES,
    DEFAULT_POD_IMAGE,
    RunPodV2Client,
    managed_training_pod,
)

REMOTE_RENDER_PY = r"""#!/usr/bin/env python3
import argparse
import gzip
import math
import os
import shutil
import subprocess
import zipfile
import cv2
import msgpack
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from gsplat import rasterization


def load_nurec_tensors(usdz_path, device):
    with zipfile.ZipFile(usdz_path, "r") as zf:
        nurec_names = [n for n in zf.namelist() if n.lower().endswith(".nurec")]
        if not nurec_names:
            raise FileNotFoundError(f"No .nurec found inside {usdz_path}")
        raw = gzip.decompress(zf.read(nurec_names[0]))

    sd = msgpack.unpackb(raw, raw=False)["nre_data"]["state_dict"]

    def _t(key):
        shp = tuple(sd[f".gaussians_nodes.gaussians.{key}.shape"])
        arr = np.frombuffer(sd[f".gaussians_nodes.gaussians.{key}"], dtype=np.float16).reshape(shp).astype(np.float32)
        return torch.from_numpy(arr.copy()).to(device=device, dtype=torch.float32)

    means = _t("positions")
    quats = torch.nn.functional.normalize(_t("rotations"), dim=-1)
    scales = torch.exp(_t("scales"))
    opacities = torch.sigmoid(_t("densities")[:, 0])
    albedo = _t("features_albedo").view(-1, 1, 3)
    spec = _t("features_specular").view(-1, 15, 3)
    colors = torch.cat([albedo, spec], dim=1)
    return means, quats, scales, opacities, colors


def load_colmap_viewmats(images_txt):
    poses = []
    with open(images_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) == 10 and p[9].lower().endswith((".jpg", ".jpeg", ".png")):
                qw, qx, qy, qz = [float(x) for x in p[1:5]]
                tx, ty, tz = [float(x) for x in p[5:8]]
                R_cw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                mat = np.eye(4, dtype=np.float32)
                mat[:3, :3] = R_cw
                mat[:3, 3] = [tx, ty, tz]
                poses.append((p[9], mat))
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usdz", required=True)
    ap.add_argument("--images-txt", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--snapshot-png", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--fov-deg", type=float, default=90.0)
    args = ap.parse_args()

    device = torch.device("cuda")
    means, quats, scales, opacities, colors = load_nurec_tensors(args.usdz, device)
    poses = load_colmap_viewmats(args.images_txt)
    print(f"[GPU-Render] Loaded {means.shape[0]:,} Gaussians and {len(poses)} camera poses.")

    W, H = args.width, args.height
    fx = fy = 0.5 * W / math.tan(math.radians(args.fov_deg) * 0.5)
    K = torch.tensor(
        [[fx, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    tmp_mp4 = args.out_mp4 + ".raw.mp4"
    vw = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (W, H))

    snap_indices = {len(poses) // 4, min(len(poses) - 1, (3 * len(poses)) // 4)}
    snaps = []

    with torch.no_grad():
        for i, (_name, vm_np) in enumerate(poses):
            viewmat = torch.from_numpy(vm_np).to(device=device).unsqueeze(0)
            rgb, _, _ = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmat,
                Ks=K,
                width=W,
                height=H,
                sh_degree=3,
                render_mode="RGB",
            )
            img_rgb = (rgb[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            vw.write(img_bgr)
            if i in snap_indices:
                snaps.append(img_bgr)

    vw.release()
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_mp4, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", args.out_mp4],
            check=True,
        )
        os.remove(tmp_mp4)
    else:
        os.replace(tmp_mp4, args.out_mp4)

    if snaps:
        cv2.imwrite(args.snapshot_png, np.vstack(snaps))
    print(f"[GPU-Render] Saved {len(poses)} frames -> {args.out_mp4} ({os.path.getsize(args.out_mp4)/(1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
"""


def main():
    ap = argparse.ArgumentParser(description="Render HD photorealistic game-view MP4 from NuRec .usdz on RunPod GPU")
    ap.add_argument("--usdz", required=True)
    ap.add_argument("--images-txt", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--snapshot-png", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--fov-deg", type=float, default=90.0)
    ap.add_argument("--gpu-types", default=",".join(DEFAULT_GPU_PREFERENCES))
    ap.add_argument("--pod-image", default=DEFAULT_POD_IMAGE)
    ap.add_argument("--ssh-key", default=os.path.expandvars(r"%USERPROFILE%\.ssh\id_ed25519"))
    ap.add_argument("--runpod-api-key", default=os.environ.get("RUNPOD_API_KEY", ""))
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out_mp4))
    os.makedirs(out_dir, exist_ok=True)
    expanded_key = os.path.expandvars(os.path.expanduser(args.ssh_key))
    gpu_prefs = [g.strip() for g in args.gpu_types.split(",") if g.strip()]
    client = RunPodV2Client(args.runpod_api_key)

    with tempfile.TemporaryDirectory() as td:
        remote_py = os.path.join(td, "render_gsplat_remote.py")
        remote_sh = os.path.join(td, "run_render.sh")
        with open(remote_py, "w", encoding="utf-8", newline="\n") as f:
            f.write(REMOTE_RENDER_PY)
        with open(remote_sh, "w", encoding="utf-8", newline="\n") as f:
            f.write(
                "#!/usr/bin/env bash\n"
                "set -eo pipefail\n"
                "apt-get update -qq && apt-get install -y -qq ffmpeg ninja-build >/dev/null || true\n"
                "pip install -q msgpack opencv-python-headless scipy gsplat\n"
                "python3 /workspace/render_gsplat_remote.py "
                "--usdz /workspace/scene.usdz "
                "--images-txt /workspace/images.txt "
                "--out-mp4 /workspace/preview_gpu.mp4 "
                "--snapshot-png /workspace/gpu_snapshot.png "
                f"--width {int(args.width)} --height {int(args.height)} "
                f"--fps {float(args.fps)} --fov-deg {float(args.fov_deg)}\n"
            )

        with managed_training_pod(
            client=client,
            run_dir=out_dir,
            run_name="usdz_gpu_render",
            ssh_key_path=expanded_key,
            preferred_gpus=gpu_prefs,
            image=args.pod_image,
            disk_gb=30,
        ) as (_pod_id, ip, port):
            ssh_base = ["ssh", "-i", expanded_key, "-o", "StrictHostKeyChecking=no", "-p", str(port), f"root@{ip}"]
            scp_base = ["scp", "-i", expanded_key, "-o", "StrictHostKeyChecking=no", "-P", str(port)]
            subprocess.run(
                scp_base + [args.usdz, f"root@{ip}:/workspace/scene.usdz"], check=True
            )
            subprocess.run(
                scp_base + [args.images_txt, remote_py, remote_sh, f"root@{ip}:/workspace/"], check=True
            )
            subprocess.run(ssh_base + ["chmod +x /workspace/run_render.sh && /workspace/run_render.sh"], check=True)
            subprocess.run(scp_base + [f"root@{ip}:/workspace/preview_gpu.mp4", args.out_mp4], check=True)
            subprocess.run(scp_base + [f"root@{ip}:/workspace/gpu_snapshot.png", args.snapshot_png], check=True)

    print(f"HD GPU Preview Video Ready -> {args.out_mp4}")


if __name__ == "__main__":
    main()
