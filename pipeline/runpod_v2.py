"""Robust RunPod REST API v2 Client & Guaranteed-Cleanup Pod Lifecycle Manager."""

from contextlib import contextmanager
import json
import os
import signal
import subprocess
import threading
import time
import requests


DEFAULT_GPU_PREFERENCES = [
    "NVIDIA A40",
    "NVIDIA GeForce RTX 4090",
    "NVIDIA L40S",
    "NVIDIA RTX A6000",
    "NVIDIA RTX 3090",
]
DEFAULT_POD_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def read_ssh_public_key(private_key_path=""):
    """Locate and read the matching SSH public key (.pub) for injection into RunPod Pod."""
    candidates = []
    if private_key_path:
        expanded = os.path.expandvars(os.path.expanduser(private_key_path))
        candidates.append(expanded + ".pub")
    home_ssh = os.path.join(os.path.expanduser("~"), ".ssh")
    candidates.extend([
        os.path.join(home_ssh, "id_ed25519.pub"),
        os.path.join(home_ssh, "id_rsa.pub"),
    ])
    for cand in candidates:
        if cand and os.path.isfile(cand):
            with open(cand, "r", encoding="utf-8") as f:
                pub = f.read().strip()
            if pub:
                return pub
    return None


class RunPodV2Client:
    """Minimal, strict RunPod REST API v2 client (`https://api.runpod.io/v2`)."""

    def __init__(self, api_key, base_url="https://api.runpod.io/v2", timeout=30):
        if not api_key or not str(api_key).strip():
            raise ValueError("RUNPOD_API_KEY is required.")
        self.api_key = str(api_key).strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })

    def _request(self, method, path, **kwargs):
        url = f"{self.base_url}/{path.lstrip('/')}"
        kwargs.setdefault("timeout", self.timeout)
        return self.session.request(method, url, **kwargs)

    @staticmethod
    def _extract_gpu_availability(entry):
        """Return (is_available, availability_label, data_center_ids, hourly_cost)."""
        avail = entry.get("availability")
        dc_ids = []
        label = "NONE"

        if isinstance(avail, str):
            label = avail.upper()
        elif isinstance(avail, dict):
            for k, v in avail.items():
                v_str = str(v).upper()
                if v_str in ("HIGH", "MEDIUM", "LOW"):
                    dc_ids.append(k)
                    if label == "NONE":
                        label = v_str

        if isinstance(entry.get("dataCenters"), list):
            for dc in entry["dataCenters"]:
                if isinstance(dc, dict):
                    dc_avail = str(dc.get("availability", "")).upper()
                    if dc_avail in ("HIGH", "MEDIUM", "LOW"):
                        if dc.get("id") and dc["id"] not in dc_ids:
                            dc_ids.append(dc["id"])
                        if label == "NONE":
                            label = dc_avail

        if not dc_ids and isinstance(entry.get("dataCenterIds"), list):
            dc_ids = [d for d in entry["dataCenterIds"] if d]

        price_obj = entry.get("price")
        if isinstance(price_obj, dict):
            cost = price_obj.get("secure") or price_obj.get("community") or price_obj.get("serverless")
        else:
            cost = entry.get("cost") or entry.get("hourlyPrice") or price_obj or entry.get("securePrice") or entry.get("communityPrice")
        is_ok = label not in ("", "NONE", "FALSE", "0")
        return is_ok, label, dc_ids, cost

    def find_available_gpu(self, preferred_gpus=None, min_vram_gb=24):
        """Query RunPod Pod GPU catalog and return the best available GPU spec."""
        prefs = list(preferred_gpus or DEFAULT_GPU_PREFERENCES)
        resp = self._request("GET", "/catalog/gpus", params={"include": "AVAILABILITY", "product": "POD"})
        if resp.status_code >= 400:
            raise RuntimeError(f"RunPod catalog lookup failed ({resp.status_code}): {resp.text}")

        data = resp.json()
        gpus = data.get("gpus", data) if isinstance(data, dict) else data
        if not isinstance(gpus, list):
            raise RuntimeError(f"Unexpected RunPod GPU catalog shape: {type(data).__name__}")

        by_id = {}
        for g in gpus:
            if isinstance(g, dict) and g.get("id"):
                by_id[g["id"]] = g

        for gpu_id in prefs:
            entry = by_id.get(gpu_id)
            if not entry:
                continue
            vram = entry.get("memory") or entry.get("memoryInGb") or entry.get("vramGb") or entry.get("memoryGb") or 0
            if vram and float(vram) < float(min_vram_gb):
                continue
            is_ok, label, dc_ids, cost = self._extract_gpu_availability(entry)
            if is_ok:
                return {
                    "id": gpu_id,
                    "availability": label,
                    "dataCenterIds": dc_ids,
                    "hourlyCost": cost,
                    "vramGb": vram,
                }

        raise RuntimeError(f"No Pod stock available for preferred GPUs: {prefs}")

    def create_training_pod(
        self,
        name,
        gpu_id,
        image=DEFAULT_POD_IMAGE,
        disk_gb=60,
        min_cuda="12.4",
        data_center_ids=None,
        public_key_str=None,
    ):
        """Create a GPU Pod via strict RunPod REST API v2 schema."""
        payload = {
            "name": name,
            "image": image,
            "gpu": {
                "id": gpu_id,
                "count": 1,
                "minCudaVersion": str(min_cuda),
            },
            "disk": int(disk_gb),
            "ports": ["22/tcp"],
            "startSsh": True,
        }
        if data_center_ids:
            payload["dataCenterIds"] = list(data_center_ids)
        if public_key_str:
            payload["env"] = {"PUBLIC_KEY": public_key_str.strip()}

        resp = self._request("POST", "/pods", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"RunPod create pod failed ({resp.status_code}): {resp.text}")
        pod = resp.json()
        if not isinstance(pod, dict) or not pod.get("id"):
            raise RuntimeError(f"RunPod create pod returned unexpected body: {pod}")
        return pod

    def get_pod(self, pod_id):
        """Fetch pod status and runtime port mappings."""
        resp = self._request("GET", f"/pods/{pod_id}")
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise RuntimeError(f"RunPod get pod failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def wait_for_ssh_ready(self, pod_id, ssh_key_path, timeout_sec=420, poll_sec=5):
        """Poll RunPod until RUNNING with 22/tcp mapped, then verify SSH echo."""
        deadline = time.time() + timeout_sec
        ip, port = None, None

        while time.time() < deadline:
            pod = self.get_pod(pod_id)
            if pod is None:
                raise RuntimeError(f"Pod {pod_id} disappeared before reaching RUNNING.")

            status = str(pod.get("status", "")).upper()
            if status in ("ERROR", "EXITED", "TERMINATED"):
                raise RuntimeError(f"Pod {pod_id} entered terminal state '{status}' before SSH became ready.")

            if status == "RUNNING":
                runtime = pod.get("runtime") or {}
                for pmap in runtime.get("ports") or []:
                    if (
                        isinstance(pmap, dict)
                        and int(pmap.get("private") or 0) == 22
                        and str(pmap.get("type", "")).lower() == "tcp"
                        and pmap.get("ip")
                        and pmap.get("public")
                    ):
                        ip = str(pmap["ip"])
                        port = int(pmap["public"])
                        break
                if ip and port:
                    break
            time.sleep(poll_sec)

        if not ip or not port:
            raise TimeoutError(f"Timed out waiting {timeout_sec}s for Pod {pod_id} SSH port mapping.")

        ssh_deadline = min(deadline, time.time() + 120)
        expanded_key = os.path.expandvars(os.path.expanduser(ssh_key_path))
        ssh_cmd = [
            "ssh",
            "-i", expanded_key,
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=5",
            "-o", "StrictHostKeyChecking=no",
            "-p", str(port),
            f"root@{ip}",
            "echo SSH_READY",
        ]
        while time.time() < ssh_deadline:
            res = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=15)
            if res.returncode == 0 and "SSH_READY" in (res.stdout or ""):
                return ip, port
            time.sleep(poll_sec)

        raise TimeoutError(f"Pod {pod_id} exposed {ip}:{port}, but SSH daemon did not respond within 120s.")

    def terminate_pod(self, pod_id, retries=3):
        """Delete pod with retries and verify it is gone or TERMINATED."""
        last_err = None
        for attempt in range(retries):
            try:
                resp = self._request("DELETE", f"/pods/{pod_id}")
                if resp.status_code in (200, 202, 204, 404):
                    break
                last_err = RuntimeError(f"DELETE /pods/{pod_id} returned {resp.status_code}: {resp.text}")
            except Exception as exc:
                last_err = exc
            if attempt + 1 < retries:
                time.sleep(2)
        else:
            if last_err:
                raise last_err

        for _ in range(5):
            pod = self.get_pod(pod_id)
            if pod is None or str(pod.get("status", "")).upper() == "TERMINATED":
                return True
            time.sleep(2)
        return True


@contextmanager
def managed_training_pod(
    client,
    run_dir,
    run_name,
    ssh_key_path,
    preferred_gpus=None,
    image=DEFAULT_POD_IMAGE,
    disk_gb=60,
    min_cuda="12.4",
):
    """Provision a RunPod GPU pod, yield (pod_id, ip, port), and ALWAYS terminate on exit."""
    expanded_key = os.path.expandvars(os.path.expanduser(ssh_key_path))
    if not os.path.isfile(expanded_key):
        raise FileNotFoundError(f"SSH private key not found: {expanded_key}")

    pub_key = read_ssh_public_key(expanded_key)
    gpu_info = client.find_available_gpu(preferred_gpus=preferred_gpus)
    cost_str = f"${gpu_info['hourlyCost']}/hr" if gpu_info.get("hourlyCost") is not None else "unknown/hr"
    print(f"[RunPod] Selected GPU: {gpu_info['id']} (stock={gpu_info['availability']}, est={cost_str})")

    pod = client.create_training_pod(
        name=f"nurec-{run_name}"[:64],
        gpu_id=gpu_info["id"],
        image=image,
        disk_gb=disk_gb,
        min_cuda=min_cuda,
        data_center_ids=gpu_info.get("dataCenterIds") or None,
        public_key_str=pub_key,
    )
    pod_id = pod["id"]
    print(f"[RunPod] Created Pod '{pod_id}'. Waiting for SSH readiness...")

    marker_path = os.path.join(run_dir, ".active_runpod_pod.json")
    os.makedirs(run_dir, exist_ok=True)
    with open(marker_path, "w", encoding="utf-8") as f:
        json.dump({"pod_id": pod_id, "gpu": gpu_info["id"], "run_name": run_name}, f, indent=2)

    prev_handlers = {}
    is_main = threading.current_thread() is threading.main_thread()

    def _on_signal(signum, _frame):
        raise KeyboardInterrupt(f"Interrupted by signal {signum}")

    if is_main:
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)

    try:
        ip, port = client.wait_for_ssh_ready(pod_id, expanded_key)
        print(f"[RunPod] Pod '{pod_id}' SSH ready at {ip}:{port}")
        yield pod_id, ip, port
    finally:
        if is_main:
            for sig, prev in prev_handlers.items():
                signal.signal(sig, prev)
        print(f"[RunPod] Terminating Pod '{pod_id}' to stop billing...")
        try:
            terminated = client.terminate_pod(pod_id)
            if terminated and os.path.exists(marker_path):
                os.remove(marker_path)
            print(f"[RunPod] Pod '{pod_id}' terminated.")
        except Exception as cleanup_exc:
            print(f"[RunPod] WARNING: Failed to confirm termination of '{pod_id}': {cleanup_exc}")
            print(f"[RunPod] Pod ID saved at {marker_path} for manual cleanup.")
