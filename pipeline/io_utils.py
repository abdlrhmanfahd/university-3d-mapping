"""Unified Point Cloud, Trajectory, and Manifest I/O Utilities."""

import csv
import json
import os
import time
import numpy as np


def detect_input_kind(input_path):
    """Return 'ros2_bag', 'pcd', 'ply', or 'las' from input path."""
    if os.path.isdir(input_path):
        if os.path.exists(os.path.join(input_path, "metadata.yaml")):
            return "ros2_bag"
        for fn in os.listdir(input_path):
            if fn.endswith((".db3", ".mcap")):
                return "ros2_bag"
        raise ValueError(f"Directory does not contain a ROS 2 bag (metadata.yaml / .db3 / .mcap): {input_path}")

    low = input_path.lower()
    if low.endswith((".db3", ".mcap")):
        return "ros2_bag"
    if low.endswith(".pcd"):
        return "pcd"
    if low.endswith(".ply"):
        return "ply"
    if low.endswith((".las", ".laz")):
        return "las"
    raise ValueError(f"Unsupported input format: {input_path}")


def load_pcd(path):
    """Read binary or ASCII PCD into (xyz float32 [N,3], intensity float32 [N], rgb uint8 [N,3]|None)."""
    with open(path, "rb") as f:
        header = []
        while True:
            raw = f.readline()
            if not raw:
                raise RuntimeError(f"Unexpected EOF reading PCD header: {path}")
            line = raw.decode("ascii", errors="ignore").strip()
            header.append(line)
            if line.startswith("DATA"):
                data_offset = f.tell()
                data_mode = line.split()[1].lower()
                break

    fields = [l.split()[1:] for l in header if l.startswith("FIELDS")][0]
    sizes = [int(x) for l in header if l.startswith("SIZE") for x in l.split()[1:]]
    types = [l.split()[1:] for l in header if l.startswith("TYPE")][0]
    counts = [int(x) for l in header if l.startswith("COUNT") for x in l.split()[1:]]
    pts = int([l.split()[1] for l in header if l.startswith("POINTS")][0])

    if data_mode == "ascii":
        arr = np.loadtxt(path, skiprows=len(header), dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        idx = {name: i for i, name in enumerate(fields)}
        xyz = np.column_stack([arr[:, idx["x"]], arr[:, idx["y"]], arr[:, idx["z"]]]).astype(np.float32)
        intensity = arr[:, idx["intensity"]].astype(np.float32) if "intensity" in idx else np.ones(len(xyz), dtype=np.float32) * 0.5
        rgb = None
        if "rgb" in idx:
            packed = arr[:, idx["rgb"]].astype(np.float32).view(np.uint32)
            rgb = np.column_stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255]).astype(np.uint8)
        return xyz, intensity, rgb

    if data_mode != "binary":
        raise NotImplementedError(f"PCD DATA mode '{data_mode}' is not supported (convert binary_compressed to binary/PLY).")

    dtype_fields = []
    for name, sz, tp, cnt in zip(fields, sizes, types, counts):
        np_t = f"<{'f' if tp == 'F' else ('i' if tp == 'I' else 'u')}{sz}"
        dtype_fields.append((name, np_t) if cnt == 1 else (name, np_t, (cnt,)))

    mm = np.memmap(path, dtype=np.dtype(dtype_fields), mode="r", offset=data_offset, shape=(pts,))
    xyz = np.column_stack([mm["x"], mm["y"], mm["z"]]).astype(np.float32)
    intensity = np.array(mm["intensity"], dtype=np.float32) if "intensity" in mm.dtype.names else np.ones(pts, dtype=np.float32) * 0.5
    rgb = None
    if "rgb" in mm.dtype.names:
        packed = np.array(mm["rgb"], dtype=np.float32).view(np.uint32)
        rgb = np.column_stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255]).astype(np.uint8)
    del mm
    return xyz, intensity, rgb


def load_ply(path):
    """Read binary_little_endian or ASCII PLY into (xyz float32 [N,3], intensity float32 [N], rgb uint8 [N,3]|None)."""
    ply_type_map = {
        "float": "<f4", "float32": "<f4",
        "double": "<f8", "float64": "<f8",
        "uchar": "u1", "uint8": "u1",
        "char": "i1", "int8": "i1",
        "ushort": "<u2", "uint16": "<u2",
        "short": "<i2", "int16": "<i2",
        "uint": "<u4", "uint32": "<u4",
        "int": "<i4", "int32": "<i4",
    }
    with open(path, "rb") as f:
        fmt = "ascii"
        n_verts = 0
        props = []
        in_vertex = False
        header_len = 0
        while True:
            raw = f.readline()
            if not raw:
                raise RuntimeError(f"Unexpected EOF in PLY header: {path}")
            line = raw.decode("ascii", errors="ignore").strip()
            header_len += 1
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = (parts[1] == "vertex")
                if in_vertex:
                    n_verts = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if parts[1] != "list":
                    props.append((parts[2], parts[1]))
            elif line == "end_header":
                data_offset = f.tell()
                break

    if fmt == "binary_little_endian":
        dt = np.dtype([(name, ply_type_map[tp]) for name, tp in props])
        with open(path, "rb") as f:
            f.seek(data_offset)
            data = np.fromfile(f, dtype=dt, count=n_verts)
        names = data.dtype.names
        xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float32)
        if "scalar_Intensity" in names:
            intensity = data["scalar_Intensity"].astype(np.float32)
        elif "intensity" in names:
            intensity = data["intensity"].astype(np.float32)
        else:
            intensity = np.ones(n_verts, dtype=np.float32) * 0.5
        rgb = None
        if all(c in names for c in ("red", "green", "blue")):
            rgb = np.column_stack([data["red"], data["green"], data["blue"]]).astype(np.uint8)
        return xyz, intensity, rgb

    if fmt == "ascii":
        arr = np.loadtxt(path, skiprows=header_len, max_rows=n_verts, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        idx = {name: i for i, (name, _) in enumerate(props)}
        xyz = np.column_stack([arr[:, idx["x"]], arr[:, idx["y"]], arr[:, idx["z"]]]).astype(np.float32)
        if "scalar_Intensity" in idx:
            intensity = arr[:, idx["scalar_Intensity"]].astype(np.float32)
        elif "intensity" in idx:
            intensity = arr[:, idx["intensity"]].astype(np.float32)
        else:
            intensity = np.ones(len(xyz), dtype=np.float32) * 0.5
        rgb = None
        if all(c in idx for c in ("red", "green", "blue")):
            rgb = np.column_stack([arr[:, idx["red"]], arr[:, idx["green"]], arr[:, idx["blue"]]]).astype(np.uint8)
        return xyz, intensity, rgb

    raise NotImplementedError(f"Unsupported PLY format '{fmt}' in {path}")


def load_las(path):
    """Read .las/.laz using laspy (optional dependency)."""
    try:
        import laspy
    except ImportError as exc:
        raise RuntimeError("laspy is required for .las/.laz files. Install via: pip install laspy[lazrs]") from exc
    las = laspy.read(path)
    xyz = np.column_stack([las.x, las.y, las.z]).astype(np.float32)
    intensity = np.asarray(las.intensity, dtype=np.float32) if hasattr(las, "intensity") else np.ones(len(xyz), dtype=np.float32) * 0.5
    rgb = None
    if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
        r = np.asarray(las.red, dtype=np.float32)
        g = np.asarray(las.green, dtype=np.float32)
        b = np.asarray(las.blue, dtype=np.float32)
        if r.max() > 255:
            r, g, b = r / 256.0, g / 256.0, b / 256.0
        rgb = np.clip(np.column_stack([r, g, b]), 0, 255).astype(np.uint8)
    return xyz, intensity, rgb


def load_point_cloud(path):
    """Load .pcd, .ply, or .las/.laz point cloud uniformly."""
    low = path.lower()
    if low.endswith(".pcd"):
        return load_pcd(path)
    if low.endswith(".ply"):
        return load_ply(path)
    if low.endswith((".las", ".laz")):
        return load_las(path)
    raise ValueError(f"Unsupported point cloud extension: {path}")


def save_ply(path, xyz, rgb=None, intensity=None):
    """Save binary_little_endian PLY compatible with CloudCompare and downstream stages."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = len(xyz)
    if rgb is None:
        z_norm = np.clip((xyz[:, 2] - xyz[:, 2].min()) / max(float(np.ptp(xyz[:, 2])), 1e-3), 0.0, 1.0)
        rgb = np.column_stack([
            (60 + 180 * z_norm),
            (130 + 90 * (1.0 - np.abs(z_norm - 0.5) * 2.0)),
            (220 - 150 * z_norm),
        ]).astype(np.uint8)
    if intensity is None:
        intensity = np.ones(n, dtype=np.float32) * 0.5

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property float scalar_Intensity\n"
        "end_header\n"
    ).encode("ascii")

    dt = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ("i", "<f4"),
    ])
    rec = np.empty(n, dtype=dt)
    rec["x"] = xyz[:, 0].astype(np.float32)
    rec["y"] = xyz[:, 1].astype(np.float32)
    rec["z"] = xyz[:, 2].astype(np.float32)
    rec["r"] = rgb[:, 0].astype(np.uint8)
    rec["g"] = rgb[:, 1].astype(np.uint8)
    rec["b"] = rgb[:, 2].astype(np.uint8)
    rec["i"] = intensity.astype(np.float32)

    with open(path, "wb") as f:
        f.write(header)
        rec.tofile(f)


def load_trajectory_csv(csv_path):
    """Read trajectory CSV -> dict with numpy arrays t, x, y, z, heading_deg."""
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"t": np.zeros(0), "xyz": np.zeros((0, 3)), "heading_deg": np.zeros(0)}
    xyz = np.array([[float(r["x"]), float(r["y"]), float(r.get("z", 0.0))] for r in rows], dtype=np.float64)
    t = np.array([float(r.get("t", i * 0.1)) for i, r in enumerate(rows)], dtype=np.float64)
    if "heading_deg" in rows[0]:
        hdg = np.array([float(r["heading_deg"]) for r in rows], dtype=np.float64)
    else:
        diffs = np.gradient(xyz[:, :2], axis=0)
        hdg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
    return {"t": t, "xyz": xyz, "heading_deg": hdg}


def load_fastlio_mat_pre(path):
    """Read FAST-LIO2 Log/mat_pre.txt (25 cols: t, euler[3], pos[3], omega[3], vel[3], acc[3], bg[3], ba[3], g[3]).

    Returns dict(t, xyz, heading_deg, gravity) where gravity is the per-pose world-frame gravity
    estimate (m/s^2). FAST-LIO's world frame is the *first IMU frame*, so on a pitched LiDAR mount it is
    tilted by the mount angle; gravity tells us by how much.
    """
    m = np.loadtxt(path, dtype=np.float64)
    if m.ndim == 1:
        m = m[None, :]
    if m.shape[1] < 7:
        raise ValueError(f"Unexpected mat_pre.txt column count {m.shape[1]}: {path}")
    xyz = m[:, 4:7].copy()
    diffs = np.gradient(xyz[:, :2], axis=0) if len(xyz) > 1 else np.zeros((len(xyz), 2))
    hdg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
    grav = m[:, -3:].copy() if m.shape[1] >= 25 else None
    return {"t": m[:, 0].copy(), "xyz": xyz, "heading_deg": hdg, "gravity": grav}


def load_trajectory_any(path):
    """Load a trajectory from a t,x,y,z CSV or a FAST-LIO2 mat_pre.txt."""
    if path.lower().endswith(".csv"):
        tr = load_trajectory_csv(path)
        tr["gravity"] = None
        return tr
    return load_fastlio_mat_pre(path)


def save_trajectory_csv(csv_path, t, xyz, heading_deg):
    """Write normalized t,x,y,z,heading_deg CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "z", "heading_deg"])
        for ti, p, h in zip(t, xyz, heading_deg):
            w.writerow([f"{ti:.4f}", f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}", f"{h:.2f}"])


def load_manifest(run_dir):
    mp = os.path.join(run_dir, "manifest.json")
    if os.path.exists(mp):
        with open(mp, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"stages": {}}


def mark_stage_done(run_dir, stage_key, metadata=None):
    mp = os.path.join(run_dir, "manifest.json")
    mf = load_manifest(run_dir)
    mf["stages"][stage_key] = {
        "done": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "meta": metadata or {},
    }
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(mf, f, indent=2)
