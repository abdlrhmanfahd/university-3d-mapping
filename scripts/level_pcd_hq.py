import os
import struct
import zlib
import numpy as np

INPUT_PCD = r"C:\Users\bodya\Studio\unfold\sessions\session1_map_hq_clean.pcd"
OUTPUT_PLY = r"C:\Users\bodya\Studio\unfold\sessions\session1_map_hq_leveled.ply"
PREVIEW_PNG = r"C:\Users\bodya\.gemini\antigravity\brain\06653e92-eff2-4f91-8d9e-e8e4e20065eb\scratch\session1_hq_preview.png"


def read_pcd_header_and_arrays(path):
    with open(path, "rb") as f:
        header = []
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise RuntimeError("Unexpected EOF in PCD header")
            line = raw_line.decode("ascii", errors="ignore").strip()
            header.append(line)
            if line.startswith("DATA"):
                data_offset = f.tell()
                break

    fields = [l.split()[1:] for l in header if l.startswith("FIELDS")][0]
    sizes = [int(x) for l in header if l.startswith("SIZE") for x in l.split()[1:]]
    types = [l.split()[1:] for l in header if l.startswith("TYPE")][0]
    counts = [int(x) for l in header if l.startswith("COUNT") for x in l.split()[1:]]
    pts = int([l.split()[1] for l in header if l.startswith("POINTS")][0])
    stride = sum(s * c for s, c in zip(sizes, counts))

    file_size = os.path.getsize(path)
    assert file_size >= data_offset + stride * pts, (
        f"PCD truncated: {file_size} < {data_offset + stride * pts}"
    )

    # Map field offsets dynamically (expected x,y,z,intensity float32)
    dtype_fields = []
    for name, sz, tp, cnt in zip(fields, sizes, types, counts):
        np_t = f"<{'f' if tp == 'F' else ('i' if tp == 'I' else 'u')}{sz}"
        if cnt == 1:
            dtype_fields.append((name, np_t))
        else:
            dtype_fields.append((name, np_t, (cnt,)))

    mm = np.memmap(path, dtype=np.dtype(dtype_fields), mode="r", offset=data_offset, shape=(pts,))
    xyz = np.empty((pts, 3), dtype=np.float32)
    chunk = 2_000_000
    for s in range(0, pts, chunk):
        e = min(s + chunk, pts)
        xyz[s:e, 0] = mm["x"][s:e]
        xyz[s:e, 1] = mm["y"][s:e]
        xyz[s:e, 2] = mm["z"][s:e]

    intensity = np.empty(pts, dtype=np.float32)
    for s in range(0, pts, chunk):
        e = min(s + chunk, pts)
        intensity[s:e] = mm["intensity"][s:e]

    del mm
    return xyz, intensity


def fit_dominant_plane_ransac(xyz, seed=42, subsample_n=30000, iters=300, thresh=0.15):
    pts = len(xyz)
    rng = np.random.default_rng(seed)
    sub = xyz[rng.choice(pts, min(subsample_n, pts), replace=False)].astype(np.float64)

    best_inliers = 0
    best_n = None
    best_d = None
    for _ in range(iters):
        idx = rng.choice(len(sub), 3, replace=False)
        p0, p1, p2 = sub[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        if n[2] < 0:
            n = -n
        d = -np.dot(n, p0)
        dist = np.abs(sub @ n + d)
        cnt = int(np.sum(dist < thresh))
        if cnt > best_inliers:
            best_inliers = cnt
            best_n = n
            best_d = d

    dist = np.abs(sub @ best_n + best_d)
    inliers = sub[dist < thresh]
    mean = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - mean, full_matrices=False)
    n = vt[-1]
    if n[2] < 0:
        n = -n
    tilt_deg = float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))
    return n, mean, tilt_deg, len(inliers)


def rodrigues_align_to_z(n):
    z_axis = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z_axis)
    s = np.linalg.norm(v)
    c = np.dot(n, z_axis)
    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )
    R = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s**2 + 1e-12))
    return R


def turbo_like_colormap(t):
    """Map t in [0, 1] to vibrant RGB in [0, 1] (float32)."""
    stops = np.array([0.0, 0.2, 0.45, 0.7, 0.88, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [0.18, 0.22, 0.68],
            [0.05, 0.65, 0.85],
            [0.15, 0.82, 0.42],
            [0.95, 0.82, 0.15],
            [0.96, 0.42, 0.12],
            [0.78, 0.12, 0.14],
        ],
        dtype=np.float32,
    )
    t = np.clip(t, 0.0, 1.0).astype(np.float32)
    r = np.interp(t, stops, colors[:, 0]).astype(np.float32)
    g = np.interp(t, stops, colors[:, 1]).astype(np.float32)
    b = np.interp(t, stops, colors[:, 2]).astype(np.float32)
    return np.stack([r, g, b], axis=-1)


def write_png(path, img_rgb):
    h, w, _ = img_rgb.shape
    raw = b"".join(b"\x00" + img_rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))


def render_preview(path, xyz, rgb):
    h = 700
    w_top = 800
    w_side = 600
    gap = 20
    w_total = w_top + gap + w_side
    canvas = np.full((h, w_total, 3), 18, dtype=np.uint8)
    canvas[:, w_top : w_top + gap] = 45

    def splat(panel, u, v, cols, pad=25):
        ph, pw, _ = panel.shape
        u_min, u_max = float(u.min()), float(u.max())
        v_min, v_max = float(v.min()), float(v.max())
        scale = min((pw - 2 * pad) / max(u_max - u_min, 1e-3), (ph - 2 * pad) / max(v_max - v_min, 1e-3))
        px = np.round((u - u_min) * scale + (pw - (u_max - u_min) * scale) / 2).astype(np.int32)
        py = np.round(ph - 1 - ((v - v_min) * scale + (ph - (v_max - v_min) * scale) / 2)).astype(np.int32)
        valid = (px >= 1) & (px < pw - 1) & (py >= 1) & (py < ph - 1)
        px, py, c = px[valid], py[valid], cols[valid]
        for dx, dy in ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)):
            panel[py + dy, px + dx] = c

    order = np.argsort(xyz[:, 2])
    splat(canvas[:, :w_top], xyz[order, 0], xyz[order, 1], rgb[order])

    order_y = np.argsort(xyz[:, 1])
    splat(canvas[:, w_top + gap :], xyz[order_y, 0], xyz[order_y, 2], rgb[order_y])

    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_png(path, canvas)


def main():
    xyz, intensity = read_pcd_header_and_arrays(INPUT_PCD)
    total_pts = len(xyz)
    print(f"Loaded {total_pts:,} points from {INPUT_PCD}")

    n, mean, tilt_deg, inliers_n = fit_dominant_plane_ransac(xyz, subsample_n=30000)
    print(f"Floor/ceiling normal: {np.round(n, 5)}, tilt: {tilt_deg:.2f} deg, inliers/30k: {inliers_n}")

    R = rodrigues_align_to_z(n)
    mean_f32 = mean.astype(np.float32)
    RT_f32 = R.T.astype(np.float32)

    # Rotate in-place in float32 chunks to minimize RAM usage
    chunk = 2_000_000
    for s in range(0, total_pts, chunk):
        e = min(s + chunk, total_pts)
        xyz[s:e] = (xyz[s:e] - mean_f32) @ RT_f32

    # Compute percentiles on an evenly strided subsample (~500k points)
    step = max(1, total_pts // 500_000)
    sub_xyz = xyz[::step]
    z_p2 = np.float32(np.percentile(sub_xyz[:, 2], 2))
    for s in range(0, total_pts, chunk):
        e = min(s + chunk, total_pts)
        xyz[s:e, 2] -= z_p2

    z_pcts = np.percentile(xyz[::step, 2], [1, 5, 25, 50, 75, 95, 99])
    print("Z percentiles after shift [1,5,25,50,75,95,99]:", np.round(z_pcts, 3))

    med_x = np.float32(np.median(xyz[::step, 0]))
    med_y = np.float32(np.median(xyz[::step, 1]))
    for s in range(0, total_pts, chunk):
        e = min(s + chunk, total_pts)
        xyz[s:e, 0] -= med_x
        xyz[s:e, 1] -= med_y

    sub_after = xyz[::step]
    x_lo, x_hi = np.percentile(sub_after[:, 0], [0.5, 99.5])
    y_lo, y_hi = np.percentile(sub_after[:, 1], [0.5, 99.5])
    x_min_lim = np.float32(x_lo - 5.0)
    x_max_lim = np.float32(x_hi + 5.0)
    y_min_lim = np.float32(y_lo - 5.0)
    y_max_lim = np.float32(y_hi + 5.0)

    i_p5, i_p95 = np.percentile(intensity[::step], [5, 95])
    i_span = np.float32(max(i_p95 - i_p5, 1e-6))
    i_p5_f32 = np.float32(i_p5)

    # Pass 1: count kept points and compute bounding box
    kept_total = 0
    bmin = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
    bmax = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
    for s in range(0, total_pts, chunk):
        e = min(s + chunk, total_pts)
        c_xyz = xyz[s:e]
        m = (
            (c_xyz[:, 0] >= x_min_lim)
            & (c_xyz[:, 0] <= x_max_lim)
            & (c_xyz[:, 1] >= y_min_lim)
            & (c_xyz[:, 1] <= y_max_lim)
            & (c_xyz[:, 2] >= -0.5)
            & (c_xyz[:, 2] <= 4.5)
        )
        cnt = int(np.sum(m))
        kept_total += cnt
        if cnt > 0:
            k = c_xyz[m]
            bmin = np.minimum(bmin, k.min(axis=0))
            bmax = np.maximum(bmax, k.max(axis=0))

    trimmed = total_pts - kept_total
    print(f"Kept {kept_total:,} points, trimmed {trimmed:,} outliers ({100.0 * trimmed / total_pts:.2f}%)")
    print(
        "Final bounding box:",
        f"X [{bmin[0]:.2f}, {bmax[0]:.2f}]",
        f"Y [{bmin[1]:.2f}, {bmax[1]:.2f}]",
        f"Z [{bmin[2]:.2f}, {bmax[2]:.2f}]",
    )

    # Pass 2: stream binary PLY in chunks + collect up to 2M points for preview
    ply_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("scalar_Intensity", "<f4"),
        ]
    )
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {kept_total}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property float scalar_Intensity\n"
        "end_header\n"
    ).encode("ascii")

    prev_stride = max(1, kept_total // 2_000_000)
    prev_xyz_list = []
    prev_rgb_list = []

    with open(OUTPUT_PLY, "wb") as f:
        f.write(header)
        for s in range(0, total_pts, chunk):
            e = min(s + chunk, total_pts)
            c_xyz = xyz[s:e]
            m = (
                (c_xyz[:, 0] >= x_min_lim)
                & (c_xyz[:, 0] <= x_max_lim)
                & (c_xyz[:, 1] >= y_min_lim)
                & (c_xyz[:, 1] <= y_max_lim)
                & (c_xyz[:, 2] >= -0.5)
                & (c_xyz[:, 2] <= 4.5)
            )
            if not np.any(m):
                continue
            k_xyz = c_xyz[m]
            k_int = intensity[s:e][m]

            z_norm = np.clip(k_xyz[:, 2] / np.float32(3.2), 0.0, 1.0)
            base_rgb = turbo_like_colormap(z_norm)
            int_norm = np.clip((k_int - i_p5_f32) / i_span, 0.0, 1.0)
            mod = (np.float32(0.75) + np.float32(0.25) * int_norm)[:, None]
            rgb = np.clip(np.round(base_rgb * mod * np.float32(255.0)), 0, 255).astype(np.uint8)

            verts = np.empty(len(k_xyz), dtype=ply_dtype)
            verts["x"] = k_xyz[:, 0]
            verts["y"] = k_xyz[:, 1]
            verts["z"] = k_xyz[:, 2]
            verts["red"] = rgb[:, 0]
            verts["green"] = rgb[:, 1]
            verts["blue"] = rgb[:, 2]
            verts["scalar_Intensity"] = k_int
            verts.tofile(f)

            prev_xyz_list.append(k_xyz[::prev_stride])
            prev_rgb_list.append(rgb[::prev_stride])

    size_mb = os.path.getsize(OUTPUT_PLY) / (1024 * 1024)
    print(f"Wrote {OUTPUT_PLY} ({size_mb:.2f} MB)")

    prev_xyz = np.concatenate(prev_xyz_list, axis=0)
    prev_rgb = np.concatenate(prev_rgb_list, axis=0)
    render_preview(PREVIEW_PNG, prev_xyz, prev_rgb)
    print(f"Rendered preview {PREVIEW_PNG} from {len(prev_xyz):,} strided points")


if __name__ == "__main__":
    main()
