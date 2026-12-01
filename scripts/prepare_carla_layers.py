import os
import cv2
import numpy as np

INPUT_PLY = r"C:\Users\bodya\Studio\unfold\sessions\session1_clean_4cm.ply"
OUT_DIR = r"C:\Users\bodya\Studio\unfold\sessions\carla_export"
PREVIEW_IMG = r"C:\Abdelrahman\Engineering and Projects\02 Engineering and Projects - Projects\Univesity3DMapping\docs\images\session1_mesh_preview.png"

PLY_TYPE_MAP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def read_ply_binary_le(path):
    with open(path, "rb") as f:
        header_lines = []
        vertex_count = None
        in_vertex = False
        props = []
        while True:
            raw = f.readline()
            if not raw:
                raise RuntimeError("Unexpected EOF reading PLY header")
            line = raw.decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line.startswith("format "):
                assert "binary_little_endian" in line, f"Unsupported PLY format: {line}"
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                assert parts[1] != "list", f"List properties not supported on vertex: {line}"
                props.append((parts[2], parts[1]))
            elif line == "end_header":
                data_offset = f.tell()
                break

        dtype = np.dtype([(name, "<" + PLY_TYPE_MAP[ptype] if PLY_TYPE_MAP[ptype] != "u1" and PLY_TYPE_MAP[ptype] != "i1" else PLY_TYPE_MAP[ptype]) for name, ptype in props])
        f.seek(data_offset)
        arr = np.fromfile(f, dtype=dtype, count=vertex_count)

    return arr, props


def write_ply_binary_le(path, arr, props):
    n = len(arr)
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    for name, ptype in props:
        lines.append(f"property {ptype} {name}")
    lines.append("end_header")
    header = ("\n".join(lines) + "\n").encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        arr.tofile(f)


def build_architectural_obj(x, y, z, obj_path, mtl_path, preview_path):
    res = 0.05  # 5 cm grid resolution
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())

    x0 = np.floor(xmin / res) * res - 1.0
    y0 = np.floor(ymin / res) * res - 1.0
    W = int(np.ceil((xmax - x0 + 1.0) / res))
    H = int(np.ceil((ymax - y0 + 1.0) / res))

    # 1. Floor & Ceiling occupancy mask (Z < 0.20 or Z > 2.75)
    fc_mask = (z < 0.20) | (z > 2.75)
    fc_cx = np.clip(np.floor((x[fc_mask] - x0) / res).astype(np.int32), 0, W - 1)
    fc_cy = np.clip(np.floor((y[fc_mask] - y0) / res).astype(np.int32), 0, H - 1)

    occ = np.zeros((H, W), dtype=np.uint8)
    occ[fc_cy, fc_cx] = 255

    # Close small gaps and clean tiny disconnected noise specks
    k7 = np.ones((7, 7), dtype=np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k7)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    clean_occ = np.zeros_like(occ)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 50:
            clean_occ[labels == lbl] = 255

    # Fill small enclosed interior holes (< 400 px = 1.0 m^2)
    inv = 255 - clean_occ
    h_num, h_lbl, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for lbl in range(1, h_num):
        if h_stats[lbl, cv2.CC_STAT_AREA] < 400:
            clean_occ[h_lbl == lbl] = 255

    # 2. Wall density grid from upper walls (2.00 <= Z <= 2.65) to ignore walking human trail / furniture
    w_mask = (z >= 2.00) & (z <= 2.65)
    w_cx = np.clip(np.floor((x[w_mask] - x0) / res).astype(np.int32), 0, W - 1)
    w_cy = np.clip(np.floor((y[w_mask] - y0) / res).astype(np.int32), 0, H - 1)

    wall_dens = np.zeros((H, W), dtype=np.int32)
    np.add.at(wall_dens, (w_cy, w_cx), 1)
    wall_bin = np.where(wall_dens >= 2, 255, 0).astype(np.uint8)

    # Mid-height density grid (0.60 <= Z <= 1.85) to distinguish open doorways from closed partitions
    m_mask = (z >= 0.60) & (z <= 1.85)
    m_cx = np.clip(np.floor((x[m_mask] - x0) / res).astype(np.int32), 0, W - 1)
    m_cy = np.clip(np.floor((y[m_mask] - y0) / res).astype(np.int32), 0, H - 1)
    mid_dens = np.zeros((H, W), dtype=np.int32)
    np.add.at(mid_dens, (m_cy, m_cx), 1)

    k3 = np.ones((3, 3), dtype=np.uint8)
    wall_bin = cv2.morphologyEx(wall_bin, cv2.MORPH_CLOSE, k3)

    contours, _ = cv2.findContours(wall_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    wall_polys = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 12.0:  # ignore tiny specks < 0.6 m perimeter
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=2.0, closed=True)
        if len(approx) >= 2:
            wall_polys.append(approx.reshape(-1, 2))

    # Write MTL
    mtl_name = os.path.basename(mtl_path)
    with open(mtl_path, "w", encoding="utf-8") as mf:
        mf.write("# Architectural materials for Blender / CARLA import\n")
        mf.write("newmtl Floor_Mat\nKd 0.55 0.57 0.60\nKa 0.1 0.1 0.1\nKs 0.15 0.15 0.15\nNs 32.0\n\n")
        mf.write("newmtl Wall_Mat\nKd 0.85 0.84 0.80\nKa 0.1 0.1 0.1\nKs 0.05 0.05 0.05\nNs 16.0\n\n")
        mf.write("newmtl Glass_Mat\nKd 0.78 0.90 0.94\nKa 0.1 0.1 0.1\nKs 0.60 0.60 0.60\nd 0.35\nNs 96.0\n\n")
        mf.write("newmtl Ceiling_Mat\nKd 0.92 0.92 0.92\nKa 0.1 0.1 0.1\nKs 0.05 0.05 0.05\nNs 16.0\n")

    # Build OBJ geometry cleanly using run-length quads for Floor/Ceiling and extruded contours for Walls
    v_lines = []
    vt_lines = []
    vn_lines = [
        "vn 0.0 0.0 1.0",   # 1: +Z (Floor)
        "vn 0.0 0.0 -1.0",  # 2: -Z (Ceiling)
    ]
    v_idx = 1
    vt_idx = 1
    vn_idx = 3

    def add_quad(p0, p1, p2, p3, uv0, uv1, uv2, uv3, norm_id):
        nonlocal v_idx, vt_idx
        for p in (p0, p1, p2, p3):
            v_lines.append(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
        for uv in (uv0, uv1, uv2, uv3):
            vt_lines.append(f"vt {uv[0]:.4f} {uv[1]:.4f}")
        a, b, c, d = v_idx, v_idx + 1, v_idx + 2, v_idx + 3
        ta, tb, tc, td = vt_idx, vt_idx + 1, vt_idx + 2, vt_idx + 3
        v_idx += 4
        vt_idx += 4
        return [
            f"f {a}/{ta}/{norm_id} {b}/{tb}/{norm_id} {c}/{tc}/{norm_id}",
            f"f {a}/{ta}/{norm_id} {c}/{tc}/{norm_id} {d}/{td}/{norm_id}",
        ]

    # Collect horizontal runs from clean_occ
    runs = []
    for r in range(H):
        row = clean_occ[r] > 0
        if not np.any(row):
            continue
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        y_a = y0 + r * res
        y_b = y_a + res
        for cs, ce in zip(starts, ends):
            runs.append((x0 + cs * res, x0 + ce * res, y_a, y_b))

    floor_faces = []
    for xa, xb, ya, yb in runs:
        floor_faces.extend(
            add_quad(
                (xa, ya, 0.0), (xb, ya, 0.0), (xb, yb, 0.0), (xa, yb, 0.0),
                (xa * 0.5, ya * 0.5), (xb * 0.5, ya * 0.5), (xb * 0.5, yb * 0.5), (xa * 0.5, yb * 0.5),
                1,
            )
        )

    ceiling_faces = []
    for xa, xb, ya, yb in runs:
        ceiling_faces.extend(
            add_quad(
                (xa, yb, 3.0), (xb, yb, 3.0), (xb, ya, 3.0), (xa, ya, 3.0),
                (xa * 0.5, yb * 0.5), (xb * 0.5, yb * 0.5), (xb * 0.5, ya * 0.5), (xa * 0.5, ya * 0.5),
                2,
            )
        )

    def sample_patch_max(grid, wx, wy):
        c = int(np.floor((wx - x0) / res))
        r = int(np.floor((wy - y0) / res))
        r0_p, r1_p = max(0, r - 1), min(H, r + 2)
        c0_p, c1_p = max(0, c - 1), min(W, c + 2)
        if r0_p >= r1_p or c0_p >= c1_p:
            return 0
        return int(grid[r0_p:r1_p, c0_p:c1_p].max())

    wall_faces = []
    glass_faces = []
    wall_segs_px = []
    glass_segs_px = []
    door_segs_px = []
    solid_seg_count = 0
    glass_seg_count = 0
    door_seg_count = 0

    for poly in wall_polys:
        n_pts = len(poly)
        u_acc = 0.0
        for i in range(n_pts):
            c0, r0 = poly[i]
            c1, r1 = poly[(i + 1) % n_pts]
            wx0, wy0 = x0 + (c0 + 0.5) * res, y0 + (r0 + 0.5) * res
            wx1, wy1 = x0 + (c1 + 0.5) * res, y0 + (r1 + 0.5) * res
            dx, dy = wx1 - wx0, wy1 - wy0
            seg_len = float(np.hypot(dx, dy))
            if seg_len < 1e-4:
                continue
            nx, ny = dy / seg_len, -dx / seg_len
            vn_lines.append(f"vn {nx:.4f} {ny:.4f} 0.0")
            cur_vn = vn_idx
            vn_idx += 1

            # Only long interior partitions (>= 1.2m) with continuous floor on both sides (±0.6m and ±1.0m) are glass/doorways
            both_sides_floor = False
            if seg_len >= 1.2:
                both_votes = 0
                for t in (0.25, 0.50, 0.75):
                    sx = wx0 + t * dx
                    sy = wy0 + t * dy
                    s_pos_near = sample_patch_max(clean_occ, sx + 0.60 * nx, sy + 0.60 * ny) > 0
                    s_neg_near = sample_patch_max(clean_occ, sx - 0.60 * nx, sy - 0.60 * ny) > 0
                    s_pos_far = sample_patch_max(clean_occ, sx + 1.00 * nx, sy + 1.00 * ny) > 0
                    s_neg_far = sample_patch_max(clean_occ, sx - 1.00 * nx, sy - 1.00 * ny) > 0
                    if s_pos_near and s_neg_near and s_pos_far and s_neg_far:
                        both_votes += 1
                both_sides_floor = both_votes >= 2

            u_next = u_acc + seg_len * 0.5
            seg_px = ((int(c0), int(r0)), (int(c1), int(r1)))

            if not both_sides_floor:
                solid_seg_count += 1
                wall_segs_px.append(seg_px)
                wall_faces.extend(
                    add_quad(
                        (wx0, wy0, 0.0), (wx1, wy1, 0.0), (wx1, wy1, 3.0), (wx0, wy0, 3.0),
                        (u_acc, 0.0), (u_next, 0.0), (u_next, 1.5), (u_acc, 1.5),
                        cur_vn,
                    )
                )
            else:
                mid_samples = [
                    sample_patch_max(mid_dens, wx0 + t * dx, wy0 + t * dy)
                    for t in np.linspace(0.1, 0.9, 5)
                ]
                if float(np.median(mid_samples)) < 2.0:
                    # Open doorway / corridor pass-through: upper transom only (2.15m -> 3.0m)
                    door_seg_count += 1
                    door_segs_px.append(seg_px)
                    v_lo = 1.5 * (2.15 / 3.0)
                    glass_faces.extend(
                        add_quad(
                            (wx0, wy0, 2.15), (wx1, wy1, 2.15), (wx1, wy1, 3.0), (wx0, wy0, 3.0),
                            (u_acc, v_lo), (u_next, v_lo), (u_next, 1.5), (u_acc, 1.5),
                            cur_vn,
                        )
                    )
                else:
                    # Full-height interior glass partition
                    glass_seg_count += 1
                    glass_segs_px.append(seg_px)
                    glass_faces.extend(
                        add_quad(
                            (wx0, wy0, 0.0), (wx1, wy1, 0.0), (wx1, wy1, 3.0), (wx0, wy0, 3.0),
                            (u_acc, 0.0), (u_next, 0.0), (u_next, 1.5), (u_acc, 1.5),
                            cur_vn,
                        )
                    )
            u_acc = u_next

    with open(obj_path, "w", encoding="utf-8") as of:
        of.write("# QCar2 Session_1 Architectural Building Mesh (1 unit = 1 meter)\n")
        of.write(f"mtllib {mtl_name}\n\n")
        of.write("\n".join(v_lines) + "\n")
        of.write("\n".join(vt_lines) + "\n")
        of.write("\n".join(vn_lines) + "\n\n")
        of.write("o Floor\ng Floor\nusemtl Floor_Mat\n")
        of.write("\n".join(floor_faces) + "\n\n")
        of.write("o Walls\ng Walls\nusemtl Wall_Mat\n")
        of.write("\n".join(wall_faces) + "\n\n")
        if glass_faces:
            of.write("o GlassPartitions\ng GlassPartitions\nusemtl Glass_Mat\n")
            of.write("\n".join(glass_faces) + "\n\n")
        of.write("o Ceiling\ng Ceiling\nusemtl Ceiling_Mat\n")
        of.write("\n".join(ceiling_faces) + "\n")

    # Render color-coded preview image (flip Y vertically so orientation matches standard plan view)
    vis = np.full((H, W, 3), 20, dtype=np.uint8)
    vis[clean_occ > 0] = (128, 82, 48)  # BGR slate-blue floor footprint
    vis[wall_bin > 0] = (95, 95, 95)    # BGR faint upper-wall grid
    for p0, p1 in wall_segs_px:
        cv2.line(vis, p0, p1, color=(40, 175, 255), thickness=2, lineType=cv2.LINE_AA)   # orange solid walls
    for p0, p1 in glass_segs_px:
        cv2.line(vis, p0, p1, color=(255, 230, 40), thickness=2, lineType=cv2.LINE_AA)   # cyan glass partitions
    for p0, p1 in door_segs_px:
        cv2.line(vis, p0, p1, color=(80, 240, 80), thickness=2, lineType=cv2.LINE_AA)    # green open doorway transoms
    vis = np.flipud(vis)

    os.makedirs(os.path.dirname(preview_path), exist_ok=True)
    cv2.imwrite(preview_path, vis)

    total_verts = len(v_lines)
    total_faces = len(floor_faces) + len(wall_faces) + len(glass_faces) + len(ceiling_faces)
    return {
        "contours": len(wall_polys),
        "solid_wall_segs": solid_seg_count,
        "glass_partition_segs": glass_seg_count,
        "open_door_transom_segs": door_seg_count,
        "floor_tris": len(floor_faces),
        "wall_tris": len(wall_faces),
        "glass_tris": len(glass_faces),
        "ceiling_tris": len(ceiling_faces),
        "total_verts": total_verts,
        "total_faces": total_faces,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    arr, props = read_ply_binary_le(INPUT_PLY)
    total = len(arr)
    print(f"Loaded {total:,} cleaned 4cm points from {INPUT_PLY}")

    x = arr["x"].astype(np.float32)
    y = arr["y"].astype(np.float32)
    z = arr["z"].astype(np.float32)

    floor_mask = z < 0.20
    wall_mask = (z >= 0.20) & (z <= 2.75)
    ceil_mask = z > 2.75

    layers = [
        ("session1_floor.ply", floor_mask),
        ("session1_walls.ply", wall_mask),
        ("session1_ceiling.ply", ceil_mask),
    ]
    for fname, mask in layers:
        out_p = os.path.join(OUT_DIR, fname)
        sub = arr[mask]
        write_ply_binary_le(out_p, sub, props)
        mb = os.path.getsize(out_p) / (1024 * 1024)
        print(f"Wrote {out_p}: {len(sub):,} points ({mb:.2f} MB)")

    obj_path = os.path.join(OUT_DIR, "session1_building.obj")
    mtl_path = os.path.join(OUT_DIR, "session1_building.mtl")
    stats = build_architectural_obj(x, y, z, obj_path, mtl_path, PREVIEW_IMG)
    obj_mb = os.path.getsize(obj_path) / (1024 * 1024)
    print(f"Wrote {obj_path} ({obj_mb:.2f} MB): {stats}")
    print(f"Rendered mesh preview: {PREVIEW_IMG}")


if __name__ == "__main__":
    main()
