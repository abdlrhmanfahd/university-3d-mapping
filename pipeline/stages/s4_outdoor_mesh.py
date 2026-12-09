"""Stage 4: Architectural & Terrain Mesh Reconstruction (.OBJ) for Outdoor KAU -> CARLA."""

import json
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull
from matplotlib.path import Path
from pipeline.io_utils import load_ply
from pipeline.stages.s3_outdoor_segment import lookup_dtm


class ObjMeshBuilder:
    """Clean multi-group OBJ + UV writer (1 unit = 1 meter, +Z up)."""

    def __init__(self):
        self.verts = []
        self.uvs = []
        self.groups = {}  # group_name -> list of face tuples ((v1,vt1), ...)

    def add_quad(self, group, p0, p1, p2, p3, u0, v0, u1, v1):
        base_v = len(self.verts) + 1
        base_t = len(self.uvs) + 1
        self.verts.extend([p0, p1, p2, p3])
        self.uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
        g = self.groups.setdefault(group, [])
        g.append(((base_v, base_t), (base_v + 1, base_t + 1), (base_v + 2, base_t + 2)))
        g.append(((base_v, base_t), (base_v + 2, base_t + 2), (base_v + 3, base_t + 3)))

    def add_box(self, group, xmin, ymin, zmin, xmax, ymax, zmax, uv_scale=4.0, include_bottom=False):
        dx = max(xmax - xmin, 0.01)
        dy = max(ymax - ymin, 0.01)
        dz = max(zmax - zmin, 0.01)
        # Top
        self.add_quad(
            group,
            (xmin, ymin, zmax), (xmax, ymin, zmax), (xmax, ymax, zmax), (xmin, ymax, zmax),
            0.0, 0.0, dx / uv_scale, dy / uv_scale,
        )
        if include_bottom:
            self.add_quad(
                group,
                (xmin, ymax, zmin), (xmax, ymax, zmin), (xmax, ymin, zmin), (xmin, ymin, zmin),
                0.0, 0.0, dx / uv_scale, dy / uv_scale,
            )
        # 4 outward vertical faces
        self.add_quad(group, (xmin, ymin, zmin), (xmax, ymin, zmin), (xmax, ymin, zmax), (xmin, ymin, zmax), 0.0, 0.0, dx / uv_scale, dz / uv_scale)
        self.add_quad(group, (xmax, ymin, zmin), (xmax, ymax, zmin), (xmax, ymax, zmax), (xmax, ymin, zmax), 0.0, 0.0, dy / uv_scale, dz / uv_scale)
        self.add_quad(group, (xmax, ymax, zmin), (xmin, ymax, zmin), (xmin, ymax, zmax), (xmax, ymax, zmax), 0.0, 0.0, dx / uv_scale, dz / uv_scale)
        self.add_quad(group, (xmin, ymax, zmin), (xmin, ymin, zmin), (xmin, ymin, zmax), (xmin, ymax, zmax), 0.0, 0.0, dy / uv_scale, dz / uv_scale)

    def add_cylinder(self, group, cx, cy, z0, z1, radius, sides=8):
        angs = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        for k in range(sides):
            a0, a1 = angs[k], angs[(k + 1) % sides]
            x0, y0 = cx + radius * np.cos(a0), cy + radius * np.sin(a0)
            x1, y1 = cx + radius * np.cos(a1), cy + radius * np.sin(a1)
            self.add_quad(group, (x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1), 0.0, 0.0, 1.0, (z1 - z0) / 2.0)

    def add_canopy_dome(self, group, cx, cy, z_base, z_top, radius, sides=10):
        z_mid = z_base + 0.45 * (z_top - z_base)
        angs = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        for k in range(sides):
            a0, a1 = angs[k], angs[(k + 1) % sides]
            x0, y0 = cx + radius * np.cos(a0), cy + radius * np.sin(a0)
            x1, y1 = cx + radius * np.cos(a1), cy + radius * np.sin(a1)
            xt0, yt0 = cx + 0.35 * radius * np.cos(a0), cy + 0.35 * radius * np.sin(a0)
            xt1, yt1 = cx + 0.35 * radius * np.cos(a1), cy + 0.35 * radius * np.sin(a1)
            # lower skirt & upper crown
            self.add_quad(group, (cx, cy, z_base), (cx, cy, z_base), (x1, y1, z_mid), (x0, y0, z_mid), 0.0, 0.0, 1.0, 1.0)
            self.add_quad(group, (x0, y0, z_mid), (x1, y1, z_mid), (xt1, yt1, z_top), (xt0, yt0, z_top), 0.0, 0.0, 1.0, 1.0)

    def write(self, obj_path, mtl_path):
        with open(mtl_path, "w", encoding="utf-8") as mf:
            mf.write("# Auto-generated Outdoor Material Library\n")
            for gname, col in [
                ("Road_Ground", (0.18, 0.19, 0.21)),
                ("Sidewalks", (0.72, 0.68, 0.60)),
                ("Buildings", (0.78, 0.72, 0.62)),
                ("Building_Roofs", (0.58, 0.56, 0.54)),
                ("Vegetation_Trunks", (0.32, 0.22, 0.14)),
                ("Vegetation_Canopy", (0.18, 0.45, 0.20)),
            ]:
                mf.write(f"newmtl {gname}_Mat\nKd {col[0]:.3f} {col[1]:.3f} {col[2]:.3f}\nKa 0.1 0.1 0.1\nd 1.0\n\n")

        total_tris = 0
        with open(obj_path, "w", encoding="utf-8") as f:
            f.write(f"mtllib {os.path.basename(mtl_path)}\n")
            for x, y, z in self.verts:
                f.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
            for u, v in self.uvs:
                f.write(f"vt {u:.4f} {v:.4f}\n")
            for gname, faces in self.groups.items():
                if not faces:
                    continue
                f.write(f"o {gname}\ng {gname}\nusemtl {gname}_Mat\n")
                for a, b, c in faces:
                    f.write(f"f {a[0]}/{a[1]} {b[0]}/{b[1]} {c[0]}/{c[1]}\n")
                total_tris += len(faces)
        return len(self.verts), total_tris


def build_terrain_group(mb, dtm, xmin, ymin, cell, road_xy):
    """Build smooth continuous ground mesh covering road + buffer zones following actual DTM slope."""
    gh, gw = dtm.shape
    occ = np.zeros((gh - 1, gw - 1), dtype=bool)
    if len(road_xy) > 0:
        gx = np.clip(((road_xy[:, 0] - xmin) / cell).astype(np.int32), 0, gw - 2)
        gy = np.clip(((road_xy[:, 1] - ymin) / cell).astype(np.int32), 0, gh - 2)
        occ[gy, gx] = True
    # Expand ground buffer generously so buildings/sidewalks sit cleanly on terrain
    occ = ndimage.binary_dilation(occ, iterations=6)

    v_map = {}
    uv_scale = 4.0

    def get_vt(ix, iy):
        key = (ix, iy)
        if key not in v_map:
            x = xmin + ix * cell
            y = ymin + iy * cell
            z = float(dtm[iy, ix])
            mb.verts.append((x, y, z))
            mb.uvs.append((x / uv_scale, y / uv_scale))
            v_map[key] = (len(mb.verts), len(mb.uvs))
        return v_map[key]

    g = mb.groups.setdefault("Road_Ground", [])
    ys, xs = np.nonzero(occ)
    for iy, ix in zip(ys, xs):
        p00 = get_vt(int(ix), int(iy))
        p10 = get_vt(int(ix + 1), int(iy))
        p11 = get_vt(int(ix + 1), int(iy + 1))
        p01 = get_vt(int(ix), int(iy + 1))
        g.append((p00, p10, p11))
        g.append((p00, p11, p01))


def build_buildings_and_sidewalks(mb, sw_ply, bld_ply, dtm, xmin, ymin, cell, cfg):
    """Extrude raised sidewalks and watertight arbitrary-footprint buildings from occupancy grids."""
    mcfg = cfg.get("outdoor_mesh", {})
    scfg = cfg.get("outdoor_segment", {})
    curb_h = float(mcfg.get("sidewalk_curb_height", 0.18))
    b_cell = float(scfg.get("building_cell_size", 0.5))
    b_min_cells = int(scfg.get("building_min_area_cells", 16))
    b_max_h = float(mcfg.get("building_max_height", 45.0))

    # 1. Sidewalks (1.0m clean curb blocks)
    if os.path.exists(sw_ply):
        sw_xyz, _, _ = load_ply(sw_ply)
        if len(sw_xyz) > 0:
            gh, gw = dtm.shape
            sw_occ = np.zeros((gh - 1, gw - 1), dtype=bool)
            gx = np.clip(((sw_xyz[:, 0] - xmin) / cell).astype(np.int32), 0, gw - 2)
            gy = np.clip(((sw_xyz[:, 1] - ymin) / cell).astype(np.int32), 0, gh - 2)
            sw_occ[gy, gx] = True
            sw_occ = ndimage.binary_closing(sw_occ, structure=np.ones((3, 3), dtype=bool))
            ys, xs = np.nonzero(sw_occ)
            for iy, ix in zip(ys, xs):
                x0, y0 = xmin + ix * cell, ymin + iy * cell
                z_base = float(dtm[iy, ix])
                # Top surface + exposed curb sides
                mb.add_quad("Sidewalks", (x0, y0, z_base + curb_h), (x0 + cell, y0, z_base + curb_h), (x0 + cell, y0 + cell, z_base + curb_h), (x0, y0 + cell, z_base + curb_h), x0 / 2.0, y0 / 2.0, (x0 + cell) / 2.0, (y0 + cell) / 2.0)
                if iy == 0 or not sw_occ[iy - 1, ix]:
                    mb.add_quad("Sidewalks", (x0, y0, z_base - 0.05), (x0 + cell, y0, z_base - 0.05), (x0 + cell, y0, z_base + curb_h), (x0, y0, z_base + curb_h), 0, 0, 1, 0.2)
                if iy == gh - 2 or not sw_occ[iy + 1, ix]:
                    mb.add_quad("Sidewalks", (x0 + cell, y0 + cell, z_base - 0.05), (x0, y0 + cell, z_base - 0.05), (x0, y0 + cell, z_base + curb_h), (x0 + cell, y0 + cell, z_base + curb_h), 0, 0, 1, 0.2)
                if ix == 0 or not sw_occ[iy, ix - 1]:
                    mb.add_quad("Sidewalks", (x0, y0 + cell, z_base - 0.05), (x0, y0, z_base - 0.05), (x0, y0, z_base + curb_h), (x0, y0 + cell, z_base + curb_h), 0, 0, 1, 0.2)
                if ix == gw - 2 or not sw_occ[iy, ix + 1]:
                    mb.add_quad("Sidewalks", (x0 + cell, y0, z_base - 0.05), (x0 + cell, y0 + cell, z_base - 0.05), (x0 + cell, y0 + cell, z_base + curb_h), (x0 + cell, y0, z_base + curb_h), 0, 0, 1, 0.2)

    # 2. Buildings (watertight exterior shell per connected component on 0.5m grid)
    bld_count = 0
    bld_boxes = []
    if os.path.exists(bld_ply):
        b_xyz, _, _ = load_ply(bld_ply)
        if len(b_xyz) > 0:
            bx0 = float(b_xyz[:, 0].min()) - b_cell * 2
            by0 = float(b_xyz[:, 1].min()) - b_cell * 2
            bw = int(np.ceil((float(b_xyz[:, 0].max()) - bx0) / b_cell)) + 3
            bh = int(np.ceil((float(b_xyz[:, 1].max()) - by0) / b_cell)) + 3

            occ = np.zeros((bh, bw), dtype=bool)
            z_max_g = np.full((bh, bw), -1e6, dtype=np.float32)
            gx = np.clip(((b_xyz[:, 0] - bx0) / b_cell).astype(np.int32), 1, bw - 2)
            gy = np.clip(((b_xyz[:, 1] - by0) / b_cell).astype(np.int32), 1, bh - 2)
            occ[gy, gx] = True
            np.maximum.at(z_max_g, (gy, gx), b_xyz[:, 2])

            # Fill interior holes AND close partially-scanned street-facing buildings (typical of single-pass LiDAR)
            occ_closed = ndimage.binary_closing(occ, structure=np.ones((5, 5), dtype=bool), iterations=2)
            occ_solid = ndimage.binary_fill_holes(occ_closed)
            comp, n_comp = ndimage.label(occ_solid)

            for cid in range(1, n_comp + 1):
                cmask = (comp == cid)
                raw_pts = int(np.sum(cmask & occ))
                if int(np.sum(cmask)) < b_min_cells:
                    continue
                ys, xs = np.nonzero(cmask)
                # If LiDAR only scanned 2-3 sides (open back -> binary_fill_holes stayed hollow), close via 2D ConvexHull
                if len(ys) < 2.0 * raw_pts and len(ys) >= 6:
                    pts_2d = np.column_stack([xs, ys]).astype(np.float64)
                    try:
                        hull = ConvexHull(pts_2d)
                        hpath = Path(pts_2d[hull.vertices])
                        gy0, gy1 = int(ys.min()), int(ys.max())
                        gx0, gx1 = int(xs.min()), int(xs.max())
                        gx_g, gy_g = np.meshgrid(np.arange(gx0, gx1 + 1), np.arange(gy0, gy1 + 1))
                        grid_pts = np.column_stack([gx_g.ravel(), gy_g.ravel()])
                        inside = hpath.contains_points(grid_pts, radius=0.5).reshape(gx_g.shape)
                        cmask[gy0 : gy1 + 1, gx0 : gx1 + 1] |= inside
                        ys, xs = np.nonzero(cmask)
                    except Exception:
                        pass
                bld_count += 1
                c_pts_mask = cmask & occ
                z_vals = z_max_g[c_pts_mask]
                cx_arr = bx0 + (xs + 0.5) * b_cell
                cy_arr = by0 + (ys + 0.5) * b_cell
                g_zs = lookup_dtm(np.column_stack([cx_arr, cy_arr]), dtm, xmin, ymin, cell)
                z_floor = float(g_zs.min()) - 0.5
                z_roof = float(np.percentile(z_vals, 95)) if len(z_vals) > 0 else (z_floor + 8.0)
                z_roof = max(z_floor + 3.0, min(z_roof, z_floor + b_max_h))

                bld_boxes.append({
                    "id": bld_count,
                    "xmin": float(bx0 + xs.min() * b_cell),
                    "xmax": float(bx0 + (xs.max() + 1) * b_cell),
                    "ymin": float(by0 + ys.min() * b_cell),
                    "ymax": float(by0 + (ys.max() + 1) * b_cell),
                    "height_m": round(z_roof - float(g_zs.mean()), 2),
                })

                for iy, ix in zip(ys, xs):
                    x0, y0 = bx0 + ix * b_cell, by0 + iy * b_cell
                    x1, y1 = x0 + b_cell, y0 + b_cell
                    mb.add_quad("Building_Roofs", (x0, y0, z_roof), (x1, y0, z_roof), (x1, y1, z_roof), (x0, y1, z_roof), x0 / 4.0, y0 / 4.0, x1 / 4.0, y1 / 4.0)
                    if not cmask[iy - 1, ix]:
                        mb.add_quad("Buildings", (x0, y0, z_floor), (x1, y0, z_floor), (x1, y0, z_roof), (x0, y0, z_roof), x0 / 4.0, z_floor / 4.0, x1 / 4.0, z_roof / 4.0)
                    if not cmask[iy + 1, ix]:
                        mb.add_quad("Buildings", (x1, y1, z_floor), (x0, y1, z_floor), (x0, y1, z_roof), (x1, y1, z_roof), x0 / 4.0, z_floor / 4.0, x1 / 4.0, z_roof / 4.0)
                    if not cmask[iy, ix - 1]:
                        mb.add_quad("Buildings", (x0, y1, z_floor), (x0, y0, z_floor), (x0, y0, z_roof), (x0, y1, z_roof), y0 / 4.0, z_floor / 4.0, y1 / 4.0, z_roof / 4.0)
                    if not cmask[iy, ix + 1]:
                        mb.add_quad("Buildings", (x1, y0, z_floor), (x1, y1, z_floor), (x1, y1, z_roof), (x1, y0, z_roof), y0 / 4.0, z_floor / 4.0, y1 / 4.0, z_roof / 4.0)

    return bld_count, bld_boxes


def build_vegetation_proxies(mb, veg_ply, dtm, xmin, ymin, cell, min_pts=25):
    """Place clean palm/tree geometry at detected vegetation cluster centroids."""
    if not os.path.exists(veg_ply):
        return 0
    v_xyz, _, _ = load_ply(veg_ply)
    if len(v_xyz) == 0:
        return 0

    vc = 1.4
    vx0, vy0 = float(v_xyz[:, 0].min()) - vc, float(v_xyz[:, 1].min()) - vc
    vw = int(np.ceil((float(v_xyz[:, 0].max()) - vx0) / vc)) + 2
    vh = int(np.ceil((float(v_xyz[:, 1].max()) - vy0) / vc)) + 2
    occ = np.zeros((vh, vw), dtype=bool)
    cnt = np.zeros((vh, vw), dtype=np.int32)
    zmax = np.full((vh, vw), -1e6, dtype=np.float32)

    gx = np.clip(((v_xyz[:, 0] - vx0) / vc).astype(np.int32), 0, vw - 1)
    gy = np.clip(((v_xyz[:, 1] - vy0) / vc).astype(np.int32), 0, vh - 1)
    np.add.at(cnt, (gy, gx), 1)
    np.maximum.at(zmax, (gy, gx), v_xyz[:, 2])
    occ = cnt >= 3
    comp, n_comp = ndimage.label(ndimage.binary_dilation(occ, iterations=1))

    trees = 0
    for cid in range(1, n_comp + 1):
        cm = (comp == cid) & occ
        if int(cnt[cm].sum()) < min_pts:
            continue
        ys, xs = np.nonzero(cm)
        cx = float((vx0 + (xs + 0.5) * vc).mean())
        cy = float((vy0 + (ys + 0.5) * vc).mean())
        gz = float(lookup_dtm(np.array([[cx, cy]], dtype=np.float32), dtm, xmin, ymin, cell)[0])
        zt = float(zmax[cm].max())
        h = max(2.5, min(14.0, zt - gz))
        rad = max(1.1, min(3.2, 0.5 * vc * np.sqrt(len(xs))))
        trunk_top = gz + h * 0.58
        mb.add_cylinder("Vegetation_Trunks", cx, cy, gz - 0.1, trunk_top, radius=0.18, sides=8)
        mb.add_canopy_dome("Vegetation_Canopy", cx, cy, gz + h * 0.48, gz + h, radius=rad, sides=10)
        trees += 1
    return trees


def render_mesh_preview(out_png, road_xy, bld_boxes, traj_xy=None):
    W, H = 1200, 900
    img = Image.new("RGB", (W, H), (14, 18, 24))
    draw = ImageDraw.Draw(img)
    all_x = list(road_xy[:, 0]) if len(road_xy) > 0 else [0.0]
    all_y = list(road_xy[:, 1]) if len(road_xy) > 0 else [0.0]
    for b in bld_boxes:
        all_x.extend([b["xmin"], b["xmax"]])
        all_y.extend([b["ymin"], b["ymax"]])
    xmin, xmax = min(all_x) - 4.0, max(all_x) + 4.0
    ymin, ymax = min(all_y) - 4.0, max(all_y) + 4.0
    pad = 45
    scale = min((W - 2 * pad) / max(xmax - xmin, 1.0), (H - 2 * pad) / max(ymax - ymin, 1.0))
    ox = (W - (xmax - xmin) * scale) * 0.5
    oy = (H - (ymax - ymin) * scale) * 0.5

    def w2p(x, y):
        return (ox + (x - xmin) * scale, H - (oy + (y - ymin) * scale))

    for x, y in road_xy[::max(1, len(road_xy) // 120000)]:
        u, v = w2p(float(x), float(y))
        if 0 <= u < W and 0 <= v < H:
            img.putpixel((int(u), int(v)), (58, 70, 84))

    for b in bld_boxes:
        x0, y0 = w2p(b["xmin"], b["ymax"])
        x1, y1 = w2p(b["xmax"], b["ymin"])
        draw.rectangle([x0, y0, x1, y1], fill=(195, 130, 68), outline=(255, 195, 115), width=2)
        draw.text((x0 + 4, y0 + 4), f"B{b['id']} ({b['height_m']}m)", fill=(255, 255, 255))

    if traj_xy is not None and len(traj_xy) >= 2:
        draw.line([w2p(float(x), float(y)) for x, y in traj_xy], fill=(80, 230, 255), width=3)

    img.save(out_png)


def run_stage_4(seg_outputs, run_dir, cfg):
    """Build watertight outdoor_scene.obj + .mtl from segmented layers and DTM."""
    dtm_data = np.load(seg_outputs["ground_dtm"])
    dtm = dtm_data["dtm"]
    xmin, ymin, cell = float(dtm_data["xmin"]), float(dtm_data["ymin"]), float(dtm_data["cell"])

    road_ply = seg_outputs["ground_road"]
    road_xyz, _, _ = load_ply(road_ply) if os.path.exists(road_ply) else (np.zeros((0, 3)), None, None)

    sw_xyz = np.zeros((0, 3))
    if os.path.exists(seg_outputs["sidewalks"]):
        sw_xyz, _, _ = load_ply(seg_outputs["sidewalks"])
    ground_union_xy = np.vstack([road_xyz[:, :2], sw_xyz[:, :2]]) if len(sw_xyz) > 0 else road_xyz[:, :2]

    mb = ObjMeshBuilder()
    build_terrain_group(mb, dtm, xmin, ymin, cell, ground_union_xy)
    bld_count, bld_boxes = build_buildings_and_sidewalks(
        mb, seg_outputs["sidewalks"], seg_outputs["buildings"], dtm, xmin, ymin, cell, cfg
    )

    trees = 0
    if cfg.get("outdoor_mesh", {}).get("generate_vegetation_proxies", True):
        trees = build_vegetation_proxies(
            mb,
            seg_outputs["vegetation"],
            dtm, xmin, ymin, cell,
            min_pts=int(cfg.get("outdoor_segment", {}).get("vegetation_min_points", 25)),
        )

    obj_path = os.path.join(run_dir, "outdoor_scene.obj")
    mtl_path = os.path.join(run_dir, "outdoor_scene.mtl")
    n_verts, n_tris = mb.write(obj_path, mtl_path)

    mesh_prev = os.path.join(run_dir, "mesh_preview.png")
    render_mesh_preview(mesh_prev, ground_union_xy, bld_boxes)

    stats = {
        "vertices": n_verts,
        "triangles": n_tris,
        "buildings_extruded": bld_count,
        "trees_placed": trees,
        "building_boxes": bld_boxes,
    }
    with open(os.path.join(run_dir, "mesh_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"[Stage 4] Built {obj_path}: {n_verts:,} verts, {n_tris:,} tris | {bld_count} buildings, {trees} trees.")
    return obj_path, mtl_path, mesh_prev, stats
