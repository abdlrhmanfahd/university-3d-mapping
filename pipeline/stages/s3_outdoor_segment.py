"""Stage 3: Terrain-Aware Outdoor Segmentation (Road, Sidewalks, Dynamic Clearing, Buildings, Vegetation)."""

import json
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree
from pipeline.io_utils import load_ply, load_trajectory_csv, save_ply


def build_ground_dtm(xyz, cell=1.0, percentile=5.0, smooth_sigma=1.4):
    """Build smooth continuous 2D Digital Terrain Model (DTM) rejecting building/tree bases."""
    xmin = float(xyz[:, 0].min()) - cell
    ymin = float(xyz[:, 1].min()) - cell
    xmax = float(xyz[:, 0].max()) + cell
    ymax = float(xyz[:, 1].max()) + cell

    gw = int(np.ceil((xmax - xmin) / cell)) + 1
    gh = int(np.ceil((ymax - ymin) / cell)) + 1

    gx = np.clip(((xyz[:, 0] - xmin) / cell).astype(np.int32), 0, gw - 1)
    gy = np.clip(((xyz[:, 1] - ymin) / cell).astype(np.int32), 0, gh - 1)

    flat_idx = gy * gw + gx
    order = np.argsort(flat_idx)
    sorted_idx = flat_idx[order]
    sorted_z = xyz[order, 2]

    uniq_cells, starts, counts = np.unique(sorted_idx, return_index=True, return_counts=True)
    dtm = np.full((gh, gw), np.nan, dtype=np.float32)

    for c_id, st, cnt in zip(uniq_cells, starts, counts):
        cy, cx = divmod(int(c_id), gw)
        dtm[cy, cx] = np.percentile(sorted_z[st : st + cnt], percentile)

    valid = ~np.isnan(dtm)
    if not np.any(valid):
        raise RuntimeError("No valid points to build ground DTM.")

    # Reject non-ground cells (building roofs/walls, vehicles, dense shrubs) whose min exceeds local 11m terrain minimum
    # Robust two-sided test against a local *median* ground (not the minimum): a pure local-minimum rule is
    # dragged down by below-ground multipath / glass-reflection returns (seen as -10 m "pits" near the bridge).
    filled0 = np.where(valid, dtm, np.nan)
    med_ref = ndimage.generic_filter(np.where(valid, dtm, np.nan), np.nanmedian, size=15, mode="nearest")
    med_ref = np.where(np.isnan(med_ref), np.nanmedian(filled0), med_ref)
    large_val = np.where(valid & (dtm > med_ref - 0.8), dtm, 1e6)
    local_min = ndimage.minimum_filter(large_val, size=11, mode="nearest")
    ground_valid = valid & ((dtm - local_min) <= 0.55) & (dtm > med_ref - 0.8)
    if np.sum(ground_valid) < 10:
        ground_valid = valid

    # Interpolate empty/building cells smoothly from verified ground cells only
    _, nearest_idx = ndimage.distance_transform_edt(~ground_valid, return_indices=True)
    dtm_filled = dtm[nearest_idx[0], nearest_idx[1]]

    # Median + Gaussian smooth follows real sloped campus roads while ignoring curbs/bumps
    dtm_med = ndimage.median_filter(dtm_filled, size=5)
    dtm_smooth = ndimage.gaussian_filter(dtm_med.astype(np.float64), sigma=smooth_sigma).astype(np.float32)
    return dtm_smooth, xmin, ymin, cell


def lookup_dtm(xy, dtm, xmin, ymin, cell):
    gh, gw = dtm.shape
    fx = np.clip((xy[:, 0] - xmin) / cell, 0.0, gw - 1.001)
    fy = np.clip((xy[:, 1] - ymin) / cell, 0.0, gh - 1.001)
    ix = np.floor(fx).astype(np.int32)
    iy = np.floor(fy).astype(np.int32)
    dx = fx - ix
    dy = fy - iy
    z00 = dtm[iy, ix]
    z10 = dtm[iy, ix + 1]
    z01 = dtm[iy + 1, ix]
    z11 = dtm[iy + 1, ix + 1]
    return (z00 * (1 - dx) * (1 - dy) + z10 * dx * (1 - dy) + z01 * (1 - dx) * dy + z11 * dx * dy).astype(np.float32)


def render_segmentation_preview(out_png, xyz, labels, traj_xy=None):
    """Render clean dark-theme top-down BEV classification image with color legend."""
    W, H = 1400, 1000
    img = Image.new("RGB", (W, H), (14, 18, 24))
    draw = ImageDraw.Draw(img)

    xmin, xmax = float(xyz[:, 0].min()) - 2.0, float(xyz[:, 0].max()) + 2.0
    ymin, ymax = float(xyz[:, 1].min()) - 2.0, float(xyz[:, 1].max()) + 2.0
    pad = 50
    scale = min((W - 2 * pad) / max(xmax - xmin, 1.0), (H - 2 * pad - 50) / max(ymax - ymin, 1.0))
    ox = (W - (xmax - xmin) * scale) * 0.5
    oy = (H - 40 - (ymax - ymin) * scale) * 0.5 + 40

    def w2p(x, y):
        return (ox + (x - xmin) * scale, H - (oy - 40 + (y - ymin) * scale))

    # Draw order: ground_road(0) -> sidewalks(1) -> vegetation(3) -> buildings(2) -> dynamic(4)
    palette = {
        0: (78, 92, 110),     # Road / Ground (slate gray)
        1: (210, 195, 155),   # Sidewalks (warm sand)
        3: (65, 195, 105),    # Vegetation (emerald green)
        2: (230, 145, 70),    # Buildings (amber facade)
        4: (255, 75, 95),     # Dynamic removed (coral red)
    }

    step = max(1, len(xyz) // 250000)
    sub_xyz = xyz[::step]
    sub_lbl = labels[::step]

    for cls_id in (0, 1, 3, 2, 4):
        m = (sub_lbl == cls_id)
        if not np.any(m):
            continue
        col = palette[cls_id]
        us = np.clip((ox + (sub_xyz[m, 0] - xmin) * scale).astype(np.int32), 0, W - 1)
        vs = np.clip((H - (oy - 40 + (sub_xyz[m, 1] - ymin) * scale)).astype(np.int32), 0, H - 1)
        for u, v in zip(us, vs):
            img.putpixel((int(u), int(v)), col)

    if traj_xy is not None and len(traj_xy) >= 2:
        pts = [w2p(float(x), float(y)) for x, y in traj_xy]
        draw.line(pts, fill=(80, 225, 255), width=3)

    # Top header & legend
    draw.rectangle([0, 0, W, 44], fill=(10, 13, 18))
    draw.text((16, 14), "Outdoor Semantic Segmentation (BEV)", fill=(235, 242, 250))
    legend = [("Road", palette[0]), ("Sidewalk", palette[1]), ("Buildings", palette[2]), ("Vegetation", palette[3]), ("Dynamic Removed", palette[4])]
    lx = 330
    for name, col in legend:
        draw.rectangle([lx, 14, lx + 16, 30], fill=col)
        draw.text((lx + 22, 14), name, fill=(220, 226, 235))
        lx += 165

    img.save(out_png)


def run_stage_3(clean_ply, trajectory_path, run_dir, cfg):
    """Segment outdoor cloud into ground_road, sidewalks, buildings, vegetation, and remove dynamic road clutter."""
    scfg = cfg.get("outdoor_segment", {})
    g_cell = float(scfg.get("ground_cell_size", 1.0))
    g_pct = float(scfg.get("ground_percentile", 5.0))
    g_sig = float(scfg.get("ground_smooth_sigma", 1.2))
    road_max = float(scfg.get("road_hag_max", 0.14))
    sw_max = float(scfg.get("sidewalk_hag_max", 0.45))
    bld_min_hag = float(scfg.get("building_min_hag", 2.2))
    b_cell = float(scfg.get("building_cell_size", 0.5))
    b_min_cells = int(scfg.get("building_min_area_cells", 16))
    clear_dyn = bool(scfg.get("filter_dynamic_corridor", True))
    clear_r = float(scfg.get("corridor_clear_radius", 1.8))

    xyz, intensity, rgb = load_ply(clean_ply)
    dtm, xmin, ymin, cell = build_ground_dtm(xyz, cell=g_cell, percentile=g_pct, smooth_sigma=g_sig)
    ground_z = lookup_dtm(xyz[:, :2], dtm, xmin, ymin, cell)
    hag = xyz[:, 2] - ground_z

    # Labels: 0=road, 1=sidewalk, 2=building, 3=vegetation, 4=dynamic
    labels = np.full(len(xyz), 3, dtype=np.int32)
    labels[hag <= road_max] = 0
    labels[(hag > road_max) & (hag <= sw_max)] = 1

    # Remove dynamic obstacles along driving corridor (cars, pedestrians, operator)
    traj_xy = None
    if trajectory_path and os.path.exists(trajectory_path):
        tr = load_trajectory_csv(trajectory_path)
        if len(tr["xyz"]) > 0:
            traj_xy = tr["xyz"][:, :2]
            if clear_dyn:
                tree = cKDTree(traj_xy)
                d_traj, _ = tree.query(xyz[:, :2], k=1, workers=-1)
                dyn_mask = (d_traj <= clear_r) & (hag > road_max) & (hag <= 3.5)
                labels[dyn_mask] = 4

    # Separate tall vertical structures (buildings) from trees/vegetation above sidewalk_hag_max
    cand = np.flatnonzero((labels == 3) & (hag > sw_max))
    if len(cand) > 0:
        b_xmin = float(xyz[:, 0].min()) - b_cell
        b_ymin = float(xyz[:, 1].min()) - b_cell
        bw = int(np.ceil((float(xyz[:, 0].max()) - b_xmin) / b_cell)) + 2
        bh = int(np.ceil((float(xyz[:, 1].max()) - b_ymin) / b_cell)) + 2

        gx = np.clip(((xyz[cand, 0] - b_xmin) / b_cell).astype(np.int32), 0, bw - 1)
        gy = np.clip(((xyz[cand, 1] - b_ymin) / b_cell).astype(np.int32), 0, bh - 1)

        max_hag_grid = np.zeros((bh, bw), dtype=np.float32)
        min_hag_grid = np.full((bh, bw), 1e6, dtype=np.float32)
        mid_cnt_grid = np.zeros((bh, bw), dtype=np.int32)
        cnt_grid = np.zeros((bh, bw), dtype=np.int32)
        np.maximum.at(max_hag_grid, (gy, gx), hag[cand])
        np.minimum.at(min_hag_grid, (gy, gx), hag[cand])
        np.add.at(cnt_grid, (gy, gx), 1)
        mid_wall = (hag[cand] >= 0.5) & (hag[cand] <= 2.4)
        np.add.at(mid_cnt_grid, (gy[mid_wall], gx[mid_wall]), 1)

        # True building facades have tall vertical walls touching lower levels (>= 0.5..2.4 m) over >= 14 perimeter cells.
        # Trees/palms have only 1-3 trunk cells near ground and a sparse overhang canopy, never a continuous wall footprint!
        wall_base = (max_hag_grid >= bld_min_hag) & (mid_cnt_grid >= 2)
        closed_walls = ndimage.binary_closing(wall_base, structure=np.ones((3, 3), dtype=bool))
        comp_lbl, n_comp = ndimage.label(closed_walls)
        bld_cells = np.zeros_like(wall_base)
        for cid in range(1, n_comp + 1):
            cmask = (comp_lbl == cid) & wall_base
            if int(np.sum(cmask)) >= max(14, b_min_cells):
                bld_cells |= (comp_lbl == cid)

        # Include upper roof/parapet cells directly aligned with building facade components (1 cell border max)
        bld_cells = ndimage.binary_dilation(bld_cells, iterations=1)
        is_bld = bld_cells[gy, gx]
        labels[cand[is_bld]] = 2

    # Save semantic PLY files and DTM
    names = {
        0: "ground_road",
        1: "sidewalks",
        2: "buildings",
        3: "vegetation",
        4: "dynamic_removed",
    }
    stats = {"total_points": int(len(xyz)), "ground_z_min": float(dtm.min()), "ground_z_max": float(dtm.max())}
    outputs = {}
    for cls_id, key in names.items():
        m = (labels == cls_id)
        cnt = int(np.sum(m))
        stats[f"{key}_points"] = cnt
        out_p = os.path.join(run_dir, f"{key}.ply")
        if cnt > 0:
            save_ply(out_p, xyz[m], rgb=(rgb[m] if rgb is not None else None), intensity=intensity[m])
        outputs[key] = out_p

    dtm_path = os.path.join(run_dir, "ground_dtm.npz")
    np.savez(dtm_path, dtm=dtm, xmin=xmin, ymin=ymin, cell=cell)
    outputs["ground_dtm"] = dtm_path

    preview_png = os.path.join(run_dir, "segmentation_preview.png")
    render_segmentation_preview(preview_png, xyz, labels, traj_xy=traj_xy)
    outputs["segmentation_preview"] = preview_png

    with open(os.path.join(run_dir, "segment_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"[Stage 3] Segmented: road={stats['ground_road_points']:,}, "
        f"sidewalk={stats['sidewalks_points']:,}, buildings={stats['buildings_points']:,}, "
        f"veg={stats['vegetation_points']:,}, dynamic_removed={stats['dynamic_removed_points']:,}"
    )
    return outputs, stats
