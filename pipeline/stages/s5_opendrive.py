"""Stage 5: Automated OpenDRIVE 1.4 (.xodr) Generator with Real Slope & Multi-Lane Support."""

import math
import os
import xml.etree.ElementTree as ET
import numpy as np
from pipeline.io_utils import load_ply, load_trajectory_csv
from pipeline.stages.s3_outdoor_segment import lookup_dtm


def rdp_simplify(pts, eps):
    """Ramer-Douglas-Peucker 2D polyline simplification."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    ab_len = np.linalg.norm(ab)
    if ab_len < 1e-8:
        dists = np.linalg.norm(pts - a, axis=1)
    else:
        cross = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0]))
        dists = cross / ab_len
    idx = int(np.argmax(dists))
    if dists[idx] > eps:
        left = rdp_simplify(pts[: idx + 1], eps)
        right = rdp_simplify(pts[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def extract_centerline_from_ground(road_ply, step=2.0):
    """Fallback centerline extraction from road_ground point cloud if no trajectory CSV was given."""
    xyz, _, _ = load_ply(road_ply)
    if len(xyz) < 10:
        raise RuntimeError("Cannot auto-extract road centerline: ground_road.ply is empty.")
    # Slice along principal variance axis
    xy = xyz[:, :2].astype(np.float64)
    mean = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - mean, full_matrices=False)
    axis = vt[0]
    proj = (xy - mean) @ axis
    bins = np.arange(proj.min(), proj.max() + step, step)
    pts = []
    for i in range(len(bins) - 1):
        m = (proj >= bins[i]) & (proj < bins[i + 1])
        if np.sum(m) >= 5:
            pts.append(xyz[m].mean(axis=0))
    return np.array(pts, dtype=np.float64)


def make_road_xml(rid, name, p0, p1, z0, z1, pred_id, succ_id, lane_w, n_right, n_left):
    dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    length = max(math.hypot(dx, dy), 0.1)
    hdg = math.atan2(dy, dx)
    slope = (z1 - z0) / length

    links = []
    if pred_id is not None:
        links.append(f'      <predecessor elementType="road" elementId="{pred_id}" contactPoint="end"/>')
    if succ_id is not None:
        links.append(f'      <successor elementType="road" elementId="{succ_id}" contactPoint="start"/>')
    link_block = "    <link>\n" + "\n".join(links) + "\n    </link>" if links else "    <link/>"

    left_xml = ""
    if n_left > 0:
        left_lanes = []
        for lid in range(1, n_left + 1):
            mark = "solid" if lid == n_left else "broken"
            left_lanes.append(
                f'          <lane id="{lid}" type="driving" level="false">\n'
                f'            <link/>\n'
                f'            <width sOffset="0.0" a="{lane_w:.4f}" b="0.0" c="0.0" d="0.0"/>\n'
                f'            <roadMark sOffset="0.0" type="{mark}" weight="standard" color="standard" width="0.12" laneChange="both"/>\n'
                f'          </lane>'
            )
        left_xml = "        <left>\n" + "\n".join(left_lanes) + "\n        </left>\n"

    right_lanes = []
    for lid in range(1, max(1, n_right) + 1):
        mark = "solid" if lid == n_right else "broken"
        right_lanes.append(
            f'          <lane id="-{lid}" type="driving" level="false">\n'
            f'            <link/>\n'
            f'            <width sOffset="0.0" a="{lane_w:.4f}" b="0.0" c="0.0" d="0.0"/>\n'
            f'            <roadMark sOffset="0.0" type="{mark}" weight="standard" color="standard" width="0.12" laneChange="both"/>\n'
            f'          </lane>'
        )
    right_xml = "        <right>\n" + "\n".join(right_lanes) + "\n        </right>\n"

    center_mark = "broken" if (n_left > 0 and n_right > 0) else "none"
    # one-way carriageway: all lanes on the right of the reference line, so shift the reference line left by half
    # the carriageway width to keep the lanes centred on the modelled asphalt
    lane_offset = (lane_w * n_right * 0.5) if n_left == 0 else 0.0

    return f"""  <road name="{name}" length="{length:.4f}" id="{rid}" junction="-1">
{link_block}
    <type s="0.0000" type="town"/>
    <planView>
      <geometry s="0.0000" x="{p0[0]:.4f}" y="{p0[1]:.4f}" hdg="{hdg:.8f}" length="{length:.4f}">
        <line/>
      </geometry>
    </planView>
    <elevationProfile>
      <elevation s="0.0000" a="{z0:.4f}" b="{slope:.6f}" c="0.0000" d="0.0000"/>
    </elevationProfile>
    <lateralProfile/>
    <lanes>
      <laneOffset s="0.0000" a="{lane_offset:.4f}" b="0.0000" c="0.0000" d="0.0000"/>
      <laneSection s="0.0000">
{left_xml}        <center>
          <lane id="0" type="none" level="false">
            <roadMark sOffset="0.0" type="{center_mark}" weight="standard" color="yellow" width="0.12" laneChange="both"/>
          </lane>
        </center>
{right_xml}      </laneSection>
    </lanes>
  </road>""", length


def _segments_xml(raw_xy, layout_cl, seg_outputs, run_name, geo, tag, first_id, n_right, n_left, lane_w, min_seg, max_err):
    """Simplify one centre-line into linked straight OpenDRIVE roads (Y flipped for CARLA/UE4)."""
    # Flip Y to match CARLA/UE4 left-handed OpenDRIVE frame (-Y in FBX export)
    carla_xy = np.column_stack([raw_xy[:, 0], -raw_xy[:, 1]])
    simp = rdp_simplify(carla_xy, max_err)

    # Filter out segments shorter than min_seg (except final anchor)
    nodes = [simp[0]]
    for pt in simp[1:-1]:
        if math.hypot(pt[0] - nodes[-1][0], pt[1] - nodes[-1][1]) >= min_seg:
            nodes.append(pt)
    if math.hypot(simp[-1][0] - nodes[-1][0], simp[-1][1] - nodes[-1][1]) >= min_seg or len(nodes) == 1:
        nodes.append(simp[-1])
    else:
        nodes[-1] = simp[-1]
    nodes = np.array(nodes, dtype=np.float64)

    # Look up real terrain elevation in original (+Y) world frame
    orig_nodes = np.column_stack([nodes[:, 0], -nodes[:, 1]]).astype(np.float32)
    if layout_cl is not None:
        dd = np.linalg.norm(layout_cl[None, :, :2] - orig_nodes[:, None, :], axis=2)
        node_zs = layout_cl[np.argmin(dd, axis=1), 2]
    else:
        dtm_data = np.load(seg_outputs["ground_dtm"])
        dtm = dtm_data["dtm"]
        xmin_d, ymin_d, cell_d = float(dtm_data["xmin"]), float(dtm_data["ymin"]), float(dtm_data["cell"])
        node_zs = lookup_dtm(orig_nodes, dtm, xmin_d, ymin_d, cell_d)

    roads_xml = []
    total_len = 0.0
    n_seg = len(nodes) - 1
    for i in range(n_seg):
        rid = first_id + i
        pred_id = rid - 1 if i > 0 else None
        succ_id = rid + 1 if i < n_seg - 1 else None
        from xml.sax.saxutils import quoteattr
        base_name = (geo or {}).get("road_name_en") or run_name
        r_xml, seg_len = make_road_xml(
            rid, quoteattr(f"{base_name}{tag} Seg{i + 1}")[1:-1],
            nodes[i], nodes[i + 1],
            float(node_zs[i]), float(node_zs[i + 1]),
            pred_id, succ_id, lane_w, n_right, n_left,
        )
        roads_xml.append(r_xml)
        total_len += seg_len
    return roads_xml, total_len, nodes


def run_stage_5(trajectory_leveled_csv, seg_outputs, run_dir, run_name, cfg, layout_json=None):
    """Generate validated OpenDRIVE 1.4 (.xodr) with UE4 Y-flip matching CARLA FBX coordinates."""
    ocfg = cfg.get("opendrive", {})
    lane_w = float(ocfg.get("lane_width", 3.5))
    n_right = int(ocfg.get("num_lanes_right", 1))
    n_left = int(ocfg.get("num_lanes_left", 1))
    min_seg = float(ocfg.get("min_segment_length", 4.0))
    max_err = float(ocfg.get("simplify_max_error", 0.45))

    layout_cl = None
    geo = None
    lay = {}
    if layout_json and os.path.exists(layout_json):
        # Game mode: the modelled road centre-line (smoothed, U-turn-free, with measured heights) and its
        # measured width drive the lanes, so CARLA's waypoints sit exactly on the modelled asphalt.
        import json as _json
        with open(layout_json, "r", encoding="utf-8") as f:
            lay = _json.load(f)
        layout_cl = np.asarray(lay["road"]["centerline"], dtype=np.float64)
        geo = lay.get("geo")
        lanes = max(1, n_right) + max(1, n_left)
        lane_w = round(float(lay["road"]["mean_width_m"]) / lanes, 2)
        raw_xy = layout_cl[:, :2]
    elif trajectory_leveled_csv and os.path.exists(trajectory_leveled_csv):
        tr = load_trajectory_csv(trajectory_leveled_csv)
        raw_xy = tr["xyz"][:, :2]
    else:
        print("[Stage 5] No trajectory CSV provided -> auto-extracting centerline from ground_road.ply")
        raw_xyz = extract_centerline_from_ground(seg_outputs["ground_road"], step=float(ocfg.get("centerline_step", 2.0)))
        raw_xy = raw_xyz[:, :2]

    roads_xml = []
    total_len = 0.0
    oneway = bool(lay.get("road", {}).get("oneway")) if layout_cl is not None else False
    if oneway:
        n_r_main, n_l_main = int(lay["road"].get("lanes", 2)), 0
        lane_w = round(float(lay["road"]["mean_width_m"]) / n_r_main, 2)
    else:
        n_r_main, n_l_main = n_right, n_left
    road_specs = [(raw_xy, layout_cl, n_r_main, n_l_main, lane_w, "")]
    if layout_cl is not None:
        for k, rx in enumerate(lay.get("roads_extra", [])):
            xcl = np.asarray(rx["centerline"], dtype=np.float64)
            nl = int(rx.get("lanes", 2))
            road_specs.append((xcl[:, :2], xcl, nl, 0, round(float(rx["mean_width_m"]) / nl, 2), f" Opp{k + 1}"))
    next_id = 1
    for raw_xy_k, zcl_k, n_r, n_l, lw_k, tag in road_specs:
        xml_k, len_k, nodes = _segments_xml(raw_xy_k, zcl_k, seg_outputs, run_name, geo, tag, next_id, n_r, n_l, lw_k,
                                            min_seg, max_err)
        roads_xml += xml_k
        total_len += len_k
        next_id += len(xml_k)
        all_nodes = nodes if next_id == len(xml_k) + 1 else np.vstack([all_nodes, nodes])
    nodes = all_nodes

    north = float(nodes[:, 1].max() + 20.0)
    south = float(nodes[:, 1].min() - 20.0)
    east = float(nodes[:, 0].max() + 20.0)
    west = float(nodes[:, 0].min() - 20.0)

    xodr_path = os.path.join(run_dir, f"{run_name}.xodr")
    xml_str = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<OpenDRIVE>\n'
        f'  <header revMajor="1" revMinor="4" name="{run_name}" version="1.00" '
        f'north="{north:.2f}" south="{south:.2f}" east="{east:.2f}" west="{west:.2f}"'
        + (f'>\n    <geoReference><![CDATA[{geo["proj"]}]]></geoReference>\n  </header>\n' if geo else '/>\n')
        + "\n".join(roads_xml)
        + "\n</OpenDRIVE>\n"
    )
    with open(xodr_path, "w", encoding="utf-8") as f:
        f.write(xml_str)

    # Validate XML parse
    root = ET.parse(xodr_path).getroot()
    n_roads = len(root.findall("road"))
    print(f"[Stage 5] Generated & validated {xodr_path}: {n_roads} linked roads, total length {total_len:.1f} m")
    return xodr_path, {"roads": n_roads, "total_length_m": round(total_len, 2), "lane_width_m": lane_w}
