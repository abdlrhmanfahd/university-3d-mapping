"""Stage 7: Generate Automated QA_REPORT.md Summary."""

import os


def _mb(path):
    if path and os.path.exists(path):
        return f"{os.path.getsize(path) / (1024 * 1024):.2f} MB"
    return "missing"


def run_stage_7(run_dir, run_name, mode, xform_meta, clean_pts, seg_stats, mesh_stats, xodr_stats, s6_outputs):
    qa_path = os.path.join(run_dir, "QA_REPORT.md")
    lines = [
        f"# QA Report — `{run_name}` (`{mode}`)",
        "",
        "## 1. Ingestion & Terrain Leveling",
        f"- **Input Points:** {xform_meta['input_points']:,}",
        f"- **Leveled Points:** {xform_meta['leveled_points']:,}",
        f"- **Clean Denoised Points:** {clean_pts:,}",
        f"- **Detected Ground Tilt:** {xform_meta['tilt_deg']:.2f}°",
        f"- **Ground Elevation Span:** `{seg_stats['ground_z_min']:.2f} m` .. `{seg_stats['ground_z_max']:.2f} m`",
        "",
        "## 2. Outdoor Semantic Segmentation",
        f"- **Road / Ground:** {seg_stats.get('ground_road_points', 0):,} pts",
        f"- **Sidewalks:** {seg_stats.get('sidewalks_points', 0):,} pts",
        f"- **Buildings:** {seg_stats.get('buildings_points', 0):,} pts",
        f"- **Vegetation / Palms:** {seg_stats.get('vegetation_points', 0):,} pts",
        f"- **Dynamic Corridor Obstacles Removed:** {seg_stats.get('dynamic_removed_points', 0):,} pts",
        "",
        "## 3. 3D Reconstruction & OpenDRIVE 1.4",
        f"- **Buildings Extruded:** {mesh_stats['buildings_extruded']}",
        f"- **Vegetation Proxies Placed:** {mesh_stats['trees_placed']}",
        f"- **Mesh Geometry:** {mesh_stats['vertices']:,} vertices, {mesh_stats['triangles']:,} triangles",
        f"- **OpenDRIVE Network:** {xodr_stats['roads']} linked road segments ({xodr_stats['total_length_m']:.1f} m)",
        "",
        "## 4. CARLA Export Artifacts",
        f"- **FBX:** `{os.path.basename(s6_outputs['fbx'])}` ({_mb(s6_outputs['fbx'])})" if s6_outputs.get("fbx") else "- **FBX:** skipped",
        f"- **CARLA Package ZIP:** `{os.path.basename(s6_outputs['carla_zip'])}` ({_mb(s6_outputs['carla_zip'])})",
        f"- **Manifest JSON:** `{os.path.basename(s6_outputs['package_json'])}`",
        "",
        "## 5. Visual Previews",
        "![Segmentation BEV](segmentation_preview.png)",
        "![Mesh Preview](mesh_preview.png)",
    ]
    if s6_outputs.get("qa_road"):
        lines.append("![Blender Street QA View](qa_road_view.png)")
    if s6_outputs.get("qa_overview"):
        lines.append("![Blender Campus Overview](qa_overview.png)")

    with open(qa_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[Stage 7] Wrote QA report -> {qa_path}")
    return qa_path
