"""Headless Blender Script: Outdoor PBR Scene Assembly, QA Renders & CARLA FBX Export."""

import argparse
import csv
import math
import os
import sys
import bpy
from mathutils import Vector


def make_pbr_tex(name, img_path, rough_path=None, rough_val=0.7):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nodes.new("ShaderNodeTexCoord")
    alb = nodes.new("ShaderNodeTexImage")
    im = bpy.data.images.load(img_path, check_existing=True)
    im.colorspace_settings.name = "sRGB"
    alb.image = im
    links.new(tc.outputs["UV"], alb.inputs["Vector"])
    links.new(alb.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_path and os.path.exists(rough_path):
        rm = nodes.new("ShaderNodeTexImage")
        rim = bpy.data.images.load(rough_path, check_existing=True)
        rim.colorspace_settings.name = "Non-Color"
        rm.image = rim
        links.new(tc.outputs["UV"], rm.inputs["Vector"])
        links.new(rm.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = rough_val
    return mat


def make_solid_pbr(name, rgba, rough=0.75):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    return mat


def enable_cycles_best_device(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type != "CPU"]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type != "CPU")
                scene.cycles.device = "GPU"
                print("Blender Cycles using GPU:", backend)
                return
        except Exception:
            pass
    scene.cycles.device = "CPU"
    print("Blender Cycles using CPU")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj", required=True)
    ap.add_argument("--tex-dir", required=True)
    ap.add_argument("--blend-out", required=True)
    ap.add_argument("--fbx-out", required=True)
    ap.add_argument("--traj", default="")
    ap.add_argument("--qa-road", required=True)
    ap.add_argument("--qa-overview", required=True)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--render-qa", action="store_true")
    ap.add_argument("--sun-elev", type=float, default=58.0)
    ap.add_argument("--sun-azim", type=float, default=145.0)
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.wm.obj_import(filepath=args.obj, forward_axis="Y", up_axis="Z")

    mat_map = {
        "Road_Ground": make_pbr_tex("Road_Asphalt_Mat", os.path.join(args.tex_dir, "asphalt_albedo.png"), os.path.join(args.tex_dir, "asphalt_roughness.png")),
        "Sidewalks": make_pbr_tex("Sidewalk_Paver_Mat", os.path.join(args.tex_dir, "sidewalk_paver_albedo.png"), rough_val=0.78),
        "Buildings": make_pbr_tex("KAU_Sandstone_Mat", os.path.join(args.tex_dir, "kau_sandstone_wall_albedo.png"), rough_val=0.72),
        "Building_Roofs": make_pbr_tex("KAU_Roof_Mat", os.path.join(args.tex_dir, "kau_roof_albedo.png"), rough_val=0.85),
        "Vegetation_Trunks": make_solid_pbr("Trunk_Mat", (0.28, 0.18, 0.11, 1.0), rough=0.88),
        "Vegetation_Canopy": make_solid_pbr("Canopy_Mat", (0.14, 0.38, 0.16, 1.0), rough=0.72),
    }

    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for prefix, mat in mat_map.items():
            if obj.name.startswith(prefix):
                obj.data.materials.clear()
                obj.data.materials.append(mat)
                break

    # Jeddah Daylight Sky + Sun
    world = bpy.data.worlds.new("KAU_Sky")
    scene.world = world
    world.use_nodes = True
    wnodes = world.node_tree.nodes
    wlinks = world.node_tree.links
    wnodes.clear()
    wout = wnodes.new("ShaderNodeOutputWorld")
    wbg = wnodes.new("ShaderNodeBackground")
    wbg.inputs["Strength"].default_value = 0.6
    try:
        sky = wnodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(args.sun_elev)
        sky.sun_rotation = math.radians(args.sun_azim)
        sky.air_density = 1.2
        sky.dust_density = 1.4
        wlinks.new(sky.outputs["Color"], wbg.inputs["Color"])
    except Exception:
        wbg.inputs["Color"].default_value = (0.55, 0.72, 0.92, 1.0)
    wlinks.new(wbg.outputs["Background"], wout.inputs["Surface"])

    sun_d = bpy.data.lights.new("Jeddah_Sun", type="SUN")
    sun_d.energy = 3.5
    sun_d.angle = math.radians(1.2)
    sun_d.color = (1.0, 0.96, 0.90)
    sun_o = bpy.data.objects.new("Jeddah_Sun", sun_d)
    sun_o.rotation_euler = (math.radians(90.0 - args.sun_elev), 0.0, math.radians(args.sun_azim))
    scene.collection.objects.link(sun_o)

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.8

    bpy.ops.file.pack_all()

    if args.render_qa:
        enable_cycles_best_device(scene)
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
        scene.render.image_settings.file_format = "PNG"

        # Compute scene bounds for smart overview camera
        min_v = Vector((1e9, 1e9, 1e9))
        max_v = Vector((-1e9, -1e9, -1e9))
        for obj in bpy.data.objects:
            if obj.type == "MESH":
                for c in obj.bound_box:
                    wc = obj.matrix_world @ Vector(c)
                    min_v.x = min(min_v.x, wc.x); min_v.y = min(min_v.y, wc.y); min_v.z = min(min_v.z, wc.z)
                    max_v.x = max(max_v.x, wc.x); max_v.y = max(max_v.y, wc.y); max_v.z = max(max_v.z, wc.z)
        center = (min_v + max_v) * 0.5
        span = max(max_v.x - min_v.x, max_v.y - min_v.y, 20.0)

        # Street camera from early trajectory pose (or center)
        if args.traj and os.path.exists(args.traj):
            with open(args.traj, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            i0 = min(len(rows) - 1, max(0, int(len(rows) * 0.15)))
            i1 = min(len(rows) - 1, i0 + 8)
            p0 = Vector((float(rows[i0]["x"]), float(rows[i0]["y"]), float(rows[i0]["z"]) + 1.8))
            p1 = Vector((float(rows[i1]["x"]), float(rows[i1]["y"]), float(rows[i1]["z"]) + 1.5))
        else:
            p0 = Vector((min_v.x + 0.15 * (max_v.x - min_v.x), center.y, min_v.z + 2.0))
            p1 = Vector((center.x, center.y, min_v.z + 1.8))

        cd = bpy.data.cameras.new("QA_Cam")
        cd.lens = 24.0
        cd.clip_end = 500.0
        co = bpy.data.objects.new("QA_Cam", cd)
        scene.collection.objects.link(co)
        scene.camera = co

        co.location = p0
        co.rotation_euler = (p1 - p0).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = args.qa_road
        bpy.ops.render.render(write_still=True)

        ov_pos = Vector((center.x - 0.55 * span, center.y - 0.55 * span, max_v.z + 0.48 * span))
        co.location = ov_pos
        co.rotation_euler = (Vector((center.x, center.y, min_v.z + 2.0)) - ov_pos).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = args.qa_overview
        bpy.ops.render.render(write_still=True)

    bpy.ops.wm.save_as_mainfile(filepath=args.blend_out)
    bpy.ops.export_scene.fbx(
        filepath=args.fbx_out,
        use_selection=False,
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Y",
        axis_up="Z",
        mesh_smooth_type="FACE",
        path_mode="COPY",
        embed_textures=True,
    )
    print("BLENDER_STAGE6_OK")


if __name__ == "__main__":
    main()
