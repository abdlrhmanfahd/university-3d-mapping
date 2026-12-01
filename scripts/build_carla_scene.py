import argparse
import csv
import json
import os
import sys
import bpy
import numpy as np
from mathutils import Vector

OBJ_PATH = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\session1_building.obj"
TEX_DIR = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\textures"
SEM_OBJECTS_JSON = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\semantic\semantic_objects.json"
TRAJ_CSV = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\trajectory_leveled.csv"
BLEND_PATH = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\session1_carla.blend"
FBX_PATH = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\session1_carla.fbx"
RENDER_PATH = r"C:\Abdelrahman\Engineering and Projects\02 Engineering and Projects - Projects\Univesity3DMapping\docs\images\blender_corridor_render.png"
FIRE_RENDER_PATH = r"C:\Abdelrahman\Engineering and Projects\02 Engineering and Projects - Projects\Univesity3DMapping\docs\images\blender_fire_door_render.png"
GLASS_RENDER_PATH = r"C:\Abdelrahman\Engineering and Projects\02 Engineering and Projects - Projects\Univesity3DMapping\docs\images\blender_glass_doors_render.png"
LAB_SEM_RENDER_PATH = r"C:\Abdelrahman\Engineering and Projects\02 Engineering and Projects - Projects\Univesity3DMapping\docs\images\blender_lab_semantic_render.png"


def load_image(filename, colorspace="sRGB"):
    path = os.path.join(TEX_DIR, filename)
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def setup_material(mat_name, albedo_file, roughness_file=None, roughness_val=0.5, emission_file=None, emission_strength=0.0):
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-550, 0)

    alb_node = nodes.new("ShaderNodeTexImage")
    alb_node.location = (-250, 200)
    alb_node.image = load_image(albedo_file, "sRGB")
    links.new(tex_coord.outputs["UV"], alb_node.inputs["Vector"])
    links.new(alb_node.outputs["Color"], bsdf.inputs["Base Color"])

    if roughness_file:
        r_node = nodes.new("ShaderNodeTexImage")
        r_node.location = (-250, -80)
        r_node.image = load_image(roughness_file, "Non-Color")
        links.new(tex_coord.outputs["UV"], r_node.inputs["Vector"])
        links.new(r_node.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = roughness_val

    if emission_file and emission_strength > 0.0:
        e_node = nodes.new("ShaderNodeTexImage")
        e_node.location = (-250, -340)
        e_node.image = load_image(emission_file, "sRGB")
        links.new(tex_coord.outputs["UV"], e_node.inputs["Vector"])
        links.new(e_node.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    return mat


def add_area_light(name, loc, energy=200.0, size_x=0.6, size_y=1.6, rot_z=0.0):
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.color = (1.0, 0.96, 0.90)
    ldata.shape = "RECTANGLE"
    ldata.size = size_x
    ldata.size_y = size_y
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    lobj.location = loc
    lobj.rotation_euler = (0.0, 0.0, rot_z)
    bpy.context.scene.collection.objects.link(lobj)
    return lobj


def make_simple_mat(name, base_color, roughness=0.5, metallic=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metallic
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def link_to_collection(obj, coll):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)


def min_traj_dist_xy(traj_xy, px, py):
    if len(traj_xy) == 0:
        return 999.0
    d = np.hypot(traj_xy[:, 0] - px, traj_xy[:, 1] - py)
    return float(d.min())


def populate_semantic_furniture(scene):
    if not os.path.exists(SEM_OBJECTS_JSON):
        print(f"Skipping semantic furniture ({SEM_OBJECTS_JSON} not found).")
        return

    with open(SEM_OBJECTS_JSON, "r", encoding="utf-8") as f:
        sem_objs = json.load(f)

    traj_xy = np.empty((0, 2), dtype=np.float64)
    if os.path.exists(TRAJ_CSV):
        pts = []
        with open(TRAJ_CSV, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pts.append([float(row["x"]), float(row["y"])])
        if pts:
            traj_xy = np.array(pts, dtype=np.float64)

    coll = bpy.data.collections.new("SemanticFurniture")
    scene.collection.children.link(coll)

    bench_body_mat = make_simple_mat("Bench_Body_Mat", (0.76, 0.78, 0.80, 1.0), roughness=0.45)
    bench_top_mat = make_simple_mat("Bench_Top_Mat", (0.14, 0.15, 0.17, 1.0), roughness=0.30)
    chrome_mat = make_simple_mat("Chrome_Mat", (0.85, 0.87, 0.90, 1.0), roughness=0.15, metallic=0.95)
    stool_seat_mat = make_simple_mat("Stool_Seat_Mat", (0.58, 0.42, 0.32, 1.0), roughness=0.55)

    bench_count = 0
    stool_count = 0

    for obj in sem_objs:
        cname = obj.get("class_name")
        bmin = obj["min"]
        bmax = obj["max"]
        center = obj["center"]
        size = obj["size"]
        if bmin[2] > 1.5:
            continue

        if cname == "table" and size[0] >= 0.35 and size[1] >= 0.35:
            cx, cy = center[0], center[1]
            if min_traj_dist_xy(traj_xy, cx, cy) < 0.45:
                continue
            bench_count += 1
            dx = max(0.55, bmax[0] - bmin[0])
            dy = max(0.55, bmax[1] - bmin[1])

            # 1. Dark plinth (0.00 -> 0.12 m)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, 0.06))
            plinth = bpy.context.active_object
            plinth.name = f"Bench_{bench_count:02d}_Plinth"
            plinth.scale = (max(0.3, dx - 0.04), max(0.3, dy - 0.04), 0.12)
            bpy.ops.object.transform_apply(scale=True)
            plinth.data.materials.append(bench_top_mat)
            link_to_collection(plinth, coll)

            # 2. Light gray cabinet body (0.12 -> 0.86 m)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, 0.49))
            body = bpy.context.active_object
            body.name = f"Bench_{bench_count:02d}_Body"
            body.scale = (dx, dy, 0.74)
            bpy.ops.object.transform_apply(scale=True)
            body.data.materials.append(bench_body_mat)
            link_to_collection(body, coll)

            # 3. Dark charcoal countertop (0.86 -> 0.92 m, +0.03m overhang)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, 0.89))
            top = bpy.context.active_object
            top.name = f"Bench_{bench_count:02d}_Top"
            top.scale = (dx + 0.06, dy + 0.06, 0.06)
            bpy.ops.object.transform_apply(scale=True)
            top.data.materials.append(bench_top_mat)
            link_to_collection(top, coll)

        elif cname == "chair":
            dx, dy = size[0], size[1]
            positions = []
            if max(dx, dy) <= 1.2:
                positions.append((center[0], center[1]))
            else:
                long_x = dx >= dy
                span = dx if long_x else dy
                n_stools = max(2, int(round(span / 1.0)))
                for idx in range(n_stools):
                    frac = (idx + 0.5) / n_stools
                    sx = bmin[0] + frac * dx if long_x else center[0]
                    sy = center[1] if long_x else bmin[1] + frac * dy
                    positions.append((sx, sy))

            for sx, sy in positions:
                if min_traj_dist_xy(traj_xy, sx, sy) < 0.50:
                    continue
                stool_count += 1

                # Chrome base ring (Z = 0.04 -> 0.12)
                bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.22, depth=0.08, location=(sx, sy, 0.08))
                base = bpy.context.active_object
                base.name = f"Stool_{stool_count:02d}_Base"
                base.data.materials.append(chrome_mat)
                link_to_collection(base, coll)

                # Chrome gas-lift post (Z = 0.12 -> 0.56)
                bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.03, depth=0.44, location=(sx, sy, 0.34))
                post = bpy.context.active_object
                post.name = f"Stool_{stool_count:02d}_Post"
                post.data.materials.append(chrome_mat)
                link_to_collection(post, coll)

                # Round padded cushion seat (radius 0.19, Z = 0.56 -> 0.62)
                bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.19, depth=0.06, location=(sx, sy, 0.59))
                seat = bpy.context.active_object
                seat.name = f"Stool_{stool_count:02d}_Seat"
                seat.data.materials.append(stool_seat_mat)
                link_to_collection(seat, coll)

    print(f"Populated SemanticFurniture: {bench_count} lab benches, {stool_count} rolling stools.")


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab-only", action="store_true", help="Only render LabSemanticCam (plus save blend & fbx)")
    args = parser.parse_args(argv)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Import architectural OBJ preserving (X, Y, Z) with +Z up
    bpy.ops.wm.obj_import(filepath=OBJ_PATH, forward_axis="Y", up_axis="Z")

    walls = bpy.data.objects.get("Walls")
    floor = bpy.data.objects.get("Floor")
    ceiling = bpy.data.objects.get("Ceiling")
    doors = bpy.data.objects.get("Doors")
    glass = bpy.data.objects.get("GlassPartitions")
    assert walls and floor and ceiling, f"Missing expected objects: {[o.name for o in bpy.data.objects]}"

    # Normalize Wall (and Glass) UV.y from [0, 1.5] -> [0, 1.0] across Z = 0..3 m
    for obj_uv in (walls, glass):
        if obj_uv and obj_uv.data.uv_layers.active:
            for loop_uv in obj_uv.data.uv_layers.active.data:
                loop_uv.uv.y = loop_uv.uv.y / 1.5

    # Solidify Walls, Doors, and GlassPartitions so both sides render cleanly in CARLA / Unreal Engine
    bpy.ops.object.select_all(action="DESELECT")
    walls.select_set(True)
    bpy.context.view_layer.objects.active = walls
    mod = walls.modifiers.new(name="WallThickness", type="SOLIDIFY")
    mod.thickness = 0.06
    mod.offset = 0.0
    bpy.ops.object.modifier_apply(modifier=mod.name)

    if doors:
        bpy.ops.object.select_all(action="DESELECT")
        doors.select_set(True)
        bpy.context.view_layer.objects.active = doors
        dmod = doors.modifiers.new(name="DoorThickness", type="SOLIDIFY")
        dmod.thickness = 0.05
        dmod.offset = 0.0
        bpy.ops.object.modifier_apply(modifier=dmod.name)

    if glass:
        bpy.ops.object.select_all(action="DESELECT")
        glass.select_set(True)
        bpy.context.view_layer.objects.active = glass
        gmod = glass.modifiers.new(name="GlassThickness", type="SOLIDIFY")
        gmod.thickness = 0.025
        gmod.offset = 0.0
        bpy.ops.object.modifier_apply(modifier=gmod.name)

    # Setup PBR Materials
    floor_mat = setup_material("Floor_Mat", "floor_terrazzo_albedo.png", "floor_terrazzo_roughness.png")
    wall_mat = setup_material("Wall_Mat", "wall_corridor_albedo.png", "wall_corridor_roughness.png")
    ceiling_mat = setup_material(
        "Ceiling_Mat",
        "ceiling_grid_albedo.png",
        roughness_val=0.75,
        emission_file="ceiling_grid_emission.png",
        emission_strength=2.2,
    )

    floor.data.materials.clear()
    floor.data.materials.append(floor_mat)
    walls.data.materials.clear()
    walls.data.materials.append(wall_mat)
    ceiling.data.materials.clear()
    ceiling.data.materials.append(ceiling_mat)

    if doors:
        door_mat = bpy.data.materials.new(name="Door_Wood_Mat")
        door_mat.use_nodes = True
        d_nodes = door_mat.node_tree.nodes
        d_links = door_mat.node_tree.links
        d_nodes.clear()
        d_out = d_nodes.new("ShaderNodeOutputMaterial")
        d_out.location = (300, 0)
        d_bsdf = d_nodes.new("ShaderNodeBsdfPrincipled")
        d_bsdf.location = (0, 0)
        d_bsdf.inputs["Base Color"].default_value = (0.14, 0.10, 0.08, 1.0)
        d_bsdf.inputs["Roughness"].default_value = 0.38
        d_links.new(d_bsdf.outputs["BSDF"], d_out.inputs["Surface"])
        doors.data.materials.clear()
        doors.data.materials.append(door_mat)

    if glass:
        glass_mat = bpy.data.materials.new(name="Glass_Mat")
        glass_mat.use_nodes = True
        g_nodes = glass_mat.node_tree.nodes
        g_links = glass_mat.node_tree.links
        g_nodes.clear()
        g_out = g_nodes.new("ShaderNodeOutputMaterial")
        g_out.location = (300, 0)
        g_bsdf = g_nodes.new("ShaderNodeBsdfPrincipled")
        g_bsdf.location = (0, 0)
        g_bsdf.inputs["Base Color"].default_value = (0.80, 0.92, 0.95, 1.0)
        g_bsdf.inputs["Roughness"].default_value = 0.04
        if "IOR" in g_bsdf.inputs:
            g_bsdf.inputs["IOR"].default_value = 1.45
        if "Transmission Weight" in g_bsdf.inputs:
            g_bsdf.inputs["Transmission Weight"].default_value = 0.88
        if "Alpha" in g_bsdf.inputs:
            g_bsdf.inputs["Alpha"].default_value = 0.28
        g_links.new(g_bsdf.outputs["BSDF"], g_out.inputs["Surface"])
        glass.data.materials.clear()
        glass.data.materials.append(glass_mat)

    # Distribute warm-white corridor and lab ceiling lights using floor occupancy clusters
    fl_pts = [(v.co.x, v.co.y) for v in floor.data.vertices]
    light_idx = 0

    def has_floor_near(px, py, r=1.5):
        r2 = r * r
        for vx, vy in fl_pts:
            if (vx - px) ** 2 + (vy - py) ** 2 <= r2:
                return True
        return False

    # Left corridor (-26.65, Y in -14..15)
    for y in (-14.0, -9.0, -4.0, 1.0, 6.0, 11.0, 15.0):
        if has_floor_near(-26.65, y):
            light_idx += 1
            add_area_light(f"Light_Left_{light_idx}", (-26.65, y, 2.85), energy=220.0, size_x=0.6, size_y=1.8)

    # Top corridor (Y = 10.5, X in -22..8)
    for x in (-22.0, -17.0, -12.0, -7.0, -2.0, 3.0, 8.0):
        # Pick median Y near x if floor exists
        near_y = [vy for vx, vy in fl_pts if abs(vx - x) < 1.5 and 6.5 <= vy <= 15.5]
        if near_y:
            cy = sorted(near_y)[len(near_y) // 2]
            light_idx += 1
            add_area_light(f"Light_Top_{light_idx}", (x, cy, 2.85), energy=220.0, size_x=1.8, size_y=0.6)

    # Right corridor (X ~ 9.2, Y in -12..16)
    for y in (-12.0, -6.0, 0.0, 5.0, 10.0, 14.0, 16.0):
        near_x = [vx for vx, vy in fl_pts if abs(vy - y) < 1.5 and 5.0 <= vx <= 12.5]
        if near_x:
            cx = sorted(near_x)[len(near_x) // 2]
            light_idx += 1
            add_area_light(f"Light_Right_{light_idx}", (cx, y, 2.85), energy=220.0, size_x=0.6, size_y=1.8)

    # Bottom-right lab room (4 bright ceiling lights across furnished workspace)
    for lx, ly in ((1.0, -13.5), (4.8, -13.5), (1.0, -17.5), (4.8, -17.5)):
        if has_floor_near(lx, ly):
            light_idx += 1
            add_area_light(f"Light_Lab_{light_idx}", (lx, ly, 2.85), energy=260.0, size_x=0.9, size_y=1.8)

    populate_semantic_furniture(scene)
    print(f"Placed {light_idx} corridor/lab AREA lights.")

    # Subtle ambient world background
    world = bpy.data.worlds.new("CorridorWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.18, 0.18, 0.20, 1.0)
        bg.inputs["Strength"].default_value = 0.25

    # Camera 1: Left Corridor looking +Y (solid columns & main hall)
    cam_data = bpy.data.cameras.new(name="CorridorCam")
    cam_data.lens = 26.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 200.0
    cam_obj = bpy.data.objects.new(name="CorridorCam", object_data=cam_data)
    cam_pos = Vector((-26.65, -13.5, 1.30))
    cam_target = Vector((-26.65, 8.0, 1.35))
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (cam_target - cam_pos).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Camera 2: Top Corridor looking +X at dark wood double fire door (frame_03615.jpg match)
    fire_cam_data = bpy.data.cameras.new(name="FireDoorCam")
    fire_cam_data.lens = 24.0
    fire_cam_data.clip_start = 0.1
    fire_cam_data.clip_end = 200.0
    fire_cam_obj = bpy.data.objects.new(name="FireDoorCam", object_data=fire_cam_data)
    fcam_pos = Vector((1.5, 9.0, 1.35))
    fcam_target = Vector((10.0, 9.0, 1.35))
    fire_cam_obj.location = fcam_pos
    fire_cam_obj.rotation_euler = (fcam_target - fcam_pos).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(fire_cam_obj)

    # Camera 3: Right Corridor looking +Y NORTH at real frameless glass door (frame_00720.jpg match)
    glass_cam_data = bpy.data.cameras.new(name="GlassDoorCam")
    glass_cam_data.lens = 24.0
    glass_cam_data.clip_start = 0.1
    glass_cam_data.clip_end = 200.0
    glass_cam_obj = bpy.data.objects.new(name="GlassDoorCam", object_data=glass_cam_data)
    gcam_pos = Vector((9.2, 7.5, 1.35))
    gcam_target = Vector((9.5, 16.0, 1.35))
    glass_cam_obj.location = gcam_pos
    glass_cam_obj.rotation_euler = (gcam_target - gcam_pos).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(glass_cam_obj)

    # Camera 4: Final Lab Semantic Furniture view (matching frame_05055.jpg room)
    lab_cam_data = bpy.data.cameras.new(name="LabSemanticCam")
    lab_cam_data.lens = 22.0
    lab_cam_data.clip_start = 0.1
    lab_cam_data.clip_end = 200.0
    lab_cam_obj = bpy.data.objects.new(name="LabSemanticCam", object_data=lab_cam_data)
    lcam_pos = Vector((-0.4, -15.2, 1.45))
    lcam_target = Vector((4.5, -16.8, 0.75))
    lab_cam_obj.location = lcam_pos
    lab_cam_obj.rotation_euler = (lcam_target - lcam_pos).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lab_cam_obj)

    # Pack generated textures inside .blend
    bpy.ops.file.pack_all()

    # Cycles CPU render preview
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    os.makedirs(os.path.dirname(RENDER_PATH), exist_ok=True)
    if not args.lab_only:
        scene.camera = cam_obj
        scene.render.filepath = RENDER_PATH
        bpy.ops.render.render(write_still=True)
        print(f"Saved render: {RENDER_PATH}")

        scene.camera = fire_cam_obj
        scene.render.filepath = FIRE_RENDER_PATH
        bpy.ops.render.render(write_still=True)
        print(f"Saved fire door render: {FIRE_RENDER_PATH}")

        scene.camera = glass_cam_obj
        scene.render.filepath = GLASS_RENDER_PATH
        bpy.ops.render.render(write_still=True)
        print(f"Saved glass render: {GLASS_RENDER_PATH}")

    scene.camera = lab_cam_obj
    scene.render.filepath = LAB_SEM_RENDER_PATH
    bpy.ops.render.render(write_still=True)
    print(f"Saved semantic lab render: {LAB_SEM_RENDER_PATH}")

    scene.camera = cam_obj

    # Save .blend and export CARLA .fbx with embedded textures
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"Saved blend: {BLEND_PATH}")

    bpy.ops.export_scene.fbx(
        filepath=FBX_PATH,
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
    print(f"Exported FBX: {FBX_PATH}")


if __name__ == "__main__":
    main()
