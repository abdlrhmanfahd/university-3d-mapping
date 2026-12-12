"""Shared Blender helpers (import only inside Blender): PBR materials from assets/textures, mesh building."""

import math
import os
import bpy
import bmesh

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_DIR = os.path.join(REPO, "assets", "textures")
MODEL_DIR = os.path.join(REPO, "assets", "models")


def _img(path, colorspace):
    im = bpy.data.images.load(path, check_existing=True)
    im.colorspace_settings.name = colorspace
    return im


def pbr_material(name, tex, alpha_clip=False, metallic=0.0, emission=None, tint=None, normal_strength=1.0,
                 rough_scale=1.0):
    """Principled BSDF fed by <tex>_albedo/_rough/_normal.png (exports cleanly to glTF and FBX)."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Metallic"].default_value = metallic

    alb = nt.nodes.new("ShaderNodeTexImage")
    alb.image = _img(os.path.join(TEX_DIR, f"{tex}_albedo.png"), "sRGB")
    col_out = alb.outputs["Color"]
    if tint is not None:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(col_out, mix.inputs[6])
        mix.inputs[7].default_value = (*tint, 1.0)
        col_out = mix.outputs[2]
    nt.links.new(col_out, bsdf.inputs["Base Color"])

    rp = os.path.join(TEX_DIR, f"{tex}_rough.png")
    if os.path.exists(rp):
        r = nt.nodes.new("ShaderNodeTexImage")
        r.image = _img(rp, "Non-Color")
        if rough_scale != 1.0:
            m = nt.nodes.new("ShaderNodeMath")
            m.operation = "MULTIPLY"
            m.inputs[1].default_value = rough_scale
            nt.links.new(r.outputs["Color"], m.inputs[0])
            nt.links.new(m.outputs[0], bsdf.inputs["Roughness"])
        else:
            nt.links.new(r.outputs["Color"], bsdf.inputs["Roughness"])
    npth = os.path.join(TEX_DIR, f"{tex}_normal.png")
    if os.path.exists(npth):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = _img(npth, "Non-Color")
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(n.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if alpha_clip:
        nt.links.new(alb.outputs["Alpha"], bsdf.inputs["Alpha"])
        try:
            mat.blend_method = "CLIP"
        except Exception:
            pass
        try:
            mat.surface_render_method = "DITHERED"
        except Exception:
            pass
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission[:3], 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission[3] if len(emission) > 3 else 5.0
    return mat


def solid_material(name, rgb, rough=0.5, metallic=0.0, emission=None, transmission=0.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    if transmission:
        b.inputs["Transmission Weight"].default_value = transmission
    if emission:
        b.inputs["Emission Color"].default_value = (*emission[:3], 1.0)
        b.inputs["Emission Strength"].default_value = emission[3]
    return mat


def mesh_object(name, verts, faces, uvs=None, mats=None, face_mat=None, collection=None, smooth=False):
    """Build an object from python lists. uvs: per-face-corner list aligned with faces (list of lists)."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        k = 0
        for fi, f in enumerate(faces):
            for ci in range(len(f)):
                uvl.data[k].uv = uvs[fi][ci]
                k += 1
    me.validate(clean_customdata=False)
    if mats:
        for m in mats:
            me.materials.append(m)
        if face_mat is not None:
            for p, mi in zip(me.polygons, face_mat):
                p.material_index = mi
    for p in me.polygons:
        p.use_smooth = smooth
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_sky(scene, sun_elev=58.0, sun_azim=145.0, strength=0.22, sun_energy=3.2):
    world = bpy.data.worlds.new("Jeddah_Sky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    sky = nt.nodes.new("ShaderNodeTexSky")
    for st in ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "NISHITA", "HOSEK_WILKIE"):
        try:
            sky.sky_type = st
            break
        except Exception:
            continue
    for attr, val in (("sun_elevation", math.radians(sun_elev)), ("sun_rotation", math.radians(sun_azim)),
                      ("air_density", 1.0), ("dust_density", 2.0), ("aerosol_density", 2.0)):
        if hasattr(sky, attr):
            try:
                setattr(sky, attr, val)
            except Exception:
                pass
    if hasattr(sky, "sun_disc"):
        sky.sun_disc = False  # the Sun lamp provides the disc/shadows
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    sd = bpy.data.lights.new("Jeddah_Sun", type="SUN")
    sd.energy = sun_energy
    sd.angle = math.radians(0.8)
    sd.color = (1.0, 0.95, 0.88)
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.3
    so = bpy.data.objects.new("Jeddah_Sun", sd)
    so.rotation_euler = (math.radians(90.0 - sun_elev), 0.0, math.radians(sun_azim))
    scene.collection.objects.link(so)
    return so


def enable_gpu(scene):
    scene.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type != "CPU"]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type != "CPU"
                    scene.cycles.device = "GPU"
                    print("Cycles GPU:", backend, [d.name for d in gpus])
                    return backend
            except Exception:
                continue
    except Exception:
        pass
    scene.cycles.device = "CPU"
    print("Cycles: CPU")
    return "CPU"
