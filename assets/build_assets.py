"""Build the reusable 3D street-asset library -> assets/models/*.glb  (run inside Blender, headless).

    "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python assets/build_assets.py

Assets (metres, +Z up, origin at ground contact point, real-world scale):
    palm_a.glb, palm_b.glb, palm_c.glb  Date/Washingtonia-style palms, ~10 m nominal (scaled per instance)
    street_light.glb                    9 m galvanised octagonal pole, single 1.8 m arm toward +X, LED head
    jersey_barrier.glb                  New-Jersey profile concrete barrier, 3.0 m long x 0.81 m high
    shrub.glb                           ~1.2 m ornamental bush (crossed leaf cards)
    qcar2.glb                           Quanser QCar2 proxy (0.425 x 0.19 m) with Mid-360 puck, for previews
A preview sheet assets/models/asset_preview.png is rendered at the end.
"""

import math

import numpy as np
import os
import random
import sys

import bpy
from mathutils import Vector, Matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.blender_common import (MODEL_DIR, clear_scene, mesh_object, pbr_material, solid_material,  # noqa: E402
                                     setup_sky, enable_gpu)


def export_glb(objs, name):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"{name}.glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True,
                              export_yup=True)
    print("exported", path)
    return path


def join(objs, name):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = name
    ob.data.name = name
    return ob


# ----------------------------------------------------------------------------------------------- palm

def tube(name, path_pts, radii, sides, mat, v_scale=0.6, uv_wrap=1.0):
    """Generalised cylinder along a polyline with per-ring radius; UV: U around, V = length/v_scale."""
    verts, faces, uvs = [], [], []
    L = 0.0
    ring_v = []
    for i, (p, r) in enumerate(zip(path_pts, radii)):
        if i > 0:
            L += (Vector(p) - Vector(path_pts[i - 1])).length
        t = Vector(path_pts[min(i + 1, len(path_pts) - 1)]) - Vector(path_pts[max(i - 1, 0)])
        t.normalize()
        a = Vector((1, 0, 0)) if abs(t.x) < 0.9 else Vector((0, 1, 0))
        n1 = t.cross(a).normalized()
        n2 = t.cross(n1).normalized()
        for k in range(sides):
            ang = 2 * math.pi * k / sides
            verts.append(tuple(Vector(p) + r * (math.cos(ang) * n1 + math.sin(ang) * n2)))
        ring_v.append(L / v_scale)
    for i in range(len(path_pts) - 1):
        for k in range(sides):
            a0 = i * sides + k
            a1 = i * sides + (k + 1) % sides
            b0, b1 = a0 + sides, a1 + sides
            faces.append((a0, a1, b1, b0))
            u0, u1 = uv_wrap * k / sides, uv_wrap * (k + 1) / sides
            uvs.append([(u0, ring_v[i]), (u1, ring_v[i]), (u1, ring_v[i + 1]), (u0, ring_v[i + 1])])
    # cap top
    top = len(verts)
    verts.append(tuple(path_pts[-1]))
    base = (len(path_pts) - 1) * sides
    for k in range(sides):
        faces.append((base + k, base + (k + 1) % sides, top))
        uvs.append([(0.5, 0.5)] * 3)
    return mesh_object(name, verts, faces, uvs, [mat], smooth=True)


def frond(name, base, direction, length, width, droop, mat, segs=9, twist=0.0):
    """Leaf card bent along a drooping arc with a V-fold for volume. UV: U across (0..1), V along (0..1)."""
    d = Vector(direction).normalized()
    side = d.cross(Vector((0, 0, 1)))
    if side.length < 1e-3:
        side = Vector((1, 0, 0))
    side.normalize()
    up = side.cross(d).normalized()
    verts, faces, uvs = [], [], []
    for i in range(segs + 1):
        t = i / segs
        # arc: rises then droops
        pos = Vector(base) + d * (length * t) + up * (length * (0.35 * t - droop * t * t))
        w = width * (0.15 + 0.85 * math.sin(math.pi * min(1.0, 0.1 + 0.9 * t)))
        rot = Matrix.Rotation(twist * t, 3, d)
        s = rot @ side
        fold = up * (0.12 * w)
        verts += [tuple(pos - s * w * 0.5 - fold), tuple(pos + fold * 0.2), tuple(pos + s * w * 0.5 - fold)]
    for i in range(segs):
        a = i * 3
        for k in range(2):
            faces.append((a + k, a + k + 1, a + k + 4, a + k + 3))
            v0, v1 = i / segs, (i + 1) / segs
            uvs.append([(k * 0.5, v0), ((k + 1) * 0.5, v0), ((k + 1) * 0.5, v1), (k * 0.5, v1)])
    return mesh_object(name, verts, faces, uvs, [mat], smooth=True)


def build_palm(name, seed, height=10.0):
    rnd = random.Random(seed)
    bark = pbr_material("M_Palm_Bark", "palm_bark", normal_strength=1.4)
    leaf = pbr_material("M_Palm_Leaf", "palm_leaf", alpha_clip=True)
    boot = solid_material("M_Palm_Boot", (0.30, 0.22, 0.13), rough=0.95)
    n = 16
    lean = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), 0)).normalized() * rnd.uniform(0.15, 0.6)
    trunk_h = height * 0.82
    pts, rad = [], []
    for i in range(n + 1):
        t = i / n
        p = Vector((0, 0, trunk_h * t)) + lean * (t * t)
        pts.append(tuple(p))
        rad.append(0.30 * (1.0 - 0.32 * t) + (0.08 if i == 0 else 0.0))
    trunk = tube(f"{name}_trunk", pts, rad, 12, bark)
    top = Vector(pts[-1])
    # crown boot (old leaf bases)
    boot_pts = [tuple(top - Vector((0, 0, 0.9))), tuple(top - Vector((0, 0, 0.3))), tuple(top + Vector((0, 0, 0.25)))]
    bt = tube(f"{name}_boot", boot_pts, [0.26, 0.42, 0.20], 12, boot)
    parts = [trunk, bt]
    n_fr = rnd.randint(22, 28)
    for k in range(n_fr):
        whorl = k % 3
        az = 2 * math.pi * (k / n_fr) + rnd.uniform(-0.12, 0.12)
        elev = [0.55, 0.15, -0.35][whorl] + rnd.uniform(-0.12, 0.12)
        d = Vector((math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)))
        L = rnd.uniform(3.0, 3.8) * (0.85 if whorl == 0 else 1.0)
        parts.append(frond(f"{name}_fr{k}", top + Vector((0, 0, 0.15)), d, L, rnd.uniform(1.3, 1.7),
                           droop=[0.35, 0.65, 0.95][whorl] + rnd.uniform(-0.1, 0.1), mat=leaf,
                           twist=rnd.uniform(-0.6, 0.6)))
    return join(parts, name)


# --------------------------------------------------------------------------------------- street light

def build_street_light(name="street_light"):
    galv = pbr_material("M_Metal_Galv", "metal_galv", metallic=0.9, rough_scale=0.8)
    lens = solid_material("M_Light_Lens", (0.95, 0.95, 0.9), rough=0.2, emission=(1.0, 0.93, 0.8, 12.0))
    dark = solid_material("M_Light_Housing", (0.08, 0.08, 0.09), rough=0.4, metallic=0.6)
    H = 9.0
    pole = tube("pole", [(0, 0, 0), (0, 0, H * 0.5), (0, 0, H)], [0.11, 0.085, 0.06], 8, galv, v_scale=2.0)
    base = tube("base", [(0, 0, 0), (0, 0, 0.5)], [0.19, 0.16], 8, galv, v_scale=1.0)
    arm_pts = []
    for i in range(11):
        t = i / 10
        arm_pts.append((1.8 * t, 0, H - 0.4 + 0.55 * math.sin(math.pi * 0.5 * t)))
    arm = tube("arm", arm_pts, [0.045] * 11, 8, galv, v_scale=2.0)
    hx, hz = 1.8, H + 0.15
    hv = [(hx - 0.1, -0.16, hz - 0.06), (hx + 0.55, -0.14, hz - 0.08), (hx + 0.55, 0.14, hz - 0.08), (hx - 0.1, 0.16, hz - 0.06),
          (hx - 0.1, -0.16, hz + 0.06), (hx + 0.55, -0.14, hz + 0.03), (hx + 0.55, 0.14, hz + 0.03), (hx - 0.1, 0.16, hz + 0.06)]
    hf = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    head = mesh_object("head", hv, hf, [[(0, 0), (1, 0), (1, 1), (0, 1)]] * 6, [dark, lens], face_mat=[1, 0, 0, 0, 0, 0])
    return join([pole, base, arm, head], name)


# -------------------------------------------------------------------------------------- jersey barrier

def build_jersey(name="jersey_barrier", length=3.0):
    conc = pbr_material("M_Concrete", "concrete")
    prof = [(-0.305, 0.0), (-0.305, 0.075), (-0.23, 0.33), (-0.075, 0.81), (0.075, 0.81), (0.23, 0.33), (0.305, 0.075), (0.305, 0.0)]
    # perimeter length for UVs
    per = [0.0]
    for a, b in zip(prof[:-1], prof[1:]):
        per.append(per[-1] + math.dist(a, b))
    verts, faces, uvs = [], [], []
    x0, x1 = -length / 2, length / 2
    for (y, z) in prof:
        verts.append((x0, y, z))
    for (y, z) in prof:
        verts.append((x1, y, z))
    m = len(prof)
    for i in range(m - 1):
        faces.append((i, i + 1, m + i + 1, m + i))
        uvs.append([(0, per[i]), (0, per[i + 1]), (length, per[i + 1]), (length, per[i])])
    faces.append(tuple(range(m - 1, -1, -1)))
    uvs.append([(0.5 + y, z) for (y, z) in prof[::-1]])
    faces.append(tuple(range(m, 2 * m)))
    uvs.append([(0.5 + y, z) for (y, z) in prof])
    ob = mesh_object(name, verts, faces, [[(u / 2.0, v / 2.0) for (u, v) in f] for f in uvs], [conc])
    # chamfer edges a touch via bevel modifier, applied
    bev = ob.modifiers.new("bevel", "BEVEL")
    bev.width = 0.015
    bev.segments = 2
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier="bevel")
    return ob


# -------------------------------------------------------------------------------------------- shrub

def build_shrub(name="shrub", seed=3):
    rnd = random.Random(seed)
    leaf = pbr_material("M_Shrub_Leaf", "shrub_leaf", alpha_clip=True)
    parts = []
    for k in range(14):
        az = rnd.uniform(0, math.pi)
        r = 0.65
        cx, cy = rnd.uniform(-0.25, 0.25), rnd.uniform(-0.25, 0.25)
        z0, z1 = 0.0, rnd.uniform(0.9, 1.3)
        dx, dy = math.cos(az) * r, math.sin(az) * r
        v = [(cx - dx, cy - dy, z0), (cx + dx, cy + dy, z0), (cx + dx, cy + dy, z1), (cx - dx, cy - dy, z1)]
        parts.append(mesh_object(f"card{k}", v, [(0, 1, 2, 3)], [[(0, 0), (1, 0), (1, 1), (0, 1)]], [leaf]))
    for k in range(6):
        az = rnd.uniform(0, 2 * math.pi)
        z = rnd.uniform(0.6, 1.1)
        s = 0.6
        v = [(-s + math.cos(az) * 0.1, -s, z), (s, -s, z + 0.1), (s, s, z), (-s, s, z - 0.05)]
        parts.append(mesh_object(f"top{k}", v, [(0, 1, 2, 3)], [[(0, 0), (1, 0), (1, 1), (0, 1)]], [leaf]))
    return join(parts, name)


# ------------------------------------------------------------------------------- cypress / broadleaf / bollard

def _cards_ring(name, z, r, h, n, leaf, rnd, tilt=0.0):
    parts = []
    for k in range(n):
        az = math.pi * k / n + rnd.uniform(-0.2, 0.2)
        dx, dy = math.cos(az) * r, math.sin(az) * r
        v = [(-dx, -dy, z), (dx, dy, z), (dx + tilt, dy, z + h), (-dx + tilt, -dy, z + h)]
        parts.append(mesh_object(f"{name}{k}", v, [(0, 1, 2, 3)], [[(0, 0), (1, 0), (1, 1), (0, 1)]], [leaf]))
    return parts


def build_cypress(name="cypress", seed=5, height=12.0):
    """Italian-cypress style columnar conifer (KAU car-park rows): spindle crown of leaf cards + dense core."""
    rnd = random.Random(seed)
    bark = pbr_material("M_Palm_Bark", "palm_bark", normal_strength=1.0)
    leaf = pbr_material("M_Cypress_Leaf", "shrub_leaf", alpha_clip=True, tint=(0.55, 0.75, 0.55))
    core = solid_material("M_Cypress_Core", (0.035, 0.07, 0.03), rough=0.95)
    parts = [tube(f"{name}_trunk", [(0, 0, 0), (0, 0, 1.4)], [0.2, 0.16], 10, bark)]
    zs = [float(z) for z in np.linspace(0.9, height, 22)]
    prof = [max(0.12, 1.15 * math.sin(math.pi * min(1.0, (z - 0.6) / (height - 0.4))) ** 0.8 * (1.0 - 0.35 * z / height))
            for z in zs]
    parts.append(tube(f"{name}_core", [(0, 0, z) for z in zs], [0.75 * r for r in prof], 12, core))
    for i, (z, r) in enumerate(zip(zs[:-1], prof[:-1])):
        parts += _cards_ring(f"{name}_c{i}_", z - 0.2, r * 1.05, (zs[1] - zs[0]) * 1.8, 3, leaf, rnd)
    return join(parts, name)


def build_broadleaf(name="broadleaf", seed=9, height=8.0):
    """Rounded broadleaf shade tree (ficus / neem type): trunk + 3 limbs + clumped crown of leaf cards."""
    rnd = random.Random(seed)
    bark = pbr_material("M_Palm_Bark", "palm_bark", normal_strength=1.0)
    leaf = pbr_material("M_Broadleaf_Leaf", "shrub_leaf", alpha_clip=True)
    core = solid_material("M_Broadleaf_Core", (0.05, 0.09, 0.035), rough=0.95)
    tz = height * 0.38
    parts = [tube(f"{name}_trunk", [(0, 0, 0), (0.05, 0, tz * 0.6), (0, 0.05, tz)], [0.24, 0.2, 0.16], 10, bark)]
    cr = height * 0.36
    cz = tz + cr * 0.85
    for k in range(3):
        az = 2 * math.pi * k / 3 + rnd.uniform(-0.3, 0.3)
        end = (math.cos(az) * cr * 0.6, math.sin(az) * cr * 0.6, cz + rnd.uniform(-0.3, 0.6))
        parts.append(tube(f"{name}_limb{k}", [(0, 0.05, tz), end], [0.13, 0.06], 8, bark))
    for k in range(9):
        az, el = rnd.uniform(0, 2 * math.pi), rnd.uniform(-0.3, 0.9)
        rr = cr * rnd.uniform(0.45, 0.7)
        cx, cy, czz = math.cos(az) * cr * 0.55 * math.cos(el), math.sin(az) * cr * 0.55 * math.cos(el), cz + math.sin(el) * cr * 0.45
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=rr * 0.7, location=(cx, cy, czz))
        s = bpy.context.active_object
        s.scale = (1, 1, 0.75)
        s.data.materials.append(core)
        parts.append(s)
        for j in range(5):
            a2 = rnd.uniform(0, math.pi)
            dx, dy = math.cos(a2) * rr, math.sin(a2) * rr
            z0 = czz - rr * 0.6
            v = [(cx - dx, cy - dy, z0), (cx + dx, cy + dy, z0), (cx + dx, cy + dy, z0 + rr * 1.3), (cx - dx, cy - dy, z0 + rr * 1.3)]
            parts.append(mesh_object(f"{name}_c{k}_{j}", v, [(0, 1, 2, 3)], [[(0, 0), (1, 0), (1, 1), (0, 1)]], [leaf]))
    return join(parts, name)


def build_bollard(name="bollard"):
    """White concrete/steel sidewalk bollard with a grey reflective band (0.9 m)."""
    white = solid_material("M_Bollard_White", (0.82, 0.82, 0.8), rough=0.5)
    band = solid_material("M_Bollard_Band", (0.35, 0.36, 0.38), rough=0.3, metallic=0.4)
    parts = [tube(f"{name}_body", [(0, 0, 0), (0, 0, 0.72)], [0.11, 0.11], 16, white, v_scale=0.3),
             tube(f"{name}_band", [(0, 0, 0.72), (0, 0, 0.8)], [0.112, 0.112], 16, band, v_scale=0.3),
             tube(f"{name}_cap", [(0, 0, 0.8), (0, 0, 0.88), (0, 0, 0.9)], [0.11, 0.09, 0.02], 16, white, v_scale=0.3)]
    return join(parts, name)


# -------------------------------------------------------------------------------------------- qcar2

def box(name, cx, cy, cz, sx, sy, sz, mat):
    x0, x1, y0, y1, z0, z1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return mesh_object(name, v, f, [[(0, 0), (1, 0), (1, 1), (0, 1)]] * 6, [mat])


def build_qcar2(name="qcar2"):
    body = solid_material("M_QCar_Body", (0.02, 0.02, 0.025), rough=0.35, metallic=0.2)
    accent = solid_material("M_QCar_Accent", (0.85, 0.45, 0.05), rough=0.4)
    tyre = solid_material("M_QCar_Tyre", (0.03, 0.03, 0.03), rough=0.85)
    lid = solid_material("M_QCar_Lidar", (0.75, 0.75, 0.78), rough=0.25, metallic=0.5)
    parts = [box("chassis", 0, 0, 0.065, 0.425, 0.16, 0.04, body),
             box("deck", -0.01, 0, 0.11, 0.30, 0.15, 0.05, body),
             box("stripe", 0.0, 0, 0.137, 0.30, 0.152, 0.004, accent),
             box("bumper", 0.205, 0, 0.06, 0.02, 0.17, 0.03, accent)]
    for sx in (-0.13, 0.13):
        for sy in (-0.085, 0.085):
            parts.append(tube(f"wh{sx}{sy}", [(sx, sy - 0.018, 0.033), (sx, sy + 0.018, 0.033)], [0.033, 0.033], 16, tyre, v_scale=0.1))
    parts.append(tube("lidar", [(0.0, 0, 0.135), (0.0, 0, 0.20)], [0.032, 0.032], 20, lid, v_scale=0.1))
    parts.append(box("cam", 0.17, 0, 0.13, 0.03, 0.05, 0.03, body))
    return join(parts, name)


def main():
    clear_scene()
    made = []
    for nm, seed, h in (("palm_a", 11, 10.0), ("palm_b", 23, 9.0), ("palm_c", 37, 11.0)):
        ob = build_palm(nm, seed, h)
        export_glb([ob], nm)
        made.append(ob)
    for builder in (build_street_light, build_jersey, build_shrub, build_cypress, build_broadleaf, build_bollard, build_qcar2):
        ob = builder()
        export_glb([ob], ob.name)
        made.append(ob)

    # Preview sheet
    xs = [0, 7, 14, 22, 28, 32, 36, 41, 48, 52]
    for ob, x in zip(made, xs):
        ob.location = (x, 0, 0)
    made[-1].scale = (6, 6, 6)  # qcar2 is tiny; enlarge in preview only
    scene = bpy.context.scene
    setup_sky(scene, 42, 140)
    gm = solid_material("M_Preview_Ground", (0.55, 0.5, 0.42), rough=0.9)
    mesh_object("ground", [(-10, -15, 0), (45, -15, 0), (45, 15, 0), (-10, 15, 0)], [(0, 1, 2, 3)],
                [[(0, 0), (1, 0), (1, 1), (0, 1)]], [gm])
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.location = (26, -52, 8)
    cam.rotation_euler = (Vector((26, 0, 4.5)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 30
    scene.camera = cam
    enable_gpu(scene)
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1600, 700
    scene.render.filepath = os.path.join(MODEL_DIR, "asset_preview.png")
    bpy.ops.render.render(write_still=True)
    print("ASSETS_OK")


if __name__ == "__main__":
    main()
