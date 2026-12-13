"""Headless Blender: scene_layout.json -> game-ready CARLA street map (.blend/.fbx/.glb) + Cycles QA renders.

    blender --background --python pipeline/blender_game_builder.py -- --layout runs/X/scene_layout.json \
        --out-prefix runs/X/X --render-qa [--chase]

Mesh naming follows CARLA's import conventions so `make import` assigns semantic tags automatically:
    Road_Road, Road_Marking, Road_Curb, Road_Sidewalk  (drivable surface + furniture of the road)
    Terrain_Parking, Building_*, Wall_*, Bridge_*, Canopy_*, Vegetation_*, Pole_*, Barrier_*
"""

import argparse
import json
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.blender_common import (MODEL_DIR, enable_gpu, mesh_object, pbr_material, setup_sky,  # noqa: E402
                                     solid_material)


# ------------------------------------------------------------------------------------------- utilities

class RoadSurface:
    """Terrain height = road centre-line height (IDW of nearest stations), same rule as Stage 4."""

    def __init__(self, cl):
        self.cl = np.asarray(cl, dtype=np.float64)

    def z(self, x, y):
        d = np.hypot(self.cl[:, 0] - x, self.cl[:, 1] - y)
        idx = np.argpartition(d, min(5, len(d) - 1))[:6]
        w = 1.0 / np.maximum(d[idx], 0.5) ** 2
        return float(np.sum(w * self.cl[idx, 2]) / np.sum(w))

    def nearest(self, x, y):
        d = np.hypot(self.cl[:, 0] - x, self.cl[:, 1] - y)
        i = int(np.argmin(d))
        return i, float(d[i])


def coll(name):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(c)
    return c


def strip_mesh(name, rows, u_scale, v_vals, mat, collection, close=False):
    """rows: list (along) of lists (across) of xyz; UV u = across-index-based lateral metres / u_scale."""
    n_al, n_ac = len(rows), len(rows[0])
    verts = [tuple(p) for r in rows for p in r]
    faces, uvs = [], []
    for i in range(n_al - 1):
        for j in range(n_ac - 1):
            a, b = i * n_ac + j, i * n_ac + j + 1
            c, d = (i + 1) * n_ac + j + 1, (i + 1) * n_ac + j
            faces.append((a, b, c, d))
            uvs.append([(u_scale[j], v_vals[i]), (u_scale[j + 1], v_vals[i]), (u_scale[j + 1], v_vals[i + 1]), (u_scale[j], v_vals[i + 1])])
    return mesh_object(name, verts, faces, uvs, [mat], collection=collection, smooth=False)


def frame_along(cl):
    c = np.asarray(cl)[:, :2]
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n = np.column_stack([-t[:, 1], t[:, 0]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    return c, t, n, s


def extrude_polyline(name, pts2d, z0s, h, thick, mat, collection, u_tile=3.0, v_tile=None, cap_mat=None):
    """Wall along a 2D polyline: two faces + top; UV u = arc length / u_tile, v = z / v_tile (or 0..1)."""
    P = np.asarray(pts2d, dtype=np.float64)
    if len(P) < 2:
        return None
    seg = np.diff(P, axis=0)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(seg, axis=1))]
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    nrm = np.column_stack([-t[:, 1], t[:, 0]]) * (thick / 2)
    verts, faces, uvs, fm = [], [], [], []
    vt = v_tile or h
    for side in (1, -1):
        base = len(verts)
        for i, p in enumerate(P):
            q = p + side * nrm[i]
            verts += [(q[0], q[1], z0s[i] - 0.3), (q[0], q[1], z0s[i] + h)]
        for i in range(len(P) - 1):
            a, b = base + 2 * i, base + 2 * (i + 1)
            f = (a, b, b + 1, a + 1) if side == 1 else (b, a, a + 1, b + 1)
            faces.append(f)
            u0, u1 = s[i] / u_tile, s[i + 1] / u_tile
            uv = [(u0, -0.3 / vt), (u1, -0.3 / vt), (u1, h / vt), (u0, h / vt)]
            uvs.append(uv if side == 1 else [uv[1], uv[0], uv[3], uv[2]])
            fm.append(0)
    m = len(P)
    for i in range(m - 1):
        a1, b1 = 2 * i + 1, 2 * (i + 1) + 1
        a2, b2 = 2 * m + 2 * i + 1, 2 * m + 2 * (i + 1) + 1
        faces.append((a1, b1, b2, a2))
        uvs.append([(0, 0.95), (0.1, 0.95), (0.1, 1.0), (0, 1.0)])
        fm.append(1 if cap_mat else 0)
    # end caps
    for i in (0, m - 1):
        faces.append((2 * i, 2 * i + 1, 2 * m + 2 * i + 1, 2 * m + 2 * i))
        uvs.append([(0, 0), (0, 1), (0.1, 1), (0.1, 0)])
        fm.append(0)
    mats = [mat] + ([cap_mat] if cap_mat else [])
    return mesh_object(name, verts, faces, uvs, mats, face_mat=fm, collection=collection)


def prism(name, poly, z0, z1, mat, collection, u_tile=3.6, v_tile=3.6, roof_mat=None, bottom=False):
    P = [tuple(p) for p in poly]
    n = len(P)
    verts = [(x, y, z0) for x, y in P] + [(x, y, z1) for x, y in P]
    faces, uvs, fm = [], [], []
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        L = math.dist(P[i], P[j])
        faces.append((i, j, n + j, n + i))
        uvs.append([(s / u_tile, z0 / v_tile), ((s + L) / u_tile, z0 / v_tile), ((s + L) / u_tile, z1 / v_tile), (s / u_tile, z1 / v_tile)])
        fm.append(0)
        s += L
    faces.append(tuple(range(n, 2 * n)))
    uvs.append([(x / 4.0, y / 4.0) for x, y in P])
    fm.append(1 if roof_mat else 0)
    if bottom:
        faces.append(tuple(range(n - 1, -1, -1)))
        uvs.append([(x / 4.0, y / 4.0) for x, y in P[::-1]])
        fm.append(1 if roof_mat else 0)
    mats = [mat] + ([roof_mat] if roof_mat else [])
    return mesh_object(name, verts, faces, uvs, mats, face_mat=fm, collection=collection)


def obox(name, center, axis, L, W, z0, z1, mat, collection, u_tile=2.0):
    c, ax = np.asarray(center[:2]), np.asarray(axis[:2], dtype=float)
    ax /= np.linalg.norm(ax) + 1e-9
    pr = np.array([-ax[1], ax[0]])
    poly = [c + ax * L / 2 + pr * W / 2, c - ax * L / 2 + pr * W / 2, c - ax * L / 2 - pr * W / 2, c + ax * L / 2 - pr * W / 2]
    poly = [tuple(p) for p in poly]
    # make CCW
    a2 = sum(poly[i][0] * poly[(i + 1) % 4][1] - poly[(i + 1) % 4][0] * poly[i][1] for i in range(4))
    if a2 < 0:
        poly = poly[::-1]
    return prism(name, poly, z0, z1, mat, collection, u_tile=u_tile, v_tile=u_tile, roof_mat=None, bottom=True)


def import_asset(name):
    path = os.path.join(MODEL_DIR, f"{name}.glb")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    for o in bpy.data.objects:
        if o not in before and o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    ob = new[0]
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    ob.parent = None
    ob.location = (0, 0, 0)
    ob.rotation_mode = "XYZ"
    ob.rotation_euler = (0, 0, 0)
    ob.scale = (1, 1, 1)
    return ob


def instance(proto, name, loc, rot_z, scale, collection):
    ob = bpy.data.objects.new(name, proto.data)  # linked duplicate: shared mesh -> FBX instances
    ob.location = loc
    ob.rotation_euler = (0, 0, rot_z)
    ob.scale = (scale, scale, scale) if np.isscalar(scale) else scale
    collection.objects.link(ob)
    return ob


# ----------------------------------------------------------------------------------------- builders

# ------------------------------------------------------------------ measured appearance (from s4_appearance)
_TEX_MEAN = {}
# per surface kind: (max saturation, min value, max value) applied to the white-balanced camera colour so it can be
# used as an albedo (camera colours include lighting; clamping keeps them physically plausible)
# facade saturation is clamped hard: dawn/dusk sky light tints vertical walls (pink at KAU) and the asphalt white
# balance only corrects horizontal surfaces (LESSONS #31)
_ALBEDO_LIMITS = {"facade": (0.09, 0.62, 0.90), "curb": (0.10, 0.45, 0.80), "sidewalk": (0.18, 0.45, 0.80),
                  "veg": (0.55, 0.12, 0.45), "steel": (0.12, 0.25, 0.65), "concrete": (0.15, 0.45, 0.85)}


def _srgb2lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _albedo(rgb255, kind):
    import colorsys
    r, g, b = [float(x) / 255.0 for x in rgb255]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    smax, vmin, vmax = _ALBEDO_LIMITS[kind]
    return np.array(colorsys.hsv_to_rgb(h, min(s, smax), float(np.clip(v * 1.25, vmin, vmax))))


def tex_mean(tex):
    if tex not in _TEX_MEAN:
        from pipeline.blender_common import TEX_DIR
        im = bpy.data.images.load(os.path.join(TEX_DIR, f"{tex}_albedo.png"), check_existing=True)
        arr = np.empty(len(im.pixels), np.float32)
        im.pixels.foreach_get(arr)
        _TEX_MEAN[tex] = arr.reshape(-1, 4)[:, :3].mean(0)
    return _TEX_MEAN[tex]


def measured_material(base_name, tex, rgb255, kind, **kw):
    """PBR material whose albedo is tinted so its mean matches the measured camera colour. None colour ->
    untinted texture (safe default when the camera never saw the surface)."""
    if rgb255 is None:
        return pbr_material(base_name, tex, **kw)
    target = _albedo(rgb255, kind)
    tint = np.clip(_srgb2lin(target) / np.maximum(_srgb2lin(tex_mean(tex)), 1e-3), 0.25, 3.0)
    q = tuple(int(round(v * 20)) for v in target)  # bucket colours so similar buildings share a material
    return pbr_material(f"{base_name}_{q[0]:02d}{q[1]:02d}{q[2]:02d}", tex, tint=tuple(float(x) for x in tint), **kw)


def build_road(L, rs, C, road=None, tag="", sides=(1, -1)):
    """One carriageway. `sides`: which edges get curb + sidewalk (+1 left, -1 right); a carriageway bordered by a
    separator / the opposite carriageway gets none on that side."""
    main = road is None
    road = road or L["road"]
    cl = np.asarray(road["centerline"], dtype=np.float64)
    c, t, n, s = frame_along(cl)
    lw, rw = np.asarray(road["left_width"]), np.asarray(road["right_width"])
    z = cl[:, 2]
    asphalt = pbr_material("M_Asphalt", "asphalt", normal_strength=0.8)
    paint = pbr_material("M_Marking_White", "marking_paint")
    yellow = pbr_material("M_Marking_Yellow", "marking_paint", tint=(0.95, 0.72, 0.1))
    pal = L.get("palette") or {}
    measured = "markings" in L  # layouts from s4_appearance carry measured style; older layouts keep the defaults
    if not main:
        measured = True  # fused carriageways: only paint the LiDAR measured on this carriageway (none -> no lines)
    if measured:
        curb = measured_material("M_Curb", "concrete", pal.get("curb"), "curb")
        pav = measured_material("M_Sidewalk", "concrete", pal.get("sidewalk"), "sidewalk", normal_strength=1.0)
    else:
        curb = pbr_material("M_Curb_Saudi", "curb_saudi")
        pav = pbr_material("M_Pavers", "pavers", normal_strength=1.2)

    # Road: 7 columns across with a 2% cross-fall crown
    fr = [-1.0, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0]
    rows, lat_u = [], None
    for i in range(len(c)):
        row = []
        for f in fr:
            off = f * (lw[i] if f > 0 else rw[i])
            crown = 0.02 * (min(lw[i], rw[i]) - abs(off)) if abs(off) < min(lw[i], rw[i]) else 0.0
            p = c[i] + n[i] * off
            row.append((p[0], p[1], z[i] + crown))
        rows.append(row)
    u = [f * 3.0 / 4.0 for f in fr]
    strip_mesh(f"Road_Road{tag}", rows, u, list(s / 4.0), asphalt, C["road"])

    # Markings (raised 1 cm): solid yellow edge lines 0.35 m inside each edge, white dashed centre (3 m / 6 m)
    def line_strip(name, offs_fn, width, mat, dash=None):
        verts, faces, uvs = [], [], []
        i = 0
        while i < len(c) - 1:
            if dash:
                period, on = dash
                if (s[i] % period) >= on:
                    i += 1
                    continue
            o0, o1 = offs_fn(i), offs_fn(i + 1)
            p = [c[i] + n[i] * (o0 - width / 2), c[i] + n[i] * (o0 + width / 2), c[i + 1] + n[i + 1] * (o1 + width / 2), c[i + 1] + n[i + 1] * (o1 - width / 2)]
            zz = [z[i] + 0.012, z[i] + 0.012, z[i + 1] + 0.012, z[i + 1] + 0.012]
            if abs(o0) < 1.0:
                zz = [q + 0.02 * min(lw[i], rw[i]) for q in zz]
            k = len(verts)
            verts += [(p[j][0], p[j][1], zz[j]) for j in range(4)]
            faces.append((k, k + 1, k + 2, k + 3))
            uvs.append([(0, s[i] / 2), (0.1, s[i] / 2), (0.1, s[i + 1] / 2), (0, s[i + 1] / 2)])
            i += 1
        if faces:
            mesh_object(name, verts, faces, uvs, [mat], collection=C["road"])

    if measured:
        # only paint the LiDAR found (retro-reflective bands); faded paint -> blended toward the asphalt
        for k, mk in enumerate(L.get("markings", []) if main else []):
            strength = float(np.clip((mk.get("intensity_ratio", 2.0) - 1.4) / 1.2, 0.15, 1.0))
            g = 0.30 + 0.62 * strength
            mat = pbr_material(f"M_Marking_{int(strength * 100):03d}", "marking_paint", tint=(g / 0.92,) * 3)
            off = float(mk["offset_m"])
            line_strip(f"Road_Marking_{k:02d}", lambda i, off=off: off, 0.15, mat,
                       dash=(9.0, 3.0) if mk.get("style") == "dashed" else None)
    else:
        line_strip("Road_Marking_EdgeL", lambda i: lw[i] - 0.35, 0.15, yellow)
        line_strip("Road_Marking_EdgeR", lambda i: -(rw[i] - 0.35), 0.15, yellow)
        line_strip("Road_Marking_Centre", lambda i: 0.0, 0.15, paint, dash=(9.0, 3.0))

    # Curbs + sidewalks on both sides (gaps where a bridge pier stands on the sidewalk are fine)
    sw = float(L["sidewalk"]["width_m"])
    ch = float(L["sidewalk"]["curb_height_m"])
    for side, wv, stag in ((1, lw, "L"), (-1, rw, "R")):
        if side not in sides:
            continue
        crow, srow = [], []
        for i in range(len(c)):
            e = c[i] + n[i] * side * wv[i]
            e2 = c[i] + n[i] * side * (wv[i] + 0.3)
            e3 = c[i] + n[i] * side * (wv[i] + 0.3 + sw)
            e4 = c[i] + n[i] * side * (wv[i] + 0.35 + sw)
            zb = z[i]
            crow.append([(e[0], e[1], zb - 0.05), (e[0], e[1], zb + ch), (e2[0], e2[1], zb + ch)])
            srow.append([(e2[0], e2[1], zb + ch), (e3[0], e3[1], zb + ch), (e4[0], e4[1], zb - 0.05)])
        if side == -1:  # keep outward-facing winding
            crow = [r[::-1] for r in crow]
            srow = [r[::-1] for r in srow]
        strip_mesh(f"Road_Curb_{stag}{tag}", crow, [0.0, 0.08, 0.2], list(s / 2.0), curb, C["road"])
        strip_mesh(f"Road_Sidewalk_{stag}{tag}", srow, [0.0, sw / 2.0, sw / 2.0 + 0.1], list(s / 2.0), pav, C["road"])
    return c, n, s, lw, rw


def build_terrain(L, rs, C, extent_xy, apron_xy):
    """One continuous terrain mesh following the road-extension surface; parking asphalt inside the mapped
    apron, desert sand beyond it (same surface -> no seams, cliffs or hidden ramps)."""
    xmin, ymin, xmax, ymax = extent_xy
    ax0, ay0, ax1, ay1 = apron_xy
    step = 3.0
    xs = np.arange(xmin, xmax + step, step)
    ys = np.arange(ymin, ymax + step, step)
    park = pbr_material("M_Parking_Asphalt", "asphalt_parking", normal_strength=0.6)
    sand = pbr_material("M_Sand", "sand")
    verts, faces, uvs, fm = [], [], [], []
    nx = len(xs)
    for y in ys:
        for x in xs:
            verts.append((x, y, rs.z(x, y) - 0.06))
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1, a + nx))
            x0, y0 = xs[i] / 6.0, ys[j] / 6.0
            uvs.append([(x0, y0), (x0 + step / 6, y0), (x0 + step / 6, y0 + step / 6), (x0, y0 + step / 6)])
            mx, my = xs[i] + step / 2, ys[j] + step / 2
            fm.append(0 if (ax0 <= mx <= ax1 and ay0 <= my <= ay1) else 1)
    mesh_object("Terrain_Ground", verts, faces, uvs, [park, sand], face_mat=fm, collection=C["terrain"])


def build_objects(L, rs, C, rng, road_half):
    plaster = pbr_material("M_Plaster_Wall", "plaster_wall")
    facade = pbr_material("M_Facade_KAU", "facade_kau", normal_strength=1.2)
    conc = pbr_material("M_Concrete", "concrete")
    galv = pbr_material("M_Metal_Galv", "metal_galv", metallic=0.9, rough_scale=0.8)
    fabric = pbr_material("M_Shade_Fabric", "shade_fabric")
    glass = solid_material("M_Bridge_Glass", (0.6, 0.72, 0.78), rough=0.05, transmission=0.85)
    poly_roof = solid_material("M_Bridge_Roof", (0.85, 0.88, 0.9), rough=0.25, transmission=0.4)

    names = ["palm_a", "palm_b", "palm_c", "street_light", "jersey_barrier", "shrub"]
    names += [n for n in ("cypress", "broadleaf", "bollard") if os.path.exists(os.path.join(MODEL_DIR, f"{n}.glb"))]
    protos = {k: import_asset(k) for k in names}
    hidden = coll("_Prototypes")
    for p in protos.values():
        hidden.objects.link(p)
    hidden.hide_render = True
    hidden.hide_viewport = True

    cnt = {}

    def k(t):
        cnt[t] = cnt.get(t, 0) + 1
        return cnt[t]

    # Keep-out zones for vegetation/props: bridge deck box and building footprints
    class _P:  # tiny point-in-polygon (Blender's Python has no matplotlib)
        def __init__(self, pts):
            self.p = np.asarray(pts, dtype=np.float64)

        def contains_point(self, q, radius=0.0):
            x, y = q
            P = self.p
            inside = False
            j = len(P) - 1
            for i in range(len(P)):
                xi, yi, xj, yj = P[i, 0], P[i, 1], P[j, 0], P[j, 1]
                if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
                    inside = not inside
                j = i
            if inside or radius <= 0:
                return inside
            a, b = P, np.roll(P, -1, axis=0)
            ab = b - a
            t = np.clip(np.einsum("ij,ij->i", np.array(q) - a, ab) / (np.einsum("ij,ij->i", ab, ab) + 1e-12), 0, 1)
            return bool(np.min(np.linalg.norm(a + ab * t[:, None] - np.array(q), axis=1)) < radius)

    keepout = []
    for o in L["objects"]:
        if o["type"] == "overhead":
            ax = np.asarray(o["axis"], float)
            pr = np.array([-ax[1], ax[0]])
            cc = np.asarray(o["center"][:2])
            hl, hw = o["length"] / 2 + 8.0, max(o["width"], 6.6) / 2 + 1.0
            keepout.append(_P([cc + ax * hl + pr * hw, cc - ax * hl + pr * hw, cc - ax * hl - pr * hw, cc + ax * hl - pr * hw]))
        elif o["type"] == "building":
            keepout.append(_P(o["footprint"]))

    def blocked(x, y):
        return any(kp.contains_point((x, y), radius=0.5) for kp in keepout)

    pole_xy = []
    for o in L["objects"]:
        typ = o["type"]
        cx, cy = o["center"][:2]
        idx, dist = rs.nearest(cx, cy)
        on_road = dist < road_half + 0.4
        gz = rs.z(cx, cy)
        if typ in ("tree", "shrub", "pole", "barrier", "bollard") and blocked(cx, cy):
            continue
        if typ == "wall":
            pl = o["polyline"]
            if min(rs.nearest(p[0], p[1])[1] for p in pl) < road_half + 0.6:
                continue
            extrude_polyline(f"Wall_{k('wall'):03d}", pl, [rs.z(p[0], p[1]) for p in pl], max(1.6, o["height"]), 0.28,
                             plaster, C["walls"], u_tile=3.0, v_tile=max(1.6, o["height"]), cap_mat=conc)
        elif typ == "building":
            poly = o["footprint"]
            zs = [rs.z(p[0], p[1]) for p in poly]
            z0 = min(zs) - 0.5
            if "style" in o:  # measured: open-deck car park vs closed facade, tinted with the camera colour
                tex = "facade_parking" if o["style"] == "open_deck" else "facade_kau"
                fmat = measured_material(f"M_{tex}", tex, o.get("color"), "facade", normal_strength=1.2)
                vt = 3.2 if o["style"] == "open_deck" else 3.6
            else:
                fmat, vt = facade, 3.6
            prism(f"Building_{k('bld'):03d}", poly, z0, max(zs) + max(4.0, o["height"]), fmat, C["buildings"],
                  u_tile=3.6, v_tile=vt, roof_mat=conc)
        elif typ == "canopy":
            ax = np.asarray(o["axis"], float)
            pr = np.array([-ax[1], ax[0]])
            Lc, Wc = o["length"], max(o["width"], 4.5)
            rz = gz + max(2.6, min(o.get("roof_z", 3.2), 4.5))
            nid = k("canopy")
            measured_c = "color" in o or "markings" in L
            steel = measured_material("M_Shade_Steel", "metal_galv", o.get("color"), "steel", metallic=0.8) if measured_c else galv
            roof_m = steel if measured_c else fabric
            posts = np.arange(-Lc / 2, Lc / 2 + 0.01, 5.0)
            for a in posts:
                for b in (-Wc / 2 + 0.3, Wc / 2 - 0.3):
                    p = np.asarray(o["center"][:2]) + ax * a + pr * b
                    obox(f"Canopy_{nid:02d}_Post", p, ax, 0.18, 0.18, rs.z(*p) - 0.1, rz, steel if measured_c else galv, C["props"])
            if measured_c:  # car-park shade frame: X bracing between posts + beams (as seen in the KAU captures)
                for b in (-Wc / 2 + 0.3, Wc / 2 - 0.3):
                    for a0, a1 in zip(posts[:-1], posts[1:]):
                        p0 = np.asarray(o["center"][:2]) + ax * a0 + pr * b
                        p1 = np.asarray(o["center"][:2]) + ax * a1 + pr * b
                        z0, z1 = rs.z(*p0) + 0.4, rz
                        for (pa, za), (pb, zb) in (((p0, z0), (p1, z1)), ((p0, z1), (p1, z0))):
                            beam(f"Canopy_{nid:02d}_Brace", (pa[0], pa[1], za), (pb[0], pb[1], zb), 0.05, steel, C["props"])
                    pa = np.asarray(o["center"][:2]) + ax * (-Lc / 2) + pr * b
                    pb = np.asarray(o["center"][:2]) + ax * (Lc / 2) + pr * b
                    beam(f"Canopy_{nid:02d}_Beam", (pa[0], pa[1], rz), (pb[0], pb[1], rz), 0.09, steel, C["props"])
            obox(f"Canopy_{nid:02d}_Roof", o["center"], ax, Lc + 0.6, Wc + 0.6, rz, rz + 0.08, roof_m, C["props"], u_tile=4.0)
        elif typ == "overhead":
            build_bridge(o, rs, C, conc, galv, glass, poly_roof)
        elif typ == "pier":
            if on_road:
                continue
            ov = [q for q in L["objects"] if q["type"] == "overhead"]
            top = gz + (ov[0]["clearance"] if ov else o["height"])
            obox(f"Bridge_Pier_{k('pier'):02d}", o["center"], o["axis"], min(max(o["length"], 0.8), 3.0),
                 min(max(o["width"], 0.8), 2.0), gz - 0.5, top, conc, C["bridge"])
        elif typ == "tree":
            if on_road:
                continue
            sp = o.get("species", "palm")
            if sp not in ("cypress", "broadleaf") or sp not in protos:
                sp = "palm"
            if sp == "palm":
                kind = rng.choice(["palm_a", "palm_b", "palm_c"])
                nominal = {"palm_a": 10.0, "palm_b": 9.0, "palm_c": 11.0}[kind]
                h = float(np.clip(o["height"], 4.5, 14.0))
                sx = sy = h / nominal
            elif sp == "cypress":
                kind, h = "cypress", float(np.clip(o["height"], 5.0, 20.0))
                sx = sy = float(np.clip(o.get("crown", 2.5) / 2.4, 0.7, 1.6))
            else:
                kind, h = "broadleaf", float(np.clip(o["height"], 3.0, 13.0))
                sx = sy = float(np.clip(o.get("crown", 5.0) / 5.8, 0.6, 1.7))
            sz = h / {"cypress": 12.0, "broadleaf": 8.0}.get(kind, nominal if sp == "palm" else 10.0)
            instance(protos[kind], f"Vegetation_{sp.capitalize()}_{k('tree'):03d}", (cx, cy, gz), rng.uniform(0, 2 * math.pi),
                     (sx * rng.uniform(0.9, 1.1), sy * rng.uniform(0.9, 1.1), sz), C["vegetation"])
        elif typ == "shrub":
            if on_road:
                continue
            sc = float(np.clip(o["height"] / 1.2, 0.6, 1.5))
            ax = np.asarray(o["axis"], float)
            nb = max(1, int(round(o.get("length", 1.2) / 1.4)))  # hedge rows -> several bushes, never one stretched
            for b in range(nb):
                p = np.asarray(o["center"][:2]) + ax * ((b - (nb - 1) / 2) * 1.4)
                if rs.nearest(*p)[1] < road_half + 0.4:
                    continue
                instance(protos["shrub"], f"Vegetation_Shrub_{k('shrub'):03d}", (p[0], p[1], rs.z(*p)),
                         rng.uniform(0, 6.28), (sc * rng.uniform(0.85, 1.15),) * 2 + (sc,), C["vegetation"])
        elif typ == "bollard":
            if on_road or "bollard" not in protos:
                continue
            instance(protos["bollard"], f"Pole_Bollard_{k('bollard'):03d}", (cx, cy, gz), 0.0, 1.0, C["props"])
        elif typ == "pole":
            if on_road:
                continue
            pole_xy.append((cx, cy))
            place_light(protos["street_light"], rs, cx, cy, gz, f"Pole_Light_{k('pole'):03d}", C["props"])
        elif typ == "barrier":
            if on_road:
                continue
            ax = np.asarray(o["axis"], float)
            nb = max(1, int(round(o["length"] / 3.0)))
            for b in range(nb):
                p = np.asarray(o["center"][:2]) + ax * ((b - (nb - 1) / 2) * 3.02)
                instance(protos["jersey_barrier"], f"Barrier_Jersey_{k('barrier'):03d}", (p[0], p[1], rs.z(*p)),
                         math.atan2(ax[1], ax[0]), 1.0, C["props"])
    return protos, pole_xy, cnt


def beam(name, p0, p1, radius, mat, collection, verts=8):
    """Cylinder between two 3D points (braces, hangers, arch ribs)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    dv = p1 - p0
    ln = float(np.linalg.norm(dv))
    if ln < 1e-3:
        return None
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=ln, location=tuple((p0 + p1) / 2))
    cyl = bpy.context.active_object
    cyl.rotation_mode = "QUATERNION"
    cyl.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(tuple(dv / ln)))
    cyl.name = name
    cyl.data.materials.append(mat)
    for cc in list(cyl.users_collection):
        cc.objects.unlink(cyl)
    collection.objects.link(cyl)
    return cyl


def place_light(proto, rs, x, y, gz, name, collection):
    i, _ = rs.nearest(x, y)
    tx, ty = rs.cl[i, 0] - x, rs.cl[i, 1] - y
    return instance(proto, name, (x, y, gz), math.atan2(ty, tx), 1.0, collection)


def build_arch_bridge(o, rs, C, conc, glass):
    """Measured tied-arch footbridge: one steel arch rib (apex / span / centre from the LiDAR fit) in the walkway
    plane, vertical hangers, and an enclosed box walkway (solid lower panels, glazed band, metal roof)."""
    arc = o["arch"]
    ax = np.asarray(o["axis"], float)
    ax /= np.linalg.norm(ax)
    pr = np.array([-ax[1], ax[0]])
    c = np.asarray(o["center"][:2])
    gz = rs.z(*c)
    steel = measured_material("M_Bridge_Steel", "metal_galv", o.get("color"), "steel", metallic=0.85)
    panel = measured_material("M_Bridge_Panel", "metal_galv", o.get("color"), "concrete", metallic=0.4)
    Lb = float(o["length"]) + 4.0
    Wb = float(np.clip(o["width"], 3.5, 6.0))
    zc = gz + float(o["clearance"])
    deck_t, wall_h = 0.7, 2.7
    obox("Bridge_Deck", c, ax, Lb, Wb, zc, zc + deck_t, conc, C["bridge"], u_tile=3.0)
    zt = zc + deck_t
    for side in (-1, 1):
        p = c + pr * side * (Wb / 2 - 0.06)
        tag = "L" if side > 0 else "R"
        obox(f"Bridge_Panel_{tag}", p, ax, Lb, 0.12, zt, zt + 1.0, panel, C["bridge"], u_tile=2.0)
        obox(f"Bridge_Glazing_{tag}", p, ax, Lb, 0.04, zt + 1.0, zt + 2.3, glass, C["bridge"])
        obox(f"Bridge_Fascia_{tag}", p, ax, Lb, 0.14, zt + 2.3, zt + wall_h, panel, C["bridge"], u_tile=2.0)
        for a in np.arange(-Lb / 2, Lb / 2 + 0.01, 3.0):
            obox(f"Bridge_Mullion_{tag}", p + ax * a, ax, 0.1, 0.16, zt, zt + wall_h, steel, C["bridge"])
    obox("Bridge_Roof", c, ax, Lb + 0.4, Wb + 0.4, zt + wall_h, zt + wall_h + 0.25, panel, C["bridge"], u_tile=2.0)
    # arch rib: circle through both springings (ground level) and the measured apex
    half, f = 0.5 * float(arc["span_m"]), float(arc["apex_m"])
    R = (half * half + f * f) / (2 * f)
    zcen = gz + f - R
    uc = c + ax * float(arc.get("center_offset_m", 0.0))
    th0 = math.asin(min(1.0, half / R))
    n_seg = 48
    pts = []
    for i in range(n_seg + 1):
        th = -th0 + 2 * th0 * i / n_seg
        u = R * math.sin(th)
        p = uc + ax * u
        pts.append((p[0], p[1], zcen + R * math.cos(th)))
    for i in range(n_seg):
        beam(f"Bridge_ArchRib_{i:02d}", pts[i], pts[i + 1], 0.42, steel, C["bridge"], verts=12)
    for end in (pts[0], pts[-1]):
        obox("Bridge_ArchFooting", end[:2], ax, 2.2, 2.2, rs.z(end[0], end[1]) - 0.5, rs.z(end[0], end[1]) + 0.6, conc, C["bridge"])
    # hangers wherever the rib is above the walkway roof and over the deck
    top = zt + wall_h + 0.25
    for a in np.arange(-Lb / 2 + 1.5, Lb / 2 - 1.4, 3.0):
        u = (c + ax * a - uc) @ ax
        if abs(u) >= R:
            continue
        zr = zcen + math.sqrt(R * R - u * u)
        if zr > top + 0.8:
            p = c + ax * a
            beam("Bridge_Hanger", (p[0], p[1], top), (p[0], p[1], zr - 0.3), 0.05, steel, C["bridge"])


def build_bridge(o, rs, C, conc, galv, glass, roof):
    if o.get("arch", {}).get("is_arch"):
        return build_arch_bridge(o, rs, C, conc, glass)
    ax = np.asarray(o["axis"], float)
    ax /= np.linalg.norm(ax)
    pr = np.array([-ax[1], ax[0]])
    c = np.asarray(o["center"][:2])
    gz = rs.z(*c)
    Lb = float(o["length"]) + 4.0
    Wb = float(np.clip(o["width"], 3.5, 6.0))
    zc = gz + float(o["clearance"])
    deck_t = 0.9
    obox("Bridge_Deck", c, ax, Lb, Wb, zc, zc + deck_t, conc, C["bridge"], u_tile=3.0)
    zt = zc + deck_t
    # glass parapets + steel handrails along both long edges
    for side in (-1, 1):
        p = c + pr * side * (Wb / 2 - 0.05)
        obox(f"Bridge_Glass_{'L' if side > 0 else 'R'}", p, ax, Lb, 0.03, zt, zt + 1.1, glass, C["bridge"])
        obox(f"Bridge_Rail_{'L' if side > 0 else 'R'}", p, ax, Lb, 0.08, zt + 1.1, zt + 1.16, galv, C["bridge"])
    # covered walkway: steel ribs every 3 m arching across the deck + translucent roof panels
    rise = float(np.clip(o.get("top", zc + 5.0) - (o["clearance"] + deck_t), 2.6, 4.2))
    n_rib = int(Lb // 3.0) + 1
    seg = 10
    roof_rows = []
    for r in range(n_rib):
        a = -Lb / 2 + r * Lb / (n_rib - 1)
        pts = []
        for k in range(seg + 1):
            th = math.pi * k / seg
            b = -math.cos(th) * (Wb / 2 - 0.05)
            zz = zt + 0.6 * rise + 0.4 * rise * math.sin(th)
            pts.append(c + ax * a + pr * b)
            pts[-1] = (pts[-1][0], pts[-1][1], zz)
        roof_rows.append(pts)
        for k in range(seg):
            p0, p1 = np.array(pts[k]), np.array(pts[k + 1])
            mid = (p0 + p1) / 2
            dv = p1 - p0
            ln = float(np.linalg.norm(dv))
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.05, depth=ln, location=tuple(mid))
            cyl = bpy.context.active_object
            cyl.rotation_mode = "QUATERNION"
            cyl.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(dv / ln))
            cyl.name = f"Bridge_Rib_{r:02d}_{k:02d}"
            cyl.data.materials.append(galv)
            for cc in list(cyl.users_collection):
                cc.objects.unlink(cyl)
            C["bridge"].objects.link(cyl)
        # posts from deck to arch springing on both sides
        for side in (0, seg):
            p = np.array(pts[side])
            obox(f"Bridge_Post_{r:02d}_{side}", p[:2], ax, 0.12, 0.12, zt, p[2], galv, C["bridge"])
    strip_mesh("Bridge_Roof", roof_rows, [k / seg for k in range(seg + 1)], [r / 3.0 for r in range(n_rib)], roof, C["bridge"])


def build_stair_towers(L, rs, C):
    conc = pbr_material("M_Concrete", "concrete")
    facade = pbr_material("M_Facade_Glass", "facade_glass")
    blds = [np.asarray(o["footprint"]) for o in L["objects"] if o["type"] == "building"]
    n_t = 0
    for o in L["objects"]:
        if o["type"] != "overhead":
            continue
        ax = np.asarray(o["axis"], float)
        ax /= np.linalg.norm(ax)
        c = np.asarray(o["center"][:2])
        for sgn in (-1, 1):
            end = c + ax * sgn * (o["length"] / 2 + 2.0 + 2.5)
            if any(np.min(np.linalg.norm(b - end, axis=1)) < 9.0 for b in blds):
                continue  # deck lands on a building
            gz = rs.z(*end)
            top = rs.z(*c) + o["clearance"] + 0.9 + 3.2
            n_t += 1
            obox(f"Bridge_StairTower_{n_t}", end, ax, 5.0, 6.0, gz - 0.3, top, facade, C["bridge"], u_tile=3.0)
            obox(f"Bridge_StairTower_{n_t}_Roof", end, ax, 5.6, 6.6, top, top + 0.35, conc, C["bridge"])
    return n_t


def build_separator(L, rs, C, c, n, s, lw, rw, block_proto):
    """Measured separator between the carriageways: asphalt gap fill + a line of concrete blocks (KAU: stone blocks,
    user-confirmed) or a curb strip, at the lateral band s4_georef measured."""
    sep = L["road"].get("separator")
    if not sep:
        return 0
    side = 1 if sep.get("side") == "left" else -1
    a, b = float(sep["from_m"]), float(sep["to_m"])
    z = np.asarray(L["road"]["centerline"])[:, 2]
    asphalt = pbr_material("M_Asphalt", "asphalt", normal_strength=0.8)
    rows = []
    for i in range(len(c)):
        e = (lw[i] if side > 0 else rw[i])
        row = [c[i] + n[i] * side * min(e, a), c[i] + n[i] * side * b]
        rows.append([(p[0], p[1], z[i] + 0.001) for p in row] if side < 0 else [(p[0], p[1], z[i] + 0.001) for p in row[::-1]])
    strip_mesh("Road_Separator_Gap", rows, [0.0, (b - a) / 4.0], list(s / 4.0), asphalt, C["road"])
    if sep.get("type") != "barrier_blocks" or block_proto is None:
        return 0
    mid = 0.5 * (a + b)
    n_b, nxt = 0, 1.0
    for i in range(len(c) - 1):
        if s[i] < nxt:
            continue
        p = c[i] + n[i] * side * mid
        d = c[min(i + 1, len(c) - 1)] - c[i]
        instance(block_proto, f"Barrier_Separator_{n_b:03d}", (p[0], p[1], rs.z(*p)), math.atan2(d[1], d[0]), 1.0, C["props"])
        n_b += 1
        nxt = s[i] + 3.05
    return n_b


def add_synthetic_lights(proto, rs, c, n, s, lw, rw, pole_xy, C, spacing=32.0, sides=(1, -1)):
    """Street lights every `spacing` m on alternating sidewalks where LiDAR found none nearby."""
    added = 0
    side = 1
    nxt = 10.0
    for i in range(len(c)):
        if s[i] < nxt:
            continue
        nxt += spacing / 2
        side *= -1
        if side not in sides:
            side = sides[0]
        off = (lw[i] if side > 0 else rw[i]) + 0.3 + 0.6
        p = c[i] + n[i] * side * off
        if any(math.dist(p, q) < 14.0 for q in pole_xy):
            continue
        place_light(proto, rs, p[0], p[1], rs.z(*p) + 0.15, f"Pole_Light_Auto_{added:03d}", C["props"])
        pole_xy.append(tuple(p))
        added += 1
    return added


# ------------------------------------------------------------------------------------------ cameras

def look_at(cam, eye, target):
    cam.location = Vector(eye)
    cam.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()


def render(scene, path, w, h, samples):
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.cycles.samples = samples
    scene.render.filepath = path
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--out-prefix", required=True, help="e.g. runs/X/X -> X_carla.fbx, X_carla.blend, X_map.glb")
    ap.add_argument("--qa-dir", default="")
    ap.add_argument("--render-qa", action="store_true")
    ap.add_argument("--reference-views", default="", help="reference_views.json: render the map from real camera poses")
    ap.add_argument("--chase", action="store_true",
                    help="render the sped-up QCar2 drive video (qa_drive_speedup.mp4) along the whole road")
    ap.add_argument("--video-step-m", type=float, default=0.75, help="metres driven between video frames")
    ap.add_argument("--video-fps", type=int, default=30)
    ap.add_argument("--video-samples", type=int, default=12)
    ap.add_argument("--chase-engine", choices=["cycles", "eevee"], default="cycles",
                    help="cycles is robust headless; eevee needs a stable Vulkan/OpenGL GPU")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--sun-elev", type=float, default=58.0)
    ap.add_argument("--sun-azim", type=float, default=145.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    with open(a.layout, "r", encoding="utf-8") as f:
        L = json.load(f)
    rng = random.Random(a.seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    C = {k: coll(v) for k, v in (("road", "Road"), ("terrain", "Terrain"), ("walls", "Walls"), ("buildings", "Buildings"),
                                 ("bridge", "Bridge"), ("vegetation", "Vegetation"), ("props", "Props"))}

    rs = RoadSurface(L["road"]["centerline"])
    road_half = 0.5 * float(L["road"]["mean_width_m"])
    sep = L["road"].get("separator")
    main_sides = (1, -1) if not sep else ((-1,) if sep.get("side") == "left" else (1,))
    c, n, s, lw, rw = build_road(L, rs, C, sides=main_sides)
    for k, rx in enumerate(L.get("roads_extra", [])):
        # opposite carriageway (reversed centre-line): the main carriageway is on its separator side
        build_road(L, rs, C, road=rx, tag=f"_Opp{k + 1}", sides=main_sides)

    pts = [p[:2] for p in L["road"]["centerline"]] + [o["center"][:2] for o in L["objects"]]
    P = np.asarray(pts)
    ext = float(L.get("terrain", {}).get("extent_m", 40.0))
    lo = np.maximum(P.min(axis=0) - 6, c.min(axis=0) - ext)
    hi = np.minimum(P.max(axis=0) + 6, c.max(axis=0) + ext)
    build_terrain(L, rs, C, (lo[0] - 250, lo[1] - 250, hi[0] + 250, hi[1] + 250), (lo[0], lo[1], hi[0], hi[1]))

    protos, pole_xy, cnt = build_objects(L, rs, C, rng, road_half)
    cnt["stair_towers"] = build_stair_towers(L, rs, C)
    cnt["separator_blocks"] = build_separator(L, rs, C, c, n, s, lw, rw, protos.get("jersey_barrier"))
    cnt["auto_lights"] = add_synthetic_lights(protos["street_light"], rs, c, n, s, lw, rw, pole_xy, C, sides=main_sides)
    print("BUILD_COUNTS", json.dumps(cnt))
    with open(a.out_prefix + "_build.json", "w", encoding="utf-8") as f:
        json.dump({"counts": cnt}, f, indent=2)

    sun = setup_sky(scene, a.sun_elev, a.sun_azim)
    out_dir = os.path.abspath(a.qa_dir) if a.qa_dir else os.path.dirname(os.path.abspath(a.out_prefix))
    blend_out = a.out_prefix + "_carla.blend"
    fbx_out = a.out_prefix + "_carla.fbx"
    glb_out = a.out_prefix + "_map.glb"

    # ---- exports (scene content only: no camera/lights/QCar)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in bpy.data.objects:
        if ob.type == "MESH" and not any(cc.name == "_Prototypes" for cc in ob.users_collection):
            ob.select_set(True)
    bpy.ops.export_scene.fbx(filepath=fbx_out, use_selection=True, global_scale=1.0, apply_unit_scale=True,
                             apply_scale_options="FBX_SCALE_ALL", axis_forward="-Y", axis_up="Z",
                             mesh_smooth_type="FACE", path_mode="COPY", embed_textures=True, use_mesh_modifiers=True)
    bpy.ops.export_scene.gltf(filepath=glb_out, export_format="GLB", use_selection=True)
    print("exported", fbx_out, glb_out)

    # ---- QA renders
    cam = bpy.data.objects.new("QA_Cam", bpy.data.cameras.new("QA_Cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.clip_end = 1000
    enable_gpu(scene)
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    zc = L["road"]["centerline"]
    ov = [o for o in L["objects"] if o["type"] == "overhead"]
    if ov:
        jb, _ = rs.nearest(*ov[0]["center"][:2])
    else:
        jb = int(0.8 * len(c))
    if a.render_qa:
        # Driver-height road view looking along the street toward the bridge (right lane)
        i0 = max(0, jb - 32)
        i1 = min(len(c) - 1, i0 + 6)
        eye = c[i0] - n[i0] * 2.5
        tgt = c[i1] - n[i1] * 2.0
        cam.data.lens = 24
        look_at(cam, (eye[0], eye[1], zc[i0][2] + 1.5), (tgt[0], tgt[1], zc[i1][2] + 2.2))
        render(scene, os.path.join(out_dir, "qa_road_view.png"), 1600, 900, a.samples)
        # Under-bridge passage view
        i0 = max(0, jb - 9)
        eye = c[i0] - n[i0] * 2.5
        tgt = c[min(len(c) - 1, jb + 4)] - n[min(len(c) - 1, jb + 4)] * 2.0
        look_at(cam, (eye[0], eye[1], zc[i0][2] + 1.4), (tgt[0], tgt[1], zc[i0][2] + 3.2))
        render(scene, os.path.join(out_dir, "qa_bridge_view.png"), 1600, 900, a.samples)
        # Oblique overview of the whole street
        mid = c[len(c) // 2]
        span = float(np.linalg.norm(c[-1] - c[0]))
        eye = mid - n[len(c) // 2] * 0.55 * span + (c[-1] - c[0]) / span * (-0.25 * span)
        cam.data.lens = 28
        look_at(cam, (eye[0], eye[1], zc[len(c) // 2][2] + 0.42 * span), (mid[0], mid[1], zc[len(c) // 2][2]))
        render(scene, os.path.join(out_dir, "qa_overview.png"), 1600, 900, a.samples)
        # Top-down plan
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = span * 1.15
        look_at(cam, (mid[0], mid[1] - 0.01, 120.0), (mid[0], mid[1], 0.0))
        render(scene, os.path.join(out_dir, "qa_topdown.png"), 1600, 900, max(16, a.samples // 2))
        cam.data.type = "PERSP"

    bpy.ops.wm.save_as_mainfile(filepath=blend_out)

    if a.reference_views and os.path.exists(a.reference_views):
        render_reference_views(scene, a.reference_views, out_dir, rs=rs)
    if a.chase:
        render_chase(scene, cam, rs, c, n, s, zc, out_dir, a)
        bpy.ops.wm.save_as_mainfile(filepath=blend_out)
    print("GAME_BUILDER_OK")


def render_reference_views(scene, ref_json, out_dir, scale=0.25, samples=16, rs=None):
    """Render the map from the exact poses of real QCar2 camera frames (equidistant fisheye approximating the
    OpenCV fisheye lens) -> ref_render_<k>.png, compared with the photos in Stage 7."""
    refs = json.load(open(ref_json, encoding="utf-8"))
    cam_d = bpy.data.cameras.new("RefCam")
    cam_o = bpy.data.objects.new("RefCam", cam_d)
    scene.collection.objects.link(cam_o)
    prev_cam, prev = scene.camera, (scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples)
    scene.camera = cam_o
    for k, r in enumerate(refs):
        try:
            cam_d.type = "PANO"
            try:
                cam_d.panorama_type = "FISHEYE_EQUIDISTANT"
                cam_d.fisheye_fov = min(math.pi * 1.1, r["width"] / r["fx"])
            except AttributeError:  # older API
                cam_d.cycles.panorama_type = "FISHEYE_EQUIDISTANT"
                cam_d.cycles.fisheye_fov = min(math.pi * 1.1, r["width"] / r["fx"])
        except Exception as e:
            print("fisheye camera unavailable, using perspective:", e)
            cam_d.type = "PERSP"
            cam_d.angle = 2 * math.atan(r["width"] / (2 * r["fx"]))
        R_wc = np.asarray(r["R_cw"]).T @ np.diag([1.0, -1.0, -1.0])  # OpenCV (x right, y down, z fwd) -> Blender
        M = np.eye(4)
        M[:3, :3] = R_wc
        # the QCar2 camera rides ~0.1 m above the road but the modelled road has a 2 % crown (up to ~0.12 m), so
        # lift the camera clear of the surface or it renders from underneath (LESSONS #32)
        pos = np.asarray(r["C"], float).copy()
        if rs is not None:
            pos[2] = max(pos[2], rs.z(pos[0], pos[1]) + 0.22)
        M[:3, 3] = pos
        from mathutils import Matrix
        cam_o.matrix_world = Matrix(M.tolist())
        scene.render.resolution_x = int(r["width"] * scale)
        scene.render.resolution_y = int(r["height"] * scale)
        scene.cycles.samples = samples
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = os.path.join(out_dir, f"ref_render_{k}.png")
        bpy.ops.render.render(write_still=True)
    scene.camera = prev_cam
    scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples = prev


def _find_winget_ffmpeg():
    """ffmpeg installed by `winget install Gyan.FFmpeg` is not always on Blender's PATH."""
    import glob
    root = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages")
    hits = sorted(glob.glob(os.path.join(root, "*FFmpeg*", "*", "bin", "ffmpeg.exe")))
    return hits[-1] if hits else None


def render_chase(scene, cam, rs, c, n, s, zc, out_dir, a):
    """Sped-up drive: QCar2 in the right lane over the whole measured road, one frame every
    --video-step-m metres, chase cam 1.6 m behind / 0.75 m above. Real speed is ~4 m/s, so the
    video plays at (step * fps / 4)x real time."""
    car = import_asset("qcar2")
    scene.collection.objects.link(car)
    fps = int(a.video_fps)
    s_first, s_last = 2.0, float(s[-1]) - 7.0
    n_fr = max(2, int((s_last - s_first) / a.video_step_m) + 1)
    scene.frame_start, scene.frame_end = 1, n_fr
    scene.render.fps = fps
    lane = -2.6
    print(f"DRIVE_VIDEO frames={n_fr} length={s_last - s_first:.0f}m speedup={a.video_step_m * fps / 4.0:.1f}x")

    def pose(sv):
        sv = float(np.clip(sv, 0, s[-1] - 0.01))
        i = int(np.searchsorted(s, sv) - 1)
        i = max(0, min(i, len(s) - 2))
        f = (sv - s[i]) / max(s[i + 1] - s[i], 1e-6)
        p = c[i] * (1 - f) + c[i + 1] * f + (n[i] * (1 - f) + n[i + 1] * f) * lane
        zz = zc[i][2] * (1 - f) + zc[i + 1][2] * f
        d = c[i + 1] - c[i]
        return np.array([p[0], p[1], zz]), math.atan2(d[1], d[0])

    cam.data.lens = 26
    for fr in range(1, n_fr + 1):
        sv = s_first + a.video_step_m * (fr - 1)
        p, yaw = pose(sv)
        car.location = tuple(p + np.array([0, 0, 0.012]))
        car.rotation_euler = (0, 0, yaw)
        car.keyframe_insert("location", frame=fr)
        car.keyframe_insert("rotation_euler", frame=fr)
        pb, yb = pose(sv - 1.6)
        pa, _ = pose(sv + 6.0)
        eye = pb + np.array([0, 0, 0.75])
        cam.location = tuple(eye)
        cam.rotation_euler = (Vector(tuple(pa + np.array([0, 0, 0.35]))) - Vector(tuple(eye))).to_track_quat("-Z", "Y").to_euler()
        cam.keyframe_insert("location", frame=fr)
        cam.keyframe_insert("rotation_euler", frame=fr)
    scene.render.resolution_x, scene.render.resolution_y = 960, 540
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(a.video_samples)
    scene.cycles.use_denoising = True
    if a.chase_engine == "eevee":
        for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = eng
                break
            except Exception:
                continue
        try:
            scene.eevee.taa_render_samples = 32
            scene.eevee.use_shadows = True
            scene.eevee.use_raytracing = True
        except Exception:
            pass
    # Blender 5.x: render PNG frames, then encode H.264 with ffmpeg (or OpenCV as a fallback)
    frames_dir = os.path.join(out_dir, "_chase_frames")
    os.makedirs(frames_dir, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = os.path.join(frames_dir, "f_")
    bpy.ops.render.render(animation=True)
    mp4 = os.path.join(out_dir, "qa_drive_speedup.mp4")
    import shutil
    import subprocess
    ff = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or _find_winget_ffmpeg()
    if ff:
        subprocess.run([ff, "-y", "-framerate", str(fps), "-i", os.path.join(frames_dir, "f_%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4], check=True)
        shutil.rmtree(frames_dir, ignore_errors=True)
    else:
        print("ffmpeg not on PATH: frames left in", frames_dir, "(encode with scripts or ffmpeg later)")
        mp4 = frames_dir
    scene.render.filepath = mp4
    print("rendered chase", scene.render.filepath)


if __name__ == "__main__":
    main()
