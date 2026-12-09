"""Seamless 1024x1024 Outdoor KAU Campus PBR Texture Generator."""

import os
import numpy as np
from PIL import Image


def _tileable_noise(rng, size, coarse=16, fine_w=0.35):
    grid = rng.random((coarse, coarse), dtype=np.float32)
    up = np.asarray(Image.fromarray((grid * 255).astype(np.uint8)).resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    fine = rng.random((size, size), dtype=np.float32)
    return np.clip((1.0 - fine_w) * up + fine_w * fine, 0.0, 1.0)


def generate_outdoor_textures(out_dir, size=1024, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Asphalt Road Albedo + Roughness
    n1 = _tileable_noise(rng, size, 24, 0.55)
    n2 = _tileable_noise(rng, size, 96, 0.65)
    asph = np.empty((size, size, 3), dtype=np.float32)
    asph[:, :, 0] = 58.0 + (n1 - 0.5) * 18.0 + (n2 - 0.5) * 20.0
    asph[:, :, 1] = 60.0 + (n1 - 0.5) * 18.0 + (n2 - 0.5) * 20.0
    asph[:, :, 2] = 64.0 + (n1 - 0.5) * 18.0 + (n2 - 0.5) * 20.0
    flecks = rng.random((size, size))
    asph[flecks < 0.03] = np.array([35.0, 36.0, 38.0])
    asph[flecks > 0.97] = np.array([105.0, 106.0, 108.0])
    Image.fromarray(np.clip(asph, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, "asphalt_albedo.png"))
    rough_a = np.clip((0.72 + (n1 - 0.5) * 0.16) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(rough_a, mode="L").save(os.path.join(out_dir, "asphalt_roughness.png"))

    # 2. Sidewalk Concrete Interlock Pavers
    yy, xx = np.mgrid[0:size, 0:size]
    step = size // 8
    grout = ((xx % step) < 3) | ((yy % step) < 3)
    npav = _tileable_noise(rng, size, 32, 0.45)
    pav = np.empty((size, size, 3), dtype=np.float32)
    pav[:, :, 0] = 192.0 + (npav - 0.5) * 20.0
    pav[:, :, 1] = 183.0 + (npav - 0.5) * 18.0
    pav[:, :, 2] = 166.0 + (npav - 0.5) * 16.0
    pav[grout] = np.array([138.0, 132.0, 120.0])
    Image.fromarray(np.clip(pav, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, "sidewalk_paver_albedo.png"))

    # 3. KAU Campus Warm Sandstone Architectural Facade + subtle horizontal panel joints
    nw = _tileable_noise(rng, size, 16, 0.35)
    wall = np.empty((size, size, 3), dtype=np.float32)
    wall[:, :, 0] = 216.0 + (nw - 0.5) * 16.0
    wall[:, :, 1] = 202.0 + (nw - 0.5) * 14.0
    wall[:, :, 2] = 178.0 + (nw - 0.5) * 12.0
    j_row = (yy % (size // 4)) < 4
    j_col = (xx % (size // 2)) < 3
    wall[j_row | j_col] = np.array([168.0, 156.0, 138.0])
    Image.fromarray(np.clip(wall, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, "kau_sandstone_wall_albedo.png"))

    # 4. Flat Campus Roof Membrane
    nr = _tileable_noise(rng, size, 24, 0.5)
    roof = np.empty((size, size, 3), dtype=np.float32)
    roof[:, :, 0] = 172.0 + (nr - 0.5) * 18.0
    roof[:, :, 1] = 168.0 + (nr - 0.5) * 18.0
    roof[:, :, 2] = 162.0 + (nr - 0.5) * 18.0
    Image.fromarray(np.clip(roof, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, "kau_roof_albedo.png"))
