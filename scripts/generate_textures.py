import os
import numpy as np
from PIL import Image

OUT_DIR = r"C:\Users\bodya\Studio\unfold\sessions\carla_export\textures"
SIZE = 1024


def tileable_noise(rng, size, coarse=16, fine_weight=0.35):
    """Generate seamless tileable multi-scale noise in [0, 1]."""
    grid = rng.random((coarse, coarse), dtype=np.float32)
    pil_g = Image.fromarray((grid * 255).astype(np.uint8))
    up = np.asarray(pil_g.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    fine = rng.random((size, size), dtype=np.float32)
    out = (1.0 - fine_weight) * up + fine_weight * fine
    return np.clip(out, 0.0, 1.0)


def generate_floor_terrazzo(rng):
    # 4x4 grid of polished 50x50 cm terrazzo/marble tiles (1 UV = 2m)
    tiles = 4
    step = SIZE // tiles
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    tx = (xx // step) % tiles
    ty = (yy // step) % tiles

    # Subtle alternating cream/warm-gray tile tint like the real QCar2 corridor
    base = np.empty((SIZE, SIZE, 3), dtype=np.float32)
    alt = ((tx + ty) % 2) == 0
    cream = np.array([218.0, 212.0, 200.0], dtype=np.float32)
    warm_gray = np.array([204.0, 202.0, 198.0], dtype=np.float32)
    base[alt] = cream
    base[~alt] = warm_gray

    # Natural multi-scale stone veining
    n1 = tileable_noise(rng, SIZE, coarse=12, fine_weight=0.25)
    n2 = tileable_noise(rng, SIZE, coarse=48, fine_weight=0.45)
    base += (n1[:, :, None] - 0.5) * 18.0 + (n2[:, :, None] - 0.5) * 14.0

    # Add terrazzo stone speckles (dark/tan/white flecks)
    fleck_mask = rng.random((SIZE, SIZE))
    dark_flecks = fleck_mask < 0.035
    tan_flecks = (fleck_mask >= 0.035) & (fleck_mask < 0.065)
    bright_flecks = (fleck_mask >= 0.975)
    base[dark_flecks] = np.array([125.0, 120.0, 114.0], dtype=np.float32)
    base[tan_flecks] = np.array([175.0, 158.0, 138.0], dtype=np.float32)
    base[bright_flecks] = np.array([238.0, 236.0, 232.0], dtype=np.float32)

    # Subtle grout seams every `step` pixels
    grout = ((xx % step) < 3) | ((yy % step) < 3)
    base[grout] = np.array([150.0, 146.0, 140.0], dtype=np.float32)

    albedo = np.clip(base, 0, 255).astype(np.uint8)

    # Polished roughness (~0.16 - 0.28 on tiles, 0.65 on grout)
    rough = 0.16 + n1 * 0.09 + n2 * 0.04
    rough[grout] = 0.65
    rough_u8 = np.clip(rough * 255.0, 0, 255).astype(np.uint8)

    Image.fromarray(albedo, mode="RGB").save(os.path.join(OUT_DIR, "floor_terrazzo_albedo.png"))
    Image.fromarray(rough_u8, mode="L").save(os.path.join(OUT_DIR, "floor_terrazzo_roughness.png"))


def generate_wall_corridor(rng):
    # Blender V=0 is bottom row (SIZE-1), V=1 is top row (0).
    # Lower 40% (V in [0, 0.40], Z = 0..1.2m) -> rows [split_row : SIZE]
    split_row = int(0.60 * SIZE)
    plinth_row = int(0.95 * SIZE)

    n_coarse = tileable_noise(rng, SIZE, coarse=16, fine_weight=0.3)
    n_fine = tileable_noise(rng, SIZE, coarse=64, fine_weight=0.5)

    albedo = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    rough = np.zeros((SIZE, SIZE), dtype=np.float32)

    # Upper painted wall (warm clean off-white matte paint)
    upper = np.array([236.0, 234.0, 228.0], dtype=np.float32)
    albedo[:split_row, :, :] = upper + (n_fine[:split_row, :, None] - 0.5) * 8.0
    rough[:split_row, :] = 0.72 + (n_fine[:split_row, :] - 0.5) * 0.08

    # Lower stone/granite wainscoting (warm taupe/beige with stone grain)
    lower = np.array([146.0, 134.0, 122.0], dtype=np.float32)
    albedo[split_row:, :, :] = (
        lower
        + (n_coarse[split_row:, :, None] - 0.5) * 18.0
        + (n_fine[split_row:, :, None] - 0.5) * 14.0
    )
    # Stone speckles on lower wall
    stone_rng = rng.random((SIZE - split_row, SIZE))
    low_slice = albedo[split_row:, :, :]
    low_slice[stone_rng < 0.04] = np.array([105.0, 96.0, 88.0], dtype=np.float32)
    low_slice[stone_rng > 0.96] = np.array([175.0, 165.0, 152.0], dtype=np.float32)
    rough[split_row:, :] = 0.42 + n_coarse[split_row:, :] * 0.12

    # Horizontal trim molding band at Z = 1.2m boundary
    albedo[split_row - 6 : split_row + 6, :, :] = np.array([98.0, 90.0, 82.0], dtype=np.float32)
    rough[split_row - 6 : split_row + 6, :] = 0.35

    # Vertical subtle panel joints every 256px on lower stone panels
    for col in range(0, SIZE, 256):
        albedo[split_row:, col : col + 2, :] = np.array([112.0, 102.0, 92.0], dtype=np.float32)

    # Dark floor skirting plinth at bottom 5%
    albedo[plinth_row:, :, :] = np.array([62.0, 58.0, 56.0], dtype=np.float32)
    rough[plinth_row:, :] = 0.40

    Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8), mode="RGB").save(
        os.path.join(OUT_DIR, "wall_corridor_albedo.png")
    )
    Image.fromarray(np.clip(rough * 255.0, 0, 255).astype(np.uint8), mode="L").save(
        os.path.join(OUT_DIR, "wall_corridor_roughness.png")
    )


def generate_ceiling_grid(rng):
    tiles = 4
    step = SIZE // tiles
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]

    n_fine = tileable_noise(rng, SIZE, coarse=32, fine_weight=0.6)
    albedo = np.full((SIZE, SIZE, 3), 232.0, dtype=np.float32)
    albedo += (n_fine[:, :, None] - 0.5) * 10.0

    # Acoustic T-bar grid lines
    grid_line = ((xx % step) < 5) | ((yy % step) < 5)
    albedo[grid_line] = np.array([180.0, 182.0, 184.0], dtype=np.float32)

    # Linear LED light strip every 2nd tile band along X
    emission = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    led_strip = (
        ((xx % (step * 2)) >= (step // 2 - 22))
        & ((xx % (step * 2)) <= (step // 2 + 22))
        & ((yy % step) >= 10)
        & ((yy % step) <= step - 10)
    )
    albedo[led_strip] = np.array([255.0, 252.0, 245.0], dtype=np.float32)
    emission[led_strip] = np.array([255.0, 248.0, 232.0], dtype=np.float32)

    Image.fromarray(np.clip(albedo, 0, 255).astype(np.uint8), mode="RGB").save(
        os.path.join(OUT_DIR, "ceiling_grid_albedo.png")
    )
    Image.fromarray(np.clip(emission, 0, 255).astype(np.uint8), mode="RGB").save(
        os.path.join(OUT_DIR, "ceiling_grid_emission.png")
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    generate_floor_terrazzo(rng)
    generate_wall_corridor(rng)
    generate_ceiling_grid(rng)
    for fn in sorted(os.listdir(OUT_DIR)):
        p = os.path.join(OUT_DIR, fn)
        print(f"Generated {fn}: {os.path.getsize(p) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
