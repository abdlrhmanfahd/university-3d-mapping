# Game-Ready Outdoor CARLA Map (`pipeline_game.py`)

Turns a KAU street capture (QCar2 + Livox Mid-360 + FAST-LIO2) into a clean, **drivable 360° CARLA map**
built from real game assets — flat cambered road, curbs and sidewalks, vertical textured buildings,
a passable pedestrian bridge, palms, street lights and Jersey barriers — instead of a foggy 3DGS
splat or tilted point-cloud blocks.

| Road view (driver height) | Bridge (passable, ~5 m clearance) |
| :---: | :---: |
| ![road](images/game_road_view.jpg) | ![bridge](images/game_bridge_view.jpg) |
| **Overview** | **Top-down (orthographic)** |
| ![overview](images/game_overview.jpg) | ![topdown](images/game_topdown.jpg) |

The **geometry is measured** (road centre-line, widths and elevation, building footprints and heights,
bridge deck and piers, tree/pole positions all come from the LiDAR map); the **appearance is procedural**
(PBR textures and models in [`assets/`](../assets/README.md)).

---

## 1. Quick start

```powershell
# Uses the cached Stage-0 SLAM extraction (raw_map.pcd + mat_pre.txt) - never re-runs the 20-min SLAM unless --allow-slam
python pipeline_game.py --session sessions\Campus_Street --run-name KAU_Campus_Street_Game

# Explicit inputs
python pipeline_game.py --cloud runs\KAU_Campus_Street_01\extracted_bag\raw_map.pcd `
                        --trajectory runs\KAU_Campus_Street_01\extracted_bag\mat_pre.txt `
                        --run-name KAU_Campus_Street_Game

# Re-run only the Blender build + package (checkpoints skip finished stages)
python pipeline_game.py --session sessions\Campus_Street --run-name KAU_Campus_Street_Game --from-stage 6 --force

# Add the sped-up QCar2 drive video over the whole road (CPU Cycles, ~180 frames)
python pipeline_game.py --session sessions\Campus_Street --run-name KAU_Campus_Street_Game --from-stage 6 --force --chase
```

The same pipeline is reachable from:

* **`pipeline.py`** — when the config says `outdoor_builder: game` (default in `config/kau_outdoor.yaml`) or with `--builder game`.
  `--builder blocks` keeps the legacy `s4_outdoor_mesh` + `s6_blender_fbx` path.
* **Web UI** (`python app.py` → `http://127.0.0.1:5055`) — *Output* → **Game-ready CARLA map**, with *sped-up drive video*,
  *Force re-run* and *Allow SLAM* switches. Finished runs show the FBX/GLB/XODR/ZIP downloads, QA renders and the drive video.

`find_cached_slam()` looks for `raw_map.pcd` + `mat_pre.txt` in `<run>/extracted_bag`, then in any `runs/*/extracted_bag`
whose `stage0_nurec_bag_cmd.txt` references the session, then inside the session folder itself.

## 2. Outputs (`runs/<run-name>/`)

| File | Content |
| --- | --- |
| `<run>_carla.fbx` | CARLA import mesh (embedded textures, CARLA layer names, 1 unit = 1 m, Z-up) |
| `<run>.xodr` | OpenDRIVE 1.4 road matching the mesh (1 lane each way, measured lane width) |
| `<run>_CARLA_Package.zip` | FBX + XODR + `<run>_package.json` + layout + trajectory + `QA_REPORT.md` + QA renders + `carla_drive_test.py` + `SERVER_SETUP.md` + this guide |
| `<run>_map.glb` | Same scene as glTF for quick viewing (Windows 3D Viewer, three.js, Blender) |
| `<run>_carla.blend` | Editable Blender scene (prototypes, cameras, sun/sky) |
| `scene_layout.json` | Measured layout: road centre-line/widths/stations, sidewalk, terrain, typed objects |
| `layout_preview.png` | 2D plot of the layout over the map (fast sanity check before Blender) |
| `qa_road_view.png`, `qa_bridge_view.png`, `qa_overview.png`, `qa_topdown.png` | Cycles QA renders |
| `qa_drive_speedup.mp4` | (with `--chase`) sped-up QCar2 drive along the whole road, chase cam |
| `qa_gates.json` | automatic QA gate results (PASS/FAIL per gate) |
| `QA_REPORT.md` | **Verdict** + gate table, then leveling, SLAM-guard, layout and build statistics |
| `origin_offset.json` | Rotation + offset from the SLAM frame to the map frame (for re-projecting new data) |
| `manifest.json` | Stage checkpoints (`g1_level` … `g7_package`) |

## 3. Stages

| # | Key | Module | What it does |
| --- | --- | --- | --- |
| 1 | `g1_level` | `pipeline/stages/s1_ingest_level.py` | SLAM integrity guard + trajectory-corridor leveling (§4) |
| 2 | `g2_denoise` | `s2_denoise.py` | voxel + SOR denoise (CloudCompare CLI or NumPy) |
| 3 | `g3_segment` | `s3_outdoor_segment.py` | DTM, road/sidewalk/building/vegetation split, dynamic-object removal |
| 4 | `g4_layout` | `s4_game_layout.py` | road model + object classification → `scene_layout.json` (§5) |
| 5 | `g5_xodr` | `s5_opendrive.py` | OpenDRIVE from the layout centre-line (Y flipped to OpenDRIVE convention) |
| 6 | `g6_blender` | `pipeline/blender_game_builder.py` (headless Blender) | assets → scene → FBX/GLB/.blend + QA renders (+ chase) (§6) |
| 7 | `g7_package` | `pipeline/game_map.py` | automatic QA gates → `QA_REPORT.md` + `_CARLA_Package.zip` |

## 4. Ground leveling and SLAM integrity

### Why the old leveling failed
The previous Stage 1 fit one RANSAC plane to the lowest points of the **whole** map. Outdoors the lowest
returns are parking decks, ramps and roofs seen from below a bridge, so the "ground" plane was tilted and
buildings leaned. On the KAU drive it was worse: **FAST-LIO2 broke down at t ≈ 430 s** — Z jumped 12 m and
then drifted 20 m — and the return leg was 3 m off the outbound leg. A plane through that geometry cannot be level.

### Trajectory-corridor leveling (`method: trajectory_corridor`)
1. **Coarse normal** — SVD of the driven path (if it is planar enough) or FAST-LIO2's gravity estimate from `mat_pre.txt`.
2. **Corridor** — densify the path and keep LiDAR returns within `corridor_xy_m` (±3 m) laterally and
   `corridor_z_m` (1.5 m) below the sensor: those are the road the car drove on.
3. **Refine** — RANSAC (normals within 12° of vertical) + SVD on those returns, rotate, repeat up to `refine_iters`.
4. **Idempotent** — if the residual tilt is below `noop_tilt_deg` (0.25°) the rotation is identity, so re-running Stage 1 on
   a leveled cloud changes nothing.
5. Z offset = median corridor ground, so **the road sits at Z ≈ 0**.

KAU Campus_Street: coarse 29.2° (gravity) → final **22.88°** tilt, converging 6.36° → 0.068° → 0.012°.

### SLAM integrity guard (`slam_guard`)
FAST-LIO2's `raw_map.pcd` is written in scan order, so map chunks can be matched to trajectory poses by index
(`map_points_to_poses`). The guard marks poses with

* a vertical **jump** > `jump_m` (1.5 m) within 1.5 s,
* a sustained **grade** > `max_grade` (12 %) over `grade_window_m`,
* a **revisit inconsistency**: within 6 m (XY) of a pose ≥ 30 s earlier but > 0.8 m different in Z,

then keeps the longest consistent segment and drops the map points recorded outside it. It runs twice: once in
the gravity frame and again after leveling. On KAU: pass 1 kept t = 0–407 s, pass 2 kept **t = 0–330 s (181 m of
road, 7.96 M points)**. The return leg is cropped. That is the right call: it is the same street seen 3 m higher.

## 5. Layout extraction (`s4_game_layout.py`)

* **Road model** — the trajectory is resampled at 1 m, U-turns are cut (>120° heading change over 14 m) and curved
  ends trimmed. Road edges come from a lateral histogram of road returns at every `road_station_m`. Widths are clipped to
  median ± 0.6 m and smoothed. The centre-line is shifted to the true road middle so both halves are equal.
  Station heights are re-measured from road returns. KAU: **142 m × 12.0 m**, lane width 5.98 m.
* **Terrain** — a *road-extension surface* (IDW of the 6 nearest station heights). A free DTM does not work here because the low
  sensor sees the lower parking decks and roofs. Object heights (HAG) are measured from this surface.
* **Objects** on a 0.3 m grid, by rule:

| Class | Rule |
| --- | --- |
| `overhead` (bridge deck) | returns ≥ 4 m **and none** in 2.2–4 m (vertical-gap test), component spans across the road, limited to the dominant road-crossing station block |
| `pier` | tall narrow columns under the deck |
| `building` | large tall components → chain of oriented 16 m blocks with measured heights (no self-intersecting polygons) |
| `wall`, `barrier`, `canopy` | long thin / low linear / raised flat-roof shapes |
| `tree`, `shrub`, `pole` | compact vegetation clusters; poles with ≥ 25 crown points are reclassified as trees; dedupe at 3 m / 2.5 m |

KAU counts: 15 building blocks, 88 trees, 81 shrubs, 33 walls, 18 poles, 4 canopies, 1 bridge deck (27 × 12 m, 5.07 m clearance), 5 piers, 2 barriers.

![layout](images/game_layout_preview.png)

## 5b. Measured appearance (`s4_appearance.py`) — no manual styling

Code does not "understand" photos, so appearance is **measured**:

| What | How it is measured | Result on KAU |
| --- | --- | --- |
| Real colours | LiDAR points projected into the QCar2 fisheye frames (FAST-LIO pose + `calib_final.json`, z-buffer occlusion, ~116 frames), weighted mean over views, white-balanced on the asphalt | 65 % of points coloured; dawn cast removed (gains 1.66/1.90/1.73) |
| Bridge type | upper envelope of returns along the bridge axis, traced from the crown outward, circle fit | steel arch, apex 18.7 m, span ≈ 75 m |
| Tree species | vertical distribution of crown returns (slenderness, fraction of points in the top third, trunk radius) | 32 palm, 13 cypress, 37 broadleaf |
| Bollards | objects < 0.7 m wide and < 1.4 m tall | 27 |
| Road markings | narrow high-intensity LiDAR bands (≥ 1.4× neighbours, not on the vehicle's own track); faded paint rendered faded | 3 faint lines |
| Building type | LiDAR returns found > 1.5 m inside the footprint → open-deck car park; floors = height / 3.2 m | 14 open-deck, 1 closed |

Colours are clamped to plausible albedos (facades near-neutral, because sky light tints vertical walls). If no camera
frames are found, everything falls back to neutral defaults. Outputs: `appearance.json`, `camera_colour.npz`,
`reference_views.json`.

**Automatic realism check:** Stage 6 renders the map from 3 real camera poses with a fisheye lens, and Stage 7 writes
`qa_reference_compare.png` (photo next to render) plus the `reference_colour_dE` gate (mean CIE76 colour difference
below the horizon).

> Never read colour from the point cloud's RGB fields: FAST-LIO / CloudCompare store an intensity colour map there
> (LESSONS_LEARNED #30).

## 5c. Geo-reference (OpenStreetMap) {#geo-reference}

`s4_georef.py` reads the session's `map.osm`. It uses OSM for the street's **direction, name and surroundings**. It does
**not** guess where along the street the capture sits: the QCar2 has no GPS, and a straight road fits OSM equally well at
every position. On KAU the fit is flat from −240 m to +200 m along a 590 m street, in both directions, so a guess could
be off by hundreds of metres without any warning.

So each **site** needs one input, written once and reused for every later capture of that street: copy
[`geo_anchor.example.json`](geo_anchor.example.json) to `<session>/geo_anchor.json`. A parent folder covers all
sessions below it. Fill in:

| Field | Meaning |
| --- | --- |
| `landmark` | `bridge`, `road_start`, `road_end` (detected by the pipeline) or `drive_start` (first pose of this recording: easiest, "where did you start?") |
| `lat`, `lon` | that landmark's WGS84 position (right-click it in Google Maps → copy coordinates) |
| `drive_bearing_deg` | optional compass bearing you drove (0 = N, 90 = E); settles which way the map faces |
| `hypothesis` | instead of the three fields above: the number of a placement listed in `QA_REPORT.md` |

With an anchor the pipeline:
- rotates the map so +X = east and +Y = north (CARLA's GNSS sensor assumes that frame)
- writes `<geoReference>` (transverse Mercator at the map origin) into the `.xodr`
- names the road from OSM (`Al-Oloum Street`) and names LiDAR buildings that fall inside OSM building outlines
- adds OSM buildings the LiDAR never reached as context blocks (height from `height` or `building:levels`, else 12 m)
- checks the result with the gate `osm_road_fit_rms_m < 8`

Without an anchor, `QA_REPORT.md` says **not geo-referenced** and explains how to enable it. The map is unchanged.

**Shortcut, when OSM is complete enough: pick a number.** On a divided street a U-turn can only happen at a crossover. The pipeline finds the
U-turn in the raw FAST-LIO track and the crossovers between the two OSM carriageways, then lists every placement that
fits: each OSM crossover × each travel direction with road-fit RMS < 8 m. For each one, `QA_REPORT.md` shows where the
bridge would be. Paste those coordinates into Google Maps, see which matches the real bridge, and write
`{"hypothesis": N}` to `<session>/geo_anchor.json`. On KAU this gives 3 options, all fitting OSM to under 2 m. The OSM
data can't tell them apart: side-feature tests come out the same in both directions, and the east-end option lies
outside the OSM extract.
On KAU none of the 3 was right: the crossover the QCar used is missing from OSM (LESSONS #35). So the
candidates are unverified hints, and the bridge's own coordinates remain the reliable input.

Output: `geo_reference.json` (status, origin lat/lon, yaw, PROJ string, road names, RMS, and a `site_anchor` at the bridge
that later captures of the same street can reuse) and `qa_osm_overlay.png` (the map drawn over OSM).

**OSM × LiDAR fusion: each source decides what it measures best**

| Decision | Source | Why |
| --- | --- | --- |
| Position on Earth, orientation | anchor + OSM street | the QCar2 has no GPS |
| Names (street, buildings) | OSM | LiDAR can't read signs |
| One-way? Opposite carriageway exists? Direction | OSM tags (`oneway`, the parallel way of the same street) | topology, not geometry |
| Edges, widths, heights, separator | LiDAR (cm accuracy) | OSM is hand-traced, often 2–10 m off: on KAU the opposite carriageway was 5.4 m off |
| Opposite carriageway's inner edge | LiDAR separator band + the vehicle's own return track (poses before the SLAM failure) | the low LiDAR can't see behind the separator |
| Opposite carriageway's far edge | LiDAR curb band nearest the symmetric width | the strongest band further out is the parking-lot edge |
| Things the LiDAR never reached | OSM (context buildings) | out of sensor range |

Result on KAU: the measured carriageway is one-way eastbound (3 × 3.9 m lanes). Stone-block separator at 5.9–6.7 m. The
opposite carriageway (westbound, 3 × 3.57 m lanes) runs 6.7–17.4 m from our centre-line. Both are in the FBX and the
`.xodr`.

**KAU Al-Oloum Street:** anchored from the user-confirmed drive start (west end, southern carriageway, driving east toward
the Faculty of Computing and IT). Road fit to OSM 1.59 m RMS, map rotated 7.8°. The site anchor for future captures is in
[`sites/kau_al_oloum_street.geo_anchor.json`](sites/kau_al_oloum_street.geo_anchor.json).

## 6. Scene builder (`blender_game_builder.py`)

* **Road** — cambered asphalt with yellow edge lines and a white 3 m / 9 m dashed centre line. Saudi black/yellow
  curbs (0.15 m) and 3 m paver sidewalks on both sides.
* **Terrain** — a single `Terrain_Ground` mesh to ±250 m (parking-asphalt apron near the road, sand beyond), so the horizon is filled in every direction.
* **Buildings** — extruded footprints with the KAU facade and glass material. **Walls**, **canopies** (shade fabric) and **barriers** (Jersey instances).
* **Bridge** — deck, glass parapets, handrails, steel arch ribs, translucent roof and posts, plus the measured piers. A
  stair tower is added at each end that does not land on a building. The road under it stays open (**passable**).
* **Vegetation and furniture** — palm variants (a/b/c), shrubs (hedge rows become several shrubs), street lights from the measured poles
  plus synthetic lights every 32 m where none were seen. Everything is a linked duplicate of a prototype, so it exports compactly.
  Keep-out zones (bridge box, building footprints) stop props from landing on the bridge or inside buildings.
* **Lighting** — Nishita sky + sun (Jeddah midday by default; `--sun-elev/--sun-azim`), AgX *Medium High Contrast*.
* **Exports** — only scene meshes (no camera, sun or QCar) to FBX (embedded textures) and GLB.

CARLA object names: `Road_Road`, `Road_Marking`, `Road_Curb`, `Road_Sidewalk`, `Terrain_*`, `Building_*`, `Wall_*`,
`Bridge_*`, `Vegetation_*`, `Pole_*`, `Barrier_*`. CARLA uses these prefixes to set semantic tags.

Builder CLI (normally called by Stage 6):

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python pipeline\blender_game_builder.py -- `
  --layout runs\KAU_Campus_Street_Game\scene_layout.json --out-prefix runs\KAU_Campus_Street_Game\KAU_Campus_Street_Game `
  --qa-dir runs\KAU_Campus_Street_Game --render-qa --samples 48 [--chase --video-step-m 0.75 --video-fps 30 --video-samples 12]
```

**Drive video**: one frame every `--video-step-m` (0.75 m) along the whole measured road, played at `--video-fps` (30). At a real
speed of about 4 m/s that is about 5.6× real time, ~180 frames. It renders with Cycles: EEVEE crashed headless with `VK_ERROR_DEVICE_LOST` on this laptop.

Blender 5.3 notes: there is no FFMPEG output format, so the video render writes PNG frames and encodes them with `ffmpeg`
(found on PATH, in `FFMPEG_BIN`, or in a WinGet `Gyan.FFmpeg` install). Blender's Python has no matplotlib, so the builder uses its own
point-in-polygon test. Cycles falls back to CPU when no CUDA/OptiX/HIP device exists.

## 7. Configuration (`config/kau_outdoor.yaml`)

```yaml
outdoor_builder: game            # game | blocks
leveling:   {method: trajectory_corridor, corridor_xy_m: 3.0, corridor_z_m: 1.5, refine_iters: 3, noop_tilt_deg: 0.25}
slam_guard: {enabled: true, jump_m: 1.5, max_grade: 0.12, grade_window_m: 25.0, margin_poses: 20}
game_layout:
  road_station_m: 2.0            # road edge sampling step
  sidewalk_width_m: 3.0
  object_cell_m: 0.3             # object raster
  object_min_hag_m: 0.35
  overhead_gap_lo_m: 2.2         # bridge = returns above gap_hi and none in [gap_lo, gap_hi]
  overhead_gap_hi_m: 4.0
  building_block_m: 16.0         # building footprint block length
  crown_min_points: 25           # pole -> tree reclassification
  tree_min_spacing_m: 3.0
blender: {cycles_samples: 48, sun_elevation_deg: 58, sun_azimuth_deg: 145}
```

## 8. Importing into CARLA

1. Copy `<run>_CARLA_Package.zip` to the CARLA 0.9.15 build machine (see `carla/SERVER_SETUP.md`).
2. Unzip into `carla/Import/` and run `make import ARGS="--package=<run>"`. The `<run>_package.json` points at the FBX and
   XODR, with `use_carla_materials: false` so the embedded PBR materials are kept.
3. `make package ARGS="--packages=<run>"`, start the server, then `client.load_world('<run>')`.
4. Smoke test: `python carla_drive_test.py --map <run>` spawns a vehicle on the OpenDRIVE lane with an RGB camera and LiDAR.

Coordinates: the map frame is the leveled LiDAR frame (metres, X/Y centred on the drive, road at Z≈0). `origin_offset.json`
holds the rotation and offset from the original FAST-LIO2 frame. OpenDRIVE uses the same X with Y negated (Unreal is left-handed).

## 9. Automatic QA gates (no manual review needed)

Stage 7 runs `qa_gates()` and writes `qa_gates.json`. The verdict goes at the top of `QA_REPORT.md`, and the CLI exits with
**code 2 when any gate fails**, so automation (and the agent) only has to look at a run when it fails.

| Gate | Requirement | What it catches |
| --- | --- | --- |
| `leveling_converged_deg` | last refine step < 0.10° | tilted map / SLAM ghosts |
| `road_length_m` | ≥ 60 m | over-aggressive U-turn / end trimming |
| `road_width_m` | 5–20 m | lost road edges |
| `road_max_grade` | < 12 % over 10 m | steps, SLAM drift, bad terrain |
| `road_max_bump_m` | < 0.25 m per station | kinks and bumps |
| `bridge_clearance_m` | ≥ 4.5 m (if a bridge exists) | a bridge that blocks the road |
| `buildings` | ≥ 1, heights 2.5–60 m | slabs and towers from bad blocks |
| `vegetation_items` | ≥ 1 | empty scene |
| `render_*` | exists, std > 12, 15 < mean < 235 | blank, black or burnt-out renders |
| `file_fbx`, `file_xodr` | exist, FBX ≥ 1 MB | failed export |
| `reference_render_coverage` | ≥ 0.85 | reference camera under the road or missing geometry |
| `reference_colour_dE` | < 30 | render doesn't match the real photos |
| `osm_road_fit_rms_m` | < 8 m (only when anchored) | anchor or heading wrong |
| `drive_video` | > 0.2 MB (with `--chase`) | failed video |

Every mistake found while building this is logged with its guard in [LESSONS_LEARNED.md](LESSONS_LEARNED.md).

For a first look at a new street, also check the renders by eye:

* road flat at Z≈0, no steps or kinks at the ends (`qa_road_view`)
* buildings vertical and rectilinear, no leaning or self-intersecting roofs (`qa_overview`, `qa_topdown`)
* bridge open underneath with clearance > 4.5 m, nothing on the deck (`qa_bridge_view`)
* real assets, not cones or blocks: palms, lights, curbs, barriers

## 10. Limitations and next steps

* **Return leg cropped** — the guard drops everything after the SLAM failure. Re-running FAST-LIO2 with loop closure, or a
  second capture, would cover the rest of the street.
* **Appearance is procedural** — facades, palms and lights are stand-ins chosen to look like KAU, not photo-textured. CC0
  libraries (Poly Haven, ambientCG) can replace the textures and models in `assets/` without changing the pipeline.
* **Synthetic street lights** are added every 32 m where the LiDAR saw no pole.
* **One road** — the drive covered one street. Junctions would need several drives and an OpenDRIVE junction builder.
* **CPU rendering** — QA renders take about 1 min each and the drive video 30–45 min on this laptop. A CUDA GPU makes this much faster.
