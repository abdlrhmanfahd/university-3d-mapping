# University 3D Mapping — QCar2 LiDAR SLAM to CARLA Pipeline

End-to-end 3D indoor mapping pipeline turning a raw **Quanser QCar2** ROS 2 bag (**Livox Mid-360S** + internal IMU + CSI fisheye camera) into a leveled, cleaned, layered point cloud and architectural 3D mesh ready for **Blender PBR texturing** and **CARLA Simulator** deployment.

## Architecture & Pipeline

```text
QCar2 ROS 2 Bag (bag_0.db3, 3.0 GB, 362 s)
   │  ├── /livox/lidar (10.0 Hz CustomMsg, 3,620 msgs, ~29° mount)
   │  ├── /livox/imu   (199.8 Hz Imu, 72,406 msgs)
   │  └── /csi_front/image_raw/compressed (15.0 Hz, 1640×1232)
   ▼
Docker ROS 2 Humble + FAST-LIO2 (config/mid360_hq.yaml)
   │  Stable tracking (0.5/0.5 voxels) + dense_publish_en: true + 10 Hz /map_save
   │  └── Output: 21,531,725 points (658 MB, zero divergence)
   ▼
RANSAC + SVD Leveling & Colorization (scripts/level_pcd_hq.py)
   │  ├── Removes 29.07° sensor mount tilt (floor Z ≈ 0.0 m, ceiling Z ≈ 3.0 m)
   │  ├── Centers X/Y and trims 23,631 extreme outliers (0.11%)
   │  └── Output: 21,508,094 points (389.72 MB PLY / 410 MB CloudCompare BIN)
   ▼
CloudCompare CLI Denoising & Layer Separation (scripts/prepare_carla_layers.py)
   │  ├── 4 cm spatial subsampling + SOR (12, 2.0) → 1,064,148 clean points
   │  ├── Layer split: Floor (157,624) | Walls (604,610) | Ceiling (301,914)
   │  └── Architectural OBJ mesh (1.20 MB, 9,336 faces, 1 unit = 1 m)
   ▼
Blender PBR Materials (using docs/reference_frames/) → CARLA (.fbx)
```

## Key Engineering Highlights

1. **Decoupling Pose Stability from Map Density (`config/mid360_hq.yaml`):**
   Lowering registration voxel sizes (`0.2 / 0.25`) caused odometry divergence mid-corridor (`> 11 km` drift). Keeping FAST-LIO2's stable tracking voxels (`filter_size_surf: 0.5`, `filter_size_map: 0.5`, `point_filter_num: 3`) while enabling `dense_publish_en: true` and 10 Hz accumulation produced **21,531,725 raw-density points** with **zero divergence**.
2. **Automatic 29.07° Mount Tilt Leveling (`scripts/level_pcd_hq.py`):**
   RANSAC plane fitting refined by SVD detected the exact physical Livox Mid-360S mount pitch (`29.07°`) and rotated the entire building via Rodrigues rotation so the floor sits cleanly at `Z = 0.0 m` and the ceiling at `Z ≈ 3.0 m`.
3. **Eliminating Dynamic Walking-Operator Trails (`scripts/prepare_carla_layers.py`):**
   Inspecting initial wall contours at `0.5–2.5 m` caught a continuous double-wall trail down the middle of every corridor caused by the human operator walking behind the QCar2. Extracting structural walls from the **`2.00–2.65 m` upper-wall slice** (above head/furniture height and below ceiling) cleanly eliminated every ghost corridor obstacle while keeping real walls sharp.

## Visual Results

### 1. Live FAST-LIO2 SLAM (RViz), CloudCompare EDL & Leveled 21.5M-Point Cloud (`Session_1`)

| RViz Live FAST-LIO2 SLAM (`t = 113.5 s`) | RViz Full Corridor Loop (`t = 206.9 s`) | CloudCompare v2.13.2 EDL Inspection |
| :---: | :---: | :---: |
| ![RViz Midrun](docs/images/rviz_fastlio_mapping_midrun.png) | ![RViz Full Loop](docs/images/rviz_fastlio_mapping_full_loop.png) | ![CloudCompare EDL View](docs/images/cloudcompare_leveled_edl_view.png) |

![Leveled 21.5M Point Cloud Top and Side View](docs/images/session1_hq_preview.png)

### 2. Clean Architectural Floorplan, Trajectory Sync & Verified Features (`session1_building.obj`)
- **Methodology:** Followed the Camera + LiDAR verified pipeline in [`WORKFLOW.md`](WORKFLOW.md) (`scripts/sync_trajectory_frames.py` + `config/session1_features.json`) so walls, dark wood fire doors, and frameless glass doors match real video frames with zero blind guessing.
- **Floor Slab:** `4,140` triangles (`Z = 0.0 m`)
- **Walls (`Walls`):** `470` solid segments + `15` trajectory-cleared lintels (`1,036` triangles)
- **Wood Fire Doors (`Doors`):** `33` segments (`66` triangles, dark espresso half-leaf doors matching `frame_01440.jpg` & `frame_03615.jpg`)
- **Glass Partitions (`GlassPartitions`):** `10` verified segments (`20` triangles, frameless glass at `Right_Corridor_North_GlassDoor` matching `frame_00720.jpg`)
- **Ceiling Slab:** `4,140` triangles (`Z = 3.0 m`)
- **Total Mesh:** `18,804` vertices, `9,402` faces (`1.21 MB`, `1 unit = 1 meter`)

![Trajectory Synced to Camera Frames](docs/images/trajectory_frame_map.png)
![Architectural Mesh Preview](docs/images/session1_mesh_preview.png)

### 3. Real-World Visual Reference (QCar2 Front CSI Camera)
Captured frames in `docs/reference_frames/` serve as PBR material references for Blender/CARLA (polished terrazzo floor tiles, beige lower wall panels, white upper walls, dark wood fire doors, frameless glass partition, lab benches/stools, and linear LED ceiling strips):

| Corridor & Doors (`frame_00450`) | Mid Corridor (`frame_01350`) | Junction & Signs (`frame_02265`) |
| :---: | :---: | :---: |
| ![Reference 01](docs/reference_frames/frame_01_frame_00450.jpg) | ![Reference 02](docs/reference_frames/frame_02_frame_01350.jpg) | ![Reference 03](docs/reference_frames/frame_03_frame_02265.jpg) |
| **Main Hall (`frame_03165`)** | **Corridor Approach (`frame_04080`)** | **Final Lab (`frame_04980`)** |
| ![Reference 04](docs/reference_frames/frame_04_frame_03165.jpg) | ![Reference 05](docs/reference_frames/frame_05_frame_04080.jpg) | ![Reference 06](docs/reference_frames/frame_06_frame_04980.jpg) |

### 4. Blender PBR Scene, AI Doors Showcase & CARLA FBX Export (`session1_carla.fbx`)
- **Textures (`scripts/generate_textures.py`):** 1024×1024 seamless PBR maps matched to the reference camera photos (polished speckled terrazzo tiles + roughness map, two-tone beige lower stone wainscoting + matte off-white upper walls + roughness map, acoustic ceiling grid + emissive LED strips).
- **Blender 5.3 Headless Scene (`scripts/build_carla_scene.py`):** Solidifies `Walls` (`6 cm`), `Doors` (`5 cm`, dark wood PBR), and `GlassPartitions` (`2.5 cm`, transmissive glass PBR), automatically places **`10` AI-detected semantic doors + steel frames** (`SemanticDoors`, avoiding fire-door zones & trajectory crossings), distributes `25` warm-white corridor/lab `AREA` lights, packs textures, and exports clean `session1_carla.blend` (`3.64 MB`) + `session1_carla.fbx` (`3.79 MB`, embedded textures, `1 unit = 1 m`) ready for CARLA / Unreal Engine import.

#### 4-Angle Semantic Doors & Glass Showcase (`--doors-showcase`)
![4-Angle Semantic Doors Showcase](docs/images/blender_doors_showcase.png)

| Main Left Corridor (Solid Columns) | Top Corridor Dark Wood Fire Door | Right Corridor North Glass Door |
| :---: | :---: | :---: |
| ![Blender Cycles Corridor Render](docs/images/blender_corridor_render.png) | ![Blender Cycles Fire Door Render](docs/images/blender_fire_door_render.png) | ![Blender Cycles Glass Door Render](docs/images/blender_glass_doors_render.png) |

### 5. Stage A & Stage B — 6-DoF LiDAR-Camera Semantic Fusion (`Mask2Former` → 3D)
- **Stage A — Verified 6-DoF Sensor Projection (`scripts/fuse_lidar_camera.py`):** Projects the 1.06M-point cloud into the 363 raw `1640×1232` fisheye camera frames using `calib/calib_final.json` and Z-buffer occlusion handling (`1,060,740 / 1,064,148` points = `99.7%` true-color RGB coverage).
- **Stage B — 2D Semantic Segmentation on Colab + 3D Voting (`notebooks/stage_b_semantic_segmentation.ipynb` + `scripts/fuse_semantic_3d.py`):** Runs `facebook/mask2former-swin-large-ade-semantic` on the raw 2D camera images (never on sparse point renders!), projects 9 semantic classes (`wall`: 584,269 pts, `floor`: 122,158 pts, `ceiling`: 259,083 pts, `door`: 8,578 pts, `glass`: 5,591 pts, `table`: 4,802 pts, `chair`: 9,802 pts) back into 3D, filters `377` dynamic `person` points, and extracts `52` 3D object clusters (`16` doors, `11` glass, `7` tables, `18` chairs in `semantic_objects.json`).
  - 🚀 **Open Stage B Notebook in Google Colab:** https://colab.research.google.com/github/abdlrhmanfahd/university-3d-mapping/blob/main/notebooks/stage_b_semantic_segmentation.ipynb

![6-DoF LiDAR-Camera Projection Verification](docs/images/calib_projection_check.png)
![Fused True-Color Point Cloud](docs/images/rgb_fused_preview.png)
![3D Semantic Point Cloud](docs/images/semantic_3d_preview.png)
![AI Doors and Glass Proof](docs/images/ai_doors_glass_proof.png)

### 6. Final Lab Room Progression (LiDAR Cloud → Architectural Shell → Semantic Furniture Studies)
Comparing the raw LiDAR point cloud of the final lab (`95,247` points showing benches, rolling stools, and the central table) against the clean CARLA architectural shell (`blender_lab_render.png`) and experimental procedural furniture placement from `semantic_objects.json`:

| Final Lab LiDAR Cloud (Top & 3D) | Clean Architectural Shell (CARLA Target) |
| :---: | :---: |
| ![Final Lab LiDAR Point Cloud](docs/images/lab_pointcloud_view.png) | ![Clean Lab Architectural Shell](docs/images/blender_lab_render.png) |

| Semantic Furniture View 1 | Semantic Furniture View 2 (Corner) | Semantic Furniture View 3 (Overhead) |
| :---: | :---: | :---: |
| ![Semantic Lab Render 1](docs/images/blender_lab_semantic_render.png) | ![Semantic Lab Render 2](docs/images/blender_lab_angle2.png) | ![Semantic Lab Render 3](docs/images/blender_lab_angle3.png) |

### 7. Autonomous Navigation Video (`Quanser QCar 2`) & CARLA 0.9.15 Packaging (`UniversityFloor1`)
Everything needed to import and drive inside **CARLA 0.9.15** on Linux/Docker GPU hardware is published on **[GitHub Release `v1.0`](https://github.com/abdlrhmanfahd/university-3d-mapping/releases/tag/v1.0)** alongside [`carla/`](carla/SERVER_SETUP.md), complemented by a photorealistic **Blender Cycles GPU (`OptiX`)** autonomous navigation showcase featuring the official **Quanser QCar 2** (`quanser/qcar2_autoware` `qcar.dae`):

- **Direct Downloads ([Release `v1.0`](https://github.com/abdlrhmanfahd/university-3d-mapping/releases/tag/v1.0)):**
  - 📦 **Cooked CARLA 0.9.15 Map (`214.66 MB`):** [`UniversityFloor1.tar.gz`](https://github.com/abdlrhmanfahd/university-3d-mapping/releases/download/v1.0/UniversityFloor1.tar.gz)
  - 🎬 **1080p QCar 2 Autonomous Drive Video (`26.52 MB`):** [`qcar2_university_drive.mp4`](https://github.com/abdlrhmanfahd/university-3d-mapping/releases/download/v1.0/qcar2_university_drive.mp4)
  - 📁 **Source FBX + OpenDRIVE Package (`3.60 MB`):** [`UniversityFloor1_CARLA_Package.zip`](https://github.com/abdlrhmanfahd/university-3d-mapping/releases/download/v1.0/UniversityFloor1_CARLA_Package.zip)
- **Quick Start (CARLA `0.9.15` Linux / Docker):**
  ```bash
  # 1. Place UniversityFloor1.tar.gz inside CARLA's Import/ directory and import it
  cp UniversityFloor1.tar.gz /path/to/CARLA_0.9.15/Import/
  cd /path/to/CARLA_0.9.15 && ./ImportAssets.sh

  # 2. Launch CARLA directly on UniversityFloor1 (free-fly WASD or run scripts/carla_drive_test.py)
  ./CarlaUE4.sh /Game/UniversityFloor1/Maps/UniversityFloor1/UniversityFloor1
  ```
- **Photorealistic QCar 2 Simulation Highlights:** Rendered `288` frames (`1920×1080`, `24 fps`) at real QCar 2 scale (`0.50 m`) along the `176.8 m` leveled trajectory with ray-cast wall-clearance chase camera, `25` warm ceiling lights, polished terrazzo reflections, and a live HUD displaying **Pose**, **Heading**, **Livox Mid-360S 2D LiDAR BEV hits**, and path progress.

![UniversityFloor1 Quanser QCar 2 Autonomous Navigation Showcase](docs/images/carla_university_showcase.png)

| QCar 2 — Main Corridor Chase & Live 2D LiDAR HUD | QCar 2 — Corridor Return & Ceiling Lighting Reflection |
| :---: | :---: |
| ![QCar 2 Corridor Chase](docs/images/qcar2_corridor_chase.png) | ![QCar 2 Corridor Turn](docs/images/qcar2_corridor_turn.png) |

### 8. Automated Outdoor (KAU Campus) & Indoor Pipeline (`pipeline.py`)
To turn any new raw outdoor **King Abdulaziz University (KAU)** or indoor scan (ROS 2 bag `.db3`/`.mcap` or prebuilt `.pcd`/`.ply`/`.las`) into a CARLA-ready FBX + OpenDRIVE `.xodr` + QA package in **one command**:

```powershell
# Prebuilt point cloud (.pcd / .ply / .las) -> Outdoor KAU CARLA 0.9.15 Package
python pipeline.py `
  --config config/kau_outdoor.yaml `
  --input path\to\kau_scan.ply `
  --trajectory path\to\trajectory.csv `
  --run-name KAU_Campus_01

# Raw ROS 2 Bag (.db3 / .mcap) -> Docker FAST-LIO2 SLAM -> CARLA Package
python pipeline.py --config config/kau_outdoor.yaml --input path\to\ros2_bag_dir --run-name KAU_Campus_Bag
```

- **Modular Stages (`pipeline/stages/`):** `s0_slam` (Docker FAST-LIO2 passthrough/runner) → `s1_ingest_level` (RANSAC+SVD ground leveling preserving `origin_offset.json`) → `s2_denoise` (CloudCompare CLI or NumPy/SciPy SOR) → `s3_outdoor_segment` (morphological DTM + HAG terrain/road/sidewalk/building/vegetation segmentation + dynamic vehicle/pedestrian removal) → `s4_outdoor_mesh` (sloped road mesh, curb sidewalks, watertight arbitrary-footprint buildings, vegetation proxies) → `s5_opendrive` (auto-simplified sloped OpenDRIVE `1.4` `.xodr`) → `s6_blender_fbx` (Jeddah daylight PBR `.fbx` + QA renders + `_CARLA_Package.zip`) → `s7_qa_report` (`QA_REPORT.md`).
- **End-to-End Verification (`scripts/make_synthetic_kau_test.py`):** Verified on a tilted curved-and-sloped `103,610`-point KAU test scan (detected `4.71°` tilt, filtered `1,004` dynamic corridor points, extracted all `4` buildings + `10` palm trees, generated `4` linked sloped OpenDRIVE roads, exported `4.81 MB` `.fbx` + `4.70 MB` `_CARLA_Package.zip`, and rendered Blender QA views).

### 9. Photorealistic CARLA NuRec (`3DGUT` / 3DGS) Pipeline (`pipeline_nurec.py` + Web UI)
For photo-accurate **CARLA 0.10+ / 0.9.16 NVIDIA NuRec** simulation from real KAU street drives (`Livox Mid-360S` + `IMU` + `OPENCV_FISHEYE 1640×1232`):

- **Local Web UI:** Double-click `launch_ui.bat` or run `python app.py` (opens `http://127.0.0.1:5055`) to browse any capture folder, auto-inspect `bag/` + `calib/`, run WSL `fastlio_humble` SLAM + frame extraction, view live logs, and preview `qa_reprojection_check.png`.
- **Single-Command Session CLI (with optional Auto-RunPod GPU provisioning & cleanup):**
```powershell
# Local export only (ROS 2 bag via WSL fastlio_humble -> 3dgut_dataset/ + .xodr)
python pipeline_nurec.py --session "D:\Captures\campus_street1_20261205_065455" --run-name KAU_Street_01

# Full end-to-end with Auto-RunPod (creates GPU Pod -> trains 3DGUT -> downloads .usdz -> deletes Pod)
$env:RUNPOD_API_KEY = "rpa_..."
python pipeline_nurec.py --session "D:\Captures\campus_street1_20261205_065455" --run-name KAU_Street_01 --auto-runpod
```

Or pass pre-decoded assets (`--cloud`, `--mat-pre`, `--images-dir`) or `--bag` directly. Outputs inside `runs/KAU_Street_01/`:
- **`qa_reprojection_check.png`**: Instant LiDAR-over-Fisheye verification before GPU spend.
- **`3dgut_dataset/`**: Motion-filtered keyframes (`images/`), optional dynamic exclusion masks (`masks/`), and metric RGB LiDAR-seeded COLMAP `sparse/0/{cameras,images,points3D}.bin`.
- **`KAU_Street_01.xodr`**: Sloped multi-lane OpenDRIVE `1.4` road network aligned to the exact Gaussian scene frame.
- **`train_3dgut_remote.sh` & `run_carla_nurec.sh`**: Self-contained Runpod `nv-tlabs/3dgrut` trainer (with automatic GPU dynamic masking → `KAU_Street_01.usdz`) and CARLA NuRec replay launcher.

| Real QCar2 camera vs trained 3DGUT render (same pose) | USDZ scene preview |
| :---: | :---: |
| ![Real vs 3DGUT](docs/images/nurec_real_vs_3dgut.jpg) | ![USDZ preview](docs/images/nurec_usdz_preview.jpg) |

### 10. Game-Ready Outdoor CARLA Map (`pipeline_game.py`) — one command, self-checking
Turns the KAU street capture into a clean, drivable 360° **game-style CARLA map**. Geometry is measured from the LiDAR:
road, curbs, buildings, the pedestrian bridge, trees and poles. Appearance comes from reusable PBR assets: palms, street lights,
Jersey barriers, Saudi curbs, KAU facades. Full guide: [docs/OUTDOOR_GAME_MAP.md](docs/OUTDOOR_GAME_MAP.md).

```powershell
# Reuses the cached SLAM extraction; Stage 7 runs automatic QA gates (exit code 2 = a gate failed)
python pipeline_game.py --session sessions\Campus_Street --run-name KAU_Campus_Street_Game
# + sped-up QCar2 drive video over the whole road
python pipeline_game.py --session sessions\Campus_Street --run-name KAU_Campus_Street_Game --from-stage 6 --force --chase
```

- **Trajectory-corridor leveling + SLAM integrity guard** (`s1_ingest_level.py`): fits the road under the driven path rather than the lowest points.
  It detects FAST-LIO2 failures (Z jumps, impossible grades, inconsistent revisits) and crops them, so the road sits at Z≈0 and buildings are vertical (KAU: 22.88° tilt removed).
- **Layout extraction** (`s4_game_layout.py`): 142 m × 12 m road; bridge found by a vertical-gap test (5.1 m clearance, kept passable);
  15 building blocks, 88 trees, 81 shrubs, 33 walls, poles and barriers → `scene_layout.json`.
- **Measured appearance** (`s4_appearance.py`): real colours projected from the 116 QCar2 camera frames (white-balanced),
  and style measured from the LiDAR: steel arch bridge (18.7 m apex), palm / cypress / broadleaf trees from crown shape,
  bollards, open-deck car-park facades, and road markings only where LiDAR intensity shows paint.
- **Blender builder** (`pipeline/blender_game_builder.py`): cambered road with markings, curbs and sidewalks, terrain to the horizon, textured buildings,
  glass-and-steel arch bridge with stair towers, instanced assets. Exports `_carla.fbx`, `_map.glb` and `.xodr`, then `_CARLA_Package.zip`.
- **OpenStreetMap geo-reference** (`s4_georef.py`): real road and building names, OSM context buildings, and a GPS `<geoReference>` in the `.xodr`, from one `geo_anchor.json` per site (the QCar2 has no GPS; see the guide for why the code never guesses).
- **Automatic QA gates**: leveling convergence, road grade and bumps, widths, bridge clearance, building heights, render exposure, file sizes. The agent or a person only needs to look when a gate fails.
  Every error from building this is logged with its guard in [docs/LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md).
- **Web UI**: `python app.py` → *Output: Game-ready CARLA map*.

![Sped-up QCar2 drive through the generated map](docs/images/game_drive_speedup.gif)

*Sped-up QCar2 drive (≈5.6× real time) — full-quality MP4: [docs/images/game_drive_speedup.mp4](docs/images/game_drive_speedup.mp4)*

| Road view | Bridge (passable) |
| :---: | :---: |
| ![Game map road view](docs/images/game_road_view.jpg) | ![Game map bridge](docs/images/game_bridge_view.jpg) |
| **Overview** | **Asset library** |
| ![Game map overview](docs/images/game_overview.jpg) | ![Assets](docs/images/game_assets.jpg) |

| Top-down (orthographic) | Measured layout (from LiDAR) |
| :---: | :---: |
| ![Top-down](docs/images/game_topdown.jpg) | ![Layout](docs/images/game_layout_preview.png) |
| **LiDAR segmentation (Stage 3)** | **Before: old block-mesh builder (same street)** |
| ![Segmentation](docs/images/game_segmentation_preview.jpg) | ![Before](docs/images/before_blocks_road_view.jpg) |

**OSM × LiDAR fusion** (Al-Oloum Street, fit 1.59 m RMS). OSM gives position, names and one-way topology; LiDAR gives geometry. The opposite carriageway is measured by LiDAR (OSM had it 5.4 m off), with the stone-block separator between them:

![Map over OSM](docs/images/game_osm_overlay.png)

**Automatic realism check** — real QCar2 photo (left) vs the map rendered from the same pose (right); gate `reference_colour_dE` = 17.5 (< 30):

![Real vs render](docs/images/game_reference_compare.jpg)

> **Known limitation ([LESSONS #39](docs/LESSONS_LEARNED.md)):** the camera–LiDAR alignment of this capture is not yet
> verified. LiDAR points drawn over the photo don't line up (below), so camera colours and the score above are not
> trustworthy until the automatic alignment gate is added.
>
> ![Camera-LiDAR reprojection check](docs/images/kau_camera_lidar_reprojection_check.jpg)

## Repository Structure

```text
├── WORKFLOW.md                     # 6-stage Camera+LiDAR verified SOP (zero guesswork)
├── pipeline.py / pipeline_game.py  # Outdoor pipeline CLI / one-command game-map CLI (QA-gated)
├── pipeline_nurec.py, app.py       # NuRec 3DGS pipeline / local Flask web UI
├── pipeline/
│   ├── stages/                     # s0..s7 stages (s1 leveling+SLAM guard, s4_game_layout, s5 OpenDRIVE ...)
│   ├── game_map.py                 # Game-map orchestrator, QA gates, CARLA packaging
│   ├── blender_game_builder.py     # Headless Blender scene builder, FBX/GLB export, QA + drive-video renders
│   └── blender_common.py           # PBR material / sky helpers shared by Blender scripts
├── assets/                         # Reusable procedural PBR textures + GLB models (palms, lights, barriers, QCar2)
├── carla/
│   ├── SERVER_SETUP.md             # Linux GPU server CARLA 0.9.15 import & headless guide
│   ├── session1_corridors.xodr     # OpenDRIVE 1.4 network for the 3 indoor corridors
│   └── session1_package.json       # CARLA map import manifest (UniversityFloor1)
├── notebooks/
│   └── stage_b_semantic_segmentation.ipynb  # Colab T4 GPU Mask2Former segmentation on 363 raw frames
├── config/
│   ├── mid360_hq.yaml              # Stable FAST-LIO2 configuration (0.5/0.5 + dense 10 Hz)
│   └── session1_features.json      # Camera-verified glass, fire door & clearance zones
├── calib/
│   ├── calib_final.json            # Extrinsic LiDAR-to-Camera calibration
│   └── intrinsics.yaml             # CSI front fisheye camera intrinsics (1640×1232)
├── scripts/
│   ├── level_pcd_hq.py             # Memory-mapped RANSAC/SVD leveling & colorization
│   ├── sync_trajectory_frames.py   # Transforms FAST-LIO2 trajectory & syncs camera frames
│   ├── prepare_carla_layers.py     # Layer splitting (Floor/Walls/Doors/Glass/Ceiling) & OBJ mesh
│   ├── fuse_lidar_camera.py        # Verified 6-DoF Z-buffered LiDAR-Camera RGB fusion
│   ├── fuse_semantic_3d.py         # Multi-view 3D semantic voting, dynamic filtering & 3D object boxes
│   ├── generate_textures.py        # Seamless PBR texture generator matching QCar2 photos
│   ├── build_carla_scene.py        # Headless Blender 5.3 PBR setup, AI semantic doors & FBX export
│   ├── export_opendrive.py         # Generates validated OpenDRIVE 1.4 corridor network (.xodr)
│   └── carla_drive_test.py         # CARLA Python API vehicle + RGB camera + LiDAR test script
└── docs/
    ├── OUTDOOR_GAME_MAP.md         # Game-ready outdoor map guide (stages, config, QA gates, CARLA import)
    ├── LESSONS_LEARNED.md          # Error log: every mistake, root cause, fix and guard
    ├── images/                     # Trajectory map, mesh preview, and Blender/Semantic renders
    └── reference_frames/           # Evenly sampled QCar2 camera frames for PBR texturing
```

## Reproducing the Windows Post-Processing

```powershell
# 1. Level, center, trim outliers, and colorize the 21.5M-point FAST-LIO2 PCD
python scripts/level_pcd_hq.py

# 2. Sync FAST-LIO2 trajectory poses with decoded camera frames
python scripts/sync_trajectory_frames.py

# 3. Subsample to 4 cm and apply SOR noise filtering in CloudCompare
Start-Process "C:\Program Files\CloudCompare\CloudCompare.exe" `
  -ArgumentList '-SILENT -NO_TIMESTAMP -O "C:\Users\bodya\Studio\unfold\sessions\session1_map_hq_leveled.ply" -SS SPATIAL 0.04 -SOR 12 2.0 -C_EXPORT_FMT PLY -PLY_EXPORT_FMT BINARY_LE -SAVE_CLOUDS FILE "C:\Users\bodya\Studio\unfold\sessions\session1_clean_4cm.ply"' `
  -Wait

# 4. Stage A: Verify 6-DoF calibration & build 99.7%-colored RGB point cloud
python scripts/fuse_lidar_camera.py

# 5. Stage B: After downloading session1_semantic_masks.zip from Colab, fuse 3D semantics & extract objects
python scripts/fuse_semantic_3d.py

# 6. Split layers and export verified architectural OBJ mesh + Blender PBR + CARLA FBX & OpenDRIVE
python scripts/prepare_carla_layers.py
python scripts/generate_textures.py
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python scripts/build_carla_scene.py -- --doors-showcase
python scripts/export_opendrive.py
```

*Note: Large binary datasets (`*.db3`, `*.pcd`, `*.ply`, `*.bin`, `*.obj`, `*.fbx`, `*.zip`) are excluded via `.gitignore`.*
