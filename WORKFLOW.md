# QCar2 Camera + LiDAR Verified 3D Mapping Workflow

This document defines the **standard, repeatable 6-stage workflow** for converting any Quanser QCar2 recording (Livox Mid-360S + IMU + front CSI camera) into a verified, drivable **CARLA / Unreal Engine 3D environment**.

> **Core Rule — Never Guess Semantics from LiDAR Alone:**
> A 3D LiDAR sees geometry only; it cannot distinguish a full-height frameless glass wall from a brick wall or a dark double wood fire door. Every semantic override (glass doors, fire doors, open pass-throughs) **must be anchored to synced trajectory poses and verified against decoded camera frames** before generating the final mesh.

---

## Stage 1 — Stable Dense LiDAR SLAM (Docker ROS 2 Humble + FAST-LIO2)

1. Copy the ROS 2 bag (`bag_0.db3`) to fast Linux ext4 storage (`/tmp/`) inside the `fastlio_humble` container.
2. Run headless `fastlio_mapping` using `config/mid360_hq.yaml`:
   - Decouple pose stability (`filter_size_surf: 0.5`, `filter_size_map: 0.5`, `point_filter_num: 3`) from raw map density (`dense_publish_en: true`, 10 Hz `pcd_save_en: true`).
   - Play `/livox/lidar` and `/livox/imu` at `--rate 1.0`.
   - Call `/map_save` after playback finishes and allow graceful exit so both the full point cloud (`session1_map_hq_clean.pcd`) and the 10 Hz odometry trajectory log (`Log/mat_pre.txt`) are flushed.
3. **Verification Gate 1:** Confirm expected point count (`> 10M` points) and clean bounding box (zero trajectory divergence).

---

## Stage 2 — Mount Tilt Removal & Point Cloud Leveling (`scripts/level_pcd_hq.py`)

1. Run RANSAC + SVD plane fitting on the raw cloud to measure the physical Livox mount pitch (`29.07°` on QCar2).
2. Rotate all points into a gravity-aligned coordinate frame (`Z = 0.0 m` floor, `Z ≈ 3.0 m` ceiling), center `(X, Y)` around median coordinates, and trim extreme stray points.
3. Export `session1_map_hq_leveled.ply` and convert to `.bin` via CloudCompare for fast visual inspection (`session1_hq_preview.png`).

---

## Stage 3 — Trajectory & Camera Frame Synchronization (`scripts/sync_trajectory_frames.py`)

**Never classify doors or glass blind from 2D grid heuristics.** Always run:

```powershell
python scripts/sync_trajectory_frames.py
```

This script:
1. Computes and locks the exact leveling matrix (`leveling_transform.json`).
2. Transforms every 10 Hz SLAM pose in `mat_pre.txt` into leveled `(t, x, y, z, heading_deg)` coordinates (`trajectory_leveled.csv`).
3. Matches `decoded/images_index.csv` timestamps against the leveled trajectory and renders `docs/images/trajectory_frame_map.png` — plotting the yellow driving path and numbered key video frames (`00000`, `00720`, `01440`, `03615`, etc.) directly onto the floorplan.

---

## Stage 4 — Camera-Verified Feature Manifest (`config/session1_features.json`)

Inspect `trajectory_frame_map.png` side-by-side with the decoded camera frames (`decoded/images/frame_XXXXX.jpg`) and explicitly register verified architectural zones in `config/<session>_features.json`:

- **`glass_zones`:** Only walls/doors visually confirmed as transparent glass in a camera frame (e.g., `frame_00720.jpg` → `Right_Corridor_North_GlassDoor`).
- **`wood_fire_door_zones`:** Cross-corridor double fire doors (`frame_01440.jpg`, `frame_03615.jpg`) modeled with a solid upper wall lintel (`2.15–3.0 m`), one closed half-leaf dark wood door (`Doors`), and one open driving bay (`0.0–2.15 m`).
- **`trajectory_clearance_radius_m` (`0.55 m`):** Any remaining wall segment crossed by the recorded robot path automatically receives a clear `0.0–2.15 m` doorway underneath a `2.15–3.0 m` solid lintel so CARLA vehicles can always complete the full recorded route.

All unclassified perimeter and column segments default strictly to **solid `Walls` (`0.0–3.0 m`)** so pillars are never misclassified as glass.

---

## Stage 5 — CloudCompare Cleanup & Architectural Mesh (`scripts/prepare_carla_layers.py`)

1. Subsample to `4 cm` and run Statistical Outlier Removal in CloudCompare CLI (`-SS SPATIAL 0.04 -SOR 12 2.0`).
2. Run `python scripts/prepare_carla_layers.py`:
   - Extracts structural walls strictly from `2.00 <= Z <= 2.65 m` to eliminate walking human operator trails inside corridors.
   - Splits `session1_floor.ply`, `session1_walls.ply`, and `session1_ceiling.ply`.
   - Builds `session1_building.obj` (`1 unit = 1 meter`) with clean objects: `Floor`, `Walls`, `Doors`, `GlassPartitions`, and `Ceiling`.
3. **Verification Gate 2:** Inspect `docs/images/session1_mesh_preview.png` (Orange = `Walls`, Red/Brown = `Doors`, Cyan = `GlassPartitions`, Green = open doorways, Yellow = trajectory). Proceed only if every door, glass partition, column, and corridor clearance matches the camera frames.

---

## Stage 6 — Blender PBR Setup, Multi-Angle Render Check & CARLA FBX

1. Run `python scripts/generate_textures.py` to produce seamless 1024×1024 PBR maps matched to the reference camera frames (polished terrazzo floor + roughness, two-tone beige/white corridor walls + roughness, acoustic LED ceiling).
2. Run headless Blender:
   ```powershell
   & "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python scripts/build_carla_scene.py
   ```
   - Solidifies `Walls` (`6 cm`), `Doors` (`5 cm`), and `GlassPartitions` (`2.5 cm`) to prevent single-sided culling in Unreal/CARLA.
   - Places ceiling `AREA` lights across all corridors and labs.
   - Renders **3 camera verification views** (`blender_corridor_render.png`, `blender_fire_door_render.png`, `blender_glass_doors_render.png`).
   - Exports `session1_carla.blend` and `session1_carla.fbx` (with embedded textures).
3. **Verification Gate 3:** Visually sign off on all 3 Blender Cycles renders against their matching reference photos before importing `session1_carla.fbx` into CARLA.

---

## Outdoor game-map cycle (`pipeline_game.py`)

For outdoor streets the six stages above are automated end to end. See [docs/OUTDOOR_GAME_MAP.md](docs/OUTDOOR_GAME_MAP.md).

1. `python pipeline_game.py --session <capture> --run-name <name> [--chase]`
2. Read the verdict at the top of `runs/<name>/QA_REPORT.md`, or use the exit code: 0 = PASS, 2 = a gate failed.
3. Only on FAIL: inspect `qa_gates.json` and the renders, fix the cause, and **add a row to [docs/LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md)**
   with the guard that prevents it next time.
4. Ship `runs/<name>/<name>_CARLA_Package.zip` to the CARLA server.
