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

### 1. Leveled 21.5M-Point Cloud (`Session_1`)
![Leveled 21.5M Point Cloud Top and Side View](docs/images/session1_hq_preview.png)

### 2. Clean Architectural Floorplan & Wall Contours (`session1_building.obj`)
- **Floor Slab:** `4,140` triangles (`Z = 0.0 m`)
- **Extruded Walls:** `32` simplified contours, `1,056` triangles (`Z = 0.0 → 3.0 m`)
- **Ceiling Slab:** `4,140` triangles (`Z = 3.0 m`)
- **Total Mesh:** `18,672` vertices, `9,336` faces (`1.20 MB`, `1 unit = 1 meter`)

![Architectural Mesh Preview](docs/images/session1_mesh_preview.png)

### 3. Real-World Visual Reference (QCar2 Front CSI Camera)
Captured frames in `docs/reference_frames/` serve as PBR material references for Blender/CARLA (polished terrazzo floor tiles, beige lower wall panels, white upper walls, dark doors, and linear LED ceiling strips):

![Reference Corridor Frame](docs/reference_frames/frame_01_frame_00450.jpg)

### 4. Blender PBR Scene & CARLA FBX Export (`session1_carla.fbx`)
- **Textures (`scripts/generate_textures.py`):** 1024×1024 seamless PBR maps matched to the reference camera photos (polished speckled terrazzo tiles + roughness map, two-tone beige lower stone wainscoting + matte off-white upper walls + roughness map, acoustic ceiling grid + emissive LED strips).
- **Blender 5.3 Headless Scene (`scripts/build_carla_scene.py`):** Solidifies walls (`6 cm` thickness for zero back-face culling), distributes `22` warm-white corridor/lab `AREA` lights, packs textures, renders a `1280×720` Cycles preview, and exports `session1_carla.blend` (`3.62 MB`) + `session1_carla.fbx` (`3.66 MB`, embedded textures, `1 unit = 1 m`) ready for CARLA / Unreal Engine import.

![Blender Cycles Corridor Render](docs/images/blender_corridor_render.png)

## Repository Structure

```text
├── config/
│   └── mid360_hq.yaml              # Stable FAST-LIO2 configuration (0.5/0.5 + dense 10 Hz)
├── calib/
│   ├── calib_final.json            # Extrinsic LiDAR-to-Camera calibration
│   └── intrinsics.yaml             # CSI front fisheye camera intrinsics (1640×1232)
├── scripts/
│   ├── level_pcd_hq.py             # Memory-mapped RANSAC/SVD leveling & colorization
│   ├── prepare_carla_layers.py     # Layer splitting (Floor/Walls/Ceiling) & OBJ mesh builder
│   ├── generate_textures.py        # Seamless PBR texture generator matching QCar2 photos
│   └── build_carla_scene.py        # Headless Blender 5.3 PBR setup, lighting, render & FBX export
└── docs/
    ├── images/                     # Point cloud, mesh, and Blender Cycles renders
    └── reference_frames/           # Evenly sampled QCar2 camera frames for PBR texturing
```

## Reproducing the Windows Post-Processing

```powershell
# 1. Level, center, trim outliers, and colorize the 21.5M-point FAST-LIO2 PCD
python scripts/level_pcd_hq.py

# 2. Subsample to 4 cm and apply SOR noise filtering in CloudCompare
Start-Process "C:\Program Files\CloudCompare\CloudCompare.exe" `
  -ArgumentList '-SILENT -NO_TIMESTAMP -O "C:\Users\bodya\Studio\unfold\sessions\session1_map_hq_leveled.ply" -SS SPATIAL 0.04 -SOR 12 2.0 -C_EXPORT_FMT PLY -PLY_EXPORT_FMT BINARY_LE -SAVE_CLOUDS FILE "C:\Users\bodya\Studio\unfold\sessions\session1_clean_4cm.ply"' `
  -Wait

# 3. Split Floor/Walls/Ceiling PLY layers and export architectural OBJ mesh
python scripts/prepare_carla_layers.py

# 4. Generate PBR textures and build Blender scene + CARLA FBX export
python scripts/generate_textures.py
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python scripts/build_carla_scene.py
```

*Note: Large binary datasets (`*.db3`, `*.pcd`, `*.ply`, `*.bin`, `*.obj`, `*.fbx`) are excluded via `.gitignore`.*
