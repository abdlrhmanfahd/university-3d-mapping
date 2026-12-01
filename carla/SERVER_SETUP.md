# CARLA GPU Server Setup Guide (`UniversityFloor1`)

This guide explains how to deploy **`UniversityFloor1_CARLA_Package.zip`** onto a Linux GPU server running **CARLA 0.9.15** (or CARLA source / Unreal Engine 4.26).

---

## Package Contents
- `session1_carla.fbx` (`3.79 MB`): Full architectural 3D floor mesh (`Floor`, `Walls`, `Doors`, `SemanticDoors`, `GlassPartitions`, `Ceiling`) with embedded PBR textures (`1 unit = 1 meter`).
- `session1_corridors.xodr`: OpenDRIVE 1.4 road network covering Left, Top, and Right corridors (`2.6 m` drivable lane).
- `session1_package.json`: CARLA map import manifest (`UniversityFloor1`).
- `trajectory_leveled.csv`: Recorded QCar2 trajectory (`3,617` 10 Hz poses) in map coordinates.
- `carla_drive_test.py`: Python API test script spawning a compact vehicle + RGB camera + 32-channel LiDAR.

---

## Option A — Standard CARLA Source / Unreal Import (`make import`)

1. Copy and extract `UniversityFloor1_CARLA_Package.zip` onto the server:
   ```bash
   mkdir -p ~/carla_import/UniversityFloor1
   unzip UniversityFloor1_CARLA_Package.zip -d ~/carla_import/UniversityFloor1
   ```
2. Put the package files inside `$CARLA_ROOT/Import/UniversityFloor1/`:
   ```bash
   mkdir -p $CARLA_ROOT/Import/UniversityFloor1
   cp ~/carla_import/UniversityFloor1/session1_carla.fbx $CARLA_ROOT/Import/UniversityFloor1/
   cp ~/carla_import/UniversityFloor1/session1_corridors.xodr $CARLA_ROOT/Import/UniversityFloor1/
   cp ~/carla_import/UniversityFloor1/session1_package.json $CARLA_ROOT/Import/UniversityFloor1/
   ```
3. Run CARLA's importer:
   ```bash
   cd $CARLA_ROOT
   make import
   ```
4. **Important Unreal Engine Collision Check (if opening in UE4 Editor):**
   - Select the imported `Floor`, `Walls`, `Doors`, and `SemanticDoors` Static Meshes in Content Browser.
   - Open Static Mesh Editor → **Collision Complexity** → set to **`Use Complex Collision As Simple`** (ensures the vehicle drives smoothly on `Floor` and collides cleanly with walls/doors, while passing through open doorways).
   - *(Optional)* Set `GlassPartitions` collision preset to `BlockAll` so virtual LiDAR/collision respects the frameless glass wall at the north end of the Right Corridor.

---

## Option B — Quick OpenDRIVE-Only Smoke Test (CARLA Docker Image)

If you want to verify the server + Python script immediately with Docker before running a full FBX build:

```bash
# Start CARLA 0.9.15 headless on GPU 0
docker run --privileged --gpus all --net=host -e DISPLAY=$DISPLAY \
  carlasim/carla:0.9.15 /bin/bash ./CarlaUE4.sh -RenderOffScreen -nosound

# In a second terminal, test OpenDRIVE road + vehicle + camera/LiDAR:
python3 carla_drive_test.py --xodr-only --xodr session1_corridors.xodr --traj trajectory_leveled.csv
```

---

## Running the Full Map Test (`UniversityFloor1`)

Once `UniversityFloor1` is imported into CARLA:

```bash
python3 carla_drive_test.py --host 127.0.0.1 --port 2000 --map UniversityFloor1 --traj trajectory_leveled.csv --steps 600
```

Captured RGB frames from inside the simulated corridor will be saved to `carla_capture/carla_frame_*.png`.
