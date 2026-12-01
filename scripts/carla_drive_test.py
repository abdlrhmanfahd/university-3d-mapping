import argparse
import csv
import math
import os
import time
import numpy as np

try:
    import carla
except ImportError:
    carla = None


def load_trajectory_csv(csv_path, stride=5):
    pts = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i % stride == 0:
                pts.append((float(row["x"]), float(row["y"]), float(row["heading_deg"])))
    return pts


def pick_compact_vehicle(bp_lib):
    for preferred in ("vehicle.micro.microlino", "vehicle.mini.cooper_s", "vehicle.citroen.c3"):
        matches = bp_lib.filter(preferred)
        if matches:
            return matches[0]
    vehicles = bp_lib.filter("vehicle.*")
    if not vehicles:
        raise RuntimeError("No vehicle blueprints available in CARLA")
    return vehicles[0]


def main():
    parser = argparse.ArgumentParser(description="Drive a QCar2-sized vehicle inside UniversityFloor1 in CARLA")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="UniversityFloor1")
    parser.add_argument("--xodr", default="session1_corridors.xodr")
    parser.add_argument("--xodr-only", action="store_true", help="Generate world directly from OpenDRIVE without imported FBX")
    parser.add_argument("--traj", default="trajectory_leveled.csv")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--out-dir", default="carla_capture")
    args = parser.parse_args()

    if carla is None:
        raise RuntimeError("CARLA Python package not found. Install/add CARLA PythonAPI .whl/.egg first.")

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)

    if args.xodr_only:
        with open(args.xodr, "r", encoding="utf-8") as f:
            xodr_data = f.read()
        params = carla.OpendriveGenerationParameters(
            vertex_distance=1.0,
            max_road_length=50.0,
            wall_height=0.0,
            additional_width=0.5,
            smooth_junctions=True,
            enable_mesh_visibility=True,
        )
        world = client.generate_opendrive_world(xodr_data, params)
        print("Loaded OpenDRIVE-only world from", args.xodr)
    else:
        world = client.load_world(args.map)
        print("Loaded CARLA map:", args.map)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 Hz simulation
    world.apply_settings(settings)

    bp_lib = world.get_blueprint_library()
    veh_bp = pick_compact_vehicle(bp_lib)

    # Pick spawn transform from trajectory CSV or OpenDRIVE start waypoint
    traj_pts = load_trajectory_csv(args.traj) if os.path.exists(args.traj) else []
    carla_map = world.get_map()
    if traj_pts:
        sx, sy, syaw = traj_pts[0]
        spawn_tf = carla.Transform(
            carla.Location(x=sx, y=-sy, z=0.35),  # Unreal/CARLA uses left-handed Y-flipped relative to right-handed Blender
            carla.Rotation(yaw=-syaw),
        )
    else:
        wps = carla_map.generate_waypoints(1.0)
        spawn_tf = wps[0].transform
        spawn_tf.location.z += 0.35

    actors = []
    vehicle = world.try_spawn_actor(veh_bp, spawn_tf)
    if vehicle is None:
        spawn_tf.location.z += 0.3
        vehicle = world.spawn_actor(veh_bp, spawn_tf)
    actors.append(vehicle)
    print(f"Spawned {vehicle.type_id} at {spawn_tf.location}")

    os.makedirs(args.out_dir, exist_ok=True)
    latest_lidar_pts = [0]

    # Attach front RGB camera matching QCar2 resolution/FOV
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", "1280")
    cam_bp.set_attribute("image_size_y", "720")
    cam_bp.set_attribute("fov", "100")
    cam_tf = carla.Transform(carla.Location(x=0.35, y=0.0, z=0.55))
    camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle)
    actors.append(camera)

    frame_counter = [0]

    def on_camera(image):
        frame_counter[0] += 1
        if frame_counter[0] % 40 == 0:
            out_png = os.path.join(args.out_dir, f"carla_frame_{image.frame:06d}.png")
            image.save_to_disk(out_png)

    camera.listen(on_camera)

    # Attach QCar2-style 360° Ray-Cast LiDAR
    lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("channels", "32")
    lidar_bp.set_attribute("range", "100.0")
    lidar_bp.set_attribute("points_per_second", "200000")
    lidar_bp.set_attribute("rotation_frequency", "10.0")
    lidar_bp.set_attribute("upper_fov", "52.0")
    lidar_bp.set_attribute("lower_fov", "-7.0")
    lidar_tf = carla.Transform(carla.Location(x=0.0, y=0.0, z=0.75))
    lidar = world.spawn_actor(lidar_bp, lidar_tf, attach_to=vehicle)
    actors.append(lidar)

    def on_lidar(meas):
        pts = np.frombuffer(meas.raw_data, dtype=np.float32).reshape(-1, 4)
        latest_lidar_pts[0] = len(pts)

    lidar.listen(on_lidar)

    # Simple pure-pursuit / waypoint controller along corridor route
    wp_idx = 1
    try:
        for step in range(args.steps):
            world.tick()
            v_tf = vehicle.get_transform()
            vx, vy = v_tf.location.x, v_tf.location.y
            vyaw = math.radians(v_tf.rotation.yaw)

            if traj_pts and wp_idx < len(traj_pts):
                tx, ty, _ = traj_pts[wp_idx]
                ty_carla = -ty
                dist = math.hypot(tx - vx, ty_carla - vy)
                while dist < 1.2 and wp_idx + 1 < len(traj_pts):
                    wp_idx += 1
                    tx, ty, _ = traj_pts[wp_idx]
                    ty_carla = -ty
                    dist = math.hypot(tx - vx, ty_carla - vy)
                target_ang = math.atan2(ty_carla - vy, tx - vx)
            else:
                cur_wp = carla_map.get_waypoint(v_tf.location)
                nxt = cur_wp.next(2.0)
                if nxt:
                    t_loc = nxt[0].transform.location
                    target_ang = math.atan2(t_loc.y - vy, t_loc.x - vx)
                else:
                    target_ang = vyaw

            err = (target_ang - vyaw + math.pi) % (2.0 * math.pi) - math.pi
            steer = float(np.clip(err / math.radians(35.0), -1.0, 1.0))
            vel = vehicle.get_velocity()
            speed = math.hypot(vel.x, vel.y)
            throttle = 0.35 if speed < 1.8 else 0.0
            vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer))

            if (step + 1) % 100 == 0:
                print(
                    f"Step {step + 1}/{args.steps} | pos=({vx:.2f}, {vy:.2f}) "
                    f"speed={speed:.2f} m/s | lidar_pts={latest_lidar_pts[0]}"
                )
    finally:
        settings.synchronous_mode = False
        world.apply_settings(settings)
        for a in actors:
            a.destroy()
        print(f"Done. Saved camera captures in {args.out_dir}/")


if __name__ == "__main__":
    main()
