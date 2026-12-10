"""COLMAP Binary & Text Sparse Reconstruction Exporter (OPENCV_FISHEYE + Metric RGB LiDAR Seed)."""

import os
import struct
import numpy as np

# COLMAP camera model IDs: SIMPLE_PINHOLE=0, PINHOLE=1, OPENCV=4, OPENCV_FISHEYE=5
OPENCV_FISHEYE_MODEL_ID = 5


def _write_next_bytes(fid, data, format_str):
    if isinstance(data, (list, tuple)):
        fid.write(struct.pack("<" + format_str, *data))
    else:
        fid.write(struct.pack("<" + format_str, data))


def write_cameras_bin_and_txt(out_dir, cameras):
    """
    cameras: list of dicts with keys:
      id (int), width (int), height (int), params ([fx, fy, cx, cy, k1, k2, k3, k4])
    """
    bin_p = os.path.join(out_dir, "cameras.bin")
    txt_p = os.path.join(out_dir, "cameras.txt")

    with open(bin_p, "wb") as fb, open(txt_p, "w", encoding="utf-8") as ft:
        _write_next_bytes(fb, len(cameras), "Q")
        ft.write("# Camera list with one line of data per camera:\n")
        ft.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        for cam in cameras:
            cid = int(cam["id"])
            w, h = int(cam["width"]), int(cam["height"])
            params = [float(x) for x in cam["params"]]
            assert len(params) == 8, f"OPENCV_FISHEYE expects 8 params, got {len(params)}"
            _write_next_bytes(fb, [cid, OPENCV_FISHEYE_MODEL_ID, w, h], "iiQQ")
            _write_next_bytes(fb, params, "dddddddd")
            p_str = " ".join(f"{x:.8f}" for x in params)
            ft.write(f"{cid} OPENCV_FISHEYE {w} {h} {p_str}\n")


def write_images_bin_and_txt(out_dir, images):
    """
    images: list of dicts with keys:
      id (int), qvec ([qw, qx, qy, qz]), tvec ([tx, ty, tz]), camera_id (int), name (str)
    """
    bin_p = os.path.join(out_dir, "images.bin")
    txt_p = os.path.join(out_dir, "images.txt")

    with open(bin_p, "wb") as fb, open(txt_p, "w", encoding="utf-8") as ft:
        _write_next_bytes(fb, len(images), "Q")
        ft.write("# Image list with two lines of data per image:\n")
        ft.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        ft.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for im in images:
            iid = int(im["id"])
            qw, qx, qy, qz = [float(x) for x in im["qvec"]]
            tx, ty, tz = [float(x) for x in im["tvec"]]
            cam_id = int(im["camera_id"])
            name = str(im["name"])

            _write_next_bytes(fb, iid, "i")
            _write_next_bytes(fb, [qw, qx, qy, qz], "dddd")
            _write_next_bytes(fb, [tx, ty, tz], "ddd")
            _write_next_bytes(fb, cam_id, "i")
            fb.write(name.encode("utf-8") + b"\x00")
            _write_next_bytes(fb, 0, "Q")  # 0 2D points (LiDAR points3D seeds Gaussians directly)

            ft.write(f"{iid} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} {tx:.6f} {ty:.6f} {tz:.6f} {cam_id} {name}\n\n")


def write_points3d_bin_and_txt(out_dir, xyz, rgb, write_txt_limit=50000):
    """Write RGB-colored metric LiDAR seed point cloud to points3D.bin (and sample to points3D.txt)."""
    bin_p = os.path.join(out_dir, "points3D.bin")
    txt_p = os.path.join(out_dir, "points3D.txt")
    n = len(xyz)
    if rgb is None:
        rgb = np.full((n, 3), 180, dtype=np.uint8)

    with open(bin_p, "wb") as fb:
        _write_next_bytes(fb, n, "Q")
        for i in range(n):
            p = xyz[i]
            c = rgb[i]
            _write_next_bytes(fb, i + 1, "Q")
            _write_next_bytes(fb, [float(p[0]), float(p[1]), float(p[2])], "ddd")
            _write_next_bytes(fb, [int(c[0]), int(c[1]), int(c[2])], "BBB")
            _write_next_bytes(fb, 0.5, "d")  # low nominal reprojection error
            _write_next_bytes(fb, 0, "Q")    # empty track

    with open(txt_p, "w", encoding="utf-8") as ft:
        ft.write("# 3D point list with one line of data per point:\n")
        ft.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        step = max(1, n // write_txt_limit)
        for i in range(0, n, step):
            p = xyz[i]
            c = rgb[i]
            ft.write(f"{i + 1} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])} 0.50\n")


def read_cameras_and_images_bin(sparse_dir):
    """Minimal round-trip reader for verification and smoke tests."""
    cams = {}
    with open(os.path.join(sparse_dir, "cameras.bin"), "rb") as fb:
        n_cams = struct.unpack("<Q", fb.read(8))[0]
        for _ in range(n_cams):
            cid, mid, w, h = struct.unpack("<iiQQ", fb.read(24))
            params = struct.unpack("<dddddddd", fb.read(64))
            cams[cid] = {"model_id": mid, "width": w, "height": h, "params": params}

    imgs = {}
    with open(os.path.join(sparse_dir, "images.bin"), "rb") as fb:
        n_imgs = struct.unpack("<Q", fb.read(8))[0]
        for _ in range(n_imgs):
            iid = struct.unpack("<i", fb.read(4))[0]
            qvec = struct.unpack("<dddd", fb.read(32))
            tvec = struct.unpack("<ddd", fb.read(24))
            cam_id = struct.unpack("<i", fb.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = fb.read(1)
                if ch in (b"\x00", b""):
                    break
                name_bytes.extend(ch)
            n_pts2d = struct.unpack("<Q", fb.read(8))[0]
            if n_pts2d:
                fb.read(24 * n_pts2d)
            imgs[iid] = {"qvec": qvec, "tvec": tvec, "camera_id": cam_id, "name": name_bytes.decode("utf-8"), "pts2d": n_pts2d}

    with open(os.path.join(sparse_dir, "points3D.bin"), "rb") as fb:
        n_pts = struct.unpack("<Q", fb.read(8))[0]

    return cams, imgs, n_pts
