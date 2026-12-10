#!/usr/bin/env python3
"""Waymo Open v1.4.3 segment (.tfrecord, ~1 GB) -> one compact npz per segment for the OUTDOOR real-SLAM source (2026-11-30, Ruey: "let's do
the same for outdoor ... which dataset is big enough" -> real driving logs instead of rendered meshes; nothing is built from it yet).
Kept: FRONT camera frames (undistorted to a pinhole, downscaled to W_OUT, JPEG bytes), K, per-frame camera->world pose (OpenCV axes, from
the image's own vehicle pose = rolling-shutter-consistent), timestamps; all 5 LiDARs' first returns in WORLD coordinates (the TOP LiDAR with
its per-pixel pose), accumulated over the segment and voxel-downsampled (VOX). World coordinates are shifted by `origin` (float64) so the
float32 arrays stay precise. Out: <OUT>/<segment>.npz (one file per segment: /mnt/crucial is exFAT with 2 MB clusters).
Runs in ~/local_deps/protoc_venv (protobuf matching the generated code in ~/local_deps/wod_py; no TensorFlow):
    PYTHONPATH=~/local_deps/wod_py ~/local_deps/protoc_venv/bin/python extract_waymo.py SEG.tfrecord OUT_DIR
"""
import os, struct, sys, zlib
import numpy as np
import cv2
from waymo_open_dataset import dataset_pb2 as wod

W_OUT = 960          # 1920x1280 FRONT -> 960x640
VOX = 0.08           # m (0.05 = 190 MB per segment)
CROP = 60.0          # m from the camera path (98% of points within 50 m)
DYN = (1, 2, 4)      # laser_labels types removed before accumulation: vehicle, pedestrian, cyclist (+0.3 m margin)
CV2WAYMO = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # OpenCV camera axes (x right, y down, z fwd) -> Waymo (x fwd, y left, z up)


def records(path):
    with open(path, 'rb') as f:
        while True:
            h = f.read(12)
            if len(h) < 12:
                return
            n = struct.unpack('<Q', h[:8])[0]
            yield f.read(n); f.read(4)


def matrix(mf, dtype=np.float32):
    m = wod.MatrixFloat(); m.ParseFromString(zlib.decompress(mf))
    return np.array(m.data, dtype).reshape(list(m.shape.dims))


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.empty(r.shape + (3, 3))
    R[..., 0, 0] = cy * cp; R[..., 0, 1] = cy * sp * sr - sy * cr; R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp; R[..., 1, 1] = sy * sp * sr + cy * cr; R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp;     R[..., 2, 1] = cp * sr;                R[..., 2, 2] = cp * cr
    return R


def lidar_world(frame, cal):
    """First-return points of every LiDAR in world coordinates (waymo_open_dataset.utils.range_image_utils, re-implemented in numpy)."""
    Tv = np.array(frame.pose.transform).reshape(4, 4); out = []
    for las in frame.lasers:
        c = cal[las.name]; ri = matrix(las.ri_return1.range_image_compressed); H, W = ri.shape[:2]
        rng = ri[..., 0]
        if len(c.beam_inclinations):
            inc = np.array(c.beam_inclinations, float)
        else:
            inc = c.beam_inclination_min + (np.arange(H) + 0.5) / H * (c.beam_inclination_max - c.beam_inclination_min)
        inc = inc[::-1]                                                   # row 0 = highest beam
        E = np.array(c.extrinsic.transform).reshape(4, 4)
        az = ((np.arange(W, 0, -1) - 0.5) / W * 2 - 1) * np.pi - np.arctan2(E[1, 0], E[0, 0])
        ci = np.cos(inc)[:, None]
        P = np.stack([ci * np.cos(az)[None] * rng, ci * np.sin(az)[None] * rng, np.sin(inc)[:, None] * rng], -1)   # sensor frame
        P = P @ E[:3, :3].T + E[:3, 3]                                                                              # vehicle frame
        ok = rng > 0
        if las.name == wod.LaserName.TOP and las.ri_return1.range_image_pose_compressed:
            pp = matrix(las.ri_return1.range_image_pose_compressed)                                                   # H x W x 6
            Rp = rpy(pp[..., 0], pp[..., 1], pp[..., 2]); tp = pp[..., 3:]
            Pw = np.einsum('hwij,hwj->hwi', Rp, P) + tp
        else:
            Pw = P @ Tv[:3, :3].T + Tv[:3, 3]
        out.append(Pw[ok])
    return np.concatenate(out)


def drop_dynamic(Pw, frame):
    """Remove points inside labelled vehicle / pedestrian / cyclist boxes (moving ones would smear the accumulated map)."""
    Tv = np.array(frame.pose.transform).reshape(4, 4); Pv = (Pw - Tv[:3, 3]) @ Tv[:3, :3]; keep = np.ones(len(Pw), bool)
    for lb in frame.laser_labels:
        if lb.type not in DYN:
            continue
        b = lb.box; c, s = np.cos(b.heading), np.sin(b.heading); d = Pv - [b.center_x, b.center_y, b.center_z]
        x, y = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        keep &= ~((np.abs(x) < b.length / 2 + 0.3) & (np.abs(y) < b.width / 2 + 0.3) & (np.abs(d[:, 2]) < b.height / 2 + 0.3))
    return Pw[keep]


def voxel(P, vox):
    k = np.floor(P / vox).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return P[i]


def main(src, out_dir):
    seg = os.path.basename(src).replace('_with_camera_labels', '').replace('.tfrecord', '')
    out = f'{out_dir}/{seg}.npz'
    if os.path.exists(out):
        print(seg, 'exists'); return
    cal = cam = None; jpg, poses, ts, pts = [], [], [], []
    origin = None
    for rec in records(src):
        fr = wod.Frame(); fr.ParseFromString(rec)
        if cal is None:
            cal = {c.name: c for c in fr.context.laser_calibrations}
            cam = next(c for c in fr.context.camera_calibrations if c.name == wod.CameraName.FRONT)
            f_u, f_v, c_u, c_v, k1, k2, p1, p2, k3 = cam.intrinsic
            K0 = np.array([[f_u, 0, c_u], [0, f_v, c_v], [0, 0, 1]]); D = np.array([k1, k2, p1, p2, k3])
            s = W_OUT / cam.width; Hout = int(round(cam.height * s))
            K = np.array([[f_u * s, 0, c_u * s], [0, f_v * s, c_v * s], [0, 0, 1]])
            m1, m2 = cv2.initUndistortRectifyMap(K0, D, None, K, (W_OUT, Hout), cv2.CV_32FC1)
            Ecam = np.array(cam.extrinsic.transform).reshape(4, 4)
            origin = np.array(fr.pose.transform).reshape(4, 4)[:3, 3].copy()
        im = next(i for i in fr.images if i.name == wod.CameraName.FRONT)
        img = cv2.remap(cv2.imdecode(np.frombuffer(im.image, np.uint8), cv2.IMREAD_COLOR), m1, m2, cv2.INTER_AREA)
        jpg.append(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        Tw = np.array(im.pose.transform).reshape(4, 4) @ Ecam                 # camera (Waymo axes) -> world
        T = np.eye(4); T[:3, :3] = Tw[:3, :3] @ CV2WAYMO; T[:3, 3] = Tw[:3, 3] - origin
        poses.append(T); ts.append(im.pose_timestamp if im.pose_timestamp else fr.timestamp_micros * 1e-6)
        pts.append(voxel(drop_dynamic(lidar_world(fr, cal), fr) - origin, VOX))
    P = voxel(np.concatenate(pts), VOX)
    tr = np.array(poses)[:, :3, 3]; near = np.zeros(len(P), bool)
    for k in range(0, len(tr), 5):
        near |= np.linalg.norm(P[:, :2] - tr[k, :2], axis=1) < CROP
    P = P[near].astype(np.float32)
    off = np.cumsum([0] + [len(b) for b in jpg])
    tmp = out[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, jpg=np.frombuffer(b''.join(jpg), np.uint8), jpg_off=off, K=K, W=W_OUT, H=Hout, poses=np.array(poses), t=np.array(ts),
             points=P, origin=origin, vox=VOX, segment=seg, location=fr.context.stats.location, time_of_day=fr.context.stats.time_of_day,
             weather=fr.context.stats.weather)
    os.replace(tmp, out)
    print(seg, f'{len(jpg)} frames, {len(P)} points, path {np.linalg.norm(np.diff(np.array(poses)[:, :3, 3], axis=0), axis=1).sum():.0f} m, '
          f'{fr.context.stats.location} {fr.context.stats.time_of_day} {fr.context.stats.weather}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
