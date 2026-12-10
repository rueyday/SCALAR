"""Oxford Spires sequence -> TUM-style pinhole sequence for Structure-PLP-SLAM.

    python data_prep/outdoor/spires_to_tum.py 2024-03-12-keble-college-02 [--cam cam0] [--stride 2]

Writes test_data/spires/seq/<seq>/: rgb/<ts>.jpg (UNDISTORTED pinhole), rgb.txt,
depth.txt (copy; ignored in mono mode, required by the loader), K.txt,
gt_tum.txt = camera -> TLS-map poses, meta.json.

Undistortion: Kalibr equidistant fisheye (1440x1080, fx ~698) -> pinhole
960x720, fx = fy = 480 (90 deg horizontal / 74 deg vertical FOV), principal point
at the centre.  SPLP's config has zero distortion, so the images must be
undistorted here (as ScanNet++/NCLT were in prep).

Pose: gt-tum.txt is the BASE frame (verified, see download_spires.py):
    T_W_cam = T_W_base @ T_base_lidar @ inv(T_cam_lidar)
Images without a GT pose within 10 ms are dropped (GT is 20 Hz and shares the
image timestamps, so in practice none are).
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.expanduser("~/datasets/oxford_spires")
T_BASE_LIDAR = [0.0, 0.0, 0.124, 0.0, 0.0, 1.0, 0.0]


def tq(x):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(x[3:7]).as_matrix()
    T[:3, 3] = x[:3]
    return T


def calib(cam):
    c = yaml.safe_load(open(f"{ROOT}/calibration/{cam}.yaml"))
    K = np.array(c["camera_matrix"]["data"]).reshape(3, 3)
    D = np.array(c["distortion_coefficients"]["data"])
    T_cam_lidar = np.array(yaml.safe_load(open(f"{ROOT}/calibration/cam-lidar-imu.yaml"))[cam]["T_cam_lidar"])
    T_base_cam = tq(T_BASE_LIDAR) @ np.linalg.inv(T_cam_lidar)
    return K, D, (c["image_width"], c["image_height"]), T_base_cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--cam", default="cam0")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out_w", type=int, default=960)
    ap.add_argument("--out_h", type=int, default=720)
    ap.add_argument("--fx", type=float, default=480.0)
    ap.add_argument("--gt", default="",
                    help="trajectory file in processed/trajectory/; default gt-tum.txt, else gt-tum-ours.txt "
                         "(data_prep/outdoor/make_gt.py) when the official one does not exist")
    a = ap.parse_args()

    out = f"{R}/test_data/spires/seq/{a.seq}"
    os.makedirs(f"{out}/rgb", exist_ok=True)
    K, D, (w, h), T_base_cam = calib(a.cam)
    Kn = np.array([[a.fx, 0, (a.out_w - 1) / 2], [0, a.fx, (a.out_h - 1) / 2], [0, 0, 1]])
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kn, (a.out_w, a.out_h), cv2.CV_16SC2)

    td = f"{ROOT}/sequences/{a.seq}/processed/trajectory"
    gtf = a.gt or ("gt-tum.txt" if os.path.exists(f"{td}/gt-tum.txt") else "gt-tum-ours.txt")
    gt = np.loadtxt(f"{td}/{gtf}")
    # our GT (make_gt.py): every image is kept for SLAM, but gt_tum.txt holds only the TLS-anchored frames
    # (gt-tum-ours-icp.txt, 2026-11-03, data_prep/outdoor/spires_cell_rebuild.md) so a walk that leaves the scanned area is
    # judged on its inside part
    anchored = None
    if gtf == "gt-tum-ours.txt" and os.path.exists(f"{td}/gt-tum-ours-icp.txt"):
        anchored = set(np.round(np.loadtxt(f"{td}/gt-tum-ours-icp.txt")[:, 0], 6))
    imgs = sorted(glob.glob(f"{ROOT}/sequences/{a.seq}/raw/{a.cam}/*.jpg"))[:: a.stride]
    rgb, poses, C = [], [], []
    for f in imgs:
        ts = float(os.path.basename(f)[:-4])
        i = int(np.argmin(np.abs(gt[:, 0] - ts)))
        if abs(gt[i, 0] - ts) > 0.010:
            continue
        T = tq(np.r_[gt[i, 1:4], gt[i, 4:8]]) @ T_base_cam
        name = f"rgb/{os.path.basename(f)}"
        if not os.path.exists(f"{out}/{name}"):
            cv2.imwrite(f"{out}/{name}", cv2.remap(cv2.imread(f), m1, m2, cv2.INTER_LINEAR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        rgb.append(f"{ts:.6f} {name}")
        if anchored is None or round(float(gt[i, 0]), 6) in anchored:
            poses.append(f"{ts:.6f} " + " ".join(f"{x:.9f}" for x in (*T[:3, 3], *q)))
        C.append(T[:3, 3])

    hdr = "# color images\n# file: oxford spires (undistorted pinhole)\n# timestamp filename\n"
    open(f"{out}/rgb.txt", "w").write(hdr + "\n".join(rgb) + "\n")
    open(f"{out}/depth.txt", "w").write(hdr + "\n".join(rgb) + "\n")
    open(f"{out}/gt_tum.txt", "w").write("# timestamp tx ty tz qx qy qz qw  (camera -> TLS map)\n"
                                         + "\n".join(poses) + "\n")
    np.savetxt(f"{out}/K.txt", Kn)
    C = np.array(C)
    meta = dict(seq=a.seq, cam=a.cam, stride=a.stride, gt_source=gtf, n_frames=len(rgb), n_images=len(imgs),
                n_gt_frames=len(poses), gt_anchored_only=anchored is not None,
                duration_s=float(rgb and float(rgb[-1].split()[0]) - float(rgb[0].split()[0])),
                path_m=float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()),
                extent_m=(C.max(0) - C.min(0)).round(1).tolist(), K=Kn.tolist())
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
