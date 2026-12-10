#!/usr/bin/env python3
"""
prep_scannetpp.py — ScanNet++ iPhone streams -> TUM-format sequences + GT.

Writes to /mnt/crucial (981 GB free) NOT / (189 GB): 8276 frames at 1920x1440
would be ~2.5 GB per scene, so frames are subsampled and downscaled.

GT comes from `aligned_pose` (4x4, camera-to-world in the laser-scan frame), so
the query and the TLS reference share one metric frame and the GT Sim(3) is
exact. The TUM position is the translation column directly — but the CONVENTION
IS CHECKED per scene (trajectory extent must be room-sized, a few metres); this
project has been burned by a world-to-camera mix-up that inflated APE 24x.
"""
import argparse, json, os, sys
import numpy as np

OUT = '/mnt/crucial/scannetpp_seq'
DATA = '/mnt/crucial/scannetpp/data'


def R_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([(R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s, 0.25*s])
    i = int(np.argmax([R[0,0], R[1,1], R[2,2]]))
    if i == 0:
        s = np.sqrt(1.0+R[0,0]-R[1,1]-R[2,2])*2
        return np.array([0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s, (R[2,1]-R[1,2])/s])
    if i == 1:
        s = np.sqrt(1.0+R[1,1]-R[0,0]-R[2,2])*2
        return np.array([(R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s, (R[0,2]-R[2,0])/s])
    s = np.sqrt(1.0+R[2,2]-R[0,0]-R[1,1])*2
    return np.array([(R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s, (R[1,0]-R[0,1])/s])


def prep_scene(scene, stride, max_w, force=False):
    import cv2
    sd = os.path.join(DATA, scene, 'iphone')
    mkv, pj = os.path.join(sd, 'rgb.mkv'), os.path.join(sd, 'pose_intrinsic_imu.json')
    if not (os.path.exists(mkv) and os.path.exists(pj)):
        return None, 'missing rgb.mkv or poses'
    if not os.path.exists(os.path.join(DATA, scene, 'scans', 'mesh_aligned_0.05.ply')):
        return None, 'no laser mesh (test split)'
    d = os.path.join(OUT, scene)
    if os.path.exists(os.path.join(d, 'gt_tum.txt')) and not force:
        return 'skip', None
    os.makedirs(os.path.join(d, 'rgb'), exist_ok=True)
    P = json.load(open(pj))
    cap = cv2.VideoCapture(mkv)
    rows, gt, K = [], [], None
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % stride == 0:
            key = f'frame_{i:06d}'
            if key in P:
                e = P[key]
                T = np.asarray(e['aligned_pose'], float)
                sc = min(1.0, max_w / fr.shape[1])
                if sc < 1.0:
                    fr = cv2.resize(fr, (int(fr.shape[1]*sc), int(fr.shape[0]*sc)))
                fn = f'rgb/{key}.jpg'
                cv2.imwrite(os.path.join(d, fn), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                ts = float(e['timestamp'])
                rows.append((ts, fn))
                q = R_to_quat(T[:3, :3])
                gt.append((ts, *T[:3, 3], *q))
                if K is None:
                    K = np.asarray(e['intrinsic'], float) * sc
                    K[2, 2] = 1.0
        i += 1
    cap.release()
    if len(rows) < 20:
        return None, f'only {len(rows)} usable frames'
    with open(os.path.join(d, 'rgb.txt'), 'w') as f:
        f.write('# color images\n# timestamp filename\n#\n')
        for ts, fn in rows:
            f.write(f'{ts:.6f} {fn}\n')
    with open(os.path.join(d, 'gt_tum.txt'), 'w') as f:
        f.write('# timestamp tx ty tz qx qy qz qw\n')
        for r in gt:
            f.write(' '.join(f'{v:.9f}' for v in r) + '\n')
    Pxyz = np.array([g[1:4] for g in gt])
    extent = float(np.linalg.norm(Pxyz.max(0) - Pxyz.min(0)))
    length = float(np.linalg.norm(np.diff(Pxyz, axis=0), axis=1).sum())
    np.savetxt(os.path.join(d, 'K.txt'), K)
    # convention sanity check: a handheld indoor scan spans metres, not hundreds
    warn = '' if 0.3 < extent < 60 else '  *** SUSPECT POSE CONVENTION ***'
    return dict(scene=scene, n=len(rows), extent=extent, length=length,
                fx=float(K[0, 0]), warn=warn), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', type=int, default=30)
    ap.add_argument('--stride', type=int, default=4)     # 60 fps -> 15 fps
    ap.add_argument('--max-width', type=int, default=960)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    done = 0
    for scene in sorted(os.listdir(DATA)):
        if done >= a.scenes:
            break
        try:
            res, err = prep_scene(scene, a.stride, a.max_width, a.force)
        except Exception as e:                                    # noqa: BLE001
            print(f'  {scene}: ERROR {e}', flush=True); continue
        if res == 'skip':
            print(f'  {scene}: already prepared', flush=True); done += 1; continue
        if err:
            print(f'  {scene}: skip ({err})', flush=True); continue
        print(f"  {scene}: {res['n']} frames  extent {res['extent']:.1f} m  "
              f"path {res['length']:.1f} m  fx {res['fx']:.0f}{res['warn']}", flush=True)
        done += 1
    print(f'  prepared/verified {done} scenes -> {OUT}')


if __name__ == '__main__':
    main()
