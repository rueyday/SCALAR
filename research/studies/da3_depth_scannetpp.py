#!/usr/bin/env python3
"""da3_depth_scannetpp.py -- the FEED-FORWARD RGB rung: Depth Anything 3 depth
for the same ScanNet++ frames, written as a `<scene>_da3` variant of the
research/studies/isdf_scannetpp.py scene layout so TSDF / plane / normal-LSD line maps and
the scoring run unchanged on predicted instead of sensed depth.

Pose-conditioned mode: the GT (laser-aligned) camera poses and intrinsics are
given to DA3 (`extrinsics` = world-to-camera, `align_to_input_ext_scale=True`)
so its depth is on the metric scale of the poses -- the same information the
iPhone pipeline has. Windows of `--window` frames at `--stride` (in 15 fps
prepared frames). Records ms/frame and peak GPU memory as the rung's cost.

    python research/studies/da3_depth_scannetpp.py --scene 00777c41d4
"""
import argparse, glob, json, os, shutil, sys, time
import numpy as np

sys.path.insert(0, os.path.expanduser('~/Depth-Anything-3/src'))
OUT = '/mnt/crucial/scannetpp_isdf'
SEQ = '/mnt/crucial/scannetpp_seq'
H, W = 192, 256
MODEL = 'depth-anything/DA3NESTED-GIANT-LARGE'


def main():
    import cv2, torch
    from depth_anything_3.api import DepthAnything3
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='00777c41d4')
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--window', type=int, default=24)
    ap.add_argument('--process-res', type=int, default=504)
    a = ap.parse_args()
    src = f'{OUT}/{a.scene}'; dst = f'{OUT}/{a.scene}_da3'
    Ts = np.loadtxt(f'{src}/traj.txt').reshape(-1, 4, 4)
    rgb = sorted(glob.glob(f'{SEQ}/{a.scene}/rgb/*.jpg'))
    assert len(rgb) == len(Ts), (len(rgb), len(Ts))
    im0 = cv2.imread(rgb[0]); sc = im0.shape[1] / 1920.0
    P = json.load(open(f'/mnt/crucial/scannetpp/data/{a.scene}/iphone/pose_intrinsic_imu.json'))
    K = np.asarray(P[sorted(P)[0]]['intrinsic'], float) * sc; K[2, 2] = 1.0
    idx = list(range(0, len(Ts), a.stride))
    os.makedirs(f'{dst}/frames/depth', exist_ok=True); os.makedirs(f'{dst}/frames/color', exist_ok=True)
    shutil.copyfile(f'{src}/intrinsics.txt', f'{dst}/intrinsics.txt')
    if os.path.exists(f'{src}/gt/mesh.obj'):                # exFAT: no chmod, so no copytree
        os.makedirs(f'{dst}/gt', exist_ok=True)
        shutil.copyfile(f'{src}/gt/mesh.obj', f'{dst}/gt/mesh.obj')
    np.savetxt(f'{dst}/traj.txt', Ts[idx].reshape(len(idx), -1))
    for k, i in enumerate(idx):
        shutil.copyfile(f'{src}/frames/color/{i}.jpg', f'{dst}/frames/color/{k}.jpg')

    dev = 'cuda'
    model = DepthAnything3.from_pretrained(MODEL).to(dev).eval()
    n_par = sum(p.numel() for p in model.parameters())
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); done = 0
    for w0 in range(0, len(idx), a.window):
        ii = idx[w0:w0 + a.window]
        ext = np.stack([np.linalg.inv(Ts[i]) for i in ii]).astype(np.float32)       # world-to-camera
        ixt = np.repeat(K[None].astype(np.float32), len(ii), 0)
        with torch.no_grad():
            pred = model.inference([rgb[i] for i in ii], extrinsics=ext, intrinsics=ixt,
                                   align_to_input_ext_scale=True, process_res=a.process_res)
        for j, i in enumerate(ii):
            dep = np.asarray(pred.depth[j], np.float32)
            dep = cv2.resize(dep, (W, H), interpolation=cv2.INTER_AREA)
            dep[~np.isfinite(dep) | (dep <= 0)] = 0
            cv2.imwrite(f'{dst}/frames/depth/{w0 + j}.png', (dep * 1000).astype(np.uint16))
        done += len(ii)
        if w0 == 0:
            print(f'first window: metric={pred.is_metric} scale_factor={pred.scale_factor} '
                  f'depth med {np.median(pred.depth[0]):.2f} m', flush=True)
        if (w0 // a.window) % 10 == 0:
            print(f'  {done}/{len(idx)} frames, {(time.time() - t0) / done * 1e3:.0f} ms/frame', flush=True)
    stats = dict(scene=a.scene, method='da3', frames=done, seq_seconds=len(Ts) / 15.0,
                 ms_per_frame=1e3 * (time.time() - t0) / done, peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2 ** 20,
                 params=n_par, window=a.window, stride=a.stride, process_res=a.process_res, model=MODEL)
    json.dump(stats, open(f'{dst}/da3_stats.json', 'w'), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
