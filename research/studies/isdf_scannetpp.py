#!/usr/bin/env python3
"""isdf_scannetpp.py -- run iSDF (Ortiz et al., RSS 2022) online on a ScanNet++
iPhone RGB-D stream and turn the resulting SDF into a line map.

Prototype for the "real-time iSDF next to Structure-PLP-SLAM" idea: does a
continually-trained SDF, fed posed depth at frame rate, yield crease lines that
are closer to the Faro reference than the monocular SLAM line map?

Four steps, one scene at a time:
  prep   ScanNet++ iphone stream -> the ScanNet layout iSDF's loader expects
         (frames/depth/{i}.png uint16 mm, frames/color/{i}.jpg, traj.txt 4x4
         rows camera-to-world, ScanNet-style intrinsics file, a bounds mesh).
  run    headless iSDF (no cv2 windows), REAL-TIME SIMULATION: iSDF advances the
         frame index by wall-clock spent training (frame = t_train * fps), so
         slow training skips frames exactly as it would on a robot. Exports the
         marching-cubes mesh + timing/memory stats.
  lines  crease edges of the iSDF mesh -> grown segments, the SAME extractor
         used for the Faro reference (data_prep/common/build_lidar_maps_scannetpp_crease).
  score  iSDF lines vs the Structure-PLP-SLAM mono map on the same scene:
         distance to the Faro mesh, length, precision/completeness against the
         crease reference.

CAVEAT the reader must carry: iSDF here uses the GT (laser-aligned) poses, so it
is an upper bound on what a coupled SLAM+iSDF would get; the SLAM map uses its
own poses aligned to GT by Sim(3). Poses are the next thing to couple.
"""
import argparse, glob, json, os, sys, time
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f'{R}/attic/2026-09-10_cleanup/tools')      # scannetpp_depth
sys.path.insert(0, f'{R}/third_party/iSDF')
DATA = '/mnt/crucial/scannetpp/data'
SEQ = '/mnt/crucial/scannetpp_seq'
OUT = '/mnt/crucial/scannetpp_isdf'
H, W = 192, 256
VARIANT = ''          # '' = iPhone depth; 'da3' etc. = same frames, another depth source


def _d(scene):
    return f'{OUT}/{scene}' + (f'_{VARIANT}' if VARIANT else '')


# ----------------------------------------------------------------- prep
def prep(scene, stride, margin):
    import cv2
    from scannetpp_depth import load_all
    d = _d(scene)
    if os.path.exists(f'{d}/traj.txt'):
        print(f'{scene}: prepared'); return d
    os.makedirs(f'{d}/frames/depth', exist_ok=True)
    os.makedirs(f'{d}/frames/color', exist_ok=True)
    P = json.load(open(f'{DATA}/{scene}/iphone/pose_intrinsic_imu.json'))
    D = load_all(f'{DATA}/{scene}/iphone/depth.bin')
    n = min(len(D), len(P))
    idx = list(range(0, n, stride))
    Ts, k = [], 0
    for i in idx:
        key = f'frame_{i:06d}'
        rgb = f'{SEQ}/{scene}/rgb/{key}.jpg'          # prep_scannetpp wrote stride-4 frames
        if key not in P or not os.path.exists(rgb):
            continue
        dep = D[i].astype(np.float32)
        dep[~np.isfinite(dep) | (dep <= 0)] = 0
        cv2.imwrite(f'{d}/frames/depth/{k}.png', (dep * 1000).astype(np.uint16))
        im = cv2.imread(rgb)
        cv2.imwrite(f'{d}/frames/color/{k}.jpg', cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
        Ts.append(np.asarray(P[key]['aligned_pose'], float).reshape(-1))
        k += 1
    Ts = np.array(Ts)
    np.savetxt(f'{d}/traj.txt', Ts)
    K = np.asarray(P[f'frame_{idx[0]:06d}']['intrinsic'], float) * (W / 1920.0)
    with open(f'{d}/intrinsics.txt', 'w') as f:
        f.write(f'fx_depth = {K[0,0]}\nfy_depth = {K[1,1]}\nmx_depth = {K[0,2]}\n'
                f'my_depth = {K[1,2]}\ndepthWidth = {W}\ndepthHeight = {H}\n')
    # scene bounds: iSDF wants them a priori. Trajectory box + margin -- known
    # online (poses), no peeking at the laser scan.
    import trimesh
    C = Ts.reshape(-1, 4, 4)[:, :3, 3]
    lo, hi = C.min(0) - margin, C.max(0) + margin
    box = trimesh.creation.box(extents=hi - lo, transform=trimesh.transformations.translation_matrix((lo + hi) / 2))
    os.makedirs(f'{d}/gt', exist_ok=True)
    box.export(f'{d}/gt/mesh.obj')
    print(f'{scene}: {k} frames, bounds {np.round(hi - lo, 1)} m')
    return d


def write_config(d, fps, steps, max_depth):
    cfg = json.load(open(f'{R}/third_party/iSDF/isdf/train/configs/scannet.json'))
    cfg['dataset'] = dict(format='ScanNet', seq_dir=d + '/', gt_sdf_dir=d + '/gt/',
                          scannet_dir=d + '/', depth_scale=1000.0, fps=fps,
                          intrinsics_file=f'{d}/intrinsics.txt', noisy_depth=0)
    cfg['eval'].update(do_vox_comparison=0, do_eval=0, sdf_eval=0, mesh_eval=0)
    cfg['save'].update(save_checkpoints=0, save_slices=0, save_meshes=0)
    cfg['trainer']['steps'] = steps
    cfg['sample']['depth_range'] = [0.07, max_depth]
    path = f'{d}/config.json'
    json.dump(cfg, open(path, 'w'), indent=2)
    return path


# ----------------------------------------------------------------- run
def run(scene, fps, grid_dim, max_depth, extra_steps, tag, hidden, embed):
    import torch
    from isdf.modules import trainer
    d = _d(scene)
    cfg = write_config(d, fps, 10 ** 7, max_depth)
    if hidden or embed:                       # capacity variants of the MLP
        c = json.load(open(cfg))
        if hidden:
            c['model']['hidden_feature_size'] = hidden
        if embed:
            c['model']['embedding']['n_embed_funcs'] = embed
        json.dump(c, open(cfg, 'w'), indent=2)
    dev = 'cuda'
    torch.cuda.reset_peak_memory_stats()
    tr = trainer.Trainer(dev, cfg, incremental=True, grid_dim=grid_dim)
    n = len(tr.scene_dataset)
    t0 = time.time(); t = 0; break_at = -1
    while True:
        if t == break_at:
            break
        finish = tr.steps_since_frame == tr.optim_frames
        if finish or t == 0:
            add = True if t == 0 else tr.check_keyframe_latest()
            if add:
                fid = tr.get_latest_frame_id()
                if fid >= n:
                    break_at = t + extra_steps
                else:
                    tr.add_frame(tr.get_data([fid]))
                    if t == 0:
                        tr.last_is_keyframe = True; tr.optim_frames = 200
        losses, _ = tr.step()
        if t % 500 == 0:
            print(f'  step {t:6d}  seq t {tr.tot_step_time:6.1f}s  frame {tr.get_latest_frame_id():5d}/{n}  '
                  f'kf {len(tr.frames) - 1:3d}  loss {losses["total_loss"].item():.4f}', flush=True)
        t += 1
    wall = time.time() - t0
    mesh = tr.mesh_rec()
    mesh.export(f'{d}/{tag}_mesh.ply')
    stats = dict(scene=scene, method=tag, frames=n, fps=fps, seq_seconds=n / fps, train_seconds=tr.tot_step_time,
                 wall_seconds=wall, steps=t, keyframes=int(len(tr.frames)),
                 peak_gpu_MiB=torch.cuda.max_memory_allocated() / 2 ** 20,
                 params=sum(p.numel() for p in tr.sdf_map.parameters()),
                 grid_dim=grid_dim, mesh_vertices=len(mesh.vertices), hidden=hidden, embed=embed)
    json.dump(stats, open(f'{d}/{tag}_stats.json', 'w'), indent=2)
    print(json.dumps(stats, indent=2))


# ----------------------------------------------------------------- tsdf
def tsdf(scene, voxel, stride, max_depth):
    """Classical control: KinectFusion-style TSDF integration of the SAME posed
    depth frames (Open3D ScalableTSDFVolume, CPU). No learning, no smoothing
    prior -- what a real-time volumetric fusion gives the crease extractor."""
    import cv2, open3d as o3d
    d = _d(scene)
    Ts = np.loadtxt(f'{d}/traj.txt').reshape(-1, 4, 4)
    K = dict(l.split(' = ') for l in open(f'{d}/intrinsics.txt').read().splitlines())
    intr = o3d.camera.PinholeCameraIntrinsic(W, H, float(K['fx_depth']), float(K['fy_depth']),
                                             float(K['mx_depth']), float(K['my_depth']))
    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=4 * voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor)
    t0 = time.time(); k = 0
    for i in range(0, len(Ts), stride):
        dep = o3d.io.read_image(f'{d}/frames/depth/{i}.png')
        col = o3d.io.read_image(f'{d}/frames/color/{i}.jpg')
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            col, dep, depth_scale=1000.0, depth_trunc=max_depth, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, np.linalg.inv(Ts[i]))
        k += 1
    t_int = time.time() - t0
    mesh = vol.extract_triangle_mesh()
    o3d.io.write_triangle_mesh(f'{d}/tsdf_mesh.ply', mesh)
    stats = dict(scene=scene, method='tsdf', frames=k, fps=60.0 / (4 * stride), seq_seconds=len(Ts) / 15.0,
                 integrate_seconds=t_int, ms_per_frame=1e3 * t_int / k, voxel=voxel,
                 mesh_vertices=len(mesh.vertices), wall_seconds=time.time() - t0)
    json.dump(stats, open(f'{d}/tsdf_stats.json', 'w'), indent=2)
    print(json.dumps(stats, indent=2))


# ----------------------------------------------------------------- lines
def observed_cloud(d, stride=10):
    """Back-projected depth of every `stride`-th frame, in world -- what the
    camera actually saw. iSDF fills unobserved space with plausible surface
    (that is a feature of the SDF), and marching cubes happily meshes it; the
    crease extractor must only run where there was a measurement."""
    import cv2
    Ts = np.loadtxt(f'{d}/traj.txt').reshape(-1, 4, 4)
    K = dict(l.split(' = ') for l in open(f'{d}/intrinsics.txt').read().splitlines())
    fx, fy, cx, cy = [float(K[k]) for k in ('fx_depth', 'fy_depth', 'mx_depth', 'my_depth')]
    pts = []
    for i in range(0, len(Ts), stride):
        dep = cv2.imread(f'{d}/frames/depth/{i}.png', -1).astype(np.float32) / 1000
        v, u = np.nonzero((dep > 0) & (dep < 6.0)); z = dep[v, u]
        P = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, np.ones_like(z)], 1)
        pts.append((Ts[i] @ P.T).T[:, :3])
    return np.concatenate(pts)


def lines(scene, dihedral, voxel, crop, tag, smooth=0, out_tag=None):
    out_tag = out_tag or tag
    import open3d as o3d
    from scipy.spatial import cKDTree
    import sys
    import os
    sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
    from build_lidar_maps_scannetpp_crease import crease_points, grow
    d = _d(scene)
    m = o3d.io.read_triangle_mesh(f'{d}/{tag}_mesh.ply')
    if crop > 0:
        obs = observed_cloud(d)
        V = np.asarray(m.vertices)
        keep = cKDTree(obs).query(V, k=1, distance_upper_bound=crop)[0] < crop
        F = np.asarray(m.triangles)
        m.triangles = o3d.utility.Vector3iVector(F[keep[F].all(1)])
        m.remove_unreferenced_vertices()
        print(f'{scene}/{tag}: crop to observed space ({crop} m): {len(V)} -> {len(m.vertices)} vertices')
        o3d.io.write_triangle_mesh(f'{d}/{tag}_mesh_crop.ply', m)
    if smooth > 0:                          # sensor-noise creases are not structure
        m = m.filter_smooth_taubin(number_of_iterations=smooth)
    P = crease_points(m, dihedral, voxel)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(voxel)
    P = np.asarray(pc.points)
    S = grow(P, 0.12, 12, 3.0, 0.04, 0.15, 0.25, 12.0)      # = reference builder defaults
    ln = np.linalg.norm(S[:, 3:6] - S[:, :3], axis=1) if len(S) else np.zeros(1)
    np.savez_compressed(f'{d}/{out_tag}_lines.npz', lines=S, n_points=len(P), method=f'{out_tag}_crease', scene=scene,
                        dihedral=dihedral, smooth=smooth)
    print(f'{scene}/{out_tag}: {len(P)} crease pts -> {len(S)} lines, med len {np.median(ln):.2f} m')


# ----------------------------------------------------------------- depth-image lines
def depthlsd(scene, stride, min_obs, occl):
    """Per-frame LSD on the depth image / rendered normal map, lifted with the
    frame's own depth, fused across frames (attic depth_lines + fuse_line_map --
    the dropped depth-cell builder). Occlusion-edge filter ON by default: depth
    silhouettes are view-dependent and have no counterpart in the reference."""
    import cv2
    from depth_lines import extract_from_depth
    from fuse_line_map import fuse
    d = _d(scene)
    Ts = np.loadtxt(f'{d}/traj.txt').reshape(-1, 4, 4)
    K = dict(l.split(' = ') for l in open(f'{d}/intrinsics.txt').read().splitlines())
    Km = np.array([[float(K['fx_depth']), 0, float(K['mx_depth'])], [0, float(K['fy_depth']), float(K['my_depth'])], [0, 0, 1]])
    for method in ('normal_lsd',):        # depth_lsd (LSD on the raw depth image) yields ~nothing here
        t0 = time.time(); segs, ps = [], []
        for i in range(0, len(Ts), stride):
            dep = cv2.imread(f'{d}/frames/depth/{i}.png', -1).astype(np.float32) / 1000
            dep[(dep <= 0) | (dep > 6.0)] = np.nan
            try:
                L, _ = extract_from_depth(method, dep, Km, occl=occl, jump=0.10)
            except Exception:
                continue
            if len(L):
                segs.append(L); ps.append(Ts[i])
        M, sup = fuse(segs, ps, min_obs=min_obs)
        ln = np.linalg.norm(M[:, 3:] - M[:, :3], axis=1) if len(M) else np.zeros(1)
        np.savez_compressed(f'{d}/{method}_lines.npz', lines=M.astype(np.float32), support=sup, n_frames=len(segs),
                            method=method, scene=scene)
        json.dump(dict(scene=scene, method=method, frames=len(segs), seq_seconds=len(Ts) / 15.0,
                       ms_per_frame=1e3 * (time.time() - t0) / max(len(segs), 1), min_obs=min_obs, occl=occl),
                  open(f'{d}/{method}_stats.json', 'w'), indent=2)
        print(f'{scene}/{method}: {len(segs)} frames -> {len(M)} landmarks, med len {np.median(ln):.2f} m, '
              f'{1e3 * (time.time() - t0) / max(len(segs), 1):.0f} ms/frame')


def planes(scene, src='tsdf'):
    """Plane-intersection lines of the fused surface (research/studies/plane_lines.py),
    at the setting that scored best on 00777c41d4."""
    import open3d as o3d
    from plane_lines import fit_planes, plane_lines
    d = _d(scene)
    f = f'{d}/{src}_mesh_crop.ply'
    if not os.path.exists(f):
        f = f'{d}/{src}_mesh.ply'
    m = o3d.io.read_triangle_mesh(f)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(m.vertices))).voxel_down_sample(0.03)
    P = np.asarray(pc.points); t0 = time.time()
    pl = fit_planes(P, 0.03, 400, 120, 0.08)
    S = plane_lines(P, pl, 30.0, 0.06, 0.20, 0.25, 3)
    ln = np.linalg.norm(S[:, 3:] - S[:, :3], axis=1) if len(S) else np.zeros(1)
    np.savez_compressed(f'{d}/{src}_planes_lines.npz', lines=S, n_planes=len(pl), method='plane_int', scene=scene)
    print(f'{scene}/{src}_planes: {len(P)} pts -> {len(pl)} planes -> {len(S)} lines, med len {np.median(ln):.2f} m, {time.time() - t0:.0f} s')


# ----------------------------------------------------------------- score
def _mesh_dist(sc, S):
    import open3d as o3d
    u = np.linspace(0.1, 0.9, 5)
    P = (S[:, None, :3] * (1 - u)[None, :, None] + S[:, None, 3:6] * u[None, :, None]).reshape(-1, 3).astype(np.float32)
    return sc.compute_distance(o3d.core.Tensor(P)).numpy().reshape(len(S), 5)


def score(scene):
    import open3d as o3d
    from splp_cells import splp_pairs
    from space_common import gt_corr
    d = _d(scene)
    m = o3d.io.read_triangle_mesh(f'{DATA}/{scene}/scans/mesh_aligned_0.05.ply')
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    ref = np.load(f'{R}/evaluation/lidar_maps_scannetpp/{scene}__crease.npz')['lines']
    cands = {}
    for cell, pid, M, L, s, Rm, t, tau in splp_pairs('scannetpp', cap=10 ** 9):
        if pid == scene:
            cands['Structure-PLP-SLAM mono'] = np.hstack([(s * (Rm @ M[:, :3].T)).T + t, (s * (Rm @ M[:, 3:6].T)).T + t])
            break
    for f in sorted(glob.glob(f'{d}/*_lines.npz')):
        tag = os.path.basename(f)[:-10]
        cands[f'{tag} crease (GT poses)'] = np.load(f)['lines']
    print(f'{scene}: reference {len(ref)} crease lines, med len '
          f'{np.median(np.linalg.norm(ref[:, 3:6] - ref[:, :3], axis=1)):.2f} m')
    print(f'{"map":30s} {"n":>5s} {"medlen":>7s} {"<5cm":>6s} {"<10cm":>6s} {"prec":>6s} {"compl":>6s}')
    rows = {}
    for nm, S in cands.items():
        if len(S) == 0:
            rows[nm] = dict(n=0); continue
        ln = np.linalg.norm(S[:, 3:6] - S[:, :3], axis=1)
        dm = _mesh_dist(sc, S).max(1)
        qi, _ = gt_corr(S, ref, ang=10, perp=0.15, ov=0.3)          # candidate lines with a ref partner
        ri, _ = gt_corr(ref, S, ang=10, perp=0.15, ov=0.3)          # ref lines covered by some candidate
        rows[nm] = dict(n=int(len(S)), medlen=float(np.median(ln)), on5=float((dm < .05).mean()),
                        on10=float((dm < .10).mean()), prec=len(qi) / len(S), compl=len(ri) / len(ref))
        print(f'{nm:30s} {len(S):5d} {np.median(ln):7.2f} {(dm < .05).mean():6.2f} {(dm < .10).mean():6.2f} '
              f'{len(qi) / len(S):6.2f} {len(ri) / len(ref):6.2f}')
    json.dump(dict(scene=scene, n_ref=int(len(ref)), rows=rows), open(f'{d}/score.json', 'w'), indent=1)
    for f in sorted(glob.glob(f'{d}/*_stats.json')):
        st = json.load(open(f))
        if 'train_seconds' in st:
            extra = (f'trained {st["train_seconds"]:.0f} s for {st["seq_seconds"]:.0f} s of sequence, {st["keyframes"]} kf, '
                     f'peak GPU {st["peak_gpu_MiB"]:.0f} MiB, {st["params"] / 1e3:.0f}k params')
        elif 'peak_gpu_MiB' in st:
            extra = f'{st["ms_per_frame"]:.1f} ms/frame GPU, peak {st["peak_gpu_MiB"]:.0f} MiB, {st["params"] / 1e6:.0f}M params'
        else:
            extra = f'{st["ms_per_frame"]:.1f} ms/frame CPU' + (f', voxel {st["voxel"]} m' if 'voxel' in st else '')
        print(f'{st.get("method", os.path.basename(f)[:-11]):10s} {st["frames"]} frames: {extra}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['prep', 'run', 'tsdf', 'lines', 'depthlsd', 'planes', 'score', 'all'])
    ap.add_argument('--scene', default='00777c41d4')
    ap.add_argument('--variant', default='', help='depth source suffix: scene dir <scene>_<variant>')
    ap.add_argument('--tag', default='isdf', help='mesh source name: isdf | tsdf | a run variant')
    ap.add_argument('--stride', type=int, default=4, help='iphone stream is 60 fps; 4 -> 15 fps')
    ap.add_argument('--margin', type=float, default=2.5, help='scene bounds = trajectory box + margin (m)')
    ap.add_argument('--grid-dim', type=int, default=320)
    ap.add_argument('--max-depth', type=float, default=6.0)
    ap.add_argument('--extra-steps', type=int, default=400)
    ap.add_argument('--hidden', type=int, default=0, help='iSDF MLP width override (default 256)')
    ap.add_argument('--embed', type=int, default=0, help='iSDF positional-encoding bands override (default 5)')
    ap.add_argument('--tsdf-voxel', type=float, default=0.02)
    ap.add_argument('--tsdf-stride', type=int, default=1, help='in prepared (15 fps) frames')
    ap.add_argument('--dihedral', type=float, default=35.0)
    ap.add_argument('--voxel', type=float, default=0.03)
    ap.add_argument('--smooth', type=int, default=0, help='Taubin smoothing iterations before crease detection')
    ap.add_argument('--out-tag', default=None)
    ap.add_argument('--lsd-stride', type=int, default=10)
    ap.add_argument('--min-obs', type=int, default=2)
    ap.add_argument('--no-occl', action='store_true')
    ap.add_argument('--crop', type=float, default=0.08, help='keep mesh within this distance of observed depth (m); 0 = off')
    a = ap.parse_args()
    global VARIANT
    VARIANT = a.variant
    fps = 60.0 / a.stride
    if a.step in ('prep', 'all'):
        prep(a.scene, a.stride, a.margin)
    if a.step in ('run', 'all'):
        run(a.scene, fps, a.grid_dim, a.max_depth, a.extra_steps, a.tag, a.hidden, a.embed)
    if a.step == 'tsdf':
        tsdf(a.scene, a.tsdf_voxel, a.tsdf_stride, a.max_depth)
    if a.step in ('lines', 'all'):
        lines(a.scene, a.dihedral, a.voxel, a.crop, a.tag, a.smooth, a.out_tag)
    if a.step == 'depthlsd':
        depthlsd(a.scene, a.lsd_stride, a.min_obs, not a.no_occl)
    if a.step == 'planes':
        planes(a.scene, a.tag)
    if a.step in ('score', 'all'):
        score(a.scene)


if __name__ == '__main__':
    main()
