#!/usr/bin/env python3
"""UrbanVerse rendered-SLAM pairs: the OUTDOOR training source (2026-12-02, Ruey: "Let's continue with UrbanVerse it fit us more").
Scenes = UCLA-VAIL/UrbanVerse-Training-Scenes (CC-BY-4.0; procedural "cousins" of 64 real city-tour routes), flattened by convert_usd.py
to ~/datasets/urbanverse/conv/<scene>/.  Recipe = the HM3D / MP3D DIVERSE pipeline (render_diverse.draw_regime / walk_poses / degrade /
write_cfg, build_diverse.do_walk: Structure-PLP-SLAM -> ScanNet++ GT-pose rule -> halves / thirds > 3200 -> reference -> labels) with the
outdoor changes:
  * LIT rendering (UrbanVerse textures carry no baked light): ambient + a sun (elevation U(20, 75) deg, random azimuth) + a weak sky fill,
    sky-coloured background drawn per walk; zfar 250 m.
  * walkable = free_grid on the ground level (largest up-facing area peak), restricted to cells >= 8 m inside the ground and within 10 m of a
    TALL structure (horizontal ray at 3 m), so walks follow building fronts instead of crossing empty plazas; largest connected component, >= MIN_FREE m^2.
  * reference = mesh crease lines (25/35/50 deg) of the whole scene, ALL heights (no storey band); per pair a crop drawn as
    corridor (.5: lines within U(5, 30) m of the trajectory, xy) / box (.3: trajectory box + U(5, 30) m) / partial (.2: corridor of a
    30-70% time slice); > 3200 -> the 3200 LONGEST (the Spires pr6k32_len rule); < 30 -> box + 30 m.  Labels: benchmark rule, perp 0.25
    (the Spires GT-rule perp).
Scene id = 'uv' + crc32(base route)[:6 hex] + 'c' + cousin (11 chars; pack splits by id[:11], so pass the val route's cousins to --valid).
    python build_urbanverse.py walks [--scenes all|ids|names] [--walks 24] [--procs 4]  -> evaluation/urbanverse/pairs_div/<id>_d<k>.npz
"""
import argparse, glob, json, os, re, shutil, sys, zlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f'{R}/data_prep/mp3d', f'{R}/data_prep/common', f'{R}/data_prep/urbanverse']
CONV = os.path.expanduser('~/datasets/urbanverse/conv')
E = f'{R}/evaluation/urbanverse'
REF, OUT, SEQ = f'{E}/ref', f'{E}/pairs_div', os.path.expanduser('~/uv_seq')
CPUS = os.environ.get('MP3D_CPUS', '0-23')
MIN_FREE = float(os.environ.get('UV_MIN_FREE', 20))   # m^2
CLEAR = float(os.environ.get('UV_CLEAR', 0.5))        # m horizontal clearance
NEAR = float(os.environ.get('UV_NEAR', 10))           # m: a walk cell must see a tall structure within NEAR m ...
NEAR_H = float(os.environ.get('UV_NEAR_H', 3.0))      # ... at NEAR_H m above the ground (above cars / bollards)
EDGE = float(os.environ.get('UV_EDGE', 8))            # m: minimum distance from the end of the ground
PITCH = (-15, 8)                                      # deg, base camera pitch (indoor set: -35..10; outdoors that films the pavement)
CAP, PERP = 3200, 0.25


def scene_id(name):
    m = re.match(r'(.+)_Cousin_(\d+)$', name)
    return f'uv{zlib.crc32(m.group(1).encode()):08x}'[:8] + f'c{int(m.group(2)):02d}'


def scenes(sel='all'):
    """-> {id: conv dir}"""
    out = {scene_id(os.path.basename(d)): d for d in sorted(glob.glob(f'{CONV}/*_Cousin_*')) if os.path.exists(f'{d}/materials.json')}   # written last by convert_usd
    if sel != 'all':
        want = sel.split(',')
        out = {i: d for i, d in out.items() if i in want or os.path.basename(d) in want}
    return out


def geometry(d):
    tri = np.load(f'{d}/geom.npz')['tri']
    V, inv = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    return V.astype(float), inv.reshape(-1, 3)


def ground_level(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); a = np.linalg.norm(n, axis=1); n = n / (a[:, None] + 1e-12)
    c = V[F].mean(1); up = n[:, 2] > 0.9
    h, e = np.histogram(c[up, 2], bins=np.arange(c[:, 2].min() - 0.05, c[:, 2].max() + 0.1, 0.05), weights=a[up])
    i = int(np.argmax(h))
    return dict(z=float((e[i] + e[i + 1]) / 2), lo=V.min(0), hi=V.max(0))


def walk_grid(rs, lv):
    """free_grid cells that (a) are >= EDGE m inside the ground (walks never look out over the slab edge) and (b) see a TALL structure
    (horizontal ray at NEAR_H m, above cars / bollards) within NEAR m in one of 16 directions; then the largest connected component."""
    import render_walks as RW, open3d as o3d
    from scipy.ndimage import distance_transform_edt
    lo, g, zf = RW.free_grid(rs, lv, CLEAR)
    xs = np.arange(lo[0], lv['hi'][0] + 0.5, RW.CELL); ys = np.arange(lo[1], lv['hi'][1] + 0.5, RW.CELL)
    X, Y = np.meshgrid(xs, ys, indexing='ij'); assert X.shape == g.shape, (X.shape, g.shape)
    cast = lambda Q, dv: rs.cast_rays(o3d.core.Tensor(np.c_[Q, np.broadcast_to(dv, Q.shape)].astype(np.float32)))['t_hit'].numpy()
    Q = np.c_[X.ravel(), Y.ravel(), np.full(X.size, lv['z'] + 1.0)].astype(np.float32)
    ground = (cast(Q, [0, 0, -1]) < 3.0).reshape(g.shape)
    inside = distance_transform_edt(np.pad(ground, 1))[1:-1, 1:-1] * RW.CELL >= EDGE
    Q[:, 2] = lv['z'] + NEAR_H; near = np.zeros(X.size, bool)
    for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        near |= cast(Q, [np.cos(a), np.sin(a), 0]) < NEAR
    g = RW.largest_cc(g & inside & near.reshape(g.shape))
    return lo, g, zf


# ------------------------------------------------------------------------------------------------------------------------------- refs
def ref_one(sid, d, box=None):
    """box = (lo_xy, hi_xy): keep only faces with a vertex inside (UV_REF_CROP; CraftBench's ~30 km environment made the crease grow take ~5 h per angle)."""
    import build_crease_ref as CR, trimesh, open3d as o3d
    outs = {deg: f'{REF}/{sid}__crease{"" if deg == 35 else deg}.npz' for deg in (35, 25, 50)}
    if not all(os.path.exists(o) for o in outs.values()):
        V, F = geometry(d)
        if box is not None:
            inb = np.all((V[:, :2] >= box[0]) & (V[:, :2] <= box[1]), axis=1)
            F = F[inb[F].any(1)]
            print(f'  {sid}: ref cropped to the walkable box + margin, {len(F)} faces', flush=True)
        m = trimesh.Trimesh(V, F, process=False); m.remove_unreferenced_vertices(); m.merge_vertices(digits_vertex=4)
        for deg, out in outs.items():
            if os.path.exists(out):
                continue
            P = CR.crease_points(np.asarray(m.vertices, float), np.asarray(m.faces), deg)
            P = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.03).points)
            if len(P) > 3 * CR.MAX_PTS:
                P = P[np.random.default_rng(0).choice(len(P), 3 * CR.MAX_PTS, replace=False)]
            S = CR.grow(P, 0.12, 12, 3.0, 0.04, 0.15, 0.25, 12.0)
            np.savez_compressed(out + '.tmp.npz', lines=S, n_points=len(P), method='crease', scene=sid, dihedral=deg)
            os.replace(out + '.tmp.npz', out)
            print(f'  {sid} crease {deg}: {len(P)} pts -> {len(S)} lines', flush=True)
    return {deg: np.load(o)['lines'].astype(float) for deg, o in outs.items()}


def ref_regime(refs, floor, traj, rng):
    """Outdoor reference crop (replaces build_diverse.ref_regime; floor unused: all heights)."""
    from scipy.spatial import cKDTree
    deg = [25, 35, 50][rng.choice(3, p=[.25, .5, .25])]
    L = refs[deg]; crop = ['corridor', 'box', 'partial'][rng.choice(3, p=[.5, .3, .2])]
    mid = (L[:, :2] + L[:, 3:5]) / 2; m = float(rng.uniform(5, 30)); info = dict(ref_deg=deg, ref_crop=crop, ref_margin=m)
    def corridor(P, m):
        P = P[:, :2][::max(1, len(P) // 2000)]
        return cKDTree(P).query(mid, distance_upper_bound=m)[0] <= m
    def box(P, m):
        lo, hi = P.min(0)[:2] - m, P.max(0)[:2] + m
        return np.all((mid >= lo) & (mid <= hi), axis=1)
    if crop == 'corridor':
        keep = corridor(traj, m)
    elif crop == 'box':
        keep = box(traj, m)
    else:
        fr = rng.uniform(0.3, 0.7); a = rng.uniform(0, 1 - fr); n = len(traj)
        keep = corridor(traj[int(a * n):max(int((a + fr) * n), int(a * n) + 2)], m); info['ref_slice'] = float(fr)
    if keep.sum() < 30:
        keep = box(traj, 30.0); info['ref_crop'] += '(fallback)'
    if keep.sum() > CAP:
        idx = np.flatnonzero(keep); ln = np.linalg.norm(L[idx, 3:6] - L[idx, :3], axis=1)
        keep = np.zeros(len(L), bool); keep[idx[np.argsort(-ln)[:CAP]]] = True; info['ref_longest'] = True
    return L[keep], info


# ------------------------------------------------------------------------------------------------------------------------------ render
def face_structure(P, zf, rs, rng):
    """Turn the camera part-way towards the nearest tall structure (outdoor walks along a facade otherwise film the open street half the
    time): per frame the direction of the nearest hit of 16 horizontal rays at NEAR_H m, yaw += w * wrapped difference, w ~ U(0.3, 0.8),
    smoothed over ~1 s."""
    import open3d as o3d
    from scipy.ndimage import gaussian_filter1d
    C = np.array([c for _, c in P]); A = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    Q = np.repeat(np.c_[C[:, :2], np.full(len(C), zf + NEAR_H)], 16, 0)
    D = np.tile(np.c_[np.cos(A), np.sin(A), np.zeros(16)], (len(C), 1))
    t = rs.cast_rays(o3d.core.Tensor(np.c_[Q, D].astype(np.float32)))['t_hit'].numpy().reshape(len(C), 16)
    w = float(rng.uniform(0.3, 0.8))
    yaw = np.array([np.arctan2(R[1, 2], R[0, 2]) for R, _ in P]); tgt = A[np.argmin(t, 1)]
    dl = np.angle(np.exp(1j * (tgt - yaw))); dl[~np.isfinite(t.min(1))] = 0
    dl = gaussian_filter1d(w * dl, 15)
    out = []
    for (R, c), a in zip(P, dl):
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        out.append((Rz @ R, c))
    return out


def render_walks(sid, d, ks, seed, grids):
    import render_diverse as RD, render_walks as RW, pyrender, cv2, uv_scene, open3d as o3d
    scenes_ = {}
    V, F = geometry(d); rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32))); del V, F
    for k in ks:
        cam, mode, dur, img, slam = RD.draw_regime(np.random.default_rng(zlib.crc32(f'div|{sid}|{seed}|{k}'.encode())))
        rng = np.random.default_rng(zlib.crc32(f'divwalk|{sid}|{seed}|{k}'.encode()))
        seq = f'{SEQ}/{sid}_d{k}'
        if img['tex'] not in scenes_:
            scenes_ = {img['tex']: uv_scene.pyrender_scene(d, pyrender, tex_max=img['tex'], ambient=0.0)[0]}
        sc = scenes_[img['tex']]
        lo, g, zf = grids[0]
        dur = min(dur, 3000 / cam['FPS'])
        P, minfo = RD.walk_poses(g, lo, zf, rng, mode, dur, cam['FPS'], pitch_range=PITCH)
        P = face_structure(P, zf, rs, rng)
        # lighting / sky drawn per walk
        amb = rng.uniform(0.25, 0.5); sc.ambient_light = np.array([amb] * 3)
        sky = np.clip(np.array([0.55, 0.65, 0.80]) + rng.uniform(-0.12, 0.12) + rng.normal(0, 0.03, 3), 0, 1)
        sc.bg_color = np.r_[sky, 1.0]
        lights = []
        for el, az, it in ((rng.uniform(20, 75), rng.uniform(0, 360), rng.uniform(2.0, 4.0)), (90.0, 0.0, rng.uniform(0.4, 1.2))):
            el, az = np.deg2rad(el), np.deg2rad(az)
            z = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])       # pyrender light shines along -z
            x = np.cross([0, 0, 1.0], z); x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
            Lp = np.eye(4); Lp[:3, :3] = np.c_[x, np.cross(z, x), z]
            lights.append(sc.add(pyrender.DirectionalLight(intensity=float(it)), pose=Lp))
        camn = sc.add(pyrender.IntrinsicsCamera(cam['F'], cam['F'], cam['CX'], cam['CY'], znear=0.05, zfar=250))
        rend = pyrender.OffscreenRenderer(cam['W'], cam['H'])
        os.makedirs(f'{seq}/rgb', exist_ok=True); lr, lg = [], []
        try:
            for i, (Rcv, c) in enumerate(P):
                T = np.eye(4); T[:3, :3] = Rcv @ np.diag([1, -1, -1]); T[:3, 3] = c
                sc.set_pose(camn, T)
                col, _ = rend.render(sc)
                fn = f'rgb/frame_{i:06d}.jpg'
                cv2.imwrite(f'{seq}/{fn}', cv2.cvtColor(RD.degrade(col, img, rng, cv2), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, img['jpeg']])
                tt = 1000.0 + i / cam['FPS']; q = RW.quat(Rcv)
                lr.append(f'{tt:.6f} {fn}')
                lg.append(f'{tt:.6f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}')
        finally:
            rend.delete(); sc.remove_node(camn)
            for n in lights:
                sc.remove_node(n)
        hdr = '# color images\n# timestamp filename\n#\n'
        open(f'{seq}/rgb.txt', 'w').write(hdr + '\n'.join(lr) + '\n'); open(f'{seq}/depth.txt', 'w').write(hdr + '\n'.join(lr) + '\n')
        open(f'{seq}/gt_tum.txt', 'w').write('# timestamp tx ty tz qx qy qz qw\n' + '\n'.join(lg) + '\n')
        np.savetxt(f'{seq}/K.txt', np.array([[cam['F'], 0, cam['CX']], [0, cam['F'], cam['CY']], [0, 0, 1]]))
        RD.write_cfg(f'{seq}/slam.yaml', cam, slam)
        json.dump(dict(house=sid, walk=k, dur=dur, n=len(lr), floor=zf, cam=cam, img=img, slam=slam, ambient=float(amb), **minfo),
                  open(f'{seq}/walk.json', 'w'))
        print(f'  {sid}_d{k}: {minfo["mode"]} {len(lr)} frames {dur:.0f} s {cam["W"]}x{cam["H"]} {cam["FPS"]:.0f} fps {slam}', flush=True)
        yield k, seq


# ------------------------------------------------------------------------------------------------------------------------------- build
def scene_job(args):
    sid, d, walks, seed = args
    import build_diverse as BD, open3d as o3d
    BD.OUT, BD.CPUS, BD.PERP, BD.ref_regime = OUT, CPUS, PERP, ref_regime
    ks = [k for k in range(walks) if not os.path.exists(f'{OUT}/done/{sid}_d{k}')]
    if not ks:
        return sid
    name = os.path.basename(d)
    def finish(k, recs):
        seq = f'{SEQ}/{sid}_d{k}'
        for x in [seq] + glob.glob(f'{seq}_p*'):
            shutil.rmtree(x, ignore_errors=True)
        with open(f'{OUT}/funnel.jsonl', 'a') as f:
            for r in recs:
                f.write(json.dumps(dict(r, house=sid, scene=name, source='urbanverse')) + '\n')
        open(f'{OUT}/done/{sid}_d{k}', 'w').close()
        print(sid, k, [r.get('status') for r in recs], flush=True)
    # UV_BIG_LOCK=1: big scenes (geom.npz > UV_BIG_MB) take a machine-wide lock, one at a time (OFF by default: it idled the pool; run_uv.sh now runs big scenes in their own phase) (2026-12-02 OOM at 36G with two 200-300 MB scenes)
    lock = None
    if os.environ.get('UV_BIG_LOCK', '0') == '1' and os.path.getsize(f'{d}/geom.npz') > float(os.environ.get('UV_BIG_MB', 120)) * 1e6:
        import fcntl
        lock = open(os.path.expanduser('~/uv_seq/.big.lock'), 'w'); fcntl.flock(lock, fcntl.LOCK_EX)
        print(f'  {sid}: big scene ({os.path.getsize(f"{d}/geom.npz") / 1e6:.0f} MB), lock taken', flush=True)
    try:
        crop = float(os.environ.get('UV_REF_CROP', 0))   # metres around the walkable grid; 0 = whole scene (the UrbanVerse default)
        refs = ref_one(sid, d) if crop <= 0 else None
        V, F = geometry(d)
        rs = o3d.t.geometry.RaycastingScene()
        rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        import render_walks as RW
        lv = ground_level(V, F); lo, g, zf = walk_grid(rs, lv)
        area = g.sum() * RW.CELL * RW.CELL
        print(f'  {sid} ({name}): ground z {lv["z"]:.2f}, walkable near structure {area:.0f} m^2', flush=True)
        del V, F, rs
        if area < MIN_FREE:
            raise RuntimeError(f'no walkable space ({area:.1f} m^2)')
        if refs is None:
            ij = np.argwhere(g); xy = lo[:2] + ij * RW.CELL
            refs = ref_one(sid, d, (xy.min(0) - crop, xy.max(0) + crop))
        grids = [(lo, g, float(np.median(zf[g])))]
    except Exception as e:                                            # noqa: BLE001  a broken scene is logged, never kills the pool
        for k in ks:
            finish(k, [dict(name=f'{sid}_d{k}', status=f'scene failed: {e!r}'[:200])])
        return sid
    gen = render_walks(sid, d, ks, seed, grids)
    for k in ks:
        recs = []
        try:
            _, seq = next(gen)
            BD.do_walk(seq, refs, grids[0][2], recs, np.random.default_rng(zlib.crc32(f'divref|{sid}|{seed}|{k}'.encode())))
        except StopIteration:
            recs.append(dict(name=f'{sid}_d{k}', status='render generator ended'))
        except Exception as e:                                        # noqa: BLE001
            recs.append(dict(name=f'{sid}_d{k}', status=f'failed: {e!r}'[:200]))
            gen = render_walks(sid, d, ks[ks.index(k) + 1:], seed, grids)
        finish(k, recs)
    return sid


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['walks', 'ids'])
    ap.add_argument('--scenes', default='all'); ap.add_argument('--walks', type=int, default=24)
    ap.add_argument('--procs', type=int, default=4); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--size', default='all', choices=['all', 'small', 'big'], help='filter by geom.npz size vs UV_BIG_MB')
    a = ap.parse_args()
    ss = scenes(a.scenes)
    if a.size != 'all':
        big = lambda d: os.path.getsize(f'{d}/geom.npz') > float(os.environ.get('UV_BIG_MB', 120)) * 1e6
        ss = {i: d for i, d in ss.items() if big(d) == (a.size == 'big')}
    if a.cmd == 'ids':
        for i, d in ss.items():
            print(i, os.path.basename(d))
        sys.exit()
    for x in (REF, f'{OUT}/done', SEQ):
        os.makedirs(x, exist_ok=True)
    with Pool(a.procs, maxtasksperchild=1) as p:
        for sid in p.imap_unordered(scene_job, [(i, d, a.walks, a.seed) for i, d in ss.items()]):
            print('scene done', sid, flush=True)
    print('urbanverse build done', flush=True)
