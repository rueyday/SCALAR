#!/usr/bin/env python3
"""HSSD rendered-SLAM pairs: a THIRD indoor source next to MP3D and Replica (2026-11-30, Ruey: "start the HSSD builder"; earlier: "since
we're rendering them anyways I think the synthetic is good enough"). Why more houses: MP3D fine-tunes / from-scratch runs peak after 1-2
epochs on ~50 training houses (evaluation/hp_mp3d/) = too little scene variety; HSSD adds 168 houses.
Recipe = the MP3D DIVERSE set (render_diverse.draw_regime / walk_poses / degrade / write_cfg -> build_diverse.do_walk: Structure-PLP-SLAM
with the walk's slam.yaml -> ScanNet++ GT-pose rule -> time halves / thirds > 3200 -> reference regime -> benchmark-rule labels).
New here: scene assembly (hssd_scene.py: stage + ~280 objects, Y-up -> Z-up, KTX2 textures), LIT rendering (HSSD has no baked lighting:
flat rendering leaves walls one colour, so per walk ambient U(0.15, 0.4) + 2-4 directional lights from above, intensity U(1, 3)), floor
levels = dense peaks of upward-facing stage faces (>= 30% of the largest, >= 0.4 m apart), 24 walks per house by default (more houses,
fewer walks each: variety is what the MP3D runs lacked; walks k >= 24 can be added later, every walk is seeded independently).
Ids 'hs' + last 9 digits (11 chars, pack_mp3d splits by [:11]).
    python build_hssd.py ref   [--scenes all] [--procs 3]               -> evaluation/hssd/ref/<id>__crease{,25,50}.npz
    python build_hssd.py walks [--scenes all] [--walks 24] [--procs 6]  -> evaluation/hssd/pairs_div/<id>_d<k>[_p..].npz
"""
import argparse, glob, json, os, shutil, sys, zlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f'{R}/data_prep/hssd', f'{R}/data_prep/mp3d', f'{R}/data_prep/common']
import hssd_scene as H                                               # noqa: E402
E = f'{R}/evaluation/hssd'
REF, OUT, SEQ = f'{E}/ref', f'{E}/pairs_div', os.path.expanduser('~/hssd_seq')
CPUS = os.environ.get('MP3D_CPUS', '0-23')


def levels(scene):
    """Floor levels from the STAGE (objects would add table tops): dense peaks of upward-facing face area."""
    V, F = H.merged(H.prims(scene, with_objects=False))
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); a = np.linalg.norm(n, axis=1); n = n / (a[:, None] + 1e-12)
    c = V[F].mean(1); up = n[:, 2] > 0.9
    h, e = np.histogram(c[up, 2], bins=np.arange(c[:, 2].min() - 0.05, c[:, 2].max() + 0.1, 0.05), weights=a[up])
    zs = []
    for i in np.argsort(-h):
        if h[i] < 0.3 * h.max():
            break
        z = (e[i] + e[i + 1]) / 2
        if all(abs(z - q) >= 0.4 for q in zs):
            zs.append(z)
    return [dict(z=float(z), lo=V.min(0), hi=V.max(0)) for z in sorted(zs)]


# ------------------------------------------------------------------------------------------------------------------------------- refs
def ref_one(scene):
    import build_crease_ref as CR, trimesh, open3d as o3d
    outs = {d: f'{REF}/{H.sid(scene)}__crease{"" if d == 35 else d}.npz' for d in (35, 25, 50)}
    if all(os.path.exists(o) for o in outs.values()):
        return scene, 'exists'
    V, F = H.merged(H.prims(scene))
    m = trimesh.Trimesh(V, F, process=False); m.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=4)
    msg = []
    for d, out in outs.items():
        if os.path.exists(out):
            continue
        P = CR.crease_points(np.asarray(m.vertices, float), np.asarray(m.faces), d)
        P = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.03).points)
        if len(P) > CR.MAX_PTS:
            P = P[np.random.default_rng(0).choice(len(P), CR.MAX_PTS, replace=False)]
        S = CR.grow(P, 0.12, 12, 3.0, 0.04, 0.15, 0.25, 12.0)
        np.savez_compressed(out, lines=S, n_points=len(P), method='crease', scene=scene, dihedral=d, missing_objects=H.prims.missing)
        msg.append(f'{d}: {len(S)}')
    return scene, f'missing objs {H.prims.missing}; lines ' + ' '.join(msg)


# ------------------------------------------------------------------------------------------------------------------------------ render
def lights(sc, rng, pyrender):
    nodes = []
    for _ in range(rng.integers(2, 5)):
        az, el = rng.uniform(0, 2 * np.pi), rng.uniform(np.deg2rad(25), np.deg2rad(85))
        dv = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])      # light travels downwards
        z = -dv; x = np.cross([0, 0, 1.0], z); x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
        L = np.eye(4); L[:3, :3] = np.c_[x, np.cross(z, x), z]
        nodes.append(sc.add(pyrender.DirectionalLight(intensity=float(rng.uniform(1, 3))), pose=L))
    return nodes


def render_walks(scene, ks, seed, ps, grids):
    """Render walks ks of one house -> SEQ/<id>_d<k>/ (render_diverse.main's per-walk body, lit HSSD scene). Yields each walk's seq."""
    import render_diverse as RD, render_walks as RW, pyrender, cv2
    name = H.sid(scene); scenes = {}
    for k in ks:
        cam, mode, dur, img, slam = RD.draw_regime(np.random.default_rng(zlib.crc32(f'div|{name}|{seed}|{k}'.encode())))
        rng = np.random.default_rng(zlib.crc32(f'divwalk|{name}|{seed}|{k}'.encode()))
        seq = f'{SEQ}/{name}_d{k}'
        if img['tex'] not in scenes:
            scenes = {img['tex']: H.pyrender_scene(ps, img['tex'], pyrender)}             # one texture level in memory at a time
        sc = scenes[img['tex']]
        sc.ambient_light = np.full(3, rng.uniform(0.15, 0.4)); ln = lights(sc, rng, pyrender)
        areas = np.array([x[1].sum() for x in grids], float)
        lo, g, zf = grids[rng.choice(len(grids), p=areas / areas.sum())]
        dur = min(dur, 3000 / cam['FPS'])
        P, minfo = RD.walk_poses(g, lo, zf, rng, mode, dur, cam['FPS'])
        camn = sc.add(pyrender.IntrinsicsCamera(cam['F'], cam['F'], cam['CX'], cam['CY'], znear=0.05, zfar=60))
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
            for n in ln:
                sc.remove_node(n)
        hdr = '# color images\n# timestamp filename\n#\n'
        open(f'{seq}/rgb.txt', 'w').write(hdr + '\n'.join(lr) + '\n'); open(f'{seq}/depth.txt', 'w').write(hdr + '\n'.join(lr) + '\n')
        open(f'{seq}/gt_tum.txt', 'w').write('# timestamp tx ty tz qx qy qz qw\n' + '\n'.join(lg) + '\n')
        np.savetxt(f'{seq}/K.txt', np.array([[cam['F'], 0, cam['CX']], [0, cam['F'], cam['CY']], [0, 0, 1]]))
        RD.write_cfg(f'{seq}/slam.yaml', cam, slam)
        json.dump(dict(house=name, walk=k, dur=dur, n=len(lr), floor=zf, cam=cam, img=img, slam=slam, **minfo), open(f'{seq}/walk.json', 'w'))
        print(f'  {name}_d{k}: {minfo["mode"]} {len(lr)} frames {dur:.0f} s {cam["W"]}x{cam["H"]} {cam["FPS"]:.0f} fps {slam}', flush=True)
        yield k, seq


# ------------------------------------------------------------------------------------------------------------------------------- build
def scene_job(args):
    scene, walks, seed = args
    import build_diverse as BD, render_walks as RW, open3d as o3d
    BD.OUT, BD.CPUS = OUT, CPUS
    name = H.sid(scene)
    ks = [k for k in range(walks) if not os.path.exists(f'{OUT}/done/{name}_d{k}')]
    if not ks:
        return name
    def finish(k, recs):
        seq = f'{SEQ}/{name}_d{k}'
        for d in [seq] + glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        with open(f'{OUT}/funnel.jsonl', 'a') as f:
            for r in recs:
                f.write(json.dumps(dict(r, house=name, scene=scene, source='hssd')) + '\n')
        open(f'{OUT}/done/{name}_d{k}', 'w').close()
        print(name, k, [r.get('status') for r in recs], flush=True)
    try:
        refs = {d: np.load(f'{REF}/{name}__crease{"" if d == 35 else d}.npz')['lines'].astype(float) for d in (25, 35, 50)}
        ps = H.prims(scene); V, F = H.merged(ps)
        rs = o3d.t.geometry.RaycastingScene()
        rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        grids = []
        for lv in levels(scene):
            lo, g, zf = RW.free_grid(rs, lv); g = RW.largest_cc(g)
            if g.sum() * RW.CELL * RW.CELL > 6:
                grids.append((lo, g, float(np.median(zf[g]))))
        if not grids:
            raise RuntimeError('no free space')
    except Exception as e:                                            # noqa: BLE001  a broken house is logged, never kills the pool
        for k in ks:
            finish(k, [dict(name=f'{name}_d{k}', status=f'house failed: {e!r}'[:200])])
        return name
    gen = render_walks(scene, ks, seed, ps, grids)
    for k in ks:
        seq = f'{SEQ}/{name}_d{k}'
        for d in [seq] + glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        recs = []
        try:
            kk, seq = next(gen)
            floor = json.load(open(f'{seq}/walk.json'))['floor']
            BD.do_walk(seq, refs, floor, recs, np.random.default_rng(zlib.crc32(f'divref|{name}|{seed}|{k}'.encode())))
        except StopIteration:
            recs.append(dict(name=f'{name}_d{k}', status='render generator ended'))
        except Exception as e:                                        # noqa: BLE001  one bad walk never kills the pool
            recs.append(dict(name=f'{name}_d{k}', status=f'failed: {e!r}'[:200]))
            gen = render_walks(scene, ks[ks.index(k) + 1:], seed, ps, grids)   # a render error leaves the generator dead: restart it
        finish(k, recs)
    return name


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['ref', 'walks'])
    ap.add_argument('--scenes', default='all'); ap.add_argument('--walks', type=int, default=24)
    ap.add_argument('--procs', type=int, default=6); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    sc = H.scenes() if a.scenes == 'all' else a.scenes.split(',')
    for d in (REF, f'{OUT}/done', SEQ):
        os.makedirs(d, exist_ok=True)
    if a.cmd == 'ref':
        with Pool(a.procs, maxtasksperchild=1) as p:
            for s, r in p.imap_unordered(ref_one, sc):
                print(s, r, flush=True)
        print('refs done', flush=True)
    else:
        with Pool(a.procs, maxtasksperchild=1) as p:
            for s in p.imap_unordered(scene_job, [(s, a.walks, a.seed) for s in sc]):
                print('scene done', s, flush=True)
        print('hssd build done', flush=True)
