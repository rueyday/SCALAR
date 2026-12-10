#!/usr/bin/env python3
"""HM3D rendered-SLAM pairs: THE indoor training source (2026-11-30, Ruey: "I think you can very well use HM3D only (is it real? if so no
need for MP3D)"; "make sure to start render and building the map when the download is done"). HM3D v0.2 glb = real Matterport scans of
800 train + 100 val houses, Z-up as loaded by trimesh (floors are sharp z peaks), JPEG textures with baked lighting -> FLAT rendering as MP3D.
Recipe = the MP3D DIVERSE set (render_diverse.draw_regime / walk_poses / degrade / write_cfg, render_walks.shared_scene / free_grid,
build_diverse.do_walk: Structure-PLP-SLAM -> ScanNet++ GT-pose rule -> halves / thirds > 3200 -> reference regime -> benchmark labels).
New: floor levels from the mesh (HM3D has no .house file): z of dense peaks of upward-facing face area (>= 30% of the largest, >= 1.8 m
apart); 12 walks per house (more houses, fewer walks each). House id = the 11-char scan id ('TEEsavR23oF'), split = train / val folder.
    python build_hm3d.py ref   [--houses all|val|train|ids] [--procs 4]   -> evaluation/hm3d/ref/<id>__crease{,25,50}.npz
    python build_hm3d.py walks [--houses ...] [--walks 12] [--procs 8]    -> evaluation/hm3d/pairs_div/<id>_d<k>[_p..].npz
"""
import argparse, glob, json, os, shutil, sys, zlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [f'{R}/data_prep/mp3d', f'{R}/data_prep/common']
SRC = '/mnt/crucial/hm3d'
E = f'{R}/evaluation/hm3d'
REF, OUT, SEQ = f'{E}/ref', f'{E}/pairs_div', os.path.expanduser('~/hm3d_seq')
CPUS = os.environ.get('MP3D_CPUS', '0-23')


# free-space finder (defaults = the main build); the small-apartment re-run (rerun_failed.sh, 2026-12-01) relaxes them
MIN_FREE = float(os.environ.get('HM3D_MIN_FREE', 6))    # m^2, largest connected walkable patch per level
CLEAR = float(os.environ.get('HM3D_CLEAR', 0.35))       # m, horizontal clearance around the camera


def houses(sel='all'):
    """-> {id: glb path}"""
    out = {}
    for split in ('train', 'val'):
        if sel in ('all', split) or ',' in sel or len(sel) == 11:
            for d in sorted(glob.glob(f'{SRC}/{split}/*-*')):
                h = os.path.basename(d).split('-', 1)[1]
                if os.path.exists(f'{d}/{h}.glb'):
                    out[h] = f'{d}/{h}.glb'
    if sel not in ('all', 'train', 'val'):
        out = {h: out[h] for h in sel.split(',')}
    return out


def geometry(glb):
    import trimesh
    m = trimesh.load(glb, skip_materials=True).to_geometry()
    return np.asarray(m.vertices, float), np.asarray(m.faces)


def levels(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); a = np.linalg.norm(n, axis=1); n = n / (a[:, None] + 1e-12)
    c = V[F].mean(1); up = n[:, 2] > 0.9
    h, e = np.histogram(c[up, 2], bins=np.arange(c[:, 2].min() - 0.05, c[:, 2].max() + 0.1, 0.05), weights=a[up])
    zs = []
    for i in np.argsort(-h):
        if h[i] < 0.3 * h.max():
            break
        z = (e[i] + e[i + 1]) / 2
        if all(abs(z - q) >= 1.8 for q in zs):
            zs.append(z)
    return [dict(z=float(z), lo=V.min(0), hi=V.max(0)) for z in sorted(zs)]


# ------------------------------------------------------------------------------------------------------------------------------- refs
def ref_one(args):
    h, glb = args
    import build_crease_ref as CR, trimesh, open3d as o3d
    outs = {d: f'{REF}/{h}__crease{"" if d == 35 else d}.npz' for d in (35, 25, 50)}
    if all(os.path.exists(o) for o in outs.values()):
        return h, 'exists'
    V, F = geometry(glb)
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
        np.savez_compressed(out + '.tmp.npz', lines=S, n_points=len(P), method='crease', scene=h, dihedral=d)
        os.replace(out + '.tmp.npz', out)
        msg.append(f'{d}: {len(S)}')
    return h, 'lines ' + ' '.join(msg)


# ------------------------------------------------------------------------------------------------------------------------------ render
def render_walks(h, glb, ks, seed, grids):
    import render_diverse as RD, render_walks as RW, trimesh, pyrender, cv2
    ts = trimesh.load(glb); scenes = {}
    for k in ks:
        cam, mode, dur, img, slam = RD.draw_regime(np.random.default_rng(zlib.crc32(f'div|{h}|{seed}|{k}'.encode())))
        rng = np.random.default_rng(zlib.crc32(f'divwalk|{h}|{seed}|{k}'.encode()))
        seq = f'{SEQ}/{h}_d{k}'
        if img['tex'] not in scenes:
            RW.TEX_MAX = img['tex']; scenes = {img['tex']: RW.shared_scene(ts, pyrender)}
        sc = scenes[img['tex']]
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
                col, _ = rend.render(sc, flags=pyrender.RenderFlags.FLAT)
                fn = f'rgb/frame_{i:06d}.jpg'
                cv2.imwrite(f'{seq}/{fn}', cv2.cvtColor(RD.degrade(col, img, rng, cv2), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, img['jpeg']])
                tt = 1000.0 + i / cam['FPS']; q = RW.quat(Rcv)
                lr.append(f'{tt:.6f} {fn}')
                lg.append(f'{tt:.6f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}')
        finally:
            rend.delete(); sc.remove_node(camn)
        hdr = '# color images\n# timestamp filename\n#\n'
        open(f'{seq}/rgb.txt', 'w').write(hdr + '\n'.join(lr) + '\n'); open(f'{seq}/depth.txt', 'w').write(hdr + '\n'.join(lr) + '\n')
        open(f'{seq}/gt_tum.txt', 'w').write('# timestamp tx ty tz qx qy qz qw\n' + '\n'.join(lg) + '\n')
        np.savetxt(f'{seq}/K.txt', np.array([[cam['F'], 0, cam['CX']], [0, cam['F'], cam['CY']], [0, 0, 1]]))
        RD.write_cfg(f'{seq}/slam.yaml', cam, slam)
        json.dump(dict(house=h, walk=k, dur=dur, n=len(lr), floor=zf, cam=cam, img=img, slam=slam, **minfo), open(f'{seq}/walk.json', 'w'))
        print(f'  {h}_d{k}: {minfo["mode"]} {len(lr)} frames {dur:.0f} s {cam["W"]}x{cam["H"]} {cam["FPS"]:.0f} fps {slam}', flush=True)
        yield k, seq


# ------------------------------------------------------------------------------------------------------------------------------- build
def house_job(args):
    h, glb, walks, seed = args
    import build_diverse as BD, render_walks as RW, open3d as o3d
    BD.OUT, BD.CPUS = OUT, CPUS
    ks = [k for k in range(walks) if not os.path.exists(f'{OUT}/done/{h}_d{k}')]
    if not ks:
        return h
    split = 'val' if '/val/' in glb else 'train'
    def finish(k, recs):
        seq = f'{SEQ}/{h}_d{k}'
        for d in [seq] + glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        with open(f'{OUT}/funnel.jsonl', 'a') as f:
            for r in recs:
                f.write(json.dumps(dict(r, house=h, split=split, source='hm3d')) + '\n')
        open(f'{OUT}/done/{h}_d{k}', 'w').close()
        print(h, k, [r.get('status') for r in recs], flush=True)
    try:
        ref_one((h, glb))                                             # refs per house, inside the pool (no serial 4-5 h ref phase)
        refs = {d: np.load(f'{REF}/{h}__crease{"" if d == 35 else d}.npz')['lines'].astype(float) for d in (25, 35, 50)}
        V, F = geometry(glb)
        rs = o3d.t.geometry.RaycastingScene()
        rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        grids = []
        for lv in levels(V, F):
            lo, g, zf = RW.free_grid(rs, lv, CLEAR); g = RW.largest_cc(g)
            if g.sum() * RW.CELL * RW.CELL > MIN_FREE:
                grids.append((lo, g, float(np.median(zf[g]))))
        del V, F, rs
        if not grids:
            raise RuntimeError('no free space')
    except Exception as e:                                            # noqa: BLE001  a broken house is logged, never kills the pool
        for k in ks:
            finish(k, [dict(name=f'{h}_d{k}', status=f'house failed: {e!r}'[:200])])
        return h
    gen = render_walks(h, glb, ks, seed, grids)
    for k in ks:
        recs = []
        try:
            _, seq = next(gen)
            floor = json.load(open(f'{seq}/walk.json'))['floor']
            BD.do_walk(seq, refs, floor, recs, np.random.default_rng(zlib.crc32(f'divref|{h}|{seed}|{k}'.encode())))
        except StopIteration:
            recs.append(dict(name=f'{h}_d{k}', status='render generator ended'))
        except Exception as e:                                        # noqa: BLE001  one bad walk never kills the pool
            recs.append(dict(name=f'{h}_d{k}', status=f'failed: {e!r}'[:200]))
            gen = render_walks(h, glb, ks[ks.index(k) + 1:], seed, grids)
        finish(k, recs)
    return h


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['ref', 'walks'])
    ap.add_argument('--houses', default='all'); ap.add_argument('--walks', type=int, default=12)
    ap.add_argument('--procs', type=int, default=8); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    hs = houses(a.houses)
    for d in (REF, f'{OUT}/done', SEQ):
        os.makedirs(d, exist_ok=True)
    if a.cmd == 'ref':
        with Pool(a.procs, maxtasksperchild=1) as p:
            for h, r in p.imap_unordered(ref_one, list(hs.items())):
                print(h, r, flush=True)
        print('refs done', flush=True)
    else:
        with Pool(a.procs, maxtasksperchild=1) as p:
            for h in p.imap_unordered(house_job, [(h, g, a.walks, a.seed) for h, g in hs.items()]):
                print('house done', h, flush=True)
        print('hm3d build done', flush=True)
