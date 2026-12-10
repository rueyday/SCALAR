#!/usr/bin/env python3
"""Replica rendered-SLAM pairs: a SECOND indoor source next to MP3D (Ruey 2026-11-29: "train on two dataset, so the network for indoor
won't overly rely on one kind of dataset", "don't overfit on Replica, each scene get similar number of walks" -> 48 diverse walks per
scene, as each MP3D house gets in pairs_div).
Source: the NICE-SLAM Replica release on disk (/mnt/crucial/rueyday/data/Replica: 8 scenes office0-4 / room0-2, z-up vertex-coloured
meshes, one floor each). Recipe = the MP3D DIVERSE set exactly (data_prep/mp3d/render_diverse.py regimes, build_diverse.py SLAM ->
ScanNet++ GT-pose rule -> time halves / thirds > 3200 -> reference regime -> benchmark-rule labels); only mesh loading (vertex colours,
no textures), the floor level (lowest dense peak of upward-facing faces) and the output paths are new. The mp3d modules are IMPORTED,
never edited (a running build re-imports them per house).
Scene ids are padded to 11 characters ('rep_office0', 'rep_room0__') because pack_mp3d.py splits by the first 11 characters.
    python build_replica.py ref   [--scenes all] [--procs 3]      -> evaluation/replica/ref/<id>__crease{,25,50}.npz
    python build_replica.py walks [--scenes all] [--walks 48] [--procs 2]   -> evaluation/replica/pairs_div/<id>_d<k>[_p..].npz
"""
import argparse, glob, json, os, shutil, sys, zlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import numpy as np
from multiprocessing import Pool
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f'{R}/data_prep/mp3d'); sys.path.insert(0, f'{R}/data_prep/common')
SRC = '/mnt/crucial/rueyday/data/Replica'
SCENES = ['office0', 'office1', 'office2', 'office3', 'office4', 'room0', 'room1', 'room2']
E = f'{R}/evaluation/replica'
REF, OUT, SEQ = f'{E}/ref', f'{E}/pairs_div', os.path.expanduser('~/replica_seq')
CPUS = os.environ.get('MP3D_CPUS', '0-23')


def sid(scene):
    return f'rep_{scene}'.ljust(11, '_')


def load_mesh(scene):
    import trimesh
    return trimesh.load(f'{SRC}/{scene}_mesh.ply', process=False)


def level(m):
    """One floor: z of the lowest dense peak of upward-facing face centroids; xy box = mesh bounds."""
    n = m.face_normals; c = m.triangles_center; a = m.area_faces
    up = n[:, 2] > 0.9
    h, e = np.histogram(c[up, 2], bins=np.arange(c[:, 2].min() - 0.05, c[:, 2].max() + 0.05, 0.05), weights=a[up])
    i = int(np.flatnonzero(h >= 0.3 * h.max())[0])
    return dict(z=float((e[i] + e[i + 1]) / 2), lo=m.bounds[0].astype(float), hi=m.bounds[1].astype(float))


# ------------------------------------------------------------------------------------------------------------------------------- refs
def ref_one(args):
    scene, deg = args
    import build_crease_ref as CR, trimesh, open3d as o3d
    out = f'{REF}/{sid(scene)}__crease{"" if deg == 35 else deg}.npz'
    if os.path.exists(out):
        return scene, deg, 'exists'
    m = load_mesh(scene); m = trimesh.Trimesh(m.vertices, m.faces, process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=4)
    P = CR.crease_points(np.asarray(m.vertices, float), np.asarray(m.faces), deg)
    P = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.03).points)
    if len(P) > CR.MAX_PTS:
        P = P[np.random.default_rng(0).choice(len(P), CR.MAX_PTS, replace=False)]
    S = CR.grow(P, 0.12, 12, 3.0, 0.04, 0.15, 0.25, 12.0)
    np.savez_compressed(out, lines=S, n_points=len(P), method='crease', scene=scene, dihedral=deg)
    return scene, deg, f'{len(P)} pts -> {len(S)} lines'


# ------------------------------------------------------------------------------------------------------------------------------ render
def render(scene, k, seed):
    """One diverse walk through a Replica scene -> SEQ/<id>_d<k>/ (render_diverse.main's per-walk body, vertex-coloured mesh)."""
    import render_diverse as RD, render_walks as RW, pyrender, open3d as o3d, cv2
    name = sid(scene)
    cam, mode, dur, img, slam = RD.draw_regime(np.random.default_rng(zlib.crc32(f'div|{name}|{seed}|{k}'.encode())))
    rng = np.random.default_rng(zlib.crc32(f'divwalk|{name}|{seed}|{k}'.encode()))
    m = load_mesh(scene); lv = level(m)
    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
    lo, g, zf = RW.free_grid(rs, lv); g = RW.largest_cc(g)
    if g.sum() * RW.CELL * RW.CELL < 2:
        raise RuntimeError(f'no free space ({g.sum()} cells)')
    zf = float(np.median(zf[g]))
    sc = pyrender.Scene(ambient_light=[1, 1, 1]); sc.add(pyrender.Mesh.from_trimesh(m, smooth=False))
    dur = min(dur, 3000 / cam['FPS'])
    P, minfo = RD.walk_poses(g, lo, zf, rng, mode, dur, cam['FPS'])
    camn = sc.add(pyrender.IntrinsicsCamera(cam['F'], cam['F'], cam['CX'], cam['CY'], znear=0.05, zfar=60))
    rend = pyrender.OffscreenRenderer(cam['W'], cam['H'])
    seq = f'{SEQ}/{name}_d{k}'; os.makedirs(f'{seq}/rgb', exist_ok=True); lr, lg = [], []
    for i, (Rcv, c) in enumerate(P):
        T = np.eye(4); T[:3, :3] = Rcv @ np.diag([1, -1, -1]); T[:3, 3] = c
        sc.set_pose(camn, T)
        col, _ = rend.render(sc, flags=pyrender.RenderFlags.FLAT)
        fn = f'rgb/frame_{i:06d}.jpg'
        cv2.imwrite(f'{seq}/{fn}', cv2.cvtColor(RD.degrade(col, img, rng, cv2), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, img['jpeg']])
        tt = 1000.0 + i / cam['FPS']; q = RW.quat(Rcv)
        lr.append(f'{tt:.6f} {fn}')
        lg.append(f'{tt:.6f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}')
    rend.delete()
    hdr = '# color images\n# timestamp filename\n#\n'
    open(f'{seq}/rgb.txt', 'w').write(hdr + '\n'.join(lr) + '\n'); open(f'{seq}/depth.txt', 'w').write(hdr + '\n'.join(lr) + '\n')
    open(f'{seq}/gt_tum.txt', 'w').write('# timestamp tx ty tz qx qy qz qw\n' + '\n'.join(lg) + '\n')
    np.savetxt(f'{seq}/K.txt', np.array([[cam['F'], 0, cam['CX']], [0, cam['F'], cam['CY']], [0, 0, 1]]))
    RD.write_cfg(f'{seq}/slam.yaml', cam, slam)
    json.dump(dict(house=name, walk=k, dur=dur, n=len(lr), floor=zf, cam=cam, img=img, slam=slam, **minfo), open(f'{seq}/walk.json', 'w'))
    print(f'  {name}_d{k}: {minfo["mode"]} {len(lr)} frames {dur:.0f} s {cam["W"]}x{cam["H"]} {cam["FPS"]:.0f} fps {slam}', flush=True)
    return seq


# ------------------------------------------------------------------------------------------------------------------------------- build
def scene_job(args):
    scene, walks, seed = args
    import build_diverse as BD
    BD.OUT, BD.CPUS = OUT, CPUS                                       # pair npz -> evaluation/replica/pairs_div
    name = sid(scene)
    refs = {d: np.load(f'{REF}/{name}__crease{"" if d == 35 else d}.npz')['lines'].astype(float) for d in (25, 35, 50)}
    for k in range(walks):
        seq = f'{SEQ}/{name}_d{k}'
        if os.path.exists(f'{OUT}/done/{name}_d{k}'):
            continue
        for d in [seq] + glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        recs = []
        try:
            render(scene, k, seed)
            floor = json.load(open(f'{seq}/walk.json'))['floor']
            BD.do_walk(seq, refs, floor, recs, np.random.default_rng(zlib.crc32(f'divref|{name}|{seed}|{k}'.encode())))
        except Exception as e:                                        # noqa: BLE001  one bad walk never kills the pool
            recs.append(dict(name=f'{name}_d{k}', status=f'failed: {e!r}'[:200]))
        for d in [seq] + glob.glob(f'{seq}_p*'):
            shutil.rmtree(d, ignore_errors=True)
        with open(f'{OUT}/funnel.jsonl', 'a') as f:
            for r in recs:
                f.write(json.dumps(dict(r, house=name, source='replica')) + '\n')
        open(f'{OUT}/done/{name}_d{k}', 'w').close()
        print(name, k, [r.get('status') for r in recs], flush=True)
    return name


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['ref', 'walks'])
    ap.add_argument('--scenes', default='all'); ap.add_argument('--walks', type=int, default=48)
    ap.add_argument('--procs', type=int, default=2); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    sc = SCENES if a.scenes == 'all' else a.scenes.split(',')
    for d in (REF, f'{OUT}/done', SEQ):
        os.makedirs(d, exist_ok=True)
    if a.cmd == 'ref':
        with Pool(a.procs) as p:
            for s, d, r in p.imap_unordered(ref_one, [(s, d) for s in sc for d in (35, 25, 50)]):
                print(s, d, r, flush=True)
        print('refs done', flush=True)
    else:
        with Pool(a.procs, maxtasksperchild=1) as p:
            for s in p.imap_unordered(scene_job, [(s, a.walks, a.seed) for s in sc]):
                print('scene done', s, flush=True)
        print('replica build done', flush=True)
