#!/usr/bin/env python3
"""qual_lines.py -- line-only qualitative panels for the ScanNet++ comparison figure (Ruey 2026-09-14).

Figure format: 2 columns (scenes) x 4 rows (Ours / 3D point ICP + PCA init / LiDAR-VGGT / ground truth).
Only line maps: reference LiDAR lines BLUE, query mono lines ORANGE placed by each method's pose.
Poses come from evaluation/qual_scannet_poses.json (recomputed and error-checked against the tables).

  view    --scene S [--method ours]  interactive window. Set the camera ONCE per scene, then
                                     press SAVE CAMERA; RENDER ALL 4 renders every row off-screen
                                     from that SAME camera so the rows are directly comparable.
  render  --scene S                  off-screen render of all 4 methods from the saved camera
                                     -> paper/figs/qual_<S>_<method>.png
Remote triggers: touch /tmp/qual_savecam_<S> | /tmp/qual_render_<S>
"""
import argparse, json, os, subprocess, sys, threading, time
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f'{R}/third_party/ScalePluckerNet')
FIGS = f'{R}/paper/figs'
# QUAL_DATASET=kitti -> rotated KITTI full instances '<pid>_d<draw>' (Ruey 2026-09-14)
DATASET = os.environ.get('QUAL_DATASET', 'scannet')
POSES = f'{R}/evaluation/qual_{DATASET}_poses.json'
METHODS = ['ours', 'pca_icp', 'lidar_vggt', 'gt'] if DATASET == 'scannet' else ['ours', 'lidar_vggt', 'line_icp_pca', 'gt']
BLUE = (0x4C / 255, 0x72 / 255, 0xB0 / 255)
ORANGE = (0xDD / 255, 0x84 / 255, 0x52 / 255)
W_IMG, H_IMG = 1400, 1000


def cam_path(scene):
    return f'{FIGS}/qual_{"kitti_" if DATASET == "kitti" else ""}{scene}.cam.json'


def lineset(X, rgb):
    import open3d as o3d
    n = len(X)
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.vstack([X[:, :3], X[:, 3:6]]))
    ls.lines = o3d.utility.Vector2iVector(np.c_[np.arange(n), np.arange(n) + n])
    ls.colors = o3d.utility.Vector3dVector(np.tile(rgb, (n, 1)))
    return ls


def load(scene):
    poses = json.load(open(POSES))[scene]
    if DATASET == 'kitti':
        # poses are already composed back to the ORIGINAL query frame, so the unrotated maps are drawn
        from baseline_tables import build_pairs
        pid = poses['_meta']['pid']
        p = next(q for q in build_pairs(1500, want_clouds=False, cells=['KITTI full']) if q['pid'] == pid)
        return p['M'], p['L'], poses
    from fig1_teaser_viz import load_pair
    M, L, sg, Rg, tg = load_pair(scene)
    return M, L, poses


def placed(M, pose):
    s, Rm, t = pose['s'], np.asarray(pose['R']), np.asarray(pose['t'])
    return np.c_[(s * (Rm @ M[:, :3].T)).T + t, (s * (Rm @ M[:, 3:6].T)).T + t]


def line_mat(width):
    import open3d as o3d
    m = o3d.visualization.rendering.MaterialRecord()
    m.shader = 'unlitLine'; m.line_width = width
    return m


def render(scene, width=None):
    import open3d as o3d
    M, L, poses = load(scene)
    cam = json.load(open(cam_path(scene)))
    width = width or cam.get('line_width', 4.0)
    r = o3d.visualization.rendering.OffscreenRenderer(W_IMG, H_IMG)
    # post-processing (tone mapping) turns the white background grey and washes out the line
    # colours; off gives pure white + the exact #4C72B0 / #DD8452 (verified 2026-09-14)
    r.scene.view.set_post_processing(False)
    r.scene.set_background(np.array([1, 1, 1, 1], dtype=np.float32))
    for m in METHODS:
        r.scene.clear_geometry()
        r.scene.add_geometry('ref', lineset(L, BLUE), line_mat(width))
        r.scene.add_geometry('query', lineset(placed(M, poses[m]), ORANGE), line_mat(width))
        r.setup_camera(cam['fov'], np.asarray(cam['center'], np.float32), np.asarray(cam['eye'], np.float32),
                       np.asarray(cam['up'], np.float32))
        img = r.render_to_image()
        out = f'{FIGS}/qual_{"kitti_" if DATASET == "kitti" else ""}{scene}_{m}.png'
        o3d.io.write_image(out, img, 9)
        e = poses[m]['err']
        print(f'[render] {out}  (rot {e[0]:.2f} deg, t {e[1]:.3f} m, s {e[2]:.2f}%)', flush=True)


def view(scene, method):
    import open3d as o3d
    from open3d.visualization import gui
    M, L, poses = load(scene)
    state = dict(method=method, width=4.0)
    app = gui.Application.instance; app.initialize()
    vis = o3d.visualization.O3DVisualizer(f'QUAL lines — {scene}', W_IMG, H_IMG)
    vis.show_settings = True

    def draw(v):
        for nm in ('ref', 'query'):
            try:
                v.remove_geometry(nm)
            except Exception:
                pass
        v.add_geometry('ref', lineset(L, BLUE), line_mat(state['width']))
        if state['method'] == 'reference':        # align the camera on the LiDAR lines alone (Ruey)
            print(f"[view] {scene} REFERENCE ONLY width {state['width']}", flush=True)
        else:
            v.add_geometry('query', lineset(placed(M, poses[state['method']]), ORANGE), line_mat(state['width']))
            e = poses[state['method']]['err']
            print(f"[view] {scene} method={state['method']} rot {e[0]:.2f} t {e[1]:.3f} s {e[2]:.2f}% width {state['width']}", flush=True)
        v.post_redraw()

    def set_method(m):
        def cb(v):
            state['method'] = m; draw(v)
        return cb

    def bump_width(d):
        def cb(v):
            state['width'] = float(np.clip(state['width'] + d, 1, 12)); draw(v)
        return cb

    def save_cam(v):
        mM = np.asarray(v.scene.camera.get_model_matrix(), float)
        eye, up, fwd = mM[:3, 3], mM[:3, 1], -mM[:3, 2]
        ext = float(np.linalg.norm(np.ptp(np.vstack([L[:, :3], L[:, 3:6]]), axis=0)))
        json.dump(dict(eye=eye.tolist(), up=up.tolist(), center=(eye + fwd * ext).tolist(),
                       fov=float(v.scene.camera.get_field_of_view()), line_width=state['width']),
                  open(cam_path(scene), 'w'), indent=1)
        print(f'[saved camera] {cam_path(scene)}', flush=True)

    def topdown(v):
        """Straight-down view of a planar map, WHOLE map framed (Ruey 2026-09-14: KITTI streets read far better from
        above). up = smallest-variance axis of the reference lines, map's major axis horizontal on screen."""
        E = np.vstack([L[:, :3], L[:, 3:6]]); c = E.mean(0)
        w, U = np.linalg.eigh(np.cov((E - c).T))
        up, major, minor = U[:, 0], U[:, 2], U[:, 1]
        pu, pv = (E - c) @ major, (E - c) @ minor
        cc = c + major * (pu.max() + pu.min()) / 2 + minor * (pv.max() + pv.min()) / 2
        fov = 30.0; aspect = W_IMG / H_IMG
        half = max(np.ptp(pv) / 2, np.ptp(pu) / 2 / aspect) * 1.08
        d = half / np.tan(np.radians(fov / 2))
        v.setup_camera(fov, cc.astype(np.float32), (cc + up * d).astype(np.float32), minor.astype(np.float32))
        state['width'] = 2.0; draw(v)
        print(f'[topdown] {scene}: whole map framed, width 2', flush=True)

    def render_all(v):
        save_cam(v)
        subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), 'render', '--scene', scene],
                         stdout=open(f'/tmp/qual_render_{scene}.log', 'w'), stderr=subprocess.STDOUT)
        print(f'[render] started -> /tmp/qual_render_{scene}.log', flush=True)

    vis.add_action('show: reference only', set_method('reference'))
    for m in METHODS:
        vis.add_action(f'show: {m}', set_method(m))
    vis.add_action('width +', bump_width(+1.0))
    vis.add_action('width -', bump_width(-1.0))
    vis.add_action('TOP-DOWN FIT', topdown)
    vis.add_action('SAVE CAMERA', save_cam)
    vis.add_action('RENDER ALL 4', render_all)

    def watcher():
        while True:
            time.sleep(0.5)
            for trig, fn in ((f'/tmp/qual_savecam_{scene}', save_cam), (f'/tmp/qual_render_{scene}', render_all),
                             (f'/tmp/qual_topdown_{scene}', topdown)):
                if os.path.exists(trig):
                    os.remove(trig)
                    gui.Application.instance.post_to_main_thread(vis, lambda fn=fn: fn(vis))
    threading.Thread(target=watcher, daemon=True).start()

    draw(vis)
    vis.set_background(np.array([1, 1, 1, 1], dtype=np.float32), None)
    vis.show_skybox(False)
    vis.reset_camera_to_default()
    if os.path.exists(cam_path(scene)):
        c = json.load(open(cam_path(scene)))
        vis.setup_camera(c['fov'], np.asarray(c['center']), np.asarray(c['eye']), np.asarray(c['up']))
        state['width'] = c.get('line_width', state['width']); draw(vis)
        print(f'[camera restored] {cam_path(scene)}', flush=True)
    app.add_window(vis)
    app.run()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['view', 'render'])
    ap.add_argument('--scene', required=True)
    ap.add_argument('--method', default='reference', choices=['reference'] + METHODS)
    a = ap.parse_args()
    view(a.scene, a.method) if a.mode == 'view' else render(a.scene)
