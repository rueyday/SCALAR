import os, sys; os.environ['PYOPENGL_PLATFORM'] = 'egl'
sys.path.insert(0, '/home/rueyday/scale-aware-cross-modal-registration/data_prep/urbanverse')
import numpy as np, pyrender, cv2, uv_scene
out = sys.argv[1]; rng = np.random.default_rng(0)
W, H, F = 960, 720, 700.0
rows = []
for s in sorted(os.listdir(uv_scene.ROOT)):
    for flip in ([False, True] if 'London' in s else [False]):
        sc, tri = uv_scene.pyrender_scene(s, pyrender, flip_v=flip)
        L = np.eye(4); z = np.array([0.4, 0.3, 0.87]); z /= np.linalg.norm(z); x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
        L[:3, :3] = np.c_[x, np.cross(z, x), z]; sc.add(pyrender.DirectionalLight(intensity=3.0), pose=L)
        cam = sc.add(pyrender.IntrinsicsCamera(F, F, W / 2, H / 2, znear=0.05, zfar=500))
        r = pyrender.OffscreenRenderer(W, H)
        import open3d as o3d; rs = o3d.t.geometry.RaycastingScene(); rs.add_triangles(o3d.core.Tensor(tri.reshape(-1,3)), o3d.core.Tensor(np.arange(len(tri)*3, dtype=np.uint32).reshape(-1,3))); lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        ims = []
        while len(ims) < 4:
            xy = rng.uniform(lo[:2] + 5, hi[:2] - 5)
            t = rs.cast_rays(o3d.core.Tensor(np.array([[xy[0], xy[1], hi[2] + 5, 0, 0, -1]], np.float32)))['t_hit'].numpy()[0]
            zg = hi[2] + 5 - t
            if not np.isfinite(t) or zg > lo[2] + 1.0: continue
            c = np.array([xy[0], xy[1], zg + 1.6]); yaw = rng.uniform(0, 2 * np.pi)
            f = np.array([np.cos(yaw), np.sin(yaw), -0.08]); f /= np.linalg.norm(f); xr = np.cross(f, [0, 0, 1.0]); xr /= np.linalg.norm(xr); yd = np.cross(f, xr)
            T = np.eye(4); T[:3, :3] = np.c_[xr, -yd, -f]; T[:3, 3] = c
            sc.set_pose(cam, T); col, dep = r.render(sc)
            if (dep > 0).mean() < 0.4: continue
            ims.append(cv2.resize(col, (480, 360)))
        r.delete()
        row = np.concatenate(ims, 1); cv2.putText(row, s[:40] + (' flipV' if flip else ''), (10, 30), 0, 0.9, (255, 0, 0), 2); rows.append(row)
cv2.imwrite(out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
print('ok')
