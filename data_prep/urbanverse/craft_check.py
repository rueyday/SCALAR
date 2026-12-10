#!/usr/bin/env python3
"""Visual check of converted CraftBench scenes: our lit render from 3 poses of the authors' camera path (cam0_to_world.txt, OpenGL
camera = pyrender's) next to their preview_front / preview_closeup / preview_topdown images.  torch5090 env (pyrender, EGL):
    python craft_check.py [NAME ...]   (default: every conv/CraftBench_*) -> evaluation/urbanverse/craft_check/<NAME>.jpg
"""
import glob, os, sys
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uv_scene

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f'{R}/evaluation/urbanverse/craft_check'


def check(d, pyrender, renderer):
    sc, _ = uv_scene.pyrender_scene(d, pyrender, tex_max=1024, ambient=0.5)
    sc.add(pyrender.DirectionalLight(intensity=3.0), pose=np.array([[1, 0, 0, 0], [0, .7, -.7, 0], [0, .7, .7, 0], [0, 0, 0, 1]], float))
    C = np.loadtxt(f'{d}/cam0_to_world.txt')[:, 1:].reshape(-1, 4, 4)
    ims = []
    for i in (0, len(C) // 3, 2 * len(C) // 3):
        n = sc.add(pyrender.PerspectiveCamera(yfov=np.radians(60), znear=0.05, zfar=400), pose=C[i]); ims.append(renderer.render(sc)[0])
        sc.remove_node(n)
    pv = [np.asarray(Image.open(f).convert('RGB').resize((960, 720))) for f in sorted(glob.glob(f'{d}/preview_*.png'))]
    pv += [np.zeros((720, 960, 3), np.uint8)] * (3 - len(pv))
    img = np.concatenate([np.concatenate(ims, 1), np.concatenate(pv[:3], 1)], 0)
    os.makedirs(OUT, exist_ok=True)
    out = f'{OUT}/{os.path.basename(d)}.jpg'; Image.fromarray(img).resize((1440, 720)).save(out, quality=85)
    return out


if __name__ == '__main__':
    import pyrender
    conv = os.path.expanduser('~/datasets/urbanverse/conv')
    ds = [f'{conv}/{n}' for n in sys.argv[1:]] or sorted(glob.glob(f'{conv}/CraftBench_*'))
    r = pyrender.OffscreenRenderer(960, 720)
    for d in ds:
        if os.path.exists(f'{d}/materials.json'):
            print(check(d, pyrender, r), flush=True)
