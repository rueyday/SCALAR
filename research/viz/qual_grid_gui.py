#!/usr/bin/env python3
"""qual_grid_gui.py -- the 2-column x 4-row ScanNet++ qualitative figure (Ruey 2026-09-14).

Columns = scenes, rows = Ours / 3D point ICP + PCA init / LiDAR-VGGT / ground truth, line maps only
(renders from research/viz/qual_lines.py, one hand-set camera per scene shared by all 4 rows).

The four renders of a scene are cropped to ONE shared bounding box (union of their non-white pixels),
so every row keeps exactly the same framing -- independent trimming would shift the rows.
Per-cell captions give that method's errors (from evaluation/qual_scannet_poses.json); GT has none.

Launch: cd paper/figs && DISPLAY=:2 python ../../research/viz/qual_grid_gui.py
Remote export: touch /tmp/qual_grid_export -> paper/figs/qual_scannet_grid.png/.pdf
Layout: paper/figs/qual_scannet_grid_layout.json (restored on launch). All controls: research/viz/composite_gui.py.
"""
import json, os, sys
import numpy as np
from PIL import Image

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from composite_gui import run

FIGS = f'{R}/paper/figs'
DATASET = os.environ.get('QUAL_DATASET', 'scannet')          # 'kitti' -> rotated KITTI full figure (Ruey 2026-09-14)
PFX = 'kitti_' if DATASET == 'kitti' else ''
SCENES = os.environ.get('QUAL_SCENES', '02c2ddee2a,666d04a14a' if DATASET == 'scannet' else '05_mono_best_d0,00_mono_best_d1').split(',')
METHODS = ['ours', 'pca_icp', 'lidar_vggt', 'gt'] if DATASET == 'scannet' else ['ours', 'lidar_vggt', 'line_icp_pca', 'gt']
ROW_LABEL = {'ours': 'Ours', 'pca_icp': '3D point ICP\n+ PCA init', 'lidar_vggt': 'LiDAR-VGGT', 'gt': 'Ground truth',
             'line_icp_pca': '6D line ICP\n+ PCA init'}
POSES = json.load(open(f'{R}/evaluation/qual_{DATASET}_poses.json'))
try:   # ScanNet++'s official per-scene room type (metadata/scene_types.json) -> readable column names
    SCENE_TYPES = json.load(open('/mnt/crucial/scannetpp/metadata/scene_types.json'))
except Exception:
    SCENE_TYPES = {}
if DATASET == 'kitti':
    SCENE_NAME = {S: f"KITTI {POSES[S]['_meta']['pid'][:2]}  ({POSES[S]['_meta']['offset_deg']:.0f}° offset)" for S in SCENES}
else:
    SCENE_NAME = {S: str(SCENE_TYPES.get(S, S)).split('/')[0].replace('_', ' ').strip().capitalize() for S in SCENES}   # 'bedroom / hotel' -> 'Bedroom'


def to_alpha(im, thr=250):
    """Background -> transparent, line pixels KEEP their exact RGB (Ruey 2026-09-14). A 'colour to alpha'
    unmix was tried first: identical when composited over white, but viewers that ignore partial alpha showed
    the lines darker/saturated -- so near-white pixels become fully transparent and everything else stays opaque."""
    a = np.asarray(im.convert('RGB'))
    alpha = np.where((a >= thr).all(2), 0, 255).astype('uint8')
    return Image.fromarray(np.dstack([a, alpha]), 'RGBA')


def load_images(pad=20):
    out = {}
    for S in SCENES:
        ims = {m: Image.open(f'{FIGS}/qual_{PFX}{S}_{m}.png').convert('RGB') for m in METHODS}
        mask = np.zeros(np.asarray(ims['gt']).shape[:2], bool)
        for im in ims.values():
            mask |= (np.asarray(im) < 250).any(2)
        ys, xs = np.nonzero(mask)
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(mask.shape[1], xs.max() + pad + 1), min(mask.shape[0], ys.max() + pad + 1))
        for m, im in ims.items():
            out[f'{S}_{m}'] = to_alpha(im.crop(box))
        print(f'[crop] {S}: shared box {box}', flush=True)
    return out


def err_text(S, m):
    e = POSES[S][m]['err']
    return f'{e[0]:.1f}°  ·  {e[1]:.2f} m  ·  {e[2]:.1f}%'


def default_layout(images):
    CW, LW, GAP, H0, CAP = 1000, 360, 60, 120, 0
    s = {S: CW / images[f'{S}_gt'].width for S in SCENES}
    RH = max(images[f'{S}_gt'].height * s[S] for S in SCENES)
    pitch = RH + CAP + 30
    items = {}
    for ci, S in enumerate(SCENES):
        cx = LW + CW / 2 + ci * (CW + GAP)
        items[f'head_{S}'] = dict(kind='text', x=cx, y=H0 / 2 + 10, text=f'({chr(97 + ci)}) {SCENE_NAME[S]}', size=46)
        for ri, m in enumerate(METHODS):
            cy = H0 + ri * pitch + RH / 2
            items[f'{S}_{m}'] = dict(kind='image', x=cx, y=cy, s=s[S])
            # per-cell error numbers removed (Ruey 2026-09-14)
    for ri, m in enumerate(METHODS):
        items[f'row_{m}'] = dict(kind='text', x=LW / 2, y=H0 + ri * pitch + RH / 2, text=ROW_LABEL[m], size=46)
    W = int(LW + len(SCENES) * CW + (len(SCENES) - 1) * GAP + 40)
    H = int(H0 + len(METHODS) * pitch + 10)
    return dict(W=W, H=H, captions=True, font='serif', items=items)


if __name__ == '__main__':
    run(dict(title=f'{DATASET} qualitative grid (2 x 4)',
             layout=f'{FIGS}/qual_{DATASET}_grid_layout.json', out=f'{FIGS}/qual_{DATASET}_grid',
             trigger=f'/tmp/qual_{"kitti_" if DATASET == "kitti" else ""}grid_export', images=load_images(), default_layout=default_layout, zoom=0.3,
             transparent=True))
