"""SISIFOS agent render dir -> TUM-style sequence for Structure-PLP-SLAM.

    python data_prep/space/sisifos_to_tum.py <render Agent_0 dir> <out seq dir> \
        --mesh test_data/space/models/<label>.npz

Writes <out>/rgb/frame_XXXXXX.png (SISIFOS's target-masked image, 8-bit RGB),
rgb.txt, depth.txt (copy; ignored in mono mode, but the loader requires it),
K.txt, and gt_tum.txt = camera-to-BODY poses (`ts tx ty tz qx qy qz qw`), i.e.
in the frame of the exported CAD mesh, so `align_to_gt` yields mono -> CAD
directly.

REALISTIC cell (2026-11-24): --raw takes SISIFOS's UNMASKED render (images_raw/: Earth, stars, glare) instead of the
target-masked one; --noise adds camera sensor noise (SISIFOS's own noise_strength is not wired into its renderer): the
8-bit frame is read as a fraction of full well (10,000 e-), photon shot noise (Poisson ~ Gaussian with variance = signal)
plus 5 e- read noise, re-quantized to 8 bit; seeded per (sequence, frame).

The camera pose comes from SISIFOS's own per-frame NPZ (extrinsic = world ->
CV camera, object pose of the RF_* root = body -> world):
    T_GC = inv(M_RF) @ inv([R|t]).
SELF-CHECK: every mesh vertex projected through T_GC must fall inside the
rendered silhouette (a wrong convention puts them nowhere near it).  The
median per-frame inside-fraction is printed and stored in meta.json.
"""
import argparse
import json
import os
import shutil

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def frame_pose(d):
    E = np.eye(4)
    E[:3, :4] = d["extrinsic_mat"]
    op = d["object_poses"]
    names = [str(n) for n in op["name"]]
    rf = [i for i, n in enumerate(names) if n.startswith("RF_")]
    assert len(rf) == 1, names
    M = op["pose"][rf[0]]
    return np.linalg.inv(M) @ np.linalg.inv(E), names[rf[0]]


FULL_WELL, READ_E = 10000.0, 5.0


def add_noise(im, key):
    import zlib
    x = np.asarray(im, np.float64) / 255.0 * FULL_WELL
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    y = x + rng.normal(0.0, 1.0, x.shape) * np.sqrt(x + READ_E ** 2)
    return Image.fromarray(np.clip(np.round(y / FULL_WELL * 255.0), 0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent_dir")
    ap.add_argument("out")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--check_every", type=int, default=10)
    ap.add_argument("--raw", action="store_true", help="use the unmasked render (images_raw/)")
    ap.add_argument("--noise", action="store_true", help="add shot + read sensor noise")
    ap.add_argument("--ext", default="png", choices=["png", "webp"], help="webp = lossless WebP (storage)")
    ap.add_argument("--mask", action="store_true", help="also write mask/frame_*.png (1-bit target mask, seg == 1)")
    a = ap.parse_args()

    src = a.agent_dir
    lines = [l.split() for l in open(os.path.join(src, "imgList.txt")) if l.strip()]
    os.makedirs(os.path.join(a.out, "rgb"), exist_ok=True)
    if a.mask:
        os.makedirs(os.path.join(a.out, "mask"), exist_ok=True)
    V = np.load(a.mesh)["vertices"]
    Vs = V[np.random.default_rng(0).choice(len(V), min(len(V), 20000), replace=False)]

    raw_of = {}
    if a.raw:
        import glob as _g
        raw_of = {os.path.basename(f): f for f in _g.glob(os.path.join(src, "images_raw", "**", "*.png"), recursive=True)}
    rgb, gt, inside, cover, K = [], [], [], [], None
    for k, (ts, rel) in enumerate(lines):
        stem = os.path.splitext(os.path.basename(rel))[0]          # frame_0007
        fid = stem.split("_")[-1]
        d = np.load(os.path.join(src, "GTAnnotations", "NPZ", f"{fid}.npz"), allow_pickle=True)
        T, rfname = frame_pose(d)
        K = d["intrinsic_mat"]
        if a.raw:                       # storage (webp, no noise) keeps SISIFOS's channels as rendered (RGBA)
            im = Image.open(raw_of[os.path.basename(rel)])
            if a.noise or a.ext != "webp":
                im = im.convert("RGB")
        else:
            im = Image.open(os.path.join(src, rel)).convert("RGB")
        if a.noise:
            im = add_noise(im, f"{os.path.basename(a.out.rstrip('/'))}|{k}")
        name = f"rgb/frame_{k:06d}.{a.ext}"
        if a.ext == "webp":
            im.save(os.path.join(a.out, name), "WEBP", lossless=True, method=4)
        else:
            im.save(os.path.join(a.out, name))
        t = float(ts)
        q = Rotation.from_matrix(T[:3, :3]).as_quat()                # x y z w
        rgb.append(f"{t:.6f} {name}")
        gt.append(f"{t:.6f} " + " ".join(f"{x:.9f}" for x in (*T[:3, 3], *q)))
        mask = d["segmentation_masks"] == 1
        cover.append(float(mask.mean()))
        if a.mask:
            Image.fromarray(mask).convert("1").save(os.path.join(a.out, "mask", f"frame_{k:06d}.png"), optimize=True)
        if k % a.check_every == 0:
            Tcg = np.linalg.inv(T)
            Pc = Vs @ Tcg[:3, :3].T + Tcg[:3, 3]
            uv = Pc[:, :2] / Pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            ui, vi = np.round(uv).astype(int).T
            ok = (Pc[:, 2] > 0) & (ui >= 0) & (vi >= 0) & (ui < mask.shape[1]) & (vi < mask.shape[0])
            # dilate by 1 px: silhouette boundary vs vertex rounding
            m = mask | np.roll(mask, 1, 0) | np.roll(mask, -1, 0) | np.roll(mask, 1, 1) | np.roll(mask, -1, 1)
            inside.append(float(m[vi[ok], ui[ok]].mean()) if ok.any() else 0.0)

    hdr = "# color images\n# file: sisifos\n# timestamp filename\n"
    open(os.path.join(a.out, "rgb.txt"), "w").write(hdr + "\n".join(rgb) + "\n")
    shutil.copy(os.path.join(a.out, "rgb.txt"), os.path.join(a.out, "depth.txt"))
    open(os.path.join(a.out, "gt_tum.txt"), "w").write(
        "# timestamp tx ty tz qx qy qz qw  (camera -> body frame G)\n" + "\n".join(gt) + "\n")
    np.savetxt(os.path.join(a.out, "K.txt"), K)
    C = np.array([[float(x) for x in g.split()[1:4]] for g in gt])
    meta = dict(src=os.path.abspath(src), model=rfname, n_frames=len(rgb),
                proj_inside_median=float(np.median(inside)), proj_inside_min=float(np.min(inside)),
                mask_cover_median=float(np.median(cover)),
                range_median=float(np.median(np.linalg.norm(C, axis=1))))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta))
    assert meta["proj_inside_median"] > 0.95, "GT pose convention check FAILED"


if __name__ == "__main__":
    main()
