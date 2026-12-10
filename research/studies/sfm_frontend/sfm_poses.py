"""Offline SfM (COLMAP via pycolmap) camera poses for a TUM-style sequence.

    python research/studies/sfm_frontend/sfm_poses.py <seq dir> <out dir> [--stride 2] [--overlap 20]

The alternative front-end to Structure-PLP-SLAM: incremental SfM with the KNOWN
intrinsics fixed (PINHOLE from K.txt), SIFT on the (target-masked) images,
sequential matching with an overlap window plus loop detection off (no vocab
tree shipped).  Writes <out>/sparse/<k>/ (COLMAP model, largest kept as
<out>/model) and <out>/sfm.json: registered fraction, number of models, and
ATE of the registered camera centres against gt_tum.txt after a Sim(3)
(Umeyama) fit -- the SfM frame is arbitrary-scale, exactly like the SLAM's.
Also writes <out>/poses_tum.txt (camera -> SfM world) for the line triangulator.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pycolmap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import umeyama_sim3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("out")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--overlap", type=int, default=20)
    ap.add_argument("--max_features", type=int, default=4096)
    ap.add_argument("--relaxed", action="store_true",
                    help="looser registration for low-texture targets: abs-pose inliers 30->15 (ratio "
                         ".25->.15), init inliers 100->50, min matches 15->10, structure-less fallback, "
                         "overlap 40, 8192 SIFT.  Tested 2026-10-10 on Aura A: 215 -> 224 registered, "
                         "still 3 models, ATE 28 -> 56 cm -- no gain; kept opt-in only")
    ap.add_argument("--loop", action="store_true",
                    help="sequential matching + vocab-tree LOOP DETECTION (re-links fragments at revisits)")
    ap.add_argument("--mapper", choices=["incremental", "global"], default="incremental",
                    help="global = GLOMAP (joint rotation averaging; more robust to false loop matches)")
    ap.add_argument("--vocab", default=os.path.expanduser("~/datasets/colmap_vocab/vocab_tree_faiss_flickr100K_words32K.bin"))
    a = ap.parse_args()
    if a.relaxed:
        a.overlap, a.max_features = max(a.overlap, 40), max(a.max_features, 8192)

    rows = [l.split() for l in open(f"{a.seq}/rgb.txt") if l.strip() and not l.startswith("#")][:: a.stride]
    names = [r[1] for r in rows]
    ts = {r[1]: float(r[0]) for r in rows}
    K = np.loadtxt(f"{a.seq}/K.txt")
    shutil.rmtree(a.out, ignore_errors=True)
    os.makedirs(a.out)
    db = f"{a.out}/database.db"

    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "PINHOLE"
    ro.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}"
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = a.max_features
    pycolmap.extract_features(db, a.seq, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=ro, extraction_options=eo)
    po = pycolmap.SequentialPairingOptions()
    po.overlap = a.overlap
    po.quadratic_overlap = True
    if a.loop:
        po.loop_detection = True
        po.vocab_tree_path = a.vocab
        po.loop_detection_period = 5
        po.loop_detection_num_images = 30
    pycolmap.match_sequential(db, pairing_options=po)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    if a.relaxed:
        opts.mapper.abs_pose_min_num_inliers = 15
        opts.mapper.abs_pose_min_inlier_ratio = 0.15
        opts.mapper.init_min_num_inliers = 50
        opts.min_num_matches = 10
        opts.structure_less_registration_fallback = True
    if a.mapper == "global":
        go = pycolmap.GlobalPipelineOptions()
        models = pycolmap.global_mapping(db, a.seq, f"{a.out}/sparse", options=go)
    else:
        models = pycolmap.incremental_mapping(db, a.seq, f"{a.out}/sparse", options=opts)

    res = dict(seq=a.seq, n_images=len(names), n_models=len(models), registered=0, ate=None, relaxed=a.relaxed,
               loop=a.loop, mapper=a.mapper)
    if models:
        best = max(models.values(), key=lambda m: m.num_reg_images())
        best.write(f"{a.out}/model") if os.makedirs(f"{a.out}/model", exist_ok=True) is None else None
        lines, C, cn = [], [], []
        for im in best.images.values():
            if not im.has_pose:
                continue
            T = im.cam_from_world().inverse()                       # world <- cam
            Rwc = T.rotation.matrix()
            c = T.translation
            q = T.rotation.quat                                     # x y z w
            lines.append((ts[im.name], f"{ts[im.name]:.6f} " + " ".join(f"{x:.9f}" for x in (*c, *q))))
            C.append(c)
            cn.append(im.name)
        lines.sort()
        open(f"{a.out}/poses_tum.txt", "w").write("# camera -> SfM world\n" + "\n".join(l for _, l in lines) + "\n")
        gt = np.loadtxt(f"{a.seq}/gt_tum.txt")
        G = np.array([gt[np.argmin(np.abs(gt[:, 0] - ts[n])), 1:4] for n in cn])
        C = np.array(C)
        s, Rm, t = umeyama_sim3(C, G)
        ate = float(np.median(np.linalg.norm(s * C @ Rm.T + t - G, axis=1)))
        res.update(registered=len(cn), reg_frac=len(cn) / len(names), ate=ate, points3d=best.num_points3D())
    json.dump(res, open(f"{a.out}/sfm.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
