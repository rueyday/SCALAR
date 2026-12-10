"""Whole-walk reference = <source> lines (site cache cropped to the walk area, or per-walk files) + the shipped stage-3
reference-only merge (data_prep/outdoor/outdoor_refs.py MERGE: ang 10, tol 1%, gap 2% of extent, seed, median), i.e. what
ref_v1m is to ref.   python research/studies/spires_ref/make_merged.py <source> <outdir>"""
import sys, os, glob, time, numpy as np
R = "/home/rueyday/scale-aware-cross-modal-registration"
sys.path[:0] = [f"{R}/research/studies/spires_ref", f"{R}/data_prep/outdoor", f"{R}/data_prep/common"]
from build_variant import source_lines, SP
from merge_study import Merger
MERGE = dict(ang=10, tol=0.01, gap=0.02, link="seed", rep="median")
src, out = sys.argv[1], sys.argv[2]
out = out if os.path.isabs(out) else f"{R}/{out}"
os.makedirs(out, exist_ok=True)
walks = sorted({os.path.basename(f).split("__")[0] for f in glob.glob(f"{SP}/pairs_q3200/spires_submap/*.npz")})
for w in walks:
    if os.path.exists(f"{out}/{w}__tls.npz"): continue
    t0 = time.time(); L = source_lines(src, w)
    A, B = Merger(L[:, :3], L[:, 3:], {"m": MERGE})(MERGE)
    np.savez_compressed(f"{out}/{w}__tls.npz", lines=np.hstack([A, B]).astype(np.float32))
    print(w, len(L), "->", len(A), f"{time.time() - t0:.0f}s", flush=True)
