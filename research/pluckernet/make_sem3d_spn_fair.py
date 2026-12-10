#!/usr/bin/env python3
"""Semantic3D in ScalePluckerNet's format under the FAIR setting used for PlueckerNet on 2026-12-03/04 (Ruey: "train our
ScalePluckerNet from scratch with our new dataset"): per pair, cloud 2 (= the query) re-posed so the GT rotation angle is x1.5 about the
same axis (train_pn_centre_rot.py), scaled log-uniform [0.1, 10] (valid: the SAME draw as train_pn's ScaledPairs, RandomState(i)), and
50% of the line signs flipped in BOTH clouds.  One fixed draw per pair (our encoder is exactly Sim(3)- and sign-invariant, so this is a
sanity check that training sees nothing different).  No centring needed for the same reason.
Format = make_sem3d_spn.py: plucker1 = REFERENCE (their cloud 1), plucker2 = QUERY, GT maps query -> reference.
    python research/pluckernet/make_sem3d_spn_fair.py   -> /mnt/crucial/datasets/pluckernet/spn_fair/semantic3D_{train,valid}"""
import argparse, math, os, pickle
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

PN = Path(__file__).resolve().parents[2] / "third_party/PlueckerNet"
OUT = Path("/mnt/crucial/datasets/pluckernet/spn_fair")            # --out; spn_fair = x1.5 / 0.1-10 (2026-12-04 runs)
SMIN, SMAX, ROT_SCALE, FLIP = 0.1, 10.0, 1.5, 0.5                    # defaults = spn_fair; spn_fair2 = --rot_scale 2 --smax 1


def main():
    global SMIN, SMAX, ROT_SCALE, OUT
    ap = argparse.ArgumentParser(); ap.add_argument('--rot_scale', type=float, default=ROT_SCALE)
    ap.add_argument('--smin', type=float, default=SMIN); ap.add_argument('--smax', type=float, default=SMAX); ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(); SMIN, SMAX, ROT_SCALE, OUT = a.smin, a.smax, a.rot_scale, Path(a.out)
    for split in ("train", "valid"):
        src = PN / "dataset" / f"semantic3D_{split}"
        d = {k: pickle.load(open(src / f"{k}.pkl", "rb"), encoding="latin1") for k in ("matches", "plucker1", "plucker2", "R_gt", "t_gt")}
        out = {k: [] for k in ("matches", "plucker1", "plucker2", "R_gt", "t_gt", "s_gt")}
        for i in range(len(d["t_gt"])):
            rs = np.random.RandomState(i) if split == "valid" else np.random.RandomState(9_000_000 + i)
            s = math.exp(rs.uniform(math.log(SMIN), math.log(SMAX)))            # valid: = train_pn ScaledPairs' draw
            R, t = d["R_gt"][i].astype(np.float64), d["t_gt"][i].reshape(3).astype(np.float64)   # cloud 1 -> cloud 2
            Rn = Rot.from_rotvec(Rot.from_matrix(R).as_rotvec() * ROT_SCALE).as_matrix()
            Q = Rn @ R.T
            p1, p2 = d["plucker1"][i].astype(np.float64), d["plucker2"][i].astype(np.float64)
            p2 = np.c_[s * p2[:, :3] @ Q.T, p2[:, 3:] @ Q.T]                    # x2' = Q s x2 = s Rn x1 + s Q t
            fr = np.random.RandomState(5_000_000 + i + (0 if split == "train" else 77_000))
            p1 = p1 * np.where(fr.rand(len(p1)) < FLIP, -1.0, 1.0)[:, None]
            p2 = p2 * np.where(fr.rand(len(p2)) < FLIP, -1.0, 1.0)[:, None]
            out["plucker1"].append(p1.astype(np.float32)); out["plucker2"].append(p2.astype(np.float32))
            out["matches"].append(d["matches"][i].astype(np.int32))
            out["R_gt"].append(Rn.T.astype(np.float32))                          # query -> reference: x1 = (1/s) Rn^T x2' - Rn^T Q t
            out["t_gt"].append((-Rn.T @ Q @ t).reshape(3, 1).astype(np.float32))
            out["s_gt"].append(np.float32(1.0 / s))
        dst = OUT / f"semantic3D_{split}"; os.makedirs(dst, exist_ok=True)
        for k, v in out.items():
            with open(dst / f"{k}.pkl", "wb") as f:
                pickle.dump(v, f, protocol=4)
        print(f"{split}: {len(v)} pairs -> {dst}", flush=True)


if __name__ == "__main__":
    main()
