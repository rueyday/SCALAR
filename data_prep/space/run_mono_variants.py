"""Tuned Structure-PLP-SLAM maps for the spacecraft sequences whose stock map has no valid GT pose (Ruey 2026-11-01:
"try to get as much SLAM working as possible").

    python data_prep/space/run_mono_variants.py [--variants easyinit,lowtex,retry] [--tries 3] [--jobs 1] [--only SEQ]

Variants (configs from data_prep/common/make_splp_variants.py, the ScanNet++ ones): easyinit (3000 kp, FAST 10/4, Initializer
30 pts / 0.5 deg / 200 RANSAC), lowtex (3000 kp, FAST 10/4), retry (the stock config again -- SPLP is
nondeterministic).  For each sequence the variants run in order and stop at the first VALID map; within a variant up to
--tries runs, keeping the first with a valid GT pose (build_pairs.pose_valid, the ScanNet++ rule), else the lowest-ATE
one.  Nothing looks at the reference.  Writes test_data/space/mono_<variant>/<seq>.db (+ .log, .tries.json); a
sequence with a .tries.json is skipped (resumable).  build_pairs FRONTEND_ORDER decides which map a pair uses.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import build_pairs as B  # noqa: E402
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from make_splp_variants import VARIANTS, emit  # noqa: E402
from space_common import read_db  # noqa: E402

SP, S = B.SP, f"{B.R}/third_party/Structure-PLP-SLAM"
CFG = {"easyinit": VARIANTS["easyinit"], "lowtex": VARIANTS["lowtex"], "retry": None}


def run_variant(seq, v, tries):
    out_dir = f"{SP}/mono_{v}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = f"{SP}/configs_splp/{seq}.yaml"
    if CFG[v] is not None:
        cfg = f"{out_dir}/{seq}.yaml"
        emit(f"{SP}/configs_splp/{seq}.yaml", cfg, CFG[v])
    env = dict(os.environ, LD_LIBRARY_PATH=f"{S}/build2/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
    res, keep = [], None
    for t in range(tries):
        db = f"{out_dir}/{seq}.try{t}.db"
        with open(db[:-3] + ".log", "w") as log:
            subprocess.call(["timeout", "1800", "nice", "-n", "15", f"{S}/build2/run_tum_rgbd_slam_with_line",
                             "-v", f"{S}/orb_vocab/orb_vocab.dbow2", "-c", cfg, "-d", f"{SP}/seq/{seq}",
                             "--no-sleep", "--auto-term", "--frame-skip", "1", "-p", db],
                            cwd=S, env=env, stdout=log, stderr=subprocess.STDOUT)
        r = dict(t=t, lines=0, ok=False, ate=None)
        if os.path.exists(db) and os.path.getsize(db):
            mp = read_db(db, with_rot=True)
            ok, al, rot, rel = B.pose_valid(seq, mp)
            r.update(lines=int(len(mp[0])), kf=int(len(mp[1])), ok=ok, ate=al[3] if al else None,
                     ate_rel=rel, rot_res_med=rot)
        res.append(r)
        if r["ok"]:
            keep = r
            break
    if keep is None:
        cand = [r for r in res if r["ate"] is not None]
        keep = min(cand, key=lambda r: r["ate"]) if cand else None
    if keep is not None:
        src = f"{out_dir}/{seq}.try{keep['t']}"
        shutil.copy(src + ".db", f"{out_dir}/{seq}.db")
        shutil.copy(src + ".log", f"{out_dir}/{seq}.log")
    for f in glob.glob(f"{out_dir}/{seq}.try*"):
        os.remove(f)
    json.dump(dict(tries=res, kept=None if keep is None else keep["t"],
                   rule="first try with a valid GT pose (ScanNet++ rule), else min ATE"),
              open(f"{out_dir}/{seq}.tries.json", "w"), indent=1, default=float)
    return bool(keep and keep["ok"]), keep


def one(seq, variants, tries):
    log = []
    for v in variants:
        tj = f"{SP}/mono_{v}/{seq}.tries.json"
        if os.path.exists(tj):
            d = json.load(open(tj))
            ok = d["kept"] is not None and d["tries"][[r["t"] for r in d["tries"]].index(d["kept"])]["ok"]
            log.append(f"{v}: {'VALID' if ok else 'invalid'} (cached)")
        else:
            ok, keep = run_variant(seq, v, tries)
            log.append(f"{v}: {'VALID' if ok else 'invalid'}"
                       + (f" lines {keep['lines']} ate_rel {keep['ate_rel']:.3f} rot {keep['rot_res_med']:.1f}" if keep else ""))
        if ok:
            break
    return seq, " | ".join(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="easyinit,lowtex,retry")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.only:
        seqs = a.only.split(",")
    else:                                   # every sequence whose stock map is not valid
        idx = json.load(open(f"{SP}/pairs_best_cap4000/index.json"))["maps"]
        seqs = sorted(s for s, m in idx.items() if m["status"] != "OK")
    print(f"{len(seqs)} sequences, variants {a.variants}", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for seq, st in ex.map(lambda s: one(s, a.variants.split(","), a.tries), seqs):
            print(f"{seq}: {st}", flush=True)


if __name__ == "__main__":
    main()
