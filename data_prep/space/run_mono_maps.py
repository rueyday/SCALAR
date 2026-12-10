"""Structure-PLP-SLAM mono maps for every spacecraft sequence, best of N tries.

    python data_prep/space/run_mono_maps.py [--tries 3] [--jobs 3] [--force]

SPLP is nondeterministic (threads), and on tumbling targets a try either holds
tracking or loses it, so each sequence is run N times and ONE map kept.
SELECTION RULE: lowest keyframe-trajectory ATE against the rendered poses
(after the rotation-aware Sim(3) alignment), among tries with >= 20 lines.
Never by correspondence count -- that would select maps on the number the
benchmark scores (same rule as the ScanNet++ fallback maps, CLAUDE.md §3b).
Writes test_data/space/mono/<seq>.db (+ .log) and <seq>.tries.json.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), d) for d in ('data_prep/common',)]   # repo layout 2026-11-06
from space_common import MIN_LINES, align_to_gt, read_db  # noqa: E402

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SP = f"{R}/test_data/space"
S = f"{R}/third_party/Structure-PLP-SLAM"


def one(seq, tries, force):
    out = f"{SP}/mono/{seq}.db"
    if os.path.exists(out) and os.path.exists(f"{SP}/mono/{seq}.tries.json") and not force:
        return seq, "skip"
    # config only (run_splp.sh writes it; one try there also leaves a usable map)
    subprocess.call([f"{R}/data_prep/space/run_splp.sh", f"{SP}/seq/{seq}", "1"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{S}/build2/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
    res = []
    for t in range(tries):
        db = f"{SP}/mono/{seq}.try{t}.db"
        with open(db[:-3] + ".log", "w") as log:
            subprocess.call(["timeout", "1800", "nice", "-n", "15", f"{S}/build2/run_tum_rgbd_slam_with_line",
                             "-v", f"{S}/orb_vocab/orb_vocab.dbow2", "-c", f"{SP}/configs_splp/{seq}.yaml",
                             "-d", f"{SP}/seq/{seq}", "--no-sleep", "--auto-term", "--frame-skip", "1",
                             "-p", db], cwd=S, env=env, stdout=log, stderr=subprocess.STDOUT)
        r = dict(t=t, lines=0, ate=None, lost=sum("tracking lost" in l for l in open(db[:-3] + ".log")))
        if os.path.exists(db) and os.path.getsize(db):
            P, ts, C, Rwc = read_db(db, with_rot=True)
            al = align_to_gt(ts, C, f"{SP}/seq/{seq}/gt_tum.txt", Rwc=Rwc)
            r.update(lines=int(len(P)), kf=int(len(ts)), ate=al[3] if al else None)
        res.append(r)
    ok = [r for r in res if r["ate"] is not None and r["lines"] >= MIN_LINES]
    best = min(ok, key=lambda r: r["ate"]) if ok else max(res, key=lambda r: r["lines"])
    src = f"{SP}/mono/{seq}.try{best['t']}"
    if os.path.exists(src + ".db"):
        shutil.copy(src + ".db", out)
        shutil.copy(src + ".log", out[:-3] + ".log")
    for f in glob.glob(f"{SP}/mono/{seq}.try*"):
        os.remove(f)
    json.dump(dict(tries=res, chosen=best["t"], rule="min ATE among tries with >=20 lines"),
              open(f"{SP}/mono/{seq}.tries.json", "w"), indent=1)
    return seq, f"chosen try {best['t']}: lines {best['lines']} ate {best['ate']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    seqs = sorted(os.path.basename(d) for d in glob.glob(f"{SP}/seq/*__[A-Z]") if os.path.exists(f"{d}/meta.json"))
    with ThreadPoolExecutor(a.jobs) as ex:
        for seq, st in ex.map(lambda s: one(s, a.tries, a.force), seqs):
            print(f"{seq}: {st}", flush=True)


if __name__ == "__main__":
    main()
