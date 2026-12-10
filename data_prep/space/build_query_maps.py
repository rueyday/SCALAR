"""Query (mono SLAM) line maps for the REALISTIC space render set (2026-11-27, Ruey: "remake the query map, use the same filter
method we used").

Input per sequence = the stored tar (/mnt/crucial/space_real/<seq>.tar, render_store.py), staged as PNG into
test_data/space/seq/<seq>/rgb/ for the run and deleted afterwards (rgb.txt is pointed at the PNGs and restored):
  - LIT target (evaluation/space_lit.json tgt_p90 >= DARK_P90): sensor noise (sisifos_to_tum.add_noise: 10k e- full well,
    5 e- read, seeded per frame), then the target masked by TRADITIONAL segmentation of the noisy frames (segment_target.py:
    optical-flow motion layers + RANSAC homographies, black-space threshold, GrabCut refinement; images + K only, NO GT; Ruey
    2026-11-27: "don't pass any gt information, use traditional segmentation method to mask it").  Why masked at all: the star
    field / Earth hijack tracking -- 12 random lit sequences, 2 tries (scratchpad A/B 2026-11-27): raw 3/12 valid, raw + 3000
    keypoints / FAST 30 3/12, traditional segmentation 9/12, rendered GT mask 9/12.  The GT-mask maps of 2026-11-27 (134 valid /
    92 gated) are kept in test_data/space/gtmask_2026-11-27/.
  - DARK target (in Earth's shadow / back-lit: tgt_p90 < DARK_P90, 50/220): SKIPPED (Ruey 2026-11-27: "just ignore it if it's
    dark"; a contour-only silhouette input gave a valid map on 2/5 in a test, not pursued).

Same front-end and filters as the 2026-11-02 cell:
  1. Structure-PLP-SLAM, stock config (from K.txt / rgb.txt, data_prep/indoor/make_splp_configs.TPL), --tries runs: keep the first
     run with a VALID GT pose, else the lowest-ATE run with >= MIN_LINES lines             -> test_data/space/mono/<seq>.db
  2. no valid map -> the tuned variants in order easyinit, lowtex, retry (run_mono_variants.run_variant)
                                                                                         -> test_data/space/mono_<variant>/<seq>.db
  3. GT-pose rule (build_pairs.pose_valid = the ScanNet++ rule: >= 10 matched keyframes, keyframe orientation residual <= 10 deg,
     centre error <= 10% of the trajectory extent); the map used = first valid map of build_pairs.FRONTEND_ORDER.
  4. per-QUERY-MAP accuracy (the MAP_GATE score, query_map_quality.py): share of the map's lines whose 5 samples lie on average
     < 0.15 from the CAD mesh under the map's GT Sim(3); the evaluator keeps a map at >= 0.3. Nothing looks at a reference map.
Writes test_data/space/query_maps.json {seq: status, frontend, lines, kf, rot_res_med, ate_rel, quality, ...}; resumable per sequence.

    python data_prep/space/build_query_maps.py [--jobs 3] [--tries 3] [--only seq,...]
"""
import argparse, glob, importlib.util, json, os, shutil, subprocess, sys, tarfile, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, f"{R}/data_prep/common"]
import build_pairs as B                    # noqa: E402
import run_mono_variants as V              # noqa: E402
from sisifos_to_tum import add_noise       # noqa: E402
from segment_target import segment_sequence  # noqa: E402
from space_common import MIN_LINES, apply, read_db  # noqa: E402

SP, S = B.SP, f"{R}/third_party/Structure-PLP-SLAM"
STORE = "/mnt/crucial/space_real"
OUTJ = f"{SP}/query_maps.json"
SURF_TOL, GATE = 0.15, 0.3
LOCK = threading.Lock()
_spec = importlib.util.spec_from_file_location("mk", f"{R}/data_prep/indoor/make_splp_configs.py")
MK = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MK)


def say(*a):
    with LOCK:
        print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


DARK_P90 = 10.0
LIT = json.load(open(f"{R}/evaluation/space_lit.json"))


def mode_of(seq):
    return "dark" if LIT[seq]["tgt_p90"] < DARK_P90 else "seg"


def stage(seq):
    """Unpack the tar's frames, add sensor noise, mask the target by TRADITIONAL segmentation of the noisy frames
    (segment_target.py; no GT), write PNGs into seq/<seq>/rgb, point rgb.txt at them."""
    d = f"{SP}/seq/{seq}"
    if not os.path.exists(f"{d}/rgb_store.txt"):
        shutil.copy(f"{d}/rgb.txt", f"{d}/rgb_store.txt")
    os.makedirs(f"{d}/rgb", exist_ok=True)
    with tarfile.open(f"{STORE}/{seq}.tar") as t:
        mem = {os.path.relpath(m.name, seq): m for m in t.getmembers() if m.isfile()}
        keys = sorted(k for k in mem if k.startswith("rgb/frame_"))
        names = [os.path.basename(k)[:-5] for k in keys]
        noisy = [np.asarray(add_noise(Image.open(t.extractfile(mem[k])).convert("RGB"), f"{seq}/{n}").convert("RGB"))
                 for k, n in zip(keys, names)]
    masks = segment_sequence(noisy, np.loadtxt(f"{d}/K.txt"))          # traditional segmentation of the noisy frames, NO GT
    for n, im, m in zip(names, noisy, masks):
        Image.fromarray((im * m[..., None]).astype(np.uint8)).save(f"{d}/rgb/{n}.png", compress_level=1)
    txt = open(f"{d}/rgb_store.txt").read().replace(".webp", ".png")
    open(f"{d}/rgb.txt", "w").write(txt)
    K = np.loadtxt(f"{d}/K.txt")
    ts = [float(l.split()[0]) for l in txt.splitlines() if l.strip() and not l.startswith("#")]
    w, h = Image.open(sorted(glob.glob(f"{d}/rgb/*.png"))[0]).size
    os.makedirs(f"{SP}/configs_splp", exist_ok=True)
    open(f"{SP}/configs_splp/{seq}.yaml", "w").write(MK.TPL.format(
        name=seq, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], fps=round(1.0 / np.median(np.diff(ts)), 1), w=w, h=h))


def unstage(seq):
    d = f"{SP}/seq/{seq}"
    shutil.rmtree(f"{d}/rgb", ignore_errors=True)
    if os.path.exists(f"{d}/rgb_store.txt"):
        os.replace(f"{d}/rgb_store.txt", f"{d}/rgb.txt")


def stock(seq, tries):
    """run_mono_maps.py's loop with the valid-first rule of run_mono_variants (stop at the first valid run)."""
    os.makedirs(f"{SP}/mono", exist_ok=True)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{S}/build2/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
    res, keep = [], None
    for t in range(tries):
        db = f"{SP}/mono/{seq}.try{t}.db"
        with open(db[:-3] + ".log", "w") as log:
            subprocess.call(["timeout", "1800", "nice", "-n", "15", f"{S}/build2/run_tum_rgbd_slam_with_line",
                             "-v", f"{S}/orb_vocab/orb_vocab.dbow2", "-c", f"{SP}/configs_splp/{seq}.yaml",
                             "-d", f"{SP}/seq/{seq}", "--no-sleep", "--auto-term", "--frame-skip", "1", "-p", db],
                            cwd=S, env=env, stdout=log, stderr=subprocess.STDOUT)
        r = dict(t=t, lines=0, ok=False, ate=None)
        if os.path.exists(db) and os.path.getsize(db):
            mp = read_db(db, with_rot=True)
            ok, al, rot, rel = B.pose_valid(seq, mp)
            r.update(lines=int(len(mp[0])), kf=int(len(mp[1])), ok=bool(ok and len(mp[0]) >= MIN_LINES),
                     ate=al[3] if al else None, ate_rel=rel, rot_res_med=rot)
        res.append(r)
        if r["ok"]:
            keep = r
            break
    if keep is None:
        cand = [r for r in res if r["ate"] is not None and r["lines"] >= MIN_LINES]
        keep = min(cand, key=lambda r: r["ate"]) if cand else None
    if keep is not None:
        shutil.copy(f"{SP}/mono/{seq}.try{keep['t']}.db", f"{SP}/mono/{seq}.db")
        shutil.copy(f"{SP}/mono/{seq}.try{keep['t']}.log", f"{SP}/mono/{seq}.log")
    for f in glob.glob(f"{SP}/mono/{seq}.try*"):
        os.remove(f)
    json.dump(dict(tries=res, kept=None if keep is None else keep["t"]), open(f"{SP}/mono/{seq}.tries.json", "w"),
              indent=1, default=float)
    return bool(keep and keep["ok"])


_scenes = {}


def quality(model, Qt):
    import open3d as o3d
    with LOCK:
        if model not in _scenes:
            g = np.load(f"{SP}/models/{model}.npz")
            m = o3d.t.geometry.TriangleMesh(); m.vertex.positions = o3d.core.Tensor(g["vertices"].astype(np.float32))
            m.triangle.indices = o3d.core.Tensor(g["faces"].astype(np.int32))
            sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(m); _scenes[model] = sc
    t = np.linspace(0, 1, 5)[None, :, None]
    P = (Qt[:, None, :3] * (1 - t) + Qt[:, None, 3:6] * t).reshape(-1, 3).astype(np.float32)
    d = _scenes[model].compute_distance(o3d.core.Tensor(P)).numpy().reshape(len(Qt), 5).mean(1)
    return float((d < SURF_TOL).mean())


def one(seq, tries):
    model = seq.split("__")[0]
    t0 = time.time()
    try:
        stage(seq)
        ok = stock(seq, tries)
        if not ok:
            for v in ("easyinit", "lowtex", "retry"):
                ok, _ = V.run_variant(seq, v, tries)
                if ok:
                    break
    finally:
        unstage(seq)
    B.CHOSEN.pop(seq, None)
    mp = B.load_map(seq, "best")
    row = dict(status="no map", input=mode_of(seq))
    if mp is not None:
        valid, al, rot, rel = B.pose_valid(seq, mp)
        row = dict(status="OK" if valid else "REJECT", input=mode_of(seq), frontend=B.CHOSEN.get(seq), lines=int(len(mp[0])), kf=int(len(mp[1])),
                   rot_res_med=rot, ate_rel=rel)
        if al is not None and len(mp[0]):
            row["quality"] = quality(model, apply(mp[0], *al[:3]))
            row["gate_pass"] = bool(valid and row["quality"] >= GATE)
    row["minutes"] = round((time.time() - t0) / 60, 1)
    with LOCK:
        allr = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
        allr[seq] = row
        json.dump(allr, open(OUTJ, "w"), indent=1, default=float)
    return seq, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    seqs = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{STORE}/*.tar"))
    if a.only:
        seqs = [s for s in seqs if s in set(a.only.split(","))]
    dark = [s for s in seqs if mode_of(s) == "dark"]
    seqs = [s for s in seqs if mode_of(s) != "dark"]
    say(f"{len(dark)} dark sequences skipped")
    done = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
    todo = [s for s in seqs if s not in done]
    say(f"{len(todo)} of {len(seqs)} sequences to map")
    with ThreadPoolExecutor(a.jobs) as ex:
        for seq, row in ex.map(lambda s: one(s, a.tries), todo):
            say(seq, json.dumps(row, default=lambda x: round(float(x), 3)))
    allr = json.load(open(OUTJ))
    v = [r for r in allr.values() if r["status"] == "OK"]
    say(f"== {len(allr)} maps: valid GT pose {len(v)}, + gate >= {GATE}: {sum(r.get('gate_pass', False) for r in v)}")


if __name__ == "__main__":
    main()
