"""Run Shin et al. GoL2L (BnB) on the 20%-inlier npz test sets, rotation error.
Correspondence-free: feeds the two line CLOUDS (query metric-scaled by s_gt,
centered + common-max normalized, Shin convention). Faithful gate 0.007 (~0.4deg),
full-SO(3) cube. Per-case timeout; on timeout uses best-so-far incumbent.
Usage: eval_bnb_noisy.py <npz_glob> <label> [gate=0.007] [timeout=60]
Env: BNB_LIMIT (cap #cases), BNB_STRIDE (subsample).
"""
import glob, os, sys, time, subprocess, numpy as np
GR = '/home/rueyday/GrassmannRegistration'; GOL2L = f'{GR}/build/GoL2L'
WORK = '/tmp/claude-114369766/-home-rueyday-scale-aware-cross-modal-registration/' \
       '4e02b700-af22-446a-904f-7dd170950abb/scratchpad/bnb_work'
os.makedirs(WORK, exist_ok=True)

pat = sys.argv[1]; label = sys.argv[2]
gate = float(sys.argv[3]) if len(sys.argv) > 3 else 0.007
timeout = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0

def rerr(R, Rg):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))
def quat2R(q):
    x, y, z, w = q; n = np.sqrt(x*x+y*y+z*z+w*w); x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def wr(fn, sp, ep):
    with open(fn, 'w') as f:
        f.write(f"{len(sp)}\n")
        for i in range(len(sp)):
            f.write(" ".join(f"{v:.6f}" for v in [*sp[i], *ep[i]]) + f" {i}\n")
def cfg(path, g):
    open(path, 'w').write(
        "transMinX=-1\ntransMinY=-1\ntransMinZ=-1\ntransWidth=2\n"
        "rotMinX=-3.1416\nrotMinY=-3.1416\nrotMinZ=-3.1416\nrotWidth=6.2832\n"
        f"RotationMSEThresh {g}\nTranslationMSEThresh={g}\n")

files = sorted(glob.glob(pat))
stride = int(os.environ.get('BNB_STRIDE', 1)); files = files[::stride]
lim = os.environ.get('BNB_LIMIT');  files = files[:int(lim)] if lim else files

best_errs, final_errs, n_timeout = [], [], 0
print(f"# BnB (GoL2L) on {label}: gate={gate} (~{np.degrees(np.arccos(1-gate)):.2f}deg) "
      f"timeout={timeout:g}s  n={len(files)}", flush=True)
for f in files:
    d = np.load(f); q1, q2, r1, r2 = d['q1'], d['q2'], d['r1'], d['r2']
    R_gt = d['R_gt']; s_gt = float(d['s_gt']); corr = d['corr']
    a, b = corr[:, 0], corr[:, 1]
    dsp, dep = s_gt * q1[a], s_gt * q2[a]          # query = data (metric-scaled)
    msp, mep = r1[b].copy(), r2[b].copy()          # ref = model
    cd = ((dsp + dep) / 2).mean(0); cm = ((msp + mep) / 2).mean(0)
    dsp, dep, msp, mep = dsp - cd, dep - cd, msp - cm, mep - cm
    L = max(np.abs(np.vstack([dsp, dep])).max(), np.abs(np.vstack([msp, mep])).max()) + 1e-9
    lab = os.path.basename(f).replace('.npz', '')
    mf, df, cf = f'{WORK}/{lab}_m.txt', f'{WORK}/{lab}_d.txt', f'{WORK}/{lab}.cfg'
    lf, of = f'{WORK}/{lab}.log', f'{WORK}/{lab}.out'
    wr(mf, msp/L, mep/L); wr(df, dsp/L, dep/L); cfg(cf, gate)
    for p in (lf, of):
        if os.path.exists(p): os.remove(p)
    t0 = time.time(); done = 'yes'
    try:
        subprocess.run([GOL2L, mf, df, cf, of], cwd=GR, capture_output=True,
                       timeout=timeout, env=dict(os.environ, GOL2L_LOG=lf))
    except subprocess.TimeoutExpired:
        done = 'NO'; n_timeout += 1
    dt = time.time() - t0
    best = np.nan
    if os.path.exists(lf) and os.path.getsize(lf) > 0:
        traj = np.loadtxt(lf, ndmin=2)
        e = [rerr(quat2R(row[2:6]), R_gt) for row in traj]
        best = min(e) if e else np.nan
    fin = np.nan
    if done == 'yes' and os.path.exists(of) and os.path.getsize(of) > 0:
        fin = rerr(quat2R(np.loadtxt(of, ndmin=2)[-1][3:7]), R_gt)
    # reported BnB rotation = final if converged else best incumbent (else 180)
    rep = fin if not np.isnan(fin) else (best if not np.isnan(best) else 180.0)
    best_errs.append(best if not np.isnan(best) else 180.0); final_errs.append(rep)
    print(f"  {lab:<22} done={done:<3} t={dt:5.0f}s  best={best:6.1f}  reported={rep:6.1f}", flush=True)

a = np.array(final_errs); n = len(a)
print(f"\n=== BnB (GoL2L, Shin) on {label}  n={n}  timeouts={n_timeout} ===")
print(f"  reported (final|incumbent): med e_R={np.median(a):.2f}  "
      f"<5={int((a<5).sum())}/{n}  <10={int((a<10).sum())}/{n}")
