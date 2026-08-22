"""
Focused stairs03 diagnosis: is the full shipped solver flipping rotation, does
verify='grass' already fix it, and does robust G(2,4) BnB land the correct R?
stairs04 = must-not-regress control. Run with SIGN_INV=1 + v17 ckpt.
"""
import os, sys, glob
import numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from analyze_real_noise import read_db, load_segments
from eval_registration_gt import load_network, segments_to_plucker
from lib.sim3_solver import Sim3Solver
from grass_bnb import bnb_grass_robust
dev = torch.device('cuda')


def rot_err(R, Rgt):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rgt.T) - 1) / 2, -1, 1))))


def run(model, label, K=200):
    sc, sq = label.split('/'); sd = f'test_data/7scenes/{sc}'
    r1, r2 = load_segments(read_db(sorted(glob.glob(f'{sd}/*_rgbd.db'))[0]), len_percentile=40)
    q1, q2 = load_segments(read_db(f'{sd}/{sq}_mono.db'), len_percentile=40)
    if len(q1) > 400:
        sub = np.random.default_rng(1).choice(len(q1), 400, replace=False); q1, q2 = q1[sub], q2[sub]
    z = np.load(f'test_data/7scenes/gt_corr/{sc}_{sq}.npz')
    Rgt = z['R_gt'].astype(float); sgt = float(z['s_gt'])

    s = Sim3Solver((q1, q2), (r1, r2), device='cuda')
    pq = segments_to_plucker(q1 * s.alpha, q2 * s.alpha); pr = segments_to_plucker(r1 * s.alpha, r2 * s.alpha)
    sd_ = float(pq[:, :3].std()) + 1e-6
    nrm = lambda x: np.concatenate([x[:, :3] / sd_, x[:, 3:]], 1).astype(np.float32)
    with torch.no_grad():
        prob, _, _ = model(torch.from_numpy(nrm(pr)[None]).to(dev), torch.from_numpy(nrm(pq)[None]).to(dev))
    pt = prob[0]

    def report(tag, out):
        sest, R, t, info = out
        if R is None:
            print(f"  {tag:16s} FAILED"); return
        print(f"  {tag:16s} e_R={rot_err(R, Rgt):6.1f}  e_s={abs(sest - sgt) / sgt * 100:5.1f}%  "
              f"score={info['score']:.3f}  s0={info['s0']:.3f} s_gt={sgt:.3f}")

    print(f"{label}  (s0={s.s0:.3f}, s_gt={sgt:.3f}, K={K})")
    report('shipped(both)', s.register(prob=pt, topk=K))
    report('verify=grass', s.register(prob=pt, verify='grass', topk=K))
    report('arbitrate', s.register(prob=pt, arbitrate=True, topk=K))

    # robust G(2,4) BnB on top-K matcher corr, query feet scaled by s0
    _, f = torch.topk(pt.flatten(), min(K, pt.numel())); W = pt.size(-1)
    ir = (f // W).cpu().numpy(); iq = (f % W).cpu().numpy()
    Lq = s.p_q[iq].astype(float); Lr = s.p_r[ir].astype(float)     # alpha-normalized
    dq = Lq[:, 3:]; dr = Lr[:, 3:]
    p0q = np.cross(Lq[:, :3], Lq[:, 3:]); p0r = np.cross(Lr[:, :3], Lr[:, 3:])
    Rb, cost, nodes = bnb_grass_robust(dq, p0q, dr, p0r, s_scale=s.s0, tau_deg=12.0)
    print(f"  {'BnB-grass R':16s} e_R={rot_err(Rb, Rgt):6.1f}  (nodes={nodes})")

    # inject R_bnb: best (t,s) via the solver's own proposals, scored two ways
    pl_q = s.p_q[iq].T.astype(float); pl_r = s.p_r[ir].T.astype(float)
    keep = s.pcm_filter(pl_q, pl_r, keep_frac=0.5)
    props = s._ts_proposals(Rb, pl_q[:, keep], pl_r[:, keep])
    if props:
        ts = np.array([p[0] for p in props]); ss = np.array([p[1] for p in props])
        Rs = [Rb] * len(props)
        g = s._verify_batch(Rs, list(ts), ss, 'grass', (0.1, 0.2, 0.4), 20.0) * s._sprior(ss)
        b = s._verify_batch(Rs, list(ts), ss, 'both', (0.1, 0.2, 0.4), 20.0) * s._sprior(ss)
        jg, jb = int(np.argmax(g)), int(np.argmax(b))
        print(f"  {'R_bnb+grass':16s} e_R={rot_err(Rb, Rgt):6.1f}  e_s={abs(ss[jg] - sgt) / sgt * 100:5.1f}%  gscore={g[jg]:.3f}")
        print(f"  {'R_bnb+both':16s} e_R={rot_err(Rb, Rgt):6.1f}  e_s={abs(ss[jb] - sgt) / sgt * 100:5.1f}%  bscore={b[jb]:.3f}")
    print()


if __name__ == '__main__':
    model = load_network(sys.argv[1], dev)
    for K in (200, 400):
        print(f"================ K={K} ================")
        for label in ['stairs/seq03', 'stairs/seq04', 'stairs/seq02']:
            run(model, label, K=K)
