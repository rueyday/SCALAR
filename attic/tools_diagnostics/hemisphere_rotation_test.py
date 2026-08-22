"""
Hypothesis test with TRAINED models: hemisphere canonicalization cannot survive
large inter-map rotation, but sign-robust matchers can.

For each real 7-Scenes pair we rotate the query map by an extra angle theta about
its centroid (a random axis), then measure each matcher's precision@200 on the GT
correspondences. As theta grows, a canonicalization-trained matcher (v15_canon,
CANON=1) should degrade — its per-map hemisphere signs become inconsistent across
the widening rotation (the seam) — while a sign-invariant matcher (v16, SIGN_INV=1)
and a random-flip matcher (shipped) stay robust.
"""
import os, sys, glob
import numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from eval_registration_gt import load_network, segments_to_plucker

dev = torch.device('cuda')

def rot(axis, ang):
    k = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)

def load(ckpt, dual, signinv):
    os.environ['DUAL_KNN'] = '1' if dual else '0'
    os.environ['SIGN_INV'] = '1' if signinv else '0'
    return load_network(ckpt, dev)

def p200(model, q1, q2, r1, r2, gtp, canon):
    os.environ['CANON'] = '1' if canon else '0'      # segments_to_plucker reads this per call
    pq = segments_to_plucker(q1, q2); pr = segments_to_plucker(r1, r2)
    std = float(pq[:, :3].std()) + 1e-6
    nrm = lambda x: np.concatenate([x[:, :3] / std, x[:, 3:]], 1).astype(np.float32)
    with torch.no_grad():
        prob, _, _ = model(torch.from_numpy(nrm(pr)[None]).to(dev),
                           torch.from_numpy(nrm(pq)[None]).to(dev))
    pt = prob[0]; k = min(200, pt.numel()); _, f = torch.topk(pt.flatten(), k)
    ir = (f // pt.size(-1)).cpu().numpy(); iq = (f % pt.size(-1)).cpu().numpy()
    return sum((int(a), int(b)) in gtp for a, b in zip(iq, ir)) / k * 100.0

B = 'third_party/ScalePluckerNet/output'
shipped = load(f'{B}/synthetic_v6/synthetic_v6/snap_ep8.pth', False, False)
canon   = load(f'{B}/synthetic_v15/v15_canon/snap_final.pth', True, False)
signinv = load(f'{B}/synthetic_v15/v16_signinv/snap_ep15.pth', False, True)
MODELS = [('shipped(random-flip)', shipped, False),
          ('v15_canon(hemisphere)', canon, True),
          ('v16(sign-invariant)', signinv, False)]

THETAS = [0, 30, 60, 90, 120, 150, 180]
files = [f for f in sorted(glob.glob('test_data/7scenes/gt_corr/*.npz'))
         if f.split('/')[-1].replace('.npz', '') not in ('stairs_seq05', 'stairs_seq06')]
rng = np.random.default_rng(0)

acc = {name: {t: [] for t in THETAS} for name, _, _ in MODELS}
for f in files[:16]:
    z = np.load(f); corr = z['corr']
    if len(corr) < 30: continue
    q1o, q2o, r1, r2 = z['q1'], z['q2'], z['r1'], z['r2']
    c = q1o.mean(0)                                   # query centroid
    gtp = {(int(a), int(b)) for a, b in corr}
    for t in THETAS:
        R = rot(rng.standard_normal(3), np.radians(t))
        q1 = (R @ (q1o - c).T).T + c; q2 = (R @ (q2o - c).T).T + c
        for name, m, canon_flag in MODELS:
            acc[name][t].append(p200(m, q1, q2, r1, r2, gtp, canon_flag))

print("Matcher precision@200 (%) vs added inter-map rotation theta:")
print(f"{'theta(deg)':>10} " + " ".join(f"{n:>22}" for n, _, _ in MODELS))
for t in THETAS:
    print(f"{t:>10} " + " ".join(f"{np.mean(acc[n][t]):>22.1f}" for n, _, _ in MODELS))
print("\n(drop = P@200(theta) / P@200(0); canon should drop fastest)")
for n, _, _ in MODELS:
    base = np.mean(acc[n][0]) + 1e-9
    print(f"  {n:24s} retains at 180deg: {np.mean(acc[n][180])/base*100:5.1f}% of its theta=0 precision")
