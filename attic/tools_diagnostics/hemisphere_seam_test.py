"""
Isolate the hemisphere seam from OOD geometry. At the pairs' NATURAL (in-distribution)
rotation, split each pair's GT correspondences into:
  - CONSISTENT: after independent max|comp| canonicalisation, the matched query/ref
    directions agree in sign under R_gt.
  - SEAM: they disagree (the fraction that a hemisphere convention cannot make
    consistent across the inter-map rotation).
Then measure each matcher's RECALL on each subset (fraction of that subset present in
the matcher's top-K predictions). If hemisphere canonicalisation is the problem, the
canon-trained matcher recovers CONSISTENT pairs but misses SEAM pairs, while the
sign-invariant and random-flip matchers recover both equally (geometry is identical).
"""
import os, sys, glob
import numpy as np, torch
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
from eval_registration_gt import load_network, segments_to_plucker
dev = torch.device('cuda')

def dirs(a, b):
    d = b - a; return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
def canon(d):
    i = np.argmax(np.abs(d), axis=1); s = np.sign(d[np.arange(len(d)), i]); s[s == 0] = 1; return d * s[:, None]
def load(ckpt, dual, si):
    os.environ['DUAL_KNN'] = '1' if dual else '0'; os.environ['SIGN_INV'] = '1' if si else '0'
    return load_network(ckpt, dev)

def topk_set(model, q1, q2, r1, r2, canon_flag, K=300):
    os.environ['CANON'] = '1' if canon_flag else '0'
    pq = segments_to_plucker(q1, q2); pr = segments_to_plucker(r1, r2)
    std = float(pq[:, :3].std()) + 1e-6
    nrm = lambda x: np.concatenate([x[:, :3] / std, x[:, 3:]], 1).astype(np.float32)
    with torch.no_grad():
        prob, _, _ = model(torch.from_numpy(nrm(pr)[None]).to(dev), torch.from_numpy(nrm(pq)[None]).to(dev))
    pt = prob[0]; k = min(K, pt.numel()); _, f = torch.topk(pt.flatten(), k)
    ir = (f // pt.size(-1)).cpu().numpy(); iq = (f % pt.size(-1)).cpu().numpy()
    return {(int(a), int(b)) for a, b in zip(iq, ir)}

B = 'third_party/ScalePluckerNet/output'
MODELS = [('shipped(random-flip)', load(f'{B}/synthetic_v6/synthetic_v6/snap_ep8.pth', False, False), False),
          ('v15_canon(hemisphere)', load(f'{B}/synthetic_v15/v15_canon/snap_final.pth', True, False), True),
          ('v16(sign-invariant)', load(f'{B}/synthetic_v15/v16_signinv/snap_ep15.pth', False, True), False)]

files = [f for f in sorted(glob.glob('test_data/7scenes/gt_corr/*.npz'))
         if f.split('/')[-1].replace('.npz', '') not in ('stairs_seq05', 'stairs_seq06')]
hit = {n: {'cons': [0, 0], 'seam': [0, 0]} for n, _, _ in MODELS}   # [recovered, total]
nseam = ntot = 0
for f in files:
    z = np.load(f); corr = z['corr']; R = z['R_gt'].astype(float)
    if len(corr) < 40: continue
    cdq = canon(dirs(z['q1'], z['q2'])); cdr = canon(dirs(z['r1'], z['r2']))
    iq, ir = corr[:, 0], corr[:, 1]
    dot = np.einsum('ij,ij->i', (R @ cdq[iq].T).T, cdr[ir])
    seam = dot < 0                                        # per GT pair
    nseam += int(seam.sum()); ntot += len(corr)
    for name, m, cf in MODELS:
        pred = topk_set(m, z['q1'], z['q2'], z['r1'], z['r2'], cf)
        for k, (a, b) in enumerate(corr):
            grp = 'seam' if seam[k] else 'cons'
            hit[name][grp][1] += 1
            hit[name][grp][0] += int((int(a), int(b)) in pred)

print(f"Seam fraction of GT corr at natural rotation: {nseam/ntot*100:.1f}%  (n={ntot})")
print(f"\n{'model':24} {'recall CONSISTENT':>18} {'recall SEAM':>13} {'seam/cons ratio':>16}")
for n, _, _ in MODELS:
    rc = hit[n]['cons'][0] / max(hit[n]['cons'][1], 1) * 100
    rs = hit[n]['seam'][0] / max(hit[n]['seam'][1], 1) * 100
    print(f"{n:24} {rc:>17.1f}% {rs:>12.1f}% {rs/max(rc,1e-9):>16.2f}")
print("\nIf hemisphere is the problem: canon's seam/cons ratio << 1; sign-inv & random-flip near 1.")
