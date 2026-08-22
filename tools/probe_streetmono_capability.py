"""Capability probe: can the matcher IDENTIFY the mono_best relationship at all?
Generate held-out SYNTHETIC street_mono pairs (perfect GT matches), run each checkpoint,
measure P@200. v25 = never trained on street_mono (baseline); v26 = fine-tuned on it.
If v26 >> v25 -> the model CAN learn the relationship (real failure = sim-real gap).
If both ~0 -> architecture/normalization barrier, not a data problem.
Usage: probe_streetmono_capability.py <ckpt1> [ckpt2] ...
"""
import os, sys
os.environ['MONO'] = '1'      # activate street_mono scenario in the generator
sys.path.insert(0, 'tools'); sys.path.insert(0, 'third_party/ScalePluckerNet')
import numpy as np, torch
np.random.seed(7)
import generate_synthetic as G
from eval_registration_gt import load_network
# force scenario = street_mono, generate N held-out pairs
_orig = np.random.choice
def _force(a, *args, **k):
    try:
        if hasattr(a, '__len__') and 'street_mono' in list(a): return 'street_mono'
    except Exception: pass
    return _orig(a, *args, **k)
np.random.choice = _force
PAIRS = []
for _ in range(150):
    d = G._generate_pair()
    if d['matches'].shape[1] < 5: continue
    PAIRS.append((d['plucker1'].astype(np.float32), d['plucker2'].astype(np.float32), d['matches']))
np.random.choice = _orig
print(f"generated {len(PAIRS)} synthetic street_mono pairs (GT-matched)")
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def p_at_200(model):
    P = []
    for p_r, p_q, m in PAIRS:
        std2 = float(p_q[:, :3].std()) + 1e-6
        nrm = lambda x: np.concatenate([x[:, :3]/std2, x[:, 3:]], 1).astype(np.float32)
        with torch.no_grad():
            pr, _, _ = model(torch.from_numpy(nrm(p_r)[None]).to(dev),
                             torch.from_numpy(nrm(p_q)[None]).to(dev))
        pt = pr[0]; k = min(200, pt.numel())
        _, flat = torch.topk(pt.flatten(), k=k)
        ir = (flat // pt.size(-1)).cpu().numpy(); iq = (flat % pt.size(-1)).cpu().numpy()
        gt = set(zip(m[0].tolist(), m[1].tolist()))          # (ref_idx, qry_idx)
        hits = sum((int(a), int(b)) in gt for a, b in zip(ir, iq))
        P.append(100.0*hits/k)
    return np.array(P)
print(f"\n{'checkpoint':<45}{'synthetic street_mono P@200':>28}")
for ck in sys.argv[1:]:
    m = load_network(ck, dev)
    P = p_at_200(m)
    print(f"{ck.split('/')[-2]+'/'+ck.split('/')[-1]:<45}  mean {P.mean():5.1f}%  median {np.median(P):5.1f}%  (max {P.max():.0f}%)")
