#!/usr/bin/env python3
import sys, os, numpy as np, torch
sys.path.insert(0, 'ScalePluckerNet')
sys.path.insert(0, 'ScalePluckerNet/PlueckerNet')
from sim3.pair_generator import load_pool_from_db
from sim3.ransac_grassmannian import ransac_sim3
from lib.utils import load_model
from easydict import EasyDict as edict

CKPT = 'ScalePluckerNet/output/synthetic/synthetic-scratch/best_val_checkpoint.pth'
ROOT = 'test_data/replica'

device = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
cfg = edict(dict(
    model='KNNContextNormNet', net_depth=12, net_nchannel=128,
    GNN_layers=['self','cross']*6, net_gcnorm=True, net_batchnorm=True,
    net_topK=2000, net_lambda=0.1, net_maxiter=30, net_knn=10,
    in_channel=6, normalize_n_lines=200, normalize_n_inliers=60,
    gpu_inds=0, use_gpu=True,
))
model = load_model('PluckerNetKnn')(cfg).to(device)
state = torch.load(CKPT, weights_only=False, map_location=device)
model.load_state_dict(state.get('state_dict', state), strict=False)
model.eval()
print(f"Checkpoint: epoch {state.get('epoch','?')}  best_val={state.get('best_val','?'):.2f}%\n")

PAIRS = [
    ('office0',  'seq02_map.db',  'seq01_metric.db'),
    ('office1',  'seq02_map.db',  'seq01_metric.db'),
    ('room0',    'seq02_map.db',  'seq01_metric.db'),
    ('room0',    'seq02_mono.db', 'seq01_metric.db'),
    ('room0',    'seq03_map.db',  'seq01_metric.db'),
    ('room0',    'seq01_mono.db', 'full_metric.db'),
]

def norm_m(p):
    s = np.linalg.norm(p[:, :3], axis=1).mean() + 1e-6
    n = p.copy(); n[:, :3] /= s; return n

print(f"{'Pair':<38} {'mono':>5} {'met':>5} {'scale':>8} {'inliers':>8}")
print('-' * 68)

for scene, mono_f, met_f in PAIRS:
    p_mono = load_pool_from_db(f'{ROOT}/{scene}/{mono_f}')
    p_met  = load_pool_from_db(f'{ROOT}/{scene}/{met_f}')
    n1, n2 = len(p_mono), len(p_met)
    label  = f"{scene}/{mono_f}"

    if min(n1, n2) < 6:
        print(f"{label:<38} {n1:>5} {n2:>5}  -- too sparse --")
        sys.stdout.flush()
        continue

    s1 = p_mono[np.random.choice(n1, min(200, n1), replace=False)] if n1 > 200 else p_mono
    s2 = p_met [np.random.choice(n2, min(200, n2), replace=False)] if n2 > 200 else p_met

    t1 = torch.from_numpy(norm_m(s1)[None]).to(device)
    t2 = torch.from_numpy(norm_m(s2)[None]).to(device)
    with torch.no_grad():
        prob, _, _ = model(t1, t2)

    k = min(200, prob.shape[-1] * prob.shape[-2])
    _, tf = torch.topk(prob.flatten(start_dim=-2), k=k, dim=-1)
    i1 = (tf // prob.size(-1))[0].cpu().numpy()
    i2 = (tf  % prob.size(-1))[0].cpu().numpy()
    pl1, pl2 = s1[i1].T, s2[i2].T

    best_ic, best_s = -1, None
    for seed in range(20):
        R, t, s, _, ic = ransac_sim3(pl1, pl2, n_iter=2000, inlier_threshold=0.3, seed=seed)
        if ic > best_ic and s is not None and s > 0:
            best_ic, best_s = ic, s

    if best_s is not None:
        print(f"{label:<38} {n1:>5} {n2:>5} {best_s:>8.3f} {best_ic:>8d}")
    else:
        print(f"{label:<38} {n1:>5} {n2:>5}  -- RANSAC failed --")
    sys.stdout.flush()
