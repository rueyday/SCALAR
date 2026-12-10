#!/usr/bin/env python3
"""Why does PlueckerNet survive scale-UP but not scale-DOWN?  Measured inside its input encoder (conv_in_seq_direction_moment_knn):
two branches, x[:, :3] = moments m (their variable says 'direction'; the data is [m; d]) and x[:, 3:] = directions d, each with its
OWN 3D kNN graph, a 1x1 conv + mean over the k neighbours, then MLP (Conv1d + GroupNorm(4) + GELU).  Cloud scaled by s -> m * s.
Per scale, on Semantic3D valid pairs (cloud 2, the model's own input transform):
  knn      moment-branch neighbour sets identical to s = 1 (fraction)
  signal   in the moment branch's first GroupNorm input, share of variance that varies across lines (vs per-channel constants
           = the biases, which GroupNorm(4) cannot remove because they differ between channels of one group)
  corr_gn  correlation of that GroupNorm OUTPUT with the s = 1 output
  corr_mb  correlation of the moment-branch output (x_moment) with s = 1;  corr_out: the whole encoder output
    python research/pluckernet/scale_mechanism.py [ckpt tag=path[:centre] ...]"""
import sys
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'third_party/PlueckerNet/evaluation'))
import pn_model  # noqa: E402
import pickle  # noqa: E402

SCALES = [100, 10, 1, 0.5, 0.1, 0.03, 0.01, 0.001]


def centre(P):
    m, d = P[:, :3], P[:, 3:] / np.linalg.norm(P[:, 3:], axis=1, keepdims=True)
    p0 = np.cross(d, m); A = len(P) * np.eye(3) - d.T @ d
    c = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(3), p0.sum(0))
    return np.c_[np.cross(p0 - c, d), d]


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def probe(net, P):
    enc = net.feature_extractor.conv_in if hasattr(net, 'feature_extractor') else None
    if enc is None:
        enc = [m for m in net.modules() if type(m).__name__ == 'conv_in_seq_direction_moment_knn'][0]
    import model.model_plucker as MP
    x = torch.from_numpy(P.T[None].astype(np.float32))
    out = {}
    with torch.no_grad():
        xm = x[:, :3, :]
        idx = MP.knn(xm, k=min(10, xm.shape[-1]))
        h0 = enc.conv_direction(MP.get_graph_feature(xm)).mean(-1)            # moment branch (their name)
        lin = enc.mlp_direction[0](h0)                                         # Conv1d before the first GroupNorm
        gn = enc.mlp_direction[1](lin)
        mb = enc.mlp_direction(h0)
        full = enc(x)
    L = lin[0].numpy()                                                         # (C, N)
    var_tot = L.var(axis=1).sum() + ((L.mean(1) - L.mean()) ** 2).sum()        # GN group stats mix both
    out.update(idx=idx[0].numpy(), lin=L, gn=gn[0].numpy(), mb=mb[0].numpy(), full=full[0].numpy(),
               signal=float(L.var(axis=1).sum() / var_tot))
    return out


def main():
    specs = sys.argv[1:] or [
        'released=third_party/PlueckerNet/output/semantic3D/preTrained/best_val_checkpoint.pth',
        'centred_s1=third_party/PlueckerNet/output/semantic3D/pn_sem3d_se3_centre_r15_largest/best_val_checkpoint.pth:centre',
        'centred_s05to10=third_party/PlueckerNet/output/semantic3D/pn_sem3d_se3_centre_r15_s05to10/best_val_checkpoint.pth:centre']
    D = R / 'third_party/PlueckerNet/dataset/semantic3D_valid'
    p2 = pickle.load(open(D / 'plucker2.pkl', 'rb'), encoding='latin1')
    pairs = [i for i in range(len(p2)) if 30 <= len(p2[i]) <= 3000][:40]
    for spec in specs:
        tag, path = spec.split('=', 1)
        cen = path.endswith(':centre'); path = path[:-7] if cen else path
        net = pn_model.load(str(R / path), torch.device('cpu')).eval()
        rows = {s: [] for s in SCALES}
        for i in pairs:
            P = p2[i].astype(np.float64)
            P = pn_model.canon(centre(P) if cen else P)
            ref = probe(net, P)
            for s in SCALES:
                Q = P.copy(); Q[:, :3] *= s
                o = probe(net, Q)
                rows[s].append([np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(o['idx'], ref['idx'])]),
                                o['signal'], corr(o['gn'], ref['gn']), corr(o['mb'], ref['mb']), corr(o['full'], ref['full']),
                                float(np.median(np.abs(Q[:, :3]).max(1)))])
        print(f'\n{tag} ({"centred" if cen else "stored origin"}; {len(pairs)} valid maps, cloud 2)')
        print('   scale  |m| med   knn same  signal share  corr GN-out  corr moment-branch  corr encoder-out')
        for s in SCALES:
            A = np.array(rows[s]).mean(0)
            print(f'  {s:6g}  {A[5]:7.3f}   {A[0]:6.3f}     {A[1]:6.3f}       {A[2]:6.3f}        {A[3]:6.3f}            {A[4]:6.3f}')


if __name__ == '__main__':
    main()
