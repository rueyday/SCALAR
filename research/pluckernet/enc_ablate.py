#!/usr/bin/env python3
"""Lean ablation harness for the SHIPPED encoder (main lib/model.py, ordinal_r5q: 5 shells + rotary + |q|/max; 2026-12-04).
Replaces spn_variants.py for new arms: patches only conv_in_ordinal in memory (lib/model.py is never edited), defaults = shipped.
    ENC_K=k              harmonics per angle (shipped 8)
    ENC_POOL=mean|max|meanmax   per-shell pooling of cos / sin 2k theta over the shell's pairs (shipped mean)
    ENC_PAIRS=n          number of self/cross attention PAIRS in the GNN (shipped 6 = 12 layers; 2026-12-06 depth study)
    train:  ENC_...=... python research/pluckernet/enc_ablate.py train <train.py args>
    eval:   ENC_...=... python research/pluckernet/enc_ablate.py eval <eval_sem3d.py args>
Inputs = 2 * 3 * K * shells * (2 if meanmax else 1) + 1.  Max over a shell is exactly invariant too (a max of invariant values)."""
import os
import runpy
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
SPN = H.parents[1] / 'third_party/ScalePluckerNet'


def patch():
    import torch
    import torch.nn.functional as F
    import lib.model as Mo
    C = Mo.conv_in_ordinal
    C.K = int(os.environ.get('ENC_K', C.K))
    pool = os.environ.get('ENC_POOL', 'mean')
    assert pool in ('mean', 'max', 'meanmax'), pool
    mult = 2 if pool == 'meanmax' else 1

    def __init__(self, out_channel):
        torch.nn.Module.__init__(self)
        self.mlp_node = Mo.MLP([2 * 3 * self.K * len(self.NUMS) * mult + 1, self.HIDDEN, self.HIDDEN, out_channel])

    def reduce(t):
        if pool == 'mean':
            return [t.mean(-1)]
        if pool == 'max':
            return [t.amax(-1)]
        return [t.mean(-1), t.amax(-1)]

    def _features(self, raw):                    # = main's _features with the pooling switch
        d, q = Mo.line_offsets(raw)
        B, _, N = q.shape
        qT = q.transpose(1, 2)
        order = torch.cdist(qT, qT).argsort(dim=-1)[..., 1:]
        base = torch.arange(B, device=q.device).view(-1, 1, 1) * N
        dF, qF = d.transpose(1, 2).reshape(B * N, 3), qT.reshape(B * N, 3)
        di, qi = dF.view(B, N, 1, 3), qF.view(B, N, 1, 3)
        feats = []
        for lo, hi in self._shells(N):
            flat = (order[..., lo - 1:hi] + base).reshape(-1)
            dj, qj = dF[flat].view(B, N, -1, 3), qF[flat].view(B, N, -1, 3)
            u = F.normalize(qj - qi, dim=-1)
            c = torch.stack([(di * dj).sum(-1), (di * u).sum(-1), (dj * u).sum(-1)], 1)
            a = (c * c).clamp(0, 1)
            x = 2 * a - 1
            s2 = 2 * (a * (1 - a)).clamp_min(0).sqrt()
            t0, t1 = torch.ones_like(x), x                          # Chebyshev, as main (compile-safe)
            u0, u1 = torch.ones_like(x), 2 * x
            for _ in range(self.K):
                feats += reduce(t1) + reduce(s2 * u0)
                t0, t1 = t1, 2 * x * t1 - t0
                u0, u1 = u1, 2 * x * u1 - u0
        r = q.norm(dim=1)
        feats.append((r / r.max(-1, keepdim=True).values.clamp_min(1e-30)).unsqueeze(1))
        return torch.cat(feats, 1)

    C.__init__ = __init__
    C._features = _features
    Mo.LAYERS = ['self', 'cross'] * int(os.environ.get('ENC_PAIRS', len(Mo.LAYERS) // 2))
    print(f'enc_ablate: K {C.K}, pool {pool}, shells {C.NUMS}, inputs {2 * 3 * C.K * len(C.NUMS) * mult + 1}, GNN layers {len(Mo.LAYERS)}', flush=True)


if __name__ == '__main__':
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == 'train':
        sys.path.insert(0, str(SPN)); os.chdir(SPN)
        patch()
        sys.argv = ['train.py'] + rest
        runpy.run_path(str(SPN / 'train.py'), run_name='__main__')
    else:
        sys.path.insert(0, str(H))
        import eval_sem3d  # noqa: E402  (puts our lib on the path)
        patch()
        sys.argv = ['eval_sem3d.py'] + rest
        eval_sem3d.main()
