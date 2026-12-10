#!/usr/bin/env python3
"""Shipped lean encoder with the neighbour ORDER by affine-Grassmannian distance instead of foot-point distance (Ruey 2026-12-03:
"can we order by affine grassmannian again ... without introducing additional parameter").  Same LS centre c, same foot points q,
same 192 features (u = unit(q_j - q_i)), same weights: only `order` changes, so any ordinal_f8 checkpoint loads unchanged.
Line i -> 2D subspace of R^4 spanned by e1 = (d_i, 0), e2 = (q_i / sigma, 1) / n_i, n_i = sqrt(|q_i|^2/sigma^2 + 1) (q_i is
perpendicular to d_i, so the basis is orthonormal); chordal Graff distance^2 = 4 - 2 ||E_i^T E_j||_F^2, sign-invariant.
sigma (no learned parameter) = GRAFF_SIGMA: rms (default) = the map's RMS foot radius |q|; median = its median.
Exactly Sim(3)- and sign-invariant.  patch() swaps lib.model.conv_in_ordinal._features in place (main code untouched)."""
import os
import torch
import torch.nn.functional as F


def graff_order(d, q, mode=None):
    mode = mode or os.environ.get('GRAFF_SIGMA', 'rms')
    r = q.norm(dim=1)                                                     # (B,N)
    sig = (r.pow(2).mean(-1, keepdim=True).sqrt() if mode == 'rms' else r.median(-1, keepdim=True).values).clamp_min(1e-12)
    qs = q / sig.unsqueeze(1)                                              # (B,3,N) dimensionless
    n = (qs.pow(2).sum(1) + 1).sqrt()                                      # (B,N)
    dT, qT = d.transpose(1, 2), qs.transpose(1, 2)
    m11 = dT @ d                                                           # d_i.d_j
    m12 = (dT @ qs) / n.unsqueeze(1)                                       # d_i . q_j/n_j
    m21 = (qT @ d) / n.unsqueeze(2)                                        # q_i/n_i . d_j
    m22 = (qT @ qs + 1) / (n.unsqueeze(2) * n.unsqueeze(1))
    sim = m11 ** 2 + m12 ** 2 + m21 ** 2 + m22 ** 2                        # ||E_i^T E_j||_F^2 in [0, 2]
    return (-sim).argsort(dim=-1)[..., 1:]                                 # most similar first, self dropped


def patch():
    import lib.model as M
    from lib.model import line_offsets

    def _features(self, raw):
        d, q = line_offsets(raw)
        B, _, N = q.shape
        qT = q.transpose(1, 2)
        order = graff_order(d, q)
        base = torch.arange(B, device=q.device).view(-1, 1, 1) * N
        dF, qF = d.transpose(1, 2).reshape(B * N, 3), qT.reshape(B * N, 3)
        di, qi = dF.view(B, N, 1, 3), qF.view(B, N, 1, 3)
        feats = []
        for lo, hi in self._shells(N):
            flat = (order[..., lo - 1:hi] + base).reshape(-1)
            dj, qj = dF[flat].view(B, N, -1, 3), qF[flat].view(B, N, -1, 3)
            u = F.normalize(qj - qi, dim=-1)
            c1, c2, c3 = (di * dj).sum(-1), (di * u).sum(-1), (dj * u).sum(-1)
            x = (2 * torch.stack([c1 ** 2, c2 ** 2, c3 ** 2], 1) - 1).clamp(-1, 1)
            t0, t1 = torch.ones_like(x), x
            for _ in range(self.K):
                feats.append(t1.mean(-1))
                t0, t1 = t1, 2 * x * t1 - t0
        return torch.cat(feats, 1)
    M.conv_in_ordinal._features = _features
