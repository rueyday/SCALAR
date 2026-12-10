#!/usr/bin/env python3
"""Encoder / attention variants of the shipped ScalePluckerNet, patched in memory (lib/model.py untouched).  Ruey 2026-12-04:
"use 0.5 overlaps, and try the rope encoder instead" -> both readings, as env switches:
  SPN_OVERLAP=f   overlapping rank shells (shell_overlap.py): shell k also takes round(f w) ranks of each neighbouring shell.
  SPN_ROTARY=1    encoder features = full rotary pairs per shell: means of cos 2k theta AND sin 2k theta, k = 1..8, for the 3 angles
                  (theta = arccos |cos| in [0, 90 deg], so sin 2k theta = sin 2theta U_{k-1}(cos 2theta) is sign-safe): 384 inputs (192).
  SPN_RANKFEAT=raw|shell   rank-weighted angle features (Ruey 2026-12-04: give the encoder the neighbour's rank): per shell, next to the
                  means of cos 2k theta, the means of cos 2k theta x w with w = log(rank) (raw, rank 1..N, grows with map size) or
                  w = position within the shell, (rank - lo) / (hi - lo) in [0, 1]: 384 inputs.  (Mean rank alone is identical for every
                  line of a map, so the rank only carries information through such a product.)
  SPN_SOFT=1      SOFT shells (Ruey 2026-12-04, after SHOT's interpolation between bins): shell k is centred at mu_k = mean of log(lo), log(hi)
                  of the shipped shell; a neighbour at rank r (t = log r) gives shell k the triangular weight that is 1 at mu_k and 0 at
                  mu_{k-1}, mu_{k+1} (first / last shell: 1 below / above its centre), so the weights of every rank sum to 1.  Shell feature
                  = weighted mean.  Replaces SPN_OVERLAP; 192 inputs, no parameters.
  NOTE 2026-12-04: main lib/model.py is now ordinal_r5q (5 shells + rotary + |q|/max), so class defaults (NUMS = 5 shells) changed:
  pass SPN_NUMS=1,4,16,64,128,256,384,512 to reproduce the 8-shell arms run before that date.
  SPN_K=k         Fourier harmonics per angle (shipped 8).   SPN_NUMS=a,b,...   shell rank edges out of the last one (shipped 1,4,16,64,128,256,384,512).
  Extra features on the rotary path (SPN_ROTARY=1; Ruey 2026-12-04, "on top of the stack"):
  SPN_QMAG=raw|norm|max|p95   per line |q_i| (foot-point distance from the map's LS centre): raw (scale absorbed by training, like PlueckerNet) or
                  divided by the map's RMS |q| (= a bias-free layer + normalisation over the map's lines; exactly invariant), by its max |q|
                  (the farthest line) or its 95th percentile (robust).  +1 input.
                  maxpe: |q|/max plus its Fourier encoding cos/sin(k pi x), k = 1..SPN_QF (default 8; NeRF-style positional encoding of
                  the scalar so the MLP sees it at several resolutions).  +1 + 2 QF inputs.
  SPN_QVEC=1      per line the full foot point q_i (3 coordinates, ROTATES with the map: a diagnostic of how much Semantic3D's bounded
                  rotations reward absolute orientation, not a method candidate).  +3 inputs.
  SPN_CLOSE=1     per pair the closest-approach ratio rho = |dq . n| / |dq| in [0,1] (n = unit(d_i x d_j); parallel lines: the part of dq
                  perpendicular to d_i), dq = q_j - q_i: exactly invariant, no centre position, no scale.  Per shell means of T_k(2 rho - 1),
                  k = 1..K.  +K x shells inputs.
  SPN_DENS=1      per line the density profile log(median |dq| of shell k+1 / median of shell k): exactly invariant.  +(shells - 1) inputs.
  SPN_ROPE=1      RoPE in the SELF-attention layers: line position = log of its foot-point distance r_i from the map's LS centre;
                  rotating q/k per head-dim pair by omega_m log r makes the score depend on log(r_i / r_j) only = exactly
                  Sim(3)-invariant (ratio).  Not in cross-attention (the unknown scale would offset log r between maps).
                  16 fixed frequencies omega = geomspace(0.25, 16); no parameters.
Exactly Sim(3)- and sign-invariant in every combination.
    train:  SPN_...=... python research/pluckernet/spn_variants.py train <train.py args>
    eval:   SPN_...=... python research/pluckernet/spn_variants.py eval <eval_sem3d.py args>"""
import math
import os
import runpy
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
SPN = H.parents[1] / 'third_party/ScalePluckerNet'


def _env(k, d='0'):
    return os.environ.get(k, d)


def patch():
    import torch
    import torch.nn.functional as F
    import lib.model as Mo
    sys.path.insert(0, str(H))
    from shell_overlap import overlap_shells

    f, rot, rope = float(_env('SPN_OVERLAP')), _env('SPN_ROTARY') == '1', _env('SPN_ROPE') == '1'
    rk = _env('SPN_RANKFEAT', '')
    soft = _env('SPN_SOFT') == '1'
    assert not (soft and (f > 0 or rk)), 'SPN_SOFT replaces SPN_OVERLAP; with SPN_RANKFEAT not implemented'   # + SPN_ROTARY allowed

    # SPN_ROTARY + SPN_RANKFEAT (Ruey 2026-12-04: rank on top of rotary): per shell cos, sin, cos x w, sin x w -> 768 inputs
    C = Mo.conv_in_ordinal
    if _env('SPN_K', ''):
        C.K = int(_env('SPN_K'))
    if _env('SPN_NUMS', ''):
        C.NUMS = tuple(int(v) for v in _env('SPN_NUMS').split(',')); C.DEN = C.NUMS[-1]

    if f > 0:
        orig = C._shells

        def _shells(N):
            return overlap_shells(orig(N), max(int(N) - 1, 1), f)
        C._shells = staticmethod(torch._dynamo.disable(_shells))

    qmag, qvec, close, dens = _env('SPN_QMAG', ''), _env('SPN_QVEC') == '1', _env('SPN_CLOSE') == '1', _env('SPN_DENS') == '1'
    assert rot or not (qmag or qvec or close or dens), 'SPN_QMAG/QVEC/CLOSE/DENS live on the rotary path (SPN_ROTARY=1)'
    assert not (soft and (qmag or qvec or close or dens)), 'extras not implemented for soft shells'

    QF = int(_env('SPN_QF', '8'))                                     # maxpe: Fourier frequencies of |q|/max

    def n_extra(K, S):
        return ((1 + 2 * QF) if qmag == 'maxpe' else 1 if qmag else 0) + (3 if qvec else 0) + (K * S if close else 0) + (S - 1 if dens else 0)

    if rot:
        init0 = C.__init__

        def __init__(self, out_channel):
            init0(self, out_channel)
            self.mlp_node = Mo.MLP([(4 if rk else 2) * 3 * self.K * len(self.NUMS) + n_extra(self.K, len(self.NUMS)),
                                    self.HIDDEN, self.HIDDEN, out_channel])
        C.__init__ = __init__

        def _features(self, raw):
            d, q = Mo.line_offsets(raw)
            B, _, N = q.shape
            qT = q.transpose(1, 2)
            order = torch.cdist(qT, qT).argsort(dim=-1)[..., 1:]
            base = torch.arange(B, device=q.device).view(-1, 1, 1) * N
            dF, qF = d.transpose(1, 2).reshape(B * N, 3), qT.reshape(B * N, 3)
            di, qi = dF.view(B, N, 1, 3), qF.view(B, N, 1, 3)
            feats, meds = [], []
            for lo, hi in self._shells(N):
                flat = (order[..., lo - 1:hi] + base).reshape(-1)
                dj, qj = dF[flat].view(B, N, -1, 3), qF[flat].view(B, N, -1, 3)
                dq = qj - qi
                u = F.normalize(dq, dim=-1)
                c = torch.stack([(di * dj).sum(-1), (di * u).sum(-1), (dj * u).sum(-1)], 1)   # (B,3,N,w)
                if close:
                    cr = torch.cross(di.expand_as(dj), dj, dim=-1); crn = cr.norm(dim=-1, keepdim=True)
                    perp = dq - (dq * di).sum(-1, keepdim=True) * di                       # parallel case
                    h = torch.where(crn[..., 0] > 1e-6, ((dq * cr).sum(-1) / crn[..., 0].clamp_min(1e-6)).abs(), perp.norm(dim=-1))
                    rho = (h / dq.norm(dim=-1).clamp_min(1e-30)).clamp(0, 1)
                    xr = 2 * rho - 1; r0, r1 = torch.ones_like(xr), xr
                    for _ in range(self.K):
                        feats.append(r1.mean(-1).unsqueeze(1)); r0, r1 = r1, 2 * xr * r1 - r0
                if dens:
                    meds.append(dq.norm(dim=-1).median(dim=-1).values)                     # (B,N)
                if rk:
                    rank = torch.arange(lo, hi + 1, device=q.device, dtype=c.dtype)
                    wr = rank.log() if rk == 'raw' else (rank - lo) / max(hi - lo, 1)
                a = (c * c).clamp(0, 1)
                x = (2 * a - 1)                                       # cos 2 theta
                s2 = 2 * (a * (1 - a)).clamp_min(0).sqrt()            # sin 2 theta >= 0, theta = arccos|c|
                t0, t1 = torch.ones_like(x), x                        # T_k
                u0, u1 = torch.ones_like(x), 2 * x                    # U_{k-1}: U_0, U_1
                for _ in range(self.K):
                    feats.append(t1.mean(-1)); feats.append((s2 * u0).mean(-1))
                    if rk:
                        feats.append((t1 * wr).mean(-1)); feats.append((s2 * u0 * wr).mean(-1))
                    t0, t1 = t1, 2 * x * t1 - t0
                    u0, u1 = u1, 2 * x * u1 - u0
            if dens:
                for a_, b_ in zip(meds[:-1], meds[1:]):
                    feats.append((b_.clamp_min(1e-30) / a_.clamp_min(1e-30)).clamp(1e-6, 1e6).log().unsqueeze(1))
            if qmag or qvec:
                r = q.norm(dim=1)                                                          # (B,N)
                if qmag == 'raw':
                    feats.append(r.unsqueeze(1))
                elif qmag == 'norm':
                    feats.append((r / r.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)).unsqueeze(1))
                elif qmag == 'max':                                                        # / the map's farthest line (Ruey)
                    feats.append((r / r.max(-1, keepdim=True).values.clamp_min(1e-30)).unsqueeze(1))
                elif qmag == 'maxpe':                                                      # |q|/max + its Fourier encoding (Ruey)
                    x = (r / r.max(-1, keepdim=True).values.clamp_min(1e-30)).unsqueeze(1)   # (B,1,N) in [0,1]
                    w = math.pi * torch.arange(1, QF + 1, device=r.device, dtype=r.dtype).view(1, QF, 1)
                    feats += [x, torch.cos(w * x), torch.sin(w * x)]
                elif qmag == 'p95':                                                        # / robust farthest (95th percentile)
                    rs = r.sort(dim=-1).values; k95 = min(int(round(0.95 * (r.shape[-1] - 1))), r.shape[-1] - 1)   # torch.quantile does not compile
                    feats.append((r / rs[..., k95:k95 + 1].clamp_min(1e-30)).unsqueeze(1))
                if qvec:
                    feats.append(q)
            return torch.cat(feats, 1)                                # (B,384[+extras],N)
        C._features = _features

    if rk and not rot:
        init1 = C.__init__

        def __init__(self, out_channel):
            init1(self, out_channel)
            self.mlp_node = Mo.MLP([2 * 3 * self.K * len(self.NUMS), self.HIDDEN, self.HIDDEN, out_channel])
        C.__init__ = __init__

        def _features(self, raw):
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
                c1, c2, c3 = (di * dj).sum(-1), (di * u).sum(-1), (dj * u).sum(-1)
                x = (2 * torch.stack([c1 ** 2, c2 ** 2, c3 ** 2], 1) - 1).clamp(-1, 1)      # (B,3,N,w)
                rank = torch.arange(lo, hi + 1, device=q.device, dtype=x.dtype)          # ranks of this shell's slots
                w = rank.log() if rk == 'raw' else (rank - lo) / max(hi - lo, 1)
                t0, t1 = torch.ones_like(x), x
                for _ in range(self.K):
                    feats.append(t1.mean(-1)); feats.append((t1 * w).mean(-1))
                    t0, t1 = t1, 2 * x * t1 - t0
            return torch.cat(feats, 1)
        C._features = _features

    if soft:
        orig_sh = C._shells

        @torch._dynamo.disable
        def soft_shells(N):
            """[(L, U, weights over ranks L..U)] per shell, partition of unity in log-rank."""
            M = max(int(N) - 1, 1)
            base = orig_sh(N)
            mu = [0.5 * (math.log(lo) + math.log(hi)) for lo, hi in base]
            out = []
            for k, (lo, hi) in enumerate(base):
                L = 1 if k == 0 else max(1, int(math.floor(math.exp(mu[k - 1]))))
                U = M if k == len(base) - 1 else min(M, int(math.ceil(math.exp(mu[k + 1]))))
                t = torch.arange(L, U + 1, dtype=torch.float32).log()
                w = torch.ones_like(t)
                if k > 0:
                    dl = mu[k] - mu[k - 1]
                    w = torch.where(t < mu[k], ((t - mu[k - 1]) / dl).clamp(0, 1) if dl > 1e-9 else torch.ones_like(t), w)
                if k < len(base) - 1:
                    dr = mu[k + 1] - mu[k]
                    w = torch.where(t > mu[k], ((mu[k + 1] - t) / dr).clamp(0, 1) if dr > 1e-9 else torch.ones_like(t), w)
                if float(w.sum()) <= 0:                                   # degenerate tiny map: the hard shell
                    L, U = lo, hi; w = torch.ones(hi - lo + 1)
                out.append((L, U, w))
            return out

        def _features(self, raw):
            d, q = Mo.line_offsets(raw)
            B, _, N = q.shape
            qT = q.transpose(1, 2)
            order = torch.cdist(qT, qT).argsort(dim=-1)[..., 1:]
            base = torch.arange(B, device=q.device).view(-1, 1, 1) * N
            dF, qF = d.transpose(1, 2).reshape(B * N, 3), qT.reshape(B * N, 3)
            di, qi = dF.view(B, N, 1, 3), qF.view(B, N, 1, 3)
            feats = []
            for L, U, w in soft_shells(N):
                w = w.to(q.device, q.dtype); w = w / w.sum()
                flat = (order[..., L - 1:U] + base).reshape(-1)
                dj, qj = dF[flat].view(B, N, -1, 3), qF[flat].view(B, N, -1, 3)
                u = F.normalize(qj - qi, dim=-1)
                c1, c2, c3 = (di * dj).sum(-1), (di * u).sum(-1), (dj * u).sum(-1)
                a2 = torch.stack([c1 ** 2, c2 ** 2, c3 ** 2], 1).clamp(0, 1)
                x = (2 * a2 - 1)
                s2 = 2 * (a2 * (1 - a2)).clamp_min(0).sqrt()               # sin 2 theta (rotary, SPN_ROTARY=1)
                t0, t1 = torch.ones_like(x), x
                u0, u1 = torch.ones_like(x), 2 * x
                for _ in range(self.K):
                    feats.append((t1 * w).sum(-1))
                    if rot:
                        feats.append((s2 * u0 * w).sum(-1))
                    t0, t1 = t1, 2 * x * t1 - t0
                    u0, u1 = u1, 2 * x * u1 - u0
            return torch.cat(feats, 1)
        C._features = _features
        C.soft_shells = staticmethod(soft_shells)

    if rope:
        OMEGA = torch.logspace(torch.log10(torch.tensor(0.25)), torch.log10(torch.tensor(16.0)), 16)

        def positions(raw):
            with torch.autocast('cuda', enabled=False):
                _, q = Mo.line_offsets(raw.float())
                r = q.norm(dim=1)                                     # (B,N)
                r = torch.maximum(r, 1e-3 * r.median(dim=-1, keepdim=True).values.clamp_min(1e-30))
                return r.log()

        def rope_rot(t, pos):                                         # t (B, dim, H, N); pos (B, N)
            dim = t.shape[1]; half = dim // 2
            ang = pos[:, None, :] * OMEGA.to(pos.device)[:half, None]  # (B, half, N)
            cs, sn = ang.cos()[:, :, None, :].to(t.dtype), ang.sin()[:, :, None, :].to(t.dtype)
            a, b = t[:, :half], t[:, half:]
            return torch.cat([a * cs - b * sn, a * sn + b * cs], 1)

        def rope_layer(layer, x, pos):
            mha = layer.attn
            B = x.size(0)
            qq, kk, vv = [l(x).view(B, mha.dim, mha.num_heads, -1) for l in mha.proj]
            y = Mo.attention(rope_rot(qq, pos), rope_rot(kk, pos), vv)
            y = mha.merge(y.reshape(B, mha.dim * mha.num_heads, -1))
            return layer.mlp(torch.cat([x, y], dim=1))

        def gnn_forward(self, desc0, desc1, pos0=None, pos1=None):
            for layer, name in zip(self.layers, self.names):
                if name == 'cross':
                    desc0, desc1 = desc0 + layer(desc0, desc1), desc1 + layer(desc1, desc0)
                else:
                    desc0, desc1 = desc0 + rope_layer(layer, desc0, pos0), desc1 + rope_layer(layer, desc1, pos1)
            N0, N1 = desc0.size(-1), desc1.size(-1)
            g0 = torch.cat([desc0.mean(-1, keepdim=True), desc0.max(-1, keepdim=True).values], dim=1)
            g1 = torch.cat([desc1.mean(-1, keepdim=True), desc1.max(-1, keepdim=True).values], dim=1)
            desc0_reg = self.mlp(torch.cat([desc0, g1.expand(-1, -1, N0)], dim=1))
            desc1_reg = self.mlp(torch.cat([desc1, g0.expand(-1, -1, N1)], dim=1))
            return desc0, desc1, desc0_reg, desc1_reg
        Mo.SpatialAttentionalGNN.forward = gnn_forward

        def fe_forward(self, x, y):
            desc0, desc1, x_prob, y_prob = self.gnn(self.conv_in(x), self.conv_in(y), positions(x), positions(y))
            return (self.final_proj(desc0), self.final_proj(desc1),
                    self.regress(x_prob).softmax(dim=-1), self.regress(y_prob).softmax(dim=-1))
        Mo.FeatureExtractorGraph.forward = fe_forward

    print(f'spn variant: overlap {f}, rotary features {rot}, rank features {rk or None}, soft shells {soft}, K {C.K}, shells {C.NUMS}, qmag {qmag or None}, qvec {qvec}, close {close}, dens {dens}, RoPE self-attention {rope}', flush=True)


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
