"""gralt_solver.py — the SHIPPED Grass 2-line Sim(3) solver, clean + optimized.

Pipeline (final 2026-08-18, v27):
  top-K matcher pairs -> 2-line samples -> SKEW observability gate 0.2
  (pre-solve) -> hemisphere-canon SVD init + joint (t,s) (alternation optional,
  iters=(0,0) shipped) -> init-projection-cost consistency filter 0.12 ->
  PROP G(2,4) scoring (single cutoff tau, linear falloff 1-theta/tau; tau=3
  indoor / 9 outdoor; --score ladder|hard retained as ablations) -> strict
  gate 4 -> Cauchy G(2,4) manifold refine.
  7S 21/37 @5 (s 4.0%, t 0.121m) @ 78 ms; mono_best 3/5 @ ~117 ms; sub 0/14.

This file is the source of truth for the pending lib/sim3_solver.py port; it
imports only lib primitives that survive the port (Sim3Solver, G(2,4) scoring,
refine). Importable with no side effects; `python gralt_solver.py <cache.pkl>`
runs the shipped eval.

Speed notes (v27 caches, CPU): the alternation dominates. Optimizations over
the experimental harness: (1) skew gate applied BEFORE solving (drops ~30-60%%
of samples at zero cost); (2) two-phase alternation — phase-1 iterations on
all survivors, prune samples whose (monotonically decreasing) cost cannot
plausibly reach the final gate, phase-2 only on the remainder; (3) tunable
totals. Shipped 'online' profile ~5x faster than the 100-iter reference at
equal benchmark accuracy.
"""
import sys

import numpy as np

sys.path.insert(0, 'third_party/ScalePluckerNet')
from lib.sim3_solver import (Sim3Solver, _maxabs_sign, _procrustes_batch,      # noqa: E402
                             _solve_ts_batch)
from g24_legacy import _g24_count_batch, _g24_cos_all, _refine_g24

# shipped defaults (v27 deep-tune, CLAUDE.md §3)
DEFAULTS = dict(topk=200, nsamp=4000, taus=(3.0,), refit_tau_deg=4.0,
                refine_rb_deg=1.0, skew_min=0.2, cost_max=0.12,
                iters=(0, 0), cost_phase1=1.5, seed=0)
# ONLINE profile (2026-08-18): benchmark accuracy is IDENTICAL from (100,0)
# down to (3,6) — and even (0,0): with the procrustes init, the skew gate +
# init-projection-cost filter + fine ladder + refine carry the accuracy; the
# alternation adds hypothesis polish, the sign-free neutral mode, and E2E
# differentiability, not benchmark points. (3,6) keeps a real polish margin at
# ~140-175 ms/pair CPU (7S 20/37 @5, monobest 3/5 — bit-identical to the
# 770 ms reference).


def _feet(d, m):
    """Foot points d x m — invariant to the Plucker sign [m;d] ~ [-m;-d]."""
    return np.cross(d, m)


def _alternate(dq, fq, dr, fr, R, t, s, n_iter, w=None):
    """Batched closed-form alternation on the Grassmann projection cost
    (derivation note). dq,fq,dr,fr: (NS,L,3). Optional per-line weights w
    (NS,L) enter Block 2 only (weighted centroids/covariance stay closed-form;
    Block-1 latents are per-line exact solves, weight-independent). Returns
    updated R,t,s and the per-sample converged cost."""
    if w is None:
        w = np.ones(dq.shape[:2])
    eta = 1.0 / np.sqrt(1.0 + (fr ** 2).sum(-1))            # (NS,L)
    y = eta[..., None] * fr
    for _ in range(n_iter):
        u = np.einsum('nij,nlj->nli', R, dq)
        q = s[:, None, None] * np.einsum('nij,nlj->nli', R, fq) + t[:, None, :]
        lam = (u * dr).sum(-1) / s[:, None]
        qp = q - u * (u * q).sum(-1, keepdims=True)
        yp = y - u * (u * y).sum(-1, keepdims=True)
        gam = ((qp * yp).sum(-1) + eta) / ((qp ** 2).sum(-1) + 1.0)
        alp = (u * (y - gam[..., None] * q)).sum(-1) / s[:, None]
        x_dir = dq * lam[..., None]
        x_aff = dq * alp[..., None] + gam[..., None] * fq
        wg = w * gam
        H = (wg * gam).sum(1)
        Hs = np.where(H < 1e-12, 1.0, H)
        mux = (wg[..., None] * x_aff).sum(1) / Hs[:, None]
        muy = (wg[..., None] * y).sum(1) / Hs[:, None]
        xa = x_aff - gam[..., None] * mux[:, None, :]
        ya = y - gam[..., None] * muy[:, None, :]
        M = np.einsum('nl,nli,nlj->nij', w, dr, x_dir) \
            + np.einsum('nl,nli,nlj->nij', w, ya, xa)
        U, S_, Vt = np.linalg.svd(M)
        det = np.linalg.det(U @ Vt)
        D = np.zeros_like(M); D[:, 0, 0] = D[:, 1, 1] = 1; D[:, 2, 2] = det
        Rn = U @ D @ Vt
        Sx = (w * (x_dir ** 2).sum(-1)).sum(1) + (w * (xa ** 2).sum(-1)).sum(1)
        sn = np.clip((S_[:, 0] + S_[:, 1] + det * S_[:, 2]) /
                     np.where(Sx < 1e-12, 1.0, Sx), 1e-3, 1e3)
        tn = muy - sn[:, None] * np.einsum('nij,nj->ni', Rn, mux)
        keep = ~((H < 1e-12) | (Sx < 1e-12) | ~np.isfinite(sn))
        R = np.where(keep[:, None, None], Rn, R)
        s = np.where(keep, sn, s)
        t = np.where(keep[:, None], tn, t)
    u = np.einsum('nij,nlj->nli', R, dq)
    q = s[:, None, None] * np.einsum('nij,nlj->nli', R, fq) + t[:, None, :]
    cdir = (1.0 - (u * dr).sum(-1) ** 2).sum(1)
    qp = q - u * (u * q).sum(-1, keepdims=True)
    yp = y - u * (u * y).sum(-1, keepdims=True)
    gam = ((qp * yp).sum(-1) + eta) / ((qp ** 2).sum(-1) + 1.0)
    caff = ((yp - gam[..., None] * qp) ** 2).sum((1, 2)) + ((eta - gam) ** 2).sum(1)
    return R, t, s, cdir + caff


def gralt2_hypotheses(plq, plr, T, iters=(15, 85), cost_phase1=0.6,
                      cost_max=0.12, skew_min=0.1, init2='hemi'):
    """2-line sign-invariant hypotheses with pre-solve skew gate and two-phase
    alternation. Returns (Rs, ts, ss) of surviving hypotheses only."""
    if skew_min > 0:                                 # observability gate FIRST
        ok = np.ones(len(T), bool)
        for pl in (plq, plr):
            a, b = pl[3:, T[:, 0]].T, pl[3:, T[:, 1]].T
            fa = _feet(a, pl[:3, T[:, 0]].T)
            fb = _feet(b, pl[:3, T[:, 1]].T)
            ok &= np.abs((np.cross(a, b) * (fb - fa)).sum(1)) > skew_min
        T = T[ok]
        if len(T) == 0:
            return (np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0))
    dq = np.stack([plq[3:, T[:, l]].T for l in range(2)], 1)
    dr = np.stack([plr[3:, T[:, l]].T for l in range(2)], 1)
    mq = np.stack([plq[:3, T[:, l]].T for l in range(2)], 1)
    mr = np.stack([plr[:3, T[:, l]].T for l in range(2)], 1)
    fq, fr = _feet(dq, mq), _feet(dr, mr)
    sgq, sgr = _maxabs_sign(dq), _maxabs_sign(dr)    # procrustes init
    dqc, mqc = dq * sgq[..., None], mq * sgq[..., None]
    drc, mrc = dr * sgr[..., None], mr * sgr[..., None]
    R = _procrustes_batch(dqc, drc)
    t, s = _solve_ts_batch(mqc, dqc, mrc, R)
    if init2 == '2sign':                             # BOTH line-2 signs as inits;
        dq2, mq2 = dqc.copy(), mqc.copy()            # downstream is sign-invariant,
        dq2[:, 1] *= -1; mq2[:, 1] *= -1             # so only the init differs
        Rb = _procrustes_batch(dq2, drc)
        tb, sb = _solve_ts_batch(mq2, dq2, mrc, Rb)
        R = np.concatenate([R, Rb]); t = np.concatenate([t, tb])
        s = np.concatenate([s, sb])
        dq, fq = np.tile(dq, (2, 1, 1)), np.tile(fq, (2, 1, 1))
        dr, fr = np.tile(dr, (2, 1, 1)), np.tile(fr, (2, 1, 1))
    s = np.clip(np.abs(s), 1e-3, 1e3)
    R, t, s, cost = _alternate(dq, fq, dr, fr, R, t, s, iters[0])
    if iters[1] > 0:                                 # phase-1 prune (monotone
        keep = np.isfinite(cost) & (cost < cost_phase1)   # descent => safe)
        R, t, s = R[keep], t[keep], s[keep]
        dq, fq, dr, fr = dq[keep], fq[keep], dr[keep], fr[keep]
        if len(R) == 0:
            return (np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0))
        R, t, s, cost = _alternate(dq, fq, dr, fr, R, t, s, iters[1])
    keep = np.isfinite(cost) & (s > 0.05) & (s < 20)
    if cost_max > 0:
        keep &= cost < cost_max
    return R[keep], t[keep], s[keep]


def _score_hyps(plq, plr, Rs, ts, ss, mode, taus):
    """Hypothesis scores over all candidate pairs. mode: 'ladder' = summed
    nested counts (shipped); 'hard' = single-cutoff inlier count #(theta<tau);
    'prop' = single-cutoff linear falloff sum(1 - theta/tau, theta<tau)."""
    if mode == 'ladder':
        cost = np.array([np.cos(np.deg2rad(a)) for a in taus])
        return _g24_count_batch(plq[3:], plq[:3], plr[3:], plr[:3],
                                Rs, ts, ss, cost)
    tau = np.deg2rad(taus[0])
    from lib.sim3_solver import _yz_np, _s2_np
    mq, dq, mr, dr = plq[:3], plq[3:], plr[:3], plr[3:]
    Yr = _yz_np(np.cross(mr.T, dr.T), dr.T)
    out = np.empty(len(Rs))
    for lo in range(0, len(Rs), 300):
        Rc, tc, sc = Rs[lo:lo + 300], ts[lo:lo + 300], ss[lo:lo + 300]
        d_t = np.einsum('hij,jn->hin', Rc, dq)
        m_t = sc[:, None, None] * np.einsum('hij,jn->hin', Rc, mq) \
            + np.cross(tc[:, :, None], d_t, axis=1)
        Yq = _yz_np(np.transpose(np.cross(m_t, d_t, axis=1), (0, 2, 1)),
                    np.transpose(d_t, (0, 2, 1)))
        th = np.arccos(np.clip(_s2_np(np.einsum('hkai,kaj->hkij', Yq, Yr)), -1, 1))
        if mode == 'hard':
            out[lo:lo + 300] = (th < tau).sum(1)
        else:                                        # prop: linear falloff
            out[lo:lo + 300] = np.clip(1.0 - th / tau, 0.0, None).sum(1)
    return out


def gralt_refine(plq, plr, idx, R, t, s, rb_rad, n_rounds=200, iters_per=3,
                 irls=True, tol=1e-6):
    """Final refine via the closed-form alternation on the strict inlier pool,
    iterated to a TERMINAL CONDITION (parameter change < tol, cap n_rounds).
    irls=True: per-line Cauchy weights w = 1/(1+(theta/rb)^2) from the current
    G(2,4) principal angles, re-estimated every round."""
    dq, mq = plq[3:, idx].T[None], plq[:3, idx].T[None]
    dr, mr = plr[3:, idx].T[None], plr[:3, idx].T[None]
    fq, fr = _feet(dq, mq), _feet(dr, mr)
    R, t, s = R[None].copy(), np.asarray(t)[None].copy(), np.array([s], float)
    for _ in range(n_rounds):
        Rp, tp, sp = R.copy(), t.copy(), s.copy()
        w = None
        if irls:
            th = np.arccos(np.clip(_g24_cos_all(plq[:, idx], plr[:, idx],
                                                R[0], t[0], float(s[0])), -1, 1))
            w = (1.0 / (1.0 + (th / rb_rad) ** 2))[None]
        R, t, s, _ = _alternate(dq, fq, dr, fr, R, t, s, iters_per, w=w)
        dR = np.arccos(np.clip((np.trace(R[0] @ Rp[0].T) - 1) / 2, -1, 1))
        if dR < tol and np.abs(np.log(s[0] / sp[0])) < tol \
                and np.linalg.norm(t[0] - tp[0]) < tol:
            break
    return R[0], t[0], float(s[0])


def solve_sim3_gralt(solver, prob, topk=None, nsamp=None, taus=None,
                     refit_tau_deg=None, refine_rb_deg=None, skew_min=None,
                     cost_max=None, iters=None, cost_phase1=None, seed=None,
                     refine='cauchy', init2='hemi', score='prop'):
    """SHIPPED Grass-2L Sim(3) estimate from a matcher probability matrix.
    Same contract as lib solve_sim3_unified: consumes a Sim3Solver (prenormed
    p_q/p_r/alpha), returns (R, t, s) with t in the original metric frame."""
    cfg = {k: (v if v is not None else DEFAULTS[k]) for k, v in
           dict(topk=topk, nsamp=nsamp, taus=taus, refit_tau_deg=refit_tau_deg,
                refine_rb_deg=refine_rb_deg, skew_min=skew_min,
                cost_max=cost_max, iters=iters, cost_phase1=cost_phase1,
                seed=seed).items()}
    nq = prob.shape[1]; k = min(cfg['topk'], prob.size)
    flat = np.argpartition(prob.ravel(), -k)[-k:]
    ir, iq = flat // nq, flat % nq
    plq = solver.p_q[iq].T.astype(float); plr = solver.p_r[ir].T.astype(float)
    K = plq.shape[1]
    rng = np.random.default_rng(cfg['seed'])
    T = rng.integers(0, K, (cfg['nsamp'], 2))
    T = T[T[:, 0] != T[:, 1]]
    Rs, ts, ss = gralt2_hypotheses(plq, plr, T, cfg['iters'],
                                   cfg['cost_phase1'], cfg['cost_max'],
                                   cfg['skew_min'], init2=init2)
    if len(Rs) == 0:
        return np.eye(3), np.zeros(3), 1.0
    sc = _score_hyps(plq, plr, Rs, ts, ss, score, cfg['taus'])
    bi = int(np.argmax(sc))
    R, t, s = Rs[bi], ts[bi], float(ss[bi])
    if cfg['refit_tau_deg'] > 0 and refine != 'none':   # strict gate -> refine
        cs = _g24_cos_all(plq, plr, R, np.asarray(t), s)
        idx = np.where(cs > np.cos(np.deg2rad(cfg['refit_tau_deg'])))[0]
        if len(idx) < 6:
            k2 = min(20, len(cs)); idx = np.argpartition(cs, -k2)[-k2:]
        rb = np.deg2rad(cfg['refine_rb_deg'])
        if refine == 'cauchy':                       # shipped: robust FD ascent
            R, t, s = _refine_g24(plq, plr, idx, R.copy(),
                                  np.asarray(t).copy(), s, rb, tol=1e-4)
        else:                                        # alternation: plain | IRLS
            R, t, s = gralt_refine(plq, plr, idx, R, t, s, rb,
                                   irls=(refine == 'gralt_irls'))
    return R, np.asarray(t) / solver.alpha, s


if __name__ == '__main__':
    import argparse
    import pickle
    import time
    ap = argparse.ArgumentParser(description='shipped Grass-2L eval on a cache')
    ap.add_argument('cache')
    ap.add_argument('--taus', default=None)
    ap.add_argument('--refit_tau', type=float, default=None)
    ap.add_argument('--rb', type=float, default=None)
    ap.add_argument('--nsamp', type=int, default=None)
    ap.add_argument('--iters', default=None, help='e.g. 15,85')
    ap.add_argument('--cost_phase1', type=float, default=None)
    ap.add_argument('--skew_min', type=float, default=None)
    ap.add_argument('--snorm', action='store_true')
    ap.add_argument('--refine', default='cauchy',
                    choices=['cauchy', 'gralt', 'gralt_irls', 'none'])
    ap.add_argument('--init2', default='hemi', choices=['hemi', '2sign'])
    ap.add_argument('--cost_max', type=float, default=None)
    ap.add_argument('--score', default='prop', choices=['ladder', 'hard', 'prop'],
                    help="hard/prop use taus[0] as the single cutoff")
    ap.add_argument('--noprenorm', action='store_true',
                    help='ABLATION: disable the scene prenorm (alpha=1) so the '
                         'solver runs in raw metric units; all thresholds '
                         '(skew, cost, G(2,4) ladder) keep their prenormed '
                         'values — tests whether prenorm is load-bearing')
    a = ap.parse_args()
    taus = tuple(float(x) for x in a.taus.split(',')) if a.taus else None
    iters = tuple(int(x) for x in a.iters.split(',')) if a.iters else None

    def rerr(R, Rg):
        return float(np.degrees(np.arccos(np.clip((np.trace(R @ Rg.T) - 1) / 2, -1, 1))))

    def med_radius(a1, a2):
        c = (np.asarray(a1, float) + np.asarray(a2, float)) / 2
        return float(np.median(np.linalg.norm(c - np.median(c, 0), axis=1))) + 1e-9

    cache = pickle.load(open(a.cache, 'rb'))
    SE, RE, TE, TM, p5, p10 = [], [], [], [], 0, 0
    for seq, d in cache.items():
        gamma = (med_radius(d['r1'], d['r2']) / med_radius(d['q1'], d['q2'])) \
            if a.snorm else 1.0
        pr = 1.0
        if a.noprenorm:                  # alpha = pr/rad = 1 -> raw metric units
            from lib.sim3_solver import segments_to_plucker
            plr_raw = segments_to_plucker(np.asarray(d['r1'], float),
                                          np.asarray(d['r2'], float))
            p0 = np.cross(plr_raw[:, :3], plr_raw[:, 3:])
            pr = float(np.median(np.linalg.norm(p0 - np.median(p0, 0), axis=1)))
        solver = Sim3Solver((d['q1'] * gamma, d['q2'] * gamma),
                            (d['r1'], d['r2']), prenorm_radius=pr)
        t0 = time.perf_counter()
        R, t, s = solve_sim3_gralt(solver, d['prob'], taus=taus,
                                   refit_tau_deg=a.refit_tau, refine_rb_deg=a.rb,
                                   nsamp=a.nsamp, iters=iters,
                                   cost_phase1=a.cost_phase1, skew_min=a.skew_min,
                                   refine=a.refine, init2=a.init2,
                                   cost_max=a.cost_max, score=a.score)
        dt = time.perf_counter() - t0
        s_est = s * gamma
        s_gt = float(d['s_gt']); t_gt = np.asarray(d['t_gt']).reshape(3)
        se = abs(s_est - s_gt) / s_gt * 100
        re = rerr(R, np.asarray(d['R_gt'])); te = float(np.linalg.norm(t - t_gt))
        SE.append(se); RE.append(re); TE.append(te); TM.append(dt)
        p5 += (se < 10 and re < 5); p10 += (se < 10 and re < 10)
    SE, RE, TE = map(np.asarray, (SE, RE, TE)); n = len(SE)
    print(f'[gralt2-shipped] {a.cache}  N={n}  @5={p5}/{n}  @10={p10}/{n}  '
          f'rot med={np.median(RE):.2f} mean={RE.mean():.2f}  '
          f'<5={int((RE < 5).sum())}  <10={int((RE < 10).sum())}  '
          f's med={np.median(SE):.1f}%  t med={np.median(TE):.3f}m  '
          f'{np.mean(TM)*1000:.0f} ms/pair')
