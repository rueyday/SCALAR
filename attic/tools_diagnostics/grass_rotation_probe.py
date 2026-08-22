"""
import sys; sys.path.insert(0, "tools")
Probe: rotation via the Shin et al. G(2,4) geodesic vs our L2 direction-Procrustes.

For each real 7-Scenes pair we take its GT correspondences and estimate R three ways:
  A. L2 Procrustes on directions (our current method).
  B. Grassmannian geodesic (Shin et al. Y_z embedding), R optimised by autograd on
     SO(3) to minimise sum of squared G(2,4) geodesic distances, warm-started from A.
  C. Grassmannian geodesic on foot-points CENTRED per cloud (removes translation, the
     main scale/t contaminant of the position channel) — a fairer chance for the
     position term to help rotation.
Rotation error e_R = angle(R R_gt^T) in degrees. Offline (iterative), not online.
"""
import sys, glob, argparse
import numpy as np, torch

def dirs_feet(p1, p2):
    d = p2 - p1
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    m = np.cross((p1 + p2) * 0.5, d)
    p0 = np.cross(m, d)                       # foot of perpendicular
    return d, p0

def rot_err_deg(R, Rgt):
    c = (np.trace(R @ Rgt.T) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

def solve_l2(dq, dr):                          # naive Procrustes, NO sign handling
    U, _, Vt = np.linalg.svd(dr.T @ dq)
    d = np.linalg.det(U @ Vt)
    return U @ np.diag([1, 1, d]) @ Vt

def _canon(d):                                 # max|comp| hemisphere sign canon
    idx = np.argmax(np.abs(d), axis=1)
    s = np.sign(d[np.arange(len(d)), idx]); s[s==0] = 1.0
    return d * s[:, None]

def solve_l2_canon(dq, dr):                    # OUR ACTUAL method: canon then Procrustes
    return solve_l2(_canon(dq), _canon(dr))

def skew_t(w):
    O = torch.zeros(3, 3, dtype=w.dtype, device=w.device)
    O[0,1]=-w[2]; O[0,2]=w[1]; O[1,0]=w[2]; O[1,2]=-w[0]; O[2,0]=-w[1]; O[2,1]=w[0]
    return O

def yz_basis_t(p0, d):                          # (N,3),(N,3) -> (N,4,2)
    N = p0.shape[0]
    one = torch.ones(N, 1, dtype=p0.dtype, device=p0.device)
    zer = torch.zeros(N, 1, dtype=p0.dtype, device=p0.device)
    col0 = torch.cat([p0, one], 1); col0 = col0 / (col0.norm(dim=1, keepdim=True) + 1e-12)
    col1 = torch.cat([d, zer], 1)
    col1 = col1 - col0 * (col1 * col0).sum(1, keepdim=True)
    col1 = col1 / (col1.norm(dim=1, keepdim=True) + 1e-12)
    return torch.stack([col0, col1], 2)

def geo_sq(Q1, Q2):
    M = Q1.transpose(1, 2) @ Q2
    s = torch.linalg.svdvals(M).clamp(-1, 1)
    return (torch.arccos(s.clamp(0, 1)) ** 2).sum(1)

def solve_grass(dq, p0q, dr, p0r, R_init, centre=False, iters=300, lr=0.05):
    dev = 'cpu'
    dq_t=torch.tensor(dq,dtype=torch.float64); p0q_t=torch.tensor(p0q,dtype=torch.float64)
    dr_t=torch.tensor(dr,dtype=torch.float64); p0r_t=torch.tensor(p0r,dtype=torch.float64)
    if centre:                                  # remove translation from position channel
        p0q_t = p0q_t - p0q_t.mean(0, keepdim=True)
        p0r_t = p0r_t - p0r_t.mean(0, keepdim=True)
    Qr = yz_basis_t(p0r_t, dr_t)
    # warm start w from R_init via closed-form SO(3) log map (no scipy)
    R0 = R_init.astype(np.float64)
    ct = np.clip((np.trace(R0) - 1.0) * 0.5, -1.0, 1.0); ang = np.arccos(ct)
    if ang < 1e-6:
        w0 = np.zeros(3)
    else:
        ax = np.array([R0[2,1]-R0[1,2], R0[0,2]-R0[2,0], R0[1,0]-R0[0,1]])
        w0 = ang / (2.0 * np.sin(ang)) * ax
    w = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        R = torch.matrix_exp(skew_t(w))
        p0q_r = p0q_t @ R.T
        dq_r  = dq_t @ R.T
        Qq = yz_basis_t(p0q_r, dq_r)
        loss = geo_sq(Qq, Qr).mean()
        loss.backward(); opt.step()
    R = torch.matrix_exp(skew_t(w)).detach().numpy()
    return R

def solve_ts_given_R(Lq, Lr, R):
    """Joint (t,s) LS given R — EXACT copy of oracle_corr_solve's block.
    Lq, Lr: (N,6) [m,d], already sign-aligned. Solves m_r = s R m_q + t x (R d_q)."""
    Rd1 = R @ Lq[:, 3:].T; Rm1 = R @ Lq[:, :3].T
    K = len(Lq); A = np.zeros((K, 3, 4))
    x, y, zz = Rd1[0], Rd1[1], Rd1[2]
    A[:,0,1], A[:,0,2] = zz, -y
    A[:,1,0], A[:,1,2] = -zz, x
    A[:,2,0], A[:,2,1] = y, -x
    A[:,:,3] = Rm1.T
    sol, *_ = np.linalg.lstsq(A.reshape(-1,4), Lr[:,:3].reshape(-1), rcond=None)
    return float(sol[3]), sol[:3]

def full_err(R, Lq, Lr, Rgt, sgt, tgt):
    # sign-align query lines to reference using the ESTIMATED R (realistic)
    sgn = np.sign((Lq[:,3:] @ R.T * Lr[:,3:]).sum(1)); sgn[sgn==0] = 1.0
    Lqs = Lq * sgn[:, None]
    s, t = solve_ts_given_R(Lqs, Lr, R)
    es = abs(s - sgt) / (abs(sgt) + 1e-9) * 100.0
    et = float(np.linalg.norm(t - tgt))
    return es, rot_err_deg(R, Rgt), et

def main():
    files = sorted(glob.glob('test_data/7scenes/gt_corr/*.npz'))
    rows = []
    for f in files:
        name = f.split('/')[-1].replace('.npz','')
        if name in ('stairs_seq05','stairs_seq06'): continue
        z = np.load(f); Rgt = z['R_gt'].astype(np.float64); corr = z['corr']
        if len(corr) < 8: continue
        dq, p0q = dirs_feet(z['q1'], z['q2'])
        dr, p0r = dirs_feet(z['r1'], z['r2'])
        iq, ir = corr[:,0], corr[:,1]
        dqm, p0qm = dq[iq], p0q[iq]; drm, p0rm = dr[ir], p0r[ir]
        from eval_registration_gt import segments_to_plucker
        Lq = segments_to_plucker(z['q1'], z['q2']).astype(float)[iq]   # (N,6) matched
        Lr = segments_to_plucker(z['r1'], z['r2']).astype(float)[ir]
        sgt = float(z['s_gt']); tgt = z['t_gt'].reshape(3)
        Rac = solve_l2_canon(dqm, drm)                   # our method
        Rc  = solve_grass(dqm, p0qm, drm, p0rm, Rac, centre=True)  # best grass
        es_o, er_o, et_o = full_err(Rac, Lq, Lr, Rgt, sgt, tgt)
        es_g, er_g, et_g = full_err(Rc,  Lq, Lr, Rgt, sgt, tgt)
        rows.append((name, es_o,er_o,et_o, es_g,er_g,et_g))
        print(f"{name:18s}  OURS es={es_o:5.1f}% eR={er_o:6.2f} et={et_o:5.2f}m | GRASS_c es={es_g:5.1f}% eR={er_g:6.2f} et={et_g:5.2f}m")
    A=np.array([[r[1],r[2],r[3],r[4],r[5],r[6]] for r in rows])
    def succ(es,er): return int(((A[:,es]<10)&(A[:,er]<5)).sum())
    print(f"\n=== FULL Sim(3) on GT corr (rotation then joint t,s LS), n={len(A)} ===")
    print(f"{'':16s}   med e_s   med e_R   med e_t   succ(es<10,eR<5)")
    print(f"{'OURS (L2canon)':16s}  {np.median(A[:,0]):7.2f}%  {np.median(A[:,1]):7.2f}   {np.median(A[:,2]):6.3f}m   {succ(0,1)}/{len(A)}")
    print(f"{'GRASS_c':16s}  {np.median(A[:,3]):7.2f}%  {np.median(A[:,4]):7.2f}   {np.median(A[:,5]):6.3f}m   {succ(3,4)}/{len(A)}")

if __name__ == '__main__':
    main()
