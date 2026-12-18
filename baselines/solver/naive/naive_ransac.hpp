// Naive line RANSAC for Sim(3) -- the baseline rows of the solver table (baselines/solver/README.md).
// Lines are [m; d] (K, 6) candidate PAIRS (row k of Lq matches row k of Lr), each map in its own normalised frame (centre =
// mean foot point, unit RMS foot radius); samples (n, 2) = candidate indices drawn by the caller (equal indices skipped).
//   hypotheses  per sample the 4 query sign assignments, built with the shipped solver's 2-line solve (closed-form Kabsch on
//               (d1, d2) and (d1, -d2) + their 180-deg twins about the reference common normal; Schur (t, s)), order
//               sign-major (+,+), (+,-), (-,-), (-,+); non-finite dropped, and s <= 0 dropped when spos
//   inliers     6D Plücker L2, sign-blind: min over the sign of ||L_r -+ H L_q||_2 < thr; most inliers wins, first on ties
//   refit       Kabsch on the sign-aligned inlier directions + linear least squares (t, s) on the moments; kept iff s > 0
//               (when spos) and >= 2 inliers
// Counting: early exit + a per-candidate direction skip (both exact). The shipped solver's other count speed-ups (a
// direction-bound pass per hypothesis, vectorized structure-of-arrays blocks) were tried here and are slower for the L2
// test (2026-12-17: 20 / 23 vs 14.6 ms), so the baseline keeps this loop.
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

namespace naive {
using M3 = Eigen::Matrix3d; using V3 = Eigen::Vector3d;
struct Pose { M3 R = M3::Identity(); V3 t = V3::Zero(); double s = 1; bool valid = false; };
struct Hyp { M3 R; V3 t; double s; };

inline M3 kabsch(const std::vector<V3>& dq, const std::vector<V3>& dr) {
    M3 H = M3::Zero();
    for (size_t i = 0; i < dq.size(); ++i) H += dr[i] * dq[i].transpose();
    Eigen::JacobiSVD<M3> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    M3 U = svd.matrixU(), V = svd.matrixV();
    Eigen::Vector3d S(1, 1, (U * V.transpose()).determinant());
    return U * S.asDiagonal() * V.transpose();
}

// ---- the shipped solver's 2-line solve, copied verbatim from third_party/ScalePluckerNet/cpp/sim3_solver.hpp (2026-12-17):
// closed-form 2-line Procrustes (SVD fallback) and the Schur-complement (t, s) solve (per-line sign-aligned, 1e-9 ridge)
inline void cross3(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0];
}
inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline M3 procrustes2(const double* q0, const double* q1, const double* r0, const double* r1) {
    auto frame = [](const double* a, const double* b, double* e1, double* e2, double* e3,
                    double& al, double& be, double& ga) {
        al = std::sqrt(dot3(a, a));
        for (int i = 0; i < 3; ++i) e1[i] = a[i] / al;
        be = dot3(e1, b);
        double v[3] = {b[0] - e1[0] * be, b[1] - e1[1] * be, b[2] - e1[2] * be};
        ga = std::sqrt(dot3(v, v));
        for (int i = 0; i < 3; ++i) e2[i] = v[i] / ga;
        cross3(e1, e2, e3);
    };
    double e1q[3], e2q[3], e3q[3], e1r[3], e2r[3], e3r[3], aq, bq, gq, ar, br, gr;
    frame(q0, q1, e1q, e2q, e3q, aq, bq, gq);
    frame(r0, r1, e1r, e2r, e3r, ar, br, gr);
    double p = ar * aq + br * bq + gr * gq, q = br * gq - gr * bq;
    double inr = 1.0 / std::sqrt(p * p + q * q); p *= inr; q *= inr;
    double f1[3], f2[3];
    for (int i = 0; i < 3; ++i) { f1[i] = p * e1q[i] + q * e2q[i]; f2[i] = p * e2q[i] - q * e1q[i]; }
    M3 R;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) R(i, j) = e1r[i] * f1[j] + e2r[i] * f2[j] + e3r[i] * e3q[j];
    if (R.allFinite() && gq > 1e-12 * aq && gr > 1e-12 * ar) return R;
    M3 M;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) M(i, j) = r0[i] * q0[j] + r1[i] * q1[j];
    Eigen::JacobiSVD<M3> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    M3 D = M3::Identity(); D(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant();
    return svd.matrixU() * D * svd.matrixV().transpose();
}
inline void solve_ts(const double* const dq[2], const double* const mq[2], const double* const dr[2],
                     const double* const mr[2], const M3& R, double* t, double& s) {
    double vv = 0, Pxx = 0, Pyy = 0, Pzz = 0, Pxy = 0, Pxz = 0, Pyz = 0;
    double g[3] = {0, 0, 0}, r[3] = {0, 0, 0}, h = 0, rho = 0;
    for (int l = 0; l < 2; ++l) {
        V3 v = R * Eigen::Map<const V3>(dq[l]), w = R * Eigen::Map<const V3>(mq[l]);
        if (v.dot(Eigen::Map<const V3>(dr[l])) < 0) { v = -v; w = -w; }   // sign-align to the reference
        vv += v.squaredNorm();
        Pxx += v[0] * v[0]; Pyy += v[1] * v[1]; Pzz += v[2] * v[2];
        Pxy += v[0] * v[1]; Pxz += v[0] * v[2]; Pyz += v[1] * v[2];
        double vw[3], vb[3]; cross3(v.data(), w.data(), vw); cross3(v.data(), mr[l], vb);
        for (int i = 0; i < 3; ++i) { g[i] += vw[i]; r[i] += vb[i]; }
        h += w.squaredNorm();
        rho += w.dot(Eigen::Map<const V3>(mr[l]));
    }
    // normal equations [[Ptt, g], [g^T, h]] [t; s] = [r; rho], ridge 1e-9, Ptt = sum |v|^2 I - v v^T
    double d = vv + 1e-9;
    double p00 = d - Pxx, p11 = d - Pyy, p22 = d - Pzz, p01 = -Pxy, p02 = -Pxz, p12 = -Pyz;
    h += 1e-9;
    double c00 = p11 * p22 - p12 * p12, c01 = p02 * p12 - p01 * p22, c02 = p01 * p12 - p02 * p11;
    double c11 = p00 * p22 - p02 * p02, c12 = p01 * p02 - p00 * p12, c22 = p00 * p11 - p01 * p01;
    double idet = 1.0 / (p00 * c00 + p01 * c01 + p02 * c02);
    double y[3] = {(c00 * g[0] + c01 * g[1] + c02 * g[2]) * idet, (c01 * g[0] + c11 * g[1] + c12 * g[2]) * idet,
                   (c02 * g[0] + c12 * g[1] + c22 * g[2]) * idet};   // Ptt^-1 g
    double z[3] = {(c00 * r[0] + c01 * r[1] + c02 * r[2]) * idet, (c01 * r[0] + c11 * r[1] + c12 * r[2]) * idet,
                   (c02 * r[0] + c12 * r[1] + c22 * r[2]) * idet};   // Ptt^-1 r
    s = (rho - dot3(g, z)) / (h - dot3(g, y));
    for (int i = 0; i < 3; ++i) t[i] = z[i] - s * y[i];
}
// ----

inline M3 skew(const V3& v) { M3 S; S << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0; return S; }

// (t, s) by linear least squares on m_r = s R m_q + t x R d_q (the refit); false if not finite
inline bool bartoli(const std::vector<V3>& mq, const std::vector<V3>& dq, const std::vector<V3>& mr, const M3& R, V3& t, double& s) {
    Eigen::Matrix4d AtA = 1e-12 * Eigen::Matrix4d::Identity(); Eigen::Vector4d Atb = Eigen::Vector4d::Zero();
    for (size_t i = 0; i < mq.size(); ++i) {
        Eigen::Matrix<double, 3, 4> A; A.leftCols<3>() = -skew(R * dq[i]); A.col(3) = R * mq[i];
        AtA += A.transpose() * A; Atb += A.transpose() * mr[i];
    }
    Eigen::Vector4d x = AtA.partialPivLu().solve(Atb);
    t = x.head<3>(); s = x[3];
    return x.allFinite();
}

// 6D residual of candidate k under h, sign-blind; sg = +1 if ||Lr - H Lq|| <= ||Lr + H Lq||
inline double resid(const double* q, const double* r, const Hyp& h, double& sg) {
    V3 d = h.R * Eigen::Map<const V3>(q + 3), m = h.s * (h.R * Eigen::Map<const V3>(q)) + h.t.cross(d);
    Eigen::Map<const V3> mr(r), dr(r + 3);
    double a = std::sqrt((mr - m).squaredNorm() + (dr - d).squaredNorm()), b = std::sqrt((mr + m).squaredNorm() + (dr + d).squaredNorm());
    sg = a <= b ? 1.0 : -1.0; return a <= b ? a : b;
}

// one pose per threshold in thrs (all from the same hypotheses: a threshold sweep costs one call)
inline std::vector<Pose> solve(const double* Lq, const double* Lr, int K, const long* T, int n, const std::vector<double>& thrs,
                               bool spos = true) {
    std::vector<Hyp> Hg[4];
    for (int i = 0; i < n; ++i) {
        long a = T[2 * i], b = T[2 * i + 1];
        if (a == b) continue;
        const double* qa = Lq + 6 * a + 3; const double* qb = Lq + 6 * b + 3; const double* ra = Lr + 6 * a + 3; const double* rb = Lr + 6 * b + 3;
        const double qbn[3] = {-qb[0], -qb[1], -qb[2]};
        const M3 Rp = procrustes2(qa, qb, ra, rb), Rm = procrustes2(qa, qbn, ra, rb);
        V3 e = Eigen::Map<const V3>(ra).cross(Eigen::Map<const V3>(rb)); const double en = e.norm();
        const double* dqp[2] = {qa, qb}; const double* mqp[2] = {Lq + 6 * a, Lq + 6 * b};
        const double* drp[2] = {ra, rb}; const double* mrp[2] = {Lr + 6 * a, Lr + 6 * b};
        for (int g = 0; g < 4; ++g) {                                   // g: 0 (+,+), 1 (+,-), 2 (-,-), 3 (-,+)
            Hyp h; h.R = (g == 0 || g == 2) ? Rp : Rm;
            if (g >= 2) {
                if (!(en > 0)) continue;                                 // parallel reference lines: no twin
                const V3 u = e / en; h.R = (2.0 * u * u.transpose() - M3::Identity()) * h.R;
            }
            double t[3], s_;
            solve_ts(dqp, mqp, drp, mrp, h.R, t, s_);
            h.t = V3(t[0], t[1], t[2]); h.s = s_;
            if (h.R.allFinite() && h.t.allFinite() && std::isfinite(h.s) && (!spos || h.s > 0)) Hg[g].push_back(h);
        }
    }
    std::vector<Hyp> H;
    for (int g = 0; g < 4; ++g) H.insert(H.end(), Hg[g].begin(), Hg[g].end());
    std::vector<Pose> out(thrs.size());
    if (H.empty()) return out;
    const size_t nt = thrs.size();
    // counting with two EXACT shortcuts (same winner as counting everything, first on ties): the early exit -- stop once no
    // threshold's count + the candidates left can beat its best -- and the per-candidate direction skip -- the residual is
    // >= min_sign ||d_r -+ R d_q||, so a candidate already over the largest live threshold needs no moment computation
    std::vector<int> best(nt, -1), c(nt);
    std::vector<size_t> bidx(nt, 0);
    for (size_t j = 0; j < H.size(); ++j) {
        std::fill(c.begin(), c.end(), 0);
        const Hyp& h = H[j];
        for (int k = 0; k < K; ++k) {
            double tmax = -1;
            for (size_t i = 0; i < nt; ++i) if (c[i] + (K - k) > best[i]) tmax = std::max(tmax, thrs[i]);
            if (tmax < 0) break;
            const double* q = Lq + 6 * k; const double* r6 = Lr + 6 * k;
            V3 d = h.R * Eigen::Map<const V3>(q + 3); Eigen::Map<const V3> dr(r6 + 3), mr(r6);
            const double ea = (dr - d).squaredNorm(), eb = (dr + d).squaredNorm();
            if (std::sqrt(std::min(ea, eb)) >= tmax) continue;          // fl(x + y) >= y and sqrt is monotone: exact
            V3 m = h.s * (h.R * Eigen::Map<const V3>(q)) + h.t.cross(d);
            const double a = std::sqrt((mr - m).squaredNorm() + ea), b = std::sqrt((mr + m).squaredNorm() + eb);
            const double r = a <= b ? a : b;
            for (size_t i = 0; i < nt; ++i) c[i] += r < thrs[i];
        }
        for (size_t i = 0; i < nt; ++i) if (c[i] > best[i]) { best[i] = c[i]; bidx[i] = j; }
    }
    for (size_t i = 0; i < nt; ++i) {
        size_t b = bidx[i];
        Pose P; P.R = H[b].R; P.t = H[b].t; P.s = H[b].s; P.valid = true;
        std::vector<V3> mq, dq, mr, dr;
        for (int k = 0; k < K; ++k) {
            double sg;
            if (!(resid(Lq + 6 * k, Lr + 6 * k, H[b], sg) < thrs[i])) continue;
            mq.push_back(sg * Eigen::Map<const V3>(Lq + 6 * k)); dq.push_back(sg * Eigen::Map<const V3>(Lq + 6 * k + 3));
            mr.push_back(Eigen::Map<const V3>(Lr + 6 * k)); dr.push_back(Eigen::Map<const V3>(Lr + 6 * k + 3));
        }
        if (mq.size() >= 2) {
            M3 R = kabsch(dq, dr); V3 t; double s;
            if (bartoli(mq, dq, mr, R, t, s) && (!spos || s > 0)) { P.R = R; P.t = t; P.s = s; }
        }
        out[i] = P;
    }
    return out;
}
}  // namespace naive
