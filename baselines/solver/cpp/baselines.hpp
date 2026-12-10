// C++ ports of the Python baseline solvers in baselines/solver/solvers.py, for a FAIR runtime comparison with our
// C++ solve_sim3 (Ruey 2026-11-17: "all of them should either be from their own code base like teaser, or implemented in
// cpp").  Same algorithms, step by step, same arithmetic order where it matters; parity-checked against the Python
// (baselines/solver/cpp/parity.py).  Header-only, Eigen + nanoflann (vendored, BSD).
//
//   ransac_sim3            solvers.ransac_sim3 (PlueckerNet RANSAC + Bartoli Sim(3) solve).  The 2-line samples are passed in
//                          (iters x 2), so numpy's generator is reproduced exactly; drawing them is negligible.
//   line_icp_sim3_6d       solvers.line_icp_sim3_6d (exact 6D nearest neighbour, sign-invariant, trimmed)
//   line_icp_sim3_6d_pca   solvers.line_icp_sim3_6d_pca (PCA start over foot points, 8-iteration screen, refine winner)
//   point_icp_sim3         solvers.point_icp_sim3 on already subsampled clouds (k-d tree nearest neighbour)
//   point_icp_sim3_pca     solvers.point_icp_sim3_pca
// Lines are rows [m(3), d(3)] (Plücker [m; d]); points are rows (x, y, z).
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>
#include "nanoflann.hpp"

namespace bl {
using Mat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatX3 = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using MatX6 = Eigen::Matrix<double, Eigen::Dynamic, 6, Eigen::RowMajor>;
using M3 = Eigen::Matrix3d;
using V3 = Eigen::Vector3d;

struct Sim3 { double s = 1.0; M3 R = M3::Identity(); V3 t = V3::Zero(); int n_in = 0; };

inline M3 skew(const V3& v) {
  M3 S; S << 0, -v(2), v(1), v(2), 0, -v(0), -v(1), v(0), 0; return S;
}

// numpy.quantile, default 'linear' method
inline double quantile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const double h = (v.size() - 1) * q;
  const size_t lo = (size_t)std::floor(h), hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (h - lo) * (v[hi] - v[lo]);
}

// solve_translation_scale: min-norm least squares of the 3N x 4 system m2 = s R m1 + t x (R d1)   (numpy.linalg.lstsq)
template <class A, class B>
inline bool solve_ts(const A& L1, const B& L2, const M3& R, const std::vector<int>& idx, V3& t, double& s) {
  const int N = (int)idx.size();
  Eigen::MatrixXd Am(3 * N, 4); Eigen::VectorXd b(3 * N);
  for (int k = 0; k < N; ++k) {
    const int i = idx[k];
    const V3 m1 = L1.row(i).template head<3>().transpose(), d1 = L1.row(i).template tail<3>().transpose();
    Am.block<3, 3>(3 * k, 0) = -skew(R * d1);
    Am.block<3, 1>(3 * k, 3) = R * m1;
    b.segment<3>(3 * k) = L2.row(k).template head<3>().transpose();
  }
  // numpy.linalg.lstsq(rcond=None): SVD min-norm solve, singular values below eps * max(M, N) * s_max treated as zero
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(Am, Eigen::ComputeThinU | Eigen::ComputeThinV);
  svd.setThreshold(std::numeric_limits<double>::epsilon() * std::max(Am.rows(), Am.cols()));
  const Eigen::Vector4d x = svd.solve(b);
  t = x.head<3>(); s = x(3);
  return std::isfinite(s) && t.allFinite();
}

// solve_rotation_l2: Procrustes on directions, no sign alignment
inline M3 rotation_l2(const MatX3& dq, const MatX3& dr) {
  Eigen::JacobiSVD<M3> svd(dr.transpose() * dq, Eigen::ComputeFullU | Eigen::ComputeFullV);
  M3 D = M3::Identity();
  D(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant() >= 0 ? 1.0 : -1.0;
  return svd.matrixU() * D * svd.matrixV().transpose();
}

// ── RANSAC ───────────────────────────────────────────────────────────────────────────────────────────────────────
inline MatX6 hemisphere(const MatX6& P) {
  MatX6 o = P;
  for (int i = 0; i < P.rows(); ++i) if (P(i, 3) < 0) o.row(i) *= -1.0;
  return o;
}

inline M3 pn_rotation(const MatX6& q, const MatX6& r, const std::vector<int>& idx) {
  M3 C = M3::Zero();
  for (int i : idx) C += r.row(i).tail<3>().transpose() * q.row(i).tail<3>();
  Eigen::JacobiSVD<M3> svd(C, Eigen::ComputeFullU | Eigen::ComputeFullV);
  M3 Rm = svd.matrixU() * svd.matrixV().transpose();
  return Rm / Rm.determinant();
}

inline Sim3 ransac_sim3(const MatX6& pq_in, const MatX6& pr_in, const Eigen::Matrix<int, Eigen::Dynamic, 2, Eigen::RowMajor>& samples,
                        double thr) {
  const MatX6 pq = hemisphere(pq_in), pr = hemisphere(pr_in);
  const int N = (int)pq.rows();
  Sim3 out;
  if (N < 2) return out;
  int best_ic = 0; M3 bR; V3 bt; double bs = 1.0; std::vector<char> bmask;
  std::vector<char> mask(N);
  for (int it = 0; it < samples.rows(); ++it) {
    const std::vector<int> idx = {samples(it, 0), samples(it, 1)};
    const M3 R = pn_rotation(pq, pr, idx);
    MatX6 r2(2, 6); r2.row(0) = pr.row(idx[0]); r2.row(1) = pr.row(idx[1]);
    V3 t; double s;
    if (!solve_ts(pq, r2, R, idx, t, s)) continue;
    int ic = 0;
    for (int i = 0; i < N; ++i) {
      const V3 d = R * pq.row(i).tail<3>().transpose();
      const V3 m = s * (R * pq.row(i).head<3>().transpose()) + t.cross(d);
      const double e2 = (pr.row(i).head<3>().transpose() - m).squaredNorm() + (pr.row(i).tail<3>().transpose() - d).squaredNorm();
      mask[i] = std::sqrt(e2) < thr; ic += mask[i];
    }
    if (ic > best_ic) { best_ic = ic; bR = R; bt = t; bs = s; bmask = mask; }
  }
  if (best_ic == 0) return out;
  if (best_ic > 1) {
    std::vector<int> in; for (int i = 0; i < N; ++i) if (bmask[i]) in.push_back(i);
    bR = pn_rotation(pq, pr, in);
    MatX6 rin(in.size(), 6); for (size_t k = 0; k < in.size(); ++k) rin.row(k) = pr.row(in[k]);
    solve_ts(pq, rin, bR, in, bt, bs);
  }
  out.s = bs; out.R = bR; out.t = bt; out.n_in = best_ic;
  return out;
}

// ── shared helpers ──────────────────────────────────────────────────────────────────────────────────────────────
inline double extent(const MatX3& P) {
  const V3 c = P.colwise().mean();
  return std::sqrt((P.rowwise() - c.transpose()).rowwise().squaredNorm().mean()) + 1e-9;
}

struct KD {
  using Tree = nanoflann::KDTreeEigenMatrixAdaptor<MatX3, 3, nanoflann::metric_L2_Simple>;
  const MatX3& P; Tree tree;
  explicit KD(const MatX3& P_) : P(P_), tree(3, std::cref(P_), 10) {}
  void nn(const V3& q, size_t& j, double& d) const {
    double d2; nanoflann::KNNResultSet<double> rs(1); rs.init(&j, &d2);
    tree.index_->findNeighbors(rs, q.data()); d = std::sqrt(d2);
  }
};

inline bool umeyama(const MatX3& src, const MatX3& dst, double& s, M3& R, V3& t) {
  const V3 ms = src.colwise().mean(), md = dst.colwise().mean();
  const MatX3 Sc = src.rowwise() - ms.transpose(), Dc = dst.rowwise() - md.transpose();
  const M3 Sig = (Dc.transpose() * Sc) / double(src.rows());
  Eigen::JacobiSVD<M3> svd(Sig, Eigen::ComputeFullU | Eigen::ComputeFullV);
  M3 S = M3::Identity();
  if (svd.matrixU().determinant() * svd.matrixV().determinant() < 0) S(2, 2) = -1;
  R = svd.matrixU() * S * svd.matrixV().transpose();
  const double var_s = Sc.squaredNorm() / double(src.rows());
  s = (svd.singularValues().array() * S.diagonal().array()).sum() / (var_s + 1e-12);
  t = md - s * (R * ms);
  return true;
}

// _fit_cost: trimmed mean NN distance of the transformed Aq onto Ar (tree over Ar), / extent(Ar)
inline double fit_cost(const MatX3& Aq, const KD& kr, double ext_r, const M3& R, const V3& t, double s, double trim) {
  std::vector<double> d(Aq.rows());
  for (int i = 0; i < Aq.rows(); ++i) { size_t j; kr.nn(s * (R * Aq.row(i).transpose()) + t, j, d[i]); }
  std::sort(d.begin(), d.end());
  const size_t k = std::max<size_t>(3, (size_t)(trim * d.size()));
  return std::accumulate(d.begin(), d.begin() + std::min(k, d.size()), 0.0) / std::min(k, d.size()) / std::max(ext_r, 1e-9);
}

// pca_sim3_init: 4 sign candidates, numpy.linalg.eigh order (ascending -> reversed)
inline std::vector<Sim3> pca_init(const MatX3& Aq, const MatX3& Ar) {
  std::vector<Sim3> out;
  if (Aq.rows() < 4 || Ar.rows() < 4) { out.emplace_back(); return out; }
  const V3 cq = Aq.colwise().mean(), cr = Ar.colwise().mean();
  const MatX3 Xq = Aq.rowwise() - cq.transpose(), Xr = Ar.rowwise() - cr.transpose();
  Eigen::SelfAdjointEigenSolver<M3> eq(Xq.transpose() * Xq / double(Xq.rows())), er(Xr.transpose() * Xr / double(Xr.rows()));
  M3 Uq = eq.eigenvectors().rowwise().reverse(), Ur = er.eigenvectors().rowwise().reverse();
  const double s0 = std::sqrt(std::max(er.eigenvalues().sum(), 1e-12) / std::max(eq.eigenvalues().sum(), 1e-12));
  for (int sx : {1, -1}) for (int sy : {1, -1}) {
    M3 R = Ur * V3(sx, sy, 1.0).asDiagonal() * Uq.transpose();
    if (R.determinant() < 0) R = Ur * V3(sx, sy, -1.0).asDiagonal() * Uq.transpose();
    Sim3 c; c.s = s0; c.R = R; c.t = cr - s0 * (R * cq); out.push_back(c);
  }
  return out;
}

// ── 6D line ICP ─────────────────────────────────────────────────────────────────────────────────────────────────
inline MatX3 feet(const MatX6& L) {
  MatX3 F(L.rows(), 3);
  for (int i = 0; i < L.rows(); ++i) F.row(i) = L.row(i).tail<3>().cross(L.row(i).head<3>());
  return F;
}

inline MatX6 apply_lines(const MatX6& L, const Sim3& T) {
  MatX6 o(L.rows(), 6);
  for (int i = 0; i < L.rows(); ++i) {
    const V3 d = T.R * L.row(i).tail<3>().transpose();
    o.row(i).head<3>() = (T.s * (T.R * L.row(i).head<3>().transpose()) + T.t.cross(d)).transpose();
    o.row(i).tail<3>() = d.transpose();
  }
  return o;
}

inline Sim3 line_icp_sim3_6d(const MatX6& q, const MatX6& r, double s0, bool has_s0, int n_iter, double trim) {
  const MatX3 fq = feet(q), fr = feet(r);
  Sim3 T; T.s = has_s0 ? s0 : extent(fr) / extent(fq);
  T.t = fr.colwise().mean().transpose() - T.s * (T.R * fq.colwise().mean().transpose());
  const int N = (int)q.rows(), M = (int)r.rows();
  bool have_prev = false; M3 pR; double ps = 0;
  std::vector<int> j(N); std::vector<char> flip(N); std::vector<double> dmin(N);
  // exact 6D NN, sign-invariant, via a k-d tree over [Lr; -Lr] (as solvers.line_icp_sim3_6d since 2026-11-17)
  MatX6 RR(2 * M, 6); RR.topRows(M) = r; RR.bottomRows(M) = -r;
  using Tree6 = nanoflann::KDTreeEigenMatrixAdaptor<MatX6, 6, nanoflann::metric_L2_Simple>;
  const Tree6 tree(6, std::cref(RR), 10);
  for (int it = 0; it < n_iter; ++it) {
    const MatX6 Lq = apply_lines(q, T);
    for (int i = 0; i < N; ++i) {
      size_t k; double d2; nanoflann::KNNResultSet<double> rs(1); rs.init(&k, &d2);
      const Eigen::Matrix<double, 6, 1> x = Lq.row(i).transpose();
      tree.index_->findNeighbors(rs, x.data());
      j[i] = (int)(k % M); flip[i] = k >= (size_t)M; dmin[i] = std::sqrt(d2);
    }
    const double qv = quantile(dmin, trim);
    std::vector<int> keep; for (int i = 0; i < N; ++i) if (dmin[i] <= qv) keep.push_back(i);
    if (keep.size() < 3) break;
    MatX6 tgt(keep.size(), 6); MatX3 dqk(keep.size(), 3), dtk(keep.size(), 3);
    for (size_t k = 0; k < keep.size(); ++k) {
      tgt.row(k) = r.row(j[keep[k]]) * (flip[keep[k]] ? -1.0 : 1.0);
      dqk.row(k) = q.row(keep[k]).tail<3>(); dtk.row(k) = tgt.row(k).tail<3>();
    }
    const M3 R2 = rotation_l2(dqk, dtk);
    V3 t2; double s2;
    solve_ts(q, tgt, R2, keep, t2, s2);
    if (!std::isfinite(s2) || s2 <= 0) break;
    T.R = R2; T.t = t2; T.s = s2;
    if (have_prev && (T.R - pR).norm() < 1e-7 && std::abs(T.s - ps) < 1e-7) break;
    have_prev = true; pR = T.R; ps = T.s;
  }
  return T;
}

inline Sim3 compose(const Sim3& inner, const Sim3& init) {   // inner applied after init
  Sim3 o; o.s = inner.s * init.s; o.R = inner.R * init.R; o.t = inner.s * (inner.R * init.t) + inner.t; return o;
}

inline Sim3 line_icp_sim3_6d_pca(const MatX6& q, const MatX6& r, int n_iter, double trim) {
  const MatX3 fq = feet(q), fr = feet(r);
  const KD kr(fr); const double er = extent(fr);
  std::vector<Sim3> c = pca_init(fq, fr);
  if (c.size() > 1) {                                 // screen 4 candidates with 8 iterations
    double bc = std::numeric_limits<double>::infinity(); Sim3 bi;
    for (const Sim3& c0 : c) {
      const Sim3 o = line_icp_sim3_6d(apply_lines(q, c0), r, 1.0, true, 8, trim);
      const Sim3 f = compose(o, c0);
      const double cost = fit_cost(fq, kr, er, f.R, f.t, f.s, trim);
      if (cost < bc) { bc = cost; bi = c0; }
    }
    c = {bi};
  }
  const Sim3 o = line_icp_sim3_6d(apply_lines(q, c[0]), r, 1.0, true, n_iter, trim);
  return compose(o, c[0]);
}

// ── 3D point ICP ────────────────────────────────────────────────────────────────────────────────────────────────
inline Sim3 point_icp_sim3(const MatX3& A, const MatX3& B, const KD& kb, double s0, bool has_s0, int n_iter, double trim) {
  Sim3 T;
  if (A.rows() < 3 || B.rows() < 3) return T;
  T.s = has_s0 ? s0 : extent(B) / std::max(extent(A), 1e-9);
  T.t = B.colwise().mean().transpose() - T.s * (T.R * A.colwise().mean().transpose());
  const int N = (int)A.rows();
  std::vector<double> d(N); std::vector<size_t> j(N);
  bool have_prev = false; M3 pR; double ps = 0;
  for (int it = 0; it < n_iter; ++it) {
    for (int i = 0; i < N; ++i) kb.nn(T.s * (T.R * A.row(i).transpose()) + T.t, j[i], d[i]);
    const double qv = quantile(d, trim);
    std::vector<int> keep; for (int i = 0; i < N; ++i) if (d[i] <= qv) keep.push_back(i);
    if (keep.size() < 3) break;
    MatX3 src(keep.size(), 3), dst(keep.size(), 3);
    for (size_t k = 0; k < keep.size(); ++k) { src.row(k) = A.row(keep[k]); dst.row(k) = B.row(j[keep[k]]); }
    double s2; M3 R2; V3 t2;
    umeyama(src, dst, s2, R2, t2);
    if (!std::isfinite(s2) || s2 <= 0) break;
    T.R = R2; T.t = t2; T.s = s2;
    if (have_prev && (T.R - pR).norm() < 1e-7 && std::abs(T.s - ps) < 1e-7) break;
    have_prev = true; pR = T.R; ps = T.s;
  }
  return T;
}

inline MatX3 apply_pts(const MatX3& P, const Sim3& T) {
  return ((T.s * (P * T.R.transpose())).rowwise() + T.t.transpose());
}

// Aq, Ar: the FULL clouds (cost); A, B: the subsampled clouds the ICP runs on (as point_icp_sim3's max_pts draw)
inline Sim3 point_icp_sim3_pca(const MatX3& Aq, const MatX3& Ar, const MatX3& A, const MatX3& B, int n_iter, double trim) {
  const KD kb(B), kr(Ar); const double er = extent(Ar);
  std::vector<Sim3> c = pca_init(Aq, Ar);
  if (c.size() > 1) {
    double bc = std::numeric_limits<double>::infinity(); Sim3 bi;
    for (const Sim3& c0 : c) {
      const Sim3 f = compose(point_icp_sim3(apply_pts(A, c0), B, kb, 1.0, true, 8, trim), c0);
      const double cost = fit_cost(Aq, kr, er, f.R, f.t, f.s, trim);
      if (cost < bc) { bc = cost; bi = c0; }
    }
    c = {bi};
  }
  return compose(point_icp_sim3(apply_pts(A, c[0]), B, kb, 1.0, true, n_iter, trim), c[0]);
}
}  // namespace bl
