// pybind11 module _baselines_cpp: the C++ baseline solvers (baselines.hpp).  Every function returns (s, R, t[, n_inliers]).
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include "baselines.hpp"
namespace py = pybind11;
using namespace bl;

static py::tuple T(const Sim3& o) { return py::make_tuple(o.s, o.R, o.t, o.n_in); }

PYBIND11_MODULE(_baselines_cpp, m) {
  m.def("ransac_sim3", [](const MatX6& pq, const MatX6& pr, const Eigen::Matrix<int, Eigen::Dynamic, 2, Eigen::RowMajor>& samples,
                          double thr) { py::gil_scoped_release g; return ransac_sim3(pq, pr, samples, thr); },
        "pq, pr (N,6) [m;d] correspondences; samples (iters,2) indices; thr") ;
  m.def("line_icp_sim3_6d_pca", [](const MatX6& q, const MatX6& r, int n_iter, double trim) {
          py::gil_scoped_release g; return line_icp_sim3_6d_pca(q, r, n_iter, trim); });
  m.def("point_icp_sim3_pca", [](const MatX3& Aq, const MatX3& Ar, const MatX3& A, const MatX3& B, int n_iter, double trim) {
          py::gil_scoped_release g; return point_icp_sim3_pca(Aq, Ar, A, B, n_iter, trim); });
  py::class_<Sim3>(m, "Sim3").def_readonly("s", &Sim3::s).def_readonly("R", &Sim3::R).def_readonly("t", &Sim3::t)
      .def_readonly("n_in", &Sim3::n_in);
}
