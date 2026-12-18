// pybind11 module `_naive_ransac_cpp`: solve(Lq, Lr, samples, thrs, spos=True) -> list over thrs of (R, t, s) or None
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "naive_ransac.hpp"
namespace py = pybind11;
using A = py::array_t<double, py::array::c_style | py::array::forcecast>;
using I = py::array_t<long, py::array::c_style | py::array::forcecast>;
PYBIND11_MODULE(_naive_ransac_cpp, m) {
    m.doc() = "Naive line RANSAC for Sim(3), the baseline rows of baselines/solver/README.md";
    m.def("solve", [](A Lq, A Lr, I T, std::vector<double> thrs, bool spos) {
        if (Lq.ndim() != 2 || Lq.shape(1) != 6 || Lr.ndim() != 2 || Lr.shape(0) != Lq.shape(0) || Lr.shape(1) != 6)
            throw std::invalid_argument("Lq, Lr must be (K, 6) candidate pairs");
        if (T.ndim() != 2 || T.shape(1) != 2) throw std::invalid_argument("samples must be (n, 2)");
        std::vector<naive::Pose> P;
        { py::gil_scoped_release g; P = naive::solve(Lq.data(), Lr.data(), (int)Lq.shape(0), T.data(), (int)T.shape(0), thrs, spos); }
        py::list out;
        for (auto& p : P) {
            if (!p.valid) { out.append(py::none()); continue; }
            py::array_t<double> R({3, 3}), t(3);
            for (int i = 0; i < 3; ++i) { t.mutable_at(i) = p.t[i]; for (int j = 0; j < 3; ++j) R.mutable_at(i, j) = p.R(i, j); }
            out.append(py::make_tuple(R, t, p.s));
        }
        return out;
    }, py::arg("Lq"), py::arg("Lr"), py::arg("samples"), py::arg("thrs"), py::arg("spos") = true);
}
