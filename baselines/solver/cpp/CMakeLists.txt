# Builds baselines/solver/_baselines_cpp*.so (C++ ports of the Python baseline solvers, for fair runtime comparison):
#   PY=$(which python)   # torch5090
#   cmake -S baselines/solver/cpp -B baselines/solver/cpp/build -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir)
#   cmake --build baselines/solver/cpp/build
# Same flags as the ScalePluckerNet solver port (third_party/ScalePluckerNet/cpp/CMakeLists.txt), so the comparison is fair.
cmake_minimum_required(VERSION 3.15)
project(baselines_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Eigen3 REQUIRED NO_MODULE)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_baselines_cpp baselines_py.cpp)
target_link_libraries(_baselines_cpp PRIVATE Eigen3::Eigen)
target_compile_options(_baselines_cpp PRIVATE -O3 -march=native -fopenmp-simd)
set_target_properties(_baselines_cpp PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
