# Builds baselines/solver/naive/_naive_ransac_cpp*.so (the naive RANSAC rows of baselines/solver/README.md):
#   PY=$(which python)   # the env that will import it
#   cmake -S baselines/solver/naive -B baselines/solver/naive/build -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir)
#   cmake --build baselines/solver/naive/build
cmake_minimum_required(VERSION 3.15)
project(naive_ransac_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Eigen3 REQUIRED NO_MODULE)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_naive_ransac_cpp naive_ransac_py.cpp)
target_link_libraries(_naive_ransac_cpp PRIVATE Eigen3::Eigen)
target_compile_options(_naive_ransac_cpp PRIVATE -O3 -march=native)
set_target_properties(_naive_ransac_cpp PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
