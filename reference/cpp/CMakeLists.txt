# CMakeLists.txt -- C++ 1D Euler reference set for LearnedShockCapturing.jl.
#
# Targets:
#   exact_riemann  -- CLI exact Riemann solver (Toro Ch. 4)
#   fv1d           -- CLI finite-volume reference solver (MUSCL-Hancock / SSPRK3 / WENO5)
#   validate_sod   -- acceptance test (Toro Table 4.3 star states + Sod L1 density error)
#
# ctest runs validate_sod (sub-second).
#
# Usage:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
#   ctest --test-dir build --output-on-failure
#
# For a compiler-only build with no CMake, see build.sh.

cmake_minimum_required(VERSION 3.16)
project(lsc_cpp_reference CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Warnings + optimisation.  -O3 is applied on top of whatever the build type adds.
if(MSVC)
  add_compile_options(/W4 /O2)
else()
  add_compile_options(-O3 -Wall -Wextra)
endif()

# --- CLI solvers ------------------------------------------------------------
add_executable(exact_riemann exact_riemann.cpp)

add_executable(fv1d fv1d.cpp)

# --- acceptance test --------------------------------------------------------
# validate_sod links the exact-Riemann implementation compiled WITHOUT its main().
add_executable(validate_sod validate_sod.cpp exact_riemann.cpp)
target_compile_definitions(validate_sod PRIVATE EXACT_RIEMANN_NO_MAIN)

enable_testing()
add_test(NAME validate_sod COMMAND validate_sod)
set_tests_properties(validate_sod PROPERTIES
  PASS_REGULAR_EXPRESSION "ALL PASSED"
  FAIL_REGULAR_EXPRESSION "FAILED")
