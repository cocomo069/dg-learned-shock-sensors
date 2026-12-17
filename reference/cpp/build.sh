#!/usr/bin/env bash
# build.sh -- plain g++ fallback build for the C++ 1D Euler reference set.
#
# Use this when CMake is not available.  It reproduces exactly what CMakeLists.txt does,
# as three one-line g++ invocations, and then runs the acceptance test.
#
#   ./build.sh          # build all three binaries into ./build, then run validate_sod
#   CXX=clang++ ./build.sh
#
# Everything is header-only except exact_riemann.cpp, so the compile lines are short.

set -euo pipefail

CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--std=c++17 -O3 -Wall -Wextra}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"
mkdir -p build

echo "compiler: $($CXX --version | head -1)"
echo "flags:    $CXXFLAGS"

# 1. exact Riemann solver CLI (its own main).
$CXX $CXXFLAGS exact_riemann.cpp -o build/exact_riemann
echo "built build/exact_riemann"

# 2. finite-volume reference CLI (header-only deps).
$CXX $CXXFLAGS fv1d.cpp -o build/fv1d
echo "built build/fv1d"

# 3. acceptance test: link exact_riemann.cpp WITHOUT its main (EXACT_RIEMANN_NO_MAIN).
$CXX $CXXFLAGS -DEXACT_RIEMANN_NO_MAIN validate_sod.cpp exact_riemann.cpp -o build/validate_sod
echo "built build/validate_sod"

echo
echo "running validate_sod ..."
./build/validate_sod
