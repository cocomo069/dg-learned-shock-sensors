# C++ 1D Euler reference solvers

Independent, from-scratch reference solvers for the 1D compressible Euler equations. They
exist to give LearnedShockCapturing.jl a numerical ground truth that shares **no code with
Trixi.jl**, so that error metrics reported in the study are not measured against the same
implementation they are testing (see docs/methods.md).

Everything here is plain C++17 + the standard library. No external dependencies.

## Contents

| File | Role |
|---|---|
| `euler1d.hpp` | primitive/conserved conversions, physical flux, HLLC flux (Toro Ch. 10) |
| `exact_riemann.hpp` / `.cpp` | exact Riemann solver, Newton on p* with vacuum guard (Toro Ch. 4) |
| `fv_solver.hpp` | finite-volume core: MUSCL-Hancock, SSPRK3, component-wise WENO5, HLLC |
| `problems.hpp` | built-in initial conditions (Sod, modified Sod, Shu-Osher, Sedov 1D) |
| `exact_riemann.cpp` | also the CLI front end for the exact solver |
| `fv1d.cpp` | CLI front end for the finite-volume solver |
| `validate_sod.cpp` | acceptance test (Toro Table 4.3 star states + Sod L1 error) |
| `CMakeLists.txt` | CMake build + ctest |
| `build.sh` | plain g++ fallback build (three one-liners) |

## Building

CMake (preferred):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Or, with no CMake:

```sh
./build.sh          # builds ./build/{exact_riemann,fv1d,validate_sod}, then runs the test
```

On Windows the toolchain used for development is WinLibs g++ (UCRT) + CMake, both installed
via winget (`BrechtSanders.WinLibs.POSIX.UCRT`). With that on `PATH`, use the
`MinGW Makefiles` generator:

```sh
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
```

## Acceptance test

`validate_sod` performs two independent checks and returns non-zero on any failure:

1. **Exact solver star states.** For Toro's five standard Riemann tests it asserts the
   computed `p*`, `u*`, `rho*_L`, `rho*_R` against the published values of Toro (2009),
   Table 4.3, to `1e-4` relative (with an absolute floor equal to half the last printed
   digit, because the table rounds `p*` of Test 2 to `0.00189` and of Test 5 to `1691.64`).
2. **fv1d accuracy.** Sod at 2000 cells (MUSCL-Hancock / minmod / HLLC), discrete
   `L1(rho)` against the exact solution required `< 1e-2`.

Last verified run (WinLibs g++ 14, `-O3`):

```
Test 1 (Sod):        p*=0.30313   u*=0.927453   rho*L=0.426319  rho*R=0.265574
Test 2 (123):        p*=0.00189387 u*=0          rho*L=rho*R=0.0218521
Test 3 (left blast): p*=460.894   u*=19.5975    rho*L=0.575062  rho*R=5.99924
Test 4 (right blast):p*=46.095    u*=-6.19633   rho*L=5.99242   rho*R=0.575113
Test 5 (collision):  p*=1691.65   u*=8.68977    rho*L=14.2823   rho*R=31.0426
fv1d Sod, cells=2000, steps=1752: L1(rho)=5.66e-04, Linf(rho)=7.62e-02
ALL PASSED
```

## Generating reference solutions

The reference CSVs consumed by the Julia harness and the figure scripts live in
`../exact/`. Naming convention (see `../exact/README.md`):

```
{benchmark}_{cells}_{scheme}.csv
```

Exact Riemann solution (Sod, on cell centres of a 2000-cell mesh spanning [0,1], t=0.2):

```sh
./build/exact_riemann 1 0 1 0.125 0 0.1 0.2 0 1 2000 1.4 0.5 --cell-centers \
    --out ../exact/sod_2000_exact.csv
```

Fine finite-volume reference (Shu-Osher, WENO5, 20000 cells):

```sh
./build/fv1d --problem shu_osher --scheme weno5 --cells 20000 \
    --out ../exact/shu_osher_20000_weno5.csv
```

Both CLIs print `--help`. `fv1d` also writes a `<out>.json` sidecar recording cells, scheme,
CFL, wall time, and conserved-quantity drift for provenance.

## Method / precision statement

The independent 1D reference is **second-order MUSCL-Hancock with a minmod limiter and the
HLLC approximate Riemann solver** by default, with an optional **fifth-order component-wise
WENO5 + SSPRK3** scheme, run at very fine resolution (10^4-10^5 cells) so that its own
discretisation error is far below that of the DG solutions being compared against it. For
pure Riemann problems (Sod, Lax, the Toro suite) the **exact** solver is used instead, so the
comparison there carries no reference discretisation error at all. Two documented caveats: the
WENO5 reconstruction is component-wise on primitive variables (not characteristic-wise), and
the finite-volume initial condition uses the exact cell average of the conserved variables,
which is the correct finite-volume projection but differs at O(h) near a discontinuity from a
nodal DG code's point sampling.
