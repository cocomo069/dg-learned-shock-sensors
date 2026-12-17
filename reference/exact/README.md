# Reference solutions (`reference/exact/`)

Ground-truth solutions used to measure the error of the DG runs. They are produced by the
independent C++ solvers in `../cpp/` (which share no code with Trixi.jl, the independent-reference rule) and are the
only reference the harness and figure scripts read.

These files are **regenerated from the C++ binaries**, not committed as large blobs. Anything
here beyond this README is a build product and is gitignored (see the repository `.gitignore`).

## Naming convention

```
{benchmark}_{cells}_{scheme}.csv
```

- `benchmark` -- `sod`, `modified_sod`, `lax`, `shu_osher`, `sedov1d`, ...
- `cells` -- number of sample points / finite-volume cells (e.g. `2000`, `20000`).
- `scheme` -- `exact` (exact Riemann solver), `weno5`, `muscl_hancock`, `muscl_ssprk3`.

Examples: `sod_2000_exact.csv`, `shu_osher_20000_weno5.csv`, `sedov1d_40000_weno5.csv`.

Each finite-volume CSV is accompanied by a `<name>.json` sidecar carrying the full run
metadata (scheme, limiter, CFL, wall time, conserved-quantity drift, positivity extrema).

## File format

Exact-solver CSV (`exact_riemann`): header `x,rho,u,p,e`, where `e = p/((gamma-1) rho)` is the
specific internal energy.

Finite-volume CSV (`fv1d`): header `x,rho,u,p`. `x` is the cell-centre coordinate.

All numeric fields are written in scientific notation at full `double` precision.

## Precision statement

For pure Riemann problems the reference is the **exact** solution (no discretisation error).
For problems without a closed form (Shu-Osher, Sedov) the reference is the C++ finite-volume
solver at **fifth-order component-wise WENO5 + SSPRK3 + HLLC**, run very fine (10^4-10^5
cells), so its truncation error sits far below the error of any DG run compared against it.
The default finite-volume scheme is **second-order MUSCL-Hancock / minmod / HLLC**; WENO5 is
selected with `--scheme weno5`. Full details and the caveats (component-wise vs
characteristic-wise WENO; cell-average vs nodal initial projection) are in `../cpp/README.md`.

## Regeneration

From `../cpp/` after building (`cmake --build build` or `./build.sh`):

```sh
# exact Sod on the cell centres of a 2000-cell mesh over [0,1] at t = 0.2
./build/exact_riemann 1 0 1 0.125 0 0.1 0.2 0 1 2000 1.4 0.5 --cell-centers \
    --out ../exact/sod_2000_exact.csv

# fine WENO5 references for the problems without a closed-form solution
./build/fv1d --problem shu_osher --scheme weno5 --cells 20000 --out ../exact/shu_osher_20000_weno5.csv
./build/fv1d --problem sedov1d   --scheme weno5 --cells 40000 --out ../exact/sedov1d_40000_weno5.csv
```

Sedov replicates Trixi's `elixir_euler_sedov_blast_wave.jl` energy deposition exactly
(`r0 = 0.21875`, `E = 1`, `p_inner = 6(gamma-1)E/(3 pi r0)`, `p_outer = 1e-5`, domain
`[-2, 2]`, periodic, `t_end = 12.5`); see `../cpp/problems.hpp`.
