# `elixirs/`

One file per benchmark, all driven by the shared `MethodConfig` in `common.jl`.

```julia
include("elixirs/common.jl")

cfg = MethodConfig(method = :hg_classical, degree = 3,
                   initial_refinement_or_cells = 7, cfl = 0.5)

sol, semi, diag = run_elixir(:sod, cfg; outdir = "out/sod_hg_p3")
```

`common.jl` holds the fixed numerical baseline, `MethodConfig`, the solver and callback builders and
the `run_elixir` dispatcher. Each benchmark file defines `setup_<name>(config)` returning
`(; equations, mesh, initial_condition, boundary_conditions, boundary_conditions_parabolic, tspan,
source_terms)` and registers itself with `register_benchmark!`.

| File | Benchmark |
|---|---|
| `sod.jl` | Sod shock tube (1D) |
| `shu_osher.jl` | Shu-Osher shock and entropy-wave interaction (1D) |
| `sedov_1d.jl`, `sedov_2d.jl` | Sedov blast wave |
| `isentropic_vortex.jl` | isentropic vortex (2D) |
| `riemann2d_cfg3.jl` | 2D Riemann problem, configuration 3 |
| `kelvin_helmholtz.jl` | Kelvin-Helmholtz instability (2D) |
| `double_mach.jl`, `forward_step.jl` | double Mach reflection and Mach 3 forward step (2D, `P4estMesh`) |

The method and benchmark support matrix, the mesh-level conventions and the deviations from the
stock Trixi examples are in [`../docs/benchmarks.md`](../docs/benchmarks.md). Most of these files
are adapted from Trixi.jl examples; see [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
