# Benchmark setups and deviations from the stock Trixi examples

Nine benchmark elixirs driven by one shared `MethodConfig`, so that method x benchmark x degree x
mesh is a data sweep for `experiments/run_matrix.jl`. Each benchmark file names, in a header
comment, the stock Trixi example it derives from and every deviation from it (see
`THIRD_PARTY_NOTICES.md`). References to `Trixi.jl/...` below are paths in the upstream Trixi.jl
repository at v0.17.4-DEV.

---

## 1. Files

| File | Purpose |
|---|---|
| `common.jl` | the fixed baseline constants, `MethodConfig`, `build_solver`, `build_semidiscretization`, `standard_callbacks`, `solve_ode`, `run_elixir` dispatcher |
| `sod.jl` | Sod shock tube (1D) |
| `shu_osher.jl` | Shu–Osher shock/entropy-wave interaction (1D) |
| `sedov_1d.jl` | Sedov blast wave (1D) |
| `sedov_2d.jl` | Sedov blast wave (2D) |
| `isentropic_vortex.jl` | Isentropic vortex (2D) |
| `riemann2d_cfg3.jl` | 2D Riemann problem, configuration 3 (four quadrants) |
| `double_mach.jl` | Double Mach reflection (2D, `P4estMesh`) |
| `forward_step.jl` | Mach 3 forward-facing step (2D, `P4estMesh`) |
| `kelvin_helmholtz.jl` | Kelvin–Helmholtz instability (2D) |
| `meshes/` | created on demand; Abaqus meshes downloaded for the two `P4estMesh` cases |

Each benchmark file defines `setup_<name>(config::MethodConfig)` returning a
NamedTuple

```julia
(; equations, mesh, initial_condition, boundary_conditions,
   boundary_conditions_parabolic, tspan, source_terms)
```

and ends with `register_benchmark!(:<name>, setup_<name>)`. `common.jl` includes
benchmark files lazily and looks them up through that registry.

### Usage

```julia
include("elixirs/common.jl")

cfg = MethodConfig(method = :hg_classical, degree = 3,
                   initial_refinement_or_cells = 7, cfl = 0.5)

sol, semi, diag = run_elixir(:sod, cfg; outdir = "out/sod_hg_p3")
```

---

## 2. Benchmark × method support matrix

Method labels are those of `methods.md`: **M1** `:hg_classical`, **M2** `:pp_visc`,
**M3** `:hg_nn_class`, **M4** `:hg_nn_reg`, **M5** `:pp_nn_visc`,
**M6** `:idp`. `:hg_constant` (extra) drives `IndicatorConstantAlpha` through the
identical plumbing and exists only as a smoke test.

| Benchmark | Dim | Mesh | M1 hg | M2 pp | M3 nn-cls | M4 nn-reg | M5 nn-visc | M6 idp | `:hg_constant` |
|---|---|---|---|---|---|---|---|---|---|
| `sod` | 1D | `TreeMesh` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `shu_osher` | 1D | `TreeMesh` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `sedov_1d` | 1D | `TreeMesh` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `sedov_2d` | 2D | `TreeMesh` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `isentropic_vortex` | 2D | `TreeMesh` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `riemann2d_cfg3` | 2D | `TreeMesh` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `kelvin_helmholtz` | 2D | `TreeMesh` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `double_mach` | 2D | `P4estMesh` | ✓ | ✓† | ✓ | ✓ | ✓† | ✓ | ✓ |
| `forward_step` | 2D | `P4estMesh` | ✓ | ✓† | ✓ | ✓ | ✓† | ✓ | ✓ |

**✗ (M6, all 1D cases)**, `SubcellLimiterIDP` has **no 1D implementation** in
Trixi v0.17.4-DEV. `src/solvers/dgsem_tree/` ships only `subcell_limiters_2d.jl`
and `subcell_limiters_3d.jl`; `create_cache_subcell_limiting` dispatches on
`Union{TreeMesh{2}, StructuredMesh{2}, P4estMesh{2}}`. `build_solver` raises an
explicit error for `:idp` in 1D. **M6 is therefore 2D only.**

**† (M2/M5 on the `P4estMesh` cases)**, untested combination. Trixi's parabolic
solver supports `P4estMesh`, but no stock elixir combines `P4estMesh` with an
artificial-viscosity Laplacian and the named mixed/wall boundaries used here.
No `P4estMesh` case has been run (`results.csv` has no rows for them; see the README).

---

## 3. Mesh parameter (`initial_refinement_or_cells`)

The single `Int` field carries a different meaning per mesh type.

### `TreeMesh` benchmarks, `initial_refinement_level`

Element count is `2^L` in 1D and `4^L` (= `2^L × 2^L`) in 2D.

| L | 1D elements | 2D elements |
|---|---|---|
| 4 | 16 | 16 × 16 |
| 5 | 32 | 32 × 32 |
| 6 | 64 | 64 × 64 |
| 7 | 128 | 128 × 128 |
| 8 | 256 | 256 × 256 |
| 9 | 512 |, |
| 10 | 1024 |, |

Mapping the target cell counts onto levels:

| Benchmark | Target | Use levels | Actual cells | Stock level |
|---|---|---|---|---|
| `sod` | 100 / 200 / 400 | 7 / 8 / 9 | 128 / 256 / 512 | 6 (modified-Sod elixir) |
| `shu_osher` | 200 / 400 / 800 | 8 / 9 / 10 | 256 / 512 / 1024 | 6 |
| `sedov_1d` | 3 levels | 6 / 7 / 8 | 64 / 128 / 256 | 6 |
| `sedov_2d` | 3 levels | 4 / 5 / 6 | 16² / 32² / 64² | 5 (subcell elixir) |
| `isentropic_vortex` | 3 levels | 4 / 5 / 6 | 16² / 32² / 64² | 4 |
| `riemann2d_cfg3` | 2 levels | 6 / 7 | 64² / 128² | 4 (config-12 elixir) |
| `kelvin_helmholtz` | 2 levels | 6 / 7 | 64² / 128² | 5 |

`TreeMesh` refinement is a power of two, so exact 100/200/400 cell counts are
not reachable. The table above is the agreed substitution; record the actual
element count (not the requested one) in the results CSV.

### `P4estMesh` benchmarks (`double_mach`, `forward_step`)

`initial_refinement_or_cells` is the **uniform** `initial_refinement_level`
keyword of `P4estMesh{2}(meshfile; initial_refinement_level = L)`
(`Trixi.jl/src/meshes/p4est_mesh.jl:430`). It uniformly refines the
Abaqus base mesh L times, so the element count is `n_trees × 4^L`, where
`n_trees` comes from the downloaded `.inp` file. Start at L = 2–3 and increase
only after a completed run, the stock elixirs reach comparable resolution with
AMR, which we deliberately do not use.

---

## 4. The fixed baseline encoded in `common.jl`

| Quantity | Value | Verified Trixi symbol |
|---|---|---|
| `gamma` | `1.4` | `CompressibleEulerEquations{1,2}D(GAMMA)` |
| Volume flux | `flux_ranocha` | exported |
| Surface flux | `FluxPlusDissipation(flux_ranocha, DissipationLocalLaxFriedrichs())` | both exported |
| FV / subcell flux | same as surface flux |, |
| Sensitivity volume flux | `flux_chandrashekar` | exported |
| `alpha_max` / `alpha_min` / `alpha_smooth` | `0.5` / `0.001` / `true` |, |
| Indicator variable | `density_pressure` | exported |
| Integrator | `SSPRK43()` with `adaptive = false`, `dt` from `StepsizeCallback` | `OrdinaryDiffEqSSPRK` |
| Positivity thresholds | `(5.0e-6, 5.0e-6)` on `(Trixi.density, pressure)` | `PositivityPreservingLimiterZhangShu` exported |

`DissipationLocalLaxFriedrichs()` defaults to the `max_abs_speed` wave-speed
estimate, which is the estimate consistent with `StepsizeCallback`, this is the
current Trixi recommendation (the PR#2458 note repeated verbatim in nearly every
stock elixir; the stock elixirs pin the older `max_abs_speed_naive` only to keep
their reference values frozen).

---

## 5. Deviations from the stock examples

Grouped by cause. Per-file detail lives in each file's header comment.

### 5.1 Deviations forced by the fixed baseline (every benchmark)

1. **Surface flux.** Stock elixirs use `FluxLaxFriedrichs(max_abs_speed_naive)`
   (Sedov 1D/2D, KHI, DMR, FFS) or `flux_hllc` (Shu–Osher, modified Sod, 2D
   Riemann quadrants). We use the entropy-stable Ranocha + LLF-dissipation pair
   everywhere.
2. **Volume flux.** Stock Sedov (1D and 2D) uses `flux_chandrashekar`; we use
   `flux_ranocha` and expose `flux_chandrashekar` through
   `extra["volume_flux"]` for the single sensitivity run.
3. **Time integrator.** Stock elixirs variously use `CarpenterKennedy2N54`,
   error-adaptive `SSPRK43` with a `PIDController`, or plain adaptive `SSPRK43`.
   We fix `SSPRK43()` with `adaptive = false` and a `StepsizeCallback` CFL policy
   so wall-clock and robustness are not confounded.
4. **CFL.** Stock CFL values (0.4–2.4 depending on the elixir) are replaced by
   `config.cfl`.
5. **Blending parameters.** Stock KHI detunes to
   `alpha_max = 0.002, alpha_min = 0.0001`; stock Shu–Osher uses
   `alpha_max = 1.0`. the study fixes 0.5 / 0.001 for every method.

### 5.2 AMR stripped

`AMRCallback`, `ControllerThreeLevel`, `IndicatorLoehner` and the AMR-mode
`IndicatorHennemannGassner` are removed from `sedov_1d`, `sedov_2d`,
`riemann2d_cfg3`, `double_mach` and `forward_step`. Reason: with AMR the DOF
count, wall-clock, flagged-element fraction and entropy budget all depend on the
adaptation history, which would confound the method comparison. Mesh/IC/BC are otherwise untouched; resolution comes from the
uniform mesh parameter.

### 5.3 Volume-integral substitutions

* Stock `shu_osher` uses `VolumeIntegralShockCapturingRRG(basis, indicator;
  slope_limiter = monotonized_central)`. We use `VolumeIntegralShockCapturingHG`,
  the Hennemann–Gassner blending the study is about.
* Stock `isentropic_vortex` has **no** shock capturing at all (it is a pure
  accuracy test). Here every method runs on it, that is the false-positive test.
* Stock `modified_sod` uses `VolumeIntegralFluxDifferencing` with no indicator.

### 5.4 Per-benchmark substantive deviations

* **`sod.jl`, new initial condition.** Trixi ships no classical Sod elixir, only
  the *modified* Sod of Toro §6.4 (left velocity 0.75, jump at x = 0.3). We keep
  that elixir's domain, mesh and Dirichlet boundary treatment and substitute the
  classical states `(1, 0, 1)` / `(0.125, 0, 0.1)` with the jump at x = 0.5 and
  `t_final = 0.2`, the case with the published exact reference (Toro, Table 4.1,
  test 1) that `reference/cpp` validates against. Both boundaries use
  `BoundaryConditionDirichlet`: at t = 0.2 neither wave has reached x = 0 or 1.
* **`riemann2d_cfg3.jl`, new initial condition.** The stock four-quadrant elixir
  implements *configuration 12*. We take
  **config 3** (four shocks, the mushroom jet). States transcribed from
  Schulz-Rinne (1993, doi:10.1137/0524006) and Kurganov & Tadmor (2002,
  doi:10.1002/num.10025); the exact quadrant table is in the file header.
  Boundary conditions are transmissive (`boundary_condition_do_nothing`) on all
  four sides rather than the stock `boundary_condition_subsonic`, because config
  3 is supersonic on parts of the boundary. `extra["riemann_bc"] = :dirichlet`
  switches to held initial states. **Known risk:** the stock elixir states "HLLC
  flux is strictly required for this problem"; the fixed baseline forbids a per-benchmark
  surface flux. The runs completed with the fixed flux (`results.csv`), so no
  `flux_hllc` exception was needed.
  The stock elixir's specialized `Trixi.compute_coefficients!` (which nudges
  outer LGL nodes inward by one ulp so an interface-aligned jump does not create
  a spurious in-element gradient) is reproduced verbatim, with jumps at
  x = y = 0.5 on a `2^L` mesh, they always land on interfaces, so it is
  load-bearing.
* **`sedov_2d.jl`, final time.** The AMR elixir runs to t = 12.5 on an adaptive
  mesh; the uniform-mesh subcell elixir runs to t = 3.0. Since we strip AMR, the
  uniform-mesh elixir is the right analogue, so the default is `(0.0, 3.0)`.
  Override with `config.tspan`.
* **`sedov_1d.jl` / `sedov_2d.jl`, `r0` held fixed.** The stock comment notes
  `r0 = 0.21875 = 3.5 × smallest dx` for a level-6 mesh. We keep the constant
  across the whole mesh sweep on purpose: the initial energy deposition must not
  change with resolution. At other levels `r0` is therefore no longer 3.5 dx.
* **`double_mach.jl` / `forward_step.jl`, positivity limiter made optional.**
  Both stock elixirs hard-wire `PositivityPreservingLimiterZhangShu`. the study
  runs these with *and* without it ("so robustness measures the capturing
  route rather than the safety net"), so it is opt-in via
  `extra["positivity"] = true`. Un-limited runs are expected to fail; that
  failure is recorded as data.

### 5.5 Deviation forced by Trixi itself, the `:idp` integrator

`SubcellLimiterIDP` cannot run under `SSPRK43`. It requires Trixi's own
`Trixi.solve(ode, Trixi.SimpleSSPRK33(stage_callbacks = (SubcellLimiterIDPCorrection(),
BoundsCheckCallback(...))))`, exactly as in
`examples/tree_2d_dgsem/elixir_euler_sedov_blast_wave_sc_subcell.jl`.
`solve_ode` in `common.jl` branches on this. **M6 therefore uses a different SSP
integrator (SSPRK33 vs SSPRK43) from M1–M5**, an unavoidable break in the fixed baseline's
"one SSP Runge-Kutta method" rule, which affects M6's wall-clock column.

---

## 6. Expensive cases

`double_mach` and `forward_step`:

* need a network download of an Abaqus mesh on first use (into `elixirs/meshes/`);
* with AMR stripped, reaching the stock elixirs' effective resolution takes uniform refinement and
  hours per run;
* are the only `P4estMesh` cases, so they exercise a code path none of the other seven touch.

They are declared in `experiments/matrix.toml` (`matrix_2d_expensive`) but neither was run, so they
appear in no result and their elixirs are untested beyond parsing. See the README.

---

## 7. Notes

1. **`standard_callbacks` returns a NamedTuple, not a bare `CallbackSet`** (field `callbacks`),
   because `save_audit` / `save_alpha` and the SSPRK43 stage limiter need handles that a
   `CallbackSet` hides. `run_matrix.jl` uses `cbs.callbacks`.
2. **`VariableLaplaceDiffusion{1,2}D` constructor.** A Trixi parabolic equation type must carry the
   hyperbolic equations. `_construct_variable_laplace` in `common.jl` tries
   `(sensor, equations; gradient_variables)` and falls back to `(sensor; gradient_variables)` on
   `MethodError`.
3. **CFL.** No default CFL is baked into the benchmarks; `config.cfl` is mandatory (0.5 in
   `matrix.toml`). Stock values (0.4 to 2.4, mostly with HLLC or the older Lax-Friedrichs flux) are
   not transferable: the surface flux here is less dissipative than the stock Lax-Friedrichs, and
   fixed-step `SSPRK43` has a different stability region than `CarpenterKennedy2N54`.
4. **`elixirs/meshes/`** holds downloaded artefacts and is gitignored.
