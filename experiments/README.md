# `experiments/`: the sweep harness

Everything measured in this study is produced by exactly two files:

| file | role |
|---|---|
| `matrix.toml` | declarative encoding of the experiment design in `../docs/methods.md` (benchmarks × degrees × mesh levels × methods M1–M6), the `[ablations]`, and the `[phases]` that group them |
| `run_matrix.jl` | CLI driver: expands a phase, skips what is already done, runs the rest, appends one tidy row per run to `results/results.csv` |

Nothing else in the repository writes `results.csv`. Every figure and table is
generated *from* that file plus the per-run artifacts, never from a live solver.

---

## Quick start

```bash
# see what exists and what it costs
julia --project experiments/run_matrix.jl --list-phases

# see what a phase would do; instant, loads no solver
julia --project experiments/run_matrix.jl --phase baselines --dry-run

# actually run it
julia --project experiments/run_matrix.jl --phase baselines

# narrow the selection
julia --project experiments/run_matrix.jl --phase matrix --only benchmark=sod
julia --project experiments/run_matrix.jl --phase matrix --only benchmark=sod --only degree=3,5
julia --project experiments/run_matrix.jl --phase ablations --only ablation=positivity_on
```

Set threads explicitly; 2D runs are the only place they matter:

```bash
JULIA_NUM_THREADS=$(nproc) julia --project experiments/run_matrix.jl --phase matrix_2d_cheap
```

---

## Phases

| phase | what it runs | needs trained weights? | advertised cost |
|---|---|---|---|
| `smoke` | the go/no-go checks: (S1) a **constant-α** custom indicator inside `VolumeIntegralShockCapturingHG` on Sod; (S2) an **entropy-conservation check**: smooth periodic vortex, purely entropy-conservative surface flux, `alpha_max = 0`, dS/dt must vanish to time-integration error; (S3) the learned indicator driving α live on Sod | S3 only (auto-skipped if absent) | ~0.2 CPU-h |
| `baselines` | M1 (`hg_classical`) and M2 (`pp_visc`) over the full 1D set (Sod, Shu-Osher, Sedov-1D) at every declared degree and mesh level | no | ~6 CPU-h |
| `matrix_1d` | the 1D third of the full matrix, all six methods | yes | ~20 CPU-h |
| `matrix_2d_cheap` | Sedov-2D, isentropic vortex, 2D Riemann config 3, Kelvin–Helmholtz | yes | ~45 CPU-h |
| `matrix_2d_expensive` | double Mach reflection + forward-facing step | yes | ~90 CPU-h |
| `matrix` | everything above in one go | yes | ~160 CPU-h |
| `ablations` | all seven entries of `[ablations]` | partly | ~25 CPU-h |

`matrix` ≈ `matrix_1d` + `matrix_2d_cheap` + `matrix_2d_expensive`, which was budgeted at
**120 to 200 CPU-hours** for the full matrix. The sub-phases exist
so the expensive 2D half can be run on another machine while the 1D half runs
locally; because rows are keyed by `run_id`, running `matrix` afterwards costs
nothing for anything already recorded.

`matrix*` and `ablations` are heavy-CPU phases. `smoke` is cheap; `baselines` is 1D only and
modest. Only the 1D and cheap 2D parts of `matrix` were run for the shipped
`results/results.csv`; the ablations and the `matrix_2d_expensive` phase were not.

### The ablations

| name | knob moved (exactly one) | why |
|---|---|---|
| `alpha_smooth_off` | `alpha_smooth = false` | how much of the behaviour is the shared smoothing tail (see `../docs/methods.md`) rather than the sensor |
| `positivity_off` / `positivity_on` | Zhang–Shu stage limiter | robustness should measure the capturing route, not the safety net, so the paired arms compare with and without it |
| `volume_flux_chandrashekar` | `flux_ranocha` → `flux_chandrashekar` | the single flux sensitivity run |
| `visc_gradient_conservative` / `visc_gradient_entropy` | `gradient_variables` | the entropy-variable fix: the naive conservative-variable Laplacian *may* show positive dS/dt; the entropy-variable flavour must not |
| `cfl_refinement` | `cfl` 0.5 → 0.125 | the time-integration confound |

---

## Restartability

A run is identified by its `run_id`:

```
{phase}[.{ablation-or-label}]__{benchmark}__{method}__N{degree}__L{mesh_value}__C{cells}
```

`L` is the raw mesh entry from `matrix.toml` (element count in 1D,
`initial_refinement_level` in 2D); `C` is the resulting element count, so the id
is unambiguous across mesh conventions.

Before doing anything the driver reads `results/results.csv`, collects every
`run_id` already present, and drops those rows from the work list. Consequences:

* An interrupted phase resumes by **rerunning the identical command**. Partial
  results always survive.
* A row is written for failures too (`completed=false` plus a `fail_reason`),
  so a crashed run is *recorded*, not retried forever. Robustness is data.
* To retry only the failures: `--retry-failed`.
* To ignore the CSV entirely: `--force`.
* To stop after N runs (a timed overnight window): `--max-runs N`.

Deleting a row from `results.csv` is the supported way to request a single rerun.

---

## Output layout

```
experiments/results/
  results.csv                  one tidy row per run, the only file figures read for scalars
  raw/<run_id>/
    entropy_audit.csv          t, S, dS/dt            (EntropyAuditCallback)
    entropy_audit.summary.csv  cum_dissipation, max_violation, n_violations, tol
    alpha.h5                   /t, /alpha (nt,nelem), /x_centroids   (AlphaRecorderCallback)
    snapshot.h5                final state, written by this driver (schema below)
    error.log                  present only when the run failed
```

`results/raw/` is not part of the repository; it is regenerable from the seeds. `results/results.csv` is shipped.

### `snapshot.h5` (written by `run_matrix.jl`, frozen)

| dataset | shape | meaning |
|---|---|---|
| `/u` | `(nvars, nnodes[, nnodes], nelements)` | conservative variables on the LGL nodes at `t_final` |
| `/node_coordinates` | `(dim, nnodes[, nnodes], nelements)` | matching node coordinates |
| `/x_cut`, `/rho_cut` | `(n_sample,)` | density resampled on a uniform grid along the cut line (the whole domain in 1D; the `cut_value` node row in 2D) |
| `/rho_ref_cut` | `(n_sample,)` | reference on the same grid, all-`NaN` when no reference exists |
| `/t` | scalar | final time |

Attributes: `run_id, benchmark, method, degree, cells, dim, cut_value, schema_version`.

---

## `results.csv` schema (frozen, v1)

Column order is load-bearing: the figure scripts index by name, but the
regression tests check the header verbatim. Changing it means bumping
`RESULTS_SCHEMA_VERSION` in `run_matrix.jl` and regenerating everything.

| column | type | definition |
|---|---|---|
| `run_id` | str | as above; primary key |
| `phase` | str | phase the row was produced by |
| `method` | str | `hg_classical` (M1), `pp_visc` (M2), `hg_nn_class` (M3), `hg_nn_reg` (M4), `pp_nn_visc` (M5), `idp` (M6) |
| `benchmark` | str | key from `[benchmarks]` |
| `dim` | int | 1 or 2 |
| `degree` | int | polynomial degree N |
| `cells` | int | **element count** of the mesh (1D: elements; 2D: `n_trees·(2^level)^dim`) |
| `cfl` | float | CFL used |
| `completed` | bool | `true` when the driver reached `t_final` with finite values. It does **not** mean the flow was resolved: 44 of the 292 completed rows got there in one or a few very large steps (see the README); check `n_steps` |
| `fail_reason` | str | first 240 chars of the exception; commas, quotes and newlines replaced by `;` |
| `t_final` | float | requested final time |
| `l1_rho` | float | volume-normalized L¹ density error vs the reference; `NaN` if no reference |
| `l2_rho` | float | volume-normalized L² density error |
| `tv_rho` | float | total variation of density on the uniform cut grid |
| `overshoot` | float | `max(0, max ρ_num − max ρ_ref) / (max ρ_ref − min ρ_ref)` |
| `undershoot` | float | `max(0, min ρ_ref − min ρ_num) / (max ρ_ref − min ρ_ref)` |
| `alpha_mean` | float | mean of α over **all recorded times × elements** |
| `alpha_max_seen` | float | max of α over all recorded times × elements |
| `flagged_frac` | float | fraction of (time, element) samples with `α > alpha_min` |
| `false_positive_frac` | float | `= flagged_frac` on benchmarks marked `smooth = true` (the vortex, where the correct answer is zero); `NaN` elsewhere |
| `entropy_cum` | float | `cum_dissipation` from `entropy_audit.summary.csv` |
| `entropy_max_violation` | float | largest positive dS/dt excursion beyond tolerance |
| `entropy_n_violations` | int | number of analysis points violating beyond tolerance |
| `walltime_s` | float | wall-clock of `run_elixir` only (setup + integration, no post-processing) |
| `dof` | int | `cells · (degree+1)^dim`, scalar DOF per variable |
| `n_steps` | int | accepted time steps (`sol.stats.naccept`) |
| `indicator_time_s` | float | **seconds per single indicator evaluation**, mean of 100 calls after one warm-up; `NaN` when the method exposes no indicator callable |
| `seed` | int | RNG seed from `[defaults]` |
| `julia_threads` | int | `Threads.nthreads()` at run time |
| `timestamp` | str | local `YYYY-MM-DDTHH:MM:SS` at row-write time |

### Frozen conventions worth knowing before you read a number

* **`indicator_time_s` is per evaluation**, not the 100-call total. Multiply by
  `n_steps` × (RK stages) for an upper bound on total indicator cost.
* **`l1_rho` / `l2_rho` are volume-normalized** (divided by the measure of the
  sampled domain), so they are comparable across mesh levels.
* **Errors on the isentropic vortex use the collocated LGL quadrature**, not the
  uniform-grid sampler, because sampling would pollute the observed convergence order.
  Every other benchmark uses the uniform grid (`n_sample = 4000` by default).
* **`overshoot` / `undershoot` are normalized by the reference density range**,
  so they are dimensionless and comparable across benchmarks.
* **α statistics are pooled over time**, not taken at `t_final`. A method that
  triggers hard early and relaxes still shows a high `alpha_max_seen`.

---

## Reference solutions

`run_matrix.jl` picks the error reference from the benchmark's `reference` key:

| value | source |
|---|---|
| `exact_csv` | `reference/exact/{bench}_{n}_{scheme}.csv` (largest `n` wins). If missing **and** the benchmark is Sod, an inline pure-Julia Toro exact Riemann evaluator is used instead and a note is logged. |
| `analytic_ic` | the elixir's `initial_condition` evaluated at `t_final` (Trixi ICs are functions of `(x, t)`, so for the advected vortex this *is* the exact solution) |
| `fine_csv` | the C++ high-resolution FV reference, same filename convention |
| `none` | no reference: `l1_rho`, `l2_rho`, `overshoot`, `undershoot` are `NaN`; `tv_rho` is still computed |

Missing references never fail a run (they produce `NaN` and a log line).

---

## Contract notes (resolved ambiguities)

* **Constant-α smoke run.** `:hg_classical` is used with
  `extra = {indicator = "constant_alpha", alpha_const = 0.3}` rather than adding
  a seventh method symbol, so `elixirs/common.jl` keeps exactly the six methods
  of the study.
* **`MethodConfig` construction.** The driver first tries keyword construction
  (`method`, `degree`, `cells` / `refinement`, `cfl`, `tspan`, `weights_path`,
  `extra`) and falls back to the positional order sketched in
  the positional order of `elixirs/common.jl` on `MethodError`.
* **`diagnostics`** is read defensively: `Dict{Symbol,…}`, `Dict{String,…}`,
  `NamedTuple` and plain structs all work. The only key the driver looks for is
  `:indicator` (for the microbenchmark), and its absence is not an error.
* **TOML parsing** goes through `Base.TOML` when the `TOML` stdlib is not a
  declared dependency of `Project.toml`, so the driver adds no dependency.
