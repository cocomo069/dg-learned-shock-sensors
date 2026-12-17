# Architecture

The package plugs into Trixi.jl through its public interfaces only. No Trixi internals are
modified. Sources were read against the Trixi.jl source tree at version 0.17.4-DEV (upstream
commit 37ff4ac); the manifest resolves Trixi 0.17.5 (see the README for the versions the tests ran
with).

## Trixi facts the design relies on

1. **Custom indicators.** An indicator is a callable struct `<: Trixi.AbstractIndicator` with
   `(ind)(u, mesh, equations, dg::DGSEM, cache; kwargs...)` that fills and returns one alpha per
   element, and a `Trixi.create_cache(::Type{MyIndicator}, equations, basis)` method.
   Smoothing is `Trixi.apply_smoothing!`, which the learned indicators call themselves so that
   the post-processing is identical to the classical indicator.
2. **Classical indicator.** `IndicatorHennemannGassner` computes the modal energy fractions of
   `density_pressure`, applies a sigmoid with a degree-dependent threshold, then alpha_min
   zeroing, alpha_max clipping and smoothing. The learned indicators reuse that tail.
3. **No neural indicator upstream.** Trixi's old `IndicatorNeuralNetwork` was removed, and
   SmartShockFinder.jl is pre-alpha and pinned to old Trixi versions. The indicator types here are
   written against the current public interface; SmartShockFinder was used only to cross-check
   feature definitions. The contribution is the controlled comparison and the entropy diagnostics,
   not the existence of a neural sensor.
4. **Entropy diagnostics.** Trixi's `AnalysisCallback` can report `entropy` and
   `entropy_timederivative`. The latter is not exported, so the audit callback calls it by its
   qualified name.
5. **Parabolic terms.** Trixi ships `LaplaceDiffusion` (conservative-variable gradients) and
   `LaplaceDiffusionEntropyVariables`, but both take a constant scalar diffusivity. The elementwise
   Persson-Peraire coefficient needs its own equation type, which `src/viscosity.jl` provides as a
   structural copy of the Trixi pattern (see `THIRD_PARTY_NOTICES.md`).

## Package (`src/`)

| File | Contents |
|---|---|
| `LearnedShockCapturing.jl` | module, includes, exports |
| `indicators.jl` | `IndicatorConstantAlpha` (smoke test), `IndicatorNeuralClassifier` (Model A), `IndicatorNeuralRegressor` (Model B); each with a cache, the call operator, and the shared HG tail |
| `features.jl` | per-element feature vector of `features.md`, the single implementation used by both the live indicator and the data generator |
| `mlp.jl` | dependency-free multilayer perceptron, `load_mlp(path)` for the JSON weight schema, hash check |
| `viscosity.jl` | Persson-Peraire sensor, per-element viscosity, `VariableLaplaceDiffusion1D/2D` in two gradient-variable flavours |
| `entropy_callback.jl` | `EntropyAuditCallback`: cumulative dissipation, largest positive dS/dt, violation count, per-run CSV |
| `alpha_recorder.jl` | `AlphaRecorderCallback`: alpha per element per analysis step, written to HDF5 (space-time maps and Model B targets) |

## Elixirs (`elixirs/`)

`common.jl` defines `MethodConfig`, the fixed baseline of `methods.md`, `build_solver`,
`build_semidiscretization`, `standard_callbacks`, `solve_ode` and `run_elixir`. Each benchmark file
defines `setup_<name>(config)` and registers itself, so method x benchmark x degree x mesh is a
data sweep. `benchmarks.md` lists how each setup differs from the stock Trixi example.

## Data pipeline (`data/`)

`generate_ensemble.jl` runs seeded randomised problems with the classical indicator and records
features, raw and smoothed alpha, the modal energy, cell means and the oscillation metric from a
4x-element reference run. `labelling.jl` turns the metric into consensus labels, `split.jl` writes
run-level split manifests. `data/README.md` has the HDF5 schema.

## Training (`training/`)

`dataset.py` reads the HDF5 ensemble, `models.py` builds the two networks, `train.py` trains and
exports (class balancing, early stopping on the validation ensemble, fixed seeds),
`export.py` writes the JSON weights with the feature hash, `eval.py` scores a trained model on a
held-out ensemble, and `parity_test.py` writes the cross-language test vectors.

## Reference solver (`reference/cpp/`)

Plain C++17: an exact Riemann solver (Toro, chapter 4), and a finite-volume solver with MUSCL-Hancock
or component-wise WENO5 reconstruction, HLLC flux and SSPRK3 time stepping. It shares no code with
Trixi, so the density errors in `results.csv` are not measured against the implementation under
test. `ctest` runs an acceptance test against Toro's star-state table and the Sod L1 error.

## Harness (`experiments/`) and figures (`figures/`)

`run_matrix.jl` expands a phase of `matrix.toml`, skips runs already recorded, runs each inside
try/catch and appends one row per run to `results/results.csv`. Failures are recorded rather than
retried. The figure scripts read `results.csv`, the recorded per-run HDF5 files and the reference
profiles, and write PNG and PDF into `figures/`.
