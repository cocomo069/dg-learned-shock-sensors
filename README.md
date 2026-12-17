# dg-learned-shock-sensors

Learned shock sensors for entropy-stable discontinuous Galerkin (DGSEM) solvers of the compressible Euler equations, built on [Trixi.jl](https://github.com/trixi-framework/Trixi.jl). Two small neural networks (a classifier and a regressor, 1441 parameters each) replace the modal-energy indicator inside Hennemann-Gassner blending. Everything else is held fixed, so the indicator is the only experimental variable. The study compares them with the classical indicator and with Persson-Peraire artificial viscosity on seven benchmarks, polynomial degrees 3 to 7, with an independent C++ finite-volume reference for the errors.

**Result: the learned classifier flags every element of a smooth isentropic vortex and costs up to 5000 times the classical density error at degree 7; the learned regressor is close to the classical indicator on shocks but is not better, and is worse at low degree on smooth flow.**

![Vortex convergence](figures/F05_vortex_convergence.png)

## Results

All numbers come from `experiments/results/results.csv` (458 rows). Method names: classical = `hg_classical`, Model A = `hg_nn_class` (classifier, alpha = 0.5 p), Model B = `hg_nn_reg` (regressor).

Isentropic vortex, one advection period, finest mesh (256 elements), L2 density error against the exact solution. The correct fraction of flagged elements is zero.

| Degree | Classical | Model A | Model B | A / classical | B / classical |
|---|---|---|---|---|---|
| 3 | 1.80e-4 | 1.00e-3 | 3.90e-4 | 5.6 | 2.16 |
| 4 | 1.64e-5 | 6.41e-4 | 2.55e-5 | 39 | 1.56 |
| 5 | 2.18e-6 | 3.99e-4 | 2.25e-6 | 183 | 1.03 |
| 6 | 3.16e-7 | 2.58e-4 | 3.16e-7 | 817 | 1.001 |
| 7 | 3.38e-8 | 1.73e-4 | 3.38e-8 | 5108 | 1.000 |

* The classical indicator flags 0 % of vortex samples. Model A flags 100 % at every degree and mesh; Model B flags 33 % pooled over all vortex runs, falling with degree from 65 % (degree 3) to 10 % (degree 7) of samples (column `flagged_frac`). Persson-Peraire viscosity gives the same error as the classical indicator here.
* Model A's error is nearly flat under mesh refinement. The mean blending coefficient is small (0.002 to 0.015) but never zero, and it appears to be enough to cap the convergence order. That mechanism was not isolated by an ablation.
* Fraction of (time, element) samples flagged, stalled runs excluded (see below):

| Benchmark | Classical | Model A | Model B |
|---|---|---|---|
| Sod | 0.014 | 0.886 | 0.023 |
| Shu-Osher | 0.010 | 0.990 | 0.020 |
| Sedov 1D | 0.075 | 0.999 | 0.139 |
| Kelvin-Helmholtz | 0.136 | 1.000 | 0.368 |
| 2D Riemann (config 3) | 0.134 | 1.000 | 0.416 |
| Sedov 2D | 0.416 | 1.000 | 0.738 |

* L1 density error against the reference, geometric mean of the ratio to the classical indicator over matched (degree, mesh) pairs: Sod A 1.83 and B 1.08 (B better in 1 of 9 pairs); Shu-Osher A 1.22 and B 1.16 (B better in 10 of 15); Sedov 1D A 1.47 and B 0.95 (B better in 6 of 9). There is no consistent gain for either network.
* Entropy diagnostic: no benchmark showed a positive dS/dt excursion for any method except the 2D Riemann problem, where all four methods did (classical 16 flagged analysis points, Persson-Peraire 16, Model A 12, Model B 11; largest excursion 7.63, classical, degree 5). That problem has four open boundaries and the diagnostic integrates dS/dt over the domain without subtracting the entropy flux through them, so a positive reading there includes entropy carried in through the boundary. It is not evidence of entropy production by the scheme, and it is no larger for the learned indicators than for the classical one.
* Training metrics (`training/runs/modelA/metrics.json`, validation ensemble, 2.4 % positives): at threshold 0.5, precision 0.277, recall 0.989, false-positive rate 6.4 %, ROC AUC 0.985. The classifier is excellent at ranking and poor at calibration, and deployment uses the raw probability with no threshold.
* Indicator-only cost: median per call 1.5e-5 s (classical), 2.1e-4 s (Model A), 2.3e-4 s (Model B), about 14 times. Whole-run wall-clock ratios of 1.5 to 3.1 are not reliable because some rows include compilation time.

### What the data set is, and is not

`results.csv` has 458 rows: 292 with `completed = true` and 166 failed. The 292 cover seven benchmarks at degrees 3 to 7, but `completed` only means the driver reached the final time with finite values. **44 of the 292 got there in one or a few very large time steps without resolving the flow**, and are not usable results: all 18 Sod runs of the three blending methods at degrees 6 and 7 (1 step), all 8 IDP rows (1 step), and all 18 Persson-Peraire Sedov runs (1 to 114 steps). Their density errors stay at the level of the initial condition (0.14 to 0.16 in L1 on Sod, against about 0.001 for a normal run). The cause of the Sod stalls has not been found. The tables above use only the remaining **248 runs**; `n_steps` identifies the others.

Degrees per benchmark: 3 to 7 for the vortex, Shu-Osher and Sod; 3, 5, 7 for the two Sedov cases; 3 and 5 for Kelvin-Helmholtz and the 2D Riemann problem. The 2D benchmarks other than the vortex have no reference solution, so they have total variation, flagged fraction and entropy diagnostics but no L1 error.

### Known gaps

* **Double Mach reflection and forward step.** The elixirs are written but no run exists, so there is no figure 8 and no data.
* **Learned viscosity (M5, `pp_nn_visc`).** Never trained. The weight file does not exist, so all 71 rows of that method failed.
* **Leaky-split control.** The deliberately leaky split manifest is included, but no model was trained on it, so no leakage number exists.
* **IDP limiter (M6).** There is no 1D implementation. The 2D runs either failed (95 rows) or took a single step (8 rows). No IDP comparison can be drawn.
* **Ablations** (smoothing off, positivity on and off, alternative flux, viscosity gradient variables, CFL refinement) are defined in `experiments/matrix.toml` but were not run.
* The training data are one-dimensional only, at degrees 3 and 5.

The expectations written down before the runs, and how they turned out, are in [`docs/preregistration.md`](docs/preregistration.md).

## Reproduce

Checked here with Julia 1.13.3, Trixi 0.17.5 and Python 3.12.

```bash
# C++ reference solver and acceptance test (needs CMake and a C++17 compiler)
make cpp
# Julia package tests, including the Trixi integration tier (about 15 min the first time)
make test
```

Package tests: 91 passed, 0 failed, 0 skipped (Julia 1.13.3). They include the Julia side of the MLP parity test against stored PyTorch outputs (maximum difference 0.0 at a tolerance of 1e-6). `ctest` for the C++ reference: 1 of 1 passed.

Two checks beyond the tests:

* One Sod run each of the classical indicator, Model A and Model B (degree 3, 100 elements) was rerun through `experiments/run_matrix.jl` and compared with the matching rows of `results.csv`. L1, L2, total variation, overshoot, alpha statistics, step count and entropy budget agree to about 1e-12 relative, and the flagged fractions and step counts match exactly.
* The C++ reference profiles in `reference/exact/` were regenerated; the Sedov profile is bit-identical and the Shu-Osher profile agrees to 3e-8 absolute.

Part of the workflow needs hours, a GPU or data that is not in this repository:

| Step | Command | Cost |
|---|---|---|
| Experiment matrix | `julia --project experiments/run_matrix.jl --phase matrix_1d` (see `experiments/README.md` for phases) | tens to hundreds of CPU-hours |
| Training data | `make data` | CPU-hours; generated files are not in the repository |
| Training | `python training/train.py --model A --data <h5> --splits data/splits/split_v1.json` | minutes on one GPU |
| Smoke test of the training code | `python training/make_synthetic_data.py`, then `train.py` on its output | seconds, CPU |
| Parity check | `python training/parity_test.py --check` | seconds |

The shipped weights were exported from the shipped checkpoints again here and are identical to the stored JSON files. The training itself was not rerun on the real data, because the 35 MB ensemble file is not in the repository. Evaluating the shipped Model A on the validation ensemble reproduces the stored ROC AUC (0.9848).

### Figures

`figures/` holds figures 1 to 7 and 9 to 13 (PDF and PNG). All scripts in `figures/scripts/` ran. Four read only files in the repository and can be rerun from a fresh clone: `fig01_schematic.py`, `fig05_vortex_convergence.py`, `fig11_pareto.py`, `fig12_confusion.py`. The other eight read the per-run HDF5 output of the experiment matrix, which is not in the repository (about 330 MB): `fig02_sod.py`, `fig03_shu_osher.py`, `fig04_alpha_xt.py`, `fig06_sedov_contours.py`, `fig07_riemann2d_schlieren.py`, `fig09_kelvin_helmholtz.py`, `fig10_entropy.py` and `fig13_sedov1d.py`. Point `LSC_RAW_DIR` at a directory produced by `run_matrix.jl` (its `results/raw`) to rerun them, and `LSC_FIG_OUT` to choose the output directory. The shipped figures were drawn with an older matplotlib; with the current one the data are identical but some minor tick labels overlap on log axes.

### Julia versions

The shipped `Manifest.toml` was resolved with Julia 1.11.9. On Julia 1.13.3 it instantiates but `RuntimeGeneratedFunctions 0.5.25` fails to precompile; `Pkg.update("RuntimeGeneratedFunctions")` (to 0.5.27) fixes it and nothing else changes. `run_matrix.jl` needed a small change for Julia 1.12 and later (the heavy packages are loaded after the script starts, so calls go through `invokelatest`).

## Layout

| Path | Contents |
|---|---|
| `src/` | Julia package: neural indicators, features, MLP, Persson-Peraire viscosity, entropy and alpha callbacks |
| `test/` | package tests and the cross-language MLP test vectors |
| `elixirs/` | one benchmark setup per file and the shared fixed baseline (`common.jl`) |
| `data/` | ensemble generator, labelling, run-level splits |
| `training/` | PyTorch training, evaluation, export, parity test, the two trained models |
| `reference/cpp/`, `reference/exact/` | independent C++17 finite-volume and exact Riemann solvers, and the reference profiles |
| `experiments/` | `matrix.toml`, the sweep driver and `results/results.csv` |
| `figures/` | figures and the scripts that draw them |
| `docs/` | methods, architecture, benchmark deviations, feature contract, preregistration note |

## Method in brief

DGSEM on Legendre-Gauss-Lobatto nodes with the entropy-conservative Ranocha volume flux, a local Lax-Friedrichs entropy-stable surface flux, SSPRK43, density times pressure as the indicator variable, alpha_max 0.5 and alpha_min 0.001 for every method. The networks take ten per-element features and are trained on randomised one-dimensional ensembles with a run-level train and validation split. The label combines an oscillation metric from a 4x refined run with the classical indicator's own decision. See [`docs/methods.md`](docs/methods.md).

## Tools and versions

Julia 1.13.3 (Manifest from 1.11.9), Trixi.jl 0.17.5, OrdinaryDiffEqSSPRK 2.3.2, HDF5.jl 0.17.3, Python 3.12 with PyTorch 2.7.1 (models trained on a Pascal GPU with CUDA 11.8), h5py, matplotlib, CMake and a C++17 compiler.

## Acknowledgements and licence of third-party code

Most elixirs are adapted from the examples shipped with Trixi.jl, and `src/viscosity.jl` follows Trixi's parabolic-term pattern. Trixi.jl is MIT licensed; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

MIT, see [`LICENSE`](LICENSE).
