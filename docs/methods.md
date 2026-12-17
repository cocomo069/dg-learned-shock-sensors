# Methods and fixed numerical baseline

This page states what is compared, which numerical choices are held fixed, how the learned
indicators are deployed, and how the training labels are built. Code comments elsewhere in the
repository refer to the section names used here.

## Equations and entropy diagnostic

Compressible Euler equations in one or two dimensions, ideal gas with gamma = 1.4. The entropy
pair is S(u) = -rho s / (gamma - 1) with s = ln(p) - gamma ln(rho); the entropy variables are
w = dS/du.

The discretisation is DGSEM on Legendre-Gauss-Lobatto nodes with collocated quadrature, so the
summation-by-parts property M D + (M D)^T = B holds. The volume term is flux differencing with
an entropy-conservative two-point flux f#, and the surface flux is f* = f# + d, with d a
dissipation term satisfying (w_L - w_R)^T d <= 0. This gives a semidiscrete entropy inequality
per element.

**Blending.** The Hennemann-Gassner (HG) volume integral mixes the high-order DG residual with a
first-order finite-volume (FV) residual on the N+1 LGL subcells, using one coefficient
alpha_e in [0, 1] per element:

    R_blend = (1 - alpha_e) R_DG + alpha_e R_FV

Both operators satisfy the entropy inequality and the inequality is linear in the residual, so
the blend satisfies it for any alpha_e in [0, 1]. This is the only entropy statement the study
makes: the network controls how much entropy is dissipated, not the sign. The study does not
claim that a learned indicator is "entropy stable" in any stronger sense.

**Entropy diagnostic.** At every analysis step the code evaluates the total entropy
S(t) = sum_e sum_i w_i J_i S(u_i) and its semidiscrete derivative dS/dt = sum_e sum_i w_i J_i
w_i^T du_i/dt (Trixi's `entropy_timederivative`). `EntropyAuditCallback` accumulates the
cumulative dissipation, the largest positive excursion and the number of analysis points whose
dS/dt exceeds a round-off tolerance. These appear in `results.csv` as `entropy_cum`,
`entropy_max_violation` and `entropy_n_violations`. The derivative mixes spatial and temporal
effects under explicit Runge-Kutta, so it is a semidiscrete diagnostic and not a proof of
temporal entropy stability.

## Methods

| Label | Method symbol | Description |
|---|---|---|
| M1 | `hg_classical` | HG blending with the classical modal-energy indicator (`IndicatorHennemannGassner`) |
| M2 | `pp_visc` | Persson-Peraire sensor with an elementwise artificial viscosity (parabolic term) |
| M3 | `hg_nn_class` | HG blending, alpha from the learned classifier (Model A) |
| M4 | `hg_nn_reg` | HG blending, alpha from the learned regressor (Model B) |
| M5 | `pp_nn_visc` | learned viscosity amount in the Persson-Peraire route. Defined, never trained or run |
| M6 | `idp` | HG blending plus IDP subcell limiting, as a robustness reference. 2D only |

`hg_constant` is an extra method that assigns one fixed alpha to every element. It exists only to
test that a custom indicator plugs into Trixi's blending integral.

**Classical indicator.** With Legendre coefficients q_j of the indicator variable
q = rho p, the energy fractions are E = max(q_N^2 / sum_{j<=N} q_j^2, q_{N-1}^2 / sum_{j<=N-1} q_j^2)
and alpha = 1 / (1 + exp(-(s/T)(E - T))) with T = 0.5 * 10^(-1.8 (N+1)^(1/4)). The result is zeroed
below alpha_min, capped at alpha_max and smoothed over neighbouring elements.

**Persson-Peraire viscosity.** The smoothness sensor is s_e = log10(<u - u~, u - u~> / <u, u>),
with u~ the degree N-1 projection, mapped to nu_e through a sine ramp. The term div(nu_e grad u)
is discretised with a BR1-type parabolic scheme. Two gradient-variable flavours are implemented:
conservative-variable gradients (the naive form, which is not guaranteed to dissipate entropy)
and entropy-variable gradients (dissipative by construction, mirroring Trixi's
`LaplaceDiffusion` and `LaplaceDiffusionEntropyVariables`). `matrix.toml` runs the conservative
flavour by default and the entropy-variable flavour as an ablation. The ablation arms are
defined but were not run (see the README).

## Learned indicators

Both models are small multilayer perceptrons (10 inputs, two hidden layers of 32 tanh units, one
sigmoid output, 1441 parameters) over the feature vector defined in `features.md`.

* **Model A (classifier).** Class-weighted binary cross-entropy against the consensus label
  (below), positive weight 3. Deployed as alpha_e = alpha_max * p_e with no thresholding.
* **Model B (regressor).** Mean squared error against the classical indicator's raw alpha (after
  alpha_min zeroing and alpha_max clipping, before smoothing), plus a sparsity penalty
  lambda * mean(alpha_hat) with lambda = 1e-3. Deployed as alpha_e = min(alpha_max, clamp(alpha_hat, 0, 1)).

In both cases the result then goes through the same alpha_min zeroing, alpha_max clip and
neighbour smoothing as the classical indicator, by calling Trixi's own `apply_smoothing!`. This is
what makes the indicator the only experimental variable. Training uses PyTorch; the weights are
exported to JSON (`training/runs/*/weights.json`) and evaluated by a dependency-free forward pass in
`src/mlp.jl`. The two implementations are checked against each other to 1e-6 (`test/test_mlp_parity.jl`
and `training/parity_test.py`). Julia refuses weight files whose `feature_config_hash` differs from
`lsc-features-v1`.

The hyperparameter grid is fixed in `training/models.py` (`HPARAM_GRID`) and both production
models sit inside it. Selection used the validation ensemble only, never the named benchmarks.

## Fixed numerical baseline

Every method and every benchmark uses the following unless an ablation changes exactly one entry.
It is encoded once, in `elixirs/common.jl`, and the elixirs may not override it silently.

| Quantity | Value |
|---|---|
| Ratio of specific heats | 1.4 |
| Volume flux | `flux_ranocha` |
| Surface flux | `FluxPlusDissipation(flux_ranocha, DissipationLocalLaxFriedrichs())` |
| FV (subcell) flux | same as the surface flux |
| Sensitivity volume flux (one run) | `flux_chandrashekar` |
| alpha_max / alpha_min / smoothing | 0.5 / 0.001 / on |
| Indicator variable | density times pressure |
| Time integrator | SSPRK43, fixed step from a `StepsizeCallback`, CFL 0.5 |
| Mesh | `TreeMesh`, uniform (adaptive refinement removed from every stock elixir) |
| Zhang-Shu positivity limiter | thresholds (5e-6, 5e-6); on for the viscosity route and for the Sedov, double Mach and forward-step cases, off elsewhere unless an ablation says otherwise |

Two documented exceptions: the double Mach reflection and the forward step need `P4estMesh`, and
the `idp` method must be run with Trixi's `SimpleSSPRK33` with stage callbacks, so it uses a
different integrator from the other methods.

## Labels and data splits

Training data are randomised one-dimensional ensembles at degrees 3 and 5 (shock tubes of random
states, smooth fields, steep but smooth tanh profiles as hard negatives, isolated contacts and
superpositions). For each ensemble run the same problem is also run with 4x as many elements at
the same degree, projected back onto the coarse element by L2 projection on the LGL quadrature. The
oscillation metric is the normalised excess total variation of the coarse solution over the
projected reference.

The consensus label is y = (metric > threshold) AND (classical alpha > alpha_min). The threshold is
chosen once, by an Otsu split of the metric distribution (0.2437 for the shipped data, recorded in
`data/splits/label_calibration_1d.json`). The disagreement between the two routes is stored per
sample.

The split is by run, never by element: neighbouring time steps of one run are near duplicates, so an
element-level split leaks. Training and validation are disjoint random ensembles at degrees 3 and 5.
The test set is the named benchmarks only, at degrees 3 to 7. `data/splits/split_leaky_v1.json` is a
deliberately wrong split with validation runs inside the training set; it exists to demonstrate the
leakage and must never be used to select a model. No leakage number was produced (see the README).

## Metrics

* Density error against an exact solution (Sod, vortex) or against a fine reference from the
  independent C++ solver (Shu-Osher, Sedov 1D): L1 and L2, volume-normalised.
* Total variation of density along a cut line, overshoot and undershoot normalised by the
  reference density range.
* Fraction of (time, element) samples with alpha > alpha_min (`flagged_frac`), which is also the
  false-positive rate on the smooth vortex, where the correct answer is zero.
* Entropy diagnostics as above.
* Wall-clock and indicator-only time per evaluation. Wall-clock in `results.csv` comes from single
  runs on a shared machine and includes compilation in some rows, so it is indicative only.

## Benchmarks

| Benchmark | Dim | Degrees run | Final time | Reference |
|---|---|---|---|---|
| Sod shock tube | 1D | 3 to 7 | 0.2 | exact Riemann solution |
| Shu-Osher | 1D | 3 to 7 | 1.8 | C++ WENO5, 8000 cells |
| Sedov blast | 1D | 3, 5, 7 | 12.5 | C++ MUSCL-Hancock, 8000 cells |
| Sedov blast | 2D | 3, 5, 7 | 12.5 | none |
| Isentropic vortex | 2D | 3 to 7 | 20 | exact solution |
| 2D Riemann, configuration 3 | 2D | 3, 5 | 0.3 | none |
| Kelvin-Helmholtz | 2D | 3, 5 | 3 | none |
| Double Mach reflection, forward step | 2D | declared in `matrix.toml`, not run | | none |

The 2D benchmarks without a reference have no error columns; only total variation, alpha statistics
and entropy diagnostics are available for them. Per-benchmark deviations from the stock Trixi
examples are listed in `benchmarks.md`.
