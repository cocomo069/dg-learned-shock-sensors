# Preregistration note

Written on 24 August 2026, before any experiment was run. The first result row in
`experiments/results/results.csv` is stamped 31 August 2026. The expectations below are the
original text, lightly edited only to remove references to planning documents that are not part of
this repository. The outcome of each is in the dated addendum at the end and, with numbers, in the
README.

## Expected outcomes

1. **Primary expectation.** The learned indicators (M3, M4) match the classical indicator (M1) on
   shock resolution within a few percent in L1, do noticeably better on the Shu-Osher
   smooth-extrema false-positive test, cost 5 to 25 % more per step from per-element inference,
   and degrade when the polynomial degree leaves the training range (trained at 3 and 5, tested
   at 3 to 7).
2. **Persson-Peraire route (M2)** smears shocks more and is more parameter-sensitive than
   blending. This is the known result and doubles as a fairness check on the harness.
3. **Entropy.** All blending-based methods (M1, M3, M4, M6) show semidiscrete dS/dt <= 0 up to
   time-integration error for any alpha in [0, 1], learned or not. Learned indicators dissipate
   less total entropy on smooth-dominated cases (fewer triggers) and about the same near strong
   shocks. The artificial-viscosity route with conservative-variable gradients (M2, M5) may show
   positive excursions; the entropy-variable flavour must not. If no violations appear in the
   conservative flavour, that is reported and explained.
4. **Leakage demonstration.** A deliberately wrong random element-level split reports
   near-perfect accuracy; the run-level split does not. Both numbers are to be published.

## Commitments

* Negative results are published as they come out. "Matched but did not beat, cost more, degraded
  off the training degree" is the missing control experiment.
* No tuning until the network wins. The hyperparameter grid is declared in `training/models.py`
  before training, selection uses the validation ensembles only, never the named benchmarks.
* Claim discipline. The correct entropy statement is: the blending framework is entropy stable for
  any coefficient in [0, 1], including one produced by a network; the network controls how much
  entropy is dissipated, not the sign. The study does not claim that "our indicator is entropy
  stable".
* Semidiscrete scope. The measured dS/dt mixes spatial and temporal effects under explicit
  Runge-Kutta, so the semidiscrete derivative and a CFL-refinement study are to be reported
  separately.

## Addendum, written after the runs

Numbers are from `experiments/results/results.csv`, with the 44 stalled runs left out
(see the README for how those are identified).

1. **Not met.** Model A (classifier) flagged 89 to 100 % of all (time, element) samples on every
   benchmark and had a geometric-mean L1 error 1.2 to 1.8 times that of M1 on the 1D shock cases.
   Model B (regressor) was within -5 % to +16 % of M1 in geometric-mean L1, better in 10 of 15
   Shu-Osher pairs, and not clearly better overall. Neither was noticeably better on Shu-Osher
   as a whole. Wall-clock cost was not measured cleanly enough to check the 5 to 25 % figure.
2. **Not checked.** The Persson-Peraire route ran to completion on Sod, Shu-Osher, the vortex,
   Riemann and Kelvin-Helmholtz, but its Sedov runs stalled (1 to 114 very large steps), and no
   parameter sweep was done.
3. **Met, with one caveat.** No blending run showed a positive excursion on any benchmark whose
   boundaries exchange no entropy. Excursions appeared for all four methods on the 2D Riemann
   problem (16 flagged analysis points for M1, 12 for Model A, 11 for Model B, 16 for M2), whose
   open boundaries let entropy flow in; the diagnostic does not subtract that flux. The
   conservative and entropy-variable viscosity flavours were not compared (the ablation was not
   run), and neither was the CFL-refinement study.
4. **Not done.** The leaky-split control was not trained, so no leakage number exists.
