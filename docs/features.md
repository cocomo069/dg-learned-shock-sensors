# Feature contract v1 (frozen)

This file is the single source of truth for the learned-indicator input vector. It is
implemented identically in `src/features.jl` (live inference and data generation) and assumed
by `training/*.py`. Any change bumps the version and the `feature_config_hash` embedded in
exported weights (`v1` hash string: `"lsc-features-v1"`). Julia refuses weights whose hash
mismatches.

**Indicator variable:** q(u) = rho * p (Trixi `density_pressure`).

**Per-element quantities** (element e, polynomial degree N, LGL nodes):
- Nodal values q_i; modal Legendre coefficients m_j via `basis.inverse_vandermonde_legendre`
  (exactly as IndicatorHennemannGassner does).
- HG energies: TE = sum_j m_j^2, TE1 = TE - m_N^2, TE2 = TE1 - m_{N-1}^2.
- Cell means qbar over the element and face neighbors (1D: L,R; 2D: W,E,S,N).
- scale = max(|qbar_e|, all |qbar_neighbors|, max_i |q_i|, 1e-14).

**Feature vector (length 10, dimension-agnostic):**

| # | definition (1D) | 2D rule |
|---|---|---|
| f1 | (TE - TE1)/TE, 0 if TE = 0 | same, from full 2D modal matrix (HG 2D convention) |
| f2 | (TE1 - TE2)/TE1, 0 if TE1 = 0 | same |
| f3 | least-squares slope of log10(|m_j|+1e-14) vs j, j=0..N | slope of log10(sqrt(E_k)+1e-14) vs k, E_k = sum of m^2 over total-degree shell jx+jy=k |
| f4 | qbar_e / scale | same |
| f5 | min(qbar_L, qbar_R) / scale | min over 4 neighbors / scale |
| f6 | max(qbar_L, qbar_R) / scale | max over 4 neighbors / scale |
| f7 | |qbar_R - qbar_L| / (2*scale) | max over directions of the directional centered jump |
| f8 | |qbar_L - 2*qbar_e + qbar_R| / scale | max over directions of directional second difference |
| f9 | (max_i q_i - min_i q_i) / scale | same |
| f10 | (N - 3)/4 (degrees 3..7 -> 0..1) | same |

Properties: invariant to scaling q -> c*q (c>0); mirror-symmetric; fixed length across
degrees and dimensions; boundary elements replicate the element's own mean for missing
neighbors (record a `boundary` flag alongside, not fed to the net in v1).

**Recorded per sample (data pipeline):** features f1..f10, degree N, run id, element id,
time index, boundary flag, HG raw alpha (post alpha_min-zeroing and alpha_max clip,
PRE-smoothing), HG smoothed alpha, HG energy E_e, consensus label y (see methods.md), label
disagreement bit.

**Training targets:** Model A: y (BCE, class-weighted). Model B: HG raw alpha (MSE +
sparsity penalty lambda*mean(alpha_hat), lambda = 1e-3 initial).

**Deployment mapping (see methods.md):** classifier alpha_e = alpha_max * p_e; regressor
alpha_e = min(alpha_max, clamp(alpha_hat, 0, 1)); both then alpha_min zeroing + Trixi
`apply_smoothing!`: identical tail to the classical indicator.

**MLP weight JSON schema:**
```json
{
  "feature_config_hash": "lsc-features-v1",
  "n_features": 10,
  "layers": [
    {"W": [[...]], "b": [...], "act": "tanh"},
    {"W": [[...]], "b": [...], "act": "sigmoid"}
  ]
}
```
`W` is row-major, shape (out, in): y = act(W x + b). Allowed act: tanh, relu, sigmoid,
identity.
