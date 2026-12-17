# =============================================================================
# data/labelling.jl  --  labelling support for the ensemble generator
#
# Contains, in order:
#   1. An exact replication of Trixi's Hennemann-Gassner element indicator so
#      that BOTH the raw (pre-smoothing) alpha AND the modal energy E_e can be
#      recorded. Trixi's own indicator only exposes the *smoothed* alpha
#      through `indicator.cache.alpha`.
#   2. Exact L2 projection operators from a uniformly refined patch of `r^dim`
#      fine elements back onto one coarse element (the labelling rule labelling
#      reference), built from Trixi's LGL / Legendre machinery.
#   3. The total-variation based oscillation metric.
#   4. `selftest_labelling()` -- unit tests of the projection on polynomials.
#
# All Trixi symbols used here were read from 10_Vendor/Trixi.jl @ v0.17.4-DEV:
#   Trixi.gauss_lobatto_nodes_weights   src/solvers/dgsem/basis_lobatto_legendre.jl:570
#   Trixi.vandermonde_legendre          src/solvers/dgsem/basis_lobatto_legendre.jl:711
#   Trixi.polynomial_interpolation_matrix  .../basis_lobatto_legendre.jl:444
#   basis.nodes / .weights / .inverse_vandermonde_legendre  (struct, line 17)
#   Trixi.nnodes(basis)
# =============================================================================

using LinearAlgebra

"""
    legendre_vandermonde(nodes, N) -> V

`V[i, m] = Ptilde_{m-1}(nodes[i])` for m = 1..N+1, using Trixi's
`legendre_polynomial_and_derivative`, which returns the L2-ORTHONORMAL Legendre
polynomials on [-1, 1] (it multiplies by sqrt(N + 1/2); see
Trixi.jl/src/solvers/dgsem/basis_lobatto_legendre.jl:677-708). So
integral(Ptilde_m * Ptilde_n, -1, 1) = delta_mn, which is what makes the
projection formula below a plain dot product.

We do NOT call `Trixi.vandermonde_legendre` here: that function ends with
`inv(vandermonde)` and therefore only works for a SQUARE Vandermonde, whereas
the projection needs the Vandermonde evaluated at an oversampled (non-square)
set of quadrature points.
"""
function legendre_vandermonde(nodes::AbstractVector, N::Integer)
    V = zeros(Float64, length(nodes), N + 1)
    for i in eachindex(nodes), m in 1:(N + 1)
        V[i, m], _ = Trixi.legendre_polynomial_and_derivative(m - 1,
                                                              Float64(nodes[i]))
    end
    return V
end

# ---------------------------------------------------------------------------
# 1. Hennemann-Gassner replication (raw alpha + modal energy)
# ---------------------------------------------------------------------------

"""
    hg_magic_parameters(n_nodes) -> (threshold, parameter_s)

The two "magic parameters" of `IndicatorHennemannGassner`, copied verbatim from
`Trixi.jl/src/solvers/dgsem/indicators.jl` (the callable, lines 126-131):

    threshold   = 0.5 * 10^(-1.8 * nnodes^0.25)
    parameter_s = log((1 - 1e-4) / 1e-4)

Note that Trixi uses `nnodes(dg)` = N + 1 (NOT the polynomial degree N) in the
threshold exponent. The Hennemann-Gassner paper writes `T = 0.5 * 10^(-1.8 (N+1)^(1/4))`,
which is the same thing.
"""
function hg_magic_parameters(n_nodes::Integer)
    threshold = 0.5 * 10.0^(-1.8 * n_nodes^0.25)
    o_0001 = 1.0e-4
    parameter_s = log((1 - o_0001) / o_0001)
    return threshold, parameter_s
end

"""
    hg_energy_1d(modal) -> energy

`energy = max(energy_frac_1, energy_frac_2)` from the squared modal Legendre
coefficients, exactly as in
`Trixi.jl/src/solvers/dgsem_tree/indicators_1d.jl:46-68`.
"""
function hg_energy_1d(modal::AbstractVector)
    n = length(modal)
    total_energy_clip2 = zero(eltype(modal))
    @inbounds for i in 1:(n - 2)
        total_energy_clip2 += modal[i]^2
    end
    total_energy_clip1 = total_energy_clip2 + modal[n - 1]^2
    total_energy = total_energy_clip1 + modal[n]^2

    energy_frac_1 = iszero(total_energy) ? zero(total_energy) :
                    (total_energy - total_energy_clip1) / total_energy
    energy_frac_2 = iszero(total_energy_clip1) ? zero(total_energy_clip1) :
                    (total_energy_clip1 - total_energy_clip2) / total_energy_clip1
    return max(energy_frac_1, energy_frac_2)
end

"""
    hg_energy_2d(modal) -> energy

2D version, replicating the (deliberately asymmetric, mode-double-count-avoiding)
summation order of
`Trixi.jl/src/solvers/dgsem_tree/indicators_2d.jl:50-84`.
"""
function hg_energy_2d(modal::AbstractMatrix)
    n = size(modal, 1)
    total_energy_clip2 = zero(eltype(modal))
    @inbounds for j in 1:(n - 2), i in 1:(n - 2)
        total_energy_clip2 += modal[i, j]^2
    end

    total_energy_clip1 = total_energy_clip2
    @inbounds for i in 1:(n - 1)
        total_energy_clip1 += modal[i, n - 1]^2
    end
    @inbounds for j in 1:(n - 2)   # stop at n-2 to avoid double counting (n-1,n-1)
        total_energy_clip1 += modal[n - 1, j]^2
    end

    total_energy = total_energy_clip1
    @inbounds for i in 1:n
        total_energy += modal[i, n]^2
    end
    @inbounds for j in 1:(n - 1)   # stop at n-1 to avoid double counting (n,n)
        total_energy += modal[n, j]^2
    end

    energy_frac_1 = iszero(total_energy) ? zero(total_energy) :
                    (total_energy - total_energy_clip1) / total_energy
    energy_frac_2 = iszero(total_energy_clip1) ? zero(total_energy_clip1) :
                    (total_energy_clip1 - total_energy_clip2) / total_energy_clip1
    return max(energy_frac_1, energy_frac_2)
end

"""
    hg_alpha_from_energy(energy, threshold, parameter_s, alpha_max, alpha_min)

The sigmoid + clipping tail of HG, *without* the neighbour smoothing:

    alpha = 1 / (1 + exp(-s/T * (E - T)))
    alpha = 0        if alpha < alpha_min
    alpha = 1        if alpha > 1 - alpha_min
    alpha = min(alpha_max, alpha)

This is exactly what FEATURES.md calls "HG raw alpha (post alpha_min-zeroing
and alpha_max clip, PRE-smoothing)".
"""
@inline function hg_alpha_from_energy(energy, threshold, parameter_s,
                                      alpha_max, alpha_min)
    a = 1 / (1 + exp(-parameter_s / threshold * (energy - threshold)))
    if a < alpha_min
        a = zero(a)
    end
    if a > 1 - alpha_min
        a = one(a)
    end
    return min(alpha_max, a)
end

"""
    hg_raw_from_q(q, inv_vandermonde, threshold, parameter_s,
                  alpha_max, alpha_min; modal_buffer) -> (alpha_raw, energy)

Raw HG alpha and modal energy for one element, given the indicator variable
`q` sampled at the element's LGL nodes. `q` is a vector (1D) or a matrix (2D).

The modal transform mirrors Trixi's `multiply_scalar_dimensionwise!`:
1D `modal = invV * q`; 2D `modal = invV * q * transpose(invV)` (interpolate in
x, then in y -- see src/solvers/dgsem/interpolation.jl:207-234).
"""
function hg_raw_from_q(q::AbstractVector, inv_vandermonde,
                       threshold, parameter_s, alpha_max, alpha_min)
    modal = inv_vandermonde * q
    energy = hg_energy_1d(modal)
    return hg_alpha_from_energy(energy, threshold, parameter_s, alpha_max,
                                alpha_min), energy
end

function hg_raw_from_q(q::AbstractMatrix, inv_vandermonde,
                       threshold, parameter_s, alpha_max, alpha_min)
    modal = inv_vandermonde * q * transpose(inv_vandermonde)
    energy = hg_energy_2d(modal)
    return hg_alpha_from_energy(energy, threshold, parameter_s, alpha_max,
                                alpha_min), energy
end

# ---------------------------------------------------------------------------
# 2. Exact L2 projection: r^dim fine elements -> one coarse element
# ---------------------------------------------------------------------------

"""
    ProjectionOperators

`P[f]` is an (N+1) x (N+1) matrix such that, in 1D,

    q_proj = sum_f P[f] * q_fine[f]

is the *exact* L2 projection (w.r.t. the continuous inner product on the coarse
element) of the piecewise-polynomial fine solution onto degree-N polynomials on
the coarse element, expressed in the coarse LGL nodal basis. In 2D,

    q_proj = sum_{fx, fy} P[fx] * q_fine[fx, fy] * transpose(P[fy])

by tensor product.

### Derivation

Let the coarse element be the reference interval xi in [-1, 1] with LGL nodes
xi_i and orthonormal Legendre polynomials Ptilde_m (Trixi's
`legendre_polynomial_and_derivative` normalizes by sqrt(N + 1/2), so
integral(Ptilde_m^2, -1, 1) = 1). Sub-element f covers
[xi_a, xi_b] with xi_b - xi_a = 2/r.

The L2 projection coefficients are

    c_m = integral(Ptilde_m(xi) * u(xi) dxi, -1, 1)
        = sum_f (1/r) * integral(Ptilde_m(xi_f(zeta)) * u_f(zeta) dzeta, -1, 1)

and the projected nodal values are u_proj(xi_i) = sum_m c_m * Ptilde_m(xi_i).

The integrand has degree at most 2N in zeta, so an LGL rule with
`n_q = N + 3` nodes (exact to degree 2*n_q - 3 = 2N + 3) integrates it
EXACTLY. Consequently the operator reproduces every polynomial of degree <= N
exactly, and conserves the element mean exactly -- both are asserted in
`selftest_labelling()`.

This is deliberately *not* Trixi's `calc_reverse_upper/lower`: those are built
for AMR and their source comments state that they intentionally avoid making
the L2 projection exact.
"""
struct ProjectionOperators
    P::Vector{Matrix{Float64}}   # length r
    r::Int                       # refinement ratio per direction
    n_nodes::Int
end

"""
    build_projection_operators(basis, r) -> ProjectionOperators

`basis` is a `Trixi.LobattoLegendreBasis`; `r` is the number of fine elements
per coarse element *per direction* (r = 2^extra_refinement_levels).
"""
function build_projection_operators(basis, r::Int)
    n_nodes = length(basis.nodes)
    N = n_nodes - 1
    nodes_c = collect(Float64.(basis.nodes))

    # Coarse-node Legendre Vandermonde: Vc[i, m] = Ptilde_{m-1}(xi_i)
    Vc = legendre_vandermonde(nodes_c, N)

    # Oversampled quadrature on the fine reference element (exact to 2N+3).
    n_q = n_nodes + 2
    zeta, omega = Trixi.gauss_lobatto_nodes_weights(n_q, Float64)
    zeta = collect(Float64.(zeta))
    omega = collect(Float64.(omega))

    # Evaluate a fine element's nodal polynomial at the quadrature points.
    B = Trixi.polynomial_interpolation_matrix(nodes_c, zeta)   # (n_q, n_nodes)

    P = Vector{Matrix{Float64}}(undef, r)
    for f in 1:r
        xi_a = -1.0 + 2.0 * (f - 1) / r
        xi_b = -1.0 + 2.0 * f / r
        # map quadrature points into the coarse reference coordinate
        xi_q = @. xi_a + (zeta + 1) * (xi_b - xi_a) / 2

        # A[m, q] = Ptilde_{m-1}(xi_q) * omega_q * (dxi/dzeta) with dxi/dzeta = 1/r
        Wf = legendre_vandermonde(xi_q, N)                     # (n_q, n_nodes)
        A = Matrix{Float64}(undef, n_nodes, n_q)
        for m in 1:n_nodes, q in 1:n_q
            A[m, q] = Wf[q, m] * omega[q] / r
        end

        P[f] = Vc * A * B
    end

    return ProjectionOperators(P, r, n_nodes)
end

"""
    project_fine_to_coarse_1d!(q_proj, ops, q_fine, sub_ids, q_all)

`q_proj` (length n_nodes) receives the L2 projection of the fine solution on
one coarse element. `q_all` is the full fine nodal array (n_nodes, n_elements)
and `sub_ids[f]` is the fine element id occupying sub-interval `f`.
"""
function project_fine_to_coarse_1d!(q_proj::AbstractVector, ops::ProjectionOperators,
                                    q_all::AbstractMatrix, sub_ids::AbstractVector{Int})
    fill!(q_proj, 0.0)
    @inbounds for f in 1:(ops.r)
        Pf = ops.P[f]
        col = view(q_all, :, sub_ids[f])
        for i in 1:(ops.n_nodes)
            acc = 0.0
            for a in 1:(ops.n_nodes)
                acc += Pf[i, a] * col[a]
            end
            q_proj[i] += acc
        end
    end
    return q_proj
end

"""
    project_fine_to_coarse_2d!(q_proj, ops, q_all, sub_ids, tmp)

2D tensor-product version. `q_all` is (n_nodes, n_nodes, n_elements) and
`sub_ids[fx, fy]` is the fine element id of sub-cell (fx, fy) of the coarse
element. `tmp` is an (n_nodes, n_nodes) scratch matrix.
"""
function project_fine_to_coarse_2d!(q_proj::AbstractMatrix, ops::ProjectionOperators,
                                    q_all::AbstractArray{<:Any, 3},
                                    sub_ids::AbstractMatrix{Int},
                                    tmp::AbstractMatrix)
    n = ops.n_nodes
    fill!(q_proj, 0.0)
    @inbounds for fy in 1:(ops.r), fx in 1:(ops.r)
        uf = view(q_all, :, :, sub_ids[fx, fy])
        Px = ops.P[fx]
        Py = ops.P[fy]
        # tmp = Px * uf
        for j in 1:n, i in 1:n
            acc = 0.0
            for a in 1:n
                acc += Px[i, a] * uf[a, j]
            end
            tmp[i, j] = acc
        end
        # q_proj += tmp * transpose(Py)
        for j in 1:n, i in 1:n
            acc = 0.0
            for b in 1:n
                acc += tmp[i, b] * Py[j, b]
            end
            q_proj[i, j] += acc
        end
    end
    return q_proj
end

# ---------------------------------------------------------------------------
# 3. Total variation and the oscillation metric (see docs/methods.md)
# ---------------------------------------------------------------------------

"""
    total_variation(q) -> TV

Total variation of the nodal values on one element.

1D: `TV = sum_i |q_{i+1} - q_i|` over the LGL nodes.

2D: the mean 1D TV along x plus the mean 1D TV along y, i.e.

    TV = mean_j TV_x(q[:, j]) + mean_i TV_y(q[i, :])

so that the 2D definition reduces continuously to the 1D one for fields that
vary in a single direction, and so that the value does not scale with the
number of node lines.
"""
function total_variation(q::AbstractVector)
    tv = 0.0
    @inbounds for i in 2:length(q)
        tv += abs(q[i] - q[i - 1])
    end
    return tv
end

function total_variation(q::AbstractMatrix)
    n = size(q, 1)
    tvx = 0.0
    tvy = 0.0
    @inbounds for j in 1:n, i in 2:n
        tvx += abs(q[i, j] - q[i - 1, j])
    end
    @inbounds for i in 1:n, j in 2:n
        tvy += abs(q[i, j] - q[i, j - 1])
    end
    return tvx / n + tvy / n
end

"""
    oscillation_metric(tv_coarse, tv_ref, scale) -> Float64

labelling oscillation metric: the *excess* total variation of the coarse element
over the projected fine reference, normalized by a local magnitude scale.

    metric = (TV(q_coarse) - TV(P q_reference)) / scale

Positive => the coarse element carries variation that the (better resolved)
reference does not, i.e. the coarse element is oscillating. Negative or
near-zero => the coarse element is at least as smooth as the reference.

`scale = max(maxabs(q_coarse), maxabs(q_proj), 1e-14)` makes the metric
invariant under q -> c*q for c > 0, matching the invariance property that
FEATURES.md v1 demands of the feature vector.

The threshold applied to this metric is NOT fixed here -- it is calibrated in
`data/label.jl` and recorded in the split manifest (see docs/methods.md).
"""
@inline function oscillation_metric(tv_coarse::Real, tv_ref::Real, scale::Real)
    return (tv_coarse - tv_ref) / max(scale, 1.0e-14)
end

@inline maxabs(q) = maximum(abs, q)

# ---------------------------------------------------------------------------
# 4. Self-tests
# ---------------------------------------------------------------------------

"""
    selftest_labelling(; degrees = 3:7, ratios = (2, 4), verbose = true)

Unit-tests the L2 projection operators. Requires Trixi to be loaded but runs no
solver: it is sub-second.

Checks, for every (degree, refinement ratio) pair:

  T1  Polynomial reproduction. A random polynomial of degree <= N sampled on
      the r fine sub-elements projects back to itself at the coarse LGL nodes.
      This is the load-bearing property: it certifies that the operator has no
      quadrature error and introduces no artificial variation of its own.
  T2  Partition of unity: sum_f P[f] * ones == ones.
  T3  Exact conservation of the element mean (LGL-weighted).
  T4  Non-reproduction sanity: a degree-(N+1) polynomial must NOT be reproduced
      exactly (otherwise the test would be vacuous).
  T5  2D tensor-product reproduction of a random bi-degree-N polynomial.

Returns `true` on success, throws on failure.
"""
function selftest_labelling(; degrees = 3:7, ratios = (2, 4), verbose = true)
    for N in degrees
        basis = Trixi.LobattoLegendreBasis(N)
        n = N + 1
        nodes = collect(Float64.(basis.nodes))
        weights = collect(Float64.(basis.weights))

        for r in ratios
            ops = build_projection_operators(basis, r)

            # --- helper: sample a function on the fine sub-elements ----------
            fine_nodes = zeros(n, r)
            for f in 1:r
                xi_a = -1.0 + 2.0 * (f - 1) / r
                for a in 1:n
                    fine_nodes[a, f] = xi_a + (nodes[a] + 1) / r
                end
            end

            # --- T1: polynomial reproduction --------------------------------
            coeffs = [sin(3.1 * k + 0.7 * N + 0.3 * r) for k in 0:N]
            poly(x) = sum(coeffs[k + 1] * x^k for k in 0:N)

            q_all = zeros(n, r)
            for f in 1:r, a in 1:n
                q_all[a, f] = poly(fine_nodes[a, f])
            end
            q_proj = zeros(n)
            project_fine_to_coarse_1d!(q_proj, ops, q_all, collect(1:r))
            expected = [poly(xi) for xi in nodes]
            err = maximum(abs, q_proj .- expected) / max(1.0, maximum(abs, expected))
            err < 1.0e-10 ||
                error("selftest T1 failed (N=$N, r=$r): polynomial reproduction error $err")

            # --- T2: partition of unity -------------------------------------
            ones_all = ones(n, r)
            q_one = zeros(n)
            project_fine_to_coarse_1d!(q_one, ops, ones_all, collect(1:r))
            maximum(abs, q_one .- 1.0) < 1.0e-11 ||
                error("selftest T2 failed (N=$N, r=$r): partition of unity")

            # --- T3: exact mean conservation on a non-polynomial field ------
            g(x) = exp(sin(4.0 * x)) + 0.3 * abs(x - 0.11)
            for f in 1:r, a in 1:n
                q_all[a, f] = g(fine_nodes[a, f])
            end
            project_fine_to_coarse_1d!(q_proj, ops, q_all, collect(1:r))
            mean_coarse = sum(weights[i] * q_proj[i] for i in 1:n)
            mean_fine = sum(weights[a] * q_all[a, f] for f in 1:r, a in 1:n) / r
            abs(mean_coarse - mean_fine) < 1.0e-11 * max(1.0, abs(mean_fine)) ||
                error("selftest T3 failed (N=$N, r=$r): mean not conserved " *
                      "($mean_coarse vs $mean_fine)")

            # --- T4: must NOT reproduce degree N+1 --------------------------
            h(x) = x^(N + 1)
            for f in 1:r, a in 1:n
                q_all[a, f] = h(fine_nodes[a, f])
            end
            project_fine_to_coarse_1d!(q_proj, ops, q_all, collect(1:r))
            devi = maximum(abs, q_proj .- [h(xi) for xi in nodes])
            devi > 1.0e-8 ||
                error("selftest T4 failed (N=$N, r=$r): degree N+1 was reproduced " *
                      "exactly, so the test is vacuous")

            # --- T5: 2D tensor reproduction ---------------------------------
            cx = [cos(1.7 * k + N) for k in 0:N]
            cy = [sin(2.3 * k - r) for k in 0:N]
            p2(x, y) = sum(cx[k + 1] * x^k for k in 0:N) *
                       sum(cy[k + 1] * y^k for k in 0:N)

            q2 = zeros(n, n, r * r)
            sub_ids = zeros(Int, r, r)
            id = 0
            for fy in 1:r, fx in 1:r
                id += 1
                sub_ids[fx, fy] = id
                for j in 1:n, i in 1:n
                    q2[i, j, id] = p2(fine_nodes[i, fx], fine_nodes[j, fy])
                end
            end
            q2proj = zeros(n, n)
            tmp = zeros(n, n)
            project_fine_to_coarse_2d!(q2proj, ops, q2, sub_ids, tmp)
            exp2 = [p2(nodes[i], nodes[j]) for i in 1:n, j in 1:n]
            err2 = maximum(abs, q2proj .- exp2) / max(1.0, maximum(abs, exp2))
            err2 < 1.0e-10 ||
                error("selftest T5 failed (N=$N, r=$r): 2D reproduction error $err2")
        end
        verbose && println("  [ok] projection self-test passed for degree N = $N")
    end

    # --- HG replication sanity: constant state must give alpha = 0 ----------
    for N in degrees
        basis = Trixi.LobattoLegendreBasis(N)
        invV = basis.inverse_vandermonde_legendre
        thr, s = hg_magic_parameters(N + 1)
        q = fill(2.5, N + 1)
        a, e = hg_raw_from_q(q, invV, thr, s, 0.5, 0.001)
        (a == 0.0 && e < 1.0e-20) ||
            error("HG replication failed on a constant state (N=$N): alpha=$a, E=$e")
        q2 = fill(2.5, N + 1, N + 1)
        a2, e2 = hg_raw_from_q(q2, invV, thr, s, 0.5, 0.001)
        (a2 == 0.0 && e2 < 1.0e-20) ||
            error("HG replication failed on a constant 2D state (N=$N)")
    end
    verbose && println("  [ok] HG replication sanity checks passed")

    verbose && println("selftest_labelling: ALL PASSED")
    return true
end

# ---------------------------------------------------------------------------
# 5. Consensus-labelling driver (pipeline stage 2)
# ---------------------------------------------------------------------------
#
# `generate_ensemble.jl` (stage 1) writes the CONTINUOUS labelling oscillation metric to
# `/label_raw_metric`, together with `/alpha_raw` (the raw HG alpha). It does NOT write the
# binary consensus label, because the labelling rule requires the labelling threshold to be
# "fixed once on a calibration set" -- i.e. after the whole ensemble exists, so it can be
# re-thresholded without re-running any solver. That is this stage.
#
# The training pipeline (training/dataset.py) REQUIRES two datasets that stage 1 does not
# write:
#     /labels             (n,) uint8   consensus label y
#     /label_disagreement (n,) uint8   1 where the two label routes disagree
# This driver adds exactly those, in place, plus a small set of provenance attributes and a
# sidecar `data/splits/label_calibration_{dim}d.json` that `split.jl` embeds in the manifest.
#
# CONSENSUS RULE (docs/features.md):
#     route_ref = (label_raw_metric > threshold)   # fine-reference oscillation route
#     route_hg  = (alpha_raw > alpha_min)          # HG-fires route
#     label y            = route_ref AND route_hg
#     disagreement bit   = route_ref XOR route_hg
#
# The two routes are INDEPENDENT by construction: route_ref looks only at the projected
# fine-reference total variation, route_hg only at the modal HG sensor. The default
# threshold is chosen by an Otsu split of the metric distribution (below), which uses the
# metric only and is therefore independent of the HG route -- preserving that independence.
# The default is a reviewable starting point; override with `--threshold`.

using HDF5

const _DEFAULT_ALPHA_MIN = 0.001   # fixed baseline; must match generate_ensemble.jl ALPHA_MIN

"""
    sorted_quantile(sorted_vals, q) -> value

Linear-interpolated quantile of an already-sorted vector. Avoids a Statistics dependency.
"""
function sorted_quantile(sv::AbstractVector{<:Real}, q::Real)
    n = length(sv)
    n == 0 && return 0.0
    n == 1 && return Float64(sv[1])
    h = (n - 1) * clamp(Float64(q), 0.0, 1.0) + 1.0
    lo = floor(Int, h)
    hi = min(lo + 1, n)
    return Float64(sv[lo]) + (h - lo) * (Float64(sv[hi]) - Float64(sv[lo]))
end

"""
    otsu_threshold(metric; nbins = 512) -> threshold

Otsu's method (maximum between-class variance) on the oscillation-metric distribution,
restricted to the `[0, q_upper]` range where the troubled tail lives. Assumption-light and
HG-independent: it separates the near-zero smooth mass from the positive oscillating tail
using the metric alone. Deterministic; no RNG.
"""
function otsu_threshold(metric::AbstractVector{<:Real}; nbins::Int = 512)
    pos = Float64[m for m in metric if isfinite(m) && m > 0.0]
    isempty(pos) && return 0.0
    sort!(pos)
    hi = sorted_quantile(pos, 0.999)
    hi <= 0.0 && return 0.0
    edges = range(0.0, hi; length = nbins + 1)
    counts = zeros(Int, nbins)
    for m in pos
        b = clamp(floor(Int, (m / hi) * nbins) + 1, 1, nbins)
        counts[b] += 1
    end
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in 1:nbins]
    total = sum(counts)
    total == 0 && return 0.0
    sum_all = sum(counts[i] * centers[i] for i in 1:nbins)
    wB = 0
    sumB = 0.0
    best_var = -1.0
    best_t = centers[1]
    for i in 1:nbins
        wB += counts[i]
        wB == 0 && continue
        wF = total - wB
        wF == 0 && break
        sumB += counts[i] * centers[i]
        mB = sumB / wB
        mF = (sum_all - sumB) / wF
        between = Float64(wB) * Float64(wF) * (mB - mF)^2
        if between > best_var
            best_var = between
            best_t = edges[i + 1]   # upper edge of the last background bin
        end
    end
    return best_t
end

"""
    apply_consensus_labels(metric, alpha_raw, threshold; alpha_min) -> (labels, disagreement)

Vectorized labelling consensus rule. Returns two `Vector{UInt8}` of the same length.
"""
function apply_consensus_labels(metric::AbstractVector, alpha_raw::AbstractVector,
                                threshold::Real; alpha_min::Real = _DEFAULT_ALPHA_MIN)
    n = length(metric)
    length(alpha_raw) == n ||
        error("apply_consensus_labels: metric and alpha_raw length mismatch")
    labels = Vector{UInt8}(undef, n)
    disagree = Vector{UInt8}(undef, n)
    @inbounds for i in 1:n
        route_ref = metric[i] > threshold
        route_hg = alpha_raw[i] > alpha_min
        labels[i] = (route_ref & route_hg) ? 0x01 : 0x00
        disagree[i] = (route_ref ⊻ route_hg) ? 0x01 : 0x00
    end
    return labels, disagree
end

"""
    label_ensemble!(h5path; threshold, method, alpha_min, dim, out_sidecar) -> summary

Stage 2 of the data pipeline. Opens the ensemble HDF5 in place, reads `/label_raw_metric`
and `/alpha_raw`, calibrates the threshold if none is given, writes `/labels` and
`/label_disagreement`, records provenance attributes, and (if `out_sidecar` is set) writes a
calibration JSON that `split.jl` embeds in the split manifest. Idempotent: existing
`/labels` / `/label_disagreement` datasets are deleted and rewritten.

No solver is run -- this is pure post-processing of the metric and alpha arrays, so it is
No solver is run.
"""
function label_ensemble!(h5path::AbstractString; threshold::Union{Nothing, Float64} = nothing,
                         method::AbstractString = "otsu",
                         alpha_min::Float64 = _DEFAULT_ALPHA_MIN,
                         out_sidecar::Union{Nothing, AbstractString} = nothing)
    isfile(h5path) || error("label_ensemble!: no such file $h5path")

    metric, alpha_raw = h5open(h5path, "r") do fid
        haskey(fid, "label_raw_metric") ||
            error("$h5path has no /label_raw_metric (run generate_ensemble.jl first)")
        haskey(fid, "alpha_raw") || error("$h5path has no /alpha_raw")
        (Float64.(read(fid["label_raw_metric"])), Float64.(read(fid["alpha_raw"])))
    end

    thr = if threshold !== nothing
        method = "fixed"
        threshold
    elseif method == "otsu"
        otsu_threshold(metric)
    elseif startswith(method, "quantile:")
        q = parse(Float64, split(method, ":")[2])
        pos = sort(Float64[m for m in metric if isfinite(m) && m > 0.0])
        isempty(pos) ? 0.0 : sorted_quantile(pos, q)
    else
        error("label_ensemble!: unknown --method $method (otsu | quantile:Q | or give --threshold)")
    end

    labels, disagree = apply_consensus_labels(metric, alpha_raw, thr; alpha_min = alpha_min)

    npos = count(==(0x01), labels)
    ndis = count(==(0x01), disagree)
    n = length(labels)

    h5open(h5path, "r+") do fid
        for name in ("labels", "label_disagreement")
            haskey(fid, name) && delete_object(fid, name)
        end
        write(fid, "labels", labels)
        write(fid, "label_disagreement", disagree)
        a = attributes(fid)
        a["label_threshold"] = Float64(thr)
        a["label_threshold_method"] = method
        a["label_alpha_min"] = Float64(alpha_min)
        a["label_rule"] = "consensus rule: y = (label_raw_metric > threshold) AND (alpha_raw > alpha_min); " *
                          "disagreement = route_ref XOR route_hg"
    end

    if out_sidecar !== nothing
        mkpath(dirname(out_sidecar))
        open(out_sidecar, "w") do io
            print(io, """
            {
              "label_threshold": $(thr),
              "label_threshold_method": "$(method)",
              "label_alpha_min": $(alpha_min),
              "n_samples": $(n),
              "n_positive": $(npos),
              "positive_fraction": $(round(npos / max(n, 1); digits = 6)),
              "n_disagreement": $(ndis),
              "disagreement_fraction": $(round(ndis / max(n, 1); digits = 6)),
              "rule": "labelling consensus: y = (metric > threshold) AND (alpha_raw > alpha_min)"
            }
            """)
        end
    end

    @info "label_ensemble!" h5path threshold=thr method npos ndis n
    return (threshold = thr, method = method, n = n, npos = npos, ndis = ndis)
end

function _labelling_main(argv)
    opts = Dict{String, Any}("h5" => "", "dim" => 1, "threshold" => nothing,
                             "method" => "otsu", "alpha-min" => _DEFAULT_ALPHA_MIN,
                             "self-test" => false)
    i = 1
    while i <= length(argv)
        a = argv[i]
        startswith(a, "--") || error("unexpected argument $a")
        key = a[3:end]
        if key == "self-test"
            opts["self-test"] = true
            i += 1
            continue
        end
        haskey(opts, key) || error("unknown option --$key")
        v = argv[i + 1]
        opts[key] = key == "dim" ? parse(Int, v) :
                    key == "threshold" ? parse(Float64, v) :
                    key == "alpha-min" ? parse(Float64, v) : v
        i += 2
    end

    if opts["self-test"]::Bool
        selftest_labelling()
        return 0
    end

    h5 = String(opts["h5"])
    isempty(h5) && error("labelling.jl requires --h5 PATH (the ensemble to label); " *
                         "or --self-test to run the projection unit tests")
    dim = opts["dim"]::Int
    sidecar = joinpath(dirname(h5), "..", "splits", "label_calibration_$(dim)d.json")
    sidecar = normpath(sidecar)
    label_ensemble!(h5; threshold = opts["threshold"],
                    method = String(opts["method"]),
                    alpha_min = opts["alpha-min"]::Float64,
                    out_sidecar = sidecar)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(_labelling_main(ARGS))
end
