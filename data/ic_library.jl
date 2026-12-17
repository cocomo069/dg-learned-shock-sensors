# =============================================================================
# data/ic_library.jl  --  parameterized initial-condition families
#
# Part of LearnedShockCapturing.jl (training-data pipeline).
# Contract: docs/features.md (frozen), docs/methods.md docs/methods.md.
#
# Every family is a *closure factory*: `family(rng; kwargs...) -> ICSpec`.
# `ICSpec.f` has exactly Trixi's initial-condition signature
#
#       f(x, t, equations) -> SVector   (CONSERVATIVE variables)
#
# and is therefore usable directly as the `initial_condition` argument of
# `SemidiscretizationHyperbolic`.
#
# ---------------------------------------------------------------------------
# PERIODICITY DECISION (documented here because it shapes every family)
# ---------------------------------------------------------------------------
# All ensemble runs use a fully PERIODIC TreeMesh. Reasons:
#   * the labelling reference is the *same IC* at 4x elements. Periodic
#     BCs make the coarse and reference runs identical in setup, with zero
#     boundary-condition machinery that could differ between them.
#   * It removes an entire class of run failures (Dirichlet / outflow BC
#     blow-ups) from an unattended randomized ensemble.
#   * A "Riemann problem" on a periodic domain is simply a two-jump problem:
#     the sampled jump at phase `a` plus the second jump at phase `b`. Both are
#     genuine Riemann interactions and are perfectly good training data.
#
# CONSEQUENCE: the recorded `boundary` flag is 0 for every sample of the
# standard ensemble. Boundary-element behaviour is therefore NOT represented in
# the v1 training set -- see data/README.md, "Known limitations".
#
# 2D rotated families use *lattice-compatible* normals n = (p, q) with integer
# p, q so that the phase (p*x + q*y)/L stays exactly periodic under rotation.
# =============================================================================

using Random: AbstractRNG
using StaticArrays: SVector

# ---------------------------------------------------------------------------
# Frozen family enum. These integers are written to /meta/family in the HDF5
# ensemble file and documented there as an attribute. NEVER renumber; only
# append.
# ---------------------------------------------------------------------------
const FAMILY_NAMES = String["random_riemann",        # 1  (1D and 2D)
                            "smooth_field",          # 2  (1D and 2D)
                            "steep_smooth",          # 3  (1D and 2D) HARD NEG.
                            "isolated_contact",      # 4  (1D and 2D)
                            "superposition",         # 5  (1D and 2D)
                            "riemann2d_quadrants",   # 6  (2D only)
                            "rotated_riemann2d"]     # 7  (2D only)

const FAMILY_ID = Dict{String, Int8}(name => Int8(i)
                                     for (i, name) in enumerate(FAMILY_NAMES))

"Families available for a given spatial dimension."
function families_for_dim(dim::Int)
    if dim == 1
        return ["random_riemann", "smooth_field", "steep_smooth",
                "isolated_contact", "superposition"]
    elseif dim == 2
        return ["random_riemann", "smooth_field", "steep_smooth",
                "isolated_contact", "superposition",
                "riemann2d_quadrants", "rotated_riemann2d"]
    else
        error("ic_library: only dim = 1 or dim = 2 are supported (got $dim)")
    end
end

"""
    ICSpec

Everything `generate_ensemble.jl` needs in order to run one randomized case.

* `family`    -- family name (a key of `FAMILY_ID`)
* `family_id` -- frozen `Int8` enum value written to `/meta/family`
* `f`         -- closure `(x, t, equations) -> SVector` (conservative vars)
* `t_end`     -- suggested final time, already scaled by the sampled maximum
                 wave speed and the domain length so that runs stay comparable
* `smax`      -- estimate of max(|v| + c) over the initial data
* `params`    -- the sampled parameters, for provenance / the failure log
"""
struct ICSpec
    family::String
    family_id::Int8
    f::Function
    t_end::Float64
    smax::Float64
    params::Dict{String, Any}
end

# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

"Uniform sample in [a, b]."
@inline unif(rng::AbstractRNG, a, b) = a + (b - a) * rand(rng)

"Log-uniform sample in [a, b] with a > 0 (equal weight per decade)."
@inline logunif(rng::AbstractRNG, a, b) = exp(unif(rng, log(a), log(b)))

"Uniform integer in a:b."
@inline unifint(rng::AbstractRNG, a::Int, b::Int) = a + Int(floor(rand(rng) *
                                                                 (b - a + 1)))

# Sampling ranges (with positivity margins).
const RHO_MIN = 0.05
const RHO_MAX = 10.0
const P_MIN = 0.05
const P_MAX = 10.0
const V_ABS = 3.0

# Hard floors enforced pointwise by every closure, so that no IC can ever be
# non-positive even after a multiplicative Fourier perturbation is applied.
const RHO_FLOOR = 1.0e-3
const P_FLOOR = 1.0e-3

"Sample one primitive state (rho, v..., p) with `dim` velocity components."
function sample_state(rng::AbstractRNG, dim::Int)
    rho = logunif(rng, RHO_MIN, RHO_MAX)
    p = logunif(rng, P_MIN, P_MAX)
    v = ntuple(_ -> unif(rng, -V_ABS, V_ABS), dim)
    return (rho = rho, v = v, p = p)
end

"|v| + sound speed of a sampled primitive state."
function state_speed(s, gamma::Float64)
    c = sqrt(gamma * s.p / s.rho)
    vmag = sqrt(sum(abs2, s.v))
    return vmag + c
end

"""
    final_time(rng, smax, L; frac_lo, frac_hi)

Final time such that the fastest wave traverses a sampled fraction of the
domain. Keeps every randomized run in the interesting-but-bounded regime and
makes wall-clock comparable across wildly different sampled states.
"""
function final_time(rng::AbstractRNG, smax::Float64, L::Float64;
                    frac_lo = 0.15, frac_hi = 0.5)
    frac = unif(rng, frac_lo, frac_hi)
    return frac * L / max(smax, 1.0e-8)
end

# NOTE ON `equations`: the closures below take `equations` and read
# `equations.gamma` (verified: both `CompressibleEulerEquations1D` and
# `CompressibleEulerEquations2D` store a `gamma` field --
# Trixi.jl/src/equations/compressible_euler_{1,2}d.jl). The conservative
# vector is assembled by hand rather than through `prim2cons` so that this file
# stays loadable and unit-testable without Trixi.

"Clamp primitives to the positivity floors, then convert to conservative vars."
@inline function prim_to_cons_1d(rho, v1, p, gamma)
    rho = max(rho, RHO_FLOOR)
    p = max(p, P_FLOOR)
    rho_v1 = rho * v1
    rho_e = p / (gamma - 1) + 0.5 * rho_v1 * v1
    return SVector(rho, rho_v1, rho_e)
end

@inline function prim_to_cons_2d(rho, v1, v2, p, gamma)
    rho = max(rho, RHO_FLOOR)
    p = max(p, P_FLOOR)
    rho_v1 = rho * v1
    rho_v2 = rho * v2
    rho_e = p / (gamma - 1) + 0.5 * (rho_v1 * v1 + rho_v2 * v2)
    return SVector(rho, rho_v1, rho_v2, rho_e)
end

# ---------------------------------------------------------------------------
# Periodic-phase helpers
# ---------------------------------------------------------------------------

"Fractional part in [0, 1): the periodic normalized coordinate."
@inline frac01(z) = z - floor(z)

"""
    periodic_indicator(xi, a, b)

1 inside the periodic interval [a, b) of the unit circle, 0 outside. `a` and
`b` lie in [0, 1); the wrapped case b < a is handled.
"""
@inline function periodic_indicator(xi, a, b)
    if a <= b
        return (xi >= a && xi < b) ? 1.0 : 0.0
    else
        return (xi >= a || xi < b) ? 1.0 : 0.0
    end
end

"""
    periodic_tophat(xi, a, b, w)

Smooth (C-infinity) periodic top-hat on the unit circle: approximately 1 for xi
in [a, b], approximately 0 outside, with transition width `w` in units of the
normalized coordinate. Built from tanh, so it is genuinely smooth -- this is
the machinery behind the `steep_smooth` HARD NEGATIVE family.
"""
@inline function periodic_tophat(xi, a, b, w)
    # signed periodic distances mapped into (-0.5, 0.5]
    da = xi - a
    da -= round(da)
    db = xi - b
    db -= round(db)
    return 0.5 * (tanh(da / w) - tanh(db / w))
end

"Lattice-compatible 2D normals: keep (p*x + q*y)/L exactly periodic."
const LATTICE_NORMALS = [(1, 0), (0, 1), (1, 1), (1, -1),
                         (2, 1), (1, 2), (2, -1), (-1, 2),
                         (3, 1), (1, 3), (2, 2), (3, -2)]

# ===========================================================================
#  FAMILIES (1D and 2D)
# ===========================================================================

"""
    random_riemann(rng; dim, gamma, L, xmin, ncells_hint) -> ICSpec

Left / right primitive states sampled log-uniform in density [0.05, 10] and
pressure [0.05, 10], velocity uniform in [-3, 3], with positivity margins, and
a random jump location. On the periodic domain this is a two-jump problem (see
the periodicity note at the top of this file).

2D: the jump normal is a lattice-compatible direction (p, q), so the setup
stays exactly periodic -- i.e. a *rotated* 1D Riemann problem, which degenerates
to the tensorized variant for (p, q) = (1, 0) or (0, 1).
"""
function random_riemann(rng::AbstractRNG; dim::Int = 1, gamma::Float64 = 1.4,
                        L::Float64 = 2.0, xmin = -1.0, ncells_hint::Int = 128)
    sL = sample_state(rng, dim)
    sR = sample_state(rng, dim)
    smax = max(state_speed(sL, gamma), state_speed(sR, gamma))
    t_end = final_time(rng, smax, L)

    # Jump phases; kept apart so both Riemann fans have room to develop.
    a = unif(rng, 0.15, 0.40)
    b = unif(rng, 0.60, 0.85)

    params = Dict{String, Any}("rhoL" => sL.rho, "pL" => sL.p,
                               "vL" => collect(sL.v),
                               "rhoR" => sR.rho, "pR" => sR.p,
                               "vR" => collect(sR.v),
                               "phase_a" => a, "phase_b" => b)

    if dim == 1
        x0 = xmin
        f = function (x, t, equations)
            g = equations.gamma
            xi = frac01((x[1] - x0) / L)
            inside = periodic_indicator(xi, a, b) == 1.0
            rho = inside ? sL.rho : sR.rho
            v1 = inside ? sL.v[1] : sR.v[1]
            p = inside ? sL.p : sR.p
            return prim_to_cons_1d(rho, v1, p, g)
        end
        return ICSpec("random_riemann", FAMILY_ID["random_riemann"], f, t_end,
                      smax, params)
    else
        pq = rand(rng, LATTICE_NORMALS)
        params["lattice_normal"] = collect(pq)
        x0 = xmin
        y0 = xmin
        f = function (x, t, equations)
            g = equations.gamma
            xi = frac01((pq[1] * (x[1] - x0) + pq[2] * (x[2] - y0)) / L)
            inside = periodic_indicator(xi, a, b) == 1.0
            rho = inside ? sL.rho : sR.rho
            v1 = inside ? sL.v[1] : sR.v[1]
            v2 = inside ? sL.v[2] : sR.v[2]
            p = inside ? sL.p : sR.p
            return prim_to_cons_2d(rho, v1, v2, p, g)
        end
        return ICSpec("random_riemann", FAMILY_ID["random_riemann"], f, t_end,
                      smax, params)
    end
end

"""
    smooth_field(rng; dim, gamma, L, xmin, ncells_hint) -> ICSpec

Random Fourier series (3-8 modes, random amplitudes and phases) in density,
velocity and pressure, bounded away from vacuum: the amplitude sum is
normalized so the multiplicative perturbation stays within [1 - A, 1 + A] with
A <= 0.8, giving rho, p >= 0.2 * background.

These are the primary NEGATIVE examples: genuinely smooth, well-resolved data
where the correct answer is alpha = 0. The highest wavenumber is capped well
below the mesh Nyquist limit so the field really is resolved.
"""
function smooth_field(rng::AbstractRNG; dim::Int = 1, gamma::Float64 = 1.4,
                      L::Float64 = 2.0, xmin = -1.0, ncells_hint::Int = 128)
    nmodes = unifint(rng, 3, 8)
    kmax = max(4, min(12, ncells_hint ÷ 8))

    nfields = 2 + dim   # rho, p, and one series per velocity component
    ks = [[unifint(rng, 1, kmax) for _ in 1:nmodes] for _ in 1:nfields]
    ls = [[dim == 2 ? unifint(rng, 0, kmax) : 0 for _ in 1:nmodes]
          for _ in 1:nfields]
    amps = [[unif(rng, 0.2, 1.0) for _ in 1:nmodes] for _ in 1:nfields]
    phs = [[unif(rng, 0.0, 2pi) for _ in 1:nmodes] for _ in 1:nfields]
    for a in amps
        a ./= sum(a)          # sum of |amplitudes| == 1
    end

    A_rho = unif(rng, 0.1, 0.8)
    A_p = unif(rng, 0.1, 0.8)
    A_v = unif(rng, 0.1, 1.0)     # additive on velocity: no positivity issue

    rho0 = logunif(rng, 0.2, 5.0)
    p0 = logunif(rng, 0.2, 5.0)
    v0 = ntuple(_ -> unif(rng, -1.5, 1.5), dim)

    smax = sqrt(gamma * (p0 * (1 + A_p)) / (rho0 * (1 - A_rho))) +
           sqrt(sum(abs2, v0)) + A_v
    t_end = final_time(rng, smax, L)

    params = Dict{String, Any}("nmodes" => nmodes, "kmax" => kmax,
                               "rho0" => rho0, "p0" => p0, "v0" => collect(v0),
                               "A_rho" => A_rho, "A_p" => A_p, "A_v" => A_v)

    series = function (idx, sx, sy)
        acc = 0.0
        @inbounds for m in 1:nmodes
            acc += amps[idx][m] *
                   sin(2pi * (ks[idx][m] * sx + ls[idx][m] * sy) + phs[idx][m])
        end
        return acc
    end

    if dim == 1
        x0 = xmin
        f = function (x, t, equations)
            g = equations.gamma
            sx = (x[1] - x0) / L
            rho = rho0 * (1 + A_rho * series(1, sx, 0.0))
            p = p0 * (1 + A_p * series(2, sx, 0.0))
            v1 = v0[1] + A_v * series(3, sx, 0.0)
            return prim_to_cons_1d(rho, v1, p, g)
        end
        return ICSpec("smooth_field", FAMILY_ID["smooth_field"], f, t_end,
                      smax, params)
    else
        x0 = xmin
        y0 = xmin
        f = function (x, t, equations)
            g = equations.gamma
            sx = (x[1] - x0) / L
            sy = (x[2] - y0) / L
            rho = rho0 * (1 + A_rho * series(1, sx, sy))
            p = p0 * (1 + A_p * series(2, sx, sy))
            v1 = v0[1] + A_v * series(3, sx, sy)
            v2 = v0[2] + A_v * series(4, sy, sx)
            return prim_to_cons_2d(rho, v1, v2, p, g)
        end
        return ICSpec("smooth_field", FAMILY_ID["smooth_field"], f, t_end,
                      smax, params)
    end
end

"""
    steep_smooth(rng; dim, gamma, L, xmin, ncells_hint) -> ICSpec

HARD NEGATIVES. tanh profiles whose transition width is sampled down to a few
cells, at SHOCK-LIKE amplitude (density / pressure ratios up to ~200 in the
extreme tail of the log-uniform sampling). The field is C-infinity everywhere,
so the ground-truth answer is alpha = 0, but modal sensors famously
false-positive here. They are the hard negatives for the classifier.

Widths are expressed in cells: `w_cells` in [0.5, 6] gives a transition width
w = w_cells * h with h = L / ncells_hint. The lower bound keeps the profile
representable on the mesh -- below roughly half a cell the feature is genuinely
under-resolved and the "smooth" label would be a lie.
"""
function steep_smooth(rng::AbstractRNG; dim::Int = 1, gamma::Float64 = 1.4,
                      L::Float64 = 2.0, xmin = -1.0, ncells_hint::Int = 128)
    w_cells = unif(rng, 0.5, 6.0)
    w = w_cells / ncells_hint            # width in normalized (phase) units

    sL = sample_state(rng, dim)
    sR = sample_state(rng, dim)
    smax = max(state_speed(sL, gamma), state_speed(sR, gamma))
    # Short horizon: a steep-but-smooth profile in a nonlinear system will
    # eventually steepen into a real shock, at which point it stops being a
    # hard negative. Keeping t_end short keeps the label honest.
    t_end = final_time(rng, smax, L; frac_lo = 0.05, frac_hi = 0.25)

    a = unif(rng, 0.15, 0.40)
    b = unif(rng, 0.60, 0.85)

    params = Dict{String, Any}("w_cells" => w_cells, "phase_a" => a,
                               "phase_b" => b, "hard_negative" => true,
                               "rhoL" => sL.rho, "pL" => sL.p,
                               "vL" => collect(sL.v),
                               "rhoR" => sR.rho, "pR" => sR.p,
                               "vR" => collect(sR.v))

    if dim == 1
        x0 = xmin
        f = function (x, t, equations)
            g = equations.gamma
            xi = frac01((x[1] - x0) / L)
            s = periodic_tophat(xi, a, b, w)      # smooth 0 -> 1 -> 0
            rho = sR.rho + (sL.rho - sR.rho) * s
            p = sR.p + (sL.p - sR.p) * s
            v1 = sR.v[1] + (sL.v[1] - sR.v[1]) * s
            return prim_to_cons_1d(rho, v1, p, g)
        end
        return ICSpec("steep_smooth", FAMILY_ID["steep_smooth"], f, t_end,
                      smax, params)
    else
        pq = rand(rng, LATTICE_NORMALS)
        params["lattice_normal"] = collect(pq)
        x0 = xmin
        y0 = xmin
        f = function (x, t, equations)
            g = equations.gamma
            xi = frac01((pq[1] * (x[1] - x0) + pq[2] * (x[2] - y0)) / L)
            s = periodic_tophat(xi, a, b, w)
            rho = sR.rho + (sL.rho - sR.rho) * s
            p = sR.p + (sL.p - sR.p) * s
            v1 = sR.v[1] + (sL.v[1] - sR.v[1]) * s
            v2 = sR.v[2] + (sL.v[2] - sR.v[2]) * s
            return prim_to_cons_2d(rho, v1, v2, p, g)
        end
        return ICSpec("steep_smooth", FAMILY_ID["steep_smooth"], f, t_end,
                      smax, params)
    end
end

"""
    isolated_contact(rng; dim, gamma, L, xmin, ncells_hint) -> ICSpec

Density jump with UNIFORM pressure and velocity: a pure contact discontinuity.
Linearly degenerate, so it neither steepens nor spreads by nonlinearity -- the
case where over-triggering the sensor costs the most accuracy.
"""
function isolated_contact(rng::AbstractRNG; dim::Int = 1, gamma::Float64 = 1.4,
                          L::Float64 = 2.0, xmin = -1.0,
                          ncells_hint::Int = 128)
    rhoL = logunif(rng, RHO_MIN, RHO_MAX)
    rhoR = logunif(rng, RHO_MIN, RHO_MAX)
    p = logunif(rng, P_MIN, P_MAX)
    v = ntuple(_ -> unif(rng, -V_ABS, V_ABS), dim)

    smax = sqrt(sum(abs2, v)) + sqrt(gamma * p / min(rhoL, rhoR))
    t_end = final_time(rng, smax, L)

    a = unif(rng, 0.15, 0.40)
    b = unif(rng, 0.60, 0.85)

    params = Dict{String, Any}("rhoL" => rhoL, "rhoR" => rhoR, "p" => p,
                               "v" => collect(v), "phase_a" => a,
                               "phase_b" => b)

    if dim == 1
        x0 = xmin
        f = function (x, t, equations)
            g = equations.gamma
            xi = frac01((x[1] - x0) / L)
            rho = periodic_indicator(xi, a, b) == 1.0 ? rhoL : rhoR
            return prim_to_cons_1d(rho, v[1], p, g)
        end
        return ICSpec("isolated_contact", FAMILY_ID["isolated_contact"], f,
                      t_end, smax, params)
    else
        pq = rand(rng, LATTICE_NORMALS)
        params["lattice_normal"] = collect(pq)
        x0 = xmin
        y0 = xmin
        f = function (x, t, equations)
            g = equations.gamma
            xi = frac01((pq[1] * (x[1] - x0) + pq[2] * (x[2] - y0)) / L)
            rho = periodic_indicator(xi, a, b) == 1.0 ? rhoL : rhoR
            return prim_to_cons_2d(rho, v[1], v[2], p, g)
        end
        return ICSpec("isolated_contact", FAMILY_ID["isolated_contact"], f,
                      t_end, smax, params)
    end
end

"""
    superposition(rng; dim, gamma, L, xmin, ncells_hint) -> ICSpec

Combination of a discontinuous (or steep-smooth) base with a smooth Fourier
perturbation. This is the regime the named benchmarks actually live in
(Shu-Osher = shock plus smooth high-frequency structure) without ever using a
named benchmark as training data.

The smooth part is applied MULTIPLICATIVELY to rho and p (so positivity is
preserved automatically) and ADDITIVELY to velocity.
"""
function superposition(rng::AbstractRNG; dim::Int = 1, gamma::Float64 = 1.4,
                       L::Float64 = 2.0, xmin = -1.0, ncells_hint::Int = 128)
    base_choice = rand(rng, ["random_riemann", "isolated_contact",
                             "steep_smooth"])
    base = if base_choice == "random_riemann"
        random_riemann(rng; dim = dim, gamma = gamma, L = L, xmin = xmin,
                       ncells_hint = ncells_hint)
    elseif base_choice == "isolated_contact"
        isolated_contact(rng; dim = dim, gamma = gamma, L = L, xmin = xmin,
                         ncells_hint = ncells_hint)
    else
        steep_smooth(rng; dim = dim, gamma = gamma, L = L, xmin = xmin,
                     ncells_hint = ncells_hint)
    end

    nmodes = unifint(rng, 3, 8)
    kmax = max(4, min(16, ncells_hint ÷ 6))
    ks = [unifint(rng, 1, kmax) for _ in 1:nmodes]
    ls = [dim == 2 ? unifint(rng, 0, kmax) : 0 for _ in 1:nmodes]
    amps = [unif(rng, 0.2, 1.0) for _ in 1:nmodes]
    amps ./= sum(amps)
    phs = [unif(rng, 0.0, 2pi) for _ in 1:nmodes]

    A_rho = unif(rng, 0.05, 0.5)
    A_p = unif(rng, 0.05, 0.5)
    A_v = unif(rng, 0.05, 0.8)

    params = Dict{String, Any}("base" => base_choice, "nmodes" => nmodes,
                               "kmax" => kmax, "A_rho" => A_rho, "A_p" => A_p,
                               "A_v" => A_v)
    for (k, v) in base.params
        params["base_" * k] = v
    end

    pert = function (sx, sy)
        acc = 0.0
        @inbounds for m in 1:nmodes
            acc += amps[m] * sin(2pi * (ks[m] * sx + ls[m] * sy) + phs[m])
        end
        return acc
    end

    x0 = xmin
    y0 = xmin
    bf = base.f
    if dim == 1
        f = function (x, t, equations)
            g = equations.gamma
            u = bf(x, t, equations)
            rho = u[1]
            v1 = u[2] / u[1]
            p = (g - 1) * (u[3] - 0.5 * u[2] * v1)
            s = pert((x[1] - x0) / L, 0.0)
            return prim_to_cons_1d(rho * (1 + A_rho * s), v1 + A_v * s,
                                   p * (1 + A_p * s), g)
        end
        return ICSpec("superposition", FAMILY_ID["superposition"], f,
                      base.t_end, base.smax, params)
    else
        f = function (x, t, equations)
            g = equations.gamma
            u = bf(x, t, equations)
            rho = u[1]
            v1 = u[2] / u[1]
            v2 = u[3] / u[1]
            p = (g - 1) * (u[4] - 0.5 * (u[2] * v1 + u[3] * v2))
            s = pert((x[1] - x0) / L, (x[2] - y0) / L)
            return prim_to_cons_2d(rho * (1 + A_rho * s), v1 + A_v * s,
                                   v2 + A_v * s, p * (1 + A_p * s), g)
        end
        return ICSpec("superposition", FAMILY_ID["superposition"], f,
                      base.t_end, base.smax, params)
    end
end

# ===========================================================================
#  2D-ONLY FAMILIES
# ===========================================================================

"""
    riemann2d_quadrants(rng; ...) -> ICSpec      [2D ONLY]

Random 2D Riemann quadrant states: four independently sampled primitive states
in four (asymmetrically split) quadrants of the periodic square. On a periodic
mesh the quadrant corners produce four intersecting jump lines -- two interior
and two wrapped -- i.e. a genuine 2D Riemann interaction pattern with
shock-shock, shock-contact and contact-contact crossings. This is the structure
the named 2D Riemann benchmarks are built from, but with randomized states so
that no named configuration is ever reproduced.

Quadrant numbering follows Trixi's 2D Riemann convention:
1 = upper right, 2 = upper left, 3 = lower left, 4 = lower right.
"""
function riemann2d_quadrants(rng::AbstractRNG; dim::Int = 2,
                             gamma::Float64 = 1.4, L::Float64 = 2.0,
                             xmin = -1.0, ncells_hint::Int = 32)
    dim == 2 || error("riemann2d_quadrants is 2D only")
    s = [sample_state(rng, 2) for _ in 1:4]
    smax = maximum(state_speed(si, gamma) for si in s)
    t_end = final_time(rng, smax, L)

    ax = unif(rng, 0.3, 0.7)
    ay = unif(rng, 0.3, 0.7)

    params = Dict{String, Any}("split_x" => ax, "split_y" => ay,
                               "rho" => [si.rho for si in s],
                               "p" => [si.p for si in s],
                               "v1" => [si.v[1] for si in s],
                               "v2" => [si.v[2] for si in s])

    x0 = xmin
    y0 = xmin
    f = function (x, t, equations)
        g = equations.gamma
        sx = frac01((x[1] - x0) / L)
        sy = frac01((x[2] - y0) / L)
        k = sx >= ax ? (sy >= ay ? 1 : 4) : (sy >= ay ? 2 : 3)
        si = s[k]
        return prim_to_cons_2d(si.rho, si.v[1], si.v[2], si.p, g)
    end
    return ICSpec("riemann2d_quadrants", FAMILY_ID["riemann2d_quadrants"], f,
                  t_end, smax, params)
end

"""
    rotated_riemann2d(rng; ...) -> ICSpec        [2D ONLY]

Two independent rotated planar jump systems superposed, each with its own
lattice-compatible normal, producing oblique interacting discontinuities that
are not aligned with the mesh. This is the mesh-alignment stress case for the
sensor: the same physical jump seen at many angles relative to the element
edges.
"""
function rotated_riemann2d(rng::AbstractRNG; dim::Int = 2,
                           gamma::Float64 = 1.4, L::Float64 = 2.0,
                           xmin = -1.0, ncells_hint::Int = 32)
    dim == 2 || error("rotated_riemann2d is 2D only")
    pq1 = rand(rng, LATTICE_NORMALS)
    pq2 = rand(rng, LATTICE_NORMALS)

    sA = sample_state(rng, 2)
    sB = sample_state(rng, 2)
    sC = sample_state(rng, 2)
    smax = maximum(state_speed(si, gamma) for si in (sA, sB, sC))
    t_end = final_time(rng, smax, L)

    a1 = unif(rng, 0.1, 0.4)
    b1 = unif(rng, 0.6, 0.9)
    a2 = unif(rng, 0.1, 0.4)
    b2 = unif(rng, 0.6, 0.9)

    params = Dict{String, Any}("normal1" => collect(pq1),
                               "normal2" => collect(pq2),
                               "phases" => [a1, b1, a2, b2],
                               "rho" => [sA.rho, sB.rho, sC.rho],
                               "p" => [sA.p, sB.p, sC.p])

    x0 = xmin
    y0 = xmin
    f = function (x, t, equations)
        g = equations.gamma
        xi1 = frac01((pq1[1] * (x[1] - x0) + pq1[2] * (x[2] - y0)) / L)
        xi2 = frac01((pq2[1] * (x[1] - x0) + pq2[2] * (x[2] - y0)) / L)
        in1 = periodic_indicator(xi1, a1, b1) == 1.0
        in2 = periodic_indicator(xi2, a2, b2) == 1.0
        si = in1 ? (in2 ? sA : sB) : (in2 ? sC : sB)
        return prim_to_cons_2d(si.rho, si.v[1], si.v[2], si.p, g)
    end
    return ICSpec("rotated_riemann2d", FAMILY_ID["rotated_riemann2d"], f,
                  t_end, smax, params)
end

# ===========================================================================
#  Dispatch
# ===========================================================================

const IC_FACTORIES = Dict{String, Function}("random_riemann" => random_riemann,
                                            "smooth_field" => smooth_field,
                                            "steep_smooth" => steep_smooth,
                                            "isolated_contact" => isolated_contact,
                                            "superposition" => superposition,
                                            "riemann2d_quadrants" => riemann2d_quadrants,
                                            "rotated_riemann2d" => rotated_riemann2d)

"""
    sample_ic(rng, family, dim; gamma, L, xmin, ncells_hint) -> ICSpec

Build one randomized initial condition of the named family.
"""
function sample_ic(rng::AbstractRNG, family::AbstractString, dim::Int;
                   gamma::Float64 = 1.4, L::Float64 = 2.0, xmin = -1.0,
                   ncells_hint::Int = 128)
    haskey(IC_FACTORIES, family) || error("unknown IC family: $family")
    return IC_FACTORIES[family](rng; dim = dim, gamma = gamma, L = L,
                                xmin = xmin, ncells_hint = ncells_hint)
end

"""
    DEFAULT_FAMILY_WEIGHTS

Relative sampling weights per family. The HARD NEGATIVES (`steep_smooth`) and
`superposition` are over-sampled relative to the trivially easy families,
because those are the samples that actually move the decision boundary.
Unnormalized; `sample_family` normalizes over the families valid for `dim`.
"""
const DEFAULT_FAMILY_WEIGHTS = Dict{String, Float64}("random_riemann" => 0.25,
                                                     "smooth_field" => 0.20,
                                                     "steep_smooth" => 0.25,
                                                     "isolated_contact" => 0.10,
                                                     "superposition" => 0.20,
                                                     "riemann2d_quadrants" => 0.15,
                                                     "rotated_riemann2d" => 0.15)

"""
    sample_family(rng, dim; weights = DEFAULT_FAMILY_WEIGHTS) -> String

Pick a family for one run.
"""
function sample_family(rng::AbstractRNG, dim::Int;
                       weights::Dict{String, Float64} = DEFAULT_FAMILY_WEIGHTS)
    names = families_for_dim(dim)
    ws = [get(weights, n, 0.0) for n in names]
    total = sum(ws)
    total > 0 || error("all family weights are zero for dim = $dim")
    r = rand(rng) * total
    acc = 0.0
    for (i, wi) in enumerate(ws)
        acc += wi
        r <= acc && return names[i]
    end
    return names[end]
end
