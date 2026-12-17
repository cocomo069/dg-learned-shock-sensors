# Semidiscrete entropy audit.
#
# Every `interval` accepted time steps this callback records the mathematical entropy `S`
# and its semidiscrete time derivative `dS/dt = sum_i (dS/du)_i . u_t,i`. Both are obtained
# by *reusing Trixi's own quadrature helpers* -- `analyze(entropy, ...)` and
# `analyze(entropy_timederivative, ...)` (`Trixi.jl/src/callbacks_step/analysis.jl`
# line 627 and `.../analysis_dg1d.jl` line 234 / `analysis_dg2d.jl`) -- so the discrete
# inner products match the solver exactly and are never re-implemented here.
#
# For an entropy-stable scheme with Trixi's convex mathematical entropy, `dS/dt <= 0`
# (entropy is dissipated). A *violation* is a step with `dS/dt > tol`,
# `tol = 1e-13 * |S0|`, i.e. entropy production beyond round-off. The callback accumulates
# the `(t, S, dSdt)` series, the trapezoidal cumulative dissipation `int dS/dt dt`, the
# largest positive excursion, and the violation count.
#
# !!! note "Normalisation"
#     `analyze(entropy_timederivative, ...)` divides the quadrature by the domain volume
#     (`integrate_via_indices(...; normalize = true)`), so `dSdt` is the *domain-averaged*
#     entropy rate and `S` is recorded with the identical `normalize = true` convention
#     (`integrate(entropy, u_ode, semi)`). Keeping both normalised the same way is what
#     makes `int dSdt dt` consistent with `Delta S` and the sign-based violation test
#     invariant to the (constant) domain volume. This differs from the raw
#     `sum_i w_i J_i S(u_i)` only by that constant factor.

"""
    EntropyAuditCallback(; interval = 100, tol_factor = 1.0e-13, RealT = Float64)

`DiscreteCallback` that audits the semidiscrete entropy balance every `interval` accepted
time steps (and once at initialisation, which fixes the reference entropy `S0` and the
tolerance `tol = tol_factor * |S0|`).

At each recorded step it evaluates the full ODE right-hand side once
(`integrator.f(du, u, semi, t)`, exactly as `Trixi.AnalysisCallback` does) and stores

* `t`      -- simulation time,
* `S`      -- mathematical entropy, `Trixi.analyze(entropy, du, u, t, semi)`,
* `dSdt`   -- semidiscrete entropy rate, `Trixi.analyze(entropy_timederivative, du, u, t, semi)`.

Derived quantities available after the run (see [`save_audit`](@ref)):

* `cum_dissipation` -- trapezoidal `int dS/dt dt` over the recorded points,
* `max_violation`   -- largest `dSdt` observed (positive means entropy production),
* `n_violations`    -- number of recorded steps with `dSdt > tol`,
* `tol`             -- the violation tolerance `tol_factor * |S0|`.

Works for both `SemidiscretizationHyperbolic` and `SemidiscretizationHyperbolicParabolic`
(the parabolic contribution enters through the combined `integrator.f`).

See the entropy diagnostic section of
`docs/methods.md`.

```julia
entropy_audit = EntropyAuditCallback(interval = 50)
callbacks = CallbackSet(summary_callback, entropy_audit, stepsize_callback)
# ... solve ...
save_audit(entropy_audit, "results/sod_entropy.csv")
```
"""
mutable struct EntropyAuditCallback{RealT <: Real}
    const interval::Int
    const tol_factor::RealT
    t::Vector{RealT}
    S::Vector{RealT}
    dSdt::Vector{RealT}
    S0::RealT
    tol::RealT
    n_calls::Int
end

function EntropyAuditCallback(; interval::Integer = 100,
                              tol_factor::Real = 1.0e-13,
                              RealT::Type{<:Real} = Float64)
    affect! = EntropyAuditCallback{RealT}(Int(interval), RealT(tol_factor),
                                          RealT[], RealT[], RealT[],
                                          zero(RealT), zero(RealT), 0)

    condition = (u, t, integrator) -> interval > 0 &&
        (integrator.stats.naccept % interval == 0)

    return DiscreteCallback(condition, affect!,
                            save_positions = (false, false),
                            initialize = initialize_entropy_audit!)
end

function initialize_entropy_audit!(cb::DiscreteCallback{Condition, Affect!}, u_ode, t,
                                   integrator) where {Condition,
                                                      Affect! <: EntropyAuditCallback}
    # Record the reference entropy and fix the tolerance from it, then take the t = t0
    # sample so the series always starts at the initial condition.
    cb.affect!(integrator; is_initialization = true)
    return nothing
end

# Shared measurement: evaluate the RHS once and reuse Trixi's quadrature helpers.
@inline function measure_entropy(integrator)
    semi = integrator.p
    u_ode = integrator.u
    t = integrator.t

    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)

    # `integrator.f(du, u, semi, t)` is the combined ODE RHS (hyperbolic, or hyperbolic +
    # parabolic); see `Trixi.jl/src/callbacks_step/analysis.jl` line 349.
    du_ode = first(get_tmp_cache(integrator))
    integrator.f(du_ode, u_ode, semi, t)

    u = wrap_array(u_ode, mesh, equations, solver, cache)
    du = wrap_array(du_ode, mesh, equations, solver, cache)

    S = analyze(entropy, du, u, t, semi)
    dSdt = analyze(entropy_timederivative, du, u, t, semi)
    return t, S, dSdt
end

function (cb::EntropyAuditCallback{RealT})(integrator;
                                           is_initialization::Bool = false) where {RealT}
    t, S, dSdt = measure_entropy(integrator)

    push!(cb.t, RealT(t))
    push!(cb.S, RealT(S))
    push!(cb.dSdt, RealT(dSdt))

    if is_initialization
        cb.S0 = RealT(S)
        cb.tol = cb.tol_factor * abs(RealT(S))
    end
    cb.n_calls += 1

    # avoid re-evaluating possible FSAL stages (Trixi's analysis callback does the same)
    derivative_discontinuity!(integrator, false)
    return nothing
end

"""
    cumulative_dissipation(cb::EntropyAuditCallback)

Trapezoidal approximation of `int dS/dt dt` over the recorded `(t, dSdt)` series. Returns
zero for fewer than two samples.
"""
function cumulative_dissipation(cb::EntropyAuditCallback{RealT}) where {RealT}
    t = cb.t
    dSdt = cb.dSdt
    cum = zero(RealT)
    @inbounds for k in 2:length(t)
        cum += (dSdt[k] + dSdt[k - 1]) / 2 * (t[k] - t[k - 1])
    end
    return cum
end

"""
    max_violation(cb::EntropyAuditCallback)

Largest semidiscrete entropy rate `dSdt` recorded. A value above [`cb.tol`](@ref) means the
scheme produced entropy on at least one step. Returns `zero(RealT)` if nothing was recorded.
"""
function max_violation(cb::EntropyAuditCallback{RealT}) where {RealT}
    return isempty(cb.dSdt) ? zero(RealT) : maximum(cb.dSdt)
end

"""
    n_violations(cb::EntropyAuditCallback)

Number of recorded steps whose entropy rate exceeds the tolerance `cb.tol`.
"""
function n_violations(cb::EntropyAuditCallback)
    tol = cb.tol
    return count(>(tol), cb.dSdt)
end

# Accept either the wrapping `DiscreteCallback` or the bare affect! functor.
_entropy_affect(cb::EntropyAuditCallback) = cb
function _entropy_affect(cb::DiscreteCallback{Condition, Affect!}) where {Condition,
                                                                         Affect! <:
                                                                         EntropyAuditCallback}
    return cb.affect!
end

"""
    save_audit(cb, path)

Write the entropy audit to disk. `cb` may be the [`EntropyAuditCallback`](@ref) or the
`DiscreteCallback` returned by its constructor. Two files are produced:

* `path` -- CSV with header `t,S,dSdt` and one row per recorded step;
* `\$(path).summary.csv` -- CSV with header `cum_dissipation,max_violation,n_violations,tol`
  and a single data row (read by `experiments/run_matrix.jl`).

Returns `path`.
"""
function save_audit(cb, path::AbstractString)
    audit = _entropy_affect(cb)

    open(path, "w") do io
        println(io, "t,S,dSdt")
        writedlm(io, hcat(audit.t, audit.S, audit.dSdt), ',')
    end

    summary_path = string(path, ".summary.csv")
    open(summary_path, "w") do io
        println(io, "cum_dissipation,max_violation,n_violations,tol")
        println(io, string(cumulative_dissipation(audit), ",",
                           max_violation(audit), ",",
                           n_violations(audit), ",",
                           audit.tol))
    end

    return path
end

function Base.show(io::IO, cb::DiscreteCallback{<:Any, <:EntropyAuditCallback})
    @nospecialize cb
    print(io, "EntropyAuditCallback(interval=", cb.affect!.interval, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:EntropyAuditCallback})
    @nospecialize cb
    if get(io, :compact, false)
        show(io, cb)
    else
        audit = cb.affect!
        summary_box(io, "EntropyAuditCallback",
                    ["interval" => audit.interval,
                     "recorded steps" => length(audit.t),
                     "tolerance factor" => audit.tol_factor])
    end
    return nothing
end
