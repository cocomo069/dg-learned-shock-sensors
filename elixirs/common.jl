# =============================================================================
# elixirs/common.jl  --  LearnedShockCapturing.jl, benchmark elixirs
#
# Shared machinery for every benchmark elixir.  This file is the SINGLE PLACE
# where the fixed numerical baseline is encoded and the SINGLE PLACE
# where the LearnedShockCapturing API is called.  If the package API shifts,
# only this file needs to change.
#
# Usage:
#     include("elixirs/common.jl")
#     cfg = MethodConfig(method = :hg_classical, degree = 3,
#                        initial_refinement_or_cells = 7, cfl = 0.5)
#     sol, semi, diag = run_elixir(:sod, cfg; outdir = "out/sod_hg_p3")
#
# Verified against 10_Vendor/Trixi.jl @ v0.17.4-DEV.  Every Trixi symbol used here
# was read out of that source tree; see elixirs/README.md for the audit table.
# =============================================================================

using Trixi
using OrdinaryDiffEqSSPRK          # SSPRK43 + SciMLBase `solve`
using LearnedShockCapturing        # our package

const _ELIXIR_MODULE = @__MODULE__
const _ELIXIR_DIR = @__DIR__

# -----------------------------------------------------------------------------
# Fixed numerical baseline, identical for EVERY experiment.
# Elixirs may not override these silently.
# -----------------------------------------------------------------------------

"Ratio of specific heats used everywhere."
const GAMMA = 1.4

"""
Entropy-conservative two-point volume flux (Ranocha).  Verified export:
`Trixi.flux_ranocha` (src/Trixi.jl export list).
"""
const VOLUME_FLUX = flux_ranocha

"""
Entropy-STABLE surface flux: the entropy-conservative Ranocha flux plus local
Lax-Friedrichs dissipation, i.e. f* = f# + d with (w_L - w_R)^T d <= 0.  Verified exports: `FluxPlusDissipation`,
`DissipationLocalLaxFriedrichs` (both in the flux export block of
src/Trixi.jl).  `DissipationLocalLaxFriedrichs()` defaults to the
`max_abs_speed` wave-speed estimate, which is the estimate consistent with
`StepsizeCallback` (see the PR#2458 note repeated in the stock elixirs).
"""
const SURFACE_FLUX = FluxPlusDissipation(flux_ranocha, DissipationLocalLaxFriedrichs())

"""
Low-order (subcell FV) flux used inside the HG blending and the IDP subcell
limiting.  Stock elixirs pass the surface flux here; we do the same so the FV
operator inherits the same entropy-stable dissipation.
"""
const VOLUME_FLUX_FV = SURFACE_FLUX

"Alternative volume flux for flux sensitivity run (one run only)."
const VOLUME_FLUX_SENSITIVITY = flux_chandrashekar

# Blending parameters, identical for classical AND learned indicators (see docs/methods.md).
const ALPHA_MAX = 0.5
const ALPHA_MIN = 0.001
const ALPHA_SMOOTH = true

"HG indicator variable: rho * p.  Verified export `density_pressure`."
const SHOCK_INDICATOR_VARIABLE = density_pressure

"""
Zhang-Shu positivity thresholds, copied verbatim from the stock Sedov /
forward-step / double-Mach elixirs.
"""
const POSITIVITY_THRESHOLDS = (5.0e-6, 5.0e-6)

# Method taxonomy (docs/methods.md: M1..M6).
const HG_METHODS = (:hg_classical, :hg_nn_class, :hg_nn_reg, :hg_constant)
const PP_METHODS = (:pp_visc, :pp_nn_visc)
const SUBCELL_METHODS = (:idp,)
const ALL_METHODS = (HG_METHODS..., PP_METHODS..., SUBCELL_METHODS...)

# -----------------------------------------------------------------------------
# MethodConfig
# -----------------------------------------------------------------------------

"""
    MethodConfig(; method, degree, initial_refinement_or_cells, cfl, tspan,
                   weights_path, extra)

One row of the experiment matrix.

* `method` -- one of
  `:hg_classical` (M1), `:pp_visc` (M2), `:hg_nn_class` (M3), `:hg_nn_reg` (M4),
  `:pp_nn_visc` (M5), `:idp` (M6).  `:hg_constant` is an extra de-risking gate
  that drives `IndicatorConstantAlpha` through the same plumbing
  (smoke test).
* `degree` -- DGSEM polynomial degree N (`LobattoLegendreBasis(degree)`).
* `initial_refinement_or_cells` -- mesh knob.  `TreeMesh` benchmarks read it as
  `initial_refinement_level` (=> 2^L elements in 1D, 4^L in 2D).  The
  `P4estMesh` benchmarks (double Mach, forward step) read it as the uniform
  `initial_refinement_level` applied on top of the Abaqus base mesh.
  See elixirs/README.md for the level -> cell-count table.
* `cfl` -- hyperbolic CFL number fed to `StepsizeCallback`.
* `tspan` -- `nothing` to use the benchmark's stock final time, or an explicit
  `(t0, t1)` tuple.
* `weights_path` -- JSON MLP weights, required for `:hg_nn_class`, `:hg_nn_reg`,
  `:pp_nn_visc`.
* `extra` -- free-form `Dict{String, Any}` for per-run switches.  Recognised keys:
  - `"positivity"::Bool`      -- attach `PositivityPreservingLimiterZhangShu` as
                                 the SSPRK43 stage limiter.
  - `"gradient_variables"`    -- `:conservative` (default) or `:entropy` for the
                                 Persson-Peraire viscosity route (see docs/methods.md).
  - `"volume_flux"`           -- override the volume flux (sensitivity run only).
  - `"alpha_max"`, `"alpha_min"`, `"alpha_smooth"` -- ablation overrides.
  - `"alpha"`                 -- constant alpha for `:hg_constant`.
  - `"pp_c_nu"`, `"pp_kappa"`, `"pp_c_s"` -- `PPSensor` parameter overrides.
  - `"idp_local_twosided"`, `"idp_positivity_cons"`,
    `"idp_positivity_nonlinear"`, `"idp_local_onesided"`,
    `"idp_newton_iterations"` -- `SubcellLimiterIDP` overrides.
  - `"cfl_parabolic"::Real`   -- parabolic CFL for the `pp_*` methods.
"""
Base.@kwdef struct MethodConfig
    method::Symbol
    degree::Int = 3
    initial_refinement_or_cells::Int = 5
    cfl::Float64 = 0.5
    tspan::Union{Nothing, Tuple{Float64, Float64}} = nothing
    weights_path::Union{Nothing, String} = nothing
    extra::Dict{String, Any} = Dict{String, Any}()
end

"Positional convenience constructor: `MethodConfig(:hg_classical, 3, 7)`."
function MethodConfig(method::Symbol, degree::Integer, mesh_param::Integer; kwargs...)
    return MethodConfig(; method = method, degree = Int(degree),
                        initial_refinement_or_cells = Int(mesh_param), kwargs...)
end

is_blending_method(config::MethodConfig) = config.method in HG_METHODS
is_viscosity_method(config::MethodConfig) = config.method in PP_METHODS
is_subcell_method(config::MethodConfig) = config.method in SUBCELL_METHODS
function is_neural_method(config::MethodConfig)
    return config.method in (:hg_nn_class, :hg_nn_reg, :pp_nn_visc)
end

_extra(config::MethodConfig, key, default) = get(config.extra, key, default)

function _require_weights(config::MethodConfig)
    path = config.weights_path
    (path isa String && !isempty(path)) ||
        error("MethodConfig.method = :" * string(config.method) *
              " requires `weights_path` (JSON MLP weights from training/export.py).")
    isfile(path) || error("MLP weight file not found: " * path)
    return path
end

function _check_method(config::MethodConfig)
    config.method in ALL_METHODS ||
        error("Unknown method :" * string(config.method) *
              ". Supported: " * string(ALL_METHODS) * ".")
    return nothing
end

# -----------------------------------------------------------------------------
# Indicator construction  (the ONLY place LearnedShockCapturing indicators are
# built -- the design requires identical alpha post-processing everywhere, which the
# package guarantees by reusing Trixi's `apply_smoothing!`.)
# -----------------------------------------------------------------------------

function build_indicator(config::MethodConfig, equations, basis)
    alpha_max = _extra(config, "alpha_max", ALPHA_MAX)
    alpha_min = _extra(config, "alpha_min", ALPHA_MIN)
    alpha_smooth = _extra(config, "alpha_smooth", ALPHA_SMOOTH)

    if config.method === :hg_classical
        # Verbatim from examples/tree_1d_dgsem/elixir_euler_sedov_blast_wave.jl
        return IndicatorHennemannGassner(equations, basis;
                                         alpha_max = alpha_max,
                                         alpha_min = alpha_min,
                                         alpha_smooth = alpha_smooth,
                                         variable = SHOCK_INDICATOR_VARIABLE)
    elseif config.method === :hg_constant
        return IndicatorConstantAlpha(equations, basis;
                                      alpha = _extra(config, "alpha", 0.1))
    elseif config.method === :hg_nn_class
        model = load_mlp(_require_weights(config))
        return IndicatorNeuralClassifier(equations, basis;
                                         model = model,
                                         alpha_max = alpha_max,
                                         alpha_min = alpha_min,
                                         alpha_smooth = alpha_smooth)
    elseif config.method === :hg_nn_reg
        model = load_mlp(_require_weights(config))
        return IndicatorNeuralRegressor(equations, basis;
                                        model = model,
                                        alpha_max = alpha_max,
                                        alpha_min = alpha_min,
                                        alpha_smooth = alpha_smooth)
    else
        error("build_indicator: method :" * string(config.method) *
              " is not a blending method.")
    end
end

# -----------------------------------------------------------------------------
# Subcell (IDP) limiter -- mirrors
# examples/tree_2d_dgsem/elixir_euler_sedov_blast_wave_sc_subcell.jl
# -----------------------------------------------------------------------------

function build_subcell_limiter(config::MethodConfig, equations, basis)
    return SubcellLimiterIDP(equations, basis;
                             local_twosided_variables_cons = _extra(config,
                                                                    "idp_local_twosided",
                                                                    ["rho"]),
                             positivity_variables_cons = _extra(config,
                                                                "idp_positivity_cons",
                                                                String[]),
                             positivity_variables_nonlinear = _extra(config,
                                                                     "idp_positivity_nonlinear",
                                                                     [pressure]),
                             local_onesided_variables_nonlinear = _extra(config,
                                                                         "idp_local_onesided",
                                                                         [(entropy_guermond_etal,
                                                                           min)]),
                             # The stock elixir notes that the default is not
                             # sufficient to fulfill the bounds properly.
                             max_iterations_newton = _extra(config,
                                                            "idp_newton_iterations", 30))
end

# -----------------------------------------------------------------------------
# Solver
# -----------------------------------------------------------------------------

"""
    build_solver(config, equations) -> DGSEM

Assembles the DGSEM operator with the volume integral demanded by
`config.method`.  The surface flux is fixed by the fixed baseline for every method.
"""
# Resolve a volume-flux specification to a callable. The experiment harness passes flux
# choices by NAME (a string, e.g. from matrix.toml volume_flux = "flux_ranocha"), so map the
# known names to the actual functions; a function passed directly is returned unchanged.
function _resolve_volume_flux(x)
    x isa AbstractString || return x
    x == "flux_ranocha" && return VOLUME_FLUX
    x == "flux_chandrashekar" && return VOLUME_FLUX_SENSITIVITY
    error("unknown volume_flux name \"$x\" (known: flux_ranocha, flux_chandrashekar)")
end

function build_solver(config::MethodConfig, equations)
    _check_method(config)
    basis = LobattoLegendreBasis(config.degree)
    volume_flux = _resolve_volume_flux(_extra(config, "volume_flux", VOLUME_FLUX))

    if is_blending_method(config)
        indicator = build_indicator(config, equations, basis)
        volume_integral = VolumeIntegralShockCapturingHG(indicator;
                                                         volume_flux_dg = volume_flux,
                                                         volume_flux_fv = VOLUME_FLUX_FV)
    elseif is_subcell_method(config)
        if ndims(equations) == 1
            error("SubcellLimiterIDP has no 1D implementation in Trixi v0.17.4-DEV " *
                  "(only subcell_limiters_2d.jl / _3d.jl exist). Method :idp is 2D-only.")
        end
        limiter = build_subcell_limiter(config, equations, basis)
        volume_integral = VolumeIntegralSubcellLimiting(limiter;
                                                        volume_flux_dg = volume_flux,
                                                        volume_flux_fv = VOLUME_FLUX_FV)
    elseif is_viscosity_method(config)
        # Persson-Peraire route: plain flux differencing; the shock capturing
        # lives entirely in the parabolic term (see docs/methods.md).
        volume_integral = VolumeIntegralFluxDifferencing(volume_flux)
    else
        error("build_solver: unhandled method :" * string(config.method) * ".")
    end

    return DGSEM(basis, SURFACE_FLUX, volume_integral)
end

# -----------------------------------------------------------------------------
# Parabolic (artificial viscosity) branch
# -----------------------------------------------------------------------------

function build_pp_sensor(config::MethodConfig, equations, basis)
    # The package's PPSensor carries the hyperbolic equations + basis (needed for the modal
    # Vandermonde and the elementwise nu cache): PPSensor(equations, basis; kwargs).
    kwargs = Dict{Symbol, Any}()
    haskey(config.extra, "pp_c_nu") && (kwargs[:c_nu] = config.extra["pp_c_nu"])
    haskey(config.extra, "pp_kappa") && (kwargs[:kappa] = config.extra["pp_kappa"])
    haskey(config.extra, "pp_c_s") && (kwargs[:c_s] = config.extra["pp_c_s"])
    if config.method === :pp_nn_visc
        # M5 (learned viscosity amount) requires a PPSensor variant that consumes an
        # MLP; not exercised: no trained weights exist for this arm.
        kwargs[:model] = load_mlp(_require_weights(config))
    end
    return PPSensor(equations, basis; kwargs...)
end

"""
    build_parabolic_equations(config, equations, basis) -> (equations_parabolic, sensor)

Construct the `VariableLaplaceDiffusion{1,2}D` parabolic equation AND the `PPSensor`
that drives its per-element viscosity.

The package design decouples the two: the parabolic equation carries a `diffusivity` vector
(constructed empty, auto-resized on first `update_viscosity!`), and the sensor writes into
it every step via a `ViscosityUpdateCallback` (wired in `standard_callbacks`). The
constructor takes the hyperbolic `equations` positionally and a gradient-variable TYPE
(`GradientVariablesConservative` / `GradientVariablesEntropy`), not a symbol.
"""
function build_parabolic_equations(config::MethodConfig, equations, basis)
    sensor = build_pp_sensor(config, equations, basis)
    # The harness passes extra values as strings (matrix.toml), so accept either a
    # Symbol or a String here.
    gv = Symbol(_extra(config, "gradient_variables", :conservative))
    gv in (:conservative, :entropy) ||
        error("extra[gradient_variables] must be :conservative or :entropy.")
    gvtype = gv === :entropy ? GradientVariablesEntropy : GradientVariablesConservative

    nd = ndims(equations)
    equations_parabolic = if nd == 1
        VariableLaplaceDiffusion1D(equations; gradient_variables = gvtype)
    elseif nd == 2
        VariableLaplaceDiffusion2D(equations; gradient_variables = gvtype)
    else
        error("Persson-Peraire viscosity is implemented for 1D and 2D only.")
    end
    return equations_parabolic, sensor
end

# Default parabolic boundary conditions.
#
# `boundary_condition_do_nothing` carries the catch-all parabolic method
#     (::BoundaryConditionDoNothing)(inner_flux_or_state, other_args...) =
#         inner_flux_or_state
# (Trixi.jl/src/basic_types.jl:114) and its docstring states "Also
# applicable to parabolic equations", so it is a legitimate homogeneous
# extension for both the gradient and the divergence pass.
_default_parabolic_bc(::typeof(boundary_condition_periodic)) = boundary_condition_periodic
function _default_parabolic_bc(bc::NamedTuple)
    return NamedTuple{keys(bc)}(ntuple(_ -> boundary_condition_do_nothing, length(bc)))
end
_default_parabolic_bc(::Any) = boundary_condition_do_nothing

"""
    zero_neumann_bc(equations)

Homogeneous Neumann parabolic boundary condition (zero normal diffusive flux).
Verified export `BoundaryConditionNeumann`; usage pattern copied from
examples/tree_1d_dgsem/elixir_advection_diffusion_neumann_amr.jl.
Offered as an alternative to `boundary_condition_do_nothing` for the parabolic
part; not used by default.
"""
function zero_neumann_bc(equations)
    z = zero(SVector{nvariables(equations), Float64})
    return BoundaryConditionNeumann((x, t, eqs) -> z)
end

# -----------------------------------------------------------------------------
# Semidiscretization
# -----------------------------------------------------------------------------

"""
    build_semidiscretization(config, mesh, equations, initial_condition, solver;
                             boundary_conditions,
                             boundary_conditions_parabolic = nothing,
                             source_terms = nothing)

Branches between `SemidiscretizationHyperbolic` and
`SemidiscretizationHyperbolicParabolic` depending on `config.method`.
"""
function build_semidiscretization(config::MethodConfig, mesh, equations,
                                  initial_condition, solver;
                                  boundary_conditions = boundary_condition_periodic,
                                  boundary_conditions_parabolic = nothing,
                                  source_terms = nothing)
    if is_viscosity_method(config)
        equations_parabolic, pp_sensor = build_parabolic_equations(config, equations,
                                                                   solver.basis)
        bc_par = boundary_conditions_parabolic === nothing ?
                 _default_parabolic_bc(boundary_conditions) :
                 boundary_conditions_parabolic
        semi = SemidiscretizationHyperbolicParabolic(mesh,
                                                     (equations, equations_parabolic),
                                                     initial_condition, solver;
                                                     boundary_conditions = (boundary_conditions,
                                                                            bc_par),
                                                     source_terms = source_terms)
        return semi, pp_sensor
    else
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = boundary_conditions,
                                            source_terms = source_terms)
        return semi, nothing
    end
end

# -----------------------------------------------------------------------------
# Callbacks
# -----------------------------------------------------------------------------

"""
    build_stage_limiter(config) -> limiter or nothing

`PositivityPreservingLimiterZhangShu` as a Runge-Kutta STAGE limiter, exactly as
in examples/tree_1d_dgsem/elixir_euler_positivity.jl and
examples/p4est_2d_dgsem/elixir_euler_double_mach_amr.jl.  Controlled by
`config.extra["positivity"]`.

The default is ON for the Persson-Peraire viscosity methods (`:pp_visc`,
`:pp_nn_visc`) and OFF for every other method.  Reason: the artificial
viscosity is refreshed only once per accepted step (`ViscosityUpdateCallback`),
and the Persson-Peraire sensor is a *modal* smoothness indicator that reads zero
on an element whose interior is constant.  On the standard power-of-two meshes a
Riemann discontinuity sits exactly on an element interface, so at t = 0 (and at
the first step, whose viscosity is frozen from t = 0) the sensor sees smooth data
in every element and `nu = 0` everywhere.  A high-degree (N >= 5) flux-differencing
DGSEM step across that discontinuity with no artificial viscosity produces Gibbs
overshoots large enough to drive the pressure or density negative, which poisons
the very next sensor evaluation (`sqrt` of a negative pressure -> `NaN` sound
speed -> `NaN` viscosity -> `DtNaN`).  The Zhang-Shu limiter squashes those
overshoots back to the (positive) cell mean and lets the run survive the first
few steps until the viscosity switches on.  It almost never activates once the
solution is resolved, so it leaves the working degree-3 runs bit-for-bit
unchanged.  Set `config.extra["positivity"] = false` to disable it explicitly.
"""
# Benchmarks whose initial data is so violent (near-vacuum point blast, strong
# oblique shock, Mach-3 corner) that an explicit high-order step blows the pressure
# or density negative on step one for ANY capturing method unless the Zhang-Shu
# limiter is present. These are the positivity stress tests of the study, run WITH
# the limiter as the baseline and WITHOUT it in the positivity_off ablation.
const POSITIVITY_CRITICAL_BENCHMARKS = ("sedov_1d", "sedov_2d", "double_mach",
                                        "forward_step")

function build_stage_limiter(config::MethodConfig)
    bench = String(_extra(config, "benchmark", ""))
    # Default ON for the Persson-Peraire viscosity route (needs it to survive the
    # first step, where the interface-aligned discontinuity gives nu = 0) and for the
    # positivity-critical benchmarks (all methods need it there). Default OFF
    # elsewhere. An explicit extra["positivity"] (the ablations) always wins.
    default_positivity = is_viscosity_method(config) ||
                         bench in POSITIVITY_CRITICAL_BENCHMARKS
    _extra(config, "positivity", default_positivity) === true || return nothing
    return PositivityPreservingLimiterZhangShu(thresholds = POSITIVITY_THRESHOLDS,
                                               variables = (Trixi.density, pressure))
end

"""
    pp_cfl_parabolic(config) -> Float64

Parabolic CFL number for the Persson-Peraire viscosity route, scaled with the
polynomial degree `N`.

Trixi's parabolic `max_dt` returns `dt_parabolic = cfl_parabolic * h^2 / ((N+1) * nu_max)`
(see `Trixi.max_dt(..., ::AbstractEquationsParabolic, ...)` in
`callbacks_step/stepsize_dg1d.jl`): it divides by a single power of the node
count `N+1`.  The actual explicit-stability limit of a DG Laplacian is far
tighter, `dt <= C * h^2 / (nu_max * N^4)`, because the spectral radius of the
nodal second-derivative operator grows like `N^4 / h^2`.  A fixed
`cfl_parabolic` (the old code passed `config.cfl = 0.5`) therefore over-estimates
the admissible diffusive step by a factor `~ N^3`, which is harmless at `N = 3`
but blows the solve up once the shock forms and the viscosity switches on at
`N = 7`.

We supply the missing degree dependence here: `cfl_parabolic = C_pp * (N+1) / N^4`,
with `C_pp = 6` calibrated on the Sod tube so that `N = 7` lands safely inside the
SSPRK43 diffusive stability region (empirically stable for `cfl_parabolic <~ 0.03`
at `N = 7`; this formula gives `0.020`).  The result is capped at the hyperbolic
`config.cfl` so the parabolic number is never looser than the advective one.  The
dt itself still carries the `1 / nu_max` factor from Trixi, so stronger shocks
(larger `nu`) automatically shrink the step without any benchmark-specific tuning.

Values: `N = 3 -> 0.296`, `N = 5 -> 0.058`, `N = 7 -> 0.020`.  At `N = 3` the
parabolic limit never binds (the hyperbolic step is always smaller), so the
degree-3 runs are unchanged.
"""
function pp_cfl_parabolic(config::MethodConfig)
    N = max(config.degree, 1)
    C_pp = 6.0
    return min(config.cfl, C_pp * (N + 1) / N^4)
end

"""
    standard_callbacks(semi, config; analysis_interval = 100, outdir = "out", ...)

Returns a NamedTuple

    (; callbacks, entropy_audit, alpha_recorder, stage_limiter)

where `callbacks::CallbackSet` is what goes into `solve`, and the other fields
are the handles needed afterwards by `save_audit` / `save_alpha` (and by the
SSPRK43 constructor, in the case of `stage_limiter`).  A bare `CallbackSet`
would hide those handles, hence the NamedTuple.

Contents:
* `SummaryCallback`
* `AnalysisCallback` with `analysis_integrals = (entropy, entropy_timederivative)`
  (entropy diagnostic) plus Trixi's default L2/Linf error output
* `AliveCallback`
* `StepsizeCallback(cfl = config.cfl)`
* `EntropyAuditCallback` (ours)
* `AlphaRecorderCallback` (ours; blending methods only)
* optional `SaveSolutionCallback`
"""
function standard_callbacks(semi, config::MethodConfig;
                            analysis_interval::Int = 100,
                            outdir::AbstractString = "out",
                            save_solution::Bool = false,
                            save_solution_interval::Int = 100,
                            alive_interval::Int = analysis_interval,
                            save_analysis::Bool = false,
                            pp_sensor = nothing)
    summary_callback = SummaryCallback()

    # `entropy_timederivative` is DEFINED but NOT exported by Trixi
    # (src/callbacks_step/analysis.jl:655); it must be qualified.
    analysis_callback = AnalysisCallback(semi;
                                         interval = analysis_interval,
                                         save_analysis = save_analysis,
                                         output_directory = outdir,
                                         analysis_integrals = (entropy,
                                                               Trixi.entropy_timederivative))

    alive_callback = AliveCallback(analysis_interval = alive_interval)

    # A hyperbolic-parabolic solve needs BOTH the advective and the diffusive CFL
    # restriction, otherwise the explicit step size is unbounded when the artificial
    # viscosity starts near zero and the integrator takes one giant (wrong) step.
    # Viscosity methods therefore always get a parabolic CFL, scaled with the
    # polynomial degree (see `pp_cfl_parabolic`).
    stepsize_callback = if haskey(config.extra, "cfl_parabolic")
        StepsizeCallback(cfl = config.cfl,
                         cfl_parabolic = config.extra["cfl_parabolic"])
    elseif is_viscosity_method(config)
        StepsizeCallback(cfl = config.cfl, cfl_parabolic = pp_cfl_parabolic(config))
    else
        StepsizeCallback(cfl = config.cfl)
    end

    cbs = Any[summary_callback, analysis_callback, alive_callback, stepsize_callback]

    # For the Persson-Peraire viscosity route, refresh the per-element diffusivity
    # from the sensor every step (interval = 1) and once at initialize!, before the
    # first RHS evaluation. Placed first so nu is current when analysis reads entropy.
    if pp_sensor !== nothing
        pushfirst!(cbs, ViscosityUpdateCallback(pp_sensor; interval = 1))
    end

    entropy_audit = EntropyAuditCallback(; interval = analysis_interval)
    push!(cbs, entropy_audit)

    alpha_recorder = nothing
    if is_blending_method(config)
        alpha_recorder = AlphaRecorderCallback(; interval = analysis_interval)
        push!(cbs, alpha_recorder)
    end

    if save_solution
        push!(cbs,
              SaveSolutionCallback(interval = save_solution_interval,
                                   output_directory = outdir,
                                   save_initial_solution = true,
                                   save_final_solution = true,
                                   solution_variables = cons2prim))
    end

    return (; callbacks = CallbackSet(cbs...),
            entropy_audit = entropy_audit,
            alpha_recorder = alpha_recorder,
            stage_limiter = build_stage_limiter(config))
end

# -----------------------------------------------------------------------------
# Time integration
# -----------------------------------------------------------------------------

"""
    solve_ode(ode, config, cbs)

the fixed baseline fixes SSPRK43 with a StepsizeCallback-driven CFL policy
(`adaptive = false`, `dt` overwritten by the callback), mirroring the stock
pattern (e.g. examples/dgmulti_1d/elixir_euler_modified_sod.jl uses
`SSPRK43(); adaptive = false`).

The single exception is `:idp`: `SubcellLimiterIDP` requires Trixi's own
`Trixi.SimpleSSPRK33` with the `SubcellLimiterIDPCorrection()` /
`BoundsCheckCallback()` stage callbacks -- see
examples/tree_2d_dgsem/elixir_euler_sedov_blast_wave_sc_subcell.jl.  This is a
documented, unavoidable deviation from the otherwise fixed integrator.
"""
function solve_ode(ode, config::MethodConfig, cbs;
                   outdir::AbstractString = "out", maxiters::Int = 10^7)
    if is_subcell_method(config)
        stage_callbacks = (SubcellLimiterIDPCorrection(),
                           BoundsCheckCallback(save_errors = false,
                                               output_directory = outdir))
        return Trixi.solve(ode, Trixi.SimpleSSPRK33(stage_callbacks = stage_callbacks);
                           dt = 1.0,  # overwritten by the StepsizeCallback
                           maxiters = maxiters,
                           ode_default_options()..., callback = cbs.callbacks)
    end

    alg = cbs.stage_limiter === nothing ? SSPRK43() :
          SSPRK43(; stage_limiter! = cbs.stage_limiter)

    return solve(ode, alg;
                 dt = 1.0,          # overwritten by the StepsizeCallback
                 adaptive = false,
                 maxiters = maxiters,
                 ode_default_options()..., callback = cbs.callbacks)
end

# -----------------------------------------------------------------------------
# Benchmark registry + dispatcher
# -----------------------------------------------------------------------------

const BENCHMARK_FILES = Dict{Symbol, String}(:sod => "sod.jl",
                                             :shu_osher => "shu_osher.jl",
                                             :sedov_1d => "sedov_1d.jl",
                                             :sedov_2d => "sedov_2d.jl",
                                             :isentropic_vortex => "isentropic_vortex.jl",
                                             :riemann2d_cfg3 => "riemann2d_cfg3.jl",
                                             :double_mach => "double_mach.jl",
                                             :forward_step => "forward_step.jl",
                                             :kelvin_helmholtz => "kelvin_helmholtz.jl")

"Populated by `register_benchmark!` when a benchmark file is included."
const BENCHMARK_SETUPS = Dict{Symbol, Any}()

register_benchmark!(name::Symbol, f) = (BENCHMARK_SETUPS[name] = f)

function ensure_benchmark_loaded(benchmark::Symbol)
    haskey(BENCHMARK_SETUPS, benchmark) && return nothing
    haskey(BENCHMARK_FILES, benchmark) ||
        error("Unknown benchmark :" * string(benchmark) * ". Known: " *
              string(sort(collect(keys(BENCHMARK_FILES)))) * ".")
    Base.include(_ELIXIR_MODULE, joinpath(_ELIXIR_DIR, BENCHMARK_FILES[benchmark]))
    haskey(BENCHMARK_SETUPS, benchmark) ||
        error(BENCHMARK_FILES[benchmark] * " did not call register_benchmark!.")
    return nothing
end

"""
    benchmark_setup(benchmark, config)

Loads the benchmark file if necessary and returns its NamedTuple
`(; equations, mesh, initial_condition, boundary_conditions,
   boundary_conditions_parabolic, tspan, source_terms)`.
"""
function benchmark_setup(benchmark::Symbol, config::MethodConfig)
    ensure_benchmark_loaded(benchmark)
    return BENCHMARK_SETUPS[benchmark](config)
end

"Resolve `config.tspan` against the benchmark's stock final time."
function resolve_tspan(config::MethodConfig, default_tspan)
    return config.tspan === nothing ? default_tspan : config.tspan
end

# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

"""
    run_elixir(benchmark::Symbol, config::MethodConfig; outdir, kwargs...)
        -> (sol, semi, diagnostics)

Runs one cell of the experiment matrix.  `diagnostics` is a NamedTuple with the
run identifiers, cost counters, the ODE return code and the paths of the entropy
audit / alpha-history files (written via `save_audit` / `save_alpha`).

NOTE: this does real CPU work.
"""
function run_elixir(benchmark::Symbol, config::MethodConfig;
                    outdir::AbstractString = joinpath("out",
                                                      string(benchmark) * "_" *
                                                      string(config.method)),
                    analysis_interval::Int = 100,
                    save_solution::Bool = false,
                    save_analysis::Bool = false,
                    maxiters::Int = 10^7)
    _check_method(config)
    # Record which benchmark this is so downstream callback builders (e.g. the
    # positivity-critical default in build_stage_limiter) behave identically whether
    # the run comes from the experiment harness or a direct run_elixir call.
    get!(config.extra, "benchmark", string(benchmark))
    mkpath(outdir)

    setup = benchmark_setup(benchmark, config)
    equations = setup.equations
    solver = build_solver(config, equations)

    semi, pp_sensor = build_semidiscretization(config, setup.mesh, equations,
                                               setup.initial_condition, solver;
                                               boundary_conditions = setup.boundary_conditions,
                                               boundary_conditions_parabolic = get(setup,
                                                                                   :boundary_conditions_parabolic,
                                                                                   nothing),
                                               source_terms = get(setup, :source_terms,
                                                                   nothing))

    tspan = resolve_tspan(config, setup.tspan)
    ode = semidiscretize(semi, tspan)

    cbs = standard_callbacks(semi, config;
                             analysis_interval = analysis_interval,
                             outdir = outdir,
                             save_solution = save_solution,
                             save_analysis = save_analysis,
                             pp_sensor = pp_sensor)

    t_start = time()
    sol = solve_ode(ode, config, cbs; outdir = outdir, maxiters = maxiters)
    wall_clock = time() - t_start

    # Persist our diagnostics.
    audit_path = joinpath(outdir, "entropy_audit.csv")
    save_audit(cbs.entropy_audit, audit_path)

    alpha_path = nothing
    if cbs.alpha_recorder !== nothing
        alpha_path = joinpath(outdir, "alpha_history.h5")
        save_alpha(cbs.alpha_recorder, alpha_path)
    end

    _, _, dg, cache = Trixi.mesh_equations_solver_cache(semi)
    diagnostics = (; benchmark = benchmark,
                   method = config.method,
                   degree = config.degree,
                   mesh_param = config.initial_refinement_or_cells,
                   cfl = config.cfl,
                   tspan = tspan,
                   weights_path = config.weights_path,
                   nelements = Trixi.nelements(dg, cache),
                   ndofs = Trixi.ndofs(semi),
                   # The IDP/subcell route integrates with Trixi's SimpleSSPRK33, whose
                   # TimeIntegratorSolution has no `.stats`; fall back to the time-point
                   # count there. OrdinaryDiffEq solutions expose `.stats.naccept`.
                   nsteps = hasproperty(sol, :stats) ? sol.stats.naccept :
                            max(0, length(sol.t) - 1),
                   retcode = hasproperty(sol, :retcode) ? sol.retcode : :unknown,
                   # A run only "completed" if it reached the final time AND the
                   # solution is finite. An explicit step that blows up to NaN/Inf can
                   # still land at t_end with retcode Success, so guard against garbage
                   # masquerading as success (e.g. a positivity-critical case with no
                   # limiter takes one giant step to a NaN state).
                   completed = (sol.t[end] >= tspan[2] - 1.0e-12) &&
                               all(isfinite, sol.u[end]),
                   wall_clock = wall_clock,
                   outdir = outdir,
                   audit_path = audit_path,
                   alpha_path = alpha_path)

    return sol, semi, diagnostics
end

# -----------------------------------------------------------------------------
# Eager benchmark loading.
#
# Benchmark files are `include`d to define their `setup_*` and
# `initial_condition_*` methods. If that include happens lazily *during* a
# `run_elixir` call (a runtime include), the freshly defined methods live in a
# newer world age than the executing call, and Trixi's `compute_coefficients!`
# hits a "method too new / world age" `MethodError` when it invokes the initial
# condition deep inside `semidiscretize`. `invokelatest` only patches the direct
# call, not those downstream Trixi calls. Loading every benchmark here, at the
# top level of `common.jl`'s own include, defines all methods before any
# `run_elixir` call runs, so the world age has advanced and every method is
# visible. `ensure_benchmark_loaded` remains a safe no-op afterwards.
# -----------------------------------------------------------------------------
for _bench in sort(collect(keys(BENCHMARK_FILES)))
    ensure_benchmark_loaded(_bench)
end
