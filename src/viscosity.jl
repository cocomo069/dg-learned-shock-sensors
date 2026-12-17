# Persson-Peraire artificial-viscosity route (methods M2 / M5 of the run matrix).
#
# Two pieces:
#   1. `PPSensor`   -- the modal smoothness sensor s_e and its sine-ramped coefficient nu_e
#.
#   2. `VariableLaplaceDiffusion{1,2}D` -- parabolic equation types shaped like Trixi's
#      `LaplaceDiffusion1D` / `LaplaceDiffusionEntropyVariables`
#      (`Trixi.jl/src/equations/laplace_diffusion_1d.jl`,
#       `.../laplace_diffusion_entropy_variables.jl`) but with a *per-element* diffusivity
#      vector refreshed from the sensor every step.
#
# Both gradient-variable flavours are provided. The conservative-variable flavour
# is the default for M2/M5 and is the one that can *violate* the semidiscrete entropy
# inequality; the entropy-variable flavour is dissipative by construction and is the
# ablation that makes the violations disappear.

# =======================================================================================
# 1. The Persson-Peraire sensor
# =======================================================================================

"""
    pp_ramp(s, s0, kappa)

The sine ramp of docs/methods.md,

```
ramp(s) = 0                                     for s < s0 - kappa
        = 0.5 * (1 + sin(pi * (s - s0) / (2 kappa)))   for |s - s0| <= kappa
        = 1                                     for s > s0 + kappa
```

Pure function of its arguments; unit-tested without Trixi.
"""
@inline function pp_ramp(s, s0, kappa)
    RealT = promote_type(typeof(s), typeof(s0), typeof(kappa))
    if kappa <= 0
        return s > s0 ? one(RealT) : zero(RealT)
    elseif s < s0 - kappa
        return zero(RealT)
    elseif s > s0 + kappa
        return one(RealT)
    else
        return RealT(0.5) * (one(RealT) + sin(RealT(pi) * (s - s0) / (2 * kappa)))
    end
end

"""
    PPSensor(equations::AbstractEquations, basis::LobattoLegendreBasis;
             variable = Trixi.density_pressure,
             c_nu = 1.0, kappa = 0.5, c_s = 4.0,
             use_l2_weights::Bool = true)

Persson-Peraire smoothness sensor. Per element it computes

```
s_e   = log10( <u - utilde, u - utilde>_e / <u, u>_e )
nu_e  = nu_0 * ramp(s_e; s0, kappa),   nu_0 = c_nu * (h_e / N) * lambda_max(e),
s0    = -c_s * log10(N)
```

on the indicator variable `variable` (default `rho * p`, matching
`docs/features.md` and `IndicatorHennemannGassner`). `utilde` is the degree-`N-1`
truncation: in 1D that drops the single mode `m_N`; in 2D it drops every tensor mode with
`max(jx, jy) == N`, i.e. exactly the set Trixi's 2D Hennemann-Gassner indicator calls
`total_energy - total_energy_clip1`
(`Trixi.jl/src/solvers/dgsem_tree/indicators_2d.jl`).

With `use_l2_weights = true` (default) the modal energies carry the exact `L2` weights
`2 / (2j + 1)` of Trixi's *unnormalised* Legendre basis
(`Trixi.vandermonde_legendre` builds `P_j` with `P_j(1) = 1`), so the ratio really is the
`L2` inner-product ratio of the definition. Set it to `false` to reproduce the unweighted
convention used by `IndicatorHennemannGassner`.

!!! note "Constants"
    `c_nu = 1.0`, `kappa = 0.5`, `c_s = 4.0` are defaults. Every run in the study uses the
    same triple (see `experiments/matrix.toml`).
"""
struct PPSensor{RealT <: Real, Variable, Cache}
    variable::Variable
    c_nu::RealT
    kappa::RealT
    c_s::RealT
    use_l2_weights::Bool
    cache::Cache
end

function PPSensor(equations::AbstractEquations, basis::LobattoLegendreBasis;
                  variable = density_pressure,
                  c_nu = 1.0, kappa = 0.5, c_s = 4.0,
                  use_l2_weights::Bool = true)
    c_nu, kappa, c_s = promote(c_nu, kappa, c_s)
    cache = create_pp_sensor_cache(equations, basis)
    return PPSensor{typeof(c_nu), typeof(variable), typeof(cache)}(variable, c_nu, kappa,
                                                                   c_s, use_l2_weights,
                                                                   cache)
end

function Base.show(io::IO, sensor::PPSensor)
    @nospecialize sensor
    print(io, "PPSensor(", sensor.variable,
          ", c_nu=", sensor.c_nu, ", kappa=", sensor.kappa, ", c_s=", sensor.c_s, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", sensor::PPSensor)
    @nospecialize sensor
    if get(io, :compact, false)
        show(io, sensor)
    else
        summary_box(io, "PPSensor",
                    ["sensor variable" => sensor.variable,
                     "c_nu" => sensor.c_nu,
                     "kappa" => sensor.kappa,
                     "c_s" => sensor.c_s,
                     "L2 modal weights" => (sensor.use_l2_weights ? "yes" : "no")])
    end
    return nothing
end

function create_pp_sensor_cache(equations::AbstractEquations{1},
                                basis::LobattoLegendreBasis)
    uEltype = real(basis)
    MVec = MVector{nnodes(basis), uEltype}
    indicator_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]
    modal_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]
    modal_tmp1_threaded = MVec[]
    nu = Vector{uEltype}()
    s = Vector{uEltype}()
    return (; nu, s, indicator_threaded, modal_threaded, modal_tmp1_threaded)
end

function create_pp_sensor_cache(equations::AbstractEquations{2},
                                basis::LobattoLegendreBasis)
    uEltype = real(basis)
    MA2d = MArray{Tuple{nnodes(basis), nnodes(basis)}, uEltype, 2, nnodes(basis)^2}
    indicator_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    modal_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    modal_tmp1_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    nu = Vector{uEltype}()
    s = Vector{uEltype}()
    return (; nu, s, indicator_threaded, modal_threaded, modal_tmp1_threaded)
end

# L2 weight of the unnormalised Legendre mode `j = i - 1`: int_{-1}^{1} P_j^2 = 2/(2j+1).
@inline function legendre_l2_weight(i::Integer, use_l2_weights::Bool, ::Type{RealT}) where {RealT}
    return use_l2_weights ? RealT(2) / RealT(2 * i - 1) : one(RealT)
end

# Sentinel used when the element energy is exactly zero: forces `ramp == 0`.
const _PP_S_FLOOR = -1.0e30

"""
    calc_pp_viscosity!(sensor::PPSensor, u, mesh, equations, dg::DGSEM, cache)

Fill and return `sensor.cache.nu`, the per-element artificial viscosity of docs/methods.md.
`sensor.cache.s` holds the raw sensor values `s_e` (useful for figures and for Model B's
`log nu_e` regression target).
"""
function calc_pp_viscosity!(sensor::PPSensor, u, mesh, equations, dg::DGSEM, cache)
    @unpack nu, s = sensor.cache
    resize!(nu, nelements(dg, cache))
    resize!(s, nelements(dg, cache))

    @threaded for element in eachelement(dg, cache)
        calc_pp_viscosity_element!(sensor, u, element, mesh, equations, dg, cache)
    end

    return nu
end

@inline function calc_pp_viscosity_element!(sensor::PPSensor, u, element,
                                            mesh::AbstractMesh{1}, equations, dg::DGSEM,
                                            cache)
    @unpack nu, s, indicator_threaded, modal_threaded = sensor.cache
    @unpack c_nu, kappa, c_s, use_l2_weights, variable = sensor

    RealT = eltype(nu)
    n_nodes = nnodes(dg)
    polydeg_ = n_nodes - 1

    indicator = indicator_threaded[Threads.threadid()]
    modal = modal_threaded[Threads.threadid()]

    for i in eachnode(dg)
        u_local = get_node_vars(u, equations, dg, i, element)
        indicator[i] = variable(u_local, equations)
    end

    multiply_scalar_dimensionwise!(modal, dg.basis.inverse_vandermonde_legendre,
                                   indicator)

    total_energy = zero(RealT)
    for i in 1:n_nodes
        total_energy += legendre_l2_weight(i, use_l2_weights, RealT) * modal[i]^2
    end
    top_energy = legendre_l2_weight(n_nodes, use_l2_weights, RealT) * modal[n_nodes]^2

    s_e = total_energy > 0 ? log10(top_energy / total_energy + eps(RealT)) :
          RealT(_PP_S_FLOOR)
    s[element] = s_e

    # nu_0 = c_nu * (h / N) * lambda_max
    lambda_max = zero(RealT)
    for i in eachnode(dg)
        u_local = get_node_vars(u, equations, dg, i, element)
        lambda_max = max(lambda_max, RealT(maximum(max_abs_speeds(u_local, equations))))
    end
    h_e = element_size(mesh, element, dg, cache)
    nu0 = c_nu * (h_e / max(polydeg_, 1)) * lambda_max

    s0 = -c_s * log10(RealT(max(polydeg_, 1)))
    nu[element] = nu0 * pp_ramp(s_e, s0, kappa)

    return nothing
end

@inline function calc_pp_viscosity_element!(sensor::PPSensor, u, element,
                                            mesh::AbstractMesh{2}, equations, dg::DGSEM,
                                            cache)
    @unpack nu, s, indicator_threaded, modal_threaded, modal_tmp1_threaded = sensor.cache
    @unpack c_nu, kappa, c_s, use_l2_weights, variable = sensor

    RealT = eltype(nu)
    n_nodes = nnodes(dg)
    polydeg_ = n_nodes - 1

    indicator = indicator_threaded[Threads.threadid()]
    modal = modal_threaded[Threads.threadid()]
    modal_tmp1 = modal_tmp1_threaded[Threads.threadid()]

    for j in eachnode(dg), i in eachnode(dg)
        u_local = get_node_vars(u, equations, dg, i, j, element)
        indicator[i, j] = variable(u_local, equations)
    end

    multiply_scalar_dimensionwise!(modal, dg.basis.inverse_vandermonde_legendre,
                                   indicator, modal_tmp1)

    total_energy = zero(RealT)
    top_energy = zero(RealT)
    for j in 1:n_nodes, i in 1:n_nodes
        w = legendre_l2_weight(i, use_l2_weights, RealT) *
            legendre_l2_weight(j, use_l2_weights, RealT)
        e = w * modal[i, j]^2
        total_energy += e
        # degree-(N-1) truncation of a tensor-product basis: drop max(jx, jy) == N
        if i == n_nodes || j == n_nodes
            top_energy += e
        end
    end

    s_e = total_energy > 0 ? log10(top_energy / total_energy + eps(RealT)) :
          RealT(_PP_S_FLOOR)
    s[element] = s_e

    lambda_max = zero(RealT)
    for j in eachnode(dg), i in eachnode(dg)
        u_local = get_node_vars(u, equations, dg, i, j, element)
        lambda_max = max(lambda_max, RealT(maximum(max_abs_speeds(u_local, equations))))
    end
    h_e = element_size(mesh, element, dg, cache)
    nu0 = c_nu * (h_e / max(polydeg_, 1)) * lambda_max

    s0 = -c_s * log10(RealT(max(polydeg_, 1)))
    nu[element] = nu0 * pp_ramp(s_e, s0, kappa)

    return nothing
end

"""
    element_size(mesh, element, dg::DGSEM, cache)

Edge length `h_e` of a Cartesian element, read off `cache.elements.node_coordinates`
(LGL nodes include the element endpoints, so the first and last node span the element).
In 2D the smaller of the two edge lengths is returned; on a `TreeMesh` they are equal.
"""
@inline function element_size(mesh::AbstractMesh{1}, element, dg::DGSEM, cache)
    nc = cache.elements.node_coordinates
    n = nnodes(dg)
    return abs(nc[1, n, element] - nc[1, 1, element])
end

@inline function element_size(mesh::AbstractMesh{2}, element, dg::DGSEM, cache)
    nc = cache.elements.node_coordinates
    n = nnodes(dg)
    hx = abs(nc[1, n, 1, element] - nc[1, 1, 1, element])
    hy = abs(nc[2, 1, n, element] - nc[2, 1, 1, element])
    return min(hx, hy)
end

# =======================================================================================
# 2. Parabolic equations with a per-element diffusivity
# =======================================================================================

"""
    VariableLaplaceDiffusion1D(equations_hyperbolic;
                               gradient_variables = Trixi.GradientVariablesConservative,
                               n_elements = 0, RealT = Float64)
    VariableLaplaceDiffusion2D(equations_hyperbolic; ...)

Scalar Laplacian diffusion `div(nu_e grad u)` with an **element-wise** diffusivity, for
the Persson-Peraire route of docs/methods.md. Structurally a copy of Trixi's
`LaplaceDiffusion1D` / `LaplaceDiffusion2D`, except that `diffusivity` is a
`Vector{RealT}` of length `nelements` that [`update_viscosity!`](@ref) refreshes from a
[`PPSensor`](@ref).

Two gradient-variable flavours, mirroring Trixi's `LaplaceDiffusion` versus
`LaplaceDiffusionEntropyVariables`:

* `gradient_variables = Trixi.GradientVariablesConservative` (default) -- gradients of the
  conservative variables, `f = nu_e * grad u`. This is the naive route and is **not**
  guaranteed to dissipate entropy; producing that violation is the point of the conservative flavour.
* `gradient_variables = Trixi.GradientVariablesEntropy` -- gradients of the entropy
  variables, `f = nu_e * (du/dw) grad w`, which is entropy dissipative by construction.
  Dispatch is via `Trixi.gradient_variable_transformation`, exactly as in
  `Trixi.jl/src/equations/laplace_diffusion_entropy_variables.jl`.

!!! warning "Element-aware flux"
    Trixi's generic `Trixi.flux(u, gradients, orientation, equations_parabolic)` does not
    receive the element index, so it *cannot* apply a per-element coefficient. This
    package therefore specialises `Trixi.calc_parabolic_fluxes!` (the only caller on
    `TreeMesh`, see `Trixi.jl/src/solvers/dgsem_tree/dg_1d_parabolic.jl:209` and
    `dg_2d_parabolic.jl:490`) and makes the generic `flux` throw, so that a dispatch
    regression fails loudly instead of silently using a constant viscosity.
"""
struct VariableLaplaceDiffusion1D{GradientVariables, E, NVARS, RealT <: Real} <:
       AbstractLaplaceDiffusion{1, NVARS}
    diffusivity::Vector{RealT}
    diffusivity_max::Base.RefValue{RealT}
    equations_hyperbolic::E
end

@doc (@doc VariableLaplaceDiffusion1D)
struct VariableLaplaceDiffusion2D{GradientVariables, E, NVARS, RealT <: Real} <:
       AbstractLaplaceDiffusion{2, NVARS}
    diffusivity::Vector{RealT}
    diffusivity_max::Base.RefValue{RealT}
    equations_hyperbolic::E
end

const VariableLaplaceDiffusion{GV, E, NVARS, RealT} = Union{VariableLaplaceDiffusion1D{GV,
                                                                                       E,
                                                                                       NVARS,
                                                                                       RealT},
                                                            VariableLaplaceDiffusion2D{GV,
                                                                                       E,
                                                                                       NVARS,
                                                                                       RealT}}

for (EqType, NDIMS) in ((:VariableLaplaceDiffusion1D, 1), (:VariableLaplaceDiffusion2D, 2))
    @eval begin
        function $(EqType)(equations_hyperbolic::AbstractEquations{$NDIMS};
                           gradient_variables = GradientVariablesConservative,
                           n_elements::Integer = 0,
                           RealT::Type{<:Real} = Float64)
            if !(gradient_variables === GradientVariablesConservative ||
                 gradient_variables === GradientVariablesEntropy)
                throw(ArgumentError("gradient_variables must be " *
                                    "Trixi.GradientVariablesConservative or " *
                                    "Trixi.GradientVariablesEntropy, got " *
                                    "$(gradient_variables)"))
            end
            diffusivity = zeros(RealT, n_elements)
            return $(EqType){gradient_variables, typeof(equations_hyperbolic),
                             nvariables(equations_hyperbolic),
                             RealT}(diffusivity, Ref(zero(RealT)), equations_hyperbolic)
        end
    end
end

function Base.show(io::IO, equations::VariableLaplaceDiffusion1D{GV}) where {GV}
    print(io, "VariableLaplaceDiffusion1D(", nameof(GV),
          ", nelements=", length(equations.diffusivity),
          ", nu_max=", equations.diffusivity_max[], ")")
    return nothing
end

function Base.show(io::IO, equations::VariableLaplaceDiffusion2D{GV}) where {GV}
    print(io, "VariableLaplaceDiffusion2D(", nameof(GV),
          ", nelements=", length(equations.diffusivity),
          ", nu_max=", equations.diffusivity_max[], ")")
    return nothing
end

function Trixi.varnames(variable_mapping,
                        equations_parabolic::VariableLaplaceDiffusion1D)
    return varnames(variable_mapping, equations_parabolic.equations_hyperbolic)
end

function Trixi.varnames(variable_mapping,
                        equations_parabolic::VariableLaplaceDiffusion2D)
    return varnames(variable_mapping, equations_parabolic.equations_hyperbolic)
end

# --- gradient variables -----------------------------------------------------------------

function Trixi.gradient_variable_transformation(::VariableLaplaceDiffusion1D{GradientVariablesConservative})
    return cons2cons
end
function Trixi.gradient_variable_transformation(::VariableLaplaceDiffusion2D{GradientVariablesConservative})
    return cons2cons
end
function Trixi.gradient_variable_transformation(::VariableLaplaceDiffusion1D{GradientVariablesEntropy})
    return cons2entropy
end
function Trixi.gradient_variable_transformation(::VariableLaplaceDiffusion2D{GradientVariablesEntropy})
    return cons2entropy
end

function Trixi.cons2entropy(u, equations::VariableLaplaceDiffusion1D)
    return cons2entropy(u, equations.equations_hyperbolic)
end
function Trixi.cons2entropy(u, equations::VariableLaplaceDiffusion2D)
    return cons2entropy(u, equations.equations_hyperbolic)
end
function Trixi.entropy2cons(w, equations::VariableLaplaceDiffusion1D)
    return entropy2cons(w, equations.equations_hyperbolic)
end
function Trixi.entropy2cons(w, equations::VariableLaplaceDiffusion2D)
    return entropy2cons(w, equations.equations_hyperbolic)
end

# --- CFL bookkeeping ----------------------------------------------------------------------
# `have_constant_diffusivity` is inherited as `True()` from `AbstractLaplaceDiffusion`
# (`Trixi.jl/src/equations/laplace_diffusion.jl`), so `StepsizeCallback` asks for a
# single scalar. We hand it the current maximum over elements, which is the conservative
# choice for the parabolic stability limit.
Trixi.max_diffusivity(equations::VariableLaplaceDiffusion1D) = equations.diffusivity_max[]
Trixi.max_diffusivity(equations::VariableLaplaceDiffusion2D) = equations.diffusivity_max[]

# LDG penalisation (only used with `Trixi.ParabolicFormulationLocalDG`; the default
# `ParabolicFormulationBassiRebay1` never calls this).
function Trixi.penalty(u_outer, u_inner, inv_h,
                       equations_parabolic::VariableLaplaceDiffusion1D,
                       dg::ParabolicFormulationLocalDG)
    return dg.penalty_parameter * (u_outer - u_inner) *
           equations_parabolic.diffusivity_max[]
end
function Trixi.penalty(u_outer, u_inner, inv_h,
                       equations_parabolic::VariableLaplaceDiffusion2D,
                       dg::ParabolicFormulationLocalDG)
    return dg.penalty_parameter * (u_outer - u_inner) *
           equations_parabolic.diffusivity_max[]
end

# --- flux ------------------------------------------------------------------------------

const _VARIABLE_FLUX_MESSAGE = "VariableLaplaceDiffusion carries a per-element " *
                               "diffusivity, but `Trixi.flux(u, gradients, orientation, " *
                               "equations_parabolic)` does not receive the element index. " *
                               "This package specialises `Trixi.calc_parabolic_fluxes!` " *
                               "instead. Reaching this method means the specialisation " *
                               "did not dispatch (Trixi API drift) or an unsupported " *
                               "solver/mesh is in use -- see src/viscosity.jl."

function Trixi.flux(u, gradients, orientation::Integer,
                    equations_parabolic::VariableLaplaceDiffusion1D)
    error(_VARIABLE_FLUX_MESSAGE)
end
function Trixi.flux(u, gradients, orientation::Integer,
                    equations_parabolic::VariableLaplaceDiffusion2D)
    error(_VARIABLE_FLUX_MESSAGE)
end

# Element-aware parabolic flux: `f = nu_e * grad(gradient variables)`, with the
# entropy-variable flavour picking up the `du/dw` Jacobian-vector product exactly as
# `Trixi.jl/src/equations/laplace_diffusion_entropy_variables_1d.jl` does.
@inline function variable_laplace_flux(nu, u_node, gradient_node,
                                       equations::VariableLaplaceDiffusion{GradientVariablesConservative})
    return nu * gradient_node
end

@inline function variable_laplace_flux(nu, u_node, gradient_node,
                                       equations::VariableLaplaceDiffusion{GradientVariablesEntropy})
    return nu * apply_jacobian_entropy2cons(gradient_node, u_node,
                                            equations.equations_hyperbolic)
end

"""
    Trixi.calc_parabolic_fluxes!(flux_parabolic, gradients, u_transformed,
                                 mesh::TreeMesh{1},
                                 equations_parabolic::VariableLaplaceDiffusion1D,
                                 dg::DG, cache)

Element-aware replacement for Trixi's generic `calc_parabolic_fluxes!`
(`Trixi.jl/src/solvers/dgsem_tree/dg_1d_parabolic.jl:209`). Identical loop
structure; the only change is that the diffusivity is read per element from
`equations_parabolic.diffusivity`.
"""
function Trixi.calc_parabolic_fluxes!(flux_parabolic, gradients, u_transformed,
                                      mesh::TreeMesh{1},
                                      equations_parabolic::VariableLaplaceDiffusion1D,
                                      dg::DG, cache)
    diffusivity = equations_parabolic.diffusivity
    @assert length(diffusivity)==nelements(dg, cache) "VariableLaplaceDiffusion1D: diffusivity has $(length(diffusivity)) entries but the solver has $(nelements(dg, cache)) elements; call `update_viscosity!` (or add the `ViscosityUpdateCallback`) before solving."

    @threaded for element in eachelement(dg, cache)
        nu = diffusivity[element]
        for i in eachnode(dg)
            u_node = get_node_vars(u_transformed, equations_parabolic, dg, i, element)
            gradients_1_node = get_node_vars(gradients, equations_parabolic, dg, i,
                                             element)
            flux_node = variable_laplace_flux(nu, u_node, gradients_1_node,
                                              equations_parabolic)
            set_node_vars!(flux_parabolic, flux_node, equations_parabolic, dg, i, element)
        end
    end

    return nothing
end

"""
    Trixi.calc_parabolic_fluxes!(flux_parabolic, gradients, u_transformed,
                                 mesh::TreeMesh{2},
                                 equations_parabolic::VariableLaplaceDiffusion2D,
                                 dg::DG, cache)

2D counterpart, mirroring `Trixi.jl/src/solvers/dgsem_tree/dg_2d_parabolic.jl:490`.
"""
function Trixi.calc_parabolic_fluxes!(flux_parabolic, gradients, u_transformed,
                                      mesh::TreeMesh{2},
                                      equations_parabolic::VariableLaplaceDiffusion2D,
                                      dg::DG, cache)
    gradients_x, gradients_y = gradients
    flux_parabolic_x, flux_parabolic_y = flux_parabolic

    diffusivity = equations_parabolic.diffusivity
    @assert length(diffusivity)==nelements(dg, cache) "VariableLaplaceDiffusion2D: diffusivity has $(length(diffusivity)) entries but the solver has $(nelements(dg, cache)) elements; call `update_viscosity!` (or add the `ViscosityUpdateCallback`) before solving."

    @threaded for element in eachelement(dg, cache)
        nu = diffusivity[element]
        for j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u_transformed, equations_parabolic, dg, i, j, element)
            gradients_1_node = get_node_vars(gradients_x, equations_parabolic, dg, i, j,
                                             element)
            gradients_2_node = get_node_vars(gradients_y, equations_parabolic, dg, i, j,
                                             element)

            flux_node_x = variable_laplace_flux(nu, u_node, gradients_1_node,
                                                equations_parabolic)
            flux_node_y = variable_laplace_flux(nu, u_node, gradients_2_node,
                                                equations_parabolic)

            set_node_vars!(flux_parabolic_x, flux_node_x, equations_parabolic, dg,
                           i, j, element)
            set_node_vars!(flux_parabolic_y, flux_node_y, equations_parabolic, dg,
                           i, j, element)
        end
    end

    return nothing
end

# =======================================================================================
# 3. Refreshing the viscosity
# =======================================================================================

"""
    update_viscosity!(equations_parabolic::VariableLaplaceDiffusion, sensor::PPSensor,
                      u, mesh, equations, dg::DGSEM, cache)

Evaluate the Persson-Peraire sensor on the current solution and copy the resulting
`nu_e` into `equations_parabolic.diffusivity` (resizing it if the element count changed),
updating `diffusivity_max` for the parabolic CFL estimate. Returns the diffusivity vector.

Call this from the elixir/harness once per time step -- the [`ViscosityUpdateCallback`](@ref)
does exactly that.

!!! note "Per-stage refresh"
    A refresh at every Runge-Kutta *stage* would require a stage callback, which
    `Trixi.SimpleIntegratorSSP` supports but `OrdinaryDiffEqSSPRK`'s `SSPRK43` (the fixed
    integrator of the fixed baseline) does not. This package therefore refreshes once per accepted
    step via a `DiscreteCallback`, which is the standard practice for artificial-viscosity
    sensors and keeps the operator frozen within a step.
"""
function update_viscosity!(equations_parabolic::VariableLaplaceDiffusion,
                           sensor::PPSensor, u, mesh, equations, dg::DGSEM, cache)
    nu = calc_pp_viscosity!(sensor, u, mesh, equations, dg, cache)

    diffusivity = equations_parabolic.diffusivity
    if length(diffusivity) != length(nu)
        resize!(diffusivity, length(nu))
    end
    @inbounds for e in eachindex(nu)
        diffusivity[e] = nu[e]
    end

    equations_parabolic.diffusivity_max[] = isempty(nu) ? zero(eltype(diffusivity)) :
                                            maximum(diffusivity)
    return diffusivity
end

"""
    update_viscosity!(semi::SemidiscretizationHyperbolicParabolic, sensor::PPSensor, u_ode)

Convenience wrapper: unpacks `mesh_equations_solver_cache(semi)`, wraps `u_ode`, and calls
the method above on `semi.equations_parabolic`.
"""
function update_viscosity!(semi::SemidiscretizationHyperbolicParabolic,
                           sensor::PPSensor, u_ode)
    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    u = wrap_array(u_ode, semi)
    return update_viscosity!(semi.equations_parabolic, sensor, u, mesh, equations, solver,
                             cache)
end

"""
    ViscosityUpdateCallback(sensor::PPSensor; interval = 1)

`DiscreteCallback` that calls [`update_viscosity!`](@ref) every `interval` accepted time
steps (and once during `initialize!`, before the first right-hand-side evaluation), so the
per-element Persson-Peraire viscosity always reflects the current solution.

The callback reads `integrator.p` (the `SemidiscretizationHyperbolicParabolic`) and
therefore needs no further wiring in the elixir:

```julia
callbacks = CallbackSet(summary_callback, ViscosityUpdateCallback(sensor),
                        analysis_callback, stepsize_callback)
```
"""
mutable struct ViscosityUpdateCallback{Sensor}
    const sensor::Sensor
    const interval::Int
    n_updates::Int
end

function ViscosityUpdateCallback(sensor::PPSensor; interval::Integer = 1)
    affect! = ViscosityUpdateCallback{typeof(sensor)}(sensor, Int(interval), 0)
    condition = (u, t, integrator) -> interval > 0 &&
        integrator.stats.naccept % interval == 0
    return DiscreteCallback(condition, affect!,
                            save_positions = (false, false),
                            initialize = initialize_viscosity_update!)
end

function initialize_viscosity_update!(cb::DiscreteCallback{Condition, Affect!}, u_ode, t,
                                      integrator) where {Condition,
                                                         Affect! <:
                                                         ViscosityUpdateCallback}
    cb.affect!(integrator)
    return nothing
end

function (cb::ViscosityUpdateCallback)(integrator)
    semi = integrator.p
    update_viscosity!(semi, cb.sensor, integrator.u)
    cb.n_updates += 1

    # avoid re-evaluating possible FSAL stages
    derivative_discontinuity!(integrator, false)
    return nothing
end

function Base.show(io::IO,
                   cb::DiscreteCallback{<:Any, <:ViscosityUpdateCallback})
    @nospecialize cb
    print(io, "ViscosityUpdateCallback(interval=", cb.affect!.interval, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:ViscosityUpdateCallback})
    @nospecialize cb
    if get(io, :compact, false)
        show(io, cb)
    else
        summary_box(io, "ViscosityUpdateCallback",
                    ["interval" => cb.affect!.interval,
                     "sensor" => cb.affect!.sensor])
    end
    return nothing
end
