# Shock-capturing indicators for `Trixi.VolumeIntegralShockCapturingHG`.
#
# All three types follow the `IndicatorHennemannGassner` pattern exactly
# (`Trixi.jl/src/solvers/dgsem/indicators.jl` and
#  `Trixi.jl/src/solvers/dgsem_tree/indicators_{1,2}d.jl`):
#   * a callable struct `<: Trixi.AbstractIndicator` holding a `cache`,
#   * a `Trixi.create_cache` method allocating that cache,
#   * a call operator that resizes `alpha`, loops elements with `Trixi.@threaded`, and
#     finishes with the *identical* alpha_min zeroing / alpha_max clip / neighbour
#     smoothing tail (`Trixi.apply_smoothing!`).
#
# Sharing the tail with the classical indicator is a design requirement:
# the sensor must be the only experimental variable.

"""
    AbstractLearnedIndicator <: Trixi.AbstractIndicator

Supertype of the neural indicators in this package. Exists so that the shared post-
processing tail, `show` methods and `get_element_variables!` can be written once.
"""
abstract type AbstractLearnedIndicator <: AbstractIndicator end

"""
    indicator_alpha(indicator)

Return the per-element blending coefficient vector of `indicator`. Robust accessor used by
[`AlphaRecorderCallback`](@ref) instead of reaching into `indicator.cache.alpha` directly.
"""
indicator_alpha(indicator::AbstractIndicator) = indicator.cache.alpha

# Shared HG post-processing tail (see docs/methods.md). Kept byte-for-byte equivalent
# to `calc_indicator_hennemann_gassner!` in `Trixi.jl/src/solvers/dgsem_tree/
# indicators_1d.jl`.
@inline function finalize_alpha(alpha_element, alpha_min, alpha_max)
    # Take care of the case close to pure DG
    if alpha_element < alpha_min
        alpha_element = zero(alpha_element)
    end

    # Take care of the case close to pure FV
    if alpha_element > 1 - alpha_min
        alpha_element = one(alpha_element)
    end

    # Clip the maximum amount of FV allowed
    return min(alpha_max, alpha_element)
end

# =======================================================================================
# 1. IndicatorConstantAlpha -- the de-risk gate
# =======================================================================================

"""
    IndicatorConstantAlpha(equations::AbstractEquations, basis; alpha = 0.1)

Trivial indicator that assigns the same blending coefficient `alpha` to every element.

Its only purpose is the go/no-go smoke test: it proves that a
*custom* `Trixi.AbstractIndicator` can be plugged into
`Trixi.VolumeIntegralShockCapturingHG` and that the resulting semidiscretization runs.
Because the Hennemann-Gassner blending

```
R_e = (1 - alpha_e) R_e^DG + alpha_e R_e^FV,   alpha_e in [0, 1]
``` is a convex combination of two operators that each satisfy the entropy
inequality, a constant `alpha` is entropy stable for any value in `[0, 1]`.
"""
struct IndicatorConstantAlpha{RealT <: Real, Cache} <: AbstractIndicator
    alpha_constant::RealT
    cache::Cache
end

function IndicatorConstantAlpha(equations::AbstractEquations, basis; alpha = 0.1)
    cache = create_cache(IndicatorConstantAlpha, equations, basis)
    return IndicatorConstantAlpha{typeof(alpha), typeof(cache)}(alpha, cache)
end

function Trixi.create_cache(::Type{IndicatorConstantAlpha},
                            equations::AbstractEquations,
                            basis::LobattoLegendreBasis)
    uEltype = real(basis)
    alpha = Vector{uEltype}()
    alpha_tmp = similar(alpha)
    return (; alpha, alpha_tmp)
end

function Base.show(io::IO, indicator::IndicatorConstantAlpha)
    @nospecialize indicator
    print(io, "IndicatorConstantAlpha(alpha=", indicator.alpha_constant, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", indicator::IndicatorConstantAlpha)
    @nospecialize indicator
    if get(io, :compact, false)
        show(io, indicator)
    else
        summary_box(io, "IndicatorConstantAlpha",
                    ["constant alpha" => indicator.alpha_constant])
    end
    return nothing
end

function (indicator::IndicatorConstantAlpha)(u::AbstractArray, mesh, equations,
                                             dg::DGSEM, cache; kwargs...)
    @unpack alpha = indicator.cache
    resize!(alpha, nelements(dg, cache))
    fill!(alpha, convert(eltype(alpha), indicator.alpha_constant))
    return alpha
end

function Trixi.get_element_variables!(element_variables,
                                      indicator::IndicatorConstantAlpha,
                                      ::AbstractVolumeIntegralShockCapturing)
    element_variables[:indicator_shock_capturing] = indicator.cache.alpha
    return nothing
end

# =======================================================================================
# 2 & 3. Learned indicators
# =======================================================================================

"""
    IndicatorNeuralClassifier(equations::AbstractEquations, basis;
                              model::MLP,
                              alpha_max = 0.5,
                              alpha_min = 0.001,
                              alpha_smooth = true,
                              variable = Trixi.density_pressure)

Model A: an MLP classifier consuming the frozen v1 feature vector
(`docs/features.md`, [`compute_features!`](@ref)) and emitting a troubled-cell probability
`p_e in [0, 1]`. Deployment (see docs/methods.md):

```
alpha_e = alpha_max * p_e
```

followed by the *same* alpha_min zeroing, alpha_max clip and `Trixi.apply_smoothing!`
neighbour diffusion as `IndicatorHennemannGassner`, so that the comparison isolates the
sensor rather than the post-processing.

`model` must have been exported with a matching `feature_config_hash`
([`load_mlp`](@ref) enforces this) and must have a single output with a `sigmoid` head.
"""
struct IndicatorNeuralClassifier{RealT <: Real, Model, Cache} <: AbstractLearnedIndicator
    alpha_max::RealT
    alpha_min::RealT
    alpha_smooth::Bool
    model::Model
    cache::Cache
end

"""
    IndicatorNeuralRegressor(equations::AbstractEquations, basis;
                             model::MLP,
                             alpha_max = 0.5,
                             alpha_min = 0.001,
                             alpha_smooth = true,
                             variable = Trixi.density_pressure)

Model B: an MLP regressor trained (MSE + sparsity penalty) against the
recorded raw Hennemann-Gassner `alpha`. Deployment (see docs/methods.md):

```
alpha_e = min(alpha_max, clamp(alpha_hat_e, 0, 1))
```

followed by the same alpha_min zeroing and `Trixi.apply_smoothing!` tail as
`IndicatorHennemannGassner`.
"""
struct IndicatorNeuralRegressor{RealT <: Real, Model, Cache} <: AbstractLearnedIndicator
    alpha_max::RealT
    alpha_min::RealT
    alpha_smooth::Bool
    model::Model
    cache::Cache
end

for IndicatorType in (:IndicatorNeuralClassifier, :IndicatorNeuralRegressor)
    @eval begin
        function $(IndicatorType)(equations::AbstractEquations, basis;
                                  model::MLP,
                                  alpha_max = 0.5,
                                  alpha_min = 0.001,
                                  alpha_smooth = true,
                                  variable = density_pressure)
            alpha_max, alpha_min = promote(alpha_max, alpha_min)
            if model.n_features != N_FEATURES
                throw(ArgumentError(string($(QuoteNode(IndicatorType))) *
                                    ": the model expects $(model.n_features) inputs but " *
                                    "N_FEATURES = $(N_FEATURES)"))
            end
            if n_output(model) != 1
                throw(ArgumentError(string($(QuoteNode(IndicatorType))) *
                                    ": the model must have exactly one output, got " *
                                    "$(n_output(model))"))
            end
            cache = create_cache($(IndicatorType), equations, basis, model;
                                 variable = variable)
            return $(IndicatorType){typeof(alpha_max), typeof(model), typeof(cache)}(alpha_max,
                                                                                     alpha_min,
                                                                                     alpha_smooth,
                                                                                     model,
                                                                                     cache)
        end

        # `Trixi.create_cache(typ, equations, basis)` (the signature used by Trixi's AMR
        # path) cannot work for the learned indicators because the MLP workspaces depend
        # on the network. Fail loudly rather than silently allocating a broken cache.
        function Trixi.create_cache(::Type{$(IndicatorType)},
                                    equations::AbstractEquations,
                                    basis::LobattoLegendreBasis)
            throw(ArgumentError(string($(QuoteNode(IndicatorType))) *
                                " needs its `model` to size the MLP workspaces; " *
                                "construct it via `" *
                                string($(QuoteNode(IndicatorType))) *
                                "(equations, basis; model = load_mlp(path))`. " *
                                "Using a learned indicator as an AMR indicator is not " *
                                "supported."))
        end

        function Base.show(io::IO, indicator::$(IndicatorType))
            @nospecialize indicator
            print(io, string($(QuoteNode(IndicatorType))), "(")
            print(io, indicator.model)
            print(io, ", alpha_max=", indicator.alpha_max)
            print(io, ", alpha_min=", indicator.alpha_min)
            print(io, ", alpha_smooth=", indicator.alpha_smooth)
            print(io, ")")
            return nothing
        end

        function Base.show(io::IO, ::MIME"text/plain", indicator::$(IndicatorType))
            @nospecialize indicator
            if get(io, :compact, false)
                show(io, indicator)
            else
                setup = [
                    "network" => indicator.model,
                    "feature config" => indicator.model.feature_config_hash,
                    "max alpha" => indicator.alpha_max,
                    "min alpha" => indicator.alpha_min,
                    "smooth alpha" => (indicator.alpha_smooth ? "yes" : "no")
                ]
                summary_box(io, string($(QuoteNode(IndicatorType))), setup)
            end
            return nothing
        end

        function Trixi.get_element_variables!(element_variables,
                                              indicator::$(IndicatorType),
                                              ::AbstractVolumeIntegralShockCapturing)
            element_variables[:indicator_shock_capturing] = indicator.cache.alpha
            return nothing
        end
    end
end

"""
    Trixi.create_cache(::Type{<:AbstractLearnedIndicator}, equations, basis, model::MLP;
                       variable = Trixi.density_pressure)

Allocate the learned-indicator cache: `alpha` / `alpha_tmp` (exactly as
`IndicatorHennemannGassner`), one feature buffer and one [`MLPWorkspace`](@ref) per
thread, and the shared [`FeatureCache`](@ref).
"""
function Trixi.create_cache(::Type{<:AbstractLearnedIndicator},
                            equations::AbstractEquations,
                            basis::LobattoLegendreBasis,
                            model::MLP;
                            variable = density_pressure)
    uEltype = real(basis)
    alpha = Vector{uEltype}()
    alpha_tmp = similar(alpha)

    features_threaded = [zeros(uEltype, N_FEATURES) for _ in 1:Threads.maxthreadid()]
    mlp_work_threaded = [MLPWorkspace(model) for _ in 1:Threads.maxthreadid()]
    feature_cache = FeatureCache(equations, basis; variable = variable)

    return (; alpha, alpha_tmp, features_threaded, mlp_work_threaded, feature_cache)
end

# ---------------------------------------------------------------------------------------
# Call operators. One method per indicator, dimension handled by the per-element kernel
# (function barrier, exactly like `calc_indicator_hennemann_gassner!`), so that no closure
# is passed to Polyester's `@batch`.
# ---------------------------------------------------------------------------------------

function (indicator::IndicatorNeuralClassifier)(u::AbstractArray, mesh, equations,
                                                dg::DGSEM, cache; kwargs...)
    return calc_learned_alpha!(indicator, u, mesh, equations, dg, cache)
end

function (indicator::IndicatorNeuralRegressor)(u::AbstractArray, mesh, equations,
                                               dg::DGSEM, cache; kwargs...)
    return calc_learned_alpha!(indicator, u, mesh, equations, dg, cache)
end

function calc_learned_alpha!(indicator::AbstractLearnedIndicator, u, mesh, equations,
                             dg::DGSEM, cache)
    @unpack alpha_smooth = indicator
    @unpack alpha, alpha_tmp, feature_cache = indicator.cache

    resize!(alpha, nelements(dg, cache))
    if alpha_smooth
        resize!(alpha_tmp, nelements(dg, cache))
    end

    # Serial prepass: face-neighbour map and the per-element reductions of q(u) that
    # features f4..f9 need (`docs/features.md`).
    update_feature_cache!(feature_cache, u, mesh, equations, dg, cache)

    @threaded for element in eachelement(dg, cache)
        # Function barrier: unpack inside to avoid passing closures to Polyester's
        # `@batch`, mirroring the comment in Trixi's `indicators_1d.jl`.
        calc_indicator_learned!(indicator, u, element, mesh, equations, dg, cache)
    end

    if alpha_smooth
        apply_smoothing!(mesh, alpha, alpha_tmp, dg, cache)
    end

    return alpha
end

@inline function calc_indicator_learned!(indicator::IndicatorNeuralClassifier, u, element,
                                         mesh, equations, dg, cache)
    @unpack alpha_max, alpha_min, model = indicator
    @unpack alpha, features_threaded, mlp_work_threaded, feature_cache = indicator.cache

    f = features_threaded[Threads.threadid()]
    work = mlp_work_threaded[Threads.threadid()]

    compute_features!(f, u, element, mesh, equations, dg, cache, feature_cache)
    p_e = predict_scalar(model, f, work)

    # continuous mapping, no thresholding.
    alpha_element = alpha_max * p_e

    alpha[element] = finalize_alpha(alpha_element, alpha_min, alpha_max)
    return nothing
end

@inline function calc_indicator_learned!(indicator::IndicatorNeuralRegressor, u, element,
                                         mesh, equations, dg, cache)
    @unpack alpha_max, alpha_min, model = indicator
    @unpack alpha, features_threaded, mlp_work_threaded, feature_cache = indicator.cache

    f = features_threaded[Threads.threadid()]
    work = mlp_work_threaded[Threads.threadid()]

    compute_features!(f, u, element, mesh, equations, dg, cache, feature_cache)
    alpha_hat = predict_scalar(model, f, work)

    # alpha_e = min(alpha_max, clamp(alpha_hat, 0, 1))
    alpha_element = clamp(alpha_hat, zero(alpha_hat), one(alpha_hat))

    alpha[element] = finalize_alpha(alpha_element, alpha_min, alpha_max)
    return nothing
end
