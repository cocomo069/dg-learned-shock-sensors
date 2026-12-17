"""
    LearnedShockCapturing

Learned shock sensors for entropy-stable DGSEM in [Trixi.jl](https://github.com/trixi-framework/Trixi.jl).

This package provides drop-in replacements for `Trixi.IndicatorHennemannGassner` inside
`Trixi.VolumeIntegralShockCapturingHG`, plus a Persson-Peraire artificial-viscosity route,
that all share Trixi's own blending / smoothing tail so that the *sensor* is the only
experimental variable (see docs/methods.md). Two diagnostic callbacks
([`EntropyAuditCallback`](@ref), [`AlphaRecorderCallback`](@ref)) record the semidiscrete
entropy balance and the per-element blending coefficient for the figures.

Public API:

* Indicators: [`IndicatorConstantAlpha`](@ref), [`IndicatorNeuralClassifier`](@ref),
  [`IndicatorNeuralRegressor`](@ref).
* MLP: [`MLP`](@ref), [`load_mlp`](@ref), [`save_mlp`](@ref).
* Viscosity route: [`PPSensor`](@ref), [`VariableLaplaceDiffusion1D`](@ref),
  [`VariableLaplaceDiffusion2D`](@ref), [`update_viscosity!`](@ref),
  [`ViscosityUpdateCallback`](@ref).
* Diagnostics: [`EntropyAuditCallback`](@ref), [`save_audit`](@ref),
  [`AlphaRecorderCallback`](@ref), [`save_alpha`](@ref).
* Features (frozen v1 contract, `docs/features.md`): [`compute_features!`](@ref),
  [`N_FEATURES`](@ref), [`FEATURE_CONFIG_HASH`](@ref).

Design rule (docs/architecture.md): **no Trixi internals are modified**; everything plugs
in through the public indicator / volume-integral / parabolic interfaces.
"""
module LearnedShockCapturing

using Trixi

# Trixi internals (and a handful of exported names, imported explicitly for clarity) that
# the package touches. Each was verified against the vendored source at
# `Trixi.jl` @ v0.17.4-DEV; the Trixi sources are the upstream tree at that version.
import Trixi: AbstractEquations, AbstractMesh, AbstractIndicator,
             AbstractVolumeIntegralShockCapturing, AbstractLaplaceDiffusion,
             LobattoLegendreBasis, DG, DGSEM, TreeMesh,
             SemidiscretizationHyperbolicParabolic, VolumeIntegralShockCapturingHG,
             GradientVariablesConservative, GradientVariablesEntropy,
             ParabolicFormulationLocalDG, DiscreteCallback,
             create_cache, apply_smoothing!, get_element_variables!, summary_box,
             multiply_scalar_dimensionwise!, get_node_vars, set_node_vars!, wrap_array,
             mesh_equations_solver_cache,
             nelements, nnodes, nvariables, eachelement, eachnode, eachinterface,
             eachvariable, max_abs_speeds,
             density_pressure, cons2cons, cons2entropy, entropy2cons, entropy,
             integrate, analyze, entropy_timederivative,
             varnames, gradient_variable_transformation, max_diffusivity, penalty, flux,
             calc_parabolic_fluxes!, apply_jacobian_entropy2cons,
             get_tmp_cache, derivative_discontinuity!,
             @threaded, @unpack

using StaticArrays: MVector, MArray
using JSON3
using HDF5: HDF5, h5open
using DelimitedFiles: writedlm

# --- includes, in dependency order ------------------------------------------------------
# features -> mlp -> indicators (need both), viscosity (standalone), then the two callbacks
# (alpha_recorder needs `indicator_alpha` from indicators.jl).
include("features.jl")
include("mlp.jl")
include("indicators.jl")
include("viscosity.jl")
include("entropy_callback.jl")
include("alpha_recorder.jl")

# --- public API -------------------------------------------------------------------------
# Frozen feature contract (docs/features.md)
export N_FEATURES, FEATURE_CONFIG_HASH, compute_features!, feature_names

# Multilayer perceptron (see docs/methods.md)
export MLP, load_mlp, save_mlp, MLPWorkspace, forward!, predict_scalar

# Indicators 
export IndicatorConstantAlpha, IndicatorNeuralClassifier, IndicatorNeuralRegressor,
       indicator_alpha

# Persson-Peraire viscosity route (docs/methods.md; the gradient-variable switch)
export PPSensor, calc_pp_viscosity!, VariableLaplaceDiffusion1D, VariableLaplaceDiffusion2D,
       update_viscosity!, ViscosityUpdateCallback

# Diagnostics (docs/architecture.md sections 1/6)
export EntropyAuditCallback, save_audit, AlphaRecorderCallback, save_alpha

end # module LearnedShockCapturing
