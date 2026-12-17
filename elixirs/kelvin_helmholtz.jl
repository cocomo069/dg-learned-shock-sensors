# =============================================================================
# Benchmark: Kelvin-Helmholtz instability (2D)
#
# DERIVED FROM:
#   Trixi.jl/examples/tree_2d_dgsem/elixir_euler_kelvin_helmholtz_instability.jl
#   (the subcell-limiting variant
#    .../elixir_euler_kelvin_helmholtz_instability_sc_subcell.jl carries the same
#    IC/domain and runs to t = 3.7 at cfl = 0.7)
#
# IC, domain [-1, 1]^2, periodic TreeMesh and t_final = 3.0 are VERBATIM.
#
# DEVIATIONS:
#   * the stock elixir deliberately detunes the indicator to
#     `alpha_max = 0.002, alpha_min = 0.0001` because full-strength blending
#     destroys the shear layer.  the fixed baseline fixes alpha_max = 0.5, alpha_min = 0.001
#     for EVERY method so the comparison is not confounded -- and the resulting
#     over-dissipation of the shear layer is precisely what the Kelvin-Helmholtz figure is
#     supposed to show ("underresolved shear, where over-triggering costs
#     accuracy").  We therefore keep the fixed baseline values.  The stock values are
#     reachable through `config.extra["alpha_max"] / ["alpha_min"]` as an
#     ablation.
#   * stock surface flux `FluxLaxFriedrichs(max_abs_speed_naive)` replaced by the
#     fixed entropy-stable flux pair (the stock volume flux is already flux_ranocha).
#   * stock integrator `CarpenterKennedy2N54` replaced by SSPRK43 (see docs/methods.md);
#     stock `cfl = 1.3` replaced by `config.cfl`.
#
# This case is also one of the two used for the entropy figure
# (figure 10: dS/dt versus time plus cumulative dissipation, Sedov and
# Kelvin-Helmholtz).
# =============================================================================

"""
    initial_condition_kelvin_helmholtz_instability(x, t, equations::CompressibleEulerEquations2D)

A version of the classical Kelvin-Helmholtz instability based on
- Andres M. Rueda-Ramirez, Gregor J. Gassner (2021)
  A Subcell Finite Volume Positivity-Preserving Limiter for DGSEM Discretizations
  of the Euler Equations
  [arXiv: 2102.06017](https://arxiv.org/abs/2102.06017)

Copied verbatim from
Trixi.jl/examples/tree_2d_dgsem/elixir_euler_kelvin_helmholtz_instability.jl.
"""
function initial_condition_kelvin_helmholtz_instability(x, t,
                                                        equations::CompressibleEulerEquations2D)
    # change discontinuity to tanh
    # typical resolution 128^2, 256^2
    # domain size is [-1,+1]^2
    RealT = eltype(x)
    slope = 15
    B = tanh(slope * x[2] + 7.5f0) - tanh(slope * x[2] - 7.5f0)
    rho = 0.5f0 + 0.75f0 * B
    v1 = 0.5f0 * (B - 1)
    v2 = convert(RealT, 0.1) * sinpi(2 * x[1])
    p = 1
    return prim2cons(SVector(rho, v1, v2, p), equations)
end

"""
    setup_kelvin_helmholtz(config::MethodConfig)

`config.initial_refinement_or_cells` is the `TreeMesh` `initial_refinement_level`
(4^L elements: level 5 -> 32x32, level 6 -> 64x64, level 7 -> 128x128).  Stock
level is 5; the IC comment recommends 128^2 or 256^2, i.e. levels 7 and 8.
the study matrix uses degrees 3, 5 over 2 levels.
"""
function setup_kelvin_helmholtz(config::MethodConfig)
    equations = CompressibleEulerEquations2D(GAMMA)

    initial_condition = initial_condition_kelvin_helmholtz_instability

    coordinates_min = (-1.0, -1.0)
    coordinates_max = (1.0, 1.0)
    mesh = TreeMesh(coordinates_min, coordinates_max,
                    initial_refinement_level = config.initial_refinement_or_cells,
                    periodicity = true)

    return (; equations = equations,
            mesh = mesh,
            initial_condition = initial_condition,
            boundary_conditions = boundary_condition_periodic,
            boundary_conditions_parabolic = nothing,
            tspan = (0.0, 3.0),
            source_terms = nothing)
end

register_benchmark!(:kelvin_helmholtz, setup_kelvin_helmholtz)
