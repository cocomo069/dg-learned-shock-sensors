# =============================================================================
# Benchmark: Shu-Osher shock/entropy-wave interaction (1D)
#
# DERIVED FROM: Trixi.jl/examples/tree_1d_dgsem/elixir_euler_shu_osher.jl
#
# IC, domain [-5, 5], non-periodic TreeMesh, `BoundaryConditionDirichlet` and
# t_final = 2.0 are VERBATIM from that elixir.
#
# DEVIATIONS from the stock elixir (all forced by the fixed baseline, which fixes the
# numerics across every experiment so the sensor is the only variable):
#   * stock uses `surface_flux = flux_hllc`; we use the entropy-stable
#     Ranocha + local-Lax-Friedrichs-dissipation pair.
#   * stock uses `VolumeIntegralShockCapturingRRG(basis, indicator; ...,
#     slope_limiter = monotonized_central)`; we use
#     `VolumeIntegralShockCapturingHG` (the Hennemann-Gassner blending the study
#     is about).
#   * stock uses `alpha_max = 1.0`; the fixed baseline fixes `alpha_max = 0.5`.
#   * stock uses error-based adaptive stepping with a `PIDController`; the fixed baseline
#     fixes SSPRK43 with a StepsizeCallback CFL policy.
# All of these live in elixirs/common.jl, not here.
#
# This is "the false-positive trap": the post-shock region is smooth but
# high-frequency, so an over-eager sensor visibly flattens the density trace.
# =============================================================================

"""
    initial_condition_shu_osher(x, t, equations::CompressibleEulerEquations1D)

Shu-Osher initial condition for the 1D compressible Euler equations,
example 8 from

- Chi-Wang Shu, Stanley Osher (1989)
  Efficient implementation of essentially non-oscillatory shock-capturing
  schemes, II.
  https://doi.org/10.1016/0021-9991(89)90222-2

Copied verbatim from
Trixi.jl/examples/tree_1d_dgsem/elixir_euler_shu_osher.jl.
"""
function initial_condition_shu_osher(x, t, equations::CompressibleEulerEquations1D)
    x0 = -4

    rho_left = 27 / 7
    v_left = 4 * sqrt(35) / 9
    p_left = 31 / 3

    v_right = 0.0
    p_right = 1.0

    rho = ifelse(x[1] > x0, 1 + 1 / 5 * sin(5 * x[1]), rho_left)
    v = ifelse(x[1] > x0, v_right, v_left)
    p = ifelse(x[1] > x0, p_right, p_left)

    return prim2cons(SVector(rho, v, p), equations)
end

"""
    setup_shu_osher(config::MethodConfig)

`config.initial_refinement_or_cells` is the `TreeMesh` `initial_refinement_level`
(2^L elements).  the study matrix uses 200/400/800 cells -> levels 8/9/10
(256/512/1024).  The stock elixir uses level 6.
"""
function setup_shu_osher(config::MethodConfig)
    equations = CompressibleEulerEquations1D(GAMMA)

    initial_condition = initial_condition_shu_osher

    coordinates_min = (-5.0,)
    coordinates_max = (5.0,)
    mesh = TreeMesh(coordinates_min, coordinates_max,
                    initial_refinement_level = config.initial_refinement_or_cells,
                    periodicity = false)

    boundary_conditions = BoundaryConditionDirichlet(initial_condition)

    return (; equations = equations,
            mesh = mesh,
            initial_condition = initial_condition,
            boundary_conditions = boundary_conditions,
            boundary_conditions_parabolic = nothing,
            tspan = (0.0, 2.0),
            source_terms = nothing)
end

register_benchmark!(:shu_osher, setup_shu_osher)
