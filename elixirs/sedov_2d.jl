# =============================================================================
# Benchmark: Sedov blast wave (2D)
#
# DERIVED FROM:
#   IC / domain / periodicity:
#     Trixi.jl/examples/tree_2d_dgsem/elixir_euler_sedov_blast_wave.jl
#   final time / refinement level (uniform-mesh variant):
#     Trixi.jl/examples/tree_2d_dgsem/elixir_euler_sedov_blast_wave_sc_subcell.jl
#
# The two stock elixirs carry byte-identical initial conditions and the same
# [-2, 2]^2 periodic TreeMesh.  They differ in what we take from each:
#   * the AMR elixir runs to t = 12.5 on an ADAPTIVE level-4..6 mesh;
#   * the subcell elixir runs to t = 3.0 on a UNIFORM level-5 mesh.
# Since we strip AMR (see below) the uniform-mesh elixir is the correct stock
# analogue, so the default final time here is 3.0.  Override with
# `config.tspan = (0.0, 12.5)` to reproduce the AMR elixir's horizon.
#
# DEVIATIONS:
#   * AMR stripped: `IndicatorHennemannGassner` AMR indicator,
#     `ControllerThreeLevel` and `AMRCallback` are dropped.  A uniform TreeMesh
#     keeps DOF count, wall-clock and flagged-element fraction comparable across
#     the six methods (see the metrics list in docs/methods.md).
#   * stock volume flux `flux_chandrashekar` and surface flux
#     `FluxLaxFriedrichs(max_abs_speed_naive)` replaced by fixed flux pair.
#   * stock integrator `CarpenterKennedy2N54` replaced by SSPRK43 (see docs/methods.md).
#
# NOTE on r0: as in the 1D case the stock r0 = 0.21875 is tuned to a level-6
# mesh; we keep it constant across the mesh sweep on purpose so the IC does not
# change with resolution.
#
# This is the 2D positivity stress test and one of the two cases
# run with AND without `config.extra["positivity"] = true`.
# =============================================================================

"""
    initial_condition_sedov_blast_wave_2d(x, t, equations::CompressibleEulerEquations2D)

The Sedov blast wave setup based on example 35.1.4 from Flash
- https://flash.rochester.edu/site/flashcode/user_support/flash4_ug_4p8.pdf

Copied verbatim from
Trixi.jl/examples/tree_2d_dgsem/elixir_euler_sedov_blast_wave.jl
(renamed to avoid clashing with the 1D variant in the same session).
"""
function initial_condition_sedov_blast_wave_2d(x, t,
                                               equations::CompressibleEulerEquations2D)
    # Set up polar coordinates
    RealT = eltype(x)
    inicenter = SVector(0, 0)
    x_norm = x[1] - inicenter[1]
    y_norm = x[2] - inicenter[2]
    r = sqrt(x_norm^2 + y_norm^2)

    # Setup based on example 35.1.4 in
    # https://flash.rochester.edu/site/flashcode/user_support/flash4_ug_4p8.pdf
    r0 = 0.21875f0 # = 3.5 * smallest dx (for domain length=4 and max-ref=6)
    E = 1
    p0_inner = 3 * (equations.gamma - 1) * E / (3 * convert(RealT, pi) * r0^2)
    p0_outer = convert(RealT, 1.0e-5) # = true Sedov setup

    # Calculate primitive variables
    rho = 1
    v1 = 0
    v2 = 0
    p = r > r0 ? p0_outer : p0_inner

    return prim2cons(SVector(rho, v1, v2, p), equations)
end

"""
    setup_sedov_2d(config::MethodConfig)

`config.initial_refinement_or_cells` is the `TreeMesh` `initial_refinement_level`
(4^L elements: level 5 -> 32x32, level 6 -> 64x64, level 7 -> 128x128).
the study matrix uses "3 levels", e.g. 4/5/6.
"""
function setup_sedov_2d(config::MethodConfig)
    equations = CompressibleEulerEquations2D(GAMMA)

    initial_condition = initial_condition_sedov_blast_wave_2d

    coordinates_min = (-2.0, -2.0)
    coordinates_max = (2.0, 2.0)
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

register_benchmark!(:sedov_2d, setup_sedov_2d)
