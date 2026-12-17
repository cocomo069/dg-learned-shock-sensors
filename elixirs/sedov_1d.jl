# =============================================================================
# Benchmark: Sedov blast wave (1D)
#
# DERIVED FROM: Trixi.jl/examples/tree_1d_dgsem/elixir_euler_sedov_blast_wave.jl
# (identical IC also in .../elixir_euler_positivity.jl)
#
# IC, domain [-2, 2], periodic TreeMesh and t_final = 12.5 are VERBATIM.
#
# DEVIATIONS:
#   * AMR stripped (`IndicatorHennemannGassner` AMR indicator +
#     `ControllerThreeLevel` + `AMRCallback`) -- the geometry is a plain box, so
#     a uniform TreeMesh is all we need and AMR would confound the wall-clock and
#     alpha-fraction metrics across methods (see the metrics list in docs/methods.md).
#   * stock volume flux is `flux_chandrashekar` and stock surface flux is
#     `FluxLaxFriedrichs(max_abs_speed_naive)`; the fixed baseline fixes flux_ranocha +
#     Ranocha/LLF-dissipation.  (`flux_chandrashekar` is reachable through
#     `config.extra["volume_flux"]` for flux sensitivity run.)
#   * stock integrator is `CarpenterKennedy2N54`; the fixed baseline fixes SSPRK43.
#
# NOTE on r0: the stock comment says r0 = 0.21875 = 3.5 * smallest dx "for
# domain length = 4 and max-ref = 6", i.e. the blast radius is tuned to the
# level-6 mesh.  We keep the constant verbatim so the initial energy deposition
# is identical across the mesh sweep; at other refinement levels r0 therefore no
# longer equals 3.5 dx.  This is intentional (the IC must not change with the
# mesh) and is recorded here and in elixirs/README.md.
#
# This is the positivity stress test: run it with and without
# `config.extra["positivity"] = true`.
# =============================================================================

"""
    initial_condition_sedov_blast_wave_1d(x, t, equations::CompressibleEulerEquations1D)

The Sedov blast wave setup based on example 35.1.4 from Flash
- https://flash.rochester.edu/site/flashcode/user_support/flash4_ug_4p8.pdf

Copied verbatim from
Trixi.jl/examples/tree_1d_dgsem/elixir_euler_sedov_blast_wave.jl
(renamed to avoid clashing with the 2D variant in the same session).
"""
function initial_condition_sedov_blast_wave_1d(x, t,
                                               equations::CompressibleEulerEquations1D)
    # Set up polar coordinates
    RealT = eltype(x)
    inicenter = SVector(0)
    x_norm = x[1] - inicenter[1]
    r = abs(x_norm)

    # Setup based on example 35.1.4 in
    # https://flash.rochester.edu/site/flashcode/user_support/flash4_ug_4p8.pdf
    r0 = 0.21875f0 # = 3.5 * smallest dx (for domain length=4 and max-ref=6)
    E = 1
    p0_inner = 6 * (equations.gamma - 1) * E / (3 * convert(RealT, pi) * r0)
    p0_outer = convert(RealT, 1.0e-5) # = true Sedov setup

    # Calculate primitive variables
    rho = 1
    v1 = 0
    p = r > r0 ? p0_outer : p0_inner

    return prim2cons(SVector(rho, v1, p), equations)
end

"""
    setup_sedov_1d(config::MethodConfig)

`config.initial_refinement_or_cells` is the `TreeMesh` `initial_refinement_level`
(2^L elements).  Stock level is 6 (64 elements); the study matrix uses "3
levels", e.g. 6/7/8.
"""
function setup_sedov_1d(config::MethodConfig)
    equations = CompressibleEulerEquations1D(GAMMA)

    initial_condition = initial_condition_sedov_blast_wave_1d

    coordinates_min = (-2.0,)
    coordinates_max = (2.0,)
    mesh = TreeMesh(coordinates_min, coordinates_max,
                    initial_refinement_level = config.initial_refinement_or_cells,
                    periodicity = true)

    return (; equations = equations,
            mesh = mesh,
            initial_condition = initial_condition,
            boundary_conditions = boundary_condition_periodic,
            boundary_conditions_parabolic = nothing,
            tspan = (0.0, 12.5),
            source_terms = nothing)
end

register_benchmark!(:sedov_1d, setup_sedov_1d)
