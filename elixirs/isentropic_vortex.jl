# =============================================================================
# Benchmark: isentropic vortex (2D)
#
# DERIVED FROM: Trixi.jl/examples/tree_2d_dgsem/elixir_euler_vortex.jl
#
# IC, domain [-10, 10]^2, periodic TreeMesh and t_final = 20.0 are VERBATIM.
# t_final = 20.0 is exactly one advection period for v = (1, 1) on a 20-wide
# periodic box, so the exact solution at t_final equals the initial condition --
# which is what makes this the convergence-order and false-positive test.
#
# DEVIATIONS:
#   * the stock elixir uses a plain `DGSEM(polydeg, surface_flux)` with NO shock
#     capturing at all (it is a pure accuracy test).  Here the whole point is to
#     run every method M1..M6 on smooth flow and measure (a) that the observed
#     order is unchanged and (b) the false-positive rate, which must be zero.
#     The volume integral therefore comes from `build_solver` as usual.
#   * stock surface flux `FluxLaxFriedrichs(max_abs_speed_naive)` replaced by the
#     fixed entropy-stable flux pair.
#   * stock integrator `CarpenterKennedy2N54` replaced by SSPRK43 (see docs/methods.md).
#   * stock `cfl = 1.1`; the CFL now comes from `config.cfl` (the fixed baseline requires an
#     identical CFL policy across methods, so wall-clock is not confounded).
#
# For the convergence study, `AnalysisCallback` already reports L2/Linf errors
# against `initial_condition` (Trixi's default analysis errors); the harness
# reads them from the analysis output.
# =============================================================================

"""
    initial_condition_isentropic_vortex(x, t, equations::CompressibleEulerEquations2D)

The classical isentropic vortex test case of
- Chi-Wang Shu (1997)
  Essentially Non-Oscillatory and Weighted Essentially Non-Oscillatory
  Schemes for Hyperbolic Conservation Laws
  [NASA/CR-97-206253](https://ntrs.nasa.gov/citations/19980007543)

Copied verbatim from
Trixi.jl/examples/tree_2d_dgsem/elixir_euler_vortex.jl.
"""
function initial_condition_isentropic_vortex(x, t,
                                             equations::CompressibleEulerEquations2D)
    # needs appropriate mesh size, e.g. [-10,-10]x[10,10]
    # for error convergence: make sure that the end time is such that the vortex
    # is back at the initial state!!
    # for the current velocity and domain size: t_end should be a multiple of 20s
    # initial center of the vortex
    RealT = eltype(x)
    inicenter = SVector(0, 0)
    # size and strength of the vortex
    iniamplitude = 5
    # base flow
    rho = 1
    v1 = 1
    v2 = 1
    vel = SVector(v1, v2)
    p = convert(RealT, 25)
    rt = p / rho                  # ideal gas equation
    t_loc = 0
    cent = inicenter + vel * t_loc      # advection of center
    # ATTENTION: handle periodic BC, but only for v1 = v2 = 1.0 (!!!!)
    cent = x - cent # distance to center point
    # cross product with iniaxis = [0, 0, 1]
    cent = SVector(-cent[2], cent[1])
    r2 = cent[1]^2 + cent[2]^2
    du = iniamplitude / (2 * convert(RealT, pi)) * exp(0.5f0 * (1 - r2)) # vel. perturbation
    dtemp = -(equations.gamma - 1) / (2 * equations.gamma * rt) * du^2 # isentropic
    rho = rho * (1 + dtemp)^(1 / (equations.gamma - 1))
    vel = vel + du * cent
    v1, v2 = vel
    p = p * (1 + dtemp)^(equations.gamma / (equations.gamma - 1))
    prim = SVector(rho, v1, v2, p)
    return prim2cons(prim, equations)
end

"""
    setup_isentropic_vortex(config::MethodConfig)

`config.initial_refinement_or_cells` is the `TreeMesh` `initial_refinement_level`
(4^L elements: level 4 -> 16x16, level 5 -> 32x32, level 6 -> 64x64).  Stock
level is 4.  the study matrix uses degrees 3-7 over 3 levels.
"""
function setup_isentropic_vortex(config::MethodConfig)
    equations = CompressibleEulerEquations2D(GAMMA)

    initial_condition = initial_condition_isentropic_vortex

    coordinates_min = (-10.0, -10.0)
    coordinates_max = (10.0, 10.0)
    mesh = TreeMesh(coordinates_min, coordinates_max,
                    initial_refinement_level = config.initial_refinement_or_cells,
                    periodicity = true)

    return (; equations = equations,
            mesh = mesh,
            initial_condition = initial_condition,
            boundary_conditions = boundary_condition_periodic,
            boundary_conditions_parabolic = nothing,
            tspan = (0.0, 20.0),
            source_terms = nothing)
end

register_benchmark!(:isentropic_vortex, setup_isentropic_vortex)
