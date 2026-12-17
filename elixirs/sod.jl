# =============================================================================
# Benchmark: Sod shock tube (1D)
#
# DERIVED FROM: Trixi.jl/examples/tree_1d_dgsem/elixir_euler_modified_sod.jl
#
# DEVIATION: Trixi v0.17.4-DEV ships no *classical* Sod elixir, only the
# *modified* Sod of Toro section 6.4 (left state u = 0.75, jump at x = 0.3).
# The study uses the classical Sod shock tube because it is the case with the
# published exact reference (Toro, Riemann Solvers and Numerical Methods for
# Fluid Dynamics, 3rd ed., Table 4.1, test 1) and the one our C++ exact Riemann
# solver (reference/cpp, the independent-reference rule) validates against.  We therefore keep the
# stock elixir's domain [0, 1], its `TreeMesh(...; periodicity = false)` and its
# Dirichlet-style boundary treatment, and replace only the two states:
#
#     (rho, u, p)_L = (1.000, 0.0, 1.0)   for x < 0.5
#     (rho, u, p)_R = (0.125, 0.0, 0.1)   for x > 0.5
#     t_final = 0.2
#
# Both boundaries carry `BoundaryConditionDirichlet(initial_condition)`: at
# t = 0.2 neither the head of the rarefaction (x ~ 0.26) nor the shock
# (x ~ 0.85) has reached x = 0 or x = 1, so the boundary states are still the
# constant initial states and the condition is exact.  (The stock modified-Sod
# elixir needs `boundary_condition_do_nothing` on x_pos only because its left
# state is a *sonic* rarefaction that travels further.)
#
# The 1D Euler equations, `prim2cons` and the `TreeMesh` call are otherwise
# verbatim.
# =============================================================================

"""
    initial_condition_sod(x, t, equations::CompressibleEulerEquations1D)

Classical Sod shock tube (Toro 2009, test 1 of Table 4.1): a right-moving shock,
a right-moving contact and a left-moving rarefaction.
"""
function initial_condition_sod(x, t, equations::CompressibleEulerEquations1D)
    RealT = eltype(x)
    if x[1] < RealT(0.5)
        return prim2cons(SVector(one(RealT), zero(RealT), one(RealT)), equations)
    else
        return prim2cons(SVector(RealT(0.125), zero(RealT), RealT(0.1)), equations)
    end
end

"""
    setup_sod(config::MethodConfig)

`config.initial_refinement_or_cells` is the `TreeMesh` `initial_refinement_level`
(2^L elements).  the study matrix uses 100/200/400 cells -> levels 7/8/9
(128/256/512).
"""
function setup_sod(config::MethodConfig)
    equations = CompressibleEulerEquations1D(GAMMA)

    initial_condition = initial_condition_sod

    coordinates_min = (0.0,)
    coordinates_max = (1.0,)
    mesh = TreeMesh(coordinates_min, coordinates_max,
                    initial_refinement_level = config.initial_refinement_or_cells,
                    periodicity = false)

    boundary_conditions = BoundaryConditionDirichlet(initial_condition)

    return (; equations = equations,
            mesh = mesh,
            initial_condition = initial_condition,
            boundary_conditions = boundary_conditions,
            boundary_conditions_parabolic = nothing,
            tspan = (0.0, 0.2),
            source_terms = nothing)
end

register_benchmark!(:sod, setup_sod)
