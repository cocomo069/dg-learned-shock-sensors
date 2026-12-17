# =============================================================================
# Benchmark: double Mach reflection (2D, P4estMesh)
#
# DERIVED FROM: Trixi.jl/examples/p4est_2d_dgsem/elixir_euler_double_mach_amr.jl
#
# IC, all three boundary condition functions, the boundary-name mapping, the
# Abaqus mesh URL and t_final = 0.2 are VERBATIM from that elixir.
#
# GEOMETRY FORCES P4estMesh: the bottom boundary is a *mixed* condition
# (Dirichlet for x < 1/6, slip wall for x >= 1/6), which needs named boundaries;
# TreeMesh cannot express it.  This is escape hatch of the fixed baseline ("TreeMesh unless
# geometry forces P4estMesh").
#
# DEVIATIONS:
#   * AMR stripped: `IndicatorLoehner` + `ControllerThreeLevel` + `AMRCallback`
#     are dropped.  Mesh resolution instead comes from the uniform
#     `initial_refinement_level` keyword of the `P4estMesh{2}(meshfile; ...)`
#     constructor (verified at Trixi.jl/src/meshes/p4est_mesh.jl:430).
#     Because the stock elixir refines to level 6 adaptively, a uniform run at
#     comparable resolution is expensive -- see README: DMR and forward step are
#     PHASE-5-ONLY cases.
#   * stock surface flux `FluxLaxFriedrichs(max_abs_speed_naive)` replaced by the
#     fixed entropy-stable flux pair (the stock volume flux is already flux_ranocha).
#   * the stock elixir hard-wires the Zhang-Shu positivity limiter; here it is
#     opt-in via `config.extra["positivity"] = true`, because this
#     case run with AND without the safety net ("so robustness measures the
#     capturing route rather than the safety net", see docs/methods.md).  In practice
#     the un-limited runs are expected to fail -- that failure IS data (see
#     see the robustness matrix in the README).
#   * stock runs SSPRK43 in error-adaptive mode with no StepsizeCallback; the fixed baseline
#     fixes the CFL policy, so `config.cfl` drives a `StepsizeCallback` instead.
#
# The mesh is downloaded on first use into elixirs/meshes/ (network access
# required once).  `Trixi.download` is internal, not exported
# (Trixi.jl/src/auxiliary/auxiliary.jl:347).
# =============================================================================

"""
    initial_condition_double_mach_reflection(x, t, equations::CompressibleEulerEquations2D)

Compressible Euler setup for a double Mach reflection problem.
Involves strong shock interactions as well as steady / unsteady flow structures.
Also exercises special boundary conditions along the bottom of the domain that is
a mixture of Dirichlet and slip wall.
See Section IV c of the Woodward and Colella paper below for details.

- Paul Woodward and Phillip Colella (1984)
  The Numerical Simulation of Two-Dimensional Fluid Flows with Strong Shocks.
  [DOI: 10.1016/0021-9991(84)90142-6](https://doi.org/10.1016/0021-9991(84)90142-6)

Copied verbatim from
Trixi.jl/examples/p4est_2d_dgsem/elixir_euler_double_mach_amr.jl.
"""
@inline function initial_condition_double_mach_reflection(x, t,
                                                          equations::CompressibleEulerEquations2D)
    if x[1] < 1 / 6 + (x[2] + 20 * t) / sqrt(3)
        phi = pi / 6
        sin_phi, cos_phi = sincos(phi)

        rho = 8.0
        v1 = 8.25 * cos_phi
        v2 = -8.25 * sin_phi
        p = 116.5
    else
        rho = 1.4
        v1 = 0.0
        v2 = 0.0
        p = 1.0
    end

    prim = SVector(rho, v1, v2, p)
    return prim2cons(prim, equations)
end

const boundary_condition_dmr_inflow = BoundaryConditionDirichlet(initial_condition_double_mach_reflection)

# Supersonic outflow boundary condition. Solution is taken entirely from the
# internal state.  Verbatim from the stock elixir.
@inline function boundary_condition_dmr_outflow(u_inner,
                                                normal_direction::AbstractVector, x, t,
                                                surface_flux_function,
                                                equations::CompressibleEulerEquations2D)
    # NOTE: Only for the supersonic outflow is this strategy valid
    # Calculate the boundary flux entirely from the internal solution state
    return flux(u_inner, normal_direction, equations)
end

# Special mixed boundary condition type for the :Bottom of the domain.
# It is Dirichlet when x < 1/6 and a slip wall when x >= 1/6.
# Verbatim from the stock elixir.
@inline function boundary_condition_dmr_mixed_dirichlet_wall(u_inner,
                                                             normal_direction::AbstractVector,
                                                             x, t, surface_flux_function,
                                                             equations::CompressibleEulerEquations2D)
    if x[1] < 1 / 6
        # From the BoundaryConditionDirichlet
        # get the external value of the solution
        u_boundary = initial_condition_double_mach_reflection(x, t, equations)
        # Calculate boundary flux
        flux_ = surface_flux_function(u_inner, u_boundary, normal_direction, equations)
    else # x[1] >= 1 / 6
        # Use the free slip wall BC otherwise
        flux_ = boundary_condition_slip_wall(u_inner, normal_direction, x, t,
                                             surface_flux_function, equations)
    end

    return flux_
end

const DMR_MESH_URL = "https://gist.githubusercontent.com/andrewwinters5000/a0806ef0d03cf5ea221af523167b6e32/raw/61ed0eb017eb432d996ed119a52fb041fe363e8c/abaqus_double_mach.inp"

"""
    setup_double_mach(config::MethodConfig)

`config.initial_refinement_or_cells` is the UNIFORM `initial_refinement_level`
applied on top of the Abaqus base mesh (the stock elixir instead adapts between
levels 0 and 6).  the study matrix uses degrees 3, 5 over 2 levels.
"""
function setup_double_mach(config::MethodConfig)
    equations = CompressibleEulerEquations2D(GAMMA)

    initial_condition = initial_condition_double_mach_reflection

    # Boundary names come from the HOHQMesh-generated Abaqus file.
    boundary_conditions = (; Bottom = boundary_condition_dmr_mixed_dirichlet_wall,
                           Top = boundary_condition_dmr_inflow,
                           Right = boundary_condition_dmr_outflow,
                           Left = boundary_condition_dmr_inflow)

    mesh_dir = joinpath(@__DIR__, "meshes")
    mkpath(mesh_dir)
    mesh_file = Trixi.download(DMR_MESH_URL,
                               joinpath(mesh_dir, "abaqus_double_mach.inp"))

    mesh = P4estMesh{2}(mesh_file;
                        initial_refinement_level = config.initial_refinement_or_cells)

    return (; equations = equations,
            mesh = mesh,
            initial_condition = initial_condition,
            boundary_conditions = boundary_conditions,
            boundary_conditions_parabolic = nothing,
            tspan = (0.0, 0.2),
            source_terms = nothing)
end

register_benchmark!(:double_mach, setup_double_mach)
