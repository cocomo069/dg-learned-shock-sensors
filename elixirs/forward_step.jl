# =============================================================================
# Benchmark: Mach 3 forward-facing step (2D, P4estMesh)
#
# DERIVED FROM: Trixi.jl/examples/p4est_2d_dgsem/elixir_euler_forward_step_amr.jl
#
# IC, the outflow boundary condition, the boundary-name mapping, the Abaqus mesh
# URL and t_final = 4.0 are VERBATIM from that elixir.
#
# GEOMETRY FORCES P4estMesh: the wind tunnel has a step cut out of it, which a
# `TreeMesh` box cannot represent.  This is escape hatch of the fixed baseline.
#
# DEVIATIONS:
#   * AMR stripped: `IndicatorLoehner` + `ControllerThreeLevel` + `AMRCallback`
#     are dropped.  Mesh resolution comes from the uniform
#     `initial_refinement_level` keyword of `P4estMesh{2}(meshfile; ...)`
#     (verified at Trixi.jl/src/meshes/p4est_mesh.jl:430).  The stock
#     elixir adapts between levels 0 and 5.
#   * stock surface flux `FluxLaxFriedrichs(max_abs_speed_naive)` replaced by the
#     fixed entropy-stable flux pair (the stock volume flux is already flux_ranocha).
#   * the stock elixir hard-wires the Zhang-Shu positivity limiter; here it is
#     opt-in via `config.extra["positivity"] = true` -- the study runs
#     explicitly wants "forward-facing step with and without positivity limiting".
#   * stock runs SSPRK43 error-adaptively with `maxiters = 999999` and no
#     StepsizeCallback; the fixed baseline fixes the CFL policy, so `config.cfl` drives a
#     `StepsizeCallback` instead.  `run_elixir(...; maxiters = ...)` covers the
#     step budget.
#
# The corner singularity at the step is the robustness test: this and the double
# Mach reflection are the two most expensive cases (hours each), and both
# are PHASE-5-ONLY (see elixirs/README.md).
# =============================================================================

"""
    initial_condition_mach3_flow(x, t, equations::CompressibleEulerEquations2D)

Compressible Euler setup for a Mach 3 wind tunnel flow with a forward facing
step.  Results in strong shock interactions as well as Kelvin-Helmholtz
instabilities at later times.  See Section IV b of the Woodward and Colella paper below for details.

- Paul Woodward and Phillip Colella (1984)
  The Numerical Simulation of Two-Dimensional Fluid Flows with Strong Shocks.
  [DOI: 10.1016/0021-9991(84)90142-6](https://doi.org/10.1016/0021-9991(84)90142-6)

Copied verbatim from
Trixi.jl/examples/p4est_2d_dgsem/elixir_euler_forward_step_amr.jl.
"""
@inline function initial_condition_mach3_flow(x, t,
                                              equations::CompressibleEulerEquations2D)
    # set the freestream flow parameters
    rho_freestream = 1.4
    v1 = 3.0
    v2 = 0.0
    p_freestream = 1.0

    prim = SVector(rho_freestream, v1, v2, p_freestream)
    return prim2cons(prim, equations)
end

const boundary_condition_ffs_inflow = BoundaryConditionDirichlet(initial_condition_mach3_flow)

# Supersonic outflow boundary condition: the boundary flux is computed entirely
# from the internal solution state.  Verbatim from the stock elixir (the long
# commented-out subsonic branch is omitted).
@inline function boundary_condition_ffs_outflow(u_inner,
                                                normal_direction::AbstractVector, x, t,
                                                surface_flux_function,
                                                equations::CompressibleEulerEquations2D)
    # NOTE: Only for the supersonic outflow is this strategy valid
    # Calculate the boundary flux entirely from the internal solution state
    return Trixi.flux(u_inner, normal_direction, equations)
end

const FFS_MESH_URL = "https://gist.githubusercontent.com/andrewwinters5000/b346ee6aa5446687f128eab8b37d52a7/raw/cd1e1d43bebd8d2631a07caec45585ec8456ca4c/abaqus_forward_step.inp"

"""
    setup_forward_step(config::MethodConfig)

`config.initial_refinement_or_cells` is the UNIFORM `initial_refinement_level`
applied on top of the Abaqus base mesh.  the study matrix uses degrees 3, 5
over 2 levels.
"""
function setup_forward_step(config::MethodConfig)
    equations = CompressibleEulerEquations2D(GAMMA)

    initial_condition = initial_condition_mach3_flow

    # Boundary names come from the HOHQMesh-generated Abaqus file.
    boundary_conditions = (; Bottom = boundary_condition_slip_wall,
                           Step_Front = boundary_condition_slip_wall,
                           Step_Top = boundary_condition_slip_wall,
                           Top = boundary_condition_slip_wall,
                           Right = boundary_condition_ffs_outflow,
                           Left = boundary_condition_ffs_inflow)

    mesh_dir = joinpath(@__DIR__, "meshes")
    mkpath(mesh_dir)
    mesh_file = Trixi.download(FFS_MESH_URL,
                               joinpath(mesh_dir, "abaqus_forward_step.inp"))

    mesh = P4estMesh{2}(mesh_file;
                        initial_refinement_level = config.initial_refinement_or_cells)

    return (; equations = equations,
            mesh = mesh,
            initial_condition = initial_condition,
            boundary_conditions = boundary_conditions,
            boundary_conditions_parabolic = nothing,
            tspan = (0.0, 4.0),
            source_terms = nothing)
end

register_benchmark!(:forward_step, setup_forward_step)
