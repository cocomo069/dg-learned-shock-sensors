# =============================================================================
# Benchmark: 2D Riemann problem, configuration 3 (four-quadrant)
# ("2D Riemann (config 12 or 3)")
#
# DERIVED FROM (structure, BC style, node-nudging trick, domain, mesh):
#   Trixi.jl/examples/tree_2d_dgsem/elixir_euler_riemannproblem_quadrants_amr.jl
#
# DEVIATION -- the quadrant states:
# Trixi ships a four-quadrant Riemann elixir, but its states
#   Q1 (0.5313, 0, 0, 0.4) | Q2 (1, 0.7276, 0, 1) | Q3 (0.8, 0, 0, 1) |
#   Q4 (1, 0, 0.7276, 1)
# are *configuration 12* (two shocks + two contacts, entirely subsonic).  The
# either config 12 or config 3 would serve and we take config 3, the four-shock case
# that produces the mushroom-shaped jet along the diagonal -- it is the harder
# and more widely reproduced picture, and it is genuinely supersonic, which
# matters for the entropy audit.  There is no stock config-3 elixir, so the
# states below are transcribed from the literature:
#
#   - Carsten W. Schulz-Rinne (1993)
#     Classification of the Riemann Problem for Two-Dimensional Gas Dynamics
#     https://doi.org/10.1137/0524006
#   - Alexander Kurganov, Eitan Tadmor (2002)
#     Solution of two-dimensional Riemann problems for gas dynamics without
#     Riemann problem solvers.  Numer. Methods Partial Differential Eq. 18,
#     584-608.  https://doi.org/10.1002/num.10025   (Configuration 3)
#
# EXACT QUADRANT STATES (gamma = 1.4, jump lines x = 0.5 and y = 0.5,
# quadrants numbered counter-clockwise from the upper right):
#
#     Q2 (x<0.5, y>=0.5)          |  Q1 (x>=0.5, y>=0.5)
#     rho = 0.5323                |  rho = 1.5
#     u   = 1.206                 |  u   = 0.0
#     v   = 0.0                   |  v   = 0.0
#     p   = 0.3                   |  p   = 1.5
#     ----------------------------+----------------------------
#     Q3 (x<0.5, y<0.5)           |  Q4 (x>=0.5, y<0.5)
#     rho = 0.138                 |  rho = 0.5323
#     u   = 1.206                 |  u   = 0.0
#     v   = 1.206                 |  v   = 1.206
#     p   = 0.029                 |  p   = 0.3
#
# All four interfaces are forward shocks (J21-, J32-, J43-, J14- in
# Schulz-Rinne's notation).  Domain [0, 1]^2, t_final = 0.3 (Kurganov-Tadmor).
#
# DEVIATION -- boundary conditions:
# The stock config-12 elixir uses a bespoke `boundary_condition_subsonic`
# because config 12 is subsonic everywhere on the boundary.  Config 3 is not:
# in Q2/Q3 the normal velocity at x = 0 is u = 1.206 against a sound speed of
# ~0.888 (Q2) / ~0.542 (Q3), i.e. supersonic inflow, and the same holds for the
# y = 0 boundary in Q3/Q4.  The standard treatment in the config-3 literature is
# transmissive (zero-gradient) boundaries on all four sides; in Trixi that is
# exactly `boundary_condition_do_nothing`, whose docstring reads "Imposing no
# boundary condition just evaluates the flux at the inner state ... extending the
# domain beyond the boundary with the same solution state as in the interior"
# (Trixi.jl/src/basic_types.jl:118).  Set
# `config.extra["riemann_bc"] = :dirichlet` to hold the initial quadrant states
# at the boundary instead (valid only while the wave fan has not reached them).
#
# DEVIATION -- fluxes:
# The stock elixir comments "HLLC flux is strictly required for this problem".
# fixed baseline forbids a per-benchmark surface flux, so we use the fixed
# Ranocha + local-Lax-Friedrichs-dissipation pair.  This is a KNOWN RISK for
# verification: if the run fails, the fallback is to add
# `flux_hllc` as a documented, benchmark-wide exception (recorded in README).
#
# DEVIATION -- AMR stripped (see the other TreeMesh benchmarks).
#
# The specialized `Trixi.compute_coefficients!` below is copied verbatim from the
# stock elixir: it nudges the outer LGL nodes inward by one ulp so a jump sitting
# exactly on an element interface does not create a spurious steep gradient
# inside the neighbouring elements.  With jumps at x = y = 0.5 on a 2^L TreeMesh
# the jumps ALWAYS sit on interfaces, so this is load-bearing here.
# =============================================================================

"""
    initial_condition_riemann2d_cfg3(x_, t, equations::CompressibleEulerEquations2D)

Configuration 3 of the two-dimensional Riemann problem for gas dynamics
(Schulz-Rinne 1993; Kurganov and Tadmor 2002).  Four constant states separated
by the lines x = 0.5 and y = 0.5, each pairwise interface a forward shock.
See the header of this file for the tabulated states and the citations.
"""
function initial_condition_riemann2d_cfg3(x_, t, equations::CompressibleEulerEquations2D)
    x, y = x_[1], x_[2]

    if x >= 0.5 && y >= 0.5        # 1st quadrant (upper right)
        rho, v1, v2, p = (1.5, 0.0, 0.0, 1.5)
    elseif x < 0.5 && y >= 0.5     # 2nd quadrant (upper left)
        rho, v1, v2, p = (0.5323, 1.206, 0.0, 0.3)
    elseif x < 0.5 && y < 0.5      # 3rd quadrant (lower left)
        rho, v1, v2, p = (0.138, 1.206, 1.206, 0.029)
    else                           # 4th quadrant (lower right)
        rho, v1, v2, p = (0.5323, 0.0, 1.206, 0.3)
    end

    prim = SVector(rho, v1, v2, p)
    return prim2cons(prim, equations)
end

# Specialized function for computing coefficients of the discontinuous
# `initial_condition_riemann2d_cfg3`.  Copied verbatim (modulo the function name
# it dispatches on) from
# Trixi.jl/examples/tree_2d_dgsem/elixir_euler_riemannproblem_quadrants_amr.jl
#
# Shift the outer (i.e., +/-1 on the reference element) nodes passed to the
# `func` inwards by the smallest amount possible, i.e., [-1 + eps, +1 - eps].
# This avoids steep gradients in elements if a discontinuity is right at a cell
# boundary.
function Trixi.compute_coefficients!(backend::Nothing, u,
                                     func::typeof(initial_condition_riemann2d_cfg3), t,
                                     mesh::TreeMesh{2}, equations, dg::DG, cache)
    Trixi.@threaded for element in eachelement(dg, cache)
        for j in eachnode(dg), i in eachnode(dg)
            x_node = Trixi.get_node_coords(cache.elements.node_coordinates, equations, dg,
                                           i, j, element)
            if i == 1 # left boundary node
                x_node = SVector(nextfloat(x_node[1]), x_node[2])
            elseif i == nnodes(dg) # right boundary node
                x_node = SVector(prevfloat(x_node[1]), x_node[2])
            end
            if j == 1 # bottom boundary node
                x_node = SVector(x_node[1], nextfloat(x_node[2]))
            elseif j == nnodes(dg) # top boundary node
                x_node = SVector(x_node[1], prevfloat(x_node[2]))
            end

            u_node = func(x_node, t, equations)
            Trixi.set_node_vars!(u, u_node, equations, dg, i, j, element)
        end
    end
end

"""
    setup_riemann2d_cfg3(config::MethodConfig)

`config.initial_refinement_or_cells` is the `TreeMesh` `initial_refinement_level`
(4^L elements: level 6 -> 64x64, level 7 -> 128x128).  the study matrix uses
degrees 3, 5 over 2 levels.
"""
function setup_riemann2d_cfg3(config::MethodConfig)
    equations = CompressibleEulerEquations2D(GAMMA)

    initial_condition = initial_condition_riemann2d_cfg3

    coordinates_min = (0.0, 0.0)
    coordinates_max = (1.0, 1.0)
    mesh = TreeMesh(coordinates_min, coordinates_max,
                    initial_refinement_level = config.initial_refinement_or_cells,
                    periodicity = false)

    bc_kind = get(config.extra, "riemann_bc", :do_nothing)
    boundary_conditions = if bc_kind === :dirichlet
        BoundaryConditionDirichlet(initial_condition)
    else
        # Transmissive on all four sides.
        (; x_neg = boundary_condition_do_nothing,
         x_pos = boundary_condition_do_nothing,
         y_neg = boundary_condition_do_nothing,
         y_pos = boundary_condition_do_nothing)
    end

    return (; equations = equations,
            mesh = mesh,
            initial_condition = initial_condition,
            boundary_conditions = boundary_conditions,
            boundary_conditions_parabolic = nothing,
            tspan = (0.0, 0.3),
            source_terms = nothing)
end

register_benchmark!(:riemann2d_cfg3, setup_riemann2d_cfg3)
