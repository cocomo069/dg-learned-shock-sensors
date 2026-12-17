# Per-element feature extraction for the learned shock indicators.
#
# This file is the SINGLE SOURCE OF TRUTH for the learned-indicator input vector and
# implements `docs/features.md` (frozen contract v1) exactly. It is used identically by
#   * the live indicators in `src/indicators.jl`, and
#   * the offline data generator in `data/generate_ensemble.jl`.
#
# Reference: docs/methods.md
# ("Learned indicator: inputs, outputs, loss"); the modal machinery mirrors
# `IndicatorHennemannGassner` as implemented in
# `Trixi.jl/src/solvers/dgsem_tree/indicators_1d.jl` / `indicators_2d.jl`.

"""
    N_FEATURES

Length of the frozen v1 feature vector (`docs/features.md`): 10, identical in 1D and 2D.

Any change to the feature definition MUST bump [`FEATURE_CONFIG_HASH`](@ref) so that
[`load_mlp`](@ref) refuses weights trained against a different contract.
See `docs/features.md` for the feature definitions.
"""
const N_FEATURES = 10

"""
    FEATURE_CONFIG_HASH

Version tag of the frozen feature contract, embedded by `training/export.py` in every
exported weight file and verified by [`load_mlp`](@ref). See `docs/features.md`.
"""
const FEATURE_CONFIG_HASH = "lsc-features-v1"

# Floor used in the frozen contract for logs and for the normalization scale.
const _FEATURE_EPS = 1.0e-14

"""
    feature_names()

Names of the 10 features in the order produced by [`compute_features!`](@ref),
matching the table in `docs/features.md`.
"""
function feature_names()
    return ("energy_frac_1", "energy_frac_2", "modal_slope",
            "mean_self", "mean_neighbor_min", "mean_neighbor_max",
            "jump_centered", "second_difference", "nodal_range", "degree_scaled")
end

"""
    FeatureCache

Workspace for [`compute_features!`](@ref). Holds

* `neighbor_ids[direction, element]` -- face-neighbour element ids, `0` where the element
  has no conforming face neighbour in that direction (physical boundary, or a
  non-conforming mortar). Directions follow Trixi's convention
  (`Trixi.jl/src/solvers/dgsem_tree/dg_2d.jl`: `left_direction = 2 * orientation`,
  `right_direction = 2 * orientation - 1`), i.e. `1 = -x`, `2 = +x`, `3 = -y`, `4 = +y`.
* `qbar`, `qmin`, `qmax`, `qabsmax` -- per-element reductions of the indicator variable
  `q(u)` (default `Trixi.density_pressure`, i.e. `rho * p`, per `docs/features.md`).
* `boundary` -- the boundary flag recorded alongside the features (not fed to the net
  in v1).
* thread-local nodal/modal buffers, allocated exactly as the cache of
  `IndicatorHennemannGassner`.

Build it once per semidiscretization and refresh it with [`update_feature_cache!`](@ref)
before looping over elements.
"""
mutable struct FeatureCache{RealT, Variable, IndicatorBuf, ModalBuf, TmpBuf}
    neighbor_ids::Matrix{Int}
    qbar::Vector{RealT}
    qmin::Vector{RealT}
    qmax::Vector{RealT}
    qabsmax::Vector{RealT}
    boundary::Vector{Bool}
    const indicator_threaded::Vector{IndicatorBuf}
    const modal_threaded::Vector{ModalBuf}
    const modal_tmp1_threaded::Vector{TmpBuf}
    const variable::Variable
end

"""
    FeatureCache(equations::AbstractEquations{1}, basis::LobattoLegendreBasis;
                 variable = Trixi.density_pressure)
    FeatureCache(equations::AbstractEquations{2}, basis::LobattoLegendreBasis;
                 variable = Trixi.density_pressure)

Allocate the feature workspace. The nodal/modal thread buffers mirror
`Trixi.create_cache(::Type{IndicatorHennemannGassner}, equations, basis)`
(`Trixi.jl/src/solvers/dgsem_tree/indicators_1d.jl`, `indicators_2d.jl`).
"""
function FeatureCache(equations::AbstractEquations{1}, basis::LobattoLegendreBasis;
                      variable = density_pressure)
    uEltype = real(basis)
    MVec = MVector{nnodes(basis), uEltype}

    indicator_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]
    modal_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]
    # 1D needs no intermediate buffer for `multiply_scalar_dimensionwise!`
    modal_tmp1_threaded = MVec[]

    return FeatureCache{uEltype, typeof(variable), MVec, MVec, MVec}(zeros(Int, 2, 0),
                                                                    uEltype[], uEltype[],
                                                                    uEltype[], uEltype[],
                                                                    Bool[],
                                                                    indicator_threaded,
                                                                    modal_threaded,
                                                                    modal_tmp1_threaded,
                                                                    variable)
end

function FeatureCache(equations::AbstractEquations{2}, basis::LobattoLegendreBasis;
                      variable = density_pressure)
    uEltype = real(basis)
    MA2d = MArray{Tuple{nnodes(basis), nnodes(basis)}, uEltype, 2, nnodes(basis)^2}

    indicator_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    modal_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    modal_tmp1_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]

    return FeatureCache{uEltype, typeof(variable), MA2d, MA2d, MA2d}(zeros(Int, 4, 0),
                                                                     uEltype[], uEltype[],
                                                                     uEltype[], uEltype[],
                                                                     Bool[],
                                                                     indicator_threaded,
                                                                     modal_threaded,
                                                                     modal_tmp1_threaded,
                                                                     variable)
end

"""
    FeatureCache(mesh, equations, dg::DGSEM, cache; variable = Trixi.density_pressure)

Convenience constructor from the unpacked `Trixi.mesh_equations_solver_cache(semi)`.
"""
function FeatureCache(mesh, equations, dg::DGSEM, cache;
                      variable = density_pressure)
    return FeatureCache(equations, dg.basis; variable = variable)
end

@inline n_face_directions(::AbstractMesh{1}) = 2
@inline n_face_directions(::AbstractMesh{2}) = 4

"""
    is_boundary_element(fcache::FeatureCache, element)

`true` if `element` is missing at least one conforming face neighbour. This is the
`boundary` flag of `docs/features.md` (recorded per sample; not fed to the net in v1).
"""
@inline function is_boundary_element(fcache::FeatureCache, element)
    return fcache.boundary[element]
end

"""
    update_feature_cache!(fcache::FeatureCache, u, mesh, equations, dg::DGSEM, cache)

Refresh the per-element reductions of the indicator variable and the face-neighbour map.
Call once per indicator evaluation, before the threaded per-element loop. Cost is
`O(n_interfaces + n_elements * (N+1)^d)`.

The neighbour map is rebuilt from `cache.interfaces.neighbor_ids` and
`cache.interfaces.orientations`, i.e. from exactly the connectivity Trixi's
`apply_smoothing!` uses (`Trixi.jl/src/solvers/dgsem_tree/indicators_1d.jl`,
`indicators_2d.jl`).
"""
function update_feature_cache!(fcache::FeatureCache, u, mesh, equations, dg::DGSEM,
                               cache)
    n_elements = nelements(dg, cache)
    n_dir = n_face_directions(mesh)

    if size(fcache.neighbor_ids, 1) != n_dir || size(fcache.neighbor_ids, 2) != n_elements
        fcache.neighbor_ids = zeros(Int, n_dir, n_elements)
    else
        fill!(fcache.neighbor_ids, 0)
    end

    resize!(fcache.qbar, n_elements)
    resize!(fcache.qmin, n_elements)
    resize!(fcache.qmax, n_elements)
    resize!(fcache.qabsmax, n_elements)
    resize!(fcache.boundary, n_elements)

    # --- face-neighbour connectivity (serial; O(n_interfaces)) --------------------
    interfaces = cache.interfaces
    neighbor_ids = fcache.neighbor_ids
    for interface in eachinterface(dg, cache)
        left = interfaces.neighbor_ids[1, interface]
        right = interfaces.neighbor_ids[2, interface]
        orientation = interfaces.orientations[interface]
        # Trixi convention: the *left* element sees this interface in its positive
        # direction `2 * orientation`; the *right* element in `2 * orientation - 1`.
        neighbor_ids[2 * orientation, left] = right
        neighbor_ids[2 * orientation - 1, right] = left
    end

    # --- per-element reductions of q(u) -------------------------------------------
    calc_element_reductions!(fcache, u, mesh, equations, dg, cache)

    # --- boundary flags ------------------------------------------------------------
    for element in 1:n_elements
        flag = false
        for d in 1:n_dir
            if neighbor_ids[d, element] == 0
                flag = true
            end
        end
        fcache.boundary[element] = flag
    end

    return fcache
end

function calc_element_reductions!(fcache::FeatureCache, u, mesh::AbstractMesh{1},
                                  equations, dg::DGSEM, cache)
    @unpack weights = dg.basis
    variable = fcache.variable
    inv_total_weight = inv(sum(weights))

    @threaded for element in eachelement(dg, cache)
        qbar = zero(eltype(fcache.qbar))
        qmin = typemax(eltype(fcache.qmin))
        qmax = typemin(eltype(fcache.qmax))
        qabsmax = zero(eltype(fcache.qabsmax))
        for i in eachnode(dg)
            u_local = get_node_vars(u, equations, dg, i, element)
            q = variable(u_local, equations)
            qbar += weights[i] * q
            qmin = min(qmin, q)
            qmax = max(qmax, q)
            qabsmax = max(qabsmax, abs(q))
        end
        fcache.qbar[element] = qbar * inv_total_weight
        fcache.qmin[element] = qmin
        fcache.qmax[element] = qmax
        fcache.qabsmax[element] = qabsmax
    end

    return nothing
end

function calc_element_reductions!(fcache::FeatureCache, u, mesh::AbstractMesh{2},
                                  equations, dg::DGSEM, cache)
    @unpack weights = dg.basis
    variable = fcache.variable
    inv_total_weight = inv(sum(weights)^2)

    @threaded for element in eachelement(dg, cache)
        qbar = zero(eltype(fcache.qbar))
        qmin = typemax(eltype(fcache.qmin))
        qmax = typemin(eltype(fcache.qmax))
        qabsmax = zero(eltype(fcache.qabsmax))
        for j in eachnode(dg), i in eachnode(dg)
            u_local = get_node_vars(u, equations, dg, i, j, element)
            q = variable(u_local, equations)
            qbar += weights[i] * weights[j] * q
            qmin = min(qmin, q)
            qmax = max(qmax, q)
            qabsmax = max(qabsmax, abs(q))
        end
        fcache.qbar[element] = qbar * inv_total_weight
        fcache.qmin[element] = qmin
        fcache.qmax[element] = qmax
        fcache.qabsmax[element] = qabsmax
    end

    return nothing
end

# Neighbour mean with the frozen-contract boundary rule: replicate the element's own mean
# where a face neighbour is missing (`docs/features.md`, "Properties").
@inline function neighbor_mean(fcache::FeatureCache, element, direction)
    nb = fcache.neighbor_ids[direction, element]
    return nb == 0 ? fcache.qbar[element] : fcache.qbar[nb]
end

# Least-squares slope of `y[1:n]` against `x = 0, 1, ..., n-1`. Allocation free.
@inline function _ls_slope(y, n)
    RealT = eltype(y)
    xbar = RealT(n - 1) / 2
    ybar = zero(RealT)
    for k in 1:n
        ybar += y[k]
    end
    ybar /= n
    num = zero(RealT)
    den = zero(RealT)
    for k in 1:n
        dx = RealT(k - 1) - xbar
        num += dx * (y[k] - ybar)
        den += dx * dx
    end
    return den > 0 ? num / den : zero(RealT)
end

"""
    compute_features!(f::AbstractVector, u, element, mesh, equations, dg::DGSEM, cache,
                      fcache::FeatureCache = <freshly built and updated cache>)

Fill `f[1:N_FEATURES]` with the frozen v1 feature vector of `element`
(`docs/features.md`; docs/methods.md). `f` must have at least `N_FEATURES` entries.

Implemented for `TreeMesh{1}` and `TreeMesh{2}` with `DGSEM`. Modal coefficients are
obtained exactly as `IndicatorHennemannGassner` does, i.e. via
`Trixi.multiply_scalar_dimensionwise!(modal, dg.basis.inverse_vandermonde_legendre, q)`
(with the additional `tmp1` buffer in 2D).

!!! note
    The default `fcache` argument allocates a fresh cache and refreshes it on every call,
    which is `O(n_elements)` *per element*. That path exists only for tests and one-off
    scripting. In a loop over elements, build the cache once, call
    [`update_feature_cache!`](@ref), and pass it explicitly -- which is what the
    indicators in `src/indicators.jl` do.
"""
function compute_features!(f::AbstractVector, u, element, mesh::TreeMesh{1}, equations,
                           dg::DGSEM, cache,
                           fcache::FeatureCache = _fresh_feature_cache(u, mesh, equations,
                                                                      dg, cache))
    @assert length(f)>=N_FEATURES "feature buffer too short: got $(length(f)), need $(N_FEATURES)"

    n_nodes = nnodes(dg)
    polydeg_ = n_nodes - 1

    indicator = fcache.indicator_threaded[Threads.threadid()]
    modal = fcache.modal_threaded[Threads.threadid()]
    variable = fcache.variable

    for i in eachnode(dg)
        u_local = get_node_vars(u, equations, dg, i, element)
        indicator[i] = variable(u_local, equations)
    end

    multiply_scalar_dimensionwise!(modal, dg.basis.inverse_vandermonde_legendre,
                                   indicator)

    # HG modal energies: TE = sum_j m_j^2, TE1 = TE - m_N^2, TE2 = TE1 - m_{N-1}^2
    total_energy_clip2 = zero(eltype(modal))
    for i in 1:(n_nodes - 2)
        total_energy_clip2 += modal[i]^2
    end
    total_energy_clip1 = total_energy_clip2 + modal[n_nodes - 1]^2
    total_energy = total_energy_clip1 + modal[n_nodes]^2

    RealT = eltype(f)

    f[1] = iszero(total_energy) ? zero(RealT) :
           RealT((total_energy - total_energy_clip1) / total_energy)
    f[2] = iszero(total_energy_clip1) ? zero(RealT) :
           RealT((total_energy_clip1 - total_energy_clip2) / total_energy_clip1)

    # f3: least-squares slope of log10(|m_j| + eps) vs j, j = 0..N.
    # Reuse the (already consumed) `indicator` buffer to hold the log spectrum.
    for j in 1:n_nodes
        indicator[j] = log10(abs(modal[j]) + _FEATURE_EPS)
    end
    f[3] = RealT(_ls_slope(indicator, n_nodes))

    qbar_e = fcache.qbar[element]
    qbar_l = neighbor_mean(fcache, element, 1)
    qbar_r = neighbor_mean(fcache, element, 2)

    scale = max(abs(qbar_e), abs(qbar_l), abs(qbar_r), fcache.qabsmax[element],
                _FEATURE_EPS)
    inv_scale = inv(scale)

    f[4] = RealT(qbar_e * inv_scale)
    f[5] = RealT(min(qbar_l, qbar_r) * inv_scale)
    f[6] = RealT(max(qbar_l, qbar_r) * inv_scale)
    f[7] = RealT(abs(qbar_r - qbar_l) * inv_scale / 2)
    f[8] = RealT(abs(qbar_l - 2 * qbar_e + qbar_r) * inv_scale)
    f[9] = RealT((fcache.qmax[element] - fcache.qmin[element]) * inv_scale)
    f[10] = RealT((polydeg_ - 3) / 4)

    return f
end

function compute_features!(f::AbstractVector, u, element, mesh::TreeMesh{2}, equations,
                           dg::DGSEM, cache,
                           fcache::FeatureCache = _fresh_feature_cache(u, mesh, equations,
                                                                      dg, cache))
    @assert length(f)>=N_FEATURES "feature buffer too short: got $(length(f)), need $(N_FEATURES)"

    n_nodes = nnodes(dg)
    polydeg_ = n_nodes - 1

    indicator = fcache.indicator_threaded[Threads.threadid()]
    modal = fcache.modal_threaded[Threads.threadid()]
    modal_tmp1 = fcache.modal_tmp1_threaded[Threads.threadid()]
    variable = fcache.variable

    for j in eachnode(dg), i in eachnode(dg)
        u_local = get_node_vars(u, equations, dg, i, j, element)
        indicator[i, j] = variable(u_local, equations)
    end

    multiply_scalar_dimensionwise!(modal, dg.basis.inverse_vandermonde_legendre,
                                   indicator, modal_tmp1)

    # HG 2D convention (Trixi.jl/src/solvers/dgsem_tree/indicators_2d.jl):
    # TE2 drops every mode with max(jx, jy) >= N-1; TE1 drops max(jx, jy) == N.
    total_energy_clip2 = zero(eltype(modal))
    for j in 1:(n_nodes - 2), i in 1:(n_nodes - 2)
        total_energy_clip2 += modal[i, j]^2
    end

    total_energy_clip1 = total_energy_clip2
    for i in 1:(n_nodes - 1)
        total_energy_clip1 += modal[i, n_nodes - 1]^2
    end
    for j in 1:(n_nodes - 2) # stop at N-2 to avoid adding the (N-1, N-1) mode twice
        total_energy_clip1 += modal[n_nodes - 1, j]^2
    end

    total_energy = total_energy_clip1
    for i in 1:n_nodes
        total_energy += modal[i, n_nodes]^2
    end
    for j in 1:(n_nodes - 1) # stop at N-1 to avoid adding the (N, N) mode twice
        total_energy += modal[n_nodes, j]^2
    end

    RealT = eltype(f)

    f[1] = iszero(total_energy) ? zero(RealT) :
           RealT((total_energy - total_energy_clip1) / total_energy)
    f[2] = iszero(total_energy_clip1) ? zero(RealT) :
           RealT((total_energy_clip1 - total_energy_clip2) / total_energy_clip1)

    # f3 (2D rule): total-degree shells E_k = sum_{jx+jy=k} m_{jx,jy}^2, k = 0..2N;
    # least-squares slope of log10(sqrt(E_k) + eps) vs k.
    # Reuse the (already consumed) `indicator` buffer: it holds n_nodes^2 >= 2N+1 entries
    # for N >= 1 and is accessed linearly here.
    n_shells = 2 * polydeg_ + 1
    shells = indicator
    for k in 1:n_shells
        shells[k] = zero(eltype(shells))
    end
    for j in 1:n_nodes, i in 1:n_nodes
        k = (i - 1) + (j - 1) + 1
        shells[k] += modal[i, j]^2
    end
    for k in 1:n_shells
        shells[k] = log10(sqrt(shells[k]) + _FEATURE_EPS)
    end
    f[3] = RealT(_ls_slope(shells, n_shells))

    qbar_c = fcache.qbar[element]
    qbar_w = neighbor_mean(fcache, element, 1)
    qbar_e = neighbor_mean(fcache, element, 2)
    qbar_s = neighbor_mean(fcache, element, 3)
    qbar_n = neighbor_mean(fcache, element, 4)

    scale = max(abs(qbar_c), abs(qbar_w), abs(qbar_e), abs(qbar_s), abs(qbar_n),
                fcache.qabsmax[element], _FEATURE_EPS)
    inv_scale = inv(scale)

    f[4] = RealT(qbar_c * inv_scale)
    f[5] = RealT(min(qbar_w, qbar_e, qbar_s, qbar_n) * inv_scale)
    f[6] = RealT(max(qbar_w, qbar_e, qbar_s, qbar_n) * inv_scale)

    jump_x = abs(qbar_e - qbar_w) / 2
    jump_y = abs(qbar_n - qbar_s) / 2
    f[7] = RealT(max(jump_x, jump_y) * inv_scale)

    d2_x = abs(qbar_w - 2 * qbar_c + qbar_e)
    d2_y = abs(qbar_s - 2 * qbar_c + qbar_n)
    f[8] = RealT(max(d2_x, d2_y) * inv_scale)

    f[9] = RealT((fcache.qmax[element] - fcache.qmin[element]) * inv_scale)
    f[10] = RealT((polydeg_ - 3) / 4)

    return f
end

# Slow convenience path, used only when no `FeatureCache` is supplied (tests / one-offs).
function _fresh_feature_cache(u, mesh, equations, dg::DGSEM, cache)
    fcache = FeatureCache(mesh, equations, dg, cache)
    update_feature_cache!(fcache, u, mesh, equations, dg, cache)
    return fcache
end

"""
    compute_features(u, element, mesh, equations, dg::DGSEM, cache,
                     fcache::FeatureCache = <freshly built cache>)

Allocating convenience wrapper around [`compute_features!`](@ref); returns a fresh
`Vector{Float64}` of length [`N_FEATURES`](@ref). For tests and scripting only -- the hot
loop uses the in-place version.
"""
function compute_features(u, element, mesh, equations, dg::DGSEM, cache, args...)
    f = zeros(Float64, N_FEATURES)
    compute_features!(f, u, element, mesh, equations, dg, cache, args...)
    return f
end
