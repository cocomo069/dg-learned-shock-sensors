# Per-element blending-coefficient recorder. Every `interval` accepted steps this callback snapshots the
# indicator's `alpha` vector and stores it together with the sampling time; the element
# centroids are recorded once. `save_alpha` writes an HDF5 file with `/t`, `/alpha`,
# `/x_centroids`.
#
# The `alpha` vector lives in the cache of whichever `Trixi.AbstractIndicator` sits inside
# the `Trixi.VolumeIntegralShockCapturingHG` of the semidiscretization's solver
# (`solver.volume_integral.indicator.cache.alpha`; the struct field is `indicator`, see
# `Trixi.jl/src/solvers/dg.jl` `VolumeIntegralShockCapturingHGType`). Because the
# recorder must cope with pure-DG runs (no shock capturing) and with any indicator type,
# the accessor below is written defensively with `hasproperty` guards rather than a hard
# field path.

"""
    semi_alpha_vector(semi)

Robust accessor for the per-element blending coefficient of a semidiscretization. Returns
the live `alpha::Vector` held in `solver.volume_integral.indicator.cache.alpha`, or
`nothing` when the solver uses no shock-capturing volume integral (pure DG) or an indicator
without an `alpha` cache. The vector reflects the most recent right-hand-side evaluation,
i.e. the state at the end of the accepted step.
"""
function semi_alpha_vector(semi)
    _, _, solver, _ = mesh_equations_solver_cache(semi)
    hasproperty(solver, :volume_integral) || return nothing
    volume_integral = solver.volume_integral
    hasproperty(volume_integral, :indicator) || return nothing
    indicator = volume_integral.indicator
    (hasproperty(indicator, :cache) && hasproperty(indicator.cache, :alpha)) ||
        return nothing
    return indicator.cache.alpha
end

# Element centroids of a Cartesian element: midpoint of the corner LGL nodes (which include
# the element endpoints). Mirrors `element_size` in `src/viscosity.jl`.
function element_centroids(mesh::AbstractMesh{1}, dg::DGSEM, cache)
    nc = cache.elements.node_coordinates
    n = nnodes(dg)
    ne = nelements(dg, cache)
    RealT = eltype(nc)
    x = Matrix{RealT}(undef, 1, ne)
    @inbounds for element in 1:ne
        x[1, element] = (nc[1, 1, element] + nc[1, n, element]) / 2
    end
    return x
end

function element_centroids(mesh::AbstractMesh{2}, dg::DGSEM, cache)
    nc = cache.elements.node_coordinates
    n = nnodes(dg)
    ne = nelements(dg, cache)
    RealT = eltype(nc)
    x = Matrix{RealT}(undef, 2, ne)
    @inbounds for element in 1:ne
        x[1, element] = (nc[1, 1, 1, element] + nc[1, n, 1, element]) / 2
        x[2, element] = (nc[2, 1, 1, element] + nc[2, 1, n, element]) / 2
    end
    return x
end

"""
    AlphaRecorderCallback(; interval = 100, RealT = Float64)

`DiscreteCallback` that snapshots the indicator's per-element blending coefficient `alpha`
every `interval` accepted time steps (and once at initialisation). The element centroids
are captured on the first snapshot.

Use [`save_alpha`](@ref) to write the collected history to HDF5. Intended for Fig 4 of the
the study (alpha(x, t) space-time maps) and as a source of Model B regression targets
(see `docs/architecture.md`).

```julia
alpha_rec = AlphaRecorderCallback(interval = 25)
callbacks = CallbackSet(summary_callback, alpha_rec, stepsize_callback)
# ... solve ...
save_alpha(alpha_rec, "results/sod_alpha.h5")
```

!!! warning "Fixed mesh"
    Snapshots must share the element count (no adaptive mesh refinement); [`save_alpha`](@ref)
    errors otherwise. The production runs strip AMR (see docs/methods.md), so this holds.
"""
mutable struct AlphaRecorderCallback{RealT <: Real}
    const interval::Int
    t::Vector{RealT}
    alpha::Vector{Vector{RealT}}
    x_centroids::Matrix{RealT}
    centroids_recorded::Bool
    n_calls::Int
end

function AlphaRecorderCallback(; interval::Integer = 100, RealT::Type{<:Real} = Float64)
    affect! = AlphaRecorderCallback{RealT}(Int(interval), RealT[], Vector{RealT}[],
                                           Matrix{RealT}(undef, 0, 0), false, 0)

    condition = (u, t, integrator) -> interval > 0 &&
        (integrator.stats.naccept % interval == 0)

    return DiscreteCallback(condition, affect!,
                            save_positions = (false, false),
                            initialize = initialize_alpha_recorder!)
end

function initialize_alpha_recorder!(cb::DiscreteCallback{Condition, Affect!}, u_ode, t,
                                    integrator) where {Condition,
                                                       Affect! <: AlphaRecorderCallback}
    cb.affect!(integrator)
    return nothing
end

function (cb::AlphaRecorderCallback{RealT})(integrator) where {RealT}
    semi = integrator.p

    if !cb.centroids_recorded
        mesh, _, solver, cache = mesh_equations_solver_cache(semi)
        cb.x_centroids = RealT.(element_centroids(mesh, solver, cache))
        cb.centroids_recorded = true
    end

    alpha = semi_alpha_vector(semi)
    cb.n_calls += 1
    if alpha === nothing
        # Pure-DG solver (or an indicator without an alpha cache): nothing to record.
        return nothing
    end

    push!(cb.t, RealT(integrator.t))
    push!(cb.alpha, RealT.(alpha))
    return nothing
end

# Accept either the wrapping `DiscreteCallback` or the bare affect! functor.
_alpha_affect(cb::AlphaRecorderCallback) = cb
function _alpha_affect(cb::DiscreteCallback{Condition, Affect!}) where {Condition,
                                                                       Affect! <:
                                                                       AlphaRecorderCallback}
    return cb.affect!
end

"""
    save_alpha(cb, path)

Write the recorded blending-coefficient history to the HDF5 file `path`. `cb` may be the
[`AlphaRecorderCallback`](@ref) or the `DiscreteCallback` returned by its constructor.
Datasets:

* `/t`           -- `nt` sampling times;
* `/alpha`       -- `(nt, nelem)` Julia array, one row per snapshot;
* `/x_centroids` -- `(ndims, nelem)` element centroid coordinates.

Returns `path`.

!!! note "Array orientation"
    `/alpha` is written as a Julia column-major `(nt, nelem)` array; `h5py` reports it as
    `(nelem, nt)` and must transpose on read (the usual Julia/HDF5 convention). Likewise
    `/x_centroids` is `(ndims, nelem)` in Julia.
"""
function save_alpha(cb, path::AbstractString)
    rec = _alpha_affect(cb)

    nt = length(rec.t)
    RealT = eltype(rec.t)

    if nt == 0
        nelem = size(rec.x_centroids, 2)
        alpha_matrix = Matrix{RealT}(undef, 0, nelem)
    else
        nelem = length(first(rec.alpha))
        for (k, a) in enumerate(rec.alpha)
            length(a) == nelem ||
                error("save_alpha: snapshot $(k) has $(length(a)) elements but the first " *
                      "has $(nelem); the element count changed during the run (AMR is not " *
                      "supported by AlphaRecorderCallback).")
        end
        alpha_matrix = Matrix{RealT}(undef, nt, nelem)
        @inbounds for k in 1:nt
            a = rec.alpha[k]
            for e in 1:nelem
                alpha_matrix[k, e] = a[e]
            end
        end
    end

    h5open(path, "w") do file
        file["t"] = rec.t
        file["alpha"] = alpha_matrix
        file["x_centroids"] = rec.x_centroids
    end

    return path
end

function Base.show(io::IO, cb::DiscreteCallback{<:Any, <:AlphaRecorderCallback})
    @nospecialize cb
    print(io, "AlphaRecorderCallback(interval=", cb.affect!.interval, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:AlphaRecorderCallback})
    @nospecialize cb
    if get(io, :compact, false)
        show(io, cb)
    else
        rec = cb.affect!
        summary_box(io, "AlphaRecorderCallback",
                    ["interval" => rec.interval,
                     "snapshots" => length(rec.t)])
    end
    return nothing
end
