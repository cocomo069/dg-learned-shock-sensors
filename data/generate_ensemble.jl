#!/usr/bin/env julia
# =============================================================================
# data/generate_ensemble.jl  --  randomized training-ensemble generator
#
#   julia --project data/generate_ensemble.jl --dim 1 --nruns 200 \
#         --degrees 3,5 --seed 20260824 --out data/generated/
#
# Runs the M1 baseline setup (docs/methods.md) on randomized initial data from
# data/ic_library.jl, recording -- per element, per analysis time --
#
#   * the FROZEN 10-component feature vector (LearnedShockCapturing.compute_features!)
#   * HG raw alpha (pre-smoothing, post clip)   [our own replication]
#   * HG smoothed alpha                         [Trixi's own indicator]
#   * HG modal energy E_e                       [our own replication]
#   * labelling oscillation metric from a 4x-element reference run
#
# straight into the frozen HDF5 layout documented in data/README.md.
#
# Generation runs the Trixi solver for every ensemble member and takes a while. See
# data/README.md.
# =============================================================================

using Printf
using Dates
using Random

using Trixi
using OrdinaryDiffEqSSPRK: SSPRK43
using SciMLBase: solve
using HDF5
using StableRNGs: StableRNG

# The API contract with the package (src/LearnedShockCapturing.jl):
using LearnedShockCapturing: compute_features!, N_FEATURES, FEATURE_CONFIG_HASH

const _HERE = @__DIR__
include(joinpath(_HERE, "ic_library.jl"))
include(joinpath(_HERE, "labelling.jl"))

# ===========================================================================
#  Fixed numerical baseline
# ===========================================================================
#
# These MUST stay in sync with elixirs/common.jl (the elixirs). They are
# duplicated here rather than `include`d because the brief requires this file
# to be self-contained; keep them in sync by hand.

const GAMMA = 1.4
const ALPHA_MAX = 0.5
const ALPHA_MIN = 0.001
const ALPHA_SMOOTH = true

"""
CFL number for the fixed-dt policy.

Trixi's `max_dt` already contains the 1/nnodes(dg) factor (verified:
Trixi.jl/src/callbacks_step/stepsize_dg1d.jl:27, `2 / (nnodes(dg) *
max_scaled_speed)`), so the CFL number is already degree-normalized and a
single value is appropriate across degrees 3..7. 0.5 is deliberately
conservative for an unattended randomized ensemble with strong sampled jumps
(Trixi's own shock-capturing elixirs use 0.8 with a 5-stage low-storage RK).
"""
cfl_for_degree(polydeg::Int) = 0.5

# ===========================================================================
#  Command-line interface
# ===========================================================================

const DEFAULTS = Dict{String, Any}("dim" => 1,
                                   "nruns" => 200,
                                   "degrees" => "3,5",
                                   "seed" => 20260824,
                                   "out" => joinpath(_HERE, "generated"),
                                   "elements" => 0,      # 0 -> per-dim default
                                   "nsnap" => 100,
                                   "ref-levels" => 0,    # 0 -> per-dim default
                                   "cfl" => -1.0,        # <0 -> cfl_for_degree
                                   "families" => "",     # "" -> all for the dim
                                   "append" => false,
                                   "self-test" => false,
                                   "max-seconds" => 900.0,
                                   "verbose" => true)

function parse_args(argv)
    opts = copy(DEFAULTS)
    i = 1
    while i <= length(argv)
        a = argv[i]
        startswith(a, "--") || error("unexpected positional argument: $a")
        key = a[3:end]
        haskey(opts, key) || error("unknown option --$key\nknown: " *
                                   join(sort(collect(keys(opts))), ", "))
        if opts[key] isa Bool
            # boolean flags: bare flag means true, or --flag true/false
            if i < length(argv) && !startswith(argv[i + 1], "--")
                opts[key] = parse(Bool, argv[i + 1])
                i += 2
            else
                opts[key] = true
                i += 1
            end
        else
            i < length(argv) || error("option --$key requires a value")
            v = argv[i + 1]
            opts[key] = opts[key] isa Int ? parse(Int, v) :
                        opts[key] isa Float64 ? parse(Float64, v) : v
            i += 2
        end
    end
    return opts
end

# ===========================================================================
#  Frozen HDF5 store (extendable datasets, appended run by run)
# ===========================================================================
#
# LAYOUT NOTE (contract with the training code -- read this before touching anything):
# HDF5.jl writes Julia arrays with the dimension order REVERSED relative to the
# C/h5py convention, so that the memory layout is preserved. A Julia array of
# size (10, n) is therefore seen by h5py as shape (n, 10). Every dataset below
# is created so that the *consumer-visible* (h5py / numpy) shape is exactly the
# one written in the contract:
#
#   /features            (n, 10)  float32     h5py shape; Julia side is (10, n)
#   /label_raw_metric    (n,)     float32
#   /alpha_raw           (n,)     float32
#   /alpha_smooth        (n,)     float32
#   /hg_energy           (n,)     float32
#   /meta/run_id         (n,)     int32
#   /meta/family         (n,)     int8
#   /meta/degree         (n,)     int8
#   /meta/element        (n,)     int32
#   /meta/time_index     (n,)     int16
#   /meta/boundary       (n,)     uint8
#
# The root attribute `features_layout` records this explicitly in the file.

const CHUNK = 8192

mutable struct EnsembleStore
    fid::HDF5.File
    n::Int
    ds::Dict{String, Any}
end

const SCALAR_DATASETS = [("label_raw_metric", Float32),
                         ("alpha_raw", Float32),
                         ("alpha_smooth", Float32),
                         ("hg_energy", Float32),
                         ("meta/run_id", Int32),
                         ("meta/family", Int8),
                         ("meta/degree", Int8),
                         ("meta/element", Int32),
                         ("meta/time_index", Int16),
                         ("meta/boundary", UInt8)]

function create_store(path::AbstractString; dim::Int, seed::Int,
                      nfeatures::Int, extra_attrs::Dict{String, Any})
    fid = h5open(path, "w")
    ds = Dict{String, Any}()

    ds["features"] = create_dataset(fid, "features", HDF5.datatype(Float32),
                                    dataspace((nfeatures, 0);
                                              max_dims = (nfeatures, -1));
                                    chunk = (nfeatures, CHUNK), deflate = 4,
                                    shuffle = true)
    for (name, T) in SCALAR_DATASETS
        ds[name] = create_dataset(fid, name, HDF5.datatype(T),
                                  dataspace((0,); max_dims = (-1,));
                                  chunk = (CHUNK,), deflate = 4, shuffle = true)
    end

    a = attributes(fid)
    a["feature_config_hash"] = FEATURE_CONFIG_HASH
    a["n_features"] = Int32(nfeatures)
    a["seed"] = Int64(seed)
    a["dim"] = Int32(dim)
    a["trixi_version"] = get(extra_attrs, "trixi_version", "unknown")
    a["generator_git_note"] = get(extra_attrs, "generator_git_note", "unknown")
    a["created"] = string(now())
    a["family_enum"] = join([@sprintf("%d=%s", i, n)
                             for (i, n) in enumerate(FAMILY_NAMES)], ", ")
    a["features_layout"] = "h5py/numpy shape (n_samples, 10); " *
                           "Julia/HDF5.jl side is (10, n_samples). " *
                           "Feature order is frozen by docs/features.md v1."
    a["element_index_convention"] = dim == 1 ?
                                    "1-based Cartesian index along x (1..ncells)" :
                                    "1-based Cartesian index ix + (iy-1)*ncells"
    for (k, v) in extra_attrs
        (k in ("trixi_version", "generator_git_note")) && continue
        a[k] = v
    end

    return EnsembleStore(fid, 0, ds)
end

function open_store_append(path::AbstractString)
    fid = h5open(path, "r+")
    ds = Dict{String, Any}()
    ds["features"] = fid["features"]
    for (name, _) in SCALAR_DATASETS
        ds[name] = fid[name]
    end
    n = size(ds["meta/run_id"])[1]
    return EnsembleStore(fid, n, ds)
end

"""
    append_chunk!(store, features, cols)

Append `m` samples. `features` is (nfeatures, m) Float32; `cols` is a Dict from
scalar dataset name to a length-`m` vector.
"""
function append_chunk!(store::EnsembleStore, features::AbstractMatrix,
                       cols::Dict{String, <:Any})
    m = size(features, 2)
    m == 0 && return store
    nf = size(features, 1)
    n0 = store.n

    d = store.ds["features"]
    HDF5.set_extent_dims(d, (nf, n0 + m))
    d[:, (n0 + 1):(n0 + m)] = features

    for (name, T) in SCALAR_DATASETS
        dd = store.ds[name]
        HDF5.set_extent_dims(dd, (n0 + m,))
        dd[(n0 + 1):(n0 + m)] = convert(Vector{T}, cols[name])
    end

    store.n = n0 + m
    return store
end

close_store!(store::EnsembleStore) = close(store.fid)

# ===========================================================================
#  Semidiscretization construction (M1 baseline)
# ===========================================================================

"""
    build_setup(dim, polydeg, ncells, ic_f; xmin, xmax)

Build the mesh / solver / semidiscretization for one run, exactly per the fixed baseline in docs/methods.md in docs/methods.md:
`flux_ranocha` volume flux, `FluxPlusDissipation(flux_ranocha,
DissipationLocalLaxFriedrichs())` surface flux, HG shock capturing with
alpha_max = 0.5, alpha_min = 0.001, alpha_smooth = true, indicator variable
`density_pressure`, periodic `TreeMesh`.

Returns `(semi, indicator_sc, equations, solver)`.
"""
function build_setup(dim::Int, polydeg::Int, ncells::Int, ic_f;
                     xmin::Float64 = -1.0, xmax::Float64 = 1.0)
    equations = dim == 1 ? CompressibleEulerEquations1D(GAMMA) :
                CompressibleEulerEquations2D(GAMMA)

    basis = LobattoLegendreBasis(polydeg)
    indicator_sc = IndicatorHennemannGassner(equations, basis;
                                             alpha_max = ALPHA_MAX,
                                             alpha_min = ALPHA_MIN,
                                             alpha_smooth = ALPHA_SMOOTH,
                                             variable = density_pressure)
    volume_flux = flux_ranocha
    surface_flux = FluxPlusDissipation(flux_ranocha,
                                       DissipationLocalLaxFriedrichs())
    volume_integral = VolumeIntegralShockCapturingHG(indicator_sc;
                                                     volume_flux_dg = volume_flux,
                                                     volume_flux_fv = surface_flux)
    solver = DGSEM(basis, surface_flux, volume_integral)

    level = round(Int, log2(ncells))
    2^level == ncells ||
        error("ncells must be a power of two for TreeMesh (got $ncells)")

    mesh = if dim == 1
        TreeMesh((xmin,), (xmax,); initial_refinement_level = level,
                 periodicity = true)
    else
        TreeMesh((xmin, xmin), (xmax, xmax); initial_refinement_level = level,
                 periodicity = true)
    end

    semi = SemidiscretizationHyperbolic(mesh, equations, ic_f, solver;
                                        boundary_conditions = boundary_condition_periodic)
    return semi, indicator_sc, equations, solver
end

# ===========================================================================
#  Logical (Cartesian) <-> Trixi element-id map
# ===========================================================================
#
# TreeMesh enumerates elements by leaf-cell order in the tree, which is a
# space-filling-curve order and NOT guaranteed to be lexicographic in x. Every
# element index we record, and the coarse<->fine element correspondence used
# for labelling projection, is therefore built GEOMETRICALLY from
# `cache.elements.node_coordinates`
# (verified shapes: 1D (1, nnodes, nelements), containers_1d.jl:11;
#  2D (2, nnodes, nnodes, nelements), containers_2d.jl:12).

function logical_element_ids(cache, dim::Int, ncells::Int, xmin::Float64,
                             L::Float64)
    nc = cache.elements.node_coordinates
    h = L / ncells
    if dim == 1
        ids = zeros(Int, ncells)
        nnodes_ = size(nc, 2)
        for e in axes(nc, 3)
            xc = 0.5 * (nc[1, 1, e] + nc[1, nnodes_, e])
            k = clamp(floor(Int, (xc - xmin) / h) + 1, 1, ncells)
            ids[k] = e
        end
        any(iszero, ids) &&
            error("logical_element_ids: incomplete 1D map (mesh not uniform?)")
        return ids
    else
        ids = zeros(Int, ncells, ncells)
        nnodes_ = size(nc, 2)
        for e in axes(nc, 4)
            xc = 0.5 * (nc[1, 1, 1, e] + nc[1, nnodes_, 1, e])
            yc = 0.5 * (nc[2, 1, 1, e] + nc[2, 1, nnodes_, e])
            kx = clamp(floor(Int, (xc - xmin) / h) + 1, 1, ncells)
            ky = clamp(floor(Int, (yc - xmin) / h) + 1, 1, ncells)
            ids[kx, ky] = e
        end
        any(iszero, ids) &&
            error("logical_element_ids: incomplete 2D map (mesh not uniform?)")
        return ids
    end
end

# ===========================================================================
#  Recording callback
# ===========================================================================
#
# MECHANISM (see the final report / README): a `Trixi.DiscreteCallback` whose
# condition is an index cursor into a preset list of recording times, combined
# with `tstops = record_times` in `solve`. `tstops` forces the integrator to
# land EXACTLY on each recording time, so the recorded state is the true
# discrete solution and never a dense-output interpolant, and the coarse run
# and the 4x reference run are sampled at bit-identically the same times.
# `initialize` fires the affect once at t0 so the initial condition is
# snapshot 1.

mutable struct CoarseRecorder{S, I, Q}
    semi::S
    indicator::I
    times::Vector{Float64}
    cursor::Int
    ids::Array{Int}            # logical -> Trixi element id
    dim::Int
    ncells::Int
    nnodes::Int
    threshold::Float64
    parameter_s::Float64
    invV::Matrix{Float64}
    qbuf::Q                    # scratch for the indicator variable on one element
    # outputs, all indexed [logical_element, snapshot]
    features::Array{Float32, 3}   # (N_FEATURES, nel_logical, nsnap)
    alpha_raw::Matrix{Float64}
    alpha_smooth::Matrix{Float64}
    energy::Matrix{Float64}
    tv::Matrix{Float64}
    maxabs::Matrix{Float64}
    fvec::Vector{Float64}
end

mutable struct RefRecorder{S, Q}
    semi::S
    times::Vector{Float64}
    cursor::Int
    fine_ids::Array{Int}
    dim::Int
    ncells_coarse::Int
    r::Int
    nnodes::Int
    ops::ProjectionOperators
    qfine::Q                   # (nnodes[, nnodes], nelements_fine)
    qproj::Any
    tmp2d::Matrix{Float64}
    tv::Matrix{Float64}        # [logical_coarse_element, snapshot]
    maxabs::Matrix{Float64}
end

"Condition: fire when the integrator has reached the next scheduled time."
function (rec::Union{CoarseRecorder, RefRecorder})(u, t, integrator)
    rec.cursor <= length(rec.times) || return false
    tol = 1.0e-10 * max(1.0, abs(rec.times[end]))
    return t >= rec.times[rec.cursor] - tol
end

"Initialize hook: record snapshot 1 at t0."
function recorder_initialize!(cb, u, t, integrator)
    cb.affect!(integrator)
    return nothing
end

# --- coarse affect! --------------------------------------------------------

function (rec::CoarseRecorder)(integrator)
    k = rec.cursor
    k <= length(rec.times) || return nothing

    semi = rec.semi
    mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
    u = Trixi.wrap_array(integrator.u, semi)

    # Trixi's own indicator gives the SMOOTHED alpha (it runs the sigmoid, the
    # clipping, and `apply_smoothing!`). Calling it here mirrors exactly what
    # `get_element_variables!` does for solution output.
    alpha_sm = rec.indicator(u, mesh, equations, dg, cache)

    n = rec.nnodes
    if rec.dim == 1
        q = rec.qbuf
        for kx in 1:(rec.ncells)
            e = rec.ids[kx]
            for i in 1:n
                q[i] = density_pressure(Trixi.get_node_vars(u, equations, dg, i,
                                                            e), equations)
            end
            a_raw, en = hg_raw_from_q(q, rec.invV, rec.threshold,
                                      rec.parameter_s, ALPHA_MAX, ALPHA_MIN)
            rec.alpha_raw[kx, k] = a_raw
            rec.energy[kx, k] = en
            rec.alpha_smooth[kx, k] = alpha_sm[e]
            rec.tv[kx, k] = total_variation(q)
            rec.maxabs[kx, k] = maxabs(q)

            compute_features!(rec.fvec, u, e, mesh, equations, dg, cache)
            @inbounds for f in 1:N_FEATURES
                rec.features[f, kx, k] = Float32(rec.fvec[f])
            end
        end
    else
        q = rec.qbuf
        for ky in 1:(rec.ncells), kx in 1:(rec.ncells)
            e = rec.ids[kx, ky]
            for j in 1:n, i in 1:n
                q[i, j] = density_pressure(Trixi.get_node_vars(u, equations, dg,
                                                               i, j, e),
                                           equations)
            end
            a_raw, en = hg_raw_from_q(q, rec.invV, rec.threshold,
                                      rec.parameter_s, ALPHA_MAX, ALPHA_MIN)
            kl = kx + (ky - 1) * rec.ncells
            rec.alpha_raw[kl, k] = a_raw
            rec.energy[kl, k] = en
            rec.alpha_smooth[kl, k] = alpha_sm[e]
            rec.tv[kl, k] = total_variation(q)
            rec.maxabs[kl, k] = maxabs(q)

            compute_features!(rec.fvec, u, e, mesh, equations, dg, cache)
            @inbounds for f in 1:N_FEATURES
                rec.features[f, kl, k] = Float32(rec.fvec[f])
            end
        end
    end

    rec.cursor += 1
    return nothing
end

# --- reference affect! -----------------------------------------------------

function (rec::RefRecorder)(integrator)
    k = rec.cursor
    k <= length(rec.times) || return nothing

    semi = rec.semi
    mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
    u = Trixi.wrap_array(integrator.u, semi)
    n = rec.nnodes
    r = rec.r

    if rec.dim == 1
        # materialize the indicator variable on the whole fine mesh once
        for e in axes(rec.qfine, 2), i in 1:n
            rec.qfine[i, e] = density_pressure(Trixi.get_node_vars(u, equations,
                                                                   dg, i, e),
                                               equations)
        end
        sub = Vector{Int}(undef, r)
        for kx in 1:(rec.ncells_coarse)
            for f in 1:r
                sub[f] = rec.fine_ids[(kx - 1) * r + f]
            end
            project_fine_to_coarse_1d!(rec.qproj, rec.ops, rec.qfine, sub)
            rec.tv[kx, k] = total_variation(rec.qproj)
            rec.maxabs[kx, k] = maxabs(rec.qproj)
        end
    else
        for e in axes(rec.qfine, 3), j in 1:n, i in 1:n
            rec.qfine[i, j, e] = density_pressure(Trixi.get_node_vars(u,
                                                                      equations,
                                                                      dg, i, j,
                                                                      e),
                                                  equations)
        end
        sub = Matrix{Int}(undef, r, r)
        for ky in 1:(rec.ncells_coarse), kx in 1:(rec.ncells_coarse)
            for fy in 1:r, fx in 1:r
                sub[fx, fy] = rec.fine_ids[(kx - 1) * r + fx,
                                           (ky - 1) * r + fy]
            end
            project_fine_to_coarse_2d!(rec.qproj, rec.ops, rec.qfine, sub,
                                       rec.tmp2d)
            kl = kx + (ky - 1) * rec.ncells_coarse
            rec.tv[kl, k] = total_variation(rec.qproj)
            rec.maxabs[kl, k] = maxabs(rec.qproj)
        end
    end

    rec.cursor += 1
    return nothing
end

# ===========================================================================
#  One run
# ===========================================================================

"""
    run_one(ic, dim, polydeg, ncells, nsnap, ref_levels, cfl; max_seconds)

Run the coarse case and its 4x-element labelling reference, and return the
per-(element, snapshot) recording arrays. Throws on any solver failure; the
caller catches and logs.

`ref_levels` is the number of EXTRA uniform refinement levels for the
reference, so the reference has `(2^ref_levels)^dim` times as many elements:
`ref_levels = 2` in 1D and `ref_levels = 1` in 2D both give exactly 4x the
element count (the labelling rule "4x elements"), at 4x and 2x the resolution per
direction respectively. Both are configurable via `--ref-levels`.
"""
function run_one(ic::ICSpec, dim::Int, polydeg::Int, ncells::Int, nsnap::Int,
                 ref_levels::Int, cfl::Float64; xmin = -1.0, xmax = 1.0)
    L = xmax - xmin
    t0 = 0.0
    t_end = ic.t_end
    isfinite(t_end) && t_end > 0 || error("invalid t_end = $t_end")
    record_times = collect(range(t0, t_end; length = nsnap))

    r = 2^ref_levels
    ncells_ref = ncells * r
    nel = dim == 1 ? ncells : ncells * ncells

    # ---------------- coarse run -----------------------------------------
    semi, indicator_sc, equations, solver = build_setup(dim, polydeg, ncells,
                                                        ic.f; xmin = xmin,
                                                        xmax = xmax)
    mesh, eqs, dg, cache = Trixi.mesh_equations_solver_cache(semi)
    n = polydeg + 1
    thr, ps = hg_magic_parameters(n)
    invV = Matrix{Float64}(dg.basis.inverse_vandermonde_legendre)

    ids = logical_element_ids(cache, dim, ncells, xmin, L)
    qbuf = dim == 1 ? zeros(Float64, n) : zeros(Float64, n, n)

    crec = CoarseRecorder(semi, indicator_sc, record_times, 1, ids, dim, ncells,
                          n, thr, ps, invV, qbuf,
                          zeros(Float32, N_FEATURES, nel, nsnap),
                          zeros(Float64, nel, nsnap),
                          zeros(Float64, nel, nsnap),
                          zeros(Float64, nel, nsnap),
                          zeros(Float64, nel, nsnap),
                          zeros(Float64, nel, nsnap),
                          zeros(Float64, N_FEATURES))

    ode = semidiscretize(semi, (t0, t_end))
    stepsize_callback = StepsizeCallback(cfl = cfl)
    rec_cb = Trixi.DiscreteCallback(crec, crec; save_positions = (false, false),
                                    initialize = recorder_initialize!)
    cbs = CallbackSet(stepsize_callback, rec_cb)

    sol = solve(ode, SSPRK43(); adaptive = false,
                dt = stepsize_callback(ode), tstops = record_times,
                save_everystep = false, callback = cbs)
    check_solution(sol, "coarse")
    crec.cursor > nsnap ||
        error("coarse run recorded only $(crec.cursor - 1)/$nsnap snapshots")

    # ---------------- 4x reference run (see docs/methods.md) --------------------------
    semi_r, _, _, _ = build_setup(dim, polydeg, ncells_ref, ic.f; xmin = xmin,
                                  xmax = xmax)
    _, _, dg_r, cache_r = Trixi.mesh_equations_solver_cache(semi_r)
    fine_ids = logical_element_ids(cache_r, dim, ncells_ref, xmin, L)
    ops = build_projection_operators(dg_r.basis, r)

    nel_ref = dim == 1 ? ncells_ref : ncells_ref * ncells_ref
    qfine = dim == 1 ? zeros(Float64, n, nel_ref) :
            zeros(Float64, n, n, nel_ref)
    qproj = dim == 1 ? zeros(Float64, n) : zeros(Float64, n, n)

    rrec = RefRecorder(semi_r, record_times, 1, fine_ids, dim, ncells, r, n,
                       ops, qfine, qproj, zeros(Float64, n, n),
                       zeros(Float64, nel, nsnap), zeros(Float64, nel, nsnap))

    ode_r = semidiscretize(semi_r, (t0, t_end))
    stepsize_callback_r = StepsizeCallback(cfl = cfl)
    rec_cb_r = Trixi.DiscreteCallback(rrec, rrec;
                                      save_positions = (false, false),
                                      initialize = recorder_initialize!)
    cbs_r = CallbackSet(stepsize_callback_r, rec_cb_r)

    sol_r = solve(ode_r, SSPRK43(); adaptive = false,
                  dt = stepsize_callback_r(ode_r), tstops = record_times,
                  save_everystep = false, callback = cbs_r)
    check_solution(sol_r, "reference")
    rrec.cursor > nsnap ||
        error("reference run recorded only $(rrec.cursor - 1)/$nsnap snapshots")

    # ---------------- oscillation metric ----------------------------------
    metric = Matrix{Float64}(undef, nel, nsnap)
    for k in 1:nsnap, e in 1:nel
        scale = max(crec.maxabs[e, k], rrec.maxabs[e, k], 1.0e-14)
        metric[e, k] = oscillation_metric(crec.tv[e, k], rrec.tv[e, k], scale)
    end

    return (features = crec.features, alpha_raw = crec.alpha_raw,
            alpha_smooth = crec.alpha_smooth, energy = crec.energy,
            metric = metric, nel = nel, nsnap = nsnap,
            record_times = record_times)
end

"Reject a run whose integration did not complete cleanly."
function check_solution(sol, tag::AbstractString)
    rc = string(Symbol(sol.retcode))
    rc == "Success" ||
        error("$tag integration returned retcode = $rc")
    any(!isfinite, sol.u[end]) &&
        error("$tag integration produced non-finite values")
    return nothing
end

# ===========================================================================
#  Driver
# ===========================================================================

function git_note()
    try
        h = strip(read(`git -C $(dirname(_HERE)) rev-parse HEAD`, String))
        d = strip(read(`git -C $(dirname(_HERE)) status --porcelain`, String))
        return isempty(d) ? "git " * h : "git " * h * " (dirty working tree)"
    catch
        return "no git information available"
    end
end

function trixi_version_string()
    try
        return string(pkgversion(Trixi))
    catch
        return "unknown"
    end
end

function main(argv = ARGS)
    opts = parse_args(argv)

    if opts["self-test"]
        println("Running labelling self-tests (no solver runs)")
        selftest_labelling()
        return 0
    end

    dim = opts["dim"]::Int
    dim in (1, 2) || error("--dim must be 1 or 2")
    nruns = opts["nruns"]::Int
    seed = opts["seed"]::Int
    nsnap = opts["nsnap"]::Int
    outdir = String(opts["out"])
    degrees = parse.(Int, split(String(opts["degrees"]), ","))
    all(3 .<= degrees .<= 7) ||
        error("--degrees must lie in 3..7 (FEATURES.md f10 maps N in 3..7 to 0..1)")

    ncells = opts["elements"]::Int
    ncells == 0 && (ncells = dim == 1 ? 128 : 32)
    ref_levels = opts["ref-levels"]::Int
    # default: exactly 4x the ELEMENT count in both dimensions (see docs/methods.md)
    ref_levels == 0 && (ref_levels = dim == 1 ? 2 : 1)

    families = isempty(String(opts["families"])) ? families_for_dim(dim) :
               split(String(opts["families"]), ",")
    for f in families
        f in families_for_dim(dim) ||
            error("family '$f' is not available for dim = $dim")
    end
    fam_weights = Dict{String, Float64}(String(f) => get(DEFAULT_FAMILY_WEIGHTS,
                                                         String(f), 0.0)
                                        for f in families)

    mkpath(outdir)
    h5path = joinpath(outdir, "ensemble_$(dim)d.h5")
    failpath = joinpath(outdir, "failures.csv")

    extra = Dict{String, Any}("trixi_version" => trixi_version_string(),
                              "generator_git_note" => git_note(),
                              "n_elements" => Int32(ncells),
                              "n_snapshots" => Int32(nsnap),
                              "ref_levels" => Int32(ref_levels),
                              "ref_element_factor" => Int32((2^ref_levels)^dim),
                              "degrees" => join(degrees, ","),
                              "cfl_policy" => opts["cfl"] < 0 ?
                                              "cfl_for_degree (0.5)" :
                                              string(opts["cfl"]),
                              "baseline" => "fixed baseline: flux_ranocha volume flux, " *
                                            "FluxPlusDissipation(flux_ranocha, " *
                                            "DissipationLocalLaxFriedrichs()) surface " *
                                            "flux, SSPRK43 adaptive=false, periodic TreeMesh",
                              "labelling" => "oscillation metric = " *
                                             "(TV(q_coarse) - TV(L2-projected 4x reference)) " *
                                             "/ scale, q = density_pressure")

    store = if opts["append"] && isfile(h5path)
        @info "appending to existing $h5path"
        open_store_append(h5path)
    else
        create_store(h5path; dim = dim, seed = seed, nfeatures = N_FEATURES,
                     extra_attrs = extra)
    end

    if !isfile(failpath)
        open(failpath, "w") do io
            println(io, "run_id,family,degree,ncells,t_end,error")
        end
    end

    verbose = opts["verbose"]::Bool
    verbose && @info "ensemble generation" dim nruns degrees ncells nsnap ref_levels h5path

    nok = 0
    nfail = 0
    t_start = time()

    for run_id in 1:nruns
        # Per-run RNG derived from (seed, run_id) so runs are independent AND
        # any single run can be regenerated in isolation.
        rng = StableRNG(hash((seed, run_id)))
        family = sample_family(rng, dim; weights = fam_weights)
        polydeg = degrees[mod1(run_id, length(degrees))]
        cfl = opts["cfl"] < 0 ? cfl_for_degree(polydeg) : Float64(opts["cfl"])

        local ic
        try
            ic = sample_ic(rng, family, dim; gamma = GAMMA, L = 2.0,
                           xmin = -1.0, ncells_hint = ncells)
        catch err
            nfail += 1
            log_failure(failpath, run_id, family, polydeg, ncells, NaN, err)
            continue
        end

        try
            t_run = @elapsed res = run_one(ic, dim, polydeg, ncells, nsnap,
                                           ref_levels, cfl)
            write_run!(store, res, run_id, ic.family_id, polydeg, dim, ncells)
            nok += 1
            verbose && @printf("run %4d/%4d  %-20s N=%d  t_end=%.4g  %6.1f s  samples=%d\n",
                               run_id, nruns, family, polydeg,
                               ic.t_end, t_run, res.nel * res.nsnap)
        catch err
            nfail += 1
            log_failure(failpath, run_id, family, polydeg, ncells, ic.t_end, err)
            verbose && @warn "run $run_id failed" family polydeg exception = err
        end
    end

    close_store!(store)
    @printf("\nDone: %d succeeded, %d failed, %d samples, %.1f s wall clock\n",
            nok, nfail, store.n, time() - t_start)
    @printf("HDF5: %s\nFailures: %s\n", h5path, failpath)
    return 0
end

function log_failure(path, run_id, family, polydeg, ncells, t_end, err)
    msg = replace(sprint(showerror, err), r"[\r\n,]" => " ")
    length(msg) > 400 && (msg = msg[1:400])
    open(path, "a") do io
        @printf(io, "%d,%s,%d,%d,%.6g,\"%s\"\n", run_id, family, polydeg,
                ncells, t_end, msg)
    end
    return nothing
end

"Flatten one run's (element, snapshot) arrays into the HDF5 column layout."
function write_run!(store::EnsembleStore, res, run_id::Int, family_id::Int8,
                    polydeg::Int, dim::Int, ncells::Int)
    nel = res.nel
    nsnap = res.nsnap
    m = nel * nsnap

    feat = Matrix{Float32}(undef, N_FEATURES, m)
    metric = Vector{Float32}(undef, m)
    araw = Vector{Float32}(undef, m)
    asm = Vector{Float32}(undef, m)
    en = Vector{Float32}(undef, m)
    rid = fill(Int32(run_id), m)
    fam = fill(family_id, m)
    deg = fill(Int8(polydeg), m)
    elm = Vector{Int32}(undef, m)
    tix = Vector{Int16}(undef, m)
    # Periodic ensemble => no boundary elements (see ic_library.jl header).
    bnd = zeros(UInt8, m)

    c = 0
    for k in 1:nsnap, e in 1:nel
        c += 1
        @inbounds for f in 1:N_FEATURES
            feat[f, c] = res.features[f, e, k]
        end
        metric[c] = Float32(res.metric[e, k])
        araw[c] = Float32(res.alpha_raw[e, k])
        asm[c] = Float32(res.alpha_smooth[e, k])
        en[c] = Float32(res.energy[e, k])
        elm[c] = Int32(e)
        tix[c] = Int16(k)
    end

    cols = Dict{String, Any}("label_raw_metric" => metric,
                             "alpha_raw" => araw,
                             "alpha_smooth" => asm,
                             "hg_energy" => en,
                             "meta/run_id" => rid,
                             "meta/family" => fam,
                             "meta/degree" => deg,
                             "meta/element" => elm,
                             "meta/time_index" => tix,
                             "meta/boundary" => bnd)
    append_chunk!(store, feat, cols)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
