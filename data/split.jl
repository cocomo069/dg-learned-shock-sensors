#!/usr/bin/env julia
# =============================================================================
# data/split.jl  --  leakage-safe train/val/test split manifests (stage 3)
#
#   julia --project data/split.jl --h5 data/generated/ensemble_1d.h5 \
#         --out data/splits --seed 20260824 --val-frac 0.2 --train-degrees 3,5
#
# Reads the per-sample metadata of a labelled ensemble HDF5 (produced by
# generate_ensemble.jl then labelling.jl) and writes two manifests whose JSON
# shape matches exactly what training/dataset.py consumes:
#
#   data/splits/split_v1.json         the real, leakage-safe RUN-LEVEL split
#   data/splits/split_leaky_v1.json   a deliberate leaky split, DEMO ONLY
#
# SPLIT POLICY (docs/architecture.md, the labelling rule):
#   * The split is by RUN, never by element. Elements of adjacent time steps of
#     the same run are near-duplicates, so an element-level split leaks and
#     reports a meaningless ~99% accuracy (see the leaky manifest below).
#   * train = random ensembles at the training degrees (default 3, 5),
#     stratified by IC family.
#   * val   = held-out random ensembles at the same degrees (disjoint runs).
#   * test  = the NAMED BENCHMARKS only (Sod, Shu-Osher, ...) at degrees 3..7.
#     Those are NOT part of the randomized ensemble file; they are evaluated
#     through experiments/run_matrix.jl, so test_runs here is empty by design
#     and the benchmark names are listed for the record.
#
# No solver is run: this is pure post-processing of /meta.
# =============================================================================

using Random
using HDF5

const NAMED_BENCHMARKS = ["sod", "shu_osher", "sedov_1d", "sedov_2d",
                          "isentropic_vortex", "riemann2d_cfg3", "double_mach",
                          "forward_step", "kelvin_helmholtz"]

# Frozen family enum, mirroring data/ic_library.jl FAMILY_NAMES (only used to
# label the per-family run counts in the manifest for auditing).
const FAMILY_NAMES = ["random_riemann", "smooth_field", "steep_smooth",
                      "isolated_contact", "superposition",
                      "riemann2d_quadrants", "rotated_riemann2d"]

family_name(id::Integer) = (1 <= id <= length(FAMILY_NAMES)) ?
                           FAMILY_NAMES[id] : "family_$id"

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
const DEFAULTS = Dict{String, Any}("h5" => "",
                                   "out" => "",
                                   "seed" => 20260824,
                                   "val-frac" => 0.2,
                                   "train-degrees" => "3,5",
                                   "dim" => 1)

function parse_args(argv)
    opts = copy(DEFAULTS)
    i = 1
    while i <= length(argv)
        a = argv[i]
        startswith(a, "--") || error("unexpected positional argument: $a")
        key = a[3:end]
        haskey(opts, key) || error("unknown option --$key\nknown: " *
                                   join(sort(collect(keys(opts))), ", "))
        i < length(argv) || error("option --$key requires a value")
        v = argv[i + 1]
        opts[key] = opts[key] isa Int ? parse(Int, v) :
                    opts[key] isa Float64 ? parse(Float64, v) : v
        i += 2
    end
    return opts
end

# ---------------------------------------------------------------------------
# Minimal JSON writer (arrays of ints, scalars, strings) -- no JSON dependency.
# ---------------------------------------------------------------------------
json_val(x::Bool) = x ? "true" : "false"
json_val(x::Integer) = string(x)
json_val(x::AbstractFloat) = isnan(x) ? "null" : string(x)
json_val(::Nothing) = "null"
json_val(x::AbstractString) = "\"" * replace(String(x), "\\" => "\\\\", "\"" => "\\\"") * "\""
json_val(v::AbstractVector) = "[" * join(json_val.(v), ", ") * "]"

function write_manifest(path::AbstractString, entries::Vector{Pair{String, Any}})
    open(path, "w") do io
        println(io, "{")
        for (k, (key, val)) in enumerate(entries)
            comma = k == length(entries) ? "" : ","
            println(io, "  ", json_val(key), ": ", json_val(val), comma)
        end
        println(io, "}")
    end
    return path
end

# ---------------------------------------------------------------------------
# Read per-run (family, degree) from the ensemble metadata.
# ---------------------------------------------------------------------------
function read_run_table(h5path::AbstractString)
    isfile(h5path) || error("split.jl: no such ensemble file $h5path\n" *
                            "Run generate_ensemble.jl (then labelling.jl) first.")
    run_id, family, degree, has_labels, threshold, method =
        h5open(h5path, "r") do fid
            haskey(fid, "meta/run_id") || error("$h5path has no /meta/run_id")
            rid = Int.(read(fid["meta/run_id"]))
            fam = Int.(read(fid["meta/family"]))
            deg = Int.(read(fid["meta/degree"]))
            hl = haskey(fid, "labels")
            a = attributes(fid)
            thr = haskey(a, "label_threshold") ? Float64(read(a["label_threshold"])) : nothing
            mth = haskey(a, "label_threshold_method") ?
                  String(read(a["label_threshold_method"])) : "uncalibrated"
            (rid, fam, deg, hl, thr, mth)
        end
    # first-seen family/degree per run (constant within a run by construction)
    runs = Int[]
    rfam = Dict{Int, Int}()
    rdeg = Dict{Int, Int}()
    for i in eachindex(run_id)
        r = run_id[i]
        if !haskey(rfam, r)
            push!(runs, r)
            rfam[r] = family[i]
            rdeg[r] = degree[i]
        end
    end
    sort!(runs)
    return (runs = runs, family = rfam, degree = rdeg, has_labels = has_labels,
            threshold = threshold, method = method)
end

# ---------------------------------------------------------------------------
# Stratified run-level split.
# ---------------------------------------------------------------------------
"""
    stratified_split(runs, rfam, val_frac, rng) -> (train, val)

Split `runs` into train/val at the RUN level, stratified so each IC family keeps
its `val_frac` share in validation. Deterministic given `rng`.
"""
function stratified_split(runs::Vector{Int}, rfam::Dict{Int, Int}, val_frac::Float64,
                          rng::AbstractRNG)
    train = Int[]
    val = Int[]
    fams = sort(unique(rfam[r] for r in runs))
    for f in fams
        group = sort([r for r in runs if rfam[r] == f])
        shuffle!(rng, group)
        nval = round(Int, val_frac * length(group))
        # keep at least one training run per family when the family is non-trivial
        nval = clamp(nval, 0, max(length(group) - 1, 0))
        append!(val, group[1:nval])
        append!(train, group[(nval + 1):end])
    end
    return sort(train), sort(val)
end

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
function main(argv = ARGS)
    opts = parse_args(argv)
    h5 = String(opts["h5"])
    isempty(h5) && error("split.jl requires --h5 PATH")
    dim = opts["dim"]::Int
    outdir = isempty(String(opts["out"])) ?
             normpath(joinpath(dirname(h5), "..", "splits")) : String(opts["out"])
    mkpath(outdir)

    seed = opts["seed"]::Int
    val_frac = opts["val-frac"]::Float64
    train_degrees = parse.(Int, split(String(opts["train-degrees"]), ","))

    tbl = read_run_table(h5)
    tbl.has_labels ||
        @warn("$h5 has no /labels dataset yet; run labelling.jl before training. " *
              "The split manifest is still valid (it only needs /meta).")

    eligible = [r for r in tbl.runs if tbl.degree[r] in train_degrees]
    isempty(eligible) &&
        error("no runs at the training degrees $(train_degrees) found in $h5")

    rng = MersenneTwister(seed)
    train, val = stratified_split(eligible, tbl.family, val_frac, rng)

    # per-family audit counts
    fam_counts = Dict{String, Vector{Int}}()
    for r in eligible
        fn = family_name(tbl.family[r])
        c = get!(fam_counts, fn, [0, 0])
        r in val ? (c[2] += 1) : (c[1] += 1)   # [train, val]
    end
    fam_summary = join(["$k: train=$(v[1]) val=$(v[2])" for (k, v) in sort(collect(fam_counts))],
                       "; ")

    threshold_val = tbl.threshold === nothing ? NaN : tbl.threshold

    # ---- real, leakage-safe manifest -------------------------------------
    real_entries = Pair{String, Any}[
        "version" => "v1",
        "split_by" => "run_id",
        "note" => "Run-level, leakage-safe split (see docs/methods.md). train/val are DISJOINT " *
                  "random ensembles at the training degrees, stratified by IC family; " *
                  "test = named benchmarks only, evaluated via experiments/run_matrix.jl.",
        "source_h5" => basename(h5),
        "dim" => dim,
        "seed" => seed,
        "val_frac" => val_frac,
        "stratified_by" => "family",
        "train_degrees" => train_degrees,
        "test_degrees" => [3, 4, 5, 6, 7],
        "n_runs_total" => length(tbl.runs),
        "n_runs_eligible" => length(eligible),
        "train_runs" => train,
        "val_runs" => val,
        "test_runs" => Int[],
        "test_benchmarks" => NAMED_BENCHMARKS,
        "label_threshold" => threshold_val,
        "label_threshold_method" => tbl.method,
        "family_counts" => fam_summary,
    ]
    real_path = joinpath(outdir, "split_v1.json")
    write_manifest(real_path, real_entries)

    # ---- deliberate leakage demonstration --------------------------------
    # Element-level leakage via the run-level loader: every validation run also
    # appears in training (val_runs subset of train_runs), so every validation
    # element was seen during training. Val metrics become meaningless (~99-100%).
    # This is the negative control and must NEVER select a model.
    rng_leak = MersenneTwister(seed + 7)
    leak_val = sort(shuffle(rng_leak, copy(eligible))[1:max(1, round(Int, val_frac * length(eligible)))])
    leaky_entries = Pair{String, Any}[
        "version" => "leaky-v1",
        "split_by" => "element_random_LEAKAGE_DEMO_DO_NOT_USE_FOR_RESULTS",
        "leaky" => true,
        "warning" => "LEAKAGE DEMONSTRATION ONLY. val_runs is a SUBSET of " *
                     "train_runs, so validation elements were seen in training and the " *
                     "reported val metrics are meaningless. Never select or report a model " *
                     "trained under this manifest.",
        "source_h5" => basename(h5),
        "dim" => dim,
        "seed" => seed,
        "train_degrees" => train_degrees,
        "test_degrees" => [3, 4, 5, 6, 7],
        "train_runs" => sort(copy(eligible)),
        "val_runs" => leak_val,
        "test_runs" => Int[],
    ]
    leaky_path = joinpath(outdir, "split_leaky_v1.json")
    write_manifest(leaky_path, leaky_entries)

    println("wrote $real_path")
    println("  train_runs=$(length(train)) val_runs=$(length(val)) " *
            "eligible=$(length(eligible)) degrees=$(train_degrees)")
    println("  families: $fam_summary")
    println("  label_threshold=$(threshold_val) ($(tbl.method))")
    println("wrote $leaky_path  (LEAKAGE DEMO: train=$(length(eligible)) " *
            "val=$(length(leak_val)), val subset of train)")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
