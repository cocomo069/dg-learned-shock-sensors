#!/usr/bin/env julia
# =============================================================================
# experiments/run_matrix.jl: LearnedShockCapturing.jl experiment driver
# =============================================================================
#
#   julia --project experiments/run_matrix.jl --phase baselines
#   julia --project experiments/run_matrix.jl --phase matrix --only benchmark=sod
#   julia --project experiments/run_matrix.jl --phase ablations --dry-run
#
# Reads experiments/matrix.toml, enumerates every (phase, benchmark, method,
# degree, mesh) row it implies, skips rows already present in the results CSV,
# runs the rest one at a time inside try/catch, and appends one tidy row per run
# to experiments/results/results.csv.
#
# Contracts this file codes against (do NOT wait for them to exist; a missing
# piece degrades to NaN + a logged note rather than an error):
#   * elixirs/common.jl -> MethodConfig(...), run_elixir(benchmark, config; outdir)
#   * src/entropy_callback.jl -> <outdir>/entropy_audit.csv
#                                     <outdir>/entropy_audit.summary.csv
#   * src/alpha_recorder.jl   -> <outdir>/alpha.h5  (/t, /alpha, /x_centroids)
#   * reference/cpp          -> reference/exact/{bench}_{n}_{scheme}.csv (x,rho,u,p)
#   * training               -> training/runs/<name>/weights.json
#
# Frozen output schema, see the RESULT_COLUMNS constant. Nothing may be
# inserted, removed or reordered without bumping RESULTS_SCHEMA_VERSION and
# regenerating every figure.
#
# This is the CPU-hungry part of the project: the full matrix needs hundreds of
# CPU-hours, so run the heavy phases on a free machine.
# =============================================================================

const RESULTS_SCHEMA_VERSION = 1

const RESULT_COLUMNS = [
    "run_id", "phase", "method", "benchmark", "dim", "degree", "cells", "cfl",
    "completed", "fail_reason", "t_final",
    "l1_rho", "l2_rho", "tv_rho", "overshoot", "undershoot",
    "alpha_mean", "alpha_max_seen", "flagged_frac", "false_positive_frac",
    "entropy_cum", "entropy_max_violation", "entropy_n_violations",
    "walltime_s", "dof", "n_steps", "indicator_time_s",
    "seed", "julia_threads", "timestamp",
]

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

# -----------------------------------------------------------------------------
# TOML.  The stdlib `TOML` package is not a declared dependency of the project
# environment, so fall back to `Base.TOML`, which is always available (Pkg uses
# it).  Both return a plain Dict{String,Any}.
# -----------------------------------------------------------------------------
const _HAS_TOML_STDLIB = try
    @eval import TOML
    true
catch
    false
end

function toml_parsefile(path::AbstractString)
    if _HAS_TOML_STDLIB
        return Base.invokelatest(getfield(Main, :TOML).parsefile, path)
    end
    return Base.TOML.parsefile(Base.TOML.Parser(), path)
end

# =============================================================================
# 1. CLI
# =============================================================================

const USAGE = """
run_matrix.jl: LearnedShockCapturing experiment driver

  julia --project experiments/run_matrix.jl --phase PHASE [options]

Options
  --phase NAME          phase from [phases] in matrix.toml (required)
  --only KEY=VALUE      restrict the enumeration; repeatable. Keys:
                          benchmark=sod          method=hg_classical
                          degree=5               cells=200
                          mesh=6                 ablation=positivity_on
                        Comma-separated values are OR-ed: --only degree=3,5
  --dry-run             enumerate and print; touch nothing, load no solver
  --retry-failed        also re-run rows already in the CSV with completed=false
  --force               re-run every enumerated row, ignoring the CSV
  --max-runs N          stop after N executed runs (useful for a timed window)
  --matrix PATH         default experiments/matrix.toml
  --results PATH        default experiments/results/results.csv
  --outroot PATH        default experiments/results/raw
  --list-phases         print the phases and their advertised CPU cost, exit
  --help

Restartability: a row is identified by run_id. If run_id is already in the
results CSV the run is skipped, so an interrupted phase resumes by rerunning
the exact same command.
"""

mutable struct Options
    phase::String
    only::Dict{String,Vector{String}}
    dryrun::Bool
    retry_failed::Bool
    force::Bool
    max_runs::Int
    matrix::String
    results::String
    outroot::String
    list_phases::Bool
end

function parse_args(argv)
    o = Options("", Dict{String,Vector{String}}(), false, false, false, typemax(Int),
                joinpath(REPO_ROOT, "experiments", "matrix.toml"),
                joinpath(REPO_ROOT, "experiments", "results", "results.csv"),
                joinpath(REPO_ROOT, "experiments", "results", "raw"),
                false)
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--help" || a == "-h"
            print(USAGE); exit(0)
        elseif a == "--phase"
            o.phase = argv[i += 1]
        elseif startswith(a, "--phase=")
            o.phase = a[9:end]
        elseif a == "--only"
            push_only!(o, argv[i += 1])
        elseif startswith(a, "--only=")
            push_only!(o, a[8:end])
        elseif a == "--dry-run"
            o.dryrun = true
        elseif a == "--retry-failed"
            o.retry_failed = true
        elseif a == "--force"
            o.force = true
        elseif a == "--max-runs"
            o.max_runs = parse(Int, argv[i += 1])
        elseif a == "--matrix"
            o.matrix = argv[i += 1]
        elseif a == "--results"
            o.results = argv[i += 1]
        elseif a == "--outroot"
            o.outroot = argv[i += 1]
        elseif a == "--list-phases"
            o.list_phases = true
        else
            println(stderr, "unknown argument: $a\n"); print(stderr, USAGE); exit(2)
        end
        i += 1
    end
    return o
end

function push_only!(o::Options, kv::AbstractString)
    occursin('=', kv) || (println(stderr, "--only expects KEY=VALUE, got '$kv'"); exit(2))
    k, v = split(kv, '=', limit = 2)
    vals = String.(split(v, ','))
    append!(get!(o.only, String(k), String[]), vals)
    return o
end

only_allows(o::Options, key::AbstractString, value) =
    !haskey(o.only, key) || string(value) in o.only[key]

# =============================================================================
# 2. Matrix expansion
# =============================================================================

Base.@kwdef struct RunSpec
    run_id::String
    phase::String
    tag::String              # ablation name / explicit-run label, "" if neither
    method::String
    benchmark::String
    dim::Int
    degree::Int
    mesh_kind::String        # "cells" | "refinement"
    mesh_value::Int
    cells::Int               # element count (the CSV `cells` column)
    dof::Int
    cfl::Float64
    t_final::Float64
    weights_path::String
    extra::Dict{String,Any}
    reference::String
    ref_scheme::String
    smooth::Bool
    cut_axis::Int
    cut_value::Float64
    alpha_min::Float64
    seed::Int
    n_sample::Int
    skip_if_weights_missing::Bool
end

element_count(dim, mesh_kind, mesh_value, n_trees) =
    mesh_kind == "cells" ? mesh_value : n_trees * (2^mesh_value)^dim

sanitize_id(s) = replace(string(s), r"[^A-Za-z0-9_.-]" => "-")

function make_run_id(phase, tag, benchmark, method, degree, mesh_value, cells)
    head = isempty(tag) ? phase : string(phase, ".", sanitize_id(tag))
    return string(head, "__", benchmark, "__", method,
                  "__N", degree, "__L", mesh_value, "__C", cells)
end

"Merge b into a copy of a (b wins)."
function merged(a::AbstractDict, b)
    out = Dict{String,Any}(string(k) => v for (k, v) in a)
    if b isa AbstractDict
        for (k, v) in b
            out[string(k)] = v
        end
    end
    return out
end

function weights_for(method::AbstractString, defaults)
    w = get(defaults, "weights", Dict{String,Any}())
    p = get(w, method, "")
    isempty(p) && return ""
    return isabspath(p) ? p : joinpath(REPO_ROOT, p)
end

"""
    build_runspec(cfg, phase, bench_name, method, degree, mesh_value; ...)

Assemble one RunSpec from the global defaults, the benchmark table and the
per-phase / per-ablation overrides.
"""
function build_runspec(cfg, phase, bench_name, method, degree, mesh_value;
                       tag = "", extra_override = Dict{String,Any}(),
                       t_final_override = nothing, cfl_override = nothing,
                       skip_if_weights_missing = false)
    defaults = cfg["defaults"]
    b = cfg["benchmarks"][bench_name]

    dim        = Int(b["dim"])
    mesh_kind  = String(get(b, "mesh_kind", "cells"))
    n_trees    = Int(get(b, "n_trees", 1))
    cells      = element_count(dim, mesh_kind, mesh_value, n_trees)
    dof        = cells * (degree + 1)^dim

    cfl = Float64(cfl_override === nothing ?
                  get(b, "cfl", get(defaults, "cfl", 0.5)) : cfl_override)
    t_final = Float64(t_final_override === nothing ? b["t_final"] : t_final_override)

    # `extra` carries everything the elixir layer needs that is not part of the
    # MethodConfig positional/keyword surface: baseline knobs and ablation flags.
    extra = Dict{String,Any}(
        "volume_flux"        => get(defaults, "volume_flux", "flux_ranocha"),
        "surface_flux"       => get(defaults, "surface_flux", "flux_ranocha_lax_friedrichs"),
        "time_integrator"    => get(defaults, "time_integrator", "SSPRK43"),
        "gamma"              => get(defaults, "gamma", 1.4),
        "alpha_max"          => get(defaults, "alpha_max", 0.5),
        "alpha_min"          => get(defaults, "alpha_min", 0.001),
        "alpha_smooth"       => get(defaults, "alpha_smooth", true),
        # NOTE: "positivity" is deliberately NOT seeded from the global default here.
        # The Zhang-Shu limiter is method-intrinsic for the Persson-Peraire viscosity
        # route (it must survive the first high-degree step, where the sensor reads
        # nu = 0 because the initial discontinuity sits exactly on an element
        # interface), so common.jl's build_stage_limiter defaults it ON for viscosity
        # methods and OFF otherwise. The positivity_on/off ABLATIONS still set it
        # explicitly via extra_override below, which wins.
        "gradient_variables" => get(defaults, "gradient_variables", "conservative"),
        "seed"               => get(defaults, "seed", 0),
        "n_alpha_records"    => get(defaults, "n_alpha_records", 100),
        "save_snapshot"      => get(defaults, "save_snapshot", true),
        "benchmark"          => bench_name,
        "dim"                => dim,
        "n_trees"            => n_trees,
    )
    extra = merged(extra, extra_override)

    return RunSpec(
        run_id     = make_run_id(phase, tag, bench_name, method, degree, mesh_value, cells),
        phase      = phase,
        tag        = String(tag),
        method     = String(method),
        benchmark  = String(bench_name),
        dim        = dim,
        degree     = Int(degree),
        mesh_kind  = mesh_kind,
        mesh_value = Int(mesh_value),
        cells      = cells,
        dof        = dof,
        cfl        = cfl,
        t_final    = t_final,
        weights_path = weights_for(method, defaults),
        extra      = extra,
        reference  = String(get(b, "reference", "none")),
        ref_scheme = String(get(b, "ref_scheme", "exact")),
        smooth     = Bool(get(b, "smooth", false)),
        cut_axis   = Int(get(b, "cut_axis", 1)),
        cut_value  = Float64(get(b, "cut_value", 0.0)),
        alpha_min  = Float64(extra["alpha_min"]),
        seed       = Int(extra["seed"]),
        n_sample   = Int(get(defaults, "n_sample", 4000)),
        skip_if_weights_missing = skip_if_weights_missing,
    )
end

"Expand a filter-form selection (benchmarks / methods / degrees / mesh_index)."
function expand_filter(cfg, phase, sel; tag = "", extra_override = Dict{String,Any}(),
                       cfl_override = nothing)
    runs = RunSpec[]
    all_benchmarks = collect(keys(cfg["benchmarks"]))
    bench_names = if haskey(sel, "benchmarks")
        String.(sel["benchmarks"])
    elseif get(sel, "all", false)
        sort(all_benchmarks)
    else
        error("phase/ablation '$phase$(isempty(tag) ? "" : "."*tag)' declares neither " *
              "`benchmarks` nor `all = true` nor explicit `runs`")
    end
    excl = Set(String.(get(sel, "exclude_benchmarks", String[])))

    for bn in bench_names
        bn in excl && continue
        haskey(cfg["benchmarks"], bn) ||
            error("unknown benchmark '$bn' referenced by phase '$phase'")
        b = cfg["benchmarks"][bn]
        methods = String.(haskey(sel, "methods") ? sel["methods"] :
                          get(b, "methods", cfg["defaults"]["methods"]["all"]))
        degrees = Int.(haskey(sel, "degrees") ? sel["degrees"] : b["degrees"])
        mesh_all = Int.(b["mesh"])
        mesh_vals = if haskey(sel, "mesh")
            Int.(sel["mesh"])
        elseif haskey(sel, "mesh_index")
            [mesh_all[i] for i in Int.(sel["mesh_index"]) if 1 <= i <= length(mesh_all)]
        else
            mesh_all
        end
        for m in methods, d in degrees, mv in mesh_vals
            push!(runs, build_runspec(cfg, phase, bn, m, d, mv;
                                      tag = tag, extra_override = extra_override,
                                      t_final_override = get(sel, "t_final", nothing),
                                      cfl_override = cfl_override))
        end
    end
    return runs
end

"Expand a phase into RunSpecs (explicit `runs`, ablation list, or filter form)."
function expand_phase(cfg, phase::AbstractString)
    haskey(cfg, "phases") && haskey(cfg["phases"], phase) ||
        error("no phase '$phase' in the matrix; try --list-phases")
    ph = cfg["phases"][phase]
    runs = RunSpec[]

    # (a) explicit [[phases.NAME.runs]]
    if haskey(ph, "runs")
        for r in ph["runs"]
            bn = String(r["benchmark"])
            haskey(cfg["benchmarks"], bn) || error("unknown benchmark '$bn' in phase '$phase'")
            b = cfg["benchmarks"][bn]
            methods = String.(get(r, "methods", get(b, "methods", cfg["defaults"]["methods"]["all"])))
            degrees = Int.(get(r, "degrees", b["degrees"]))
            mesh_vals = Int.(get(r, "mesh", b["mesh"]))
            tag = String(get(r, "label", ""))
            for m in methods, d in degrees, mv in mesh_vals
                push!(runs, build_runspec(cfg, phase, bn, m, d, mv;
                        tag = tag,
                        extra_override = get(r, "extra", Dict{String,Any}()),
                        t_final_override = get(r, "t_final", nothing),
                        cfl_override = get(r, "cfl", nothing),
                        skip_if_weights_missing = Bool(get(r, "skip_if_weights_missing", false))))
            end
        end
    end

    # (b) ablation list
    if haskey(ph, "use_ablations")
        abl = get(cfg, "ablations", Dict{String,Any}())
        for name in String.(ph["use_ablations"])
            haskey(abl, name) || error("phase '$phase' names unknown ablation '$name'")
            a = abl[name]
            append!(runs, expand_filter(cfg, phase, a;
                        tag = name,
                        extra_override = get(a, "extra", Dict{String,Any}()),
                        cfl_override = get(a, "cfl", nothing)))
        end
    end

    # (c) filter form
    if !haskey(ph, "runs") && !haskey(ph, "use_ablations")
        append!(runs, expand_filter(cfg, phase, ph))
    end

    # De-duplicate on run_id, first occurrence wins.
    seen = Set{String}()
    uniq = RunSpec[]
    for r in runs
        r.run_id in seen && continue
        push!(seen, r.run_id)
        push!(uniq, r)
    end
    return uniq
end

apply_only(o::Options, runs) = filter(runs) do r
    only_allows(o, "benchmark", r.benchmark) &&
    only_allows(o, "method",    r.method)    &&
    only_allows(o, "degree",    r.degree)    &&
    only_allows(o, "cells",     r.cells)     &&
    only_allows(o, "mesh",      r.mesh_value) &&
    only_allows(o, "ablation",  r.tag)
end

# =============================================================================
# 3. Results CSV
# =============================================================================
#
# fail_reason is sanitized (commas, quotes and newlines -> ';', 240 chars max)
# so the file is parseable by a naive split(',') in Julia and by pandas without
# quoting rules.  Frozen decision.

csv_escape(x) = replace(replace(replace(string(x), r"[\r\n]+" => " "),
                                "," => ";"), "\"" => "'")

function fmt_num(x)
    x === nothing && return "NaN"
    if x isa Integer
        return string(x)
    elseif x isa AbstractFloat
        isnan(x) && return "NaN"
        isinf(x) && return (x > 0 ? "Inf" : "-Inf")
        return string(Float64(x))
    end
    return csv_escape(x)
end

function ensure_results_file(path)
    mkpath(dirname(path))
    if !isfile(path)
        open(path, "w") do io
            println(io, join(RESULT_COLUMNS, ","))
        end
        @info "created results file with schema v$RESULTS_SCHEMA_VERSION" path
    end
    return path
end

"Return (all_run_ids, failed_run_ids) from an existing results CSV."
function existing_run_ids(path)
    all_ids, failed = Set{String}(), Set{String}()
    isfile(path) || return all_ids, failed
    icomp = findfirst(==("completed"), RESULT_COLUMNS)
    open(path, "r") do io
        header = readline(io)
        startswith(header, "run_id") || @warn "results CSV header is not the frozen schema" path
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            id = String(f[1])
            push!(all_ids, id)
            if length(f) >= icomp && lowercase(strip(f[icomp])) in ("false", "0")
                push!(failed, id)
            end
        end
    end
    return all_ids, failed
end

function append_row(path, row::AbstractDict)
    open(path, "a") do io
        println(io, join((fmt_num(get(row, c, "NaN")) for c in RESULT_COLUMNS), ","))
        flush(io)
    end
end

timestamp_now() = Libc.strftime("%Y-%m-%dT%H:%M:%S", time())

# =============================================================================
# 4. Lazy heavy imports
# =============================================================================
# Nothing below is loaded in --dry-run mode: `using Trixi` + elixir compilation
# costs minutes, and the whole point of a dry run is to be instant.

const HEAVY_LOADED = Ref(false)

function load_heavy!()
    HEAVY_LOADED[] && return
    @info "loading HDF5 + Trixi + elixirs/common.jl (first call precompiles; minutes)"
    @eval Main using HDF5
    common = joinpath(REPO_ROOT, "elixirs", "common.jl")
    isfile(common) || error("elixirs/common.jl not found at $common")
    Base.include(Main, common)
    for sym in (:MethodConfig, :run_elixir)
        isdefined(Main, sym) ||
            error("elixirs/common.jl does not define `$sym`; the contract changed")
    end
    HEAVY_LOADED[] = true
    return
end

# invokelatest: on Julia 1.12 and later a binding created by the include above is newer than this running code.
M(sym::Symbol) = Base.invokelatest(getfield, Main, sym)
call(f, args...; kw...) = Base.invokelatest(f, args...; kw...)

"Fetch `key` from a Dict/NamedTuple/struct diagnostics object, else `default`."
function dget(d, key::Symbol, default)
    try
        if d isa AbstractDict
            haskey(d, key) && return d[key]
            haskey(d, String(key)) && return d[String(key)]
            return default
        end
        hasproperty(d, key) && return getproperty(d, key)
    catch
    end
    return default
end

# =============================================================================
# 5. Metrics
# =============================================================================

nanmean(v) = isempty(v) ? NaN : sum(v) / length(v)

# --- exact Riemann solver (Toro ch. 4), pure Julia, used only as the Sod
# --- fallback when reference/exact/sod_*_exact.csv is absent. -----------------

function _riemann_pressure(rL, uL, pL, rR, uR, pR, γ)
    aL, aR = sqrt(γ * pL / rL), sqrt(γ * pR / rR)
    GL, GR = 2 / ((γ + 1) * rL), 2 / ((γ + 1) * rR)
    BL, BR = (γ - 1) / (γ + 1) * pL, (γ - 1) / (γ + 1) * pR
    f(p, r, pk, a, G, B) = p > pk ?
        (p - pk) * sqrt(G / (p + B)) :
        2a / (γ - 1) * ((p / pk)^((γ - 1) / (2γ)) - 1)
    fd(p, r, pk, a, G, B) = p > pk ?
        sqrt(G / (B + p)) * (1 - (p - pk) / (2 * (B + p))) :
        1 / (r * a) * (p / pk)^(-(γ + 1) / (2γ))
    # two-rarefaction initial guess, clamped positive
    ppv = max(1e-8, 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rL + rR) * (aL + aR))
    p = ppv
    for _ in 1:100
        F  = f(p, rL, pL, aL, GL, BL) + f(p, rR, pR, aR, GR, BR) + (uR - uL)
        FD = fd(p, rL, pL, aL, GL, BL) + fd(p, rR, pR, aR, GR, BR)
        pnew = p - F / FD
        pnew = max(pnew, 1e-10)
        abs(pnew - p) / (0.5 * (pnew + p)) < 1e-12 && (p = pnew; break)
        p = pnew
    end
    u = 0.5 * (uL + uR) + 0.5 * (f(p, rR, pR, aR, GR, BR) - f(p, rL, pL, aL, GL, BL))
    return p, u
end

"Sample the exact solution of a Riemann problem at self-similar coordinate s = (x-x0)/t."
function exact_riemann_sample(s, rL, uL, pL, rR, uR, pR, γ, pstar, ustar)
    aL, aR = sqrt(γ * pL / rL), sqrt(γ * pR / rR)
    if s <= ustar                                  # left of the contact
        if pstar > pL                              # left shock
            SL = uL - aL * sqrt((γ + 1) / (2γ) * pstar / pL + (γ - 1) / (2γ))
            s <= SL && return (rL, uL, pL)
            rs = rL * ((pstar / pL + (γ - 1) / (γ + 1)) /
                       ((γ - 1) / (γ + 1) * pstar / pL + 1))
            return (rs, ustar, pstar)
        else                                       # left rarefaction
            SHL = uL - aL
            s <= SHL && return (rL, uL, pL)
            astar = aL * (pstar / pL)^((γ - 1) / (2γ))
            STL = ustar - astar
            if s >= STL
                return (rL * (pstar / pL)^(1 / γ), ustar, pstar)
            end
            uf = 2 / (γ + 1) * (aL + (γ - 1) / 2 * uL + s)
            af = 2 / (γ + 1) * (aL + (γ - 1) / 2 * (uL - s))
            return (rL * (af / aL)^(2 / (γ - 1)), uf, pL * (af / aL)^(2γ / (γ - 1)))
        end
    else                                           # right of the contact
        if pstar > pR                              # right shock
            SR = uR + aR * sqrt((γ + 1) / (2γ) * pstar / pR + (γ - 1) / (2γ))
            s >= SR && return (rR, uR, pR)
            rs = rR * ((pstar / pR + (γ - 1) / (γ + 1)) /
                       ((γ - 1) / (γ + 1) * pstar / pR + 1))
            return (rs, ustar, pstar)
        else                                       # right rarefaction
            SHR = uR + aR
            s >= SHR && return (rR, uR, pR)
            astar = aR * (pstar / pR)^((γ - 1) / (2γ))
            STR = ustar + astar
            if s <= STR
                return (rR * (pstar / pR)^(1 / γ), ustar, pstar)
            end
            uf = 2 / (γ + 1) * (-aR + (γ - 1) / 2 * uR + s)
            af = 2 / (γ + 1) * (aR - (γ - 1) / 2 * (uR - s))
            return (rR * (af / aR)^(2 / (γ - 1)), uf, pR * (af / aR)^(2γ / (γ - 1)))
        end
    end
end

function exact_riemann_density(xs, t, rp::AbstractDict, γ)
    rL, uL, pL = Float64(rp["rho_left"]),  Float64(rp["u_left"]),  Float64(rp["p_left"])
    rR, uR, pR = Float64(rp["rho_right"]), Float64(rp["u_right"]), Float64(rp["p_right"])
    x0 = Float64(get(rp, "x0", 0.5))
    pstar, ustar = _riemann_pressure(rL, uL, pL, rR, uR, pR, γ)
    return [exact_riemann_sample((x - x0) / max(t, 1e-14), rL, uL, pL, rR, uR, pR,
                                 γ, pstar, ustar)[1] for x in xs]
end

# --- reference CSV lookup ----------------------------------------------------

"""
Find reference/exact/{bench}_{n}_{scheme}.csv with the largest n.
Returns the path or "" if none exists.
"""
function find_reference_csv(bench, scheme)
    dir = joinpath(REPO_ROOT, "reference", "exact")
    isdir(dir) || return ""
    # Match "<bench>_<n>_<scheme>.csv" with plain string ops (filenames are ASCII);
    # a dynamically-built Regex here proved brittle. Pick the largest n.
    prefix = bench * "_"
    suffix = "_" * scheme * ".csv"
    best, bestn = "", -1
    for f in readdir(dir)
        (startswith(f, prefix) && endswith(f, suffix)) || continue
        numstr = f[(length(prefix) + 1):(length(f) - length(suffix))]
        n = tryparse(Int, numstr)
        n === nothing && continue
        # NB: `(best, bestn = a, b)` inside parens is a 3-tuple, NOT tuple assignment,
        # so update both explicitly.
        if n > bestn
            best = joinpath(dir, f)
            bestn = n
        end
    end
    return best
end

"Read an (x,rho,u,p) reference CSV -> (x::Vector, rho::Vector)."
function read_reference_csv(path)
    xs, rs = Float64[], Float64[]
    open(path, "r") do io
        header = split(strip(readline(io)), ',')
        ix = findfirst(h -> lowercase(strip(h)) == "x", header)
        ir = findfirst(h -> lowercase(strip(h)) == "rho", header)
        (ix === nothing || ir === nothing) && error("$path lacks x/rho columns")
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            length(f) < max(ix, ir) && continue
            push!(xs, parse(Float64, f[ix]))
            push!(rs, parse(Float64, f[ir]))
        end
    end
    p = sortperm(xs)
    return xs[p], rs[p]
end

# --- sampling / interpolation ------------------------------------------------

function lininterp(xs::AbstractVector, ys::AbstractVector, xq)
    n = length(xs)
    n == 0 && return NaN
    xq <= xs[1] && return ys[1]
    xq >= xs[n] && return ys[n]
    k = searchsortedlast(xs, xq)
    k = clamp(k, 1, n - 1)
    dx = xs[k+1] - xs[k]
    dx == 0 && return ys[k]
    θ = (xq - xs[k]) / dx
    return (1 - θ) * ys[k] + θ * ys[k+1]
end

"Sort scattered (x,y) and resample onto n uniform points spanning [xmin,xmax]."
function resample_uniform(x, y, n; xmin = nothing, xmax = nothing)
    p = sortperm(x)
    xs, ys = x[p], y[p]
    a = xmin === nothing ? first(xs) : xmin
    b = xmax === nothing ? last(xs)  : xmax
    xg = collect(range(a, b; length = n))
    return xg, [lininterp(xs, ys, xq) for xq in xg]
end

# --- nodal extraction --------------------------------------------------------

"""
    density_profile(Trixi, sol, semi, spec)

Final-time density on a 1D line: the whole domain in 1D, the `cut_value`
row of nodes in 2D.  Returns (x_scattered, rho_scattered).
"""
function density_profile(Trixi, sol, semi, spec::RunSpec)
    u_ode = sol.u[end]
    u = call(Trixi.wrap_array, u_ode, semi)
    nc = semi.cache.elements.node_coordinates
    if spec.dim == 1
        nnodes, nelem = size(u, 2), size(u, 3)
        xs = Vector{Float64}(undef, nnodes * nelem)
        rs = similar(xs)
        k = 0
        for e in 1:nelem, i in 1:nnodes
            k += 1
            xs[k] = nc[1, i, e]
            rs[k] = u[1, i, e]
        end
        return xs, rs
    else
        nnodes, nelem = size(u, 2), size(u, 4)
        xs, rs = Float64[], Float64[]
        yc = spec.cut_value
        for e in 1:nelem
            ymin = minimum(@view nc[2, :, :, e])
            ymax = maximum(@view nc[2, :, :, e])
            (ymin - 1e-12 <= yc <= ymax + 1e-12) || continue
            jstar, best = 1, Inf
            for j in 1:nnodes
                d = abs(nc[2, 1, j, e] - yc)
                if d < best; best = d; jstar = j; end
            end
            for i in 1:nnodes
                push!(xs, nc[1, i, jstar, e])
                push!(rs, u[1, i, jstar, e])
            end
        end
        isempty(xs) && @warn "no elements intersect the y = $yc cut" run_id = spec.run_id
        return xs, rs
    end
end

"Per-element inverse Jacobian, tolerating both the Vector and the nodal-array layout."
function invjac_at(invj, e, idx...)
    return ndims(invj) == 1 ? invj[e] : invj[idx..., e]
end

"""
    quadrature_errors(Trixi, u, uref, semi, dim)

L1 and L2 density errors normalized by the domain volume, using the collocated
LGL quadrature.  This is the norm used for the vortex convergence study, the
uniform-grid sampler would pollute the observed order.
"""
function quadrature_errors(Trixi, u, uref, semi, dim)
    dg = semi.solver
    w = dg.basis.weights
    invj = semi.cache.elements.inverse_jacobian
    l1 = 0.0; l2 = 0.0; vol = 0.0
    if dim == 1
        nnodes, nelem = size(u, 2), size(u, 3)
        for e in 1:nelem, i in 1:nnodes
            dv = w[i] / invjac_at(invj, e, i)
            d = u[1, i, e] - uref[1, i, e]
            l1 += dv * abs(d); l2 += dv * d^2; vol += dv
        end
    else
        nnodes, nelem = size(u, 2), size(u, 4)
        for e in 1:nelem, j in 1:nnodes, i in 1:nnodes
            dv = w[i] * w[j] / invjac_at(invj, e, i, j)
            d = u[1, i, j, e] - uref[1, i, j, e]
            l1 += dv * abs(d); l2 += dv * d^2; vol += dv
        end
    end
    vol <= 0 && return NaN, NaN
    return l1 / vol, sqrt(l2 / vol)
end

# --- entropy audit -----------------------------------------------------------

"Read entropy_audit.summary.csv written by EntropyAuditCallback (W1)."
function read_entropy_summary(outdir)
    out = (cum = NaN, maxviol = NaN, nviol = NaN)
    # save_audit writes "<audit_path>.summary.csv"; run_elixir's audit_path is
    # "entropy_audit.csv", so the summary file is "entropy_audit.csv.summary.csv".
    path = joinpath(outdir, "entropy_audit.csv.summary.csv")
    isfile(path) || return out
    try
        lines = filter(!isempty, strip.(readlines(path)))
        length(lines) < 2 && return out
        hdr = lowercase.(strip.(split(lines[1], ',')))
        val = strip.(split(lines[2], ','))
        get_(name) = begin
            i = findfirst(==(name), hdr)
            i === nothing || i > length(val) ? NaN : something(tryparse(Float64, val[i]), NaN)
        end
        return (cum = get_("cum_dissipation"),
                maxviol = get_("max_violation"),
                nviol = get_("n_violations"))
    catch e
        @warn "could not parse entropy summary" path exception = e
        return out
    end
end

# --- alpha statistics --------------------------------------------------------

"Read alpha.h5 (/t, /alpha (nt,nelem), /x_centroids) and reduce it."
function read_alpha_stats(outdir, alpha_min)
    out = (mean = NaN, maxseen = NaN, flagged = NaN)
    # run_elixir writes the alpha history as "alpha_history.h5" (save_alpha).
    path = joinpath(outdir, "alpha_history.h5")
    isfile(path) || return out
    try
        h5 = M(:HDF5)
        f = call(h5.h5open, path, "r")
        local a
        try
            a = read(f["alpha"])
        finally
            close(f)
        end
        isempty(a) && return out
        v = vec(Float64.(a))
        return (mean = nanmean(v), maxseen = maximum(v),
                flagged = count(>(alpha_min), v) / length(v))
    catch e
        @warn "could not read alpha.h5" path exception = e
        return out
    end
end

# --- indicator microbenchmark ------------------------------------------------

function find_indicator(semi, diagnostics)
    ind = dget(diagnostics, :indicator, nothing)
    ind === nothing || return ind
    try
        vi = semi.solver.volume_integral
        for f in (:indicator, :limiter)
            hasproperty(vi, f) && return getproperty(vi, f)
        end
    catch
    end
    return nothing
end

"""
    indicator_time(Trixi, sol, semi, diagnostics; n = 100)

Seconds **per evaluation** of the indicator callable alone, averaged over `n`
calls after one warm-up call.  Frozen convention: per-evaluation, not total.
Returns NaN when the method has no exposed indicator (e.g. a pure viscosity
route whose sensor lives inside the parabolic term and is not reachable).
"""
function indicator_time(Trixi, sol, semi, diagnostics; n = 100)
    ind = find_indicator(semi, diagnostics)
    ind === nothing && return NaN
    try
        u = call(Trixi.wrap_array, sol.u[end], semi)
        mesh, equations, dg, cache = call(Trixi.mesh_equations_solver_cache, semi)
        call(ind, u, mesh, equations, dg, cache)             # warm up / compile
        t = @elapsed for _ in 1:n
            Base.invokelatest(ind, u, mesh, equations, dg, cache)
        end
        return t / n
    catch e
        @warn "indicator microbenchmark failed" exception = e
        return NaN
    end
end

# --- snapshot ----------------------------------------------------------------

"""
Dump the final state on the nodes plus the sampled 1D cut used by the figure
scripts.  Schema (frozen, consumed by figures/scripts/*.py):

  /u                  (nvars, nnodes[, nnodes], nelements)  conservative vars
  /node_coordinates   (dim,   nnodes[, nnodes], nelements)
  /x_cut, /rho_cut            uniform-grid density profile on the cut line
  /rho_ref_cut                reference on the same grid (all-NaN if none)
  /t                          scalar final time
  attrs: run_id, benchmark, method, degree, cells, dim, cut_value
"""
function write_snapshot(outdir, spec::RunSpec, u, nc, xg, rg, refg, t)
    path = joinpath(outdir, "snapshot.h5")
    try
        h5 = M(:HDF5)
        f = call(h5.h5open, path, "w")
        try
            f["u"] = Array{Float64}(u)
            f["node_coordinates"] = Array{Float64}(nc)
            f["x_cut"] = collect(Float64, xg)
            f["rho_cut"] = collect(Float64, rg)
            f["rho_ref_cut"] = collect(Float64, refg)
            f["t"] = Float64(t)
            at = call(h5.attributes, f)
            at["run_id"] = spec.run_id
            at["benchmark"] = spec.benchmark
            at["method"] = spec.method
            at["degree"] = spec.degree
            at["cells"] = spec.cells
            at["dim"] = spec.dim
            at["cut_value"] = spec.cut_value
            at["schema_version"] = RESULTS_SCHEMA_VERSION
        finally
            close(f)
        end
    catch e
        @warn "snapshot dump failed" path exception = e
    end
    return path
end

# --- the metric bundle -------------------------------------------------------

"""
    solution_metrics(Trixi, sol, semi, spec, cfg, outdir)

Everything derived from the final state: (l1, l2, tv, over, under).
Any piece that cannot be computed degrades to NaN with a logged note; the run
is still recorded as completed.
"""
function solution_metrics(Trixi, sol, semi, spec::RunSpec, cfg, outdir)
    l1 = l2 = tv = over = under = NaN
    xs, rs = density_profile(Trixi, sol, semi, spec)
    isempty(xs) && return (l1, l2, tv, over, under)

    xg, rg = resample_uniform(xs, rs, spec.n_sample)
    tv = sum(abs, diff(rg))

    refg = fill(NaN, length(xg))
    γ = Float64(get(cfg["defaults"], "gamma", 1.4))

    if spec.reference == "analytic_ic"
        # Exact solution = the elixir's initial_condition evaluated at t_final
        # (Trixi ICs are functions of (x, t)).  Norms use LGL quadrature.
        try
            uref_ode = call(Trixi.compute_coefficients, spec.t_final, semi)
            uref = call(Trixi.wrap_array, uref_ode, semi)
            u    = call(Trixi.wrap_array, sol.u[end], semi)
            l1, l2 = quadrature_errors(Trixi, u, uref, semi, spec.dim)
            xr, rr = density_profile_from(Trixi, uref, semi, spec)
            _, refg = resample_uniform(xr, rr, spec.n_sample;
                                       xmin = first(xg), xmax = last(xg))
        catch e
            @warn "analytic reference failed" run_id = spec.run_id exception = e
        end
    elseif spec.reference in ("exact_csv", "fine_csv")
        path = find_reference_csv(spec.benchmark, spec.ref_scheme)
        if !isempty(path)
            try
                xr, rr = read_reference_csv(path)
                refg = [lininterp(xr, rr, xq) for xq in xg]
            catch e
                @warn "reference CSV unreadable" path exception = e
            end
        elseif spec.benchmark == "sod" &&
               haskey(cfg["benchmarks"]["sod"], "riemann")
            @info "no reference/exact CSV for sod; using the inline exact Riemann evaluator" run_id = spec.run_id
            try
                refg = exact_riemann_density(xg, spec.t_final,
                                             cfg["benchmarks"]["sod"]["riemann"], γ)
            catch e
                @warn "inline exact Riemann evaluator failed" exception = e
            end
        else
            @info "no reference available; l1/l2/overshoot/undershoot -> NaN" run_id = spec.run_id benchmark = spec.benchmark scheme = spec.ref_scheme
        end
    end

    if any(!isnan, refg)
        d = rg .- refg
        good = .!isnan.(d)
        if any(good)
            if isnan(l1)                     # not already set by the quadrature route
                l1 = nanmean(abs.(d[good]))
                l2 = sqrt(nanmean(d[good] .^ 2))
            end
            rmin, rmax = minimum(refg[good]), maximum(refg[good])
            span = max(rmax - rmin, 1e-14)
            over  = max(0.0, maximum(rg) - rmax) / span
            under = max(0.0, rmin - minimum(rg)) / span
        end
    end

    if Bool(get(spec.extra, "save_snapshot", true))
        u = call(Trixi.wrap_array, sol.u[end], semi)
        write_snapshot(outdir, spec, u, semi.cache.elements.node_coordinates,
                       xg, rg, refg, spec.t_final)
    end

    return (l1, l2, tv, over, under)
end

"density_profile for an already-wrapped array (used for the analytic reference)."
function density_profile_from(Trixi, u, semi, spec::RunSpec)
    nc = semi.cache.elements.node_coordinates
    if spec.dim == 1
        nnodes, nelem = size(u, 2), size(u, 3)
        xs = Vector{Float64}(undef, nnodes * nelem); rs = similar(xs); k = 0
        for e in 1:nelem, i in 1:nnodes
            k += 1; xs[k] = nc[1, i, e]; rs[k] = u[1, i, e]
        end
        return xs, rs
    else
        nnodes, nelem = size(u, 2), size(u, 4)
        xs, rs = Float64[], Float64[]; yc = spec.cut_value
        for e in 1:nelem
            ymin = minimum(@view nc[2, :, :, e]); ymax = maximum(@view nc[2, :, :, e])
            (ymin - 1e-12 <= yc <= ymax + 1e-12) || continue
            jstar, best = 1, Inf
            for j in 1:nnodes
                d = abs(nc[2, 1, j, e] - yc); if d < best; best = d; jstar = j; end
            end
            for i in 1:nnodes
                push!(xs, nc[1, i, jstar, e]); push!(rs, u[1, i, jstar, e])
            end
        end
        return xs, rs
    end
end

# =============================================================================
# 6. One run
# =============================================================================

function build_config(spec::RunSpec)
    MethodConfig = M(:MethodConfig)
    # `MethodConfig.initial_refinement_or_cells` is read by the elixirs as a TreeMesh /
    # P4estMesh `initial_refinement_level`, which yields 2^level elements per direction.
    # A requested element COUNT (mesh_kind = "cells") is therefore quantized to the
    # nearest refinement level; a requested level (mesh_kind = "refinement") is passed
    # through. This is the only place the mesh knob is translated.
    level = spec.mesh_kind == "cells" ?
            max(0, round(Int, log2(spec.mesh_value))) : spec.mesh_value
    kw = Dict{Symbol,Any}(
        :method                      => Symbol(spec.method),
        :degree                      => spec.degree,
        :initial_refinement_or_cells => level,
        :cfl                         => spec.cfl,
        :tspan                       => (0.0, spec.t_final),
        :weights_path                => spec.weights_path,
        :extra                       => spec.extra,
    )
    return call(MethodConfig; kw...)
end

function n_steps_of(sol)
    try
        s = getproperty(sol, :stats)
        hasproperty(s, :naccept) && return Int(s.naccept)
    catch
    end
    try
        return max(0, length(sol.t) - 1)
    catch
    end
    return -1
end

function execute_run(spec::RunSpec, cfg, outroot)
    outdir = joinpath(outroot, spec.run_id)
    mkpath(outdir)
    Trixi = M(:Trixi)

    row = Dict{String,Any}(
        "run_id" => spec.run_id, "phase" => spec.phase, "method" => spec.method,
        "benchmark" => spec.benchmark, "dim" => spec.dim, "degree" => spec.degree,
        "cells" => spec.cells, "cfl" => spec.cfl, "t_final" => spec.t_final,
        "dof" => spec.dof, "seed" => spec.seed,
        "julia_threads" => Threads.nthreads(), "timestamp" => timestamp_now(),
        "completed" => false, "fail_reason" => "",
    )
    for c in RESULT_COLUMNS
        haskey(row, c) || (row[c] = NaN)
    end
    row["fail_reason"] = ""

    sol = semi = diagnostics = nothing
    walltime = NaN
    try
        cfgobj = build_config(spec)
        walltime = @elapsed begin
            sol, semi, diagnostics = call(M(:run_elixir), Symbol(spec.benchmark), cfgobj;
                                          outdir = outdir)
        end
        row["completed"] = true
        row["walltime_s"] = walltime
        row["n_steps"] = n_steps_of(sol)
    catch e
        bt = catch_backtrace()
        msg = sprint(showerror, e)
        row["completed"] = false
        row["fail_reason"] = csv_escape(first(msg, 240))
        row["walltime_s"] = isnan(walltime) ? NaN : walltime
        @error "run FAILED" run_id = spec.run_id reason = msg
        open(joinpath(outdir, "error.log"), "w") do io
            println(io, "run_id: ", spec.run_id)
            println(io, "timestamp: ", timestamp_now())
            println(io, msg)
            Base.show_backtrace(io, bt)
        end
        # Robustness IS data: the row is still written.
        return row
    end

    # ---- post-processing; never allowed to fail the run ----------------------
    try
        l1, l2, tv, over, under = solution_metrics(Trixi, sol, semi, spec, cfg, outdir)
        row["l1_rho"] = l1; row["l2_rho"] = l2; row["tv_rho"] = tv
        row["overshoot"] = over; row["undershoot"] = under
    catch e
        @warn "solution metrics failed" run_id = spec.run_id exception = e
    end

    ent = read_entropy_summary(outdir)
    row["entropy_cum"] = ent.cum
    row["entropy_max_violation"] = ent.maxviol
    row["entropy_n_violations"] = ent.nviol

    a = read_alpha_stats(outdir, spec.alpha_min)
    row["alpha_mean"] = a.mean
    row["alpha_max_seen"] = a.maxseen
    row["flagged_frac"] = a.flagged
    # docs/methods.md: the false-positive rate is only defined where the correct answer
    # is "no element is troubled", the smooth vortex.
    row["false_positive_frac"] = spec.smooth ? a.flagged : NaN

    row["indicator_time_s"] = indicator_time(Trixi, sol, semi, diagnostics)

    return row
end

# =============================================================================
# 7. Main
# =============================================================================

function list_phases(cfg)
    println("phases in ", "matrix.toml", ":\n")
    for (name, ph) in sort(collect(cfg["phases"]); by = first)
        cost = get(ph, "expected_cost_cpu_h", "?")
        println("  ", rpad(name, 22), " ~", cost, " CPU-h")
        desc = get(ph, "description", "")
        isempty(desc) || println("      ", desc)
    end
    println("\nablations:")
    for (name, a) in sort(collect(get(cfg, "ablations", Dict{String,Any}())); by = first)
        println("  ", rpad(name, 30), get(a, "description", ""))
    end
end

function main(argv)
    o = parse_args(argv)
    cfg = toml_parsefile(o.matrix)

    if o.list_phases
        list_phases(cfg); return 0
    end
    isempty(o.phase) && (print(stderr, USAGE); return 2)

    runs = apply_only(o, expand_phase(cfg, o.phase))
    isempty(runs) && (@warn "no runs match the selection"; return 0)

    all_ids, failed_ids = existing_run_ids(o.results)
    function should_skip(r)
        o.force && return false
        r.run_id in all_ids || return false
        return !(o.retry_failed && r.run_id in failed_ids)
    end

    todo = filter(!should_skip, runs)
    skipped = length(runs) - length(todo)

    println("phase              : ", o.phase)
    println("matrix             : ", o.matrix)
    println("results            : ", o.results)
    println("enumerated runs    : ", length(runs))
    println("already in CSV     : ", skipped, " (skipped)")
    println("to execute         : ", length(todo))
    println("advertised cost    : ~",
            get(cfg["phases"][o.phase], "expected_cost_cpu_h", "?"), " CPU-h (full phase)")
    println("julia threads      : ", Threads.nthreads())
    println()

    if o.dryrun
        println(rpad("run_id", 74), rpad("cells", 8), rpad("deg", 5), rpad("cfl", 6), "t_final")
        println("-"^105)
        for r in todo
            println(rpad(r.run_id, 74), rpad(r.cells, 8), rpad(r.degree, 5),
                    rpad(r.cfl, 6), r.t_final)
        end
        println("\n(dry run: nothing executed, nothing written)")
        return 0
    end

    # Runs that need weights the trainer has not produced yet.
    filtered = RunSpec[]
    for r in todo
        needs_weights = r.method in ("hg_nn_class", "hg_nn_reg", "pp_nn_visc")
        if needs_weights && (isempty(r.weights_path) || !isfile(r.weights_path))
            if r.skip_if_weights_missing
                @info "skipping (weights not trained yet)" run_id = r.run_id weights = r.weights_path
                continue
            end
            @warn "weights file missing, the run will be attempted and will most likely fail" run_id = r.run_id weights = r.weights_path
        end
        push!(filtered, r)
    end
    todo = filtered

    ensure_results_file(o.results)
    load_heavy!()

    executed = 0
    t0 = time()
    for (k, r) in enumerate(todo)
        executed >= o.max_runs && (@info "--max-runs reached"; break)
        println("\n[$(k)/$(length(todo))] ", r.run_id)
        flush(stdout)
        row = try
            # invokelatest: the heavy packages were loaded after this script started (world age, Julia 1.12+).
            Base.invokelatest(execute_run, r, cfg, o.outroot)
        catch e                      # driver-level failure: still record a row
            @error "driver-level failure" run_id = r.run_id exception = e
            d = Dict{String,Any}(c => NaN for c in RESULT_COLUMNS)
            merge!(d, Dict("run_id" => r.run_id, "phase" => r.phase, "method" => r.method,
                           "benchmark" => r.benchmark, "dim" => r.dim, "degree" => r.degree,
                           "cells" => r.cells, "cfl" => r.cfl, "t_final" => r.t_final,
                           "dof" => r.dof, "seed" => r.seed, "completed" => false,
                           "fail_reason" => csv_escape(first(sprint(showerror, e), 240)),
                           "julia_threads" => Threads.nthreads(),
                           "timestamp" => timestamp_now()))
            d
        end
        append_row(o.results, row)
        executed += 1
        println("    completed=", row["completed"],
                "  walltime=", fmt_num(row["walltime_s"]), "s",
                "  l1=", fmt_num(row["l1_rho"]),
                "  Scum=", fmt_num(row["entropy_cum"]))
        flush(stdout)
    end

    println("\nexecuted ", executed, " run(s) in ",
            round(time() - t0; digits = 1), " s wall")
    println("results -> ", o.results)
    return 0
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    # Load Trixi + elixirs/common.jl at TOP LEVEL (stable world age) BEFORE main()
    # runs. Doing the `Base.include` inside main() (a runtime include) compiles
    # Trixi's solve pipeline in a nested/dynamic world; calling it through
    # `invokelatest` then triggers an LLVM "Unreachable reached" /
    # EXCEPTION_ILLEGAL_INSTRUCTION crash on the first solve (Windows, Julia 1.11).
    # `load_heavy!()` is idempotent, so main()'s own call becomes a no-op.
    ("--dry-run" in ARGS) || load_heavy!()
    exit(main(ARGS))
end
