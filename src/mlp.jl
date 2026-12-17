# Dependency-free multilayer-perceptron forward pass.
#
# Training happens in PyTorch (see docs/methods.md); weights are exported to the JSON schema frozen in
# `docs/features.md` and evaluated here with plain loops so that no AD / NN package ever
# enters Trixi's right-hand side. The forward pass must be allocation free in steady state
# because it runs once per element per RHS evaluation.
#
# Feature and weight-file contract: docs/features.md
# (Model A: p_e in [0,1] from an MLP with 2-4 hidden layers of 16-32 units;
#  Model B: scalar alpha_hat in [0,1] from the same inputs).

"""
    MLP_ACTIVATIONS

The activation symbols permitted by the frozen weight schema (`docs/features.md`):
`:tanh`, `:relu`, `:sigmoid`, `:identity`.
"""
const MLP_ACTIVATIONS = (:tanh, :relu, :sigmoid, :identity)

"""
    Dense{RealT}

One affine layer of an [`MLP`](@ref): `y = act(W * x + b)` with `W` of size
`(n_out, n_in)` (row-major in the JSON file, per `docs/features.md`) and
`act in MLP_ACTIVATIONS`.
"""
struct Dense{RealT <: Real}
    W::Matrix{RealT}
    b::Vector{RealT}
    act::Symbol

    function Dense(W::Matrix{RealT}, b::Vector{RealT}, act::Symbol) where {RealT <: Real}
        if size(W, 1) != length(b)
            throw(ArgumentError("Dense: size(W, 1) = $(size(W, 1)) does not match " *
                                "length(b) = $(length(b))"))
        end
        if !(act in MLP_ACTIVATIONS)
            throw(ArgumentError("Dense: unsupported activation :$(act); allowed are " *
                                "$(MLP_ACTIVATIONS)"))
        end
        return new{RealT}(W, b, act)
    end
end

n_input(layer::Dense) = size(layer.W, 2)
n_output(layer::Dense) = size(layer.W, 1)

"""
    MLP{RealT}

A stack of [`Dense`](@ref) layers evaluated by plain loops. Construct with
[`load_mlp`](@ref) (from the frozen JSON schema) or directly from a vector of layers.

Fields:
* `layers` -- the `Dense` stack, applied in order.
* `n_features` -- input width; must equal [`N_FEATURES`](@ref) for weights used live.
* `feature_config_hash` -- the feature contract the weights were trained against;
  checked against [`FEATURE_CONFIG_HASH`](@ref) at load time (see docs/methods.md).
"""
struct MLP{RealT <: Real}
    layers::Vector{Dense{RealT}}
    n_features::Int
    feature_config_hash::String

    function MLP(layers::Vector{Dense{RealT}};
                 n_features::Int = isempty(layers) ? 0 : n_input(first(layers)),
                 feature_config_hash::AbstractString = FEATURE_CONFIG_HASH) where {RealT <:
                                                                                   Real}
        if isempty(layers)
            throw(ArgumentError("MLP: needs at least one Dense layer"))
        end
        if n_input(first(layers)) != n_features
            throw(ArgumentError("MLP: first layer expects $(n_input(first(layers))) " *
                                "inputs but n_features = $(n_features)"))
        end
        for k in 2:length(layers)
            if n_input(layers[k]) != n_output(layers[k - 1])
                throw(ArgumentError("MLP: layer $(k) expects $(n_input(layers[k])) " *
                                    "inputs but layer $(k - 1) produces " *
                                    "$(n_output(layers[k - 1]))"))
            end
        end
        return new{RealT}(layers, n_features, String(feature_config_hash))
    end
end

n_input(m::MLP) = m.n_features
n_output(m::MLP) = n_output(last(m.layers))
Base.length(m::MLP) = length(m.layers)

function Base.show(io::IO, m::MLP)
    print(io, "MLP(")
    print(io, m.n_features)
    for layer in m.layers
        print(io, " -> ", n_output(layer), ":", layer.act)
    end
    print(io, ", hash=\"", m.feature_config_hash, "\")")
    return nothing
end

"""
    MLPWorkspace{RealT}

Preallocated per-layer output buffers for [`forward!`](@ref). Allocate one per thread
(see `Trixi.@threaded` usage in `src/indicators.jl`) so that the forward pass performs
zero allocations in steady state.
"""
struct MLPWorkspace{RealT <: Real}
    buffers::Vector{Vector{RealT}}
end

"""
    MLPWorkspace(m::MLP)

Allocate the layer-output buffers matching `m`.
"""
function MLPWorkspace(m::MLP{RealT}) where {RealT}
    buffers = [zeros(RealT, n_output(layer)) for layer in m.layers]
    return MLPWorkspace{RealT}(buffers)
end

# Scalar activations. Branching on a `Symbol` keeps the function type stable and the
# branch is perfectly predicted (all elements share the same activation per layer).
@inline function apply_activation(y::RealT, act::Symbol) where {RealT <: Real}
    if act === :tanh
        return tanh(y)
    elseif act === :relu
        return y > zero(RealT) ? y : zero(RealT)
    elseif act === :sigmoid
        return inv(one(RealT) + exp(-y))
    else # :identity -- validated in the `Dense` constructor
        return y
    end
end

# y .= act(W * x + b), allocation free.
@inline function dense_forward!(y::AbstractVector, layer::Dense, x::AbstractVector)
    W = layer.W
    b = layer.b
    act = layer.act
    @inbounds for i in axes(W, 1)
        acc = b[i]
        for j in axes(W, 2)
            acc += W[i, j] * x[j]
        end
        y[i] = apply_activation(acc, act)
    end
    return y
end

"""
    forward!(out::AbstractVector, m::MLP, x::AbstractVector, work::MLPWorkspace)

Evaluate `m` on `x`, writing the network output into `out`. Zero allocations in steady
state provided `work` was built with [`MLPWorkspace`](@ref)`(m)`.

`length(x)` must be `m.n_features` and `length(out)` must be at least the output width.
"""
function forward!(out::AbstractVector, m::MLP, x::AbstractVector, work::MLPWorkspace)
    forward!(m, x, work)
    y = last(work.buffers)
    @inbounds for i in eachindex(y)
        out[i] = y[i]
    end
    return out
end

"""
    forward!(m::MLP, x::AbstractVector, work::MLPWorkspace)

Evaluate `m` on `x` and return the (reused) buffer holding the output layer. Prefer this
over the copying variant inside the RHS; the returned vector is only valid until the next
call with the same `work`.
"""
function forward!(m::MLP, x::AbstractVector, work::MLPWorkspace)
    @assert length(x)>=m.n_features "MLP input too short: got $(length(x)), need $(m.n_features)"
    layers = m.layers
    buffers = work.buffers
    @assert length(buffers)==length(layers) "MLPWorkspace does not match this MLP"

    input = x
    @inbounds for k in eachindex(layers)
        dense_forward!(buffers[k], layers[k], input)
        input = buffers[k]
    end
    return last(buffers)
end

"""
    (m::MLP)(x::AbstractVector)

Allocating convenience call: returns a fresh `Vector` with the network output. For tests
and scripting; the hot loop uses [`forward!`](@ref) with a preallocated
[`MLPWorkspace`](@ref).
"""
function (m::MLP{RealT})(x::AbstractVector) where {RealT}
    work = MLPWorkspace(m)
    forward!(m, x, work)
    return copy(last(work.buffers))
end

"""
    predict_scalar(m::MLP, x::AbstractVector, work::MLPWorkspace)

Evaluate a single-output network and return its scalar output. This is the deployment
call used by [`IndicatorNeuralClassifier`](@ref) (`p_e`) and
[`IndicatorNeuralRegressor`](@ref) (`alpha_hat_e`); see docs/methods.md.
"""
@inline function predict_scalar(m::MLP, x::AbstractVector, work::MLPWorkspace)
    y = forward!(m, x, work)
    return @inbounds y[1]
end

# ---------------------------------------------------------------------------------------
# JSON I/O -- the frozen weight schema of `docs/features.md`
# ---------------------------------------------------------------------------------------

"""
    load_mlp(path::AbstractString; RealT = Float64,
             expected_hash = FEATURE_CONFIG_HASH,
             expected_n_features = N_FEATURES,
             check_hash::Bool = true)

Load an MLP from the frozen JSON weight schema (`docs/features.md`):

```json
{
  "feature_config_hash": "lsc-features-v1",
  "n_features": 10,
  "layers": [
    {"W": [[...]], "b": [...], "act": "tanh"},
    {"W": [[...]], "b": [...], "act": "sigmoid"}
  ]
}
```

`W` is row-major with shape `(n_out, n_in)`, so each layer computes `y = act(W x + b)`.
Allowed activations: `tanh`, `relu`, `sigmoid`, `identity`.

Errors if `feature_config_hash` does not match [`FEATURE_CONFIG_HASH`](@ref) (the JSON weight contract:
Julia refuses weights trained against a different feature contract) or if `n_features`
does not match [`N_FEATURES`](@ref). Pass `check_hash = false` only for deliberate
cross-version experiments.
"""
function load_mlp(path::AbstractString; kwargs...)
    isfile(path) || throw(ArgumentError("load_mlp: no such file: $(path)"))
    return parse_mlp(read(path, String); source = path, kwargs...)
end

"""
    parse_mlp(json_string::AbstractString; source = "<string>", kwargs...)

Same as [`load_mlp`](@ref) but reads from an in-memory JSON string. Used by the parity
tests (`test/test_mlp.jl`).
"""
function parse_mlp(json_string::AbstractString;
                   source::AbstractString = "<string>",
                   RealT::Type{<:Real} = Float64,
                   expected_hash::AbstractString = FEATURE_CONFIG_HASH,
                   expected_n_features::Integer = N_FEATURES,
                   check_hash::Bool = true)
    obj = JSON3.read(json_string)

    if check_hash
        haskey(obj, :feature_config_hash) ||
            throw(ArgumentError("load_mlp($(source)): missing \"feature_config_hash\""))
        got = String(obj.feature_config_hash)
        if got != expected_hash
            throw(ArgumentError("load_mlp($(source)): feature_config_hash mismatch: " *
                                "file has \"$(got)\", this build of " *
                                "LearnedShockCapturing implements \"$(expected_hash)\". " *
                                "Retrain / re-export the weights (see docs/features.md)."))
        end
    end

    haskey(obj, :layers) ||
        throw(ArgumentError("load_mlp($(source)): missing \"layers\""))

    n_features = haskey(obj, :n_features) ? Int(obj.n_features) : expected_n_features
    if check_hash && n_features != expected_n_features
        throw(ArgumentError("load_mlp($(source)): n_features = $(n_features) but this " *
                            "build implements N_FEATURES = $(expected_n_features)"))
    end

    layers = Dense{RealT}[]
    for (k, layer_json) in enumerate(obj.layers)
        haskey(layer_json, :W) ||
            throw(ArgumentError("load_mlp($(source)): layer $(k) has no \"W\""))
        haskey(layer_json, :b) ||
            throw(ArgumentError("load_mlp($(source)): layer $(k) has no \"b\""))

        rows = layer_json.W
        n_out = length(rows)
        n_out > 0 ||
            throw(ArgumentError("load_mlp($(source)): layer $(k) has an empty \"W\""))
        n_in = length(rows[1])

        W = Matrix{RealT}(undef, n_out, n_in)
        for i in 1:n_out
            row = rows[i]
            length(row) == n_in ||
                throw(ArgumentError("load_mlp($(source)): layer $(k) row $(i) has " *
                                    "$(length(row)) entries, expected $(n_in) " *
                                    "(W must be rectangular, row-major, shape (out, in))"))
            for j in 1:n_in
                W[i, j] = convert(RealT, row[j])
            end
        end

        b_json = layer_json.b
        length(b_json) == n_out ||
            throw(ArgumentError("load_mlp($(source)): layer $(k) has length(b) = " *
                                "$(length(b_json)) but size(W, 1) = $(n_out)"))
        b = RealT[convert(RealT, b_json[i]) for i in 1:n_out]

        act = haskey(layer_json, :act) ? Symbol(layer_json.act) : :identity
        act in MLP_ACTIVATIONS ||
            throw(ArgumentError("load_mlp($(source)): layer $(k) has unsupported " *
                                "activation \"$(act)\"; allowed are $(MLP_ACTIVATIONS)"))

        push!(layers, Dense(W, b, act))
    end

    isempty(layers) &&
        throw(ArgumentError("load_mlp($(source)): \"layers\" is empty"))

    hash_string = haskey(obj, :feature_config_hash) ? String(obj.feature_config_hash) :
                  expected_hash

    return MLP(layers; n_features = n_features, feature_config_hash = hash_string)
end

"""
    save_mlp(path::AbstractString, m::MLP)

Write `m` back out in the frozen JSON schema. Round-trips [`load_mlp`](@ref); used by the
tests and handy for hand-authored reference networks.
"""
function save_mlp(path::AbstractString, m::MLP)
    layers = map(m.layers) do layer
        rows = [collect(layer.W[i, :]) for i in axes(layer.W, 1)]
        return (; W = rows, b = collect(layer.b), act = String(layer.act))
    end
    payload = (; feature_config_hash = m.feature_config_hash,
               n_features = m.n_features,
               layers = layers)
    open(path, "w") do io
        JSON3.pretty(io, payload)
    end
    return path
end
