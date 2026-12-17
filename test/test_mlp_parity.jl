# MLP forward-pass parity against the PyTorch reference (see docs/methods.md).
#
# `test/data/mlp_test_vectors.json` is produced by the training code with
# torch float64 on CPU and cross-checked against an independent numpy forward pass. This
# test loads those weights through the frozen JSON schema (`docs/features.md`) and asserts
# that the dependency-free Julia forward pass in `src/mlp.jl` reproduces every reference
# output to within the file's own tolerance (1e-6).
#
# Pure math: no Trixi, no solver -- always runs.

using Test
using JSON3
using LearnedShockCapturing
using LearnedShockCapturing: parse_mlp, predict_scalar

@testset "MLP forward-pass parity (torch reference)" begin
    data_path = joinpath(@__DIR__, "data", "mlp_test_vectors.json")
    @test isfile(data_path)

    data = JSON3.read(read(data_path, String))
    tol = Float64(data.tolerance)

    @test String(data.feature_config_hash) == FEATURE_CONFIG_HASH

    # Rebuild the network through the production loader (also exercises `parse_mlp`).
    mlp = parse_mlp(JSON3.write(data.weights))
    @test mlp.n_features == N_FEATURES
    @test mlp.feature_config_hash == FEATURE_CONFIG_HASH
    @test LearnedShockCapturing.n_output(mlp) == 1

    inputs = data.inputs
    expected = data.outputs
    @test length(inputs) == length(expected)

    work = MLPWorkspace(mlp)
    max_abs_diff = 0.0
    for (x_json, y_ref) in zip(inputs, expected)
        x = Float64.(collect(x_json))
        @test length(x) == N_FEATURES

        # in-place (deployment) path
        y = predict_scalar(mlp, x, work)
        # allocating convenience path must agree exactly
        y_alloc = mlp(x)[1]

        @test y == y_alloc
        d = abs(y - Float64(y_ref))
        max_abs_diff = max(max_abs_diff, d)
        @test d < tol
    end
    @info "MLP parity" max_abs_diff tol
end

@testset "MLP loader guards (frozen contract)" begin
    data_path = joinpath(@__DIR__, "data", "mlp_test_vectors.json")
    data = JSON3.read(read(data_path, String))
    good = JSON3.write(data.weights)

    # Wrong feature_config_hash must be rejected (see docs/methods.md).
    bad = replace(good, FEATURE_CONFIG_HASH => "lsc-features-vBOGUS")
    @test_throws ArgumentError parse_mlp(bad)
    # ... unless the hash check is explicitly disabled.
    @test parse_mlp(bad; check_hash = false) isa MLP

    # Round-trip through save_mlp/load_mlp.
    mlp = parse_mlp(good)
    tmp = tempname() * ".json"
    try
        save_mlp(tmp, mlp)
        mlp2 = load_mlp(tmp)
        @test mlp2.n_features == mlp.n_features
        @test length(mlp2) == length(mlp)
        work = MLPWorkspace(mlp2)
        x = zeros(Float64, N_FEATURES)
        @test predict_scalar(mlp2, x, work) isa Float64
    finally
        isfile(tmp) && rm(tmp)
    end
end
