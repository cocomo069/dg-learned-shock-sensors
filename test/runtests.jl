# Test entry point for LearnedShockCapturing.jl.
#
# Two tiers:
#   * Pure-math tests (MLP forward-pass parity, JSON loader guards, Persson-Peraire ramp,
#     hand-checked MLP algebra) ALWAYS run -- they touch no Trixi solver.
#   * Trixi integration tests (constant-alpha + neural indicators evaluated on a real
#     `TreeMesh` DGSEM state, live feature extraction) run only when the environment
#     variable `LSC_HAS_TRIXI_ENV == "1"`, so a quick run can skip
#     the solver-construction cost while still exercising all the math.

using Test
using LearnedShockCapturing

@testset "LearnedShockCapturing.jl" begin
    # ---- always-run, pure math --------------------------------------------------------
    include("test_mlp_parity.jl")

    @testset "MLP algebra (identity layers)" begin
        # A two-layer identity network computes exactly W2 (W1 x + b1) + b2.
        W1 = Float64[1 0 0; 0 2 0]          # (2, 3)
        b1 = Float64[0.5, -1.0]
        W2 = Float64[1.0 -1.0]              # (1, 2)
        b2 = Float64[0.25]
        layers = [LearnedShockCapturing.Dense(W1, b1, :identity),
                  LearnedShockCapturing.Dense(W2, b2, :identity)]
        mlp = MLP(layers; feature_config_hash = FEATURE_CONFIG_HASH)

        x = Float64[1.0, 2.0, 3.0]
        h = W1 * x .+ b1
        expected = (W2 * h .+ b2)[1]

        work = MLPWorkspace(mlp)
        @test LearnedShockCapturing.predict_scalar(mlp, x, work) ≈ expected
        @test mlp(x)[1] ≈ expected

        # relu / sigmoid scalar activations
        r = LearnedShockCapturing.Dense(reshape(Float64[1.0], 1, 1), Float64[0.0], :relu)
        rmlp = MLP([r]; feature_config_hash = FEATURE_CONFIG_HASH, n_features = 1)
        rwork = MLPWorkspace(rmlp)
        @test LearnedShockCapturing.predict_scalar(rmlp, [-3.0], rwork) == 0.0
        @test LearnedShockCapturing.predict_scalar(rmlp, [2.5], rwork) == 2.5
    end

    @testset "Persson-Peraire ramp" begin
        pp_ramp = LearnedShockCapturing.pp_ramp
        s0, kappa = -2.0, 0.5
        @test pp_ramp(s0 - kappa - 1, s0, kappa) == 0.0   # below the ramp
        @test pp_ramp(s0 + kappa + 1, s0, kappa) == 1.0   # above the ramp
        @test pp_ramp(s0, s0, kappa) ≈ 0.5                # midpoint
        # monotone increasing across the ramp
        prev = -1.0
        for s in range(s0 - kappa, s0 + kappa; length = 21)
            v = pp_ramp(s, s0, kappa)
            @test 0.0 <= v <= 1.0
            @test v >= prev - 1e-12
            prev = v
        end
        # kappa == 0 collapses to a step
        @test pp_ramp(s0 + 1e-6, s0, 0.0) == 1.0
        @test pp_ramp(s0 - 1e-6, s0, 0.0) == 0.0
    end

    @testset "constants" begin
        @test N_FEATURES == 10
        @test FEATURE_CONFIG_HASH == "lsc-features-v1"
        @test length(feature_names()) == N_FEATURES
    end

    # ---- Trixi integration (gated) ----------------------------------------------------
    if get(ENV, "LSC_HAS_TRIXI_ENV", "0") == "1"
        @testset "Trixi integration" begin
            using Trixi
            using JSON3
            using LearnedShockCapturing: parse_mlp

            equations = CompressibleEulerEquations1D(1.4)
            basis = LobattoLegendreBasis(3)

            # Build a minimal semidiscretization just to obtain a valid (u, mesh, dg, cache).
            coordinates_min = (-1.0,)
            coordinates_max = (1.0,)
            mesh = TreeMesh(coordinates_min, coordinates_max;
                            initial_refinement_level = 3, periodicity = true)
            solver = DGSEM(basis, flux_lax_friedrichs)
            semi = SemidiscretizationHyperbolic(mesh, equations,
                                                initial_condition_constant, solver;
                                                boundary_conditions = Trixi.boundary_condition_periodic)
            u_ode = compute_coefficients(0.0, semi)
            mesh_, eqs_, dg_, cache_ = Trixi.mesh_equations_solver_cache(semi)
            u = Trixi.wrap_array(u_ode, semi)
            ne = nelements(dg_, cache_)

            @testset "IndicatorConstantAlpha (go/no-go gate)" begin
                ind = IndicatorConstantAlpha(equations, basis; alpha = 0.2)
                @test ind isa Trixi.AbstractIndicator
                alpha = ind(u, mesh_, eqs_, dg_, cache_)
                @test length(alpha) == ne
                @test all(a -> a == 0.2, alpha)
                @test indicator_alpha(ind) === alpha
            end

            @testset "feature vector" begin
                f = compute_features!(zeros(Float64, N_FEATURES), u, 1,
                                      mesh_, eqs_, dg_, cache_)
                @test length(f) == N_FEATURES
                @test all(isfinite, f)
                # constant state: degree feature is fixed, energy fractions ~ 0
                @test f[10] ≈ (nnodes(dg_) - 1 - 3) / 4
            end

            @testset "neural indicators" begin
                data = JSON3.read(read(joinpath(@__DIR__, "data",
                                                "mlp_test_vectors.json"), String))
                mlp = parse_mlp(JSON3.write(data.weights))

                clf = IndicatorNeuralClassifier(equations, basis; model = mlp)
                a_clf = clf(u, mesh_, eqs_, dg_, cache_)
                @test length(a_clf) == ne
                @test all(a -> 0.0 <= a <= clf.alpha_max, a_clf)

                reg = IndicatorNeuralRegressor(equations, basis; model = mlp)
                a_reg = reg(u, mesh_, eqs_, dg_, cache_)
                @test length(a_reg) == ne
                @test all(a -> 0.0 <= a <= reg.alpha_max, a_reg)
            end
        end
    else
        @info "Skipping Trixi integration tests (set LSC_HAS_TRIXI_ENV=1 to enable)."
    end
end
