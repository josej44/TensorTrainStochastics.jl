const TTS = TensorTrainStochastics
isdefined(@__MODULE__, :ExactGlauber) || include(joinpath(@__DIR__, "..", "reference", "ExactGlauber.jl"))
const EG = ExactGlauber

@testset "joint law from an operator = enumeration (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(620 + N)
    m = random_chain_model(N; rng, β = 0.9)                            # J and h of both signs
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    A8 = squaring_sequence(W, 3; bond_A = 0, tol = 1e-14).operators[end]
    W8 = EG.dense_power(EG.dense_W(m), 3)
    A2 = squaring_sequence(W, 1; bond_A = 0, tol = 1e-14).operators[end]
    W4 = EG.dense_power(EG.dense_W(m), 2)
    p = rand(rng, N)
    Bπ = boltzmann_tt(m); normalize!(Bπ)
    for (P0, P0d) in (([[1 - q, q] for q in p], EG.dense_product_law(p)),
                      (Bπ, EG.dense_pi(m)))
        J = joint_from_operator(P0, A8)
        @test isapprox(dense_operator(J, 2), P0d .* W8; atol = 1e-12)
        @test isapprox(tt_values(input_marginal(J), 2), P0d; atol = 1e-12)
        @test isapprox(tt_values(output_marginal(J), 2), W8' * P0d; atol = 1e-12)

        # autocorrelations, simple and connected, from full_tcorr_system on the normalized joint
        Jn = deepcopy(J); normalize!(Jn)
        moments, connected = full_tcorr_system(Jn)
        C = diag(EG.dense_C(P0d, W8))
        m0 = EG.dense_magnetization(P0d); mt = EG.dense_magnetization(W8' * P0d)
        @test isapprox(moments, C; atol = 1e-12)
        @test isapprox(connected, C .- m0 .* mt; atol = 1e-12)

        # apply_to_second: (σ(0), σ(2)) → (σ(0), σ(4)), with W² (small bond) to keep the
        # uncompressed product cheap
        J2 = joint_from_operator(P0, A2)
        J4 = apply_to_second(J2, A2)
        @test isapprox(dense_operator(J4, 2), P0d .* W4; atol = 1e-12)
        J4c = apply_to_second(J2, A2; bond = 64)
        @test isapprox(dense_operator(J4c, 2), P0d .* W4; atol = 1e-11)
    end
    # the product-law method is the TT method
    P0 = [[1 - q, q] for q in p]
    @test dense_operator(joint_from_operator(P0, A8), 2) ≈ dense_operator(joint_from_operator(TTS._product_tt(P0), A8), 2)
    # an operator's input marginal is 1 (stochastic)
    @test all(isapprox.(tt_values(input_marginal(A8), 2), 1; atol = 1e-12))
end

@testset "joint law: argument checks" begin
    m = random_chain_model(4; rng = StableRNG(630), β = 1.0)
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    W5 = build_transition_tensortrain(random_chain_model(5; rng = StableRNG(631), β = 1.0); update_rule = :sequential, bond = 64)
    @test_throws ArgumentError joint_from_operator([[0.5, 0.5] for _ in 1:5], W)
    @test_throws ArgumentError apply_to_second(joint_from_operator([[0.5, 0.5] for _ in 1:4], W), W5)
    @test_throws ArgumentError apply_to_second(joint_from_operator([[0.5, 0.5] for _ in 1:4], W), W; bond = -1)
end
