const TTS = TensorTrainStochastics
isdefined(@__MODULE__, :ExactGlauber) || include(joinpath(@__DIR__, "..", "reference", "ExactGlauber.jl"))
const EG = ExactGlauber

@testset "tt_norm = dense norm (N = $N)" for N in (2, 3, 6)
    m = random_chain_model(N; rng = StableRNG(660 + N), β = 0.7)
    B = boltzmann_tt(m)
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    @test tt_norm(B) ≈ norm(tt_values(B, 2))
    @test tt_norm(W) ≈ norm(dense_operator(W, 2))
    # an exact cancellation is resolved to rounding level (sqrt(dot) stops at ~1e-8). That level
    # depends on the BLAS build: for N = 6 it is 2.8 eps with MKL_jll 2025.2 and 76 eps with
    # 2024.2 (8.5 eps for the bond-8 W the builder made before bug J), so the bound is 1e-13 ≈ 450 eps
    @test tt_norm(W - W) ≤ 1e-13 * tt_norm(W)
end

@testset "tt_norm resolves differences the scalar product cannot" begin
    rng = StableRNG(670)
    T1 = TensorTrain([randn(rng, k == 1 ? 1 : 3, k == 8 ? 1 : 3, 2) for k in 1:8])
    T2 = deepcopy(T1)
    T2[4] .*= (1 + 1e-12)                       # T2 = (1 + δ) T1 exactly
    δ = (1 + 1e-12) - 1
    exact = δ * tt_norm(T1)
    @test isapprox(tt_norm(T1 - T2), exact; rtol = 1e-3)
    via_dot = sqrt(abs(norm2m(T1, T2)))          # ‖T1‖² + ‖T2‖² - 2⟨T1, T2⟩
    @test abs(via_dot - exact) / exact > 0.1
end

@testset "transition_diagnostics = dense formulas (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(680 + N)
    m = random_chain_model(N; rng, β = 0.8)                            # J and h of both signs
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    π = EG.dense_pi(m)
    # untruncated squaring (exact rank up to 64 for N = 6: stop at k = 3 there)
    K = N == 6 ? 3 : 20
    seq = squaring_sequence(W, K; bond_A = 0, tol = 1e-14)

    # exact W^(2^k): every control vanishes; the limit only after relaxation
    for k in unique((0, 3, K))
        d = transition_diagnostics(seq.operators[k+1], m)
        @test d.stochasticity < 1e-10 && d.stationarity < 1e-10 && d.reversibility < 1e-10
        @test d.bond == seq.maxbond[k+1]
    end
    @test transition_diagnostics(seq.operators[1], m).limit > 0.1
    N <= 3 && @test transition_diagnostics(seq.operators[end], m).limit < 1e-8

    # a perturbed operator: every control against its dense definition
    Ap = deepcopy(seq.operators[4])
    Ap[1] .+= 0.05 .* maximum(abs, Ap[1]) .* randn(rng, size(Ap[1]))
    d = transition_diagnostics(Ap, m)
    Ad = dense_operator(Ap, 2)
    f = vec(sum(Ad; dims = 2))
    Sd = sqrt.(π) .* Ad ./ sqrt.(π)'
    @test d.stochasticity ≈ sqrt(sum(π .* (f .- 1) .^ 2)) rtol = 1e-8
    @test d.stationarity ≈ sqrt(sum((Ad' * π .- π) .^ 2 ./ π)) rtol = 1e-8
    @test d.reversibility ≈ norm(Sd - Sd') / norm(Sd) rtol = 1e-8
    @test d.limit ≈ norm(Sd - sqrt.(π) * sqrt.(π)') / norm(Sd) rtol = 1e-8
    @test d.stochasticity > 1e-4 && d.reversibility > 1e-4
end

@testset "transition_diagnostics: argument checks" begin
    m = random_chain_model(4; rng = StableRNG(690), β = 1.0)
    W5 = build_transition_tensortrain(random_chain_model(5; rng = StableRNG(691), β = 1.0); update_rule = :sequential, bond = 64)
    @test_throws ArgumentError transition_diagnostics(W5, m)
end
