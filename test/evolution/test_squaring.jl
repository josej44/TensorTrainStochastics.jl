const TTS = TensorTrainStochastics
isdefined(@__MODULE__, :ExactGlauber) || include(joinpath(@__DIR__, "..", "reference", "ExactGlauber.jl"))
const EG = ExactGlauber

@testset "squaring_sequence = W^(2^k) (N = $N)" for N in (2, 3, 6)
    m = random_chain_model(N; rng = StableRNG(600 + N), β = 1.0)     # J and h of both signs
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    W0 = deepcopy(W)
    Wd = EG.dense_W(m)
    # untruncated: the exact rank of W^(2^k) reaches 4^3 = 64 for N = 6, so stop at k = 3 there
    K = N == 6 ? 3 : 6
    seq = squaring_sequence(W, K; bond_A = 0, tol = 1e-14)
    @test length(seq.operators) == length(seq.maxbond) == length(seq.discarded) == K + 1
    @test all(isapprox(dense_operator(seq.operators[k+1], 2), EG.dense_power(Wd, k); atol = 1e-11) for k in 0:K)
    @test seq.discarded[1] == 0 && all(<(1e-12), seq.discarded)
    @test seq.maxbond == [TTS._max_bond(A) for A in seq.operators]
    @test all(dense_operator(W, 2) .== dense_operator(W0, 2))         # input untouched

    # truncated: bond cap, and the discarded weight bounds the error of each compression
    seq2 = squaring_sequence(W, 6; bond_A = 2, renormalize = false)
    @test all(<=(2), seq2.maxbond[2:end])
    for k in 1:6
        prev = dense_operator(seq2.operators[k], 2)
        err = norm(dense_operator(seq2.operators[k+1], 2) - prev^2) / norm(prev^2)
        @test err <= seq2.discarded[k+1] * (1 + 1e-6) + 1e-12
    end
    N >= 3 && @test maximum(seq2.discarded) > 1e-6

    # on_step without storing
    ks = Int[]
    s = squaring_sequence(W, 3; bond_A = 8, on_step = (k, A) -> push!(ks, k))
    @test ks == 0:3 && isempty(s.operators) && length(s.maxbond) == 4
end

@testset "squaring_sequence: mass renormalization stops the drift of the leading mode" begin
    # once W^t ≈ 1 πᵀ, a mass error doubles at every squaring; rescaling to mass Q^N removes it
    m = random_chain_model(3; rng = StableRNG(605), β = 0.8)
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    drift = squaring_sequence(W, 20; bond_A = 0, tol = 1e-14, renormalize = false).operators[end]
    fixed = squaring_sequence(W, 20; bond_A = 0, tol = 1e-14).operators[end]
    π = EG.dense_pi(m)
    exact = repeat(π', 8)                                         # W^(2^20) = 1 πᵀ
    @test maximum(abs, dense_operator(drift, 2) - exact) > 1e-11
    @test maximum(abs, dense_operator(fixed, 2) - exact) < 1e-13
    @test sum(dense_operator(fixed, 2)) ≈ 8
end

@testset "squaring_sequence: LQ right sweep = compress! (N = $N)" for N in (2, 3, 6)
    m = random_chain_model(N; rng = StableRNG(610 + N), β = 1.3)
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    P = compose_transitions(W, W)
    # exact: same operator, every core but the first right-orthogonal
    R = TTS._orthogonalize_right_lq!(deepcopy(P))
    @test isapprox(dense_operator(R, 2), dense_operator(P, 2); rtol = 1e-13)
    for t in 2:N
        M = reshape(R[t], size(R[t], 1), :)
        @test M * M' ≈ I
    end
    # with truncation, the same result as TensorTrains' compress!
    for b in (2, 3)
        A1 = deepcopy(P); TTS.compress!(A1; svd_trunc = TTS.TruncBond(b))
        A2 = TTS._compress_lq!(deepcopy(P), TTS.TruncBond(b))
        @test isapprox(dense_operator(A2, 2), dense_operator(A1, 2); rtol = 1e-12)
        @test TTS._max_bond(A2) == TTS._max_bond(A1)
    end
end

@testset "squaring_sequence: logmass (N = $N)" for N in (2, 3, 6)
    m = random_chain_model(N; rng = StableRNG(615 + N), β = 1.0)
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    raw = squaring_sequence(W, 5; bond_A = 2, renormalize = false)
    @test all(isapprox(raw.logmass[k], log(sum(dense_operator(A, 2)) / 2^N); atol = 1e-12) for (k, A) in enumerate(raw.operators))
    @test maximum(abs, raw.logmass) > 1e-6                       # truncation changes the mass
    ren = squaring_sequence(W, 5; bond_A = 2)
    @test all(sum(dense_operator(A, 2)) ≈ 2^N for A in ren.operators)
    @test ren.logmass[1:2] ≈ raw.logmass[1:2]                     # same operators up to k = 1
end

@testset "squaring_sequence: row correction (N = $N)" for N in (2, 3, 6)
    m = random_chain_model(N; rng = StableRNG(620 + N), β = 1.0)
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    π = EG.dense_pi(m)
    # the correction itself: A + (1 - f) πᵀ, rows sum to 1 exactly
    A = squaring_sequence(W, 3; bond_A = 2, renormalize = false).operators[end]
    B = boltzmann_tt(m); normalize!(B)
    Ad = dense_operator(A, 2)
    Cd = dense_operator(TTS._row_correct(A, B), 2)
    @test isapprox(Cd, Ad .+ (1 .- vec(sum(Ad; dims = 2))) .* π'; atol = 1e-12)
    @test all(isapprox.(sum(Cd; dims = 2), 1; atol = 1e-12))
    # on the exact powers it changes nothing
    ex = squaring_sequence(W, 3; bond_A = 0, tol = 1e-14, row_correction = true, stationary = boltzmann_tt(m))
    @test all(isapprox(dense_operator(ex.operators[k+1], 2), EG.dense_power(EG.dense_W(m), k); atol = 1e-11) for k in 0:3)
    # truncated: the rows sum to 1 up to the recompression, far better than without
    if N >= 3
        rowerr(A) = maximum(abs, sum(dense_operator(A, 2); dims = 2) .- 1)
        with = squaring_sequence(W, 6; bond_A = 3, row_correction = true, stationary = boltzmann_tt(m))
        without = squaring_sequence(W, 6; bond_A = 3)
        @test rowerr(with.operators[end]) < rowerr(without.operators[end]) / 10
    end
end

@testset "squaring_sequence: argument checks" begin
    m = random_chain_model(4; rng = StableRNG(610), β = 1.0)
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    @test_throws ArgumentError squaring_sequence(W, 3; bond_A = 0)        # no cap and no tol
    @test_throws ArgumentError squaring_sequence(W, -1; bond_A = 4)
    @test_throws ArgumentError squaring_sequence(W, 3; bond_A = -1)
    @test_throws ArgumentError squaring_sequence(W, 3; bond_A = 4, tol = -1.0)
    @test_throws ArgumentError squaring_sequence(W, 3; bond_A = 4, row_correction = true)
    @test_throws ArgumentError squaring_sequence(W, 3; bond_A = 4, row_correction = true,
                                                 stationary = boltzmann_tt(random_chain_model(5; rng = StableRNG(611))))
end
