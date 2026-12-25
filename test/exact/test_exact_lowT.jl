# Low temperature (β = 6, 8) across the module: the bugs fixed in domain_size_distribution and e^{Mt}
# were only visible above β = 3. Uses `bigfloat_W_powers` and `dense_dW` from test_exact_two_times.jl.
isdefined(@__MODULE__, :EG) || (const EG = TensorTrainStochastics.ExactGlauber)
isdefined(@__MODULE__, :dense_starts) || include(joinpath(@__DIR__, "exact_dense_refs.jl"))
isdefined(@__MODULE__, :bigfloat_W_powers) || include(joinpath(@__DIR__, "test_exact_two_times.jl"))

# |J| ∈ 1 + Exp(1) with random signs
lowT_couplings(rng, N) = (1 .+ randexp(rng, N - 1)) .* rand(rng, (-1, 1), N - 1)

function lowT_starts(N)
    pp = zeros(2^N); pp[dense_index(ones(Int, N))] = 1
    return [("uniform", EG.uniform_law(N), fill(2.0^-N, 2^N)),
            ("all +1", EG.config_law(ones(Int, N)), pp)]
end

@testset "ExactGlauber low T: every observable against W^n (N = $N, β = $β)" for N in (3, 6), β in (6.0, 8.0)
    rng = StableRNG(1000 + 10N + round(Int, β))
    J = lowT_couplings(rng, N)
    m = EG.zero_field_chain(J, β); W = EG.dense_W(m); S = EG.dense_spins(N)
    W20 = bigfloat_W_powers(m, (20,))[20]
    for (name, law0, p0) in lowT_starts(N), n in (1, 10, 1000, 2^20)
        law = EG.evolve_law(law0, m, n)
        p = n == 2^20 ? setprecision(() -> Float64.(vec(transpose(big.(p0)) * W20)), BigFloat, 256) :
            dense_evolve(p0, W, n)
        for (obs, err) in compare_all(law, m, p, S)
            @test err < 1e-12
        end
    end
end

@testset "ExactGlauber low T: two times against W^ℓ (N = $N, β = 6)" for N in (3, 6)
    β = 6.0
    rng = StableRNG(2000 + N)
    J = lowT_couplings(rng, N)
    m = EG.zero_field_chain(J, β); W = EG.dense_W(m); S = EG.dense_spins(N)
    W20 = Float64.(bigfloat_W_powers(m, (20,))[20])
    lag(ℓ) = ℓ == 2^20 ? W20 : EG._matpow(W, ℓ)
    prs = EG._pair_list(N)
    PS = reduce(hcat, [S[:, i] .* S[:, j] for (i, j) in prs])
    ov = (S * S') ./ N
    dW = [dense_dW(m, j) for j in 1:N]
    for (name, law0, p0) in lowT_starts(N), s in (1, 10, 1000, 2^20)
        law = EG.evolve_law(law0, m, s)
        p = s == 2^20 ? W20' * p0 : dense_evolve(p0, W, s)
        p ./= sum(p)
        for ℓ in (1, 10, 1000, 2^20)
            Wl = lag(ℓ)
            @test maximum(abs.(EG.two_time_correlation(law, m, ℓ) .- EG.dense_C(p, Wl))) < 1e-12
            _, Q = EG.two_time_pairs(law, m, ℓ)
            ex = [sum(p .* PS[:, y] .* (Wl * PS[:, x])) for x in eachindex(prs), y in eachindex(prs)]
            @test maximum(abs.(Q .- ex)) < 1e-12
            Eq, Eq2 = EG.overlap_moments(law, m, ℓ)
            @test abs(Eq - sum(p .* Wl .* ov)) < 1e-12
            @test abs(Eq2 - sum(p .* Wl .* ov .^ 2)) < 1e-12
            Rd = reduce(hcat, [vec(transpose(p) * dW[j] * Wl * S) for j in 1:N])
            @test maximum(abs.(EG.response(law, m, ℓ) .- Rd)) < 1e-12
        end
    end
    for ℓ in (1, 10, 1000, 2^20), a in (1, 2, 2^N)
        Wl = lag(ℓ)
        @test maximum(abs(EG.transition_prob(m, S[a, :], S[b, :], ℓ) - Wl[a, b]) for b in 1:2^N) < 1e-12
    end
    # fluctuation–dissipation in equilibrium
    lawe = EG.gibbs_law(m)
    for ℓ in (0, 3, 1000, 2^20, 2^40)
        C0 = EG.two_time_correlation(lawe, m, ℓ); C1 = EG.two_time_correlation(lawe, m, ℓ + 1)
        @test maximum(abs.(EG.response(lawe, m, ℓ) ./ β .- (C0 .- C1))) < 1e-12
    end
end

@testset "ExactGlauber low T: consistency without enumeration (N = 64, β = 6)" begin
    N = 64; rng = StableRNG(64)
    m = EG.zero_field_chain(lowT_couplings(rng, N), 6.0)
    for law0 in (EG.uniform_law(N), EG.config_law(ones(Int, N))), k in (0, 10, 40)
        law = EG.evolve_law(law0, m, 2.0^k * N)
        pk = EG.domain_size_distribution(law)
        @test abs(sum(pk) - 1) < 1e-12
        @test minimum(pk) > -1e-12
        nw = EG.wall_number_distribution(law, m); wp = EG.wall_profile(law, m)
        @test abs(sum(nw) - 1) < 1e-12
        @test minimum(nw) > -1e-12
        @test minimum(wp) > -1e-12
        # the mean weighs each P(n walls) by n ≤ N - 1: absolute errors add up to ~N times theirs
        @test abs(sum((0:N-1) .* nw) - sum(wp)) < 1e-11
        for _ in 1:3
            σ, lp = EG.sample_config(law; rng)
            @test abs(lp - EG.config_logprob(law, σ)) < 1e-12
        end
    end
end
