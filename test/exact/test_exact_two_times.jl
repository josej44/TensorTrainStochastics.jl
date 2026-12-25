isdefined(@__MODULE__, :EG) || (const EG = TensorTrainStochastics.ExactGlauber)
isdefined(@__MODULE__, :dense_starts) || include(joinpath(@__DIR__, "exact_dense_refs.jl"))

# couplings of both signs in [0.3, 1.5], one of them zero when N ≥ 3
function couplings_2t(rng, N)
    J = (0.3 .+ 1.2 .* rand(rng, N - 1)) .* rand(rng, (-1, 1), N - 1)
    N >= 3 && (J[2] = 0.0)
    return J
end

lag_matrix(W, ℓ, time, N) = time == :discrete ? EG._matpow(W, ℓ) : exp(N * ℓ * (W - I))

# ∂W/∂hⱼ at h = 0, from the definition of the heat-bath rates
function dense_dW(m, j)
    N = nsites(m); S = EG.dense_spins(N); D = zeros(2^N, 2^N)
    for a in 1:2^N
        f = (j > 1 ? m.J[j-1] * S[a, j-1] : 0.0) + (j < N ? m.J[j] * S[a, j+1] : 0.0)
        d = -S[a, j] * m.β * (1 - tanh(m.β * f)^2) / (2N)
        b = ((a - 1) ⊻ (1 << (j - 1))) + 1
        D[a, b] += d; D[a, a] -= d
    end
    return D
end

# the sequential matrix of `m` tilted by e^{-s} per flip
function dense_tilted(W, s)
    T = W .* exp(-s)
    T[diagind(T)] .= diag(W)
    return T
end

# W^(2^k) for k ∈ ks in 256-bit arithmetic, from the tanh definition of the rates
function bigfloat_W_powers(m, ks)
    setprecision(BigFloat, 256) do
        N = nsites(m); S = EG.dense_spins(N); β = big(m.β); J = big.(m.J)
        W = zeros(BigFloat, 2^N, 2^N)
        for a in 1:2^N, i in 1:N
            hl = (i > 1 ? J[i-1] * S[a, i-1] : big(0)) + (i < N ? J[i] * S[a, i+1] : big(0))
            pup = (1 + tanh(β * hl)) / 2
            pst = S[a, i] == 1 ? pup : 1 - pup
            b = ((a - 1) ⊻ (1 << (i - 1))) + 1
            W[a, a] += pst / N; W[a, b] += (1 - pst) / N
        end
        out = Dict{Int,Matrix{BigFloat}}(); k = 0
        for kk in sort(collect(ks))
            while k < kk
                W = W * W; k += 1
            end
            out[kk] = copy(W)
        end
        out
    end
end

@testset "ExactGlauber two times against W^ℓ (N = $N, β = $β)" for N in (2, 3, 6), β in (0.5, 1.3, 3.0)
    rng = StableRNG(100N + round(Int, 10β))
    J = couplings_2t(rng, N)
    m = EG.zero_field_chain(J, β); W = EG.dense_W(m); S = EG.dense_spins(N)
    prs = EG._pair_list(N)
    PS = reduce(hcat, [S[:, i] .* S[:, j] for (i, j) in prs])
    ov = (S * S') ./ N
    for (name, law0, p0) in dense_starts(N, J, rng), n1 in (0, 9, 50)
        law = EG.evolve_law(law0, m, n1); p = dense_evolve(p0, W, n1)
        for (ℓ, time) in ((0, :discrete), (1, :discrete), (13, :discrete), (44, :discrete), (45, :discrete),
                          (1000, :discrete), (0.7, :continuous))
            Wl = lag_matrix(W, ℓ, time, N)
            @test maximum(abs.(EG.two_time_correlation(law, m, ℓ; time) .- EG.dense_C(p, Wl))) < 1e-12
            pairs, Q = EG.two_time_pairs(law, m, ℓ; time)
            @test pairs == prs
            ex = [sum(p .* PS[:, y] .* (Wl * PS[:, x])) for x in eachindex(prs), y in eachindex(prs)]
            @test maximum(abs.(Q .- ex)) < 1e-12
            Eq, Eq2 = EG.overlap_moments(law, m, ℓ; time)
            @test abs(Eq - sum(p .* Wl .* ov)) < 1e-12
            @test abs(Eq2 - sum(p .* Wl .* ov .^ 2)) < 1e-12
            if time == :discrete
                Rd = reduce(hcat, [vec(transpose(p) * dense_dW(m, j) * Wl * S) for j in 1:N])
                @test maximum(abs.(EG.response(law, m, ℓ) .- Rd)) < 1e-12
            end
        end
    end
    # rows of W^ℓ, and the joint law of the two times
    for (ℓ, time) in ((0, :discrete), (5, :discrete), (60, :discrete), (0.3, :continuous)), a in (1, 2^N)
        Wl = lag_matrix(W, ℓ, time, N)
        @test maximum(abs(EG.transition_prob(m, S[a, :], S[b, :], ℓ; time) - Wl[a, b]) for b in 1:2^N) < 1e-12
    end
    law = EG.evolve_law(EG.uniform_law(N), m, 7); p = dense_evolve(fill(2.0^-N, 2^N), W, 7); W9 = EG._matpow(W, 9)
    @test maximum(abs(EG.config_prob(law, S[a, :]) * EG.transition_prob(m, S[a, :], S[b, :], 9) - p[a] * W9[a, b])
                  for a in 1:2^N, b in 1:2^N) < 1e-12
    # fluctuation–dissipation in equilibrium: T R = C(ℓ) - C(ℓ+1)
    lawe = EG.gibbs_law(m)
    for ℓ in (0, 3, 100, 2^40)
        C0 = EG.two_time_correlation(lawe, m, ℓ); C1 = EG.two_time_correlation(lawe, m, ℓ + 1)
        @test maximum(abs.(EG.response(lawe, m, ℓ) ./ β .- (C0 .- C1))) < 1e-12
    end
end

@testset "ExactGlauber response against finite differences in h (N = 6)" begin
    rng = StableRNG(61)
    N = 6; J = couplings_2t(rng, N); β = 1.3
    m = EG.zero_field_chain(J, β); W = EG.dense_W(m); S = EG.dense_spins(N)
    m0 = 2 .* rand(rng, N) .- 1
    law = EG.evolve_law(EG.product_law(m0), m, 11)
    p = dense_evolve(EG.dense_product_law((1 .+ m0) ./ 2), W, 11)
    ℓ = 17; Wl = EG._matpow(W, ℓ)
    # five-point stencil: truncation ~δ⁴, rounding ~eps/δ
    δ = 1e-3
    Wh(j, x) = EG.dense_W(ChainModel(J, [k == j ? x : 0.0 for k in 1:N], β))
    Rfd = reduce(hcat, [vec(transpose(p) * ((8 .* (Wh(j, δ) .- Wh(j, -δ)) .- (Wh(j, 2δ) .- Wh(j, -2δ))) ./ (12δ)) * Wl * S)
                        for j in 1:N])
    @test maximum(abs.(EG.response(law, m, ℓ) .- Rfd)) < 1e-10
end

@testset "ExactGlauber exact two-time samples (N = 3)" begin
    rng = StableRNG(33)
    N = 3; m = EG.zero_field_chain([0.9, -0.6], 1.1); W = EG.dense_W(m); S = EG.dense_spins(N)
    m0 = [0.5, -0.2, 0.8]
    law = EG.evolve_law(EG.product_law(m0), m, 4)
    p = dense_evolve(EG.dense_product_law((1 .+ m0) ./ 2), W, 4); W5 = EG._matpow(W, 5)
    joint = p .* W5
    counts = zeros(2^N, 2^N); nsamp = 4000; lperr = 0.0
    for _ in 1:nsamp
        σs, σt, lp = EG.sample_two_times(law, m, 5; rng)
        a, b = dense_index(σs), dense_index(σt)
        counts[a, b] += 1
        lperr = max(lperr, abs(lp - log(joint[a, b])))
    end
    expected = nsamp .* joint
    keep = expected .> 5
    dof = count(keep) - 1
    χ2 = sum((counts[keep] .- expected[keep]) .^ 2 ./ expected[keep])
    @test χ2 < dof + 5sqrt(2dof)
    @test lperr < 1e-10
end

@testset "ExactGlauber spectrum and relaxation times (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(7 + N)
    J = couplings_2t(rng, N); m = EG.zero_field_chain(J, 1.4)
    W = EG.dense_W(m); π_ = EG.dense_pi(m)
    Ws = Diagonal(sqrt.(π_)) * W * Diagonal(1 ./ sqrt.(π_)); Ws = Symmetric((Ws + Ws') / 2)
    κ = EG.relaxation_rates(m)
    @test issorted(κ) && all(>(0), κ) && sum(κ) ≈ N
    ev = sort([1 - sum(κ[k] for k in 1:N if (A >> (k - 1)) & 1 == 1; init = 0.0) / N for A in 0:2^N-1])
    @test maximum(abs.(ev .- eigvals(Ws))) < 1e-12
    # sectors of the global spin flip (configuration a ↔ 2^N + 1 - a)
    F = zeros(2^N, 2^N); for a in 1:2^N; F[a, 2^N+1-a] = 1; end
    λodd = maximum(eigvals(Symmetric(Ws * (I - F) / 2)))
    # slowest eigenvalue of each sector, exp(-1/τ) (absolute accuracy; with N = 2 the even one is 0)
    λeven = sort(eigvals(Symmetric(Ws * (I + F) / 2)); rev = true)[2]
    @test abs(exp(-1 / EG.relaxation_time(m)) - λodd) < 1e-12
    @test abs(exp(-1 / EG.relaxation_time(m; parity = :even)) - λeven) < 1e-12
    @test EG.relaxation_time(m; time = :continuous) ≈ 1 / κ[1]
    @test EG.relaxation_time(m; time = :continuous, parity = :even) ≈ 1 / (κ[1] + κ[2])
end

@testset "ExactGlauber activity against the tilted W (N = $N)" for N in (2, 3, 6, 7)
    rng = StableRNG(17 + N)
    J = couplings_2t(rng, N); m = EG.zero_field_chain(J, 1.2); W = EG.dense_W(m)
    @test abs(EG.activity_scgf(m, 0.0)) < 1e-14
    for s in (-0.7, 0.0, 0.4, 2.0)
        λ = maximum(real.(eigvals(dense_tilted(W, s))))
        @test abs(EG.activity_scgf(m, s) - log(λ)) < 1e-12
        @test abs(EG.activity_scgf(m, s; time = :continuous) - N * (λ - 1)) < 1e-12
    end
end

@testset "ExactGlauber low temperature and huge times (N = 6, β = $β)" for β in (4.0, 8.0)
    rng = StableRNG(round(Int, 50β))
    N = 6; J = 1 .+ randexp(rng, N - 1)
    m = EG.zero_field_chain(J, β); S = EG.dense_spins(N)
    m0 = 2 .* rand(rng, N) .- 1
    law0 = EG.product_law(m0)
    ks = (5, 10, 20, 30, 40, 50)
    Wk = bigfloat_W_powers(m, ks)
    p0 = EG.dense_product_law((1 .+ m0) ./ 2)
    for k in ks
        p = Float64.(vec(transpose(big.(p0)) * Wk[k]))
        law = EG.evolve_law(law0, m, 2^k)
        @test maximum(abs(EG.config_prob(law, S[a, :]) - p[a]) for a in 1:2^N) < 1e-12
        @test maximum(abs.(EG.magnetization(law) .- S' * p)) < 1e-12
        @test maximum(abs.(EG.pair_correlations(law) .- EG.dense_G(p))) < 1e-12
    end
    # C(s + ℓ, s) with s = 2^20 and ℓ = 2^k against the 256-bit powers
    law = EG.evolve_law(law0, m, 2^20)
    p = setprecision(() -> vec(transpose(big.(p0)) * Wk[20]), BigFloat, 256)
    for k in (10, 30, 50)
        Cb = setprecision(BigFloat, 256) do
            Float64.(Matrix(((p .* S)' * Wk[k] * S)'))
        end
        @test maximum(abs.(EG.two_time_correlation(law, m, 2^k) .- Cb)) < 1e-12
    end
    # relative accuracy of the slow rates: Π κ = det(-M) in 256-bit arithmetic
    detM = setprecision(BigFloat, 256) do
        b = big(β); Jl = big.([0.0; J]); Jr = big.([J; 0.0])
        am = (tanh.(b .* (Jl .+ Jr)) .+ tanh.(b .* (Jl .- Jr))) ./ 2
        ap = (tanh.(b .* (Jl .+ Jr)) .- tanh.(b .* (Jl .- Jr))) ./ 2
        d0, d1 = big(1), big(1)
        for i in 2:N
            d0, d1 = d1, d1 - ap[i-1] * am[i] * d0
        end
        Float64(d1)
    end
    κ = EG.relaxation_rates(m)
    @test prod(κ) ≈ detM rtol = 1e-12
    β == 8.0 && @test κ[1] < 1e-16           # below eps: out of reach of a dense eigensolver
    @test abs(EG.activity_scgf(m, 0.0)) < 1e-14
end

@testset "ExactGlauber two times: argument checks" begin
    m = EG.zero_field_chain([1.0, 0.5], 1.0); law = EG.uniform_law(3)
    mh = ChainModel([1.0, 0.5], [0.0, 0.1, 0.0], 1.0)
    @test_throws ArgumentError EG.two_time_correlation(law, mh, 3)
    @test_throws ArgumentError EG.two_time_pairs(law, mh, 3)
    @test_throws ArgumentError EG.overlap_moments(law, mh, 3)
    @test_throws ArgumentError EG.response(law, mh, 3)
    @test_throws ArgumentError EG.transition_prob(mh, [1, 1, 1], [1, 1, 1], 3)
    @test_throws ArgumentError EG.sample_two_times(law, mh, 3)
    @test_throws ArgumentError EG.relaxation_rates(mh)
    @test_throws ArgumentError EG.relaxation_time(mh)
    @test_throws ArgumentError EG.activity_scgf(mh, 0.1)
    @test_throws ArgumentError EG.two_time_correlation(law, m, 2.5)
    @test_throws ArgumentError EG.two_time_correlation(law, m, -1)
    @test_throws ArgumentError EG.two_time_correlation(law, m, 2; time = :other)
    @test_throws ArgumentError EG.two_time_correlation(EG.uniform_law(4), m, 2)
    @test_throws ArgumentError EG.transition_prob(m, [1, 1], [1, 1, 1], 3)
    @test_throws ArgumentError EG.transition_prob(m, [1, 0, 1], [1, 1, 1], 3)
    @test_throws ArgumentError EG.relaxation_time(m; parity = :other)
    @test_throws ArgumentError EG.relaxation_time(m; time = :other)
    @test_throws ArgumentError EG.activity_scgf(m, 0.1; time = :other)
    @test EG.two_time_correlation(law, m, 2.5; time = :continuous) isa Matrix{Float64}
end

@testset "ExactGlauber overlap: row by row = diagonal of two_time_pairs (N = 12)" begin
    N = 12; rng = StableRNG(12)
    m = EG.zero_field_chain(randn(rng, N - 1), 1.5)
    for law0 in (EG.product_law(2 .* rand(rng, N) .- 1), EG.config_law(ones(Int, N))), ℓ in (0, 7, 1200)
        law = EG.evolve_law(law0, m, 3N)
        prs, Q = EG.two_time_pairs(law, m, ℓ)
        Eq, Eq2 = EG.overlap_moments(law, m, ℓ)
        @test Eq2 ≈ (N + 2 * sum(Q[p, p] for p in eachindex(prs))) / N^2 atol = 1e-12
    end
end
