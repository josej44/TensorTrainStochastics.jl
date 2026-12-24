isdefined(@__MODULE__, :EG) || (const EG = TensorTrainStochastics.ExactGlauber)
include(joinpath(@__DIR__, "exact_dense_refs.jl"))

# couplings of both signs in [0.3, 1.5], one of them zero when N ≥ 3
function test_couplings(rng, N)
    J = (0.3 .+ 1.2 .* rand(rng, N - 1)) .* rand(rng, (-1, 1), N - 1)
    N >= 3 && (J[2] = 0.0)
    return J
end

# p0 W^(2^20) in 256-bit arithmetic (the Float64 power loses ~5e-13 at β = 3)
function bigfloat_evolve_2pow20(p0, m)
    setprecision(BigFloat, 256) do
        N = nsites(m); S = EG.dense_spins(N)
        W = zeros(BigFloat, 2^N, 2^N)
        for a in 1:2^N, i in 1:N
            hl = (i > 1 ? big(m.J[i-1]) * S[a, i-1] : big(0)) + (i < N ? big(m.J[i]) * S[a, i+1] : big(0))
            pup = (1 + tanh(big(m.β) * hl)) / 2
            pst = S[a, i] == 1 ? pup : 1 - pup
            b = ((a - 1) ⊻ (1 << (i - 1))) + 1
            W[a, a] += pst / N; W[a, b] += (1 - pst) / N
        end
        for _ in 1:20
            W = W * W
        end
        Float64.(vec(transpose(big.(p0)) * W))
    end
end

@testset "ExactGlauber laws: every observable against W^n (N = $N, β = $β)" for N in (2, 3, 6, 8), β in (0.5, 1.3, 3.0)
    rng = StableRNG(100N + round(Int, 10β))
    J = test_couplings(rng, N)
    m = EG.zero_field_chain(J, β); W = EG.dense_W(m); S = EG.dense_spins(N)
    for (name, law0, p0) in dense_starts(N, J, rng)
        for n in (0, 1, 2, 5, 10, 44, 45, 46, 100, 1000, 2^20)
            law = EG.evolve_law(law0, m, n)
            p = (n == 2^20 && N <= 6) ? bigfloat_evolve_2pow20(p0, m) : dense_evolve(p0, W, n)
            for (obs, err) in compare_all(law, m, p, S)
                @test err < 1e-12
            end
        end
    end
end

@testset "ExactGlauber laws: continuous time against exp(Nt(W - 1)) (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(7N)
    J = test_couplings(rng, N)
    m = EG.zero_field_chain(J, 1.3); W = EG.dense_W(m); S = EG.dense_spins(N)
    for (name, law0, p0) in dense_starts(N, J, rng), t in (0.0, 0.3, 2.5, 40.0)
        law = EG.evolve_law(law0, m, t; time = :continuous)
        @test EG.ncomponents(law) == 1
        p = vec(transpose(p0) * exp(N * t * (W - I)))
        for (obs, err) in compare_all(law, m, p, S)
            @test err < 1e-12
        end
    end
end

@testset "ExactGlauber laws: protocols with two temperatures (N = 6)" begin
    rng = StableRNG(11)
    N = 6; J = test_couplings(rng, N); S = EG.dense_spins(N)
    m1 = EG.zero_field_chain(J, 1.2); m2 = EG.zero_field_chain(J, 0.5)
    W1 = EG.dense_W(m1); W2 = EG.dense_W(m2)
    for (name, law0, p0) in dense_starts(N, J, rng)
        for (n1, n2) in ((6, 8), (3, 50), (60, 70))
            law = EG.evolve_law(EG.evolve_law(law0, m1, n1), m2, n2)
            p = vec(transpose(p0) * W1^n1 * W2^n2)
            for (obs, err) in compare_all(law, m2, p, S)
                @test err < 1e-12
            end
        end
        # continuous then discrete
        law = EG.evolve_law(EG.evolve_law(law0, m1, 0.7; time = :continuous), m2, 9)
        p = vec(transpose(p0) * exp(N * 0.7 * (W1 - I)) * W2^9)
        @test maximum(e for (_, e) in compare_all(law, m2, p, S)) < 1e-12
        # three discrete stages: the components multiply (~35 000 here), one start is enough
        name == "product" || continue
        law = EG.evolve_law(EG.evolve_law(EG.evolve_law(law0, m1, 4), m2, 5), m1, 6)
        p = vec(transpose(p0) * W1^4 * W2^5 * W1^6)
        @test maximum(e for (_, e) in compare_all(law, m1, p, S)) < 1e-12
    end
end

@testset "ExactGlauber laws: m and G against the recurrences (N = 64)" begin
    rng = StableRNG(64)
    N = 64; m = EG.zero_field_chain(randn(rng, N - 1), 1.0)
    m0 = fill(0.8, N); G0 = m0 * m0'; G0[diagind(G0)] .= 1
    law0 = EG.product_law(m0)
    for n in (1, 640, 6400)
        law = EG.evolve_law(law0, m, n)
        @test maximum(abs.(EG.magnetization(law) .- vec(EG.exact_m(m, m0, [n])))) < 1e-12
        @test maximum(abs.(EG.pair_correlations(law) .- only(EG.exact_G_steps(m, G0, [n])))) < 1e-12
    end
    # n = 2^k against exact_G_squaring (N ≤ 16)
    m16 = EG.zero_field_chain(randn(rng, 15), 1.5)
    Gs = EG.exact_G_squaring(m16, Matrix(1.0I, 16, 16), 24)
    for k in (0, 5, 12, 18, 24)
        law = EG.evolve_law(EG.uniform_law(16), m16, 2^k)
        @test maximum(abs.(EG.pair_correlations(law) .- Gs[k+1])) < 1e-12
    end
end

@testset "ExactGlauber laws: against the tensor train (N = 6)" begin
    rng = StableRNG(6)
    N = 6; J = test_couplings(rng, N); m = EG.zero_field_chain(J, 1.3)
    A = build_transition_tensortrain(m; update_rule = :sequential)
    m0 = 2 .* rand(rng, N) .- 1
    P0 = [[(1 - x) / 2, (1 + x) / 2] for x in m0]
    for n in (1, 7, 30)
        B = distribution_b_tt(A, P0, n, 64, identity, false)          # bond 64: no truncation
        law = EG.evolve_law(EG.product_law(m0), m, n)
        for x in all_configs(N, 2)
            @test EG.config_prob(law, 2 .* x .- 3) ≈ tt_value(B, x) atol = 1e-12
        end
        p = EG.domain_size_distribution(law)
        @test maximum(abs(p[l] - cluster_size_prob(B, l)) for l in 1:N) < 1e-12
        # same generic functions, one method per law type
        # window 3:6 avoids the bond with J₂ = 0 (the tensor-train version counts it as 1/2)
        @test EG.wall_density(law, m; window = 3:6) ≈ wall_density(B, m; window = 3:6) atol = 1e-12
        @test all(spatial_correlation(law, r) ≈ spatial_correlation(B, r) for r in 1:N-1)
    end
end

@testset "ExactGlauber laws: exact samples (N = 6)" begin
    rng = StableRNG(9)
    N = 6; J = test_couplings(rng, N); m = EG.zero_field_chain(J, 1.0)
    law = EG.evolve_law(EG.product_law(2 .* rand(rng, N) .- 1), m, 9)
    S = EG.dense_spins(N)
    p = [EG.config_prob(law, S[a, :]) for a in 1:2^N]
    ns = 20000; h = zeros(Int, 2^N); maxlp = 0.0
    for s in 1:ns
        σ, lp = EG.sample_config(law; rng)
        h[dense_index(σ)] += 1
        s <= 300 && (maxlp = max(maxlp, abs(lp - EG.config_logprob(law, σ))))
    end
    χ2 = sum((h[a] - ns * p[a])^2 / (ns * p[a]) for a in 1:2^N if p[a] > 0)
    dof = 2^N - 1
    @test χ2 < dof + 5 * sqrt(2dof)
    @test maxlp < 1e-10
end

@testset "ExactGlauber laws: sums, limits and distances" begin
    rng = StableRNG(5)
    # domains (:package) sum to 1; the wall-number law sums to 1
    m32 = EG.zero_field_chain(randn(rng, 31), 1.0)
    law = EG.evolve_law(EG.uniform_law(32), m32, 3200)
    @test sum(EG.domain_size_distribution(law)) ≈ 1 atol = 1e-12
    @test sum(EG.wall_number_distribution(law, m32)) ≈ 1 atol = 1e-12
    @test EG.domain_size_distribution(law; lmax = 5) ≈ EG.domain_size_distribution(law)[1:5] atol = 1e-14
    @test EG.domain_size_distribution(law, m32; convention = :walls, lmax = 7) ≈
          EG.domain_size_distribution(law, m32; convention = :walls)[1:7] atol = 1e-14
    # n → ∞ gives π
    N = 6; J = test_couplings(rng, N); m = EG.zero_field_chain(J, 1.3); S = EG.dense_spins(N)
    law = EG.evolve_law(EG.config_law(ones(Int, N)), m, 2^50)
    @test maximum(abs(EG.config_prob(law, S[a, :]) - EG.dense_pi(m)[a]) for a in 1:2^N) < 1e-12
    @test all(EG.config_logprob(law, S[a, :]) ≈ EG.equilibrium_logprob(m, S[a, :]) for a in 1:2^N)
    # distances: exact against the dense laws, samples within 5 standard errors
    law = EG.evolve_law(EG.config_law(ones(Int, N)), m, 30)
    p0 = zeros(2^N); p0[end] = 1                                 # all spins +1
    p = dense_evolve(p0, EG.dense_W(m), 30)
    peq = EG.dense_pi(m)
    tv = EG.tv_distance(law, m); kl = EG.kl_divergence(law, m)
    @test tv.value ≈ sum(abs.(p .- peq)) / 2 atol = 1e-12
    @test kl.value ≈ sum(p[a] * log(p[a] / peq[a]) for a in 1:2^N if p[a] > 0) atol = 1e-12
    @test tv.stderr == 0
    for (f, ref) in ((EG.tv_distance, tv.value), (EG.kl_divergence, kl.value))
        est = f(law, m; exact = false, nsamples = 4000, rng = StableRNG(3))
        @test abs(est.value - ref) < 5 * est.stderr
    end
    @test EG.tv_distance(EG.gibbs_law(m), m).value < 1e-12
end

@testset "ExactGlauber laws: domain sizes at low temperature (β = $β)" for β in (4.0, 6.0, 8.0)
    # the elimination without pivoting divided by pivots that were only rounding noise
    # (1 - tanh βJ): sums of 1e76 instead of 1 at β = 6
    N = 32
    J = [(-1)^(i ÷ 5) * (1 + 4 * abs(sin(i))) for i in 1:N-1]
    m = EG.zero_field_chain(J, β); g = sign.(J)
    for law0 in (EG.uniform_law(N), EG.config_law(ones(Int, N))), sweeps in (1, 2^10, 2^40)
        law = EG.evolve_law(law0, m, sweeps * N)
        p = EG.domain_size_distribution(law)
        @test abs(sum(p) - 1) < 1e-12
        @test minimum(p) > -1e-12
        # against one pivoted Pfaffian per domain
        D = EG.domain_size_distribution(law, m; convention = :walls, lmax = 4)
        for l in 1:4
            ref = sum(EG.segment_prob(law, i, [Int(k == i || k == i + l ? -g[k] : g[k]) for k in i:i+l])
                      for i in 1:N-l-1) / (N - l - 1)
            @test abs(D[l] - ref) < 1e-11
        end
    end
end

@testset "ExactGlauber laws: argument checks" begin
    m = EG.zero_field_chain([1.0, 0.5, -1.0], 1.0)
    law = EG.uniform_law(4)
    @test_throws ArgumentError EG.evolve_law(law, ChainModel(ones(3), [0.1, 0, 0, 0], 1.0), 5)   # h ≠ 0
    @test_throws ArgumentError EG.gibbs_law(ChainModel(ones(3), [0.1, 0, 0, 0], 1.0))
    @test_throws ArgumentError EG.evolve_law(law, m, 2.5)                       # not an integer
    @test_throws ArgumentError EG.evolve_law(law, m, -1)
    @test_throws ArgumentError EG.evolve_law(law, m, 1; time = :weird)
    @test_throws ArgumentError EG.evolve_law(EG.uniform_law(5), m, 1)           # sizes
    @test_throws ArgumentError EG.product_law([0.3])                            # N ≥ 2
    @test_throws ArgumentError EG.product_law([0.3, 1.2])
    @test_throws ArgumentError EG.config_law([1, 0, 1])
    @test_throws ArgumentError EG.config_prob(law, [1, 1, 1])
    @test_throws ArgumentError EG.correlation(law, [1, 1])
    @test_throws ArgumentError EG.segment_prob(law, 3, [1, 1])
    @test_throws ArgumentError EG.domain_size_distribution(law; convention = :walls)   # needs the model
    @test_throws ArgumentError EG.domain_size_distribution(EG.uniform_law(2), EG.zero_field_chain([1.0], 1.0); convention = :walls)
    @test_throws ArgumentError EG.domain_size_distribution(law; lmax = 5)
    @test_throws ArgumentError EG.spatial_correlation(law, 4)
    @test_throws ArgumentError EG.tv_distance(EG.uniform_law(13), EG.zero_field_chain(ones(12), 1.0); exact = true)
    # continuous evolution accepts any real time; discrete accepts integer-valued reals
    @test EG.evolve_law(law, m, 0.25; time = :continuous) isa EG.GlauberLaw
    @test EG.magnetization(EG.evolve_law(EG.config_law([1, 1, 1, 1]), m, 2.0^40)) ≈
          EG.magnetization(EG.evolve_law(EG.config_law([1, 1, 1, 1]), m, 2^40)) atol = 1e-15
end

# e^{Mt} and B^t in 512-bit arithmetic from the tanh definition of the coefficients
function bigfloat_M(m)
    N = nsites(m); b = big(m.β); Jb = big.(m.J)
    Jl = [big(0); Jb]; Jr = [Jb; big(0)]
    am = (tanh.(b .* (Jl .+ Jr)) .+ tanh.(b .* (Jl .- Jr))) ./ 2
    ap = (tanh.(b .* (Jl .+ Jr)) .- tanh.(b .* (Jl .- Jr))) ./ 2
    M = Matrix{BigFloat}(-I, N, N)
    for i in 1:N-1
        M[i+1, i] = am[i+1]; M[i, i+1] = ap[i]
    end
    return M
end
function bigfloat_expM(m, t)
    setprecision(BigFloat, 512) do
        M = bigfloat_M(m); N = size(M, 1)
        s = max(0, ceil(Int, log2(t)) + 8)
        A = M .* (big(t) / big(2)^s)
        E = Matrix{BigFloat}(I, N, N); P = copy(E)
        for n in 1:60
            P = P * A / n; E = E + P
        end
        for _ in 1:s
            E = E * E
        end
        Float64.(E)
    end
end
function bigfloat_Bpow(m, t::Integer)
    setprecision(BigFloat, 512) do
        N = nsites(m); B = Matrix{BigFloat}(I, N, N) + bigfloat_M(m) / N
        R = Matrix{BigFloat}(I, N, N)
        while t > 0
            isodd(t) && (R = R * B)
            t >>= 1
            t > 0 && (B = B * B)
        end
        Float64.(R)
    end
end

@testset "ExactGlauber laws: very different couplings" begin
    # a high barrier between low bonds: the spectral e^{Mt} alone had errors 7e-12 (N = 4) and
    # 3e-9 (N = 24) at short times, from d_p/d_q times cancellations between modes
    β = 1 / 0.35
    rng = StableRNG(24)
    cases = [[1.0, 5.0, 1.0], [1.0, 1.0, 8.0, 1.0], 1 .+ randexp(rng, 23)]
    for J in cases
        m = EG.zero_field_chain(J, β); N = nsites(m)
        for t in (2.0^-4, 0.5, 1.0, 16.0, 256.0)
            @test maximum(abs.(real(EG._expM(m, t))[2:end, 2:end] .- bigfloat_expM(m, t))) < 1e-12
        end
        for t in (1, 2, 37, 1000)
            @test maximum(abs.(EG.exact_propagator(m, t) .- bigfloat_Bpow(m, t))) < 1e-12
        end
        G0 = EG.equilibrium_G(EG.zero_field_chain(J, 0.3))
        @test EG.exact_autocorr(m, G0, [0, 3, 500]) ≈ reduce(hcat, [diag(bigfloat_Bpow(m, t) * G0) for t in (0, 3, 500)]) atol = 1e-12
        if N <= 6
            # the laws: continuous and discrete against dense enumeration
            W = EG.dense_W(m); S = EG.dense_spins(N); p0 = fill(2.0^-N, 2^N)
            for t in (0.5, 4.0)
                law = EG.evolve_law(EG.uniform_law(N), m, t; time = :continuous)
                p = vec(transpose(p0) * exp(N * t * (W - I)))
                @test maximum(e for (_, e) in compare_all(law, m, p, S)) < 1e-12
            end
            law = EG.evolve_law(EG.uniform_law(N), m, 7)
            @test maximum(e for (_, e) in compare_all(law, m, dense_evolve(p0, W, 7), S)) < 1e-12
        end
    end
    # long times, strongly disordered chain (the spectral formula had 1.6e-11 here)
    m = EG.zero_field_chain(cases[3], β)
    for t in (2.0^12, 2.0^16, 2.0^20, 2.0^30)
        @test maximum(abs.(real(EG._expM(m, t))[2:end, 2:end] .- bigfloat_expM(m, t))) < 1e-12
    end
    # β = 8: the spectral formula had 1.3e-8 here
    m = EG.zero_field_chain([(-1)^(i ÷ 5) * (1 + 4 * abs(sin(i))) for i in 1:31], 8.0)
    for t in (2.0^12, 2.0^20, 2.0^40)
        @test maximum(abs.(real(EG._expM(m, t))[2:end, 2:end] .- bigfloat_expM(m, t))) < 1e-12
    end
end
