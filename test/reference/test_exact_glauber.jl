isdefined(@__MODULE__, :ExactGlauber) || include(joinpath(@__DIR__, "ExactGlauber.jl"))
const EG = ExactGlauber
using SpecialFunctions: besselix

# open chain with h = 0 and Gaussian couplings of both signs
zero_field_chain(N; rng, β) = ChainModel(randn(rng, N - 1), zeros(N), β)

# diag(B^t G0) with B built in 512-bit arithmetic from the tanh definition of a±, t::BigInt
function bigfloat_autocorr(m, G0, t::Integer)
    setprecision(BigFloat, 512) do
        N = nsites(m); β = big(m.β)
        Jl = big.([0.0; m.J]); Jr = big.([m.J; 0.0])
        am = (tanh.(β .* (Jl .+ Jr)) .+ tanh.(β .* (Jl .- Jr))) ./ 2
        ap = (tanh.(β .* (Jl .+ Jr)) .- tanh.(β .* (Jl .- Jr))) ./ 2
        B = zeros(BigFloat, N, N)
        for i in 1:N
            B[i, i] = 1 - big(1) / N
            i > 1 && (B[i, i-1] = am[i] / N)
            i < N && (B[i, i+1] = ap[i] / N)
        end
        R = Matrix{BigFloat}(I, N, N); P = B; t = BigInt(t)
        while t > 0
            isodd(t) && (R = R * P)
            t >>= 1
            t > 0 && (P = P * P)
        end
        Float64.(diag(R * big.(G0)))
    end
end

# product law with P(σᵢ = +1) = p: m = 2p - 1, G_ij = m_i m_j (i ≠ j), G_ii = 1
function product_G(p)
    m0 = 2 .* p .- 1
    G = m0 * m0'
    G[diagind(G)] .= 1
    return m0, G
end

@testset "ExactGlauber A1: coefficients and the tanh identity (N = $N)" for N in (2, 3, 6)
    m = zero_field_chain(N; rng = StableRNG(500 + N), β = 0.9)
    am, ap = EG.glauber_coefficients(m)
    @test am[1] == 0 && ap[N] == 0
    S = EG.dense_spins(N)
    hloc(a, i) = (i > 1 ? m.J[i-1] * S[a, i-1] : 0.0) + (i < N ? m.J[i] * S[a, i+1] : 0.0)
    rhs(a, i) = (i > 1 ? am[i] * S[a, i-1] : 0.0) + (i < N ? ap[i] * S[a, i+1] : 0.0)
    @test all(isapprox(tanh(m.β * hloc(a, i)), rhs(a, i); atol = 1e-14) for a in 1:2^N, i in 1:N)
    # the stable form equals the definition ½[tanh β(J_{i-1}+J_i) ± tanh β(J_{i-1}-J_i)]
    Jl = [0.0; m.J]; Jr = [m.J; 0.0]
    @test am ≈ (tanh.(m.β .* (Jl .+ Jr)) .+ tanh.(m.β .* (Jl .- Jr))) ./ 2
    @test ap ≈ (tanh.(m.β .* (Jl .+ Jr)) .- tanh.(m.β .* (Jl .- Jr))) ./ 2
    X = EG.glauber_X(m); B = EG.glauber_B(m)
    @test Matrix(B) ≈ I + Matrix(X) / N
    @test all(X[i, i] == -1 for i in 1:N)
end

@testset "ExactGlauber A1: no cancellation for large βJ" begin
    m = ChainModel([40.0, 0.5, -30.0], zeros(4), 3.0)
    am, ap = EG.glauber_coefficients(m)
    big_def(sgn) = begin
        β = big(3.0); Jl = big.([0.0; m.J]); Jr = big.([m.J; 0.0])
        (tanh.(β .* (Jl .+ Jr)) .+ sgn .* tanh.(β .* (Jl .- Jr))) ./ 2
    end
    setprecision(BigFloat, 512) do
        @test all(isapprox.(am, Float64.(big_def(1)); rtol = 1e-12))
        @test all(isapprox.(ap, Float64.(big_def(-1)); rtol = 1e-12))
    end
    @test ap[2] != 0 && am[3] != 0                 # the Float64 tanh difference would give 0 here
end

@testset "ExactGlauber A2: m, G and C against enumeration (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(510 + N)
    m = zero_field_chain(N; rng, β = 1.1)
    W = EG.dense_W(m)
    p = rand(rng, N)
    P0 = EG.dense_product_law(p)
    m0, G0 = product_G(p)
    ts = 0:30
    Ms = EG.exact_m(m, m0, ts)
    Gs = EG.exact_G_steps(m, G0, ts)
    P = P0
    for r in eachindex(ts)
        @test isapprox(Ms[:, r], EG.dense_magnetization(P); atol = 1e-12)
        @test isapprox(Gs[r], EG.dense_G(P); atol = 1e-12)
        P = W' * P
    end
    # C(s + ℓ, s) = B^ℓ G(s), s = 5
    Ps = (W')^5 * P0
    Cs = EG.exact_C(m, Gs[6], 0:10)
    Wl = Matrix{Float64}(I, 2^N, 2^N)
    for ℓ in 0:10
        @test isapprox(Cs[ℓ+1], EG.dense_C(Ps, Wl); atol = 1e-12)
        Wl = Wl * W
    end
end

@testset "ExactGlauber A2: G by squaring = G step by step (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(520 + N)
    m = zero_field_chain(N; rng, β = 0.8)
    _, G0 = product_G(rand(rng, N))
    for G in (G0, Matrix{Float64}(I, N, N))
        sq = EG.exact_G_squaring(m, G, 8)
        st = EG.exact_G_steps(m, G, 2 .^ (0:8))
        @test all(isapprox(a, b; atol = 1e-12) for (a, b) in zip(sq, st))
    end
    @test_throws ArgumentError EG.exact_G_squaring(ChainModel(ones(64), zeros(65), 1.0), Matrix(1.0I, 65, 65), 2)
end

@testset "ExactGlauber A3: spectral autocorrelation (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(530 + N)
    m = zero_field_chain(N; rng, β = 1.3)
    B = Matrix(EG.glauber_B(m))
    Geq = EG.equilibrium_G(m)
    for G0 in (Matrix{Float64}(I, N, N), Geq)
        ts = [0, 1, 10, 1000]
        Cs = EG.exact_autocorr(m, G0, ts)
        direct = reduce(hcat, [diag(B^t * G0) for t in ts])
        @test isapprox(Cs, direct; atol = 1e-12)
        @test isapprox(Cs, EG.exact_autocorr_dense(m, G0, ts); atol = 1e-12)
    end
    # against enumeration: from the uniform law and from π
    W10 = EG.dense_W(m)^10
    u = fill(1 / 2^N, 2^N)
    @test isapprox(EG.exact_autocorr(m, Matrix(1.0I, N, N), [10])[:, 1], diag(EG.dense_C(u, W10)); atol = 1e-12)
    @test isapprox(EG.exact_autocorr(m, Geq, [10])[:, 1], diag(EG.dense_C(EG.dense_pi(m), W10)); atol = 1e-12)
    # slow rate: largest eigenvalue of B is exp(-slow_rate / N)
    @test maximum(real(eigvals(B))) ≈ exp(-EG.slow_rate(m) / N)
    # a time of a few relaxation times, where the autocorrelation is still O(e^-3)
    t3 = round(Int, 3N / EG.slow_rate(m))
    @test isapprox(EG.exact_autocorr(m, Geq, [t3]), EG.exact_autocorr_dense(m, Geq, [t3]); atol = 1e-11)
end

@testset "ExactGlauber A3: full propagator B^t (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(535 + N)
    m = zero_field_chain(N; rng, β = 1.3)
    B = Matrix(EG.glauber_B(m))
    for t in (0, 1, 10, 1000)
        @test isapprox(EG.exact_propagator(m, t), EG._matpow(B, t); atol = 1e-12)
    end
    # E[σᵢ(t) σⱼ(0)] against enumeration, from the uniform law and from π
    W10 = EG.dense_W(m)^10
    S = EG.dense_spins(N)
    for (P0, G0) in ((fill(1 / 2^N, 2^N), Matrix(1.0I, N, N)), (EG.dense_pi(m), EG.equilibrium_G(m)))
        C = [sum(P0[a] * S[a, j] * W10[a, b] * S[b, i] for a in 1:2^N, b in 1:2^N) for i in 1:N, j in 1:N]
        @test isapprox(EG.exact_propagator(m, 10) * G0, C; atol = 1e-12)
    end
    # its diagonal is the autocorrelation from the uniform law, also at huge times and with blocks
    for mm in (m, ChainModel([12.0, 0.3, 0.0, -10.0, 9.0], zeros(6), 1.5)), t in (7.0, 2.0^40, 2.0^64)
        n = nsites(mm)
        @test isapprox(diag(EG.exact_propagator(mm, t)), EG.exact_autocorr(mm, Matrix(1.0I, n, n), [t])[:, 1]; atol = 1e-12)
    end
    @test_throws ArgumentError EG.exact_propagator(m, -1)
    @test_throws ArgumentError EG.exact_propagator(ChainModel(ones(N - 1), fill(0.1, N), 1.0), 1)
end

@testset "ExactGlauber A3: zero couplings, large βJ and t = 0 edge cases" begin
    # a zero coupling splits the chain into independent blocks
    m = ChainModel([0.7, 0.0, -1.2, 0.4, 0.9], zeros(6), 1.1)
    for G0 in (Matrix(1.0I, 6, 6), EG.equilibrium_G(m))
        @test isapprox(EG.exact_autocorr(m, G0, [0, 3, 50, 2000]), EG.exact_autocorr_dense(m, G0, [0, 3, 50, 2000]); atol = 1e-12)
    end
    # widely different couplings: the similarity D spans many orders of magnitude, and the slow
    # mode is far below eps (here a Float64 eigensolver gets even its sign wrong). Reference:
    # B^t by squaring in 512-bit arithmetic, from the tanh definition of the coefficients.
    for (J, β, ks) in (([4.0, 0.3, -3.0, 0.2, 2.5], 2.0, (3, 10, 20, 24)),
                       ([12.0, 0.3, -10.0, 0.2, 9.0], 1.5, (40, 50, 54, 58)))
        m = ChainModel(J, zeros(6), β)
        Geq = EG.equilibrium_G(m)
        for G0 in (Matrix(1.0I, 6, 6), Geq), k in ks
            @test isapprox(EG.exact_autocorr(m, G0, [2.0^k])[:, 1], bigfloat_autocorr(m, G0, big(2)^k); atol = 1e-12)
        end
        @test EG.slow_rate(m) > 0
        @test all(isfinite, EG.exact_autocorr(m, Geq, [2.0^64]))
    end
    # N = 2 at very low temperature: 1 + μ/N reaches 0, and t = 0 must still give G0
    m2 = ChainModel([1.0], zeros(2), 50.0)
    C = EG.exact_autocorr(m2, Matrix(1.0I, 2, 2), [0, 1, 2])
    @test all(isfinite, C) && C[:, 1] ≈ [1.0, 1.0]
    @test isapprox(C, EG.exact_autocorr_dense(m2, Matrix(1.0I, 2, 2), [0, 1, 2]); atol = 1e-12)
end

@testset "ExactGlauber A4 and A6: equilibrium and dense enumeration (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(540 + N)
    m = zero_field_chain(N; rng, β = 0.7)
    π = EG.dense_pi(m)
    Geq = EG.equilibrium_G(m)
    @test isapprox(Geq, EG.dense_G(π); atol = 1e-12)
    am, ap = EG.glauber_coefficients(m)
    @test isapprox(EG._G_step(am, ap, Geq, N), Geq; atol = 1e-14)          # fixed point of A2
    S = EG.dense_spins(N)
    ρ = sum(sum(π[a] * (1 - sign(m.J[i]) * S[a, i] * S[a, i+1]) / 2 for a in 1:2^N) for i in 1:N-1) / (N - 1)
    @test EG.equilibrium_rho(m) ≈ ρ

    # dense_W (any h): stochastic, π-stationary, and equal to the package's sequential MPO
    mh = random_chain_model(N; rng, β = 0.9)
    W = EG.dense_W(mh)
    @test all(isapprox.(sum(W; dims = 2), 1; atol = 1e-14))
    @test isapprox(W' * EG.dense_pi(mh), EG.dense_pi(mh); atol = 1e-14)
    A = build_transition_tensortrain(mh; update_rule = :sequential, bond = 64)
    @test isapprox(dense_operator(A, 2), W; atol = 1e-12)
    @test EG.dense_power(W, 3) ≈ W^8
    p = rand(rng, N)
    @test EG.dense_magnetization(EG.dense_product_law(p)) ≈ 2 .* p .- 1
end

# ---------------------------------------------------------------------------
# A5: closed forms against the ODEs on a truncated infinite lattice (RK4)
# ---------------------------------------------------------------------------

function rk4(f, y, τ, dt)
    for _ in 1:round(Int, τ / dt)
        k1 = f(y); k2 = f(y .+ dt / 2 .* k1); k3 = f(y .+ dt / 2 .* k2); k4 = f(y .+ dt .* k3)
        y = y .+ dt / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
    end
    return y
end

@testset "ExactGlauber A5: pure chain against the ODEs (β = $β)" for β in (0.5, 2.0)
    J = 1.0; η = tanh(β * J); γ = tanh(2β * J)
    R = 80; dt = 1e-3
    # propagator of dm/dτ = X m on sites -R..R, from m_j(0) = δ_j0
    lap(m) = -m .+ (γ / 2) .* ([0.0; m[1:end-1]] .+ [m[2:end]; 0.0])
    δ0 = [j == 0 ? 1.0 : 0.0 for j in -R:R]
    # dG_r/dτ = -2G_r + γ(G_{r-1} + G_{r+1}), G_0 = 1, r = 1..R
    gdot(g) = -2 .* g .+ γ .* ([1.0; g[1:end-1]] .+ [g[2:end]; 0.0])
    for τ in (0.5, 3.0)
        prop = rk4(lap, δ0, τ, dt)
        @test isapprox(EG.pure_autocorr_quench(τ; β, J), prop[R+1]; atol = 1e-10)
        @test isapprox(EG.pure_autocorr_equilibrium(τ; β, J), sum(prop[j+R+1] * η^abs(j) for j in -R:R); atol = 1e-10)
        ηi = tanh(0.3 * J)
        @test isapprox(EG.pure_autocorr_quench(τ; β, J, βi = 0.3), sum(prop[j+R+1] * ηi^abs(j) for j in -R:R); atol = 1e-10)
        G = rk4(gdot, zeros(R), τ, dt)
        @test all(isapprox(EG.pure_G_quench(r, τ; β, J), G[r]; atol = 1e-10) for r in 1:6)
        @test EG.pure_rho_quench(τ; β, J) ≈ (1 - G[1]) / 2
    end
    # aging: A(τ_s + τ, τ_s) = Σ_j prop_j(τ) G_|j|(τ_s)
    τs, τ = 2.0, 1.5
    Gs = [1.0; rk4(gdot, zeros(R), τs, dt)]
    prop = rk4(lap, δ0, τ, dt)
    @test isapprox(EG.pure_autocorr_aging(τs, τ; β, J), sum(prop[j+R+1] * Gs[abs(j)+1] for j in -R:R); atol = 1e-10)
    @test EG.pure_autocorr_aging(τs, 0.0; β, J) ≈ 1
    @test EG.pure_G_quench(3, 0.0; β, J) == 0 && EG.pure_G_quench(0, 2.0; β, J) == 1
end

@testset "ExactGlauber A5: continuum = discrete chain at large N, and T = 0 limits" begin
    N = 400; i = N ÷ 2
    for β in (0.5, 1.5)
        m = ChainModel(ones(N - 1), zeros(N), β)
        τ = 3.0
        @test isapprox(EG.exact_autocorr(m, Matrix(1.0I, N, N), [τ * N])[i], EG.pure_autocorr_quench(τ; β, J = 1.0); atol = 5 / N)
        @test isapprox(EG.exact_autocorr(m, EG.equilibrium_G(m), [τ * N])[i], EG.pure_autocorr_equilibrium(τ; β, J = 1.0); atol = 5 / N)
    end
    # T = 0 (η = γ = 1 in Float64): ρ = ½ e^{-2τ}[I₀(2τ) + I₁(2τ)] ~ (4πτ)^{-1/2}, A·L → √2
    β = 20.0
    for τ in (0.5, 5.0, 50.0)
        @test EG.pure_rho_quench(τ; β, J = 1.0) ≈ (besselix(0, 2τ) + besselix(1, 2τ)) / 2
    end
    τ = 1e4
    @test isapprox(EG.pure_rho_quench(τ; β, J = 1.0) * sqrt(4π * τ), 1; rtol = 1e-3)
    @test isapprox(EG.pure_autocorr_quench(τ; β, J = 1.0) / EG.pure_rho_quench(τ; β, J = 1.0), sqrt(2); rtol = 1e-3)
end

@testset "ExactGlauber: argument checks" begin
    mh = ChainModel([1.0, 1.0], [0.1, 0.0, 0.0], 1.0)
    @test_throws ArgumentError EG.glauber_coefficients(mh)
    @test_throws ArgumentError EG.exact_autocorr(mh, Matrix(1.0I, 3, 3), [1])
    @test_throws ArgumentError EG.equilibrium_G(mh)
    m = ChainModel([1.0, -1.0], zeros(3), 1.0)
    @test_throws ArgumentError EG.exact_G_steps(m, Matrix(1.0I, 3, 3), [3, 1])
    @test_throws ArgumentError EG.exact_G_steps(m, Matrix(1.0I, 2, 2), [1])
    @test_throws ArgumentError EG.dense_W(ChainModel(ones(12), zeros(13), 1.0))
    @test_throws ArgumentError EG.pure_autocorr_quench(1.0; β = 1.0, J = -1.0)
    @test_throws ArgumentError EG.pure_G_quench(1, -1.0; β = 1.0, J = 1.0)
end
