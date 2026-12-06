const TTS = TensorTrainStochastics
isdefined(@__MODULE__, :ExactGlauber) || include(joinpath(@__DIR__, "..", "reference", "ExactGlauber.jl"))
const EG = ExactGlauber

# exact wall density of the dense law P over the bonds with both ends in `window`
function dense_wall_density(P, m, window)
    N = nsites(m); S = EG.dense_spins(N)
    bonds = first(window):last(window)-1
    return sum(sum(P[a] * (1 - sign(m.J[i]) * S[a, i] * S[a, i+1]) / 2 for a in eachindex(P)) for i in bonds) / length(bonds)
end

@testset "wall_density = enumeration (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(640 + N)
    m = random_chain_model(N; rng, β = 1.1)                            # J and h of both signs
    W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
    A4 = squaring_sequence(W, 2; bond_A = 0, tol = 1e-14).operators[end]
    p = rand(rng, N)
    # an unnormalized Boltzmann TT and an evolved law (any normalization is fine)
    laws = ((boltzmann_tt(m), EG.dense_pi(m)),
            (output_marginal(joint_from_operator([[1 - q, q] for q in p], A4)), EG.dense_power(EG.dense_W(m), 2)' * EG.dense_product_law(p)))
    for (P, Pd) in laws, window in unique((1:N, central_window(N), 1:2))
        @test wall_density(P, m; window) ≈ dense_wall_density(Pd, m, window)
    end
    @test wall_density(boltzmann_tt(m), m) ≈ dense_wall_density(EG.dense_pi(m), m, central_window(N))
    if N >= 3
        B = boltzmann_tt(m); normalize!(B)
        @test TTS._nn_correlations(B) ≈ correlation_next_pairs_simple(B)
    end
end

@testset "wall_density: long chain and argument checks" begin
    # h = 0: ρ_eq = mean over the window of (1 - tanh(β|Jᵢ|))/2; N = 300 checks the rescaled environments
    N = 300
    m = ChainModel(randn(StableRNG(650), N - 1), zeros(N), 1.5)
    w = central_window(N)
    @test wall_density(boltzmann_tt(m), m) ≈ sum((1 - tanh(m.β * abs(m.J[i]))) / 2 for i in first(w):last(w)-1) / (length(w) - 1)
    @test central_window(128) == 33:96
    @test central_window(2) == 1:2 && central_window(3) == 1:2 && central_window(10; fraction = 1) == 1:10
    @test_throws ArgumentError central_window(10; fraction = 0)
    m4 = random_chain_model(4; rng = StableRNG(651), β = 1.0)
    @test_throws ArgumentError wall_density(boltzmann_tt(m4), m4; window = 3:5)
    @test_throws ArgumentError wall_density(boltzmann_tt(m4), m4; window = 2:2)
    @test_throws ArgumentError wall_density(boltzmann_tt(random_chain_model(5; rng = StableRNG(652))), m4)
end
