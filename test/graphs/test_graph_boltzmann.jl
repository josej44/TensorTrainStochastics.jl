bond_dims(B) = [size(B[k], 2) for k in 1:length(B)-1]
normalized_values(B) = (v = tt_values(B, 2); v ./ sum(v))
# exact ranks of the unfoldings of a dense vector over all_configs(N, 2) (x[1] runs fastest)
function unfolding_ranks(p, N)
    return [(s = svdvals(reshape(p, 2^k, 2^(N - k))); count(>(1e-10 * s[1]), s)) for k in 1:N-1]
end

function random_sparse_graph(N, p; rng)
    adj = zeros(N, N)
    for i in 1:N, j in i+1:N
        rand(rng) < p && (adj[i, j] = adj[j, i] = 1.0)
    end
    return adj
end

@testset "graph boltzmann_tt = exp(-βE) (N = $N)" for (N, kind) in ((2, :path), (3, :path), (6, :regular), (7, :sparse), (8, :regular), (10, :regular))
    rng = StableRNG(300 + N)
    adj = kind == :regular ? random_3regular(N; rng) :
          kind == :sparse  ? random_sparse_graph(N, 0.5; rng) :
                             [abs(i - j) == 1 ? 1.0 : 0.0 for i in 1:N, j in 1:N]
    A = add_gaussian_weights(adj; sJ = 1.0, sh = 0.5, rng)
    g = GraphModel(A, 0.9)
    for ordering in (:min_frontier, :none)
        inst = GraphInstance(g; ordering)
        p = boltzmann_exact(inst.model)
        B = boltzmann_tt(inst)
        @test isapprox(normalized_values(B), p; rtol = 1e-10)
        # unnormalized values are exp(-βE) themselves
        @test all(tt_value(B, x) ≈ exp(-g.β * graph_energy(inst.model, x)) for x in all_configs(N, 2))
        # beta_scale (negative allowed)
        Bs = boltzmann_tt(inst; beta_scale = -0.5)
        @test all(tt_value(Bs, x) ≈ exp(0.5 * g.β * graph_energy(inst.model, x)) for x in all_configs(N, 2))
        # bonds: 2^|S_k| = 2^L_k before compression, ≤ 2^min(L_k, R_k) after
        L, R, _ = separator_profile(inst)
        Braw = boltzmann_tt(inst; exact_compress = false)
        @test bond_dims(Braw) == 2 .^ L
        @test isapprox(normalized_values(Braw), p; rtol = 1e-10)
        @test all(bond_dims(B) .<= 2 .^ min.(L, R))
        @test bond_dims(B) == unfolding_ranks(p, N)                       # the compression is rank-revealing
        # per-site magnetization back in the original labels
        normalize!(B)
        mag_orig = [sum(boltzmann_exact(g)[a] * σmap(x[i]) for (a, x) in enumerate(all_configs(N, 2))) for i in 1:N]
        @test to_original_labels(full_simple_ev_system(B), inst) ≈ mag_orig
    end
end

@testset "graph boltzmann_tt: chain as a graph (N = $N)" for N in (2, 3, 5)
    m = random_chain_model(N; rng = StableRNG(320 + N), β = 1.2)
    inst = GraphInstance(GraphModel(m); ordering = :none)
    @test isapprox(normalized_values(boltzmann_tt(inst)), normalized_values(boltzmann_tt(m)); rtol = 1e-10)
    @test all(==(2), bond_dims(boltzmann_tt(inst; exact_compress = false)))
end

@testset "graph boltzmann_tt: triangular prism" begin
    adj = zeros(6, 6)
    for (i, j) in ((1, 2), (2, 3), (1, 3), (4, 5), (5, 6), (4, 6), (1, 4), (2, 5), (3, 6))
        adj[i, j] = adj[j, i] = 1.0
    end
    A = add_gaussian_weights(adj; rng = StableRNG(330))
    inst = GraphInstance(A, 0.7; ordering = :none)
    @test bond_dims(boltzmann_tt(inst; exact_compress = false)) == [2, 4, 8, 8, 8]
    B = boltzmann_tt(inst)
    @test all(bond_dims(B) .<= [2, 4, 8, 4, 2])
    @test isapprox(normalized_values(B), boltzmann_exact(inst.model); rtol = 1e-10)
end

@testset "graph boltzmann_tt: truncation and limits" begin
    rng = StableRNG(340)
    A = add_gaussian_weights(random_3regular(10; rng); rng)
    inst = GraphInstance(A, 0.5)
    B4 = boltzmann_tt(inst; bond = 4)
    @test maximum(bond_dims(B4)) <= 4
    @test isapprox(normalized_values(B4), boltzmann_exact(inst.model); rtol = 0.1)   # approximate
    @test bond_dims(boltzmann_tt(inst; bond = 1000)) == bond_dims(boltzmann_tt(inst))  # large bond = exact
    @test_throws ArgumentError boltzmann_tt(inst; bond = -1)
    # complete graph K16 in natural order: memory 15 > 14, rejected before allocating
    @test_throws ArgumentError boltzmann_tt(GraphInstance(ones(16, 16), 1.0; ordering = :none))
end

@testset "graph Boltzmann is stationary for the graph Metropolis MPO (N = $N)" for N in (4, 6, 8)
    rng = StableRNG(350 + N)
    A = add_gaussian_weights(random_3regular(N; rng); rng)
    inst = GraphInstance(A, 0.8)
    B = boltzmann_tt(inst); normalize!(B)
    π = tt_values(B, 2)
    W = dense_operator(build_transition_tensortrain(inst.model; bond = 0), 2)
    @test sum(abs, W' * π - π) < 1e-10
end

@testset "graph boltzmann_tt, method = :edges (N = $N)" for (N, kind) in ((2, :path), (3, :path), (6, :regular), (7, :sparse), (8, :regular))
    rng = StableRNG(360 + N)
    adj = kind == :regular ? random_3regular(N; rng) :
          kind == :sparse  ? random_sparse_graph(N, 0.5; rng) :
                             [abs(i - j) == 1 ? 1.0 : 0.0 for i in 1:N, j in 1:N]
    A = add_gaussian_weights(adj; sJ = 1.0, sh = 0.5, rng)
    inst = GraphInstance(A, 0.9)
    p = boltzmann_exact(inst.model)
    # no truncation: exactly exp(-βE), at the exact ranks, same as the sweep
    Be = boltzmann_tt(inst; method = :edges)
    @test all(tt_value(Be, x) ≈ exp(-0.9 * graph_energy(inst.model, x)) for x in all_configs(N, 2))
    @test bond_dims(Be) == unfolding_ranks(p, N) == bond_dims(boltzmann_tt(inst))
    Bs = boltzmann_tt(inst; method = :edges, beta_scale = -0.5)
    @test all(tt_value(Bs, x) ≈ exp(0.45 * graph_energy(inst.model, x)) for x in all_configs(N, 2))
    @test isapprox(normalized_values(boltzmann_tt(inst; method = :edges, bond = 1000)), p; rtol = 1e-10)
end

@testset "graph boltzmann_tt, method = :edges: truncation" begin
    rng = StableRNG(370)
    A = add_gaussian_weights(random_3regular(10; rng); rng)
    inst = GraphInstance(A, 0.5)
    p = boltzmann_exact(inst.model)
    B4 = boltzmann_tt(inst; method = :edges, bond = 4)
    @test maximum(bond_dims(B4)) <= 4
    @test isapprox(normalized_values(B4), p; rtol = 0.1)
    # complete graph K16: the sweep is refused, the edge product is not
    K16 = GraphInstance(ones(16, 16) ./ 4, 0.3; ordering = :none)
    @test_throws ArgumentError boltzmann_tt(K16)
    @test maximum(bond_dims(boltzmann_tt(K16; method = :edges, bond = 8))) <= 8
    @test_throws ArgumentError boltzmann_tt(inst; method = :product)
end
