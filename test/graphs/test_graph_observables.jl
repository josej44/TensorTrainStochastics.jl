@testset "graph observables = enumeration (N = $N)" for (N, kind) in ((2, :path), (3, :path), (6, :regular), (7, :sparse), (8, :regular))
    rng = StableRNG(400 + N)
    adj = kind == :regular ? random_3regular(N; rng) :
          kind == :sparse  ? random_sparse_graph(N, 0.5; rng) :
                             [abs(i - j) == 1 ? 1.0 : 0.0 for i in 1:N, j in 1:N]
    A = add_gaussian_weights(adj; sJ = 1.0, sh = 0.5, rng)
    for ordering in (:min_frontier, :none)
        inst = GraphInstance(A, 0.9; ordering)
        g = inst.model
        configs = all_configs(N, 2)
        p = boltzmann_exact(g)
        expect(f) = sum(p[a] * f(σmap.(x)) for (a, x) in enumerate(configs))
        B = boltzmann_tt(inst); normalize!(B)

        C = edge_correlations(B, inst)
        @test issymmetric(C) && all(iszero, diag(C))
        @test all(iszero(C[i, j]) for i in 1:N, j in 1:N if inst.adjacency[i, j] == 0)
        @test all(C[i, j] ≈ expect(s -> s[i] * s[j]) for i in 1:N, j in 1:N if inst.adjacency[i, j] != 0)
        @test energy_function_simple(B, inst) ≈ expect(s -> graph_energy(g, (s .+ 3) .÷ 2))
        # also on an evolved (non-Boltzmann) distribution: one step of the dense dynamics
        W = dense_graph_rule(g, :sequential)
        p1 = W' * fill(1 / 2^N, 2^N)
        B1 = tt_from_function(x -> p1[findfirst(==(x), configs)], N, 2); normalize!(B1)
        @test energy_function_simple(B1, inst) ≈ sum(p1[a] * graph_energy(g, x) for (a, x) in enumerate(configs))

        config, spins, E0 = min_energy_config(inst)
        energies = [graph_energy(g, x) for x in configs]
        @test E0 ≈ minimum(energies)
        @test graph_energy(g, config) ≈ E0 && spins == σmap.(config)
        # back in the original labels it is a ground state of the original model
        @test graph_energy(GraphModel(A, 0.9), to_original_labels(config, inst)) ≈ E0
    end
end

@testset "graph observables: chain as a graph (N = $N)" for N in (3, 5)
    m = random_chain_model(N; rng = StableRNG(420 + N), β = 1.1)
    inst = GraphInstance(GraphModel(m); ordering = :none)
    B = boltzmann_tt(inst); normalize!(B)
    Bc = boltzmann_tt(m); normalize!(Bc)
    @test energy_function_simple(B, inst) ≈ energy_function_simple(Bc, m)
    @test [edge_correlations(B, inst)[i, i+1] for i in 1:N-1] ≈ correlation_next_pairs_simple(Bc)
    @test min_energy_config(inst)[3] ≈ min_energy_config(m)[3]
end

@testset "graph observables: argument errors" begin
    inst = GraphInstance(add_gaussian_weights(random_3regular(6; rng = StableRNG(430)); rng = StableRNG(431)), 1.0)
    B = boltzmann_tt(inst); normalize!(B)
    other = GraphInstance(add_gaussian_weights(random_3regular(8; rng = StableRNG(432)); rng = StableRNG(433)), 1.0)
    @test_throws ArgumentError edge_correlations(B, other)
    @test_throws ArgumentError min_energy_config(GraphInstance(ones(26, 26), 1.0; ordering = :none))
end
