path_adj(N) = [abs(i - j) == 1 ? 1.0 : 0.0 for i in 1:N, j in 1:N]
is_permutation(o, N) = sort(o) == 1:N

# separator profile straight from the set definitions
function brute_separators(A, order)
    N = size(A, 1); pos = invperm(order)
    edge(i, j) = i != j && A[i, j] != 0
    L = [count(i -> pos[i] <= k && any(j -> pos[j] > k && edge(i, j), 1:N), 1:N) for k in 1:N-1]
    R = [count(j -> pos[j] > k && any(i -> pos[i] <= k && edge(i, j), 1:N), 1:N) for k in 1:N-1]
    return L, R
end

@testset "separator_profile" begin
    # chain in natural order
    for N in (2, 3, 12)
        L, R, cost = separator_profile(path_adj(N))
        @test L == R == ones(Int, N - 1)
        @test cost == 2.0 * (N - 1)
    end
    # chain of 12 laid out as odds then evens
    L, R, _ = separator_profile(path_adj(12), [1:2:11; 2:2:12])
    @test maximum(min.(L, R)) == 6
    # star with the centre first: every separator is 1
    star = zeros(7, 7); star[1, 2:7] .= 1; star[2:7, 1] .= 1
    L, R, _ = separator_profile(star)
    @test L == ones(Int, 6) && all(==(1), min.(L, R))
    # weights and the diagonal are ignored; agrees with the set definitions
    adj = random_3regular(10; rng = StableRNG(201))
    A = add_gaussian_weights(adj; rng = StableRNG(202))
    o = randperm(StableRNG(203), 10)
    @test separator_profile(A, o) == separator_profile(adj, o)
    @test separator_profile(A, o)[1:2] == brute_separators(adj, o)
    # an isolated vertex
    iso = [0.0 0.0 1.0; 0.0 0.0 0.0; 1.0 0.0 0.0]
    @test separator_profile(iso)[1:2] == ([1, 1], [1, 1])
    @test separator_profile(iso, [1, 3, 2])[1:2] == ([1, 0], [1, 0])
    @test_throws ArgumentError separator_profile(zeros(2, 3))
    @test_throws ArgumentError separator_profile(path_adj(4), [1, 2, 2, 4])
    @test_throws ArgumentError separator_profile(path_adj(4), [1, 2, 3])
end

@testset "order_min_frontier" begin
    for N in (2, 3, 4, 10)
        adj = N >= 4 && iseven(N) ? random_3regular(N; rng = StableRNG(210 + N)) : path_adj(N)
        o = order_min_frontier(adj)
        @test is_permutation(o, N)
        @test o == order_min_frontier(adj)                                # deterministic
    end
    # scrambled path: recovers separators of 1 (a path layout)
    perm = [4, 1, 6, 2, 5, 3]
    scrambled = path_adj(6)[invperm(perm), invperm(perm)]
    L, R, _ = separator_profile(scrambled, order_min_frontier(scrambled))
    @test all(==(1), min.(L, R))
    # a single start is honoured; disconnected graphs and isolated vertices work
    adj = random_3regular(10; rng = StableRNG(220))
    @test first(order_min_frontier(adj; starts = [7])) == 7
    two_triangles = zeros(7, 7)
    for (i, j) in ((1, 2), (2, 3), (1, 3), (4, 5), (5, 6), (4, 6))
        two_triangles[i, j] = two_triangles[j, i] = 1
    end
    @test is_permutation(order_min_frontier(two_triangles), 7)        # vertex 7 isolated
    @test_throws ArgumentError order_min_frontier(adj; starts = Int[])
    @test_throws ArgumentError order_min_frontier(adj; starts = [11])
    @test_throws ArgumentError order_min_frontier(zeros(2, 3))
end

@testset "min_frontier vs RCM on 3-regular graphs (N = 30)" begin
    cost_mf, cost_rcm = Float64[], Float64[]
    for s in 1:10
        adj = random_3regular(30; rng = StableRNG(230 + s))
        rcm = TensorTrainStochastics._rcm_order(adj)
        @test adj[rcm, rcm] == reorder_rcm(adj)                         # same permutation as reorder_rcm
        push!(cost_mf, separator_profile(adj, order_min_frontier(adj))[3])
        push!(cost_rcm, separator_profile(adj, rcm)[3])
    end
    @info "order cost on 10 random 3-regular graphs, N = 30" mean_min_frontier = mean(cost_mf) mean_rcm = mean(cost_rcm) min_frontier_wins = count(cost_mf .< cost_rcm) rcm_wins = count(cost_rcm .< cost_mf)
    @test mean(cost_mf) < mean(cost_rcm)
end

@testset "GraphInstance (N = $N)" for N in (2, 3, 6)
    rng = StableRNG(240 + N)
    adj = N == 6 ? random_3regular(6; rng) : path_adj(N)
    A = add_gaussian_weights(adj; rng)
    g = GraphModel(A, 0.8)
    inst = GraphInstance(A, 0.8)
    o = inst.order
    @test inst isa AbstractSpinModel && nsites(inst) == N
    @test is_permutation(o, N) && o == order_min_frontier(A)
    @test inst.model.A == A[o, o] && inst.model.β == 0.8
    @test inst.adjacency == adj[o, o]
    @test local_fields(inst) == diag(A)[o]
    @test separator_profile(inst) == separator_profile(A, o)
    # the relabelled model has the same energies: E_inst(x) = E(x in original labels)
    for x in all_configs(N, 2)
        @test graph_energy(inst.model, x) ≈ graph_energy(g, to_original_labels(x, inst))
    end
    # orderings
    @test GraphInstance(g; ordering = :none).order == 1:N
    @test GraphInstance(g; ordering = :none).model.A == A
    @test GraphInstance(g; ordering = :rcm).order == TensorTrainStochastics._rcm_order(A)
    @test GraphInstance(g, reverse(1:N)).model.A == A[N:-1:1, N:-1:1]
    @test_throws ArgumentError GraphInstance(g; ordering = :bandwidth)
    @test_throws ArgumentError GraphInstance(g, ones(Int, N))
    # with_beta keeps the layout
    i2 = with_beta(inst, -0.3)
    @test i2.order == o && i2.model.A == inst.model.A && i2.adjacency == inst.adjacency && i2.model.β == -0.3
    # label translation
    v = collect(1.0:N) .^ 2
    @test to_original_labels(to_instance_labels(v, inst), inst) == v
    @test to_instance_labels(to_original_labels(v, o), o) == v
    @test to_instance_labels(local_fields(g), inst) == local_fields(inst)
    @test_throws ArgumentError to_original_labels(v, collect(1:N+1))
end
