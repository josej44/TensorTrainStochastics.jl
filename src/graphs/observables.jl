# Observables of a distribution tensor train on a general graph (sites in the instance
# order). Magnetizations are `full_simple_ev_system(B)`, as for the chain.
# The distribution is assumed NORMALIZED (`normalize!`, so z = 1 and Σ B = 1).

"""
    edge_correlations(B, inst::GraphInstance) -> Matrix{Float64}

Two-point moments `C[i,j] = ⟨σᵢ σⱼ⟩` on every edge `(i, j)` of `inst` (symmetric matrix in
the instance labels, `0` off the edges and on the diagonal), from the normalized
distribution `B` (3-index cores, `Q = 2`). Each edge costs one contraction over the sites
between its endpoints, so a good vertex ordering also makes this cheap.

# Example
```julia
B = boltzmann_tt(inst); normalize!(B)
C = edge_correlations(B, inst)
```
"""
function edge_correlations(B::TensorTrain{F,3}, inst::GraphInstance) where F
    N = nsites(inst)
    length(B) == N || throw(ArgumentError("B has $(length(B)) sites, the instance has $N"))
    size(B[1], 3) == 2 || throw(ArgumentError("edge_correlations only supports Q = 2"))
    adj = inst.adjacency
    left, right = full_subproducts_system(B)
    M = [B[k][:, :, 1] .+ B[k][:, :, 2] for k in 1:N]           # σ summed
    D = [B[k][:, :, 2] .- B[k][:, :, 1] for k in 1:N]           # σ-weighted
    C = zeros(N, N)
    for i in 1:N-1
        jmax = findlast(j -> adj[i, j] != 0, i+1:N)
        jmax === nothing && continue
        jmax += i
        v = i == 1 ? D[1] : left[i-1] * D[i]
        for k in i+1:jmax
            if adj[i, k] != 0
                w = v * D[k]
                C[i, k] = C[k, i] = only(k == N ? w : w * right[k])
            end
            v = v * M[k]
        end
    end
    return C
end

"""
    energy_function_simple(B, inst::GraphInstance) -> Float64

Mean energy `⟨E⟩ = -Σ_{i<j} A[i,j] ⟨σᵢσⱼ⟩ - Σᵢ A[i,i] ⟨σᵢ⟩` of the normalized distribution
`B` on the instance `inst` (see [`edge_correlations`](@ref)). Works for `N ≥ 2`.

# Example
```julia
B = boltzmann_tt(inst); normalize!(B)
energy_function_simple(B, inst) / nsites(inst)         # energy per spin
```
"""
function energy_function_simple(B::TensorTrain{F,3}, inst::GraphInstance) where F
    A = inst.model.A
    C = edge_correlations(B, inst)
    m = full_simple_ev_system(B)
    N = nsites(inst)
    return -sum(A[i, j] * C[i, j] for i in 1:N for j in i+1:N; init = 0.0) - sum(A[i, i] * m[i] for i in 1:N)
end

"""
    min_energy_config(inst::GraphInstance) -> (config, spins, E0)

Exact ground state of the instance by dynamic programming (min-plus) over the same sweep
memory as [`boltzmann_tt`](@ref): the cost is `Σₖ 2^|S_k|`, small for a good ordering.
`config` holds indices `1:2` in the instance labels (`to_original_labels(config, inst)` for
the original ones), `spins = 2config .- 3` and `E0` is the minimum energy. Ties are broken
deterministically.

Throws an `ArgumentError` if the sweep memory exceeds 24 sites.

# Example
```julia
config, spins, E0 = min_energy_config(inst)
B = boltzmann_tt(inst); normalize!(B)
TensorTrains.evaluate(B, config)                        # ground-state probability
```
"""
function min_energy_config(inst::GraphInstance)
    A = inst.model.A
    N = nsites(inst)
    Q = 2
    σ = s -> 2s - 3
    nbrs = _adjacency_lists(A)
    S = _sweep_memory(nbrs)
    memory = maximum(length, S)
    memory <= 24 || throw(ArgumentError("the sweep memory reaches $memory sites: use a better vertex ordering"))

    V = [0.0]                                           # best energy for each memory state
    back = Vector{Vector{Tuple{Int,Int}}}(undef, N)     # back[k][state_out] = (state_in, s_k)
    for k in 1:N
        Sin, Sout = S[k], S[k+1]
        pos_in  = Dict(j => p for (p, j) in enumerate(Sin))
        earlier = [j for j in nbrs[k] if j < k]
        Vout = fill(Inf, Q^length(Sout))
        bk   = fill((0, 0), length(Vout))
        for a in eachindex(V)
            α = _decode(a, length(Sin), Q)
            h = A[k, k] + sum(A[j, k] * σ(α[pos_in[j]]) for j in earlier; init = 0.0)
            for s in 1:Q
                b = _encode([j == k ? s : α[pos_in[j]] for j in Sout], Q)
                v = V[a] - h * σ(s)
                if v < Vout[b]
                    Vout[b] = v
                    bk[b] = (a, s)
                end
            end
        end
        V = Vout
        back[k] = bk
    end

    config = zeros(Int, N)
    b = 1
    for k in N:-1:1
        a, s = back[k][b]
        config[k] = s
        b = a
    end
    return config, σ.(config), only(V)
end
