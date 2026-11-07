# Exact Boltzmann tensor train on a general graph, built by a left-to-right sweep that
# carries in its bond the spins still needed on the right ("memory").

# Largest memory accepted: a dense core of size 2^|S| × 2^|S'| × 2 above this would not fit.
const _MAX_SWEEP_MEMORY = 14

# S[k+1] = sites i ≤ k with a neighbour j > k (sorted); S[1] = S[N+1] = ∅.
# |S[k+1]| equals L_k of `separator_profile` in the natural order.
function _sweep_memory(nbrs::Vector{Vector{Int}})
    N = length(nbrs)
    last_nb = [isempty(n) ? 0 : maximum(n) for n in nbrs]
    S = Vector{Vector{Int}}(undef, N + 1)
    S[1] = Int[]
    for k in 1:N
        S[k+1] = [i for i in 1:k if last_nb[i] > k]
    end
    return S
end

# Cores B_k(s) = D_k(s) T_k(s): T_k copies the memory and records s if k stays in it;
# D_k is the Boltzmann factor of the field of k and of the edges to its earlier
# neighbours (all in the incoming memory), so every edge is counted once.
function _boltzmann_sweep_cores(A::AbstractMatrix, β::Real; Q::Int = 2, σmap = s -> 2s - 3)
    N    = size(A, 1)
    nbrs = _adjacency_lists(A)
    S    = _sweep_memory(nbrs)
    memory = maximum(length, S)
    memory <= _MAX_SWEEP_MEMORY || throw(ArgumentError(
        "the sweep memory reaches $memory sites (bond 2^$memory): too large for dense cores. " *
        "Use a better vertex ordering (GraphInstance(...; ordering = :min_frontier))."))

    cores = Vector{Array{Float64,3}}(undef, N)
    for k in 1:N
        Sin, Sout = S[k], S[k+1]
        din, dout = Q^length(Sin), Q^length(Sout)
        pos_in  = Dict(j => p for (p, j) in enumerate(Sin))
        earlier = [j for j in nbrs[k] if j < k]
        T = zeros(din, dout, Q)
        for a in 1:din
            α = _decode(a, length(Sin), Q)
            for s in 1:Q
                e = A[k, k] * σmap(s)
                for j in earlier
                    e += A[j, k] * σmap(α[pos_in[j]]) * σmap(s)
                end
                α_out = [j == k ? s : α[pos_in[j]] for j in Sout]
                T[a, _encode(α_out, Q), s] = exp(β * e)
            end
        end
        cores[k] = T
    end
    return cores
end

# Bond-2 TT of the edge factor exp(β J σᵢσⱼ) = cosh(βJ) + sinh(βJ) σᵢσⱼ (i < j); the second
# channel carries σᵢ from site i to site j.
function _edge_factor_tt(N::Int, i::Int, j::Int, βJ::Float64)
    σv = [-1.0, 1.0]
    cores = Vector{Array{Float64,3}}(undef, N)
    for k in 1:N
        if k < i || k > j
            cores[k] = ones(1, 1, 2)
        elseif k == i
            T = zeros(1, 2, 2)
            T[1, 1, :] .= cosh(βJ)
            T[1, 2, :] .= sinh(βJ) .* σv
            cores[k] = T
        elseif k == j
            T = zeros(2, 1, 2)
            T[1, 1, :] .= 1.0
            T[2, 1, :] .= σv
            cores[k] = T
        else
            T = zeros(2, 2, 2)
            T[1, 1, :] .= 1.0
            T[2, 2, :] .= 1.0
            cores[k] = T
        end
    end
    return TensorTrain(cores)
end

# Product of the field factors and of every edge factor (edges sorted by their right end),
# compressed after each edge: the bond never exceeds 2·bond, whatever the separators.
function _boltzmann_edges_tt(A::AbstractMatrix, β::Float64, bond::Int)
    N = size(A, 1)
    B = TensorTrain([reshape([exp(-β * A[k, k]), exp(β * A[k, k])], 1, 1, 2) for k in 1:N])
    edges = sort([(i, j) for i in 1:N for j in i+1:N if A[i, j] != 0]; by = e -> (e[2], e[1]))
    for (i, j) in edges
        B = hadamard(B, _edge_factor_tt(N, i, j, β * A[i, j]))
        normalize_eachmatrix!(B)
        _rank_compress!(B; maxbond = bond)
    end
    return B
end

"""
    boltzmann_tt(inst::GraphInstance; method=:sweep, bond=0, beta_scale=1.0, exact_compress=true) -> TensorTrain

Unnormalized Boltzmann weight `exp(-β' E(σ))`, `β' = beta_scale · β`, of the relabelled
model `inst.model` as a tensor train (sites in the instance order; call `normalize!` to get
the distribution, and [`to_original_labels`](@ref) for per-site results).

Two constructions:

- `method = :sweep` (exact): a left-to-right sweep whose bond after site `k` carries the spins
  of `S_k = {i ≤ k : i has a neighbour j > k}`, so before compression the bond at cut `k` is
  `2^|S_k| = 2^L_k` ([`separator_profile`](@ref)). The exact rank is at most
  `2^min(L_k, R_k)`; the lossless compression reaches it, and `bond > 0` truncates afterwards.
  Throws an `ArgumentError` if some `|S_k| > 14` (dense cores would not fit in memory).
- `method = :edges` (for large graphs): start from the product of the field factors and
  multiply the edge factors `cosh(βJᵢⱼ) + sinh(βJᵢⱼ) σᵢσⱼ` one by one, compressing to `bond`
  after each edge, so the bond never exceeds `2·bond`. Exact when `bond` is at least the
  exact rank (`bond = 0`: no truncation); otherwise approximate, with cost `O(#edges · N · bond³)`.

# Keywords
- `method::Symbol`: `:sweep` or `:edges`.
- `bond::Int`: maximum bond dimension (`0` = exact).
- `beta_scale::Float64`: multiplies `β` (negative values allowed).
- `exact_compress::Bool` (`:sweep` only): compress to the exact ranks (singular values below
  `1e-12 · λ₁` dropped); `false` returns the raw sweep cores.

# Example
```julia
inst = GraphInstance(A, 1.0)
B = boltzmann_tt(inst); normalize!(B)
to_original_labels(full_simple_ev_system(B), inst)    # ⟨σᵢ⟩ in the original labels
B64 = boltzmann_tt(inst; method = :edges, bond = 64)  # large graphs: truncated product
```
"""
function boltzmann_tt(inst::GraphInstance; method::Symbol = :sweep, bond::Int = 0,
                      beta_scale::Float64 = 1.0, exact_compress::Bool = true)
    bond >= 0 || throw(ArgumentError("bond must be ≥ 0, got $bond"))
    g = inst.model
    β = beta_scale * g.β
    if method == :sweep
        B = TensorTrain(_boltzmann_sweep_cores(g.A, β))
        normalize_eachmatrix!(B)
        (exact_compress || bond > 0) && _rank_compress!(B; maxbond = bond)
        return B
    elseif method == :edges
        return _boltzmann_edges_tt(g.A, β, bond)
    end
    throw(ArgumentError("unknown method: $method. Use :sweep or :edges."))
end
