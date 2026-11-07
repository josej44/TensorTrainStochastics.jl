# Vertex orderings of a general graph for tensor trains.
# With the vertices laid out in a line, the exact bond dimension of any TT of exp(-βH) at
# cut k (between positions k and k+1) is at most 2^min(L_k, R_k), where L_k (R_k) counts
# the vertices left (right) of the cut that have a neighbour on the other side.

# Neighbour lists from any matrix whose nonzero off-diagonal entries are the edges.
_adjacency_lists(A::AbstractMatrix) = [findall(j -> j != i && A[i, j] != 0, axes(A, 2)) for i in axes(A, 1)]

function _check_square(A::AbstractMatrix)
    size(A, 1) == size(A, 2) || throw(ArgumentError("the matrix must be square, got size $(size(A))"))
    return size(A, 1)
end

function _check_order(order::AbstractVector{<:Integer}, N::Int)
    (length(order) == N && sort(collect(order)) == 1:N) ||
        throw(ArgumentError("order must be a permutation of 1:$N"))
    return nothing
end

"""
    separator_profile(A, order=1:N) -> (L::Vector{Int}, R::Vector{Int}, cost::Float64)

Separator profile of the graph `A` (nonzero off-diagonal entries are edges; weights and the
diagonal are ignored) when its vertices are laid out as `order` (`order[k]` is the vertex
at position `k`). For every cut `k = 1, …, N-1`:

- `L[k]`: vertices at positions `≤ k` with a neighbour at a position `> k`;
- `R[k]`: vertices at positions `> k` with a neighbour at a position `≤ k`.

The exact bond dimension of a TT of `exp(-βH)` at cut `k` is at most `2^min(L[k], R[k])`,
and `cost = Σₖ 2^min(L[k], R[k])` is the figure of merit minimized by
[`order_min_frontier`](@ref).

Throws an `ArgumentError` if `A` is not square or `order` is not a permutation of `1:N`.

# Example
```julia
path = [abs(i - j) == 1 ? 1.0 : 0.0 for i in 1:5, j in 1:5]
L, R, cost = separator_profile(path)            # L = R = [1, 1, 1, 1], cost = 8.0
separator_profile(path, [1, 3, 5, 2, 4])        # a worse layout of the same path
```
"""
function separator_profile(A::AbstractMatrix, order::AbstractVector{<:Integer} = 1:size(A, 1))
    N = _check_square(A)
    _check_order(order, N)
    pos  = invperm(order)                  # pos[v] = position of vertex v
    nbrs = _adjacency_lists(A)
    last_nb  = [isempty(nbrs[v]) ? 0     : maximum(pos[nbrs[v]]) for v in 1:N]
    first_nb = [isempty(nbrs[v]) ? N + 1 : minimum(pos[nbrs[v]]) for v in 1:N]
    L = [count(v -> pos[v] <= k < last_nb[v], 1:N) for k in 1:N-1]
    R = [count(v -> first_nb[v] <= k < pos[v], 1:N) for k in 1:N-1]
    cost = sum(2.0 .^ min.(L, R); init = 0.0)
    return L, R, cost
end

# Greedy layout from `start`: each step adds the unvisited vertex minimizing
# (frontier after adding it, -(visited neighbours), degree, label), where the frontier is
# the number of visited vertices that still have an unvisited neighbour (= L_k).
function _greedy_frontier_order(nbrs::Vector{Vector{Int}}, start::Int)
    N        = length(nbrs)
    deg      = length.(nbrs)
    visited  = falses(N)
    unv      = copy(deg)                   # unvisited neighbours of each vertex
    frontier = 0
    order    = Int[]
    v = start
    while true
        # add v
        visited[v] = true
        push!(order, v)
        for u in nbrs[v]
            unv[u] -= 1
            visited[u] && unv[u] == 0 && (frontier -= 1)
        end
        unv[v] > 0 && (frontier += 1)
        length(order) == N && break

        # choose the next vertex
        best_key = (typemax(Int), typemax(Int), typemax(Int), typemax(Int))
        for w in 1:N
            visited[w] && continue
            closed = 0; nvis = 0
            for u in nbrs[w]
                visited[u] || continue
                nvis += 1
                unv[u] == 1 && (closed += 1)
            end
            key = (frontier - closed + (unv[w] > 0), -nvis, deg[w], w)
            key < best_key && (best_key = key)
        end
        v = best_key[4]
    end
    return order
end

"""
    order_min_frontier(A; starts=1:N) -> Vector{Int}

Vertex ordering of the graph `A` (nonzero off-diagonal entries are edges) that keeps the
separators small, for building tensor trains on general graphs. Greedy "minimum
frontier" layout: starting from a vertex `start`, each step appends the unvisited vertex
that minimizes, in this order, the frontier after adding it (visited vertices that still
have an unvisited neighbour), minus the number of its already visited neighbours, its
degree and its label. This is repeated for every `start` in `starts`, and the ordering with
the lowest `cost` of [`separator_profile`](@ref) is returned (ties: lowest
`maxₖ min(L[k], R[k])`, then first start).

`order[k]` is the original label of the vertex placed at position `k`; the reordered matrix
is `A[order, order]`. Disconnected graphs and isolated vertices are allowed. Cost
`O(|starts| · N² · degree)`, fine for `N` up to a few hundred.

# Keywords
- `starts`: candidate first vertices.

# Example
```julia
using StableRNGs
adj = random_3regular(30; rng = StableRNG(1))
order = order_min_frontier(adj)
separator_profile(adj, order)
```
"""
function order_min_frontier(A::AbstractMatrix; starts = 1:size(A, 1))
    N = _check_square(A)
    isempty(starts) && throw(ArgumentError("starts must not be empty"))
    all(s -> 1 <= s <= N, starts) || throw(ArgumentError("starts must be vertices in 1:$N"))
    nbrs = _adjacency_lists(A)
    best, best_key = Int[], (Inf, typemax(Int))
    for s in starts
        order = _greedy_frontier_order(nbrs, s)
        L, R, cost = separator_profile(A, order)
        key = (cost, maximum(min.(L, R); init = 0))
        if key < best_key
            best, best_key = order, key
        end
    end
    return best
end

# Reverse Cuthill–McKee ordering, the same permutation used by `reorder_rcm`
# (reorder_rcm(adj) == adj[_rcm_order(adj), _rcm_order(adj)] for a binary adj).
function _rcm_order(A::AbstractMatrix)
    N = _check_square(A)
    neighbors = _adjacency_lists(A)

    function bfs_farthest(start)
        dist = fill(-1, N)
        dist[start] = 0
        q = [start]
        last = start
        for u in q, v in neighbors[u]
            if dist[v] == -1
                dist[v] = dist[u] + 1
                push!(q, v)
                last = v
            end
        end
        return last
    end

    start = bfs_farthest(bfs_farthest(1))
    visited = falses(N)
    order   = Int[]
    queue   = [start]
    visited[start] = true
    while !isempty(queue)
        u = popfirst!(queue)
        push!(order, u)
        unvisited = filter(v -> !visited[v], neighbors[u])
        for v in sort(unvisited, by = v -> length(neighbors[v]))
            visited[v] = true
            push!(queue, v)
        end
    end
    for u in 1:N
        visited[u] && continue
        push!(order, u)
    end
    return reverse(order)
end
