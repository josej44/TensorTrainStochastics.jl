# A general-graph instance: the model relabelled once with an efficient vertex ordering.
# Everything (Boltzmann TT, transition MPO, initial conditions, Monte Carlo) works on the
# relabelled instance; per-site results go back to the original labels at the end.

"""
    GraphInstance(A, β; ordering=:min_frontier)
    GraphInstance(g::GraphModel; ordering=:min_frontier)
    GraphInstance(g::GraphModel, order::AbstractVector{<:Integer})

Ising model on a general graph, relabelled once with a vertex ordering that keeps the
tensor-train bonds small. `A` follows the [`GraphModel`](@ref) convention
(`A[i,j] = J_ij`, `A[i,i] = h_i`) in the ORIGINAL labels.

# Fields
- `model::GraphModel`: the relabelled model, `model.A == A[order, order]`.
- `order::Vector{Int}`: `order[k]` is the original label of the site at position `k`.
- `adjacency::Matrix{Float64}`: binary connection matrix (zero diagonal) after the
  relabelling, i.e. the edges of `model.A`.

# Keywords
- `ordering::Symbol`: `:min_frontier` ([`order_min_frontier`](@ref)), `:rcm` (reverse
  Cuthill–McKee, the same permutation as [`reorder_rcm`](@ref)) or `:none` (identity).
  An explicit permutation is passed as the second positional argument instead.

Per-site vectors are translated with [`to_original_labels`](@ref) and
[`to_instance_labels`](@ref). Throws an `ArgumentError` for an unknown `ordering` or an
`order` that is not a permutation of `1:N`.

# Example
```julia
using StableRNGs
rng  = StableRNG(1)
A    = add_gaussian_weights(random_3regular(30; rng); sJ = 1.0, sh = 0.5, rng)
inst = GraphInstance(A, 1.0)
separator_profile(inst)                  # (L, R, cost) of the stored layout
inst.adjacency                           # connection matrix after the relabelling
```
"""
struct GraphInstance <: AbstractSpinModel
    model::GraphModel
    order::Vector{Int}
    adjacency::Matrix{Float64}
    function GraphInstance(g::GraphModel, order::AbstractVector{<:Integer})
        N = nsites(g)
        _check_order(order, N)
        o = collect(Int, order)
        A = g.A[o, o]
        adj = [i != j && A[i, j] != 0 ? 1.0 : 0.0 for i in 1:N, j in 1:N]
        return new(GraphModel(A, g.β), o, adj)
    end
end

function GraphInstance(g::GraphModel; ordering::Symbol = :min_frontier)
    order = if ordering == :min_frontier
        order_min_frontier(g.A)
    elseif ordering == :rcm
        _rcm_order(g.A)
    elseif ordering == :none
        collect(1:nsites(g))
    else
        throw(ArgumentError("unknown ordering: $ordering. Use :min_frontier, :rcm or :none."))
    end
    return GraphInstance(g, order)
end

GraphInstance(A::AbstractMatrix{<:Real}, β::Real; ordering::Symbol = :min_frontier) =
    GraphInstance(GraphModel(A, β); ordering)

nsites(inst::GraphInstance) = nsites(inst.model)
local_fields(inst::GraphInstance) = local_fields(inst.model)

# Same ordering and couplings, new β (the order is not recomputed).
function with_beta(inst::GraphInstance, β::Real)
    pos = invperm(inst.order)
    return GraphInstance(GraphModel(inst.model.A[pos, pos], β), inst.order)
end

separator_profile(inst::GraphInstance) = separator_profile(inst.adjacency)

"""
    to_original_labels(v, order) -> Vector
    to_original_labels(v, inst::GraphInstance) -> Vector

Per-site vector `v` in the relabelled numbering (`v[k]` belongs to position `k`) returned
in the original labels: `w[order[k]] = v[k]`. Inverse of [`to_instance_labels`](@ref).

# Example
```julia
mag = full_simple_ev_system(B)                 # B built on inst.model
to_original_labels(mag, inst)
```
"""
function to_original_labels(v::AbstractVector, order::AbstractVector{<:Integer})
    _check_order(order, length(v))
    w = similar(v)
    w[order] = v
    return w
end
to_original_labels(v::AbstractVector, inst::GraphInstance) = to_original_labels(v, inst.order)

"""
    to_instance_labels(v, order) -> Vector
    to_instance_labels(v, inst::GraphInstance) -> Vector

Per-site vector `v` in the original labels moved to the relabelled numbering,
`v[order]` (e.g. an initial condition `P0` given per original site). Inverse of
[`to_original_labels`](@ref).

# Example
```julia
P0_inst = to_instance_labels(P0, inst)
```
"""
function to_instance_labels(v::AbstractVector, order::AbstractVector{<:Integer})
    _check_order(order, length(v))
    return v[order]
end
to_instance_labels(v::AbstractVector, inst::GraphInstance) = to_instance_labels(v, inst.order)
