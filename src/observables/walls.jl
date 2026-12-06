# Domain walls of a single-chain distribution: a bond (i, i+1) holds a wall when it is
# unsatisfied, sgn(Jᵢ) σᵢσᵢ₊₁ = -1, with probability pᵢ = (1 - sgn(Jᵢ)⟨σᵢσᵢ₊₁⟩)/2.

"""
    central_window(N; fraction=1/2) -> UnitRange{Int}

The `round(fraction · N)` central sites of a chain of `N` sites (at least two when
`N ≥ 2`, so that the window contains a bond), used to
average observables away from the open ends.

# Example
```julia
central_window(128)        # 33:96
```
"""
function central_window(N::Integer; fraction::Real = 0.5)
    N >= 1 || throw(ArgumentError("N must be ≥ 1, got $N"))
    0 < fraction <= 1 || throw(ArgumentError("fraction must be in (0, 1], got $fraction"))
    n = clamp(round(Int, fraction * N), min(2, N), N)       # at least one bond when N ≥ 2
    start = (N - n) ÷ 2 + 1
    return start:start+n-1
end

# ⟨σᵢσᵢ₊₁⟩ for i = 1..N-1 of the distribution B (Q = 2, any normalization), from left and
# right environments rescaled at every site (no overflow for long chains; N ≥ 2).
function _nn_correlations(B::TensorTrain{F,3}) where F
    N = length(B)
    M = [B[k][:, :, 1] .+ B[k][:, :, 2] for k in 1:N]          # σ summed
    D = [B[k][:, :, 2] .- B[k][:, :, 1] for k in 1:N]          # σ-weighted
    # L[k] ∝ M₁⋯M_{k-1}, R[k] ∝ M_k⋯M_N, with log scales lL, lR
    L = Vector{Matrix{Float64}}(undef, N + 1); lL = zeros(N + 1); L[1] = ones(1, 1)
    for k in 1:N
        v = L[k] * M[k]; s = maximum(abs, v); s = s > 0 ? s : 1.0
        L[k+1] = v ./ s; lL[k+1] = lL[k] + log(s)
    end
    R = Vector{Matrix{Float64}}(undef, N + 1); lR = zeros(N + 1); R[N+1] = ones(1, 1)
    for k in N:-1:1
        v = M[k] * R[k+1]; s = maximum(abs, v); s = s > 0 ? s : 1.0
        R[k] = v ./ s; lR[k] = lR[k+1] + log(s)
    end
    Ztil = only(L[N+1])
    return [only(L[i] * D[i] * D[i+1] * R[i+2]) / Ztil * exp(lL[i] + lR[i+2] - lL[N+1]) for i in 1:N-1]
end

"""
    wall_density(P, m::ChainModel; window=central_window(nsites(m))) -> Float64

Density of domain walls of the single-chain distribution `P` (3-index tensor train, `Q = 2`,
any normalization): the mean over the bonds `(i, i+1)` with both sites in `window` of
`pᵢ = (1 - sgn(Jᵢ) ⟨σᵢσᵢ₊₁⟩)/2`, the probability that the bond is unsatisfied. The domain
length is `L = 1/ρ`. Works for `N ≥ 2`; `window` must contain at least two sites.

# Example
```julia
P_t = output_marginal(joint_from_operator(P0, A_t))
ρ = wall_density(P_t, m)          # L(t) = 1/ρ
```
"""
function wall_density(P::TensorTrain{F,3}, m::ChainModel; window::AbstractUnitRange = central_window(nsites(m))) where F
    N = nsites(m)
    length(P) == N || throw(ArgumentError("P has $(length(P)) sites, the model has $N"))
    size(P[1], 3) == 2 || throw(ArgumentError("wall_density only supports Q = 2"))
    (first(window) >= 1 && last(window) <= N) || throw(ArgumentError("window $window is outside 1:$N"))
    length(window) >= 2 || throw(ArgumentError("window must contain at least two sites"))
    c = _nn_correlations(P)
    bonds = first(window):last(window)-1
    return sum((1 - sign(m.J[i]) * c[i]) / 2 for i in bonds) / length(bonds)
end
