# ============================================================================
# B2. Pfaffians, probabilities of bond patterns, one-time observables
# ============================================================================
#
# Bonds bₖ = σₖσₖ₊₁, k = 0..N-1 (b₀ = σ₁ through the ghost). For m consecutive bonds from k0,
# Z is the 2m × 2m antisymmetric matrix on the index list (k0, k0+1, k0+1, k0+2, …) with entries
# of X, except that the two consecutive copies of a site get entry 1. With D = diag(ε_k0, 1,
# ε_k0+1, 1, …) and Y block diagonal with blocks [0 1; -1 0]:
#     P(b_k = ε_k on the stretch, the rest free) = 2^{-m} Pf(Y + D Z D).
# Eliminating block by block (no pivoting), the product of the first k pivots is 2^k times the
# probability of the first k bonds of the stretch: one elimination gives every prefix.

# log Pf(A) for a complex antisymmetric matrix (A is overwritten): elimination with partial
# pivoting (largest entry of the current row). Returns (log|Pf|, Pf/|Pf|); (-Inf, 0) if Pf = 0.
function _logpf!(A::Matrix{ComplexF64})
    n = size(A, 1)
    isodd(n) && return (-Inf, zero(ComplexF64))
    la = 0.0; ph = one(ComplexF64)
    for k in 1:2:n-1
        jmax = k + 1; amax = abs(A[k, k+1])
        for j in k+2:n
            a = abs(A[k, j]); a > amax && (jmax = j; amax = a)
        end
        iszero(amax) && return (-Inf, zero(ComplexF64))
        if jmax != k + 1
            _swap_rc!(A, k + 1, jmax); ph = -ph
        end
        p = A[k, k+1]
        la += log(abs(p)); ph *= p / abs(p)
        _eliminate!(A, k, p)
    end
    return la, ph
end

function _swap_rc!(A, a, b)
    n = size(A, 1)
    for j in 1:n
        A[a, j], A[b, j] = A[b, j], A[a, j]
    end
    for i in 1:n
        A[i, a], A[i, b] = A[i, b], A[i, a]
    end
    return A
end

# Pf(A) = p · Pf(C - u bᵀ + b uᵀ) for A = [0 p aᵀ; -p 0 bᵀ; -a -b C], u = a/p (rows k, k+1).
# The pivot rows are copied first, so the rank-2 update runs down contiguous columns.
function _eliminate!(A, k, p)
    m = size(A, 1) - k - 1
    m <= 0 && return A
    u = Vector{ComplexF64}(undef, m); b = Vector{ComplexF64}(undef, m)
    @inbounds for t in 1:m
        u[t] = A[k, k+1+t] / p; b[t] = A[k+1, k+1+t]
    end
    return _rank2!(A, k + 1, u, b)
end

# A[off+i, off+j] += b_i u_j - u_i b_j for i, j in 1:length(u)
function _rank2!(A, off, u, b)
    m = length(u)
    @inbounds for j in 1:m
        uj = u[j]; bj = b[j]
        @simd for i in 1:m
            A[off+i, off+j] += b[i] * uj - u[i] * bj
        end
    end
    return A
end

# Y + D Z D on the bonds k0..k0+m-1 (D = diag(d[1], 1, d[2], 1, …)); sites are 0..N, X[s+1, ·]
function _bond_matrix(X::AbstractMatrix, k0::Integer, d::AbstractVector)
    m = length(d)
    idx = [k0 + (a + 1) ÷ 2 for a in 0:2m-1]          # (k0, k0+1, k0+1, k0+2, …)
    A = zeros(ComplexF64, 2m, 2m)
    for b in 1:2m, a in 1:b-1
        v = (iseven(a) && b == a + 1) ? one(ComplexF64) : X[idx[a]+1, idx[b]+1]
        v *= (isodd(a) ? d[(a+1)÷2] : 1) * (isodd(b) ? d[(b+1)÷2] : 1)
        A[a, b] = v; A[b, a] = -v
    end
    for r in 1:m
        A[2r-1, 2r] += 1; A[2r, 2r-1] -= 1
    end
    return A
end

# log of Re Σⱼ wⱼ exp(lⱼ) phⱼ, combining in log scale; -Inf if the sum is ≤ 0 (rounding)
function _logsum_real(w, l, ph)
    L = maximum(l)
    isfinite(L) || return -Inf
    s = real(sum(w[j] * ph[j] * exp(l[j] - L) for j in eachindex(w)))
    return s > 0 ? L + log(s) : -Inf
end

function _check_bonds(N, k0, m)
    (0 <= k0 && k0 + m - 1 <= N - 1) ||
        throw(ArgumentError("bonds $k0:$(k0+m-1) are outside 0:$(N-1) (bond k joins sites k and k+1; bond 0 is σ₁)"))
    return nothing
end

function _segment_logprob(law::GlauberLaw, k0::Integer, ε::AbstractVector)
    m = length(ε)
    m == 0 && return 0.0
    l = Vector{Float64}(undef, ncomponents(law)); ph = Vector{ComplexF64}(undef, ncomponents(law))
    for j in eachindex(law.X)
        l[j], ph[j] = _logpf!(_bond_matrix(law.X[j], k0, ε))
    end
    return _logsum_real(law.w, l, ph) - m * log(2.0)
end

"""
    segment_prob(law, k0, ε) -> Float64

Probability that the bonds `bₖ = σₖσₖ₊₁`, `k = k0, …, k0 + length(ε) - 1`, take the values
`ε` (±1), the rest free. Bond 0 is `σ₁` itself (a ghost spin `σ₀ = +1`), so `k0 = 0` with
`N` bonds is the probability of a configuration.

# Example
```julia
law = evolve_law(uniform_law(32), zero_field_chain(ones(31), 1.0), 3200)
segment_prob(law, 10, [1, 1, 1])    # σ₁₀ = σ₁₁ = σ₁₂ = σ₁₃
```
"""
function segment_prob(law::GlauberLaw, k0::Integer, ε::AbstractVector{<:Integer})
    all(e -> e == 1 || e == -1, ε) || throw(ArgumentError("ε must have entries ±1"))
    _check_bonds(law.N, k0, length(ε))
    return exp(_segment_logprob(law, k0, ε))
end

function _config_bonds(law, σ)
    length(σ) == law.N || throw(ArgumentError("σ has $(length(σ)) sites, the law has $(law.N)"))
    all(s -> s == 1 || s == -1, σ) || throw(ArgumentError("σ must have entries ±1"))
    return [k == 0 ? σ[1] : σ[k] * σ[k+1] for k in 0:law.N-1]
end

"""
    config_logprob(law, σ) -> Float64

`log P(σ)` for a configuration `σ` (entries ±1), combined in log scale over the components
(no underflow for large `N`). The accuracy is absolute on `P(σ)` (≤ 4e-13 measured up to β = 8).
The relative accuracy of small probabilities is worse at low temperature: every unsatisfied bond
costs a factor ~`e^{2β|J|}` (the entries `1 ± tanh βJ` cancel). Measured with `N = 6`,
`J ∈ [1, 4]`: at β = 3 the relative error is ~1e-10 for `P ≥ 1e-6` and ~1e-5 for `P ~ 1e-12`; at
β ≥ 4 probabilities below ~1e-16 have no relative accuracy, also for [`gibbs_law`](@ref) (use
[`equilibrium_logprob`](@ref) there). Returns `-Inf` if rounding makes the mixture non-positive.

# Example
```julia
m = zero_field_chain(randn(63), 1.0)
law = evolve_law(uniform_law(64), m, 6400)
config_logprob(law, ones(Int, 64)) - equilibrium_logprob(m, ones(Int, 64))
```
"""
config_logprob(law::GlauberLaw, σ::AbstractVector{<:Integer}) = _segment_logprob(law, 0, _config_bonds(law, σ))

"""
    config_prob(law, σ) -> Float64

`P(σ)` for a configuration `σ` (entries ±1). See [`config_logprob`](@ref).

# Example
```julia
m = zero_field_chain(randn(7), 1.0)
config_prob(evolve_law(uniform_law(8), m, 100), ones(Int, 8))
```
"""
config_prob(law::GlauberLaw, σ::AbstractVector{<:Integer}) = exp(config_logprob(law, σ))

"""
    equilibrium_logprob(model, σ) -> Float64

`log π(σ)` for the Gibbs law of `model` (`h = 0`): `β Σᵢ Jᵢσᵢσᵢ₊₁ - log Z`, with
`log Z = log 2 + Σᵢ log(2 cosh βJᵢ)`.

# Example
```julia
equilibrium_logprob(zero_field_chain([1.0, -0.5], 1.2), [1, 1, -1])
```
"""
function equilibrium_logprob(model::ChainModel, σ::AbstractVector{<:Integer})
    _require_h0(model, "equilibrium_logprob")
    N = nsites(model)
    length(σ) == N || throw(ArgumentError("σ has $(length(σ)) sites, the model has $N"))
    βJ = model.β .* model.J
    logZ = log(2.0) + sum(abs(x) + log1p(exp(-2abs(x))) for x in βJ)       # log(2 cosh x)
    return sum(βJ[i] * σ[i] * σ[i+1] for i in 1:N-1) - logZ
end

# ---------------------------------------------------------------------------
# One-time moments
# ---------------------------------------------------------------------------

"""
    magnetization(law) -> Vector{Float64}

`E[σᵢ]` for every site.

# Example
```julia
m = zero_field_chain([1.0, -0.5, 2.0], 1.2)
magnetization(evolve_law(product_law(fill(0.9, 4)), m, 40))
```
"""
magnetization(law::GlauberLaw) = _mean_X(law)[1, 2:end]

"""
    pair_correlations(law) -> Matrix{Float64}

`G[i, j] = E[σᵢσⱼ]` (`G[i, i] = 1`).

# Example
```julia
m = zero_field_chain(randn(15), 1.0)
G = pair_correlations(evolve_law(uniform_law(16), m, 1600))
```
"""
function pair_correlations(law::GlauberLaw)
    X = _mean_X(law); N = law.N
    G = Matrix{Float64}(I, N, N)
    for i in 1:N, j in i+1:N
        G[i, j] = G[j, i] = X[i+1, j+1]
    end
    return G
end

"""
    correlation(law, sites) -> Float64

`E[Π_{i ∈ sites} σᵢ]` for distinct sites (any number), as a Pfaffian of each component.

# Example
```julia
law = evolve_law(uniform_law(12), zero_field_chain(randn(11), 1.0), 1200)
correlation(law, [3, 4, 7, 9])
```
"""
function correlation(law::GlauberLaw, sites)
    s = sort(collect(sites))
    allunique(s) || throw(ArgumentError("sites must be distinct"))
    isempty(s) && return 1.0
    (1 <= first(s) && last(s) <= law.N) || throw(ArgumentError("sites must lie in 1:$(law.N)"))
    idx = (isodd(length(s)) ? [0; s] : s) .+ 1
    tot = zero(ComplexF64)
    for (w, X) in zip(law.w, law.X)
        l, ph = _logpf!(Matrix{ComplexF64}(X[idx, idx]))
        isfinite(l) && (tot += w * ph * exp(l))
    end
    return real(tot)
end

_wall_signs(model::ChainModel) = [J >= 0 ? 1 : -1 for J in model.J]      # J = 0 counts as +1

function _check_law_model(law::GlauberLaw, model::ChainModel)
    nsites(model) == law.N || throw(ArgumentError("the law has $(law.N) sites, the model has $(nsites(model))"))
    return nothing
end

"""
    energy(law, model) -> Float64

Mean energy `-Σᵢ Jᵢ E[σᵢσᵢ₊₁]` (total, not per site; `h = 0`).

# Example
```julia
m = zero_field_chain(randn(15), 1.0)
energy(evolve_law(uniform_law(16), m, 1600), m)
```
"""
function energy(law::GlauberLaw, model::ChainModel)
    _check_law_model(law, model)
    X = _mean_X(law)
    return -sum(model.J[i] * X[i+1, i+2] for i in 1:law.N-1)
end

"""
    wall_profile(law, model) -> Vector{Float64}

Probability that bond `i` (sites `i, i+1`) holds a wall, i.e. is unsatisfied:
`sgn(Jᵢ) σᵢσᵢ₊₁ = -1`, giving `(1 - sgn(Jᵢ) E[σᵢσᵢ₊₁])/2`. A bond with `Jᵢ = 0` uses the sign
`+1` (a wall is then a pair of unequal spins).

# Example
```julia
m = zero_field_chain(1 .+ rand(31), 2.0)
wall_profile(evolve_law(uniform_law(32), m, 3200), m)     # P(wall on bond i)
```
"""
function wall_profile(law::GlauberLaw, model::ChainModel)
    _check_law_model(law, model)
    X = _mean_X(law); g = _wall_signs(model)
    return [(1 - g[i] * X[i+1, i+2]) / 2 for i in 1:law.N-1]
end

"""
    wall_density(law::GlauberLaw, model; window=central_window(N)) -> Float64

Mean of [`wall_profile`](@ref) over the bonds with both sites in `window`: the exact version of
the tensor-train `wall_density(P, model; window)`. A bond with `Jᵢ = 0` counts as a wall when
its spins differ (the tensor-train version gives such a bond 1/2).
"""
function wall_density(law::GlauberLaw, model::ChainModel; window::AbstractUnitRange = central_window(law.N))
    _check_law_model(law, model)
    (first(window) >= 1 && last(window) <= law.N) || throw(ArgumentError("window $window is outside 1:$(law.N)"))
    length(window) >= 2 || throw(ArgumentError("window must contain at least two sites"))
    p = wall_profile(law, model)
    bonds = first(window):last(window)-1
    return sum(p[i] for i in bonds) / length(bonds)
end

"""
    spatial_correlation(law::GlauberLaw, r) -> Float64

`1/(N - r) Σᵢ E[σᵢσᵢ₊ᵣ]`, `r = 1, …, N-1`: the exact version of the tensor-train
`spatial_correlation(B, r)`.
"""
function spatial_correlation(law::GlauberLaw, r::Integer)
    N = law.N
    1 <= r <= N - 1 || throw(ArgumentError("r must lie in 1:$(N-1), got $r"))
    X = _mean_X(law)
    return sum(X[i+1, i+r+1] for i in 1:N-r) / (N - r)
end

# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

"""
    sample_config(law; rng=Random.default_rng()) -> (σ, logp)

A configuration drawn exactly from `law` and its log probability. Bonds are drawn in order
with all components at once: `P(prefix) = Re Σⱼ wⱼ Π(pivots)ⱼ / 2^k`, and the conditional of the
next bond is the ratio of two consecutive prefixes.

# Example
```julia
using Random
law = evolve_law(uniform_law(64), zero_field_chain(randn(63), 1.0), 6400)
σ, lp = sample_config(law; rng = Xoshiro(1))
```
"""
function sample_config(law::GlauberLaw; rng::AbstractRNG = Random.default_rng())
    N = law.N
    As = [_bond_Z(X, 0, N) for X in law.X]
    q = copy(law.w)
    σ = zeros(Int, N); s = 1; lp = 0.0
    c = Vector{ComplexF64}(undef, length(As))
    u = Vector{ComplexF64}(undef, 2N); v = Vector{ComplexF64}(undef, 2N)
    for k in 1:N
        r = 2k - 1                                  # rows r, r+1 hold bond k-1 (eliminated in place)
        for j in eachindex(As)
            c[j] = As[j][r, r+1]
        end
        up = clamp(real(sum(q[j] * (1 + c[j]) for j in eachindex(q))) / 2, 0.0, 1.0)
        e = rand(rng) < up ? 1 : -1
        p = e == 1 ? up : 1 - up
        lp += log(p)
        for j in eachindex(q)
            q[j] *= (1 + e * c[j]) / 2 / p
        end
        if k < N
            m = 2N - r - 1
            for j in eachindex(As)
                A = As[j]
                piv = 1 + e * c[j]
                @inbounds for t in 1:m
                    u[t] = e * A[r, r+1+t] / piv; v[t] = A[r+1, r+1+t]
                end
                _rank2!(A, r + 1, view(u, 1:m), view(v, 1:m))
            end
        end
        s *= e; σ[k] = s
    end
    return σ, lp
end

function _bond_Z(X::AbstractMatrix, k0::Integer, m::Integer)
    idx = [k0 + (a + 1) ÷ 2 for a in 0:2m-1]
    A = zeros(ComplexF64, 2m, 2m)
    for b in 1:2m, a in 1:b-1
        v = (iseven(a) && b == a + 1) ? one(ComplexF64) : X[idx[a]+1, idx[b]+1]
        A[a, b] = v; A[b, a] = -v
    end
    return A
end
