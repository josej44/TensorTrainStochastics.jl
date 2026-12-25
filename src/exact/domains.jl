# ============================================================================
# B3. Domains, number of walls, distances to equilibrium
# ============================================================================

# Prefix probabilities of a stretch of bonds from k0 with values ε: P[r] = probability of the first
# r bonds. Block elimination without pivoting, all components in lockstep. P is nonincreasing in r,
# so once it falls below _PREFIX_FLOOR every longer prefix is below it too and is set to 0: going on
# would divide by a pivot that is only rounding noise (1 - tanh βJ at low temperature).
const _PREFIX_FLOOR = 1e-14
function _prefix_probs(law::GlauberLaw, k0::Integer, ε::AbstractVector)
    m = length(ε)
    P = zeros(m)
    As = [_bond_matrix(X, k0, ε) for X in law.X]
    pr = copy(law.w)
    for r in 1:m
        k = 2r - 1
        for j in eachindex(As)
            pr[j] *= As[j][k, k+1] / 2
        end
        s = real(sum(pr))
        s > _PREFIX_FLOOR || break
        P[r] = s
        r < m && for A in As
            p = A[k, k+1]
            iszero(p) || _eliminate!(A, k, p)
        end
    end
    return P
end

"""
    domain_size_distribution(law, model=nothing; convention=:package, lmax=nothing) -> Vector{Float64}

Distribution of domain lengths, in two conventions:

- `:package` (the default; `model` not needed): maximal runs of equal spins, boundaries
  included, as the tensor-train `cluster_size_prob(B, l)`:
  `p[l] = (l/N) Σᵢ P(sites i..i+l-1 form a maximal run)`, `l = 1, …, N`; `sum(p) = 1`.
- `:walls` (needs `model`, `N ≥ 3`): stretches between two walls (unsatisfied bonds,
  `sgn(Jᵢ)σᵢσᵢ₊₁ = -1`, with sign `+1` when `Jᵢ = 0`), away from the ends:
  `D[ℓ] = 1/(N-ℓ-1) Σ_{i=1}^{N-ℓ-1} P(wall at i, none at i+1..i+ℓ-1, wall at i+ℓ)`,
  `ℓ = 1, …, N-2`.

`lmax` keeps only the lengths `1:lmax`. One elimination per starting site gives every length
by inclusion–exclusion: cost `O(N⁴)` per component, `O(N lmax³)` with `lmax`.

# Example
```julia
m = zero_field_chain(randn(63), 1.0)
law = evolve_law(uniform_law(64), m, 6400)
p = domain_size_distribution(law)                                   # sum(p) ≈ 1
D = domain_size_distribution(law, m; convention = :walls, lmax = 20)
```
"""
function domain_size_distribution(law::GlauberLaw, model::Union{Nothing,ChainModel} = nothing;
                                  convention::Symbol = :package, lmax::Union{Nothing,Integer} = nothing)
    N = law.N
    model === nothing || _check_law_model(law, model)
    if convention == :package
        L = lmax === nothing ? N : Int(lmax)
        1 <= L <= N || throw(ArgumentError("lmax must lie in 1:$N, got $L"))
        dist = zeros(L)
        for i in 1:N
            off = i > 1 ? 1 : 0
            lo = i > 1 ? i - 1 : 1
            hi = min(N - 1, i + L - 1)
            ε = [k == i - 1 ? -1 : 1 for k in lo:hi]
            P = _prefix_probs(law, lo, ε)
            Q(s) = off + s == 0 ? 1.0 : P[off+s]
            for l in 1:min(L, N - i + 1)
                dist[l] += i + l - 1 <= N - 1 ? Q(l - 1) - Q(l) : Q(l - 1)
            end
        end
        return dist .* (1:L) ./ N
    elseif convention == :walls
        model === nothing && throw(ArgumentError("convention = :walls needs the model (signs of J)"))
        N >= 3 || throw(ArgumentError("convention = :walls needs N ≥ 3, got N = $N"))
        L = lmax === nothing ? N - 2 : Int(lmax)
        1 <= L <= N - 2 || throw(ArgumentError("lmax must lie in 1:$(N-2), got $L"))
        g = _wall_signs(model)
        D = zeros(L)
        for i in 1:N-2
            hi = min(N - 1, i + L)
            ε = [k == i ? -g[k] : g[k] for k in i:hi]
            P = _prefix_probs(law, i, ε)
            for ℓ in 1:min(L, N - 1 - i)
                D[ℓ] += P[ℓ] - P[ℓ+1]
            end
        end
        return [D[ℓ] / (N - ℓ - 1) for ℓ in 1:L]
    else
        throw(ArgumentError("convention must be :package or :walls, got :$convention"))
    end
end

"""
    wall_number_distribution(law, model) -> Vector{Float64}

`P(n walls)`, `n = 0, …, N-1`, for the walls of [`wall_profile`](@ref). From the generating
function `E zⁿ = ((1+z)/2)^{N-1} Pf(Y + D_w Z D_w)` on the bonds `1..N-1`, with
`w_k = sgn(J_k)(1-z)/(1+z)`, inverted by a discrete Fourier transform on an odd number of
points (which avoids `z = -1`). Cost `O(N⁴)` per component.

# Example
```julia
m = zero_field_chain(randn(31), 1.0)
p = wall_number_distribution(evolve_law(uniform_law(32), m, 3200), m)   # p[n+1] = P(n walls)
```
"""
function wall_number_distribution(law::GlauberLaw, model::ChainModel)
    _check_law_model(law, model)
    N = law.N
    nn = isodd(N) ? N : N + 1
    g = _wall_signs(model)
    out = zeros(ComplexF64, N)
    for (w, X) in zip(law.w, law.X), a in 0:nn-1
        x = 2π * a / nn
        zz = cis(-x)
        d = g .* ((1 - zz) / (1 + zz))
        l, ph = _logpf!(_bond_matrix(X, 1, d))
        isfinite(l) || continue
        gen = w * ph * exp((N - 1) * log((1 + zz) / 2) + l)
        for n in 0:N-1
            out[n+1] += gen * cis(x * n) / nn
        end
    end
    return real.(out)
end

# ---------------------------------------------------------------------------
# Distances to the equilibrium of a model
# ---------------------------------------------------------------------------

_all_configs_pm(N) = ([((a >> (i - 1)) & 1) == 1 ? 1 : -1 for i in 1:N] for a in 0:2^N-1)

function _distance(f_exact, f_sample, law::GlauberLaw, model::ChainModel, nsamples, rng, exact)
    _check_law_model(law, model)
    _require_h0(model, "the distance to equilibrium")
    if exact
        law.N <= 12 || throw(ArgumentError("exact enumeration is limited to N ≤ 12 (got $(law.N)); use exact = false"))
        acc = 0.0
        for σ in _all_configs_pm(law.N)
            acc += f_exact(config_prob(law, σ), exp(equilibrium_logprob(model, σ)))
        end
        return (value = acc, stderr = 0.0)
    end
    nsamples >= 2 || throw(ArgumentError("nsamples must be ≥ 2"))
    v = map(1:nsamples) do _
        σ, lp = sample_config(law; rng)
        f_sample(lp, equilibrium_logprob(model, σ))
    end
    return (value = sum(v) / nsamples, stderr = std(v) / sqrt(nsamples))
end

"""
    tv_distance(law, model; exact=N ≤ 12, nsamples=1000, rng=Random.default_rng()) -> (value, stderr)

Total-variation distance `½ Σ_σ |P(σ) - π(σ)|` to the Gibbs law `π` of `model`. Exact by
enumeration when `exact` (`N ≤ 12`, `stderr = 0`); otherwise the mean of `(1 - π/P)₊` over
`nsamples` exact samples of `P`, with its standard error.

# Example
```julia
m = zero_field_chain(randn(7), 1.0)
tv, err = tv_distance(evolve_law(uniform_law(8), m, 80), m)            # exact (N ≤ 12), err = 0
```
"""
tv_distance(law::GlauberLaw, model::ChainModel; exact::Bool = law.N <= 12, nsamples::Integer = 1000,
            rng::AbstractRNG = Random.default_rng()) =
    _distance((p, q) -> abs(p - q) / 2, (lp, lq) -> max(0.0, -expm1(lq - lp)), law, model, nsamples, rng, exact)

"""
    kl_divergence(law, model; exact=N ≤ 12, nsamples=1000, rng=Random.default_rng()) -> (value, stderr)

Kullback–Leibler divergence `KL(P ‖ π) = Σ_σ P(σ) log(P(σ)/π(σ))` to the Gibbs law `π` of
`model`. Exact by enumeration when `exact` (`N ≤ 12`); otherwise the mean of `log P - log π`
over `nsamples` exact samples of `P`, with its standard error.

# Example
```julia
m = zero_field_chain(randn(31), 1.0)
kl, err = kl_divergence(evolve_law(uniform_law(32), m, 3200), m; nsamples = 200)
```
"""
kl_divergence(law::GlauberLaw, model::ChainModel; exact::Bool = law.N <= 12, nsamples::Integer = 1000,
              rng::AbstractRNG = Random.default_rng()) =
    _distance((p, q) -> p > 0 ? p * log(p / q) : 0.0, (lp, lq) -> lp - lq, law, model, nsamples, rng, exact)
