# ============================================================================
# B4. Two times: correlations, transitions, pairs of spins, overlap, response
# ============================================================================
#
# A law at time s (any GlauberLaw, e.g. evolve_law(law0, model, n₁)) is followed by ℓ more
# steps of `model` (or ℓ sweeps with time = :continuous). From a configuration x at time s the
# law at s + ℓ is Pfaffian with X(ℓ) = X_eq + E (x xᵀ - X_eq) Eᵀ (continuous time), so every
# conditional moment of one or two spins is affine in x xᵀ: averaging over x gives the two-time
# moments, and the Cauchy nodes of ℓ give the discrete lag.

function _check_lag(ℓ, time::Symbol)
    time in (:discrete, :continuous) || throw(ArgumentError("time must be :discrete or :continuous, got :$time"))
    ℓ >= 0 || throw(ArgumentError("the lag must be ≥ 0, got $ℓ"))
    time == :discrete && !isinteger(ℓ) &&
        throw(ArgumentError("a discrete lag must be an integer number of steps (got $ℓ); use time = :continuous for sweeps"))
    return nothing
end

# N × N propagator of the magnetizations over the lag: B^ℓ (steps) or e^{Mℓ} (sweeps)
function _lag_propagator(model::ChainModel, ℓ, time::Symbol)
    _check_lag(ℓ, time)
    time == :discrete && return exact_propagator(model, ℓ)
    return real(_expM(model, ℓ)[2:end, 2:end])
end

"""
    two_time_correlation(law, model, ℓ; time=:discrete) -> Matrix{Float64}

`C[i, j] = E[σᵢ(s+ℓ) σⱼ(s)] = (B^ℓ G(s))_ij`, where `law` is the law at time `s` and `ℓ` more
steps of `model` follow (`ℓ` sweeps of the continuous dynamics with `time = :continuous`,
propagator `e^{Mℓ}`). Spectral propagator: `ℓ` may be huge (e.g. `2^60`).

# Example
```julia
using LinearAlgebra
m = zero_field_chain(randn(31), 1.0)
law_s = evolve_law(uniform_law(32), m, 3200)
C = two_time_correlation(law_s, m, 6400)
diag(C)                                   # autocorrelations ⟨σᵢ(s+ℓ)σᵢ(s)⟩
```
"""
function two_time_correlation(law::GlauberLaw, model::ChainModel, ℓ::Real; time::Symbol = :discrete)
    _require_h0(model, "two_time_correlation")
    _check_law_model(law, model)
    return _lag_propagator(model, ℓ, time) * pair_correlations(law)
end

"""
    transition_prob(model, σ, σ′, ℓ; time=:discrete) -> Float64

`W^ℓ(σ, σ′)`: probability of the configuration `σ′` after `ℓ` steps of `model` from `σ` (entries
±1; `time = :continuous` for `ℓ` sweeps). For very small probabilities use
`config_logprob(evolve_law(config_law(σ), model, ℓ), σ′)`. The joint law of the two times is
`config_prob(law, σ) * transition_prob(model, σ, σ′, ℓ)`.

# Example
```julia
m = zero_field_chain(randn(7), 1.0)
transition_prob(m, ones(Int, 8), -ones(Int, 8), 1000)
```
"""
function transition_prob(model::ChainModel, σ::AbstractVector{<:Integer}, σ′::AbstractVector{<:Integer},
                         ℓ::Real; time::Symbol = :discrete)
    _check_lag(ℓ, time)
    length(σ) == nsites(model) || throw(ArgumentError("σ has $(length(σ)) sites, the model has $(nsites(model))"))
    return config_prob(evolve_law(config_law(σ), model, ℓ; time), σ′)
end

"""
    sample_two_times(law, model, ℓ; time=:discrete, rng=Random.default_rng()) -> (σs, σt, logp)

Exact sample of the configurations at time `s` (law `law`) and `s + ℓ` (`ℓ` more steps of
`model`, or sweeps with `time = :continuous`), drawn in two steps, with the log of their joint
probability `log P_s(σs) + log W^ℓ(σs, σt)`.

# Example
```julia
m = zero_field_chain(randn(15), 1.0)
σs, σt, logp = sample_two_times(evolve_law(uniform_law(16), m, 160), m, 1600)
```
"""
function sample_two_times(law::GlauberLaw, model::ChainModel, ℓ::Real; time::Symbol = :discrete,
                          rng::AbstractRNG = Random.default_rng())
    _check_lag(ℓ, time)
    _check_law_model(law, model)
    σs, l1 = sample_config(law; rng)
    σt, l2 = sample_config(evolve_law(config_law(σs), model, ℓ; time); rng)
    return σs, σt, l1 + l2
end

_pair_list(N) = [(i, j) for i in 1:N for j in i+1:N]

# Over the nodes of the lag (real parts of the weighted sums):
#   D[p, q] = E_ik E_jl - E_il E_jk     for p = (i, j), q = (k, l), and
#   c[p]    = (A - E A Eᵀ)_ij           with A the antisymmetric equilibrium X on the sites,
# so that E[σᵢσⱼ(s+ℓ) | σ(s) = x] = c[p] + Σ_q D[p, q] x_k x_l.
function _lag_pair_maps(model::ChainModel, ℓ, time::Symbol, prs)
    N = nsites(model); P = length(prs)
    if time == :continuous
        ts, ws = ComplexF64[ℓ], ComplexF64[1]
    else
        z, ws = _cauchy_nodes(Int(ℓ)); ts = z ./ N
    end
    A = _Xeq(model)[2:end, 2:end]
    D = zeros(P, P); c = zeros(P)
    for (t, w) in zip(ts, ws)
        E = _expM(model, t)[2:end, 2:end]
        B = A .- E * A * transpose(E)
        @inbounds for q in 1:P
            k, l = prs[q]
            for p in 1:P
                i, j = prs[p]
                D[p, q] += real(w * (E[i, k] * E[j, l] - E[i, l] * E[j, k]))
            end
        end
        for (p, (i, j)) in enumerate(prs)
            c[p] += real(w * B[i, j])
        end
    end
    return D, c
end

@inline function _sort4(a, b, c, d)
    a > b && ((a, b) = (b, a)); c > d && ((c, d) = (d, c))
    a > c && ((a, c) = (c, a)); b > d && ((b, d) = (d, b))
    b > c && ((b, c) = (c, b))
    return a, b, c, d
end

# F[p, q] = E[σᵢσⱼσᵤσᵥ] for p = (i, j), q = (u, v): per component the Pfaffian of four spins,
# G_ab G_cd - G_ac G_bd + G_ad G_bc on the sorted indices (G_aa = 1 covers repeated sites)
function _four_spin_moments(law::GlauberLaw, prs)
    N = law.N; P = length(prs)
    F = zeros(P, P)
    G = Matrix{ComplexF64}(undef, N, N)
    for (w, X) in zip(law.w, law.X)
        for i in 1:N
            G[i, i] = 1
            for j in i+1:N
                G[i, j] = G[j, i] = X[i+1, j+1]
            end
        end
        @inbounds for q in 1:P
            u, v = prs[q]
            for p in 1:P
                a, b, c, d = _sort4(prs[p][1], prs[p][2], u, v)
                F[p, q] += real(w * (G[a, b] * G[c, d] - G[a, c] * G[b, d] + G[a, d] * G[b, c]))
            end
        end
    end
    return F
end

"""
    two_time_pairs(law, model, ℓ; time=:discrete) -> (pairs, Q)

`Q[p, q] = E[σᵢσⱼ(s+ℓ) σᵤσᵥ(s)]` for every pair `pairs[p] = (i, j)` at the later time and
`pairs[q] = (u, v)` at time `s` (`i < j`, `u < v`; `pairs` in row-major order, `(1,2), (1,3), …`),
where `law` is the law at time `s` and `ℓ` more steps of `model` follow (sweeps with
`time = :continuous`). The lag maps are averaged over the nodes of `ℓ` and the four-spin
moments over the components of `law`, separately: the result is exact.

Cost `O(N⁶)` (one product of two `N²/2 × N²/2` matrices) and memory `O(N⁴)`.

# Example
```julia
m = zero_field_chain(randn(7), 1.0)
pairs, Q = two_time_pairs(evolve_law(uniform_law(8), m, 80), m, 40)
```
"""
function two_time_pairs(law::GlauberLaw, model::ChainModel, ℓ::Real; time::Symbol = :discrete)
    _require_h0(model, "two_time_pairs")
    _check_law_model(law, model)
    _check_lag(ℓ, time)
    prs = _pair_list(law.N)
    D, c = _lag_pair_maps(model, ℓ, time, prs)
    F = _four_spin_moments(law, prs)
    G = pair_correlations(law)
    g = [G[u, v] for (u, v) in prs]
    return prs, c * transpose(g) .+ D * F
end

# nodes (w, E = e^{Mt}ᵀ) of the lag ℓ, transposed for contiguous access, and c[i, j] = E[σᵢσⱼ(s+ℓ)]
# from the constant term, as in `_lag_pair_maps`
function _lag_nodes(model::ChainModel, ℓ, time::Symbol)
    N = nsites(model)
    ts, ws = time == :continuous ? (ComplexF64[ℓ], ComplexF64[1]) :
             ((z, w) = _cauchy_nodes(Int(ℓ)); (z ./ N, w))
    A = _Xeq(model)[2:end, 2:end]
    c = zeros(N, N)
    Es = map(zip(ts, ws)) do (t, w)
        E = _expM(model, t)[2:end, 2:end]
        c .+= real.(w .* (A .- E * A * transpose(E)))
        (ComplexF64(w), Matrix(transpose(E)))
    end
    return Es, c
end

function _component_G(w, X)
    N = size(X, 1) - 1
    G = Matrix{ComplexF64}(I, N, N)
    for j in 2:N, i in 1:j-1
        G[i, j] = G[j, i] = X[i+1, j+1]
    end
    return ComplexF64(w), G
end

# d[k, l] += Re w (E_ik E_jl - E_il E_jk), k < l, with Et = transpose(E)
function _add_minor_row!(d, w, Et, i, j)
    N = size(d, 1)
    @inbounds for l in 2:N
        a = w * Et[l, j]; b = w * Et[l, i]
        @simd for k in 1:l-1
            d[k, l] += real(Et[k, i] * a - b * Et[k, j])
        end
    end
    return d
end

# f[k, l] += Re w E[σₖσₗσᵢσⱼ], k < l, i < j. With the pairs (k,l), (i,j) the Pfaffian of the sorted
# spins is ±G_kl G_ij ± G_ki G_lj ± G_kj G_li; only the interleaving fixes the signs.
function _add_four_spin_row!(f, w, G, i, j)
    N = size(f, 1); gij = w * G[i, j]
    @inbounds for l in 2:N
        a = w * G[l, j]; b = w * G[l, i]
        for k in 1:l-1
            x = G[k, l] * gij; y = G[k, i] * a; z = G[k, j] * b
            v = if l <= i || j <= k || (k <= i && j <= l) || (i <= k && l <= j)   # disjoint or nested
                (l <= i || j <= k) ? x - y + z : x + y - z
            else                                                                    # crossed
                y - x + z
            end
            f[k, l] += real(v)
        end
    end
    return f
end

"""
    overlap_moments(law, model, ℓ; time=:discrete) -> (Eq, Eq2)

First and second moments of the two-time overlap `q = (1/N) Σᵢ σᵢ(s) σᵢ(s+ℓ)`, where `law` is the
law at time `s` and `ℓ` more steps of `model` follow: `E q = tr(B^ℓ G(s))/N` and
`E q² = (N + 2 Σ_{i<j} E[σᵢσⱼ(s+ℓ) σᵢσⱼ(s)])/N²`. Time `O(N⁴)` per node and component, memory
`O(N²)` per node and component: only the diagonal pairs are needed, one row at a time.

# Example
```julia
m = zero_field_chain(randn(15), 1.0)
Eq, Eq2 = overlap_moments(evolve_law(uniform_law(16), m, 160), m, 1600)
Eq2 - Eq^2                                # variance of the overlap
```
"""
function overlap_moments(law::GlauberLaw, model::ChainModel, ℓ::Real; time::Symbol = :discrete)
    _require_h0(model, "overlap_moments")
    _check_law_model(law, model)
    _check_lag(ℓ, time)
    N = law.N
    Es, c = _lag_nodes(model, ℓ, time)
    Gs = [_component_G(w, X) for (w, X) in zip(law.w, law.X)]
    G = pair_correlations(law)
    diagQ = 0.0
    d = zeros(N, N); f = zeros(N, N)          # row (i, j) of D and column (i, j) of F, k < l
    for j in 2:N, i in 1:j-1
        fill!(d, 0); fill!(f, 0)
        for (w, E) in Es
            _add_minor_row!(d, w, E, i, j)
        end
        for (w, g) in Gs
            _add_four_spin_row!(f, w, g, i, j)
        end
        diagQ += c[i, j] * G[i, j] + dot(d, f)
    end
    Eq = tr(two_time_correlation(law, model, ℓ; time)) / N
    return Eq, (N + 2diagQ) / N^2
end

"""
    response(law, model, ℓ) -> Matrix{Float64}

Linear response `R[i, j] = ∂E[σᵢ(s+1+ℓ)]/∂hⱼ` to a field `hⱼ` on site `j` (local field
`Jⱼ₋₁σⱼ₋₁ + Jⱼσⱼ₊₁ + hⱼ`) that acts only during the step `s → s+1`, where `law` is the law at
time `s` (discrete time):
`R = B^ℓ diag(β qⱼ/N)`, `qⱼ = 1 - (a⁻ⱼ)² - (a⁺ⱼ)² - 2a⁻ⱼa⁺ⱼ Gⱼ₋₁,ⱼ₊₁(s)`.
In equilibrium (`law = gibbs_law(model)`) the fluctuation–dissipation relation
`T R = C(ℓ) - C(ℓ+1)` holds exactly, with `C(ℓ) = two_time_correlation(law, model, ℓ)`.

# Example
```julia
m = zero_field_chain(randn(15), 1.0)
law = gibbs_law(m)
R = response(law, m, 100)
```
"""
function response(law::GlauberLaw, model::ChainModel, ℓ::Integer)
    _require_h0(model, "response")
    _check_law_model(law, model)
    _check_lag(ℓ, :discrete)
    N = law.N
    am, ap = glauber_coefficients(model)
    G = pair_correlations(law)
    q = [1 - am[j]^2 - ap[j]^2 - (1 < j < N ? 2am[j] * ap[j] * G[j-1, j+1] : 0.0) for j in 1:N]
    return exact_propagator(model, ℓ) .* transpose(model.β .* q ./ N)
end
