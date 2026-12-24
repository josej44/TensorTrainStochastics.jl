# ============================================================================
# B1. Laws of the zero-field chain as mixtures of Pfaffian laws
# ============================================================================
#
# Index 1 of every X is a ghost spin σ₀ ≡ +1, index i+1 is site i. X is antisymmetric with
# X[i+1, j+1] = E[σᵢσⱼ] for 0 ≤ i < j ≤ N (so X[1, i+1] = mᵢ). For a product law or a Gibbs
# law (h = 0), and for the continuous-time evolution of either, every moment of an even number
# of spins is the Pfaffian of X restricted to those indices (an odd number gets the ghost).
#
# Continuous time (t in sweeps, also complex): X(t) = X_eq + E (X(0) - X_eq) Eᵀ, E = e^{Mt}
# extended with E₀₀ = 1, Eᵀ a plain transpose. Discrete time (n steps of W = (1/N) Σᵢ Wᵢ):
# e^{tL} = Σ_k e^{-Nt} (Nt)^k/k! W^k, so W^n is the n-th Taylor coefficient in z = Nt, taken
# by the Cauchy formula on |z| = n: a mixture of ~15 continuous laws at complex times.

"""
    GlauberLaw

Exact law of the open chain with `h = 0`, as a mixture `Σⱼ wⱼ μ[Xⱼ]` of Pfaffian laws: one
component for an initial law or a continuous-time evolution, about 15 per discrete-time
evolution (complex weights and matrices; every observable is the real part of the weighted
sum). Built with [`uniform_law`](@ref), [`product_law`](@ref), [`config_law`](@ref) or
[`gibbs_law`](@ref) and evolved with [`evolve_law`](@ref).

Fields: `N` (sites), `w` (weights, `real(sum(w)) = 1`), `X` (`(N+1) × (N+1)` antisymmetric
matrices, index 1 is a ghost spin `+1`), `half` (only the nodes with `θ ≥ 0` of one discrete
stage are stored, with doubled weights; observables take the real part).

# Example
```julia
m = zero_field_chain([1.0, -0.5, 2.0], 1.2)
law = evolve_law(uniform_law(4), m, 100)
ncomponents(law), magnetization(law)
```
"""
struct GlauberLaw
    N::Int
    w::Vector{ComplexF64}
    X::Vector{Matrix{ComplexF64}}
    half::Bool
end

nsites(law::GlauberLaw) = law.N

"""
    ncomponents(law) -> Int

Number of Pfaffian components of the mixture `law`.

# Example
```julia
ncomponents(evolve_law(uniform_law(8), zero_field_chain(ones(7), 1.0), 2^20))
```
"""
ncomponents(law::GlauberLaw) = length(law.w)

Base.show(io::IO, law::GlauberLaw) = print(io, "GlauberLaw(N = $(law.N), $(ncomponents(law)) component(s))")

"""
    zero_field_chain(J, β) -> ChainModel

`ChainModel(J, zeros(N), β)` with `N = length(J) + 1`: the open chain with couplings `J` (any
sign, zeros allowed) and no fields.

# Example
```julia
m = zero_field_chain([1.0, -0.5, 2.0], 1.2)
```
"""
zero_field_chain(J::AbstractVector{<:Real}, β::Real) = ChainModel(collect(float.(J)), zeros(length(J) + 1), β)

function _X_from(m::AbstractVector, G::AbstractMatrix)
    N = length(m)
    X = zeros(ComplexF64, N + 1, N + 1)
    for i in 1:N
        X[1, i+1] = m[i]; X[i+1, 1] = -m[i]
        for j in i+1:N
            X[i+1, j+1] = G[i, j]; X[j+1, i+1] = -G[i, j]
        end
    end
    return X
end

_single(X) = GlauberLaw(size(X, 1) - 1, [1.0 + 0im], [X], false)

"""
    product_law(m0) -> GlauberLaw

Product law with magnetizations `m0[i] = E[σᵢ] ∈ [-1, 1]`.

# Example
```julia
law0 = product_law(fill(0.8, 16))
```
"""
function product_law(m0::AbstractVector{<:Real})
    N = length(m0)
    N >= 2 || throw(ArgumentError("a law needs N ≥ 2 sites, got $N"))
    all(x -> -1 <= x <= 1, m0) || throw(ArgumentError("magnetizations must lie in [-1, 1]"))
    m = collect(float.(m0))
    return _single(_X_from(m, m * m'))
end

"""
    uniform_law(N) -> GlauberLaw

The uniform law on the `2^N` configurations (infinite-temperature start).

# Example
```julia
law0 = uniform_law(16)
```
"""
uniform_law(N::Integer) = product_law(zeros(N))

"""
    config_law(σ) -> GlauberLaw

The law concentrated on the configuration `σ` (entries ±1).

# Example
```julia
law0 = config_law([1, 1, -1, 1])                          # deterministic start
```
"""
function config_law(σ::AbstractVector{<:Integer})
    all(s -> s == 1 || s == -1, σ) || throw(ArgumentError("σ must have entries ±1"))
    return product_law(float.(σ))
end

"""
    gibbs_law(model) -> GlauberLaw

The Gibbs law of `model` (`h = 0`, any couplings and β): a start at another temperature or
with other couplings than those of the dynamics.

# Example
```julia
law0 = gibbs_law(zero_field_chain(ones(15), 0.2))         # equilibrium at β = 0.2
law = evolve_law(law0, zero_field_chain(ones(15), 2.0), 1600)
```
"""
function gibbs_law(model::ChainModel)
    _require_h0(model, "gibbs_law")
    N = nsites(model)
    return _single(_X_from(zeros(N), equilibrium_G(model)))
end

# X_eq with the ghost row (zero)
_Xeq(model::ChainModel) = _X_from(zeros(nsites(model)), equilibrium_G(model))

# e^{Mt} for complex t (N × N), componentwise accurate. In the gauge J → |J|, M is the generator of a
# walk with rates a⁻, a⁺ ≥ 0 and killing kᵢ = 1 - a⁻ᵢ - a⁺ᵢ = 2/(1 + e^{2β(|Jᵢ₋₁|+|Jᵢ|)}) > 0. The pair
# (E, κ), κ = probability of having been killed, is squared as E ← E², κ ← κ + Eκ, and every diagonal
# entry is then reset to 1 - Σ_{j≠i} E_ij - κᵢ. Errors stay relative to the off-diagonal entries and to κ,
# so slow modes are not lost and the error does not double at each squaring.
function _expM_walk(m::ChainModel, t::Number)
    N = nsites(m); x = abs.(m.β .* m.J)
    am, ap = glauber_coefficients(m); am = abs.(am); ap = abs.(ap)
    s = [1; cumprod([J < 0 ? -1 : 1 for J in m.J])]
    kill = [2 / (1 + exp(2 * ((i > 1 ? x[i-1] : 0.0) + (i < N ? x[i] : 0.0)))) for i in 1:N]
    P = Matrix(Tridiagonal(am[2:N], zeros(N), ap[1:N-1]))          # M = P - I
    q = max(0, ceil(Int, log2(4abs(t)))); h = complex(t) / 2.0^q
    n = 18
    pw = [h^j / factorial(j) for j in 0:n+1]                       # h^j/j!
    E = zeros(ComplexF64, N, N); κ = zeros(ComplexF64, N)
    Pj = Matrix{Float64}(I, N, N); v = copy(kill)
    for j in 0:n
        E .+= pw[j+1] .* Pj
        κ .+= sum(@view pw[j+2:end]) .* v                          # ∫₀ʰ e^{-u} uʲ/j! du = e^{-h} Σ_{i>j} hⁱ/i!
        Pj = Pj * P; v = P * v
    end
    E .*= exp(-h); κ .*= exp(-h)
    for r in 0:q
        if r > 0
            κ = κ .+ E * κ; E = E * E
        end
        for i in 1:N
            E[i, i] = 0
            E[i, i] = 1 - sum(@view E[i, :]) - κ[i]
        end
    end
    return s .* E .* transpose(s)
end

# the same with the ghost row and column (E₀₀ = 1)
function _expM(model::ChainModel, t::Number)
    N = nsites(model)
    E = zeros(ComplexF64, N + 1, N + 1)
    E[1, 1] = 1
    E[2:end, 2:end] = iszero(t) ? Matrix{ComplexF64}(I, N, N) : _expM_walk(model, t)
    return E
end

function _evolve_X(X0, Xeq, E)
    Y = Xeq .+ E * (X0 .- Xeq) * transpose(E)
    return (Y .- transpose(Y)) ./ 2
end

# Nodes and weights of the Cauchy formula for the n-th coefficient: z_j = n e^{iθ_j},
# w_j ∝ exp(n(e^{iθ_j} - 1 - iθ_j)), θ_j = 2πj/K, K = ⌈9√n⌉ + 20. For n ≥ 45 only |θ| ≤ 9/√n
# (the weight is a Gaussian of width 1/√n); for n < 45 the whole circle (the eigenvalue-0 term
# of W does not decay with θ). `full = false`: θ ≥ 0 only, doubled weights for θ > 0 (the
# observables take the real part); `full = true`: both signs of θ, for a second stage.
function _cauchy_nodes(n::Integer; full::Bool = false)
    n >= 0 || throw(ArgumentError("the number of steps must be ≥ 0, got $n"))
    n == 0 && return (ComplexF64[0], ComplexF64[1])
    K = ceil(Int, 9 * sqrt(n)) + 20
    J = n < 45 ? K ÷ 2 : min(K ÷ 2, ceil(Int, 9K / (2π * sqrt(n))))
    θ = [2π * j / K for j in 0:J]
    s = [t < 1e-2 ? -t^3 / 6 + t^5 / 120 - t^7 / 5040 : sin(t) - t for t in θ]
    w = [exp(complex(-2n * sin(t / 2)^2, n * sj)) for (t, sj) in zip(θ, s)]
    z = [n * cis(t) for t in θ]
    atpi = iseven(K) && J == K ÷ 2                      # θ = π is its own conjugate
    if full
        lastc = atpi ? J : J + 1                        # conjugate copies of θ_1..θ_J (not π)
        z = [z; conj.(z[2:lastc])]
        w = [w; conj.(w[2:lastc])]
    else
        w[2:end] .*= 2
        atpi && (w[end] /= 2)
    end
    return z, w ./ real(sum(w))
end

"""
    evolve_law(law, model, n; time=:discrete) -> GlauberLaw

Exact law after `n` steps of the sequential Glauber dynamics of `model` (`h = 0`; one site
chosen uniformly per step, `W = (1/N) Σᵢ Wᵢ`), from `law`. With `time = :continuous`, `n` is
a time in sweeps (any real `≥ 0`) of the continuous-time dynamics `e^{N t (W - 1)}`.
Evolutions chain: a protocol with several temperatures or couplings is a sequence of calls.

The discrete law is a mixture of continuous laws at complex times (Cauchy formula for the
`n`-th power of `W`), with 14 to 20 components for `n ≥ 45` however large `n` is, up to ~50
for small `n`. Every observable linear in the law is exact to rounding; chaining two discrete
stages multiplies the numbers of components.

# Arguments
- `law::GlauberLaw`: the starting law.
- `model::ChainModel`: couplings and β of the dynamics (`h = 0`).
- `n`: number of steps (integer, may be huge, e.g. `2^50`), or sweeps with `time = :continuous`.

# Example
```julia
m = zero_field_chain(randn(63), 1.0)
law = evolve_law(uniform_law(64), m, 6400)          # 100 sweeps
magnetization(law), wall_density(law, m)
```
"""
function evolve_law(law::GlauberLaw, model::ChainModel, n::Real; time::Symbol = :discrete)
    _require_h0(model, "evolve_law")
    nsites(model) == law.N || throw(ArgumentError("the law has $(law.N) sites, the model has $(nsites(model))"))
    n >= 0 || throw(ArgumentError("times must be ≥ 0, got $n"))
    Xeq = _Xeq(model)
    if time == :continuous
        iszero(n) && return law
        E = _expM(model, n)
        return GlauberLaw(law.N, copy(law.w), [_evolve_X(X, Xeq, E) for X in law.X], law.half)
    elseif time == :discrete
        isinteger(n) || throw(ArgumentError("a discrete time must be an integer number of steps (got $n); use time = :continuous for sweeps"))
        n = Int(n)
        n == 0 && return law
        z, wn = _cauchy_nodes(n; full = law.half)
        Es = [_expM(model, zj / law.N) for zj in z]
        w = ComplexF64[]; Xs = Matrix{ComplexF64}[]
        for (wa, Xa) in zip(law.w, law.X), (wj, E) in zip(wn, Es)
            push!(w, wa * wj); push!(Xs, _evolve_X(Xa, Xeq, E))
        end
        return GlauberLaw(law.N, w, Xs, true)
    else
        throw(ArgumentError("time must be :discrete or :continuous, got :$time"))
    end
end

# Σⱼ wⱼ Xⱼ: enough for every one- and two-spin moment
_mean_X(law::GlauberLaw) = real(sum(w .* X for (w, X) in zip(law.w, law.X)))
