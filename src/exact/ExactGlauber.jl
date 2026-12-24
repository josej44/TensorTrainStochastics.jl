"""
    ExactGlauber

Exact results for sequential Glauber (heat-bath) dynamics on the open Ising chain, without
tensor trains or Monte Carlo. One time step updates one site chosen uniformly at random,
`W = (1/N) Σᵢ Wᵢ`; time in sweeps is `τ = t/N`. A submodule of TensorTrainStochastics: only the
name `ExactGlauber` is exported by the package; use `using TensorTrainStochastics.ExactGlauber`
or qualified names (`ExactGlauber.exact_m`).

- A1–A4 need zero fields (`h = 0`): the local field then enters only through
  `tanh(β h_locᵢ(σ)) = a⁻ᵢ σᵢ₋₁ + a⁺ᵢ σᵢ₊₁`, which closes the equations for the one- and
  two-point functions (Glauber 1963).
- A5 are the closed forms for the homogeneous infinite chain in the continuum time limit.
- A6 is dense enumeration (`N ≤ 12`, any `h`), with configurations ordered as
  `all_configs` in `test/helpers.jl` (site 1 runs fastest; index `q = 2` is `σ = +1`).
"""
module ExactGlauber

using LinearAlgebra
using Random
using Statistics: std
using SpecialFunctions: besselix
using ..TensorTrainStochastics: ChainModel, central_window
# methods for exact laws are added to these generic functions of the package
import ..TensorTrainStochastics: nsites, wall_density, spatial_correlation

export glauber_coefficients, glauber_X, glauber_B,
       exact_m, exact_G_steps, exact_C, exact_G_squaring,
       exact_autocorr, exact_autocorr_dense, exact_propagator, slow_rate,
       equilibrium_G, equilibrium_rho,
       pure_autocorr_quench, pure_G_quench, pure_rho_quench, pure_autocorr_aging,
       pure_autocorr_equilibrium,
       dense_spins, dense_W, dense_power, dense_pi, dense_product_law,
       dense_magnetization, dense_G, dense_C
# B: exact laws (Pfaffian mixtures), one-time observables, full law, domains, walls, distances,
# two times, response, spectrum and activity
export GlauberLaw, ncomponents, zero_field_chain,
       uniform_law, product_law, config_law, gibbs_law, evolve_law,
       magnetization, pair_correlations, correlation, energy, wall_profile, wall_density,
       spatial_correlation,
       config_prob, config_logprob, sample_config, segment_prob, equilibrium_logprob,
       domain_size_distribution, wall_number_distribution, tv_distance, kl_divergence,
       two_time_correlation, transition_prob, sample_two_times, two_time_pairs, overlap_moments,
       response, relaxation_rates, relaxation_time, activity_scgf
# B6: low-temperature APPROXIMATIONS (not exact), in extremal.jl
export valley_depth, extremal_wall_profiles

_require_h0(m, f) = all(iszero, m.h) ||
    throw(ArgumentError("$f needs zero fields (h = 0); this model has nonzero h"))

function _check_times(ts)
    (issorted(ts) && all(>=(0), ts)) || throw(ArgumentError("times must be sorted and ≥ 0"))
    return nothing
end

# ============================================================================
# A1. Coefficients, X and B
# ============================================================================

# log|sinh u| and log(cosh x + cosh y), without overflow
_logabssinh(u) = (a = abs(u); iszero(a) ? -Inf : a + log1p(-exp(-2a)) - log(2.0))
function _logcoshsum(x, y)
    M = max(abs(x), abs(y))
    return M + log((exp(x - M) + exp(-x - M) + exp(y - M) + exp(-y - M)) / 2)
end

# With x = 2βJᵢ₋₁, y = 2βJᵢ (J₀ = J_N = 0):
#   a⁻ᵢ = ½[tanh β(Jᵢ₋₁+Jᵢ) + tanh β(Jᵢ₋₁-Jᵢ)] = sinh x / (cosh x + cosh y)
#   a⁺ᵢ = ½[tanh β(Jᵢ₋₁+Jᵢ) - tanh β(Jᵢ₋₁-Jᵢ)] = sinh y / (cosh x + cosh y)
# The right-hand sides do not cancel catastrophically when βJ is large.
# Returns signs and log-magnitudes of a⁻ and a⁺.
function _coefficient_logs(m::ChainModel)
    N = nsites(m); β = m.β
    x = [0.0; 2β .* m.J]
    y = [2β .* m.J; 0.0]
    lden = [_logcoshsum(x[i], y[i]) for i in 1:N]
    return sign.(x), _logabssinh.(x) .- lden, sign.(y), _logabssinh.(y) .- lden
end

"""
    glauber_coefficients(m) -> (am, ap)

`a⁻ᵢ` and `a⁺ᵢ` (`a⁻₁ = a⁺_N = 0`), such that `tanh(β h_locᵢ(σ)) = a⁻ᵢ σᵢ₋₁ + a⁺ᵢ σᵢ₊₁`
for every configuration when `h = 0`.

# Example
```julia
m = zero_field_chain([1.0, -0.5, 2.0], 1.2)
am, ap = glauber_coefficients(m)
```
"""
function glauber_coefficients(m::ChainModel)
    _require_h0(m, "glauber_coefficients")
    sm, lm, sp, lp = _coefficient_logs(m)
    return sm .* exp.(lm), sp .* exp.(lp)
end

"""
    glauber_X(m) -> Tridiagonal

`X` with `X[i,i-1] = a⁻ᵢ`, `X[i,i+1] = a⁺ᵢ`, `X[i,i] = -1` (`dm/dτ = X m` in continuous time).

# Example
```julia
X = glauber_X(zero_field_chain([1.0, -0.5, 2.0], 1.2))    # dm/dτ = X m, τ in sweeps
```
"""
function glauber_X(m::ChainModel)
    am, ap = glauber_coefficients(m)
    return Tridiagonal(am[2:end], fill(-1.0, nsites(m)), ap[1:end-1])
end

"""
    glauber_B(m) -> Tridiagonal

One-step propagator of the magnetizations, `B = I + X/N` (`m(t+1) = B m(t)`).

# Example
```julia
B = glauber_B(zero_field_chain([1.0, -0.5, 2.0], 1.2))
B * fill(0.5, 4)                                          # m after one step
```
"""
function glauber_B(m::ChainModel)
    N = nsites(m)
    am, ap = glauber_coefficients(m)
    return Tridiagonal(am[2:end] ./ N, fill(1 - 1 / N, N), ap[1:end-1] ./ N)
end

# ============================================================================
# A2. Exact recurrences
# ============================================================================

"""
    exact_m(m, m0, ts) -> Matrix

Magnetizations `m(t) = B^t m0` at the (sorted) step counts `ts`, as an `N × length(ts)` matrix.

# Example
```julia
m = zero_field_chain(randn(15), 1.0)
exact_m(m, fill(0.8, 16), [0, 16, 160])                   # 16 × 3
```
"""
function exact_m(m::ChainModel, m0::AbstractVector, ts)
    _check_times(ts)
    B = glauber_B(m)
    out = zeros(nsites(m), length(ts))
    v = float.(collect(m0)); t = 0
    for (r, tr) in enumerate(ts)
        while t < tr
            v = B * v; t += 1
        end
        out[:, r] = v
    end
    return out
end

# One step of G (i ≠ j), O(N²): G + (X G + G Xᵀ)/N with the diagonal reset to 1.
function _G_step(am, ap, G, N)
    Gn = similar(G, Float64)
    @inbounds for j in 1:N, i in 1:N
        if i == j
            Gn[i, i] = 1.0
            continue
        end
        s = -2G[i, j]
        i > 1 && (s += am[i] * G[i-1, j])
        i < N && (s += ap[i] * G[i+1, j])
        j > 1 && (s += am[j] * G[i, j-1])
        j < N && (s += ap[j] * G[i, j+1])
        Gn[i, j] = G[i, j] + s / N
    end
    return Gn
end

"""
    exact_G_steps(m, G0, ts) -> Vector{Matrix}

Equal-time correlations `G_ij(t) = E[σᵢ(t) σⱼ(t)]` at the sorted step counts `ts`, from `G0`,
step by step (`O(N²)` per step; only the requested times are kept).

# Example
```julia
using LinearAlgebra
m = zero_field_chain(randn(15), 1.0)
Gs = exact_G_steps(m, Matrix(1.0I, 16, 16), [16, 160])    # from the uniform law
```
"""
function exact_G_steps(m::ChainModel, G0::AbstractMatrix, ts)
    _check_times(ts)
    am, ap = glauber_coefficients(m)
    N = nsites(m)
    size(G0) == (N, N) || throw(ArgumentError("G0 must be $N × $N"))
    G = Matrix{Float64}(G0); t = 0
    out = Matrix{Float64}[]
    for tr in ts
        while t < tr
            G = _G_step(am, ap, G, N); t += 1
        end
        push!(out, copy(G))
    end
    return out
end

"""
    exact_C(m, Gs, lags) -> Vector{Matrix}

Two-time correlations `C_ij(s + ℓ, s) = E[σᵢ(s+ℓ) σⱼ(s)] = (B^ℓ G(s))_ij` for the sorted
lags `ℓ ∈ lags`, given `Gs = G(s)`.

# Example
```julia
using LinearAlgebra
m = zero_field_chain(randn(15), 1.0)
G = only(exact_G_steps(m, Matrix(1.0I, 16, 16), [160]))
Cs = exact_C(m, G, [0, 10, 100])                          # C(160 + ℓ, 160)
```
"""
function exact_C(m::ChainModel, Gs::AbstractMatrix, lags)
    _check_times(lags)
    B = glauber_B(m)
    C = Matrix{Float64}(Gs); t = 0
    out = Matrix{Float64}[]
    for tr in lags
        while t < tr
            C = B * C; t += 1
        end
        push!(out, copy(C))
    end
    return out
end

"""
    exact_G_squaring(m, G0, kmax) -> Vector{Matrix}

`G(t)` at `t = 2^k`, `k = 0, …, kmax`. The recurrence is affine in the entries `i < j`,
`g(t+1) = T g(t) + c`, so the augmented matrix `[T c; 0 1]` is squared `kmax` times.
Cost `O(K³)` per squaring with `K = N(N-1)/2`: limited to `N ≤ 64`.

# Example
```julia
using LinearAlgebra
Gs = exact_G_squaring(zero_field_chain(randn(15), 1.0), Matrix(1.0I, 16, 16), 20)
Gs[end]                                                   # G(2^20)
```
"""
function exact_G_squaring(m::ChainModel, G0::AbstractMatrix, kmax::Integer)
    N = nsites(m)
    N <= 64 || throw(ArgumentError("exact_G_squaring is limited to N ≤ 64 (got N = $N): cost O(N⁶)"))
    size(G0) == (N, N) || throw(ArgumentError("G0 must be $N × $N"))
    am, ap = glauber_coefficients(m)
    pairs = [(i, j) for j in 1:N for i in 1:j-1]
    K = length(pairs)
    function toG(g)
        G = Matrix{Float64}(I, N, N)
        for (p, (i, j)) in enumerate(pairs)
            G[i, j] = G[j, i] = g[p]
        end
        return G
    end
    tog(G) = [G[i, j] for (i, j) in pairs]
    Φ(g) = tog(_G_step(am, ap, toG(g), N))

    c = Φ(zeros(K))
    M = zeros(K + 1, K + 1)
    e = zeros(K)
    for p in 1:K
        e[p] = 1.0
        M[1:K, p] = Φ(e) .- c
        e[p] = 0.0
    end
    M[1:K, K+1] = c
    M[K+1, K+1] = 1.0

    v = [tog(G0); 1.0]
    out = Matrix{Float64}[]
    for k in 0:kmax
        push!(out, toG((M*v)[1:K]))
        k < kmax && (M = M * M)
    end
    return out
end

# ============================================================================
# A3. Autocorrelation at any time (spectral)
# ============================================================================

# Independent blocks: a zero coupling (βJᵢ = 0) cuts the chain.
function _blocks(m::ChainModel)
    N = nsites(m)
    blocks = UnitRange{Int}[]
    start = 1
    for i in 1:N-1
        if iszero(m.β * m.J[i])
            push!(blocks, start:i)
            start = i + 1
        end
    end
    push!(blocks, start:N)
    return blocks
end

# For every block r: X_r = D Q diag(μ) Qᵀ D⁻¹, with D⁻¹ X D = SymTridiagonal(-1, e),
# eᵢ = sgn(Jᵢ) sqrt(a⁺ᵢ a⁻ᵢ₊₁) and log dᵢ₊₁ = log dᵢ + ½ (log|a⁻ᵢ₊₁| - log|a⁺ᵢ|).
#
# The eigenvalues μ must be accurate RELATIVELY: the slow mode has |μ| ~ e^{-2βJ}, far below
# the absolute accuracy eps·‖X‖ of a dense or tridiagonal eigensolver, and it is raised to
# powers t up to ~2^64. S = -D⁻¹XD = SymTridiagonal(1, -e) has the LDLᵀ factorization
#   S = L diag(p) Lᵀ,  pᵢ = (1 + cosh yᵢ) / (cosh yᵢ₋₁ + cosh yᵢ),  Lᵢ₊₁,ᵢ = -eᵢ/pᵢ,
# with yᵢ = 2βJᵢ (y₀ = y_N = 0; pᵢ₊₁ = 1 - eᵢ²/pᵢ by induction). Every pᵢ and eᵢ is a ratio of
# positive terms, so S = GᵀG with the upper bidiagonal G = diag(√p) Lᵀ known to full relative
# accuracy, and the singular values of G (LAPACK bdsqr, Demmel–Kahan) give μ = -σ² with high
# relative accuracy. Q are the right singular vectors of G.
function _spectral(m::ChainModel)
    _, lm, sp, lp = _coefficient_logs(m)
    N = nsites(m)
    y = [2m.β .* m.J; 0.0]                              # y[i] = 2βJᵢ, y[N] = 0
    return map(_blocks(m)) do r
        n = length(r)
        bonds = first(r):last(r)-1
        logd = zeros(n)
        for (q, i) in enumerate(bonds)
            logd[q+1] = logd[q] + (lm[i+1] - lp[i]) / 2
        end
        # log pivots: log(1 + cosh yᵢ) - log(cosh yᵢ₋₁ + cosh yᵢ), with y = 0 at the block ends
        yprev(i) = i == first(r) ? 0.0 : y[i-1]
        ycur(i)  = i == last(r)  ? 0.0 : y[i]
        logp = [_logcoshsum(0.0, ycur(i)) - _logcoshsum(yprev(i), ycur(i)) for i in r]
        if n == 1
            return (range = r, μ = [-exp(logp[1])], Q = ones(1, 1), logd = logd)
        end
        dg = exp.(logp ./ 2)                                            # √pᵢ
        eg = [-sp[i] * exp((lp[i] + lm[i+1]) / 2 - logp[q] / 2) for (q, i) in enumerate(bonds)]   # -eᵢ/√pᵢ
        σ, Vt, _, _ = LinearAlgebra.LAPACK.bdsqr!('U', dg, eg, Matrix{Float64}(I, n, n), zeros(0, n), zeros(n, 0))
        (range = r, μ = -σ .^ 2, Q = Matrix(transpose(Vt)), logd = logd)
    end
end

"""
    exact_autocorr(m, G0, ts) -> Matrix

`C_ii(t, 0) = (B^t G0)_ii` for every site and every `t ∈ ts`, as an `N × length(ts)` matrix,
from the spectral decomposition of `B` (`O(N²)` per block once, then `O(N²)` per time).
`G0 = I` is the quench from the uniform law, `G0 = equilibrium_G(m)` the stationary process.
Times may be huge (`Float64`, e.g. `2.0^64`); powers use `exp(t · log1p(μ/N))`. Integer times
up to `2^11 N` steps use [`exact_propagator`](@ref) instead (`O(N³)` per time), which stays
accurate when the couplings are very different.

# Example
```julia
m = zero_field_chain(randn(63), 2.0)
exact_autocorr(m, equilibrium_G(m), [0, 2^10, 2.0^40])    # stationary autocorrelations
```
"""
function exact_autocorr(m::ChainModel, G0::AbstractMatrix, ts)
    _require_h0(m, "exact_autocorr")
    N = nsites(m)
    size(G0) == (N, N) || throw(ArgumentError("G0 must be $N × $N"))
    all(>=(0), ts) || throw(ArgumentError("times must be ≥ 0"))
    out = zeros(N, length(ts))
    for blk in _spectral(m)
        rg, μ, Q, logd = blk.range, blk.μ, blk.Q, blk.logd
        n = length(rg)
        # R[p, q] = (d_p / d_q) G0[q, p] inside the block, in log space
        R = zeros(n, n)
        for q in 1:n, p in 1:n
            g = G0[rg[q], rg[p]]
            iszero(g) || (R[p, q] = sign(g) * exp(log(abs(g)) + logd[p] - logd[q]))
        end
        Wm = Q .* (R * Q)                  # Wm[p, a] = Q[p,a] Σ_q R[p,q] Q[q,a]
        lg = log1p.(max.(μ ./ N, -1.0))       # λ_S ≤ 2 exactly: clamp rounding below -1
        for (c, t) in enumerate(ts)
            _short_steps(t, N) && continue
            f = iszero(t) ? ones(n) : exp.(Float64(t) .* lg)
            out[rg, c] = Wm * f
        end
    end
    for (c, t) in enumerate(ts)
        _short_steps(t, N) && (out[:, c] = diag(exact_propagator(m, t) * G0))
    end
    return out
end

# e^{Mt} = D Q e^{tμ} Qᵀ D⁻¹ (spectral) has accurate slow modes, but at short times its entries
# come from cancellations between many modes, and d_p/d_q amplifies their absolute error when the
# couplings are very different (7e-12 for N = 4, J = [1, 5, 1], β = 1/0.35, t = 1/2; 3e-9 for
# N = 24, J = 1 + Exp(1)). Up to _PADE_SWEEPS sweeps, scaling and squaring of M itself (Padé, or
# the Cauchy sum of Padé exponentials for B^t) keeps the absolute error at ~eps·|t|.
const _PADE_SWEEPS = 2.0^11
_short_steps(t, N) = isinteger(t) && 0 <= t <= _PADE_SWEEPS * N

function _matpow(B::AbstractMatrix, t::Integer)
    t >= 0 || throw(ArgumentError("t must be ≥ 0"))
    R = Matrix{Float64}(I, size(B)...)
    P = Matrix{Float64}(B)
    while t > 0
        isodd(t) && (R = R * P)
        t >>= 1
        t > 0 && (P = P * P)
    end
    return R
end

"""
    exact_autocorr_dense(m, G0, ts) -> Matrix

Same as [`exact_autocorr`](@ref) with `B^t` by repeated squaring of the dense `B`
(cross-check; integer `t`, `N ≤ 1000`).

# Example
```julia
using LinearAlgebra
m = zero_field_chain(randn(15), 1.0); G0 = Matrix(1.0I, 16, 16)
exact_autocorr_dense(m, G0, [0, 10, 100]) ≈ exact_autocorr(m, G0, [0, 10, 100])
```
"""
function exact_autocorr_dense(m::ChainModel, G0::AbstractMatrix, ts)
    N = nsites(m)
    N <= 1000 || throw(ArgumentError("exact_autocorr_dense is limited to N ≤ 1000"))
    B = Matrix(glauber_B(m))
    return reduce(hcat, [diag(_matpow(B, t) * G0) for t in ts])
end

"""
    exact_propagator(m, t) -> Matrix

The full matrix `B^t` (`h = 0`): `(B^t)_ij = E[σᵢ(t) σⱼ(0)]` from the uniform law, and
`B^t * equilibrium_G(m)` gives the same from `π`. Integer `t` up to `2^11 N` steps: Cauchy
sum `B^t = Σⱼ wⱼ e^{M zⱼ/N}` of Padé exponentials (absolute accuracy ~eps·t/N, also for very
different couplings); larger `t`: spectral, like [`exact_autocorr`](@ref), so `t` may be huge
(`Float64`, e.g. `2.0^64`). Entries between independent blocks are 0. For strongly disordered
chains the spectral entries far from the diagonal keep an absolute error up to ~2e-11 (measured
with N = 24, J = 1 + Exp(1), β = 1/0.35, from the tails of localized slow modes).

# Example
```julia
m = zero_field_chain(randn(31), 1.5)
Bt = exact_propagator(m, 2^30)
Bt * equilibrium_G(m)                                     # E[σᵢ(t)σⱼ(0)] in equilibrium
```
"""
function exact_propagator(m::ChainModel, t::Real)
    _require_h0(m, "exact_propagator")
    t >= 0 || throw(ArgumentError("t must be ≥ 0, got $t"))
    N = nsites(m)
    iszero(t) && return Matrix{Float64}(I, N, N)
    if _short_steps(t, N)
        z, w = _cauchy_nodes(Int(t))
        return real(sum(wj .* _expM(m, zj / N)[2:end, 2:end] for (zj, wj) in zip(z, w)))
    end
    out = zeros(N, N)
    for blk in _spectral(m)
        rg, μ, Q, logd = blk.range, blk.μ, blk.Q, blk.logd
        f = exp.(Float64(t) .* log1p.(max.(μ ./ N, -1.0)))
        M = Q * Diagonal(f) * Q'                      # D⁻¹ B^t D on the block
        # (B^t)[p, q] = (d_p / d_q) M[p, q], in log space (d spans many orders of magnitude)
        for q in eachindex(rg), p in eachindex(rg)
            v = M[p, q]
            iszero(v) || (out[rg[p], rg[q]] = sign(v) * exp(log(abs(v)) + logd[p] - logd[q]))
        end
    end
    return out
end

"""
    slow_rate(m) -> Float64

Rate of the slowest mode of `B`, `-N log1p(μ_max/N)`, in sweeps⁻¹ (`h = 0`).

# Example
```julia
slow_rate(zero_field_chain([1.0, 3.0, 1.0], 2.0))          # per sweep
```
"""
function slow_rate(m::ChainModel)
    _require_h0(m, "slow_rate")
    μmax = maximum(maximum(b.μ) for b in _spectral(m))
    return -nsites(m) * log1p(μmax / nsites(m))
end

# ============================================================================
# A4. Equilibrium
# ============================================================================

"""
    equilibrium_G(m) -> Matrix

`G^eq_ij = Π_{k=i}^{j-1} tanh(β J_k)` (`h = 0`).

# Example
```julia
G = equilibrium_G(zero_field_chain([1.0, -0.5, 2.0], 1.2))
```
"""
function equilibrium_G(m::ChainModel)
    _require_h0(m, "equilibrium_G")
    N = nsites(m)
    t = tanh.(m.β .* m.J)
    G = Matrix{Float64}(I, N, N)
    for i in 1:N
        p = 1.0
        for j in i+1:N
            p *= t[j-1]
            G[i, j] = G[j, i] = p
        end
    end
    return G
end

"""
    equilibrium_rho(m) -> Float64

Equilibrium density of unsatisfied bonds, `mean((1 - tanh(β|Jᵢ|))/2)` (`h = 0`).

# Example
```julia
equilibrium_rho(zero_field_chain(ones(99), 1.0))
```
"""
function equilibrium_rho(m::ChainModel)
    _require_h0(m, "equilibrium_rho")
    return sum((1 .- tanh.(m.β .* abs.(m.J))) ./ 2) / length(m.J)
end

# ============================================================================
# A5. Homogeneous infinite chain, continuum time (η = tanh βJ, γ = tanh 2βJ)
# ============================================================================

_ix(n, x) = besselix(abs(n), x)                    # e^{-x} I_n(x), x ≥ 0

function _check_pure(β, J, τs...)
    (β >= 0 && J > 0) || throw(ArgumentError("needs β ≥ 0 and J > 0"))
    all(>=(0), τs) || throw(ArgumentError("times must be ≥ 0"))
    return nothing
end

# Σ_{k∈Z} η^{|k|} e^{-x} I_k(x)
function _sum_eta_bessel(η, x)
    s = _ix(0, x)
    k = 1
    while true
        term = 2 * η^k * _ix(k, x)
        s += term
        abs(term) <= 1e-17 * abs(s) && break
        k += 1
    end
    return s
end

"""
    pure_autocorr_quench(τ; β, J, βi = 0.0)

`A(τ, 0) = e^{-τ} Σ_k ηᵢ^{|k|} I_k(γτ)`, `ηᵢ = tanh(βᵢ J)`: quench from equilibrium at `βᵢ`
(`βᵢ = 0`: uniform start, `e^{-τ} I₀(γτ)`).

# Example
```julia
pure_autocorr_quench(10.0; β = 1.0, J = 1.0)               # from the uniform law
```
"""
function pure_autocorr_quench(τ; β, J, βi = 0.0)
    _check_pure(β, J, τ)
    γ = tanh(2β * J)
    return exp(-(1 - γ) * τ) * _sum_eta_bessel(tanh(βi * J), γ * τ)
end

"""
    pure_autocorr_equilibrium(τ; β, J)

Stationary autocorrelation `A_eq(τ) = e^{-τ} Σ_k η^{|k|} I_k(γτ)`.

# Example
```julia
[pure_autocorr_equilibrium(τ; β = 1.0, J = 1.0) for τ in (0.0, 1.0, 10.0)]
```
"""
pure_autocorr_equilibrium(τ; β, J) = pure_autocorr_quench(τ; β, J, βi = β)

# G_r(τ) for r = 0..rmax after a quench from the uniform law:
#   G_r = η^r - e^{-2τ} Σ_{k≥1} η^k [I_{r-k}(2γτ) - I_{r+k}(2γτ)]
function _G_all(rmax, τ, β, J)
    η = tanh(β * J); γ = tanh(2β * J)
    x = 2γ * τ
    pref = exp(-2 * (1 - γ) * τ)
    kmax = rmax + ceil(Int, 30 * sqrt(x) + 100)
    if η < 1                                         # η^k below 1e-18 adds nothing
        kmax = min(kmax, max(rmax + 1, ceil(Int, log(1e-18) / log(η))))
    end
    Ix = [_ix(n, x) for n in 0:rmax+kmax]            # Ix[n+1] = e^{-x} I_n(x)
    ηk = [η^k for k in 1:kmax]
    G = ones(rmax + 1)
    for r in 1:rmax
        s = 0.0
        for k in 1:kmax
            s += ηk[k] * (Ix[abs(r - k)+1] - Ix[r+k+1])
        end
        G[r+1] = η^r - pref * s
    end
    return G
end

"""
    pure_G_quench(r, τ; β, J)

`G_r(τ) = η^r - e^{-2τ} Σ_{k≥1} η^k [I_{r-k}(2γτ) - I_{r+k}(2γτ)]` after a quench from the
uniform law (`G₀ = 1`).

# Example
```julia
pure_G_quench(3, 50.0; β = 1.0, J = 1.0)
```
"""
function pure_G_quench(r::Integer, τ; β, J)
    _check_pure(β, J, τ)
    r >= 0 || throw(ArgumentError("r must be ≥ 0"))
    return _G_all(r, τ, β, J)[r+1]
end

"""
    pure_rho_quench(τ; β, J)

Wall density after a quench from the uniform law, `ρ(τ) = (1 - G₁(τ))/2`.

# Example
```julia
pure_rho_quench(100.0; β = 2.0, J = 1.0)
```
"""
pure_rho_quench(τ; β, J) = (1 - pure_G_quench(1, τ; β, J)) / 2

"""
    pure_autocorr_aging(τ_s, τ; β, J)

`A(τ_s + τ, τ_s) = e^{-τ} Σ_{k∈Z} G_{|k|}(τ_s) I_k(γτ)` after a quench from the uniform law.
Cost grows like `sqrt(τ) · sqrt(τ + τ_s)`.

# Example
```julia
pure_autocorr_aging(100.0, 10.0; β = 1.0, J = 1.0)        # A(110, 100)
```
"""
function pure_autocorr_aging(τ_s, τ; β, J)
    _check_pure(β, J, τ_s, τ)
    γ = tanh(2β * J)
    x = γ * τ
    kmax = ceil(Int, 30 * sqrt(x) + 100)
    G = _G_all(kmax, τ_s, β, J)
    s = G[1] * _ix(0, x)
    for k in 1:kmax
        s += 2 * G[k+1] * _ix(k, x)
    end
    return exp(-(1 - γ) * τ) * s
end

# ============================================================================
# A6. Dense enumeration (N ≤ 12, any h)
# ============================================================================

_check_dense(N) = N <= 12 || throw(ArgumentError("dense enumeration is limited to N ≤ 12 (got $N)"))

"""
    dense_spins(N) -> Matrix{Int}

`S[a, i] = σᵢ` of configuration `a` (site 1 runs fastest, as `all_configs`).

# Example
```julia
S = dense_spins(3)                                        # 8 × 3, entries ±1
```
"""
function dense_spins(N::Integer)
    _check_dense(N)
    return [((a - 1) >> (i - 1)) & 1 == 1 ? 1 : -1 for a in 1:2^N, i in 1:N]
end

"""
    dense_W(m) -> Matrix

Sequential heat-bath Glauber matrix (`2^N × 2^N`, rows sum to 1) from the definition: pick a
site uniformly, set it to `+1` with probability `(1 + tanh(β hᵢ))/2`, with the local field
`hᵢ = Jᵢ₋₁σᵢ₋₁ + Jᵢσᵢ₊₁ + hᵢ`.

# Example
```julia
W = dense_W(zero_field_chain([1.0, -0.5], 1.2))            # 8 × 8, rows sum to 1
```
"""
function dense_W(m::ChainModel)
    N = nsites(m); _check_dense(N)
    S = dense_spins(N)
    W = zeros(2^N, 2^N)
    for a in 1:2^N, i in 1:N
        hloc = m.h[i] + (i > 1 ? m.J[i-1] * S[a, i-1] : 0.0) + (i < N ? m.J[i] * S[a, i+1] : 0.0)
        pup = (1 + tanh(m.β * hloc)) / 2
        pstay = S[a, i] == 1 ? pup : 1 - pup
        b = ((a - 1) ⊻ (1 << (i - 1))) + 1
        W[a, a] += pstay / N
        W[a, b] += (1 - pstay) / N
    end
    return W
end

"""
    dense_power(W, k) -> Matrix

`W^(2^k)` by `k` squarings.

# Example
```julia
W = dense_W(zero_field_chain([1.0, -0.5], 1.2))
dense_power(W, 10)                                        # W^1024
```
"""
function dense_power(W::AbstractMatrix, k::Integer)
    P = Matrix{Float64}(W)
    for _ in 1:k
        P = P * P
    end
    return P
end

"""
    dense_pi(m) -> Vector

Normalized Boltzmann distribution `exp(-βH)/Z` over the configurations.

# Example
```julia
dense_pi(zero_field_chain([1.0, -0.5], 1.2))
```
"""
function dense_pi(m::ChainModel)
    N = nsites(m); S = dense_spins(N)
    E = [-sum(m.J[i] * S[a, i] * S[a, i+1] for i in 1:N-1) - sum(m.h[i] * S[a, i] for i in 1:N) for a in 1:2^N]
    w = exp.(-m.β .* (E .- minimum(E)))
    return w ./ sum(w)
end

"""
    dense_product_law(p) -> Vector

Product law with `P(σᵢ = +1) = p[i]`.

# Example
```julia
dense_product_law([0.5, 0.9, 0.1])
```
"""
function dense_product_law(p::AbstractVector)
    N = length(p); S = dense_spins(N)
    return [prod(S[a, i] == 1 ? p[i] : 1 - p[i] for i in 1:N) for a in 1:2^N]
end

"""
    dense_magnetization(P) -> Vector

Magnetizations `⟨σᵢ⟩` of the law `P` (a vector over the `2^N` configurations).

# Example
```julia
dense_magnetization(dense_product_law([0.5, 0.9, 0.1]))   # [0.0, 0.8, -0.8]
```
"""
dense_magnetization(P::AbstractVector) = dense_spins(round(Int, log2(length(P))))' * P

"""
    dense_G(P) -> Matrix

Equal-time correlations `G_ij = ⟨σᵢσⱼ⟩` of the law `P`.

# Example
```julia
dense_G(dense_pi(zero_field_chain([1.0, -0.5], 1.2)))
```
"""
function dense_G(P::AbstractVector)
    S = dense_spins(round(Int, log2(length(P))))
    return S' * (P .* S)
end

"""
    dense_C(P0, Wt) -> Matrix

Two-time correlations `C[i, j] = E[σᵢ(t) σⱼ(0)]` for the initial law `P0` and the t-step
matrix `Wt` (`diag` gives the autocorrelations `C_ii(t, 0)`).

# Example
```julia
m = zero_field_chain([1.0, -0.5], 1.2)
dense_C(dense_pi(m), dense_power(dense_W(m), 5))          # equilibrium, t = 32 steps
```
"""
function dense_C(P0::AbstractVector, Wt::AbstractMatrix)
    S = dense_spins(round(Int, log2(length(P0))))
    return Matrix(((P0 .* S)' * Wt * S)')
end

include("laws.jl")
include("pfaffian.jl")
include("domains.jl")
include("two_times.jl")
include("spectrum.jl")
include("extremal.jl")

end # module
