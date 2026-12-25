# ============================================================================
# B5. Spectrum and activity
# ============================================================================
#
# With -κ_k the eigenvalues of M = glauber_X, the 2^N eigenvalues of W are 1 - (1/N) Σ_{k∈A} κ_k
# over the subsets A (free fermions); subsets of odd size belong to the sector odd under a global
# spin flip. Σ_k κ_k = N, so every eigenvalue lies in [0, 1].

"""
    relaxation_rates(model) -> Vector{Float64}

The `N` rates `κ₁ ≤ κ₂ ≤ … ≤ κ_N` (`-κ_k` are the eigenvalues of `glauber_X(model)`, `h = 0`),
with full relative accuracy also for the slow ones (`κ₁ ~ e^{-2βJ}`). The `2^N` eigenvalues of
the sequential matrix `W` are `1 - (1/N) Σ_{k∈A} κ_k` over the subsets `A` of `1:N`; those of the
continuous generator `N(W - 1)` are `-Σ_{k∈A} κ_k` (per sweep).

# Example
```julia
κ = relaxation_rates(zero_field_chain([1.0, 0.5, 2.0], 1.5))
```
"""
function relaxation_rates(model::ChainModel)
    _require_h0(model, "relaxation_rates")
    return sort!(reduce(vcat, [-b.μ for b in _spectral(model)]))
end

"""
    relaxation_time(model; time=:discrete, parity=:odd) -> Float64

Relaxation time of the slowest mode of the sector `parity` under a global spin flip:
`:odd` (e.g. magnetizations) has rate `κ₁`, `:even` (correlations, energy, walls) `κ₁ + κ₂`,
with `κ` from [`relaxation_rates`](@ref). With `time = :discrete`, in steps:
`-1/log(1 - κ/N)`; with `time = :continuous`, in sweeps: `1/κ`.

# Example
```julia
m = zero_field_chain([1.0, 0.3, 2.0], 2.0)
relaxation_time(m), relaxation_time(m; parity = :even)    # in steps
```
"""
function relaxation_time(model::ChainModel; time::Symbol = :discrete, parity::Symbol = :odd)
    κ = relaxation_rates(model)
    r = parity == :odd ? κ[1] : parity == :even ? κ[1] + κ[2] :
        throw(ArgumentError("parity must be :odd or :even, got :$parity"))
    time == :continuous && return 1 / r
    time == :discrete || throw(ArgumentError("time must be :discrete or :continuous, got :$time"))
    return -1 / log1p(-min(r / nsites(model), 1.0))
end

"""
    activity_scgf(model, s; time=:discrete) -> Float64

Scaled cumulant generating function of the activity (number of spin flips `K`) of the
sequential dynamics (`h = 0`): with a factor `e^{-s}` per flip the largest eigenvalue of the
tilted `W` is `1 + θ(s)/N`, with `θ(s) = -N/2 + Σ` (singular values of the `N × N` matrix `K`)
```
K_ii = e^{-s} A_i,   K_{i,i+1} = (a⁺_i + a⁻_{i+1})/2,   K_{i-1,i+1} = -e^{-s} B_i  (1 < i < N)
A_i, B_i = ¼ [sech β(J_{i-1}+J_i) ± sech β(J_{i-1}-J_i)],   J_0 = J_N = 0.
```
Returns `log(1 + θ(s)/N) = lim (1/n) log E e^{-s K_n}` per step with `time = :discrete`, and
`θ(s)`, the same per sweep for the continuous dynamics, with `time = :continuous`. `θ(0) = 0`.

# Example
```julia
m = zero_field_chain(randn(31), 1.0)
ψ = [activity_scgf(m, s) for s in -1:0.1:1]
```
"""
function activity_scgf(model::ChainModel, s::Real; time::Symbol = :discrete)
    _require_h0(model, "activity_scgf")
    time in (:discrete, :continuous) || throw(ArgumentError("time must be :discrete or :continuous, got :$time"))
    N = nsites(model); β = model.β
    am, ap = glauber_coefficients(model)
    Jl = [0.0; model.J]; Jr = [model.J; 0.0]
    sech_(x) = (a = abs(x); 2exp(-a) / (1 + exp(-2a)))
    A = [(sech_(β * (Jl[i] + Jr[i])) + sech_(β * (Jl[i] - Jr[i]))) / 4 for i in 1:N]
    B = [(sech_(β * (Jl[i] + Jr[i])) - sech_(β * (Jl[i] - Jr[i]))) / 4 for i in 1:N]
    es = exp(-s)
    K = zeros(N, N)
    for i in 1:N
        K[i, i] = es * A[i]
        i < N && (K[i, i+1] = (ap[i] + am[i+1]) / 2)
        1 < i < N && (K[i-1, i+1] = -es * B[i])
    end
    θ = -N / 2 + sum(svdvals(K))
    return time == :continuous ? θ : log1p(θ / N)
end
