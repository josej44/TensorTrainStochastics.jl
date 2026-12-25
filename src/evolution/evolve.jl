# Time evolution of a distribution under a transition operator: B_{t+1}(σ') = Σ_σ B_t(σ) A(σ, σ').

"""
    distribution_b_tt(A, P0, t, bond, swapfun=identity, save=true; verbose=false)

Evolve the product initial distribution `P0` for `t` steps of the transition operator
`A` (4-index cores `[left, right, σ, σ_next]`). After every step the distribution is
compressed to bond dimension `bond`, passed through `swapfun` (e.g. [`ConstantSwap`](@ref),
[`EnergySwap`](@ref)), compressed again and normalized (`normalize!`).

# Arguments
- `A::TensorTrain`: transition operator.
- `P0::Vector{Vector{Float64}}`: one probability vector per site.
- `t::Int`: number of steps.
- `bond::Int`: maximum bond dimension.
- `swapfun`: function `B -> B'` applied after every step (default `identity`).
- `save::Bool`: return all distributions (`t + 1` of them, including `P0`) or only the last.

# Keywords
- `verbose::Bool`: show a progress bar.

# Example
```julia
m = ChainModel(ones(5), zeros(6), 1.0)
A = build_transition_tensortrain(m; update_rule = :sequential, bond = 8)
Bt = distribution_b_tt(A, random_P0(6), 200, 8)
```
"""
function distribution_b_tt(
    A::TensorTrain,
    P0::Vector{Vector{Float64}},
    t::Int,
    bond::Int,
    swapfun = identity,
    save::Bool = true;
    verbose::Bool = false
    )

    B = _product_tt(P0)
    lista_B_T = save ? [B] : nothing

    progress = Progress(t; enabled = verbose)
    for _ in 1:t
        # Time evolution
        B = map(zip(A.tensors, B.tensors)) do (A_i, B_i)
            @tullio new_[m1, m2, n1, n2, σ_next] := A_i[m1, n1, σ, σ_next] * B_i[m2, n2, σ]
            @cast _[(m1, m2), (n1, n2), σ_next] := new_[m1, m2, n1, n2, σ_next]
        end |> TensorTrain

        normalize_eachmatrix!(B)
        compress!(B; svd_trunc = TruncBond(bond))

        B = swapfun(B)

        normalize_eachmatrix!(B)
        compress!(B; svd_trunc = TruncBond(bond))
        normalize!(B)

        save && push!(lista_B_T, B)
        next!(progress)
    end

    return save ? lista_B_T : B
end

"""
    distribution_b_tt_exp(A, P0, t, bond, swapfun=identity, save=true; verbose=false)

Like [`distribution_b_tt`](@ref), but the operator is squared after every step
(`A ← A²`, compressed to `bond`). The `k`-th saved distribution has therefore evolved
for `2^k - 1` steps of the original `A` (0, 1, 3, 7, …), which reaches long times quickly.

# Example
```julia
Bt = distribution_b_tt_exp(A, random_P0(6), 10, 8)   # last one: 1023 steps
```
"""
function distribution_b_tt_exp(
    A::TensorTrain,
    P0::Vector{Vector{Float64}},
    t::Int,
    bond::Int,
    swapfun = identity,
    save::Bool = true;
    verbose::Bool = false
    )

    B = _product_tt(P0)
    lista_B_T = save ? [B] : nothing

    progress = Progress(t; enabled = verbose)
    for _ in 1:t
        # Time evolution
        B = map(zip(A.tensors, B.tensors)) do (A_i, B_i)
            @tullio new_[m1, m2, n1, n2, σ_next] := A_i[m1, n1, σ, σ_next] * B_i[m2, n2, σ]
            @cast _[(m1, m2), (n1, n2), σ_next] := new_[m1, m2, n1, n2, σ_next]
        end |> TensorTrain

        normalize_eachmatrix!(B)
        compress!(B; svd_trunc = TruncBond(bond))

        B = swapfun(B)

        A = compose_transitions(A, A)
        compress!(A; svd_trunc = TruncBond(bond))

        normalize_eachmatrix!(B)
        compress!(B; svd_trunc = TruncBond(bond))
        normalize!(B)

        save && push!(lista_B_T, B)
        next!(progress)
    end

    return save ? lista_B_T : B
end

# ---------------------------------------------------------------------------
# Repeated squaring of a transition operator, A_{2^k} ≈ W^(2^k)
# ---------------------------------------------------------------------------

# SVD truncation used by `squaring_sequence`: keeps at most `maxbond` singular values
# (0 = no cap) and only those above `tol · λ₁` (if `tol > 0`), and accumulates the relative
# discarded weight Σ_discarded λ² / Σ λ² of every cut it is applied to.
mutable struct _RecordingTrunc <: TensorTrains.SVDTrunc
    maxbond::Int
    tol::Float64
    discarded2::Float64
end

function (t::_RecordingTrunc)(M::AbstractMatrix)
    U, λ, V = svd(M)
    n = length(λ)
    r = n
    if t.tol > 0 && n > 0 && λ[1] > 0
        r = count(>(t.tol * λ[1]), λ)
    end
    t.maxbond > 0 && (r = min(r, t.maxbond))
    r = clamp(r, min(1, n), n)
    total = sum(abs2, λ; init = 0.0)
    total > 0 && (t.discarded2 += sum(abs2, @view(λ[r+1:end]); init = 0.0) / total)
    return U[:, 1:r], λ[1:r], V[:, 1:r]
end

# Exact right-orthogonalization of a 4-index TT, for the non-truncating sweep of a compression.
# Same result as TensorTrains' `orthogonalize_right!` with `TruncThresh(0.0)` (what `compress!`
# runs first), but with an LQ factorization instead of an SVD and the factor absorbed into the
# next core by one BLAS product: on the b² × 4b² cores of a squared operator that `@tullio`
# contraction (b⁶ per site, plain loops) dominated the whole compression.
function _orthogonalize_right_lq!(A::TensorTrain{F,4}) where F
    c = Logarithmic(one(F))
    for t in length(A):-1:2
        C = A[t]
        l, r, q1, q2 = size(C)
        Fq = qr(transpose(reshape(C, l, r * q1 * q2)))       # Mᵀ = Q R  ⇒  M = Rᵀ Qᵀ
        Q = Matrix(Fq.Q)                                      # (r q1 q2) × k, orthonormal columns
        k = size(Q, 2)
        A[t] = reshape(Matrix(transpose(Q)), k, r, q1, q2)
        P = A[t-1]
        a, _, p1, p2 = size(P)
        X = reshape(permutedims(P, (1, 3, 4, 2)), a * p1 * p2, l) * transpose(Fq.R)   # absorb L = Rᵀ
        D = permutedims(reshape(X, a, p1, p2, k), (1, 4, 2, 3))
        s = maximum(abs, D)
        if isfinite(s) && !iszero(s)
            D ./= s
            c *= s
        end
        A[t-1] = D
    end
    A.z /= c
    return A
end

# `compress!(A; svd_trunc = trunc)`, with the exact right sweep done by `_orthogonalize_right_lq!`.
function _compress_lq!(A::TensorTrain{F,4}, trunc::TensorTrains.SVDTrunc) where F
    _orthogonalize_right_lq!(A)
    orthogonalize_left!(A; svd_trunc = trunc)
    return A
end

_max_bond(A) = length(A) == 1 ? 1 : maximum(size(A[k], 2) for k in 1:length(A)-1)

"""
    squaring_sequence(A, K; bond_A, tol=nothing, renormalize=true, row_correction=false,
                      stationary=nothing, on_step=nothing, keep=(on_step === nothing))
        -> (operators, maxbond, discarded, logmass)

Operators `A_{2^k} ≈ W^(2^k)`, `k = 0, …, K`, for the one-step transition operator `A = W`
(4-index cores `[left, right, σ, σ_next]`): `A_{2^0} = A` and
`A_{2^(k+1)} = compose_transitions(A_{2^k}, A_{2^k})` compressed. The `k`-th operator
evolves for exactly `t = 2^k` steps (unlike [`distribution_b_tt_exp`](@ref), whose `k`-th
distribution has evolved for `2^k - 1`).

Each compression keeps at most `bond_A` singular values per cut (`bond_A = 0`: no cap) and,
if `tol` is given, only those above `tol` times the largest one. With `bond_A = 0` a `tol`
is required (e.g. `1e-14` to drop only numerical zeros), since the bond would otherwise
square at every step. Generalizes [`multi_step_transition_tt`](@ref), which returns only
the last operator.

**Renormalization.** Repeated squaring of a stochastic matrix is unstable in its leading
mode: once `W^t ≈ 1 πᵀ`, a relative mass error `ε` becomes `2ε` at the next squaring, so
rounding alone grows like `2^k · eps` (`~1e-9` at `k = 20`, `~1e3` at `k = 64`). With
`renormalize = true` every `A_{2^k}` (k ≥ 1) is rescaled by a scalar so that its total mass
`Σ_{x,y} A(x, y)` is `Q^N`, the mass of a stochastic matrix, which removes that drift.
`logmass` records the mass before that rescaling.

**Row correction.** With `row_correction = true` and the stationary law `stationary = π`
(a 3-index tensor train, e.g. `boltzmann_tt(m)`; it is normalized internally), after every
compression `A ← A + (1 - f(x)) π(y)` with `f(x) = Σ_y A(x, y)`, so that every row sums to 1
(the stationarity error becomes `πA - π + (Σₓ π(x)(1 - f(x))) π`). The correction raises the
bond from `b` to `3b + 2`, so the result is compressed again (same `bond_A` and `tol`): the
rows then sum to 1 up to that second, much smaller, compression. The correction does not
respect detailed balance unless `f` is constant.

# Keywords
- `bond_A::Integer`: maximum bond of every `A_{2^k}`.
- `tol`: relative singular-value threshold (`nothing`: bond cap only).
- `renormalize::Bool`: rescale every squared operator to total mass `Q^N` (see above).
- `row_correction::Bool`: add the row correction after every compression (needs `stationary`).
- `stationary`: the law `π` used by the row correction.
- `on_step`: function `(k, A_k) -> nothing` called for every `k` (including `k = 0`), to
  compute observables without storing all the operators.
- `keep::Bool`: store the operators (default: only when no `on_step` is given).

# Returns
A NamedTuple with
- `operators`: `[A_{2^0}, …, A_{2^K}]` (empty if `keep = false`);
- `maxbond[k+1]`: maximum bond of `A_{2^k}`;
- `discarded[k+1]`: relative discarded weight of the compression that produced `A_{2^k}`
  from the square, `sqrt(Σ_cuts Σ_discarded λ² / Σ λ²)`, an estimate of
  `‖A_{2^k} - A_{2^(k-1)}²‖ / ‖A_{2^(k-1)}²‖` (`0` for `k = 0`; the recompression after a
  row correction is not included);
- `logmass[k+1]`: `log(Σ_{x,y} A_{2^k}(x, y) / Q^N)` after compression (and row correction)
  but before the rescaling to mass `Q^N`: the mass drift that `renormalize` removes at step `k`.

# Example
```julia
W = build_transition_tensortrain(m; update_rule = :sequential, bond = 64)
seq = squaring_sequence(W, 20; bond_A = 24)
seq.operators[end]          # ≈ W^(2^20)
seq = squaring_sequence(W, 20; bond_A = 24, row_correction = true, stationary = boltzmann_tt(m))
```
"""
function squaring_sequence(A::TensorTrain{F,4}, K::Integer; bond_A::Integer, tol = nothing,
                           renormalize::Bool = true, row_correction::Bool = false,
                           stationary = nothing, on_step = nothing,
                           keep::Bool = (on_step === nothing)) where F
    K >= 0 || throw(ArgumentError("K must be ≥ 0, got $K"))
    bond_A >= 0 || throw(ArgumentError("bond_A must be ≥ 0, got $bond_A"))
    tol === nothing || tol >= 0 || throw(ArgumentError("tol must be ≥ 0, got $tol"))
    bond_A == 0 && tol === nothing &&
        throw(ArgumentError("bond_A = 0 (no cap) needs a tol, e.g. tol = 1e-14; otherwise the bond squares at every step"))
    N = length(A)
    Q = size(A[1], 3)
    πs = nothing
    if row_correction
        stationary isa TensorTrain || throw(ArgumentError("row_correction = true needs the stationary law as a 3-index tensor train, e.g. stationary = boltzmann_tt(m)"))
        (length(stationary) == N && size(stationary[1], 3) == Q && ndims(stationary[1]) == 3) ||
            throw(ArgumentError("stationary must be a 3-index tensor train with $N sites and Q = $Q"))
        πs = deepcopy(stationary); normalize!(πs)
    end
    thr = tol === nothing ? 0.0 : Float64(tol)
    logQN = N * log(float(Q))

    Ak = deepcopy(A)
    operators = typeof(Ak)[]
    maxbond = Int[]
    discarded = Float64[]
    logmass = Float64[]
    function record(k, Ak, d, lm)
        push!(maxbond, _max_bond(Ak))
        push!(discarded, d)
        push!(logmass, lm)
        keep && push!(operators, Ak)
        on_step === nothing || on_step(k, Ak)
        return nothing
    end
    _logmass(B) = log(abs(normalization(B))) - logQN

    record(0, Ak, 0.0, _logmass(Ak))
    for k in 1:K
        Ak = compose_transitions(Ak, Ak)
        normalize_eachmatrix!(Ak)
        trunc = _RecordingTrunc(bond_A, thr, 0.0)
        _compress_lq!(Ak, trunc)
        if row_correction                               # rows sum to 1, then back to bond_A
            Ak = _row_correct(Ak, πs)
            normalize_eachmatrix!(Ak)
            _compress_lq!(Ak, _RecordingTrunc(bond_A, thr, 0.0))
        end
        lm = _logmass(Ak)
        if renormalize                                  # total mass Q^N, as for a stochastic matrix
            normalize!(Ak)
            multiply_by_constant!(Ak, float(Q)^N)
        end
        record(k, Ak, sqrt(trunc.discarded2), lm)
    end
    return (operators = operators, maxbond = maxbond, discarded = discarded, logmass = logmass)
end

# A + (1 - f(x)) π(y), f(x) = Σ_y A(x, y): every row of the result sums to 1 (π normalized).
function _row_correct(A::TensorTrain{F,4}, π::TensorTrain{G,3}) where {F,G}
    f = input_marginal(A)
    return A + _outer_operator(identity_tensor_train(f) - f, π)
end
