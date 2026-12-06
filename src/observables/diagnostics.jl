# Stable norms and controls of an approximate t-step operator A ≈ W^t (e.g. A_{2^k} from
# squaring_sequence), against the Boltzmann law π of the chain. A transition operator is
# treated as a tensor train with a composite local index, so the norms serve both.

"""
    tt_norm(T) -> Float64

Exact L2 (Frobenius) norm `sqrt(Σₓ T(x)²)` of a tensor train with any number of physical
indices per site (3-index distributions or 4-index operators), `z` included. Computed by an
untruncated orthogonalization sweep and the norm of the last core.

Use it, and not `sqrt(dot(T, T))` (TensorTrains' `norm`), for small differences such as
`tt_norm(T1 - T2)`: the scalar-product route cancels and cannot resolve relative
differences below about `1e-8`, the sweep can. `T1 - T2` (TensorTrains' `-`) stacks the
cores in blocks and handles different `z`.

# Example
```julia
tt_norm(A1 - A2) / tt_norm(A1)
```
"""
tt_norm(T::TensorTrain) = _norm_l2(T)

# Operator S(x, y) = L(x) A(x, y) R(y) for diagonal weights L, R given as 3-index TTs.
function _diagonal_sandwich(L::TensorTrain{F,3}, A::TensorTrain{G,4}, R::TensorTrain{H,3}) where {F,G,H}
    cores = map(zip(L.tensors, A.tensors, R.tensors)) do (l, a, r)
        @tullio s[i, j, k, i2, j2, k2, x, y] := l[i, i2, x] * a[j, j2, x, y] * r[k, k2, y]
        reshape(s, size(l, 1) * size(a, 1) * size(r, 1), size(l, 2) * size(a, 2) * size(r, 2), size(a, 3), size(a, 4))
    end
    return TensorTrain(cores; z = L.z * A.z * R.z)
end

# Operator P(x) Q(y) from two 3-index TTs.
function _outer_operator(P::TensorTrain{F,3}, Q::TensorTrain{G,3}) where {F,G}
    cores = map(zip(P.tensors, Q.tensors)) do (p, q)
        @tullio s[i, k, i2, k2, x, y] := p[i, i2, x] * q[k, k2, y]
        reshape(s, size(p, 1) * size(q, 1), size(p, 2) * size(q, 2), size(p, 3), size(q, 3))
    end
    return TensorTrain(cores; z = P.z * Q.z)
end

# Sᵀ(x, y) = S(y, x): exchange the two physical indices of every core.
_transpose_operator(S::TensorTrain{F,4}) where F = TensorTrain([permutedims(c, (1, 2, 4, 3)) for c in S.tensors]; z = S.z)

"""
    transition_diagnostics(A, m::ChainModel) -> NamedTuple

Controls of an approximate t-step operator `A ≈ W^t` of a chain dynamics that is reversible
with respect to the Boltzmann law `π ∝ exp(-βH)` of `m` (Glauber or Metropolis, `Q = 2`).
Each is `0` for an exact `W^t`. With `‖μ‖_π² = Σₓ μ(x)²/π(x)` for measures and
`‖f‖_{π,*}² = Σₓ π(x) f(x)²` for functions:

- `stochasticity`: `‖f - 1‖_{π,*}` with `f(x) = Σ_y A(x, y)`;
- `stationarity`: `‖πA - π‖_π`, the square root of the χ² divergence of `πA` from `π`
  (it bounds the ℓ¹ distance);
- `reversibility`: `‖S - Sᵀ‖_F / ‖S‖_F` for `S(x, y) = e^{-βH(x)/2} A(x, y) e^{βH(y)/2}`,
  which is symmetric by detailed balance;
- `limit`: `‖S - √π √πᵀ‖_F / ‖S‖_F`, which tends to 0 once `t` exceeds the relaxation time;
- `bond`: maximum bond of `A`.

The weights `e^{∓βH/2}` are the exact Boltzmann tensor trains `boltzmann_tt(m; beta_scale = ±1/2)`
(bond 2), and `Z = ‖e^{-βH/2}‖²`, so no normalization constant has to be computed separately.
Norms use [`tt_norm`](@ref).

# Example
```julia
seq = squaring_sequence(W, 30; bond_A = 24, on_step = (k, A) -> push!(d, transition_diagnostics(A, m)))
```
"""
function transition_diagnostics(A::TensorTrain{F,4}, m::ChainModel) where F
    N = nsites(m)
    length(A) == N || throw(ArgumentError("A has $(length(A)) sites, the model has $N"))
    (size(A[1], 3) == 2 && size(A[1], 4) == 2) || throw(ArgumentError("transition_diagnostics only supports Q = 2"))
    Eh = boltzmann_tt(m; beta_scale = 0.5)          # e^{-βH/2}
    Em = boltzmann_tt(m; beta_scale = -0.5)         # e^{+βH/2}
    sqrtZ = tt_norm(Eh)                             # ‖e^{-βH/2}‖ = √Z
    πtt = boltzmann_tt(m); normalize!(πtt)

    f = input_marginal(A)
    stochasticity = tt_norm(hadamard(f - identity_tensor_train(f), Eh)) / sqrtZ

    πA = output_marginal(joint_from_operator(πtt, A))
    stationarity = sqrtZ * tt_norm(hadamard(πA - πtt, Em))

    S = _diagonal_sandwich(Eh, A, Em)
    nS = tt_norm(S)
    reversibility = tt_norm(S - _transpose_operator(S)) / nS

    R = _outer_operator(Eh, Eh)                     # e^{-βH(x)/2} e^{-βH(y)/2} = Z √π(x) √π(y)
    multiply_by_constant!(R, 1 / sqrtZ^2)
    limit = tt_norm(S - R) / nS

    return (stochasticity = stochasticity, stationarity = stationarity,
            reversibility = reversibility, limit = limit, bond = _max_bond(A))
end
