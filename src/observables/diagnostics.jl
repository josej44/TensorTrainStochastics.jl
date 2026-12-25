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

"""
    transition_diagnostics(A, m::ChainModel; initial=:uniform) -> NamedTuple

Scale-invariant controls of an approximate t-step operator `A ≈ W^t` of a chain dynamics
that is reversible with respect to the Boltzmann law `π ∝ exp(-βH)` of `m` (Glauber or
Metropolis, `Q = 2`), for a run started from the law `P0` (`initial`). With
`f(x) = Σ_y A(x, y)` and `m̄ = Σₓ P0(x) f(x)`:

- `E1 = sqrt(Σₓ P0 f² / m̄² - 1)`: spread of the row sums under `P0` (stochasticity up to a
  global scale), computed as `‖(f/m̄ - 1) √P0‖₂`, which has no cancellation;
- `E2 = ‖q/s - π‖₂ / ‖π‖₂` with `q = πA` and `s = Σ_y q(y)`: stationarity;
- `E3 = ‖R - Rᵀ‖_F / ‖R‖_F` with `R(x, y) = π(x) A(x, y)`: reversibility (detailed balance);
- `E4 = ‖P_t - π‖₂ / ‖π‖₂` with `P_t = P0 A / m̄`: distance of the evolved law to equilibrium
  (not an error: it decays to 0 once `t` exceeds the relaxation time);
- `logm = log m̄`: the global scale, which `E1`–`E4` ignore (`0` for an `A` from
  `squaring_sequence` with `renormalize = true` and `initial = :uniform`);
- `bond`: maximum bond of `A`.

`E1`–`E4` are unchanged when `A` is multiplied by a constant; `E1`, `E2`, `E3` vanish for an
exact `W^t`. Norms use [`tt_norm`](@ref) (no `√eps` floor). For `initial = :equilibrium`,
`E4 = E2`.

# Keywords
- `initial`: `:uniform` (quench from infinite temperature), `:equilibrium` (`P0 = π`) or a
  product law `Vector{Vector{Float64}}` (one probability vector per site).

# Example
```julia
seq = squaring_sequence(W, 30; bond_A = 24, on_step = (k, A) -> push!(d, transition_diagnostics(A, m)))
```
"""
function transition_diagnostics(A::TensorTrain{F,4}, m::ChainModel; initial = :uniform) where F
    N = nsites(m)
    length(A) == N || throw(ArgumentError("A has $(length(A)) sites, the model has $N"))
    (size(A[1], 3) == 2 && size(A[1], 4) == 2) || throw(ArgumentError("transition_diagnostics only supports Q = 2"))
    πtt = boltzmann_tt(m); normalize!(πtt)
    nπ = tt_norm(πtt)
    P0, sqrtP0 = _initial_law(initial, m, N)

    f = input_marginal(A)
    mbar = normalization(joint_from_operator(P0, A))           # Σₓ P0(x) f(x), as a Logarithmic
    logm = log(abs(mbar))
    multiply_by_constant!(f, inv(mbar))                         # f / m̄
    E1 = tt_norm(hadamard(f - identity_tensor_train(f), sqrtP0))

    R = joint_from_operator(πtt, A)                             # π(x) A(x, y)
    q = output_marginal(R); normalize!(q)                       # πA / s
    E2 = tt_norm(q - πtt) / nπ
    E3 = tt_norm(R - _transpose_operator(R)) / tt_norm(R)

    Pt = output_marginal(joint_from_operator(P0, A)); normalize!(Pt)   # P0 A / m̄
    E4 = tt_norm(Pt - πtt) / nπ

    return (E1 = E1, E2 = E2, E3 = E3, E4 = E4, logm = logm, bond = _max_bond(A))
end

# The initial law P0 and √P0 as 3-index tensor trains (P0 normalized).
function _initial_law(initial, m::ChainModel, N)
    if initial === :uniform
        return _product_tt([[0.5, 0.5] for _ in 1:N]), _product_tt([[sqrt(0.5), sqrt(0.5)] for _ in 1:N])
    elseif initial === :equilibrium
        P0 = boltzmann_tt(m); normalize!(P0)
        S = boltzmann_tt(m; beta_scale = 0.5)                   # e^{-βH/2}, ‖·‖₂ = √Z
        multiply_by_constant!(S, 1 / tt_norm(S))                # √π
        return P0, S
    elseif initial isa AbstractVector{<:AbstractVector{<:Real}}
        length(initial) == N || throw(ArgumentError("initial has $(length(initial)) sites, the model has $N"))
        all(p -> length(p) == 2 && all(>=(0), p) && sum(p) > 0, initial) ||
            throw(ArgumentError("initial must hold one nonnegative probability vector of length 2 per site"))
        ps = [Float64.(p) ./ sum(p) for p in initial]
        return _product_tt(ps), _product_tt([sqrt.(p) for p in ps])
    else
        throw(ArgumentError("initial must be :uniform, :equilibrium or a product law Vector{Vector{Float64}}, got $(repr(initial))"))
    end
end
