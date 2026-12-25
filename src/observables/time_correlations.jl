# Two-time observables from the joint distribution P(σ₀, σₜ) as a 4-index tensor train
# (cores [left, right, σ₀, σₜ]).

"""
    full_tcorr_system(B) -> (moments, correlations)

From the normalized joint distribution `B(σ₀, σₜ)` (4-index cores), the two-time moments
`⟨σᵢ(0) σᵢ(t)⟩` and the connected correlations `⟨σᵢ(0) σᵢ(t)⟩ - ⟨σᵢ(0)⟩⟨σᵢ(t)⟩` of every
site. Only `Q = 2` is supported.

# Example
```julia
moments, corrs = full_tcorr_system(Bt[end])
```
"""
function full_tcorr_system(B)
    (size(B.tensors[1], 3) == 2 && size(B.tensors[1], 4) == 2) ||
        throw(ArgumentError("full_tcorr_system only supports Q = 2"))

    left, right = full_subproducts_system(B)

    function cov_(B, i)
        return B.tensors[i][:, :, 1, 1] + B.tensors[i][:, :, 2, 2] - B.tensors[i][:, :, 1, 2] - B.tensors[i][:, :, 2, 1]
    end

    function magn_(B, i)
        return B.tensors[i][:, :, 1, 2] + B.tensors[i][:, :, 2, 2] - B.tensors[i][:, :, 1, 1] - B.tensors[i][:, :, 2, 1]
    end

    function magn_0(B, i)
        return B.tensors[i][:, :, 2, 1] + B.tensors[i][:, :, 2, 2] - B.tensors[i][:, :, 1, 2] - B.tensors[i][:, :, 1, 1]
    end

    N = length(B.tensors)
    moments_ = Float64[]
    correlations_ = Float64[]

    aux_moment = only(cov_(B, 1) * right[1])
    push!(moments_, aux_moment)
    push!(correlations_, aux_moment - only(magn_(B, 1) * right[1]) * only(magn_0(B, 1) * right[1]))

    for k in 2:N-1
        aux_moment = only(left[k-1] * cov_(B, k) * right[k])
        push!(moments_, aux_moment)
        push!(correlations_, aux_moment - only(left[k-1] * magn_0(B, k) * right[k]) * only(left[k-1] * magn_(B, k) * right[k]))
    end

    aux_moment = only(left[N-1] * cov_(B, N))
    push!(moments_, aux_moment)
    push!(correlations_, aux_moment - only(left[N-1] * magn_0(B, N)) * only(left[N-1] * magn_(B, N)))

    return moments_, correlations_
end

"""
    times_correlation_evolution(A, B0, t, bond; verbose=false) -> (list_B_t, list_of_moments, list_of_correlations)

Evolve the joint distribution `P(σ₀, σₛ)` under the transition operator `A`, starting from
the distribution `B0` at time 0 (a 3-index `TensorTrain`, e.g. a normalized Boltzmann TT,
or a product distribution `P0::Vector{Vector{Float64}}`). Returns, for lags `s = 1, …, t`,
the joint TTs (normalized, compressed to `bond`) and the outputs of [`full_tcorr_system`](@ref).

# Keywords
- `verbose::Bool`: show a progress bar.

# Example
```julia
B = boltzmann_tt(m); normalize!(B)
Bs, moments, corrs = times_correlation_evolution(A, B, 100, 10)
```
"""
function times_correlation_evolution(
    A::TensorTrain,
    B::TensorTrain,
    t::Int,
    bond::Int;
    verbose::Bool = false
    )

    # Lag 1: lift B to the joint (σ₀, σ₁)
    B = joint_from_operator(B, A)

    normalize!(B)

    list_B_t = [B]

    covs_, corrs_ = full_tcorr_system(B)
    list_of_moments = [covs_]
    list_of_correlations = [corrs_]

    progress = Progress(t; enabled = verbose)
    next!(progress)
    for _ in 2:t
        # Time evolution of σₜ (σ₀ is carried along)
        B = apply_to_second(B, A; bond)

        normalize!(B)

        push!(list_B_t, B)

        covs_, corrs_ = full_tcorr_system(B)

        push!(list_of_moments, covs_)
        push!(list_of_correlations, corrs_)
        next!(progress)
    end

    return list_B_t, list_of_moments, list_of_correlations
end

times_correlation_evolution(A::TensorTrain, P0::Vector{Vector{Float64}}, t::Int, bond::Int; verbose::Bool = false) =
    times_correlation_evolution(A, _product_tt(P0), t, bond; verbose)

"""
    times_correlation_evolution_exp(A, B0, k, bond; verbose=false) -> (list_B_t, list_of_moments, list_of_correlations)

Like [`times_correlation_evolution`](@ref), but the operator is squared after every lag
(`A ← A²`, compressed to `bond`), exactly as in [`distribution_b_tt_exp`](@ref). The
`k`-th saved lag has therefore evolved `σₜ` for `2^k - 1` steps of the original `A`
(1, 3, 7, …), which reaches long lags quickly. `σ₀` is always drawn from `B0` (e.g. a
normalized Boltzmann distribution).

# Keywords
- `verbose::Bool`: show a progress bar.

# Example
```julia
B = boltzmann_tt(m); normalize!(B)
Bs, moments, corrs = times_correlation_evolution_exp(A, B, 10, 8)   # last lag: 1023 steps
```
"""
function times_correlation_evolution_exp(
    A::TensorTrain,
    B::TensorTrain,
    k::Int,
    bond::Int;
    verbose::Bool = false
    )

    # Lag 1: lift B to the joint (σ₀, σ₁), using the original (unsquared) operator
    B = joint_from_operator(B, A)

    normalize!(B)

    list_B_t = [B]

    covs_, corrs_ = full_tcorr_system(B)
    list_of_moments = [covs_]
    list_of_correlations = [corrs_]

    progress = Progress(k; enabled = verbose)
    next!(progress)
    for _ in 2:k
        # Square the operator BEFORE applying it, so this lag doubles the previous jump
        A = compose_transitions(A, A)
        compress!(A; svd_trunc = TruncBond(bond))

        # Time evolution of σₜ (σ₀ is carried along)
        B = apply_to_second(B, A; bond)

        normalize!(B)

        push!(list_B_t, B)

        covs_, corrs_ = full_tcorr_system(B)

        push!(list_of_moments, covs_)
        push!(list_of_correlations, corrs_)
        next!(progress)
    end

    return list_B_t, list_of_moments, list_of_correlations
end

times_correlation_evolution_exp(A::TensorTrain, P0::Vector{Vector{Float64}}, k::Int, bond::Int; verbose::Bool = false) =
    times_correlation_evolution_exp(A, _product_tt(P0), k, bond; verbose)

# ---------------------------------------------------------------------------
# Joint law of (σ(s), σ(t)) built from transition operators
# ---------------------------------------------------------------------------

"""
    joint_from_operator(P0, A) -> TensorTrain

Joint law `J(x, y) = P0(x) A(x, y)` of the configuration at time `0` (`x`, drawn from `P0`)
and after the operator `A` (`y`), as a tensor train with two physical indices per site
(cores `[left, right, x, y]`, bond `bond(P0) × bond(A)`). With `A = W^t` this is the law of
`(σ(0), σ(t))`: from the uniform law (`P0` of bond 1) it is the operator itself up to a
constant; from a Boltzmann `P0` the bond is `2 × bond(A)`.

`P0` is a 3-index tensor train (e.g. a normalized `boltzmann_tt`) or a product law
`P0::Vector{Vector{Float64}}`. The result is not normalized: call `normalize!` before
[`full_tcorr_system`](@ref), which then gives `⟨σᵢ(0)σᵢ(t)⟩` and the connected version
`⟨σᵢ(0)σᵢ(t)⟩ - ⟨σᵢ(0)⟩⟨σᵢ(t)⟩` for every site.

# Example
```julia
J = joint_from_operator([[0.5, 0.5] for _ in 1:N], A_t); normalize!(J)
C, C_connected = full_tcorr_system(J)
```
"""
function joint_from_operator(P0::TensorTrain{F,3}, A::TensorTrain{G,4}) where {F,G}
    length(P0) == length(A) ||
        throw(ArgumentError("P0 has $(length(P0)) sites and A has $(length(A))"))
    size(P0[1], 3) == size(A[1], 3) ||
        throw(ArgumentError("P0 and the input index of A have different dimensions"))
    cores = map(zip(A.tensors, P0.tensors)) do (A_i, B_i)
        @tullio new_[m1, m2, n1, n2, σ, σ_next] := A_i[m1, n1, σ, σ_next] * B_i[m2, n2, σ]
        @cast _[(m1, m2), (n1, n2), σ, σ_next] := new_[m1, m2, n1, n2, σ, σ_next]
    end
    return TensorTrain(cores; z = A.z * P0.z)
end

joint_from_operator(P0::Vector{Vector{Float64}}, A::TensorTrain) = joint_from_operator(_product_tt(P0), A)

"""
    apply_to_second(Jt, A; bond=0) -> TensorTrain

Apply the transition operator `A` to the second index of the joint law `Jt(x, y)`:
`(Jt A)(x, y') = Σ_y Jt(x, y) A(y, y')`. If `Jt` is the law of `(σ(s), σ(t))` and `A = W^u`,
the result is the law of `(σ(s), σ(t + u))`. The cores are rescaled
(`normalize_eachmatrix!`) and, if `bond > 0`, compressed to `bond`; the result is not
normalized.

# Example
```julia
J = joint_from_operator(P_s, A_u)        # (σ(s), σ(s + u))
J = apply_to_second(J, A_v; bond = 32)   # (σ(s), σ(s + u + v))
```
"""
function apply_to_second(Jt::TensorTrain{F,4}, A::TensorTrain{G,4}; bond::Integer = 0) where {F,G}
    length(Jt) == length(A) ||
        throw(ArgumentError("Jt has $(length(Jt)) sites and A has $(length(A))"))
    bond >= 0 || throw(ArgumentError("bond must be ≥ 0, got $bond"))
    cores = map(zip(A.tensors, Jt.tensors)) do (A_i, B_i)
        @tullio new_[m1, m2, n1, n2, σ_0, σ_next] := A_i[m1, n1, σ, σ_next] * B_i[m2, n2, σ_0, σ]
        @cast _[(m1, m2), (n1, n2), σ_0, σ_next] := new_[m1, m2, n1, n2, σ_0, σ_next]
    end
    J = TensorTrain(cores; z = A.z * Jt.z)
    normalize_eachmatrix!(J)
    bond > 0 && compress!(J; svd_trunc = TruncBond(bond))
    return J
end

"""
    input_marginal(Jt) -> TensorTrain
    output_marginal(Jt) -> TensorTrain

Marginals of a joint law (or of a transition operator) `Jt(x, y)`: `Σ_y Jt(x, ·)` (first
index) and `Σ_x Jt(·, y)` (second index), as 3-index tensor trains with the same bonds.
For `joint_from_operator(P0, W^t)`, `output_marginal` is the law at time `t`; for an operator
`A`, `input_marginal(A)(x) = Σ_y A(x, y)` is `1` for a stochastic matrix.

# Example
```julia
P_t = output_marginal(joint_from_operator(P0, A_t)); normalize!(P_t)
```
"""
input_marginal(Jt::TensorTrain{F,4}) where F =
    TensorTrain([dropdims(sum(c; dims = 4); dims = 4) for c in Jt.tensors]; z = Jt.z)

output_marginal(Jt::TensorTrain{F,4}) where F =
    TensorTrain([dropdims(sum(c; dims = 3); dims = 3) for c in Jt.tensors]; z = Jt.z)
