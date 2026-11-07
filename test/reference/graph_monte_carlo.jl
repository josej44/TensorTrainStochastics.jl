# Monte Carlo of sequential single-spin dynamics on a general graph (GraphModel), the
# reference for the general-graph tensor trains. One time step = one update of a site
# chosen uniformly at random, the same time unit as W_seq = (1/N) Σᵢ Wᵢ.
# Update rules (same convention as the chain rates):
#   :metropolis  flip with probability min(1, exp(-β ΔE)),  ΔE = 2 σᵢ hᵢ
#   :sequential  Glauber/heat bath: σᵢ' = s with probability exp(β s hᵢ) / (2 cosh(β hᵢ))
#   :zero_temp   flip iff ΔE ≤ 0
# with the local field hᵢ = A[i,i] + Σ_{j ∈ ∂i} A[i,j] σⱼ.

function _flip_probability(rule::Symbol, β::Float64, s::Int, h::Float64)
    ΔE = 2 * s * h
    rule == :metropolis && return min(1.0, exp(-β * ΔE))
    rule == :sequential && return exp(-β * s * h) / (2 * cosh(β * h))
    rule == :zero_temp  && return ΔE <= 0 ? 1.0 : 0.0
    throw(ArgumentError("unknown update rule: $rule. Use :metropolis, :sequential or :zero_temp."))
end

"""
    run_monte_carlo_graph(g::GraphModel; times, n_chains=10_000, update_rule=:metropolis,
                          initial_probs=fill(0.5, N), ground_state=nothing, rng=Xoshiro(1))

`n_chains` independent runs of the sequential dynamics on the graph `g`, with spins
initialized independently, `P(σᵢ = +1) = initial_probs[i]`. Observables are recorded at
the step counts in `times` (sorted, `0` allowed, e.g. `[0; 2 .^ (1:11) .- 1]` to compare
with `distribution_b_tt_exp`). Returns a NamedTuple with

- `times`;
- `energy`, `energy_error`: mean total energy and its standard error, per time;
- `magnetization`: `length(times) × N` mean ⟨σᵢ⟩;
- `mean_magnetization`, `mean_magnetization_error`: `(1/N) Σᵢ σᵢ` and its standard error;
- `ground_state_prob`, `ground_state_prob_error`: fraction of chains in the configuration
  `ground_state` (indices `1:2`), or `nothing` if it is not given.
"""
function run_monte_carlo_graph(g::GraphModel;
                               times::AbstractVector{<:Integer},
                               n_chains::Int = 10_000,
                               update_rule::Symbol = :metropolis,
                               initial_probs::AbstractVector{<:Real} = fill(0.5, size(g.A, 1)),
                               ground_state = nothing,
                               rng = Xoshiro(1))
    A = g.A; β = g.β; N = size(A, 1)
    _flip_probability(update_rule, β, 1, 0.0)                     # validates the rule
    issorted(times) && first(times) >= 0 || throw(ArgumentError("times must be sorted and ≥ 0"))
    length(initial_probs) == N || throw(ArgumentError("initial_probs must have length $N"))
    gs = ground_state === nothing ? nothing : 2 .* collect(ground_state) .- 3

    nbrs = [[j for j in 1:N if j != i && A[i, j] != 0] for i in 1:N]
    edges = [(i, j, A[i, j]) for i in 1:N for j in nbrs[i] if j > i]
    energy(σ) = -sum(Jij * σ[i] * σ[j] for (i, j, Jij) in edges; init = 0.0) - sum(A[i, i] * σ[i] for i in 1:N)

    nt = length(times)
    E1 = zeros(nt); E2 = zeros(nt)
    M1 = zeros(nt); M2 = zeros(nt)
    mag = zeros(nt, N)
    G1 = zeros(nt)

    σ = zeros(Int, N)
    for _ in 1:n_chains
        for i in 1:N
            σ[i] = rand(rng) < initial_probs[i] ? 1 : -1
        end
        E = energy(σ)
        t = 0
        for (r, tr) in enumerate(times)
            while t < tr
                i = rand(rng, 1:N)
                h = A[i, i]
                for j in nbrs[i]
                    h += A[i, j] * σ[j]
                end
                if rand(rng) < _flip_probability(update_rule, β, σ[i], h)
                    E += 2 * σ[i] * h
                    σ[i] = -σ[i]
                end
                t += 1
            end
            E1[r] += E; E2[r] += E^2
            m = sum(σ) / N
            M1[r] += m; M2[r] += m^2
            mag[r, :] .+= σ
            gs !== nothing && σ == gs && (G1[r] += 1)
        end
    end

    se(s1, s2) = sqrt.(max.(s2 ./ n_chains .- (s1 ./ n_chains) .^ 2, 0.0) ./ n_chains)
    pg = G1 ./ n_chains
    return (times = collect(times),
            energy = E1 ./ n_chains, energy_error = se(E1, E2),
            magnetization = mag ./ n_chains,
            mean_magnetization = M1 ./ n_chains, mean_magnetization_error = se(M1, M2),
            ground_state_prob = gs === nothing ? nothing : pg,
            ground_state_prob_error = gs === nothing ? nothing : sqrt.(pg .* (1 .- pg) ./ n_chains))
end
