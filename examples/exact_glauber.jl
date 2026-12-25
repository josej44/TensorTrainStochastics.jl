# From a vector of couplings to every exact observable of the zero-field Glauber chain.
# Run from the repository root:  julia --project=. examples/exact_glauber.jl

using TensorTrainStochastics, TensorTrainStochastics.ExactGlauber
using LinearAlgebra, Random, Statistics

rng = Xoshiro(1)
N = 32
J = randn(rng, N - 1)                     # couplings of both signs
β = 1.0
m = zero_field_chain(J, β)                # ChainModel(J, zeros(N), β)

# --- laws: start, evolve (discrete steps by default; time = :continuous for sweeps) ---------
law0 = uniform_law(N)                     # also product_law(m0), config_law(σ), gibbs_law(model)
s = 100N                                  # 100 sweeps
law = evolve_law(law0, m, s)
println(law)

# --- one time --------------------------------------------------------------------------------
mag = magnetization(law)                  # E[σᵢ] (zero from the uniform start)
G = pair_correlations(law)                # E[σᵢσⱼ]
c4 = correlation(law, [3, 4, 10, 11])     # any number of spins
e = energy(law, m)                        # -Σ Jᵢ E[σᵢσᵢ₊₁]
walls = wall_profile(law, m)              # P(wall on bond i); a wall is an unsatisfied bond
ρ = wall_density(law, m)                  # same generic function as the tensor-train version
r3 = spatial_correlation(law, 3)
println("energy per site ", e / N, ", wall density ", ρ, ", ⟨σσ⟩ at distance 3 ", r3)

# --- full law ----------------------------------------------------------------------------------
σ = ones(Int, N)
lp = config_logprob(law, σ)               # log P(σ), no underflow
lπ = equilibrium_logprob(m, σ)
σs, lps = sample_config(law; rng)         # exact sample with its log probability
pseg = segment_prob(law, 10, [1, 1, 1])   # P(σ₁₀ = σ₁₁ = σ₁₂ = σ₁₃)
println("log P(all up) = ", lp, " (equilibrium ", lπ, ")")

# --- domains, walls, distance to equilibrium ---------------------------------------------------
pd = domain_size_distribution(law)                          # convention of cluster_size_prob
Dℓ = domain_size_distribution(law, m; convention = :walls)  # between consecutive walls
pn = wall_number_distribution(law, m)                       # pn[k+1] = P(k walls)
tv, tv_err = tv_distance(law, m; nsamples = 200, rng)       # sampled for N > 12
kl, kl_err = kl_divergence(law, m; nsamples = 200, rng)
println("mean domain size ", sum((1:N) .* pd), ", mean number of walls ", sum((0:N-1) .* pn))
println("TV to equilibrium ", tv, " ± ", tv_err, ", KL ", kl, " ± ", kl_err)

# --- two times: s and s + ℓ ------------------------------------------------------------------
ℓ = 10N
C = two_time_correlation(law, m, ℓ)       # E[σᵢ(s+ℓ)σⱼ(s)]
Eq, Eq2 = overlap_moments(law, m, ℓ)      # overlap between the two times
R = response(law, m, ℓ)                   # field on j during the step s → s+1, read at s+1+ℓ
σa, σb, lpab = sample_two_times(law, m, ℓ; rng)
w = transition_prob(m, σa, σb, ℓ)         # W^ℓ(σa, σb)
println("mean autocorrelation ", mean(diag(C)), ", overlap ", Eq, " ± ", sqrt(Eq2 - Eq^2))

# --- huge times: discrete laws stay at 14–20 components however large n is -------------------
law_late = evolve_law(law0, m, 2^50)
println("wall density after 2^50 steps ", wall_density(law_late, m))

# --- spectrum and activity ----------------------------------------------------------------------
κ = relaxation_rates(m)                   # eigenvalues of W: 1 - Σ_{k∈A} κ_k / N
τodd = relaxation_time(m)                 # steps, slowest odd mode
τeven = relaxation_time(m; parity = :even)
ψ = activity_scgf(m, 0.5)                 # per step, factor e^{-s} per spin flip
println("relaxation times (steps): odd ", τodd, ", even ", τeven)

# --- low-temperature approximations (not exact): Blundell–Bray and basin profiles -------------
mrb = zero_field_chain(1 .+ randexp(rng, N - 1), 1 / 0.35)
law_rb = evolve_law(uniform_law(N), mrb, 2.0^12; time = :continuous)
bb, basin = extremal_wall_profiles(mrb, law_rb)
p = wall_profile(law_rb, mrb)
println("relative deviation from the exact profile: BB ", sum(abs.(p .- bb)) / sum(p),
        ", basins ", sum(abs.(p .- basin)) / sum(p))
