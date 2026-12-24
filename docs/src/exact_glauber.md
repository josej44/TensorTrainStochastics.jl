```@meta
CurrentModule = TensorTrainStochastics.ExactGlauber
```

# ExactGlauber

Exact results, without tensor trains or Monte Carlo, for the sequential Glauber (heat-bath)
dynamics of the open chain with zero fields, `h = 0`, and arbitrary couplings `J` (any sign,
zeros allowed). The package exports only the name `ExactGlauber`; load the functions with

```julia
using TensorTrainStochastics, TensorTrainStochastics.ExactGlauber
```

The main dynamics is the package's discrete one, `W = (1/N) Σᵢ Wᵢ` (one site chosen at random
per step); the continuous-time dynamics, with times in sweeps, is an option (`time = :continuous`).

## Laws

A [`GlauberLaw`](@ref) is a mixture of Pfaffian laws: one component for an initial law
([`uniform_law`](@ref), [`product_law`](@ref), [`config_law`](@ref), [`gibbs_law`](@ref)) or a
continuous-time evolution, 14 to 50 components after a discrete-time evolution
([`evolve_law`](@ref): Cauchy formula for `W^n`, exact for any `n`, e.g. `2^50`). Every
observable linear in the law is exact to rounding: one-time moments of any number of spins,
the probability of a configuration and exact samples, domain sizes, the number of walls,
distances to equilibrium, two-time quantities, response, spectrum and activity.

```julia
m = zero_field_chain(randn(63), 1.0)
law = evolve_law(uniform_law(64), m, 6400)       # 100 sweeps after a quench
magnetization(law), energy(law, m), wall_density(law, m)
config_logprob(law, ones(Int, 64))
two_time_correlation(law, m, 6400)
```

## Accuracy

- Absolute accuracy ~`1e-13` on probabilities and moments (tested against dense enumeration
  for `N ≤ 8`, and against 256- and 512-bit references up to `n = 2^50` and β = 8).
- `e^{Mt}` uses Padé scaling and squaring up to `2^11` sweeps and the spectral decomposition
  (relatively accurate slow rates) beyond. For strongly disordered chains the spectral entries
  far from the diagonal keep an absolute error up to ~`2e-11`.
- The relative accuracy of very small probabilities degrades at low temperature (each
  unsatisfied bond costs a factor `~e^{2β|J|}`); see [`config_logprob`](@ref).
- Chaining discrete stages multiplies the numbers of components.
- [`valley_depth`](@ref) and [`extremal_wall_profiles`](@ref) are low-temperature
  **approximations** (Blundell–Bray and basin profiles), not exact results.

## Reference

```@autodocs
Modules = [ExactGlauber]
```
