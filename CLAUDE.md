# TensorTrainStochastics.jl — notes for Claude Code

Julia package for tensor-train representations of stochastic spin dynamics: Glauber,
Metropolis, zero-temperature, parallel update, replica exchange / parallel tempering.
It started as a migration of José's research scripts into a tested, documented package.
Author: José Julián Díaz Pérez (josej44), MATCOM, Universidad de La Habana.
Repo: https://github.com/josej44/TensorTrainStochastics.jl

## Status
- The migration from the original scripts is **complete** (core → lattices → distributions →
  transitions → evolution → observables, plus the Monte Carlo reference in `test/reference/`).
- The model design (`ChainModel` / `GraphModel` replacing `MCParameters` / NamedTuples) is implemented.
- `INVENTORY.md` is the record of the migration: every original function, where it went,
  renames, duplicate decisions and all bug fixes (§1.5). Keep it updated when touching migrated code.

## Environment
- Julia 1.11 locally (via juliaup); `[compat] julia = "1.10"`. CI runs 1.10, 1.12 and pre.
  Numerics can differ between versions: for numerical changes also run the suite with
  `julia +1.10` (`juliaup add 1.10`).
- Always run from the repo root with `julia --project=.`
- `TensorTrains` is a registered dependency (`[compat] TensorTrains = "0.14"`); CI
  resolves it from General. For local work the dev clone
  `/home/julian/.julia/dev/TensorTrains` (upstream main) is `Pkg.develop`-ed into the
  uncommitted `Manifest.toml` only. Never commit paths or `[sources]` in
  `Project.toml` / `test/Project.toml`. Local main differs from registered 0.14.0 only
  by `accumulate_M` normalization (harmless). TensorTrains loads MKL, so BLAS is MKL.
- The repo lives on an external disk with spaces in the path: always quote paths.
- `Manifest.toml` is not committed.
- Check after every change: `julia --project=. -e 'using TensorTrainStochastics; println("OK")'`
- Tests: `julia --project=. -e 'using Pkg; Pkg.test()'` (about 3–5 minutes).

## Layout
- `src/TensorTrainStochastics.jl` holds ALL `using`, `include` and `export`.
  Files under `src/<domain>/` only define things.
- `src/core/`: models (`parameters.jl`), `random_chain_model` (`initialization.jl`),
  generic TT operations and inverses (`tt_utilities.jl`).
- `src/lattices/`: random graph instances. `src/distributions/`: Boltzmann TT, swap ratio,
  initial conditions. `src/transitions/`: rates, chain and graph transition operators.
  `src/evolution/`: time evolution, swap steps and `squaring_sequence`. `src/observables/`:
  marginals, correlations, energies, time correlations and joint laws (`time_correlations.jl`),
  domain walls (`walls.jl`), stable norms and operator controls (`diagnostics.jl`), clusters,
  bundles. `src/utils.jl`: empty.
- `src/graphs/`: general graphs, developed separately from the migrated 3-regular code in
  `src/lattices/` and `src/transitions/graph_builder.jl` (left untouched). Vertex orderings
  (`separator_profile`, `order_min_frontier`) and `GraphInstance`, which stores the relabelled
  model, the permutation `order` and the connection matrix after relabelling;
  `boltzmann_tt(inst)` (exact sweep TT, `bond` to truncate; `method = :edges` multiplies the edge
  factors with compression after each one, for graphs whose separators are too large for the
  exact sweep, e.g. N = 64 3-regular); observables `edge_correlations`,
  `energy_function_simple(B, inst)`, `min_energy_config(inst)` (exact, min-plus DP).
  Monte Carlo on graphs: `ReferenceMC.run_monte_carlo_graph` (test/reference).
- `test/runtests.jl` includes one file per domain (`test/<domain>/test_*.jl`).
- `test/helpers.jl`: brute-force references (enumeration, dense operators, exact
  distributions, `tt_value`, `tt_from_function`, `energy_difference`, …).
- `test/reference/`: `module ReferenceMC`, the Monte Carlo reference (not public API),
  used only to validate TT results; and `ExactGlauber.jl`, now only an alias that keeps the old
  `include` path working for tests and notebooks.
- `src/exact/`: the submodule `TensorTrainStochastics.ExactGlauber` (the package exports only the
  name `ExactGlauber`; use `using TensorTrainStochastics.ExactGlauber`; the submodule keeps its own
  `using` lines). Exact results for sequential Glauber on the chain with `h = 0`, any signs of `J`:
  - `ExactGlauber.jl` (A, migrated): recurrences for `m` and `G`, `G(2^k)` by squaring, `C_ii(t, 0)`
    and `B^t` (`exact_propagator`) up to `t ~ 2^64`, pure-chain Bessel forms, dense enumeration
    (`N ≤ 12`, any `h`). Slow eigenvalues from a bidiagonal factorization with closed-form pivots
    (relative accuracy). `SpecialFunctions` (`besselix`) is a package dependency because of it.
  - `laws.jl`, `pfaffian.jl`, `domains.jl` (B): `GlauberLaw`, a mixture of Pfaffian laws; one-time
    moments, probabilities, exact samples, domains, walls, distances. `two_times.jl`: two-time
    observables and response. `spectrum.jl`: rates, relaxation times, activity.
  - `extremal.jl`: low-temperature APPROXIMATIONS (Blundell–Bray and basin wall profiles), not exact.
  - Prototypes in Python (git-excluded) in `ref_exacto/`; docs page `docs/src/exact_glauber.md`;
    example `examples/exact_glauber.jl`.

## API conventions
- **Models.** `ChainModel(J, h, β)` (open chain, `length(J) == N-1`) and `GraphModel(A, β)`
  (`A[i,j] = J_ij`, `A[i,i] = h_i`, symmetric), both `<: AbstractSpinModel`. Accessors `nsites`,
  `local_fields`, `with_beta`; `GraphModel(::ChainModel)` gives the tridiagonal equivalent.
  Models copy their inputs and accept any β except NaN (negative β is used internally).
  Both require N ≥ 2.
- **Replicas** are two models that differ only in β (checked by `_check_replicas`), e.g.
  `boltzmann_swap_tt(m1, m2)`, `parallel_transition_tensor_train(m1, m2; …)`, `tt_swap(m1, m2, n, bond)`.
- **Rates** have the signature `rate(sigma_neighbors, sigma_new, site_index, model::ChainModel)`
  with physical spins ±1 and the neighbourhood layout site 1 `[σ₁, σ₂]`, middle `[σᵢ₋₁, σᵢ, σᵢ₊₁]`,
  site N `[σₙ₋₁, σₙ]`. Dynamics parameters are keywords (e.g. `p0 = 0.0` for inertia), not model fields.
- **Update rules** (`build_transition_tensortrain`): `:sequential` (Glauber), `:metropolis`,
  `:zero_temp` (one random site per step, operator (1/N) Σᵢ Wᵢ) and `:parallel` (all sites, Glauber
  with inertia). T_sequential ≈ N · T_parallel. `GraphModel` supports only `:metropolis`.
- **General graphs**: a `GraphInstance` is relabelled ONCE at construction (default
  `ordering = :min_frontier`, minimizing `Σₖ 2^min(L_k, R_k)`); everything (Boltzmann, MPO,
  initial conditions, Monte Carlo) uses `inst.model`, and per-site results go back with
  `to_original_labels(v, inst)` (`w[order[k]] = v[k]`); inputs go in with `to_instance_labels`.
- **Spin indices** 1:Q map to physical spins by `σ = x -> 2x - 3` (1 → −1, 2 → +1).
- **TT cores**: distributions `[left, right, x]`, operators `[left, right, σ, σ_next]`
  (rows sum to 1 over `σ_next`), joint two-time distributions `[left, right, σ₀, σₜ]`.
- **Two replicas** use the combined index `x + Q(y − 1)` (size 4 for Q = 2), built by
  `replica_product`; the swap x ↔ y is the permutation `[1, 3, 2, 4]`.
- **Normalization**: in TensorTrains `z` is a DENOMINATOR (`multiply_by_constant!` divides `z`).
  Observables assume a normalized distribution (`normalize!`, so z = 1 and Σ = 1).
- **Products**: pointwise product is `hadamard(A, B)` (never `Base.:*` on TT types: piracy);
  operator composition is `compose_transitions(A, B)` (A then B).
- **Inverses** (`inverse_tt`, `inverse_secant_tt`, and through `tt_swap`): iterate until the exact
  relative L2 residual is below `tol = 1e-12` (`maxsteps = 100`, `@warn` otherwise); `steps = n`
  forces a fixed count. Exact TT norms use left-orthogonalization (`tt_norm`, also for 4-index
  operators), not `sqrt(dot)` (TensorTrains' `norm`), which cannot resolve small differences.
- **Operator powers**: `squaring_sequence(W, K; bond_A)` gives `A_{2^k} ≈ W^(2^k)` for exactly
  `t = 2^k` (`distribution_b_tt_exp` gives `2^k - 1`), the max bond and the relative discarded
  weight of each squaring. It rescales every `A_{2^k}` to total mass `Q^N` by default: repeated
  squaring doubles a mass error of the leading mode at every step (rounding alone reaches
  `~1e-9` at k = 20). With `bond_A = 0` a `tol` is required. `logmass[k]` is the log mass
  (relative to `Q^N`) before that rescaling. `row_correction = true, stationary = π` adds
  `(1 - f(x)) π(y)` after each compression (rows sum to 1) and recompresses from `3b + 2` to `b`.
- **Joint laws** `(σ(s), σ(t))`: `joint_from_operator(P0, A_t)` (cores `P0_k(x) ⊗ A_k(x, y)`),
  `apply_to_second`, `input_marginal`/`output_marginal`. `full_tcorr_system` on the normalized
  joint gives `⟨σᵢ(0)σᵢ(t)⟩` and the connected version; `wall_density(P, m; window)` works for
  N ≥ 2 and any normalization; `transition_diagnostics(A, m; initial)` gives scale-invariant
  controls of an approximate `W^t` for a run from `P0` (`:uniform`, `:equilibrium`, product law):
  `E1` row-sum spread under `P0`, `E2` stationarity, `E3` reversibility (`R = πA`), `E4`
  `‖P0A/m̄ - π‖/‖π‖`, and `logm = log Σ P0 f` apart.
- **Errors**: invalid input throws `ArgumentError` with a clear message (wrong sizes, Q ≠ 2 where
  only Q = 2 is supported, N = 2 for functions that need N ≥ 3, unknown `update_rule`).
- **Output**: library functions never print unless `verbose = true`.

## Exact laws (ExactGlauber, h = 0)
- **Laws**: X is `(N+1) × (N+1)` antisymmetric, index 1 is a ghost spin `+1`, `X[i+1, j+1] = E[σᵢσⱼ]`.
  Continuous time `X(t) = X_eq + E (X0 - X_eq) Eᵀ`, `E = e^{Mt}` (plain transpose, complex `t`).
  Discrete time (the main dynamics): Cauchy formula for `W^n`, nodes `z = n e^{iθ}`,
  `K = ⌈9√n⌉ + 20`, only `θ ≤ 9/√n` when `n ≥ 45` (14–20 nodes for any `n`), whole circle below.
  One discrete stage stores `θ ≥ 0` with doubled weights (`half = true`, take real parts); chained
  stages use the full circle and multiply the numbers of components.
- **Observables** linear in the law are `real(Σ w_j F(X_j))`; `m` and `G` need only the mean X.
  Probabilities of bond patterns are `2^{-m} Pf(Y + D Z D)` (bond 0 is `σ₁` through the ghost);
  one elimination gives every prefix; log scale per component, pivoting for a given configuration.
- **Walls** are unsatisfied bonds, `sgn(Jᵢ) σᵢσᵢ₊₁ = -1` with `sgn(0) = +1` (the TT `wall_density`
  counts a `J = 0` bond as 1/2). `wall_density`, `spatial_correlation` and `nsites` get methods for
  `GlauberLaw` (same generic functions as the TT versions).
- **`e^{Mt}`** (`_expM_walk`, complex `t`): scaling and squaring of the killed walk `(E, κ)`, resetting
  each diagonal entry to `1 - Σ_{j≠i} E_ij - κᵢ`. Error ~1e-14 at every time and β; do not go back to the
  spectral formula (`d_p/d_q` amplifies eigenvector errors: 1.3e-8 at β = 8). `exact_propagator` for
  integer `t ≤ 2^62` is its Cauchy sum.
- **Prefix eliminations** have no pivoting: stop when the prefix probability is below `_PREFIX_FLOOR`.
- **Accuracy** is absolute (~1e-13); relative accuracy of tiny probabilities degrades at low T
  (`config_logprob` docstring has the measurements). Dense references: normalize `W^n` by its mass;
  at `n = 2^20` compare with `BigFloat` (Float64 powers lose ~5e-13).
- **Tests** (`test/exact/`) take ~5 min under `Pkg.test` (bounds checking): keep new cases small.

## Bugs fixed during the migration
Each has a regression test; details and evidence are in `INVENTORY.md` (CLAUDE.md list 1–10, §1.5 A–J).
- 1 `distribution_b_tt` default `swapfun`; 2 undefined `threshold_eraser`; 3, 4, 10 the params
  bags (replaced by models); 5 `full_tcorr_system` used ⟨σₜ⟩²; 6 `times_correlation_evolution`
  merged; 7 Q == 2 asserted in the sequential builder; 8 MC `glauber_transition_rate` kept in
  ReferenceMC; 9 `cluster_size_prob` boundaries verified against enumeration.
- A MC Metropolis swap sign inverted; B `EnergySwap` used a(x,y) instead of a(y,x); C
  `cluster_size_prob(B, N)`; D `sample_boltzmann_ising` missing β; E `Base.:*` piracy → `hadamard`;
  F Q = 2 assertions; G unconditional printing; H isolated graph sites; I fixed-step inverses
  (CI failure on 1.10); J sequential builders kept zero singular values (bond N + 2 instead of 5).
- Past results affected by bug A (Metropolis swap in the MC code) are listed in `INVENTORY.md`.

## Adding new features
1. **Place** the code in the domain it belongs to (`src/<domain>/<file>.jl`); add `include`/`export`
   only in `src/TensorTrainStochastics.jl`. Keep helpers private with a leading `_`.
2. **Reuse** the existing pieces: models and `with_beta`, `replica_product`, `compose_transitions`,
   `hadamard`, `_product_tt`, `_swap_replicas`, `full_subproducts_system`. New dynamics are a rate
   function with the standard signature plus a branch in `build_transition_tensortrain`.
3. **Document** every exported function (signature, arguments, keywords, returns, example).
4. **Test** in `test/<domain>/test_*.jl`, included from `runtests.jl`:
   - exact enumeration against brute-force references in `test/helpers.jl` (cheap for N ≤ 8); always
     cover N = 2 and N = 3, and that N = 2 throws `ArgumentError` where N ≥ 3 is required;
   - stochasticity (rows sum to 1), mass conservation, Boltzmann stationarity where it applies;
   - dynamics against `ReferenceMC` within 5 standard errors when a Monte Carlo counterpart exists;
   - seeds with `StableRNG` (identical instances on every Julia version);
   - an existing test checks that no exported name clashes with TensorTrains.
5. **Never loosen a test threshold** to make it pass: find the cause first (see bug I).
   A bug found in migrated code is recorded in `INVENTORY.md` §1.5 with its test.
6. **Verify**: load check, single test file while iterating, full `Pkg.test()` before committing;
   numerical changes also on `julia +1.10`.
7. **Commit** one feature per commit with Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`,
   `docs:`, `chore:`); no Manifest, no local paths. Plotting does not go in `src/` (it would make Plots
   a hard dependency): use `examples/` or a package extension.

## Notebooks
- `notebooks/` (git-excluded) holds the shared environment (`Project.toml`, `Manifest.toml`), the
  seminar notebooks in `notebooks_seminair/` and the random-bond chain study in
  `notebooks_blundell_bray/` (`bb_utils.jl`: disorder laws, caching in `data/` with
  `Serialization`, TT observables; `ENV["BB_QUICK"] = "1"` runs every notebook at tiny sizes).
  Subfolder notebooks activate `joinpath(@__DIR__, "..")` and include `../../test/reference/…`.

## Open items
- `examples/` has only `exact_glauber.jl`; the plots (`plots.jl`, `plot_two_Ntuples`) are not migrated.
- No narrative documentation for the main package: the README has only the template badges and
  `docs/` the `@autodocs` index (over Documenter's size warning) plus the ExactGlauber page.
- `build_instance` and ReferenceMC use `MersenneTwister` (instances differ between Julia versions).
- ExactGlauber, deliberately not done:
  - relative accuracy of tiny probabilities at low T: it needs `1 - |G|` stored and the Pfaffians
    redone; absolute accuracy is enough to validate the TT;
  - `wall_number_distribution` below O(N⁴): no stable route known (the eigenvalue pairing of
    `Y⁻¹Z` failed); fine for N ≤ 128;
  - never prune components of chained protocols by the size of their weight: with `n < 45` some
    nodes have tiny weights but very large complex laws, and the product does count.

## Where the original code is (reference only)
`/media/julian/Nuevo vol/UNIVERSIDAD/Investigación_Mulet/Parallel_Tempering_Italia/Codigos_version_2/MPT_Parallel_Tempering`
(latest version = git working tree of `GlauberPT.jl/`, including uncommitted changes). Never edit
the originals. `../Codigos/MPT_Parallel_Tempering` is an older copy. The GlauberPT notebooks still
load the patched TensorTrains v0.13.0 copy in `Codigos/` through the global Julia 1.12 environment.

## Style
- All code, comments, docstrings and messages in English.
- snake_case functions, CamelCase types, `_private` helpers, 4-space indent.
- Concrete container types (no `left = []`); no unconditional `@showprogress` in library
  functions — add a `verbose::Bool=false` keyword.
