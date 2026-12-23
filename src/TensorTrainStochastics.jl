module TensorTrainStochastics

# ---- external dependencies (ONLY here) ----
using TensorTrains
using TensorTrains: compress!, TruncBond, TruncBondThresh, TruncThresh, orthogonalize_left!
using TensorCast
using Tullio
using LogarithmicNumbers
using ProgressMeter
using LinearAlgebra
using Random
using Statistics

# ---- core ----
include("core/parameters.jl")
include("core/initialization.jl")
include("core/tt_utilities.jl")

# ---- lattices ----
include("lattices/graph_generation.jl")
include("lattices/graph_weights.jl")

# ---- distributions ----
include("distributions/boltzmann.jl")
include("distributions/initial_conditions.jl")

# ---- transitions ----
include("transitions/rates.jl")
include("transitions/chain_builder.jl")
include("transitions/graph_builder.jl")

# ---- evolution ----
include("evolution/evolve.jl")
include("evolution/swap.jl")

# ---- observables ----
include("observables/subproducts.jl")
include("observables/marginals.jl")
include("observables/correlations.jl")
include("observables/energy.jl")
include("observables/time_correlations.jl")
include("observables/clusters.jl")
include("observables/system_description.jl")
include("observables/walls.jl")
include("observables/diagnostics.jl")

# ---- general graphs ----
include("graphs/ordering.jl")
include("graphs/instance.jl")
include("graphs/compression.jl")
include("graphs/boltzmann.jl")
include("graphs/observables.jl")

# ---- exact results (submodule; its own `using` lines are inside it) ----
include("exact/ExactGlauber.jl")

# ---- utils ----
include("utils.jl")

# =========================================================
#                       PUBLIC API
# =========================================================
# Each domain commit adds the names it defines.

# models
export AbstractSpinModel, ChainModel, GraphModel, nsites, local_fields, with_beta
export random_chain_model

# tensor-train utilities
export identity_tensor_train, divide_by_constant!, multiply_by_constant!, hadamard,
       replica_product, compose_transitions, k_step_transition_tt, multi_step_transition_tt,
       inverse_tt, inverse_secant_tt

# lattices
export random_3regular, reorder_rcm, add_gaussian_weights, build_instance

# distributions
export boltzmann_tt, boltzmann_swap_tt, boltzmann_swap_n_tt
export random_P0, parallel_random_P0_fixed, transform_init_cond_simple, transform_init_cond_multiple

# transitions
export glauber_transition_rate, metropolis_transition_rate, temp_zero_transition_rate,
       transition_rate_inertia
export build_parallel_transition_tt, build_sequential_transition_tt,
       build_transition_tensortrain, parallel_transition_tensor_train

# evolution
export distribution_b_tt, distribution_b_tt_exp, squaring_sequence
export ConstantSwap, EnergySwap, no_swap, tt_swap

# observables
export full_subproducts_system, full_marginals_system, full_second_order_marginals_system,
       full_simple_ev_system, marginal_ev_system
export correlation_next_pairs_simple, second_moment_system, correlation_between_spins_system,
       spatial_correlation
export energy_function, energy_function_simple, min_energy_config
export full_tcorr_system, times_correlation_evolution, times_correlation_evolution_exp,
       joint_from_operator, apply_to_second, input_marginal, output_marginal
export wall_density, central_window
export tt_norm, transition_diagnostics
export portion_of_TT, cluster_size_prob
export system_description, system_description_over_time, system_description_over_time_simple

# general graphs
export GraphInstance, separator_profile, order_min_frontier, to_original_labels, to_instance_labels
export edge_correlations

# exact results for the zero-field chain (submodule: only its name is exported)
export ExactGlauber

end # module
