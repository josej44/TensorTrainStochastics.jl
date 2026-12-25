using TensorTrainStochastics
using TensorTrains
using LinearAlgebra
using Random
using StableRNGs
using Statistics
using Test

include("helpers.jl")

@testset "TensorTrainStochastics.jl" begin
    @testset "core" begin
        include("core/test_models.jl")
        include("core/test_tt_utilities.jl")
    end
    @testset "lattices" begin
        include("lattices/test_lattices.jl")
    end
    @testset "distributions" begin
        include("distributions/test_distributions.jl")
    end
    @testset "transitions" begin
        include("transitions/test_transitions.jl")
    end
    @testset "evolution" begin
        include("evolution/test_evolution.jl")
        include("evolution/test_squaring.jl")
    end
    @testset "observables" begin
        include("observables/test_observables.jl")
        include("observables/test_joint.jl")
        include("observables/test_walls.jl")
        include("observables/test_diagnostics.jl")
    end
    @testset "graphs" begin
        include("graphs/test_ordering.jl")
        include("graphs/test_graph_boltzmann.jl")
        include("graphs/test_graph_observables.jl")
    end
    @testset "ReferenceMC" begin
        include("reference/test_reference_mc.jl")
    end
    @testset "ExactGlauber" begin
        include("reference/test_exact_glauber.jl")
        include("exact/test_exact_laws.jl")
        include("exact/test_exact_two_times.jl")
        include("exact/test_exact_lowT.jl")
        include("exact/test_exact_extremal.jl")
    end
end
