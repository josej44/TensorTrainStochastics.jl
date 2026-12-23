# ExactGlauber lives in the package (src/exact/ExactGlauber.jl) as the submodule
# TensorTrainStochastics.ExactGlauber. This file keeps the old include path working for the
# tests and notebooks that do `isdefined(…, :ExactGlauber) || include(".../ExactGlauber.jl")`.
using TensorTrainStochastics
if !isdefined(@__MODULE__, :ExactGlauber)
    const ExactGlauber = TensorTrainStochastics.ExactGlauber
end
