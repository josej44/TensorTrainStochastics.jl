isdefined(@__MODULE__, :EG) || (const EG = TensorTrainStochastics.ExactGlauber)

# barrier to the first strictly lower bond on one side (or to the chain end), by direct search
function brute_barrier(x, i, step)
    j = i + step
    while 1 <= j <= length(x) && x[j] >= x[i]
        j += step
    end
    r = step > 0 ? (i:min(j - 1, length(x))) : (max(j + 1, 1):i)
    return maximum(x[r]) - x[i]
end
brute_depth(x) = [2min(brute_barrier(x, i, 1), brute_barrier(x, i, -1)) for i in eachindex(x)]

@testset "ExactGlauber extremal approximations: valley depth" begin
    rng = StableRNG(400)
    for _ in 1:50
        nb = rand(rng, 1:30)
        x = float.(rand(rng, 1:6, nb))                 # integers: many ties
        @test EG.valley_depth(x) == brute_depth(x)
        y = 1 .+ randexp(rng, nb)
        @test EG.valley_depth(y) ≈ brute_depth(y)
        @test EG.valley_depth(y .* rand(rng, (-1, 1), nb)) == EG.valley_depth(y)   # only |J| matters
    end
    @test EG.valley_depth([2.0, 1.0, 3.0, 0.5, 2.5]) == [0.0, 2.0, 0.0, 4.0, 0.0]
    @test EG.valley_depth(EG.zero_field_chain([2.0, 1.0, 3.0], 1.0)) == EG.valley_depth([2.0, 1.0, 3.0])
end

@testset "ExactGlauber extremal approximations: wall profiles" begin
    # reference values from `profundidad` and `predicciones` of rbim_exacto.py (T = 0.5)
    J = [1.7, 1.2, 2.9, 1.05, 1.6, 3.3, 1.4, 2.2, 1.15, 2.6, 1.9]
    m = EG.zero_field_chain(J, 2.0)
    @test EG.valley_depth(m) ≈ [0, 1.0, 0, 3.7, 0, 0, 1.6, 0, 2.9, 0, 0] atol = 1e-14
    ref = Dict(
        1 => [0, 0, 2.7495814790157023e-04, 4.4982724886748582e-01, 4.9842279891956998e-02,
              5.5513092655586479e-05, 0, 0, 0, 0, 0],
        3 => [0, 0, 2.7495814790157023e-04, 4.4982724886748582e-01, 4.9842279891956998e-02,
              2.9582298509223034e-04, 4.8018624061981369e-01, 2.6938496683392717e-02,
              4.9114797542069033e-01, 1.4869773836666341e-03, 0],
        4 => [5.9543048691069952e-02, 4.3996692707967505e-01, 7.6498237715655901e-04,
              4.4982724886748582e-01, 4.9842279891956998e-02, 2.9582298509223034e-04,
              4.8018624061981369e-01, 2.6938496683392717e-02, 4.9114797542069033e-01,
              1.4869773836666341e-03, 0])
    valleys = Dict(1 => [4], 3 => [4, 7, 9], 4 => [2, 4, 7, 9])
    for n in (1, 3, 4)
        bb, basin = EG.extremal_wall_profiles(m, n)
        @test bb == [k in valleys[n] ? 0.5 : 0.0 for k in eachindex(J)]
        @test maximum(abs.(basin .- ref[n])) < 1e-15
        @test sum(bb) ≈ n / 2 && sum(basin) ≈ n / 2 && all(>=(0), basin)
    end
    # signs of J do not matter; n = 0; T → 0 gives Blundell–Bray
    mg = EG.zero_field_chain(J .* [isodd(k) ? 1 : -1 for k in eachindex(J)], 2.0)
    @test EG.extremal_wall_profiles(mg, 3) == EG.extremal_wall_profiles(m, 3)
    @test EG.extremal_wall_profiles(m, 0) == (zeros(11), zeros(11))
    bb, basin = EG.extremal_wall_profiles(EG.zero_field_chain(J, 400.0), 4)
    @test maximum(abs.(basin .- bb)) < 1e-12
    # with a law, n matches its mean number of walls
    law = EG.evolve_law(EG.uniform_law(12), m, 2.0^6; time = :continuous)
    n = round(Int, 2 * sum(EG.wall_profile(law, m)))
    @test EG.extremal_wall_profiles(m, law) == EG.extremal_wall_profiles(m, n)
    # argument checks
    @test_throws ArgumentError EG.extremal_wall_profiles(m, 12)
    @test_throws ArgumentError EG.extremal_wall_profiles(m, -1)
    @test_throws ArgumentError EG.extremal_wall_profiles(ChainModel(J, [0.1; zeros(11)], 2.0), 1)
    @test_throws ArgumentError EG.valley_depth(Float64[])
end
