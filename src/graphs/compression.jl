# Lossless (rank-revealing) compression used by the general-graph builders.

# Keep the singular values above ε·λ₁, at most `maxbond`. TensorTrains' TruncThresh and
# TruncBondThresh keep one value beyond their threshold, which leaves a numerically zero
# direction in the bonds of an "exact" compression (bond 5 where the exact rank is 4).
struct _TruncRank <: TensorTrains.SVDTrunc
    ε::Float64
    maxbond::Int
end

function (t::_TruncRank)(M::AbstractMatrix)
    U, λ, V = svd(M)
    r = (isempty(λ) || iszero(λ[1])) ? 1 : count(>(t.ε * λ[1]), λ)
    r = clamp(r, 1, t.maxbond)
    return U[:, 1:r], λ[1:r], V[:, 1:r]
end

# Compress to the exact ranks (relative tolerance ε); `maxbond > 0` also truncates.
function _rank_compress!(A::TensorTrain; ε::Float64 = 1e-12, maxbond::Int = 0)
    compress!(A; svd_trunc = _TruncRank(ε, maxbond > 0 ? maxbond : typemax(Int)))
    return A
end
