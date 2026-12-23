# Dense references for the exact laws (N ≤ 12): starts, W^n and every observable by enumeration.
# Configurations in the order of ExactGlauber.dense_spins (site 1 fastest).

dense_index(σ) = 1 + sum((σ[i] == 1 ? 1 : 0) << (i - 1) for i in eachindex(σ))

# (name, GlauberLaw, dense law) for the uniform, product, deterministic and Gibbs (β = 0.4) starts
function dense_starts(N, J, rng)
    m0 = 2 .* rand(rng, N) .- 1
    σ = rand(rng, (-1, 1), N)
    p_det = zeros(2^N); p_det[dense_index(σ)] = 1
    mg = EG.zero_field_chain(J, 0.4)
    return [("uniform", EG.uniform_law(N), fill(2.0^-N, 2^N)),
            ("product", EG.product_law(m0), EG.dense_product_law((1 .+ m0) ./ 2)),
            ("config", EG.config_law(σ), p_det),
            ("gibbs", EG.gibbs_law(mg), EG.dense_pi(mg))]
end

# p0 W^n, normalized by its mass (repeated squaring loses ~eps·n of it)
function dense_evolve(p0, W, n)
    p = vec(transpose(p0) * EG._matpow(W, n))
    return p ./ sum(p)
end

wall_signs(J) = [x >= 0 ? 1 : -1 for x in J]

# :package domain distribution, :walls D_ℓ and the number of walls from the dense law
function dense_domains(p, S, J)
    N = size(S, 2); g = wall_signs(J)
    pk = zeros(N); D = zeros(max(N - 2, 0)); nw = zeros(N)
    for a in axes(S, 1)
        s = S[a, :]
        i = 1
        while i <= N
            j = i
            while j < N && s[j+1] == s[i]
                j += 1
            end
            pk[j-i+1] += p[a] * (j - i + 1) / N
            i = j + 1
        end
        wall = [g[k] * s[k] * s[k+1] == -1 for k in 1:N-1]
        nw[count(wall)+1] += p[a]
        for ℓ in 1:N-2, i in 1:N-ℓ-1
            (wall[i] && wall[i+ℓ] && !any(wall[i+1:i+ℓ-1])) && (D[ℓ] += p[a] / (N - ℓ - 1))
        end
    end
    return pk, D, nw
end

# maximum absolute errors of every observable of `law` against the dense law `p`
function compare_all(law, m, p, S)
    N = size(S, 2)
    out = Pair{String,Float64}[]
    P = [EG.config_prob(law, S[a, :]) for a in axes(S, 1)]
    push!(out, "probabilities" => maximum(abs.(P .- p)))
    push!(out, "magnetization" => maximum(abs.(EG.magnetization(law) .- S' * p)))
    push!(out, "pairs" => maximum(abs.(EG.pair_correlations(law) .- EG.dense_G(p))))
    if N >= 3
        for sites in ([1, 2, N], [1, 3], N >= 4 ? [1, 2, 3, N] : [1, 2, 3])
            push!(out, "correlation $(length(sites))" =>
                       abs(EG.correlation(law, sites) - sum(p .* prod(S[:, sites]; dims = 2))))
        end
    end
    pk, D, nw = dense_domains(p, S, m.J)
    push!(out, "domains :package" => maximum(abs.(EG.domain_size_distribution(law) .- pk)))
    N >= 3 && push!(out, "domains :walls" => maximum(abs.(EG.domain_size_distribution(law, m; convention = :walls) .- D)))
    push!(out, "number of walls" => maximum(abs.(EG.wall_number_distribution(law, m) .- nw)))
    g = wall_signs(m.J)
    prof = [sum(p[a] for a in axes(S, 1) if g[k] * S[a, k] * S[a, k+1] == -1; init = 0.0) for k in 1:N-1]
    push!(out, "wall profile" => maximum(abs.(EG.wall_profile(law, m) .- prof)))
    bond(a, k) = k == 0 ? S[a, 1] : S[a, k] * S[a, k+1]        # bond 0 is σ₁ (ghost σ₀ = +1)
    for k0 in (0, min(1, N - 2), N - 1)
        ε = [isodd(r) ? 1 : -1 for r in 1:N-k0]
        seg = sum(p[a] for a in axes(S, 1) if all(bond(a, k0 + r - 1) == ε[r] for r in eachindex(ε)); init = 0.0)
        push!(out, "segment" => abs(EG.segment_prob(law, k0, ε) - seg))
    end
    return out
end
