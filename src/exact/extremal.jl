# ============================================================================
# B6. APPROXIMATIONS (not exact): low-temperature wall profiles of the random-bond chain
# ============================================================================
#
# Everything in this file is a low-temperature, long-time approximation, ported from the
# prototype rbim_exacto.py (`profundidad`, `predicciones`). A wall on bond i (an unsatisfied
# bond) moves to bond j over the energy barrier 2(max of |J| between them - |J_i|). After a
# quench, the walls that survive sit in the deepest valleys of the landscape |J_i|:
# - Blundell–Bray: a wall with probability 1/2 at the bottom of each of the n deepest valleys;
# - basins: the same 1/2 spread over the valley's basin with Boltzmann weight e^{-2β|J_i|}.
# The gauge σᵢ → sᵢσᵢ maps any signs of J to |J| without changing the walls, so only |J| matters.

"""
    valley_depth(model) -> Vector{Float64}
    valley_depth(J) -> Vector{Float64}

**Approximation helper** (landscape only, no dynamics). For every bond `i`, the smallest energy
barrier `2(max_{i..j} |J| - |Jᵢ|)` that a wall on bond `i` must cross to reach a strictly lower
bond `j` on either side, or a chain end (the ends are sinks: a wall leaves the chain there).
Zero if bond `i` is not a local minimum of `|J|`. Port of `profundidad` in `rbim_exacto.py`.

# Example
```julia
valley_depth([2.0, 1.0, 3.0, 0.5, 2.5])     # [0.0, 2.0, 0.0, 4.0, 0.0]
```
"""
valley_depth(model::ChainModel) = valley_depth(model.J)

function valley_depth(J::AbstractVector{<:Real})
    x = abs.(float.(collect(J)))
    isempty(x) && throw(ArgumentError("valley_depth needs at least one bond"))
    return 2 .* min.(_barrier_right(x), reverse(_barrier_right(reverse(x))))
end

# barrier to the first strictly lower bond on the right (or the end), with a monotone stack
function _barrier_right(x::Vector{Float64})
    n = length(x)
    o = zeros(n); val = Float64[]; mx = Float64[]
    for i in n:-1:1
        m = x[i]
        while !isempty(val) && val[end] >= x[i]
            m = max(m, pop!(mx)); pop!(val)
        end
        o[i] = m - x[i]
        push!(val, x[i]); push!(mx, m)
    end
    return o
end

"""
    extremal_wall_profiles(model, n) -> (bb, basin)
    extremal_wall_profiles(model, law) -> (bb, basin)

**Low-temperature approximations, not exact results**: predicted probability of a wall on each
bond (`N - 1` entries) when `n` walls survive in the `n` deepest valleys of `|J|` (ranked by
[`valley_depth`](@ref); ties by position).
- `bb` (Blundell–Bray): `1/2` at the bottom bond of each valley, 0 elsewhere.
- `basin`: the same `1/2` spread over the basin of the valley (between the highest bonds that
  separate it from its neighbouring valleys or from the chain ends, both included) with weight
  `e^{-2β(|Jᵢ| - |J_bottom|)}`.
Both sum to `n/2`. They become accurate only at low temperature and long times (deep valleys
much deeper than `T`); compare with the exact [`wall_profile`](@ref). With a `law`, `n` is
chosen to match its mean number of walls, `n = round(2 Σᵢ pᵢ)` with `p = wall_profile(law, model)`.
Port of `predicciones` in `rbim_exacto.py`.

# Example
```julia
m = zero_field_chain(1 .+ randexp(399), 1 / 0.35)
law = evolve_law(uniform_law(400), m, 2.0^16; time = :continuous)
p = wall_profile(law, m)
bb, basin = extremal_wall_profiles(m, law)
sum(abs.(p .- basin)) / sum(p)              # relative deviation of the basin prediction
```
"""
function extremal_wall_profiles(model::ChainModel, n::Integer)
    _require_h0(model, "extremal_wall_profiles")
    x = abs.(model.J); nb = length(x)
    0 <= n <= nb || throw(ArgumentError("the number of valleys must lie in 0:$nb, got $n"))
    bb = zeros(nb); basin = zeros(nb)
    n == 0 && return bb, basin
    v = sort(sortperm(valley_depth(x); rev = true)[1:n])
    cut = [v[1] > 1 ? argmax(x[1:v[1]]) : 1]
    for (a, b) in zip(v[1:end-1], v[2:end])
        push!(cut, a - 1 + argmax(x[a:b]))
    end
    push!(cut, v[end] - 1 + argmax(x[v[end]:end]))
    bb[v] .= 0.5
    for (k, a) in enumerate(v)
        s = cut[k]:cut[k+1]
        w = exp.(-2model.β .* (x[s] .- x[a]))
        basin[s] .+= 0.5 .* w ./ sum(w)
    end
    return bb, basin
end

function extremal_wall_profiles(model::ChainModel, law::GlauberLaw)
    n = round(Int, 2 * sum(wall_profile(law, model)))
    return extremal_wall_profiles(model, min(n, nsites(model) - 1))
end
