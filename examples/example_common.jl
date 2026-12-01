# example_common.jl: shared helpers, included by each example. They are not part of the package.
#
#   uniform_bath(T)      a box at fixed T with no flow
#   expanding_medium()   a cooling, radially expanding medium, in place of a hydro output
#
# Both return `(xgrid, tgrid, T_field, v_field)` in the layout the engine expects, with
# `T_field[i, j] = T(xgrid[i], tgrid[j])` in GeV and `v_field` the radial flow velocity in units of c.
using LangevInMedium, Random, Statistics, Printf, QuadGK, Bessels, LinearAlgebra

const HBARC = LangevInMedium.GevInvTofm      # ħc [GeV fm], as in the package

"Uniform bath at `T` GeV with zero flow, wide enough in r and τ that nothing leaves the table."
function uniform_bath(T; τ0 = 0.0, τf = 10.0, rmax = 300.0)
    xg = collect(0.0:0.5:rmax)
    tg = collect(τ0:0.25:(τf + 1.0))
    (xg, tg, fill(T, length(xg), length(tg)), zeros(length(xg), length(tg)))
end

"""
    expanding_medium(; T0, τ0, τf, σ, vmax, T_floor, rmax)

`T(r, τ) = max(T_floor, T0·(τ0/τ)^{1/3}·exp(−r²/2σ²))` with the radial flow
`v(r, τ) = vmax·tanh(r/σ)·min(1, τ/τ_rise)`. This is not a solution of hydrodynamics. Any tabulated
`T` and `v` can take its place.

`T_floor` has to lie below the freeze-out temperature, and `rmax` outside the region the particles
reach. Beyond the table the engine uses the values at its edge, and warns.
"""
function expanding_medium(; T0 = 0.50, τ0 = 0.4, τf = 15.0, σ = 4.0, vmax = 0.65,
                            T_floor = 0.05, rmax = 26.0, τ_rise = 2.0, nr = 209)
    xg = collect(range(0.0, rmax; length = nr))
    tg = collect(τ0:0.05:τf)
    Tf = [max(T_floor, T0 * (τ0 / τ)^(1 / 3) * exp(-r^2 / (2σ^2))) for r in xg, τ in tg]
    Vf = [vmax * tanh(r / σ) * min(1.0, τ / τ_rise) for r in xg, τ in tg]
    (xg, tg, Tf, Vf)
end

"""
    fonll_density(r_grid, p_grid; σ = 3.0, n = 3.1, p_ref = 2.1)

Initial phase-space density `f[p_index, r_index]`, a falling charm spectrum `(1 + (p/p_ref)²)^{−n}`
times a Gaussian in r.
"""
function fonll_density(r_grid, p_grid; σ = 3.0, n = 3.1, p_ref = 2.1)
    [(1 + (p / p_ref)^2)^(-n) * exp(-r^2 / (2σ^2)) for p in p_grid, r in r_grid]
end

"Isotropic d-dimensional Jüttner sample by rejection, shape (d, N), used as an independent reference."
function juttner_sample(rng, M, T, d, N)
    pmax = 14 * sqrt(M * T + T^2)
    w(p) = p^(d - 1) * exp(-(sqrt(p^2 + M^2) - M) / T)
    wmax = maximum(w, range(1e-6, pmax; length = 4000))
    P = zeros(d, N)
    for i in 1:N
        p = 0.0
        while true
            p = pmax * rand(rng); rand(rng) * wmax <= w(p) && break
        end
        nvec = randn(rng, d); nvec ./= sqrt(sum(abs2, nvec)); P[:, i] .= p .* nvec
    end
    P
end

"⟨g(p)⟩ in the d-dimensional Jüttner at (M, T) by quadrature."
function juttner_mean(g, M, T, d)
    w(p) = p^(d - 1) * exp(-(sqrt(p^2 + M^2) - M) / T)
    num, _ = quadgk(p -> g(p) * w(p), 0, Inf; rtol = 1e-10)
    den, _ = quadgk(w, 0, Inf; rtol = 1e-10)
    num / den
end

"""
    current_decay_rate(M, T)

Slowest rate of the ℓ=1 sector in units of η_D, for 3-D momenta. It is the lowest eigenvalue of the
Fokker–Planck operator on f_eq(p)·φ(p)·p̂, from linear finite elements in p.
"""
function current_decay_rate(M, T; n = 2000, pmax = 40T)
    h = pmax / n
    A, a, B, b = zeros(n), zeros(n - 1), zeros(n), zeros(n - 1)
    for e in 1:n, (g, wt) in ((0.5 - sqrt(15) / 10, 5 / 18), (0.5, 8 / 18), (0.5 + sqrt(15) / 10, 5 / 18))
        p = (e - 1 + g) * h
        w = wt * h * p^2 * exp(-(sqrt(p^2 + M^2) - M) / T)
        k(N1, N2, d1, d2) = M * T * w * (d1 * d2 / h^2 + 2N1 * N2 / p^2)
        A[e] += k(g, g, 1, 1); B[e] += w * g^2
        e > 1 || continue
        A[e-1] += k(1 - g, 1 - g, -1, -1); B[e-1] += w * (1 - g)^2
        a[e-1] += k(1 - g, g, -1, 1);      b[e-1] += w * g * (1 - g)
    end
    K, W = SymTridiagonal(A, a), SymTridiagonal(B, b)
    F = ldlt(K); v = collect(1.0:n)
    for _ in 1:400
        v = F \ (W * v); v ./= sqrt(dot(v, W * v))
    end
    dot(v, K * v)
end

"Normalised histogram of `v` on `edges` with weights `w`; returns (centres, density)."
function hist(v, edges; w = nothing)
    c = zeros(length(edges) - 1)
    for (i, x) in enumerate(v)
        b = searchsortedlast(edges, x)
        1 <= b <= length(c) && (c[b] += w === nothing ? 1.0 : w[i])
    end
    ((edges[1:end-1] .+ edges[2:end]) ./ 2, c ./ max(sum(c) * step(edges), eps()))
end

# Plots and LaTeXStrings are needed for the figures only. Without them, or with LIM_NOPLOT=1, the
# examples print their numbers.
const PLOTS = get(ENV, "LIM_NOPLOT", "0") != "1" &&
              all(p -> Base.find_package(p) !== nothing, ("Plots", "LaTeXStrings"))
PLOTS && include(joinpath(@__DIR__, "plot_style.jl"))

"Write the panels of an example to examples/figures/`name`."
function save_example(name, panels...; kw...)
    save_panels(joinpath(@__DIR__, "figures", name), panels...; kw...)
    println("\n  figure: examples/figures/$name")
end
