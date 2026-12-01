#!/usr/bin/env julia
# 03: the collision settings on one background
#
#   :langevin, D_sT > 0   drag and noise
#   :rta,      D_sT > 0   relaxation-time collisions with the same τ_n
#   D_sT → 0⁺             strong coupling, the local Jüttner distribution in the moving fluid
#   D_sT = 0              comoving, p = m·γ·v without thermal width
#   :none                 free streaming, constant momenta
#
# The last three are different limits.
#
#   julia --project=. examples/03_four_limits.jl
include(joinpath(@__DIR__, "example_common.jl"))

const M   = 1.5
const T   = 0.30
const DST = 0.11634
const N   = 100_000
const τ0, τf = 0.4, 6.0
const V   = 0.5                       # flow velocity beyond r = 6 fm

xg = collect(0.0:0.25:20.0)
tg = collect(τ0:0.1:(τf + 0.5))
Tf = fill(T, length(xg), length(tg))
Vf = [V * min(1.0, r / 6.0) for r in xg, _ in tg]

# every quark starts at r = 8 fm with 1 GeV along x in the rest frame of the fluid
x0 = zeros(2, N); x0[1, :] .= 8.0
p0 = zeros(2, N); p0[1, :] .= 1.0
rg = collect(0.0:0.5:20.0)
pg = collect(range(0.0, 10.0; length = 300))
dens = ones(length(pg), length(rg))

run(; kw...) = (Random.seed!(3); simulate_ensemble_bulk(CPUBackend(), rg, pg, dens, Tf, Vf, (xg, tg);
    x_init = x0, p_init = p0, N_particles = N, Δt = 1e-3, initial_time = τ0, final_time = τf,
    save_interval = (τf - τ0) / 20, m = M, dimensions = 2, proper_time_kicks = true, Tfo = 0.0, kw...))

# D_sT → 0⁺ is taken at 5·10⁻³, with a drag time of 0.016 fm that the step still resolves.
cases = [
    ("Langevin",                  (; DsT = DST)),
    ("relaxation time",           (; DsT = DST, collision_mode = :rta)),
    ("D_sT → 0⁺",                 (; DsT = 5e-3)),
    ("D_sT = 0",                  (; DsT = 0.0)),
    ("free streaming",            (; DsT = DST, collision_mode = :none)),
]

# Closed forms at flow velocity V. The runs have two momentum rows, so the equilibrium is 2-D. In the lab
# the quarks are distributed as f(p) d²p, which weights a rest-frame sample with E/E* = γ(1 + v·p_x*/E*).
γ         = 1 / sqrt(1 - V^2)
p_comov   = M * γ * V
p_free    = γ * (1.0 + V * sqrt(1 + M^2))
p_thermal = γ * V * (juttner_mean(p -> sqrt(p^2 + M^2), M, T, 2) + T)

println("closed forms for ⟨p_x⟩:")
@printf("  D_sT = 0         m·γ·v       %.5f GeV\n", p_comov)
@printf("  D_sT → 0⁺        γ·v(⟨E*⟩+T) %.5f GeV\n", p_thermal)
@printf("  free streaming               %.5f GeV\n\n", p_free)

results = map(cases) do (label, kw)
    t, mom, _ = run(; kw...)
    pxf = mom[end][1, :]
    @printf("%-18s ⟨p_x⟩ = %.5f GeV   sd(p_x) = %.5f GeV\n", label, mean(pxf), std(pxf))
    (collect(t), [mean(view(m, 1, :)) for m in mom], pxf)
end

if PLOTS
    lab = ["Langevin", "relaxation time", tex(raw"D_s T \rightarrow 0^{+}"), tex(raw"D_s T = 0"), "free streaming"]
    col = [BLUE, GOLD, PURPLE, BLACK, GREY]
    ls  = [:solid, :dash, :solid, :solid, :dash]
    pa = plot(; xlabel = tex(raw"\tau\ \ [\mathrm{fm}]"), ylabel = tex(raw"\langle p_x \rangle\ \ [\mathrm{GeV}]"),
              title = "mean momentum", ylims = (0.6, 2.4), legend = (0.58, 0.82))
    for k in 1:5
        plot!(pa, results[k][1], results[k][2]; c = col[k], ls = ls[k], label = lab[k])
    end
    # the boosted 2-D Jüttner, sampled
    J = juttner_sample(MersenneTwister(1), M, T, 2, 2_000_000)
    E = sqrt.(M^2 .+ vec(sum(abs2, J; dims = 1)))
    edges = range(-1.5, 4.0; length = 45)
    c, h = hist(γ .* (J[1, :] .+ V .* E), edges; w = 1 .+ V .* J[1, :] ./ E)
    pb = plot(c, h; c = BLACK, label = "boosted Jüttner", xlabel = tex(raw"p_x\ \ [\mathrm{GeV}]"),
              ylabel = tex(raw"(1/N)\, dN/dp_x\ \ [\mathrm{GeV}^{-1}]"),
              title = tex(raw"\mathrm{distribution\ at}\ \tau = 6\ \mathrm{fm}"), ylims = (0, 0.75), legend = :topright)
    for (k, m) in ((1, :circle), (2, :diamond), (3, :utriangle))
        _, hk = hist(results[k][3], edges)
        scatter!(pb, c[k:3:end], hk[k:3:end]; c = col[k], m = m, label = lab[k])
    end
    vline!(pb, [p_comov]; c = BLACK, lw = 1.6, ls = :dot, label = lab[4])
    vline!(pb, [p_free];  c = GREY,  lw = 1.6, ls = :dash, label = lab[5])
    save_example("03_four_limits.png", pa, pb)
end
