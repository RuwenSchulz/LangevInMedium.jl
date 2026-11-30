#!/usr/bin/env julia
# 03: the collision settings side by side on one background
#
#   :langevin, D_sT > 0     drag and noise, relaxes to the boosted Jüttner
#   :rta,      D_sT > 0     BGK with the same τ_n
#   D_sT = 0                comoving limit, every quark gets p = m·γ(r)·v(r) with no thermal width
#   D_sT → 0⁺               thermal comoving limit, the full Jüttner width stays
#   :none                   free streaming, the momenta are constant
#
# The last three are different limits. At D_sT = 0 the noise is absent from the start and the quark
# moves with the fluid. At D_sT → 0⁺ drag and noise keep the Einstein balance and the equilibrium is
# the local Jüttner, so ⟨p_x⟩ is 23 % larger on the flow plateau used here. Free streaming has to be
# requested with `collision_mode = :none`. The engine refuses m ≤ 0 and D_sT < 0.
#
#   julia --project=. examples/03_four_limits.jl
include(joinpath(@__DIR__, "example_common.jl"))

const M   = 1.5
const DST = 0.11634
const N   = 100_000
const τ0, τf = 0.4, 6.0
const V    = 0.5                      # flow plateau, so the closed forms are one-liners

# a bath at fixed T with a radial flow that saturates at V beyond r = 6 fm
xg = collect(0.0:0.25:20.0); tg = collect(τ0:0.1:(τf + 0.5))
Tf = fill(0.30, length(xg), length(tg))
Vf = [V * min(1.0, r / 6.0) for r in xg, _ in tg]

# every particle starts on the plateau at r = 8 fm with 1 GeV of LRF momentum along +x
x0 = zeros(2, N); x0[1, :] .= 8.0
p0 = zeros(2, N); p0[1, :] .= 1.0
rg = collect(0.0:0.5:20.0); pg = collect(range(0.0, 10.0; length = 300))
dens = ones(length(pg), length(rg))

run(; kw...) = (Random.seed!(3); simulate_ensemble_bulk(CPUBackend(), rg, pg, dens, Tf, Vf, (xg, tg);
    x_init = x0, p_init = p0, N_particles = N, Δt = 1e-3, initial_time = τ0, final_time = τf,
    save_interval = (τf - τ0) / 20, m = M, dimensions = 2, Tfo = 0.0, kw...))

# D_sT → 0⁺ is taken at D_sT = 10⁻³. There τ_drag = m·D_sT/T² is 3·10⁻³ fm and η_eff·Δt ≈ 0.3, so
# the step is resolved. At a much smaller D_sT the attenuation e^{−η_effΔt} vanishes and the OU step
# becomes a Gaussian redraw with variance T·E* at the energy of the previous step. Its fixed point
# differs from the Jüttner by ≈ 2 % in ⟨E*⟩.
cases = [
    ("Langevin  (D_sT = $DST)",     (; DsT = DST)),
    ("RTA/BGK   (D_sT = $DST)",     (; DsT = DST, collision_mode = :rta)),
    ("comoving  (D_sT = 0)",        (; DsT = 0.0)),
    ("D_sT → 0⁺ (D_sT = 1e-3)",     (; DsT = 1e-3)),
    ("free streaming (:none)",      (; DsT = DST, collision_mode = :none)),
]

# the closed forms on the plateau
γ    = 1 / sqrt(1 - V^2)
p_comov = M * γ * V                                    # cold comoving, p = m·γ·v
p_free  = γ * (1.0 + V * sqrt(1 + M^2))                # the initial momentum after the lab boost at t0
Ttot = 0.30
# These runs carry two momentum rows, the default when `momentum_dimensions` is not given. Their
# equilibrium is the 2-D Jüttner, so ⟨E*⟩ is its mean energy (d = 2). The 3-D value is 13 % larger.
p_thermal_comov = γ * V * juttner_mean(p -> sqrt(p^2 + M^2), M, Ttot, 2)   # γv⟨E*⟩

println("closed forms on the v = $V plateau:")
@printf("  cold comoving  m·γ·v            = %.5f GeV\n", p_comov)
@printf("  thermal comoving γ·v·⟨E*⟩       = %.5f GeV   (+%.1f %% over the cold one)\n",
        p_thermal_comov, 100 * (p_thermal_comov / p_comov - 1))
@printf("  free streaming (boosted IC)     = %.5f GeV\n\n", p_free)

results = Any[]
@printf("%-26s  %10s  %10s  %10s  %12s\n", "case", "⟨p_x⟩", "⟨|p|⟩", "sd(p_x)", "⟨v_x⟩ meas")
for (label, kw) in cases
    t, mom, pos = run(; kw...)
    t = collect(t)
    pxs = view(mom[end], 1, :)
    vx  = mean(pos[end][1, :] .- pos[end-1][1, :]) / (t[end] - t[end-1])
    @printf("%-26s  %10.5f  %10.5f  %10.5f  %12.5f\n",
            label, mean(pxs), mean(sqrt.(sum(abs2, mom[end]; dims = 1))), std(pxs), vx)
    push!(results, (label, t, [mean(view(m, 1, :)) for m in mom], mom[end]))
end

println("""

  · The comoving run sits on m·γ·v with sd(p_x) = 0. It has no thermal width.
  · The D_sT → 0⁺ run sits on γ·v·⟨E*⟩ and has the thermal width, which does not vanish with the
    drag time.
  · Free streaming keeps the boosted initial momentum and moves faster than the fluid.
  · Langevin and RTA both relax to the boosted Jüttner, with the same τ_n and different collision
    operators.

The comoving and the free-streaming run have no collision term that broadens a momentum. Every
particle starts at r = 8 fm with p_x = 1 GeV on the v = 0.5 plateau, so sd(p_x) = 0 at all times.
The right panel of the figure therefore shows the three runs that thermalise. They reach the same
Jüttner. The left panel shows all five.""")

if plots_on()
    pa = plot(; xlabel = "τ [fm]", ylabel = "⟨p_x⟩ [GeV]",
              title = "how the current relaxes")
    cols = [:steelblue, :seagreen, :black, :darkorange, :firebrick]
    for (k, (label, t, px, _)) in enumerate(results)
        plot!(pa, t, px; m = :circle, c = cols[k], label = label)
    end
    hline!(pa, [p_comov]; ls = :dash, c = :gray, label = "m·γ·v")
    hline!(pa, [p_free];  ls = :dot,  c = :gray, label = "boosted IC")
    # Only the runs with a collision term are drawn here. The comoving and the free-streaming run
    # still have a single momentum at the final time, so they have no distribution to plot.
    edges = range(0.0, 4.0; length = 45)
    pb = plot(; xlabel = "|p| [GeV]", ylabel = "density", yscale = :log10,
              title = "the final |p|: three collision operators, one Jüttner",
              titlefontsize = 10, ylims = (1e-3, 5), legend = :bottomleft, legendfontsize = 7)
    for k in (1, 2, 4)                                 # Langevin, RTA, DsT → 0⁺
        label, _, _, mf = results[k]
        c, h = hist(vec(sqrt.(sum(abs2, mf; dims = 1))), edges)
        keep = h .> 0                                  # no empty bins on the log axis
        plot!(pb, c[keep], h[keep]; c = cols[k], lw = 2, label = label)
    end
    savefig_ex(plot(pa, pb; layout = (1, 2), size = (1200, 460)), "03_four_limits.png")
end
