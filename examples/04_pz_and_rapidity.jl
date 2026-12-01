#!/usr/bin/env julia
# 04: the longitudinal momentum and the rapidity
#
# With `momentum_dimensions = 3` the third momentum row is p_z* = m_T sinh(y − η_s), the longitudinal
# momentum in the frame that moves with the Bjorken flow at the space-time rapidity of the quark. On a
# boost-invariant background η_s does not enter the equations of motion. The run shows
#
#   pz_init            how the row is filled at τ₀, :thermal or :comoving (p_z* = 0)
#   bjorken_redshift   dp_z/dτ = −p_z/τ between the kicks
#   track_eta_s        the change Δη_s of each quark, as a fourth return value
#
# K = Δη_s + y* at freeze-out does not depend on η_s(τ₀), so the rapidity spectrum for any production
# profile ρ(η_s) is its convolution with P(K).
#
#   julia --project=. examples/04_pz_and_rapidity.jl
include(joinpath(@__DIR__, "example_common.jl"))

const M   = 1.5
const DST = 0.11634
const N   = 100_000
const τ0, τf = 0.4, 12.0

xg, tg, Tf, Vf = expanding_medium(; τ0 = τ0, τf = τf)
r_grid  = collect(range(0.0, 20.0; length = 150))
p_grid  = collect(range(0.0, 10.0; length = 300))
density = fonll_density(r_grid, p_grid; σ = 3.0)

function run(pz_init)
    Random.seed!(4)
    t, mom, _, eta = simulate_ensemble_bulk(CPUBackend(), r_grid, p_grid, density, Tf, Vf, (xg, tg);
        N_particles = N, Δt = 5e-3, initial_time = τ0, final_time = τf, save_interval = 0.1,
        m = M, DsT = DST, Tfo = 0.156,
        dimensions = 2, momentum_dimensions = 3,
        cartesian_spatial_sampling = false,
        pz_init = pz_init, track_eta_s = true,
        bjorken_redshift = true, bjorken_frame = :lab,
        proper_time_kicks = true)
    E = sqrt.(M^2 .+ vec(sum(abs2, mom[end]; dims = 1)))
    K = eta[end] .+ atanh.(mom[end][3, :] ./ E)
    (collect(t), [mean(abs2, view(m, 3, :)) for m in mom], K)
end

res = Dict(mode => run(mode) for mode in (:thermal, :comoving))
for mode in (:thermal, :comoving)
    t, pz2, K = res[mode]
    @printf("%-9s  ⟨p_z*²⟩ = %.4f GeV² at τ₀, %.4f at %.0f fm    sd(K) = %.4f\n",
            mode, pz2[1], pz2[end], t[end], std(K))
end

if PLOTS
    style = ((:thermal, BLUE, :solid), (:comoving, GOLD, :dash))
    pa = plot(; xlabel = tex(raw"\tau\ \ [\mathrm{fm}]"), title = "longitudinal momentum", xlims = (0, 6),
              ylabel = tex(raw"\langle p_z^{*2} \rangle\ \ [\mathrm{GeV}^2]"))
    pb = plot(; xlabel = tex(raw"K = \Delta\eta_s + y^{*}"), ylabel = tex(raw"P(K)"), title = "rapidity kernel")
    for (mode, col, ls) in style
        t, pz2, K = res[mode]
        plot!(pa, t, pz2; c = col, ls = ls, label = "pz_init = :$mode")
        c, h = hist(K, range(-2.5, 2.5; length = 60))
        plot!(pb, c, h; c = col, ls = ls, label = ":$mode")
    end
    save_example("04_pz_and_rapidity.png", pa, pb)
end
