#!/usr/bin/env julia
# 02: charm in a cooling, expanding medium, and its p_T spectrum at freeze-out
#
# The quarks are sampled from an initial density with a hard p_T spectrum. The background is an analytic
# T(r, τ), v(r, τ) in place of a hydro output.
#
#   julia --project=. examples/02_expanding_medium.jl
include(joinpath(@__DIR__, "example_common.jl"))

const M   = 1.5
const TFO = 0.156          # freeze-out temperature [GeV]
const N   = 200_000
const τ0, τf = 0.4, 15.0

xg, tg, Tf, Vf = expanding_medium(; τ0 = τ0, τf = τf)

# initial phase-space density, density[p_index, r_index]
r_grid  = collect(range(0.0, 20.0; length = 150))
p_grid  = collect(range(0.0, 10.0; length = 300))
density = fonll_density(r_grid, p_grid; σ = 3.0)

Random.seed!(2)
t, mom, pos = simulate_ensemble_bulk(CPUBackend(), r_grid, p_grid, density, Tf, Vf, (xg, tg);
    N_particles = N, Δt = 5e-3, initial_time = τ0, final_time = τf, save_interval = 0.2,
    m = M,
    DsT_linear = true, DsT_slope = 1.765, DsT_offset = -0.159, Tfo = TFO,   # D_sT(T), linear in T
    dimensions = 2, momentum_dimensions = 3,
    cartesian_spatial_sampling = false,
    bjorken_redshift = true, bjorken_frame = :lab,
    proper_time_kicks = true)
t = collect(t)

# Freeze-out is the first snapshot at which the local temperature is below TFO. The crossing time is
# resolved to the save interval. Example 05 resolves it to the step.
temperature(r, τ) = LangevInMedium.KernelsCPU.interpolate_2d_cpu(xg, tg, Tf, r, τ)
frozen = falses(N)
pT_fo  = zeros(N)
τ_fo   = zeros(N)
for k in eachindex(t), i in 1:N
    frozen[i] && continue
    temperature(hypot(pos[k][1, i], pos[k][2, i]), t[k]) <= TFO || continue
    frozen[i] = true
    pT_fo[i]  = hypot(mom[k][1, i], mom[k][2, i])
    τ_fo[i]   = t[k]
end
pT0 = vec(sqrt.(sum(abs2, view(mom[1], 1:2, :); dims = 1)))
# quarks that start outside the hot region do not interact and are left out of both spectra
inside = frozen .& (τ_fo .> τ0)

@printf("frozen out: %.1f %%, of which %.1f %% start outside the hot region\n",
        100count(frozen) / N, 100count(frozen .& .!inside) / N)
@printf("mean p_T:   %.3f GeV initially, %.3f GeV at freeze-out\n", mean(pT0[inside]), mean(pT_fo[inside]))

if PLOTS
    edges = range(0.0, 6.0; length = 31)
    c, h0 = hist(pT0[inside], edges)
    _, h1 = hist(pT_fo[inside], edges)
    xlab = tex(raw"p_T\ \ [\mathrm{GeV}]")
    pa = plot(; yscale = :log10, ylims = (2e-3, 2), xlabel = xlab, legend = :bottomleft,
              ylabel = tex(raw"(1/N)\, dN/dp_T\ \ [\mathrm{GeV}^{-1}]"), title = "charm spectrum")
    plot!(pa, c, h0; c = GREY, label = "initial")
    plot!(pa, c, h1; c = BLUE, m = :circle, label = "freeze-out")
    pb = plot([0, 6], [1, 1]; c = GREY, lw = 1.2, label = "", xlabel = xlab, ylabel = "ratio",
              title = "freeze-out / initial", ylims = (0, 1.6))
    plot!(pb, c, h1 ./ h0; c = BLUE, m = :circle, label = "")
    save_example("02_expanding_medium.png", pa, pb)
end
