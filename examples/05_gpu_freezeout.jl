#!/usr/bin/env julia
# 05: freeze-out capture on the GPU
#
# With `freezeout_capture = true` each quark records its state when its local temperature first drops
# below Tfo. The run returns (pos, mom, tau, flag) instead of the histories, so the memory grows with N
# and no longer with the number of snapshots. The crossing is interpolated within the step. The quarks
# are propagated to the end of the run and can cross the surface again.
#
# Without a GPU the script runs on the CPU without the capture.
#
#   julia --project=. examples/05_gpu_freezeout.jl
include(joinpath(@__DIR__, "example_common.jl"))

const M   = 1.5
const DST = 0.11634
const TFO = 0.156
const τ0, τf = 0.4, 14.9

const GPU = try
    @eval using CUDA
    Base.invokelatest(() -> CUDA.functional())
catch
    false
end
const N = GPU ? 500_000 : 50_000

xg, tg, Tf, Vf = expanding_medium(; τ0 = τ0, τf = τf)
r_grid  = collect(range(0.0, 20.0; length = 150))
p_grid  = collect(range(0.0, 10.0; length = 300))
density = fonll_density(r_grid, p_grid; σ = 3.0)

settings = (; N_particles = N, Δt = 5e-3, initial_time = τ0, final_time = τf, save_interval = 0.5,
              m = M, DsT = DST, Tfo = TFO, dimensions = 2, momentum_dimensions = 3,
              cartesian_spatial_sampling = false,
              bjorken_redshift = true, bjorken_frame = :lab, proper_time_kicks = true)

"Panels of the captured state: the p_T spectrum, the crossing times and the freeze-out surface."
function panels(fo)
    ok = findall((fo.flag .> 0) .& (fo.tau .> τ0))        # without the quarks that start outside
    pT = hypot.(fo.mom[1, ok], fo.mom[2, ok])
    r  = hypot.(fo.pos[1, ok], fo.pos[2, ok])
    c, h = hist(pT, range(0.0, 6.0; length = 31))
    pa = plot(c, h; c = BLUE, m = :circle, yscale = :log10, ylims = (2e-3, 2), label = "", title = "charm at freeze-out",
              xlabel = tex(raw"p_T\ \ [\mathrm{GeV}]"), ylabel = tex(raw"(1/N)\, dN/dp_T\ \ [\mathrm{GeV}^{-1}]"))
    c, h = hist(fo.tau[ok], range(τ0, τf; length = 60))
    pb = plot(c, h; c = BLUE, label = "", title = "freeze-out time", xlabel = tex(raw"\tau\ \ [\mathrm{fm}]"),
              ylabel = tex(raw"(1/N)\, dN/d\tau\ \ [\mathrm{fm}^{-1}]"))
    few = 1:max(1, length(ok) ÷ 1500):length(ok)
    pc = scatter(r[few], fo.tau[ok][few]; c = BLUE, ms = 2, label = "", title = "freeze-out surface",
                 xlabel = tex(raw"r\ \ [\mathrm{fm}]"), ylabel = tex(raw"\tau\ \ [\mathrm{fm}]"))
    pa, pb, pc
end

Random.seed!(5)
if GPU
    fo = Base.invokelatest(simulate_ensemble_bulk, GPUBackend(), r_grid, p_grid, density, Tf, Vf, (xg, tg);
                           freezeout_capture = true, settings...)
    ok = fo.flag .> 0
    snapshots = floor(Int, (τf - τ0) / settings.save_interval) + 1
    @printf("crossed T = %.3f GeV: %.1f %%   mean τ = %.2f fm\n", TFO, 100count(ok) / N, mean(fo.tau[ok]))
    @printf("memory: %.1f MB captured, %.1f MB for the history\n", 7 * 8N / 2^20, 5 * 8N * snapshots / 2^20)
    PLOTS && save_example("05_gpu_freezeout.png", panels(fo)...)
else
    println("no GPU, running on the CPU without the capture")
    t, mom, _ = simulate_ensemble_bulk(CPUBackend(), r_grid, p_grid, density, Tf, Vf, (xg, tg); settings...)
    @printf("mean p_T at τ = %.1f fm: %.3f GeV\n", last(t), mean(hypot.(mom[end][1, :], mom[end][2, :])))
end
