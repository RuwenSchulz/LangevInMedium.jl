#!/usr/bin/env julia
# 01: charm quarks relaxing in a uniform bath
#
# A box at fixed T without flow. All quarks start with p = 2.5 GeV along x. The run is compared with
# the equilibrium ⟨p²⟩, the relaxation rate of the current, the Jüttner distribution and the diffusion
# coefficient.
#
#   julia --project=. examples/01_uniform_bath.jl
include(joinpath(@__DIR__, "example_common.jl"))

const M   = 1.5        # charm mass [GeV]
const T   = 0.30       # temperature [GeV]
const DST = 0.11634    # D_s·T
const N   = 100_000

# D_s·T is the only transport coefficient. It fixes the drag time, and the relaxation time of the
# diffusion current follows from it.
τ_drag = tau_drag(T, M, DST)                 # m·D_sT/T² [fm]
η_D    = 1 / τ_drag
τ_n    = tau_n_main3(T, M, DST)              # τ_drag·K₃/K₂ [fm]
D_s    = DST / T * HBARC                     # [fm]
@printf("τ_drag = %.4f fm   τ_n = %.4f fm   D_s = %.5f fm\n\n", τ_drag, τ_n, D_s)

xg, tg, Tf, Vf = uniform_bath(T; τf = 26 * τ_drag)

# x_init and p_init give the particles directly, so the density below is not used.
x0 = zeros(2, N)
p0 = zeros(2, N); p0[1, :] .= 2.5
rg = collect(0.0:0.5:20.0)
pg = collect(range(0.0, 10.0; length = 300))
dens = ones(length(pg), length(rg))

tf = 25 * τ_drag
Random.seed!(1)
t, mom, pos = simulate_ensemble_bulk(CPUBackend(), rg, pg, dens, Tf, Vf, (xg, tg);
    x_init = x0, p_init = p0, N_particles = N,
    Δt = 0.01 * τ_drag,
    initial_time = 0.0, final_time = tf, save_interval = tf / 50,
    m = M, DsT = DST, Tfo = 0.0,
    dimensions = 2, momentum_dimensions = 3)
t = collect(t)

p2   = [mean(sum(abs2, m; dims = 1)) for m in mom]
px   = [mean(view(m, 1, :)) for m in mom]
sem  = [std(view(m, 1, :)) / sqrt(N) for m in mom]
msd  = [mean(sum(abs2, x .- pos[1]; dims = 1)) for x in pos]
p2eq = juttner_mean(p -> p^2, M, T, 3)

# At late times the current decays with the slowest rate of the Fokker–Planck operator. This is a few
# per cent below 1/τ_n, the rate at which a perturbation δf ∝ p·f_eq starts to decay.
λ = current_decay_rate(M, T) * η_D

# The moment equation d⟨p_x⟩/dt = −η_D⟨(m/E)p_x⟩ gives the rate with less noise than a fit to ln⟨p_x⟩.
rate(k) = (E = sqrt.(M^2 .+ vec(sum(abs2, mom[k]; dims = 1)));
           η_D * mean(M ./ E .* view(mom[k], 1, :)) / px[k])
kr  = findfirst(>=(3 * τ_drag), t)
dif = t .>= 12 * τ_drag
slope = (hcat(ones(sum(dif)), t[dif]) \ msd[dif])[2]

@printf("⟨p²⟩ at the end        %.4f GeV²    Jüttner   %.4f\n", p2[end], p2eq)
@printf("late current rate      %.4f fm⁻¹    slowest   %.4f    (1/τ_n = %.4f)\n", rate(kr), λ, 1 / τ_n)
@printf("⟨Δx²⟩ slope / 4        %.5f fm     D_s       %.5f\n", slope / 4, D_s)

if PLOTS
    x = t ./ τ_drag
    xlab = tex(raw"t / \tau_{\mathrm{drag}}")
    pa = plot([0, 25], [p2eq, p2eq]; c = BLACK, label = "equilibrium", xlabel = xlab,
              ylabel = tex(raw"\langle p^2 \rangle\ \ [\mathrm{GeV}^2]"), title = "mean momentum squared")
    scatter!(pa, x, p2; c = BLUE, label = "engine")

    up = 1:findfirst(px .< 4 .* sem)-1            # the current above its statistical error
    pb = plot(x[up], px[kr] .* exp.(-λ .* (t[up] .- t[kr])); c = BLACK, yscale = :log10, xlabel = xlab,
              ylabel = tex(raw"\langle p_x \rangle\ \ [\mathrm{GeV}]"), title = "current",
              label = "slowest rate")
    scatter!(pb, x[up], px[up]; c = BLUE, label = "engine")

    pmag = vec(sqrt.(sum(abs2, mom[end]; dims = 1)))
    c, h = hist(pmag, range(0, 4.5; length = 46))
    w(p) = p^2 * exp(-(sqrt(p^2 + M^2) - M) / T)
    Z, _ = quadgk(w, 0, Inf)
    q = range(0.03, 4.5; length = 300)
    pc = plot(q, w.(q) ./ Z; c = BLACK, yscale = :log10, ylims = (1e-3, 2), label = "Jüttner",
              xlabel = tex(raw"|p|\ \ [\mathrm{GeV}]"), ylabel = tex(raw"(1/N)\, dN/d|p|\ \ [\mathrm{GeV}^{-1}]"),
              title = "final distribution")
    scatter!(pc, c[h .> 1e-3], h[h .> 1e-3]; c = BLUE, label = "engine")

    k1 = findfirst(dif)
    pd = plot(x, msd[k1] .+ 4D_s .* (t .- t[k1]); c = BLACK, xlabel = xlab, ylims = (0, 3.3),
              ylabel = tex(raw"\langle \Delta x^2 \rangle\ \ [\mathrm{fm}^2]"), title = "mean-square displacement",
              label = tex(raw"\mathrm{slope}\ 4 D_s"))
    scatter!(pd, x, msd; c = BLUE, label = "engine")
    save_example("01_uniform_bath.png", pa, pb, pc, pd; ncol = 2)
end
