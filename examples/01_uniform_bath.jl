#!/usr/bin/env julia
# 01: thermalisation in a uniform bath
#
# The smallest complete setup. A box at fixed T with no flow, and charm quarks that all start at
# |p| = 2.5 GeV. The run checks four closed forms: the Jüttner ⟨p²⟩, the ℓ=1 decay rate
# (K₂/K₃)·η_D, the Jüttner momentum distribution and the mean-square displacement slope 2·d·D_s.
#
#   julia --project=. examples/01_uniform_bath.jl
#   LIM_NOPLOT=1 julia --project=. examples/01_uniform_bath.jl      numbers only
include(joinpath(@__DIR__, "example_common.jl"))
using QuadGK

const M   = 1.5        # charm mass [GeV]
const T   = 0.30       # bath temperature [GeV]
const DST = 0.11634    # D_s·T, dimensionless
const N   = 100_000

# --- transport coefficients ---
# The engine takes one coefficient, D_sT. The Einstein relation fixes the drag and the noise,
#     τ_drag = m·D_sT/T²   [fm]        η_D = 1/τ_drag          κ = 2mT·η_D
# and the diffusion-current relaxation time follows as τ_n = τ_drag·K₃/K₂ (`tau_n_main3`). The drag
# must be built from `tau_drag`. Using `tau_n_main3` there makes D_s too large by K₃/K₂.
τ_drag = tau_drag(T, M, DST)
η_D    = 1 / τ_drag
τ_n    = tau_n_main3(T, M, DST)
D_s    = (DST / T) * HBARC                       # [fm], the spatial diffusion coefficient
@printf("bath: T = %.2f GeV, m = %.1f GeV, z = m/T = %.2f, D_sT = %.5f\n", T, M, M / T, DST)
@printf("  τ_drag = %.4f fm   η_D = %.4f fm⁻¹   τ_n = τ_drag·K₃/K₂ = %.4f fm   D_s = %.5f fm\n\n",
        τ_drag, η_D, τ_n, D_s)

xg, tg, Tf, Vf = uniform_bath(T; τf = 26 * τ_drag)   # the table must outlast the run

# --- initial condition ---
# `x_init`/`p_init` inject the particles directly and bypass the sampler. `p_init` is a
# local-rest-frame momentum and the engine applies the lab boost at t0. This bath does not flow, so
# the two frames coincide. All particles start with p = 2.5 GeV along +x, which is far from
# equilibrium and carries a current, so both the isotropisation and the current decay are visible.
x0 = zeros(2, N)
p0 = zeros(2, N); p0[1, :] .= 2.5

tf   = 25 * τ_drag                               # long enough for a clean diffusive window
rg   = collect(0.0:0.5:20.0)                     # unused (x_init bypasses the sampler)
pg   = collect(range(0.0, 10.0; length = 300))
dens = ones(length(pg), length(rg))

Random.seed!(1)                                  # makes the CPU path bit-reproducible
t, mom, pos = simulate_ensemble_bulk(CPUBackend(), rg, pg, dens, Tf, Vf, (xg, tg);
    x_init      = x0,
    p_init      = p0,
    N_particles = N,
    Δt          = 0.01 * τ_drag,                 # η_DΔt = 0.01 ⇒ the propagator bias is ≈ 0.1 %
    initial_time = 0.0,
    final_time  = tf,
    save_interval = tf / 30,
    m           = M,
    DsT         = DST,
    dimensions  = 2,                             # transverse plane
    momentum_dimensions = 3,                     # three momentum rows, see below
    Tfo         = 0.0)

# --- momentum_dimensions = 3 on a 2-D plane ---
# `dimensions` sets the number of position components. With 2-D momenta the ensemble relaxes to the
# 2-D Jüttner, whose ℓ=1 rate λ₁η_D differs from the 3-D K₂/K₃·η_D by 5–12 % over z = 3.5–10. The
# hydrodynamic coefficients (τ_n = D_s z K₃/K₂, κ) are the 3-D ones, so the momenta need three rows.
t = collect(t)
p2  = [mean(sum(abs2, m; dims = 1)) for m in mom]
px  = [mean(view(m, 1, :)) for m in mom]
p2eq = juttner_mean(p -> p^2, M, T, 3)
K2K3 = Bessels.besselkx(2, M / T) / Bessels.besselkx(3, M / T)

# ⟨p²⟩ relaxes to the Jüttner value and the current ⟨p_x⟩ decays at λ₁η_D = (K₂/K₃)η_D.
sel = px .> 0.10 * px[1]
c   = hcat(ones(sum(sel)), t[sel]) \ log.(px[sel])
rate_fit = -c[2]
# The rate is estimated in two ways.
#   1. The fitted slope of ln⟨p_x⟩. It accumulates the kick noise, with a floor of
#      ≈ 2.4 %·√(10⁶/N), which is ±7.6 % at N = 10⁵.
#   2. The moment equation d⟨p_x⟩/dt = −η_D⟨(m/E)p_x⟩, which gives rate(t) = η_D⟨(m/E)p_x⟩/⟨p_x⟩.
#      Both sums run over the same particles, so most of the noise cancels. The ratio equals λ₁η_D
#      once δf has relaxed onto the ℓ=1 eigenmode.
# In this initial condition every particle has the same energy, so the second estimator starts at
# η_D·m/E(p₀) and climbs to λ₁η_D as the ensemble spreads.
rate_inst(k) = begin
    Ek = sqrt.(M^2 .+ vec(sum(abs2, mom[k]; dims = 1)))
    η_D * mean((M ./ Ek) .* view(mom[k], 1, :)) / mean(view(mom[k], 1, :))
end
floor_pct = 2.4 * sqrt(1e6 / N)
# Standard error of ⟨p_x⟩ per snapshot, drawn as the shaded band in the figure. Below it the current
# is lost in the statistical noise.
sem_px = [std(view(m, 1, :)) / sqrt(N) for m in mom]

println("--- relaxation ---")
@printf("  ⟨p²⟩:  %.4f → %.4f GeV²   (Jüttner ⟨p²⟩ = %.4f, off by %+.2f %%)\n",
        p2[1], p2[end], p2eq, 100 * (p2[end] / p2eq - 1))
println("  ℓ=1 instantaneous rate η_D⟨(m/E)p_x⟩/⟨p_x⟩, approaching λ₁η_D = $(round(K2K3 * η_D; digits = 4)) fm⁻¹:")
for k in (1, 2, 3, 5, 8)
    @printf("      t/τ_drag = %5.2f   rate = %.4f fm⁻¹  (%+6.2f %% of λ₁η_D)\n",
            t[k] / τ_drag, rate_inst(k), 100 * (rate_inst(k) / (K2K3 * η_D) - 1))
end
@printf("  ℓ=1 rate, fitted slope of ln⟨p_x⟩ over the window = %.4f fm⁻¹  (%+.1f %%, noise floor ±%.1f %% at N = %d)\n",
        rate_fit, 100 * (rate_fit / (K2K3 * η_D) - 1), floor_pct, N)

# --- mean-square displacement, slope = 2·d·D_s ---
msd = [mean(sum(abs2, x .- pos[1]; dims = 1)) for x in pos]
dif = t .>= 12 * τ_drag                          # well past the ballistic stage
cd  = hcat(ones(sum(dif)), t[dif]) \ msd[dif]
@printf("  MSD slope / 4 = %.5f fm   vs D_s = D_sT/T·ħc = %.5f fm   (%.2f %%)\n\n",
        cd[2] / 4, D_s, 100 * (cd[2] / 4 / D_s - 1))

if plots_on()
    pmag = vec(sqrt.(sum(abs2, mom[end]; dims = 1)))
    ref  = vec(sqrt.(sum(abs2, juttner_sample(MersenneTwister(7), M, T, 3, N); dims = 1)))
    edges = range(0, 4.5; length = 60)
    c1, h1 = hist(pmag, edges); _, h2 = hist(ref, edges)
    pa = plot(t ./ τ_drag, p2; m = :circle, c = :steelblue, xlabel = "t / τ_drag",
              ylabel = "⟨p²⟩ [GeV²]", label = "engine", title = "isotropisation")
    hline!(pa, [p2eq]; ls = :dash, c = :black, label = "Jüttner ⟨p²⟩")
    # The current decays exponentially until it reaches its standard error, drawn as a band, so the
    # rate is fitted only over `sel` (⟨p_x⟩ above 10 % of its initial value). The axis stops a factor
    # 3 below the band. The first snapshot is left out of the minimum because the initial condition
    # is a δ-function in p and sem_px[1] = 0.
    pxlo = minimum(@view sem_px[2:end]) / 3
    pb = plot(t ./ τ_drag, max.(px, pxlo); m = :circle, c = :firebrick, yscale = :log10,
              xlabel = "t / τ_drag", ylabel = "⟨p_x⟩ [GeV]", label = "engine",
              title = "ℓ=1 current decay", ylims = (pxlo, 6 * px[1]), legend = :topright)
    plot!(pb, t ./ τ_drag, sem_px; fillrange = pxlo, fillalpha = 0.2, fillcolor = :gray,
          lc = :gray, ls = :dot, lw = 1, label = "noise floor (SEM, N = $N)")
    vspan!(pb, [0.0, maximum(t[sel]) / τ_drag]; fillalpha = 0.10, fillcolor = :steelblue,
           lc = :transparent, label = "rate fitted here")
    plot!(pb, t ./ τ_drag, px[1] .* exp.(-K2K3 * η_D .* t); ls = :dash, c = :black,
          label = "exp(−(K₂/K₃)η_D t)")
    pc = plot(c1, max.(h1, 1e-4); m = :circle, c = :steelblue, yscale = :log10,
              xlabel = "|p| [GeV]", ylabel = "density", label = "engine, final",
              title = "equilibrium shape", ylims = (1e-3, 3))
    plot!(pc, c1, max.(h2, 1e-4); ls = :dash, c = :black, label = "exact Jüttner")
    pd = plot(t, msd; m = :circle, c = :seagreen, xlabel = "t [fm]", ylabel = "⟨Δx²⟩ [fm²]",
              label = "engine", title = "ballistic → diffusive")
    plot!(pd, t[dif], cd[1] .+ cd[2] .* t[dif]; ls = :dash, c = :black,
          label = @sprintf("fit slope/4 = %.4f fm (D_s = %.4f)", cd[2] / 4, D_s))
    savefig_ex(plot(pa, pb, pc, pd; layout = (2, 2), size = (1150, 820)), "01_uniform_bath.png")
end
