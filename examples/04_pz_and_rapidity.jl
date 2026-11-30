#!/usr/bin/env julia
# 04: the longitudinal momentum p_z*, its initialisation and the dN/dy kernel
#
# `momenta[3, :]` is p_z* = m_T sinh(y − η_s), the longitudinal momentum in the frame comoving with
# the Bjorken fluid at the particle's own space-time rapidity η_s. On a boost-invariant background
# η_s does not enter the equations of motion, so the engine does not need it. The example shows
#
#   1. `pz_init`, which fills row 3 at τ₀. `:thermal` (default) draws from the local Jüttner at fixed
#      p_T. `:comoving` sets p_z* = 0, because a quark produced at t = z = 0 that streams freely to
#      τ₀ arrives there with η_s = y.
#   2. `bjorken_redshift`, the free-streaming law dp_z*/dτ = −p_z*/τ between the kicks.
#   3. `track_eta_s`, which integrates dη_s/dτ = (1/τ)(p_z*/E*). With K = Δη_s + y* at freeze-out,
#      which does not depend on η_s(τ₀), dN/dy = ρ(η_s) ⊛ P(K). One boost-invariant run gives the
#      kernel for any production profile ρ.
#
#   julia --project=. examples/04_pz_and_rapidity.jl
include(joinpath(@__DIR__, "example_common.jl"))

const M   = 1.5
const DST = 0.11634
const N   = 100_000
const τ0, τf = 0.4, 12.0

xg, tg, Tf, Vf = bjorken_fireball(; τ0 = τ0, τf = τf)
r_grid = collect(range(0.0, 20.0; length = 150))
p_grid = collect(range(0.0, 10.0; length = 300))
density = fonll_density(r_grid, p_grid; σ = 3.0)

function go(pz_init)
    Random.seed!(4)
    simulate_ensemble_bulk(CPUBackend(), r_grid, p_grid, density, Tf, Vf, (xg, tg);
        N_particles = N, Δt = 5e-3, initial_time = τ0, final_time = τf, save_interval = 0.4,
        m = M, DsT = DST, dimensions = 2,
        # Polar inverse-CDF sampling. The Cartesian mode rejects in the whole disc, and its
        # acceptance for this narrow profile is only a few per cent.
        cartesian_spatial_sampling = false,
        momentum_dimensions = 3,       # adds row 3
        pz_init          = pz_init,    # how row 3 is filled at τ₀
        bjorken_redshift = true,       # how it evolves between the kicks
        track_eta_s      = true,       # adds the η_s history as a fourth return value
        proper_time_kicks = true, Tfo = 0.156)
end

println("--- the two initialisations of row 3 ---")
res = Dict{Symbol,Any}()
for mode in (:thermal, :comoving)
    t, mom, pos, eta = go(mode)        # the fourth element exists with track_eta_s = true
    t = collect(t)
    pz2  = [mean(view(m, 3, :) .^ 2) for m in mom]
    pT2  = [mean(sum(abs2, view(m, 1:2, :); dims = 1)) for m in mom]
    res[mode] = (t, pz2, pT2, mom, eta)
    @printf("  pz_init = %-9s ⟨p_z*²⟩(τ₀) = %.5f GeV²   ⟨p_z*²⟩/(⟨p_T²⟩/2) at τ₀ = %.3f\n",
            mode, pz2[1], pz2[1] / (pT2[1] / 2))
end
println("""
  With `:thermal` the quark starts in longitudinal equilibrium while its p_T is much harder than the
  bath, so the ratio above is well below 1. With `:comoving` it starts at p_z* = 0, which is the
  production kinematics. The drag time at T ≈ 0.5 GeV is ≈ 0.1 fm, so the two agree after about
  1 fm and the choice moves the freeze-out spectrum by less than a per cent.""")

t_th, pz2_th, _, mom_th, eta_th = res[:thermal]
t_co, pz2_co, _, mom_co, eta_co = res[:comoving]
@printf("\n  ⟨p_z*²⟩ at τ = %.1f fm:  thermal %.5f   comoving %.5f   (differ by %.1f %%)\n",
        t_th[end], pz2_th[end], pz2_co[end], 100 * abs(pz2_co[end] / pz2_th[end] - 1))

# --- the rapidity kernel ---
# The engine returns the change Δη_s, accumulated from zero, because the production value η_s(τ₀) does
# not enter the dynamics. The kernel variable is
#       K = Δη_s + y*,      y* = atanh(p_z*/E*) at freeze-out.
# K does not depend on η_s(τ₀), so dN/dy = ρ(η_s) ⊛ P(K) for any production profile ρ. This example
# evaluates it at the final time of the run.
for (name, mom, eta) in (("thermal", mom_th, eta_th), ("comoving", mom_co, eta_co))
    mf = mom[end]
    E★ = sqrt.(M^2 .+ vec(sum(abs2, mf; dims = 1)))
    y★ = atanh.(clamp.(view(mf, 3, :) ./ E★, -0.999999, 0.999999))
    K  = eta[end] .+ y★
    @printf("  %-9s kernel: ⟨Δη_s⟩ = %+.5f, sd = %.4f | ⟨y*⟩ = %+.5f, sd = %.4f | ⟨K⟩ = %+.5f, sd(K) = %.4f\n",
            name, mean(eta[end]), std(eta[end]), mean(y★), std(y★), mean(K), std(K))
end
println("""
  ⟨K⟩ ≈ 0, and sd(K) is the rapidity smearing of a quark produced at η_s. The dynamics does not read
  η_s, so `track_eta_s` leaves momenta and positions bit-identical.""")

if plots_on()
    pa = plot(t_th, pz2_th; m = :circle, c = :steelblue, xlabel = "τ [fm]",
              ylabel = "⟨p_z*²⟩ [GeV²]", label = "pz_init = :thermal",
              title = "the two initialisations are forgotten")
    plot!(pa, t_co, pz2_co; m = :square, c = :firebrick, label = "pz_init = :comoving")
    edges = range(-2.5, 2.5; length = 60)
    pb = plot(; xlabel = "K = Δη_s + y*", ylabel = "density", title = "the dN/dy kernel P(K)")
    for (name, mom, eta, col) in (("thermal", mom_th, eta_th, :steelblue),
                                  ("comoving", mom_co, eta_co, :firebrick))
        mf = mom[end]
        E★ = sqrt.(M^2 .+ vec(sum(abs2, mf; dims = 1)))
        K  = eta[end] .+ atanh.(clamp.(view(mf, 3, :) ./ E★, -0.999999, 0.999999))
        c, h = hist(K, edges)
        plot!(pb, c, h; c = col, label = name)
    end
    savefig_ex(plot(pa, pb; layout = (1, 2), size = (1200, 460)), "04_pz_and_rapidity.png")
end
