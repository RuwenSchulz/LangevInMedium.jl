#=
   test_proper_time_kicks.jl: the proper-time kick in a uniformly flowing medium.

   A uniformly flowing medium in equilibrium carries zero Landau diffusion current for any LRF-isotropic f.
   The kick over the lab step Δt violates this: its stationary state is f_J/(γ(1+v v_r)), with ν^r/n = −0.075
   by quadrature at u^r = 0.5, T = 300 MeV, charm. With `proper_time_kicks = true` the same setup gives
   ν^r/n ≈ 0.

   Gates:  P1  flag off gives the artifact (−0.075 ± 20 %)
           P2  flag on removes it (|ν^r/n| < 0.012)
           P3  the LRF momentum width agrees to 3 % in both modes
           P4, P5  as P1, P2 with three momentum rows and the Bjorken redshift

   Run: julia --project=. test/test_proper_time_kicks.jl
=#

using LangevInMedium, Random, Statistics, Printf

const M = 1.5; const T0 = 0.300; const UR = 0.5
const V = UR / sqrt(1 + UR^2); const γV = sqrt(1 + UR^2)
const DST = 0.01                       # drag time ≈ 0.03 fm/c, so stationary long before t_f
const N = 400_000

function sample_lrf_juttner(rng, N)    # 2-D Jüttner, rejection in |k|
    p = zeros(2, N); kmax = 6.0
    fmax = maximum(k * exp(-(sqrt(k^2 + M^2) - M) / T0) for k in 0:0.01:kmax)
    i = 1
    while i <= N
        k = kmax * rand(rng); φ = 2π * rand(rng)
        if rand(rng) * fmax < k * exp(-(sqrt(k^2 + M^2) - M) / T0)
            p[1, i] = k * cos(φ); p[2, i] = k * sin(φ); i += 1
        end
    end
    p
end

function run_case(; proper::Bool, pdim::Int = 2)
    rng = MersenneTwister(20260825)
    # bjorken_redshift (pdim = 3) needs initial_time > 0
    t0 = pdim == 3 ? 0.4 : 0.0
    xgrid = collect(0.0:0.5:30.0); tgrid = collect(t0:0.1:(t0 + 2.0))
    Tf = fill(T0, length(xgrid), length(tgrid)); Vf = fill(V, length(xgrid), length(tgrid))
    # annulus r ∈ [3, 5], uniform in area
    x = zeros(2, N)
    for i in 1:N
        r = sqrt(9 + 16 * rand(rng)); φ = 2π * rand(rng)
        x[1, i] = r * cos(φ); x[2, i] = r * sin(φ)
    end
    p = sample_lrf_juttner(rng, N)
    Random.seed!(4242)
    _, moms, poss = simulate_ensemble_bulk(CPUBackend(), nothing, nothing, nothing,
        Tf, Vf, (xgrid, tgrid);
        N_particles = N, Δt = 0.002, initial_time = t0, final_time = t0 + 1.0,
        save_interval = 0.5, m = M, DsT = DST, dimensions = 2,
        momentum_dimensions = pdim == 3 ? 3 : 0, bjorken_redshift = (pdim == 3),
        x_init = x, p_init = p, proper_time_kicks = proper)
    pm = moms[end]; xm = poss[end]
    # estimator on one global bin: Jτ ∝ Σ1, J^r ∝ Σ (p·r̂)/E_lab
    s_v = 0.0; nn = 0
    for i in 1:N
        r = sqrt(xm[1, i]^2 + xm[2, i]^2); r < 1e-9 && continue
        p2 = 0.0
        for d in 1:size(pm, 1)
            p2 += pm[d, i]^2
        end
        E = sqrt(p2 + M^2)
        s_v += (pm[1, i] * xm[1, i] + pm[2, i] * xm[2, i]) / (E * r)
        nn += 1
    end
    vbar = s_v / nn
    # Landau projection: n = u^τ⟨1⟩ − u^r⟨v⟩, ν^r = ⟨v⟩ − n·u^r
    ur = γV * V
    nL2 = γV - ur * vbar
    νr = vbar - nL2 * ur
    # LRF width: boost each momentum to the fluid frame and take the variance
    s2 = 0.0
    for i in 1:N
        r = sqrt(xm[1, i]^2 + xm[2, i]^2); r < 1e-9 && continue
        rx, ry = xm[1, i] / r, xm[2, i] / r
        pr = pm[1, i] * rx + pm[2, i] * ry; pt = -pm[1, i] * ry + pm[2, i] * rx
        E = sqrt(pm[1, i]^2 + pm[2, i]^2 + M^2)
        prs = γV * (pr - V * E)
        s2 += (prs^2 + pt^2) / 2
    end
    (; w = νr / nL2, Teff = s2 / nn / M)   # nonrel width proxy ⟨k²⟩/2 per dof ≈ M·T_eff
end

function main()
    println("boost-case gate: T = $(T0), u^r = $(UR) (v = $(round(V, digits = 4))), DsT = $(DST), N = $N")
    off = run_case(proper = false)
    on  = run_case(proper = true)
    ok = true
    g(nm, c, det) = (println("  ", nm, "  ", c ? "PASS" : "FAIL", "  ", det); ok &= c)
    g("P1 lab-Δt kick gives the artifact", abs(off.w - (-0.075)) < 0.015,
      @sprintf("ν^r/n = %+.4f (quadrature −0.075)", off.w))
    g("P2 proper-time kick removes it", abs(on.w) < 0.012, @sprintf("ν^r/n = %+.4f", on.w))
    g("P3 widths unchanged", abs(off.Teff / on.Teff - 1) < 0.03,
      @sprintf("⟨k²⟩/2M: off %.4f  on %.4f", off.Teff, on.Teff))
    # three momentum rows and the Bjorken redshift
    off3 = run_case(proper = false, pdim = 3)
    on3  = run_case(proper = true,  pdim = 3)
    g("P4 pdim=3 + redshift, flag off", off3.w < -0.05,
      @sprintf("ν^r/n = %+.4f", off3.w))
    g("P5 pdim=3 + redshift, flag on", abs(on3.w) < 0.012, @sprintf("ν^r/n = %+.4f", on3.w))
    println(ok ? "ALL GATES PASS" : "GATE FAILURE")
    exit(ok ? 0 : 1)
end

main()
