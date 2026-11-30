#!/usr/bin/env julia
# bench_accuracy.jl: the systematic error of the engine as a function of the step size
#
# `bench_physics_gates.jl` (d) only checks that the Δt bias stays below 1.5 %. This script measures
# its order and its coefficient. Every quantity is a stationary average, so it is averaged over time
# as well as over particles. With snapshots one drag time apart over NTAU drag times the effective
# ensemble is N·NTAU, which resolves the O(ηΔt) bias down to ηΔt ≈ 0.01.
#
#   (A) stationary ⟨p²⟩ against the d-dimensional Jüttner moment, relativistic with 2 and 3 rows. The
#       Galilean branch is the control. Its propagator is exact at any Δt, so a slope there would
#       come from the measurement.
#   (B) D_s from the MSD slope against D_s = D_sT/T·ħc.
#   (C) the ℓ=1 (diffusion-current) rate against λ₁η_D, quoted with its noise floor.
#   (D) the RTA/BGK rate against 1/τ_n at five step sizes.
#
# (A) and (B) fit log|bias| against log Δt and print the order and the coefficient, so a required
# accuracy gives a required Δt through |bias| ≈ C·(ηΔt)^order.
#
#   julia --project=. bench/bench_accuracy.jl
#   LIM_BENCH_QUICK=1 ...      fewer step sizes and smaller ensembles (about ¼ of the wall time)
include(joinpath(@__DIR__, "bench_common.jl"))
using QuadGK, Bessels, Dates

const QUICK = get(ENV, "LIM_BENCH_QUICK", "0") == "1"
const M, DST = 1.5, 0.11634
const TBATH  = 0.30

eta_drag(T) = (T^2 / (M * DST)) / HBARC          # fm⁻¹, the Einstein drag
ds_fm(T)    = (DST / T) * HBARC                  # fm, D_s = D_sT/T [GeV⁻¹] → fm
K2K3(z)     = Bessels.besselkx(2, z) / Bessels.besselkx(3, z)
lam1(T, d)  = jmean(p -> (M / sqrt(p^2 + M^2)) * p^2, M, T, d) / jmean(p -> p^2, M, T, d)

const ETA  = eta_drag(TBATH)
const TAUD = 1 / ETA
const ETADT = QUICK ? (0.16, 0.08, 0.04) : (0.16, 0.08, 0.04, 0.02, 0.01)

"Fit log|y| = a + order·log(x). Returns (order, C) with |y| ≈ C·x^order."
function fit_order(x, y)
    a = hcat(ones(length(x)), log.(x)) \ log.(abs.(y))
    (a[2], exp(a[1]))
end

"""
Stationary run in a uniform bath. It starts from the Jüttner (rejection sampler), discards the first
`burn` drag times and returns the snapshots after it. Snapshots one drag time apart are nearly
independent, so N_eff ≈ N × (number kept).
"""
function stationary_run(T, dt; N, ntau, burn, pdim, rel, seed, kw...)
    tf = ntau * TAUD
    P = rel ? juttner_sample(MersenneTwister(seed), M, T, pdim, N) :
              sqrt(M * T) .* randn(MersenneTwister(seed), pdim, N)
    xg, tg, Tf, Vf = box_fields(T; tf = tf)
    # Save every drag time. `p_init` has `dimensions` rows, so it gets the transverse pair and the
    # engine adds p_z when pdim = 3.
    p0 = pdim == 3 ? P[1:2, :] : P
    tt, mm, xx = run_fields(CPUBackend(), xg, tg, Tf, Vf; M, DsT = DST, N, dt, tfinal = tf,
        save = TAUD, x0 = zeros(2, N), p0 = p0, seed = seed + 1, relativistic = rel,
        momentum_dimensions = pdim, kw...)
    keep = findall(>=(first(tt) + burn * TAUD), collect(tt))
    tt, mm, xx, keep
end

println("LangevInMedium, accuracy as a function of Δt   ($(Dates.format(now(), "yyyy-mm-dd HH:MM")), Julia $(VERSION))")
println("bath T = $TBATH GeV, m = $M GeV, D_sT = $DST  ⇒  η_D = $(fmt(ETA; d=4)) fm⁻¹, τ_drag = $(fmt(TAUD; d=4)) fm")
println("typical runs use Δt ≈ 1e-3…5e-3 fm, i.e. ηΔt ≈ $(fmt(ETA*1e-3; d=5))…$(fmt(ETA*5e-3; d=4))\n")

# --- (A) stationary ⟨p²⟩ ---
# Every Δt starts from the same seeded Jüttner draw. Its finite-N deviation from the exact moment
# (≈ 1 SEM) is common to all columns, so it shifts a row by a constant and cancels in the
# Δt-dependence. The Galilean control shows that constant. Subtract it before quoting an absolute
# relativistic bias.
println("--- (A) stationary ⟨p²⟩ vs the exact Jüttner moment ---")
let N = QUICK ? 20_000 : 50_000, ntau = QUICK ? 40 : 120, burn = 5
    for (rel, pdim) in ((true, 2), (true, 3), (false, 2))
        ref  = rel ? jmean(p -> p^2, M, TBATH, pdim) : pdim * M * TBATH
        bias = Float64[]
        for x in ETADT
            dt = x / ETA
            _, mm, _, keep = stationary_run(TBATH, dt; N, ntau, burn, pdim, rel, seed = 101)
            vals = [mean(sum(abs2, mm[k]; dims = 1)) for k in keep]
            push!(bias, mean(vals) / ref - 1)
        end
        neff = N * (QUICK ? 35 : 115)
        sem  = sqrt(2 / neff)
        ord, C = fit_order(collect(ETADT), bias)
        lbl = rel ? "relativistic, $pdim rows" : "Galilean control, $pdim rows"
        println("  $lbl   ref ⟨p²⟩ = $(fmt(ref; d=5)) GeV²,  SEM $(fmt(100sem; d=3)) %")
        println("    ηΔt   ", join([lpad(fmt(x; d = 3), 9) for x in ETADT]))
        println("    bias% ", join([lpad(fmt(100b; d = 3), 9) for b in bias]))
        if rel
            gate!(all(<(0), bias) && ord > 0.7,
                  "(A) $lbl: bias is one-signed and scales as (ηΔt)^$(fmt(ord; d=2))  ⇒  |bias| ≈ $(fmt(100C; d=2)) %·(ηΔt)^$(fmt(ord; d=2))")
            println("    ⇒ at ηΔt = $(fmt(ETA*1e-3; d=5)) this extrapolates to $(fmt(100C*(ETA*1e-3)^ord; d=5)) %")
        else
            gate!(all(b -> abs(b) < 3sem, bias),
                  "(A) $lbl: exact at every Δt (all $(length(bias)) within 3 SEM = $(fmt(300sem; d=3)) %)")
        end
        println()
    end
end

# --- (B) D_s ---
println("--- (B) realised D_s from the MSD slope vs D_s = D_sT/T ---")
let N = QUICK ? 20_000 : 40_000, ntau = QUICK ? 40 : 80
    ref = ds_fm(TBATH)
    bias = Float64[]
    for x in ETADT
        dt = x / ETA
        tt, _, xx, _ = stationary_run(TBATH, dt; N, ntau, burn = 0, pdim = 3, rel = true, seed = 211)
        tt = collect(tt)
        msd = [mean(sum(abs2, x .- xx[1]; dims = 1)) for x in xx]
        sel = tt .>= first(tt) + 0.4 * (last(tt) - first(tt))     # diffusive window only
        c = hcat(ones(sum(sel)), tt[sel]) \ msd[sel]
        push!(bias, (c[2] / 4) / ref - 1)                          # 2 spatial dims ⇒ slope = 4 D_s
    end
    ord, C = fit_order(collect(ETADT), bias)
    println("  D_s reference = $(fmt(ref; d=5)) fm   (2 spatial rows, 3 momentum rows)")
    println("    ηΔt   ", join([lpad(fmt(x; d = 3), 9) for x in ETADT]))
    println("    bias% ", join([lpad(fmt(100b; d = 3), 9) for b in bias]))
    gate!(abs(bias[end]) < 0.02, "(B) realised D_s within 2 % at the smallest step (ηΔt = $(fmt(last(ETADT); d=3)))")
    # The scatter of the MSD slope is at the per-cent level, so only the largest step stands out from
    # the noise and the fit below is an upper bound. D_s is unbiased to ≲1 % for ηΔt ≤ 0.08, so the
    # bias of ⟨p²⟩ in (A) does not carry over to D_s.
    println("    fitted |bias| ≲ $(fmt(100C; d=2)) %·(ηΔt)^$(fmt(ord; d=2))  (noise-limited)\n")
end

# --- (C) ℓ=1 rate ---
println("--- (C) realised ℓ=1 (diffusion-current) rate vs λ₁·η_D ---")
let N = QUICK ? 100_000 : 400_000, v = 0.05
    γ = 1 / sqrt(1 - v^2)
    lam = K2K3(M / TBATH)
    rates = Float64[]
    for x in ETADT
        dt = x / ETA
        P = juttner_sample(MersenneTwister(301), M, TBATH, 3, N)
        for i in 1:N
            E = sqrt(M^2 + sum(abs2, view(P, :, i))); P[1, i] = γ * (P[1, i] + v * E)
        end
        xg, tg, Tf, Vf = box_fields(TBATH; tf = 0.35)
        tt, mm, _ = run_fields(CPUBackend(), xg, tg, Tf, Vf; M, DsT = DST, N, dt,
            tfinal = 0.30, save = 0.05, x0 = zeros(2, N), p0 = P[1:2, :], seed = 303,
            momentum_dimensions = 3)
        jx = [mean(m[1, :]) for m in mm]; tt = collect(tt)
        c = hcat(ones(length(tt)), tt) \ log.(jx)
        push!(rates, -c[2] / ETA)
    end
    sem = 2.4 / sqrt(N / 1e6) / 100          # seed scatter of bench_physics_gates (c), scaled to N
    println("  λ₁ = K₂/K₃(z = $(fmt(M/TBATH; d=2))) = $(fmt(lam; d=5));  fitted-rate noise floor ≈ ±$(fmt(100sem; d=2)) %")
    println("    ηΔt        ", join([lpad(fmt(x; d = 3), 9) for x in ETADT]))
    println("    rate/η_D   ", join([lpad(fmt(r; d = 4), 9) for r in rates]))
    println("    vs λ₁ (%)  ", join([lpad(fmt(100 * (r / lam - 1); d = 2), 9) for r in rates]))
    gate!(abs(rates[end] / lam - 1) < 3sem,
          "(C) the ℓ=1 rate is λ₁·η_D at the smallest step, within the $(fmt(300sem; d=1)) % noise floor")
    println()
end

# --- (D) the RTA/BGK step is exact in Δt ---
println("--- (D) RTA/BGK: the realised rate is 1/τ_n at any step size ---")
let N = QUICK ? 100_000 : 300_000
    τn = tau_n_main3(TBATH, M, DST)
    println("  τ_n = $(fmt(τn; d=5)) fm.  A BGK step that re-draws with probability p per Δt realises")
    println("  a rate −ln(1 − p)/Δt, so p = 1 − e^{−Δt/τ_n} gives 1/τ_n at any Δt. The last two columns")
    println("  show the linearised p = Δt/τ_n for comparison, from the formula and as measured")
    println("  before version 0.2.3.")
    println("    Δt        Δt/τ_n     measured/nominal    linearised, formula    measured")
    ok = true
    olds = Dict(0.002 => 1.0013, 0.01 => 1.0069, 0.05 => 1.0517, 0.10 => 1.0936, 0.20 => 1.2198)
    for dt in (QUICK ? (0.01, 0.05, 0.20) : (0.002, 0.01, 0.05, 0.10, 0.20))
        x0 = zeros(2, N); x0[1, :] .= 50.0
        p0 = zeros(2, N); p0[1, :] .= 1.0                    # a pure ℓ=1 (drift) perturbation
        xg, tg, Tf, Vf = box_fields(TBATH; tf = 1.2)
        tt, mm, _ = run_fields(CPUBackend(), xg, tg, Tf, Vf; M, DsT = DST, N, dt,
            tfinal = 1.0, save = 0.5, x0 = x0, p0 = p0, seed = 401, collision_mode = :rta)
        tt = collect(tt)
        rate = -log(abs(mean(mm[end][1, :]) / mean(mm[1][1, :]))) / (last(tt) - first(tt))
        old = -log(1 - min(dt / τn, 1 - 1e-15)) / dt
        @printf("   %7.4f  %8.4f   %16.4f  %20.4f  %13s\n", dt, dt / τn, rate * τn, old * τn,
                haskey(olds, dt) ? fmt(olds[dt]; d = 4) : "—")
        ok &= isapprox(rate * τn, 1.0; rtol = 0.03)          # statistical error ≈ 0.2 %
    end
    gate!(ok, "(D) the realised BGK rate is 1/τ_n at every step size, with no Δt trend")
    println("    The collision step sets no limit on Δt. In the RTA mode Δt is limited by the")
    println("    streaming error only.")
    println()
end

finish!("bench_accuracy")
