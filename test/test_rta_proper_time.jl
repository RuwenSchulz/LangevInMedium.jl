#=
   test_rta_proper_time.jl: the rate of the BGK/RTA collision with proper-time kicks.

   On a uniform flow the BGK stationary state is the Jüttner with or without the dilation, because every
   collision re-draws an isotropic LRF Jüttner. The dilation changes the rate: τ_n is a comoving time, so the
   elapsed time that divides it must be comoving too.

   Observable. Add a momentum offset k0 along the lab x axis to a Jüttner and follow ⟨p_x⟩. A step keeps a
   particle's momentum with probability 1 − P and re-draws it isotropically with probability P, and an
   isotropic draw on the annulus has ⟨p_x⟩ = 0 by symmetry. Hence

        ⟨p_x⟩(t) / ⟨p_x⟩(0)  =  (1 − P)^n ,   P ≈ Δt·dil/τ_n ,  n = t/Δt

   P2 checks that a collisionless control leaves ⟨p_x⟩ flat. The radial projection ⟨k*_r⟩ must not be used as
   the estimator; the note printed at the end says why.

   Gates:  P1  v = 0: the flag has no effect (bit-identical ensembles, same seed)
           P2  the collisionless control leaves ⟨p_x⟩ flat
           P3  flag off: ⟨p_x⟩ decays as (1 − Δt/τ_n)^n
           P4  flag on, heavy limit: the rate is 1/γ of that
           P5  the equilibrium LRF width does not depend on the flag

   Run: julia --project=. test/test_rta_proper_time.jl
=#

using LangevInMedium, Random, Statistics, Printf
using Bessels: besselk

const M  = 1.5
const UR = 0.5
const V  = UR / sqrt(1 + UR^2)
const γV = sqrt(1 + UR^2)
const N  = 200_000
const DT = 0.002
const TF = 0.30

# Heavy bath: T ≪ M, so k*/E* → 0 and dil → 1/γ independent of momentum, which makes the P4 prediction a closed
# form. DsT is chosen to put τ_n at ≈ 0.25 fm.
const T_HEAVY   = 0.010
const DST_HEAVY = 8.4e-5
# bath for the widths in P5
const T0  = 0.300
const DST = 0.05

taun(T, dst) = (dst / T) * (M / T) * besselk(3, M / T) / besselk(2, M / T) * 0.1973269804

"""
    run_case(; v, dst, T, k0, tf, proper, n) -> (d, err, width)

Evolve a BGK ensemble on a uniform bath with uniform radial flow `v` and return the decay of the
fixed-axis mean ⟨p_x⟩, its statistical error, and the LRF width ⟨k*²⟩/2M.

`p_init` is a rest-frame momentum. The engine completes p_z and applies the lab boost before it writes
snapshot 1.
"""
function run_case(; v, dst, T, k0, tf = TF, proper::Bool, n::Int = N)
    rng = MersenneTwister(20260830)
    xgrid = collect(0.0:0.5:80.0); tgrid = collect(0.0:0.05:(tf + 0.5))
    Tf = fill(T, length(xgrid), length(tgrid)); Vf = fill(v, length(xgrid), length(tgrid))
    x = zeros(2, n); p = zeros(2, n)
    kmax = max(6.0 * sqrt(2 * M * T), 0.05)
    fmax = maximum(k * exp(-(sqrt(k^2 + M^2) - M) / T) for k in 0:(kmax/2000):kmax)
    for i in 1:n
        r = sqrt(9 + 16 * rand(rng)); θ = 2π * rand(rng)      # annulus r ∈ [3,5], uniform in area
        x[1, i] = r * cos(θ); x[2, i] = r * sin(θ)
        k = 0.0
        while true
            k = kmax * rand(rng)
            rand(rng) * fmax < k * exp(-(sqrt(k^2 + M^2) - M) / T) && break
        end
        φ = 2π * rand(rng)
        p[1, i] = k * cos(φ) + k0                              # offset along the fixed x axis
        p[2, i] = k * sin(φ)
    end
    Random.seed!(2718)
    _, moms, poss = simulate_ensemble_bulk(CPUBackend(), nothing, nothing, nothing,
        Tf, Vf, (xgrid, tgrid);
        N_particles = n, Δt = DT, initial_time = 0.0, final_time = tf, save_interval = tf,
        m = M, DsT = dst, dimensions = 2, collision_mode = :rta,
        x_init = x, p_init = p, proper_time_kicks = proper)
    px0 = sum(@view moms[1][1, :]) / n
    px1 = sum(@view moms[end][1, :]) / n
    err = std(@view moms[end][1, :]) / sqrt(n) / max(abs(px0), 1e-12)
    # LRF width, for P5 only
    γ = 1 / sqrt(1 - v * v); s2 = 0.0; cnt = 0
    pm = moms[end]; xm = poss[end]
    for i in 1:n
        r = sqrt(xm[1, i]^2 + xm[2, i]^2); r < 1e-9 && continue
        rx, ry = xm[1, i] / r, xm[2, i] / r
        pr = pm[1, i] * rx + pm[2, i] * ry; pt = -pm[1, i] * ry + pm[2, i] * rx
        E = sqrt(pm[1, i]^2 + pm[2, i]^2 + M^2)
        prs = γ * (pr - V_of(v) * E)
        s2 += (prs^2 + pt^2) / 2; cnt += 1
    end
    (d = px1 / px0, err = err, width = s2 / cnt / M, mom = moms[end])
end
V_of(v) = v

function main()
    n = round(Int, TF / DT)
    tn_h = taun(T_HEAVY, DST_HEAVY); P_h = DT / tn_h
    @printf("BGK proper-time gate: u^r = %.2f (v = %.4f, γ = %.4f), Δt = %.4f, n = %d, N = %d\n",
            UR, V, γV, DT, n, N)
    @printf("  heavy bath T = %.3f, DsT = %.2e ⇒ τ_n = %.4f fm, P = Δt/τ_n = %.5f\n",
            T_HEAVY, DST_HEAVY, tn_h, P_h)
    ok = Ref(true)                 # Ref: `ok = false` inside a loop would make a new local
    g(nm, c, det) = (println("  ", c ? "PASS" : "FAIL", "  ", rpad(nm, 44), det); ok[] &= c)

    # P1: v = 0, the flag has no effect
    z_off = run_case(v = 0.0, dst = DST, T = T0, k0 = 0.30, tf = 0.05, proper = false, n = 20_000)
    z_on  = run_case(v = 0.0, dst = DST, T = T0, k0 = 0.30, tf = 0.05, proper = true,  n = 20_000)
    g("P1 v=0: the flag has no effect", z_off.mom == z_on.mom,
      "ensembles bit-identical: $(z_off.mom == z_on.mom)")

    # P2: the collisionless control (τ_n ≫ TF) leaves ⟨p_x⟩ flat
    ctl = run_case(v = V, dst = 50.0, T = T_HEAVY, k0 = 0.30, proper = false)
    g("P2 collisionless control", abs(ctl.d - 1) < 0.005,
      @sprintf("⟨p_x⟩ decay %.5f ± %.5f", ctl.d, ctl.err))

    # P3: flag off, the decay is the plain survival probability
    off = run_case(v = V, dst = DST_HEAVY, T = T_HEAVY, k0 = 0.30, proper = false)
    p_off = (1 - P_h)^n
    g("P3 flag off: (1−Δt/τ_n)^n", abs(off.d / p_off - 1) < 0.02,
      @sprintf("measured %.5f ± %.5f   predicted %.5f   ratio %.4f", off.d, off.err, p_off, off.d/p_off))

    # P4: heavy limit, dil → 1/γ, so the rate is 1/γ of it
    on = run_case(v = V, dst = DST_HEAVY, T = T_HEAVY, k0 = 0.30, proper = true)
    p_on = (1 - P_h / γV)^n
    ratio = log(on.d) / log(off.d)
    g("P4 flag on: (1−Δt/(γτ_n))^n", abs(ratio * γV - 1) < 0.01,
      @sprintf("rate ratio %.4f vs 1/γ %.4f (%+.2f%%);  decay %.5f vs predicted %.5f",
               ratio, 1/γV, 100*(ratio*γV - 1), on.d, p_on))

    # P5: equilibrium widths, started in equilibrium
    e_off = run_case(v = V, dst = DST, T = T0, k0 = 0.0, proper = false)
    e_on  = run_case(v = V, dst = DST, T = T0, k0 = 0.0, proper = true)
    g("P5 equilibrium widths unchanged", abs(e_off.width / e_on.width - 1) < 0.02,
      @sprintf("⟨k²⟩/2M: off %.4f  on %.4f  (T = %.3f)", e_off.width, e_on.width, T0))

    println("""
THE RETIRED ANOMALY
The mean radial momentum ⟨k*_r⟩, taken along each particle's current r̂, is not a rate estimator. Free streaming
turns the finite extent of the annulus into a radial momentum anisotropy, so the collided population keeps
regenerating a positive ⟨k*_r⟩ and the signal decays into an additive floor. The apparent rate is then 12–18 %
below 1/τ_n, independent of the flow and of Δt. The mean along the fixed x axis has no such floor, by the
azimuthal symmetry of the annulus.""")
    println(ok[] ? "ALL GATES PASS" : "GATE FAILURE")
    exit(ok[] ? 0 : 1)
end

main()
