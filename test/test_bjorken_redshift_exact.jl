#=
   test_bjorken_redshift_exact.jl: the Bjorken redshift against the exact free-streaming solution.

   For a free particle the lab E and p_z are constants. In the local longitudinally comoving frame
   (rapidity η_s, τ cosh η_s = t, τ sinh η_s = z)

        τ·p_z*  =  τ(cosh η_s·p_z − sinh η_s·E)  =  t·p_z − z·E
        d/dt (t p_z − z E)  =  p_z − (dz/dt)·E  =  p_z − (p_z/E)·E  =  0

   so τ·p_z* is conserved along a free worldline and p_z*(τ) = p_z*(τ₀)·τ₀/τ. For a boost-invariant
   ensemble the whole distribution is rescaled,

        f(p_⊥, p_z, τ)  =  f₀(p_⊥, p_z·τ/τ₀) .

   The test free-streams a non-thermal, asymmetric p_z distribution (two peaks on a uniform pedestal) and
   requires that it rescales by τ₀/τ. A wrong power of τ, a wrong sign, or a redshift of the wrong momentum
   row each break a gate. The background has no flow, so the rest frame and the lab coincide;
   test_bjorken_frame.jl covers the case with flow.

   Gates:  R1  ⟨|p_z|^k⟩ scales as (τ₀/τ)^k for k = 1, 2, 3, 4
           R2  the transverse momenta do not move
           R3  every decile of p_z scales by τ₀/τ
           R4  the fraction with p_z < 0 is unchanged
           R5  halving Δt does not change the answer

   Run: julia --project=. test/test_bjorken_redshift_exact.jl
=#

using LangevInMedium, Random, Statistics, Printf

const M    = 1.5
const TAU0 = 0.4
const TAU1 = 3.2            # τ₀/τ = 1/8
const N    = 200_000
const T0   = 0.300
# Negligible drag: τ_drag ≈ 1.7e13 fm at this DsT, without taking the DsT = 0 branch, which sets the
# momenta to the fluid's. The residual noise moves the transverse sector by ~4e-7.
const DST_FREE = 1.0e12

"A non-thermal, asymmetric p_z law: peaks at −1.2 and 0.8 GeV (60/40) on a uniform pedestal."
function seed_pz(rng, n)
    pz = zeros(n)
    for i in 1:n
        u = rand(rng)
        pz[i] = u < 0.36 ? -1.20 + 0.05*randn(rng) :
                u < 0.60 ?  0.80 + 0.05*randn(rng) :
                            -0.5 + 2.5*rand(rng)          # broad pedestal, asymmetric about 0
    end
    pz
end

function run_free(; dt, n = N)
    rng = MersenneTwister(20260830)
    xgrid = collect(0.0:0.5:60.0); tgrid = collect(TAU0:0.05:(TAU1 + 0.5))
    Tf = fill(T0, length(xgrid), length(tgrid)); Vf = zeros(length(xgrid), length(tgrid))
    x = zeros(2, n); p = zeros(3, n)
    pz0 = seed_pz(rng, n)
    for i in 1:n
        r = sqrt(9 + 16*rand(rng)); θ = 2π*rand(rng)
        x[1, i] = r*cos(θ); x[2, i] = r*sin(θ)
        φ = 2π*rand(rng); kt = 0.4 + 0.3*rand(rng)          # transverse momenta, which must not move
        p[1, i] = kt*cos(φ); p[2, i] = kt*sin(φ); p[3, i] = pz0[i]
    end
    Random.seed!(1234)
    _, moms, _ = simulate_ensemble_bulk(CPUBackend(), nothing, nothing, nothing,
        Tf, Vf, (xgrid, tgrid);
        N_particles = n, Δt = dt, initial_time = TAU0, final_time = TAU1, save_interval = TAU1 - TAU0,
        m = M, DsT = DST_FREE, dimensions = 2, momentum_dimensions = 3, bjorken_redshift = true,
        x_init = x, p_init = p)
    (a = moms[1], b = moms[end])
end

function main()
    R = TAU0 / TAU1
    @printf("Bjorken redshift vs the exact free-streaming solution: τ %.2f → %.2f, τ₀/τ = %.5f, N = %d\n",
            TAU0, TAU1, R, N)
    ok = Ref(true)                  # Ref: `ok = false` in a loop would make a new local
    g(nm, c, det) = (println("  ", c ? "PASS" : "FAIL", "  ", rpad(nm, 40), det); ok[] &= c)

    s = run_free(dt = 1.0e-3)
    z0 = @view s.a[3, :]; z1 = @view s.b[3, :]
    pt0 = [sqrt(s.a[1,i]^2 + s.a[2,i]^2) for i in 1:N]
    pt1 = [sqrt(s.b[1,i]^2 + s.b[2,i]^2) for i in 1:N]

    # R1: the power of τ from four moments
    worst = 0.0; det = String[]
    for k in 1:4
        m0 = mean(abs.(z0) .^ k); m1 = mean(abs.(z1) .^ k)
        dev = abs((m1/m0) / R^k - 1); worst = max(worst, dev)
        push!(det, @sprintf("k=%d %.4f", k, (m1/m0)/R^k))
    end
    g("R1 ⟨|p_z|^k⟩ ∝ (τ₀/τ)^k, k=1..4", worst < 0.002, join(det, "  ") * @sprintf("  (worst %.2e)", worst))

    # R2: the redshift touches only the p_z row. The drag is small but not zero, hence 1e-5. A factor on the
    # wrong row would show as ~τ₀/τ = 0.125.
    g("R2 transverse untouched", abs(mean(pt1)/mean(pt0) - 1) < 1e-5,
      @sprintf("⟨p_⊥⟩ ratio %.12f", mean(pt1)/mean(pt0)))

    # R3: every decile rescales by the same factor
    q0 = quantile(collect(z0), 0.1:0.1:0.9); q1 = quantile(collect(z1), 0.1:0.1:0.9)
    dq = maximum(abs.((q1 ./ q0) ./ R .- 1))
    g("R3 every decile scales by τ₀/τ", dq < 0.002,
      @sprintf("worst decile deviation %.2e", dq))

    # R4: no reflection, and the asymmetry survives
    frac0 = count(<(0), z0)/N; frac1 = count(<(0), z1)/N
    g("R4 signed structure preserved", abs(frac1 - frac0) < 1e-9 && frac0 > 0.3,
      @sprintf("fraction p_z<0: %.6f → %.6f", frac0, frac1))

    # R5: halving the step does not move it
    s2 = run_free(dt = 5.0e-4, n = 50_000)
    r1 = mean(abs.(@view s.b[3, 1:50_000])) / mean(abs.(@view s.a[3, 1:50_000]))
    r2 = mean(abs.(@view s2.b[3, :])) / mean(abs.(@view s2.a[3, :]))
    g("R5 Δt-independent", abs(r2/r1 - 1) < 1e-6,
      @sprintf("Δt=1e-3 %.10f   Δt=5e-4 %.10f", r1, r2))

    println(ok[] ? "ALL GATES PASS" : "GATE FAILURE")
    exit(ok[] ? 0 : 1)
end

main()
