#=
   test_bjorken_frame.jl: where the Bjorken redshift acts when there is transverse flow.

   With `bjorken_redshift = true` the engine scales p_z ← p_z τ_a/τ_b. p_z is invariant under the
   transverse boost, but E* is not, and the boost back to the lab reads E*. If the redshift acts on the
   rest-frame momenta (`bjorken_frame = :lrf`), every step lowers the lab p_⊥ by γ·v·δE*, while free
   streaming conserves it. In the fluid frame this is a spurious force −u^r p_z²/(τE*). With
   `bjorken_frame = :lab` the redshift acts on the lab momenta and p_⊥ is conserved.

   The test uses a uniform radial flow v = 0.5 and negligible drag (D_sT = 1e18, τ_drag ≈ 3e18 fm), so only
   the redshift and the boost pair can move a momentum.

   Gates:  F1  :lab conserves every particle's lab p_⊥
           F2  :lrf, the default, does not: ⟨Δp_⊥⟩ < 0, and it vanishes for p_z = 0
           F3  the p_z row is scaled identically in both
           F4  without flow the two agree

   Run: julia --project=. test/test_bjorken_frame.jl
=#
using LangevInMedium, Random, Statistics, Printf, Test

const M_BF   = 1.5
const TAU0_BF = 0.4
const TAU1_BF = 2.4
const N_BF   = 20_000
const DST_FREE_BF = 1.0e18     # τ_drag ≈ 3e18 fm, residual kicks ~1e-11 per step

function run_frame(frame::Symbol; v = 0.5, pz_scale = 1.0)
    rng = MersenneTwister(20260922)
    xgrid = collect(0.0:0.5:60.0); tgrid = collect(TAU0_BF:0.05:(TAU1_BF + 0.5))
    Tf = fill(0.3, length(xgrid), length(tgrid)); Vf = fill(v, length(xgrid), length(tgrid))
    x = zeros(2, N_BF); p = zeros(3, N_BF)
    for i in 1:N_BF
        r = 3.0 + 2.0 * rand(rng); θ = 2π * rand(rng)
        x[1, i] = r * cos(θ); x[2, i] = r * sin(θ)
        φ = 2π * rand(rng); kt = 0.4 + 0.3 * rand(rng)
        p[1, i] = kt * cos(φ); p[2, i] = kt * sin(φ)
        p[3, i] = pz_scale * (rand(rng) < 0.5 ? -1.0 : 1.0) * (0.5 + rand(rng))
    end
    Random.seed!(4321)
    _, moms, _ = simulate_ensemble_bulk(CPUBackend(), nothing, nothing, nothing, Tf, Vf, (xgrid, tgrid);
        N_particles = N_BF, Δt = 1.0e-3, initial_time = TAU0_BF, final_time = TAU1_BF,
        save_interval = TAU1_BF - TAU0_BF, m = M_BF, DsT = DST_FREE_BF, dimensions = 2,
        momentum_dimensions = 3, bjorken_redshift = true, bjorken_frame = frame, x_init = x, p_init = p)
    a, b = moms[1], moms[end]
    pt(m, i) = sqrt(m[1, i]^2 + m[2, i]^2)
    (dpt = [pt(b, i) - pt(a, i) for i in 1:N_BF], pt0 = mean(pt(a, i) for i in 1:N_BF),
     pz = b[3, :], pz0 = a[3, :])
end

@testset "Bjorken redshift frame (bjorken_frame)" begin
    lab = run_frame(:lab); lrf = run_frame(:lrf)
    @printf("  flow v = 0.5, τ %.1f → %.1f, free streaming: ⟨Δp_⊥⟩ = %+.3e (:lab)  %+.3e (:lrf)  of ⟨p_⊥⟩ = %.3f GeV\n",
            TAU0_BF, TAU1_BF, mean(lab.dpt), mean(lrf.dpt), lab.pt0)
    # F1: the lab p_⊥ is conserved. The floor is not zero, because γ = 1/√(1 − v² + 1e-10) makes each boost
    # round trip inexact at ~1e-10, and 2000 steps leave ~4e-7 GeV. The tolerance lies between that floor
    # and the :lrf drain of 0.16 GeV.
    @test maximum(abs, lab.dpt) < 1e-5
    # F2: :lrf drains p_⊥, and only through p_z
    @test mean(lrf.dpt) < -1e-2
    lrf0 = run_frame(:lrf; pz_scale = 0.0)
    @test maximum(abs, lrf0.dpt) < 1e-5
    # F3: p_z is scaled identically in both
    @test maximum(abs, lab.pz .- lrf.pz) < 1e-9
    @test isapprox(mean(abs.(lab.pz)) / mean(abs.(lab.pz0)), TAU0_BF / TAU1_BF; rtol = 1e-6)
    # F4: without flow the two agree
    a0 = run_frame(:lab; v = 0.0); b0 = run_frame(:lrf; v = 0.0)
    @test maximum(abs, a0.dpt .- b0.dpt) < 1e-9
    @test_throws ErrorException run_frame(:bogus)
end
