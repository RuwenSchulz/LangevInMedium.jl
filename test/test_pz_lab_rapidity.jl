# test_pz_lab_rapidity.jl: the p_z row against an integrator with an explicit z.
#
# `momenta[3, :]` is p_z* = m_T sinh(y − η_s), the longitudinal momentum in the frame comoving with the Bjorken
# fluid at the particle's own η_s. The package stores neither z nor η_s, so a test in its own variables cannot
# detect a wrong frame. The reference here integrates in Cartesian lab coordinates (t, z, p_x, p_y, p_z), reads
# η_s = artanh(z/t) off the particle's position, boosts in and out, and streams z += (p_z/E)·dt.
#
# It also checks two conventions.
#   - The position kernel's E = √(m² + p_⊥,lab² + p_z*²) mixes frames, which gives the Milne streaming
#     dx_⊥/dτ = p_⊥/E*.
#   - dτ = cosh(η)dt − sinh(η)dz = dt* along any worldline, so the Milne step is the rest-frame time. The
#     reference steps in lab time with dt* = (E*/E)·dt_lab, the engine in τ without a factor.
#
# Gates
#   C1  p_z* mean and width agree with the Cartesian reference within 3 s.e.
#   C2  every decile of p_z* agrees
#   C3  two-sample Kolmogorov–Smirnov on the full distribution
#   C4  p_z* is independent of η_s (boost invariance)
#   P1  pz_init = :comoving puts zeros in row 3, and the transverse boost leaves them there
#   P2  pz_init = :thermal is the default, bit-identically
#   E1  track_eta_s changes no other output
#   E2  under free streaming the lab rapidity y = η_s + atanh(p_z*/E*) is conserved to O(Δt)
#   E3  the accumulated η_s equals a post-hoc integral over the returned snapshots
#
#   julia --project=. test/test_pz_lab_rapidity.jl
using Test, Random, Statistics, LangevInMedium

const PZM    = 1.5          # charm
const PZT    = 0.350        # static uniform bath
const PZTAU0 = 0.6
const PZTAUF = 4.0
const PZDST  = 0.20
const PZN    = 8_000

pz_taudrag(T) = LangevInMedium.Transport.tau_drag(T, PZM, PZDST)

"One exact-OU step on a 3-vector in the LRF over the time `dt`, as in kernel_compute_all_forces_cpu!."
@inline function pz_ou_step!(p, T, dt, rng)
    td = pz_taudrag(T); td > 0 || return
    ηD = 1.0 / td; κ = 2.0 * PZM * T / td
    E  = sqrt(PZM^2 + p[1]^2 + p[2]^2 + p[3]^2)
    ηe = ηD * PZM / E
    a  = exp(-ηe * dt)
    sd = sqrt(κ * (1 - a * a) / (2 * ηe))
    @inbounds for d in 1:3
        p[d] = a * p[d] + sd * randn(rng)
    end
end

"""
Reference integrator in the Cartesian lab frame with an explicit z. η_s is read off the particle's own position,
the boosts are written out, and the LRF time step is dt* = (E*/E)·dt_lab. Each particle runs on its own lab clock
until its Milne time sqrt(t²−z²) reaches PZTAUF.
"""
function pz_cartesian_reference(; ystar0, eta0, pT, dtlab = 5.0e-3, seed = 20260901)
    rng = MersenneTwister(seed); n = length(ystar0)
    out_pzstar = zeros(n); out_eta = zeros(n); p = zeros(3)
    for i in 1:n
        mT = sqrt(PZM^2 + pT[i]^2)
        y0 = ystar0[i] + eta0[i]                       # lab rapidity at τ₀
        t  = PZTAU0 * cosh(eta0[i]); z = PZTAU0 * sinh(eta0[i])
        φ  = 2π * rand(rng)
        px = pT[i] * cos(φ); py = pT[i] * sin(φ); pz = mT * sinh(y0)
        τ  = PZTAU0
        while τ < PZTAUF
            E   = sqrt(PZM^2 + px^2 + py^2 + pz^2)
            η   = atanh(clamp(z / t, -0.999999, 0.999999))
            ch  = cosh(η); sh = sinh(η)
            pzs = ch * pz - sh * E                     # into the local fluid frame
            Es  = sqrt(PZM^2 + px^2 + py^2 + pzs^2)
            p[1] = px; p[2] = py; p[3] = pzs
            pz_ou_step!(p, PZT, (Es / E) * dtlab, rng) # dt* = (E*/E) dt_lab  ( = dτ )
            px, py, pzs = p[1], p[2], p[3]
            Es  = sqrt(PZM^2 + px^2 + py^2 + pzs^2)
            pz  = ch * pzs + sh * Es                   # back out
            E   = sqrt(PZM^2 + px^2 + py^2 + pz^2)
            z  += (pz / E) * dtlab; t += dtlab
            τ   = sqrt(max(t * t - z * z, 1e-12))
        end
        E = sqrt(PZM^2 + px^2 + py^2 + pz^2)
        η = atanh(clamp(z / t, -0.999999, 0.999999))
        out_pzstar[i] = cosh(η) * pz - sinh(η) * E
        out_eta[i]    = η
    end
    (pzstar = out_pzstar, eta = out_eta)
end

"The engine on the same static bath. Returns whatever `simulate_ensemble_bulk` returns."
function pz_engine(; pz0, pT, dt = 2.0e-3, dsave = PZTAUF - PZTAU0, DsT = PZDST,
                     seed = 20260901, kw...)
    n = length(pT)
    xg = collect(0.0:0.5:60.0); tg = collect(PZTAU0:0.1:(PZTAUF + 0.5))
    Tf = fill(PZT, length(xg), length(tg)); Vf = zeros(length(xg), length(tg))
    rng = MersenneTwister(seed)
    x = zeros(2, n); p = zeros(3, n)
    for i in 1:n
        r = 2.0 + 3.0 * rand(rng); θ = 2π * rand(rng)
        x[1, i] = r * cos(θ); x[2, i] = r * sin(θ)
        φ = 2π * rand(rng)
        p[1, i] = pT[i] * cos(φ); p[2, i] = pT[i] * sin(φ); p[3, i] = pz0[i]
    end
    Random.seed!(4321)
    simulate_ensemble_bulk(CPUBackend(), nothing, nothing, nothing, Tf, Vf, (xg, tg);
        N_particles = n, Δt = dt, initial_time = PZTAU0, final_time = PZTAUF,
        save_interval = dsave, m = PZM, DsT = DsT,
        dimensions = 2, momentum_dimensions = 3, bjorken_redshift = true,
        x_init = x, p_init = p, kw...)
end

"""
The sampler path (no `p_init`), the only one on which the p_z completion and `pz_init` act.
"""
function pz_sampler_run(; steps_to = PZTAU0 + 0.5, kw...)
    xg = collect(0.0:0.5:60.0); tg = collect(PZTAU0:0.1:(PZTAUF + 0.5))
    Tf = fill(PZT, length(xg), length(tg)); Vf = zeros(length(xg), length(tg))
    rg = collect(0.0:0.5:20.0); pg = collect(range(0.0, 6.0; length = 40))
    dens = [exp(-p) * exp(-r^2 / 32) for p in pg, r in rg]
    Random.seed!(7)
    simulate_ensemble_bulk(CPUBackend(), rg, pg, dens, Tf, Vf, (xg, tg);
        N_particles = 400, Δt = 1e-2, initial_time = PZTAU0, final_time = steps_to,
        save_interval = steps_to - PZTAU0, m = PZM, DsT = PZDST, dimensions = 2,
        momentum_dimensions = 3, bjorken_redshift = true, Tfo = 0.0, kw...)
end

"Kolmogorov–Smirnov two-sample statistic and the 1 % critical value (fixed seeds ⇒ deterministic)."
function pz_ks2(a, b)
    x = sort(a); y = sort(b); na = length(x); nb = length(y)
    i = j = 1; d = 0.0
    while i <= na && j <= nb
        if x[i] <= y[j]; i += 1 else; j += 1 end
        d = max(d, abs(i / na - j / nb))
    end
    (d, 1.63 * sqrt((na + nb) / (na * nb)))
end

"Standard error of the p-quantile (Gaussian-kernel density estimate at the quantile)."
function pz_qse(v, p)
    n = length(v); q = quantile(v, p); h = 1.06 * std(v) * n^(-0.2)
    f = sum(exp.(-0.5 .* ((v .- q) ./ h) .^ 2)) / (n * h * sqrt(2π))
    sqrt(p * (1 - p) / n) / max(f, 1e-12)
end

@testset "p_z is the comoving p_z*, and η_s closes the lab rapidity" begin

    rng  = MersenneTwister(99)
    pT   = [0.5 + 2.5 * rand(rng) for _ in 1:PZN]
    mT   = sqrt.(PZM^2 .+ pT .^ 2)
    # a box in y − η_s, neither thermal nor Gaussian
    ystar0 = [(-0.8 + 1.6 * rand(rng)) for _ in 1:PZN]
    pz0    = mT .* sinh.(ystar0)
    # η_s spread wide and independent of p_z*, a boost-invariant ensemble
    eta0   = [(-1.5 + 3.0 * rand(rng)) for _ in 1:PZN]

    ref = pz_cartesian_reference(ystar0 = ystar0, eta0 = eta0, pT = pT)
    _, mom, _ = pz_engine(pz0 = pz0, pT = pT)
    ez = vec(mom[end][3, :]); rz = ref.pzstar

    @testset "C1 mean and width vs the Cartesian reference" begin
        se_m = sqrt(var(ez) / PZN + var(rz) / PZN)
        @test abs(mean(ez) - mean(rz)) < 3 * se_m
        se_s = std(rz) * sqrt(1 / PZN)
        @test abs(std(ez) - std(rz)) < 3 * se_s
    end

    @testset "C2 every decile" begin
        for p in 0.1:0.1:0.9
            d  = quantile(ez, p) - quantile(rz, p)
            se = sqrt(pz_qse(ez, p)^2 + pz_qse(rz, p)^2)
            @test abs(d) < 3 * se
        end
    end

    @testset "C3 Kolmogorov–Smirnov, whole distribution" begin
        d, dcrit = pz_ks2(ez, rz)
        @test d < dcrit
    end

    @testset "C4 p_z* is independent of η_s (boost invariance)" begin
        lo = ref.pzstar[ref.eta .< -0.7]; hi = ref.pzstar[ref.eta .> 0.7]
        @test min(length(lo), length(hi)) > 500
        @test abs(std(lo) / std(hi) - 1) < 0.06
    end

    @testset "P1 pz_init = :comoving is zero" begin
        # the transverse boost leaves row 3 alone, so the zeros survive to the t0 snapshot
        _, mc, _ = pz_sampler_run(pz_init = :comoving)
        @test all(mc[1][3, :] .== 0.0)
        @test !all(mc[end][3, :] .== 0.0)          # and the medium then changes them
        # the default is not zero
        _, mt, _ = pz_sampler_run()
        @test !any(mt[1][3, :] .== 0.0)
        @test_throws ErrorException pz_sampler_run(pz_init = :bogus)
        # :comoving needs a p_z row
        @test_throws ErrorException pz_sampler_run(pz_init = :comoving, momentum_dimensions = 2,
                                                  bjorken_redshift = false)
    end

    @testset "P2 pz_init = :thermal is the default, bit-identically" begin
        a = pz_sampler_run(); b = pz_sampler_run(pz_init = :thermal)
        @test a[2][end] == b[2][end]
        @test a[3][end] == b[3][end]
    end

    @testset "E1 track_eta_s changes no other output" begin
        off = pz_engine(pz0 = pz0, pT = pT)
        on  = pz_engine(pz0 = pz0, pT = pT, track_eta_s = true)
        @test length(off) == 3
        @test length(on)  == 4
        @test on[2][end] == off[2][end]            # momenta bit-identical
        @test on[3][end] == off[3][end]            # positions bit-identical
        @test all(on[4][1] .== 0.0)                # η_s(τ₀) = 0
        @test_throws ErrorException pz_engine(pz0 = pz0, pT = pT, track_eta_s = true,
                                              momentum_dimensions = 2)
    end

    @testset "E2 free streaming conserves the reconstructed lab rapidity" begin
        # A very large DsT makes the drag negligible without taking the DsT == 0 branch. The lab rapidity of a
        # free particle is constant, so η_s + atanh(p_z*/E*) must not move. The redshift acts at the start of
        # the step and the η_s increment uses the end-of-step p_z*/E*, so y is conserved to O(Δt). A wrong sign,
        # energy or clock would not converge.
        function drift(dt)
            t, m3, _, eta = pz_engine(pz0 = pz0, pT = pT, DsT = 1.0e12, track_eta_s = true,
                                      dt = dt, dsave = (PZTAUF - PZTAU0) / 4)
            ylab(k) = begin
                mk = m3[k]; pz = @view mk[3, :]
                E  = sqrt.(PZM^2 .+ (@view mk[1, :]) .^ 2 .+ (@view mk[2, :]) .^ 2 .+ pz .^ 2)
                eta[k] .+ atanh.(clamp.(pz ./ E, -0.999999999, 0.999999999))
            end
            y0 = ylab(1)
            (length(t), maximum(abs.(ylab(length(m3)) .- y0)))
        end
        n1, e1 = drift(2.0e-3)
        n2, e2 = drift(1.0e-3)
        @test n1 == 5 && n2 == 5
        @test e1 < 2.0e-3                       # an O(1) mistake misses this by decades
        @test 0.35 < e2 / e1 < 0.70             # first order: halving Δt halves the drift
    end

    @testset "E3 the accumulated η_s equals the post-hoc integral" begin
        # 0.1 fm divides the 3.4 fm evolution at Δt = 2e-3 (34 intervals)
        t, m3, _, eta = pz_engine(pz0 = pz0, pT = pT, track_eta_s = true, dsave = 0.1)
        acc = zeros(PZN)
        rate(k) = begin
            mk = m3[k]; pz = @view mk[3, :]
            E  = sqrt.(PZM^2 .+ (@view mk[1, :]) .^ 2 .+ (@view mk[2, :]) .^ 2 .+ pz .^ 2)
            (pz ./ E) ./ t[k]
        end
        fprev = rate(1)
        for k in 2:length(m3)
            fnow = rate(k)
            acc .+= 0.5 * (t[k] - t[k - 1]) .* (fprev .+ fnow)
            fprev = fnow
        end
        # trapezoid over the snapshots against the per-step sum: equal up to the snapshot resolution
        @test abs(mean(acc) - mean(eta[end])) < 2e-3
        @test abs(std(acc) / std(eta[end]) - 1) < 0.02
    end
end
