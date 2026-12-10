#!/usr/bin/env julia
# test_limits_and_contracts.jl: the limits (D_sT → 0, comoving, free streaming) and the input contract (a
# table that ends before final_time, a non-uniform density grid, m ≤ 0).
#
# N ≤ 20 000 and a few thousand steps, ≈ 40 s. Part of the LIM_FAST set.
using Test, Random, Statistics, Logging, LangevInMedium

const M_L  = 1.5
const DST_L = 0.11634
const RG_L = collect(0.0:0.5:20.0)
const PG_L = collect(0.05:0.1:8.0)
const DENS_L = ones(length(PG_L), length(RG_L))

"Uniform bath T with a radial flow rising to `v` and flat beyond r = 6 fm."
function flow_box(T, v; t0 = 0.4, tf = 3.0, rmax = 20.0)
    xg = collect(0.0:0.25:rmax); tg = collect(t0:0.1:tf)
    (xg, tg, fill(T, length(xg), length(tg)), [v * min(1.0, r / 6.0) for r in xg, _ in tg])
end
sim(bk, xg, tg, Tf, Vf; kw...) = (Random.seed!(11);
    simulate_ensemble_bulk(bk, RG_L, PG_L, DENS_L, Tf, Vf, (xg, tg); kw...))

@testset "L: limits and input contract" begin

# --- L1: the comoving limit zeroes every extra momentum row ---
# The fluid is longitudinally comoving in Milne coordinates, so p_z* = 0 in this limit. If row 3 kept its initial
# value it would enter E = √(m² + p_⊥² + p_z*²) and the particle would stream slower than the fluid (−7.1 % at
# v = 0.5, T = 0.3). A box without flow cannot see this, so the test runs at v = 0.5.
@testset "L1 the comoving limit reproduces the fluid velocity at any momentum_dimensions" begin
    v = 0.5; N = 10_000
    xg, tg, Tf, Vf = flow_box(0.30, v)
    x0 = zeros(2, N); x0[1, :] .= 8.0; p0 = zeros(2, N)
    for (pdim, kw) in ((2, (;)), (3, (;)), (3, (; pz_init = :comoving)))
        t, mom, pos = sim(CPUBackend(), xg, tg, Tf, Vf; x_init = x0, p_init = p0, N_particles = N,
            Δt = 1e-3, initial_time = 0.4, final_time = 2.4, save_interval = 1.0, m = M_L,
            DsT = DST_L, dimensions = 2, momentum_dimensions = pdim, momentum_langevin = false, kw...)
        vx = mean(pos[end][1, :] .- pos[end-1][1, :]) / (t[end] - t[end-1])
        @test isapprox(vx, v; rtol = 1e-6)                       # the particle moves with the fluid
        pdim == 3 && @test all(iszero, mom[end][3, :])           # row 3 is zeroed
    end
end

# --- L2: three different limits ---
# DsT == 0 sets p = m·γ·v, the comoving limit without thermal width. DsT → 0⁺ keeps the Jüttner width and gives
# ⟨p_x⟩ = γv⟨E*⟩, which is larger. collision_mode = :none is free streaming.
@testset "L2 DsT = 0 (comoving), DsT to 0+ (thermal comoving) and :none (free streaming)" begin
    v = 0.5; N = 20_000; γ = 1 / sqrt(1 - v^2)
    xg, tg, Tf, Vf = flow_box(0.30, v)
    x0 = zeros(2, N); x0[1, :] .= 8.0
    p0 = zeros(2, N); p0[1, :] .= 1.0                            # a non-thermal LRF momentum
    px(; kw...) = mean(sim(CPUBackend(), xg, tg, Tf, Vf; x_init = x0, p_init = p0, N_particles = N,
        Δt = 1e-3, initial_time = 0.4, final_time = 2.4, save_interval = 1.0, m = M_L,
        dimensions = 2, kw...)[2][end][1, :])
    free = γ * (1.0 + v * sqrt(1 + M_L^2))                       # the t0 lab boost
    @test isapprox(px(DsT = 0.0), M_L * γ * v; rtol = 1e-6)      # cold comoving
    @test px(DsT = 1e-9) > M_L * γ * v * 1.15                    # keeps the thermal width
    # :none applies no drag, no noise and no boost pair. The residue is the t0 lab boost with its γ
    # regularisation, ½·1e-10/(1−v²) = 6.7e-11 at v = 0.5.
    for dst in (DST_L, 0.0)                                      # :none wins over any DsT
        p_free = px(DsT = dst, collision_mode = :none)
        @test isapprox(p_free, free; rtol = 1e-9)
        @test abs(p_free / free - 1) < 1e-10                     # the γ regularisation
    end
end

# --- L3: refused inputs ---
# `tau_drag` returns 0 for non-positive m, T or DsT, and the kernels read τ ≤ 0 as η_D = κ = 0. A mistyped mass
# would therefore free-stream, so m ≤ 0 and DsT < 0 are refused. DsT = 0 is legal (L2).
@testset "L3 m <= 0 and DsT < 0 are refused, DsT = 0 is not" begin
    N = 500
    xg, tg, Tf, Vf = flow_box(0.30, 0.0)
    go(; kw...) = sim(CPUBackend(), xg, tg, Tf, Vf; N_particles = N, Δt = 1e-3, initial_time = 0.4,
        final_time = 0.6, save_interval = 0.1, m = M_L, DsT = DST_L, dimensions = 2, kw...)
    @test_throws ErrorException go(m = 0.0)
    @test_throws ErrorException go(m = -M_L)
    @test_throws ErrorException go(m = NaN)
    @test_throws ErrorException go(DsT = -0.1)
    @test_throws ErrorException go(DsT = NaN)
    @test go(DsT = 0.0) isa Tuple                                # the comoving limit stays legal
    # The linear D_sT(T) = slope·max(T, Tfo) + offset is negative below −offset/slope = 0.090 GeV, so on a cold
    # box (T = 0.08) Tfo = 0.05 is refused as well. The default Tfo = 0.156 keeps it positive.
    xc, tc, Tc, Vc = flow_box(0.08, 0.0)
    cold(; kw...) = sim(CPUBackend(), xc, tc, Tc, Vc; N_particles = N, Δt = 1e-3, initial_time = 0.4,
        final_time = 0.6, save_interval = 0.1, m = M_L, DsT = DST_L, dimensions = 2, DsT_linear = true, kw...)
    @test_throws ErrorException cold(Tfo = 0.05)
    @test cold() isa Tuple
end

# --- L4: the background table and the requested window ---
# The lookup is clamped to the table. Past tgrid[end] the medium stays at its last slice and past xgrid[end] at
# its rim. Both warn, on both backends.
@testset "L4 leaving the tabulated window warns" begin
    N = 500
    xg = collect(0.0:0.25:20.0); tg = collect(0.4:0.1:2.0)
    Tf = [0.45 * (0.4 / τ)^(1 / 3) for r in xg, τ in tg]
    Vf = zeros(length(xg), length(tg))
    x0 = zeros(2, N); x0[1, :] .= 3.0; p0 = zeros(2, N)
    go(tf) = sim(CPUBackend(), xg, tg, Tf, Vf; x_init = x0, p_init = p0, N_particles = N,
        Δt = 1e-3, initial_time = 0.4, final_time = tf, save_interval = (tf - 0.4), m = M_L,
        DsT = DST_L, dimensions = 2)
    @test_logs (:warn, r"leaves the tabulated time axis") match_mode = :any go(6.0)
    # particles that finish outside the radial axis warn too
    xs = collect(0.0:0.25:2.0)
    Ts = fill(0.30, length(xs), length(tg)); Vs = zeros(length(xs), length(tg))
    xf = zeros(2, N); xf[1, :] .= 1.5
    pf = zeros(2, N); pf[1, :] .= 3.0                            # 0.89c out of a 2 fm table
    @test_logs (:warn, r"outside the tabulated radial axis") match_mode = :any sim(CPUBackend(),
        xs, tg, Ts, Vs; x_init = xf, p_init = pf, N_particles = N, Δt = 1e-3, initial_time = 0.4,
        final_time = 1.4, save_interval = 1.0, m = M_L, DsT = DST_L, dimensions = 2)
end

# --- L5: the step count and the binary representation of the endpoints ---
# 1.4 − 0.4 = 0.9999999999999999, so floor((tf − t0)/Δt) can lose a step, and then steps % save_every ≠ 0 drops
# the trailing save interval. `_step_count` snaps within 64 ulps.
@testset "L5 step count is ulp-tolerant but does not over-snap" begin
    SC = LangevInMedium.SimulateCPU._step_count
    @test SC(0.4, 1.4, 1e-3)  == 1000        # floor gives 999
    @test SC(0.4, 13.0, 1e-4) == 126_000     # floor gives 125999
    @test SC(0.4, 8.0, 1e-3)  == 7600        # floor gives 7599
    @test SC(0.4, 13.0, 5e-3) == 2520
    @test SC(0.0, 12.0, 1e-3) == 12_000
    # a real shortfall is not snapped up
    @test SC(0.4, 1.4005, 1e-3) == 1000
    @test SC(0.4, 1.4 - 1e-6, 1e-3) == 999
end

# --- L6: the FONLL sampler integrates on the actual nodes ---
# The inverse CDF is a cumulative trapezoid on the nodes. A Riemann sum with one constant spacing is first order
# on a uniform grid (−1.1 % in ⟨p⟩ at np = 300) and wrong on a non-uniform one (−45 % on a log grid).
@testset "L6 sample_particles_from_FONLL is grid-spacing correct" begin
    f(p) = p <= 0 ? 0.0 : (1.0 + (p / 2.1)^2)^(-3.1)             # FONLL-like
    ref = begin
        num = 0.0; den = 0.0; h = 1e-4
        for pp in h:h:10.0; w = pp * f(pp); num += pp * w * h; den += w * h; end
        num / den
    end
    rg = collect(range(0.0, 15.0, length = 60))
    bias(pg, N) = begin
        dens = [f(p) * exp(-r^2 / 18) for p in pg, r in rg]
        Random.seed!(5)
        _, p = LangevInMedium.sample_particles_from_FONLL(rg, pg, dens, N)
        mean(sqrt.(sum(abs2, p; dims = 1))) / ref - 1
    end
    @test abs(bias(collect(range(0.0, 10.0, length = 100)), 200_000)) < 0.01
    @test abs(bias(collect(range(0.0, 10.0, length = 300)), 200_000)) < 0.01
    # log-spaced
    @test abs(bias(vcat(0.0, exp10.(range(log10(0.02), log10(10.0), length = 299))), 200_000)) < 0.01
    # the quadrature itself
    ct = LangevInMedium.Utils._cumtrapz
    xs = vcat(0.0, exp10.(range(-2, 0, length = 400)))
    @test isapprox(ct(xs .^ 2, xs)[end], 1 / 3; rtol = 1e-3)      # ∫₀¹x²dx on a log grid
    @test isapprox(ct(fill(1.0, 5), [0.0, 0.1, 0.5, 0.9, 1.0])[end], 1.0; rtol = 1e-14)
end

# --- L7: the RTA/BGK collision probability is exponential ---
# Pcol = −expm1(−Δt·dil/τ_n) is the per-step probability at any Δt. The linear form Δt/τ_n relaxes too fast, by a
# factor 1.22 at Δt = 0.2 fm here (τ_n = 0.5976 fm).
@testset "L7 RTA relaxes at 1/tau_n at any step size" begin
    T = 0.30; N = 60_000
    τn = tau_n_main3(T, M_L, DST_L)
    xg = collect(0.0:0.5:200.0); tg = collect(0.0:0.25:2.0)
    Tf = fill(T, length(xg), length(tg)); Vf = zeros(size(Tf))
    x0 = zeros(2, N); x0[1, :] .= 50.0; p0 = zeros(2, N); p0[1, :] .= 1.0
    rate(dt) = begin
        t, mom, _ = sim(CPUBackend(), xg, tg, Tf, Vf; x_init = x0, p_init = p0, N_particles = N,
            Δt = dt, initial_time = 0.0, final_time = 1.0, save_interval = 0.5, m = M_L,
            DsT = DST_L, dimensions = 2, collision_mode = :rta)
        -log(abs(mean(mom[end][1, :]) / mean(mom[1][1, :]))) / (t[end] - t[1])
    end
    # 1/√N ≈ 0.4 %, so 3 % holds the statistics and still catches the linear form at Δt = 0.2
    for dt in (0.01, 0.05, 0.20)
        @test isapprox(rate(dt) * τn, 1.0; rtol = 0.03)
    end
end

# --- L8: reflecting_boundary ---
# A specular wall must leave the uniform disc measure invariant.
@testset "L8 reflecting_boundary preserves the uniform disc measure" begin
    rmax = 6.0; N = 12_000
    xg = collect(0.0:0.1:rmax); tg = collect(0.0:0.5:8.0)
    Tf = fill(0.30, length(xg), length(tg)); Vf = zeros(size(Tf))
    u = rand(MersenneTwister(21), N); φ = 2π .* rand(MersenneTwister(22), N)
    r0 = rmax .* sqrt.(u)
    x0 = vcat((r0 .* cos.(φ))', (r0 .* sin.(φ))')
    p0 = 0.5 .* randn(MersenneTwister(23), 2, N)
    _, _, pos = sim(CPUBackend(), xg, tg, Tf, Vf; x_init = x0, p_init = p0, N_particles = N,
        Δt = 1e-3, initial_time = 0.0, final_time = 6.0, save_interval = 6.0, m = M_L,
        DsT = DST_L, dimensions = 2, reflecting_boundary = true)
    r = sqrt.(sum(abs2, pos[end]; dims = 1))[:]
    @test maximum(r) <= rmax + 1e-9
    @test isapprox(mean(r), 2rmax / 3; rtol = 0.01)
    @test isapprox(mean(r .^ 2), rmax^2 / 2; rtol = 0.01)
end

# --- L9: collision_mode = :none ---
# Free streaming: constant momenta and straight lines at p/E. The Bjorken redshift still applies when asked for,
# since dp_z/dτ = −p_z/τ is the longitudinal free-streaming law.
@testset "L9 collision_mode = :none is free streaming" begin
    N = 2_000; t0 = 0.4; tf = 2.4
    xg, tg, Tf, Vf = flow_box(0.30, 0.5)
    x0 = zeros(2, N); x0[1, :] .= 8.0
    p0 = zeros(2, N); p0[1, :] .= 0.7; p0[2, :] .= 0.3
    t, mom, pos = sim(CPUBackend(), xg, tg, Tf, Vf; x_init = x0, p_init = p0, N_particles = N,
        Δt = 1e-3, initial_time = t0, final_time = tf, save_interval = (tf - t0) / 2, m = M_L,
        DsT = DST_L, dimensions = 2, collision_mode = :none)
    @test mom[end] == mom[1]                                     # constant momenta
    E = sqrt(M_L^2 + mom[1][1, 1]^2 + mom[1][2, 1]^2)
    @test isapprox(pos[end][1, 1] - pos[1][1, 1], (tf - t0) * mom[1][1, 1] / E; rtol = 1e-9)
    # only the redshift acts on a p_z row, and p_z* = 0 stays 0
    _, m3, _ = sim(CPUBackend(), xg, tg, Tf, Vf; x_init = x0, p_init = p0, N_particles = N,
        Δt = 1e-3, initial_time = t0, final_time = tf, save_interval = tf - t0, m = M_L,
        DsT = DST_L, dimensions = 2, momentum_dimensions = 3, pz_init = :comoving,
        bjorken_redshift = true, collision_mode = :none)
    @test all(iszero, m3[end][3, :])
    @test m3[end][1:2, :] == m3[1][1:2, :]
end

end # testset L
