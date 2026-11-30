# test_simulate2d.jl: the driver on a 2-D background.
#
# `simulate_ensemble_bulk` is given a 3-element grid, a T[x, y, t] table and the flow as a pair (u^x, u^y). On a
# radial background it must reproduce the radial run. Both runs draw the same random numbers in the same order,
# so they differ only through the interpolants (v(r, t) bilinear, (u^x, u^y)(x, y, t) trilinear). The test compares
# ensemble moments and requires the difference to fall under refinement.
#
#   julia --project=. test/test_simulate2d.jl

using Test, Printf, Random

# CUDA is optional. The GPU testset is skipped without a device.
const HAVE_CUDA = try
    @eval using CUDA
    Base.invokelatest(() -> CUDA.functional())
catch
    false
end

using LangevInMedium

const M    = 1.5
const DsT  = 0.2
const TAU0 = 0.6
const TAUF = 3.0

"""A radial medium, tabulated as v(r,t) and as the vector (u^x,u^y)(x,y,t)."""
function backgrounds(; nr = 81, nxy = 161, nt = 21, rmax = 10.0)
    rs = collect(range(0.0, rmax; length = nr))
    ts = collect(range(TAU0, TAUF; length = nt))
    Tf(r, t) = 0.45 * (TAU0/t)^(1/3) * exp(-(r/6.0)^2) + 0.06
    vf(r, t) = 0.55 * tanh(r/4.0) * (t/TAUF)^0.4

    T2 = [Tf(r, t) for r in rs, t in ts]
    V2 = [vf(r, t) for r in rs, t in ts]

    xs = collect(range(-rmax, rmax; length = nxy))
    ys = collect(range(-rmax, rmax; length = nxy))
    T3 = [Tf(hypot(x,y), t) for x in xs, y in ys, t in ts]
    UX = [(r = hypot(x,y); r < 1e-12 ? 0.0 : vf(r,t)*x/r) for x in xs, y in ys, t in ts]
    UY = [(r = hypot(x,y); r < 1e-12 ? 0.0 : vf(r,t)*y/r) for x in xs, y in ys, t in ts]
    return (rs, ts, T2, V2, xs, ys, T3, UX, UY)
end

"""Identical initial particles for both runs, so only the background differs."""
function ic(n; seed = 4242)
    rng = MersenneTwister(seed)
    x = zeros(2, n); p = zeros(2, n)
    for i in 1:n
        r = 4.0*sqrt(rand(rng)); φ = 2π*rand(rng)
        x[1,i] = r*cos(φ); x[2,i] = r*sin(φ)
        p[1,i] = 1.2*randn(rng); p[2,i] = 1.2*randn(rng)
    end
    return x, p
end

function run_case(grid, Tfield, Vfield, x0, p0; backend = CPUBackend(), kw...)
    Random.seed!(20260903)
    return simulate_ensemble_bulk(backend, nothing, nothing, nothing,
        Tfield, Vfield, grid;
        N_particles = size(x0, 2), Δt = 0.004,
        initial_time = TAU0, final_time = TAUF, save_interval = TAUF - TAU0,
        m = M, DsT = DsT, dimensions = 2, momentum_dimensions = 3,
        x_init = x0, p_init = p0, kw...)
end

# the driver returns (time_points, momenta, positions), each snapshot list a Vector of matrices
moments(res) = begin
    mom = res[2][end]; pos = res[3][end]
    (p2 = sum(abs2, mom)/size(mom,2), x2 = sum(abs2, pos)/size(pos,2),
     px = sum(mom[1,:])/size(mom,2))
end

@testset "simulate_ensemble_bulk on a 2-D background" begin

    @testset "1. a radial 2-D background reproduces the radial run" begin
        errs = Float64[]
        for nref in (1, 2)
            rs, ts, T2, V2, xs, ys, T3, UX, UY = backgrounds(; nr = 80*nref+1, nxy = 160*nref+1)
            x0, p0 = ic(4000)
            a = run_case((rs, ts), T2, V2, x0, p0)
            b = run_case((xs, ys, ts), T3, (UX, UY), x0, p0)
            ma, mb = moments(a), moments(b)
            e = max(abs(ma.p2-mb.p2)/ma.p2, abs(ma.x2-mb.x2)/ma.x2)
            push!(errs, e)
            @printf("  refine x%d : <p^2> %.6f vs %.6f   <x^2> %.4f vs %.4f   rel %.3e\n",
                    nref, ma.p2, mb.p2, ma.x2, mb.x2, e)
        end
        @test errs[1] < 5e-3
        @test errs[2] < errs[1]
        @printf("  agrees to %.1e and improves %.2fx on refinement\n",
                errs[2], errs[1]/errs[2])
    end

    @testset "2. an elliptic flow differs from the radial one" begin
        # A driver that ignored the vector field would pass test 1.
        rs, ts, T2, V2, xs, ys, T3, UX, UY = backgrounds()
        EX = similar(UX); EY = similar(UY)
        for (i, x) in enumerate(xs), (j, y) in enumerate(ys), (k, t) in enumerate(ts)
            r = hypot(x, y)
            s = r < 1e-12 ? 0.0 : 1.0
            # a stronger push along x than along y, an m = 2 flow field
            EX[i,j,k] = s * UX[i,j,k] * 1.30
            EY[i,j,k] = s * UY[i,j,k] * 0.70
        end
        x0, p0 = ic(4000)
        rad = moments(run_case((xs, ys, ts), T3, (UX, UY), x0, p0))
        ell = moments(run_case((xs, ys, ts), T3, (EX, EY), x0, p0))
        @printf("  radial <p^2> %.5f   elliptic <p^2> %.5f   (%.1f%% apart)\n",
                rad.p2, ell.p2, 100*abs(rad.p2-ell.p2)/rad.p2)
        @test abs(rad.p2 - ell.p2)/rad.p2 > 0.01
    end

    @testset "3. GPU end to end on a 2-D background" begin
        if !HAVE_CUDA
            @warn "CUDA not functional: the 2-D GPU driver run is skipped (P10 in test_kernel_parity.jl covers the kernels)"
        else
            rs, ts, T2, V2, xs, ys, T3, UX, UY = backgrounds()
            # a flow with an m = 2 component
            EX = [UX[i,j,k]*1.25 for i in eachindex(xs), j in eachindex(ys), k in eachindex(ts)]
            EY = [UY[i,j,k]*0.75 for i in eachindex(xs), j in eachindex(ys), k in eachindex(ts)]
            x0, p0 = ic(8000)
            c = run_case((xs, ys, ts), T3, (EX, EY), x0, p0)
            g = run_case((xs, ys, ts), T3, (EX, EY), x0, p0; backend = GPUBackend())

            # snapshot 1 is the boosted initial state, deterministic on both backends
            d1 = maximum(abs.(Array(g[2][1]) .- c[2][1]))
            @printf("  snapshot 1 (deterministic): max |gpu - cpu| = %.3e\n", d1)
            @test d1 < 1e-12

            # the evolved states use different noise and are compared statistically
            mc, mg = moments(c), moments(g)
            rp = abs(mc.p2 - mg.p2)/mc.p2; rx = abs(mc.x2 - mg.x2)/mc.x2
            @printf("  evolved: <p^2> cpu %.5f gpu %.5f (%.2f%%)   <x^2> cpu %.4f gpu %.4f (%.2f%%)\n",
                    mc.p2, mg.p2, 100rp, mc.x2, mg.x2, 100rx)
            @test rp < 0.03 && rx < 0.03
        end
    end

    @testset "4. the input contract is enforced" begin
        rs, ts, T2, V2, xs, ys, T3, UX, UY = backgrounds()
        x0, p0 = ic(200)
        # 3-element grid but a 2-D temperature table
        @test_throws ErrorException run_case((xs, ys, ts), T2, (UX, UY), x0, p0)
        # 3-element grid but a scalar flow table
        @test_throws ErrorException run_case((xs, ys, ts), T3, V2, x0, p0)
        # grids that do not match the table
        @test_throws ErrorException run_case((xs, ys[1:end-1], ts), T3, (UX, UY), x0, p0)
        # V2Evolution would double-count the anisotropy of a 2-D background
        @test_throws ErrorException run_case((xs, ys, ts), T3, (UX, UY), x0, p0;
                                             V2Evolutionn = V2, psi2 = 0.0)
        println("  shape, vector-flow, grid-match and V2 double-count all refused")
    end
end
