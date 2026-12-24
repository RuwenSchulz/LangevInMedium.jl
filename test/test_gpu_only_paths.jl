# test_gpu_only_paths.jl: two GPU-only features, and one path where the GPU driver once differed from the CPU driver.
#
#   `freezeout_capture`    latches each particle at its T = Tfo crossing in place of the history
#   `integrator_mode = 1`  drift-midpoint drag
#   `collision_mode = :none` with `position_diffusion`   the positions diffuse on both backends. Until December 2026 the GPU
#                          driver never drew this noise, and the positions stood still.
#
# The background temperature depends on τ only. Every particle then crosses at the same time, which follows
# to machine precision from the same interpolated field the kernel reads. It is the crossing of the
# piecewise-linear T, which `freezeout_interp = true` should find.
#
#   julia --project=. test/test_gpu_only_paths.jl
ENV["LIM_QUIET"] = "1"
using Test, Random, Statistics, LinearAlgebra

const HAVE_CUDA = try
    @eval using CUDA
    Base.invokelatest(() -> CUDA.functional())
catch
    false
end
using LangevInMedium

"variance per axis over 2Dt, for particles at rest in a static bath of uniform T that stream freely and diffuse in position"
function free_stream_diffusion(backend; N = 100_000, DsT = 0.24, T = 0.25, tf = 2.0)
    Random.seed!(11)
    xg = collect(0.0:0.5:60.0); tg = collect(0.0:0.5:4.0)
    rg = collect(0.0:0.5:20.0); pg = collect(0.05:0.1:8.0)
    out = Base.invokelatest(simulate_ensemble_bulk, backend, rg, pg, ones(length(pg), length(rg)),
        fill(T, length(xg), length(tg)), zeros(length(xg), length(tg)), (xg, tg);
        x_init = zeros(2, N), p_init = zeros(2, N), N_particles = N, Δt = 0.05, initial_time = 0.0, final_time = tf,
        save_interval = 1.0, m = 1.5, DsT = DsT, dimensions = 2, collision_mode = :none, position_diffusion = true)
    x = Array(out[3][end])
    D = DsT / T * 0.1973269804                       # fm
    return [mean(abs2, x[d, :]) / (2D * tf) for d in 1:2]
end

@testset "F6 free streaming with position diffusion: ⟨x²⟩ = 2Dt per axis (CPU)" begin
    @test all(abs.(free_stream_diffusion(CPUBackend()) .- 1) .< 5 * sqrt(2 / 100_000))
end

if !HAVE_CUDA
    @warn "CUDA not functional: the GPU-only paths (freezeout_capture, integrator_mode = 1) are not covered"
else
    const KC = LangevInMedium.KernelsCPU
    const M, NP = 1.5, 100_000

    # Bjorken cooling without radial dependence: one crossing time for the whole ensemble
    const TAU0, TFO = 0.6, 0.155
    const XGF = collect(0.0:0.5:60.0)
    const TGF = collect(TAU0:0.05:12.0)
    # T₀ = 0.30 puts the crossing at τ_c ≈ 4.35 fm, inside the table.
    const TFF = [0.30*(TAU0/τ)^(1/3) for r in XGF, τ in TGF]
    const VFF = zeros(length(XGF), length(TGF))

    "Crossing of the piecewise-linear interpolated T, the field the kernel sees."
    function tau_cross(Tfo)
        f(τ) = KC.interpolate_2d_cpu(XGF, TGF, TFF, 0.0, τ) - Tfo
        lo, hi = TAU0, last(TGF)
        f(lo) > 0 || error("T(τ₀) already below Tfo"); f(hi) < 0 || error("never crosses")
        for _ in 1:200
            mid = (lo + hi)/2
            f(mid) > 0 ? (lo = mid) : (hi = mid)
        end
        (lo + hi)/2
    end
    const TAUC = tau_cross(TFO)

    function fo_run(; dt, interp, tf = 7.0, N = NP, Tfo = TFO, seed = 5, DsT = 1e6)
        Random.seed!(seed)
        rg = collect(0.0:0.5:20.0); pg = collect(0.05:0.1:8.0); dens = ones(length(pg), length(rg))
        x0 = 2.0 .* randn(2, N); p0 = 0.8 .* randn(2, N)
        Base.invokelatest(simulate_ensemble_bulk, GPUBackend(), rg, pg, dens, TFF, VFF, (XGF, TGF);
            x_init = x0, p_init = p0, N_particles = N, Δt = dt, initial_time = TAU0,
            final_time = TAU0 + tf, save_interval = 1.0, m = M, DsT = DsT, dimensions = 2,
            Tfo = Tfo, freezeout_capture = true, freezeout_interp = interp)
    end

    @testset "F6 free streaming with position diffusion: ⟨x²⟩ = 2Dt per axis (GPU)" begin
        @test all(abs.(free_stream_diffusion(GPUBackend()) .- 1) .< 5 * sqrt(2 / 100_000))
    end

    @testset "F1 freeze-out capture books the T = Tfo crossing" begin
        @test 3.0 < TAUC < 6.0
        dt = 2e-3
        fo = fo_run(; dt = dt, interp = true)
        @test keys(fo) == (:pos, :mom, :tau, :flag)
        @test size(fo.pos) == (2, NP) && size(fo.mom) == (2, NP) && length(fo.tau) == NP
        @test all(==(1.0), fo.flag)                       # every particle crosses on this background
        @test all(isfinite, fo.pos) && all(isfinite, fo.mom)
        # The crossing is the same for every particle, and interp = true finds it far better than a step.
        @test maximum(abs, fo.tau .- TAUC) < 1e-6
        @info "F1 interp=true: |τ_fo − τ_c| max = $(maximum(abs, fo.tau .- TAUC)) (Δt = $dt, τ_c = $(round(TAUC; digits = 6)))"
    end

    @testset "F2 freezeout_interp removes the booking lag of the raw mode" begin
        # All particles cross on the same step, so the raw lag is one predictable offset: the raw mode must
        # book the first sampled time below Tfo.
        "first τ = τ₀ + n·Δt at which the interpolated T drops below Tfo"
        function first_below(dt)
            n = 1
            while KC.interpolate_2d_cpu(XGF, TGF, TFF, 0.0, TAU0 + n*dt) >= TFO
                n += 1
                n > 10^7 && error("no crossing")
            end
            TAU0 + n*dt
        end
        rawerr = Float64[]; interperr = Float64[]
        for dt in (8e-3, 4e-3, 1e-3)
            raw = fo_run(; dt = dt, interp = false, N = 20_000)
            itp = fo_run(; dt = dt, interp = true,  N = 20_000)
            want = first_below(dt)
            @test all(==(1.0), raw.flag) && all(==(1.0), itp.flag)
            # the raw booking is the sampled step, for every particle
            @test maximum(abs, raw.tau .- want) < 1e-12
            # which lies within one Δt above the crossing
            @test 0 < want - TAUC <= dt + 1e-12
            push!(rawerr, want - TAUC)
            push!(interperr, maximum(abs, itp.tau .- TAUC))
        end
        # The interpolated mode is better at every step. Its residual does not follow Δt: it comes from the
        # kink of T at a τ node (spacing 0.05 fm), since linear interpolation is exact only within a cell.
        @test all(interperr .< 1e-4)
        @test all(interperr .< 0.2 .* rawerr)
        @test rawerr[1] > rawerr[3]                       # the raw lag shrinks with Δt
        @info "F2 raw lag (τ_booked − τ_c) at Δt = 8e-3, 4e-3, 1e-3: $(round.(rawerr; sigdigits = 3));  interp residual: $(round.(interperr; sigdigits = 3))"
    end

    @testset "F3 the latch fires once and the run continues" begin
        # Running longer past the crossing must not move what was booked. The particles keep propagating,
        # but `fo_flag` gates the write.
        a = fo_run(; dt = 4e-3, interp = true, tf = 5.5,  N = 40_000, seed = 9)
        b = fo_run(; dt = 4e-3, interp = true, tf = 9.0, N = 40_000, seed = 9)
        @test all(==(1.0), a.flag) && all(==(1.0), b.flag)
        @test maximum(abs, a.tau .- b.tau) < 1e-9
        # same seed, so the positions agree up to the noise of the very small drag
        @test isapprox(mean(sqrt.(sum(abs2, a.pos; dims = 1))), mean(sqrt.(sum(abs2, b.pos; dims = 1))); rtol = 1e-3)
        # a particle that never gets cold enough stays unflagged
        cold = fo_run(; dt = 4e-3, interp = true, tf = 1.0, N = 20_000, Tfo = 0.01)
        @test all(==(0.0), cold.flag)
        @test all(==(0.0), cold.tau)
    end

    @testset "F4 the booked position is the trajectory at the crossing" begin
        # With negligible drag the particles free-stream, so x(τ_c) = x₀ + (p/E)(τ_c − τ₀). The kernel must
        # interpolate the position to the crossing as well as the time.
        Random.seed!(31)
        N = 40_000
        rg = collect(0.0:0.5:20.0); pg = collect(0.05:0.1:8.0); dens = ones(length(pg), length(rg))
        x0 = 2.0 .* randn(2, N); p0 = 0.8 .* randn(2, N)
        fo = Base.invokelatest(simulate_ensemble_bulk, GPUBackend(), rg, pg, dens, TFF, VFF, (XGF, TGF);
            x_init = x0, p_init = p0, N_particles = N, Δt = 2e-3, initial_time = TAU0,
            final_time = TAU0 + 7.0, save_interval = 1.0, m = M, DsT = 1e8, dimensions = 2,
            Tfo = TFO, freezeout_capture = true, freezeout_interp = true)
        E = sqrt.(M^2 .+ vec(sum(abs2, p0; dims = 1)))
        want = x0 .+ (p0 ./ E') .* (TAUC - TAU0)
        @test maximum(abs, fo.pos .- want) < 5e-3          # free streaming and a residual O(Δt) kick
        @test maximum(abs, fo.mom .- p0) < 5e-3            # momenta almost unchanged
        @info "F4 |x_fo − x₀ − v(τ_c−τ₀)| max = $(round(maximum(abs, fo.pos .- want); sigdigits = 3))"
    end

    @testset "F5 integrator_mode = 1 makes the Δt bias larger" begin
        # The drift midpoint is meant to remove the O(ηΔt) bias of the pre-point relativistic drag. It does
        # not. On a uniform bath, against the 2-D Jüttner ⟨p²⟩ (N = 10⁶, SEM 0.14 %):
        #
        #     ηΔt      mode 0      mode 1     ratio
        #     0.05    −1.03 %     −1.74 %      1.70
        #     0.10    −1.36 %     −3.49 %      2.57
        #     0.20    −3.23 %     −6.53 %      2.02
        #     0.30    −4.26 %     −9.19 %      2.16
        #
        # The bias keeps its sign, roughly doubles, and stays linear in Δt. The predictor is a drag half-step
        # without noise, p_mid = exp(−η_eff Δt/2)·p, so E_mid < E and the midpoint drag is always larger than
        # the pre-point one. In the stationary state the noise raises ⟨p²⟩ as much as the drag lowers it, so
        # the correct midpoint energy is close to the pre-point energy.
        # Known defect, not fixed, since a fix changes what mode 1 computes. Mode 0 is the default.
        using QuadGK
        T = 0.30
        function jm(g)
            n, _ = quadgk(p -> g(p)*p*exp(-(sqrt(p^2 + M^2) - M)/T), 0, Inf; rtol = 1e-10)
            d, _ = quadgk(p ->      p*exp(-(sqrt(p^2 + M^2) - M)/T), 0, Inf; rtol = 1e-10)
            n/d
        end
        p2ref = jm(p -> p^2)
        DsT = 0.11634
        η = (T^2/(M*DsT))/GevInvTofm                 # fm⁻¹
        xg = collect(0.0:0.5:400.0); tg = collect(0.0:0.25:(14/η + 2))
        Tf = fill(T, length(xg), length(tg)); Vf = zeros(length(xg), length(tg))
        rg = collect(0.0:0.5:20.0); pg = collect(0.05:0.1:8.0); dens = ones(length(pg), length(rg))
        N = 400_000
        sem = sqrt(2/N)
        bias = Dict{Tuple{Float64,Int},Float64}()
        for ed in (0.10, 0.30), mode in (0, 1)
            dt = ed/η
            Random.seed!(41)
            p0 = sqrt(M*T) .* randn(2, N)
            _, mom, _ = Base.invokelatest(simulate_ensemble_bulk, GPUBackend(), rg, pg, dens, Tf, Vf, (xg, tg);
                x_init = zeros(2, N), p_init = p0, N_particles = N, Δt = dt, initial_time = 0.0,
                final_time = 12/η, save_interval = 6/η, m = M, DsT = DsT, dimensions = 2,
                Tfo = 0.0, integrator_mode = mode)
            bias[(ed, mode)] = mean(sum(abs2, mom[end]; dims = 1))/p2ref - 1
        end
        @info "F5 ⟨p²⟩/Jüttner − 1  (SEM $(round(sem; sigdigits=2))):  " *
              "ηΔt=0.10 mode0 $(round(bias[(0.10,0)]; sigdigits=3)) mode1 $(round(bias[(0.10,1)]; sigdigits=3));  " *
              "ηΔt=0.30 mode0 $(round(bias[(0.30,0)]; sigdigits=3)) mode1 $(round(bias[(0.30,1)]; sigdigits=3))"
        for ed in (0.10, 0.30)
            b0, b1 = bias[(ed, 0)], bias[(ed, 1)]
            @test b0 < -4sem                        # the pre-point bias is negative
            @test b1 < -4sem                        # so is the bias of mode 1
            @test abs(b1) > abs(b0) + 4sem          # which is larger
            @test 1.3 < b1/b0 < 3.5                 # by roughly a factor of two
            # expected fail: passes once mode 1 removes the bias
            @test_broken abs(b1) < abs(b0)
        end
        # the CPU refuses the mode it does not implement
        @test_throws ErrorException simulate_ensemble_bulk(CPUBackend(), rg, pg, dens, Tf, Vf, (xg, tg);
            N_particles = 10, Δt = 1e-2, final_time = 0.1, save_interval = 0.1, integrator_mode = 1)
    end
end
