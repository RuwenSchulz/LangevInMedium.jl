#=
   test_flow_direction2d.jl: the flow direction on a 2-D (x, y, τ) background.

   On a radial table the flow points along r̂. On a 2-D table it points along û = (v^x, v^y)/|v|, and the
   kernels must use û. Two places read the direction.

     1. `proper_time_kicks` dilates the kick by 1/(γ(1 + v⃗·k⃗/E*)), on the CPU and the GPU, for OU and RTA.
     2. The cold-comoving kernel (DsT == 0) sets p = m·γ·v along the flow.

   An azimuthal flow separates û from r̂. With r̂ in place of û, ⟨p·û⟩ comes out 13 % too low and a spurious
   ⟨p·r̂⟩ = +0.149 GeV appears at |v| = 0.5, T = 0.3 GeV.

   Gates:  F1  cold comoving on a uniform x-flow: every particle carries p = m·γ·v·x̂ (with the engine's
               regularised γ) to 1e-12, on the CPU and on the GPU
           F2  proper_time_kicks with OU: an azimuthal flow reaches the boosted-Jüttner ⟨p·û⟩, as a radial
               flow of the same |v| does, and its ⟨p·r̂⟩ vanishes
           F3  the same for collision_mode = :rta

   Run: julia --project=. test/test_flow_direction2d.jl
=#
using Test, Printf, Random, Statistics

# CUDA is optional. The GPU halves are skipped without a device.
const HAVE_CUDA_FD = try
    @eval using CUDA
    Base.invokelatest(() -> CUDA.functional())
catch
    false
end
using LangevInMedium

const M_FD  = 1.5
const T_FD  = 0.3
const V_FD  = 0.5
const R0_FD = 12.0            # far from the axis, where the flow gradient ~ v/r is small

"Uniform T; the flow is `:radial` (v r̂), `:azimuthal` (v φ̂) or `:uniform_x` (v x̂), |v| = V_FD."
function box_fd(flow::Symbol; L = 24.0, nx = 161)
    xs = collect(range(-L, L; length = nx)); ys = copy(xs); ts = collect(range(1.0, 12.0; length = 3))
    Tg = fill(T_FD, nx, nx, length(ts))
    vx = zeros(nx, nx, length(ts)); vy = zeros(nx, nx, length(ts))
    for k in eachindex(ts), j in 1:nx, i in 1:nx
        x, y = xs[i], ys[j]; r = hypot(x, y)
        s = V_FD * min(1.0, r / 2)                    # regular at the origin
        if flow === :uniform_x
            vx[i, j, k] = V_FD
        elseif r > 1e-12
            if flow === :radial
                vx[i, j, k] = s * x / r; vy[i, j, k] = s * y / r
            else
                vx[i, j, k] = -s * y / r; vy[i, j, k] = s * x / r
            end
        end
    end
    xs, ys, ts, Tg, vx, vy
end

"The boosted Jüttner ⟨p·û⟩ counted at fixed lab time (weight E/E*), by rejection sampling in 3-D."
function boosted_juttner_along(; N = 2_000_000, rng = Xoshiro(3))
    γ = 1 / sqrt(1 - V_FD^2); sw = 0.0; swp = 0.0; n = 0
    while n < N
        k = -T_FD * log(rand(rng) * rand(rng) * rand(rng))     # proposal Gamma(3, T) ∝ k² e^{−k/T}
        E = sqrt(k^2 + M_FD^2)
        rand(rng) < exp(-(E - k) / T_FD) || continue           # target k² e^{−E/T}
        kx = k * (2rand(rng) - 1)
        w = (E + V_FD * kx) / E
        sw += w; swp += w * γ * (kx + V_FD * E); n += 1
    end
    swp / sw
end

"Run to stationarity (≈ 9 drag times) and return ⟨p·û⟩, ⟨p·r̂⟩ (azimuthal only) and their SEMs."
function stationary_fd(backend, flow; mode = :langevin, N = 40_000, seed = 77)
    xs, ys, ts, Tg, vx, vy = box_fd(flow)
    Random.seed!(seed); HAVE_CUDA_FD && backend isa GPUBackend && CUDA.seed!(seed)
    φ = 2π .* rand(N)
    pos = vcat((R0_FD .* cos.(φ))', (R0_FD .* sin.(φ))'); mom = 0.3 .* randn(3, N)
    _, momh, posh = simulate_ensemble_bulk(backend, nothing, nothing, nothing, Tg, (vx, vy), (xs, ys, ts);
        N_particles = N, Δt = 0.005, initial_time = 1.0, final_time = 9.0, save_interval = 8.0,
        m = M_FD, DsT = 0.01, dimensions = 2, momentum_dimensions = 3, collision_mode = mode,
        x_init = pos, p_init = mom, proper_time_kicks = true)
    P = momh[end]; X = posh[end]
    along = zeros(N); outward = zeros(N)
    for a in 1:N
        x, y = X[1, a], X[2, a]; r = hypot(x, y)
        ux, uy = flow === :radial ? (x / r, y / r) : (-y / r, x / r)
        along[a] = P[1, a] * ux + P[2, a] * uy
        outward[a] = P[1, a] * x / r + P[2, a] * y / r
    end
    (along = mean(along), se_along = std(along) / sqrt(N),
     outward = mean(outward), se_out = std(outward) / sqrt(N))
end

@testset "flow direction on a 2-D background" begin
    W = boosted_juttner_along()

    @testset "F1 cold comoving sets m·γ·v along the flow" begin
        xs, ys, ts, Tg, vx, vy = box_fd(:uniform_x)
        pxe = M_FD * V_FD / sqrt(1 - V_FD^2 + 1e-10)           # the kernels' regularised γ
        backends = HAVE_CUDA_FD ? (CPUBackend(), GPUBackend()) : (CPUBackend(),)
        HAVE_CUDA_FD || @info "F1: no CUDA device, GPU half skipped"
        for bk in backends
            Random.seed!(5); N = 5_000
            φ = 2π .* rand(N); pos = vcat((5 .* cos.(φ))', (5 .* sin.(φ))'); mom = 0.3 .* randn(3, N)
            _, momh, _ = simulate_ensemble_bulk(bk, nothing, nothing, nothing, Tg, (vx, vy), (xs, ys, ts);
                N_particles = N, Δt = 0.01, initial_time = 1.0, final_time = 1.05, save_interval = 0.05,
                m = M_FD, DsT = 0.0, dimensions = 2, momentum_dimensions = 3, x_init = pos, p_init = mom)
            P = momh[end]
            @printf("  F1 %-10s max|p_x − mγv| = %.2e   max|p_y| = %.2e   max|p_z| = %.2e\n",
                    nameof(typeof(bk)), maximum(abs.(P[1, :] .- pxe)), maximum(abs.(P[2, :])), maximum(abs.(P[3, :])))
            @test maximum(abs.(P[1, :] .- pxe)) < 1e-12
            @test maximum(abs.(P[2, :])) < 1e-12
            @test maximum(abs.(P[3, :])) == 0.0
        end
    end

    for (gate, mode) in (("F2", :langevin), ("F3", :rta))
        @testset "$gate proper_time_kicks ($mode): azimuthal flow = radial flow = boosted Jüttner" begin
            backends = HAVE_CUDA_FD ? ((CPUBackend(), 40_000), (GPUBackend(), 200_000)) : ((CPUBackend(), 40_000),)
            HAVE_CUDA_FD || @info "$gate: no CUDA device, GPU half skipped"
            for (bk, N) in backends
                rad = stationary_fd(bk, :radial; mode = mode, N = N)
                azi = stationary_fd(bk, :azimuthal; mode = mode, N = N)
                @printf("  %s %-10s ⟨p·û⟩ radial %.4f ± %.4f (%+.2f %%)  azimuthal %.4f ± %.4f (%+.2f %%)  azimuthal ⟨p·r̂⟩ %+.4f ± %.4f   [W = %.4f]\n",
                        gate, nameof(typeof(bk)), rad.along, rad.se_along, 100 * (rad.along / W - 1),
                        azi.along, azi.se_along, 100 * (azi.along / W - 1), azi.outward, azi.se_out, W)
                # With r̂ for the flow direction the azimuthal case sits at −13 % with ⟨p·r̂⟩ = +0.149. The
                # gradient corrections of the two geometries are O(1 %), so 3 % separates the two.
                @test abs(azi.along / W - 1) < 0.03
                @test abs(rad.along / W - 1) < 0.03
                @test abs(azi.outward) < 0.03
            end
        end
    end
end
