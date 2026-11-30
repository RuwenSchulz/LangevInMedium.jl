# test_boost2d.jl: the boost kernels on a 2-D (vector) background.
#
#   1. On a radial vector field u = v(r, t) r̂ the 2-D path agrees with the radial path up to interpolation
#      error. The two interpolate different tables, and the magnitude of two interpolated components is
#      not the interpolated magnitude. The test refines both tables and requires the difference to fall. A
#      wrong direction or sign would not converge.
#   2. Rest frame then lab frame is the identity on a non-radial flow, up to the regularisation
#      γ = 1/√(1 − v² + 1e-10). The radial path is the control and carries the same error.
#   3. On a rotational flow the 2-D path differs from the radial path. Otherwise 1 and 2 would pass for a
#      kernel that ignores the vector field.
#   4. `radial_mode` (a p_r row only) cannot represent a boost along a non-radial flow and refuses it.
#
#   julia --project=. test/test_boost2d.jl

using Test, Printf, Random

using LangevInMedium
using LangevInMedium.KernelsCPU: kernel_boost_to_rest_frame_cpu!, kernel_boost_to_lab_frame_cpu!

const M  = 1.5
const T0 = 0.0
const DT = 0.01

"""Grids and a radial flow field, tabulated both as v(r,t) and as the vector (u^x, u^y)(x,y,t)."""
function radial_pair(; vmax = 0.55, nr = 41, nxy = 65)
    rs = collect(range(0.0, 8.0; length = nr))
    ts = collect(range(0.0, 2.0; length = 11))
    vfun(r, t) = vmax * tanh(r/3.0) * (0.6 + 0.2t)
    V2 = [vfun(r, t) for r in rs, t in ts]

    xs = collect(range(-8.0, 8.0; length = nxy))
    ys = collect(range(-8.0, 8.0; length = nxy))
    VX = [(hypot(x,y) < 1e-12 ? 0.0 : vfun(hypot(x,y), t) * x/hypot(x,y)) for x in xs, y in ys, t in ts]
    VY = [(hypot(x,y) < 1e-12 ? 0.0 : vfun(hypot(x,y), t) * y/hypot(x,y)) for x in xs, y in ys, t in ts]
    return (rs, ts, V2, xs, ys, VX, VY)
end

function sample_particles(n; seed = 20260903)
    rng = MersenneTwister(seed)
    pos = zeros(2, n); mom = zeros(3, n)
    for i in 1:n
        # keep well inside the tabulated disc so nothing is clamped
        r = 0.3 + 5.0*rand(rng); φ = 2π*rand(rng)
        pos[1,i] = r*cos(φ); pos[2,i] = r*sin(φ)
        for d in 1:3; mom[d,i] = 2.0*(2rand(rng)-1); end
    end
    return pos, mom
end

@testset "boost kernels on a 2-D background" begin

    rs, ts, V2, xs, ys, VX, VY = radial_pair()

    @testset "1. reduces to the radial path on a radial field" begin
        # Refine both tables together: interpolation error falls, a logic error does not.
        prev = NaN; errs = Float64[]
        for nref in (1, 2, 4)
            rs2, ts2, V22, xs2, ys2, VX2, VY2 = radial_pair(; nr = 40*nref + 1, nxy = 64*nref + 1)
            pos, mom = sample_particles(3000)
            a = copy(mom); b = copy(mom)
            kernel_boost_to_rest_frame_cpu!(a, pos, rs2, ts2, V22, M, size(pos,2), 3, DT, T0)
            kernel_boost_to_rest_frame_cpu!(b, pos, xs2, ts2, nothing, M, size(pos,2), 3, DT, T0;
                                            ygrid = ys2, VxField = VX2, VyField = VY2)
            e = maximum(abs, a .- b) / maximum(abs, a)
            push!(errs, e)
            @printf("  refine x%d : max |2-D - radial| / scale = %.3e\n", nref, e)
        end
        @test errs[2] < errs[1]
        @test errs[3] < errs[2]
        @printf("  converges: %.2fx then %.2fx per halving\n",
                errs[1]/errs[2], errs[2]/errs[3])

        # and the lab-frame kernel reduces the same way
        rs2, ts2, V22, xs2, ys2, VX2, VY2 = radial_pair(; nr = 161, nxy = 257)
        pos, mom = sample_particles(3000)
        c = copy(mom); d = copy(mom)
        kernel_boost_to_lab_frame_cpu!(c, pos, rs2, ts2, V22, M, size(pos,2), 3, DT, T0)
        kernel_boost_to_lab_frame_cpu!(d, pos, xs2, ts2, nothing, M, size(pos,2), 3, DT, T0;
                                       ygrid = ys2, VxField = VX2, VyField = VY2)
        e2 = maximum(abs, c .- d)/maximum(abs, c)
        @printf("  lab frame at the finest grid: %.3e\n", e2)
        @test e2 < 2e-4
    end

    @testset "2. rest -> lab is the identity on a non-radial flow" begin
        # Rotational plus radial flow, so u is nowhere parallel to r̂.
        tsr = ts
        UX = [ 0.30*tanh(hypot(x,y)/3) * (x/max(hypot(x,y),1e-9)) - 0.25*(y/8.0) for x in xs, y in ys, t in tsr]
        UY = [ 0.30*tanh(hypot(x,y)/3) * (y/max(hypot(x,y),1e-9)) + 0.25*(x/8.0) for x in xs, y in ys, t in tsr]
        pos, mom = sample_particles(4000; seed = 11)
        p = copy(mom)
        kernel_boost_to_rest_frame_cpu!(p, pos, xs, tsr, nothing, M, size(pos,2), 3, DT, T0;
                                        ygrid = ys, VxField = UX, VyField = UY)
        kernel_boost_to_lab_frame_cpu!(p, pos, xs, tsr, nothing, M, size(pos,2), 3, DT, T0;
                                       ygrid = ys, VxField = UX, VyField = UY)
        worst = maximum(abs, p .- mom); scale = maximum(abs, mom)
        # Control: the radial path, limited by the same γ regularisation.
        pr = copy(mom)
        kernel_boost_to_rest_frame_cpu!(pr, pos, rs, ts, V2, M, size(pos,2), 3, DT, T0)
        kernel_boost_to_lab_frame_cpu!(pr, pos, rs, ts, V2, M, size(pos,2), 3, DT, T0)
        wr = maximum(abs, pr .- mom)
        @printf("  round trip : 2-D %.3e   radial (control) %.3e   (scale %.2f)\n", worst, wr, scale)
        @test worst < 1e-8*scale
        @test worst < 20*max(wr, 1e-16)      # no worse than the radial path, up to a factor

        @testset "3. and it differs from the radial path" begin
            # A kernel that ignored VxField and VyField would pass 1 and 2.
            q = copy(mom)
            kernel_boost_to_rest_frame_cpu!(q, pos, xs, tsr, nothing, M, size(pos,2), 3, DT, T0;
                                            ygrid = ys, VxField = UX, VyField = UY)
            rr = copy(mom)
            kernel_boost_to_rest_frame_cpu!(rr, pos, rs, tsr, V2, M, size(pos,2), 3, DT, T0)
            diff = maximum(abs, q .- rr)
            @printf("  rotational flow vs radial path: max difference = %.3e (scale %.2f)\n", diff, scale)
            @test diff > 0.01*scale
        end
    end

    @testset "4. radial_mode refuses a 2-D background" begin
        pos1 = zeros(1, 4); pos1[1,:] .= [1.0, 2.0, 3.0, 4.0]
        mom1 = ones(1, 4)
        @test_throws ErrorException kernel_boost_to_rest_frame_cpu!(
            mom1, pos1, xs, ts, nothing, M, 4, 3, DT, T0;
            radial_mode = true, ygrid = ys, VxField = VX, VyField = VY)
        println("  radial_mode with a 2-D background is refused")
    end
end
