#!/usr/bin/env julia
# make_animation.jl: the animation at the top of the README
#
# Charm quarks in the expanding medium of example 02. Left: the transverse plane with the temperature, the
# freeze-out isotherm and 200 of the quarks. Right: the p_T spectrum of the quarks inside the isotherm,
# compared with the spectrum they would have in local equilibrium at their own positions.
#
#   julia --project=. docs/figures/make_animation.jl
include(joinpath(@__DIR__, "..", "..", "examples", "example_common.jl"))

const M   = 1.5
const TFO = 0.156
const N   = 100_000
const τ0, τf = 0.4, 6.0

xg, tg, Tf, Vf = expanding_medium(; τ0 = τ0, τf = τf + 1)
r_grid  = collect(range(0.0, 20.0; length = 150))
p_grid  = collect(range(0.0, 10.0; length = 300))
density = fonll_density(r_grid, p_grid; σ = 2.2)

Random.seed!(1)
t, mom, pos = simulate_ensemble_bulk(CPUBackend(), r_grid, p_grid, density, Tf, Vf, (xg, tg);
    N_particles = N, Δt = 5e-3, initial_time = τ0, final_time = τf, save_interval = 0.1,
    m = M, DsT = 0.2, Tfo = TFO, dimensions = 2, momentum_dimensions = 3,
    cartesian_spatial_sampling = false,
    bjorken_redshift = true, bjorken_frame = :lab, proper_time_kicks = true)
t = collect(t)

field(F, r, τ) = LangevInMedium.KernelsCPU.interpolate_2d_cpu(xg, tg, F, r, τ)

# Local equilibrium. Each quark gets a Jüttner momentum at its own T, boosted with its own v. The weight
# E/E* turns the rest-frame sample into the lab distribution f(p) d³p. |p*| is drawn from a table in T.
const TT = range(0.05, 0.50; length = 46)
const PT = range(0.0, 9.0; length = 2000)
const CDF = [cumsum(@. PT^2 * exp(-(sqrt(PT^2 + M^2) - M) / T)) for T in TT]
const RNG = MersenneTwister(7)
function equilibrium(x, τ)
    s = map(axes(x, 2)) do i
        r = hypot(x[1, i], x[2, i])
        T, v = field(Tf, r, τ), field(Vf, r, τ)
        C = CDF[clamp(round(Int, (T - first(TT)) / step(TT)) + 1, 1, length(TT))]
        p = PT[min(searchsortedfirst(C, rand(RNG) * C[end]), length(PT))]
        cosθ = 2rand(RNG) - 1; φ = 2π * rand(RNG)
        pr, pφ = p * sqrt(1 - cosθ^2) * cos(φ), p * sqrt(1 - cosθ^2) * sin(φ)
        E = sqrt(p^2 + M^2)
        (hypot((pr + v * E) / sqrt(1 - v^2), pφ), 1 + v * pr / E)
    end
    first.(s), last.(s)
end

const EDGES = range(0.0, 6.0; length = 31)
hot(k) = findall(i -> field(Tf, hypot(pos[k][1, i], pos[k][2, i]), t[k]) > TFO, 1:N)
pT(k, sel) = hypot.(mom[k][1, sel], mom[k][2, sel])
c, h0 = hist(pT(1, hot(1)), EDGES)

const L  = 10.0
const GX = range(-L, L; length = 161)
const HEAT = cgrad([:white, RGB(1.0, 0.94, 0.76), RGB(0.99, 0.82, 0.42), RGB(0.95, 0.62, 0.16), RGB(0.80, 0.40, 0.08)])
const SHOW = 1:200
const TAIL = 10

function frame(k)
    τ = t[k]
    Tmap = [1e3 * field(Tf, hypot(x, y), τ) for y in GX, x in GX]
    pa = heatmap(GX, GX, Tmap; c = HEAT, clims = (50, 500), xlims = (-L, L), ylims = (-L, L), aspect_ratio = 1,
                 xlabel = tex(raw"x\ \ [\mathrm{fm}]"), ylabel = tex(raw"y\ \ [\mathrm{fm}]"), grid = false,
                 colorbar_title = tex(raw"T\ \ [\mathrm{MeV}]"), colorbar_titlefontsize = 14, label = "",
                 title = @sprintf("τ = %.1f fm", τ))
    contour!(pa, GX, GX, Tmap; levels = [1e3 * TFO], c = cgrad([:black, :black]), lw = 1.6, colorbar_entry = false)
    ks = max(1, k - TAIL):k
    sel = hot(k)
    inside = Set(sel)
    for (group, col) in ((filter(!in(inside), SHOW), GREY), (filter(in(inside), SHOW), BLUE))
        xs = Float64[]; ys = Float64[]
        for i in group
            append!(xs, [pos[j][1, i] for j in ks]); push!(xs, NaN)
            append!(ys, [pos[j][2, i] for j in ks]); push!(ys, NaN)
        end
        isempty(group) && continue
        plot!(pa, xs, ys; c = col, lw = 1.0, label = "")
        scatter!(pa, pos[k][1, group], pos[k][2, group]; c = col, ms = 3.6, markerstrokewidth = 0.6,
                 markerstrokecolor = :white, label = "")
    end

    _, h  = hist(pT(k, sel), EDGES)
    q, w  = equilibrium(pos[k][:, sel], τ)
    _, he = hist(q, EDGES; w = w)
    shown(v) = [x > 0 ? x : NaN for x in v]
    pb = plot(c, h0; c = GREY, ls = :dash, yscale = :log10, ylims = (2e-3, 3), xlims = (0, 6), label = "initial",
              xlabel = tex(raw"p_T\ \ [\mathrm{GeV}]"), ylabel = tex(raw"(1/N)\, dN/dp_T\ \ [\mathrm{GeV}^{-1}]"),
              title = "charm spectrum", yticks = ([1e-2, 1e-1, 1], [tex("10^{-2}"), tex("10^{-1}"), tex("1")]),
              legend = :topright)
    plot!(pb, c, shown(he); c = BLACK, label = "local equilibrium")
    scatter!(pb, c, shown(h); c = BLUE, label = "quarks")
    plot(pa, pb; layout = grid(1, 2; widths = (0.54, 0.46)), size = (1060, 450), dpi = 90,
         left_margin = 7mm, right_margin = 5mm, bottom_margin = 8mm, top_margin = 2mm)
end

if abspath(PROGRAM_FILE) == @__FILE__
    dir = mktempdir()
    n = 0
    shot(k) = (global n += 1; savefig(frame(k), joinpath(dir, @sprintf("%03d.png", n))))
    foreach(shot, vcat(fill(1, 6), 1:length(t), fill(length(t), 12)))
    out = joinpath(@__DIR__, "expanding_medium.gif")
    run(`ffmpeg -y -loglevel error -framerate 12 -i $dir/%03d.png -vf "split[a][b];[a]palettegen=max_colors=255:reserve_transparent=0[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" -loop 0 $out`)
    println("wrote ", out, "  ", round(filesize(out) / 1e6; digits = 2), " MB")
end
