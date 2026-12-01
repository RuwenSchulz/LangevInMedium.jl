#!/usr/bin/env julia
# make_step_size.jl: the step-size bias, drawn from block (A) of bench/results/accuracy_budget.txt
#
#   julia --project=. docs/figures/make_step_size.jl
const ROOT = joinpath(@__DIR__, "..", "..")
include(joinpath(ROOT, "examples", "plot_style.jl"))

function read_bias(path)
    blocks = Dict{String, NTuple{2, Vector{Float64}}}()
    name = ""; x = Float64[]; sem = NaN
    for line in eachline(path)
        startswith(line, "── (B)") && break
        m = match(r"^  (relativistic, \d rows|GALILEAN CONTROL, 2 rows) .*SEM ([\d.]+) %", line)
        m === nothing || (name = m[1]; sem = parse(Float64, m[2]))
        numbers() = parse.(Float64, split(line)[2:end])
        startswith(line, "    ηΔt ")  && (x = numbers())
        startswith(line, "    bias%") && (blocks[name] = (x, abs.(numbers())))
    end
    blocks, sem
end

b, sem = read_bias(joinpath(ROOT, "bench", "results", "accuracy_budget.txt"))
x, y3 = b["relativistic, 3 rows"]
_, y2 = b["relativistic, 2 rows"]
xs = range(0.008, 0.2; length = 100)
p = plot(xs, fill(sem, 100); c = GREY, ls = :dash, xscale = :log10, yscale = :log10, label = "statistical error",
         xlabel = tex(raw"\eta_D\, \Delta t"), ylabel = tex(raw"\langle p^2 \rangle\ \mathrm{bias}\ \ [\%]"),
         title = "step-size bias", ylims = (0.002, 4), legend = :bottomright,
         xticks = (x, string.(x)), yticks = ([0.01, 0.1, 1], ["0.01", "0.1", "1"]))
plot!(p, xs, 12.0 .* xs .^ 0.94; c = BLACK, label = tex(raw"12\,\% \times (\eta_D \Delta t)^{0.94}"))
scatter!(p, x, y3; c = BLUE, label = "3 momentum rows")
scatter!(p, x, y2; c = GOLD, m = :diamond, label = "2 momentum rows")
save_panels(joinpath(@__DIR__, "step_size.png"), p)
