# plot_style.jl: the plot style of the examples, the benchmarks and the documentation
#
# Every panel has the same size. Results of the engine are markers and closed forms are black lines.
# The colours can be told apart with a red-green colour deficiency.
using Plots, LaTeXStrings, Plots.Measures
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
gr()

const BLUE, GOLD, PURPLE, SKY = :royalblue3, :goldenrod2, :purple3, :deepskyblue2
const BLACK, GREY = :black, :gray55

default(; fontfamily = "Computer Modern", framestyle = :box, grid = true, gridcolor = RGB(0.9, 0.9, 0.9),
        gridalpha = 1, gridlinewidth = 0.6, minorticks = false,
        titlefontsize = 15, guidefontsize = 15, tickfontsize = 12, legendfontsize = 11,
        linewidth = 2.2, markersize = 4.5, markerstrokewidth = 0,
        foreground_color_legend = nothing, background_color_legend = RGBA(1, 1, 1, 0.85))

"LaTeX text for an axis or a legend, from a raw string."
tex(s) = latexstring(s)

"Draw panels side by side, `ncol` per row, and write them to `path`."
function save_panels(path, panels...; ncol = length(panels), width = 560, height = 420)
    nrow = cld(length(panels), ncol)
    m = (ncol == 1 ? 4 : ncol == 2 ? 8 : 14) * mm        # GR needs more room for the labels of a wide figure
    fig = plot(panels...; layout = (nrow, ncol), size = (width * ncol, height * nrow), dpi = 130,
               left_margin = m, right_margin = 4mm, top_margin = 3mm, bottom_margin = m)
    mkpath(dirname(path))
    savefig(fig, path)
end
