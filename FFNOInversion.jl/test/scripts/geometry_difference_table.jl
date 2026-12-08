# The growth of the spherical-planar difference (docs/spherical-geometry/implementation.md §12, Phase 6): the largest
# relative difference of the spectra over 9 rays of a box (a continuum and one line, test/spherical_comparison_fixtures.jl)
# against box size L, mesh top H and the μ of the box centre, on the horizontally uniform exponential atmosphere, so that
# only the curvature counts. Prints a Markdown table.
#
# usage: julia --project=FFNOInversion.jl -t N FFNOInversion.jl/test/scripts/geometry_difference_table.jl

include(joinpath(@__DIR__, "..", "spherical_comparison_fixtures.jl"))
using Printf

const Ls = [1e6, 2e6, 4e6, 8e6, 16e6, 24e6]
const Hs = [2e6, 4e6, 8e6, 15e6]
const MUS = [1.0, 0.5, 0.3, 0.2, 0.1]

o = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0)
cases = [(μ, H, L) for μ in MUS for H in Hs for L in Ls]
table = zeros(length(cases))
Threads.@threads :dynamic for i in eachindex(cases)
    μ, H, L = cases[i]
    table[i] = _difference(o, acos(μ), 0.0, L, H)
end
println("| μ | H [Mm] | ℓ [Mm] | ", join(("L = $(Int(L / 1e6)) Mm" for L in Ls), " | "), " |")
println("|", repeat(" --- |", 3 + length(Ls)))
for μ in MUS, H in Hs
    row = [table[findfirst(==((μ, H, L)), cases)] for L in Ls]
    @printf("| %.1f | %g | %.1f | %s |\n", μ, H / 1e6, H * tan(acos(μ)) / 1e6, join((@sprintf("%.1e", d) for d in row), " | "))
end
