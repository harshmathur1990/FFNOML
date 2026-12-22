"""
The initial atmosphere of a spherical run, in its box (docs/views.md).

Writes the atmosphere file the run reads ([inputs] initial_atmosphere_file), with the box recorded (group
spherical_box). The box is planned from the footprints of the run's [[observations]], unless [spherical.box] (centre,
rotation, nx, ny) and [grid] (dx_m, dy_m) give it, as tools/plan_spherical_box.jl writes them. A Cartesian run's
atmosphere is written on the grid of its observations (--prior only). From one source:
  --prior FILE   one column (the vertical axis and every field of [atmosphere.datasets], 1-D) in every column;
  --maps FILE    observer-frame columns (z, y, x) on detector pixels, such as a 1.5-D inversion's atmosphere: each box
                 column takes the column seen where its radial line crosses --reference-height-m (default 0), an
                 approximation for slanted rays. Their pointing is --maps-wcs FITS (HDU --maps-hdu, default 1), by
                 default the view's first dataset's. Their vz is the line-of-sight velocity, carried into the box by
                 --velocity-projection los (default: along the line of sight) or radial (vz = v_los/μ).
Only the source is read: no truth enters.

usage: julia --project=FFNOInversion.jl FFNOInversion.jl/tools/map_to_box.jl RUN.toml OUT.h5 (--prior FILE |
           --maps FILE [--maps-wcs FITS] [--maps-hdu 1] [--reference-height-m 0] [--velocity-projection los]) [--view NAME]
"""

using FFNOInversion
const SG = FFNOInversion

function main(args)
    length(args) >= 2 || (println(stderr, "usage: map_to_box.jl RUN.toml OUT.h5 --prior FILE | --maps FILE ..."); exit(2))
    path, out = args[1], args[2]; options = Dict{String,String}()
    i = 3
    while i <= length(args)
        startswith(args[i], "--") && i < length(args) || error("options are --name VALUE pairs, got $(args[i])")
        options[args[i][3:end]] = args[i+1]; i += 2
    end
    known = ("prior", "maps", "maps-wcs", "maps-hdu", "reference-height-m", "velocity-projection", "view")
    unknown = setdiff(keys(options), known); isempty(unknown) || error("unknown option(s): $(join(unknown, ", "))")
    SG.map_to_box(path, out; prior=get(options, "prior", nothing), maps=get(options, "maps", nothing),
        maps_wcs=get(options, "maps-wcs", nothing), maps_hdu=parse(Int, get(options, "maps-hdu", "1")),
        reference_height_m=parse(Float64, get(options, "reference-height-m", "0")),
        velocity_projection=Symbol(get(options, "velocity-projection", "los")), view=get(options, "view", nothing))
    println("wrote ", out)
end

main(ARGS)
