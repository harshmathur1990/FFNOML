"""
The box of a spherical run (docs/spherical-geometry/implementation.md §10).

Traces every detector ray of a spherical view with the run's own geometry and proposes the smallest box, in its
orientation, that holds every sample, the PSF support and a margin: dx and dy each from the finest pixel footprint along
that box axis, the centre and rotation from [spherical.box] when it gives them (otherwise the middle of the rays and the
detector's x axis). It reports the footprints, ray classes, wrapped rays, masked pixels and distortion; the dimensions,
rays and samples; the memory model of §7 for the given ranks; the coverage of the columns; and, for an inversion, the
controls (nodes no valid sample reaches left out), residuals and LM vectors, with a warning when weakly constrained
columns are held by no horizontal regularisation. It writes [spherical.box] (centre, rotation, nx, ny) and [grid]
(dx_m, dy_m) to merge into the run configuration; then tools/map_to_box.jl writes the initial atmosphere.

usage: julia --project=FFNOInversion.jl FFNOInversion.jl/tools/plan_spherical_box.jl RUN.toml [--out PLAN.toml]
           [--view NAME] [--margin-cells 2] [--dx-m DX] [--dy-m DY] [--ranks 1] [--threads N] [--levels L]
           [--weak-rays N] [--weak-height-m Z]
--levels is the population levels on the mesh over every species (0: the populations are not counted in the memory);
--weak-rays defaults to the rays of one detector pixel (integration_subpixels²), --weak-height-m to 0.
"""

using FFNOInversion
const SG = FFNOInversion

function main(args)
    isempty(args) && (println(stderr, "usage: plan_spherical_box.jl RUN.toml [options]; see the file's header"); exit(2))
    path = args[1]; options = Dict{String,String}()
    i = 2
    while i <= length(args)
        startswith(args[i], "--") && i < length(args) || error("options are --name VALUE pairs, got $(args[i])")
        options[args[i][3:end]] = args[i+1]; i += 2
    end
    known = ("out", "view", "margin-cells", "dx-m", "dy-m", "ranks", "threads", "levels", "weak-rays", "weak-height-m")
    unknown = setdiff(keys(options), known); isempty(unknown) || error("unknown option(s): $(join(unknown, ", "))")
    number(key, T) = haskey(options, key) ? parse(T, options[key]) : nothing
    result = SG.plan_spherical_run(path; view=get(options, "view", nothing),
        margin_cells=something(number("margin-cells", Int), 2), dx_m=number("dx-m", Float64), dy_m=number("dy-m", Float64),
        nranks=something(number("ranks", Int), 1), threads=something(number("threads", Int), Threads.nthreads()),
        levels=something(number("levels", Int), 0), weak_rays=number("weak-rays", Int),
        weak_height_m=something(number("weak-height-m", Float64), 0.0))
    plan = SG.spherical_plan_toml(result.plan)
    if haskey(options, "out")
        open(io -> SG.TOML.print(io, plan), options["out"], "w"); println("wrote ", options["out"])
    else
        SG.TOML.print(stdout, plan)
    end
end

main(ARGS)
