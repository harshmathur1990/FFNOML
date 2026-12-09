# Memory allocations and garbage collection of the whole pipeline: every stage of a forward evaluation, the objective,
# the coupled residual linearization, its JVP and VJP, one LM iteration, and the spherical views' engine on its own.
# The problem is test/spherical_inversion_fixtures.jl's (a spherical and an inclined Cartesian dataset, the population
# mesh, smooth mesh populations, an analytic equilibrium), so it runs anywhere in a few minutes; real-scale runs log
# the same per stage (FORWARD stage=... alloc=...GiB gc=...s, LM iteration=... alloc=... gc=...).
#
# Each stage runs once to compile and once measured: seconds, bytes and allocations, GC seconds and pauses. Then
# Profile.Allocs samples the calls again (about 10^5 samples each, the rate from the stage's count; a stage of more than
# 3 x 10^8 allocations is not sampled) and ranks the package's source lines by the bytes they allocate.
#
# usage: julia --project=FFNOInversion.jl -t 8 FFNOInversion.jl/test/scripts/profile_allocations.jl [REPORT.md]
using Test, Profile, Printf, LinearAlgebra, Random
include(joinpath(@__DIR__, "..", "spherical_inversion_fixtures.jl"))

const REPORT = length(ARGS) >= 1 ? ARGS[1] : nothing
lines = String[]
out(s) = (println(s); push!(lines, s))

"""Runs `f` once to compile, then measured: (seconds, bytes, allocations, gc seconds, gc pauses, full collections)."""
function measure(f)
    f(); GC.gc()
    g = Base.gc_num(); t = @timed f(); d = Base.GC_Diff(Base.gc_num(), g)
    (seconds=t.time, bytes=t.bytes, count=Base.gc_alloc_count(d), gc=d.total_time / 1e9, pauses=d.pause,
     full=d.full_sweep)
end

"""The package frame an allocation is charged to: the innermost frame in FFNOInversion's src (file:line function)."""
function site(trace)
    for fr in trace
        f = string(fr.file)
        occursin(joinpath("FFNOInversion.jl", "src"), f) && return "$(basename(f)):$(fr.line) $(fr.func)"
    end
    "(outside the package)"
end

mktempdir() do dir
    f = _spherical_inversion_problem(dir; mixed=true, horizontal=1e7, iterations=1)
    p = SG.initial_parameters(f.layout); rng = MersenneTwister(1)
    lin = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context)
    v = randn(rng, length(p)); w = randn(rng, length(lin.residual))
    t = _test_view(; lon_deg=72.5, n=48, detector=48, size_cells=4); tangent = _random_dual(t.m, rng)
    jv = SG.spherical_jvp!(_measured_arrays(t), t.e, t.m, tangent, t.f.populations)
    seed = [randn(rng, size(x)) for x in jv]; bar = SG.SphericalMeshDual(t.m)
    stages = [
        ("forward + objective (mixed views, mesh populations)",
            () -> SG.evaluate_objective!(f.problem, f.layout, p .* (1 + 1e-9rand()), f.context)),
        ("coupled residual linearization", () -> SG.coupled_residual_linearization(f.problem, f.layout, p, f.context)),
        ("residual JVP", () -> SG.residual_jvp(lin, v)),
        ("residual VJP", () -> SG.residual_vjp(lin, w)),
        ("LM, one iteration", () -> SG.lm_invert!(f.problem, f.layout, f.context; initial=p, options=f.config.solver)),
        ("spherical engine: forward (48² columns, $(SG.ray_count(t.v)) rays)",
            () -> SG.spherical_forward!(_measured_arrays(t), t.e, t.m, t.f.populations)),
        ("spherical engine: JVP", () -> SG.spherical_jvp!(_measured_arrays(t), t.e, t.m, tangent, t.f.populations)),
        ("spherical engine: VJP", () -> SG.spherical_vjp!(bar, t.e, t.m, seed, t.f.populations)),
    ]
    out("# Allocations and garbage collection ($(Threads.nthreads()) threads, $(VERSION))\n")
    out("| stage | seconds | allocated | allocations | GC seconds | GC pauses | full GCs |")
    out("| --- | --- | --- | --- | --- | --- | --- |")
    counts = Dict{String,Int}()
    for (name, g) in stages
        m = measure(g); counts[name] = m.count
        out(@sprintf("| %s | %.3f | %.1f MiB | %d | %.3f (%.0f%%) | %d | %d |", name, m.seconds, m.bytes / 2^20, m.count,
            m.gc, 100m.gc / max(m.seconds, eps()), m.pauses, m.full))
    end
    for (name, g) in stages
        counts[name] > 3 * 10^8 && continue          # too many to instrument in reasonable time
        rate = clamp(1e5 / max(counts[name], 1), 1e-4, 1.0)
        Profile.Allocs.clear(); Profile.Allocs.@profile sample_rate=rate g()
        allocs = Profile.Allocs.fetch().allocs; isempty(allocs) && continue
        by = Dict{String,Tuple{Float64,Int}}()
        for a in allocs
            s = site(a.stacktrace); b, c = get(by, s, (0.0, 0)); by[s] = (b + a.size / rate, c + 1)
        end
        total = sum(first, values(by))
        out("\n## $name: the lines that allocate most (sampled at $(round(rate; sigdigits=2)), scaled)\n")
        out("| package line | bytes | share | samples |"); out("| --- | --- | --- | --- |")
        for (s, (b, c)) in first(sort(collect(by); by=x -> -x[2][1]), 12)
            out(@sprintf("| `%s` | %.1f MiB | %.0f%% | %d |", s, b / 2^20, 100b / total, c))
        end
    end
end
REPORT === nothing || write(REPORT, join(lines, "\n") * "\n")
