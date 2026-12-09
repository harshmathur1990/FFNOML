# Where the time goes in inversions, per geometry: Cartesian only (an inclined camera dataset), spherical only, and
# both. For each stage (forward + objective, coupled linearization, residual JVP, residual VJP, one dense LM iteration)
# the wall time, bytes and GC share after compilation, then a CPU profile charged to the package's lines: each sample
# goes to the innermost frame in FFNOInversion's src (work in Base or a library counts against the package line that
# called it). The problem is test/spherical_inversion_fixtures.jl's (population mesh, smooth populations, analytic
# equilibrium); the FFNO itself, on the GPU service in production, is not in it.
#
# usage: julia --project=FFNOInversion.jl -t 8 FFNOInversion.jl/test/scripts/profile_speed.jl [REPORT.md]
using Profile, Printf, LinearAlgebra, Random
include(joinpath(@__DIR__, "..", "spherical_inversion_fixtures.jl"))

const REPORT = length(ARGS) >= 1 ? ARGS[1] : nothing
lines = String[]
out(s) = (println(s); push!(lines, s))

"""Runs `f` once to compile, then measured: (seconds, bytes, gc seconds)."""
function measure(f)
    f(); GC.gc(); g = Base.gc_num(); t = @timed f(); d = Base.GC_Diff(Base.gc_num(), g)
    (seconds=t.time, bytes=t.bytes, gc=d.total_time / 1e9)
end

"""The package line a sample is charged to: the innermost frame in FFNOInversion's src."""
function charge(frames)
    for fr in frames
        fr.from_c && continue
        f = string(fr.file)
        occursin(joinpath("FFNOInversion.jl", "src"), f) && return "$(basename(f)):$(fr.line) $(fr.func)"
    end
    nothing
end

"""CPU samples of `f` (repeated for at least `seconds`), by package line: (line => samples), total."""
function cpu_profile(f; seconds=4.0)
    Profile.clear(); Profile.init(n=10^7, delay=0.001)
    t0 = time(); @profile (while time() - t0 < seconds; f(); end)
    data, lidict = Profile.retrieve(); by = Dict{String,Int}(); total = 0
    i = 1
    while i <= length(data)                     # samples are separated by zeros (and thread/task metadata)
        j = i; while j <= length(data) && data[j] != 0; j += 1; end
        frames = [fr for ip in data[i:j-1] if haskey(lidict, ip) for fr in lidict[ip]]
        c = charge(frames); c === nothing || (by[c] = get(by, c, 0) + 1); total += !isempty(frames)
        i = j + 1; while i <= length(data) && data[i] == 0; i += 1; end
    end
    by, total
end

mktempdir() do dir
    out("# Inversion stages by geometry ($(Threads.nthreads()) threads, $(VERSION))\n")
    for (name, kw) in (("Cartesian", (cartesian_only=true,)), ("spherical", (;)), ("both", (mixed=true,)))
        sub = joinpath(dir, name); mkpath(sub)
        f = _spherical_inversion_problem(sub; horizontal=1e7, kw...)
        p = SG.initial_parameters(f.layout); rng = MersenneTwister(1)
        lin = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context)
        v = randn(rng, length(p)); w = randn(rng, length(lin.residual))
        stages = [("forward + objective", () -> SG.evaluate_objective!(f.problem, f.layout, p .* (1 + 1e-9rand()), f.context)),
            ("linearization", () -> SG.coupled_residual_linearization(f.problem, f.layout, p, f.context)),
            ("residual JVP", () -> SG.residual_jvp(lin, v)), ("residual VJP", () -> SG.residual_vjp(lin, w)),
            ("LM, one iteration", () -> SG.lm_invert!(f.problem, f.layout, f.context; initial=p, options=f.config.solver))]
        out("\n## $name ($(length(p)) controls, $(length(lin.residual)) residuals)\n")
        out("| stage | seconds | allocated | GC |"); out("| --- | --- | --- | --- |")
        for (s, g) in stages
            m = measure(g)
            out(@sprintf("| %s | %.4f | %.1f MiB | %.0f%% |", s, m.seconds, m.bytes / 2^20, 100m.gc / max(m.seconds, eps())))
        end
        for (s, g) in stages
            startswith(s, "LM") && continue          # its time is the VJP's, once per Jacobian row
            by, total = cpu_profile(g); total == 0 && continue
            out("\n### $name, $s: package lines by CPU samples ($total)\n")
            out("| line | share |"); out("| --- | --- |")
            for (l, c) in first(sort(collect(by); by=x -> -x[2]), 12)
                out(@sprintf("| `%s` | %.0f%% |", l, 100c / total))
            end
        end
    end
end
REPORT === nothing || write(REPORT, join(lines, "\n") * "\n")
