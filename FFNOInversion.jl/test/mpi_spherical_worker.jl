# Spherical views across ranks and threads (docs/spherical-geometry/implementation.md §7): the spectra, tangent and
# pullback of a view in tiles (disc centre) and in strips (μ = 0.3) are bit-identical for any number of ranks and threads.
# `mpiexec -n R julia --project --threads=T test/mpi_spherical_worker.jl OUTDIR`, then test/mpi_spherical_compare.jl OUTDIR.
using FFNOInversion, Serialization, Random
include("spherical_view_fixtures.jl")
out = ARGS[1]
context = initialize_parallel(options=ParallelOptions(enabled=true, threads_per_rank=Threads.nthreads()))
try
    results = Dict{Symbol,Any}()
    for (kind, lon) in ((:tiles, 0.0), (:strips, 72.5))
        t = _test_view(; lon_deg=lon, n=24, detector=16, size_cells=4, context)
        d = t.e.decomposition
        d.kind === kind || error("expected $kind at $(lon)°, the decomposition chose $(d.kind)")
        root = isroot(context)
        forward = SG.spherical_forward!(_measured_arrays(t), t.e, t.m, t.f.populations)
        tangent = _random_dual(t.m, MersenneTwister(11))
        jvp = SG.spherical_jvp!(_measured_arrays(t), t.e, t.m, tangent, t.f.populations)
        valid = root ? t.e.table.valid : Bool[]
        seed = root ? [randn(MersenneTwister(12), size(x)) .* reshape(valid, 1, :) for x in jvp] : nothing
        bar = SG.SphericalMeshDual(t.m); SG.spherical_vjp!(bar, t.e, t.m, seed, t.f.populations)
        root && (results[kind] = (units=length(d.units), forward=forward, jvp=jvp,
            vjp=[getfield(bar, f) for f in fieldnames(SG.SphericalMeshDual)]))
    end
    isroot(context) && (mkpath(out); serialize(joinpath(out, "spherical_$(context.size)ranks_$(Threads.nthreads())threads.jls"),
        results); println("MPI_SPHERICAL_WORKER_OK ranks=$(context.size) threads=$(Threads.nthreads())"))
finally
    finalize_parallel!(context)
end
