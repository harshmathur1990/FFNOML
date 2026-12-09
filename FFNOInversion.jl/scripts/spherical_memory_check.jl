# The memory model of spherical views against the buffers each rank holds (docs/spherical-geometry/implementation.md
# §7, §12 Phase 4) on a CRISP-sized field: a 1000 × 1000 detector of 0.059″ pixels on a box at μ = 0.3 (dx 143 km
# radially, dy 43 km), a 31-level mesh, gray + line opacity, after one forward and one pullback.
# `mpiexec -n R julia --project --threads=T scripts/spherical_memory_check.jl [pixels]`; prints one line per rank.
using FFNOInversion, Random, Printf
include(joinpath(@__DIR__, "..", "test", "spherical_view_fixtures.jl"))
const F = FFNOInversion
pixels = isempty(ARGS) ? 1000 : parse(Int, ARGS[1])
context = initialize_parallel(options=ParallelOptions(enabled=true, threads_per_rank=Threads.nthreads()))
try
    root = isroot(context); t0 = time()
    box = F.SphericalBox(deg2rad(72.5), 0.0; dx_m=1.43e5, dy_m=4.3e4, nx=round(Int, 1.1pixels), ny=round(Int, 1.05pixels))
    z = collect(range(-5e5, 2.5e6; length=31))
    f = root ? _view_fields(box, z) : nothing; m = root ? _view_mesh(z, f) : nothing
    det = _detector_at(box, pixels, pixels; pixel_arcsec=0.059, integration=1)
    v = F.SphericalView(_VIEW_OBSERVER, box, z, [det]; periodic=[true])
    line = F.FFNOTransition(:H, 656.28e-9, 1, 2, 0.64, 1.67e-27, 0.0)
    model = F.MixedIntensitySynthesizer([F.OpacityContributor(_GrayViewOpacity(1 / (1e-4 * 1.5e5))), F.OpacityContributor(line)])
    λ = collect(range(656.2e-9, 656.36e-9; length=5))
    ds = F.SphericalRayDataset(model, λ, F.spectral_response(λ, [656.25e-9, 656.28e-9, 656.31e-9]), fill(1e-3, 5))
    e = F.SphericalViewEngine(v, [ds], context; levels=2, hydrogen=false, derivatives=true)
    t1 = time()
    measured = root ? [zeros(3, prod(F.fine_shape(det)))] : nothing
    p = root ? f.populations : nothing
    F.spherical_forward!(measured, e, m, p); t2 = time()
    seed = root ? [randn(MersenneTwister(1), 3, prod(F.fine_shape(det)))] : nothing
    bar = root ? F.SphericalMeshDual(m) : nothing
    F.spherical_vjp!(bar, e, m, seed, p); t3 = time()
    d = e.decomposition; model_bytes = d.models[d.kind]; r = context.rank + 1; held = F.engine_bytes(e)
    mine = held.columns + held.rays + held.tasks; predicted = F.rank_bytes(model_bytes)[r]
    largest = maximum(u -> length(u.cells), d.units) * 8length(z) * sum(F._mesh_field_counts(2, false))
    line_out = @sprintf("SPHERICAL_MEMORY ranks=%d rank=%d kind=%s units=%d local_units=%d held=%.4f GiB (columns %.4f, rays %.4f, tasks %.4f) model=%.4f GiB (owned %.4f, halo %.4f) ratio=%.4f largest_unit=%.4f GiB maxrss=%.2f GiB setup=%.0fs forward=%.0fs vjp=%.0fs",
        context.size, context.rank, d.kind, length(d.units), length(e.units), mine / 2^30, held.columns / 2^30,
        held.rays / 2^30, held.tasks / 2^30, predicted / 2^30, model_bytes.owned[r] / 2^30, model_bytes.halo[r] / 2^30,
        mine / predicted, largest / 2^30, Sys.maxrss() / 2^30, t1 - t0, t2 - t1, t3 - t2)
    for k in 0:context.size-1
        context.rank == k && (println(line_out); flush(stdout))
        F.barrier(context)
    end
finally
    finalize_parallel!(context)
end
