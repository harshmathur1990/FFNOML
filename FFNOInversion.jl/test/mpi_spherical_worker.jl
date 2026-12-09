# Spherical views across ranks and threads (docs/spherical-geometry/implementation.md §7): the spectra, tangent and
# pullback of a view in tiles (disc centre) and in strips (μ = 0.3) are bit-identical for any number of ranks and threads,
# and so are the spectra of a native height grid whose columns go straight from the ranks' tiles to the units' ranks.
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
        # the same atmosphere on a native height grid, top first as MULTI3D files are, in the ranks' tiles: each rank's
        # columns sent straight to the ranks whose units read them give the root path's spectra to the bit
        f = t.f; n = t.box.nx; rz(x) = reverse(x; dims=1)
        grid = SG.Grid3D(SG.VerticalAxis(:z_m, reverse(t.z)), collect(0.0:n-1) .* t.box.dx_m, collect(0.0:n-1) .* t.box.dy_m)
        native = SG.Atmosphere3D(grid, rz(f.T), rz(f.vx), rz(f.vy), rz(f.vz), rz(f.vturb); pgas=rz(f.pgas), rho=rz(f.rho),
            ne=rz(f.ne), z=repeat(reshape(reverse(t.z), :, 1, 1), 1, n, n))
        dist = SG.distribute_atmosphere(Float64, root ? native : nothing, context); tile = dist.tile
        pops = rz(f.populations)[:, tile.xrange, tile.yrange, :]
        direct = SG.spherical_forward!(_measured_arrays(t), t.e, SG.LocalColumns(dist.local_atmosphere, pops, tile), pops)
        root && direct != forward && error("$kind: the spectra from the ranks' own columns differ from the root's mesh")
        tangent = _random_dual(t.m, MersenneTwister(11))
        jvp = SG.spherical_jvp!(_measured_arrays(t), t.e, t.m, tangent, t.f.populations)
        valid = root ? t.e.table.valid : Bool[]
        seed = root ? [randn(MersenneTwister(12), size(x)) .* reshape(valid, 1, :) for x in jvp] : nothing
        bar = SG.SphericalMeshDual(t.m); SG.spherical_vjp!(bar, t.e, t.m, seed, t.f.populations)
        root && (results[kind] = (units=length(d.units), forward=forward, direct=direct, jvp=jvp,
            vjp=[getfield(bar, f) for f in fieldnames(SG.SphericalMeshDual)]))
    end
    isroot(context) && (mkpath(out); serialize(joinpath(out, "spherical_$(context.size)ranks_$(Threads.nthreads())threads.jls"),
        results); println("MPI_SPHERICAL_WORKER_OK ranks=$(context.size) threads=$(Threads.nthreads())"))
finally
    finalize_parallel!(context)
end
